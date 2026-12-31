# SPDX-License-Identifier: Apache-2.0
"""``sample_with_progress_kernel``（``timeopt_path_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

在要求的物理时刻采样关节状态并给出参考进度：时刻反解进度（二分 + 5 步安全 Newton，
每步 6 点 Gauss–Legendre 求积）、三次 B 样条求值、链式法则。

## 设计说明

**工作单元**：一个线程一个 ``(batch, 采样点)``，关节维在线程内串行（和
:mod:`cannrobo.metal.timeopt` 的直译相同）。``items = batch × samples``
（pose 规划实测 4 × 1000 = 4000），所以这是本组里并行度最好的一个 kernel。
线程只写 ``output[:, b, i, :]`` 与 ``progress[b, i]``，没有原子操作。

**二分换成两级定步扫描**：上游是 ``while`` 的二分（``while`` 在 0.2.1 里可用，实测通过），
但二分的 ``mid = (lo+hi+1)/2`` 要在 index 类型上做除法与减法，而 **SIMT 的 index 是无符号的**
（``lo - 1`` 会回绕，``if x < 0`` 永不成立）。改成"先按 32 步长粗扫、再在 32 以内细扫"：
两级都只做**加法**、下标恒为非负，``intervals`` 是编译期常量所以循环次数固定
（``intervals/32 + 1`` 次 + 31 次）。时间表单调不减时两级扫描与二分给出同一个 ``lo``；
``time`` 全是 NaN（失败轨迹）时两者都给 ``lo = 0``。

**index 转 float 只能查表**：``pl.simt.cast`` 从 index 出发一概被拒，所以
``float(cell)`` / ``float(segment)`` 走 :func:`cannrobo.pypto.timeopt.index_table`
（``pl.simt.cast(..., DT_INT32)`` 的结果是有符号 int32，那个可以直接 cast 回 fp32，
``timing_state`` 里的 ``span`` 就是这么来的）。

**NaN 语义**：失败轨迹的 ``time`` 全是 NaN，而 ``progress`` 是**无条件**写的，所以
``fminf`` / ``fmaxf`` 的"一侧 NaN 取另一侧"必须精确复刻——这里用
``if pl.simt.isnan(a): ... else: ...`` 写全（只用 ``if a <= b`` 在"第二个操作数是 NaN"
时方向会错，progress 会从 0 变成 NaN）。

**数值**：fp32。CCE 无条件把 ``a*b+c`` 收缩成 fma（和上游 nvcc ``--fmad=true`` 一致），
乘加链一律显式写 ``pl.simt.fma`` 以钉死结合顺序；``sqrt`` 用 fma 残差修正到正确舍入
（``pl.simt.sqrt`` 偏小 1 ulp，理由见 :mod:`cannrobo.pypto.timeopt_assemble`）。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``min``/``max`` builtins 在 DSL 里不可用）与解析器友好的嵌套 if
# 都是故意的，见模块 docstring。
# ruff: noqa: SIM102, PLR1730

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 一个 block 的线程数。工作单元是 ``(batch, 采样点)``，数量级 10^3–10^4。
THREADS = 64


def _build(
    threads,
    batch,
    samples,
    dof,
    knots,
    intervals,
    spans_t,
    count,
    quadrature,
    start_offset,
    table_len,
):
    """造一个 sample kernel；所有参数都是编译期常量。

    Args:
        threads: 一个 block 的线程数。
        batch: 轨迹数。
        samples: 每条轨迹的采样点数。
        dof: 关节数。
        knots: 优化变量控制点数。
        intervals: ``time`` 的区间数（``time`` 有 ``intervals + 1`` 列）。
        spans_t: 时间律多项式表的区间数（上游固定 29）。
        count: 时间律系数个数（上游固定 32）。
        quadrature: Gauss–Legendre 求积点数（上游固定 6）。
        start_offset: 0 参考时间律（支撑含 4 个边界控制点），1 静态种子。
        table_len: index->float 查表长度。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    spans = knots + 3 - start_offset
    blocks = intervals // 32 + 1
    intervals_f = timeopt.f32(float(intervals))
    spans_t_f = timeopt.f32(float(spans_t))
    spans_f = timeopt.f32(float(spans))
    knots_plus_two = timeopt.f32(float(knots + 2))
    start_offset_f = timeopt.f32(float(start_offset))
    knot_dt = timeopt.f32(1.0 / spans)
    knot_dt_2 = timeopt.f32(knot_dt * knot_dt)
    knot_dt_3 = timeopt.f32(timeopt.f32(knot_dt * knot_dt) * knot_dt)
    nan_value = float("nan")

    @pl.simt.function
    def fmin_c(a, b):
        """C 的 ``fminf``：一侧为 NaN 时取另一侧。"""
        out = a
        if pl.simt.isnan(a):
            out = b
        else:
            if b < a:
                out = b
        return out

    @pl.simt.function
    def fmax_c(a, b):
        """C 的 ``fmaxf``：一侧为 NaN 时取另一侧。"""
        out = a
        if pl.simt.isnan(a):
            out = b
        else:
            if b > a:
                out = b
        return out

    @pl.simt.function
    def exact_sqrt(v):
        """逐位正确舍入的 ``sqrtf``（``pl.simt.sqrt`` 偏小 1 ulp）。"""
        s = pl.simt.sqrt(v)
        if pl.simt.isfinite(s):
            if s > 0.0:
                s = pl.simt.fma(pl.simt.fma(-s, s, v), 0.5 * pl.simt.rsqrt(v), s)
        return s

    @pl.simt.function
    def timing_span(s):
        """``min(spans_t - 1, max(0, int(s * spans_t)))``。

        ⚠️ 返回值**不能**再 ``pl.simt.cast(..., fp32)``：钳位时赋的 ``n = 0`` 是
        index 类型字面量，整个变量因此退化成 index，而 ``pl.simt.cast`` 从 index 出发
        一概被拒（实测报 ``does not support index -> fp32``）。要 ``float(span)``
        就查 ``index_f32`` 表。
        """
        n = pl.simt.cast(s * spans_t_f, int32)
        if n < 0:
            n = 0
        if n > spans_t - 1:
            n = spans_t - 1
        return n

    @pl.simt.function(max_threads=threads)
    def body(
        controls,
        start,
        goal,
        timing,
        polynomial,
        nodes,
        weights,
        time,
        requested,
        success,
        stationary,
        index_f32,
        output,
        progress,
    ):
        first = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for idx in pl.range(first, batch * samples, stride):
            b = idx // samples
            i = idx % samples
            req = requested[b, i]
            duration = time[b, intervals]
            # fmin_c / fmax_c 的第一个实参必须是**张量算出来的值**：helper 里对它调
            # ``pl.simt.isnan``，而字面量是 index 类型，谓词/cast 从 index 出发会被拒。
            # fminf / fmaxf 本身对称，所以把字面量放第二位不改语义。
            target = fmin_c(duration, fmax_c(req, 0.0))

            # --- 定位时间 cell：两级定步扫描（只做加法，下标恒非负） ---------------
            base = 0
            for c in pl.range(1, blocks):
                j = c * 32
                if time[b, j] <= target:
                    base = j
            lo = base
            for k in pl.range(1, 32):
                j = base + k
                if j <= intervals:
                    if time[b, j] <= target:
                        lo = j
            cell = lo
            if cell > intervals - 1:
                cell = intervals - 1

            left = index_f32[cell] / intervals_f
            right = index_f32[cell + 1] / intervals_f
            t_cell = time[b, cell]
            width = fmax_c(time[b, cell + 1] - t_cell, 1e-20)
            s = left + (right - left) * (target - t_cell) / width

            # --- 5 步安全 Newton，每步 6 点 Gauss-Legendre 求积 --------------------
            for _it in pl.range(0, 5):
                elapsed = 0.0
                for k in pl.range(0, quadrature):
                    sk = pl.simt.fma(s - left, nodes[k], left)
                    span = timing_span(sk)
                    localk = sk - index_f32[span] / spans_t_f
                    p0 = 0.0
                    p1 = 0.0
                    p2 = 0.0
                    p3 = 0.0
                    for m in pl.range(0, 4):
                        tm = timing[b, span + m]
                        p0 = pl.simt.fma(polynomial[span, 0, span + m], tm, p0)
                        p1 = pl.simt.fma(polynomial[span, 1, span + m], tm, p1)
                        p2 = pl.simt.fma(polynomial[span, 2, span + m], tm, p2)
                        p3 = pl.simt.fma(polynomial[span, 3, span + m], tm, p3)
                    xk = pl.simt.fma(
                        pl.simt.fma(pl.simt.fma(p0, localk, p1), localk, p2), localk, p3
                    )
                    elapsed = pl.simt.fma(pl.simt.rsqrt(fmax_c(xk, 1e-20)), weights[k], elapsed)
                span = timing_span(s)
                local = s - index_f32[span] / spans_t_f
                a0 = 0.0
                a1 = 0.0
                a2 = 0.0
                a3 = 0.0
                for m in pl.range(0, 4):
                    tm = timing[b, span + m]
                    a0 = pl.simt.fma(polynomial[span, 0, span + m], tm, a0)
                    a1 = pl.simt.fma(polynomial[span, 1, span + m], tm, a1)
                    a2 = pl.simt.fma(polynomial[span, 2, span + m], tm, a2)
                    a3 = pl.simt.fma(polynomial[span, 3, span + m], tm, a3)
                xs = pl.simt.fma(pl.simt.fma(pl.simt.fma(a0, local, a1), local, a2), local, a3)
                residual = pl.simt.fma(s - left, elapsed, t_cell) - target
                s = fmax_c(
                    left, fmin_c(right, pl.simt.fma(-residual, exact_sqrt(fmax_c(xs, 1e-20)), s))
                )
            if target <= 0.0:
                s = 0.0
            else:
                if target >= duration:
                    s = 1.0

            # --- s 处的时间律状态 -------------------------------------------------
            span = timing_span(s)
            local = s - index_f32[span] / spans_t_f
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            a3 = 0.0
            for m in pl.range(0, 4):
                tm = timing[b, span + m]
                a0 = pl.simt.fma(polynomial[span, 0, span + m], tm, a0)
                a1 = pl.simt.fma(polynomial[span, 1, span + m], tm, a1)
                a2 = pl.simt.fma(polynomial[span, 2, span + m], tm, a2)
                a3 = pl.simt.fma(polynomial[span, 3, span + m], tm, a3)
            x = pl.simt.fma(pl.simt.fma(pl.simt.fma(a0, local, a1), local, a2), local, a3)
            x_s = pl.simt.fma(pl.simt.fma(3.0 * a0, local, 2.0 * a1), local, a2)
            x_ss = pl.simt.fma(6.0 * a0, local, 2.0 * a1)
            speed = exact_sqrt(fmax_c(x, 0.0))

            coordinate = s * spans_f
            progress[b, i] = fmin_c(
                fmax_c(((coordinate + start_offset_f) - 1.0) / knots_plus_two, 0.0), 1.0
            )
            segment = pl.simt.cast(coordinate, int32)
            if segment > spans - 1:
                segment = spans - 1
            t = coordinate - index_f32[segment]

            # --- BSplineBasisPolynomial<3> 的四组基函数 ---------------------------
            t2 = t * t
            t3 = t2 * t
            one_t = 1.0 - t
            pos0 = ((one_t * one_t) * one_t) / 6.0
            pos1 = ((3.0 * t3 - 6.0 * t2) + 4.0) / 6.0
            pos2 = (((-3.0 * t3 + 3.0 * t2) + 3.0 * t) + 1.0) / 6.0
            pos3 = t3 / 6.0
            # vel0 / acc0 / jerk0 不出现：导数窗口的首项是 centered[0] == 0。
            vel1 = (9.0 * t2 - 12.0 * t) / 6.0
            vel2 = ((-9.0 * t2 + 6.0 * t) + 3.0) / 6.0
            vel3 = (3.0 * t2) / 6.0
            acc1 = (18.0 * t - 12.0) / 6.0
            acc2 = (-18.0 * t + 6.0) / 6.0
            acc3 = (6.0 * t) / 6.0

            invalid = 0
            if success[b] == 0:
                invalid = 1
            if pl.simt.isnan(req):
                invalid = 1
            if pl.simt.isinf(req):
                invalid = 1
            tail = 0
            if req < 0.0:
                tail = 1
            if req > duration:
                tail = 1
            if stationary[b] != 0:
                tail = 1

            for j in pl.range(0, dof):
                ci = segment + start_offset
                if ci < 4:
                    s0 = start[b, ci, j]
                else:
                    if ci >= knots + 3:
                        s0 = goal[b, j]
                    else:
                        # ``ci - 4`` 只在 ci >= 4 的分支里算：index 是无符号的，
                        # 负的中间值会回绕（见 timeopt_correct_reduce 的说明）。
                        s0 = controls[b, ci - 4, j]
                ci = segment + start_offset + 1
                if ci < 4:
                    s1 = start[b, ci, j]
                else:
                    if ci >= knots + 3:
                        s1 = goal[b, j]
                    else:
                        # ``ci - 4`` 只在 ci >= 4 的分支里算：index 是无符号的，
                        # 负的中间值会回绕（见 timeopt_correct_reduce 的说明）。
                        s1 = controls[b, ci - 4, j]
                ci = segment + start_offset + 2
                if ci < 4:
                    s2 = start[b, ci, j]
                else:
                    if ci >= knots + 3:
                        s2 = goal[b, j]
                    else:
                        # ``ci - 4`` 只在 ci >= 4 的分支里算：index 是无符号的，
                        # 负的中间值会回绕（见 timeopt_correct_reduce 的说明）。
                        s2 = controls[b, ci - 4, j]
                ci = segment + start_offset + 3
                if ci < 4:
                    s3 = start[b, ci, j]
                else:
                    if ci >= knots + 3:
                        s3 = goal[b, j]
                    else:
                        # ``ci - 4`` 只在 ci >= 4 的分支里算：index 是无符号的，
                        # 负的中间值会回绕（见 timeopt_correct_reduce 的说明）。
                        s3 = controls[b, ci - 4, j]
                c1 = s1 - s0
                c2 = s2 - s0
                c3 = s3 - s0
                p = pl.simt.fma(s0, pos0, 0.0)
                p = pl.simt.fma(s1, pos1, p)
                p = pl.simt.fma(s2, pos2, p)
                p = pl.simt.fma(s3, pos3, p)
                # 导数用"减去首控制点"的窗口（上游 centered），首项恒为 0。
                v = 0.0
                v = pl.simt.fma(c1, vel1, v)
                v = pl.simt.fma(c2, vel2, v)
                v = pl.simt.fma(c3, vel3, v)
                a = 0.0
                a = pl.simt.fma(c1, acc1, a)
                a = pl.simt.fma(c2, acc2, a)
                a = pl.simt.fma(c3, acc3, a)
                jk = 0.0
                jk = pl.simt.fma(c1, 3.0, jk)
                jk = pl.simt.fma(c2, -3.0, jk)
                jk = pl.simt.fma(c3, 1.0, jk)
                v = v / knot_dt
                a = a / knot_dt_2
                jk = jk / knot_dt_3
                o0 = p
                o1 = v * speed
                o2 = pl.simt.fma(a, x, (0.5 * v) * x_s)
                o3 = speed * pl.simt.fma(
                    0.5 * v, x_ss, pl.simt.fma(jk, x, (1.5 * a) * x_s)
                )
                if invalid == 1:
                    output[0, b, i, j] = nan_value
                    output[1, b, i, j] = nan_value
                    output[2, b, i, j] = nan_value
                    output[3, b, i, j] = nan_value
                else:
                    output[0, b, i, j] = o0
                    if tail == 1:
                        output[1, b, i, j] = 0.0
                        output[2, b, i, j] = 0.0
                        output[3, b, i, j] = 0.0
                    else:
                        output[1, b, i, j] = o1
                        output[2, b, i, j] = o2
                        output[3, b, i, j] = o3

    @pl.jit(
        name=f"curobo_timeopt_sample_{_SHA}_t{threads}_b{batch}n{samples}d{dof}k{knots}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        controls: pl.Tensor[[batch, knots, dof], fp32],
        start: pl.Tensor[[batch, 4, dof], fp32],
        goal: pl.Tensor[[batch, dof], fp32],
        timing: pl.Tensor[[batch, count], fp32],
        polynomial: pl.Tensor[[spans_t, 4, count], fp32],
        nodes: pl.Tensor[[quadrature], fp32],
        weights: pl.Tensor[[quadrature], fp32],
        time: pl.Tensor[[batch, intervals + 1], fp32],
        requested: pl.Tensor[[batch, samples], fp32],
        success: pl.Tensor[[batch], int32],
        stationary: pl.Tensor[[batch], int32],
        index_f32: pl.Tensor[[table_len], fp32],
        output: pl.Tensor[[4, batch, samples, dof], fp32],
        progress: pl.Tensor[[batch, samples], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    controls,
                    start,
                    goal,
                    timing,
                    polynomial,
                    nodes,
                    weights,
                    time,
                    requested,
                    success,
                    stationary,
                    index_f32,
                    output,
                    progress,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
SAMPLE_SOURCE_SHA = "5f07a86d37c5d783"

pypto.register("timeopt_sample", _build, SAMPLE_SOURCE_SHA)
pypto.assert_fresh("timeopt_sample")

_make_kernel = lru_cache(maxsize=8)(_build)


def launch(
    controls,
    start,
    goal,
    timing,
    polynomial,
    nodes,
    weights,
    time,
    requested,
    success,
    stationary,
    output,
    progress,
    start_offset,
):
    """一次启动完成全部 ``(batch, 采样点)`` 的采样，原地写 ``output`` 与 ``progress``。

    参数语义与 :func:`cannrobo.backends.torch_ref.trajectory_timeopt.sample` 完全一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求，
            或样条阶数不是 3（支撑宽度必须是 4）。
    """
    timeopt.require_available()
    batch, knots, dof = (int(v) for v in controls.shape)
    samples = int(requested.shape[1])
    intervals = int(time.shape[1]) - 1
    spans_t, support, count = (int(v) for v in polynomial.shape)
    quadrature = int(nodes.shape[0])
    if int(start.shape[1]) != 4 or support != 4:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_sample: 只支持三次样条（支撑宽度 4），"
            f"start 是 {int(start.shape[1])}、polynomial 是 {support}"
        )
    if intervals < 1:
        raise RuntimeError(f"cannrobo.pypto.timeopt_sample: time 至少要 2 列，实际 {intervals + 1}")
    device = controls.device
    table_len = max(intervals + 2, spans_t, knots + 3, 32)
    kernel = _make_kernel(
        THREADS,
        batch,
        samples,
        dof,
        knots,
        intervals,
        spans_t,
        count,
        quadrature,
        int(start_offset),
        table_len,
    )
    kernel[None, timeopt.workers(batch * samples, THREADS)](
        timeopt.check(controls, "controls", batch * knots * dof, (batch, knots, dof)),
        timeopt.check(start, "start", batch * 4 * dof, (batch, 4, dof)),
        timeopt.check(goal, "goal", batch * dof, (batch, dof)),
        timeopt.check(timing, "timing", batch * count, (batch, count)),
        timeopt.check(polynomial, "polynomial", spans_t * 4 * count, (spans_t, 4, count)),
        timeopt.check(nodes, "nodes", quadrature, (quadrature,)),
        timeopt.check(weights, "weights", quadrature, (quadrature,)),
        timeopt.check(time, "time", batch * (intervals + 1), (batch, intervals + 1)),
        timeopt.check(requested, "requested", batch * samples, (batch, samples)),
        timeopt.flags_to_int32(success, "success", batch, device),
        timeopt.flags_to_int32(stationary, "stationary", batch, device),
        timeopt.index_table(table_len, device),
        timeopt.check(output, "output", 4 * batch * samples * dof, (4, batch, samples, dof)),
        timeopt.check(progress, "progress", batch * samples, (batch, samples)),
    )
    timeopt.STATS["sample"] += 1


__all__ = ["SAMPLE_SOURCE_SHA", "THREADS", "launch"]
