# SPDX-License-Identifier: Apache-2.0
"""B 样条反向（轨迹各阶导数的梯度 → 控制点）的 PyPTO-Pro kernel（仅 npu 设备）。

复刻上游 ``bspline_backward_kernel``（``bspline_gradient_util.cuh`` + ``bspline_kernel.cuh``），
设计稿是 :mod:`cannrobo.metal.bspline` 的 ``bspline_backward``。累加语义的完整说明见
:func:`cannrobo.backends.torch_ref.trajectory.launch_bspline_interpolation_backward_kernel`
的 docstring，这里只记实现。

## 设计说明

**工作单元**：一个 SIMT 线程负责一个 ``(batch, 控制点, dof)``，即 ``batch * n_knots * dof``
个独立行（franka 真实规模 4×16×7 = 448 行）。段内 ``steps`` 个插值点在线程内串行相加
（上游是 warp 内 shuffle 树求和）。线程只写 ``out_grad_knots[tid]``，**没有原子操作**——
上游 CUDA 版也是这个分解，所以这里不需要像自碰撞那样换所有权。

**倒序配对**：控制点 k 出现在第 ``k+1+j`` 段的支撑位置 ``S-1-j``，所以第 j 个梯度与
``basis[S-1-j]`` 配对（``dot_product_reverse``）。四阶导数共用一个 i 循环，各自一条
``S`` 次 fma 链，然后按 ``1 / dt / dt^2 / dt^3`` 缩放后相加——加法的结合顺序与上游
``sum_pos + (sum_vel/kdt) + (sum_acc/kdt2) + (sum_jerk/kdt3)`` 逐字一致。

**复制终点的前缀和**：``!use_goal && k == n_knots-1`` 时上游做
``for i in 1..S-1: for x < i: g[x] += g[i]``，等价于 ``g'[x] = g[x] + g[x+1] + ... + g[S-1]``
（**升序**累加、用原始值——外层按 i 升序，而 ``g[i]`` 只会被 ``i' > i`` 的那一轮改写，
所以用到它时还没被改）。SIMT 里没有线程局部数组，所以 ``g'[x]`` 用一个内层
``pl.range(x+1, S)`` 重新读 GM 现算：每个 x 多读 ``(S-1-x) × 4`` 个值，S=4 时总共多 24 次
标量读，而且只在最后一个控制点那一行发生。这是"**用重复读换掉线程局部数组**"——
SIMT 直通 GM 路线下没有 UB，重算比落 GM 暂存便宜。

**``steps`` 是编译期常量**（由 ``padded_horizon / n_knots / degree`` 决定），调用方在 host
侧已经校验 ``horizon >= 5`` 与 ``steps >= 1``，所以设备侧不需要除零保护。``float(i)`` 仍然
走 ``index_f32`` 查表（SIMT 的 ``pl.simt.cast`` 不接受 ``index`` 源）。

**越界判定保留**：``offset_h_idx < extended_horizon`` 在这个参数化下恒为真
（最大 ``(n_knots+S)*steps - 1``），但照抄上游留着——判据便宜，省下一次"为什么可以删"的论证。

**不能写 ``from __future__ import annotations``**，``assert_fresh`` 只在导入期调用：
原因同 :mod:`cannrobo.pypto.bspline`。**验证边界**同上。
"""

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import bspline_common as bc

#: 一个 block 的线程数。``items = batch * n_knots * dof``（franka 真实规模 4×16×7 = 448 行），
#: 按 ``workers = min(vector_core_num, ceil(items / threads))`` 取 64 → 7 个核；取 512 只有 1 个。
#: 这个规模完全被 ~80 µs 的启动地板支配，扫宽度量不出差异，所以按规律选。
THREADS = 64


def _build(batch, padded_horizon, dof, n_knots, degree, n_dt, n_impl, use_fma):
    """造一个反向 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        batch: 轨迹条数 B。
        padded_horizon: ``horizon + 1``。
        dof: 关节数。
        n_knots: 控制点个数。
        degree: 样条阶数 3/4/5。
        n_dt: ``traj_dt`` 的元素数。
        n_impl: 隐式终点标志张量的元素数。
        use_fma: 累加链写成 ``pl.simt.fma`` 还是字面的 ``a * b + c``。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    support = degree + 1
    horizon = padded_horizon - 1
    steps = horizon // (n_knots + support)
    extended_horizon = (n_knots + support) * steps
    grad_rows = batch * padded_horizon * dof
    num_rows = batch * n_knots * dof
    n_index = padded_horizon + 1

    @pl.simt.function
    def mul_add(a, b, c):
        return pl.simt.fma(a, b, c)

    @pl.simt.function
    def mul_add_plain(a, b, c):
        return a * b + c

    madd = mul_add if use_fma else mul_add_plain

    @pl.simt.function
    def basis_at(coeff, factor, i, t, order):
        """``order`` 阶基函数的第 ``i`` 项，与 :mod:`cannrobo.pypto.bspline` 同一份算法。"""
        acc = 0.0
        for j in pl.range(0, support - order):
            power = factor[order, j]
            for _m in pl.range(0, degree - j - order):
                power = power * t
            acc = madd(coeff[i, j], power, acc)
        return acc

    @pl.simt.function
    def load_grad(source, base, offset_h, skip):
        """读第 ``offset_h`` 个时间步的梯度；越界或隐式终点边界给 0（复刻 ``load_gradients``）。"""
        value = 0.0
        if skip == 0 and offset_h < extended_horizon:
            value = source[base + offset_h * dof]
        return value

    @pl.simt.function
    def suffix_sum(source, base, h_offset, index, skip):
        """``g'[index] = g[index] + g[index+1] + ... + g[S-1]``（升序累加、用原始值）。

        复制终点模式下最后一个控制点被复制进尾部窗口，上游的
        ``for i in 1..S-1: for x < i: g[x] += g[i]`` 恰好等价于这条后缀和。
        """
        total = load_grad(source, base, h_offset + index * steps, skip)
        for x in pl.range(index + 1, support):
            total = total + load_grad(source, base, h_offset + x * steps, skip)
        return total

    @pl.simt.function(max_threads=THREADS)
    def body(
        out_grad_knots,
        grad_position,
        grad_velocity,
        grad_acceleration,
        grad_jerk,
        traj_dt,
        dt_index,
        implicit,
        basis_coeff,
        order_factor,
        index_f32,
    ):
        steps_f = index_f32[steps]
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for tid in pl.range(start, num_rows, stride):
            kd = tid // dof
            d = tid - kd * dof
            b = kd // n_knots
            knot_idx = kd - b * n_knots

            dt_offset = dt_index[b]
            use_goal = pl.simt.cast(implicit[dt_offset], int32)
            knot_dt = traj_dt[dt_offset] * steps_f
            knot_dt_2 = knot_dt * knot_dt
            knot_dt_3 = knot_dt * knot_dt * knot_dt

            # 隐式终点模式下 k >= n_knots-1 的控制点不参与前向，全部梯度置 0。
            skip = 0
            if use_goal != 0 and knot_idx >= n_knots - 1:
                skip = 1
            replicate = 0
            if use_goal == 0 and knot_idx == n_knots - 1:
                replicate = 1

            base = b * padded_horizon * dof + d
            total = 0.0
            for interpolation_idx in pl.range(0, steps):
                h_idx = (knot_idx + degree) * steps + interpolation_idx
                t_mod = index_f32[h_idx] / steps_f - index_f32[h_idx // steps]
                h_offset = (knot_idx + 1) * steps + interpolation_idx

                # 复制终点时补的那个时间步 h = horizon 的位置梯度，只在第一个插值点加一次。
                extra_position = 0.0
                if replicate != 0 and interpolation_idx == 0:
                    extra_position = grad_position[base + horizon * dof]

                sum_position = 0.0
                sum_velocity = 0.0
                sum_acceleration = 0.0
                sum_jerk = 0.0
                for i in pl.range(0, support):
                    offset_h = h_offset + i * steps
                    if replicate != 0:
                        g_position = suffix_sum(grad_position, base, h_offset, i, skip)
                        g_velocity = suffix_sum(grad_velocity, base, h_offset, i, skip)
                        g_acceleration = suffix_sum(
                            grad_acceleration, base, h_offset, i, skip
                        )
                        g_jerk = suffix_sum(grad_jerk, base, h_offset, i, skip)
                        g_position = g_position + extra_position
                    else:
                        g_position = load_grad(grad_position, base, offset_h, skip)
                        g_velocity = load_grad(grad_velocity, base, offset_h, skip)
                        g_acceleration = load_grad(grad_acceleration, base, offset_h, skip)
                        g_jerk = load_grad(grad_jerk, base, offset_h, skip)
                    # 倒序配对：第 i 个梯度乘 basis[S-1-i]。
                    reverse = support - 1 - i
                    sum_position = madd(
                        g_position,
                        basis_at(basis_coeff, order_factor, reverse, t_mod, 0),
                        sum_position,
                    )
                    sum_velocity = madd(
                        g_velocity,
                        basis_at(basis_coeff, order_factor, reverse, t_mod, 1),
                        sum_velocity,
                    )
                    sum_acceleration = madd(
                        g_acceleration,
                        basis_at(basis_coeff, order_factor, reverse, t_mod, 2),
                        sum_acceleration,
                    )
                    sum_jerk = madd(
                        g_jerk,
                        basis_at(basis_coeff, order_factor, reverse, t_mod, 3),
                        sum_jerk,
                    )
                total = total + (
                    ((sum_position + sum_velocity / knot_dt) + sum_acceleration / knot_dt_2)
                    + sum_jerk / knot_dt_3
                )
            out_grad_knots[tid] = total

    @pl.jit(
        name=f"curobo_bspline_bwd_{_SHA}_t{THREADS}_b{batch}h{padded_horizon}d{dof}"
        f"k{n_knots}g{degree}m{n_dt}i{n_impl}f{int(use_fma)}"
    )
    def kernel(
        out_grad_knots: pl.Tensor[[num_rows], fp32],
        grad_position: pl.Tensor[[grad_rows], fp32],
        grad_velocity: pl.Tensor[[grad_rows], fp32],
        grad_acceleration: pl.Tensor[[grad_rows], fp32],
        grad_jerk: pl.Tensor[[grad_rows], fp32],
        traj_dt: pl.Tensor[[n_dt], fp32],
        dt_index: pl.Tensor[[batch], int32],
        implicit: pl.Tensor[[n_impl], uint8],
        basis_coeff: pl.Tensor[[support, support], fp32],
        order_factor: pl.Tensor[[4, support], fp32],
        index_f32: pl.Tensor[[n_index], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=THREADS,
                args=(
                    out_grad_knots,
                    grad_position,
                    grad_velocity,
                    grad_acceleration,
                    grad_jerk,
                    traj_dt,
                    dt_index,
                    implicit,
                    basis_coeff,
                    order_factor,
                    index_f32,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（治"改体不改名复用旧二进制"）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
BACKWARD_SOURCE_SHA = "4cd78fcd37fff0c1"

pypto.register("bspline_backward", _build, BACKWARD_SOURCE_SHA)
pypto.assert_fresh("bspline_backward")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch_backward(
    out_grad_position,
    grad_position,
    grad_velocity,
    grad_acceleration,
    grad_jerk,
    traj_dt,
    dt_idx,
    use_implicit_goal_state,
    batch_size,
    padded_horizon,
    dof,
    n_knots,
    degree,
):
    """B 样条反向，对应上游 ``bspline_backward_kernel``（一次 kernel 启动）。

    调用方（``torch_ref.trajectory``）负责先校验 ``horizon >= 5`` 与每段步数 ``>= 1``。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / dtype / 连续 / 元素数。
        ValueError: 阶数不在 3/4/5 里。
    """
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.bspline_backward: PyPTO-Pro 不可用")
    bc.support_size(degree)
    num_rows = batch_size * n_knots * dof
    grad_rows = batch_size * padded_horizon * dof
    if num_rows == 0:
        return

    device = grad_position.device
    out_grad = bc.out_f32(out_grad_position, "out_grad_position", num_rows)
    g_position = bc.flat_f32(grad_position, "grad_position", grad_rows)
    g_velocity = bc.flat_f32(grad_velocity, "grad_velocity", grad_rows)
    g_acceleration = bc.flat_f32(grad_acceleration, "grad_acceleration", grad_rows)
    g_jerk = bc.flat_f32(grad_jerk, "grad_jerk", grad_rows)
    dt_src = bc.flat_f32(traj_dt, "traj_dt", 1)
    dt_i = bc.flat_i32(dt_idx, "dt_idx", batch_size)
    impl = bc.flat_u8(use_implicit_goal_state, "use_implicit_goal_state", 1)
    basis_coeff, _fixed_coeff, order_factor = bc.tables(degree, device)
    index_table = bc.index_f32(padded_horizon + 1, device)

    kernel = _make_kernel(
        batch_size,
        padded_horizon,
        dof,
        n_knots,
        degree,
        dt_src.numel(),
        impl.numel(),
        bool(bc.USE_FMA),
    )
    kernel[None, bc.workers(num_rows, THREADS)](
        out_grad,
        g_position,
        g_velocity,
        g_acceleration,
        g_jerk,
        dt_src,
        dt_i,
        impl,
        basis_coeff,
        order_factor,
        index_table,
    )
    bc.STATS["bspline_backward"] += 1
    bc.CALLS["backward"] += 1


__all__ = ["BACKWARD_SOURCE_SHA", "THREADS", "launch_backward"]
