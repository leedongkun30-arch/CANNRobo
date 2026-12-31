# SPDX-License-Identifier: Apache-2.0
"""``fused_assemble``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

每轮 IRLS 调一次，是整个 pose 规划里派发量最大的一块。

## 设计说明

**工作单元**：一个 SIMT 线程拥有一个 ``(batch, tile)``，在线程内串行扫 tile 的 64 条记录、
每条记录的 4 个 family，把 16 个 ``partials`` 累加在寄存器里，最后写
``partials[b, tile, :]``。线程**只写自己 tile 的那 16 个 float**，以及自己这 64 条记录的
``row_state`` / ``jacobian`` 行——没有任何原子操作，结果与 worker 数无关、逐次可复现。

**为什么不每条记录一个线程**：``partials`` 是 per-tile 的归约结果。CUDA 用 256 线程
（= 64 记录 × 4 family）的 shuffle 树把它归约掉；950PR 没有 lane shift 指令，跨 lane 搬
数据 15–20 ns 而算术 0.3 ns，log 深度归约实测比串行慢（``docs/pypto-notes.md`` §4.2）。
拆成"每记录一个线程写暂存 + 第二个 kernel 归约"要多付一次启动（40–90 µs，和本 kernel
的设备时间同量级）和一块 ``B×tiles×64×16`` 的 GM 暂存。并行度由
``items = batch × tiles`` 提供（franka pose 规划实测 4 × 87 = 348）。

**求和顺序**：线程内按 ``记录 0..63 × family 0..3``（即 CUDA 的 ``threadIdx.x`` 顺序）串行
累加，而 CUDA 是同一组叶子上的二叉树。256 项的串行和与树和在 fp32 下差 ulp 量级；
Hessian 项是同号加权外积、量级 1e-2，实测偏差远小于 golden 的 ``atol=1e-5``（见 §12）。

**内存**：零 UB 占用（SIMT 直通 GM）。线程内活跃约 40 个 fp32 寄存器
（16 个累加器 + 4 个时间律系数 + 每条记录的 4 个行向量）。

**特化**：``(threads, batch, tiles, points, duration_points, dof, initialize)`` 全是闭包
常量（SIMT 形参必须静态 shape），按 :func:`functools.lru_cache` 缓存编译产物。
``initialize`` 只有首轮为真，所以一次求解最多编两份。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``pl.simt.min/max`` 配不上字面量、``min``/``max`` builtins 不可用）
# 与解析器友好的嵌套 if 都是故意的，见模块 docstring。
# ruff: noqa: SIM102

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto import timeopt

#: 允许基准覆盖 block 宽度。默认按 tile 数和运行时核预算选取，上限沿用原来的 8。
#: 每个线程仍按原顺序独占一个 tile，实测见 docs/perf.md 昇腾第十九轮。
THREADS = None


def _build(threads, batch, tiles, points, duration_points, dof, initialize):
    """造一个 assemble kernel；所有参数都是编译期常量。

    Args:
        threads: 一个 block 的线程数（进 kernel 名）。
        batch: 轨迹数 ``B``。
        tiles: tile 数 ``T``；记录数 ``N = 64 T``。
        points: 采样网格点数（``basis`` 的中间维）。
        duration_points: 时长记录数，目标函数 ``mean(rsqrt(x))`` 的分母。
        dof: 关节数。
        initialize: 首轮为真时对偶取 1e-4，否则沿上一轮的对偶方向走一步。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    size = tiles * 64
    weight_duration = timeopt.f32(1.0 / duration_points)

    @pl.simt.function
    def dot4(a0, a1, a2, a3, y0, y1, y2, y3):
        """``dot4``：先舍 ``a1*y1``，其余三项按 fma 融合（与上游 nvcc 的收缩一致）。"""
        acc = a1 * y1
        acc = pl.simt.fma(a0, y0, acc)
        acc = pl.simt.fma(a2, y2, acc)
        return pl.simt.fma(a3, y3, acc)

    @pl.simt.function
    def exact_sqrt(v):
        """逐位正确舍入的 ``sqrtf``。

        ``pl.simt.sqrt`` 在 950PR 上有约 1 ulp 误差（探针：16384 个随机样本里只有 80%
        等于正确舍入值，偏小 1 ulp）。加加速度约束的 slack 是 ``1 ± root*value``（两项
        近乎抵消，实测抵消到 1.5e-4），root 的 1 ulp 会被放大 6700 倍，直接把
        ``partials`` 顶到 golden 容差的 7.8 倍。用 fma 做一次残差修正后
        **4096/4096 等于 fp64 舍入值**（golden 的 root 也正是这个值）。

        ``s`` 非有限或为 0 时不修正：那时 ``rsqrt`` 是 inf / NaN，``fma(0, inf, 0)``
        会把 0 变成 NaN。
        """
        s = pl.simt.sqrt(v)
        if pl.simt.isfinite(s):
            if s > 0.0:
                s = pl.simt.fma(pl.simt.fma(-s, s, v), 0.5 * pl.simt.rsqrt(v), s)
        return s

    @pl.simt.function
    def over_slack(num, den):
        """``num / fmaxf(den, 1e-12)``；``den`` 为 NaN 时取 1e-12（C 的 fmaxf 语义）。"""
        safe = 1e-12
        if den >= 1e-12:
            safe = den
        return num / safe

    @pl.simt.function
    def not_fine(v):
        """``!(v > 0 && isfinite(v))``，当 0/1 计数用。"""
        bad = 1.0
        if v > 0.0:
            if pl.simt.isfinite(v):
                bad = 0.0
        return bad

    @pl.simt.function
    def not_fine2(sp, sn):
        """``!(sp > 0 && isfinite(sp) && sn > 0 && isfinite(sn))``（成对约束共用一个计数）。"""
        bad = 1.0
        if sp > 0.0:
            if pl.simt.isfinite(sp):
                if sn > 0.0:
                    if pl.simt.isfinite(sn):
                        bad = 0.0
        return bad

    @pl.simt.function
    def next_dual(prev, direction, accepted, dual_step):
        """``fused_dual``：首轮 1e-4；否则上一步被接受就沿对偶方向走一步并下限 1e-12。"""
        if initialize:
            out = 1e-4
        else:
            out = prev
            if accepted != 0.0:
                candidate = pl.simt.fma(dual_step, direction, prev)
                out = 1e-12
                if candidate >= 1e-12:
                    out = candidate
        return out

    @pl.simt.function(max_threads=threads)
    def body(meta, offsets, basis, rows, bounds, state, row_state, jacobian, partials):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for idx in pl.range(start, batch * tiles, stride):
            b = idx // tiles
            tile = idx % tiles
            first = offsets[tile]
            scale = state[b, 0]
            dual_step = state[b, 4]
            accepted = state[b, 5]
            y0 = state[b, 16 + first]
            y1 = state[b, 17 + first]
            y2 = state[b, 18 + first]
            y3 = state[b, 19 + first]
            g0 = 0.0
            g1 = 0.0
            g2 = 0.0
            g3 = 0.0
            h0 = 0.0
            h1 = 0.0
            h2 = 0.0
            h3 = 0.0
            h4 = 0.0
            h5 = 0.0
            h6 = 0.0
            h7 = 0.0
            h8 = 0.0
            h9 = 0.0
            invalid = 0.0
            for r in pl.range(0, 64):
                local = tile * 64 + r
                kind = meta[local, 0]
                item = meta[local, 1]

                # --- family 0：平方速度行（关节记录）/ 正控制行 --------------------
                if kind <= 1:
                    v00 = rows[0, b, local, 0]
                    v01 = rows[0, b, local, 1]
                    v02 = rows[0, b, local, 2]
                    v03 = rows[0, b, local, 3]
                    value0 = dot4(v00, v01, v02, v03, y0, y1, y2, y3)
                    bound0 = 1.0
                    if kind == 1:
                        bound0 = 0.0
                    slack0 = bound0 - value0
                    dual0 = next_dual(
                        row_state[1, 0, b, local], row_state[3, 0, b, local], accepted, dual_step
                    )
                    row_state[1, 0, b, local] = dual0
                    row_state[0, 0, b, local] = slack0
                    invalid = invalid + not_fine(slack0)
                    w = over_slack(dual0, slack0)
                    t = w * v00
                    h0 = pl.simt.fma(t, v00, h0)
                    t = w * v01
                    h1 = pl.simt.fma(t, v00, h1)
                    h2 = pl.simt.fma(t, v01, h2)
                    t = w * v02
                    h3 = pl.simt.fma(t, v00, h3)
                    h4 = pl.simt.fma(t, v01, h4)
                    h5 = pl.simt.fma(t, v02, h5)
                    t = w * v03
                    h6 = pl.simt.fma(t, v00, h6)
                    h7 = pl.simt.fma(t, v01, h7)
                    h8 = pl.simt.fma(t, v02, h8)
                    h9 = pl.simt.fma(t, v03, h9)

                # --- family 1/2/3：加速度、力矩、加加速度（只有关节记录） -----------
                if kind == 0:
                    point = item // dof
                    n0 = basis[0, point, 0]
                    n1 = basis[0, point, 1]
                    n2 = basis[0, point, 2]
                    n3 = basis[0, point, 3]
                    x = scale * dot4(n0, n1, n2, n3, y0, y1, y2, y3)
                    root = exact_sqrt(x)

                    # family 1：加速度（正负成对，单位上界）
                    a10 = rows[1, b, local, 0]
                    a11 = rows[1, b, local, 1]
                    a12 = rows[1, b, local, 2]
                    a13 = rows[1, b, local, 3]
                    value1 = dot4(a10, a11, a12, a13, y0, y1, y2, y3)
                    sp = 1.0 - value1
                    sn = 1.0 + value1
                    dp = next_dual(
                        row_state[1, 1, b, local], row_state[3, 1, b, local], accepted, dual_step
                    )
                    dn = next_dual(
                        row_state[1, 2, b, local], row_state[3, 2, b, local], accepted, dual_step
                    )
                    row_state[1, 1, b, local] = dp
                    row_state[1, 2, b, local] = dn
                    row_state[0, 1, b, local] = sp
                    row_state[0, 2, b, local] = sn
                    invalid = invalid + not_fine2(sp, sn)
                    w = over_slack(dp, sp) + over_slack(dn, sn)
                    t = w * a10
                    h0 = pl.simt.fma(t, a10, h0)
                    t = w * a11
                    h1 = pl.simt.fma(t, a10, h1)
                    h2 = pl.simt.fma(t, a11, h2)
                    t = w * a12
                    h3 = pl.simt.fma(t, a10, h3)
                    h4 = pl.simt.fma(t, a11, h4)
                    h5 = pl.simt.fma(t, a12, h5)
                    t = w * a13
                    h6 = pl.simt.fma(t, a10, h6)
                    h7 = pl.simt.fma(t, a11, h7)
                    h8 = pl.simt.fma(t, a12, h8)
                    h9 = pl.simt.fma(t, a13, h9)

                    # family 2：力矩（正负上界来自 bounds）
                    a20 = rows[2, b, local, 0]
                    a21 = rows[2, b, local, 1]
                    a22 = rows[2, b, local, 2]
                    a23 = rows[2, b, local, 3]
                    value2 = dot4(a20, a21, a22, a23, y0, y1, y2, y3)
                    sp = bounds[0, b, local] - value2
                    sn = bounds[1, b, local] + value2
                    dp = next_dual(
                        row_state[1, 3, b, local], row_state[3, 3, b, local], accepted, dual_step
                    )
                    dn = next_dual(
                        row_state[1, 4, b, local], row_state[3, 4, b, local], accepted, dual_step
                    )
                    row_state[1, 3, b, local] = dp
                    row_state[1, 4, b, local] = dn
                    row_state[0, 3, b, local] = sp
                    row_state[0, 4, b, local] = sn
                    invalid = invalid + not_fine2(sp, sn)
                    w = over_slack(dp, sp) + over_slack(dn, sn)
                    t = w * a20
                    h0 = pl.simt.fma(t, a20, h0)
                    t = w * a21
                    h1 = pl.simt.fma(t, a20, h1)
                    h2 = pl.simt.fma(t, a21, h2)
                    t = w * a22
                    h3 = pl.simt.fma(t, a20, h3)
                    h4 = pl.simt.fma(t, a21, h4)
                    h5 = pl.simt.fma(t, a22, h5)
                    t = w * a23
                    h6 = pl.simt.fma(t, a20, h6)
                    h7 = pl.simt.fma(t, a21, h7)
                    h8 = pl.simt.fma(t, a22, h8)
                    h9 = pl.simt.fma(t, a23, h9)

                    # family 3：加加速度。行乘 sqrt(scale*x) 后非线性，Jacobian 存起来
                    # 给 affine/bounds 用，Hessian 还要补一阶/二阶交叉项。
                    a30 = rows[3, b, local, 0]
                    a31 = rows[3, b, local, 1]
                    a32 = rows[3, b, local, 2]
                    a33 = rows[3, b, local, 3]
                    value3 = dot4(a30, a31, a32, a33, y0, y1, y2, y3)
                    cross = (0.5 * scale) / root
                    cv = cross * value3
                    j0 = pl.simt.fma(root, a30, cv * n0)
                    j1 = pl.simt.fma(root, a31, cv * n1)
                    j2 = pl.simt.fma(root, a32, cv * n2)
                    j3 = pl.simt.fma(root, a33, cv * n3)
                    jacobian[b, local, 0] = j0
                    jacobian[b, local, 1] = j1
                    jacobian[b, local, 2] = j2
                    jacobian[b, local, 3] = j3
                    v3 = root * value3
                    sp = 1.0 - v3
                    sn = 1.0 + v3
                    dp = next_dual(
                        row_state[1, 5, b, local], row_state[3, 5, b, local], accepted, dual_step
                    )
                    dn = next_dual(
                        row_state[1, 6, b, local], row_state[3, 6, b, local], accepted, dual_step
                    )
                    row_state[1, 5, b, local] = dp
                    row_state[1, 6, b, local] = dn
                    row_state[0, 5, b, local] = sp
                    row_state[0, 6, b, local] = sn
                    invalid = invalid + not_fine2(sp, sn)
                    w = over_slack(dp, sp) + over_slack(dn, sn)
                    t = w * j0
                    h0 = pl.simt.fma(t, j0, h0)
                    t = w * j1
                    h1 = pl.simt.fma(t, j0, h1)
                    h2 = pl.simt.fma(t, j1, h2)
                    t = w * j2
                    h3 = pl.simt.fma(t, j0, h3)
                    h4 = pl.simt.fma(t, j1, h4)
                    h5 = pl.simt.fma(t, j2, h5)
                    t = w * j3
                    h6 = pl.simt.fma(t, j0, h6)
                    h7 = pl.simt.fma(t, j1, h7)
                    h8 = pl.simt.fma(t, j2, h8)
                    h9 = pl.simt.fma(t, j3, h9)
                    second = (((-0.25 * scale) * scale) * value3) / (x * root)
                    diff = dp - dn
                    sn0 = second * n0
                    sn1 = second * n1
                    sn2 = second * n2
                    sn3 = second * n3
                    h0 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a30, n0, n0 * a30), sn0 * n0), h0
                    )
                    h1 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a31, n0, n1 * a30), sn1 * n0), h1
                    )
                    h2 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a31, n1, n1 * a31), sn1 * n1), h2
                    )
                    h3 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a32, n0, n2 * a30), sn2 * n0), h3
                    )
                    h4 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a32, n1, n2 * a31), sn2 * n1), h4
                    )
                    h5 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a32, n2, n2 * a32), sn2 * n2), h5
                    )
                    h6 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a33, n0, n3 * a30), sn3 * n0), h6
                    )
                    h7 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a33, n1, n3 * a31), sn3 * n1), h7
                    )
                    h8 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a33, n2, n3 * a32), sn3 * n2), h8
                    )
                    h9 = pl.simt.fma(
                        diff, pl.simt.fma(cross, pl.simt.fma(a33, n3, n3 * a33), sn3 * n3), h9
                    )

                # --- 时长记录：目标函数 mean(rsqrt(x)) 的梯度与 Hessian ------------
                if kind == 2:
                    d0 = basis[0, item, 0]
                    d1 = basis[0, item, 1]
                    d2 = basis[0, item, 2]
                    d3 = basis[0, item, 3]
                    z = 1e-20
                    zz = dot4(d0, d1, d2, d3, y0, y1, y2, y3)
                    if zz >= 1e-20:
                        z = zz
                    rz = pl.simt.rsqrt(z)
                    gg = ((-0.5 * weight_duration) * rz) / z
                    hh = (-1.5 * gg) / z
                    g0 = pl.simt.fma(gg, d0, g0)
                    g1 = pl.simt.fma(gg, d1, g1)
                    g2 = pl.simt.fma(gg, d2, g2)
                    g3 = pl.simt.fma(gg, d3, g3)
                    t = hh * d0
                    h0 = pl.simt.fma(t, d0, h0)
                    t = hh * d1
                    h1 = pl.simt.fma(t, d0, h1)
                    h2 = pl.simt.fma(t, d1, h2)
                    t = hh * d2
                    h3 = pl.simt.fma(t, d0, h3)
                    h4 = pl.simt.fma(t, d1, h4)
                    h5 = pl.simt.fma(t, d2, h5)
                    t = hh * d3
                    h6 = pl.simt.fma(t, d0, h6)
                    h7 = pl.simt.fma(t, d1, h7)
                    h8 = pl.simt.fma(t, d2, h8)
                    h9 = pl.simt.fma(t, d3, h9)

            partials[b, tile, 0] = g0
            partials[b, tile, 1] = g1
            partials[b, tile, 2] = g2
            partials[b, tile, 3] = g3
            partials[b, tile, 4] = h0
            partials[b, tile, 5] = h1
            partials[b, tile, 6] = h2
            partials[b, tile, 7] = h3
            partials[b, tile, 8] = h4
            partials[b, tile, 9] = h5
            partials[b, tile, 10] = h6
            partials[b, tile, 11] = h7
            partials[b, tile, 12] = h8
            partials[b, tile, 13] = h9
            partials[b, tile, 14] = 0.0
            partials[b, tile, 15] = invalid

    @pl.jit(
        name=f"curobo_timeopt_assemble_{_SHA}_t{threads}_b{batch}T{tiles}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        meta: pl.Tensor[[size, 2], int32],
        offsets: pl.Tensor[[tiles], int32],
        basis: pl.Tensor[[3, points, 4], fp32],
        rows: pl.Tensor[[4, batch, size, 4], fp32],
        bounds: pl.Tensor[[2, batch, size], fp32],
        state: pl.Tensor[[batch, 336], fp32],
        row_state: pl.Tensor[[4, 7, batch, size], fp32],
        jacobian: pl.Tensor[[batch, size, 4], fp32],
        partials: pl.Tensor[[batch, tiles, 16], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    meta,
                    offsets,
                    basis,
                    rows,
                    bounds,
                    state,
                    row_state,
                    jacobian,
                    partials,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名：改了函数体自动等于换了一个 kernel。
#: ⚠️ 不覆盖模块级 :data:`THREADS` 与形状，所以那些另外出现在名字里。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
ASSEMBLE_SOURCE_SHA = "4920b1c3046926c2"

pypto.register("timeopt_assemble", _build, ASSEMBLE_SOURCE_SHA)
pypto.assert_fresh("timeopt_assemble")

_make_kernel = lru_cache(maxsize=8)(_build)


def launch(
    meta,
    offsets,
    basis,
    rows,
    bounds,
    state,
    row_state,
    jacobian,
    partials,
    points,
    duration_points,
    dof,
    batch_size,
    tiles,
    initialize,
):
    """一次启动装配完全部 tile 的梯度 / 带状 Hessian，原地写 ``partials`` 等 buffer。

    参数语义与 ``torch_ref.timeopt_solver._kernel_assemble``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    batch, tiles_actual, size = timeopt.tile_layout(meta, offsets, partials)
    if batch != batch_size or tiles_actual != tiles:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_assemble: batch/tiles 与标量参数不符："
            f"张量 {batch}/{tiles_actual}，参数 {batch_size}/{tiles}"
        )
    threads = THREADS if THREADS is not None else cc.fill_threads(batch * tiles, high=8)
    kernel = _make_kernel(
        threads, batch, tiles, int(basis.shape[1]), int(duration_points), int(dof),
        bool(initialize),
    )
    kernel[None, timeopt.workers(batch * tiles, threads)](
        timeopt.check(meta, "meta", size * 2, (size, 2), torch.int32),
        timeopt.check(offsets, "offsets", tiles, (tiles,), torch.int32),
        timeopt.check(basis, "basis", 3 * int(basis.shape[1]) * 4, (3, int(basis.shape[1]), 4)),
        timeopt.check(rows, "rows", 4 * batch * size * 4, (4, batch, size, 4)),
        timeopt.check(bounds, "bounds", 2 * batch * size, (2, batch, size)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
        timeopt.check(row_state, "row_state", 4 * 7 * batch * size, (4, 7, batch, size)),
        timeopt.check(jacobian, "jacobian", batch * size * 4, (batch, size, 4)),
        timeopt.check(partials, "partials", batch * tiles * 16, (batch, tiles, 16)),
    )


__all__ = ["ASSEMBLE_SOURCE_SHA", "THREADS", "launch"]
