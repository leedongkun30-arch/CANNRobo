# SPDX-License-Identifier: Apache-2.0
"""``fused_affine``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

用预测步算仿射对偶方向、互补乘积、步长上界与校正右端的两部分。

## 设计说明

**工作单元**：一个线程一个 ``(batch, tile)``，线程内串行扫 64 条记录 × 4 个 family ×
每个 family 的 2 个约束面（family 0 只有 1 个面），把 16 个 ``partials``
（4 个仿射右端 + 4 个中心化右端 + 原始/对偶步长上界 + 4 个互补矩）累加在寄存器里。
只写自己 tile 的 16 个 float 与自己这 64 条记录的 ``row_state[AFFINE_PRODUCT]``，无原子操作。
切 kernel 边界的理由与 :mod:`cannrobo.pypto.timeopt_assemble` 相同（tile 归约必须在
线程内做，950PR 上 log 深度归约比串行慢）。

**求和顺序**：线程内按 ``记录 × family × sign``（CUDA 的 ``threadIdx.x`` 顺序 + 上游的
``for sign``）串行累加；步长上界取 ``fminf`` 与顺序无关。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``pl.simt.min/max`` 配不上字面量、``min``/``max`` builtins 不可用）
# 与解析器友好的嵌套 if 都是故意的，见模块 docstring。
# ruff: noqa: PLR1730

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto import timeopt

#: 允许基准覆盖 block 宽度。默认按 tile 数和运行时核预算选取，上限沿用原来的 16。
#: 每个线程仍按原顺序独占一个 tile，实测见 docs/perf.md 昇腾第十九轮。
THREADS = None

#: ``fused_infinity()``。
_INF = float("inf")


def _build(threads, batch, tiles):
    """造一个 affine kernel；``(threads, batch, tiles)`` 都是编译期常量。"""
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    size = tiles * 64

    @pl.simt.function
    def dot4(a0, a1, a2, a3, y0, y1, y2, y3):
        """``dot4``：先舍 ``a1*y1``，其余三项 fma 融合（与上游 nvcc 的收缩一致）。"""
        acc = a1 * y1
        acc = pl.simt.fma(a0, y0, acc)
        acc = pl.simt.fma(a2, y2, acc)
        return pl.simt.fma(a3, y3, acc)

    @pl.simt.function
    def safe_slack(s):
        """``fmaxf(s, 1e-12)``；``s`` 为 NaN 时取 1e-12。"""
        out = 1e-12
        if s >= 1e-12:
            out = s
        return out

    @pl.simt.function
    def boundary(value, delta):
        """``fused_boundary``：沿 ``delta`` 走到 ``value`` 归零的最大步长，上行方向取 +inf。"""
        out = _INF
        if delta < 0.0:
            d = -1e-30
            if delta < -1e-30:
                d = delta
            out = -value / d
        return out

    @pl.simt.function(max_threads=threads)
    def body(meta, offsets, rows, jacobian, state, row_state, partials):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for idx in pl.range(start, batch * tiles, stride):
            b = idx // tiles
            tile = idx % tiles
            first = offsets[tile]
            p0 = state[b, 144 + first]
            p1 = state[b, 145 + first]
            p2 = state[b, 146 + first]
            p3 = state[b, 147 + first]
            r0 = 0.0
            r1 = 0.0
            r2 = 0.0
            r3 = 0.0
            c0 = 0.0
            c1 = 0.0
            c2 = 0.0
            c3 = 0.0
            m0 = 0.0
            m1 = 0.0
            m2 = 0.0
            m3 = 0.0
            ap = _INF
            ad = _INF
            for rec in pl.range(0, 64):
                local = tile * 64 + rec
                kind = meta[local, 0]

                # --- family 0：单面（关节与正控制记录都有） ------------------------
                if kind <= 1:
                    a0 = rows[0, b, local, 0]
                    a1 = rows[0, b, local, 1]
                    a2 = rows[0, b, local, 2]
                    a3 = rows[0, b, local, 3]
                    ds = -dot4(a0, a1, a2, a3, p0, p1, p2, p3)
                    s = row_state[0, 0, b, local]
                    dual = row_state[1, 0, b, local]
                    safe = safe_slack(s)
                    dl = pl.simt.fma(-(dual / safe), ds, -dual)
                    product = ds * dl
                    row_state[2, 0, b, local] = product
                    bp = boundary(s, ds)
                    if bp < ap:
                        ap = bp
                    bd = boundary(dual, dl)
                    if bd < ad:
                        ad = bd
                    left = product / safe
                    right = 1.0 / safe
                    m0 = pl.simt.fma(s, dual, m0)
                    m1 = pl.simt.fma(ds, dual, m1)
                    m2 = pl.simt.fma(s, dl, m2)
                    m3 = m3 + product
                    r0 = pl.simt.fma(a0, left, r0)
                    r1 = pl.simt.fma(a1, left, r1)
                    r2 = pl.simt.fma(a2, left, r2)
                    r3 = pl.simt.fma(a3, left, r3)
                    c0 = pl.simt.fma(a0, right, c0)
                    c1 = pl.simt.fma(a1, right, c1)
                    c2 = pl.simt.fma(a2, right, c2)
                    c3 = pl.simt.fma(a3, right, c3)

                # --- family 1/2/3：正负成对（只有关节记录） ------------------------
                if kind == 0:
                    for family in pl.range(1, 4):
                        if family == 3:
                            a0 = jacobian[b, local, 0]
                            a1 = jacobian[b, local, 1]
                            a2 = jacobian[b, local, 2]
                            a3 = jacobian[b, local, 3]
                        else:
                            a0 = rows[family, b, local, 0]
                            a1 = rows[family, b, local, 1]
                            a2 = rows[family, b, local, 2]
                            a3 = rows[family, b, local, 3]
                        dsp = -dot4(a0, a1, a2, a3, p0, p1, p2, p3)
                        left = 0.0
                        right = 0.0
                        for sign in pl.range(0, 2):
                            plane = 2 * family - 1 + sign
                            ds = dsp
                            if sign == 1:
                                ds = -dsp
                            s = row_state[0, plane, b, local]
                            dual = row_state[1, plane, b, local]
                            safe = safe_slack(s)
                            dl = pl.simt.fma(-(dual / safe), ds, -dual)
                            product = ds * dl
                            row_state[2, plane, b, local] = product
                            bp = boundary(s, ds)
                            if bp < ap:
                                ap = bp
                            bd = boundary(dual, dl)
                            if bd < ad:
                                ad = bd
                            if sign == 1:
                                left = left + (-product) / safe
                                right = right + (-1.0) / safe
                            else:
                                left = left + product / safe
                                right = right + 1.0 / safe
                            m0 = pl.simt.fma(s, dual, m0)
                            m1 = pl.simt.fma(ds, dual, m1)
                            m2 = pl.simt.fma(s, dl, m2)
                            m3 = m3 + product
                        r0 = pl.simt.fma(a0, left, r0)
                        r1 = pl.simt.fma(a1, left, r1)
                        r2 = pl.simt.fma(a2, left, r2)
                        r3 = pl.simt.fma(a3, left, r3)
                        c0 = pl.simt.fma(a0, right, c0)
                        c1 = pl.simt.fma(a1, right, c1)
                        c2 = pl.simt.fma(a2, right, c2)
                        c3 = pl.simt.fma(a3, right, c3)

            partials[b, tile, 0] = r0
            partials[b, tile, 1] = r1
            partials[b, tile, 2] = r2
            partials[b, tile, 3] = r3
            partials[b, tile, 4] = c0
            partials[b, tile, 5] = c1
            partials[b, tile, 6] = c2
            partials[b, tile, 7] = c3
            partials[b, tile, 8] = ap
            partials[b, tile, 9] = ad
            partials[b, tile, 10] = m0
            partials[b, tile, 11] = m1
            partials[b, tile, 12] = m2
            partials[b, tile, 13] = m3
            partials[b, tile, 14] = 0.0
            partials[b, tile, 15] = 0.0

    @pl.jit(
        name=f"curobo_timeopt_affine_{_SHA}_t{threads}_b{batch}T{tiles}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        meta: pl.Tensor[[size, 2], int32],
        offsets: pl.Tensor[[tiles], int32],
        rows: pl.Tensor[[4, batch, size, 4], fp32],
        jacobian: pl.Tensor[[batch, size, 4], fp32],
        state: pl.Tensor[[batch, 336], fp32],
        row_state: pl.Tensor[[4, 7, batch, size], fp32],
        partials: pl.Tensor[[batch, tiles, 16], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(meta, offsets, rows, jacobian, state, row_state, partials),
            )

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名，见 :mod:`cannrobo.pypto.timeopt`）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
AFFINE_SOURCE_SHA = "489cb994bb1ed84b"

pypto.register("timeopt_affine", _build, AFFINE_SOURCE_SHA)
pypto.assert_fresh("timeopt_affine")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(meta, offsets, rows, jacobian, state, row_state, partials, batch_size, tiles):
    """一次启动算完全部 tile 的仿射右端 / 步长上界 / 互补矩。

    参数语义与 ``torch_ref.timeopt_solver._kernel_affine``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    batch, tiles_actual, size = timeopt.tile_layout(meta, offsets, partials)
    if batch != batch_size or tiles_actual != tiles:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_affine: batch/tiles 与标量参数不符："
            f"张量 {batch}/{tiles_actual}，参数 {batch_size}/{tiles}"
        )
    threads = THREADS if THREADS is not None else cc.fill_threads(batch * tiles, high=16)
    kernel = _make_kernel(threads, batch, tiles)
    kernel[None, timeopt.workers(batch * tiles, threads)](
        timeopt.check(meta, "meta", size * 2, (size, 2), torch.int32),
        timeopt.check(offsets, "offsets", tiles, (tiles,), torch.int32),
        timeopt.check(rows, "rows", 4 * batch * size * 4, (4, batch, size, 4)),
        timeopt.check(jacobian, "jacobian", batch * size * 4, (batch, size, 4)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
        timeopt.check(row_state, "row_state", 4 * 7 * batch * size, (4, 7, batch, size)),
        timeopt.check(partials, "partials", batch * tiles * 16, (batch, tiles, 16)),
    )


__all__ = ["AFFINE_SOURCE_SHA", "THREADS", "launch"]
