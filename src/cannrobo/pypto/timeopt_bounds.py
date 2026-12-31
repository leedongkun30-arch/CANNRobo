# SPDX-License-Identifier: Apache-2.0
"""``fused_bounds``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

沿校正方向算最终对偶方向，并给出每个 tile 的原始 / 对偶步长上界。

## 设计说明

**工作单元**：一个 tile 由同一 block 中相邻的 LANES 个线程分摊，每个线程按
LANES 跨步处理记录，写自己的对偶方向与两个局部最小值。所有线程完成扫描后同步一次，
组内第一个线程合并最小值。两段循环的起点和步距相同，尾部不足一个 block 的线程也到达
屏障，且不会跨 block 读取暂存。步长上界是 ``fminf`` 归约，与顺序无关，所以这个 kernel 的输出与 CUDA
**没有求和顺序差异**，只差 ``dl`` 一条链上的 ulp。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``pl.simt.min/max`` 配不上字面量、``min``/``max`` builtins 不可用）
# 与解析器友好的嵌套 if 都是故意的，见模块 docstring。
# ruff: noqa: PLR1730

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: LANES 必须整除 THREADS，同一 tile 的所有线程在同一 block 内。
THREADS = 256
LANES = 32

#: ``fused_infinity()``。
_INF = float("inf")


def _build(threads, lanes, batch, tiles):
    """造一个 bounds kernel；``(threads, lanes, batch, tiles)`` 都是编译期常量。"""
    import pypto_pro.language as pl

    if lanes < 1 or threads % lanes:
        raise ValueError("每组线程数必须为正且能整除 block 线程数")
    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    size = tiles * 64
    items = batch * tiles

    @pl.simt.function
    def dot4(a0, a1, a2, a3, y0, y1, y2, y3):
        """``dot4``：先舍 ``a1*y1``，其余三项 fma 融合。"""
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
        """``fused_boundary``：沿 ``delta`` 走到 ``value`` 归零的最大步长。"""
        out = _INF
        if delta < 0.0:
            d = -1e-30
            if delta < -1e-30:
                d = delta
            out = -value / d
        return out

    @pl.simt.function(max_threads=threads)
    def body(meta, offsets, rows, jacobian, state, row_state, step_bounds, partial):
        tid = pl.simt.linear_thread_idx()
        lane = tid % lanes
        start = (pl.simt.block_idx().x * threads + tid) // lanes
        stride = pl.simt.grid_dim().x * (threads // lanes)
        for idx in pl.range(start, batch * tiles, stride):
            b = idx // tiles
            tile = idx % tiles
            first = offsets[tile]
            centering = state[b, 10]
            q0 = state[b, 176 + first]
            q1 = state[b, 177 + first]
            q2 = state[b, 178 + first]
            q3 = state[b, 179 + first]
            ap = _INF
            ad = _INF
            for rec in pl.range(lane, 64, lanes):
                local = tile * 64 + rec
                kind = meta[local, 0]
                if kind <= 1:
                    a0 = rows[0, b, local, 0]
                    a1 = rows[0, b, local, 1]
                    a2 = rows[0, b, local, 2]
                    a3 = rows[0, b, local, 3]
                    ds = -dot4(a0, a1, a2, a3, q0, q1, q2, q3)
                    s = row_state[0, 0, b, local]
                    dual = row_state[1, 0, b, local]
                    correction = row_state[2, 0, b, local] - centering
                    dl = -dual - pl.simt.fma(dual, ds, correction) / safe_slack(s)
                    row_state[3, 0, b, local] = dl
                    bp = boundary(s, ds)
                    if bp < ap:
                        ap = bp
                    bd = boundary(dual, dl)
                    if bd < ad:
                        ad = bd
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
                        dsp = -dot4(a0, a1, a2, a3, q0, q1, q2, q3)
                        for sign in pl.range(0, 2):
                            plane = 2 * family - 1 + sign
                            ds = dsp
                            if sign == 1:
                                ds = -dsp
                            s = row_state[0, plane, b, local]
                            dual = row_state[1, plane, b, local]
                            correction = row_state[2, plane, b, local] - centering
                            dl = -dual - pl.simt.fma(dual, ds, correction) / safe_slack(s)
                            row_state[3, plane, b, local] = dl
                            bp = boundary(s, ds)
                            if bp < ap:
                                ap = bp
                            bd = boundary(dual, dl)
                            if bd < ad:
                                ad = bd
            partial[idx, lane, 0] = ap
            partial[idx, lane, 1] = ad
        pl.simt.syncthreads()
        if lane == 0:
            for idx in pl.range(start, batch * tiles, stride):
                min_p = partial[idx, 0, 0]
                min_d = partial[idx, 0, 1]
                for k in pl.range(1, lanes):
                    p = partial[idx, k, 0]
                    d = partial[idx, k, 1]
                    if p < min_p:
                        min_p = p
                    if d < min_d:
                        min_d = d
                step_bounds[idx // tiles, idx % tiles, 0] = min_p
                step_bounds[idx // tiles, idx % tiles, 1] = min_d

    @pl.jit(
        name=f"curobo_timeopt_bounds_{_SHA}_t{threads}_b{batch}T{tiles}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        meta: pl.Tensor[[size, 2], int32],
        offsets: pl.Tensor[[tiles], int32],
        rows: pl.Tensor[[4, batch, size, 4], fp32],
        jacobian: pl.Tensor[[batch, size, 4], fp32],
        state: pl.Tensor[[batch, 336], fp32],
        row_state: pl.Tensor[[4, 7, batch, size], fp32],
        step_bounds: pl.Tensor[[batch, tiles, 2], fp32],
        partial: pl.Tensor[[items, lanes, 2], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(meta, offsets, rows, jacobian, state, row_state, step_bounds, partial),
            )

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
BOUNDS_SOURCE_SHA = "0965d7e932c5dec8"

pypto.register("timeopt_bounds", _build, BOUNDS_SOURCE_SHA)
pypto.assert_fresh("timeopt_bounds")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(meta, offsets, rows, jacobian, state, row_state, step_bounds, batch_size, tiles):
    """一次启动算完最终对偶方向与每 tile 的步长上界。

    参数语义与 ``torch_ref.timeopt_solver._kernel_bounds``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    batch = int(step_bounds.shape[0])
    tiles_actual = int(step_bounds.shape[1])
    size = int(meta.shape[0])
    if batch != batch_size or tiles_actual != tiles or size != tiles * 64:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_bounds: 形状与标量参数不符："
            f"张量 {batch}/{tiles_actual}/{size}，参数 {batch_size}/{tiles}"
        )
    kernel = _make_kernel(THREADS, LANES, batch, tiles)
    kernel[None, timeopt.workers(batch * tiles * LANES, THREADS)](
        timeopt.check(meta, "meta", size * 2, (size, 2), torch.int32),
        timeopt.check(offsets, "offsets", tiles, (tiles,), torch.int32),
        timeopt.check(rows, "rows", 4 * batch * size * 4, (4, batch, size, 4)),
        timeopt.check(jacobian, "jacobian", batch * size * 4, (batch, size, 4)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
        timeopt.check(row_state, "row_state", 4 * 7 * batch * size, (4, 7, batch, size)),
        timeopt.check(step_bounds, "step_bounds", batch * tiles * 2, (batch, tiles, 2)),
        timeopt.scratch("bounds_partial", (batch * tiles, LANES, 2), torch.float32, state.device),
    )


__all__ = ["BOUNDS_SOURCE_SHA", "LANES", "THREADS", "launch"]
