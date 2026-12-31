# SPDX-License-Identifier: Apache-2.0
"""``fused_search<Candidates>``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

对 8 个折半步长候选逐个检查全部采样约束，按"候选组"写拒绝位掩码。

## 设计说明

**工作单元**：同一 block 内的 LANES 个线程负责一个 ``(batch, tile, 候选组)``。
组内先分摊候选控制计算，暂存空间不随 LANES 增长。同步后，线程按 LANES 跨步检查
64 条记录，再同步一次，由组内首线程合并拒绝位。三段循环使用同一映射，尾部的空闲
线程仍参加屏障。按位 OR 与合并顺序无关。

**候选控制必须两次舍入**：上游显式写 ``__fadd_rn(y, __fmul_rn(step, corrector))`` 禁止收缩，
而 **CCE 无条件把 ``a + b*c`` 收缩成 fma**（探针实测，见 :mod:`cannrobo.pypto.timeopt`）。
唯一能挡住收缩的写法是**让乘积过一遍 GM**：先把 ``step * corrector`` 写进暂存、再读回来相加，
实测 16384/16384 等于 cpu 的两次舍入版本（而直接写、先存局部变量、bitcast 往返三种写法
都被收缩）。掩码位是精确比较的整数，1 ulp 就可能翻转一位，所以这里不省这块暂存。

``value`` 里的 ``sqrt`` 用 fma 残差修正到正确舍入（理由同
:mod:`cannrobo.pypto.timeopt_assemble`：``|value| < 1`` 是精确比较）。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``pl.simt.min/max`` 配不上字面量、``min``/``max`` builtins 不可用）
# 与解析器友好的嵌套 if 都是故意的，见模块 docstring。
# ruff: noqa: SIM102

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 一个 block 同时检查 16 个掩码条目，每个条目由 16 个线程共享。
THREADS = 256
LANES = 16


def _build(threads, lanes, batch, tiles, groups, per_group, points, dof):
    """造一个 search kernel。

    Args:
        threads: 一个 block 的线程数。
        lanes: 同一掩码条目的线程数。
        batch: 轨迹数。
        tiles: tile 数。
        groups: ``masks`` 每条轨迹的条目数除以 tiles，即候选组数。
        per_group: 每组覆盖的候选数 ``8 / groups``。
        points: 采样网格点数。
        dof: 关节数。
    """
    import pypto_pro.language as pl

    if lanes < 1 or threads % lanes:
        raise ValueError("每组线程数必须为正且能整除 block 线程数")
    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    size = tiles * 64
    items = batch * tiles * groups
    group_bits = (1 << per_group) - 1

    @pl.simt.function
    def dot4(a0, a1, a2, a3, y0, y1, y2, y3):
        """``dot4``：先舍 ``a1*y1``，其余三项 fma 融合。"""
        acc = a1 * y1
        acc = pl.simt.fma(a0, y0, acc)
        acc = pl.simt.fma(a2, y2, acc)
        return pl.simt.fma(a3, y3, acc)

    @pl.simt.function
    def exact_sqrt(v):
        """逐位正确舍入的 ``sqrtf``（``pl.simt.sqrt`` 偏小 1 ulp，见 timeopt_assemble）。"""
        s = pl.simt.sqrt(v)
        if pl.simt.isfinite(s):
            if s > 0.0:
                s = pl.simt.fma(pl.simt.fma(-s, s, v), 0.5 * pl.simt.rsqrt(v), s)
        return s

    @pl.simt.function(max_threads=threads)
    def body(meta, offsets, basis, rows, bounds, state, candidates, masks, bits):
        tid = pl.simt.linear_thread_idx()
        lane = tid % lanes
        start = (pl.simt.block_idx().x * threads + tid) // lanes
        stride = pl.simt.grid_dim().x * (threads // lanes)
        for idx in pl.range(start, items, stride):
            b = idx // (tiles * groups)
            rest = idx % (tiles * groups)
            tile = rest // groups
            group = rest % groups
            base = group * per_group
            first = offsets[tile]
            # 组内分摊候选控制，乘积先写入 GM，随后再加，避免 fma 收缩。
            for pos in pl.range(lane, 4 * per_group, lanes):
                step = state[b, 3]
                for _h in pl.range(0, base + pos // 4):
                    step = step * 0.5
                candidates[idx, pos] = step * state[b, 176 + first + pos % 4]
            for pos in pl.range(lane, 4 * per_group, lanes):
                candidates[idx, pos] = state[b, 16 + first + pos % 4] + candidates[idx, pos]
        pl.simt.syncthreads()
        for idx in pl.range(start, items, stride):
            b = idx // (tiles * groups)
            rest = idx % (tiles * groups)
            tile = rest // groups
            group = rest % groups
            base = group * per_group
            scale = state[b, 0]
            mask = 0
            skip = 0
            if state[b, 6] == 0.0:
                mask = group_bits << base
                skip = 1
            if skip == 0:
                for rec in pl.range(lane, 64, lanes):
                    local = tile * 64 + rec
                    kind = meta[local, 0]
                    item = meta[local, 1]
                    if kind <= 1:
                        a0 = rows[0, b, local, 0]
                        a1 = rows[0, b, local, 1]
                        a2 = rows[0, b, local, 2]
                        a3 = rows[0, b, local, 3]
                        limit = 1.0
                        if kind == 1:
                            limit = 0.0
                        for c in pl.range(0, per_group):
                            value = dot4(
                                a0,
                                a1,
                                a2,
                                a3,
                                candidates[idx, c * 4],
                                candidates[idx, c * 4 + 1],
                                candidates[idx, c * 4 + 2],
                                candidates[idx, c * 4 + 3],
                            )
                            good = 0
                            if pl.simt.isfinite(value):
                                if value < limit:
                                    good = 1
                            if good == 0:
                                mask = mask | (1 << (base + c))
                    if kind == 0:
                        point = item // dof
                        n0 = basis[0, point, 0]
                        n1 = basis[0, point, 1]
                        n2 = basis[0, point, 2]
                        n3 = basis[0, point, 3]
                        b10 = rows[1, b, local, 0]
                        b11 = rows[1, b, local, 1]
                        b12 = rows[1, b, local, 2]
                        b13 = rows[1, b, local, 3]
                        b20 = rows[2, b, local, 0]
                        b21 = rows[2, b, local, 1]
                        b22 = rows[2, b, local, 2]
                        b23 = rows[2, b, local, 3]
                        b30 = rows[3, b, local, 0]
                        b31 = rows[3, b, local, 1]
                        b32 = rows[3, b, local, 2]
                        b33 = rows[3, b, local, 3]
                        upper = bounds[0, b, local]
                        lower = bounds[1, b, local]
                        for c in pl.range(0, per_group):
                            y0 = candidates[idx, c * 4]
                            y1 = candidates[idx, c * 4 + 1]
                            y2 = candidates[idx, c * 4 + 2]
                            y3 = candidates[idx, c * 4 + 3]
                            root = exact_sqrt(scale * dot4(n0, n1, n2, n3, y0, y1, y2, y3))
                            good = 0
                            value = dot4(b10, b11, b12, b13, y0, y1, y2, y3)
                            if pl.simt.isfinite(value):
                                if pl.simt.abs(value) < 1.0:
                                    good = 1
                            if good == 0:
                                mask = mask | (1 << (base + c))
                            good = 0
                            value = dot4(b20, b21, b22, b23, y0, y1, y2, y3)
                            if pl.simt.isfinite(value):
                                if value < upper:
                                    if -value < lower:
                                        good = 1
                            if good == 0:
                                mask = mask | (1 << (base + c))
                            good = 0
                            value = root * dot4(b30, b31, b32, b33, y0, y1, y2, y3)
                            if pl.simt.isfinite(value):
                                if pl.simt.abs(value) < 1.0:
                                    good = 1
                            if good == 0:
                                mask = mask | (1 << (base + c))
            bits[idx, lane] = mask
        pl.simt.syncthreads()
        if lane == 0:
            for idx in pl.range(start, items, stride):
                combined = 0
                for j in pl.range(0, lanes):
                    combined = combined | bits[idx, j]
                masks[idx // (tiles * groups), idx % (tiles * groups)] = combined

    @pl.jit(
        name=f"curobo_timeopt_search_{_SHA}_t{threads}_b{batch}T{tiles}g{groups}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        meta: pl.Tensor[[size, 2], int32],
        offsets: pl.Tensor[[tiles], int32],
        basis: pl.Tensor[[3, points, 4], fp32],
        rows: pl.Tensor[[4, batch, size, 4], fp32],
        bounds: pl.Tensor[[2, batch, size], fp32],
        state: pl.Tensor[[batch, 336], fp32],
        candidates: pl.Tensor[[items, 4 * per_group], fp32],
        masks: pl.Tensor[[batch, tiles * groups], int32],
        bits: pl.Tensor[[items, lanes], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(meta, offsets, basis, rows, bounds, state, candidates, masks, bits),
            )

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
SEARCH_SOURCE_SHA = "8729035c2cc8f85c"

pypto.register("timeopt_search", _build, SEARCH_SOURCE_SHA)
pypto.assert_fresh("timeopt_search")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(meta, offsets, basis, rows, bounds, state, masks, points, dof, batch_size, tiles):
    """一次启动算完全部候选步长的拒绝位掩码。

    参数语义与 ``torch_ref.timeopt_solver._kernel_search``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足要求，或 ``masks`` 的列数不是 tiles 的倍数。
    """
    timeopt.require_available()
    batch = int(state.shape[0])
    size = int(meta.shape[0])
    columns = int(masks.shape[1])
    if batch != batch_size or size != tiles * 64 or columns % tiles:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_search: 形状与标量参数不符："
            f"batch {batch}/{batch_size}、meta {size}、masks 列 {columns}、tiles {tiles}"
        )
    groups = columns // tiles
    if timeopt.LINE_SEARCH_STEPS % groups:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_search: 候选组数 {groups} 不能整除 {timeopt.LINE_SEARCH_STEPS}"
        )
    per_group = timeopt.LINE_SEARCH_STEPS // groups
    items = batch * tiles * groups
    kernel = _make_kernel(
        THREADS, LANES, batch, tiles, groups, per_group, int(basis.shape[1]), int(dof)
    )
    kernel[None, timeopt.workers(items * LANES, THREADS)](
        timeopt.check(meta, "meta", size * 2, (size, 2), torch.int32),
        timeopt.check(offsets, "offsets", tiles, (tiles,), torch.int32),
        timeopt.check(basis, "basis", 3 * int(basis.shape[1]) * 4, (3, int(basis.shape[1]), 4)),
        timeopt.check(rows, "rows", 4 * batch * size * 4, (4, batch, size, 4)),
        timeopt.check(bounds, "bounds", 2 * batch * size, (2, batch, size)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
        timeopt.scratch("search_candidates", (items, 4 * per_group), torch.float32, state.device),
        timeopt.check(masks, "masks", batch * columns, (batch, columns), torch.int32),
        timeopt.scratch("search_bits", (items, LANES), torch.int32, state.device),
    )


__all__ = ["LANES", "SEARCH_SOURCE_SHA", "THREADS", "launch"]
