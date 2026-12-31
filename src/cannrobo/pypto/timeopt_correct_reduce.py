# SPDX-License-Identifier: Apache-2.0
"""``fused_correct_reduce``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

把 affine 写出的 per-tile ``partials`` 归约成两个 32 维校正右端，并由 4 个互补矩算出
对偶间隙与中心化参数。

## 设计说明

**工作单元**：一个线程一个 ``(batch, slot)``，``slot ∈ [0, 32]``：

- ``slot < 32``：这一行的两个右端项，遍历覆盖该控制的 tile 区间
  ``[starts[max(0, row-3)], starts[min(row, 28)+1])``（上游用 32 个 lane 跨步 + warp 树求和，
  这里一个线程串行走完，最多 87 个 tile）。
- ``slot == 32``：遍历全部 tile 取步长上界的 ``fminf``、互补矩的和，再算 gap / centering。

``items = batch × 33``（franka pose 规划实测 4 × 33 = 132），所以 ``threads`` 取很小的值
才能把 block 铺开。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``pl.simt.min/max`` 配不上字面量、``min``/``max`` builtins 不可用）
# 与解析器友好的嵌套 if 都是故意的，见模块 docstring。
# ruff: noqa: PLR1730

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 一个 block 的线程数；工作单元只有 ``batch × 33`` 个。
THREADS = 8

_INF = float("inf")


def _build(threads, batch, tiles, constraints):
    """造一个 correct_reduce kernel。

    Args:
        threads: 一个 block 的线程数。
        batch: 轨迹数。
        tiles: tile 数。
        constraints: 约束总数 ``7 * points * dof + 32``，gap 的分母。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    constraints_f = timeopt.f32(float(constraints))

    @pl.simt.function(max_threads=threads)
    def body(partials, offsets, starts, terms, state):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for idx in pl.range(start, batch * 33, stride):
            b = idx // 33
            slot = idx % 33
            if slot < 32:
                row = slot
                # ⚠️ SIMT 里 ``pl.range`` 的下标是**无符号** index：``row - 3`` 在 row < 3 时
                # 回绕成巨大正数，而且 ``if low < 0`` 永不成立（实测：``starts[回绕下标]``
                # 读到越界内存，begin > end 时整个循环不执行，terms 的前 3 行静默变 0，
                # 比值 ~1e4；而且读到什么取决于当时的内存内容，**同一份输入两次运行结果
                # 不同**）。所以必须先判再减，绝不产生负的中间值。
                low = 0
                if row > 3:
                    low = row - 3
                high = row
                if high > 28:
                    high = 28
                begin = starts[low]
                end = starts[high + 1]
                left = 0.0
                right = 0.0
                for tile in pl.range(begin, end):
                    k = row - offsets[tile]
                    left = left + partials[b, tile, k]
                    right = right + partials[b, tile, 4 + k]
                terms[b, 0, row] = left
                terms[b, 1, row] = right
            else:
                ap = _INF
                ad = _INF
                m0 = 0.0
                m1 = 0.0
                m2 = 0.0
                m3 = 0.0
                for tile in pl.range(0, tiles):
                    v = partials[b, tile, 8]
                    if v < ap:
                        ap = v
                    v = partials[b, tile, 9]
                    if v < ad:
                        ad = v
                    m0 = m0 + partials[b, tile, 10]
                    m1 = m1 + partials[b, tile, 11]
                    m2 = m2 + partials[b, tile, 12]
                    m3 = m3 + partials[b, tile, 13]
                # fminf(ap, 1.0)：ap 为 NaN 时取 1.0，所以不能写成 ``if ap > 1.0``。
                cap = 1.0
                if ap <= 1.0:
                    cap = ap
                ap = cap
                cap = 1.0
                if ad <= 1.0:
                    cap = ad
                ad = cap
                gap = m0 / constraints_f
                gap_aff = pl.simt.fma(
                    ap * ad, m3, pl.simt.fma(ad, m2, pl.simt.fma(ap, m1, m0))
                )
                gap_aff = gap_aff / constraints_f
                den = 1e-30
                if gap >= 1e-30:
                    den = gap
                ratio = gap_aff / den
                clamped = 0.0
                if ratio >= 0.0:
                    clamped = ratio
                if clamped > 1.0:
                    clamped = 1.0
                state[b, 9] = gap
                state[b, 10] = ((clamped * clamped) * clamped) * gap

    @pl.jit(
        name=f"curobo_timeopt_correct_reduce_{_SHA}_t{threads}_b{batch}T{tiles}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        partials: pl.Tensor[[batch, tiles, 16], fp32],
        offsets: pl.Tensor[[tiles], int32],
        starts: pl.Tensor[[30], int32],
        terms: pl.Tensor[[batch, 2, 32], fp32],
        state: pl.Tensor[[batch, 336], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(partials, offsets, starts, terms, state))

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
CORRECT_REDUCE_SOURCE_SHA = "5c4705172a2fb9e2"

pypto.register("timeopt_correct_reduce", _build, CORRECT_REDUCE_SOURCE_SHA)
pypto.assert_fresh("timeopt_correct_reduce")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(partials, offsets, starts, terms, state, tiles, constraints):
    """一次启动归约出校正右端与 gap / centering。

    参数语义与 ``torch_ref.timeopt_solver._kernel_correct_reduce``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求，
            或 ``starts`` 不是 30 个元素（``32 - 3 + 1``）。
    """
    timeopt.require_available()
    batch = int(partials.shape[0])
    if int(partials.shape[1]) != tiles:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_correct_reduce: partials 的 tiles 是 "
            f"{int(partials.shape[1])}，参数是 {tiles}"
        )
    if int(starts.numel()) != 30:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_correct_reduce: starts 应有 30 个元素，"
            f"实际 {int(starts.numel())}"
        )
    kernel = _make_kernel(THREADS, batch, tiles, int(constraints))
    kernel[None, timeopt.workers(batch * 33, THREADS)](
        timeopt.check(partials, "partials", batch * tiles * 16, (batch, tiles, 16)),
        timeopt.check(offsets, "offsets", tiles, (tiles,), torch.int32),
        timeopt.check(starts, "starts", 30, (30,), torch.int32),
        timeopt.check(terms, "terms", batch * 2 * 32, (batch, 2, 32)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
    )


__all__ = ["CORRECT_REDUCE_SOURCE_SHA", "THREADS", "launch"]
