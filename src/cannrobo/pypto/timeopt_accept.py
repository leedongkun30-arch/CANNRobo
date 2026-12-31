# SPDX-License-Identifier: Apache-2.0
"""``fused_accept``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

取第一个全程可行的候选步长更新时间律控制，算时长代价并保留最优控制。

## 设计说明

**工作单元**：每条轨迹由一个 32 线程的 block 处理。各线程分摊掩码、32 个控制
和时长采样点。每个采样点的倒平方根写入 GM，0 号线程按原顺序做 fma 累加，
保持与串行 PyPTO 路径相同的代价和接受判定。屏障只在 block 内执行。

**代价的求和顺序**：上游是 256 个线程跨步累加后走 shuffle 树；这里由 0 号线程按
``q = 0..duration_points-1`` 串行累加（仍然用 fma，和上游的 ``value += weight * rsqrtf(...)``
收缩一致）。512 项同号和的串行与树和在 fp32 下差 1e-7 量级，远小于 golden 容差；唯一的
残余风险是 ``cost < best_cost`` 这个**离散**判定在两者差 1e-7 以内时翻转，那种情形下
两条分支的 ``best_controls`` 本身也只差 1e-7。

**控制更新必须两次舍入**：上游写 ``__fadd_rn(y, __fmul_rn(step, corrector))``，而 CCE 无条件
收缩 ``a + b*c``，所以乘积先落 GM 暂存再读回来相加（见
:mod:`cannrobo.pypto.timeopt_search` 的说明与实测）。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``pl.simt.min/max`` 配不上字面量、``min``/``max`` builtins 不可用）
# 与解析器友好的嵌套 if 都是故意的，见模块 docstring。
# ruff: noqa: SIM102

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 每个线程对应一个控制量，整个 block 在一个 warp 内同步。
THREADS = timeopt.CONTROLS


def _build(threads, batch, mask_count, duration_points, points):
    """造一个 accept kernel。

    Args:
        threads: 一个 block 的线程数。
        batch: 轨迹数。
        mask_count: ``masks`` 每条轨迹的条目数。
        duration_points: 时长记录数，代价是这些点上 ``rsqrt(x)`` 的平均。
        points: ``basis`` / ``point_first`` 的长度。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    if threads != timeopt.CONTROLS:
        raise ValueError("accept 需要每个控制量对应一个线程")
    weight = timeopt.f32(1.0 / duration_points)
    width = max(threads, duration_points)

    @pl.simt.function
    def dot4(a0, a1, a2, a3, y0, y1, y2, y3):
        """``dot4``：先舍 ``a1*y1``，其余三项 fma 融合。"""
        acc = a1 * y1
        acc = pl.simt.fma(a0, y0, acc)
        acc = pl.simt.fma(a2, y2, acc)
        return pl.simt.fma(a3, y3, acc)

    @pl.simt.function(max_threads=threads)
    def body(masks, basis, point_first, state, output, values, flags):
        tid = pl.simt.linear_thread_idx()
        for b in pl.range(pl.simt.block_idx().x, batch, pl.simt.grid_dim().x):
            bits = 0
            for i in pl.range(tid, mask_count, threads):
                bits = bits | masks[b, i]
            flags[b, tid] = bits
            pl.simt.syncthreads()
            if tid == 0:
                mask = 0
                for j in pl.range(0, threads):
                    mask = mask | flags[b, j]
                # 最低的 0 位表示第一个可行候选。8 表示全部拒绝。
                accepted = 8
                for c in pl.range(0, 8):
                    if accepted == 8:
                        if ((mask >> c) & 1) == 0:
                            accepted = c
                flags[b, 0] = accepted
                if accepted < 8:
                    state[b, 5] = 1.0
                else:
                    state[b, 5] = 0.0
            pl.simt.syncthreads()
            choice = flags[b, 0]
            if choice < 8:
                step = state[b, 3]
                for _h in pl.range(0, choice):
                    step = step * 0.5
                values[b, tid] = step * state[b, 176 + tid]
            pl.simt.syncthreads()
            if choice < 8:
                state[b, 16 + tid] = state[b, 16 + tid] + values[b, tid]
            # 所有控制更新完成后才能读相邻 4 个控制并复用暂存。
            pl.simt.syncthreads()
            for q in pl.range(tid, duration_points, threads):
                pf = point_first[q]
                z = dot4(
                    basis[0, q, 0],
                    basis[0, q, 1],
                    basis[0, q, 2],
                    basis[0, q, 3],
                    state[b, 16 + pf],
                    state[b, 17 + pf],
                    state[b, 18 + pf],
                    state[b, 19 + pf],
                )
                zc = 1e-20
                if z >= 1e-20:
                    zc = z
                values[b, q] = pl.simt.rsqrt(zc)
            pl.simt.syncthreads()
            if tid == 0:
                value = 0.0
                for q in pl.range(0, duration_points):
                    value = pl.simt.fma(weight, values[b, q], value)
                better = 0
                if state[b, 6] != 0.0:
                    if value < state[b, 2]:
                        state[b, 2] = value
                        better = 1
                flags[b, 0] = better
            pl.simt.syncthreads()
            if flags[b, 0] == 1:
                state[b, 48 + tid] = state[b, 16 + tid]
            output[b, tid] = state[b, 48 + tid] * state[b, 0]

    @pl.jit(
        name=f"curobo_timeopt_accept_{_SHA}_t{threads}_b{batch}m{mask_count}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        masks: pl.Tensor[[batch, mask_count], int32],
        basis: pl.Tensor[[3, points, 4], fp32],
        point_first: pl.Tensor[[points], int32],
        state: pl.Tensor[[batch, 336], fp32],
        output: pl.Tensor[[batch, 32], fp32],
        values: pl.Tensor[[batch, width], fp32],
        flags: pl.Tensor[[batch, threads], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(masks, basis, point_first, state, output, values, flags),
            )

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
ACCEPT_SOURCE_SHA = "fb017fc704f10827"

pypto.register("timeopt_accept", _build, ACCEPT_SOURCE_SHA)
pypto.assert_fresh("timeopt_accept")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(masks, basis, point_first, state, output, mask_count, duration_points):
    """一次启动完成步长接受、控制更新、代价与最优控制。

    参数语义与 ``torch_ref.timeopt_solver._kernel_accept``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    batch = int(state.shape[0])
    points = int(basis.shape[1])
    if int(masks.shape[1]) != mask_count:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_accept: masks 列数 {int(masks.shape[1])} 与 "
            f"mask_count {mask_count} 不符"
        )
    if duration_points > points or int(point_first.numel()) < points:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_accept: duration_points {duration_points} 超过 "
            f"basis 的 {points} 个点，或 point_first 只有 {int(point_first.numel())} 个"
        )
    kernel = _make_kernel(THREADS, batch, int(mask_count), int(duration_points), points)
    kernel[None, timeopt.workers(batch, 1)](
        timeopt.check(masks, "masks", batch * mask_count, (batch, mask_count), torch.int32),
        timeopt.check(basis, "basis", 3 * points * 4, (3, points, 4)),
        timeopt.check(point_first, "point_first", points, (points,), torch.int32),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
        timeopt.check(output, "output", batch * 32, (batch, 32)),
        timeopt.scratch(
            "accept_values", (batch, max(THREADS, duration_points)), torch.float32, state.device
        ),
        timeopt.scratch("accept_flags", (batch, THREADS), torch.int32, state.device),
    )


__all__ = ["ACCEPT_SOURCE_SHA", "THREADS", "launch"]
