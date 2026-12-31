# SPDX-License-Identifier: Apache-2.0
"""将 assemble 的 tile 结果归约到 32 行带状 Hessian、梯度和迭代有效位。

一个 SIMT 线程负责一条轨迹上的一个输出。前 128 项是带状矩阵，接着 32 项是梯度，
最后一项检查所有 tile 的无效计数。每项只读三次样条支撑区间内的 tile。
浮点加法按 torch_ref 的 32 lane 跨步累加、折半归约，避免改变后续 Cholesky 的输入。
暂存按 lane、输出项排列，相邻线程访问相邻元素，每个线程只读写自己的列。
"""

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

THREADS = 16


def _build(threads, batch, tiles):
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32

    @pl.simt.function(max_threads=threads)
    def body(partials, state, lanes, offsets, starts):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for idx in pl.range(start, batch * 161, stride):
            b = idx // 161
            slot = idx % 161
            if slot == 160:
                # assemble 写的是非负计数，任一非零就使整条轨迹无效。
                valid = 1.0
                for tile in pl.range(0, tiles):
                    if partials[b, tile, 15] != 0.0:
                        valid = 0.0
                state[b, 6] = valid
            else:
                row = slot // 4
                delta = slot % 4
                target = 208 + slot
                if slot >= 128:
                    row = slot - 128
                    delta = 0
                    target = 80 + row
                # SIMT 下标无符号，左上角的带外项必须先判再减。
                total = 0.0
                if row >= delta:
                    low = 0
                    if row > 3:
                        low = row - 3
                    high = row - delta
                    if high > 28:  # noqa: PLR1730 - SIMT 不支持内置 min
                        high = 28
                    begin = starts[low]
                    end = starts[high + 1]
                    for lane in pl.range(0, 32):
                        lanes[b, lane, slot] = 0.0
                    for tile in pl.range(begin, end):
                        k = row - offsets[tile]
                        entry = k
                        if slot < 128:
                            entry = 4 + k * (k + 1) // 2 + (k - delta)
                        lane_id = (tile - begin) % 32
                        lanes[b, lane_id, slot] = lanes[b, lane_id, slot] + partials[b, tile, entry]
                    for level in pl.range(0, 5):
                        width = 16 >> level
                        for j in pl.range(0, width):
                            lanes[b, j, slot] = lanes[b, j, slot] + lanes[b, j + width, slot]
                    total = lanes[b, 0, slot]
                state[b, target] = total

    @pl.jit(
        name=f"curobo_timeopt_factor_reduce_{_SHA}_t{threads}_b{batch}T{tiles}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        partials: pl.Tensor[[batch, tiles, 16], fp32],
        state: pl.Tensor[[batch, 336], fp32],
        lanes: pl.Tensor[[batch, 32, 160], fp32],
        offsets: pl.Tensor[[tiles], int32],
        starts: pl.Tensor[[30], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(partials, state, lanes, offsets, starts))

    return kernel


_SHA = pypto.source_sha(_build)
FACTOR_REDUCE_SOURCE_SHA = "47e1bf482a6f3606"
pypto.register("timeopt_factor_reduce", _build, FACTOR_REDUCE_SOURCE_SHA)
pypto.assert_fresh("timeopt_factor_reduce")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(partials, offsets, starts, state, tiles):
    """将每条轨迹的 161 个归约结果写入 state，保留其余字段。"""
    timeopt.require_available()
    batch = int(partials.shape[0])
    if int(partials.shape[1]) != tiles or starts.numel() != 30:
        raise RuntimeError("timeopt_factor_reduce: partials 的 tile 数或 starts 的长度不符")
    kernel = _make_kernel(THREADS, batch, tiles)
    kernel[None, timeopt.workers(batch * 161, THREADS)](
        timeopt.check(partials, "partials", batch * tiles * 16, (batch, tiles, 16)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
        timeopt.scratch("factor_lanes", (batch, 32, 160), torch.float32, state.device),
        timeopt.check(offsets, "offsets", tiles, (tiles,), torch.int32),
        timeopt.check(starts, "starts", 30, (30,), torch.int32),
    )
