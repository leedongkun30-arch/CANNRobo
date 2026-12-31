# SPDX-License-Identifier: Apache-2.0
"""线搜索前的跨 tile 步长归约。每条轨迹一个线程，同时取原始和对偶步长的最小值。

从正无穷开始比较，跳过 NaN，整列 NaN 时封顶为 1，与 fminf 一致。
只写 state 的两个步长，避免在后续 search 之前往返 torch 做补齐和折半。
"""

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import timeopt

THREADS = 1
_INF = float("inf")


def _build(threads, batch, tiles):
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32

    @pl.simt.function(max_threads=threads)
    def body(step_bounds, state):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for b in pl.range(start, batch, stride):
            for direction in pl.range(0, 2):
                bound = _INF
                for tile in pl.range(0, tiles):
                    value = step_bounds[b, tile, direction]
                    if value < bound:  # noqa: PLR1730 - SIMT 不支持内置 min
                        bound = value
                step = 0.995 * bound
                capped = 1.0
                if step < 1.0:
                    capped = step
                state[b, 3 + direction] = capped

    @pl.jit(
        name=f"curobo_timeopt_search_bounds_{_SHA}_t{threads}_b{batch}T{tiles}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        step_bounds: pl.Tensor[[batch, tiles, 2], fp32],
        state: pl.Tensor[[batch, 336], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(step_bounds, state))

    return kernel


_SHA = pypto.source_sha(_build)
SEARCH_BOUNDS_SOURCE_SHA = "c5505b01c6acf98b"
pypto.register("timeopt_search_bounds", _build, SEARCH_BOUNDS_SOURCE_SHA)
pypto.assert_fresh("timeopt_search_bounds")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(step_bounds, state, tiles):
    """将各 tile 的步长上界乘安全系数并封顶，原地更新 state。"""
    timeopt.require_available()
    batch = int(step_bounds.shape[0])
    if int(step_bounds.shape[1]) != tiles:
        raise RuntimeError("timeopt_search_bounds: step_bounds 的 tile 数不符")
    kernel = _make_kernel(THREADS, batch, tiles)
    kernel[None, timeopt.workers(batch, THREADS)](
        timeopt.check(step_bounds, "step_bounds", batch * tiles * 2, (batch, tiles, 2)),
        timeopt.check(state, "state", batch * 336, (batch, 336)),
    )
