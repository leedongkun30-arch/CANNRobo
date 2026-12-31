# SPDX-License-Identifier: Apache-2.0
"""自碰撞距离的跨球归约 kernel（仅 npu 设备）。

:mod:`cannrobo.pypto.geometry` 的逐球 kernel 把每个 ``(batch·horizon, 球)`` 的结果留在
GM 暂存里。这里为每个 ``(batch, horizon)`` 做最后一步归约。

- global-max：跨球取最大的 ``d``（平局取 pair 列表里靠前的一对），写
  ``out_distance = 0.5 * w * d``；``compute_grad`` 时再写最大 pair 两端的两行梯度
  （复刻 ``finalize_collision_results``）。``d <= 0`` 时写 0 且不写梯度。
- sum / per-sphere-max：把逐球的部分和按球序相加，写 ``out_distance = 0.5 * w * sum``
  （复刻 ``finalize_sum_collision_results`` 的距离部分；梯度行已经由前面的 kernel 写完）。

这是独立模块而不是 :mod:`cannrobo.pypto.geometry` 里的第二个 kernel，因为框架约定
一个入口文件只允许一个 ``@pl.jit``；跨球归约必须换一次 kernel 启动，因为它需要球方向上
的全局屏障，而 SIMT 只有 block 内的 ``syncthreads``。

global-max 每组最多 8 个线程。各线程先沿自己的跨步序列取最大，再将结果写回自己
已经读完的第一行。组内首线程在 block 屏障后合并，两个阶段都按原始 pair 下标打破
平局。因此不用额外暂存，且每个状态只有一个线程写最终距离和两个端点的梯度。
sum / per-sphere-max 仍由单线程沿球序相加，保持浮点舍入顺序。

验证边界同 :mod:`cannrobo.pypto.geometry`。
"""

import math
from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto.geometry import block_budget

#: THREADS 可覆盖每个 block 的线程数。LANES 为 global-max 每个状态的线程数上限。
THREADS = None
LANES = 8


def _build(num_bh, nspheres, num_pairs, mode, compute_grad, threads, lanes):
    """造一个跨球归约 kernel。所有参数都是编译期常量。

    Args:
        num_bh: ``batch * horizon``。
        nspheres: 球数。
        num_pairs: 球体对数。
        mode: 0 = global-max，1 = sum，2 = per-sphere-max（后两者归约相同）。
        compute_grad: 是否写梯度（只有 global-max 在本 kernel 里写梯度）。
        threads: 每个 block 的线程数。
        lanes: 每个状态的线程数，必须整除 threads。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    num_rows = num_bh * nspheres
    num_pair_rows = max(num_pairs, 1)
    want_grad = bool(compute_grad) and mode == 0

    @pl.simt.function(max_threads=threads)
    def body_max(
        spheres,
        padding,
        weight,
        pairs,
        out_distance,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        wgt = weight[0]
        half_w = 0.5 * wgt
        tid = pl.simt.linear_thread_idx()
        lane = tid % lanes
        start = (pl.simt.block_idx().x * threads + tid) // lanes
        step = pl.simt.grid_dim().x * (threads // lanes)
        for bh in pl.range(start, num_bh, step):
            best = 0.0
            best_pair = -1
            base = bh * nspheres
            for s in pl.range(lane, nspheres, lanes):
                dist = best_value[base + s]
                cand = best_index[base + s]
                if dist > best:
                    best = dist
                    best_pair = cand
                elif dist == best and dist > 0.0 and cand < best_pair:
                    best_pair = cand
            # 不同线程读取的行互不相交，首行在此后仅用于组内合并。
            best_value[base + lane] = best
            best_index[base + lane] = best_pair
        # 尾部没有任务的线程也必须到达屏障。合并循环沿用相同的 block 映射。
        pl.simt.syncthreads()
        if lane == 0:
            for bh in pl.range(start, num_bh, step):
                base = bh * nspheres
                best = best_value[base]
                best_pair = best_index[base]
                for j in pl.range(1, lanes):
                    dist = best_value[base + j]
                    cand = best_index[base + j]
                    if dist > best:
                        best = dist
                        best_pair = cand
                    elif dist == best and dist > 0.0 and cand < best_pair:
                        best_pair = cand
                if best > 0.0:
                    out_distance[bh] = half_w * best
                    if want_grad:
                        si = pairs[best_pair, 0]
                        sj = pairs[best_pair, 1]
                        gx = wgt * (spheres[bh, si, 0] - spheres[bh, sj, 0])
                        gy = wgt * (spheres[bh, si, 1] - spheres[bh, sj, 1])
                        gz = wgt * (spheres[bh, si, 2] - spheres[bh, sj, 2])
                        out_vec[base + si, 0] = -gx
                        out_vec[base + si, 1] = -gy
                        out_vec[base + si, 2] = -gz
                        out_vec[base + si, 3] = -wgt
                        sparse[base + si] = 1
                        out_vec[base + sj, 0] = gx
                        out_vec[base + sj, 1] = gy
                        out_vec[base + sj, 2] = gz
                        out_vec[base + sj, 3] = -wgt
                        sparse[base + sj] = 1
                else:
                    out_distance[bh] = 0.0

    @pl.simt.function(max_threads=threads)
    def body_sum(
        spheres,
        padding,
        weight,
        pairs,
        out_distance,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        half_w = 0.5 * weight[0]
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for bh in pl.range(start, num_bh, step):
            total = 0.0
            base = bh * nspheres
            for s in pl.range(0, nspheres):
                total = total + best_value[base + s]
            out_distance[bh] = half_w * total

    selected = body_max if mode == 0 else body_sum

    @pl.jit(
        name=f"curobo_sc_finalize_{_SHA}_t{threads}_m{mode}g{int(want_grad)}_{cc.shape_tag(locals())}"
    )
    def kernel(
        spheres: pl.Tensor[[num_bh, nspheres, 4], fp32],
        padding: pl.Tensor[[nspheres], fp32],
        weight: pl.Tensor[[1], fp32],
        pairs: pl.Tensor[[num_pair_rows, 2], int32],
        out_distance: pl.Tensor[[num_bh], fp32],
        out_vec: pl.Tensor[[num_rows, 4], fp32],
        sparse: pl.Tensor[[num_rows], uint8],
        best_value: pl.Tensor[[num_rows], fp32],
        best_index: pl.Tensor[[num_rows], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                selected,
                threads=threads,
                args=(
                    spheres,
                    padding,
                    weight,
                    pairs,
                    out_distance,
                    out_vec,
                    sparse,
                    best_value,
                    best_index,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里治 II-12 的缓存复用。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
REDUCE_SOURCE_SHA = "36ebc6360120db27"

pypto.register("sc_finalize", _build, REDUCE_SOURCE_SHA)
# 导入期校验一次；放进调用路径会很贵，见 :mod:`cannrobo.pypto.geometry`。
pypto.assert_fresh("sc_finalize")

_make_kernel = lru_cache(maxsize=64)(_build)


def _workers(work_items: int, threads: int) -> int:
    """Host 侧 worker 数，规则与 :func:`cannrobo.pypto.geometry._workers` 相同。"""
    return max(1, min(block_budget(), -(-work_items // threads)))


def launch(
    spheres: torch.Tensor,
    padding: torch.Tensor,
    weight: torch.Tensor,
    layout,
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse: torch.Tensor,
    best_value: torch.Tensor,
    best_index: torch.Tensor,
    num_bh: int,
    mode: int,
    compute_grad: bool,
) -> None:
    """启动跨球归约 kernel。张量由 :mod:`cannrobo.pypto.geometry` 检查过，这里不重复检查。

    Args:
        layout: :class:`cannrobo.pypto.geometry.PairLayout`。
        mode: 0 = global-max，1 = sum，2 = per-sphere-max。
    """
    lanes = 1
    if mode == 0:
        lanes = min(LANES, layout.num_spheres)
        if THREADS is None:
            threads = cc.fill_threads(num_bh, low=1, high=256 // lanes) * lanes
        else:
            threads = THREADS
            lanes = math.gcd(threads, lanes)
    else:
        threads = THREADS if THREADS is not None else cc.fill_threads(num_bh)
    kernel = _make_kernel(
        num_bh, layout.num_spheres, layout.num_pairs, mode, bool(compute_grad), threads, lanes
    )
    workers = _workers(num_bh * lanes, threads)
    kernel[None, workers](
        spheres,
        padding,
        weight,
        layout.pairs,
        out_distance,
        out_vec,
        sparse,
        best_value,
        best_index,
    )


__all__ = ["LANES", "REDUCE_SOURCE_SHA", "THREADS", "launch"]
