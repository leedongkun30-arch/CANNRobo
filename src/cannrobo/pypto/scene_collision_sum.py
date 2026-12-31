# SPDX-License-Identifier: Apache-2.0
"""``sum_distance`` 的逐状态求和 kernel（场景碰撞，仅 npu）。

碰撞 kernel 把每球的加权代价暂存在 ``gradient[..., 3]``（那一列本来恒为 0），这里每线程
负责一个状态，按球序串行累加并把暂存位清零，再按 ``overwrite`` 覆盖或累加到
``distance`` 平铺后的前 ``num_states`` 个元素——和 :mod:`cannrobo.metal.scene_collision`
的 ``state_sum`` 同一手法。

**为什么要单独一个 kernel**：跨球归约需要一次全局屏障，SIMT 只有 block 内 ``syncthreads``、
没有跨 block 屏障，所以只能换一次 kernel 启动（同一 Stream 上顺序执行）。框架 lint 规则
PL02 要求一个入口文件一个 ``@pl.jit``，所以它是独立模块。

**工作单元**：一个线程一个状态，``items = batch · horizon``。block 宽度**按 items 自动挑**
（:func:`cannrobo.pypto.cost_common.fill_threads`：最窄但仍铺满核预算的那一档），
理由见 :data:`THREADS` 的注释——写死 32 时 ``mpc_step`` 的 324 个状态只用到 11 个核。
每轮先读 16 个球的代价，按原顺序逐个加到同一个 fp32 累加器，再清空这 16 个暂存位。
末尾不足 16 个球仍逐个处理。这样能并行发起访存，同时保持原有的加法顺序。
展开宽度的实测见 ``docs/perf.md`` 昇腾第十八轮。

⚠️ 本文件不能加 ``from __future__ import annotations``（会让 ``@pl.jit`` 静默失效）。
"""

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc

#: block 宽度的**覆盖**值；``None`` 表示按工作项数自动挑（:func:`cost_common.fill_threads`）。
#: 原来写死 32，依据是"``items`` 是状态数（10^1–10^3），取小才铺得开核"——方向对但 32 仍太宽：
#: ``mpc_step`` 实测 ``num_states = 324``，``ceil(324/32) = 11`` 个 worker，**56 个核只用 11 个**。
#: 自动规则取 ``ceil(items / 核预算)``：324 → 6 个线程 / 54 个 worker，实测 121.8 → 55.0 µs
#: （**2.22×**；每个状态仍由单线程按球序升序累加，所以输出**逐位相同**，见 §20.3 的扫参表）。
#: 基准脚本靠设这个变量扫参，所以保留它作为覆盖口。
THREADS = None


def _build(threads, num_states, num_rows, num_spheres, overwrite):
    """造一个逐状态求和 kernel。所有参数都是编译期常量。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        num_states: ``batch * horizon``。
        num_rows: ``num_states * num_spheres``（两个缓冲的平铺长度）。
        num_spheres: 每状态的球数。
        overwrite: 覆盖写还是累加（第一种存储覆盖）。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    stop = num_spheres // 16 * 16

    @pl.simt.function(max_threads=threads)
    def body(distance, gradient):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for state in pl.range(start, num_states, step):
            base = state * num_spheres
            acc = 0.0
            for j in pl.range(0, stop, 16):
                # 分离加载、累加和清零。不可先计算局部和，否则会改变 fp32 舍入。
                row = base + j
                v0 = gradient[row, 3]
                v1 = gradient[row + 1, 3]
                v2 = gradient[row + 2, 3]
                v3 = gradient[row + 3, 3]
                v4 = gradient[row + 4, 3]
                v5 = gradient[row + 5, 3]
                v6 = gradient[row + 6, 3]
                v7 = gradient[row + 7, 3]
                v8 = gradient[row + 8, 3]
                v9 = gradient[row + 9, 3]
                v10 = gradient[row + 10, 3]
                v11 = gradient[row + 11, 3]
                v12 = gradient[row + 12, 3]
                v13 = gradient[row + 13, 3]
                v14 = gradient[row + 14, 3]
                v15 = gradient[row + 15, 3]
                acc = acc + v0
                acc = acc + v1
                acc = acc + v2
                acc = acc + v3
                acc = acc + v4
                acc = acc + v5
                acc = acc + v6
                acc = acc + v7
                acc = acc + v8
                acc = acc + v9
                acc = acc + v10
                acc = acc + v11
                acc = acc + v12
                acc = acc + v13
                acc = acc + v14
                acc = acc + v15
                gradient[row, 3] = 0.0
                gradient[row + 1, 3] = 0.0
                gradient[row + 2, 3] = 0.0
                gradient[row + 3, 3] = 0.0
                gradient[row + 4, 3] = 0.0
                gradient[row + 5, 3] = 0.0
                gradient[row + 6, 3] = 0.0
                gradient[row + 7, 3] = 0.0
                gradient[row + 8, 3] = 0.0
                gradient[row + 9, 3] = 0.0
                gradient[row + 10, 3] = 0.0
                gradient[row + 11, 3] = 0.0
                gradient[row + 12, 3] = 0.0
                gradient[row + 13, 3] = 0.0
                gradient[row + 14, 3] = 0.0
                gradient[row + 15, 3] = 0.0
            for k in pl.range(stop, num_spheres):
                acc = acc + gradient[base + k, 3]
                gradient[base + k, 3] = 0.0
            if overwrite:
                distance[state] = acc
            else:
                distance[state] = distance[state] + acc

    @pl.jit(name=f"curobo_scene_state_sum_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        distance: pl.Tensor[[num_rows], fp32],
        gradient: pl.Tensor[[num_rows, 4], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(distance, gradient))

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
SUM_SOURCE_SHA = "dbdf6ed2aa26b8d5"

pypto.register("scene_state_sum", _build, SUM_SOURCE_SHA)
pypto.assert_fresh("scene_state_sum")

_make_kernel = lru_cache(maxsize=16)(_build)


def launch(distance, gradient, num_states, num_spheres, overwrite):
    """启动逐状态求和 kernel。``distance`` / ``gradient`` 是碰撞 kernel 已经检查过的视图。"""
    num_rows = num_states * num_spheres
    threads = THREADS if THREADS is not None else cc.fill_threads(num_states)
    kernel = _make_kernel(threads, num_states, num_rows, num_spheres, bool(overwrite))
    kernel[None, cc.workers(num_states, threads)](distance, gradient)


__all__ = ["SUM_SOURCE_SHA", "THREADS", "launch"]
