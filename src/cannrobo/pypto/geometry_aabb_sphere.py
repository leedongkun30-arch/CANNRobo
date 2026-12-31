# SPDX-License-Identifier: Apache-2.0
"""link-AABB 粗筛版自碰撞的逐球 kernel（仅 npu 设备）。

和 :mod:`cannrobo.pypto.geometry` 的逐球 kernel **只差一件事**：算出球对的
``d = (r_i+r_j)^2 - |p_i-p_j|^2`` 之后，``d > 0`` 时再查这对球所属 link 对的包围盒是否
重叠，不重叠就按 ``d = 0`` 处理。重叠判据写成"四个独立的 ``if`` 各加 1、最后要求计数为 4"
而不是嵌套 ``if``：每个 ``and`` 只有两个操作数（0.2.1 里实测过的形状），而且没有深嵌套。
link 对 CSR 没覆盖到的 pair 指向包围盒表的**哨兵行**（下标 ``num_links``，永久标记无效），
所以 kernel 里不需要 ``link >= 0`` 这一道判断。这与上游 ``self_collision_link_aabb_distance_kernel``
"先粗筛再精检"的结果相同（三种 reduction 都只关心 ``d > 0``），而且**绝大多数 pair 根本
不必读盒子**——和 :mod:`cannrobo.metal.geometry` 的 ``active_d`` 同一条结论。

为什么不在 :mod:`cannrobo.pypto.geometry` 里加一个 ``use_aabb`` 开关：框架约定一个入口
文件只允许一个 ``@pl.jit``，而那个文件已经有一个了；而且精确版是热路径，不该为了粗筛版
多带两个形参。代价是四个函数体与那边重复——这个框架里"少一层运行时分支"比"少几十行重复"
值钱得多（见 ``docs/pypto-notes.md`` §3.5）。

归约与 per-sphere-max 的梯度**直接复用** :mod:`cannrobo.pypto.geometry_reduce` 与
:mod:`cannrobo.pypto.geometry_psm_grad`：它们只读 ``best_value`` / ``best_index`` 和球心，
不碰 ``d``，所以与粗筛无关。

**工作单元**：一个线程一个 ``(batch·horizon, 球)``，只写自己那一行 ``out_vec`` /
``sparse_index``，零原子、累加顺序固定为 pair 列表顺序。零 UB 占用。

⚠️ **SIMT 里 ``pl.range`` 的循环下标是无符号 ``index``**（减法会回绕成巨大正数、``< 0``
永不成立）。本 kernel 查过：``row - bh * nspheres`` 数学上恒 ``>= 0``，不会回绕；
``best_slot = -1`` 只在 global-max 里用，它的赋值源 ``csr_entries[e, 1]`` 是 int32 张量读
而不是循环下标，和精确版那个已验证的 kernel 完全同构。

验证边界同 :mod:`cannrobo.pypto.geometry`。
"""

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto.geometry import (
    MODE_PER_SPHERE_MAX,
    MODE_SUM,
    block_budget,
)

#: 一个 block 的线程数，与精确版的逐球 kernel 同值（工作单元与量级完全相同，
#: ``items = num_bh × nspheres`` 在 10^4–10^5，``workers`` 恒为 56，所以越宽越好）。
THREADS = 512

#: 上游 ``LINK_AABB_EPSILON``：link 包围盒向外扩一点，避免相切漏判。
LINK_AABB_EPSILON = 1.0e-5


def _build(num_bh, nspheres, num_pairs, num_link_rows, mode, compute_grad):
    """造一个带 link-AABB 粗筛的逐球 kernel。所有参数都是编译期常量。

    Args:
        num_bh: ``batch * horizon``。
        nspheres: 球数。
        num_pairs: 球体对数。
        num_link_rows: 包围盒表的行数 = 碰撞 link 数 **+ 1**（末行是永久无效的哨兵，
            CSR 没覆盖到的 pair 指向它，这样 kernel 里不必再判 ``link >= 0``）。
        mode: :data:`cannrobo.pypto.geometry.MODE_GLOBAL_MAX` 等三种。
        compute_grad: 是否写梯度（只影响 sum 模式的本 kernel 行为）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    num_rows = num_bh * nspheres
    num_entries = max(2 * num_pairs, 1)
    num_pair_rows = max(num_pairs, 1)

    # 四个模式写成四个独立的 SIMT 函数体（精确版同构）：没被选中的
    # ``@pl.simt.function`` 永远不会被解析，所以多写几个版本是零成本的。

    @pl.simt.function(max_threads=THREADS)
    def body_max(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        pair_links,
        aabb,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for row in pl.range(start, num_rows, step):
            bh = row // nspheres
            s = row - bh * nspheres
            if pl.simt.cast(sparse[row], int32) != 0:
                out_vec[row, 0] = 0.0
                out_vec[row, 1] = 0.0
                out_vec[row, 2] = 0.0
                out_vec[row, 3] = 0.0
                sparse[row] = 0
            ax = spheres[bh, s, 0]
            ay = spheres[bh, s, 1]
            az = spheres[bh, s, 2]
            ar = spheres[bh, s, 3] + padding[s]
            best = 0.0
            best_slot = -1
            # global-max 每对只算一次，交给 i 端那个球（side == 0）。
            for e in pl.range(csr_offsets[s], csr_offsets[s + 1]):
                if csr_entries[e, 2] == 0:
                    q = csr_entries[e, 0]
                    br = spheres[bh, q, 3] + padding[q]
                    dist = 0.0
                    if ar >= 0.0 and br >= 0.0:
                        dx = ax - spheres[bh, q, 0]
                        dy = ay - spheres[bh, q, 1]
                        dz = az - spheres[bh, q, 2]
                        rsum = ar + br
                        sq = dx * dx + dy * dy + dz * dz
                        dist = rsum * rsum - sq
                    # 只有 d > 0 的 pair 才值得读盒子（link_aabbs_overlap）。
                    if dist > 0.0:
                        pr = csr_entries[e, 1]
                        la = pair_links[pr, 0]
                        lb = pair_links[pr, 1]
                        hit = 0
                        if aabb[bh, la, 3] >= 0.0 and aabb[bh, lb, 3] >= 0.0:
                            hit = 1
                        if aabb[bh, la, 0] <= aabb[bh, lb, 4] and aabb[bh, lb, 0] <= aabb[bh, la, 4]:
                            hit = hit + 1
                        if aabb[bh, la, 1] <= aabb[bh, lb, 5] and aabb[bh, lb, 1] <= aabb[bh, la, 5]:
                            hit = hit + 1
                        if aabb[bh, la, 2] <= aabb[bh, lb, 6] and aabb[bh, lb, 2] <= aabb[bh, la, 6]:
                            hit = hit + 1
                        if hit != 4:
                            dist = 0.0
                    # 严格大于：平局取 pair 列表里靠前的一对（与 torch / CUDA 一致）。
                    if dist > best:
                        best = dist
                        best_slot = csr_entries[e, 1]
            best_value[row] = best
            best_index[row] = best_slot

    @pl.simt.function(max_threads=THREADS)
    def body_sum(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        pair_links,
        aabb,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        wgt = weight[0]
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for row in pl.range(start, num_rows, step):
            bh = row // nspheres
            s = row - bh * nspheres
            if pl.simt.cast(sparse[row], int32) != 0:
                out_vec[row, 0] = 0.0
                out_vec[row, 1] = 0.0
                out_vec[row, 2] = 0.0
                out_vec[row, 3] = 0.0
                sparse[row] = 0
            ax = spheres[bh, s, 0]
            ay = spheres[bh, s, 1]
            az = spheres[bh, s, 2]
            ar = spheres[bh, s, 3] + padding[s]
            total = 0.0
            grad_x = 0.0
            grad_y = 0.0
            grad_z = 0.0
            touched = 0
            # sum 模式两端都要走：各自累加自己的梯度，距离只由 i 端累加一次。
            for e in pl.range(csr_offsets[s], csr_offsets[s + 1]):
                q = csr_entries[e, 0]
                br = spheres[bh, q, 3] + padding[q]
                bx = spheres[bh, q, 0]
                by = spheres[bh, q, 1]
                bz = spheres[bh, q, 2]
                dist = 0.0
                if ar >= 0.0 and br >= 0.0:
                    dx = ax - bx
                    dy = ay - by
                    dz = az - bz
                    rsum = ar + br
                    sq = dx * dx + dy * dy + dz * dz
                    dist = rsum * rsum - sq
                if dist > 0.0:
                    pr = csr_entries[e, 1]
                    la = pair_links[pr, 0]
                    lb = pair_links[pr, 1]
                    hit = 0
                    if aabb[bh, la, 3] >= 0.0 and aabb[bh, lb, 3] >= 0.0:
                        hit = 1
                    if aabb[bh, la, 0] <= aabb[bh, lb, 4] and aabb[bh, lb, 0] <= aabb[bh, la, 4]:
                        hit = hit + 1
                    if aabb[bh, la, 1] <= aabb[bh, lb, 5] and aabb[bh, lb, 1] <= aabb[bh, la, 5]:
                        hit = hit + 1
                    if aabb[bh, la, 2] <= aabb[bh, lb, 6] and aabb[bh, lb, 2] <= aabb[bh, la, 6]:
                        hit = hit + 1
                    if hit != 4:
                        dist = 0.0
                if dist > 0.0:
                    touched = 1
                    if csr_entries[e, 2] == 0:
                        total = total + dist
                    grad_x = grad_x + wgt * (bx - ax)
                    grad_y = grad_y + wgt * (by - ay)
                    grad_z = grad_z + wgt * (bz - az)
            best_value[row] = total
            if touched != 0 and wgt != 0.0:
                out_vec[row, 0] = grad_x
                out_vec[row, 1] = grad_y
                out_vec[row, 2] = grad_z
                out_vec[row, 3] = -wgt
                sparse[row] = 1

    @pl.simt.function(max_threads=THREADS)
    def body_sum_nograd(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        pair_links,
        aabb,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for row in pl.range(start, num_rows, step):
            bh = row // nspheres
            s = row - bh * nspheres
            if pl.simt.cast(sparse[row], int32) != 0:
                out_vec[row, 0] = 0.0
                out_vec[row, 1] = 0.0
                out_vec[row, 2] = 0.0
                out_vec[row, 3] = 0.0
                sparse[row] = 0
            ax = spheres[bh, s, 0]
            ay = spheres[bh, s, 1]
            az = spheres[bh, s, 2]
            ar = spheres[bh, s, 3] + padding[s]
            total = 0.0
            # 不算梯度时只需要 i 端的 d 之和，j 端那一半条目可以整体跳过。
            for e in pl.range(csr_offsets[s], csr_offsets[s + 1]):
                if csr_entries[e, 2] == 0:
                    q = csr_entries[e, 0]
                    br = spheres[bh, q, 3] + padding[q]
                    dist = 0.0
                    if ar >= 0.0 and br >= 0.0:
                        dx = ax - spheres[bh, q, 0]
                        dy = ay - spheres[bh, q, 1]
                        dz = az - spheres[bh, q, 2]
                        rsum = ar + br
                        sq = dx * dx + dy * dy + dz * dz
                        dist = rsum * rsum - sq
                    if dist > 0.0:
                        pr = csr_entries[e, 1]
                        la = pair_links[pr, 0]
                        lb = pair_links[pr, 1]
                        hit = 0
                        if aabb[bh, la, 3] >= 0.0 and aabb[bh, lb, 3] >= 0.0:
                            hit = 1
                        if aabb[bh, la, 0] <= aabb[bh, lb, 4] and aabb[bh, lb, 0] <= aabb[bh, la, 4]:
                            hit = hit + 1
                        if aabb[bh, la, 1] <= aabb[bh, lb, 5] and aabb[bh, lb, 1] <= aabb[bh, la, 5]:
                            hit = hit + 1
                        if aabb[bh, la, 2] <= aabb[bh, lb, 6] and aabb[bh, lb, 2] <= aabb[bh, la, 6]:
                            hit = hit + 1
                        if hit != 4:
                            dist = 0.0
                    if dist > 0.0:
                        total = total + dist
            best_value[row] = total

    @pl.simt.function(max_threads=THREADS)
    def body_psm(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        pair_links,
        aabb,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for row in pl.range(start, num_rows, step):
            bh = row // nspheres
            s = row - bh * nspheres
            if pl.simt.cast(sparse[row], int32) != 0:
                out_vec[row, 0] = 0.0
                out_vec[row, 1] = 0.0
                out_vec[row, 2] = 0.0
                out_vec[row, 3] = 0.0
                sparse[row] = 0
            ax = spheres[bh, s, 0]
            ay = spheres[bh, s, 1]
            az = spheres[bh, s, 2]
            ar = spheres[bh, s, 3] + padding[s]
            best = 0.0
            best_slot = 0
            for e in pl.range(csr_offsets[s], csr_offsets[s + 1]):
                q = csr_entries[e, 0]
                br = spheres[bh, q, 3] + padding[q]
                dist = 0.0
                if ar >= 0.0 and br >= 0.0:
                    dx = ax - spheres[bh, q, 0]
                    dy = ay - spheres[bh, q, 1]
                    dz = az - spheres[bh, q, 2]
                    rsum = ar + br
                    sq = dx * dx + dy * dy + dz * dz
                    dist = rsum * rsum - sq
                if dist > 0.0:
                    pr = csr_entries[e, 1]
                    la = pair_links[pr, 0]
                    lb = pair_links[pr, 1]
                    hit = 0
                    if aabb[bh, la, 3] >= 0.0 and aabb[bh, lb, 3] >= 0.0:
                        hit = 1
                    if aabb[bh, la, 0] <= aabb[bh, lb, 4] and aabb[bh, lb, 0] <= aabb[bh, la, 4]:
                        hit = hit + 1
                    if aabb[bh, la, 1] <= aabb[bh, lb, 5] and aabb[bh, lb, 1] <= aabb[bh, la, 5]:
                        hit = hit + 1
                    if aabb[bh, la, 2] <= aabb[bh, lb, 6] and aabb[bh, lb, 2] <= aabb[bh, la, 6]:
                        hit = hit + 1
                    if hit != 4:
                        dist = 0.0
                # d 相等时 partner 下标大者胜，等价于上游
                # ``(float_bits(d) << 32) | partner`` 的 64 位 atomicMax。
                if dist > 0.0:
                    if dist > best:
                        best = dist
                        best_slot = q
                    elif dist == best and q > best_slot:
                        # SIMT 里没有 builtins，写不了 max(best_slot, q)。
                        best_slot = q
            best_value[row] = best
            best_index[row] = best_slot

    if mode == MODE_PER_SPHERE_MAX:
        selected = body_psm
    elif mode == MODE_SUM:
        selected = body_sum if compute_grad else body_sum_nograd
    else:
        selected = body_max

    @pl.jit(
        name=f"curobo_sc_aabb_sphere_{_SHA}_t{THREADS}_m{mode}g{int(compute_grad)}"
        f"_b{num_bh}s{nspheres}p{num_pairs}l{num_link_rows}"
    )
    def kernel(
        spheres: pl.Tensor[[num_bh, nspheres, 4], fp32],
        padding: pl.Tensor[[nspheres], fp32],
        weight: pl.Tensor[[1], fp32],
        csr_offsets: pl.Tensor[[nspheres + 1], int32],
        csr_entries: pl.Tensor[[num_entries, 3], int32],
        pair_links: pl.Tensor[[num_pair_rows, 2], int32],
        aabb: pl.Tensor[[num_bh, num_link_rows, 8], fp32],
        out_vec: pl.Tensor[[num_rows, 4], fp32],
        sparse: pl.Tensor[[num_rows], uint8],
        best_value: pl.Tensor[[num_rows], fp32],
        best_index: pl.Tensor[[num_rows], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                selected,
                threads=THREADS,
                args=(
                    spheres,
                    padding,
                    weight,
                    csr_offsets,
                    csr_entries,
                    pair_links,
                    aabb,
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
AABB_SPHERE_SOURCE_SHA = "f5dcde971bb3d727"

pypto.register("sc_aabb_sphere", _build, AABB_SPHERE_SOURCE_SHA)
# 导入期校验一次；放进调用路径会很贵，见 :mod:`cannrobo.pypto.geometry`。
pypto.assert_fresh("sc_aabb_sphere")

_make_kernel = lru_cache(maxsize=64)(_build)


def _workers(work_items: int) -> int:
    """Host 侧 worker 数，规则与 :func:`cannrobo.pypto.geometry._workers` 相同。"""
    return max(1, min(block_budget(), -(-work_items // THREADS)))


def launch(
    spheres: torch.Tensor,
    padding: torch.Tensor,
    weight: torch.Tensor,
    layout,
    link_layout,
    aabb: torch.Tensor,
    out_vec: torch.Tensor,
    sparse: torch.Tensor,
    best_value: torch.Tensor,
    best_index: torch.Tensor,
    num_bh: int,
    mode: int,
    compute_grad: bool,
) -> None:
    """启动带 link-AABB 粗筛的逐球 kernel。张量已由调用方检查。

    Args:
        layout: :class:`cannrobo.pypto.geometry.PairLayout`。
        link_layout: :class:`cannrobo.pypto.geometry_aabb.LinkLayout`。
        aabb: ``(num_bh, num_links + 1, 8)``，由 ``geometry_aabb`` 的 kernel 先填好，
            末行是永久无效的哨兵。
    """
    kernel = _make_kernel(
        num_bh,
        layout.num_spheres,
        layout.num_pairs,
        link_layout.num_links + 1,
        mode,
        bool(compute_grad),
    )
    kernel[None, _workers(num_bh * layout.num_spheres)](
        spheres,
        padding,
        weight,
        layout.csr_offsets,
        layout.csr_entries,
        link_layout.pair_links,
        aabb,
        out_vec,
        sparse,
        best_value,
        best_index,
    )


__all__ = ["AABB_SPHERE_SOURCE_SHA", "LINK_AABB_EPSILON", "THREADS", "launch"]
