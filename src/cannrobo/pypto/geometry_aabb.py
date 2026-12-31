# SPDX-License-Identifier: Apache-2.0
"""link 包围盒 kernel（仅 npu 设备）+ link-AABB 粗筛版自碰撞的公共入口。

复刻上游 ``self_collision_link_aabb_distance_kernel``（``kernels/geometry/self_collision/``）
的 ``compute_link_aabbs`` 一段。语义、CSR 布局与三种 reduction 的定义见
:mod:`cannrobo.backends.torch_ref.geometry` 的模块 docstring，这里只记实现。
设计一比一照抄 :mod:`cannrobo.metal.geometry` 的 ``sc_link_aabb``（它已经做过"每线程一个
(batch·horizon, link)"这一步改写），不从 CUDA 版重想。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(batch·horizon, link)``，沿该 link 的球体 CSR 扫一遍
取 min/max，写自己那 8 个 float：``[lo xyz, 有效标记, hi xyz, 有效标记]``。只写自己那一行，
零原子、零 UB 占用。有效标记写 1 / -1 而不是用 ``±inf`` 当哨兵（Metal 版用 ``INFINITY``，
这边不想依赖 DSL 对 ``inf`` 字面量的支持），没有半径 ``>= 0`` 的球体的 link 标记为 -1，
与任何 link 都判不重叠——等价于 kernel 的"无有效球体则跳过"。

**每次调用的 kernel 启动**（与 Metal 版的分解完全相同）：

1. ``sc_aabb``（本文件）：每 ``(bh, link)`` 一个线程算包围盒；
2. ``sc_aabb_sphere``（:mod:`cannrobo.pypto.geometry_aabb_sphere`）：每 ``(bh, 球)``
   一个线程，算球对的 ``d``，``d > 0`` 时才查所属 link 对的盒子是否重叠（link 对 CSR 没覆盖到的 pair 指向包围盒表的**哨兵行**
   ``num_links``——它的球体 CSR 段为空，所以永久标记无效，于是逐球 kernel 里不需要
   ``link >= 0`` 这一道判断）；
3. per-sphere-max 且要梯度时多一个 ``sc_psm_grad``（**直接复用**
   :mod:`cannrobo.pypto.geometry_psm_grad`）；
4. ``sc_finalize``（**直接复用** :mod:`cannrobo.pypto.geometry_reduce`）做跨球归约。

第 3、4 步能原样复用，是因为它们只读 ``best_value`` / ``best_index`` 和球心，不碰 ``d``，
与粗筛无关。所以粗筛版总共只多**一次**启动（第 1 步），而不是多一整套 kernel。

**为什么粗筛不预先算成"每 link 对一个重叠标记"**：那要第三个 kernel（每 ``(bh, link 对)``
一个线程）再加一次启动（实测 40–90 µs，和这两个 kernel 的设备时间同量级），换来的是逐球
kernel 里少读几个 float——而那几个 float 只在 ``d > 0`` 时才读，在真实场景里是少数。

**特化**：SIMT 的 Tensor 形参必须是静态 shape，所以 ``(num_bh, nspheres, num_pairs,
num_links, 条目数)`` 都是 Python 闭包常量，按 :func:`functools.lru_cache` 缓存编译产物。

验证边界同 :mod:`cannrobo.pypto.geometry`。

⚠️ **本文件不能加 ``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，
``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数。
"""

from dataclasses import dataclass
from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto.geometry import (
    MODE_GLOBAL_MAX,
    MODE_PER_SPHERE_MAX,
    MODE_SUM,
    block_budget,
)
from cannrobo.pypto.geometry_aabb_sphere import LINK_AABB_EPSILON

#: 一个 block 的线程数。工作单元是 ``(batch·horizon, link)``，``items`` 在 10^3–10^5，
#: ``ceil(items/threads)`` 通常远超 56，所以和逐球 kernel 同一个取舍：越宽越好。
#: 实测扫描见 ``docs/pypto-notes.md`` 本组的笔记一节。
THREADS = 256

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 PyPTO。
STATS = {"sc_aabb": 0, "sc_aabb_sphere": 0, "sc_psm_grad": 0, "sc_finalize": 0}

#: 入口调用次数。
CALLS = {"self_collision_distance_link_aabb": 0}


def _build(num_bh, nspheres, num_link_rows, num_entries):
    """造 link 包围盒 kernel。所有参数都是编译期常量。

    Args:
        num_bh: ``batch * horizon``。
        nspheres: 球数（球体张量的中间维）。
        num_link_rows: 碰撞 link 数 **+ 1**。末行是哨兵：它的 CSR 段为空，于是自然走到
            ``touched == 0`` 的分支、被标记成无效，link 对 CSR 没覆盖到的 pair 指向它。
        num_entries: link→球 CSR 的条目数（至少 1，SIMT 形参 shape 不能为 0）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    num_rows = num_bh * num_link_rows
    # fp32 的上界是 3.4e38，这个值当 ±inf 的替身够用（球心与半径都是米，量级 10^0）。
    big = 3.0e38

    @pl.simt.function(max_threads=THREADS)
    def body(spheres, padding, link_offsets, link_spheres, aabb):
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for row in pl.range(start, num_rows, step):
            bh = row // num_link_rows
            lk = row - bh * num_link_rows
            lo0 = big
            lo1 = big
            lo2 = big
            hi0 = -big
            hi1 = -big
            hi2 = -big
            touched = 0
            for e in pl.range(link_offsets[lk], link_offsets[lk + 1]):
                s = link_spheres[e]
                r = spheres[bh, s, 3] + padding[s]
                if r >= 0.0:
                    touched = 1
                    xl = spheres[bh, s, 0] - r
                    xh = spheres[bh, s, 0] + r
                    yl = spheres[bh, s, 1] - r
                    yh = spheres[bh, s, 1] + r
                    zl = spheres[bh, s, 2] - r
                    zh = spheres[bh, s, 2] + r
                    # SIMT 里没有 builtins（``min()`` 不可用），而 ``pl.simt.min`` 要求两侧
                    # 同为张量读、配不上寄存器里的值，所以只能写成 if。
                    if xl < lo0:  # noqa: PLR1730
                        lo0 = xl
                    if xh > hi0:  # noqa: PLR1730
                        hi0 = xh
                    if yl < lo1:  # noqa: PLR1730
                        lo1 = yl
                    if yh > hi1:  # noqa: PLR1730
                        hi1 = yh
                    if zl < lo2:  # noqa: PLR1730
                        lo2 = zl
                    if zh > hi2:  # noqa: PLR1730
                        hi2 = zh
            if touched != 0:
                aabb[bh, lk, 0] = lo0 - LINK_AABB_EPSILON
                aabb[bh, lk, 1] = lo1 - LINK_AABB_EPSILON
                aabb[bh, lk, 2] = lo2 - LINK_AABB_EPSILON
                aabb[bh, lk, 3] = 1.0
                aabb[bh, lk, 4] = hi0 + LINK_AABB_EPSILON
                aabb[bh, lk, 5] = hi1 + LINK_AABB_EPSILON
                aabb[bh, lk, 6] = hi2 + LINK_AABB_EPSILON
                aabb[bh, lk, 7] = 1.0
            else:
                aabb[bh, lk, 0] = 0.0
                aabb[bh, lk, 1] = 0.0
                aabb[bh, lk, 2] = 0.0
                aabb[bh, lk, 3] = -1.0
                aabb[bh, lk, 4] = 0.0
                aabb[bh, lk, 5] = 0.0
                aabb[bh, lk, 6] = 0.0
                aabb[bh, lk, 7] = -1.0

    @pl.jit(
        name=f"curobo_sc_aabb_{_SHA}_t{THREADS}_b{num_bh}s{nspheres}"
        f"l{num_link_rows}e{num_entries}"
    )
    def kernel(
        spheres: pl.Tensor[[num_bh, nspheres, 4], fp32],
        padding: pl.Tensor[[nspheres], fp32],
        link_offsets: pl.Tensor[[num_link_rows + 1], int32],
        link_spheres: pl.Tensor[[num_entries], int32],
        aabb: pl.Tensor[[num_bh, num_link_rows, 8], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=THREADS,
                args=(spheres, padding, link_offsets, link_spheres, aabb),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里治 II-12 的缓存复用。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
AABB_SOURCE_SHA = "db37d3a63546a436"

pypto.register("sc_aabb", _build, AABB_SOURCE_SHA)
# 导入期校验一次；放进调用路径会很贵，见 :mod:`cannrobo.pypto.geometry`。
pypto.assert_fresh("sc_aabb")

_make_kernel = lru_cache(maxsize=32)(_build)


@dataclass(frozen=True)
class LinkLayout:
    """link-AABB 粗筛的静态布局（npu 上的 int32 张量）。

    Attributes:
        num_links: 碰撞 link 数。
        num_entries: ``link_spheres`` 的长度（至少 1）。
        link_offsets: ``(num_links + 2,)``，link 的球体 CSR 偏移；末尾多一项（与前一项相等）
            是哨兵 link 的空段。
        link_spheres: ``(E,)``，按 link 分组的球体下标。
        pair_links: ``(P, 2)``，每个球体对所属 link 对的两个 link；CSR 未覆盖的 pair 指向
            哨兵行 ``num_links``。
    """

    num_links: int
    num_entries: int
    link_offsets: torch.Tensor
    link_spheres: torch.Tensor
    pair_links: torch.Tensor


def build_link_layout(
    link_sphere_indices: torch.Tensor,
    link_sphere_offsets: torch.Tensor,
    link_pairs: torch.Tensor,
    link_pair_offsets: torch.Tensor,
    num_collision_links: int,
    num_link_pairs: int,
    num_pairs: int,
    nspheres: int,
) -> LinkLayout:
    """从上游的两套 CSR 构建 kernel 用的 link 布局（只在拓扑首次出现时调用，含一次主机同步）。

    分组规则与 torch 路径的 ``searchsorted`` 以及 Metal 版的 :func:`build_link_layout`
    完全相同：``link_sphere_indices`` 的第 ``e`` 项属于 link
    ``searchsorted(offsets[1:], e, right=True)``，``pair_locations`` 的第 ``p`` 对属于
    ``link_pairs[searchsorted(pair_offsets[1:], p, right=True)]``，CSR 没覆盖到的 pair 为 -1。

    Raises:
        RuntimeError: 球 / link 下标越界。
    """
    device = link_sphere_indices.device
    entry_sphere = link_sphere_indices.detach().to("cpu", torch.int64).reshape(-1)
    sphere_offsets = link_sphere_offsets.detach().to("cpu", torch.int64).reshape(-1)
    if entry_sphere.numel() and (
        int(entry_sphere.min()) < 0 or int(entry_sphere.max()) >= nspheres
    ):
        raise RuntimeError("cannrobo.pypto.geometry_aabb: link_sphere_indices 里的球下标越界")
    if sphere_offsets.numel() < num_collision_links + 1:
        raise RuntimeError(
            f"cannrobo.pypto.geometry_aabb: link_sphere_offsets 长 {sphere_offsets.numel()}，"
            f"需要至少 {num_collision_links + 1}"
        )
    link_of_entry = torch.searchsorted(
        sphere_offsets[1 : num_collision_links + 1].contiguous(),
        torch.arange(entry_sphere.shape[0]),
        right=True,
    ).clamp_(max=num_collision_links - 1)
    order = torch.argsort(link_of_entry, stable=True)
    # 多一项（与前一项相等）给哨兵 link：它的 CSR 段为空，包围盒自然被标成无效。
    offsets = torch.zeros(num_collision_links + 2, dtype=torch.int64)
    counts = torch.cumsum(torch.bincount(link_of_entry, minlength=num_collision_links), dim=0)
    offsets[1 : num_collision_links + 1] = counts
    offsets[num_collision_links + 1] = counts[-1] if counts.numel() else 0
    spheres_sorted = entry_sphere[order]
    if spheres_sorted.numel() == 0:
        # SIMT 形参的 shape 是编译期常量，不能为 0；补一项哑数据，CSR 偏移全 0 自然读不到。
        spheres_sorted = torch.zeros(1, dtype=torch.int64)

    lp = link_pairs.detach().to("cpu", torch.int64).reshape(-1, 2)[:num_link_pairs]
    if lp.numel() and (int(lp.min()) < 0 or int(lp.max()) >= num_collision_links):
        raise RuntimeError("cannrobo.pypto.geometry_aabb: link_pairs 里的 link 下标越界")
    pair_offsets = link_pair_offsets.detach().to("cpu", torch.int64).reshape(-1)
    pair_ids = torch.arange(max(num_pairs, 1))
    pair_links = torch.full((max(num_pairs, 1), 2), num_collision_links, dtype=torch.int64)
    if num_link_pairs > 0 and num_pairs > 0:
        link_pair_of_pair = torch.searchsorted(
            pair_offsets[1 : num_link_pairs + 1].contiguous(), pair_ids, right=True
        ).clamp_(max=num_link_pairs - 1)
        covered = pair_ids < int(pair_offsets[num_link_pairs])
        pair_links = torch.where(covered.unsqueeze(-1), lp[link_pair_of_pair], pair_links)

    def to_dev(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(torch.int32).contiguous().to(device)

    return LinkLayout(
        num_collision_links,
        int(spheres_sorted.numel()),
        to_dev(offsets),
        to_dev(spheres_sorted),
        to_dev(pair_links),
    )


def _workers(work_items: int) -> int:
    """Host 侧 worker 数，规则与 :func:`cannrobo.pypto.geometry._workers` 相同。"""
    return max(1, min(block_budget(), -(-work_items // THREADS)))


def self_collision_distance_link_aabb_pypto(
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    robot_spheres: torch.Tensor,
    sphere_padding: torch.Tensor,
    weight: torch.Tensor,
    layout,
    link_layout: LinkLayout,
    batch_size: int,
    horizon: int,
    compute_grad: bool,
    sum_collisions: bool,
    per_sphere_max_collisions: bool,
) -> None:
    """link-AABB 粗筛版自碰撞，原地写 ``out_distance`` / ``out_vec`` / ``sparse_index``。

    语义与 :func:`cannrobo.backends.torch_ref.geometry.self_collision_distance_link_aabb`
    相同（没有 ``store_pair_distance``）。每次调用 3 次（per-sphere-max + 梯度时 4 次）
    kernel 启动，顺序排在同一个 Stream 上。

    Args:
        layout: :func:`cannrobo.pypto.geometry.build_pair_layout` 的结果（调用方缓存）。
        link_layout: :func:`build_link_layout` 的结果（调用方缓存）。

    Raises:
        ValueError: reduction 模式组合非法。
        RuntimeError: PyPTO 不可用，或张量不在 npu 上 / dtype 不对 / 不连续 / 太小。
    """
    if sum_collisions and per_sphere_max_collisions:
        raise ValueError("Select only one self-collision reduction mode")
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.geometry_aabb: PyPTO-Pro 不可用")

    from cannrobo.pypto import (
        geometry,
        geometry_aabb_sphere,
        geometry_psm_grad,
        geometry_reduce,
    )

    nspheres = layout.num_spheres
    num_bh = batch_size * horizon
    num_rows = num_bh * nspheres
    if num_rows == 0:
        return

    mode = (
        MODE_PER_SPHERE_MAX
        if per_sphere_max_collisions
        else (MODE_SUM if sum_collisions else MODE_GLOBAL_MAX)
    )
    spheres = geometry._flat(
        geometry._input(robot_spheres, "robot_spheres", num_rows * 4), (num_bh, nspheres, 4)
    )
    padding = geometry._input(sphere_padding, "sphere_padding", nspheres)
    wgt = geometry._flat(geometry._input(weight, "weight", 1).reshape(-1)[:1], (1,))
    out_d = geometry._flat(
        geometry._check(out_distance, "out_distance", torch.float32, num_bh), (num_bh,)
    )
    vec = geometry._flat(
        geometry._check(out_vec, "out_vec", torch.float32, num_rows * 4), (num_rows, 4)
    )
    sparse = geometry._flat(
        geometry._check(sparse_index, "sparse_index", torch.uint8, num_rows), (num_rows,)
    )
    nl = link_layout.num_links
    best_value = _scratch("aabb_best_value", (num_rows,), torch.float32, spheres.device)
    best_index = _scratch("aabb_best_index", (num_rows,), torch.int32, spheres.device)
    aabb = _scratch("aabb", (num_bh, nl + 1, 8), torch.float32, spheres.device)

    aabb_kernel = _make_kernel(num_bh, nspheres, nl + 1, link_layout.num_entries)
    aabb_kernel[None, _workers(num_bh * (nl + 1))](
        spheres, padding, link_layout.link_offsets, link_layout.link_spheres, aabb
    )
    STATS["sc_aabb"] += 1

    geometry_aabb_sphere.launch(
        spheres,
        padding,
        wgt,
        layout,
        link_layout,
        aabb,
        vec,
        sparse,
        best_value,
        best_index,
        num_bh,
        mode,
        bool(compute_grad),
    )
    STATS["sc_aabb_sphere"] += 1

    if mode == MODE_PER_SPHERE_MAX and compute_grad:
        geometry_psm_grad.launch(
            spheres, padding, wgt, layout, vec, sparse, best_value, best_index, num_bh
        )
        STATS["sc_psm_grad"] += 1

    geometry_reduce.launch(
        spheres,
        padding,
        wgt,
        layout,
        out_d,
        vec,
        sparse,
        best_value,
        best_index,
        num_bh,
        mode,
        bool(compute_grad),
    )
    STATS["sc_finalize"] += 1
    CALLS["self_collision_distance_link_aabb"] += 1


#: 暂存 buffer（只增不减）。SIMT 的形参 shape 是编译期常量，元素数必须**精确**匹配，
#: 所以按 (名字, 形状, dtype, 设备) 做 key，**缓存的是已经 reshape 好的张量**。
_SCRATCH = {}


def _scratch(name, shape, dtype, device):
    """取一块形状正好是 ``shape`` 的暂存 buffer（kernel 每次先写后读，不需要清零）。"""
    key = (name, shape, dtype, str(device))
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = torch.empty(*shape, dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


__all__ = [
    "AABB_SOURCE_SHA",
    "CALLS",
    "STATS",
    "THREADS",
    "LinkLayout",
    "build_link_layout",
    "self_collision_distance_link_aabb_pypto",
]
