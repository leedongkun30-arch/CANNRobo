# SPDX-License-Identifier: Apache-2.0
"""自碰撞距离的 PyPTO-Pro kernel（仅 npu 设备）——逐球 kernel 与 Python 分派层。

复刻上游 ``self_collision_exact_distance_kernel``（``kernels/geometry/self_collision/``）。
语义、数据编码与三种 reduction 的定义见
:mod:`cannrobo.backends.torch_ref.geometry` 的模块 docstring，这里只记实现。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：每个 SIMT 线程负责一个 ``(batch·horizon, s)``，以 grid-stride 覆盖
``num_bh * nspheres`` 行。三种模式都会先按球号 ``s`` 清理旧梯度和稀疏标记。

- global-max 直接遍历原始 pair 表，每行处理 ``s, s + nspheres, ...``。每对恰好有一个
  写者，各行工作量最多差一对。每行保留第一个最大值及其原始 pair 下标，跨行归约再按
  原始下标打破平局。行号只用作分组，最终梯度由归约 kernel 按获胜 pair 的两端写回。
- sum 和 per-sphere-max 需要球的全部邻居，仍按球遍历 CSR，保留原有累加顺序。
  没有原子操作，结果与 worker 数无关。

**为什么用 SIMT**：球心依赖 pair 下标，需要不连续的 gather，且各球的邻居数不同。
SIMT 可以直接从 GM 按运行时下标取数。

**内存**：零 UB 占用（SIMT 直通 GM，不 ``make_tile``、不 ``pl.load``）。两块 GM 暂存
``best_d``（fp32，每行一个）、``best_idx``（int32，每行一个），由
:func:`cannrobo.pypto.geometry._scratch` 持有、只增不减。

**跨球归约**：需要一次全局屏障（球 → ``(batch,horizon)``），SIMT 只有 block 内
``syncthreads``，所以拆成同一 Stream 上顺序的多个 kernel，见
:mod:`cannrobo.pypto.geometry_reduce` 与 :mod:`cannrobo.pypto.geometry_psm_grad`。
框架约定"一个入口文件一个 ``@pl.jit``"，所以它们是独立模块。

**特化**：SIMT 的 Tensor 形参必须是静态 shape（``pl.DYNAMIC`` 会被 launch 拒），
所以 ``(num_bh, nspheres, num_pairs)`` 和三个模式开关都是 Python 闭包常量，按
:func:`functools.lru_cache` 缓存编译产物。cuRobo 一次求解内这些量不变，首调编译、
之后复用。

**数值**：fp32。``d = (r_i+r_j)^2 - |p_i-p_j|^2`` 按字面式逐项写、**不用**
``pl.simt.fma``：和 Metal 版同一结论（写成 fma 反而与 CUDA golden 差 1 ulp 量级）。

**本文件两条不能动的写法**（踩过，完整清单见 ``docs/pypto-notes.md``）：

1. **不能写 ``from __future__ import annotations``。** PEP 563 把形参注解变成字符串，
   ``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数——
   症状是启动时 ``TypeError: 'function' object is not subscriptable``，看起来像启动语法
   写错了。本包所有带 ``@pl.jit`` 的模块都不许加这一行。
2. **``assert_fresh`` 只在导入期调用，不能进调用路径。** 它要 ``inspect.getsource`` +
   sha256，在本文件这个尺寸上实测 1.6 ms/次，三个 kernel 一起 2.7 ms——比 kernel 本身
   （~0.3 ms）贵一个数量级。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR
（``get_soc_version() == 260``，原平台报 56 个 Vector 核，本轮 950PR_9589 报 64 个）、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。别的工具链上必须重新验证。
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from cannrobo import pypto

#: 一个 block 的线程数。旧版按球分配时扫过 32→2048（batch=2000、65 球、818 对，56 worker）：
#: 32→1062 µs、64→537、128→280、256→164、512→118、1024→113、2048→254。耗时几乎与
#: ``threads × workers`` 成反比，说明这个 kernel 受标量 GM 访存**延迟**支配而不是带宽，
#: 多开并发线程直接换吞吐；2048 处回退（``max_threads`` 会被当成 ``__launch_bounds__``，
#: 寄存器压力上来了）。512 与 1024 基本并列，取 512——它在 worker 少的时候更好。
THREADS = 512

#: reduction 模式的内部编码（编译期常量，不是运行时标量）。
MODE_GLOBAL_MAX = 0
MODE_SUM = 1
MODE_PER_SPHERE_MAX = 2

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 PyPTO。
STATS: dict[str, int] = {"sc_sphere": 0, "sc_finalize": 0, "sc_psm_grad": 0}

#: 入口调用次数（每次 ``self_collision_distance`` 走 PyPTO 记一次）。
CALLS: dict[str, int] = {"self_collision_distance": 0}


def _build(num_bh, nspheres, num_pairs, mode, compute_grad, store_pair):
    """造一个逐球 kernel。所有参数都是编译期常量（Python int / bool）。

    ``mode`` / ``compute_grad`` / ``store_pair`` 做成闭包常量而不是运行时标量：
    SIMT 里它们会变成每次迭代都测一遍的分支，而特化掉之后 codegen 干净得多，
    代价只是多几份二进制（shape 已经在编译签名里了，模式不额外增加维度）。

    Args:
        num_bh: ``batch * horizon``。
        nspheres: 球数。
        num_pairs: 球体对数。
        mode: :data:`MODE_GLOBAL_MAX` / :data:`MODE_SUM` / :data:`MODE_PER_SPHERE_MAX`。
        compute_grad: 是否写梯度（只影响 sum 模式的本 kernel 行为）。
        store_pair: 是否把每对的原始 ``d`` 写进 ``pair_dist``（只允许 global-max）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    num_rows = num_bh * nspheres
    # global-max 直接读 (P, 2) 的原始 pair，其余模式读 (2P, 3) 的双端 CSR。
    num_entries = max(num_pairs if mode == MODE_GLOBAL_MAX else 2 * num_pairs, 1)
    entry_width = 2 if mode == MODE_GLOBAL_MAX else 3
    pair_dist_len = num_bh * num_pairs if store_pair else 1

    @pl.simt.function(max_threads=THREADS)
    def body_max(
        spheres,
        padding,
        weight,
        csr_offsets,
        pairs,
        out_vec,
        sparse,
        pair_dist,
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
            best = 0.0
            best_slot = -1
            # 每行处理等间隔的一组 pair。严格大于保留本组最小的获胜下标。
            for e in pl.range(s, num_pairs, nspheres):
                i = pairs[e, 0]
                j = pairs[e, 1]
                ar = spheres[bh, i, 3] + padding[i]
                br = spheres[bh, j, 3] + padding[j]
                dist = 0.0
                if ar >= 0.0 and br >= 0.0:
                    dx = spheres[bh, i, 0] - spheres[bh, j, 0]
                    dy = spheres[bh, i, 1] - spheres[bh, j, 1]
                    dz = spheres[bh, i, 2] - spheres[bh, j, 2]
                    rsum = ar + br
                    sq = dx * dx + dy * dy + dz * dz
                    dist = rsum * rsum - sq
                if store_pair:
                    pair_dist[bh * num_pairs + e] = dist
                if dist > best:
                    best = dist
                    best_slot = e
            best_value[row] = best
            best_index[row] = best_slot

    @pl.simt.function(max_threads=THREADS)
    def body_sum(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        out_vec,
        sparse,
        pair_dist,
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
        out_vec,
        sparse,
        pair_dist,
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
                        total = total + dist
            best_value[row] = total

    @pl.simt.function(max_threads=THREADS)
    def body_psm(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        out_vec,
        sparse,
        pair_dist,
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

    @pl.jit(name=f"curobo_sc_sphere_{_SHA}_t{THREADS}_m{mode}g{int(compute_grad)}p{int(store_pair)}")
    def kernel(
        spheres: pl.Tensor[[num_bh, nspheres, 4], fp32],
        padding: pl.Tensor[[nspheres], fp32],
        weight: pl.Tensor[[1], fp32],
        csr_offsets: pl.Tensor[[nspheres + 1], int32],
        entries: pl.Tensor[[num_entries, entry_width], int32],
        out_vec: pl.Tensor[[num_rows, 4], fp32],
        sparse: pl.Tensor[[num_rows], uint8],
        pair_dist: pl.Tensor[[pair_dist_len], fp32],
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
                    entries,
                    out_vec,
                    sparse,
                    pair_dist,
                    best_value,
                    best_index,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里。PyPTO 的构建缓存按 kernel 名做 key
#: （DSL 限制 II-12），改了函数体而不改名会**静默**复用上一次编译的二进制；把哈希
#: 放进名字里就让"改了函数体"自动等于"换了 kernel"。
#:
#: ⚠️ 这个哈希**只覆盖 :func:`_build` 的源码**。``_build`` 引用的模块级全局（这里是
#: :data:`THREADS`）改了，生成的 kernel 会变而哈希不会变——改 128→512 的时候真的撞上了。
#: 所以凡是影响 codegen 的常量都必须**同时出现在 kernel 名里**（下面的 ``t{THREADS}``），
#: 不能只靠这个哈希。新算子照这个规矩办。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行，否则 :func:`assert_fresh` 报错。
#: 这是一道"你知道自己改了什么"的闸门，和上面的自动改名是两件事。
SPHERE_SOURCE_SHA = "dff47f4603cf2471"

pypto.register("sc_sphere", _build, SPHERE_SOURCE_SHA)
# 在**导入期**校验一次，不是每次调用：``assert_fresh`` 要 ``inspect.getsource`` + sha256，
# 在本文件这个尺寸上实测 1.6 ms/次，放进调用路径会把 300 µs 的 kernel 变成 3 ms 的调用
# （踩过，见 docs/pypto-notes.md）。放在模块级还有个好处：没有 npu 的机器上跑普通测试
# 也会因为哈希对不上而失败，陈旧登记不会漏到板上才发现。
pypto.assert_fresh("sc_sphere")

_make_kernel = lru_cache(maxsize=64)(_build)


@dataclass(frozen=True)
class PairLayout:
    """球体对列表的静态布局（npu 上的 int32 张量）。

    Attributes:
        num_spheres: 球数。
        num_pairs: pair 数。
        pairs: ``(P, 2)``，pair 列表的 int32 副本（跨球归约时按 pair 下标取两端）。
        csr_offsets: ``(nspheres + 1,)``，球 s 的条目是
            ``csr_entries[csr_offsets[s]:csr_offsets[s+1]]``。
        csr_entries: ``(2P, 3)``，每条 ``(partner, pair, side)``；``side == 0`` 表示该球是
            pair 的 i 端。同一个球的条目按 pair 下标升序（决定累加顺序与平局）。
    """

    num_spheres: int
    num_pairs: int
    pairs: torch.Tensor
    csr_offsets: torch.Tensor
    csr_entries: torch.Tensor


def build_pair_layout(pair_locations: torch.Tensor, nspheres: int) -> PairLayout:
    """从 ``pair_locations`` 构建 pair→球的 CSR。只在拓扑首次出现时调用（含一次主机同步）。

    Args:
        pair_locations: ``(P, 2)``（或可 reshape 成它）的球体对下标。
        nspheres: 球数。

    Raises:
        RuntimeError: pair 里的球下标越界。
    """
    device = pair_locations.device
    pairs = pair_locations.detach().to("cpu", torch.int64).reshape(-1, 2)
    num_pairs = pairs.shape[0]
    if num_pairs and (int(pairs.min()) < 0 or int(pairs.max()) >= nspheres):
        raise RuntimeError("cannrobo.pypto.geometry: pair_locations 里的球下标越界")
    endpoint = pairs.reshape(-1)  # 第 2k 项是 pair k 的 i 端，2k+1 是 j 端
    partner = pairs.flip(1).reshape(-1)
    order = torch.argsort(endpoint, stable=True)
    entries = torch.stack(
        [partner[order], torch.div(order, 2, rounding_mode="floor"), order % 2], dim=1
    )
    if num_pairs == 0:
        # SIMT 形参的 shape 是编译期常量，不能为 0；补一行哑数据，CSR 偏移全 0 自然不会读到。
        entries = torch.zeros(1, 3, dtype=torch.int64)
        pairs = torch.zeros(1, 2, dtype=torch.int64)
    offsets = torch.zeros(nspheres + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(torch.bincount(endpoint, minlength=nspheres), dim=0)

    def to_dev(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(torch.int32).contiguous().to(device)

    return PairLayout(nspheres, num_pairs, to_dev(pairs), to_dev(offsets), to_dev(entries))


#: 暂存 buffer（只增不减）：每 (bh, 球) 一个 fp32 最大值/和与一个 int32 下标。
_SCRATCH: dict[str, torch.Tensor] = {}


def _scratch(name: str, numel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """取一块**正好** ``numel`` 个元素的暂存 buffer。

    SIMT 的 Tensor 形参 shape 是编译期常量，所以这里不能像 Metal 版那样复用一块更大的
    buffer——shape 必须精确匹配，否则会多编一份二进制。按 (名字, 元素数) 做 key。
    """
    key = f"{name}:{numel}:{device}"
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = torch.empty(max(numel, 1), dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


def _check(tensor: torch.Tensor, name: str, dtype: torch.dtype, numel: int) -> torch.Tensor:
    """输出 / 静态参数必须是 npu 上该 dtype 的连续张量且元素数正好够，否则直接报错。"""
    if tensor.device.type != "npu":
        raise RuntimeError(f"cannrobo.pypto.geometry: {name} 必须在 npu 上，现在是 {tensor.device}")
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"cannrobo.pypto.geometry: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.pypto.geometry: {name} 必须是连续张量")
    if tensor.numel() < numel:
        raise RuntimeError(
            f"cannrobo.pypto.geometry: {name} 只有 {tensor.numel()} 个元素，至少需要 {numel}"
        )
    return tensor


def _flat(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """按 kernel 声明的 shape 取视图；已经连续，所以是零拷贝。"""
    return tensor.view(*shape)


def _input(tensor: torch.Tensor, name: str, numel: int) -> torch.Tensor:
    """只读的 fp32 输入：必要时 ``detach`` / 转 fp32 / ``contiguous``（稳态下零拷贝）。"""
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return _check(tensor, name, torch.float32, numel)


@lru_cache(maxsize=1)
def block_budget() -> int:
    """当前 Stream 能用的 Vector block 数。

    **不硬编码** 28 / 56：950PR 有 28/56 和 32/64 两个只差核数的硅版，从平台描述符读。
    结果缓存——这是每次调用都要的值，而 ``get_platform_info()`` 不是零成本。
    """
    from pypto_pro.runtime.platform import get_platform_info

    return int(get_platform_info().vector_core_num)


def _workers(work_items: int, threads: int = THREADS) -> int:
    """Host 侧 worker 数：不超过 block 预算，也不超过数据块数。

    grid-stride 循环保证 worker 少于数据块时也覆盖全部工作；超预算的请求会在设备
    执行前被拒，所以这里必须夹住。
    """
    return max(1, min(block_budget(), math.ceil(work_items / threads)))


def self_collision_distance_pypto(
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    pair_distance: torch.Tensor | None,
    sparse_index: torch.Tensor,
    robot_spheres: torch.Tensor,
    sphere_padding: torch.Tensor,
    weight: torch.Tensor,
    layout: PairLayout,
    batch_size: int,
    horizon: int,
    store_pair_distance: bool,
    compute_grad: bool,
    sum_collisions: bool,
    per_sphere_max_collisions: bool,
) -> None:
    """自碰撞距离，原地写 ``out_distance`` / ``out_vec`` / ``sparse_index`` / ``pair_distance``。

    语义与 :func:`cannrobo.backends.torch_ref.geometry.self_collision_distance` 相同。
    每次调用 2 次（per-sphere-max + 梯度时 3 次）kernel 启动，顺序排在同一个 Stream 上。

    Args:
        layout: :func:`build_pair_layout` 的结果（调用方缓存）。
        pair_distance: 只在 ``store_pair_distance`` 时读取与检查。

    Raises:
        ValueError: reduction 模式组合非法。
        RuntimeError: PyPTO 不可用，或张量不在 npu 上 / dtype 不对 / 不连续 / 太小。
    """
    if sum_collisions and per_sphere_max_collisions:
        raise ValueError("Select only one self-collision reduction mode")
    if store_pair_distance and (sum_collisions or per_sphere_max_collisions):
        raise ValueError("Pair-distance storage is supported only for global-max self collision")
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.geometry: PyPTO-Pro 不可用")

    from cannrobo.pypto import geometry_psm_grad, geometry_reduce

    nspheres = layout.num_spheres
    num_pairs = layout.num_pairs
    num_bh = batch_size * horizon
    num_rows = num_bh * nspheres
    if num_rows == 0:
        return

    mode = (
        MODE_PER_SPHERE_MAX
        if per_sphere_max_collisions
        else (MODE_SUM if sum_collisions else MODE_GLOBAL_MAX)
    )
    spheres = _flat(
        _input(robot_spheres, "robot_spheres", num_rows * 4), (num_bh, nspheres, 4)
    )
    padding = _input(sphere_padding, "sphere_padding", nspheres)
    wgt = _flat(_input(weight, "weight", 1).reshape(-1)[:1], (1,))
    out_d = _flat(_check(out_distance, "out_distance", torch.float32, num_bh), (num_bh,))
    vec = _flat(_check(out_vec, "out_vec", torch.float32, num_rows * 4), (num_rows, 4))
    sparse = _flat(_check(sparse_index, "sparse_index", torch.uint8, num_rows), (num_rows,))
    best_value = _scratch("best_value", num_rows, torch.float32, spheres.device)
    best_index = _scratch("best_index", num_rows, torch.int32, spheres.device)

    if store_pair_distance:
        pair_dist = _flat(
            _check(pair_distance, "pair_distance", torch.float32, num_bh * num_pairs),
            (num_bh * num_pairs,),
        )
    else:
        pair_dist = _scratch("pair_dist_unused", 1, torch.float32, spheres.device)

    sphere_kernel = _make_kernel(
        num_bh, nspheres, num_pairs, mode, bool(compute_grad), bool(store_pair_distance)
    )
    sphere_kernel[None, _workers(num_rows)](
        spheres,
        padding,
        wgt,
        layout.csr_offsets,
        layout.pairs if mode == MODE_GLOBAL_MAX else layout.csr_entries,
        vec,
        sparse,
        pair_dist,
        best_value,
        best_index,
    )
    STATS["sc_sphere"] += 1

    if mode == MODE_PER_SPHERE_MAX and compute_grad:
        geometry_psm_grad.launch(
            spheres,
            padding,
            wgt,
            layout,
            vec,
            sparse,
            best_value,
            best_index,
            num_bh,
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
    CALLS["self_collision_distance"] += 1


__all__ = [
    "CALLS",
    "MODE_GLOBAL_MAX",
    "MODE_PER_SPHERE_MAX",
    "MODE_SUM",
    "SPHERE_SOURCE_SHA",
    "STATS",
    "THREADS",
    "PairLayout",
    "block_budget",
    "build_pair_layout",
    "self_collision_distance_pypto",
]
