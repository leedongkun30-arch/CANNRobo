# SPDX-License-Identifier: Apache-2.0
"""自碰撞距离。Phase 1。

纯 PyTorch 复刻上游 ``self_collision_exact_distance_kernel`` 与
``self_collision_link_aabb_distance_kernel``（``kernels/geometry/self_collision/``）。
所有输出都**原地写入**传入的 buffer，设备跟随输入张量，fp32。

数据编码（均来自上游 kernel 源码）：

- ``robot_spheres``：``(batch, horizon, nspheres, 4)``，每行 ``(x, y, z, r)``。
  kernel 先把 ``sphere_padding[s]`` 加到半径上；加完后半径 ``< 0`` 的球体视为
  "无效"，含无效球体的 pair 距离按 0 计。
- ``pair_locations``：``(num_pairs, 2)`` int16，每行 ``(i, j)`` 是一对球体下标，
  由 :class:`SelfCollisionKinematicsCfg` 从上三角扫描得到（``i < j``，已排除
  同 link 与忽略的 link 对）。
- 距离量：``d = (r_i + r_j)^2 - |p_i - p_j|^2``，正值表示穿透（注意不是真实
  距离，是半径和平方减中心距平方）。
- ``out_distance``：``(batch, horizon, 1)``，写入 ``0.5 * weight * reduce(d)``。
- ``out_vec``：``(batch, horizon, nspheres, 4)``，xyz 是 ``out_distance`` 对球心
  的梯度 ``weight * (p_other - p_self)``（sum / per-sphere 模式是各 pair 的累加），
  第 4 分量固定写 ``-weight``，上游只把它当作"该球有梯度"的标记。
- ``sparse_index``：``(batch, horizon, nspheres)`` uint8，1 表示 ``out_vec`` 对应行
  本次被写入。kernel 开头会把上一次标记为 1 的行清零并复位标记，**没有标记的行
  不会碰**，所以 ``out_vec`` 里可能留有陈旧数据，这是上游行为。

三种 reduction 模式：

- 默认 global-max：每个 (batch, horizon) 只保留 ``d`` 最大的那一对；
  ``d <= 0`` 时写 0 且不写梯度。``store_pair_distance`` 时额外把每对的原始
  ``d``（含负值）写进 ``pair_distance``。
- ``sum_collisions``：对所有 ``d > 0`` 的 pair 求和并累加梯度。
- ``per_sphere_max_collisions``：每个球体各自保留 ``d`` 最大的 partner，
  再把这些 (球体, partner) 的 ``d`` 求和、梯度累加。

``store_pair_distance`` 只在 global-max 下有效，另两种模式下同时置位与上游一样报错。

分派：输入在 mps 且 Metal 可用时，两个入口都走 :mod:`cannrobo.metal.geometry` 的自定义
kernel（每次调用 2–4 次 kernel 启动、稳态零 aten 派发），失败直接抛错、不回退到 torch；
cpu / cuda 输入走本文件的 torch 实现。最近一次走的路径记在 :data:`LAST_PATH`，
``USE_METAL = False`` 或环境变量 ``CANNROBO_METAL_GEOMETRY=0`` 可强制 torch 路径（A/B 对照用）。
kernel 需要的静态拓扑（pair→球的 CSR、link 布局）按源张量身份经 ``static_cache`` 缓存。

输入在 npu（昇腾）上时，:func:`self_collision_distance` 走
:mod:`cannrobo.pypto.geometry` 的 PyPTO-Pro kernel，同样失败直接抛错、不静默回退；
:data:`LAST_PATH` 记 ``"pypto"``，启动计数在 ``cannrobo.pypto.geometry.STATS`` /
``CALLS``。``CANNROBO_PYPTO=0`` 可强制回 torch 路径。
:func:`self_collision_distance_link_aabb` 在 npu 上走 :mod:`cannrobo.pypto.geometry_aabb`
（link 包围盒 kernel + 带粗筛的逐球 kernel，归约与 per-sphere-max 梯度复用精确版的两个
kernel），计数在 ``cannrobo.pypto.geometry_aabb.STATS`` / ``CALLS``。
cpu / mps 两条路径的行为完全没有改变。
"""

from __future__ import annotations

import os

import torch

from cannrobo import metal
from cannrobo.backends.torch_ref._math import static_cache

#: 上游 ``LINK_AABB_EPSILON``：link 包围盒向外扩一点，避免相切漏判。
_LINK_AABB_EPSILON = 1.0e-5

#: 是否允许分派到 Metal kernel（A/B 对照时置 False）。
USE_METAL = True
#: 是否允许分派到 PyPTO-Pro kernel（A/B 对照时置 False）。
USE_PYPTO = True
#: 最近一次调用走的路径：``"metal"`` / ``"pypto"`` / ``"torch"``。
LAST_PATH = "torch"


def _use_metal(tensor: torch.Tensor) -> bool:
    """输入在 mps、Metal 可用且未被关闭时走 Metal kernel；顺带记录 :data:`LAST_PATH`。"""
    global LAST_PATH
    use = (
        USE_METAL
        and tensor.device.type == "mps"
        and os.getenv("CANNROBO_METAL_GEOMETRY", "1") != "0"
        and metal.is_available()
    )
    LAST_PATH = "metal" if use else "torch"
    return use


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且未被关闭时走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。

    判定委托给 :func:`cannrobo.pypto.should_dispatch`（它负责设备、框架可用性和
    ``CANNROBO_PYPTO`` 开关）；这里只多一个本模块级的 A/B 开关。
    """
    global LAST_PATH
    from cannrobo import pypto

    use = USE_PYPTO and pypto.should_dispatch(tensor)
    LAST_PATH = "pypto" if use else "torch"
    return use


def _pypto_pair_layout(pair_locations: torch.Tensor, nspheres: int):
    """PyPTO kernel 用的 pair→球 CSR 的缓存版（键与 Metal 版同构）。"""
    from cannrobo.pypto.geometry import build_pair_layout

    return static_cache(
        f"pypto_self_collision_pairs:{nspheres}",
        (pair_locations,),
        lambda: build_pair_layout(pair_locations, nspheres),
    )


def _pypto_link_layout(
    pair_locations: torch.Tensor,
    link_sphere_indices: torch.Tensor,
    link_sphere_offsets: torch.Tensor,
    link_pairs: torch.Tensor,
    link_pair_offsets: torch.Tensor,
    num_collision_links: int,
    num_link_pairs: int,
    num_pairs: int,
    nspheres: int,
):
    """PyPTO 的 link-AABB 布局的缓存版（键与 Metal 版同构）。"""
    from cannrobo.pypto.geometry_aabb import build_link_layout

    return static_cache(
        f"pypto_self_collision_links:{nspheres}:{num_collision_links}:{num_link_pairs}",
        (
            pair_locations,
            link_sphere_indices,
            link_sphere_offsets,
            link_pairs,
            link_pair_offsets,
        ),
        lambda: build_link_layout(
            link_sphere_indices,
            link_sphere_offsets,
            link_pairs,
            link_pair_offsets,
            num_collision_links,
            num_link_pairs,
            num_pairs,
            nspheres,
        ),
    )


def _metal_pair_layout(pair_locations: torch.Tensor, nspheres: int):
    """pair→球 CSR 的缓存版（键含球数；``pair_locations`` 换张量或被原地改写即重建）。"""
    from cannrobo.metal.geometry import build_pair_layout

    return static_cache(
        f"metal_self_collision_pairs:{nspheres}",
        (pair_locations,),
        lambda: build_pair_layout(pair_locations, nspheres),
    )


def _prepare(
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    robot_spheres: torch.Tensor,
    sphere_padding: torch.Tensor,
    batch_size: int,
    horizon: int,
    nspheres: int,
) -> torch.Tensor:
    """复刻 ``load_spheres_and_zero_gradients``。

    返回加过 padding 的球体 ``(B, nspheres, 4)``（``B = batch * horizon``），
    并把上一次 ``sparse_index != 0`` 的 ``out_vec`` 行清零、标记复位。

    清零用 ``masked_fill_`` 全量写（没有标记的行乘以掩码后原样保留），标记直接
    ``zero_``（标记只有 0/1，复位等价于整体清零），全程不做数据依赖的主机同步。
    """
    num_bh = batch_size * horizon
    spheres = robot_spheres.reshape(num_bh, nspheres, 4).to(torch.float32).clone()
    spheres[..., 3] += sphere_padding.to(torch.float32).reshape(1, nspheres)

    sparse = sparse_index.view(num_bh, nspheres)
    out_vec.view(num_bh, nspheres, 4).masked_fill_((sparse != 0).unsqueeze(-1), 0.0)
    sparse.zero_()
    return spheres


def _pair_distance(spheres: torch.Tensor, pairs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """复刻 ``sphere_squared_distance_fused`` 加有效性掩码。

    两端球体用一次 ``index_select`` 取出成 ``(B, P, 8)``（前 4 维是 i、后 4 维是 j），
    之后全是末维切片的逐元素算术；不在长度为 2 的轴上做归约（mps 上极慢）。

    Args:
        spheres: ``(B, nspheres, 4)``，半径已加 padding。
        pairs: ``(P, 2)`` int64。

    Returns:
        ``(distance (B, P), diff (B, P, 3))``：``distance = (r_i + r_j)^2 - |p_i - p_j|^2``，
        任一球体半径为负时为 0；``diff = p_i - p_j``，供梯度复用。
    """
    num_bh = spheres.shape[0]
    num_pairs = pairs.shape[0]
    sph = spheres.index_select(1, pairs.reshape(-1)).view(num_bh, num_pairs, 8)
    radius_i = sph[..., 3]
    radius_j = sph[..., 7]
    radius_sum = radius_i + radius_j
    diff = sph[..., :3] - sph[..., 4:7]
    distance = radius_sum * radius_sum - (diff * diff).sum(dim=-1)
    valid = (radius_i >= 0.0) & (radius_j >= 0.0)
    return torch.where(valid, distance, 0.0), diff


def _candidate_gradients(diff: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """每个 pair 两个端点的梯度候选，顺序与 ``pairs.reshape(-1)`` 一致。

    端点 i 的梯度是 ``w * (p_j - p_i) = -w * diff``，端点 j 的是 ``w * diff``。

    Returns:
        ``(B, 2P, 3)``。
    """
    num_bh, num_pairs, _ = diff.shape
    g = weight * diff
    return torch.stack([-g, g], dim=2).reshape(num_bh, 2 * num_pairs, 3)


def _finalize_sum(
    sum_distance: torch.Tensor,
    grad: torch.Tensor | None,
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    weight: torch.Tensor,
) -> None:
    """复刻 ``finalize_sum_collision_results``。

    ``out_distance = 0.5 * w * sum``；``grad`` 为 ``(B, nspheres, 4)``，前三维是累加
    梯度，第 4 维是被触碰次数；只写第 4 分量标记 ``-w != 0`` 的球体（即被触碰且
    ``w != 0``）。写入用 ``torch.where`` 全量回写，未命中的行回填原值。
    ``grad is None`` 表示不算梯度。
    """
    num_bh = sum_distance.shape[0]
    out_distance.view(num_bh).copy_(0.5 * weight * sum_distance)
    if grad is None:
        return
    nspheres = grad.shape[1]
    write = (grad[..., 3] > 0.0) & (weight != 0.0)
    grad[..., 3].fill_(-weight)
    out_vec_flat = out_vec.view(num_bh, nspheres, 4)
    out_vec_flat.copy_(torch.where(write.unsqueeze(-1), grad, out_vec_flat))
    sparse_index.view(num_bh, nspheres).copy_(write)


def _reduce_global_max(
    distance: torch.Tensor,
    diff: torch.Tensor,
    pairs: torch.Tensor,
    spheres: torch.Tensor,
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    weight: torch.Tensor,
    compute_grad: bool,
) -> None:
    """复刻 ``compute_max_collision_distance`` + ``finalize_collision_results``。

    kernel 的平局处理依赖线程布局（同线程内后者胜、跨线程低线程号胜），
    这里取 pair 列表里第一个最大值；只有 ``d`` 精确相等时才有差别。

    梯度写回对每个 (batch, horizon) 固定写两行（最大 pair 的 i、j），未命中
    （``d <= 0``）的行用先读出的原值回填，等价于"不碰"；没有布尔掩码索引。
    """
    num_bh, nspheres, _ = spheres.shape
    max_d, max_idx = distance.max(dim=1)
    hit = max_d > 0.0
    out_distance.view(num_bh).copy_(torch.where(hit, 0.5 * weight * max_d, 0.0))
    if not compute_grad:
        return
    pair_ij = pairs[max_idx]  # (B, 2)
    g = weight * diff.gather(1, max_idx.view(num_bh, 1, 1).expand(num_bh, 1, 3))  # (B, 1, 3)
    g = torch.cat([-g, g], dim=1)  # 端点 i 得 w*(p_j-p_i)，端点 j 相反
    vec = torch.cat([g, (-weight).expand(num_bh, 2, 1)], dim=-1).reshape(num_bh * 2, 4)

    lin = (torch.arange(num_bh, device=spheres.device).unsqueeze(1) * nspheres + pair_ij).reshape(
        -1
    )
    hit2 = hit.unsqueeze(1).expand(num_bh, 2).reshape(-1)
    out_lin = out_vec.view(num_bh * nspheres, 4)
    out_lin.index_put_((lin,), torch.where(hit2.unsqueeze(-1), vec, out_lin[lin]))
    # 标记已在 _prepare 里整体清零，未命中位置写 0 与不碰等价。
    sparse_index.view(num_bh * nspheres).index_put_((lin,), hit2.to(sparse_index.dtype))


def _reduce_sum(
    distance: torch.Tensor,
    diff: torch.Tensor,
    pairs: torch.Tensor,
    spheres: torch.Tensor,
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    weight: torch.Tensor,
    compute_grad: bool,
) -> None:
    """复刻 ``compute_sum_collision_distance``：所有 ``d > 0`` 的 pair 求和。

    梯度与触碰计数合成 ``(B, 2P, 4)`` 的候选，按端点下标一次 ``index_add_``
    累加（复刻 ``atomic_add_collision_gradient``）。
    """
    num_bh, nspheres, _ = spheres.shape
    active = distance > 0.0
    sum_distance = distance.clamp(min=0.0).sum(dim=1)
    grad = None
    if compute_grad:
        active2 = active.unsqueeze(-1).expand(-1, -1, 2).reshape(num_bh, -1, 1).to(diff.dtype)
        cand = torch.cat([_candidate_gradients(diff, weight), active2], dim=-1) * active2
        grad = torch.zeros(num_bh, nspheres, 4, dtype=diff.dtype, device=diff.device)
        grad.index_add_(1, pairs.reshape(-1), cand)
    _finalize_sum(sum_distance, grad, out_distance, out_vec, sparse_index, weight)


def _reduce_per_sphere_max(
    distance: torch.Tensor,
    diff: torch.Tensor,
    pairs: torch.Tensor,
    spheres: torch.Tensor,
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    weight: torch.Tensor,
    compute_grad: bool,
) -> None:
    """复刻 ``compute_per_sphere_max_collision_distance`` + ``finalize_per_sphere_max_...``。

    与 kernel 一样把 ``(float_bits(d) << 32) | partner`` 打包成 int64 做 ``amax``
    scatter：对正数 ``d`` 位序即数值序，``d`` 相等时 partner 下标大者胜；``d <= 0``
    的候选 key 为 0，不参与。随后对每个有记录的球体 s 及其 partner p 累加一次
    pair 梯度（s 加 ``w*(p_p - p_s)``，p 减同量；互为最大的两球会各累加一次），
    全部合成一次 ``index_add_``。
    """
    num_bh, nspheres, _ = spheres.shape
    num_pairs = pairs.shape[0]
    endpoint = pairs.reshape(-1)
    partner = pairs.flip(1).reshape(-1)

    cand_d = distance.unsqueeze(-1).expand(-1, -1, 2).reshape(num_bh, 2 * num_pairs)
    cand_key = (cand_d.view(torch.int32).to(torch.int64) << 32) | partner
    cand_key = torch.where(cand_d > 0.0, cand_key, 0)
    best_key = torch.zeros(num_bh, nspheres, dtype=torch.int64, device=spheres.device)
    best_key.scatter_reduce_(
        1, endpoint.expand(num_bh, -1), cand_key, reduce="amax", include_self=True
    )
    best_d = (best_key >> 32).to(torch.int32).view(torch.float32)  # 无记录处为 0
    sum_distance = best_d.sum(dim=1)

    grad = None
    if compute_grad:
        is_best = (cand_key == best_key[:, endpoint]) & (cand_key > 0)
        g = _candidate_gradients(diff, weight) * is_best.unsqueeze(-1)
        cnt = is_best.unsqueeze(-1).to(diff.dtype)
        cand = torch.cat([torch.cat([g, cnt], dim=-1), torch.cat([-g, cnt], dim=-1)], dim=1)
        grad = torch.zeros(num_bh, nspheres, 4, dtype=diff.dtype, device=diff.device)
        grad.index_add_(1, torch.cat([endpoint, partner]), cand)
    _finalize_sum(sum_distance, grad, out_distance, out_vec, sparse_index, weight)


def _reduce(
    distance: torch.Tensor,
    diff: torch.Tensor,
    pairs: torch.Tensor,
    spheres: torch.Tensor,
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    weight: torch.Tensor,
    compute_grad: bool,
    sum_collisions: bool,
    per_sphere_max_collisions: bool,
) -> None:
    """按模式分发到三种 reduction。"""
    if per_sphere_max_collisions:
        reducer = _reduce_per_sphere_max
    elif sum_collisions:
        reducer = _reduce_sum
    else:
        reducer = _reduce_global_max
    reducer(
        distance, diff, pairs, spheres, out_distance, out_vec, sparse_index, weight, compute_grad
    )


def self_collision_distance(
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    pair_distance: torch.Tensor,
    sparse_index: torch.Tensor,
    robot_spheres: torch.Tensor,
    sphere_padding: torch.Tensor,
    weight: torch.Tensor,
    pair_locations: torch.Tensor,
    max_threads_per_block: int,
    batch_size: int,
    horizon: int,
    nspheres: int,
    num_collision_pairs: int,
    store_pair_distance: bool,
    compute_grad: bool,
    sum_collisions: bool,
    per_sphere_max_collisions: bool,
) -> None:
    """按球体对列表做精确自碰撞检测（复刻 ``self_collision_exact_distance_kernel``）。

    ``pair_locations`` 是预先算好的球体对索引（已排除相邻 link），所以这里不需要
    再做 link 邻接判断。``out_vec`` 在 ``compute_grad`` 时写入梯度；``out_distance``、
    ``out_vec``、``sparse_index``、``pair_distance`` 均原地写入。编码见模块 docstring。

    Args:
        max_threads_per_block: CUDA 线程配置，此处忽略。
        store_pair_distance: 为真时把每对的原始 ``d`` 写入
            ``pair_distance``（视作 ``(batch, horizon, num_pairs)``），只允许 global-max。

    Raises:
        ValueError: 两种 reduction 同时置位，或在非 global-max 模式下要求存 pair 距离。
    """
    if sum_collisions and per_sphere_max_collisions:
        raise ValueError("Select only one self-collision reduction mode")
    if store_pair_distance and (sum_collisions or per_sphere_max_collisions):
        raise ValueError("Pair-distance storage is supported only for global-max self collision")

    if _use_metal(robot_spheres):
        from cannrobo.metal.geometry import self_collision_distance_metal

        self_collision_distance_metal(
            out_distance,
            out_vec,
            pair_distance,
            sparse_index,
            robot_spheres,
            sphere_padding,
            weight,
            _metal_pair_layout(pair_locations, nspheres),
            None,
            batch_size,
            horizon,
            store_pair_distance,
            compute_grad,
            sum_collisions,
            per_sphere_max_collisions,
        )
        return

    if _use_pypto(robot_spheres):
        from cannrobo.pypto.geometry import self_collision_distance_pypto

        self_collision_distance_pypto(
            out_distance,
            out_vec,
            pair_distance,
            sparse_index,
            robot_spheres,
            sphere_padding,
            weight,
            _pypto_pair_layout(pair_locations, nspheres),
            batch_size,
            horizon,
            store_pair_distance,
            compute_grad,
            sum_collisions,
            per_sphere_max_collisions,
        )
        return

    spheres = _prepare(
        out_vec, sparse_index, robot_spheres, sphere_padding, batch_size, horizon, nspheres
    )
    pairs = pair_locations.to(torch.int64).reshape(num_collision_pairs, 2)
    weight_scalar = weight.to(torch.float32).reshape(-1)[0]
    distance, diff = _pair_distance(spheres, pairs)

    if store_pair_distance:
        pair_distance.view(batch_size * horizon, num_collision_pairs).copy_(distance)

    _reduce(
        distance,
        diff,
        pairs,
        spheres,
        out_distance,
        out_vec,
        sparse_index,
        weight_scalar,
        compute_grad,
        sum_collisions,
        per_sphere_max_collisions,
    )


def _link_aabb_overlap_per_pair(
    spheres: torch.Tensor,
    link_sphere_indices: torch.Tensor,
    link_sphere_offsets: torch.Tensor,
    link_pairs: torch.Tensor,
    link_pair_offsets: torch.Tensor,
    num_collision_links: int,
    num_link_pairs: int,
    num_pairs: int,
) -> torch.Tensor:
    """复刻 ``compute_link_aabbs`` + ``link_aabbs_overlap``，展开到每个球体对。

    每个 link 的 AABB 由其半径 ``>= 0`` 的球体（球心 ± 半径）取 min/max 再外扩
    ``_LINK_AABB_EPSILON`` 得到；没有有效球体的 link 的盒子是 ``[+inf, -inf]``，
    与任何 link 都判不重叠（等价于 kernel 的"无有效球体则跳过"）。
    ``link_pairs[k]`` 对应 ``pair_locations[link_pair_offsets[k]:link_pair_offsets[k+1]]``。

    CSR 的"第 e 项属于哪一段"用 ``searchsorted`` 在设备上算，不把 offsets 拉回主机。

    Returns:
        ``(B, num_pairs)`` bool，该球体对所属 link 对的 AABB 是否重叠。
    """
    num_bh = spheres.shape[0]
    device = spheres.device
    entry_sphere = link_sphere_indices.to(torch.int64).reshape(-1)
    offsets = link_sphere_offsets.to(torch.int64)
    link_of_entry = torch.searchsorted(
        offsets[1:], torch.arange(entry_sphere.shape[0], device=device), right=True
    ).clamp_(max=num_collision_links - 1)

    sph = spheres[:, entry_sphere]  # (B, E, 4)
    radius = sph[..., 3:4]
    valid = radius >= 0.0
    lower_cand = torch.where(valid, sph[..., :3] - radius, float("inf"))
    upper_cand = torch.where(valid, sph[..., :3] + radius, float("-inf"))

    index = link_of_entry.view(1, -1, 1).expand(num_bh, -1, 3)
    lower = torch.full(
        (num_bh, num_collision_links, 3), float("inf"), dtype=spheres.dtype, device=device
    )
    upper = torch.full(
        (num_bh, num_collision_links, 3), float("-inf"), dtype=spheres.dtype, device=device
    )
    lower.scatter_reduce_(1, index, lower_cand, reduce="amin", include_self=True)
    upper.scatter_reduce_(1, index, upper_cand, reduce="amax", include_self=True)
    lower = lower - _LINK_AABB_EPSILON
    upper = upper + _LINK_AABB_EPSILON

    lp = link_pairs.to(torch.int64).reshape(num_link_pairs, 2)
    # (B, L, 2, 3)：lower[a] <= upper[b] 且 lower[b] <= upper[a]。
    overlap = (lower[:, lp] <= upper[:, lp.flip(1)]).flatten(2).all(dim=-1)

    pair_offsets = link_pair_offsets.to(torch.int64)
    pair_ids = torch.arange(num_pairs, device=device)
    link_pair_of_pair = torch.searchsorted(pair_offsets[1:], pair_ids, right=True).clamp_(
        max=num_link_pairs - 1
    )
    # CSR 可能只覆盖 pair 列表的前缀；未覆盖的 pair 在 kernel 里不会被访问。
    covered = pair_ids < pair_offsets[-1]
    return overlap[:, link_pair_of_pair] & covered


def self_collision_distance_link_aabb(
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    sparse_index: torch.Tensor,
    robot_spheres: torch.Tensor,
    sphere_padding: torch.Tensor,
    weight: torch.Tensor,
    pair_locations: torch.Tensor,
    link_sphere_indices: torch.Tensor,
    link_sphere_offsets: torch.Tensor,
    link_pairs: torch.Tensor,
    link_pair_offsets: torch.Tensor,
    max_threads_per_block: int,
    batch_size: int,
    horizon: int,
    nspheres: int,
    num_collision_links: int,
    num_link_pairs: int,
    compute_grad: bool,
    sum_collisions: bool,
    per_sphere_max_collisions: bool,
) -> None:
    """先用 link 级 AABB 粗筛，再对通过的 link 对做球体精检。

    复刻 ``self_collision_link_aabb_distance_kernel``。高自由度机器人（人形）用
    这条路径，球体对数量平方增长时比全量检测快。CSR 布局来自
    :meth:`SelfCollisionKinematicsCfg.configure_link_aabb`：

    - ``link_sphere_indices[link_sphere_offsets[l]:link_sphere_offsets[l+1]]`` 是 link l 的球体；
    - ``pair_locations[link_pair_offsets[k]:link_pair_offsets[k+1]]`` 是 ``link_pairs[k]``
      两个 link 之间的球体对（``pair_locations`` 已按 link 对分组重排）。

    被粗筛掉的 link 对里的球体对按 ``d = 0`` 处理，和 kernel 跳过它们等价
    （三种 reduction 都只关心 ``d > 0``）。其余语义与 :func:`self_collision_distance`
    相同，但没有 ``store_pair_distance``。

    Raises:
        ValueError: 两种 reduction 同时置位。
    """
    if sum_collisions and per_sphere_max_collisions:
        raise ValueError("Select only one self-collision reduction mode")

    if _use_metal(robot_spheres):
        from cannrobo.metal.geometry import build_link_layout, self_collision_distance_metal

        num_pairs = pair_locations.numel() // 2
        link_layout = static_cache(
            f"metal_self_collision_links:{nspheres}:{num_collision_links}:{num_link_pairs}",
            (
                pair_locations,
                link_sphere_indices,
                link_sphere_offsets,
                link_pairs,
                link_pair_offsets,
            ),
            lambda: build_link_layout(
                link_sphere_indices,
                link_sphere_offsets,
                link_pairs,
                link_pair_offsets,
                num_collision_links,
                num_link_pairs,
                num_pairs,
                nspheres,
            ),
        )
        self_collision_distance_metal(
            out_distance,
            out_vec,
            None,
            sparse_index,
            robot_spheres,
            sphere_padding,
            weight,
            _metal_pair_layout(pair_locations, nspheres),
            link_layout,
            batch_size,
            horizon,
            False,
            compute_grad,
            sum_collisions,
            per_sphere_max_collisions,
        )
        return

    if _use_pypto(robot_spheres):
        from cannrobo.pypto.geometry_aabb import self_collision_distance_link_aabb_pypto

        num_pairs = pair_locations.numel() // 2
        self_collision_distance_link_aabb_pypto(
            out_distance,
            out_vec,
            sparse_index,
            robot_spheres,
            sphere_padding,
            weight,
            _pypto_pair_layout(pair_locations, nspheres),
            _pypto_link_layout(
                pair_locations,
                link_sphere_indices,
                link_sphere_offsets,
                link_pairs,
                link_pair_offsets,
                num_collision_links,
                num_link_pairs,
                num_pairs,
                nspheres,
            ),
            batch_size,
            horizon,
            compute_grad,
            sum_collisions,
            per_sphere_max_collisions,
        )
        return

    spheres = _prepare(
        out_vec, sparse_index, robot_spheres, sphere_padding, batch_size, horizon, nspheres
    )
    pairs = pair_locations.to(torch.int64).reshape(-1, 2)
    weight_scalar = weight.to(torch.float32).reshape(-1)[0]
    distance, diff = _pair_distance(spheres, pairs)
    overlap = _link_aabb_overlap_per_pair(
        spheres,
        link_sphere_indices,
        link_sphere_offsets,
        link_pairs,
        link_pair_offsets,
        num_collision_links,
        num_link_pairs,
        pairs.shape[0],
    )
    distance = torch.where(overlap, distance, 0.0)

    _reduce(
        distance,
        diff,
        pairs,
        spheres,
        out_distance,
        out_vec,
        sparse_index,
        weight_scalar,
        compute_grad,
        sum_collisions,
        per_sphere_max_collisions,
    )
