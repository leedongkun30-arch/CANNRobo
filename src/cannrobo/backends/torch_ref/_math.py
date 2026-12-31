# SPDX-License-Identifier: Apache-2.0
"""运动学算子共用的小工具：3x4 仿射变换、四元数转换、沿链累积、静态拓扑表缓存。

全部函数对 batch 维向量化；沿运动链的累积按拓扑深度分层，同一深度的 link 一次算完。
数值约定与上游 CUDA kernel 一致：fp32、四元数 wxyz、3x4 矩阵按行主序 ``[R | t]``。

性能约定（mps 上每次 aten 派发约 3–5 µs、每次主机同步约 0.2 ms）：

- 从静态拓扑表（``joint_map_type`` / ``link_map`` / CSR 表等）派生的 Python 列表与 long 索引
  一律经 :func:`static_cache` 缓存，稳态下不再 ``.tolist()`` / ``.to(long)``；
- 按下标取子集用 ``index_select``（mps 上比高级索引 ``a[:, idx]`` 快约 9 倍），不用 ``gather+expand``；
- 小矩阵乘用广播乘加而不是 ``bmm``（小 batch 的 ``bmm`` 在 mps 上约 20 µs）。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import torch

#: 上游 ``kinematics_constants.h`` 里的关节类型编码（``joint_map_type`` 的取值）。
JOINT_FIXED = -1
JOINT_X_PRISM = 0
JOINT_Y_PRISM = 1
JOINT_Z_PRISM = 2
JOINT_X_ROT = 3
JOINT_Y_ROT = 4
JOINT_Z_ROT = 5

_T = TypeVar("_T")

#: 静态表缓存：键 -> ``(源张量引用, 派生值)``。见 :func:`static_cache`。
_STATIC_CACHE: dict[tuple, tuple[tuple[torch.Tensor, ...], Any]] = {}
#: 缓存条目上限，超过按先进先出淘汰（parity 测试每个用例都是新张量，靠这个保证不无限增长）。
_STATIC_CACHE_LIMIT = 512


def _tensor_key(tensor: torch.Tensor) -> tuple:
    return (
        tensor.data_ptr(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        str(tensor.device),
        tensor._version,
    )


def static_cache(tag: str, tensors: Sequence[torch.Tensor], build: Callable[[], _T]) -> _T:
    """按张量身份缓存从静态表派生的值（Python 列表、long 索引、常量矩阵等）。

    键是 ``tag`` 加每个源张量的 ``(data_ptr, shape, stride, dtype, device, _version)``。
    命中条件是**同一块存储、同一视图、未被原地改写**；条目持有源张量的强引用，
    所以条目存活期间该地址不会被分配器复用给别的张量，不存在"旧地址新内容"的假命中。

    失效条件：上游换了新张量（新 ``data_ptr``）、切出不同的视图（shape/stride 变）、
    或用 torch 算子原地改写（``_version`` 递增）都会得到新键、重新构建。绕过 torch
    直接写存储（例如 cpu 上经共享内存的 numpy 写入）不会递增 ``_version``，这种改法
    缓存察觉不到——静态拓扑表不应这样改。

    Args:
        tag: 区分不同派生值的名字。
        tensors: 派生值依赖的全部源张量。
        build: 未命中时调用，返回派生值。

    Returns:
        派生值（命中时是同一个对象）。
    """
    key = (tag, *(_tensor_key(t) for t in tensors))
    hit = _STATIC_CACHE.get(key)
    if hit is not None:
        return hit[1]
    value = build()
    if len(_STATIC_CACHE) >= _STATIC_CACHE_LIMIT:
        _STATIC_CACHE.pop(next(iter(_STATIC_CACHE)))
    _STATIC_CACHE[key] = (tuple(tensors), value)
    return value


def as_list(tensor: torch.Tensor) -> list:
    """``tensor.tolist()`` 的缓存版：静态表只在首次见到时同步一次。"""
    return static_cache("list", (tensor,), tensor.tolist)


def as_long(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor.to(torch.long).contiguous()`` 的缓存版，供 ``index_select`` 用。"""
    return static_cache("long", (tensor,), lambda: tensor.to(torch.long).contiguous())


def compose_affine(parent: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
    """两个 3x4 仿射变换相乘：``parent @ [local; 0 0 0 1]``。

    Args:
        parent: ``(..., 3, 4)``。
        local: ``(..., 3, 4)``，与 ``parent`` 可广播。

    Returns:
        ``(..., 3, 4)``。
    """
    rot = parent[..., :3, :3] @ local[..., :3, :3]
    trans = (parent[..., :3, :3] @ local[..., :3, 3:4]) + parent[..., :3, 3:4]
    return torch.cat([rot, trans], dim=-1)


def compose_affine_h(parent: torch.Tensor, local_h: torch.Tensor) -> torch.Tensor:
    """``parent (..., 3, 4) @ local_h (..., 4, 4)``，用广播乘加而不是 ``bmm``。

    ``local_h`` 是补了 ``[0 0 0 1]`` 行的齐次 4x4。平移列等于
    ``R_p @ t_l + t_p * 1``，与 :func:`compose_affine` 的求和顺序一致。
    """
    return (parent[..., :, :, None] * local_h[..., None, :, :]).sum(-2)


def transform_points(mat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """用 3x4 仿射变换把点从局部系变到世界系。

    Args:
        mat: ``(..., 3, 4)``。
        points: ``(..., 3)``，与 ``mat`` 的前缀维可广播。

    Returns:
        ``(..., 3)``，即 ``R @ p + t``。
    """
    return (mat[..., :3, :3] * points[..., None, :]).sum(-1) + mat[..., :3, 3]


def transform_points_h(mat: torch.Tensor, points_h: torch.Tensor) -> torch.Tensor:
    """同 :func:`transform_points`，但点已补成齐次 ``(..., 4)``（第 4 分量为 1）。

    输入 ``mat`` 整块连续地参与一次乘加，不切列；求和顺序 ``((r0 p0 + r1 p1) + r2 p2) + t``。
    """
    return (mat * points_h[..., None, :]).sum(-1)


#: 四元数四分支的查表常量：``_QUAT_POOL`` 列顺序 ``[s01, s20, s12, d12, d20, d01, n_a, n_b, n_c, n_d]``，
#: 其中 ``sij = t_ij + t_ji``、``dij = t_ij - t_ji``。
_QUAT_PAIR_A = (1, 8, 6, 6, 8, 1)  # 3x4 展平后的列：t01, t20, t12, t12, t20, t01
_QUAT_PAIR_B = (4, 2, 9, 9, 2, 4)  # t10, t02, t21, t21, t02, t10
_QUAT_PAIR_SIGN = (1.0, 1.0, 1.0, -1.0, -1.0, -1.0)
_QUAT_DIAG = (0, 5, 10)  # t00, t11, t22
_QUAT_DIAG_SIGN = ((1, -1, -1), (-1, 1, -1), (-1, -1, 1), (1, 1, 1))
#: 每个分支的 ``(w, x, y, z)`` 在 pool 里的列与符号。
_QUAT_BRANCH_IDX = (3, 6, 0, 1, 4, 0, 7, 2, 5, 1, 2, 8, 9, 3, 4, 5)
_QUAT_BRANCH_SIGN = (-1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1, -1, 1, 1, 1)


def _quat_consts(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    key = ("quat_consts", str(device), dtype)
    hit = _STATIC_CACHE.get(key)
    if hit is not None:
        return hit[1]
    value = (
        torch.tensor(_QUAT_PAIR_A, device=device),
        torch.tensor(_QUAT_PAIR_B, device=device),
        torch.tensor(_QUAT_PAIR_SIGN, device=device, dtype=dtype),
        torch.tensor(_QUAT_DIAG, device=device),
        torch.tensor(_QUAT_DIAG_SIGN, device=device, dtype=dtype),
        torch.tensor(_QUAT_BRANCH_IDX, device=device),
        torch.tensor(_QUAT_BRANCH_SIGN, device=device, dtype=dtype).view(4, 4),
    )
    _STATIC_CACHE[key] = ((), value)
    return value


def quaternion_wxyz_from_matrix(mat: torch.Tensor) -> torch.Tensor:
    """旋转矩阵转四元数（wxyz），逐分支复刻上游 ``quaternion_from_rotation_matrix``。

    上游按 ``t[8]`` 与对角元大小选四个分支之一算出未归一化四元数，再归一化并把
    ``w`` 翻成非负。这里四个分支一次算出来（查表取元素、按分支排成 ``(..., 4, 4)``）
    再用 ``torch.where`` 选；每个分量的算式与逐元素写法完全相同（取反、乘 0/1 都精确）。

    Args:
        mat: ``(..., 3, 4)`` 连续张量，只读前 3 列。

    Returns:
        ``(..., 4)``，顺序 ``(w, x, y, z)``，已归一化且 ``w >= 0``。
    """
    pair_a, pair_b, pair_sign, diag_idx, diag_sign, branch_idx, branch_sign = _quat_consts(
        mat.device, mat.dtype
    )
    flat = mat.reshape(*mat.shape[:-2], 12)
    # 对称/反对称项：s = t_ij + t_ji，d = t_ij - t_ji（= t_ij + (-t_ji)，精确）。
    pairs = flat.index_select(-1, pair_a) + flat.index_select(-1, pair_b) * pair_sign
    # 四个分支的 n = ((1 ± t00) ± t11) ± t22，保持逐项顺序。
    diag = flat.index_select(-1, diag_idx)[..., None, :] * diag_sign  # (..., 4, 3)
    n4 = (1 + diag[..., 0]) + diag[..., 1]
    n4 = n4 + diag[..., 2]
    pool = torch.cat([pairs, n4], dim=-1)  # (..., 10)
    quads = pool.index_select(-1, branch_idx).view(*pool.shape[:-1], 4, 4) * branch_sign
    n_sqrt = 0.5 * torch.rsqrt(n4.clamp_min(torch.finfo(mat.dtype).tiny))
    quads = quads * n_sqrt[..., None]

    t00, t11, t22 = flat[..., 0], flat[..., 5], flat[..., 10]
    neg_trace_z = (t22 < 0)[..., None]
    quat = torch.where(
        neg_trace_z,
        torch.where((t00 > t11)[..., None], quads[..., 0, :], quads[..., 1, :]),
        torch.where((t00 < -t11)[..., None], quads[..., 2, :], quads[..., 3, :]),
    )
    return normalize_quaternion_wxyz(quat)


def normalize_quaternion_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """归一化四元数并把 ``w`` 翻成非负，对应上游 ``quaternion_normalize``。"""
    inv_len = torch.rsqrt((quat * quat).sum(dim=-1, keepdim=True))
    inv_len = torch.where(quat[..., :1] < 0, -inv_len, inv_len)
    return quat * inv_len


#: ``quaternion_cotangent_to_angular`` 的查表：行 ``(ax, ay, az)``，列对应 ``(dw, dx, dy, dz)``。
_COT_IDX = (1, 0, 3, 2, 2, 3, 0, 1, 3, 2, 1, 0)
_COT_SIGN = (-1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1)


def quaternion_cotangent_to_angular(quat_wxyz: torch.Tensor, dquat_wxyz: torch.Tensor):
    """四元数余切向量转世界系角速度余切向量，对应上游同名函数。

    使用左扰动 ``q(delta) = [1, delta/2] * q``，因为 FK 的关节轴在世界系表达。
    ``ax = 0.5 * (-qx dw + qw dx - qz dy + qy dz)`` 等三式写成 ``(..., 3, 4)`` 的系数矩阵
    （查表 + 符号，精确）乘以 ``dq`` 再沿最后一维求和。

    Args:
        quat_wxyz: ``(..., 4)`` 前向算出的四元数。
        dquat_wxyz: ``(..., 4)`` 对该四元数的梯度。

    Returns:
        ``(..., 3)`` 世界系角余切。
    """
    key = ("cot_consts", str(quat_wxyz.device), quat_wxyz.dtype)
    hit = _STATIC_CACHE.get(key)
    if hit is None:
        hit = (
            (),
            (
                torch.tensor(_COT_IDX, device=quat_wxyz.device),
                torch.tensor(_COT_SIGN, device=quat_wxyz.device, dtype=quat_wxyz.dtype).view(3, 4),
            ),
        )
        _STATIC_CACHE[key] = hit
    idx, sign = hit[1]
    coef = quat_wxyz.index_select(-1, idx).view(*quat_wxyz.shape[:-1], 3, 4) * sign
    return 0.5 * (coef * dquat_wxyz[..., None, :]).sum(-1)


class LinkPlan:
    """从静态拓扑表派生的常量，按张量身份缓存（见 :func:`link_plan`）。

    Attributes:
        joint_col: ``(L,)`` long，固定 link 夹到 0。
        scale / offset: ``(L,)``，``joint_offset_map`` 拆开。
        is_rot: ``(L,)`` bool，旋转关节。
        fixed_h: ``(L, 4, 4)``，``fixed_transform`` 补 ``[0 0 0 1]`` 行。
        cos_mask: ``(L, 1, 4)`` bool，该列要乘 ``cos``（旋转轴之外的两列）。
        col3_mask: ``(1, 1, 1, 4)`` bool，只有第四列为真。
        sin_part: ``(L, 4, 4)``，乘 ``sin``（前三列）或平移量（第四列）的系数。
        parents: ``(L,)`` Python 列表。
        levels: 按深度分层，每层 ``(start, stop, parent_gather)``：该层 link 在按深度排序后的
            下标区间，以及父 link 在上一层输出里的位置（上一层只有一个 link 时为 ``None``，
            直接广播）。深度 0（根）不在内。
        depth_order_is_identity: 按深度排序是否就是 link 下标顺序（franka 等串链是）。
        perm / inv_perm: 不是时的排序索引与还原索引。
    """

    def __init__(
        self,
        fixed_transform: torch.Tensor,
        joint_map_type: torch.Tensor,
        joint_map: torch.Tensor,
        link_map: torch.Tensor,
        joint_offset_map: torch.Tensor,
        dtype: torch.dtype,
    ) -> None:
        device = fixed_transform.device
        num_links = fixed_transform.shape[0]
        jtype = joint_map_type.to(torch.long)
        offset = joint_offset_map.view(num_links, 2).to(dtype)
        self.scale = offset[:, 0].contiguous()
        self.offset = offset[:, 1].contiguous()
        self.joint_col = joint_map.to(torch.long).clamp_min(0).contiguous()
        self.is_rot = ((jtype >= JOINT_X_ROT) & (jtype <= JOINT_Z_ROT)).contiguous()
        self.is_prism = ((jtype >= JOINT_X_PRISM) & (jtype <= JOINT_Z_PRISM)).contiguous()

        # 旋转轴 one-hot；非旋转 link 当作绕 z 转 0 度（单位阵），与上游 fixed/prismatic 分支等价。
        axis = torch.where(self.is_rot, jtype - JOINT_X_ROT, torch.full_like(jtype, 2))
        is_x = (axis == 0).to(dtype)
        is_y = (axis == 1).to(dtype)
        is_z = (axis == 2).to(dtype)
        f = fixed_transform.to(dtype)
        f0, f1, f2 = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        sx, sy, sz = (x[:, None] for x in (is_x, is_y, is_z))
        sin0 = sz * f1 - sy * f2
        sin1 = sx * f2 - sz * f0
        sin2 = sy * f0 - sx * f1
        prism_axis = torch.where(self.is_prism, jtype - JOINT_X_PRISM, torch.zeros_like(jtype))
        prism_dir = torch.gather(f[:, :, :3], 2, prism_axis[:, None, None].expand(num_links, 3, 1))[
            ..., 0
        ]
        sin_part = torch.stack([sin0, sin1, sin2, prism_dir], dim=-1)  # (L, 3, 4)
        bottom = torch.zeros(num_links, 1, 4, device=device, dtype=dtype)
        self.sin_part = torch.cat([sin_part, bottom], dim=1).contiguous()  # (L, 4, 4)
        bottom[:, 0, 3] = 1
        self.fixed_h = torch.cat([f, bottom], dim=1).contiguous()  # (L, 4, 4)
        cols = torch.arange(4, device=device)
        self.cos_mask = ((cols[None] != axis[:, None]) & (cols[None] < 3))[:, None, :].contiguous()
        self.col3_mask = (cols == 3)[None, None, None, :]

        self.parents = link_map.tolist()
        depth = [0] * num_links
        for link in range(1, num_links):
            depth[link] = depth[self.parents[link]] + 1
        max_depth = max(depth) if num_links > 1 else 0
        order: list[int] = [0]
        self.levels: list[tuple[int, int, torch.Tensor | None]] = []
        for d in range(1, max_depth + 1):
            links = [link for link in range(1, num_links) if depth[link] == d]
            # 父 link 在上一层输出里的局部位置（根层只有 link 0）；上一层只有一个 link 时广播。
            prev = [link for link in range(num_links) if depth[link] == d - 1]
            parent_local = [prev.index(self.parents[link]) for link in links]
            gather = None
            if len(prev) > 1:
                gather = torch.tensor(parent_local, device=device, dtype=torch.long)
            self.levels.append((len(order), len(order) + len(links), gather))
            order.extend(links)
        self.depth_order_is_identity = order == list(range(num_links))
        self.perm = torch.tensor(order, device=device, dtype=torch.long)
        inv = [0] * num_links
        for pos, link in enumerate(order):
            inv[link] = pos
        self.inv_perm = torch.tensor(inv, device=device, dtype=torch.long)


def link_plan(
    fixed_transform: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    dtype: torch.dtype,
) -> LinkPlan:
    """:class:`LinkPlan` 的缓存入口，键是五个静态表的身份。"""
    return static_cache(
        f"link_plan:{dtype}",
        (fixed_transform, joint_map_type, joint_map, link_map, joint_offset_map),
        lambda: LinkPlan(
            fixed_transform, joint_map_type, joint_map, link_map, joint_offset_map, dtype
        ),
    )


def local_link_transforms_h(joint_vec: torch.Tensor, plan: LinkPlan) -> torch.Tensor:
    """每个 link 相对父 link 的变换 ``F_l @ J_l(q)``，对应上游 ``compute_local_link_transform``。

    输出补成齐次 4x4（底行 ``[0 0 0 1]``），供 :func:`cumulative_transforms` 用一次乘加合成。
    每列 ``= f_k * c_k + s * a_k``：``c_k`` 是 ``cos`` 或 1，``a_k`` 是预先算好的常量列，
    第四列的 ``s`` 换成平移量、``a`` 换成平移轴，与逐列写法逐 bit 相同。

    Args:
        joint_vec: ``(B, n_joints)``。
        plan: :func:`link_plan` 的结果。

    Returns:
        ``(B, L, 4, 4)`` 连续张量。
    """
    angle = plan.scale * joint_vec.index_select(1, plan.joint_col) + plan.offset  # (B, L)
    zero = torch.zeros_like(angle)
    rot_angle = torch.where(plan.is_rot, angle, zero)
    prism_disp = torch.where(plan.is_prism, angle, zero)
    s = torch.sin(rot_angle)
    c = torch.cos(rot_angle)
    cos_or_one = torch.where(plan.cos_mask, c[..., None, None], 1.0)  # (B, L, 1, 4)
    sin_or_disp = torch.where(
        plan.col3_mask,
        prism_disp[..., None, None],
        s[..., None, None],
    )  # (B, L, 1, 4)
    return plan.fixed_h * cos_or_one + sin_or_disp * plan.sin_part


def local_link_transforms(
    joint_vec: torch.Tensor,
    fixed_transform: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
) -> torch.Tensor:
    """:func:`local_link_transforms_h` 的 3x4 版本（兼容接口）。"""
    plan = link_plan(
        fixed_transform, joint_map_type, joint_map, link_map, joint_offset_map, joint_vec.dtype
    )
    return local_link_transforms_h(joint_vec, plan)[:, :, :3].contiguous()


def cumulative_transforms(
    local_h: torch.Tensor, plan: LinkPlan, fixed_transform: torch.Tensor
) -> torch.Tensor:
    """沿运动链累积：``cumul[0] = fixed_transform[0]``，``cumul[l] = cumul[link_map[l]] @ local[l]``。

    与上游 ``load_base_transform_halfwarp`` + ``compute_cumulative_transforms_halfwarp`` 一致：
    根 link 直接取 ``fixed_transform[0]``，不乘关节变换。按拓扑深度分层，同一深度的
    link 一次乘完，乘法的结合顺序仍是从根到叶逐级左乘，与逐 link 串行相同。
    ``local_h`` 先按深度排好序，每层只切连续区间（视图，不起 kernel）。

    Args:
        local_h: ``(B, L, 4, 4)``。
        plan: :func:`link_plan` 的结果。
        fixed_transform: ``(L, 3, 4)``。

    Returns:
        ``(B, L, 3, 4)`` 连续张量。
    """
    batch = local_h.shape[0]
    if not plan.depth_order_is_identity:
        local_h = local_h.index_select(1, plan.perm)
    levels = [fixed_transform[0].to(local_h.dtype).expand(batch, 1, 3, 4)]
    for start, stop, gather in plan.levels:
        parent = levels[-1]
        if gather is not None:
            parent = parent.index_select(1, gather)
        levels.append(compose_affine_h(parent, local_h[:, start:stop]))
    cumul = torch.cat(levels, dim=1)
    if not plan.depth_order_is_identity:
        cumul = cumul.index_select(1, plan.inv_perm)
    return cumul


def link_poses(cumul: torch.Tensor, tool_frame_map: torch.Tensor):
    """取出工具坐标系的位置和四元数（wxyz）。

    Returns:
        ``(pos (B, T, 3), quat (B, T, 4))``。
    """
    frames = cumul.index_select(1, as_long(tool_frame_map))
    return frames[..., :3, 3], quaternion_wxyz_from_matrix(frames)


def env_sphere_config(
    robot_spheres: torch.Tensor,
    env_query_idx: torch.Tensor,
    num_envs: int,
    batch_size: int,
    horizon: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 ``env_query_idx`` 给每个 batch 选球体配置。

    上游只在 ``num_envs > 1`` 时读 ``env_query_idx[batch // horizon]``，否则一律用第 0 套。

    Returns:
        ``(齐次球心 (B, S, 4)，第 4 分量为 1；半径 (B, S, 1))``，``num_envs == 1`` 时是广播视图。
    """
    spheres_h = spheres_homogeneous(robot_spheres)
    radius = robot_spheres[..., 3:4]
    if num_envs > 1:
        env_idx = env_query_idx.to(torch.long).index_select(
            0, torch.arange(batch_size, device=robot_spheres.device) // horizon
        )
        return spheres_h.index_select(0, env_idx), radius.index_select(0, env_idx)
    shape = (batch_size, *robot_spheres.shape[1:-1])
    return spheres_h[:1].expand(*shape, 4), radius[:1].expand(*shape, 1)


def spheres_homogeneous(spheres: torch.Tensor) -> torch.Tensor:
    """把 ``(..., S, 4)`` 的 ``(x, y, z, r)`` 换成 ``(x, y, z, 1)``，按张量身份缓存。

    ``robot_spheres`` 是上游的静态配置（附着物体等更新会原地改写，``_version`` 递增后
    缓存自动失效）。
    """
    return static_cache(
        "spheres_h",
        (spheres,),
        lambda: torch.cat([spheres[..., :3], torch.ones_like(spheres[..., 3:4])], dim=-1),
    )


def transform_spheres(
    cumul: torch.Tensor, spheres: torch.Tensor, link_sphere_map: torch.Tensor
) -> torch.Tensor:
    """把每个球心变到世界系，半径原样保留。

    Args:
        cumul: ``(B, L, 3, 4)``。
        spheres: :func:`env_sphere_config` 的结果 ``(齐次球心 (B, S, 4), 半径 (B, S, 1))``。
        link_sphere_map: ``(S,)`` 球体所属 link。

    Returns:
        ``(B, S, 4)``。
    """
    mats = cumul.index_select(1, as_long(link_sphere_map))  # (B, S, 3, 4)
    centers = transform_points_h(mats, spheres[0])
    return torch.cat([centers, spheres[1]], dim=-1)


def center_of_mass(cumul: torch.Tensor, link_masses_com: torch.Tensor) -> torch.Tensor:
    """质量加权质心，对应上游 ``write_center_of_mass_tile``。

    Args:
        cumul: ``(B, L, 3, 4)``。
        link_masses_com: ``(L, 4)``，``(cx, cy, cz, mass)``，mass<=0 的 link 不计。

    Returns:
        ``(B, 4)``：``(x, y, z, total_mass)``；总质量为 0 时全 0。
    """
    mass = link_masses_com[:, 3].to(cumul.dtype)
    active = (mass > 0).to(cumul.dtype)
    weight = (mass * active)[None, :, None]  # (1, L, 1)
    com_world = transform_points(cumul, link_masses_com[None, :, :3].to(cumul.dtype))
    weighted = (weight * com_world).sum(dim=1)  # (B, 3)
    total = weight.sum(dim=1).expand(weighted.shape[0], 1)  # (B, 1)，总质量与 batch 无关
    safe_total = torch.where(total > 0, total, torch.ones_like(total))
    com = torch.where(total > 0, weighted / safe_total, torch.zeros_like(weighted))
    return torch.cat([com, total], dim=-1)
