# SPDX-License-Identifier: Apache-2.0
"""6 维空间代数工具（Featherstone 约定），供 RNEA / CRBA 使用。

对应上游 ``kernels/dynamics/spatial_algebra.cuh`` 与 ``rnea_helpers.cuh``。全部函数对
前导 batch 维广播，只用 torch 基本算子，设备无关。

约定：

- 空间向量 ``[角(3); 线(3)]``，力向量 ``[力矩(3); 力(3)]``。
- 父系到子系的运动变换 ``X = [[E, 0], [-E·skew(p), E]]``，``E = R^T``；``R``、``p`` 是
  子系在父系下的旋转与原点（即 link 的局部变换 ``F_l @ J_l(q)`` 的 ``[R | p]``）。
  ``X·v`` 把父系运动量变到子系；``X^T·f`` 把子系力变回父系。
- 空间惯量 ``I = [[Ic + m·skew(c)·skew(c)^T, m·skew(c)], [m·skew(c)^T, m·1]]``，
  ``Ic`` 为质心处惯量张量。
- ``crm(v)·u`` 运动叉乘、``crf(v)·f = -crm(v)^T·f`` 力叉乘。
- 关节运动子空间 ``S = e_s``：``s = jtype - 3`` 旋转（0/1/2），``s = 3 + jtype`` 平移（3/4/5）。
"""

from __future__ import annotations

import torch

from cannrobo.backends.torch_ref._math import JOINT_X_ROT, JOINT_Z_ROT


def skew(v: torch.Tensor) -> torch.Tensor:
    """``(..., 3) -> (..., 3, 3)``，``skew(a) @ b = a × b``。"""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [
            torch.stack([zero, -z, y], -1),
            torch.stack([z, zero, -x], -1),
            torch.stack([-y, x, zero], -1),
        ],
        -2,
    )


def crm(v: torch.Tensor) -> torch.Tensor:
    """运动叉乘矩阵 ``(..., 6, 6)``：``[[skew(ω), 0], [skew(v_lin), skew(ω)]]``。"""
    w = skew(v[..., :3])
    lin = skew(v[..., 3:])
    zero = torch.zeros_like(w)
    return torch.cat([torch.cat([w, zero], -1), torch.cat([lin, w], -1)], -2)


def crf(v: torch.Tensor) -> torch.Tensor:
    """力叉乘矩阵 ``(..., 6, 6)``：``[[skew(ω), skew(v_lin)], [0, skew(ω)]]``。"""
    w = skew(v[..., :3])
    lin = skew(v[..., 3:])
    zero = torch.zeros_like(w)
    return torch.cat([torch.cat([w, lin], -1), torch.cat([zero, w], -1)], -2)


def motion_transform(rot: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """由 ``R (..., 3, 3)``、``p (..., 3)`` 构造 ``X = [[E, 0], [-E·skew(p), E]]``，``E = R^T``。"""
    e = rot.transpose(-1, -2)
    zero = torch.zeros_like(e)
    return torch.cat([torch.cat([e, zero], -1), torch.cat([-(e @ skew(pos)), e], -1)], -2)


def spatial_inertia(link_masses_com: torch.Tensor, link_inertias: torch.Tensor) -> torch.Tensor:
    """``(L, 4) + (L, 8) -> (L, 6, 6)`` 空间惯量，对应 ``spatial_inertia_to_matrix``。

    ``link_masses_com[l] = (cx, cy, cz, m)``，
    ``link_inertias[l] = (ixx, iyy, izz, ixy, ixz, iyz, pad, pad)``（质心处）。
    """
    c = link_masses_com[:, :3]
    m = link_masses_com[:, 3:4, None]
    ixx, iyy, izz, ixy, ixz, iyz = link_inertias[:, :6].unbind(-1)
    ic = torch.stack(
        [
            torch.stack([ixx, ixy, ixz], -1),
            torch.stack([ixy, iyy, iyz], -1),
            torch.stack([ixz, iyz, izz], -1),
        ],
        -2,
    )
    cx = skew(c)
    top_left = ic + m * (cx @ cx.transpose(-1, -2))
    top_right = m * cx
    eye = torch.eye(3, dtype=c.dtype, device=c.device).expand_as(cx)
    return torch.cat(
        [
            torch.cat([top_left, top_right], -1),
            torch.cat([top_right.transpose(-1, -2), m * eye], -1),
        ],
        -2,
    )


def unit_spatial(s_idx: int, like: torch.Tensor) -> torch.Tensor:
    """长度 6 的单位向量 ``e_s``（与 ``like`` 同 dtype/device）。"""
    e = torch.zeros(6, dtype=like.dtype, device=like.device)
    e[s_idx] = 1.0
    return e


def s_index(joint_type: int) -> int:
    """关节类型到 ``S`` 非零分量下标：旋转 ``jtype-3``，平移 ``3+jtype``；固定返回 -1。"""
    if joint_type < 0:
        return -1
    if joint_type >= JOINT_X_ROT:
        return joint_type - JOINT_X_ROT
    return 3 + joint_type


def local_rotation_translation(
    q: torch.Tensor,
    fixed_transforms: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    movable: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """每个 link 的局部 ``R (B, L, 3, 3)``、``p (B, L, 3)`` 与有效关节值 ``q_eff (B, L)``。

    对应 ``compute_local_Rp``：旋转关节 ``R = R_fix · R_axis(θ)``，``p = p_fix``；平移关节
    ``R = R_fix``，``p = p_fix + R_fix[:, axis]·θ``；固定或 ``movable`` 为假的 link 取 ``θ = 0``。
    ``q_eff = scale · q[joint_map] + offset``，仅对 ``movable`` 的 link 生效。
    """
    dtype = q.dtype
    num_links = fixed_transforms.shape[0]
    jtype = joint_map_type.to(torch.long)
    offsets = joint_offset_map.view(num_links, 2).to(dtype)
    col = joint_map.to(torch.long).clamp_min(0)
    angle = offsets[:, 0] * q[:, col] + offsets[:, 1]
    angle = torch.where(movable[None], angle, torch.zeros_like(angle))  # (B, L)

    is_rot = (jtype >= JOINT_X_ROT) & (jtype <= JOINT_Z_ROT) & movable
    is_prism = (jtype >= 0) & (jtype < JOINT_X_ROT) & movable
    theta = torch.where(is_rot[None], angle, torch.zeros_like(angle))
    disp = torch.where(is_prism[None], angle, torch.zeros_like(angle))

    axis = torch.where(is_rot, jtype - JOINT_X_ROT, torch.zeros_like(jtype))
    one_hot = torch.nn.functional.one_hot(axis, 3).to(dtype)  # (L, 3)
    s = torch.sin(theta)[..., None, None]
    c = torch.cos(theta)[..., None, None]
    # R_axis(θ) = c·1 + (1-c)·a·a^T + s·skew(a)
    a = one_hot[None].expand(q.shape[0], num_links, 3)
    eye = torch.eye(3, dtype=dtype, device=q.device)
    r_axis = c * eye + (1.0 - c) * (a[..., :, None] * a[..., None, :]) + s * skew(a)

    r_fix = fixed_transforms[:, :, :3].to(dtype)
    p_fix = fixed_transforms[:, :, 3].to(dtype)
    rot = r_fix[None] @ r_axis
    prism_axis = torch.where(is_prism, jtype, torch.zeros_like(jtype))
    prism_dir = torch.gather(r_fix, 2, prism_axis[:, None, None].expand(num_links, 3, 1))[
        ..., 0
    ]  # (L, 3)
    pos = p_fix[None] + prism_dir[None] * disp[..., None]
    return rot, pos, angle


def chain_schedule(
    level_starts: torch.Tensor, level_links: torch.Tensor, link_map: torch.Tensor
) -> list[int]:
    """把上游的 maximal-chain 层级调度展开成根到叶的 link 顺序（父在子前）。

    ``level_links`` 每段存 ``(segment_root, segment_tail)``，从 tail 沿 ``link_map`` 上溯到
    root 即得该段全部 link；按层级顺序排段，每段内自根向叶。
    """
    starts = level_starts.tolist()
    links = level_links.tolist()
    parents = link_map.tolist()
    order: list[int] = []
    for level in range(len(starts) - 1):
        for idx in range(starts[level], starts[level + 1]):
            root = links[2 * idx]
            tail = links[2 * idx + 1]
            segment = [tail]
            while segment[-1] != root:
                segment.append(parents[segment[-1]])
            order.extend(reversed(segment))
    return order
