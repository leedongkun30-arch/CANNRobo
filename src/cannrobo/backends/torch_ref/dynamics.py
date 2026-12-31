# SPDX-License-Identifier: Apache-2.0
"""逆动力学：RNEA 前向/反向、CRBA 质量矩阵前向/反向。Phase 4。

签名与上游 ``curobo._src.curobolib.backends.cuda_core_backend.dynamics`` 一致；输出张量
全部预分配、原地写入（``tau`` / ``grad_*`` / ``mass_matrix`` / ``forward_cache``）。对
batch 向量化，沿运动树的递推用 Python 循环（按上游 maximal-chain 层级调度展开成父先子后
的 link 顺序）。空间代数工具见 ``_spatial.py``。

参数编码（``joint_map_type`` / ``joint_map`` / ``link_map`` / ``joint_offset_map`` /
``fixed_transforms`` 与运动学同一套，见 ``kinematics.py`` 模块 docstring）。动力学专有：

- ``link_masses_com[l]`` (fp32, ``L x 4``)：``(cx, cy, cz, m)``，质心在 link 系下的坐标。
- ``link_inertias[l]`` (fp32, ``L x 8``)：质心处惯量 ``(ixx, iyy, izz, ixy, ixz, iyz, 0, 0)``，
  末两位是 float4 对齐填充。空间惯量 ``I = [[Ic + m·cx·cx^T, m·cx], [m·cx^T, m·1]]``，
  ``cx = skew(c)``。
- ``gravity`` (fp32, ``6``)：Featherstone 技巧的基座空间加速度 ``[0, 0, 0, -g]``
  （重力 ``g = (0, 0, -9.81)`` 时为 ``[0, 0, 0, 0, 0, +9.81]``），作为根 link 的父加速度。
- ``chain_map[l]`` (int16, ``L``)：同一条 maximal chain 上的下一个 link，链尾为 -1。
- ``level_starts`` (int16, ``n_levels + 1``) / ``level_links`` (int16, ``2 x 段数``)：CSR
  层级调度，每段存 ``(segment_root, segment_tail)``；同一层的段互不依赖。
- ``all_movable``：每个 link 都对应一个广义坐标（跳过固定判定）；``direct_joints``：
  ``joint_map[l] == l`` 且 ``joint_offset_map`` 全为 ``(1, 0)``，此时上游完全不读这两个表。
- ``forward_cache`` (fp32, ``B x (L*stride)``)：前向中间量，``stride = 20``
  （``threads_per_batch == 1``）或 ``32``。每个 link 的布局：``[0:6] v``、``[6:12] a``
  （含科氏项）、``[12:18] f``（子树力已累加的最终力）、``[18:20] 0``、
  ``[20:29] R``（行主序）、``[29:32] p``（仅 ``stride == 32``）。
  ``save_for_backward=False`` 时不写。
- 外力 ``f_ext`` (fp32, ``B x num_original_links x 6``)：各 link 系下的空间力
  ``[力矩; 力]``，前向按 ``f_k = I·a + crf(v)·I·v - f_ext_k`` 减去。``project_external_forces``
  为真时模型已折叠固定体，``external_force_link_map[k]`` 是保留体 ``k`` 对应的原 link，
  ``external_force_starts/links`` 是 CSR：保留体 ``k`` 还要加上被折叠进来的各固定 link 的
  力，经 ``external_force_transforms[fixed]``（12 个 float ``R | p``，owner->fixed）做
  ``X^T·f`` 变换；反向 ``external_force_owners[orig]`` 给出原 link 的保留体，
  ``grad_f_ext[orig] = -X·f̄[owner]``（``orig`` 即 owner 自身时不变换，无 owner 为 0）。

空间代数约定（Featherstone）：空间向量 ``[角; 线]``；``X = [[E, 0], [-E·skew(p), E]]``，
``E = R^T``，``R, p`` 是 link 局部变换 ``F_l @ J_l(q)``；``X·v`` 父到子，``X^T·f`` 子到父；
关节子空间 ``S = e_s``，``s = jtype - 3``（旋转）或 ``3 + jtype``（平移）。

RNEA 前向：根到叶 ``v_k = X_k v_p + S q̇``，``a_k = X_k a_p + S q̈ + crm(v_k) S q̇``
（根的 ``v_p = 0``、``a_p = gravity``）；``f_k = I_k a_k + crf(v_k) I_k v_k - f_ext_k``；
叶到根 ``f_p += X_k^T f_k``、``τ_j += scale · f_k[s]``（mimic 多 link 累加）。

RNEA 反向：pass 1 根到叶 ``f̄_k = S·scale·τ̄_j + X_k f̄_p``，
``q̄_j += scale · (X_k f̄_p) · crf(S) f_k``；pass 2 叶到根 ``ā_k += I f̄_k``，
``v̄_k -= crf(f̄_k) I v_k + I crm(v_k) f̄_k``，``q̈̄_j += scale·ā_k[s]``，
``q̇̄_j += scale·(v̄_k[s] - (crf(v_k) ā_k)[s])``，``v̄_k += crf(S q̇) ā_k``，
``ā_p += X_k^T ā_k``，``v̄_p += X_k^T v̄_k``，
``q̄_j -= scale · (ā_k · crm(S) X_k a_p + v̄_k · crm(S) X_k v_p)``（根用 ``a_p = gravity``）。

分派：输入在 npu（昇腾）上时 :func:`launch_rnea_forward` 走
:mod:`cannrobo.pypto.dynamics` 的 PyPTO-Pro kernel（一次启动，原地写 ``tau`` 与
``forward_cache``），失败直接抛错、不静默回退；:data:`LAST_PATH` 记 ``"pypto"``，启动计数在
``cannrobo.pypto.dynamics.STATS`` / ``CALLS``。``USE_PYPTO = False`` 或环境变量
``CANNROBO_PYPTO=0`` 可强制回 torch 路径（A/B 对照用）。
:func:`launch_rnea_backward` / :func:`launch_crba_forward` / :func:`launch_crba_backward`
在 npu 上**还是 torch 路径**（kernel 尚未实现，见 ``docs/pypto-notes.md``）。
cpu / mps / cuda 三条路径的行为完全没有改变。

CRBA 前向：叶到根 ``I^c_p += X_k^T I^c_k X_k``；对每个可动 link ``i``：
``F = scale_i · I^c_i[:, s_i]``，``M[j_i, j_i] += scale_i · F[s_i]``，再沿父链
``F ← X^T F``，遇到可动祖先 ``p`` 时 ``M[j_i, j_p] = M[j_p, j_i] += scale_p · F[s_p]``
（``j_i == j_p`` 时对角线加 2 倍）。CRBA 反向是上述两步的伴随（先逆转矩阵提取得到
``Ī^c``，再根到叶逆转复合惯量递推），见各函数实现里的注释。
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from cannrobo.backends.torch_ref._spatial import (
    chain_schedule,
    crf,
    crm,
    local_rotation_translation,
    motion_transform,
    s_index,
    spatial_inertia,
    unit_spatial,
)

_CACHE_STRIDE = 20
_CACHE_STRIDE_WITH_TRANSFORMS = 32

#: 是否允许分派到 PyPTO-Pro kernel（A/B 对照时置 False）。
USE_PYPTO = True
#: 是否允许分派到原生 CANN Ascend C 32-wide SIMD kernel（A/B 对照时置 False）。
USE_ASCEND_AC = True
#: 最近一次调用走的路径：``"pypto"`` / ``"ascend_ac"`` / ``"torch"``。
LAST_PATH = "torch"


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


def _use_ascend_ac(tensor: torch.Tensor, num_links: int, num_dof: int) -> bool:
    """输入在 npu、原生 CANN Ascend C 可用且容量匹配时走 SIMD-32 内核。"""
    global LAST_PATH
    from cannrobo import ascend_ac
    from cannrobo.ascend_ac import dynamics as ac_dyn

    use = (
        USE_ASCEND_AC
        and os.getenv("CANNROBO_ASCEND_AC_RNEA", "1") != "0"
        and ascend_ac.should_dispatch(tensor)
        and tensor.dtype == torch.float32
        and num_links <= ac_dyn.MAX_LINKS
        and num_dof <= ac_dyn.MAX_DOF
    )
    if use:
        LAST_PATH = "ascend_ac"
    return use


@dataclass
class _Tree:
    """一次调用里所有 link 共用的拓扑与位姿量。"""

    order: list[int]  #: 父先子后的 link 顺序
    parents: list[int]
    joint: list[int]  #: 每个 link 的广义坐标列（不可动为 -1）
    s_idx: list[int]  #: ``S`` 的非零分量，不可动为 -1
    scale: list[float]  #: mimic 倍率（direct_joints 时为 1）
    movable: list[bool]
    x: torch.Tensor  #: ``(B, L, 6, 6)`` 运动变换
    rot: torch.Tensor  #: ``(B, L, 3, 3)``
    pos: torch.Tensor  #: ``(B, L, 3)``
    inertia: torch.Tensor  #: ``(L, 6, 6)`` 空间惯量

    def is_root(self, k: int) -> bool:
        return self.parents[k] < 0 or self.parents[k] == k

    def unit(self, k: int, like: torch.Tensor) -> torch.Tensor:
        return unit_spatial(self.s_idx[k], like)


def _build_tree(
    q: torch.Tensor,
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    all_movable: bool,
    direct_joints: bool,
) -> _Tree:
    """解析 map 编码并算出每个 link 的局部变换 ``X_k(q)``。"""
    num_links = fixed_transforms.shape[0]
    jtype = joint_map_type.tolist()
    if direct_joints:
        jidx = list(range(num_links))
        scale = [1.0] * num_links
        joint_offset_map = torch.tensor([1.0, 0.0] * num_links, dtype=q.dtype, device=q.device)
        joint_map = torch.arange(num_links, dtype=torch.long, device=q.device)
    else:
        jidx = joint_map.tolist()
        scale = joint_offset_map.view(num_links, 2)[:, 0].tolist()
    movable = [all_movable or (jtype[k] != -1 and jidx[k] >= 0) for k in range(num_links)]
    movable_t = torch.tensor(movable, dtype=torch.bool, device=q.device)
    rot, pos, _ = local_rotation_translation(
        q, fixed_transforms, joint_map_type, joint_map, joint_offset_map, movable_t
    )
    return _Tree(
        order=chain_schedule(level_starts, level_links, link_map),
        parents=link_map.tolist(),
        joint=[jidx[k] if movable[k] else -1 for k in range(num_links)],
        s_idx=[s_index(jtype[k]) if movable[k] else -1 for k in range(num_links)],
        scale=scale,
        movable=movable,
        x=motion_transform(rot, pos),
        rot=rot,
        pos=pos,
        inertia=spatial_inertia(link_masses_com, link_inertias),
    )


def _scatter_joint(
    batch: int, num_dof: int, entries: list[tuple[int, torch.Tensor]], like: torch.Tensor
) -> torch.Tensor:
    """把 ``(关节列, (B,) 值)`` 列表累加成 ``(B, num_dof)``（非原地，可微）。"""
    out = torch.zeros(batch, num_dof, dtype=like.dtype, device=like.device)
    if not entries:
        return out
    idx = torch.tensor([j for j, _ in entries], dtype=torch.long, device=like.device)
    vals = torch.stack([v for _, v in entries], dim=1)
    return out.index_add(1, idx, vals)


def _mv(mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """``(B, 6, 6) @ (B, 6) -> (B, 6)``。"""
    return (mat @ vec.unsqueeze(-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# RNEA
# ---------------------------------------------------------------------------


def _project_external_forces(
    f_ext: torch.Tensor,
    tree: _Tree,
    external_force_link_map: torch.Tensor | None,
    external_force_starts: torch.Tensor | None,
    external_force_links: torch.Tensor | None,
    external_force_transforms: torch.Tensor | None,
    num_original_links: int,
    project: bool,
) -> torch.Tensor:
    """把公开的 ``f_ext (B, num_original_links, 6)`` 投影成保留体上的 ``(B, L, 6)``。"""
    batch = f_ext.shape[0]
    num_links = len(tree.parents)
    if not project:
        return f_ext.reshape(batch, num_links, 6)
    f_ext = f_ext.reshape(batch, num_original_links, 6)
    link_map = external_force_link_map.tolist()
    starts = external_force_starts.tolist()
    fixed_links = external_force_links.tolist()
    transforms = external_force_transforms.reshape(-1, 12).to(f_ext.dtype)
    projected = []
    for k in range(num_links):
        total = f_ext[:, link_map[k]]
        for idx in range(starts[k], starts[k + 1]):
            fixed = fixed_links[idx]
            x_fixed = motion_transform(transforms[fixed, :9].view(3, 3), transforms[fixed, 9:])
            total = total + f_ext[:, fixed] @ x_fixed  # X^T f
        projected.append(total)
    return torch.stack(projected, dim=1)


def rnea_forward_core(
    q: torch.Tensor,
    qd: torch.Tensor,
    qdd: torch.Tensor,
    gravity: torch.Tensor,
    tree: _Tree,
    f_ext_links: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """可微的 RNEA 主干：返回 ``tau (B, D)`` 与 ``v, a, f (B, L, 6)``。"""
    batch = q.shape[0]
    num_links = len(tree.parents)
    gravity = gravity.to(q.dtype)
    v: list[torch.Tensor | None] = [None] * num_links
    a: list[torch.Tensor | None] = [None] * num_links
    for k in tree.order:
        x_k = tree.x[:, k]
        if tree.is_root(k):
            v_k = torch.zeros(batch, 6, dtype=q.dtype, device=q.device)
            a_k = x_k @ gravity
        else:
            v_k = _mv(x_k, v[tree.parents[k]])
            a_k = _mv(x_k, a[tree.parents[k]])
        if tree.movable[k]:
            e = tree.unit(k, q)
            j = tree.joint[k]
            s_qd = e * (tree.scale[k] * qd[:, j])[:, None]
            v_k = v_k + s_qd
            a_k = a_k + e * (tree.scale[k] * qdd[:, j])[:, None]
            a_k = a_k + _mv(crm(v_k), s_qd)
        v[k] = v_k
        a[k] = a_k
    v_all = torch.stack(v, dim=1)
    a_all = torch.stack(a, dim=1)

    inertia = tree.inertia[None].to(q.dtype)
    i_v = inertia @ v_all.unsqueeze(-1)
    f_body = (inertia @ a_all.unsqueeze(-1) + crf(v_all) @ i_v).squeeze(-1)
    if f_ext_links is not None:
        f_body = f_body - f_ext_links
    f: list[torch.Tensor] = list(f_body.unbind(1))

    entries: list[tuple[int, torch.Tensor]] = []
    for k in reversed(tree.order):
        f_k = f[k]
        if tree.movable[k]:
            entries.append((tree.joint[k], tree.scale[k] * f_k[:, tree.s_idx[k]]))
        if not tree.is_root(k):
            p = tree.parents[k]
            f[p] = f[p] + _mv(tree.x[:, k].transpose(-1, -2), f_k)
    tau = _scatter_joint(batch, q.shape[1], entries, q)
    return tau, v_all, a_all, torch.stack(f, dim=1)


def launch_rnea_forward(
    tau: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    qdd: torch.Tensor,
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    chain_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    gravity: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    forward_cache: torch.Tensor,
    batch_size: int,
    num_links: int,
    num_dof: int,
    n_levels: int,
    threads_per_batch: int = 1,
    all_movable: bool = False,
    direct_joints: bool = False,
    external_force_link_map: torch.Tensor | None = None,
    external_force_starts: torch.Tensor | None = None,
    external_force_links: torch.Tensor | None = None,
    external_force_transforms: torch.Tensor | None = None,
    num_original_links: int | None = None,
    project_external_forces: bool = False,
    f_ext: torch.Tensor | None = None,
    save_for_backward: bool = True,
) -> None:
    """RNEA 前向：``tau = RNEA(q, qd, qdd, f_ext)`` 原地写入 ``tau``；可选写 ``forward_cache``。

    ``threads_per_batch`` 只决定 ``forward_cache`` 的 stride（1 -> 20，否则 32 并附带 ``R, p``），
    不影响数值。``chain_map`` 与 ``n_levels`` 由 ``level_starts/level_links`` 蕴含，这里不用。
    """
    if _use_ascend_ac(q, num_links, num_dof):
        from cannrobo.ascend_ac.dynamics import rnea_forward_ascend_ac

        rnea_forward_ascend_ac(
            tau,
            q,
            qd,
            qdd,
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            gravity,
            level_starts,
            level_links,
            forward_cache,
            batch_size,
            num_links,
            num_dof,
            threads_per_batch,
            all_movable,
            direct_joints,
            external_force_link_map,
            external_force_starts,
            external_force_links,
            external_force_transforms,
            num_original_links,
            project_external_forces,
            f_ext,
            save_for_backward,
        )
        return

    if _use_pypto(q):
        from cannrobo.pypto.dynamics import rnea_forward_pypto

        rnea_forward_pypto(
            tau,
            q,
            qd,
            qdd,
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            gravity,
            level_starts,
            level_links,
            forward_cache,
            batch_size,
            num_links,
            num_dof,
            threads_per_batch,
            all_movable,
            direct_joints,
            external_force_link_map,
            external_force_starts,
            external_force_links,
            external_force_transforms,
            num_original_links,
            project_external_forces,
            f_ext,
            save_for_backward,
        )
        return

    q2 = q.reshape(batch_size, num_dof)
    qd2 = qd.reshape(batch_size, num_dof)
    qdd2 = qdd.reshape(batch_size, num_dof)
    tree = _build_tree(
        q2,
        fixed_transforms,
        link_masses_com,
        link_inertias,
        joint_map_type,
        joint_map,
        link_map,
        joint_offset_map,
        level_starts,
        level_links,
        all_movable,
        direct_joints,
    )
    f_ext_links = None
    if f_ext is not None:
        f_ext_links = _project_external_forces(
            f_ext,
            tree,
            external_force_link_map,
            external_force_starts,
            external_force_links,
            external_force_transforms,
            num_links if num_original_links is None else num_original_links,
            project_external_forces,
        )
    with torch.no_grad():
        tau_out, v, a, f = rnea_forward_core(q2, qd2, qdd2, gravity, tree, f_ext_links)
        tau.reshape(batch_size, num_dof).copy_(tau_out)
        if save_for_backward:
            stride = _CACHE_STRIDE_WITH_TRANSFORMS if threads_per_batch > 1 else _CACHE_STRIDE
            cache = forward_cache.reshape(batch_size, num_links, stride)
            cache[:, :, 0:6].copy_(v)
            cache[:, :, 6:12].copy_(a)
            cache[:, :, 12:18].copy_(f)
            cache[:, :, 18:20].zero_()
            if threads_per_batch > 1:
                cache[:, :, 20:29].copy_(tree.rot.reshape(batch_size, num_links, 9))
                cache[:, :, 29:32].copy_(tree.pos)


def launch_rnea_backward(
    grad_q: torch.Tensor,
    grad_qd: torch.Tensor,
    grad_qdd: torch.Tensor,
    grad_tau: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    chain_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    gravity: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    forward_cache: torch.Tensor,
    batch_size: int,
    num_links: int,
    num_dof: int,
    n_levels: int,
    threads_per_batch: int = 1,
    all_movable: bool = False,
    direct_joints: bool = False,
    external_force_link_map: torch.Tensor | None = None,
    external_force_owners: torch.Tensor | None = None,
    external_force_transforms: torch.Tensor | None = None,
    num_original_links: int | None = None,
    project_external_forces: bool = False,
    grad_f_ext: torch.Tensor | None = None,
) -> None:
    """RNEA 反向（VJP）：由 ``grad_tau`` 得 ``grad_q/grad_qd/grad_qdd``（先清零再累加）。

    ``v, a, f`` 从 ``forward_cache`` 读取；``R, p`` 一律由 ``q`` 重算（与缓存值相同）。
    ``grad_f_ext`` 不为 None 时写入 ``-f̄``（按 ``external_force_owners`` 散射回原 link）。
    """
    with torch.no_grad():
        q2 = q.reshape(batch_size, num_dof)
        qd2 = qd.reshape(batch_size, num_dof)
        gt = grad_tau.reshape(batch_size, num_dof)
        tree = _build_tree(
            q2,
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            level_starts,
            level_links,
            all_movable,
            direct_joints,
        )
        stride = _CACHE_STRIDE_WITH_TRANSFORMS if threads_per_batch > 1 else _CACHE_STRIDE
        cache = forward_cache.reshape(batch_size, num_links, stride)
        v = cache[:, :, 0:6]
        a = cache[:, :, 6:12]
        f = cache[:, :, 12:18]
        gravity = gravity.to(q2.dtype)
        inertia = tree.inertia.to(q2.dtype)

        gq = grad_q.reshape(batch_size, num_dof)
        gqd = grad_qd.reshape(batch_size, num_dof)
        gqdd = grad_qdd.reshape(batch_size, num_dof)
        gq.zero_()
        gqd.zero_()
        gqdd.zero_()

        # Pass 1（根到叶）：τ = S^T f 与 f_p += X^T f 的伴随 -> f̄。
        fbar: list[torch.Tensor | None] = [None] * num_links
        for k in tree.order:
            fbar_k = torch.zeros(batch_size, 6, dtype=q2.dtype, device=q2.device)
            if tree.movable[k]:
                e = tree.unit(k, q2)
                fbar_k = fbar_k + e * (tree.scale[k] * gt[:, tree.joint[k]])[:, None]
            if not tree.is_root(k):
                x_k = tree.x[:, k]
                x_fbar_p = _mv(x_k, fbar[tree.parents[k]])
                fbar_k = fbar_k + x_fbar_p
                if tree.movable[k]:
                    crf_s_f = _mv(crf(e).expand(batch_size, 6, 6), f[:, k])
                    gq[:, tree.joint[k]] += tree.scale[k] * (x_fbar_p * crf_s_f).sum(-1)
            fbar[k] = fbar_k
        fbar_all = torch.stack(fbar, dim=1)

        if grad_f_ext is not None:
            n_orig = num_links if num_original_links is None else num_original_links
            g_ext = grad_f_ext.reshape(batch_size, n_orig, 6)
            if project_external_forces:
                owners = external_force_owners.tolist()
                link_map_ext = external_force_link_map.tolist()
                transforms = external_force_transforms.reshape(-1, 12).to(q2.dtype)
                for orig in range(n_orig):
                    owner = owners[orig]
                    if owner < 0:
                        g_ext[:, orig].zero_()
                    elif orig == link_map_ext[owner]:
                        g_ext[:, orig].copy_(-fbar_all[:, owner])
                    else:
                        x_o = motion_transform(
                            transforms[orig, :9].view(3, 3), transforms[orig, 9:]
                        )
                        g_ext[:, orig].copy_(-(fbar_all[:, owner] @ x_o.transpose(-1, -2)))
            else:
                g_ext.copy_(-fbar_all)

        # Pass 2（叶到根）：f = I a + crf(v) I v、a = X a_p + S q̈ + crm(v) S q̇、v = X v_p + S q̇ 的伴随。
        abar: list[torch.Tensor] = [
            torch.zeros(batch_size, 6, dtype=q2.dtype, device=q2.device) for _ in range(num_links)
        ]
        vbar: list[torch.Tensor] = [torch.zeros_like(t) for t in abar]
        for k in reversed(tree.order):
            i_k = inertia[k]
            v_k = v[:, k]
            fbar_k = fbar[k]
            abar_k = abar[k] + fbar_k @ i_k  # I 对称：I f̄ = f̄ I
            i_v = v_k @ i_k
            vbar_k = vbar[k] - _mv(crf(fbar_k), i_v) - _mv(crm(v_k), fbar_k) @ i_k
            x_k = tree.x[:, k]
            if tree.movable[k]:
                j = tree.joint[k]
                s = tree.s_idx[k]
                m = tree.scale[k]
                e = tree.unit(k, q2)
                qd_k = m * qd2[:, j]
                gqdd[:, j] += m * abar_k[:, s]
                gqd[:, j] -= m * _mv(crf(v_k), abar_k)[:, s]
                vbar_k = vbar_k + _mv(crf(e * qd_k[:, None]), abar_k)
                crm_s = crm(e).expand(batch_size, 6, 6)
                if tree.is_root(k):
                    x_a_p = x_k @ gravity
                else:
                    x_a_p = _mv(x_k, a[:, tree.parents[k]])
                gq[:, j] -= m * (abar_k * _mv(crm_s, x_a_p)).sum(-1)
                gqd[:, j] += m * vbar_k[:, s]
                if not tree.is_root(k):
                    x_v_p = _mv(x_k, v[:, tree.parents[k]])
                    gq[:, j] -= m * (vbar_k * _mv(crm_s, x_v_p)).sum(-1)
            if not tree.is_root(k):
                p = tree.parents[k]
                x_t = x_k.transpose(-1, -2)
                abar[p] = abar[p] + _mv(x_t, abar_k)
                vbar[p] = vbar[p] + _mv(x_t, vbar_k)


# ---------------------------------------------------------------------------
# CRBA
# ---------------------------------------------------------------------------


def _composite_inertias(tree: _Tree, dtype: torch.dtype, batch: int) -> list[torch.Tensor]:
    """叶到根累积复合惯量 ``I^c_p += X_k^T I^c_k X_k``，返回每个 link 的 ``(B, 6, 6)``。"""
    composite = [tree.inertia[k].to(dtype).expand(batch, 6, 6) for k in range(len(tree.parents))]
    for k in reversed(tree.order):
        if tree.is_root(k):
            continue
        x_k = tree.x[:, k]
        p = tree.parents[k]
        composite[p] = composite[p] + x_k.transpose(-1, -2) @ composite[k] @ x_k
    return composite


def crba_forward_core(q: torch.Tensor, tree: _Tree, num_dof: int) -> torch.Tensor:
    """可微的 CRBA 主干：返回 ``M (B, D, D)``。"""
    batch = q.shape[0]
    composite = _composite_inertias(tree, q.dtype, batch)
    entries: list[tuple[int, torch.Tensor]] = []
    for i, movable in enumerate(tree.movable):
        if not movable:
            continue
        j = tree.joint[i]
        force = tree.scale[i] * composite[i][:, :, tree.s_idx[i]]
        entries.append((j * num_dof + j, tree.scale[i] * force[:, tree.s_idx[i]]))
        cur = i
        while not tree.is_root(cur):
            force = _mv(tree.x[:, cur].transpose(-1, -2), force)
            cur = tree.parents[cur]
            if not tree.movable[cur]:
                continue
            jp = tree.joint[cur]
            contrib = tree.scale[cur] * force[:, tree.s_idx[cur]]
            if jp == j:
                entries.append((j * num_dof + j, 2.0 * contrib))
            else:
                entries.append((j * num_dof + jp, contrib))
                entries.append((jp * num_dof + j, contrib))
    return _scatter_joint(batch, num_dof * num_dof, entries, q).view(batch, num_dof, num_dof)


def launch_crba_forward(
    mass_matrix: torch.Tensor,
    q: torch.Tensor,
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    batch_size: int,
    num_links: int,
    num_dof: int,
    n_levels: int,
    threads_per_batch: int,
    all_movable: bool = False,
    direct_joints: bool = False,
) -> None:
    """CRBA：关节空间质量矩阵 ``M(q)`` 原地写入 ``mass_matrix (B, D, D)``。"""
    q2 = q.reshape(batch_size, num_dof)
    tree = _build_tree(
        q2,
        fixed_transforms,
        link_masses_com,
        link_inertias,
        joint_map_type,
        joint_map,
        link_map,
        joint_offset_map,
        level_starts,
        level_links,
        all_movable,
        direct_joints,
    )
    with torch.no_grad():
        mass_matrix.reshape(batch_size, num_dof, num_dof).copy_(
            crba_forward_core(q2, tree, num_dof)
        )


def launch_crba_backward(
    grad_q: torch.Tensor,
    grad_mass_matrix: torch.Tensor,
    q: torch.Tensor,
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    chain_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    batch_size: int,
    num_links: int,
    num_dof: int,
    n_levels: int,
    threads_per_batch: int,
    all_movable: bool = False,
    direct_joints: bool = False,
) -> None:
    """CRBA 的一阶位置 VJP：``grad_q = (dM/dq)^T · grad_mass_matrix``，原地写入（先清零）。

    允许非对称的 ``grad_mass_matrix``：每个物理贡献的权重取上三角与下三角之和
    （对角贡献取一次，mimic 两端同列时取两倍），与上游 ``crba_mass_weight`` 一致。
    """
    with torch.no_grad():
        q2 = q.reshape(batch_size, num_dof)
        g_m = grad_mass_matrix.reshape(batch_size, num_dof, num_dof)
        tree = _build_tree(
            q2,
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            level_starts,
            level_links,
            all_movable,
            direct_joints,
        )
        composite = _composite_inertias(tree, q2.dtype, batch_size)
        gq = grad_q.reshape(batch_size, num_dof)
        gq.zero_()

        def weight(row_link: int, cur: int) -> torch.Tensor:
            if not tree.movable[cur]:
                return torch.zeros(batch_size, dtype=q2.dtype, device=q2.device)
            jr, jc = tree.joint[row_link], tree.joint[cur]
            if cur == row_link:
                return g_m[:, jr, jr]
            if jc == jr:
                return 2.0 * g_m[:, jr, jr]
            return g_m[:, jr, jc] + g_m[:, jc, jr]

        # 逆转质量矩阵提取：沿每个可动 link 的父链回放力的传播，得到复合惯量伴随。
        adjoint = [
            torch.zeros(batch_size, 6, 6, dtype=q2.dtype, device=q2.device)
            for _ in range(num_links)
        ]
        for r, movable in enumerate(tree.movable):
            if not movable:
                continue
            s_r = tree.s_idx[r]
            path_links = [r]
            path_forces = [tree.scale[r] * composite[r][:, :, s_r]]
            cur = r
            while not tree.is_root(cur):
                path_forces.append(_mv(tree.x[:, cur].transpose(-1, -2), path_forces[-1]))
                cur = tree.parents[cur]
                path_links.append(cur)
            root = path_links[-1]
            force_adjoint = torch.zeros(batch_size, 6, dtype=q2.dtype, device=q2.device)
            if tree.movable[root]:
                force_adjoint[:, tree.s_idx[root]] = weight(r, root) * tree.scale[root]
            for idx in range(len(path_links) - 2, -1, -1):
                child = path_links[idx]
                child_adjoint = _mv(tree.x[:, child], force_adjoint)
                if tree.movable[child]:
                    e = tree.unit(child, q2)
                    crf_s_force = _mv(crf(e).expand(batch_size, 6, 6), path_forces[idx])
                    gq[:, tree.joint[child]] += tree.scale[child] * (
                        child_adjoint * crf_s_force
                    ).sum(-1)
                    child_adjoint = child_adjoint.clone()
                    child_adjoint[:, tree.s_idx[child]] += weight(r, child) * tree.scale[child]
                force_adjoint = child_adjoint
            adjoint[r] = adjoint[r].clone()
            adjoint[r][:, :, s_r] += tree.scale[r] * force_adjoint

        # 根到叶逆转 I^c_p += X^T I^c_k X：Ī^c_k += X Ī^c_p X^T，并取对 q 的导数。
        for k in tree.order:
            if tree.is_root(k):
                continue
            x_k = tree.x[:, k]
            p = tree.parents[k]
            child_force_adjoint = x_k @ adjoint[p]  # 列 c：X · Ī^c_p[:, c]
            if tree.movable[k]:
                e = tree.unit(k, q2)
                child_force = composite[k] @ x_k  # 列 c：I^c_k X e_c
                pos_grad = (child_force_adjoint * (crf(e) @ child_force)).sum((-1, -2))
                motion_adjoint = composite[k].transpose(-1, -2) @ child_force_adjoint
                pos_grad = pos_grad - (motion_adjoint * (crm(e) @ x_k)).sum((-1, -2))
                gq[:, tree.joint[k]] += tree.scale[k] * pos_grad
            adjoint[k] = adjoint[k] + child_force_adjoint @ x_k.transpose(-1, -2)
