# SPDX-License-Identifier: Apache-2.0
"""Wave C Python launchers and CPU/PyTorch references for native CANN Ascend C kernels."""

from __future__ import annotations

import ctypes
import math

import torch

def _keep_ptr(t: torch.Tensor, keep: list[torch.Tensor], dtype: torch.dtype | None = None) -> int:
    """Keep converted/contiguous tensor alive across ctypes launch (prevents NPUGraph dangling ptrs)."""
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype)
    if not t.is_contiguous():
        t = t.contiguous()
    keep.append(t)
    return t.data_ptr()

from .compiler import compile_bundled_ascendc, npu_stream_ptr

_BOUND_LIBS: dict[str, ctypes.CDLL | None] = {}


def _get_bound_lib(filename: str, binder) -> ctypes.CDLL | None:
    if filename in _BOUND_LIBS:
        return _BOUND_LIBS[filename]
    lib = compile_bundled_ascendc(filename)
    if lib is not None:
        binder(lib)
    _BOUND_LIBS[filename] = lib
    return lib


def _bind_wrench_fk_lib(lib: ctypes.CDLL) -> None:
    lib.call_g1_link_wrench_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 13 + [ctypes.c_int32] * 9
    )
    lib.call_g1_link_wrench_ac.restype = ctypes.c_int64

    lib.call_g1_fk_forward_soa_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 12 + [ctypes.c_int32] * 7
    )
    lib.call_g1_fk_forward_soa_ac.restype = ctypes.c_int64

    lib.call_g1_pose_soa_to_aos_t4_ac.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.call_g1_pose_soa_to_aos_t4_ac.restype = ctypes.c_int64


def _bind_h4_bmask_lib(lib: ctypes.CDLL) -> None:
    lib.call_g1_h4_precompute_rad_ac.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.call_g1_h4_precompute_rad_ac.restype = ctypes.c_int64

    lib.call_g1_h4_pack_bmask_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 7 + [ctypes.c_int32] * 6
    )
    lib.call_g1_h4_pack_bmask_ac.restype = ctypes.c_int64


def _bind_k4_k5b_k14a_lib(lib: ctypes.CDLL) -> None:
    lib.call_k4_lbfgs_chomp_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 18
        + [ctypes.c_float]
        + [ctypes.c_int32] * 8
    )
    lib.call_k4_lbfgs_chomp_ac.restype = ctypes.c_int64

    lib.call_k5b_cat_sum_bh_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 7 + [ctypes.c_int32] * 8
    )
    lib.call_k5b_cat_sum_bh_ac.restype = ctypes.c_int64

    lib.call_k14a_octree_prune_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 5 + [ctypes.c_int32] * 4
    )
    lib.call_k14a_octree_prune_ac.restype = ctypes.c_int64


def _bind_hotpath_k9_k13_lib(lib: ctypes.CDLL) -> None:
    lib.call_k9_shortlist_build_cand_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 15 + [ctypes.c_int32] * 3
    )
    lib.call_k9_shortlist_build_cand_ac.restype = ctypes.c_int64

    lib.call_k9_shortlist_score_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 5 + [ctypes.c_int32] * 3
    )
    lib.call_k9_shortlist_score_ac.restype = ctypes.c_int64

    lib.call_k10_exact_obb_min_dist_soa_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 5 + [ctypes.c_int32] * 3
    )
    lib.call_k10_exact_obb_min_dist_soa_ac.restype = ctypes.c_int64

    lib.call_k10_exact_obb_min_dist_soa_2stage_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 6 + [ctypes.c_int32] * 3
    )
    lib.call_k10_exact_obb_min_dist_soa_2stage_ac.restype = ctypes.c_int64

    lib.call_k12_ik_rank_gather_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 5
        + [ctypes.c_float] * 3
        + [ctypes.c_uint64] * 17
        + [ctypes.c_int32] * 9
    )
    lib.call_k12_ik_rank_gather_ac.restype = ctypes.c_int64

    lib.call_k13a_init_fit_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 15 + [ctypes.c_int32] * 5
    )
    lib.call_k13a_init_fit_ac.restype = ctypes.c_int64

    lib.call_k13b_timeopt_status_copy_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 15
        + [ctypes.c_float] * 3
        + [ctypes.c_int32] * 2
    )
    lib.call_k13b_timeopt_status_copy_ac.restype = ctypes.c_int64

    lib.call_k13c_val_masks_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 13 + [ctypes.c_int32] * 20
    )
    lib.call_k13c_val_masks_ac.restype = ctypes.c_int64


# =============================================================================
# 1. PR #5: Link-Reduced Sphere Wrench, Forward Kinematics, Pose Unpack
# =============================================================================
def launch_g1_link_wrench_ac(
    sph_sbh: torch.Tensor,
    g0_sbh: torch.Tensor,
    s0: torch.Tensor,
    g1_sbh: torch.Tensor,
    s1: torch.Tensor,
    sp_ia: torch.Tensor,
    sp_ib: torch.Tensor,
    sp_g: torch.Tensor,
    sp_sc: torch.Tensor,
    l_start: torch.Tensor,
    l_end: torch.Tensor,
    l_sp_idx: torch.Tensor,
    w_link: torch.Tensor,
    *,
    has_g0: bool = True,
    has_g1: bool = False,
    has_sp: bool = False,
    s0_mode: int = 0,
    s1_mode: int = 0,
    sp_mode: int = 0,
) -> bool:
    """Run native Ascend C OPT 4 link-reduced sphere wrench kernel."""
    s_tot, n_tot = int(sph_sbh.shape[1]), int(sph_sbh.shape[2])
    n_links = int(l_start.numel())
    if sph_sbh.device.type != "npu" or sph_sbh.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_wrench_fk_ac.cpp", _bind_wrench_fk_lib)
    if lib is None:
        return False
    n_blks = (n_tot + 255) // 256
    blocks = min(56, max(1, n_links * n_blks))
    lib.call_g1_link_wrench_ac(
        blocks,
        npu_stream_ptr(sph_sbh.device),
        _keep_ptr(sph_sbh, _keep),
        _keep_ptr(g0_sbh, _keep),
        _keep_ptr(s0, _keep),
        _keep_ptr(g1_sbh, _keep),
        _keep_ptr(s1, _keep),
        _keep_ptr(sp_ia, _keep, torch.int32),
        _keep_ptr(sp_ib, _keep, torch.int32),
        _keep_ptr(sp_g, _keep),
        _keep_ptr(sp_sc, _keep),
        _keep_ptr(l_start, _keep, torch.int32),
        _keep_ptr(l_end, _keep, torch.int32),
        _keep_ptr(l_sp_idx, _keep, torch.int32),
        w_link.data_ptr(),
        n_tot,
        s_tot,
        n_links,
        1 if has_g0 else 0,
        1 if has_g1 else 0,
        1 if has_sp else 0,
        int(s0_mode),
        int(s1_mode),
        int(sp_mode),
    )
    return True


def ref_g1_link_wrench(
    sph_sbh: torch.Tensor,
    g0_sbh: torch.Tensor,
    s0: torch.Tensor,
    g1_sbh: torch.Tensor,
    s1: torch.Tensor,
    sp_ia: torch.Tensor,
    sp_ib: torch.Tensor,
    sp_g: torch.Tensor,
    sp_sc: torch.Tensor,
    l_start: torch.Tensor,
    l_end: torch.Tensor,
    l_sp_idx: torch.Tensor,
    w_link: torch.Tensor,
    *,
    has_g0: bool = True,
    has_g1: bool = False,
    has_sp: bool = False,
    s0_mode: int = 0,
    s1_mode: int = 0,
    sp_mode: int = 0,
) -> None:
    """Exact PyTorch FP32 reference for ``launch_g1_link_wrench_ac``."""
    n_links = int(l_start.numel())
    n_tot = int(sph_sbh.shape[2])
    dev = sph_sbh.device
    sg = sp_g * sp_sc[None, :] if (has_sp and sp_mode == 1) else sp_g
    w_link.zero_()
    for lk in range(n_links):
        s_lo, s_hi = int(l_start[lk].item()), int(l_end[lk].item())
        afx = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        afy = torch.zeros_like(afx)
        afz = torch.zeros_like(afx)
        amx = torch.zeros_like(afx)
        amy = torch.zeros_like(afx)
        amz = torch.zeros_like(afx)
        for k_sp in range(s_lo, s_hi):
            s = int(l_sp_idx[k_sp].item())
            sx, sy, sz = sph_sbh[0, s], sph_sbh[1, s], sph_sbh[2, s]
            if has_g0:
                fx, fy, fz = g0_sbh[0, s].clone(), g0_sbh[1, s].clone(), g0_sbh[2, s].clone()
                if s0_mode == 1:
                    fx, fy, fz = fx * s0, fy * s0, fz * s0
                elif s0_mode == 2:
                    sc = s0[s]
                    fx, fy, fz = fx * sc, fy * sc, fz * sc
            else:
                fx = torch.zeros_like(afx)
                fy = torch.zeros_like(afx)
                fz = torch.zeros_like(afx)
            if has_g1:
                fx1, fy1, fz1 = g1_sbh[0, s], g1_sbh[1, s], g1_sbh[2, s]
                if s1_mode == 1:
                    fx1, fy1, fz1 = fx1 * s1, fy1 * s1, fz1 * s1
                elif s1_mode == 2:
                    sc = s1[s]
                    fx1, fy1, fz1 = fx1 * sc, fy1 * sc, fz1 * sc
                fx, fy, fz = fx + fx1, fy + fy1, fz + fz1
            if has_sp:
                ma = sp_ia == s
                mb = sp_ib == s
                fx = torch.where(ma, fx + sg[0], torch.where(mb, fx - sg[0], fx))
                fy = torch.where(ma, fy + sg[1], torch.where(mb, fy - sg[1], fy))
                fz = torch.where(ma, fz + sg[2], torch.where(mb, fz - sg[2], fz))
            afx = afx + fx
            afy = afy + fy
            afz = afz + fz
            amx = amx + (sy * fz - sz * fy)
            amy = amy + (sz * fx - sx * fz)
            amz = amz + (sx * fy - sy * fx)
        w_link[lk, 0].copy_(afx)
        w_link[lk, 1].copy_(afy)
        w_link[lk, 2].copy_(afz)
        w_link[lk, 3].copy_(amx)
        w_link[lk, 4].copy_(amy)
        w_link[lk, 5].copy_(amz)


def launch_g1_fk_forward_soa_ac(
    q_soa: torch.Tensor,
    parents: torch.Tensor,
    kinds: torch.Tensor,
    joints: torch.Tensor,
    fixed_mat: torch.Tensor,
    offset: torch.Tensor,
    tool_links: torch.Tensor,
    sph_link: torch.Tensor,
    sph_local: torch.Tensor,
    out_t_soa: torch.Tensor,
    out_pose_soa: torch.Tensor,
    out_sph_sbh: torch.Tensor,
    *,
    write_t: bool = True,
    write_sph: bool = True,
) -> bool:
    """Run native Ascend C SoA forward kinematics + tool poses + spheres kernel."""
    dof, n_tot = int(q_soa.shape[0]), int(q_soa.shape[1])
    n_links = int(parents.numel())
    t_tool = int(tool_links.numel())
    n_sph = int(sph_link.numel()) if write_sph else 0
    if (
        q_soa.device.type != "npu"
        or q_soa.dtype != torch.float32
        or n_links > 80
        or dof > 64
    ):
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_wrench_fk_ac.cpp", _bind_wrench_fk_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (n_tot + 31) // 32))
    lib.call_g1_fk_forward_soa_ac(
        blocks,
        npu_stream_ptr(q_soa.device),
        _keep_ptr(q_soa, _keep),
        _keep_ptr(parents, _keep, torch.int32),
        _keep_ptr(kinds, _keep, torch.int32),
        _keep_ptr(joints, _keep, torch.int32),
        _keep_ptr(fixed_mat, _keep),
        _keep_ptr(offset, _keep),
        _keep_ptr(tool_links, _keep, torch.int32),
        _keep_ptr(sph_link, _keep, torch.int32),
        _keep_ptr(sph_local, _keep),
        out_t_soa.data_ptr(),
        out_pose_soa.data_ptr(),
        out_sph_sbh.data_ptr(),
        n_tot,
        n_links,
        dof,
        t_tool,
        n_sph,
        1 if write_t else 0,
        1 if write_sph else 0,
    )
    return True


def ref_g1_fk_forward_soa(
    q_soa: torch.Tensor,
    parents: torch.Tensor,
    kinds: torch.Tensor,
    joints: torch.Tensor,
    fixed_mat: torch.Tensor,
    offset: torch.Tensor,
    tool_links: torch.Tensor,
    sph_link: torch.Tensor,
    sph_local: torch.Tensor,
    out_t_soa: torch.Tensor,
    out_pose_soa: torch.Tensor,
    out_sph_sbh: torch.Tensor,
    *,
    write_t: bool = True,
    write_sph: bool = True,
) -> None:
    """Exact PyTorch FP32 reference for ``launch_g1_fk_forward_soa_ac``."""
    n_tot = int(q_soa.shape[1])
    n_links = int(parents.numel())
    mats = torch.zeros((n_links, n_tot, 3, 4), dtype=torch.float32, device=q_soa.device)
    fm = fixed_mat.reshape(n_links, 3, 4)
    for i in range(n_links):
        p = int(parents[i].item())
        knd = int(kinds[i].item())
        jnt = int(joints[i].item())
        if i == 0 or p < 0 or p == i:
            a = fm[i][None, :, :].expand(n_tot, 3, 4).clone()
        else:
            pm = mats[p]
            a = torch.empty((n_tot, 3, 4), dtype=torch.float32, device=q_soa.device)
            a[:, :, :3] = pm[:, :, :3] @ fm[i, :, :3]
            a[:, :, 3] = (pm[:, :, :3] @ fm[i, :, 3:4]).squeeze(-1) + pm[:, :, 3]
        if knd >= 0 and jnt >= 0:
            ang = offset[i, 0] * q_soa[jnt] + offset[i, 1]
            if knd < 3:
                a[:, :, 3] = a[:, :, 3] + a[:, :, knd] * ang[:, None]
            else:
                sv, cv = torch.sin(ang), torch.cos(ang)
                a0, a1, a2 = a[:, :, 0].clone(), a[:, :, 1].clone(), a[:, :, 2].clone()
                if knd == 3:
                    a[:, :, 1] = a1 * cv[:, None] + a2 * sv[:, None]
                    a[:, :, 2] = a2 * cv[:, None] - a1 * sv[:, None]
                elif knd == 4:
                    a[:, :, 0] = a0 * cv[:, None] - a2 * sv[:, None]
                    a[:, :, 2] = a0 * sv[:, None] + a2 * cv[:, None]
                else:
                    a[:, :, 0] = a0 * cv[:, None] + a1 * sv[:, None]
                    a[:, :, 1] = a1 * cv[:, None] - a0 * sv[:, None]
        mats[i] = a

    if write_t:
        for i in range(n_links):
            for r in range(3):
                for c in range(4):
                    out_t_soa[(r * n_links + i) * 4 + c].copy_(mats[i, :, r, c])

    for ti in range(int(tool_links.numel())):
        lid = int(tool_links[ti].item())
        m = mats[lid]
        m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
        m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
        m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
        c1 = (m22 < 0.0) & (m00 > m11)
        c2 = (m22 < 0.0) & (~c1)
        c3 = (~(m22 < 0.0)) & (m00 < -m11)
        nv1 = 1.0 + m00 - m11 - m22
        nv2 = 1.0 - m00 + m11 - m22
        nv3 = 1.0 - m00 - m11 + m22
        nv4 = 1.0 + m00 + m11 + m22
        qw = torch.where(c1, m21 - m12, torch.where(c2, m02 - m20, torch.where(c3, m10 - m01, nv4)))
        qx = torch.where(c1, nv1, torch.where(c2, m01 + m10, torch.where(c3, m02 + m20, m21 - m12)))
        qy = torch.where(c1, m01 + m10, torch.where(c2, nv2, torch.where(c3, m12 + m21, m02 - m20)))
        qz = torch.where(c1, m02 + m20, torch.where(c2, m12 + m21, torch.where(c3, nv3, m10 - m01)))
        inv_n = torch.rsqrt((qw * qw + qx * qx + qy * qy + qz * qz).clamp(min=1e-24))
        inv_n = torch.where(qw < 0.0, -inv_n, inv_n)
        pb = ti * 7
        out_pose_soa[pb + 0].copy_(m[:, 0, 3])
        out_pose_soa[pb + 1].copy_(m[:, 1, 3])
        out_pose_soa[pb + 2].copy_(m[:, 2, 3])
        out_pose_soa[pb + 3].copy_(qw * inv_n)
        out_pose_soa[pb + 4].copy_(qx * inv_n)
        out_pose_soa[pb + 5].copy_(qy * inv_n)
        out_pose_soa[pb + 6].copy_(qz * inv_n)

    if write_sph:
        for s in range(int(sph_link.numel())):
            lid = int(sph_link[s].item())
            m = mats[lid]
            loc = sph_local[s]
            pos = (m[:, :, :3] @ loc.unsqueeze(-1)).squeeze(-1) + m[:, :, 3]
            out_sph_sbh[0, s].copy_(pos[:, 0])
            out_sph_sbh[1, s].copy_(pos[:, 1])
            out_sph_sbh[2, s].copy_(pos[:, 2])


def launch_g1_pose_soa_to_aos_t4_ac(
    pose_soa: torch.Tensor,
    tpos: torch.Tensor,
    tquat: torch.Tensor,
    *,
    t_tool: int = 4,
) -> bool:
    """Run native Ascend C SoA->AoS tool pose unpack kernel."""
    n_tot = int(pose_soa.shape[1])
    if pose_soa.device.type != "npu" or pose_soa.dtype != torch.float32 or t_tool > 16:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_wrench_fk_ac.cpp", _bind_wrench_fk_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (n_tot + 63) // 64))
    lib.call_g1_pose_soa_to_aos_t4_ac(
        blocks,
        npu_stream_ptr(pose_soa.device),
        _keep_ptr(pose_soa, _keep),
        tpos.data_ptr(),
        tquat.data_ptr(),
        n_tot,
        int(t_tool),
    )
    return True


# =============================================================================
# 2. PR #5: H4 Precompute Rad + Pack & Group-AABB Bitmask Broadphase
# =============================================================================
def launch_g1_h4_precompute_rad_ac(
    radii: torch.Tensor,
    padding: torch.Tensor,
    ids: torch.Tensor,
    rad_out: torch.Tensor,
) -> bool:
    """Run native Ascend C H4 precompute_rad kernel."""
    if radii.device.type != "npu" or radii.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_h4_bmask_ac.cpp", _bind_h4_bmask_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (int(rad_out.numel()) + 127) // 128))
    lib.call_g1_h4_precompute_rad_ac(
        blocks,
        npu_stream_ptr(radii.device),
        _keep_ptr(radii, _keep),
        _keep_ptr(padding, _keep),
        _keep_ptr(ids, _keep, torch.int32),
        rad_out.data_ptr(),
        int(radii.numel()),
        int(rad_out.numel()),
    )
    return True


def launch_g1_h4_pack_bmask_ac(
    xyz_sbh: torch.Tensor,
    rad_g16: torch.Tensor,
    ids: torch.Tensor,
    pair_meta: torch.Tensor,
    packed: torch.Tensor,
    bmask: torch.Tensor,
    hit_cnt: torch.Tensor,
    *,
    n_groups: int,
    nw: int,
    nw_al: int,
) -> bool:
    """Run native Ascend C H4 Direct-SoA pack + group-AABB bitmask broadphase."""
    s_tot, n_tot = int(xyz_sbh.shape[1]), int(xyz_sbh.shape[2])
    n_gp = int(pair_meta.numel())
    if xyz_sbh.device.type != "npu" or xyz_sbh.dtype != torch.float32 or n_groups > 64 or n_gp > 2048:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_h4_bmask_ac.cpp", _bind_h4_bmask_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (n_tot + 1) // 2))
    lib.call_g1_h4_pack_bmask_ac(
        blocks,
        npu_stream_ptr(xyz_sbh.device),
        _keep_ptr(xyz_sbh, _keep),
        _keep_ptr(rad_g16, _keep),
        _keep_ptr(ids, _keep, torch.int32),
        _keep_ptr(pair_meta, _keep, torch.int32),
        packed.data_ptr(),
        bmask.data_ptr(),
        hit_cnt.data_ptr(),
        n_tot,
        s_tot,
        int(n_groups),
        n_gp,
        int(nw),
        int(nw_al),
    )
    return True


def ref_g1_h4_pack_bmask(
    xyz_sbh: torch.Tensor,
    rad_g16: torch.Tensor,
    ids: torch.Tensor,
    pair_meta: torch.Tensor,
    packed: torch.Tensor,
    bmask: torch.Tensor,
    hit_cnt: torch.Tensor,
    *,
    n_groups: int,
    nw: int,
    nw_al: int,
) -> None:
    """Exact PyTorch reference for ``launch_g1_h4_pack_bmask_ac``."""
    del nw_al
    s_tot, n_tot = int(xyz_sbh.shape[1]), int(xyz_sbh.shape[2])
    g16 = n_groups * 16
    ids_i = ids[:g16].long()
    valid_id = (ids_i >= 0) & (ids_i < s_tot)
    safe_id = ids_i.clamp(0, s_tot - 1)
    # xyz_sbh [3, S, N] -> [N, 3, G16]
    gathered = xyz_sbh[:, safe_id, :].permute(2, 0, 1)
    gathered = torch.where(valid_id[None, None, :], gathered, torch.zeros_like(gathered))
    packed[:n_tot].copy_(gathered)

    gr = rad_g16[:g16]
    vg = (gr >= 0.0).reshape(1, n_groups, 16)
    px = gathered[:, 0].reshape(n_tot, n_groups, 16)
    py = gathered[:, 1].reshape(n_tot, n_groups, 16)
    pz = gathered[:, 2].reshape(n_tot, n_groups, 16)
    r3 = gr.reshape(1, n_groups, 16)
    xl = torch.where(vg, px - r3, torch.full_like(px, 1.0e30)).min(dim=2).values
    xh = torch.where(vg, px + r3, torch.full_like(px, -1.0e30)).max(dim=2).values
    yl = torch.where(vg, py - r3, torch.full_like(py, 1.0e30)).min(dim=2).values
    yh = torch.where(vg, py + r3, torch.full_like(py, -1.0e30)).max(dim=2).values
    zl = torch.where(vg, pz - r3, torch.full_like(pz, 1.0e30)).min(dim=2).values
    zh = torch.where(vg, pz + r3, torch.full_like(pz, -1.0e30)).max(dim=2).values

    ga = ((pair_meta >> 6) & 63).long()
    gb = (pair_meta & 63).long()
    ov = (
        (xh[:, ga] >= xl[:, gb]) & (xl[:, ga] <= xh[:, gb])
        & (yh[:, ga] >= yl[:, gb]) & (yl[:, ga] <= yh[:, gb])
        & (zh[:, ga] >= zl[:, gb]) & (zl[:, ga] <= zh[:, gb])
    )
    bmask.zero_()
    hit_cnt[:n_tot].copy_(ov.sum(dim=1).to(torch.int32))
    n_gp = int(pair_meta.numel())
    for w in range(nw):
        p0 = w * 32
        p1 = min(p0 + 32, n_gp)
        bits = (1 << torch.arange(p1 - p0, device=xyz_sbh.device, dtype=torch.int64))[None, :]
        word = (ov[:, p0:p1].to(torch.int64) * bits).sum(dim=1)
        bmask[:n_tot, w].copy_(word.to(torch.int32))


# =============================================================================
# 3. PR #4: K4 CHOMP L-BFGS, K5b Fused cat_sum, K14a Octree Prune
# =============================================================================
def launch_k4_lbfgs_chomp_ac(
    q: torch.Tensor,
    grad: torch.Tensor,
    x0: torch.Tensor,
    g0: torch.Tensor,
    s_buf: torch.Tensor,
    y_buf: torch.Tensor,
    rho_buf: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    curv: torch.Tensor,
    ls_stat: torch.Tensor,
    k_inv: torch.Tensor,
    k_sm: torch.Tensor,
    direction: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
    step_max: torch.Tensor,
    cand: torch.Tensor,
    eps: float,
    *,
    k_knots: int,
    j_dof: int,
    scale_step: bool = True,
    geometric: bool = False,
    scalar_limit: bool = False,
) -> bool:
    """Run native Ascend C K4 1-kernel CHOMP-metric L-BFGS."""
    b = int(q.shape[0])
    m = int(s_buf.shape[0])
    m_ls = int(scales.numel())
    if q.device.type != "npu" or q.dtype != torch.float32 or k_knots * j_dof > 512 or m > 32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_lbfgs_k4_k5b_ac.cpp", _bind_k4_k5b_k14a_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_k4_lbfgs_chomp_ac(
        blocks,
        npu_stream_ptr(q.device),
        q.data_ptr(),
        grad.data_ptr(),
        x0.data_ptr(),
        g0.data_ptr(),
        s_buf.data_ptr(),
        y_buf.data_ptr(),
        rho_buf.data_ptr(),
        head.data_ptr(),
        count.data_ptr(),
        curv.data_ptr(),
        ls_stat.data_ptr(),
        _keep_ptr(k_inv, _keep),
        _keep_ptr(k_sm, _keep),
        direction.data_ptr(),
        scales.data_ptr(),
        beta.data_ptr(),
        step_max.data_ptr(),
        cand.data_ptr(),
        float(eps),
        b,
        m,
        int(k_knots),
        int(j_dof),
        m_ls,
        1 if scale_step else 0,
        1 if geometric else 0,
        1 if scalar_limit else 0,
    )
    return True


def ref_k4_lbfgs_chomp(
    q: torch.Tensor,
    grad: torch.Tensor,
    x0: torch.Tensor,
    g0: torch.Tensor,
    s_buf: torch.Tensor,
    y_buf: torch.Tensor,
    rho_buf: torch.Tensor,
    head: torch.Tensor,
    count: torch.Tensor,
    curv: torch.Tensor,
    ls_stat: torch.Tensor,
    k_inv: torch.Tensor,
    k_sm: torch.Tensor,
    direction: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
    step_max: torch.Tensor,
    cand: torch.Tensor,
    eps: float,
    *,
    k_knots: int,
    j_dof: int,
    scale_step: bool = True,
    geometric: bool = False,
    scalar_limit: bool = False,
) -> None:
    """Exact PyTorch reference for ``launch_k4_lbfgs_chomp_ac``."""
    b_tot = int(q.shape[0])
    m = int(s_buf.shape[0])
    m_ls = int(scales.numel())
    for b in range(b_tot):
        if int(ls_stat[b].item()) == 5:
            new_dir = direction[b].clone()
        else:
            qb, gb = q[b], grad[b]
            s_new, y_new = qb - x0[b], gb - g0[b]
            sy = float((s_new * y_new).sum().item())
            sy_ok = math.isfinite(sy) and abs(sy) < 1.0e38 and sy > 0.0
            recip = (1.0 / sy) if sy_ok else 0.0
            commit = int(curv[b].item()) != 0 and sy_ok and math.isfinite(recip) and recip > 0.0
            hd, cnt = int(head[b].item()), int(count[b].item())
            slot = hd if (0 <= hd < m) else 0
            if commit:
                s_buf[slot, b].copy_(s_new)
                y_buf[slot, b].copy_(y_new)
                rho_buf[slot, b] = recip
            x0[b].copy_(qb)
            g0[b].copy_(gb)
            c_inc = 1 if commit else 0
            new_head = (hd + c_inc) % m
            new_count = min(cnt + c_inc, m)
            head[b] = new_head
            count[b] = new_count
            r = gb.clone()
            alphas = [0.0] * new_count
            for k in range(new_count):
                logical = (new_head - 1 - k + m) % m
                sk, yk = s_buf[logical, b], y_buf[logical, b]
                rk = float(rho_buf[logical, b].item())
                ak = rk * float((sk * r).sum().item())
                alphas[k] = ak
                r = r - ak * yk
            r_prec = (k_inv @ r.reshape(k_knots, j_dof)).reshape(-1)
            if new_count > 0:
                l0 = (new_head - 1 + m) % m
                s0, y0 = s_buf[l0, b], y_buf[l0, b]
                rho0 = float(rho_buf[l0, b].item())
                y0_prec = (k_inv @ y0.reshape(k_knots, j_dof)).reshape(-1)
                yky = float((y0 * y0_prec).sum().item())
                if geometric:
                    s0_sm = (k_sm @ s0.reshape(k_knots, j_dof)).reshape(-1)
                    sks = float((s0 * s0_sm).sum().item())
                    ratio = (sks / yky) if yky > 0.0 else -1.0
                    gamma_raw = math.sqrt(ratio) if ratio > 0.0 else -1.0
                else:
                    denom = rho0 * yky
                    gamma_raw = (1.0 / denom) if denom > 0.0 else -1.0
                gamma = gamma_raw if (math.isfinite(gamma_raw) and gamma_raw > 0.0) else eps
            else:
                gamma = eps
            r = r_prec * gamma
            for k in range(new_count - 1, -1, -1):
                logical = (new_head - 1 - k + m) % m
                sk, yk = s_buf[logical, b], y_buf[logical, b]
                rk = float(rho_buf[logical, b].item())
                corr = alphas[k] - rk * float((yk * r).sum().item())
                r = r + corr * sk
            if scale_step:
                smax = step_max[0] if scalar_limit else step_max
                max_r = max(float((r.abs() / smax).max().item()), 1.0)
                r = r / max_r
            new_dir = -r
            direction[b].copy_(new_dir)
        bv = float(beta[b].item())
        for j in range(m_ls):
            cand[b, j].copy_(q[b] + (bv * float(scales[j].item())) * new_dir)


def launch_k5b_cat_sum_bh_ac(tensors: list[torch.Tensor], out: torch.Tensor) -> bool:
    """Run native Ascend C K5b fused cat_sum kernel for 2..6 tensors."""
    nt = len(tensors)
    if not (1 <= nt <= 6) or tensors[0].device.type != "npu" or tensors[0].dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_lbfgs_k4_k5b_ac.cpp", _bind_k4_k5b_k14a_lib)
    if lib is None:
        return False
    b = int(tensors[0].shape[0])
    ptrs = [_keep_ptr(tensors[i], _keep) if i < nt else _keep_ptr(tensors[0], _keep) for i in range(6)]
    ns = [int(tensors[i].numel() // b) if i < nt else 0 for i in range(6)]
    blocks = min(56, max(1, b))
    lib.call_k5b_cat_sum_bh_ac(blocks, npu_stream_ptr(tensors[0].device), *ptrs, out.data_ptr(), b, nt, *ns)
    return True


def launch_k14a_octree_prune_ac(
    sph_xyz: torch.Tensor,
    radii: torch.Tensor,
    smask: torch.Tensor,
    full_layer32: torch.Tensor,
    out_prune: torch.Tensor,
    *,
    b: int,
    h: int,
    s: int,
    use_mask: bool = True,
) -> bool:
    """Run native Ascend C K14a packed 32^3 bitmask octree pre-pruner."""
    if sph_xyz.device.type != "npu" or sph_xyz.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_lbfgs_k4_k5b_ac.cpp", _bind_k4_k5b_k14a_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_k14a_octree_prune_ac(
        blocks,
        npu_stream_ptr(sph_xyz.device),
        _keep_ptr(sph_xyz, _keep),
        _keep_ptr(radii, _keep),
        _keep_ptr(smask, _keep, torch.int32),
        _keep_ptr(full_layer32, _keep, torch.int32),
        out_prune.data_ptr(),
        int(b),
        int(h),
        int(s),
        1 if use_mask else 0,
    )
    return True


# =============================================================================
# 4. PR #4: K9, K10, K12, K13a, K13b, K13c
# =============================================================================
def launch_k9_shortlist_build_cand_ac(
    qs: torch.Tensor,
    ik_g: torch.Tensor,
    gidx: torch.Tensor,
    t_sched: torch.Tensor,
    r_alpha: torch.Tensor,
    rbell: torch.Tensor,
    qret: torch.Tensor,
    sin1: torch.Tensor,
    w1: torch.Tensor,
    sin2: torch.Tensor,
    w2: torch.Tensor,
    qmin: torch.Tensor,
    qmax: torch.Tensor,
    out_q: torch.Tensor,
    out_plen: torch.Tensor,
) -> bool:
    """Run native Ascend C K9 shortlist candidate builder + exact path length."""
    b, h, d = int(out_q.shape[0]), int(out_q.shape[1]), int(out_q.shape[2])
    if qs.device.type != "npu" or qs.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (b + 3) // 4))
    lib.call_k9_shortlist_build_cand_ac(
        blocks,
        npu_stream_ptr(qs.device),
        _keep_ptr(qs, _keep),
        _keep_ptr(ik_g, _keep),
        _keep_ptr(gidx, _keep, torch.int32),
        _keep_ptr(t_sched, _keep),
        _keep_ptr(r_alpha, _keep),
        _keep_ptr(rbell, _keep),
        _keep_ptr(qret, _keep),
        _keep_ptr(sin1, _keep),
        _keep_ptr(w1, _keep),
        _keep_ptr(sin2, _keep),
        _keep_ptr(w2, _keep),
        _keep_ptr(qmin, _keep),
        _keep_ptr(qmax, _keep),
        out_q.data_ptr(),
        out_plen.data_ptr(),
        b,
        h,
        d,
    )
    return True


def launch_k9_shortlist_score_ac(
    sc: torch.Tensor,
    scg: torch.Tensor,
    sf: torch.Tensor,
    plen: torch.Tensor,
    out_smg: torch.Tensor,
    *,
    has_sf: bool = True,
) -> bool:
    """Run native Ascend C K9 shortlist scoring kernel."""
    b, h = int(sc.shape[0]), int(sc.shape[1])
    if sc.device.type != "npu" or sc.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (b + 3) // 4))
    lib.call_k9_shortlist_score_ac(
        blocks,
        npu_stream_ptr(sc.device),
        _keep_ptr(sc, _keep),
        _keep_ptr(scg, _keep),
        _keep_ptr(sf, _keep),
        _keep_ptr(plen, _keep),
        out_smg.data_ptr(),
        b,
        h,
        1 if has_sf else 0,
    )
    return True


def launch_k10_exact_obb_min_dist_soa_ac(
    sph_xyz: torch.Tensor,
    radii: torch.Tensor,
    pack: torch.Tensor,
    count: torch.Tensor,
    out_b: torch.Tensor,
    *,
    obb_sb: torch.Tensor | None = None,
) -> bool:
    """Run native Ascend C K10 Lipschitz certifier SoA exact OBB min-dist."""
    s_tot, b_tot = int(sph_xyz.shape[1]), int(sph_xyz.shape[2])
    o_max = int(pack.reshape(-1, 24).shape[0])
    if sph_xyz.device.type != "npu" or sph_xyz.dtype != torch.float32 or o_max > 256:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    if obb_sb is not None and obb_sb.numel() >= s_tot * b_tot and obb_sb.dtype == torch.float32:
        blocks = min(56, max(1, s_tot * ((b_tot + 255) // 256)))
        lib.call_k10_exact_obb_min_dist_soa_2stage_ac(
            blocks,
            npu_stream_ptr(sph_xyz.device),
            _keep_ptr(sph_xyz, _keep),
            _keep_ptr(radii, _keep),
            _keep_ptr(pack, _keep),
            _keep_ptr(count, _keep, torch.int32),
            obb_sb.data_ptr(),
            out_b.data_ptr(),
            b_tot,
            s_tot,
            o_max,
        )
        return True
    blocks = min(56, max(1, (b_tot + 127) // 128))
    lib.call_k10_exact_obb_min_dist_soa_ac(
        blocks,
        npu_stream_ptr(sph_xyz.device),
        _keep_ptr(sph_xyz, _keep),
        _keep_ptr(radii, _keep),
        _keep_ptr(pack, _keep),
        _keep_ptr(count, _keep, torch.int32),
        out_b.data_ptr(),
        b_tot,
        s_tot,
        o_max,
    )
    return True


def launch_k12_ik_rank_gather_ac(
    conv: torch.Tensor,
    feas: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
    m2: torch.Tensor,
    w0: float,
    w1: float,
    w2: float,
    q: torch.Tensor,
    tpos: torch.Tensor,
    tquat: torch.Tensor,
    com: torch.Tensor,
    perr: torch.Tensor,
    rerr: torch.Tensor,
    gidx: torch.Tensor,
    out_idx: torch.Tensor,
    out_q: torch.Tensor,
    out_succ: torch.Tensor,
    out_feas: torch.Tensor,
    out_tpos: torch.Tensor,
    out_tquat: torch.Tensor,
    out_com: torch.Tensor,
    out_perr: torch.Tensor,
    out_rerr: torch.Tensor,
    out_gidx: torch.Tensor,
    *,
    req_conv: bool = True,
    has_m1: bool = True,
    has_m2: bool = False,
    has_perr: bool = True,
    has_rerr: bool = True,
    has_gidx: bool = True,
) -> bool:
    """Run native Ascend C K12 1-kernel fused Seed IK rank + top-K gather."""
    n_seeds, d = int(q.shape[0]), int(q.shape[1])
    r_ret = int(out_idx.numel())
    if q.device.type != "npu" or q.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    lib.call_k12_ik_rank_gather_ac(
        1,
        npu_stream_ptr(q.device),
        _keep_ptr(conv, _keep, torch.uint8),
        _keep_ptr(feas, _keep, torch.uint8),
        _keep_ptr(m0, _keep),
        _keep_ptr(m1, _keep),
        _keep_ptr(m2, _keep),
        float(w0),
        float(w1),
        float(w2),
        _keep_ptr(q, _keep),
        _keep_ptr(tpos, _keep),
        _keep_ptr(tquat, _keep),
        _keep_ptr(com, _keep),
        _keep_ptr(perr, _keep),
        _keep_ptr(rerr, _keep),
        _keep_ptr(gidx, _keep, torch.int32),
        out_idx.data_ptr(),
        out_q.data_ptr(),
        out_succ.data_ptr(),
        out_feas.data_ptr(),
        out_tpos.data_ptr(),
        out_tquat.data_ptr(),
        out_com.data_ptr(),
        out_perr.data_ptr(),
        out_rerr.data_ptr(),
        out_gidx.data_ptr(),
        n_seeds,
        r_ret,
        d,
        1 if req_conv else 0,
        1 if has_m1 else 0,
        1 if has_m2 else 0,
        1 if has_perr else 0,
        1 if has_rerr else 0,
        1 if has_gidx else 0,
    )
    return True


def launch_k13a_init_fit_ac(
    mm: torch.Tensor,
    sp: torch.Tensor,
    sv: torch.Tensor,
    sa: torch.Tensor,
    sj: torch.Tensor,
    gp: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    c4: torch.Tensor,
    arc: torch.Tensor,
    bnd: torch.Tensor,
    knots: torch.Tensor,
    res: torch.Tensor,
) -> bool:
    """Run native Ascend C K13a fused fast_initialize_fit_kernel."""
    b, f_dim, d = int(mm.shape[0]), int(mm.shape[1]), int(mm.shape[2])
    k_tot = int(knots.shape[1])
    h = int(arc.shape[1])
    if mm.device.type != "npu" or mm.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (b + 1) // 2))
    lib.call_k13a_init_fit_ac(
        blocks,
        npu_stream_ptr(mm.device),
        _keep_ptr(mm, _keep),
        _keep_ptr(sp, _keep),
        _keep_ptr(sv, _keep),
        _keep_ptr(sa, _keep),
        _keep_ptr(sj, _keep),
        _keep_ptr(gp, _keep),
        _keep_ptr(c0, _keep),
        _keep_ptr(c1, _keep),
        _keep_ptr(c2, _keep),
        _keep_ptr(c3, _keep),
        _keep_ptr(c4, _keep),
        _keep_ptr(arc, _keep),
        _keep_ptr(bnd, _keep),
        knots.data_ptr(),
        res.data_ptr(),
        b,
        f_dim,
        k_tot,
        h,
        d,
    )
    return True


def launch_k13b_timeopt_status_copy_ac(
    val_i8: torch.Tensor,
    hi: torch.Tensor,
    lo: torch.Tensor,
    init_u8: torch.Tensor,
    ival_u8: torch.Tensor,
    num_u8: torch.Tensor,
    stat_u8: torch.Tensor,
    unif: torch.Tensor,
    timing: torch.Tensor,
    out_succ_u8: torch.Tensor,
    out_succ_i8: torch.Tensor,
    out_status: torch.Tensor,
    out_num_u8: torch.Tensor,
    out_unif: torch.Tensor,
    out_timing: torch.Tensor,
    *,
    hi_thr: float,
    lo_thr: float,
    inf_val: float = float("inf"),
) -> bool:
    """Run native Ascend C K13b fused TimeOpt finish status + timing copy."""
    b = int(hi.numel())
    nt_elem = int(timing.numel())
    if hi.device.type != "npu" or hi.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (nt_elem + 127) // 128))
    lib.call_k13b_timeopt_status_copy_ac(
        blocks,
        npu_stream_ptr(hi.device),
        _keep_ptr(val_i8, _keep, torch.int8),
        _keep_ptr(hi, _keep),
        _keep_ptr(lo, _keep),
        _keep_ptr(init_u8, _keep, torch.uint8),
        _keep_ptr(ival_u8, _keep, torch.uint8),
        _keep_ptr(num_u8, _keep, torch.uint8),
        _keep_ptr(stat_u8, _keep, torch.uint8),
        _keep_ptr(unif, _keep),
        _keep_ptr(timing, _keep),
        out_succ_u8.data_ptr(),
        out_succ_i8.data_ptr(),
        out_status.data_ptr(),
        out_num_u8.data_ptr(),
        out_unif.data_ptr(),
        out_timing.data_ptr(),
        float(hi_thr),
        float(lo_thr),
        float(inf_val),
        b,
        nt_elem,
    )
    return True


def launch_k13c_val_masks_ac(
    cost_tensors: list[torch.Tensor],
    buckets: list[int],
    dyn: torch.Tensor,
    tppv: torch.Tensor,
    out_path: torch.Tensor,
    out_coll: torch.Tensor,
    out_dyn: torch.Tensor,
    *,
    has_dyn: bool = True,
    has_tppv: bool = False,
) -> bool:
    """Run native Ascend C K13c fused trajectory validation masks."""
    if not cost_tensors or cost_tensors[0].device.type != "npu" or cost_tensors[0].dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_hotpath_k9_k13_ac.cpp", _bind_hotpath_k9_k13_lib)
    if lib is None:
        return False
    b = int(cost_tensors[0].shape[0])
    nt = min(len(cost_tensors), 8)
    ptrs = [_keep_ptr(cost_tensors[i], _keep) if i < nt else _keep_ptr(cost_tensors[0], _keep) for i in range(8)]
    ns = [int(cost_tensors[i].numel() // b) if i < nt else 0 for i in range(8)]
    bs = [int(buckets[i]) if i < nt else -1 for i in range(8)]
    n_tppv = int(tppv.numel() // b) if has_tppv else 0
    blocks = min(56, max(1, (b + 3) // 4))
    lib.call_k13c_val_masks_ac(
        blocks,
        npu_stream_ptr(cost_tensors[0].device),
        *ptrs,
        _keep_ptr(dyn, _keep, torch.uint8),
        _keep_ptr(tppv, _keep, torch.uint8),
        out_path.data_ptr(),
        out_coll.data_ptr(),
        out_dyn.data_ptr(),
        b,
        *ns,
        *bs,
        1 if has_dyn else 0,
        1 if has_tppv else 0,
        n_tppv,
    )
    return True
