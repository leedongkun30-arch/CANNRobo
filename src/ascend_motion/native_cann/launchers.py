# SPDX-License-Identifier: Apache-2.0
"""Python launchers and CPU/PyTorch references for native CANN Ascend C kernels.

Each ``launch_*_ac`` function compiles (cached) and invokes the corresponding
``bisheng`` Ascend C shared library on the active NPU stream (100% compatible with
``torch.npu.NPUGraph`` capture). Matching ``ref_*`` functions provide exact FP32
reference semantics for CPU fallback and parity verification.
"""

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


def _bind_lbfgs_lib(lib: ctypes.CDLL) -> None:
    lib.call_lbfgs_fused1_dyn_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 16
        + [ctypes.c_float]
        + [ctypes.c_int32] * 6
    )
    lib.call_lbfgs_fused1_dyn_ac.restype = ctypes.c_int64

    lib.call_k5c_wolfe_update_best_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 25
        + [ctypes.c_float] * 4
        + [ctypes.c_int32] * 7
    )
    lib.call_k5c_wolfe_update_best_ac.restype = ctypes.c_int64


def _bind_chol_selfcoll_lib(lib: ctypes.CDLL) -> None:
    lib.call_k7_chol_ac.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.call_k7_chol_ac.restype = ctypes.c_int64

    lib.call_k8_self_min_dist_soa_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 6
        + [ctypes.c_int32] * 3
    )
    lib.call_k8_self_min_dist_soa_ac.restype = ctypes.c_int64


def _bind_bspline_timeopt_lib(lib: ctypes.CDLL) -> None:
    lib.call_k5a_bspline_pack_ctrl_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 18
        + [ctypes.c_int32] * 5
    )
    lib.call_k5a_bspline_pack_ctrl_ac.restype = ctypes.c_int64

    lib.call_k11_required_dt_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 8
        + [ctypes.c_float]
        + [ctypes.c_int32] * 4
    )
    lib.call_k11_required_dt_ac.restype = ctypes.c_int64

    lib.call_k14b_tool_pose_conv_err_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 7
        + [ctypes.c_int32] * 3
    )
    lib.call_k14b_tool_pose_conv_err_ac.restype = ctypes.c_int64

    lib.call_k14c_l2_dist_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 9
        + [ctypes.c_int32] * 4
    )
    lib.call_k14c_l2_dist_ac.restype = ctypes.c_int64

    lib.call_k14d_sc_binary_ac.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
    ]
    lib.call_k14d_sc_binary_ac.restype = ctypes.c_int64


def _bind_pose_h1_lib(lib: ctypes.CDLL) -> None:
    lib.call_g1_pose_h1_fused1d_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 16
        + [ctypes.c_int32] * 3
    )
    lib.call_g1_pose_h1_fused1d_ac.restype = ctypes.c_int64


def _bind_s23_lib(lib: ctypes.CDLL) -> None:
    lib.call_g1_s23_opt40_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 17
        + [ctypes.c_int32] * 10
    )
    lib.call_g1_s23_opt40_ac.restype = ctypes.c_int64


def _bind_cuboid_hoist_lib(lib: ctypes.CDLL) -> None:
    lib.call_g1_cuboid_static_hoist_ac.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 11
        + [ctypes.c_int32] * 10
    )
    lib.call_g1_cuboid_static_hoist_ac.restype = ctypes.c_int64


# =============================================================================
# 1. Dynamic L-BFGS Fused1 (OPT 15)
# =============================================================================
def launch_lbfgs_fused1_dyn_ac(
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
    direction: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
    step_max: torch.Tensor,
    cand: torch.Tensor,
    eps: float,
    *,
    scale_step: bool = True,
    geometric: bool = False,
) -> bool:
    """Run native Ascend C dynamic L-BFGS fused1 kernel; returns False if unavailable."""
    b, d = int(q.shape[0]), int(q.shape[1])
    m = int(s_buf.shape[0])
    m_ls = int(scales.numel())
    if (
        q.device.type != "npu"
        or q.dtype != torch.float32
        or d > 512
        or m > 32
        or m_ls > 16
        or head.dtype != torch.int32
        or count.dtype != torch.int32
        or curv.dtype != torch.int32
        or ls_stat.dtype != torch.int32
    ):
        return False
    lib = _get_bound_lib("kopt_lbfgs_ac.cpp", _bind_lbfgs_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_lbfgs_fused1_dyn_ac(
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
        direction.data_ptr(),
        scales.data_ptr(),
        beta.data_ptr(),
        step_max.data_ptr(),
        cand.data_ptr(),
        float(eps),
        b,
        m,
        d,
        m_ls,
        1 if scale_step else 0,
        1 if geometric else 0,
    )
    return True


def ref_lbfgs_fused1_dyn(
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
    direction: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
    step_max: torch.Tensor,
    cand: torch.Tensor,
    eps: float,
    *,
    scale_step: bool = True,
    geometric: bool = False,
) -> None:
    """Exact PyTorch reference for ``launch_lbfgs_fused1_dyn_ac``."""
    b_tot, _ = q.shape
    m = int(s_buf.shape[0])
    m_ls = int(scales.numel())
    for b in range(b_tot):
        if int(ls_stat[b].item()) == 5:
            new_dir = direction[b].clone()
        else:
            qb = q[b]
            gb = grad[b]
            s_new = qb - x0[b]
            y_new = gb - g0[b]
            sy = float((s_new * y_new).sum().item())
            sy_ok = math.isfinite(sy) and abs(sy) < 1.0e38 and sy > 0.0
            recip = (1.0 / sy) if sy_ok else 0.0
            commit = (
                int(curv[b].item()) != 0
                and sy_ok
                and math.isfinite(recip)
                and abs(recip) < 1.0e38
                and recip > 0.0
            )
            hd = int(head[b].item())
            cnt = int(count[b].item())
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

            if new_count == 0:
                r = gb * eps
            else:
                r = gb.clone()
                alphas = [0.0] * new_count
                for k in range(new_count):
                    logical = (new_head - 1 - k + m) % m
                    sk = s_buf[logical, b]
                    yk = y_buf[logical, b]
                    rk = float(rho_buf[logical, b].item())
                    ak = rk * float((sk * r).sum().item())
                    alphas[k] = ak
                    r = r - ak * yk
                l0 = (new_head - 1 + m) % m
                s0 = s_buf[l0, b]
                y0 = y_buf[l0, b]
                rho0 = float(rho_buf[l0, b].item())
                yy = float((y0 * y0).sum().item())
                if geometric:
                    ss = float((s0 * s0).sum().item())
                    ratio = (ss / yy) if yy > 0.0 else -1.0
                    gamma_raw = math.sqrt(ratio) if ratio > 0.0 else -1.0
                else:
                    denom = rho0 * yy
                    gamma_raw = (1.0 / denom) if denom > 0.0 else -1.0
                gamma = (
                    gamma_raw
                    if (math.isfinite(gamma_raw) and abs(gamma_raw) < 1.0e38 and gamma_raw > 0.0)
                    else eps
                )
                r = r * gamma
                for k in range(new_count - 1, -1, -1):
                    logical = (new_head - 1 - k + m) % m
                    sk = s_buf[logical, b]
                    yk = y_buf[logical, b]
                    rk = float(rho_buf[logical, b].item())
                    corr = alphas[k] - rk * float((yk * r).sum().item())
                    r = r + corr * sk
            if scale_step:
                max_r = max(float((r.abs() / step_max).max().item()), 1.0)
                r = r / max_r
            new_dir = -r
            direction[b].copy_(new_dir)
        bv = float(beta[b].item())
        for j in range(m_ls):
            cand[b, j].copy_(q[b] + (bv * float(scales[j].item())) * new_dir)


# =============================================================================
# 2. K5c: Fused Wolfe Line Search + Update Best
# =============================================================================
def launch_k5c_wolfe_update_best_ac(
    x_set: torch.Tensor,
    costs: torch.Tensor,
    g_x: torch.Tensor,
    step: torch.Tensor,
    base_x: torch.Tensor,
    base_c: torch.Tensor,
    base_g: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
    sel_x: torch.Tensor,
    sel_c: torch.Tensor,
    sel_g: torch.Tensor,
    sel_idx: torch.Tensor,
    exp_x: torch.Tensor,
    exp_c: torch.Tensor,
    exp_g: torch.Tensor,
    exp_idx: torch.Tensor,
    out_loc: torch.Tensor,
    out_st: torch.Tensor,
    out_cv: torch.Tensor,
    best_c: torch.Tensor,
    best_q: torch.Tensor,
    cur_it: torch.Tensor,
    best_it: torch.Tensor,
    conv: torch.Tensor,
    *,
    c1: float,
    c2: float,
    delta_th: float,
    rel_th: float,
    conv_iter: int,
    mode: int = 0,
    backtrack: bool = True,
    fuse_post: bool = True,
) -> bool:
    """Run native Ascend C K5c Wolfe + update_best kernel."""
    b, d = int(step.shape[0]), int(step.shape[1])
    m_ls = int(scales.numel())
    if (
        step.device.type != "npu"
        or step.dtype != torch.float32
        or d > 512
        or m_ls > 16
        or cur_it.dtype != torch.int32
        or best_it.dtype != torch.int32
    ):
        return False
    lib = _get_bound_lib("kopt_lbfgs_ac.cpp", _bind_lbfgs_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_k5c_wolfe_update_best_ac(
        blocks,
        npu_stream_ptr(step.device),
        x_set.data_ptr(),
        costs.data_ptr(),
        g_x.data_ptr(),
        step.data_ptr(),
        base_x.data_ptr(),
        base_c.data_ptr(),
        base_g.data_ptr(),
        scales.data_ptr(),
        beta.data_ptr(),
        sel_x.data_ptr(),
        sel_c.data_ptr(),
        sel_g.data_ptr(),
        sel_idx.data_ptr(),
        exp_x.data_ptr(),
        exp_c.data_ptr(),
        exp_g.data_ptr(),
        exp_idx.data_ptr(),
        out_loc.data_ptr(),
        out_st.data_ptr(),
        out_cv.data_ptr(),
        best_c.data_ptr(),
        best_q.data_ptr(),
        cur_it.data_ptr(),
        best_it.data_ptr(),
        conv.data_ptr(),
        float(c1),
        float(c2),
        float(delta_th),
        float(rel_th),
        int(conv_iter),
        b,
        m_ls,
        d,
        int(mode),
        1 if backtrack else 0,
        1 if fuse_post else 0,
    )
    return True


def ref_k5c_wolfe_update_best(
    x_set: torch.Tensor,
    costs: torch.Tensor,
    g_x: torch.Tensor,
    step: torch.Tensor,
    base_x: torch.Tensor,
    base_c: torch.Tensor,
    base_g: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
    sel_x: torch.Tensor,
    sel_c: torch.Tensor,
    sel_g: torch.Tensor,
    sel_idx: torch.Tensor,
    exp_x: torch.Tensor,
    exp_c: torch.Tensor,
    exp_g: torch.Tensor,
    exp_idx: torch.Tensor,
    out_loc: torch.Tensor,
    out_st: torch.Tensor,
    out_cv: torch.Tensor,
    best_c: torch.Tensor,
    best_q: torch.Tensor,
    cur_it: torch.Tensor,
    best_it: torch.Tensor,
    conv: torch.Tensor,
    *,
    c1: float,
    c2: float,
    delta_th: float,
    rel_th: float,
    conv_iter: int,
    mode: int = 0,
    backtrack: bool = True,
    fuse_post: bool = True,
) -> None:
    """Exact PyTorch reference for ``launch_k5c_wolfe_update_best_ac``."""
    b_tot = int(step.shape[0])
    m_ls = int(scales.numel())
    for b in range(b_tot):
        st = step[b]
        bx = base_x[b]
        bc = float(base_c[b].item())
        bg = base_g[b]
        g_step = float((bg * st).sum().item())
        g_step_fin = math.isfinite(g_step) and abs(g_step) < 1.0e38
        beta_b = float(beta[b].item()) if backtrack else 1.0

        best_sw, wolfe_j, has_w = -1.0, 0, False
        best_sa, arm_j, has_a = -1.0, 0, False
        for j in range(m_ls):
            cj = float(costs[b, j].item())
            scj = float(scales[j].item())
            g_full = float((g_x[b, j] * st).sum().item())
            arm_sc = (beta_b * scj) if backtrack else scj
            arm = cj <= (bc + c1 * arm_sc * g_step)
            if backtrack:
                arm = (
                    arm
                    and math.isfinite(cj)
                    and abs(cj) < 1.0e38
                    and math.isfinite(g_full)
                    and abs(g_full) < 1.0e38
                    and g_step_fin
                    and g_step < 0.0
                    and cj < bc
                )
            w2 = (g_full >= c2 * g_step) if mode in (0, 2) else (abs(g_full) <= c2 * abs(g_step))
            wf = arm and w2
            sw = scj if wf else 0.0
            sa = scj if arm else 0.0
            if sw > best_sw:
                best_sw, wolfe_j = sw, j
            if wf:
                has_w = True
            if sa > best_sa:
                best_sa, arm_j = sa, j
            if arm:
                has_a = True

        fb_j = 1 if m_ls > 1 else 0
        if mode == 1:
            exp_j, choose_exp, status = wolfe_j, has_w, (1 if has_w else 0)
        elif backtrack or mode == 0:
            exp_j = wolfe_j if has_w else arm_j
            choose_exp = has_w or has_a
            status = 1 if has_w else (2 if has_a else 0)
        else:
            exp_j = wolfe_j if has_w else (arm_j if has_a else fb_j)
            choose_exp = True
            status = 1 if has_w else (2 if has_a else 4)

        sel_j = exp_j if backtrack else wolfe_j
        choose_sel = choose_exp if backtrack else has_w
        sel_flat = b * m_ls + sel_j
        exp_flat = b * m_ls + exp_j

        if choose_sel:
            sel_x[b].copy_(x_set[b, sel_j])
            sel_g[b].copy_(g_x[b, sel_j])
            sel_c_v = float(costs[b, sel_j].item())
        else:
            sel_x[b].copy_(bx)
            sel_g[b].copy_(bg)
            sel_c_v = bc
        sel_c[b] = sel_c_v

        if choose_exp:
            exp_x[b].copy_(x_set[b, exp_j])
            exp_g[b].copy_(g_x[b, exp_j])
            exp_c[b] = costs[b, exp_j]
        else:
            exp_x[b].copy_(bx)
            exp_g[b].copy_(bg)
            exp_c[b] = bc

        out_sel_i = sel_flat if choose_sel else -1
        out_exp_i = exp_flat if choose_exp else -1
        sel_idx[b].fill_(out_sel_i)
        exp_idx[b].fill_(out_exp_i)

        if fuse_post and backtrack:
            beta[b] = 1.0 if choose_exp else (beta_b * 0.1)
            out_st[b] = status if choose_exp else 5
        else:
            out_st[b] = status
        out_loc[b] = out_exp_i
        out_cv[b] = 1 if (has_w if mode in (0, 1) else choose_exp) else 0

        bc_best = float(best_c[b].item())
        cd = bc_best - sel_c_v
        cr = cd / (bc_best + 1.0e-8)
        upd = (cd > delta_th) and (cr > rel_th)
        if upd:
            best_c[b] = sel_c_v
            best_q[b].copy_(sel_x[b])
        cit = int(cur_it[b].item()) + 1
        bit = int(best_it[b].item())
        new_bit = cit if upd else bit
        cur_it[b] = cit
        best_it[b] = new_bit
        conv[b] = 1 if (new_bit + conv_iter) <= cit else 0


# =============================================================================
# 3. K7: Batched Small Cholesky Solver
# =============================================================================
def launch_k7_chol_ac(
    normal: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Run native Ascend C K7 batched small Cholesky solver (F <= 64)."""
    n_sys, f_dim = int(rhs.shape[0]), int(rhs.shape[1])
    if normal.device.type != "npu" or normal.dtype != torch.float32 or f_dim > 64 or f_dim < 1:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_chol_selfcoll_ac.cpp", _bind_chol_selfcoll_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, n_sys))
    lib.call_k7_chol_ac(
        blocks,
        npu_stream_ptr(normal.device),
        _keep_ptr(normal, _keep),
        _keep_ptr(rhs, _keep),
        out.data_ptr(),
        n_sys,
        f_dim,
    )
    return True


def ref_k7_chol(normal: torch.Tensor, rhs: torch.Tensor, out: torch.Tensor) -> None:
    """Exact PyTorch FP32 reference for ``launch_k7_chol_ac``."""
    a = 0.5 * (normal + normal.transpose(-1, -2))
    chol = torch.linalg.cholesky(a)
    sol = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)
    out.copy_(sol)


# =============================================================================
# 4. K8: Exact Self-Collision Min-Distance (SoA)
# =============================================================================
def launch_k8_self_min_dist_soa_ac(
    sph_xyz: torch.Tensor,
    pa: torch.Tensor,
    pb: torch.Tensor,
    rsum: torch.Tensor,
    valid_p: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    """Run native Ascend C K8 SoA self-collision min-distance kernel."""
    s_tot, b_tot = int(sph_xyz.shape[1]), int(sph_xyz.shape[2])
    p_tot = int(pa.numel())
    if sph_xyz.device.type != "npu" or sph_xyz.dtype != torch.float32 or s_tot > 1024:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_chol_selfcoll_ac.cpp", _bind_chol_selfcoll_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (b_tot + 3) // 4))
    lib.call_k8_self_min_dist_soa_ac(
        blocks,
        npu_stream_ptr(sph_xyz.device),
        _keep_ptr(sph_xyz, _keep),
        _keep_ptr(pa, _keep, torch.int32),
        _keep_ptr(pb, _keep, torch.int32),
        _keep_ptr(rsum, _keep),
        _keep_ptr(valid_p, _keep, torch.uint8),
        out.data_ptr(),
        b_tot,
        s_tot,
        p_tot,
    )
    return True


def ref_k8_self_min_dist_soa(
    sph_xyz: torch.Tensor,
    pa: torch.Tensor,
    pb: torch.Tensor,
    rsum: torch.Tensor,
    valid_p: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Exact PyTorch reference for ``launch_k8_self_min_dist_soa_ac``."""
    ia = pa.long()
    ib = pb.long()
    diff = sph_xyz[:, ia, :] - sph_xyz[:, ib, :]
    dist = torch.sqrt((diff * diff).sum(dim=0)) - rsum[:, None]
    masked = torch.where(valid_p[:, None].bool(), dist, torch.full_like(dist, 1.0e6))
    out.copy_(masked.min(dim=0).values)


# =============================================================================
# 5. K5a / K11a / K14b / K14c / K14d
# =============================================================================
def launch_k5a_bspline_pack_ctrl_ac(
    u: torch.Tensor,
    s_pos: torch.Tensor,
    s_vel: torch.Tensor,
    s_acc: torch.Tensor,
    s_jrk: torch.Tensor,
    g_pos: torch.Tensor,
    g_vel: torch.Tensor,
    g_acc: torch.Tensor,
    g_jrk: torch.Tensor,
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    implicit: torch.Tensor,
    bcoeff: torch.Tensor,
    c_mat: torch.Tensor,
    out_dt: torch.Tensor,
    inv_kdt: torch.Tensor,
    imp_f32: torch.Tensor,
    *,
    intervals: int,
) -> bool:
    """Run native Ascend C K5a B-spline pack_ctrl kernel."""
    b, k, d = int(u.shape[0]), int(u.shape[1]), int(u.shape[2])
    sup = int(bcoeff.shape[1])
    if u.device.type != "npu" or u.dtype != torch.float32 or sup > 8:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_bspline_timeopt_ac.cpp", _bind_bspline_timeopt_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_k5a_bspline_pack_ctrl_ac(
        blocks,
        npu_stream_ptr(u.device),
        u.data_ptr(),
        s_pos.data_ptr(),
        s_vel.data_ptr(),
        s_acc.data_ptr(),
        s_jrk.data_ptr(),
        g_pos.data_ptr(),
        g_vel.data_ptr(),
        g_acc.data_ptr(),
        g_jrk.data_ptr(),
        _keep_ptr(start_idx, _keep, torch.int32),
        _keep_ptr(goal_idx, _keep, torch.int32),
        traj_dt.data_ptr(),
        _keep_ptr(implicit, _keep, torch.uint8),
        bcoeff.data_ptr(),
        c_mat.data_ptr(),
        out_dt.data_ptr(),
        inv_kdt.data_ptr(),
        imp_f32.data_ptr(),
        b,
        k,
        d,
        sup,
        int(intervals),
    )
    return True


def launch_k11_required_dt_ac(
    vel: torch.Tensor,
    acc: torch.Tensor,
    jrk: torch.Tensor,
    max_v: torch.Tensor,
    max_a: torch.Tensor,
    max_j: torch.Tensor,
    dt: torch.Tensor,
    out: torch.Tensor,
    *,
    dt_scale: float = 1.0,
    dt_is_scalar: bool = False,
) -> bool:
    """Run native Ascend C K11a IRLS required_dt kernel."""
    b, h, d = int(vel.shape[0]), int(vel.shape[1]), int(vel.shape[2])
    if vel.device.type != "npu" or vel.dtype != torch.float32:
        return False
    lib = _get_bound_lib("kopt_bspline_timeopt_ac.cpp", _bind_bspline_timeopt_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (b + 3) // 4))
    lib.call_k11_required_dt_ac(
        blocks,
        npu_stream_ptr(vel.device),
        vel.data_ptr(),
        acc.data_ptr(),
        jrk.data_ptr(),
        max_v.data_ptr(),
        max_a.data_ptr(),
        max_j.data_ptr(),
        dt.data_ptr(),
        out.data_ptr(),
        float(dt_scale),
        1 if dt_is_scalar else 0,
        b,
        h,
        d,
    )
    return True


def launch_k14b_tool_pose_conv_err_ac(
    pos_err: torch.Tensor,
    rot_err: torch.Tensor,
    counts: torch.Tensor,
    term_tol: torch.Tensor,
    path_tol: torch.Tensor,
    out_pos: torch.Tensor,
    out_rot: torch.Tensor,
) -> bool:
    """Run native Ascend C K14b ToolPose convergence error kernel."""
    b, h, links = int(pos_err.shape[0]), int(pos_err.shape[1]), int(pos_err.shape[2])
    if pos_err.device.type != "npu" or pos_err.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_bspline_timeopt_ac.cpp", _bind_bspline_timeopt_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_k14b_tool_pose_conv_err_ac(
        blocks,
        npu_stream_ptr(pos_err.device),
        pos_err.data_ptr(),
        rot_err.data_ptr(),
        _keep_ptr(counts, _keep, torch.int32),
        term_tol.data_ptr(),
        path_tol.data_ptr(),
        out_pos.data_ptr(),
        out_rot.data_ptr(),
        b,
        h,
        links,
    )
    return True


def launch_k14c_l2_dist_ac(
    pos: torch.Tensor,
    target: torch.Tensor,
    tidx: torch.Tensor,
    weight: torch.Tensor,
    term_w: torch.Tensor,
    reg_w: torch.Tensor,
    out_cost_dof: torch.Tensor,
    out_gp: torch.Tensor,
    out_sum: torch.Tensor,
    *,
    write_grad: bool = True,
) -> bool:
    """Run native Ascend C K14c L2Dist forward + gradient kernel."""
    b, h, d = int(pos.shape[0]), int(pos.shape[1]), int(pos.shape[2])
    if pos.device.type != "npu" or pos.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_bspline_timeopt_ac.cpp", _bind_bspline_timeopt_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, b))
    lib.call_k14c_l2_dist_ac(
        blocks,
        npu_stream_ptr(pos.device),
        pos.data_ptr(),
        target.data_ptr(),
        _keep_ptr(tidx, _keep, torch.int32),
        weight.data_ptr(),
        term_w.data_ptr(),
        reg_w.data_ptr(),
        out_cost_dof.data_ptr(),
        out_gp.data_ptr(),
        out_sum.data_ptr(),
        b,
        h,
        d,
        1 if write_grad else 0,
    )
    return True


def launch_k14d_sc_binary_ac(inp: torch.Tensor, out: torch.Tensor) -> bool:
    """Run native Ascend C K14d-sc SelfCollision convert_to_binary kernel."""
    n = int(inp.numel())
    if inp.device.type != "npu" or inp.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("kopt_bspline_timeopt_ac.cpp", _bind_bspline_timeopt_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (n + 255) // 256))
    lib.call_k14d_sc_binary_ac(
        blocks,
        npu_stream_ptr(inp.device),
        _keep_ptr(inp, _keep),
        out.data_ptr(),
        n,
    )
    return True


# =============================================================================
# 6. PR #5 OPT 18: Fused H==1 Quadratic Tool Pose + AoS Metric Unpack
# =============================================================================
def launch_g1_pose_h1_fused1d_ac(
    pose_soa: torch.Tensor,
    goal_p: torch.Tensor,
    goal_q: torch.Tensor,
    idxs_goal: torch.Tensor,
    valid_steps: torch.Tensor,
    weights: torch.Tensor,
    pos_m: torch.Tensor,
    rot_m: torch.Tensor,
    pose_tol: torch.Tensor,
    err_frame: torch.Tensor,
    out_dist: torch.Tensor,
    out_pdist: torch.Tensor,
    out_rdist: torch.Tensor,
    out_gidx: torch.Tensor,
    out_pgrad: torch.Tensor,
    out_rgrad: torch.Tensor,
) -> bool:
    """Run native Ascend C OPT 18 fused H==1 quadratic tool pose kernel."""
    b = int(pose_soa.shape[1])
    links = int(goal_p.shape[2])
    n_goals = int(goal_p.shape[3])
    if (
        pose_soa.device.type != "npu"
        or pose_soa.dtype != torch.float32
        or links > 16
        or out_gidx.dtype != torch.int32
    ):
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_pose_h1_ac.cpp", _bind_pose_h1_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, (b + 31) // 32))
    lib.call_g1_pose_h1_fused1d_ac(
        blocks,
        npu_stream_ptr(pose_soa.device),
        _keep_ptr(pose_soa, _keep),
        _keep_ptr(goal_p, _keep),
        _keep_ptr(goal_q, _keep),
        _keep_ptr(idxs_goal, _keep, torch.int32),
        _keep_ptr(valid_steps, _keep, torch.int32),
        _keep_ptr(weights, _keep),
        _keep_ptr(pos_m, _keep),
        _keep_ptr(rot_m, _keep),
        _keep_ptr(pose_tol, _keep),
        _keep_ptr(err_frame, _keep, torch.int32),
        out_dist.data_ptr(),
        out_pdist.data_ptr(),
        out_rdist.data_ptr(),
        out_gidx.data_ptr(),
        out_pgrad.data_ptr(),
        out_rgrad.data_ptr(),
        b,
        links,
        n_goals,
    )
    return True


def ref_g1_pose_h1_fused1d(
    pose_soa: torch.Tensor,
    goal_p: torch.Tensor,
    goal_q: torch.Tensor,
    idxs_goal: torch.Tensor,
    valid_steps: torch.Tensor,
    weights: torch.Tensor,
    pos_m: torch.Tensor,
    rot_m: torch.Tensor,
    pose_tol: torch.Tensor,
    err_frame: torch.Tensor,
    out_dist: torch.Tensor,
    out_pdist: torch.Tensor,
    out_rdist: torch.Tensor,
    out_gidx: torch.Tensor,
    out_pgrad: torch.Tensor,
    out_rgrad: torch.Tensor,
) -> None:
    """Exact PyTorch FP32 reference for ``launch_g1_pose_h1_fused1d_ac``."""
    b_tot = int(pose_soa.shape[1])
    links = int(goal_p.shape[2])
    n_goals = int(goal_p.shape[3])
    wp = float(weights[0].item())
    wq = float(weights[1].item())
    wq_nz = wq != 0.0

    for link in range(links):
        tp = pos_m[link].reshape(3, 3)
        tr = rot_m[link].reshape(3, 3)
        tol_p = float(pose_tol[link, 0].item())
        tol_r = float(pose_tol[link, 1].item())
        gf = int(err_frame[link].item()) == 1
        rot_tr = float(tr.diagonal().sum().item())
        pos_tr = float(tp.diagonal().sum().item())
        link_en = (pos_tr + rot_tr) > 0.0

        lb = link * 7
        cp = pose_soa[lb : lb + 3, :].T
        cq = pose_soa[lb + 3 : lb + 7, :].T
        inv_cq2 = 2.0 / (cq * cq).sum(dim=-1).clamp(min=1.0e-30)

        for b in range(b_tot):
            gid = int(idxs_goal[b].item())
            active = (int(valid_steps[b].item()) > 0) and link_en
            best_score = float("inf")
            best = None
            for g_idx in range(n_goals):
                gp = goal_p[gid, 0, link, g_idx]
                gq = goal_q[gid, 0, link, g_idx]
                iqw, iqx, iqy, iqz = gq[0], -gq[1], -gq[2], -gq[3]
                gqw, gqx, gqy, gqz = gq[0], gq[1], gq[2], gq[3]

                def _rot(qw, qx, qy, qz, v):
                    ks = 2.0 * qw * qw - 1.0
                    qv = torch.stack((qx, qy, qz))
                    return v * ks + qv * (2.0 * (qv * v).sum()) + (2.0 * qw) * torch.linalg.cross(qv, v)

                d0 = cp[b] - gp
                d = _rot(iqw, iqx, iqy, iqz, d0) if gf else d0

                cqw, cqx, cqy, cqz = cq[b, 0], cq[b, 1], cq[b, 2], cq[b, 3]
                if gf:
                    rw = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
                    rx = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
                    ry = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
                    rz = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)
                else:
                    rw = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
                    rx = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
                    ry = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
                    rz = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

                md = tp @ d
                pos_sq = max(float((d * md).sum().item()), 0.0)
                dist_p_raw = math.sqrt(pos_sq)
                live_pos = dist_p_raw > tol_p
                cost_p = (0.5 * wp * pos_sq) if (active and live_pos) else 0.0
                dist_p = dist_p_raw if (active and live_pos) else 0.0
                gp_l = (wp * md) if live_pos else torch.zeros_like(d)

                rnrm = max(math.sqrt(float((rw * rw + rx * rx + ry * ry + rz * rz).item())), 1.0e-20)
                rw, rx, ry, rz = rw / rnrm, rx / rnrm, ry / rnrm, rz / rnrm
                first = rx if rx != 0.0 else (ry if ry != 0.0 else rz)
                if (rw < 0.0) or (rw == 0.0 and first < 0.0):
                    rw, rx, ry, rz = -rw, -rx, -ry, -rz

                e = 2.0 * torch.stack((rx, ry, rz))
                me = tr @ e
                rot_sq = max(float((e * me).sum().item()), 0.0)
                dist_q_raw = math.sqrt(rot_sq)
                live_rot = (dist_q_raw > tol_r) and (rot_tr > 0.0) and wq_nz
                cost_q = (wq * rot_sq) if (active and live_rot) else 0.0
                dist_q = dist_q_raw if (active and live_rot) else 0.0

                gr = 2.0 * wq * me
                rv = torch.stack((rx, ry, rz))
                ag = (rw * gr + torch.linalg.cross(rv, gr)) if live_rot else torch.zeros_like(e)
                fp = (_rot(gqw, gqx, gqy, gqz, gp_l) if gf else gp_l) if active else torch.zeros_like(d)
                fa = _rot(gqw, gqx, gqy, gqz, ag) if gf else ag

                s2 = inv_cq2[b]
                if active:
                    gq_o = torch.stack(
                        (
                            -(fa[0] * cqx + fa[1] * cqy + fa[2] * cqz) * s2,
                            (fa[0] * cqw + (fa[1] * cqz - fa[2] * cqy)) * s2,
                            (fa[1] * cqw + (fa[2] * cqx - fa[0] * cqz)) * s2,
                            (fa[2] * cqw + (fa[0] * cqy - fa[1] * cqx)) * s2,
                        )
                    )
                else:
                    gq_o = torch.zeros(4, dtype=pose_soa.dtype, device=pose_soa.device)

                score = cost_p + cost_q
                if g_idx == 0 or score < best_score:
                    best_score = score
                    best = (cost_p, cost_q, dist_p, dist_q, fp, gq_o, g_idx)

            cost_p, cost_q, dist_p, dist_q, fp, gq_o, best_g = best
            out_pgrad[link * 3 : link * 3 + 3, b] = fp
            out_rgrad[link * 4 : link * 4 + 4, b] = gq_o
            out_pdist[b, link] = dist_p
            out_rdist[b, link] = dist_q
            out_gidx[b, link] = best_g if active else 0
            out_dist[b, link, 0] = cost_p
            out_dist[b, link, 1] = cost_q


# =============================================================================
# 7. PR #5 OPT 40: S23 Group-Pair Self-Collision Narrowphase
# =============================================================================
def launch_g1_s23_opt40_ac(
    sph_n3g: torch.Tensor,
    rad_g16: torch.Tensor,
    sph_xyz: torch.Tensor,
    active_meta: torch.Tensor,
    hit_cnt: torch.Tensor,
    bmask: torch.Tensor,
    gp_ga: torch.Tensor,
    gp_gb: torch.Tensor,
    gp_pmask: torch.Tensor,
    gp_pid: torch.Tensor,
    pa_all: torch.Tensor,
    pb_all: torch.Tensor,
    weight: torch.Tensor,
    out_dist: torch.Tensor,
    hit_ia: torch.Tensor,
    hit_ib: torch.Tensor,
    hit_g: torch.Tensor,
    *,
    n_states: int,
    n_pairs: int,
    s_tot: int,
    n_groups: int,
    n_gp: int,
    nw_al: int,
    k_max: int,
    binary_early: bool = False,
    complete_bipartite: bool = True,
    compute_grad: bool = True,
) -> bool:
    """Run native Ascend C OPT 40 S23 self-collision narrowphase kernel."""
    if sph_n3g.device.type != "npu" or sph_n3g.dtype != torch.float32:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_s23_selfcoll_ac.cpp", _bind_s23_lib)
    if lib is None:
        return False
    blocks = min(56, max(1, n_states))
    lib.call_g1_s23_opt40_ac(
        blocks,
        npu_stream_ptr(sph_n3g.device),
        _keep_ptr(sph_n3g, _keep),
        _keep_ptr(rad_g16, _keep),
        _keep_ptr(sph_xyz, _keep),
        _keep_ptr(active_meta, _keep, torch.int32),
        _keep_ptr(hit_cnt, _keep, torch.int32),
        _keep_ptr(bmask, _keep, torch.int32),
        _keep_ptr(gp_ga, _keep, torch.int32),
        _keep_ptr(gp_gb, _keep, torch.int32),
        _keep_ptr(gp_pmask, _keep, torch.uint8),
        _keep_ptr(gp_pid, _keep, torch.int32),
        _keep_ptr(pa_all, _keep, torch.int32),
        _keep_ptr(pb_all, _keep, torch.int32),
        _keep_ptr(weight, _keep),
        out_dist.data_ptr(),
        hit_ia.data_ptr(),
        hit_ib.data_ptr(),
        hit_g.data_ptr(),
        int(n_states),
        int(n_pairs),
        int(s_tot),
        int(n_groups),
        int(n_gp),
        int(nw_al),
        int(k_max),
        1 if binary_early else 0,
        1 if complete_bipartite else 0,
        1 if compute_grad else 0,
    )
    return True


def ref_g1_s23_opt40(
    sph_n3g: torch.Tensor,
    rad_g16: torch.Tensor,
    sph_xyz: torch.Tensor,
    active_meta: torch.Tensor,
    hit_cnt: torch.Tensor,
    bmask: torch.Tensor,
    gp_ga: torch.Tensor,
    gp_gb: torch.Tensor,
    gp_pmask: torch.Tensor,
    gp_pid: torch.Tensor,
    pa_all: torch.Tensor,
    pb_all: torch.Tensor,
    weight: torch.Tensor,
    out_dist: torch.Tensor,
    hit_ia: torch.Tensor,
    hit_ib: torch.Tensor,
    hit_g: torch.Tensor,
    *,
    n_states: int,
    n_pairs: int,
    s_tot: int,
    n_groups: int,
    n_gp: int,
    nw_al: int,
    k_max: int,
    binary_early: bool = False,
    complete_bipartite: bool = True,
    compute_grad: bool = True,
) -> None:
    """Exact PyTorch FP32 reference for ``launch_g1_s23_opt40_ac``."""
    del s_tot, n_groups, nw_al
    w_val = float(weight.reshape(-1)[0].item())
    for st in range(n_states):
        cnt = int(hit_cnt[st].item())
        if cnt <= 0:
            out_dist[st] = 0.0
            if compute_grad:
                hit_ia[st] = -1
                hit_ib[st] = -1
                hit_g[:, st] = 0.0
            continue
        best_gain = 0.0
        best_pid = n_pairs
        gps = []
        if cnt <= k_max:
            for m_i in range(cnt):
                mv = int(active_meta[st, m_i].item())
                gps.append((mv >> 12, (mv >> 6) & 63, mv & 63))
        else:
            for gp0 in range(n_gp):
                wv = int(bmask[st, gp0 >> 5].item())
                if (wv >> (gp0 & 31)) & 1:
                    gps.append((gp0, int(gp_ga[gp0].item()), int(gp_gb[gp0].item())))
        for gp0, ga0, gb0 in gps:
            if binary_early and (not compute_grad) and best_gain > 0.0:
                break
            ia0 = slice(ga0 * 16, ga0 * 16 + 16)
            ib0 = slice(gb0 * 16, gb0 * 16 + 16)
            a_xyz = sph_n3g[st, :, ia0]
            b_xyz = sph_n3g[st, :, ib0]
            ar = rad_g16[ia0]
            br = rad_g16[ib0]
            diff = b_xyz[:, None, :] - a_xyz[:, :, None]
            d2 = (diff * diff).sum(dim=0)
            rs = ar[:, None] + br[None, :]
            pm = (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
            if not complete_bipartite:
                pm = pm & (gp_pmask[gp0].reshape(16, 16) != 0)
            gains = torch.where(pm, rs * rs - d2, torch.zeros_like(d2))
            g_max = float(gains.max().item())
            if g_max > 0.0:
                if g_max > best_gain:
                    best_gain = g_max
                    if compute_grad:
                        pids = gp_pid[gp0].reshape(16, 16)
                        best_pid = int(torch.where(gains == g_max, pids, torch.full_like(pids, n_pairs)).min().item())
                elif compute_grad and g_max == best_gain:
                    pids = gp_pid[gp0].reshape(16, 16)
                    cand_pid = int(torch.where(gains == g_max, pids, torch.full_like(pids, n_pairs)).min().item())
                    best_pid = min(best_pid, cand_pid)
        out_dist[st] = 0.5 * w_val * best_gain
        if compute_grad:
            if best_gain > 0.0 and best_pid < n_pairs:
                ia = int(pa_all[best_pid].item())
                ib = int(pb_all[best_pid].item())
                hit_ia[st] = ia
                hit_ib[st] = ib
                hit_g[:, st] = (sph_xyz[:, ib, st] - sph_xyz[:, ia, st]) * w_val
            else:
                hit_ia[st] = -1
                hit_ib[st] = -1
                hit_g[:, st] = 0.0


# =============================================================================
# 8. PR #5 OPT 25 + PR #4 K14f: Hoisted AABB Static Cuboid Collision
# =============================================================================
def launch_g1_cuboid_static_hoist_ac(
    sph_xyz: torch.Tensor,
    radii: torch.Tensor,
    pack: torch.Tensor,
    count: torch.Tensor,
    env: torch.Tensor,
    weight: torch.Tensor,
    eta: torch.Tensor,
    smask: torch.Tensor,
    olayer: torch.Tensor,
    out_c: torch.Tensor,
    out_gsoa: torch.Tensor,
    *,
    b: int,
    mask_rows: int,
    h: int,
    s: int,
    o: int,
    ks: int = 1,
    sum_in_blk: bool = False,
    use_mask: bool = False,
    mask_scalar: bool = True,
    compute_grad: bool = True,
) -> bool:
    """Run native Ascend C hoisted AABB static cuboid collision kernel."""
    if sph_xyz.device.type != "npu" or sph_xyz.dtype != torch.float32 or o > 256:
        return False
    _keep: list[torch.Tensor] = []
    lib = _get_bound_lib("g1_cuboid_hoist_ac.cpp", _bind_cuboid_hoist_lib)
    if lib is None:
        return False
    n_sblk = (s + ks - 1) // ks
    n_nblk = (b * h + 127) // 128
    blocks = min(56, max(1, n_sblk * n_nblk))
    lib.call_g1_cuboid_static_hoist_ac(
        blocks,
        npu_stream_ptr(sph_xyz.device),
        _keep_ptr(sph_xyz, _keep),
        _keep_ptr(radii, _keep),
        _keep_ptr(pack, _keep),
        _keep_ptr(count, _keep, torch.int32),
        _keep_ptr(env, _keep, torch.int32),
        _keep_ptr(weight, _keep),
        _keep_ptr(eta, _keep),
        _keep_ptr(smask, _keep, torch.int32),
        _keep_ptr(olayer, _keep, torch.int32),
        out_c.data_ptr(),
        out_gsoa.data_ptr(),
        int(b),
        int(mask_rows),
        int(h),
        int(s),
        int(o),
        int(ks),
        1 if sum_in_blk else 0,
        1 if use_mask else 0,
        1 if mask_scalar else 0,
        1 if compute_grad else 0,
    )
    return True


def ref_g1_cuboid_static_hoist(
    sph_xyz: torch.Tensor,
    radii: torch.Tensor,
    pack: torch.Tensor,
    count: torch.Tensor,
    env: torch.Tensor,
    weight: torch.Tensor,
    eta: torch.Tensor,
    smask: torch.Tensor,
    olayer: torch.Tensor,
    out_c: torch.Tensor,
    out_gsoa: torch.Tensor,
    *,
    b: int,
    mask_rows: int,
    h: int,
    s: int,
    o: int,
    ks: int = 1,
    sum_in_blk: bool = False,
    use_mask: bool = False,
    mask_scalar: bool = True,
    compute_grad: bool = True,
) -> None:
    """Exact PyTorch FP32 reference for ``launch_g1_cuboid_static_hoist_ac``."""
    del mask_rows
    bh = b * h
    nb_live = min(int(count.reshape(-1)[0].item()), o)
    w_val = float(weight.reshape(-1)[0].item())
    eta_val = float(eta.reshape(-1)[0].item())
    safe_eta = eta_val if eta_val > 0.0 else 1.0
    env_bh = env.reshape(b, 1).expand(b, h).reshape(bh)
    valid_env = env_bh == 0
    pack2d = pack.reshape(-1, 24)
    if sum_in_blk:
        out_c.zero_()

    for s_id in range(s):
        rad = float(radii[s_id].item())
        if rad < 0.0:
            cv = torch.where(valid_env, torch.zeros(bh, device=sph_xyz.device), torch.full((bh,), float("inf"), device=sph_xyz.device))
            if sum_in_blk:
                out_c[s_id // ks] += cv
            else:
                out_c[s_id].copy_(cv)
            if compute_grad:
                out_gsoa[:, s_id, :].zero_()
            continue

        adj_r = rad + eta_val
        px, py, pz = sph_xyz[0, s_id], sph_xyz[1, s_id], sph_xyz[2, s_id]
        tot_c = torch.zeros(bh, device=sph_xyz.device, dtype=torch.float32)
        tot_gx = torch.zeros_like(tot_c)
        tot_gy = torch.zeros_like(tot_c)
        tot_gz = torch.zeros_like(tot_c)

        for box in range(nb_live):
            row = pack2d[box]
            if float(row[15].item()) <= 0.5:
                continue
            r00, r01, r02 = row[0], row[1], row[2]
            r10, r11, r12 = row[3], row[4], row[5]
            r20, r21, r22 = row[6], row[7], row[8]
            tx, ty, tz = row[9], row[10], row[11]
            hx, hy, hz = row[12], row[13], row[14]

            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz
            dxb = lx.abs() - hx
            dyb = ly.abs() - hy
            dzb = lz.abs() - hz
            ox = dxb.clamp(min=0.0)
            oy = dyb.clamp(min=0.0)
            oz = dzb.clamp(min=0.0)
            out_d = torch.sqrt(ox * ox + oy * oy + oz * oz)
            mxyz = torch.maximum(dxb, torch.maximum(dyb, dzb))
            in_d = mxyz.clamp(max=0.0)
            pen = adj_r - (out_d + in_d)
            pos_pen = pen > 0.0
            use_q = (eta_val > 0.0) & (pen < eta_val)
            c0 = torch.where(pos_pen, torch.where(use_q, (0.5 / safe_eta) * pen * pen, pen - 0.5 * eta_val), torch.zeros_like(pen))

            active = valid_env
            if use_mask:
                ol_b = int(olayer[box].item())
                if mask_scalar:
                    active = active & ((int(smask.reshape(-1)[s_id].item()) & ol_b) != 0)
                else:
                    sm_b = smask[env_bh.clamp(min=0, max=smask.shape[0] - 1), s_id]
                    active = active & ((sm_b & ol_b) != 0)
            tot_c = tot_c + torch.where(active, c0, torch.zeros_like(c0))
            if compute_grad:
                sc = torch.where(pos_pen, torch.where(use_q, pen / safe_eta, torch.ones_like(pen)), torch.zeros_like(pen))
                out_flag = out_d > 1.0e-6
                inv_od = 1.0 / out_d.clamp(min=1.0e-6)
                f1 = (dxb - mxyz).abs() < 1.0e-6
                f2 = (~f1) & ((dyb - mxyz).abs() < 1.0e-6)
                f3 = (~f1) & (~f2)
                dx = torch.where(out_flag, ox * inv_od, torch.where(f1, torch.ones_like(ox), torch.zeros_like(ox)))
                dy = torch.where(out_flag, oy * inv_od, torch.where(f2, torch.ones_like(oy), torch.zeros_like(oy)))
                dz = torch.where(out_flag, oz * inv_od, torch.where(f3, torch.ones_like(oz), torch.zeros_like(oz)))
                gx0 = torch.where(lx < 0.0, dx, -dx) * sc
                gy0 = torch.where(ly < 0.0, dy, -dy) * sc
                gz0 = torch.where(lz < 0.0, dz, -dz) * sc
                tot_gx = tot_gx + torch.where(active, r00 * gx0 + r10 * gy0 + r20 * gz0, torch.zeros_like(gx0))
                tot_gy = tot_gy + torch.where(active, r01 * gx0 + r11 * gy0 + r21 * gz0, torch.zeros_like(gy0))
                tot_gz = tot_gz + torch.where(active, r02 * gx0 + r12 * gy0 + r22 * gz0, torch.zeros_like(gz0))

        cv = torch.where(valid_env, tot_c * w_val, torch.full_like(tot_c, float("inf")))
        if sum_in_blk:
            out_c[s_id // ks] += cv
        else:
            out_c[s_id].copy_(cv)
        if compute_grad:
            out_gsoa[0, s_id].copy_(tot_gx * w_val)
            out_gsoa[1, s_id].copy_(tot_gy * w_val)
            out_gsoa[2, s_id].copy_(tot_gz * w_val)
