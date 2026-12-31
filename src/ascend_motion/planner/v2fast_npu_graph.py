"""Wave 2A (v2-Fast v0.9.0): Native Ascend NPUGraph port of cuRobo v0.9.0 GraphExecutor
+ 1-Kernel Fused Circular-Buffer Triton L-BFGS (register-forwarded k=0, ZERO GM RAW)
+ 1-Kernel Fused Triton Wolfe Line Search (replacing ~45 PyTorch ops/iter in _torch_wolfe_search).
"""
from contextlib import ExitStack, contextmanager
import gc
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _lbfgs_v090_fused1_kernel(
    q_ptr, grad_ptr,          # [B, D] read-only
    x0_ptr, g0_ptr,           # [B, D] read-once then write-once
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B] read-prior-slots, write-new-slot (k=0 reg-forwarded!)
    head_ptr, count_ptr,      # [B] read-once then write-once
    curv_ptr, ls_stat_ptr,    # [B] read-only
    dir_ptr,                  # [B, D] read-once then write-once
    scales_ptr,               # [M_LS] read-only
    beta_ptr,                 # [B] read-only
    step_max_ptr,             # [D] read-only
    cand_ptr,                 # [B, M_LS, D] write-only
    eps,
    B: tl.constexpr, M: tl.constexpr, TILE_M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    M_LS: tl.constexpr, SCALE_STEP: tl.constexpr, GEOMETRIC: tl.constexpr,
):
    """Single-kernel commit + backward loop + gamma + forward loop + step scaling + candidates.
    Slot k=0 is register-forwarded when commit=True so s/y/rho are NEVER read after write in this launch
    (100% immune to Ascend MTE3->MTE2 RAW hazard). alpha lives in UB [TILE_M] register vector!
    """
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d
    mi = tl.arange(0, TILE_M)

    q = tl.load(q_ptr + bd, mask=mask, other=0.0)
    g = tl.load(grad_ptr + bd, mask=mask, other=0.0)
    x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
    g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)
    head = tl.load(head_ptr + b).to(tl.int32)
    count = tl.load(count_ptr + b).to(tl.int32)
    curv = tl.load(curv_ptr + b).to(tl.int32)
    ls_stat = tl.load(ls_stat_ptr + b).to(tl.int32)

    backtrack = ls_stat == 5
    s_new = q - x0
    y_new = g - g0
    sy = tl.sum(tl.where(mask, s_new * y_new, 0.0), axis=0)
    sy_fin = (sy == sy) & (tl.abs(sy) < 1.0e38)
    recip = 1.0 / tl.where(sy > 0.0, sy, 1.0)
    rec_fin = (recip == recip) & (tl.abs(recip) < 1.0e38)
    commit = (~backtrack) & (curv != 0) & (sy > 0.0) & sy_fin & (recip > 0.0) & rec_fin
    w_com = tl.where(commit, 1.0, 0.0)
    w_ncom = 1.0 - w_com

    slot = tl.where((head >= 0) & (head < M), head, 0)
    slot_off = (slot * B + b) * D + d
    tl.store(s_ptr + slot_off, s_new, mask=mask & commit)
    tl.store(y_ptr + slot_off, y_new, mask=mask & commit)
    tl.store(rho_ptr + slot * B + b, recip, mask=commit)

    tl.store(x0_ptr + bd, tl.where(backtrack, x0, q), mask=mask)
    tl.store(g0_ptr + bd, tl.where(backtrack, g0, g), mask=mask)

    c_inc = tl.where(commit, 1, 0)
    new_head = (head + c_inc) % M
    new_count = tl.minimum(count + c_inc, M)
    tl.store(head_ptr + b, new_head.to(head_ptr.dtype.element_ty))
    tl.store(count_ptr + b, new_count.to(count_ptr.dtype.element_ty))

    # Backward two-loop recursion: k=0 is newest (slot = (new_head - 1 + M) % M)
    # When commit=True, slot for k=0 IS `slot` (just written!), so register-forward (s_new, y_new, recip)!
    # For k >= 1 (or when commit=False), load from GM (written in prior kernel launch -> ZERO RAW!).
    r = g
    alpha_vec = tl.zeros([TILE_M], dtype=tl.float32)

    # k = 0 (unrolled register-forward!)
    l0 = (new_head - 1 + M) % M
    # Safe GM address when commit=True: point at slot 0 (read-only, discarded via w_ncom=0)
    # Wait: if slot==0 and commit=True we shouldn't even touch slot 0 in GM; use (slot + 1) % M as dummy!
    gm_l0 = tl.where(commit, (slot + 1) % M, l0)
    off0 = (gm_l0 * B + b) * D + d
    active0 = new_count > 0
    m_gm0 = mask & (~commit) & active0
    s0_gm = tl.load(s_ptr + off0, mask=m_gm0, other=0.0)
    y0_gm = tl.load(y_ptr + off0, mask=m_gm0, other=0.0)
    r0_gm = tl.load(rho_ptr + gm_l0 * B + b, mask=(~commit) & active0, other=0.0)
    s0 = tl.where(commit, s_new, s0_gm)
    y0 = tl.where(commit, y_new, y0_gm)
    rho0 = tl.where(commit, recip, r0_gm)
    a0 = rho0 * tl.sum(tl.where(mask, s0 * r, 0.0), axis=0)
    r = r - a0 * y0
    alpha_vec = tl.where(mi == 0, a0, alpha_vec)

    for k in range(1, M):
        logical = (new_head - 1 - k + M) % M
        active_k = k < new_count
        mk_act = mask & active_k
        off = (logical * B + b) * D + d
        sk = tl.load(s_ptr + off, mask=mk_act, other=0.0)
        yk = tl.load(y_ptr + off, mask=mk_act, other=0.0)
        rk = tl.load(rho_ptr + logical * B + b, mask=active_k, other=0.0)
        ak = rk * tl.sum(tl.where(mask, sk * r, 0.0), axis=0)
        r = r - ak * yk
        alpha_vec = tl.where(mi == k, ak, alpha_vec)

    # Initial Hessian scaling gamma from newest slot (s0, y0, rho0 ALREADY in registers!)
    yy = tl.sum(tl.where(mask, y0 * y0, 0.0), axis=0)
    if GEOMETRIC:
        ss = tl.sum(tl.where(mask, s0 * s0, 0.0), axis=0)
        ratio = tl.where(yy > 0.0, ss / yy, -1.0)
        gamma_raw = tl.where(ratio > 0.0, tl.sqrt(tl.maximum(ratio, 0.0)), -1.0)
    else:
        denom = rho0 * yy
        gamma_raw = tl.where(denom > 0.0, 1.0 / denom, -1.0)
    g_ok = active0 & (gamma_raw == gamma_raw) & (tl.abs(gamma_raw) < 1.0e38) & (gamma_raw > 0.0)
    gamma = tl.where(g_ok, gamma_raw, eps)
    r = r * gamma

    # Forward two-loop recursion: k = M-1 down to 1 (from GM), then k = 0 (from registers!)
    for _rev in range(0, M - 1):
        k = (M - 1) - _rev
        logical = (new_head - 1 - k + M) % M
        active_k = k < new_count
        mk_act = mask & active_k
        off = (logical * B + b) * D + d
        sk = tl.load(s_ptr + off, mask=mk_act, other=0.0)
        yk = tl.load(y_ptr + off, mask=mk_act, other=0.0)
        rk = tl.load(rho_ptr + logical * B + b, mask=active_k, other=0.0)
        ak = tl.sum(tl.where(mi == k, alpha_vec, 0.0), axis=0)
        corr = ak - rk * tl.sum(tl.where(mask, yk * r, 0.0), axis=0)
        r = r + corr * sk

    # k = 0 forward (from registers s0, y0, rho0, a0!)
    corr0 = a0 - rho0 * tl.sum(tl.where(mask, y0 * r, 0.0), axis=0)
    r = r + corr0 * s0

    if SCALE_STEP:
        smax = tl.load(step_max_ptr + d, mask=mask, other=1.0)
        ratio_s = tl.where(mask, tl.abs(r) / smax, 0.0)
        max_r = tl.maximum(tl.max(ratio_s, axis=0), 1.0)
        r = r / max_r

    old_dir = tl.load(dir_ptr + bd, mask=mask, other=0.0)
    new_dir = tl.where(backtrack, old_dir, -r)
    tl.store(dir_ptr + bd, new_dir, mask=mask)

    bv = tl.load(beta_ptr + b)
    for j in range(0, M_LS):
        sc = tl.load(scales_ptr + j)
        cand = q + (bv * sc) * new_dir
        tl.store(cand_ptr + (b * M_LS + j) * D + d, cand, mask=mask)


@triton.jit
def _lbfgs_v090_commit_tiled_kernel(
    q_ptr, grad_ptr,          # [B, D]
    x0_ptr, g0_ptr,           # [B, D]
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B]
    head_ptr, count_ptr,      # [B]
    curv_ptr, ls_stat_ptr,    # [B]
    B: tl.constexpr, M: tl.constexpr, D: tl.constexpr, TILE_D: tl.constexpr,
):
    """Pass 1 of large-D (>512) L-BFGS: tiled commit of (s, y, rho, x0, g0, head, count) with ZERO GM RAW."""
    b = tl.program_id(0)
    head = tl.load(head_ptr + b).to(tl.int32)
    count = tl.load(count_ptr + b).to(tl.int32)
    curv = tl.load(curv_ptr + b).to(tl.int32)
    ls_stat = tl.load(ls_stat_ptr + b).to(tl.int32)
    backtrack = ls_stat == 5

    sy = 0.0
    for d0 in range(0, D, TILE_D):
        d = d0 + tl.arange(0, TILE_D)
        mask = d < D
        bd = b * D + d
        q = tl.load(q_ptr + bd, mask=mask, other=0.0)
        g = tl.load(grad_ptr + bd, mask=mask, other=0.0)
        x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
        g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)
        sy = sy + tl.sum(tl.where(mask, (q - x0) * (g - g0), 0.0), axis=0)

    sy_fin = (sy == sy) & (tl.abs(sy) < 1.0e38)
    recip = 1.0 / tl.where(sy > 0.0, sy, 1.0)
    rec_fin = (recip == recip) & (tl.abs(recip) < 1.0e38)
    commit = (~backtrack) & (curv != 0) & (sy > 0.0) & sy_fin & (recip > 0.0) & rec_fin
    slot = tl.where((head >= 0) & (head < M), head, 0)

    for d0 in range(0, D, TILE_D):
        d = d0 + tl.arange(0, TILE_D)
        mask = d < D
        bd = b * D + d
        q = tl.load(q_ptr + bd, mask=mask, other=0.0)
        g = tl.load(grad_ptr + bd, mask=mask, other=0.0)
        x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
        g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)
        slot_off = (slot * B + b) * D + d
        tl.store(s_ptr + slot_off, q - x0, mask=mask & commit)
        tl.store(y_ptr + slot_off, g - g0, mask=mask & commit)
        tl.store(x0_ptr + bd, tl.where(backtrack, x0, q), mask=mask)
        tl.store(g0_ptr + bd, tl.where(backtrack, g0, g), mask=mask)

    tl.store(rho_ptr + slot * B + b, recip, mask=commit)
    c_inc = tl.where(commit, 1, 0)
    tl.store(head_ptr + b, ((head + c_inc) % M).to(head_ptr.dtype.element_ty))
    tl.store(count_ptr + b, tl.minimum(count + c_inc, M).to(count_ptr.dtype.element_ty))


@triton.jit
def _lbfgs_v090_twoloop_large_kernel(
    q_ptr, grad_ptr,          # [B, D]
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B] (already committed by Pass 1 -> ZERO RAW!)
    head_ptr, count_ptr,      # [B]
    ls_stat_ptr,              # [B]
    dir_ptr,                  # [B, D]
    scales_ptr,               # [M_LS]
    beta_ptr,                 # [B]
    step_max_ptr,             # [D]
    cand_ptr,                 # [B, M_LS, D]
    eps,
    B: tl.constexpr, M: tl.constexpr, TILE_M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    M_LS: tl.constexpr, SCALE_STEP: tl.constexpr, GEOMETRIC: tl.constexpr,
):
    """Pass 2 of large-D (512 < D <= 4096) L-BFGS: only r, sk, yk live in UB (<=48 KB at D=4096!)."""
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d
    mi = tl.arange(0, TILE_M)

    new_head = tl.load(head_ptr + b).to(tl.int32)
    new_count = tl.load(count_ptr + b).to(tl.int32)
    ls_stat = tl.load(ls_stat_ptr + b).to(tl.int32)
    backtrack = ls_stat == 5

    r = tl.load(grad_ptr + bd, mask=mask, other=0.0)
    alpha_vec = tl.zeros([TILE_M], dtype=tl.float32)

    for k in range(0, M):
        logical = (new_head - 1 - k + M) % M
        active_k = k < new_count
        mk_act = mask & active_k
        off = (logical * B + b) * D + d
        sk = tl.load(s_ptr + off, mask=mk_act, other=0.0)
        yk = tl.load(y_ptr + off, mask=mk_act, other=0.0)
        rk = tl.load(rho_ptr + logical * B + b, mask=active_k, other=0.0)
        ak = rk * tl.sum(tl.where(mask, sk * r, 0.0), axis=0)
        r = r - ak * yk
        alpha_vec = tl.where(mi == k, ak, alpha_vec)

    l0 = (new_head - 1 + M) % M
    active0 = new_count > 0
    off0 = (l0 * B + b) * D + d
    y0 = tl.load(y_ptr + off0, mask=mask, other=0.0)
    yy = tl.sum(tl.where(mask, y0 * y0, 0.0), axis=0)
    if GEOMETRIC:
        s0 = tl.load(s_ptr + off0, mask=mask, other=0.0)
        ss = tl.sum(tl.where(mask, s0 * s0, 0.0), axis=0)
        ratio = tl.where(yy > 0.0, ss / yy, -1.0)
        gamma_raw = tl.where(ratio > 0.0, tl.sqrt(tl.maximum(ratio, 0.0)), -1.0)
    else:
        rho0 = tl.where(active0, tl.load(rho_ptr + l0 * B + b), 0.0)
        denom = rho0 * yy
        gamma_raw = tl.where(denom > 0.0, 1.0 / denom, -1.0)
    g_ok = active0 & (gamma_raw == gamma_raw) & (tl.abs(gamma_raw) < 1.0e38) & (gamma_raw > 0.0)
    gamma = tl.where(g_ok, gamma_raw, eps)
    r = r * gamma

    for _rev in range(0, M):
        k = (M - 1) - _rev
        logical = (new_head - 1 - k + M) % M
        active_k = k < new_count
        mk_act = mask & active_k
        off = (logical * B + b) * D + d
        sk = tl.load(s_ptr + off, mask=mk_act, other=0.0)
        yk = tl.load(y_ptr + off, mask=mk_act, other=0.0)
        rk = tl.load(rho_ptr + logical * B + b, mask=active_k, other=0.0)
        ak = tl.sum(tl.where(mi == k, alpha_vec, 0.0), axis=0)
        corr = ak - rk * tl.sum(tl.where(mask, yk * r, 0.0), axis=0)
        r = r + corr * sk

    if SCALE_STEP:
        smax = tl.load(step_max_ptr + d, mask=mask, other=1.0)
        ratio_s = tl.where(mask, tl.abs(r) / smax, 0.0)
        max_r = tl.maximum(tl.max(ratio_s, axis=0), 1.0)
        r = r / max_r

    old_dir = tl.load(dir_ptr + bd, mask=mask, other=0.0)
    new_dir = tl.where(backtrack, old_dir, -r)
    tl.store(dir_ptr + bd, new_dir, mask=mask)

    q = tl.load(q_ptr + bd, mask=mask, other=0.0)
    bv = tl.load(beta_ptr + b)
    for j in range(0, M_LS):
        sc = tl.load(scales_ptr + j)
        cand = q + (bv * sc) * new_dir
        tl.store(cand_ptr + (b * M_LS + j) * D + d, cand, mask=mask)


@triton.jit
def _v090_wolfe_search_kernel(
    x_set_ptr,   # [B, M_LS, D]
    c_ptr,       # [B, M_LS]
    g_x_ptr,     # [B, M_LS, D]
    step_ptr,    # [B, D]
    base_x_ptr,  # [B, D] (iteration_state.exploration_action)
    base_c_ptr,  # [B]    (iteration_state.exploration_cost)
    base_g_ptr,  # [B, D] (iteration_state.exploration_gradient)
    scale_ptr,   # [M_LS]
    beta_ptr,    # [B]
    sel_x_ptr,   # [B, D]
    sel_c_ptr,   # [B]
    sel_g_ptr,   # [B, D]
    sel_idx_ptr, # [B, M_LS] int32
    exp_x_ptr,   # [B, D]
    exp_c_ptr,   # [B]
    exp_g_ptr,   # [B, D]
    exp_idx_ptr, # [B, M_LS] int32
    out_loc_ptr, # [B] int32 (exploration_index or -1)
    out_st_ptr,  # [B] int32 (LineSearchStatus)
    out_cv_ptr,  # [B] int8  (curvature_update_valid)
    c1, c2,
    M_LS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    MODE: tl.constexpr,       # 0=wolfe, 1=strong, 2=approx_wolfe, 3=approx_strong
    BACKTRACK: tl.constexpr,
    FUSE_POST: tl.constexpr = False,
):
    """Exact 1-kernel v0.9.0 Wolfe line search replacing ~45 tiny PyTorch ops per iteration."""
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d

    step = tl.load(step_ptr + bd, mask=mask, other=0.0)
    bx = tl.load(base_x_ptr + bd, mask=mask, other=0.0)
    bc = tl.load(base_c_ptr + b)
    bg = tl.load(base_g_ptr + bd, mask=mask, other=0.0)
    g_step = tl.sum(tl.where(mask, bg * step, 0.0), axis=0)
    g_step_fin = (g_step == g_step) & (tl.abs(g_step) < 1.0e38)
    beta_b = tl.load(beta_ptr + b) if BACKTRACK else 1.0

    best_sw = -1.0
    wolfe_j = 0
    has_w = 0
    best_sa = -1.0
    arm_j = 0
    has_a = 0

    for j in range(0, M_LS):
        cj = tl.load(c_ptr + b * M_LS + j)
        scj = tl.load(scale_ptr + j)
        gj = tl.load(g_x_ptr + (b * M_LS + j) * D + d, mask=mask, other=0.0)
        g_full = tl.sum(tl.where(mask, gj * step, 0.0), axis=0)

        arm_sc = (beta_b * scj) if BACKTRACK else scj
        arm = cj <= (bc + c1 * arm_sc * g_step)
        if BACKTRACK:
            cj_fin = (cj == cj) & (tl.abs(cj) < 1.0e38)
            gf_fin = (g_full == g_full) & (tl.abs(g_full) < 1.0e38)
            arm = arm & cj_fin & gf_fin & g_step_fin & (g_step < 0.0) & (cj < bc)

        if (MODE == 0) or (MODE == 2):
            w2 = g_full >= (c2 * g_step)
        else:
            w2 = tl.abs(g_full) <= (c2 * tl.abs(g_step))
        wf = arm & w2

        # Match torch.max(where(cond, scj, 0.0)) tie-breaking (strictly > on first max)
        sw = tl.where(wf, scj, 0.0)
        sa = tl.where(arm, scj, 0.0)
        upd_w = sw > best_sw
        best_sw = tl.where(upd_w, sw, best_sw)
        wolfe_j = tl.where(upd_w, j, wolfe_j)
        has_w = tl.where(wf, 1, has_w)

        upd_a = sa > best_sa
        best_sa = tl.where(upd_a, sa, best_sa)
        arm_j = tl.where(upd_a, j, arm_j)
        has_a = tl.where(arm, 1, has_a)

    hw = has_w != 0
    ha = has_a != 0
    fb_j = 1 if M_LS > 1 else 0

    if MODE == 1:
        exp_j = wolfe_j
        choose_exp = hw
        status = tl.where(hw, 1, 0)
    elif BACKTRACK:
        exp_j = tl.where(hw, wolfe_j, arm_j)
        choose_exp = hw | ha
        status = tl.where(hw, 1, tl.where(ha, 2, 0))
    elif MODE == 0:
        exp_j = tl.where(hw, wolfe_j, arm_j)
        choose_exp = hw | ha
        status = tl.where(hw, 1, tl.where(ha, 2, 0))
    else:
        # ApproxWolfe / ApproxStrongWolfe
        exp_j = tl.where(hw, wolfe_j, tl.where(ha, arm_j, fb_j))
        choose_exp = 1 == 1
        status = tl.where(hw, 1, tl.where(ha, 2, 4))

    if BACKTRACK:
        sel_j = exp_j
        choose_sel = choose_exp
    else:
        sel_j = wolfe_j
        choose_sel = hw

    sel_flat = b * M_LS + sel_j
    exp_flat = b * M_LS + exp_j

    tx_s = tl.load(x_set_ptr + sel_flat * D + d, mask=mask, other=0.0)
    tg_s = tl.load(g_x_ptr + sel_flat * D + d, mask=mask, other=0.0)
    tc_s = tl.load(c_ptr + sel_flat)
    tl.store(sel_x_ptr + bd, tl.where(choose_sel, tx_s, bx), mask=mask)
    tl.store(sel_g_ptr + bd, tl.where(choose_sel, tg_s, bg), mask=mask)
    tl.store(sel_c_ptr + b, tl.where(choose_sel, tc_s, bc))

    tx_e = tl.load(x_set_ptr + exp_flat * D + d, mask=mask, other=0.0)
    tg_e = tl.load(g_x_ptr + exp_flat * D + d, mask=mask, other=0.0)
    tc_e = tl.load(c_ptr + exp_flat)
    tl.store(exp_x_ptr + bd, tl.where(choose_exp, tx_e, bx), mask=mask)
    tl.store(exp_g_ptr + bd, tl.where(choose_exp, tg_e, bg), mask=mask)
    tl.store(exp_c_ptr + b, tl.where(choose_exp, tc_e, bc))

    out_sel_i = tl.where(choose_sel, sel_flat, -1)
    out_exp_i = tl.where(choose_exp, exp_flat, -1)
    for j in range(0, M_LS):
        tl.store(sel_idx_ptr + b * M_LS + j, out_sel_i)
        tl.store(exp_idx_ptr + b * M_LS + j, out_exp_i)

    if FUSE_POST and BACKTRACK:
        tl.store(beta_ptr + b, tl.where(choose_exp, 1.0, beta_b * 0.1))
        status = tl.where(choose_exp, status, 5)
    tl.store(out_loc_ptr + b, tl.where(choose_exp, exp_j, -1))
    tl.store(out_st_ptr + b, status)
    tl.store(out_cv_ptr + b, tl.where(choose_exp, 1, 0).to(out_cv_ptr.dtype.element_ty))


@triton.jit
def _v090_wolfe_search_tiled_kernel(
    x_set_ptr, c_ptr, g_x_ptr, step_ptr,
    base_x_ptr, base_c_ptr, base_g_ptr,
    scale_ptr, beta_ptr,
    sel_x_ptr, sel_c_ptr, sel_g_ptr, sel_idx_ptr,
    exp_x_ptr, exp_c_ptr, exp_g_ptr, exp_idx_ptr,
    out_loc_ptr, out_st_ptr, out_cv_ptr,
    c1, c2,
    M_LS: tl.constexpr, D: tl.constexpr, TILE_D: tl.constexpr,
    MODE: tl.constexpr,
    BACKTRACK: tl.constexpr,
    FUSE_POST: tl.constexpr = False,
):
    """Exact 1-kernel tiled v0.9.0 Wolfe line search for unlimited D (>512)."""
    b = tl.program_id(0)
    bc = tl.load(base_c_ptr + b)
    g_step = 0.0
    for d0 in range(0, D, TILE_D):
        d = d0 + tl.arange(0, TILE_D)
        mask = d < D
        bd = b * D + d
        step = tl.load(step_ptr + bd, mask=mask, other=0.0)
        bg = tl.load(base_g_ptr + bd, mask=mask, other=0.0)
        g_step = g_step + tl.sum(tl.where(mask, bg * step, 0.0), axis=0)
    g_step_fin = (g_step == g_step) & (tl.abs(g_step) < 1.0e38)
    beta_b = tl.load(beta_ptr + b) if BACKTRACK else 1.0

    best_sw = -1.0
    wolfe_j = 0
    has_w = 0
    best_sa = -1.0
    arm_j = 0
    has_a = 0

    for j in range(0, M_LS):
        cj = tl.load(c_ptr + b * M_LS + j)
        scj = tl.load(scale_ptr + j)
        g_full = 0.0
        for d0 in range(0, D, TILE_D):
            d = d0 + tl.arange(0, TILE_D)
            mask = d < D
            step = tl.load(step_ptr + b * D + d, mask=mask, other=0.0)
            gj = tl.load(g_x_ptr + (b * M_LS + j) * D + d, mask=mask, other=0.0)
            g_full = g_full + tl.sum(tl.where(mask, gj * step, 0.0), axis=0)

        arm_sc = (beta_b * scj) if BACKTRACK else scj
        arm = cj <= (bc + c1 * arm_sc * g_step)
        if BACKTRACK:
            cj_fin = (cj == cj) & (tl.abs(cj) < 1.0e38)
            gf_fin = (g_full == g_full) & (tl.abs(g_full) < 1.0e38)
            arm = arm & cj_fin & gf_fin & g_step_fin & (g_step < 0.0) & (cj < bc)

        if (MODE == 0) or (MODE == 2):
            w2 = g_full >= (c2 * g_step)
        else:
            w2 = tl.abs(g_full) <= (c2 * tl.abs(g_step))
        wf = arm & w2

        sw = tl.where(wf, scj, 0.0)
        sa = tl.where(arm, scj, 0.0)
        upd_w = sw > best_sw
        best_sw = tl.where(upd_w, sw, best_sw)
        wolfe_j = tl.where(upd_w, j, wolfe_j)
        has_w = tl.where(wf, 1, has_w)

        upd_a = sa > best_sa
        best_sa = tl.where(upd_a, sa, best_sa)
        arm_j = tl.where(upd_a, j, arm_j)
        has_a = tl.where(arm, 1, has_a)

    hw = has_w != 0
    ha = has_a != 0
    fb_j = 1 if M_LS > 1 else 0

    if MODE == 1:
        exp_j = wolfe_j; choose_exp = hw; status = tl.where(hw, 1, 0)
    elif BACKTRACK:
        exp_j = tl.where(hw, wolfe_j, arm_j); choose_exp = hw | ha; status = tl.where(hw, 1, tl.where(ha, 2, 0))
    elif MODE == 0:
        exp_j = tl.where(hw, wolfe_j, arm_j); choose_exp = hw | ha; status = tl.where(hw, 1, tl.where(ha, 2, 0))
    else:
        exp_j = tl.where(hw, wolfe_j, tl.where(ha, arm_j, fb_j)); choose_exp = 1 == 1; status = tl.where(hw, 1, tl.where(ha, 2, 4))

    if BACKTRACK:
        sel_j = exp_j; choose_sel = choose_exp
    else:
        sel_j = wolfe_j; choose_sel = hw

    sel_flat = b * M_LS + sel_j
    exp_flat = b * M_LS + exp_j
    tl.store(sel_c_ptr + b, tl.where(choose_sel, tl.load(c_ptr + sel_flat), bc))
    tl.store(exp_c_ptr + b, tl.where(choose_exp, tl.load(c_ptr + exp_flat), bc))

    for d0 in range(0, D, TILE_D):
        d = d0 + tl.arange(0, TILE_D)
        mask = d < D
        bd = b * D + d
        bx = tl.load(base_x_ptr + bd, mask=mask, other=0.0)
        bg = tl.load(base_g_ptr + bd, mask=mask, other=0.0)
        tx_s = tl.load(x_set_ptr + sel_flat * D + d, mask=mask, other=0.0)
        tg_s = tl.load(g_x_ptr + sel_flat * D + d, mask=mask, other=0.0)
        tl.store(sel_x_ptr + bd, tl.where(choose_sel, tx_s, bx), mask=mask)
        tl.store(sel_g_ptr + bd, tl.where(choose_sel, tg_s, bg), mask=mask)
        tx_e = tl.load(x_set_ptr + exp_flat * D + d, mask=mask, other=0.0)
        tg_e = tl.load(g_x_ptr + exp_flat * D + d, mask=mask, other=0.0)
        tl.store(exp_x_ptr + bd, tl.where(choose_exp, tx_e, bx), mask=mask)
        tl.store(exp_g_ptr + bd, tl.where(choose_exp, tg_e, bg), mask=mask)

    out_sel_i = tl.where(choose_sel, sel_flat, -1)
    out_exp_i = tl.where(choose_exp, exp_flat, -1)
    for j in range(0, M_LS):
        tl.store(sel_idx_ptr + b * M_LS + j, out_sel_i)
        tl.store(exp_idx_ptr + b * M_LS + j, out_exp_i)

    if FUSE_POST and BACKTRACK:
        tl.store(beta_ptr + b, tl.where(choose_exp, 1.0, beta_b * 0.1))
        status = tl.where(choose_exp, status, 5)
    tl.store(out_loc_ptr + b, tl.where(choose_exp, exp_j, -1))
    tl.store(out_st_ptr + b, status)
    tl.store(out_cv_ptr + b, tl.where(choose_exp, 1, 0).to(out_cv_ptr.dtype.element_ty))


@triton.jit
def _v090_lm_step_ub_kernel(
    jac_ptr,       # [B, M, D]
    grad_ptr,      # [B, D]
    damp_ptr,      # [B]
    pos_ptr,       # [B, D]
    next_pos_ptr,  # [B, D] write-only
    pred_red_ptr,  # [B] write-only
    M: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,  # next_power_of_2(D) <= 16
    HAS_EXTRA_DIAG: tl.constexpr = False,
):
    """Wave 2B 1-kernel UB-resident SeedIK Levenberg-Marquardt step (D <= 16):
    J^T J + damp*I -> Cholesky L L^T -> Fwd/Bwd solve -> next_position + predicted_reduction!
    Replaces bmm + cholesky + 2x solve_triangular + ~10 ops inside IK's LM graph!"""
    b = tl.program_id(0)
    r = tl.arange(0, TD)
    c = tl.arange(0, TD)
    md = r < D
    damp = tl.load(damp_ptr + b)
    g = tl.load(grad_ptr + b * D + r, mask=md, other=0.0)
    pos = tl.load(pos_ptr + b * D + r, mask=md, other=0.0)

    # Accumulate normal matrix A = J^T J + damp*I (+ extra_diag_sq) in UB [TD, TD]
    jbase = b * M * D
    if HAS_EXTRA_DIAG:
        ed = tl.load(jac_ptr + jbase + (M - 1) * D + r, mask=md, other=0.0)
        A = tl.where(r[:, None] == c[None, :], tl.where(r[:, None] < D, damp + ed[:, None], 1.0), 0.0)
        for m in range(0, M - 1):
            jm = tl.load(jac_ptr + jbase + m * D + r, mask=md, other=0.0)
            A = A + jm[:, None] * jm[None, :]
    else:
        A = tl.where(r[:, None] == c[None, :], tl.where(r[:, None] < D, damp, 1.0), 0.0)
        for m in range(0, M):
            jm = tl.load(jac_ptr + jbase + m * D + r, mask=md, other=0.0)
            A = A + jm[:, None] * jm[None, :]

    # Exact lower-triangular Cholesky L in UB [TD, TD]
    L = tl.zeros([TD, TD], dtype=tl.float32)
    for k in range(0, D):
        mk = r == k
        col_k = tl.sum(tl.where(c[None, :] == k, A, 0.0), axis=1)
        prev = tl.sum(tl.where(c[None, :] < k, L * tl.sum(tl.where(mk[:, None], L, 0.0), axis=0)[None, :], 0.0), axis=1)
        diff = col_k - prev
        diag_k = tl.sqrt(tl.maximum(tl.sum(tl.where(mk, diff, 0.0), axis=0), 1.0e-20))
        l_col = tl.where(r == k, diag_k, tl.where((r > k) & md, diff / diag_k, 0.0))
        L = tl.where(c[None, :] == k, l_col[:, None], L)

    # Forward substitution: L @ z = -g
    rhs = -g
    z = tl.zeros([TD], dtype=tl.float32)
    for i in range(0, D):
        row_i = tl.sum(tl.where(r[:, None] == i, L, 0.0), axis=0)
        diag_i = tl.sum(tl.where(c == i, row_i, 0.0), axis=0)
        dot_i = tl.sum(tl.where(c < i, row_i * z, 0.0), axis=0)
        bi = tl.sum(tl.where(r == i, rhs, 0.0), axis=0)
        zi = (bi - dot_i) / diag_i
        z = tl.where(c == i, zi, z)

    # Backward substitution: L^T @ delta = z
    delta = tl.zeros([TD], dtype=tl.float32)
    for rev in range(0, D):
        i = (D - 1) - rev
        col_i = tl.sum(tl.where(c[None, :] == i, L, 0.0), axis=1)
        diag_i = tl.sum(tl.where(r == i, col_i, 0.0), axis=0)
        dot_i = tl.sum(tl.where(r > i, col_i * delta, 0.0), axis=0)
        zi = tl.sum(tl.where(c == i, z, 0.0), axis=0)
        di = (zi - dot_i) / diag_i
        delta = tl.where(r == i, di, delta)

    tl.store(next_pos_ptr + b * D + r, pos + delta, mask=md)
    pred_red = 0.5 * tl.sum(tl.where(md, delta * (damp * delta - g), 0.0), axis=0)
    tl.store(pred_red_ptr + b, pred_red)


@triton.jit
def _v090_lm_chol_solve_ub_kernel(
    a_ptr,         # [B, D, D] precomputed J^T J via Ascend Cube torch.bmm!
    grad_ptr,      # [B, D]
    damp_ptr,      # [B]
    pos_ptr,       # [B, D]
    jac_diag_ptr,  # [B, M_TOT, D] (last row M_TOT-1 = extra_diag_sq when HAS_EXTRA_DIAG)
    next_pos_ptr,  # [B, D] write-only
    pred_red_ptr,  # [B] write-only
    D: tl.constexpr,
    TD: tl.constexpr,  # next_power_of_2(D) <= 64 (32 KB UB for A + L!)
    M_TOT: tl.constexpr = 1,
    HAS_EXTRA_DIAG: tl.constexpr = False,
):
    """General UB-resident Cholesky + Fwd/Bwd solve for SeedIK LM up to D <= 64 (arbitrary M!)."""
    b = tl.program_id(0)
    r = tl.arange(0, TD)
    c = tl.arange(0, TD)
    md = r < D
    m2 = md[:, None] & (c[None, :] < D)
    damp = tl.load(damp_ptr + b)
    g = tl.load(grad_ptr + b * D + r, mask=md, other=0.0)
    pos = tl.load(pos_ptr + b * D + r, mask=md, other=0.0)

    A = tl.load(a_ptr + b * D * D + r[:, None] * D + c[None, :], mask=m2, other=0.0)
    if HAS_EXTRA_DIAG:
        ed = tl.load(jac_diag_ptr + b * M_TOT * D + (M_TOT - 1) * D + r, mask=md, other=0.0)
        A = A + tl.where(r[:, None] == c[None, :], tl.where(r[:, None] < D, damp + ed[:, None], 1.0), 0.0)
    else:
        A = A + tl.where(r[:, None] == c[None, :], tl.where(r[:, None] < D, damp, 1.0), 0.0)

    L = tl.zeros([TD, TD], dtype=tl.float32)
    for k in range(0, D):
        mk = r == k
        col_k = tl.sum(tl.where(c[None, :] == k, A, 0.0), axis=1)
        prev = tl.sum(tl.where(c[None, :] < k, L * tl.sum(tl.where(mk[:, None], L, 0.0), axis=0)[None, :], 0.0), axis=1)
        diff = col_k - prev
        diag_k = tl.sqrt(tl.maximum(tl.sum(tl.where(mk, diff, 0.0), axis=0), 1.0e-20))
        l_col = tl.where(r == k, diag_k, tl.where((r > k) & md, diff / diag_k, 0.0))
        L = tl.where(c[None, :] == k, l_col[:, None], L)

    rhs = -g
    z = tl.zeros([TD], dtype=tl.float32)
    for i in range(0, D):
        row_i = tl.sum(tl.where(r[:, None] == i, L, 0.0), axis=0)
        diag_i = tl.sum(tl.where(c == i, row_i, 0.0), axis=0)
        dot_i = tl.sum(tl.where(c < i, row_i * z, 0.0), axis=0)
        bi = tl.sum(tl.where(r == i, rhs, 0.0), axis=0)
        zi = (bi - dot_i) / diag_i
        z = tl.where(c == i, zi, z)

    delta = tl.zeros([TD], dtype=tl.float32)
    for rev in range(0, D):
        i = (D - 1) - rev
        col_i = tl.sum(tl.where(c[None, :] == i, L, 0.0), axis=1)
        diag_i = tl.sum(tl.where(r == i, col_i, 0.0), axis=0)
        dot_i = tl.sum(tl.where(r > i, col_i * delta, 0.0), axis=0)
        zi = tl.sum(tl.where(c == i, z, 0.0), axis=0)
        di = (zi - dot_i) / diag_i
        delta = tl.where(r == i, di, delta)

    tl.store(next_pos_ptr + b * D + r, pos + delta, mask=md)
    pred_red = 0.5 * tl.sum(tl.where(md, delta * (damp * delta - g), 0.0), axis=0)
    tl.store(pred_red_ptr + b, pred_red)



@triton.jit
def _v090_lm_chol_solve_kb_kernel(
    a_ptr,         # [B, D, D] symmetric SPD (J_pose^T J_pose)
    grad_ptr,      # [B, D]
    damp_ptr,      # [B]
    pos_ptr,       # [B, D]
    jac_diag_ptr,  # [B, M_TOT, D] (row M_TOT-1 = diag_sq when HAS_EXTRA_DIAG)
    l_ws_ptr,      # [D, B, TD] workspace
    l_diag_ptr,    # [D, D, B] workspace
    z_ws_ptr,      # [D, B] workspace
    next_pos_ptr,  # [B, D] write-only
    pred_red_ptr,  # [B] write-only
    B,
    D: tl.constexpr,
    TD: tl.constexpr,
    KB: tl.constexpr,
    M_TOT: tl.constexpr = 1,
    HAS_EXTRA_DIAG: tl.constexpr = False,
):
    """Pillar 4+5B: KB-Batched Left-Looking Column Cholesky + Column-SAXPY Solve (16 < D <= 64).
    Supports fused compact diagonal row (extra_diag_sq) and uses exact `col / diag` division!"""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    mb = b < B
    r = tl.arange(0, TD)
    md = r < D
    m2 = mb[:, None] & md[None, :]
    damp = tl.load(damp_ptr + b, mask=mb, other=1.0)
    b_td = B * TD

    if HAS_EXTRA_DIAG:
        ed_vec = tl.load(jac_diag_ptr + b[:, None] * (M_TOT * D) + (M_TOT - 1) * D + r[None, :], mask=m2, other=0.0)
    else:
        ed_vec = tl.zeros([KB, TD], dtype=tl.float32)

    for k in range(0, D):
        col = tl.load(a_ptr + b[:, None] * (D * D) + k * D + r[None, :], mask=m2, other=0.0)
        if HAS_EXTRA_DIAG:
            col = tl.where(r[None, :] == k, col + damp[:, None] + ed_vec, col)
        else:
            col = tl.where(r[None, :] == k, col + damp[:, None], col)
        for j in range(0, k):
            lj = tl.load(l_ws_ptr + j * b_td + b[:, None] * TD + r[None, :], mask=mb[:, None], other=0.0)
            lj_k = tl.load(l_diag_ptr + (j * D + k) * B + b, mask=mb, other=0.0)
            col = col - lj_k[:, None] * lj
        diag_sq = tl.sum(tl.where(r[None, :] == k, col, 0.0), axis=1)
        diag = tl.sqrt(tl.maximum(diag_sq, 1.0e-20))
        lk = tl.where(r[None, :] == k, diag[:, None], tl.where((r[None, :] > k) & md[None, :], col / diag[:, None], 0.0))
        tl.store(l_ws_ptr + k * b_td + b[:, None] * TD + r[None, :], lk, mask=mb[:, None])
        tl.store(l_diag_ptr + (k * D + r[:, None]) * B + b[None, :], tl.trans(lk), mask=md[:, None] & mb[None, :])

    g = tl.load(grad_ptr + b[:, None] * D + r[None, :], mask=m2, other=0.0)
    rhs = -g
    for k in range(0, D):
        rk = tl.sum(tl.where(r[None, :] == k, rhs, 0.0), axis=1)
        dk = tl.load(l_diag_ptr + (k * D + k) * B + b, mask=mb, other=1.0)
        zk = rk / dk
        tl.store(z_ws_ptr + k * B + b, zk, mask=mb)
        lk = tl.load(l_ws_ptr + k * b_td + b[:, None] * TD + r[None, :], mask=mb[:, None], other=0.0)
        rhs = tl.where(r[None, :] > k, rhs - zk[:, None] * lk, rhs)

    delta = tl.zeros([KB, TD], dtype=tl.float32)
    for rev in range(0, D):
        k = (D - 1) - rev
        lk = tl.load(l_ws_ptr + k * b_td + b[:, None] * TD + r[None, :], mask=mb[:, None], other=0.0)
        dk = tl.load(l_diag_ptr + (k * D + k) * B + b, mask=mb, other=1.0)
        zk = tl.load(z_ws_ptr + k * B + b, mask=mb, other=0.0)
        dot = tl.sum(tl.where(r[None, :] > k, lk * delta, 0.0), axis=1)
        del_k = (zk - dot) / dk
        delta = tl.where(r[None, :] == k, del_k[:, None], delta)

    pos = tl.load(pos_ptr + b[:, None] * D + r[None, :], mask=m2, other=0.0)
    tl.store(next_pos_ptr + b[:, None] * D + r[None, :], pos + delta, mask=m2)
    pred_red = 0.5 * tl.sum(tl.where(m2, delta * (damp[:, None] * delta - g), 0.0), axis=1)
    tl.store(pred_red_ptr + b, pred_red, mask=mb)


@triton.jit
def _seed_ik_joint_limit_diag_kb_kernel(
    q_ptr, amin_ptr, amax_ptr,
    cur_q_ptr, vlo_ptr, vhi_ptr, dt_ptr,
    out_jte_ptr,     # [B, D]
    out_diag_sq_ptr, # [B, 1, D] (compact diagonal^2 â€” 35x less memory than [B, D, D]!)
    out_err_ptr,     # [B]
    B,
    weight,
    VEL_CLAMP: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    KB: tl.constexpr,
):
    """Pillar 5B: KB-batched SeedIK joint-limit residual + compact 1-row diag^2 (zero [B,D,D] matrix!)."""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    r = tl.arange(0, TD)
    mb = b < B
    md = r < D
    m2 = mb[:, None] & md[None, :]
    off = b[:, None] * D + r[None, :]

    q = tl.load(q_ptr + off, mask=m2, other=0.0)
    amin = tl.load(amin_ptr + r, mask=md, other=-1.0e30)[None, :]
    amax = tl.load(amax_ptr + r, mask=md, other=1.0e30)[None, :]
    if VEL_CLAMP:
        cq = tl.load(cur_q_ptr + off, mask=m2, other=0.0)
        dt = tl.load(dt_ptr + b, mask=mb, other=0.0)[:, None]
        vlo = tl.load(vlo_ptr + r, mask=md, other=-1.0e30)[None, :]
        vhi = tl.load(vhi_ptr + r, mask=md, other=1.0e30)[None, :]
        amin = tl.maximum(amin, cq + vlo * dt)
        amax = tl.minimum(amax, cq + vhi * dt)

    uv = tl.maximum(q - amax, 0.0)
    lv = tl.maximum(amin - q, 0.0)
    err = weight * (lv + uv)
    diag = weight * (tl.where(lv > 0.0, -1.0, 0.0) + tl.where(uv > 0.0, 1.0, 0.0))
    tl.store(out_jte_ptr + off, diag * err, mask=m2)
    tl.store(out_diag_sq_ptr + off, diag * diag, mask=m2)
    tl.store(out_err_ptr + b, 0.5 * tl.sum(tl.where(m2, err * err, 0.0), axis=1), mask=mb)


@triton.jit
def _seed_ik_reduce_pose_kb_kernel(
    lin_ptr, ori_ptr, cost_ptr,
    out_pos_ptr, out_ori_ptr, out_err_ptr,
    B, L: tl.constexpr, TL: tl.constexpr, C2L: tl.constexpr, TC: tl.constexpr, KB: tl.constexpr,
):
    """Pillar 5C: 1-kernel fused SeedIKErrorCalculator._reduce_pose_errors."""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    mb = b < B
    li = tl.arange(0, TL)
    ml = li < L
    m_l = mb[:, None] & ml[None, :]
    pd = tl.load(lin_ptr + b[:, None] * L + li[None, :], mask=m_l, other=-1.0e30)
    od = tl.load(ori_ptr + b[:, None] * L + li[None, :], mask=m_l, other=-1.0e30)
    tl.store(out_pos_ptr + b, tl.max(tl.where(ml[None, :], pd, -1.0e30), axis=1), mask=mb)
    tl.store(out_ori_ptr + b, tl.max(tl.where(ml[None, :], od, -1.0e30), axis=1), mask=mb)

    ci = tl.arange(0, TC)
    mc = ci < C2L
    m_c = mb[:, None] & mc[None, :]
    cv = tl.load(cost_ptr + b[:, None] * C2L + ci[None, :], mask=m_c, other=0.0)
    tl.store(out_err_ptr + b, tl.sum(tl.where(m_c, cv, 0.0), axis=1), mask=mb)


@triton.jit
def _seed_ik_scale_and_cat_jac_kernel(
    raw_jac_ptr,    # [B, M_POSE, D]
    row_scale_ptr,  # [M_POSE]
    diag_sq_ptr,    # [B, D]
    out_jac_ptr,    # [B, M_POSE + 1, D]
    B,
    M_POSE: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    KB: tl.constexpr,
):
    """Pillar 5B: Fuses _scale_pose_jacobian + compact 1-row diag concat in ONE single pass!"""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    m = tl.program_id(1)
    d = tl.arange(0, TD)
    mb = b < B
    md = d < D
    m2 = mb[:, None] & md[None, :]
    m_out = M_POSE + 1
    out_off = (b[:, None] * m_out + m) * D + d[None, :]
    if m < M_POSE:
        sc = tl.load(row_scale_ptr + m)
        v = tl.load(raw_jac_ptr + (b[:, None] * M_POSE + m) * D + d[None, :], mask=m2, other=0.0) * sc
        tl.store(out_jac_ptr + out_off, v, mask=m2)
    else:
        dsq = tl.load(diag_sq_ptr + b[:, None] * D + d[None, :], mask=m2, other=0.0)
        tl.store(out_jac_ptr + out_off, dsq, mask=m2)


@triton.jit
def _seed_ik_state_update_kb_kernel(
    cur_q_ptr, cand_q_ptr,           # [B, D]
    cur_jte_ptr, cand_jte_ptr,       # [B, D]
    cur_err_ptr, cand_err_ptr,       # [B]
    cur_pos_ptr, cand_pos_ptr,       # [B]
    cur_ori_ptr, cand_ori_ptr,       # [B]
    cur_damp_ptr, pred_red_ptr,      # [B]
    amin_ptr, amax_ptr,              # [D]
    out_q_ptr, out_jte_ptr,          # [B, D]
    out_err_ptr, out_pos_ptr, out_ori_ptr, out_damp_ptr,  # [B]
    out_acc_ptr, out_succ_ptr,       # [B] uint8/bool
    B,
    rho_min, lam_fac, lam_min, lam_max, pos_tol, ori_tol,
    CHECK_JLIM: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    KB: tl.constexpr,
):
    """Pillar 5C: Fuses ALL ~28 ops of SeedIterationStateManager.update_iteration_state into 1 kernel!"""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    d = tl.arange(0, TD)
    mb = b < B
    md = d < D
    m2 = mb[:, None] & md[None, :]
    off = b[:, None] * D + d[None, :]

    old_e = tl.load(cur_err_ptr + b, mask=mb, other=0.0)
    new_e = tl.load(cand_err_ptr + b, mask=mb, other=0.0)
    pred = tl.load(pred_red_ptr + b, mask=mb, other=0.0)
    act = old_e - new_e
    ratio = act / (pred + 1.0e-8)
    pred_fin = (pred == pred) & (tl.abs(pred) <= 3.4028234e38)
    rat_fin = (ratio == ratio) & (tl.abs(ratio) <= 3.4028234e38)
    valid = (pred > 0.0) & pred_fin & rat_fin & (act >= 0.0)
    trust = tl.where(valid, ratio, -1.0)
    acc = trust >= rho_min

    old_d = tl.load(cur_damp_ptr + b, mask=mb, other=1.0)
    new_d = tl.minimum(tl.maximum(tl.where(acc, old_d / lam_fac, old_d * lam_fac), lam_min), lam_max)

    sel_e = tl.where(acc, new_e, old_e)
    sel_p = tl.where(acc, tl.load(cand_pos_ptr + b, mask=mb, other=0.0), tl.load(cur_pos_ptr + b, mask=mb, other=0.0))
    sel_o = tl.where(acc, tl.load(cand_ori_ptr + b, mask=mb, other=0.0), tl.load(cur_ori_ptr + b, mask=mb, other=0.0))

    acc2 = acc[:, None]
    sel_q = tl.where(acc2, tl.load(cand_q_ptr + off, mask=m2, other=0.0), tl.load(cur_q_ptr + off, mask=m2, other=0.0))
    sel_jte = tl.where(acc2, tl.load(cand_jte_ptr + off, mask=m2, other=0.0), tl.load(cur_jte_ptr + off, mask=m2, other=0.0))

    pose_ok = (sel_p < pos_tol) & (sel_o < ori_tol)
    if CHECK_JLIM:
        amin = tl.load(amin_ptr + d, mask=md, other=-1.0e30)[None, :]
        amax = tl.load(amax_ptr + d, mask=md, other=1.0e30)[None, :]
        viol = m2 & ((sel_q <= amin) | (sel_q >= amax))
        jlim_ok = tl.sum(viol.to(tl.int32), axis=1) == 0
        succ = pose_ok & jlim_ok
    else:
        succ = pose_ok

    tl.store(out_q_ptr + off, sel_q, mask=m2)
    tl.store(out_jte_ptr + off, sel_jte, mask=m2)
    tl.store(out_err_ptr + b, sel_e, mask=mb)
    tl.store(out_pos_ptr + b, sel_p, mask=mb)
    tl.store(out_ori_ptr + b, sel_o, mask=mb)
    tl.store(out_damp_ptr + b, new_d, mask=mb)
    tl.store(out_acc_ptr + b, tl.where(acc, 1, 0).to(out_acc_ptr.dtype.element_ty), mask=mb)
    tl.store(out_succ_ptr + b, tl.where(succ, 1, 0).to(out_succ_ptr.dtype.element_ty), mask=mb)


@triton.jit
def _seed_ik_select_jac_kernel(
    cur_jac_ptr, cand_jac_ptr, acc_ptr, out_jac_ptr,
    B, M: tl.constexpr, D: tl.constexpr, TD: tl.constexpr, KB: tl.constexpr,
):
    """Coalesced 2D jacobian select on compact [B, M, D] (M=25 vs 59 -> 2.4x faster!)."""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    m = tl.program_id(1)
    d = tl.arange(0, TD)
    mb = b < B
    md = d < D
    m2 = mb[:, None] & md[None, :]
    acc = (tl.load(acc_ptr + b, mask=mb, other=0) != 0)[:, None]
    off = (b[:, None] * M + m) * D + d[None, :]
    v = tl.where(acc, tl.load(cand_jac_ptr + off, mask=m2, other=0.0), tl.load(cur_jac_ptr + off, mask=m2, other=0.0))
    tl.store(out_jac_ptr + off, v, mask=m2)


@triton.jit
def _seed_ik_select_jac_kb_flat_kernel(
    cur_ptr, cand_ptr, acc_ptr, out_ptr,
    B, MD: tl.constexpr, KB: tl.constexpr, BLOCK_E: tl.constexpr, N_CHUNKS: tl.constexpr,
):
    """Wave-2 KB-Batched Flat SelectJac: scalar acc[b] reads ONLY chosen tensor (6.6x faster at B=1024!)."""
    b0 = tl.program_id(0) * KB
    ei_base = tl.arange(0, BLOCK_E)
    for kb in range(0, KB):
        b = b0 + kb
        if b < B:
            use_cand = tl.load(acc_ptr + b) != 0
            for c in tl.static_range(0, N_CHUNKS):
                ei = c * BLOCK_E + ei_base
                me = ei < MD
                off = b * MD + ei
                v = tl.load(cand_ptr + off, mask=me, other=0.0) if use_cand else tl.load(cur_ptr + off, mask=me, other=0.0)
                tl.store(out_ptr + off, v, mask=me)


@triton.jit
def _seed_ik_scale_cat_jac_kb_flat_kernel(
    pjac_ptr, rscale_flat_ptr, ediag_ptr, out_ptr,
    B, MPD: tl.constexpr, D: tl.constexpr, TD: tl.constexpr, KB: tl.constexpr, BLOCK_E: tl.constexpr, N_CHUNKS: tl.constexpr,
):
    """Wave-2 KB-Batched Flat Scale+Cat Jac: zero TD padding, coalesced bursts (4.9x faster at B=1024!)."""
    b0 = tl.program_id(0) * KB
    ei_base = tl.arange(0, BLOCK_E)
    di = tl.arange(0, TD)
    md = di < D
    for c in tl.static_range(0, N_CHUNKS):
        ei = c * BLOCK_E + ei_base
        me = ei < MPD
        sc = tl.load(rscale_flat_ptr + ei, mask=me, other=0.0)
        for kb in range(0, KB):
            b = b0 + kb
            if b < B:
                v = tl.load(pjac_ptr + b * MPD + ei, mask=me, other=0.0)
                tl.store(out_ptr + b * (MPD + D) + ei, v * sc, mask=me)
    for kb in range(0, KB):
        b = b0 + kb
        if b < B:
            tl.store(out_ptr + b * (MPD + D) + MPD + di, tl.load(ediag_ptr + b * D + di, mask=md, other=0.0), mask=md)


@triton.jit
def _seed_ik_joint_limit_kernel(
    q_ptr, amin_ptr, amax_ptr,
    cur_q_ptr, vlo_ptr, vhi_ptr, dt_ptr,
    out_jte_ptr, out_jac_ptr, out_err_ptr,
    weight,
    VEL_CLAMP: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
):
    """Wave 3D 1-kernel fused SeedIK joint-limit residual + diagonal Jacobian (eliminates 80 us ViewCopy/iter!)."""
    b = tl.program_id(0)
    r = tl.arange(0, TD)
    c = tl.arange(0, TD)
    md = r < D
    bd = b * D + r
    q = tl.load(q_ptr + bd, mask=md, other=0.0)
    amin = tl.load(amin_ptr + r, mask=md, other=-1.0e30)
    amax = tl.load(amax_ptr + r, mask=md, other=1.0e30)
    if VEL_CLAMP:
        cq = tl.load(cur_q_ptr + bd, mask=md, other=0.0)
        dt = tl.load(dt_ptr + b)
        vlo = tl.load(vlo_ptr + r, mask=md, other=-1.0e30)
        vhi = tl.load(vhi_ptr + r, mask=md, other=1.0e30)
        amin = tl.maximum(amin, cq + vlo * dt)
        amax = tl.minimum(amax, cq + vhi * dt)
    uv = tl.maximum(q - amax, 0.0)
    lv = tl.maximum(amin - q, 0.0)
    err = weight * (lv + uv)
    diag = weight * (tl.where(lv > 0.0, -1.0, 0.0) + tl.where(uv > 0.0, 1.0, 0.0))
    tl.store(out_jte_ptr + bd, diag * err, mask=md)
    tl.store(out_err_ptr + b, 0.5 * tl.sum(tl.where(md, err * err, 0.0), axis=0))
    jac = tl.where(r[:, None] == c[None, :], diag[:, None], 0.0)
    tl.store(out_jac_ptr + b * D * D + r[:, None] * D + c[None, :], jac, mask=md[:, None] & (c[None, :] < D))



@triton.jit
def _v090_update_best_kb_kernel(
    cost_ptr, q_ptr, best_cost_ptr, best_q_ptr,
    cur_it_ptr, best_it_ptr, conv_ptr,
    B, delta_th, rel_th, conv_iter,
    D: tl.constexpr, BLOCK_D: tl.constexpr, KB: tl.constexpr,
):
    """Pillar 6: KB-batched UpdateBest (1.81x faster at B=256 D=35, 0.0 bit-exact!)."""
    b = tl.program_id(0) * KB + tl.arange(0, KB)
    d = tl.arange(0, BLOCK_D)
    mb = b < B
    md = d < D
    m2 = mb[:, None] & md[None, :]
    bd = b[:, None] * D + d[None, :]

    c = tl.load(cost_ptr + b, mask=mb, other=0.0)
    bc = tl.load(best_cost_ptr + b, mask=mb, other=0.0)
    cd = bc - c
    cr = cd / (bc + 1.0e-8)
    upd = mb & (cd > delta_th) & (cr > rel_th)
    tl.store(best_cost_ptr + b, tl.where(upd, c, bc), mask=mb)

    q = tl.load(q_ptr + bd, mask=m2, other=0.0)
    bq = tl.load(best_q_ptr + bd, mask=m2, other=0.0)
    tl.store(best_q_ptr + bd, tl.where(upd[:, None], q, bq), mask=m2)

    cit = tl.load(cur_it_ptr + b, mask=mb, other=0).to(tl.int32) + 1
    bit = tl.load(best_it_ptr + b, mask=mb, other=0).to(tl.int32)
    new_bit = tl.where(upd, cit, bit)
    tl.store(cur_it_ptr + b, cit.to(cur_it_ptr.dtype.element_ty), mask=mb)
    tl.store(best_it_ptr + b, new_bit.to(best_it_ptr.dtype.element_ty), mask=mb)
    conv = (new_bit + conv_iter) <= cit
    tl.store(conv_ptr + b, tl.where(conv, 1, 0).to(conv_ptr.dtype.element_ty), mask=mb)


@triton.jit
def _v090_update_best_kernel(
    cost_ptr,       # [B]
    q_ptr,          # [B, D]
    best_cost_ptr,  # [B] in-place
    best_q_ptr,     # [B, D] in-place
    cur_it_ptr,     # [B] int16/int32 in-place
    best_it_ptr,    # [B] int16/int32 in-place
    conv_ptr,       # [B] uint8/bool in-place
    delta_th,
    rel_th,
    conv_iter,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Wave 3A 1-kernel fused update_best_solution for v0.9.0 (unlimited D!)."""
    b = tl.program_id(0)

    c = tl.load(cost_ptr + b)
    bc = tl.load(best_cost_ptr + b)
    cd = bc - c
    cr = cd / (bc + 1.0e-8)
    upd = (cd > delta_th) & (cr > rel_th)

    tl.store(best_cost_ptr + b, tl.where(upd, c, bc))
    if D <= BLOCK_D:
        d = tl.arange(0, BLOCK_D)
        mask = d < D
        bd = b * D + d
        q = tl.load(q_ptr + bd, mask=mask, other=0.0)
        bq = tl.load(best_q_ptr + bd, mask=mask, other=0.0)
        tl.store(best_q_ptr + bd, tl.where(upd, q, bq), mask=mask)
    else:
        for d0 in range(0, D, BLOCK_D):
            d = d0 + tl.arange(0, BLOCK_D)
            mask = d < D
            bd = b * D + d
            q = tl.load(q_ptr + bd, mask=mask, other=0.0)
            bq = tl.load(best_q_ptr + bd, mask=mask, other=0.0)
            tl.store(best_q_ptr + bd, tl.where(upd, q, bq), mask=mask)

    cit = tl.load(cur_it_ptr + b).to(tl.int32) + 1
    bit = tl.load(best_it_ptr + b).to(tl.int32)
    new_bit = tl.where(upd, cit, bit)
    tl.store(cur_it_ptr + b, cit.to(cur_it_ptr.dtype.element_ty))
    tl.store(best_it_ptr + b, new_bit.to(best_it_ptr.dtype.element_ty))
    conv = (new_bit + conv_iter) <= cit
    tl.store(conv_ptr + b, tl.where(conv, 1, 0).to(conv_ptr.dtype.element_ty))


@torch.no_grad()
def triton_v090_lm_step(
    jacobian, gradient, damping, position, next_position, predicted_reduction,
    _fallback=None, compact_diag_last_row=False,
):
    if (
        jacobian.device.type != "npu"
        or jacobian.dtype != torch.float32
        or jacobian.ndim != 3
        or jacobian.shape[-1] > 64
    ):
        return _fallback(jacobian, gradient, damping, position, next_position, predicted_reduction)
    b, m, d = jacobian.shape
    td = triton.next_power_of_2(max(d, 8))
    jac_c = jacobian.contiguous()
    has_ed = bool(compact_diag_last_row and m >= 2)
    if d <= 16 and m <= 32:
        _v090_lm_step_ub_kernel[(b,)](
            jac_c,
            gradient.reshape(b, d).contiguous(),
            damping.reshape(b).contiguous(),
            position.reshape(b, d).contiguous(),
            next_position.view(b, d),
            predicted_reduction.view(b),
            M=m, D=d, TD=td, HAS_EXTRA_DIAG=has_ed,
            enable_fp_fusion=True,
        )
    else:
        j_for_bmm = jac_c[:, :-1, :] if has_ed else jac_c
        a_mat = torch.bmm(j_for_bmm.transpose(1, 2), j_for_bmm).contiguous()
        if d > 16 and b >= 32:
            kb = 32 if b >= 512 else (16 if b >= 256 else (8 if b >= 128 else 4))
            dev = jac_c.device
            l_ws = torch.empty((d, b, td), device=dev, dtype=torch.float32)
            l_diag = torch.empty((d, d, b), device=dev, dtype=torch.float32)
            z_ws = torch.empty((d, b), device=dev, dtype=torch.float32)
            _v090_lm_chol_solve_kb_kernel[(triton.cdiv(b, kb),)](
                a_mat,
                gradient.reshape(b, d).contiguous(),
                damping.reshape(b).contiguous(),
                position.reshape(b, d).contiguous(),
                jac_c,
                l_ws, l_diag, z_ws,
                next_position.view(b, d),
                predicted_reduction.view(b),
                b, D=d, TD=td, KB=kb, M_TOT=m, HAS_EXTRA_DIAG=has_ed,
                enable_fp_fusion=True,
            )
        else:
            _v090_lm_chol_solve_ub_kernel[(b,)](
                a_mat,
                gradient.reshape(b, d).contiguous(),
                damping.reshape(b).contiguous(),
                position.reshape(b, d).contiguous(),
                jac_c,
                next_position.view(b, d),
                predicted_reduction.view(b),
                D=d, TD=td, M_TOT=m, HAS_EXTRA_DIAG=has_ed,
                enable_fp_fusion=True,
            )


@torch.no_grad()
def triton_v090_lbfgs_step(
    qn, q, grad, direction, candidates, scales, beta, step_max, epsilon,
    scale_step, geometric, curvature_allowed, line_search_status,
    _fallback=None,
):
    grad_2d = grad.reshape_as(q)
    history, batch = qn.s.shape[:2]
    d = q.shape[1]
    m_ls = int(scales.numel())
    if (
        q.device.type != "npu"
        or q.dtype != torch.float32
        or history < 2
        or history > 64
        or d > 4096
        or m_ls < 1
        or m_ls > 16
        or candidates.shape[0] != batch
        or candidates.shape[1] != m_ls
        or candidates.shape[2] != d
        or not qn.s.is_contiguous()
        or not qn.y.is_contiguous()
        or not qn.rho.is_contiguous()
        or not direction.is_contiguous()
        or not candidates.is_contiguous()
    ):
        return _fallback(
            qn, q, grad, direction, candidates, scales, beta, step_max, epsilon,
            scale_step, geometric, curvature_allowed, line_search_status,
        )

    smax = step_max.reshape(-1)
    if smax.numel() != d:
        smax = torch.broadcast_to(smax, (d,)).contiguous()
    else:
        smax = smax.contiguous()

    block_d = triton.next_power_of_2(max(d, 16))
    tile_m = triton.next_power_of_2(max(history, 16))
    q_c = q.contiguous()
    g_c = grad_2d.contiguous()
    curv_i = curvature_allowed.reshape(batch).to(torch.int8).contiguous()
    ls_i = line_search_status.reshape(batch).contiguous()
    sc_c = scales.reshape(m_ls).contiguous()
    bt_c = beta.reshape(batch).contiguous()

    if d <= 512:
        _used_ac_lbfgs = False
        if q_c.device.type == "npu":
            try:
                from ascend_motion.native_cann import (
                    launch_lbfgs_fused1_dyn_ac,
                    should_use_native_cann,
                )

                if should_use_native_cann():
                    _curv_i32 = curvature_allowed.reshape(batch).to(torch.int32).contiguous()
                    _head_i32 = qn.history_head if qn.history_head.dtype == torch.int32 else qn.history_head.to(torch.int32)
                    _cnt_i32 = qn.history_count if qn.history_count.dtype == torch.int32 else qn.history_count.to(torch.int32)
                    _ls_i32 = ls_i if ls_i.dtype == torch.int32 else ls_i.to(torch.int32)
                    if (
                        qn.history_head.dtype == torch.int32
                        and qn.history_count.dtype == torch.int32
                        and launch_lbfgs_fused1_dyn_ac(
                            q_c, g_c,
                            qn.x_0.view(batch, d), qn.grad_0.view(batch, d),
                            qn.s.view(history, batch, d), qn.y.view(history, batch, d), qn.rho.view(history, batch),
                            _head_i32, _cnt_i32, _curv_i32, _ls_i32,
                            direction.view(batch, d), sc_c, bt_c, smax,
                            candidates.view(batch, m_ls, d),
                            float(epsilon),
                            scale_step=bool(scale_step),
                            geometric=bool(geometric),
                        )
                    ):
                        _used_ac_lbfgs = True
            except (ImportError, RuntimeError, OSError):
                _used_ac_lbfgs = False
        if not _used_ac_lbfgs:
            _lbfgs_v090_fused1_kernel[(batch,)](
                q_c, g_c,
                qn.x_0.view(batch, d), qn.grad_0.view(batch, d),
                qn.s.view(history, batch, d), qn.y.view(history, batch, d), qn.rho.view(history, batch),
                qn.history_head, qn.history_count,
                curv_i, ls_i,
                direction.view(batch, d),
                sc_c, bt_c, smax,
                candidates.view(batch, m_ls, d),
                float(epsilon),
                B=batch, M=history, TILE_M=tile_m, D=d, BLOCK_D=block_d,
                M_LS=m_ls, SCALE_STEP=bool(scale_step), GEOMETRIC=bool(geometric),
                enable_fp_fusion=True,
            )
    else:
        _lbfgs_v090_commit_tiled_kernel[(batch,)](
            q_c, g_c,
            qn.x_0.view(batch, d), qn.grad_0.view(batch, d),
            qn.s.view(history, batch, d), qn.y.view(history, batch, d), qn.rho.view(history, batch),
            qn.history_head, qn.history_count,
            curv_i, ls_i,
            B=batch, M=history, D=d, TILE_D=512,
            enable_fp_fusion=True,
        )
        _lbfgs_v090_twoloop_large_kernel[(batch,)](
            q_c, g_c,
            qn.s.view(history, batch, d), qn.y.view(history, batch, d), qn.rho.view(history, batch),
            qn.history_head, qn.history_count,
            ls_i,
            direction.view(batch, d),
            sc_c, bt_c, smax,
            candidates.view(batch, m_ls, d),
            float(epsilon),
            B=batch, M=history, TILE_M=tile_m, D=d, BLOCK_D=block_d,
            M_LS=m_ls, SCALE_STEP=bool(scale_step), GEOMETRIC=bool(geometric),
            enable_fp_fusion=True,
        )
    return direction


def _npu_initialize_cuda_graph_v090(self, inputs):
    """Drop-in Ascend NPUGraph capture for cuRobo v0.9.0 GraphExecutor (respects clone_inputs=False!)."""
    dev = torch.device(self._device)
    if dev.type != "npu":
        return self._orig_initialize_cuda_graph(inputs)

    gc.collect()
    torch.npu.synchronize(dev)

    if hasattr(self, "_prepare_inputs"):
        self._graph_input = self._prepare_inputs(inputs)
    else:
        self._graph_input = tuple(t.clone() if hasattr(t, "clone") else t for t in inputs)

    current = torch.npu.current_stream(dev)
    stream = torch.npu.Stream(device=dev)
    self._npu_stream = stream

    stream.wait_stream(current)
    with torch.npu.stream(stream):
        for _ in range(3):
            self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)
    current.wait_stream(stream)
    torch.npu.synchronize(dev)

    if getattr(self, "_clone_inputs", True):
        for dst, src in zip(self._graph_input, inputs):
            if hasattr(dst, "copy_"):
                if not (hasattr(dst, "data_ptr") and callable(dst.data_ptr) and dst.data_ptr() == src.data_ptr()):
                    dst.copy_(src)

    self._graph = torch.npu.NPUGraph()
    stream.wait_stream(current)
    try:
        from v2_host_accel import npu_graph_capture_guard
    except Exception:
        npu_graph_capture_guard = None
    if npu_graph_capture_guard is not None:
        with npu_graph_capture_guard():
            with torch.npu.graph(self._graph, stream=stream):
                self._graph_output = self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)
    else:
        with torch.npu.graph(self._graph, stream=stream):
            self._graph_output = self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)
    current.wait_stream(stream)
    torch.npu.synchronize(dev)

    if not isinstance(self._graph_output, tuple):
        self._graph_output = (self._graph_output,)
    cname = getattr(self._capture_fn, "__name__", repr(self._capture_fn))
    print(f"  [NPUGraph captured] {cname} (clone_inputs={getattr(self, '_clone_inputs', True)})", flush=True)


@contextmanager
def install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True):
    from curobo import runtime
    from curobo._src import runtime as src_runtime
    from curobo._src.curobolib.backends import torch_lbfgs
    from curobo._src.optim.components import best_tracker as bt_mod
    from curobo._src.optim.components import gradient_opt_core as goc_mod
    from curobo._src.optim.gradient import gradient_descent as gd_mod
    from curobo._src.optim.gradient import line_search_strategy as ls_mod
    from curobo._src.optim.gradient import update_best_solution as ubs_mod
    from curobo._src.optim.gradient.line_search_state import LineSearchState
    from curobo._src.optim.util import levenberg_marquardt_step as lm_step_mod
    from curobo._src.optim.util import torch_lm
    from curobo._src.solver import processor_trajopt_result as resproc_mod
    from curobo._src.solver.seed_ik import seed_ik_error_calculator as seed_ik_ec_mod
    from curobo._src.solver.seed_ik import seed_ik_state as seed_ik_state_mod
    from curobo._src.solver.seed_ik import seed_iteration_state_manager as seed_ik_sm_mod
    from curobo._src.transition import robot_state_transition
    from curobo._src.util import cuda_graph_util, cuda_stream_util

    orig_graph_init = cuda_graph_util.GraphExecutor.__init__
    orig_init_graph = cuda_graph_util.GraphExecutor._initialize_cuda_graph
    orig_resproc_init = resproc_mod.TorchTrajOptResultProcessor.__init__
    orig_lbfgs_step = torch_lbfgs.step
    orig_lm_step = torch_lm.lm_step
    orig_torch_wolfe = ls_mod.BaseWolfeLineSearchStrategy._torch_wolfe_search
    orig_wolfe_search = ls_mod.BaseWolfeLineSearchStrategy.search
    orig_post_search = ls_mod.LineSearchStrategy._post_search_processing
    orig_update_best = ubs_mod.update_best_solution
    orig_seed_ik_jlim = seed_ik_ec_mod.SeedIKErrorCalculator._compute_joint_limit_errors
    orig_seed_ik_combine = seed_ik_ec_mod.SeedIKErrorCalculator._combine_errors
    orig_seed_ik_reduce_pose = seed_ik_ec_mod.SeedIKErrorCalculator._reduce_pose_errors
    orig_seed_ik_scale_jac = seed_ik_ec_mod.SeedIKErrorCalculator._scale_pose_jacobian
    orig_lm_call = lm_step_mod.LevenbergMarquardtStep.__call__
    orig_sm_update = seed_ik_sm_mod.SeedIterationStateManager.update_iteration_state
    orig_cuda_event_timers = runtime.cuda_event_timers
    orig_src_event_timers = src_runtime.cuda_event_timers
    orig_src_cuda_graphs = cuda_graph_util.curobo_runtime.cuda_graphs

    def patched_resproc_init(self, config, get_full_dof_from_solution):
        orig_resproc_init(self, config, get_full_dof_from_solution)
        if config.device_cfg.device.type == "npu":
            self._use_cuda_graph = bool(
                config.use_cuda_graph and cuda_graph_util.curobo_runtime.cuda_graphs
            )

    def patched_lm_step(*args, **kwargs):
        return triton_v090_lm_step(*args, _fallback=orig_lm_step, **kwargs)

    def patched_graph_init(
        self,
        capture_fn,
        device,
        use_cuda_graph=None,
        clone_outputs=True,
        clone_inputs=True,
        **capture_fn_kwargs,
    ):
        orig_graph_init(
            self,
            capture_fn,
            device,
            use_cuda_graph=use_cuda_graph,
            clone_outputs=clone_outputs,
            clone_inputs=clone_inputs,
            **capture_fn_kwargs,
        )
        if torch.device(self._device).type == "npu":
            cg_on = bool(cuda_graph_util.curobo_runtime.cuda_graphs)
            want = cg_on if use_cuda_graph is None else bool(use_cuda_graph)
            self._use_cuda_graph = bool(want and cg_on)

    def patched_init_graph(self, inputs):
        self._orig_initialize_cuda_graph = lambda inp: orig_init_graph(self, inp)
        return _npu_initialize_cuda_graph_v090(self, inputs)

    def patched_lbfgs_step(*args, **kwargs):
        return triton_v090_lbfgs_step(*args, _fallback=orig_lbfgs_step, **kwargs)

    @torch.no_grad()
    def triton_v090_wolfe_search(
        self, x_set, step_vec, c, g_x, iteration_state, line_search_scale, context,
        compute_curvature_condition, handle_no_valid_step,
    ):
        b, m_ls, d = x_set.shape
        if x_set.device.type != "npu" or x_set.dtype != torch.float32 or m_ls < 2 or m_ls > 16:
            return orig_torch_wolfe(
                self, x_set, step_vec, c, g_x, iteration_state, line_search_scale, context,
                compute_curvature_condition, handle_no_valid_step,
            )
        if isinstance(self, ls_mod.ApproxStrongWolfeLineSearchStrategy):
            mode = 3
        elif isinstance(self, ls_mod.ApproxWolfeLineSearchStrategy):
            mode = 2
        elif isinstance(self, ls_mod.StrongWolfeLineSearchStrategy):
            mode = 1
        elif isinstance(self, ls_mod.WolfeLineSearchStrategy):
            mode = 0
        else:
            return orig_torch_wolfe(
                self, x_set, step_vec, c, g_x, iteration_state, line_search_scale, context,
                compute_curvature_condition, handle_no_valid_step,
            )

        dev = x_set.device
        sel_x = torch.empty((b, d), device=dev, dtype=torch.float32)
        sel_c = torch.empty((b,), device=dev, dtype=torch.float32)
        sel_g = torch.empty((b, d), device=dev, dtype=torch.float32)
        sel_idx = torch.empty((b, m_ls), device=dev, dtype=torch.int32)
        exp_x = torch.empty((b, d), device=dev, dtype=torch.float32)
        exp_c = torch.empty((b,), device=dev, dtype=torch.float32)
        exp_g = torch.empty((b, d), device=dev, dtype=torch.float32)
        exp_idx = torch.empty((b, m_ls), device=dev, dtype=torch.int32)
        out_loc = torch.empty((b,), device=dev, dtype=torch.int32)
        out_st = torch.empty((b,), device=dev, dtype=torch.int32)
        out_cv = torch.empty((b,), device=dev, dtype=torch.bool)
        fuse_post = bool(
            getattr(context, "_allow_fuse_post", False)
            and context.line_search_backtracking
            and context.beta.is_contiguous()
            and context.beta.numel() == b
        )
        beta_arg = context.beta.view(b) if fuse_post else context.beta.reshape(b).contiguous()

        if d <= 512:
            block_d = triton.next_power_of_2(max(d, 16))
            _v090_wolfe_search_kernel[(b,)](
                x_set.contiguous(),
                c.reshape(b, m_ls).contiguous(),
                g_x.contiguous(),
                step_vec.reshape(b, d).contiguous(),
                iteration_state.exploration_action.reshape(b, d).contiguous(),
                iteration_state.exploration_cost.reshape(b).contiguous(),
                iteration_state.exploration_gradient.reshape(b, d).contiguous(),
                line_search_scale.reshape(m_ls).contiguous(),
                beta_arg,
                sel_x, sel_c, sel_g, sel_idx,
                exp_x, exp_c, exp_g, exp_idx,
                out_loc, out_st, out_cv.view(torch.uint8),
                float(context.line_search_c_1),
                float(context.line_search_c_2),
                M_LS=m_ls, D=d, BLOCK_D=block_d,
                MODE=mode,
                BACKTRACK=bool(context.line_search_backtracking),
                FUSE_POST=fuse_post,
                enable_fp_fusion=True,
            )
        else:
            _v090_wolfe_search_tiled_kernel[(b,)](
                x_set.contiguous(),
                c.reshape(b, m_ls).contiguous(),
                g_x.contiguous(),
                step_vec.reshape(b, d).contiguous(),
                iteration_state.exploration_action.reshape(b, d).contiguous(),
                iteration_state.exploration_cost.reshape(b).contiguous(),
                iteration_state.exploration_gradient.reshape(b, d).contiguous(),
                line_search_scale.reshape(m_ls).contiguous(),
                beta_arg,
                sel_x, sel_c, sel_g, sel_idx,
                exp_x, exp_c, exp_g, exp_idx,
                out_loc, out_st, out_cv.view(torch.uint8),
                float(context.line_search_c_1),
                float(context.line_search_c_2),
                M_LS=m_ls, D=d, TILE_D=512,
                MODE=mode,
                BACKTRACK=bool(context.line_search_backtracking),
                FUSE_POST=fuse_post,
                enable_fp_fusion=True,
            )
        selected_state = LineSearchState(
            action=sel_x.view(b, context.action_horizon, context.action_dim),
            cost=sel_c,
            gradient=sel_g.view(b, context.action_horizon, context.action_dim),
            idxs=sel_idx,
        )
        exploration_state = LineSearchState(
            action=exp_x.view(b, context.action_horizon, context.action_dim),
            cost=exp_c,
            gradient=exp_g.view(b, context.action_horizon, context.action_dim),
            idxs=exp_idx,
        )
        res = self._make_result(
            selected_state=selected_state,
            exploration_state=exploration_state,
            exploration_index=out_loc,
            status=out_st,
            curvature_update_valid=out_cv,
        )
        if fuse_post:
            res._beta_fused = True
        return res

    @contextmanager
    def noop_stream_ctx(*args, **kwargs):
        yield

    def noop_sync_streams(*args, **kwargs):
        return None

    def noop_create_streams(device, enabled=None):
        return None, None

    @torch.no_grad()
    def triton_v090_update_best(
        iteration_state,
        action_horizon,
        action_dim,
        cost_delta_threshold,
        cost_relative_threshold,
        convergence_iteration,
    ):
        cost = iteration_state.cost
        q = iteration_state.action
        bc = iteration_state.best_cost
        bq = iteration_state.best_action
        cit = iteration_state.current_iteration
        bit = iteration_state.best_iteration
        conv = iteration_state.converged
        d = int(action_horizon) * int(action_dim)
        if (
            cost is None or q is None or bc is None or bq is None
            or cit is None or bit is None or conv is None
            or cost.device.type != "npu" or cost.dtype != torch.float32
        ):
            return orig_update_best(
                iteration_state, action_horizon, action_dim,
                cost_delta_threshold, cost_relative_threshold, convergence_iteration,
            )
        b = int(cost.numel())
        if cit.numel() != b or bit.numel() != b or conv.numel() != b or bc.numel() != b:
            return orig_update_best(
                iteration_state, action_horizon, action_dim,
                cost_delta_threshold, cost_relative_threshold, convergence_iteration,
            )
        block_d = min(triton.next_power_of_2(max(d, 16)), 512)
        if b >= 64 and d <= 64:
            kb = 16 if b >= 128 else 8
            _v090_update_best_kb_kernel[(triton.cdiv(b, kb),)](
                cost.detach().reshape(b).contiguous(),
                q.detach().reshape(b, d).contiguous(),
                bc.view(b),
                bq.view(b, d),
                cit.view(b),
                bit.view(b),
                conv.view(b).view(torch.uint8) if conv.dtype == torch.bool else conv.view(b),
                b,
                float(cost_delta_threshold),
                float(cost_relative_threshold),
                int(convergence_iteration),
                D=d, BLOCK_D=block_d, KB=kb,
                enable_fp_fusion=True,
            )
        else:
            _v090_update_best_kernel[(b,)](
                cost.detach().reshape(b).contiguous(),
                q.detach().reshape(b, d).contiguous(),
                bc.view(b),
                bq.view(b, d),
                cit.view(b),
                bit.view(b),
                conv.view(b),
                float(cost_delta_threshold),
                float(cost_relative_threshold),
                int(convergence_iteration),
                D=d, BLOCK_D=block_d,
                enable_fp_fusion=True,
            )
        return iteration_state

    def triton_seed_ik_jlim(
        self, joint_position, batch_size, current_position=None, dt=None, velocity_clamping_active=False,
    ):
        d = int(joint_position.shape[-1])
        if joint_position.device.type != "npu" or joint_position.dtype != torch.float32 or d > 64 or d <= 1:
            return orig_seed_ik_jlim(
                self, joint_position, batch_size,
                current_position=current_position, dt=dt, velocity_clamping_active=velocity_clamping_active,
            )
        dev = joint_position.device
        out_jte = torch.empty((batch_size, d), device=dev, dtype=torch.float32)
        out_diag_sq = torch.empty((batch_size, 1, d), device=dev, dtype=torch.float32)
        out_err = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        vel_clamp = bool(velocity_clamping_active and current_position is not None and dt is not None)
        td = triton.next_power_of_2(max(d, 8))
        kb = 16 if batch_size >= 256 else (8 if batch_size >= 64 else 4)
        dummy = joint_position.detach()
        _seed_ik_joint_limit_diag_kb_kernel[(triton.cdiv(batch_size, kb),)](
            joint_position.detach().reshape(batch_size, d).contiguous(),
            self.action_min.contiguous(),
            self.action_max.contiguous(),
            current_position.reshape(batch_size, d).contiguous() if vel_clamp else dummy,
            self.velocity_limits[0].contiguous() if vel_clamp else dummy,
            self.velocity_limits[1].contiguous() if vel_clamp else dummy,
            dt.reshape(batch_size).contiguous() if vel_clamp else dummy,
            out_jte, out_diag_sq, out_err,
            batch_size, float(self.config.joint_limit_weight),
            VEL_CLAMP=vel_clamp, D=d, TD=td, KB=kb,
            enable_fp_fusion=True,
        )
        return out_jte, out_diag_sq, out_err

    def triton_seed_ik_scale_jac(self, jacobian):
        # Defer row scaling into fused _combine_errors kernel when compact diag row is active!
        if jacobian.device.type == "npu" and jacobian.dtype == torch.float32 and jacobian.shape[-1] <= 64 and jacobian.shape[-1] > 1:
            d = int(jacobian.shape[-1])
            rs = self._pose_jacobian_row_scale.reshape(-1).contiguous()
            jacobian._pending_row_scale = rs
            rs_flat = getattr(self, "_pose_jacobian_row_scale_flat", None)
            if rs_flat is None or rs_flat.shape[0] != rs.shape[0] * d or rs_flat.device != rs.device:
                rs_flat = rs.repeat_interleave(d).contiguous()
                self._pose_jacobian_row_scale_flat = rs_flat
            jacobian._pending_row_scale_flat = rs_flat
            return jacobian
        return orig_seed_ik_scale_jac(self, jacobian)

    def triton_seed_ik_combine(
        self,
        pose_jTerror, pose_jacobian, pose_error_norm,
        joint_limit_jTerror, joint_limit_jacobian, joint_limit_error,
        vel_jTerror=None, vel_jacobian=None, vel_error_norm=None,
        accel_jTerror=None, accel_jacobian=None, accel_error_norm=None,
    ):
        if (
            pose_jacobian.device.type == "npu"
            and pose_jacobian.dtype == torch.float32
            and joint_limit_jacobian.ndim == 3
            and joint_limit_jacobian.shape[1] == 1
        ):
            jTerror = pose_jTerror + joint_limit_jTerror
            error_norm = pose_error_norm + joint_limit_error
            diag_sq = joint_limit_jacobian[:, 0, :]
            if vel_jTerror is not None:
                jTerror = jTerror + vel_jTerror
                error_norm = error_norm + vel_error_norm
                v_d = vel_jacobian.diagonal(dim1=-2, dim2=-1)
                diag_sq = diag_sq + v_d * v_d
            if accel_jTerror is not None:
                jTerror = jTerror + accel_jTerror
                error_norm = error_norm + accel_error_norm
                a_d = accel_jacobian.diagonal(dim1=-2, dim2=-1)
                diag_sq = diag_sq + a_d * a_d
            b, m_pose, d = pose_jacobian.shape
            td = triton.next_power_of_2(max(d, 8))
            mpd = m_pose * d
            rs_flat = getattr(pose_jacobian, "_pending_row_scale_flat", None)
            if rs_flat is None or rs_flat.shape[0] != mpd:
                row_sc = getattr(pose_jacobian, "_pending_row_scale", None)
                if row_sc is None:
                    rs_flat = torch.ones((mpd,), device=pose_jacobian.device, dtype=torch.float32)
                else:
                    rs_flat = row_sc.repeat_interleave(d).contiguous()
            out_jac = torch.empty((b, m_pose + 1, d), device=pose_jacobian.device, dtype=torch.float32)
            blk_e = 1024 if mpd >= 512 else (512 if mpd >= 256 else triton.next_power_of_2(max(mpd, 32)))
            n_ch = triton.cdiv(mpd, blk_e)
            kb_sc = 8 if b >= 256 else (2 if b >= 64 else 1)
            _seed_ik_scale_cat_jac_kb_flat_kernel[(triton.cdiv(b, kb_sc),)](
                pose_jacobian.contiguous(), rs_flat, diag_sq.contiguous(), out_jac,
                b, MPD=mpd, D=d, TD=td, KB=kb_sc, BLOCK_E=blk_e, N_CHUNKS=n_ch,
                enable_fp_fusion=True,
            )
            return jTerror, out_jac, error_norm
        row_sc = getattr(pose_jacobian, "_pending_row_scale", None)
        if row_sc is not None:
            pose_jacobian = pose_jacobian * row_sc.view(1, -1, 1)
        return orig_seed_ik_combine(
            self, pose_jTerror, pose_jacobian, pose_error_norm,
            joint_limit_jTerror, joint_limit_jacobian, joint_limit_error,
            vel_jTerror=vel_jTerror, vel_jacobian=vel_jacobian, vel_error_norm=vel_error_norm,
            accel_jTerror=accel_jTerror, accel_jacobian=accel_jacobian, accel_error_norm=accel_error_norm,
        )

    def triton_seed_ik_reduce_pose(self, position_errors, orientation_errors, cost, batch_size):
        if position_errors.device.type != "npu" or position_errors.dtype != torch.float32:
            return orig_seed_ik_reduce_pose(self, position_errors, orientation_errors, cost, batch_size)
        lin = position_errors.reshape(batch_size, -1).contiguous()
        ori = orientation_errors.reshape(batch_size, -1).contiguous()
        cst = cost.reshape(batch_size, -1).contiguous()
        n_l = int(lin.shape[1])
        c2l = int(cst.shape[1])
        tl_l = triton.next_power_of_2(max(n_l, 2))
        tc = triton.next_power_of_2(max(c2l, 2))
        kb = 32 if batch_size >= 256 else 16
        dev = lin.device
        out_p = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        out_o = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        out_e = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        _seed_ik_reduce_pose_kb_kernel[(triton.cdiv(batch_size, kb),)](
            lin, ori, cst, out_p, out_o, out_e,
            batch_size, L=n_l, TL=tl_l, C2L=c2l, TC=tc, KB=kb,
        )
        return out_p, out_o, out_e

    def patched_lm_call(self, state):
        jac = state.jacobian
        if (
            jac.device.type == "npu"
            and jac.dtype == torch.float32
            and state.action_dim == self.action_dim
            and self.action_dim <= 64
        ):
            compact = bool(state.n_residuals < self.n_residuals and state.n_residuals >= 2)
            if compact or state.n_residuals == self.n_residuals:
                triton_v090_lm_step(
                    jac.detach().view(state.batch_size, state.n_residuals, self.action_dim),
                    state.jTerror.detach().view(state.batch_size, self.action_dim),
                    state.lambda_damping.detach().view(state.batch_size),
                    state.joint_position_in.detach().view(state.batch_size, self.action_dim),
                    state.joint_position_out.detach().view(state.batch_size, self.action_dim),
                    state.pred_reduction.detach().view(state.batch_size),
                    _fallback=orig_lm_step,
                    compact_diag_last_row=compact,
                )
                return state.joint_position_out, state.pred_reduction
        return orig_lm_call(self, state)

    def triton_sm_update(self, current_state, candidate_state, predicted_reduction, batch_size):
        q_cur = current_state.joint_position
        d = int(q_cur.shape[-1])
        if q_cur.device.type != "npu" or q_cur.dtype != torch.float32 or d > 64:
            return orig_sm_update(self, current_state, candidate_state, predicted_reduction, batch_size)
        dev = q_cur.device
        td = triton.next_power_of_2(max(d, 8))
        kb = 16 if batch_size >= 256 else (8 if batch_size >= 64 else 4)
        out_q = torch.empty((batch_size, d), device=dev, dtype=torch.float32)
        out_jte = torch.empty((batch_size, d), device=dev, dtype=torch.float32)
        out_err = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        out_pos = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        out_ori = torch.empty((batch_size,), device=dev, dtype=torch.float32)
        out_damp = torch.empty((batch_size, 1, 1), device=dev, dtype=torch.float32)
        out_acc = torch.empty((batch_size,), device=dev, dtype=torch.bool)
        out_succ = torch.empty((batch_size,), device=dev, dtype=torch.bool)
        _seed_ik_state_update_kb_kernel[(triton.cdiv(batch_size, kb),)](
            q_cur.reshape(batch_size, d).contiguous(),
            candidate_state.joint_position.reshape(batch_size, d).contiguous(),
            current_state.jTerror.reshape(batch_size, d).contiguous(),
            candidate_state.jTerror.reshape(batch_size, d).contiguous(),
            current_state.error_norm.reshape(batch_size).contiguous(),
            candidate_state.error_norm.reshape(batch_size).contiguous(),
            current_state.position_errors.reshape(batch_size).contiguous(),
            candidate_state.position_errors.reshape(batch_size).contiguous(),
            current_state.orientation_errors.reshape(batch_size).contiguous(),
            candidate_state.orientation_errors.reshape(batch_size).contiguous(),
            current_state.lambda_damping.reshape(batch_size).contiguous(),
            predicted_reduction.reshape(batch_size).contiguous(),
            self.action_min.contiguous(),
            self.action_max.contiguous(),
            out_q, out_jte, out_err, out_pos, out_ori, out_damp.view(batch_size),
            out_acc.view(torch.uint8), out_succ.view(torch.uint8),
            batch_size,
            float(self.rho_min), float(self.lambda_factor),
            float(self.lambda_min), float(self.lambda_max),
            float(self.convergence_position_tolerance),
            float(self.convergence_orientation_tolerance),
            CHECK_JLIM=bool(self.convergence_joint_limit_weight > 0),
            D=d, TD=td, KB=kb,
            enable_fp_fusion=True,
        )
        m_jac = int(current_state.jacobian.shape[1])
        md_jac = m_jac * d
        out_jac = torch.empty((batch_size, m_jac, d), device=dev, dtype=torch.float32)
        blk_e = 1024 if md_jac >= 512 else (512 if md_jac >= 256 else triton.next_power_of_2(max(md_jac, 32)))
        n_ch = triton.cdiv(md_jac, blk_e)
        kb_sel = 16 if batch_size >= 256 else (2 if batch_size >= 64 else 1)
        _seed_ik_select_jac_kb_flat_kernel[(triton.cdiv(batch_size, kb_sel),)](
            current_state.jacobian.contiguous(),
            candidate_state.jacobian.contiguous(),
            out_acc.view(torch.uint8), out_jac,
            batch_size, MD=md_jac, KB=kb_sel, BLOCK_E=blk_e, N_CHUNKS=n_ch,
        )
        return seed_ik_state_mod.SeedIKState(
            joint_position=out_q,
            lambda_damping=out_damp,
            error_norm=out_err,
            success=out_succ,
            improvement=out_acc,
            position_errors=out_pos,
            orientation_errors=out_ori,
            jTerror=out_jte,
            jacobian=out_jac,
        )

    with ExitStack() as stack:
        if enable_graph:
            cuda_graph_util.curobo_runtime.cuda_graphs = True
            src_runtime.cuda_graphs = True
            stack.enter_context(patch.object(cuda_graph_util.GraphExecutor, "__init__", patched_graph_init))
            stack.enter_context(patch.object(cuda_graph_util.GraphExecutor, "_initialize_cuda_graph", patched_init_graph))
            stack.enter_context(patch.object(resproc_mod.TorchTrajOptResultProcessor, "__init__", patched_resproc_init))
            stack.enter_context(patch.object(cuda_stream_util, "cuda_stream_context", noop_stream_ctx))
            stack.enter_context(patch.object(cuda_stream_util, "synchronize_cuda_streams", noop_sync_streams))
            stack.enter_context(patch.object(cuda_stream_util, "create_cuda_stream_pair", noop_create_streams))
            stack.enter_context(patch.object(robot_state_transition, "cuda_stream_context", noop_stream_ctx))
            stack.enter_context(patch.object(robot_state_transition, "synchronize_cuda_streams", noop_sync_streams))
            stack.enter_context(patch.object(robot_state_transition, "create_cuda_stream_pair", noop_create_streams))
            runtime.cuda_event_timers = False
            src_runtime.cuda_event_timers = False
        if enable_triton_lbfgs:
            stack.enter_context(patch.object(torch_lbfgs, "step", patched_lbfgs_step))
            stack.enter_context(patch.object(torch_lm, "lm_step", patched_lm_step))
            stack.enter_context(patch.object(seed_ik_ec_mod.SeedIKErrorCalculator, "_compute_joint_limit_errors", triton_seed_ik_jlim))
            stack.enter_context(patch.object(seed_ik_ec_mod.SeedIKErrorCalculator, "_scale_pose_jacobian", triton_seed_ik_scale_jac))
            stack.enter_context(patch.object(seed_ik_ec_mod.SeedIKErrorCalculator, "_combine_errors", triton_seed_ik_combine))
            stack.enter_context(patch.object(seed_ik_ec_mod.SeedIKErrorCalculator, "_reduce_pose_errors", triton_seed_ik_reduce_pose))
            stack.enter_context(patch.object(lm_step_mod.LevenbergMarquardtStep, "__call__", patched_lm_call))
            stack.enter_context(patch.object(seed_ik_sm_mod.SeedIterationStateManager, "update_iteration_state", triton_sm_update))
            def triton_wolfe_search_wrap(self, iteration_state, context):
                prev_af = getattr(context, "_allow_fuse_post", False)
                context._allow_fuse_post = True
                try:
                    return orig_wolfe_search(self, iteration_state, context)
                finally:
                    context._allow_fuse_post = prev_af
            def triton_post_search(self, line_search_result, context, iteration_state):
                if getattr(line_search_result, "_beta_fused", False):
                    prev_bt = context.line_search_backtracking
                    context.line_search_backtracking = False
                    try:
                        return orig_post_search(self, line_search_result, context, iteration_state)
                    finally:
                        context.line_search_backtracking = prev_bt
                return orig_post_search(self, line_search_result, context, iteration_state)
            stack.enter_context(patch.object(ls_mod.BaseWolfeLineSearchStrategy, "search", triton_wolfe_search_wrap))
            stack.enter_context(patch.object(ls_mod.BaseWolfeLineSearchStrategy, "_torch_wolfe_search", triton_v090_wolfe_search))
            stack.enter_context(patch.object(ls_mod.LineSearchStrategy, "_post_search_processing", triton_post_search))
            stack.enter_context(patch.object(ubs_mod, "update_best_solution", triton_v090_update_best))
            stack.enter_context(patch.object(bt_mod, "update_best_solution", triton_v090_update_best))
            stack.enter_context(patch.object(goc_mod, "update_best_solution", triton_v090_update_best))
            stack.enter_context(patch.object(ls_mod, "update_best_solution", triton_v090_update_best))
            stack.enter_context(patch.object(gd_mod, "update_best_solution", triton_v090_update_best))
        try:
            yield
        finally:
            runtime.cuda_event_timers = orig_cuda_event_timers
            src_runtime.cuda_event_timers = orig_src_event_timers
            cuda_graph_util.curobo_runtime.cuda_graphs = orig_src_cuda_graphs
