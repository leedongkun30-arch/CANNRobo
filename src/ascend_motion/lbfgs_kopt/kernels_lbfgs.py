"""Triton-Ascend kernels for the L-BFGS inner optimization step (K4-opt, K5a, K5c)."""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None
    tl = None


def _jit_or_stub(fn):
    if triton is None:
        return fn
    return triton.jit(fn)


# =============================================================================
# K4: 1-Kernel Fused Triton CHOMP L-BFGS
# =============================================================================
@_jit_or_stub
def _lbfgs_chomp_1kern_kernel(
    q_ptr, grad_ptr,          # [B, D]
    x0_ptr, g0_ptr,           # [B, D]
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B]
    head_ptr, count_ptr,      # [B]
    curv_ptr, ls_stat_ptr,    # [B]
    k_inv_ptr,                # [K, K]
    k_sm_ptr,                 # [K, K]
    dir_ptr,                  # [B, D]
    scales_ptr, beta_ptr, step_max_ptr,
    cand_ptr,                 # [B, M_LS, D]
    eps,
    B, M: tl.constexpr, TILE_M: tl.constexpr,
    K: tl.constexpr, J: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    M_LS: tl.constexpr, SCALE_STEP: tl.constexpr, GEOMETRIC: tl.constexpr, SCALAR_LIMIT: tl.constexpr,
):
    """Single-kernel CHOMP-metric L-BFGS: bwd + in-UB K_inv/K_smooth matmul + fwd + candidates."""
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

    r = g
    alpha_vec = tl.zeros([TILE_M], dtype=tl.float32)

    l0 = (new_head - 1 + M) % M
    gm_l0 = tl.where(commit, (slot + 1) % M, l0)
    off0 = (gm_l0 * B + b) * D + d
    active0 = new_count > 0
    m_gm0 = mask & (~commit) & active0
    s0 = tl.where(commit, s_new, tl.load(s_ptr + off0, mask=m_gm0, other=0.0))
    y0 = tl.where(commit, y_new, tl.load(y_ptr + off0, mask=m_gm0, other=0.0))
    rho0 = tl.where(commit, recip, tl.load(rho_ptr + gm_l0 * B + b, mask=(~commit) & active0, other=0.0))

    a0 = rho0 * tl.sum(tl.where(mask, s0 * r, 0.0), axis=0)
    r = r - a0 * y0
    alpha_vec = tl.where(mi == 0, a0, alpha_vec)

    stop = tl.maximum(tl.minimum(new_count, M), 1)
    for k in range(1, stop):
        logical = (new_head - 1 - k + M) % M
        off = (logical * B + b) * D + d
        sk = tl.load(s_ptr + off, mask=mask, other=0.0)
        yk = tl.load(y_ptr + off, mask=mask, other=0.0)
        rk = tl.load(rho_ptr + logical * B + b)
        ak = rk * tl.sum(tl.where(mask, sk * r, 0.0), axis=0)
        r = r - ak * yk
        alpha_vec = tl.where(mi == k, ak, alpha_vec)

    k_idx = d // J
    j_idx = d - k_idx * J
    k_safe = tl.where(mask, k_idx, 0)
    r_prec = tl.zeros([BLOCK_D], dtype=tl.float32)
    y0_prec = tl.zeros([BLOCK_D], dtype=tl.float32)
    s0_sm = tl.zeros([BLOCK_D], dtype=tl.float32)
    for kk in tl.static_range(0, K):
        src_i = kk * J + j_idx
        rk_v = tl.gather(r, src_i, 0)
        yk_v = tl.gather(y0, src_i, 0)
        w_inv = tl.load(k_inv_ptr + k_safe * K + kk, mask=mask, other=0.0)
        r_prec = r_prec + w_inv * rk_v
        y0_prec = y0_prec + w_inv * yk_v
        if GEOMETRIC:
            sk_v = tl.gather(s0, src_i, 0)
            w_sm = tl.load(k_sm_ptr + k_safe * K + kk, mask=mask, other=0.0)
            s0_sm = s0_sm + w_sm * sk_v

    yKy = tl.sum(tl.where(mask, y0 * y0_prec, 0.0), axis=0)
    if GEOMETRIC:
        sKs = tl.sum(tl.where(mask, s0 * s0_sm, 0.0), axis=0)
        ratio = tl.where(yKy > 0.0, sKs / yKy, -1.0)
        gamma_raw = tl.where(ratio > 0.0, tl.sqrt(tl.maximum(ratio, 0.0)), -1.0)
    else:
        denom = rho0 * yKy
        gamma_raw = tl.where(denom > 0.0, 1.0 / denom, -1.0)
    g_ok = active0 & (gamma_raw == gamma_raw) & (tl.abs(gamma_raw) < 1.0e38) & (gamma_raw > 0.0)
    gamma = tl.where(g_ok, gamma_raw, eps)
    r = r_prec * gamma

    last = tl.maximum(tl.minimum(new_count, M) - 1, 0)
    for _rev in range(0, last):
        k = last - _rev
        logical = (new_head - 1 - k + M) % M
        off = (logical * B + b) * D + d
        sk = tl.load(s_ptr + off, mask=mask, other=0.0)
        yk = tl.load(y_ptr + off, mask=mask, other=0.0)
        rk = tl.load(rho_ptr + logical * B + b)
        ak = tl.sum(tl.where(mi == k, alpha_vec, 0.0), axis=0)
        corr = ak - rk * tl.sum(tl.where(mask, yk * r, 0.0), axis=0)
        r = r + corr * sk

    corr0 = a0 - rho0 * tl.sum(tl.where(mask, y0 * r, 0.0), axis=0)
    r = r + corr0 * s0

    if SCALE_STEP:
        if SCALAR_LIMIT:
            smax = tl.load(step_max_ptr)
        else:
            smax = tl.load(step_max_ptr + d, mask=mask, other=1.0)
        ratio_s = tl.where(mask, tl.abs(r) / smax, 0.0)
        max_r = tl.maximum(tl.max(ratio_s, axis=0), 1.0)
        r = r / max_r

    old_dir = tl.load(dir_ptr + bd, mask=mask, other=0.0)
    new_dir = tl.where(backtrack, old_dir, -r)
    tl.store(dir_ptr + bd, new_dir, mask=mask)

    bv = tl.load(beta_ptr + b)
    for j in tl.static_range(0, M_LS):
        sc = tl.load(scales_ptr + j)
        cand = q + (bv * sc) * new_dir
        tl.store(cand_ptr + (b * M_LS + j) * D + d, cand, mask=mask)



# =============================================================================
# K5a: Vectorized 2D B-spline pack_ctrl kernel
# =============================================================================
@_jit_or_stub
def _bspline_pack_ctrl_vec_kernel(
    u_ptr,
    s_pos_ptr, s_vel_ptr, s_acc_ptr, s_jrk_ptr,
    g_pos_ptr, g_vel_ptr, g_acc_ptr, g_jrk_ptr,
    start_idx_ptr, goal_idx_ptr, traj_dt_ptr, implicit_ptr, bcoeff_ptr,
    c_mat_ptr, out_dt_ptr, inv_kdt_ptr, imp_f32_ptr,
    B,
    K: tl.constexpr, D: tl.constexpr, SUP: tl.constexpr, INTERVALS: tl.constexpr,
    TILE_K: tl.constexpr, TILE_D: tl.constexpr,
):
    b = tl.program_id(0)
    d = tl.arange(0, TILE_D)
    md = d < D
    bd_stride = B * D
    col_off = b * D + d

    s_row = tl.load(start_idx_ptr + b)
    g_row = tl.load(goal_idx_ptr + b)
    dt = tl.load(traj_dt_ptr + g_row)
    imp_u = tl.load(implicit_ptr + g_row)
    w_imp = tl.where(imp_u != 0, 1.0, 0.0)
    w_nimp = 1.0 - w_imp

    kdt = tl.maximum(dt, 1.0e-6) * float(INTERVALS)
    kdt2 = kdt * kdt
    kdt3 = kdt2 * kdt
    tl.store(out_dt_ptr + b, dt)
    tl.store(inv_kdt_ptr + b, 1.0 / kdt)
    tl.store(imp_f32_ptr + b, w_imp)

    s_off = s_row * D + d
    sp = tl.load(s_pos_ptr + s_off, mask=md, other=0.0)
    sv = tl.load(s_vel_ptr + s_off, mask=md, other=0.0) * kdt
    sa = tl.load(s_acc_ptr + s_off, mask=md, other=0.0) * kdt2
    sj = tl.load(s_jrk_ptr + s_off, mask=md, other=0.0) * kdt3

    g_off = g_row * D + d
    gp = tl.load(g_pos_ptr + g_off, mask=md, other=0.0)
    gv = tl.load(g_vel_ptr + g_off, mask=md, other=0.0) * kdt
    ga = tl.load(g_acc_ptr + g_off, mask=md, other=0.0) * kdt2
    gj = tl.load(g_jrk_ptr + g_off, mask=md, other=0.0) * kdt3

    u_last = tl.load(u_ptr + (b * K + (K - 1)) * D + d, mask=md, other=0.0)

    si = tl.arange(0, SUP)
    c1 = tl.load(bcoeff_ptr + 0 * SUP + si)[:, None]
    c2 = tl.load(bcoeff_ptr + 1 * SUP + si)[:, None]
    c3 = tl.load(bcoeff_ptr + 2 * SUP + si)[:, None]
    s_val = sp[None, :] + sv[None, :] * c1 + sa[None, :] * c2 + sj[None, :] * c3
    g_val = gp[None, :] + gv[None, :] * c1 + ga[None, :] * c2 + gj[None, :] * c3
    m_sup = md[None, :]
    tl.store(c_mat_ptr + si[:, None] * bd_stride + col_off[None, :], s_val, mask=m_sup)
    tl.store(c_mat_ptr + (SUP + K + si[:, None]) * bd_stride + col_off[None, :], w_imp * g_val + w_nimp * u_last[None, :], mask=m_sup)

    ki = tl.arange(0, TILE_K)
    mk = (ki[:, None] < K) & md[None, :]
    uk = tl.load(u_ptr + (b * K + ki[:, None]) * D + d[None, :], mask=mk, other=0.0)
    tl.store(c_mat_ptr + (SUP + ki[:, None]) * bd_stride + col_off[None, :], uk, mask=mk)



# =============================================================================
# K5c: 1-Kernel Fused Wolfe Line Search + Update Best Solution (0.00e+00 Exact!)
# =============================================================================
@_jit_or_stub
def _k5c_wolfe_update_best_kernel(
    x_set_ptr, c_ptr, g_x_ptr, step_ptr,
    base_x_ptr, base_c_ptr, base_g_ptr,
    scale_ptr, beta_ptr,
    sel_x_ptr, sel_c_ptr, sel_g_ptr, sel_idx_ptr,
    exp_x_ptr, exp_c_ptr, exp_g_ptr, exp_idx_ptr,
    out_loc_ptr, out_st_ptr, out_cv_ptr,
    best_c_ptr, best_q_ptr, cur_it_ptr, best_it_ptr, conv_ptr,
    c1, c2, delta_th, rel_th, conv_iter,
    M_LS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    MODE: tl.constexpr, BACKTRACK: tl.constexpr, FUSE_POST: tl.constexpr,
):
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

    if choose_sel:
        tx_s = tl.load(x_set_ptr + sel_flat * D + d, mask=mask, other=0.0)
        tg_s = tl.load(g_x_ptr + sel_flat * D + d, mask=mask, other=0.0)
        tc_s = tl.load(c_ptr + sel_flat)
        sel_x_v = tx_s
        sel_g_v = tg_s
        sel_c_v = tc_s
    else:
        sel_x_v = bx
        sel_g_v = bg
        sel_c_v = bc
    tl.store(sel_x_ptr + bd, sel_x_v, mask=mask)
    tl.store(sel_g_ptr + bd, sel_g_v, mask=mask)
    tl.store(sel_c_ptr + b, sel_c_v)

    if BACKTRACK:
        # When BACKTRACK=True, sel_j == exp_j and choose_sel == choose_exp -> reuse registers, zero 2nd HBM load!
        tl.store(exp_x_ptr + bd, sel_x_v, mask=mask)
        tl.store(exp_g_ptr + bd, sel_g_v, mask=mask)
        tl.store(exp_c_ptr + b, sel_c_v)
    else:
        if choose_exp:
            tx_e = tl.load(x_set_ptr + exp_flat * D + d, mask=mask, other=0.0)
            tg_e = tl.load(g_x_ptr + exp_flat * D + d, mask=mask, other=0.0)
            tc_e = tl.load(c_ptr + exp_flat)
            tl.store(exp_x_ptr + bd, tx_e, mask=mask)
            tl.store(exp_g_ptr + bd, tg_e, mask=mask)
            tl.store(exp_c_ptr + b, tc_e)
        else:
            tl.store(exp_x_ptr + bd, bx, mask=mask)
            tl.store(exp_g_ptr + bd, bg, mask=mask)
            tl.store(exp_c_ptr + b, bc)

    out_sel_i = tl.where(choose_sel, sel_flat, -1)
    out_exp_i = tl.where(choose_exp, exp_flat, -1)
    for j in range(0, M_LS):
        tl.store(sel_idx_ptr + b * M_LS + j, out_sel_i)
        tl.store(exp_idx_ptr + b * M_LS + j, out_exp_i)

    if FUSE_POST and BACKTRACK:
        tl.store(beta_ptr + b, tl.where(choose_exp, 1.0, beta_b * 0.1))
        tl.store(out_loc_ptr + b, tl.where(choose_exp, exp_flat, -1))
        tl.store(out_st_ptr + b, tl.where(choose_exp, status, 5))
    else:
        tl.store(out_loc_ptr + b, tl.where(choose_exp, exp_flat, -1))
        tl.store(out_st_ptr + b, status)
    cv_val = tl.where(hw, 1, 0) if (MODE == 0 or MODE == 1) else tl.where(choose_exp, 1, 0)
    tl.store(out_cv_ptr + b, cv_val.to(tl.uint8))

    # --- Fused update_best_solution (skip best_q HBM load+store when !upd!) ---
    best_c = tl.load(best_c_ptr + b)
    cd = best_c - sel_c_v
    cr = cd / (best_c + 1.0e-8)
    upd = (cd > delta_th) & (cr > rel_th)
    if upd:
        tl.store(best_c_ptr + b, sel_c_v)
        tl.store(best_q_ptr + bd, sel_x_v, mask=mask)
    cit = tl.load(cur_it_ptr + b).to(tl.int32) + 1
    bit = tl.load(best_it_ptr + b).to(tl.int32)
    new_bit = tl.where(upd, cit, bit)
    tl.store(cur_it_ptr + b, cit.to(cur_it_ptr.dtype.element_ty))
    tl.store(best_it_ptr + b, new_bit.to(best_it_ptr.dtype.element_ty))
    conv = (new_bit + conv_iter) <= cit
    tl.store(conv_ptr + b, tl.where(conv, 1, 0).to(conv_ptr.dtype.element_ty))
