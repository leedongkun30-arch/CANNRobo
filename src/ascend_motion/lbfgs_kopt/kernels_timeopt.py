"""Triton-Ascend bit-exact IRLS fitter, Seed IK rank+gather, and TimeOpt kernels (K11-K13c)."""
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
# K11: B-Spline IRLS Fit4 Complete 4-Kernel Fusion (0.00e+00 Exact!)
# =============================================================================
@_jit_or_stub
def _k11_required_dt_kernel(
    v_ptr, a_ptr, j_ptr, mv_ptr, ma_ptr, mj_ptr, dt_ptr, out_ptr,
    dt_scale_f: tl.constexpr,
    DT_IS_SCALAR: tl.constexpr,
    D: tl.constexpr, N_HD: tl.constexpr, TILE_N: tl.constexpr,
):
    b = tl.program_id(0)
    idx = tl.arange(0, TILE_N)
    m = idx < N_HD
    d = idx % D
    off = b * N_HD + idx
    mv = tl.load(mv_ptr + d, mask=m, other=1.0)
    ma = tl.load(ma_ptr + d, mask=m, other=1.0)
    mj = tl.load(mj_ptr + d, mask=m, other=1.0)
    vr = tl.abs(tl.load(v_ptr + off, mask=m, other=0.0)) / mv
    ar = tl.abs(tl.load(a_ptr + off, mask=m, other=0.0)) / ma
    jr = tl.abs(tl.load(j_ptr + off, mask=m, other=0.0)) / mj
    vr = tl.where(m & (vr == vr), vr, 0.0)
    ar = tl.where(m & (ar == ar), ar, 0.0)
    jr = tl.where(m & (jr == jr), jr, 0.0)
    sp = tl.max(vr, axis=0)
    ac = tl.sqrt(tl.max(ar, axis=0))
    jm = tl.max(jr, axis=0)
    jm_f32 = tl.maximum(jm, tl.full([], 1.0e-30, dtype=tl.float32)).to(tl.float32)
    sh = tl.where(jm > 0.0, tl.exp(tl.log(jm_f32) * tl.full([], 0.33333334, dtype=tl.float32)), tl.full([], 0.0, dtype=tl.float32))
    sc = tl.maximum(sp, tl.maximum(ac, sh))
    if DT_IS_SCALAR:
        tl.store(out_ptr + b, sc * dt_scale_f)
    else:
        dt = tl.load(dt_ptr + b)
        tl.store(out_ptr + b, sc * dt * dt_scale_f)


@_jit_or_stub
def _k11_accept_cand_kernel(
    ck_ptr, cv_ptr, ca_ptr, cj_ptr, cdt_ptr,
    ok_ptr, ov_ptr, oa_ptr, oj_ptr, odt_ptr,
    NK: tl.constexpr, N_HD: tl.constexpr, TK: tl.constexpr, TN: tl.constexpr,
):
    b = tl.program_id(0)
    cdt = tl.load(cdt_ptr + b)
    odt = tl.load(odt_ptr + b)
    states_sel = ~(cdt >= odt)
    clock_sel = cdt < odt
    tl.store(odt_ptr + b, tl.where(clock_sel, cdt, odt))
    if states_sel:
        ik = tl.arange(0, TK); mk = ik < NK; offk = b * NK + ik
        tl.store(ok_ptr + offk, tl.load(ck_ptr + offk, mask=mk, other=0.0), mask=mk)
        ih = tl.arange(0, TN); mh = ih < N_HD; offh = b * N_HD + ih
        tl.store(ov_ptr + offh, tl.load(cv_ptr + offh, mask=mh, other=0.0), mask=mh)
        tl.store(oa_ptr + offh, tl.load(ca_ptr + offh, mask=mh, other=0.0), mask=mh)
        tl.store(oj_ptr + offh, tl.load(cj_ptr + offh, mask=mh, other=0.0), mask=mh)


@_jit_or_stub
def _k11_deriv_scale_pack_kernel(
    vr_ptr, ar_ptr, inv_mv2_ptr, inv_ma2_ptr, inv_mj2_ptr,
    ev_ptr, ea_ptr, ej_ptr,
    tv_ptr, ta_ptr, tj_ptr, out_pack_ptr,
    irls_eps,
    H: tl.constexpr, D: tl.constexpr, N_HD: tl.constexpr, TILE_N: tl.constexpr,
):
    b = tl.program_id(0)
    idx = tl.arange(0, TILE_N)
    m = idx < N_HD
    h = idx // D
    d = idx - h * D
    off = b * N_HD + idx
    vr = tl.load(vr_ptr + off, mask=m, other=0.0)
    ar = tl.load(ar_ptr + off, mask=m, other=0.0)
    imv2 = tl.load(inv_mv2_ptr + d, mask=m, other=1.0)
    ima2 = tl.load(inv_ma2_ptr + d, mask=m, other=1.0)
    imj2 = tl.load(inv_mj2_ptr + d, mask=m, other=1.0)
    eps_v = tl.full([], 0.0, dtype=tl.float32) + irls_eps
    v = tl.where(vr == vr, tl.maximum(vr, eps_v), eps_v)
    a = tl.where(ar == ar, tl.maximum(ar, eps_v), eps_v)
    vv = v * v
    wv = ((3.0 * vv) * vv) * imv2
    wa = (1.5 * a) * ima2
    wj = imj2
    p_base = (b * D + d) * (3 * H)
    tl.store(out_pack_ptr + p_base + h, wv, mask=m)
    tl.store(out_pack_ptr + p_base + H + h, wa, mask=m)
    tl.store(out_pack_ptr + p_base + 2 * H + h, wj, mask=m)
    ev = tl.load(ev_ptr + h, mask=m, other=0.0)
    ea = tl.load(ea_ptr + h, mask=m, other=0.0)
    ej = tl.load(ej_ptr + h, mask=m, other=0.0)
    tl.store(tv_ptr + off, wv * ev, mask=m)
    tl.store(ta_ptr + off, wa * ea, mask=m)
    tl.store(tj_ptr + off, wj * ej, mask=m)


@_jit_or_stub
def _k11_irls_prep_wb_bnd_kernel(
    pw_ptr, pb_ptr, bv_ptr, ba_ptr, bj_ptr,
    out_wbt_ptr, out_bnd_ptr,
    D: tl.constexpr, H: tl.constexpr, H3: tl.constexpr, F: tl.constexpr,
    TILE_H3: tl.constexpr, TILE_F: tl.constexpr,
):
    sys_id = tl.program_id(0)
    b = sys_id // D
    d = sys_id - b * D
    h3 = tl.arange(0, TILE_H3)
    f = tl.arange(0, TILE_F)
    mh3 = h3 < H3
    mf = f < F
    pw = tl.load(pw_ptr + sys_id * H3 + h3, mask=mh3, other=0.0)
    pb = tl.load(pb_ptr + h3[:, None] * F + f[None, :], mask=mh3[:, None] & mf[None, :], other=0.0)
    wbt = tl.trans(pw[:, None] * pb)
    tl.store(out_wbt_ptr + sys_id * (F * H3) + f[:, None] * H3 + h3[None, :], wbt, mask=mf[:, None] & mh3[None, :])
    mh = h3 < H
    b_off = (b * H + h3) * D + d
    v_b = tl.load(bv_ptr + b_off, mask=mh, other=0.0)
    a_b = tl.load(ba_ptr + b_off, mask=mh, other=0.0)
    j_b = tl.load(bj_ptr + b_off, mask=mh, other=0.0)
    tl.store(out_bnd_ptr + sys_id * H3 + h3, v_b, mask=mh)
    tl.store(out_bnd_ptr + sys_id * H3 + H + h3, a_b, mask=mh)
    tl.store(out_bnd_ptr + sys_id * H3 + 2 * H + h3, j_b, mask=mh)


@_jit_or_stub
def _k11_irls_assemble_sys_kernel(
    pn_ptr, pen_ptr, scale_ptr,
    prhs_ptr, wbb_ptr, ck_ptr,
    out_norm_ptr, out_rhs_ptr,
    diag_val, tr_scale,
    D: tl.constexpr, F: tl.constexpr, K_TOT: tl.constexpr, TILE_F: tl.constexpr,
):
    sys_id = tl.program_id(0)
    b = sys_id // D
    d = sys_id - b * D
    r = tl.arange(0, TILE_F)
    c = tl.arange(0, TILE_F)
    mr = r < F; mc = c < F; m2 = mr[:, None] & mc[None, :]
    sc = tl.load(scale_ptr + b)
    ff = F * F
    pn = tl.load(pn_ptr + r[:, None] * F + c[None, :], mask=m2, other=0.0)
    pen = tl.load(pen_ptr + sys_id * ff + r[:, None] * F + c[None, :], mask=m2, other=0.0)
    pen_sym = 0.5 * (pen + tl.trans(pen))
    eye = tl.where(r[:, None] == c[None, :], diag_val, 0.0)
    norm = pn + sc * pen_sym + eye
    tl.store(out_norm_ptr + sys_id * ff + r[:, None] * F + c[None, :], norm, mask=m2)

    pr = tl.load(prhs_ptr + (b * F + r) * D + d, mask=mr, other=0.0)
    wb = tl.load(wbb_ptr + sys_id * F + r, mask=mr, other=0.0)
    ak = tl.load(ck_ptr + (b * K_TOT + r) * D + d, mask=mr, other=0.0)
    rhs = pr - sc * wb + tr_scale * ak
    tl.store(out_rhs_ptr + sys_id * F + r, rhs, mask=mr)


@_jit_or_stub
def _k11_irls_unpack_knots_kernel(
    sol_ptr, goal_ptr, out_ck_ptr,
    D: tl.constexpr, F: tl.constexpr, K_TOT: tl.constexpr, TILE_F: tl.constexpr, TILE_D: tl.constexpr,
):
    b = tl.program_id(0)
    f = tl.arange(0, TILE_F)
    d = tl.arange(0, TILE_D)
    mf = f < F; md = d < D; m2 = mf[:, None] & md[None, :]
    s_v = tl.load(sol_ptr + (b * D + d[None, :]) * F + f[:, None], mask=m2, other=0.0)
    tl.store(out_ck_ptr + (b * K_TOT + f[:, None]) * D + d[None, :], s_v, mask=m2)
    g_v = tl.load(goal_ptr + b * D + d, mask=md, other=0.0)
    tl.store(out_ck_ptr + (b * K_TOT + F) * D + d, g_v, mask=md)



# =============================================================================
# K12: 1-Kernel Fused Seed IK Rank + Top-K Gather (Replaces ~45 tiny aclnn ops!)
# =============================================================================
@_jit_or_stub
def _k12_ik_rank_gather_kernel(
    conv_ptr, feas_ptr,
    m0_ptr, m1_ptr, m2_ptr,
    w0, w1, w2,
    q_ptr, tpos_ptr, tquat_ptr, com_ptr,
    perr_ptr, rerr_ptr, gidx_ptr,
    out_idx_ptr, out_q_ptr, out_succ_ptr, out_feas_ptr,
    out_tpos_ptr, out_tquat_ptr, out_com_ptr,
    out_perr_ptr, out_rerr_ptr, out_gidx_ptr,
    N_SEEDS: tl.constexpr, TILE_N: tl.constexpr,
    R_RET: tl.constexpr, D: tl.constexpr, TILE_D: tl.constexpr,
    REQ_CONV: tl.constexpr, HAS_M1: tl.constexpr, HAS_M2: tl.constexpr,
    HAS_PERR: tl.constexpr, HAS_RERR: tl.constexpr, HAS_GIDX: tl.constexpr,
):
    offs = tl.arange(0, TILE_N)
    mn = offs < N_SEEDS
    feas = tl.load(feas_ptr + offs, mask=mn, other=0).to(tl.int32) != 0
    if REQ_CONV:
        conv = tl.load(conv_ptr + offs, mask=mn, other=0).to(tl.int32) != 0
        succ = conv & feas
    else:
        succ = feas

    cost = tl.load(m0_ptr + offs, mask=mn, other=0.0) * w0
    if HAS_M1:
        cost = cost + tl.load(m1_ptr + offs, mask=mn, other=0.0) * w1
    if HAS_M2:
        cost = cost + tl.load(m2_ptr + offs, mask=mn, other=0.0) * w2
    cost = tl.where(succ, cost, cost + 1.0e16)
    cost = tl.where(mn, cost, 1.0e38)

    # Active mask for exact stable_topk (smallest cost, tie-break by smallest index)
    avail = mn
    dd = tl.arange(0, TILE_D)
    md = dd < D
    c4 = tl.arange(0, 4)
    m3 = c4 < 3

    for r in range(0, R_RET):
        cur_c = tl.where(avail, cost, 1.0e38)
        mn_v = tl.min(cur_c, axis=0)
        sel = tl.min(tl.where(avail & (cur_c == mn_v), offs, TILE_N), axis=0)
        avail = avail & (offs != sel)

        tl.store(out_idx_ptr + r, sel.to(tl.int64))
        s_ok = tl.sum(tl.where(offs == sel, succ.to(tl.int32), 0), axis=0)
        f_ok = tl.sum(tl.where(offs == sel, feas.to(tl.int32), 0), axis=0)
        tl.store(out_succ_ptr + r, s_ok.to(tl.uint8))
        tl.store(out_feas_ptr + r, f_ok.to(tl.uint8))

        qv = tl.load(q_ptr + sel * D + dd, mask=md, other=0.0)
        tl.store(out_q_ptr + r * D + dd, qv, mask=md)

        tp = tl.load(tpos_ptr + sel * 3 + c4, mask=m3, other=0.0)
        tl.store(out_tpos_ptr + r * 3 + c4, tp, mask=m3)
        tq = tl.load(tquat_ptr + sel * 4 + c4)
        tl.store(out_tquat_ptr + r * 4 + c4, tq)
        cm = tl.load(com_ptr + sel * 4 + c4)
        tl.store(out_com_ptr + r * 4 + c4, cm)

        if HAS_PERR:
            tl.store(out_perr_ptr + r, tl.load(perr_ptr + sel))
        if HAS_RERR:
            tl.store(out_rerr_ptr + r, tl.load(rerr_ptr + sel))
        if HAS_GIDX:
            tl.store(out_gidx_ptr + r, tl.load(gidx_ptr + sel))



# =============================================================================
# K13a: 100% Bit-Exact Fused fast_initialize_fit_kernel (13 tiny ops -> 1 kernel)
# =============================================================================
@_jit_or_stub
def _k13a_init_fit_kernel(
    mm_ptr,
    sp_ptr, sv_ptr, sa_ptr, sj_ptr, gp_ptr,
    c0_ptr, c1_ptr, c2_ptr, c3_ptr, c4_ptr,
    arc_ptr, bnd_ptr,
    knots_ptr, res_ptr,
    F: tl.constexpr, K_TOT: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    TILE_F: tl.constexpr, TILE_D: tl.constexpr, TILE_HD: tl.constexpr,
):
    b = tl.program_id(0)
    ff = tl.arange(0, TILE_F)
    dd = tl.arange(0, TILE_D)
    mf = ff < F
    md = dd < D
    mfd = mf[:, None] & md[None, :]

    c0 = tl.load(c0_ptr + ff, mask=mf, other=0.0)
    c1 = tl.load(c1_ptr + ff, mask=mf, other=0.0)
    c2 = tl.load(c2_ptr + ff, mask=mf, other=0.0)
    c3 = tl.load(c3_ptr + ff, mask=mf, other=0.0)
    c4 = tl.load(c4_ptr + ff, mask=mf, other=0.0)

    bd_off = b * D + dd
    sp = tl.load(sp_ptr + bd_off, mask=md, other=0.0)
    sv = tl.load(sv_ptr + bd_off, mask=md, other=0.0)
    sa = tl.load(sa_ptr + bd_off, mask=md, other=0.0)
    sj = tl.load(sj_ptr + bd_off, mask=md, other=0.0)
    gp = tl.load(gp_ptr + bd_off, mask=md, other=0.0)

    mm = tl.load(mm_ptr + (b * F + ff[:, None]) * D + dd[None, :], mask=mfd, other=0.0)

    # Exact left-to-right float32 accumulation (compiled with enable_fp_fusion=False)
    val = c0[:, None] * sp[None, :]
    val = val + c1[:, None] * sv[None, :]
    val = val + c2[:, None] * sa[None, :]
    val = val + c3[:, None] * sj[None, :]
    val = val + c4[:, None] * gp[None, :]
    val = val + mm

    tl.store(knots_ptr + (b * K_TOT + ff[:, None]) * D + dd[None, :], val, mask=mfd)
    tl.store(knots_ptr + (b * K_TOT + F) * D + dd, gp, mask=md)

    n_hd = H * D
    ar = tl.arange(0, TILE_HD)
    base_hd = b * n_hd
    for off in range(0, n_hd, TILE_HD):
        idx = off + ar
        mhd = idx < n_hd
        a_v = tl.load(arc_ptr + base_hd + idx, mask=mhd, other=0.0)
        b_v = tl.load(bnd_ptr + base_hd + idx, mask=mhd, other=0.0)
        tl.store(res_ptr + base_hd + idx, a_v - b_v, mask=mhd)


# =============================================================================
# K13b: 100% Bit-Exact Fused TimeOpt Finish Status + Copy Kernel (17 ops -> 1)
# =============================================================================
@_jit_or_stub
def _k13b_timeopt_status_copy_kernel(
    val_i8_ptr, hi_ptr, lo_ptr,
    init_u8_ptr, ival_u8_ptr, num_u8_ptr, stat_u8_ptr,
    unif_ptr, timing_ptr,
    out_succ_u8_ptr, out_succ_i8_ptr, out_status_ptr,
    out_num_u8_ptr, out_unif_ptr, out_timing_ptr,
    hi_thr, lo_thr, inf_val,
    B: tl.constexpr, TILE_B: tl.constexpr,
    NT_ELEM: tl.constexpr, TILE_T: tl.constexpr,
):
    bb = tl.arange(0, TILE_B)
    mb = bb < B

    valid = tl.load(val_i8_ptr + bb, mask=mb, other=0).to(tl.int32) != 0
    hi = tl.load(hi_ptr + bb, mask=mb, other=0.0)
    lo = tl.load(lo_ptr + bb, mask=mb, other=0.0)
    init = tl.load(init_u8_ptr + bb, mask=mb, other=0).to(tl.int32) != 0
    ival = tl.load(ival_u8_ptr + bb, mask=mb, other=0).to(tl.int32) != 0
    num = tl.load(num_u8_ptr + bb, mask=mb, other=0).to(tl.int32) != 0
    stat = tl.load(stat_u8_ptr + bb, mask=mb, other=0).to(tl.int32) != 0
    unif = tl.load(unif_ptr + bb, mask=mb, other=0.0)

    succ = valid & (hi >= hi_thr) & (lo <= lo_thr) & init & ival
    st_val = tl.where(~ival, 3, tl.where(~init, 1, tl.where(succ, 0, 2)))
    num_out = num & init & ival
    unif_out = tl.where(stat, 0.0, tl.where(init, unif, inf_val))

    tl.store(out_succ_u8_ptr + bb, tl.where(succ, 1, 0).to(tl.uint8), mask=mb)
    tl.store(out_succ_i8_ptr + bb, tl.where(succ, 1, 0).to(tl.int8), mask=mb)
    tl.store(out_status_ptr + bb, st_val.to(out_status_ptr.dtype.element_ty), mask=mb)
    tl.store(out_num_u8_ptr + bb, tl.where(num_out, 1, 0).to(tl.uint8), mask=mb)
    tl.store(out_unif_ptr + bb, unif_out, mask=mb)

    ar = tl.arange(0, TILE_T)
    for off in range(0, NT_ELEM, TILE_T):
        idx = off + ar
        mt = idx < NT_ELEM
        tv = tl.load(timing_ptr + idx, mask=mt, other=0.0)
        tl.store(out_timing_ptr + idx, tv, mask=mt)


# =============================================================================
# K13c: 100% Bit-Exact Fused trajectory_validation_masks (24 ops -> 1 kernel)
# =============================================================================
@_jit_or_stub
def _k13c_val_masks_kernel(
    p0, p1, p2, p3, p4, p5, p6, p7,
    dyn_ptr, tppv_ptr,
    out_path_ptr, out_coll_ptr, out_dyn_ptr,
    N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr, N3: tl.constexpr,
    N4: tl.constexpr, N5: tl.constexpr, N6: tl.constexpr, N7: tl.constexpr,
    B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr, B3: tl.constexpr,
    B4: tl.constexpr, B5: tl.constexpr, B6: tl.constexpr, B7: tl.constexpr,
    HAS_DYN: tl.constexpr, HAS_TPPV: tl.constexpr, N_TPPV: tl.constexpr,
    TILE: tl.constexpr,
):
    lane = tl.program_id(0)
    ar = tl.arange(0, TILE)
    ok_coll = tl.full((), 1, tl.int32)
    ok_path = tl.full((), 1, tl.int32)
    if HAS_DYN:
        ok_dyn = tl.where(tl.load(dyn_ptr + lane).to(tl.int32) != 0, 1, 0)
    else:
        ok_dyn = tl.full((), 1, tl.int32)

    if B0 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N0
        for off in range(0, N0, TILE):
            idx = off + ar
            m = idx < N0
            v = tl.load(p0 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B0 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B0 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B1 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N1
        for off in range(0, N1, TILE):
            idx = off + ar
            m = idx < N1
            v = tl.load(p1 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B1 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B1 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B2 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N2
        for off in range(0, N2, TILE):
            idx = off + ar
            m = idx < N2
            v = tl.load(p2 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B2 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B2 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B3 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N3
        for off in range(0, N3, TILE):
            idx = off + ar
            m = idx < N3
            v = tl.load(p3 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B3 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B3 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B4 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N4
        for off in range(0, N4, TILE):
            idx = off + ar
            m = idx < N4
            v = tl.load(p4 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B4 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B4 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B5 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N5
        for off in range(0, N5, TILE):
            idx = off + ar
            m = idx < N5
            v = tl.load(p5 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B5 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B5 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B6 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N6
        for off in range(0, N6, TILE):
            idx = off + ar
            m = idx < N6
            v = tl.load(p6 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B6 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B6 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if B7 >= 0:
        bad = tl.full((), 0, tl.int32)
        base = lane * N7
        for off in range(0, N7, TILE):
            idx = off + ar
            m = idx < N7
            v = tl.load(p7 + base + idx, mask=m, other=0.0)
            bad = bad + tl.sum(tl.where(m & (~(v <= 0.0)), 1, 0), axis=0)
        if B7 == 0:
            ok_coll = tl.where(bad > 0, 0, ok_coll)
        elif B7 == 1:
            ok_path = tl.where(bad > 0, 0, ok_path)
        else:
            ok_dyn = tl.where(bad > 0, 0, ok_dyn)

    if HAS_TPPV:
        bad = tl.full((), 0, tl.int32)
        base = lane * N_TPPV
        for off in range(0, N_TPPV, TILE):
            idx = off + ar
            m = idx < N_TPPV
            v = tl.load(tppv_ptr + base + idx, mask=m, other=1).to(tl.int32)
            bad = bad + tl.sum(tl.where(m & (v == 0), 1, 0), axis=0)
        ok_path = tl.where(bad > 0, 0, ok_path)

    tl.store(out_path_ptr + lane, ok_path.to(tl.uint8))
    tl.store(out_coll_ptr + lane, ok_coll.to(tl.uint8))
    tl.store(out_dyn_ptr + lane, ok_dyn.to(tl.uint8))
