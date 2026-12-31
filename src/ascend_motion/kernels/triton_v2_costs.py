"""S3b: Fused Triton-Ascend CSpace State Cost & Position Cost for cuRobo v2 on Ascend 910B3.

Eliminates ~40 eager Torch ops + torch.arange allocations per rollout step in
torch_cspace_state.state_cost and torch_cspace_position.position_cost.
Fully NPUGraph-capturable.
"""
from contextlib import ExitStack, contextmanager
import inspect
from unittest.mock import patch

import torch
import triton
import triton.language as tl

_STATE_USE_GRAD_INPUT = False
_POSE_USE_GRAD_INPUT = False


def _find_param_idx(fn, name):
    params = list(inspect.signature(fn).parameters.keys())
    return params.index(name) if name in params else -1


@triton.jit
def _atan2_pos_f32(y, x):
    """Exact FP32 atan2(y, x) for y >= 0, x >= 0 (max err 3.8e-8, pure Ascend vector FMA)."""
    swap = y > x
    a = tl.where(swap, x, y)
    b = tl.maximum(tl.where(swap, y, x), 1.0e-30)
    t = a / b
    t2 = t * t
    p = t * ((((((((-0.0040540580 * t2 + 0.0218612288) * t2 - 0.0559098861) * t2 + 0.0964200441) * t2 - 0.1390853351) * t2 + 0.1994653599) * t2 - 0.3332985605) * t2 + 0.9999993329))
    res = tl.where(swap, 1.5707963267948966 - p, p)
    return tl.where((y <= 0.0) & (x <= 0.0), 0.0, res)


@triton.jit
def _bound_delta_inline(val, lo, hi, act):
    pad = act * (hi - lo)
    slo = lo + pad
    shi = hi - pad
    return tl.where(val < slo, val - slo, tl.where(val > shi, val - shi, 0.0))


@triton.jit
def _sq_term_inline(val, w, POS_ONLY: tl.constexpr):
    if POS_ONLY:
        w = tl.maximum(w, 0.0)
    g = val * w
    return 0.5 * g * val, g


@triton.jit
def _v2_cspace_state_soa_kernel(
    pos_ptr, vel_ptr, acc_ptr, jrk_ptr, eff_ptr,  # [D, B*H] SoA!
    dt_ptr, tgt_pos_ptr, tgt_idx_ptr,
    pb_ptr, vb_ptr, ab_ptr, jb_ptr, eb_ptr,
    w_ptr, act_ptr, reg_ptr,
    tw_ptr, ntf_ptr, tdof_ptr,
    out_cost_ptr,                                  # [B, H, D] AoS (expected by CostCollection)
    out_gp_ptr, out_gv_ptr, out_ga_ptr, out_gj_ptr, out_ge_ptr,  # [D, B*H] SoA!
    B, H, D: tl.constexpr,
    RETIME_W: tl.constexpr,
    RETIME_REG: tl.constexpr,
    COMP_EFF: tl.constexpr,
    WRITE_STATE_G: tl.constexpr,
    WRITE_EFF_G: tl.constexpr,
    POS_ONLY: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TILE_D: tl.constexpr,
):
    """Wave 3B Zero-Transpose SoA CSpace State kernel: [TILE_D, BLOCK_H] 100% stride-1 coalesced DMA!"""
    b = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, TILE_D)
    mh = h < H
    md = d < D
    m_soa = md[:, None] & mh[None, :]
    m_aos = mh[:, None] & md[None, :]
    n_tot = B * H
    s_idx = d[:, None] * n_tot + (b * H + h[None, :])
    a_idx = (b * H + h[:, None]) * D + d[None, :]

    dt = tl.load(dt_ptr + b)
    dt2 = dt * dt
    dt3 = dt2 * dt

    p = tl.load(pos_ptr + s_idx, mask=m_soa, other=0.0)
    v = tl.load(vel_ptr + s_idx, mask=m_soa, other=0.0)
    a = tl.load(acc_ptr + s_idx, mask=m_soa, other=0.0)
    j = tl.load(jrk_ptr + s_idx, mask=m_soa, other=0.0)

    wp = tl.load(w_ptr + 0); wv = tl.load(w_ptr + 1); wa = tl.load(w_ptr + 2); wj = tl.load(w_ptr + 3); we = tl.load(w_ptr + 4)
    rv = tl.load(reg_ptr + 0); ra = tl.load(reg_ptr + 1); rj = tl.load(reg_ptr + 2); re = tl.load(reg_ptr + 3); ren = tl.load(reg_ptr + 4)

    if RETIME_W:
        wv = dt * wv; wa = dt2 * wa; wj = dt3 * wj
    if RETIME_REG:
        rv = dt * rv; ra = dt2 * ra; rj = dt3 * rj; ren = dt * ren

    ap = tl.load(act_ptr + 0); av = tl.load(act_ptr + 1); aa = tl.load(act_ptr + 2); aj = tl.load(act_ptr + 3); ae = tl.load(act_ptr + 4)

    plo = tl.load(pb_ptr + d, mask=md, other=-10.0)[:, None]; phi = tl.load(pb_ptr + D + d, mask=md, other=10.0)[:, None]
    vlo = tl.load(vb_ptr + d, mask=md, other=-10.0)[:, None]; vhi = tl.load(vb_ptr + D + d, mask=md, other=10.0)[:, None]
    alo = tl.load(ab_ptr + d, mask=md, other=-10.0)[:, None]; ahi = tl.load(ab_ptr + D + d, mask=md, other=10.0)[:, None]
    jlo = tl.load(jb_ptr + d, mask=md, other=-10.0)[:, None]; jhi = tl.load(jb_ptr + D + d, mask=md, other=10.0)[:, None]

    dp = _bound_delta_inline(p, plo, phi, ap)
    dv = _bound_delta_inline(v, vlo, vhi, av)
    da = _bound_delta_inline(a, alo, ahi, aa)
    dj = _bound_delta_inline(j, jlo, jhi, aj)

    cp, gp = _sq_term_inline(dp, wp, False)
    cv, gv = _sq_term_inline(dv, wv, False)
    ca, ga = _sq_term_inline(da, wa, False)
    cj, gj = _sq_term_inline(dj, wj, False)
    cost = cp + cv + ca + cj

    base_tw = tl.load(tw_ptr + 0)
    ntf = tl.load(ntf_ptr + 0)
    tdof = tl.load(tdof_ptr + d, mask=md, other=1.0)[:, None]
    is_term = (h == (H - 1))[None, :]
    if POS_ONLY:
        is_term = is_term | (base_tw <= 0.0)
    step_w = tl.where(is_term, base_tw, base_tw * ntf)
    tgt_w = step_w * tdof
    act_tgt = step_w > 0.0
    if POS_ONLY:
        act_tgt = act_tgt & (tgt_w > 0.0)
    t_row = tl.load(tgt_idx_ptr + b)
    t_val = tl.load(tgt_pos_ptr + t_row * D + d, mask=md, other=0.0)[:, None]
    tdelta = tl.where(act_tgt, p - t_val, 0.0)
    tw_eff = tl.where(act_tgt, tgt_w, 0.0)
    cost = cost + tw_eff * tdelta * tdelta
    gp = gp + 2.0 * tw_eff * tdelta

    crv, grv = _sq_term_inline(v, rv, POS_ONLY)
    cra, gra = _sq_term_inline(a, ra, POS_ONLY)
    crj, grj = _sq_term_inline(j, rj, POS_ONLY)
    cost = cost + crv + cra + crj
    gv = gv + grv
    ga = ga + gra
    gj = gj + grj

    if COMP_EFF:
        e = tl.load(eff_ptr + s_idx, mask=m_soa, other=0.0)
        elo = tl.load(eb_ptr + d, mask=md, other=-100.0)[:, None]; ehi = tl.load(eb_ptr + D + d, mask=md, other=100.0)[:, None]
        de = _bound_delta_inline(e, elo, ehi, ae)
        ce, ge = _sq_term_inline(de, we, POS_ONLY)
        cre, gre = _sq_term_inline(e, re, POS_ONLY)
        cost = cost + ce + cre
        ge = ge + gre

        en_w = tl.maximum(ren, 0.0)
        en_val = e * v * dt
        cost = cost + en_w * en_val * en_val
        en_g = 2.0 * en_w * en_val * dt
        gv = gv + en_g * e
        ge = ge + en_g * v

        if WRITE_EFF_G:
            tl.store(out_ge_ptr + s_idx, ge, mask=m_soa)

    tl.store(out_cost_ptr + a_idx, tl.trans(cost), mask=m_aos)
    if WRITE_STATE_G:
        tl.store(out_gp_ptr + s_idx, gp, mask=m_soa)
        tl.store(out_gv_ptr + s_idx, gv, mask=m_soa)
        tl.store(out_ga_ptr + s_idx, ga, mask=m_soa)
        tl.store(out_gj_ptr + s_idx, gj, mask=m_soa)


@triton.jit
def _v2_cspace_state_2d_kernel(
    pos_ptr, vel_ptr, acc_ptr, jrk_ptr, eff_ptr,
    dt_ptr, tgt_pos_ptr, tgt_idx_ptr,
    pb_ptr, vb_ptr, ab_ptr, jb_ptr, eb_ptr,
    w_ptr, act_ptr, reg_ptr,
    tw_ptr, ntf_ptr, tdof_ptr,
    out_cost_ptr, out_gp_ptr, out_gv_ptr, out_ga_ptr, out_gj_ptr, out_ge_ptr,
    B, H, D: tl.constexpr,
    RETIME_W: tl.constexpr,
    RETIME_REG: tl.constexpr,
    COMP_EFF: tl.constexpr,
    WRITE_STATE_G: tl.constexpr,
    WRITE_EFF_G: tl.constexpr,
    POS_ONLY: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TILE_D: tl.constexpr,
):
    """2D (B, H_tile) x TILE_D CSpace State kernel: ZERO indirect modulo gathers, 100% 40-core occupancy!"""
    b = tl.program_id(0)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    d = tl.arange(0, TILE_D)
    mh = h < H
    md = d < D
    m2 = mh[:, None] & md[None, :]
    idx = (b * H + h[:, None]) * D + d[None, :]

    dt = tl.load(dt_ptr + b)
    dt2 = dt * dt
    dt3 = dt2 * dt

    p = tl.load(pos_ptr + idx, mask=m2, other=0.0)
    v = tl.load(vel_ptr + idx, mask=m2, other=0.0)
    a = tl.load(acc_ptr + idx, mask=m2, other=0.0)
    j = tl.load(jrk_ptr + idx, mask=m2, other=0.0)

    wp = tl.load(w_ptr + 0); wv = tl.load(w_ptr + 1); wa = tl.load(w_ptr + 2); wj = tl.load(w_ptr + 3); we = tl.load(w_ptr + 4)
    rv = tl.load(reg_ptr + 0); ra = tl.load(reg_ptr + 1); rj = tl.load(reg_ptr + 2); re = tl.load(reg_ptr + 3); ren = tl.load(reg_ptr + 4)

    if RETIME_W:
        wv = dt * wv; wa = dt2 * wa; wj = dt3 * wj
    if RETIME_REG:
        rv = dt * rv; ra = dt2 * ra; rj = dt3 * rj; ren = dt * ren

    ap = tl.load(act_ptr + 0); av = tl.load(act_ptr + 1); aa = tl.load(act_ptr + 2); aj = tl.load(act_ptr + 3); ae = tl.load(act_ptr + 4)

    plo = tl.load(pb_ptr + d, mask=md, other=-10.0)[None, :]; phi = tl.load(pb_ptr + D + d, mask=md, other=10.0)[None, :]
    vlo = tl.load(vb_ptr + d, mask=md, other=-10.0)[None, :]; vhi = tl.load(vb_ptr + D + d, mask=md, other=10.0)[None, :]
    alo = tl.load(ab_ptr + d, mask=md, other=-10.0)[None, :]; ahi = tl.load(ab_ptr + D + d, mask=md, other=10.0)[None, :]
    jlo = tl.load(jb_ptr + d, mask=md, other=-10.0)[None, :]; jhi = tl.load(jb_ptr + D + d, mask=md, other=10.0)[None, :]

    dp = _bound_delta_inline(p, plo, phi, ap)
    dv = _bound_delta_inline(v, vlo, vhi, av)
    da = _bound_delta_inline(a, alo, ahi, aa)
    dj = _bound_delta_inline(j, jlo, jhi, aj)

    cp, gp = _sq_term_inline(dp, wp, False)
    cv, gv = _sq_term_inline(dv, wv, False)
    ca, ga = _sq_term_inline(da, wa, False)
    cj, gj = _sq_term_inline(dj, wj, False)
    cost = cp + cv + ca + cj

    base_tw = tl.load(tw_ptr + 0)
    ntf = tl.load(ntf_ptr + 0)
    tdof = tl.load(tdof_ptr + d, mask=md, other=1.0)[None, :]
    is_term = (h == (H - 1))[:, None]
    if POS_ONLY:
        is_term = is_term | (base_tw <= 0.0)
    step_w = tl.where(is_term, base_tw, base_tw * ntf)
    tgt_w = step_w * tdof
    act_tgt = step_w > 0.0
    if POS_ONLY:
        act_tgt = act_tgt & (tgt_w > 0.0)
    t_row = tl.load(tgt_idx_ptr + b)
    t_val = tl.load(tgt_pos_ptr + t_row * D + d, mask=md, other=0.0)[None, :]
    tdelta = tl.where(act_tgt, p - t_val, 0.0)
    tw_eff = tl.where(act_tgt, tgt_w, 0.0)
    cost = cost + tw_eff * tdelta * tdelta
    gp = gp + 2.0 * tw_eff * tdelta

    crv, grv = _sq_term_inline(v, rv, POS_ONLY)
    cra, gra = _sq_term_inline(a, ra, POS_ONLY)
    crj, grj = _sq_term_inline(j, rj, POS_ONLY)
    cost = cost + crv + cra + crj
    gv = gv + grv
    ga = ga + gra
    gj = gj + grj

    if COMP_EFF:
        e = tl.load(eff_ptr + idx, mask=m2, other=0.0)
        elo = tl.load(eb_ptr + d, mask=md, other=-100.0)[None, :]; ehi = tl.load(eb_ptr + D + d, mask=md, other=100.0)[None, :]
        de = _bound_delta_inline(e, elo, ehi, ae)
        ce, ge = _sq_term_inline(de, we, POS_ONLY)
        cre, gre = _sq_term_inline(e, re, POS_ONLY)
        cost = cost + ce + cre
        ge = ge + gre

        en_w = tl.maximum(ren, 0.0)
        en_val = e * v * dt
        cost = cost + en_w * en_val * en_val
        en_g = 2.0 * en_w * en_val * dt
        gv = gv + en_g * e
        ge = ge + en_g * v

        if WRITE_EFF_G:
            tl.store(out_ge_ptr + idx, ge, mask=m2)

    tl.store(out_cost_ptr + idx, cost, mask=m2)
    if WRITE_STATE_G:
        tl.store(out_gp_ptr + idx, gp, mask=m2)
        tl.store(out_gv_ptr + idx, gv, mask=m2)
        tl.store(out_ga_ptr + idx, ga, mask=m2)
        tl.store(out_gj_ptr + idx, gj, mask=m2)


@triton.jit
def _v2_cspace_state_kernel(
    pos_ptr, vel_ptr, acc_ptr, jrk_ptr, eff_ptr,
    dt_ptr, tgt_pos_ptr, tgt_idx_ptr,
    pb_ptr, vb_ptr, ab_ptr, jb_ptr, eb_ptr,
    w_ptr, act_ptr, reg_ptr,
    tw_ptr, ntf_ptr, tdof_ptr,
    out_cost_ptr, out_gp_ptr, out_gv_ptr, out_ga_ptr, out_gj_ptr, out_ge_ptr,
    B, H, D,
    RETIME_W: tl.constexpr,
    RETIME_REG: tl.constexpr,
    COMP_EFF: tl.constexpr,
    WRITE_STATE_G: tl.constexpr,
    WRITE_EFF_G: tl.constexpr,
    POS_ONLY: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    total = B * H * D
    mask = idx < total

    d = idx % D
    bh = idx // D
    h = bh % H
    b = bh // H

    dt = tl.load(dt_ptr + b, mask=mask, other=0.02)
    dt2 = dt * dt
    dt3 = dt2 * dt

    p = tl.load(pos_ptr + idx, mask=mask, other=0.0)
    v = tl.load(vel_ptr + idx, mask=mask, other=0.0)
    a = tl.load(acc_ptr + idx, mask=mask, other=0.0)
    j = tl.load(jrk_ptr + idx, mask=mask, other=0.0)

    wp = tl.load(w_ptr + 0)
    wv = tl.load(w_ptr + 1)
    wa = tl.load(w_ptr + 2)
    wj = tl.load(w_ptr + 3)
    we = tl.load(w_ptr + 4)

    rv = tl.load(reg_ptr + 0)
    ra = tl.load(reg_ptr + 1)
    rj = tl.load(reg_ptr + 2)
    re = tl.load(reg_ptr + 3)
    ren = tl.load(reg_ptr + 4)

    if RETIME_W:
        wv = dt * wv
        wa = dt2 * wa
        wj = dt3 * wj
    if RETIME_REG:
        rv = dt * rv
        ra = dt2 * ra
        rj = dt3 * rj
        ren = dt * ren

    ap = tl.load(act_ptr + 0)
    av = tl.load(act_ptr + 1)
    aa = tl.load(act_ptr + 2)
    aj = tl.load(act_ptr + 3)
    ae = tl.load(act_ptr + 4)

    plo = tl.load(pb_ptr + d, mask=mask, other=-10.0); phi = tl.load(pb_ptr + D + d, mask=mask, other=10.0)
    vlo = tl.load(vb_ptr + d, mask=mask, other=-10.0); vhi = tl.load(vb_ptr + D + d, mask=mask, other=10.0)
    alo = tl.load(ab_ptr + d, mask=mask, other=-10.0); ahi = tl.load(ab_ptr + D + d, mask=mask, other=10.0)
    jlo = tl.load(jb_ptr + d, mask=mask, other=-10.0); jhi = tl.load(jb_ptr + D + d, mask=mask, other=10.0)

    dp = _bound_delta_inline(p, plo, phi, ap)
    dv = _bound_delta_inline(v, vlo, vhi, av)
    da = _bound_delta_inline(a, alo, ahi, aa)
    dj = _bound_delta_inline(j, jlo, jhi, aj)

    cp, gp = _sq_term_inline(dp, wp, False)
    cv, gv = _sq_term_inline(dv, wv, False)
    ca, ga = _sq_term_inline(da, wa, False)
    cj, gj = _sq_term_inline(dj, wj, False)
    cost = cp + cv + ca + cj

    # Target position term
    base_tw = tl.load(tw_ptr + 0)
    ntf = tl.load(ntf_ptr + 0)
    tdof = tl.load(tdof_ptr + d, mask=mask, other=1.0)
    is_term = (h == (H - 1))
    if POS_ONLY:
        is_term = is_term | (base_tw <= 0.0)
    step_w = tl.where(is_term, base_tw, base_tw * ntf)
    tgt_w = step_w * tdof
    act_tgt = step_w > 0.0
    if POS_ONLY:
        act_tgt = act_tgt & (tgt_w > 0.0)
    t_row = tl.where(act_tgt, tl.load(tgt_idx_ptr + b, mask=mask, other=0), 0)
    t_val = tl.load(tgt_pos_ptr + t_row * D + d, mask=mask & act_tgt, other=0.0)
    tdelta = tl.where(act_tgt, p - t_val, 0.0)
    tw_eff = tl.where(act_tgt, tgt_w, 0.0)
    cost = cost + tw_eff * tdelta * tdelta
    gp = gp + 2.0 * tw_eff * tdelta

    # Velocity / Acc / Jerk regularization
    crv, grv = _sq_term_inline(v, rv, POS_ONLY)
    cra, gra = _sq_term_inline(a, ra, POS_ONLY)
    crj, grj = _sq_term_inline(j, rj, POS_ONLY)
    cost = cost + crv + cra + crj
    gv = gv + grv
    ga = ga + gra
    gj = gj + grj

    if COMP_EFF:
        e = tl.load(eff_ptr + idx, mask=mask, other=0.0)
        elo = tl.load(eb_ptr + d, mask=mask, other=-100.0); ehi = tl.load(eb_ptr + D + d, mask=mask, other=100.0)
        de = _bound_delta_inline(e, elo, ehi, ae)
        ce, ge = _sq_term_inline(de, we, POS_ONLY)
        cre, gre = _sq_term_inline(e, re, POS_ONLY)
        cost = cost + ce + cre
        ge = ge + gre

        en_w = tl.maximum(ren, 0.0)
        en_val = e * v * dt
        cost = cost + en_w * en_val * en_val
        en_g = 2.0 * en_w * en_val * dt
        gv = gv + en_g * e
        ge = ge + en_g * v

        if WRITE_EFF_G:
            tl.store(out_ge_ptr + idx, ge, mask=mask)

    tl.store(out_cost_ptr + idx, cost, mask=mask)
    if WRITE_STATE_G:
        tl.store(out_gp_ptr + idx, gp, mask=mask)
        tl.store(out_gv_ptr + idx, gv, mask=mask)
        tl.store(out_ga_ptr + idx, ga, mask=mask)
        tl.store(out_gj_ptr + idx, gj, mask=mask)


def triton_state_cost(
    pos, vel, acc, jerk, effort, state_dt, target_position, target_index,
    p_bound, v_bound, a_bound, j_bound, effort_bound, weight, activation,
    regularization, target_weight, non_terminal_factor, target_dof_weight,
    out_cost, out_gp, out_gv, out_ga, out_gj, out_ge,
    *,
    retime_weights, retime_regularization_weights, compute_effort,
    write_state_grad, write_effort_grad, positive_only,
    _fallback=None,
):
    from triton_v2_kinematics import _SOA_BSPLINE_BY_PTR, _SOA_RNEA_BY_PTR, materialize_aos_bspline
    from triton_v2_rnea import materialize_aos_tau

    if pos.device.type != "npu" or pos.dtype != torch.float32 or pos.ndim != 3:
        materialize_aos_bspline(pos, vel, acc, jerk)
        if compute_effort:
            materialize_aos_tau(effort)
        return _fallback(
            pos, vel, acc, jerk, effort, state_dt, target_position, target_index,
            p_bound, v_bound, a_bound, j_bound, effort_bound, weight, activation,
            regularization, target_weight, non_terminal_factor, target_dof_weight,
            out_cost, out_gp, out_gv, out_ga, out_gj, out_ge,
            retime_weights=retime_weights,
            retime_regularization_weights=retime_regularization_weights,
            compute_effort=compute_effort,
            write_state_grad=write_state_grad,
            write_effort_grad=write_effort_grad,
            positive_only=positive_only,
        )
    b, h, d = pos.shape
    n = b * h
    dummy = pos
    bp = getattr(pos, "_soa_bspline", None)
    if bp is None:
        bp = _SOA_BSPLINE_BY_PTR.get((pos.data_ptr(), vel.data_ptr(), acc.data_ptr(), jerk.data_ptr()))
    elif getattr(vel, "_soa_bspline", None) is not bp or getattr(acc, "_soa_bspline", None) is not bp or getattr(jerk, "_soa_bspline", None) is not bp:
        bp = None
    rp = None
    if compute_effort:
        rp = getattr(effort, "_soa_rnea", None)
        if rp is None:
            rp = _SOA_RNEA_BY_PTR.get(effort.data_ptr())
    use_soa = (
        bp is not None
        and bp.get("aos_skipped", False)
        and bp["p"].shape == (d, n)
        and (not compute_effort or (rp is not None and rp.get("aos_skipped", False) and rp["tau_soa"].shape == (d, n)))
        and d <= 64
        and bool(write_state_grad)
        and (not _STATE_USE_GRAD_INPUT)
    )
    if use_soa:
        block_h = (32 if h > 16 else 16) if d > 16 else (64 if h > 32 else (32 if h > 16 else 16))
        tile_d = triton.next_power_of_2(max(d, 8))
        grid2 = (b, triton.cdiv(h, block_h))
        gp_v = out_gp.view(d, n)
        gv_v = out_gv.view(d, n)
        ga_v = out_ga.view(d, n)
        gj_v = out_gj.view(d, n)
        ge_v = out_ge.view(d, n) if (compute_effort and write_effort_grad) else dummy
        _v2_cspace_state_soa_kernel[grid2](
            bp["p"], bp["v"], bp["a"], bp["j"],
            rp["tau_soa"] if compute_effort else dummy,
            state_dt.reshape(-1).contiguous(),
            target_position.reshape(-1, d).contiguous(),
            target_index.reshape(-1).to(torch.int32).contiguous(),
            p_bound.contiguous(), v_bound.contiguous(), a_bound.contiguous(), j_bound.contiguous(),
            effort_bound.contiguous() if compute_effort else p_bound.contiguous(),
            weight.reshape(-1).contiguous(),
            activation.reshape(-1).contiguous(),
            regularization.reshape(-1).contiguous(),
            target_weight.reshape(-1).contiguous(),
            non_terminal_factor.reshape(-1).contiguous(),
            target_dof_weight.reshape(-1).contiguous(),
            out_cost,
            gp_v, gv_v, ga_v, gj_v, ge_v,
            B=b, H=h, D=d,
            RETIME_W=bool(retime_weights),
            RETIME_REG=bool(retime_regularization_weights),
            COMP_EFF=bool(compute_effort),
            WRITE_STATE_G=True,
            WRITE_EFF_G=bool(write_effort_grad),
            POS_ONLY=bool(positive_only),
            BLOCK_H=block_h,
            TILE_D=tile_d,
            enable_fp_fusion=True,
        )
        bp["cspace_ptrs"] = (out_gp.data_ptr(), out_gv.data_ptr(), out_ga.data_ptr(), out_gj.data_ptr())
        bp["cspace_soa"] = (gp_v, gv_v, ga_v, gj_v)
        if compute_effort and write_effort_grad and rp is not None:
            rp["gtau_ptr"] = out_ge.data_ptr()
            rp["gtau_soa"] = ge_v
        return

    materialize_aos_bspline(pos, vel, acc, jerk)
    if compute_effort:
        materialize_aos_tau(effort)
    if d <= 64:
        block_h = (32 if h > 16 else 16) if d > 16 else (64 if h > 32 else (32 if h > 16 else 16))
        tile_d = triton.next_power_of_2(max(d, 8))
        grid2 = (b, triton.cdiv(h, block_h))
        _v2_cspace_state_2d_kernel[grid2](
            pos.contiguous(), vel.contiguous(), acc.contiguous(), jerk.contiguous(),
            effort.contiguous() if compute_effort else dummy,
            state_dt.reshape(-1).contiguous(),
            target_position.reshape(-1, d).contiguous(),
            target_index.reshape(-1).to(torch.int32).contiguous(),
            p_bound.contiguous(), v_bound.contiguous(), a_bound.contiguous(), j_bound.contiguous(),
            effort_bound.contiguous() if compute_effort else p_bound.contiguous(),
            weight.reshape(-1).contiguous(),
            activation.reshape(-1).contiguous(),
            regularization.reshape(-1).contiguous(),
            target_weight.reshape(-1).contiguous(),
            non_terminal_factor.reshape(-1).contiguous(),
            target_dof_weight.reshape(-1).contiguous(),
            out_cost,
            out_gp if write_state_grad else dummy,
            out_gv if write_state_grad else dummy,
            out_ga if write_state_grad else dummy,
            out_gj if write_state_grad else dummy,
            out_ge if (compute_effort and write_effort_grad) else dummy,
            B=b, H=h, D=d,
            RETIME_W=bool(retime_weights),
            RETIME_REG=bool(retime_regularization_weights),
            COMP_EFF=bool(compute_effort),
            WRITE_STATE_G=bool(write_state_grad),
            WRITE_EFF_G=bool(write_effort_grad),
            POS_ONLY=bool(positive_only),
            BLOCK_H=block_h,
            TILE_D=tile_d,
            enable_fp_fusion=True,
        )
        return
    total = b * h * d
    block_n = 128
    grid = (triton.cdiv(total, block_n),)
    _v2_cspace_state_kernel[grid](
        pos.contiguous(), vel.contiguous(), acc.contiguous(), jerk.contiguous(),
        effort.contiguous() if compute_effort else dummy,
        state_dt.reshape(-1).contiguous(),
        target_position.reshape(-1, d).contiguous(),
        target_index.reshape(-1).to(torch.int32).contiguous(),
        p_bound.contiguous(), v_bound.contiguous(), a_bound.contiguous(), j_bound.contiguous(),
        effort_bound.contiguous() if compute_effort else p_bound.contiguous(),
        weight.reshape(-1).contiguous(),
        activation.reshape(-1).contiguous(),
        regularization.reshape(-1).contiguous(),
        target_weight.reshape(-1).contiguous(),
        non_terminal_factor.reshape(-1).contiguous(),
        target_dof_weight.reshape(-1).contiguous(),
        out_cost,
        out_gp if write_state_grad else dummy,
        out_gv if write_state_grad else dummy,
        out_ga if write_state_grad else dummy,
        out_gj if write_state_grad else dummy,
        out_ge if (compute_effort and write_effort_grad) else dummy,
        B=b, H=h, D=d,
        RETIME_W=bool(retime_weights),
        RETIME_REG=bool(retime_regularization_weights),
        COMP_EFF=bool(compute_effort),
        WRITE_STATE_G=bool(write_state_grad),
        WRITE_EFF_G=bool(write_effort_grad),
        POS_ONLY=bool(positive_only),
        BLOCK_N=block_n,
        enable_fp_fusion=True,
    )


@triton.jit
def _v2_cspace_position_kernel(
    pos_ptr, tau_ptr, tgt_pos_ptr, tgt_idx_ptr,
    pb_ptr, eb_ptr, w_ptr, act_ptr,
    tw_ptr, tdof_ptr, reg_ptr,
    cur_p_ptr, cur_v_ptr, cur_idx_ptr, vb_ptr, dt_ptr,
    out_cost_ptr, out_gp_ptr, out_gtau_ptr,
    B, H, D,
    COMP_EFF: tl.constexpr,
    WRITE_STATE_G: tl.constexpr,
    WRITE_EFF_G: tl.constexpr,
    REQ_POS_TW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    total = B * H * D
    mask = idx < total

    d = idx % D
    bh = idx // D
    b = bh // H

    c_row = tl.load(cur_idx_ptr + b, mask=mask, other=0)
    dt = tl.load(dt_ptr + c_row, mask=mask, other=0.0)
    active = dt > 0.0
    safe_dt = tl.where(active, dt, 1.0)
    cur_p = tl.load(cur_p_ptr + c_row * D + d, mask=mask, other=0.0)

    p = tl.load(pos_ptr + idx, mask=mask, other=0.0)
    w0 = tl.load(w_ptr + 0)
    act0 = tl.load(act_ptr + 0)

    plo_raw = tl.load(pb_ptr + d, mask=mask, other=-10.0)
    phi_raw = tl.load(pb_ptr + D + d, mask=mask, other=10.0)
    pad0 = act0 * (phi_raw - plo_raw)
    lo = plo_raw + pad0
    hi = phi_raw - pad0

    vlo = tl.load(vb_ptr + d, mask=mask, other=-10.0)
    vhi = tl.load(vb_ptr + D + d, mask=mask, other=10.0)
    lo = tl.where(active, tl.maximum(lo, cur_p + vlo * dt), lo)
    hi = tl.where(active, tl.minimum(hi, cur_p + vhi * dt), hi)

    dp = tl.where(p < lo, p - lo, tl.where(p > hi, p - hi, 0.0))
    gp = dp * w0
    cost = 0.5 * gp * dp

    if COMP_EFF:
        tau = tl.load(tau_ptr + idx, mask=mask, other=0.0)
        w1 = tl.load(w_ptr + 1)
        act1 = tl.load(act_ptr + 1)
        elo = tl.load(eb_ptr + d, mask=mask, other=-100.0)
        ehi = tl.load(eb_ptr + D + d, mask=mask, other=100.0)
        dtau_raw = _bound_delta_inline(tau, elo, ehi, act1)
        w1_pos = tl.where(w1 > 0.0, 1.0, 0.0)
        dtau = w1_pos * dtau_raw
        gtau = dtau * tl.maximum(w1, 0.0)
        cost = cost + 0.5 * gtau * dtau
        if WRITE_EFF_G:
            tl.store(out_gtau_ptr + idx, gtau, mask=mask)

    base_tw = tl.load(tw_ptr + 0)
    tdof = tl.load(tdof_ptr + d, mask=mask, other=1.0)
    tw = base_tw * tdof
    t_en = tw > 0.0
    if REQ_POS_TW:
        t_en = t_en & (base_tw > 0.0)
    t_row = tl.where(t_en, tl.load(tgt_idx_ptr + b, mask=mask, other=0), 0)
    t_val = tl.load(tgt_pos_ptr + t_row * D + d, mask=mask, other=0.0)
    err = tl.where(t_en, p - t_val, 0.0)
    tw_eff = tl.where(t_en, tw, 0.0)
    cost = cost + tw_eff * err * err
    gp = gp + 2.0 * tw_eff * err

    implied_v = (p - cur_p) / safe_dt
    reg0 = tl.load(reg_ptr + 0)
    reg1 = tl.load(reg_ptr + 1)
    vw = reg0 * dt
    v_en = active & (vw > 0.0)
    vw_eff = tl.where(v_en, vw, 0.0)
    vv = tl.where(v_en, implied_v, 0.0)
    cost = cost + 0.5 * vw_eff * vv * vv
    gp = gp + vw_eff * vv / safe_dt

    cur_v = tl.load(cur_v_ptr + c_row * D + d, mask=mask, other=0.0)
    aw = reg1 * dt * dt
    a_en = active & (aw > 0.0)
    aw_eff = tl.where(a_en, aw, 0.0)
    ia = tl.where(a_en, (implied_v - cur_v) / safe_dt, 0.0)
    cost = cost + 0.5 * aw_eff * ia * ia
    gp = gp + aw_eff * ia / (safe_dt * safe_dt)

    tl.store(out_cost_ptr + idx, cost, mask=mask)
    if WRITE_STATE_G:
        tl.store(out_gp_ptr + idx, gp, mask=mask)


@triton.jit
def _v2_cspace_position_2d_kernel(
    pos_ptr, tau_ptr, tgt_pos_ptr, tgt_idx_ptr,
    pb_ptr, eb_ptr, w_ptr, act_ptr,
    tw_ptr, tdof_ptr, reg_ptr,
    cur_p_ptr, cur_v_ptr, cur_idx_ptr, vb_ptr, dt_ptr,
    out_cost_ptr, out_gp_ptr, out_gtau_ptr,
    B, H, D: tl.constexpr,
    COMP_EFF: tl.constexpr,
    WRITE_STATE_G: tl.constexpr,
    WRITE_EFF_G: tl.constexpr,
    REQ_POS_TW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILE_D: tl.constexpr,
):
    """Contiguous 2D [BLOCK_N, TILE_D] CSpace position cost kernel (eliminates scattered 1D gathers!)."""
    pid = tl.program_id(0)
    bh = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_tot = B * H
    mn = bh < n_tot
    d = tl.arange(0, TILE_D)
    md = d < D
    m2 = mn[:, None] & md[None, :]
    b = bh // H

    # Load 1D per-DOF constants ONCE per block (no scattered gathers!)
    plo_raw = tl.load(pb_ptr + d, mask=md, other=-10.0)[None, :]
    phi_raw = tl.load(pb_ptr + D + d, mask=md, other=10.0)[None, :]
    vlo = tl.load(vb_ptr + d, mask=md, other=-10.0)[None, :]
    vhi = tl.load(vb_ptr + D + d, mask=md, other=10.0)[None, :]
    tdof = tl.load(tdof_ptr + d, mask=md, other=1.0)[None, :]

    w0 = tl.load(w_ptr + 0)
    act0 = tl.load(act_ptr + 0)
    pad0 = act0 * (phi_raw - plo_raw)
    lo = tl.broadcast_to(plo_raw + pad0, [BLOCK_N, TILE_D])
    hi = tl.broadcast_to(phi_raw - pad0, [BLOCK_N, TILE_D])

    c_row = tl.load(cur_idx_ptr + b, mask=mn, other=0)
    dt = tl.load(dt_ptr + c_row, mask=mn, other=0.0)
    active_1d = dt > 0.0
    any_act = tl.sum((mn & active_1d).to(tl.int32), axis=0) > 0

    off = bh[:, None] * D + d[None, :]
    p = tl.load(pos_ptr + off, mask=m2, other=0.0)

    if any_act:
        dt2d = dt[:, None]
        act2d = active_1d[:, None]
        cur_p = tl.load(cur_p_ptr + c_row[:, None] * D + d[None, :], mask=m2, other=0.0)
        lo = tl.where(act2d, tl.maximum(lo, cur_p + vlo * dt2d), lo)
        hi = tl.where(act2d, tl.minimum(hi, cur_p + vhi * dt2d), hi)

    dp = tl.where(p < lo, p - lo, tl.where(p > hi, p - hi, 0.0))
    gp = dp * w0
    cost = 0.5 * gp * dp

    if COMP_EFF:
        tau = tl.load(tau_ptr + off, mask=m2, other=0.0)
        w1 = tl.load(w_ptr + 1)
        act1 = tl.load(act_ptr + 1)
        elo = tl.load(eb_ptr + d, mask=md, other=-100.0)[None, :]
        ehi = tl.load(eb_ptr + D + d, mask=md, other=100.0)[None, :]
        dtau_raw = _bound_delta_inline(tau, elo, ehi, act1)
        w1_pos = tl.where(w1 > 0.0, 1.0, 0.0)
        dtau = w1_pos * dtau_raw
        gtau = dtau * tl.maximum(w1, 0.0)
        cost = cost + 0.5 * gtau * dtau
        if WRITE_EFF_G:
            tl.store(out_gtau_ptr + off, gtau, mask=m2)

    base_tw = tl.load(tw_ptr + 0)
    if base_tw > 0.0:
        tw = base_tw * tdof
        t_en = tw > 0.0
        t_row = tl.load(tgt_idx_ptr + b, mask=mn, other=0)
        t_val = tl.load(tgt_pos_ptr + t_row[:, None] * D + d[None, :], mask=m2, other=0.0)
        err = tl.where(t_en, p - t_val, 0.0)
        tw_eff = tl.where(t_en, tw, 0.0)
        cost = cost + tw_eff * err * err
        gp = gp + 2.0 * tw_eff * err
    elif not REQ_POS_TW:
        if base_tw != 0.0:
            tw = base_tw * tdof
            t_en = tw > 0.0
            t_row = tl.load(tgt_idx_ptr + b, mask=mn, other=0)
            t_val = tl.load(tgt_pos_ptr + t_row[:, None] * D + d[None, :], mask=m2, other=0.0)
            err = tl.where(t_en, p - t_val, 0.0)
            tw_eff = tl.where(t_en, tw, 0.0)
            cost = cost + tw_eff * err * err
            gp = gp + 2.0 * tw_eff * err

    if any_act:
        reg0 = tl.load(reg_ptr + 0)
        reg1 = tl.load(reg_ptr + 1)
        if (reg0 > 0.0) | (reg1 > 0.0):
            dt2d = dt[:, None]
            act2d = active_1d[:, None]
            safe_dt = tl.where(act2d, dt2d, 1.0)
            cur_p = tl.load(cur_p_ptr + c_row[:, None] * D + d[None, :], mask=m2, other=0.0)
            implied_v = (p - cur_p) / safe_dt
            if reg0 > 0.0:
                vw = reg0 * dt2d
                v_en = act2d & (vw > 0.0)
                vw_eff = tl.where(v_en, vw, 0.0)
                vv = tl.where(v_en, implied_v, 0.0)
                cost = cost + 0.5 * vw_eff * vv * vv
                gp = gp + vw_eff * vv / safe_dt
            if reg1 > 0.0:
                cur_v = tl.load(cur_v_ptr + c_row[:, None] * D + d[None, :], mask=m2, other=0.0)
                aw = reg1 * dt2d * dt2d
                a_en = act2d & (aw > 0.0)
                aw_eff = tl.where(a_en, aw, 0.0)
                ia = tl.where(a_en, (implied_v - cur_v) / safe_dt, 0.0)
                cost = cost + 0.5 * aw_eff * ia * ia
                gp = gp + aw_eff * ia / (safe_dt * safe_dt)

    tl.store(out_cost_ptr + off, cost, mask=m2)
    if WRITE_STATE_G:
        tl.store(out_gp_ptr + off, gp, mask=m2)


def triton_position_cost(
    pos, joint_torque, target_joint_position, idxs_target_joint_position,
    position_limit, effort_limit, weight, activation_distance,
    cspace_target_weight, cspace_target_dof_weight, squared_l2_regularization_weight,
    current_position, current_velocity, idxs_current_state, velocity_limit, state_dt,
    out_cost, out_gp, out_gtau,
    *,
    compute_effort, write_state_grad, write_effort_grad, require_positive_target_weight,
    _fallback=None,
):
    from triton_v2_kinematics import materialize_aos_bspline
    from triton_v2_rnea import materialize_aos_tau

    materialize_aos_bspline(pos)
    if compute_effort:
        materialize_aos_tau(joint_torque)
    if pos.device.type != "npu" or pos.dtype != torch.float32 or pos.ndim != 3:
        return _fallback(
            pos, joint_torque, target_joint_position, idxs_target_joint_position,
            position_limit, effort_limit, weight, activation_distance,
            cspace_target_weight, cspace_target_dof_weight, squared_l2_regularization_weight,
            current_position, current_velocity, idxs_current_state, velocity_limit, state_dt,
            out_cost, out_gp, out_gtau,
            compute_effort=compute_effort, write_state_grad=write_state_grad,
            write_effort_grad=write_effort_grad,
            require_positive_target_weight=require_positive_target_weight,
        )
    b, h, d = pos.shape
    dummy = pos
    n_tot = b * h
    if d <= 64:
        tile_d = triton.next_power_of_2(max(d, 8))
        bn = 128 if (n_tot >= 512 and tile_d <= 16) else (64 if (n_tot >= 256 and tile_d <= 32) else 32)
        _v2_cspace_position_2d_kernel[(triton.cdiv(n_tot, bn),)](
            pos.contiguous(),
            joint_torque.contiguous() if compute_effort else dummy,
            target_joint_position.reshape(-1, d).contiguous(),
            idxs_target_joint_position.reshape(-1).to(torch.int32).contiguous(),
            position_limit.contiguous(),
            effort_limit.contiguous() if compute_effort else position_limit.contiguous(),
            weight.reshape(-1).contiguous(),
            activation_distance.reshape(-1).contiguous(),
            cspace_target_weight.reshape(-1).contiguous(),
            cspace_target_dof_weight.reshape(-1).contiguous(),
            squared_l2_regularization_weight.reshape(-1).contiguous(),
            current_position.reshape(-1, d).contiguous(),
            current_velocity.reshape(-1, d).contiguous(),
            idxs_current_state.reshape(-1).to(torch.int32).contiguous(),
            velocity_limit.contiguous(),
            state_dt.reshape(-1).contiguous(),
            out_cost,
            out_gp if write_state_grad else dummy,
            out_gtau if (compute_effort and write_effort_grad) else dummy,
            B=b, H=h, D=d,
            COMP_EFF=bool(compute_effort),
            WRITE_STATE_G=bool(write_state_grad),
            WRITE_EFF_G=bool(write_effort_grad),
            REQ_POS_TW=bool(require_positive_target_weight),
            BLOCK_N=bn,
            TILE_D=tile_d,
            enable_fp_fusion=True,
        )
        return
    total = b * h * d
    block_n = 256
    _v2_cspace_position_kernel[(triton.cdiv(total, block_n),)](
        pos.contiguous(),
        joint_torque.contiguous() if compute_effort else dummy,
        target_joint_position.reshape(-1, d).contiguous(),
        idxs_target_joint_position.reshape(-1).to(torch.int32).contiguous(),
        position_limit.contiguous(),
        effort_limit.contiguous() if compute_effort else position_limit.contiguous(),
        weight.reshape(-1).contiguous(),
        activation_distance.reshape(-1).contiguous(),
        cspace_target_weight.reshape(-1).contiguous(),
        cspace_target_dof_weight.reshape(-1).contiguous(),
        squared_l2_regularization_weight.reshape(-1).contiguous(),
        current_position.reshape(-1, d).contiguous(),
        current_velocity.reshape(-1, d).contiguous(),
        idxs_current_state.reshape(-1).to(torch.int32).contiguous(),
        velocity_limit.contiguous(),
        state_dt.reshape(-1).contiguous(),
        out_cost,
        out_gp if write_state_grad else dummy,
        out_gtau if (compute_effort and write_effort_grad) else dummy,
        b, h, d,
        COMP_EFF=bool(compute_effort),
        WRITE_STATE_G=bool(write_state_grad),
        WRITE_EFF_G=bool(write_effort_grad),
        REQ_POS_TW=bool(require_positive_target_weight),
        BLOCK_N=block_n,
        enable_fp_fusion=True,
    )


@triton.jit
def _v2_legacy_tool_pose_l1_kernel(
    cur_p_ptr, cur_q_ptr,     # [B, H, 3], [B, H, 4] (L=1 contiguous)
    goal_p_ptr, goal_q_ptr,   # [NG, 3], [NG, 4] (L=1, G=1 contiguous)
    idxs_goal_ptr,            # [B] int32
    weights_ptr,              # [2] (wp, wq)
    term_ax_ptr, oth_ax_ptr,  # [6]
    term_tol_ptr, oth_tol_ptr,# [2]
    project_ptr,              # [1] int32
    out_dist_ptr,             # [B, H, 2]
    out_pdist_ptr,            # [B, H]
    out_rdist_ptr,            # [B, H]
    out_pgrad_ptr,            # [B, H, 3]
    out_rgrad_ptr,            # [B, H, 4]
    out_gidx_ptr,             # [B, H] int32/int64
    B,
    H,
    ROT_METHOD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    POSE_IS_SOA: tl.constexpr = False,
):
    """2D (B, cdiv(H, BLOCK_H)) L=1, G=1 tool pose cost+grad kernel with active-block early zero-skip."""
    b = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    hi = tl.arange(0, BLOCK_H)
    h = h0 + hi
    mh = h < H
    bh = b * H + h
    c = tl.arange(0, 4)
    c2 = tl.arange(0, 2)
    z_gidx = tl.zeros([BLOCK_H], dtype=tl.int32).to(out_gidx_ptr.dtype.element_ty)

    o_px = tl.load(oth_ax_ptr + 0); o_py = tl.load(oth_ax_ptr + 1); o_pz = tl.load(oth_ax_ptr + 2)
    o_rx = tl.load(oth_ax_ptr + 3); o_ry = tl.load(oth_ax_ptr + 4); o_rz = tl.load(oth_ax_ptr + 5)
    o_mag = tl.abs(o_px) + tl.abs(o_py) + tl.abs(o_pz) + tl.abs(o_rx) + tl.abs(o_ry) + tl.abs(o_rz)
    if (h0 + BLOCK_H < H) and (o_mag == 0.0):
        z1 = tl.zeros([BLOCK_H], dtype=tl.float32)
        z2 = tl.zeros([BLOCK_H, 2], dtype=tl.float32)
        z4 = tl.zeros([BLOCK_H, 4], dtype=tl.float32)
        tl.store(out_dist_ptr + bh[:, None] * 2 + c2[None, :], z2, mh[:, None])
        tl.store(out_pdist_ptr + bh, z1, mask=mh)
        tl.store(out_rdist_ptr + bh, z1, mask=mh)
        tl.store(out_gidx_ptr + bh, z_gidx, mask=mh)
        if POSE_IS_SOA:
            n_tot = B * H
            tl.store(out_pgrad_ptr + 0 * n_tot + bh, z1, mask=mh)
            tl.store(out_pgrad_ptr + 1 * n_tot + bh, z1, mask=mh)
            tl.store(out_pgrad_ptr + 2 * n_tot + bh, z1, mask=mh)
            tl.store(out_rgrad_ptr + 0 * n_tot + bh, z1, mask=mh)
            tl.store(out_rgrad_ptr + 1 * n_tot + bh, z1, mask=mh)
            tl.store(out_rgrad_ptr + 2 * n_tot + bh, z1, mask=mh)
            tl.store(out_rgrad_ptr + 3 * n_tot + bh, z1, mask=mh)
        else:
            tl.store(out_pgrad_ptr + bh[:, None] * 3 + c[None, :], z4, mh[:, None] & (c[None, :] < 3))
            tl.store(out_rgrad_ptr + bh[:, None] * 4 + c[None, :], z4, mh[:, None])
        return

    gid = tl.load(idxs_goal_ptr + b)
    gpx = tl.load(goal_p_ptr + gid * 3 + 0)
    gpy = tl.load(goal_p_ptr + gid * 3 + 1)
    gpz = tl.load(goal_p_ptr + gid * 3 + 2)
    gqw = tl.load(goal_q_ptr + gid * 4 + 0)
    gqx = tl.load(goal_q_ptr + gid * 4 + 1)
    gqy = tl.load(goal_q_ptr + gid * 4 + 2)
    gqz = tl.load(goal_q_ptr + gid * 4 + 3)

    t_px = tl.load(term_ax_ptr + 0); t_py = tl.load(term_ax_ptr + 1); t_pz = tl.load(term_ax_ptr + 2)
    t_rx = tl.load(term_ax_ptr + 3); t_ry = tl.load(term_ax_ptr + 4); t_rz = tl.load(term_ax_ptr + 5)

    t_tp = tl.load(term_tol_ptr + 0); t_tr = tl.load(term_tol_ptr + 1)
    o_tp = tl.load(oth_tol_ptr + 0); o_tr = tl.load(oth_tol_ptr + 1)
    t_tp2 = t_tp * t_tp; t_tr2 = t_tr * t_tr
    o_tp2 = o_tp * o_tp; o_tr2 = o_tr * o_tr

    w_gf = tl.where(tl.load(project_ptr) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    safe_wp = tl.where(wp > 0.0, wp, 1.0)
    w_wp = tl.where(wp > 0.0, 1.0, 0.0)
    w_wq = tl.where(wq == 0.0, 0.0, 1.0)

    iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
    k_s = 2.0 * iqw * iqw - 1.0
    kg_s = 2.0 * gqw * gqw - 1.0

    if POSE_IS_SOA:
        n_tot = B * H
        cpx = tl.load(cur_p_ptr + 0 * n_tot + bh, mask=mh, other=0.0)
        cpy = tl.load(cur_p_ptr + 1 * n_tot + bh, mask=mh, other=0.0)
        cpz = tl.load(cur_p_ptr + 2 * n_tot + bh, mask=mh, other=0.0)
        cqw = tl.load(cur_p_ptr + 3 * n_tot + bh, mask=mh, other=1.0)
        cqx = tl.load(cur_p_ptr + 4 * n_tot + bh, mask=mh, other=0.0)
        cqy = tl.load(cur_p_ptr + 5 * n_tot + bh, mask=mh, other=0.0)
        cqz = tl.load(cur_p_ptr + 6 * n_tot + bh, mask=mh, other=0.0)
    else:
        p_tile = tl.trans(tl.load(cur_p_ptr + bh[:, None] * 3 + c[None, :], mh[:, None] & (c[None, :] < 3), other=0.0))
        q_tile = tl.trans(tl.load(cur_q_ptr + bh[:, None] * 4 + c[None, :], mh[:, None], other=0.0))
        p_flat = tl.reshape(p_tile, (4 * BLOCK_H,))
        q_flat = tl.reshape(q_tile, (4 * BLOCK_H,))
        cpx = tl.gather(p_flat, 0 * BLOCK_H + hi, 0)
        cpy = tl.gather(p_flat, 1 * BLOCK_H + hi, 0)
        cpz = tl.gather(p_flat, 2 * BLOCK_H + hi, 0)
        cqw = tl.gather(q_flat, 0 * BLOCK_H + hi, 0)
        cqx = tl.gather(q_flat, 1 * BLOCK_H + hi, 0)
        cqy = tl.gather(q_flat, 2 * BLOCK_H + hi, 0)
        cqz = tl.gather(q_flat, 3 * BLOCK_H + hi, 0)

    is_term = (h == (H - 1))
    px_a = tl.where(is_term, t_px, o_px); py_a = tl.where(is_term, t_py, o_py); pz_a = tl.where(is_term, t_pz, o_pz)
    rx_a = tl.where(is_term, t_rx, o_rx); ry_a = tl.where(is_term, t_ry, o_ry); rz_a = tl.where(is_term, t_rz, o_rz)
    tol_p2 = tl.where(is_term, t_tp2, o_tp2)
    tol_r2 = tl.where(is_term, t_tr2, o_tr2)

    dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
    dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
    crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
    dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
    dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
    dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
    dx = w_gf * dx_gf + w_ngf * dx0
    dy = w_gf * dy_gf + w_ngf * dy0
    dz = w_gf * dz_gf + w_ngf * dz0

    rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
    rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
    ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
    rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

    rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
    rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
    ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
    rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

    rw = w_gf * rw_a + w_ngf * rw_b
    rvx = w_gf * rx_a1 + w_ngf * rx_b1
    rvy = w_gf * ry_a1 + w_ngf * ry_b1
    rvz = w_gf * rz_a1 + w_ngf * rz_b1

    wpx = px_a * dx; wpy = py_a * dy; wpz = pz_a * dz
    cost_p = 0.5 * wp * (wpx * wpx + wpy * wpy + wpz * wpz)
    pos_live = cost_p >= tol_p2
    cost_p = tl.where(pos_live, cost_p, 0.0)
    gpx_l = tl.where(pos_live, wp * px_a * px_a * dx, 0.0)
    gpy_l = tl.where(pos_live, wp * py_a * py_a * dy, 0.0)
    gpz_l = tl.where(pos_live, wp * pz_a * pz_a * dz, 0.0)
    dist_p = w_wp * tl.sqrt(tl.maximum(2.0 * cost_p / safe_wp, 0.0))

    if ROT_METHOD == 0:
        vx = rx_a * rvx; vy = ry_a * rvy; vz = rz_a * rvz
        nrm = tl.sqrt(vx * vx + vy * vy + vz * vz)
        angle = w_wq * (2.0 * _atan2_pos_f32(nrm, tl.abs(rw)))
        inv_n = 1.0 / tl.maximum(nrm, 1.0e-15)
        ok_n = nrm >= 1.0e-15
        ox = tl.where(ok_n, angle * vx * inv_n, 0.0)
        oy = tl.where(ok_n, angle * vy * inv_n, 0.0)
        oz = tl.where(ok_n, angle * vz * inv_n, 0.0)
        cost_q = wq * (ox * ox + oy * oy + oz * oz)
        sgn = tl.where(rw < 0.0, -2.0, 2.0) * wq
        ax_g = sgn * ox; ay_g = sgn * oy; az_g = sgn * oz
    else:
        fl = rw < 0.0
        vx = tl.where(fl, -rvx, rvx); vy = tl.where(fl, -rvy, rvy); vz = tl.where(fl, -rvz, rvz)
        nrm = tl.sqrt(vx * vx + vy * vy + vz * vz)
        abs_rw = tl.abs(rw)
        ha = w_wq * _atan2_pos_f32(nrm, abs_rw)
        ser = tl.abs(ha) < 1.0e-15
        safe_s = tl.where(ser, 1.0, tl.sin(ha))
        corr = 2.0 * (1.0 + (nrm * nrm) / (6.0 * tl.maximum(rw * rw, 1.0e-30)))
        sc = tl.where(ser, corr, ha / safe_s)
        sc = tl.where(nrm < 1.0e-10, 2.0, sc)
        tx = rx_a * vx * sc; ty = ry_a * vy * sc; tz = rz_a * vz * sc
        angle = tl.sqrt(tx * tx + ty * ty + tz * tz)
        cost_q = wq * (tx * tx + ty * ty + tz * tz)
        ax_g = 2.0 * wq * tx; ay_g = 2.0 * wq * ty; az_g = 2.0 * wq * tz

    rot_live = cost_q >= tol_r2
    cost_q = tl.where(rot_live, cost_q, 0.0)
    ax_g = tl.where(rot_live, ax_g, 0.0); ay_g = tl.where(rot_live, ay_g, 0.0); az_g = tl.where(rot_live, az_g, 0.0)

    dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
    gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
    gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
    gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
    fpx = w_gf * gpx_r + w_ngf * gpx_l
    fpy = w_gf * gpy_r + w_ngf * gpy_l
    fpz = w_gf * gpz_r + w_ngf * gpz_l

    da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
    ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
    ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
    az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
    fax = w_gf * ax_r + w_ngf * ax_g
    fay = w_gf * ay_r + w_ngf * ay_g
    faz = w_gf * az_r + w_ngf * az_g

    gqw_o = -(cqx * fax + cqy * fay + cqz * faz)
    gqx_o = cqw * fax + (cqy * faz - cqz * fay)
    gqy_o = cqw * fay + (cqz * fax - cqx * faz)
    gqz_o = cqw * faz + (cqx * fay - cqy * fax)

    dist_tile = tl.where(c2[:, None] == 0, cost_p[None, :], cost_q[None, :])
    tl.store(out_dist_ptr + bh[:, None] * 2 + c2[None, :], tl.trans(dist_tile), mh[:, None])
    tl.store(out_pdist_ptr + bh, dist_p, mask=mh)
    tl.store(out_rdist_ptr + bh, angle, mask=mh)
    tl.store(out_gidx_ptr + bh, z_gidx, mask=mh)

    if POSE_IS_SOA:
        n_tot = B * H
        tl.store(out_pgrad_ptr + 0 * n_tot + bh, fpx, mask=mh)
        tl.store(out_pgrad_ptr + 1 * n_tot + bh, fpy, mask=mh)
        tl.store(out_pgrad_ptr + 2 * n_tot + bh, fpz, mask=mh)
        tl.store(out_rgrad_ptr + 0 * n_tot + bh, gqw_o, mask=mh)
        tl.store(out_rgrad_ptr + 1 * n_tot + bh, gqx_o, mask=mh)
        tl.store(out_rgrad_ptr + 2 * n_tot + bh, gqy_o, mask=mh)
        tl.store(out_rgrad_ptr + 3 * n_tot + bh, gqz_o, mask=mh)
    else:
        pgrad_tile = tl.where(c[:, None] == 0, fpx[None, :], tl.where(c[:, None] == 1, fpy[None, :], fpz[None, :]))
        tl.store(out_pgrad_ptr + bh[:, None] * 3 + c[None, :], tl.trans(pgrad_tile), mh[:, None] & (c[None, :] < 3))

        rgrad_tile = tl.where(
            c[:, None] == 0, gqw_o[None, :],
            tl.where(c[:, None] == 1, gqx_o[None, :], tl.where(c[:, None] == 2, gqy_o[None, :], gqz_o[None, :])),
        )
        tl.store(out_rgrad_ptr + bh[:, None] * 4 + c[None, :], tl.trans(rgrad_tile), mh[:, None])


_LEGACY_TERM_ONLY_CACHE = {}


def _is_legacy_term_only(other_axes):
    key = (other_axes.data_ptr(), other_axes._version)
    val = _LEGACY_TERM_ONLY_CACHE.get(key)
    if val is not None:
        return val
    try:
        from v2_host_accel import is_in_npu_graph_capture
        if is_in_npu_graph_capture():
            return False
    except Exception:
        pass
    val = bool(float(other_axes.abs().max().item()) == 0.0)
    if len(_LEGACY_TERM_ONLY_CACHE) > 256:
        _LEGACY_TERM_ONLY_CACHE.clear()
    _LEGACY_TERM_ONLY_CACHE[key] = val
    return val


@triton.jit
def _v2_legacy_tool_pose_l1_term_kernel(
    cur_p_ptr, cur_q_ptr,     # AoS: [B, H, 3], [B, H, 4]; SoA: cur_p_ptr=[7, B*H]
    goal_p_ptr, goal_q_ptr,   # [NG, 3], [NG, 4] (L=1, G=1 contiguous)
    idxs_goal_ptr,            # [B] int32
    weights_ptr,              # [2] (wp, wq)
    term_ax_ptr, oth_ax_ptr,  # [6]
    term_tol_ptr, oth_tol_ptr,# [2]
    project_ptr,              # [1] int32
    out_dist_ptr,             # [B, H, 2]
    out_pdist_ptr,            # [B, H]
    out_rdist_ptr,            # [B, H]
    out_pgrad_ptr,            # AoS: [B, H, 3]; SoA: [3, B*H]
    out_rgrad_ptr,            # AoS: [B, H, 4]; SoA: [4, B*H]
    out_gidx_ptr,             # [B, H] int32/int64
    B,
    H: tl.constexpr,
    ROT_METHOD: tl.constexpr,
    BH: tl.constexpr,
    POSE_IS_SOA: tl.constexpr,
):
    """Wave 3A+3B ultra-lean scalar terminal-only L=1, G=1 legacy tool pose kernel (optional Direct-SoA!)."""
    b = tl.program_id(0)
    gid = tl.load(idxs_goal_ptr + b)
    gpx = tl.load(goal_p_ptr + gid * 3 + 0)
    gpy = tl.load(goal_p_ptr + gid * 3 + 1)
    gpz = tl.load(goal_p_ptr + gid * 3 + 2)
    gqw = tl.load(goal_q_ptr + gid * 4 + 0)
    gqx = tl.load(goal_q_ptr + gid * 4 + 1)
    gqy = tl.load(goal_q_ptr + gid * 4 + 2)
    gqz = tl.load(goal_q_ptr + gid * 4 + 3)

    t_px = tl.load(term_ax_ptr + 0); t_py = tl.load(term_ax_ptr + 1); t_pz = tl.load(term_ax_ptr + 2)
    t_rx = tl.load(term_ax_ptr + 3); t_ry = tl.load(term_ax_ptr + 4); t_rz = tl.load(term_ax_ptr + 5)
    t_tp = tl.load(term_tol_ptr + 0); t_tr = tl.load(term_tol_ptr + 1)
    t_tp2 = t_tp * t_tp; t_tr2 = t_tr * t_tr

    w_gf = tl.where(tl.load(project_ptr) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    safe_wp = tl.where(wp > 0.0, wp, 1.0)
    w_wp = tl.where(wp > 0.0, 1.0, 0.0)
    w_wq = tl.where(wq == 0.0, 0.0, 1.0)

    iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
    k_s = 2.0 * iqw * iqw - 1.0
    kg_s = 2.0 * gqw * gqw - 1.0

    t_h = H - 1
    bh_t = b * H + t_h
    n_tot = B * H
    if POSE_IS_SOA:
        cpx = tl.load(cur_p_ptr + 0 * n_tot + bh_t)
        cpy = tl.load(cur_p_ptr + 1 * n_tot + bh_t)
        cpz = tl.load(cur_p_ptr + 2 * n_tot + bh_t)
        cqw = tl.load(cur_p_ptr + 3 * n_tot + bh_t)
        cqx = tl.load(cur_p_ptr + 4 * n_tot + bh_t)
        cqy = tl.load(cur_p_ptr + 5 * n_tot + bh_t)
        cqz = tl.load(cur_p_ptr + 6 * n_tot + bh_t)
    else:
        cpx = tl.load(cur_p_ptr + bh_t * 3 + 0)
        cpy = tl.load(cur_p_ptr + bh_t * 3 + 1)
        cpz = tl.load(cur_p_ptr + bh_t * 3 + 2)
        cqw = tl.load(cur_q_ptr + bh_t * 4 + 0)
        cqx = tl.load(cur_q_ptr + bh_t * 4 + 1)
        cqy = tl.load(cur_q_ptr + bh_t * 4 + 2)
        cqz = tl.load(cur_q_ptr + bh_t * 4 + 3)

    dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
    dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
    crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
    dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
    dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
    dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
    dx = w_gf * dx_gf + w_ngf * dx0
    dy = w_gf * dy_gf + w_ngf * dy0
    dz = w_gf * dz_gf + w_ngf * dz0

    rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
    rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
    ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
    rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

    rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
    rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
    ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
    rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

    rw = w_gf * rw_a + w_ngf * rw_b
    rvx = w_gf * rx_a1 + w_ngf * rx_b1
    rvy = w_gf * ry_a1 + w_ngf * ry_b1
    rvz = w_gf * rz_a1 + w_ngf * rz_b1

    wpx = t_px * dx; wpy = t_py * dy; wpz = t_pz * dz
    cost_p = 0.5 * wp * (wpx * wpx + wpy * wpy + wpz * wpz)
    pos_live = cost_p >= t_tp2
    cost_p = tl.where(pos_live, cost_p, 0.0)
    gpx_l = tl.where(pos_live, wp * t_px * t_px * dx, 0.0)
    gpy_l = tl.where(pos_live, wp * t_py * t_py * dy, 0.0)
    gpz_l = tl.where(pos_live, wp * t_pz * t_pz * dz, 0.0)
    dist_p = w_wp * tl.sqrt(tl.maximum(2.0 * cost_p / safe_wp, 0.0))

    if ROT_METHOD == 0:
        vx = t_rx * rvx; vy = t_ry * rvy; vz = t_rz * rvz
        nrm = tl.sqrt(vx * vx + vy * vy + vz * vz)
        angle = w_wq * (2.0 * _atan2_pos_f32(nrm, tl.abs(rw)))
        inv_n = 1.0 / tl.maximum(nrm, 1.0e-15)
        ok_n = nrm >= 1.0e-15
        ox = tl.where(ok_n, angle * vx * inv_n, 0.0)
        oy = tl.where(ok_n, angle * vy * inv_n, 0.0)
        oz = tl.where(ok_n, angle * vz * inv_n, 0.0)
        cost_q = wq * (ox * ox + oy * oy + oz * oz)
        sgn = tl.where(rw < 0.0, -2.0, 2.0) * wq
        ax_g = sgn * ox; ay_g = sgn * oy; az_g = sgn * oz
    else:
        fl = rw < 0.0
        vx = tl.where(fl, -rvx, rvx); vy = tl.where(fl, -rvy, rvy); vz = tl.where(fl, -rvz, rvz)
        nrm = tl.sqrt(vx * vx + vy * vy + vz * vz)
        abs_rw = tl.abs(rw)
        ha = w_wq * _atan2_pos_f32(nrm, abs_rw)
        ser = tl.abs(ha) < 1.0e-15
        safe_s = tl.where(ser, 1.0, tl.sin(ha))
        corr = 2.0 * (1.0 + (nrm * nrm) / (6.0 * tl.maximum(rw * rw, 1.0e-30)))
        sc = tl.where(ser, corr, ha / safe_s)
        sc = tl.where(nrm < 1.0e-10, 2.0, sc)
        tx = t_rx * vx * sc; ty = t_ry * vy * sc; tz = t_rz * vz * sc
        angle = tl.sqrt(tx * tx + ty * ty + tz * tz)
        cost_q = wq * (tx * tx + ty * ty + tz * tz)
        ax_g = 2.0 * wq * tx; ay_g = 2.0 * wq * ty; az_g = 2.0 * wq * tz

    rot_live = cost_q >= t_tr2
    cost_q = tl.where(rot_live, cost_q, 0.0)
    ax_g = tl.where(rot_live, ax_g, 0.0); ay_g = tl.where(rot_live, ay_g, 0.0); az_g = tl.where(rot_live, az_g, 0.0)

    dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
    gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
    gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
    gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
    fpx = w_gf * gpx_r + w_ngf * gpx_l
    fpy = w_gf * gpy_r + w_ngf * gpy_l
    fpz = w_gf * gpz_r + w_ngf * gpz_l

    da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
    ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
    ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
    az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
    fax = w_gf * ax_r + w_ngf * ax_g
    fay = w_gf * ay_r + w_ngf * ay_g
    faz = w_gf * az_r + w_ngf * az_g

    gqw_o = -(cqx * fax + cqy * fay + cqz * faz)
    gqx_o = cqw * fax + (cqy * faz - cqz * fay)
    gqy_o = cqw * fay + (cqz * fax - cqx * faz)
    gqz_o = cqw * faz + (cqx * fay - cqy * fax)

    hi = tl.arange(0, BH)
    mh = hi < H
    i2 = tl.arange(0, 2 * BH)

    is_th = hi == t_h
    base_bh = b * H + hi
    tl.store(out_pdist_ptr + base_bh, tl.where(is_th, dist_p, 0.0), mask=mh)
    tl.store(out_rdist_ptr + base_bh, tl.where(is_th, angle, 0.0), mask=mh)
    tl.store(out_gidx_ptr + base_bh, tl.zeros([BH], dtype=tl.int32).to(out_gidx_ptr.dtype.element_ty), mask=mh)
    t2 = t_h * 2
    tl.store(
        out_dist_ptr + b * (2 * H) + i2,
        tl.where(i2 == t2, cost_p, tl.where(i2 == t2 + 1, cost_q, 0.0)),
        mask=i2 < (2 * H),
    )
    if POSE_IS_SOA:
        tl.store(out_pgrad_ptr + 0 * n_tot + base_bh, tl.where(is_th, fpx, 0.0), mask=mh)
        tl.store(out_pgrad_ptr + 1 * n_tot + base_bh, tl.where(is_th, fpy, 0.0), mask=mh)
        tl.store(out_pgrad_ptr + 2 * n_tot + base_bh, tl.where(is_th, fpz, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 0 * n_tot + base_bh, tl.where(is_th, gqw_o, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 1 * n_tot + base_bh, tl.where(is_th, gqx_o, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 2 * n_tot + base_bh, tl.where(is_th, gqy_o, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 3 * n_tot + base_bh, tl.where(is_th, gqz_o, 0.0), mask=mh)
    else:
        i4 = tl.arange(0, 4 * BH)
        t3 = t_h * 3
        tl.store(
            out_pgrad_ptr + b * (3 * H) + i4,
            tl.where(i4 == t3, fpx, tl.where(i4 == t3 + 1, fpy, tl.where(i4 == t3 + 2, fpz, 0.0))),
            mask=i4 < (3 * H),
        )
        t4 = t_h * 4
        tl.store(
            out_rgrad_ptr + b * (4 * H) + i4,
            tl.where(
                i4 == t4, gqw_o,
                tl.where(i4 == t4 + 1, gqx_o, tl.where(i4 == t4 + 2, gqy_o, tl.where(i4 == t4 + 3, gqz_o, 0.0))),
            ),
            mask=i4 < (4 * H),
        )


def triton_legacy_tool_pose(
    current_position, current_quat, goal_position, goal_quat, idxs_goal,
    weights, terminal_axes, other_axes, terminal_tolerance, other_tolerance,
    project, out_distance, out_position_distance, out_rotation_distance,
    out_position_gradient, out_rotation_gradient, out_goalset_idx, rotation_method,
    _fallback=None,
):
    from triton_v2_kinematics import _SOA_POSE_BY_PTR, materialize_aos_pose

    if (
        current_position.device.type != "npu"
        or current_position.dtype != torch.float32
        or current_position.shape[2] != 1
        or goal_position.shape[-2] != 1
        or rotation_method not in (0, 1, 2)
    ):
        materialize_aos_pose(current_position, current_quat)
        return _fallback(
            current_position, current_quat, goal_position, goal_quat, idxs_goal,
            weights, terminal_axes, other_axes, terminal_tolerance, other_tolerance,
            project, out_distance, out_position_distance, out_rotation_distance,
            out_position_gradient, out_rotation_gradient, out_goalset_idx, rotation_method,
        )
    b, h, _, _ = current_position.shape
    pgb = getattr(current_position, "_soa_pose", None)
    if pgb is None:
        pgb = _SOA_POSE_BY_PTR.get((current_position.data_ptr(), current_quat.data_ptr()))
    use_soa = bool(
        pgb is not None
        and pgb.get("aos_skipped", False)
        and pgb["n_tools"] == 1
        and pgb["n"] == b * h
        and (not _POSE_USE_GRAD_INPUT)
    )
    if not use_soa:
        materialize_aos_pose(current_position, current_quat)
    if h <= 128 and _is_legacy_term_only(other_axes):
        bh = triton.next_power_of_2(max(h, 16))
        _v2_legacy_tool_pose_l1_term_kernel[(b,)](
            pgb["pose_soa"].view(-1) if use_soa else current_position.contiguous().view(-1),
            pgb["pose_soa"].view(-1) if use_soa else current_quat.contiguous().view(-1),
            goal_position.contiguous().view(-1),
            goal_quat.contiguous().view(-1),
            idxs_goal.reshape(-1).to(torch.int32).contiguous(),
            weights.reshape(-1).contiguous(),
            terminal_axes.contiguous().view(-1),
            other_axes.contiguous().view(-1),
            terminal_tolerance.contiguous().view(-1),
            other_tolerance.contiguous().view(-1),
            project.reshape(-1).to(torch.int32).contiguous(),
            out_distance.view(-1),
            out_position_distance.view(-1),
            out_rotation_distance.view(-1),
            out_position_gradient.view(-1),
            out_rotation_gradient.view(-1),
            out_goalset_idx.view(-1),
            b,
            H=h,
            ROT_METHOD=int(rotation_method),
            BH=bh,
            POSE_IS_SOA=use_soa,
            enable_fp_fusion=True,
        )
        if use_soa:
            pgb["ptrs"] = (out_position_gradient.data_ptr(), out_rotation_gradient.data_ptr())
        return
    block_h = 16 if h <= 64 else 32
    _v2_legacy_tool_pose_l1_kernel[(b, triton.cdiv(h, block_h))](
        pgb["pose_soa"].view(-1) if use_soa else current_position.contiguous().view(-1),
        pgb["pose_soa"].view(-1) if use_soa else current_quat.contiguous().view(-1),
        goal_position.contiguous().view(-1),
        goal_quat.contiguous().view(-1),
        idxs_goal.reshape(-1).to(torch.int32).contiguous(),
        weights.reshape(-1).contiguous(),
        terminal_axes.contiguous().view(-1),
        other_axes.contiguous().view(-1),
        terminal_tolerance.contiguous().view(-1),
        other_tolerance.contiguous().view(-1),
        project.reshape(-1).to(torch.int32).contiguous(),
        out_distance.view(-1),
        out_position_distance.view(-1),
        out_rotation_distance.view(-1),
        out_position_gradient.view(-1),
        out_rotation_gradient.view(-1),
        out_goalset_idx.view(-1),
        b,
        h,
        ROT_METHOD=int(rotation_method),
        BLOCK_H=block_h,
        POSE_IS_SOA=use_soa,
        enable_fp_fusion=True,
    )
    if use_soa:
        pgb["ptrs"] = (out_position_gradient.data_ptr(), out_rotation_gradient.data_ptr())


@contextmanager
def install_s3_costs():
    from curobo._src.cost import (
        torch_cspace_position,
        torch_cspace_state,
        torch_tool_pose,
        wp_cspace_position,
        wp_cspace_state,
        wp_tool_pose,
    )
    import triton_v2_kinematics as tkin
    import triton_v2_rnea as trnea
    try:
        import triton_v2_bspline as tbspline
    except Exception:
        tbspline = None

    orig_state_cost = torch_cspace_state.state_cost
    orig_pos_cost = torch_cspace_position.position_cost
    orig_legacy_pose = torch_tool_pose.legacy_tool_pose
    orig_state_fwd = wp_cspace_state.StateCSpaceFunction.forward
    orig_pose_fwd = wp_tool_pose.ToolPoseDistance.forward
    st_ugi_idx = _find_param_idx(orig_state_fwd, "use_grad_input")
    tp_ugi_idx = _find_param_idx(orig_pose_fwd, "use_grad_input")

    def wrapped_state_fwd(*args, **kwargs):
        global _STATE_USE_GRAD_INPUT
        prev = _STATE_USE_GRAD_INPUT
        if "use_grad_input" in kwargs:
            _STATE_USE_GRAD_INPUT = bool(kwargs["use_grad_input"])
        elif st_ugi_idx >= 0 and len(args) > st_ugi_idx:
            _STATE_USE_GRAD_INPUT = bool(args[st_ugi_idx])
        else:
            _STATE_USE_GRAD_INPUT = True
        try:
            return orig_state_fwd(*args, **kwargs)
        finally:
            _STATE_USE_GRAD_INPUT = prev

    def wrapped_pose_fwd(*args, **kwargs):
        global _POSE_USE_GRAD_INPUT
        prev = _POSE_USE_GRAD_INPUT
        if "use_grad_input" in kwargs:
            _POSE_USE_GRAD_INPUT = bool(kwargs["use_grad_input"])
        elif tp_ugi_idx >= 0 and len(args) > tp_ugi_idx:
            _POSE_USE_GRAD_INPUT = bool(args[tp_ugi_idx])
        else:
            _POSE_USE_GRAD_INPUT = True
        try:
            return orig_pose_fwd(*args, **kwargs)
        finally:
            _POSE_USE_GRAD_INPUT = prev

    def wrapped_state(*args, **kwargs):
        return triton_state_cost(*args, _fallback=orig_state_cost, **kwargs)

    def wrapped_pos(*args, **kwargs):
        return triton_position_cost(*args, _fallback=orig_pos_cost, **kwargs)

    def wrapped_pose(*args, **kwargs):
        return triton_legacy_tool_pose(*args, _fallback=orig_legacy_pose, **kwargs)

    orig_skip_pose = tkin.SKIP_AOS_POSE_ON_GRAD
    orig_skip_tau = trnea.SKIP_AOS_TAU_ON_GRAD
    orig_skip_bsp = getattr(tbspline, "SKIP_AOS_BSPLINE_ON_GRAD", False) if tbspline is not None else False

    with ExitStack() as stack:
        tkin.SKIP_AOS_POSE_ON_GRAD = True
        trnea.SKIP_AOS_TAU_ON_GRAD = True
        if tbspline is not None:
            tbspline.SKIP_AOS_BSPLINE_ON_GRAD = True
        stack.enter_context(patch.object(wp_cspace_state.StateCSpaceFunction, "forward", staticmethod(wrapped_state_fwd)))
        stack.enter_context(patch.object(wp_tool_pose.ToolPoseDistance, "forward", staticmethod(wrapped_pose_fwd)))
        stack.enter_context(patch.object(torch_cspace_state, "state_cost", wrapped_state))
        stack.enter_context(patch.object(wp_cspace_state, "state_cost", wrapped_state))
        stack.enter_context(patch.object(torch_cspace_position, "position_cost", wrapped_pos))
        stack.enter_context(patch.object(wp_cspace_position, "position_cost", wrapped_pos))
        stack.enter_context(patch.object(torch_tool_pose, "legacy_tool_pose", wrapped_pose))
        stack.enter_context(patch.object(wp_tool_pose, "legacy_tool_pose", wrapped_pose))
        try:
            yield
        finally:
            tkin.SKIP_AOS_POSE_ON_GRAD = orig_skip_pose
            trnea.SKIP_AOS_TAU_ON_GRAD = orig_skip_tau
            if tbspline is not None:
                tbspline.SKIP_AOS_BSPLINE_ON_GRAD = orig_skip_bsp
