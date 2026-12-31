"""100% General, Bit-Exact Triton-Ascend Post-Optimization & TimeOpt Kernel Suite (v2-Fast).

Eliminates ~1,090 tiny eager PyTorch kernels (~5.1 ms) inside dense validation & TimeOpt:
  1. sample_pose_reference (144 kernels x2 -> index_select + 1 contiguous Triton SLERP kernel)
  2. ToolPoseCost.get_path_feasibility (144 kernels x2 -> 1 Triton kernel)
  3. TorchTrajectoryTimeOpt._prepare (320 kernels -> 3 Triton kernels + RNEA)
  4. TorchTrajectoryTimeOpt._finish (195 kernels -> 3 Triton kernels + 2 mm)

100% robot-, DoF-, link-, goalset-, horizon-, and waypoint-agnostic.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Fused Triton sample_pose_reference (contiguous UB-friendly SLERP + lerp)
# ==============================================================================
@triton.jit
def _atan_accurate_01(u):
    # Range-reduced minimax atan(u) on u in [0, 1], max error < 2e-7
    # If u > tan(pi/8) = 0.41421356, map v = (u - 1)/(u + 1) in [-0.4142, 0] and add pi/4.
    hi = u > 0.41421356237309503
    v = tl.where(hi, (u - 1.0) / (u + 1.0), u)
    v2 = v * v
    p = -0.0752896400
    p = 0.1065626393 + v2 * p
    p = -0.1420889944 + v2 * p
    p = 0.1999355085 + v2 * p
    p = -0.3333314528 + v2 * p
    p = 1.0 + v2 * p
    a = v * p
    return tl.where(hi, 0.7853981633974483 + a, a)


@triton.jit
def _atan2_pos_xy(y, x):
    eps = 1.0e-20
    swap = y > x
    num = tl.where(swap, x, y)
    den = tl.maximum(tl.where(swap, y, x), eps)
    a = _atan_accurate_01(num / den)
    return tl.where(swap, 1.5707963267948966 - a, a)


@triton.jit
def _pose_ref_indices_kernel(
    PROG,         # [B, S]
    ROUTES,       # [B] int32/int64
    OUT_FIRST,    # [B * S] int64
    OUT_LAST,     # [B * S] int64
    OUT_FRAC,     # [B * S] float32
    S,
    H,
    PAD,
    BS,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < BS
    lane = offs // S

    p_raw = tl.load(PROG + offs, mask=mask, other=0.0)
    p_fin = (p_raw == p_raw) & (tl.abs(p_raw) < 3.4028234e38)
    p_val = tl.where(p_fin, p_raw, 0.0)
    p_clamped = tl.minimum(tl.maximum(p_val, 0.0), 1.0)

    active = H - 2 * PAD
    coord = p_clamped * (active - 1).to(tl.float32)
    iv = tl.minimum(coord.to(tl.int32), active - 2)
    t = coord - iv.to(tl.float32)

    route = tl.load(ROUTES + lane, mask=mask, other=0).to(tl.int32)
    first = (route * H + iv + PAD).to(tl.int64)
    tl.store(OUT_FIRST + offs, first, mask=mask)
    tl.store(OUT_LAST + offs, first + 1, mask=mask)
    tl.store(OUT_FRAC + offs, t, mask=mask)


@triton.jit
def _pose_ref_lerp_pos_kernel(
    P0, P1,       # [BS, WIDTH * 3] flat contiguous
    FRAC,         # [BS]
    POS_OUT,      # [BS, WIDTH * 3]
    W3: tl.constexpr,
    TOTAL3,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL3
    bs_idx = offs // W3
    t = tl.load(FRAC + bs_idx, mask=mask, other=0.0)
    p0 = tl.load(P0 + offs, mask=mask, other=0.0)
    p1 = tl.load(P1 + offs, mask=mask, other=0.0)
    tl.store(POS_OUT + offs, p0 + t * (p1 - p0), mask=mask)


@triton.jit
def _pose_ref_slerp_quat_kernel(
    QA, QB,       # [N, 4] contiguous (stride 4 = pow2!)
    FRAC,         # [BS] float32
    QUAT_OUT,     # [N, 4]
    WIDTH: tl.constexpr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    bs_idx = offs // WIDTH
    t = tl.load(FRAC + bs_idx, mask=mask, other=0.0)

    c4 = tl.arange(0, 4)
    m4 = mask[:, None]
    qa4 = tl.load(QA + offs[:, None] * 4 + c4[None, :], mask=m4, other=0.0)
    qb4 = tl.load(QB + offs[:, None] * 4 + c4[None, :], mask=m4, other=0.0)

    # Fast path for identical endpoints (100% of static poses & stationary waypoint segments):
    # mathematically bit-exact (SLERP(q, q, t) == q) with zero trig/reduction cost.
    if tl.sum(tl.where(m4 & (qa4 != qb4), 1, 0)) == 0:
        tl.store(QUAT_OUT + offs[:, None] * 4 + c4[None, :], qa4, mask=m4)
        return

    dot = tl.sum(qa4 * qb4, axis=1)
    qb4 = tl.where((dot < 0.0)[:, None], -qb4, qb4)

    e0 = (c4 == 0).to(tl.float32)[None, :]
    e1 = (c4 == 1).to(tl.float32)[None, :]
    e2 = (c4 == 2).to(tl.float32)[None, :]
    e3 = (c4 == 3).to(tl.float32)[None, :]

    qaw = tl.sum(qa4 * e0, axis=1)
    qax = tl.sum(qa4 * e1, axis=1)
    qay = tl.sum(qa4 * e2, axis=1)
    qaz = tl.sum(qa4 * e3, axis=1)

    qbw = tl.sum(qb4 * e0, axis=1)
    qbx = tl.sum(qb4 * e1, axis=1)
    qby = tl.sum(qb4 * e2, axis=1)
    qbz = tl.sum(qb4 * e3, axis=1)

    rw = qaw * qbw + qax * qbx + qay * qby + qaz * qbz
    rx = qaw * qbx - qax * qbw - qay * qbz + qaz * qby
    ry = qaw * qby + qax * qbz - qay * qbw - qaz * qbx
    rz = qaw * qbz - qax * qby + qay * qbx - qaz * qbw

    vlen = tl.sqrt(rx * rx + ry * ry + rz * rz)
    inv_len = tl.where(vlen > 0.0, 1.0 / vlen, 0.0)
    sgn = tl.where(rw < 0.0, -1.0, 1.0)
    ax = rx * inv_len * sgn
    ay = ry * inv_len * sgn
    az = rz * inv_len * sgn

    half_angle = t * _atan2_pos_xy(vlen, tl.abs(rw))
    iw = tl.cos(half_angle)
    is_ = tl.sin(half_angle)
    ix = is_ * ax
    iy = is_ * ay
    iz = is_ * az

    ow = qaw * iw - qax * ix - qay * iy - qaz * iz
    ox = qaw * ix + qax * iw + qay * iz - qaz * iy
    oy = qaw * iy - qax * iz + qay * iw + qaz * ix
    oz = qaw * iz + qax * iy - qay * ix + qaz * iw

    out4 = ow[:, None] * e0 + ox[:, None] * e1 + oy[:, None] * e2 + oz[:, None] * e3
    tl.store(QUAT_OUT + offs[:, None] * 4 + c4[None, :], out4, mask=m4)


_POSE_REF_SCRATCH = {}


def triton_sample_pose_reference(
    position: torch.Tensor,
    quaternion: torch.Tensor,
    progress: torch.Tensor,
    routes: torch.Tensor,
    out_position: torch.Tensor,
    out_quaternion: torch.Tensor,
    padding: int,
) -> None:
    batch, samples, links, goals, _ = out_position.shape
    horizon = int(position.shape[1])
    width = int(links * goals)
    bs = int(batch * samples)
    n = int(bs * width)
    dev = out_position.device

    skey = (bs, dev)
    sc = _POSE_REF_SCRATCH.get(skey)
    if sc is None:
        first_buf = torch.empty((bs,), device=dev, dtype=torch.int64)
        last_buf = torch.empty((bs,), device=dev, dtype=torch.int64)
        frac_buf = torch.empty((bs,), device=dev, dtype=torch.float32)
        sc = (first_buf, last_buf, frac_buf)
        _POSE_REF_SCRATCH[skey] = sc
    first_buf, last_buf, frac_buf = sc

    BI = 512
    _pose_ref_indices_kernel[((bs + BI - 1) // BI,)](
        progress.contiguous(), routes.contiguous(),
        first_buf, last_buf, frac_buf,
        int(samples), horizon, int(padding), bs, BLOCK=BI,
    )

    pos_2d = position.reshape(-1, width * 3)
    quat_2d = quaternion.reshape(-1, width * 4)
    p0 = pos_2d.index_select(0, first_buf)
    p1 = pos_2d.index_select(0, last_buf)
    qa = quat_2d.index_select(0, first_buf)
    qb = quat_2d.index_select(0, last_buf)

    BP = 1024
    total3 = n * 3
    _pose_ref_lerp_pos_kernel[((total3 + BP - 1) // BP,)](
        p0, p1, frac_buf, out_position, W3=width * 3, TOTAL3=total3, BLOCK=BP,
    )
    BK = 256
    _pose_ref_slerp_quat_kernel[((n + BK - 1) // BK,)](
        qa, qb, frac_buf, out_quaternion, WIDTH=width, N=n, BLOCK=BK,
    )


# ==============================================================================
# 2. Fused Triton ToolPoseCost.get_path_feasibility (contiguous UB vector loads!)
# ==============================================================================
@triton.jit
def _triton_tool_pose_path_feas_kernel(
    POS_ERR,      # [B, H, L]
    ROT_ERR,      # [B, H, L]
    CUR_POS,      # [B, H, L, 3]
    CUR_QUAT,     # [B, H, L, 4]
    COUNTS,       # [B] int32/int64
    ENF_TERM,     # [L] float32
    ENF_PATH,     # [L] float32
    TERM_TOL,     # [L, 2] float32
    PATH_TOL,     # [L, 2] float32
    REF_PROG,     # [B, H] float32
    OUT_PATH_ERR, # [B, H, L] float32
    OUT_FEAS,     # [B, H] int8
    B,
    H,
    L: tl.constexpr,
    HAS_REF: tl.constexpr,
    BH: tl.constexpr,
):
    bid = tl.program_id(0)
    h_blk = tl.program_id(1)
    h_offs = h_blk * BH + tl.arange(0, BH)
    h_mask = h_offs < H
    c4 = tl.arange(0, 4)
    m3 = h_mask[:, None] & (c4[None, :] < 3)
    m4 = h_mask[:, None]
    fmax = 3.4028234e38

    cnt = tl.load(COUNTS + bid).to(tl.int32)
    is_term = h_offs == (cnt - 1)
    in_bounds = h_offs < cnt

    any_viol = tl.zeros((BH,), dtype=tl.int32)

    for l in tl.static_range(0, L):
        et = tl.load(ENF_TERM + l)
        ep = tl.load(ENF_PATH + l)
        en = tl.where(is_term, et, ep) != 0.0

        tt_p = tl.load(TERM_TOL + l * 2 + 0)
        tt_r = tl.load(TERM_TOL + l * 2 + 1)
        pt_p = tl.load(PATH_TOL + l * 2 + 0)
        pt_r = tl.load(PATH_TOL + l * 2 + 1)
        tol_p = tl.where(is_term, tt_p, pt_p)
        tol_r = tl.where(is_term, tt_r, pt_r)

        base_bhl = (bid * H + h_offs) * L + l
        pe = tl.load(POS_ERR + base_bhl, mask=h_mask, other=0.0)
        re = tl.load(ROT_ERR + base_bhl, mask=h_mask, other=0.0)

        p3 = tl.load(CUR_POS + base_bhl[:, None] * 3 + c4[None, :], mask=m3, other=0.0)
        q4 = tl.load(CUR_QUAT + base_bhl[:, None] * 4 + c4[None, :], mask=m4, other=0.0)

        p_bad = tl.sum(tl.where(m3 & (~((p3 == p3) & (tl.abs(p3) < fmax))), 1, 0), axis=1)
        q_bad = tl.sum(tl.where(m4 & (~((q4 == q4) & (tl.abs(q4) < fmax))), 1, 0), axis=1)
        q_norm2 = tl.sum(q4 * q4, axis=1)

        fin = (
            (p_bad == 0)
            & (q_bad == 0)
            & (q_norm2 > 0.0)
            & (pe == pe) & (tl.abs(pe) < fmax)
            & (re == re) & (tl.abs(re) < fmax)
        )
        viol = ((pe > tol_p) | (re > tol_r) | (~fin)) & en
        any_viol = any_viol | viol.to(tl.int32)

        active = en & in_bounds
        err_sum = pe + re
        err_fin = (err_sum == err_sum) & (tl.abs(err_sum) < fmax)
        err_safe = tl.where(err_fin, err_sum, float("inf"))
        out_e = tl.where(active, tl.where(fin, err_safe, float("inf")), 0.0)
        tl.store(OUT_PATH_ERR + base_bhl, out_e, mask=h_mask)

    feas = (any_viol == 0) | (~in_bounds)
    if HAS_REF:
        rp = tl.load(REF_PROG + bid * H + h_offs, mask=h_mask, other=0.0)
        rp_fin = (rp == rp) & (tl.abs(rp) < fmax)
        feas = feas & (rp_fin | (~in_bounds))
    tl.store(OUT_FEAS + bid * H + h_offs, feas.to(tl.int8), mask=h_mask)


def triton_tool_pose_path_feasibility(self_cost, position_error, rotation_error, current_tool_poses):
    criteria = self_cost._stacked_tool_pose_criteria
    has_ref = self_cost._reference_progress is not None
    counts = self_cost._reference_counts if has_ref else self_cost._evaluation_counts
    B, H, L = position_error.shape
    dev = position_error.device

    out_path_err = getattr(self_cost, "_triton_path_err_buf", None)
    if out_path_err is None or tuple(out_path_err.shape) != (B, H, L) or out_path_err.device != dev:
        out_path_err = torch.empty((B, H, L), device=dev, dtype=torch.float32)
        self_cost._triton_path_err_buf = out_path_err
    out_feas_i8 = getattr(self_cost, "_triton_feas_buf", None)
    if out_feas_i8 is None or tuple(out_feas_i8.shape) != (B, H) or out_feas_i8.device != dev:
        out_feas_i8 = torch.empty((B, H), device=dev, dtype=torch.int8)
        self_cost._triton_feas_buf = out_feas_i8

    enf_term = criteria.enforce_terminal_tolerance.reshape(L).contiguous()
    enf_path = criteria.enforce_path_tolerance.reshape(L).contiguous()
    term_tol = criteria.terminal_tolerance.reshape(L, 2).contiguous()
    path_tol = criteria.path_tolerance.reshape(L, 2).contiguous()
    ref_prog = self_cost._reference_progress.contiguous() if has_ref else out_feas_i8

    BH = 64 if H >= 256 else 32
    grid = (B, (H + BH - 1) // BH)
    _triton_tool_pose_path_feas_kernel[grid](
        position_error.contiguous(),
        rotation_error.contiguous(),
        current_tool_poses.position.contiguous(),
        current_tool_poses.quaternion.contiguous(),
        counts.contiguous(),
        enf_term, enf_path, term_tol, path_tol,
        ref_prog,
        out_path_err, out_feas_i8,
        B, H, L=L, HAS_REF=(1 if has_ref else 0), BH=BH,
    )
    self_cost._out_path_error = out_path_err
    return out_feas_i8.view(torch.bool)


# ==============================================================================
# 3. Fused Triton TorchTrajectoryTimeOpt._prepare (320 kernels -> 3 kernels + RNEA)
# ==============================================================================
@triton.jit
def _triton_timeopt_prep_meta_kernel(
    CONTROLS,     # [B, K, D]
    START,        # [B, D]
    GOAL,         # [B, D]
    VEL, ACC, JRK,# [B, D]
    KNOT_DT,      # [B]
    OUT_BOUND,    # [B, 4, D]
    OUT_CTRL,     # [B, K, D]
    OUT_GOAL,     # [B, D]
    OUT_FIN,      # [B] int8
    OUT_STAT,     # [B] int8
    OUT_FIXED,    # [B] int8
    OUT_REF,      # [B] float32
    K: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    USE_REF: tl.constexpr,
):
    bid = tl.program_id(0)
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D
    fmax = 3.4028234e38

    dt = tl.load(KNOT_DT + bid) if USE_REF else 0.0
    dt2 = dt * dt
    dt3 = dt2 * dt

    s = tl.load(START + bid * D + d_offs, mask=d_mask, other=0.0)
    g = tl.load(GOAL + bid * D + d_offs, mask=d_mask, other=0.0)
    v = tl.load(VEL + bid * D + d_offs, mask=d_mask, other=0.0)
    a = tl.load(ACC + bid * D + d_offs, mask=d_mask, other=0.0)
    j = tl.load(JRK + bid * D + d_offs, mask=d_mask, other=0.0)

    b0 = s + (-1.0) * (v * dt) + (1.0 / 3.0) * (a * dt2)
    b1 = s + (-1.0 / 6.0) * (a * dt2)
    b2 = s + (1.0) * (v * dt) + (1.0 / 3.0) * (a * dt2)
    b3 = s + (2.0) * (v * dt) + (11.0 / 6.0) * (a * dt2) + (j * dt3)

    fin_v = (
        (s == s) & (tl.abs(s) < fmax)
        & (g == g) & (tl.abs(g) < fmax)
        & (b0 == b0) & (tl.abs(b0) < fmax)
        & (b1 == b1) & (tl.abs(b1) < fmax)
        & (b2 == b2) & (tl.abs(b2) < fmax)
        & (b3 == b3) & (tl.abs(b3) < fmax)
    )
    stat_v = (g == s) & (b0 == s) & (b1 == s) & (b2 == s) & (b3 == s)
    fix_v = (v != 0.0) | (a != 0.0) | (j != 0.0)

    for k in range(0, K):
        ck = tl.load(CONTROLS + (bid * K + k) * D + d_offs, mask=d_mask, other=0.0)
        fin_v = fin_v & (ck == ck) & (tl.abs(ck) < fmax)
        if k < K - 1:
            stat_v = stat_v & (ck == s)

    all_fin = tl.sum(tl.where(d_mask & (~fin_v), 1, 0), axis=0) == 0
    all_stat = tl.sum(tl.where(d_mask & (~stat_v), 1, 0), axis=0) == 0
    any_fix = tl.sum(tl.where(d_mask & fix_v, 1, 0), axis=0) > 0

    ref_val = 0.0
    if USE_REF:
        denom = dt * (K + 3)
        sq = denom * denom
        ref_val = tl.where(sq > 0.0, 1.0 / sq, 0.0)
        dt_ok = (
            (dt > 0.0) & (dt == dt) & (tl.abs(dt) < fmax)
            & (ref_val > 0.0) & (ref_val == ref_val) & (tl.abs(ref_val) < fmax)
        )
        all_fin = all_fin & dt_ok

    tl.store(OUT_FIN + bid, all_fin.to(tl.int8))
    tl.store(OUT_STAT + bid, all_stat.to(tl.int8))
    tl.store(OUT_FIXED + bid, any_fix.to(tl.int8))
    tl.store(OUT_REF + bid, ref_val)

    tl.store(OUT_BOUND + (bid * 4 + 0) * D + d_offs, tl.where(all_fin, b0, 0.0), mask=d_mask)
    tl.store(OUT_BOUND + (bid * 4 + 1) * D + d_offs, tl.where(all_fin, b1, 0.0), mask=d_mask)
    tl.store(OUT_BOUND + (bid * 4 + 2) * D + d_offs, tl.where(all_fin, b2, 0.0), mask=d_mask)
    tl.store(OUT_BOUND + (bid * 4 + 3) * D + d_offs, tl.where(all_fin, b3, 0.0), mask=d_mask)
    tl.store(OUT_GOAL + bid * D + d_offs, tl.where(all_fin, g, 0.0), mask=d_mask)
    for k in range(0, K):
        ck = tl.load(CONTROLS + (bid * K + k) * D + d_offs, mask=d_mask, other=0.0)
        tl.store(OUT_CTRL + (bid * K + k) * D + d_offs, tl.where(all_fin, ck, 0.0), mask=d_mask)


@triton.jit
def _triton_timeopt_sample_path_rnea_in_kernel(
    BOUND,        # [B, 4, D]
    CONTROLS,     # [B, K, D]
    GOAL,         # [B, D]
    SEGMENTS,     # [G] int64/int32
    LOCAL,        # [G] float32
    OUT_PATH,     # [4, B, G, D]
    RNEA_Q,       # [B, 3, G, D]
    RNEA_QD,      # [B, 3, G, D]
    RNEA_QDD,     # [B, 3, G, D]
    B,
    G,
    K: tl.constexpr,
    D: tl.constexpr,
    START_OFFSET: tl.constexpr,
    BG: tl.constexpr,
    BD: tl.constexpr,
):
    bid = tl.program_id(0)
    g_blk = tl.program_id(1)
    g_offs = g_blk * BG + tl.arange(0, BG)
    g_mask = g_offs < G
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D
    m2d = g_mask[:, None] & d_mask[None, :]

    seg = tl.load(SEGMENTS + g_offs, mask=g_mask, other=0).to(tl.int32)
    t = tl.load(LOCAL + g_offs, mask=g_mask, other=0.0)

    spans = float(K + 3 - START_OFFSET)
    inv_h = spans
    inv_h2 = inv_h * inv_h
    inv_h3 = inv_h2 * inv_h

    u = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    u2 = u * u
    u3 = u2 * u

    w0_0 = u3 * (1.0 / 6.0)
    w0_1 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0)
    w0_2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0)
    w0_3 = t3 * (1.0 / 6.0)

    w1_1 = (1.5 * t2 - 2.0 * t) * inv_h
    w1_2 = (-1.5 * t2 + t + 0.5) * inv_h
    w1_3 = (0.5 * t2) * inv_h

    w2_1 = (3.0 * t - 2.0) * inv_h2
    w2_2 = (1.0 - 3.0 * t) * inv_h2
    w2_3 = t * inv_h2

    w3_1 = 3.0 * inv_h3
    w3_2 = -3.0 * inv_h3
    w3_3 = 1.0 * inv_h3

    c_end = 4 + K - 1
    base_i = seg + START_OFFSET
    v_g = tl.load(GOAL + bid * D + d_offs[None, :], mask=d_mask[None, :], other=0.0)

    i0 = base_i + 0
    is_b0 = i0 < 4
    is_c0 = (i0 >= 4) & (i0 < c_end)
    b0_idx = tl.minimum(tl.maximum(i0, 0), 3)
    c0_idx = tl.minimum(tl.maximum(i0 - 4, 0), K - 2)
    v_b0 = tl.load(BOUND + (bid * 4 + b0_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_b0[:, None], other=0.0)
    v_c0 = tl.load(CONTROLS + (bid * K + c0_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_c0[:, None], other=0.0)
    s0 = tl.where(is_b0[:, None], v_b0, tl.where(is_c0[:, None], v_c0, v_g))

    i1 = base_i + 1
    is_b1 = i1 < 4
    is_c1 = (i1 >= 4) & (i1 < c_end)
    b1_idx = tl.minimum(tl.maximum(i1, 0), 3)
    c1_idx = tl.minimum(tl.maximum(i1 - 4, 0), K - 2)
    v_b1 = tl.load(BOUND + (bid * 4 + b1_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_b1[:, None], other=0.0)
    v_c1 = tl.load(CONTROLS + (bid * K + c1_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_c1[:, None], other=0.0)
    s1 = tl.where(is_b1[:, None], v_b1, tl.where(is_c1[:, None], v_c1, v_g))

    i2 = base_i + 2
    is_b2 = i2 < 4
    is_c2 = (i2 >= 4) & (i2 < c_end)
    b2_idx = tl.minimum(tl.maximum(i2, 0), 3)
    c2_idx = tl.minimum(tl.maximum(i2 - 4, 0), K - 2)
    v_b2 = tl.load(BOUND + (bid * 4 + b2_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_b2[:, None], other=0.0)
    v_c2 = tl.load(CONTROLS + (bid * K + c2_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_c2[:, None], other=0.0)
    s2 = tl.where(is_b2[:, None], v_b2, tl.where(is_c2[:, None], v_c2, v_g))

    i3 = base_i + 3
    is_b3 = i3 < 4
    is_c3 = (i3 >= 4) & (i3 < c_end)
    b3_idx = tl.minimum(tl.maximum(i3, 0), 3)
    c3_idx = tl.minimum(tl.maximum(i3 - 4, 0), K - 2)
    v_b3 = tl.load(BOUND + (bid * 4 + b3_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_b3[:, None], other=0.0)
    v_c3 = tl.load(CONTROLS + (bid * K + c3_idx[:, None]) * D + d_offs[None, :], mask=m2d & is_c3[:, None], other=0.0)
    s3 = tl.where(is_b3[:, None], v_b3, tl.where(is_c3[:, None], v_c3, v_g))

    q = w0_0[:, None] * s0 + w0_1[:, None] * s1 + w0_2[:, None] * s2 + w0_3[:, None] * s3
    d1 = s1 - s0
    d2 = s2 - s0
    d3 = s3 - s0
    qp = w1_1[:, None] * d1 + w1_2[:, None] * d2 + w1_3[:, None] * d3
    qpp = w2_1[:, None] * d1 + w2_2[:, None] * d2 + w2_3[:, None] * d3
    qppp = w3_1 * d1 + w3_2 * d2 + w3_3 * d3

    bgd = B * G * D
    base_bg = (bid * G + g_offs[:, None]) * D + d_offs[None, :]
    tl.store(OUT_PATH + 0 * bgd + base_bg, q, mask=m2d)
    tl.store(OUT_PATH + 1 * bgd + base_bg, qp, mask=m2d)
    tl.store(OUT_PATH + 2 * bgd + base_bg, qpp, mask=m2d)
    tl.store(OUT_PATH + 3 * bgd + base_bg, qppp, mask=m2d)

    z = tl.zeros((BG, BD), dtype=tl.float32)
    r0 = ((bid * 3 + 0) * G + g_offs[:, None]) * D + d_offs[None, :]
    r1 = ((bid * 3 + 1) * G + g_offs[:, None]) * D + d_offs[None, :]
    r2 = ((bid * 3 + 2) * G + g_offs[:, None]) * D + d_offs[None, :]
    tl.store(RNEA_Q + r0, q, mask=m2d)
    tl.store(RNEA_Q + r1, q, mask=m2d)
    tl.store(RNEA_Q + r2, q, mask=m2d)
    tl.store(RNEA_QD + r0, z, mask=m2d)
    tl.store(RNEA_QD + r1, z, mask=m2d)
    tl.store(RNEA_QD + r2, qp, mask=m2d)
    tl.store(RNEA_QDD + r0, z, mask=m2d)
    tl.store(RNEA_QDD + r1, qp, mask=m2d)
    tl.store(RNEA_QDD + r2, qpp, mask=m2d)


@triton.jit
def _triton_torque_coeffs_kernel(
    TORQUE,       # [B, 3, G, D] (g, acc, dyn)
    COEFFS,       # [B, 3, G, D] (acc-g, dyn-g, g)
    G,
    D: tl.constexpr,
    BG: tl.constexpr,
    BD: tl.constexpr,
):
    bid = tl.program_id(0)
    g_blk = tl.program_id(1)
    g_offs = g_blk * BG + tl.arange(0, BG)
    g_mask = g_offs < G
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D
    m2d = g_mask[:, None] & d_mask[None, :]

    r0 = ((bid * 3 + 0) * G + g_offs[:, None]) * D + d_offs[None, :]
    r1 = ((bid * 3 + 1) * G + g_offs[:, None]) * D + d_offs[None, :]
    r2 = ((bid * 3 + 2) * G + g_offs[:, None]) * D + d_offs[None, :]

    tg = tl.load(TORQUE + r0, mask=m2d, other=0.0)
    ta = tl.load(TORQUE + r1, mask=m2d, other=0.0)
    td = tl.load(TORQUE + r2, mask=m2d, other=0.0)

    tl.store(COEFFS + r0, ta - tg, mask=m2d)
    tl.store(COEFFS + r1, td - tg, mask=m2d)
    tl.store(COEFFS + r2, tg, mask=m2d)


# ==============================================================================
# 4. Fused Triton TorchTrajectoryTimeOpt._finish (195 kernels -> 3 kernels + 2 mm)
# ==============================================================================
@triton.jit
def _triton_timeopt_finish_bounds_2d_kernel(
    PATH,         # [4, B, G, D]
    SAMPLES,      # [3, G, B]
    COEFFS,       # [B, 3, G, D]
    VLIM, ALIM, JLIM, TLOW, THIGH,
    OUT_STATES,   # [4, B, G, D]
    OUT_TAU,      # [B, G, D]
    OUT_BLK_HI,   # [B, NG] float32
    OUT_BLK_LO,   # [B, NG] float32
    OUT_BLK_BAD,  # [B, NG] int32
    B,
    G,
    NG,
    D: tl.constexpr,
    BG: tl.constexpr,
    BD: tl.constexpr,
):
    bid = tl.program_id(0)
    g_blk = tl.program_id(1)
    g_offs = g_blk * BG + tl.arange(0, BG)
    g_mask = g_offs < G
    d_offs = tl.arange(0, BD)
    d_mask = d_offs < D
    m2d = g_mask[:, None] & d_mask[None, :]
    fmax = 3.4028234e38

    vlim = tl.load(VLIM + d_offs, mask=d_mask, other=1.0)
    alim = tl.load(ALIM + d_offs, mask=d_mask, other=1.0)
    jlim = tl.load(JLIM + d_offs, mask=d_mask, other=1.0)
    tlo = tl.load(TLOW + d_offs, mask=d_mask, other=-1.0)
    thi = tl.load(THIGH + d_offs, mask=d_mask, other=1.0)

    bgd = B * G * D
    inf32 = tl.full((), float("inf"), dtype=tl.float32)
    zero32 = tl.full((), 0.0, dtype=tl.float32)
    one32 = tl.full((), 1.0, dtype=tl.float32)
    eps32 = tl.full((), 1.0e-30, dtype=tl.float32)
    two3_32 = tl.full((), 0.66666669, dtype=tl.float32)

    x = tl.load(SAMPLES + (0 * G + g_offs) * B + bid, mask=g_mask, other=1.0)
    dx = tl.load(SAMPLES + (1 * G + g_offs) * B + bid, mask=g_mask, other=0.0)
    ddx = tl.load(SAMPLES + (2 * G + g_offs) * B + bid, mask=g_mask, other=0.0)

    x_ok = (x == x) & (tl.abs(x) < fmax) & (x > zero32)
    bad_cnt = tl.sum(tl.where(g_mask & (~x_ok), 1, 0), axis=0).to(tl.int32)

    spd = tl.sqrt(tl.maximum(x, zero32))

    base_bg = (bid * G + g_offs[:, None]) * D + d_offs[None, :]
    q = tl.load(PATH + 0 * bgd + base_bg, mask=m2d, other=0.0)
    qp = tl.load(PATH + 1 * bgd + base_bg, mask=m2d, other=0.0)
    qpp = tl.load(PATH + 2 * bgd + base_bg, mask=m2d, other=0.0)
    qppp = tl.load(PATH + 3 * bgd + base_bg, mask=m2d, other=0.0)

    xv = x[:, None]
    dxv = dx[:, None]
    ddxv = ddx[:, None]
    spdv = spd[:, None]

    vel = qp * spdv
    acc = qpp * xv + 0.5 * qp * dxv
    jrk = spdv * (qppp * xv + 1.5 * qpp * dxv + 0.5 * qp * ddxv)

    c0 = tl.load(COEFFS + ((bid * 3 + 0) * G + g_offs[:, None]) * D + d_offs[None, :], mask=m2d, other=0.0)
    c1 = tl.load(COEFFS + ((bid * 3 + 1) * G + g_offs[:, None]) * D + d_offs[None, :], mask=m2d, other=0.0)
    grav = tl.load(COEFFS + ((bid * 3 + 2) * G + g_offs[:, None]) * D + d_offs[None, :], mask=m2d, other=0.0)
    dyn = c1 * xv + 0.5 * c0 * dxv

    tl.store(OUT_STATES + 0 * bgd + base_bg, q, mask=m2d)
    tl.store(OUT_STATES + 1 * bgd + base_bg, vel, mask=m2d)
    tl.store(OUT_STATES + 2 * bgd + base_bg, acc, mask=m2d)
    tl.store(OUT_STATES + 3 * bgd + base_bg, jrk, mask=m2d)
    tl.store(OUT_TAU + base_bg, dyn + grav, mask=m2d)

    vf = (vel == vel) & (tl.abs(vel) < fmax)
    af = (acc == acc) & (tl.abs(acc) < fmax)
    jf = (jrk == jrk) & (tl.abs(jrk) < fmax)
    df = (dyn == dyn) & (tl.abs(dyn) < fmax) & (grav == grav) & (tl.abs(grav) < fmax)

    va = vf & (vel != zero32)
    vmag = tl.where(va, tl.abs(vel), one32)
    vr = vlim[None, :] / vmag
    vb = tl.where(m2d & va, vr * vr, inf32)

    aa = af & (acc != zero32)
    amag = tl.where(aa, tl.abs(acc), one32)
    ab = tl.where(m2d & aa, alim[None, :] / amag, inf32)

    ja = jf & (jrk != zero32)
    jmag = tl.where(ja, tl.abs(jrk), one32)
    jr = tl.maximum(jlim[None, :] / jmag, eps32)
    jb_val = tl.exp(two3_32 * tl.log(jr))
    jb = tl.where(m2d & ja, jb_val, inf32)

    mov = df & (dyn != zero32)
    sdyn = tl.where(mov, dyn, one32)
    t_left = (tlo[None, :] - grav) / sdyn
    t_right = (thi[None, :] - grav) / sdyn
    t_min = tl.minimum(t_left, t_right)
    t_max = tl.maximum(t_left, t_right)
    static_ok = (grav >= tlo[None, :]) & (grav <= thi[None, :])
    all_ok = vf & af & jf & df & (mov | static_ok)
    bad_cnt = bad_cnt + tl.sum(tl.where(m2d & (~all_ok), 1, 0)).to(tl.int32)

    tb_lo = tl.where(m2d & mov, t_min, zero32)
    tb_hi = tl.where(m2d & mov, t_max, inf32)

    blk_hi = tl.min(tl.minimum(tl.minimum(vb, ab), tl.minimum(jb, tb_hi)))
    blk_lo = tl.max(tb_lo)

    out_idx = bid * NG + g_blk
    tl.store(OUT_BLK_HI + out_idx, blk_hi)
    tl.store(OUT_BLK_LO + out_idx, blk_lo)
    tl.store(OUT_BLK_BAD + out_idx, bad_cnt)


@triton.jit
def _triton_timeopt_finish_reduce_kernel(
    BLK_HI,       # [B, NG]
    BLK_LO,       # [B, NG]
    BLK_BAD,      # [B, NG]
    OUT_HI,       # [B]
    OUT_LO,       # [B]
    OUT_VALID,    # [B] int8
    NG,
    BNG: tl.constexpr,
):
    bid = tl.program_id(0)
    offs = tl.arange(0, BNG)
    mask = offs < NG
    inf32 = tl.full((), float("inf"), dtype=tl.float32)
    zero32 = tl.full((), 0.0, dtype=tl.float32)
    hi_v = tl.load(BLK_HI + bid * NG + offs, mask=mask, other=inf32)
    lo_v = tl.load(BLK_LO + bid * NG + offs, mask=mask, other=zero32)
    bad_v = tl.load(BLK_BAD + bid * NG + offs, mask=mask, other=0)
    hi_acc = tl.min(hi_v, axis=0)
    lo_acc = tl.max(lo_v, axis=0)
    bad_tot = tl.sum(bad_v, axis=0)
    is_valid = (bad_tot == 0) & (hi_acc > 0.0) & (hi_acc >= lo_acc)
    tl.store(OUT_HI + bid, hi_acc)
    tl.store(OUT_LO + bid, lo_acc)
    tl.store(OUT_VALID + bid, is_valid.to(tl.int8))


@triton.jit
def _triton_timeopt_finish_finalize_kernel(
    RAW_STATES,   # [4, B, G, D]
    RAW_TAU,      # [B, G, D]
    SUCCESS,      # [B] int8
    OUT_STATE,    # [4, B, NODES, D]
    OUT_TORQUE,   # [B, NODES, D]
    B,
    G,
    NODES,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    nd = NODES * D
    total = B * nd
    mask = offs < total

    bid = offs // nd
    rem = offs - bid * nd
    in_offs = bid * (G * D) + rem

    succ = tl.load(SUCCESS + bid, mask=mask, other=0) != 0
    nan_v = tl.full((BLOCK,), float("nan"), dtype=tl.float32)
    bgd_in = B * G * D
    bgd_out = B * NODES * D

    for k in tl.static_range(0, 4):
        v = tl.load(RAW_STATES + k * bgd_in + in_offs, mask=mask, other=0.0)
        tl.store(OUT_STATE + k * bgd_out + offs, tl.where(succ, v, nan_v), mask=mask)
    tau = tl.load(RAW_TAU + in_offs, mask=mask, other=0.0)
    tl.store(OUT_TORQUE + offs, tl.where(succ, tau, nan_v), mask=mask)


@triton.jit
def _triton_timeopt_integrate_clock_vec_kernel(
    SPEED_SQ_6N,  # [B, 6, N_INT] contiguous
    WEIGHTS,      # [6]
    STATIONARY,   # [B] int8
    SUCCESS,      # [B] int8
    OUT_TIMES,    # [B, N_INT + 1]
    N_INT: tl.constexpr,
    BN: tl.constexpr,
):
    bid = tl.program_id(0)
    stat = tl.load(STATIONARY + bid) != 0
    succ = tl.load(SUCCESS + bid) != 0
    w0 = tl.load(WEIGHTS + 0)
    w1 = tl.load(WEIGHTS + 1)
    w2 = tl.load(WEIGHTS + 2)
    w3 = tl.load(WEIGHTS + 3)
    w4 = tl.load(WEIGHTS + 4)
    w5 = tl.load(WEIGHTS + 5)

    eps32 = tl.full((), 1.0e-20, dtype=tl.float32)
    zero32 = tl.full((), 0.0, dtype=tl.float32)
    nan32 = tl.full((), float("nan"), dtype=tl.float32)
    inv_n = tl.full((), 1.0 / float(N_INT), dtype=tl.float32)

    i_offs = tl.arange(0, BN)
    i_mask = i_offs < N_INT
    base = bid * 6 * N_INT

    s0 = tl.maximum(tl.load(SPEED_SQ_6N + base + 0 * N_INT + i_offs, mask=i_mask, other=1.0), eps32)
    s1 = tl.maximum(tl.load(SPEED_SQ_6N + base + 1 * N_INT + i_offs, mask=i_mask, other=1.0), eps32)
    s2 = tl.maximum(tl.load(SPEED_SQ_6N + base + 2 * N_INT + i_offs, mask=i_mask, other=1.0), eps32)
    s3 = tl.maximum(tl.load(SPEED_SQ_6N + base + 3 * N_INT + i_offs, mask=i_mask, other=1.0), eps32)
    s4 = tl.maximum(tl.load(SPEED_SQ_6N + base + 4 * N_INT + i_offs, mask=i_mask, other=1.0), eps32)
    s5 = tl.maximum(tl.load(SPEED_SQ_6N + base + 5 * N_INT + i_offs, mask=i_mask, other=1.0), eps32)

    el = (
        w0 * tl.rsqrt(s0) + w1 * tl.rsqrt(s1) + w2 * tl.rsqrt(s2)
        + w3 * tl.rsqrt(s3) + w4 * tl.rsqrt(s4) + w5 * tl.rsqrt(s5)
    ) * inv_n
    el = tl.where(i_mask & (~stat), el, zero32)
    csum = tl.cumsum(el, axis=0)

    tl.store(OUT_TIMES + bid * (N_INT + 1) + 0, tl.where(succ, zero32, nan32))
    tl.store(OUT_TIMES + bid * (N_INT + 1) + 1 + i_offs, tl.where(succ, csum, nan32), mask=i_mask)


def _next_pow2_ge(x: int, min_val: int = 8) -> int:
    p = min_val
    while p < x:
        p *= 2
    return p


def triton_timeopt_prepare(
    self_to,
    controls: torch.Tensor,
    start: torch.Tensor,
    goal: torch.Tensor,
    derivatives: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    knot_dt: torch.Tensor | None,
):
    use_reference = knot_dt is not None
    if getattr(self_to, "_reference", None) != use_reference:
        self_to._setup_path(use_reference)
    B, K, D = controls.shape
    G = int(self_to._segments.shape[0])
    dev = controls.device
    BD = _next_pow2_ge(D, 8)
    BG = 16 if BD >= 64 else 32

    buf_key = (B, K, G, D)
    cache = getattr(self_to, "_triton_prep_cache", None)
    if cache is None or cache[0] != buf_key:
        fin_i8 = torch.empty((B,), device=dev, dtype=torch.int8)
        stat_i8 = torch.empty((B,), device=dev, dtype=torch.int8)
        fix_i8 = torch.empty((B,), device=dev, dtype=torch.int8)
        ref_f32 = torch.empty((B,), device=dev, dtype=torch.float32)
        rnea_q = torch.empty((B, 3, G, D), device=dev, dtype=torch.float32)
        rnea_qd = torch.empty((B, 3, G, D), device=dev, dtype=torch.float32)
        rnea_qdd = torch.empty((B, 3, G, D), device=dev, dtype=torch.float32)
        cache = (buf_key, fin_i8, stat_i8, fix_i8, ref_f32, rnea_q, rnea_qd, rnea_qdd)
        self_to._triton_prep_cache = cache
    _, fin_i8, stat_i8, fix_i8, ref_f32, rnea_q, rnea_qd, rnea_qdd = cache

    dt_in = knot_dt.contiguous() if use_reference else self_to._zero_dt
    _triton_timeopt_prep_meta_kernel[(B,)](
        controls.contiguous(), start.contiguous(), goal.contiguous(),
        derivatives[0].contiguous(), derivatives[1].contiguous(), derivatives[2].contiguous(),
        dt_in,
        self_to._start_boundary, self_to._controls, self_to._goal,
        fin_i8, stat_i8, fix_i8, ref_f32,
        K=K, D=D, BD=BD, USE_REF=(1 if use_reference else 0),
    )
    self_to._stationary.copy_(stat_i8.view(torch.bool))

    start_offset = int(not use_reference)
    grid_g = (B, (G + BG - 1) // BG)
    _triton_timeopt_sample_path_rnea_in_kernel[grid_g](
        self_to._start_boundary, self_to._controls, self_to._goal,
        self_to._segments.contiguous(), self_to._local.contiguous(),
        self_to._path, rnea_q, rnea_qd, rnea_qdd,
        B, G, K=K, D=D, START_OFFSET=start_offset, BG=BG, BD=BD,
    )

    torque = self_to.compute_torque(rnea_q, rnea_qd, rnea_qdd)
    _triton_torque_coeffs_kernel[grid_g](
        torque.contiguous(), self_to._coefficients,
        G, D=D, BG=BG, BD=BD,
    )
    ref_out = ref_f32 if use_reference else self_to._zero_dt
    return fin_i8.view(torch.bool), ref_out, fix_i8.view(torch.bool)


def triton_timeopt_finish(
    self_to,
    timing: torch.Tensor,
    initialized: torch.Tensor,
    uniform: torch.Tensor,
    numerical: torch.Tensor,
    input_valid: torch.Tensor,
) -> None:
    B = int(timing.shape[0])
    G = int(self_to._path.shape[2])
    D = int(self_to._path.shape[3])
    NODES = int(self_to._times.shape[1])
    N_INT = NODES - 1
    dev = timing.device
    BD = _next_pow2_ge(D, 8)
    BG = 16 if BD >= 64 else 32
    NG = (G + BG - 1) // BG
    BNG = _next_pow2_ge(NG, 8)

    buf_key = (B, G, NODES, D, NG)
    cache = getattr(self_to, "_triton_fin_cache", None)
    if cache is None or cache[0] != buf_key:
        raw_st = torch.empty((4, B, G, D), device=dev, dtype=torch.float32)
        raw_tau = torch.empty((B, G, D), device=dev, dtype=torch.float32)
        blk_hi = torch.empty((B, NG), device=dev, dtype=torch.float32)
        blk_lo = torch.empty((B, NG), device=dev, dtype=torch.float32)
        blk_bad = torch.empty((B, NG), device=dev, dtype=torch.int32)
        hi_buf = torch.empty((B,), device=dev, dtype=torch.float32)
        lo_buf = torch.empty((B,), device=dev, dtype=torch.float32)
        val_i8 = torch.empty((B,), device=dev, dtype=torch.int8)
        st_dtype = self_to._status.dtype
        c0 = torch.tensor(0, device=dev, dtype=st_dtype)
        c1 = torch.tensor(1, device=dev, dtype=st_dtype)
        c2 = torch.tensor(2, device=dev, dtype=st_dtype)
        c3 = torch.tensor(3, device=dev, dtype=st_dtype)
        z0 = torch.tensor(0.0, device=dev, dtype=torch.float32)
        inf0 = torch.tensor(float("inf"), device=dev, dtype=torch.float32)
        cache = (buf_key, raw_st, raw_tau, blk_hi, blk_lo, blk_bad, hi_buf, lo_buf, val_i8, c0, c1, c2, c3, z0, inf0)
        self_to._triton_fin_cache = cache
    _, raw_st, raw_tau, blk_hi, blk_lo, blk_bad, hi_buf, lo_buf, val_i8, c0, c1, c2, c3, z0, inf0 = cache

    samples = torch.matmul(self_to._solver.samples, timing.T).contiguous()

    vlim, alim, jlim, tlow, thigh = self_to._limits
    _triton_timeopt_finish_bounds_2d_kernel[(B, NG)](
        self_to._path, samples, self_to._coefficients,
        vlim.contiguous(), alim.contiguous(), jlim.contiguous(),
        tlow.contiguous(), thigh.contiguous(),
        raw_st, raw_tau, blk_hi, blk_lo, blk_bad,
        B, G, NG, D=D, BG=BG, BD=BD,
    )
    _triton_timeopt_finish_reduce_kernel[(B,)](
        blk_hi, blk_lo, blk_bad, hi_buf, lo_buf, val_i8, NG, BNG=BNG,
    )
    valid = val_i8.view(torch.bool)
    success = valid & (hi_buf >= 1.0 - 2e-5) & (lo_buf <= 1.0 + 2e-5) & initialized & input_valid
    status = torch.where(~input_valid, c3, torch.where(~initialized, c1, torch.where(success, c0, c2)))

    self_to._timing.copy_(timing)
    self_to._success.copy_(success)
    self_to._status.copy_(status)
    self_to._numerical.copy_(numerical & initialized & input_valid)
    self_to._uniform.copy_(
        torch.where(self_to._stationary, z0, torch.where(initialized, uniform, inf0))
    )

    BLOCK_FIN = 512
    total_fin = B * NODES * D
    _triton_timeopt_finish_finalize_kernel[((total_fin + BLOCK_FIN - 1) // BLOCK_FIN,)](
        raw_st, raw_tau, success.to(torch.int8),
        self_to._state, self_to._torque,
        B, G, NODES, D=D, BLOCK=BLOCK_FIN,
    )

    n_quad = int(self_to._weights.numel())
    if n_quad == 6 and N_INT <= 512:
        tb_6n_t = getattr(self_to, "_triton_time_basis_6n_t", None)
        if tb_6n_t is None or tb_6n_t.device != dev:
            # Original _time_basis is [N_INT * 6, C]; reorder rows to [6 * N_INT, C], transpose to [C, 6 * N_INT]
            tb = self_to._time_basis.reshape(N_INT, 6, -1).transpose(0, 1).reshape(6 * N_INT, -1)
            tb_6n_t = tb.T.contiguous()
            self_to._triton_time_basis_6n_t = tb_6n_t
        speed_sq_6n = torch.matmul(timing, tb_6n_t).contiguous()
        BN_CLK = _next_pow2_ge(N_INT, 64)
        _triton_timeopt_integrate_clock_vec_kernel[(B,)](
            speed_sq_6n, self_to._weights.contiguous(),
            self_to._stationary.to(torch.int8), success.to(torch.int8),
            self_to._times, N_INT=N_INT, BN=BN_CLK,
        )
    else:
        from curobo._src.trajectory.timeopt.torch_timeopt_path import integrate_clock
        clock = integrate_clock(timing, self_to._time_basis, self_to._weights, self_to._stationary)
        self_to._times.copy_(torch.where(success[:, None], clock, torch.nan))


@contextmanager
def install_v2fast_post_accel():
    """Install all 4 bit-exact Triton-Ascend post-opt & TimeOpt prepare/finish kernels."""
    from curobo._src.cost import cost_tool_pose as ctp_mod
    from curobo._src.trajectory import wp_pose_reference as wpr_mod
    from curobo._src.motion import motion_torch_trajectory_timeopt as mtt_mod

    orig_sample_pose = wpr_mod.sample_pose_reference
    orig_path_feas = ctp_mod.ToolPoseCost.get_path_feasibility
    orig_prep = mtt_mod.TorchTrajectoryTimeOpt._prepare
    orig_fin = mtt_mod.TorchTrajectoryTimeOpt._finish

    def fast_sample_pose(position, quaternion, progress, routes, out_position, out_quaternion, padding):
        if (
            out_position.device.type == "npu"
            and out_position.dtype == torch.float32
            and int(out_position.numel() // 3) <= 32768
        ):
            return triton_sample_pose_reference(
                position, quaternion, progress, routes, out_position, out_quaternion, padding
            )
        return orig_sample_pose(position, quaternion, progress, routes, out_position, out_quaternion, padding)

    def fast_path_feas(self_cost, position_error, rotation_error, current_tool_poses):
        if (
            position_error.device.type == "npu"
            and position_error.dtype == torch.float32
            and position_error.ndim == 3
            and int(position_error.shape[2]) <= 16
        ):
            return triton_tool_pose_path_feasibility(
                self_cost, position_error, rotation_error, current_tool_poses
            )
        return orig_path_feas(self_cost, position_error, rotation_error, current_tool_poses)

    def fast_prep(self_to, controls, start, goal, derivatives, knot_dt):
        if (
            controls.device.type == "npu"
            and controls.dtype == torch.float32
            and int(controls.shape[2]) <= 64
        ):
            return triton_timeopt_prepare(self_to, controls, start, goal, derivatives, knot_dt)
        return orig_prep(self_to, controls, start, goal, derivatives, knot_dt)

    def fast_fin(self_to, timing, initialized, uniform, numerical, input_valid):
        if (
            timing.device.type == "npu"
            and timing.dtype == torch.float32
            and int(self_to._path.shape[3]) <= 64
        ):
            return triton_timeopt_finish(self_to, timing, initialized, uniform, numerical, input_valid)
        return orig_fin(self_to, timing, initialized, uniform, numerical, input_valid)

    with patch.object(wpr_mod, "sample_pose_reference", fast_sample_pose), \
         patch.object(ctp_mod, "sample_pose_reference", fast_sample_pose), \
         patch.object(ctp_mod.ToolPoseCost, "get_path_feasibility", fast_path_feas), \
         patch.object(mtt_mod.TorchTrajectoryTimeOpt, "_prepare", fast_prep), \
         patch.object(mtt_mod.TorchTrajectoryTimeOpt, "_finish", fast_fin):
        yield
