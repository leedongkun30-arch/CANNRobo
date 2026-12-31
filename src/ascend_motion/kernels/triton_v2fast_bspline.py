"""S2a (v2-Fast v0.9.0): Ascend Cube-Core 2D-GEMM Uniform-Knot B-Spline (relative_boundary=True).

Exact match to cuRobo v0.9.0 BSplineIdxKernel (relative_boundary=True, degree 3/4/5):
- Precomputes dense basis matrices B_fwd [4*H, M_ctrl] and B_bwd [K + SUP, 4*H] (31 KB, L2/L0 resident).
- Forward: 1 pack kernel -> 1 Ascend Cube-Core torch.mm -> 1 unpack kernel (~0.035 ms).
- Backward: 1 pack kernel -> 1 Ascend Cube-Core torch.mm -> 1 unpack kernel (~0.035 ms).
ZERO indirect gathers, ZERO while loops, 100% NPUGraph-capturable.
"""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

_BOUNDARY_CPU = {
    3: (
        (-1.0, 0.0, 1.0, 2.0),
        (1.0 / 3.0, -1.0 / 6.0, 1.0 / 3.0, 11.0 / 6.0),
        (0.0, 0.0, 0.0, 1.0),  # relative_boundary=True for degree 3!
    ),
    4: (
        (-1.5, -0.5, 0.5, 1.5, 2.5),
        (11.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, 11.0 / 12.0, 35.0 / 12.0),
        (-3.0 / 12.0, 1.0 / 12.0, -1.0 / 12.0, 3.0 / 12.0, 25.0 / 12.0),
    ),
    5: (
        (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0),
        (1.75, 0.25, -0.25, 0.25, 1.75, 4.25),
        (-0.833333, 0.083333, 0.0, -0.083333, 0.833333, 3.75),
    ),
}

_BASIS_CACHE = {}
_SCRATCH_CACHE = {}

# Enabled automatically by install_s3_costs_v090() when SoA CSpaceCost consumes _soa_bspline directly!
SKIP_AOS_BSPLINE_ON_GRAD = False


def _precompute_static_basis(device, horizon: int, n_knots: int, degree: int):
    key = (device, horizon, n_knots, degree)
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached

    support = degree + 1
    segments = n_knots + support
    end = horizon - 1
    intervals = max(1, end // segments)

    time = torch.arange(horizon, dtype=torch.long)
    span = torch.div(time, intervals, rounding_mode="floor")
    fraction = ((time - span * intervals).to(torch.float32)) / float(intervals)
    fraction = torch.where(span >= segments, torch.ones_like(fraction), fraction)
    span = span.clamp_max(segments - 1)

    t = fraction.unsqueeze(-1)
    deg_idx = torch.arange(support, dtype=torch.float32)
    levels = [torch.ones_like(t)]
    for order in range(1, degree + 1):
        idx = deg_idx[: order + 1]
        z = torch.zeros_like(levels[-1][..., :1])
        left = torch.cat((z, levels[-1]), dim=-1)
        right = torch.cat((levels[-1], z), dim=-1)
        levels.append(((order - idx + t) * left + (idx + 1.0 - t) * right) / float(order))

    raw_w = []
    for deriv in range(4):
        val = levels[degree - deriv]
        for _ in range(deriv):
            z = torch.zeros_like(val[..., :1])
            val = torch.cat((z, val), dim=-1) - torch.cat((val, z), dim=-1)
        raw_w.append(val.to(torch.float32))

    W_all = torch.stack(raw_w, dim=0).contiguous()

    support_idx = torch.arange(support, dtype=torch.long)
    local_idx = span.unsqueeze(-1) - support + support_idx
    owners = local_idx.clamp(0, n_knots - 1).to(torch.int32)
    start_mask = (local_idx < 0).to(torch.int32)
    goal_cond = ((span.unsqueeze(-1) >= support) & (local_idx >= n_knots - 1)).to(torch.int32)
    start_slot = (local_idx + support).clamp(0, support - 1).to(torch.int32)
    goal_slot = (local_idx - n_knots + 1).clamp(0, support - 1).to(torch.int32)

    m_ctrl = 2 * support + n_knots
    B_mat = torch.zeros((4, horizon, m_ctrl), dtype=torch.float32)
    for h in range(horizon):
        for s in range(support):
            if int(start_mask[h, s]) != 0:
                col = int(start_slot[h, s])
            elif int(goal_cond[h, s]) != 0:
                col = support + n_knots + int(goal_slot[h, s])
            else:
                col = support + int(owners[h, s])
            for d_ord in range(4):
                B_mat[d_ord, h, col] += W_all[d_ord, h, s]

    B_fwd = B_mat.reshape(4 * horizon, m_ctrl).contiguous().to(device)
    B_bwd = B_fwd[:, support:].t().contiguous()
    bcoeff = torch.tensor(_BOUNDARY_CPU[degree], dtype=torch.float32).to(device).contiguous()

    cached = {
        "intervals": intervals,
        "support": support,
        "m_ctrl": m_ctrl,
        "B_fwd": B_fwd,
        "B_bwd": B_bwd,
        "bcoeff": bcoeff,
    }
    _BASIS_CACHE[key] = cached
    return cached


def _get_scratch(device, b, h, k, d, sup):
    key = (device, b, h, k, d, sup)
    entry = _SCRATCH_CACHE.get(key)
    if entry is None:
        m = 2 * sup + k
        c_mat = torch.empty((m, b * d), device=device, dtype=torch.float32)
        y_mat = torch.empty((4 * h, b * d), device=device, dtype=torch.float32)
        g_mat = torch.empty((4 * h, b * d), device=device, dtype=torch.float32)
        g_ctrl = torch.empty((k + sup, b * d), device=device, dtype=torch.float32)
        inv_kdt = torch.empty((b,), device=device, dtype=torch.float32)
        imp_f32 = torch.empty((b,), device=device, dtype=torch.float32)
        n = b * h
        p_soa = torch.empty((d, n), device=device, dtype=torch.float32)
        v_soa = torch.empty((d, n), device=device, dtype=torch.float32)
        a_soa = torch.empty((d, n), device=device, dtype=torch.float32)
        j_soa = torch.empty((d, n), device=device, dtype=torch.float32)
        entry = (c_mat, y_mat, g_mat, g_ctrl, inv_kdt, imp_f32, p_soa, v_soa, a_soa, j_soa)
        _SCRATCH_CACHE[key] = entry
    return entry


@triton.jit
def _bspline_pack_ctrl_kernel(
    u_ptr,
    s_pos_ptr, s_vel_ptr, s_acc_ptr, s_jrk_ptr,
    g_pos_ptr, g_vel_ptr, g_acc_ptr, g_jrk_ptr,
    start_idx_ptr,
    goal_idx_ptr,
    traj_dt_ptr,
    implicit_ptr,
    bcoeff_ptr,
    c_mat_ptr,
    out_dt_ptr,
    inv_kdt_ptr,
    imp_f32_ptr,
    B,
    K: tl.constexpr,
    D: tl.constexpr,
    SUP: tl.constexpr,
    INTERVALS: tl.constexpr,
    TILE_D: tl.constexpr,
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

    for s in range(0, SUP):
        c1 = tl.load(bcoeff_ptr + 0 * SUP + s)
        c2 = tl.load(bcoeff_ptr + 1 * SUP + s)
        c3 = tl.load(bcoeff_ptr + 2 * SUP + s)
        s_val = sp + sv * c1 + sa * c2 + sj * c3
        g_val = gp + gv * c1 + ga * c2 + gj * c3
        tl.store(c_mat_ptr + s * bd_stride + col_off, s_val, mask=md)
        tl.store(c_mat_ptr + (SUP + K + s) * bd_stride + col_off, w_imp * g_val + w_nimp * u_last, mask=md)

    for k in range(0, K):
        uk = tl.load(u_ptr + (b * K + k) * D + d, mask=md, other=0.0)
        tl.store(c_mat_ptr + (SUP + k) * bd_stride + col_off, uk, mask=md)


@triton.jit
def _bspline_unpack_out_kernel(
    y_mat_ptr,
    inv_kdt_ptr,
    out_p_ptr, out_v_ptr, out_a_ptr, out_j_ptr,
    B,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    TILE_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, TILE_D)
    m2 = (h[:, None] < H) & (d[None, :] < D)

    ik = tl.load(inv_kdt_ptr + b)
    ik2 = ik * ik
    ik3 = ik2 * ik

    bd_stride = B * D
    y_base = h[:, None] * bd_stride + (b * D + d[None, :])
    o_base = (b * H + h[:, None]) * D + d[None, :]
    h_stride = H * bd_stride

    yp = tl.load(y_mat_ptr + 0 * h_stride + y_base, mask=m2, other=0.0)
    yv = tl.load(y_mat_ptr + 1 * h_stride + y_base, mask=m2, other=0.0) * ik
    ya = tl.load(y_mat_ptr + 2 * h_stride + y_base, mask=m2, other=0.0) * ik2
    yj = tl.load(y_mat_ptr + 3 * h_stride + y_base, mask=m2, other=0.0) * ik3

    tl.store(out_p_ptr + o_base, yp, mask=m2)
    tl.store(out_v_ptr + o_base, yv, mask=m2)
    tl.store(out_a_ptr + o_base, ya, mask=m2)
    tl.store(out_j_ptr + o_base, yj, mask=m2)


@triton.jit
def _bspline_pack_grad_kernel(
    gp_ptr, gv_ptr, ga_ptr, gj_ptr,
    inv_kdt_ptr,
    g_mat_ptr,
    B,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    TILE_D: tl.constexpr,
    HAS_P: tl.constexpr,
    HAS_V: tl.constexpr,
    HAS_A: tl.constexpr,
    HAS_J: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, TILE_D)
    m2 = (h[:, None] < H) & (d[None, :] < D)

    ik = tl.load(inv_kdt_ptr + b)
    ik2 = ik * ik
    ik3 = ik2 * ik

    bd_stride = B * D
    g_base = h[:, None] * bd_stride + (b * D + d[None, :])
    i_base = (b * H + h[:, None]) * D + d[None, :]
    h_stride = H * bd_stride
    z = tl.zeros([BH, TILE_D], dtype=tl.float32)

    gp = tl.load(gp_ptr + i_base, mask=m2, other=0.0) if HAS_P else z
    gv = (tl.load(gv_ptr + i_base, mask=m2, other=0.0) * ik) if HAS_V else z
    ga = (tl.load(ga_ptr + i_base, mask=m2, other=0.0) * ik2) if HAS_A else z
    gj = (tl.load(gj_ptr + i_base, mask=m2, other=0.0) * ik3) if HAS_J else z

    tl.store(g_mat_ptr + 0 * h_stride + g_base, gp, mask=m2)
    tl.store(g_mat_ptr + 1 * h_stride + g_base, gv, mask=m2)
    tl.store(g_mat_ptr + 2 * h_stride + g_base, ga, mask=m2)
    tl.store(g_mat_ptr + 3 * h_stride + g_base, gj, mask=m2)


@triton.jit
def _bspline_unpack_soa_kernel(
    y_mat_ptr,
    inv_kdt_ptr,
    p_soa_ptr, v_soa_ptr, a_soa_ptr, j_soa_ptr,
    B,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    TILE_D: tl.constexpr,
):
    """Wave 3B: Unpack GEMM y_mat [4, H, B*D] directly into coalesced SoA [D, B*H] via UB tl.trans!"""
    b = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, TILE_D)
    m2 = (h[:, None] < H) & (d[None, :] < D)
    m2_t = (d[:, None] < D) & (h[None, :] < H)

    ik = tl.load(inv_kdt_ptr + b)
    ik2 = ik * ik
    ik3 = ik2 * ik

    bd_stride = B * D
    y_base = h[:, None] * bd_stride + (b * D + d[None, :])
    h_stride = H * bd_stride
    n_tot = B * H
    o_base = d[:, None] * n_tot + (b * H + h[None, :])

    yp = tl.load(y_mat_ptr + 0 * h_stride + y_base, mask=m2, other=0.0)
    yv = tl.load(y_mat_ptr + 1 * h_stride + y_base, mask=m2, other=0.0) * ik
    ya = tl.load(y_mat_ptr + 2 * h_stride + y_base, mask=m2, other=0.0) * ik2
    yj = tl.load(y_mat_ptr + 3 * h_stride + y_base, mask=m2, other=0.0) * ik3

    tl.store(p_soa_ptr + o_base, tl.trans(yp), mask=m2_t)
    tl.store(v_soa_ptr + o_base, tl.trans(yv), mask=m2_t)
    tl.store(a_soa_ptr + o_base, tl.trans(ya), mask=m2_t)
    tl.store(j_soa_ptr + o_base, tl.trans(yj), mask=m2_t)


@triton.jit
def _bspline_pack_grad_soa_kernel(
    gp0_ptr, gp1_ptr, gp2_ptr,
    gv0_ptr, gv1_ptr,
    ga0_ptr, ga1_ptr,
    gj0_ptr,
    inv_kdt_ptr,
    g_mat_ptr,
    B,
    H: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    TILE_D: tl.constexpr,
    NP: tl.constexpr,
    NV: tl.constexpr,
    NA: tl.constexpr,
    NJ: tl.constexpr,
):
    """Wave 3B: Fused SoA grad reduction (CSpace + FK + RNEA) + derivative scaling -> g_mat [4, H, B*D]!"""
    b = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    d = tl.arange(0, TILE_D)
    m_soa = (d[:, None] < D) & (h[None, :] < H)
    m_out = (h[:, None] < H) & (d[None, :] < D)

    ik = tl.load(inv_kdt_ptr + b)
    ik2 = ik * ik
    ik3 = ik2 * ik

    n_tot = B * H
    s_off = d[:, None] * n_tot + (b * H + h[None, :])
    bd_stride = B * D
    g_base = h[:, None] * bd_stride + (b * D + d[None, :])
    h_stride = H * bd_stride
    z = tl.zeros([TILE_D, BH], dtype=tl.float32)

    gp = z
    if NP >= 1:
        gp = gp + tl.load(gp0_ptr + s_off, mask=m_soa, other=0.0)
    if NP >= 2:
        gp = gp + tl.load(gp1_ptr + s_off, mask=m_soa, other=0.0)
    if NP >= 3:
        gp = gp + tl.load(gp2_ptr + s_off, mask=m_soa, other=0.0)

    gv = z
    if NV >= 1:
        gv = gv + tl.load(gv0_ptr + s_off, mask=m_soa, other=0.0)
    if NV >= 2:
        gv = gv + tl.load(gv1_ptr + s_off, mask=m_soa, other=0.0)
    gv = gv * ik

    ga = z
    if NA >= 1:
        ga = ga + tl.load(ga0_ptr + s_off, mask=m_soa, other=0.0)
    if NA >= 2:
        ga = ga + tl.load(ga1_ptr + s_off, mask=m_soa, other=0.0)
    ga = ga * ik2

    gj = (tl.load(gj0_ptr + s_off, mask=m_soa, other=0.0) * ik3) if (NJ >= 1) else z

    tl.store(g_mat_ptr + 0 * h_stride + g_base, tl.trans(gp), mask=m_out)
    tl.store(g_mat_ptr + 1 * h_stride + g_base, tl.trans(gv), mask=m_out)
    tl.store(g_mat_ptr + 2 * h_stride + g_base, tl.trans(ga), mask=m_out)
    tl.store(g_mat_ptr + 3 * h_stride + g_base, tl.trans(gj), mask=m_out)


@triton.jit
def _bspline_unpack_grad_kernel(
    g_ctrl_ptr,
    imp_f32_ptr,
    out_grad_ptr,
    B,
    K: tl.constexpr,
    D: tl.constexpr,
    SUP: tl.constexpr,
    TILE_D: tl.constexpr,
):
    b = tl.program_id(0)
    d = tl.arange(0, TILE_D)
    md = d < D
    bd_stride = B * D
    col_off = b * D + d
    w_nimp = 1.0 - tl.load(imp_f32_ptr + b)

    for k in range(0, K - 1):
        val = tl.load(g_ctrl_ptr + k * bd_stride + col_off, mask=md, other=0.0)
        tl.store(out_grad_ptr + (b * K + k) * D + d, val, mask=md)

    last_val = tl.load(g_ctrl_ptr + (K - 1) * bd_stride + col_off, mask=md, other=0.0)
    tail_sum = tl.zeros([TILE_D], dtype=tl.float32)
    for s in range(0, SUP):
        tail_sum = tail_sum + tl.load(g_ctrl_ptr + (K + s) * bd_stride + col_off, mask=md, other=0.0)
    tl.store(out_grad_ptr + (b * K + (K - 1)) * D + d, last_val + w_nimp * tail_sum, mask=md)


def triton_bspline_forward_and_backward(orig_cls):
    class _InnerBSplineV090(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            u_act,
            start_position, start_velocity, start_acceleration, start_jerk,
            goal_position, goal_velocity, goal_acceleration, goal_jerk,
            start_idx, goal_idx,
            out_position, out_velocity, out_acceleration, out_jerk,
            out_dt, traj_dt, use_implicit_goal_state, out_grad_position,
            bspline_degree, use_flat_gradient, save_bwd, pack_box,
        ):
            device = u_act.device
            if device.type != "npu" or bspline_degree not in _BOUNDARY_CPU or u_act.dtype != torch.float32:
                return orig_cls.forward(
                    ctx, u_act,
                    start_position, start_velocity, start_acceleration, start_jerk,
                    goal_position, goal_velocity, goal_acceleration, goal_jerk,
                    start_idx, goal_idx,
                    out_position, out_velocity, out_acceleration, out_jerk,
                    out_dt, traj_dt, use_implicit_goal_state, out_grad_position,
                    bspline_degree, use_flat_gradient,
                )

            b, k, d = u_act.shape
            h = out_position.shape[1]
            basis = _precompute_static_basis(device, h, k, bspline_degree)
            sup = basis["support"]
            intervals = basis["intervals"]
            tile_d = triton.next_power_of_2(max(d, 4))

            c_mat, y_mat, g_mat, g_ctrl, inv_kdt, imp_f32, p_soa, v_soa, a_soa, j_soa = _get_scratch(
                device, b, h, k, d, sup
            )
            _bspline_pack_ctrl_kernel[(b,)](
                u_act.contiguous(),
                start_position.reshape(-1, d).contiguous(),
                start_velocity.reshape(-1, d).contiguous(),
                start_acceleration.reshape(-1, d).contiguous(),
                start_jerk.reshape(-1, d).contiguous(),
                goal_position.reshape(-1, d).contiguous(),
                goal_velocity.reshape(-1, d).contiguous(),
                goal_acceleration.reshape(-1, d).contiguous(),
                goal_jerk.reshape(-1, d).contiguous(),
                start_idx.reshape(-1).to(torch.int32).contiguous(),
                goal_idx.reshape(-1).to(torch.int32).contiguous(),
                traj_dt.reshape(-1).contiguous(),
                use_implicit_goal_state.reshape(-1).contiguous(),
                basis["bcoeff"],
                c_mat,
                out_dt.reshape(-1),
                inv_kdt,
                imp_f32,
                b, K=k, D=d, SUP=sup, INTERVALS=intervals, TILE_D=tile_d,
            )

            torch.mm(basis["B_fwd"], c_mat, out=y_mat)

            bh = 32 if d <= 32 else 16
            soa_mode = bool(
                SKIP_AOS_BSPLINE_ON_GRAD
                and save_bwd
                and d <= 64
                and h <= 256
            )
            soa_pack = None
            from triton_v2_kinematics import _SOA_BSPLINE_BY_PTR
            bsp_key = (out_position.data_ptr(), out_velocity.data_ptr(), out_acceleration.data_ptr(), out_jerk.data_ptr())
            if soa_mode:
                _bspline_unpack_soa_kernel[(b, triton.cdiv(h, bh))](
                    y_mat, inv_kdt,
                    p_soa, v_soa, a_soa, j_soa,
                    b, H=h, D=d, BH=bh, TILE_D=tile_d,
                )
                soa_pack = {
                    "p": p_soa, "v": v_soa, "a": a_soa, "j": j_soa,
                    "b": b, "h": h, "d": d, "n": b * h,
                    "aos_skipped": True,
                    "out_aos": (out_position, out_velocity, out_acceleration, out_jerk),
                    "cspace_ptrs": None,
                    "cspace_soa": None,
                    "extra_p": [],
                    "extra_v": [],
                    "extra_a": [],
                    "extra_j": [],
                }
                _SOA_BSPLINE_BY_PTR[bsp_key] = soa_pack
                pack_box.append(soa_pack)
            else:
                _SOA_BSPLINE_BY_PTR.pop(bsp_key, None)
                _bspline_unpack_out_kernel[(b, triton.cdiv(h, bh))](
                    y_mat, inv_kdt,
                    out_position, out_velocity, out_acceleration, out_jerk,
                    b, H=h, D=d, BH=bh, TILE_D=tile_d,
                )

            ctx.set_materialize_grads(False)
            ctx.triton_fast = True
            ctx.basis = basis
            ctx.b = b
            ctx.h = h
            ctx.k = k
            ctx.d = d
            ctx.bh = bh
            ctx.tile_d = tile_d
            ctx.soa_pack = soa_pack
            ctx.save_for_backward(out_grad_position, g_mat, g_ctrl, inv_kdt, imp_f32)
            return out_position, out_velocity, out_acceleration, out_jerk

        @staticmethod
        def backward(ctx, grad_out_p, grad_out_v, grad_out_a, grad_out_j):
            if not getattr(ctx, "triton_fast", False):
                return orig_cls.backward(ctx, grad_out_p, grad_out_v, grad_out_a, grad_out_j) + (None, None)

            u_grad = None
            if ctx.needs_input_grad[0]:
                out_grad_position, g_mat, g_ctrl, inv_kdt, imp_f32 = ctx.saved_tensors
                basis = ctx.basis
                b, h, k, d = ctx.b, ctx.h, ctx.k, ctx.d
                tile_d = ctx.tile_d
                dummy = out_grad_position
                bh = ctx.bh
                sp = ctx.soa_pack
                c_ptrs = sp["cspace_ptrs"] if sp is not None else None
                use_soa_bwd = (
                    c_ptrs is not None
                    and (grad_out_p is None or grad_out_p.data_ptr() == c_ptrs[0])
                    and (grad_out_v is None or grad_out_v.data_ptr() == c_ptrs[1])
                    and (grad_out_a is None or grad_out_a.data_ptr() == c_ptrs[2])
                    and (grad_out_j is None or grad_out_j.data_ptr() == c_ptrs[3])
                )
                if use_soa_bwd:
                    c_soa = sp["cspace_soa"]
                    plist = ([c_soa[0]] if grad_out_p is not None else []) + list(sp["extra_p"])
                    vlist = ([c_soa[1]] if grad_out_v is not None else []) + list(sp["extra_v"])
                    alist = ([c_soa[2]] if grad_out_a is not None else []) + list(sp["extra_a"])
                    jlist = ([c_soa[3]] if grad_out_j is not None else []) + list(sp["extra_j"])
                    while len(plist) > 3:
                        plist[0] = plist[0] + plist.pop()
                    while len(vlist) > 2:
                        vlist[0] = vlist[0] + vlist.pop()
                    while len(alist) > 2:
                        alist[0] = alist[0] + alist.pop()
                    while len(jlist) > 1:
                        jlist[0] = jlist[0] + jlist.pop()
                    _bspline_pack_grad_soa_kernel[(b, triton.cdiv(h, bh))](
                        plist[0] if len(plist) > 0 else dummy,
                        plist[1] if len(plist) > 1 else dummy,
                        plist[2] if len(plist) > 2 else dummy,
                        vlist[0] if len(vlist) > 0 else dummy,
                        vlist[1] if len(vlist) > 1 else dummy,
                        alist[0] if len(alist) > 0 else dummy,
                        alist[1] if len(alist) > 1 else dummy,
                        jlist[0] if len(jlist) > 0 else dummy,
                        inv_kdt,
                        g_mat,
                        b, H=h, D=d, BH=bh, TILE_D=tile_d,
                        NP=len(plist), NV=len(vlist), NA=len(alist), NJ=len(jlist),
                    )
                else:
                    has_p = grad_out_p is not None
                    has_v = grad_out_v is not None
                    has_a = grad_out_a is not None
                    has_j = grad_out_j is not None
                    _bspline_pack_grad_kernel[(b, triton.cdiv(h, bh))](
                        grad_out_p.contiguous() if has_p else dummy,
                        grad_out_v.contiguous() if has_v else dummy,
                        grad_out_a.contiguous() if has_a else dummy,
                        grad_out_j.contiguous() if has_j else dummy,
                        inv_kdt,
                        g_mat,
                        b, H=h, D=d, BH=bh, TILE_D=tile_d,
                        HAS_P=has_p, HAS_V=has_v, HAS_A=has_a, HAS_J=has_j,
                    )

                torch.mm(basis["B_bwd"], g_mat, out=g_ctrl)

                _bspline_unpack_grad_kernel[(b,)](
                    g_ctrl, imp_f32, out_grad_position,
                    b, K=k, D=d, SUP=basis["support"], TILE_D=tile_d,
                )
                u_grad = out_grad_position
            return (u_grad,) + (None,) * (len(ctx.needs_input_grad) - 1)

    class TritonBSplineIdxKernelV090:
        @staticmethod
        def apply(*args):
            pack_box = []
            save_bwd = bool(args[0].requires_grad and torch.is_grad_enabled())
            if len(args) == 20:
                out = _InnerBSplineV090.apply(*args, False, save_bwd, pack_box)
            elif len(args) == 21:
                out = _InnerBSplineV090.apply(*args, save_bwd, pack_box)
            else:
                return orig_cls.apply(*args)
            if pack_box:
                sp = pack_box[0]
                for t in out:
                    t._soa_bspline = sp
            return out

    return TritonBSplineIdxKernelV090


@triton.jit
def _bspline_dense_deg3_kernel(
    u_ptr,           # [B, K, D]
    s_pos_ptr, s_vel_ptr, s_acc_ptr, s_jrk_ptr,
    g_pos_ptr, g_vel_ptr, g_acc_ptr, g_jrk_ptr,
    start_idx_ptr, goal_idx_ptr,
    interp_dt_ptr,   # [1] (scalar dt0)
    interp_h_ptr,    # [B] int32 (interpolated_horizon)
    implicit_ptr,    # [NG] uint8
    out_p_ptr, out_v_ptr, out_a_ptr, out_j_ptr,  # [B, H, D]
    out_dt_ptr,      # [B]
    B, H,
    K: tl.constexpr,
    D: tl.constexpr,
    BH: tl.constexpr,
    TILE_D: tl.constexpr,
    TILE_K: tl.constexpr,
):
    """Wave 2B 1-kernel dense variable-horizon cubic B-spline interpolation (relative_boundary=True).
    Replaces ~80 eager PyTorch ops per call in get_bspline_interpolation (saves ~15.5 ms/plan!)."""
    b = tl.program_id(0)
    h0 = tl.program_id(1) * BH
    h = h0 + tl.arange(0, BH)
    d = tl.arange(0, TILE_D)
    mh = h < H
    md = d < D
    m2 = mh[:, None] & md[None, :]

    s_row = tl.load(start_idx_ptr + b)
    g_row = tl.load(goal_idx_ptr + b)
    dt = tl.load(interp_dt_ptr + 0)
    imp = tl.load(implicit_ptr + g_row) != 0

    end = H - 1
    segments = K + 4
    ih_raw = tl.load(interp_h_ptr + b)
    ih_cl = tl.minimum(ih_raw, end)
    intervals = tl.maximum(ih_cl // segments, 1)
    kdt = tl.maximum(dt, 1.0e-6) * intervals.to(tl.float32)
    ik = 1.0 / kdt
    ik2 = ik * ik
    ik3 = ik2 * ik
    kdt2 = kdt * kdt
    kdt3 = kdt2 * kdt
    if h0 == 0:
        tl.store(out_dt_ptr + b, dt)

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

    # Exact relative_boundary=True cubic boundary controls:
    # c1 = (-1, 0, 1, 2), c2 = (1/3, -1/6, 1/3, 11/6), c3 = (0, 0, 0, 1)
    sc0 = -sv + (1.0 / 3.0) * sa
    sc1 = -(1.0 / 6.0) * sa
    sc2 = sv + (1.0 / 3.0) * sa
    sc3 = 2.0 * sv + (11.0 / 6.0) * sa + sj

    gc0 = -gv + (1.0 / 3.0) * ga
    gc1 = -(1.0 / 6.0) * ga
    gc2 = gv + (1.0 / 3.0) * ga
    gc3 = 2.0 * gv + (11.0 / 6.0) * ga + gj

    span_raw = h // intervals
    frac_raw = (h - span_raw * intervals).to(tl.float32) / intervals.to(tl.float32)
    t = tl.where(span_raw >= segments, 1.0, frac_raw)
    span = tl.minimum(span_raw, segments - 1)

    omt = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    # Exact cubic uniform B-spline basis and 1st/2nd/3rd derivatives
    w0 = (omt * omt * omt) * (1.0 / 6.0)
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0)
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0)
    w3 = t3 * (1.0 / 6.0)

    dw0 = (-0.5 * omt * omt) * ik
    dw1 = (1.5 * t2 - 2.0 * t) * ik
    dw2 = (-1.5 * t2 + t + 0.5) * ik
    dw3 = (0.5 * t2) * ik

    ddw0 = omt * ik2
    ddw1 = (3.0 * t - 2.0) * ik2
    ddw2 = (1.0 - 3.0 * t) * ik2
    ddw3 = t * ik2

    dddw0 = -1.0 * ik3
    dddw1 = 3.0 * ik3
    dddw2 = -3.0 * ik3
    dddw3 = 1.0 * ik3

    is_init = span < 4
    is_fin = imp & (span >= K)
    pos_off = tl.where(is_init[:, None], sp[None, :], tl.where(is_fin[:, None], gp[None, :], 0.0))

    acc_p = pos_off
    acc_v = tl.zeros([BH, TILE_D], dtype=tl.float32)
    acc_a = tl.zeros([BH, TILE_D], dtype=tl.float32)
    acc_j = tl.zeros([BH, TILE_D], dtype=tl.float32)

    u_b_base = b * K * D
    ki = tl.arange(0, TILE_K)
    u_tile = tl.load(u_ptr + u_b_base + ki[:, None] * D + d[None, :], mask=(ki[:, None] < K) & md[None, :], other=0.0)
    u_flat = tl.reshape(u_tile, (TILE_K * TILE_D,))
    c0_v = tl.zeros([BH, TILE_D], dtype=tl.float32)
    c1_v = tl.zeros([BH, TILE_D], dtype=tl.float32)
    c2_v = tl.zeros([BH, TILE_D], dtype=tl.float32)
    c3_v = tl.zeros([BH, TILE_D], dtype=tl.float32)
    for s in tl.static_range(4):
        li = span - 4 + s
        owner = tl.minimum(tl.maximum(li, 0), K - 1)
        flat_idx = tl.reshape(owner[:, None] * TILE_D + d[None, :], (BH * TILE_D,))
        knot_v = tl.reshape(tl.gather(u_flat, flat_idx, 0), (BH, TILE_D)) - pos_off

        s_slot = tl.minimum(tl.maximum(li + 4, 0), 3)
        sf = tl.where(
            (s_slot == 0)[:, None], sc0[None, :],
            tl.where((s_slot == 1)[:, None], sc1[None, :], tl.where((s_slot == 2)[:, None], sc2[None, :], sc3[None, :])),
        )
        g_slot = tl.minimum(tl.maximum(li - K + 1, 0), 3)
        gf = tl.where(
            (g_slot == 0)[:, None], gc0[None, :],
            tl.where((g_slot == 1)[:, None], gc1[None, :], tl.where((g_slot == 2)[:, None], gc2[None, :], gc3[None, :])),
        )
        s_m = (li < 0)[:, None]
        g_m = (imp & (span >= 4) & (li >= (K - 1)))[:, None]
        ctrl = tl.where(s_m, sf, tl.where(g_m, gf, knot_v))
        if s == 0:
            c0_v = ctrl
        elif s == 1:
            c1_v = ctrl
        elif s == 2:
            c2_v = ctrl
        else:
            c3_v = ctrl

    dc1 = c1_v - c0_v
    dc2 = c2_v - c0_v
    dc3 = c3_v - c0_v
    acc_p = pos_off + c0_v + w1[:, None] * dc1 + w2[:, None] * dc2 + w3[:, None] * dc3
    acc_v = dw1[:, None] * dc1 + dw2[:, None] * dc2 + dw3[:, None] * dc3
    acc_a = ddw1[:, None] * dc1 + ddw2[:, None] * dc2 + ddw3[:, None] * dc3
    acc_j = dddw1 * dc1 + dddw2 * dc2 + dddw3 * dc3

    o_base = (b * H + h[:, None]) * D + d[None, :]
    tl.store(out_p_ptr + o_base, acc_p, mask=m2)
    tl.store(out_v_ptr + o_base, acc_v, mask=m2)
    tl.store(out_a_ptr + o_base, acc_a, mask=m2)
    tl.store(out_j_ptr + o_base, acc_j, mask=m2)


def triton_bspline_dense_interpolate(
    knots, start, goal, start_idx, goal_idx, interpolated_dt, implicit,
    output, output_dt, degree, *, interpolation_horizon=None, relative_boundary=False,
    _fallback=None,
):
    if (
        interpolation_horizon is None
        or not relative_boundary
        or degree != 3
        or knots.device.type != "npu"
        or knots.dtype != torch.float32
        or knots.shape[1] > 64
        or knots.shape[-1] > 64
    ):
        return _fallback(
            knots, start, goal, start_idx, goal_idx, interpolated_dt, implicit,
            output, output_dt, degree,
            interpolation_horizon=interpolation_horizon, relative_boundary=relative_boundary,
        )
    b, k, d = knots.shape
    h = output[0].shape[1]
    tile_d = triton.next_power_of_2(max(d, 8))
    tile_k = triton.next_power_of_2(max(k, 8))
    bh = 64 if d <= 16 else (32 if d <= 32 else 16)
    _bspline_dense_deg3_kernel[(b, triton.cdiv(h, bh))](
        knots.contiguous(),
        start[0].reshape(-1, d).contiguous(),
        start[1].reshape(-1, d).contiguous(),
        start[2].reshape(-1, d).contiguous(),
        start[3].reshape(-1, d).contiguous(),
        goal[0].reshape(-1, d).contiguous(),
        goal[1].reshape(-1, d).contiguous(),
        goal[2].reshape(-1, d).contiguous(),
        goal[3].reshape(-1, d).contiguous(),
        start_idx.reshape(-1).to(torch.int32).contiguous(),
        goal_idx.reshape(-1).to(torch.int32).contiguous(),
        interpolated_dt.reshape(-1).contiguous(),
        interpolation_horizon.reshape(-1).to(torch.int32).contiguous(),
        implicit.reshape(-1).contiguous(),
        output[0], output[1], output[2], output[3],
        output_dt.reshape(-1),
        b, h, K=k, D=d, BH=bh, TILE_D=tile_d, TILE_K=tile_k,
        enable_fp_fusion=True,
    )
    return None


@torch.no_grad()
def triton_bspline_launch_forward(
    out_position, out_velocity, out_acceleration, out_jerk, out_dt,
    u_position,
    start_position, start_velocity, start_acceleration, start_jerk,
    goal_position, goal_velocity, goal_acceleration, goal_jerk,
    start_idx, goal_idx, traj_dt, use_implicit_goal_state,
    batch_size, horizon, dof, n_knots, bspline_degree,
    _fallback=None,
):
    """3-kernel Triton B-spline forward replacing ~250-op eager torch_bspline in SeedFitter._launch_forward."""
    device = u_position.device
    if (
        device.type != "npu"
        or bspline_degree not in _BOUNDARY_CPU
        or u_position.dtype != torch.float32
        or dof < 2
        or dof > 128
    ):
        return _fallback(
            out_position, out_velocity, out_acceleration, out_jerk, out_dt,
            u_position,
            start_position, start_velocity, start_acceleration, start_jerk,
            goal_position, goal_velocity, goal_acceleration, goal_jerk,
            start_idx, goal_idx, traj_dt, use_implicit_goal_state,
            batch_size, horizon, dof, n_knots, bspline_degree,
        )
    b, k, d, h = int(batch_size), int(n_knots), int(dof), int(horizon)
    basis = _precompute_static_basis(device, h, k, int(bspline_degree))
    sup = basis["support"]
    intervals = basis["intervals"]
    tile_d = triton.next_power_of_2(max(d, 4))
    c_mat, y_mat, _, _, inv_kdt, imp_f32, _, _, _, _ = _get_scratch(device, b, h, k, d, sup)
    _bspline_pack_ctrl_kernel[(b,)](
        u_position.contiguous(),
        start_position.reshape(-1, d).contiguous(),
        start_velocity.reshape(-1, d).contiguous(),
        start_acceleration.reshape(-1, d).contiguous(),
        start_jerk.reshape(-1, d).contiguous(),
        goal_position.reshape(-1, d).contiguous(),
        goal_velocity.reshape(-1, d).contiguous(),
        goal_acceleration.reshape(-1, d).contiguous(),
        goal_jerk.reshape(-1, d).contiguous(),
        start_idx.reshape(-1).to(torch.int32).contiguous(),
        goal_idx.reshape(-1).to(torch.int32).contiguous(),
        traj_dt.reshape(-1).contiguous(),
        use_implicit_goal_state.reshape(-1).contiguous(),
        basis["bcoeff"],
        c_mat,
        out_dt.reshape(-1),
        inv_kdt,
        imp_f32,
        b, K=k, D=d, SUP=sup, INTERVALS=intervals, TILE_D=tile_d,
    )
    torch.mm(basis["B_fwd"], c_mat, out=y_mat)
    bh = 32 if d <= 32 else 16
    _bspline_unpack_out_kernel[(b, triton.cdiv(h, bh))](
        y_mat, inv_kdt,
        out_position, out_velocity, out_acceleration, out_jerk,
        b, H=h, D=d, BH=bh, TILE_D=tile_d,
    )


@triton.jit
def _bspline_time_scaled_dt_kernel(
    u_ptr,
    s_pos_ptr, s_vel_ptr, s_acc_ptr, s_jrk_ptr,
    g_pos_ptr, g_vel_ptr, g_acc_ptr, g_jrk_ptr,
    start_idx_ptr, goal_idx_ptr, traj_dt_ptr, implicit_ptr,
    bcoeff_ptr,   # [3, SUP]
    bmat_ptr,     # [4, H, M_CTRL]
    mvel_ptr, macc_ptr, mjrk_ptr,  # [D]
    out_dt_ptr,   # [B, H]
    eps_p1, min_dt, max_dt,
    B,
    H: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
    SUP: tl.constexpr, M_CTRL: tl.constexpr, INTERVALS: tl.constexpr,
    TH: tl.constexpr, TM: tl.constexpr,
    DO_MIN: tl.constexpr, DO_MAX: tl.constexpr,
):
    """Wave 4C 1-Kernel Fused get_bspline_time_scaled_dt (replaces ~70 PyTorch ops, 910 us -> ~8 us!)."""
    b = tl.program_id(0)
    hi = tl.arange(0, TH)
    mi = tl.arange(0, TM)
    mh = hi < H
    mm = mi < M_CTRL

    s_row = tl.load(start_idx_ptr + b)
    g_row = tl.load(goal_idx_ptr + b)
    dt = tl.load(traj_dt_ptr + g_row)
    w_imp = tl.where(tl.load(implicit_ptr + g_row) != 0, 1.0, 0.0)
    w_nimp = 1.0 - w_imp

    kdt = tl.maximum(dt, 1.0e-6) * float(INTERVALS)
    kdt2 = kdt * kdt
    kdt3 = kdt2 * kdt
    ik = 1.0 / kdt
    ik2 = ik * ik
    ik3 = ik2 * ik

    is_s = mi < SUP
    is_k = (mi >= SUP) & (mi < SUP + K)
    is_g = (mi >= SUP + K) & (mi < M_CTRL)
    s_slot = tl.where(is_s, mi, 0)
    k_slot = tl.where(is_k, mi - SUP, 0)
    g_slot = tl.where(is_g, mi - (SUP + K), 0)

    c1_s = tl.load(bcoeff_ptr + 0 * SUP + s_slot)
    c2_s = tl.load(bcoeff_ptr + 1 * SUP + s_slot)
    c3_s = tl.load(bcoeff_ptr + 2 * SUP + s_slot)
    c1_g = tl.load(bcoeff_ptr + 0 * SUP + g_slot)
    c2_g = tl.load(bcoeff_ptr + 1 * SUP + g_slot)
    c3_g = tl.load(bcoeff_ptr + 2 * SUP + g_slot)

    hm_off = hi[:, None] * M_CTRL + mi[None, :]
    m2 = mh[:, None] & mm[None, :]
    hm = H * M_CTRL
    bv = tl.load(bmat_ptr + 1 * hm + hm_off, mask=m2, other=0.0)
    ba = tl.load(bmat_ptr + 2 * hm + hm_off, mask=m2, other=0.0)
    bj = tl.load(bmat_ptr + 3 * hm + hm_off, mask=m2, other=0.0)

    max_vr = tl.zeros([TH], dtype=tl.float32)
    max_ar = tl.zeros([TH], dtype=tl.float32)
    max_jr = tl.zeros([TH], dtype=tl.float32)

    for d in range(0, D):
        sp = tl.load(s_pos_ptr + s_row * D + d)
        sv = tl.load(s_vel_ptr + s_row * D + d) * kdt
        sa = tl.load(s_acc_ptr + s_row * D + d) * kdt2
        sj = tl.load(s_jrk_ptr + s_row * D + d) * kdt3

        gp = tl.load(g_pos_ptr + g_row * D + d)
        gv = tl.load(g_vel_ptr + g_row * D + d) * kdt
        ga = tl.load(g_acc_ptr + g_row * D + d) * kdt2
        gj = tl.load(g_jrk_ptr + g_row * D + d) * kdt3

        u_last = tl.load(u_ptr + (b * K + (K - 1)) * D + d)
        s_val = sp + sv * c1_s + sa * c2_s + sj * c3_s
        g_val = w_imp * (gp + gv * c1_g + ga * c2_g + gj * c3_g) + w_nimp * u_last
        u_val = tl.load(u_ptr + (b * K + k_slot) * D + d, mask=is_k, other=0.0)
        c_vec = tl.where(is_s, s_val, tl.where(is_k, u_val, tl.where(is_g, g_val, 0.0)))

        v_h = tl.abs(tl.sum(bv * c_vec[None, :], axis=1) * ik)
        a_h = tl.abs(tl.sum(ba * c_vec[None, :], axis=1) * ik2)
        j_h = tl.abs(tl.sum(bj * c_vec[None, :], axis=1) * ik3)

        max_vr = tl.maximum(max_vr, v_h / tl.load(mvel_ptr + d))
        max_ar = tl.maximum(max_ar, a_h / tl.load(macc_ptr + d))
        max_jr = tl.maximum(max_jr, j_h / tl.load(mjrk_ptr + d))

    a_sc = tl.sqrt(max_ar)
    j_sc = tl.where(max_jr > 0.0, tl.exp(tl.log(tl.maximum(max_jr, 1.0e-30)) * (1.0 / 3.0)), 0.0)
    req = dt * tl.maximum(max_vr, tl.maximum(a_sc, j_sc)) * eps_p1
    if DO_MIN:
        req = tl.maximum(req, min_dt)
    if DO_MAX:
        req = tl.minimum(req, max_dt)
    tl.store(out_dt_ptr + b * H + hi, req, mask=mh)


@torch.no_grad()
def triton_get_bspline_time_scaled_dt(
    out_dt_per_timestep,
    u_position,
    start_state,
    goal_state,
    start_idx,
    goal_idx,
    use_implicit_goal_state,
    max_velocity,
    max_acceleration,
    max_jerk,
    epsilon=1e-3,
    minimum_dt=-1.0,
    maximum_dt=-1.0,
    bspline_degree=4,
    _fallback=None,
):
    b, h = out_dt_per_timestep.shape
    k, d = u_position.shape[-2], u_position.shape[-1]
    dev = u_position.device
    if (
        dev.type != "npu"
        or u_position.dtype != torch.float32
        or int(bspline_degree) not in _BOUNDARY_CPU
        or h > 128
        or (k + 2 * (int(bspline_degree) + 1)) > 128
        or goal_state.dt is None
    ):
        return _fallback(
            out_dt_per_timestep, u_position, start_state, goal_state,
            start_idx, goal_idx, use_implicit_goal_state,
            max_velocity, max_acceleration, max_jerk,
            epsilon=epsilon, minimum_dt=minimum_dt, maximum_dt=maximum_dt,
            bspline_degree=bspline_degree,
        )
    deg = int(bspline_degree)
    basis = _precompute_static_basis(dev, h, k, deg)
    sup = basis["support"]
    mc = basis["m_ctrl"]
    bmat = basis["B_fwd"].view(4, h, mc)
    _bspline_time_scaled_dt_kernel[(b,)](
        u_position.contiguous(),
        start_state.position.reshape(-1, d).contiguous(),
        start_state.velocity.reshape(-1, d).contiguous(),
        start_state.acceleration.reshape(-1, d).contiguous(),
        start_state.jerk.reshape(-1, d).contiguous(),
        goal_state.position.reshape(-1, d).contiguous(),
        goal_state.velocity.reshape(-1, d).contiguous(),
        goal_state.acceleration.reshape(-1, d).contiguous(),
        goal_state.jerk.reshape(-1, d).contiguous(),
        start_idx.reshape(-1).to(torch.int32).contiguous(),
        goal_idx.reshape(-1).to(torch.int32).contiguous(),
        goal_state.dt.reshape(-1).contiguous(),
        use_implicit_goal_state.reshape(-1).contiguous(),
        basis["bcoeff"],
        bmat,
        max_velocity.reshape(d).contiguous(),
        max_acceleration.reshape(d).contiguous(),
        max_jerk.reshape(d).contiguous(),
        out_dt_per_timestep,
        float(1.0 + epsilon),
        float(minimum_dt),
        float(maximum_dt),
        b,
        H=h, K=k, D=d, SUP=sup, M_CTRL=mc, INTERVALS=basis["intervals"],
        TH=triton.next_power_of_2(max(h, 8)),
        TM=triton.next_power_of_2(max(mc, 8)),
        DO_MIN=(minimum_dt >= 0.0),
        DO_MAX=(maximum_dt >= 0.0),
        enable_fp_fusion=True,
    )
    return out_dt_per_timestep


@contextmanager
def install_s2_bspline_v090():
    from curobo._src.curobolib.cuda_ops import torch_bspline, trajectory as cuda_traj
    from curobo._src.transition import fns_state_transition

    orig_cls = cuda_traj.BSplineIdxKernel
    orig_interp = torch_bspline.interpolate
    orig_ts_dt = getattr(cuda_traj, "get_bspline_time_scaled_dt", None)
    fast_cls = triton_bspline_forward_and_backward(orig_cls)

    def wrapped_interp(*args, **kwargs):
        return triton_bspline_dense_interpolate(*args, _fallback=orig_interp, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cuda_traj, "BSplineIdxKernel", fast_cls))
        if hasattr(fns_state_transition, "BSplineIdxKernel"):
            stack.enter_context(patch.object(fns_state_transition, "BSplineIdxKernel", fast_cls))
        stack.enter_context(patch.object(torch_bspline, "interpolate", wrapped_interp))
        if orig_ts_dt is not None:
            def wrapped_ts_dt(*args, **kwargs):
                return triton_get_bspline_time_scaled_dt(*args, _fallback=orig_ts_dt, **kwargs)
            stack.enter_context(patch.object(cuda_traj, "get_bspline_time_scaled_dt", wrapped_ts_dt))
            if hasattr(fns_state_transition, "get_bspline_time_scaled_dt"):
                stack.enter_context(patch.object(fns_state_transition, "get_bspline_time_scaled_dt", wrapped_ts_dt))
        yield
