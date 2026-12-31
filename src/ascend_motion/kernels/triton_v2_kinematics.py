"""Wave 2B (Shared v2 v0.8.0 & v2-Fast v0.9.0):
Zero-Copy Sphere-Major SoA Constant-Folded Triton-Ascend Kinematics
(Fwd + Direct Cube-BMM Spheres [3, S, N] + Coalesced SoA Wrench + VJP + Jac) on Ascend 910B3!

Eliminates:
- _chain_to_matrix_kernel (T_soa stored directly as [3, 4*L, N] -> 1 Cube-Core torch.bmm -> sph_xyz_sbh [3, S, N]!)
- _pack_spheres_kernel (skipped during grad rollouts when SoA collision/self-coll consumers read _soa_pack directly!)
- _aos_sphere_wrench_kernel + red_aos.permute (replaced with 1 coalesced _soa_sphere_wrench_kernel -> Cube-MM -> red_soa!)
- 40-core saturation (BLOCK=32 for N <= 2560)!
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import triton
import triton.language as tl

# Enabled automatically by install_s1_collision() when SoA Cuboid + SelfColl consume _soa_pack directly!
SKIP_AOS_SPHERES_ON_GRAD = False
SKIP_AOS_SPHERES_ON_NOGRAD = False
# Enabled automatically by install_s3_costs() / install_s3_costs_v090() when SoA ToolPose consumes pose_soa directly!
SKIP_AOS_POSE_ON_GRAD = False

# Wave 3B ptr-keyed registries (survive PyTorch THPVariable_Wrap across autograd.Function boundaries!)
_SOA_BSPLINE_BY_PTR = {}
_SOA_RNEA_BY_PTR = {}
_SOA_POSE_BY_PTR = {}


@triton.jit
def _transpose2d_kernel(X, Y, R, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    mr = r[:, None] < R
    if C <= BC:
        c = tl.arange(0, BC)
        mc = c[None, :] < C
        x = tl.load(X + r[:, None] * C + c[None, :], mr & mc, other=0.0)
        tl.store(Y + c[:, None] * R + r[None, :], tl.trans(x), (c[:, None] < C) & (r[None, :] < R))
    else:
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            mc = c[None, :] < C
            x = tl.load(X + r[:, None] * C + c[None, :], mr & mc, other=0.0)
            tl.store(Y + c[:, None] * R + r[None, :], tl.trans(x), (c[:, None] < C) & (r[None, :] < R))


@triton.jit
def _transpose2d_3x_kernel(X0, X1, X2, Y0, Y1, Y2, R, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        m_in = (r[:, None] < R) & (c[None, :] < C)
        m_out = (c[:, None] < C) & (r[None, :] < R)
        in_off = r[:, None] * C + c[None, :]
        out_off = c[:, None] * R + r[None, :]
        tl.store(Y0 + out_off, tl.trans(tl.load(X0 + in_off, m_in, other=0.0)), m_out)
        tl.store(Y1 + out_off, tl.trans(tl.load(X1 + in_off, m_in, other=0.0)), m_out)
        tl.store(Y2 + out_off, tl.trans(tl.load(X2 + in_off, m_in, other=0.0)), m_out)


@triton.jit
def _transpose_soa_to_aos_kernel(X, Y, R, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    if C <= BC:
        c = tl.arange(0, BC)
        x = tl.load(X + c[:, None] * R + r[None, :], (c[:, None] < C) & (r[None, :] < R), other=0.0)
        tl.store(Y + r[:, None] * C + c[None, :], tl.trans(x), (r[:, None] < R) & (c[None, :] < C))
    else:
        for c0 in range(0, C, BC):
            c = c0 + tl.arange(0, BC)
            x = tl.load(X + c[:, None] * R + r[None, :], (c[:, None] < C) & (r[None, :] < R), other=0.0)
            tl.store(Y + r[:, None] * C + c[None, :], tl.trans(x), (r[:, None] < R) & (c[None, :] < C))


@triton.jit
def _transpose_soa_to_aos_3x_kernel(X0, X1, X2, Y0, Y1, Y2, R, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    for c0 in range(0, C, BC):
        c = c0 + tl.arange(0, BC)
        m_in = (c[:, None] < C) & (r[None, :] < R)
        m_out = (r[:, None] < R) & (c[None, :] < C)
        in_off = c[:, None] * R + r[None, :]
        out_off = r[:, None] * C + c[None, :]
        tl.store(Y0 + out_off, tl.trans(tl.load(X0 + in_off, m_in, other=0.0)), m_out)
        tl.store(Y1 + out_off, tl.trans(tl.load(X1 + in_off, m_in, other=0.0)), m_out)
        tl.store(Y2 + out_off, tl.trans(tl.load(X2 + in_off, m_in, other=0.0)), m_out)


@triton.jit
def _pack_spheres_from_sbh_kernel(X_sbh, R, S_out, N, NS: tl.constexpr, BS: tl.constexpr, BN: tl.constexpr):
    """Wave 3D Zero-loop 2D vectorized [3, NS, N] + [NS] -> [N, NS, 4] pack (6.1x faster, 0.0 bit-exact!)."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    mn = n < N
    ms = s < NS
    m_in = ms[:, None] & mn[None, :]
    sn = NS * N
    tx = tl.trans(tl.load(X_sbh + 0 * sn + s[:, None] * N + n[None, :], m_in, other=0.0))
    ty = tl.trans(tl.load(X_sbh + 1 * sn + s[:, None] * N + n[None, :], m_in, other=0.0))
    tz = tl.trans(tl.load(X_sbh + 2 * sn + s[:, None] * N + n[None, :], m_in, other=0.0))
    rad = tl.load(R + s, ms, other=-1.0)[None, :]
    xz = tl.join(tx, tz)
    yr = tl.join(ty, tl.broadcast_to(rad, (BN, BS)))
    out_2d = tl.reshape(tl.join(xz, yr), (BN, BS * 4))
    sc = tl.arange(0, BS * 4)
    s_abs = tl.program_id(1) * BS * 4 + sc
    tl.store(S_out + n[:, None] * (NS * 4) + s_abs[None, :], out_2d, mask=mn[:, None] & (s_abs[None, :] < (NS * 4)))


@triton.jit
def _pose_soa_to_aos_kernel(POSE_soa, TPOS, TQUAT, N, T: tl.constexpr, BN: tl.constexpr):
    t = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    c3 = tl.arange(0, 4)
    mn = n[None, :] < N
    p = tl.load(POSE_soa + (t * 7 + c3[:, None]) * N + n[None, :], (c3[:, None] < 3) & mn, other=0.0)
    tl.store(TPOS + (n[:, None] * T + t) * 3 + c3[None, :], tl.trans(p), (n[:, None] < N) & (c3[None, :] < 3))
    q = tl.load(POSE_soa + (t * 7 + 3 + c3[:, None]) * N + n[None, :], mn, other=0.0)
    tl.store(TQUAT + (n[:, None] * T + t) * 4 + c3[None, :], tl.trans(q), (n[:, None] < N))


@triton.jit
def _soa_sphere_wrench_kernel(
    SPH_sbh,      # [3, S, N]
    G0_sbh,       # [3, S, N]
    S0_ptr,       # [N] or [S, N] scale (optional)
    G1_sbh,       # [3, S, N] (optional 2nd dense consumer)
    S1_ptr,       # [N] or [S, N] scale (optional)
    SP_ia_ptr,    # [N] int32 (optional sparse self-collision sphere a)
    SP_ib_ptr,    # [N] int32 (optional sparse self-collision sphere b)
    SP_g_ptr,     # [3, N] f32 (optional sparse self-collision grad)
    SP_sc_ptr,    # [N] f32 (optional sparse scale)
    W_sbh,        # [S, 6, N] write-only (100% unit-stride!)
    N,
    S: tl.constexpr,
    HAS_G0: tl.constexpr,
    HAS_G1: tl.constexpr,
    HAS_SP: tl.constexpr,
    S0_MODE: tl.constexpr,  # 0=none, 1=per-N [N], 2=per-SN [S, N]
    S1_MODE: tl.constexpr,
    SP_MODE: tl.constexpr,  # 0=none, 1=per-N [N]
    BN: tl.constexpr,
):
    """100% unit-stride coalesced SoA sphere wrench: fuses dense cuboid + sparse self-coll grads -> W_sbh [S, 6, N]!"""
    s = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = n < N
    sn = S * N
    off = s * N + n

    sx = tl.load(SPH_sbh + 0 * sn + off, ok, other=0.0)
    sy = tl.load(SPH_sbh + 1 * sn + off, ok, other=0.0)
    sz = tl.load(SPH_sbh + 2 * sn + off, ok, other=0.0)

    if HAS_G0:
        fx = tl.load(G0_sbh + 0 * sn + off, ok, other=0.0)
        fy = tl.load(G0_sbh + 1 * sn + off, ok, other=0.0)
        fz = tl.load(G0_sbh + 2 * sn + off, ok, other=0.0)
        if S0_MODE == 1:
            sc0 = tl.load(S0_ptr + n, ok, other=1.0)
            fx = fx * sc0; fy = fy * sc0; fz = fz * sc0
        elif S0_MODE == 2:
            sc0 = tl.load(S0_ptr + off, ok, other=1.0)
            fx = fx * sc0; fy = fy * sc0; fz = fz * sc0
    else:
        fx = tl.zeros([BN], dtype=tl.float32)
        fy = tl.zeros([BN], dtype=tl.float32)
        fz = tl.zeros([BN], dtype=tl.float32)

    if HAS_G1:
        fx1 = tl.load(G1_sbh + 0 * sn + off, ok, other=0.0)
        fy1 = tl.load(G1_sbh + 1 * sn + off, ok, other=0.0)
        fz1 = tl.load(G1_sbh + 2 * sn + off, ok, other=0.0)
        if S1_MODE == 1:
            sc1 = tl.load(S1_ptr + n, ok, other=1.0)
            fx1 = fx1 * sc1; fy1 = fy1 * sc1; fz1 = fz1 * sc1
        elif S1_MODE == 2:
            sc1 = tl.load(S1_ptr + off, ok, other=1.0)
            fx1 = fx1 * sc1; fy1 = fy1 * sc1; fz1 = fz1 * sc1
        fx = fx + fx1; fy = fy + fy1; fz = fz + fz1

    if HAS_SP:
        s_ia = tl.load(SP_ia_ptr + n, ok, other=-1)
        s_ib = tl.load(SP_ib_ptr + n, ok, other=-1)
        ma = s_ia == s
        mb = s_ib == s
        m_hit = ok & (ma | mb)
        if tl.sum(m_hit.to(tl.int32), 0) > 0:
            sgx = tl.load(SP_g_ptr + 0 * N + n, m_hit, other=0.0)
            sgy = tl.load(SP_g_ptr + 1 * N + n, m_hit, other=0.0)
            sgz = tl.load(SP_g_ptr + 2 * N + n, m_hit, other=0.0)
            if SP_MODE == 1:
                ssc = tl.load(SP_sc_ptr + n, m_hit, other=1.0)
                sgx = sgx * ssc; sgy = sgy * ssc; sgz = sgz * ssc
            fx = tl.where(ma, fx + sgx, tl.where(mb, fx - sgx, fx))
            fy = tl.where(ma, fy + sgy, tl.where(mb, fy - sgy, fy))
            fz = tl.where(ma, fz + sgz, tl.where(mb, fz - sgz, fz))

    wbase = s * 6 * N + n
    tl.store(W_sbh + wbase + 0 * N, fx, ok)
    tl.store(W_sbh + wbase + 1 * N, fy, ok)
    tl.store(W_sbh + wbase + 2 * N, fz, ok)
    tl.store(W_sbh + wbase + 3 * N, sy * fz - sz * fy, ok)
    tl.store(W_sbh + wbase + 4 * N, sz * fx - sx * fz, ok)
    tl.store(W_sbh + wbase + 5 * N, sx * fy - sy * fx, ok)


@triton.jit
def _aos_sphere_wrench_kernel(SPH, G_SPH, W_out, N, NS: tl.constexpr, TILE_S: tl.constexpr):
    # Fallback AoS wrench for external callers passing AoS grad_spheres (tiled for arbitrary NS!)
    c = tl.arange(0, 4)
    si0 = tl.arange(0, TILE_S)
    for n in range(tl.program_id(0), N, tl.num_programs(0)):
        base = n * 6 * NS
        for s0 in range(0, NS, TILE_S):
            si = s0 + si0
            ms = si < NS
            m2 = ms[:, None]
            s_tile = tl.trans(tl.load(SPH + (n * NS + si[:, None]) * 4 + c[None, :], m2, other=0.0))
            g_tile = tl.trans(tl.load(G_SPH + (n * NS + si[:, None]) * 4 + c[None, :], m2, other=0.0))
            s_flat = tl.reshape(s_tile, (4 * TILE_S,))
            g_flat = tl.reshape(g_tile, (4 * TILE_S,))
            sx = tl.gather(s_flat, 0 * TILE_S + si0, 0)
            sy = tl.gather(s_flat, 1 * TILE_S + si0, 0)
            sz = tl.gather(s_flat, 2 * TILE_S + si0, 0)
            fx = tl.gather(g_flat, 0 * TILE_S + si0, 0)
            fy = tl.gather(g_flat, 1 * TILE_S + si0, 0)
            fz = tl.gather(g_flat, 2 * TILE_S + si0, 0)
            tl.store(W_out + base + 0 * NS + si, fx, ms)
            tl.store(W_out + base + 1 * NS + si, fy, ms)
            tl.store(W_out + base + 2 * NS + si, fz, ms)
            tl.store(W_out + base + 3 * NS + si, sy * fz - sz * fy, ms)
            tl.store(W_out + base + 4 * NS + si, sz * fx - sx * fz, ms)
            tl.store(W_out + base + 5 * NS + si, sx * fy - sy * fx, ms)


@triton.jit
def _grad_pose_aos_to_soa_kernel(G_TPOS, G_TQUAT, VP_soa, VQ_soa, N, T: tl.constexpr, HAS_P: tl.constexpr, HAS_Q: tl.constexpr, BN: tl.constexpr):
    t = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    c = tl.arange(0, 4)
    if HAS_P:
        gp = tl.load(G_TPOS + (n[:, None] * T + t) * 3 + c[None, :], (n[:, None] < N) & (c[None, :] < 3), other=0.0)
        tl.store(VP_soa + (t * 3 + c[:, None]) * N + n[None, :], tl.trans(gp), (c[:, None] < 3) & (n[None, :] < N))
    if HAS_Q:
        gq = tl.load(G_TQUAT + (n[:, None] * T + t) * 4 + c[None, :], (n[:, None] < N), other=0.0)
        tl.store(VQ_soa + (t * 4 + c[:, None]) * N + n[None, :], tl.trans(gq), (n[None, :] < N))


@triton.jit
def _finish_vjp_soa_kernel(
    T_soa, POSE_soa, VP_soa, VQ_soa, RED_soa,
    JL_ptr, JCOL_ptr, JMLT_ptr, JREV_ptr, TMASK_ptr,
    G_soa,
    N, L: tl.constexpr, DOF: tl.constexpr, T: tl.constexpr,
    HAS_SPH: tl.constexpr, HAS_P: tl.constexpr, HAS_Q: tl.constexpr,
    BN: tl.constexpr,
    QUAT_CROSS_SIGN: tl.constexpr = 1.0,
):
    # T_soa is [3, L, 4, N] -> index ((row * L + lk) * 4 + col) * N + n
    j = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    ok = n < N

    lk = tl.load(JL_ptr + j)
    col = tl.load(JCOL_ptr + j)
    mlt = tl.load(JMLT_ptr + j)
    is_rev = tl.load(JREV_ptr + j)

    l4 = L * 4
    ax = tl.load(T_soa + (0 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    ay = tl.load(T_soa + (1 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    az = tl.load(T_soa + (2 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    ox = tl.load(T_soa + (0 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)
    oy = tl.load(T_soa + (1 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)
    oz = tl.load(T_soa + (2 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)

    z0 = tl.zeros((BN,), dtype=tl.float32)
    if HAS_SPH:
        fx = tl.load(RED_soa + (j * 6 + 0) * N + n, ok, other=0.0)
        fy = tl.load(RED_soa + (j * 6 + 1) * N + n, ok, other=0.0)
        fz = tl.load(RED_soa + (j * 6 + 2) * N + n, ok, other=0.0)
        mx = tl.load(RED_soa + (j * 6 + 3) * N + n, ok, other=0.0)
        my = tl.load(RED_soa + (j * 6 + 4) * N + n, ok, other=0.0)
        mz = tl.load(RED_soa + (j * 6 + 5) * N + n, ok, other=0.0)
    else:
        fx = z0; fy = z0; fz = z0; mx = z0; my = z0; mz = z0

    wx = z0; wy = z0; wz = z0
    for ti in range(0, T):
        w_t = tl.load(TMASK_ptr + ti * DOF + j)
        if HAS_P:
            px = tl.load(POSE_soa + (ti * 7 + 0) * N + n, ok, other=0.0)
            py = tl.load(POSE_soa + (ti * 7 + 1) * N + n, ok, other=0.0)
            pz = tl.load(POSE_soa + (ti * 7 + 2) * N + n, ok, other=0.0)
            vx = w_t * tl.load(VP_soa + (ti * 3 + 0) * N + n, ok, other=0.0)
            vy = w_t * tl.load(VP_soa + (ti * 3 + 1) * N + n, ok, other=0.0)
            vz = w_t * tl.load(VP_soa + (ti * 3 + 2) * N + n, ok, other=0.0)
            fx = fx + vx; fy = fy + vy; fz = fz + vz
            mx = mx + (py * vz - pz * vy)
            my = my + (pz * vx - px * vz)
            mz = mz + (px * vy - py * vx)
        if HAS_Q:
            qw = tl.load(POSE_soa + (ti * 7 + 3) * N + n, ok, other=1.0)
            qx = tl.load(POSE_soa + (ti * 7 + 4) * N + n, ok, other=0.0)
            qy = tl.load(POSE_soa + (ti * 7 + 5) * N + n, ok, other=0.0)
            qz = tl.load(POSE_soa + (ti * 7 + 6) * N + n, ok, other=0.0)
            gw = tl.load(VQ_soa + (ti * 4 + 0) * N + n, ok, other=0.0)
            gx = tl.load(VQ_soa + (ti * 4 + 1) * N + n, ok, other=0.0)
            gy = tl.load(VQ_soa + (ti * 4 + 2) * N + n, ok, other=0.0)
            gz = tl.load(VQ_soa + (ti * 4 + 3) * N + n, ok, other=0.0)
            # v0.9.0 autograd: +cross(qv, gv); v0.8.0 legacy_quaternion_output: -cross(qv, gv)
            wx = wx + w_t * 0.5 * (qw * gx - gw * qx + QUAT_CROSS_SIGN * (qy * gz - qz * gy))
            wy = wy + w_t * 0.5 * (qw * gy - gw * qy + QUAT_CROSS_SIGN * (qz * gx - qx * gz))
            wz = wz + w_t * 0.5 * (qw * gz - gw * qz + QUAT_CROSS_SIGN * (qx * gy - qy * gx))

    rev_g = ax * (mx + wx - (oy * fz - oz * fy)) + ay * (my + wy - (oz * fx - ox * fz)) + az * (mz + wz - (ox * fy - oy * fx))
    pri_g = ax * fx + ay * fy + az * fz
    wr = tl.where(is_rev > 0, 1.0, 0.0)
    g = wr * rev_g + (1.0 - wr) * pri_g
    tl.store(G_soa + j * N + n, g, ok)



@triton.jit
def _transpose2d_grid_kernel(X, Y, R, C, BR: tl.constexpr, BC: tl.constexpr):
    """2D-grid coalesced transpose X[R, C] -> Y[C, R] (saturates all 40 AICores!)."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (r[:, None] < R) & (c[None, :] < C)
    x = tl.load(X + r[:, None] * C + c[None, :], mask=m, other=0.0)
    tl.store(Y + c[:, None] * R + r[None, :], tl.trans(x), mask=tl.trans(m))


@triton.jit
def _fk_jac_soa_fused_t_kernel(
    T_soa, POSE_soa, JL_ptr, JCOL_ptr, JMLT_ptr, JREV_ptr, TMASK_ptr,
    JAC_soa,
    N, L: tl.constexpr, DOF: tl.constexpr, T: tl.constexpr, BN: tl.constexpr,
):
    """Pillar 5A: Fused-tool Jacobian kernel (grid=(cdiv(N, BN), DOF)).
    Reads T_soa (ax,ay,az,ox,oy,oz) ONCE per DoF instead of T times, and cuts grid blocks by 16x-32x!"""
    j = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    ok = n < N

    lk = tl.load(JL_ptr + j)
    col = tl.load(JCOL_ptr + j)
    mlt = tl.load(JMLT_ptr + j)
    is_rev = tl.load(JREV_ptr + j)
    wr = tl.where(is_rev > 0, 1.0, 0.0)
    wp = 1.0 - wr

    l4 = L * 4
    ax = tl.load(T_soa + (0 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    ay = tl.load(T_soa + (1 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    az = tl.load(T_soa + (2 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    ox = tl.load(T_soa + (0 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)
    oy = tl.load(T_soa + (1 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)
    oz = tl.load(T_soa + (2 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)

    for t in range(0, T):
        w_t = tl.load(TMASK_ptr + t * DOF + j)
        tpx = tl.load(POSE_soa + (t * 7 + 0) * N + n, ok, other=0.0)
        tpy = tl.load(POSE_soa + (t * 7 + 1) * N + n, ok, other=0.0)
        tpz = tl.load(POSE_soa + (t * 7 + 2) * N + n, ok, other=0.0)
        rx = tpx - ox; ry = tpy - oy; rz = tpz - oz
        base = t * 6 * DOF
        tl.store(JAC_soa + ((base + 0 * DOF + j) * N) + n, w_t * (wr * (ay * rz - az * ry) + wp * ax), ok)
        tl.store(JAC_soa + ((base + 1 * DOF + j) * N) + n, w_t * (wr * (az * rx - ax * rz) + wp * ay), ok)
        tl.store(JAC_soa + ((base + 2 * DOF + j) * N) + n, w_t * (wr * (ax * ry - ay * rx) + wp * az), ok)
        tl.store(JAC_soa + ((base + 3 * DOF + j) * N) + n, w_t * (wr * ax), ok)
        tl.store(JAC_soa + ((base + 4 * DOF + j) * N) + n, w_t * (wr * ay), ok)
        tl.store(JAC_soa + ((base + 5 * DOF + j) * N) + n, w_t * (wr * az), ok)


@triton.jit
def _fk_jac_soa_kernel(
    T_soa, POSE_soa, JL_ptr, JCOL_ptr, JMLT_ptr, JREV_ptr, TMASK_ptr,
    JAC_soa,
    N, L: tl.constexpr, DOF: tl.constexpr, T: tl.constexpr, BN: tl.constexpr,
):
    j = tl.program_id(1)
    t = tl.program_id(2)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    ok = n < N

    w_t = tl.load(TMASK_ptr + t * DOF + j)
    lk = tl.load(JL_ptr + j)
    col = tl.load(JCOL_ptr + j)
    mlt = tl.load(JMLT_ptr + j)
    is_rev = tl.load(JREV_ptr + j)

    l4 = L * 4
    ax = tl.load(T_soa + (0 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    ay = tl.load(T_soa + (1 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    az = tl.load(T_soa + (2 * l4 + lk * 4 + col) * N + n, ok, other=0.0) * mlt
    ox = tl.load(T_soa + (0 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)
    oy = tl.load(T_soa + (1 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)
    oz = tl.load(T_soa + (2 * l4 + lk * 4 + 3) * N + n, ok, other=0.0)

    tpx = tl.load(POSE_soa + (t * 7 + 0) * N + n, ok, other=0.0)
    tpy = tl.load(POSE_soa + (t * 7 + 1) * N + n, ok, other=0.0)
    tpz = tl.load(POSE_soa + (t * 7 + 2) * N + n, ok, other=0.0)

    rx = tpx - ox; ry = tpy - oy; rz = tpz - oz
    wr = tl.where(is_rev > 0, 1.0, 0.0)
    wp = 1.0 - wr

    base = t * 6 * DOF
    tl.store(JAC_soa + ((base + 0 * DOF + j) * N) + n, w_t * (wr * (ay * rz - az * ry) + wp * ax), ok)
    tl.store(JAC_soa + ((base + 1 * DOF + j) * N) + n, w_t * (wr * (az * rx - ax * rz) + wp * ay), ok)
    tl.store(JAC_soa + ((base + 2 * DOF + j) * N) + n, w_t * (wr * (ax * ry - ay * rx) + wp * az), ok)
    tl.store(JAC_soa + ((base + 3 * DOF + j) * N) + n, w_t * (wr * ax), ok)
    tl.store(JAC_soa + ((base + 4 * DOF + j) * N) + n, w_t * (wr * ay), ok)
    tl.store(JAC_soa + ((base + 5 * DOF + j) * N) + n, w_t * (wr * az), ok)


def _emit_where_pack8(emit, prefix, exprs):
    """Build exact-order [8, BLOCK] SoA tile from <=8 [BLOCK] vectors using a balanced binary tl.where tree."""
    padded = list(exprs) + ["zero"] * (8 - len(exprs))
    e = [f"({x})[None, :]" for x in padded]
    nm = f"{prefix}_w8"
    emit(
        f"{nm} = tl.where(r8 < 4, "
        f"tl.where(r8 < 2, tl.where(r8 == 0, {e[0]}, {e[1]}), tl.where(r8 == 2, {e[2]}, {e[3]})), "
        f"tl.where(r8 < 6, tl.where(r8 == 4, {e[4]}, {e[5]}), tl.where(r8 == 6, {e[6]}, {e[7]})))"
    )
    return nm


def _make_static_v2_fk_chain(parents, kinds, joints, fixed_np, offset_np, tool_links):
    """Wave 3C Packed-MTE3 Constant-Folded SoA FK chain:
    - Packs all 12*L T_soa [3, 4*L, N] outputs into 2D [8, BLOCK] MTE3 bursts (8x fewer MTE3 cmds,
      3x faster than 156x 1D stores, zero tl.join compiler bugs!).
    - Packs POSE_soa [7*T, N] into 1 [8, BLOCK] MTE3 burst per tool!
    - Skips T_soa stores completely when NEED_T=False (tool-only IK)!
    """
    n_links = len(parents)
    lines = [
        "import triton",
        "import triton.language as tl",
        "@triton.jit",
        "def kernel(Q_soa, T_soa, POSE_soa, N, NEED_T: tl.constexpr, BLOCK: tl.constexpr):",
        "    b = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
        "    valid = b < N",
        "    zero = tl.full((BLOCK,), 0.0, tl.float32)",
        "    r8 = tl.arange(0, 8)[:, None]",
        "    m_b2 = valid[None, :]",
    ]

    def emit(s):
        lines.append("    " + s)

    def term(coef, var):
        if abs(coef) < 1e-12:
            return None
        if abs(coef - 1.0) < 1e-7:
            return var
        if abs(coef + 1.0) < 1e-7:
            return "(-" + var + ")"
        return f"({float(coef)!r}*{var})"

    for i in range(n_links):
        p = int(parents[i])
        knd = int(kinds[i])
        jnt = int(joints[i])
        f = fixed_np[i]
        for row in range(3):
            for col in range(4):
                if i == 0:
                    v = float(f[row, col])
                    expr = "zero" if abs(v) < 1e-12 else f"(zero+{v!r})"
                else:
                    terms = [term(float(f[k, col]), f"r{p}_{row}{k}") for k in range(3)]
                    if col == 3:
                        terms.append(f"r{p}_{row}3")
                    expr = "+".join(t for t in terms if t is not None) or "zero"
                emit(f"a{i}_{row}{col} = {expr}")

        has_j = (knd >= 0 and jnt >= 0)
        if has_j:
            mlt = float(offset_np[i, 0])
            off = float(offset_np[i, 1])
            q_expr = f"tl.load(Q_soa + {jnt} * N + b, valid, other=0.0)"
            if abs(mlt - 1.0) > 1e-7:
                q_expr = f"({q_expr} * {mlt!r})"
            if abs(off) > 1e-12:
                q_expr = f"({q_expr} + {off!r})"
            emit(f"ang{i} = {q_expr}")
            if knd >= 3:
                emit(f"c{i} = tl.cos(ang{i}); s{i} = tl.sin(ang{i})")

        for row in range(3):
            for col in range(4):
                if not has_j:
                    expr = f"a{i}_{row}{col}"
                elif knd < 3:
                    expr = f"a{i}_{row}3 + ang{i} * a{i}_{row}{knd}" if col == 3 else f"a{i}_{row}{col}"
                elif knd == 3:
                    if col == 1:
                        expr = f"a{i}_{row}1 * c{i} + a{i}_{row}2 * s{i}"
                    elif col == 2:
                        expr = f"a{i}_{row}2 * c{i} - a{i}_{row}1 * s{i}"
                    else:
                        expr = f"a{i}_{row}{col}"
                elif knd == 4:
                    if col == 0:
                        expr = f"a{i}_{row}0 * c{i} - a{i}_{row}2 * s{i}"
                    elif col == 2:
                        expr = f"a{i}_{row}0 * s{i} + a{i}_{row}2 * c{i}"
                    else:
                        expr = f"a{i}_{row}{col}"
                elif knd == 5:
                    if col == 0:
                        expr = f"a{i}_{row}0 * c{i} + a{i}_{row}1 * s{i}"
                    elif col == 1:
                        expr = f"a{i}_{row}1 * c{i} - a{i}_{row}0 * s{i}"
                    else:
                        expr = f"a{i}_{row}{col}"
                else:
                    raise NotImplementedError(f"Unsupported joint kind {knd}")
                emit(f"r{i}_{row}{col} = {expr}")

    # Packed 2D [8, BLOCK] MTE3 stores for T_soa [3, L, 4, N] (12*L floats -> ceil(12*L/8) bursts!)
    emit("if NEED_T:")
    t_exprs = [f"r{i}_{row}{col}" for row in range(3) for i in range(n_links) for col in range(4)]
    n_t = len(t_exprs)
    for g0 in range(0, n_t, 8):
        grp = t_exprs[g0 : g0 + 8]
        def emit_t(s):
            lines.append("        " + s)
        tnm = _emit_where_pack8(emit_t, f"ts_{g0}", grp)
        if len(grp) == 8:
            emit_t(f"tl.store(T_soa + ({g0} + r8) * N + b[None, :], {tnm}, mask=m_b2)")
        else:
            emit_t(f"tl.store(T_soa + ({g0} + r8) * N + b[None, :], {tnm}, mask=(r8 < {len(grp)}) & m_b2)")

    # Packed POSE_soa [7*T, N] via 1 [8, BLOCK] 2D burst per tool!
    for slot, link in enumerate(tool_links):
        lk = int(link)
        for row in range(3):
            for col in range(3):
                emit(f"m{row}{col} = r{lk}_{row}{col}")
        emit("bx = (m22 < 0.0) & (m00 > m11); by = (m22 < 0.0) & (~bx); bz = (m22 >= 0.0) & (m00 < -m11)")
        emit("nv = tl.where(bx, 1.0 + m00 - m11 - m22, tl.where(by, 1.0 - m00 + m11 - m22, tl.where(bz, 1.0 - m00 - m11 + m22, 1.0 + m00 + m11 + m22)))")
        emit("qw = tl.where(bx, m21 - m12, tl.where(by, m02 - m20, tl.where(bz, m10 - m01, nv)))")
        emit("qx = tl.where(bx, nv, tl.where(by, m01 + m10, tl.where(bz, m02 + m20, m21 - m12)))")
        emit("qy = tl.where(bx, m01 + m10, tl.where(by, nv, tl.where(bz, m12 + m21, m02 - m20)))")
        emit("qz = tl.where(bx, m02 + m20, tl.where(by, m12 + m21, tl.where(bz, nv, m10 - m01)))")
        emit("sc = tl.rsqrt(tl.maximum(qw * qw + qx * qx + qy * qy + qz * qz, 1e-24)) * tl.where(qw < 0.0, -1.0, 1.0)")
        p_tile = _emit_where_pack8(
            emit, f"ps_{slot}",
            [f"r{lk}_03", f"r{lk}_13", f"r{lk}_23", "qw * sc", "qx * sc", "qy * sc", "qz * sc"],
        )
        emit(f"tl.store(POSE_soa + ({slot * 7} + r8) * N + b[None, :], {p_tile}, mask=(r8 < 7) & m_b2)")

    source = "\n".join(lines) + "\n"
    key = hashlib.sha256(source.encode()).hexdigest()[:20]
    cache_root = Path(os.environ.get("TRITON_CACHE_DIR", "/tmp/triton-cache")) / "codegen"
    cache_root.mkdir(parents=True, exist_ok=True)
    fpath = cache_root / f"v2_fk_w3c8_{key}.py"
    if not fpath.exists():
        fpath.write_text(source)
    mod_name = f"triton_v2_static_fk_w3c8_{key}"
    if mod_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(mod_name, fpath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[mod_name].kernel


def _topological_order(parents):
    n = len(parents)
    if all(int(parents[i]) < i for i in range(1, n)):
        return list(range(n))
    children = [[] for _ in range(n)]
    indeg = [0] * n
    for i in range(n):
        p = int(parents[i])
        if i != 0 and 0 <= p < n and p != i:
            children[p].append(i)
            indeg[i] = 1
    order = []
    ready = [i for i in range(n) if indeg[i] == 0]
    while ready:
        u = ready.pop(0)
        order.append(u)
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
    if len(order) != n:
        return None
    return order


def _make_chunked_v2_fk_chains(parents, kinds, joints, fixed_np, offset_np, tool_links, chunk_size=14):
    """Universal Constant-Folded Chunked SoA FK for ANY robot tree (arbitrary n_links, n_dof, n_tools).

    - n_links <= 16 & topological: delegates to _make_static_v2_fk_chain (1 kernel, bit-identical on Franka!).
    - n_links > 16 (e.g., Unitree G1 42 links / 35-49 DOF, Quad-UR10e 44 links): splits topological order
      into <=14-link constant-folded sub-tree kernels. Each chunk loads ONLY its unique external parent
      links from T_soa (written by earlier chunk kernels -> 100% immune to Ascend MTE3->MTE2 GM RAW
      hazard!), computes all links in SSA registers with constant folding, writes T_soa in packed MTE3
      bursts (or boundary-only links when NEED_T=False), and emits tool poses directly from registers!
    """
    n_links = len(parents)
    topo = _topological_order(parents)
    if topo is None:
        return None
    if n_links <= 16 and topo == list(range(n_links)):
        return [_make_static_v2_fk_chain(parents, kinds, joints, fixed_np, offset_np, tool_links)]

    chunks = [topo[i : i + chunk_size] for i in range(0, n_links, chunk_size)]
    chunk_of = {}
    for ci, ch in enumerate(chunks):
        for lk in ch:
            chunk_of[lk] = ci

    needed_by_later = [set() for _ in range(len(chunks))]
    for ci, ch in enumerate(chunks):
        for lk in ch:
            if lk != 0:
                p = int(parents[lk])
                pc = chunk_of[p]
                if pc < ci:
                    needed_by_later[pc].add(p)

    tool_slots_by_link = {}
    for slot, tlk in enumerate(tool_links):
        tool_slots_by_link.setdefault(int(tlk), []).append(slot)

    kernels = []
    for ci, ch in enumerate(chunks):
        ch_set = set(ch)
        ext_parents = sorted({int(parents[lk]) for lk in ch if lk != 0 and int(parents[lk]) not in ch_set})
        boundary_out = sorted(lk for lk in ch if lk in needed_by_later[ci])

        lines = [
            "import triton",
            "import triton.language as tl",
            "@triton.jit",
            "def kernel(Q_soa, T_soa, POSE_soa, N, NEED_T: tl.constexpr, BLOCK: tl.constexpr):",
            "    b = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
            "    valid = b < N",
            "    zero = tl.full((BLOCK,), 0.0, tl.float32)",
            "    r8 = tl.arange(0, 8)[:, None]",
            "    m_b2 = valid[None, :]",
        ]

        def emit(s):
            lines.append("    " + s)

        def term(coef, var):
            if abs(coef) < 1e-12:
                return None
            if abs(coef - 1.0) < 1e-7:
                return var
            if abs(coef + 1.0) < 1e-7:
                return "(-" + var + ")"
            return f"({float(coef)!r}*{var})"

        # Load unique external parents from T_soa [3, L, 4, N] (written by prior chunk kernel -> ZERO RAW!)
        for p in ext_parents:
            for row in range(3):
                for col in range(4):
                    idx_t = (row * n_links + p) * 4 + col
                    emit(f"r{p}_{row}{col} = tl.load(T_soa + {idx_t} * N + b, valid, other=0.0)")

        for i in ch:
            p = int(parents[i])
            knd = int(kinds[i])
            jnt = int(joints[i])
            f = fixed_np[i]
            for row in range(3):
                for col in range(4):
                    if i == 0:
                        v = float(f[row, col])
                        expr = "zero" if abs(v) < 1e-12 else f"(zero+{v!r})"
                    else:
                        terms = [term(float(f[k, col]), f"r{p}_{row}{k}") for k in range(3)]
                        if col == 3:
                            terms.append(f"r{p}_{row}3")
                        expr = "+".join(t for t in terms if t is not None) or "zero"
                    emit(f"a{i}_{row}{col} = {expr}")

            has_j = (knd >= 0 and jnt >= 0)
            if has_j:
                mlt = float(offset_np[i, 0])
                off = float(offset_np[i, 1])
                q_expr = f"tl.load(Q_soa + {jnt} * N + b, valid, other=0.0)"
                if abs(mlt - 1.0) > 1e-7:
                    q_expr = f"({q_expr} * {mlt!r})"
                if abs(off) > 1e-12:
                    q_expr = f"({q_expr} + {off!r})"
                emit(f"ang{i} = {q_expr}")
                if knd >= 3:
                    emit(f"c{i} = tl.cos(ang{i}); s{i} = tl.sin(ang{i})")

            for row in range(3):
                for col in range(4):
                    if not has_j:
                        expr = f"a{i}_{row}{col}"
                    elif knd < 3:
                        expr = f"a{i}_{row}3 + ang{i} * a{i}_{row}{knd}" if col == 3 else f"a{i}_{row}{col}"
                    elif knd == 3:
                        if col == 1:
                            expr = f"a{i}_{row}1 * c{i} + a{i}_{row}2 * s{i}"
                        elif col == 2:
                            expr = f"a{i}_{row}2 * c{i} - a{i}_{row}1 * s{i}"
                        else:
                            expr = f"a{i}_{row}{col}"
                    elif knd == 4:
                        if col == 0:
                            expr = f"a{i}_{row}0 * c{i} - a{i}_{row}2 * s{i}"
                        elif col == 2:
                            expr = f"a{i}_{row}0 * s{i} + a{i}_{row}2 * c{i}"
                        else:
                            expr = f"a{i}_{row}{col}"
                    elif knd == 5:
                        if col == 0:
                            expr = f"a{i}_{row}0 * c{i} + a{i}_{row}1 * s{i}"
                        elif col == 1:
                            expr = f"a{i}_{row}1 * c{i} - a{i}_{row}0 * s{i}"
                        else:
                            expr = f"a{i}_{row}{col}"
                    else:
                        raise NotImplementedError(f"Unsupported joint kind {knd}")
                    emit(f"r{i}_{row}{col} = {expr}")

        def emit_link_stores(link_list, indent, tag):
            if not link_list:
                return
            is_contig = (link_list == list(range(link_list[0], link_list[0] + len(link_list))))
            if is_contig:
                c0 = link_list[0]
                for row in range(3):
                    exprs = [f"r{lk}_{row}{col}" for lk in link_list for col in range(4)]
                    base_idx = (row * n_links + c0) * 4
                    for g0 in range(0, len(exprs), 8):
                        grp = exprs[g0 : g0 + 8]
                        tnm = _emit_where_pack8(lambda s: lines.append(indent + s), f"{tag}_r{row}_{g0}", grp)
                        if len(grp) == 8:
                            lines.append(indent + f"tl.store(T_soa + ({base_idx + g0} + r8) * N + b[None, :], {tnm}, mask=m_b2)")
                        else:
                            lines.append(indent + f"tl.store(T_soa + ({base_idx + g0} + r8) * N + b[None, :], {tnm}, mask=(r8 < {len(grp)}) & m_b2)")
            else:
                for lk in link_list:
                    for row in range(3):
                        base_idx = (row * n_links + lk) * 4
                        grp = [f"r{lk}_{row}{col}" for col in range(4)]
                        tnm = _emit_where_pack8(lambda s: lines.append(indent + s), f"{tag}_l{lk}_r{row}", grp)
                        lines.append(indent + f"tl.store(T_soa + ({base_idx} + r8) * N + b[None, :], {tnm}, mask=(r8 < 4) & m_b2)")

        emit("if NEED_T:")
        emit_link_stores(ch, "        ", f"tc{ci}")
        if boundary_out:
            emit("else:")
            emit_link_stores(boundary_out, "        ", f"bc{ci}")

        # Emit tool poses for any tools owned by this chunk directly from SSA registers!
        for lk in ch:
            for slot in tool_slots_by_link.get(lk, ()):
                for row in range(3):
                    for col in range(3):
                        emit(f"m{row}{col} = r{lk}_{row}{col}")
                emit("bx = (m22 < 0.0) & (m00 > m11); by = (m22 < 0.0) & (~bx); bz = (m22 >= 0.0) & (m00 < -m11)")
                emit("nv = tl.where(bx, 1.0 + m00 - m11 - m22, tl.where(by, 1.0 - m00 + m11 - m22, tl.where(bz, 1.0 - m00 - m11 + m22, 1.0 + m00 + m11 + m22)))")
                emit("qw = tl.where(bx, m21 - m12, tl.where(by, m02 - m20, tl.where(bz, m10 - m01, nv)))")
                emit("qx = tl.where(bx, nv, tl.where(by, m01 + m10, tl.where(bz, m02 + m20, m21 - m12)))")
                emit("qy = tl.where(bx, m01 + m10, tl.where(by, nv, tl.where(bz, m12 + m21, m02 - m20)))")
                emit("qz = tl.where(bx, m02 + m20, tl.where(by, m12 + m21, tl.where(bz, nv, m10 - m01)))")
                emit("sc = tl.rsqrt(tl.maximum(qw * qw + qx * qx + qy * qy + qz * qz, 1e-24)) * tl.where(qw < 0.0, -1.0, 1.0)")
                p_tile = _emit_where_pack8(
                    emit, f"ps_{slot}",
                    [f"r{lk}_03", f"r{lk}_13", f"r{lk}_23", "qw * sc", "qx * sc", "qy * sc", "qz * sc"],
                )
                emit(f"tl.store(POSE_soa + ({slot * 7} + r8) * N + b[None, :], {p_tile}, mask=(r8 < 7) & m_b2)")

        source = "\n".join(lines) + "\n"
        key = hashlib.sha256(source.encode()).hexdigest()[:20]
        cache_root = Path(os.environ.get("TRITON_CACHE_DIR", "/tmp/triton-cache")) / "codegen"
        cache_root.mkdir(parents=True, exist_ok=True)
        fpath = cache_root / f"v2_fk_chk_{ci}_{key}.py"
        if not fpath.exists():
            fpath.write_text(source)
        mod_name = f"triton_v2_chunk_fk_{ci}_{key}"
        if mod_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(mod_name, fpath)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
        kernels.append(sys.modules[mod_name].kernel)
    return kernels


class _TritonFKFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, owner, compute_jacobian, compute_spheres, compute_com, save_bwd, pack_box, bspline_pack):
        b, h, dof = q.shape
        n = b * h
        save_bwd = bool(save_bwd)
        bufs = owner._get_buffers(b, h, compute_jacobian, save_bwd)
        (
            q_soa, t_soa, pose_soa, sph_xyz_sbh, sph, tpos, tquat, com, jac, jac_soa,
            wrench_sbh, wrench_aos, red_aos, red_soa, vp_soa, vq_soa, gq_soa, gq_buf,
        ) = bufs

        bn = 32 if n <= 2560 else 64
        if bspline_pack is not None and bspline_pack["p"].shape == (dof, n):
            q_soa_in = bspline_pack["p"]
        else:
            dof_k = min(triton.next_power_of_2(max(dof, 4)), 64)
            _transpose2d_kernel[(triton.cdiv(n, bn),)](q.reshape(n, dof).contiguous(), q_soa, n, C=dof, BR=bn, BC=dof_k)
            q_soa_in = q_soa

        need_t = bool((compute_spheres and owner.n_spheres > 0) or compute_com or save_bwd or compute_jacobian)
        used_ac_fk = False
        ac_fk_meta = getattr(owner, "_ac_fk_meta", None)
        if ac_fk_meta is not None and q_soa_in.device.type == "npu":
            try:
                from ascend_motion.native_cann import (
                    launch_g1_fk_forward_soa_ac,
                    should_use_native_cann,
                    should_use_native_cann_fallback_only,
                )

                if (
                    (owner.n_links >= 17 and should_use_native_cann())
                    or should_use_native_cann_fallback_only()
                ):
                    p_t, k_t, j_t, fm_t, off_t, tl_t, d_i32, d_f32 = ac_fk_meta
                    used_ac_fk = launch_g1_fk_forward_soa_ac(
                        q_soa_in, p_t, k_t, j_t, fm_t, off_t, tl_t,
                        d_i32, d_f32, t_soa, pose_soa, sph_xyz_sbh,
                        write_t=True, write_sph=False,
                    )
            except (ImportError, RuntimeError, OSError):
                used_ac_fk = False
        if not used_ac_fk:
            if len(owner._chain_kernels) == 1:
                chain_bn = 128 if n >= 512 else (64 if n >= 256 else 32)
            else:
                chain_bn = 64 if n >= 128 else 32
            chain_grid = (triton.cdiv(n, chain_bn),)
            for ck in owner._chain_kernels:
                ck[chain_grid](
                    q_soa_in, t_soa, pose_soa, n,
                    NEED_T=need_t, BLOCK=chain_bn, enable_fp_fusion=True,
                )

        skip_aos_pose = bool(
            save_bwd
            and SKIP_AOS_POSE_ON_GRAD
            and owner.n_tools <= 8
            and not compute_jacobian
        )
        if not skip_aos_pose:
            _pose_soa_to_aos_kernel[(triton.cdiv(n, bn), owner.n_tools)](
                pose_soa, tpos.view(n, owner.n_tools, 3), tquat.view(n, owner.n_tools, 4),
                n, T=owner.n_tools, BN=bn,
            )

        skip_aos_sph = bool(
            (save_bwd and SKIP_AOS_SPHERES_ON_GRAD)
            or ((not save_bwd) and SKIP_AOS_SPHERES_ON_NOGRAD and h >= 64)
        )
        if compute_spheres and owner.n_spheres > 0:
            # 1 single Ascend Cube-Core BMM -> directly Sphere-Major SoA [3, S, N]!
            torch.bmm(owner._sphere_mapping_3, t_soa.view(3, 4 * owner.n_links, n), out=sph_xyz_sbh)
            if not skip_aos_sph:
                p_bn = 32 if n >= 32 else 16
                p_bs = 32 if owner.n_spheres >= 32 else 16
                _pack_spheres_from_sbh_kernel[(triton.cdiv(n, p_bn), triton.cdiv(owner.n_spheres, p_bs))](
                    sph_xyz_sbh, owner._sphere_radii, sph.view(-1),
                    n, NS=owner.n_spheres, BS=p_bs, BN=p_bn,
                )

        if compute_com:
            com_xyz = torch.bmm(owner._com_mapping_3, t_soa.view(3, 4 * owner.n_links, n)).view(3, n).t()
            com_v = com.view(n, 4)
            com_v[:, :3].copy_(com_xyz)
            com_v[:, 3].fill_(owner._total_mass)

        if compute_jacobian:
            j_bn = 256 if n >= 512 else (128 if n >= 128 else (64 if n >= 64 else 32))
            _fk_jac_soa_fused_t_kernel[(triton.cdiv(n, j_bn), owner.n_dof)](
                t_soa, pose_soa,
                owner._jl_i32, owner._jcol_i32, owner._jmlt_f32, owner._jrev_i32, owner._tmask_f32,
                jac_soa, n, L=owner.n_links, DOF=owner.n_dof, T=owner.n_tools, BN=j_bn,
            )
            m_jac = owner.n_tools * 6 * owner.n_dof
            _transpose2d_grid_kernel[(triton.cdiv(m_jac, 32), triton.cdiv(n, 64))](
                jac_soa, jac.view(n, m_jac), m_jac, n, BR=32, BC=64,
            )

        soa_hook = q.new_empty((1,))
        soa_grads = []
        pose_grad_box = {
            "pose_soa": pose_soa,
            "b": b,
            "h": h,
            "n_tools": owner.n_tools,
            "n": n,
            "aos_skipped": skip_aos_pose,
            "tpos": tpos,
            "tquat": tquat,
            "ptrs": None,
        }
        pose_key = (tpos.data_ptr(), tquat.data_ptr())
        if save_bwd:
            _SOA_POSE_BY_PTR[pose_key] = pose_grad_box
        else:
            _SOA_POSE_BY_PTR.pop(pose_key, None)
        pack_box.append((sph_xyz_sbh, owner._sphere_radii, soa_grads, soa_hook, skip_aos_sph, pose_grad_box))

        ctx.set_materialize_grads(False)
        ctx.owner = owner
        ctx.n = n
        ctx.soa_grads = soa_grads
        ctx.bspline_pack = bspline_pack
        ctx.pose_grad_box = pose_grad_box
        ctx.save_for_backward(
            t_soa, pose_soa, sph, sph_xyz_sbh, wrench_sbh, wrench_aos,
            red_aos, red_soa, vp_soa, vq_soa, gq_soa, gq_buf,
        )
        return tpos, tquat, sph, com, jac, soa_hook

    @staticmethod
    def backward(ctx, g_tpos, g_tquat, g_sph, g_com, g_jac, g_hook):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        (
            t_soa, pose_soa, sph, sph_xyz_sbh, wrench_sbh, wrench_aos,
            red_aos, red_soa, vp_soa, vq_soa, gq_soa, gq_buf,
        ) = ctx.saved_tensors
        owner = ctx.owner
        n = ctx.n
        bn = 32 if n <= 2560 else 64
        has_p = g_tpos is not None
        has_q = g_tquat is not None
        soa_grads = ctx.soa_grads
        has_soa_s = (len(soa_grads) > 0) and owner.n_spheres > 0
        has_aos_s = (g_sph is not None) and owner.n_spheres > 0
        has_s = has_soa_s or has_aos_s
        dummy = gq_soa

        if has_soa_s:
            dense_g = [e for e in soa_grads if e[2] < 10]
            sparse_g = [e for e in soa_grads if e[2] >= 10]
            has_g0 = len(dense_g) >= 1
            if has_g0:
                g0, sc0, m0 = dense_g[0]
            else:
                g0, sc0, m0 = sph_xyz_sbh, dummy, 0
            if len(dense_g) >= 2:
                g1, sc1, m1 = dense_g[1]
                has_g1 = True
            else:
                g1, sc1, m1 = g0, dummy, 0
                has_g1 = False
            has_sp = len(sparse_g) >= 1
            if has_sp:
                (sp_ia, sp_ib, sp_g), sp_sc, sp_m = sparse_g[0]
                sp_mode = sp_m - 10
            else:
                sp_ia, sp_ib, sp_g, sp_sc, sp_mode = owner._jl_i32, owner._jl_i32, dummy, dummy, 0
            w_bn = 512 if n > 256 else (256 if n >= 128 else 64)
            _soa_sphere_wrench_kernel[(owner.n_spheres, triton.cdiv(n, w_bn))](
                sph_xyz_sbh,
                g0, sc0 if m0 else dummy,
                g1, sc1 if m1 else dummy,
                sp_ia, sp_ib, sp_g, sp_sc if sp_mode else dummy,
                wrench_sbh, n, S=owner.n_spheres,
                HAS_G0=has_g0, HAS_G1=has_g1, HAS_SP=has_sp,
                S0_MODE=m0, S1_MODE=m1, SP_MODE=sp_mode, BN=w_bn,
                enable_fp_fusion=True,
            )
            # If >2 dense or >1 sparse SoA consumers ever pushed gradients, accumulate extras cleanly
            for extra_g, extra_sc, extra_m in dense_g[2:]:
                w_tmp = torch.empty_like(wrench_sbh)
                _soa_sphere_wrench_kernel[(owner.n_spheres, triton.cdiv(n, w_bn))](
                    sph_xyz_sbh, extra_g, extra_sc if extra_m else dummy, extra_g, dummy,
                    owner._jl_i32, owner._jl_i32, dummy, dummy,
                    w_tmp, n, S=owner.n_spheres,
                    HAS_G0=True, HAS_G1=False, HAS_SP=False,
                    S0_MODE=extra_m, S1_MODE=0, SP_MODE=0, BN=w_bn,
                    enable_fp_fusion=True,
                )
                wrench_sbh.add_(w_tmp)
            for (e_ia, e_ib, e_g), e_sc, e_m in sparse_g[1:]:
                w_tmp = torch.empty_like(wrench_sbh)
                _soa_sphere_wrench_kernel[(owner.n_spheres, triton.cdiv(n, w_bn))](
                    sph_xyz_sbh, sph_xyz_sbh, dummy, sph_xyz_sbh, dummy,
                    e_ia, e_ib, e_g, e_sc if (e_m - 10) else dummy,
                    w_tmp, n, S=owner.n_spheres,
                    HAS_G0=False, HAS_G1=False, HAS_SP=True,
                    S0_MODE=0, S1_MODE=0, SP_MODE=(e_m - 10), BN=w_bn,
                    enable_fp_fusion=True,
                )
                wrench_sbh.add_(w_tmp)
            # 1 Ascend Cube-Core MM directly into red_soa [DOF, 6, N]! ZERO transpose!
            torch.mm(owner._sphere_mask_t, wrench_sbh.view(owner.n_spheres, 6 * n), out=red_soa.view(owner.n_dof, 6 * n))

        if has_aos_s:
            _aos_sphere_wrench_kernel[(min(n, 40),)](
                sph.view(n, owner.n_spheres, 4),
                g_sph.reshape(n, owner.n_spheres, 4).contiguous(),
                wrench_aos, n, NS=owner.n_spheres, TILE_S=owner._sph_tile,
            )
            torch.mm(wrench_aos.view(n * 6, owner.n_spheres), owner._sphere_mask, out=red_aos.view(n * 6, owner.n_dof))
            if has_soa_s:
                red_soa.add_(red_aos.permute(2, 1, 0))
            else:
                red_soa.copy_(red_aos.permute(2, 1, 0))

        pgb = ctx.pose_grad_box
        ptrs = pgb["ptrs"] if pgb is not None else None
        if (
            ptrs is not None
            and has_p
            and has_q
            and g_tpos.data_ptr() == ptrs[0]
            and g_tquat.data_ptr() == ptrs[1]
        ):
            vp_in = g_tpos.view(owner.n_tools * 3, n)
            vq_in = g_tquat.view(owner.n_tools * 4, n)
        else:
            if has_p or has_q:
                _grad_pose_aos_to_soa_kernel[(triton.cdiv(n, bn), owner.n_tools)](
                    g_tpos.reshape(n, owner.n_tools, 3).contiguous() if has_p else dummy,
                    g_tquat.reshape(n, owner.n_tools, 4).contiguous() if has_q else dummy,
                    vp_soa, vq_soa,
                    n, T=owner.n_tools, HAS_P=has_p, HAS_Q=has_q, BN=bn,
                )
            vp_in = vp_soa
            vq_in = vq_soa

        vjp_bn = 256 if n >= 256 else (128 if n >= 128 else 32)
        _finish_vjp_soa_kernel[(triton.cdiv(n, vjp_bn), owner.n_dof)](
            t_soa, pose_soa, vp_in, vq_in, red_soa,
            owner._jl_i32, owner._jcol_i32, owner._jmlt_f32, owner._jrev_i32, owner._tmask_f32,
            gq_soa,
            n, L=owner.n_links, DOF=owner.n_dof, T=owner.n_tools,
            HAS_SPH=has_s, HAS_P=has_p, HAS_Q=has_q, BN=vjp_bn,
            QUAT_CROSS_SIGN=owner._quat_cross_sign,
            enable_fp_fusion=True,
        )
        bp = ctx.bspline_pack
        if bp is not None and bp["cspace_ptrs"] is not None:
            bp["extra_p"].append(gq_soa)
            return None, None, None, None, None, None, None, None

        dof_k = min(triton.next_power_of_2(max(owner.n_dof, 4)), 64)
        _transpose_soa_to_aos_kernel[(triton.cdiv(n, bn),)](
            gq_soa, gq_buf.view(n, owner.n_dof), n, C=owner.n_dof, BR=bn, BC=dof_k,
        )
        return gq_buf, None, None, None, None, None, None, None


class TritonKinematics:
    """Drop-in Zero-Copy Sphere-Major SoA Triton-Ascend replacement for TorchKinematics on Ascend 910B3."""

    def __init__(self, params, fallback_cls=None, legacy_quat_vjp=False):
        self.params = params
        self._fallback = fallback_cls(params) if fallback_cls is not None else None
        self._quat_cross_sign = -1.0 if legacy_quat_vjp else 1.0
        self.parents = params.link_map.detach().cpu().tolist()
        self.kinds = params.joint_map_type.detach().cpu().tolist()
        self.joints = params.joint_map.detach().cpu().tolist()
        self.tools = params.tool_frame_map.detach().cpu().tolist()
        self.sphere_links = params.link_sphere_idx_map.detach().cpu().tolist()
        self.n_links = len(self.parents)
        self.n_dof = int(params.num_dof)
        self.n_tools = len(self.tools)
        self.n_spheres = int(params.num_spheres)

        joint_link = [-1] * self.n_dof
        joint_col = [0] * self.n_dof
        joint_mlt = [1.0] * self.n_dof
        joint_rev = [1] * self.n_dof
        offset_np = params.joint_offset_map.detach().cpu().numpy().reshape(self.n_links, 2)
        fixed_np = params.fixed_transforms.detach().cpu().numpy().reshape(self.n_links, -1, 4)

        ok = (
            self.params.link_spheres.shape[0] >= 1
            and self.n_dof >= 1
            and self.n_tools >= 1
            and all(k in (-1, 0, 1, 2, 3, 4, 5) for k in self.kinds)
        )
        if ok:
            for lk, (knd, jnt) in enumerate(zip(self.kinds, self.joints)):
                if knd >= 0 and jnt >= 0:
                    if jnt >= self.n_dof or joint_link[jnt] != -1:
                        ok = False
                        break
                    joint_link[jnt] = lk
                    joint_col[jnt] = knd % 3
                    joint_mlt[jnt] = float(offset_np[lk, 0])
                    joint_rev[jnt] = 1 if knd >= 3 else 0
            if any(x < 0 for x in joint_link):
                ok = False

        self._supported = ok
        self._buf_cache = {}
        if not self._supported:
            return

        dev = params.fixed_transforms.device
        chain_kernels = _make_chunked_v2_fk_chains(
            self.parents, self.kinds, self.joints, fixed_np, offset_np, self.tools,
        )
        if chain_kernels is None:
            self._supported = False
            return
        self._chain_kernels = chain_kernels
        self._chain_kernel = chain_kernels[0]
        self._sph_tile = min(triton.next_power_of_2(max(self.n_spheres, 1)), 128)

        topo_anc = _topological_order(self.parents)
        ancestors = [set() for _ in range(self.n_links)]
        for lk in topo_anc:
            p = int(self.parents[lk])
            s = set(ancestors[p]) if lk != 0 and p != lk else set()
            s.add(lk)
            ancestors[lk] = s

        self._spheres_ver = -1
        self._sphere_mapping_3 = None
        self._sphere_radii = None
        smask = torch.zeros((self.n_spheres, self.n_dof), dtype=torch.float32)
        for s_idx, lk in enumerate(self.sphere_links):
            for j in range(self.n_dof):
                if joint_link[j] in ancestors[lk]:
                    smask[s_idx, j] = 1.0
        self._sphere_mask = smask.to(dev).contiguous()
        self._sphere_mask_t = smask.t().to(dev).contiguous()
        self._refresh_sphere_tables()

        mcom = params.link_masses_com.detach().cpu()
        masses = torch.clamp(mcom[:, 3], min=0.0)
        tot_m = float(masses.sum().item())
        self._total_mass = tot_m
        inv_m = 1.0 / max(tot_m, 1e-12)
        cmap = torch.zeros((4 * self.n_links, 1), dtype=torch.float32)
        for lk in range(self.n_links):
            ml = float(masses[lk].item()) * inv_m
            cmap[lk * 4 + 0, 0] = ml * float(mcom[lk, 0].item())
            cmap[lk * 4 + 1, 0] = ml * float(mcom[lk, 1].item())
            cmap[lk * 4 + 2, 0] = ml * float(mcom[lk, 2].item())
            cmap[lk * 4 + 3, 0] = ml
        self._com_mapping_3 = cmap.t().unsqueeze(0).expand(3, -1, -1).contiguous().to(dev)

        tmask = torch.zeros((self.n_tools, self.n_dof), dtype=torch.float32)
        for ti, tlk in enumerate(self.tools):
            for j in range(self.n_dof):
                if joint_link[j] in ancestors[tlk]:
                    tmask[ti, j] = 1.0
        self._tmask_f32 = tmask.to(dev).contiguous()
        self._jl_i32 = torch.tensor(joint_link, device=dev, dtype=torch.int32)
        self._jcol_i32 = torch.tensor(joint_col, device=dev, dtype=torch.int32)
        self._jmlt_f32 = torch.tensor(joint_mlt, device=dev, dtype=torch.float32)
        self._jrev_i32 = torch.tensor(joint_rev, device=dev, dtype=torch.int32)
        is_topo_idx = all(int(self.parents[i]) < i for i in range(1, self.n_links))
        if is_topo_idx and self.n_links <= 80 and self.n_dof <= 64 and dev.type == "npu":
            self._ac_fk_meta = (
                torch.tensor(self.parents, device=dev, dtype=torch.int32).contiguous(),
                torch.tensor(self.kinds, device=dev, dtype=torch.int32).contiguous(),
                torch.tensor(self.joints, device=dev, dtype=torch.int32).contiguous(),
                torch.as_tensor(fixed_np[:, :3, :], device=dev, dtype=torch.float32).reshape(self.n_links, 12).contiguous(),
                torch.as_tensor(offset_np, device=dev, dtype=torch.float32).reshape(self.n_links, 2).contiguous(),
                torch.tensor(self.tools, device=dev, dtype=torch.int32).contiguous(),
                torch.zeros((1,), device=dev, dtype=torch.int32),
                torch.zeros((1, 3), device=dev, dtype=torch.float32),
            )
        else:
            self._ac_fk_meta = None

    def _get_buffers(self, b, h, compute_jacobian, save_bwd):
        key = (b, h, bool(compute_jacobian), bool(save_bwd))
        bufs = self._buf_cache.get(key)
        if bufs is not None:
            return bufs
        dev = self.params.fixed_transforms.device
        n = b * h
        q_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
        t_soa = torch.empty((3, 4 * self.n_links, n), device=dev, dtype=torch.float32)
        pose_soa = torch.empty((self.n_tools * 7, n), device=dev, dtype=torch.float32)
        sph_xyz_sbh = torch.empty((3, self.n_spheres, n), device=dev, dtype=torch.float32)
        sph = torch.zeros((b, h, self.n_spheres, 4), device=dev, dtype=torch.float32)
        tpos = torch.empty((b, h, self.n_tools, 3), device=dev, dtype=torch.float32)
        tquat = torch.empty((b, h, self.n_tools, 4), device=dev, dtype=torch.float32)
        com = torch.zeros((b, h, 4), device=dev, dtype=torch.float32)
        if compute_jacobian:
            jac = torch.empty((b, h, self.n_tools, 6, self.n_dof), device=dev, dtype=torch.float32)
            jac_soa = torch.empty((self.n_tools * 6 * self.n_dof, n), device=dev, dtype=torch.float32)
        else:
            jac = torch.empty(0, device=dev, dtype=torch.float32)
            jac_soa = jac
        if save_bwd:
            wrench_sbh = torch.empty((self.n_spheres, 6, n), device=dev, dtype=torch.float32)
            wrench_aos = torch.empty((n, 6, self.n_spheres), device=dev, dtype=torch.float32)
            red_aos = torch.empty((n, 6, self.n_dof), device=dev, dtype=torch.float32)
            red_soa = torch.empty((self.n_dof, 6, n), device=dev, dtype=torch.float32)
            vp_soa = torch.empty((self.n_tools * 3, n), device=dev, dtype=torch.float32)
            vq_soa = torch.empty((self.n_tools * 4, n), device=dev, dtype=torch.float32)
            gq_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
            gq_buf = torch.empty((b, h, self.n_dof), device=dev, dtype=torch.float32)
        else:
            wrench_sbh = wrench_aos = red_aos = red_soa = vp_soa = vq_soa = gq_soa = gq_buf = tpos
        bufs = (
            q_soa, t_soa, pose_soa, sph_xyz_sbh, sph, tpos, tquat, com, jac, jac_soa,
            wrench_sbh, wrench_aos, red_aos, red_soa, vp_soa, vq_soa, gq_soa, gq_buf,
        )
        self._buf_cache[key] = bufs
        return bufs

    def _refresh_sphere_tables(self):
        lsph = self.params.link_spheres
        ver = lsph._version
        if ver == self._spheres_ver and self._sphere_mapping_3 is not None:
            return
        dev = self.params.fixed_transforms.device
        n_env_sph = int(lsph.shape[0])
        self._uniform_env_spheres = (n_env_sph == 1) or bool(torch.equal(lsph, lsph[:1].expand_as(lsph)))
        local_sph = lsph[0].reshape(self.n_spheres, 4).detach().cpu()
        smap = torch.zeros((4 * self.n_links, self.n_spheres), dtype=torch.float32)
        for s_idx, lk in enumerate(self.sphere_links):
            smap[lk * 4 + 0, s_idx] = local_sph[s_idx, 0]
            smap[lk * 4 + 1, s_idx] = local_sph[s_idx, 1]
            smap[lk * 4 + 2, s_idx] = local_sph[s_idx, 2]
            smap[lk * 4 + 3, s_idx] = 1.0
        new_map3 = smap.t().unsqueeze(0).expand(3, -1, -1).contiguous().to(dev)
        new_rad = local_sph[:, 3].to(dev).contiguous()
        if self._sphere_mapping_3 is None:
            self._sphere_mapping_3 = new_map3
            self._sphere_radii = new_rad
        else:
            # In-place copy preserves tensor addresses for already-captured NPUGraphs!
            self._sphere_mapping_3.copy_(new_map3)
            self._sphere_radii.copy_(new_rad)
        self._spheres_ver = ver

    def __call__(self, q, env, compute_jacobian, compute_spheres, compute_com):
        save_bwd = bool(q.requires_grad and torch.is_grad_enabled())
        if compute_spheres and self.n_spheres > 0 and self.params.link_spheres._version != self._spheres_ver:
            self._refresh_sphere_tables()
        if (
            not self._supported
            or q.device.type != "npu"
            or q.dtype != torch.float32
            or (compute_com and save_bwd)
            or (compute_spheres and self.n_spheres > 0 and not getattr(self, "_uniform_env_spheres", True))
        ):
            materialize_aos_bspline(q)
            env_1d = env.reshape(-1) if (env is not None and env.ndim > 1) else env
            return self._fallback(q, env_1d, compute_jacobian, compute_spheres, compute_com)
        bspline_pack = getattr(q, "_soa_bspline", None)
        if bspline_pack is not None:
            if bspline_pack["p"].shape != (q.shape[2], q.shape[0] * q.shape[1]):
                bspline_pack = None
        pack_box = []
        tpos, tquat, sph, com, jac, soa_hook = _TritonFKFunction.apply(
            q, self, compute_jacobian, compute_spheres, compute_com, save_bwd, pack_box, bspline_pack
        )
        if pack_box:
            sph_xyz_sbh, radii, soa_grads, hook, skip_aos_sph, pose_grad_box = pack_box[0]
            if compute_spheres and self.n_spheres > 0:
                sph._soa_pack = (sph_xyz_sbh, radii, soa_grads, hook)
                sph._soa_aos_skipped = bool(skip_aos_sph)
            tpos._soa_pose = pose_grad_box
            tquat._soa_pose = pose_grad_box
        return tpos, tquat, sph, com, jac


def materialize_aos_bspline(t, vel=None, acc=None, jerk=None):
    """Safety net: if B-Spline skipped AoS unpacking on grad, materialize AoS p/v/a/j before any AoS fallback."""
    bp = getattr(t, "_soa_bspline", None)
    if bp is None and vel is not None and acc is not None and jerk is not None:
        bp = _SOA_BSPLINE_BY_PTR.get((t.data_ptr(), vel.data_ptr(), acc.data_ptr(), jerk.data_ptr()))
    if bp is None or not bp.get("aos_skipped", False):
        return
    p_soa, v_soa, a_soa, j_soa = bp["p"], bp["v"], bp["a"], bp["j"]
    op, ov, oa, oj = bp["out_aos"]
    n = bp["n"]
    d = bp["d"]
    bn = 32 if n <= 2560 else 64
    dk = min(triton.next_power_of_2(max(d, 4)), 64)
    g = (triton.cdiv(n, bn),)
    _transpose_soa_to_aos_3x_kernel[g](p_soa, v_soa, a_soa, op.view(n, d), ov.view(n, d), oa.view(n, d), n, C=d, BR=bn, BC=dk)
    _transpose_soa_to_aos_kernel[g](j_soa, oj.view(n, d), n, C=d, BR=bn, BC=dk)
    bp["aos_skipped"] = False


def materialize_aos_pose(tpos, tquat):
    """Safety net: if FK skipped AoS pose packing on grad, materialize AoS tpos/tquat before any AoS fallback."""
    pgb = getattr(tpos, "_soa_pose", None)
    if pgb is None:
        pgb = _SOA_POSE_BY_PTR.get((tpos.data_ptr(), tquat.data_ptr()))
    if pgb is None or not pgb.get("aos_skipped", False):
        return
    n = pgb["n"]
    nt = pgb["n_tools"]
    bn = 32 if n <= 2560 else 64
    _pose_soa_to_aos_kernel[(triton.cdiv(n, bn), nt)](
        pgb["pose_soa"], pgb["tpos"].view(n, nt, 3), pgb["tquat"].view(n, nt, 4),
        n, T=nt, BN=bn,
    )
    pgb["aos_skipped"] = False


def materialize_aos_spheres(spheres):
    """Safety net: if FK skipped AoS packing, materialize AoS spheres before any AoS fallback."""
    if not getattr(spheres, "_soa_aos_skipped", False):
        return
    pack = getattr(spheres, "_soa_pack", None)
    if pack is None:
        return
    sph_xyz_sbh, radii, _, _ = pack
    n_spheres = int(spheres.shape[2])
    n = int(spheres.shape[0] * spheres.shape[1])
    p_bn = 32 if n >= 32 else 16
    p_bs = 32 if n_spheres >= 32 else 16
    _pack_spheres_from_sbh_kernel[(triton.cdiv(n, p_bn), triton.cdiv(n_spheres, p_bs))](
        sph_xyz_sbh, radii, spheres.view(-1),
        n, NS=n_spheres, BS=p_bs, BN=p_bn,
    )
    spheres._soa_aos_skipped = False


@contextmanager
def install_s2_kinematics():
    from curobo._src.curobolib.backends import torch_kinematics

    orig_cls = torch_kinematics.TorchKinematics
    legacy_quat = hasattr(torch_kinematics, "legacy_quaternion_output")

    class PatchedKinematics(TritonKinematics):
        def __init__(self, params):
            super().__init__(params, fallback_cls=orig_cls, legacy_quat_vjp=legacy_quat)

    with patch.object(torch_kinematics, "TorchKinematics", PatchedKinematics):
        yield
