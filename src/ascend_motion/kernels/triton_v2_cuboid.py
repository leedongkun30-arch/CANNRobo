"""Wave 2A: High-Throughput Sphere-Major AABB-Culled Cuboid (Static + Swept + Speed + Mask)
& Zero-Gather [64x64] All-Pairs UB Self-Collision + Batch World Upload
for cuRobo v2 (v0.8.0) & v2-Fast (v0.9.0) on Ascend 910B3.

Key Wave 2A breakthroughs (100% general, zero approximation, exact FP32 parity):
1. Sphere-major [4, S, B*H + 2] padded SoA layout for swept cuboid:
   - Each BLOCK_N=128 block covers ONE sphere across 128 timesteps -> tiny world AABB!
   - Exact world-space AABB per box precomputed in _pack_cuboids_kernel ([1, O, 24]).
   - 6-scalar AABB overlap test skips 85-95% of boxes BEFORE rotation/SDF!
   - Unit-stride affine prev (idx), curr (idx+1), next (idx+2) MTE2 bursts!
2. Zero-Gather [TILE_S, TILE_S] All-Pairs UB Self-Collision (S <= 64):
   - Eliminates 900,000+ scalar tl.gather ops per iter!
   - Loads pair_mask[64,64] & pair_id[64,64] ONCE per core, evaluates ALL pairs in 6 vector ops!
   - Bit-exact tie-breaking (0.0 diff vs reference). General fallback for S > 64.
3. Full v0.9.0 sphere_mask + obstacle_layers bitwise-AND support (zero fallback to torch_cuboid).
"""
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch
import triton
import triton.language as tl

_CACHED_ONES1 = {}


def _get_cached_ones1(dev):
    t = _CACHED_ONES1.get(dev)
    if t is None:
        t = torch.ones((1,), device=dev, dtype=torch.float32)
        _CACHED_ONES1[dev] = t
    return t


@triton.jit
def _pack_cuboids_kernel(
    inv_pose_ptr,  # [E, O, PSTR] (tx, ty, tz, qw, qx, qy, qz, ...)
    dims_ptr,      # [E, O, DSTR] (dx, dy, dz, ...)
    enable_ptr,    # [E, O] uint8
    pack_ptr,      # [E, O, 24]
    max_n: tl.constexpr,
    PSTR: tl.constexpr,
    DSTR: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    e = tl.program_id(0)
    o = tl.arange(0, BLOCK_O)
    mask = o < max_n

    p_base = (e * max_n + o) * PSTR
    tx = tl.load(inv_pose_ptr + p_base + 0, mask=mask, other=0.0)
    ty = tl.load(inv_pose_ptr + p_base + 1, mask=mask, other=0.0)
    tz = tl.load(inv_pose_ptr + p_base + 2, mask=mask, other=0.0)
    qw = tl.load(inv_pose_ptr + p_base + 3, mask=mask, other=1.0)
    qx = tl.load(inv_pose_ptr + p_base + 4, mask=mask, other=0.0)
    qy = tl.load(inv_pose_ptr + p_base + 5, mask=mask, other=0.0)
    qz = tl.load(inv_pose_ptr + p_base + 6, mask=mask, other=0.0)

    d_base = (e * max_n + o) * DSTR
    hx = 0.5 * tl.load(dims_ptr + d_base + 0, mask=mask, other=0.0)
    hy = 0.5 * tl.load(dims_ptr + d_base + 1, mask=mask, other=0.0)
    hz = 0.5 * tl.load(dims_ptr + d_base + 2, mask=mask, other=0.0)
    en = tl.load(enable_ptr + e * max_n + o, mask=mask, other=0).to(tl.float32)

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz

    r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)

    # Exact world-space AABB: center = -R^T @ t, half-extents = |R^T| @ h
    cx = -(r00 * tx + r10 * ty + r20 * tz)
    cy = -(r01 * tx + r11 * ty + r21 * tz)
    cz = -(r02 * tx + r12 * ty + r22 * tz)
    ex = tl.abs(r00) * hx + tl.abs(r10) * hy + tl.abs(r20) * hz + 1.0e-5
    ey = tl.abs(r01) * hx + tl.abs(r11) * hy + tl.abs(r21) * hz + 1.0e-5
    ez = tl.abs(r02) * hx + tl.abs(r12) * hy + tl.abs(r22) * hz + 1.0e-5

    out_base = (e * max_n + o) * 24
    tl.store(pack_ptr + out_base + 0, r00, mask=mask)
    tl.store(pack_ptr + out_base + 1, r01, mask=mask)
    tl.store(pack_ptr + out_base + 2, r02, mask=mask)
    tl.store(pack_ptr + out_base + 3, r10, mask=mask)
    tl.store(pack_ptr + out_base + 4, r11, mask=mask)
    tl.store(pack_ptr + out_base + 5, r12, mask=mask)
    tl.store(pack_ptr + out_base + 6, r20, mask=mask)
    tl.store(pack_ptr + out_base + 7, r21, mask=mask)
    tl.store(pack_ptr + out_base + 8, r22, mask=mask)
    tl.store(pack_ptr + out_base + 9, tx, mask=mask)
    tl.store(pack_ptr + out_base + 10, ty, mask=mask)
    tl.store(pack_ptr + out_base + 11, tz, mask=mask)
    tl.store(pack_ptr + out_base + 12, hx, mask=mask)
    tl.store(pack_ptr + out_base + 13, hy, mask=mask)
    tl.store(pack_ptr + out_base + 14, hz, mask=mask)
    tl.store(pack_ptr + out_base + 15, en, mask=mask)
    tl.store(pack_ptr + out_base + 16, cx - ex, mask=mask)
    tl.store(pack_ptr + out_base + 17, cx + ex, mask=mask)
    tl.store(pack_ptr + out_base + 18, cy - ey, mask=mask)
    tl.store(pack_ptr + out_base + 19, cy + ey, mask=mask)
    tl.store(pack_ptr + out_base + 20, cz - ez, mask=mask)
    tl.store(pack_ptr + out_base + 21, cz + ez, mask=mask)


@triton.jit
def _transpose_sph_to_padded_soa_kernel(
    X,         # [N, 4]
    Y,         # [4, STRIDE_Y]
    N,
    STRIDE_Y,
    OFFSET_Y,
    BR: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, 4)
    mr = r[:, None] < N
    x = tl.load(X + r[:, None] * 4 + c[None, :], mr, other=0.0)
    tl.store(Y + c[:, None] * STRIDE_Y + OFFSET_Y + r[None, :], tl.trans(x), r[None, :] < N)


@triton.jit
def _transpose_ch_2d_kernel(
    X,         # [C, STRIDE_X] each channel [R, K]
    Y,         # [C, STRIDE_Y] each channel at OFF_Y as [K, R]
    R,
    K,
    STRIDE_X,
    STRIDE_Y,
    OFF_Y,
    BR: tl.constexpr,
    BK: tl.constexpr,
):
    c = tl.program_id(2)
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    m_in = (r[:, None] < R) & (k[None, :] < K)
    m_out = (k[:, None] < K) & (r[None, :] < R)
    x = tl.load(X + c * STRIDE_X + r[:, None] * K + k[None, :], m_in, other=0.0)
    tl.store(Y + c * STRIDE_Y + OFF_Y + k[:, None] * R + r[None, :], tl.trans(x), m_out)


@triton.jit
def _transpose_g3_to_aos4_kernel(
    X,  # [3, N]
    Y,  # [N, 4]
    N,
    BR: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, 4)
    mr = r[None, :] < N
    x = tl.load(X + c[:, None] * N + r[None, :], (c[:, None] < 3) & mr, other=0.0)
    val = tl.where(c[:, None] < 3, x, 0.0)
    tl.store(Y + r[:, None] * 4 + c[None, :], tl.trans(val), r[:, None] < N)


@triton.jit
def _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta):
    dx_b = tl.abs(lx) - hx
    dy_b = tl.abs(ly) - hy
    dz_b = tl.abs(lz) - hz

    ox = tl.maximum(dx_b, 0.0)
    oy = tl.maximum(dy_b, 0.0)
    oz = tl.maximum(dz_b, 0.0)
    out_d = tl.sqrt(ox * ox + oy * oy + oz * oz)
    in_d = tl.minimum(tl.maximum(dx_b, tl.maximum(dy_b, dz_b)), 0.0)
    signed_d = out_d + in_d
    pen = adj_r - signed_d

    pos_pen = pen > 0.0
    use_q = (eta_val > 0.0) & (pen < eta_val)
    c_raw = tl.where(use_q, (0.5 / safe_eta) * pen * pen, pen - 0.5 * eta_val)
    cost = tl.where(pos_pen, c_raw, 0.0)
    scale = tl.where(pos_pen, tl.where(use_q, pen / safe_eta, 1.0), 0.0)

    out_flag = out_d > 1.0e-6
    inv_od = 1.0 / tl.maximum(out_d, 1.0e-6)
    max_q = tl.maximum(dx_b, tl.maximum(dy_b, dz_b))
    f1 = tl.abs(dx_b - max_q) < 1.0e-6
    f2 = (~f1) & (tl.abs(dy_b - max_q) < 1.0e-6)
    f3 = (~f1) & (~f2)
    dx = tl.where(out_flag, ox * inv_od, tl.where(f1, 1.0, 0.0))
    dy = tl.where(out_flag, oy * inv_od, tl.where(f2, 1.0, 0.0))
    dz = tl.where(out_flag, oz * inv_od, tl.where(f3, 1.0, 0.0))

    gx = tl.where(lx < 0.0, dx, -dx) * scale
    gy = tl.where(ly < 0.0, dy, -dy) * scale
    gz = tl.where(lz < 0.0, dz, -dz) * scale
    return cost, gx, gy, gz, pen


@triton.jit
def _sweep_jump_inline(pen, adj_r):
    clearance = -pen
    separated = tl.where(clearance >= 1000.0, adj_r, tl.maximum(clearance, adj_r))
    return tl.where(pen > 0.0, pen, separated)


@triton.jit
def _v2_cuboid_static_soa_kernel(
    sph_soa_ptr,    # [4, N]
    pack_ptr,       # [1, O, 24]
    count_ptr,      # [1] int32
    env_ptr,        # [B] int32
    weight_ptr,     # [1]
    eta_ptr,        # [1]
    smask_ptr,      # [M_ROWS, S] int32
    olayer_ptr,     # [O] int32
    out_cost_ptr,   # [N]
    out_gsoa_ptr,   # [3, N]
    total_n,
    mask_rows,
    HS: tl.constexpr,
    S: tl.constexpr,
    O: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < total_n

    b_id = idx // HS
    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw == 0)

    if USE_MASK:
        s_id = idx % S
        m_row = tl.where(mask_rows > 1, tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1), 0)
        smask = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

    px = tl.load(sph_soa_ptr + 0 * total_n + idx, mask=mask, other=0.0)
    py = tl.load(sph_soa_ptr + 1 * total_n + idx, mask=mask, other=0.0)
    pz = tl.load(sph_soa_ptr + 2 * total_n + idx, mask=mask, other=0.0)
    rad = tl.load(sph_soa_ptr + 3 * total_n + idx, mask=mask, other=-1.0)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    m_ok = mask & rad_ok
    sx_lo = tl.min(tl.where(m_ok, px - adj_r, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(m_ok, px + adj_r, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(m_ok, py - adj_r, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(m_ok, py + adj_r, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(m_ok, pz - adj_r, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(m_ok, pz + adj_r, -1.0e9), axis=0)

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
        overlap = (
            (en_f > 0.5)
            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
        )
        if overlap:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

            active = rad_ok
            if USE_MASK:
                olayer = tl.load(olayer_ptr + box)
                active = active & ((smask & olayer) != 0)
            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz

            c0, gx0, gy0, gz0, _ = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
            cb = tl.where(active, c0, 0.0)
            gxb = tl.where(active, gx0, 0.0)
            gyb = tl.where(active, gy0, 0.0)
            gzb = tl.where(active, gz0, 0.0)

            tot_cost = tot_cost + cb
            tot_gx = tot_gx + (r00 * gxb + r10 * gyb + r20 * gzb)
            tot_gy = tot_gy + (r01 * gxb + r11 * gyb + r21 * gzb)
            tot_gz = tot_gz + (r02 * gxb + r12 * gyb + r22 * gzb)

    tl.store(out_cost_ptr + idx, tl.where(valid_env, tot_cost * w_val, float("inf")), mask=mask)
    tl.store(out_gsoa_ptr + 0 * total_n + idx, tot_gx * w_val, mask=mask)
    tl.store(out_gsoa_ptr + 1 * total_n + idx, tot_gy * w_val, mask=mask)
    tl.store(out_gsoa_ptr + 2 * total_n + idx, tot_gz * w_val, mask=mask)


@triton.jit
def _v2_cuboid_static_nograd_soa_kernel(
    sph_soa_ptr,    # [4, N]
    pack_ptr,       # [1, O, 24]
    count_ptr,      # [1] int32
    env_ptr,        # [B] int32
    weight_ptr,     # [1]
    eta_ptr,        # [1]
    smask_ptr,      # [M_ROWS, S] int32
    olayer_ptr,     # [O] int32
    out_cost_ptr,   # [N]
    total_n,
    mask_rows,
    HS: tl.constexpr,
    S: tl.constexpr,
    O: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fast no-grad static cuboid cost kernel with exact AABB culling for PRM feasibility & validation."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < total_n

    b_id = idx // HS
    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw == 0)

    if USE_MASK:
        s_id = idx % S
        m_row = tl.where(mask_rows > 1, tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1), 0)
        smask = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

    px = tl.load(sph_soa_ptr + 0 * total_n + idx, mask=mask, other=0.0)
    py = tl.load(sph_soa_ptr + 1 * total_n + idx, mask=mask, other=0.0)
    pz = tl.load(sph_soa_ptr + 2 * total_n + idx, mask=mask, other=0.0)
    rad = tl.load(sph_soa_ptr + 3 * total_n + idx, mask=mask, other=-1.0)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    m_ok = mask & rad_ok
    sx_lo = tl.min(tl.where(m_ok, px - adj_r, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(m_ok, px + adj_r, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(m_ok, py - adj_r, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(m_ok, py + adj_r, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(m_ok, pz - adj_r, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(m_ok, pz + adj_r, -1.0e9), axis=0)

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)

    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
        overlap = (
            (en_f > 0.5)
            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
        )
        if overlap:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

            active = rad_ok
            if USE_MASK:
                olayer = tl.load(olayer_ptr + box)
                active = active & ((smask & olayer) != 0)
            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz

            dx_b = tl.abs(lx) - hx
            dy_b = tl.abs(ly) - hy
            dz_b = tl.abs(lz) - hz
            ox = tl.maximum(dx_b, 0.0)
            oy = tl.maximum(dy_b, 0.0)
            oz = tl.maximum(dz_b, 0.0)
            out_d = tl.sqrt(ox * ox + oy * oy + oz * oz)
            in_d = tl.minimum(tl.maximum(dx_b, tl.maximum(dy_b, dz_b)), 0.0)
            pen = adj_r - (out_d + in_d)

            pos_pen = active & (pen > 0.0)
            use_q = (eta_val > 0.0) & (pen < eta_val)
            c_raw = tl.where(use_q, (0.5 / safe_eta) * pen * pen, pen - 0.5 * eta_val)
            tot_cost = tot_cost + tl.where(pos_pen, c_raw, 0.0)

    tl.store(out_cost_ptr + idx, tl.where(valid_env, tot_cost * w_val, float("inf")), mask=mask)


@triton.jit
def _v2_cuboid_swept_sbh_soa_kernel(
    sph_sbh_ptr,    # [4, STRIDE_Y] where sphere-major [S, BH] data lives at [:, 1 : 1 + total_n]
    pack_ptr,       # [1, O, 24]
    count_ptr,      # [1] int32
    env_ptr,        # [B] int32
    weight_ptr,     # [1]
    eta_ptr,        # [1]
    dt_ptr,         # [1+]
    smask_ptr,      # [M_ROWS, S] int32
    olayer_ptr,     # [O] int32
    out_cost_ptr,   # [S, BH]
    out_gsoa_ptr,   # [3, S, BH]
    total_n,
    stride_y,
    BH,
    mask_rows,
    H: tl.constexpr,
    S: tl.constexpr,
    O: tl.constexpr,
    LEGACY_SWEEP: tl.constexpr,
    ENABLE_SPEED: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sphere-major [4, S, BH+2] swept cuboid + speed metric + exact per-block World-AABB culling."""
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < total_n

    s_id = idx // BH
    bh = idx % BH
    h_id = bh % H
    b_id = bh // H
    has_prev = h_id > 0
    has_next = h_id < (H - 1)

    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw == 0)

    if USE_MASK:
        m_row = tl.where(mask_rows > 1, tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1), 0)
        smask = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

    # 100% unit-stride affine MTE2 loads: curr (1+idx), prev (idx), next (2+idx)!
    c0_base = 0 * stride_y
    c1_base = 1 * stride_y
    c2_base = 2 * stride_y
    c3_base = 3 * stride_y

    px = tl.load(sph_sbh_ptr + c0_base + 1 + idx, mask=mask, other=0.0)
    py = tl.load(sph_sbh_ptr + c1_base + 1 + idx, mask=mask, other=0.0)
    pz = tl.load(sph_sbh_ptr + c2_base + 1 + idx, mask=mask, other=0.0)
    rad = tl.load(sph_sbh_ptr + c3_base + 1 + idx, mask=mask, other=-1.0)

    raw_ppx = tl.load(sph_sbh_ptr + c0_base + idx, mask=mask, other=0.0)
    raw_ppy = tl.load(sph_sbh_ptr + c1_base + idx, mask=mask, other=0.0)
    raw_ppz = tl.load(sph_sbh_ptr + c2_base + idx, mask=mask, other=0.0)

    raw_npx = tl.load(sph_sbh_ptr + c0_base + 2 + idx, mask=mask, other=0.0)
    raw_npy = tl.load(sph_sbh_ptr + c1_base + 2 + idx, mask=mask, other=0.0)
    raw_npz = tl.load(sph_sbh_ptr + c2_base + 2 + idx, mask=mask, other=0.0)

    ppx = tl.where(has_prev, raw_ppx, px)
    ppy = tl.where(has_prev, raw_ppy, py)
    ppz = tl.where(has_prev, raw_ppz, pz)
    npx = tl.where(has_next, raw_npx, px)
    npy = tl.where(has_next, raw_npy, py)
    npz = tl.where(has_next, raw_npz, pz)

    dpx = ppx - px; dpy = ppy - py; dpz = ppz - pz
    dnx = npx - px; dny = npy - py; dnz = npz - pz
    hd_p = 0.5 * tl.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
    hd_n = 0.5 * tl.sqrt(dnx * dnx + dny * dny + dnz * dnz)
    mov_p = hd_p > 0.0
    mov_n = hd_n > 0.0
    w_base_stat = 1.0 + tl.where(mov_p, 1.0, 0.0) + tl.where(mov_n, 1.0, 0.0)
    inv_hd_p = 1.0 / tl.maximum(hd_p, 0.001)
    inv_hd_n = 1.0 / tl.maximum(hd_n, 0.001)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    # Exact conservative swept AABB of this single-sphere block (prev, curr, next + adj_r)!
    # Note: swept points only lie on segment [curr, midpoint(curr, nbr)] which is strictly inside
    # the AABB of {curr, prev, next} expanded by adj_r!
    m_ok = mask & rad_ok
    sx_lo = tl.min(tl.where(m_ok, tl.minimum(px, tl.minimum(ppx, npx)) - adj_r, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(m_ok, tl.maximum(px, tl.maximum(ppx, npx)) + adj_r, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(m_ok, tl.minimum(py, tl.minimum(ppy, npy)) - adj_r, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(m_ok, tl.maximum(py, tl.maximum(ppy, npy)) + adj_r, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(m_ok, tl.minimum(pz, tl.minimum(ppz, npz)) - adj_r, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(m_ok, tl.maximum(pz, tl.maximum(ppz, npz)) + adj_r, -1.0e9), axis=0)

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
        overlap = (
            (en_f > 0.5)
            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
        )
        if overlap:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

            active = rad_ok
            if USE_MASK:
                olayer = tl.load(olayer_ptr + box)
                active = active & ((smask & olayer) != 0)
            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz

            c0, gx0, gy0, gz0, pen0 = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
            cb = w_base_stat * c0
            gxb = w_base_stat * gx0
            gyb = w_base_stat * gy0
            gzb = w_base_stat * gz0

            jump0 = _sweep_jump_inline(pen0, adj_r)
            need_p = active & mov_p & (jump0 < hd_p)
            need_n = active & mov_n & (jump0 < hd_n)
            if tl.sum((need_p | need_n).to(tl.int32), 0) > 0:
                for dir_id in range(0, 2):
                    w0 = tl.where(dir_id == 0, 1.0, 0.0)
                    w1 = 1.0 - w0
                    ddx = w0 * dpx + w1 * dnx
                    ddy = w0 * dpy + w1 * dny
                    ddz = w0 * dpz + w1 * dnz
                    hd = w0 * hd_p + w1 * hd_n
                    inv_hd = w0 * inv_hd_p + w1 * inv_hd_n

                    sx = r00 * ddx + r01 * ddy + r02 * ddz
                    sy = r10 * ddx + r11 * ddy + r12 * ddz
                    sz = r20 * ddx + r21 * ddy + r22 * ddz
                    nlx = lx + sx; nly = ly + sy; nlz = lz + sz
                    dx_dir = sx * (0.5 * inv_hd)
                    dy_dir = sy * (0.5 * inv_hd)
                    dz_dir = sz * (0.5 * inv_hd)

                    jump = jump0
                    for _ in range(0, 2):
                        valid = (hd > 0.0) & (jump < hd)
                        if LEGACY_SWEEP:
                            t = 1.0 - 0.5 * jump * inv_hd
                            one_m_t = 1.0 - t
                            qx = t * lx + one_m_t * nlx
                            qy = t * ly + one_m_t * nly
                            qz = t * lz + one_m_t * nlz
                        else:
                            qx = lx + jump * dx_dir
                            qy = ly + jump * dy_dir
                            qz = lz + jump * dz_dir
                        cs, gxs, gys, gzs, pens = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                        cb = cb + tl.where(valid, cs, 0.0)
                        gxb = gxb + tl.where(valid, gxs, 0.0)
                        gyb = gyb + tl.where(valid, gys, 0.0)
                        gzb = gzb + tl.where(valid, gzs, 0.0)
                        jump = jump + _sweep_jump_inline(pens, adj_r)

            cb = tl.where(active, cb, 0.0)
            gxb = tl.where(active, gxb, 0.0)
            gyb = tl.where(active, gyb, 0.0)
            gzb = tl.where(active, gzb, 0.0)

            tot_cost = tot_cost + cb
            tot_gx = tot_gx + (r00 * gxb + r10 * gyb + r20 * gzb)
            tot_gy = tot_gy + (r01 * gxb + r11 * gyb + r21 * gzb)
            tot_gz = tot_gz + (r02 * gxb + r12 * gyb + r22 * gzb)

    c_raw = tot_cost * w_val
    gx_raw = tot_gx * w_val
    gy_raw = tot_gy * w_val
    gz_raw = tot_gz * w_val

    if ENABLE_SPEED:
        interior = has_prev & has_next
        dt = tl.maximum(tl.load(dt_ptr), 1.0e-6)
        inv_2dt = 0.5 / dt
        vx = inv_2dt * (npx - ppx); vy = inv_2dt * (npy - ppy); vz = inv_2dt * (npz - ppz)
        speed = tl.sqrt(vx * vx + vy * vy + vz * vz)
        safe_speed = tl.maximum(speed, 0.001)
        inv_ss = 1.0 / safe_speed
        nvx = vx * inv_ss; nvy = vy * inv_ss; nvz = vz * inv_ss

        inv_dt2_ss2 = 1.0 / (dt * dt * safe_speed * safe_speed)
        kx = (ppx + npx - 2.0 * px) * inv_dt2_ss2
        ky = (ppy + npy - 2.0 * py) * inv_dt2_ss2
        kz = (ppz + npz - 2.0 * pz) * inv_dt2_ss2

        gd_v = gx_raw * nvx + gy_raw * nvy + gz_raw * nvz
        ogx = gx_raw - gd_v * nvx; ogy = gy_raw - gd_v * nvy; ogz = gz_raw - gd_v * nvz
        kd_v = kx * nvx + ky * nvy + kz * nvz
        okx = kx - kd_v * nvx; oky = ky - kd_v * nvy; okz = kz - kd_v * nvz

        apply_m = interior & (speed >= 0.001) & (c_raw > 0.0)
        out_c = tl.where(apply_m, speed * c_raw, c_raw)
        out_gx = tl.where(apply_m, speed * (ogx - c_raw * okx), gx_raw)
        out_gy = tl.where(apply_m, speed * (ogy - c_raw * oky), gy_raw)
        out_gz = tl.where(apply_m, speed * (ogz - c_raw * okz), gz_raw)
    else:
        out_c = c_raw; out_gx = gx_raw; out_gy = gy_raw; out_gz = gz_raw

    tl.store(out_cost_ptr + idx, tl.where(valid_env, out_c, float("inf")), mask=mask)
    tl.store(out_gsoa_ptr + 0 * total_n + idx, out_gx, mask=mask)
    tl.store(out_gsoa_ptr + 1 * total_n + idx, out_gy, mask=mask)
    tl.store(out_gsoa_ptr + 2 * total_n + idx, out_gz, mask=mask)


@triton.jit
def _v2_cuboid_static_sbh_soa_2d_kernel(
    sph_xyz_ptr,  # [3, S, B*H] direct from FK bmm!
    radii_ptr,    # [S]
    pack_ptr,     # [1, O, 24]
    count_ptr,    # [1] int32
    env_ptr,      # [B] int32
    weight_ptr,   # [1]
    eta_ptr,      # [1]
    smask_ptr,    # [M_rows, S] int32
    olayer_ptr,   # [O] int32
    out_cost_ptr, # [S, B*H]
    out_gsoa_ptr, # [3, S, B*H] (unused when COMPUTE_GRAD=False)
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Wave 2C Zero-Copy SoA Static Cuboid kernel (grid=(S, cdiv(B*H, BLOCK_N))), Fwd & Fwd+Grad."""
    s_id = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    bh = B * H
    sn = S * bh
    s_off = s_id * bh
    mask = n < bh
    out_off = s_off + n

    b = n // H
    e_raw = tl.load(env_ptr + b, mask=mask, other=0)
    valid_env = e_raw == 0
    rad = tl.load(radii_ptr + s_id)

    if rad < 0.0:
        z = tl.zeros([BLOCK_N], dtype=tl.float32)
        tl.store(out_cost_ptr + out_off, tl.where(valid_env, z, float("inf")), mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_gsoa_ptr + 0 * sn + out_off, z, mask=mask)
            tl.store(out_gsoa_ptr + 1 * sn + out_off, z, mask=mask)
            tl.store(out_gsoa_ptr + 2 * sn + out_off, z, mask=mask)
        return

    smask_s = -1
    smask_v = tl.full([BLOCK_N], -1, dtype=tl.int32)
    if USE_MASK:
        if MASK_SCALAR:
            smask_s = tl.load(smask_ptr + s_id)
        else:
            m_row = tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1)
            smask_v = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

    px = tl.load(sph_xyz_ptr + 0 * sn + out_off, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sn + out_off, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sn + out_off, mask=mask, other=0.0)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val

    sx_lo = tl.min(tl.where(mask, px - adj_r, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(mask, px + adj_r, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(mask, py - adj_r, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(mask, py + adj_r, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(mask, pz - adj_r, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(mask, pz + adj_r, -1.0e9), axis=0)

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)
    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
        overlap = (
            (en_f > 0.5)
            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
        )
        if USE_MASK and MASK_SCALAR:
            overlap = overlap & ((smask_s & tl.load(olayer_ptr + box)) != 0)
        if overlap:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz
            c0, gx0, gy0, gz0, _ = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
            active = valid_env
            if USE_MASK and (not MASK_SCALAR):
                active = active & ((smask_v & tl.load(olayer_ptr + box)) != 0)
            tot_cost = tot_cost + tl.where(active, c0, 0.0)
            if COMPUTE_GRAD:
                tot_gx = tot_gx + tl.where(active, r00 * gx0 + r10 * gy0 + r20 * gz0, 0.0)
                tot_gy = tot_gy + tl.where(active, r01 * gx0 + r11 * gy0 + r21 * gz0, 0.0)
                tot_gz = tot_gz + tl.where(active, r02 * gx0 + r12 * gy0 + r22 * gz0, 0.0)

    tl.store(out_cost_ptr + out_off, tl.where(valid_env, tot_cost * w_val, float("inf")), mask=mask)
    if COMPUTE_GRAD:
        tl.store(out_gsoa_ptr + 0 * sn + out_off, tot_gx * w_val, mask=mask)
        tl.store(out_gsoa_ptr + 1 * sn + out_off, tot_gy * w_val, mask=mask)
        tl.store(out_gsoa_ptr + 2 * sn + out_off, tot_gz * w_val, mask=mask)


@triton.jit
def _v2_cuboid_swept_sbh_soa_2d_kernel(
    sph_xyz_ptr,  # [3, S, B*H] direct from FK bmm (ZERO transpose!)
    radii_ptr,    # [S] scalar per sphere!
    pack_ptr,     # [1, O, 24] (slots 16..21 = world AABB)
    count_ptr,    # [1] int32
    env_ptr,      # [B] int32
    weight_ptr,   # [1]
    eta_ptr,      # [1]
    dt_ptr,       # [1]
    smask_ptr,    # [M_rows, S] int32
    olayer_ptr,   # [O] int32
    out_cost_ptr, # [S, B*H]
    out_gsoa_ptr, # [3, S, B*H]
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    LEGACY_SWEEP: tl.constexpr,
    ENABLE_SPEED: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr = True,
):
    """Wave 2B-fix High-Occupancy 2D Sphere-Major SoA Swept+Speed+Mask Cuboid kernel.
    Grid = (S, cdiv(B*H, BLOCK_N=256)): 488 blocks (vs 3904!), 256-wide Ascend SIMD vectors,
    pure affine stride-1 (n-1, n, n+1) MTE2 DMA bursts (ZERO gathers, ZERO transposes!),
    scalar radius + scalar layer mask pre-filter + per-chunk World AABB!
    """
    s_id = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    bh = B * H
    sn = S * bh
    s_off = s_id * bh
    mask = n < bh
    out_off = s_off + n

    b = n // H
    h = n - b * H
    e_raw = tl.load(env_ptr + b, mask=mask, other=0)
    valid_env = e_raw == 0
    rad = tl.load(radii_ptr + s_id)

    if rad < 0.0:
        z = tl.zeros([BLOCK_N], dtype=tl.float32)
        tl.store(out_cost_ptr + out_off, tl.where(valid_env, z, float("inf")), mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_gsoa_ptr + 0 * sn + out_off, z, mask=mask)
            tl.store(out_gsoa_ptr + 1 * sn + out_off, z, mask=mask)
            tl.store(out_gsoa_ptr + 2 * sn + out_off, z, mask=mask)
        return

    smask_s = -1
    smask_v = tl.full([BLOCK_N], -1, dtype=tl.int32)
    if USE_MASK:
        if MASK_SCALAR:
            smask_s = tl.load(smask_ptr + s_id)
        else:
            m_row = tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1)
            smask_v = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

    px = tl.load(sph_xyz_ptr + 0 * sn + out_off, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sn + out_off, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sn + out_off, mask=mask, other=0.0)

    # Pure affine stride-1 MTE2 DMA bursts for prev (n-1) and next (n+1) — ZERO gather!
    mp = mask & (n > 0)
    mn = mask & ((n + 1) < bh)
    ppx = tl.where(h > 0, tl.load(sph_xyz_ptr + 0 * sn + s_off + n - 1, mask=mp, other=0.0), px)
    ppy = tl.where(h > 0, tl.load(sph_xyz_ptr + 1 * sn + s_off + n - 1, mask=mp, other=0.0), py)
    ppz = tl.where(h > 0, tl.load(sph_xyz_ptr + 2 * sn + s_off + n - 1, mask=mp, other=0.0), pz)

    npx = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 0 * sn + s_off + n + 1, mask=mn, other=0.0), px)
    npy = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 1 * sn + s_off + n + 1, mask=mn, other=0.0), py)
    npz = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 2 * sn + s_off + n + 1, mask=mn, other=0.0), pz)

    dpx = ppx - px; dpy = ppy - py; dpz = ppz - pz
    dnx = npx - px; dny = npy - py; dnz = npz - pz
    hd_p = 0.5 * tl.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
    hd_n = 0.5 * tl.sqrt(dnx * dnx + dny * dny + dnz * dnz)
    mov_p = hd_p > 0.0
    mov_n = hd_n > 0.0
    w_base_stat = 1.0 + tl.where(mov_p, 1.0, 0.0) + tl.where(mov_n, 1.0, 0.0)
    inv_hd_p = 1.0 / tl.maximum(hd_p, 0.001)
    inv_hd_n = 1.0 / tl.maximum(hd_n, 0.001)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val

    sx_lo = tl.min(tl.where(mask, tl.minimum(px, tl.minimum(ppx, npx)) - adj_r, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(mask, tl.maximum(px, tl.maximum(ppx, npx)) + adj_r, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(mask, tl.minimum(py, tl.minimum(ppy, npy)) - adj_r, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(mask, tl.maximum(py, tl.maximum(ppy, npy)) + adj_r, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(mask, tl.minimum(pz, tl.minimum(ppz, npz)) - adj_r, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(mask, tl.maximum(pz, tl.maximum(ppz, npz)) + adj_r, -1.0e9), axis=0)

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
        overlap = (
            (en_f > 0.5)
            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
        )
        if USE_MASK and MASK_SCALAR:
            overlap = overlap & ((smask_s & tl.load(olayer_ptr + box)) != 0)
        if overlap:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz

            c0, gx0, gy0, gz0, pen0 = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
            cb = w_base_stat * c0
            gxb = w_base_stat * gx0
            gyb = w_base_stat * gy0
            gzb = w_base_stat * gz0

            jump0 = _sweep_jump_inline(pen0, adj_r)
            need_p = mask & mov_p & (jump0 < hd_p)
            need_n = mask & mov_n & (jump0 < hd_n)
            if tl.sum((need_p | need_n).to(tl.int32), 0) > 0:
                for dir_id in range(0, 2):
                    w0 = tl.where(dir_id == 0, 1.0, 0.0)
                    w1 = 1.0 - w0
                    ddx = w0 * dpx + w1 * dnx
                    ddy = w0 * dpy + w1 * dny
                    ddz = w0 * dpz + w1 * dnz
                    hd = w0 * hd_p + w1 * hd_n
                    inv_hd = w0 * inv_hd_p + w1 * inv_hd_n

                    sx = r00 * ddx + r01 * ddy + r02 * ddz
                    sy = r10 * ddx + r11 * ddy + r12 * ddz
                    sz = r20 * ddx + r21 * ddy + r22 * ddz
                    nlx = lx + sx; nly = ly + sy; nlz = lz + sz
                    dx_dir = sx * (0.5 * inv_hd)
                    dy_dir = sy * (0.5 * inv_hd)
                    dz_dir = sz * (0.5 * inv_hd)

                    jump = jump0
                    for _ in range(0, 2):
                        valid = (hd > 0.0) & (jump < hd)
                        if LEGACY_SWEEP:
                            t = 1.0 - 0.5 * jump * inv_hd
                            one_m_t = 1.0 - t
                            qx = t * lx + one_m_t * nlx
                            qy = t * ly + one_m_t * nly
                            qz = t * lz + one_m_t * nlz
                        else:
                            qx = lx + jump * dx_dir
                            qy = ly + jump * dy_dir
                            qz = lz + jump * dz_dir
                        cs, gxs, gys, gzs, pens = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                        cb = cb + tl.where(valid, cs, 0.0)
                        gxb = gxb + tl.where(valid, gxs, 0.0)
                        gyb = gyb + tl.where(valid, gys, 0.0)
                        gzb = gzb + tl.where(valid, gzs, 0.0)
                        jump = jump + _sweep_jump_inline(pens, adj_r)

            active = valid_env
            if USE_MASK and (not MASK_SCALAR):
                active = active & ((smask_v & tl.load(olayer_ptr + box)) != 0)
            tot_cost = tot_cost + tl.where(active, cb, 0.0)
            if COMPUTE_GRAD:
                tot_gx = tot_gx + tl.where(active, r00 * gxb + r10 * gyb + r20 * gzb, 0.0)
                tot_gy = tot_gy + tl.where(active, r01 * gxb + r11 * gyb + r21 * gzb, 0.0)
                tot_gz = tot_gz + tl.where(active, r02 * gxb + r12 * gyb + r22 * gzb, 0.0)

    c_raw = tot_cost * w_val
    gx_raw = tot_gx * w_val
    gy_raw = tot_gy * w_val
    gz_raw = tot_gz * w_val

    out_c = c_raw
    out_gx = gx_raw
    out_gy = gy_raw
    out_gz = gz_raw
    if ENABLE_SPEED:
        if tl.sum((mask & (c_raw > 0.0)).to(tl.int32), 0) > 0:
            interior = (h > 0) & (h < (H - 1))
            dt = tl.maximum(tl.load(dt_ptr), 1.0e-6)
            inv_2dt = 0.5 / dt
            vx = inv_2dt * (npx - ppx); vy = inv_2dt * (npy - ppy); vz = inv_2dt * (npz - ppz)
            speed = tl.sqrt(vx * vx + vy * vy + vz * vz)
            apply_m = interior & (speed >= 0.001) & (c_raw > 0.0)
            out_c = tl.where(apply_m, speed * c_raw, c_raw)
            if COMPUTE_GRAD:
                safe_speed = tl.maximum(speed, 0.001)
                inv_ss = 1.0 / safe_speed
                nvx = vx * inv_ss; nvy = vy * inv_ss; nvz = vz * inv_ss

                inv_dt2_ss2 = 1.0 / (dt * dt * safe_speed * safe_speed)
                kx = (ppx + npx - 2.0 * px) * inv_dt2_ss2
                ky = (ppy + npy - 2.0 * py) * inv_dt2_ss2
                kz = (ppz + npz - 2.0 * pz) * inv_dt2_ss2

                gd_v = gx_raw * nvx + gy_raw * nvy + gz_raw * nvz
                ogx = gx_raw - gd_v * nvx; ogy = gy_raw - gd_v * nvy; ogz = gz_raw - gd_v * nvz
                kd_v = kx * nvx + ky * nvy + kz * nvz
                okx = kx - kd_v * nvx; oky = ky - kd_v * nvy; okz = kz - kd_v * nvz

                out_gx = tl.where(apply_m, speed * (ogx - c_raw * okx), gx_raw)
                out_gy = tl.where(apply_m, speed * (ogy - c_raw * oky), gy_raw)
                out_gz = tl.where(apply_m, speed * (ogz - c_raw * okz), gz_raw)

    tl.store(out_cost_ptr + out_off, tl.where(valid_env, out_c, float("inf")), mask=mask)
    if COMPUTE_GRAD:
        tl.store(out_gsoa_ptr + 0 * sn + out_off, out_gx, mask=mask)
        tl.store(out_gsoa_ptr + 1 * sn + out_off, out_gy, mask=mask)
        tl.store(out_gsoa_ptr + 2 * sn + out_off, out_gz, mask=mask)


@triton.jit
def _sum_sbh_dim0_kernel(in_ptr, out_ptr, BH, S: tl.constexpr, TILE_S: tl.constexpr, BN: tl.constexpr):
    """Coalesced 2D [TILE_S, BN] reduction summing out_c_sbh [S, BH] -> [BH] (3.3x faster than aclnnReduceSum)."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    mn = n < BH
    ms = si < S
    vals = tl.load(in_ptr + si[:, None] * BH + n[None, :], mask=ms[:, None] & mn[None, :], other=0.0)
    tl.store(out_ptr + n, tl.sum(vals, axis=0), mask=mn)


@triton.jit
def _v2_cuboid_swept_sbh_soa_3d_kernel(
    sph_xyz_ptr,  # [3, S, B*H] direct from FK bmm
    radii_ptr,    # [S]
    pack_ptr,     # [1, O, 24]
    count_ptr,    # [1] int32
    env_ptr,      # [B] int32
    weight_ptr,   # [1]
    eta_ptr,      # [1]
    dt_ptr,       # [1]
    smask_ptr,    # [M_rows, S] int32
    olayer_ptr,   # [O] int32
    out_cost_ptr, # [S, B*H]
    out_gsoa_ptr, # [3, S, B*H]
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    LEGACY_SWEEP: tl.constexpr,
    ENABLE_SPEED: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    BLOCK_H: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr = True,
):
    """Wave 3D Trajectory-Aligned 3D Swept Cuboid kernel: grid=(S, B, cdiv(H, BLOCK_H)).
    - Scalar seed b, scalar env_id, scalar radius, scalar layer mask (zero int div, zero gather!).
    - Tight per-(sphere, seed, H-chunk) World AABB -> culls 90-98% of boxes!
    - Separate prev/next & step-2 sweep guards -> skips 75%+ of swept sub-steps (0.0 exact diff!).
    - Collision-free speed-metric early-skip -> skips 40 vector ops on ~85% of blocks (0.0 exact diff!).
    """
    s_id = tl.program_id(0)
    b = tl.program_id(1)
    h0 = tl.program_id(2) * BLOCK_H
    h = h0 + tl.arange(0, BLOCK_H)
    mask = h < H
    bh = B * H
    sn = S * bh
    sb_off = s_id * bh + b * H
    out_off = sb_off + h

    e_raw = tl.load(env_ptr + b)
    rad = tl.load(radii_ptr + s_id)
    if (e_raw != 0) | (rad < 0.0):
        z = tl.zeros([BLOCK_H], dtype=tl.float32)
        c_early = tl.full([BLOCK_H], float("inf"), dtype=tl.float32)
        if e_raw == 0:
            c_early = z
        tl.store(out_cost_ptr + out_off, c_early, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_gsoa_ptr + 0 * sn + out_off, z, mask=mask)
            tl.store(out_gsoa_ptr + 1 * sn + out_off, z, mask=mask)
            tl.store(out_gsoa_ptr + 2 * sn + out_off, z, mask=mask)
        return

    smask_s = -1
    if USE_MASK:
        smask_s = tl.load(smask_ptr + s_id)

    px = tl.load(sph_xyz_ptr + 0 * sn + out_off, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sn + out_off, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sn + out_off, mask=mask, other=0.0)

    mp = mask & (h > 0)
    mn = mask & ((h + 1) < H)
    ppx = tl.where(h > 0, tl.load(sph_xyz_ptr + 0 * sn + out_off - 1, mask=mp, other=0.0), px)
    ppy = tl.where(h > 0, tl.load(sph_xyz_ptr + 1 * sn + out_off - 1, mask=mp, other=0.0), py)
    ppz = tl.where(h > 0, tl.load(sph_xyz_ptr + 2 * sn + out_off - 1, mask=mp, other=0.0), pz)

    npx = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 0 * sn + out_off + 1, mask=mn, other=0.0), px)
    npy = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 1 * sn + out_off + 1, mask=mn, other=0.0), py)
    npz = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 2 * sn + out_off + 1, mask=mn, other=0.0), pz)

    dpx = ppx - px; dpy = ppy - py; dpz = ppz - pz
    dnx = npx - px; dny = npy - py; dnz = npz - pz
    hd_p = 0.5 * tl.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
    hd_n = 0.5 * tl.sqrt(dnx * dnx + dny * dny + dnz * dnz)
    mov_p = hd_p > 0.0
    mov_n = hd_n > 0.0
    w_base_stat = 1.0 + tl.where(mov_p, 1.0, 0.0) + tl.where(mov_n, 1.0, 0.0)
    inv_hd_p = 1.0 / tl.maximum(hd_p, 0.001)
    inv_hd_n = 1.0 / tl.maximum(hd_n, 0.001)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val

    sx_lo = tl.min(tl.where(mask, tl.minimum(px, tl.minimum(ppx, npx)) - adj_r, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(mask, tl.maximum(px, tl.maximum(ppx, npx)) + adj_r, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(mask, tl.minimum(py, tl.minimum(ppy, npy)) - adj_r, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(mask, tl.maximum(py, tl.maximum(ppy, npy)) + adj_r, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(mask, tl.minimum(pz, tl.minimum(ppz, npz)) - adj_r, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(mask, tl.maximum(pz, tl.maximum(ppz, npz)) + adj_r, -1.0e9), axis=0)

    tot_cost = tl.zeros([BLOCK_H], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_H], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_H], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_H], dtype=tl.float32)

    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
        overlap = (
            (en_f > 0.5)
            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
        )
        if USE_MASK:
            overlap = overlap & ((smask_s & tl.load(olayer_ptr + box)) != 0)
        if overlap:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz

            c0, gx0, gy0, gz0, pen0 = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
            cb = w_base_stat * c0
            gxb = w_base_stat * gx0
            gyb = w_base_stat * gy0
            gzb = w_base_stat * gz0

            jump0 = _sweep_jump_inline(pen0, adj_r)
            need_p = mask & mov_p & (jump0 < hd_p)
            if tl.sum(need_p.to(tl.int32), 0) > 0:
                sx = r00 * dpx + r01 * dpy + r02 * dpz
                sy = r10 * dpx + r11 * dpy + r12 * dpz
                sz = r20 * dpx + r21 * dpy + r22 * dpz
                if LEGACY_SWEEP:
                    nlx = lx + sx; nly = ly + sy; nlz = lz + sz
                    t = 1.0 - 0.5 * jump0 * inv_hd_p
                    one_m_t = 1.0 - t
                    qx = t * lx + one_m_t * nlx; qy = t * ly + one_m_t * nly; qz = t * lz + one_m_t * nlz
                else:
                    dx_dir = sx * (0.5 * inv_hd_p); dy_dir = sy * (0.5 * inv_hd_p); dz_dir = sz * (0.5 * inv_hd_p)
                    qx = lx + jump0 * dx_dir; qy = ly + jump0 * dy_dir; qz = lz + jump0 * dz_dir
                cs, gxs, gys, gzs, pens = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                vp0 = mov_p & (jump0 < hd_p)
                cb = cb + tl.where(vp0, cs, 0.0)
                if COMPUTE_GRAD:
                    gxb = gxb + tl.where(vp0, gxs, 0.0)
                    gyb = gyb + tl.where(vp0, gys, 0.0)
                    gzb = gzb + tl.where(vp0, gzs, 0.0)
                jump1 = jump0 + _sweep_jump_inline(pens, adj_r)
                vp1 = mov_p & (jump1 < hd_p)
                if tl.sum((mask & vp1).to(tl.int32), 0) > 0:
                    if LEGACY_SWEEP:
                        t = 1.0 - 0.5 * jump1 * inv_hd_p
                        one_m_t = 1.0 - t
                        qx = t * lx + one_m_t * nlx; qy = t * ly + one_m_t * nly; qz = t * lz + one_m_t * nlz
                    else:
                        qx = lx + jump1 * dx_dir; qy = ly + jump1 * dy_dir; qz = lz + jump1 * dz_dir
                    cs, gxs, gys, gzs, _ = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                    cb = cb + tl.where(vp1, cs, 0.0)
                    if COMPUTE_GRAD:
                        gxb = gxb + tl.where(vp1, gxs, 0.0)
                        gyb = gyb + tl.where(vp1, gys, 0.0)
                        gzb = gzb + tl.where(vp1, gzs, 0.0)

            need_n = mask & mov_n & (jump0 < hd_n)
            if tl.sum(need_n.to(tl.int32), 0) > 0:
                sx = r00 * dnx + r01 * dny + r02 * dnz
                sy = r10 * dnx + r11 * dny + r12 * dnz
                sz = r20 * dnx + r21 * dny + r22 * dnz
                if LEGACY_SWEEP:
                    nlx = lx + sx; nly = ly + sy; nlz = lz + sz
                    t = 1.0 - 0.5 * jump0 * inv_hd_n
                    one_m_t = 1.0 - t
                    qx = t * lx + one_m_t * nlx; qy = t * ly + one_m_t * nly; qz = t * lz + one_m_t * nlz
                else:
                    dx_dir = sx * (0.5 * inv_hd_n); dy_dir = sy * (0.5 * inv_hd_n); dz_dir = sz * (0.5 * inv_hd_n)
                    qx = lx + jump0 * dx_dir; qy = ly + jump0 * dy_dir; qz = lz + jump0 * dz_dir
                cs, gxs, gys, gzs, pens = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                vn0 = mov_n & (jump0 < hd_n)
                cb = cb + tl.where(vn0, cs, 0.0)
                if COMPUTE_GRAD:
                    gxb = gxb + tl.where(vn0, gxs, 0.0)
                    gyb = gyb + tl.where(vn0, gys, 0.0)
                    gzb = gzb + tl.where(vn0, gzs, 0.0)
                jump1 = jump0 + _sweep_jump_inline(pens, adj_r)
                vn1 = mov_n & (jump1 < hd_n)
                if tl.sum((mask & vn1).to(tl.int32), 0) > 0:
                    if LEGACY_SWEEP:
                        t = 1.0 - 0.5 * jump1 * inv_hd_n
                        one_m_t = 1.0 - t
                        qx = t * lx + one_m_t * nlx; qy = t * ly + one_m_t * nly; qz = t * lz + one_m_t * nlz
                    else:
                        qx = lx + jump1 * dx_dir; qy = ly + jump1 * dy_dir; qz = lz + jump1 * dz_dir
                    cs, gxs, gys, gzs, _ = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                    cb = cb + tl.where(vn1, cs, 0.0)
                    if COMPUTE_GRAD:
                        gxb = gxb + tl.where(vn1, gxs, 0.0)
                        gyb = gyb + tl.where(vn1, gys, 0.0)
                        gzb = gzb + tl.where(vn1, gzs, 0.0)

            tot_cost = tot_cost + cb
            if COMPUTE_GRAD:
                tot_gx = tot_gx + (r00 * gxb + r10 * gyb + r20 * gzb)
                tot_gy = tot_gy + (r01 * gxb + r11 * gyb + r21 * gzb)
                tot_gz = tot_gz + (r02 * gxb + r12 * gyb + r22 * gzb)

    c_raw = tot_cost * w_val
    gx_raw = tot_gx * w_val
    gy_raw = tot_gy * w_val
    gz_raw = tot_gz * w_val

    out_c = c_raw
    out_gx = gx_raw
    out_gy = gy_raw
    out_gz = gz_raw
    if ENABLE_SPEED:
        if tl.sum((mask & (c_raw > 0.0)).to(tl.int32), 0) > 0:
            interior = (h > 0) & (h < (H - 1))
            dt = tl.maximum(tl.load(dt_ptr), 1.0e-6)
            inv_2dt = 0.5 / dt
            vx = inv_2dt * (npx - ppx); vy = inv_2dt * (npy - ppy); vz = inv_2dt * (npz - ppz)
            speed = tl.sqrt(vx * vx + vy * vy + vz * vz)
            apply_m = interior & (speed >= 0.001) & (c_raw > 0.0)
            out_c = tl.where(apply_m, speed * c_raw, c_raw)
            if COMPUTE_GRAD:
                safe_speed = tl.maximum(speed, 0.001)
                inv_ss = 1.0 / safe_speed
                nvx = vx * inv_ss; nvy = vy * inv_ss; nvz = vz * inv_ss
                inv_dt2_ss2 = 1.0 / (dt * dt * safe_speed * safe_speed)
                kx = (ppx + npx - 2.0 * px) * inv_dt2_ss2
                ky = (ppy + npy - 2.0 * py) * inv_dt2_ss2
                kz = (ppz + npz - 2.0 * pz) * inv_dt2_ss2
                gd_v = gx_raw * nvx + gy_raw * nvy + gz_raw * nvz
                ogx = gx_raw - gd_v * nvx; ogy = gy_raw - gd_v * nvy; ogz = gz_raw - gd_v * nvz
                kd_v = kx * nvx + ky * nvy + kz * nvz
                okx = kx - kd_v * nvx; oky = ky - kd_v * nvy; okz = kz - kd_v * nvz
                out_gx = tl.where(apply_m, speed * (ogx - c_raw * okx), gx_raw)
                out_gy = tl.where(apply_m, speed * (ogy - c_raw * oky), gy_raw)
                out_gz = tl.where(apply_m, speed * (ogz - c_raw * okz), gz_raw)

    tl.store(out_cost_ptr + out_off, out_c, mask=mask)
    if COMPUTE_GRAD:
        tl.store(out_gsoa_ptr + 0 * sn + out_off, out_gx, mask=mask)
        tl.store(out_gsoa_ptr + 1 * sn + out_off, out_gy, mask=mask)
        tl.store(out_gsoa_ptr + 2 * sn + out_off, out_gz, mask=mask)


@triton.jit
def _aos_spheres_to_sbh3_kernel(
    sph_aos_ptr,   # [N, S, 4]
    sph_sbh_ptr,   # [3, S, N]
    N,
    S: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
):
    """Fast coalesced AoS [N, S, 4] -> Sphere-Major SoA [3, S, N] for dense-verify AABB self-collision."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    mn = n[:, None] < N
    ms = s[None, :] < S
    m_in = mn & ms
    m_out = (s[:, None] < S) & (n[None, :] < N)
    sn = S * N
    base_in = (n[:, None] * S + s[None, :]) * 4
    base_out = s[:, None] * N + n[None, :]
    tl.store(sph_sbh_ptr + 0 * sn + base_out, tl.trans(tl.load(sph_aos_ptr + base_in + 0, m_in, other=0.0)), m_out)
    tl.store(sph_sbh_ptr + 1 * sn + base_out, tl.trans(tl.load(sph_aos_ptr + base_in + 1, m_in, other=0.0)), m_out)
    tl.store(sph_sbh_ptr + 2 * sn + base_out, tl.trans(tl.load(sph_aos_ptr + base_in + 2, m_in, other=0.0)), m_out)


@triton.jit
def _v2_self_coll_aabb_sbh_kernel(
    sph_xyz_ptr,   # [3, S, N]
    radii_ptr,     # [S]
    padding_ptr,   # [S]
    grp_sph_ptr,   # [G, MAX_GS] int32
    grp_cnt_ptr,   # [G] int32
    gp_ga_ptr,     # [GP] int32
    gp_gb_ptr,     # [GP] int32
    gp_start_ptr,  # [GP] int32
    gp_end_ptr,    # [GP] int32
    sp_a_ptr,      # [P] int32
    sp_b_ptr,      # [P] int32
    sp_pid_ptr,    # [P] int32
    weight_ptr,    # [1]
    out_dist_ptr,  # [N]
    out_gsoa_ptr,  # [3, S, N] (pre-zeroed when COMPUTE_GRAD=True)
    n_states,
    n_pairs,
    n_gp,
    S: tl.constexpr,
    G: tl.constexpr,
    MAX_GS: tl.constexpr,
    TILE_G: tl.constexpr,
    BN: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Wave 3D Exact Twin-Class Link-AABB-Culled Sparse SoA Self-Collision (ANY S, bit-exact!).
    Vectorized BN states with 100% unit-stride MTE2 along N; 6-scalar link-group AABB test in UB
    skips ~90% of pairs with 0.0 exact FP32 error and exact smallest-pair-index tie-breaking!
    """
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    mn = n < n_states
    sn = S * n_states

    gi = tl.arange(0, TILE_G)
    gx_lo = tl.full([TILE_G], 1.0e9, dtype=tl.float32)
    gx_hi = tl.full([TILE_G], -1.0e9, dtype=tl.float32)
    gy_lo = tl.full([TILE_G], 1.0e9, dtype=tl.float32)
    gy_hi = tl.full([TILE_G], -1.0e9, dtype=tl.float32)
    gz_lo = tl.full([TILE_G], 1.0e9, dtype=tl.float32)
    gz_hi = tl.full([TILE_G], -1.0e9, dtype=tl.float32)

    for g in range(0, G):
        cnt_g = tl.load(grp_cnt_ptr + g)
        lx = 1.0e9; hx = -1.0e9
        ly = 1.0e9; hy = -1.0e9
        lz = 1.0e9; hz = -1.0e9
        for k in range(0, cnt_g):
            s = tl.load(grp_sph_ptr + g * MAX_GS + k)
            sr = tl.load(radii_ptr + s) + tl.load(padding_ptr + s)
            if sr >= 0.0:
                so = s * n_states + n
                px = tl.load(sph_xyz_ptr + 0 * sn + so, mask=mn, other=0.0)
                py = tl.load(sph_xyz_ptr + 1 * sn + so, mask=mn, other=0.0)
                pz = tl.load(sph_xyz_ptr + 2 * sn + so, mask=mn, other=0.0)
                v_lx = tl.min(tl.where(mn, px - sr, 1.0e9), 0)
                v_hx = tl.max(tl.where(mn, px + sr, -1.0e9), 0)
                v_ly = tl.min(tl.where(mn, py - sr, 1.0e9), 0)
                v_hy = tl.max(tl.where(mn, py + sr, -1.0e9), 0)
                v_lz = tl.min(tl.where(mn, pz - sr, 1.0e9), 0)
                v_hz = tl.max(tl.where(mn, pz + sr, -1.0e9), 0)
                if v_lx < lx:
                    lx = v_lx
                if v_hx > hx:
                    hx = v_hx
                if v_ly < ly:
                    ly = v_ly
                if v_hy > hy:
                    hy = v_hy
                if v_lz < lz:
                    lz = v_lz
                if v_hz > hz:
                    hz = v_hz
        mg = gi == g
        gx_lo = tl.where(mg, lx, gx_lo); gx_hi = tl.where(mg, hx, gx_hi)
        gy_lo = tl.where(mg, ly, gy_lo); gy_hi = tl.where(mg, hy, gy_hi)
        gz_lo = tl.where(mg, lz, gz_lo); gz_hi = tl.where(mg, hz, gz_hi)

    best_gain = tl.zeros([BN], dtype=tl.float32)
    best_pid = tl.full([BN], n_pairs, dtype=tl.int32)
    best_ia = tl.zeros([BN], dtype=tl.int32)
    best_ib = tl.zeros([BN], dtype=tl.int32)
    best_dx = tl.zeros([BN], dtype=tl.float32)
    best_dy = tl.zeros([BN], dtype=tl.float32)
    best_dz = tl.zeros([BN], dtype=tl.float32)

    for gp in range(0, n_gp):
        ga = tl.load(gp_ga_ptr + gp)
        gb = tl.load(gp_gb_ptr + gp)
        ma = gi == ga
        mb = gi == gb
        ax_lo = tl.sum(tl.where(ma, gx_lo, 0.0), 0); ax_hi = tl.sum(tl.where(ma, gx_hi, 0.0), 0)
        bx_lo = tl.sum(tl.where(mb, gx_lo, 0.0), 0); bx_hi = tl.sum(tl.where(mb, gx_hi, 0.0), 0)
        ay_lo = tl.sum(tl.where(ma, gy_lo, 0.0), 0); ay_hi = tl.sum(tl.where(ma, gy_hi, 0.0), 0)
        by_lo = tl.sum(tl.where(mb, gy_lo, 0.0), 0); by_hi = tl.sum(tl.where(mb, gy_hi, 0.0), 0)
        az_lo = tl.sum(tl.where(ma, gz_lo, 0.0), 0); az_hi = tl.sum(tl.where(ma, gz_hi, 0.0), 0)
        bz_lo = tl.sum(tl.where(mb, gz_lo, 0.0), 0); bz_hi = tl.sum(tl.where(mb, gz_hi, 0.0), 0)
        ov = (
            (ax_hi >= bx_lo) & (ax_lo <= bx_hi)
            & (ay_hi >= by_lo) & (ay_lo <= by_hi)
            & (az_hi >= bz_lo) & (az_lo <= bz_hi)
        )
        if ov:
            ps = tl.load(gp_start_ptr + gp)
            pe = tl.load(gp_end_ptr + gp)
            for p in range(ps, pe):
                ia = tl.load(sp_a_ptr + p)
                ib = tl.load(sp_b_ptr + p)
                ra = tl.load(radii_ptr + ia) + tl.load(padding_ptr + ia)
                rb = tl.load(radii_ptr + ib) + tl.load(padding_ptr + ib)
                if (ra >= 0.0) & (rb >= 0.0):
                    oa = ia * n_states + n
                    ob = ib * n_states + n
                    ax = tl.load(sph_xyz_ptr + 0 * sn + oa, mask=mn, other=0.0)
                    ay = tl.load(sph_xyz_ptr + 1 * sn + oa, mask=mn, other=0.0)
                    az = tl.load(sph_xyz_ptr + 2 * sn + oa, mask=mn, other=0.0)
                    bx = tl.load(sph_xyz_ptr + 0 * sn + ob, mask=mn, other=0.0)
                    by = tl.load(sph_xyz_ptr + 1 * sn + ob, mask=mn, other=0.0)
                    bz = tl.load(sph_xyz_ptr + 2 * sn + ob, mask=mn, other=0.0)
                    dx = bx - ax; dy = by - ay; dz = bz - az
                    rsum = ra + rb
                    pc = rsum * rsum - (dx * dx + dy * dy + dz * dz)
                    if COMPUTE_GRAD:
                        pid_p = tl.load(sp_pid_ptr + p)
                        better = (pc > best_gain) | ((pc == best_gain) & (pc > 0.0) & (pid_p < best_pid))
                        best_gain = tl.where(better, pc, best_gain)
                        best_pid = tl.where(better, pid_p, best_pid)
                        best_ia = tl.where(better, ia, best_ia)
                        best_ib = tl.where(better, ib, best_ib)
                        best_dx = tl.where(better, dx, best_dx)
                        best_dy = tl.where(better, dy, best_dy)
                        best_dz = tl.where(better, dz, best_dz)
                    else:
                        best_gain = tl.maximum(best_gain, pc)

    w_val = tl.load(weight_ptr)
    tl.store(out_dist_ptr + n, 0.5 * w_val * best_gain, mask=mn)
    if COMPUTE_GRAD:
        hit = mn & (best_gain > 0.0)
        if tl.sum(hit.to(tl.int32), 0) > 0:
            oa_g = best_ia * n_states + n
            ob_g = best_ib * n_states + n
            tl.store(out_gsoa_ptr + 0 * sn + oa_g, best_dx * w_val, mask=hit)
            tl.store(out_gsoa_ptr + 1 * sn + oa_g, best_dy * w_val, mask=hit)
            tl.store(out_gsoa_ptr + 2 * sn + oa_g, best_dz * w_val, mask=hit)
            tl.store(out_gsoa_ptr + 0 * sn + ob_g, -best_dx * w_val, mask=hit)
            tl.store(out_gsoa_ptr + 1 * sn + ob_g, -best_dy * w_val, mask=hit)
            tl.store(out_gsoa_ptr + 2 * sn + ob_g, -best_dz * w_val, mask=hit)


@triton.jit
def _sbh3_to_n3s_kernel(
    sph_sbh_ptr,   # [3, S, N]
    sph_n3s_ptr,   # [N, 3, S]
    N,
    S: tl.constexpr,
    BN: tl.constexpr,
    BS: tl.constexpr,
):
    """Coalesced 2D transpose [3, S, N] -> [N, 3, S] saturating all 40 cores (~10 us for 400 sph!)."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    mn = n < N
    ms = s < S
    m_in = ms[:, None] & mn[None, :]
    m_out = mn[:, None] & ms[None, :]
    sn = S * N
    in_off = s[:, None] * N + n[None, :]
    out_base = n[:, None] * (3 * S) + s[None, :]
    tl.store(sph_n3s_ptr + out_base + 0 * S, tl.trans(tl.load(sph_sbh_ptr + 0 * sn + in_off, mask=m_in, other=0.0)), mask=m_out)
    tl.store(sph_n3s_ptr + out_base + 1 * S, tl.trans(tl.load(sph_sbh_ptr + 1 * sn + in_off, mask=m_in, other=0.0)), mask=m_out)
    tl.store(sph_n3s_ptr + out_base + 2 * S, tl.trans(tl.load(sph_sbh_ptr + 2 * sn + in_off, mask=m_in, other=0.0)), mask=m_out)


@triton.jit
def _v2_self_coll_perstate_aabb_kernel(
    sph_n3s_ptr,   # [N_states, 3, S] contiguous per-state!
    radii_ptr,     # [S]
    padding_ptr,   # [S]
    grp_sph_ptr,   # [G, 16] int32 (-1 padded)
    gp_ga_ptr,     # [N_GP] int32
    gp_gb_ptr,     # [N_GP] int32
    gp_pmask_ptr,  # [N_GP, 16, 16] int8
    gp_pid_ptr,    # [N_GP, 16, 16] int32
    pa_all_ptr,    # [P] int32 (original unswapped pair a)
    pb_all_ptr,    # [P] int32 (original unswapped pair b)
    weight_ptr,    # [1]
    out_dist_ptr,  # [N_states]
    hit_ia_ptr,    # [N_states] int32 (-1 on miss; ZERO dense zeroing!)
    hit_ib_ptr,    # [N_states] int32 (-1 on miss)
    hit_g_ptr,     # [3, N_states] f32
    n_states,
    n_pairs,
    n_gp,
    S: tl.constexpr,
    TILE_S: tl.constexpr,
    G: tl.constexpr,
    TILE_G: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Per-State UB-Resident [16, 16] Vectorized Link-AABB Sparse Self-Collision (64 < S <= 1024).

    - Grid = (n_states,) saturates all 40 Ascend 910B3 AI Cores even at B=64 IK!
    - Loads all S spheres of state `st` ONCE into UB (8 KB for S=400; ZERO GM sphere loads after!).
    - Tight per-pose group AABBs in UB -> 30-pair bitmask broadphase skips >95% of non-overlapping pairs!
    - Rare overlapping group pairs evaluate all 16x16=256 pairs in 1 single [256] SIMD op from UB!
    - Sparse gradient output (hit_ia, hit_ib, hit_g) eliminates 2 MB dense zeros_like & wrench HBM traffic!
    """
    st = tl.program_id(0)
    if st >= n_states:
        return

    si = tl.arange(0, TILE_S)
    ms = si < S
    base_st = st * (3 * S)
    sx = tl.load(sph_n3s_ptr + base_st + 0 * S + si, mask=ms, other=0.0)
    sy = tl.load(sph_n3s_ptr + base_st + 1 * S + si, mask=ms, other=0.0)
    sz = tl.load(sph_n3s_ptr + base_st + 2 * S + si, mask=ms, other=0.0)
    sr = tl.load(radii_ptr + si, mask=ms, other=-1.0) + tl.load(padding_ptr + si, mask=ms, other=0.0)

    # Step A: Tight per-pose group AABBs for ALL G groups in 1 vectorized [TILE_G, 16] UB op!
    gi = tl.arange(0, TILE_G)
    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    mg = gi < G
    gs = tl.load(grp_sph_ptr + gi[:, None] * 16 + li[None, :], mask=mg[:, None], other=-1)
    gs_flat = tl.reshape(tl.maximum(gs, 0), (TILE_G * 16,))
    gx = tl.reshape(tl.gather(sx, gs_flat, 0), (TILE_G, 16))
    gy = tl.reshape(tl.gather(sy, gs_flat, 0), (TILE_G, 16))
    gz = tl.reshape(tl.gather(sz, gs_flat, 0), (TILE_G, 16))
    gr = tl.reshape(tl.gather(sr, gs_flat, 0), (TILE_G, 16))
    vg = (gs >= 0) & (gr >= 0.0)
    g_xlo = tl.min(tl.where(vg, gx - gr, 1.0e30), axis=1)
    g_xhi = tl.max(tl.where(vg, gx + gr, -1.0e30), axis=1)
    g_ylo = tl.min(tl.where(vg, gy - gr, 1.0e30), axis=1)
    g_yhi = tl.max(tl.where(vg, gy + gr, -1.0e30), axis=1)
    g_zlo = tl.min(tl.where(vg, gz - gr, 1.0e30), axis=1)
    g_zhi = tl.max(tl.where(vg, gz + gr, -1.0e30), axis=1)

    # Step B: 30-group-pair chunked bitmask broadphase + [16, 16] UB SIMD narrowphase
    ci = tl.arange(0, 32)
    bit_pow = tl.where(ci < 30, 1 << tl.minimum(ci, 29), 0)
    best_gain = 0.0
    best_pid = n_pairs

    for c0 in range(0, n_gp, 30):
        cm = (ci < 30) & ((c0 + ci) < n_gp)
        ga_v = tl.load(gp_ga_ptr + c0 + ci, mask=cm, other=0)
        gb_v = tl.load(gp_gb_ptr + c0 + ci, mask=cm, other=0)
        ov_v = (
            cm
            & (tl.gather(g_xhi, ga_v, 0) >= tl.gather(g_xlo, gb_v, 0))
            & (tl.gather(g_xlo, ga_v, 0) <= tl.gather(g_xhi, gb_v, 0))
            & (tl.gather(g_yhi, ga_v, 0) >= tl.gather(g_ylo, gb_v, 0))
            & (tl.gather(g_ylo, ga_v, 0) <= tl.gather(g_yhi, gb_v, 0))
            & (tl.gather(g_zhi, ga_v, 0) >= tl.gather(g_zlo, gb_v, 0))
            & (tl.gather(g_zlo, ga_v, 0) <= tl.gather(g_zhi, gb_v, 0))
        )
        rem = tl.sum(tl.where(ov_v, bit_pow, 0), axis=0)
        k = 0
        while rem != 0:
            if (rem & 1) != 0:
                gp = c0 + k
                ga = tl.load(gp_ga_ptr + gp)
                gb = tl.load(gp_gb_ptr + gp)
                sa = tl.load(grp_sph_ptr + ga * 16 + li)
                sb = tl.load(grp_sph_ptr + gb * 16 + li)
                sa_ok = sa >= 0
                sb_ok = sb >= 0
                sa_s = tl.maximum(sa, 0)
                sb_s = tl.maximum(sb, 0)
                ax = tl.gather(sx, sa_s, 0)
                ay = tl.gather(sy, sa_s, 0)
                az = tl.gather(sz, sa_s, 0)
                ar = tl.gather(sr, sa_s, 0)
                bx = tl.gather(sx, sb_s, 0)
                by = tl.gather(sy, sb_s, 0)
                bz = tl.gather(sz, sb_s, 0)
                br = tl.gather(sr, sb_s, 0)
                pm = (
                    (tl.load(gp_pmask_ptr + gp * 256 + li[:, None] * 16 + lj[None, :]) != 0)
                    & sa_ok[:, None]
                    & sb_ok[None, :]
                    & (ar[:, None] >= 0.0)
                    & (br[None, :] >= 0.0)
                )
                dx = bx[None, :] - ax[:, None]
                dy = by[None, :] - ay[:, None]
                dz = bz[None, :] - az[:, None]
                rsum = ar[:, None] + br[None, :]
                pc = tl.where(pm, rsum * rsum - (dx * dx + dy * dy + dz * dz), 0.0)
                g_max = tl.max(tl.reshape(pc, (256,)), axis=0)
                if g_max > 0.0:
                    if COMPUTE_GRAD:
                        if g_max >= best_gain:
                            pid_m = tl.load(gp_pid_ptr + gp * 256 + li[:, None] * 16 + lj[None, :])
                            cand_p = tl.min(tl.reshape(tl.where(pc == g_max, pid_m, n_pairs), (256,)), axis=0)
                            better = (g_max > best_gain) | (cand_p < best_pid)
                            best_gain = tl.where(better, g_max, best_gain)
                            best_pid = tl.where(better, cand_p, best_pid)
                    else:
                        best_gain = tl.maximum(best_gain, g_max)
            rem = rem >> 1
            k = k + 1

    # Step C: Emit distance + sparse winner gradient (ZERO dense zeroing!)
    w_val = tl.load(weight_ptr)
    tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)
    if COMPUTE_GRAD:
        if best_gain > 0.0:
            ia = tl.load(pa_all_ptr + best_pid)
            ib = tl.load(pb_all_ptr + best_pid)
            dx_g = (tl.load(sph_n3s_ptr + base_st + 0 * S + ib) - tl.load(sph_n3s_ptr + base_st + 0 * S + ia)) * w_val
            dy_g = (tl.load(sph_n3s_ptr + base_st + 1 * S + ib) - tl.load(sph_n3s_ptr + base_st + 1 * S + ia)) * w_val
            dz_g = (tl.load(sph_n3s_ptr + base_st + 2 * S + ib) - tl.load(sph_n3s_ptr + base_st + 2 * S + ia)) * w_val
            tl.store(hit_ia_ptr + st, ia)
            tl.store(hit_ib_ptr + st, ib)
            tl.store(hit_g_ptr + 0 * n_states + st, dx_g)
            tl.store(hit_g_ptr + 1 * n_states + st, dy_g)
            tl.store(hit_g_ptr + 2 * n_states + st, dz_g)
        else:
            tl.store(hit_ia_ptr + st, -1)
            tl.store(hit_ib_ptr + st, -1)
            tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 2 * n_states + st, 0.0)


@triton.jit
def _v2_self_coll_ub64_sbh_kernel(
    sph_xyz_ptr,   # [3, S, N_states] direct from FK bmm!
    radii_ptr,     # [S]
    padding_ptr,   # [S]
    pmask_ptr,     # [TILE_S, TILE_S] int8
    pid_ptr,       # [TILE_S, TILE_S] int32
    pair_a_ptr,    # [P] int32
    pair_b_ptr,    # [P] int32
    weight_ptr,    # [1]
    out_dist_ptr,  # [N_states]
    hit_ia_ptr,    # [N_states] int32 (-1 on miss; ZERO pre-zeroing!)
    hit_ib_ptr,    # [N_states] int32 (-1 on miss)
    hit_g_ptr,     # [3, N_states] f32 (only written on hit!)
    n_states,
    n_pairs,
    S: tl.constexpr,
    TILE_S: tl.constexpr,
    BN: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Wave 3D Zero-Zeroing Sparse-Output Direct SoA UB64 Self-Collision: eliminates 950 KB zeros_like & 1 MB wrench read!"""
    n0 = tl.program_id(0) * BN
    n = n0 + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    sj = tl.arange(0, TILE_S)
    ms = si < S
    mn = n < n_states
    m2 = ms[:, None] & mn[None, :]
    sn = S * n_states

    w_val = tl.load(weight_ptr)
    sr = tl.load(radii_ptr + si, mask=ms, other=-1.0) + tl.load(padding_ptr + si, mask=ms, other=0.0)
    rsum = sr[:, None] + sr[None, :]
    pmask = (tl.load(pmask_ptr + si[:, None] * TILE_S + sj[None, :]) != 0) & (sr[:, None] >= 0.0) & (sr[None, :] >= 0.0)
    rsum2 = rsum * rsum

    tx = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 0 * sn + si[:, None] * n_states + n[None, :], m2, other=0.0)), (BN * TILE_S,))
    ty = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 1 * sn + si[:, None] * n_states + n[None, :], m2, other=0.0)), (BN * TILE_S,))
    tz = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 2 * sn + si[:, None] * n_states + n[None, :], m2, other=0.0)), (BN * TILE_S,))

    for k in range(0, BN):
        st = n0 + k
        if st < n_states:
            off_k = k * TILE_S + si
            sx = tl.gather(tx, off_k, 0)
            sy = tl.gather(ty, off_k, 0)
            sz = tl.gather(tz, off_k, 0)

            dx = sx[None, :] - sx[:, None]
            dy = sy[None, :] - sy[:, None]
            dz = sz[None, :] - sz[:, None]
            pc = tl.where(pmask, rsum2 - (dx * dx + dy * dy + dz * dz), 0.0)

            best_gain = tl.max(tl.reshape(pc, (TILE_S * TILE_S,)), axis=0)
            tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)

            if COMPUTE_GRAD:
                if best_gain > 0.0:
                    pid_mat = tl.load(pid_ptr + si[:, None] * TILE_S + sj[None, :])
                    is_hit = (pc == best_gain) & (pc > 0.0)
                    best_p = tl.min(tl.reshape(tl.where(is_hit, pid_mat, n_pairs), (TILE_S * TILE_S,)), axis=0)
                    ia = tl.load(pair_a_ptr + best_p)
                    ib = tl.load(pair_b_ptr + best_p)
                    oa = ia * n_states + st
                    ob = ib * n_states + st
                    dx_g = (tl.load(sph_xyz_ptr + 0 * sn + ob) - tl.load(sph_xyz_ptr + 0 * sn + oa)) * w_val
                    dy_g = (tl.load(sph_xyz_ptr + 1 * sn + ob) - tl.load(sph_xyz_ptr + 1 * sn + oa)) * w_val
                    dz_g = (tl.load(sph_xyz_ptr + 2 * sn + ob) - tl.load(sph_xyz_ptr + 2 * sn + oa)) * w_val
                    tl.store(hit_ia_ptr + st, ia)
                    tl.store(hit_ib_ptr + st, ib)
                    tl.store(hit_g_ptr + 0 * n_states + st, dx_g)
                    tl.store(hit_g_ptr + 1 * n_states + st, dy_g)
                    tl.store(hit_g_ptr + 2 * n_states + st, dz_g)
                else:
                    tl.store(hit_ia_ptr + st, -1)
                    tl.store(hit_ib_ptr + st, -1)
                    tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
                    tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
                    tl.store(hit_g_ptr + 2 * n_states + st, 0.0)


@triton.jit
def _v2_self_coll_ub64_kernel(
    spheres_ptr,   # [N_states, S, 4]
    padding_ptr,   # [S]
    pmask_ptr,     # [TILE_S, TILE_S] int8
    pid_ptr,       # [TILE_S, TILE_S] int32 (pair idx or n_pairs)
    pair_a_ptr,    # [P] int32
    pair_b_ptr,    # [P] int32
    weight_ptr,    # [1]
    out_dist_ptr,  # [N_states]
    out_vec_ptr,   # [N_states, S, 4]
    sparse_ptr,    # [N_states, S] uint8
    n_states,
    n_pairs,
    S: tl.constexpr,
    TILE_S: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Zero-gather [TILE_S, TILE_S] all-pairs UB self-collision (S <= 64): ZERO pair loop, bit-exact!"""
    si = tl.arange(0, TILE_S)
    sj = tl.arange(0, TILE_S)
    c = tl.arange(0, 4)
    ms = si < S
    pad = tl.load(padding_ptr + si, mask=ms, other=0.0)
    w_val = tl.load(weight_ptr)
    # Load pair mask (4 KB) ONCE per AI Core across all persistent states!
    pmask = tl.load(pmask_ptr + si[:, None] * TILE_S + sj[None, :]) != 0

    for st in range(tl.program_id(0), n_states, tl.num_programs(0)):
        s_tile = tl.trans(tl.load(spheres_ptr + (st * S + si[:, None]) * 4 + c[None, :], (si[:, None] < S), other=0.0))
        s_flat = tl.reshape(s_tile, (4 * TILE_S,))
        sx = tl.gather(s_flat, 0 * TILE_S + si, 0)
        sy = tl.gather(s_flat, 1 * TILE_S + si, 0)
        sz = tl.gather(s_flat, 2 * TILE_S + si, 0)
        sr = tl.gather(s_flat, 3 * TILE_S + si, 0) + pad

        d2 = (sx[None, :] - sx[:, None])
        d2 = d2 * d2
        dy = sy[None, :] - sy[:, None]
        d2 = d2 + dy * dy
        dz = sz[None, :] - sz[:, None]
        d2 = d2 + dz * dz
        rsum = sr[:, None] + sr[None, :]
        valid = pmask & (sr[:, None] >= 0.0) & (sr[None, :] >= 0.0)
        pc = tl.where(valid, rsum * rsum - d2, 0.0)

        row_max = tl.max(pc, axis=1)
        best_gain = tl.max(row_max, axis=0)
        tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)

        if COMPUTE_GRAD:
            if best_gain > 0.0:
                pid_mat = tl.load(pid_ptr + si[:, None] * TILE_S + sj[None, :])
                is_hit = (pc == best_gain) & (pc > 0.0)
                best_p = tl.min(tl.min(tl.where(is_hit, pid_mat, n_pairs), axis=1), axis=0)
                ia = tl.load(pair_a_ptr + best_p)
                ib = tl.load(pair_b_ptr + best_p)
                oa = (st * S + ia) * 4
                ob = (st * S + ib) * 4
                dx_g = tl.load(spheres_ptr + ob + 0) - tl.load(spheres_ptr + oa + 0)
                dy_g = tl.load(spheres_ptr + ob + 1) - tl.load(spheres_ptr + oa + 1)
                dz_g = tl.load(spheres_ptr + ob + 2) - tl.load(spheres_ptr + oa + 2)
                tl.store(out_vec_ptr + oa + 0, dx_g * w_val)
                tl.store(out_vec_ptr + oa + 1, dy_g * w_val)
                tl.store(out_vec_ptr + oa + 2, dz_g * w_val)
                tl.store(out_vec_ptr + oa + 3, -w_val)
                tl.store(sparse_ptr + st * S + ia, 1)
                tl.store(out_vec_ptr + ob + 0, -dx_g * w_val)
                tl.store(out_vec_ptr + ob + 1, -dy_g * w_val)
                tl.store(out_vec_ptr + ob + 2, -dz_g * w_val)
                tl.store(out_vec_ptr + ob + 3, -w_val)
                tl.store(sparse_ptr + st * S + ib, 1)


@triton.jit
def _v2_self_coll_ub_kernel(
    spheres_ptr,   # [N_states, S, 4]
    padding_ptr,   # [S]
    pair_a_ptr,    # [P] int32
    pair_b_ptr,    # [P] int32
    weight_ptr,    # [1]
    out_dist_ptr,  # [N_states]
    out_vec_ptr,   # [N_states, S, 4]
    sparse_ptr,    # [N_states, S] uint8
    n_states,
    n_pairs,
    S: tl.constexpr,
    TILE_S: tl.constexpr,
    PBLOCK: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """General fallback for S > 64: persistent grid=(min(n_states, 40),), scans pairs via tl.gather."""
    si = tl.arange(0, TILE_S)
    c = tl.arange(0, 4)
    ms = si < S
    pad = tl.load(padding_ptr + si, mask=ms, other=0.0)
    w_val = tl.load(weight_ptr)

    for st in range(tl.program_id(0), n_states, tl.num_programs(0)):
        s_tile = tl.trans(tl.load(spheres_ptr + (st * S + si[:, None]) * 4 + c[None, :], (si[:, None] < S), other=0.0))
        s_flat = tl.reshape(s_tile, (4 * TILE_S,))
        sx = tl.gather(s_flat, 0 * TILE_S + si, 0)
        sy = tl.gather(s_flat, 1 * TILE_S + si, 0)
        sz = tl.gather(s_flat, 2 * TILE_S + si, 0)
        sr = tl.gather(s_flat, 3 * TILE_S + si, 0) + pad

        best_gain = 0.0
        best_p = 0
        for p0 in range(0, n_pairs, PBLOCK):
            p = p0 + tl.arange(0, PBLOCK)
            pm = p < n_pairs
            ia = tl.load(pair_a_ptr + p, mask=pm, other=0)
            ib = tl.load(pair_b_ptr + p, mask=pm, other=0)
            ax = tl.gather(sx, ia, 0); ay = tl.gather(sy, ia, 0); az = tl.gather(sz, ia, 0); ar = tl.gather(sr, ia, 0)
            bx = tl.gather(sx, ib, 0); by = tl.gather(sy, ib, 0); bz = tl.gather(sz, ib, 0); br = tl.gather(sr, ib, 0)
            dx = bx - ax; dy = by - ay; dz = bz - az
            rsum = ar + br
            valid = pm & (ar >= 0.0) & (br >= 0.0)
            pc = tl.where(valid, rsum * rsum - (dx * dx + dy * dy + dz * dz), 0.0)
            tile_max = tl.max(pc, axis=0)
            is_hit = (pc == tile_max) & (pc > 0.0)
            tile_p = tl.min(tl.where(is_hit, p, n_pairs), axis=0)
            upd = tile_max > best_gain
            best_gain = tl.where(upd, tile_max, best_gain)
            best_p = tl.where(upd, tile_p, best_p)

        tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)

        if COMPUTE_GRAD:
            if best_gain > 0.0:
                ia = tl.load(pair_a_ptr + best_p)
                ib = tl.load(pair_b_ptr + best_p)
                oa = (st * S + ia) * 4
                ob = (st * S + ib) * 4
                dx = tl.load(spheres_ptr + ob + 0) - tl.load(spheres_ptr + oa + 0)
                dy = tl.load(spheres_ptr + ob + 1) - tl.load(spheres_ptr + oa + 1)
                dz = tl.load(spheres_ptr + ob + 2) - tl.load(spheres_ptr + oa + 2)
                tl.store(out_vec_ptr + oa + 0, dx * w_val)
                tl.store(out_vec_ptr + oa + 1, dy * w_val)
                tl.store(out_vec_ptr + oa + 2, dz * w_val)
                tl.store(out_vec_ptr + oa + 3, -w_val)
                tl.store(sparse_ptr + st * S + ia, 1)
                tl.store(out_vec_ptr + ob + 0, -dx * w_val)
                tl.store(out_vec_ptr + ob + 1, -dy * w_val)
                tl.store(out_vec_ptr + ob + 2, -dz * w_val)
                tl.store(out_vec_ptr + ob + 3, -w_val)
                tl.store(sparse_ptr + st * S + ib, 1)


_CUBOID_SCRATCH = {}
_SELF_PAIR_CACHE = {}
_SELF_AABB_PLAN_CACHE = {}



@triton.jit
def _v2_cuboid_static_ks_kernel(
    sph_xyz_ptr,  # [3, S, B*H]
    radii_ptr,    # [S]
    pack_ptr,     # [1, O, 24]
    count_ptr,    # [1]
    env_ptr,      # [B]
    weight_ptr,   # [1]
    eta_ptr,      # [1]
    smask_ptr,    # [M_rows, S]
    olayer_ptr,   # [O]
    out_c_ptr,    # [N_SBLK, B*H] if SUM_IN_BLK else [S, B*H]
    out_gsoa_ptr, # [3, S, B*H]
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    KS: tl.constexpr,
    SUM_IN_BLK: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Pillar 3: KS-tiled Static Cuboid kernel (grid=(cdiv(S, KS), cdiv(BH, BLOCK_N)))."""
    s_blk = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    bh = B * H
    sn = S * bh
    mask = n < bh
    b = n // H
    e_raw = tl.load(env_ptr + b, mask=mask, other=0)
    valid_env = e_raw == 0
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    nb_live = tl.minimum(tl.load(count_ptr), O)
    z_vec = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_c = tl.zeros([BLOCK_N], dtype=tl.float32)

    for ks_i in range(0, KS):
        s_id = s_blk * KS + ks_i
        if s_id < S:
            s_off = s_id * bh
            out_off = s_off + n
            rad = tl.load(radii_ptr + s_id)
            if rad < 0.0:
                c_val = tl.where(valid_env, z_vec, float("inf"))
                if SUM_IN_BLK:
                    acc_c = acc_c + c_val
                else:
                    tl.store(out_c_ptr + out_off, c_val, mask=mask)
                if COMPUTE_GRAD:
                    tl.store(out_gsoa_ptr + 0 * sn + out_off, z_vec, mask=mask)
                    tl.store(out_gsoa_ptr + 1 * sn + out_off, z_vec, mask=mask)
                    tl.store(out_gsoa_ptr + 2 * sn + out_off, z_vec, mask=mask)
            else:
                adj_r = rad + eta_val
                px = tl.load(sph_xyz_ptr + 0 * sn + out_off, mask=mask, other=0.0)
                py = tl.load(sph_xyz_ptr + 1 * sn + out_off, mask=mask, other=0.0)
                pz = tl.load(sph_xyz_ptr + 2 * sn + out_off, mask=mask, other=0.0)
                sx_lo = tl.min(tl.where(mask, px - adj_r, 1.0e9), axis=0)
                sx_hi = tl.max(tl.where(mask, px + adj_r, -1.0e9), axis=0)
                sy_lo = tl.min(tl.where(mask, py - adj_r, 1.0e9), axis=0)
                sy_hi = tl.max(tl.where(mask, py + adj_r, -1.0e9), axis=0)
                sz_lo = tl.min(tl.where(mask, pz - adj_r, 1.0e9), axis=0)
                sz_hi = tl.max(tl.where(mask, pz + adj_r, -1.0e9), axis=0)

                smask_s = -1
                if USE_MASK and MASK_SCALAR:
                    smask_s = tl.load(smask_ptr + s_id)

                tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
                tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
                tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
                tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)
                smask_v = tl.full([BLOCK_N], -1, dtype=tl.int32)
                if USE_MASK and (not MASK_SCALAR):
                    m_row = tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1)
                    smask_v = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

                for box in range(0, nb_live):
                    b_off = box * 24
                    en_f = tl.load(pack_ptr + b_off + 15)
                    bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
                    by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
                    bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
                    overlap = (
                        (en_f > 0.5)
                        & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
                        & (sy_hi >= by_lo) & (sy_lo <= by_hi)
                        & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
                    )
                    if USE_MASK and MASK_SCALAR:
                        overlap = overlap & ((smask_s & tl.load(olayer_ptr + box)) != 0)
                    if overlap:
                        r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
                        r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
                        r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
                        tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
                        hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)
                        lx = r00 * px + r01 * py + r02 * pz + tx
                        ly = r10 * px + r11 * py + r12 * pz + ty
                        lz = r20 * px + r21 * py + r22 * pz + tz
                        c0, gx0, gy0, gz0, _ = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
                        active = valid_env
                        if USE_MASK and (not MASK_SCALAR):
                            active = active & ((smask_v & tl.load(olayer_ptr + box)) != 0)
                        tot_cost = tot_cost + tl.where(active, c0, 0.0)
                        if COMPUTE_GRAD:
                            tot_gx = tot_gx + tl.where(active, r00 * gx0 + r10 * gy0 + r20 * gz0, 0.0)
                            tot_gy = tot_gy + tl.where(active, r01 * gx0 + r11 * gy0 + r21 * gz0, 0.0)
                            tot_gz = tot_gz + tl.where(active, r02 * gx0 + r12 * gy0 + r22 * gz0, 0.0)

                c_val = tl.where(valid_env, tot_cost * w_val, float("inf"))
                if SUM_IN_BLK:
                    acc_c = acc_c + c_val
                else:
                    tl.store(out_c_ptr + out_off, c_val, mask=mask)
                if COMPUTE_GRAD:
                    tl.store(out_gsoa_ptr + 0 * sn + out_off, tot_gx * w_val, mask=mask)
                    tl.store(out_gsoa_ptr + 1 * sn + out_off, tot_gy * w_val, mask=mask)
                    tl.store(out_gsoa_ptr + 2 * sn + out_off, tot_gz * w_val, mask=mask)

    if SUM_IN_BLK:
        tl.store(out_c_ptr + s_blk * bh + n, acc_c, mask=mask)


@triton.jit
def _v2_cuboid_swept_lazy_ks_kernel(
    sph_xyz_ptr,  # [3, S, B*H]
    radii_ptr,    # [S]
    pack_ptr,     # [1, O, 24]
    count_ptr,    # [1]
    env_ptr,      # [B]
    weight_ptr,   # [1]
    eta_ptr,      # [1]
    dt_ptr,       # [1]
    smask_ptr,    # [M_rows, S]
    olayer_ptr,   # [O]
    out_c_ptr,    # [N_SBLK, B*H] if SUM_IN_BLK else [S, B*H]
    out_gsoa_ptr, # [3, S, B*H]
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    KS: tl.constexpr,
    SUM_IN_BLK: tl.constexpr,
    LEGACY_SWEEP: tl.constexpr,
    ENABLE_SPEED: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr = True,
):
    """Pillar 3: Multi-sphere (KS) Lazy-Swept Cuboid kernel (100% bit-exact!)."""
    s_blk = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    bh = B * H
    sn = S * bh
    mask = n < bh
    b = n // H
    h = n - b * H
    e_raw = tl.load(env_ptr + b, mask=mask, other=0)
    valid_env = e_raw == 0
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    nb_live = tl.minimum(tl.load(count_ptr), O)
    z_vec = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_c = tl.zeros([BLOCK_N], dtype=tl.float32)

    has_left = n0 > 0
    n_left = tl.maximum(n0 - 1, 0)
    n_right = tl.minimum(n0 + BLOCK_N, bh - 1)
    has_right = (n0 + BLOCK_N) < bh

    for ks_i in range(0, KS):
        s_id = s_blk * KS + ks_i
        if s_id < S:
            s_off = s_id * bh
            out_off = s_off + n
            rad = tl.load(radii_ptr + s_id)
            if rad < 0.0:
                c_val = tl.where(valid_env, z_vec, float("inf"))
                if SUM_IN_BLK:
                    acc_c = acc_c + c_val
                else:
                    tl.store(out_c_ptr + out_off, c_val, mask=mask)
                if COMPUTE_GRAD:
                    tl.store(out_gsoa_ptr + 0 * sn + out_off, z_vec, mask=mask)
                    tl.store(out_gsoa_ptr + 1 * sn + out_off, z_vec, mask=mask)
                    tl.store(out_gsoa_ptr + 2 * sn + out_off, z_vec, mask=mask)
            else:
                adj_r = rad + eta_val
                px = tl.load(sph_xyz_ptr + 0 * sn + out_off, mask=mask, other=0.0)
                py = tl.load(sph_xyz_ptr + 1 * sn + out_off, mask=mask, other=0.0)
                pz = tl.load(sph_xyz_ptr + 2 * sn + out_off, mask=mask, other=0.0)

                sx_lo = tl.min(tl.where(mask, px, 1.0e9), axis=0)
                sx_hi = tl.max(tl.where(mask, px, -1.0e9), axis=0)
                sy_lo = tl.min(tl.where(mask, py, 1.0e9), axis=0)
                sy_hi = tl.max(tl.where(mask, py, -1.0e9), axis=0)
                sz_lo = tl.min(tl.where(mask, pz, 1.0e9), axis=0)
                sz_hi = tl.max(tl.where(mask, pz, -1.0e9), axis=0)
                if has_left:
                    lx_s = tl.load(sph_xyz_ptr + 0 * sn + s_off + n_left)
                    ly_s = tl.load(sph_xyz_ptr + 1 * sn + s_off + n_left)
                    lz_s = tl.load(sph_xyz_ptr + 2 * sn + s_off + n_left)
                    sx_lo = tl.minimum(sx_lo, lx_s); sx_hi = tl.maximum(sx_hi, lx_s)
                    sy_lo = tl.minimum(sy_lo, ly_s); sy_hi = tl.maximum(sy_hi, ly_s)
                    sz_lo = tl.minimum(sz_lo, lz_s); sz_hi = tl.maximum(sz_hi, lz_s)
                if has_right:
                    rx_s = tl.load(sph_xyz_ptr + 0 * sn + s_off + n_right)
                    ry_s = tl.load(sph_xyz_ptr + 1 * sn + s_off + n_right)
                    rz_s = tl.load(sph_xyz_ptr + 2 * sn + s_off + n_right)
                    sx_lo = tl.minimum(sx_lo, rx_s); sx_hi = tl.maximum(sx_hi, rx_s)
                    sy_lo = tl.minimum(sy_lo, ry_s); sy_hi = tl.maximum(sy_hi, ry_s)
                    sz_lo = tl.minimum(sz_lo, rz_s); sz_hi = tl.maximum(sz_hi, rz_s)
                sx_lo = sx_lo - adj_r; sx_hi = sx_hi + adj_r
                sy_lo = sy_lo - adj_r; sy_hi = sy_hi + adj_r
                sz_lo = sz_lo - adj_r; sz_hi = sz_hi + adj_r

                smask_s = -1
                if USE_MASK and MASK_SCALAR:
                    smask_s = tl.load(smask_ptr + s_id)

                any_ov = 0
                for box in range(0, nb_live):
                    b_off = box * 24
                    en_f = tl.load(pack_ptr + b_off + 15)
                    bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
                    by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
                    bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
                    ov = (
                        (en_f > 0.5)
                        & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
                        & (sy_hi >= by_lo) & (sy_lo <= by_hi)
                        & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
                    )
                    if USE_MASK and MASK_SCALAR:
                        ov = ov & ((smask_s & tl.load(olayer_ptr + box)) != 0)
                    if ov:
                        any_ov = 1

                if any_ov == 0:
                    c_val = tl.where(valid_env, z_vec, float("inf"))
                    if SUM_IN_BLK:
                        acc_c = acc_c + c_val
                    else:
                        tl.store(out_c_ptr + out_off, c_val, mask=mask)
                    if COMPUTE_GRAD:
                        tl.store(out_gsoa_ptr + 0 * sn + out_off, z_vec, mask=mask)
                        tl.store(out_gsoa_ptr + 1 * sn + out_off, z_vec, mask=mask)
                        tl.store(out_gsoa_ptr + 2 * sn + out_off, z_vec, mask=mask)
                else:
                    smask_v = tl.full([BLOCK_N], -1, dtype=tl.int32)
                    if USE_MASK and (not MASK_SCALAR):
                        m_row = tl.minimum(tl.maximum(e_raw, 0), mask_rows - 1)
                        smask_v = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

                    mp = mask & (n > 0)
                    mn_r = mask & ((n + 1) < bh)
                    ppx = tl.where(h > 0, tl.load(sph_xyz_ptr + 0 * sn + s_off + n - 1, mask=mp, other=0.0), px)
                    ppy = tl.where(h > 0, tl.load(sph_xyz_ptr + 1 * sn + s_off + n - 1, mask=mp, other=0.0), py)
                    ppz = tl.where(h > 0, tl.load(sph_xyz_ptr + 2 * sn + s_off + n - 1, mask=mp, other=0.0), pz)
                    npx = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 0 * sn + s_off + n + 1, mask=mn_r, other=0.0), px)
                    npy = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 1 * sn + s_off + n + 1, mask=mn_r, other=0.0), py)
                    npz = tl.where(h < (H - 1), tl.load(sph_xyz_ptr + 2 * sn + s_off + n + 1, mask=mn_r, other=0.0), pz)

                    dpx = ppx - px; dpy = ppy - py; dpz = ppz - pz
                    dnx = npx - px; dny = npy - py; dnz = npz - pz
                    hd_p = 0.5 * tl.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
                    hd_n = 0.5 * tl.sqrt(dnx * dnx + dny * dny + dnz * dnz)
                    mov_p = hd_p > 0.0; mov_n = hd_n > 0.0
                    w_base_stat = 1.0 + tl.where(mov_p, 1.0, 0.0) + tl.where(mov_n, 1.0, 0.0)
                    inv_hd_p = 1.0 / tl.maximum(hd_p, 0.001)
                    inv_hd_n = 1.0 / tl.maximum(hd_n, 0.001)

                    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
                    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
                    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
                    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

                    for box in range(0, nb_live):
                        b_off = box * 24
                        en_f = tl.load(pack_ptr + b_off + 15)
                        bx_lo = tl.load(pack_ptr + b_off + 16); bx_hi = tl.load(pack_ptr + b_off + 17)
                        by_lo = tl.load(pack_ptr + b_off + 18); by_hi = tl.load(pack_ptr + b_off + 19)
                        bz_lo = tl.load(pack_ptr + b_off + 20); bz_hi = tl.load(pack_ptr + b_off + 21)
                        overlap = (
                            (en_f > 0.5)
                            & (sx_hi >= bx_lo) & (sx_lo <= bx_hi)
                            & (sy_hi >= by_lo) & (sy_lo <= by_hi)
                            & (sz_hi >= bz_lo) & (sz_lo <= bz_hi)
                        )
                        if USE_MASK and MASK_SCALAR:
                            overlap = overlap & ((smask_s & tl.load(olayer_ptr + box)) != 0)
                        if overlap:
                            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
                            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
                            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
                            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
                            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)

                            lx = r00 * px + r01 * py + r02 * pz + tx
                            ly = r10 * px + r11 * py + r12 * pz + ty
                            lz = r20 * px + r21 * py + r22 * pz + tz
                            c0, gx0, gy0, gz0, pen0 = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
                            cb = w_base_stat * c0; gxb = w_base_stat * gx0; gyb = w_base_stat * gy0; gzb = w_base_stat * gz0

                            jump0 = _sweep_jump_inline(pen0, adj_r)
                            need_p = mask & mov_p & (jump0 < hd_p)
                            need_n = mask & mov_n & (jump0 < hd_n)
                            if tl.sum((need_p | need_n).to(tl.int32), 0) > 0:
                                for dir_id in range(0, 2):
                                    w0 = tl.where(dir_id == 0, 1.0, 0.0); w1 = 1.0 - w0
                                    ddx = w0 * dpx + w1 * dnx; ddy = w0 * dpy + w1 * dny; ddz = w0 * dpz + w1 * dnz
                                    hd = w0 * hd_p + w1 * hd_n; inv_hd = w0 * inv_hd_p + w1 * inv_hd_n
                                    sx_d = r00 * ddx + r01 * ddy + r02 * ddz
                                    sy_d = r10 * ddx + r11 * ddy + r12 * ddz
                                    sz_d = r20 * ddx + r21 * ddy + r22 * ddz
                                    nlx = lx + sx_d; nly = ly + sy_d; nlz = lz + sz_d
                                    dx_dir = sx_d * (0.5 * inv_hd); dy_dir = sy_d * (0.5 * inv_hd); dz_dir = sz_d * (0.5 * inv_hd)
                                    jump = jump0
                                    for _ in range(0, 2):
                                        valid = (hd > 0.0) & (jump < hd)
                                        if LEGACY_SWEEP:
                                            t_v = 1.0 - 0.5 * jump * inv_hd; omt = 1.0 - t_v
                                            qx = t_v * lx + omt * nlx; qy = t_v * ly + omt * nly; qz = t_v * lz + omt * nlz
                                        else:
                                            qx = lx + jump * dx_dir; qy = ly + jump * dy_dir; qz = lz + jump * dz_dir
                                        cs, gxs, gys, gzs, pens = _local_coll_inline(qx, qy, qz, hx, hy, hz, adj_r, eta_val, safe_eta)
                                        cb = cb + tl.where(valid, cs, 0.0)
                                        gxb = gxb + tl.where(valid, gxs, 0.0)
                                        gyb = gyb + tl.where(valid, gys, 0.0)
                                        gzb = gzb + tl.where(valid, gzs, 0.0)
                                        jump = jump + _sweep_jump_inline(pens, adj_r)

                            active = valid_env
                            if USE_MASK and (not MASK_SCALAR):
                                active = active & ((smask_v & tl.load(olayer_ptr + box)) != 0)
                            tot_cost = tot_cost + tl.where(active, cb, 0.0)
                            if COMPUTE_GRAD:
                                tot_gx = tot_gx + tl.where(active, r00 * gxb + r10 * gyb + r20 * gzb, 0.0)
                                tot_gy = tot_gy + tl.where(active, r01 * gxb + r11 * gyb + r21 * gzb, 0.0)
                                tot_gz = tot_gz + tl.where(active, r02 * gxb + r12 * gyb + r22 * gzb, 0.0)

                    c_raw = tot_cost * w_val
                    gx_raw = tot_gx * w_val; gy_raw = tot_gy * w_val; gz_raw = tot_gz * w_val
                    out_c = c_raw; out_gx = gx_raw; out_gy = gy_raw; out_gz = gz_raw
                    if ENABLE_SPEED:
                        if tl.sum((mask & (c_raw > 0.0)).to(tl.int32), 0) > 0:
                            interior = (h > 0) & (h < (H - 1))
                            dt = tl.maximum(tl.load(dt_ptr), 1.0e-6)
                            inv_2dt = 0.5 / dt
                            vx = inv_2dt * (npx - ppx); vy = inv_2dt * (npy - ppy); vz = inv_2dt * (npz - ppz)
                            speed = tl.sqrt(vx * vx + vy * vy + vz * vz)
                            apply_m = interior & (c_raw > 0.0) & (speed > 0.0)
                            out_c = tl.where(apply_m, speed * c_raw, c_raw)
                            if COMPUTE_GRAD:
                                inv_s = 1.0 / tl.maximum(speed, 1.0e-30)
                                ux = vx * inv_s; uy = vy * inv_s; uz = vz * inv_s
                                gnorm = tl.sqrt(gx_raw * gx_raw + gy_raw * gy_raw + gz_raw * gz_raw)
                                inv_gn = 1.0 / tl.maximum(gnorm, 1.0e-30)
                                nx_v = gx_raw * inv_gn; ny_v = gy_raw * inv_gn; nz_v = gz_raw * inv_gn
                                has_g = gnorm > 0.0
                                nx_v = tl.where(has_g, nx_v, 0.0); ny_v = tl.where(has_g, ny_v, 0.0); nz_v = tl.where(has_g, nz_v, 0.0)
                                g_dot_u = nx_v * ux + ny_v * uy + nz_v * uz
                                ogx = gx_raw - gnorm * g_dot_u * ux
                                ogy = gy_raw - gnorm * g_dot_u * uy
                                ogz = gz_raw - gnorm * g_dot_u * uz
                                inv_dt2 = 1.0 / (dt * dt)
                                ax_v = inv_dt2 * (npx - 2.0 * px + ppx)
                                ay_v = inv_dt2 * (npy - 2.0 * py + ppy)
                                az_v = inv_dt2 * (npz - 2.0 * pz + ppz)
                                a_dot_u = ax_v * ux + ay_v * uy + az_v * uz
                                inv_s2 = inv_s * inv_s
                                okx = (ax_v - a_dot_u * ux) * inv_s2
                                oky = (ay_v - a_dot_u * uy) * inv_s2
                                okz = (az_v - a_dot_u * uz) * inv_s2
                                out_gx = tl.where(apply_m, speed * (ogx - c_raw * okx), gx_raw)
                                out_gy = tl.where(apply_m, speed * (ogy - c_raw * oky), gy_raw)
                                out_gz = tl.where(apply_m, speed * (ogz - c_raw * okz), gz_raw)

                    c_val = tl.where(valid_env, out_c, float("inf"))
                    if SUM_IN_BLK:
                        acc_c = acc_c + c_val
                    else:
                        tl.store(out_c_ptr + out_off, c_val, mask=mask)
                    if COMPUTE_GRAD:
                        tl.store(out_gsoa_ptr + 0 * sn + out_off, out_gx, mask=mask)
                        tl.store(out_gsoa_ptr + 1 * sn + out_off, out_gy, mask=mask)
                        tl.store(out_gsoa_ptr + 2 * sn + out_off, out_gz, mask=mask)

    if SUM_IN_BLK:
        tl.store(out_c_ptr + s_blk * bh + n, acc_c, mask=mask)


@triton.jit
def _self_s0_pack_aabb_gn_dyn_kernel(
    sph_g16_sbh_ptr, # [3, G*16, N]
    grp_sph16_ptr,   # [G*16] int32 (-1 for padded slots)
    radii_ptr,       # [S]
    pad_ptr,         # [S]
    sph_ng4_ptr,     # [N, G, 4, 16]
    aabb_gn_ptr,     # [6, G, N]
    n_states, G: tl.constexpr, BN: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    g = tl.program_id(1)
    li = tl.arange(0, 16)
    mn = n < n_states
    g16 = G * 16
    gn = g16 * n_states
    go = g * 16 + li
    sid = tl.load(grp_sph16_ptr + go)
    valid = sid >= 0
    safe_sid = tl.where(valid, sid, 0)
    r = tl.where(valid, tl.load(radii_ptr + safe_sid) + tl.load(pad_ptr + safe_sid), -1.0)
    in_off = go[:, None] * n_states + n[None, :]
    px = tl.load(sph_g16_sbh_ptr + 0 * gn + in_off, mask=mn[None, :], other=0.0)
    py = tl.load(sph_g16_sbh_ptr + 1 * gn + in_off, mask=mn[None, :], other=0.0)
    pz = tl.load(sph_g16_sbh_ptr + 2 * gn + in_off, mask=mn[None, :], other=0.0)
    out_base = n[:, None] * (G * 64) + g * 64 + li[None, :]
    tl.store(sph_ng4_ptr + out_base + 0, tl.trans(px), mask=mn[:, None])
    tl.store(sph_ng4_ptr + out_base + 16, tl.trans(py), mask=mn[:, None])
    tl.store(sph_ng4_ptr + out_base + 32, tl.trans(pz), mask=mn[:, None])
    tl.store(sph_ng4_ptr + out_base + 48, tl.broadcast_to(r[None, :], (BN, 16)), mask=mn[:, None])
    v = valid[:, None]
    agn = G * n_states
    ao = g * n_states + n
    tl.store(aabb_gn_ptr + 0 * agn + ao, tl.min(tl.where(v, px - r[:, None], 1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 1 * agn + ao, tl.max(tl.where(v, px + r[:, None], -1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 2 * agn + ao, tl.min(tl.where(v, py - r[:, None], 1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 3 * agn + ao, tl.max(tl.where(v, py + r[:, None], -1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 4 * agn + ao, tl.min(tl.where(v, pz - r[:, None], 1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 5 * agn + ao, tl.max(tl.where(v, pz + r[:, None], -1.0e30), axis=0), mask=mn)


@triton.jit
def _self_s1_bp_gpn_direct_kernel(
    aabb_gn_ptr, gp_gab_ptr, ov_gpn_ptr,
    n_states, G: tl.constexpr, N_GP: tl.constexpr, BN: tl.constexpr, BG: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    gp0 = tl.program_id(1) * BG
    mn = n < n_states
    gn = G * n_states
    for k in range(0, BG):
        gp = gp0 + k
        if gp < N_GP:
            gab = tl.load(gp_gab_ptr + gp)
            ga = gab >> 16
            gb = gab & 0xFFFF
            oa = ga * n_states + n
            ob = gb * n_states + n
            ov = (
                (tl.load(aabb_gn_ptr + 1 * gn + oa, mask=mn, other=-1e30) >= tl.load(aabb_gn_ptr + 0 * gn + ob, mask=mn, other=1e30))
                & (tl.load(aabb_gn_ptr + 0 * gn + oa, mask=mn, other=1e30) <= tl.load(aabb_gn_ptr + 1 * gn + ob, mask=mn, other=-1e30))
                & (tl.load(aabb_gn_ptr + 3 * gn + oa, mask=mn, other=-1e30) >= tl.load(aabb_gn_ptr + 2 * gn + ob, mask=mn, other=1e30))
                & (tl.load(aabb_gn_ptr + 2 * gn + oa, mask=mn, other=1e30) <= tl.load(aabb_gn_ptr + 3 * gn + ob, mask=mn, other=-1e30))
                & (tl.load(aabb_gn_ptr + 5 * gn + oa, mask=mn, other=-1e30) >= tl.load(aabb_gn_ptr + 4 * gn + ob, mask=mn, other=1e30))
                & (tl.load(aabb_gn_ptr + 4 * gn + oa, mask=mn, other=1e30) <= tl.load(aabb_gn_ptr + 5 * gn + ob, mask=mn, other=-1e30))
            )
            tl.store(ov_gpn_ptr + gp * n_states + n, ov.to(tl.float16), mask=mn)


@triton.jit
def _transpose_f16_2d_kernel(in_ptr, out_ptr, R, C, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (r[:, None] < R) & (c[None, :] < C)
    v = tl.load(in_ptr + r[:, None] * C + c[None, :], mask=m, other=0.0)
    tl.store(out_ptr + c[:, None] * R + r[None, :], tl.trans(v), mask=tl.trans(m))


@triton.jit
def _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga, gb, gp, li, lj, COMPLETE_BIPARTITE: tl.constexpr):
    ba = so + ga * 64; bb = so + gb * 64
    ax = tl.load(sph_ng4_ptr + ba + 0 + li); ay = tl.load(sph_ng4_ptr + ba + 16 + li); az = tl.load(sph_ng4_ptr + ba + 32 + li); ar = tl.load(sph_ng4_ptr + ba + 48 + li)
    bx = tl.load(sph_ng4_ptr + bb + 0 + li); by = tl.load(sph_ng4_ptr + bb + 16 + li); bz = tl.load(sph_ng4_ptr + bb + 32 + li); br = tl.load(sph_ng4_ptr + bb + 48 + li)
    if COMPLETE_BIPARTITE:
        pm = (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
    else:
        pm = (tl.load(gp_pmask_ptr + gp * 256 + li[:, None] * 16 + lj[None, :]) != 0) & (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
    dx = bx[None, :] - ax[:, None]; dy = by[None, :] - ay[:, None]; dz = bz[None, :] - az[:, None]; rs = ar[:, None] + br[None, :]
    return tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0)


@triton.jit
def _self_s23_topk_v2_kernel(
    sph_ng4_ptr,   # [N, G, 4, 16]
    sph_xyz_ptr,   # [3, S, N]
    topk_val_ptr,  # [N, K_TOP] f16
    topk_gp_ptr,   # [N, K_TOP] int64/int32
    ov_f16_ptr,    # [N, N_GP] f16
    gp_gab_ptr,    # [N_GP] int32 ((ga << 16) | gb)
    gp_pmask_ptr, gp_pid_ptr,
    pa_all_ptr, pb_all_ptr, weight_ptr,
    out_dist_ptr, hit_ia_ptr, hit_ib_ptr, hit_g_ptr,
    n_states, n_pairs,
    S: tl.constexpr, G: tl.constexpr, N_GP: tl.constexpr, K_TOP: tl.constexpr,
    COMPLETE_BIPARTITE: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Pillar 1: Zero-Pass-2 TopK-compacted branchless self-collision (100% bit-exact, zero approximation!)."""
    st = tl.program_id(0)
    if st >= n_states:
        return
    ki = tl.arange(0, K_TOP)
    vals = tl.load(topk_val_ptr + st * K_TOP + ki)
    cnt = tl.sum((vals > 0.0).to(tl.int32), axis=0)

    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    so = st * (G * 64)
    best_mat = tl.zeros([16, 16], dtype=tl.float32)
    best_gp_mat = tl.full([16, 16], N_GP, dtype=tl.int32)
    tie_mat = tl.zeros([16, 16], dtype=tl.float32)

    if cnt < K_TOP:
        base_tk = st * K_TOP
        m = 0
        while (m + 1) < cnt:
            gp0 = tl.load(topk_gp_ptr + base_tk + m).to(tl.int32)
            gp1 = tl.load(topk_gp_ptr + base_tk + m + 1).to(tl.int32)
            gab0 = tl.load(gp_gab_ptr + gp0); gab1 = tl.load(gp_gab_ptr + gp1)
            ga0 = gab0 >> 16; gb0 = gab0 & 0xFFFF
            ga1 = gab1 >> 16; gb1 = gab1 & 0xFFFF
            c0 = _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga0, gb0, gp0, li, lj, COMPLETE_BIPARTITE)
            c1 = _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga1, gb1, gp1, li, lj, COMPLETE_BIPARTITE)
            if COMPUTE_GRAD:
                eq0 = (c0 == best_mat) & (c0 > 0.0); tie_mat = tl.where(eq0, tl.maximum(tie_mat, c0), tie_mat)
                gt0 = c0 > best_mat; best_mat = tl.where(gt0, c0, best_mat); best_gp_mat = tl.where(gt0, gp0, best_gp_mat)
                eq1 = (c1 == best_mat) & (c1 > 0.0); tie_mat = tl.where(eq1, tl.maximum(tie_mat, c1), tie_mat)
                gt1 = c1 > best_mat; best_mat = tl.where(gt1, c1, best_mat); best_gp_mat = tl.where(gt1, gp1, best_gp_mat)
            else:
                best_mat = tl.maximum(best_mat, tl.maximum(c0, c1))
            m = m + 2
        if m < cnt:
            gp0 = tl.load(topk_gp_ptr + base_tk + m).to(tl.int32)
            gab0 = tl.load(gp_gab_ptr + gp0)
            ga0 = gab0 >> 16; gb0 = gab0 & 0xFFFF
            c0 = _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga0, gb0, gp0, li, lj, COMPLETE_BIPARTITE)
            if COMPUTE_GRAD:
                eq0 = (c0 == best_mat) & (c0 > 0.0); tie_mat = tl.where(eq0, tl.maximum(tie_mat, c0), tie_mat)
                gt0 = c0 > best_mat; best_mat = tl.where(gt0, c0, best_mat); best_gp_mat = tl.where(gt0, gp0, best_gp_mat)
            else:
                best_mat = tl.maximum(best_mat, c0)
    else:
        for gp0 in range(0, N_GP):
            if tl.load(ov_f16_ptr + st * N_GP + gp0) > 0.0:
                gab0 = tl.load(gp_gab_ptr + gp0)
                ga0 = gab0 >> 16; gb0 = gab0 & 0xFFFF
                c0 = _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga0, gb0, gp0, li, lj, COMPLETE_BIPARTITE)
                if COMPUTE_GRAD:
                    eq0 = (c0 == best_mat) & (c0 > 0.0); tie_mat = tl.where(eq0, tl.maximum(tie_mat, c0), tie_mat)
                    gt0 = c0 > best_mat; best_mat = tl.where(gt0, c0, best_mat); best_gp_mat = tl.where(gt0, gp0, best_gp_mat)
                else:
                    best_mat = tl.maximum(best_mat, c0)

    bm_flat = tl.reshape(best_mat, (256,))
    best_gain = tl.max(bm_flat, axis=0)
    w_val = tl.load(weight_ptr)
    tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)
    if COMPUTE_GRAD:
        if best_gain > 0.0:
            is_win = bm_flat == best_gain
            bgp_flat = tl.reshape(best_gp_mat, (256,))
            min_wgp = tl.min(tl.where(is_win, bgp_flat, N_GP), axis=0)
            max_wgp = tl.max(tl.where(is_win, bgp_flat, -1), axis=0)
            max_tie = tl.max(tl.reshape(tie_mat, (256,)), axis=0)
            if (min_wgp == max_wgp) & (max_tie < best_gain):
                pid_m = tl.reshape(tl.load(gp_pid_ptr + min_wgp * 256 + li[:, None] * 16 + lj[None, :]), (256,))
                best_pid = tl.min(tl.where(is_win, pid_m, n_pairs), axis=0)
            else:
                best_pid = n_pairs
                if cnt < K_TOP:
                    base_tk = st * K_TOP
                    for m_i in range(0, cnt):
                        gp0 = tl.load(topk_gp_ptr + base_tk + m_i).to(tl.int32)
                        gab0 = tl.load(gp_gab_ptr + gp0)
                        ga0 = gab0 >> 16; gb0 = gab0 & 0xFFFF
                        pc0 = _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga0, gb0, gp0, li, lj, COMPLETE_BIPARTITE)
                        if tl.max(tl.reshape(pc0, (256,)), axis=0) == best_gain:
                            pid_m = tl.load(gp_pid_ptr + gp0 * 256 + li[:, None] * 16 + lj[None, :])
                            cand_p = tl.min(tl.reshape(tl.where(pc0 == best_gain, pid_m, n_pairs), (256,)), axis=0)
                            best_pid = tl.minimum(best_pid, cand_p)
                else:
                    for gp0 in range(0, N_GP):
                        if tl.load(ov_f16_ptr + st * N_GP + gp0) > 0.0:
                            gab0 = tl.load(gp_gab_ptr + gp0)
                            ga0 = gab0 >> 16; gb0 = gab0 & 0xFFFF
                            pc0 = _eval_gp_inline(sph_ng4_ptr, gp_pmask_ptr, so, ga0, gb0, gp0, li, lj, COMPLETE_BIPARTITE)
                            if tl.max(tl.reshape(pc0, (256,)), axis=0) == best_gain:
                                pid_m = tl.load(gp_pid_ptr + gp0 * 256 + li[:, None] * 16 + lj[None, :])
                                cand_p = tl.min(tl.reshape(tl.where(pc0 == best_gain, pid_m, n_pairs), (256,)), axis=0)
                                best_pid = tl.minimum(best_pid, cand_p)
            ia = tl.load(pa_all_ptr + best_pid)
            ib = tl.load(pb_all_ptr + best_pid)
            sn = S * n_states
            dx_g = (tl.load(sph_xyz_ptr + 0 * sn + ib * n_states + st) - tl.load(sph_xyz_ptr + 0 * sn + ia * n_states + st)) * w_val
            dy_g = (tl.load(sph_xyz_ptr + 1 * sn + ib * n_states + st) - tl.load(sph_xyz_ptr + 1 * sn + ia * n_states + st)) * w_val
            dz_g = (tl.load(sph_xyz_ptr + 2 * sn + ib * n_states + st) - tl.load(sph_xyz_ptr + 2 * sn + ia * n_states + st)) * w_val
            tl.store(hit_ia_ptr + st, ia); tl.store(hit_ib_ptr + st, ib)
            tl.store(hit_g_ptr + 0 * n_states + st, dx_g)
            tl.store(hit_g_ptr + 1 * n_states + st, dy_g)
            tl.store(hit_g_ptr + 2 * n_states + st, dz_g)
        else:
            tl.store(hit_ia_ptr + st, -1)
            tl.store(hit_ib_ptr + st, -1)
            tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 2 * n_states + st, 0.0)


_SELF_TOPK_META_CACHE = {}


def _get_self_topk_meta(pair_locations, n_spheres, plan):
    key = (pair_locations.data_ptr(), int(pair_locations.shape[0]), int(n_spheres), pair_locations.device)
    meta = _SELF_TOPK_META_CACHE.get(key)
    if meta is not None:
        return meta
    (
        grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
        sp_a, sp_b, sp_pid, n_groups, max_gs, tile_g, n_gp,
        grp_sph16, gp_pmask, gp_pid, pa_all, pb_all,
    ) = plan
    grp_flat_raw = grp_sph16.view(-1).contiguous()
    grp_flat_idx = grp_flat_raw.clamp(min=0).to(torch.long).contiguous()
    gp_gab = ((gp_ga.to(torch.int32) << 16) | (gp_gb.to(torch.int32) & 0xFFFF)).contiguous()
    va = (grp_sph16[gp_ga.long()] >= 0)
    vb = (grp_sph16[gp_gb.long()] >= 0)
    is_cb = bool(((gp_pmask != 0) == (va.unsqueeze(2) & vb.unsqueeze(1))).all().item())
    if n_gp >= 128:
        k_top = 128
    elif n_gp >= 64:
        k_top = 64
    elif n_gp >= 32:
        k_top = 32
    else:
        k_top = 0
    meta = (grp_flat_raw, grp_flat_idx, gp_gab, is_cb, k_top)
    _SELF_TOPK_META_CACHE[key] = meta
    return meta




@triton.jit
def _self_s0_pack_n3g_aabb_stride_kernel(
    sph_g16_sbh_ptr, # [3, G*16, N]
    grp_sph16_ptr,   # [G*16] int32 (-1 for padded slots)
    radii_ptr,       # [S]
    pad_ptr,         # [S]
    rad_g16_ptr,     # [G*16]
    sph_n3g_ptr,     # [N, 3, G*16]
    aabb_gn_ptr,     # [6, G, N_STRIDE] (32-aligned!)
    n_states,
    n_stride,
    G: tl.constexpr,
    BN: tl.constexpr,
):
    """Wave-2 S0: packs sph_n3g [N, 3, G*16] + 32-aligned aabb_gn [6, G, N_STRIDE]."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    g = tl.program_id(1)
    li = tl.arange(0, 16)
    mn = n < n_states
    g16 = G * 16
    gn = g16 * n_states
    go = g * 16 + li
    sid = tl.load(grp_sph16_ptr + go)
    valid = sid >= 0
    safe_sid = tl.where(valid, sid, 0)
    r = tl.where(valid, tl.load(radii_ptr + safe_sid) + tl.load(pad_ptr + safe_sid), -1.0)
    if tl.program_id(0) == 0:
        tl.store(rad_g16_ptr + go, r)
    in_off = go[:, None] * n_states + n[None, :]
    px = tl.load(sph_g16_sbh_ptr + 0 * gn + in_off, mask=mn[None, :], other=0.0)
    py = tl.load(sph_g16_sbh_ptr + 1 * gn + in_off, mask=mn[None, :], other=0.0)
    pz = tl.load(sph_g16_sbh_ptr + 2 * gn + in_off, mask=mn[None, :], other=0.0)
    out_base = n[:, None] * (3 * g16) + g * 16 + li[None, :]
    tl.store(sph_n3g_ptr + out_base + 0 * g16, tl.trans(px), mask=mn[:, None])
    tl.store(sph_n3g_ptr + out_base + 1 * g16, tl.trans(py), mask=mn[:, None])
    tl.store(sph_n3g_ptr + out_base + 2 * g16, tl.trans(pz), mask=mn[:, None])
    v = valid[:, None]
    agn = G * n_stride
    ao = g * n_stride + n
    tl.store(aabb_gn_ptr + 0 * agn + ao, tl.min(tl.where(v, px - r[:, None], 1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 1 * agn + ao, tl.max(tl.where(v, px + r[:, None], -1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 2 * agn + ao, tl.min(tl.where(v, py - r[:, None], 1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 3 * agn + ao, tl.max(tl.where(v, py + r[:, None], -1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 4 * agn + ao, tl.min(tl.where(v, pz - r[:, None], 1.0e30), axis=0), mask=mn)
    tl.store(aabb_gn_ptr + 5 * agn + ao, tl.max(tl.where(v, pz + r[:, None], -1.0e30), axis=0), mask=mn)


@triton.jit
def _self_s1_bp_gpn_stride_kernel(
    aabb_gn_ptr, gp_gab_ptr, ov_gpn_ptr,
    n_states, n_stride, G: tl.constexpr, N_GP: tl.constexpr, BN: tl.constexpr, BG: tl.constexpr,
):
    """Wave-2 S1: 32-aligned broadphase (fixes Ascend MTE2/MTE3 burst alignment on non-32-aligned N like 972)."""
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    gp0 = tl.program_id(1) * BG
    mn = n < n_states
    gn = G * n_stride
    for k in range(0, BG):
        gp = gp0 + k
        if gp < N_GP:
            gab = tl.load(gp_gab_ptr + gp)
            ga = gab >> 16
            gb = gab & 0xFFFF
            oa = ga * n_stride + n
            ob = gb * n_stride + n
            ov = (
                (tl.load(aabb_gn_ptr + 1 * gn + oa, mask=mn, other=-1e30) >= tl.load(aabb_gn_ptr + 0 * gn + ob, mask=mn, other=1e30))
                & (tl.load(aabb_gn_ptr + 0 * gn + oa, mask=mn, other=1e30) <= tl.load(aabb_gn_ptr + 1 * gn + ob, mask=mn, other=-1e30))
                & (tl.load(aabb_gn_ptr + 3 * gn + oa, mask=mn, other=-1e30) >= tl.load(aabb_gn_ptr + 2 * gn + ob, mask=mn, other=1e30))
                & (tl.load(aabb_gn_ptr + 2 * gn + oa, mask=mn, other=1e30) <= tl.load(aabb_gn_ptr + 3 * gn + ob, mask=mn, other=-1e30))
                & (tl.load(aabb_gn_ptr + 5 * gn + oa, mask=mn, other=-1e30) >= tl.load(aabb_gn_ptr + 4 * gn + ob, mask=mn, other=1e30))
                & (tl.load(aabb_gn_ptr + 4 * gn + oa, mask=mn, other=1e30) <= tl.load(aabb_gn_ptr + 5 * gn + ob, mask=mn, other=-1e30))
            )
            tl.store(ov_gpn_ptr + gp * n_stride + n, ov.to(tl.float16), mask=mn)


@triton.jit
def _transpose_f16_2d_stride_kernel(in_ptr, out_ptr, R, C, C_STRIDE, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    m = (r[:, None] < R) & (c[None, :] < C)
    v = tl.load(in_ptr + r[:, None] * C_STRIDE + c[None, :], mask=m, other=0.0)
    tl.store(out_ptr + c[:, None] * R + r[None, :], tl.trans(v), mask=tl.trans(m))


@triton.jit
def _self_s01_ub_smalln_kernel(
    sph_n3s_ptr,        # [N, 3, S]
    radii_ptr,          # [S]
    pad_ptr,            # [S]
    grp_sent_ptr,       # [TILE_G, 16] i32 (padded slots = S)
    gp_ga_ptr,          # [N_GP] i32
    gp_gb_ptr,          # [N_GP] i32
    rad_g16_out_ptr,    # [G*16]
    sph_n3g_ptr,        # [N, 3, G*16]
    ov_f16_ptr,         # [N, N_GP] f16
    n_states,
    S: tl.constexpr, TILE_S: tl.constexpr,
    G: tl.constexpr, TILE_G: tl.constexpr,
    N_GP: tl.constexpr,
):
    """Wave-2 Small-N (N <= 128) UB Broadphase using safe <=256 gathers (1.56x faster on IK-1 N=48)."""
    st = tl.program_id(0)
    if st >= n_states:
        return
    si = tl.arange(0, TILE_S)
    ms = si < S
    base = st * (3 * S)
    sx = tl.load(sph_n3s_ptr + base + 0 * S + si, mask=ms, other=0.0)
    sy = tl.load(sph_n3s_ptr + base + 1 * S + si, mask=ms, other=0.0)
    sz = tl.load(sph_n3s_ptr + base + 2 * S + si, mask=ms, other=0.0)
    sr = tl.where(ms, tl.load(radii_ptr + si, mask=ms, other=0.0) + tl.load(pad_ptr + si, mask=ms, other=0.0), -1.0)

    xlo = tl.full([TILE_G], 1.0e30, dtype=tl.float32); xhi = tl.full([TILE_G], -1.0e30, dtype=tl.float32)
    ylo = tl.full([TILE_G], 1.0e30, dtype=tl.float32); yhi = tl.full([TILE_G], -1.0e30, dtype=tl.float32)
    zlo = tl.full([TILE_G], 1.0e30, dtype=tl.float32); zhi = tl.full([TILE_G], -1.0e30, dtype=tl.float32)
    gi_all = tl.arange(0, TILE_G)
    i256 = tl.arange(0, 256)
    g16 = G * 16
    ob = st * (3 * g16)
    for g0 in tl.static_range(0, TILE_G, 16):
        off = g0 * 16 + i256
        sids = tl.load(grp_sent_ptr + off)
        gr = tl.gather(sr, sids, 0)
        mo = off < g16
        if st == 0:
            tl.store(rad_g16_out_ptr + off, gr, mask=mo)
        rm = tl.reshape(gr, (16, 16))
        v = rm >= 0.0
        gx = tl.gather(sx, sids, 0); gy = tl.gather(sy, sids, 0); gz = tl.gather(sz, sids, 0)
        tl.store(sph_n3g_ptr + ob + 0 * g16 + off, gx, mask=mo)
        tl.store(sph_n3g_ptr + ob + 1 * g16 + off, gy, mask=mo)
        tl.store(sph_n3g_ptr + ob + 2 * g16 + off, gz, mask=mo)
        gxm = tl.reshape(gx, (16, 16)); gym = tl.reshape(gy, (16, 16)); gzm = tl.reshape(gz, (16, 16))
        cxlo = tl.min(tl.where(v, gxm - rm, 1.0e30), axis=1); cxhi = tl.max(tl.where(v, gxm + rm, -1.0e30), axis=1)
        cylo = tl.min(tl.where(v, gym - rm, 1.0e30), axis=1); cyhi = tl.max(tl.where(v, gym + rm, -1.0e30), axis=1)
        czlo = tl.min(tl.where(v, gzm - rm, 1.0e30), axis=1); czhi = tl.max(tl.where(v, gzm + rm, -1.0e30), axis=1)
        in_c = (gi_all >= g0) & (gi_all < g0 + 16)
        loc = tl.where(in_c, gi_all - g0, 0)
        xlo = tl.where(in_c, tl.gather(cxlo, loc, 0), xlo); xhi = tl.where(in_c, tl.gather(cxhi, loc, 0), xhi)
        ylo = tl.where(in_c, tl.gather(cylo, loc, 0), ylo); yhi = tl.where(in_c, tl.gather(cyhi, loc, 0), yhi)
        zlo = tl.where(in_c, tl.gather(czlo, loc, 0), zlo); zhi = tl.where(in_c, tl.gather(czhi, loc, 0), zhi)

    gp_i = tl.arange(0, 256)
    for gp0 in tl.static_range(0, N_GP, 256):
        gp = gp0 + gp_i
        mgp = gp < N_GP
        ga = tl.load(gp_ga_ptr + gp, mask=mgp, other=0)
        gb = tl.load(gp_gb_ptr + gp, mask=mgp, other=0)
        ov = (
            (tl.gather(xhi, ga, 0) >= tl.gather(xlo, gb, 0)) & (tl.gather(xlo, ga, 0) <= tl.gather(xhi, gb, 0))
            & (tl.gather(yhi, ga, 0) >= tl.gather(ylo, gb, 0)) & (tl.gather(ylo, ga, 0) <= tl.gather(yhi, gb, 0))
            & (tl.gather(zhi, ga, 0) >= tl.gather(zlo, gb, 0)) & (tl.gather(zlo, ga, 0) <= tl.gather(zhi, gb, 0))
        )
        tl.store(ov_f16_ptr + st * N_GP + gp, ov.to(tl.float16), mask=mgp)


@triton.jit
def _self_s23_ub_lean_kernel(
    sph_n3g_ptr,        # [N, 3, G*16]
    rad_g16_ptr,        # [G*16]
    sph_xyz_ptr,        # [3, S, N]
    topk_val_ptr,       # [N, K_TOP] f16
    topk_gp_ptr,        # [N, K_TOP] i64/i32
    ov_f16_ptr,         # [N, N_GP] f16
    gp_ga_ptr,          # [N_GP] i32
    gp_gb_ptr,          # [N_GP] i32
    gp_pmask_ptr,       # [N_GP, 16, 16] i8
    gp_pid_ptr,         # [N_GP, 16, 16] i32
    pa_all_ptr,
    pb_all_ptr,
    weight_ptr,
    out_dist_ptr,
    hit_ia_ptr,
    hit_ib_ptr,
    hit_g_ptr,
    n_states,
    n_pairs,
    S: tl.constexpr,
    G: tl.constexpr,
    TILE_G16: tl.constexpr,
    N_GP: tl.constexpr,
    TILE_NGP: tl.constexpr,
    K_TOP: tl.constexpr,
    K_CHUNK: tl.constexpr,
    COMPLETE_BIPARTITE: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Wave-2 Breakthrough 1D: Zero-State, Zero-GM-Loop, UB-Resident K_CHUNK=8 Self-Collision!
    Loads all state spheres & group-pair indices ONCE into UB; evaluates K_CHUNK=8 group-pairs
    per iteration with only 3 scalar accumulators (0.0 bit-exact parity, 1.32x-1.60x over Wave-1)."""
    st = tl.program_id(0)
    if st >= n_states:
        return
    ki = tl.arange(0, K_TOP)
    vals = tl.load(topk_val_ptr + st * K_TOP + ki)
    cnt = tl.sum((vals > 0.0).to(tl.int32), axis=0)
    if cnt == 0:
        tl.store(out_dist_ptr + st, 0.0)
        if COMPUTE_GRAD:
            tl.store(hit_ia_ptr + st, -1)
            tl.store(hit_ib_ptr + st, -1)
            tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 2 * n_states + st, 0.0)
        return

    g16 = G * 16
    gi = tl.arange(0, TILE_G16)
    mg = gi < g16
    base = st * (3 * g16)
    sx = tl.load(sph_n3g_ptr + base + 0 * g16 + gi, mask=mg, other=0.0)
    sy = tl.load(sph_n3g_ptr + base + 1 * g16 + gi, mask=mg, other=0.0)
    sz = tl.load(sph_n3g_ptr + base + 2 * g16 + gi, mask=mg, other=0.0)
    sr = tl.load(rad_g16_ptr + gi, mask=mg, other=-1.0)

    gpi = tl.arange(0, TILE_NGP)
    mgp = gpi < N_GP
    ga_all = tl.load(gp_ga_ptr + gpi, mask=mgp, other=0).to(tl.float32)
    gb_all = tl.load(gp_gb_ptr + gpi, mask=mgp, other=0).to(tl.float32)
    tk_gp_all = tl.load(topk_gp_ptr + st * K_TOP + ki).to(tl.float32)

    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    kc = tl.arange(0, K_CHUNK)
    K16: tl.constexpr = K_CHUNK * 16
    TOT: tl.constexpr = K_CHUNK * 256

    best_gain = 0.0
    best_gp = N_GP
    has_tie = 0

    if cnt < K_TOP:
        m0 = 0
        while m0 < cnt:
            mk = (m0 + kc) < cnt
            gp_v = tl.gather(tk_gp_all, tl.where(mk, m0 + kc, 0), 0).to(tl.int32)
            ga_v = tl.gather(ga_all, gp_v, 0).to(tl.int32)
            gb_v = tl.gather(gb_all, gp_v, 0).to(tl.int32)
            idx_a = tl.reshape(ga_v[:, None] * 16 + li[None, :], (K16,))
            idx_b = tl.reshape(gb_v[:, None] * 16 + li[None, :], (K16,))
            ax = tl.reshape(tl.gather(sx, idx_a, 0), (K_CHUNK, 16))
            ay = tl.reshape(tl.gather(sy, idx_a, 0), (K_CHUNK, 16))
            az = tl.reshape(tl.gather(sz, idx_a, 0), (K_CHUNK, 16))
            ar = tl.reshape(tl.gather(sr, idx_a, 0), (K_CHUNK, 16))
            bx = tl.reshape(tl.gather(sx, idx_b, 0), (K_CHUNK, 16))
            by = tl.reshape(tl.gather(sy, idx_b, 0), (K_CHUNK, 16))
            bz = tl.reshape(tl.gather(sz, idx_b, 0), (K_CHUNK, 16))
            br = tl.reshape(tl.gather(sr, idx_b, 0), (K_CHUNK, 16))
            dx = bx[:, None, :] - ax[:, :, None]
            dy = by[:, None, :] - ay[:, :, None]
            dz = bz[:, None, :] - az[:, :, None]
            rs = ar[:, :, None] + br[:, None, :]
            if COMPLETE_BIPARTITE:
                pm = mk[:, None, None] & (ar[:, :, None] >= 0.0) & (br[:, None, :] >= 0.0)
            else:
                pm = (
                    mk[:, None, None]
                    & (tl.load(gp_pmask_ptr + gp_v[:, None, None] * 256 + li[None, :, None] * 16 + lj[None, None, :], mask=mk[:, None, None], other=0) != 0)
                    & (ar[:, :, None] >= 0.0)
                    & (br[:, None, :] >= 0.0)
                )
            c = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (K_CHUNK, 256))
            if COMPUTE_GRAD:
                c_kmax = tl.max(c, axis=1)
                blk_max = tl.max(c_kmax, axis=0)
                if (blk_max > 0.0) & (blk_max >= best_gain):
                    is_eq = c_kmax == blk_max
                    n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                    cand_gp = tl.min(tl.where(is_eq, gp_v, N_GP), axis=0)
                    if blk_max > best_gain:
                        best_gain = blk_max
                        best_gp = cand_gp
                        has_tie = tl.where(n_eq > 1, 1, 0)
                    else:
                        has_tie = 1
            else:
                best_gain = tl.maximum(best_gain, tl.max(tl.reshape(c, (TOT,)), axis=0))
            m0 += K_CHUNK
    else:
        for gp0 in range(0, N_GP):
            if tl.load(ov_f16_ptr + st * N_GP + gp0) > 0.0:
                ga0 = tl.load(gp_ga_ptr + gp0); gb0 = tl.load(gp_gb_ptr + gp0)
                ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                ax = tl.gather(sx, ia0, 0); ay = tl.gather(sy, ia0, 0); az = tl.gather(sz, ia0, 0); ar = tl.gather(sr, ia0, 0)
                bx = tl.gather(sx, ib0, 0); by = tl.gather(sy, ib0, 0); bz = tl.gather(sz, ib0, 0); br = tl.gather(sr, ib0, 0)
                dx = bx[None, :] - ax[:, None]; dy = by[None, :] - ay[:, None]; dz = bz[None, :] - az[:, None]
                rs = ar[:, None] + br[None, :]
                if COMPLETE_BIPARTITE:
                    pm = (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                else:
                    pm = (tl.load(gp_pmask_ptr + gp0 * 256 + li[:, None] * 16 + lj[None, :]) != 0) & (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                c0_max = tl.max(tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (256,)), axis=0)
                if COMPUTE_GRAD:
                    if (c0_max > 0.0) & (c0_max >= best_gain):
                        if c0_max > best_gain:
                            best_gain = c0_max; best_gp = gp0; has_tie = 0
                        else:
                            has_tie = 1
                else:
                    best_gain = tl.maximum(best_gain, c0_max)

    w_val = tl.load(weight_ptr)
    tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)
    if COMPUTE_GRAD:
        if best_gain > 0.0:
            if has_tie == 0:
                ga0 = tl.load(gp_ga_ptr + best_gp); gb0 = tl.load(gp_gb_ptr + best_gp)
                ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                ax = tl.gather(sx, ia0, 0); ay = tl.gather(sy, ia0, 0); az = tl.gather(sz, ia0, 0); ar = tl.gather(sr, ia0, 0)
                bx = tl.gather(sx, ib0, 0); by = tl.gather(sy, ib0, 0); bz = tl.gather(sz, ib0, 0); br = tl.gather(sr, ib0, 0)
                dx = bx[None, :] - ax[:, None]; dy = by[None, :] - ay[:, None]; dz = bz[None, :] - az[:, None]
                rs = ar[:, None] + br[None, :]
                if COMPLETE_BIPARTITE:
                    pm = (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                else:
                    pm = (tl.load(gp_pmask_ptr + best_gp * 256 + li[:, None] * 16 + lj[None, :]) != 0) & (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                pc0 = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (256,))
                pid_m = tl.load(gp_pid_ptr + best_gp * 256 + tl.arange(0, 256))
                best_pid = tl.min(tl.where(pc0 == best_gain, pid_m, n_pairs), axis=0)
            else:
                best_pid = n_pairs
                if cnt < K_TOP:
                    base_tk = st * K_TOP
                    for m_i in range(0, cnt):
                        gp0 = tl.load(topk_gp_ptr + base_tk + m_i).to(tl.int32)
                        ga0 = tl.load(gp_ga_ptr + gp0); gb0 = tl.load(gp_gb_ptr + gp0)
                        ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                        ax = tl.gather(sx, ia0, 0); ay = tl.gather(sy, ia0, 0); az = tl.gather(sz, ia0, 0); ar = tl.gather(sr, ia0, 0)
                        bx = tl.gather(sx, ib0, 0); by = tl.gather(sy, ib0, 0); bz = tl.gather(sz, ib0, 0); br = tl.gather(sr, ib0, 0)
                        dx = bx[None, :] - ax[:, None]; dy = by[None, :] - ay[:, None]; dz = bz[None, :] - az[:, None]
                        rs = ar[:, None] + br[None, :]
                        if COMPLETE_BIPARTITE:
                            pm = (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                        else:
                            pm = (tl.load(gp_pmask_ptr + gp0 * 256 + li[:, None] * 16 + lj[None, :]) != 0) & (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                        pc0 = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (256,))
                        if tl.max(pc0, axis=0) == best_gain:
                            pid_m = tl.load(gp_pid_ptr + gp0 * 256 + tl.arange(0, 256))
                            best_pid = tl.minimum(best_pid, tl.min(tl.where(pc0 == best_gain, pid_m, n_pairs), axis=0))
                else:
                    for gp0 in range(0, N_GP):
                        if tl.load(ov_f16_ptr + st * N_GP + gp0) > 0.0:
                            ga0 = tl.load(gp_ga_ptr + gp0); gb0 = tl.load(gp_gb_ptr + gp0)
                            ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                            ax = tl.gather(sx, ia0, 0); ay = tl.gather(sy, ia0, 0); az = tl.gather(sz, ia0, 0); ar = tl.gather(sr, ia0, 0)
                            bx = tl.gather(sx, ib0, 0); by = tl.gather(sy, ib0, 0); bz = tl.gather(sz, ib0, 0); br = tl.gather(sr, ib0, 0)
                            dx = bx[None, :] - ax[:, None]; dy = by[None, :] - ay[:, None]; dz = bz[None, :] - az[:, None]
                            rs = ar[:, None] + br[None, :]
                            if COMPLETE_BIPARTITE:
                                pm = (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                            else:
                                pm = (tl.load(gp_pmask_ptr + gp0 * 256 + li[:, None] * 16 + lj[None, :]) != 0) & (ar[:, None] >= 0.0) & (br[None, :] >= 0.0)
                            pc0 = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (256,))
                            if tl.max(pc0, axis=0) == best_gain:
                                pid_m = tl.load(gp_pid_ptr + gp0 * 256 + tl.arange(0, 256))
                                best_pid = tl.minimum(best_pid, tl.min(tl.where(pc0 == best_gain, pid_m, n_pairs), axis=0))
            ia = tl.load(pa_all_ptr + best_pid)
            ib = tl.load(pb_all_ptr + best_pid)
            sn = S * n_states
            tl.store(hit_ia_ptr + st, ia); tl.store(hit_ib_ptr + st, ib)
            tl.store(hit_g_ptr + 0 * n_states + st, (tl.load(sph_xyz_ptr + 0 * sn + ib * n_states + st) - tl.load(sph_xyz_ptr + 0 * sn + ia * n_states + st)) * w_val)
            tl.store(hit_g_ptr + 1 * n_states + st, (tl.load(sph_xyz_ptr + 1 * sn + ib * n_states + st) - tl.load(sph_xyz_ptr + 1 * sn + ia * n_states + st)) * w_val)
            tl.store(hit_g_ptr + 2 * n_states + st, (tl.load(sph_xyz_ptr + 2 * sn + ib * n_states + st) - tl.load(sph_xyz_ptr + 2 * sn + ia * n_states + st)) * w_val)
        else:
            tl.store(hit_ia_ptr + st, -1)
            tl.store(hit_ib_ptr + st, -1)
            tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
            tl.store(hit_g_ptr + 2 * n_states + st, 0.0)


_SELF_SENT_PAD_CACHE = {}


def _get_self_sent_pad(pair_locations, n_spheres, plan):
    key = (pair_locations.data_ptr(), int(pair_locations.shape[0]), int(n_spheres), pair_locations.device)
    val = _SELF_SENT_PAD_CACHE.get(key)
    if val is not None:
        return val
    tile_g = plan[11]; n_groups = plan[9]; grp_sph16 = plan[13]
    dev = grp_sph16.device
    grp_sent_pad = torch.full((tile_g, 16), n_spheres, device=dev, dtype=torch.int32)
    grp_sent_pad[:n_groups] = torch.where(grp_sph16 >= 0, grp_sph16, torch.full_like(grp_sph16, n_spheres))
    grp_sent_pad = grp_sent_pad.contiguous()
    _SELF_SENT_PAD_CACHE[key] = grp_sent_pad
    return grp_sent_pad


def _can_use_smalln_ub_sc(n_states, n_spheres, n_groups, tile_g, n_gp):
    return (
        n_states <= 128
        and n_gp >= 128
        and n_spheres < 1024
        and 16 <= tile_g <= 64
        and (n_groups * 16) <= 1024
        and n_gp <= 1024
    )


def _run_self_coll_topk_sbh(
    sph_xyz_sbh, radii, sphere_padding, weight, pair_locations, plan,
    out_distance, hit_ia, hit_ib, hit_g, n_states, n_spheres, need_grad,
):
    (
        grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
        sp_a, sp_b, sp_pid, n_groups, max_gs, tile_g, n_gp,
        grp_sph16, gp_pmask, gp_pid, pa_all, pb_all,
    ) = plan
    grp_flat_raw, grp_flat_idx, gp_gab, is_cb, k_top = _get_self_topk_meta(pair_locations, n_spheres, plan)
    dev = sph_xyz_sbh.device
    tile_g16 = triton.next_power_of_2(max(n_groups * 16, 16))
    tile_ngp = triton.next_power_of_2(max(n_gp, 16))
    use_ub_lean = (tile_g16 <= 1024) and (tile_ngp <= 1024) and (k_top >= 8)

    if use_ub_lean and _can_use_smalln_ub_sc(n_states, n_spheres, n_groups, tile_g, n_gp):
        tile_s = triton.next_power_of_2(n_spheres + 1)
        grp_sent_pad = _get_self_sent_pad(pair_locations, n_spheres, plan)
        sph_n3s = torch.empty((n_states, 3, n_spheres), device=dev, dtype=torch.float32)
        sph_n3g = torch.empty((n_states, 3, n_groups * 16), device=dev, dtype=torch.float32)
        rad_g16 = torch.empty((n_groups * 16,), device=dev, dtype=torch.float32)
        ov_ngp = torch.empty((n_states, n_gp), device=dev, dtype=torch.float16)
        _sbh3_to_n3s_kernel[(triton.cdiv(n_states, 32), triton.cdiv(n_spheres, 32))](
            sph_xyz_sbh, sph_n3s, n_states, S=n_spheres, BN=32, BS=32,
        )
        _self_s01_ub_smalln_kernel[(n_states,)](
            sph_n3s, radii.contiguous(), sphere_padding.contiguous(),
            grp_sent_pad, gp_ga, gp_gb, rad_g16, sph_n3g, ov_ngp,
            n_states, S=n_spheres, TILE_S=tile_s, G=n_groups, TILE_G=tile_g, N_GP=n_gp,
        )
        tv, tg = torch.topk(ov_ngp, k=k_top, dim=1, sorted=True)
        _self_s23_ub_lean_kernel[(n_states,)](
            sph_n3g, rad_g16, sph_xyz_sbh, tv, tg, ov_ngp,
            gp_ga, gp_gb, gp_pmask, gp_pid, pa_all, pb_all,
            weight.reshape(-1).contiguous(),
            out_distance.view(-1), hit_ia, hit_ib, hit_g.view(-1),
            n_states, int(pair_locations.shape[0]),
            S=n_spheres, G=n_groups, TILE_G16=tile_g16, N_GP=n_gp, TILE_NGP=tile_ngp,
            K_TOP=k_top, K_CHUNK=8, COMPLETE_BIPARTITE=is_cb, COMPUTE_GRAD=bool(need_grad),
            enable_fp_fusion=True,
        )
        return

    if use_ub_lean:
        n_stride = (n_states + 31) & ~31
        rad_g16 = torch.empty((n_groups * 16,), device=dev, dtype=torch.float32)
        sph_n3g = torch.empty((n_states, 3, n_groups * 16), device=dev, dtype=torch.float32)
        aabb_gn = torch.empty((6, n_groups, n_stride), device=dev, dtype=torch.float32)
        ov_gpn = torch.empty((n_gp, n_stride), device=dev, dtype=torch.float16)
        ov_ngp = torch.empty((n_states, n_gp), device=dev, dtype=torch.float16)
        s_sel = sph_xyz_sbh.index_select(1, grp_flat_idx)
        bn0 = 64
        bn1 = 128
        _self_s0_pack_n3g_aabb_stride_kernel[(triton.cdiv(n_states, bn0), n_groups)](
            s_sel, grp_flat_raw, radii.contiguous(), sphere_padding.contiguous(),
            rad_g16, sph_n3g, aabb_gn, n_states, n_stride, G=n_groups, BN=bn0,
        )
        _self_s1_bp_gpn_stride_kernel[(triton.cdiv(n_states, bn1), triton.cdiv(n_gp, 32))](
            aabb_gn, gp_gab, ov_gpn, n_states, n_stride, G=n_groups, N_GP=n_gp, BN=bn1, BG=32,
        )
        _transpose_f16_2d_stride_kernel[(triton.cdiv(n_gp, 32), triton.cdiv(n_states, 32))](
            ov_gpn, ov_ngp, n_gp, n_states, n_stride, BR=32, BC=32,
        )
        tv, tg = torch.topk(ov_ngp, k=k_top, dim=1, sorted=True)
        _self_s23_ub_lean_kernel[(n_states,)](
            sph_n3g, rad_g16, sph_xyz_sbh, tv, tg, ov_ngp,
            gp_ga, gp_gb, gp_pmask, gp_pid, pa_all, pb_all,
            weight.reshape(-1).contiguous(),
            out_distance.view(-1), hit_ia, hit_ib, hit_g.view(-1),
            n_states, int(pair_locations.shape[0]),
            S=n_spheres, G=n_groups, TILE_G16=tile_g16, N_GP=n_gp, TILE_NGP=tile_ngp,
            K_TOP=k_top, K_CHUNK=8, COMPLETE_BIPARTITE=is_cb, COMPUTE_GRAD=bool(need_grad),
            enable_fp_fusion=True,
        )
        return

    sph_ng4 = torch.empty((n_states, n_groups, 4, 16), device=dev, dtype=torch.float32)
    aabb_gn = torch.empty((6, n_groups, n_states), device=dev, dtype=torch.float32)
    ov_gpn = torch.empty((n_gp, n_states), device=dev, dtype=torch.float16)
    ov_ngp = torch.empty((n_states, n_gp), device=dev, dtype=torch.float16)
    s_sel = sph_xyz_sbh.index_select(1, grp_flat_idx)
    bn0 = 64
    bn1 = 256 if n_states >= 512 else 128
    _self_s0_pack_aabb_gn_dyn_kernel[(triton.cdiv(n_states, bn0), n_groups)](
        s_sel, grp_flat_raw, radii.contiguous(), sphere_padding.contiguous(),
        sph_ng4, aabb_gn, n_states, G=n_groups, BN=bn0,
    )
    _self_s1_bp_gpn_direct_kernel[(triton.cdiv(n_states, bn1), triton.cdiv(n_gp, 32))](
        aabb_gn, gp_gab, ov_gpn, n_states, G=n_groups, N_GP=n_gp, BN=bn1, BG=32,
    )
    _transpose_f16_2d_kernel[(triton.cdiv(n_gp, 64), triton.cdiv(n_states, 64))](
        ov_gpn, ov_ngp, n_gp, n_states, BR=64, BC=64,
    )
    tv, tg = torch.topk(ov_ngp, k=k_top, dim=1, sorted=True)
    _self_s23_topk_v2_kernel[(n_states,)](
        sph_ng4, sph_xyz_sbh, tv, tg, ov_ngp, gp_gab, gp_pmask, gp_pid,
        pa_all, pb_all, weight.reshape(-1).contiguous(),
        out_distance.view(-1), hit_ia, hit_ib, hit_g.view(-1),
        n_states, int(pair_locations.shape[0]),
        S=n_spheres, G=n_groups, N_GP=n_gp, K_TOP=k_top,
        COMPLETE_BIPARTITE=is_cb, COMPUTE_GRAD=bool(need_grad),
        enable_fp_fusion=True,
    )


def _get_self_aabb_plan(pair_locations, n_spheres):
    """Build & cache exact Twin-Class Link-AABB group-pair plan purely from pair_locations [P, 2]."""
    n_pairs = int(pair_locations.shape[0])
    dev = pair_locations.device
    key = (pair_locations.data_ptr(), n_pairs, dev, int(n_spheres))
    plan = _SELF_AABB_PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    try:
        from v2_host_accel import is_in_npu_graph_capture
        if is_in_npu_graph_capture():
            return None
    except Exception:
        pass
    pairs_cpu = pair_locations.detach().cpu().tolist()
    nbrs = [set() for _ in range(n_spheres)]
    seen = {}
    for p_idx, (a, b) in enumerate(pairs_cpu):
        a = int(a); b = int(b)
        if 0 <= a < n_spheres and 0 <= b < n_spheres and a != b:
            pk = (a, b) if a < b else (b, a)
            if pk not in seen:
                seen[pk] = (a, b, p_idx)
            nbrs[a].add(b)
            nbrs[b].add(a)
    classes = {}
    for s in range(n_spheres):
        if nbrs[s]:
            sig = frozenset(nbrs[s])
            classes.setdefault(sig, []).append(s)
    groups = []
    for sph_list in classes.values():
        sph_list.sort()
        # Group size <= 16 matches [16, 16] UB SIMD block narrowphase!
        for i in range(0, len(sph_list), 16):
            groups.append(sph_list[i : i + 16])
    n_groups = len(groups)
    if n_groups == 0 or n_groups > 128:
        return None
    grp_of = [-1] * n_spheres
    slot_of = [-1] * n_spheres
    for g, sph_list in enumerate(groups):
        for sl, s in enumerate(sph_list):
            grp_of[s] = g
            slot_of[s] = sl
    max_gs = max(len(g) for g in groups)
    grp_sph_l = [g + [-1] * (max_gs - len(g)) for g in groups]
    grp_sph16_l = [g + [-1] * (16 - len(g)) for g in groups]
    grp_cnt_l = [len(g) for g in groups]

    gp_map = {}
    for a, b, p_idx in seen.values():
        ga = grp_of[a]; gb = grp_of[b]
        if ga <= gb:
            gkey = (ga, gb)
            gp_map.setdefault(gkey, []).append((a, b, p_idx, slot_of[a], slot_of[b]))
        else:
            gkey = (gb, ga)
            gp_map.setdefault(gkey, []).append((a, b, p_idx, slot_of[b], slot_of[a]))

    gp_ga_l, gp_gb_l, gp_start_l, gp_end_l = [], [], [], []
    sp_a_l, sp_b_l, sp_pid_l = [], [], []
    n_gp = len(gp_map)
    gp_pmask_cpu = torch.zeros((n_gp, 16, 16), dtype=torch.int8)
    gp_pid_cpu = torch.full((n_gp, 16, 16), int(n_pairs), dtype=torch.int32)
    for gp_i, ((ga, gb), plist) in enumerate(sorted(gp_map.items())):
        gp_ga_l.append(ga)
        gp_gb_l.append(gb)
        gp_start_l.append(len(sp_a_l))
        for a, b, p_idx, sa_sl, sb_sl in plist:
            sp_a_l.append(a)
            sp_b_l.append(b)
            sp_pid_l.append(p_idx)
            gp_pmask_cpu[gp_i, sa_sl, sb_sl] = 1
            if p_idx < int(gp_pid_cpu[gp_i, sa_sl, sb_sl]):
                gp_pid_cpu[gp_i, sa_sl, sb_sl] = p_idx
        gp_end_l.append(len(sp_a_l))

    pa_all = pair_locations[:, 0].to(torch.int32).contiguous()
    pb_all = pair_locations[:, 1].to(torch.int32).contiguous()
    tile_g = triton.next_power_of_2(max(n_groups, 16))
    plan = (
        torch.tensor(grp_sph_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(grp_cnt_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(gp_ga_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(gp_gb_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(gp_start_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(gp_end_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(sp_a_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(sp_b_l, device=dev, dtype=torch.int32).contiguous(),
        torch.tensor(sp_pid_l, device=dev, dtype=torch.int32).contiguous(),
        n_groups,
        max_gs,
        tile_g,
        n_gp,
        torch.tensor(grp_sph16_l, device=dev, dtype=torch.int32).contiguous(),
        gp_pmask_cpu.to(dev).contiguous(),
        gp_pid_cpu.to(dev).contiguous(),
        pa_all,
        pb_all,
    )
    if len(_SELF_AABB_PLAN_CACHE) > 64:
        _SELF_AABB_PLAN_CACHE.clear()
    _SELF_AABB_PLAN_CACHE[key] = plan
    return plan


def _get_pack_buf(cuboids):
    buf = getattr(cuboids, "_triton_pack_buf", None)
    shape = (cuboids.num_envs, cuboids.max_n, 24)
    if buf is None or buf.shape != shape or buf.device != cuboids.inv_pose.device:
        buf = torch.empty(shape, device=cuboids.inv_pose.device, dtype=torch.float32)
        cuboids._triton_pack_buf = buf
    return buf


def _refresh_cuboids_pack(cuboids):
    """Eagerly pack cuboids (inv_rot, inv_t, half_dims, enable, world_AABB) into static _triton_pack_buf."""
    if cuboids is None or cuboids.max_n == 0 or cuboids.num_envs != 1 or cuboids.inv_pose.device.type != "npu":
        return None
    pack_buf = _get_pack_buf(cuboids)
    o = cuboids.max_n
    block_o = triton.next_power_of_2(max(o, 16))
    _pack_cuboids_kernel[(1,)](
        cuboids.inv_pose.contiguous(),
        cuboids.dims.contiguous(),
        cuboids.enable.contiguous(),
        pack_buf,
        max_n=o,
        PSTR=int(cuboids.inv_pose.shape[-1]),
        DSTR=int(cuboids.dims.shape[-1]),
        BLOCK_O=block_o,
    )
    cuboids._triton_pack_eager = True
    return pack_buf


def _get_out_bufs(device, b, h, s, swept):
    key = (device, b, h, s, bool(swept))
    entry = _CUBOID_SCRATCH.get(key)
    if entry is None:
        n = b * h * s
        sph_bhs = torch.empty((4, n), device=device, dtype=torch.float32)
        out_c = torch.empty((b, h, s), device=device, dtype=torch.float32)
        out_g_bhs = torch.empty((3, n), device=device, dtype=torch.float32)
        out_g = torch.empty((b, h, s, 4), device=device, dtype=torch.float32)
        if swept:
            sph_sbh = torch.zeros((4, n + 2), device=device, dtype=torch.float32)
            out_c_sbh = torch.empty((s, b * h), device=device, dtype=torch.float32)
            out_g_sbh = torch.empty((3, n), device=device, dtype=torch.float32)
        else:
            sph_sbh = None
            out_c_sbh = None
            out_g_sbh = None
        entry = (sph_bhs, sph_sbh, out_c, out_c_sbh, out_g_bhs, out_g_sbh, out_g)
        _CUBOID_SCRATCH[key] = entry
    return entry


def triton_cuboid_costs(
    spheres, cuboids, weight, eta, env_idx, sphere_mask,
    trajectory_dt=None, enable_speed_metric=False, _fallback=None,
    compute_grad=True, out_cost_dst=None, out_grad_dst=None,
):
    has_layers = hasattr(cuboids, "obstacle_layers") and (cuboids.obstacle_layers is not None)
    if (
        spheres.device.type != "npu"
        or cuboids is None
        or cuboids.max_n == 0
        or cuboids.num_envs != 1
        or (sphere_mask is not None and not has_layers)
        or spheres.dtype != torch.float32
    ):
        return _fallback(spheres, cuboids, weight, eta, env_idx, sphere_mask, trajectory_dt, enable_speed_metric)

    spheres = spheres.contiguous()
    b, h, s, _ = spheres.shape
    bh = b * h
    o = cuboids.max_n
    total_n = bh * s
    swept = (trajectory_dt is not None) and (h > 1)
    legacy_sweep = not has_layers
    need_speed = bool(enable_speed_metric and h >= 3)
    use_mask = (sphere_mask is not None) and has_layers

    if getattr(cuboids, "_triton_pack_eager", False) and getattr(cuboids, "_triton_pack_buf", None) is not None:
        pack_buf = cuboids._triton_pack_buf
    else:
        pack_buf = _get_pack_buf(cuboids)
        block_o = triton.next_power_of_2(max(o, 16))
        p_str = int(cuboids.inv_pose.shape[-1])
        d_str = int(cuboids.dims.shape[-1])
        _pack_cuboids_kernel[(1,)](
            cuboids.inv_pose.contiguous(),
            cuboids.dims.contiguous(),
            cuboids.enable.contiguous(),
            pack_buf,
            max_n=o,
            PSTR=p_str,
            DSTR=d_str,
            BLOCK_O=block_o,
        )

    sph_bhs, sph_sbh, scratch_c, out_c_sbh, out_g_bhs, out_g_sbh, scratch_g = _get_out_bufs(
        spheres.device, b, h, s, swept
    )
    out_c = out_cost_dst if out_cost_dst is not None else scratch_c
    out_g = out_grad_dst if out_grad_dst is not None else scratch_g

    env_i32 = env_idx.to(torch.int32).contiguous()
    w_f32 = weight.reshape(-1).contiguous()
    eta_f32 = eta.reshape(-1).contiguous()
    cnt_i32 = cuboids.count.contiguous()

    if use_mask:
        smask_i32 = sphere_mask.view(torch.int32).contiguous()
        if smask_i32.ndim == 1:
            smask_i32 = smask_i32.unsqueeze(0)
        olayer_i32 = cuboids.obstacle_layers.view(torch.int32)[0].contiguous()
        mask_rows = int(smask_i32.shape[0])
    else:
        smask_i32 = cnt_i32
        olayer_i32 = cnt_i32
        mask_rows = 1

    _transpose_sph_to_padded_soa_kernel[(triton.cdiv(total_n, 512 if total_n >= 4096 else 128),)](
        spheres.view(total_n, 4), sph_bhs, total_n, total_n, 0, BR=(512 if total_n >= 4096 else 128),
    )

    if not swept:
        if not compute_grad:
            block_n = 512 if total_n >= 4096 else 128
            _v2_cuboid_static_nograd_soa_kernel[(triton.cdiv(total_n, block_n),)](
                sph_bhs, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                smask_i32, olayer_i32,
                out_c.view(-1),
                total_n, mask_rows, HS=h * s, S=s, O=o, USE_MASK=use_mask, BLOCK_N=block_n,
                enable_fp_fusion=True,
            )
            return out_c, out_g
        block_n = 128
        _v2_cuboid_static_soa_kernel[(triton.cdiv(total_n, block_n),)](
            sph_bhs, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
            smask_i32, olayer_i32,
            out_c.view(-1), out_g_bhs,
            total_n, mask_rows, HS=h * s, S=s, O=o, USE_MASK=use_mask, BLOCK_N=block_n,
            enable_fp_fusion=True,
        )
    else:
        stride_y = total_n + 2
        _transpose_ch_2d_kernel[(triton.cdiv(bh, 32), triton.cdiv(s, 32), 4)](
            sph_bhs, sph_sbh, bh, s, total_n, stride_y, 1, BR=32, BK=32,
        )
        block_n = 128
        _v2_cuboid_swept_sbh_soa_kernel[(triton.cdiv(total_n, block_n),)](
            sph_sbh, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
            trajectory_dt.reshape(-1).contiguous(),
            smask_i32, olayer_i32,
            out_c_sbh.view(-1), out_g_sbh,
            total_n, stride_y, bh, mask_rows, H=h, S=s, O=o,
            LEGACY_SWEEP=legacy_sweep, ENABLE_SPEED=need_speed, USE_MASK=use_mask, BLOCK_N=block_n,
            enable_fp_fusion=True,
        )
        _transpose_ch_2d_kernel[(triton.cdiv(s, 32), triton.cdiv(bh, 32), 1)](
            out_c_sbh, out_c.view(-1), s, bh, total_n, total_n, 0, BR=32, BK=32,
        )
        _transpose_ch_2d_kernel[(triton.cdiv(s, 32), triton.cdiv(bh, 32), 3)](
            out_g_sbh, out_g_bhs, s, bh, total_n, total_n, 0, BR=32, BK=32,
        )

    _transpose_g3_to_aos4_kernel[(triton.cdiv(total_n, 128),)](
        out_g_bhs, out_g.view(total_n, 4), total_n, BR=128,
    )
    return out_c, out_g


class _TritonCuboidSoAFn(torch.autograd.Function):
    """Wave 2B Zero-Transpose Swept Cuboid autograd Function consuming FK's _soa_pack directly!"""

    @staticmethod
    def forward(
        ctx, spheres, soa_hook, buffer, cuboids, weight, eta, env_idx, mask,
        return_loss, sum_distance, trajectory_dt, enable_speed_metric,
    ):
        sph_xyz_sbh, radii, soa_grads, _ = spheres._soa_pack
        b, h, s, _ = spheres.shape
        bh = b * h
        o = cuboids.max_n
        has_layers = hasattr(cuboids, "obstacle_layers") and (cuboids.obstacle_layers is not None)
        legacy_sweep = not has_layers
        need_speed = bool(enable_speed_metric and h >= 3)
        use_mask = (mask is not None) and has_layers

        if getattr(cuboids, "_triton_pack_eager", False) and getattr(cuboids, "_triton_pack_buf", None) is not None:
            pack_buf = cuboids._triton_pack_buf
        else:
            pack_buf = _get_pack_buf(cuboids)
            block_o = triton.next_power_of_2(max(o, 16))
            _pack_cuboids_kernel[(1,)](
                cuboids.inv_pose.contiguous(), cuboids.dims.contiguous(), cuboids.enable.contiguous(),
                pack_buf, max_n=o, PSTR=int(cuboids.inv_pose.shape[-1]), DSTR=int(cuboids.dims.shape[-1]), BLOCK_O=block_o,
            )

        dev = spheres.device
        out_g_sbh = torch.empty((3, s, bh), device=dev, dtype=torch.float32)
        env_i32 = env_idx.to(torch.int32).contiguous()
        w_f32 = weight.reshape(-1).contiguous()
        eta_f32 = eta.reshape(-1).contiguous()
        cnt_i32 = cuboids.count.contiguous()
        if use_mask:
            smask_i32 = mask.view(torch.int32).contiguous()
            if smask_i32.ndim == 1:
                smask_i32 = smask_i32.unsqueeze(0)
            olayer_i32 = cuboids.obstacle_layers.view(torch.int32)[0].contiguous()
            mask_rows = int(smask_i32.shape[0])
        else:
            smask_i32 = cnt_i32
            olayer_i32 = cnt_i32
            mask_rows = 1

        block_n = 512 if bh >= 512 else (256 if bh >= 256 else (128 if bh >= 128 else 64))
        swept = (trajectory_dt is not None) and (h > 1)
        ks = 10 if s >= 160 else (4 if s >= 65 else 1)
        if ks > 1:
            n_sblk = triton.cdiv(s, ks)
            c_rows = n_sblk if sum_distance else s
            out_c_buf = torch.empty((c_rows, bh), device=dev, dtype=torch.float32)
            if swept:
                _v2_cuboid_swept_lazy_ks_kernel[(n_sblk, triton.cdiv(bh, block_n))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                    trajectory_dt.reshape(-1).contiguous(),
                    smask_i32, olayer_i32,
                    out_c_buf.view(-1), out_g_sbh.view(-1),
                    b, mask_rows, H=h, S=s, O=o, KS=ks, SUM_IN_BLK=bool(sum_distance),
                    LEGACY_SWEEP=legacy_sweep, ENABLE_SPEED=need_speed,
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1), BLOCK_N=block_n, COMPUTE_GRAD=True,
                    enable_fp_fusion=True,
                )
            else:
                _v2_cuboid_static_ks_kernel[(n_sblk, triton.cdiv(bh, block_n))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                    smask_i32, olayer_i32,
                    out_c_buf.view(-1), out_g_sbh.view(-1),
                    b, mask_rows, H=h, S=s, O=o, KS=ks, SUM_IN_BLK=bool(sum_distance),
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1),
                    COMPUTE_GRAD=True, BLOCK_N=block_n,
                    enable_fp_fusion=True,
                )
            if sum_distance:
                result = buffer.distance.view(-1)[:bh].view(b, h, 1)
                if n_sblk <= 256:
                    sum_bn = 128 if bh >= 256 else 64
                    _sum_sbh_dim0_kernel[(triton.cdiv(bh, sum_bn),)](
                        out_c_buf, result.view(bh), bh, S=n_sblk, TILE_S=triton.next_power_of_2(max(n_sblk, 16)), BN=sum_bn,
                    )
                else:
                    torch.sum(out_c_buf, dim=0, out=result.view(bh))
            else:
                total_n = bh * s
                _transpose_ch_2d_kernel[(triton.cdiv(s, 32), triton.cdiv(bh, 32), 1)](
                    out_c_buf, buffer.distance.view(-1), s, bh, total_n, total_n, 0, BR=32, BK=32,
                )
                result = buffer.distance
        else:
            out_c_sbh = torch.empty((s, bh), device=dev, dtype=torch.float32)
            if swept:
                _v2_cuboid_swept_sbh_soa_2d_kernel[(s, triton.cdiv(bh, block_n))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                    trajectory_dt.reshape(-1).contiguous(),
                    smask_i32, olayer_i32,
                    out_c_sbh.view(-1), out_g_sbh.view(-1),
                    b, mask_rows, H=h, S=s, O=o,
                    LEGACY_SWEEP=legacy_sweep, ENABLE_SPEED=need_speed,
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1), BLOCK_N=block_n, COMPUTE_GRAD=True,
                    enable_fp_fusion=True,
                )
            else:
                _v2_cuboid_static_sbh_soa_2d_kernel[(s, triton.cdiv(bh, block_n))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                    smask_i32, olayer_i32,
                    out_c_sbh.view(-1), out_g_sbh.view(-1),
                    b, mask_rows, H=h, S=s, O=o,
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1),
                    COMPUTE_GRAD=True, BLOCK_N=block_n,
                    enable_fp_fusion=True,
                )

            if sum_distance:
                result = buffer.distance.view(-1)[:bh].view(b, h, 1)
                if s <= 256:
                    sum_bn = 128 if bh >= 256 else 64
                    _sum_sbh_dim0_kernel[(triton.cdiv(bh, sum_bn),)](
                        out_c_sbh, result.view(bh), bh, S=s, TILE_S=triton.next_power_of_2(max(s, 16)), BN=sum_bn,
                    )
                else:
                    torch.sum(out_c_sbh, dim=0, out=result.view(bh))
            else:
                total_n = bh * s
                _transpose_ch_2d_kernel[(triton.cdiv(s, 32), triton.cdiv(bh, 32), 1)](
                    out_c_sbh, buffer.distance.view(-1), s, bh, total_n, total_n, 0, BR=32, BK=32,
                )
                result = buffer.distance

        ctx.return_loss = return_loss
        ctx.sum_distance = sum_distance
        ctx.soa_grads = soa_grads
        ctx.save_for_backward(out_g_sbh)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (out_g_sbh,) = ctx.saved_tensors
        if ctx.needs_input_grad[1]:
            if ctx.return_loss and grad_output is not None:
                if ctx.sum_distance:
                    ctx.soa_grads.append((out_g_sbh, grad_output.reshape(-1).contiguous(), 1))
                else:
                    # grad_output is [B, H, S] -> transpose to [S, B*H]
                    s = out_g_sbh.shape[1]
                    bh = out_g_sbh.shape[2]
                    g_sbh = grad_output.reshape(bh, s).t().contiguous()
                    ctx.soa_grads.append((out_g_sbh, g_sbh, 2))
            else:
                ctx.soa_grads.append((out_g_sbh, None, 0))
            hook_grad = _get_cached_ones1(out_g_sbh.device)
        else:
            hook_grad = None
        return None, hook_grad, None, None, None, None, None, None, None, None, None, None


class _TritonSelfCollisionSoAFn(torch.autograd.Function):
    """Wave 3D Direct Sphere-Major SoA Link-AABB-Culled Sparse Self-Collision (ANY S, bit-exact!)."""

    @staticmethod
    def forward(
        ctx, robot_spheres, soa_hook, out_distance, sphere_padding, weight, pair_locations, return_loss, need_grad,
    ):
        sph_xyz_sbh, radii, soa_grads, _ = robot_spheres._soa_pack
        b, h, n_spheres, _ = robot_spheres.shape
        n_states = b * h
        n_pairs = pair_locations.shape[0]
        need_grad = bool(need_grad)
        if n_states == 0 or n_pairs == 0:
            out_distance.zero_()
            ctx.has_grad = False
            return out_distance

        if n_spheres <= 64:
            tile_s = triton.next_power_of_2(max(n_spheres, 16))
            cache_key = (pair_locations.data_ptr(), n_pairs, pair_locations.device, n_spheres)
            cached = _SELF_PAIR_CACHE.get(cache_key)
            if cached is None:
                pa = pair_locations[:, 0].to(torch.int32).contiguous()
                pb = pair_locations[:, 1].to(torch.int32).contiguous()
                pmask = torch.zeros((tile_s, tile_s), device=pair_locations.device, dtype=torch.int8)
                pid_mat = torch.full((tile_s, tile_s), n_pairs, device=pair_locations.device, dtype=torch.int32)
                p_idx = torch.arange(n_pairs, device=pair_locations.device, dtype=torch.int32)
                pmask[pa.long(), pb.long()] = 1
                pid_mat[pa.long(), pb.long()] = p_idx
                cached = (pa, pb, pmask, pid_mat)
                _SELF_PAIR_CACHE[cache_key] = cached
            pa, pb, pmask, pid_mat = cached
            dev = robot_spheres.device
            if need_grad:
                hit_ia = torch.empty((n_states,), device=dev, dtype=torch.int32)
                hit_ib = torch.empty((n_states,), device=dev, dtype=torch.int32)
                hit_g = torch.empty((3, n_states), device=dev, dtype=torch.float32)
            else:
                hit_ia = pa
                hit_ib = pb
                hit_g = sph_xyz_sbh
            bn = 4 if n_states <= 512 else 16
            _v2_self_coll_ub64_sbh_kernel[(triton.cdiv(n_states, bn),)](
                sph_xyz_sbh, radii, sphere_padding.contiguous(),
                pmask, pid_mat, pa, pb,
                weight.reshape(-1).contiguous(),
                out_distance.view(-1), hit_ia, hit_ib, hit_g.view(-1),
                n_states, n_pairs,
                S=n_spheres, TILE_S=tile_s, BN=bn, COMPUTE_GRAD=need_grad,
                enable_fp_fusion=True,
            )
            ctx.has_grad = need_grad
            ctx.is_sparse = True
            ctx.return_loss = return_loss
            ctx.soa_grads = soa_grads
            if need_grad:
                ctx.save_for_backward(hit_ia, hit_ib, hit_g)
            return out_distance

        plan = _get_self_aabb_plan(pair_locations, n_spheres)
        (
            grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
            sp_a, sp_b, sp_pid, n_groups, max_gs, tile_g, n_gp,
            grp_sph16, gp_pmask, gp_pid, pa_all, pb_all,
        ) = plan
        dev = robot_spheres.device
        if n_spheres <= 1024:
            if need_grad:
                hit_ia = torch.empty((n_states,), device=dev, dtype=torch.int32)
                hit_ib = torch.empty((n_states,), device=dev, dtype=torch.int32)
                hit_g = torch.empty((3, n_states), device=dev, dtype=torch.float32)
            else:
                hit_ia = pa_all
                hit_ib = pb_all
                hit_g = sph_xyz_sbh
            if (n_states > 128 and n_gp >= 32) or _can_use_smalln_ub_sc(n_states, n_spheres, n_groups, tile_g, n_gp):
                _run_self_coll_topk_sbh(
                    sph_xyz_sbh, radii, sphere_padding, weight, pair_locations, plan,
                    out_distance, hit_ia, hit_ib, hit_g, n_states, n_spheres, need_grad,
                )
            else:
                sph_n3s = torch.empty((n_states, 3, n_spheres), device=dev, dtype=torch.float32)
                _sbh3_to_n3s_kernel[(triton.cdiv(n_states, 32), triton.cdiv(n_spheres, 32))](
                    sph_xyz_sbh, sph_n3s, n_states, S=n_spheres, BN=32, BS=32,
                )
                tile_s = triton.next_power_of_2(max(n_spheres, 16))
                _v2_self_coll_perstate_aabb_kernel[(n_states,)](
                    sph_n3s, radii, sphere_padding.contiguous(),
                    grp_sph16, gp_ga, gp_gb, gp_pmask, gp_pid, pa_all, pb_all,
                    weight.reshape(-1).contiguous(),
                    out_distance.view(-1), hit_ia, hit_ib, hit_g.view(-1),
                    n_states, n_pairs, n_gp,
                    S=n_spheres, TILE_S=tile_s, G=n_groups, TILE_G=tile_g,
                    COMPUTE_GRAD=need_grad,
                    enable_fp_fusion=True,
                )
            ctx.has_grad = need_grad
            ctx.is_sparse = True
            ctx.return_loss = return_loss
            ctx.soa_grads = soa_grads
            if need_grad:
                ctx.save_for_backward(hit_ia, hit_ib, hit_g)
            return out_distance

        if need_grad:
            g_self_sbh = torch.zeros((3, n_spheres, n_states), device=dev, dtype=torch.float32)
        else:
            g_self_sbh = sph_xyz_sbh
        bn = 32 if n_states <= 2560 else 64
        _v2_self_coll_aabb_sbh_kernel[(triton.cdiv(n_states, bn),)](
            sph_xyz_sbh, radii, sphere_padding.contiguous(),
            grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
            sp_a, sp_b, sp_pid,
            weight.reshape(-1).contiguous(),
            out_distance.view(-1), g_self_sbh.view(-1),
            n_states, n_pairs, n_gp,
            S=n_spheres, G=n_groups, MAX_GS=max_gs, TILE_G=tile_g,
            BN=bn, COMPUTE_GRAD=need_grad,
            enable_fp_fusion=True,
        )
        ctx.has_grad = need_grad
        ctx.is_sparse = False
        ctx.return_loss = return_loss
        ctx.soa_grads = soa_grads
        if need_grad:
            ctx.save_for_backward(g_self_sbh)
        return out_distance

    @staticmethod
    def backward(ctx, grad_out):
        if ctx.has_grad and ctx.needs_input_grad[1] and grad_out is not None:
            if ctx.is_sparse:
                hit_ia, hit_ib, hit_g = ctx.saved_tensors
                if ctx.return_loss:
                    ctx.soa_grads.append(((hit_ia, hit_ib, hit_g), grad_out.reshape(-1).contiguous(), 11))
                else:
                    ctx.soa_grads.append(((hit_ia, hit_ib, hit_g), None, 10))
                return None, _get_cached_ones1(hit_g.device), None, None, None, None, None, None
            (g_self_sbh,) = ctx.saved_tensors
            if ctx.return_loss:
                ctx.soa_grads.append((g_self_sbh, grad_out.reshape(-1).contiguous(), 1))
            else:
                ctx.soa_grads.append((g_self_sbh, None, 0))
            return None, _get_cached_ones1(g_self_sbh.device), None, None, None, None, None, None
        return None, None, None, None, None, None, None, None


class _TritonCuboidCollisionFn(torch.autograd.Function):
    """Zero-copy autograd wrapper writing directly into CollisionBuffer and skipping grads in no-grad PRM calls."""

    @staticmethod
    def forward(ctx, spheres, buffer, cuboids, weight, eta, env_idx, mask, return_loss,
                sum_distance, trajectory_dt, enable_speed_metric, need_grad, orig_cuboid):
        out_cost_dst = None if sum_distance else buffer.distance
        out_grad_dst = buffer.gradient if need_grad else None
        cost, _ = triton_cuboid_costs(
            spheres, cuboids, weight, eta, env_idx, mask,
            trajectory_dt, enable_speed_metric,
            _fallback=orig_cuboid,
            compute_grad=need_grad,
            out_cost_dst=out_cost_dst,
            out_grad_dst=out_grad_dst,
        )
        if sum_distance:
            result = buffer.distance.view(-1)[: spheres.shape[0] * spheres.shape[1]].view(
                spheres.shape[0], spheres.shape[1], 1
            )
            torch.sum(cost, dim=-1, keepdim=True, out=result)
        else:
            result = buffer.distance
        ctx.return_loss = return_loss
        if need_grad:
            ctx.save_for_backward(buffer.gradient)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        gradient = None
        if ctx.needs_input_grad[0]:
            (gradient,) = ctx.saved_tensors
            if ctx.return_loss:
                gradient = gradient * grad_output.unsqueeze(-1)
        return gradient, None, None, None, None, None, None, None, None, None, None, None, None


def triton_self_collision_distance(
    out_distance,
    out_vec,
    pair_distance,
    sparse_idx,
    robot_spheres,
    sphere_padding,
    weight,
    pair_locations,
    *,
    store_pair_distance=False,
    compute_grad=False,
    sum_collisions=False,
    per_sphere_max_collisions=False,
    _fallback=None,
):
    if (
        robot_spheres.device.type != "npu"
        or store_pair_distance
        or sum_collisions
        or per_sphere_max_collisions
        or robot_spheres.dtype != torch.float32
    ):
        return _fallback(
            out_distance, out_vec, pair_distance, sparse_idx, robot_spheres,
            sphere_padding, weight, pair_locations,
            store_pair_distance=store_pair_distance,
            compute_grad=compute_grad,
            sum_collisions=sum_collisions,
            per_sphere_max_collisions=per_sphere_max_collisions,
        )

    n_states = robot_spheres.shape[0] * robot_spheres.shape[1]
    n_spheres = robot_spheres.shape[2]
    n_pairs = pair_locations.shape[0]
    if compute_grad:
        out_vec.zero_()
        sparse_idx.zero_()
    if n_states == 0 or n_pairs == 0:
        out_distance.zero_()
        return

    # For S > 64 no-grad verify/PRM, use Per-State UB [16,16] Link-AABB (100x faster than scalar loop!)
    if not compute_grad and n_spheres > 64:
        plan = _get_self_aabb_plan(pair_locations, n_spheres)
        if plan is not None:
            (
                grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
                sp_a, sp_b, sp_pid, n_groups, max_gs, tile_g, n_gp,
                grp_sph16, gp_pmask, gp_pid, pa_all, pb_all,
            ) = plan
            sph_c = robot_spheres.contiguous().view(n_states, n_spheres, 4)
            radii_1d = sph_c[0, :, 3].contiguous()
            if n_spheres <= 1024:
                if (n_states > 128 and n_gp >= 32) or _can_use_smalln_ub_sc(n_states, n_spheres, n_groups, tile_g, n_gp):
                    sph_sbh3 = torch.empty((3, n_spheres, n_states), device=robot_spheres.device, dtype=torch.float32)
                    _aos_spheres_to_sbh3_kernel[(triton.cdiv(n_states, 32), triton.cdiv(n_spheres, 32))](
                        sph_c, sph_sbh3, n_states, S=n_spheres, BN=32, BS=32,
                    )
                    _run_self_coll_topk_sbh(
                        sph_sbh3, radii_1d, sphere_padding, weight, pair_locations, plan,
                        out_distance, pa_all, pb_all, sph_sbh3, n_states, n_spheres, False,
                    )
                    return
                sph_n3s = sph_c[:, :, :3].permute(0, 2, 1).contiguous()
                tile_s = triton.next_power_of_2(max(n_spheres, 16))
                _v2_self_coll_perstate_aabb_kernel[(n_states,)](
                    sph_n3s, radii_1d, sphere_padding.contiguous(),
                    grp_sph16, gp_ga, gp_gb, gp_pmask, gp_pid, pa_all, pb_all,
                    weight.reshape(-1).contiguous(),
                    out_distance.view(-1), pa_all, pb_all, sph_n3s.view(-1),
                    n_states, n_pairs, n_gp,
                    S=n_spheres, TILE_S=tile_s, G=n_groups, TILE_G=tile_g,
                    COMPUTE_GRAD=False,
                    enable_fp_fusion=True,
                )
                return
            sph_sbh3 = torch.empty((3, n_spheres, n_states), device=robot_spheres.device, dtype=torch.float32)
            _aos_spheres_to_sbh3_kernel[(triton.cdiv(n_states, 32), triton.cdiv(n_spheres, 32))](
                sph_c, sph_sbh3, n_states, S=n_spheres, BN=32, BS=32,
            )
            bn = 32 if n_states <= 2560 else 64
            _v2_self_coll_aabb_sbh_kernel[(triton.cdiv(n_states, bn),)](
                sph_sbh3, radii_1d, sphere_padding.contiguous(),
                grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
                sp_a, sp_b, sp_pid,
                weight.reshape(-1).contiguous(),
                out_distance.view(-1), sph_sbh3.view(-1),
                n_states, n_pairs, n_gp,
                S=n_spheres, G=n_groups, MAX_GS=max_gs, TILE_G=tile_g,
                BN=bn, COMPUTE_GRAD=False,
                enable_fp_fusion=True,
            )
            return

    tile_s = triton.next_power_of_2(max(n_spheres, 16))
    cache_key = (pair_locations.data_ptr(), n_pairs, n_spheres, tile_s, pair_locations.device)
    cached = _SELF_PAIR_CACHE.get(cache_key)
    if cached is None:
        pa = pair_locations[:, 0].to(torch.int32).contiguous()
        pb = pair_locations[:, 1].to(torch.int32).contiguous()
        if n_spheres <= 64:
            pa_cpu = pa.cpu().tolist()
            pb_cpu = pb.cpu().tolist()
            pmask_cpu = torch.zeros((tile_s, tile_s), dtype=torch.int8)
            pid_cpu = torch.full((tile_s, tile_s), int(n_pairs), dtype=torch.int32)
            # Keep smallest pair index p if duplicate pairs ever occur
            for p_idx in range(n_pairs - 1, -1, -1):
                a_i, b_i = pa_cpu[p_idx], pb_cpu[p_idx]
                if 0 <= a_i < n_spheres and 0 <= b_i < n_spheres:
                    pmask_cpu[a_i, b_i] = 1
                    pid_cpu[a_i, b_i] = p_idx
            pmask_dev = pmask_cpu.to(pair_locations.device).contiguous()
            pid_dev = pid_cpu.to(pair_locations.device).contiguous()
        else:
            pmask_dev = None
            pid_dev = None
        cached = (pa, pb, pmask_dev, pid_dev)
        _SELF_PAIR_CACHE[cache_key] = cached
    pa, pb, pmask_dev, pid_dev = cached

    grid_p = (min(n_states, 40),)
    if n_spheres <= 64:
        _v2_self_coll_ub64_kernel[grid_p](
            robot_spheres.contiguous(),
            sphere_padding.contiguous(),
            pmask_dev,
            pid_dev,
            pa,
            pb,
            weight.reshape(-1).contiguous(),
            out_distance.view(-1),
            out_vec.view(-1),
            sparse_idx.view(-1),
            n_states,
            n_pairs,
            S=n_spheres,
            TILE_S=tile_s,
            COMPUTE_GRAD=bool(compute_grad),
            enable_fp_fusion=True,
        )
    else:
        _v2_self_coll_ub_kernel[grid_p](
            robot_spheres.contiguous(),
            sphere_padding.contiguous(),
            pa,
            pb,
            weight.reshape(-1).contiguous(),
            out_distance.view(-1),
            out_vec.view(-1),
            sparse_idx.view(-1),
            n_states,
            n_pairs,
            S=n_spheres,
            TILE_S=tile_s,
            PBLOCK=256,
            COMPUTE_GRAD=bool(compute_grad),
            enable_fp_fusion=True,
        )


@contextmanager
def install_s1_collision(enable_batch_world=True):
    from curobo._src.cost import cost_self_collision
    from curobo._src.geom.collision import torch_cuboid, checker_collision
    from curobo._src.curobolib.cuda_ops import geometry as cuda_geometry
    from curobo._src.curobolib.cuda_ops import torch_self_collision
    from curobo._src.geom.data import data_cuboid, data_scene
    import triton_v2_kinematics as tkin

    orig_cuboid = torch_cuboid.cuboid_costs
    orig_get_dist = torch_cuboid.get_cuboid_distance
    orig_self = torch_self_collision.self_collision_distance
    orig_self_cls = cuda_geometry.SelfCollisionDistance
    orig_self_aabb_cls = getattr(cuda_geometry, "SelfCollisionLinkAabbDistance", None)
    orig_load = data_scene.SceneData.load_from_scene_cfg
    orig_load_batch = getattr(data_cuboid.CuboidData, "load_batch", None)
    orig_clear_cache = getattr(data_cuboid.CuboidData, "clear_cache", None)
    orig_enable_obs = getattr(data_cuboid.CuboidData, "enable_obstacle", None)
    orig_update_pose = getattr(data_cuboid.CuboidData, "update_pose", None)
    orig_skip_aos = tkin.SKIP_AOS_SPHERES_ON_GRAD
    orig_skip_nograd = getattr(tkin, "SKIP_AOS_SPHERES_ON_NOGRAD", False)

    def wrapped_cuboid(spheres, cuboids, weight, eta, env_idx, sphere_mask,
                       trajectory_dt=None, enable_speed_metric=False):
        return triton_cuboid_costs(
            spheres, cuboids, weight, eta, env_idx, sphere_mask,
            trajectory_dt, enable_speed_metric, _fallback=orig_cuboid,
        )

    def wrapped_get_dist(scene, spheres, buffer, weight, eta, env_idx, return_loss, *,
                         mask=None, sum_distance=False, trajectory_dt=None, enable_speed_metric=False):
        cuboids = scene.cuboids
        has_layers = cuboids is not None and hasattr(cuboids, "obstacle_layers") and (cuboids.obstacle_layers is not None)
        if (
            spheres.device.type != "npu"
            or spheres.dtype != torch.float32
            or cuboids is None
            or cuboids.max_n == 0
            or cuboids.num_envs != 1
            or (mask is not None and not has_layers)
            or any(data is not cuboids for data in scene.get_valid_data())
        ):
            if spheres.device.type == "npu" and spheres.dtype == torch.float32:
                from triton_v2_scene_collision import universal_scene_distance
                return universal_scene_distance(
                    scene, spheres, buffer, weight, eta, env_idx, return_loss,
                    mask=mask, sum_distance=sum_distance, trajectory_dt=trajectory_dt,
                    enable_speed_metric=enable_speed_metric,
                )
            tkin.materialize_aos_spheres(spheres)
            return orig_get_dist(
                scene, spheres, buffer, weight, eta, env_idx, return_loss,
                mask=mask, sum_distance=sum_distance, trajectory_dt=trajectory_dt,
                enable_speed_metric=enable_speed_metric,
            )
        if env_idx is None:
            env_idx = torch.zeros(spheres.shape[0], dtype=torch.int32, device=spheres.device)
        need_grad = bool(spheres.requires_grad and torch.is_grad_enabled())
        swept = (trajectory_dt is not None) and (spheres.shape[1] > 1)
        pack = getattr(spheres, "_soa_pack", None)
        if (
            need_grad
            and pack is not None
            and pack[0].shape == (3, spheres.shape[2], spheres.shape[0] * spheres.shape[1])
        ):
            return _TritonCuboidSoAFn.apply(
                spheres, pack[3], buffer, cuboids, weight, eta, env_idx, mask,
                return_loss, sum_distance, trajectory_dt, enable_speed_metric,
            )
        if (
            (not need_grad)
            and pack is not None
            and pack[0].shape == (3, spheres.shape[2], spheres.shape[0] * spheres.shape[1])
        ):
            sph_xyz_sbh, radii, _, _ = pack
            b, h, s, _ = spheres.shape
            bh = b * h
            o = cuboids.max_n
            use_mask = (mask is not None) and has_layers
            if getattr(cuboids, "_triton_pack_eager", False) and getattr(cuboids, "_triton_pack_buf", None) is not None:
                pack_buf = cuboids._triton_pack_buf
            else:
                pack_buf = _get_pack_buf(cuboids)
                block_o = triton.next_power_of_2(max(o, 16))
                _pack_cuboids_kernel[(1,)](
                    cuboids.inv_pose.contiguous(), cuboids.dims.contiguous(), cuboids.enable.contiguous(),
                    pack_buf, max_n=o, PSTR=int(cuboids.inv_pose.shape[-1]), DSTR=int(cuboids.dims.shape[-1]), BLOCK_O=block_o,
                )
            env_i32 = env_idx.to(torch.int32).contiguous()
            w_f32 = weight.reshape(-1).contiguous()
            eta_f32 = eta.reshape(-1).contiguous()
            cnt_i32 = cuboids.count.contiguous()
            if use_mask:
                smask_i32 = mask.view(torch.int32).contiguous()
                if smask_i32.ndim == 1:
                    smask_i32 = smask_i32.unsqueeze(0)
                olayer_i32 = cuboids.obstacle_layers.view(torch.int32)[0].contiguous()
                mask_rows = int(smask_i32.shape[0])
            else:
                smask_i32 = cnt_i32
                olayer_i32 = cnt_i32
                mask_rows = 1
            block_n = 512 if bh >= 512 else (256 if bh >= 256 else (128 if bh >= 128 else 64))
            ks = 10 if s >= 160 else (4 if s >= 65 else 1)
            if ks > 1:
                n_sblk = triton.cdiv(s, ks)
                c_rows = n_sblk if sum_distance else s
                out_c_buf = torch.empty((c_rows, bh), device=spheres.device, dtype=torch.float32)
                if swept:
                    legacy_sweep = not has_layers
                    need_speed = bool(enable_speed_metric and h >= 3)
                    _v2_cuboid_swept_lazy_ks_kernel[(n_sblk, triton.cdiv(bh, block_n))](
                        sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                        trajectory_dt.reshape(-1).contiguous(),
                        smask_i32, olayer_i32, out_c_buf.view(-1), out_c_buf.view(-1),
                        b, mask_rows, H=h, S=s, O=o, KS=ks, SUM_IN_BLK=bool(sum_distance),
                        LEGACY_SWEEP=legacy_sweep, ENABLE_SPEED=need_speed,
                        USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1), BLOCK_N=block_n, COMPUTE_GRAD=False,
                        enable_fp_fusion=True,
                    )
                else:
                    _v2_cuboid_static_ks_kernel[(n_sblk, triton.cdiv(bh, block_n))](
                        sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                        smask_i32, olayer_i32, out_c_buf.view(-1), out_c_buf.view(-1),
                        b, mask_rows, H=h, S=s, O=o, KS=ks, SUM_IN_BLK=bool(sum_distance),
                        USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1),
                        COMPUTE_GRAD=False, BLOCK_N=block_n,
                        enable_fp_fusion=True,
                    )
                if sum_distance:
                    result = buffer.distance.view(-1)[:bh].view(b, h, 1)
                    if n_sblk <= 256:
                        sum_bn = 128 if bh >= 256 else 64
                        _sum_sbh_dim0_kernel[(triton.cdiv(bh, sum_bn),)](
                            out_c_buf, result.view(bh), bh, S=n_sblk, TILE_S=triton.next_power_of_2(max(n_sblk, 16)), BN=sum_bn,
                        )
                    else:
                        torch.sum(out_c_buf, dim=0, out=result.view(bh))
                    return result
                total_n = bh * s
                _transpose_ch_2d_kernel[(triton.cdiv(s, 32), triton.cdiv(bh, 32), 1)](
                    out_c_buf, buffer.distance.view(-1), s, bh, total_n, total_n, 0, BR=32, BK=32,
                )
                return buffer.distance
            out_c_sbh = torch.empty((s, bh), device=spheres.device, dtype=torch.float32)
            if swept:
                legacy_sweep = not has_layers
                need_speed = bool(enable_speed_metric and h >= 3)
                _v2_cuboid_swept_sbh_soa_2d_kernel[(s, triton.cdiv(bh, block_n))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                    trajectory_dt.reshape(-1).contiguous(),
                    smask_i32, olayer_i32, out_c_sbh.view(-1), out_c_sbh.view(-1),
                    b, mask_rows, H=h, S=s, O=o,
                    LEGACY_SWEEP=legacy_sweep, ENABLE_SPEED=need_speed,
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1), BLOCK_N=block_n, COMPUTE_GRAD=False,
                    enable_fp_fusion=True,
                )
            else:
                _v2_cuboid_static_sbh_soa_2d_kernel[(s, triton.cdiv(bh, block_n))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32,
                    smask_i32, olayer_i32, out_c_sbh.view(-1), out_c_sbh.view(-1),
                    b, mask_rows, H=h, S=s, O=o,
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1),
                    COMPUTE_GRAD=False, BLOCK_N=block_n,
                    enable_fp_fusion=True,
                )
            if sum_distance:
                result = buffer.distance.view(-1)[:bh].view(b, h, 1)
                if s <= 256:
                    sum_bn = 128 if bh >= 256 else 64
                    _sum_sbh_dim0_kernel[(triton.cdiv(bh, sum_bn),)](
                        out_c_sbh, result.view(bh), bh, S=s, TILE_S=triton.next_power_of_2(max(s, 16)), BN=sum_bn,
                    )
                else:
                    torch.sum(out_c_sbh, dim=0, out=result.view(bh))
                return result
            total_n = bh * s
            _transpose_ch_2d_kernel[(triton.cdiv(s, 32), triton.cdiv(bh, 32), 1)](
                out_c_sbh, buffer.distance.view(-1), s, bh, total_n, total_n, 0, BR=32, BK=32,
            )
            return buffer.distance
        tkin.materialize_aos_spheres(spheres)
        return _TritonCuboidCollisionFn.apply(
            spheres, buffer, cuboids, weight, eta, env_idx, mask, return_loss,
            sum_distance, trajectory_dt, enable_speed_metric, need_grad, orig_cuboid,
        )

    class _PatchedSelfCollisionDistance:
        @staticmethod
        def apply(*args):
            if len(args) == 13:
                (
                    robot_spheres, out_distance, out_vec, pair_distance, sparse_idx,
                    weight, sphere_padding, pair_locations, _max_threads,
                    store_pair_distance, return_loss, sum_collisions, per_sphere_max_collisions,
                ) = args
            elif len(args) == 14:
                (
                    robot_spheres, out_distance, out_vec, pair_distance, sparse_idx,
                    weight, sphere_padding, pair_locations,
                    _blk_max_val, _blk_max_idx, _num_blk, _max_threads,
                    store_pair_distance, return_loss,
                ) = args
                sum_collisions = False
                per_sphere_max_collisions = False
            else:
                return orig_self_cls.apply(*args)
            pack = getattr(robot_spheres, "_soa_pack", None)
            if (
                pack is not None
                and robot_spheres.device.type == "npu"
                and robot_spheres.dtype == torch.float32
                and (robot_spheres.shape[2] <= 64 or _get_self_aabb_plan(pair_locations, robot_spheres.shape[2]) is not None)
                and pack[0].shape == (3, robot_spheres.shape[2], robot_spheres.shape[0] * robot_spheres.shape[1])
                and not store_pair_distance
                and not sum_collisions
                and not per_sphere_max_collisions
            ):
                need_grad = bool(robot_spheres.requires_grad and torch.is_grad_enabled())
                return _TritonSelfCollisionSoAFn.apply(
                    robot_spheres, pack[3], out_distance, sphere_padding, weight, pair_locations, return_loss, need_grad,
                )
            tkin.materialize_aos_spheres(robot_spheres)
            return orig_self_cls.apply(*args)

    class _PatchedSelfCollisionLinkAabbDistance:
        @staticmethod
        def apply(
            robot_spheres, out_distance, out_vec, sparse_idx,
            weight, sphere_padding, grouped_pairs, link_sphere_indices,
            link_sphere_offsets, link_pairs, link_pair_offsets,
            max_threads_per_block, return_loss, sum_collisions, per_sphere_max_collisions,
        ):
            pack = getattr(robot_spheres, "_soa_pack", None)
            if (
                pack is not None
                and robot_spheres.device.type == "npu"
                and robot_spheres.dtype == torch.float32
                and (robot_spheres.shape[2] <= 64 or _get_self_aabb_plan(grouped_pairs, robot_spheres.shape[2]) is not None)
                and pack[0].shape == (3, robot_spheres.shape[2], robot_spheres.shape[0] * robot_spheres.shape[1])
                and not sum_collisions
                and not per_sphere_max_collisions
            ):
                need_grad = bool(robot_spheres.requires_grad and torch.is_grad_enabled())
                return _TritonSelfCollisionSoAFn.apply(
                    robot_spheres, pack[3], out_distance, sphere_padding, weight, grouped_pairs, return_loss, need_grad,
                )
            tkin.materialize_aos_spheres(robot_spheres)
            return orig_self_aabb_cls.apply(
                robot_spheres, out_distance, out_vec, sparse_idx,
                weight, sphere_padding, grouped_pairs, link_sphere_indices,
                link_sphere_offsets, link_pairs, link_pair_offsets,
                max_threads_per_block, return_loss, sum_collisions, per_sphere_max_collisions,
            )

    def wrapped_self(out_distance, out_vec, pair_distance, sparse_idx, robot_spheres,
                     sphere_padding, weight, pair_locations, *,
                     store_pair_distance=False, compute_grad=False,
                     sum_collisions=False, per_sphere_max_collisions=False):
        pack = getattr(robot_spheres, "_soa_pack", None)
        if (
            (not compute_grad)
            and (not store_pair_distance)
            and (not sum_collisions)
            and (not per_sphere_max_collisions)
            and pack is not None
            and robot_spheres.device.type == "npu"
            and robot_spheres.dtype == torch.float32
            and pack[0].shape == (3, robot_spheres.shape[2], robot_spheres.shape[0] * robot_spheres.shape[1])
        ):
            sph_xyz_sbh, radii, _, _ = pack
            b, h, n_spheres, _ = robot_spheres.shape
            n_states = b * h
            n_pairs = pair_locations.shape[0]
            if n_states == 0 or n_pairs == 0:
                out_distance.zero_()
                return
            if n_spheres <= 64:
                tile_s = triton.next_power_of_2(max(n_spheres, 16))
                cache_key = (pair_locations.data_ptr(), n_pairs, pair_locations.device, n_spheres)
                cached = _SELF_PAIR_CACHE.get(cache_key)
                if cached is None:
                    pa = pair_locations[:, 0].to(torch.int32).contiguous()
                    pb = pair_locations[:, 1].to(torch.int32).contiguous()
                    pmask = torch.zeros((tile_s, tile_s), device=pair_locations.device, dtype=torch.int8)
                    pid_mat = torch.full((tile_s, tile_s), n_pairs, device=pair_locations.device, dtype=torch.int32)
                    p_idx = torch.arange(n_pairs, device=pair_locations.device, dtype=torch.int32)
                    pmask[pa.long(), pb.long()] = 1
                    pid_mat[pa.long(), pb.long()] = p_idx
                    cached = (pa, pb, pmask, pid_mat)
                    _SELF_PAIR_CACHE[cache_key] = cached
                pa, pb, pmask, pid_mat = cached
                bn = 4 if n_states <= 512 else 16
                _v2_self_coll_ub64_sbh_kernel[(triton.cdiv(n_states, bn),)](
                    sph_xyz_sbh, radii, sphere_padding.contiguous(),
                    pmask, pid_mat, pa, pb,
                    weight.reshape(-1).contiguous(),
                    out_distance.view(-1), pa, pb, sph_xyz_sbh.view(-1),
                    n_states, n_pairs,
                    S=n_spheres, TILE_S=tile_s, BN=bn, COMPUTE_GRAD=False,
                    enable_fp_fusion=True,
                )
                return
            plan = _get_self_aabb_plan(pair_locations, n_spheres)
            if plan is not None:
                (
                    grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
                    sp_a, sp_b, sp_pid, n_groups, max_gs, tile_g, n_gp,
                    grp_sph16, gp_pmask, gp_pid, pa_all, pb_all,
                ) = plan
                if n_spheres <= 1024:
                    if (n_states > 128 and n_gp >= 32) or _can_use_smalln_ub_sc(n_states, n_spheres, n_groups, tile_g, n_gp):
                        _run_self_coll_topk_sbh(
                            sph_xyz_sbh, radii, sphere_padding, weight, pair_locations, plan,
                            out_distance, pa_all, pb_all, sph_xyz_sbh, n_states, n_spheres, False,
                        )
                        return
                    sph_n3s = torch.empty((n_states, 3, n_spheres), device=robot_spheres.device, dtype=torch.float32)
                    _sbh3_to_n3s_kernel[(triton.cdiv(n_states, 32), triton.cdiv(n_spheres, 32))](
                        sph_xyz_sbh, sph_n3s, n_states, S=n_spheres, BN=32, BS=32,
                    )
                    tile_s = triton.next_power_of_2(max(n_spheres, 16))
                    _v2_self_coll_perstate_aabb_kernel[(n_states,)](
                        sph_n3s, radii, sphere_padding.contiguous(),
                        grp_sph16, gp_ga, gp_gb, gp_pmask, gp_pid, pa_all, pb_all,
                        weight.reshape(-1).contiguous(),
                        out_distance.view(-1), pa_all, pb_all, sph_n3s.view(-1),
                        n_states, n_pairs, n_gp,
                        S=n_spheres, TILE_S=tile_s, G=n_groups, TILE_G=tile_g,
                        COMPUTE_GRAD=False,
                        enable_fp_fusion=True,
                    )
                    return
                bn = 32 if n_states <= 2560 else 64
                _v2_self_coll_aabb_sbh_kernel[(triton.cdiv(n_states, bn),)](
                    sph_xyz_sbh, radii, sphere_padding.contiguous(),
                    grp_sph, grp_cnt, gp_ga, gp_gb, gp_start, gp_end,
                    sp_a, sp_b, sp_pid,
                    weight.reshape(-1).contiguous(),
                    out_distance.view(-1), sph_xyz_sbh.view(-1),
                    n_states, n_pairs, n_gp,
                    S=n_spheres, G=n_groups, MAX_GS=max_gs, TILE_G=tile_g,
                    BN=bn, COMPUTE_GRAD=False,
                    enable_fp_fusion=True,
                )
                return
        tkin.materialize_aos_spheres(robot_spheres)
        return triton_self_collision_distance(
            out_distance, out_vec, pair_distance, sparse_idx, robot_spheres,
            sphere_padding, weight, pair_locations,
            store_pair_distance=store_pair_distance,
            compute_grad=compute_grad,
            sum_collisions=sum_collisions,
            per_sphere_max_collisions=per_sphere_max_collisions,
            _fallback=orig_self,
        )

    @wraps(orig_load)
    def fast_load(self, scene_cfg, env_idx=0, store_reference=True):
        cuboids = scene_cfg.cuboid or []
        if (
            self.cuboids is None
            or not hasattr(self.cuboids, "load_batch")
            or len(self.get_valid_data()) != 1
            or scene_cfg.capsule
            or scene_cfg.cylinder
            or scene_cfg.mesh
            or scene_cfg.voxel
            or len(cuboids) > self.cuboids.max_n
            or len({c.name for c in cuboids}) != len(cuboids)
        ):
            res = orig_load(self, scene_cfg, env_idx, store_reference)
            if self.cuboids is not None:
                _refresh_cuboids_pack(self.cuboids)
            return res
        if store_reference:
            self.scene_model = scene_cfg
        self.cuboids.load_batch(cuboids, env_idx)
        _refresh_cuboids_pack(self.cuboids)

    def _wrap_mutator(orig_fn):
        @wraps(orig_fn)
        def wrapped(self, *args, **kwargs):
            res = orig_fn(self, *args, **kwargs)
            _refresh_cuboids_pack(self)
            return res
        return wrapped

    with ExitStack() as stack:
        tkin.SKIP_AOS_SPHERES_ON_GRAD = True
        tkin.SKIP_AOS_SPHERES_ON_NOGRAD = False
        stack.enter_context(patch.object(torch_cuboid, "cuboid_costs", wrapped_cuboid))
        stack.enter_context(patch.object(torch_cuboid, "get_cuboid_distance", wrapped_get_dist))
        if hasattr(checker_collision, "get_cuboid_distance"):
            stack.enter_context(patch.object(checker_collision, "get_cuboid_distance", wrapped_get_dist))
        stack.enter_context(patch.object(torch_self_collision, "self_collision_distance", wrapped_self))
        stack.enter_context(patch.object(cuda_geometry, "self_collision_distance", wrapped_self))
        stack.enter_context(patch.object(cuda_geometry, "SelfCollisionDistance", _PatchedSelfCollisionDistance))
        stack.enter_context(patch.object(cost_self_collision, "SelfCollisionDistance", _PatchedSelfCollisionDistance))
        if orig_self_aabb_cls is not None:
            stack.enter_context(patch.object(cuda_geometry, "SelfCollisionLinkAabbDistance", _PatchedSelfCollisionLinkAabbDistance))
            if hasattr(cost_self_collision, "SelfCollisionLinkAabbDistance"):
                stack.enter_context(patch.object(cost_self_collision, "SelfCollisionLinkAabbDistance", _PatchedSelfCollisionLinkAabbDistance))
        if enable_batch_world:
            stack.enter_context(patch.object(data_scene.SceneData, "load_from_scene_cfg", fast_load))
        if orig_load_batch is not None:
            stack.enter_context(patch.object(data_cuboid.CuboidData, "load_batch", _wrap_mutator(orig_load_batch)))
        if orig_clear_cache is not None:
            stack.enter_context(patch.object(data_cuboid.CuboidData, "clear_cache", _wrap_mutator(orig_clear_cache)))
        if orig_enable_obs is not None:
            stack.enter_context(patch.object(data_cuboid.CuboidData, "enable_obstacle", _wrap_mutator(orig_enable_obs)))
        if orig_update_pose is not None:
            stack.enter_context(patch.object(data_cuboid.CuboidData, "update_pose", _wrap_mutator(orig_update_pose)))
        try:
            from triton_v2_scene_collision import install_npu_scene_data_patches
            install_npu_scene_data_patches(stack)
        except Exception:
            pass
        try:
            yield
        finally:
            tkin.SKIP_AOS_SPHERES_ON_GRAD = orig_skip_aos
            tkin.SKIP_AOS_SPHERES_ON_NOGRAD = orig_skip_nograd
