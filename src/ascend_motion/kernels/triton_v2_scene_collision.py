"""Universal Multi-Env & Multi-Primitive Scene Collision Engine for cuRobo v2 (v0.8.0) & v2-Fast (v0.9.0) on Ascend 910B3.

100% general, zero approximation, strict FP32 parity, zero-sync, NPUGraph-capturable, shared across v2 & v2-fast.
Supports arbitrary combinations of:
  1. CuboidData   (arbitrary num_envs >= 1, static + swept + obstacle_layers & sphere_mask)
  2. CapsuleData  (arbitrary num_envs >= 1, exact segment SDF + analytical gradient, static + swept)
  3. CylinderData (arbitrary num_envs >= 1, exact local-Z cylinder SDF + analytical gradient, static + swept)
  4. VoxelData    (arbitrary num_envs >= 1, exact 8-corner FP16 trilinear ESDF + normalized analytical gradient, static + swept)
  5. MeshData     (arbitrary num_envs >= 1, native NPU MeshData without Warp CUDA; 1-Lipschitz G=32 SDF-grid +
                   KD-tiled TB=64 exact triangle closest-point + 3-ray watertight parity, static + swept)
  6. Unified post-accumulation Speed Metric (exact wp_speed_metric.py applied once after summing all obstacle types).
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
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


# ==============================================================================
# 1. Shared Inline Math Helpers (Exact Match to Official cuRobo Warp Kernels)
# ==============================================================================

@triton.jit
def _act_cost_grad(sdf, gx_l, gy_l, gz_l, adj_r, eta_val, safe_eta):
    pen = adj_r - sdf
    pos = pen > 0.0
    use_q = (eta_val > 0.0) & (pen <= eta_val)
    c_raw = tl.where(use_q, (0.5 / safe_eta) * pen * pen, pen - 0.5 * eta_val)
    scale = tl.where(pos, tl.where(use_q, pen / safe_eta, 1.0), 0.0)
    cost = tl.where(pos, c_raw, 0.0)
    return cost, gx_l * scale, gy_l * scale, gz_l * scale, pen


@triton.jit
def _sweep_jump(pen, adj_r):
    clearance = -pen
    sep = tl.where(clearance >= 1000.0, adj_r, tl.maximum(clearance, adj_r))
    return tl.where(pen > 0.0, pen, sep)


@triton.jit
def _quat_rot(w, x, y, z, a, b, c):
    factor = tl.fma(2.0 * w, w, -1.0)
    dot = 2.0 * tl.fma(z, c, tl.fma(y, b, x * a))
    return (
        tl.fma(x, dot, a * factor) + tl.fma(y, c, -z * b) * w * 2.0,
        tl.fma(y, dot, b * factor) + tl.fma(z, a, -x * c) * w * 2.0,
        tl.fma(z, dot, c * factor) + tl.fma(x, b, -y * a) * w * 2.0,
    )


@triton.jit
def _diff_prod(a, b, c, d):
    cd = c * d
    return tl.fma(a, b, -cd) + tl.fma(-c, d, cd)


@triton.jit
def _cuboid_sdf_grad(lx, ly, lz, hx, hy, hz):
    qx = tl.abs(lx) - hx
    qy = tl.abs(ly) - hy
    qz = tl.abs(lz) - hz
    cx = tl.maximum(qx, 0.0)
    cy = tl.maximum(qy, 0.0)
    cz = tl.maximum(qz, 0.0)
    od = tl.sqrt(cx * cx + cy * cy + cz * cz)
    sdf = od + tl.minimum(tl.maximum(qx, tl.maximum(qy, qz)), 0.0)

    out_flag = od > 1.0e-6
    inv_od = 1.0 / tl.maximum(od, 1.0e-6)
    max_q = tl.maximum(qx, tl.maximum(qy, qz))
    f1 = tl.abs(qx - max_q) < 1.0e-6
    f2 = (~f1) & (tl.abs(qy - max_q) < 1.0e-6)
    f3 = (~f1) & (~f2)
    dx = tl.where(out_flag, cx * inv_od, tl.where(f1, 1.0, 0.0))
    dy = tl.where(out_flag, cy * inv_od, tl.where(f2, 1.0, 0.0))
    dz = tl.where(out_flag, cz * inv_od, tl.where(f3, 1.0, 0.0))
    gx = tl.where(lx < 0.0, dx, -dx)
    gy = tl.where(ly < 0.0, dy, -dy)
    gz = tl.where(lz < 0.0, dz, -dz)
    return sdf, gx, gy, gz


@triton.jit
def _capsule_sdf_grad(lx, ly, lz, ax, ay, az, ux, uy, uz, seg_len, cap_r):
    pax = lx - ax
    pay = ly - ay
    paz = lz - az
    dot = pax * ux + pay * uy + paz * uz
    seg_t = tl.where(seg_len > 1.0e-6, tl.minimum(tl.maximum(dot, 0.0), seg_len), 0.0)
    dx = pax - seg_t * ux
    dy = pay - seg_t * uy
    dz = paz - seg_t * uz
    dlen = tl.sqrt(dx * dx + dy * dy + dz * dz)
    sdf = dlen - cap_r

    ok = dlen > 1.0e-6
    inv_l = -1.0 / tl.maximum(dlen, 1.0e-6)
    # Fallback normal when point lies exactly on the segment axis (matches data_capsule.py:242-260)
    use_y = tl.abs(ux) > tl.abs(uy)
    rx = tl.where(use_y, 0.0, 1.0)
    ry = tl.where(use_y, 1.0, 0.0)
    # cross(u, ref) where ref=(rx, ry, 0): (-uz*ry, uz*rx, ux*ry - uy*rx)
    nx = -uz * ry
    ny = uz * rx
    nz = ux * ry - uy * rx
    nlen = tl.sqrt(nx * nx + ny * ny + nz * nz)
    use_n = (seg_len > 1.0e-6) & (nlen > 1.0e-6)
    inv_n = -1.0 / tl.maximum(nlen, 1.0e-6)
    fx = tl.where(use_n, nx * inv_n, -1.0)
    fy = tl.where(use_n, ny * inv_n, 0.0)
    fz = tl.where(use_n, nz * inv_n, 0.0)

    gx = tl.where(ok, dx * inv_l, fx)
    gy = tl.where(ok, dy * inv_l, fy)
    gz = tl.where(ok, dz * inv_l, fz)
    return sdf, gx, gy, gz


@triton.jit
def _cylinder_sdf_grad(lx, ly, lz, rad_c, hz):
    rdist = tl.sqrt(lx * lx + ly * ly)
    rdel = rdist - rad_c
    adel = tl.abs(lz) - hz
    orad = tl.maximum(rdel, 0.0)
    oax = tl.maximum(adel, 0.0)
    odist = tl.sqrt(orad * orad + oax * oax)
    sdf = odist + tl.minimum(tl.maximum(rdel, adel), 0.0)

    is_out = odist > 1.0e-6
    rad_ok = rdist > 1.0e-6
    r_scale = tl.where((orad > 0.0) & rad_ok, -orad / tl.maximum(odist * rdist, 1.0e-12), 0.0)
    out_gx = r_scale * lx
    out_gy = r_scale * ly
    out_gz_mag = tl.where(oax > 0.0, -oax / tl.maximum(odist, 1.0e-6), 0.0)
    out_gz = tl.where(lz < 0.0, -out_gz_mag, out_gz_mag)

    rad_dom = rdel >= adel
    in_gx = tl.where(rad_dom, tl.where(rad_ok, -lx / tl.maximum(rdist, 1.0e-6), -1.0), 0.0)
    in_gy = tl.where(rad_dom, tl.where(rad_ok, -ly / tl.maximum(rdist, 1.0e-6), 0.0), 0.0)
    in_gz = tl.where(rad_dom, 0.0, tl.where(lz < 0.0, 1.0, -1.0))

    gx = tl.where(is_out, out_gx, in_gx)
    gy = tl.where(is_out, out_gy, in_gy)
    gz = tl.where(is_out, out_gz, in_gz)
    return sdf, gx, gy, gz


@triton.jit
def _voxel_sdf_grad(
    feat_ptr, layer_start, lx, ly, lz,
    nx_i, ny_i, nz_i, inv_v, max_dist,
):
    """Exact branchless 8-corner FP16 trilinear ESDF + normalized analytical gradient (data_voxel.py:875-1342)."""
    half_x = nx_i.to(tl.float32) * 0.5
    half_y = ny_i.to(tl.float32) * 0.5
    half_z = nz_i.to(tl.float32) * 0.5

    vx = lx * inv_v + half_x - 0.5
    vy = ly * inv_v + half_y - 0.5
    vz = lz * inv_v + half_z - 0.5

    x0_f = tl.floor(vx)
    y0_f = tl.floor(vy)
    z0_f = tl.floor(vz)
    x0 = x0_f.to(tl.int32)
    y0 = y0_f.to(tl.int32)
    z0 = z0_f.to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    fx = vx - x0_f; fy = vy - y0_f; fz = vz - z0_f
    fx1 = 1.0 - fx; fy1 = 1.0 - fy; fz1 = 1.0 - fz

    x0_ok = (x0 >= 0) & (x0 < nx_i)
    x1_ok = (x1 >= 0) & (x1 < nx_i)
    y0_ok = (y0 >= 0) & (y0 < ny_i)
    y1_ok = (y1 >= 0) & (y1 < ny_i)
    z0_ok = (z0 >= 0) & (z0 < nz_i)
    z1_ok = (z1 >= 0) & (z1 < nz_i)

    sy = nz_i
    sx = ny_i * nz_i
    base = layer_start + x0 * sx + y0 * sy + z0

    m000 = x0_ok & y0_ok & z0_ok
    m001 = x0_ok & y0_ok & z1_ok
    m010 = x0_ok & y1_ok & z0_ok
    m011 = x0_ok & y1_ok & z1_ok
    m100 = x1_ok & y0_ok & z0_ok
    m101 = x1_ok & y0_ok & z1_ok
    m110 = x1_ok & y1_ok & z0_ok
    m111 = x1_ok & y1_ok & z1_ok

    s000 = tl.load(feat_ptr + tl.where(m000, base, 0), mask=m000, other=0.0).to(tl.float32)
    s001 = tl.load(feat_ptr + tl.where(m001, base + 1, 0), mask=m001, other=0.0).to(tl.float32)
    s010 = tl.load(feat_ptr + tl.where(m010, base + sy, 0), mask=m010, other=0.0).to(tl.float32)
    s011 = tl.load(feat_ptr + tl.where(m011, base + sy + 1, 0), mask=m011, other=0.0).to(tl.float32)
    s100 = tl.load(feat_ptr + tl.where(m100, base + sx, 0), mask=m100, other=0.0).to(tl.float32)
    s101 = tl.load(feat_ptr + tl.where(m101, base + sx + 1, 0), mask=m101, other=0.0).to(tl.float32)
    s110 = tl.load(feat_ptr + tl.where(m110, base + sx + sy, 0), mask=m110, other=0.0).to(tl.float32)
    s111 = tl.load(feat_ptr + tl.where(m111, base + sx + sy + 1, 0), mask=m111, other=0.0).to(tl.float32)

    v000 = m000.to(tl.float32); v001 = m001.to(tl.float32)
    v010 = m010.to(tl.float32); v011 = m011.to(tl.float32)
    v100 = m100.to(tl.float32); v101 = m101.to(tl.float32)
    v110 = m110.to(tl.float32); v111 = m111.to(tl.float32)

    w000 = fx1 * fy1 * fz1 * v000; w001 = fx1 * fy1 * fz * v001
    w010 = fx1 * fy * fz1 * v010;  w011 = fx1 * fy * fz * v011
    w100 = fx * fy1 * fz1 * v100;  w101 = fx * fy1 * fz * v101
    w110 = fx * fy * fz1 * v110;   w111 = fx * fy * fz * v111

    wsum = (w000 + w001) + (w010 + w011) + (w100 + w101) + (w110 + w111)
    ssum = (
        s000 * w000 + s001 * w001 + s010 * w010 + s011 * w011
        + s100 * w100 + s101 * w101 + s110 * w110 + s111 * w111
    )
    valid_sdf = wsum > 0.0
    sdf = tl.where(valid_sdf, ssum / tl.maximum(wsum, 1.0e-12), max_dist)

    # X gradient
    px00 = v000 * v100; px01 = v001 * v101; px10 = v010 * v110; px11 = v011 * v111
    wx00 = fy1 * fz1 * px00; wx01 = fy1 * fz * px01; wx10 = fy * fz1 * px10; wx11 = fy * fz * px11
    gx_w = wx00 + wx01 + wx10 + wx11
    gx_s = (s100 - s000) * wx00 + (s101 - s001) * wx01 + (s110 - s010) * wx10 + (s111 - s011) * wx11
    gx_raw = tl.where(gx_w > 0.0, (gx_s / tl.maximum(gx_w, 1.0e-12)) * inv_v, 0.0)

    # Y gradient
    py00 = v000 * v010; py01 = v001 * v011; py10 = v100 * v110; py11 = v101 * v111
    wy00 = fx1 * fz1 * py00; wy01 = fx1 * fz * py01; wy10 = fx * fz1 * py10; wy11 = fx * fz * py11
    gy_w = wy00 + wy01 + wy10 + wy11
    gy_s = (s010 - s000) * wy00 + (s011 - s001) * wy01 + (s110 - s100) * wy10 + (s111 - s101) * wy11
    gy_raw = tl.where(gy_w > 0.0, (gy_s / tl.maximum(gy_w, 1.0e-12)) * inv_v, 0.0)

    # Z gradient
    pz00 = v000 * v001; pz01 = v010 * v011; pz10 = v100 * v101; pz11 = v110 * v111
    wz00 = fx1 * fy1 * pz00; wz01 = fx1 * fy * pz01; wz10 = fx * fy1 * pz10; wz11 = fx * fy * pz11
    gz_w = wz00 + wz01 + wz10 + wz11
    gz_s = (s001 - s000) * wz00 + (s011 - s010) * wz01 + (s101 - s100) * wz10 + (s111 - s110) * wz11
    gz_raw = tl.where(gz_w > 0.0, (gz_s / tl.maximum(gz_w, 1.0e-12)) * inv_v, 0.0)

    # Negate & normalize (matches data_voxel.py:1331-1342)
    in_range = valid_sdf & (sdf < max_dist)
    glen = tl.sqrt(gx_raw * gx_raw + gy_raw * gy_raw + gz_raw * gz_raw)
    gok = in_range & (glen > 1.0e-6)
    inv_g = -1.0 / tl.maximum(glen, 1.0e-6)
    gx = tl.where(gok, gx_raw * inv_g, 0.0)
    gy = tl.where(gok, gy_raw * inv_g, 0.0)
    gz = tl.where(gok, gz_raw * inv_g, 0.0)
    sdf_out = tl.where(in_range, sdf, max_dist)
    return sdf_out, gx, gy, gz


@triton.jit
def _apply_speed_metric_sbh_kernel(
    sph_xyz_ptr,   # [3, S, BH]
    dt_ptr,        # [1]
    cost_ptr,      # [S, BH] in-place
    grad_ptr,      # [3, S, BH] in-place
    B,
    H: tl.constexpr,
    S: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact wp_speed_metric.py applied ONCE after summing all obstacle types."""
    s_id = tl.program_id(0)
    bh = B * H
    idx = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < bh
    h_id = idx % H
    mid = mask & (h_id > 0) & (h_id < (H - 1))

    c_off = s_id * bh + idx
    d = tl.load(cost_ptr + c_off, mask=mask, other=0.0)
    active = mid & (d > 0.0)
    if tl.sum(active.to(tl.int32), axis=0) == 0:
        return

    sbh = S * bh
    idx_p = tl.where(mid, idx - 1, idx)
    idx_n = tl.where(mid, idx + 1, idx)
    px = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    px_p = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
    py_p = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
    pz_p = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
    px_n = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
    py_n = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
    pz_n = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)

    dt = tl.maximum(tl.load(dt_ptr), 1.0e-6)
    inv_2dt = 0.5 / dt
    vx = (px_n - px_p) * inv_2dt
    vy = (py_n - py_p) * inv_2dt
    vz = (pz_n - pz_p) * inv_2dt
    spd = tl.sqrt(vx * vx + vy * vy + vz * vz)
    do_s = active & (spd >= 1.0e-3)

    new_d = tl.where(do_s, spd * d, d)
    tl.store(cost_ptr + c_off, new_d, mask=mask)

    if COMPUTE_GRAD:
        gx = tl.load(grad_ptr + 0 * sbh + c_off, mask=mask, other=0.0)
        gy = tl.load(grad_ptr + 1 * sbh + c_off, mask=mask, other=0.0)
        gz = tl.load(grad_ptr + 2 * sbh + c_off, mask=mask, other=0.0)

        inv_s = 1.0 / tl.maximum(spd, 1.0e-6)
        nvx = vx * inv_s; nvy = vy * inv_s; nvz = vz * inv_s
        inv_dt2 = 1.0 / (dt * dt)
        ax = (px_p + px_n - 2.0 * px) * inv_dt2
        ay = (py_p + py_n - 2.0 * py) * inv_dt2
        az = (pz_p + pz_n - 2.0 * pz) * inv_dt2
        inv_s2 = inv_s * inv_s
        cx = ax * inv_s2; cy = ay * inv_s2; cz = az * inv_s2

        dg = nvx * gx + nvy * gy + nvz * gz
        dc = nvx * cx + nvy * cy + nvz * cz
        ogx = gx - dg * nvx; ogy = gy - dg * nvy; ogz = gz - dg * nvz
        ocx = cx - dc * nvx; ocy = cy - dc * nvy; ocz = cz - dc * nvz

        ngx = tl.where(do_s, spd * (ogx - d * ocx), gx)
        ngy = tl.where(do_s, spd * (ogy - d * ocy), gy)
        ngz = tl.where(do_s, spd * (ogz - d * ocz), gz)
        tl.store(grad_ptr + 0 * sbh + c_off, ngx, mask=mask)
        tl.store(grad_ptr + 1 * sbh + c_off, ngy, mask=mask)
        tl.store(grad_ptr + 2 * sbh + c_off, ngz, mask=mask)


# ==============================================================================
# 2. Multi-Env Cuboid Packing & Static/Swept SoA Kernels
# ==============================================================================

@triton.jit
def _pack_cuboids_me_kernel(
    inv_pose_ptr, dims_ptr, enable_ptr, pack_ptr,
    max_n: tl.constexpr, PSTR: tl.constexpr, DSTR: tl.constexpr, BLOCK_O: tl.constexpr,
):
    e = tl.program_id(0)
    o = tl.arange(0, BLOCK_O)
    mask = o < max_n
    flat = e * max_n + o
    pb = flat * PSTR
    tx = tl.load(inv_pose_ptr + pb + 0, mask=mask, other=0.0)
    ty = tl.load(inv_pose_ptr + pb + 1, mask=mask, other=0.0)
    tz = tl.load(inv_pose_ptr + pb + 2, mask=mask, other=0.0)
    qw = tl.load(inv_pose_ptr + pb + 3, mask=mask, other=1.0)
    qx = tl.load(inv_pose_ptr + pb + 4, mask=mask, other=0.0)
    qy = tl.load(inv_pose_ptr + pb + 5, mask=mask, other=0.0)
    qz = tl.load(inv_pose_ptr + pb + 6, mask=mask, other=0.0)
    db = flat * DSTR
    hx = 0.5 * tl.load(dims_ptr + db + 0, mask=mask, other=0.0)
    hy = 0.5 * tl.load(dims_ptr + db + 1, mask=mask, other=0.0)
    hz = 0.5 * tl.load(dims_ptr + db + 2, mask=mask, other=0.0)
    en = tl.load(enable_ptr + flat, mask=mask, other=0).to(tl.float32)

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz
    r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)

    cx = -(r00 * tx + r10 * ty + r20 * tz)
    cy = -(r01 * tx + r11 * ty + r21 * tz)
    cz = -(r02 * tx + r12 * ty + r22 * tz)
    ex = tl.abs(r00) * hx + tl.abs(r10) * hy + tl.abs(r20) * hz + 1.0e-5
    ey = tl.abs(r01) * hx + tl.abs(r11) * hy + tl.abs(r21) * hz + 1.0e-5
    ez = tl.abs(r02) * hx + tl.abs(r12) * hy + tl.abs(r22) * hz + 1.0e-5

    ob = flat * 24
    tl.store(pack_ptr + ob + 0, r00, mask=mask); tl.store(pack_ptr + ob + 1, r01, mask=mask); tl.store(pack_ptr + ob + 2, r02, mask=mask)
    tl.store(pack_ptr + ob + 3, r10, mask=mask); tl.store(pack_ptr + ob + 4, r11, mask=mask); tl.store(pack_ptr + ob + 5, r12, mask=mask)
    tl.store(pack_ptr + ob + 6, r20, mask=mask); tl.store(pack_ptr + ob + 7, r21, mask=mask); tl.store(pack_ptr + ob + 8, r22, mask=mask)
    tl.store(pack_ptr + ob + 9, tx, mask=mask);  tl.store(pack_ptr + ob + 10, ty, mask=mask); tl.store(pack_ptr + ob + 11, tz, mask=mask)
    tl.store(pack_ptr + ob + 12, hx, mask=mask); tl.store(pack_ptr + ob + 13, hy, mask=mask); tl.store(pack_ptr + ob + 14, hz, mask=mask)
    tl.store(pack_ptr + ob + 15, en, mask=mask)
    tl.store(pack_ptr + ob + 16, cx - ex, mask=mask); tl.store(pack_ptr + ob + 17, cx + ex, mask=mask)
    tl.store(pack_ptr + ob + 18, cy - ey, mask=mask); tl.store(pack_ptr + ob + 19, cy + ey, mask=mask)
    tl.store(pack_ptr + ob + 20, cz - ez, mask=mask); tl.store(pack_ptr + ob + 21, cz + ez, mask=mask)


@triton.jit
def _v2_cuboid_me_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr,
    weight_ptr, eta_ptr, smask_ptr, olayer_ptr,
    out_cost_ptr, out_grad_ptr,
    B, E, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    SWEPT: tl.constexpr, USE_MASK: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr, ADD_OUT: tl.constexpr, BLOCK_N: tl.constexpr,
):
    s_id = tl.program_id(0)
    bh = B * H
    idx = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < bh
    b_id = idx // H
    h_id = idx % H
    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw >= 0) & (e_raw < E)
    m_row = tl.where(mask_rows > 1, e_raw, 0)
    valid_env = valid_env & (m_row >= 0) & (m_row < mask_rows)
    if USE_MASK:
        smask = tl.load(smask_ptr + tl.where(valid_env, m_row, 0) * S + s_id, mask=mask, other=-1)

    rad = tl.load(radii_ptr + s_id)
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    sbh = S * bh
    px = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx, mask=mask, other=0.0)

    if SWEPT:
        has_prev = h_id > 0
        has_next = h_id < (H - 1)
        idx_p = tl.where(has_prev, idx - 1, idx)
        idx_n = tl.where(has_next, idx + 1, idx)
        px_p = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        py_p = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        pz_p = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        px_n = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        py_n = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        pz_n = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        mp_x = tl.where(has_prev, 0.5 * (px + px_p), px)
        mp_y = tl.where(has_prev, 0.5 * (py + py_p), py)
        mp_z = tl.where(has_prev, 0.5 * (pz + pz_p), pz)
        mn_x = tl.where(has_next, 0.5 * (px + px_n), px)
        mn_y = tl.where(has_next, 0.5 * (py + py_n), py)
        mn_z = tl.where(has_next, 0.5 * (pz + pz_n), pz)
        q_lo_x = tl.minimum(px, tl.minimum(mp_x, mn_x)) - adj_r
        q_hi_x = tl.maximum(px, tl.maximum(mp_x, mn_x)) + adj_r
        q_lo_y = tl.minimum(py, tl.minimum(mp_y, mn_y)) - adj_r
        q_hi_y = tl.maximum(py, tl.maximum(mp_y, mn_y)) + adj_r
        q_lo_z = tl.minimum(pz, tl.minimum(mp_z, mn_z)) - adj_r
        q_hi_z = tl.maximum(pz, tl.maximum(mp_z, mn_z)) + adj_r
    else:
        q_lo_x = px - adj_r; q_hi_x = px + adj_r
        q_lo_y = py - adj_r; q_hi_y = py + adj_r
        q_lo_z = pz - adj_r; q_hi_z = pz + adj_r

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    m_any = mask & rad_ok
    if tl.sum(m_any.to(tl.int32), axis=0) > 0:
        e_min = tl.min(tl.where(m_any, e_raw, E), axis=0)
        e_max = tl.max(tl.where(m_any, e_raw, -1), axis=0)
        for e in range(e_min, e_max + 1):
            in_e = m_any & (e_raw == e)
            if tl.sum(in_e.to(tl.int32), axis=0) > 0:
                sx_lo = tl.min(tl.where(in_e, q_lo_x, 1.0e9), axis=0)
                sx_hi = tl.max(tl.where(in_e, q_hi_x, -1.0e9), axis=0)
                sy_lo = tl.min(tl.where(in_e, q_lo_y, 1.0e9), axis=0)
                sy_hi = tl.max(tl.where(in_e, q_hi_y, -1.0e9), axis=0)
                sz_lo = tl.min(tl.where(in_e, q_lo_z, 1.0e9), axis=0)
                sz_hi = tl.max(tl.where(in_e, q_hi_z, -1.0e9), axis=0)
                nb_live = tl.minimum(tl.load(count_ptr + e), O)
                for box in range(0, nb_live):
                    flat_o = e * O + box
                    bo = flat_o * 24
                    en_f = tl.load(pack_ptr + bo + 15)
                    bx_lo = tl.load(pack_ptr + bo + 16); bx_hi = tl.load(pack_ptr + bo + 17)
                    by_lo = tl.load(pack_ptr + bo + 18); by_hi = tl.load(pack_ptr + bo + 19)
                    bz_lo = tl.load(pack_ptr + bo + 20); bz_hi = tl.load(pack_ptr + bo + 21)
                    if (en_f > 0.5) & (sx_hi >= bx_lo) & (sx_lo <= bx_hi) & (sy_hi >= by_lo) & (sy_lo <= by_hi) & (sz_hi >= bz_lo) & (sz_lo <= bz_hi):
                        active = in_e
                        if USE_MASK:
                            olayer = tl.load(olayer_ptr + flat_o)
                            active = active & ((smask & olayer) != 0)
                        r00 = tl.load(pack_ptr + bo + 0); r01 = tl.load(pack_ptr + bo + 1); r02 = tl.load(pack_ptr + bo + 2)
                        r10 = tl.load(pack_ptr + bo + 3); r11 = tl.load(pack_ptr + bo + 4); r12 = tl.load(pack_ptr + bo + 5)
                        r20 = tl.load(pack_ptr + bo + 6); r21 = tl.load(pack_ptr + bo + 7); r22 = tl.load(pack_ptr + bo + 8)
                        tx = tl.load(pack_ptr + bo + 9); ty = tl.load(pack_ptr + bo + 10); tz = tl.load(pack_ptr + bo + 11)
                        hx = tl.load(pack_ptr + bo + 12); hy = tl.load(pack_ptr + bo + 13); hz = tl.load(pack_ptr + bo + 14)

                        lx = r00 * px + r01 * py + r02 * pz + tx
                        ly = r10 * px + r11 * py + r12 * pz + ty
                        lz = r20 * px + r21 * py + r22 * pz + tz
                        sdf0, gx0, gy0, gz0 = _cuboid_sdf_grad(lx, ly, lz, hx, hy, hz)
                        c0, agx0, agy0, agz0, pen0 = _act_cost_grad(sdf0, gx0, gy0, gz0, adj_r, eta_val, safe_eta)
                        cb = c0; gxb = agx0; gyb = agy0; gzb = agz0

                        if SWEPT:
                            # Prev half-segment (exact wp_sweep_collision_kernel.py SWEEP_STEPS=3)
                            lxp = r00 * px_p + r01 * py_p + r02 * pz_p + tx
                            lyp = r10 * px_p + r11 * py_p + r12 * pz_p + ty
                            lzp = r20 * px_p + r21 * py_p + r22 * pz_p + tz
                            dxp = lxp - lx; dyp = lyp - ly; dzp = lzp - lz
                            hdp = 0.5 * tl.sqrt(dxp * dxp + dyp * dyp + dzp * dzp)
                            do_p = has_prev & (hdp > 0.0)
                            cb = cb + tl.where(do_p, c0, 0.0)
                            gxb = gxb + tl.where(do_p, agx0, 0.0)
                            gyb = gyb + tl.where(do_p, agy0, 0.0)
                            gzb = gzb + tl.where(do_p, agz0, 0.0)
                            inv_p = 0.5 / tl.maximum(hdp, 0.001)
                            spx = dxp * inv_p; spy = dyp * inv_p; spz = dzp * inv_p
                            jp = _sweep_jump(pen0, adj_r)
                            for _ in range(2):
                                take = active & do_p & (jp < hdp)
                                if tl.sum(take.to(tl.int32), axis=0) > 0:
                                    sd_s, sx_s, sy_s, sz_s = _cuboid_sdf_grad(lx + jp * spx, ly + jp * spy, lz + jp * spz, hx, hy, hz)
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    cb = cb + tl.where(take, cs, 0.0)
                                    gxb = gxb + tl.where(take, gxs, 0.0)
                                    gyb = gyb + tl.where(take, gys, 0.0)
                                    gzb = gzb + tl.where(take, gzs, 0.0)
                                    jp = jp + _sweep_jump(ps, adj_r)

                            # Next half-segment
                            lxn = r00 * px_n + r01 * py_n + r02 * pz_n + tx
                            lyn = r10 * px_n + r11 * py_n + r12 * pz_n + ty
                            lzn = r20 * px_n + r21 * py_n + r22 * pz_n + tz
                            dxn = lxn - lx; dyn = lyn - ly; dzn = lzn - lz
                            hdn = 0.5 * tl.sqrt(dxn * dxn + dyn * dyn + dzn * dzn)
                            do_n = has_next & (hdn > 0.0)
                            cb = cb + tl.where(do_n, c0, 0.0)
                            gxb = gxb + tl.where(do_n, agx0, 0.0)
                            gyb = gyb + tl.where(do_n, agy0, 0.0)
                            gzb = gzb + tl.where(do_n, agz0, 0.0)
                            inv_n = 0.5 / tl.maximum(hdn, 0.001)
                            snx = dxn * inv_n; sny = dyn * inv_n; snz = dzn * inv_n
                            jn = _sweep_jump(pen0, adj_r)
                            for _ in range(2):
                                take = active & do_n & (jn < hdn)
                                if tl.sum(take.to(tl.int32), axis=0) > 0:
                                    sd_s, sx_s, sy_s, sz_s = _cuboid_sdf_grad(lx + jn * snx, ly + jn * sny, lz + jn * snz, hx, hy, hz)
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    cb = cb + tl.where(take, cs, 0.0)
                                    gxb = gxb + tl.where(take, gxs, 0.0)
                                    gyb = gyb + tl.where(take, gys, 0.0)
                                    gzb = gzb + tl.where(take, gzs, 0.0)
                                    jn = jn + _sweep_jump(ps, adj_r)

                        act_hit = active & (cb > 0.0)
                        tot_cost = tot_cost + tl.where(act_hit, cb, 0.0)
                        if COMPUTE_GRAD:
                            tot_gx = tot_gx + tl.where(act_hit, r00 * gxb + r10 * gyb + r20 * gzb, 0.0)
                            tot_gy = tot_gy + tl.where(act_hit, r01 * gxb + r11 * gyb + r21 * gzb, 0.0)
                            tot_gz = tot_gz + tl.where(act_hit, r02 * gxb + r12 * gyb + r22 * gzb, 0.0)

    c_off = s_id * bh + idx
    if ADD_OUT:
        prev_c = tl.load(out_cost_ptr + c_off, mask=mask, other=0.0)
        tl.store(out_cost_ptr + c_off, prev_c + tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tl.load(out_grad_ptr + 0 * sbh + c_off, mask=mask, other=0.0) + tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tl.load(out_grad_ptr + 1 * sbh + c_off, mask=mask, other=0.0) + tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tl.load(out_grad_ptr + 2 * sbh + c_off, mask=mask, other=0.0) + tot_gz * w_val, mask=mask)
    else:
        tl.store(out_cost_ptr + c_off, tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tot_gz * w_val, mask=mask)


# ==============================================================================
# 3. Multi-Env Analytic Capsule Packing & Static/Swept SoA Kernels
# ==============================================================================

@triton.jit
def _pack_capsules_me_kernel(
    inv_pose_ptr, params_ptr, wb_ptr, enable_ptr, pack_ptr,
    max_n: tl.constexpr, PSTR: tl.constexpr, BLOCK_O: tl.constexpr,
):
    e = tl.program_id(0)
    o = tl.arange(0, BLOCK_O)
    mask = o < max_n
    flat = e * max_n + o
    pb = flat * PSTR
    tx = tl.load(inv_pose_ptr + pb + 0, mask=mask, other=0.0)
    ty = tl.load(inv_pose_ptr + pb + 1, mask=mask, other=0.0)
    tz = tl.load(inv_pose_ptr + pb + 2, mask=mask, other=0.0)
    qw = tl.load(inv_pose_ptr + pb + 3, mask=mask, other=1.0)
    qx = tl.load(inv_pose_ptr + pb + 4, mask=mask, other=0.0)
    qy = tl.load(inv_pose_ptr + pb + 5, mask=mask, other=0.0)
    qz = tl.load(inv_pose_ptr + pb + 6, mask=mask, other=0.0)

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz
    r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)

    gb = flat * 8
    ax = tl.load(params_ptr + gb + 0, mask=mask, other=0.0)
    ay = tl.load(params_ptr + gb + 1, mask=mask, other=0.0)
    az = tl.load(params_ptr + gb + 2, mask=mask, other=0.0)
    ux = tl.load(params_ptr + gb + 3, mask=mask, other=0.0)
    uy = tl.load(params_ptr + gb + 4, mask=mask, other=0.0)
    uz = tl.load(params_ptr + gb + 5, mask=mask, other=1.0)
    slen = tl.load(params_ptr + gb + 6, mask=mask, other=0.0)
    crad = tl.load(params_ptr + gb + 7, mask=mask, other=0.0)

    cx = tl.load(wb_ptr + gb + 0, mask=mask, other=0.0)
    cy = tl.load(wb_ptr + gb + 1, mask=mask, other=0.0)
    cz = tl.load(wb_ptr + gb + 2, mask=mask, other=0.0)
    ex = tl.load(wb_ptr + gb + 4, mask=mask, other=0.0) + 1.0e-5
    ey = tl.load(wb_ptr + gb + 5, mask=mask, other=0.0) + 1.0e-5
    ez = tl.load(wb_ptr + gb + 6, mask=mask, other=0.0) + 1.0e-5
    en = tl.load(enable_ptr + flat, mask=mask, other=0).to(tl.float32)

    ob = flat * 28
    tl.store(pack_ptr + ob + 0, r00, mask=mask); tl.store(pack_ptr + ob + 1, r01, mask=mask); tl.store(pack_ptr + ob + 2, r02, mask=mask)
    tl.store(pack_ptr + ob + 3, r10, mask=mask); tl.store(pack_ptr + ob + 4, r11, mask=mask); tl.store(pack_ptr + ob + 5, r12, mask=mask)
    tl.store(pack_ptr + ob + 6, r20, mask=mask); tl.store(pack_ptr + ob + 7, r21, mask=mask); tl.store(pack_ptr + ob + 8, r22, mask=mask)
    tl.store(pack_ptr + ob + 9, tx, mask=mask);  tl.store(pack_ptr + ob + 10, ty, mask=mask); tl.store(pack_ptr + ob + 11, tz, mask=mask)
    tl.store(pack_ptr + ob + 12, ax, mask=mask); tl.store(pack_ptr + ob + 13, ay, mask=mask); tl.store(pack_ptr + ob + 14, az, mask=mask)
    tl.store(pack_ptr + ob + 15, ux, mask=mask); tl.store(pack_ptr + ob + 16, uy, mask=mask); tl.store(pack_ptr + ob + 17, uz, mask=mask)
    tl.store(pack_ptr + ob + 18, slen, mask=mask); tl.store(pack_ptr + ob + 19, crad, mask=mask)
    tl.store(pack_ptr + ob + 20, en, mask=mask)
    tl.store(pack_ptr + ob + 21, cx - ex, mask=mask); tl.store(pack_ptr + ob + 22, cx + ex, mask=mask)
    tl.store(pack_ptr + ob + 23, cy - ey, mask=mask); tl.store(pack_ptr + ob + 24, cy + ey, mask=mask)
    tl.store(pack_ptr + ob + 25, cz - ez, mask=mask); tl.store(pack_ptr + ob + 26, cz + ez, mask=mask)


@triton.jit
def _v2_capsule_me_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr,
    weight_ptr, eta_ptr, smask_ptr, olayer_ptr,
    out_cost_ptr, out_grad_ptr,
    B, E, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    SWEPT: tl.constexpr, USE_MASK: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr, ADD_OUT: tl.constexpr, BLOCK_N: tl.constexpr,
):
    s_id = tl.program_id(0)
    bh = B * H
    idx = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < bh
    b_id = idx // H
    h_id = idx % H
    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw >= 0) & (e_raw < E)
    m_row = tl.where(mask_rows > 1, e_raw, 0)
    valid_env = valid_env & (m_row >= 0) & (m_row < mask_rows)
    if USE_MASK:
        smask = tl.load(smask_ptr + tl.where(valid_env, m_row, 0) * S + s_id, mask=mask, other=-1)

    rad = tl.load(radii_ptr + s_id)
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    sbh = S * bh
    px = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    if SWEPT:
        has_prev = h_id > 0
        has_next = h_id < (H - 1)
        idx_p = tl.where(has_prev, idx - 1, idx)
        idx_n = tl.where(has_next, idx + 1, idx)
        px_p = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        py_p = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        pz_p = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        px_n = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        py_n = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        pz_n = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        mp_x = tl.where(has_prev, 0.5 * (px + px_p), px); mp_y = tl.where(has_prev, 0.5 * (py + py_p), py); mp_z = tl.where(has_prev, 0.5 * (pz + pz_p), pz)
        mn_x = tl.where(has_next, 0.5 * (px + px_n), px); mn_y = tl.where(has_next, 0.5 * (py + py_n), py); mn_z = tl.where(has_next, 0.5 * (pz + pz_n), pz)
        q_lo_x = tl.minimum(px, tl.minimum(mp_x, mn_x)) - adj_r; q_hi_x = tl.maximum(px, tl.maximum(mp_x, mn_x)) + adj_r
        q_lo_y = tl.minimum(py, tl.minimum(mp_y, mn_y)) - adj_r; q_hi_y = tl.maximum(py, tl.maximum(mp_y, mn_y)) + adj_r
        q_lo_z = tl.minimum(pz, tl.minimum(mp_z, mn_z)) - adj_r; q_hi_z = tl.maximum(pz, tl.maximum(mp_z, mn_z)) + adj_r
    else:
        q_lo_x = px - adj_r; q_hi_x = px + adj_r
        q_lo_y = py - adj_r; q_hi_y = py + adj_r
        q_lo_z = pz - adj_r; q_hi_z = pz + adj_r

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    m_any = mask & rad_ok
    if tl.sum(m_any.to(tl.int32), axis=0) > 0:
        e_min = tl.min(tl.where(m_any, e_raw, E), axis=0)
        e_max = tl.max(tl.where(m_any, e_raw, -1), axis=0)
        for e in range(e_min, e_max + 1):
            in_e = m_any & (e_raw == e)
            if tl.sum(in_e.to(tl.int32), axis=0) > 0:
                sx_lo = tl.min(tl.where(in_e, q_lo_x, 1.0e9), axis=0); sx_hi = tl.max(tl.where(in_e, q_hi_x, -1.0e9), axis=0)
                sy_lo = tl.min(tl.where(in_e, q_lo_y, 1.0e9), axis=0); sy_hi = tl.max(tl.where(in_e, q_hi_y, -1.0e9), axis=0)
                sz_lo = tl.min(tl.where(in_e, q_lo_z, 1.0e9), axis=0); sz_hi = tl.max(tl.where(in_e, q_hi_z, -1.0e9), axis=0)
                nb_live = tl.minimum(tl.load(count_ptr + e), O)
                for ob_i in range(0, nb_live):
                    flat_o = e * O + ob_i
                    bo = flat_o * 28
                    en_f = tl.load(pack_ptr + bo + 20)
                    bx_lo = tl.load(pack_ptr + bo + 21); bx_hi = tl.load(pack_ptr + bo + 22)
                    by_lo = tl.load(pack_ptr + bo + 23); by_hi = tl.load(pack_ptr + bo + 24)
                    bz_lo = tl.load(pack_ptr + bo + 25); bz_hi = tl.load(pack_ptr + bo + 26)
                    if (en_f > 0.5) & (sx_hi >= bx_lo) & (sx_lo <= bx_hi) & (sy_hi >= by_lo) & (sy_lo <= by_hi) & (sz_hi >= bz_lo) & (sz_lo <= bz_hi):
                        active = in_e
                        if USE_MASK:
                            olayer = tl.load(olayer_ptr + flat_o)
                            active = active & ((smask & olayer) != 0)
                        r00 = tl.load(pack_ptr + bo + 0); r01 = tl.load(pack_ptr + bo + 1); r02 = tl.load(pack_ptr + bo + 2)
                        r10 = tl.load(pack_ptr + bo + 3); r11 = tl.load(pack_ptr + bo + 4); r12 = tl.load(pack_ptr + bo + 5)
                        r20 = tl.load(pack_ptr + bo + 6); r21 = tl.load(pack_ptr + bo + 7); r22 = tl.load(pack_ptr + bo + 8)
                        tx = tl.load(pack_ptr + bo + 9); ty = tl.load(pack_ptr + bo + 10); tz = tl.load(pack_ptr + bo + 11)
                        ax = tl.load(pack_ptr + bo + 12); ay = tl.load(pack_ptr + bo + 13); az = tl.load(pack_ptr + bo + 14)
                        ux = tl.load(pack_ptr + bo + 15); uy = tl.load(pack_ptr + bo + 16); uz = tl.load(pack_ptr + bo + 17)
                        slen = tl.load(pack_ptr + bo + 18); crad = tl.load(pack_ptr + bo + 19)

                        lx = r00 * px + r01 * py + r02 * pz + tx
                        ly = r10 * px + r11 * py + r12 * pz + ty
                        lz = r20 * px + r21 * py + r22 * pz + tz
                        sdf0, gx0, gy0, gz0 = _capsule_sdf_grad(lx, ly, lz, ax, ay, az, ux, uy, uz, slen, crad)
                        c0, agx0, agy0, agz0, pen0 = _act_cost_grad(sdf0, gx0, gy0, gz0, adj_r, eta_val, safe_eta)
                        cb = c0; gxb = agx0; gyb = agy0; gzb = agz0

                        if SWEPT:
                            lxp = r00 * px_p + r01 * py_p + r02 * pz_p + tx
                            lyp = r10 * px_p + r11 * py_p + r12 * pz_p + ty
                            lzp = r20 * px_p + r21 * py_p + r22 * pz_p + tz
                            dxp = lxp - lx; dyp = lyp - ly; dzp = lzp - lz
                            hdp = 0.5 * tl.sqrt(dxp * dxp + dyp * dyp + dzp * dzp)
                            do_p = has_prev & (hdp > 0.0)
                            cb = cb + tl.where(do_p, c0, 0.0)
                            gxb = gxb + tl.where(do_p, agx0, 0.0); gyb = gyb + tl.where(do_p, agy0, 0.0); gzb = gzb + tl.where(do_p, agz0, 0.0)
                            inv_p = 0.5 / tl.maximum(hdp, 0.001)
                            spx = dxp * inv_p; spy = dyp * inv_p; spz = dzp * inv_p
                            jp = _sweep_jump(pen0, adj_r)
                            for _ in range(2):
                                take = active & do_p & (jp < hdp)
                                if tl.sum(take.to(tl.int32), axis=0) > 0:
                                    sd_s, sx_s, sy_s, sz_s = _capsule_sdf_grad(lx + jp * spx, ly + jp * spy, lz + jp * spz, ax, ay, az, ux, uy, uz, slen, crad)
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    cb = cb + tl.where(take, cs, 0.0)
                                    gxb = gxb + tl.where(take, gxs, 0.0); gyb = gyb + tl.where(take, gys, 0.0); gzb = gzb + tl.where(take, gzs, 0.0)
                                    jp = jp + _sweep_jump(ps, adj_r)

                            lxn = r00 * px_n + r01 * py_n + r02 * pz_n + tx
                            lyn = r10 * px_n + r11 * py_n + r12 * pz_n + ty
                            lzn = r20 * px_n + r21 * py_n + r22 * pz_n + tz
                            dxn = lxn - lx; dyn = lyn - ly; dzn = lzn - lz
                            hdn = 0.5 * tl.sqrt(dxn * dxn + dyn * dyn + dzn * dzn)
                            do_n = has_next & (hdn > 0.0)
                            cb = cb + tl.where(do_n, c0, 0.0)
                            gxb = gxb + tl.where(do_n, agx0, 0.0); gyb = gyb + tl.where(do_n, agy0, 0.0); gzb = gzb + tl.where(do_n, agz0, 0.0)
                            inv_n = 0.5 / tl.maximum(hdn, 0.001)
                            snx = dxn * inv_n; sny = dyn * inv_n; snz = dzn * inv_n
                            jn = _sweep_jump(pen0, adj_r)
                            for _ in range(2):
                                take = active & do_n & (jn < hdn)
                                if tl.sum(take.to(tl.int32), axis=0) > 0:
                                    sd_s, sx_s, sy_s, sz_s = _capsule_sdf_grad(lx + jn * snx, ly + jn * sny, lz + jn * snz, ax, ay, az, ux, uy, uz, slen, crad)
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    cb = cb + tl.where(take, cs, 0.0)
                                    gxb = gxb + tl.where(take, gxs, 0.0); gyb = gyb + tl.where(take, gys, 0.0); gzb = gzb + tl.where(take, gzs, 0.0)
                                    jn = jn + _sweep_jump(ps, adj_r)

                        act_hit = active & (cb > 0.0)
                        tot_cost = tot_cost + tl.where(act_hit, cb, 0.0)
                        if COMPUTE_GRAD:
                            tot_gx = tot_gx + tl.where(act_hit, r00 * gxb + r10 * gyb + r20 * gzb, 0.0)
                            tot_gy = tot_gy + tl.where(act_hit, r01 * gxb + r11 * gyb + r21 * gzb, 0.0)
                            tot_gz = tot_gz + tl.where(act_hit, r02 * gxb + r12 * gyb + r22 * gzb, 0.0)

    c_off = s_id * bh + idx
    if ADD_OUT:
        tl.store(out_cost_ptr + c_off, tl.load(out_cost_ptr + c_off, mask=mask, other=0.0) + tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tl.load(out_grad_ptr + 0 * sbh + c_off, mask=mask, other=0.0) + tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tl.load(out_grad_ptr + 1 * sbh + c_off, mask=mask, other=0.0) + tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tl.load(out_grad_ptr + 2 * sbh + c_off, mask=mask, other=0.0) + tot_gz * w_val, mask=mask)
    else:
        tl.store(out_cost_ptr + c_off, tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tot_gz * w_val, mask=mask)


# ==============================================================================
# 4. Multi-Env Analytic Cylinder Packing & Static/Swept SoA Kernels
# ==============================================================================

@triton.jit
def _pack_cylinders_me_kernel(
    inv_pose_ptr, params_ptr, wb_ptr, enable_ptr, pack_ptr,
    max_n: tl.constexpr, PSTR: tl.constexpr, BLOCK_O: tl.constexpr,
):
    e = tl.program_id(0)
    o = tl.arange(0, BLOCK_O)
    mask = o < max_n
    flat = e * max_n + o
    pb = flat * PSTR
    tx = tl.load(inv_pose_ptr + pb + 0, mask=mask, other=0.0)
    ty = tl.load(inv_pose_ptr + pb + 1, mask=mask, other=0.0)
    tz = tl.load(inv_pose_ptr + pb + 2, mask=mask, other=0.0)
    qw = tl.load(inv_pose_ptr + pb + 3, mask=mask, other=1.0)
    qx = tl.load(inv_pose_ptr + pb + 4, mask=mask, other=0.0)
    qy = tl.load(inv_pose_ptr + pb + 5, mask=mask, other=0.0)
    qz = tl.load(inv_pose_ptr + pb + 6, mask=mask, other=0.0)

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz
    r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)

    rad_c = tl.load(params_ptr + flat * 4 + 0, mask=mask, other=0.0)
    hz = 0.5 * tl.load(params_ptr + flat * 4 + 1, mask=mask, other=0.0)
    gb = flat * 8
    cx = tl.load(wb_ptr + gb + 0, mask=mask, other=0.0)
    cy = tl.load(wb_ptr + gb + 1, mask=mask, other=0.0)
    cz = tl.load(wb_ptr + gb + 2, mask=mask, other=0.0)
    ex = tl.load(wb_ptr + gb + 4, mask=mask, other=0.0) + 1.0e-5
    ey = tl.load(wb_ptr + gb + 5, mask=mask, other=0.0) + 1.0e-5
    ez = tl.load(wb_ptr + gb + 6, mask=mask, other=0.0) + 1.0e-5
    en = tl.load(enable_ptr + flat, mask=mask, other=0).to(tl.float32)

    ob = flat * 22
    tl.store(pack_ptr + ob + 0, r00, mask=mask); tl.store(pack_ptr + ob + 1, r01, mask=mask); tl.store(pack_ptr + ob + 2, r02, mask=mask)
    tl.store(pack_ptr + ob + 3, r10, mask=mask); tl.store(pack_ptr + ob + 4, r11, mask=mask); tl.store(pack_ptr + ob + 5, r12, mask=mask)
    tl.store(pack_ptr + ob + 6, r20, mask=mask); tl.store(pack_ptr + ob + 7, r21, mask=mask); tl.store(pack_ptr + ob + 8, r22, mask=mask)
    tl.store(pack_ptr + ob + 9, tx, mask=mask);  tl.store(pack_ptr + ob + 10, ty, mask=mask); tl.store(pack_ptr + ob + 11, tz, mask=mask)
    tl.store(pack_ptr + ob + 12, rad_c, mask=mask); tl.store(pack_ptr + ob + 13, hz, mask=mask)
    tl.store(pack_ptr + ob + 14, en, mask=mask)
    tl.store(pack_ptr + ob + 15, cx - ex, mask=mask); tl.store(pack_ptr + ob + 16, cx + ex, mask=mask)
    tl.store(pack_ptr + ob + 17, cy - ey, mask=mask); tl.store(pack_ptr + ob + 18, cy + ey, mask=mask)
    tl.store(pack_ptr + ob + 19, cz - ez, mask=mask); tl.store(pack_ptr + ob + 20, cz + ez, mask=mask)


@triton.jit
def _v2_cylinder_me_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr,
    weight_ptr, eta_ptr, smask_ptr, olayer_ptr,
    out_cost_ptr, out_grad_ptr,
    B, E, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    SWEPT: tl.constexpr, USE_MASK: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr, ADD_OUT: tl.constexpr, BLOCK_N: tl.constexpr,
):
    s_id = tl.program_id(0)
    bh = B * H
    idx = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < bh
    b_id = idx // H
    h_id = idx % H
    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw >= 0) & (e_raw < E)
    m_row = tl.where(mask_rows > 1, e_raw, 0)
    valid_env = valid_env & (m_row >= 0) & (m_row < mask_rows)
    if USE_MASK:
        smask = tl.load(smask_ptr + tl.where(valid_env, m_row, 0) * S + s_id, mask=mask, other=-1)

    rad = tl.load(radii_ptr + s_id)
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    sbh = S * bh
    px = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    if SWEPT:
        has_prev = h_id > 0
        has_next = h_id < (H - 1)
        idx_p = tl.where(has_prev, idx - 1, idx)
        idx_n = tl.where(has_next, idx + 1, idx)
        px_p = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        py_p = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        pz_p = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        px_n = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        py_n = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        pz_n = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        mp_x = tl.where(has_prev, 0.5 * (px + px_p), px); mp_y = tl.where(has_prev, 0.5 * (py + py_p), py); mp_z = tl.where(has_prev, 0.5 * (pz + pz_p), pz)
        mn_x = tl.where(has_next, 0.5 * (px + px_n), px); mn_y = tl.where(has_next, 0.5 * (py + py_n), py); mn_z = tl.where(has_next, 0.5 * (pz + pz_n), pz)
        q_lo_x = tl.minimum(px, tl.minimum(mp_x, mn_x)) - adj_r; q_hi_x = tl.maximum(px, tl.maximum(mp_x, mn_x)) + adj_r
        q_lo_y = tl.minimum(py, tl.minimum(mp_y, mn_y)) - adj_r; q_hi_y = tl.maximum(py, tl.maximum(mp_y, mn_y)) + adj_r
        q_lo_z = tl.minimum(pz, tl.minimum(mp_z, mn_z)) - adj_r; q_hi_z = tl.maximum(pz, tl.maximum(mp_z, mn_z)) + adj_r
    else:
        q_lo_x = px - adj_r; q_hi_x = px + adj_r
        q_lo_y = py - adj_r; q_hi_y = py + adj_r
        q_lo_z = pz - adj_r; q_hi_z = pz + adj_r

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    m_any = mask & rad_ok
    if tl.sum(m_any.to(tl.int32), axis=0) > 0:
        e_min = tl.min(tl.where(m_any, e_raw, E), axis=0)
        e_max = tl.max(tl.where(m_any, e_raw, -1), axis=0)
        for e in range(e_min, e_max + 1):
            in_e = m_any & (e_raw == e)
            if tl.sum(in_e.to(tl.int32), axis=0) > 0:
                sx_lo = tl.min(tl.where(in_e, q_lo_x, 1.0e9), axis=0); sx_hi = tl.max(tl.where(in_e, q_hi_x, -1.0e9), axis=0)
                sy_lo = tl.min(tl.where(in_e, q_lo_y, 1.0e9), axis=0); sy_hi = tl.max(tl.where(in_e, q_hi_y, -1.0e9), axis=0)
                sz_lo = tl.min(tl.where(in_e, q_lo_z, 1.0e9), axis=0); sz_hi = tl.max(tl.where(in_e, q_hi_z, -1.0e9), axis=0)
                nb_live = tl.minimum(tl.load(count_ptr + e), O)
                for ob_i in range(0, nb_live):
                    flat_o = e * O + ob_i
                    bo = flat_o * 22
                    en_f = tl.load(pack_ptr + bo + 14)
                    bx_lo = tl.load(pack_ptr + bo + 15); bx_hi = tl.load(pack_ptr + bo + 16)
                    by_lo = tl.load(pack_ptr + bo + 17); by_hi = tl.load(pack_ptr + bo + 18)
                    bz_lo = tl.load(pack_ptr + bo + 19); bz_hi = tl.load(pack_ptr + bo + 20)
                    if (en_f > 0.5) & (sx_hi >= bx_lo) & (sx_lo <= bx_hi) & (sy_hi >= by_lo) & (sy_lo <= by_hi) & (sz_hi >= bz_lo) & (sz_lo <= bz_hi):
                        active = in_e
                        if USE_MASK:
                            olayer = tl.load(olayer_ptr + flat_o)
                            active = active & ((smask & olayer) != 0)
                        r00 = tl.load(pack_ptr + bo + 0); r01 = tl.load(pack_ptr + bo + 1); r02 = tl.load(pack_ptr + bo + 2)
                        r10 = tl.load(pack_ptr + bo + 3); r11 = tl.load(pack_ptr + bo + 4); r12 = tl.load(pack_ptr + bo + 5)
                        r20 = tl.load(pack_ptr + bo + 6); r21 = tl.load(pack_ptr + bo + 7); r22 = tl.load(pack_ptr + bo + 8)
                        tx = tl.load(pack_ptr + bo + 9); ty = tl.load(pack_ptr + bo + 10); tz = tl.load(pack_ptr + bo + 11)
                        rad_c = tl.load(pack_ptr + bo + 12); hz = tl.load(pack_ptr + bo + 13)

                        lx = r00 * px + r01 * py + r02 * pz + tx
                        ly = r10 * px + r11 * py + r12 * pz + ty
                        lz = r20 * px + r21 * py + r22 * pz + tz
                        sdf0, gx0, gy0, gz0 = _cylinder_sdf_grad(lx, ly, lz, rad_c, hz)
                        c0, agx0, agy0, agz0, pen0 = _act_cost_grad(sdf0, gx0, gy0, gz0, adj_r, eta_val, safe_eta)
                        cb = c0; gxb = agx0; gyb = agy0; gzb = agz0

                        if SWEPT:
                            lxp = r00 * px_p + r01 * py_p + r02 * pz_p + tx
                            lyp = r10 * px_p + r11 * py_p + r12 * pz_p + ty
                            lzp = r20 * px_p + r21 * py_p + r22 * pz_p + tz
                            dxp = lxp - lx; dyp = lyp - ly; dzp = lzp - lz
                            hdp = 0.5 * tl.sqrt(dxp * dxp + dyp * dyp + dzp * dzp)
                            do_p = has_prev & (hdp > 0.0)
                            cb = cb + tl.where(do_p, c0, 0.0)
                            gxb = gxb + tl.where(do_p, agx0, 0.0); gyb = gyb + tl.where(do_p, agy0, 0.0); gzb = gzb + tl.where(do_p, agz0, 0.0)
                            inv_p = 0.5 / tl.maximum(hdp, 0.001)
                            spx = dxp * inv_p; spy = dyp * inv_p; spz = dzp * inv_p
                            jp = _sweep_jump(pen0, adj_r)
                            for _ in range(2):
                                take = active & do_p & (jp < hdp)
                                if tl.sum(take.to(tl.int32), axis=0) > 0:
                                    sd_s, sx_s, sy_s, sz_s = _cylinder_sdf_grad(lx + jp * spx, ly + jp * spy, lz + jp * spz, rad_c, hz)
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    cb = cb + tl.where(take, cs, 0.0)
                                    gxb = gxb + tl.where(take, gxs, 0.0); gyb = gyb + tl.where(take, gys, 0.0); gzb = gzb + tl.where(take, gzs, 0.0)
                                    jp = jp + _sweep_jump(ps, adj_r)

                            lxn = r00 * px_n + r01 * py_n + r02 * pz_n + tx
                            lyn = r10 * px_n + r11 * py_n + r12 * pz_n + ty
                            lzn = r20 * px_n + r21 * py_n + r22 * pz_n + tz
                            dxn = lxn - lx; dyn = lyn - ly; dzn = lzn - lz
                            hdn = 0.5 * tl.sqrt(dxn * dxn + dyn * dyn + dzn * dzn)
                            do_n = has_next & (hdn > 0.0)
                            cb = cb + tl.where(do_n, c0, 0.0)
                            gxb = gxb + tl.where(do_n, agx0, 0.0); gyb = gyb + tl.where(do_n, agy0, 0.0); gzb = gzb + tl.where(do_n, agz0, 0.0)
                            inv_n = 0.5 / tl.maximum(hdn, 0.001)
                            snx = dxn * inv_n; sny = dyn * inv_n; snz = dzn * inv_n
                            jn = _sweep_jump(pen0, adj_r)
                            for _ in range(2):
                                take = active & do_n & (jn < hdn)
                                if tl.sum(take.to(tl.int32), axis=0) > 0:
                                    sd_s, sx_s, sy_s, sz_s = _cylinder_sdf_grad(lx + jn * snx, ly + jn * sny, lz + jn * snz, rad_c, hz)
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    cb = cb + tl.where(take, cs, 0.0)
                                    gxb = gxb + tl.where(take, gxs, 0.0); gyb = gyb + tl.where(take, gys, 0.0); gzb = gzb + tl.where(take, gzs, 0.0)
                                    jn = jn + _sweep_jump(ps, adj_r)

                        act_hit = active & (cb > 0.0)
                        tot_cost = tot_cost + tl.where(act_hit, cb, 0.0)
                        if COMPUTE_GRAD:
                            tot_gx = tot_gx + tl.where(act_hit, r00 * gxb + r10 * gyb + r20 * gzb, 0.0)
                            tot_gy = tot_gy + tl.where(act_hit, r01 * gxb + r11 * gyb + r21 * gzb, 0.0)
                            tot_gz = tot_gz + tl.where(act_hit, r02 * gxb + r12 * gyb + r22 * gzb, 0.0)

    c_off = s_id * bh + idx
    if ADD_OUT:
        tl.store(out_cost_ptr + c_off, tl.load(out_cost_ptr + c_off, mask=mask, other=0.0) + tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tl.load(out_grad_ptr + 0 * sbh + c_off, mask=mask, other=0.0) + tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tl.load(out_grad_ptr + 1 * sbh + c_off, mask=mask, other=0.0) + tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tl.load(out_grad_ptr + 2 * sbh + c_off, mask=mask, other=0.0) + tot_gz * w_val, mask=mask)
    else:
        tl.store(out_cost_ptr + c_off, tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tot_gz * w_val, mask=mask)


# ==============================================================================
# 5. Multi-Env Voxel ESDF Packing & Static/Swept SoA Kernels
# ==============================================================================

@triton.jit
def _pack_voxels_me_kernel(
    inv_pose_ptr, params_ptr, enable_ptr, pack_ptr,
    max_n: tl.constexpr, PSTR: tl.constexpr, BLOCK_O: tl.constexpr,
):
    e = tl.program_id(0)
    o = tl.arange(0, BLOCK_O)
    mask = o < max_n
    flat = e * max_n + o
    pb = flat * PSTR
    tx = tl.load(inv_pose_ptr + pb + 0, mask=mask, other=0.0)
    ty = tl.load(inv_pose_ptr + pb + 1, mask=mask, other=0.0)
    tz = tl.load(inv_pose_ptr + pb + 2, mask=mask, other=0.0)
    qw = tl.load(inv_pose_ptr + pb + 3, mask=mask, other=1.0)
    qx = tl.load(inv_pose_ptr + pb + 4, mask=mask, other=0.0)
    qy = tl.load(inv_pose_ptr + pb + 5, mask=mask, other=0.0)
    qz = tl.load(inv_pose_ptr + pb + 6, mask=mask, other=0.0)

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz
    r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)

    nx = tl.load(params_ptr + flat * 4 + 0, mask=mask, other=0.0)
    ny = tl.load(params_ptr + flat * 4 + 1, mask=mask, other=0.0)
    nz = tl.load(params_ptr + flat * 4 + 2, mask=mask, other=0.0)
    vs = tl.load(params_ptr + flat * 4 + 3, mask=mask, other=1.0)
    inv_v = 1.0 / tl.maximum(vs, 1.0e-6)
    en = tl.load(enable_ptr + flat, mask=mask, other=0).to(tl.float32)

    # Conservative world AABB of the voxel grid (expanded by 1 voxel for trilinear boundary)
    hx = 0.5 * nx * vs + vs
    hy = 0.5 * ny * vs + vs
    hz = 0.5 * nz * vs + vs
    cx = -(r00 * tx + r10 * ty + r20 * tz)
    cy = -(r01 * tx + r11 * ty + r21 * tz)
    cz = -(r02 * tx + r12 * ty + r22 * tz)
    ex = tl.abs(r00) * hx + tl.abs(r10) * hy + tl.abs(r20) * hz + 1.0e-4
    ey = tl.abs(r01) * hx + tl.abs(r11) * hy + tl.abs(r21) * hz + 1.0e-4
    ez = tl.abs(r02) * hx + tl.abs(r12) * hy + tl.abs(r22) * hz + 1.0e-4

    ob = flat * 24
    tl.store(pack_ptr + ob + 0, r00, mask=mask); tl.store(pack_ptr + ob + 1, r01, mask=mask); tl.store(pack_ptr + ob + 2, r02, mask=mask)
    tl.store(pack_ptr + ob + 3, r10, mask=mask); tl.store(pack_ptr + ob + 4, r11, mask=mask); tl.store(pack_ptr + ob + 5, r12, mask=mask)
    tl.store(pack_ptr + ob + 6, r20, mask=mask); tl.store(pack_ptr + ob + 7, r21, mask=mask); tl.store(pack_ptr + ob + 8, r22, mask=mask)
    tl.store(pack_ptr + ob + 9, tx, mask=mask);  tl.store(pack_ptr + ob + 10, ty, mask=mask); tl.store(pack_ptr + ob + 11, tz, mask=mask)
    tl.store(pack_ptr + ob + 12, nx, mask=mask); tl.store(pack_ptr + ob + 13, ny, mask=mask); tl.store(pack_ptr + ob + 14, nz, mask=mask)
    tl.store(pack_ptr + ob + 15, inv_v, mask=mask); tl.store(pack_ptr + ob + 16, en, mask=mask)
    tl.store(pack_ptr + ob + 17, cx - ex, mask=mask); tl.store(pack_ptr + ob + 18, cx + ex, mask=mask)
    tl.store(pack_ptr + ob + 19, cy - ey, mask=mask); tl.store(pack_ptr + ob + 20, cy + ey, mask=mask)
    tl.store(pack_ptr + ob + 21, cz - ez, mask=mask); tl.store(pack_ptr + ob + 22, cz + ez, mask=mask)


@triton.jit
def _v2_voxel_me_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, feat_ptr, count_ptr, env_ptr,
    weight_ptr, eta_ptr, smask_ptr, olayer_ptr,
    out_cost_ptr, out_grad_ptr,
    B, E, mask_rows, n_voxels_per_layer, max_dist,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    SWEPT: tl.constexpr, USE_MASK: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr, ADD_OUT: tl.constexpr, BLOCK_N: tl.constexpr,
):
    s_id = tl.program_id(0)
    bh = B * H
    idx = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < bh
    b_id = idx // H
    h_id = idx % H
    e_raw = tl.load(env_ptr + b_id, mask=mask, other=0)
    valid_env = (e_raw >= 0) & (e_raw < E)
    m_row = tl.where(mask_rows > 1, e_raw, 0)
    valid_env = valid_env & (m_row >= 0) & (m_row < mask_rows)
    if USE_MASK:
        smask = tl.load(smask_ptr + tl.where(valid_env, m_row, 0) * S + s_id, mask=mask, other=-1)

    rad = tl.load(radii_ptr + s_id)
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    adj_r = rad + eta_val
    rad_ok = (rad >= 0.0) & valid_env

    sbh = S * bh
    px = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx, mask=mask, other=0.0)
    if SWEPT:
        has_prev = h_id > 0
        has_next = h_id < (H - 1)
        idx_p = tl.where(has_prev, idx - 1, idx)
        idx_n = tl.where(has_next, idx + 1, idx)
        px_p = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        py_p = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        pz_p = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_p, mask=mask, other=0.0)
        px_n = tl.load(sph_xyz_ptr + 0 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        py_n = tl.load(sph_xyz_ptr + 1 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        pz_n = tl.load(sph_xyz_ptr + 2 * sbh + s_id * bh + idx_n, mask=mask, other=0.0)
        mp_x = tl.where(has_prev, 0.5 * (px + px_p), px); mp_y = tl.where(has_prev, 0.5 * (py + py_p), py); mp_z = tl.where(has_prev, 0.5 * (pz + pz_p), pz)
        mn_x = tl.where(has_next, 0.5 * (px + px_n), px); mn_y = tl.where(has_next, 0.5 * (py + py_n), py); mn_z = tl.where(has_next, 0.5 * (pz + pz_n), pz)
        q_lo_x = tl.minimum(px, tl.minimum(mp_x, mn_x)); q_hi_x = tl.maximum(px, tl.maximum(mp_x, mn_x))
        q_lo_y = tl.minimum(py, tl.minimum(mp_y, mn_y)); q_hi_y = tl.maximum(py, tl.maximum(mp_y, mn_y))
        q_lo_z = tl.minimum(pz, tl.minimum(mp_z, mn_z)); q_hi_z = tl.maximum(pz, tl.maximum(mp_z, mn_z))
    else:
        q_lo_x = px; q_hi_x = px; q_lo_y = py; q_hi_y = py; q_lo_z = pz; q_hi_z = pz

    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

    m_any = mask & rad_ok
    if tl.sum(m_any.to(tl.int32), axis=0) > 0:
        e_min = tl.min(tl.where(m_any, e_raw, E), axis=0)
        e_max = tl.max(tl.where(m_any, e_raw, -1), axis=0)
        for e in range(e_min, e_max + 1):
            in_e = m_any & (e_raw == e)
            if tl.sum(in_e.to(tl.int32), axis=0) > 0:
                sx_lo = tl.min(tl.where(in_e, q_lo_x, 1.0e9), axis=0); sx_hi = tl.max(tl.where(in_e, q_hi_x, -1.0e9), axis=0)
                sy_lo = tl.min(tl.where(in_e, q_lo_y, 1.0e9), axis=0); sy_hi = tl.max(tl.where(in_e, q_hi_y, -1.0e9), axis=0)
                sz_lo = tl.min(tl.where(in_e, q_lo_z, 1.0e9), axis=0); sz_hi = tl.max(tl.where(in_e, q_hi_z, -1.0e9), axis=0)
                nb_live = tl.minimum(tl.load(count_ptr + e), O)
                for ob_i in range(0, nb_live):
                    flat_o = e * O + ob_i
                    bo = flat_o * 24
                    en_f = tl.load(pack_ptr + bo + 16)
                    bx_lo = tl.load(pack_ptr + bo + 17); bx_hi = tl.load(pack_ptr + bo + 18)
                    by_lo = tl.load(pack_ptr + bo + 19); by_hi = tl.load(pack_ptr + bo + 20)
                    bz_lo = tl.load(pack_ptr + bo + 21); bz_hi = tl.load(pack_ptr + bo + 22)
                    if (en_f > 0.5) & (sx_hi >= bx_lo) & (sx_lo <= bx_hi) & (sy_hi >= by_lo) & (sy_lo <= by_hi) & (sz_hi >= bz_lo) & (sz_lo <= bz_hi):
                        active = in_e
                        if USE_MASK:
                            olayer = tl.load(olayer_ptr + flat_o)
                            active = active & ((smask & olayer) != 0)
                        r00 = tl.load(pack_ptr + bo + 0); r01 = tl.load(pack_ptr + bo + 1); r02 = tl.load(pack_ptr + bo + 2)
                        r10 = tl.load(pack_ptr + bo + 3); r11 = tl.load(pack_ptr + bo + 4); r12 = tl.load(pack_ptr + bo + 5)
                        r20 = tl.load(pack_ptr + bo + 6); r21 = tl.load(pack_ptr + bo + 7); r22 = tl.load(pack_ptr + bo + 8)
                        tx = tl.load(pack_ptr + bo + 9); ty = tl.load(pack_ptr + bo + 10); tz = tl.load(pack_ptr + bo + 11)
                        nx_i = tl.load(pack_ptr + bo + 12).to(tl.int32)
                        ny_i = tl.load(pack_ptr + bo + 13).to(tl.int32)
                        nz_i = tl.load(pack_ptr + bo + 14).to(tl.int32)
                        inv_v = tl.load(pack_ptr + bo + 15)
                        lstart = flat_o * n_voxels_per_layer

                        lx = r00 * px + r01 * py + r02 * pz + tx
                        ly = r10 * px + r11 * py + r12 * pz + ty
                        lz = r20 * px + r21 * py + r22 * pz + tz
                        if not SWEPT:
                            sdf0, gx0, gy0, gz0 = _voxel_sdf_grad(feat_ptr, lstart, lx, ly, lz, nx_i, ny_i, nz_i, inv_v, max_dist)
                            cb, gxb, gyb, gzb, _ = _act_cost_grad(sdf0, gx0, gy0, gz0, adj_r, eta_val, safe_eta)
                        else:
                            lxp = r00 * px_p + r01 * py_p + r02 * pz_p + tx
                            lyp = r10 * px_p + r11 * py_p + r12 * pz_p + ty
                            lzp = r20 * px_p + r21 * py_p + r22 * pz_p + tz
                            dxp = lxp - lx; dyp = lyp - ly; dzp = lzp - lz
                            hdp = 0.5 * tl.sqrt(dxp * dxp + dyp * dyp + dzp * dzp)
                            do_p = has_prev & (hdp > 0.0)
                            inv_p = 0.5 / tl.maximum(hdp, 0.001)
                            spx = dxp * inv_p; spy = dyp * inv_p; spz = dzp * inv_p

                            lxn = r00 * px_n + r01 * py_n + r02 * pz_n + tx
                            lyn = r10 * px_n + r11 * py_n + r12 * pz_n + ty
                            lzn = r20 * px_n + r21 * py_n + r22 * pz_n + tz
                            dxn = lxn - lx; dyn = lyn - ly; dzn = lzn - lz
                            hdn = 0.5 * tl.sqrt(dxn * dxn + dyn * dyn + dzn * dzn)
                            do_n = has_next & (hdn > 0.0)
                            inv_n = 0.5 / tl.maximum(hdn, 0.001)
                            snx = dxn * inv_n; sny = dyn * inv_n; snz = dzn * inv_n

                            cb = tl.zeros([BLOCK_N], dtype=tl.float32)
                            gxb = tl.zeros([BLOCK_N], dtype=tl.float32)
                            gyb = tl.zeros([BLOCK_N], dtype=tl.float32)
                            gzb = tl.zeros([BLOCK_N], dtype=tl.float32)
                            jp = tl.zeros([BLOCK_N], dtype=tl.float32)
                            jn = tl.zeros([BLOCK_N], dtype=tl.float32)
                            for st in range(5):
                                is_c = st == 0
                                is_p = (st == 1) | (st == 2)
                                qx_s = tl.where(is_c, lx, tl.where(is_p, lx + jp * spx, lx + jn * snx))
                                qy_s = tl.where(is_c, ly, tl.where(is_p, ly + jp * spy, ly + jn * sny))
                                qz_s = tl.where(is_c, lz, tl.where(is_p, lz + jp * spz, lz + jn * snz))
                                sd_s, sx_s, sy_s, sz_s = _voxel_sdf_grad(feat_ptr, lstart, qx_s, qy_s, qz_s, nx_i, ny_i, nz_i, inv_v, max_dist)
                                cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                jmp = _sweep_jump(ps, adj_r)
                                mult = tl.where(is_c, 1.0 + do_p.to(tl.float32) + do_n.to(tl.float32), tl.where(is_p, (do_p & (jp < hdp)).to(tl.float32), (do_n & (jn < hdn)).to(tl.float32)))
                                cb = cb + cs * mult
                                gxb = gxb + gxs * mult
                                gyb = gyb + gys * mult
                                gzb = gzb + gzs * mult
                                jp = tl.where(is_c, jmp, tl.where(is_p, jp + jmp, jp))
                                jn = tl.where(is_c, jmp, tl.where((~is_c) & (~is_p), jn + jmp, jn))

                        act_hit = active & (cb > 0.0)
                        tot_cost = tot_cost + tl.where(act_hit, cb, 0.0)
                        if COMPUTE_GRAD:
                            tot_gx = tot_gx + tl.where(act_hit, r00 * gxb + r10 * gyb + r20 * gzb, 0.0)
                            tot_gy = tot_gy + tl.where(act_hit, r01 * gxb + r11 * gyb + r21 * gzb, 0.0)
                            tot_gz = tot_gz + tl.where(act_hit, r02 * gxb + r12 * gyb + r22 * gzb, 0.0)

    c_off = s_id * bh + idx
    if ADD_OUT:
        tl.store(out_cost_ptr + c_off, tl.load(out_cost_ptr + c_off, mask=mask, other=0.0) + tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tl.load(out_grad_ptr + 0 * sbh + c_off, mask=mask, other=0.0) + tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tl.load(out_grad_ptr + 1 * sbh + c_off, mask=mask, other=0.0) + tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tl.load(out_grad_ptr + 2 * sbh + c_off, mask=mask, other=0.0) + tot_gz * w_val, mask=mask)
    else:
        tl.store(out_cost_ptr + c_off, tot_cost * w_val, mask=mask)
        if COMPUTE_GRAD:
            tl.store(out_grad_ptr + 0 * sbh + c_off, tot_gx * w_val, mask=mask)
            tl.store(out_grad_ptr + 1 * sbh + c_off, tot_gy * w_val, mask=mask)
            tl.store(out_grad_ptr + 2 * sbh + c_off, tot_gz * w_val, mask=mask)


# ==============================================================================
# 6. Multi-Env 3D Triangle Mesh BVH+SDF Engine (Native NPU, Zero Warp CUDA!)
# ==============================================================================

def _build_mesh_bvh_and_chunks(triangles: np.ndarray, block: int):
    """Build exact pre-order Stackless Binary BVH + TB=block triangle chunks.

    Internal node bounds are computed strictly bottom-up from children's float32
    bounds (`min` of mins, `max` of maxes) so every parent box strictly encloses
    all descendant leaf tiles in IEEE-754 float32 (bit-exact pruning).
    """
    n = len(triangles)
    if n == 0:
        return (
            [],
            np.zeros((1, 6), dtype=np.float32),
            np.array([1], dtype=np.int32),
            np.array([-1], dtype=np.int32),
        )
    centroids = triangles.mean(axis=1)
    order = np.arange(n, dtype=np.int32)
    chunks = []
    node_bounds = []
    node_escape = []
    node_tile = []

    def build(idx):
        my_idx = len(node_bounds)
        node_bounds.append(None)
        node_escape.append(0)
        node_tile.append(-1)
        m = len(idx)
        if m <= block:
            tile_id = len(chunks)
            chunks.append(idx)
            sub = triangles[idx]
            b6 = np.empty(6, dtype=np.float32)
            b6[:3] = sub.min(axis=(0, 1))
            b6[3:] = sub.max(axis=(0, 1))
            node_bounds[my_idx] = b6
            node_tile[my_idx] = tile_id
            node_escape[my_idx] = my_idx + 1
            return b6
        c = centroids[idx]
        span = c.max(axis=0) - c.min(axis=0)
        axis = int(np.argmax(span))
        n_tiles = (m + block - 1) // block
        k = (n_tiles // 2) * block
        part = np.argpartition(c[:, axis], k)
        b_left = build(idx[part[:k]])
        b_right = build(idx[part[k:]])
        b6 = np.empty(6, dtype=np.float32)
        b6[:3] = np.minimum(b_left[:3], b_right[:3])
        b6[3:] = np.maximum(b_left[3:], b_right[3:])
        node_bounds[my_idx] = b6
        node_escape[my_idx] = len(node_bounds)
        return b6

    build(order)
    return (
        chunks,
        np.stack(node_bounds, axis=0).astype(np.float32, copy=False),
        np.asarray(node_escape, dtype=np.int32),
        np.asarray(node_tile, dtype=np.int32),
    )


def _partition_mesh_triangles(triangles: np.ndarray, block: int):
    chunks, _, _, _ = _build_mesh_bvh_and_chunks(triangles, block)
    return chunks


@triton.jit
def _tri_tile_dist_inline(TRI, TRI_OK, tile, lx, ly, lz, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    valid = tl.load(TRI_OK + tile * BLOCK + i) != 0
    at = tile * 9 * BLOCK + i
    ax = tl.load(TRI + at, valid, 0.0); ay = tl.load(TRI + at + BLOCK, valid, 0.0); az = tl.load(TRI + at + 2 * BLOCK, valid, 0.0)
    bx = tl.load(TRI + at + 3 * BLOCK, valid, 0.0); by = tl.load(TRI + at + 4 * BLOCK, valid, 0.0); bz = tl.load(TRI + at + 5 * BLOCK, valid, 0.0)
    cx = tl.load(TRI + at + 6 * BLOCK, valid, 0.0); cy = tl.load(TRI + at + 7 * BLOCK, valid, 0.0); cz = tl.load(TRI + at + 8 * BLOCK, valid, 0.0)
    abx = bx - ax; aby = by - ay; abz = bz - az
    acx = cx - ax; acy = cy - ay; acz = cz - az
    apx = lx - ax; apy = ly - ay; apz = lz - az
    bpx = lx - bx; bpy = ly - by; bpz = lz - bz
    cpx = lx - cx; cpy = ly - cy; cpz = lz - cz
    d1 = (abx * apx + aby * apy) + abz * apz; d2 = (acx * apx + acy * apy) + acz * apz
    d3 = (abx * bpx + aby * bpy) + abz * bpz; d4 = (acx * bpx + acy * bpy) + acz * bpz
    d5 = (abx * cpx + aby * cpy) + abz * cpz; d6 = (acx * cpx + acy * cpy) + acz * cpz
    vc = d1 * d4 - d3 * d2; vb = d5 * d2 - d1 * d6; va = d3 * d6 - d5 * d4
    denom = (va + vb) + vc
    v = vb / tl.where(denom != 0.0, denom, 1.0); u = vc / tl.where(denom != 0.0, denom, 1.0)
    edge = (va <= 0.0) & (d4 >= d3) & (d5 >= d6)
    denom = (d4 - d3) + (d5 - d6); edge_u = (d4 - d3) / tl.where(denom != 0.0, denom, 1.0)
    v = tl.where(edge, 1.0 - edge_u, v); u = tl.where(edge, edge_u, u)
    edge = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    v = tl.where(edge, 0.0, v); u = tl.where(edge, d2 / tl.where(d2 != d6, d2 - d6, 1.0), u)
    vertex = (d6 >= 0.0) & (d5 <= d6)
    v = tl.where(vertex, 0.0, v); u = tl.where(vertex, 1.0, u)
    edge = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v = tl.where(edge, d1 / tl.where(d1 != d3, d1 - d3, 1.0), v); u = tl.where(edge, 0.0, u)
    vertex = (d3 >= 0.0) & (d4 <= d3)
    v = tl.where(vertex, 1.0, v); u = tl.where(vertex, 0.0, u)
    vertex = (d1 <= 0.0) & (d2 <= 0.0)
    v = tl.where(vertex, 0.0, v); u = tl.where(vertex, 0.0, u)
    wa = (1.0 - v) - u
    px0 = (wa * ax + v * bx) + u * cx
    py0 = (wa * ay + v * by) + u * cy
    pz0 = (wa * az + v * bz) + u * cz
    d2_v = ((px0 - lx) * (px0 - lx) + (py0 - ly) * (py0 - ly)) + (pz0 - lz) * (pz0 - lz)
    d2_v = tl.where(valid, d2_v, float("inf"))
    best = tl.min(d2_v, 0)
    idx_b = tl.min(tl.where(d2_v == best, i, 2147483647), 0)
    bx_p = tl.sum(tl.where(i == idx_b, px0, 0.0), 0)
    by_p = tl.sum(tl.where(i == idx_b, py0, 0.0), 0)
    bz_p = tl.sum(tl.where(i == idx_b, pz0, 0.0), 0)
    return best, bx_p, by_p, bz_p


@triton.jit
def _tri_tile_ray_inline(TRI, tile, nvalid, lx, ly, lz, axis, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    valid = i < nvalid
    at = tile * 9 * BLOCK + i
    ax0 = tl.load(TRI + at, valid, 0.0) - lx; ay0 = tl.load(TRI + at + BLOCK, valid, 0.0) - ly; az0 = tl.load(TRI + at + 2 * BLOCK, valid, 0.0) - lz
    bx0 = tl.load(TRI + at + 3 * BLOCK, valid, 0.0) - lx; by0 = tl.load(TRI + at + 4 * BLOCK, valid, 0.0) - ly; bz0 = tl.load(TRI + at + 5 * BLOCK, valid, 0.0) - lz
    cx0 = tl.load(TRI + at + 6 * BLOCK, valid, 0.0) - lx; cy0 = tl.load(TRI + at + 7 * BLOCK, valid, 0.0) - ly; cz0 = tl.load(TRI + at + 8 * BLOCK, valid, 0.0) - lz
    is0 = axis == 0
    is1 = axis == 1
    akx = tl.where(is0, ay0, tl.where(is1, az0, ax0))
    aky = tl.where(is0, az0, tl.where(is1, ax0, ay0))
    akz = tl.where(is0, ax0, tl.where(is1, ay0, az0))
    bkx = tl.where(is0, by0, tl.where(is1, bz0, bx0))
    bky = tl.where(is0, bz0, tl.where(is1, bx0, by0))
    bkz = tl.where(is0, bx0, tl.where(is1, by0, bz0))
    ckx = tl.where(is0, cy0, tl.where(is1, cz0, cx0))
    cky = tl.where(is0, cz0, tl.where(is1, cx0, cy0))
    ckz = tl.where(is0, cx0, tl.where(is1, cy0, cz0))

    u = _diff_prod(ckx, bky, cky, bkx)
    v = _diff_prod(akx, cky, aky, ckx)
    w = _diff_prod(bkx, aky, bky, akx)
    det = (u + v) + w
    mixed = ((u < 0.0) | (v < 0.0) | (w < 0.0)) & ((u > 0.0) | (v > 0.0) | (w > 0.0))
    t = ((u * akz + v * bkz) + w * ckz) / tl.where(det != 0.0, det, 1.0)
    t = tl.where(valid & (~mixed) & (det != 0.0) & (t >= 0.0), t, float("inf"))
    best = tl.min(t, 0)
    idx_b = tl.min(tl.where(t == best, i, 2147483647), 0)
    sgn = tl.sum(tl.where(i == idx_b, det, 0.0), 0)
    return best, sgn


@triton.jit
def _precompute_mesh_sdf_grid_kernel(
    TRI, TRI_OK, VALID, BVH_BOUNDS, BVH_ESCAPE, BVH_TILE, SDF_META, SDF_GRID,
    NODE_START, NODE_END, G,
    BLOCK: tl.constexpr,
):
    """Precompute exact 1-Lipschitz G^3 local-frame signed distance grid for one mesh via stackless BVH."""
    lo0 = tl.load(SDF_META + 0); lo1 = tl.load(SDF_META + 1); lo2 = tl.load(SDF_META + 2)
    dx = tl.load(SDF_META + 6); dy = tl.load(SDF_META + 7); dz = tl.load(SDF_META + 8)
    n_cells = G * G * G
    g2 = G * G
    inf_f = tl.full((), float("inf"), tl.float32)
    margin = 2.0e-5
    ci = tl.program_id(0)
    stride = tl.num_programs(0)
    while ci < n_cells:
        ix = ci // g2
        rem = ci - ix * g2
        iy = rem // G
        iz = rem - iy * G
        lx = lo0 + (ix.to(tl.float32) + 0.5) * dx
        ly = lo1 + (iy.to(tl.float32) + 0.5) * dy
        lz = lo2 + (iz.to(tl.float32) + 0.5) * dz

        best = inf_f
        node = tl.full((), NODE_START, tl.int32)
        while node < NODE_END:
            n0 = node * 6
            ax0 = tl.load(BVH_BOUNDS + n0 + 0) - margin; ay0 = tl.load(BVH_BOUNDS + n0 + 1) - margin; az0 = tl.load(BVH_BOUNDS + n0 + 2) - margin
            ax1 = tl.load(BVH_BOUNDS + n0 + 3) + margin; ay1 = tl.load(BVH_BOUNDS + n0 + 4) + margin; az1 = tl.load(BVH_BOUNDS + n0 + 5) + margin
            ddx = tl.maximum(tl.maximum(ax0 - lx, lx - ax1), 0.0)
            ddy = tl.maximum(tl.maximum(ay0 - ly, ly - ay1), 0.0)
            ddz = tl.maximum(tl.maximum(az0 - lz, lz - az1), 0.0)
            if (ddx * ddx + ddy * ddy + ddz * ddz) <= best:
                tile = tl.load(BVH_TILE + node)
                if tile >= 0:
                    bt, _, _, _ = _tri_tile_dist_inline(TRI, TRI_OK, tile, lx, ly, lz, BLOCK)
                    best = tl.minimum(best, bt)
                node = node + 1
            else:
                node = tl.load(BVH_ESCAPE + node)
        dist = tl.sqrt(best)

        still_in = best < inf_f
        axis = 0
        while (axis < 3) & still_in:
            rb = inf_f
            sb = tl.full((), 0.0, tl.float32)
            is0 = axis == 0
            is1 = axis == 1
            node = tl.full((), NODE_START, tl.int32)
            while node < NODE_END:
                n0 = node * 6
                ax0 = tl.load(BVH_BOUNDS + n0 + 0) - margin; ay0 = tl.load(BVH_BOUNDS + n0 + 1) - margin; az0 = tl.load(BVH_BOUNDS + n0 + 2) - margin
                ax1 = tl.load(BVH_BOUNDS + n0 + 3) + margin; ay1 = tl.load(BVH_BOUNDS + n0 + 4) + margin; az1 = tl.load(BVH_BOUNDS + n0 + 5) + margin
                hit_r = tl.where(
                    is0,
                    (ly >= ay0) & (ly <= ay1) & (lz >= az0) & (lz <= az1) & (lx <= ax1) & ((ax0 - lx) <= rb),
                    tl.where(
                        is1,
                        (lz >= az0) & (lz <= az1) & (lx >= ax0) & (lx <= ax1) & (ly <= ay1) & ((ay0 - ly) <= rb),
                        (lx >= ax0) & (lx <= ax1) & (ly >= ay0) & (ly <= ay1) & (lz <= az1) & ((az0 - lz) <= rb),
                    ),
                )
                if hit_r:
                    tile = tl.load(BVH_TILE + node)
                    if tile >= 0:
                        nv = tl.load(VALID + tile)
                        rt, rs = _tri_tile_ray_inline(TRI, tile, nv, lx, ly, lz, axis, BLOCK)
                        sb = tl.where(rt < rb, rs, sb)
                        rb = tl.minimum(rb, rt)
                    node = node + 1
                else:
                    node = tl.load(BVH_ESCAPE + node)
            still_in = (rb < inf_f) & (sb < 0.0)
            axis += 1
        sgn = tl.where(still_in, -1.0, 1.0)
        tl.store(SDF_GRID + ci, sgn * dist)
        ci += stride


@triton.jit
def _mesh_eval_local_point_inline(
    lx, ly, lz, adj_r, bound,
    slot,
    TRI, TRI_OK, VALID, NODE_START, NODE_END, BVH_BOUNDS, BVH_ESCAPE, BVH_TILE,
    SDF_META, SDF_GRID,
    G: tl.constexpr, BLOCK: tl.constexpr,
):
    """Exact single-point local-frame Mesh SDF + gradient using 1-Lipschitz G^3 SDF grid + Stackless BVH + 3-ray parity."""
    inf_f = tl.full((), float("inf"), tl.float32)
    margin = 2.0e-5
    # 1. O(1) 1-Lipschitz SDF-grid lookup for fast pruning & unambiguous sign!
    sm = slot * 9
    lo0 = tl.load(SDF_META + sm + 0); lo1 = tl.load(SDF_META + sm + 1); lo2 = tl.load(SDF_META + sm + 2)
    inv0 = tl.load(SDF_META + sm + 3); inv1 = tl.load(SDF_META + sm + 4); inv2 = tl.load(SDF_META + sm + 5)
    cs0 = tl.load(SDF_META + sm + 6); cs1 = tl.load(SDF_META + sm + 7); cs2 = tl.load(SDF_META + sm + 8)
    fx = (lx - lo0) * inv0; fy = (ly - lo1) * inv1; fz = (lz - lo2) * inv2
    in_g = (fx >= 0.0) & (fx < G) & (fy >= 0.0) & (fy < G) & (fz >= 0.0) & (fz < G)
    ix = tl.minimum(tl.maximum(fx.to(tl.int32), 0), G - 1)
    iy = tl.minimum(tl.maximum(fy.to(tl.int32), 0), G - 1)
    iz = tl.minimum(tl.maximum(fz.to(tl.int32), 0), G - 1)
    cx = lo0 + (ix.to(tl.float32) + 0.5) * cs0
    cy = lo1 + (iy.to(tl.float32) + 0.5) * cs1
    cz = lo2 + (iz.to(tl.float32) + 0.5) * cs2
    d_c = tl.sqrt((lx - cx) * (lx - cx) + (ly - cy) * (ly - cy) + (lz - cz) * (lz - cz)) + 1.0e-4
    g_sdf = tl.where(in_g, tl.load(SDF_GRID + slot * (G * G * G) + (ix * G + iy) * G + iz), 0.0)

    # Exact 1-Lipschitz outside reject: if g_sdf - d_c >= adj_r, penetration is strictly <= 0!
    pruned = in_g & ((g_sdf - d_c) >= adj_r)
    sdf = tl.where(pruned, g_sdf - d_c, bound)
    gx_l = tl.full((), 0.0, tl.float32)
    gy_l = gx_l
    gz_l = gx_l

    if not pruned:
        # Exact 1-Lipschitz sign resolution when |g_sdf| > d_c!
        sign_known = in_g & (tl.abs(g_sdf) > d_c)
        known_sign = tl.where(g_sdf < 0.0, -1.0, 1.0)
        # Tight upper bound on closest-point search radius from 1-Lipschitz grid
        init_cut = tl.where(in_g, tl.minimum(tl.abs(g_sdf) + d_c + 2.0e-4, bound + 2.0e-4), bound + 2.0e-4)
        if sign_known & (known_sign > 0.0):
            init_cut = tl.minimum(init_cut, adj_r + 2.0e-4)
        best = init_cut * init_cut
        bx_p = tl.full((), 0.0, tl.float32); by_p = bx_p; bz_p = bx_p

        node_start = tl.load(NODE_START + slot)
        node_end = tl.load(NODE_END + slot)
        node = node_start
        while node < node_end:
            n0 = node * 6
            ax0 = tl.load(BVH_BOUNDS + n0 + 0) - margin; ay0 = tl.load(BVH_BOUNDS + n0 + 1) - margin; az0 = tl.load(BVH_BOUNDS + n0 + 2) - margin
            ax1 = tl.load(BVH_BOUNDS + n0 + 3) + margin; ay1 = tl.load(BVH_BOUNDS + n0 + 4) + margin; az1 = tl.load(BVH_BOUNDS + n0 + 5) + margin
            ddx = tl.maximum(tl.maximum(ax0 - lx, lx - ax1), 0.0)
            ddy = tl.maximum(tl.maximum(ay0 - ly, ly - ay1), 0.0)
            ddz = tl.maximum(tl.maximum(az0 - lz, lz - az1), 0.0)
            rad_b = tl.sqrt(best) + margin
            if (ddx * ddx + ddy * ddy + ddz * ddz) <= rad_b * rad_b:
                tile = tl.load(BVH_TILE + node)
                if tile >= 0:
                    bt, tx_p, ty_p, tz_p = _tri_tile_dist_inline(TRI, TRI_OK, tile, lx, ly, lz, BLOCK)
                    better = bt < best
                    bx_p = tl.where(better, tx_p, bx_p)
                    by_p = tl.where(better, ty_p, by_p)
                    bz_p = tl.where(better, tz_p, bz_p)
                    best = tl.minimum(best, bt)
                node = node + 1
            else:
                node = tl.load(BVH_ESCAPE + node)

        dist = tl.sqrt(best)
        found = dist < bound
        if found:
            if sign_known:
                sgn = known_sign
            else:
                still_in = found
                axis = 0
                while (axis < 3) & still_in:
                    rb = inf_f
                    sb = tl.full((), 0.0, tl.float32)
                    is0 = axis == 0
                    is1 = axis == 1
                    node = node_start
                    while node < node_end:
                        n0 = node * 6
                        ax0 = tl.load(BVH_BOUNDS + n0 + 0) - margin; ay0 = tl.load(BVH_BOUNDS + n0 + 1) - margin; az0 = tl.load(BVH_BOUNDS + n0 + 2) - margin
                        ax1 = tl.load(BVH_BOUNDS + n0 + 3) + margin; ay1 = tl.load(BVH_BOUNDS + n0 + 4) + margin; az1 = tl.load(BVH_BOUNDS + n0 + 5) + margin
                        hit_r = tl.where(
                            is0,
                            (ly >= ay0) & (ly <= ay1) & (lz >= az0) & (lz <= az1) & (lx <= ax1) & ((ax0 - lx) <= rb),
                            tl.where(
                                is1,
                                (lz >= az0) & (lz <= az1) & (lx >= ax0) & (lx <= ax1) & (ly <= ay1) & ((ay0 - ly) <= rb),
                                (lx >= ax0) & (lx <= ax1) & (ly >= ay0) & (ly <= ay1) & (lz <= az1) & ((az0 - lz) <= rb),
                            ),
                        )
                        if hit_r:
                            tile = tl.load(BVH_TILE + node)
                            if tile >= 0:
                                nv = tl.load(VALID + tile)
                                rt, rs = _tri_tile_ray_inline(TRI, tile, nv, lx, ly, lz, axis, BLOCK)
                                sb = tl.where(rt < rb, rs, sb)
                                rb = tl.minimum(rb, rt)
                            node = node + 1
                        else:
                            node = tl.load(BVH_ESCAPE + node)
                    still_in = (rb < inf_f) & (sb < 0.0)
                    axis += 1
                sgn = tl.where(still_in, -1.0, 1.0)

            sdf = sgn * dist
            # Exact finite-difference gradient d(penetration)/d(local_pt) = -d(sdf)/d(local_pt):
            # Outside (sgn=+1): +(cl_pt - p)/d = -sgn * (p - cl_pt)/d; Inside (sgn=-1): +(p - cl_pt)/d = -sgn * (p - cl_pt)/d
            inv_d = tl.where(dist > 1.0e-6, -sgn / tl.maximum(dist, 1.0e-6), 0.0)
            gx_l = (lx - bx_p) * inv_d
            gy_l = (ly - by_p) * inv_d
            gz_l = (lz - bz_p) * inv_d
    return sdf, gx_l, gy_l, gz_l


@triton.jit
def _pack_meshes_me_kernel(
    inv_pose_ptr, bounds_ptr, dims_ptr, enable_ptr, pack_ptr,
    max_n: tl.constexpr, PSTR: tl.constexpr, BLOCK_O: tl.constexpr,
):
    e = tl.program_id(0)
    o = tl.arange(0, BLOCK_O)
    mask = o < max_n
    flat = e * max_n + o
    pb = flat * PSTR
    tx = tl.load(inv_pose_ptr + pb + 0, mask=mask, other=0.0)
    ty = tl.load(inv_pose_ptr + pb + 1, mask=mask, other=0.0)
    tz = tl.load(inv_pose_ptr + pb + 2, mask=mask, other=0.0)
    qw = tl.load(inv_pose_ptr + pb + 3, mask=mask, other=1.0)
    qx = tl.load(inv_pose_ptr + pb + 4, mask=mask, other=0.0)
    qy = tl.load(inv_pose_ptr + pb + 5, mask=mask, other=0.0)
    qz = tl.load(inv_pose_ptr + pb + 6, mask=mask, other=0.0)

    xx = qx * qx; yy = qy * qy; zz = qz * qz
    xy = qx * qy; xz = qx * qz; yz = qy * qz
    wx = qw * qx; wy = qw * qy; wz = qw * qz
    r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz); r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy); r21 = 2.0 * (yz + wx); r22 = 1.0 - 2.0 * (xx + yy)

    bb = flat * 8
    l0 = tl.load(bounds_ptr + bb + 0, mask=mask, other=0.0)
    l1 = tl.load(bounds_ptr + bb + 1, mask=mask, other=0.0)
    l2 = tl.load(bounds_ptr + bb + 2, mask=mask, other=0.0)
    h0 = tl.load(bounds_ptr + bb + 4, mask=mask, other=0.0)
    h1 = tl.load(bounds_ptr + bb + 5, mask=mask, other=0.0)
    h2 = tl.load(bounds_ptr + bb + 6, mask=mask, other=0.0)
    d0 = tl.load(dims_ptr + flat * 4 + 0, mask=mask, other=0.0)
    d1 = tl.load(dims_ptr + flat * 4 + 1, mask=mask, other=0.0)
    d2 = tl.load(dims_ptr + flat * 4 + 2, mask=mask, other=0.0)
    half_diag = 0.5 * tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
    en = tl.load(enable_ptr + flat, mask=mask, other=0).to(tl.float32)

    # World AABB of local [l0..h2] under inverse transform (p_local = R p_world + t => p_world = R^T (p_local - t))
    clx = 0.5 * (l0 + h0) - tx; cly = 0.5 * (l1 + h1) - ty; clz = 0.5 * (l2 + h2) - tz
    hlx = 0.5 * (h0 - l0); hly = 0.5 * (h1 - l1); hlz = 0.5 * (h2 - l2)
    cwx = r00 * clx + r10 * cly + r20 * clz
    cwy = r01 * clx + r11 * cly + r21 * clz
    cwz = r02 * clx + r12 * cly + r22 * clz
    hwx = tl.abs(r00) * hlx + tl.abs(r10) * hly + tl.abs(r20) * hlz + 1.0e-4
    hwy = tl.abs(r01) * hlx + tl.abs(r11) * hly + tl.abs(r21) * hlz + 1.0e-4
    hwz = tl.abs(r02) * hlx + tl.abs(r12) * hly + tl.abs(r22) * hlz + 1.0e-4

    ob = flat * 28
    tl.store(pack_ptr + ob + 0, r00, mask=mask); tl.store(pack_ptr + ob + 1, r01, mask=mask); tl.store(pack_ptr + ob + 2, r02, mask=mask)
    tl.store(pack_ptr + ob + 3, r10, mask=mask); tl.store(pack_ptr + ob + 4, r11, mask=mask); tl.store(pack_ptr + ob + 5, r12, mask=mask)
    tl.store(pack_ptr + ob + 6, r20, mask=mask); tl.store(pack_ptr + ob + 7, r21, mask=mask); tl.store(pack_ptr + ob + 8, r22, mask=mask)
    tl.store(pack_ptr + ob + 9, tx, mask=mask);  tl.store(pack_ptr + ob + 10, ty, mask=mask); tl.store(pack_ptr + ob + 11, tz, mask=mask)
    tl.store(pack_ptr + ob + 12, l0, mask=mask); tl.store(pack_ptr + ob + 13, l1, mask=mask); tl.store(pack_ptr + ob + 14, l2, mask=mask)
    tl.store(pack_ptr + ob + 15, h0, mask=mask); tl.store(pack_ptr + ob + 16, h1, mask=mask); tl.store(pack_ptr + ob + 17, h2, mask=mask)
    tl.store(pack_ptr + ob + 18, en, mask=mask); tl.store(pack_ptr + ob + 19, half_diag, mask=mask)
    tl.store(pack_ptr + ob + 20, cwx - hwx, mask=mask); tl.store(pack_ptr + ob + 21, cwx + hwx, mask=mask)
    tl.store(pack_ptr + ob + 22, cwy - hwy, mask=mask); tl.store(pack_ptr + ob + 23, cwy + hwy, mask=mask)
    tl.store(pack_ptr + ob + 24, cwz - hwz, mask=mask); tl.store(pack_ptr + ob + 25, cwz + hwz, mask=mask)


@triton.jit
def _v2_mesh_me_broadphase_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr,
    eta_ptr, smask_ptr, olayer_ptr,
    hit_mask_ptr, tile_hit_ptr, prog_cnts_ptr,
    B, E, mask_rows, N_CHUNKS,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    SWEPT: tl.constexpr, USE_MASK: tl.constexpr,
    MB: tl.constexpr, QK: tl.constexpr,
):
    """Zero-sync 40-core broadphase over N = S*B*H queries against multi-env MeshData AABBs."""
    bh = B * H
    total_n = S * bh
    n_tiles = (total_n + QK - 1) // QK
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    eta_val = tl.load(eta_ptr)
    prog_hits = tl.full((), 0, tl.int32)
    tile = pid
    while tile < n_tiles:
        q = tile * QK + tl.arange(0, QK)
        qlive = q < total_n
        s_id = q // bh
        idx = q - s_id * bh
        b_id = idx // H
        h_id = idx - b_id * H

        e_raw = tl.load(env_ptr + b_id, mask=qlive, other=0)
        valid_env = (e_raw >= 0) & (e_raw < E)
        m_row = tl.where(mask_rows > 1, e_raw, 0)
        valid_env = valid_env & (m_row >= 0) & (m_row < mask_rows)
        if USE_MASK:
            smask = tl.load(smask_ptr + tl.where(valid_env, m_row, 0) * S + s_id, mask=qlive, other=-1)

        rad = tl.load(radii_ptr + s_id, mask=qlive, other=-1.0)
        adj_r = rad + eta_val
        act_q = qlive & (rad >= 0.0) & valid_env

        px = tl.load(sph_xyz_ptr + 0 * total_n + q, mask=qlive, other=0.0)
        py = tl.load(sph_xyz_ptr + 1 * total_n + q, mask=qlive, other=0.0)
        pz = tl.load(sph_xyz_ptr + 2 * total_n + q, mask=qlive, other=0.0)
        if SWEPT:
            has_prev = h_id > 0
            has_next = h_id < (H - 1)
            q_p = tl.where(has_prev, q - 1, q)
            q_n = tl.where(has_next, q + 1, q)
            px_p = tl.load(sph_xyz_ptr + 0 * total_n + q_p, mask=qlive, other=0.0)
            py_p = tl.load(sph_xyz_ptr + 1 * total_n + q_p, mask=qlive, other=0.0)
            pz_p = tl.load(sph_xyz_ptr + 2 * total_n + q_p, mask=qlive, other=0.0)
            px_n = tl.load(sph_xyz_ptr + 0 * total_n + q_n, mask=qlive, other=0.0)
            py_n = tl.load(sph_xyz_ptr + 1 * total_n + q_n, mask=qlive, other=0.0)
            pz_n = tl.load(sph_xyz_ptr + 2 * total_n + q_n, mask=qlive, other=0.0)
            mp_x = tl.where(has_prev, 0.5 * (px + px_p), px); mp_y = tl.where(has_prev, 0.5 * (py + py_p), py); mp_z = tl.where(has_prev, 0.5 * (pz + pz_p), pz)
            mn_x = tl.where(has_next, 0.5 * (px + px_n), px); mn_y = tl.where(has_next, 0.5 * (py + py_n), py); mn_z = tl.where(has_next, 0.5 * (pz + pz_n), pz)
            q_lo_x = tl.minimum(px, tl.minimum(mp_x, mn_x)) - adj_r; q_hi_x = tl.maximum(px, tl.maximum(mp_x, mn_x)) + adj_r
            q_lo_y = tl.minimum(py, tl.minimum(mp_y, mn_y)) - adj_r; q_hi_y = tl.maximum(py, tl.maximum(mp_y, mn_y)) + adj_r
            q_lo_z = tl.minimum(pz, tl.minimum(mp_z, mn_z)) - adj_r; q_hi_z = tl.maximum(pz, tl.maximum(mp_z, mn_z)) + adj_r
        else:
            q_lo_x = px - adj_r; q_hi_x = px + adj_r
            q_lo_y = py - adj_r; q_hi_y = py + adj_r
            q_lo_z = pz - adj_r; q_hi_z = pz + adj_r

        any_bits = tl.zeros([QK], dtype=tl.int32)
        if tl.sum(act_q.to(tl.int32), axis=0) > 0:
            e_min = tl.min(tl.where(act_q, e_raw, E), axis=0)
            e_max = tl.max(tl.where(act_q, e_raw, -1), axis=0)
            for ch in range(N_CHUNKS):
                bits = tl.zeros([QK], dtype=tl.int32)
                for e in range(e_min, e_max + 1):
                    in_e = act_q & (e_raw == e)
                    if tl.sum(in_e.to(tl.int32), axis=0) > 0:
                        tx0 = tl.min(tl.where(in_e, q_lo_x, 1.0e9), axis=0); tx1 = tl.max(tl.where(in_e, q_hi_x, -1.0e9), axis=0)
                        ty0 = tl.min(tl.where(in_e, q_lo_y, 1.0e9), axis=0); ty1 = tl.max(tl.where(in_e, q_hi_y, -1.0e9), axis=0)
                        tz0 = tl.min(tl.where(in_e, q_lo_z, 1.0e9), axis=0); tz1 = tl.max(tl.where(in_e, q_hi_z, -1.0e9), axis=0)
                        nb_live = tl.minimum(tl.load(count_ptr + e), O)
                        m_base = ch * MB
                        bit = 1
                        for j in range(MB):
                            m = m_base + j
                            if m < nb_live:
                                flat_o = e * O + m
                                bo = flat_o * 28
                                if tl.load(pack_ptr + bo + 18) > 0.5:
                                    wx0 = tl.load(pack_ptr + bo + 20); wx1 = tl.load(pack_ptr + bo + 21)
                                    wy0 = tl.load(pack_ptr + bo + 22); wy1 = tl.load(pack_ptr + bo + 23)
                                    wz0 = tl.load(pack_ptr + bo + 24); wz1 = tl.load(pack_ptr + bo + 25)
                                    if (tx1 >= wx0) & (tx0 <= wx1) & (ty1 >= wy0) & (ty0 <= wy1) & (tz1 >= wz0) & (tz0 <= wz1):
                                        hit_m = in_e & (q_hi_x >= wx0) & (q_lo_x <= wx1) & (q_hi_y >= wy0) & (q_lo_y <= wy1) & (q_hi_z >= wz0) & (q_lo_z <= wz1)
                                        if USE_MASK:
                                            olayer = tl.load(olayer_ptr + flat_o)
                                            hit_m = hit_m & ((smask & olayer) != 0)
                                        bits = bits | tl.where(hit_m, bit, 0)
                            bit = bit << 1
                tl.store(hit_mask_ptr + ch * total_n + q, bits, mask=qlive)
                any_bits = any_bits | bits
        else:
            z_i = tl.zeros([QK], dtype=tl.int32)
            for ch in range(N_CHUNKS):
                tl.store(hit_mask_ptr + ch * total_n + q, z_i, mask=qlive)

        t_hits = tl.sum((qlive & (any_bits != 0)).to(tl.int32), axis=0)
        tl.store(tile_hit_ptr + tile, t_hits)
        prog_hits = prog_hits + t_hits
        tile += stride
    tl.store(prog_cnts_ptr + pid, prog_hits)


@triton.jit
def _mesh_bp_prefix_kernel(PROG_COUNTS, PROG_OFFS, N_ACT_DEV, NP: tl.constexpr):
    p = tl.arange(0, NP)
    cnts = tl.load(PROG_COUNTS + p)
    lt = p[:, None] > p[None, :]
    offs = tl.sum(tl.where(lt, cnts[None, :], 0), axis=1)
    tl.store(PROG_OFFS + p, offs)
    tl.store(N_ACT_DEV, tl.sum(cnts, axis=0))


@triton.jit
def _mesh_bp_compact_kernel(
    hit_mask_ptr, tile_hit_ptr, prog_cnts_ptr, prog_offs_ptr, active_q_ptr,
    total_n, N_CHUNKS, QK: tl.constexpr, SUB_K: tl.constexpr,
):
    pid = tl.program_id(0)
    if tl.load(prog_cnts_ptr + pid) == 0:
        return
    stride = tl.num_programs(0)
    n_tiles = (total_n + QK - 1) // QK
    cur = tl.load(prog_offs_ptr + pid)
    r_sub = tl.arange(0, SUB_K)
    lt = r_sub[:, None] > r_sub[None, :]
    tile = pid
    while tile < n_tiles:
        if tl.load(tile_hit_ptr + tile) != 0:
            base = tile * QK
            for sub in range(0, QK, SUB_K):
                q = base + sub + r_sub
                ql = q < total_n
                ab = tl.zeros([SUB_K], dtype=tl.int32)
                for ch in range(N_CHUNKS):
                    ab = ab | tl.load(hit_mask_ptr + ch * total_n + q, mask=ql, other=0)
                hi = (ql & (ab != 0)).to(tl.int32)
                ss = tl.sum(hi, axis=0)
                if ss > 0:
                    loc = tl.sum(tl.where(lt, hi[None, :], 0), axis=1)
                    tl.store(active_q_ptr + cur + loc, q, mask=(hi != 0))
                    cur = cur + ss
        tile += stride


@triton.jit
def _v2_mesh_me_narrowphase_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, env_ptr, slot_map_ptr,
    weight_ptr, eta_ptr,
    TRI, TRI_OK, VALID, NODE_START, NODE_END, BVH_BOUNDS, BVH_ESCAPE, BVH_TILE,
    SDF_META, SDF_GRID,
    hit_mask_ptr, active_q_ptr, n_act_ptr,
    out_cost_ptr, out_grad_ptr,
    B, N_CHUNKS,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    SWEPT: tl.constexpr, COMPUTE_GRAD: tl.constexpr, ADD_OUT: tl.constexpr,
    MB: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr,
):
    """Exact 80-program persistent narrowphase over compacted active (s, bh) queries (static + swept)."""
    n_act = tl.load(n_act_ptr)
    if n_act <= 0:
        return
    bh = B * H
    total_n = S * bh
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    ai = tl.program_id(0)
    stride = tl.num_programs(0)
    while ai < n_act:
        q = tl.load(active_q_ptr + ai)
        s_id = q // bh
        idx = q - s_id * bh
        b_id = idx // H
        h_id = idx - b_id * H
        e = tl.load(env_ptr + b_id)

        px = tl.load(sph_xyz_ptr + 0 * total_n + q)
        py = tl.load(sph_xyz_ptr + 1 * total_n + q)
        pz = tl.load(sph_xyz_ptr + 2 * total_n + q)
        rad = tl.load(radii_ptr + s_id)
        adj_r = rad + eta_val
        if SWEPT:
            has_prev = h_id > 0
            has_next = h_id < (H - 1)
            q_p = tl.where(has_prev, q - 1, q)
            q_n = tl.where(has_next, q + 1, q)
            px_p = tl.load(sph_xyz_ptr + 0 * total_n + q_p)
            py_p = tl.load(sph_xyz_ptr + 1 * total_n + q_p)
            pz_p = tl.load(sph_xyz_ptr + 2 * total_n + q_p)
            px_n = tl.load(sph_xyz_ptr + 0 * total_n + q_n)
            py_n = tl.load(sph_xyz_ptr + 1 * total_n + q_n)
            pz_n = tl.load(sph_xyz_ptr + 2 * total_n + q_n)

        add_c = tl.full((), 0.0, tl.float32)
        add_gx = add_c; add_gy = add_c; add_gz = add_c

        for ch in range(N_CHUNKS):
            rem = tl.load(hit_mask_ptr + ch * total_n + q)
            m_base = ch * MB
            bit = 0
            while (rem != 0) & (bit < MB):
                if (rem & 1) != 0:
                    m = m_base + bit
                    if m < O:
                        flat_o = e * O + m
                        slot = tl.load(slot_map_ptr + flat_o)
                        if slot >= 0:
                            bo = flat_o * 28
                            r00 = tl.load(pack_ptr + bo + 0); r01 = tl.load(pack_ptr + bo + 1); r02 = tl.load(pack_ptr + bo + 2)
                            r10 = tl.load(pack_ptr + bo + 3); r11 = tl.load(pack_ptr + bo + 4); r12 = tl.load(pack_ptr + bo + 5)
                            r20 = tl.load(pack_ptr + bo + 6); r21 = tl.load(pack_ptr + bo + 7); r22 = tl.load(pack_ptr + bo + 8)
                            tx = tl.load(pack_ptr + bo + 9); ty = tl.load(pack_ptr + bo + 10); tz = tl.load(pack_ptr + bo + 11)
                            half_diag = tl.load(pack_ptr + bo + 19)
                            bound = tl.maximum(half_diag, adj_r)

                            lx = r00 * px + r01 * py + r02 * pz + tx
                            ly = r10 * px + r11 * py + r12 * pz + ty
                            lz = r20 * px + r21 * py + r22 * pz + tz
                            do_p = False
                            do_n = False
                            hdp = tl.full((), 0.0, tl.float32); hdn = hdp
                            spx = hdp; spy = hdp; spz = hdp
                            snx = hdp; sny = hdp; snz = hdp
                            if SWEPT:
                                lxp = r00 * px_p + r01 * py_p + r02 * pz_p + tx
                                lyp = r10 * px_p + r11 * py_p + r12 * pz_p + ty
                                lzp = r20 * px_p + r21 * py_p + r22 * pz_p + tz
                                dxp = lxp - lx; dyp = lyp - ly; dzp = lzp - lz
                                hdp = 0.5 * tl.sqrt(dxp * dxp + dyp * dyp + dzp * dzp)
                                do_p = has_prev & (hdp > 0.0)
                                inv_p = 0.5 / tl.maximum(hdp, 0.001)
                                spx = dxp * inv_p; spy = dyp * inv_p; spz = dzp * inv_p

                                lxn = r00 * px_n + r01 * py_n + r02 * pz_n + tx
                                lyn = r10 * px_n + r11 * py_n + r12 * pz_n + ty
                                lzn = r20 * px_n + r21 * py_n + r22 * pz_n + tz
                                dxn = lxn - lx; dyn = lyn - ly; dzn = lzn - lz
                                hdn = 0.5 * tl.sqrt(dxn * dxn + dyn * dyn + dzn * dzn)
                                do_n = has_next & (hdn > 0.0)
                                inv_n = 0.5 / tl.maximum(hdn, 0.001)
                                snx = dxn * inv_n; sny = dyn * inv_n; snz = dzn * inv_n

                            cb = tl.full((), 0.0, tl.float32)
                            gxb = cb; gyb = cb; gzb = cb
                            jp = cb; jn = cb
                            n_st = 5 if SWEPT else 1
                            for st in range(n_st):
                                is_c = st == 0
                                is_p = (st == 1) | (st == 2)
                                need = is_c | (is_p & do_p & (jp < hdp)) | ((~is_c) & (~is_p) & do_n & (jn < hdn))
                                if need:
                                    qx_s = tl.where(is_c, lx, tl.where(is_p, lx + jp * spx, lx + jn * snx))
                                    qy_s = tl.where(is_c, ly, tl.where(is_p, ly + jp * spy, ly + jn * sny))
                                    qz_s = tl.where(is_c, lz, tl.where(is_p, lz + jp * spz, lz + jn * snz))
                                    sd_s, sx_s, sy_s, sz_s = _mesh_eval_local_point_inline(
                                        qx_s, qy_s, qz_s, adj_r, bound, slot,
                                        TRI, TRI_OK, VALID, NODE_START, NODE_END, BVH_BOUNDS, BVH_ESCAPE, BVH_TILE,
                                        SDF_META, SDF_GRID,
                                        G=G, BLOCK=BLOCK,
                                    )
                                    cs, gxs, gys, gzs, ps = _act_cost_grad(sd_s, sx_s, sy_s, sz_s, adj_r, eta_val, safe_eta)
                                    if SWEPT:
                                        jmp = _sweep_jump(ps, adj_r)
                                        mult = tl.where(is_c, 1.0 + do_p.to(tl.float32) + do_n.to(tl.float32), 1.0)
                                        cb = cb + cs * mult
                                        gxb = gxb + gxs * mult
                                        gyb = gyb + gys * mult
                                        gzb = gzb + gzs * mult
                                        jp = tl.where(is_c, jmp, tl.where(is_p, jp + jmp, jp))
                                        jn = tl.where(is_c, jmp, tl.where((~is_c) & (~is_p), jn + jmp, jn))
                                    else:
                                        cb = cs
                                        gxb = gxs
                                        gyb = gys
                                        gzb = gzs

                            if cb > 0.0:
                                add_c = add_c + cb
                                if COMPUTE_GRAD:
                                    add_gx = add_gx + (r00 * gxb + r10 * gyb + r20 * gzb)
                                    add_gy = add_gy + (r01 * gxb + r11 * gyb + r21 * gzb)
                                    add_gz = add_gz + (r02 * gxb + r12 * gyb + r22 * gzb)
                rem = rem >> 1
                bit += 1

        if add_c > 0.0:
            if ADD_OUT:
                tl.store(out_cost_ptr + q, tl.load(out_cost_ptr + q) + add_c * w_val)
                if COMPUTE_GRAD:
                    tl.store(out_grad_ptr + 0 * total_n + q, tl.load(out_grad_ptr + 0 * total_n + q) + add_gx * w_val)
                    tl.store(out_grad_ptr + 1 * total_n + q, tl.load(out_grad_ptr + 1 * total_n + q) + add_gy * w_val)
                    tl.store(out_grad_ptr + 2 * total_n + q, tl.load(out_grad_ptr + 2 * total_n + q) + add_gz * w_val)
            else:
                tl.store(out_cost_ptr + q, add_c * w_val)
                if COMPUTE_GRAD:
                    tl.store(out_grad_ptr + 0 * total_n + q, add_gx * w_val)
                    tl.store(out_grad_ptr + 1 * total_n + q, add_gy * w_val)
                    tl.store(out_grad_ptr + 2 * total_n + q, add_gz * w_val)
        ai += stride


# ==============================================================================
# 7. Native NPU MeshData Cache & Table Builder (Zero Warp CUDA!)
# ==============================================================================

_NEXT_NPU_MESH_ID = 1


@dataclass
class _NpuMeshCache:
    """Drop-in replacement for WarpMeshCache on Ascend NPU (zero Warp CUDA dependency)."""
    name: str
    mesh_id: int
    vertices: torch.Tensor
    faces: torch.Tensor
    mesh: object
    verts_np: np.ndarray
    faces_np: np.ndarray
    min_bound: torch.Tensor
    max_bound: torch.Tensor
    # Pre-built per-mesh Stackless Binary BVH + TB=64 geometry & G=64 1-Lipschitz SDF grid on NPU
    tri64: Optional[torch.Tensor] = None
    tri64_ok: Optional[torch.Tensor] = None
    valid64: Optional[torch.Tensor] = None
    tile_bounds64: Optional[torch.Tensor] = None
    bvh_bounds: Optional[torch.Tensor] = None
    bvh_escape: Optional[torch.Tensor] = None
    bvh_tile: Optional[torch.Tensor] = None
    sdf_meta: Optional[torch.Tensor] = None
    sdf_grid: Optional[torch.Tensor] = None

    def get_bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.min_bound, self.max_bound

    def ensure_npu_bvh(self, device, sdf_g: int = 64, pad: float = 0.14):
        if self.tri64 is not None and self.bvh_tile is not None:
            return
        tb = 64
        tris = self.verts_np[self.faces_np]
        chunks, bvh_b_np, bvh_esc_np, bvh_tile_np = _build_mesh_bvh_and_chunks(tris, tb)
        tri_blocks, ok_blocks, valids, tbounds = [], [], [], []
        for ch in chunks:
            sub = tris[ch]
            nv = len(sub)
            valids.append(nv)
            b6 = np.empty(6, dtype=np.float32)
            b6[:3] = sub.min(axis=(0, 1))
            b6[3:] = sub.max(axis=(0, 1))
            tbounds.append(b6)
            tile = np.zeros((9, tb), dtype=np.float32)
            for k in range(3):
                tile[k * 3 + 0, :nv] = sub[:, k, 0]
                tile[k * 3 + 1, :nv] = sub[:, k, 1]
                tile[k * 3 + 2, :nv] = sub[:, k, 2]
            tri_blocks.append(tile)
            ax, ay, az = sub[:, 0, 0], sub[:, 0, 1], sub[:, 0, 2]
            bx, by, bz = sub[:, 1, 0], sub[:, 1, 1], sub[:, 1, 2]
            cx, cy, cz = sub[:, 2, 0], sub[:, 2, 1], sub[:, 2, 2]
            abx, aby, abz = bx - ax, by - ay, bz - az
            acx, acy, acz = cx - ax, cy - ay, cz - az
            bcx, bcy, bcz = cx - bx, cy - by, cz - bz
            nx = aby * acz - abz * acy; ny = abz * acx - abx * acz; nz = abx * acy - aby * acx
            edges = (abx * abx + aby * aby + abz * abz) + (acx * acx + acy * acy + acz * acz) + (bcx * bcx + bcy * bcy + bcz * bcz)
            nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
            ok = np.zeros((tb,), dtype=np.int8)
            ok[:nv] = ((edges > np.float32(0.0)) & (nlen >= np.float32(1e-6) * edges)).astype(np.int8)
            ok_blocks.append(ok)
        if not tri_blocks:
            tri_blocks.append(np.zeros((9, tb), dtype=np.float32))
            ok_blocks.append(np.zeros((tb,), dtype=np.int8))
            tbounds.append(np.zeros(6, dtype=np.float32))
            valids.append(0)
        self.tri64 = torch.as_tensor(np.stack(tri_blocks), device=device, dtype=torch.float32).contiguous()
        self.tri64_ok = torch.as_tensor(np.stack(ok_blocks), device=device, dtype=torch.int8).contiguous()
        self.valid64 = torch.as_tensor(np.asarray(valids, dtype=np.int32), device=device).contiguous()
        self.tile_bounds64 = torch.as_tensor(np.stack(tbounds), device=device, dtype=torch.float32).contiguous()
        self.bvh_bounds = torch.as_tensor(bvh_b_np, device=device, dtype=torch.float32).contiguous()
        self.bvh_escape = torch.as_tensor(bvh_esc_np, device=device, dtype=torch.int32).contiguous()
        self.bvh_tile = torch.as_tensor(bvh_tile_np, device=device, dtype=torch.int32).contiguous()

        lo = tris.min(axis=(0, 1)) - np.float32(pad) if len(tris) > 0 else np.zeros(3, dtype=np.float32)
        hi = tris.max(axis=(0, 1)) + np.float32(pad) if len(tris) > 0 else np.ones(3, dtype=np.float32)
        ext = np.maximum(hi - lo, np.float32(1e-4))
        meta_np = np.zeros((9,), dtype=np.float32)
        meta_np[0:3] = lo
        meta_np[3:6] = np.float32(sdf_g) / ext
        meta_np[6:9] = ext / np.float32(sdf_g)
        self.sdf_meta = torch.as_tensor(meta_np, device=device, dtype=torch.float32).contiguous()
        self.sdf_grid = torch.full((sdf_g * sdf_g * sdf_g,), 1.0e6, device=device, dtype=torch.float32)
        if len(chunks) > 0:
            _precompute_mesh_sdf_grid_kernel[(80,)](
                self.tri64.view(-1), self.tri64_ok.view(-1), self.valid64,
                self.bvh_bounds.view(-1), self.bvh_escape, self.bvh_tile,
                self.sdf_meta, self.sdf_grid, 0, int(self.bvh_tile.shape[0]), sdf_g,
                BLOCK=tb, enable_fp_fusion=False,
            )


def _get_or_build_mesh_table(mesh_data, force_rebuild: bool = False):
    """Build or reuse concatenated device Stackless BVH+SDF table for a MeshData instance (100% NPUGraph-safe when cached)."""
    cached = getattr(mesh_data, "_npu_mesh_table", None)
    if cached is not None and not force_rebuild:
        return cached
    dev = mesh_data.inv_pose.device
    ids_key = tuple(mesh_data.mesh_ids.reshape(-1).detach().cpu().tolist())
    if cached is not None and cached["ids_key"] == ids_key:
        return cached

    id_to_cache = {c.mesh_id: c for c in mesh_data.wp_cache.values() if isinstance(c, _NpuMeshCache)}
    unique_ids = []
    id_to_slot = {}
    for mid in ids_key:
        if mid > 0 and mid in id_to_cache and mid not in id_to_slot:
            id_to_slot[mid] = len(unique_ids)
            unique_ids.append(mid)

    E, O = int(mesh_data.num_envs), int(mesh_data.max_n)
    slot_map_cpu = [-1] * (E * O)
    for i, mid in enumerate(ids_key):
        if mid in id_to_slot:
            slot_map_cpu[i] = id_to_slot[mid]
    slot_map = torch.tensor(slot_map_cpu, device=dev, dtype=torch.int32).view(E, O)

    sdf_g = 64
    starts, counts = [], []
    node_starts, node_ends = [], []
    tri_list, ok_list, val_list, tb_list, meta_list, grid_list = [], [], [], [], [], []
    bvh_b_list, bvh_esc_list, bvh_tile_list = [], [], []
    cur_tile = 0
    cur_node = 0
    pad_val = max(float(getattr(mesh_data, "max_dist", 0.10)), 0.14)
    for mid in unique_ids:
        mc = id_to_cache[mid]
        mc.ensure_npu_bvh(dev, sdf_g=sdf_g, pad=pad_val)
        nt = int(mc.valid64.shape[0])
        nn = int(mc.bvh_tile.shape[0])
        starts.append(cur_tile)
        counts.append(nt)
        node_starts.append(cur_node)
        node_ends.append(cur_node + nn)
        tri_list.append(mc.tri64)
        ok_list.append(mc.tri64_ok)
        val_list.append(mc.valid64)
        tb_list.append(mc.tile_bounds64)
        bvh_b_list.append(mc.bvh_bounds)
        bvh_esc_list.append(mc.bvh_escape + cur_node)
        bvh_tile_list.append(torch.where(mc.bvh_tile >= 0, mc.bvh_tile + cur_tile, mc.bvh_tile))
        meta_list.append(mc.sdf_meta)
        grid_list.append(mc.sdf_grid)
        cur_tile += nt
        cur_node += nn

    if not tri_list:
        tri64 = torch.zeros((1, 9, 64), device=dev, dtype=torch.float32)
        tri64_ok = torch.zeros((1, 64), device=dev, dtype=torch.int8)
        valid64 = torch.zeros((1,), device=dev, dtype=torch.int32)
        tbounds64 = torch.zeros((1, 6), device=dev, dtype=torch.float32)
        bvh_bounds = torch.zeros((1, 6), device=dev, dtype=torch.float32)
        bvh_escape = torch.ones((1,), device=dev, dtype=torch.int32)
        bvh_tile = torch.full((1,), -1, device=dev, dtype=torch.int32)
        sdf_meta = torch.zeros((1, 9), device=dev, dtype=torch.float32)
        sdf_grid = torch.full((1, sdf_g ** 3), 1.0e6, device=dev, dtype=torch.float32)
        starts_t = torch.zeros((1,), device=dev, dtype=torch.int32)
        counts_t = torch.zeros((1,), device=dev, dtype=torch.int32)
        node_starts_t = torch.zeros((1,), device=dev, dtype=torch.int32)
        node_ends_t = torch.zeros((1,), device=dev, dtype=torch.int32)
    else:
        tri64 = torch.cat(tri_list, dim=0).contiguous()
        tri64_ok = torch.cat(ok_list, dim=0).contiguous()
        valid64 = torch.cat(val_list, dim=0).contiguous()
        tbounds64 = torch.cat(tb_list, dim=0).contiguous()
        bvh_bounds = torch.cat(bvh_b_list, dim=0).contiguous()
        bvh_escape = torch.cat(bvh_esc_list, dim=0).contiguous()
        bvh_tile = torch.cat(bvh_tile_list, dim=0).contiguous()
        sdf_meta = torch.stack(meta_list, dim=0).contiguous()
        sdf_grid = torch.stack(grid_list, dim=0).contiguous()
        starts_t = torch.tensor(starts, device=dev, dtype=torch.int32)
        counts_t = torch.tensor(counts, device=dev, dtype=torch.int32)
        node_starts_t = torch.tensor(node_starts, device=dev, dtype=torch.int32)
        node_ends_t = torch.tensor(node_ends, device=dev, dtype=torch.int32)

    table = {
        "ids_key": ids_key,
        "slot_map": slot_map,
        "tri64": tri64,
        "tri64_ok": tri64_ok,
        "valid64": valid64,
        "tbounds64": tbounds64,
        "bvh_bounds": bvh_bounds,
        "bvh_escape": bvh_escape,
        "bvh_tile": bvh_tile,
        "node_starts": node_starts_t,
        "node_ends": node_ends_t,
        "sdf_meta": sdf_meta,
        "sdf_grid": sdf_grid,
        "starts": starts_t,
        "counts": counts_t,
        "sdf_g": sdf_g,
        "pack_buf": torch.empty((E, O, 28), device=dev, dtype=torch.float32),
        "ws": {},
    }
    mesh_data._npu_mesh_table = table
    return table


def _get_mesh_ws(table, total_n: int, n_chunks: int, dev):
    key = (total_n, n_chunks)
    ws = table["ws"].get(key)
    if ws is None:
        n_tiles = triton.cdiv(total_n, 256) + 1
        ws = (
            torch.empty((n_chunks, total_n), device=dev, dtype=torch.int32),
            torch.empty((n_tiles,), device=dev, dtype=torch.int32),
            torch.zeros((64,), device=dev, dtype=torch.int32),
            torch.empty((64,), device=dev, dtype=torch.int32),
            torch.empty((1,), device=dev, dtype=torch.int32),
            torch.empty((total_n,), device=dev, dtype=torch.int32),
        )
        table["ws"][key] = ws
    return ws


# ==============================================================================
# 8. Unified Multi-Obstacle & Multi-Env Dispatcher (SoA + AoS, Autograd + NoGrad)
# ==============================================================================

def _get_pack_buf_generic(obs, width: int):
    e, o = int(obs.num_envs), int(obs.max_n)
    buf = getattr(obs, "_triton_me_pack_buf", None)
    if buf is None or buf.shape != (e, o, width) or buf.device != obs.inv_pose.device:
        buf = torch.empty((e, o, width), device=obs.inv_pose.device, dtype=torch.float32)
        obs._triton_me_pack_buf = buf
    return buf


def _eval_all_obstacles_sbh(
    scene, sph_xyz_sbh, radii, b, h, s,
    weight, eta, env_idx, mask,
    swept: bool, trajectory_dt, enable_speed_metric: bool, need_grad: bool,
):
    dev = sph_xyz_sbh.device
    bh = b * h
    cub = getattr(scene, "cuboids", None)
    cap = getattr(scene, "capsules", None)
    cyl = getattr(scene, "cylinders", None)
    vox = getattr(scene, "voxels", None)
    msh = getattr(scene, "meshes", None)
    has_cub = (cub is not None) and (cub.max_n > 0)
    has_cap = (cap is not None) and (cap.max_n > 0)
    has_cyl = (cyl is not None) and (cyl.max_n > 0)
    has_vox = (vox is not None) and (vox.max_n > 0)
    has_msh = (msh is not None) and (msh.max_n > 0)
    has_dense = has_cub or has_cap or has_cyl or has_vox

    if has_dense:
        out_c_sbh = torch.empty((s, bh), device=dev, dtype=torch.float32)
        out_g_sbh = torch.empty((3, s, bh), device=dev, dtype=torch.float32) if need_grad else out_c_sbh
    else:
        out_c_sbh = torch.zeros((s, bh), device=dev, dtype=torch.float32)
        out_g_sbh = torch.zeros((3, s, bh), device=dev, dtype=torch.float32) if need_grad else out_c_sbh

    env_i32 = env_idx.to(torch.int32).contiguous()
    w_f32 = weight.reshape(-1).contiguous()
    eta_f32 = eta.reshape(-1).contiguous()
    bn = 512 if bh >= 512 else (256 if bh >= 256 else (128 if bh >= 128 else 64))
    grid = (s, triton.cdiv(bh, bn))
    wrote = False

    def _mask_args(obs):
        has_layers = hasattr(obs, "obstacle_layers") and (obs.obstacle_layers is not None)
        use_m = (mask is not None) and has_layers
        if use_m:
            sm = mask.view(torch.int32).contiguous()
            if sm.ndim == 1:
                sm = sm.unsqueeze(0)
            ol = obs.obstacle_layers.view(torch.int32).contiguous()
            return True, sm, ol, int(sm.shape[0])
        return False, obs.count.contiguous(), obs.count.contiguous(), 1

    # 1. Cuboids (multi-env)
    if has_cub:
        e, o = int(cub.num_envs), int(cub.max_n)
        pack_buf = _get_pack_buf_generic(cub, 24)
        _pack_cuboids_me_kernel[(e,)](
            cub.inv_pose.contiguous(), cub.dims.contiguous(), cub.enable.contiguous(), pack_buf,
            max_n=o, PSTR=int(cub.inv_pose.shape[-1]), DSTR=int(cub.dims.shape[-1]),
            BLOCK_O=triton.next_power_of_2(max(o, 16)),
        )
        use_m, sm_i32, ol_i32, m_rows = _mask_args(cub)
        _v2_cuboid_me_sbh_kernel[grid](
            sph_xyz_sbh, radii, pack_buf, cub.count.contiguous(), env_i32,
            w_f32, eta_f32, sm_i32, ol_i32,
            out_c_sbh.view(-1), out_g_sbh.view(-1),
            b, e, m_rows,
            H=h, S=s, O=o,
            SWEPT=swept, USE_MASK=use_m, COMPUTE_GRAD=need_grad, ADD_OUT=wrote, BLOCK_N=bn,
            enable_fp_fusion=True,
        )
        wrote = True

    # 2. Capsules (multi-env)
    if has_cap:
        e, o = int(cap.num_envs), int(cap.max_n)
        pack_buf = _get_pack_buf_generic(cap, 28)
        _pack_capsules_me_kernel[(e,)](
            cap.inv_pose.contiguous(), cap.params.contiguous(), cap.world_bounds.contiguous(),
            cap.enable.contiguous(), pack_buf,
            max_n=o, PSTR=int(cap.inv_pose.shape[-1]), BLOCK_O=triton.next_power_of_2(max(o, 16)),
        )
        use_m, sm_i32, ol_i32, m_rows = _mask_args(cap)
        _v2_capsule_me_sbh_kernel[grid](
            sph_xyz_sbh, radii, pack_buf, cap.count.contiguous(), env_i32,
            w_f32, eta_f32, sm_i32, ol_i32,
            out_c_sbh.view(-1), out_g_sbh.view(-1),
            b, e, m_rows,
            H=h, S=s, O=o,
            SWEPT=swept, USE_MASK=use_m, COMPUTE_GRAD=need_grad, ADD_OUT=wrote, BLOCK_N=bn,
            enable_fp_fusion=True,
        )
        wrote = True

    # 3. Cylinders (multi-env)
    if has_cyl:
        e, o = int(cyl.num_envs), int(cyl.max_n)
        pack_buf = _get_pack_buf_generic(cyl, 22)
        _pack_cylinders_me_kernel[(e,)](
            cyl.inv_pose.contiguous(), cyl.params.contiguous(), cyl.world_bounds.contiguous(),
            cyl.enable.contiguous(), pack_buf,
            max_n=o, PSTR=int(cyl.inv_pose.shape[-1]), BLOCK_O=triton.next_power_of_2(max(o, 16)),
        )
        use_m, sm_i32, ol_i32, m_rows = _mask_args(cyl)
        _v2_cylinder_me_sbh_kernel[grid](
            sph_xyz_sbh, radii, pack_buf, cyl.count.contiguous(), env_i32,
            w_f32, eta_f32, sm_i32, ol_i32,
            out_c_sbh.view(-1), out_g_sbh.view(-1),
            b, e, m_rows,
            H=h, S=s, O=o,
            SWEPT=swept, USE_MASK=use_m, COMPUTE_GRAD=need_grad, ADD_OUT=wrote, BLOCK_N=bn,
            enable_fp_fusion=True,
        )
        wrote = True

    # 4. Voxels / ESDF (multi-env; BLOCK_N=64 gives 4x tighter AABB/sweep culling for scattered 3D gathers!)
    if has_vox:
        e, o = int(vox.num_envs), int(vox.max_n)
        pack_buf = _get_pack_buf_generic(vox, 24)
        _pack_voxels_me_kernel[(e,)](
            vox.inv_pose.contiguous(), vox.params.contiguous(), vox.enable.contiguous(), pack_buf,
            max_n=o, PSTR=int(vox.inv_pose.shape[-1]), BLOCK_O=triton.next_power_of_2(max(o, 16)),
        )
        use_m, sm_i32, ol_i32, m_rows = _mask_args(vox)
        n_vox_per_layer = int(vox.features.shape[2])
        max_d = float(getattr(vox, "max_esdf_distance", 10000.0))
        bn_v = 256 if bh >= 256 else (128 if bh >= 128 else 64)
        grid_v = (s, triton.cdiv(bh, bn_v))
        _v2_voxel_me_sbh_kernel[grid_v](
            sph_xyz_sbh, radii, pack_buf, vox.features.contiguous().view(-1),
            vox.count.contiguous(), env_i32,
            w_f32, eta_f32, sm_i32, ol_i32,
            out_c_sbh.view(-1), out_g_sbh.view(-1),
            b, e, m_rows, n_vox_per_layer, max_d,
            H=h, S=s, O=o,
            SWEPT=swept, USE_MASK=use_m, COMPUTE_GRAD=need_grad, ADD_OUT=wrote, BLOCK_N=bn_v,
            enable_fp_fusion=True,
        )
        wrote = True

    # 5. Meshes (multi-env BVH + 1-Lipschitz SDF grid + 3-ray parity)
    if has_msh:
        e, o = int(msh.num_envs), int(msh.max_n)
        tbl = _get_or_build_mesh_table(msh)
        pack_buf = tbl["pack_buf"]
        _pack_meshes_me_kernel[(e,)](
            msh.inv_pose.contiguous(), msh.bounds.contiguous(), msh.dims.contiguous(),
            msh.enable.contiguous(), pack_buf,
            max_n=o, PSTR=int(msh.inv_pose.shape[-1]), BLOCK_O=triton.next_power_of_2(max(o, 16)),
        )
        use_m, sm_i32, ol_i32, m_rows = _mask_args(msh)
        mb = 16
        n_chunks = max(1, (o + mb - 1) // mb)
        total_n = s * bh
        hit_mask, tile_hit, prog_cnts, prog_offs, n_act_dev, active_q = _get_mesh_ws(tbl, total_n, n_chunks, dev)
        _v2_mesh_me_broadphase_sbh_kernel[(40,)](
            sph_xyz_sbh, radii, pack_buf, msh.count.contiguous(), env_i32,
            eta_f32, sm_i32, ol_i32,
            hit_mask.view(-1), tile_hit, prog_cnts,
            b, e, m_rows, n_chunks,
            H=h, S=s, O=o, SWEPT=swept, USE_MASK=use_m, MB=mb, QK=256,
            enable_fp_fusion=True,
        )
        _mesh_bp_prefix_kernel[(1,)](prog_cnts, prog_offs, n_act_dev, NP=64, enable_fp_fusion=False)
        _mesh_bp_compact_kernel[(40,)](
            hit_mask.view(-1), tile_hit, prog_cnts, prog_offs, active_q,
            total_n, n_chunks, QK=256, SUB_K=64, enable_fp_fusion=False,
        )
        _v2_mesh_me_narrowphase_sbh_kernel[(80,)](
            sph_xyz_sbh, radii, pack_buf, env_i32, tbl["slot_map"].view(-1),
            w_f32, eta_f32,
            tbl["tri64"].view(-1), tbl["tri64_ok"].view(-1), tbl["valid64"],
            tbl["node_starts"], tbl["node_ends"],
            tbl["bvh_bounds"].view(-1), tbl["bvh_escape"], tbl["bvh_tile"],
            tbl["sdf_meta"].view(-1), tbl["sdf_grid"].view(-1),
            hit_mask.view(-1), active_q, n_act_dev,
            out_c_sbh.view(-1), out_g_sbh.view(-1),
            b, n_chunks,
            H=h, S=s, O=o, SWEPT=swept, COMPUTE_GRAD=need_grad, ADD_OUT=True,
            MB=mb, G=tbl["sdf_g"], BLOCK=64,
            enable_fp_fusion=False,
        )

    # 6. Speed metric post-processing (applied ONCE after all obstacle types accumulate!)
    if swept and enable_speed_metric and h >= 3 and trajectory_dt is not None:
        _apply_speed_metric_sbh_kernel[grid](
            sph_xyz_sbh, trajectory_dt.reshape(-1).contiguous(),
            out_c_sbh.view(-1), out_g_sbh.view(-1),
            b, H=h, S=s, COMPUTE_GRAD=need_grad, BLOCK_N=bn,
            enable_fp_fusion=True,
        )

    return out_c_sbh, out_g_sbh


class _TritonUniversalSceneSoAFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, spheres, soa_hook, buffer, scene, weight, eta, env_idx, mask,
        return_loss, sum_distance, trajectory_dt, enable_speed_metric,
    ):
        from triton_v2_cuboid import _sum_sbh_dim0_kernel, _transpose_ch_2d_kernel
        sph_xyz_sbh, radii, soa_grads, _ = spheres._soa_pack
        b, h, s, _ = spheres.shape
        bh = b * h
        swept = (trajectory_dt is not None) and (h > 1)
        out_c_sbh, out_g_sbh = _eval_all_obstacles_sbh(
            scene, sph_xyz_sbh, radii, b, h, s,
            weight, eta, env_idx, mask,
            swept, trajectory_dt, enable_speed_metric, need_grad=True,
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


class _TritonUniversalSceneAoSFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, spheres, buffer, scene, weight, eta, env_idx, mask,
        return_loss, sum_distance, trajectory_dt, enable_speed_metric, need_grad,
    ):
        from triton_v2_cuboid import _sum_sbh_dim0_kernel, _transpose_ch_2d_kernel
        b, h, s, _ = spheres.shape
        bh = b * h
        sph_c = spheres.contiguous().view(bh, s, 4)
        sph_xyz_sbh = sph_c[:, :, :3].permute(2, 1, 0).contiguous()
        radii = sph_c[0, :, 3].contiguous()
        swept = (trajectory_dt is not None) and (h > 1)
        out_c_sbh, out_g_sbh = _eval_all_obstacles_sbh(
            scene, sph_xyz_sbh, radii, b, h, s,
            weight, eta, env_idx, mask,
            swept, trajectory_dt, enable_speed_metric, need_grad=need_grad,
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
        if need_grad:
            g_aos = buffer.gradient.view(bh, s, 4)
            g_aos[:, :, :3].copy_(out_g_sbh.permute(2, 1, 0))
            g_aos[:, :, 3].zero_()
            ctx.save_for_backward(buffer.gradient)
        ctx.return_loss = return_loss
        ctx.need_grad = need_grad
        return result

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.need_grad and ctx.needs_input_grad[0]:
            (gradient,) = ctx.saved_tensors
            if ctx.return_loss and grad_output is not None:
                gradient = gradient * grad_output.unsqueeze(-1)
            return gradient, None, None, None, None, None, None, None, None, None, None, None
        return None, None, None, None, None, None, None, None, None, None, None, None


def universal_scene_distance(
    scene, spheres, buffer, weight, eta, env_idx, return_loss, *,
    mask=None, sum_distance=False, trajectory_dt=None, enable_speed_metric=False,
):
    """Unified NPU scene collision across Cuboid, Capsule, Cylinder, Voxel ESDF, and MeshData (multi-env!)."""
    if env_idx is None:
        env_idx = torch.zeros(spheres.shape[0], dtype=torch.int32, device=spheres.device)
    need_grad = bool(spheres.requires_grad and torch.is_grad_enabled())
    pack = getattr(spheres, "_soa_pack", None)
    if (
        need_grad
        and pack is not None
        and pack[0].shape == (3, spheres.shape[2], spheres.shape[0] * spheres.shape[1])
    ):
        return _TritonUniversalSceneSoAFn.apply(
            spheres, pack[3], buffer, scene, weight, eta, env_idx, mask,
            return_loss, sum_distance, trajectory_dt, enable_speed_metric,
        )
    if (
        (not need_grad)
        and pack is not None
        and pack[0].shape == (3, spheres.shape[2], spheres.shape[0] * spheres.shape[1])
    ):
        from triton_v2_cuboid import _sum_sbh_dim0_kernel, _transpose_ch_2d_kernel
        sph_xyz_sbh, radii, _, _ = pack
        b, h, s, _ = spheres.shape
        bh = b * h
        swept = (trajectory_dt is not None) and (h > 1)
        out_c_sbh, _ = _eval_all_obstacles_sbh(
            scene, sph_xyz_sbh, radii, b, h, s,
            weight, eta, env_idx, mask,
            swept, trajectory_dt, enable_speed_metric, need_grad=False,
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
    return _TritonUniversalSceneAoSFn.apply(
        spheres, buffer, scene, weight, eta, env_idx, mask,
        return_loss, sum_distance, trajectory_dt, enable_speed_metric, need_grad,
    )


def _npu_post_init_layers(orig_post_init, is_mesh=False):
    def _post_init(self):
        if getattr(self.device_cfg, "device", None) is not None and self.device_cfg.device.type == "npu":
            if hasattr(self, "enable"):
                self.obstacle_layers = torch.ones_like(self.enable, dtype=torch.int32).view(torch.uint32)
            if is_mesh:
                object.__setattr__(self, "_wp_device", None)
            return
        return orig_post_init(self)
    return _post_init


def _npu_wrap_uint32_mutator(orig_fn, is_mesh: bool = False):
    def _wrapped(self, *args, **kwargs):
        ol = getattr(self, "obstacle_layers", None)
        if ol is not None and ol.device.type == "npu" and ol.dtype == torch.uint32:
            self.obstacle_layers = ol.view(torch.int32)
            try:
                res = orig_fn(self, *args, **kwargs)
            finally:
                self.obstacle_layers = ol
        else:
            res = orig_fn(self, *args, **kwargs)
        if is_mesh and getattr(self.device_cfg, "device", None) is not None and self.device_cfg.device.type == "npu":
            # Pre-build BVH+SDF table eagerly right on scene load/mutation so NPUGraph capture has ZERO D2H syncs!
            _get_or_build_mesh_table(self, force_rebuild=True)
        return res
    return _wrapped


def install_npu_scene_data_patches(stack):
    """Enable native Ascend NPU support for CapsuleData, CylinderData, VoxelData, and MeshData (v0.8.0 & v0.9.0)."""
    from unittest.mock import patch
    targets = [
        ("curobo._src.geom.data.data_mesh", "MeshData", True),
        ("curobo._src.geom.data.data_voxel", "VoxelData", False),
        ("curobo._src.geom.data.data_capsule", "CapsuleData", False),
        ("curobo._src.geom.data.data_cylinder", "CylinderData", False),
    ]
    for mod_name, cls_name, is_mesh in targets:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            if hasattr(cls, "__post_init__"):
                stack.enter_context(patch.object(cls, "__post_init__", _npu_post_init_layers(cls.__post_init__, is_mesh=is_mesh)))
            for m_name in ("load_batch", "add", "clear_cache", "add_obstacle"):
                if hasattr(cls, m_name):
                    stack.enter_context(patch.object(cls, m_name, _npu_wrap_uint32_mutator(getattr(cls, m_name), is_mesh=is_mesh)))
            if is_mesh and hasattr(cls, "_load_mesh_to_warp"):
                stack.enter_context(patch.object(cls, "_load_mesh_to_warp", npu_load_mesh_to_warp(cls._load_mesh_to_warp)))
        except Exception:
            pass


def npu_mesh_post_init(orig_post_init):
    return _npu_post_init_layers(orig_post_init, is_mesh=True)


def npu_load_mesh_to_warp(orig_load):
    def _load(self, mesh):
        global _NEXT_NPU_MESH_ID
        if getattr(self.device_cfg, "device", None) is not None and self.device_cfg.device.type == "npu":
            verts, faces = mesh.get_mesh_data()
            v_np = np.asarray(verts, dtype=np.float32)
            f_np = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
            dev = self.device_cfg.device
            v_t = torch.as_tensor(v_np, device=dev, dtype=torch.float32)
            f_t = torch.as_tensor(f_np, device=dev, dtype=torch.int32)
            min_v = torch.as_tensor(v_np.min(axis=0), device=dev, dtype=torch.float32) if len(v_np) else torch.zeros(3, device=dev)
            max_v = torch.as_tensor(v_np.max(axis=0), device=dev, dtype=torch.float32) if len(v_np) else torch.zeros(3, device=dev)
            mid = _NEXT_NPU_MESH_ID
            _NEXT_NPU_MESH_ID += 1
            return _NpuMeshCache(
                name=mesh.name, mesh_id=mid, vertices=v_t, faces=f_t, mesh=None,
                verts_np=v_np, faces_np=f_np, min_bound=min_v, max_bound=max_v,
            )
        return orig_load(self, mesh)
    return _load
