"""OPT 25: 100% Bit-Exact Hoisted Vector-AABB Static & Swept Cuboid KS Kernels.
Hoists all O cuboid AABBs into tiny 1D UB vectors once per block and iterates ONLY over overlapping
cuboids in exact ascending box order (for _ in range(0, n_ov)), eliminating 100-500+ serial scalar
GM AABB loads per sphere while preserving 0.000e+00 bit-exact narrowphase accumulation order!
"""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
    from triton_v2_cuboid import _local_coll_inline, _sweep_jump_inline
except ImportError:  # pragma: no cover - CANN-only containers without triton
    triton = None
    tl = None
    _local_coll_inline = None
    _sweep_jump_inline = None


def _jit_or_stub(fn):
    return triton.jit(fn) if triton is not None else fn


@_jit_or_stub
def _v2_cuboid_static_ks_hoist_kernel(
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
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr, O_TILE: tl.constexpr,
    KS: tl.constexpr,
    SUM_IN_BLK: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Hoisted Vector-AABB Static Cuboid KS kernel (0.000e+00 bit-exact to _v2_cuboid_static_ks_kernel)."""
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

    # Hoist all nb_live cuboid AABBs ONCE per block (shared across all KS spheres!)
    oi = tl.arange(0, O_TILE)
    mo = oi < nb_live
    bo_v = oi * 24
    en_v = tl.load(pack_ptr + bo_v + 15, mask=mo, other=0.0) > 0.5
    bx_lo_v = tl.load(pack_ptr + bo_v + 16, mask=mo, other=1.0e9)
    bx_hi_v = tl.load(pack_ptr + bo_v + 17, mask=mo, other=-1.0e9)
    by_lo_v = tl.load(pack_ptr + bo_v + 18, mask=mo, other=1.0e9)
    by_hi_v = tl.load(pack_ptr + bo_v + 19, mask=mo, other=-1.0e9)
    bz_lo_v = tl.load(pack_ptr + bo_v + 20, mask=mo, other=1.0e9)
    bz_hi_v = tl.load(pack_ptr + bo_v + 21, mask=mo, other=-1.0e9)
    if USE_MASK and MASK_SCALAR:
        ol_v = tl.load(olayer_ptr + oi, mask=mo, other=0)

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

                sx_lo = tl.min(tl.where(mask, px, 1.0e9), axis=0) - adj_r
                sx_hi = tl.max(tl.where(mask, px, -1.0e9), axis=0) + adj_r
                sy_lo = tl.min(tl.where(mask, py, 1.0e9), axis=0) - adj_r
                sy_hi = tl.max(tl.where(mask, py, -1.0e9), axis=0) + adj_r
                sz_lo = tl.min(tl.where(mask, pz, 1.0e9), axis=0) - adj_r
                sz_hi = tl.max(tl.where(mask, pz, -1.0e9), axis=0) + adj_r

                ov_v = (
                    mo & en_v
                    & (sx_hi >= bx_lo_v) & (sx_lo <= bx_hi_v)
                    & (sy_hi >= by_lo_v) & (sy_lo <= by_hi_v)
                    & (sz_hi >= bz_lo_v) & (sz_lo <= bz_hi_v)
                )
                if USE_MASK and MASK_SCALAR:
                    smask_s = tl.load(smask_ptr + s_id)
                    ov_v = ov_v & ((smask_s & ol_v) != 0)
                n_ov = tl.sum(ov_v.to(tl.int32), axis=0)

                if n_ov == 0:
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
                    if USE_MASK and (not MASK_SCALAR):
                        m_row = tl.minimum(b, mask_rows - 1)
                        smask_v = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)

                    tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
                    tot_gx = tl.zeros([BLOCK_N], dtype=tl.float32)
                    tot_gy = tl.zeros([BLOCK_N], dtype=tl.float32)
                    tot_gz = tl.zeros([BLOCK_N], dtype=tl.float32)

                    rem_v = ov_v
                    for _ov_i in range(0, n_ov):
                        box = tl.min(tl.where(rem_v, oi, O), axis=0)
                        rem_v = rem_v & (oi > box)
                        b_off = box * 24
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


@_jit_or_stub
def _v2_cuboid_swept_lazy_ks_hoist_kernel(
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
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr, O_TILE: tl.constexpr,
    KS: tl.constexpr,
    SUM_IN_BLK: tl.constexpr,
    LEGACY_SWEEP: tl.constexpr,
    ENABLE_SPEED: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Hoisted Vector-AABB Swept Lazy Cuboid KS kernel (0.000e+00 bit-exact to _v2_cuboid_swept_lazy_ks_kernel)."""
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

    n_left = tl.maximum(n0 - 1, 0)
    n_right = tl.minimum(n0 + BLOCK_N, bh - 1)
    has_left = n0 > 0
    has_right = (n0 + BLOCK_N) < bh

    # Hoist all nb_live cuboid AABBs ONCE per block (eliminates BOTH serial box-AABB loops per sphere!)
    oi = tl.arange(0, O_TILE)
    mo = oi < nb_live
    bo_v = oi * 24
    en_v = tl.load(pack_ptr + bo_v + 15, mask=mo, other=0.0) > 0.5
    bx_lo_v = tl.load(pack_ptr + bo_v + 16, mask=mo, other=1.0e9)
    bx_hi_v = tl.load(pack_ptr + bo_v + 17, mask=mo, other=-1.0e9)
    by_lo_v = tl.load(pack_ptr + bo_v + 18, mask=mo, other=1.0e9)
    by_hi_v = tl.load(pack_ptr + bo_v + 19, mask=mo, other=-1.0e9)
    bz_lo_v = tl.load(pack_ptr + bo_v + 20, mask=mo, other=1.0e9)
    bz_hi_v = tl.load(pack_ptr + bo_v + 21, mask=mo, other=-1.0e9)
    if USE_MASK and MASK_SCALAR:
        ol_v = tl.load(olayer_ptr + oi, mask=mo, other=0)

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

                ov_v = (
                    mo & en_v
                    & (sx_hi >= bx_lo_v) & (sx_lo <= bx_hi_v)
                    & (sy_hi >= by_lo_v) & (sy_lo <= by_hi_v)
                    & (sz_hi >= bz_lo_v) & (sz_lo <= bz_hi_v)
                )
                if USE_MASK and MASK_SCALAR:
                    smask_s = tl.load(smask_ptr + s_id)
                    ov_v = ov_v & ((smask_s & ol_v) != 0)
                n_ov = tl.sum(ov_v.to(tl.int32), axis=0)

                if n_ov == 0:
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
                    if USE_MASK and (not MASK_SCALAR):
                        m_row = tl.minimum(b, mask_rows - 1)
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

                    rem_v = ov_v
                    for _ov_i in range(0, n_ov):
                        box = tl.min(tl.where(rem_v, oi, O), axis=0)
                        rem_v = rem_v & (oi > box)
                        b_off = box * 24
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


@_jit_or_stub
def _v2_cuboid_swept_1box_kernel(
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
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """0.000e+00 bit-exact Swept Cuboid KS kernel specialized for nb_live <= 1 (hoists box 0 once per block)."""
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

    n_left = tl.maximum(n0 - 1, 0)
    n_right = tl.minimum(n0 + BLOCK_N, bh - 1)
    has_left = n0 > 0
    has_right = (n0 + BLOCK_N) < bh

    en0 = (nb_live > 0) & (tl.load(pack_ptr + 15) > 0.5)
    bx_lo = tl.load(pack_ptr + 16); bx_hi = tl.load(pack_ptr + 17)
    by_lo = tl.load(pack_ptr + 18); by_hi = tl.load(pack_ptr + 19)
    bz_lo = tl.load(pack_ptr + 20); bz_hi = tl.load(pack_ptr + 21)
    r00 = tl.load(pack_ptr + 0); r01 = tl.load(pack_ptr + 1); r02 = tl.load(pack_ptr + 2)
    r10 = tl.load(pack_ptr + 3); r11 = tl.load(pack_ptr + 4); r12 = tl.load(pack_ptr + 5)
    r20 = tl.load(pack_ptr + 6); r21 = tl.load(pack_ptr + 7); r22 = tl.load(pack_ptr + 8)
    tx = tl.load(pack_ptr + 9); ty = tl.load(pack_ptr + 10); tz = tl.load(pack_ptr + 11)
    hx = tl.load(pack_ptr + 12); hy = tl.load(pack_ptr + 13); hz = tl.load(pack_ptr + 14)
    if USE_MASK:
        ol0 = tl.load(olayer_ptr + 0)
    if ENABLE_SPEED:
        dt = tl.maximum(tl.load(dt_ptr), 1.0e-6)
        inv_2dt = 0.5 / dt
        inv_dt2 = 1.0 / (dt * dt)

    for ks_i in range(0, KS):
        s_id = s_blk * KS + ks_i
        if s_id < S:
            s_off = s_id * bh
            out_off = s_off + n
            rad = tl.load(radii_ptr + s_id)
            if (rad < 0.0) | (not en0):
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

                ov = (
                    ((sx_hi + adj_r) >= bx_lo) & ((sx_lo - adj_r) <= bx_hi)
                    & ((sy_hi + adj_r) >= by_lo) & ((sy_lo - adj_r) <= by_hi)
                    & ((sz_hi + adj_r) >= bz_lo) & ((sz_lo - adj_r) <= bz_hi)
                )
                if USE_MASK and MASK_SCALAR:
                    ov = ov & ((tl.load(smask_ptr + s_id) & ol0) != 0)

                if not ov:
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
                    lx = r00 * px + r01 * py + r02 * pz + tx
                    ly = r10 * px + r11 * py + r12 * pz + ty
                    lz = r20 * px + r21 * py + r22 * pz + tz
                    c0, gx0, gy0, gz0, pen0 = _local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
                    jump0 = _sweep_jump_inline(pen0, adj_r)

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

                    cb = w_base_stat * c0; gxb = w_base_stat * gx0; gyb = w_base_stat * gy0; gzb = w_base_stat * gz0

                    need_p = mask & mov_p & (jump0 < hd_p)
                    need_n = mask & mov_n & (jump0 < hd_n)
                    if tl.sum((need_p | need_n).to(tl.int32), 0) > 0:
                        inv_hd_p = 1.0 / tl.maximum(hd_p, 0.001)
                        inv_hd_n = 1.0 / tl.maximum(hd_n, 0.001)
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
                        m_row = tl.minimum(b, mask_rows - 1)
                        smask_v = tl.load(smask_ptr + m_row * S + s_id, mask=mask, other=-1)
                        active = active & ((smask_v & ol0) != 0)

                    c_raw = tl.where(active, cb, 0.0) * w_val
                    gx_raw = tl.where(active, r00 * gxb + r10 * gyb + r20 * gzb, 0.0) * w_val if COMPUTE_GRAD else z_vec
                    gy_raw = tl.where(active, r01 * gxb + r11 * gyb + r21 * gzb, 0.0) * w_val if COMPUTE_GRAD else z_vec
                    gz_raw = tl.where(active, r02 * gxb + r12 * gyb + r22 * gzb, 0.0) * w_val if COMPUTE_GRAD else z_vec

                    out_c = c_raw; out_gx = gx_raw; out_gy = gy_raw; out_gz = gz_raw
                    if ENABLE_SPEED:
                        if tl.sum((mask & (c_raw > 0.0)).to(tl.int32), 0) > 0:
                            interior = (h > 0) & (h < (H - 1))
                            vx = inv_2dt * (npx - ppx); vy = inv_2dt * (npy - ppy); vz = inv_2dt * (npz - ppz)
                            speed = tl.sqrt(vx * vx + vy * vy + vz * vz)
                            apply_m = interior & (c_raw > 0.0) & (speed > 0.0)
                            out_c = tl.where(apply_m, speed * c_raw, c_raw)
                            if COMPUTE_GRAD:
                                inv_s = 1.0 / tl.maximum(speed, 1.0e-30)
                                ux = vx * inv_s; uy = vy * inv_s; uz = vz * inv_s
                                gnorm = tl.sqrt(gx_raw * gx_raw + gy_raw * gy_raw + gz_raw * gz_raw)
                                inv_gn = 1.0 / tl.maximum(gnorm, 1.0e-30)
                                has_g = gnorm > 0.0
                                nx_v = tl.where(has_g, gx_raw * inv_gn, 0.0)
                                ny_v = tl.where(has_g, gy_raw * inv_gn, 0.0)
                                nz_v = tl.where(has_g, gz_raw * inv_gn, 0.0)
                                g_dot_u = nx_v * ux + ny_v * uy + nz_v * uz
                                ogx = gx_raw - gnorm * g_dot_u * ux
                                ogy = gy_raw - gnorm * g_dot_u * uy
                                ogz = gz_raw - gnorm * g_dot_u * uz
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
