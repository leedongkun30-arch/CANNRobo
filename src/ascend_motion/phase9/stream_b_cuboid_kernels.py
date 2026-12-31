import triton
import triton.language as tl
from triton_v2_cuboid import _local_coll_inline, _sweep_jump_inline

@triton.jit
def _v2_cuboid_swept_sbh_opt_nosync_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr, weight_ptr, eta_ptr, dt_ptr,
    smask_ptr, olayer_ptr, out_cost_ptr, out_gsoa_ptr,
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    LEGACY_SWEEP: tl.constexpr, ENABLE_SPEED: tl.constexpr,
    USE_MASK: tl.constexpr, MASK_SCALAR: tl.constexpr,
    BLOCK_N: tl.constexpr, COMPUTE_GRAD: tl.constexpr = True,
):
    """56-core Stream B candidate 1: removes inner 4x tl.sum syncs per box & uses tighter BLOCK_N."""
    s_id = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    bh = B * H
    sn = S * bh
    out_off = s_id * bh + n
    mask = n < bh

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
            # SINGLE V2S check per box (zero inner tl.sum inside 2-step sweep!)
            if tl.sum((need_p | need_n).to(tl.int32), 0) > 0:
                # Forward prev segment (up to 2 jump steps, branchless)
                spx = r00 * dpx + r01 * dpy + r02 * dpz
                spy = r10 * dpx + r11 * dpy + r12 * dpz
                spz = r20 * dpx + r21 * dpy + r22 * dpz
                dxp = spx * (0.5 * inv_hd_p); dyp = spy * (0.5 * inv_hd_p); dzp = spz * (0.5 * inv_hd_p)
                qpx0 = lx + jump0 * dxp; qpy0 = ly + jump0 * dyp; qpz0 = lz + jump0 * dzp
                csp0, gxsp0, gysp0, gzsp0, pensp0 = _local_coll_inline(qpx0, qpy0, qpz0, hx, hy, hz, adj_r, eta_val, safe_eta)
                vp0 = mov_p & (jump0 < hd_p)
                cb = cb + tl.where(vp0, csp0, 0.0)
                if COMPUTE_GRAD:
                    gxb = gxb + tl.where(vp0, gxsp0, 0.0)
                    gyb = gyb + tl.where(vp0, gysp0, 0.0)
                    gzb = gzb + tl.where(vp0, gzsp0, 0.0)
                jp1 = jump0 + _sweep_jump_inline(pensp0, adj_r)
                vp1 = mov_p & (jp1 < hd_p)
                qpx1 = lx + jp1 * dxp; qpy1 = ly + jp1 * dyp; qpz1 = lz + jp1 * dzp
                csp1, gxsp1, gysp1, gzsp1, _ = _local_coll_inline(qpx1, qpy1, qpz1, hx, hy, hz, adj_r, eta_val, safe_eta)
                cb = cb + tl.where(vp1, csp1, 0.0)
                if COMPUTE_GRAD:
                    gxb = gxb + tl.where(vp1, gxsp1, 0.0)
                    gyb = gyb + tl.where(vp1, gysp1, 0.0)
                    gzb = gzb + tl.where(vp1, gzsp1, 0.0)

                # Backward next segment (up to 2 jump steps, branchless)
                snx = r00 * dnx + r01 * dny + r02 * dnz
                sny = r10 * dnx + r11 * dny + r12 * dnz
                snz = r20 * dnx + r21 * dny + r22 * dnz
                dxn = snx * (0.5 * inv_hd_n); dyn = sny * (0.5 * inv_hd_n); dzn = snz * (0.5 * inv_hd_n)
                qnx0 = lx + jump0 * dxn; qny0 = ly + jump0 * dyn; qnz0 = lz + jump0 * dzn
                csn0, gxsn0, gysn0, gzsn0, pensn0 = _local_coll_inline(qnx0, qny0, qnz0, hx, hy, hz, adj_r, eta_val, safe_eta)
                vn0 = mov_n & (jump0 < hd_n)
                cb = cb + tl.where(vn0, csn0, 0.0)
                if COMPUTE_GRAD:
                    gxb = gxb + tl.where(vn0, gxsn0, 0.0)
                    gyb = gyb + tl.where(vn0, gysn0, 0.0)
                    gzb = gzb + tl.where(vn0, gzsn0, 0.0)
                jn1 = jump0 + _sweep_jump_inline(pensn0, adj_r)
                vn1 = mov_n & (jn1 < hd_n)
                qnx1 = lx + jn1 * dxn; qny1 = ly + jn1 * dyn; qnz1 = lz + jn1 * dzn
                csn1, gxsn1, gysn1, gzsn1, _ = _local_coll_inline(qnx1, qny1, qnz1, hx, hy, hz, adj_r, eta_val, safe_eta)
                cb = cb + tl.where(vn1, csn1, 0.0)
                if COMPUTE_GRAD:
                    gxb = gxb + tl.where(vn1, gxsn1, 0.0)
                    gyb = gyb + tl.where(vn1, gysn1, 0.0)
                    gzb = gzb + tl.where(vn1, gzsn1, 0.0)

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
    out_gx = gx_raw; out_gy = gy_raw; out_gz = gz_raw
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
def _v2_cuboid_swept_sbh_persist56_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr, weight_ptr, eta_ptr, dt_ptr,
    smask_ptr, olayer_ptr, out_cost_ptr, out_gsoa_ptr,
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    N_BH_BLKS: tl.constexpr, N_CORES: tl.constexpr,
    ENABLE_SPEED: tl.constexpr, USE_MASK: tl.constexpr, MASK_SCALAR: tl.constexpr,
    BLOCK_N: tl.constexpr, COMPUTE_GRAD: tl.constexpr = True,
):
    """56-core Persistent Single-Wave Swept Cuboid kernel:
    - Exact 56-CTA launch.
    - Zero inner tl.sum V2S syncs inside the 2-step sweep!
    """
    pid = tl.program_id(0)
    bh = B * H
    sn = S * bh
    total_tiles = S * N_BH_BLKS
    lane = tl.arange(0, BLOCK_N)

    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    nb_live = tl.minimum(tl.load(count_ptr), O)
    dt = tl.maximum(tl.load(dt_ptr), 1.0e-6) if ENABLE_SPEED else 0.02

    for tid in range(pid, total_tiles, N_CORES):
        s_id = tid // N_BH_BLKS
        blk_n = tid - s_id * N_BH_BLKS
        n = blk_n * BLOCK_N + lane
        out_off = s_id * bh + n
        mask = n < bh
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
        else:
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
                    gxb = w_base_stat * gx0; gyb = w_base_stat * gy0; gzb = w_base_stat * gz0

                    jump0 = _sweep_jump_inline(pen0, adj_r)
                    need_p = mask & mov_p & (jump0 < hd_p)
                    need_n = mask & mov_n & (jump0 < hd_n)
                    if tl.sum((need_p | need_n).to(tl.int32), 0) > 0:
                        spx = r00 * dpx + r01 * dpy + r02 * dpz
                        spy = r10 * dpx + r11 * dpy + r12 * dpz
                        spz = r20 * dpx + r21 * dpy + r22 * dpz
                        dxp = spx * (0.5 * inv_hd_p); dyp = spy * (0.5 * inv_hd_p); dzp = spz * (0.5 * inv_hd_p)
                        qpx0 = lx + jump0 * dxp; qpy0 = ly + jump0 * dyp; qpz0 = lz + jump0 * dzp
                        csp0, gxsp0, gysp0, gzsp0, pensp0 = _local_coll_inline(qpx0, qpy0, qpz0, hx, hy, hz, adj_r, eta_val, safe_eta)
                        vp0 = mov_p & (jump0 < hd_p)
                        cb = cb + tl.where(vp0, csp0, 0.0)
                        if COMPUTE_GRAD:
                            gxb = gxb + tl.where(vp0, gxsp0, 0.0); gyb = gyb + tl.where(vp0, gysp0, 0.0); gzb = gzb + tl.where(vp0, gzsp0, 0.0)
                        jp1 = jump0 + _sweep_jump_inline(pensp0, adj_r)
                        vp1 = mov_p & (jp1 < hd_p)
                        qpx1 = lx + jp1 * dxp; qpy1 = ly + jp1 * dyp; qpz1 = lz + jp1 * dzp
                        csp1, gxsp1, gysp1, gzsp1, _ = _local_coll_inline(qpx1, qpy1, qpz1, hx, hy, hz, adj_r, eta_val, safe_eta)
                        cb = cb + tl.where(vp1, csp1, 0.0)
                        if COMPUTE_GRAD:
                            gxb = gxb + tl.where(vp1, gxsp1, 0.0); gyb = gyb + tl.where(vp1, gysp1, 0.0); gzb = gzb + tl.where(vp1, gzsp1, 0.0)

                        snx = r00 * dnx + r01 * dny + r02 * dnz
                        sny = r10 * dnx + r11 * dny + r12 * dnz
                        snz = r20 * dnx + r21 * dny + r22 * dnz
                        dxn = snx * (0.5 * inv_hd_n); dyn = sny * (0.5 * inv_hd_n); dzn = snz * (0.5 * inv_hd_n)
                        qnx0 = lx + jump0 * dxn; qny0 = ly + jump0 * dyn; qnz0 = lz + jump0 * dzn
                        csn0, gxsn0, gysn0, gzsn0, pensn0 = _local_coll_inline(qnx0, qny0, qnz0, hx, hy, hz, adj_r, eta_val, safe_eta)
                        vn0 = mov_n & (jump0 < hd_n)
                        cb = cb + tl.where(vn0, csn0, 0.0)
                        if COMPUTE_GRAD:
                            gxb = gxb + tl.where(vn0, gxsn0, 0.0); gyb = gyb + tl.where(vn0, gysn0, 0.0); gzb = gzb + tl.where(vn0, gzsn0, 0.0)
                        jn1 = jump0 + _sweep_jump_inline(pensn0, adj_r)
                        vn1 = mov_n & (jn1 < hd_n)
                        qnx1 = lx + jn1 * dxn; qny1 = ly + jn1 * dyn; qnz1 = lz + jn1 * dzn
                        csn1, gxsn1, gysn1, gzsn1, _ = _local_coll_inline(qnx1, qny1, qnz1, hx, hy, hz, adj_r, eta_val, safe_eta)
                        cb = cb + tl.where(vn1, csn1, 0.0)
                        if COMPUTE_GRAD:
                            gxb = gxb + tl.where(vn1, gxsn1, 0.0); gyb = gyb + tl.where(vn1, gysn1, 0.0); gzb = gzb + tl.where(vn1, gzsn1, 0.0)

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
