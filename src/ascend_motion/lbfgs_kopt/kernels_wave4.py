"""Wave 4 (K14+) 100% bit-exact Triton kernels for Ascend 950PR."""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without triton
    triton = None
    tl = None


def _jit_or_stub(fn):
    return triton.jit(fn) if triton is not None else fn


# =============================================================================
# K14a: Adaptive-BC Packed Zero-Inner-Sync Octree Pre-Pruner (exact=True)
# =============================================================================
@_jit_or_stub
def _k14a_octree_prune_packed_kernel(
    sph_xyz_ptr,
    radii_ptr,
    smask_ptr,
    full_layer32_ptr,
    out_prune_ptr,
    B,
    H: tl.constexpr,
    S: tl.constexpr,
    USE_MASK: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
):
    """Pack BC candidates x BH horizon steps per CTA with zero inner V2S syncs."""
    b0 = tl.program_id(0) * BC
    bb = b0 + tl.arange(0, BC)
    hh = tl.arange(0, BH)
    mb = bb < B
    mh = hh < H
    m2 = mb[:, None] & mh[None, :]
    bh = B * H
    sn = S * bh
    flat_bh = bb[:, None] * H + hh[None, :]
    hit = tl.zeros([BC, BH], dtype=tl.int32)
    for s_id in range(0, S):
        rad = tl.load(radii_ptr + s_id)
        if rad >= 0.0:
            smask_s = -1
            if USE_MASK:
                smask_s = tl.load(smask_ptr + s_id)
            off = s_id * bh + flat_bh
            px = tl.load(sph_xyz_ptr + 0 * sn + off, mask=m2, other=99.0)
            py = tl.load(sph_xyz_ptr + 1 * sn + off, mask=m2, other=99.0)
            pz = tl.load(sph_xyz_ptr + 2 * sn + off, mask=m2, other=99.0)
            in_ws = (
                m2
                & (px >= -1.0) & (px < 1.0)
                & (py >= -1.0) & (py < 1.0)
                & (pz >= -1.0) & (pz < 1.0)
            )
            ix = tl.maximum(tl.minimum(tl.floor((px + 1.0) * 16.0).to(tl.int32), 31), 0)
            iy = tl.maximum(tl.minimum(tl.floor((py + 1.0) * 16.0).to(tl.int32), 31), 0)
            iz = tl.maximum(tl.minimum(tl.floor((pz + 1.0) * 16.0).to(tl.int32), 31), 0)
            vidx = (ix << 10) + (iy << 5) + iz
            occ = tl.load(full_layer32_ptr + vidx, mask=in_ws, other=0)
            coll = in_ws & ((occ & smask_s) != 0)
            hit = hit | coll.to(tl.int32)
    any_b = tl.where(tl.sum(hit, axis=1) > 0, 1, 0)
    tl.store(out_prune_ptr + bb, any_b, mask=mb)


# =============================================================================
# K14b: Fused ToolPoseCost.get_convergence_errors (12 tiny ops -> 1 kernel)
# =============================================================================
@_jit_or_stub
def _k14b_tool_pose_conv_err_kernel(
    pos_err_ptr,
    rot_err_ptr,
    counts_ptr,
    term_tol_ptr,
    path_tol_ptr,
    out_pos_ptr,
    out_rot_ptr,
    B,
    H: tl.constexpr,
    L: tl.constexpr,
    TILE_H: tl.constexpr,
):
    b = tl.program_id(0)
    h_blk = tl.program_id(1)
    hh = h_blk * TILE_H + tl.arange(0, TILE_H)
    mh = hh < H
    cnt_m1 = tl.load(counts_ptr + b).to(tl.int32) - 1
    is_term = hh == cnt_m1
    for l_idx in range(0, L):
        t_pos = tl.load(term_tol_ptr + l_idx * 2 + 0)
        t_rot = tl.load(term_tol_ptr + l_idx * 2 + 1)
        p_pos = tl.load(path_tol_ptr + l_idx * 2 + 0)
        p_rot = tl.load(path_tol_ptr + l_idx * 2 + 1)
        tol_p = tl.where(is_term, t_pos, p_pos)
        tol_r = tl.where(is_term, t_rot, p_rot)
        off = (b * H + hh) * L + l_idx
        pe = tl.load(pos_err_ptr + off, mask=mh, other=0.0)
        re = tl.load(rot_err_ptr + off, mask=mh, other=0.0)
        tl.store(out_pos_ptr + off, tl.where(pe <= tol_p, 0.0, pe), mask=mh)
        tl.store(out_rot_ptr + off, tl.where(re <= tol_r, 0.0, re), mask=mh)


# =============================================================================
# K14c: Fused L2DistFunction.forward (14 tiny ops -> 1 kernel, enable_fp_fusion=False)
# =============================================================================
@_jit_or_stub
def _k14c_l2_dist_kernel(
    pos_ptr,
    target_ptr,
    tidx_ptr,
    weight_ptr,
    term_w_ptr,
    reg_w_ptr,
    out_cost_dof_ptr,
    out_gp_ptr,
    out_sum_ptr,
    B,
    H: tl.constexpr,
    D: tl.constexpr,
    TILE_B: tl.constexpr,
    TILE_D: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
):
    b0 = tl.program_id(0) * TILE_B
    bb = b0 + tl.arange(0, TILE_B)
    dd = tl.arange(0, TILE_D)
    mb = bb < B
    md = dd < D
    m2 = mb[:, None] & md[None, :]

    w0 = tl.load(weight_ptr)
    tw = tl.load(term_w_ptr + dd, mask=md, other=0.0)
    rw = tl.load(reg_w_ptr + dd, mask=md, other=0.0)
    tidx = tl.load(tidx_ptr + bb, mask=mb, other=0).to(tl.int32)
    tgt = tl.load(target_ptr + tidx[:, None] * D + dd[None, :], mask=m2, other=0.0)

    for h in range(0, H):
        sc = w0 * (tw if h == H - 1 else rw)
        nz = sc != 0.0
        off = (bb[:, None] * H + h) * D + dd[None, :]
        p = tl.load(pos_ptr + off, mask=m2, other=0.0)
        err = p - tgt
        old_c = tl.load(out_cost_dof_ptr + off, mask=m2, other=0.0)
        new_c = tl.where(nz[None, :], sc[None, :] * (err * err), old_c)
        tl.store(out_cost_dof_ptr + off, new_c, mask=m2)
        if WRITE_GRAD:
            old_g = tl.load(out_gp_ptr + off, mask=m2, other=0.0)
            new_g = tl.where(nz[None, :], (2.0 * sc[None, :]) * err, old_g)
            tl.store(out_gp_ptr + off, new_g, mask=m2)
        s_h = tl.sum(tl.where(m2, new_c, 0.0), axis=1)
        tl.store(out_sum_ptr + bb * H + h, s_h, mask=mb)


# =============================================================================
# K14d-sc: Fused SelfCollisionCost convert_to_binary (clamp + where -> 1 kernel)
# =============================================================================
@_jit_or_stub
def _k14d_sc_binary_kernel(
    in_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    x = tl.load(in_ptr + idx, mask=m, other=0.0)
    c = tl.minimum(x, 1.0)
    y = tl.where(c > 0.0, c + 1.0, c)
    tl.store(out_ptr + idx, y, mask=m)


# =============================================================================
# K14f: Persistent 56-Core Static Cuboid Collision Kernel (BN=512, exact=True)
# =============================================================================
@_jit_or_stub
def _k14f_local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta):
    ax = tl.abs(lx); ay = tl.abs(ly); az = tl.abs(lz)
    dx = ax - hx; dy = ay - hy; dz = az - hz
    qx = tl.maximum(dx, 0.0); qy = tl.maximum(dy, 0.0); qz = tl.maximum(dz, 0.0)
    out_d = tl.sqrt(qx * qx + qy * qy + qz * qz)
    in_d = tl.minimum(tl.maximum(dx, tl.maximum(dy, dz)), 0.0)
    sd = out_d + in_d
    pen = adj_r - sd
    hit = pen > 0.0
    quad = hit & (eta_val > 0.0) & (pen < eta_val)
    c = tl.where(hit, tl.where(quad, (0.5 / safe_eta) * pen * pen, pen - 0.5 * eta_val), 0.0)
    return c


@_jit_or_stub
def _k14f_cuboid_static_persist56_kernel(
    sph_xyz_ptr,
    radii_ptr,
    pack_ptr,
    count_ptr,
    env_ptr,
    weight_ptr,
    eta_ptr,
    smask_ptr,
    olayer_ptr,
    out_cost_ptr,
    B,
    mask_rows,
    H: tl.constexpr,
    S: tl.constexpr,
    O: tl.constexpr,
    N_BH_BLKS: tl.constexpr,
    N_CORES: tl.constexpr,
    USE_MASK: tl.constexpr,
    MASK_SCALAR: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = B * H
    sn = S * bh
    total_tiles = S * N_BH_BLKS
    lane = tl.arange(0, BLOCK_N)
    eta_val = tl.load(eta_ptr)
    w_val = tl.load(weight_ptr)
    safe_eta = tl.where(eta_val > 0.0, eta_val, 1.0)
    nb_live = tl.minimum(tl.load(count_ptr), O)

    for tid in range(pid, total_tiles, N_CORES):
        s_id = tid // N_BH_BLKS
        blk_n = tid - s_id * N_BH_BLKS
        n = blk_n * BLOCK_N + lane
        out_off = s_id * bh + n
        mask = n < bh
        b = n // H
        e_raw = tl.load(env_ptr + b, mask=mask, other=0)
        valid_env = e_raw == 0
        rad = tl.load(radii_ptr + s_id)

        if rad < 0.0:
            z = tl.zeros([BLOCK_N], dtype=tl.float32)
            tl.store(out_cost_ptr + out_off, tl.where(valid_env, z, float("inf")), mask=mask)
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
            adj_r = rad + eta_val
            sx_lo = tl.min(tl.where(mask, px, 1.0e9), axis=0) - adj_r
            sx_hi = tl.max(tl.where(mask, px, -1.0e9), axis=0) + adj_r
            sy_lo = tl.min(tl.where(mask, py, 1.0e9), axis=0) - adj_r
            sy_hi = tl.max(tl.where(mask, py, -1.0e9), axis=0) + adj_r
            sz_lo = tl.min(tl.where(mask, pz, 1.0e9), axis=0) - adj_r
            sz_hi = tl.max(tl.where(mask, pz, -1.0e9), axis=0) + adj_r

            tot_cost = tl.zeros([BLOCK_N], dtype=tl.float32)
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
                    c0 = _k14f_local_coll_inline(lx, ly, lz, hx, hy, hz, adj_r, eta_val, safe_eta)
                    active = valid_env
                    if USE_MASK and (not MASK_SCALAR):
                        active = active & ((smask_v & tl.load(olayer_ptr + box)) != 0)
                    tot_cost = tot_cost + tl.where(active, c0, 0.0)
            tl.store(out_cost_ptr + out_off, tl.where(valid_env, tot_cost * w_val, float("inf")), mask=mask)
