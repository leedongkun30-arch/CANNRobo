"""Triton-Ascend bit-exact geometry, shortlist, and certifier kernels (K7-K10)."""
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
# K7-Exact: 0.00e+00 Bit-Exact Triton Gather Small Cholesky (57.5 -> 35.6 us!)
# =============================================================================
@_jit_or_stub
def _k7_triton_gather_chol_kernel(
    normal_ptr, rhs_ptr, out_ptr,
    F: tl.constexpr, TILE_F: tl.constexpr,
):
    sys_id = tl.program_id(0)
    r = tl.arange(0, TILE_F)
    c = tl.arange(0, TILE_F)
    mr = r < F
    mc = c < F
    m2 = mr[:, None] & mc[None, :]

    a_base = sys_id * F * F
    v_base = sys_id * F
    A = tl.load(normal_ptr + a_base + r[:, None] * F + c[None, :], mask=m2, other=0.0)
    b = tl.load(rhs_ptr + v_base + r, mask=mr, other=0.0)

    for k in range(0, F):
        A_flat = tl.reshape(A, (TILE_F * TILE_F,))
        col_k = tl.gather(A_flat, r * TILE_F + k, 0)
        diag_k = tl.sum(tl.where(r == k, col_k, 0.0), axis=0)
        inv_r = 1.0 / tl.sqrt(tl.maximum(diag_k, 1.0e-20))
        l_col = tl.where((r >= k) & mr, col_k * inv_r, 0.0)
        upd_sub = (r[:, None] > k) & (c[None, :] > k) & m2
        A = tl.where(
            c[None, :] == k,
            l_col[:, None],
            tl.where(upd_sub, A - l_col[:, None] * l_col[None, :], A),
        )

    for k in range(0, F):
        A_flat = tl.reshape(A, (TILE_F * TILE_F,))
        l_col = tl.gather(A_flat, r * TILE_F + k, 0)
        l_kk = tl.sum(tl.where(r == k, l_col, 0.0), axis=0)
        bk = tl.sum(tl.where(r == k, b, 0.0), axis=0) / tl.maximum(l_kk, 1.0e-20)
        b = tl.where(r == k, bk, tl.where((r > k) & mr, b - l_col * bk, b))

    for rev in range(0, F):
        k = (F - 1) - rev
        A_flat = tl.reshape(A, (TILE_F * TILE_F,))
        l_col = tl.gather(A_flat, r * TILE_F + k, 0)
        l_kk = tl.sum(tl.where(r == k, l_col, 0.0), axis=0)
        dot_hi = tl.sum(tl.where((r > k) & mr, l_col * b, 0.0), axis=0)
        xk = (tl.sum(tl.where(r == k, b, 0.0), axis=0) - dot_hi) / tl.maximum(l_kk, 1.0e-20)
        b = tl.where(r == k, xk, b)

    tl.store(out_ptr + v_base + r, b, mask=mr)



# =============================================================================
# K8: UB-Gather Exact Self-Collision Min Dist (SoA direct & AoS fallback)
# =============================================================================
@_jit_or_stub
def _exact_self_min_dist_soa_ub_kernel(
    sph_xyz_ptr,  # [3, S, B] direct from FK!
    pa_ptr,       # [P]
    pb_ptr,       # [P]
    rsum_ptr,     # [P] precomputed ar + br + pad_a + pad_b (only valid pairs have rsum > -1e5)
    valid_p_ptr,  # [P] uint8/int8: 1 if ar > 0 and br > 0
    out_ptr,      # [B]
    B_TOT,
    S_TOT: tl.constexpr,
    TILE_S: tl.constexpr,
    P_TOT: tl.constexpr,
    BN: tl.constexpr,
    BP: tl.constexpr,
):
    b0 = tl.program_id(0) * BN
    b = b0 + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    mb = b < B_TOT
    ms = si < S_TOT
    m2 = ms[:, None] & mb[None, :]
    sb = S_TOT * B_TOT

    tx = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 0 * sb + si[:, None] * B_TOT + b[None, :], m2, other=0.0)), (BN * TILE_S,))
    ty = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 1 * sb + si[:, None] * B_TOT + b[None, :], m2, other=0.0)), (BN * TILE_S,))
    tz = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 2 * sb + si[:, None] * B_TOT + b[None, :], m2, other=0.0)), (BN * TILE_S,))

    k_off = tl.arange(0, BN)[:, None] * TILE_S
    min_d = tl.full([BN], 1.0e6, dtype=tl.float32)

    for p0 in range(0, P_TOT, BP):
        p = p0 + tl.arange(0, BP)
        pm = p < P_TOT
        ia = tl.load(pa_ptr + p, mask=pm, other=0)
        ib = tl.load(pb_ptr + p, mask=pm, other=0)
        rs = tl.load(rsum_ptr + p, mask=pm, other=0.0)
        vp = tl.load(valid_p_ptr + p, mask=pm, other=0) != 0

        idx_a = tl.reshape(k_off + ia[None, :], (BN * BP,))
        idx_b = tl.reshape(k_off + ib[None, :], (BN * BP,))
        dx = tl.reshape(tl.gather(tx, idx_a, 0), (BN, BP)) - tl.reshape(tl.gather(tx, idx_b, 0), (BN, BP))
        dy = tl.reshape(tl.gather(ty, idx_a, 0), (BN, BP)) - tl.reshape(tl.gather(ty, idx_b, 0), (BN, BP))
        dz = tl.reshape(tl.gather(tz, idx_a, 0), (BN, BP)) - tl.reshape(tl.gather(tz, idx_b, 0), (BN, BP))
        d = tl.sqrt(dx * dx + dy * dy + dz * dz) - rs[None, :]
        blk_min = tl.min(tl.where(pm[None, :] & vp[None, :], d, 1.0e6), axis=1)
        min_d = tl.minimum(min_d, blk_min)

    tl.store(out_ptr + b, min_d, mask=mb)


@_jit_or_stub
def _exact_self_min_dist_soa_ub_2d_kernel(
    sph_xyz_ptr,  # [3, S, B] direct from FK!
    pa_ptr,       # [P]
    pb_ptr,       # [P]
    rsum_ptr,     # [P]
    valid_p_ptr,  # [P] uint8
    part_out_ptr, # [P_SPLITS, B] float32
    B_TOT,
    S_TOT: tl.constexpr,
    TILE_S: tl.constexpr,
    P_TOT: tl.constexpr,
    P_CHUNK: tl.constexpr,
    P_ITERS: tl.constexpr,
    BN: tl.constexpr,
    BP: tl.constexpr,
):
    """2D (B-tile, P-split) exact self-collision min-dist to saturate all 56 AI cores at small B."""
    b0 = tl.program_id(0) * BN
    ps = tl.program_id(1)
    b = b0 + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    mb = b < B_TOT
    ms = si < S_TOT
    m2 = ms[:, None] & mb[None, :]
    sb = S_TOT * B_TOT

    tx = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 0 * sb + si[:, None] * B_TOT + b[None, :], m2, other=0.0)), (BN * TILE_S,))
    ty = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 1 * sb + si[:, None] * B_TOT + b[None, :], m2, other=0.0)), (BN * TILE_S,))
    tz = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 2 * sb + si[:, None] * B_TOT + b[None, :], m2, other=0.0)), (BN * TILE_S,))

    k_off = tl.arange(0, BN)[:, None] * TILE_S
    min_d = tl.full([BN], 1.0e6, dtype=tl.float32)

    p_start = ps * P_CHUNK
    p_end = tl.minimum(p_start + P_CHUNK, P_TOT)
    for k_step in range(0, P_ITERS):
        p = p_start + k_step * BP + tl.arange(0, BP)
        pm = p < p_end
        ia = tl.load(pa_ptr + p, mask=pm, other=0)
        ib = tl.load(pb_ptr + p, mask=pm, other=0)
        rs = tl.load(rsum_ptr + p, mask=pm, other=0.0)
        vp = tl.load(valid_p_ptr + p, mask=pm, other=0) != 0

        idx_a = tl.reshape(k_off + ia[None, :], (BN * BP,))
        idx_b = tl.reshape(k_off + ib[None, :], (BN * BP,))
        dx = tl.reshape(tl.gather(tx, idx_a, 0), (BN, BP)) - tl.reshape(tl.gather(tx, idx_b, 0), (BN, BP))
        dy = tl.reshape(tl.gather(ty, idx_a, 0), (BN, BP)) - tl.reshape(tl.gather(ty, idx_b, 0), (BN, BP))
        dz = tl.reshape(tl.gather(tz, idx_a, 0), (BN, BP)) - tl.reshape(tl.gather(tz, idx_b, 0), (BN, BP))
        d = tl.sqrt(dx * dx + dy * dy + dz * dz) - rs[None, :]
        blk_min = tl.min(tl.where(pm[None, :] & vp[None, :], d, 1.0e6), axis=1)
        min_d = tl.minimum(min_d, blk_min)

    tl.store(part_out_ptr + ps * B_TOT + b, min_d, mask=mb)


@_jit_or_stub
def _exact_self_min_dist_ub_gather_kernel(
    sph_ptr,      # [B, S, 4] float32 (x, y, z, r)
    pa_ptr,       # [P] int32
    pb_ptr,       # [P] int32
    pad_ptr,      # [P] float32
    out_ptr,      # [B] float32
    B_TOT,
    S_TOT: tl.constexpr,
    TILE_S: tl.constexpr,
    P_TOT: tl.constexpr,
    BN: tl.constexpr,
    BP: tl.constexpr,
):
    b0 = tl.program_id(0) * BN
    b = b0 + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    mb = b < B_TOT
    ms = si < S_TOT
    m2 = mb[:, None] & ms[None, :]

    base = (b[:, None] * S_TOT + si[None, :]) * 4
    tx = tl.reshape(tl.load(sph_ptr + base + 0, mask=m2, other=0.0), (BN * TILE_S,))
    ty = tl.reshape(tl.load(sph_ptr + base + 1, mask=m2, other=0.0), (BN * TILE_S,))
    tz = tl.reshape(tl.load(sph_ptr + base + 2, mask=m2, other=0.0), (BN * TILE_S,))
    tr = tl.reshape(tl.load(sph_ptr + base + 3, mask=m2, other=-1.0), (BN * TILE_S,))

    k_off = tl.arange(0, BN)[:, None] * TILE_S
    min_d = tl.full([BN], 1.0e6, dtype=tl.float32)

    for p0 in range(0, P_TOT, BP):
        p = p0 + tl.arange(0, BP)
        pm = p < P_TOT
        ia = tl.load(pa_ptr + p, mask=pm, other=0)
        ib = tl.load(pb_ptr + p, mask=pm, other=0)
        ps = tl.load(pad_ptr + p, mask=pm, other=0.0)

        idx_a = tl.reshape(k_off + ia[None, :], (BN * BP,))
        idx_b = tl.reshape(k_off + ib[None, :], (BN * BP,))
        ax = tl.reshape(tl.gather(tx, idx_a, 0), (BN, BP))
        ay = tl.reshape(tl.gather(ty, idx_a, 0), (BN, BP))
        az = tl.reshape(tl.gather(tz, idx_a, 0), (BN, BP))
        ar = tl.reshape(tl.gather(tr, idx_a, 0), (BN, BP))

        bx = tl.reshape(tl.gather(tx, idx_b, 0), (BN, BP))
        by = tl.reshape(tl.gather(ty, idx_b, 0), (BN, BP))
        bz = tl.reshape(tl.gather(tz, idx_b, 0), (BN, BP))
        br = tl.reshape(tl.gather(tr, idx_b, 0), (BN, BP))

        dx = ax - bx
        dy = ay - by
        dz = az - bz
        dist = tl.sqrt(dx * dx + dy * dy + dz * dz)
        d = dist - (ar + br + ps[None, :])
        valid = pm[None, :] & (ar > 0.0) & (br > 0.0)
        blk_min = tl.min(tl.where(valid, d, 1.0e6), axis=1)
        min_d = tl.minimum(min_d, blk_min)

    tl.store(out_ptr + b, min_d, mask=mb)



# =============================================================================
# K9: Homotopy Shortlist Fusion (Build+PathLen, Dual-Eta Static Cuboid, Score)
# =============================================================================
@_jit_or_stub
def _k9_shortlist_build_cand_kernel(
    qs_ptr,       # [D]
    ik_g_ptr,     # [G, D]
    gidx_ptr,     # [B] int64
    t_sched_ptr,  # [B, H, D]
    r_alpha_ptr,  # [B, 1, 1] or [B]
    rbell_ptr,    # [1, H, 1] or [H]
    qret_ptr,     # [D]
    sin1_ptr,     # [H]
    w1_ptr,       # [B, D]
    sin2_ptr,     # [H]
    w2_ptr,       # [B, D]
    qmin_ptr,     # [D]
    qmax_ptr,     # [D]
    out_q_ptr,    # [B, H, D]
    out_plen_ptr, # [B]
    H: tl.constexpr, D: tl.constexpr, TILE_H: tl.constexpr, TILE_D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.arange(0, TILE_H)
    d = tl.arange(0, TILE_D)
    mh = h < H
    md = d < D
    m2 = mh[:, None] & md[None, :]

    gi = tl.load(gidx_ptr + b).to(tl.int32)
    qs = tl.load(qs_ptr + d, mask=md, other=0.0)
    qg = tl.load(ik_g_ptr + gi * D + d, mask=md, other=0.0)
    qret = tl.load(qret_ptr + d, mask=md, other=0.0)
    qlo = tl.load(qmin_ptr + d, mask=md, other=-10.0) + 1.0e-4
    qhi = tl.load(qmax_ptr + d, mask=md, other=10.0) - 1.0e-4
    w1 = tl.load(w1_ptr + b * D + d, mask=md, other=0.0)
    w2 = tl.load(w2_ptr + b * D + d, mask=md, other=0.0)
    ra = tl.load(r_alpha_ptr + b)

    rb = tl.load(rbell_ptr + h, mask=mh, other=0.0)
    s1 = tl.load(sin1_ptr + h, mask=mh, other=0.0)
    s2 = tl.load(sin2_ptr + h, mask=mh, other=0.0)

    off = (b * H + h[:, None]) * D + d[None, :]
    ts = tl.load(t_sched_ptr + off, mask=m2, other=0.0)
    q_lin = qs[None, :] + ts * (qg[None, :] - qs[None, :])
    q_base = q_lin + (ra * rb[:, None]) * (qret[None, :] - q_lin)
    q_c = q_base + s1[:, None] * w1[None, :] + s2[:, None] * w2[None, :]
    q_c = tl.minimum(tl.maximum(q_c, qlo[None, :]), qhi[None, :])
    q_c = tl.where(h[:, None] == 0, qs[None, :], q_c)
    q_c = tl.where(h[:, None] == (H - 1), qg[None, :], q_c)
    tl.store(out_q_ptr + off, q_c, mask=m2)

    # Compute exact path_len = sum_{h=0..H-2} sqrt(sum_d (q[h+1]-q[h])^2 + 1e-12)
    mh_n = (h + 1) < H
    m2_n = mh_n[:, None] & md[None, :]
    # Gather next h from q_c via global load? No, shift index in UB via tl.load of shifted off?
    # Better: compute q_next inline or reload from out_q? Even cleaner: tl.gather on reshaped!
    q_flat = tl.reshape(q_c, (TILE_H * TILE_D,))
    hn = tl.minimum(h + 1, H - 1)
    idx_n = tl.reshape(hn[:, None] * TILE_D + d[None, :], (TILE_H * TILE_D,))
    q_next = tl.reshape(tl.gather(q_flat, idx_n, 0), (TILE_H, TILE_D))
    dq = tl.where(m2_n, q_next - q_c, 0.0)
    seg = tl.sqrt(tl.sum(dq * dq, axis=1) + 1.0e-12)
    plen = tl.sum(tl.where(mh_n, seg, 0.0), axis=0)
    tl.store(out_plen_ptr + b, plen)


@_jit_or_stub
def _k9_cuboid_static_dual_eta_sbh_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, env_ptr,
    w1_ptr, eta1_ptr, w2_ptr, eta2_ptr,
    smask_ptr, olayer_ptr,
    out_c1_ptr, out_c2_ptr,
    B, mask_rows,
    H: tl.constexpr, S: tl.constexpr, O: tl.constexpr,
    USE_MASK: tl.constexpr, MASK_SCALAR: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Single-pass Dual-Eta Static Cuboid (computes sc_cost(eta1) & sc_gate(eta2) from 1 shared SDF!)."""
    s_id = tl.program_id(0)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    bh = B * H
    sn = S * bh
    out_off = s_id * bh + n
    mask = n < bh
    b = n // H
    e_raw = tl.load(env_ptr + b, mask=mask, other=0)
    valid_env = e_raw == 0
    rad = tl.load(radii_ptr + s_id)

    if rad < 0.0:
        z = tl.zeros([BLOCK_N], dtype=tl.float32)
        v_out = tl.where(valid_env, z, float("inf"))
        tl.store(out_c1_ptr + out_off, v_out, mask=mask)
        tl.store(out_c2_ptr + out_off, v_out, mask=mask)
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

    w1 = tl.load(w1_ptr); eta1 = tl.load(eta1_ptr)
    w2 = tl.load(w2_ptr); eta2 = tl.load(eta2_ptr)
    se1 = tl.where(eta1 > 1.0e-8, eta1, 1.0e-8)
    se2 = tl.where(eta2 > 1.0e-8, eta2, 1.0e-8)
    inv_2se1 = 0.5 / se1
    inv_2se2 = 0.5 / se2
    adj1 = rad + eta1
    adj2 = rad + eta2
    adj_max = tl.maximum(adj1, adj2)

    sx_lo = tl.min(tl.where(mask, px - adj_max, 1.0e9), axis=0)
    sx_hi = tl.max(tl.where(mask, px + adj_max, -1.0e9), axis=0)
    sy_lo = tl.min(tl.where(mask, py - adj_max, 1.0e9), axis=0)
    sy_hi = tl.max(tl.where(mask, py + adj_max, -1.0e9), axis=0)
    sz_lo = tl.min(tl.where(mask, pz - adj_max, 1.0e9), axis=0)
    sz_hi = tl.max(tl.where(mask, pz + adj_max, -1.0e9), axis=0)

    tot1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    tot2 = tl.zeros([BLOCK_N], dtype=tl.float32)
    nb_live = tl.minimum(tl.maximum(tl.load(count_ptr), 0), O)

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
            dx = tl.abs(lx) - hx
            dy = tl.abs(ly) - hy
            dz = tl.abs(lz) - hz
            ox = tl.maximum(dx, 0.0); oy = tl.maximum(dy, 0.0); oz = tl.maximum(dz, 0.0)
            sd = tl.sqrt(ox * ox + oy * oy + oz * oz) + tl.minimum(tl.maximum(tl.maximum(dx, dy), dz), 0.0)

            d1 = adj1 - sd
            c1 = tl.where(d1 <= 0.0, 0.0, tl.where(d1 < eta1, inv_2se1 * d1 * d1, d1 - 0.5 * eta1))
            d2 = adj2 - sd
            c2 = tl.where(d2 <= 0.0, 0.0, tl.where(d2 < eta2, inv_2se2 * d2 * d2, d2 - 0.5 * eta2))

            active = valid_env
            if USE_MASK and (not MASK_SCALAR):
                active = active & ((smask_v & tl.load(olayer_ptr + box)) != 0)
            tot1 = tot1 + tl.where(active, c1, 0.0)
            tot2 = tot2 + tl.where(active, c2, 0.0)

    tl.store(out_c1_ptr + out_off, tl.where(valid_env, tot1 * w1, float("inf")), mask=mask)
    tl.store(out_c2_ptr + out_off, tl.where(valid_env, tot2 * w2, float("inf")), mask=mask)


@_jit_or_stub
def _k9_sum2_sbh_dim0_kernel(c1_ptr, c2_ptr, o1_ptr, o2_ptr, BH, S: tl.constexpr, TILE_S: tl.constexpr, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    m = (si[:, None] < S) & (n[None, :] < BH)
    off = si[:, None] * BH + n[None, :]
    v1 = tl.load(c1_ptr + off, mask=m, other=0.0)
    v2 = tl.load(c2_ptr + off, mask=m, other=0.0)
    tl.store(o1_ptr + n, tl.sum(v1, axis=0), mask=n < BH)
    tl.store(o2_ptr + n, tl.sum(v2, axis=0), mask=n < BH)


@_jit_or_stub
def _k9_shortlist_score_kernel(
    sc_ptr, scg_ptr, sf_ptr, plen_ptr, out_smg_ptr,
    B: tl.constexpr, H: tl.constexpr, TILE_B: tl.constexpr, TILE_H: tl.constexpr,
    HAS_SF: tl.constexpr,
):
    b = tl.arange(0, TILE_B)
    h = tl.arange(0, TILE_H)
    mb = b < B
    mh = h < H
    m2 = mb[:, None] & mh[None, :]
    off = b[:, None] * H + h[None, :]
    sc = tl.load(sc_ptr + off, mask=m2, other=0.0)
    scg = tl.load(scg_ptr + off, mask=m2, other=0.0)
    if HAS_SF:
        sf = tl.load(sf_ptr + off, mask=m2, other=0.0)
        tot = sc + sf
        gtot = scg + sf
    else:
        tot = sc
        gtot = scg
    max_p = tl.max(tl.where(m2, tot, -1.0e30), axis=1)
    sum_p = tl.sum(tl.where(m2, tot, 0.0), axis=1)
    gmax_p = tl.max(tl.where(m2, gtot, -1.0e30), axis=1)
    plen = tl.load(plen_ptr + b, mask=mb, other=0.0)
    score = max_p * 1000.0 + sum_p * 20.0 + plen * 0.05
    tl.store(out_smg_ptr + 0 * B + b, score, mask=mb)
    tl.store(out_smg_ptr + 1 * B + b, max_p, mask=mb)
    tl.store(out_smg_ptr + 2 * B + b, gmax_p, mask=mb)



# =============================================================================
# K10: Lipschitz Certifier SoA Exact OBB Min-Dist (Zero Sphere-Pack!)
# =============================================================================
@_jit_or_stub
def _k10_exact_obb_min_dist_soa_2d_kernel(
    sph_xyz_ptr, radii_ptr, pack_ptr, count_ptr, out_sb_ptr,
    B_TOT, S_TOT: tl.constexpr, O_MAX: tl.constexpr, BN: tl.constexpr,
):
    s_id = tl.program_id(0)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = n < B_TOT
    sb = S_TOT * B_TOT
    off = s_id * B_TOT + n
    rad = tl.load(radii_ptr + s_id)
    if rad <= 0.0:
        tl.store(out_sb_ptr + off, tl.full([BN], 1.0e6, dtype=tl.float32), mask=mask)
        return
    px = tl.load(sph_xyz_ptr + 0 * sb + off, mask=mask, other=0.0)
    py = tl.load(sph_xyz_ptr + 1 * sb + off, mask=mask, other=0.0)
    pz = tl.load(sph_xyz_ptr + 2 * sb + off, mask=mask, other=0.0)
    nb_live = tl.minimum(tl.maximum(tl.load(count_ptr), 0), O_MAX)
    min_d = tl.full([BN], 1.0e6, dtype=tl.float32)
    for box in range(0, nb_live):
        b_off = box * 24
        if tl.load(pack_ptr + b_off + 15) > 0.5:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)
            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz
            dx = tl.abs(lx) - hx; dy = tl.abs(ly) - hy; dz = tl.abs(lz) - hz
            ox = tl.maximum(dx, 0.0); oy = tl.maximum(dy, 0.0); oz = tl.maximum(dz, 0.0)
            d = tl.sqrt(ox * ox + oy * oy + oz * oz) + tl.minimum(tl.maximum(tl.maximum(dx, dy), dz), 0.0) - rad
            min_d = tl.minimum(min_d, d)
    tl.store(out_sb_ptr + off, min_d, mask=mask)


@_jit_or_stub
def _k10_min_sb_dim0_kernel(in_sb_ptr, out_b_ptr, B_TOT, S: tl.constexpr, TILE_S: tl.constexpr, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    m = (si[:, None] < S) & (n[None, :] < B_TOT)
    v = tl.load(in_sb_ptr + si[:, None] * B_TOT + n[None, :], mask=m, other=1.0e6)
    tl.store(out_b_ptr + n, tl.min(v, axis=0), mask=n < B_TOT)


# =============================================================================
# OPT 27: 0.000e+00 Bit-Exact 3-Stage AABB-Pruned K8 Self-Collision Certifier
# =============================================================================
@_jit_or_stub
def _k8_aabb_seed_bmask_kernel(
    sph_xyz_ptr,    # [3, S, B] float32 direct from FK!
    ids_ptr,        # [G16_T] int32
    valid_s_ptr,    # [G16_T] uint8
    gp_meta_ptr,    # [N_GP] int32: (gp<<12)|(ga<<6)|gb
    gp_max_rs_ptr,  # [N_GP] float32
    gp_rsum_ptr,    # [N_GP, 256] float32
    packed_ptr,     # [B, 3, G16] float32
    bmask_ptr,      # [B_AL, NW_AL] int32
    hit_cnt_ptr,    # [B_AL] int32
    ub_seed_ptr,    # [B] float32
    B_TOT,
    S_TOT: tl.constexpr,
    TILE_S: tl.constexpr,
    G_TILE: tl.constexpr,
    G16: tl.constexpr,
    G16_T: tl.constexpr,
    P: tl.constexpr,
    P_MAIN: tl.constexpr,
    TAIL_BLK: tl.constexpr,
    NW: tl.constexpr,
    NW_AL: tl.constexpr,
    BN: tl.constexpr,
    BLOCK: tl.constexpr,
    SEQ_AXIS: tl.constexpr,
):
    b0 = tl.program_id(0) * BN
    st = b0 + tl.arange(0, BN)
    mst = st < B_TOT
    si = tl.arange(0, TILE_S)
    ms = si < S_TOT
    m_sn = ms[:, None] & mst[None, :]
    sb = S_TOT * B_TOT

    idx = tl.arange(0, G16_T)
    m_g16 = idx < G16
    sid = tl.load(ids_ptr + idx)
    vs = tl.load(valid_s_ptr + idx) != 0
    v2 = vs[None, :]

    k_s = tl.arange(0, BN)[:, None] * TILE_S
    gather_idx = tl.reshape(k_s + sid[None, :], (BN * G16_T,))
    dst_m = mst[:, None] & m_g16[None, :]
    dst_base = st[:, None] * (3 * G16) + idx[None, :]

    if SEQ_AXIS:
        x_sn = tl.load(sph_xyz_ptr + 0 * sb + si[:, None] * B_TOT + st[None, :], mask=m_sn, other=0.0)
        px = tl.reshape(tl.gather(tl.reshape(tl.trans(x_sn), (BN * TILE_S,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)
        xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        y_sn = tl.load(sph_xyz_ptr + 1 * sb + si[:, None] * B_TOT + st[None, :], mask=m_sn, other=0.0)
        py = tl.reshape(tl.gather(tl.reshape(tl.trans(y_sn), (BN * TILE_S,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)
        yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        z_sn = tl.load(sph_xyz_ptr + 2 * sb + si[:, None] * B_TOT + st[None, :], mask=m_sn, other=0.0)
        pz = tl.reshape(tl.gather(tl.reshape(tl.trans(z_sn), (BN * TILE_S,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)
        zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
    else:
        x_sn = tl.load(sph_xyz_ptr + 0 * sb + si[:, None] * B_TOT + st[None, :], mask=m_sn, other=0.0)
        px = tl.reshape(tl.gather(tl.reshape(tl.trans(x_sn), (BN * TILE_S,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)

        y_sn = tl.load(sph_xyz_ptr + 1 * sb + si[:, None] * B_TOT + st[None, :], mask=m_sn, other=0.0)
        py = tl.reshape(tl.gather(tl.reshape(tl.trans(y_sn), (BN * TILE_S,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)

        z_sn = tl.load(sph_xyz_ptr + 2 * sb + si[:, None] * B_TOT + st[None, :], mask=m_sn, other=0.0)
        pz = tl.reshape(tl.gather(tl.reshape(tl.trans(z_sn), (BN * TILE_S,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)

        xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

    k_g = tl.arange(0, BN)[:, None] * G_TILE
    best_lb = tl.full([BN], 1.0e9, dtype=tl.float32)
    best_pm = tl.zeros([BN], dtype=tl.int32)
    for base in range(0, P_MAIN, BLOCK):
        p = base + tl.arange(0, BLOCK)
        pm = tl.load(gp_meta_ptr + p)
        mrs = tl.load(gp_max_rs_ptr + p)
        ga = (pm >> 6) & 63
        gb = pm & 63
        ia = tl.reshape(k_g + ga[None, :], (BN * BLOCK,))
        ib = tl.reshape(k_g + gb[None, :], (BN * BLOCK,))
        dx = tl.maximum(0.0, tl.maximum(tl.gather(xl, ia, 0) - tl.gather(xh, ib, 0), tl.gather(xl, ib, 0) - tl.gather(xh, ia, 0)))
        dy = tl.maximum(0.0, tl.maximum(tl.gather(yl, ia, 0) - tl.gather(yh, ib, 0), tl.gather(yl, ib, 0) - tl.gather(yh, ia, 0)))
        dz = tl.maximum(0.0, tl.maximum(tl.gather(zl, ia, 0) - tl.gather(zh, ib, 0), tl.gather(zl, ib, 0) - tl.gather(zh, ia, 0)))
        lb = tl.reshape(tl.sqrt(dx * dx + dy * dy + dz * dz), (BN, BLOCK)) - mrs[None, :]
        blk_min = tl.min(lb, axis=1)
        blk_pm = tl.min(tl.where(lb == blk_min[:, None], pm[None, :], 2147483647), axis=1)
        upd = blk_min < best_lb
        best_lb = tl.where(upd, blk_min, best_lb)
        best_pm = tl.where(upd, blk_pm, best_pm)

    if TAIL_BLK > 0:
        pt = P_MAIN + tl.arange(0, TAIL_BLK)
        mpt = pt < P
        pmt = tl.load(gp_meta_ptr + pt, mask=mpt, other=0)
        mrst = tl.load(gp_max_rs_ptr + pt, mask=mpt, other=-1.0e9)
        gat = (pmt >> 6) & 63
        gbt = pmt & 63
        iat = tl.reshape(k_g + gat[None, :], (BN * TAIL_BLK,))
        ibt = tl.reshape(k_g + gbt[None, :], (BN * TAIL_BLK,))
        dxt = tl.maximum(0.0, tl.maximum(tl.gather(xl, iat, 0) - tl.gather(xh, ibt, 0), tl.gather(xl, ibt, 0) - tl.gather(xh, iat, 0)))
        dyt = tl.maximum(0.0, tl.maximum(tl.gather(yl, iat, 0) - tl.gather(yh, ibt, 0), tl.gather(yl, ibt, 0) - tl.gather(yh, iat, 0)))
        dzt = tl.maximum(0.0, tl.maximum(tl.gather(zl, iat, 0) - tl.gather(zh, ibt, 0), tl.gather(zl, ibt, 0) - tl.gather(zh, iat, 0)))
        lbt = tl.where(mpt[None, :], tl.reshape(tl.sqrt(dxt * dxt + dyt * dyt + dzt * dzt), (BN, TAIL_BLK)) - mrst[None, :], 1.0e9)
        blk_min = tl.min(lbt, axis=1)
        blk_pm = tl.min(tl.where(lbt == blk_min[:, None], pmt[None, :], 2147483647), axis=1)
        upd = blk_min < best_lb
        best_lb = tl.where(upd, blk_min, best_lb)
        best_pm = tl.where(upd, blk_pm, best_pm)

    seed_gp = best_pm >> 12
    seed_ga = (best_pm >> 6) & 63
    seed_gb = best_pm & 63
    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    base_st = st[:, None] * (3 * G16)
    ia_s = seed_ga[:, None] * 16 + li[None, :]
    ib_s = seed_gb[:, None] * 16 + li[None, :]
    ax = tl.load(packed_ptr + base_st + 0 * G16 + ia_s, mask=mst[:, None], other=0.0)
    ay = tl.load(packed_ptr + base_st + 1 * G16 + ia_s, mask=mst[:, None], other=0.0)
    az = tl.load(packed_ptr + base_st + 2 * G16 + ia_s, mask=mst[:, None], other=0.0)
    bx = tl.load(packed_ptr + base_st + 0 * G16 + ib_s, mask=mst[:, None], other=0.0)
    by = tl.load(packed_ptr + base_st + 1 * G16 + ib_s, mask=mst[:, None], other=0.0)
    bz = tl.load(packed_ptr + base_st + 2 * G16 + ib_s, mask=mst[:, None], other=0.0)
    ddx = ax[:, :, None] - bx[:, None, :]
    ddy = ay[:, :, None] - by[:, None, :]
    ddz = az[:, :, None] - bz[:, None, :]
    rs_s = tl.load(gp_rsum_ptr + seed_gp[:, None, None] * 256 + li[None, :, None] * 16 + lj[None, None, :], mask=mst[:, None, None], other=-1.0e9)
    d_s = tl.reshape(tl.where(rs_s > -1.0e8, tl.sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - rs_s, 1.0e6), (BN, 256))
    ub_seed = tl.min(d_s, axis=1)
    tl.store(ub_seed_ptr + st, ub_seed, mask=mst)

    ub_thr = ub_seed + 1.0e-5
    bit32 = (1 << tl.arange(0, 32)).to(tl.int32)
    W_PER_BLK: tl.constexpr = BLOCK // 32
    wi_blk = tl.arange(0, W_PER_BLK)
    cnt_acc = tl.zeros([BN], dtype=tl.int32)

    for base in range(0, P_MAIN, BLOCK):
        p = base + tl.arange(0, BLOCK)
        pm = tl.load(gp_meta_ptr + p)
        mrs = tl.load(gp_max_rs_ptr + p)
        ga = (pm >> 6) & 63
        gb = pm & 63
        ia = tl.reshape(k_g + ga[None, :], (BN * BLOCK,))
        ib = tl.reshape(k_g + gb[None, :], (BN * BLOCK,))
        dx = tl.maximum(0.0, tl.maximum(tl.gather(xl, ia, 0) - tl.gather(xh, ib, 0), tl.gather(xl, ib, 0) - tl.gather(xh, ia, 0)))
        dy = tl.maximum(0.0, tl.maximum(tl.gather(yl, ia, 0) - tl.gather(yh, ib, 0), tl.gather(yl, ib, 0) - tl.gather(yh, ia, 0)))
        dz = tl.maximum(0.0, tl.maximum(tl.gather(zl, ia, 0) - tl.gather(zh, ib, 0), tl.gather(zl, ib, 0) - tl.gather(zh, ia, 0)))
        lb = tl.reshape(tl.sqrt(dx * dx + dy * dy + dz * dz), (BN, BLOCK)) - mrs[None, :]
        hit = (lb <= ub_thr[:, None]) & (p[None, :] != seed_gp[:, None])
        cnt_acc = cnt_acc + tl.sum(hit.to(tl.int32), axis=1)
        words = tl.sum(tl.where(tl.reshape(hit, (BN, W_PER_BLK, 32)), bit32[None, None, :], 0), axis=2)
        tl.store(bmask_ptr + st[:, None] * NW_AL + (base // 32) + wi_blk[None, :], words, mask=mst[:, None])

    if TAIL_BLK > 0:
        pt = P_MAIN + tl.arange(0, TAIL_BLK)
        mpt = pt < P
        pmt = tl.load(gp_meta_ptr + pt, mask=mpt, other=0)
        mrst = tl.load(gp_max_rs_ptr + pt, mask=mpt, other=-1.0e9)
        gat = (pmt >> 6) & 63
        gbt = pmt & 63
        iat = tl.reshape(k_g + gat[None, :], (BN * TAIL_BLK,))
        ibt = tl.reshape(k_g + gbt[None, :], (BN * TAIL_BLK,))
        dxt = tl.maximum(0.0, tl.maximum(tl.gather(xl, iat, 0) - tl.gather(xh, ibt, 0), tl.gather(xl, ibt, 0) - tl.gather(xh, iat, 0)))
        dyt = tl.maximum(0.0, tl.maximum(tl.gather(yl, iat, 0) - tl.gather(yh, ibt, 0), tl.gather(yl, ibt, 0) - tl.gather(yh, iat, 0)))
        dzt = tl.maximum(0.0, tl.maximum(tl.gather(zl, iat, 0) - tl.gather(zh, ibt, 0), tl.gather(zl, ibt, 0) - tl.gather(zh, iat, 0)))
        lbt = tl.reshape(tl.sqrt(dxt * dxt + dyt * dyt + dzt * dzt), (BN, TAIL_BLK)) - mrst[None, :]
        hitt = mpt[None, :] & (lbt <= ub_thr[:, None]) & (pt[None, :] != seed_gp[:, None])
        cnt_acc = cnt_acc + tl.sum(hitt.to(tl.int32), axis=1)
        W_TAIL: tl.constexpr = TAIL_BLK // 32
        wi_t = tl.arange(0, W_TAIL)
        t_words = tl.sum(tl.where(tl.reshape(hitt, (BN, W_TAIL, 32)), bit32[None, None, :], 0), axis=2)
        w_idx = (P_MAIN // 32) + wi_t
        tl.store(bmask_ptr + st[:, None] * NW_AL + w_idx[None, :], t_words, mask=mst[:, None] & (w_idx[None, :] < NW))

    tl.store(hit_cnt_ptr + st, cnt_acc, mask=mst)


@_jit_or_stub
def _k8_aabb_narrow_kernel(
    packed_ptr,     # [B, 3, G16]
    act_meta_ptr,   # [B_AL, K_MAX]
    hit_cnt_ptr,    # [B_AL]
    bmask_ptr,      # [B_AL, NW_AL]
    ub_seed_ptr,    # [B]
    gp_ga_ptr,      # [N_GP]
    gp_gb_ptr,      # [N_GP]
    gp_rsum_ptr,    # [N_GP, 256]
    out_ptr,        # [B]
    B_TOT,
    G16: tl.constexpr,
    G16_T: tl.constexpr,
    N_GP: tl.constexpr,
    NW_AL: tl.constexpr,
    K_MAX: tl.constexpr,
    K_CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    gi = tl.arange(0, G16_T)
    mg = gi < G16
    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    kc = tl.arange(0, K_CHUNK)
    K16: tl.constexpr = K_CHUNK * 16
    TOT: tl.constexpr = K_CHUNK * 256

    for st in range(pid, B_TOT, n_progs):
        min_d = tl.load(ub_seed_ptr + st)
        cnt = tl.load(hit_cnt_ptr + st)
        if cnt > 0:
            base = st * (3 * G16)
            sx = tl.load(packed_ptr + base + 0 * G16 + gi, mask=mg, other=0.0)
            sy = tl.load(packed_ptr + base + 1 * G16 + gi, mask=mg, other=0.0)
            sz = tl.load(packed_ptr + base + 2 * G16 + gi, mask=mg, other=0.0)
            if cnt <= K_MAX:
                base_m = st * K_MAX
                m0 = 0
                while m0 < cnt:
                    mk = (m0 + kc) < cnt
                    mv = tl.load(act_meta_ptr + base_m + m0 + kc, mask=mk, other=0)
                    gp_v = mv >> 12; ga_v = (mv >> 6) & 63; gb_v = mv & 63
                    ia = tl.reshape(ga_v[:, None] * 16 + li[None, :], (K16,))
                    ib = tl.reshape(gb_v[:, None] * 16 + li[None, :], (K16,))
                    ax = tl.reshape(tl.gather(sx, ia, 0), (K_CHUNK, 16))
                    ay = tl.reshape(tl.gather(sy, ia, 0), (K_CHUNK, 16))
                    az = tl.reshape(tl.gather(sz, ia, 0), (K_CHUNK, 16))
                    bx = tl.reshape(tl.gather(sx, ib, 0), (K_CHUNK, 16))
                    by = tl.reshape(tl.gather(sy, ib, 0), (K_CHUNK, 16))
                    bz = tl.reshape(tl.gather(sz, ib, 0), (K_CHUNK, 16))
                    ddx = ax[:, :, None] - bx[:, None, :]
                    ddy = ay[:, :, None] - by[:, None, :]
                    ddz = az[:, :, None] - bz[:, None, :]
                    rs = tl.load(gp_rsum_ptr + gp_v[:, None, None] * 256 + li[None, :, None] * 16 + lj[None, None, :], mask=mk[:, None, None], other=-1.0e9)
                    d = tl.where(mk[:, None, None] & (rs > -1.0e8), tl.sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - rs, 1.0e6)
                    min_d = tl.minimum(min_d, tl.min(tl.reshape(d, (TOT,)), axis=0))
                    m0 += K_CHUNK
            else:
                for gp0 in range(0, N_GP):
                    wval = tl.load(bmask_ptr + st * NW_AL + (gp0 >> 5))
                    if ((wval >> (gp0 & 31)) & 1) != 0:
                        ga0 = tl.load(gp_ga_ptr + gp0); gb0 = tl.load(gp_gb_ptr + gp0)
                        ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                        ax = tl.gather(sx, ia0, 0); ay = tl.gather(sy, ia0, 0); az = tl.gather(sz, ia0, 0)
                        bx = tl.gather(sx, ib0, 0); by = tl.gather(sy, ib0, 0); bz = tl.gather(sz, ib0, 0)
                        ddx = ax[:, None] - bx[None, :]; ddy = ay[:, None] - by[None, :]; ddz = az[:, None] - bz[None, :]
                        rs = tl.load(gp_rsum_ptr + gp0 * 256 + li[:, None] * 16 + lj[None, :])
                        d = tl.where(rs > -1.0e8, tl.sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - rs, 1.0e6)
                        min_d = tl.minimum(min_d, tl.min(tl.reshape(d, (256,)), axis=0))
        tl.store(out_ptr + st, min_d)
