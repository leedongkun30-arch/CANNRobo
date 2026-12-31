"""100% Bit-Exact Direct-SoA H4 Self-Collision Pack+Overlap (eliminates _sbh3_to_n3s_kernel)."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace
import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CANN-only containers without triton
    triton = SimpleNamespace(
        jit=lambda fn: fn,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length() if int(n) > 1 else 1,
    )
    tl = None


@triton.jit
def _h4_precompute_rad_kernel(
    radii_ptr, padding_ptr, ids_ptr, rad_out_ptr,
    S: tl.constexpr, S_TILE: tl.constexpr, G: tl.constexpr, G_TILE: tl.constexpr,
):
    s = tl.arange(0, S_TILE)
    idx = tl.arange(0, G_TILE * 16)
    sid = tl.load(ids_ptr + idx)
    r = tl.load(radii_ptr + s, mask=s < S, other=0.0) + tl.load(padding_ptr + s, mask=s < S, other=0.0)
    gr = tl.gather(tl.where(s < S, r, -1.0), sid, 0)
    tl.store(rad_out_ptr + idx, gr, mask=idx < G * 16)


@triton.jit
def _h4_pack_overlap_from_sbh_kernel(
    xyz_sbh_ptr,      # [3, S, N] float32 (direct from FK SoA!)
    rad_g16_ptr,      # [G_TILE * 16] float32 (precomputed!)
    ids_ptr,          # [G_TILE * 16] int32
    pair_groups_ptr,  # [P] int32
    packed_ptr,       # [N, 3, G * 16] float32
    flags_ptr,        # [N, P] float16
    N,
    S: tl.constexpr,
    S_TILE: tl.constexpr,
    G: tl.constexpr,
    G_TILE: tl.constexpr,
    G16: tl.constexpr,
    G16_T: tl.constexpr,
    P: tl.constexpr,
    BN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    st0 = tl.program_id(0) * BN
    st = st0 + tl.arange(0, BN)
    mst = st < N
    s = tl.arange(0, S_TILE)
    ms = s < S
    m_sn = ms[:, None] & mst[None, :]

    idx = tl.arange(0, G16_T)
    m_g16 = idx < G16
    sid = tl.load(ids_ptr + idx)
    gr = tl.load(rad_g16_ptr + idx, mask=m_g16, other=-1.0)
    valid_g = gr >= 0.0

    sn_stride = S * N
    # Coalesced [S_TILE, BN] load -> transpose [BN, S_TILE] -> gather [BN, G_TILE*16]
    k_s = tl.arange(0, BN)[:, None] * S_TILE
    gather_idx = tl.reshape(k_s + sid[None, :], (BN * G16_T,))
    dst_m = mst[:, None] & m_g16[None, :]
    dst_base = st[:, None] * (3 * G16) + idx[None, :]

    x_sn = tl.load(xyz_sbh_ptr + 0 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
    x_ns = tl.reshape(tl.trans(x_sn), (BN * S_TILE,))
    px = tl.reshape(tl.gather(x_ns, gather_idx, 0), (BN, G16_T))
    tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)

    y_sn = tl.load(xyz_sbh_ptr + 1 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
    y_ns = tl.reshape(tl.trans(y_sn), (BN * S_TILE,))
    py = tl.reshape(tl.gather(y_ns, gather_idx, 0), (BN, G16_T))
    tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)

    z_sn = tl.load(xyz_sbh_ptr + 2 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
    z_ns = tl.reshape(tl.trans(z_sn), (BN * S_TILE,))
    pz = tl.reshape(tl.gather(z_ns, gather_idx, 0), (BN, G16_T))
    tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)

    # Group AABB bounds: [BN, G_TILE]
    v2 = valid_g[None, :]
    gr2 = gr[None, :]
    xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
    xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
    yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
    yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
    zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
    zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

    k_g = tl.arange(0, BN)[:, None] * G_TILE
    for base in range(0, P, BLOCK):
        p = base + tl.arange(0, BLOCK)
        mp = p < P
        ab = tl.load(pair_groups_ptr + p, mask=mp, other=0)
        ga = ab >> 16
        gb = ab & 65535
        ia = tl.reshape(k_g + ga[None, :], (BN * BLOCK,))
        ib = tl.reshape(k_g + gb[None, :], (BN * BLOCK,))
        ox = (tl.gather(xh, ia, 0) >= tl.gather(xl, ib, 0)) & (tl.gather(xl, ia, 0) <= tl.gather(xh, ib, 0))
        oy = (tl.gather(yh, ia, 0) >= tl.gather(yl, ib, 0)) & (tl.gather(yl, ia, 0) <= tl.gather(yh, ib, 0))
        oz = (tl.gather(zh, ia, 0) >= tl.gather(zl, ib, 0)) & (tl.gather(zl, ia, 0) <= tl.gather(zh, ib, 0))
        hit = tl.reshape((ox & oy & oz).to(tl.float16), (BN, BLOCK))
        tl.store(flags_ptr + st[:, None] * P + p[None, :], hit, mask=mst[:, None] & mp[None, :])


@triton.jit
def _h4_p56_tail_kernel(
    xyz_sbh_ptr, rad_g16_ptr, ids_ptr, pair_groups_ptr, packed_ptr, flags_ptr,
    N, S: tl.constexpr, S_TILE: tl.constexpr, G: tl.constexpr, G_TILE: tl.constexpr,
    G16: tl.constexpr, G16_T: tl.constexpr, P: tl.constexpr,
    P_MAIN: tl.constexpr, TAIL_BLK: tl.constexpr,
    BN: tl.constexpr, BLOCK: tl.constexpr,
):
    """Persistent 56-core tail-split Direct-SoA H4 pack+overlap (eliminates wasted partial P iterations)."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(N, BN)
    s = tl.arange(0, S_TILE)
    ms = s < S
    idx = tl.arange(0, G16_T)
    m_g16 = idx < G16
    sid = tl.load(ids_ptr + idx)
    gr = tl.load(rad_g16_ptr + idx, mask=m_g16, other=-1.0)
    valid_g = gr >= 0.0
    v2 = valid_g[None, :]
    gr2 = gr[None, :]
    sn_stride = S * N
    k_s = tl.arange(0, BN)[:, None] * S_TILE
    gather_idx = tl.reshape(k_s + sid[None, :], (BN * G16_T,))
    k_g = tl.arange(0, BN)[:, None] * G_TILE

    for tile_i in range(pid, n_tiles, n_progs):
        st = tile_i * BN + tl.arange(0, BN)
        mst = st < N
        m_sn = ms[:, None] & mst[None, :]
        dst_m = mst[:, None] & m_g16[None, :]
        dst_base = st[:, None] * (3 * G16) + idx[None, :]

        x_sn = tl.load(xyz_sbh_ptr + 0 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
        px = tl.reshape(tl.gather(tl.reshape(tl.trans(x_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)

        y_sn = tl.load(xyz_sbh_ptr + 1 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
        py = tl.reshape(tl.gather(tl.reshape(tl.trans(y_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)

        z_sn = tl.load(xyz_sbh_ptr + 2 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
        pz = tl.reshape(tl.gather(tl.reshape(tl.trans(z_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)

        xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        for base in range(0, P_MAIN, BLOCK):
            p = base + tl.arange(0, BLOCK)
            ab = tl.load(pair_groups_ptr + p)
            ga = ab >> 16
            gb = ab & 65535
            ia = tl.reshape(k_g + ga[None, :], (BN * BLOCK,))
            ib = tl.reshape(k_g + gb[None, :], (BN * BLOCK,))
            ox = (tl.gather(xh, ia, 0) >= tl.gather(xl, ib, 0)) & (tl.gather(xl, ia, 0) <= tl.gather(xh, ib, 0))
            oy = (tl.gather(yh, ia, 0) >= tl.gather(yl, ib, 0)) & (tl.gather(yl, ia, 0) <= tl.gather(yh, ib, 0))
            oz = (tl.gather(zh, ia, 0) >= tl.gather(zl, ib, 0)) & (tl.gather(zl, ia, 0) <= tl.gather(zh, ib, 0))
            hit = tl.reshape((ox & oy & oz).to(tl.float16), (BN, BLOCK))
            tl.store(flags_ptr + st[:, None] * P + p[None, :], hit, mask=mst[:, None])

        if TAIL_BLK > 0:
            pt = P_MAIN + tl.arange(0, TAIL_BLK)
            mpt = pt < P
            abt = tl.load(pair_groups_ptr + pt, mask=mpt, other=0)
            gat = abt >> 16
            gbt = abt & 65535
            iat = tl.reshape(k_g + gat[None, :], (BN * TAIL_BLK,))
            ibt = tl.reshape(k_g + gbt[None, :], (BN * TAIL_BLK,))
            oxt = (tl.gather(xh, iat, 0) >= tl.gather(xl, ibt, 0)) & (tl.gather(xl, iat, 0) <= tl.gather(xh, ibt, 0))
            oyt = (tl.gather(yh, iat, 0) >= tl.gather(yl, ibt, 0)) & (tl.gather(yl, iat, 0) <= tl.gather(yh, ibt, 0))
            ozt = (tl.gather(zh, iat, 0) >= tl.gather(zl, ibt, 0)) & (tl.gather(zl, iat, 0) <= tl.gather(zh, ibt, 0))
            hitt = tl.reshape((oxt & oyt & ozt).to(tl.float16), (BN, TAIL_BLK))
            tl.store(flags_ptr + st[:, None] * P + pt[None, :], hitt, mask=mst[:, None] & mpt[None, :])


@triton.jit
def _h4_p56_seqaxis_kernel(
    xyz_sbh_ptr, rad_g16_ptr, ids_ptr, pair_groups_ptr, packed_ptr, flags_ptr,
    N, S: tl.constexpr, S_TILE: tl.constexpr, G: tl.constexpr, G_TILE: tl.constexpr,
    G16: tl.constexpr, G16_T: tl.constexpr, P: tl.constexpr,
    P_MAIN: tl.constexpr, TAIL_BLK: tl.constexpr,
    BN: tl.constexpr, BLOCK: tl.constexpr,
):
    """Low-UB sequential-axis persistent 56-core H4 for large S (e.g. G1-49 S=674, S_TILE=1024, P=1418)."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(N, BN)
    s = tl.arange(0, S_TILE)
    ms = s < S
    idx = tl.arange(0, G16_T)
    m_g16 = idx < G16
    sid = tl.load(ids_ptr + idx)
    gr = tl.load(rad_g16_ptr + idx, mask=m_g16, other=-1.0)
    valid_g = gr >= 0.0
    v2 = valid_g[None, :]
    gr2 = gr[None, :]
    sn_stride = S * N
    k_s = tl.arange(0, BN)[:, None] * S_TILE
    gather_idx = tl.reshape(k_s + sid[None, :], (BN * G16_T,))
    k_g = tl.arange(0, BN)[:, None] * G_TILE

    for tile_i in range(pid, n_tiles, n_progs):
        st = tile_i * BN + tl.arange(0, BN)
        mst = st < N
        m_sn = ms[:, None] & mst[None, :]
        dst_m = mst[:, None] & m_g16[None, :]
        dst_base = st[:, None] * (3 * G16) + idx[None, :]

        x_sn = tl.load(xyz_sbh_ptr + 0 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
        px = tl.reshape(tl.gather(tl.reshape(tl.trans(x_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)
        xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        y_sn = tl.load(xyz_sbh_ptr + 1 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
        py = tl.reshape(tl.gather(tl.reshape(tl.trans(y_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)
        yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        z_sn = tl.load(xyz_sbh_ptr + 2 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
        pz = tl.reshape(tl.gather(tl.reshape(tl.trans(z_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
        tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)
        zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        for base in range(0, P_MAIN, BLOCK):
            p = base + tl.arange(0, BLOCK)
            ab = tl.load(pair_groups_ptr + p)
            ga = ab >> 16
            gb = ab & 65535
            ia = tl.reshape(k_g + ga[None, :], (BN * BLOCK,))
            ib = tl.reshape(k_g + gb[None, :], (BN * BLOCK,))
            ox = (tl.gather(xh, ia, 0) >= tl.gather(xl, ib, 0)) & (tl.gather(xl, ia, 0) <= tl.gather(xh, ib, 0))
            oy = (tl.gather(yh, ia, 0) >= tl.gather(yl, ib, 0)) & (tl.gather(yl, ia, 0) <= tl.gather(yh, ib, 0))
            oz = (tl.gather(zh, ia, 0) >= tl.gather(zl, ib, 0)) & (tl.gather(zl, ia, 0) <= tl.gather(zh, ib, 0))
            hit = tl.reshape((ox & oy & oz).to(tl.float16), (BN, BLOCK))
            tl.store(flags_ptr + st[:, None] * P + p[None, :], hit, mask=mst[:, None])

        if TAIL_BLK > 0:
            pt = P_MAIN + tl.arange(0, TAIL_BLK)
            mpt = pt < P
            abt = tl.load(pair_groups_ptr + pt, mask=mpt, other=0)
            gat = abt >> 16
            gbt = abt & 65535
            iat = tl.reshape(k_g + gat[None, :], (BN * TAIL_BLK,))
            ibt = tl.reshape(k_g + gbt[None, :], (BN * TAIL_BLK,))
            oxt = (tl.gather(xh, iat, 0) >= tl.gather(xl, ibt, 0)) & (tl.gather(xl, iat, 0) <= tl.gather(xh, ibt, 0))
            oyt = (tl.gather(yh, iat, 0) >= tl.gather(yl, ibt, 0)) & (tl.gather(yl, iat, 0) <= tl.gather(yh, ibt, 0))
            ozt = (tl.gather(zh, iat, 0) >= tl.gather(zl, ibt, 0)) & (tl.gather(zl, iat, 0) <= tl.gather(zh, ibt, 0))
            hitt = tl.reshape((oxt & oyt & ozt).to(tl.float16), (BN, TAIL_BLK))
            tl.store(flags_ptr + st[:, None] * P + pt[None, :], hitt, mask=mst[:, None] & mpt[None, :])


@triton.jit
def _self_s23_ub_lean_persist56_kernel(
    sph_n3g_ptr, rad_g16_ptr, sph_xyz_ptr, topk_val_ptr, topk_gp_ptr, ov_f16_ptr,
    gp_ga_ptr, gp_gb_ptr, gp_pmask_ptr, gp_pid_ptr, pa_all_ptr, pb_all_ptr,
    weight_ptr, out_dist_ptr, hit_ia_ptr, hit_ib_ptr, hit_g_ptr,
    n_states, n_pairs,
    S: tl.constexpr, G: tl.constexpr, TILE_G16: tl.constexpr,
    N_GP: tl.constexpr, TILE_NGP: tl.constexpr,
    K_TOP: tl.constexpr, K_CHUNK: tl.constexpr, FAST_K: tl.constexpr,
    COMPLETE_BIPARTITE: tl.constexpr, COMPUTE_GRAD: tl.constexpr,
):
    """Persistent 56-core 100% bit-exact S23 UB-lean self-collision (hoists rad/ga/gb loads)."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    g16 = G * 16
    gi = tl.arange(0, TILE_G16)
    mg = gi < g16
    sr = tl.load(rad_g16_ptr + gi, mask=mg, other=-1.0)

    gpi = tl.arange(0, TILE_NGP)
    mgp = gpi < N_GP
    ga_all = tl.load(gp_ga_ptr + gpi, mask=mgp, other=0).to(tl.float32)
    gb_all = tl.load(gp_gb_ptr + gpi, mask=mgp, other=0).to(tl.float32)

    ki = tl.arange(0, K_TOP)
    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    kc = tl.arange(0, K_CHUNK)
    K16: tl.constexpr = K_CHUNK * 16
    TOT: tl.constexpr = K_CHUNK * 256
    w_val = tl.load(weight_ptr)

    for st in range(pid, n_states, n_progs):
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
        elif FAST_K > 0 and cnt <= FAST_K:
            base = st * (3 * g16)
            base_tk = st * K_TOP
            best_gain = 0.0
            best_gp = N_GP
            has_tie = 0
            for m_i in range(0, cnt):
                gp0 = tl.load(topk_gp_ptr + base_tk + m_i).to(tl.int32)
                ga0 = tl.load(gp_ga_ptr + gp0); gb0 = tl.load(gp_gb_ptr + gp0)
                ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                ax = tl.load(sph_n3g_ptr + base + 0 * g16 + ia0)
                ay = tl.load(sph_n3g_ptr + base + 1 * g16 + ia0)
                az = tl.load(sph_n3g_ptr + base + 2 * g16 + ia0)
                ar = tl.gather(sr, ia0, 0)
                bx = tl.load(sph_n3g_ptr + base + 0 * g16 + ib0)
                by = tl.load(sph_n3g_ptr + base + 1 * g16 + ib0)
                bz = tl.load(sph_n3g_ptr + base + 2 * g16 + ib0)
                br = tl.gather(sr, ib0, 0)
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
            tl.store(out_dist_ptr + st, 0.5 * w_val * best_gain)
            if COMPUTE_GRAD:
                if best_gain > 0.0:
                    if has_tie == 0:
                        ga0 = tl.load(gp_ga_ptr + best_gp); gb0 = tl.load(gp_gb_ptr + best_gp)
                        ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                        ax = tl.load(sph_n3g_ptr + base + 0 * g16 + ia0)
                        ay = tl.load(sph_n3g_ptr + base + 1 * g16 + ia0)
                        az = tl.load(sph_n3g_ptr + base + 2 * g16 + ia0)
                        ar = tl.gather(sr, ia0, 0)
                        bx = tl.load(sph_n3g_ptr + base + 0 * g16 + ib0)
                        by = tl.load(sph_n3g_ptr + base + 1 * g16 + ib0)
                        bz = tl.load(sph_n3g_ptr + base + 2 * g16 + ib0)
                        br = tl.gather(sr, ib0, 0)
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
                        for m_i in range(0, cnt):
                            gp0 = tl.load(topk_gp_ptr + base_tk + m_i).to(tl.int32)
                            ga0 = tl.load(gp_ga_ptr + gp0); gb0 = tl.load(gp_gb_ptr + gp0)
                            ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                            ax = tl.load(sph_n3g_ptr + base + 0 * g16 + ia0)
                            ay = tl.load(sph_n3g_ptr + base + 1 * g16 + ia0)
                            az = tl.load(sph_n3g_ptr + base + 2 * g16 + ia0)
                            ar = tl.gather(sr, ia0, 0)
                            bx = tl.load(sph_n3g_ptr + base + 0 * g16 + ib0)
                            by = tl.load(sph_n3g_ptr + base + 1 * g16 + ib0)
                            bz = tl.load(sph_n3g_ptr + base + 2 * g16 + ib0)
                            br = tl.gather(sr, ib0, 0)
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
                    tl.store(hit_ia_ptr + st, -1); tl.store(hit_ib_ptr + st, -1)
                    tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
                    tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
                    tl.store(hit_g_ptr + 2 * n_states + st, 0.0)
        else:
            base = st * (3 * g16)
            sx = tl.load(sph_n3g_ptr + base + 0 * g16 + gi, mask=mg, other=0.0)
            sy = tl.load(sph_n3g_ptr + base + 1 * g16 + gi, mask=mg, other=0.0)
            sz = tl.load(sph_n3g_ptr + base + 2 * g16 + gi, mask=mg, other=0.0)
            tk_gp_all = tl.load(topk_gp_ptr + st * K_TOP + ki).to(tl.float32)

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


@triton.jit
def _h4_bmask_p56_kernel(
    xyz_sbh_ptr, rad_g16_ptr, ids_ptr, pair_meta_ptr,
    packed_ptr, bmask_ptr, hit_cnt_ptr,
    N, S: tl.constexpr, S_TILE: tl.constexpr, G: tl.constexpr, G_TILE: tl.constexpr,
    G16: tl.constexpr, G16_T: tl.constexpr, P: tl.constexpr,
    P_MAIN: tl.constexpr, TAIL_BLK: tl.constexpr, NW: tl.constexpr, NW_AL: tl.constexpr,
    BN: tl.constexpr, BLOCK: tl.constexpr, SEQ_AXIS: tl.constexpr,
):
    """100% coalesced Direct-SoA H4 writing compact uint32 bitmask [N_AL, NW_AL] + hit_cnt [N_AL]."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    n_tiles = tl.cdiv(N, BN)
    s = tl.arange(0, S_TILE)
    ms = s < S
    idx = tl.arange(0, G16_T)
    m_g16 = idx < G16
    sid = tl.load(ids_ptr + idx)
    gr = tl.load(rad_g16_ptr + idx, mask=m_g16, other=-1.0)
    valid_g = gr >= 0.0
    v2 = valid_g[None, :]
    gr2 = gr[None, :]
    sn_stride = S * N
    k_s = tl.arange(0, BN)[:, None] * S_TILE
    gather_idx = tl.reshape(k_s + sid[None, :], (BN * G16_T,))
    k_g = tl.arange(0, BN)[:, None] * G_TILE
    bit32 = (1 << tl.arange(0, 32)).to(tl.int32)
    W_PER_BLK: tl.constexpr = BLOCK // 32
    wi_blk = tl.arange(0, W_PER_BLK)

    for tile_i in range(pid, n_tiles, n_progs):
        st = tile_i * BN + tl.arange(0, BN)
        mst = st < N
        m_sn = ms[:, None] & mst[None, :]
        dst_m = mst[:, None] & m_g16[None, :]
        dst_base = st[:, None] * (3 * G16) + idx[None, :]

        if SEQ_AXIS:
            x_sn = tl.load(xyz_sbh_ptr + 0 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
            px = tl.reshape(tl.gather(tl.reshape(tl.trans(x_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
            tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)
            xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

            y_sn = tl.load(xyz_sbh_ptr + 1 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
            py = tl.reshape(tl.gather(tl.reshape(tl.trans(y_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
            tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)
            yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

            z_sn = tl.load(xyz_sbh_ptr + 2 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
            pz = tl.reshape(tl.gather(tl.reshape(tl.trans(z_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
            tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)
            zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
        else:
            x_sn = tl.load(xyz_sbh_ptr + 0 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
            px = tl.reshape(tl.gather(tl.reshape(tl.trans(x_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
            tl.store(packed_ptr + dst_base + 0 * G16, px, mask=dst_m)

            y_sn = tl.load(xyz_sbh_ptr + 1 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
            py = tl.reshape(tl.gather(tl.reshape(tl.trans(y_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
            tl.store(packed_ptr + dst_base + 1 * G16, py, mask=dst_m)

            z_sn = tl.load(xyz_sbh_ptr + 2 * sn_stride + s[:, None] * N + st[None, :], mask=m_sn, other=0.0)
            pz = tl.reshape(tl.gather(tl.reshape(tl.trans(z_sn), (BN * S_TILE,)), gather_idx, 0), (BN, G16_T))
            tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=dst_m)

            xl = tl.reshape(tl.min(tl.reshape(tl.where(v2, px - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            xh = tl.reshape(tl.max(tl.reshape(tl.where(v2, px + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            yl = tl.reshape(tl.min(tl.reshape(tl.where(v2, py - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            yh = tl.reshape(tl.max(tl.reshape(tl.where(v2, py + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            zl = tl.reshape(tl.min(tl.reshape(tl.where(v2, pz - gr2, 1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))
            zh = tl.reshape(tl.max(tl.reshape(tl.where(v2, pz + gr2, -1.0e30), (BN, G_TILE, 16)), axis=2), (BN * G_TILE,))

        cnt_acc = tl.zeros([BN], dtype=tl.int32)
        for base in range(0, P_MAIN, BLOCK):
            p = base + tl.arange(0, BLOCK)
            pm = tl.load(pair_meta_ptr + p)
            ga = (pm >> 6) & 63
            gb = pm & 63
            ia = tl.reshape(k_g + ga[None, :], (BN * BLOCK,))
            ib = tl.reshape(k_g + gb[None, :], (BN * BLOCK,))
            ox = (tl.gather(xh, ia, 0) >= tl.gather(xl, ib, 0)) & (tl.gather(xl, ia, 0) <= tl.gather(xh, ib, 0))
            oy = (tl.gather(yh, ia, 0) >= tl.gather(yl, ib, 0)) & (tl.gather(yl, ia, 0) <= tl.gather(yh, ib, 0))
            oz = (tl.gather(zh, ia, 0) >= tl.gather(zl, ib, 0)) & (tl.gather(zl, ia, 0) <= tl.gather(zh, ib, 0))
            hit = tl.reshape(ox & oy & oz, (BN, BLOCK))
            cnt_acc = cnt_acc + tl.sum(hit.to(tl.int32), axis=1)
            hit_3d = tl.reshape(hit, (BN, W_PER_BLK, 32))
            words = tl.sum(tl.where(hit_3d, bit32[None, None, :], 0), axis=2)
            tl.store(bmask_ptr + st[:, None] * NW_AL + (base // 32) + wi_blk[None, :], words, mask=mst[:, None])

        if TAIL_BLK > 0:
            pt = P_MAIN + tl.arange(0, TAIL_BLK)
            mpt = pt < P
            pmt = tl.load(pair_meta_ptr + pt, mask=mpt, other=0)
            gat = (pmt >> 6) & 63
            gbt = pmt & 63
            iat = tl.reshape(k_g + gat[None, :], (BN * TAIL_BLK,))
            ibt = tl.reshape(k_g + gbt[None, :], (BN * TAIL_BLK,))
            oxt = (tl.gather(xh, iat, 0) >= tl.gather(xl, ibt, 0)) & (tl.gather(xl, iat, 0) <= tl.gather(xh, ibt, 0))
            oyt = (tl.gather(yh, iat, 0) >= tl.gather(yl, ibt, 0)) & (tl.gather(yl, iat, 0) <= tl.gather(yh, ibt, 0))
            ozt = (tl.gather(zh, iat, 0) >= tl.gather(zl, ibt, 0)) & (tl.gather(zl, iat, 0) <= tl.gather(zh, ibt, 0))
            hitt = tl.reshape(oxt & oyt & ozt, (BN, TAIL_BLK)) & mpt[None, :]
            cnt_acc = cnt_acc + tl.sum(hitt.to(tl.int32), axis=1)
            W_TAIL: tl.constexpr = TAIL_BLK // 32
            wi_t = tl.arange(0, W_TAIL)
            hitt_3d = tl.reshape(hitt, (BN, W_TAIL, 32))
            t_words = tl.sum(tl.where(hitt_3d, bit32[None, None, :], 0), axis=2)
            w_idx = (P_MAIN // 32) + wi_t
            tl.store(bmask_ptr + st[:, None] * NW_AL + w_idx[None, :], t_words, mask=mst[:, None] & (w_idx[None, :] < NW))

        tl.store(hit_cnt_ptr + st, cnt_acc, mask=mst)


@triton.jit
def _self_s23_bmask_v2_kernel(
    sph_n3g_ptr, rad_g16_ptr, sph_xyz_ptr,
    active_meta_ptr, hit_cnt_ptr, bmask_ptr,
    gp_ga_ptr, gp_gb_ptr, gp_pmask_ptr, gp_pid_ptr, pa_all_ptr, pb_all_ptr,
    weight_ptr, out_dist_ptr, hit_ia_ptr, hit_ib_ptr, hit_g_ptr,
    n_states, n_pairs,
    S: tl.constexpr, G: tl.constexpr, TILE_G16: tl.constexpr,
    N_GP: tl.constexpr, NW_AL: tl.constexpr, K_MAX: tl.constexpr, K_CHUNK: tl.constexpr,
    USE_K4_FAST: tl.constexpr,
    COMPLETE_BIPARTITE: tl.constexpr, COMPUTE_GRAD: tl.constexpr,
):
    """Bitmask-backed Zero-TopK S23 with hybrid cnt<=4 single-pass (K4) + K_CHUNK=8 main loop + lossless bitmask overflow."""
    pid = tl.program_id(0)
    n_progs = tl.num_programs(0)
    g16 = G * 16
    gi = tl.arange(0, TILE_G16)
    mg = gi < g16
    sr = tl.load(rad_g16_ptr + gi, mask=mg, other=-1.0)

    li = tl.arange(0, 16)
    lj = tl.arange(0, 16)
    kc = tl.arange(0, K_CHUNK)
    k4 = tl.arange(0, 4)
    K16: tl.constexpr = K_CHUNK * 16
    TOT: tl.constexpr = K_CHUNK * 256
    w_val = tl.load(weight_ptr)

    for st in range(pid, n_states, n_progs):
        cnt = tl.load(hit_cnt_ptr + st)
        if cnt == 0:
            tl.store(out_dist_ptr + st, 0.0)
            if COMPUTE_GRAD:
                tl.store(hit_ia_ptr + st, -1)
                tl.store(hit_ib_ptr + st, -1)
                tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
                tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
                tl.store(hit_g_ptr + 2 * n_states + st, 0.0)
        else:
            base = st * (3 * g16)
            sx = tl.load(sph_n3g_ptr + base + 0 * g16 + gi, mask=mg, other=0.0)
            sy = tl.load(sph_n3g_ptr + base + 1 * g16 + gi, mask=mg, other=0.0)
            sz = tl.load(sph_n3g_ptr + base + 2 * g16 + gi, mask=mg, other=0.0)
            best_gain = 0.0
            best_gp = N_GP
            has_tie = 0
            if USE_K4_FAST and cnt <= 4:
                base_m = st * K_MAX
                mk4 = k4 < cnt
                mv4 = tl.load(active_meta_ptr + base_m + k4, mask=mk4, other=0)
                gp4 = mv4 >> 12; ga4 = (mv4 >> 6) & 63; gb4 = mv4 & 63
                ia4 = tl.reshape(ga4[:, None] * 16 + li[None, :], (64,))
                ib4 = tl.reshape(gb4[:, None] * 16 + li[None, :], (64,))
                ax = tl.reshape(tl.gather(sx, ia4, 0), (4, 16))
                ay = tl.reshape(tl.gather(sy, ia4, 0), (4, 16))
                az = tl.reshape(tl.gather(sz, ia4, 0), (4, 16))
                ar = tl.reshape(tl.gather(sr, ia4, 0), (4, 16))
                bx = tl.reshape(tl.gather(sx, ib4, 0), (4, 16))
                by = tl.reshape(tl.gather(sy, ib4, 0), (4, 16))
                bz = tl.reshape(tl.gather(sz, ib4, 0), (4, 16))
                br = tl.reshape(tl.gather(sr, ib4, 0), (4, 16))
                dx = bx[:, None, :] - ax[:, :, None]
                dy = by[:, None, :] - ay[:, :, None]
                dz = bz[:, None, :] - az[:, :, None]
                rs = ar[:, :, None] + br[:, None, :]
                if COMPLETE_BIPARTITE:
                    pm = mk4[:, None, None] & (ar[:, :, None] >= 0.0) & (br[:, None, :] >= 0.0)
                else:
                    pm = (
                        mk4[:, None, None]
                        & (tl.load(gp_pmask_ptr + gp4[:, None, None] * 256 + li[None, :, None] * 16 + lj[None, None, :], mask=mk4[:, None, None], other=0) != 0)
                        & (ar[:, :, None] >= 0.0)
                        & (br[:, None, :] >= 0.0)
                    )
                c = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (4, 256))
                if COMPUTE_GRAD:
                    c_kmax = tl.max(c, axis=1)
                    blk_max = tl.max(c_kmax, axis=0)
                    if blk_max > 0.0:
                        is_eq = c_kmax == blk_max
                        n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                        best_gain = blk_max
                        best_gp = tl.min(tl.where(is_eq, gp4, N_GP), axis=0)
                        has_tie = tl.where(n_eq > 1, 1, 0)
                else:
                    best_gain = tl.max(tl.reshape(c, (1024,)), axis=0)
            elif cnt <= K_MAX:
                base_m = st * K_MAX
                m0 = 0
                while m0 < cnt:
                    mk = (m0 + kc) < cnt
                    mv = tl.load(active_meta_ptr + base_m + m0 + kc, mask=mk, other=0)
                    gp_v = mv >> 12; ga_v = (mv >> 6) & 63; gb_v = mv & 63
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
                    wval = tl.load(bmask_ptr + st * NW_AL + (gp0 >> 5))
                    if ((wval >> (gp0 & 31)) & 1) != 0:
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
                        if cnt <= K_MAX:
                            base_m = st * K_MAX
                            for m_i in range(0, cnt):
                                mv = tl.load(active_meta_ptr + base_m + m_i)
                                gp0 = mv >> 12; ga0 = (mv >> 6) & 63; gb0 = mv & 63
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
                                wval = tl.load(bmask_ptr + st * NW_AL + (gp0 >> 5))
                                if ((wval >> (gp0 & 31)) & 1) != 0:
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
                    tl.store(hit_ia_ptr + st, -1); tl.store(hit_ib_ptr + st, -1)
                    tl.store(hit_g_ptr + 0 * n_states + st, 0.0)
                    tl.store(hit_g_ptr + 1 * n_states + st, 0.0)
                    tl.store(hit_g_ptr + 2 * n_states + st, 0.0)


_RAD_CACHE = {}
_PMETA_CACHE = {}
_BMASK_AC_LIB = None
_BMASK_AC_TRIED = False


def _get_bmask_compact_lib():
    global _BMASK_AC_LIB, _BMASK_AC_TRIED
    if _BMASK_AC_TRIED:
        return _BMASK_AC_LIB
    _BMASK_AC_TRIED = True
    src_p = Path(__file__).parent / "bmask_compact_ac.cpp"
    if not src_p.is_file():
        return None
    try:
        import rnea as _rnea_ac
        cache_d = str(Path(__file__).parent / "rnea_ac_cache")
        lib = _rnea_ac._compile_ascendc_so("bmask_compact_ac", src_p.read_text(), cache_dir=cache_d)
        if lib is not None:
            lib.call_bmask_compact_ac.argtypes = [
                ctypes.c_uint32, ctypes.c_void_p,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ]
            lib.call_bmask_compact_ac.restype = ctypes.c_int64
            _BMASK_AC_LIB = lib
    except Exception:
        _BMASK_AC_LIB = None
    return _BMASK_AC_LIB


@triton.jit
def _h4_notopk_smalln_kernel(
    xyz_sbh_ptr, rad_g16_ptr, ids_ptr, pair_meta_ptr,
    packed_ptr, act_meta_ptr, hit_cnt_ptr, bmask_ptr,
    N, S: tl.constexpr, S_TILE: tl.constexpr, G: tl.constexpr, G_TILE: tl.constexpr,
    G16: tl.constexpr, G16_T: tl.constexpr, P: tl.constexpr,
    P_MAIN: tl.constexpr, TAIL_BLK: tl.constexpr, K_MAX: tl.constexpr,
    NW: tl.constexpr, NW_AL: tl.constexpr, BLOCK: tl.constexpr, SEQ_AXIS: tl.constexpr,
):
    """2-kernel Small-N (32<=N<=56) Direct-SoA H4 with 1D tl.cumsum compaction (ZERO _sbh3_to_n3s, ZERO aclnnTopk!)."""
    st = tl.program_id(0)
    if st >= N:
        return
    s = tl.arange(0, S_TILE)
    ms = s < S
    idx = tl.arange(0, G16_T)
    m_g16 = idx < G16
    sid = tl.load(ids_ptr + idx)
    gr = tl.load(rad_g16_ptr + idx, mask=m_g16, other=-1.0)
    valid_g = gr >= 0.0
    sn_stride = S * N
    dst_base = st * (3 * G16) + idx

    if SEQ_AXIS:
        x_s = tl.load(xyz_sbh_ptr + 0 * sn_stride + s * N + st, mask=ms, other=0.0)
        px = tl.gather(x_s, sid, 0)
        tl.store(packed_ptr + dst_base + 0 * G16, px, mask=m_g16)
        xl = tl.min(tl.reshape(tl.where(valid_g, px - gr, 1.0e30), (G_TILE, 16)), axis=1)
        xh = tl.max(tl.reshape(tl.where(valid_g, px + gr, -1.0e30), (G_TILE, 16)), axis=1)

        y_s = tl.load(xyz_sbh_ptr + 1 * sn_stride + s * N + st, mask=ms, other=0.0)
        py = tl.gather(y_s, sid, 0)
        tl.store(packed_ptr + dst_base + 1 * G16, py, mask=m_g16)
        yl = tl.min(tl.reshape(tl.where(valid_g, py - gr, 1.0e30), (G_TILE, 16)), axis=1)
        yh = tl.max(tl.reshape(tl.where(valid_g, py + gr, -1.0e30), (G_TILE, 16)), axis=1)

        z_s = tl.load(xyz_sbh_ptr + 2 * sn_stride + s * N + st, mask=ms, other=0.0)
        pz = tl.gather(z_s, sid, 0)
        tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=m_g16)
        zl = tl.min(tl.reshape(tl.where(valid_g, pz - gr, 1.0e30), (G_TILE, 16)), axis=1)
        zh = tl.max(tl.reshape(tl.where(valid_g, pz + gr, -1.0e30), (G_TILE, 16)), axis=1)
    else:
        x_s = tl.load(xyz_sbh_ptr + 0 * sn_stride + s * N + st, mask=ms, other=0.0)
        px = tl.gather(x_s, sid, 0)
        tl.store(packed_ptr + dst_base + 0 * G16, px, mask=m_g16)

        y_s = tl.load(xyz_sbh_ptr + 1 * sn_stride + s * N + st, mask=ms, other=0.0)
        py = tl.gather(y_s, sid, 0)
        tl.store(packed_ptr + dst_base + 1 * G16, py, mask=m_g16)

        z_s = tl.load(xyz_sbh_ptr + 2 * sn_stride + s * N + st, mask=ms, other=0.0)
        pz = tl.gather(z_s, sid, 0)
        tl.store(packed_ptr + dst_base + 2 * G16, pz, mask=m_g16)

        xl = tl.min(tl.reshape(tl.where(valid_g, px - gr, 1.0e30), (G_TILE, 16)), axis=1)
        xh = tl.max(tl.reshape(tl.where(valid_g, px + gr, -1.0e30), (G_TILE, 16)), axis=1)
        yl = tl.min(tl.reshape(tl.where(valid_g, py - gr, 1.0e30), (G_TILE, 16)), axis=1)
        yh = tl.max(tl.reshape(tl.where(valid_g, py + gr, -1.0e30), (G_TILE, 16)), axis=1)
        zl = tl.min(tl.reshape(tl.where(valid_g, pz - gr, 1.0e30), (G_TILE, 16)), axis=1)
        zh = tl.max(tl.reshape(tl.where(valid_g, pz + gr, -1.0e30), (G_TILE, 16)), axis=1)

    cnt_acc = 0
    for base in range(0, P_MAIN, BLOCK):
        p = base + tl.arange(0, BLOCK)
        pm = tl.load(pair_meta_ptr + p)
        ga = (pm >> 6) & 63
        gb = pm & 63
        hit = (
            (tl.gather(xh, ga, 0) >= tl.gather(xl, gb, 0)) & (tl.gather(xl, ga, 0) <= tl.gather(xh, gb, 0))
            & (tl.gather(yh, ga, 0) >= tl.gather(yl, gb, 0)) & (tl.gather(yl, ga, 0) <= tl.gather(yh, gb, 0))
            & (tl.gather(zh, ga, 0) >= tl.gather(zl, gb, 0)) & (tl.gather(zl, ga, 0) <= tl.gather(zh, gb, 0))
        )
        hi = hit.to(tl.int32)
        c_blk = tl.sum(hi, axis=0)
        if c_blk > 0:
            pos = cnt_acc + tl.cumsum(hi, axis=0) - 1
            tl.store(act_meta_ptr + st * K_MAX + pos, pm, mask=hit & (pos < K_MAX))
            cnt_acc += c_blk

    if TAIL_BLK > 0:
        pt = P_MAIN + tl.arange(0, TAIL_BLK)
        mpt = pt < P
        pmt = tl.load(pair_meta_ptr + pt, mask=mpt, other=0)
        gat = (pmt >> 6) & 63
        gbt = pmt & 63
        hitt = mpt & (
            (tl.gather(xh, gat, 0) >= tl.gather(xl, gbt, 0)) & (tl.gather(xl, gat, 0) <= tl.gather(xh, gbt, 0))
            & (tl.gather(yh, gat, 0) >= tl.gather(yl, gbt, 0)) & (tl.gather(yl, gat, 0) <= tl.gather(yh, gbt, 0))
            & (tl.gather(zh, gat, 0) >= tl.gather(zl, gbt, 0)) & (tl.gather(zl, gat, 0) <= tl.gather(zh, gbt, 0))
        )
        hti = hitt.to(tl.int32)
        c_t = tl.sum(hti, axis=0)
        if c_t > 0:
            post = cnt_acc + tl.cumsum(hti, axis=0) - 1
            tl.store(act_meta_ptr + st * K_MAX + post, pmt, mask=hitt & (post < K_MAX))
            cnt_acc += c_t

    tl.store(hit_cnt_ptr + st, cnt_acc)
    if cnt_acc > K_MAX:
        bit32 = (1 << tl.arange(0, 32)).to(tl.int32)
        W_PER_BLK: tl.constexpr = BLOCK // 32
        wi_blk = tl.arange(0, W_PER_BLK)
        for base in range(0, P_MAIN, BLOCK):
            p = base + tl.arange(0, BLOCK)
            pm = tl.load(pair_meta_ptr + p)
            ga = (pm >> 6) & 63
            gb = pm & 63
            hit = (
                (tl.gather(xh, ga, 0) >= tl.gather(xl, gb, 0)) & (tl.gather(xl, ga, 0) <= tl.gather(xh, gb, 0))
                & (tl.gather(yh, ga, 0) >= tl.gather(yl, gb, 0)) & (tl.gather(yl, ga, 0) <= tl.gather(yh, gb, 0))
                & (tl.gather(zh, ga, 0) >= tl.gather(zl, gb, 0)) & (tl.gather(zl, ga, 0) <= tl.gather(zh, gb, 0))
            )
            words = tl.sum(tl.where(tl.reshape(hit, (W_PER_BLK, 32)), bit32[None, :], 0), axis=1)
            tl.store(bmask_ptr + st * NW_AL + (base // 32) + wi_blk, words)
        if TAIL_BLK > 0:
            pt = P_MAIN + tl.arange(0, TAIL_BLK)
            mpt = pt < P
            pmt = tl.load(pair_meta_ptr + pt, mask=mpt, other=0)
            gat = (pmt >> 6) & 63
            gbt = pmt & 63
            hitt = mpt & (
                (tl.gather(xh, gat, 0) >= tl.gather(xl, gbt, 0)) & (tl.gather(xl, gat, 0) <= tl.gather(xh, gbt, 0))
                & (tl.gather(yh, gat, 0) >= tl.gather(yl, gbt, 0)) & (tl.gather(yl, gat, 0) <= tl.gather(yh, gbt, 0))
                & (tl.gather(zh, gat, 0) >= tl.gather(zl, gbt, 0)) & (tl.gather(zl, gat, 0) <= tl.gather(zh, gbt, 0))
            )
            W_TAIL: tl.constexpr = TAIL_BLK // 32
            wi_t = tl.arange(0, W_TAIL)
            t_words = tl.sum(tl.where(tl.reshape(hitt, (W_TAIL, 32)), bit32[None, :], 0), axis=1)
            w_idx = (P_MAIN // 32) + wi_t
            tl.store(bmask_ptr + st * NW_AL + w_idx, t_words, mask=w_idx < NW)


@triton.jit
def _self_s01_smalln_notopk_kernel(
    sph_n3s_ptr, rad_g16_ptr, grp_sent_ptr, pair_meta_ptr,
    sph_n3g_ptr, act_meta_ptr, hit_cnt_ptr, bmask_ptr,
    n_states,
    S: tl.constexpr, TILE_S: tl.constexpr, G: tl.constexpr, TILE_G: tl.constexpr,
    N_GP: tl.constexpr, K_MAX: tl.constexpr, NW: tl.constexpr, NW_AL: tl.constexpr,
):
    """3-kernel Small-N (57<=N<=128) 1D Broadphase + Zero-TopK 1D tl.cumsum Compaction."""
    st = tl.program_id(0)
    if st >= n_states:
        return
    si = tl.arange(0, TILE_S)
    ms = si < S
    base = st * (3 * S)
    sx = tl.load(sph_n3s_ptr + base + 0 * S + si, mask=ms, other=0.0)
    sy = tl.load(sph_n3s_ptr + base + 1 * S + si, mask=ms, other=0.0)
    sz = tl.load(sph_n3s_ptr + base + 2 * S + si, mask=ms, other=0.0)

    xlo = tl.full([TILE_G], 1.0e30, dtype=tl.float32); xhi = tl.full([TILE_G], -1.0e30, dtype=tl.float32)
    ylo = tl.full([TILE_G], 1.0e30, dtype=tl.float32); yhi = tl.full([TILE_G], -1.0e30, dtype=tl.float32)
    zlo = tl.full([TILE_G], 1.0e30, dtype=tl.float32); zhi = tl.full([TILE_G], -1.0e30, dtype=tl.float32)
    gi_all = tl.arange(0, TILE_G)
    i256 = tl.arange(0, 256)
    g16 = G * 16
    ob = st * (3 * g16)
    for g0 in tl.static_range(0, TILE_G, 16):
        off = g0 * 16 + i256
        mo = off < g16
        sids = tl.load(grp_sent_ptr + off)
        gr = tl.load(rad_g16_ptr + off, mask=mo, other=-1.0)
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
    cnt_acc = 0
    for gp0 in range(0, N_GP, 256):
        gp = gp0 + gp_i
        mgp = gp < N_GP
        pm = tl.load(pair_meta_ptr + gp, mask=mgp, other=0)
        ga = (pm >> 6) & 63
        gb = pm & 63
        ov = mgp & (
            (tl.gather(xhi, ga, 0) >= tl.gather(xlo, gb, 0)) & (tl.gather(xlo, ga, 0) <= tl.gather(xhi, gb, 0))
            & (tl.gather(yhi, ga, 0) >= tl.gather(ylo, gb, 0)) & (tl.gather(ylo, ga, 0) <= tl.gather(yhi, gb, 0))
            & (tl.gather(zhi, ga, 0) >= tl.gather(zlo, gb, 0)) & (tl.gather(zlo, ga, 0) <= tl.gather(zhi, gb, 0))
        )
        ovi = ov.to(tl.int32)
        c_blk = tl.sum(ovi, axis=0)
        if c_blk > 0:
            pos = cnt_acc + tl.cumsum(ovi, axis=0) - 1
            tl.store(act_meta_ptr + st * K_MAX + pos, pm, mask=ov & (pos < K_MAX))
            cnt_acc += c_blk

    tl.store(hit_cnt_ptr + st, cnt_acc)
    if cnt_acc > K_MAX:
        bit32 = (1 << tl.arange(0, 32)).to(tl.int32)
        w8 = tl.arange(0, 8)
        for gp0 in range(0, N_GP, 256):
            gp = gp0 + gp_i
            mgp = gp < N_GP
            pm = tl.load(pair_meta_ptr + gp, mask=mgp, other=0)
            ga = (pm >> 6) & 63
            gb = pm & 63
            ov = mgp & (
                (tl.gather(xhi, ga, 0) >= tl.gather(xlo, gb, 0)) & (tl.gather(xlo, ga, 0) <= tl.gather(xhi, gb, 0))
                & (tl.gather(yhi, ga, 0) >= tl.gather(ylo, gb, 0)) & (tl.gather(ylo, ga, 0) <= tl.gather(yhi, gb, 0))
                & (tl.gather(zhi, ga, 0) >= tl.gather(zlo, gb, 0)) & (tl.gather(zlo, ga, 0) <= tl.gather(zhi, gb, 0))
            )
            words = tl.sum(tl.where(tl.reshape(ov, (8, 32)), bit32[None, :], 0), axis=1)
            wi = (gp0 // 32) + w8
            tl.store(bmask_ptr + st * NW_AL + wi, words, mask=wi < NW)


def eligible(plan, n, s):
    smalln_notopk = os.environ.get("G1_H4_SMALLN_NOTOPK", "1") == "1"
    min_n = 32 if (smalln_notopk or os.environ.get("G1_H4_SMALLN", "0") == "1") else 129
    return n >= min_n and 0 < s < 1024 and 16 <= plan[11] <= 64 and 128 <= plan[12] <= 2048


def run_direct_soa(mod, xyz, radii, padding, weight, pairs, plan, distance, ia, ib, grad, n, s, need_grad):
    if not eligible(plan, n, s) or xyz.dtype != torch.float32 or not xyz.is_contiguous():
        raise ValueError("Unexpected H4 Direct-SoA input layout")
    g, gt, p = plan[9], plan[11], plan[12]
    ga, gb = plan[2:4]
    pmask, pid, pa, pb = plan[14:]
    _, _, ab, complete, k_meta = mod._get_self_topk_meta(pairs, s, plan)
    k_env = os.environ.get("G1_H4_KTOP", "auto")
    if k_env == "auto":
        k_cap = 256 if triton.next_power_of_2(s + 1) >= 1024 else 128
    else:
        k_cap = int(k_env)
    k = min(p, k_cap) if (k_cap > 0 and k_meta > 0) else k_meta
    ids = mod._get_self_sent_pad(pairs, s, plan)
    dev = xyz.device
    s_tile = triton.next_power_of_2(s + 1)

    rkey = (radii.data_ptr(), padding.data_ptr(), ids.data_ptr(), s, g, gt, dev)
    rad = _RAD_CACHE.get(rkey)
    if rad is None:
        rad = torch.empty((gt * 16,), dtype=torch.float32, device=dev)
        _used_ac_rad = False
        if dev.type == "npu":
            try:
                from ascend_motion.native_cann import (
                    launch_g1_h4_precompute_rad_ac,
                    should_use_native_cann_fallback_only,
                )

                if should_use_native_cann_fallback_only():
                    _used_ac_rad = launch_g1_h4_precompute_rad_ac(
                        radii.contiguous(), padding.contiguous(), ids, rad
                    )
            except Exception:
                _used_ac_rad = False
        if not _used_ac_rad:
            _h4_precompute_rad_kernel[(1,)](
                radii.contiguous(), padding.contiguous(), ids, rad,
                S=s, S_TILE=s_tile, G=g, G_TILE=gt,
            )
        _RAD_CACHE[rkey] = rad

    packed = torch.empty((n, 3, g * 16), dtype=torch.float32, device=dev)
    if (
        os.environ.get("G1_H4_SMALLN_NOTOPK", "1") == "1"
        and 32 <= n <= 128
        and g <= 64
        and 128 <= p <= 2048
        and s_tile <= 1024
    ):
        pm_key = (ga.data_ptr(), gb.data_ptr(), p, dev)
        pair_meta = _PMETA_CACHE.get(pm_key)
        if pair_meta is None:
            p_ar = torch.arange(p, device=dev, dtype=torch.int32)
            pair_meta = (p_ar * 4096 + ga.to(torch.int32) * 64 + gb.to(torch.int32)).contiguous()
            _PMETA_CACHE[pm_key] = pair_meta
        nw = (p + 31) // 32
        nw_al = ((nw + 7) // 8) * 8
        k_max = ((k + 7) // 8) * 8
        act_meta = torch.empty((n, k_max), dtype=torch.int32, device=dev)
        hit_cnt = torch.empty((n,), dtype=torch.int32, device=dev)
        bmask = torch.empty((n, nw_al), dtype=torch.int32, device=dev)
        if n <= 56 and p >= 512:
            p_main = (p // 512) * 512
            rem = p - p_main
            tail_blk = triton.next_power_of_2(max(rem, 32)) if rem > 0 else 0
            _h4_notopk_smalln_kernel[(n,)](
                xyz, rad, ids, pair_meta, packed, act_meta, hit_cnt, bmask, n,
                S=s, S_TILE=s_tile, G=g, G_TILE=gt, G16=g * 16, G16_T=gt * 16,
                P=p, P_MAIN=p_main, TAIL_BLK=tail_blk, K_MAX=k_max,
                NW=nw, NW_AL=nw_al, BLOCK=512, SEQ_AXIS=(s_tile >= 1024),
            )
        else:
            sph_n3s = torch.empty((n, 3, s), dtype=torch.float32, device=dev)
            mod._sbh3_to_n3s_kernel[(triton.cdiv(n, 32), triton.cdiv(s, 32))](
                xyz, sph_n3s, n, S=s, BN=32, BS=32,
            )
            _self_s01_smalln_notopk_kernel[(n,)](
                sph_n3s, rad, ids, pair_meta, packed, act_meta, hit_cnt, bmask, n,
                S=s, TILE_S=s_tile, G=g, TILE_G=gt, N_GP=p, K_MAX=k_max, NW=nw, NW_AL=nw_al,
            )
        s23_kc = int(os.environ.get("G1_S23_KCHUNK", "8"))
        _self_s23_bmask_v2_kernel[(n,)](
            packed, rad[: g * 16], xyz, act_meta, hit_cnt, bmask,
            ga, gb, pmask, pid, pa, pb,
            weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
            n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt * 16, N_GP=p, NW_AL=nw_al,
            K_MAX=k_max, K_CHUNK=s23_kc, USE_K4_FAST=(s_tile <= 512),
            COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True,
        )
        return

    use_bmask = (
        os.environ.get("G1_H4_BMASK", "1") == "1"
        and n >= 129
        and g <= 64
        and p >= 512
        and p <= 2048
        and s_tile <= 1024
        and (s_tile <= 512 and (p % 512) <= 64 and (p % 512) > 0 or s_tile == 1024)
    )
    ac_lib = _get_bmask_compact_lib() if use_bmask else None
    if ac_lib is not None:
        pm_key = (ga.data_ptr(), gb.data_ptr(), p, dev)
        pair_meta = _PMETA_CACHE.get(pm_key)
        if pair_meta is None:
            p_ar = torch.arange(p, device=dev, dtype=torch.int32)
            pair_meta = (p_ar * 4096 + ga.to(torch.int32) * 64 + gb.to(torch.int32)).contiguous()
            _PMETA_CACHE[pm_key] = pair_meta
        nw = (p + 31) // 32
        nw_al = ((nw + 7) // 8) * 8
        n_al = ((n + 7) // 8) * 8
        k_max = ((k + 7) // 8) * 8
        bmask = torch.empty((n_al, nw_al), dtype=torch.int32, device=dev)
        hit_cnt = torch.empty((n_al,), dtype=torch.int32, device=dev)
        act_meta = torch.empty((n_al, k_max), dtype=torch.int32, device=dev)
        bn = 4
        p_main = (p // 512) * 512
        rem = p - p_main
        tail_blk = triton.next_power_of_2(max(rem, 32)) if rem > 0 else 0
        _used_ac_h4 = False
        if dev.type == "npu":
            try:
                from ascend_motion.native_cann import (
                    launch_g1_h4_pack_bmask_ac,
                    should_use_native_cann_fallback_only,
                )

                if should_use_native_cann_fallback_only():
                    _used_ac_h4 = launch_g1_h4_pack_bmask_ac(
                        xyz, rad, ids, pair_meta, packed, bmask, hit_cnt,
                        n_groups=g, nw=nw, nw_al=nw_al,
                    )
            except Exception:
                _used_ac_h4 = False
        if not _used_ac_h4:
            _h4_bmask_p56_kernel[(min(triton.cdiv(n, bn), 56),)](
                xyz, rad, ids, pair_meta, packed, bmask, hit_cnt, n,
                S=s, S_TILE=s_tile, G=g, G_TILE=gt, G16=g * 16, G16_T=gt * 16,
                P=p, P_MAIN=p_main, TAIL_BLK=tail_blk, NW=nw, NW_AL=nw_al,
                BN=bn, BLOCK=512, SEQ_AXIS=(s_tile >= 1024),
            )
        cur_s = torch.npu.current_stream(dev)
        ac_lib.call_bmask_compact_ac(
            min((n + 7) // 8, 56), ctypes.c_void_p(cur_s.npu_stream),
            bmask.data_ptr(), hit_cnt.data_ptr(), pair_meta.data_ptr(), act_meta.data_ptr(),
            n, nw, nw_al, p, k_max,
        )
        _s23_g = os.environ.get("G1_S23_GRID", "auto"); s23_grid = (224 if s_tile >= 1024 else 112) if _s23_g == "auto" else int(_s23_g)
        s23_kc = int(os.environ.get("G1_S23_KCHUNK", "8"))
        if os.environ.get("G1_OPT40_S23", "1") == "1":
            try:
                from . import s23_opt40 as _o40
            except ImportError:
                import s23_opt40 as _o40
            import triton_v2_kinematics as _tkin_o40
            _bin_early = (not bool(need_grad)) and bool(getattr(_tkin_o40, "SKIP_AOS_PRM_FEAS", False)) and (os.environ.get("G1_OPT40_BIN", "1") == "1")
            _used_ac_s23 = False
            if dev.type == "npu":
                try:
                    from ascend_motion.native_cann import (
                        launch_g1_s23_opt40_ac,
                        should_use_native_cann,
                    )

                    if should_use_native_cann():
                        _used_ac_s23 = launch_g1_s23_opt40_ac(
                            packed, rad[: g * 16], xyz, act_meta, hit_cnt, bmask,
                            ga, gb, pmask, pid, pa, pb,
                            weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
                            n_states=n, n_pairs=int(pairs.shape[0]), s_tot=s, n_groups=g,
                            n_gp=p, nw_al=nw_al, k_max=k_max,
                            binary_early=_bin_early, complete_bipartite=complete,
                            compute_grad=bool(need_grad),
                        )
                except Exception:
                    _used_ac_s23 = False
            if not _used_ac_s23:
                _fdk = int(os.environ.get("G1_OPT40_FDK", "2"))
                _use_k4 = os.environ.get("G1_OPT40_K4", "1") == "1"
                _o40._self_s23_opt40_kernel[(min(n, s23_grid),)](
                    packed, rad[: g * 16], xyz, act_meta, hit_cnt, bmask,
                    ga, gb, pmask, pid, pa, pb,
                    weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
                    n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt * 16, N_GP=p, NW_AL=nw_al,
                    K_MAX=k_max, K_CHUNK=s23_kc, USE_K4_FAST=_use_k4, FAST_DIRECT_K=_fdk, BINARY_EARLY=_bin_early,
                    COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True,
                )
        else:
            _self_s23_bmask_v2_kernel[(min(n, s23_grid),)](
                packed, rad[: g * 16], xyz, act_meta, hit_cnt, bmask,
                ga, gb, pmask, pid, pa, pb,
                weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
                n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt * 16, N_GP=p, NW_AL=nw_al,
                K_MAX=k_max, K_CHUNK=s23_kc, USE_K4_FAST=(s_tile <= 512),
                COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True,
            )
        return

    flags = torch.empty((n, p), dtype=torch.float16, device=dev)
    h4_min_n = int(os.environ.get("G1_H4_P56_MIN_N", "32" if os.environ.get("G1_H4_SMALLN", "1") == "1" else "512"))
    s23_min_n = int(os.environ.get("G1_S23_P56_MIN_N", "512"))
    if s_tile <= 512 and n >= h4_min_n and p >= 512 and (p % 512) <= 64 and (p % 512) > 0:
        bn = 1 if n <= 56 else (2 if n <= 112 else 4)
        p_main = (p // 512) * 512
        tail_blk = triton.next_power_of_2(max(p - p_main, 16))
        _h4_p56_tail_kernel[(min(triton.cdiv(n, bn), 56),)](
            xyz, rad, ids, ab, packed, flags, n,
            S=s, S_TILE=s_tile, G=g, G_TILE=gt, G16=g * 16, G16_T=gt * 16,
            P=p, P_MAIN=p_main, TAIL_BLK=tail_blk, BN=bn, BLOCK=512,
        )
    elif s_tile == 1024 and n >= h4_min_n and p >= 512:
        bn = 1 if n <= 56 else (2 if n <= 112 else 4)
        p_main = (p // 512) * 512
        rem = p - p_main
        tail_blk = triton.next_power_of_2(max(rem, 16)) if rem > 0 else 0
        _h4_p56_seqaxis_kernel[(min(triton.cdiv(n, bn), 56),)](
            xyz, rad, ids, ab, packed, flags, n,
            S=s, S_TILE=s_tile, G=g, G_TILE=gt, G16=g * 16, G16_T=gt * 16,
            P=p, P_MAIN=p_main, TAIL_BLK=tail_blk, BN=bn, BLOCK=512,
        )
    else:
        if s_tile <= 512 and gt <= 32 and p <= 512 and n >= 192:
            bn, blk = 8, 512
        else:
            bn = 4 if s_tile <= 512 else 2
            blk = 256
        _h4_pack_overlap_from_sbh_kernel[(triton.cdiv(n, bn),)](
            xyz, rad, ids, ab, packed, flags, n,
            S=s, S_TILE=s_tile, G=g, G_TILE=gt, G16=g * 16, G16_T=gt * 16, P=p, BN=bn, BLOCK=blk,
        )
    values, indices = torch.topk(flags, k=k, dim=1, sorted=True)
    s23_fk_env = os.environ.get("G1_S23_FAST_K", "auto")
    s23_fk = (2 if s_tile >= 1024 else 0) if s23_fk_env == "auto" else int(s23_fk_env)
    s23_kc = int(os.environ.get("G1_S23_KCHUNK", "8"))
    if n >= s23_min_n:
        _s23_g = os.environ.get("G1_S23_GRID", "auto"); s23_grid = (224 if s_tile >= 1024 else 112) if _s23_g == "auto" else int(_s23_g)
        _self_s23_ub_lean_persist56_kernel[(min(n, s23_grid),)](
            packed, rad[: g * 16], xyz, values, indices, flags, ga, gb, pmask, pid, pa, pb,
            weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
            n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt * 16, N_GP=p,
            TILE_NGP=triton.next_power_of_2(p), K_TOP=k, K_CHUNK=s23_kc, FAST_K=s23_fk,
            COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True,
        )
    elif s23_fk > 0 and os.environ.get("G1_S23_SMALL_FAST", "0") == "1":
        _self_s23_ub_lean_persist56_kernel[(n,)](
            packed, rad[: g * 16], xyz, values, indices, flags, ga, gb, pmask, pid, pa, pb,
            weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
            n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt * 16, N_GP=p,
            TILE_NGP=triton.next_power_of_2(p), K_TOP=k, K_CHUNK=s23_kc, FAST_K=s23_fk,
            COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True,
        )
    else:
        mod._self_s23_ub_lean_kernel[(n,)](
            packed, rad[: g * 16], xyz, values, indices, flags, ga, gb, pmask, pid, pa, pb,
            weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
            n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt * 16, N_GP=p,
            TILE_NGP=triton.next_power_of_2(p), K_TOP=k, K_CHUNK=s23_kc,
            COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True,
        )
