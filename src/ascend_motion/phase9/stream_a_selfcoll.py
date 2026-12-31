"""Stream A Target 2: Sparse-pair multi-state vectorized UB self-collision kernel (Triton-Ascend)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_PAIR_RSUM2_CACHE = {}


@triton.jit
def _self_coll_sparse_vec_kernel(
    sph_xyz_ptr,    # [3, S, N_states]
    pair_a_ptr,     # [P] int32
    pair_b_ptr,     # [P] int32
    pair_rsum2_ptr, # [P] float32 = (sr[pa] + sr[pb])^2
    weight_ptr,     # [1]
    out_dist_ptr,   # [N_states]
    hit_ia_ptr,     # [N_states] int32
    hit_ib_ptr,     # [N_states] int32
    hit_g_ptr,      # [3, N_states]
    n_states,
    n_pairs,
    S: tl.constexpr,
    TILE_S: tl.constexpr,
    BN: tl.constexpr,
    BP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    """Vectorized [BN, BP] sparse-pair self-collision across BN states in parallel (no serial k loop!)."""
    n0 = tl.program_id(0) * BN
    n = n0 + tl.arange(0, BN)
    si = tl.arange(0, TILE_S)
    ms = si < S
    mn = n < n_states
    m2 = ms[:, None] & mn[None, :]
    sn = S * n_states

    w_val = tl.load(weight_ptr)
    tx = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 0 * sn + si[:, None] * n_states + n[None, :], m2, other=0.0)), (BN * TILE_S,))
    ty = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 1 * sn + si[:, None] * n_states + n[None, :], m2, other=0.0)), (BN * TILE_S,))
    tz = tl.reshape(tl.trans(tl.load(sph_xyz_ptr + 2 * sn + si[:, None] * n_states + n[None, :], m2, other=0.0)), (BN * TILE_S,))

    k_off = tl.arange(0, BN)[:, None] * TILE_S
    best_gain = tl.zeros([BN], dtype=tl.float32)
    best_p = tl.full([BN], n_pairs, dtype=tl.int32)

    for p0 in range(0, n_pairs, BP):
        p = p0 + tl.arange(0, BP)
        pm = p < n_pairs
        ia = tl.load(pair_a_ptr + p, mask=pm, other=0)
        ib = tl.load(pair_b_ptr + p, mask=pm, other=0)
        rsum2 = tl.load(pair_rsum2_ptr + p, mask=pm, other=0.0)

        idx_a = tl.reshape(k_off + ia[None, :], (BN * BP,))
        idx_b = tl.reshape(k_off + ib[None, :], (BN * BP,))
        ax = tl.reshape(tl.gather(tx, idx_a, 0), (BN, BP))
        ay = tl.reshape(tl.gather(ty, idx_a, 0), (BN, BP))
        az = tl.reshape(tl.gather(tz, idx_a, 0), (BN, BP))
        bx = tl.reshape(tl.gather(tx, idx_b, 0), (BN, BP))
        by = tl.reshape(tl.gather(ty, idx_b, 0), (BN, BP))
        bz = tl.reshape(tl.gather(tz, idx_b, 0), (BN, BP))

        dx = bx - ax
        dy = by - ay
        dz = bz - az
        pc = tl.where(pm[None, :], rsum2[None, :] - (dx * dx + dy * dy + dz * dz), 0.0)
        tile_max = tl.max(pc, axis=1)

        if COMPUTE_GRAD:
            is_hit = (pc == tile_max[:, None]) & (pc > 0.0) & pm[None, :]
            tile_p = tl.min(tl.where(is_hit, p[None, :], n_pairs), axis=1)
            gt_mask = tile_max > best_gain
            eq_mask = (tile_max == best_gain) & (tile_max > 0.0) & (tile_p < best_p)
            best_p = tl.where(gt_mask, tile_p, tl.where(eq_mask, tile_p, best_p))
            best_gain = tl.where(gt_mask, tile_max, best_gain)
        else:
            best_gain = tl.maximum(best_gain, tile_max)

    tl.store(out_dist_ptr + n, 0.5 * w_val * best_gain, mask=mn)

    if COMPUTE_GRAD:
        hit = mn & (best_gain > 0.0) & (best_p < n_pairs)
        ia_h = tl.load(pair_a_ptr + best_p, mask=hit, other=0)
        ib_h = tl.load(pair_b_ptr + best_p, mask=hit, other=0)
        oa = ia_h * n_states + n
        ob = ib_h * n_states + n
        dx_g = (tl.load(sph_xyz_ptr + 0 * sn + ob, mask=hit, other=0.0) - tl.load(sph_xyz_ptr + 0 * sn + oa, mask=hit, other=0.0)) * w_val
        dy_g = (tl.load(sph_xyz_ptr + 1 * sn + ob, mask=hit, other=0.0) - tl.load(sph_xyz_ptr + 1 * sn + oa, mask=hit, other=0.0)) * w_val
        dz_g = (tl.load(sph_xyz_ptr + 2 * sn + ob, mask=hit, other=0.0) - tl.load(sph_xyz_ptr + 2 * sn + oa, mask=hit, other=0.0)) * w_val
        tl.store(hit_ia_ptr + n, tl.where(hit, ia_h, -1), mask=mn)
        tl.store(hit_ib_ptr + n, tl.where(hit, ib_h, -1), mask=mn)
        tl.store(hit_g_ptr + 0 * n_states + n, tl.where(hit, dx_g, 0.0), mask=mn)
        tl.store(hit_g_ptr + 1 * n_states + n, tl.where(hit, dy_g, 0.0), mask=mn)
        tl.store(hit_g_ptr + 2 * n_states + n, tl.where(hit, dz_g, 0.0), mask=mn)


def get_pair_rsum2(radii: torch.Tensor, padding: torch.Tensor, pa: torch.Tensor, pb: torch.Tensor) -> torch.Tensor:
    key = (pa.data_ptr(), radii.data_ptr(), padding.data_ptr(), int(pa.numel()), int(radii.numel()), pa.device)
    cached = _PAIR_RSUM2_CACHE.get(key)
    if cached is None:
        sr = radii.reshape(-1) + padding.reshape(-1)
        cached = ((sr.index_select(0, pa.long()) + sr.index_select(0, pb.long())) ** 2).contiguous()
        _PAIR_RSUM2_CACHE[key] = cached
    return cached


def launch_self_coll_sparse_sbh(
    sph_xyz_sbh: torch.Tensor,
    radii: torch.Tensor,
    padding: torch.Tensor,
    pa: torch.Tensor,
    pb: torch.Tensor,
    weight_1d: torch.Tensor,
    out_dist_1d: torch.Tensor,
    hit_ia: torch.Tensor,
    hit_ib: torch.Tensor,
    hit_g_1d: torch.Tensor,
    n_states: int,
    n_pairs: int,
    n_spheres: int,
    tile_s: int,
    compute_grad: bool,
):
    rsum2 = get_pair_rsum2(radii, padding, pa, pb)
    if n_states <= 112:
        bn, bp = 2, 256
    elif n_states <= 512:
        bn, bp = 8, 256
    else:
        bn, bp = 16, 128
    _self_coll_sparse_vec_kernel[(triton.cdiv(n_states, bn),)](
        sph_xyz_sbh,
        pa,
        pb,
        rsum2,
        weight_1d,
        out_dist_1d,
        hit_ia,
        hit_ib,
        hit_g_1d,
        n_states,
        n_pairs,
        S=n_spheres,
        TILE_S=tile_s,
        BN=bn,
        BP=bp,
        COMPUTE_GRAD=bool(compute_grad),
        enable_fp_fusion=True,
    )
