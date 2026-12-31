"""Experimental, process-local G1 self collision. No model or joint IDs in dispatch."""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CANN-only containers without triton
    triton = None
    tl = None


def _jit_or_stub(fn):
    return triton.jit(fn) if triton is not None else fn


@_jit_or_stub
def _bounds(axis, radius, valid, G_TILE: tl.constexpr):
    lo = tl.reshape(tl.where(valid, axis - radius, 1.0e30), (G_TILE, 16))
    hi = tl.reshape(tl.where(valid, axis + radius, -1.0e30), (G_TILE, 16))
    return tl.min(lo, axis=1), tl.max(hi, axis=1)


@_jit_or_stub
def _overlap(lo, hi, ga, gb):
    return ((tl.gather(hi, ga, 0) >= tl.gather(lo, gb, 0)) &
            (tl.gather(lo, ga, 0) <= tl.gather(hi, gb, 0)))


@_jit_or_stub
def _h4_pack_overlap(xyz, radii, padding, ids, pair_groups, packed, radii_out, flags,
                     S: tl.constexpr, S_TILE: tl.constexpr, G: tl.constexpr,
                     G_TILE: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
    # One complete state per program. Padded slots reference the sentinel at S.
    st = tl.program_id(0)
    s = tl.arange(0, S_TILE)
    idx = tl.arange(0, G_TILE * 16)
    sid = tl.load(ids + idx)
    r = tl.load(radii + s, mask=s < S, other=0.0) + tl.load(padding + s, mask=s < S, other=0.0)
    gr = tl.gather(tl.where(s < S, r, -1.0), sid, 0)
    valid = gr >= 0.0
    if st == 0:
        tl.store(radii_out + idx, gr, mask=idx < G * 16)
    src = xyz + st * 3 * S + s
    dst = packed + st * 3 * G * 16 + idx
    x = tl.gather(tl.load(src, mask=s < S, other=0.0), sid, 0)
    y = tl.gather(tl.load(src + S, mask=s < S, other=0.0), sid, 0)
    z = tl.gather(tl.load(src + 2 * S, mask=s < S, other=0.0), sid, 0)
    tl.store(dst, x, mask=idx < G * 16)
    tl.store(dst + G * 16, y, mask=idx < G * 16)
    tl.store(dst + 2 * G * 16, z, mask=idx < G * 16)
    xl, xh = _bounds(x, gr, valid, G_TILE)
    yl, yh = _bounds(y, gr, valid, G_TILE)
    zl, zh = _bounds(z, gr, valid, G_TILE)
    # No global AABB buffer, pair-major temporary, or overlap transpose.
    for base in range(0, P, BLOCK):
        p = base + tl.arange(0, BLOCK)
        ab = tl.load(pair_groups + p, mask=p < P, other=0)
        a = ab >> 16
        b = ab & 65535
        hit = _overlap(xl, xh, a, b) & _overlap(yl, yh, a, b) & _overlap(zl, zh, a, b)
        tl.store(flags + st * P + p, hit.to(tl.float16), mask=p < P)


def eligible(plan, n, s):
    return n > 128 and 0 < s < 1024 and 16 <= plan[11] <= 64 and 128 <= plan[12] <= 2048


def run(mod, xyz, radii, padding, weight, pairs, plan, distance, ia, ib, grad, n, s, need_grad):
    if not eligible(plan, n, s) or xyz.dtype != torch.float32 or not xyz.is_contiguous():
        raise ValueError('Unexpected H4 input layout')
    g, gt, p = plan[9], plan[11], plan[12]
    ga, gb = plan[2:4]
    pmask, pid, pa, pb = plan[14:]
    _, _, ab, complete, k = mod._get_self_topk_meta(pairs, s, plan)
    ids = mod._get_self_sent_pad(pairs, s, plan)
    def alloc(*shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=xyz.device)
    centers = alloc(n, 3, s)
    packed = alloc(n, 3, g * 16)
    rad = alloc(g * 16)
    flags = alloc(n, p, dtype=torch.float16)
    mod._sbh3_to_n3s_kernel[(triton.cdiv(n, 32), triton.cdiv(s, 32))](
        xyz, centers, n, S=s, BN=32, BS=32)
    _h4_pack_overlap[(n,)](centers, radii.contiguous(), padding.contiguous(), ids,
                            ab, packed, rad, flags, S=s, S_TILE=triton.next_power_of_2(s+1),
                            G=g, G_TILE=gt, P=p, BLOCK=256)
    values, indices = torch.topk(flags, k=k, dim=1, sorted=True)
    # Keep stock FP32 gain, original pair-ID tie breaking, and full scan on saturation.
    # A 2048-entry group-pair tile also covers the model with hands.
    mod._self_s23_ub_lean_kernel[(n,)](
        packed, rad, xyz, values, indices, flags, ga, gb, pmask, pid, pa, pb,
        weight.reshape(-1).contiguous(), distance.view(-1), ia, ib, grad.view(-1),
        n, int(pairs.shape[0]), S=s, G=g, TILE_G16=gt*16, N_GP=p,
        TILE_NGP=triton.next_power_of_2(p), K_TOP=k, K_CHUNK=8,
        COMPLETE_BIPARTITE=complete, COMPUTE_GRAD=bool(need_grad), enable_fp_fusion=True)
