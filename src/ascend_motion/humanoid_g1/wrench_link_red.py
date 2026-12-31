"""OPT 4: Link-Reduced Sphere Wrench (400->42 links on G1-29, 674->52 on G1-49: ~10x less HBM & MM!)."""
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
def _soa_link_wrench_kernel(
    SPH_sbh, G0_sbh, S0_ptr, G1_sbh, S1_ptr,
    SP_ia_ptr, SP_ib_ptr, SP_g_ptr, SP_sc_ptr,
    L_START_ptr, L_END_ptr, L_SP_IDX_ptr,
    W_link,  # [L, 6, N] float32 (10x smaller than [S, 6, N]!)
    N, S: tl.constexpr, L: tl.constexpr,
    HAS_G0: tl.constexpr, HAS_G1: tl.constexpr, HAS_SP: tl.constexpr,
    S0_MODE: tl.constexpr, S1_MODE: tl.constexpr, SP_MODE: tl.constexpr,
    BN: tl.constexpr,
):
    lk = tl.program_id(0)
    n_blk = tl.program_id(1)
    n = n_blk * BN + tl.arange(0, BN)
    ok = n < N
    sn = S * N

    s_lo = tl.load(L_START_ptr + lk)
    s_hi = tl.load(L_END_ptr + lk)

    acc_fx = tl.zeros([BN], dtype=tl.float32)
    acc_fy = tl.zeros([BN], dtype=tl.float32)
    acc_fz = tl.zeros([BN], dtype=tl.float32)
    acc_mx = tl.zeros([BN], dtype=tl.float32)
    acc_my = tl.zeros([BN], dtype=tl.float32)
    acc_mz = tl.zeros([BN], dtype=tl.float32)

    if s_hi > s_lo:
        if HAS_G0 and S0_MODE == 1:
            sc0_n = tl.load(S0_ptr + n, ok, other=1.0)
        if HAS_G1 and S1_MODE == 1:
            sc1_n = tl.load(S1_ptr + n, ok, other=1.0)
        if HAS_SP:
            s_ia = tl.load(SP_ia_ptr + n, ok, other=-1)
            s_ib = tl.load(SP_ib_ptr + n, ok, other=-1)
            sgx = tl.load(SP_g_ptr + 0 * N + n, ok, other=0.0)
            sgy = tl.load(SP_g_ptr + 1 * N + n, ok, other=0.0)
            sgz = tl.load(SP_g_ptr + 2 * N + n, ok, other=0.0)
            if SP_MODE == 1:
                ssc = tl.load(SP_sc_ptr + n, ok, other=1.0)
                sgx = sgx * ssc; sgy = sgy * ssc; sgz = sgz * ssc

        for k_sp in range(s_lo, s_hi):
            s = tl.load(L_SP_IDX_ptr + k_sp)
            off = s * N + n
            sx = tl.load(SPH_sbh + 0 * sn + off, ok, other=0.0)
            sy = tl.load(SPH_sbh + 1 * sn + off, ok, other=0.0)
            sz = tl.load(SPH_sbh + 2 * sn + off, ok, other=0.0)
            if HAS_G0:
                fx = tl.load(G0_sbh + 0 * sn + off, ok, other=0.0)
                fy = tl.load(G0_sbh + 1 * sn + off, ok, other=0.0)
                fz = tl.load(G0_sbh + 2 * sn + off, ok, other=0.0)
                if S0_MODE == 1:
                    fx = fx * sc0_n; fy = fy * sc0_n; fz = fz * sc0_n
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
                    fx1 = fx1 * sc1_n; fy1 = fy1 * sc1_n; fz1 = fz1 * sc1_n
                elif S1_MODE == 2:
                    sc1 = tl.load(S1_ptr + off, ok, other=1.0)
                    fx1 = fx1 * sc1; fy1 = fy1 * sc1; fz1 = fz1 * sc1
                fx = fx + fx1; fy = fy + fy1; fz = fz + fz1
            if HAS_SP:
                ma = s_ia == s
                mb = s_ib == s
                fx = tl.where(ma, fx + sgx, tl.where(mb, fx - sgx, fx))
                fy = tl.where(ma, fy + sgy, tl.where(mb, fy - sgy, fy))
                fz = tl.where(ma, fz + sgz, tl.where(mb, fz - sgz, fz))
            acc_fx = acc_fx + fx
            acc_fy = acc_fy + fy
            acc_fz = acc_fz + fz
            acc_mx = acc_mx + (sy * fz - sz * fy)
            acc_my = acc_my + (sz * fx - sx * fz)
            acc_mz = acc_mz + (sx * fy - sy * fx)

    wbase = lk * 6 * N + n
    tl.store(W_link + wbase + 0 * N, acc_fx, ok)
    tl.store(W_link + wbase + 1 * N, acc_fy, ok)
    tl.store(W_link + wbase + 2 * N, acc_fz, ok)
    tl.store(W_link + wbase + 3 * N, acc_mx, ok)
    tl.store(W_link + wbase + 4 * N, acc_my, ok)
    tl.store(W_link + wbase + 5 * N, acc_mz, ok)


def get_link_wrench_meta(owner, max_chunk=32):
    """Build static chunk-balanced link->sphere CSR and [DOF, N_chunks] ancestor mask."""
    cache = getattr(owner, "_link_wrench_meta_cache", None)
    if cache is None:
        cache = {}
        owner._link_wrench_meta_cache = cache
    meta = cache.get(max_chunk)
    if meta is not None:
        return meta
    dev = owner._sphere_mask_t.device
    by_link = [[] for _ in range(owner.n_links)]
    for s_idx, lk in enumerate(owner.sphere_links):
        by_link[int(lk)].append(int(s_idx))

    starts, ends, sp_idx, chunk_rep_s = [], [], [], []
    for lk in range(owner.n_links):
        slist = by_link[lk]
        if not slist:
            continue
        for c0 in range(0, len(slist), max_chunk):
            ch = slist[c0 : c0 + max_chunk]
            starts.append(len(sp_idx))
            sp_idx.extend(ch)
            ends.append(len(sp_idx))
            chunk_rep_s.append(ch[0])

    n_chunks = len(starts)
    link_mask_t = torch.zeros((owner.n_dof, n_chunks), device=dev, dtype=torch.float32)
    for ci, first_s in enumerate(chunk_rep_s):
        link_mask_t[:, ci] = owner._sphere_mask_t[:, first_s]

    meta = dict(
        max_chunk=max_chunk,
        n_active=n_chunks,
        starts=torch.tensor(starts, device=dev, dtype=torch.int32).contiguous(),
        ends=torch.tensor(ends, device=dev, dtype=torch.int32).contiguous(),
        sp_idx=torch.tensor(sp_idx, device=dev, dtype=torch.int32).contiguous(),
        link_mask_t=link_mask_t.contiguous(),
        bufs={},
    )
    cache[max_chunk] = meta
    return meta


def get_link_wrench_buf(meta, n, dev):
    buf = meta["bufs"].get(n)
    if buf is None:
        buf = torch.empty((meta["n_active"], 6, n), device=dev, dtype=torch.float32)
        meta["bufs"][n] = buf
    return buf
