"""OPT 15: 100% Bit-Exact Dynamic L-BFGS Fused1 Kernel (skips backtrack two-loop + k >= new_count wasted iterations)."""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CANN-only containers without triton
    triton = None
    tl = None


def _jit_or_stub(fn):
    return triton.jit(fn) if triton is not None else fn


@_jit_or_stub
def _lbfgs_v090_fused1_dyn_kernel(
    q_ptr, grad_ptr,          # [B, D] read-only
    x0_ptr, g0_ptr,           # [B, D] read-once then write-once
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B] read-prior-slots, write-new-slot (k=0 reg-forwarded!)
    head_ptr, count_ptr,      # [B] read-once then write-once
    curv_ptr, ls_stat_ptr,    # [B] read-only
    dir_ptr,                  # [B, D] read-once then write-once
    scales_ptr,               # [M_LS] read-only
    beta_ptr,                 # [B] read-only
    step_max_ptr,             # [D] read-only
    cand_ptr,                 # [B, M_LS, D] write-only
    eps,
    B: tl.constexpr, M: tl.constexpr, TILE_M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    M_LS: tl.constexpr, SCALE_STEP: tl.constexpr, GEOMETRIC: tl.constexpr,
):
    """Bit-exact dynamic L-BFGS fused1:
    1. When backtrack (ls_stat == 5): skips commit + entire two-loop recursion + dir write.
    2. When new_count == 0: skips all history loads & reductions (r = g * eps).
    3. Dynamic loops range(1, new_count) and k = new_count - 1..1: skips all k >= new_count wasted GM loads & sums!
    """
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d

    q = tl.load(q_ptr + bd, mask=mask, other=0.0)
    ls_stat = tl.load(ls_stat_ptr + b).to(tl.int32)
    backtrack = ls_stat == 5

    if backtrack:
        new_dir = tl.load(dir_ptr + bd, mask=mask, other=0.0)
    else:
        mi = tl.arange(0, TILE_M)
        g = tl.load(grad_ptr + bd, mask=mask, other=0.0)
        x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
        g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)
        head = tl.load(head_ptr + b).to(tl.int32)
        count = tl.load(count_ptr + b).to(tl.int32)
        curv = tl.load(curv_ptr + b).to(tl.int32)

        s_new = q - x0
        y_new = g - g0
        sy = tl.sum(tl.where(mask, s_new * y_new, 0.0), axis=0)
        sy_fin = (sy == sy) & (tl.abs(sy) < 1.0e38)
        recip = 1.0 / tl.where(sy > 0.0, sy, 1.0)
        rec_fin = (recip == recip) & (tl.abs(recip) < 1.0e38)
        commit = (curv != 0) & (sy > 0.0) & sy_fin & (recip > 0.0) & rec_fin

        slot = tl.where((head >= 0) & (head < M), head, 0)
        if commit:
            slot_off = (slot * B + b) * D + d
            tl.store(s_ptr + slot_off, s_new, mask=mask)
            tl.store(y_ptr + slot_off, y_new, mask=mask)
            tl.store(rho_ptr + slot * B + b, recip)

        tl.store(x0_ptr + bd, q, mask=mask)
        tl.store(g0_ptr + bd, g, mask=mask)

        c_inc = tl.where(commit, 1, 0)
        new_head = (head + c_inc) % M
        new_count = tl.minimum(count + c_inc, M)
        tl.store(head_ptr + b, new_head.to(head_ptr.dtype.element_ty))
        tl.store(count_ptr + b, new_count.to(count_ptr.dtype.element_ty))

        if new_count == 0:
            r = g * eps
        else:
            r = g
            alpha_vec = tl.zeros([TILE_M], dtype=tl.float32)

            # k = 0 (register-forwarded when commit=True, GM load when commit=False)
            l0 = (new_head - 1 + M) % M
            if commit:
                s0 = s_new
                y0 = y_new
                rho0 = recip
            else:
                off0 = (l0 * B + b) * D + d
                s0 = tl.load(s_ptr + off0, mask=mask, other=0.0)
                y0 = tl.load(y_ptr + off0, mask=mask, other=0.0)
                rho0 = tl.load(rho_ptr + l0 * B + b)

            a0 = rho0 * tl.sum(tl.where(mask, s0 * r, 0.0), axis=0)
            r = r - a0 * y0
            alpha_vec = tl.where(mi == 0, a0, alpha_vec)

            # Backward loop: ONLY active slots 1 .. new_count - 1!
            for k in range(1, new_count):
                logical = (new_head - 1 - k + M) % M
                off = (logical * B + b) * D + d
                sk = tl.load(s_ptr + off, mask=mask, other=0.0)
                yk = tl.load(y_ptr + off, mask=mask, other=0.0)
                rk = tl.load(rho_ptr + logical * B + b)
                ak = rk * tl.sum(tl.where(mask, sk * r, 0.0), axis=0)
                r = r - ak * yk
                alpha_vec = tl.where(mi == k, ak, alpha_vec)

            # Initial Hessian scaling gamma from newest slot (s0, y0, rho0 in registers!)
            yy = tl.sum(tl.where(mask, y0 * y0, 0.0), axis=0)
            if GEOMETRIC:
                ss = tl.sum(tl.where(mask, s0 * s0, 0.0), axis=0)
                ratio = tl.where(yy > 0.0, ss / yy, -1.0)
                gamma_raw = tl.where(ratio > 0.0, tl.sqrt(tl.maximum(ratio, 0.0)), -1.0)
            else:
                denom = rho0 * yy
                gamma_raw = tl.where(denom > 0.0, 1.0 / denom, -1.0)
            g_ok = (gamma_raw == gamma_raw) & (tl.abs(gamma_raw) < 1.0e38) & (gamma_raw > 0.0)
            gamma = tl.where(g_ok, gamma_raw, eps)
            r = r * gamma

            # Forward loop: ONLY active slots new_count - 1 down to 1 (scf.for — 0.000e+00 bit-exact!)
            n_rem = new_count - 1
            for _rev in range(0, n_rem):
                k = n_rem - _rev
                logical = (new_head - 1 - k + M) % M
                off = (logical * B + b) * D + d
                sk = tl.load(s_ptr + off, mask=mask, other=0.0)
                yk = tl.load(y_ptr + off, mask=mask, other=0.0)
                rk = tl.load(rho_ptr + logical * B + b)
                ak = tl.sum(tl.where(mi == k, alpha_vec, 0.0), axis=0)
                corr = ak - rk * tl.sum(tl.where(mask, yk * r, 0.0), axis=0)
                r = r + corr * sk

            # k = 0 forward (from registers!)
            corr0 = a0 - rho0 * tl.sum(tl.where(mask, y0 * r, 0.0), axis=0)
            r = r + corr0 * s0

        if SCALE_STEP:
            smax = tl.load(step_max_ptr + d, mask=mask, other=1.0)
            ratio_s = tl.where(mask, tl.abs(r) / smax, 0.0)
            max_r = tl.maximum(tl.max(ratio_s, axis=0), 1.0)
            r = r / max_r

        new_dir = -r
        tl.store(dir_ptr + bd, new_dir, mask=mask)

    bv = tl.load(beta_ptr + b)
    for j in range(0, M_LS):
        sc = tl.load(scales_ptr + j)
        cand = q + (bv * sc) * new_dir
        tl.store(cand_ptr + (b * M_LS + j) * D + d, cand, mask=mask)


@_jit_or_stub
def _lbfgs_v090_commit_tiled_dyn_kernel(
    q_ptr, grad_ptr,          # [B, D]
    x0_ptr, g0_ptr,           # [B, D]
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B]
    head_ptr, count_ptr,      # [B]
    curv_ptr, ls_stat_ptr,    # [B]
    B: tl.constexpr, M: tl.constexpr, D: tl.constexpr, TILE_D: tl.constexpr,
):
    """Bit-exact dynamic Pass 1 of large-D (>512) L-BFGS: early-returns on backtrack and skips s/y stores if !commit."""
    b = tl.program_id(0)
    ls_stat = tl.load(ls_stat_ptr + b).to(tl.int32)
    if ls_stat == 5:
        return
    head = tl.load(head_ptr + b).to(tl.int32)
    count = tl.load(count_ptr + b).to(tl.int32)
    curv = tl.load(curv_ptr + b).to(tl.int32)

    sy = 0.0
    if curv != 0:
        for d0 in range(0, D, TILE_D):
            d = d0 + tl.arange(0, TILE_D)
            mask = d < D
            bd = b * D + d
            q = tl.load(q_ptr + bd, mask=mask, other=0.0)
            g = tl.load(grad_ptr + bd, mask=mask, other=0.0)
            x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
            g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)
            sy = sy + tl.sum(tl.where(mask, (q - x0) * (g - g0), 0.0), axis=0)

    sy_fin = (sy == sy) & (tl.abs(sy) < 1.0e38)
    recip = 1.0 / tl.where(sy > 0.0, sy, 1.0)
    rec_fin = (recip == recip) & (tl.abs(recip) < 1.0e38)
    commit = (curv != 0) & (sy > 0.0) & sy_fin & (recip > 0.0) & rec_fin
    slot = tl.where((head >= 0) & (head < M), head, 0)

    if commit:
        for d0 in range(0, D, TILE_D):
            d = d0 + tl.arange(0, TILE_D)
            mask = d < D
            bd = b * D + d
            q = tl.load(q_ptr + bd, mask=mask, other=0.0)
            g = tl.load(grad_ptr + bd, mask=mask, other=0.0)
            x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
            g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)
            slot_off = (slot * B + b) * D + d
            tl.store(s_ptr + slot_off, q - x0, mask=mask)
            tl.store(y_ptr + slot_off, g - g0, mask=mask)
            tl.store(x0_ptr + bd, q, mask=mask)
            tl.store(g0_ptr + bd, g, mask=mask)
        tl.store(rho_ptr + slot * B + b, recip)
        tl.store(head_ptr + b, ((head + 1) % M).to(head_ptr.dtype.element_ty))
        tl.store(count_ptr + b, tl.minimum(count + 1, M).to(count_ptr.dtype.element_ty))
    else:
        for d0 in range(0, D, TILE_D):
            d = d0 + tl.arange(0, TILE_D)
            mask = d < D
            bd = b * D + d
            tl.store(x0_ptr + bd, tl.load(q_ptr + bd, mask=mask, other=0.0), mask=mask)
            tl.store(g0_ptr + bd, tl.load(grad_ptr + bd, mask=mask, other=0.0), mask=mask)


@_jit_or_stub
def _lbfgs_v090_twoloop_large_dyn_kernel(
    q_ptr, grad_ptr,          # [B, D]
    s_ptr, y_ptr, rho_ptr,    # [M, B, D] / [M, B]
    head_ptr, count_ptr,      # [B]
    ls_stat_ptr,              # [B]
    dir_ptr,                  # [B, D]
    scales_ptr,               # [M_LS]
    beta_ptr,                 # [B]
    step_max_ptr,             # [D]
    cand_ptr,                 # [B, M_LS, D]
    eps,
    B: tl.constexpr, M: tl.constexpr, TILE_M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    M_LS: tl.constexpr, SCALE_STEP: tl.constexpr, GEOMETRIC: tl.constexpr,
):
    """Bit-exact FormB dynamic Pass 2 of large-D (>512) L-BFGS (backtrack skip + scf.for active bounds)."""
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d

    ls_stat = tl.load(ls_stat_ptr + b).to(tl.int32)
    if ls_stat == 5:
        new_dir = tl.load(dir_ptr + bd, mask=mask, other=0.0)
    else:
        mi = tl.arange(0, TILE_M)
        new_head = tl.load(head_ptr + b).to(tl.int32)
        new_count = tl.load(count_ptr + b).to(tl.int32)
        r = tl.load(grad_ptr + bd, mask=mask, other=0.0)

        if new_count == 0:
            r = r * eps
        else:
            alpha_vec = tl.zeros([TILE_M], dtype=tl.float32)
            for k in range(0, new_count):
                logical = (new_head - 1 - k + M) % M
                off = (logical * B + b) * D + d
                sk = tl.load(s_ptr + off, mask=mask, other=0.0)
                yk = tl.load(y_ptr + off, mask=mask, other=0.0)
                rk = tl.load(rho_ptr + logical * B + b)
                ak = rk * tl.sum(tl.where(mask, sk * r, 0.0), axis=0)
                r = r - ak * yk
                alpha_vec = tl.where(mi == k, ak, alpha_vec)

            l0 = (new_head - 1 + M) % M
            off0 = (l0 * B + b) * D + d
            y0 = tl.load(y_ptr + off0, mask=mask, other=0.0)
            yy = tl.sum(tl.where(mask, y0 * y0, 0.0), axis=0)
            if GEOMETRIC:
                s0 = tl.load(s_ptr + off0, mask=mask, other=0.0)
                ss = tl.sum(tl.where(mask, s0 * s0, 0.0), axis=0)
                ratio = tl.where(yy > 0.0, ss / yy, -1.0)
                gamma_raw = tl.where(ratio > 0.0, tl.sqrt(tl.maximum(ratio, 0.0)), -1.0)
            else:
                rho0 = tl.load(rho_ptr + l0 * B + b)
                denom = rho0 * yy
                gamma_raw = tl.where(denom > 0.0, 1.0 / denom, -1.0)
            g_ok = (gamma_raw == gamma_raw) & (tl.abs(gamma_raw) < 1.0e38) & (gamma_raw > 0.0)
            gamma = tl.where(g_ok, gamma_raw, eps)
            r = r * gamma

            for _rev in range(0, new_count):
                k = (new_count - 1) - _rev
                logical = (new_head - 1 - k + M) % M
                off = (logical * B + b) * D + d
                sk = tl.load(s_ptr + off, mask=mask, other=0.0)
                yk = tl.load(y_ptr + off, mask=mask, other=0.0)
                rk = tl.load(rho_ptr + logical * B + b)
                ak = tl.sum(tl.where(mi == k, alpha_vec, 0.0), axis=0)
                corr = ak - rk * tl.sum(tl.where(mask, yk * r, 0.0), axis=0)
                r = r + corr * sk

        if SCALE_STEP:
            smax = tl.load(step_max_ptr + d, mask=mask, other=1.0)
            ratio_s = tl.where(mask, tl.abs(r) / smax, 0.0)
            max_r = tl.maximum(tl.max(ratio_s, axis=0), 1.0)
            r = r / max_r

        new_dir = -r
        tl.store(dir_ptr + bd, new_dir, mask=mask)

    q = tl.load(q_ptr + bd, mask=mask, other=0.0)
    bv = tl.load(beta_ptr + b)
    for j in range(0, M_LS):
        sc = tl.load(scales_ptr + j)
        cand = q + (bv * sc) * new_dir
        tl.store(cand_ptr + (b * M_LS + j) * D + d, cand, mask=mask)
