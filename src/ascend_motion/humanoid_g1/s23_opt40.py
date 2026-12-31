"""OPT 40: Direct-load (FAST_DIRECT_K=2), K4_FAST for G1-49, and PRM binary early-out S23 self-collision kernel."""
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
def _self_s23_opt40_kernel(
    sph_n3g_ptr, rad_g16_ptr, sph_xyz_ptr,
    active_meta_ptr, hit_cnt_ptr, bmask_ptr,
    gp_ga_ptr, gp_gb_ptr, gp_pmask_ptr, gp_pid_ptr, pa_all_ptr, pb_all_ptr,
    weight_ptr, out_dist_ptr, hit_ia_ptr, hit_ib_ptr, hit_g_ptr,
    n_states, n_pairs,
    S: tl.constexpr, G: tl.constexpr, TILE_G16: tl.constexpr,
    N_GP: tl.constexpr, NW_AL: tl.constexpr, K_MAX: tl.constexpr, K_CHUNK: tl.constexpr,
    USE_K4_FAST: tl.constexpr, FAST_DIRECT_K: tl.constexpr, BINARY_EARLY: tl.constexpr,
    COMPLETE_BIPARTITE: tl.constexpr, COMPUTE_GRAD: tl.constexpr,
):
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
        elif FAST_DIRECT_K > 0 and cnt <= FAST_DIRECT_K:
            # Direct-load ONLY the 1..FAST_DIRECT_K overlapping group pairs (skips loading all 400..674 spheres!)
            base = st * (3 * g16)
            base_m = st * K_MAX
            best_gain = 0.0
            best_gp = N_GP
            has_tie = 0
            for m_i in range(0, cnt):
                mv = tl.load(active_meta_ptr + base_m + m_i)
                gp0 = mv >> 12; ga0 = (mv >> 6) & 63; gb0 = mv & 63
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
                        ax = tl.load(sph_n3g_ptr + base + 0 * g16 + ia0); ay = tl.load(sph_n3g_ptr + base + 1 * g16 + ia0); az = tl.load(sph_n3g_ptr + base + 2 * g16 + ia0); ar = tl.gather(sr, ia0, 0)
                        bx = tl.load(sph_n3g_ptr + base + 0 * g16 + ib0); by = tl.load(sph_n3g_ptr + base + 1 * g16 + ib0); bz = tl.load(sph_n3g_ptr + base + 2 * g16 + ib0); br = tl.gather(sr, ib0, 0)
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
                            mv = tl.load(active_meta_ptr + base_m + m_i)
                            gp0 = mv >> 12; ga0 = (mv >> 6) & 63; gb0 = mv & 63
                            ia0 = ga0 * 16 + li; ib0 = gb0 * 16 + li
                            ax = tl.load(sph_n3g_ptr + base + 0 * g16 + ia0); ay = tl.load(sph_n3g_ptr + base + 1 * g16 + ia0); az = tl.load(sph_n3g_ptr + base + 2 * g16 + ia0); ar = tl.gather(sr, ia0, 0)
                            bx = tl.load(sph_n3g_ptr + base + 0 * g16 + ib0); by = tl.load(sph_n3g_ptr + base + 1 * g16 + ib0); bz = tl.load(sph_n3g_ptr + base + 2 * g16 + ib0); br = tl.gather(sr, ib0, 0)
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
                ax = tl.reshape(tl.gather(sx, ia4, 0), (4, 16)); ay = tl.reshape(tl.gather(sy, ia4, 0), (4, 16)); az = tl.reshape(tl.gather(sz, ia4, 0), (4, 16)); ar = tl.reshape(tl.gather(sr, ia4, 0), (4, 16))
                bx = tl.reshape(tl.gather(sx, ib4, 0), (4, 16)); by = tl.reshape(tl.gather(sy, ib4, 0), (4, 16)); bz = tl.reshape(tl.gather(sz, ib4, 0), (4, 16)); br = tl.reshape(tl.gather(sr, ib4, 0), (4, 16))
                dx = bx[:, None, :] - ax[:, :, None]; dy = by[:, None, :] - ay[:, :, None]; dz = bz[:, None, :] - az[:, :, None]
                rs = ar[:, :, None] + br[:, None, :]
                if COMPLETE_BIPARTITE:
                    pm = mk4[:, None, None] & (ar[:, :, None] >= 0.0) & (br[:, None, :] >= 0.0)
                else:
                    pm = mk4[:, None, None] & (tl.load(gp_pmask_ptr + gp4[:, None, None] * 256 + li[None, :, None] * 16 + lj[None, None, :], mask=mk4[:, None, None], other=0) != 0) & (ar[:, :, None] >= 0.0) & (br[:, None, :] >= 0.0)
                c = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (4, 256))
                if COMPUTE_GRAD:
                    c_kmax = tl.max(c, axis=1)
                    blk_max = tl.max(c_kmax, axis=0)
                    if blk_max > 0.0:
                        is_eq = c_kmax == blk_max
                        n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                        best_gain = blk_max; best_gp = tl.min(tl.where(is_eq, gp4, N_GP), axis=0); has_tie = tl.where(n_eq > 1, 1, 0)
                else:
                    best_gain = tl.max(tl.reshape(c, (1024,)), axis=0)
            elif cnt <= K_MAX:
                base_m = st * K_MAX
                m0 = 0
                while m0 < cnt:
                    if BINARY_EARLY and (not COMPUTE_GRAD) and best_gain > 0.0:
                        m0 = cnt
                    else:
                        mk = (m0 + kc) < cnt
                        mv = tl.load(active_meta_ptr + base_m + m0 + kc, mask=mk, other=0)
                        gp_v = mv >> 12; ga_v = (mv >> 6) & 63; gb_v = mv & 63
                        idx_a = tl.reshape(ga_v[:, None] * 16 + li[None, :], (K16,))
                        idx_b = tl.reshape(gb_v[:, None] * 16 + li[None, :], (K16,))
                        ax = tl.reshape(tl.gather(sx, idx_a, 0), (K_CHUNK, 16)); ay = tl.reshape(tl.gather(sy, idx_a, 0), (K_CHUNK, 16)); az = tl.reshape(tl.gather(sz, idx_a, 0), (K_CHUNK, 16)); ar = tl.reshape(tl.gather(sr, idx_a, 0), (K_CHUNK, 16))
                        bx = tl.reshape(tl.gather(sx, idx_b, 0), (K_CHUNK, 16)); by = tl.reshape(tl.gather(sy, idx_b, 0), (K_CHUNK, 16)); bz = tl.reshape(tl.gather(sz, idx_b, 0), (K_CHUNK, 16)); br = tl.reshape(tl.gather(sr, idx_b, 0), (K_CHUNK, 16))
                        dx = bx[:, None, :] - ax[:, :, None]; dy = by[:, None, :] - ay[:, :, None]; dz = bz[:, None, :] - az[:, :, None]
                        rs = ar[:, :, None] + br[:, None, :]
                        if COMPLETE_BIPARTITE:
                            pm = mk[:, None, None] & (ar[:, :, None] >= 0.0) & (br[:, None, :] >= 0.0)
                        else:
                            pm = mk[:, None, None] & (tl.load(gp_pmask_ptr + gp_v[:, None, None] * 256 + li[None, :, None] * 16 + lj[None, None, :], mask=mk[:, None, None], other=0) != 0) & (ar[:, :, None] >= 0.0) & (br[:, None, :] >= 0.0)
                        c = tl.reshape(tl.where(pm, rs * rs - (dx * dx + dy * dy + dz * dz), 0.0), (K_CHUNK, 256))
                        if COMPUTE_GRAD:
                            c_kmax = tl.max(c, axis=1)
                            blk_max = tl.max(c_kmax, axis=0)
                            if (blk_max > 0.0) & (blk_max >= best_gain):
                                is_eq = c_kmax == blk_max
                                n_eq = tl.sum(is_eq.to(tl.int32), axis=0)
                                cand_gp = tl.min(tl.where(is_eq, gp_v, N_GP), axis=0)
                                if blk_max > best_gain:
                                    best_gain = blk_max; best_gp = cand_gp; has_tie = tl.where(n_eq > 1, 1, 0)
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
