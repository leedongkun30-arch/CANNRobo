from functools import lru_cache
import numpy as np
import torch
import triton
import triton.language as tl

try:
    import pypto_pro.language as pl
    _PYPTO_OK = True
except ImportError:
    try:
        import pypto.language as pl
        _PYPTO_OK = True
    except ImportError:
        pl = None
        _PYPTO_OK = False

_INF = 1.0e38
_SEED_THREADS = 256


@lru_cache(maxsize=8)
def _build_seed_build_w3_kernel(B: int, G: int, D: int, n_tiles: int, cell: int, threads: int):
    fp32 = pl.DT_FP32
    i32 = pl.DT_INT32
    tot_cells = n_tiles * cell

    @pl.vector_function(mode="simt")
    def fmax_pos(x, fl):
        out = fl
        if pl.simt.isfinite(x):
            if x >= fl:
                out = x
        return out

    @pl.vector_function(mode="simt")
    def pow_2_3(v):
        y = pl.simt.exp2(0.6666666865348816 * pl.simt.log2(v))
        if pl.simt.isfinite(y):
            if y > 0.0:
                v2 = v * v
                y = y * 0.6666666865348816 + v2 / (3.0 * y * y)
        return y

    @pl.vector_function(mode="simt", max_threads=threads)
    def body(
        q1_in, q2_in, q3_in,
        tc_a_in, tc_b_in, tc_g_in,
        vlim_in, alim_in, jlim_in, low_in, high_in,
        ref_spd_in, fix_st_in,
        g_dst_tile, g_dst_row, g_f0, g_b0, g_b1, g_b2,
        vel_sc_out, b_tp_out, b_tm_out,
        acc_out, trq_out, jrk_out, dual_g_out,
        ctrl_out, best_out, dual_c_out, fixed_out,
        best_cost_out, numerical_out, accepted_out,
        base_out, feas_out, unif_dur_out, t_red_out,
    ):
        b = pl.simt.block_idx().x
        tid = pl.simt.linear_thread_idx()
        if b < B:
            lo_t = 0.0
            hi_t = _INF
            ok_t = 1.0
            gd_tot = G * D
            for idx in pl.range(tid, gd_tot, threads):
                g = idx // D
                d = idx % D
                off = (b * G + g) * D + d
                v = q1_in[off]; a = q2_in[off]; j = q3_in[off]
                ad = tc_a_in[off]; bd = tc_b_in[off]; gr = tc_g_in[off]
                vl = vlim_in[d]; al = alim_in[d]; jl = jlim_in[d]
                lo_l = low_in[d]; hi_l = high_in[d]

                if not (pl.simt.isfinite(v) and pl.simt.isfinite(a) and pl.simt.isfinite(j) and pl.simt.isfinite(bd) and pl.simt.isfinite(gr)):
                    ok_t = 0.0
                else:
                    av = pl.simt.abs(v)
                    if av > 0.0:
                        r = vl / av
                        bv = r * r
                        if bv < hi_t: hi_t = bv
                    aa = pl.simt.abs(a)
                    if aa > 0.0:
                        ba = al / aa
                        if ba < hi_t: hi_t = ba
                    aj = pl.simt.abs(j)
                    if aj > 0.0:
                        bj = pow_2_3(jl / aj)
                        if bj < hi_t: hi_t = bj
                    if bd != 0.0:
                        lft = (lo_l - gr) / bd
                        rgt = (hi_l - gr) / bd
                        mn = lft; mx = rgt
                        if rgt < lft:
                            mn = rgt; mx = lft
                        if mn > lo_t: lo_t = mn
                        if mx < hi_t: hi_t = mx
                    else:
                        if (gr < lo_l) or (gr > hi_l):
                            ok_t = 0.0

            rb = (b * threads + tid) * 3
            t_red_out[rb + 0] = lo_t
            t_red_out[rb + 1] = hi_t
            t_red_out[rb + 2] = ok_t
            pl.simt.syncthreads()

            if tid == 0:
                lo_all = 0.0; hi_all = _INF; ok_all = 1.0
                for t in pl.range(0, threads):
                    tb = (b * threads + t) * 3
                    lt = t_red_out[tb + 0]; ht = t_red_out[tb + 1]; ot = t_red_out[tb + 2]
                    if lt > lo_all: lo_all = lt
                    if ht < hi_all: hi_all = ht
                    if ot < 0.5: ok_all = 0.0

                if not pl.simt.isfinite(hi_all): hi_all = 1.0
                if hi_all >= _INF * 0.5: hi_all = 1.0

                rs = ref_spd_in[b]
                fs = fix_st_in[b]
                rs_ok = 0.0
                if pl.simt.isfinite(rs):
                    if rs > 0.0: rs_ok = 1.0

                feas = 0.0
                if fs > 0.5:
                    feas = rs_ok
                else:
                    if (ok_all > 0.5) and (hi_all > 0.0) and (hi_all >= lo_all):
                        if (rs == 0.0) or (rs_ok > 0.5):
                            feas = 1.0

                margin = 1.0e-4 * (hi_all - lo_all)
                base_v = fmax_pos(0.5 * (hi_all + lo_all), 1.0e-12)
                stat_ref = (rs != 0.0) and (fs < 0.5)
                if stat_ref:
                    low_int = fmax_pos(lo_all + margin, 1.0e-12)
                    ref_b = hi_all - margin
                    if rs < ref_b: ref_b = rs
                    if low_int > ref_b: ref_b = low_int
                    base_v = ref_b
                if fs > 0.5: base_v = rs
                if feas < 0.5: base_v = 1.0

                y_init = 1.0
                if (feas > 0.5) and (fs < 0.5) and (not stat_ref):
                    y_init = (hi_all - margin) / base_v

                unif_dur = pl.simt.rsqrt(fmax_pos(y_init, 1.0e-30)) * pl.simt.rsqrt(fmax_pos(base_v, 1.0e-30))
                best_c = pl.simt.rsqrt(fmax_pos(y_init, 1.0e-30))

                base_out[b] = base_v
                feas_out[b] = feas
                unif_dur_out[b] = unif_dur
                best_cost_out[b] = best_c
                numerical_out[b] = 1
                accepted_out[b] = 0

                vb = b * 32
                for k in pl.range(0, 32):
                    ctrl_out[vb + k] = y_init
                    best_out[vb + k] = y_init
                    dual_c_out[vb + k] = 1.0e-4
                    fx = 0
                    if (fs > 0.5) and (k < 2):
                        fx = 1
                    fixed_out[vb + k] = fx
            pl.simt.syncthreads()

            base_v = base_out[b]
            feas_b = feas_out[b] > 0.5
            fix0_b = fix_st_in[b] > 0.5

            # Zero padded cells & fill active rows in tile-packed [B, N_TILES, CELL] layout
            for idx in pl.range(tid, gd_tot, threads):
                g = idx // D
                d = idx % D
                t_i = g_dst_tile[g]
                r_i = g_dst_row[g]
                # TD = 8 (next_power_of_2(max(D,8)))
                fi = r_i * 8 + d
                cell_off = (b * n_tiles + t_i) * cell + fi
                off4 = (b * n_tiles + t_i) * (4 * cell) + fi
                off7 = (b * n_tiles + t_i) * (7 * cell) + fi

                is_f0 = g_f0[g] > 0.5
                lin_act = feas_b and (not (fix0_b and is_f0))
                jrk_act = feas_b

                off = (b * G + g) * D + d
                q1 = q1_in[off]; q2 = q2_in[off]; q3 = q3_in[off]
                ad = tc_a_in[off]; bd = tc_b_in[off]; gr = tc_g_in[off]
                vl = vlim_in[d]; al = alim_in[d]; jl = jlim_in[d]
                lo_l = low_in[d]; hi_l = high_in[d]
                alo = pl.simt.abs(lo_l); ahi = pl.simt.abs(hi_l)
                tsc = ahi
                if alo > tsc: tsc = alo
                if tsc < 1.0e-12: tsc = 1.0e-12

                if lin_act:
                    vel_sc_out[cell_off] = q1 * q1 * (base_v / (vl * vl))
                    b_tp_out[cell_off] = (hi_l - gr) / tsc
                    b_tm_out[cell_off] = (gr - lo_l) / tsc
                else:
                    vel_sc_out[cell_off] = 0.0
                    b_tp_out[cell_off] = 1.0
                    b_tm_out[cell_off] = 1.0

                inv_al = base_v / al
                inv_tsc = base_v / tsc
                inv_jl = base_v / jl
                for c in pl.range(0, 4):
                    b0c = g_b0[g * 4 + c]; b1c = g_b1[g * 4 + c]; b2c = g_b2[g * 4 + c]
                    if lin_act:
                        acc_out[off4 + c * cell] = (q2 * b0c + 0.5 * q1 * b1c) * inv_al
                        trq_out[off4 + c * cell] = (bd * b0c + 0.5 * ad * b1c) * inv_tsc
                    else:
                        acc_out[off4 + c * cell] = 0.0
                        trq_out[off4 + c * cell] = 0.0
                    if jrk_act:
                        jrk_out[off4 + c * cell] = (q3 * b0c + 1.5 * q2 * b1c + 0.5 * q1 * b2c) * inv_jl
                    else:
                        jrk_out[off4 + c * cell] = 0.0
                for k in pl.range(0, 7):
                    dual_g_out[off7 + k * cell] = 1.0e-4

    @pl.jit(name=f"p4a_w3_seed_build2_b{B}_g{G}_d{D}_nt{n_tiles}_c{cell}")
    def kernel(
        q1_in: pl.Tensor((B * G * D,), fp32),
        q2_in: pl.Tensor((B * G * D,), fp32),
        q3_in: pl.Tensor((B * G * D,), fp32),
        tc_a_in: pl.Tensor((B * G * D,), fp32),
        tc_b_in: pl.Tensor((B * G * D,), fp32),
        tc_g_in: pl.Tensor((B * G * D,), fp32),
        vlim_in: pl.Tensor((D,), fp32),
        alim_in: pl.Tensor((D,), fp32),
        jlim_in: pl.Tensor((D,), fp32),
        low_in: pl.Tensor((D,), fp32),
        high_in: pl.Tensor((D,), fp32),
        ref_spd_in: pl.Tensor((B,), fp32),
        fix_st_in: pl.Tensor((B,), fp32),
        g_dst_tile: pl.Tensor((G,), i32),
        g_dst_row: pl.Tensor((G,), i32),
        g_f0: pl.Tensor((G,), fp32),
        g_b0: pl.Tensor((G * 4,), fp32),
        g_b1: pl.Tensor((G * 4,), fp32),
        g_b2: pl.Tensor((G * 4,), fp32),
        vel_sc_out: pl.Tensor((B * tot_cells,), fp32),
        b_tp_out: pl.Tensor((B * tot_cells,), fp32),
        b_tm_out: pl.Tensor((B * tot_cells,), fp32),
        acc_out: pl.Tensor((B * 4 * tot_cells,), fp32),
        trq_out: pl.Tensor((B * 4 * tot_cells,), fp32),
        jrk_out: pl.Tensor((B * 4 * tot_cells,), fp32),
        dual_g_out: pl.Tensor((B * 7 * tot_cells,), fp32),
        ctrl_out: pl.Tensor((B * 32,), fp32),
        best_out: pl.Tensor((B * 32,), fp32),
        dual_c_out: pl.Tensor((B * 32,), fp32),
        fixed_out: pl.Tensor((B * 32,), pl.DT_INT8),
        best_cost_out: pl.Tensor((B,), fp32),
        numerical_out: pl.Tensor((B,), pl.DT_INT8),
        accepted_out: pl.Tensor((B,), pl.DT_INT8),
        base_out: pl.Tensor((B,), fp32),
        feas_out: pl.Tensor((B,), fp32),
        unif_dur_out: pl.Tensor((B,), fp32),
        t_red_out: pl.Tensor((B * threads * 3,), fp32),
    ):
        with pl.section_vector():
            body[threads](
                q1_in, q2_in, q3_in, tc_a_in, tc_b_in, tc_g_in,
                vlim_in, alim_in, jlim_in, low_in, high_in,
                ref_spd_in, fix_st_in,
                g_dst_tile, g_dst_row, g_f0, g_b0, g_b1, g_b2,
                vel_sc_out, b_tp_out, b_tm_out, acc_out, trq_out, jrk_out, dual_g_out,
                ctrl_out, best_out, dual_c_out, fixed_out,
                best_cost_out, numerical_out, accepted_out,
                base_out, feas_out, unif_dur_out, t_red_out,
            )
    return kernel


@triton.jit
def _w3_fused_band_chol_bwd_kernel(
    span_h_ptr, span_g_ptr, tile_ok_ptr,
    ctrl_ptr, dual_c_ptr, fixed_ptr,
    l_band_ptr, scale_ptr, grad_ptr,
    pred_ptr, valid_out_ptr,
    N_TILES: tl.constexpr,
    T_PAD: tl.constexpr,
    MAX_PER_SPAN: tl.constexpr,
):
    """Fused Zero-Gather Band-Reduce + Banded-Cholesky + FwdSub + BwdSub (3 launches -> 1 launch!)."""
    b = tl.program_id(0); k = tl.arange(0, 32); ti = tl.arange(0, T_PAD); mt = ti < N_TILES
    ok_all = tl.sum(tl.where(mt & (tl.load(tile_ok_ptr + b * T_PAD + ti, mask=mt, other=1) == 0), 1, 0), axis=0) == 0
    d0 = tl.zeros([32], dtype=tl.float32); d1 = tl.zeros([32], dtype=tl.float32)
    d2 = tl.zeros([32], dtype=tl.float32); d3 = tl.zeros([32], dtype=tl.float32); gv = tl.zeros([32], dtype=tl.float32)
    m1 = k >= 1; m2 = k >= 2; m3 = k >= 3
    for slot in tl.static_range(0, MAX_PER_SPAN):
        sh = (b * MAX_PER_SPAN + slot) * (10 * 32)
        d0 += tl.load(span_h_ptr + sh + 0 * 32 + k) + tl.load(span_h_ptr + sh + 2 * 32 + (k - 1), mask=m1, other=0.0) + tl.load(span_h_ptr + sh + 5 * 32 + (k - 2), mask=m2, other=0.0) + tl.load(span_h_ptr + sh + 9 * 32 + (k - 3), mask=m3, other=0.0)
        d1 += tl.load(span_h_ptr + sh + 1 * 32 + k) + tl.load(span_h_ptr + sh + 4 * 32 + (k - 1), mask=m1, other=0.0) + tl.load(span_h_ptr + sh + 8 * 32 + (k - 2), mask=m2, other=0.0)
        d2 += tl.load(span_h_ptr + sh + 3 * 32 + k) + tl.load(span_h_ptr + sh + 7 * 32 + (k - 1), mask=m1, other=0.0)
        d3 += tl.load(span_h_ptr + sh + 6 * 32 + k)
        sg = (b * MAX_PER_SPAN + slot) * (4 * 32)
        gv += tl.load(span_g_ptr + sg + 0 * 32 + k) + tl.load(span_g_ptr + sg + 1 * 32 + (k - 1), mask=m1, other=0.0) + tl.load(span_g_ptr + sg + 2 * 32 + (k - 2), mask=m2, other=0.0) + tl.load(span_g_ptr + sg + 3 * 32 + (k - 3), mask=m3, other=0.0)

    vbase = b * 32
    y = tl.load(ctrl_ptr + vbase + k); lc = tl.load(dual_c_ptr + vbase + k)
    fix0 = tl.load(fixed_ptr + vbase + k) != 0
    fix1 = tl.load(fixed_ptr + vbase + tl.minimum(k + 1, 31)) != 0
    fix2 = tl.load(fixed_ptr + vbase + tl.minimum(k + 2, 31)) != 0
    fix3 = tl.load(fixed_ptr + vbase + tl.minimum(k + 3, 31)) != 0

    d0 = d0 + lc / tl.maximum(y, 1.0e-12); diag_raw = d0
    d0 = tl.where(fix0, 1.0, d0)
    d1 = tl.where(fix0 | fix1 | (k + 1 >= 32), 0.0, d1)
    d2 = tl.where(fix0 | fix2 | (k + 2 >= 32), 0.0, d2)
    d3 = tl.where(fix0 | fix3 | (k + 3 >= 32), 0.0, d3)

    sc = tl.where(fix0, 1.0, 1.0 / tl.sqrt(tl.maximum(diag_raw, 1.0e-20)))
    sc1 = tl.gather(sc, tl.minimum(k + 1, 31), 0)
    sc2 = tl.gather(sc, tl.minimum(k + 2, 31), 0)
    sc3 = tl.gather(sc, tl.minimum(k + 3, 31), 0)

    sd0 = d0 * sc * sc + 1.0e-6
    sd1 = tl.where(k + 1 < 32, d1 * sc * sc1, 0.0)
    sd2 = tl.where(k + 2 < 32, d2 * sc * sc2, 0.0)
    sd3 = tl.where(k + 3 < 32, d3 * sc * sc3, 0.0)

    y_bad = tl.sum(tl.where((y == y) & (y > 0.0) & (y < 1.0e38), 0, 1), axis=0)
    h_bad = tl.sum(tl.where(
        (sd0 == sd0) & (tl.abs(sd0) < 1.0e38) & (sd1 == sd1) & (tl.abs(sd1) < 1.0e38)
        & (sd2 == sd2) & (tl.abs(sd2) < 1.0e38) & (sd3 == sd3) & (tl.abs(sd3) < 1.0e38), 0, 1), axis=0)
    ok = tl.where(ok_all & (y_bad == 0) & (h_bad == 0), 1, 0)

    g_clean = tl.where(fix0, 0.0, gv)
    tl.store(scale_ptr + vbase + k, sc)
    tl.store(grad_ptr + vbase + k, g_clean)

    lb = b * 128
    tl.store(l_band_ptr + lb + 0 * 32 + k, tl.where(ok != 0, sd0, 1.0))
    tl.store(l_band_ptr + lb + 1 * 32 + k, tl.where(ok != 0, sd1, 0.0))
    tl.store(l_band_ptr + lb + 2 * 32 + k, tl.where(ok != 0, sd2, 0.0))
    tl.store(l_band_ptr + lb + 3 * 32 + k, tl.where(ok != 0, sd3, 0.0))
    tl.store(pred_ptr + vbase + k, -g_clean * sc)

    a00 = tl.load(l_band_ptr + lb + 0 * 32 + 0)
    a10 = tl.load(l_band_ptr + lb + 1 * 32 + 0); a11 = tl.load(l_band_ptr + lb + 0 * 32 + 1)
    a20 = tl.load(l_band_ptr + lb + 2 * 32 + 0); a21 = tl.load(l_band_ptr + lb + 1 * 32 + 1); a22 = tl.load(l_band_ptr + lb + 0 * 32 + 2)
    a30 = tl.load(l_band_ptr + lb + 3 * 32 + 0); a31 = tl.load(l_band_ptr + lb + 2 * 32 + 1); a32 = tl.load(l_band_ptr + lb + 1 * 32 + 2); a33 = tl.load(l_band_ptr + lb + 0 * 32 + 3)

    z1 = 0.0; z2 = 0.0; z3 = 0.0
    p1_c1 = 0.0; p1_c2 = 0.0; p1_c3 = 0.0
    p2_c2 = 0.0; p2_c3 = 0.0; p3_c3 = 0.0

    for p in range(0, 32):
        is_fin = (a00 == a00) & (tl.abs(a00) < 1.0e38)
        ok = tl.where(is_fin & (a00 > 0.0), ok, 0)
        safe_d = tl.maximum(tl.where(is_fin, a00, 1.0), 1.0e-20)
        root = tl.sqrt(safe_d)
        inv_r = 1.0 / root
        c1 = tl.where(p + 1 < 32, a10 * inv_r, 0.0)
        c2 = tl.where(p + 2 < 32, a20 * inv_r, 0.0)
        c3 = tl.where(p + 3 < 32, a30 * inv_r, 0.0)

        n00 = a11 - c1 * c1; n10 = a21 - c2 * c1; n11 = a22 - c2 * c2
        n20 = a31 - c3 * c1; n21 = a32 - c3 * c2; n22 = a33 - c3 * c3

        if p + 4 < 32:
            a30 = tl.load(l_band_ptr + lb + 3 * 32 + p + 1)
            a31 = tl.load(l_band_ptr + lb + 2 * 32 + p + 2)
            a32 = tl.load(l_band_ptr + lb + 1 * 32 + p + 3)
            a33 = tl.load(l_band_ptr + lb + 0 * 32 + p + 4)
        else:
            a30 = 0.0; a31 = 0.0; a32 = 0.0; a33 = 1.0
        a00 = n00; a10 = n10; a11 = n11; a20 = n20; a21 = n21; a22 = n22

        tl.store(l_band_ptr + lb + 0 * 32 + p, root)
        tl.store(l_band_ptr + lb + 1 * 32 + p, c1)
        tl.store(l_band_ptr + lb + 2 * 32 + p, c2)
        tl.store(l_band_ptr + lb + 3 * 32 + p, c3)

        bi = tl.load(pred_ptr + vbase + p)
        zp = (bi - p1_c1 * z1 - p2_c2 * z2 - p3_c3 * z3) * inv_r
        tl.store(pred_ptr + vbase + p, zp)
        z3 = z2; z2 = z1; z1 = zp
        p3_c3 = p2_c3; p2_c2 = p1_c2; p2_c3 = p1_c3
        p1_c1 = c1; p1_c2 = c2; p1_c3 = c3

    y1 = 0.0; y2 = 0.0; y3 = 0.0
    for rev in range(0, 32):
        i = 31 - rev
        zi = tl.load(pred_ptr + vbase + i)
        d0l = tl.load(l_band_ptr + lb + 0 * 32 + i)
        u1 = tl.where(i + 1 < 32, tl.load(l_band_ptr + lb + 1 * 32 + i), 0.0)
        u2 = tl.where(i + 2 < 32, tl.load(l_band_ptr + lb + 2 * 32 + i), 0.0)
        u3 = tl.where(i + 3 < 32, tl.load(l_band_ptr + lb + 3 * 32 + i), 0.0)
        yi = (zi - u1 * y1 - u2 * y2 - u3 * y3) / d0l
        val = yi * tl.load(scale_ptr + vbase + i)
        ok = tl.where((val == val) & (tl.abs(val) < 1.0e38), ok, 0)
        tl.store(pred_ptr + vbase + i, val)
        y3 = y2; y2 = y1; y1 = yi

    if ok == 0:
        tl.store(pred_ptr + vbase + k, tl.zeros([32], dtype=tl.float32))
    tl.store(valid_out_ptr + b, ok.to(tl.int8))


@triton.jit
def _w3_fused_affine_fwd_bwd_kernel(
    tile_aff_s_ptr, span_aff_ptr,
    ctrl_ptr, dual_c_ptr, pred_ptr,
    grad_ptr, fixed_ptr,
    l_band_ptr, scale_ptr, valid_in_ptr,
    center_ptr, corr_ptr, dsdl_c_ptr, valid_out_ptr,
    inv_m_tot,
    N_TILES: tl.constexpr,
    T_PAD: tl.constexpr,
    MAX_PER_SPAN: tl.constexpr,
):
    """Fused Zero-Gather Affine-Reduce-RHS + FwdSub + BwdSub (3 launches -> 1 launch!)."""
    b = tl.program_id(0); k = tl.arange(0, 32); ti = tl.arange(0, T_PAD); mt = ti < N_TILES; inf_v = 1.0e38
    ta = b * (6 * T_PAD) + ti
    ap_min = tl.min(tl.load(tile_aff_s_ptr + ta + 0 * T_PAD, mask=mt, other=inf_v), axis=0)
    ad_min = tl.min(tl.load(tile_aff_s_ptr + ta + 1 * T_PAD, mask=mt, other=inf_v), axis=0)
    s00 = tl.sum(tl.load(tile_aff_s_ptr + ta + 2 * T_PAD, mask=mt, other=0.0), axis=0)
    s10 = tl.sum(tl.load(tile_aff_s_ptr + ta + 3 * T_PAD, mask=mt, other=0.0), axis=0)
    s01 = tl.sum(tl.load(tile_aff_s_ptr + ta + 4 * T_PAD, mask=mt, other=0.0), axis=0)
    s11 = tl.sum(tl.load(tile_aff_s_ptr + ta + 5 * T_PAD, mask=mt, other=0.0), axis=0)
    ra = tl.zeros([32], dtype=tl.float32); rb = tl.zeros([32], dtype=tl.float32)
    m1 = k >= 1; m2 = k >= 2; m3 = k >= 3
    for slot in tl.static_range(0, MAX_PER_SPAN):
        sa = (b * MAX_PER_SPAN + slot) * (8 * 32)
        ra += tl.load(span_aff_ptr + sa + 0 * 32 + k) + tl.load(span_aff_ptr + sa + 1 * 32 + (k - 1), mask=m1, other=0.0) + tl.load(span_aff_ptr + sa + 2 * 32 + (k - 2), mask=m2, other=0.0) + tl.load(span_aff_ptr + sa + 3 * 32 + (k - 3), mask=m3, other=0.0)
        rb += tl.load(span_aff_ptr + sa + 4 * 32 + k) + tl.load(span_aff_ptr + sa + 5 * 32 + (k - 1), mask=m1, other=0.0) + tl.load(span_aff_ptr + sa + 6 * 32 + (k - 2), mask=m2, other=0.0) + tl.load(span_aff_ptr + sa + 7 * 32 + (k - 3), mask=m3, other=0.0)

    vbase = b * 32
    y = tl.load(ctrl_ptr + vbase + k); lc = tl.load(dual_c_ptr + vbase + k)
    pv = tl.load(pred_ptr + vbase + k); gv = tl.load(grad_ptr + vbase + k); fix = tl.load(fixed_ptr + vbase + k) != 0
    sc = tl.load(scale_ptr + vbase + k)
    sy = tl.maximum(y, 1.0e-12); ds_c = pv; dl_c = -lc - (lc / sy) * ds_c; dd_c = ds_c * dl_c
    tl.store(dsdl_c_ptr + vbase + k, dd_c)
    ap_min = tl.minimum(ap_min, tl.min(tl.where(ds_c < 0.0, -y / tl.minimum(ds_c, -1.0e-30), inf_v), axis=0))
    ad_min = tl.minimum(ad_min, tl.min(tl.where(dl_c < 0.0, -lc / tl.minimum(dl_c, -1.0e-30), inf_v), axis=0))
    s00 += tl.sum(y * lc, axis=0); s10 += tl.sum(ds_c * lc, axis=0); s01 += tl.sum(y * dl_c, axis=0); s11 += tl.sum(dd_c, axis=0)
    ra = ra - dd_c / sy; rb = rb - 1.0 / sy
    ap = tl.minimum(ap_min, 1.0); ad = tl.minimum(ad_min, 1.0)
    gap = s00 * inv_m_tot; gap_aff = (s00 + ap * s10 + ad * s01 + ap * ad * s11) * inv_m_tot
    ratio = tl.minimum(tl.maximum(gap_aff / tl.maximum(gap, 1.0e-30), 0.0), 1.0)
    center = ratio * ratio * ratio * gap
    tl.store(center_ptr + b, center)

    rhs = tl.where(fix, 0.0, (ra - center * rb) - gv)
    tl.store(corr_ptr + vbase + k, rhs * sc)

    lb = b * 128
    z1 = 0.0; z2 = 0.0; z3 = 0.0
    for i in range(0, 32):
        bi = tl.load(corr_ptr + vbase + i)
        d0l = tl.load(l_band_ptr + lb + 0 * 32 + i)
        l1 = tl.where(i >= 1, tl.load(l_band_ptr + lb + 1 * 32 + tl.maximum(i - 1, 0)), 0.0)
        l2 = tl.where(i >= 2, tl.load(l_band_ptr + lb + 2 * 32 + tl.maximum(i - 2, 0)), 0.0)
        l3 = tl.where(i >= 3, tl.load(l_band_ptr + lb + 3 * 32 + tl.maximum(i - 3, 0)), 0.0)
        zi = (bi - l1 * z1 - l2 * z2 - l3 * z3) / d0l
        tl.store(corr_ptr + vbase + i, zi)
        z3 = z2; z2 = z1; z1 = zi

    ok = tl.load(valid_in_ptr + b).to(tl.int32)
    y1 = 0.0; y2 = 0.0; y3 = 0.0
    for rev in range(0, 32):
        i = 31 - rev
        zi = tl.load(corr_ptr + vbase + i)
        d0l = tl.load(l_band_ptr + lb + 0 * 32 + i)
        u1 = tl.where(i + 1 < 32, tl.load(l_band_ptr + lb + 1 * 32 + i), 0.0)
        u2 = tl.where(i + 2 < 32, tl.load(l_band_ptr + lb + 2 * 32 + i), 0.0)
        u3 = tl.where(i + 3 < 32, tl.load(l_band_ptr + lb + 3 * 32 + i), 0.0)
        yi = (zi - u1 * y1 - u2 * y2 - u3 * y3) / d0l
        val = yi * tl.load(scale_ptr + vbase + i)
        ok = tl.where((val == val) & (tl.abs(val) < 1.0e38), ok, 0)
        tl.store(corr_ptr + vbase + i, val)
        y3 = y2; y2 = y1; y1 = yi

    if ok == 0:
        tl.store(corr_ptr + vbase + k, tl.zeros([32], dtype=tl.float32))
    tl.store(valid_out_ptr + b, ok.to(tl.int8))


@triton.jit
def _w3_sparse_feas8_kernel(
    ctrl_ptr, corr_ptr, base_ptr,
    tile_steps_ptr, dual_c_ptr, dsdl_c_ptr, center_ptr,
    span_ptr, g_val_ptr, g_dur_ptr, b0_ptr, m2_flat_ptr, b0_flat_ptr,
    vel_sc_ptr, b_tp_ptr, b_tm_ptr, acc_ptr, trq_ptr, jrk_ptr,
    tile_elig_ptr, tile_dur_ptr,
    N_TILES: tl.constexpr, T_PAD: tl.constexpr, CELL: tl.constexpr, TILE_G: tl.constexpr,
):
    """Feas8 with inline pstep reduction -> ELIMINATES make_candidates kernel completely!"""
    b = tl.program_id(0); t = tl.program_id(1)
    k = tl.arange(0, 32)
    ti = tl.arange(0, T_PAD)
    mt = ti < N_TILES
    inf_v = 1.0e38
    ts = b * (2 * T_PAD) + ti
    p_min = tl.min(tl.load(tile_steps_ptr + ts + 0 * T_PAD, mask=mt, other=inf_v), axis=0)
    vbase = b * 32
    yv = tl.load(ctrl_ptr + vbase + k)
    cv = tl.load(corr_ptr + vbase + k)
    p_min = tl.minimum(p_min, tl.min(tl.where(cv < 0.0, -yv / tl.minimum(cv, -1.0e-30), inf_v), axis=0))
    pstep = tl.minimum(0.995 * p_min, 1.0)

    gi = tl.arange(0, TILE_G); fi = tl.arange(0, CELL)
    s = tl.load(span_ptr + t).to(tl.int32); base = tl.load(base_ptr + b); cbase = b * 32 + s
    y0 = tl.load(ctrl_ptr + cbase + 0); y1 = tl.load(ctrl_ptr + cbase + 1); y2 = tl.load(ctrl_ptr + cbase + 2); y3 = tl.load(ctrl_ptr + cbase + 3)
    d0 = tl.load(corr_ptr + cbase + 0); d1 = tl.load(corr_ptr + cbase + 1); d2 = tl.load(corr_ptr + cbase + 2); d3 = tl.load(corr_ptr + cbase + 3)
    t_off = t * TILE_G + gi
    g_val = tl.load(g_val_ptr + t_off) > 0.5; g_dur = tl.load(g_dur_ptr + t_off) > 0.5
    b0_0 = tl.load(b0_ptr + (t * 4 + 0) * TILE_G + gi); b0_1 = tl.load(b0_ptr + (t * 4 + 1) * TILE_G + gi)
    b0_2 = tl.load(b0_ptr + (t * 4 + 2) * TILE_G + gi); b0_3 = tl.load(b0_ptr + (t * 4 + 3) * TILE_G + gi)
    by_y = b0_0 * y0 + b0_1 * y1 + b0_2 * y2 + b0_3 * y3; by_d = b0_0 * d0 + b0_1 * d1 + b0_2 * d2 + b0_3 * d3
    tl.store(tile_dur_ptr + b * (9 * T_PAD) + 8 * T_PAD + t, tl.sum(tl.where(g_dur, 1.0 / tl.sqrt(tl.maximum(by_y, 1.0e-20)), 0.0), axis=0))

    m2 = tl.load(m2_flat_ptr + t * CELL + fi) != 0; bf_off = t * (4 * CELL) + fi
    b0_0f = tl.load(b0_flat_ptr + bf_off + 0 * CELL); b0_1f = tl.load(b0_flat_ptr + bf_off + 1 * CELL)
    b0_2f = tl.load(b0_flat_ptr + bf_off + 2 * CELL); b0_3f = tl.load(b0_flat_ptr + bf_off + 3 * CELL)
    by_y_f = b0_0f * y0 + b0_1f * y1 + b0_2f * y2 + b0_3f * y3; by_d_f = b0_0f * d0 + b0_1f * d1 + b0_2f * d2 + b0_3f * d3
    bt = b * N_TILES + t; cell_off = bt * CELL + fi; off4 = bt * 4 * CELL + fi
    vsc = tl.load(vel_sc_ptr + cell_off); btp = tl.load(b_tp_ptr + cell_off); btm = tl.load(b_tm_ptr + cell_off)
    r0 = tl.load(acc_ptr + off4 + 0 * CELL); r1 = tl.load(acc_ptr + off4 + 1 * CELL); r2 = tl.load(acc_ptr + off4 + 2 * CELL); r3 = tl.load(acc_ptr + off4 + 3 * CELL)
    ua_y = r0 * y0 + r1 * y1 + r2 * y2 + r3 * y3; ua_d = r0 * d0 + r1 * d1 + r2 * d2 + r3 * d3
    r0 = tl.load(trq_ptr + off4 + 0 * CELL); r1 = tl.load(trq_ptr + off4 + 1 * CELL); r2 = tl.load(trq_ptr + off4 + 2 * CELL); r3 = tl.load(trq_ptr + off4 + 3 * CELL)
    ut_y = r0 * y0 + r1 * y1 + r2 * y2 + r3 * y3; ut_d = r0 * d0 + r1 * d1 + r2 * d2 + r3 * d3
    r0 = tl.load(jrk_ptr + off4 + 0 * CELL); r1 = tl.load(jrk_ptr + off4 + 1 * CELL); r2 = tl.load(jrk_ptr + off4 + 2 * CELL); r3 = tl.load(jrk_ptr + off4 + 3 * CELL)
    jl_y = r0 * y0 + r1 * y1 + r2 * y2 + r3 * y3; jl_d = r0 * d0 + r1 * d1 + r2 * d2 + r3 * d3

    alpha = pstep
    for m in range(0, 8):
        by = by_y + alpha * by_d
        tl.store(tile_dur_ptr + b * (9 * T_PAD) + m * T_PAD + t, tl.sum(tl.where(g_dur, 1.0 / tl.sqrt(tl.maximum(by, 1.0e-20)), 0.0), axis=0))
        x = base * by
        bad_g = tl.sum(tl.where(tl.where(g_val, (x == x) & (x >= 0.0) & (x < 1.0e38), True), 0, 1), axis=0)
        by_f = by_y_f + alpha * by_d_f; x_f = base * by_f
        root_f = tl.sqrt(tl.maximum(tl.where(m2 & (x_f == x_f) & (x_f >= 0.0), x_f, 0.0), 0.0))
        s0 = 1.0 - vsc * by_f; ua = ua_y + alpha * ua_d; ut = ut_y + alpha * ut_d
        s3 = btp - ut; s4 = btm + ut; jk = root_f * (jl_y + alpha * jl_d)
        ok_cell = (s0 == s0) & (s0 > 0.0) & (s0 < 1.0e38) & (ua == ua) & (tl.abs(ua) < 1.0) & (s3 == s3) & (s3 > 0.0) & (s3 < 1.0e38) & (s4 == s4) & (s4 > 0.0) & (s4 < 1.0e38) & (jk == jk) & (tl.abs(jk) < 1.0)
        bad_c = tl.sum(tl.where(m2 & (~ok_cell), 1, 0), axis=0)
        tl.store(tile_elig_ptr + b * (8 * T_PAD) + m * T_PAD + t, tl.where((bad_g == 0) & (bad_c == 0), 1, 0).to(tl.int8))
        alpha = alpha * 0.5


@triton.jit
def _w3_accept_ctrl_kernel(
    tile_elig_ptr, tile_dur_ptr, tile_steps_ptr,
    corr_ptr, dsdl_c_ptr, center_ptr,
    valid_ptr, ctrl_ptr, dual_c_ptr,
    best_ptr, best_cost_ptr, num_ptr, accepted_ptr, dual_step_ptr, inv_n_dur,
    N_TILES: tl.constexpr, T_PAD: tl.constexpr,
):
    b = tl.program_id(0)
    k = tl.arange(0, 32)
    ti = tl.arange(0, T_PAD)
    mt = ti < N_TILES
    vbase = b * 32
    valid = tl.load(valid_ptr + b) != 0

    inf_v = 1.0e38
    ts = b * (2 * T_PAD) + ti
    p_min = tl.min(tl.load(tile_steps_ptr + ts + 0 * T_PAD, mask=mt, other=inf_v), axis=0)
    d_min = tl.min(tl.load(tile_steps_ptr + ts + 1 * T_PAD, mask=mt, other=inf_v), axis=0)

    cur_y = tl.load(ctrl_ptr + vbase + k)
    cur_lc = tl.load(dual_c_ptr + vbase + k)
    cv = tl.load(corr_ptr + vbase + k)
    ddc = tl.load(dsdl_c_ptr + vbase + k) - tl.load(center_ptr + b)
    dlc = -cur_lc - (ddc + cur_lc * cv) / tl.maximum(cur_y, 1.0e-12)
    p_min = tl.minimum(p_min, tl.min(tl.where(cv < 0.0, -cur_y / tl.minimum(cv, -1.0e-30), inf_v), axis=0))
    d_min = tl.minimum(d_min, tl.min(tl.where(dlc < 0.0, -cur_lc / tl.minimum(dlc, -1.0e-30), inf_v), axis=0))
    pstep = tl.minimum(0.995 * p_min, 1.0)
    dstep = tl.minimum(0.995 * d_min, 1.0)
    tl.store(dual_step_ptr + b, dstep)

    chosen = 8
    te = b * (8 * T_PAD) + ti
    sc = 0.0078125  # 2^-7
    chosen_alpha = 0.0
    for rev in range(0, 8):
        m = 7 - rev
        el_m = tl.load(tile_elig_ptr + te + m * T_PAD, mask=mt, other=1)
        bit_ok = tl.sum(tl.where(mt & (el_m == 0), 1, 0), axis=0) == 0
        alp = pstep * sc
        cm = cur_y + alp * cv
        c_ok = tl.sum(tl.where((cm == cm) & (cm > 0.0) & (cm < 1.0e38), 0, 1), axis=0) == 0
        cond = valid & bit_ok & c_ok
        chosen = tl.where(cond, m, chosen)
        chosen_alpha = tl.where(cond, alp, chosen_alpha)
        sc = sc * 2.0

    acc = chosen < 8
    tl.store(accepted_ptr + b, tl.where(acc, 1, 0).to(tl.int8))

    new_y = tl.where(acc, cur_y + chosen_alpha * cv, cur_y)
    tl.store(ctrl_ptr + vbase + k, new_y)
    tl.store(dual_c_ptr + vbase + k, tl.where(acc, tl.maximum(cur_lc + dstep * dlc, 1.0e-12), cur_lc))

    dur_sum = tl.sum(tl.load(tile_dur_ptr + b * (9 * T_PAD) + chosen * T_PAD + ti, mask=mt, other=0.0), axis=0)
    dur = dur_sum * inv_n_dur

    cur_best_c = tl.load(best_cost_ptr + b)
    cur_best_y = tl.load(best_ptr + vbase + k)
    improve = valid & (dur < cur_best_c)
    tl.store(best_cost_ptr + b, tl.where(improve, dur, cur_best_c))
    tl.store(best_ptr + vbase + k, tl.where(improve, new_y, cur_best_y))

    cur_num = tl.load(num_ptr + b) != 0
    tl.store(num_ptr + b, tl.where(cur_num & valid, 1, 0).to(tl.int8))


class W3SparseTimeOptState:
    def __init__(self, solver):
        ev = solver.evaluation; dev = solver.samples.device
        basis = ev.basis; grid_cpu = ev.grid_cpu
        g_cnt = int(grid_cpu.shape[0]); num_dur = int(ev.num_intervals + 1); controls = int(basis.count)
        assert controls == 32
        first = np.clip(np.searchsorted(basis.breaks_cpu, grid_cpu, side="right") - 1, 0, controls - 4)
        samples_cpu = np.stack([basis.spline(grid_cpu, nu=k) for k in range(3)], axis=0).astype(np.float32)

        self.dof = int(ev.path.shape[-1])
        self.td = triton.next_power_of_2(max(self.dof, 8))

        # Tight CELL=128 (TILE_G=16) whenever max grid points per span <= 16 and dof <= 8!
        max_sc = max(int(np.bincount(first, minlength=controls - 3).max()), 1)
        if self.dof <= 8 and max_sc <= 16:
            self.cell = 128
            self.tg_act = 16
        else:
            self.cell = 256 if self.dof <= 8 else 512
            self.tg_act = min(32, max(1, self.cell // self.dof))
        self.tg = triton.next_power_of_2(self.tg_act)

        spans, slots, g_ids, g_vals, g_durs, g_f0s, b0_l, b1_l, b2_l = [], [], [], [], [], [], [], [], []
        dst_tile = np.zeros(g_cnt, dtype=np.int32)
        dst_row = np.zeros(g_cnt, dtype=np.int32)
        sc = [0] * 32
        for s in range(controls - 3):
            ids = np.flatnonzero(first == s)
            if ids.size == 0:
                continue
            for start in range(0, ids.size, self.tg_act):
                t_idx = len(spans)
                ch = ids[start : start + self.tg_act]; n = ch.size
                spans.append(s); slots.append(sc[s]); sc[s] += 1
                dst_tile[ch] = t_idx
                dst_row[ch] = np.arange(n, dtype=np.int32)
                ip = np.zeros(self.tg, dtype=np.int32); ip[:n] = ch
                vp = np.zeros(self.tg, dtype=np.float32); vp[:n] = 1.0
                dp = np.zeros(self.tg, dtype=np.float32); dp[:n] = (ch < num_dur).astype(np.float32)
                fp = np.zeros(self.tg, dtype=np.float32); fp[:n] = (ch == 0).astype(np.float32)
                g_ids.append(ip); g_vals.append(vp); g_durs.append(dp); g_f0s.append(fp)
                cols = np.arange(s, s + 4)
                b0p = np.zeros((4, self.tg), dtype=np.float32)
                b1p = np.zeros((4, self.tg), dtype=np.float32)
                b2p = np.zeros((4, self.tg), dtype=np.float32)
                b0p[:, :n] = samples_cpu[0, ch[:, None], cols[None, :]].T
                b1p[:, :n] = samples_cpu[1, ch[:, None], cols[None, :]].T
                b2p[:, :n] = samples_cpu[2, ch[:, None], cols[None, :]].T
                b0_l.append(b0p); b1_l.append(b1p); b2_l.append(b2p)

        self.n_tiles = len(spans)
        self.t_pad = triton.next_power_of_2(max(self.n_tiles, 16))
        self.max_per_span = max(1, max(sc))
        self.g_cnt = g_cnt; self.num_dur = num_dur; self.inv_n_dur = 1.0 / float(num_dur)
        self.batch = int(ev.batch_size)
        self.inv_m_tot = 1.0 / float(7 * g_cnt * self.dof + 32)

        fi_np = np.arange(self.cell, dtype=np.int32)
        fg_np = np.minimum(fi_np // self.td, self.tg - 1).astype(np.int32)
        fd_np = (fi_np % self.td).astype(np.int32)
        fin_np = (fg_np < self.tg_act) & (fd_np < self.dof)
        self.cell_fg = torch.tensor(fg_np, device=dev, dtype=torch.int32).contiguous()

        # Precompute original-order g -> (tile, row, f0, b0, b1, b2) for PyPTO k_seed!
        cols_orig = first[:, None] + np.arange(4)[None, :]
        self.g_dst_tile = torch.tensor(dst_tile, device=dev, dtype=torch.int32).contiguous()
        self.g_dst_row = torch.tensor(dst_row, device=dev, dtype=torch.int32).contiguous()
        self.g_f0_orig = torch.tensor((np.arange(g_cnt) == 0).astype(np.float32), device=dev, dtype=torch.float32).contiguous()
        self.g_b0_orig = torch.tensor(np.take_along_axis(samples_cpu[0], cols_orig, 1).astype(np.float32).reshape(-1), device=dev, dtype=torch.float32).contiguous()
        self.g_b1_orig = torch.tensor(np.take_along_axis(samples_cpu[1], cols_orig, 1).astype(np.float32).reshape(-1), device=dev, dtype=torch.float32).contiguous()
        self.g_b2_orig = torch.tensor(np.take_along_axis(samples_cpu[2], cols_orig, 1).astype(np.float32).reshape(-1), device=dev, dtype=torch.float32).contiguous()

        self.tile_span = torch.tensor(spans, device=dev, dtype=torch.int32).contiguous()
        self.tile_slot = torch.tensor(slots, device=dev, dtype=torch.int32).contiguous()
        self.tile_g_val = torch.tensor(np.stack(g_vals), device=dev, dtype=torch.float32).contiguous()
        self.tile_g_dur = torch.tensor(np.stack(g_durs), device=dev, dtype=torch.float32).contiguous()
        self.tile_b0 = torch.tensor(np.stack(b0_l), device=dev, dtype=torch.float32).contiguous()
        fg_l = self.cell_fg.long()
        cell_in = torch.tensor(fin_np, device=dev, dtype=torch.bool)
        self.m2_flat = (cell_in.unsqueeze(0) & (self.tile_g_val[:, fg_l] > 0.5)).to(torch.int8).contiguous()
        self.b0_flat = (self.tile_b0[:, :, fg_l] * self.m2_flat.unsqueeze(1).to(torch.float32)).contiguous()

        b, nt, c, mps, tp = self.batch, self.n_tiles, self.cell, self.max_per_span, self.t_pad
        # Zero-init row buffers once so padded lanes (d == 7, r >= n) stay 0 cleanly!
        self.vel_sc = torch.zeros((b, nt, c), device=dev, dtype=torch.float32)
        self.b_tp = torch.ones((b, nt, c), device=dev, dtype=torch.float32)
        self.b_tm = torch.ones((b, nt, c), device=dev, dtype=torch.float32)
        self.acc_row = torch.zeros((b, nt, 4, c), device=dev, dtype=torch.float32)
        self.trq_row = torch.zeros((b, nt, 4, c), device=dev, dtype=torch.float32)
        self.jrk_row = torch.zeros((b, nt, 4, c), device=dev, dtype=torch.float32)
        self.jac_jrk = torch.zeros((b, nt, 4, c), device=dev, dtype=torch.float32)
        self.slacks = torch.ones((b, nt, 7, c), device=dev, dtype=torch.float32)
        self.dual_g = torch.zeros((b, nt, 7, c), device=dev, dtype=torch.float32)
        self.dsdl = torch.zeros((b, nt, 7, c), device=dev, dtype=torch.float32)
        self.dl_c = torch.zeros((b, nt, 7, c), device=dev, dtype=torch.float32)

        span_idx_np = np.zeros((mps, 32), dtype=np.int32)
        span_msk_np = np.zeros((mps, 32), dtype=np.int8)
        for ti_idx, (sp, sl) in enumerate(zip(spans, slots)):
            span_idx_np[sl, sp] = ti_idx
            span_msk_np[sl, sp] = 1
        self.span_idx = torch.tensor(span_idx_np, device=dev, dtype=torch.int32).contiguous()
        self.span_msk = torch.tensor(span_msk_np, device=dev, dtype=torch.int8).contiguous()

        self.span_h = torch.zeros((b, mps, 10, 32), device=dev, dtype=torch.float32)
        self.span_g = torch.zeros((b, mps, 4, 32), device=dev, dtype=torch.float32)
        self.tile_aff_s = torch.empty((b, 6, tp), device=dev, dtype=torch.float32)
        self.span_aff = torch.zeros((b, mps, 8, 32), device=dev, dtype=torch.float32)
        self.tile_ok = torch.empty((b, tp), device=dev, dtype=torch.int8)
        self.tile_steps = torch.empty((b, 2, tp), device=dev, dtype=torch.float32)
        self.tile_elig = torch.empty((b, 8, tp), device=dev, dtype=torch.int8)
        self.tile_dur = torch.empty((b, 9, tp), device=dev, dtype=torch.float32)

        self.ctrl = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.dual_c = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.best = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.fixed_i8 = torch.empty((b, 32), device=dev, dtype=torch.int8)
        self.best_cost = torch.empty((b,), device=dev, dtype=torch.float32)
        self.numerical = torch.empty((b,), device=dev, dtype=torch.int8)
        self.accepted = torch.empty((b,), device=dev, dtype=torch.int8)
        self.base_c = torch.empty((b,), device=dev, dtype=torch.float32)
        self.feas_f = torch.empty((b,), device=dev, dtype=torch.float32)
        self.unif_dur = torch.empty((b,), device=dev, dtype=torch.float32)
        self.t_red = torch.empty((b * _SEED_THREADS * 3,), device=dev, dtype=torch.float32)

        self.l_band = torch.empty((b, 4, 32), device=dev, dtype=torch.float32)
        self.scale = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.grad = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.pred = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.corr = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.dsdl_c = torch.empty((b, 32), device=dev, dtype=torch.float32)
        self.center = torch.empty((b,), device=dev, dtype=torch.float32)
        self.dual_step = torch.empty((b,), device=dev, dtype=torch.float32)
        self.valid_c = torch.empty((b,), device=dev, dtype=torch.int8)
        self.valid_d = torch.empty((b,), device=dev, dtype=torch.int8)
        self.zeros_ref = torch.zeros((b,), device=dev, dtype=torch.float32)
        self.zeros_fix = torch.zeros((b,), device=dev, dtype=torch.float32)


def w3_fused_timeopt_solve(self, iterations: int, reference_speed=None, fixed_start=None):
    from triton_v2fast_timeopt_sparse import (
        _timeopt_sparse_assemble_w2_kernel,
        _timeopt_sparse_affine_w2_kernel,
        _timeopt_sparse_corr_bounds_w2_kernel,
    )
    ev = self.evaluation
    dev = self.samples.device
    if (
        not _PYPTO_OK
        or dev.type != "npu"
        or self.samples.dtype != torch.float32
        or ev.path.shape[-1] > 64
        or ev.basis.count != 32
    ):
        return self._orig_solve(iterations, reference_speed=reference_speed, fixed_start=fixed_start)

    st = getattr(self, "_w3_sparse_state", None)
    if st is None:
        st = W3SparseTimeOptState(self)
        self._w3_sparse_state = st

    b, g, d = st.batch, st.g_cnt, st.dof
    ref = st.zeros_ref if reference_speed is None else reference_speed.reshape(-1).to(torch.float32).contiguous()
    fix_f = st.zeros_fix if fixed_start is None else fixed_start.reshape(-1).to(torch.float32).contiguous()
    vlim, alim, jlim, lower, upper = ev.limits

    k_seed = _build_seed_build_w3_kernel(b, g, d, st.n_tiles, st.cell, _SEED_THREADS)
    k_seed[None, b](
        ev.path[1].reshape(-1).contiguous(),
        ev.path[2].reshape(-1).contiguous(),
        ev.path[3].reshape(-1).contiguous(),
        ev.torque_coefficients[:, 0].reshape(-1).contiguous(),
        ev.torque_coefficients[:, 1].reshape(-1).contiguous(),
        ev.torque_coefficients[:, 2].reshape(-1).contiguous(),
        vlim.reshape(-1).contiguous(), alim.reshape(-1).contiguous(), jlim.reshape(-1).contiguous(),
        lower.reshape(-1).contiguous(), upper.reshape(-1).contiguous(),
        ref, fix_f,
        st.g_dst_tile, st.g_dst_row, st.g_f0_orig, st.g_b0_orig, st.g_b1_orig, st.g_b2_orig,
        st.vel_sc.view(-1), st.b_tp.view(-1), st.b_tm.view(-1),
        st.acc_row.view(-1), st.trq_row.view(-1), st.jrk_row.view(-1), st.dual_g.view(-1),
        st.ctrl.view(-1), st.best.view(-1), st.dual_c.view(-1), st.fixed_i8.view(-1),
        st.best_cost, st.numerical, st.accepted,
        st.base_c, st.feas_f, st.unif_dur, st.t_red,
    )

    b_t_grid = (b, st.n_tiles)
    b_grid = (b,)

    for it in range(iterations):
        _timeopt_sparse_assemble_w2_kernel[b_t_grid](
            st.ctrl, st.base_c,
            st.tile_span, st.tile_slot, st.tile_g_val, st.tile_g_dur, st.tile_b0,
            st.m2_flat, st.b0_flat,
            st.vel_sc, st.b_tp, st.b_tm,
            st.acc_row, st.trq_row, st.jrk_row,
            st.dual_g, st.dl_c, st.accepted, st.dual_step,
            st.slacks, st.jac_jrk, st.span_h, st.span_g, st.tile_ok,
            st.inv_n_dur,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, MAX_PER_SPAN=st.max_per_span,
            CELL=st.cell, TILE_G=st.tg, APPLY_DUAL=(it > 0),
            enable_fp_fusion=True,
        )
        _w3_fused_band_chol_bwd_kernel[b_grid](
            st.span_h, st.span_g, st.tile_ok,
            st.ctrl, st.dual_c, st.fixed_i8,
            st.l_band, st.scale, st.grad,
            st.pred, st.valid_c,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, MAX_PER_SPAN=st.max_per_span,
            enable_fp_fusion=True,
        )
        _timeopt_sparse_affine_w2_kernel[b_t_grid](
            st.pred, st.tile_span, st.tile_slot, st.m2_flat, st.b0_flat,
            st.vel_sc, st.acc_row, st.trq_row, st.jac_jrk,
            st.slacks, st.dual_g, st.dsdl, st.tile_aff_s, st.span_aff,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, MAX_PER_SPAN=st.max_per_span, CELL=st.cell,
            enable_fp_fusion=True,
        )
        _w3_fused_affine_fwd_bwd_kernel[b_grid](
            st.tile_aff_s, st.span_aff,
            st.ctrl, st.dual_c, st.pred,
            st.grad, st.fixed_i8,
            st.l_band, st.scale, st.valid_c,
            st.center, st.corr, st.dsdl_c, st.valid_d,
            st.inv_m_tot,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, MAX_PER_SPAN=st.max_per_span,
            enable_fp_fusion=True,
        )
        _timeopt_sparse_corr_bounds_w2_kernel[b_t_grid](
            st.corr, st.center, st.tile_span, st.m2_flat, st.b0_flat,
            st.vel_sc, st.acc_row, st.trq_row, st.jac_jrk,
            st.slacks, st.dual_g, st.dsdl, st.dl_c, st.tile_steps,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, CELL=st.cell,
            enable_fp_fusion=True,
        )
        _w3_sparse_feas8_kernel[b_t_grid](
            st.ctrl, st.corr, st.base_c,
            st.tile_steps, st.dual_c, st.dsdl_c, st.center,
            st.tile_span, st.tile_g_val, st.tile_g_dur, st.tile_b0, st.m2_flat, st.b0_flat,
            st.vel_sc, st.b_tp, st.b_tm, st.acc_row, st.trq_row, st.jrk_row,
            st.tile_elig, st.tile_dur,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, CELL=st.cell, TILE_G=st.tg,
            enable_fp_fusion=True,
        )
        _w3_accept_ctrl_kernel[b_grid](
            st.tile_elig, st.tile_dur, st.tile_steps,
            st.corr, st.dsdl_c, st.center,
            st.valid_d, st.ctrl, st.dual_c,
            st.best, st.best_cost, st.numerical, st.accepted, st.dual_step, st.inv_n_dur,
            N_TILES=st.n_tiles, T_PAD=st.t_pad, enable_fp_fusion=True,
        )

    return st.best * st.base_c[:, None], (st.feas_f > 0.5), st.unif_dur, (st.numerical != 0)
