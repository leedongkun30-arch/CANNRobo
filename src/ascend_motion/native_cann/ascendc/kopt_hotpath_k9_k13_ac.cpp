// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #4 lbfgs_kopt hotpath & timeopt:
//   1. k9_shortlist_build_cand_ac_kernel   (K9 homotopy shortlist cand + path_len)
//   2. k9_shortlist_score_ac_kernel        (K9 homotopy shortlist scoring)
//   3. k10_exact_obb_min_dist_soa_ac_kernel(K10 Lipschitz certifier SoA OBB min-dist, 128-wide SIMD)
//   4. k12_ik_rank_gather_ac_kernel        (K12 Seed IK rank + top-K gather)
//   5. k13a_init_fit_ac_kernel             (K13a fused init_fit)
//   6. k13b_timeopt_status_copy_ac_kernel  (K13b TimeOpt finish status + timing copy)
//   7. k13c_val_masks_ac_kernel            (K13c fused trajectory validation masks)
// All GM accesses use MTE2/MTE3 DataCopyPad DMA (zero unaligned scalar GM writes).
#include "kernel_operator.h"
#include <cstdint>

namespace {

template <typename T>
__aicore__ inline void dma_load(
    AscendC::LocalTensor<T> dst,
    AscendC::GlobalTensor<T>& src,
    int32_t elem_offset,
    int32_t count
) {
    AscendC::DataCopyExtParams ep{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> pp{false, 0, 0, static_cast<T>(0)};
    AscendC::DataCopyPad(dst, src[elem_offset], ep, pp);
}

template <typename T>
__aicore__ inline void dma_store(
    AscendC::GlobalTensor<T>& dst,
    AscendC::LocalTensor<T> src,
    int32_t elem_offset,
    int32_t count
) {
    AscendC::DataCopyExtParams ep{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPad(dst[elem_offset], src, ep);
}

__aicore__ inline void dma_load_strided_f32(
    AscendC::LocalTensor<float> dst,
    AscendC::GlobalTensor<float>& src,
    int32_t elem_offset,
    uint16_t block_count,
    int32_t row_elems,
    int32_t src_gap_elems
) {
    uint32_t blen = static_cast<uint32_t>(row_elems * sizeof(float));
    uint32_t sstride = static_cast<uint32_t>(src_gap_elems * sizeof(float));
    AscendC::DataCopyExtParams ep{block_count, blen, sstride, 0, 0};
    AscendC::DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
    AscendC::DataCopyPad(dst, src[elem_offset], ep, pp);
}

__aicore__ inline float vec_sum_exact(
    AscendC::LocalTensor<float> vec,
    AscendC::LocalTensor<float> scr,
    AscendC::LocalTensor<float> red,
    int32_t n
) {
    if (n <= 64) {
        AscendC::WholeReduceSum<float>(red, vec, n, 1, 1, 1, 8);
    } else {
        AscendC::Adds(scr, vec, 0.0f, 64);
        for (int32_t off = 64; off < n; off += 64) {
            int32_t cnt = (n - off) < 64 ? (n - off) : 64;
            AscendC::Add(scr, scr, vec[off], cnt);
        }
        AscendC::WholeReduceSum<float>(red, scr, 64, 1, 1, 1, 8);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return red.GetValue(0);
}

__aicore__ inline float vec_max_exact(
    AscendC::LocalTensor<float> vec,
    AscendC::LocalTensor<float> scr,
    AscendC::LocalTensor<float> red,
    int32_t n
) {
    if (n <= 64) {
        AscendC::WholeReduceMax<float>(red, vec, n, 1, 1, 1, 8);
    } else {
        AscendC::Adds(scr, vec, 0.0f, 64);
        for (int32_t off = 64; off < n; off += 64) {
            int32_t cnt = (n - off) < 64 ? (n - off) : 64;
            AscendC::Max(scr, scr, vec[off], cnt);
        }
        AscendC::WholeReduceMax<float>(red, scr, 64, 1, 1, 1, 8);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return red.GetValue(0);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k9_shortlist_build_cand_vf(
    __gm__ const float* qs, __gm__ const float* ikg, __gm__ const int32_t* gidx,
    __gm__ const float* t_sched, __gm__ const float* r_alpha, __gm__ const float* rbell,
    __gm__ const float* qret, __gm__ const float* sin1, __gm__ const float* w1,
    __gm__ const float* sin2, __gm__ const float* w2,
    __gm__ const float* qmin, __gm__ const float* qmax,
    __gm__ float* out_q, __gm__ float* out_plen,
    int32_t B, int32_t H, int32_t D
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t w_stride = bnum * 4;

    for (int32_t b = bid * 4 + wid; b < B; b += w_stride) {
        int32_t gi = gidx[b];
        float ra = r_alpha[b];
        int32_t bhd = b * H * D;
        int32_t bd = b * D;
        int32_t gd = gi * D;

        for (int32_t h = lane; h < H; h += 32) {
            float rb_v = ra * rbell[h];
            float s1_v = sin1[h];
            float s2_v = sin2[h];
            int32_t row_off = bhd + h * D;
            for (int32_t d = 0; d < D; ++d) {
                float q_val;
                if (h == 0) {
                    q_val = qs[d];
                } else if (h == H - 1) {
                    q_val = ikg[gd + d];
                } else {
                    float qs_d = qs[d];
                    float qg_d = ikg[gd + d];
                    float ts_v = t_sched[row_off + d];
                    float q_lin = qs_d + ts_v * (qg_d - qs_d);
                    float q_base = q_lin + rb_v * (qret[d] - q_lin);
                    float q_c = q_base + s1_v * w1[bd + d] + s2_v * w2[bd + d];
                    float qlo = qmin[d] + 1.0e-4f;
                    float qhi = qmax[d] - 1.0e-4f;
                    if (q_c < qlo) q_c = qlo;
                    if (q_c > qhi) q_c = qhi;
                    q_val = q_c;
                }
                out_q[row_off + d] = q_val;
            }
        }
        // Warp-local sync via shuffle fence before reading neighbor h+1
        (void)AscendC::Simt::WarpShflXorSync(b, 1);

        float seg_sum = 0.0f;
        for (int32_t h = lane; h < H - 1; h += 32) {
            int32_t r0 = bhd + h * D;
            int32_t r1 = r0 + D;
            float sq = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                float diff = out_q[r1 + d] - out_q[r0 + d];
                sq += diff * diff;
            }
            seg_sum += AscendC::Simt::Sqrt(sq + 1.0e-12f);
        }
        for (int32_t mask = 16; mask > 0; mask >>= 1) {
            seg_sum += AscendC::Simt::WarpShflXorSync(seg_sum, mask);
        }
        if (lane == 0) {
            out_plen[b] = seg_sum;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k9_shortlist_score_vf(
    __gm__ const float* sc, __gm__ const float* scg, __gm__ const float* sf,
    __gm__ const float* plen, __gm__ float* out_smg,
    int32_t B, int32_t H, int32_t HAS_SF
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t w_stride = bnum * 4;

    for (int32_t b = bid * 4 + wid; b < B; b += w_stride) {
        int32_t base = b * H;
        float max_p = -1.0e38f;
        float sum_p = 0.0f;
        float gmax_p = -1.0e38f;
        for (int32_t h = lane; h < H; h += 32) {
            float sf_v = HAS_SF ? sf[base + h] : 0.0f;
            float v_sc = sc[base + h] + sf_v;
            float v_scg = scg[base + h] + sf_v;
            if (v_sc > max_p) max_p = v_sc;
            sum_p += v_sc;
            if (v_scg > gmax_p) gmax_p = v_scg;
        }
        for (int32_t mask = 16; mask > 0; mask >>= 1) {
            float om = AscendC::Simt::WarpShflXorSync(max_p, mask); if (om > max_p) max_p = om;
            sum_p += AscendC::Simt::WarpShflXorSync(sum_p, mask);
            float og = AscendC::Simt::WarpShflXorSync(gmax_p, mask); if (og > gmax_p) gmax_p = og;
        }
        if (lane == 0) {
            out_smg[0 * B + b] = max_p * 1000.0f + sum_p * 20.0f + plen[b] * 0.05f;
            out_smg[1 * B + b] = max_p;
            out_smg[2 * B + b] = gmax_p;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k10_obb_sb_vf(
    __gm__ const float* sph_xyz, __gm__ const float* radii,
    __gm__ const float* pack, __gm__ const int32_t* cnt_ptr,
    __gm__ float* obb_sb,
    int32_t B_TOT, int32_t S_TOT, int32_t O_MAX
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t sb = S_TOT * B_TOT;
    int32_t nb_live = cnt_ptr[0];
    if (nb_live < 0) nb_live = 0;
    if (nb_live > O_MAX) nb_live = O_MAX;
    if (nb_live > 256) nb_live = 256;

    int32_t n_bwarps = (B_TOT + 31) >> 5;
    int32_t total_warps = S_TOT * n_bwarps;
    int32_t w_stride = bnum * 4;

    for (int32_t wt = bid * 4 + wid; wt < total_warps; wt += w_stride) {
        int32_t s = wt / n_bwarps;
        int32_t bw = wt - s * n_bwarps;
        int32_t b_idx = bw * 32 + lane;
        if (b_idx >= B_TOT) continue;
        float rad = radii[s];
        int32_t off = s * B_TOT + b_idx;
        if (rad <= 0.0f) {
            obb_sb[off] = 1.0e6f;
            continue;
        }
        float px = sph_xyz[0 * sb + off];
        float py = sph_xyz[1 * sb + off];
        float pz = sph_xyz[2 * sb + off];
        float best_d = 1.0e6f;
        for (int32_t box = 0; box < nb_live; ++box) {
            int32_t bo = box * 24;
            if (pack[bo + 15] <= 0.5f) continue;
            float lx = pack[bo + 0] * px + pack[bo + 1] * py + pack[bo + 2] * pz + pack[bo + 9];
            float ly = pack[bo + 3] * px + pack[bo + 4] * py + pack[bo + 5] * pz + pack[bo + 10];
            float lz = pack[bo + 6] * px + pack[bo + 7] * py + pack[bo + 8] * pz + pack[bo + 11];
            float dx = (lx >= 0.0f ? lx : -lx) - pack[bo + 12];
            float dy = (ly >= 0.0f ? ly : -ly) - pack[bo + 13];
            float dz = (lz >= 0.0f ? lz : -lz) - pack[bo + 14];
            float ox = dx > 0.0f ? dx : 0.0f;
            float oy = dy > 0.0f ? dy : 0.0f;
            float oz = dz > 0.0f ? dz : 0.0f;
            float mxyz = dx > dy ? dx : dy;
            if (dz > mxyz) mxyz = dz;
            float d = AscendC::Simt::Sqrt(ox * ox + oy * oy + oz * oz) + (mxyz < 0.0f ? mxyz : 0.0f) - rad;
            if (d < best_d) best_d = d;
        }
        obb_sb[off] = best_d;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k10_min_sb_vf(
    __gm__ const float* obb_sb, __gm__ float* out_b,
    int32_t B_TOT, int32_t S_TOT
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t stride = bnum * 128;
    for (int32_t b_idx = bid * 128 + tid; b_idx < B_TOT; b_idx += stride) {
        float best = 1.0e6f;
        for (int32_t s = 0; s < S_TOT; ++s) {
            float v = obb_sb[s * B_TOT + b_idx];
            if (v < best) best = v;
        }
        out_b[b_idx] = best;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k10_exact_obb_min_dist_soa_vf(
    __gm__ const float* sph_xyz, __gm__ const float* radii,
    __gm__ const float* pack, __gm__ const int32_t* cnt_ptr,
    __gm__ float* out_b,
    int32_t B_TOT, int32_t S_TOT, int32_t O_MAX
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t sb = S_TOT * B_TOT;
    int32_t nb_live = cnt_ptr[0];
    if (nb_live < 0) nb_live = 0;
    if (nb_live > O_MAX) nb_live = O_MAX;
    if (nb_live > 256) nb_live = 256;
    int32_t stride = bnum * 128;

    for (int32_t b_idx = bid * 128 + tid; b_idx < B_TOT; b_idx += stride) {
        float best_d = 1.0e6f;
        for (int32_t s = 0; s < S_TOT; ++s) {
            float rad = radii[s];
            if (rad <= 0.0f) continue;
            int32_t off = s * B_TOT + b_idx;
            float px = sph_xyz[0 * sb + off];
            float py = sph_xyz[1 * sb + off];
            float pz = sph_xyz[2 * sb + off];
            for (int32_t box = 0; box < nb_live; ++box) {
                int32_t bo = box * 24;
                if (pack[bo + 15] <= 0.5f) continue;
                float lx = pack[bo + 0] * px + pack[bo + 1] * py + pack[bo + 2] * pz + pack[bo + 9];
                float ly = pack[bo + 3] * px + pack[bo + 4] * py + pack[bo + 5] * pz + pack[bo + 10];
                float lz = pack[bo + 6] * px + pack[bo + 7] * py + pack[bo + 8] * pz + pack[bo + 11];
                float dx = (lx >= 0.0f ? lx : -lx) - pack[bo + 12];
                float dy = (ly >= 0.0f ? ly : -ly) - pack[bo + 13];
                float dz = (lz >= 0.0f ? lz : -lz) - pack[bo + 14];
                float ox = dx > 0.0f ? dx : 0.0f;
                float oy = dy > 0.0f ? dy : 0.0f;
                float oz = dz > 0.0f ? dz : 0.0f;
                float mxyz = dx > dy ? dx : dy;
                if (dz > mxyz) mxyz = dz;
                float d = AscendC::Simt::Sqrt(ox * ox + oy * oy + oz * oz) + (mxyz < 0.0f ? mxyz : 0.0f) - rad;
                if (d < best_d) best_d = d;
            }
        }
        out_b[b_idx] = best_d;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void simt_k12_ik_rank_gather_vf(
    __gm__ const uint8_t* conv, __gm__ const uint8_t* feas,
    __gm__ const float* m0, __gm__ const float* m1, __gm__ const float* m2,
    float w0, float w1, float w2,
    __gm__ const float* q, __gm__ const float* tpos, __gm__ const float* tquat, __gm__ const float* com,
    __gm__ const float* perr, __gm__ const float* rerr, __gm__ const int32_t* gidx,
    __gm__ int64_t* out_idx, __gm__ float* out_q, __gm__ uint8_t* out_succ, __gm__ uint8_t* out_feas,
    __gm__ float* out_tpos, __gm__ float* out_tquat, __gm__ float* out_com,
    __gm__ float* out_perr, __gm__ float* out_rerr, __gm__ int32_t* out_gidx,
    int32_t N_SEEDS, int32_t R_RET, int32_t D,
    int32_t REQ_CONV, int32_t HAS_M1, int32_t HAS_M2,
    int32_t HAS_PERR, int32_t HAS_RERR, int32_t HAS_GIDX
) {
    if (AscendC::Simt::GetBlockIdx() != 0) return;
    int32_t lane = AscendC::Simt::GetThreadIdx<0>() & 31;

    int32_t n_k = (N_SEEDS + 31) >> 5;
    if (n_k > 4) n_k = 4;
    float costs[4];
    uint8_t used[4];
    for (int32_t k = 0; k < n_k; ++k) {
        int32_t i = lane + k * 32;
        if (i < N_SEEDS) {
            float c = m0[i] * w0;
            if (HAS_M1) c += m1[i] * w1;
            if (HAS_M2) c += m2[i] * w2;
            bool f = (feas[i] != 0);
            bool s = REQ_CONV ? ((conv[i] != 0) && f) : f;
            if (!s) c += 1.0e16f;
            costs[k] = c;
            used[k] = 0;
        } else {
            costs[k] = 1.0e38f;
            used[k] = 1;
        }
    }

    for (int32_t r = 0; r < R_RET; ++r) {
        float bc = 1.0e38f;
        int32_t bi = N_SEEDS;
        for (int32_t k = 0; k < n_k; ++k) {
            int32_t i = lane + k * 32;
            if (i < N_SEEDS && used[k] == 0) {
                float ci = costs[k];
                if (ci < bc || (ci == bc && i < bi)) {
                    bc = ci;
                    bi = i;
                }
            }
        }
        for (int32_t mask = 16; mask > 0; mask >>= 1) {
            float oc = AscendC::Simt::WarpShflXorSync(bc, mask);
            int32_t oi = AscendC::Simt::WarpShflXorSync(bi, mask);
            if (oc < bc || (oc == bc && oi < bi)) {
                bc = oc;
                bi = oi;
            }
        }
        int32_t sel = bi;
        if ((sel & 31) == lane && (sel >> 5) < 4) {
            used[sel >> 5] = 1;
        }
        for (int32_t d = lane; d < D; d += 32) {
            out_q[r * D + d] = q[sel * D + d];
        }
        if (lane < 3) out_tpos[r * 3 + lane] = tpos[sel * 3 + lane];
        if (lane < 4) {
            out_tquat[r * 4 + lane] = tquat[sel * 4 + lane];
            out_com[r * 4 + lane] = com[sel * 4 + lane];
        }
        if (lane == 0) {
            bool f = (feas[sel] != 0);
            bool s = REQ_CONV ? ((conv[sel] != 0) && f) : f;
            out_idx[r] = static_cast<int64_t>(sel);
            out_succ[r] = s ? 1 : 0;
            out_feas[r] = f ? 1 : 0;
            if (HAS_PERR) out_perr[r] = perr[sel];
            if (HAS_RERR) out_rerr[r] = rerr[sel];
            if (HAS_GIDX) out_gidx[r] = gidx[sel];
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k13a_init_fit_vf(
    __gm__ const float* mm,
    __gm__ const float* sp, __gm__ const float* sv, __gm__ const float* sa,
    __gm__ const float* sj, __gm__ const float* gp,
    __gm__ const float* c0, __gm__ const float* c1, __gm__ const float* c2,
    __gm__ const float* c3, __gm__ const float* c4,
    __gm__ const float* arc, __gm__ const float* bnd,
    __gm__ float* knots, __gm__ float* res,
    int32_t B, int32_t F, int32_t K_TOT, int32_t H, int32_t D
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t half = tid >> 6;
    int32_t ltid = tid & 63;
    int32_t n_kd = K_TOT * D;
    int32_t n_hd = H * D;
    int32_t b_stride = bnum * 2;

    for (int32_t b = bid * 2 + half; b < B; b += b_stride) {
        int32_t bd = b * D;
        for (int32_t idx = ltid; idx < n_kd; idx += 64) {
            int32_t f = idx / D;
            int32_t d = idx - f * D;
            if (f < F) {
                knots[b * n_kd + idx] =
                    mm[(b * F + f) * D + d]
                    + c0[f] * sp[bd + d]
                    + c1[f] * sv[bd + d]
                    + c2[f] * sa[bd + d]
                    + c3[f] * sj[bd + d]
                    + c4[f] * gp[bd + d];
            } else {
                knots[b * n_kd + idx] = gp[bd + d];
            }
        }
        int32_t base_hd = b * n_hd;
        for (int32_t idx = ltid; idx < n_hd; idx += 64) {
            res[base_hd + idx] = arc[base_hd + idx] - bnd[base_hd + idx];
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k13b_timeopt_status_copy_vf(
    __gm__ const int8_t* val_i8, __gm__ const float* hi, __gm__ const float* lo,
    __gm__ const uint8_t* init_u8, __gm__ const uint8_t* ival_u8,
    __gm__ const uint8_t* num_u8, __gm__ const uint8_t* stat_u8,
    __gm__ const float* unif, __gm__ const float* timing,
    __gm__ uint8_t* out_succ_u8, __gm__ int8_t* out_succ_i8, __gm__ int32_t* out_status,
    __gm__ uint8_t* out_num_u8, __gm__ float* out_unif, __gm__ float* out_timing,
    float hi_thr, float lo_thr, float inf_val,
    int32_t B, int32_t NT_ELEM
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();

    if (bid == 0) {
        for (int32_t i = tid; i < B; i += 128) {
            bool valid = (val_i8[i] != 0);
            bool init = (init_u8[i] != 0);
            bool ival = (ival_u8[i] != 0);
            bool num = (num_u8[i] != 0);
            bool stat = (stat_u8[i] != 0);
            bool succ = valid && (hi[i] >= hi_thr) && (lo[i] <= lo_thr) && init && ival;
            int32_t st_val = (!ival) ? 3 : ((!init) ? 1 : (succ ? 0 : 2));
            bool num_out = num && init && ival;
            float unif_out = stat ? 0.0f : (init ? unif[i] : inf_val);

            out_succ_u8[i] = succ ? 1 : 0;
            out_succ_i8[i] = succ ? 1 : 0;
            out_status[i] = st_val;
            out_num_u8[i] = num_out ? 1 : 0;
            out_unif[i] = unif_out;
        }
    }

    int32_t stride = bnum * 128;
    for (int32_t i = bid * 128 + tid; i < NT_ELEM; i += stride) {
        out_timing[i] = timing[i];
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k13c_val_masks_vf(
    __gm__ const float* p0, __gm__ const float* p1, __gm__ const float* p2, __gm__ const float* p3,
    __gm__ const float* p4, __gm__ const float* p5, __gm__ const float* p6, __gm__ const float* p7,
    __gm__ const uint8_t* dyn, __gm__ const uint8_t* tppv,
    __gm__ uint8_t* out_path, __gm__ uint8_t* out_coll, __gm__ uint8_t* out_dyn,
    int32_t B,
    int32_t N0, int32_t N1, int32_t N2, int32_t N3, int32_t N4, int32_t N5, int32_t N6, int32_t N7,
    int32_t B0, int32_t B1, int32_t B2, int32_t B3, int32_t B4, int32_t B5, int32_t B6, int32_t B7,
    int32_t HAS_DYN, int32_t HAS_TPPV, int32_t N_TPPV
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t w_stride = bnum * 4;
    __gm__ const float* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    int32_t Ns[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
    int32_t Bs[8] = {B0, B1, B2, B3, B4, B5, B6, B7};

    for (int32_t b = bid * 4 + wid; b < B; b += w_stride) {
        int32_t bad_mask = 0;
        if (HAS_DYN && dyn[b] == 0) bad_mask |= 4;
        for (int32_t k = 0; k < 8; ++k) {
            int32_t bk = Bs[k];
            if (bk < 0) continue;
            int32_t bit = (bk == 0) ? 1 : ((bk == 1) ? 2 : 4);
            if (bad_mask & bit) continue;
            int32_t nk = Ns[k];
            __gm__ const float* pk = ptrs[k] + b * nk;
            int32_t local_bad = 0;
            for (int32_t i = lane; i < nk; i += 32) {
                float v = pk[i];
                if (!(v <= 0.0f)) { local_bad = 1; break; }
            }
            for (int32_t mask = 16; mask > 0; mask >>= 1) {
                local_bad |= AscendC::Simt::WarpShflXorSync(local_bad, mask);
            }
            if (local_bad) bad_mask |= bit;
        }
        if (HAS_TPPV && !(bad_mask & 2)) {
            int32_t local_bad = 0;
            int32_t base = b * N_TPPV;
            for (int32_t i = lane; i < N_TPPV; i += 32) {
                if (tppv[base + i] == 0) { local_bad = 1; break; }
            }
            for (int32_t mask = 16; mask > 0; mask >>= 1) {
                local_bad |= AscendC::Simt::WarpShflXorSync(local_bad, mask);
            }
            if (local_bad) bad_mask |= 2;
        }
        if (lane == 0) {
            out_coll[b] = (bad_mask & 1) ? 0 : 1;
            out_path[b] = (bad_mask & 2) ? 0 : 1;
            out_dyn[b] = (bad_mask & 4) ? 0 : 1;
        }
    }
}
#endif

} // namespace

// =============================================================================
// 1. K9a: Homotopy Shortlist Candidate Build + Exact Path Length (950PR SIMT + Vector fallback)
// =============================================================================
extern "C" __global__ __vector__ void k9_shortlist_build_cand_ac_kernel(
    GM_ADDR qs_addr, GM_ADDR ik_g_addr, GM_ADDR gidx_addr, GM_ADDR t_sched_addr,
    GM_ADDR r_alpha_addr, GM_ADDR rbell_addr, GM_ADDR qret_addr,
    GM_ADDR sin1_addr, GM_ADDR w1_addr, GM_ADDR sin2_addr, GM_ADDR w2_addr,
    GM_ADDR qmin_addr, GM_ADDR qmax_addr,
    GM_ADDR out_q_addr, GM_ADDR out_plen_addr,
    int32_t B, int32_t H, int32_t D
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k9_shortlist_build_cand_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(qs_addr), reinterpret_cast<__gm__ const float*>(ik_g_addr),
        reinterpret_cast<__gm__ const int32_t*>(gidx_addr), reinterpret_cast<__gm__ const float*>(t_sched_addr),
        reinterpret_cast<__gm__ const float*>(r_alpha_addr), reinterpret_cast<__gm__ const float*>(rbell_addr),
        reinterpret_cast<__gm__ const float*>(qret_addr), reinterpret_cast<__gm__ const float*>(sin1_addr),
        reinterpret_cast<__gm__ const float*>(w1_addr), reinterpret_cast<__gm__ const float*>(sin2_addr),
        reinterpret_cast<__gm__ const float*>(w2_addr), reinterpret_cast<__gm__ const float*>(qmin_addr),
        reinterpret_cast<__gm__ const float*>(qmax_addr), reinterpret_cast<__gm__ float*>(out_q_addr),
        reinterpret_cast<__gm__ float*>(out_plen_addr), B, H, D
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;
    int32_t H_AL = ((H + 7) / 8) * 8;
    if (H_AL < 8) H_AL = 8;

    AscendC::GlobalTensor<float> g_qs, g_ikg, g_ts, g_ra, g_rb, g_qr, g_s1, g_w1, g_s2, g_w2, g_qmin, g_qmax, g_oq, g_pl;
    AscendC::GlobalTensor<int32_t> g_gidx;
    g_qs.SetGlobalBuffer((__gm__ float*)qs_addr);
    g_ikg.SetGlobalBuffer((__gm__ float*)ik_g_addr);
    g_gidx.SetGlobalBuffer((__gm__ int32_t*)gidx_addr);
    g_ts.SetGlobalBuffer((__gm__ float*)t_sched_addr);
    g_ra.SetGlobalBuffer((__gm__ float*)r_alpha_addr);
    g_rb.SetGlobalBuffer((__gm__ float*)rbell_addr);
    g_qr.SetGlobalBuffer((__gm__ float*)qret_addr);
    g_s1.SetGlobalBuffer((__gm__ float*)sin1_addr);
    g_w1.SetGlobalBuffer((__gm__ float*)w1_addr);
    g_s2.SetGlobalBuffer((__gm__ float*)sin2_addr);
    g_w2.SetGlobalBuffer((__gm__ float*)w2_addr);
    g_qmin.SetGlobalBuffer((__gm__ float*)qmin_addr);
    g_qmax.SetGlobalBuffer((__gm__ float*)qmax_addr);
    g_oq.SetGlobalBuffer((__gm__ float*)out_q_addr);
    g_pl.SetGlobalBuffer((__gm__ float*)out_plen_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_qs, b_qg, b_dq, b_qr, b_qlo, b_qhi, b_w1, b_w2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_rb, b_s1, b_s2, b_ts, b_cur, b_prev, b_tmp, b_scr, b_f, b_i;
    pipe.InitBuffer(b_qs, D_AL * sizeof(float));
    pipe.InitBuffer(b_qg, D_AL * sizeof(float));
    pipe.InitBuffer(b_dq, D_AL * sizeof(float));
    pipe.InitBuffer(b_qr, D_AL * sizeof(float));
    pipe.InitBuffer(b_qlo, D_AL * sizeof(float));
    pipe.InitBuffer(b_qhi, D_AL * sizeof(float));
    pipe.InitBuffer(b_w1, D_AL * sizeof(float));
    pipe.InitBuffer(b_w2, D_AL * sizeof(float));
    pipe.InitBuffer(b_rb, H_AL * sizeof(float));
    pipe.InitBuffer(b_s1, H_AL * sizeof(float));
    pipe.InitBuffer(b_s2, H_AL * sizeof(float));
    pipe.InitBuffer(b_ts, D_AL * sizeof(float));
    pipe.InitBuffer(b_cur, D_AL * sizeof(float));
    pipe.InitBuffer(b_prev, D_AL * sizeof(float));
    pipe.InitBuffer(b_tmp, D_AL * sizeof(float));
    pipe.InitBuffer(b_scr, 64 * sizeof(float));
    pipe.InitBuffer(b_f, 16 * sizeof(float));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));

    auto qs_ub = b_qs.Get<float>(), qg_ub = b_qg.Get<float>(), dq_ub = b_dq.Get<float>(), qr_ub = b_qr.Get<float>();
    auto qlo_ub = b_qlo.Get<float>(), qhi_ub = b_qhi.Get<float>(), w1_ub = b_w1.Get<float>(), w2_ub = b_w2.Get<float>();
    auto rb_ub = b_rb.Get<float>(), s1_ub = b_s1.Get<float>(), s2_ub = b_s2.Get<float>();
    auto ts_ub = b_ts.Get<float>(), cur_ub = b_cur.Get<float>(), prev_ub = b_prev.Get<float>();
    auto tmp_ub = b_tmp.Get<float>(), scr_ub = b_scr.Get<float>(), f_ub = b_f.Get<float>();
    auto i_ub = b_i.Get<int32_t>();

    dma_load(qs_ub, g_qs, 0, D);
    dma_load(qr_ub, g_qr, 0, D);
    dma_load(qlo_ub, g_qmin, 0, D);
    dma_load(qhi_ub, g_qmax, 0, D);
    dma_load(rb_ub, g_rb, 0, H);
    dma_load(s1_ub, g_s1, 0, H);
    dma_load(s2_ub, g_s2, 0, H);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Adds(qlo_ub, qlo_ub, 1.0e-4f, D);
    AscendC::Adds(qhi_ub, qhi_ub, -1.0e-4f, D);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    for (int32_t b = bid; b < B; b += bnum) {
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        dma_load(i_ub, g_gidx, b, 1);
        dma_load(f_ub, g_ra, b, 1);
        dma_load(w1_ub, g_w1, b * D, D);
        dma_load(w2_ub, g_w2, b * D, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        int32_t gi = i_ub.GetValue(0);
        float ra = f_ub.GetValue(0);

        dma_load(qg_ub, g_ikg, gi * D, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Sub(dq_ub, qg_ub, qs_ub, D);

        float plen = 0.0f;
        for (int32_t h = 0; h < H; ++h) {
            int32_t off = (b * H + h) * D;
            if (h > 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
            if (h == 0) {
                AscendC::Adds(cur_ub, qs_ub, 0.0f, D);
            } else if (h == H - 1) {
                AscendC::Adds(cur_ub, qg_ub, 0.0f, D);
            } else {
                dma_load(ts_ub, g_ts, off, D);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                float rb_h = ra * rb_ub.GetValue(h);
                float s1_h = s1_ub.GetValue(h);
                float s2_h = s2_ub.GetValue(h);
                AscendC::Mul(cur_ub, ts_ub, dq_ub, D);
                AscendC::Add(cur_ub, cur_ub, qs_ub, D);
                AscendC::Sub(tmp_ub, qr_ub, cur_ub, D);
                AscendC::Axpy(cur_ub, tmp_ub, rb_h, D);
                AscendC::Axpy(cur_ub, w1_ub, s1_h, D);
                AscendC::Axpy(cur_ub, w2_ub, s2_h, D);
                AscendC::Max(cur_ub, cur_ub, qlo_ub, D);
                AscendC::Min(cur_ub, cur_ub, qhi_ub, D);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store(g_oq, cur_ub, off, D);

            if (h > 0) {
                AscendC::Sub(tmp_ub, cur_ub, prev_ub, D);
                AscendC::Mul(tmp_ub, tmp_ub, tmp_ub, D);
                float sq = vec_sum_exact(tmp_ub, scr_ub, f_ub[8], D);
                plen += __sqrtf(sq + 1.0e-12f);
            }
            AscendC::Adds(prev_ub, cur_ub, 0.0f, D);
        }
        f_ub.SetValue(8, plen);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_pl, f_ub[8], b, 1);
    }
#endif
}

extern "C" int64_t call_k9_shortlist_build_cand_ac(
    uint32_t blockDim, void* stream,
    uint64_t qs_addr, uint64_t ik_g_addr, uint64_t gidx_addr, uint64_t t_sched_addr,
    uint64_t r_alpha_addr, uint64_t rbell_addr, uint64_t qret_addr,
    uint64_t sin1_addr, uint64_t w1_addr, uint64_t sin2_addr, uint64_t w2_addr,
    uint64_t qmin_addr, uint64_t qmax_addr,
    uint64_t out_q_addr, uint64_t out_plen_addr,
    int32_t B, int32_t H, int32_t D
) {
    k9_shortlist_build_cand_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(qs_addr), reinterpret_cast<GM_ADDR>(ik_g_addr),
        reinterpret_cast<GM_ADDR>(gidx_addr), reinterpret_cast<GM_ADDR>(t_sched_addr),
        reinterpret_cast<GM_ADDR>(r_alpha_addr), reinterpret_cast<GM_ADDR>(rbell_addr),
        reinterpret_cast<GM_ADDR>(qret_addr), reinterpret_cast<GM_ADDR>(sin1_addr),
        reinterpret_cast<GM_ADDR>(w1_addr), reinterpret_cast<GM_ADDR>(sin2_addr),
        reinterpret_cast<GM_ADDR>(w2_addr), reinterpret_cast<GM_ADDR>(qmin_addr),
        reinterpret_cast<GM_ADDR>(qmax_addr), reinterpret_cast<GM_ADDR>(out_q_addr),
        reinterpret_cast<GM_ADDR>(out_plen_addr), B, H, D
    );
    return 0;
}

// =============================================================================
// 2. K9b: Homotopy Shortlist Scoring ([B, H] -> [3, B]) (950PR SIMT + fallback)
// =============================================================================
extern "C" __global__ __vector__ void k9_shortlist_score_ac_kernel(
    GM_ADDR sc_addr, GM_ADDR scg_addr, GM_ADDR sf_addr, GM_ADDR plen_addr,
    GM_ADDR out_smg_addr,
    int32_t B, int32_t H, int32_t HAS_SF
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k9_shortlist_score_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(sc_addr), reinterpret_cast<__gm__ const float*>(scg_addr),
        reinterpret_cast<__gm__ const float*>(sf_addr), reinterpret_cast<__gm__ const float*>(plen_addr),
        reinterpret_cast<__gm__ float*>(out_smg_addr), B, H, HAS_SF
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t H_AL = ((H + 7) / 8) * 8;
    if (H_AL < 8) H_AL = 8;

    AscendC::GlobalTensor<float> g_sc, g_scg, g_sf, g_pl, g_out;
    g_sc.SetGlobalBuffer((__gm__ float*)sc_addr);
    g_scg.SetGlobalBuffer((__gm__ float*)scg_addr);
    g_sf.SetGlobalBuffer((__gm__ float*)sf_addr);
    g_pl.SetGlobalBuffer((__gm__ float*)plen_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_smg_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sc, b_scg, b_sf, b_scr, b_f, b_fout;
    pipe.InitBuffer(b_sc, H_AL * sizeof(float));
    pipe.InitBuffer(b_scg, H_AL * sizeof(float));
    pipe.InitBuffer(b_sf, H_AL * sizeof(float));
    pipe.InitBuffer(b_scr, 64 * sizeof(float));
    pipe.InitBuffer(b_f, 16 * sizeof(float));    // [0]=plen, [8]=red
    pipe.InitBuffer(b_fout, 24 * sizeof(float)); // [0]=score, [8]=max_p, [16]=gmax_p
    auto sc_ub = b_sc.Get<float>(), scg_ub = b_scg.Get<float>(), sf_ub = b_sf.Get<float>();
    auto scr_ub = b_scr.Get<float>(), f_ub = b_f.Get<float>(), fout_ub = b_fout.Get<float>();

    for (int32_t b = bid; b < B; b += bnum) {
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        dma_load(sc_ub, g_sc, b * H, H);
        dma_load(scg_ub, g_scg, b * H, H);
        if (HAS_SF) dma_load(sf_ub, g_sf, b * H, H);
        dma_load(f_ub, g_pl, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        if (HAS_SF) {
            AscendC::Add(sc_ub, sc_ub, sf_ub, H);
            AscendC::Add(scg_ub, scg_ub, sf_ub, H);
        }
        float max_p = vec_max_exact(sc_ub, scr_ub, f_ub[8], H);
        float sum_p = vec_sum_exact(sc_ub, scr_ub, f_ub[8], H);
        float gmax_p = vec_max_exact(scg_ub, scr_ub, f_ub[8], H);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        float score = max_p * 1000.0f + sum_p * 20.0f + f_ub.GetValue(0) * 0.05f;

        fout_ub.SetValue(0, score);
        fout_ub.SetValue(8, max_p);
        fout_ub.SetValue(16, gmax_p);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_out, fout_ub, 0 * B + b, 1);
        dma_store(g_out, fout_ub[8], 1 * B + b, 1);
        dma_store(g_out, fout_ub[16], 2 * B + b, 1);
    }
#endif
}

extern "C" int64_t call_k9_shortlist_score_ac(
    uint32_t blockDim, void* stream,
    uint64_t sc_addr, uint64_t scg_addr, uint64_t sf_addr, uint64_t plen_addr,
    uint64_t out_smg_addr,
    int32_t B, int32_t H, int32_t HAS_SF
) {
    k9_shortlist_score_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sc_addr), reinterpret_cast<GM_ADDR>(scg_addr),
        reinterpret_cast<GM_ADDR>(sf_addr), reinterpret_cast<GM_ADDR>(plen_addr),
        reinterpret_cast<GM_ADDR>(out_smg_addr), B, H, HAS_SF
    );
    return 0;
}

// =============================================================================
// 3. K10: Lipschitz Certifier SoA Exact OBB Min-Dist (950PR SIMT + fallback)
// =============================================================================
extern "C" __global__ __vector__ void k10_exact_obb_min_dist_soa_ac_kernel(
    GM_ADDR sph_xyz_addr, // [3, S, B]
    GM_ADDR radii_addr,   // [S]
    GM_ADDR pack_addr,    // [1, O, 24]
    GM_ADDR count_addr,   // [1] int32
    GM_ADDR out_b_addr,   // [B]
    int32_t B_TOT, int32_t S_TOT, int32_t O_MAX
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k10_exact_obb_min_dist_soa_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(sph_xyz_addr), reinterpret_cast<__gm__ const float*>(radii_addr),
        reinterpret_cast<__gm__ const float*>(pack_addr), reinterpret_cast<__gm__ const int32_t*>(count_addr),
        reinterpret_cast<__gm__ float*>(out_b_addr), B_TOT, S_TOT, O_MAX
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t K10_BN = 16;
    constexpr int32_t MAX_O = 256;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t sb = S_TOT * B_TOT;
    int32_t n_tiles = (B_TOT + K10_BN - 1) / K10_BN;
    int32_t S_AL = ((S_TOT + 7) / 8) * 8;

    AscendC::GlobalTensor<float> g_sph, g_rad, g_pack, g_out;
    AscendC::GlobalTensor<int32_t> g_cnt;
    g_sph.SetGlobalBuffer((__gm__ float*)sph_xyz_addr);
    g_rad.SetGlobalBuffer((__gm__ float*)radii_addr);
    g_pack.SetGlobalBuffer((__gm__ float*)pack_addr);
    g_cnt.SetGlobalBuffer((__gm__ int32_t*)count_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_b_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pack, b_rad, b_i, b_px, b_py, b_pz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_lx, b_ly, b_lz, b_dx, b_dy, b_dz, b_ox, b_oy, b_oz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_d, b_tmp, b_min, b_zero;
    pipe.InitBuffer(b_pack, MAX_O * 24 * sizeof(float));
    pipe.InitBuffer(b_rad, S_AL * sizeof(float));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_px, K10_BN * sizeof(float));
    pipe.InitBuffer(b_py, K10_BN * sizeof(float));
    pipe.InitBuffer(b_pz, K10_BN * sizeof(float));
    pipe.InitBuffer(b_lx, K10_BN * sizeof(float));
    pipe.InitBuffer(b_ly, K10_BN * sizeof(float));
    pipe.InitBuffer(b_lz, K10_BN * sizeof(float));
    pipe.InitBuffer(b_dx, K10_BN * sizeof(float));
    pipe.InitBuffer(b_dy, K10_BN * sizeof(float));
    pipe.InitBuffer(b_dz, K10_BN * sizeof(float));
    pipe.InitBuffer(b_ox, K10_BN * sizeof(float));
    pipe.InitBuffer(b_oy, K10_BN * sizeof(float));
    pipe.InitBuffer(b_oz, K10_BN * sizeof(float));
    pipe.InitBuffer(b_d, K10_BN * sizeof(float));
    pipe.InitBuffer(b_tmp, K10_BN * sizeof(float));
    pipe.InitBuffer(b_min, K10_BN * sizeof(float));
    pipe.InitBuffer(b_zero, K10_BN * sizeof(float));

    auto pack_ub = b_pack.Get<float>(), rad_ub = b_rad.Get<float>();
    auto i_ub = b_i.Get<int32_t>();
    auto px_ub = b_px.Get<float>(), py_ub = b_py.Get<float>(), pz_ub = b_pz.Get<float>();
    auto lx_ub = b_lx.Get<float>(), ly_ub = b_ly.Get<float>(), lz_ub = b_lz.Get<float>();
    auto dx_ub = b_dx.Get<float>(), dy_ub = b_dy.Get<float>(), dz_ub = b_dz.Get<float>();
    auto ox_ub = b_ox.Get<float>(), oy_ub = b_oy.Get<float>(), oz_ub = b_oz.Get<float>();
    auto d_ub = b_d.Get<float>(), tmp_ub = b_tmp.Get<float>(), min_ub = b_min.Get<float>(), zero_ub = b_zero.Get<float>();

    AscendC::Duplicate(zero_ub, 0.0f, K10_BN);
    dma_load(i_ub, g_cnt, 0, 1);
    dma_load(rad_ub, g_rad, 0, S_TOT);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    int32_t nb_live = i_ub.GetValue(0);
    if (nb_live < 0) nb_live = 0;
    if (nb_live > O_MAX) nb_live = O_MAX;
    if (nb_live > MAX_O) nb_live = MAX_O;
    if (nb_live > 0) {
        dma_load(pack_ub, g_pack, 0, nb_live * 24);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    }

    for (int32_t t = bid; t < n_tiles; t += bnum) {
        int32_t b0 = t * K10_BN;
        int32_t bn = (B_TOT - b0) < K10_BN ? (B_TOT - b0) : K10_BN;
        AscendC::Duplicate(min_ub, 1.0e6f, K10_BN);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t s = 0; s < S_TOT; ++s) {
            float rad = rad_ub.GetValue(s);
            if (rad <= 0.0f) continue;
            int32_t off = s * B_TOT + b0;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            dma_load(px_ub, g_sph, 0 * sb + off, bn);
            dma_load(py_ub, g_sph, 1 * sb + off, bn);
            dma_load(pz_ub, g_sph, 2 * sb + off, bn);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            for (int32_t box = 0; box < nb_live; ++box) {
                int32_t bo = box * 24;
                if (pack_ub.GetValue(bo + 15) <= 0.5f) continue;
                float r00 = pack_ub.GetValue(bo + 0), r01 = pack_ub.GetValue(bo + 1), r02 = pack_ub.GetValue(bo + 2);
                float r10 = pack_ub.GetValue(bo + 3), r11 = pack_ub.GetValue(bo + 4), r12 = pack_ub.GetValue(bo + 5);
                float r20 = pack_ub.GetValue(bo + 6), r21 = pack_ub.GetValue(bo + 7), r22 = pack_ub.GetValue(bo + 8);
                float tx = pack_ub.GetValue(bo + 9), ty = pack_ub.GetValue(bo + 10), tz = pack_ub.GetValue(bo + 11);
                float hx = pack_ub.GetValue(bo + 12), hy = pack_ub.GetValue(bo + 13), hz = pack_ub.GetValue(bo + 14);

                AscendC::Muls(lx_ub, px_ub, r00, K10_BN);
                AscendC::Muls(tmp_ub, py_ub, r01, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lx_ub, lx_ub, tmp_ub, K10_BN);
                AscendC::Muls(tmp_ub, pz_ub, r02, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lx_ub, lx_ub, tmp_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(lx_ub, lx_ub, tx, K10_BN);

                AscendC::Muls(ly_ub, px_ub, r10, K10_BN);
                AscendC::Muls(tmp_ub, py_ub, r11, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ly_ub, ly_ub, tmp_ub, K10_BN);
                AscendC::Muls(tmp_ub, pz_ub, r12, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ly_ub, ly_ub, tmp_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ly_ub, ly_ub, ty, K10_BN);

                AscendC::Muls(lz_ub, px_ub, r20, K10_BN);
                AscendC::Muls(tmp_ub, py_ub, r21, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lz_ub, lz_ub, tmp_ub, K10_BN);
                AscendC::Muls(tmp_ub, pz_ub, r22, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lz_ub, lz_ub, tmp_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(lz_ub, lz_ub, tz, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Abs(dx_ub, lx_ub, K10_BN);
                AscendC::Abs(dy_ub, ly_ub, K10_BN);
                AscendC::Abs(dz_ub, lz_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(dx_ub, dx_ub, -hx, K10_BN);
                AscendC::Adds(dy_ub, dy_ub, -hy, K10_BN);
                AscendC::Adds(dz_ub, dz_ub, -hz, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Max(ox_ub, dx_ub, zero_ub, K10_BN);
                AscendC::Max(oy_ub, dy_ub, zero_ub, K10_BN);
                AscendC::Max(oz_ub, dz_ub, zero_ub, K10_BN);
                AscendC::Max(tmp_ub, dx_ub, dy_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max(tmp_ub, tmp_ub, dz_ub, K10_BN);
                AscendC::Mul(d_ub, ox_ub, ox_ub, K10_BN);
                AscendC::Mul(ox_ub, oy_ub, oy_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(d_ub, d_ub, ox_ub, K10_BN);
                AscendC::Mul(oz_ub, oz_ub, oz_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(d_ub, d_ub, oz_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(d_ub, d_ub, K10_BN);
                AscendC::Min(tmp_ub, tmp_ub, zero_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(d_ub, d_ub, tmp_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(d_ub, d_ub, -rad, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Min(min_ub, min_ub, d_ub, K10_BN);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_out, min_ub, b0, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
#endif
}

extern "C" __global__ __aicore__ void k10_obb_sb_simt_ac_kernel(
    GM_ADDR sph_xyz_addr, GM_ADDR radii_addr, GM_ADDR pack_addr, GM_ADDR count_addr,
    GM_ADDR obb_sb_addr, int32_t B_TOT, int32_t S_TOT, int32_t O_MAX
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t V_BN = 256;
    constexpr int32_t MAX_O = 256;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t sb = S_TOT * B_TOT;
    int32_t n_bt = (B_TOT + V_BN - 1) / V_BN;
    int32_t total_tasks = S_TOT * n_bt;
    int32_t S_AL = ((S_TOT + 7) / 8) * 8;

    AscendC::GlobalTensor<float> g_sph, g_rad, g_pack, g_obb;
    AscendC::GlobalTensor<int32_t> g_cnt;
    g_sph.SetGlobalBuffer((__gm__ float*)sph_xyz_addr);
    g_rad.SetGlobalBuffer((__gm__ float*)radii_addr);
    g_pack.SetGlobalBuffer((__gm__ float*)pack_addr);
    g_cnt.SetGlobalBuffer((__gm__ int32_t*)count_addr);
    g_obb.SetGlobalBuffer((__gm__ float*)obb_sb_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pack, b_rad, b_i, b_px, b_py, b_pz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_lx, b_ly, b_lz, b_dx, b_dy, b_dz, b_ox, b_oy, b_oz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_d, b_tmp, b_min, b_zero;
    pipe.InitBuffer(b_pack, MAX_O * 24 * sizeof(float));
    pipe.InitBuffer(b_rad, S_AL * sizeof(float));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_px, V_BN * sizeof(float));
    pipe.InitBuffer(b_py, V_BN * sizeof(float));
    pipe.InitBuffer(b_pz, V_BN * sizeof(float));
    pipe.InitBuffer(b_lx, V_BN * sizeof(float));
    pipe.InitBuffer(b_ly, V_BN * sizeof(float));
    pipe.InitBuffer(b_lz, V_BN * sizeof(float));
    pipe.InitBuffer(b_dx, V_BN * sizeof(float));
    pipe.InitBuffer(b_dy, V_BN * sizeof(float));
    pipe.InitBuffer(b_dz, V_BN * sizeof(float));
    pipe.InitBuffer(b_ox, V_BN * sizeof(float));
    pipe.InitBuffer(b_oy, V_BN * sizeof(float));
    pipe.InitBuffer(b_oz, V_BN * sizeof(float));
    pipe.InitBuffer(b_d, V_BN * sizeof(float));
    pipe.InitBuffer(b_tmp, V_BN * sizeof(float));
    pipe.InitBuffer(b_min, V_BN * sizeof(float));
    pipe.InitBuffer(b_zero, V_BN * sizeof(float));

    auto pack_ub = b_pack.Get<float>(), rad_ub = b_rad.Get<float>();
    auto i_ub = b_i.Get<int32_t>();
    auto px_ub = b_px.Get<float>(), py_ub = b_py.Get<float>(), pz_ub = b_pz.Get<float>();
    auto lx_ub = b_lx.Get<float>(), ly_ub = b_ly.Get<float>(), lz_ub = b_lz.Get<float>();
    auto dx_ub = b_dx.Get<float>(), dy_ub = b_dy.Get<float>(), dz_ub = b_dz.Get<float>();
    auto ox_ub = b_ox.Get<float>(), oy_ub = b_oy.Get<float>(), oz_ub = b_oz.Get<float>();
    auto d_ub = b_d.Get<float>(), tmp_ub = b_tmp.Get<float>(), min_ub = b_min.Get<float>(), zero_ub = b_zero.Get<float>();

    AscendC::Duplicate(zero_ub, 0.0f, V_BN);
    dma_load(i_ub, g_cnt, 0, 1);
    dma_load(rad_ub, g_rad, 0, S_TOT);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    int32_t nb_live = i_ub.GetValue(0);
    if (nb_live < 0) nb_live = 0;
    if (nb_live > O_MAX) nb_live = O_MAX;
    if (nb_live > MAX_O) nb_live = MAX_O;
    if (nb_live > 0) {
        dma_load(pack_ub, g_pack, 0, nb_live * 24);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    }

    for (int32_t task = bid; task < total_tasks; task += bnum) {
        int32_t s = task / n_bt;
        int32_t bt = task - s * n_bt;
        int32_t b0 = bt * V_BN;
        int32_t bn = (B_TOT - b0) < V_BN ? (B_TOT - b0) : V_BN;
        int32_t off = s * B_TOT + b0;
        float rad = rad_ub.GetValue(s);

        AscendC::Duplicate(min_ub, 1.0e6f, V_BN);
        bool any_box = false;
        if (rad > 0.0f && nb_live > 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            dma_load(px_ub, g_sph, 0 * sb + off, bn);
            dma_load(py_ub, g_sph, 1 * sb + off, bn);
            dma_load(pz_ub, g_sph, 2 * sb + off, bn);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            for (int32_t box = 0; box < nb_live; ++box) {
                int32_t bo = box * 24;
                if (pack_ub.GetValue(bo + 15) <= 0.5f) continue;
                float r00 = pack_ub.GetValue(bo + 0), r01 = pack_ub.GetValue(bo + 1), r02 = pack_ub.GetValue(bo + 2);
                float r10 = pack_ub.GetValue(bo + 3), r11 = pack_ub.GetValue(bo + 4), r12 = pack_ub.GetValue(bo + 5);
                float r20 = pack_ub.GetValue(bo + 6), r21 = pack_ub.GetValue(bo + 7), r22 = pack_ub.GetValue(bo + 8);
                float tx = pack_ub.GetValue(bo + 9), ty = pack_ub.GetValue(bo + 10), tz = pack_ub.GetValue(bo + 11);
                float hx = pack_ub.GetValue(bo + 12), hy = pack_ub.GetValue(bo + 13), hz = pack_ub.GetValue(bo + 14);

                AscendC::Muls(lx_ub, px_ub, r00, V_BN);
                AscendC::Axpy(lx_ub, py_ub, r01, V_BN);
                AscendC::Axpy(lx_ub, pz_ub, r02, V_BN);
                AscendC::Adds(lx_ub, lx_ub, tx, V_BN);

                AscendC::Muls(ly_ub, px_ub, r10, V_BN);
                AscendC::Axpy(ly_ub, py_ub, r11, V_BN);
                AscendC::Axpy(ly_ub, pz_ub, r12, V_BN);
                AscendC::Adds(ly_ub, ly_ub, ty, V_BN);

                AscendC::Muls(lz_ub, px_ub, r20, V_BN);
                AscendC::Axpy(lz_ub, py_ub, r21, V_BN);
                AscendC::Axpy(lz_ub, pz_ub, r22, V_BN);
                AscendC::Adds(lz_ub, lz_ub, tz, V_BN);

                AscendC::Abs(dx_ub, lx_ub, V_BN);
                AscendC::Abs(dy_ub, ly_ub, V_BN);
                AscendC::Abs(dz_ub, lz_ub, V_BN);
                AscendC::Adds(dx_ub, dx_ub, -hx, V_BN);
                AscendC::Adds(dy_ub, dy_ub, -hy, V_BN);
                AscendC::Adds(dz_ub, dz_ub, -hz, V_BN);

                AscendC::Max(ox_ub, dx_ub, zero_ub, V_BN);
                AscendC::Max(oy_ub, dy_ub, zero_ub, V_BN);
                AscendC::Max(oz_ub, dz_ub, zero_ub, V_BN);
                AscendC::Max(tmp_ub, dx_ub, dy_ub, V_BN);
                AscendC::Max(tmp_ub, tmp_ub, dz_ub, V_BN);

                AscendC::Mul(d_ub, ox_ub, ox_ub, V_BN);
                AscendC::Mul(ox_ub, oy_ub, oy_ub, V_BN);
                AscendC::Add(d_ub, d_ub, ox_ub, V_BN);
                AscendC::Mul(oz_ub, oz_ub, oz_ub, V_BN);
                AscendC::Add(d_ub, d_ub, oz_ub, V_BN);
                AscendC::Sqrt(d_ub, d_ub, V_BN);
                AscendC::Min(tmp_ub, tmp_ub, zero_ub, V_BN);
                AscendC::Add(d_ub, d_ub, tmp_ub, V_BN);
                if (!any_box) {
                    AscendC::Adds(min_ub, d_ub, 0.0f, V_BN);
                    any_box = true;
                } else {
                    AscendC::Min(min_ub, min_ub, d_ub, V_BN);
                }
            }
            if (any_box) {
                AscendC::Adds(min_ub, min_ub, -rad, V_BN);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_obb, min_ub, off, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

extern "C" __global__ __aicore__ void k10_min_sb_simt_ac_kernel(
    GM_ADDR obb_sb_addr, GM_ADDR out_b_addr, int32_t B_TOT, int32_t S_TOT
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t M_BN = 64;
    constexpr int32_t S_BLK = 64;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t n_tiles = (B_TOT + M_BN - 1) / M_BN;

    AscendC::GlobalTensor<float> g_obb, g_out;
    g_obb.SetGlobalBuffer((__gm__ float*)obb_sb_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_b_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_min, b_rows;
    pipe.InitBuffer(b_min, M_BN * sizeof(float));
    pipe.InitBuffer(b_rows, S_BLK * M_BN * sizeof(float));
    auto min_ub = b_min.Get<float>(), rows_ub = b_rows.Get<float>();

    for (int32_t t = bid; t < n_tiles; t += bnum) {
        int32_t b0 = t * M_BN;
        int32_t bn = (B_TOT - b0) < M_BN ? (B_TOT - b0) : M_BN;
        AscendC::Duplicate(min_ub, 1.0e6f, M_BN);
        uint32_t src_gap = static_cast<uint32_t>((B_TOT - bn) * sizeof(float));
        uint32_t dst_gap = static_cast<uint32_t>((M_BN - ((bn + 7) / 8) * 8) / 8);
        for (int32_t s0 = 0; s0 < S_TOT; s0 += S_BLK) {
            int32_t sn = (S_TOT - s0) < S_BLK ? (S_TOT - s0) : S_BLK;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopyExtParams ep{
                static_cast<uint16_t>(sn),
                static_cast<uint32_t>(bn * sizeof(float)),
                src_gap,
                dst_gap,
                0
            };
            AscendC::DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
            AscendC::DataCopyPad(rows_ub, g_obb[s0 * B_TOT + b0], ep, pp);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            for (int32_t k = 0; k < sn; ++k) {
                AscendC::Min(min_ub, min_ub, rows_ub[k * M_BN], M_BN);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_out, min_ub, b0, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

extern "C" int64_t call_k10_exact_obb_min_dist_soa_2stage_ac(
    uint32_t blockDim, void* stream,
    uint64_t sph_xyz_addr, uint64_t radii_addr, uint64_t pack_addr, uint64_t count_addr,
    uint64_t obb_sb_addr, uint64_t out_b_addr,
    int32_t B_TOT, int32_t S_TOT, int32_t O_MAX
) {
    k10_obb_sb_simt_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_xyz_addr), reinterpret_cast<GM_ADDR>(radii_addr),
        reinterpret_cast<GM_ADDR>(pack_addr), reinterpret_cast<GM_ADDR>(count_addr),
        reinterpret_cast<GM_ADDR>(obb_sb_addr), B_TOT, S_TOT, O_MAX
    );
    uint32_t b_min = static_cast<uint32_t>((B_TOT + 63) / 64);
    if (b_min < 1) b_min = 1;
    if (b_min > 56) b_min = 56;
    k10_min_sb_simt_ac_kernel<<<b_min, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(obb_sb_addr), reinterpret_cast<GM_ADDR>(out_b_addr),
        B_TOT, S_TOT
    );
    return 0;
}

extern "C" int64_t call_k10_exact_obb_min_dist_soa_ac(
    uint32_t blockDim, void* stream,
    uint64_t sph_xyz_addr, uint64_t radii_addr, uint64_t pack_addr, uint64_t count_addr,
    uint64_t out_b_addr,
    int32_t B_TOT, int32_t S_TOT, int32_t O_MAX
) {
    k10_exact_obb_min_dist_soa_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_xyz_addr), reinterpret_cast<GM_ADDR>(radii_addr),
        reinterpret_cast<GM_ADDR>(pack_addr), reinterpret_cast<GM_ADDR>(count_addr),
        reinterpret_cast<GM_ADDR>(out_b_addr), B_TOT, S_TOT, O_MAX
    );
    return 0;
}

// =============================================================================
// 4. K12: 1-Kernel Fused Seed IK Rank + Stable Top-K Gather (Vector WholeReduceMin + Batched DMA)
// =============================================================================
extern "C" __global__ __aicore__ void k12_ik_rank_gather_ac_kernel(
    GM_ADDR conv_addr, GM_ADDR feas_addr,
    GM_ADDR m0_addr, GM_ADDR m1_addr, GM_ADDR m2_addr,
    float w0, float w1, float w2,
    GM_ADDR q_addr, GM_ADDR tpos_addr, GM_ADDR tquat_addr, GM_ADDR com_addr,
    GM_ADDR perr_addr, GM_ADDR rerr_addr, GM_ADDR gidx_addr,
    GM_ADDR out_idx_addr, GM_ADDR out_q_addr, GM_ADDR out_succ_addr, GM_ADDR out_feas_addr,
    GM_ADDR out_tpos_addr, GM_ADDR out_tquat_addr, GM_ADDR out_com_addr,
    GM_ADDR out_perr_addr, GM_ADDR out_rerr_addr, GM_ADDR out_gidx_addr,
    int32_t N_SEEDS, int32_t R_RET, int32_t D,
    int32_t REQ_CONV, int32_t HAS_M1, int32_t HAS_M2,
    int32_t HAS_PERR, int32_t HAS_RERR, int32_t HAS_GIDX
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;

    int32_t N_AL = ((N_SEEDS + 63) / 64) * 64;
    if (N_AL < 64) N_AL = 64;
    int32_t NU8_AL = ((N_SEEDS + 31) / 32) * 32;
    int32_t R_AL = ((R_RET + 7) / 8) * 8;
    int32_t RU8_AL = ((R_RET + 31) / 32) * 32;
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;

    AscendC::GlobalTensor<uint8_t> g_conv, g_feas, g_osucc, g_ofeas;
    AscendC::GlobalTensor<float> g_m0, g_m1, g_m2, g_q, g_tp, g_tq, g_cm, g_pe, g_re;
    AscendC::GlobalTensor<float> g_oq, g_otp, g_otq, g_ocm, g_ope, g_ore;
    AscendC::GlobalTensor<int32_t> g_gi, g_ogi;
    AscendC::GlobalTensor<int64_t> g_oidx;

    g_conv.SetGlobalBuffer((__gm__ uint8_t*)conv_addr);
    g_feas.SetGlobalBuffer((__gm__ uint8_t*)feas_addr);
    g_m0.SetGlobalBuffer((__gm__ float*)m0_addr);
    g_m1.SetGlobalBuffer((__gm__ float*)m1_addr);
    g_m2.SetGlobalBuffer((__gm__ float*)m2_addr);
    g_q.SetGlobalBuffer((__gm__ float*)q_addr);
    g_tp.SetGlobalBuffer((__gm__ float*)tpos_addr);
    g_tq.SetGlobalBuffer((__gm__ float*)tquat_addr);
    g_cm.SetGlobalBuffer((__gm__ float*)com_addr);
    g_pe.SetGlobalBuffer((__gm__ float*)perr_addr);
    g_re.SetGlobalBuffer((__gm__ float*)rerr_addr);
    g_gi.SetGlobalBuffer((__gm__ int32_t*)gidx_addr);
    g_oidx.SetGlobalBuffer((__gm__ int64_t*)out_idx_addr);
    g_oq.SetGlobalBuffer((__gm__ float*)out_q_addr);
    g_osucc.SetGlobalBuffer((__gm__ uint8_t*)out_succ_addr);
    g_ofeas.SetGlobalBuffer((__gm__ uint8_t*)out_feas_addr);
    g_otp.SetGlobalBuffer((__gm__ float*)out_tpos_addr);
    g_otq.SetGlobalBuffer((__gm__ float*)out_tquat_addr);
    g_ocm.SetGlobalBuffer((__gm__ float*)out_com_addr);
    g_ope.SetGlobalBuffer((__gm__ float*)out_perr_addr);
    g_ore.SetGlobalBuffer((__gm__ float*)out_rerr_addr);
    g_ogi.SetGlobalBuffer((__gm__ int32_t*)out_gidx_addr);

    // Load ONLY the R_RET selected rows (16x less GM traffic than loading all N_SEEDS!)
    int32_t R_MAX = R_RET > 32 ? 32 : R_RET;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_conv, b_feas, b_m0, b_m1, b_m2, b_cost, b_red;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_qo, b_tpo, b_tqo, b_cmo, b_peo, b_reo, b_gio, b_oidx, b_osu, b_ofe;
    pipe.InitBuffer(b_conv, NU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_feas, NU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_m0, N_AL * sizeof(float));
    pipe.InitBuffer(b_m1, N_AL * sizeof(float));
    pipe.InitBuffer(b_m2, N_AL * sizeof(float));
    pipe.InitBuffer(b_cost, N_AL * sizeof(float));
    pipe.InitBuffer(b_red, 16 * sizeof(float));
    pipe.InitBuffer(b_qo, R_MAX * D_AL * sizeof(float));
    pipe.InitBuffer(b_tpo, R_MAX * 8 * sizeof(float));
    pipe.InitBuffer(b_tqo, R_MAX * 8 * sizeof(float));
    pipe.InitBuffer(b_cmo, R_MAX * 8 * sizeof(float));
    pipe.InitBuffer(b_peo, R_MAX * 8 * sizeof(float));
    pipe.InitBuffer(b_reo, R_MAX * 8 * sizeof(float));
    pipe.InitBuffer(b_gio, R_MAX * 8 * sizeof(int32_t));
    pipe.InitBuffer(b_oidx, R_AL * sizeof(int64_t));
    pipe.InitBuffer(b_osu, RU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_ofe, RU8_AL * sizeof(uint8_t));

    auto conv_ub = b_conv.Get<uint8_t>(), feas_ub = b_feas.Get<uint8_t>();
    auto m0_ub = b_m0.Get<float>(), m1_ub = b_m1.Get<float>(), m2_ub = b_m2.Get<float>(), cost_ub = b_cost.Get<float>();
    auto red_ub = b_red.Get<float>();
    auto red_u32 = b_red.Get<uint32_t>();
    auto qo_ub = b_qo.Get<float>(), tpo_ub = b_tpo.Get<float>(), tqo_ub = b_tqo.Get<float>(), cmo_ub = b_cmo.Get<float>();
    auto peo_ub = b_peo.Get<float>(), reo_ub = b_reo.Get<float>();
    auto gio_ub = b_gio.Get<int32_t>();
    auto oidx_ub = b_oidx.Get<int64_t>();
    auto osu_ub = b_osu.Get<uint8_t>(), ofe_ub = b_ofe.Get<uint8_t>();

    if (REQ_CONV) dma_load(conv_ub, g_conv, 0, N_SEEDS);
    dma_load(feas_ub, g_feas, 0, N_SEEDS);
    dma_load(m0_ub, g_m0, 0, N_SEEDS);
    if (HAS_M1) dma_load(m1_ub, g_m1, 0, N_SEEDS);
    if (HAS_M2) dma_load(m2_ub, g_m2, 0, N_SEEDS);

    AscendC::Duplicate(cost_ub, 1.0e38f, N_AL);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Muls(cost_ub, m0_ub, w0, N_SEEDS);
    if (HAS_M1) AscendC::Axpy(cost_ub, m1_ub, w1, N_SEEDS);
    if (HAS_M2) AscendC::Axpy(cost_ub, m2_ub, w2, N_SEEDS);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    for (int32_t i = 0; i < N_SEEDS; ++i) {
        bool f = (feas_ub.GetValue(i) != 0);
        bool s = REQ_CONV ? ((conv_ub.GetValue(i) != 0) && f) : f;
        if (!s) cost_ub.SetValue(i, cost_ub.GetValue(i) + 1.0e16f);
    }

    int32_t sels[32];
    int32_t n_rep = N_AL / 64;
    for (int32_t r = 0; r < R_MAX; ++r) {
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WholeReduceMin<float>(red_ub, cost_ub, 64, n_rep, 1, 1, 8, AscendC::ReduceOrder::ORDER_VALUE_INDEX);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

        float best_c = red_ub.GetValue(0);
        int32_t sel = static_cast<int32_t>(red_u32.GetValue(1));
        if (n_rep == 2) {
            float c1 = red_ub.GetValue(2);
            int32_t idx1 = 64 + static_cast<int32_t>(red_u32.GetValue(3));
            if (c1 < best_c) {
                best_c = c1;
                sel = idx1;
            }
        }
        cost_ub.SetValue(sel, 1.0e38f);
        sels[r] = sel;
        bool f = (feas_ub.GetValue(sel) != 0);
        bool s = REQ_CONV ? ((conv_ub.GetValue(sel) != 0) && f) : f;
        oidx_ub.SetValue(r, static_cast<int64_t>(sel));
        osu_ub.SetValue(r, s ? 1 : 0);
        ofe_ub.SetValue(r, f ? 1 : 0);
    }

    // Single MTE2 burst for ONLY the R_MAX selected candidates!
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    for (int32_t r = 0; r < R_MAX; ++r) {
        int32_t sel = sels[r];
        dma_load(qo_ub[r * D_AL], g_q, sel * D, D);
        dma_load(tpo_ub[r * 8], g_tp, sel * 3, 3);
        dma_load(tqo_ub[r * 8], g_tq, sel * 4, 4);
        dma_load(cmo_ub[r * 8], g_cm, sel * 4, 4);
        if (HAS_PERR) dma_load(peo_ub[r * 8], g_pe, sel, 1);
        if (HAS_RERR) dma_load(reo_ub[r * 8], g_re, sel, 1);
        if (HAS_GIDX) dma_load(gio_ub[r * 8], g_gi, sel, 1);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);

    // Single MTE3 burst for ALL outputs!
    dma_store(g_oidx, oidx_ub, 0, R_MAX);
    dma_store(g_osucc, osu_ub, 0, R_MAX);
    dma_store(g_ofeas, ofe_ub, 0, R_MAX);
    for (int32_t r = 0; r < R_MAX; ++r) {
        dma_store(g_oq, qo_ub[r * D_AL], r * D, D);
        dma_store(g_otp, tpo_ub[r * 8], r * 3, 3);
        dma_store(g_otq, tqo_ub[r * 8], r * 4, 4);
        dma_store(g_ocm, cmo_ub[r * 8], r * 4, 4);
        if (HAS_PERR) dma_store(g_ope, peo_ub[r * 8], r, 1);
        if (HAS_RERR) dma_store(g_ore, reo_ub[r * 8], r, 1);
        if (HAS_GIDX) dma_store(g_ogi, gio_ub[r * 8], r, 1);
    }
}

extern "C" int64_t call_k12_ik_rank_gather_ac(
    uint32_t blockDim, void* stream,
    uint64_t conv_addr, uint64_t feas_addr,
    uint64_t m0_addr, uint64_t m1_addr, uint64_t m2_addr,
    float w0, float w1, float w2,
    uint64_t q_addr, uint64_t tpos_addr, uint64_t tquat_addr, uint64_t com_addr,
    uint64_t perr_addr, uint64_t rerr_addr, uint64_t gidx_addr,
    uint64_t out_idx_addr, uint64_t out_q_addr, uint64_t out_succ_addr, uint64_t out_feas_addr,
    uint64_t out_tpos_addr, uint64_t out_tquat_addr, uint64_t out_com_addr,
    uint64_t out_perr_addr, uint64_t out_rerr_addr, uint64_t out_gidx_addr,
    int32_t N_SEEDS, int32_t R_RET, int32_t D,
    int32_t REQ_CONV, int32_t HAS_M1, int32_t HAS_M2,
    int32_t HAS_PERR, int32_t HAS_RERR, int32_t HAS_GIDX
) {
    k12_ik_rank_gather_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(conv_addr), reinterpret_cast<GM_ADDR>(feas_addr),
        reinterpret_cast<GM_ADDR>(m0_addr), reinterpret_cast<GM_ADDR>(m1_addr),
        reinterpret_cast<GM_ADDR>(m2_addr), w0, w1, w2,
        reinterpret_cast<GM_ADDR>(q_addr), reinterpret_cast<GM_ADDR>(tpos_addr),
        reinterpret_cast<GM_ADDR>(tquat_addr), reinterpret_cast<GM_ADDR>(com_addr),
        reinterpret_cast<GM_ADDR>(perr_addr), reinterpret_cast<GM_ADDR>(rerr_addr),
        reinterpret_cast<GM_ADDR>(gidx_addr), reinterpret_cast<GM_ADDR>(out_idx_addr),
        reinterpret_cast<GM_ADDR>(out_q_addr), reinterpret_cast<GM_ADDR>(out_succ_addr),
        reinterpret_cast<GM_ADDR>(out_feas_addr), reinterpret_cast<GM_ADDR>(out_tpos_addr),
        reinterpret_cast<GM_ADDR>(out_tquat_addr), reinterpret_cast<GM_ADDR>(out_com_addr),
        reinterpret_cast<GM_ADDR>(out_perr_addr), reinterpret_cast<GM_ADDR>(out_rerr_addr),
        reinterpret_cast<GM_ADDR>(out_gidx_addr),
        N_SEEDS, R_RET, D, REQ_CONV, HAS_M1, HAS_M2, HAS_PERR, HAS_RERR, HAS_GIDX
    );
    return 0;
}

// =============================================================================
// 5. K13a: Fused fast_initialize_fit_kernel (950PR SIMT + fallback)
// =============================================================================
extern "C" __global__ __vector__ void k13a_init_fit_ac_kernel(
    GM_ADDR mm_addr,
    GM_ADDR sp_addr, GM_ADDR sv_addr, GM_ADDR sa_addr, GM_ADDR sj_addr, GM_ADDR gp_addr,
    GM_ADDR c0_addr, GM_ADDR c1_addr, GM_ADDR c2_addr, GM_ADDR c3_addr, GM_ADDR c4_addr,
    GM_ADDR arc_addr, GM_ADDR bnd_addr,
    GM_ADDR knots_addr, GM_ADDR res_addr,
    int32_t B, int32_t F, int32_t K_TOT, int32_t H, int32_t D
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k13a_init_fit_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(mm_addr),
        reinterpret_cast<__gm__ const float*>(sp_addr), reinterpret_cast<__gm__ const float*>(sv_addr),
        reinterpret_cast<__gm__ const float*>(sa_addr), reinterpret_cast<__gm__ const float*>(sj_addr),
        reinterpret_cast<__gm__ const float*>(gp_addr), reinterpret_cast<__gm__ const float*>(c0_addr),
        reinterpret_cast<__gm__ const float*>(c1_addr), reinterpret_cast<__gm__ const float*>(c2_addr),
        reinterpret_cast<__gm__ const float*>(c3_addr), reinterpret_cast<__gm__ const float*>(c4_addr),
        reinterpret_cast<__gm__ const float*>(arc_addr), reinterpret_cast<__gm__ const float*>(bnd_addr),
        reinterpret_cast<__gm__ float*>(knots_addr), reinterpret_cast<__gm__ float*>(res_addr),
        B, F, K_TOT, H, D
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t HD_BLK = 256;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t F_AL = ((F + 7) / 8) * 8;
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (F_AL < 8) F_AL = 8;
    if (D_AL < 8) D_AL = 8;

    AscendC::GlobalTensor<float> g_mm, g_sp, g_sv, g_sa, g_sj, g_gp;
    AscendC::GlobalTensor<float> g_c0, g_c1, g_c2, g_c3, g_c4, g_arc, g_bnd, g_kn, g_res;
    g_mm.SetGlobalBuffer((__gm__ float*)mm_addr);
    g_sp.SetGlobalBuffer((__gm__ float*)sp_addr);
    g_sv.SetGlobalBuffer((__gm__ float*)sv_addr);
    g_sa.SetGlobalBuffer((__gm__ float*)sa_addr);
    g_sj.SetGlobalBuffer((__gm__ float*)sj_addr);
    g_gp.SetGlobalBuffer((__gm__ float*)gp_addr);
    g_c0.SetGlobalBuffer((__gm__ float*)c0_addr);
    g_c1.SetGlobalBuffer((__gm__ float*)c1_addr);
    g_c2.SetGlobalBuffer((__gm__ float*)c2_addr);
    g_c3.SetGlobalBuffer((__gm__ float*)c3_addr);
    g_c4.SetGlobalBuffer((__gm__ float*)c4_addr);
    g_arc.SetGlobalBuffer((__gm__ float*)arc_addr);
    g_bnd.SetGlobalBuffer((__gm__ float*)bnd_addr);
    g_kn.SetGlobalBuffer((__gm__ float*)knots_addr);
    g_res.SetGlobalBuffer((__gm__ float*)res_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_c0, b_c1, b_c2, b_c3, b_c4;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sp, b_sv, b_sa, b_sj, b_gp, b_mm, b_val, b_tmp, b_a, b_b;
    pipe.InitBuffer(b_c0, F_AL * sizeof(float));
    pipe.InitBuffer(b_c1, F_AL * sizeof(float));
    pipe.InitBuffer(b_c2, F_AL * sizeof(float));
    pipe.InitBuffer(b_c3, F_AL * sizeof(float));
    pipe.InitBuffer(b_c4, F_AL * sizeof(float));
    pipe.InitBuffer(b_sp, D_AL * sizeof(float));
    pipe.InitBuffer(b_sv, D_AL * sizeof(float));
    pipe.InitBuffer(b_sa, D_AL * sizeof(float));
    pipe.InitBuffer(b_sj, D_AL * sizeof(float));
    pipe.InitBuffer(b_gp, D_AL * sizeof(float));
    pipe.InitBuffer(b_mm, D_AL * sizeof(float));
    pipe.InitBuffer(b_val, D_AL * sizeof(float));
    pipe.InitBuffer(b_tmp, D_AL * sizeof(float));
    pipe.InitBuffer(b_a, HD_BLK * sizeof(float));
    pipe.InitBuffer(b_b, HD_BLK * sizeof(float));

    auto c0_ub = b_c0.Get<float>(), c1_ub = b_c1.Get<float>(), c2_ub = b_c2.Get<float>();
    auto c3_ub = b_c3.Get<float>(), c4_ub = b_c4.Get<float>();
    auto sp_ub = b_sp.Get<float>(), sv_ub = b_sv.Get<float>(), sa_ub = b_sa.Get<float>();
    auto sj_ub = b_sj.Get<float>(), gp_ub = b_gp.Get<float>(), mm_ub = b_mm.Get<float>();
    auto val_ub = b_val.Get<float>(), tmp_ub = b_tmp.Get<float>(), a_ub = b_a.Get<float>(), b_ub = b_b.Get<float>();

    dma_load(c0_ub, g_c0, 0, F);
    dma_load(c1_ub, g_c1, 0, F);
    dma_load(c2_ub, g_c2, 0, F);
    dma_load(c3_ub, g_c3, 0, F);
    dma_load(c4_ub, g_c4, 0, F);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    int32_t n_hd = H * D;
    for (int32_t b = bid; b < B; b += bnum) {
        int32_t bd = b * D;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        dma_load(sp_ub, g_sp, bd, D);
        dma_load(sv_ub, g_sv, bd, D);
        dma_load(sa_ub, g_sa, bd, D);
        dma_load(sj_ub, g_sj, bd, D);
        dma_load(gp_ub, g_gp, bd, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        for (int32_t f = 0; f < F; ++f) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            dma_load(mm_ub, g_mm, (b * F + f) * D, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::Muls(val_ub, sp_ub, c0_ub.GetValue(f), D);
            AscendC::Axpy(val_ub, sv_ub, c1_ub.GetValue(f), D);
            AscendC::Axpy(val_ub, sa_ub, c2_ub.GetValue(f), D);
            AscendC::Axpy(val_ub, sj_ub, c3_ub.GetValue(f), D);
            AscendC::Axpy(val_ub, gp_ub, c4_ub.GetValue(f), D);
            AscendC::Add(val_ub, val_ub, mm_ub, D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store(g_kn, val_ub, (b * K_TOT + f) * D, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_kn, gp_ub, (b * K_TOT + F) * D, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

        int32_t base_hd = b * n_hd;
        for (int32_t off = 0; off < n_hd; off += HD_BLK) {
            int32_t cnt = (n_hd - off) < HD_BLK ? (n_hd - off) : HD_BLK;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            dma_load(a_ub, g_arc, base_hd + off, cnt);
            dma_load(b_ub, g_bnd, base_hd + off, cnt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Sub(a_ub, a_ub, b_ub, HD_BLK);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store(g_res, a_ub, base_hd + off, cnt);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }
#endif
}

extern "C" int64_t call_k13a_init_fit_ac(
    uint32_t blockDim, void* stream,
    uint64_t mm_addr,
    uint64_t sp_addr, uint64_t sv_addr, uint64_t sa_addr, uint64_t sj_addr, uint64_t gp_addr,
    uint64_t c0_addr, uint64_t c1_addr, uint64_t c2_addr, uint64_t c3_addr, uint64_t c4_addr,
    uint64_t arc_addr, uint64_t bnd_addr,
    uint64_t knots_addr, uint64_t res_addr,
    int32_t B, int32_t F, int32_t K_TOT, int32_t H, int32_t D
) {
    k13a_init_fit_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(mm_addr),
        reinterpret_cast<GM_ADDR>(sp_addr), reinterpret_cast<GM_ADDR>(sv_addr),
        reinterpret_cast<GM_ADDR>(sa_addr), reinterpret_cast<GM_ADDR>(sj_addr),
        reinterpret_cast<GM_ADDR>(gp_addr), reinterpret_cast<GM_ADDR>(c0_addr),
        reinterpret_cast<GM_ADDR>(c1_addr), reinterpret_cast<GM_ADDR>(c2_addr),
        reinterpret_cast<GM_ADDR>(c3_addr), reinterpret_cast<GM_ADDR>(c4_addr),
        reinterpret_cast<GM_ADDR>(arc_addr), reinterpret_cast<GM_ADDR>(bnd_addr),
        reinterpret_cast<GM_ADDR>(knots_addr), reinterpret_cast<GM_ADDR>(res_addr),
        B, F, K_TOT, H, D
    );
    return 0;
}

// =============================================================================
// 6. K13b: Fused TimeOpt Finish Status + Timing Copy (950PR SIMT + fallback)
// =============================================================================
extern "C" __global__ __vector__ void k13b_timeopt_status_copy_ac_kernel(
    GM_ADDR val_i8_addr, GM_ADDR hi_addr, GM_ADDR lo_addr,
    GM_ADDR init_u8_addr, GM_ADDR ival_u8_addr, GM_ADDR num_u8_addr, GM_ADDR stat_u8_addr,
    GM_ADDR unif_addr, GM_ADDR timing_addr,
    GM_ADDR out_succ_u8_addr, GM_ADDR out_succ_i8_addr, GM_ADDR out_status_addr,
    GM_ADDR out_num_u8_addr, GM_ADDR out_unif_addr, GM_ADDR out_timing_addr,
    float hi_thr, float lo_thr, float inf_val,
    int32_t B, int32_t NT_ELEM
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k13b_timeopt_status_copy_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const int8_t*>(val_i8_addr), reinterpret_cast<__gm__ const float*>(hi_addr),
        reinterpret_cast<__gm__ const float*>(lo_addr), reinterpret_cast<__gm__ const uint8_t*>(init_u8_addr),
        reinterpret_cast<__gm__ const uint8_t*>(ival_u8_addr), reinterpret_cast<__gm__ const uint8_t*>(num_u8_addr),
        reinterpret_cast<__gm__ const uint8_t*>(stat_u8_addr), reinterpret_cast<__gm__ const float*>(unif_addr),
        reinterpret_cast<__gm__ const float*>(timing_addr), reinterpret_cast<__gm__ uint8_t*>(out_succ_u8_addr),
        reinterpret_cast<__gm__ int8_t*>(out_succ_i8_addr), reinterpret_cast<__gm__ int32_t*>(out_status_addr),
        reinterpret_cast<__gm__ uint8_t*>(out_num_u8_addr), reinterpret_cast<__gm__ float*>(out_unif_addr),
        reinterpret_cast<__gm__ float*>(out_timing_addr), hi_thr, lo_thr, inf_val, B, NT_ELEM
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;

    constexpr int32_t T_BLK = 256;
    int32_t B_AL = ((B + 7) / 8) * 8;
    int32_t BU8_AL = ((B + 31) / 32) * 32;

    AscendC::GlobalTensor<int8_t> g_val, g_osi8;
    AscendC::GlobalTensor<uint8_t> g_init, g_ival, g_num, g_stat, g_osu8, g_onu8;
    AscendC::GlobalTensor<int32_t> g_ost;
    AscendC::GlobalTensor<float> g_hi, g_lo, g_unif, g_ounif, g_tim, g_otim;

    g_val.SetGlobalBuffer((__gm__ int8_t*)val_i8_addr);
    g_hi.SetGlobalBuffer((__gm__ float*)hi_addr);
    g_lo.SetGlobalBuffer((__gm__ float*)lo_addr);
    g_init.SetGlobalBuffer((__gm__ uint8_t*)init_u8_addr);
    g_ival.SetGlobalBuffer((__gm__ uint8_t*)ival_u8_addr);
    g_num.SetGlobalBuffer((__gm__ uint8_t*)num_u8_addr);
    g_stat.SetGlobalBuffer((__gm__ uint8_t*)stat_u8_addr);
    g_unif.SetGlobalBuffer((__gm__ float*)unif_addr);
    g_tim.SetGlobalBuffer((__gm__ float*)timing_addr);
    g_osu8.SetGlobalBuffer((__gm__ uint8_t*)out_succ_u8_addr);
    g_osi8.SetGlobalBuffer((__gm__ int8_t*)out_succ_i8_addr);
    g_ost.SetGlobalBuffer((__gm__ int32_t*)out_status_addr);
    g_onu8.SetGlobalBuffer((__gm__ uint8_t*)out_num_u8_addr);
    g_ounif.SetGlobalBuffer((__gm__ float*)out_unif_addr);
    g_otim.SetGlobalBuffer((__gm__ float*)out_timing_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_val, b_init, b_ival, b_num, b_stat, b_hi, b_lo, b_unif;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_osu8, b_osi8, b_ost, b_onu8, b_ounif, b_t;
    pipe.InitBuffer(b_val, BU8_AL * sizeof(int8_t));
    pipe.InitBuffer(b_init, BU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_ival, BU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_num, BU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_stat, BU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_hi, B_AL * sizeof(float));
    pipe.InitBuffer(b_lo, B_AL * sizeof(float));
    pipe.InitBuffer(b_unif, B_AL * sizeof(float));
    pipe.InitBuffer(b_osu8, BU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_osi8, BU8_AL * sizeof(int8_t));
    pipe.InitBuffer(b_ost, B_AL * sizeof(int32_t));
    pipe.InitBuffer(b_onu8, BU8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_ounif, B_AL * sizeof(float));
    pipe.InitBuffer(b_t, T_BLK * sizeof(float));

    auto val_ub = b_val.Get<int8_t>(), osi8_ub = b_osi8.Get<int8_t>();
    auto init_ub = b_init.Get<uint8_t>(), ival_ub = b_ival.Get<uint8_t>(), num_ub = b_num.Get<uint8_t>();
    auto stat_ub = b_stat.Get<uint8_t>(), osu8_ub = b_osu8.Get<uint8_t>(), onu8_ub = b_onu8.Get<uint8_t>();
    auto ost_ub = b_ost.Get<int32_t>();
    auto hi_ub = b_hi.Get<float>(), lo_ub = b_lo.Get<float>(), unif_ub = b_unif.Get<float>();
    auto ounif_ub = b_ounif.Get<float>(), t_ub = b_t.Get<float>();

    dma_load(val_ub, g_val, 0, B);
    dma_load(hi_ub, g_hi, 0, B);
    dma_load(lo_ub, g_lo, 0, B);
    dma_load(init_ub, g_init, 0, B);
    dma_load(ival_ub, g_ival, 0, B);
    dma_load(num_ub, g_num, 0, B);
    dma_load(stat_ub, g_stat, 0, B);
    dma_load(unif_ub, g_unif, 0, B);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    for (int32_t i = 0; i < B; ++i) {
        bool valid = (val_ub.GetValue(i) != 0);
        bool init = (init_ub.GetValue(i) != 0);
        bool ival = (ival_ub.GetValue(i) != 0);
        bool num = (num_ub.GetValue(i) != 0);
        bool stat = (stat_ub.GetValue(i) != 0);
        bool succ = valid && (hi_ub.GetValue(i) >= hi_thr) && (lo_ub.GetValue(i) <= lo_thr) && init && ival;
        int32_t st_val = (!ival) ? 3 : ((!init) ? 1 : (succ ? 0 : 2));
        bool num_out = num && init && ival;
        float unif_out = stat ? 0.0f : (init ? unif_ub.GetValue(i) : inf_val);

        osu8_ub.SetValue(i, succ ? 1 : 0);
        osi8_ub.SetValue(i, succ ? 1 : 0);
        ost_ub.SetValue(i, st_val);
        onu8_ub.SetValue(i, num_out ? 1 : 0);
        ounif_ub.SetValue(i, unif_out);
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    dma_store(g_osu8, osu8_ub, 0, B);
    dma_store(g_osi8, osi8_ub, 0, B);
    dma_store(g_ost, ost_ub, 0, B);
    dma_store(g_onu8, onu8_ub, 0, B);
    dma_store(g_ounif, ounif_ub, 0, B);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

    for (int32_t off = 0; off < NT_ELEM; off += T_BLK) {
        int32_t cnt = (NT_ELEM - off) < T_BLK ? (NT_ELEM - off) : T_BLK;
        dma_load(t_ub, g_tim, off, cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        dma_store(g_otim, t_ub, off, cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
#endif
}

extern "C" int64_t call_k13b_timeopt_status_copy_ac(
    uint32_t blockDim, void* stream,
    uint64_t val_i8_addr, uint64_t hi_addr, uint64_t lo_addr,
    uint64_t init_u8_addr, uint64_t ival_u8_addr, uint64_t num_u8_addr, uint64_t stat_u8_addr,
    uint64_t unif_addr, uint64_t timing_addr,
    uint64_t out_succ_u8_addr, uint64_t out_succ_i8_addr, uint64_t out_status_addr,
    uint64_t out_num_u8_addr, uint64_t out_unif_addr, uint64_t out_timing_addr,
    float hi_thr, float lo_thr, float inf_val,
    int32_t B, int32_t NT_ELEM
) {
    k13b_timeopt_status_copy_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(val_i8_addr), reinterpret_cast<GM_ADDR>(hi_addr),
        reinterpret_cast<GM_ADDR>(lo_addr), reinterpret_cast<GM_ADDR>(init_u8_addr),
        reinterpret_cast<GM_ADDR>(ival_u8_addr), reinterpret_cast<GM_ADDR>(num_u8_addr),
        reinterpret_cast<GM_ADDR>(stat_u8_addr), reinterpret_cast<GM_ADDR>(unif_addr),
        reinterpret_cast<GM_ADDR>(timing_addr), reinterpret_cast<GM_ADDR>(out_succ_u8_addr),
        reinterpret_cast<GM_ADDR>(out_succ_i8_addr), reinterpret_cast<GM_ADDR>(out_status_addr),
        reinterpret_cast<GM_ADDR>(out_num_u8_addr), reinterpret_cast<GM_ADDR>(out_unif_addr),
        reinterpret_cast<GM_ADDR>(out_timing_addr), hi_thr, lo_thr, inf_val, B, NT_ELEM
    );
    return 0;
}

// =============================================================================
// 7. K13c: Fused trajectory_validation_masks (950PR SIMT + fallback)
// =============================================================================
extern "C" __global__ __vector__ void k13c_val_masks_ac_kernel(
    GM_ADDR p0_addr, GM_ADDR p1_addr, GM_ADDR p2_addr, GM_ADDR p3_addr,
    GM_ADDR p4_addr, GM_ADDR p5_addr, GM_ADDR p6_addr, GM_ADDR p7_addr,
    GM_ADDR dyn_addr, GM_ADDR tppv_addr,
    GM_ADDR out_path_addr, GM_ADDR out_coll_addr, GM_ADDR out_dyn_addr,
    int32_t B,
    int32_t N0, int32_t N1, int32_t N2, int32_t N3, int32_t N4, int32_t N5, int32_t N6, int32_t N7,
    int32_t B0, int32_t B1, int32_t B2, int32_t B3, int32_t B4, int32_t B5, int32_t B6, int32_t B7,
    int32_t HAS_DYN, int32_t HAS_TPPV, int32_t N_TPPV
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k13c_val_masks_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(p0_addr), reinterpret_cast<__gm__ const float*>(p1_addr),
        reinterpret_cast<__gm__ const float*>(p2_addr), reinterpret_cast<__gm__ const float*>(p3_addr),
        reinterpret_cast<__gm__ const float*>(p4_addr), reinterpret_cast<__gm__ const float*>(p5_addr),
        reinterpret_cast<__gm__ const float*>(p6_addr), reinterpret_cast<__gm__ const float*>(p7_addr),
        reinterpret_cast<__gm__ const uint8_t*>(dyn_addr), reinterpret_cast<__gm__ const uint8_t*>(tppv_addr),
        reinterpret_cast<__gm__ uint8_t*>(out_path_addr), reinterpret_cast<__gm__ uint8_t*>(out_coll_addr),
        reinterpret_cast<__gm__ uint8_t*>(out_dyn_addr), B,
        N0, N1, N2, N3, N4, N5, N6, N7, B0, B1, B2, B3, B4, B5, B6, B7,
        HAS_DYN, HAS_TPPV, N_TPPV
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t BLK = 256;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::GlobalTensor<float> gp[8];
    gp[0].SetGlobalBuffer((__gm__ float*)p0_addr);
    gp[1].SetGlobalBuffer((__gm__ float*)p1_addr);
    gp[2].SetGlobalBuffer((__gm__ float*)p2_addr);
    gp[3].SetGlobalBuffer((__gm__ float*)p3_addr);
    gp[4].SetGlobalBuffer((__gm__ float*)p4_addr);
    gp[5].SetGlobalBuffer((__gm__ float*)p5_addr);
    gp[6].SetGlobalBuffer((__gm__ float*)p6_addr);
    gp[7].SetGlobalBuffer((__gm__ float*)p7_addr);

    AscendC::GlobalTensor<uint8_t> g_dyn, g_tppv, g_op, g_oc, g_od;
    g_dyn.SetGlobalBuffer((__gm__ uint8_t*)dyn_addr);
    g_tppv.SetGlobalBuffer((__gm__ uint8_t*)tppv_addr);
    g_op.SetGlobalBuffer((__gm__ uint8_t*)out_path_addr);
    g_oc.SetGlobalBuffer((__gm__ uint8_t*)out_coll_addr);
    g_od.SetGlobalBuffer((__gm__ uint8_t*)out_dyn_addr);

    int32_t Ns[8] = {N0, N1, N2, N3, N4, N5, N6, N7};
    int32_t Bs[8] = {B0, B1, B2, B3, B4, B5, B6, B7};

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_f, b_m, b_u8, b_out;
    pipe.InitBuffer(b_f, BLK * sizeof(float));
    pipe.InitBuffer(b_m, (BLK / 8) * sizeof(uint8_t));
    pipe.InitBuffer(b_u8, BLK * sizeof(uint8_t));
    pipe.InitBuffer(b_out, 96 * sizeof(uint8_t));
    auto f_ub = b_f.Get<float>();
    auto m_u64 = b_m.Get<uint64_t>();
    auto m_ub = b_m.Get<uint8_t>();
    auto u8_ub = b_u8.Get<uint8_t>(), out_ub = b_out.Get<uint8_t>();

    for (int32_t lane = bid; lane < B; lane += bnum) {
        uint8_t ok_coll = 1, ok_path = 1, ok_dyn = 1;
        if (HAS_DYN) {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            dma_load(u8_ub, g_dyn, lane, 1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            ok_dyn = (u8_ub.GetValue(0) != 0) ? 1 : 0;
        }

        for (int32_t k = 0; k < 8; ++k) {
            if (Bs[k] < 0) continue;
            int32_t nk = Ns[k];
            int32_t base = lane * nk;
            bool bad = false;
            for (int32_t off = 0; off < nk && !bad; off += BLK) {
                int32_t cnt = (nk - off) < BLK ? (nk - off) : BLK;
                AscendC::Duplicate(f_ub, 0.0f, BLK);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                dma_load(f_ub, gp[k], base + off, cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::CompareScalar(m_ub, f_ub, 0.0f, AscendC::CMPMODE::LE, BLK);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                uint64_t all_le = m_u64.GetValue(0) & m_u64.GetValue(1) & m_u64.GetValue(2) & m_u64.GetValue(3);
                if (all_le != ~0ULL) { bad = true; }
            }
            if (bad) {
                if (Bs[k] == 0) ok_coll = 0;
                else if (Bs[k] == 1) ok_path = 0;
                else ok_dyn = 0;
            }
        }

        if (HAS_TPPV && ok_path) {
            int32_t base = lane * N_TPPV;
            for (int32_t off = 0; off < N_TPPV && ok_path; off += BLK) {
                int32_t cnt = (N_TPPV - off) < BLK ? (N_TPPV - off) : BLK;
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
                dma_load(u8_ub, g_tppv, base + off, cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                for (int32_t i = 0; i < cnt; ++i) {
                    if (u8_ub.GetValue(i) == 0) { ok_path = 0; break; }
                }
            }
        }

        out_ub.SetValue(0, ok_path);
        out_ub.SetValue(32, ok_coll);
        out_ub.SetValue(64, ok_dyn);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_op, out_ub, lane, 1);
        dma_store(g_oc, out_ub[32], lane, 1);
        dma_store(g_od, out_ub[64], lane, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}

extern "C" int64_t call_k13c_val_masks_ac(
    uint32_t blockDim, void* stream,
    uint64_t p0_addr, uint64_t p1_addr, uint64_t p2_addr, uint64_t p3_addr,
    uint64_t p4_addr, uint64_t p5_addr, uint64_t p6_addr, uint64_t p7_addr,
    uint64_t dyn_addr, uint64_t tppv_addr,
    uint64_t out_path_addr, uint64_t out_coll_addr, uint64_t out_dyn_addr,
    int32_t B,
    int32_t N0, int32_t N1, int32_t N2, int32_t N3, int32_t N4, int32_t N5, int32_t N6, int32_t N7,
    int32_t B0, int32_t B1, int32_t B2, int32_t B3, int32_t B4, int32_t B5, int32_t B6, int32_t B7,
    int32_t HAS_DYN, int32_t HAS_TPPV, int32_t N_TPPV
) {
    k13c_val_masks_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(p0_addr), reinterpret_cast<GM_ADDR>(p1_addr),
        reinterpret_cast<GM_ADDR>(p2_addr), reinterpret_cast<GM_ADDR>(p3_addr),
        reinterpret_cast<GM_ADDR>(p4_addr), reinterpret_cast<GM_ADDR>(p5_addr),
        reinterpret_cast<GM_ADDR>(p6_addr), reinterpret_cast<GM_ADDR>(p7_addr),
        reinterpret_cast<GM_ADDR>(dyn_addr), reinterpret_cast<GM_ADDR>(tppv_addr),
        reinterpret_cast<GM_ADDR>(out_path_addr), reinterpret_cast<GM_ADDR>(out_coll_addr),
        reinterpret_cast<GM_ADDR>(out_dyn_addr), B,
        N0, N1, N2, N3, N4, N5, N6, N7, B0, B1, B2, B3, B4, B5, B6, B7,
        HAS_DYN, HAS_TPPV, N_TPPV
    );
    return 0;
}
