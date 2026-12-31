// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #4 lbfgs_kopt remaining inner/wave4 hot paths:
//   1. k4_lbfgs_chomp_ac_kernel   (K4 UB-resident 2D-DMA + WholeReduceSum + Axpy CHOMP L-BFGS)
//   2. k5b_cat_sum_bh_ac_kernel   (K5b vectorized 2048-chunk Add + WholeReduceSum cat_sum)
//   3. k14a_octree_prune_ac_kernel(K14a 950PR warp-parallel SIMT / UB-resident 32^3 octree prune)
// All GM accesses use MTE2/MTE3 DataCopyPad DMA (or coalesced 950PR SIMT loads).
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t MAX_M = 32;
constexpr int32_t MAX_MLS = 16;
constexpr int32_t MAX_K = 64;

__aicore__ inline bool is_fin_f32(float x) {
    return (x == x) && (x < 1.0e38f) && (x > -1.0e38f);
}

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

__aicore__ inline void dma_store_strided_f32(
    AscendC::GlobalTensor<float>& dst,
    AscendC::LocalTensor<float> src,
    int32_t elem_offset,
    uint16_t block_count,
    int32_t row_elems
) {
    uint32_t blen = static_cast<uint32_t>(row_elems * sizeof(float));
    AscendC::DataCopyExtParams ep{block_count, blen, 0, 0, 0};
    AscendC::DataCopyPad(dst[elem_offset], src, ep);
}

__aicore__ inline float vec_dot_exact(
    AscendC::LocalTensor<float>& a,
    AscendC::LocalTensor<float>& b,
    AscendC::LocalTensor<float>& prod,
    AscendC::LocalTensor<float>& res,
    int32_t D
) {
    AscendC::Mul(prod, a, b, D);
    if (D <= 64) {
        AscendC::WholeReduceSum<float>(res, prod, D, 1, 1, 1, 8);
    } else {
        for (int32_t off = 64; off < D; off += 64) {
            int32_t cnt = (D - off) < 64 ? (D - off) : 64;
            AscendC::Add(prod, prod, prod[off], cnt);
        }
        AscendC::WholeReduceSum<float>(res, prod, 64, 1, 1, 1, 8);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return res.GetValue(0);
}

__aicore__ inline void chomp_matmul_ub(
    AscendC::LocalTensor<float>& dst_flat,
    AscendC::LocalTensor<float>& src_flat,
    AscendC::LocalTensor<float>& mat_ub,
    AscendC::LocalTensor<float>& src_rows,
    AscendC::LocalTensor<float>& dst_rows,
    int32_t K,
    int32_t J,
    int32_t J_AL
) {
    // Pack K x J into 32B-aligned rows (K x J_AL) when J is not a multiple of 8
    const bool aligned = (J == J_AL);
    if (!aligned) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (int32_t kk = 0; kk < K; ++kk) {
            int32_t src_o = kk * J;
            int32_t dst_o = kk * J_AL;
            for (int32_t ji = 0; ji < J; ++ji) {
                src_rows.SetValue(dst_o + ji, src_flat.GetValue(src_o + ji));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
    auto in_rows = aligned ? src_flat : src_rows;
    auto out_rows = aligned ? dst_flat : dst_rows;
    for (int32_t ki = 0; ki < K; ++ki) {
        auto out_r = out_rows[ki * J_AL];
        AscendC::Duplicate(out_r, 0.0f, J_AL);
        int32_t m_off = ki * K;
        for (int32_t kk = 0; kk < K; ++kk) {
            float w = mat_ub.GetValue(m_off + kk);
            if (w != 0.0f) {
                AscendC::Axpy(out_r, in_rows[kk * J_AL], w, J);
            }
        }
    }
    if (!aligned) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (int32_t ki = 0; ki < K; ++ki) {
            int32_t src_o = ki * J_AL;
            int32_t dst_o = ki * J;
            for (int32_t ji = 0; ji < J; ++ji) {
                dst_flat.SetValue(dst_o + ji, dst_rows.GetValue(src_o + ji));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
    }
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void simt_k14a_octree_prune_vf(
    __gm__ const float* sph_xyz,
    __gm__ const float* radii,
    __gm__ const int32_t* smask,
    __gm__ const int32_t* vox,
    __gm__ int32_t* out_prune,
    int32_t B, int32_t H, int32_t S, int32_t USE_MASK
) {
    int32_t lane = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t bh = B * H;
    int32_t sn = S * bh;

    for (int32_t b = bid; b < B; b += bnum) {
        int32_t hit = 0;
        for (int32_t s = 0; s < S; ++s) {
            if (radii[s] < 0.0f) continue;
            int32_t smask_s = USE_MASK ? smask[s] : -1;
            int32_t base = s * bh + b * H;
            for (int32_t h = lane; h < H; h += 32) {
                float px = sph_xyz[0 * sn + base + h];
                float py = sph_xyz[1 * sn + base + h];
                float pz = sph_xyz[2 * sn + base + h];
                if (px >= -1.0f && px < 1.0f && py >= -1.0f && py < 1.0f && pz >= -1.0f && pz < 1.0f) {
                    int32_t ix = static_cast<int32_t>((px + 1.0f) * 16.0f);
                    int32_t iy = static_cast<int32_t>((py + 1.0f) * 16.0f);
                    int32_t iz = static_cast<int32_t>((pz + 1.0f) * 16.0f);
                    if (ix < 0) ix = 0; else if (ix > 31) ix = 31;
                    if (iy < 0) iy = 0; else if (iy > 31) iy = 31;
                    if (iz < 0) iz = 0; else if (iz > 31) iz = 31;
                    int32_t vidx = (ix << 10) + (iy << 5) + iz;
                    if ((vox[vidx] & smask_s) != 0) {
                        hit = 1;
                    }
                }
            }
            // Warp-wide OR reduction for instant early exit on hit
            hit |= AscendC::Simt::WarpShflXorSync(hit, 16, 32);
            hit |= AscendC::Simt::WarpShflXorSync(hit, 8, 32);
            hit |= AscendC::Simt::WarpShflXorSync(hit, 4, 32);
            hit |= AscendC::Simt::WarpShflXorSync(hit, 2, 32);
            hit |= AscendC::Simt::WarpShflXorSync(hit, 1, 32);
            if (hit != 0) break;
        }
        if (lane == 0) {
            out_prune[b] = hit;
        }
    }
}
#endif

} // namespace

// =============================================================================
// 1. K4: 1-Kernel CHOMP-Metric L-BFGS
//    UB-Resident 2D-Strided History + WholeReduceSum + Axpy CHOMP Matmul + Batched Store
// =============================================================================
extern "C" __global__ __aicore__ void k4_lbfgs_chomp_ac_kernel(
    GM_ADDR q_addr, GM_ADDR grad_addr,
    GM_ADDR x0_addr, GM_ADDR g0_addr,
    GM_ADDR s_addr, GM_ADDR y_addr, GM_ADDR rho_addr,
    GM_ADDR head_addr, GM_ADDR count_addr,
    GM_ADDR curv_addr, GM_ADDR ls_stat_addr,
    GM_ADDR k_inv_addr, GM_ADDR k_sm_addr,
    GM_ADDR dir_addr, GM_ADDR scales_addr, GM_ADDR beta_addr, GM_ADDR step_max_addr,
    GM_ADDR cand_addr,
    float eps,
    int32_t B, int32_t M, int32_t K, int32_t J,
    int32_t M_LS, int32_t SCALE_STEP, int32_t GEOMETRIC, int32_t SCALAR_LIMIT
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D = K * J;
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;
    int32_t J_AL = ((J + 7) / 8) * 8;
    if (J_AL < 8) J_AL = 8;
    int32_t M_AL = ((M + 7) / 8) * 8;
    if (M_AL < 8) M_AL = 8;
    int32_t KK_AL = ((K * K + 7) / 8) * 8;
    if (KK_AL < 8) KK_AL = 8;
    int32_t MLS_AL = ((M_LS + 7) / 8) * 8;
    if (MLS_AL < 8) MLS_AL = 8;
    int32_t CAND_BLK = M_LS < 8 ? M_LS : 8;
    int32_t K_JAL = K * J_AL;

    AscendC::GlobalTensor<float> g_q, g_grad, g_x0, g_g0, g_s, g_y, g_rho;
    AscendC::GlobalTensor<float> g_kinv, g_ksm, g_dir, g_sc, g_beta, g_smax, g_cand;
    AscendC::GlobalTensor<int32_t> g_head, g_count, g_curv, g_lsstat;

    g_q.SetGlobalBuffer((__gm__ float*)q_addr);
    g_grad.SetGlobalBuffer((__gm__ float*)grad_addr);
    g_x0.SetGlobalBuffer((__gm__ float*)x0_addr);
    g_g0.SetGlobalBuffer((__gm__ float*)g0_addr);
    g_s.SetGlobalBuffer((__gm__ float*)s_addr);
    g_y.SetGlobalBuffer((__gm__ float*)y_addr);
    g_rho.SetGlobalBuffer((__gm__ float*)rho_addr);
    g_head.SetGlobalBuffer((__gm__ int32_t*)head_addr);
    g_count.SetGlobalBuffer((__gm__ int32_t*)count_addr);
    g_curv.SetGlobalBuffer((__gm__ int32_t*)curv_addr);
    g_lsstat.SetGlobalBuffer((__gm__ int32_t*)ls_stat_addr);
    g_kinv.SetGlobalBuffer((__gm__ float*)k_inv_addr);
    g_ksm.SetGlobalBuffer((__gm__ float*)k_sm_addr);
    g_dir.SetGlobalBuffer((__gm__ float*)dir_addr);
    g_sc.SetGlobalBuffer((__gm__ float*)scales_addr);
    g_beta.SetGlobalBuffer((__gm__ float*)beta_addr);
    g_smax.SetGlobalBuffer((__gm__ float*)step_max_addr);
    g_cand.SetGlobalBuffer((__gm__ float*)cand_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_q, b_g, b_x0, b_g0, b_s0, b_y0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sall, b_yall, b_rhoall;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_r, b_rp, b_srows, b_drows, b_dir, b_tmp, b_red;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_kinv, b_ksm, b_smax, b_sc, b_cand, b_f, b_i, b_iout;
    pipe.InitBuffer(b_q, D_AL * sizeof(float));
    pipe.InitBuffer(b_g, D_AL * sizeof(float));
    pipe.InitBuffer(b_x0, D_AL * sizeof(float));
    pipe.InitBuffer(b_g0, D_AL * sizeof(float));
    pipe.InitBuffer(b_s0, D_AL * sizeof(float));
    pipe.InitBuffer(b_y0, D_AL * sizeof(float));
    pipe.InitBuffer(b_sall, M * D_AL * sizeof(float));
    pipe.InitBuffer(b_yall, M * D_AL * sizeof(float));
    pipe.InitBuffer(b_rhoall, M * 8 * sizeof(float));
    pipe.InitBuffer(b_r, D_AL * sizeof(float));
    pipe.InitBuffer(b_rp, D_AL * sizeof(float));
    pipe.InitBuffer(b_srows, K_JAL * sizeof(float));
    pipe.InitBuffer(b_drows, K_JAL * sizeof(float));
    pipe.InitBuffer(b_dir, D_AL * sizeof(float));
    pipe.InitBuffer(b_tmp, D_AL * sizeof(float));
    pipe.InitBuffer(b_red, 8 * sizeof(float));
    pipe.InitBuffer(b_kinv, KK_AL * sizeof(float));
    pipe.InitBuffer(b_ksm, KK_AL * sizeof(float));
    pipe.InitBuffer(b_smax, D_AL * sizeof(float));
    pipe.InitBuffer(b_sc, MLS_AL * sizeof(float));
    pipe.InitBuffer(b_cand, CAND_BLK * D_AL * sizeof(float));
    pipe.InitBuffer(b_f, 16 * sizeof(float));
    pipe.InitBuffer(b_i, 32 * sizeof(int32_t));
    pipe.InitBuffer(b_iout, 16 * sizeof(int32_t));

    auto q_ub = b_q.Get<float>(), g_ub = b_g.Get<float>(), x0_ub = b_x0.Get<float>(), g0_ub = b_g0.Get<float>();
    auto s0_ub = b_s0.Get<float>(), y0_ub = b_y0.Get<float>();
    auto sall_ub = b_sall.Get<float>(), yall_ub = b_yall.Get<float>(), rhoall_ub = b_rhoall.Get<float>();
    auto r_ub = b_r.Get<float>(), rp_ub = b_rp.Get<float>();
    auto srows_ub = b_srows.Get<float>(), drows_ub = b_drows.Get<float>();
    auto dir_ub = b_dir.Get<float>(), tmp_ub = b_tmp.Get<float>(), red_ub = b_red.Get<float>();
    auto kinv_ub = b_kinv.Get<float>(), ksm_ub = b_ksm.Get<float>(), smax_ub = b_smax.Get<float>();
    auto sc_ub = b_sc.Get<float>(), cand_ub = b_cand.Get<float>(), f_ub = b_f.Get<float>();
    auto i_ub = b_i.Get<int32_t>(), iout_ub = b_iout.Get<int32_t>();

    dma_load(kinv_ub, g_kinv, 0, K * K);
    if (GEOMETRIC) dma_load(ksm_ub, g_ksm, 0, K * K);
    dma_load(sc_ub, g_sc, 0, M_LS);
    if (SCALE_STEP) dma_load(smax_ub, g_smax, 0, SCALAR_LIMIT ? 1 : D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    float scales_loc[MAX_MLS];
    for (int32_t j = 0; j < M_LS; ++j) scales_loc[j] = sc_ub.GetValue(j);
    float smax_scalar = (SCALE_STEP && SCALAR_LIMIT) ? smax_ub.GetValue(0) : 1.0f;
    float alpha_loc[MAX_M];
    float rho_loc[MAX_M];

    for (int32_t b = bid; b < B; b += bnum) {
        int32_t bd = b * D;
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        // Wave 0: single MTE2 burst for all scalar control state + q/grad/x0/g0
        dma_load(q_ub, g_q, bd, D);
        dma_load(g_ub, g_grad, bd, D);
        dma_load(x0_ub, g_x0, bd, D);
        dma_load(g0_ub, g_g0, bd, D);
        dma_load(f_ub, g_beta, b, 1);
        dma_load(i_ub, g_lsstat, b, 1);
        dma_load(i_ub[8], g_head, b, 1);
        dma_load(i_ub[16], g_count, b, 1);
        dma_load(i_ub[24], g_curv, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t ls_stat = i_ub.GetValue(0);
        int32_t head = i_ub.GetValue(8);
        int32_t count = i_ub.GetValue(16);
        int32_t curv = i_ub.GetValue(24);
        float bv = f_ub.GetValue(0);
        bool backtrack = (ls_stat == 5);

        if (backtrack) {
            dma_load(dir_ub, g_dir, bd, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
        } else {
            // Overlap 2D-strided history prefetch with s0/y0/sy math using split Event 1!
            int32_t hist_n = (count < M) ? count : M;
            if (hist_n > 0) {
                int32_t gap_sy = (B - 1) * D;
                int32_t gap_rho = B - 1;
                dma_load_strided_f32(sall_ub, g_s, bd, static_cast<uint16_t>(hist_n), D, gap_sy);
                dma_load_strided_f32(yall_ub, g_y, bd, static_cast<uint16_t>(hist_n), D, gap_sy);
                dma_load_strided_f32(rhoall_ub, g_rho, b, static_cast<uint16_t>(hist_n), 1, gap_rho);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Sub(s0_ub, q_ub, x0_ub, D);
            AscendC::Sub(y0_ub, g_ub, g0_ub, D);
            float sy = vec_dot_exact(s0_ub, y0_ub, tmp_ub, red_ub, D);
            bool sy_ok = (sy > 0.0f) && is_fin_f32(sy);
            float recip = sy_ok ? (1.0f / sy) : 0.0f;
            bool commit = (curv != 0) && sy_ok && (recip > 0.0f) && is_fin_f32(recip);

            int32_t slot = (head >= 0 && head < M) ? head : 0;
            int32_t c_inc = commit ? 1 : 0;
            int32_t new_head = (head + c_inc) % M;
            int32_t new_count = (count + c_inc) < M ? (count + c_inc) : M;

            // Fire all state updates asynchronously in ONE MTE3 burst
            f_ub.SetValue(8, recip);
            iout_ub.SetValue(0, new_head);
            iout_ub.SetValue(8, new_count);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            if (commit) {
                int32_t slot_off = (slot * B + b) * D;
                dma_store(g_s, s0_ub, slot_off, D);
                dma_store(g_y, y0_ub, slot_off, D);
                dma_store(g_rho, f_ub[8], slot * B + b, 1);
            }
            dma_store(g_x0, q_ub, bd, D);
            dma_store(g_g0, g_ub, bd, D);
            dma_store(g_head, iout_ub, b, 1);
            dma_store(g_count, iout_ub[8], b, 1);

            if (hist_n > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
                for (int32_t m_i = 0; m_i < hist_n; ++m_i) {
                    rho_loc[m_i] = rhoall_ub.GetValue(m_i * 8);
                }
            }
            if (commit) {
                AscendC::Adds(sall_ub[slot * D_AL], s0_ub, 0.0f, D);
                AscendC::Adds(yall_ub[slot * D_AL], y0_ub, 0.0f, D);
                rho_loc[slot] = recip;
            }

            AscendC::Adds(r_ub, g_ub, 0.0f, D);
            bool active0 = (new_count > 0);
            int32_t l0 = (new_head - 1 + M) % M;
            float rho0 = active0 ? rho_loc[l0] : 0.0f;

            // Pass 1: UB-resident two-loop (zero GM stalls!)
            for (int32_t k = 0; k < new_count; ++k) {
                int32_t logical = (new_head - 1 - k + M) % M;
                auto sk = sall_ub[logical * D_AL];
                auto yk = yall_ub[logical * D_AL];
                float rk = rho_loc[logical];
                float ak = rk * vec_dot_exact(sk, r_ub, tmp_ub, red_ub, D);
                alpha_loc[k] = ak;
                AscendC::Axpy(r_ub, yk, -ak, D);
            }

            // Vectorized in-UB CHOMP metric preconditioning: r_prec = K_inv @ r
            chomp_matmul_ub(rp_ub, r_ub, kinv_ub, srows_ub, drows_ub, K, J, J_AL);

            float gamma_raw = -1.0f;
            if (active0) {
                auto s0_cur = sall_ub[l0 * D_AL];
                auto y0_cur = yall_ub[l0 * D_AL];
                chomp_matmul_ub(tmp_ub, y0_cur, kinv_ub, srows_ub, drows_ub, K, J, J_AL);
                float yKy = vec_dot_exact(y0_cur, tmp_ub, r_ub, red_ub, D);
                if (GEOMETRIC) {
                    chomp_matmul_ub(tmp_ub, s0_cur, ksm_ub, srows_ub, drows_ub, K, J, J_AL);
                    float sKs = vec_dot_exact(s0_cur, tmp_ub, r_ub, red_ub, D);
                    float ratio = (yKy > 0.0f) ? (sKs / yKy) : -1.0f;
                    gamma_raw = (ratio > 0.0f) ? __sqrtf(ratio) : -1.0f;
                } else {
                    float denom = rho0 * yKy;
                    gamma_raw = (denom > 0.0f) ? (1.0f / denom) : -1.0f;
                }
            }
            bool g_ok = active0 && is_fin_f32(gamma_raw) && (gamma_raw > 0.0f);
            float gamma = g_ok ? gamma_raw : eps;

            AscendC::Muls(r_ub, rp_ub, gamma, D);

            // Pass 2: UB-resident two-loop (zero GM stalls!)
            for (int32_t k = new_count - 1; k >= 0; --k) {
                int32_t logical = (new_head - 1 - k + M) % M;
                auto sk = sall_ub[logical * D_AL];
                auto yk = yall_ub[logical * D_AL];
                float rk = rho_loc[logical];
                float corr = alpha_loc[k] - rk * vec_dot_exact(yk, r_ub, tmp_ub, red_ub, D);
                AscendC::Axpy(r_ub, sk, corr, D);
            }

            if (SCALE_STEP) {
                AscendC::Abs(tmp_ub, r_ub, D);
                if (SCALAR_LIMIT) {
                    AscendC::Muls(tmp_ub, tmp_ub, 1.0f / smax_scalar, D);
                } else {
                    AscendC::Div(tmp_ub, tmp_ub, smax_ub, D);
                }
                if (D <= 64) {
                    AscendC::WholeReduceMax<float>(red_ub, tmp_ub, D, 1, 1, 1, 8);
                } else {
                    for (int32_t off = 64; off < D; off += 64) {
                        int32_t cnt = (D - off) < 64 ? (D - off) : 64;
                        AscendC::Max(tmp_ub, tmp_ub, tmp_ub[off], cnt);
                    }
                    AscendC::WholeReduceMax<float>(red_ub, tmp_ub, 64, 1, 1, 1, 8);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                float max_r = red_ub.GetValue(0);
                if (!(max_r > 1.0f)) max_r = 1.0f;
                AscendC::Muls(r_ub, r_ub, 1.0f / max_r, D);
            }

            AscendC::Muls(dir_ub, r_ub, -1.0f, D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store(g_dir, dir_ub, bd, D);
        }

        // Batched MTE3 candidate generation (up to 8 candidates per burst)
        for (int32_t j0 = 0; j0 < M_LS; j0 += CAND_BLK) {
            int32_t jn = (M_LS - j0) < CAND_BLK ? (M_LS - j0) : CAND_BLK;
            if (j0 > 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            }
            for (int32_t k = 0; k < jn; ++k) {
                float alpha_j = bv * scales_loc[j0 + k];
                auto dst_j = cand_ub[k * D_AL];
                AscendC::Adds(dst_j, q_ub, 0.0f, D);
                AscendC::Axpy(dst_j, dir_ub, alpha_j, D);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store_strided_f32(g_cand, cand_ub, (b * M_LS + j0) * D, static_cast<uint16_t>(jn), D);
        }
    }
}

extern "C" int64_t call_k4_lbfgs_chomp_ac(
    uint32_t blockDim, void* stream,
    uint64_t q_addr, uint64_t grad_addr,
    uint64_t x0_addr, uint64_t g0_addr,
    uint64_t s_addr, uint64_t y_addr, uint64_t rho_addr,
    uint64_t head_addr, uint64_t count_addr,
    uint64_t curv_addr, uint64_t ls_stat_addr,
    uint64_t k_inv_addr, uint64_t k_sm_addr,
    uint64_t dir_addr, uint64_t scales_addr, uint64_t beta_addr, uint64_t step_max_addr,
    uint64_t cand_addr,
    float eps,
    int32_t B, int32_t M, int32_t K, int32_t J,
    int32_t M_LS, int32_t SCALE_STEP, int32_t GEOMETRIC, int32_t SCALAR_LIMIT
) {
    k4_lbfgs_chomp_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(q_addr), reinterpret_cast<GM_ADDR>(grad_addr),
        reinterpret_cast<GM_ADDR>(x0_addr), reinterpret_cast<GM_ADDR>(g0_addr),
        reinterpret_cast<GM_ADDR>(s_addr), reinterpret_cast<GM_ADDR>(y_addr),
        reinterpret_cast<GM_ADDR>(rho_addr), reinterpret_cast<GM_ADDR>(head_addr),
        reinterpret_cast<GM_ADDR>(count_addr), reinterpret_cast<GM_ADDR>(curv_addr),
        reinterpret_cast<GM_ADDR>(ls_stat_addr), reinterpret_cast<GM_ADDR>(k_inv_addr),
        reinterpret_cast<GM_ADDR>(k_sm_addr), reinterpret_cast<GM_ADDR>(dir_addr),
        reinterpret_cast<GM_ADDR>(scales_addr), reinterpret_cast<GM_ADDR>(beta_addr),
        reinterpret_cast<GM_ADDR>(step_max_addr), reinterpret_cast<GM_ADDR>(cand_addr),
        eps, B, M, K, J, M_LS, SCALE_STEP, GEOMETRIC, SCALAR_LIMIT
    );
    return 0;
}

// =============================================================================
// 2. K5b: Fused cat_sum over up to 6 tensors [B, N_i] -> [B]
//    Vectorized 2048-float chunk Add + 1-Op WholeReduceSum (zero scalar loop!)
// =============================================================================
extern "C" __global__ __aicore__ void k5b_cat_sum_bh_ac_kernel(
    GM_ADDR p0_addr, GM_ADDR p1_addr, GM_ADDR p2_addr,
    GM_ADDR p3_addr, GM_ADDR p4_addr, GM_ADDR p5_addr,
    GM_ADDR out_addr,
    int32_t B, int32_t NT,
    int32_t n0, int32_t n1, int32_t n2, int32_t n3, int32_t n4, int32_t n5
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t CHUNK = 2048;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::GlobalTensor<float> gs[6], g_out;
    gs[0].SetGlobalBuffer((__gm__ float*)p0_addr);
    gs[1].SetGlobalBuffer((__gm__ float*)p1_addr);
    gs[2].SetGlobalBuffer((__gm__ float*)p2_addr);
    gs[3].SetGlobalBuffer((__gm__ float*)p3_addr);
    gs[4].SetGlobalBuffer((__gm__ float*)p4_addr);
    gs[5].SetGlobalBuffer((__gm__ float*)p5_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_addr);
    int32_t ns[6] = {n0, n1, n2, n3, n4, n5};

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_buf, b_acc, b_f;
    pipe.InitBuffer(b_buf, CHUNK * sizeof(float));
    pipe.InitBuffer(b_acc, 64 * sizeof(float));
    pipe.InitBuffer(b_f, 8 * sizeof(float));
    auto buf_ub = b_buf.Get<float>(), acc_ub = b_acc.Get<float>(), f_ub = b_f.Get<float>();

    for (int32_t b = bid; b < B; b += bnum) {
        AscendC::Duplicate(acc_ub, 0.0f, 64);
        for (int32_t t = 0; t < NT; ++t) {
            int32_t nt = ns[t];
            int32_t base = b * nt;
            for (int32_t off = 0; off < nt; off += CHUNK) {
                int32_t cnt = (nt - off) < CHUNK ? (nt - off) : CHUNK;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                dma_load(buf_ub, gs[t], base + off, cnt);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                for (int32_t o = 0; o < cnt; o += 64) {
                    int32_t c = (cnt - o) < 64 ? (cnt - o) : 64;
                    AscendC::Add(acc_ub, acc_ub, buf_ub[o], c);
                }
            }
        }
        AscendC::WholeReduceSum<float>(f_ub, acc_ub, 64, 1, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_out, f_ub, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

extern "C" int64_t call_k5b_cat_sum_bh_ac(
    uint32_t blockDim, void* stream,
    uint64_t p0_addr, uint64_t p1_addr, uint64_t p2_addr,
    uint64_t p3_addr, uint64_t p4_addr, uint64_t p5_addr,
    uint64_t out_addr,
    int32_t B, int32_t NT,
    int32_t n0, int32_t n1, int32_t n2, int32_t n3, int32_t n4, int32_t n5
) {
    k5b_cat_sum_bh_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(p0_addr), reinterpret_cast<GM_ADDR>(p1_addr),
        reinterpret_cast<GM_ADDR>(p2_addr), reinterpret_cast<GM_ADDR>(p3_addr),
        reinterpret_cast<GM_ADDR>(p4_addr), reinterpret_cast<GM_ADDR>(p5_addr),
        reinterpret_cast<GM_ADDR>(out_addr), B, NT, n0, n1, n2, n3, n4, n5
    );
    return 0;
}

// =============================================================================
// 3. K14a: Packed 32^3 Bitmask Octree Pre-Pruner (exact=True)
//    950PR Warp-Parallel SIMT (32 horizon lanes + WarpShflXorSync early exit)
//    with UB-Resident 128 KiB Voxel Grid fallback on non-3510 targets
// =============================================================================
extern "C" __global__ __vector__ void k14a_octree_prune_ac_kernel(
    GM_ADDR sph_xyz_addr,      // [3, S, B*H]
    GM_ADDR radii_addr,        // [S]
    GM_ADDR smask_addr,        // [S] int32
    GM_ADDR full_layer32_addr, // [32768] int32
    GM_ADDR out_prune_addr,    // [B] int32
    int32_t B, int32_t H, int32_t S, int32_t USE_MASK
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k14a_octree_prune_vf>(
        AscendC::Simt::Dim3{32, 1, 1},
        reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
        reinterpret_cast<__gm__ const float*>(radii_addr),
        reinterpret_cast<__gm__ const int32_t*>(smask_addr),
        reinterpret_cast<__gm__ const int32_t*>(full_layer32_addr),
        reinterpret_cast<__gm__ int32_t*>(out_prune_addr),
        B, H, S, USE_MASK
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t bh = B * H;
    int32_t sn = S * bh;
    int32_t H_AL = ((H + 7) / 8) * 8;
    if (H_AL < 8) H_AL = 8;
    int32_t S_AL = ((S + 7) / 8) * 8;
    if (S_AL < 8) S_AL = 8;

    AscendC::GlobalTensor<float> g_sph, g_rad;
    AscendC::GlobalTensor<int32_t> g_sm, g_vox, g_out;
    g_sph.SetGlobalBuffer((__gm__ float*)sph_xyz_addr);
    g_rad.SetGlobalBuffer((__gm__ float*)radii_addr);
    g_sm.SetGlobalBuffer((__gm__ int32_t*)smask_addr);
    g_vox.SetGlobalBuffer((__gm__ int32_t*)full_layer32_addr);
    g_out.SetGlobalBuffer((__gm__ int32_t*)out_prune_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_vox, b_rad, b_sm, b_px, b_py, b_pz, b_i;
    pipe.InitBuffer(b_vox, 32768 * sizeof(int32_t));
    pipe.InitBuffer(b_rad, S_AL * sizeof(float));
    pipe.InitBuffer(b_sm, S_AL * sizeof(int32_t));
    pipe.InitBuffer(b_px, H_AL * sizeof(float));
    pipe.InitBuffer(b_py, H_AL * sizeof(float));
    pipe.InitBuffer(b_pz, H_AL * sizeof(float));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));

    auto vox_ub = b_vox.Get<int32_t>();
    auto rad_ub = b_rad.Get<float>();
    auto sm_ub = b_sm.Get<int32_t>();
    auto px_ub = b_px.Get<float>(), py_ub = b_py.Get<float>(), pz_ub = b_pz.Get<float>();
    auto i_ub = b_i.Get<int32_t>();

    dma_load(vox_ub, g_vox, 0, 32768);
    dma_load(rad_ub, g_rad, 0, S);
    if (USE_MASK) dma_load(sm_ub, g_sm, 0, S);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    for (int32_t b = bid; b < B; b += bnum) {
        int32_t hit = 0;
        for (int32_t s = 0; s < S && !hit; ++s) {
            if (rad_ub.GetValue(s) < 0.0f) continue;
            int32_t smask_s = USE_MASK ? sm_ub.GetValue(s) : -1;
            int32_t off = s * bh + b * H;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            dma_load(px_ub, g_sph, 0 * sn + off, H);
            dma_load(py_ub, g_sph, 1 * sn + off, H);
            dma_load(pz_ub, g_sph, 2 * sn + off, H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

            for (int32_t h = 0; h < H; ++h) {
                float px = px_ub.GetValue(h), py = py_ub.GetValue(h), pz = pz_ub.GetValue(h);
                if (px >= -1.0f && px < 1.0f && py >= -1.0f && py < 1.0f && pz >= -1.0f && pz < 1.0f) {
                    int32_t ix = static_cast<int32_t>((px + 1.0f) * 16.0f);
                    int32_t iy = static_cast<int32_t>((py + 1.0f) * 16.0f);
                    int32_t iz = static_cast<int32_t>((pz + 1.0f) * 16.0f);
                    if (ix < 0) ix = 0; else if (ix > 31) ix = 31;
                    if (iy < 0) iy = 0; else if (iy > 31) iy = 31;
                    if (iz < 0) iz = 0; else if (iz > 31) iz = 31;
                    int32_t vidx = (ix << 10) + (iy << 5) + iz;
                    if ((vox_ub.GetValue(vidx) & smask_s) != 0) {
                        hit = 1;
                        break;
                    }
                }
            }
        }
        i_ub.SetValue(0, hit);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_out, i_ub, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}

extern "C" int64_t call_k14a_octree_prune_ac(
    uint32_t blockDim, void* stream,
    uint64_t sph_xyz_addr, uint64_t radii_addr, uint64_t smask_addr,
    uint64_t full_layer32_addr, uint64_t out_prune_addr,
    int32_t B, int32_t H, int32_t S, int32_t USE_MASK
) {
    k14a_octree_prune_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_xyz_addr), reinterpret_cast<GM_ADDR>(radii_addr),
        reinterpret_cast<GM_ADDR>(smask_addr), reinterpret_cast<GM_ADDR>(full_layer32_addr),
        reinterpret_cast<GM_ADDR>(out_prune_addr), B, H, S, USE_MASK
    );
    return 0;
}
