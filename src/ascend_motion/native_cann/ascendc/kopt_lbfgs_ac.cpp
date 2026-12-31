// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #4/#5 L-BFGS inner optimization:
//   1. lbfgs_fused1_dyn_ac_kernel: UB-resident 2D-strided DMA + WholeReduceSum L-BFGS (OPT 15)
//   2. k5c_wolfe_update_best_ac_kernel: Fused Wolfe line search + update_best (K5c)
//
// All GM reads/writes use MTE2/MTE3 DataCopyPad DMA (zero unaligned scalar GM writes
// across AI cores, preventing AI Core scalar D-cache false sharing).
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t MAX_D = 512;
constexpr int32_t MAX_M = 32;
constexpr int32_t MAX_MLS = 16;

__aicore__ inline bool is_fin_f32(float x) {
    return (x == x) && (x < 1.0e38f) && (x > -1.0e38f);
}

__aicore__ inline float abs_f32(float x) {
    return x >= 0.0f ? x : -x;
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

// Exact-D dot product using single-instruction WholeReduceSum (zero tail padding needed!)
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

} // namespace

// =============================================================================
// 1. Dynamic L-BFGS Fused1 Two-Loop + Candidate Generation (OPT 15)
//    UB-Resident 2D-Strided MTE2 DMA + Split-Event Overlap + 1-Op WholeReduceSum
// =============================================================================
extern "C" __global__ __aicore__ void lbfgs_fused1_dyn_ac_kernel(
    GM_ADDR q_addr,
    GM_ADDR grad_addr,
    GM_ADDR x0_addr,
    GM_ADDR g0_addr,
    GM_ADDR s_addr,
    GM_ADDR y_addr,
    GM_ADDR rho_addr,
    GM_ADDR head_addr,
    GM_ADDR count_addr,
    GM_ADDR curv_addr,
    GM_ADDR ls_stat_addr,
    GM_ADDR dir_addr,
    GM_ADDR scales_addr,
    GM_ADDR beta_addr,
    GM_ADDR step_max_addr,
    GM_ADDR cand_addr,
    float eps,
    int32_t B,
    int32_t M,
    int32_t D,
    int32_t M_LS,
    int32_t SCALE_STEP,
    int32_t GEOMETRIC
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;
    int32_t MLS_AL = ((M_LS + 7) / 8) * 8;
    if (MLS_AL < 8) MLS_AL = 8;
    int32_t M_AL = ((M + 7) / 8) * 8;
    if (M_AL < 8) M_AL = 8;

    AscendC::GlobalTensor<float> g_q, g_grad, g_x0, g_g0, g_s, g_y, g_rho;
    AscendC::GlobalTensor<float> g_dir, g_scales, g_beta, g_smax, g_cand;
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
    g_dir.SetGlobalBuffer((__gm__ float*)dir_addr);
    g_scales.SetGlobalBuffer((__gm__ float*)scales_addr);
    g_beta.SetGlobalBuffer((__gm__ float*)beta_addr);
    g_smax.SetGlobalBuffer((__gm__ float*)step_max_addr);
    g_cand.SetGlobalBuffer((__gm__ float*)cand_addr);

    bool ub_hist = (M * D_AL * 2 * static_cast<int32_t>(sizeof(float))) <= (168 * 1024);
    int32_t hist_slots = ub_hist ? M : 1;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_q, b_g, b_x0, b_g0, b_s0, b_y0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sall, b_yall, b_rhoall;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_r, b_dir, b_tmp, b_smax, b_sc, b_cand;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_res, b_beta, b_rhoout, b_i_ls, b_i_hd, b_i_cnt, b_i_curv, b_i_hdout, b_i_cntout;

    pipe.InitBuffer(b_q, D_AL * sizeof(float));
    pipe.InitBuffer(b_g, D_AL * sizeof(float));
    pipe.InitBuffer(b_x0, D_AL * sizeof(float));
    pipe.InitBuffer(b_g0, D_AL * sizeof(float));
    pipe.InitBuffer(b_s0, D_AL * sizeof(float));
    pipe.InitBuffer(b_y0, D_AL * sizeof(float));
    pipe.InitBuffer(b_sall, hist_slots * D_AL * sizeof(float));
    pipe.InitBuffer(b_yall, hist_slots * D_AL * sizeof(float));
    pipe.InitBuffer(b_rhoall, M_AL * 8 * sizeof(float));
    pipe.InitBuffer(b_r, D_AL * sizeof(float));
    pipe.InitBuffer(b_dir, D_AL * sizeof(float));
    pipe.InitBuffer(b_tmp, D_AL * sizeof(float));
    pipe.InitBuffer(b_smax, D_AL * sizeof(float));
    pipe.InitBuffer(b_sc, MLS_AL * sizeof(float));
    pipe.InitBuffer(b_cand, M_LS * D_AL * sizeof(float));
    pipe.InitBuffer(b_res, 16 * sizeof(float));
    pipe.InitBuffer(b_beta, 8 * sizeof(float));
    pipe.InitBuffer(b_rhoout, 8 * sizeof(float));
    pipe.InitBuffer(b_i_ls, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_i_hd, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_i_cnt, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_i_curv, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_i_hdout, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_i_cntout, 8 * sizeof(int32_t));

    auto q_ub = b_q.Get<float>();
    auto g_ub = b_g.Get<float>();
    auto x0_ub = b_x0.Get<float>();
    auto g0_ub = b_g0.Get<float>();
    auto s0_ub = b_s0.Get<float>();
    auto y0_ub = b_y0.Get<float>();
    auto sall_ub = b_sall.Get<float>();
    auto yall_ub = b_yall.Get<float>();
    auto rhoall_ub = b_rhoall.Get<float>();
    auto r_ub = b_r.Get<float>();
    auto dir_ub = b_dir.Get<float>();
    auto tmp_ub = b_tmp.Get<float>();
    auto smax_ub = b_smax.Get<float>();
    auto sc_ub = b_sc.Get<float>();
    auto cand_ub = b_cand.Get<float>();
    auto res_ub = b_res.Get<float>();
    auto beta_ub = b_beta.Get<float>();
    auto rhoout_ub = b_rhoout.Get<float>();
    auto i_ls_ub = b_i_ls.Get<int32_t>();
    auto i_hd_ub = b_i_hd.Get<int32_t>();
    auto i_cnt_ub = b_i_cnt.Get<int32_t>();
    auto i_curv_ub = b_i_curv.Get<int32_t>();
    auto i_hdout_ub = b_i_hdout.Get<int32_t>();
    auto i_cntout_ub = b_i_cntout.Get<int32_t>();

    // Issue static table loads (scales + step_max) immediately — zero upfront Duplicate/barriers!
    dma_load(sc_ub, g_scales, 0, M_LS);
    if (SCALE_STEP) {
        dma_load(smax_ub, g_smax, 0, D);
    }

    float scales_loc[MAX_MLS];
    float alpha_loc[MAX_M];
    float rho_loc[MAX_M];
    bool scales_loaded = false;

    for (int32_t b = bid; b < B; b += bnum) {
        int32_t bd = b * D;
        // Wave 0: fire ALL current-step inputs + scalars together in ONE MTE2 burst!
        dma_load(q_ub, g_q, bd, D);
        dma_load(g_ub, g_grad, bd, D);
        dma_load(x0_ub, g_x0, bd, D);
        dma_load(g0_ub, g_g0, bd, D);
        dma_load(i_ls_ub, g_lsstat, b, 1);
        dma_load(beta_ub, g_beta, b, 1);
        dma_load(i_hd_ub, g_head, b, 1);
        dma_load(i_cnt_ub, g_count, b, 1);
        dma_load(i_curv_ub, g_curv, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        if (!scales_loaded) {
            for (int32_t j = 0; j < M_LS; ++j) scales_loc[j] = sc_ub.GetValue(j);
            scales_loaded = true;
        }
        int32_t ls_stat = i_ls_ub.GetValue(0);
        float bv = beta_ub.GetValue(0);
        bool backtrack = (ls_stat == 5);

        if (backtrack) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            dma_load(dir_ub, g_dir, bd, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        } else {
            int32_t head = i_hd_ub.GetValue(0);
            int32_t count = i_cnt_ub.GetValue(0);
            int32_t curv = i_curv_ub.GetValue(0);

            // Wave 1 (ASYNC): immediately launch 2D-strided history DMA while Vector computes s0/y0/sy/k=0/gamma!
            int32_t preload_start = 0;
            int32_t preload_cnt = 0;
            if (ub_hist && count > 0) {
                if (head >= count) {
                    preload_start = head - count;
                    preload_cnt = count;
                } else {
                    preload_start = 0;
                    preload_cnt = M;
                }
                int32_t base_off = (preload_start * B + b) * D;
                dma_load_strided_f32(
                    sall_ub, g_s, base_off, static_cast<uint16_t>(preload_cnt),
                    D, (B - 1) * D
                );
                dma_load_strided_f32(
                    yall_ub, g_y, base_off, static_cast<uint16_t>(preload_cnt),
                    D, (B - 1) * D
                );
                AscendC::DataCopyExtParams rep{
                    static_cast<uint16_t>(preload_cnt),
                    static_cast<uint32_t>(sizeof(float)),
                    static_cast<uint32_t>((B - 1) * sizeof(float)),
                    0, 0
                };
                AscendC::DataCopyPadExtParams<float> rpp{false, 0, 0, 0.0f};
                AscendC::DataCopyPad(rhoall_ub, g_rho[preload_start * B + b], rep, rpp);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
            }

            // Wait ONLY for Wave 0 (q, g, x0, g0) — Wave 1 runs in parallel on MTE2!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::Sub(s0_ub, q_ub, x0_ub, D);
            AscendC::Sub(y0_ub, g_ub, g0_ub, D);
            float sy = vec_dot_exact(s0_ub, y0_ub, tmp_ub, res_ub, D);
            bool sy_ok = (sy > 0.0f) && is_fin_f32(sy);
            float recip = sy_ok ? (1.0f / sy) : 0.0f;
            bool commit = (curv != 0) && sy_ok && (recip > 0.0f) && is_fin_f32(recip);

            int32_t slot = (head >= 0 && head < M) ? head : 0;
            int32_t c_inc = commit ? 1 : 0;
            int32_t new_head = (head + c_inc) % M;
            int32_t new_count = (count + c_inc) < M ? (count + c_inc) : M;

            i_hdout_ub.SetValue(0, new_head);
            i_cntout_ub.SetValue(0, new_count);
            if (commit) rhoout_ub.SetValue(0, recip);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

            if (commit) {
                int32_t slot_off = (slot * B + b) * D;
                dma_store(g_s, s0_ub, slot_off, D);
                dma_store(g_y, y0_ub, slot_off, D);
                dma_store(g_rho, rhoout_ub, slot * B + b, 1);
            }
            dma_store(g_x0, q_ub, bd, D);
            dma_store(g_g0, g_ub, bd, D);
            dma_store(g_head, i_hdout_ub, b, 1);
            dma_store(g_count, i_cntout_ub, b, 1);

            if (new_count == 0) {
                if (ub_hist && preload_cnt > 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
                }
                AscendC::Muls(r_ub, g_ub, eps, D);
            } else {
                // Compute k=0 & gamma BEFORE waiting on Wave 1 when commit=true!
                AscendC::Muls(r_ub, g_ub, 1.0f, D);
                int32_t l0 = (new_head - 1 + M) % M;
                float rho0 = recip;
                bool wave1_waited = false;
                if (!commit) {
                    if (ub_hist) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
                        wave1_waited = true;
                        for (int32_t p = 0; p < preload_cnt; ++p) {
                            rho_loc[preload_start + p] = rhoall_ub.GetValue(p * 8);
                        }
                        int32_t p0 = l0 - preload_start;
                        AscendC::Muls(s0_ub, sall_ub[p0 * D_AL], 1.0f, D);
                        AscendC::Muls(y0_ub, yall_ub[p0 * D_AL], 1.0f, D);
                        rho0 = rho_loc[l0];
                    } else {
                        int32_t off0 = (l0 * B + b) * D;
                        dma_load(s0_ub, g_s, off0, D);
                        dma_load(y0_ub, g_y, off0, D);
                        dma_load(rhoall_ub, g_rho, l0 * B + b, 1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                        rho0 = rhoall_ub.GetValue(0);
                    }
                }

                // k = 0 backward + gamma precompute (100% overlapped with Wave 1 DMA when commit=true!)
                float a0 = rho0 * vec_dot_exact(s0_ub, r_ub, tmp_ub, res_ub, D);
                alpha_loc[0] = a0;
                AscendC::Axpy(r_ub, y0_ub, -a0, D);

                float yy = vec_dot_exact(y0_ub, y0_ub, tmp_ub, res_ub, D);
                float gamma_raw = -1.0f;
                if (GEOMETRIC) {
                    float ss = vec_dot_exact(s0_ub, s0_ub, tmp_ub, res_ub, D);
                    float ratio = (yy > 0.0f) ? (ss / yy) : -1.0f;
                    gamma_raw = (ratio > 0.0f) ? __sqrtf(ratio) : -1.0f;
                } else {
                    float denom = rho0 * yy;
                    gamma_raw = (denom > 0.0f) ? (1.0f / denom) : -1.0f;
                }
                bool g_ok = is_fin_f32(gamma_raw) && (gamma_raw > 0.0f);
                float gamma = g_ok ? gamma_raw : eps;

                if (ub_hist && preload_cnt > 0 && !wave1_waited) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
                    for (int32_t p = 0; p < preload_cnt; ++p) {
                        rho_loc[preload_start + p] = rhoall_ub.GetValue(p * 8);
                    }
                }

                for (int32_t k = 1; k < new_count; ++k) {
                    int32_t logical = (new_head - 1 - k + M) % M;
                    if (ub_hist) {
                        int32_t pk = logical - preload_start;
                        auto sk_v = sall_ub[pk * D_AL];
                        auto yk_v = yall_ub[pk * D_AL];
                        float rk = rho_loc[logical];
                        float ak = rk * vec_dot_exact(sk_v, r_ub, tmp_ub, res_ub, D);
                        alpha_loc[k] = ak;
                        AscendC::Axpy(r_ub, yk_v, -ak, D);
                    } else {
                        int32_t off = (logical * B + b) * D;
                        dma_load(sall_ub, g_s, off, D);
                        dma_load(yall_ub, g_y, off, D);
                        dma_load(rhoall_ub, g_rho, logical * B + b, 1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                        float rk = rhoall_ub.GetValue(0);
                        float ak = rk * vec_dot_exact(sall_ub, r_ub, tmp_ub, res_ub, D);
                        alpha_loc[k] = ak;
                        AscendC::Axpy(r_ub, yall_ub, -ak, D);
                    }
                }

                AscendC::Muls(r_ub, r_ub, gamma, D);

                for (int32_t k = new_count - 1; k >= 1; --k) {
                    int32_t logical = (new_head - 1 - k + M) % M;
                    if (ub_hist) {
                        int32_t pk = logical - preload_start;
                        auto sk_v = sall_ub[pk * D_AL];
                        auto yk_v = yall_ub[pk * D_AL];
                        float rk = rho_loc[logical];
                        float corr = alpha_loc[k] - rk * vec_dot_exact(yk_v, r_ub, tmp_ub, res_ub, D);
                        AscendC::Axpy(r_ub, sk_v, corr, D);
                    } else {
                        int32_t off = (logical * B + b) * D;
                        dma_load(sall_ub, g_s, off, D);
                        dma_load(yall_ub, g_y, off, D);
                        dma_load(rhoall_ub, g_rho, logical * B + b, 1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(2);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
                        float rk = rhoall_ub.GetValue(0);
                        float corr = alpha_loc[k] - rk * vec_dot_exact(yall_ub, r_ub, tmp_ub, res_ub, D);
                        AscendC::Axpy(r_ub, sall_ub, corr, D);
                    }
                }

                float corr0 = a0 - rho0 * vec_dot_exact(y0_ub, r_ub, tmp_ub, res_ub, D);
                AscendC::Axpy(r_ub, s0_ub, corr0, D);
            }

            if (SCALE_STEP) {
                AscendC::Abs(tmp_ub, r_ub, D);
                AscendC::Div(tmp_ub, tmp_ub, smax_ub, D);
                if (D <= 64) {
                    AscendC::WholeReduceMax<float>(res_ub, tmp_ub, D, 1, 1, 1, 8);
                } else {
                    for (int32_t off = 64; off < D; off += 64) {
                        int32_t cnt = (D - off) < 64 ? (D - off) : 64;
                        AscendC::Max(tmp_ub, tmp_ub, tmp_ub[off], cnt);
                    }
                    AscendC::WholeReduceMax<float>(res_ub, tmp_ub, 64, 1, 1, 1, 8);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                float max_r = res_ub.GetValue(0);
                if (max_r < 1.0f) max_r = 1.0f;
                AscendC::Muls(r_ub, r_ub, 1.0f / max_r, D);
            }

            AscendC::Muls(dir_ub, r_ub, -1.0f, D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            dma_store(g_dir, dir_ub, bd, D);
        }

        for (int32_t j = 0; j < M_LS; ++j) {
            float alpha_j = bv * scales_loc[j];
            auto cj = cand_ub[j * D_AL];
            AscendC::Muls(cj, dir_ub, alpha_j, D);
            AscendC::Add(cj, q_ub, cj, D);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
        dma_store_strided_f32(
            g_cand, cand_ub, b * M_LS * D, static_cast<uint16_t>(M_LS), D
        );
        if (b + bnum < B) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }
}

extern "C" int64_t call_lbfgs_fused1_dyn_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t q_addr,
    uint64_t grad_addr,
    uint64_t x0_addr,
    uint64_t g0_addr,
    uint64_t s_addr,
    uint64_t y_addr,
    uint64_t rho_addr,
    uint64_t head_addr,
    uint64_t count_addr,
    uint64_t curv_addr,
    uint64_t ls_stat_addr,
    uint64_t dir_addr,
    uint64_t scales_addr,
    uint64_t beta_addr,
    uint64_t step_max_addr,
    uint64_t cand_addr,
    float eps,
    int32_t B,
    int32_t M,
    int32_t D,
    int32_t M_LS,
    int32_t SCALE_STEP,
    int32_t GEOMETRIC
) {
    lbfgs_fused1_dyn_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(q_addr),
        reinterpret_cast<GM_ADDR>(grad_addr),
        reinterpret_cast<GM_ADDR>(x0_addr),
        reinterpret_cast<GM_ADDR>(g0_addr),
        reinterpret_cast<GM_ADDR>(s_addr),
        reinterpret_cast<GM_ADDR>(y_addr),
        reinterpret_cast<GM_ADDR>(rho_addr),
        reinterpret_cast<GM_ADDR>(head_addr),
        reinterpret_cast<GM_ADDR>(count_addr),
        reinterpret_cast<GM_ADDR>(curv_addr),
        reinterpret_cast<GM_ADDR>(ls_stat_addr),
        reinterpret_cast<GM_ADDR>(dir_addr),
        reinterpret_cast<GM_ADDR>(scales_addr),
        reinterpret_cast<GM_ADDR>(beta_addr),
        reinterpret_cast<GM_ADDR>(step_max_addr),
        reinterpret_cast<GM_ADDR>(cand_addr),
        eps, B, M, D, M_LS, SCALE_STEP, GEOMETRIC
    );
    return 0;
}

// =============================================================================
// 2. K5c: Fused Wolfe Line Search + Update Best Solution
// =============================================================================
extern "C" __global__ __aicore__ void k5c_wolfe_update_best_ac_kernel(
    GM_ADDR x_set_addr,
    GM_ADDR c_addr,
    GM_ADDR g_x_addr,
    GM_ADDR step_addr,
    GM_ADDR base_x_addr,
    GM_ADDR base_c_addr,
    GM_ADDR base_g_addr,
    GM_ADDR scale_addr,
    GM_ADDR beta_addr,
    GM_ADDR sel_x_addr,
    GM_ADDR sel_c_addr,
    GM_ADDR sel_g_addr,
    GM_ADDR sel_idx_addr,
    GM_ADDR exp_x_addr,
    GM_ADDR exp_c_addr,
    GM_ADDR exp_g_addr,
    GM_ADDR exp_idx_addr,
    GM_ADDR out_loc_addr,
    GM_ADDR out_st_addr,
    GM_ADDR out_cv_addr,
    GM_ADDR best_c_addr,
    GM_ADDR best_q_addr,
    GM_ADDR cur_it_addr,
    GM_ADDR best_it_addr,
    GM_ADDR conv_addr,
    float c1,
    float c2,
    float delta_th,
    float rel_th,
    int32_t conv_iter,
    int32_t B,
    int32_t M_LS,
    int32_t D,
    int32_t MODE,
    int32_t BACKTRACK,
    int32_t FUSE_POST
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;
    int32_t MLS_AL = ((M_LS + 7) / 8) * 8;
    if (MLS_AL < 8) MLS_AL = 8;

    AscendC::GlobalTensor<float> g_xset, g_c, g_gx, g_step, g_bx, g_bc, g_bg, g_sc, g_beta;
    AscendC::GlobalTensor<float> g_selx, g_selc, g_selg, g_expx, g_expc, g_expg, g_bestc, g_bestq;
    AscendC::GlobalTensor<int32_t> g_seli, g_expi, g_loc, g_st, g_curit, g_bestit;
    AscendC::GlobalTensor<uint8_t> g_cv, g_conv;

    g_xset.SetGlobalBuffer((__gm__ float*)x_set_addr);
    g_c.SetGlobalBuffer((__gm__ float*)c_addr);
    g_gx.SetGlobalBuffer((__gm__ float*)g_x_addr);
    g_step.SetGlobalBuffer((__gm__ float*)step_addr);
    g_bx.SetGlobalBuffer((__gm__ float*)base_x_addr);
    g_bc.SetGlobalBuffer((__gm__ float*)base_c_addr);
    g_bg.SetGlobalBuffer((__gm__ float*)base_g_addr);
    g_sc.SetGlobalBuffer((__gm__ float*)scale_addr);
    g_beta.SetGlobalBuffer((__gm__ float*)beta_addr);
    g_selx.SetGlobalBuffer((__gm__ float*)sel_x_addr);
    g_selc.SetGlobalBuffer((__gm__ float*)sel_c_addr);
    g_selg.SetGlobalBuffer((__gm__ float*)sel_g_addr);
    g_seli.SetGlobalBuffer((__gm__ int32_t*)sel_idx_addr);
    g_expx.SetGlobalBuffer((__gm__ float*)exp_x_addr);
    g_expc.SetGlobalBuffer((__gm__ float*)exp_c_addr);
    g_expg.SetGlobalBuffer((__gm__ float*)exp_g_addr);
    g_expi.SetGlobalBuffer((__gm__ int32_t*)exp_idx_addr);
    g_loc.SetGlobalBuffer((__gm__ int32_t*)out_loc_addr);
    g_st.SetGlobalBuffer((__gm__ int32_t*)out_st_addr);
    g_cv.SetGlobalBuffer((__gm__ uint8_t*)out_cv_addr);
    g_bestc.SetGlobalBuffer((__gm__ float*)best_c_addr);
    g_bestq.SetGlobalBuffer((__gm__ float*)best_q_addr);
    g_curit.SetGlobalBuffer((__gm__ int32_t*)cur_it_addr);
    g_bestit.SetGlobalBuffer((__gm__ int32_t*)best_it_addr);
    g_conv.SetGlobalBuffer((__gm__ uint8_t*)conv_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_step, b_bx, b_bg, b_gxall, b_selx, b_expx, b_tmp, b_red;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sc, b_c, b_fin, b_iin, b_fout, b_iout, b_seli, b_expi, b_u8out;
    pipe.InitBuffer(b_step, D_AL * sizeof(float));
    pipe.InitBuffer(b_bx, D_AL * sizeof(float));
    pipe.InitBuffer(b_bg, D_AL * sizeof(float));
    pipe.InitBuffer(b_gxall, M_LS * D_AL * sizeof(float));
    pipe.InitBuffer(b_selx, D_AL * sizeof(float));
    pipe.InitBuffer(b_expx, D_AL * sizeof(float));
    pipe.InitBuffer(b_tmp, D_AL * sizeof(float));
    pipe.InitBuffer(b_red, 8 * sizeof(float));
    pipe.InitBuffer(b_sc, MLS_AL * sizeof(float));
    pipe.InitBuffer(b_c, MLS_AL * sizeof(float));
    pipe.InitBuffer(b_fin, 24 * sizeof(float));   // [0]=bc, [8]=beta, [16]=best_c
    pipe.InitBuffer(b_iin, 16 * sizeof(int32_t)); // [0]=cur_it, [8]=best_it
    pipe.InitBuffer(b_fout, 32 * sizeof(float));  // [0]=sel_c, [8]=exp_c, [16]=new_beta, [24]=new_best_c
    pipe.InitBuffer(b_iout, 32 * sizeof(int32_t));// [0]=loc, [8]=st, [16]=cit, [24]=new_bit
    pipe.InitBuffer(b_seli, MLS_AL * sizeof(int32_t));
    pipe.InitBuffer(b_expi, MLS_AL * sizeof(int32_t));
    pipe.InitBuffer(b_u8out, 64 * sizeof(uint8_t));// [0]=cv, [32]=conv

    auto step_ub = b_step.Get<float>();
    auto bx_ub = b_bx.Get<float>();
    auto bg_ub = b_bg.Get<float>();
    auto gxall_ub = b_gxall.Get<float>();
    auto selx_ub = b_selx.Get<float>();
    auto expx_ub = b_expx.Get<float>();
    auto tmp_ub = b_tmp.Get<float>();
    auto red_ub = b_red.Get<float>();
    auto sc_ub = b_sc.Get<float>();
    auto c_ub = b_c.Get<float>();
    auto fin_ub = b_fin.Get<float>();
    auto iin_ub = b_iin.Get<int32_t>();
    auto fout_ub = b_fout.Get<float>();
    auto iout_ub = b_iout.Get<int32_t>();
    auto seli_ub = b_seli.Get<int32_t>();
    auto expi_ub = b_expi.Get<int32_t>();
    auto u8out_ub = b_u8out.Get<uint8_t>();

    dma_load(sc_ub, g_sc, 0, M_LS);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    float scales_loc[MAX_MLS];
    for (int32_t j = 0; j < M_LS; ++j) scales_loc[j] = sc_ub.GetValue(j);

    for (int32_t b = bid; b < B; b += bnum) {
        int32_t bd = b * D;
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        // Wave 0: single MTE2 burst loads all inputs + all M_LS candidate grads + update_best scalars
        dma_load(step_ub, g_step, bd, D);
        dma_load(bx_ub, g_bx, bd, D);
        dma_load(bg_ub, g_bg, bd, D);
        dma_load(c_ub, g_c, b * M_LS, M_LS);
        dma_load_strided_f32(gxall_ub, g_gx, b * M_LS * D, static_cast<uint16_t>(M_LS), D, 0);
        dma_load(fin_ub, g_bc, b, 1);
        if (BACKTRACK) dma_load(fin_ub[8], g_beta, b, 1);
        dma_load(fin_ub[16], g_bestc, b, 1);
        dma_load(iin_ub, g_curit, b, 1);
        dma_load(iin_ub[8], g_bestit, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        float bc = fin_ub.GetValue(0);
        float beta_b = BACKTRACK ? fin_ub.GetValue(8) : 1.0f;
        float best_c = fin_ub.GetValue(16);
        int32_t cit = iin_ub.GetValue(0) + 1;
        int32_t bit = iin_ub.GetValue(8);

        float g_step = vec_dot_exact(bg_ub, step_ub, tmp_ub, red_ub, D);
        bool g_step_fin = is_fin_f32(g_step);

        float best_sw = -1.0f;
        int32_t wolfe_j = 0;
        bool has_w = false;
        float best_sa = -1.0f;
        int32_t arm_j = 0;
        bool has_a = false;

        for (int32_t j = 0; j < M_LS; ++j) {
            float cj = c_ub.GetValue(j);
            float scj = scales_loc[j];
            auto gj_row = gxall_ub[j * D_AL];
            float g_full = vec_dot_exact(gj_row, step_ub, tmp_ub, red_ub, D);

            float arm_sc = BACKTRACK ? (beta_b * scj) : scj;
            bool arm = (cj <= (bc + c1 * arm_sc * g_step));
            if (BACKTRACK) {
                arm = arm && is_fin_f32(cj) && is_fin_f32(g_full) && g_step_fin && (g_step < 0.0f) && (cj < bc);
            }
            bool w2 = (MODE == 0 || MODE == 2) ? (g_full >= (c2 * g_step)) : (abs_f32(g_full) <= (c2 * abs_f32(g_step)));
            bool wf = arm && w2;

            float sw = wf ? scj : 0.0f;
            float sa = arm ? scj : 0.0f;
            if (sw > best_sw) { best_sw = sw; wolfe_j = j; }
            if (wf) has_w = true;
            if (sa > best_sa) { best_sa = sa; arm_j = j; }
            if (arm) has_a = true;
        }

        int32_t fb_j = (M_LS > 1) ? 1 : 0;
        int32_t exp_j = 0;
        bool choose_exp = false;
        int32_t status = 0;
        if (MODE == 1) {
            exp_j = wolfe_j;
            choose_exp = has_w;
            status = has_w ? 1 : 0;
        } else if (BACKTRACK || MODE == 0) {
            exp_j = has_w ? wolfe_j : arm_j;
            choose_exp = has_w || has_a;
            status = has_w ? 1 : (has_a ? 2 : 0);
        } else {
            exp_j = has_w ? wolfe_j : (has_a ? arm_j : fb_j);
            choose_exp = true;
            status = has_w ? 1 : (has_a ? 2 : 4);
        }

        int32_t sel_j = BACKTRACK ? exp_j : wolfe_j;
        bool choose_sel = BACKTRACK ? choose_exp : has_w;
        int32_t sel_flat = b * M_LS + sel_j;
        int32_t exp_flat = b * M_LS + exp_j;

        // Wave 1: load only selected x_set row(s) — grads are already UB-resident in gxall_ub!
        bool need_selx = choose_sel;
        bool need_expx = (!BACKTRACK) && choose_exp && (!(choose_sel && exp_j == sel_j));
        if (need_selx || need_expx) {
            if (need_selx) dma_load(selx_ub, g_xset, sel_flat * D, D);
            if (need_expx) dma_load(expx_ub, g_xset, exp_flat * D, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        }

        float sel_c_v = choose_sel ? c_ub.GetValue(sel_j) : bc;
        float exp_c_v = choose_exp ? c_ub.GetValue(exp_j) : bc;
        int32_t out_sel_i = choose_sel ? sel_flat : -1;
        int32_t out_exp_i = choose_exp ? exp_flat : -1;
        int32_t out_st = (FUSE_POST && BACKTRACK) ? (choose_exp ? status : 5) : status;
        uint8_t cv_val = (MODE == 0 || MODE == 1) ? (has_w ? 1 : 0) : (choose_exp ? 1 : 0);

        float cd = best_c - sel_c_v;
        float cr = cd / (best_c + 1.0e-8f);
        bool upd = (cd > delta_th) && (cr > rel_th);
        int32_t new_bit = upd ? cit : bit;

        // Pack all scalar/index outputs into dedicated 32B-aligned UB slots for ONE MTE3 burst
        fout_ub.SetValue(0, sel_c_v);
        fout_ub.SetValue(8, exp_c_v);
        if (FUSE_POST && BACKTRACK) fout_ub.SetValue(16, choose_exp ? 1.0f : (beta_b * 0.1f));
        fout_ub.SetValue(24, sel_c_v);
        for (int32_t j = 0; j < M_LS; ++j) {
            seli_ub.SetValue(j, out_sel_i);
            expi_ub.SetValue(j, out_exp_i);
        }
        iout_ub.SetValue(0, out_exp_i);
        iout_ub.SetValue(8, out_st);
        iout_ub.SetValue(16, cit);
        iout_ub.SetValue(24, new_bit);
        u8out_ub.SetValue(0, cv_val);
        u8out_ub.SetValue(32, ((new_bit + conv_iter) <= cit) ? 1 : 0);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);

        auto sel_x_src = choose_sel ? selx_ub : bx_ub;
        auto sel_g_src = choose_sel ? gxall_ub[sel_j * D_AL] : bg_ub;
        dma_store(g_selx, sel_x_src, bd, D);
        dma_store(g_selg, sel_g_src, bd, D);
        dma_store(g_selc, fout_ub, b, 1);

        if (BACKTRACK) {
            dma_store(g_expx, sel_x_src, bd, D);
            dma_store(g_expg, sel_g_src, bd, D);
            dma_store(g_expc, fout_ub, b, 1);
        } else {
            auto exp_x_src = choose_exp ? ((choose_sel && exp_j == sel_j) ? selx_ub : expx_ub) : bx_ub;
            auto exp_g_src = choose_exp ? gxall_ub[exp_j * D_AL] : bg_ub;
            dma_store(g_expx, exp_x_src, bd, D);
            dma_store(g_expg, exp_g_src, bd, D);
            dma_store(g_expc, fout_ub[8], b, 1);
        }

        dma_store(g_seli, seli_ub, b * M_LS, M_LS);
        dma_store(g_expi, expi_ub, b * M_LS, M_LS);
        if (FUSE_POST && BACKTRACK) dma_store(g_beta, fout_ub[16], b, 1);
        dma_store(g_loc, iout_ub, b, 1);
        dma_store(g_st, iout_ub[8], b, 1);
        dma_store(g_cv, u8out_ub, b, 1);
        if (upd) {
            dma_store(g_bestc, fout_ub[24], b, 1);
            dma_store(g_bestq, sel_x_src, bd, D);
        }
        dma_store(g_curit, iout_ub[16], b, 1);
        dma_store(g_bestit, iout_ub[24], b, 1);
        dma_store(g_conv, u8out_ub[32], b, 1);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

extern "C" int64_t call_k5c_wolfe_update_best_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t x_set_addr,
    uint64_t c_addr,
    uint64_t g_x_addr,
    uint64_t step_addr,
    uint64_t base_x_addr,
    uint64_t base_c_addr,
    uint64_t base_g_addr,
    uint64_t scale_addr,
    uint64_t beta_addr,
    uint64_t sel_x_addr,
    uint64_t sel_c_addr,
    uint64_t sel_g_addr,
    uint64_t sel_idx_addr,
    uint64_t exp_x_addr,
    uint64_t exp_c_addr,
    uint64_t exp_g_addr,
    uint64_t exp_idx_addr,
    uint64_t out_loc_addr,
    uint64_t out_st_addr,
    uint64_t out_cv_addr,
    uint64_t best_c_addr,
    uint64_t best_q_addr,
    uint64_t cur_it_addr,
    uint64_t best_it_addr,
    uint64_t conv_addr,
    float c1,
    float c2,
    float delta_th,
    float rel_th,
    int32_t conv_iter,
    int32_t B,
    int32_t M_LS,
    int32_t D,
    int32_t MODE,
    int32_t BACKTRACK,
    int32_t FUSE_POST
) {
    k5c_wolfe_update_best_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x_set_addr),
        reinterpret_cast<GM_ADDR>(c_addr),
        reinterpret_cast<GM_ADDR>(g_x_addr),
        reinterpret_cast<GM_ADDR>(step_addr),
        reinterpret_cast<GM_ADDR>(base_x_addr),
        reinterpret_cast<GM_ADDR>(base_c_addr),
        reinterpret_cast<GM_ADDR>(base_g_addr),
        reinterpret_cast<GM_ADDR>(scale_addr),
        reinterpret_cast<GM_ADDR>(beta_addr),
        reinterpret_cast<GM_ADDR>(sel_x_addr),
        reinterpret_cast<GM_ADDR>(sel_c_addr),
        reinterpret_cast<GM_ADDR>(sel_g_addr),
        reinterpret_cast<GM_ADDR>(sel_idx_addr),
        reinterpret_cast<GM_ADDR>(exp_x_addr),
        reinterpret_cast<GM_ADDR>(exp_c_addr),
        reinterpret_cast<GM_ADDR>(exp_g_addr),
        reinterpret_cast<GM_ADDR>(exp_idx_addr),
        reinterpret_cast<GM_ADDR>(out_loc_addr),
        reinterpret_cast<GM_ADDR>(out_st_addr),
        reinterpret_cast<GM_ADDR>(out_cv_addr),
        reinterpret_cast<GM_ADDR>(best_c_addr),
        reinterpret_cast<GM_ADDR>(best_q_addr),
        reinterpret_cast<GM_ADDR>(cur_it_addr),
        reinterpret_cast<GM_ADDR>(best_it_addr),
        reinterpret_cast<GM_ADDR>(conv_addr),
        c1, c2, delta_th, rel_th, conv_iter, B, M_LS, D, MODE, BACKTRACK, FUSE_POST
    );
    return 0;
}
