// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernel for PR #5 OPT 40:
//   g1_s23_opt40_ac_kernel: Direct consumer of bmask_compact_ac.cpp outputs
//   (active_meta, hit_cnt, bmask, sph_n3g [N, 3, G*16], rad_g16 [G*16]).
// Optimizations:
//   - UB-resident sph_n3g per state (loads 3*G*16 once per state instead of 6 DMAs/pair)
//   - 256-wide Vector SIMD + Select mask + WholeReduceMax (skips 256-iter scalar scan on
//     all non-improving group pairs while keeping exact min-pid tie breaking on hits)
//   - Single batched MTE3 burst for output distance + gradient + hit pair indices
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

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
// 950PR 4-warp (128-thread) SIMT S23 OPT 40:
//   - 1 warp per state (4 states/core -> 224 states in 1 wave across 56 AIV)
//   - Coalesced 16-sphere loads per group A/B + single-cycle WarpShflSync 16x16 eval
//   - Zero UB DMA stalls, exact max-gain / min-pid tie-breaking via WarpShflXorSync
template <bool T_CB, bool T_GRAD>
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_s23_opt40_vf(
    __gm__ const float* sph_n3g,
    __gm__ const float* rad_g16,
    __gm__ const float* sph_xyz,
    __gm__ const int32_t* active_meta,
    __gm__ const int32_t* hit_cnt,
    __gm__ const uint32_t* bmask,
    __gm__ const int32_t* gp_ga,
    __gm__ const int32_t* gp_gb,
    __gm__ const uint8_t* gp_pmask,
    __gm__ const int32_t* gp_pid,
    __gm__ const int32_t* pa_all,
    __gm__ const int32_t* pb_all,
    __gm__ const float* weight,
    __gm__ float* out_dist,
    __gm__ int32_t* hit_ia,
    __gm__ int32_t* hit_ib,
    __gm__ float* hit_g,
    int32_t n_states,
    int32_t n_pairs,
    int32_t S,
    int32_t G,
    int32_t N_GP,
    int32_t NW_AL,
    int32_t K_MAX,
    int32_t BINARY_EARLY
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t g16 = G * 16;
    int32_t half_id = lane >> 4;
    int32_t k16 = lane & 15;
    float w_val = weight[0];

    int32_t st0 = (n_states <= bnum) ? (wid == 0 ? bid : n_states) : (bid * 4 + wid);
    int32_t stride = (n_states <= bnum) ? bnum : (bnum * 4);

    for (int32_t st = st0; st < n_states; st += stride) {
        int32_t cnt = hit_cnt[st];
        if (cnt <= 0) {
            if (lane == 0) {
                out_dist[st] = 0.0f;
                if constexpr (T_GRAD) {
                    hit_ia[st] = -1;
                    hit_ib[st] = -1;
                    hit_g[0 * n_states + st] = 0.0f;
                    hit_g[1 * n_states + st] = 0.0f;
                    hit_g[2 * n_states + st] = 0.0f;
                }
            }
            continue;
        }

        int32_t base = st * (3 * g16);
        bool use_ameta = (cnt <= K_MAX);
        int32_t n_iters = use_ameta ? cnt : N_GP;
        float best_g = 0.0f;
        int32_t best_pid = n_pairs;

        for (int32_t it = 0; it < n_iters; ++it) {
            int32_t gp0 = 0, ga0 = 0, gb0 = 0;
            if (use_ameta) {
                int32_t mv = active_meta[st * K_MAX + it];
                gp0 = mv >> 12;
                ga0 = (mv >> 6) & 63;
                gb0 = mv & 63;
            } else {
                uint32_t wv = bmask[st * NW_AL + (it >> 5)];
                if (((wv >> (it & 31)) & 1u) == 0u) continue;
                gp0 = it;
                ga0 = gp_ga[gp0];
                gb0 = gp_gb[gp0];
            }

            int32_t grp_off = (half_id == 0 ? ga0 : gb0) * 16 + k16;
            float sx_l = sph_n3g[base + 0 * g16 + grp_off];
            float sy_l = sph_n3g[base + 1 * g16 + grp_off];
            float sz_l = sph_n3g[base + 2 * g16 + grp_off];
            float sr_l = rad_g16[grp_off];

            int32_t b_src = 16 + k16;
            float bx = AscendC::Simt::WarpShflSync(sx_l, b_src, 32);
            float by = AscendC::Simt::WarpShflSync(sy_l, b_src, 32);
            float bz = AscendC::Simt::WarpShflSync(sz_l, b_src, 32);
            float br = AscendC::Simt::WarpShflSync(sr_l, b_src, 32);
            int32_t pm_base = gp0 * 256;
            bool br_ok = (br >= 0.0f);

            #pragma unroll
            for (int32_t ii = 0; ii < 8; ++ii) {
                int32_t i = (half_id << 3) + ii;
                float ax = AscendC::Simt::WarpShflSync(sx_l, i, 32);
                float ay = AscendC::Simt::WarpShflSync(sy_l, i, 32);
                float az = AscendC::Simt::WarpShflSync(sz_l, i, 32);
                float ar = AscendC::Simt::WarpShflSync(sr_l, i, 32);
                if (br_ok && ar >= 0.0f) {
                    int32_t idx256 = (i << 4) + k16;
                    bool pok = T_CB ? true : (gp_pmask[pm_base + idx256] != 0);
                    if (pok) {
                        float dx = bx - ax;
                        float dy = by - ay;
                        float dz = bz - az;
                        float rs = ar + br;
                        float g = rs * rs - (dx * dx + dy * dy + dz * dz);
                        if (g > 0.0f) {
                            if (g > best_g) {
                                best_g = g;
                                if constexpr (T_GRAD) best_pid = gp_pid[pm_base + idx256];
                            } else if constexpr (T_GRAD) {
                                if (g == best_g) {
                                    int32_t cpid = gp_pid[pm_base + idx256];
                                    if (cpid < best_pid) best_pid = cpid;
                                }
                            }
                        }
                    }
                }
            }

            if constexpr (!T_GRAD) {
                if (BINARY_EARLY) {
                    int32_t hit = (best_g > 0.0f) ? 1 : 0;
                    hit |= AscendC::Simt::WarpShflXorSync(hit, 16, 32);
                    hit |= AscendC::Simt::WarpShflXorSync(hit, 8, 32);
                    hit |= AscendC::Simt::WarpShflXorSync(hit, 4, 32);
                    hit |= AscendC::Simt::WarpShflXorSync(hit, 2, 32);
                    hit |= AscendC::Simt::WarpShflXorSync(hit, 1, 32);
                    if (hit != 0) break;
                }
            }
        }

        #pragma unroll
        for (int32_t off = 16; off >= 1; off >>= 1) {
            float og = AscendC::Simt::WarpShflXorSync(best_g, off, 32);
            if constexpr (T_GRAD) {
                int32_t opid = AscendC::Simt::WarpShflXorSync(best_pid, off, 32);
                if (og > best_g || (og == best_g && og > 0.0f && opid < best_pid)) {
                    best_g = og;
                    best_pid = opid;
                }
            } else {
                if (og > best_g) best_g = og;
            }
        }

        if (lane == 0) {
            out_dist[st] = 0.5f * w_val * best_g;
            if constexpr (T_GRAD) {
                if (best_g > 0.0f && best_pid < n_pairs) {
                    int32_t ia = pa_all[best_pid];
                    int32_t ib = pb_all[best_pid];
                    int32_t sn = S * n_states;
                    hit_ia[st] = ia;
                    hit_ib[st] = ib;
                    hit_g[0 * n_states + st] = (sph_xyz[0 * sn + ib * n_states + st] - sph_xyz[0 * sn + ia * n_states + st]) * w_val;
                    hit_g[1 * n_states + st] = (sph_xyz[1 * sn + ib * n_states + st] - sph_xyz[1 * sn + ia * n_states + st]) * w_val;
                    hit_g[2 * n_states + st] = (sph_xyz[2 * sn + ib * n_states + st] - sph_xyz[2 * sn + ia * n_states + st]) * w_val;
                } else {
                    hit_ia[st] = -1;
                    hit_ib[st] = -1;
                    hit_g[0 * n_states + st] = 0.0f;
                    hit_g[1 * n_states + st] = 0.0f;
                    hit_g[2 * n_states + st] = 0.0f;
                }
            }
        }
    }
}
#endif

} // namespace

extern "C" __global__ __vector__ void g1_s23_opt40_ac_kernel(
    GM_ADDR sph_n3g_addr,     // [N, 3, G*16] float32
    GM_ADDR rad_g16_addr,     // [G*16] float32
    GM_ADDR sph_xyz_addr,     // [3, S, N] float32
    GM_ADDR active_meta_addr, // [N, K_MAX] int32
    GM_ADDR hit_cnt_addr,     // [N] int32
    GM_ADDR bmask_addr,       // [N, NW_AL] uint32
    GM_ADDR gp_ga_addr,       // [N_GP] int32
    GM_ADDR gp_gb_addr,       // [N_GP] int32
    GM_ADDR gp_pmask_addr,    // [N_GP, 256] uint8
    GM_ADDR gp_pid_addr,      // [N_GP, 256] int32
    GM_ADDR pa_all_addr,      // [n_pairs] int32
    GM_ADDR pb_all_addr,      // [n_pairs] int32
    GM_ADDR weight_addr,      // [1] float32
    GM_ADDR out_dist_addr,    // [N] float32
    GM_ADDR hit_ia_addr,      // [N] int32
    GM_ADDR hit_ib_addr,      // [N] int32
    GM_ADDR hit_g_addr,       // [3, N] float32
    int32_t n_states,
    int32_t n_pairs,
    int32_t S,
    int32_t G,
    int32_t N_GP,
    int32_t NW_AL,
    int32_t K_MAX,
    int32_t BINARY_EARLY,
    int32_t COMPLETE_BIPARTITE,
    int32_t COMPUTE_GRAD
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (COMPLETE_BIPARTITE && COMPUTE_GRAD) {
        AscendC::Simt::VF_CALL<simt_g1_s23_opt40_vf<true, true>>(
            AscendC::Simt::Dim3{128, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_n3g_addr),
            reinterpret_cast<__gm__ const float*>(rad_g16_addr),
            reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
            reinterpret_cast<__gm__ const int32_t*>(active_meta_addr),
            reinterpret_cast<__gm__ const int32_t*>(hit_cnt_addr),
            reinterpret_cast<__gm__ const uint32_t*>(bmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_ga_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_gb_addr),
            reinterpret_cast<__gm__ const uint8_t*>(gp_pmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_pid_addr),
            reinterpret_cast<__gm__ const int32_t*>(pa_all_addr),
            reinterpret_cast<__gm__ const int32_t*>(pb_all_addr),
            reinterpret_cast<__gm__ const float*>(weight_addr),
            reinterpret_cast<__gm__ float*>(out_dist_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ia_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ib_addr),
            reinterpret_cast<__gm__ float*>(hit_g_addr),
            n_states, n_pairs, S, G, N_GP, NW_AL, K_MAX, BINARY_EARLY
        );
    } else if (!COMPLETE_BIPARTITE && COMPUTE_GRAD) {
        AscendC::Simt::VF_CALL<simt_g1_s23_opt40_vf<false, true>>(
            AscendC::Simt::Dim3{128, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_n3g_addr),
            reinterpret_cast<__gm__ const float*>(rad_g16_addr),
            reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
            reinterpret_cast<__gm__ const int32_t*>(active_meta_addr),
            reinterpret_cast<__gm__ const int32_t*>(hit_cnt_addr),
            reinterpret_cast<__gm__ const uint32_t*>(bmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_ga_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_gb_addr),
            reinterpret_cast<__gm__ const uint8_t*>(gp_pmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_pid_addr),
            reinterpret_cast<__gm__ const int32_t*>(pa_all_addr),
            reinterpret_cast<__gm__ const int32_t*>(pb_all_addr),
            reinterpret_cast<__gm__ const float*>(weight_addr),
            reinterpret_cast<__gm__ float*>(out_dist_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ia_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ib_addr),
            reinterpret_cast<__gm__ float*>(hit_g_addr),
            n_states, n_pairs, S, G, N_GP, NW_AL, K_MAX, BINARY_EARLY
        );
    } else if (COMPLETE_BIPARTITE && !COMPUTE_GRAD) {
        AscendC::Simt::VF_CALL<simt_g1_s23_opt40_vf<true, false>>(
            AscendC::Simt::Dim3{128, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_n3g_addr),
            reinterpret_cast<__gm__ const float*>(rad_g16_addr),
            reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
            reinterpret_cast<__gm__ const int32_t*>(active_meta_addr),
            reinterpret_cast<__gm__ const int32_t*>(hit_cnt_addr),
            reinterpret_cast<__gm__ const uint32_t*>(bmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_ga_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_gb_addr),
            reinterpret_cast<__gm__ const uint8_t*>(gp_pmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_pid_addr),
            reinterpret_cast<__gm__ const int32_t*>(pa_all_addr),
            reinterpret_cast<__gm__ const int32_t*>(pb_all_addr),
            reinterpret_cast<__gm__ const float*>(weight_addr),
            reinterpret_cast<__gm__ float*>(out_dist_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ia_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ib_addr),
            reinterpret_cast<__gm__ float*>(hit_g_addr),
            n_states, n_pairs, S, G, N_GP, NW_AL, K_MAX, BINARY_EARLY
        );
    } else {
        AscendC::Simt::VF_CALL<simt_g1_s23_opt40_vf<false, false>>(
            AscendC::Simt::Dim3{128, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_n3g_addr),
            reinterpret_cast<__gm__ const float*>(rad_g16_addr),
            reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
            reinterpret_cast<__gm__ const int32_t*>(active_meta_addr),
            reinterpret_cast<__gm__ const int32_t*>(hit_cnt_addr),
            reinterpret_cast<__gm__ const uint32_t*>(bmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_ga_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_gb_addr),
            reinterpret_cast<__gm__ const uint8_t*>(gp_pmask_addr),
            reinterpret_cast<__gm__ const int32_t*>(gp_pid_addr),
            reinterpret_cast<__gm__ const int32_t*>(pa_all_addr),
            reinterpret_cast<__gm__ const int32_t*>(pb_all_addr),
            reinterpret_cast<__gm__ const float*>(weight_addr),
            reinterpret_cast<__gm__ float*>(out_dist_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ia_addr),
            reinterpret_cast<__gm__ int32_t*>(hit_ib_addr),
            reinterpret_cast<__gm__ float*>(hit_g_addr),
            n_states, n_pairs, S, G, N_GP, NW_AL, K_MAX, BINARY_EARLY
        );
    }
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t g16 = G * 16;
    int32_t g16_al = ((g16 + 7) / 8) * 8;
    int32_t kmax_al = ((K_MAX + 7) / 8) * 8;
    if (kmax_al < 8) kmax_al = 8;
    int32_t nw_al_pad = ((NW_AL + 7) / 8) * 8;
    if (nw_al_pad < 8) nw_al_pad = 8;
    int32_t ngp_al = ((N_GP + 7) / 8) * 8;
    if (ngp_al < 8) ngp_al = 8;

    AscendC::GlobalTensor<float> g_n3g, g_rad, g_sxyz, g_w, g_od, g_hg;
    AscendC::GlobalTensor<int32_t> g_ameta, g_cnt, g_ga, g_gb, g_pid, g_pa, g_pb, g_hia, g_hib;
    AscendC::GlobalTensor<uint32_t> g_bm;
    AscendC::GlobalTensor<uint8_t> g_pm;

    g_n3g.SetGlobalBuffer((__gm__ float*)sph_n3g_addr);
    g_rad.SetGlobalBuffer((__gm__ float*)rad_g16_addr);
    g_sxyz.SetGlobalBuffer((__gm__ float*)sph_xyz_addr);
    g_ameta.SetGlobalBuffer((__gm__ int32_t*)active_meta_addr);
    g_cnt.SetGlobalBuffer((__gm__ int32_t*)hit_cnt_addr);
    g_bm.SetGlobalBuffer((__gm__ uint32_t*)bmask_addr);
    g_ga.SetGlobalBuffer((__gm__ int32_t*)gp_ga_addr);
    g_gb.SetGlobalBuffer((__gm__ int32_t*)gp_gb_addr);
    g_pm.SetGlobalBuffer((__gm__ uint8_t*)gp_pmask_addr);
    g_pid.SetGlobalBuffer((__gm__ int32_t*)gp_pid_addr);
    g_pa.SetGlobalBuffer((__gm__ int32_t*)pa_all_addr);
    g_pb.SetGlobalBuffer((__gm__ int32_t*)pb_all_addr);
    g_w.SetGlobalBuffer((__gm__ float*)weight_addr);
    g_od.SetGlobalBuffer((__gm__ float*)out_dist_addr);
    g_hia.SetGlobalBuffer((__gm__ int32_t*)hit_ia_addr);
    g_hib.SetGlobalBuffer((__gm__ int32_t*)hit_ib_addr);
    g_hg.SetGlobalBuffer((__gm__ float*)hit_g_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_rad, b_radok, b_sx, b_sy, b_sz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_ameta, b_bm, b_ga, b_gb, b_pm, b_pmh, b_pid;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_dx, b_dy, b_dz, b_rs, b_tmp, b_z256, b_m256;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_red, b_fin, b_fout, b_iin, b_iout;

    pipe.InitBuffer(b_rad, g16_al * sizeof(float));
    pipe.InitBuffer(b_radok, g16_al * sizeof(float));
    pipe.InitBuffer(b_sx, g16_al * sizeof(float));
    pipe.InitBuffer(b_sy, g16_al * sizeof(float));
    pipe.InitBuffer(b_sz, g16_al * sizeof(float));
    pipe.InitBuffer(b_ameta, kmax_al * sizeof(int32_t));
    pipe.InitBuffer(b_bm, nw_al_pad * sizeof(uint32_t));
    pipe.InitBuffer(b_ga, ngp_al * sizeof(int32_t));
    pipe.InitBuffer(b_gb, ngp_al * sizeof(int32_t));
    pipe.InitBuffer(b_pm, 256 * sizeof(uint8_t));
    pipe.InitBuffer(b_pmh, 256 * sizeof(half));
    pipe.InitBuffer(b_pid, 256 * sizeof(int32_t));
    pipe.InitBuffer(b_dx, 256 * sizeof(float));
    pipe.InitBuffer(b_dy, 256 * sizeof(float));
    pipe.InitBuffer(b_dz, 256 * sizeof(float));
    pipe.InitBuffer(b_rs, 256 * sizeof(float));
    pipe.InitBuffer(b_tmp, 256 * sizeof(float));
    pipe.InitBuffer(b_z256, 256 * sizeof(float));
    pipe.InitBuffer(b_m256, 32 * sizeof(uint8_t));
    pipe.InitBuffer(b_red, 8 * sizeof(float));
    pipe.InitBuffer(b_fin, 48 * sizeof(float));   // [0..47] 6x8 slots for pa/pb xyz
    pipe.InitBuffer(b_fout, 32 * sizeof(float));  // [0]=od, [8]=gx, [16]=gy, [24]=gz
    pipe.InitBuffer(b_iin, 16 * sizeof(int32_t)); // [0]=ia/cnt, [8]=ib
    pipe.InitBuffer(b_iout, 16 * sizeof(int32_t));// [0]=ia, [8]=ib

    auto rad_ub = b_rad.Get<float>(), radok_ub = b_radok.Get<float>();
    auto sx_ub = b_sx.Get<float>(), sy_ub = b_sy.Get<float>(), sz_ub = b_sz.Get<float>();
    auto ameta_ub = b_ameta.Get<int32_t>();
    auto bm_ub = b_bm.Get<uint32_t>();
    auto ga_ub = b_ga.Get<int32_t>(), gb_ub = b_gb.Get<int32_t>();
    auto pm_ub = b_pm.Get<uint8_t>();
    auto pmh_ub = b_pmh.Get<half>();
    auto pid_ub = b_pid.Get<int32_t>();
    auto dx_ub = b_dx.Get<float>(), dy_ub = b_dy.Get<float>(), dz_ub = b_dz.Get<float>();
    auto rs_ub = b_rs.Get<float>(), tmp_ub = b_tmp.Get<float>(), z256_ub = b_z256.Get<float>();
    auto m256_ub = b_m256.Get<uint8_t>();
    auto red_ub = b_red.Get<float>();
    auto fin_ub = b_fin.Get<float>(), fout_ub = b_fout.Get<float>();
    auto iin_ub = b_iin.Get<int32_t>(), iout_ub = b_iout.Get<int32_t>();

    AscendC::Duplicate(z256_ub, 0.0f, 256);
    dma_load(rad_ub, g_rad, 0, g16);
    dma_load(fin_ub, g_w, 0, 1);
    if (N_GP > 0) {
        dma_load(ga_ub, g_ga, 0, N_GP);
        dma_load(gb_ub, g_gb, 0, N_GP);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    float w_val = fin_ub.GetValue(0);
    for (int32_t i = 0; i < g16; ++i) {
        radok_ub.SetValue(i, rad_ub.GetValue(i) >= 0.0f ? 1.0f : 0.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

    for (int32_t st = bid; st < n_states; st += bnum) {
        if (st != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        dma_load(iin_ub, g_cnt, st, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        int32_t cnt = iin_ub.GetValue(0);

        if (cnt <= 0) {
            fout_ub.SetValue(0, 0.0f);
            iout_ub.SetValue(0, -1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            dma_store(g_od, fout_ub, st, 1);
            if (COMPUTE_GRAD) {
                dma_store(g_hia, iout_ub, st, 1);
                dma_store(g_hib, iout_ub, st, 1);
                dma_store(g_hg, fout_ub, 0 * n_states + st, 1);
                dma_store(g_hg, fout_ub, 1 * n_states + st, 1);
                dma_store(g_hg, fout_ub, 2 * n_states + st, 1);
            }
            continue;
        }

        // Load ENTIRE state's sph_n3g [3, g16] ONCE into UB (zero per-pair sphere reloads!)
        int32_t base = st * (3 * g16);
        bool use_ameta = (cnt <= K_MAX);
        dma_load(sx_ub, g_n3g, base + 0 * g16, g16);
        dma_load(sy_ub, g_n3g, base + 1 * g16, g16);
        dma_load(sz_ub, g_n3g, base + 2 * g16, g16);
        if (use_ameta) {
            dma_load(ameta_ub, g_ameta, st * K_MAX, cnt);
        } else {
            dma_load(bm_ub, g_bm, st * NW_AL, NW_AL);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        float best_gain = 0.0f;
        int32_t best_pid = n_pairs;
        int32_t n_iters = use_ameta ? cnt : N_GP;

        for (int32_t it = 0; it < n_iters; ++it) {
            if (BINARY_EARLY && (!COMPUTE_GRAD) && best_gain > 0.0f) {
                break;
            }
            int32_t gp0 = 0, ga0 = 0, gb0 = 0;
            if (use_ameta) {
                int32_t mv = ameta_ub.GetValue(it);
                gp0 = mv >> 12;
                ga0 = (mv >> 6) & 63;
                gb0 = mv & 63;
            } else {
                uint32_t wv = bm_ub.GetValue(it >> 5);
                if (((wv >> (it & 31)) & 1u) == 0u) continue;
                gp0 = it;
                ga0 = ga_ub.GetValue(gp0);
                gb0 = gb_ub.GetValue(gp0);
            }

            if (!COMPLETE_BIPARTITE) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                dma_load(pm_ub, g_pm, gp0 * 256, 256);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            }

            int32_t ia0 = ga0 * 16;
            int32_t ib0 = gb0 * 16;
            auto bx = sx_ub[ib0], by = sy_ub[ib0], bz = sz_ub[ib0];
            auto rb = rad_ub[ib0], rbok = radok_ub[ib0];

            // Build 16x16 pairwise diffs in UB (zero GM loads!)
            for (int32_t i = 0; i < 16; ++i) {
                int32_t row = i * 16;
                float ar = rad_ub.GetValue(ia0 + i);
                if (ar < 0.0f) {
                    AscendC::Duplicate(rs_ub[row], 0.0f, 16);
                    AscendC::Duplicate(dx_ub[row], 1.0e10f, 16);
                    AscendC::Duplicate(dy_ub[row], 0.0f, 16);
                    AscendC::Duplicate(dz_ub[row], 0.0f, 16);
                } else {
                    float ax = sx_ub.GetValue(ia0 + i);
                    float ay = sy_ub.GetValue(ia0 + i);
                    float az = sz_ub.GetValue(ia0 + i);
                    AscendC::Adds(dx_ub[row], bx, -ax, 16);
                    AscendC::Adds(dy_ub[row], by, -ay, 16);
                    AscendC::Adds(dz_ub[row], bz, -az, 16);
                    AscendC::Adds(rs_ub[row], rb, ar, 16);
                    AscendC::Mul(rs_ub[row], rs_ub[row], rbok, 16);
                }
            }
            AscendC::Mul(dx_ub, dx_ub, dx_ub, 256);
            AscendC::Mul(dy_ub, dy_ub, dy_ub, 256);
            AscendC::Mul(dz_ub, dz_ub, dz_ub, 256);
            AscendC::Add(dx_ub, dx_ub, dy_ub, 256);
            AscendC::Add(dx_ub, dx_ub, dz_ub, 256);
            AscendC::Mul(rs_ub, rs_ub, rs_ub, 256);
            AscendC::Sub(tmp_ub, rs_ub, dx_ub, 256);

            // Mask invalid b-spheres (rbok == 0 -> rs == 0 -> tmp <= 0 already, exact mask for pm)
            for (int32_t i = 0; i < 16; ++i) {
                if (rad_ub.GetValue(ia0 + i) >= 0.0f) {
                    AscendC::Mul(tmp_ub[i * 16], tmp_ub[i * 16], rbok, 16);
                } else {
                    AscendC::Duplicate(tmp_ub[i * 16], 0.0f, 16);
                }
            }
            if (!COMPLETE_BIPARTITE) {
                AscendC::Cast(pmh_ub, pm_ub, AscendC::RoundMode::CAST_NONE, 256);
                AscendC::CompareScalar(m256_ub, pmh_ub, static_cast<half>(0.0f), AscendC::CMPMODE::NE, 256);
                AscendC::Select(tmp_ub, m256_ub, tmp_ub, z256_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 256);
            }

            // Fast Vector 256 -> 64 -> 1 max reduction (skips 256-iter scalar scan when no improvement!)
            AscendC::Max(dx_ub, tmp_ub, tmp_ub[64], 64);
            AscendC::Max(dy_ub, tmp_ub[128], tmp_ub[192], 64);
            AscendC::Max(dx_ub, dx_ub, dy_ub, 64);
            AscendC::WholeReduceMax<float>(red_ub, dx_ub, 64, 1, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            float tile_max = red_ub.GetValue(0);

            if (tile_max > 0.0f && (tile_max > best_gain || (COMPUTE_GRAD && tile_max == best_gain))) {
                if (!COMPUTE_GRAD) {
                    best_gain = tile_max;
                } else {
                    // Load gp_pid ONLY on actual improving/tying tile!
                    dma_load(pid_ub, g_pid, gp0 * 256, 256);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    if (tile_max > best_gain) {
                        best_gain = tile_max;
                        best_pid = n_pairs;
                    }
                    for (int32_t idx = 0; idx < 256; ++idx) {
                        if (tmp_ub.GetValue(idx) == best_gain) {
                            int32_t cand_pid = pid_ub.GetValue(idx);
                            if (cand_pid < best_pid) best_pid = cand_pid;
                        }
                    }
                }
            }
        }

        fout_ub.SetValue(0, 0.5f * w_val * best_gain);
        if (COMPUTE_GRAD) {
            if (best_gain > 0.0f && best_pid < n_pairs) {
                dma_load(iin_ub, g_pa, best_pid, 1);
                dma_load(iin_ub[8], g_pb, best_pid, 1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                int32_t ia = iin_ub.GetValue(0);
                int32_t ib = iin_ub.GetValue(8);

                int32_t sn = S * n_states;
                dma_load(fin_ub[0], g_sxyz, 0 * sn + ia * n_states + st, 1);
                dma_load(fin_ub[8], g_sxyz, 0 * sn + ib * n_states + st, 1);
                dma_load(fin_ub[16], g_sxyz, 1 * sn + ia * n_states + st, 1);
                dma_load(fin_ub[24], g_sxyz, 1 * sn + ib * n_states + st, 1);
                dma_load(fin_ub[32], g_sxyz, 2 * sn + ia * n_states + st, 1);
                dma_load(fin_ub[40], g_sxyz, 2 * sn + ib * n_states + st, 1);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

                iout_ub.SetValue(0, ia);
                iout_ub.SetValue(8, ib);
                fout_ub.SetValue(8, (fin_ub.GetValue(8) - fin_ub.GetValue(0)) * w_val);
                fout_ub.SetValue(16, (fin_ub.GetValue(24) - fin_ub.GetValue(16)) * w_val);
                fout_ub.SetValue(24, (fin_ub.GetValue(40) - fin_ub.GetValue(32)) * w_val);
            } else {
                iout_ub.SetValue(0, -1);
                iout_ub.SetValue(8, -1);
                fout_ub.SetValue(8, 0.0f);
                fout_ub.SetValue(16, 0.0f);
                fout_ub.SetValue(24, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            dma_store(g_od, fout_ub, st, 1);
            dma_store(g_hia, iout_ub, st, 1);
            dma_store(g_hib, iout_ub[8], st, 1);
            dma_store(g_hg, fout_ub[8], 0 * n_states + st, 1);
            dma_store(g_hg, fout_ub[16], 1 * n_states + st, 1);
            dma_store(g_hg, fout_ub[24], 2 * n_states + st, 1);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            dma_store(g_od, fout_ub, st, 1);
        }
    }
#endif
}

extern "C" int64_t call_g1_s23_opt40_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t sph_n3g_addr,
    uint64_t rad_g16_addr,
    uint64_t sph_xyz_addr,
    uint64_t active_meta_addr,
    uint64_t hit_cnt_addr,
    uint64_t bmask_addr,
    uint64_t gp_ga_addr,
    uint64_t gp_gb_addr,
    uint64_t gp_pmask_addr,
    uint64_t gp_pid_addr,
    uint64_t pa_all_addr,
    uint64_t pb_all_addr,
    uint64_t weight_addr,
    uint64_t out_dist_addr,
    uint64_t hit_ia_addr,
    uint64_t hit_ib_addr,
    uint64_t hit_g_addr,
    int32_t n_states,
    int32_t n_pairs,
    int32_t S,
    int32_t G,
    int32_t N_GP,
    int32_t NW_AL,
    int32_t K_MAX,
    int32_t BINARY_EARLY,
    int32_t COMPLETE_BIPARTITE,
    int32_t COMPUTE_GRAD
) {
    g1_s23_opt40_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_n3g_addr),
        reinterpret_cast<GM_ADDR>(rad_g16_addr),
        reinterpret_cast<GM_ADDR>(sph_xyz_addr),
        reinterpret_cast<GM_ADDR>(active_meta_addr),
        reinterpret_cast<GM_ADDR>(hit_cnt_addr),
        reinterpret_cast<GM_ADDR>(bmask_addr),
        reinterpret_cast<GM_ADDR>(gp_ga_addr),
        reinterpret_cast<GM_ADDR>(gp_gb_addr),
        reinterpret_cast<GM_ADDR>(gp_pmask_addr),
        reinterpret_cast<GM_ADDR>(gp_pid_addr),
        reinterpret_cast<GM_ADDR>(pa_all_addr),
        reinterpret_cast<GM_ADDR>(pb_all_addr),
        reinterpret_cast<GM_ADDR>(weight_addr),
        reinterpret_cast<GM_ADDR>(out_dist_addr),
        reinterpret_cast<GM_ADDR>(hit_ia_addr),
        reinterpret_cast<GM_ADDR>(hit_ib_addr),
        reinterpret_cast<GM_ADDR>(hit_g_addr),
        n_states, n_pairs, S, G, N_GP, NW_AL, K_MAX,
        BINARY_EARLY, COMPLETE_BIPARTITE, COMPUTE_GRAD
    );
    return 0;
}
