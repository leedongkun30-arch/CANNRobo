// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #4 B-spline / TimeOpt / Wave4 hot paths:
//   1. k5a_bspline_pack_ctrl_ac_kernel  (K5a B-spline pack_ctrl, Axpy + batched DMA)
//   2. k11_required_dt_ac_kernel        (K11a IRLS required_dt, 2D-DMA + Vector Abs/Mul/Max/WholeReduceMax)
//   3. k14b_tool_pose_conv_err_ac_kernel(K14b ToolPose convergence errors, Vector Compare+Select)
//   4. k14c_l2_dist_ac_kernel           (K14c L2Dist forward + grad, Vector Sub/Mul/Select + WholeReduceSum)
//   5. k14d_sc_binary_ac_kernel         (K14d-sc SelfCollision convert_to_binary, 256-wide SIMD)
// All GM accesses use MTE2/MTE3 DataCopyPad DMA.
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

__aicore__ inline float vec_reduce_max_exact(
    AscendC::LocalTensor<float>& vec,
    AscendC::LocalTensor<float>& red,
    int32_t n
) {
    if (n <= 64) {
        AscendC::WholeReduceMax<float>(red, vec, n, 1, 1, 1, 8);
    } else {
        for (int32_t off = 64; off < n; off += 64) {
            int32_t cnt = (n - off) < 64 ? (n - off) : 64;
            AscendC::Max(vec, vec, vec[off], cnt);
        }
        AscendC::WholeReduceMax<float>(red, vec, 64, 1, 1, 1, 8);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return red.GetValue(0);
}

__aicore__ inline float vec_reduce_sum_exact(
    AscendC::LocalTensor<float>& vec,
    AscendC::LocalTensor<float>& scratch,
    AscendC::LocalTensor<float>& red,
    int32_t n
) {
    if (n <= 64) {
        AscendC::WholeReduceSum<float>(red, vec, n, 1, 1, 1, 8);
    } else {
        AscendC::Adds(scratch, vec, 0.0f, 64);
        for (int32_t off = 64; off < n; off += 64) {
            int32_t cnt = (n - off) < 64 ? (n - off) : 64;
            AscendC::Add(scratch, scratch, vec[off], cnt);
        }
        AscendC::WholeReduceSum<float>(red, scratch, 64, 1, 1, 1, 8);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    return red.GetValue(0);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k5a_bspline_pack_ctrl_vf(
    __gm__ const float* u,
    __gm__ const float* sp, __gm__ const float* sv, __gm__ const float* sa, __gm__ const float* sj,
    __gm__ const float* gp, __gm__ const float* gv, __gm__ const float* ga, __gm__ const float* gj,
    __gm__ const int32_t* sidx, __gm__ const int32_t* gidx, __gm__ const float* tdt,
    __gm__ const uint8_t* imp, __gm__ const float* bcoeff,
    __gm__ float* cmat, __gm__ float* odt, __gm__ float* ikdt, __gm__ float* impf,
    int32_t B, int32_t K, int32_t D, int32_t SUP, int32_t INTERVALS
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t m_ctrl = K + 2 * SUP;
    int32_t total = m_ctrl * D;
    int32_t bd_stride = B * D;

    for (int32_t b = bid; b < B; b += bnum) {
        int32_t s_row = sidx[b];
        int32_t g_row = gidx[b];
        float dt = tdt[g_row];
        float w_imp = (imp[g_row] != 0) ? 1.0f : 0.0f;
        float w_nimp = 1.0f - w_imp;
        float kdt = (dt > 1.0e-6f ? dt : 1.0e-6f) * static_cast<float>(INTERVALS);
        float kdt2 = kdt * kdt;
        float kdt3 = kdt2 * kdt;

        if (tid == 0) {
            odt[b] = dt;
            ikdt[b] = 1.0f / kdt;
            impf[b] = w_imp;
        }

        int32_t s_off = s_row * D;
        int32_t g_off = g_row * D;
        int32_t col_off = b * D;
        for (int32_t idx = tid; idx < total; idx += 128) {
            int32_t row = idx / D;
            int32_t d = idx - row * D;
            float val;
            if (row < SUP) {
                float c1 = bcoeff[0 * SUP + row];
                float c2 = bcoeff[1 * SUP + row];
                float c3 = bcoeff[2 * SUP + row];
                val = sp[s_off + d]
                    + (c1 * kdt) * sv[s_off + d]
                    + (c2 * kdt2) * sa[s_off + d]
                    + (c3 * kdt3) * sj[s_off + d];
            } else if (row < SUP + K) {
                int32_t k = row - SUP;
                val = u[(b * K + k) * D + d];
            } else {
                int32_t s = row - (SUP + K);
                float c1 = bcoeff[0 * SUP + s];
                float c2 = bcoeff[1 * SUP + s];
                float c3 = bcoeff[2 * SUP + s];
                float g_val = gp[g_off + d]
                    + (c1 * kdt) * gv[g_off + d]
                    + (c2 * kdt2) * ga[g_off + d]
                    + (c3 * kdt3) * gj[g_off + d];
                float ul = u[(b * K + (K - 1)) * D + d];
                val = g_val * w_imp + ul * w_nimp;
            }
            cmat[row * bd_stride + col_off + d] = val;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k11_required_dt_vf(
    __gm__ const float* v, __gm__ const float* a, __gm__ const float* j,
    __gm__ const float* mv, __gm__ const float* ma, __gm__ const float* mj,
    __gm__ const float* dt, __gm__ float* out,
    float dt_scale_f, int32_t DT_IS_SCALAR, int32_t B, int32_t H, int32_t D
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t n_hd = H * D;
    int32_t w_stride = bnum * 4;

    for (int32_t b = bid * 4 + wid; b < B; b += w_stride) {
        int32_t base = b * n_hd;
        float vm = 0.0f, am = 0.0f, jm = 0.0f;
        for (int32_t idx = lane; idx < n_hd; idx += 32) {
            int32_t d = idx % D;
            float xv = v[base + idx]; if (xv < 0.0f) xv = -xv;
            float xa = a[base + idx]; if (xa < 0.0f) xa = -xa;
            float xj = j[base + idx]; if (xj < 0.0f) xj = -xj;
            float rv = xv / mv[d];
            float ra = xa / ma[d];
            float rj = xj / mj[d];
            if (rv > vm) vm = rv;
            if (ra > am) am = ra;
            if (rj > jm) jm = rj;
        }
        for (int32_t mask = 16; mask > 0; mask >>= 1) {
            float ov = AscendC::Simt::WarpShflXorSync(vm, mask); if (ov > vm) vm = ov;
            float oa = AscendC::Simt::WarpShflXorSync(am, mask); if (oa > am) am = oa;
            float oj = AscendC::Simt::WarpShflXorSync(jm, mask); if (oj > jm) jm = oj;
        }
        if (lane == 0) {
            float ac = AscendC::Simt::Sqrt(am);
            float sh = 0.0f;
            if (jm > 0.0f) {
                union { float f; uint32_t u; } cv;
                cv.f = jm;
                cv.u = cv.u / 3u + 0x2a517d3cu;
                float y = cv.f;
                for (int it = 0; it < 4; ++it) {
                    y = (2.0f * y + jm / (y * y)) * 0.3333333432674408f;
                }
                sh = y;
            }
            float sc = vm > ac ? vm : ac;
            if (sh > sc) sc = sh;
            out[b] = DT_IS_SCALAR ? (sc * dt_scale_f) : (sc * dt[b] * dt_scale_f);
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k14b_tool_pose_conv_err_vf(
    __gm__ const float* pe, __gm__ const float* re, __gm__ const int32_t* cnts,
    __gm__ const float* tt, __gm__ const float* pt,
    __gm__ float* op, __gm__ float* orot,
    int32_t B, int32_t H, int32_t L
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t hl = H * L;
    for (int32_t b = bid; b < B; b += bnum) {
        int32_t cnt_m1 = cnts[b] - 1;
        int32_t base = b * hl;
        for (int32_t idx = tid; idx < hl; idx += 128) {
            int32_t h = idx / L;
            int32_t l = idx - h * L;
            bool is_term = (h == cnt_m1);
            float tp = is_term ? tt[2 * l + 0] : pt[2 * l + 0];
            float tr = is_term ? tt[2 * l + 1] : pt[2 * l + 1];
            float pv = pe[base + idx];
            float rv = re[base + idx];
            op[base + idx] = (pv > tp) ? pv : 0.0f;
            orot[base + idx] = (rv > tr) ? rv : 0.0f;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k14d_sc_binary_vf(
    __gm__ const float* inp, __gm__ float* out, int32_t N
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t stride = bnum * 128;
    for (int32_t i = bid * 128 + tid; i < N; i += stride) {
        float x = inp[i];
        if (x > 1.0f) x = 1.0f;
        out[i] = (x > 0.0f) ? (x + 1.0f) : x;
    }
}
#endif

} // namespace

// =============================================================================
// K5a: B-spline pack_ctrl (950PR SIMT + Vector SIMD fallback)
// =============================================================================
extern "C" __global__ __vector__ void k5a_bspline_pack_ctrl_ac_kernel(
    GM_ADDR u_addr,
    GM_ADDR s_pos_addr, GM_ADDR s_vel_addr, GM_ADDR s_acc_addr, GM_ADDR s_jrk_addr,
    GM_ADDR g_pos_addr, GM_ADDR g_vel_addr, GM_ADDR g_acc_addr, GM_ADDR g_jrk_addr,
    GM_ADDR start_idx_addr, GM_ADDR goal_idx_addr, GM_ADDR traj_dt_addr,
    GM_ADDR implicit_addr, GM_ADDR bcoeff_addr,
    GM_ADDR c_mat_addr, GM_ADDR out_dt_addr, GM_ADDR inv_kdt_addr, GM_ADDR imp_f32_addr,
    int32_t B, int32_t K, int32_t D, int32_t SUP, int32_t INTERVALS
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k5a_bspline_pack_ctrl_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(u_addr),
        reinterpret_cast<__gm__ const float*>(s_pos_addr), reinterpret_cast<__gm__ const float*>(s_vel_addr),
        reinterpret_cast<__gm__ const float*>(s_acc_addr), reinterpret_cast<__gm__ const float*>(s_jrk_addr),
        reinterpret_cast<__gm__ const float*>(g_pos_addr), reinterpret_cast<__gm__ const float*>(g_vel_addr),
        reinterpret_cast<__gm__ const float*>(g_acc_addr), reinterpret_cast<__gm__ const float*>(g_jrk_addr),
        reinterpret_cast<__gm__ const int32_t*>(start_idx_addr), reinterpret_cast<__gm__ const int32_t*>(goal_idx_addr),
        reinterpret_cast<__gm__ const float*>(traj_dt_addr), reinterpret_cast<__gm__ const uint8_t*>(implicit_addr),
        reinterpret_cast<__gm__ const float*>(bcoeff_addr),
        reinterpret_cast<__gm__ float*>(c_mat_addr), reinterpret_cast<__gm__ float*>(out_dt_addr),
        reinterpret_cast<__gm__ float*>(inv_kdt_addr), reinterpret_cast<__gm__ float*>(imp_f32_addr),
        B, K, D, SUP, INTERVALS
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;
    int32_t bd_stride = B * D;
    int32_t U_BLK = K < 16 ? K : 16;

    AscendC::GlobalTensor<float> g_u, g_sp, g_sv, g_sa, g_sj, g_gp, g_gv, g_ga, g_gj;
    AscendC::GlobalTensor<float> g_tdt, g_bc, g_cmat, g_odt, g_ikdt, g_impf;
    AscendC::GlobalTensor<int32_t> g_sidx, g_gidx;
    AscendC::GlobalTensor<uint8_t> g_imp;

    g_u.SetGlobalBuffer((__gm__ float*)u_addr);
    g_sp.SetGlobalBuffer((__gm__ float*)s_pos_addr);
    g_sv.SetGlobalBuffer((__gm__ float*)s_vel_addr);
    g_sa.SetGlobalBuffer((__gm__ float*)s_acc_addr);
    g_sj.SetGlobalBuffer((__gm__ float*)s_jrk_addr);
    g_gp.SetGlobalBuffer((__gm__ float*)g_pos_addr);
    g_gv.SetGlobalBuffer((__gm__ float*)g_vel_addr);
    g_ga.SetGlobalBuffer((__gm__ float*)g_acc_addr);
    g_gj.SetGlobalBuffer((__gm__ float*)g_jrk_addr);
    g_sidx.SetGlobalBuffer((__gm__ int32_t*)start_idx_addr);
    g_gidx.SetGlobalBuffer((__gm__ int32_t*)goal_idx_addr);
    g_tdt.SetGlobalBuffer((__gm__ float*)traj_dt_addr);
    g_imp.SetGlobalBuffer((__gm__ uint8_t*)implicit_addr);
    g_bc.SetGlobalBuffer((__gm__ float*)bcoeff_addr);
    g_cmat.SetGlobalBuffer((__gm__ float*)c_mat_addr);
    g_odt.SetGlobalBuffer((__gm__ float*)out_dt_addr);
    g_ikdt.SetGlobalBuffer((__gm__ float*)inv_kdt_addr);
    g_impf.SetGlobalBuffer((__gm__ float*)imp_f32_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sp, b_sv, b_sa, b_sj, b_gp, b_gv, b_ga, b_gj;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_ul, b_out_s, b_out_g, b_ubuf, b_bc, b_f, b_i, b_u8;
    pipe.InitBuffer(b_sp, D_AL * sizeof(float));
    pipe.InitBuffer(b_sv, D_AL * sizeof(float));
    pipe.InitBuffer(b_sa, D_AL * sizeof(float));
    pipe.InitBuffer(b_sj, D_AL * sizeof(float));
    pipe.InitBuffer(b_gp, D_AL * sizeof(float));
    pipe.InitBuffer(b_gv, D_AL * sizeof(float));
    pipe.InitBuffer(b_ga, D_AL * sizeof(float));
    pipe.InitBuffer(b_gj, D_AL * sizeof(float));
    pipe.InitBuffer(b_ul, D_AL * sizeof(float));
    pipe.InitBuffer(b_out_s, SUP * D_AL * sizeof(float));
    pipe.InitBuffer(b_out_g, SUP * D_AL * sizeof(float));
    pipe.InitBuffer(b_ubuf, U_BLK * D_AL * sizeof(float));
    pipe.InitBuffer(b_bc, 32 * sizeof(float));
    pipe.InitBuffer(b_f, 32 * sizeof(float));   // [0]=dt_in, [8]=odt, [16]=ikdt, [24]=impf
    pipe.InitBuffer(b_i, 16 * sizeof(int32_t)); // [0]=s_row, [8]=g_row
    pipe.InitBuffer(b_u8, 32 * sizeof(uint8_t));

    auto sp_ub = b_sp.Get<float>(), sv_ub = b_sv.Get<float>(), sa_ub = b_sa.Get<float>(), sj_ub = b_sj.Get<float>();
    auto gp_ub = b_gp.Get<float>(), gv_ub = b_gv.Get<float>(), ga_ub = b_ga.Get<float>(), gj_ub = b_gj.Get<float>();
    auto ul_ub = b_ul.Get<float>(), outs_ub = b_out_s.Get<float>(), outg_ub = b_out_g.Get<float>();
    auto ubuf_ub = b_ubuf.Get<float>(), bc_ub = b_bc.Get<float>(), f_ub = b_f.Get<float>();
    auto i_ub = b_i.Get<int32_t>();
    auto u8_ub = b_u8.Get<uint8_t>();

    dma_load(bc_ub, g_bc, 0, 3 * SUP);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    float c1[8], c2[8], c3[8];
    for (int32_t s = 0; s < SUP; ++s) {
        c1[s] = bc_ub.GetValue(0 * SUP + s);
        c2[s] = bc_ub.GetValue(1 * SUP + s);
        c3[s] = bc_ub.GetValue(2 * SUP + s);
    }

    for (int32_t b = bid; b < B; b += bnum) {
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        dma_load(i_ub, g_sidx, b, 1);
        dma_load(i_ub[8], g_gidx, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        int32_t s_row = i_ub.GetValue(0);
        int32_t g_row = i_ub.GetValue(8);

        int32_t s_off = s_row * D;
        int32_t g_off = g_row * D;
        dma_load(f_ub, g_tdt, g_row, 1);
        dma_load(u8_ub, g_imp, g_row, 1);
        dma_load(sp_ub, g_sp, s_off, D);
        dma_load(sv_ub, g_sv, s_off, D);
        dma_load(sa_ub, g_sa, s_off, D);
        dma_load(sj_ub, g_sj, s_off, D);
        dma_load(gp_ub, g_gp, g_off, D);
        dma_load(gv_ub, g_gv, g_off, D);
        dma_load(ga_ub, g_ga, g_off, D);
        dma_load(gj_ub, g_gj, g_off, D);
        dma_load(ul_ub, g_u, (b * K + (K - 1)) * D, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        float dt = f_ub.GetValue(0);
        float w_imp = (u8_ub.GetValue(0) != 0) ? 1.0f : 0.0f;
        float w_nimp = 1.0f - w_imp;
        float kdt = (dt > 1.0e-6f ? dt : 1.0e-6f) * static_cast<float>(INTERVALS);
        float kdt2 = kdt * kdt;
        float kdt3 = kdt2 * kdt;

        f_ub.SetValue(8, dt);
        f_ub.SetValue(16, 1.0f / kdt);
        f_ub.SetValue(24, w_imp);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_odt, f_ub[8], b, 1);
        dma_store(g_ikdt, f_ub[16], b, 1);
        dma_store(g_impf, f_ub[24], b, 1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Muls(sv_ub, sv_ub, kdt, D);
        AscendC::Muls(sa_ub, sa_ub, kdt2, D);
        AscendC::Muls(sj_ub, sj_ub, kdt3, D);
        AscendC::Muls(gv_ub, gv_ub, kdt, D);
        AscendC::Muls(ga_ub, ga_ub, kdt2, D);
        AscendC::Muls(gj_ub, gj_ub, kdt3, D);

        for (int32_t s = 0; s < SUP; ++s) {
            auto os = outs_ub[s * D_AL];
            AscendC::Adds(os, sp_ub, 0.0f, D);
            AscendC::Axpy(os, sv_ub, c1[s], D);
            AscendC::Axpy(os, sa_ub, c2[s], D);
            AscendC::Axpy(os, sj_ub, c3[s], D);

            auto og = outg_ub[s * D_AL];
            AscendC::Adds(og, gp_ub, 0.0f, D);
            AscendC::Axpy(og, gv_ub, c1[s], D);
            AscendC::Axpy(og, ga_ub, c2[s], D);
            AscendC::Axpy(og, gj_ub, c3[s], D);
            AscendC::Muls(og, og, w_imp, D);
            AscendC::Axpy(og, ul_ub, w_nimp, D);
        }

        int32_t col_off = b * D;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        for (int32_t s = 0; s < SUP; ++s) {
            dma_store(g_cmat, outs_ub[s * D_AL], s * bd_stride + col_off, D);
            dma_store(g_cmat, outg_ub[s * D_AL], (SUP + K + s) * bd_stride + col_off, D);
        }

        for (int32_t k0 = 0; k0 < K; k0 += U_BLK) {
            int32_t kn = (K - k0) < U_BLK ? (K - k0) : U_BLK;
            if (k0 > 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            }
            dma_load_strided_f32(ubuf_ub, g_u, (b * K + k0) * D, static_cast<uint16_t>(kn), D, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            for (int32_t kk = 0; kk < kn; ++kk) {
                dma_store(g_cmat, ubuf_ub[kk * D_AL], (SUP + k0 + kk) * bd_stride + col_off, D);
            }
        }
    }
#endif
}

extern "C" int64_t call_k5a_bspline_pack_ctrl_ac(
    uint32_t blockDim, void* stream,
    uint64_t u_addr,
    uint64_t s_pos_addr, uint64_t s_vel_addr, uint64_t s_acc_addr, uint64_t s_jrk_addr,
    uint64_t g_pos_addr, uint64_t g_vel_addr, uint64_t g_acc_addr, uint64_t g_jrk_addr,
    uint64_t start_idx_addr, uint64_t goal_idx_addr, uint64_t traj_dt_addr,
    uint64_t implicit_addr, uint64_t bcoeff_addr,
    uint64_t c_mat_addr, uint64_t out_dt_addr, uint64_t inv_kdt_addr, uint64_t imp_f32_addr,
    int32_t B, int32_t K, int32_t D, int32_t SUP, int32_t INTERVALS
) {
    k5a_bspline_pack_ctrl_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(u_addr),
        reinterpret_cast<GM_ADDR>(s_pos_addr), reinterpret_cast<GM_ADDR>(s_vel_addr),
        reinterpret_cast<GM_ADDR>(s_acc_addr), reinterpret_cast<GM_ADDR>(s_jrk_addr),
        reinterpret_cast<GM_ADDR>(g_pos_addr), reinterpret_cast<GM_ADDR>(g_vel_addr),
        reinterpret_cast<GM_ADDR>(g_acc_addr), reinterpret_cast<GM_ADDR>(g_jrk_addr),
        reinterpret_cast<GM_ADDR>(start_idx_addr), reinterpret_cast<GM_ADDR>(goal_idx_addr),
        reinterpret_cast<GM_ADDR>(traj_dt_addr), reinterpret_cast<GM_ADDR>(implicit_addr),
        reinterpret_cast<GM_ADDR>(bcoeff_addr), reinterpret_cast<GM_ADDR>(c_mat_addr),
        reinterpret_cast<GM_ADDR>(out_dt_addr), reinterpret_cast<GM_ADDR>(inv_kdt_addr),
        reinterpret_cast<GM_ADDR>(imp_f32_addr), B, K, D, SUP, INTERVALS
    );
    return 0;
}

// =============================================================================
// K11a: B-spline IRLS required_dt (950PR SIMT + Vector SIMD fallback)
// =============================================================================
extern "C" __global__ __vector__ void k11_required_dt_ac_kernel(
    GM_ADDR v_addr, GM_ADDR a_addr, GM_ADDR j_addr,
    GM_ADDR mv_addr, GM_ADDR ma_addr, GM_ADDR mj_addr,
    GM_ADDR dt_addr, GM_ADDR out_addr,
    float dt_scale_f,
    int32_t DT_IS_SCALAR,
    int32_t B, int32_t H, int32_t D
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k11_required_dt_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(v_addr), reinterpret_cast<__gm__ const float*>(a_addr),
        reinterpret_cast<__gm__ const float*>(j_addr), reinterpret_cast<__gm__ const float*>(mv_addr),
        reinterpret_cast<__gm__ const float*>(ma_addr), reinterpret_cast<__gm__ const float*>(mj_addr),
        reinterpret_cast<__gm__ const float*>(dt_addr), reinterpret_cast<__gm__ float*>(out_addr),
        dt_scale_f, DT_IS_SCALAR, B, H, D
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D_AL = ((D + 7) / 8) * 8;
    if (D_AL < 8) D_AL = 8;
    int32_t H_BLK = H < 16 ? H : 16;
    if (H_BLK * D_AL > 1024) H_BLK = 1024 / D_AL;
    if (H_BLK < 1) H_BLK = 1;

    AscendC::GlobalTensor<float> g_v, g_a, g_j, g_mv, g_ma, g_mj, g_dt, g_out;
    g_v.SetGlobalBuffer((__gm__ float*)v_addr);
    g_a.SetGlobalBuffer((__gm__ float*)a_addr);
    g_j.SetGlobalBuffer((__gm__ float*)j_addr);
    g_mv.SetGlobalBuffer((__gm__ float*)mv_addr);
    g_ma.SetGlobalBuffer((__gm__ float*)ma_addr);
    g_mj.SetGlobalBuffer((__gm__ float*)mj_addr);
    g_dt.SetGlobalBuffer((__gm__ float*)dt_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_imv, b_ima, b_imj, b_v, b_a, b_j;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_vm, b_am, b_jm, b_f, b_red;
    pipe.InitBuffer(b_imv, D_AL * sizeof(float));
    pipe.InitBuffer(b_ima, D_AL * sizeof(float));
    pipe.InitBuffer(b_imj, D_AL * sizeof(float));
    pipe.InitBuffer(b_v, H_BLK * D_AL * sizeof(float));
    pipe.InitBuffer(b_a, H_BLK * D_AL * sizeof(float));
    pipe.InitBuffer(b_j, H_BLK * D_AL * sizeof(float));
    pipe.InitBuffer(b_vm, D_AL * sizeof(float));
    pipe.InitBuffer(b_am, D_AL * sizeof(float));
    pipe.InitBuffer(b_jm, D_AL * sizeof(float));
    pipe.InitBuffer(b_f, 16 * sizeof(float));
    pipe.InitBuffer(b_red, 8 * sizeof(float));

    auto imv_ub = b_imv.Get<float>(), ima_ub = b_ima.Get<float>(), imj_ub = b_imj.Get<float>();
    auto v_ub = b_v.Get<float>(), a_ub = b_a.Get<float>(), j_ub = b_j.Get<float>();
    auto vm_ub = b_vm.Get<float>(), am_ub = b_am.Get<float>(), jm_ub = b_jm.Get<float>();
    auto f_ub = b_f.Get<float>(), red_ub = b_red.Get<float>();

    dma_load(imv_ub, g_mv, 0, D);
    dma_load(ima_ub, g_ma, 0, D);
    dma_load(imj_ub, g_mj, 0, D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    for (int32_t d = 0; d < D; ++d) {
        imv_ub.SetValue(d, 1.0f / imv_ub.GetValue(d));
        ima_ub.SetValue(d, 1.0f / ima_ub.GetValue(d));
        imj_ub.SetValue(d, 1.0f / imj_ub.GetValue(d));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

    for (int32_t b = bid; b < B; b += bnum) {
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        if (!DT_IS_SCALAR) {
            dma_load(f_ub, g_dt, b, 1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
        }
        AscendC::Duplicate(vm_ub, 0.0f, D_AL);
        AscendC::Duplicate(am_ub, 0.0f, D_AL);
        AscendC::Duplicate(jm_ub, 0.0f, D_AL);

        for (int32_t h0 = 0; h0 < H; h0 += H_BLK) {
            int32_t hn = (H - h0) < H_BLK ? (H - h0) : H_BLK;
            int32_t off = (b * H + h0) * D;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            dma_load_strided_f32(v_ub, g_v, off, static_cast<uint16_t>(hn), D, 0);
            dma_load_strided_f32(a_ub, g_a, off, static_cast<uint16_t>(hn), D, 0);
            dma_load_strided_f32(j_ub, g_j, off, static_cast<uint16_t>(hn), D, 0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            int32_t tot = hn * D_AL;
            AscendC::Abs(v_ub, v_ub, tot);
            AscendC::Abs(a_ub, a_ub, tot);
            AscendC::Abs(j_ub, j_ub, tot);
            for (int32_t k = 0; k < hn; ++k) {
                int32_t ro = k * D_AL;
                AscendC::Max(vm_ub, vm_ub, v_ub[ro], D);
                AscendC::Max(am_ub, am_ub, a_ub[ro], D);
                AscendC::Max(jm_ub, jm_ub, j_ub[ro], D);
            }
        }
        AscendC::Mul(vm_ub, vm_ub, imv_ub, D);
        AscendC::Mul(am_ub, am_ub, ima_ub, D);
        AscendC::Mul(jm_ub, jm_ub, imj_ub, D);
        float sp = vec_reduce_max_exact(vm_ub, red_ub, D);
        float am = vec_reduce_max_exact(am_ub, red_ub, D);
        float jm = vec_reduce_max_exact(jm_ub, red_ub, D);

        float ac = __sqrtf(am);
        float sh = 0.0f;
        if (jm > 0.0f) {
            float jm_safe = jm > 1.0e-30f ? jm : 1.0e-30f;
            for (int32_t i = 0; i < 8; ++i) red_ub.SetValue(i, jm_safe);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            AscendC::Ln(red_ub, red_ub, 8);
            AscendC::Muls(red_ub, red_ub, 0.33333334f, 8);
            AscendC::Exp(red_ub, red_ub, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            sh = red_ub.GetValue(0);
        }
        float sc = sp > ac ? sp : ac;
        if (sh > sc) sc = sh;

        float res = sc * dt_scale_f;
        if (!DT_IS_SCALAR) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
            res = sc * f_ub.GetValue(0) * dt_scale_f;
        }
        f_ub.SetValue(8, res);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_out, f_ub[8], b, 1);
    }
#endif
}

extern "C" int64_t call_k11_required_dt_ac(
    uint32_t blockDim, void* stream,
    uint64_t v_addr, uint64_t a_addr, uint64_t j_addr,
    uint64_t mv_addr, uint64_t ma_addr, uint64_t mj_addr,
    uint64_t dt_addr, uint64_t out_addr,
    float dt_scale_f, int32_t DT_IS_SCALAR, int32_t B, int32_t H, int32_t D
) {
    k11_required_dt_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(v_addr), reinterpret_cast<GM_ADDR>(a_addr),
        reinterpret_cast<GM_ADDR>(j_addr), reinterpret_cast<GM_ADDR>(mv_addr),
        reinterpret_cast<GM_ADDR>(ma_addr), reinterpret_cast<GM_ADDR>(mj_addr),
        reinterpret_cast<GM_ADDR>(dt_addr), reinterpret_cast<GM_ADDR>(out_addr),
        dt_scale_f, DT_IS_SCALAR, B, H, D
    );
    return 0;
}

// =============================================================================
// K14b: Fused ToolPoseCost.get_convergence_errors (950PR SIMT + Vector SIMD fallback)
// =============================================================================
extern "C" __global__ __vector__ void k14b_tool_pose_conv_err_ac_kernel(
    GM_ADDR pos_err_addr, GM_ADDR rot_err_addr, GM_ADDR counts_addr,
    GM_ADDR term_tol_addr, GM_ADDR path_tol_addr,
    GM_ADDR out_pos_addr, GM_ADDR out_rot_addr,
    int32_t B, int32_t H, int32_t L
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k14b_tool_pose_conv_err_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(pos_err_addr), reinterpret_cast<__gm__ const float*>(rot_err_addr),
        reinterpret_cast<__gm__ const int32_t*>(counts_addr), reinterpret_cast<__gm__ const float*>(term_tol_addr),
        reinterpret_cast<__gm__ const float*>(path_tol_addr), reinterpret_cast<__gm__ float*>(out_pos_addr),
        reinterpret_cast<__gm__ float*>(out_rot_addr), B, H, L
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t HL = H * L;
    int32_t HL_AL64 = ((HL + 63) / 64) * 64;
    if (HL_AL64 < 64) HL_AL64 = 64;
    int32_t L2_AL = ((2 * L + 7) / 8) * 8;
    if (L2_AL < 8) L2_AL = 8;

    AscendC::GlobalTensor<float> g_pe, g_re, g_tt, g_pt, g_op, g_or;
    AscendC::GlobalTensor<int32_t> g_cnt;
    g_pe.SetGlobalBuffer((__gm__ float*)pos_err_addr);
    g_re.SetGlobalBuffer((__gm__ float*)rot_err_addr);
    g_cnt.SetGlobalBuffer((__gm__ int32_t*)counts_addr);
    g_tt.SetGlobalBuffer((__gm__ float*)term_tol_addr);
    g_pt.SetGlobalBuffer((__gm__ float*)path_tol_addr);
    g_op.SetGlobalBuffer((__gm__ float*)out_pos_addr);
    g_or.SetGlobalBuffer((__gm__ float*)out_rot_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pe, b_re, b_tp, b_tr, b_z, b_tt, b_pt, b_m, b_i;
    pipe.InitBuffer(b_pe, HL_AL64 * sizeof(float));
    pipe.InitBuffer(b_re, HL_AL64 * sizeof(float));
    pipe.InitBuffer(b_tp, HL_AL64 * sizeof(float));
    pipe.InitBuffer(b_tr, HL_AL64 * sizeof(float));
    pipe.InitBuffer(b_z, HL_AL64 * sizeof(float));
    pipe.InitBuffer(b_tt, L2_AL * sizeof(float));
    pipe.InitBuffer(b_pt, L2_AL * sizeof(float));
    int32_t M_BYTES = (HL_AL64 / 8) < 32 ? 32 : (HL_AL64 / 8);
    pipe.InitBuffer(b_m, M_BYTES * sizeof(uint8_t));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));

    auto pe_ub = b_pe.Get<float>(), re_ub = b_re.Get<float>();
    auto tp_ub = b_tp.Get<float>(), tr_ub = b_tr.Get<float>(), z_ub = b_z.Get<float>();
    auto tt_ub = b_tt.Get<float>(), pt_ub = b_pt.Get<float>();
    auto m_ub = b_m.Get<uint8_t>();
    auto i_ub = b_i.Get<int32_t>();

    AscendC::Duplicate(z_ub, 0.0f, HL_AL64);
    dma_load(tt_ub, g_tt, 0, 2 * L);
    dma_load(pt_ub, g_pt, 0, 2 * L);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    // Pre-populate path tolerance vectors once per core
    for (int32_t h = 0; h < H; ++h) {
        for (int32_t l = 0; l < L; ++l) {
            tp_ub.SetValue(h * L + l, pt_ub.GetValue(2 * l + 0));
            tr_ub.SetValue(h * L + l, pt_ub.GetValue(2 * l + 1));
        }
    }
    int32_t prev_term = -1;

    for (int32_t b = bid; b < B; b += bnum) {
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        dma_load(i_ub, g_cnt, b, 1);
        dma_load(pe_ub, g_pe, b * HL, HL);
        dma_load(re_ub, g_re, b * HL, HL);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        int32_t cnt_m1 = i_ub.GetValue(0) - 1;
        if (cnt_m1 != prev_term) {
            if (prev_term >= 0 && prev_term < H) {
                for (int32_t l = 0; l < L; ++l) {
                    tp_ub.SetValue(prev_term * L + l, pt_ub.GetValue(2 * l + 0));
                    tr_ub.SetValue(prev_term * L + l, pt_ub.GetValue(2 * l + 1));
                }
            }
            if (cnt_m1 >= 0 && cnt_m1 < H) {
                for (int32_t l = 0; l < L; ++l) {
                    tp_ub.SetValue(cnt_m1 * L + l, tt_ub.GetValue(2 * l + 0));
                    tr_ub.SetValue(cnt_m1 * L + l, tt_ub.GetValue(2 * l + 1));
                }
            }
            prev_term = cnt_m1;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        AscendC::Compare(m_ub, pe_ub, tp_ub, AscendC::CMPMODE::GT, HL_AL64);
        AscendC::Select(pe_ub, m_ub, pe_ub, z_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, HL_AL64);
        AscendC::Compare(m_ub, re_ub, tr_ub, AscendC::CMPMODE::GT, HL_AL64);
        AscendC::Select(re_ub, m_ub, re_ub, z_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, HL_AL64);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_op, pe_ub, b * HL, HL);
        dma_store(g_or, re_ub, b * HL, HL);
    }
#endif
}

extern "C" int64_t call_k14b_tool_pose_conv_err_ac(
    uint32_t blockDim, void* stream,
    uint64_t pos_err_addr, uint64_t rot_err_addr, uint64_t counts_addr,
    uint64_t term_tol_addr, uint64_t path_tol_addr,
    uint64_t out_pos_addr, uint64_t out_rot_addr,
    int32_t B, int32_t H, int32_t L
) {
    k14b_tool_pose_conv_err_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(pos_err_addr), reinterpret_cast<GM_ADDR>(rot_err_addr),
        reinterpret_cast<GM_ADDR>(counts_addr), reinterpret_cast<GM_ADDR>(term_tol_addr),
        reinterpret_cast<GM_ADDR>(path_tol_addr), reinterpret_cast<GM_ADDR>(out_pos_addr),
        reinterpret_cast<GM_ADDR>(out_rot_addr), B, H, L
    );
    return 0;
}

// =============================================================================
// K14c: Fused L2Dist forward + grad (Vector Sub/Mul/Select + WholeReduceSum)
// =============================================================================
extern "C" __global__ __aicore__ void k14c_l2_dist_ac_kernel(
    GM_ADDR pos_addr, GM_ADDR target_addr, GM_ADDR tidx_addr,
    GM_ADDR weight_addr, GM_ADDR term_w_addr, GM_ADDR reg_w_addr,
    GM_ADDR out_cost_dof_addr, GM_ADDR out_gp_addr, GM_ADDR out_sum_addr,
    int32_t B, int32_t H, int32_t D, int32_t WRITE_GRAD
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t D_AL64 = ((D + 63) / 64) * 64;
    if (D_AL64 < 64) D_AL64 = 64;
    int32_t H_AL = ((H + 7) / 8) * 8;
    if (H_AL < 8) H_AL = 8;

    AscendC::GlobalTensor<float> g_pos, g_tgt, g_w, g_tw, g_rw, g_ocd, g_ogp, g_osum;
    AscendC::GlobalTensor<int32_t> g_tidx;
    g_pos.SetGlobalBuffer((__gm__ float*)pos_addr);
    g_tgt.SetGlobalBuffer((__gm__ float*)target_addr);
    g_tidx.SetGlobalBuffer((__gm__ int32_t*)tidx_addr);
    g_w.SetGlobalBuffer((__gm__ float*)weight_addr);
    g_tw.SetGlobalBuffer((__gm__ float*)term_w_addr);
    g_rw.SetGlobalBuffer((__gm__ float*)reg_w_addr);
    g_ocd.SetGlobalBuffer((__gm__ float*)out_cost_dof_addr);
    g_ogp.SetGlobalBuffer((__gm__ float*)out_gp_addr);
    g_osum.SetGlobalBuffer((__gm__ float*)out_sum_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_tw, b_rw, b_tw2, b_rw2, b_tgt, b_p, b_c, b_g;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_err, b_tmp, b_scr, b_sum, b_f, b_red, b_i, b_mt, b_mr;
    pipe.InitBuffer(b_tw, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_rw, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_tw2, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_rw2, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_tgt, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_p, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_c, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_g, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_err, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_tmp, D_AL64 * sizeof(float));
    pipe.InitBuffer(b_scr, 64 * sizeof(float));
    pipe.InitBuffer(b_sum, H_AL * sizeof(float));
    pipe.InitBuffer(b_f, 8 * sizeof(float));
    pipe.InitBuffer(b_red, 8 * sizeof(float));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));
    int32_t MD_BYTES = (D_AL64 / 8) < 32 ? 32 : (D_AL64 / 8);
    pipe.InitBuffer(b_mt, MD_BYTES * sizeof(uint8_t));
    pipe.InitBuffer(b_mr, MD_BYTES * sizeof(uint8_t));

    auto tw_ub = b_tw.Get<float>(), rw_ub = b_rw.Get<float>();
    auto tw2_ub = b_tw2.Get<float>(), rw2_ub = b_rw2.Get<float>();
    auto tgt_ub = b_tgt.Get<float>(), p_ub = b_p.Get<float>(), c_ub = b_c.Get<float>(), g_ub = b_g.Get<float>();
    auto err_ub = b_err.Get<float>(), tmp_ub = b_tmp.Get<float>(), scr_ub = b_scr.Get<float>();
    auto sum_ub = b_sum.Get<float>(), f_ub = b_f.Get<float>(), red_ub = b_red.Get<float>();
    auto i_ub = b_i.Get<int32_t>();
    auto mt_ub = b_mt.Get<uint8_t>(), mr_ub = b_mr.Get<uint8_t>();

    AscendC::Duplicate(tw_ub, 0.0f, D_AL64);
    AscendC::Duplicate(rw_ub, 0.0f, D_AL64);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    dma_load(f_ub, g_w, 0, 1);
    dma_load(tw_ub, g_tw, 0, D);
    dma_load(rw_ub, g_rw, 0, D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    float w0 = f_ub.GetValue(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Muls(tw_ub, tw_ub, w0, D);
    AscendC::Muls(rw_ub, rw_ub, w0, D);
    AscendC::Muls(tw2_ub, tw_ub, 2.0f, D);
    AscendC::Muls(rw2_ub, rw_ub, 2.0f, D);
    AscendC::CompareScalar(mt_ub, tw_ub, 0.0f, AscendC::CMPMODE::NE, D_AL64);
    AscendC::CompareScalar(mr_ub, rw_ub, 0.0f, AscendC::CMPMODE::NE, D_AL64);

    for (int32_t b = bid; b < B; b += bnum) {
        if (b != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        dma_load(i_ub, g_tidx, b, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        int32_t tidx = i_ub.GetValue(0);
        dma_load(tgt_ub, g_tgt, tidx * D, D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        for (int32_t h = 0; h < H; ++h) {
            int32_t off = (b * H + h) * D;
            if (h > 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            }
            dma_load(p_ub, g_pos, off, D);
            dma_load(c_ub, g_ocd, off, D);
            if (WRITE_GRAD) dma_load(g_ub, g_ogp, off, D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            bool is_term = (h == H - 1);
            auto sc_ub = is_term ? tw_ub : rw_ub;
            auto sc2_ub = is_term ? tw2_ub : rw2_ub;
            auto m_ub = is_term ? mt_ub : mr_ub;

            AscendC::Sub(err_ub, p_ub, tgt_ub, D);
            AscendC::Mul(tmp_ub, err_ub, err_ub, D);
            AscendC::Mul(tmp_ub, tmp_ub, sc_ub, D);
            AscendC::Select(c_ub, m_ub, tmp_ub, c_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, D_AL64);
            if (WRITE_GRAD) {
                AscendC::Mul(tmp_ub, err_ub, sc2_ub, D);
                AscendC::Select(g_ub, m_ub, tmp_ub, g_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, D_AL64);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store(g_ocd, c_ub, off, D);
            if (WRITE_GRAD) dma_store(g_ogp, g_ub, off, D);

            float s_h = vec_reduce_sum_exact(c_ub, scr_ub, red_ub, D);
            sum_ub.SetValue(h, s_h);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_osum, sum_ub, b * H, H);
    }
}

extern "C" int64_t call_k14c_l2_dist_ac(
    uint32_t blockDim, void* stream,
    uint64_t pos_addr, uint64_t target_addr, uint64_t tidx_addr,
    uint64_t weight_addr, uint64_t term_w_addr, uint64_t reg_w_addr,
    uint64_t out_cost_dof_addr, uint64_t out_gp_addr, uint64_t out_sum_addr,
    int32_t B, int32_t H, int32_t D, int32_t WRITE_GRAD
) {
    k14c_l2_dist_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(pos_addr), reinterpret_cast<GM_ADDR>(target_addr),
        reinterpret_cast<GM_ADDR>(tidx_addr), reinterpret_cast<GM_ADDR>(weight_addr),
        reinterpret_cast<GM_ADDR>(term_w_addr), reinterpret_cast<GM_ADDR>(reg_w_addr),
        reinterpret_cast<GM_ADDR>(out_cost_dof_addr), reinterpret_cast<GM_ADDR>(out_gp_addr),
        reinterpret_cast<GM_ADDR>(out_sum_addr), B, H, D, WRITE_GRAD
    );
    return 0;
}

// =============================================================================
// K14d-sc: SelfCollision convert_to_binary (950PR SIMT + 256-wide SIMD fallback)
// =============================================================================
extern "C" __global__ __vector__ void k14d_sc_binary_ac_kernel(
    GM_ADDR in_addr, GM_ADDR out_addr, int32_t N
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k14d_sc_binary_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(in_addr),
        reinterpret_cast<__gm__ float*>(out_addr),
        N
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t BLK = 256;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t n_tiles = (N + BLK - 1) / BLK;

    AscendC::GlobalTensor<float> g_in, g_out;
    g_in.SetGlobalBuffer((__gm__ float*)in_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_x, b_y, b_out, b_ones, b_m;
    pipe.InitBuffer(b_x, BLK * sizeof(float));
    pipe.InitBuffer(b_y, BLK * sizeof(float));
    pipe.InitBuffer(b_out, BLK * sizeof(float));
    pipe.InitBuffer(b_ones, BLK * sizeof(float));
    pipe.InitBuffer(b_m, (BLK / 8) * sizeof(uint8_t));

    auto x_ub = b_x.Get<float>(), y_ub = b_y.Get<float>(), out_ub = b_out.Get<float>(), ones_ub = b_ones.Get<float>();
    auto m_ub = b_m.Get<uint8_t>();
    AscendC::Duplicate(ones_ub, 1.0f, BLK);
    AscendC::PipeBarrier<PIPE_V>();

    for (int32_t t = bid; t < n_tiles; t += bnum) {
        int32_t off = t * BLK;
        int32_t cnt = (N - off) < BLK ? (N - off) : BLK;
        dma_load(x_ub, g_in, off, cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::Min(x_ub, x_ub, ones_ub, BLK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(y_ub, x_ub, 1.0f, BLK);
        AscendC::CompareScalar(m_ub, x_ub, 0.0f, AscendC::CMPMODE::GT, BLK);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(out_ub, m_ub, y_ub, x_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, BLK);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_out, out_ub, off, cnt);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
    }
#endif
}

extern "C" int64_t call_k14d_sc_binary_ac(
    uint32_t blockDim, void* stream,
    uint64_t in_addr, uint64_t out_addr, int32_t N
) {
    k14d_sc_binary_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(in_addr), reinterpret_cast<GM_ADDR>(out_addr), N
    );
    return 0;
}
