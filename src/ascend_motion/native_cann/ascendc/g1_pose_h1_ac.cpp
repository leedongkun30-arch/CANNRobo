// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernel for PR #5 OPT 18:
//   g1_pose_h1_fused1d_ac_kernel: Fused H==1 Quadratic Tool Pose + AoS Metric Unpack
//   - 950PR (dav-3510): 128-thread/block Hardware SIMT (1 thread/state, coalesced SoA
//     pose/grad accesses, hardware Sqrt, zero scalar per-goal DMA stalls)
//   - Non-3510 fallback: MTE2/MTE3 DataCopyPad DMA
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t MAX_L = 16;
constexpr int32_t POSE_BN = 32;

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
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_pose_h1_fused1d_vf(
    __gm__ const float* pose_soa,
    __gm__ const float* goal_p,
    __gm__ const float* goal_q,
    __gm__ const int32_t* idxs_goal,
    __gm__ const int32_t* valid_steps,
    __gm__ const float* weights,
    __gm__ const float* pos_m,
    __gm__ const float* rot_m,
    __gm__ const float* pose_tol,
    __gm__ const int32_t* err_frame,
    __gm__ float* out_dist,
    __gm__ float* out_pdist,
    __gm__ float* out_rdist,
    __gm__ int32_t* out_gidx,
    __gm__ float* out_pgrad,
    __gm__ float* out_rgrad,
    int32_t B,
    int32_t L,
    int32_t G
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t b_start = (wid * bnum + bid) * 32 + lane;
    int32_t stride = bnum * 128;

    float wp = weights[0];
    float wq = weights[1];
    float wq_nz = (wq != 0.0f) ? 1.0f : 0.0f;

    for (int32_t b = b_start; b < B; b += stride) {
        int32_t gid = idxs_goal[b];
        bool v_ok = (valid_steps[b] > 0);

        for (int32_t l = 0; l < L; ++l) {
            int32_t lb = l * 7;
            float cpx = pose_soa[(lb + 0) * B + b];
            float cpy = pose_soa[(lb + 1) * B + b];
            float cpz = pose_soa[(lb + 2) * B + b];
            float cqw = pose_soa[(lb + 3) * B + b];
            float cqx = pose_soa[(lb + 4) * B + b];
            float cqy = pose_soa[(lb + 5) * B + b];
            float cqz = pose_soa[(lb + 6) * B + b];
            float cq2 = cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz;
            float inv_cq2 = 2.0f / (cq2 > 1.0e-30f ? cq2 : 1.0e-30f);

            const __gm__ float* tp = &pos_m[l * 9];
            const __gm__ float* tr = &rot_m[l * 9];
            float tp00 = tp[0], tp01 = tp[1], tp02 = tp[2];
            float tp10 = tp[3], tp11 = tp[4], tp12 = tp[5];
            float tp20 = tp[6], tp21 = tp[7], tp22 = tp[8];
            float tr00 = tr[0], tr01 = tr[1], tr02 = tr[2];
            float tr10 = tr[3], tr11 = tr[4], tr12 = tr[5];
            float tr20 = tr[6], tr21 = tr[7], tr22 = tr[8];
            float tol_p = pose_tol[l * 2 + 0];
            float tol_r = pose_tol[l * 2 + 1];
            float w_gf = (err_frame[l] == 1) ? 1.0f : 0.0f;
            float w_ngf = 1.0f - w_gf;
            float rot_tr = tr00 + tr11 + tr22;
            float pos_tr = tp00 + tp11 + tp22;
            bool active = v_ok && ((pos_tr + rot_tr) > 0.0f);

            float best_score = 3.402823466e38f;
            float best_cp = 0.0f, best_cq = 0.0f, best_dp = 0.0f, best_dq = 0.0f;
            float best_fpx = 0.0f, best_fpy = 0.0f, best_fpz = 0.0f;
            float best_gqw = 0.0f, best_gqx = 0.0f, best_gqy = 0.0f, best_gqz = 0.0f;
            int32_t best_gidx = 0;

            for (int32_t g_idx = 0; g_idx < G; ++g_idx) {
                int32_t gh = (gid * L + l) * G + g_idx;
                float gpx = goal_p[gh * 3 + 0];
                float gpy = goal_p[gh * 3 + 1];
                float gpz = goal_p[gh * 3 + 2];
                float gqw = goal_q[gh * 4 + 0];
                float gqx = goal_q[gh * 4 + 1];
                float gqy = goal_q[gh * 4 + 2];
                float gqz = goal_q[gh * 4 + 3];

                float iqw = gqw, iqx = -gqx, iqy = -gqy, iqz = -gqz;
                float k_s = 2.0f * iqw * iqw - 1.0f;
                float kg_s = 2.0f * gqw * gqw - 1.0f;

                float dx0 = cpx - gpx, dy0 = cpy - gpy, dz0 = cpz - gpz;
                float dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0;
                float crx = iqy * dz0 - iqz * dy0;
                float cry = iqz * dx0 - iqx * dz0;
                float crz = iqx * dy0 - iqy * dx0;
                float dx_gf = dx0 * k_s + iqx * (2.0f * dot_iv) + (2.0f * iqw) * crx;
                float dy_gf = dy0 * k_s + iqy * (2.0f * dot_iv) + (2.0f * iqw) * cry;
                float dz_gf = dz0 * k_s + iqz * (2.0f * dot_iv) + (2.0f * iqw) * crz;
                float dx = w_gf * dx_gf + w_ngf * dx0;
                float dy = w_gf * dy_gf + w_ngf * dy0;
                float dz = w_gf * dz_gf + w_ngf * dz0;

                float rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz);
                float rx_a = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy);
                float ry_a = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz);
                float rz_a = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx);

                float rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz);
                float rx_b = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy);
                float ry_b = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz);
                float rz_b = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx);

                float rw_raw = w_gf * rw_a + w_ngf * rw_b;
                float rvx_raw = w_gf * rx_a + w_ngf * rx_b;
                float rvy_raw = w_gf * ry_a + w_ngf * ry_b;
                float rvz_raw = w_gf * rz_a + w_ngf * rz_b;

                float mdx = tp00 * dx + tp01 * dy + tp02 * dz;
                float mdy = tp10 * dx + tp11 * dy + tp12 * dz;
                float mdz = tp20 * dx + tp21 * dy + tp22 * dz;
                float pos_sq_raw = dx * mdx + dy * mdy + dz * mdz;
                bool pos_nan = (pos_sq_raw != pos_sq_raw);
                float pos_sq = pos_nan ? pos_sq_raw : (pos_sq_raw > 0.0f ? pos_sq_raw : 0.0f);
                float dist_p_raw = AscendC::Simt::Sqrt(pos_sq);
                bool live_pos = dist_p_raw > tol_p;
                float cost_p = (active && pos_nan) ? pos_sq_raw : ((active && live_pos) ? (0.5f * wp * pos_sq) : 0.0f);
                float dist_p = (active && pos_nan) ? pos_sq_raw : ((active && live_pos) ? dist_p_raw : 0.0f);
                float gpx_l = live_pos ? (wp * mdx) : 0.0f;
                float gpy_l = live_pos ? (wp * mdy) : 0.0f;
                float gpz_l = live_pos ? (wp * mdz) : 0.0f;

                float rn2 = rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw;
                float rnrm = AscendC::Simt::Sqrt(rn2);
                if (rnrm < 1.0e-20f) rnrm = 1.0e-20f;
                float inv_rn = 1.0f / rnrm;
                float rw = rw_raw * inv_rn, rvx = rvx_raw * inv_rn, rvy = rvy_raw * inv_rn, rvz = rvz_raw * inv_rn;
                float first = (rvx != 0.0f) ? rvx : ((rvy != 0.0f) ? rvy : rvz);
                if ((rw < 0.0f) || (rw == 0.0f && first < 0.0f)) {
                    rw = -rw; rvx = -rvx; rvy = -rvy; rvz = -rvz;
                }

                float ex = 2.0f * rvx, ey = 2.0f * rvy, ez = 2.0f * rvz;
                float mex = tr00 * ex + tr01 * ey + tr02 * ez;
                float mey = tr10 * ex + tr11 * ey + tr12 * ez;
                float mez = tr20 * ex + tr21 * ey + tr22 * ez;
                float rot_sq_raw = ex * mex + ey * mey + ez * mez;
                bool rot_nan = (rot_sq_raw != rot_sq_raw);
                float rot_sq = rot_nan ? rot_sq_raw : (rot_sq_raw > 0.0f ? rot_sq_raw : 0.0f);
                float dist_q_raw = AscendC::Simt::Sqrt(rot_sq);
                bool live_rot = (dist_q_raw > tol_r) && (rot_tr > 0.0f) && (wq_nz > 0.5f);
                float cost_q = (active && rot_nan) ? rot_sq_raw : ((active && live_rot) ? (wq * rot_sq) : 0.0f);
                float dist_q = (active && rot_nan) ? rot_sq_raw : ((active && live_rot) ? dist_q_raw : 0.0f);

                float gx_r = 2.0f * wq * mex, gy_r = 2.0f * wq * mey, gz_r = 2.0f * wq * mez;
                float ax_g = live_rot ? (rw * gx_r + (rvy * gz_r - rvz * gy_r)) : 0.0f;
                float ay_g = live_rot ? (rw * gy_r + (rvz * gx_r - rvx * gz_r)) : 0.0f;
                float az_g = live_rot ? (rw * gz_r + (rvx * gy_r - rvy * gx_r)) : 0.0f;

                float dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l;
                float gpx_r = gpx_l * kg_s + gqx * (2.0f * dp_g) + (2.0f * gqw) * (gqy * gpz_l - gqz * gpy_l);
                float gpy_r = gpy_l * kg_s + gqy * (2.0f * dp_g) + (2.0f * gqw) * (gqz * gpx_l - gqx * gpz_l);
                float gpz_r = gpz_l * kg_s + gqz * (2.0f * dp_g) + (2.0f * gqw) * (gqx * gpy_l - gqy * gpx_l);
                float fpx = active ? (w_gf * gpx_r + w_ngf * gpx_l) : 0.0f;
                float fpy = active ? (w_gf * gpy_r + w_ngf * gpy_l) : 0.0f;
                float fpz = active ? (w_gf * gpz_r + w_ngf * gpz_l) : 0.0f;

                float da_g = gqx * ax_g + gqy * ay_g + gqz * az_g;
                float ax_r = ax_g * kg_s + gqx * (2.0f * da_g) + (2.0f * gqw) * (gqy * az_g - gqz * ay_g);
                float ay_r = ay_g * kg_s + gqy * (2.0f * da_g) + (2.0f * gqw) * (gqz * ax_g - gqx * az_g);
                float az_r = az_g * kg_s + gqz * (2.0f * da_g) + (2.0f * gqw) * (gqx * ay_g - gqy * ax_g);
                float fax = w_gf * ax_r + w_ngf * ax_g;
                float fay = w_gf * ay_r + w_ngf * ay_g;
                float faz = w_gf * az_r + w_ngf * az_g;

                float gqw_o = active ? (-(fax * cqx + fay * cqy + faz * cqz) * inv_cq2) : 0.0f;
                float gqx_o = active ? ((fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2) : 0.0f;
                float gqy_o = active ? ((fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2) : 0.0f;
                float gqz_o = active ? ((faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2) : 0.0f;

                float score = cost_p + cost_q;
                if (g_idx == 0 || score < best_score) {
                    best_score = score;
                    best_cp = cost_p; best_cq = cost_q;
                    best_dp = dist_p; best_dq = dist_q;
                    best_fpx = fpx; best_fpy = fpy; best_fpz = fpz;
                    best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o;
                    best_gidx = g_idx;
                }
            }

            out_pgrad[(l * 3 + 0) * B + b] = best_fpx;
            out_pgrad[(l * 3 + 1) * B + b] = best_fpy;
            out_pgrad[(l * 3 + 2) * B + b] = best_fpz;
            out_rgrad[(l * 4 + 0) * B + b] = best_gqw;
            out_rgrad[(l * 4 + 1) * B + b] = best_gqx;
            out_rgrad[(l * 4 + 2) * B + b] = best_gqy;
            out_rgrad[(l * 4 + 3) * B + b] = best_gqz;

            int32_t bl = b * L + l;
            out_pdist[bl] = best_dp;
            out_rdist[bl] = best_dq;
            out_gidx[bl] = active ? best_gidx : 0;
            out_dist[bl * 2 + 0] = best_cp;
            out_dist[bl * 2 + 1] = best_cq;
        }
    }
}
#endif

} // namespace

extern "C" __global__ __vector__ void g1_pose_h1_fused1d_ac_kernel(
    GM_ADDR pose_soa_addr,    // [L*7, B]
    GM_ADDR goal_p_addr,      // [NG, 1, L, G, 3]
    GM_ADDR goal_q_addr,      // [NG, 1, L, G, 4]
    GM_ADDR idxs_goal_addr,   // [B] int32
    GM_ADDR valid_steps_addr, // [B] int32
    GM_ADDR weights_addr,     // [2]
    GM_ADDR pos_m_addr,       // [2*L, 9]
    GM_ADDR rot_m_addr,       // [2*L, 9]
    GM_ADDR pose_tol_addr,    // [2*L, 2]
    GM_ADDR err_frame_addr,   // [L] int32
    GM_ADDR out_dist_addr,    // [B, L, 2]
    GM_ADDR out_pdist_addr,   // [B, L]
    GM_ADDR out_rdist_addr,   // [B, L]
    GM_ADDR out_gidx_addr,    // [B, L] int32
    GM_ADDR out_pgrad_addr,   // [L*3, B]
    GM_ADDR out_rgrad_addr,   // [L*4, B]
    int32_t B,
    int32_t L,
    int32_t G
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_g1_pose_h1_fused1d_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(pose_soa_addr),
        reinterpret_cast<__gm__ const float*>(goal_p_addr),
        reinterpret_cast<__gm__ const float*>(goal_q_addr),
        reinterpret_cast<__gm__ const int32_t*>(idxs_goal_addr),
        reinterpret_cast<__gm__ const int32_t*>(valid_steps_addr),
        reinterpret_cast<__gm__ const float*>(weights_addr),
        reinterpret_cast<__gm__ const float*>(pos_m_addr),
        reinterpret_cast<__gm__ const float*>(rot_m_addr),
        reinterpret_cast<__gm__ const float*>(pose_tol_addr),
        reinterpret_cast<__gm__ const int32_t*>(err_frame_addr),
        reinterpret_cast<__gm__ float*>(out_dist_addr),
        reinterpret_cast<__gm__ float*>(out_pdist_addr),
        reinterpret_cast<__gm__ float*>(out_rdist_addr),
        reinterpret_cast<__gm__ int32_t*>(out_gidx_addr),
        reinterpret_cast<__gm__ float*>(out_pgrad_addr),
        reinterpret_cast<__gm__ float*>(out_rgrad_addr),
        B, L, G
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t n_tiles = (B + POSE_BN - 1) / POSE_BN;
    int32_t L_AL = ((L + 7) / 8) * 8;
    if (L_AL < 8) L_AL = 8;

    AscendC::GlobalTensor<float> g_pose, g_gp, g_gq, g_w, g_pm, g_rm, g_tol;
    AscendC::GlobalTensor<float> g_od, g_opd, g_ord, g_opg, g_org;
    AscendC::GlobalTensor<int32_t> g_gid, g_vstep, g_ef, g_ogidx;

    g_pose.SetGlobalBuffer((__gm__ float*)pose_soa_addr);
    g_gp.SetGlobalBuffer((__gm__ float*)goal_p_addr);
    g_gq.SetGlobalBuffer((__gm__ float*)goal_q_addr);
    g_gid.SetGlobalBuffer((__gm__ int32_t*)idxs_goal_addr);
    g_vstep.SetGlobalBuffer((__gm__ int32_t*)valid_steps_addr);
    g_w.SetGlobalBuffer((__gm__ float*)weights_addr);
    g_pm.SetGlobalBuffer((__gm__ float*)pos_m_addr);
    g_rm.SetGlobalBuffer((__gm__ float*)rot_m_addr);
    g_tol.SetGlobalBuffer((__gm__ float*)pose_tol_addr);
    g_ef.SetGlobalBuffer((__gm__ int32_t*)err_frame_addr);
    g_od.SetGlobalBuffer((__gm__ float*)out_dist_addr);
    g_opd.SetGlobalBuffer((__gm__ float*)out_pdist_addr);
    g_ord.SetGlobalBuffer((__gm__ float*)out_rdist_addr);
    g_ogidx.SetGlobalBuffer((__gm__ int32_t*)out_gidx_addr);
    g_opg.SetGlobalBuffer((__gm__ float*)out_pgrad_addr);
    g_org.SetGlobalBuffer((__gm__ float*)out_rgrad_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_w, b_pm, b_rm, b_tol, b_ef;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_gid, b_vs, b_pose, b_gp, b_gq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pgrad, b_rgrad, b_od, b_opd, b_ord, b_ogidx;

    pipe.InitBuffer(b_w, 8 * sizeof(float));
    pipe.InitBuffer(b_pm, MAX_L * 16 * sizeof(float));
    pipe.InitBuffer(b_rm, MAX_L * 16 * sizeof(float));
    pipe.InitBuffer(b_tol, MAX_L * 4 * sizeof(float));
    pipe.InitBuffer(b_ef, L_AL * sizeof(int32_t));
    pipe.InitBuffer(b_gid, POSE_BN * sizeof(int32_t));
    pipe.InitBuffer(b_vs, POSE_BN * sizeof(int32_t));
    pipe.InitBuffer(b_pose, 7 * POSE_BN * sizeof(float));
    pipe.InitBuffer(b_gp, 8 * sizeof(float));
    pipe.InitBuffer(b_gq, 8 * sizeof(float));
    pipe.InitBuffer(b_pgrad, 3 * POSE_BN * sizeof(float));
    pipe.InitBuffer(b_rgrad, 4 * POSE_BN * sizeof(float));
    pipe.InitBuffer(b_od, POSE_BN * MAX_L * 2 * sizeof(float));
    pipe.InitBuffer(b_opd, POSE_BN * MAX_L * sizeof(float));
    pipe.InitBuffer(b_ord, POSE_BN * MAX_L * sizeof(float));
    pipe.InitBuffer(b_ogidx, POSE_BN * MAX_L * sizeof(int32_t));

    auto w_ub = b_w.Get<float>();
    auto pm_ub = b_pm.Get<float>();
    auto rm_ub = b_rm.Get<float>();
    auto tol_ub = b_tol.Get<float>();
    auto ef_ub = b_ef.Get<int32_t>();
    auto gid_ub = b_gid.Get<int32_t>();
    auto vs_ub = b_vs.Get<int32_t>();
    auto pose_ub = b_pose.Get<float>();
    auto gp_ub = b_gp.Get<float>();
    auto gq_ub = b_gq.Get<float>();
    auto pg_ub = b_pgrad.Get<float>();
    auto rg_ub = b_rgrad.Get<float>();
    auto od_ub = b_od.Get<float>();
    auto opd_ub = b_opd.Get<float>();
    auto ord_ub = b_ord.Get<float>();
    auto ogidx_ub = b_ogidx.Get<int32_t>();

    dma_load(w_ub, g_w, 0, 2);
    dma_load(pm_ub, g_pm, 0, L * 9);
    dma_load(rm_ub, g_rm, 0, L * 9);
    dma_load(tol_ub, g_tol, 0, L * 2);
    dma_load(ef_ub, g_ef, 0, L);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    float wp = w_ub.GetValue(0);
    float wq = w_ub.GetValue(1);
    float wq_nz = (wq != 0.0f) ? 1.0f : 0.0f;

    float pos_m_loc[MAX_L * 9], rot_m_loc[MAX_L * 9], tol_loc[MAX_L * 2];
    float w_gf_loc[MAX_L];
    for (int32_t l = 0; l < L; ++l) {
        for (int32_t k = 0; k < 9; ++k) {
            pos_m_loc[l * 9 + k] = pm_ub.GetValue(l * 9 + k);
            rot_m_loc[l * 9 + k] = rm_ub.GetValue(l * 9 + k);
        }
        tol_loc[l * 2 + 0] = tol_ub.GetValue(l * 2 + 0);
        tol_loc[l * 2 + 1] = tol_ub.GetValue(l * 2 + 1);
        w_gf_loc[l] = (ef_ub.GetValue(l) == 1) ? 1.0f : 0.0f;
    }

    for (int32_t t = bid; t < n_tiles; t += bnum) {
        int32_t b0 = t * POSE_BN;
        int32_t bn = (B - b0) < POSE_BN ? (B - b0) : POSE_BN;
        dma_load(gid_ub, g_gid, b0, bn);
        dma_load(vs_ub, g_vstep, b0, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (int32_t l = 0; l < L; ++l) {
            int32_t lb = l * 7;
            for (int32_t c = 0; c < 7; ++c) {
                dma_load(pose_ub[c * POSE_BN], g_pose, (lb + c) * B + b0, bn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

            const float* tp = &pos_m_loc[l * 9];
            const float* tr = &rot_m_loc[l * 9];
            float tp00 = tp[0], tp01 = tp[1], tp02 = tp[2];
            float tp10 = tp[3], tp11 = tp[4], tp12 = tp[5];
            float tp20 = tp[6], tp21 = tp[7], tp22 = tp[8];
            float tr00 = tr[0], tr01 = tr[1], tr02 = tr[2];
            float tr10 = tr[3], tr11 = tr[4], tr12 = tr[5];
            float tr20 = tr[6], tr21 = tr[7], tr22 = tr[8];
            float tol_p = tol_loc[l * 2 + 0];
            float tol_r = tol_loc[l * 2 + 1];
            float w_gf = w_gf_loc[l];
            float w_ngf = 1.0f - w_gf;
            float rot_tr = tr00 + tr11 + tr22;
            float pos_tr = tp00 + tp11 + tp22;
            bool link_en = (pos_tr + rot_tr) > 0.0f;

            for (int32_t bi = 0; bi < bn; ++bi) {
                int32_t gid = gid_ub.GetValue(bi);
                bool active = (vs_ub.GetValue(bi) > 0) && link_en;

                float cpx = pose_ub.GetValue(0 * POSE_BN + bi);
                float cpy = pose_ub.GetValue(1 * POSE_BN + bi);
                float cpz = pose_ub.GetValue(2 * POSE_BN + bi);
                float cqw = pose_ub.GetValue(3 * POSE_BN + bi);
                float cqx = pose_ub.GetValue(4 * POSE_BN + bi);
                float cqy = pose_ub.GetValue(5 * POSE_BN + bi);
                float cqz = pose_ub.GetValue(6 * POSE_BN + bi);
                float cq2 = cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz;
                float inv_cq2 = 2.0f / (cq2 > 1.0e-30f ? cq2 : 1.0e-30f);

                float best_score = 3.402823466e38f;
                float best_cp = 0.0f, best_cq = 0.0f, best_dp = 0.0f, best_dq = 0.0f;
                float best_fpx = 0.0f, best_fpy = 0.0f, best_fpz = 0.0f;
                float best_gqw = 0.0f, best_gqx = 0.0f, best_gqy = 0.0f, best_gqz = 0.0f;
                int32_t best_gidx = 0;

                for (int32_t g_idx = 0; g_idx < G; ++g_idx) {
                    int32_t gh = (gid * L + l) * G + g_idx;
                    dma_load(gp_ub, g_gp, gh * 3, 3);
                    dma_load(gq_ub, g_gq, gh * 4, 4);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

                    float gpx = gp_ub.GetValue(0), gpy = gp_ub.GetValue(1), gpz = gp_ub.GetValue(2);
                    float gqw = gq_ub.GetValue(0), gqx = gq_ub.GetValue(1), gqy = gq_ub.GetValue(2), gqz = gq_ub.GetValue(3);

                    float iqw = gqw, iqx = -gqx, iqy = -gqy, iqz = -gqz;
                    float k_s = 2.0f * iqw * iqw - 1.0f;
                    float kg_s = 2.0f * gqw * gqw - 1.0f;

                    float dx0 = cpx - gpx, dy0 = cpy - gpy, dz0 = cpz - gpz;
                    float dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0;
                    float crx = iqy * dz0 - iqz * dy0;
                    float cry = iqz * dx0 - iqx * dz0;
                    float crz = iqx * dy0 - iqy * dx0;
                    float dx_gf = dx0 * k_s + iqx * (2.0f * dot_iv) + (2.0f * iqw) * crx;
                    float dy_gf = dy0 * k_s + iqy * (2.0f * dot_iv) + (2.0f * iqw) * cry;
                    float dz_gf = dz0 * k_s + iqz * (2.0f * dot_iv) + (2.0f * iqw) * crz;
                    float dx = w_gf * dx_gf + w_ngf * dx0;
                    float dy = w_gf * dy_gf + w_ngf * dy0;
                    float dz = w_gf * dz_gf + w_ngf * dz0;

                    float rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz);
                    float rx_a = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy);
                    float ry_a = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz);
                    float rz_a = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx);

                    float rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz);
                    float rx_b = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy);
                    float ry_b = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz);
                    float rz_b = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx);

                    float rw_raw = w_gf * rw_a + w_ngf * rw_b;
                    float rvx_raw = w_gf * rx_a + w_ngf * rx_b;
                    float rvy_raw = w_gf * ry_a + w_ngf * ry_b;
                    float rvz_raw = w_gf * rz_a + w_ngf * rz_b;

                    float mdx = tp00 * dx + tp01 * dy + tp02 * dz;
                    float mdy = tp10 * dx + tp11 * dy + tp12 * dz;
                    float mdz = tp20 * dx + tp21 * dy + tp22 * dz;
                    float pos_sq_raw = dx * mdx + dy * mdy + dz * mdz;
                    bool pos_nan = (pos_sq_raw != pos_sq_raw);
                    float pos_sq = pos_nan ? pos_sq_raw : (pos_sq_raw > 0.0f ? pos_sq_raw : 0.0f);
                    float dist_p_raw = __sqrtf(pos_sq);
                    bool live_pos = dist_p_raw > tol_p;
                    float cost_p = (active && pos_nan) ? pos_sq_raw : ((active && live_pos) ? (0.5f * wp * pos_sq) : 0.0f);
                    float dist_p = (active && pos_nan) ? pos_sq_raw : ((active && live_pos) ? dist_p_raw : 0.0f);
                    float gpx_l = live_pos ? (wp * mdx) : 0.0f;
                    float gpy_l = live_pos ? (wp * mdy) : 0.0f;
                    float gpz_l = live_pos ? (wp * mdz) : 0.0f;

                    float rn2 = rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw;
                    float rnrm = __sqrtf(rn2);
                    if (rnrm < 1.0e-20f) rnrm = 1.0e-20f;
                    float inv_rn = 1.0f / rnrm;
                    float rw = rw_raw * inv_rn, rvx = rvx_raw * inv_rn, rvy = rvy_raw * inv_rn, rvz = rvz_raw * inv_rn;
                    float first = (rvx != 0.0f) ? rvx : ((rvy != 0.0f) ? rvy : rvz);
                    if ((rw < 0.0f) || (rw == 0.0f && first < 0.0f)) {
                        rw = -rw; rvx = -rvx; rvy = -rvy; rvz = -rvz;
                    }

                    float ex = 2.0f * rvx, ey = 2.0f * rvy, ez = 2.0f * rvz;
                    float mex = tr00 * ex + tr01 * ey + tr02 * ez;
                    float mey = tr10 * ex + tr11 * ey + tr12 * ez;
                    float mez = tr20 * ex + tr21 * ey + tr22 * ez;
                    float rot_sq_raw = ex * mex + ey * mey + ez * mez;
                    bool rot_nan = (rot_sq_raw != rot_sq_raw);
                    float rot_sq = rot_nan ? rot_sq_raw : (rot_sq_raw > 0.0f ? rot_sq_raw : 0.0f);
                    float dist_q_raw = __sqrtf(rot_sq);
                    bool live_rot = (dist_q_raw > tol_r) && (rot_tr > 0.0f) && (wq_nz > 0.5f);
                    float cost_q = (active && rot_nan) ? rot_sq_raw : ((active && live_rot) ? (wq * rot_sq) : 0.0f);
                    float dist_q = (active && rot_nan) ? rot_sq_raw : ((active && live_rot) ? dist_q_raw : 0.0f);

                    float gx_r = 2.0f * wq * mex, gy_r = 2.0f * wq * mey, gz_r = 2.0f * wq * mez;
                    float ax_g = live_rot ? (rw * gx_r + (rvy * gz_r - rvz * gy_r)) : 0.0f;
                    float ay_g = live_rot ? (rw * gy_r + (rvz * gx_r - rvx * gz_r)) : 0.0f;
                    float az_g = live_rot ? (rw * gz_r + (rvx * gy_r - rvy * gx_r)) : 0.0f;

                    float dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l;
                    float gpx_r = gpx_l * kg_s + gqx * (2.0f * dp_g) + (2.0f * gqw) * (gqy * gpz_l - gqz * gpy_l);
                    float gpy_r = gpy_l * kg_s + gqy * (2.0f * dp_g) + (2.0f * gqw) * (gqz * gpx_l - gqx * gpz_l);
                    float gpz_r = gpz_l * kg_s + gqz * (2.0f * dp_g) + (2.0f * gqw) * (gqx * gpy_l - gqy * gpx_l);
                    float fpx = active ? (w_gf * gpx_r + w_ngf * gpx_l) : 0.0f;
                    float fpy = active ? (w_gf * gpy_r + w_ngf * gpy_l) : 0.0f;
                    float fpz = active ? (w_gf * gpz_r + w_ngf * gpz_l) : 0.0f;

                    float da_g = gqx * ax_g + gqy * ay_g + gqz * az_g;
                    float ax_r = ax_g * kg_s + gqx * (2.0f * da_g) + (2.0f * gqw) * (gqy * az_g - gqz * ay_g);
                    float ay_r = ay_g * kg_s + gqy * (2.0f * da_g) + (2.0f * gqw) * (gqz * ax_g - gqx * az_g);
                    float az_r = az_g * kg_s + gqz * (2.0f * da_g) + (2.0f * gqw) * (gqx * ay_g - gqy * ax_g);
                    float fax = w_gf * ax_r + w_ngf * ax_g;
                    float fay = w_gf * ay_r + w_ngf * ay_g;
                    float faz = w_gf * az_r + w_ngf * az_g;

                    float gqw_o = active ? (-(fax * cqx + fay * cqy + faz * cqz) * inv_cq2) : 0.0f;
                    float gqx_o = active ? ((fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2) : 0.0f;
                    float gqy_o = active ? ((fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2) : 0.0f;
                    float gqz_o = active ? ((faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2) : 0.0f;

                    float score = cost_p + cost_q;
                    if (g_idx == 0 || score < best_score) {
                        best_score = score;
                        best_cp = cost_p; best_cq = cost_q;
                        best_dp = dist_p; best_dq = dist_q;
                        best_fpx = fpx; best_fpy = fpy; best_fpz = fpz;
                        best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o;
                        best_gidx = g_idx;
                    }
                }

                pg_ub.SetValue(0 * POSE_BN + bi, best_fpx);
                pg_ub.SetValue(1 * POSE_BN + bi, best_fpy);
                pg_ub.SetValue(2 * POSE_BN + bi, best_fpz);
                rg_ub.SetValue(0 * POSE_BN + bi, best_gqw);
                rg_ub.SetValue(1 * POSE_BN + bi, best_gqx);
                rg_ub.SetValue(2 * POSE_BN + bi, best_gqy);
                rg_ub.SetValue(3 * POSE_BN + bi, best_gqz);

                opd_ub.SetValue(bi * L + l, best_dp);
                ord_ub.SetValue(bi * L + l, best_dq);
                ogidx_ub.SetValue(bi * L + l, active ? best_gidx : 0);
                od_ub.SetValue((bi * L + l) * 2 + 0, best_cp);
                od_ub.SetValue((bi * L + l) * 2 + 1, best_cq);
            }

            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            for (int32_t c = 0; c < 3; ++c) {
                dma_store(g_opg, pg_ub[c * POSE_BN], (l * 3 + c) * B + b0, bn);
            }
            for (int32_t c = 0; c < 4; ++c) {
                dma_store(g_org, rg_ub[c * POSE_BN], (l * 4 + c) * B + b0, bn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_opd, opd_ub, b0 * L, bn * L);
        dma_store(g_ord, ord_ub, b0 * L, bn * L);
        dma_store(g_ogidx, ogidx_ub, b0 * L, bn * L);
        dma_store(g_od, od_ub, b0 * L * 2, bn * L * 2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}

extern "C" int64_t call_g1_pose_h1_fused1d_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t pose_soa_addr,
    uint64_t goal_p_addr,
    uint64_t goal_q_addr,
    uint64_t idxs_goal_addr,
    uint64_t valid_steps_addr,
    uint64_t weights_addr,
    uint64_t pos_m_addr,
    uint64_t rot_m_addr,
    uint64_t pose_tol_addr,
    uint64_t err_frame_addr,
    uint64_t out_dist_addr,
    uint64_t out_pdist_addr,
    uint64_t out_rdist_addr,
    uint64_t out_gidx_addr,
    uint64_t out_pgrad_addr,
    uint64_t out_rgrad_addr,
    int32_t B,
    int32_t L,
    int32_t G
) {
    g1_pose_h1_fused1d_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(pose_soa_addr),
        reinterpret_cast<GM_ADDR>(goal_p_addr),
        reinterpret_cast<GM_ADDR>(goal_q_addr),
        reinterpret_cast<GM_ADDR>(idxs_goal_addr),
        reinterpret_cast<GM_ADDR>(valid_steps_addr),
        reinterpret_cast<GM_ADDR>(weights_addr),
        reinterpret_cast<GM_ADDR>(pos_m_addr),
        reinterpret_cast<GM_ADDR>(rot_m_addr),
        reinterpret_cast<GM_ADDR>(pose_tol_addr),
        reinterpret_cast<GM_ADDR>(err_frame_addr),
        reinterpret_cast<GM_ADDR>(out_dist_addr),
        reinterpret_cast<GM_ADDR>(out_pdist_addr),
        reinterpret_cast<GM_ADDR>(out_rdist_addr),
        reinterpret_cast<GM_ADDR>(out_gidx_addr),
        reinterpret_cast<GM_ADDR>(out_pgrad_addr),
        reinterpret_cast<GM_ADDR>(out_rgrad_addr),
        B, L, G
    );
    return 0;
}
