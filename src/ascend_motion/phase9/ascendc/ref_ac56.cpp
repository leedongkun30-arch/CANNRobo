#include "kernel_operator.h"
#include <cstdint>

namespace {

__aicore__ inline bool ac_isfinite(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return (v.u & 0x7f800000u) != 0x7f800000u;
}

__aicore__ inline float scalar_fmax_pos(float x, float fl) {
    return (x >= fl) ? x : fl;
}

__aicore__ inline float scalar_step_bound(float s, float ds) {
    if (ds < 0.0f) {
        float den = (ds > -1.0e-30f) ? -1.0e-30f : ds;
        return -s / den;
    }
    return 1.0e38f;
}

__aicore__ inline void vec_ok_pos_fin(
    AscendC::LocalTensor<uint8_t>& out_mask,
    AscendC::LocalTensor<float>& x,
    AscendC::LocalTensor<uint8_t>& tmp_mask
) {
    AscendC::CompareScalar(out_mask, x, 0.0f, AscendC::CMPMODE::GT, 128);
    AscendC::CompareScalar(tmp_mask, x, 1.0e38f, AscendC::CMPMODE::LT, 128);
    AscendC::And(out_mask.ReinterpretCast<uint16_t>(), out_mask.ReinterpretCast<uint16_t>(), tmp_mask.ReinterpretCast<uint16_t>(), 16);
}

__aicore__ inline void vec_ok_abs1_fin(
    AscendC::LocalTensor<uint8_t>& out_mask,
    AscendC::LocalTensor<float>& x,
    AscendC::LocalTensor<float>& tmp_abs
) {
    AscendC::Abs(tmp_abs, x, 128);
    AscendC::CompareScalar(out_mask, tmp_abs, 1.0f, AscendC::CMPMODE::LT, 128);
}

__aicore__ inline void vec_accum_sym4(
    AscendC::LocalTensor<float>& w,
    AscendC::LocalTensor<float>& v0, AscendC::LocalTensor<float>& v1,
    AscendC::LocalTensor<float>& v2, AscendC::LocalTensor<float>& v3,
    AscendC::LocalTensor<float>& th,
    AscendC::LocalTensor<float>& tmp0, AscendC::LocalTensor<float>& tmp1
) {
    AscendC::Mul(tmp1, w, v0, 128);
    AscendC::Mul(tmp0, tmp1, v0, 128); AscendC::Add(th[0 * 128], th[0 * 128], tmp0, 128);
    AscendC::Mul(tmp1, w, v1, 128);
    AscendC::Mul(tmp0, tmp1, v0, 128); AscendC::Add(th[1 * 128], th[1 * 128], tmp0, 128);
    AscendC::Mul(tmp0, tmp1, v1, 128); AscendC::Add(th[2 * 128], th[2 * 128], tmp0, 128);
    AscendC::Mul(tmp1, w, v2, 128);
    AscendC::Mul(tmp0, tmp1, v0, 128); AscendC::Add(th[3 * 128], th[3 * 128], tmp0, 128);
    AscendC::Mul(tmp0, tmp1, v1, 128); AscendC::Add(th[4 * 128], th[4 * 128], tmp0, 128);
    AscendC::Mul(tmp0, tmp1, v2, 128); AscendC::Add(th[5 * 128], th[5 * 128], tmp0, 128);
    AscendC::Mul(tmp1, w, v3, 128);
    AscendC::Mul(tmp0, tmp1, v0, 128); AscendC::Add(th[6 * 128], th[6 * 128], tmp0, 128);
    AscendC::Mul(tmp0, tmp1, v1, 128); AscendC::Add(th[7 * 128], th[7 * 128], tmp0, 128);
    AscendC::Mul(tmp0, tmp1, v2, 128); AscendC::Add(th[8 * 128], th[8 * 128], tmp0, 128);
    AscendC::Mul(tmp0, tmp1, v3, 128); AscendC::Add(th[9 * 128], th[9 * 128], tmp0, 128);
}

// Fast batch reduction of N contiguous 128-float vectors in src into dst[0..N-1] (0..N-1 fp32 values!)
__aicore__ inline void batch_reduce_sum_128(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& work64,
    uint8_t n_vecs
) {
    AscendC::Add(work64, src, src[64], 64, n_vecs, AscendC::BinaryRepeatParams{1, 1, 1, 8, 16, 16});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum<float>(dst, work64, 64, n_vecs, 1, 1, 8);
}

__aicore__ inline void mte3_store_ub(AscendC::GlobalTensor<float>& gm, int32_t offset, AscendC::LocalTensor<float>& ub, int32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(gm[offset], ub, count);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void mte2_load_ub(AscendC::LocalTensor<float>& ub, AscendC::GlobalTensor<float>& gm, int32_t offset, int32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::DataCopy(ub, gm[offset], count);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
}

__aicore__ inline void mte3_store_i8(AscendC::GlobalTensor<int8_t>& gm, int32_t offset, AscendC::LocalTensor<int8_t> ub, int32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::DataCopy(gm[offset], ub, count);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
}

__aicore__ inline void mte2_load_i8(AscendC::LocalTensor<int8_t> ub, AscendC::GlobalTensor<int8_t>& gm, int32_t offset, int32_t count) {
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::DataCopy(ub, gm[offset], count);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
}

}  // namespace

extern "C" __global__ __aicore__ void timeopt_ac56_solve(
    __gm__ float* base_gm,
    __gm__ float* ctrl_gm,
    __gm__ float* dual_c_gm,
    __gm__ float* best_gm,
    __gm__ int8_t* fixed_gm,
    __gm__ float* best_cost_gm,
    __gm__ int8_t* num_gm,
    __gm__ float* tile_g_val_gm,
    __gm__ float* tile_g_dur_gm,
    __gm__ float* tile_b0_gm,
    __gm__ float* m2_flat_gm,
    __gm__ float* b0_flat_gm,
    __gm__ float* vel_sc_gm,
    __gm__ float* b_tp_gm,
    __gm__ float* b_tm_gm,
    __gm__ float* acc_gm,
    __gm__ float* trq_gm,
    __gm__ float* jrk_gm,
    __gm__ float* jac_jrk_gm,
    __gm__ float* slacks_gm,
    __gm__ float* dual_g_gm,
    __gm__ float* dsdl_gm,
    __gm__ float* dl_c_gm,
    __gm__ float* ws_sh_gm,     // [B * NT * 16]
    __gm__ float* ws_sa_gm,     // [B * NT * 16]
    __gm__ float* ws_steps_gm,  // [B * NT * 8]
    __gm__ float* ws_feas_gm,   // [B * NT * 16]
    __gm__ float* ws_pred_gm,   // [B * 32]
    __gm__ float* ws_corr_gm,   // [B * 32]
    __gm__ float* ws_meta_gm,   // [B * 8]
    int32_t B,
    int32_t ITERS,
    int32_t NT,
    float inv_n_dur,
    float inv_m_tot
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t bid = AscendC::GetBlockIdx();
    int32_t bd = AscendC::GetBlockNum();
    int32_t total_tiles = B * NT;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vbuf, hbuf, mbuf, wbuf;
    pipe.InitBuffer(vbuf, 26 * 128 * sizeof(float));
    pipe.InitBuffer(hbuf, 20 * 128 * sizeof(float)); // th[0..19*128]
    pipe.InitBuffer(mbuf, 8 * 128);
    pipe.InitBuffer(wbuf, 32 * 128 * sizeof(float));

    AscendC::LocalTensor<float> v0 = vbuf.Get<float>(128);
    AscendC::LocalTensor<float> t_m2 = v0[0 * 128];
    AscendC::LocalTensor<float> t_b00 = v0[1 * 128];
    AscendC::LocalTensor<float> t_b01 = v0[2 * 128];
    AscendC::LocalTensor<float> t_b02 = v0[3 * 128];
    AscendC::LocalTensor<float> t_b03 = v0[4 * 128];
    AscendC::LocalTensor<float> t_by = v0[5 * 128];
    AscendC::LocalTensor<float> t_root = v0[6 * 128];
    AscendC::LocalTensor<float> t_rsl = v0[7 * 128];
    AscendC::LocalTensor<float> t_invxr = v0[8 * 128];
    AscendC::LocalTensor<float> t_r0 = v0[9 * 128];
    AscendC::LocalTensor<float> t_r1 = v0[10 * 128];
    AscendC::LocalTensor<float> t_r2 = v0[11 * 128];
    AscendC::LocalTensor<float> t_r3 = v0[12 * 128];
    AscendC::LocalTensor<float> t_s0 = v0[13 * 128];
    AscendC::LocalTensor<float> t_s1 = v0[14 * 128];
    AscendC::LocalTensor<float> t_l0 = v0[15 * 128];
    AscendC::LocalTensor<float> t_l1 = v0[16 * 128];
    AscendC::LocalTensor<float> t_w0 = v0[17 * 128];
    AscendC::LocalTensor<float> t_w1 = v0[18 * 128];
    AscendC::LocalTensor<float> t_w2 = v0[19 * 128];
    AscendC::LocalTensor<float> t_w3 = v0[20 * 128];
    AscendC::LocalTensor<float> t_zeros = v0[21 * 128];
    AscendC::LocalTensor<float> t_ones = v0[22 * 128];
    AscendC::LocalTensor<float> t_inf = v0[23 * 128];
    AscendC::LocalTensor<float> t_ap = v0[24 * 128];
    AscendC::LocalTensor<float> t_ad = v0[25 * 128];

    AscendC::LocalTensor<float> th = hbuf.Get<float>(128);     // th[0..9], t_g[10..13], t_bad[14]
    AscendC::LocalTensor<float> t_g = th[10 * 128];
    AscendC::LocalTensor<float> t_bad = th[14 * 128];
    AscendC::LocalTensor<float> t_pack = th[19 * 128];

    AscendC::LocalTensor<uint8_t> m_m2 = mbuf.Get<uint8_t>(128);
    AscendC::LocalTensor<uint8_t> m_gv = m_m2[128];
    AscendC::LocalTensor<uint8_t> m_gd = m_m2[256];
    AscendC::LocalTensor<uint8_t> m_good = m_m2[384];
    AscendC::LocalTensor<uint8_t> m_a = m_m2[512];
    AscendC::LocalTensor<uint8_t> m_b = m_m2[640];

    AscendC::LocalTensor<float> w_out      = wbuf.Get<float>(128); // [0..2047]
    AscendC::LocalTensor<float> w_work     = w_out[16 * 128];      // [2048..3327] (10*128 = 1280f >= 18*64)
    AscendC::LocalTensor<float> t_meta_all = w_out[26 * 128];
    AscendC::LocalTensor<float> t_ctrl_all = w_out[27 * 128];
    AscendC::LocalTensor<float> t_corr_all = w_out[28 * 128];
    AscendC::LocalTensor<float> w_tmp0     = w_out[29 * 128];
    AscendC::LocalTensor<float> w_tmp1     = w_out[30 * 128];
    AscendC::LocalTensor<float> io_ub      = w_out[31 * 128];

    AscendC::Duplicate<float>(t_zeros, 0.0f, 128);
    AscendC::Duplicate<float>(t_ones, 1.0f, 128);
    AscendC::Duplicate<float>(t_inf, 1.0e38f, 128);

    AscendC::GlobalTensor<float> g_tgval, g_tgdur, g_tb0, g_m2, g_b0f;
    AscendC::GlobalTensor<float> g_vsc, g_btp, g_btm, g_acc, g_trq, g_jrk, g_jj, g_sl, g_dg, g_dsdl, g_dlc;
    AscendC::GlobalTensor<float> g_ctrl, g_dualc, g_best, g_pred, g_corr, g_meta, g_wsh, g_wsa, g_wsteps, g_wfeas;
    AscendC::GlobalTensor<float> g_base, g_bcost;
    AscendC::GlobalTensor<int8_t> g_fixed, g_num;

    g_base.SetGlobalBuffer(base_gm, 64);
    g_bcost.SetGlobalBuffer(best_cost_gm, 64);
    g_fixed.SetGlobalBuffer(fixed_gm, B * 32);
    g_num.SetGlobalBuffer(num_gm, 64);

    g_tgval.SetGlobalBuffer(tile_g_val_gm, NT * 128);
    g_tgdur.SetGlobalBuffer(tile_g_dur_gm, NT * 128);
    g_tb0.SetGlobalBuffer(tile_b0_gm, NT * 4 * 128);
    g_m2.SetGlobalBuffer(m2_flat_gm, NT * 128);
    g_b0f.SetGlobalBuffer(b0_flat_gm, NT * 4 * 128);
    g_vsc.SetGlobalBuffer(vel_sc_gm, total_tiles * 128);
    g_btp.SetGlobalBuffer(b_tp_gm, total_tiles * 128);
    g_btm.SetGlobalBuffer(b_tm_gm, total_tiles * 128);
    g_acc.SetGlobalBuffer(acc_gm, total_tiles * 4 * 128);
    g_trq.SetGlobalBuffer(trq_gm, total_tiles * 4 * 128);
    g_jrk.SetGlobalBuffer(jrk_gm, total_tiles * 4 * 128);
    g_jj.SetGlobalBuffer(jac_jrk_gm, total_tiles * 4 * 128);
    g_sl.SetGlobalBuffer(slacks_gm, total_tiles * 7 * 128);
    g_dg.SetGlobalBuffer(dual_g_gm, total_tiles * 7 * 128);
    g_dsdl.SetGlobalBuffer(dsdl_gm, total_tiles * 7 * 128);
    g_dlc.SetGlobalBuffer(dl_c_gm, total_tiles * 7 * 128);
    g_ctrl.SetGlobalBuffer(ctrl_gm, B * 32);
    g_dualc.SetGlobalBuffer(dual_c_gm, B * 32);
    g_best.SetGlobalBuffer(best_gm, B * 32);
    g_pred.SetGlobalBuffer(ws_pred_gm, B * 32);
    g_corr.SetGlobalBuffer(ws_corr_gm, B * 32);
    g_meta.SetGlobalBuffer(ws_meta_gm, B * 8);
    g_wsh.SetGlobalBuffer(ws_sh_gm, total_tiles * 16);
    g_wsa.SetGlobalBuffer(ws_sa_gm, total_tiles * 16);
    g_wsteps.SetGlobalBuffer(ws_steps_gm, total_tiles * 8);
    g_wfeas.SetGlobalBuffer(ws_feas_gm, total_tiles * 16);

    float base = 1.0f, best_cost = 1.0e38f;
    bool cur_num = true;
    float ctrl[32], dual_c[32], best[32], scale[32], grad[32], pred[32], corr[32], dl_ctrl[32], dd_c[32];
    float l0_arr[32], l1_arr[32], l2_arr[32], l3_arr[32], z_arr[32];
    bool fixed[32];
    bool acc_prev = false;
    float dstep_prev = 0.0f;
    float cur_center = 0.0f;
    float cur_pstep = 0.0f;
    float cur_dstep = 0.0f;

    if (bid < B) {
        int b = bid;
        mte2_load_ub(io_ub, g_base, 0, 64);
        base = io_ub.GetValue(b);
        mte2_load_ub(io_ub, g_bcost, 0, 64);
        best_cost = io_ub.GetValue(b);
        mte2_load_i8(io_ub.ReinterpretCast<int8_t>(), g_num, 0, 64);
        cur_num = (io_ub.ReinterpretCast<int8_t>().GetValue(b) != 0);
        int32_t vb = b * 32;
        mte2_load_ub(io_ub, g_ctrl, vb, 32);
        for (int k = 0; k < 32; ++k) ctrl[k] = io_ub.GetValue(k);
        mte2_load_ub(io_ub, g_dualc, vb, 32);
        for (int k = 0; k < 32; ++k) dual_c[k] = io_ub.GetValue(k);
        mte2_load_ub(io_ub, g_best, vb, 32);
        for (int k = 0; k < 32; ++k) best[k] = io_ub.GetValue(k);
        mte2_load_i8(io_ub.ReinterpretCast<int8_t>(), g_fixed, vb, 32);
        for (int k = 0; k < 32; ++k) fixed[k] = (io_ub.ReinterpretCast<int8_t>().GetValue(k) != 0);

        t_pack.SetValue(0, 0.0f);
        t_pack.SetValue(1, 0.0f);
        t_pack.SetValue(2, 1.0f);
        t_pack.SetValue(3, 0.0f);
        t_pack.SetValue(4, 0.0f);
        t_pack.SetValue(5, 0.0f);
        t_pack.SetValue(6, base);
        t_pack.SetValue(7, 0.0f);
        mte3_store_ub(g_meta, b * 8, t_pack, 8);
    }
    AscendC::SyncAll<true>();

    for (int it = 0; it < ITERS; ++it) {
        // === 1. Parallel Assemble ===
        mte2_load_ub(t_ctrl_all, g_ctrl, 0, B * 32);
        mte2_load_ub(t_meta_all, g_meta, 0, B * 8);

        for (int bt = bid; bt < total_tiles; bt += bd) {
            int b = bt / NT;
            int t = bt - b * NT;
            float y0 = t_ctrl_all.GetValue(b * 32 + t + 0), y1 = t_ctrl_all.GetValue(b * 32 + t + 1);
            float y2 = t_ctrl_all.GetValue(b * 32 + t + 2), y3 = t_ctrl_all.GetValue(b * 32 + t + 3);
            bool do_upd = (it > 0) && (t_meta_all.GetValue(b * 8 + 0) > 0.5f);
            float dstep_p = t_meta_all.GetValue(b * 8 + 1);
            float b_base = t_meta_all.GetValue(b * 8 + 6);

            int32_t tc1 = t * 128, tc4 = t * 4 * 128;
            int32_t bt1 = bt * 128, bt4 = bt * 4 * 128, bt7 = bt * 7 * 128;

            for (int i = 0; i < 15; ++i) {
                AscendC::Duplicate<float>(th[i * 128], 0.0f, 128);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_r0, g_tb0[tc4 + 0 * 128], 128);
            AscendC::DataCopy(t_r1, g_tb0[tc4 + 1 * 128], 128);
            AscendC::DataCopy(t_r2, g_tb0[tc4 + 2 * 128], 128);
            AscendC::DataCopy(t_r3, g_tb0[tc4 + 3 * 128], 128);
            AscendC::DataCopy(t_s0, g_tgval[tc1], 128);
            AscendC::DataCopy(t_s1, g_tgdur[tc1], 128);
            AscendC::DataCopy(t_m2, g_m2[tc1], 128);
            AscendC::DataCopy(t_b00, g_b0f[tc4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_b0f[tc4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_b0f[tc4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_b0f[tc4 + 3 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::CompareScalar(m_gv, t_s0, 0.5f, AscendC::CMPMODE::GT, 128);
            AscendC::CompareScalar(m_gd, t_s1, 0.5f, AscendC::CMPMODE::GT, 128);
            AscendC::CompareScalar(m_m2, t_m2, 0.5f, AscendC::CMPMODE::GT, 128);

            AscendC::Muls(t_by, t_r0, y0, 128);
            AscendC::Muls(w_tmp0, t_r1, y1, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r2, y2, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r3, y3, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);

            AscendC::Muls(t_w0, t_by, b_base, 128);
            vec_ok_pos_fin(m_a, t_w0, m_b);
            AscendC::Select(t_bad, m_a, t_zeros, t_s0, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

            AscendC::Maxs(t_w0, t_by, 1.0e-20f, 128);
            AscendC::Rsqrt(w_tmp0, t_w0, 128);
            AscendC::Div(t_w1, w_tmp0, t_w0, 128);
            AscendC::Muls(t_w1, t_w1, -0.5f * inv_n_dur, 128);
            AscendC::Select(t_w1, m_gd, t_w1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Div(t_w2, t_w1, t_w0, 128);
            AscendC::Muls(t_w2, t_w2, -1.5f, 128);

            AscendC::Mul(t_g[0 * 128], t_w1, t_r0, 128);
            AscendC::Mul(t_g[1 * 128], t_w1, t_r1, 128);
            AscendC::Mul(t_g[2 * 128], t_w1, t_r2, 128);
            AscendC::Mul(t_g[3 * 128], t_w1, t_r3, 128);
            vec_accum_sym4(t_w2, t_r0, t_r1, t_r2, t_r3, th, w_tmp0, w_tmp1);

            AscendC::Muls(t_by, t_b00, y0, 128);
            AscendC::Muls(w_tmp0, t_b01, y1, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, y2, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b03, y3, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(t_w0, t_by, b_base, 128);
            vec_ok_pos_fin(m_a, t_w0, m_b);
            AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
            AscendC::Select(t_w0, m_a, t_w0, t_ones, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Maxs(t_w0, t_w0, 1.0e-30f, 128);
            AscendC::Sqrt(t_root, t_w0, 128);
            AscendC::Div(t_rsl, t_ones, t_root, 128);
            AscendC::Muls(t_rsl, t_rsl, 0.5f, 128);
            AscendC::Mul(w_tmp0, t_w0, t_root, 128);
            AscendC::Div(t_invxr, t_ones, w_tmp0, 128);
            AscendC::Muls(t_invxr, t_invxr, -0.25f, 128);
            AscendC::Select(t_invxr, m_m2, t_invxr, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

            AscendC::Duplicate<uint16_t>(m_good.ReinterpretCast<uint16_t>(), 0xFFFF, 16);

            // 1. Velocity
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_w0, g_vsc[bt1], 128);
            AscendC::DataCopy(t_l0, g_dg[bt7 + 0 * 128], 128);
            if (do_upd) AscendC::DataCopy(t_w1, g_dlc[bt7 + 0 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Mul(t_s0, t_w0, t_by, 128);
            AscendC::Sub(t_s0, t_ones, t_s0, 128);
            vec_ok_pos_fin(m_a, t_s0, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
            if (do_upd) {
                AscendC::Muls(t_w1, t_w1, dstep_p, 128);
                AscendC::Add(t_l0, t_l0, t_w1, 128);
                AscendC::Maxs(t_l0, t_l0, 1.0e-12f, 128);
                AscendC::Select(t_l0, m_m2, t_l0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            }
            AscendC::Maxs(w_tmp0, t_s0, 1.0e-12f, 128);
            AscendC::Div(t_w1, t_l0, w_tmp0, 128);
            AscendC::Mul(t_w1, t_w1, t_w0, 128);
            AscendC::Mul(t_w1, t_w1, t_w0, 128);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(g_sl[bt7 + 0 * 128], t_s0, 128);
            if (do_upd) AscendC::DataCopy(g_dg[bt7 + 0 * 128], t_l0, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            vec_accum_sym4(t_w1, t_b00, t_b01, t_b02, t_b03, th, w_tmp0, w_tmp1);

            // 2. Acceleration
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_r0, g_acc[bt4 + 0 * 128], 128);
            AscendC::DataCopy(t_r1, g_acc[bt4 + 1 * 128], 128);
            AscendC::DataCopy(t_r2, g_acc[bt4 + 2 * 128], 128);
            AscendC::DataCopy(t_r3, g_acc[bt4 + 3 * 128], 128);
            AscendC::DataCopy(t_l0, g_dg[bt7 + 1 * 128], 128);
            AscendC::DataCopy(t_l1, g_dg[bt7 + 2 * 128], 128);
            if (do_upd) {
                AscendC::DataCopy(t_w0, g_dlc[bt7 + 1 * 128], 128);
                AscendC::DataCopy(t_w1, g_dlc[bt7 + 2 * 128], 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_w2, t_r0, y0, 128);
            AscendC::Muls(w_tmp0, t_r1, y1, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r2, y2, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r3, y3, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Sub(t_s0, t_ones, t_w2, 128);
            AscendC::Add(t_s1, t_ones, t_w2, 128);
            vec_ok_pos_fin(m_a, t_s0, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
            vec_ok_pos_fin(m_a, t_s1, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
            if (do_upd) {
                AscendC::Muls(t_w0, t_w0, dstep_p, 128); AscendC::Add(t_l0, t_l0, t_w0, 128);
                AscendC::Maxs(t_l0, t_l0, 1.0e-12f, 128);
                AscendC::Select(t_l0, m_m2, t_l0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Muls(t_w1, t_w1, dstep_p, 128); AscendC::Add(t_l1, t_l1, t_w1, 128);
                AscendC::Maxs(t_l1, t_l1, 1.0e-12f, 128);
                AscendC::Select(t_l1, m_m2, t_l1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            }
            AscendC::Maxs(w_tmp0, t_s0, 1.0e-12f, 128); AscendC::Div(t_w0, t_l0, w_tmp0, 128);
            AscendC::Maxs(w_tmp1, t_s1, 1.0e-12f, 128); AscendC::Div(t_w1, t_l1, w_tmp1, 128);
            AscendC::Add(t_w0, t_w0, t_w1, 128);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(g_sl[bt7 + 1 * 128], t_s0, 128);
            AscendC::DataCopy(g_sl[bt7 + 2 * 128], t_s1, 128);
            if (do_upd) {
                AscendC::DataCopy(g_dg[bt7 + 1 * 128], t_l0, 128);
                AscendC::DataCopy(g_dg[bt7 + 2 * 128], t_l1, 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            vec_accum_sym4(t_w0, t_r0, t_r1, t_r2, t_r3, th, w_tmp0, w_tmp1);

            // 3. Torque
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_r0, g_trq[bt4 + 0 * 128], 128);
            AscendC::DataCopy(t_r1, g_trq[bt4 + 1 * 128], 128);
            AscendC::DataCopy(t_r2, g_trq[bt4 + 2 * 128], 128);
            AscendC::DataCopy(t_r3, g_trq[bt4 + 3 * 128], 128);
            AscendC::DataCopy(t_s0, g_btp[bt1], 128);
            AscendC::DataCopy(t_s1, g_btm[bt1], 128);
            AscendC::DataCopy(t_l0, g_dg[bt7 + 3 * 128], 128);
            AscendC::DataCopy(t_l1, g_dg[bt7 + 4 * 128], 128);
            if (do_upd) {
                AscendC::DataCopy(t_w0, g_dlc[bt7 + 3 * 128], 128);
                AscendC::DataCopy(t_w1, g_dlc[bt7 + 4 * 128], 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_w2, t_r0, y0, 128);
            AscendC::Muls(w_tmp0, t_r1, y1, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r2, y2, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r3, y3, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Sub(t_s0, t_s0, t_w2, 128);
            AscendC::Add(t_s1, t_s1, t_w2, 128);
            vec_ok_pos_fin(m_a, t_s0, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
            vec_ok_pos_fin(m_a, t_s1, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
            if (do_upd) {
                AscendC::Muls(t_w0, t_w0, dstep_p, 128); AscendC::Add(t_l0, t_l0, t_w0, 128);
                AscendC::Maxs(t_l0, t_l0, 1.0e-12f, 128);
                AscendC::Select(t_l0, m_m2, t_l0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Muls(t_w1, t_w1, dstep_p, 128); AscendC::Add(t_l1, t_l1, t_w1, 128);
                AscendC::Maxs(t_l1, t_l1, 1.0e-12f, 128);
                AscendC::Select(t_l1, m_m2, t_l1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            }
            AscendC::Maxs(w_tmp0, t_s0, 1.0e-12f, 128); AscendC::Div(t_w0, t_l0, w_tmp0, 128);
            AscendC::Maxs(w_tmp1, t_s1, 1.0e-12f, 128); AscendC::Div(t_w1, t_l1, w_tmp1, 128);
            AscendC::Add(t_w0, t_w0, t_w1, 128);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(g_sl[bt7 + 3 * 128], t_s0, 128);
            AscendC::DataCopy(g_sl[bt7 + 4 * 128], t_s1, 128);
            if (do_upd) {
                AscendC::DataCopy(g_dg[bt7 + 3 * 128], t_l0, 128);
                AscendC::DataCopy(g_dg[bt7 + 4 * 128], t_l1, 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            vec_accum_sym4(t_w0, t_r0, t_r1, t_r2, t_r3, th, w_tmp0, w_tmp1);

            // 4. Jerk
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_r0, g_jrk[bt4 + 0 * 128], 128);
            AscendC::DataCopy(t_r1, g_jrk[bt4 + 1 * 128], 128);
            AscendC::DataCopy(t_r2, g_jrk[bt4 + 2 * 128], 128);
            AscendC::DataCopy(t_r3, g_jrk[bt4 + 3 * 128], 128);
            AscendC::DataCopy(t_l0, g_dg[bt7 + 5 * 128], 128);
            AscendC::DataCopy(t_l1, g_dg[bt7 + 6 * 128], 128);
            if (do_upd) {
                AscendC::DataCopy(t_w0, g_dlc[bt7 + 5 * 128], 128);
                AscendC::DataCopy(t_w1, g_dlc[bt7 + 6 * 128], 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_w2, t_r0, y0, 128);
            AscendC::Muls(w_tmp0, t_r1, y1, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r2, y2, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r3, y3, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);

            AscendC::Mul(t_w3, t_root, t_w2, 128);
            AscendC::Sub(t_s0, t_ones, t_w3, 128);
            AscendC::Add(t_s1, t_ones, t_w3, 128);
            vec_ok_pos_fin(m_a, t_s0, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
            vec_ok_pos_fin(m_a, t_s1, m_b);
            AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);

            AscendC::Select(w_tmp0, m_good, t_zeros, t_m2, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Add(t_bad, t_bad, w_tmp0, 128);

            if (do_upd) {
                AscendC::Muls(t_w0, t_w0, dstep_p, 128); AscendC::Add(t_l0, t_l0, t_w0, 128);
                AscendC::Maxs(t_l0, t_l0, 1.0e-12f, 128);
                AscendC::Select(t_l0, m_m2, t_l0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Muls(t_w1, t_w1, dstep_p, 128); AscendC::Add(t_l1, t_l1, t_w1, 128);
                AscendC::Maxs(t_l1, t_l1, 1.0e-12f, 128);
                AscendC::Select(t_l1, m_m2, t_l1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(g_sl[bt7 + 5 * 128], t_s0, 128);
            AscendC::DataCopy(g_sl[bt7 + 6 * 128], t_s1, 128);
            if (do_upd) {
                AscendC::DataCopy(g_dg[bt7 + 5 * 128], t_l0, 128);
                AscendC::DataCopy(g_dg[bt7 + 6 * 128], t_l1, 128);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

            AscendC::Maxs(w_tmp0, t_s0, 1.0e-12f, 128); AscendC::Div(t_w0, t_l0, w_tmp0, 128);
            AscendC::Maxs(w_tmp1, t_s1, 1.0e-12f, 128); AscendC::Div(t_w1, t_l1, w_tmp1, 128);
            AscendC::Add(t_w0, t_w0, t_w1, 128);

            AscendC::Sub(t_l0, t_l0, t_l1, 128);
            AscendC::Mul(t_l1, t_l0, t_rsl, 128);
            AscendC::Mul(t_w1, t_l0, t_w2, 128);
            AscendC::Mul(t_w1, t_w1, t_invxr, 128);

            AscendC::Muls(t_b00, t_b00, b_base, 128);
            AscendC::Muls(t_b01, t_b01, b_base, 128);
            AscendC::Muls(t_b02, t_b02, b_base, 128);
            AscendC::Muls(t_b03, t_b03, b_base, 128);

            AscendC::Mul(t_s0, t_w2, t_rsl, 128);
            AscendC::Mul(t_w2, t_root, t_r0, 128); AscendC::Mul(w_tmp0, t_s0, t_b00, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Mul(t_w3, t_root, t_r1, 128); AscendC::Mul(w_tmp0, t_s0, t_b01, 128); AscendC::Add(t_w3, t_w3, w_tmp0, 128);
            AscendC::Mul(t_s1, t_root, t_r2, 128); AscendC::Mul(w_tmp0, t_s0, t_b02, 128); AscendC::Add(t_s1, t_s1, w_tmp0, 128);
            AscendC::Mul(t_l0, t_root, t_r3, 128); AscendC::Mul(w_tmp0, t_s0, t_b03, 128); AscendC::Add(t_l0, t_l0, w_tmp0, 128);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
            AscendC::DataCopy(g_jj[bt4 + 0 * 128], t_w2, 128);
            AscendC::DataCopy(g_jj[bt4 + 1 * 128], t_w3, 128);
            AscendC::DataCopy(g_jj[bt4 + 2 * 128], t_s1, 128);
            AscendC::DataCopy(g_jj[bt4 + 3 * 128], t_l0, 128);

            vec_accum_sym4(t_w0, t_w2, t_w3, t_s1, t_l0, th, w_tmp0, w_tmp1);

            AscendC::Mul(t_r0, t_l1, t_r0, 128);
            AscendC::Mul(t_r1, t_l1, t_r1, 128);
            AscendC::Mul(t_r2, t_l1, t_r2, 128);
            AscendC::Mul(t_r3, t_l1, t_r3, 128);
            AscendC::Mul(w_tmp0, t_b00, t_r0, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp0, 128); AscendC::Add(th[0 * 128], th[0 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b01, t_r0, 128); AscendC::Mul(w_tmp1, t_b00, t_r1, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128); AscendC::Add(th[1 * 128], th[1 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b01, t_r1, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp0, 128); AscendC::Add(th[2 * 128], th[2 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b02, t_r0, 128); AscendC::Mul(w_tmp1, t_b00, t_r2, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128); AscendC::Add(th[3 * 128], th[3 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b02, t_r1, 128); AscendC::Mul(w_tmp1, t_b01, t_r2, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128); AscendC::Add(th[4 * 128], th[4 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b02, t_r2, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp0, 128); AscendC::Add(th[5 * 128], th[5 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b03, t_r0, 128); AscendC::Mul(w_tmp1, t_b00, t_r3, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128); AscendC::Add(th[6 * 128], th[6 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b03, t_r1, 128); AscendC::Mul(w_tmp1, t_b01, t_r3, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128); AscendC::Add(th[7 * 128], th[7 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b03, t_r2, 128); AscendC::Mul(w_tmp1, t_b02, t_r3, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128); AscendC::Add(th[8 * 128], th[8 * 128], w_tmp0, 128);
            AscendC::Mul(w_tmp0, t_b03, t_r3, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp0, 128); AscendC::Add(th[9 * 128], th[9 * 128], w_tmp0, 128);

            vec_accum_sym4(t_w1, t_b00, t_b01, t_b02, t_b03, th, w_tmp0, w_tmp1);

            AscendC::PipeBarrier<PIPE_V>();
            batch_reduce_sum_128(w_out, th, w_work, 15);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(1);

            for (int i = 0; i < 15; ++i) t_pack.SetValue(i, w_out.GetValue(i));
            t_pack.SetValue(15, 0.0f);
            mte3_store_ub(g_wsh, bt * 16, t_pack, 16);
        }
        AscendC::SyncAll<true>();

        // === 2. Scalar Band Reduce + Chol + FwdSub + BwdSub ===
        bool ok = true;
        if (bid < B) {
            int b = bid;
            float sh[32][10], sg[32][4];
            for (int s = 0; s < 32; ++s) {
                for (int j = 0; j < 10; ++j) sh[s][j] = 0.0f;
                for (int j = 0; j < 4; ++j) sg[s][j] = 0.0f;
            }
            mte2_load_ub(w_out, g_wsh, b * NT * 16, NT * 16);
            for (int t = 0; t < NT; ++t) {
                int32_t off = t * 16;
                for (int j = 0; j < 10; ++j) sh[t][j] = w_out.GetValue(off + j);
                for (int j = 0; j < 4; ++j) sg[t][j] = w_out.GetValue(off + 10 + j);
                if (w_out.GetValue(off + 14) > 0.5f) ok = false;
            }
            float d0[32], d1[32], d2[32], d3[32];
            for (int k = 0; k < 32; ++k) {
                float v0s = sh[k][0];
                if (k >= 1) v0s += sh[k - 1][2];
                if (k >= 2) v0s += sh[k - 2][5];
                if (k >= 3) v0s += sh[k - 3][9];
                float v1s = sh[k][1];
                if (k >= 1) v1s += sh[k - 1][4];
                if (k >= 2) v1s += sh[k - 2][8];
                float v2s = sh[k][3];
                if (k >= 1) v2s += sh[k - 1][7];
                float v3s = sh[k][6];
                float gv = sg[k][0];
                if (k >= 1) gv += sg[k - 1][1];
                if (k >= 2) gv += sg[k - 2][2];
                if (k >= 3) gv += sg[k - 3][3];
                v0s += dual_c[k] / scalar_fmax_pos(ctrl[k], 1.0e-12f);
                float diag_raw = v0s;
                bool fx0 = fixed[k], fx1 = (k + 1 < 32) && fixed[k + 1];
                bool fx2 = (k + 2 < 32) && fixed[k + 2], fx3 = (k + 3 < 32) && fixed[k + 3];
                d0[k] = fx0 ? 1.0f : v0s;
                d1[k] = (fx0 || fx1 || k + 1 >= 32) ? 0.0f : v1s;
                d2[k] = (fx0 || fx2 || k + 2 >= 32) ? 0.0f : v2s;
                d3[k] = (fx0 || fx3 || k + 3 >= 32) ? 0.0f : v3s;
                scale[k] = fx0 ? 1.0f : (1.0f / __sqrtf(scalar_fmax_pos(diag_raw, 1.0e-20f)));
                grad[k] = fx0 ? 0.0f : gv;
                if (!(ac_isfinite(ctrl[k]) && ctrl[k] > 0.0f && ctrl[k] < 1.0e38f)) ok = false;
            }
            float hb0[32], hb1[32], hb2[32], hb3[32];
            for (int k = 0; k < 32; ++k) {
                float s0 = scale[k];
                hb0[k] = d0[k] * s0 * s0 + 1.0e-6f;
                hb1[k] = (k + 1 < 32) ? (d1[k] * s0 * scale[k + 1]) : 0.0f;
                hb2[k] = (k + 2 < 32) ? (d2[k] * s0 * scale[k + 2]) : 0.0f;
                hb3[k] = (k + 3 < 32) ? (d3[k] * s0 * scale[k + 3]) : 0.0f;
                if (!(ac_isfinite(hb0[k]) && __fabsf(hb0[k]) < 1.0e38f &&
                      ac_isfinite(hb1[k]) && __fabsf(hb1[k]) < 1.0e38f &&
                      ac_isfinite(hb2[k]) && __fabsf(hb2[k]) < 1.0e38f &&
                      ac_isfinite(hb3[k]) && __fabsf(hb3[k]) < 1.0e38f)) ok = false;
            }
            if (!ok) {
                for (int k = 0; k < 32; ++k) { hb0[k] = 1.0f; hb1[k] = 0.0f; hb2[k] = 0.0f; hb3[k] = 0.0f; }
            }
            {
                float a00 = hb0[0], a10 = hb1[0], a11 = hb0[1], a20 = hb2[0], a21 = hb1[1], a22 = hb0[2];
                float a30 = hb3[0], a31 = hb2[1], a32 = hb1[2], a33 = hb0[3];
                float z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                float p1c1 = 0.0f, p1c2 = 0.0f, p1c3 = 0.0f, p2c2 = 0.0f, p2c3 = 0.0f, p3c3 = 0.0f;
                for (int p = 0; p < 32; ++p) {
                    bool fin = ac_isfinite(a00) && __fabsf(a00) < 1.0e38f;
                    if (!(fin && a00 > 0.0f)) ok = false;
                    float sd = fin ? a00 : 1.0f;
                    if (sd < 1.0e-20f) sd = 1.0e-20f;
                    float rt = __sqrtf(sd), inv_r = 1.0f / rt;
                    float c1 = (p + 1 < 32) ? a10 * inv_r : 0.0f;
                    float c2 = (p + 2 < 32) ? a20 * inv_r : 0.0f;
                    float c3 = (p + 3 < 32) ? a30 * inv_r : 0.0f;
                    l0_arr[p] = rt; l1_arr[p] = c1; l2_arr[p] = c2; l3_arr[p] = c3;
                    float bi = -grad[p] * scale[p];
                    float zp = (bi - p1c1 * z1 - p2c2 * z2 - p3c3 * z3) * inv_r;
                    z_arr[p] = zp;
                    z3 = z2; z2 = z1; z1 = zp;
                    p3c3 = p2c3; p2c2 = p1c2; p2c3 = p1c3; p1c1 = c1; p1c2 = c2; p1c3 = c3;
                    a00 = a11 - c1 * c1; a10 = a21 - c2 * c1; a11 = a22 - c2 * c2;
                    a20 = a31 - c3 * c1; a21 = a32 - c3 * c2; a22 = a33 - c3 * c3;
                    if (p + 4 < 32) {
                        a30 = hb3[p + 1]; a31 = hb2[p + 2]; a32 = hb1[p + 3]; a33 = hb0[p + 4];
                    } else {
                        a30 = 0.0f; a31 = 0.0f; a32 = 0.0f; a33 = 1.0f;
                    }
                }
                float y1b = 0.0f, y2b = 0.0f, y3b = 0.0f;
                for (int i = 31; i >= 0; --i) {
                    float u1 = (i + 1 < 32) ? l1_arr[i] : 0.0f;
                    float u2 = (i + 2 < 32) ? l2_arr[i] : 0.0f;
                    float u3 = (i + 3 < 32) ? l3_arr[i] : 0.0f;
                    float yi = (z_arr[i] - u1 * y1b - u2 * y2b - u3 * y3b) / l0_arr[i];
                    float val = yi * scale[i];
                    if (!(ac_isfinite(val) && __fabsf(val) < 1.0e38f)) ok = false;
                    pred[i] = val;
                    y3b = y2b; y2b = y1b; y1b = yi;
                }
                if (!ok) {
                    for (int k = 0; k < 32; ++k) pred[k] = 0.0f;
                }
            }
            for (int k = 0; k < 32; ++k) io_ub.SetValue(k, pred[k]);
            mte3_store_ub(g_pred, b * 32, io_ub, 32);
        }
        AscendC::SyncAll<true>();

        // === 3. Parallel Affine ===
        mte2_load_ub(t_ctrl_all, g_pred, 0, B * 32);
        for (int bt = bid; bt < total_tiles; bt += bd) {
            int b = bt / NT;
            int t = bt - b * NT;
            float p0 = t_ctrl_all.GetValue(b * 32 + t + 0), p1 = t_ctrl_all.GetValue(b * 32 + t + 1);
            float p2 = t_ctrl_all.GetValue(b * 32 + t + 2), p3 = t_ctrl_all.GetValue(b * 32 + t + 3);
            int32_t tc1 = t * 128, tc4 = t * 4 * 128;
            int32_t bt1 = bt * 128, bt4 = bt * 4 * 128, bt7 = bt * 7 * 128;

            for (int i = 0; i < 12; ++i) AscendC::Duplicate<float>(th[i * 128], 0.0f, 128);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_m2, g_m2[tc1], 128);
            AscendC::DataCopy(t_b00, g_b0f[tc4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_b0f[tc4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_b0f[tc4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_b0f[tc4 + 3 * 128], 128);
            AscendC::DataCopy(t_w0, g_vsc[bt1], 128);
            AscendC::DataCopy(t_s0, g_sl[bt7 + 0 * 128], 128);
            AscendC::DataCopy(t_l0, g_dg[bt7 + 0 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::CompareScalar(m_m2, t_m2, 0.5f, AscendC::CMPMODE::GT, 128);
            AscendC::Duplicate<float>(t_ap, 1.0e38f, 128);
            AscendC::Duplicate<float>(t_ad, 1.0e38f, 128);

            AscendC::Muls(t_by, t_b00, p0, 128);
            AscendC::Muls(w_tmp0, t_b01, p1, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, p2, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b03, p3, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);

            AscendC::Maxs(t_w1, t_s0, 1.0e-12f, 128);
            AscendC::Mul(t_w2, t_w0, t_by, 128); AscendC::Muls(t_w2, t_w2, -1.0f, 128);
            AscendC::Div(t_w3, t_l0, t_w1, 128); AscendC::Mul(t_w3, t_w3, t_w2, 128);
            AscendC::Add(t_w3, t_w3, t_l0, 128); AscendC::Muls(t_w3, t_w3, -1.0f, 128);
            AscendC::Mul(t_s1, t_w2, t_w3, 128);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(g_dsdl[bt7 + 0 * 128], t_s1, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

            AscendC::CompareScalar(m_a, t_w2, 0.0f, AscendC::CMPMODE::LT, 128);
            AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
            AscendC::Mins(w_tmp1, t_w2, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_s0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
            AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Min(t_ap, t_ap, w_tmp0, 128);

            AscendC::CompareScalar(m_a, t_w3, 0.0f, AscendC::CMPMODE::LT, 128);
            AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
            AscendC::Mins(w_tmp1, t_w3, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_l0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
            AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Min(t_ad, t_ad, w_tmp0, 128);

            AscendC::Mul(w_tmp0, t_s0, t_l0, 128); AscendC::Select(th[8 * 128], m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Mul(w_tmp0, t_w2, t_l0, 128); AscendC::Select(th[9 * 128], m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Mul(w_tmp0, t_s0, t_w3, 128); AscendC::Select(th[10 * 128], m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Select(th[11 * 128], m_m2, t_s1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

            AscendC::Div(w_tmp0, t_s1, t_w1, 128); AscendC::Mul(w_tmp0, t_w0, w_tmp0, 128);
            AscendC::Select(w_tmp0, m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Div(w_tmp1, t_w0, t_w1, 128);
            AscendC::Select(w_tmp1, m_m2, w_tmp1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Mul(th[0 * 128], t_b00, w_tmp0, 128);
            AscendC::Mul(th[1 * 128], t_b01, w_tmp0, 128);
            AscendC::Mul(th[2 * 128], t_b02, w_tmp0, 128);
            AscendC::Mul(th[3 * 128], t_b03, w_tmp0, 128);
            AscendC::Mul(th[4 * 128], t_b00, w_tmp1, 128);
            AscendC::Mul(th[5 * 128], t_b01, w_tmp1, 128);
            AscendC::Mul(th[6 * 128], t_b02, w_tmp1, 128);
            AscendC::Mul(th[7 * 128], t_b03, w_tmp1, 128);

            for (int grp = 0; grp < 3; ++grp) {
                int32_t k_lo = 1 + grp * 2;
                int32_t k_hi = 2 + grp * 2;
                AscendC::GlobalTensor<float>& g_r = (grp == 0) ? g_acc : ((grp == 1) ? g_trq : g_jj);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::DataCopy(t_b00, g_r[bt4 + 0 * 128], 128);
                AscendC::DataCopy(t_b01, g_r[bt4 + 1 * 128], 128);
                AscendC::DataCopy(t_b02, g_r[bt4 + 2 * 128], 128);
                AscendC::DataCopy(t_b03, g_r[bt4 + 3 * 128], 128);
                AscendC::DataCopy(t_s0, g_sl[bt7 + k_lo * 128], 128);
                AscendC::DataCopy(t_l0, g_dg[bt7 + k_lo * 128], 128);
                AscendC::DataCopy(t_s1, g_sl[bt7 + k_hi * 128], 128);
                AscendC::DataCopy(t_l1, g_dg[bt7 + k_hi * 128], 128);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                AscendC::Maxs(t_w0, t_s0, 1.0e-12f, 128);
                AscendC::Maxs(t_w1, t_s1, 1.0e-12f, 128);
                AscendC::Muls(t_w2, t_b00, p0, 128);
                AscendC::Muls(w_tmp0, t_b01, p1, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
                AscendC::Muls(w_tmp0, t_b02, p2, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
                AscendC::Muls(w_tmp0, t_b03, p3, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
                AscendC::Muls(t_w2, t_w2, -1.0f, 128);
                AscendC::Muls(t_invxr, t_w2, -1.0f, 128);

                AscendC::Div(w_tmp0, t_l0, t_w0, 128); AscendC::Mul(w_tmp0, w_tmp0, t_w2, 128);
                AscendC::Add(t_w3, w_tmp0, t_l0, 128); AscendC::Muls(t_w3, t_w3, -1.0f, 128);
                AscendC::Div(w_tmp0, t_l1, t_w1, 128); AscendC::Mul(w_tmp0, w_tmp0, t_invxr, 128);
                AscendC::Add(t_by, w_tmp0, t_l1, 128); AscendC::Muls(t_by, t_by, -1.0f, 128);

                AscendC::Mul(t_root, t_w2, t_w3, 128);
                AscendC::Mul(t_rsl, t_invxr, t_by, 128);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(g_dsdl[bt7 + k_lo * 128], t_root, 128);
                AscendC::DataCopy(g_dsdl[bt7 + k_hi * 128], t_rsl, 128);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

                AscendC::CompareScalar(m_a, t_w2, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_w2, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_s0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ap, t_ap, w_tmp0, 128);

                AscendC::CompareScalar(m_a, t_invxr, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_invxr, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_s1, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ap, t_ap, w_tmp0, 128);

                AscendC::CompareScalar(m_a, t_w3, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_w3, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_l0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ad, t_ad, w_tmp0, 128);

                AscendC::CompareScalar(m_a, t_by, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_by, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_l1, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ad, t_ad, w_tmp0, 128);

                AscendC::Mul(w_tmp0, t_s0, t_l0, 128); AscendC::Mul(w_tmp1, t_s1, t_l1, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128);
                AscendC::Select(w_tmp0, m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128); AscendC::Add(th[8 * 128], th[8 * 128], w_tmp0, 128);
                AscendC::Mul(w_tmp0, t_w2, t_l0, 128); AscendC::Mul(w_tmp1, t_invxr, t_l1, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128);
                AscendC::Select(w_tmp0, m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128); AscendC::Add(th[9 * 128], th[9 * 128], w_tmp0, 128);
                AscendC::Mul(w_tmp0, t_s0, t_w3, 128); AscendC::Mul(w_tmp1, t_s1, t_by, 128); AscendC::Add(w_tmp0, w_tmp0, w_tmp1, 128);
                AscendC::Select(w_tmp0, m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128); AscendC::Add(th[10 * 128], th[10 * 128], w_tmp0, 128);
                AscendC::Add(w_tmp0, t_root, t_rsl, 128);
                AscendC::Select(w_tmp0, m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128); AscendC::Add(th[11 * 128], th[11 * 128], w_tmp0, 128);

                AscendC::Div(w_tmp0, t_root, t_w0, 128); AscendC::Div(w_tmp1, t_rsl, t_w1, 128); AscendC::Sub(w_tmp0, w_tmp0, w_tmp1, 128);
                AscendC::Select(w_tmp0, m_m2, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Div(w_tmp1, t_ones, t_w0, 128); AscendC::Div(t_s0, t_ones, t_w1, 128); AscendC::Sub(w_tmp1, w_tmp1, t_s0, 128);
                AscendC::Select(w_tmp1, m_m2, w_tmp1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

                AscendC::Mul(t_l0, t_b00, w_tmp0, 128); AscendC::Add(th[0 * 128], th[0 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b01, w_tmp0, 128); AscendC::Add(th[1 * 128], th[1 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b02, w_tmp0, 128); AscendC::Add(th[2 * 128], th[2 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b03, w_tmp0, 128); AscendC::Add(th[3 * 128], th[3 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b00, w_tmp1, 128); AscendC::Add(th[4 * 128], th[4 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b01, w_tmp1, 128); AscendC::Add(th[5 * 128], th[5 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b02, w_tmp1, 128); AscendC::Add(th[6 * 128], th[6 * 128], t_l0, 128);
                AscendC::Mul(t_l0, t_b03, w_tmp1, 128); AscendC::Add(th[7 * 128], th[7 * 128], t_l0, 128);
            }

            AscendC::PipeBarrier<PIPE_V>();
            batch_reduce_sum_128(w_out, th, w_work, 12);
            AscendC::ReduceMin<float>(w_out[12 * 128], t_ap, w_work[12 * 64], 128, false);
            AscendC::ReduceMin<float>(w_out[13 * 128], t_ad, w_work[14 * 64], 128, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

            for (int i = 0; i < 12; ++i) t_pack.SetValue(i, w_out.GetValue(i));
            t_pack.SetValue(12, w_out.GetValue(12 * 128));
            t_pack.SetValue(13, w_out.GetValue(13 * 128));
            t_pack.SetValue(14, 0.0f); t_pack.SetValue(15, 0.0f);
            mte3_store_ub(g_wsa, bt * 16, t_pack, 16);
        }
        AscendC::SyncAll<true>();

        // === 4. Scalar Affine Reduce + FwdSub + BwdSub ===
        if (bid < B) {
            int b = bid;
            float sa[32][8];
            for (int s = 0; s < 32; ++s) {
                for (int j = 0; j < 8; ++j) sa[s][j] = 0.0f;
            }
            float s00 = 0.0f, s10 = 0.0f, s01 = 0.0f, s11 = 0.0f;
            float ap_min = 1.0e38f, ad_min = 1.0e38f;
            mte2_load_ub(w_out, g_wsa, b * NT * 16, NT * 16);
            for (int t = 0; t < NT; ++t) {
                int32_t off = t * 16;
                for (int j = 0; j < 8; ++j) sa[t][j] = w_out.GetValue(off + j);
                s00 += w_out.GetValue(off + 8);
                s10 += w_out.GetValue(off + 9);
                s01 += w_out.GetValue(off + 10);
                s11 += w_out.GetValue(off + 11);
                float tap = w_out.GetValue(off + 12), tad = w_out.GetValue(off + 13);
                if (tap < ap_min) ap_min = tap;
                if (tad < ad_min) ad_min = tad;
            }
            for (int k = 0; k < 32; ++k) {
                float y = ctrl[k], lc = dual_c[k], pv = pred[k], sy = scalar_fmax_pos(y, 1.0e-12f);
                float dlc = -lc - (lc / sy) * pv;
                dd_c[k] = pv * dlc;
                float bp = scalar_step_bound(y, pv), bd_l = scalar_step_bound(lc, dlc);
                if (bp < ap_min) ap_min = bp;
                if (bd_l < ad_min) ad_min = bd_l;
                s00 += y * lc; s10 += pv * lc; s01 += y * dlc; s11 += dd_c[k];
            }
            float ap = (ap_min < 1.0f) ? ap_min : 1.0f;
            float ad = (ad_min < 1.0f) ? ad_min : 1.0f;
            float gap = s00 * inv_m_tot;
            float gap_aff = (s00 + ap * s10 + ad * s01 + ap * ad * s11) * inv_m_tot;
            float ratio = gap_aff / scalar_fmax_pos(gap, 1.0e-30f);
            if (ratio < 0.0f) ratio = 0.0f;
            if (ratio > 1.0f) ratio = 1.0f;
            cur_center = ratio * ratio * ratio * gap;

            {
                float z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    float ra = sa[k][0], rb = sa[k][4];
                    if (k >= 1) { ra += sa[k - 1][1]; rb += sa[k - 1][5]; }
                    if (k >= 2) { ra += sa[k - 2][2]; rb += sa[k - 2][6]; }
                    if (k >= 3) { ra += sa[k - 3][3]; rb += sa[k - 3][7]; }
                    float sy = scalar_fmax_pos(ctrl[k], 1.0e-12f);
                    ra -= dd_c[k] / sy; rb -= 1.0f / sy;
                    float rhsk = fixed[k] ? 0.0f : ((ra - cur_center * rb) - grad[k]);
                    float bi = rhsk * scale[k];
                    float l1v = (k >= 1) ? l1_arr[k - 1] : 0.0f;
                    float l2v = (k >= 2) ? l2_arr[k - 2] : 0.0f;
                    float l3v = (k >= 3) ? l3_arr[k - 3] : 0.0f;
                    float zi = (bi - l1v * z1 - l2v * z2 - l3v * z3) / l0_arr[k];
                    z_arr[k] = zi;
                    z3 = z2; z2 = z1; z1 = zi;
                }
                float y1b = 0.0f, y2b = 0.0f, y3b = 0.0f;
                for (int i = 31; i >= 0; --i) {
                    float u1 = (i + 1 < 32) ? l1_arr[i] : 0.0f;
                    float u2 = (i + 2 < 32) ? l2_arr[i] : 0.0f;
                    float u3 = (i + 3 < 32) ? l3_arr[i] : 0.0f;
                    float yi = (z_arr[i] - u1 * y1b - u2 * y2b - u3 * y3b) / l0_arr[i];
                    float val = yi * scale[i];
                    if (!(ac_isfinite(val) && __fabsf(val) < 1.0e38f)) ok = false;
                    corr[i] = val;
                    y3b = y2b; y2b = y1b; y1b = yi;
                }
                if (!ok) {
                    for (int k = 0; k < 32; ++k) corr[k] = 0.0f;
                }
            }
            for (int k = 0; k < 32; ++k) io_ub.SetValue(k, corr[k]);
            mte3_store_ub(g_corr, b * 32, io_ub, 32);
            t_pack.SetValue(0, acc_prev ? 1.0f : 0.0f);
            t_pack.SetValue(1, dstep_prev);
            t_pack.SetValue(2, ok ? 1.0f : 0.0f);
            t_pack.SetValue(5, cur_center);
            t_pack.SetValue(6, base);
            mte3_store_ub(g_meta, b * 8, t_pack, 8);
        }
        AscendC::SyncAll<true>();

        // === 5. Parallel Corr Bounds ===
        mte2_load_ub(t_corr_all, g_corr, 0, B * 32);
        mte2_load_ub(t_meta_all, g_meta, 0, B * 8);
        for (int bt = bid; bt < total_tiles; bt += bd) {
            int b = bt / NT;
            int t = bt - b * NT;
            float c0 = t_corr_all.GetValue(b * 32 + t + 0), c1 = t_corr_all.GetValue(b * 32 + t + 1);
            float c2 = t_corr_all.GetValue(b * 32 + t + 2), c3 = t_corr_all.GetValue(b * 32 + t + 3);
            float center = t_meta_all.GetValue(b * 8 + 5);
            int32_t tc1 = t * 128, tc4 = t * 4 * 128;
            int32_t bt1 = bt * 128, bt4 = bt * 4 * 128, bt7 = bt * 7 * 128;

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_m2, g_m2[tc1], 128);
            AscendC::DataCopy(t_b00, g_b0f[tc4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_b0f[tc4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_b0f[tc4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_b0f[tc4 + 3 * 128], 128);
            AscendC::DataCopy(t_w0, g_vsc[bt1], 128);
            AscendC::DataCopy(t_s0, g_sl[bt7 + 0 * 128], 128);
            AscendC::DataCopy(t_l0, g_dg[bt7 + 0 * 128], 128);
            AscendC::DataCopy(t_r0, g_dsdl[bt7 + 0 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::CompareScalar(m_m2, t_m2, 0.5f, AscendC::CMPMODE::GT, 128);
            AscendC::Duplicate<float>(t_ap, 1.0e38f, 128);
            AscendC::Duplicate<float>(t_ad, 1.0e38f, 128);

            AscendC::Muls(t_by, t_b00, c0, 128);
            AscendC::Muls(w_tmp0, t_b01, c1, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, c2, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b03, c3, 128); AscendC::Add(t_by, t_by, w_tmp0, 128);

            AscendC::Mul(t_w2, t_w0, t_by, 128); AscendC::Muls(t_w2, t_w2, -1.0f, 128);
            AscendC::Adds(t_r0, t_r0, -center, 128);
            AscendC::Mul(w_tmp0, t_l0, t_w2, 128); AscendC::Add(t_r0, t_r0, w_tmp0, 128);
            AscendC::Maxs(t_w1, t_s0, 1.0e-12f, 128); AscendC::Div(w_tmp0, t_r0, t_w1, 128); AscendC::Adds(t_r0, w_tmp0, 0.0f, 128);
            AscendC::Add(t_r0, t_r0, t_l0, 128); AscendC::Muls(t_r0, t_r0, -1.0f, 128);
            AscendC::Select(t_r0, m_m2, t_r0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopy(g_dlc[bt7 + 0 * 128], t_r0, 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

            AscendC::CompareScalar(m_a, t_w2, 0.0f, AscendC::CMPMODE::LT, 128);
            AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
            AscendC::Mins(w_tmp1, t_w2, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_s0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
            AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Min(t_ap, t_ap, w_tmp0, 128);

            AscendC::CompareScalar(m_a, t_r0, 0.0f, AscendC::CMPMODE::LT, 128);
            AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
            AscendC::Mins(w_tmp1, t_r0, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_l0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
            AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
            AscendC::Min(t_ad, t_ad, w_tmp0, 128);

            for (int grp = 0; grp < 3; ++grp) {
                int32_t k_lo = 1 + grp * 2;
                int32_t k_hi = 2 + grp * 2;
                AscendC::GlobalTensor<float>& g_r = (grp == 0) ? g_acc : ((grp == 1) ? g_trq : g_jj);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::DataCopy(t_r0, g_r[bt4 + 0 * 128], 128);
                AscendC::DataCopy(t_r1, g_r[bt4 + 1 * 128], 128);
                AscendC::DataCopy(t_r2, g_r[bt4 + 2 * 128], 128);
                AscendC::DataCopy(t_r3, g_r[bt4 + 3 * 128], 128);
                AscendC::DataCopy(t_s0, g_sl[bt7 + k_lo * 128], 128);
                AscendC::DataCopy(t_l0, g_dg[bt7 + k_lo * 128], 128);
                AscendC::DataCopy(t_s1, g_sl[bt7 + k_hi * 128], 128);
                AscendC::DataCopy(t_l1, g_dg[bt7 + k_hi * 128], 128);
                AscendC::DataCopy(t_w0, g_dsdl[bt7 + k_lo * 128], 128);
                AscendC::DataCopy(t_w1, g_dsdl[bt7 + k_hi * 128], 128);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                AscendC::Muls(t_w2, t_r0, c0, 128);
                AscendC::Muls(w_tmp0, t_r1, c1, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
                AscendC::Muls(w_tmp0, t_r2, c2, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
                AscendC::Muls(w_tmp0, t_r3, c3, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
                AscendC::Muls(t_w2, t_w2, -1.0f, 128);
                AscendC::Muls(t_w3, t_w2, -1.0f, 128);

                AscendC::Maxs(t_r0, t_s0, 1.0e-12f, 128);
                AscendC::Maxs(t_r1, t_s1, 1.0e-12f, 128);

                AscendC::Adds(t_w0, t_w0, -center, 128); AscendC::Mul(w_tmp0, t_l0, t_w2, 128); AscendC::Add(t_w0, t_w0, w_tmp0, 128);
                AscendC::Div(w_tmp0, t_w0, t_r0, 128); AscendC::Adds(t_w0, w_tmp0, 0.0f, 128); AscendC::Add(t_w0, t_w0, t_l0, 128); AscendC::Muls(t_w0, t_w0, -1.0f, 128);
                AscendC::Select(t_w0, m_m2, t_w0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

                AscendC::Adds(t_w1, t_w1, -center, 128); AscendC::Mul(w_tmp0, t_l1, t_w3, 128); AscendC::Add(t_w1, t_w1, w_tmp0, 128);
                AscendC::Div(w_tmp0, t_w1, t_r1, 128); AscendC::Adds(t_w1, w_tmp0, 0.0f, 128); AscendC::Add(t_w1, t_w1, t_l1, 128); AscendC::Muls(t_w1, t_w1, -1.0f, 128);
                AscendC::Select(t_w1, m_m2, t_w1, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::DataCopy(g_dlc[bt7 + k_lo * 128], t_w0, 128);
                AscendC::DataCopy(g_dlc[bt7 + k_hi * 128], t_w1, 128);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);

                AscendC::CompareScalar(m_a, t_w2, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_w2, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_s0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ap, t_ap, w_tmp0, 128);

                AscendC::CompareScalar(m_a, t_w3, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_w3, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_s1, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ap, t_ap, w_tmp0, 128);

                AscendC::CompareScalar(m_a, t_w0, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_w0, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_l0, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ad, t_ad, w_tmp0, 128);

                AscendC::CompareScalar(m_a, t_w1, 0.0f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Mins(w_tmp1, t_w1, -1.0e-30f, 128); AscendC::Div(w_tmp0, t_l1, w_tmp1, 128); AscendC::Muls(w_tmp0, w_tmp0, -1.0f, 128);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_inf, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Min(t_ad, t_ad, w_tmp0, 128);
            }
            AscendC::ReduceMin<float>(w_out[0], t_ap, w_work, 128, false);
            AscendC::ReduceMin<float>(w_out[128], t_ad, w_work[128], 128, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            t_pack.SetValue(0, w_out.GetValue(0));
            t_pack.SetValue(1, w_out.GetValue(128));
            for (int i = 2; i < 8; ++i) t_pack.SetValue(i, 0.0f);
            mte3_store_ub(g_wsteps, bt * 8, t_pack, 8);
        }
        AscendC::SyncAll<true>();

        // === 6. Scalar Make Candidates ===
        if (bid < B) {
            int b = bid;
            float p_min = 1.0e38f, d_min = 1.0e38f;
            mte2_load_ub(w_out, g_wsteps, b * NT * 8, NT * 8);
            for (int t = 0; t < NT; ++t) {
                float tp = w_out.GetValue(t * 8 + 0), td = w_out.GetValue(t * 8 + 1);
                if (tp < p_min) p_min = tp;
                if (td < d_min) d_min = td;
            }
            for (int k = 0; k < 32; ++k) {
                float y = ctrl[k], lc = dual_c[k], cv = corr[k];
                float ddc = dd_c[k] - cur_center;
                dl_ctrl[k] = -lc - (ddc + lc * cv) / scalar_fmax_pos(y, 1.0e-12f);
                float bp = scalar_step_bound(y, cv), bd_l = scalar_step_bound(lc, dl_ctrl[k]);
                if (bp < p_min) p_min = bp;
                if (bd_l < d_min) d_min = bd_l;
            }
            cur_pstep = 0.995f * p_min; if (cur_pstep > 1.0f) cur_pstep = 1.0f;
            cur_dstep = 0.995f * d_min; if (cur_dstep > 1.0f) cur_dstep = 1.0f;

            t_pack.SetValue(0, acc_prev ? 1.0f : 0.0f);
            t_pack.SetValue(1, dstep_prev);
            t_pack.SetValue(2, ok ? 1.0f : 0.0f);
            t_pack.SetValue(3, cur_pstep);
            t_pack.SetValue(4, cur_dstep);
            t_pack.SetValue(5, cur_center);
            t_pack.SetValue(6, base);
            t_pack.SetValue(7, 0.0f);
            mte3_store_ub(g_meta, b * 8, t_pack, 8);
        }
        AscendC::SyncAll<true>();

        // === 7. Parallel Feas8 (batched dur[0..8] + bad[0..7] -> ONE WholeReduceSum!) ===
        mte2_load_ub(t_ctrl_all, g_ctrl, 0, B * 32);
        mte2_load_ub(t_corr_all, g_corr, 0, B * 32);
        mte2_load_ub(t_meta_all, g_meta, 0, B * 8);
        for (int bt = bid; bt < total_tiles; bt += bd) {
            int b = bt / NT;
            int t = bt - b * NT;
            float y0 = t_ctrl_all.GetValue(b * 32 + t + 0), y1 = t_ctrl_all.GetValue(b * 32 + t + 1);
            float y2 = t_ctrl_all.GetValue(b * 32 + t + 2), y3 = t_ctrl_all.GetValue(b * 32 + t + 3);
            float c0 = t_corr_all.GetValue(b * 32 + t + 0), c1 = t_corr_all.GetValue(b * 32 + t + 1);
            float c2 = t_corr_all.GetValue(b * 32 + t + 2), c3 = t_corr_all.GetValue(b * 32 + t + 3);
            float pstep = t_meta_all.GetValue(b * 8 + 3);
            float b_base = t_meta_all.GetValue(b * 8 + 6);
            int32_t tc1 = t * 128, tc4 = t * 4 * 128;
            int32_t bt1 = bt * 128, bt4 = bt * 4 * 128;

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_r0, g_tb0[tc4 + 0 * 128], 128);
            AscendC::DataCopy(t_r1, g_tb0[tc4 + 1 * 128], 128);
            AscendC::DataCopy(t_r2, g_tb0[tc4 + 2 * 128], 128);
            AscendC::DataCopy(t_r3, g_tb0[tc4 + 3 * 128], 128);
            AscendC::DataCopy(t_b00, g_tgval[tc1], 128);
            AscendC::DataCopy(t_b01, g_tgdur[tc1], 128);
            AscendC::DataCopy(t_m2, g_m2[tc1], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

            AscendC::CompareScalar(m_gv, t_b00, 0.5f, AscendC::CMPMODE::GT, 128);
            AscendC::CompareScalar(m_gd, t_b01, 0.5f, AscendC::CMPMODE::GT, 128);
            AscendC::CompareScalar(m_m2, t_m2, 0.5f, AscendC::CMPMODE::GT, 128);

            AscendC::Muls(t_s0, t_r0, y0, 128);
            AscendC::Muls(w_tmp0, t_r1, y1, 128); AscendC::Add(t_s0, t_s0, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r2, y2, 128); AscendC::Add(t_s0, t_s0, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r3, y3, 128); AscendC::Add(t_s0, t_s0, w_tmp0, 128);

            AscendC::Muls(t_s1, t_r0, c0, 128);
            AscendC::Muls(w_tmp0, t_r1, c1, 128); AscendC::Add(t_s1, t_s1, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r2, c2, 128); AscendC::Add(t_s1, t_s1, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_r3, c3, 128); AscendC::Add(t_s1, t_s1, w_tmp0, 128);

            // th[0] = dur[8], th[1..8] = dur[0..7], th[9..16] = bad[0..7]
            AscendC::Maxs(w_tmp1, t_s0, 1.0e-20f, 128);
            AscendC::Rsqrt(w_tmp0, w_tmp1, 128);
            AscendC::Select(th[0 * 128], m_gd, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

            float alpha = pstep;
            for (int m = 0; m < 8; ++m) {
                AscendC::Muls(w_tmp0, t_s1, alpha, 128); AscendC::Add(t_by, t_s0, w_tmp0, 128);
                AscendC::Maxs(w_tmp1, t_by, 1.0e-20f, 128); AscendC::Rsqrt(w_tmp0, w_tmp1, 128);
                AscendC::Select(th[(1 + m) * 128], m_gd, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);

                AscendC::Muls(t_by, t_by, b_base, 128);
                AscendC::CompareScalar(m_a, t_by, 0.0f, AscendC::CMPMODE::GE, 128);
                AscendC::CompareScalar(m_b, t_by, 1.0e38f, AscendC::CMPMODE::LT, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_b.ReinterpretCast<uint16_t>(), 16);
                AscendC::Select(th[(9 + m) * 128], m_a, t_zeros, t_b00, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                alpha *= 0.5f;
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_b00, g_b0f[tc4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_b0f[tc4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_b0f[tc4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_b0f[tc4 + 3 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_l0, t_b00, y0, 128);
            AscendC::Muls(w_tmp0, t_b01, y1, 128); AscendC::Add(t_l0, t_l0, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, y2, 128); AscendC::Add(t_l0, t_l0, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b03, y3, 128); AscendC::Add(t_l0, t_l0, w_tmp0, 128);
            AscendC::Muls(t_l1, t_b00, c0, 128);
            AscendC::Muls(w_tmp0, t_b01, c1, 128); AscendC::Add(t_l1, t_l1, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, c2, 128); AscendC::Add(t_l1, t_l1, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b03, c3, 128); AscendC::Add(t_l1, t_l1, w_tmp0, 128);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_b00, g_acc[bt4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_acc[bt4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_acc[bt4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_acc[bt4 + 3 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_w0, t_b00, y0, 128); AscendC::Muls(w_tmp0, t_b01, y1, 128); AscendC::Add(t_w0, t_w0, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, y2, 128); AscendC::Add(t_w0, t_w0, w_tmp0, 128); AscendC::Muls(w_tmp0, t_b03, y3, 128); AscendC::Add(t_w0, t_w0, w_tmp0, 128);
            AscendC::Muls(t_w1, t_b00, c0, 128); AscendC::Muls(w_tmp0, t_b01, c1, 128); AscendC::Add(t_w1, t_w1, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, c2, 128); AscendC::Add(t_w1, t_w1, w_tmp0, 128); AscendC::Muls(w_tmp0, t_b03, c3, 128); AscendC::Add(t_w1, t_w1, w_tmp0, 128);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_b00, g_trq[bt4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_trq[bt4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_trq[bt4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_trq[bt4 + 3 * 128], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_w2, t_b00, y0, 128); AscendC::Muls(w_tmp0, t_b01, y1, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, y2, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128); AscendC::Muls(w_tmp0, t_b03, y3, 128); AscendC::Add(t_w2, t_w2, w_tmp0, 128);
            AscendC::Muls(t_w3, t_b00, c0, 128); AscendC::Muls(w_tmp0, t_b01, c1, 128); AscendC::Add(t_w3, t_w3, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, c2, 128); AscendC::Add(t_w3, t_w3, w_tmp0, 128); AscendC::Muls(w_tmp0, t_b03, c3, 128); AscendC::Add(t_w3, t_w3, w_tmp0, 128);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::DataCopy(t_b00, g_jrk[bt4 + 0 * 128], 128);
            AscendC::DataCopy(t_b01, g_jrk[bt4 + 1 * 128], 128);
            AscendC::DataCopy(t_b02, g_jrk[bt4 + 2 * 128], 128);
            AscendC::DataCopy(t_b03, g_jrk[bt4 + 3 * 128], 128);
            AscendC::DataCopy(t_s0, g_vsc[bt1], 128);
            AscendC::DataCopy(t_s1, g_btp[bt1], 128);
            AscendC::DataCopy(t_r2, g_btm[bt1], 128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::Muls(t_r0, t_b00, y0, 128); AscendC::Muls(w_tmp0, t_b01, y1, 128); AscendC::Add(t_r0, t_r0, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, y2, 128); AscendC::Add(t_r0, t_r0, w_tmp0, 128); AscendC::Muls(w_tmp0, t_b03, y3, 128); AscendC::Add(t_r0, t_r0, w_tmp0, 128);
            AscendC::Muls(t_r1, t_b00, c0, 128); AscendC::Muls(w_tmp0, t_b01, c1, 128); AscendC::Add(t_r1, t_r1, w_tmp0, 128);
            AscendC::Muls(w_tmp0, t_b02, c2, 128); AscendC::Add(t_r1, t_r1, w_tmp0, 128); AscendC::Muls(w_tmp0, t_b03, c3, 128); AscendC::Add(t_r1, t_r1, w_tmp0, 128);

            alpha = pstep;
            for (int m = 0; m < 8; ++m) {
                AscendC::Muls(w_tmp0, t_l1, alpha, 128); AscendC::Add(t_by, t_l0, w_tmp0, 128);
                AscendC::Muls(w_tmp0, t_by, b_base, 128);
                AscendC::CompareScalar(m_a, w_tmp0, 0.0f, AscendC::CMPMODE::GE, 128);
                AscendC::And(m_a.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), m_m2.ReinterpretCast<uint16_t>(), 16);
                AscendC::Select(w_tmp0, m_a, w_tmp0, t_zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Maxs(w_tmp0, w_tmp0, 0.0f, 128);
                AscendC::Sqrt(t_root, w_tmp0, 128);

                AscendC::Mul(t_b00, t_s0, t_by, 128); AscendC::Sub(t_b00, t_ones, t_b00, 128);
                vec_ok_pos_fin(m_good, t_b00, m_b);

                AscendC::Muls(w_tmp0, t_w1, alpha, 128); AscendC::Add(t_b01, t_w0, w_tmp0, 128);
                vec_ok_abs1_fin(m_a, t_b01, w_tmp0);
                AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);

                AscendC::Muls(w_tmp0, t_w3, alpha, 128); AscendC::Add(t_b02, t_w2, w_tmp0, 128);
                AscendC::Sub(t_b03, t_s1, t_b02, 128);
                vec_ok_pos_fin(m_a, t_b03, m_b);
                AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);
                AscendC::Add(t_b03, t_r2, t_b02, 128);
                vec_ok_pos_fin(m_a, t_b03, m_b);
                AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);

                AscendC::Muls(w_tmp0, t_r1, alpha, 128); AscendC::Add(t_b03, t_r0, w_tmp0, 128);
                AscendC::Mul(t_b03, t_root, t_b03, 128);
                vec_ok_abs1_fin(m_a, t_b03, w_tmp0);
                AscendC::And(m_good.ReinterpretCast<uint16_t>(), m_good.ReinterpretCast<uint16_t>(), m_a.ReinterpretCast<uint16_t>(), 16);

                AscendC::Select(w_tmp0, m_good, t_zeros, t_m2, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 128);
                AscendC::Add(th[(9 + m) * 128], th[(9 + m) * 128], w_tmp0, 128);
                alpha *= 0.5f;
            }

            AscendC::PipeBarrier<PIPE_V>();
            batch_reduce_sum_128(w_out, th, w_work, 17);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

            uint32_t tile_bad = 0u;
            for (int m = 0; m < 8; ++m) {
                if (w_out.GetValue(9 + m) > 0.5f) tile_bad |= (1u << m);
                t_pack.SetValue(m, w_out.GetValue(1 + m));
            }
            t_pack.SetValue(8, w_out.GetValue(0));
            t_pack.SetValue(9, (float)tile_bad);
            for (int i = 10; i < 16; ++i) t_pack.SetValue(i, 0.0f);
            mte3_store_ub(g_wfeas, bt * 16, t_pack, 16);
        }
        AscendC::SyncAll<true>();

        // === 8. Scalar Accept Ctrl ===
        if (bid < B) {
            int b = bid;
            float dur_sum[9];
            for (int m = 0; m < 9; ++m) dur_sum[m] = 0.0f;
            uint32_t elig_bits = 255u;
            mte2_load_ub(w_out, g_wfeas, b * NT * 16, NT * 16);
            for (int t = 0; t < NT; ++t) {
                int32_t off = t * 16;
                for (int m = 0; m < 9; ++m) dur_sum[m] += w_out.GetValue(off + m);
                uint32_t t_bad_u = (uint32_t)(w_out.GetValue(off + 9) + 0.5f);
                elig_bits &= ~t_bad_u;
            }

            int chosen = 8;
            float chosen_alp = 0.0f;
            if (ok) {
                float sc = 1.0f;
                for (int m = 0; m < 8; ++m) {
                    if (((elig_bits >> m) & 1u) != 0u) {
                        float alp = cur_pstep * sc;
                        bool c_ok = true;
                        for (int k = 0; k < 32; ++k) {
                            float cm = ctrl[k] + alp * corr[k];
                            if (!(ac_isfinite(cm) && cm > 0.0f && cm < 1.0e38f)) { c_ok = false; break; }
                        }
                        if (c_ok) { chosen = m; chosen_alp = alp; break; }
                    }
                    sc *= 0.5f;
                }
            }
            acc_prev = (chosen < 8);
            dstep_prev = cur_dstep;
            if (acc_prev) {
                for (int k = 0; k < 32; ++k) {
                    ctrl[k] = ctrl[k] + chosen_alp * corr[k];
                    dual_c[k] = scalar_fmax_pos(dual_c[k] + cur_dstep * dl_ctrl[k], 1.0e-12f);
                }
            }
            float dur = dur_sum[chosen] * inv_n_dur;
            if (ok && (dur < best_cost)) {
                best_cost = dur;
                for (int k = 0; k < 32; ++k) best[k] = ctrl[k];
            }
            cur_num = cur_num && ok;

            for (int k = 0; k < 32; ++k) io_ub.SetValue(k, ctrl[k]);
            mte3_store_ub(g_ctrl, b * 32, io_ub, 32);
            t_pack.SetValue(0, acc_prev ? 1.0f : 0.0f);
            t_pack.SetValue(1, dstep_prev);
            t_pack.SetValue(2, 1.0f);
            t_pack.SetValue(3, cur_pstep);
            t_pack.SetValue(4, cur_dstep);
            t_pack.SetValue(5, cur_center);
            t_pack.SetValue(6, base);
            t_pack.SetValue(7, 0.0f);
            mte3_store_ub(g_meta, b * 8, t_pack, 8);
        }
        AscendC::SyncAll<true>();
    }

    if (bid < B) {
        int b = bid;
        int32_t vb = b * 32;
        for (int k = 0; k < 32; ++k) io_ub.SetValue(k, best[k] * base);
        mte3_store_ub(g_best, vb, io_ub, 32);
        t_pack.SetValue(0, cur_num ? 1.0f : 0.0f);
        for (int i = 1; i < 8; ++i) t_pack.SetValue(i, 0.0f);
        mte3_store_ub(g_meta, b * 8, t_pack, 8);
    }
    AscendC::SyncAll<true>();
    if (bid == 0) {
        int32_t meta_cnt = ((B * 8 + 7) / 8) * 8;
        mte2_load_ub(w_out, g_meta, 0, meta_cnt);
        auto num_ub = io_ub.ReinterpretCast<int8_t>();
        for (int b = 0; b < 64; ++b) {
            int8_t v = (b < B && w_out.GetValue(b * 8) > 0.5f) ? (int8_t)1 : (int8_t)0;
            num_ub.SetValue(b, v);
        }
        mte3_store_i8(g_num, 0, num_ub, 64);
    }
}

extern "C" int64_t call_timeopt_ac56_solve(
    uint32_t bd, void* stream,
    uint64_t base_gm, uint64_t ctrl_gm, uint64_t dual_c_gm, uint64_t best_gm,
    uint64_t fixed_gm, uint64_t best_cost_gm, uint64_t num_gm,
    uint64_t tile_g_val_gm, uint64_t tile_g_dur_gm, uint64_t tile_b0_gm,
    uint64_t m2_flat_gm, uint64_t b0_flat_gm,
    uint64_t vel_sc_gm, uint64_t b_tp_gm, uint64_t b_tm_gm,
    uint64_t acc_gm, uint64_t trq_gm, uint64_t jrk_gm, uint64_t jac_jrk_gm,
    uint64_t slacks_gm, uint64_t dual_g_gm, uint64_t dsdl_gm, uint64_t dl_c_gm,
    uint64_t ws_sh_gm, uint64_t ws_sa_gm, uint64_t ws_steps_gm, uint64_t ws_feas_gm,
    uint64_t ws_pred_gm, uint64_t ws_corr_gm, uint64_t ws_meta_gm,
    int32_t B, int32_t ITERS, int32_t NT, float inv_n_dur, float inv_m_tot
) {
    timeopt_ac56_solve<<<bd, nullptr, stream>>>(
        (float*)base_gm, (float*)ctrl_gm, (float*)dual_c_gm, (float*)best_gm,
        (int8_t*)fixed_gm, (float*)best_cost_gm, (int8_t*)num_gm,
        (float*)tile_g_val_gm, (float*)tile_g_dur_gm, (float*)tile_b0_gm,
        (float*)m2_flat_gm, (float*)b0_flat_gm,
        (float*)vel_sc_gm, (float*)b_tp_gm, (float*)b_tm_gm,
        (float*)acc_gm, (float*)trq_gm, (float*)jrk_gm, (float*)jac_jrk_gm,
        (float*)slacks_gm, (float*)dual_g_gm, (float*)dsdl_gm, (float*)dl_c_gm,
        (float*)ws_sh_gm, (float*)ws_sa_gm, (float*)ws_steps_gm, (float*)ws_feas_gm,
        (float*)ws_pred_gm, (float*)ws_corr_gm, (float*)ws_meta_gm,
        B, ITERS, NT, inv_n_dur, inv_m_tot
    );
    return 0;
}
