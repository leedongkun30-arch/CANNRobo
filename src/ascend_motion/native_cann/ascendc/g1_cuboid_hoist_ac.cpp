// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C SIMD kernel for PR #5 OPT 25 (Hoisted AABB Static Cuboid KS)
// and PR #4 K14f (Persist56 Static Cuboid Collision).
// Hoists all O cuboid packs + AABBs into UB once per AI core, performs AABB culling,
// and evaluates OBB SDF + cost + analytic gradient across CUB_BN=128 SIMD lanes in parallel.
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t MAX_O = 256;
constexpr int32_t CUB_BN = 128;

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

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_cuboid_static_hoist_vf(
    __gm__ const float* sph_xyz,
    __gm__ const float* radii,
    __gm__ const float* pack,
    __gm__ const int32_t* count_ptr,
    __gm__ const int32_t* env_ptr,
    __gm__ const float* weight_ptr,
    __gm__ const float* eta_ptr,
    __gm__ const int32_t* smask_ptr,
    __gm__ const int32_t* olayer_ptr,
    __gm__ float* out_c,
    __gm__ float* out_gsoa,
    int32_t B,
    int32_t mask_rows,
    int32_t H,
    int32_t S,
    int32_t O,
    int32_t KS,
    int32_t SUM_IN_BLK,
    int32_t USE_MASK,
    int32_t MASK_SCALAR,
    int32_t COMPUTE_GRAD
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();

    int32_t bh = B * H;
    int32_t sn = S * bh;
    int32_t n_sblk = (S + KS - 1) / KS;
    int32_t n_nwarps = (bh + 31) >> 5;
    int32_t total_warps = n_sblk * n_nwarps;
    int32_t w_stride = bnum * 4;

    int32_t nb_live = count_ptr[0];
    if (nb_live < 0) nb_live = 0;
    if (nb_live > O) nb_live = O;
    if (nb_live > MAX_O) nb_live = MAX_O;

    float w_val = weight_ptr[0];
    float eta_val = eta_ptr[0];
    float safe_eta = eta_val > 1.0e-12f ? eta_val : 1.0f;
    float inf_f = 1.0e38f;
    if (w_val <= 0.0f) w_val = 0.0f;

    for (int32_t wtask = bid * 4 + wid; wtask < total_warps; wtask += w_stride) {
        int32_t s_blk = wtask / n_nwarps;
        int32_t nw = wtask - s_blk * n_nwarps;
        int32_t n_idx = nw * 32 + lane;
        if (n_idx >= bh) continue;

        int32_t b_id = n_idx / H;
        bool env0 = (env_ptr[b_id] == 0);
        int32_t m_row = (USE_MASK && !MASK_SCALAR) ? (b_id < (mask_rows - 1) ? b_id : (mask_rows - 1)) : 0;

        float acc_c = 0.0f;
        for (int32_t ks_i = 0; ks_i < KS; ++ks_i) {
            int32_t s_id = s_blk * KS + ks_i;
            if (s_id >= S) break;

            int32_t out_off = s_id * bh + n_idx;
            float rad = radii[s_id];
            if (rad < 0.0f) {
                float cv = env0 ? 0.0f : inf_f;
                if (SUM_IN_BLK) acc_c += cv;
                else out_c[out_off] = cv;
                if (COMPUTE_GRAD) {
                    out_gsoa[0 * sn + out_off] = 0.0f;
                    out_gsoa[1 * sn + out_off] = 0.0f;
                    out_gsoa[2 * sn + out_off] = 0.0f;
                }
                continue;
            }
            if (!env0) {
                if (SUM_IN_BLK) acc_c += inf_f;
                else out_c[out_off] = inf_f;
                if (COMPUTE_GRAD) {
                    out_gsoa[0 * sn + out_off] = 0.0f;
                    out_gsoa[1 * sn + out_off] = 0.0f;
                    out_gsoa[2 * sn + out_off] = 0.0f;
                }
                continue;
            }

            float adj_r = rad + eta_val;
            float px = sph_xyz[0 * sn + out_off];
            float py = sph_xyz[1 * sn + out_off];
            float pz = sph_xyz[2 * sn + out_off];
            int32_t smask_v = USE_MASK ? smask_ptr[m_row * S + s_id] : -1;

            float tc = 0.0f;
            float gx = 0.0f, gy = 0.0f, gz = 0.0f;

            for (int32_t box = 0; box < nb_live; ++box) {
                int32_t bo = box * 24;
                if (pack[bo + 15] <= 0.5f) continue;
                if (px + adj_r < pack[bo + 16] || px - adj_r > pack[bo + 17]) continue;
                if (py + adj_r < pack[bo + 18] || py - adj_r > pack[bo + 19]) continue;
                if (pz + adj_r < pack[bo + 20] || pz - adj_r > pack[bo + 21]) continue;
                if (USE_MASK && ((smask_v & olayer_ptr[box]) == 0)) continue;

                float r00 = pack[bo + 0], r01 = pack[bo + 1], r02 = pack[bo + 2];
                float r10 = pack[bo + 3], r11 = pack[bo + 4], r12 = pack[bo + 5];
                float r20 = pack[bo + 6], r21 = pack[bo + 7], r22 = pack[bo + 8];
                float tx = pack[bo + 9], ty = pack[bo + 10], tz = pack[bo + 11];
                float hx = pack[bo + 12], hy = pack[bo + 13], hz = pack[bo + 14];

                float lx = r00 * px + r01 * py + r02 * pz + tx;
                float ly = r10 * px + r11 * py + r12 * pz + ty;
                float lz = r20 * px + r21 * py + r22 * pz + tz;

                float dxb = (lx >= 0.0f ? lx : -lx) - hx;
                float dyb = (ly >= 0.0f ? ly : -ly) - hy;
                float dzb = (lz >= 0.0f ? lz : -lz) - hz;

                float ox = dxb > 0.0f ? dxb : 0.0f;
                float oy = dyb > 0.0f ? dyb : 0.0f;
                float oz = dzb > 0.0f ? dzb : 0.0f;
                float mxyz = dxb > dyb ? dxb : dyb;
                if (dzb > mxyz) mxyz = dzb;

                float out_d = AscendC::Simt::Sqrt(ox * ox + oy * oy + oz * oz);
                float in_d = mxyz < 0.0f ? mxyz : 0.0f;
                float pen = adj_r - (out_d + in_d);
                if (pen <= 0.0f) continue;

                bool use_q = (eta_val > 0.0f) && (pen < eta_val);
                tc += use_q ? ((0.5f / safe_eta) * pen * pen) : (pen - 0.5f * eta_val);
                if (COMPUTE_GRAD) {
                    float sc = use_q ? (pen / safe_eta) : 1.0f;
                    float dx, dy, dz;
                    if (out_d > 1.0e-6f) {
                        float inv_od = 1.0f / out_d;
                        dx = ox * inv_od;
                        dy = oy * inv_od;
                        dz = oz * inv_od;
                    } else {
                        float f1d = dxb - mxyz;
                        bool f1 = (f1d >= 0.0f ? f1d : -f1d) < 1.0e-6f;
                        float f2d = dyb - mxyz;
                        bool f2 = (!f1) && ((f2d >= 0.0f ? f2d : -f2d) < 1.0e-6f);
                        dx = f1 ? 1.0f : 0.0f;
                        dy = f2 ? 1.0f : 0.0f;
                        dz = (!f1 && !f2) ? 1.0f : 0.0f;
                    }
                    float gx0 = (lx < 0.0f ? dx : -dx) * sc;
                    float gy0 = (ly < 0.0f ? dy : -dy) * sc;
                    float gz0 = (lz < 0.0f ? dz : -dz) * sc;
                    gx += r00 * gx0 + r10 * gy0 + r20 * gz0;
                    gy += r01 * gx0 + r11 * gy0 + r21 * gz0;
                    gz += r02 * gx0 + r12 * gy0 + r22 * gz0;
                }
            }

            tc *= w_val;
            if (SUM_IN_BLK) acc_c += tc;
            else out_c[out_off] = tc;
            if (COMPUTE_GRAD) {
                out_gsoa[0 * sn + out_off] = gx * w_val;
                out_gsoa[1 * sn + out_off] = gy * w_val;
                out_gsoa[2 * sn + out_off] = gz * w_val;
            }
        }
        if (SUM_IN_BLK) {
            out_c[s_blk * bh + n_idx] = acc_c;
        }
    }
}
#endif

} // namespace

extern "C" __global__ __vector__ void g1_cuboid_static_hoist_ac_kernel(
    GM_ADDR sph_xyz_addr,  // [3, S, B*H]
    GM_ADDR radii_addr,    // [S]
    GM_ADDR pack_addr,     // [1, O, 24]
    GM_ADDR count_addr,    // [1] int32
    GM_ADDR env_addr,      // [B] int32
    GM_ADDR weight_addr,   // [1] float32
    GM_ADDR eta_addr,      // [1] float32
    GM_ADDR smask_addr,    // [mask_rows, S] int32
    GM_ADDR olayer_addr,   // [O] int32
    GM_ADDR out_c_addr,    // [N_SBLK, B*H] if SUM_IN_BLK else [S, B*H]
    GM_ADDR out_gsoa_addr, // [3, S, B*H]
    int32_t B,
    int32_t mask_rows,
    int32_t H,
    int32_t S,
    int32_t O,
    int32_t KS,
    int32_t SUM_IN_BLK,
    int32_t USE_MASK,
    int32_t MASK_SCALAR,
    int32_t COMPUTE_GRAD
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_g1_cuboid_static_hoist_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
        reinterpret_cast<__gm__ const float*>(radii_addr),
        reinterpret_cast<__gm__ const float*>(pack_addr),
        reinterpret_cast<__gm__ const int32_t*>(count_addr),
        reinterpret_cast<__gm__ const int32_t*>(env_addr),
        reinterpret_cast<__gm__ const float*>(weight_addr),
        reinterpret_cast<__gm__ const float*>(eta_addr),
        reinterpret_cast<__gm__ const int32_t*>(smask_addr),
        reinterpret_cast<__gm__ const int32_t*>(olayer_addr),
        reinterpret_cast<__gm__ float*>(out_c_addr),
        reinterpret_cast<__gm__ float*>(out_gsoa_addr),
        B, mask_rows, H, S, O, KS, SUM_IN_BLK, USE_MASK, MASK_SCALAR, COMPUTE_GRAD
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t bh = B * H;
    int32_t sn = S * bh;
    int32_t n_sblk = (S + KS - 1) / KS;
    int32_t n_nblk = (bh + CUB_BN - 1) / CUB_BN;
    int32_t total_tasks = n_sblk * n_nblk;

    AscendC::GlobalTensor<float> g_sph, g_rad, g_pack, g_w, g_eta, g_oc, g_og;
    AscendC::GlobalTensor<int32_t> g_cnt, g_env, g_smask, g_olayer;
    g_sph.SetGlobalBuffer((__gm__ float*)sph_xyz_addr);
    g_rad.SetGlobalBuffer((__gm__ float*)radii_addr);
    g_pack.SetGlobalBuffer((__gm__ float*)pack_addr);
    g_cnt.SetGlobalBuffer((__gm__ int32_t*)count_addr);
    g_env.SetGlobalBuffer((__gm__ int32_t*)env_addr);
    g_w.SetGlobalBuffer((__gm__ float*)weight_addr);
    g_eta.SetGlobalBuffer((__gm__ float*)eta_addr);
    g_smask.SetGlobalBuffer((__gm__ int32_t*)smask_addr);
    g_olayer.SetGlobalBuffer((__gm__ int32_t*)olayer_addr);
    g_oc.SetGlobalBuffer((__gm__ float*)out_c_addr);
    g_og.SetGlobalBuffer((__gm__ float*)out_gsoa_addr);

    int32_t O_AL = ((O + 7) / 8) * 8;
    if (O_AL < 8) O_AL = 8;
    int32_t B_AL = ((B + 7) / 8) * 8;
    if (B_AL < 8) B_AL = 8;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pack, b_ol, b_env, b_f, b_i;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_px, b_py, b_pz, b_acc, b_tc, b_gx, b_gy, b_gz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_lx, b_ly, b_lz, b_dxb, b_dyb, b_dzb;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_ox, b_oy, b_oz, b_od, b_mxyz, b_pen, b_tmp, b_zero;

    pipe.InitBuffer(b_pack, MAX_O * 24 * sizeof(float));
    pipe.InitBuffer(b_ol, O_AL * sizeof(int32_t));
    pipe.InitBuffer(b_env, B_AL * sizeof(int32_t));
    pipe.InitBuffer(b_f, 8 * sizeof(float));
    pipe.InitBuffer(b_i, 8 * sizeof(int32_t));
    pipe.InitBuffer(b_px, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_py, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_pz, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_acc, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_tc, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_gx, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_gy, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_gz, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_lx, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_ly, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_lz, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_dxb, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_dyb, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_dzb, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_ox, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_oy, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_oz, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_od, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_mxyz, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_pen, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_tmp, CUB_BN * sizeof(float));
    pipe.InitBuffer(b_zero, CUB_BN * sizeof(float));

    auto pack_ub = b_pack.Get<float>();
    auto ol_ub = b_ol.Get<int32_t>();
    auto env_ub = b_env.Get<int32_t>();
    auto f_ub = b_f.Get<float>();
    auto i_ub = b_i.Get<int32_t>();
    auto px_ub = b_px.Get<float>(), py_ub = b_py.Get<float>(), pz_ub = b_pz.Get<float>();
    auto acc_ub = b_acc.Get<float>(), tc_ub = b_tc.Get<float>();
    auto gx_ub = b_gx.Get<float>(), gy_ub = b_gy.Get<float>(), gz_ub = b_gz.Get<float>();
    auto lx_ub = b_lx.Get<float>(), ly_ub = b_ly.Get<float>(), lz_ub = b_lz.Get<float>();
    auto dxb_ub = b_dxb.Get<float>(), dyb_ub = b_dyb.Get<float>(), dzb_ub = b_dzb.Get<float>();
    auto ox_ub = b_ox.Get<float>(), oy_ub = b_oy.Get<float>(), oz_ub = b_oz.Get<float>();
    auto od_ub = b_od.Get<float>(), mxyz_ub = b_mxyz.Get<float>(), pen_ub = b_pen.Get<float>();
    auto tmp_ub = b_tmp.Get<float>(), zero_ub = b_zero.Get<float>();

    AscendC::Duplicate(zero_ub, 0.0f, CUB_BN);

    dma_load(i_ub, g_cnt, 0, 1);
    dma_load(f_ub, g_w, 0, 1);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    int32_t nb_live = i_ub.GetValue(0);
    if (nb_live > O) nb_live = O;
    if (nb_live > MAX_O) nb_live = MAX_O;
    float w_val = f_ub.GetValue(0);

    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
    dma_load(f_ub, g_eta, 0, 1);
    dma_load(env_ub, g_env, 0, B);
    if (nb_live > 0) {
        dma_load(pack_ub, g_pack, 0, nb_live * 24);
        if (USE_MASK) dma_load(ol_ub, g_olayer, 0, nb_live);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
    float eta_val = f_ub.GetValue(0);
    float safe_eta = eta_val > 0.0f ? eta_val : 1.0f;
    float inf_f = __builtin_inff();

    for (int32_t task = bid; task < total_tasks; task += bnum) {
        int32_t s_blk = task / n_nblk;
        int32_t n_blk = task - s_blk * n_nblk;
        int32_t n0 = n_blk * CUB_BN;
        int32_t bn = (bh - n0) < CUB_BN ? (bh - n0) : CUB_BN;

        bool all_env0 = true;
        for (int32_t i = 0; i < bn; ++i) {
            if (env_ub.GetValue((n0 + i) / H) != 0) { all_env0 = false; break; }
        }

        if (SUM_IN_BLK) {
            AscendC::Duplicate(acc_ub, 0.0f, CUB_BN);
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (int32_t ks_i = 0; ks_i < KS; ++ks_i) {
            int32_t s_id = s_blk * KS + ks_i;
            if (s_id >= S) break;

            int32_t out_off = s_id * bh + n0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
            dma_load(f_ub, g_rad, s_id, 1);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            float rad = f_ub.GetValue(0);

            if (rad < 0.0f) {
                for (int32_t i = 0; i < bn; ++i) {
                    float cv = (env_ub.GetValue((n0 + i) / H) == 0) ? 0.0f : inf_f;
                    tc_ub.SetValue(i, cv);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                if (SUM_IN_BLK) {
                    AscendC::Add(acc_ub, acc_ub, tc_ub, CUB_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                if (!SUM_IN_BLK) dma_store(g_oc, tc_ub, out_off, bn);
                if (COMPUTE_GRAD) {
                    dma_store(g_og, zero_ub, 0 * sn + out_off, bn);
                    dma_store(g_og, zero_ub, 1 * sn + out_off, bn);
                    dma_store(g_og, zero_ub, 2 * sn + out_off, bn);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
                continue;
            }

            float adj_r = rad + eta_val;
            dma_load(px_ub, g_sph, 0 * sn + out_off, bn);
            dma_load(py_ub, g_sph, 1 * sn + out_off, bn);
            dma_load(pz_ub, g_sph, 2 * sn + out_off, bn);
            int32_t smask_s = -1;
            if (USE_MASK && MASK_SCALAR) {
                dma_load(i_ub, g_smask, s_id, 1);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            if (USE_MASK && MASK_SCALAR) smask_s = i_ub.GetValue(0);

            float sx_lo = 1.0e9f, sx_hi = -1.0e9f;
            float sy_lo = 1.0e9f, sy_hi = -1.0e9f;
            float sz_lo = 1.0e9f, sz_hi = -1.0e9f;
            for (int32_t i = 0; i < bn; ++i) {
                float px = px_ub.GetValue(i), py = py_ub.GetValue(i), pz = pz_ub.GetValue(i);
                if (px < sx_lo) sx_lo = px;
                if (px > sx_hi) sx_hi = px;
                if (py < sy_lo) sy_lo = py;
                if (py > sy_hi) sy_hi = py;
                if (pz < sz_lo) sz_lo = pz;
                if (pz > sz_hi) sz_hi = pz;
            }
            sx_lo -= adj_r; sx_hi += adj_r;
            sy_lo -= adj_r; sy_hi += adj_r;
            sz_lo -= adj_r; sz_hi += adj_r;

            AscendC::Duplicate(tc_ub, 0.0f, CUB_BN);
            if (COMPUTE_GRAD) {
                AscendC::Duplicate(gx_ub, 0.0f, CUB_BN);
                AscendC::Duplicate(gy_ub, 0.0f, CUB_BN);
                AscendC::Duplicate(gz_ub, 0.0f, CUB_BN);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t box = 0; box < nb_live; ++box) {
                int32_t bo = box * 24;
                if (pack_ub.GetValue(bo + 15) <= 0.5f) continue;
                if (sx_hi < pack_ub.GetValue(bo + 16) || sx_lo > pack_ub.GetValue(bo + 17)) continue;
                if (sy_hi < pack_ub.GetValue(bo + 18) || sy_lo > pack_ub.GetValue(bo + 19)) continue;
                if (sz_hi < pack_ub.GetValue(bo + 20) || sz_lo > pack_ub.GetValue(bo + 21)) continue;
                int32_t ol_b = USE_MASK ? ol_ub.GetValue(box) : -1;
                if (USE_MASK && MASK_SCALAR && ((smask_s & ol_b) == 0)) continue;

                float r00 = pack_ub.GetValue(bo + 0), r01 = pack_ub.GetValue(bo + 1), r02 = pack_ub.GetValue(bo + 2);
                float r10 = pack_ub.GetValue(bo + 3), r11 = pack_ub.GetValue(bo + 4), r12 = pack_ub.GetValue(bo + 5);
                float r20 = pack_ub.GetValue(bo + 6), r21 = pack_ub.GetValue(bo + 7), r22 = pack_ub.GetValue(bo + 8);
                float tx = pack_ub.GetValue(bo + 9), ty = pack_ub.GetValue(bo + 10), tz = pack_ub.GetValue(bo + 11);
                float hx = pack_ub.GetValue(bo + 12), hy = pack_ub.GetValue(bo + 13), hz = pack_ub.GetValue(bo + 14);

                // Vectorized OBB local transform across all CUB_BN=128 lanes!
                AscendC::Muls(lx_ub, px_ub, r00, CUB_BN);
                AscendC::Muls(tmp_ub, py_ub, r01, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lx_ub, lx_ub, tmp_ub, CUB_BN);
                AscendC::Muls(tmp_ub, pz_ub, r02, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lx_ub, lx_ub, tmp_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(lx_ub, lx_ub, tx, CUB_BN);

                AscendC::Muls(ly_ub, px_ub, r10, CUB_BN);
                AscendC::Muls(tmp_ub, py_ub, r11, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ly_ub, ly_ub, tmp_ub, CUB_BN);
                AscendC::Muls(tmp_ub, pz_ub, r12, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(ly_ub, ly_ub, tmp_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ly_ub, ly_ub, ty, CUB_BN);

                AscendC::Muls(lz_ub, px_ub, r20, CUB_BN);
                AscendC::Muls(tmp_ub, py_ub, r21, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lz_ub, lz_ub, tmp_ub, CUB_BN);
                AscendC::Muls(tmp_ub, pz_ub, r22, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(lz_ub, lz_ub, tmp_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(lz_ub, lz_ub, tz, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();

                // Vectorized box SDF across all 128 lanes
                AscendC::Abs(dxb_ub, lx_ub, CUB_BN);
                AscendC::Abs(dyb_ub, ly_ub, CUB_BN);
                AscendC::Abs(dzb_ub, lz_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(dxb_ub, dxb_ub, -hx, CUB_BN);
                AscendC::Adds(dyb_ub, dyb_ub, -hy, CUB_BN);
                AscendC::Adds(dzb_ub, dzb_ub, -hz, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Max(ox_ub, dxb_ub, zero_ub, CUB_BN);
                AscendC::Max(oy_ub, dyb_ub, zero_ub, CUB_BN);
                AscendC::Max(oz_ub, dzb_ub, zero_ub, CUB_BN);
                AscendC::Max(mxyz_ub, dxb_ub, dyb_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max(mxyz_ub, mxyz_ub, dzb_ub, CUB_BN);
                AscendC::Mul(od_ub, ox_ub, ox_ub, CUB_BN);
                AscendC::Mul(tmp_ub, oy_ub, oy_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(od_ub, od_ub, tmp_ub, CUB_BN);
                AscendC::Mul(tmp_ub, oz_ub, oz_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(od_ub, od_ub, tmp_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(od_ub, od_ub, CUB_BN);
                AscendC::Min(tmp_ub, mxyz_ub, zero_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmp_ub, od_ub, tmp_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(pen_ub, tmp_ub, -1.0f, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(pen_ub, pen_ub, adj_r, CUB_BN);

                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

                // Sparse penetration accumulation (only active penetrating lanes do scalar work!)
                bool any_pen = false;
                for (int32_t i = 0; i < bn; ++i) {
                    float pen = pen_ub.GetValue(i);
                    if (pen <= 0.0f) continue;
                    int32_t b = (n0 + i) / H;
                    if (!all_env0 && env_ub.GetValue(b) != 0) continue;
                    if (USE_MASK && (!MASK_SCALAR)) {
                        int32_t m_row = b < (mask_rows - 1) ? b : (mask_rows - 1);
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
                        dma_load(i_ub, g_smask, m_row * S + s_id, 1);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                        if ((i_ub.GetValue(0) & ol_b) == 0) continue;
                    }
                    any_pen = true;
                    bool use_q = (eta_val > 0.0f) && (pen < eta_val);
                    float c0 = use_q ? ((0.5f / safe_eta) * pen * pen) : (pen - 0.5f * eta_val);
                    tc_ub.SetValue(i, tc_ub.GetValue(i) + c0);
                    if (COMPUTE_GRAD) {
                        float sc = use_q ? (pen / safe_eta) : 1.0f;
                        float out_d = od_ub.GetValue(i);
                        float dx, dy, dz;
                        if (out_d > 1.0e-6f) {
                            float inv_od = 1.0f / out_d;
                            dx = ox_ub.GetValue(i) * inv_od;
                            dy = oy_ub.GetValue(i) * inv_od;
                            dz = oz_ub.GetValue(i) * inv_od;
                        } else {
                            float mxyz = mxyz_ub.GetValue(i);
                            bool f1 = abs_f32(dxb_ub.GetValue(i) - mxyz) < 1.0e-6f;
                            bool f2 = (!f1) && (abs_f32(dyb_ub.GetValue(i) - mxyz) < 1.0e-6f);
                            dx = f1 ? 1.0f : 0.0f;
                            dy = f2 ? 1.0f : 0.0f;
                            dz = (!f1 && !f2) ? 1.0f : 0.0f;
                        }
                        float gx0 = (lx_ub.GetValue(i) < 0.0f ? dx : -dx) * sc;
                        float gy0 = (ly_ub.GetValue(i) < 0.0f ? dy : -dy) * sc;
                        float gz0 = (lz_ub.GetValue(i) < 0.0f ? dz : -dz) * sc;
                        gx_ub.SetValue(i, gx_ub.GetValue(i) + (r00 * gx0 + r10 * gy0 + r20 * gz0));
                        gy_ub.SetValue(i, gy_ub.GetValue(i) + (r01 * gx0 + r11 * gy0 + r21 * gz0));
                        gz_ub.SetValue(i, gz_ub.GetValue(i) + (r02 * gx0 + r12 * gy0 + r22 * gz0));
                    }
                }
                if (any_pen) {
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                }
            }

            AscendC::Muls(tc_ub, tc_ub, w_val, CUB_BN);
            if (COMPUTE_GRAD) {
                AscendC::Muls(gx_ub, gx_ub, w_val, CUB_BN);
                AscendC::Muls(gy_ub, gy_ub, w_val, CUB_BN);
                AscendC::Muls(gz_ub, gz_ub, w_val, CUB_BN);
            }
            AscendC::PipeBarrier<PIPE_V>();
            if (!all_env0) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                for (int32_t i = 0; i < bn; ++i) {
                    if (env_ub.GetValue((n0 + i) / H) != 0) tc_ub.SetValue(i, inf_f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            }
            if (SUM_IN_BLK) {
                AscendC::Add(acc_ub, acc_ub, tc_ub, CUB_BN);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            if (!SUM_IN_BLK) dma_store(g_oc, tc_ub, out_off, bn);
            if (COMPUTE_GRAD) {
                dma_store(g_og, gx_ub, 0 * sn + out_off, bn);
                dma_store(g_og, gy_ub, 1 * sn + out_off, bn);
                dma_store(g_og, gz_ub, 2 * sn + out_off, bn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }

        if (SUM_IN_BLK) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            dma_store(g_oc, acc_ub, s_blk * bh + n0, bn);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        }
    }
#endif
}

extern "C" int64_t call_g1_cuboid_static_hoist_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t sph_xyz_addr,
    uint64_t radii_addr,
    uint64_t pack_addr,
    uint64_t count_addr,
    uint64_t env_addr,
    uint64_t weight_addr,
    uint64_t eta_addr,
    uint64_t smask_addr,
    uint64_t olayer_addr,
    uint64_t out_c_addr,
    uint64_t out_gsoa_addr,
    int32_t B,
    int32_t mask_rows,
    int32_t H,
    int32_t S,
    int32_t O,
    int32_t KS,
    int32_t SUM_IN_BLK,
    int32_t USE_MASK,
    int32_t MASK_SCALAR,
    int32_t COMPUTE_GRAD
) {
    g1_cuboid_static_hoist_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_xyz_addr),
        reinterpret_cast<GM_ADDR>(radii_addr),
        reinterpret_cast<GM_ADDR>(pack_addr),
        reinterpret_cast<GM_ADDR>(count_addr),
        reinterpret_cast<GM_ADDR>(env_addr),
        reinterpret_cast<GM_ADDR>(weight_addr),
        reinterpret_cast<GM_ADDR>(eta_addr),
        reinterpret_cast<GM_ADDR>(smask_addr),
        reinterpret_cast<GM_ADDR>(olayer_addr),
        reinterpret_cast<GM_ADDR>(out_c_addr),
        reinterpret_cast<GM_ADDR>(out_gsoa_addr),
        B, mask_rows, H, S, O, KS, SUM_IN_BLK, USE_MASK, MASK_SCALAR, COMPUTE_GRAD
    );
    return 0;
}
