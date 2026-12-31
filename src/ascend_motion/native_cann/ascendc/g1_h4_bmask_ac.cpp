// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #5 H4 Direct-SoA Pack + Group-AABB Bitmask Broadphase:
//   1. g1_h4_precompute_rad_ac_kernel  (Vectorized radii+padding precompute)
//   2. g1_h4_pack_bmask_ac_kernel      (950PR 4-warp/block SIMT register-AABB + 32-wide bitmask;
//                                       non-3510 3x 2D-strided MTE2 burst DMA fallback)
// Pairs directly with bmask_compact_ac.cpp and g1_s23_selfcoll_ac.cpp to make the entire
// G1 H4 + S23 self-collision pipeline 100% pure CANN bisheng Ascend C (zero Triton).
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t MAX_G = 64;
constexpr int32_t MAX_G16 = 1024;
constexpr int32_t MAX_P = 2048;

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

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_h4_precompute_rad_vf(
    __gm__ const float* radii,
    __gm__ const float* padding,
    __gm__ const int32_t* ids,
    __gm__ float* rad_out,
    int32_t S,
    int32_t G16
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t stride = bnum * 128;
    for (int32_t i = bid * 128 + tid; i < G16; i += stride) {
        int32_t sid = ids[i];
        rad_out[i] = (sid >= 0 && sid < S) ? (radii[sid] + padding[sid]) : -1.0f;
    }
}

__simt_callee__ __aicore__ inline float warp16_min(float v) {
    float t = AscendC::Simt::WarpShflXorSync(v, 8, 32);
    if (t < v) v = t;
    t = AscendC::Simt::WarpShflXorSync(v, 4, 32);
    if (t < v) v = t;
    t = AscendC::Simt::WarpShflXorSync(v, 2, 32);
    if (t < v) v = t;
    t = AscendC::Simt::WarpShflXorSync(v, 1, 32);
    if (t < v) v = t;
    return v;
}

__simt_callee__ __aicore__ inline float warp16_max(float v) {
    float t = AscendC::Simt::WarpShflXorSync(v, 8, 32);
    if (t > v) v = t;
    t = AscendC::Simt::WarpShflXorSync(v, 4, 32);
    if (t > v) v = t;
    t = AscendC::Simt::WarpShflXorSync(v, 2, 32);
    if (t > v) v = t;
    t = AscendC::Simt::WarpShflXorSync(v, 1, 32);
    if (t > v) v = t;
    return v;
}

// 4 warps/block (128 threads), 1 warp per state st:
//   - Half-warps (16 lanes each) pack 2 groups/iter into packed[st, 0..2, 0..g16-1] coalesced
//   - 4-op WarpShflXorSync reduces 16-sphere group AABBs in registers (zero UB spill)
//   - Each lane stores up to 2 group AABBs (group lane & lane+32) in 12 scalar registers
//   - 32 lanes evaluate 32 pairs in parallel per bitmask word w using WarpShflSync AABB lookup
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_h4_pack_bmask_vf(
    __gm__ const float* xyz_sbh,
    __gm__ const float* rad_g16,
    __gm__ const int32_t* ids,
    __gm__ const int32_t* pair_meta,
    __gm__ float* packed,
    __gm__ uint32_t* bmask,
    __gm__ int32_t* hit_cnt,
    int32_t N,
    int32_t S,
    int32_t G,
    int32_t P,
    int32_t NW,
    int32_t NW_AL
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t g16 = G * 16;
    int32_t sn = S * N;
    int32_t half_id = lane >> 4;
    int32_t k16 = lane & 15;

    int32_t w_stride = bnum * 4;
    int32_t st0 = wid * bnum + bid;

    for (int32_t st = st0; st < N; st += w_stride) {
        int32_t dst_base = st * (3 * g16);
        float xlo0 = 1.0e30f, xhi0 = -1.0e30f, ylo0 = 1.0e30f, yhi0 = -1.0e30f, zlo0 = 1.0e30f, zhi0 = -1.0e30f;
        float xlo1 = 1.0e30f, xhi1 = -1.0e30f, ylo1 = 1.0e30f, yhi1 = -1.0e30f, zlo1 = 1.0e30f, zhi1 = -1.0e30f;

        for (int32_t g0 = 0; g0 < G; g0 += 2) {
            int32_t g_cur = g0 + half_id;
            float xl = 1.0e30f, xh = -1.0e30f;
            float yl = 1.0e30f, yh = -1.0e30f;
            float zl = 1.0e30f, zh = -1.0e30f;
            if (g_cur < G) {
                int32_t idx = g_cur * 16 + k16;
                int32_t sid = ids[idx];
                float gr = rad_g16[idx];
                float x = (sid >= 0 && sid < S) ? xyz_sbh[0 * sn + sid * N + st] : 0.0f;
                float y = (sid >= 0 && sid < S) ? xyz_sbh[1 * sn + sid * N + st] : 0.0f;
                float z = (sid >= 0 && sid < S) ? xyz_sbh[2 * sn + sid * N + st] : 0.0f;
                packed[dst_base + 0 * g16 + idx] = x;
                packed[dst_base + 1 * g16 + idx] = y;
                packed[dst_base + 2 * g16 + idx] = z;
                if (gr >= 0.0f) {
                    xl = x - gr; xh = x + gr;
                    yl = y - gr; yh = y + gr;
                    zl = z - gr; zh = z + gr;
                }
            }
            xl = warp16_min(xl); xh = warp16_max(xh);
            yl = warp16_min(yl); yh = warp16_max(yh);
            zl = warp16_min(zl); zh = warp16_max(zh);

            // Broadcast half-warp 0 (group g0) and half-warp 1 (group g0+1) to owning lanes
            float xl_a = AscendC::Simt::WarpShflSync(xl, 0, 32);
            float xh_a = AscendC::Simt::WarpShflSync(xh, 0, 32);
            float yl_a = AscendC::Simt::WarpShflSync(yl, 0, 32);
            float yh_a = AscendC::Simt::WarpShflSync(yh, 0, 32);
            float zl_a = AscendC::Simt::WarpShflSync(zl, 0, 32);
            float zh_a = AscendC::Simt::WarpShflSync(zh, 0, 32);
            if (lane == (g0 & 31)) {
                if (g0 < 32) {
                    xlo0 = xl_a; xhi0 = xh_a; ylo0 = yl_a; yhi0 = yh_a; zlo0 = zl_a; zhi0 = zh_a;
                } else {
                    xlo1 = xl_a; xhi1 = xh_a; ylo1 = yl_a; yhi1 = yh_a; zlo1 = zl_a; zhi1 = zh_a;
                }
            }

            int32_t g1 = g0 + 1;
            float xl_b = AscendC::Simt::WarpShflSync(xl, 16, 32);
            float xh_b = AscendC::Simt::WarpShflSync(xh, 16, 32);
            float yl_b = AscendC::Simt::WarpShflSync(yl, 16, 32);
            float yh_b = AscendC::Simt::WarpShflSync(yh, 16, 32);
            float zl_b = AscendC::Simt::WarpShflSync(zl, 16, 32);
            float zh_b = AscendC::Simt::WarpShflSync(zh, 16, 32);
            if (g1 < G && lane == (g1 & 31)) {
                if (g1 < 32) {
                    xlo0 = xl_b; xhi0 = xh_b; ylo0 = yl_b; yhi0 = yh_b; zlo0 = zl_b; zhi0 = zh_b;
                } else {
                    xlo1 = xl_b; xhi1 = xh_b; ylo1 = yl_b; yhi1 = yh_b; zlo1 = zl_b; zhi1 = zh_b;
                }
            }
        }

        // Evaluate 32 group pairs in parallel per bitmask word
        int32_t hit_c = 0;
        for (int32_t w = 0; w < NW; ++w) {
            int32_t p = (w << 5) + lane;
            int32_t ga = 0, gb = 0;
            bool in_range = (p < P);
            if (in_range) {
                int32_t mv = pair_meta[p];
                ga = (mv >> 6) & 63;
                gb = mv & 63;
            }
            int32_t ga_l = ga & 31;
            int32_t gb_l = gb & 31;
            float xlo_a0 = AscendC::Simt::WarpShflSync(xlo0, ga_l, 32);
            float xlo_a1 = AscendC::Simt::WarpShflSync(xlo1, ga_l, 32);
            float xhi_a0 = AscendC::Simt::WarpShflSync(xhi0, ga_l, 32);
            float xhi_a1 = AscendC::Simt::WarpShflSync(xhi1, ga_l, 32);
            float ylo_a0 = AscendC::Simt::WarpShflSync(ylo0, ga_l, 32);
            float ylo_a1 = AscendC::Simt::WarpShflSync(ylo1, ga_l, 32);
            float yhi_a0 = AscendC::Simt::WarpShflSync(yhi0, ga_l, 32);
            float yhi_a1 = AscendC::Simt::WarpShflSync(yhi1, ga_l, 32);
            float zlo_a0 = AscendC::Simt::WarpShflSync(zlo0, ga_l, 32);
            float zlo_a1 = AscendC::Simt::WarpShflSync(zlo1, ga_l, 32);
            float zhi_a0 = AscendC::Simt::WarpShflSync(zhi0, ga_l, 32);
            float zhi_a1 = AscendC::Simt::WarpShflSync(zhi1, ga_l, 32);

            float xlo_b0 = AscendC::Simt::WarpShflSync(xlo0, gb_l, 32);
            float xlo_b1 = AscendC::Simt::WarpShflSync(xlo1, gb_l, 32);
            float xhi_b0 = AscendC::Simt::WarpShflSync(xhi0, gb_l, 32);
            float xhi_b1 = AscendC::Simt::WarpShflSync(xhi1, gb_l, 32);
            float ylo_b0 = AscendC::Simt::WarpShflSync(ylo0, gb_l, 32);
            float ylo_b1 = AscendC::Simt::WarpShflSync(ylo1, gb_l, 32);
            float yhi_b0 = AscendC::Simt::WarpShflSync(yhi0, gb_l, 32);
            float yhi_b1 = AscendC::Simt::WarpShflSync(yhi1, gb_l, 32);
            float zlo_b0 = AscendC::Simt::WarpShflSync(zlo0, gb_l, 32);
            float zlo_b1 = AscendC::Simt::WarpShflSync(zlo1, gb_l, 32);
            float zhi_b0 = AscendC::Simt::WarpShflSync(zhi0, gb_l, 32);
            float zhi_b1 = AscendC::Simt::WarpShflSync(zhi1, gb_l, 32);

            float xla = (ga < 32) ? xlo_a0 : xlo_a1;
            float xha = (ga < 32) ? xhi_a0 : xhi_a1;
            float yla = (ga < 32) ? ylo_a0 : ylo_a1;
            float yha = (ga < 32) ? yhi_a0 : yhi_a1;
            float zla = (ga < 32) ? zlo_a0 : zlo_a1;
            float zha = (ga < 32) ? zhi_a0 : zhi_a1;

            float xlb = (gb < 32) ? xlo_b0 : xlo_b1;
            float xhb = (gb < 32) ? xhi_b0 : xhi_b1;
            float ylb = (gb < 32) ? ylo_b0 : ylo_b1;
            float yhb = (gb < 32) ? yhi_b0 : yhi_b1;
            float zlb = (gb < 32) ? zlo_b0 : zlo_b1;
            float zhb = (gb < 32) ? zhi_b0 : zhi_b1;

            bool ov = in_range &&
                      (xha >= xlb) && (xla <= xhb) &&
                      (yha >= ylb) && (yla <= yhb) &&
                      (zha >= zlb) && (zla <= zhb);
            uint32_t word = ov ? (1u << lane) : 0u;
            word |= AscendC::Simt::WarpShflXorSync(word, 16, 32);
            word |= AscendC::Simt::WarpShflXorSync(word, 8, 32);
            word |= AscendC::Simt::WarpShflXorSync(word, 4, 32);
            word |= AscendC::Simt::WarpShflXorSync(word, 2, 32);
            word |= AscendC::Simt::WarpShflXorSync(word, 1, 32);
            if (lane == 0) {
                bmask[st * NW_AL + w] = word;
                hit_c += __builtin_popcount(word);
            }
        }
        for (int32_t w = NW + lane; w < NW_AL; w += 32) {
            bmask[st * NW_AL + w] = 0u;
        }
        if (lane == 0) {
            hit_cnt[st] = hit_c;
        }
    }
}
#endif

} // namespace

// =============================================================================
// 1. Precompute Packed Group Radii (rad_g16[idx] = radii[sid] + padding[sid] or -1)
// =============================================================================
extern "C" __global__ __vector__ void g1_h4_precompute_rad_ac_kernel(
    GM_ADDR radii_addr,   // [S]
    GM_ADDR padding_addr, // [S]
    GM_ADDR ids_addr,     // [G*16] int32 (sentinel >= S for padding lanes)
    GM_ADDR rad_out_addr, // [G*16]
    int32_t S,
    int32_t G16
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_g1_h4_precompute_rad_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(radii_addr),
        reinterpret_cast<__gm__ const float*>(padding_addr),
        reinterpret_cast<__gm__ const int32_t*>(ids_addr),
        reinterpret_cast<__gm__ float*>(rad_out_addr),
        S, G16
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0) return;

    int32_t S_AL = ((S + 7) / 8) * 8;
    int32_t G16_AL = ((G16 + 7) / 8) * 8;

    AscendC::GlobalTensor<float> g_r, g_p, g_out;
    AscendC::GlobalTensor<int32_t> g_ids;
    g_r.SetGlobalBuffer((__gm__ float*)radii_addr);
    g_p.SetGlobalBuffer((__gm__ float*)padding_addr);
    g_ids.SetGlobalBuffer((__gm__ int32_t*)ids_addr);
    g_out.SetGlobalBuffer((__gm__ float*)rad_out_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_r, b_p, b_ids, b_out;
    pipe.InitBuffer(b_r, S_AL * sizeof(float));
    pipe.InitBuffer(b_p, S_AL * sizeof(float));
    pipe.InitBuffer(b_ids, G16_AL * sizeof(int32_t));
    pipe.InitBuffer(b_out, G16_AL * sizeof(float));

    auto r_ub = b_r.Get<float>(), p_ub = b_p.Get<float>(), out_ub = b_out.Get<float>();
    auto ids_ub = b_ids.Get<int32_t>();

    dma_load(r_ub, g_r, 0, S);
    dma_load(p_ub, g_p, 0, S);
    dma_load(ids_ub, g_ids, 0, G16);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
    AscendC::Add(r_ub, r_ub, p_ub, S);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    for (int32_t i = 0; i < G16; ++i) {
        int32_t sid = ids_ub.GetValue(i);
        float val = (sid >= 0 && sid < S) ? r_ub.GetValue(sid) : -1.0f;
        out_ub.SetValue(i, val);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
    dma_store(g_out, out_ub, 0, G16);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
#endif
}

extern "C" int64_t call_g1_h4_precompute_rad_ac(
    uint32_t blockDim, void* stream,
    uint64_t radii_addr, uint64_t padding_addr, uint64_t ids_addr, uint64_t rad_out_addr,
    int32_t S, int32_t G16
) {
    g1_h4_precompute_rad_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(radii_addr), reinterpret_cast<GM_ADDR>(padding_addr),
        reinterpret_cast<GM_ADDR>(ids_addr), reinterpret_cast<GM_ADDR>(rad_out_addr),
        S, G16
    );
    return 0;
}

// =============================================================================
// 2. Direct-SoA H4 Pack + Group AABB Overlap Bitmask Broadphase
//    Reads xyz_sbh [3, S, N], packs sph_n3g [N, 3, G*16], emits bmask [N_AL, NW_AL] & hit_cnt [N_AL]
// =============================================================================
extern "C" __global__ __vector__ void g1_h4_pack_bmask_ac_kernel(
    GM_ADDR xyz_sbh_addr,   // [3, S, N] float32
    GM_ADDR rad_g16_addr,   // [G*16] float32
    GM_ADDR ids_addr,       // [G*16] int32
    GM_ADDR pair_meta_addr, // [P] int32 ((gp<<12)|(ga<<6)|gb)
    GM_ADDR packed_addr,    // [N, 3, G*16] float32
    GM_ADDR bmask_addr,     // [N_AL, NW_AL] uint32
    GM_ADDR hit_cnt_addr,   // [N_AL] int32
    int32_t N,
    int32_t S,
    int32_t G,
    int32_t P,
    int32_t NW,
    int32_t NW_AL
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_g1_h4_pack_bmask_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(xyz_sbh_addr),
        reinterpret_cast<__gm__ const float*>(rad_g16_addr),
        reinterpret_cast<__gm__ const int32_t*>(ids_addr),
        reinterpret_cast<__gm__ const int32_t*>(pair_meta_addr),
        reinterpret_cast<__gm__ float*>(packed_addr),
        reinterpret_cast<__gm__ uint32_t*>(bmask_addr),
        reinterpret_cast<__gm__ int32_t*>(hit_cnt_addr),
        N, S, G, P, NW, NW_AL
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t BN = 8;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t g16 = G * 16;
    int32_t g16_al = ((g16 + 7) / 8) * 8;
    int32_t p_al = ((P + 7) / 8) * 8;
    int32_t nw_pad = ((NW_AL + 7) / 8) * 8;
    if (nw_pad < 8) nw_pad = 8;
    int32_t sn = S * N;
    int32_t n_chunks = (N + BN - 1) / BN;

    AscendC::GlobalTensor<float> g_xyz, g_rad, g_pack;
    AscendC::GlobalTensor<int32_t> g_ids, g_pm, g_cnt;
    AscendC::GlobalTensor<uint32_t> g_bm;

    g_xyz.SetGlobalBuffer((__gm__ float*)xyz_sbh_addr);
    g_rad.SetGlobalBuffer((__gm__ float*)rad_g16_addr);
    g_ids.SetGlobalBuffer((__gm__ int32_t*)ids_addr);
    g_pm.SetGlobalBuffer((__gm__ int32_t*)pair_meta_addr);
    g_pack.SetGlobalBuffer((__gm__ float*)packed_addr);
    g_bm.SetGlobalBuffer((__gm__ uint32_t*)bmask_addr);
    g_cnt.SetGlobalBuffer((__gm__ int32_t*)hit_cnt_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_rad, b_ids, b_pm, b_sx, b_sy, b_sz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_px, b_py, b_pz, b_bm, b_cnt;
    pipe.InitBuffer(b_rad, g16_al * sizeof(float));
    pipe.InitBuffer(b_ids, g16_al * sizeof(int32_t));
    pipe.InitBuffer(b_pm, p_al * sizeof(int32_t));
    pipe.InitBuffer(b_sx, S * BN * sizeof(float));
    pipe.InitBuffer(b_sy, S * BN * sizeof(float));
    pipe.InitBuffer(b_sz, S * BN * sizeof(float));
    pipe.InitBuffer(b_px, g16_al * sizeof(float));
    pipe.InitBuffer(b_py, g16_al * sizeof(float));
    pipe.InitBuffer(b_pz, g16_al * sizeof(float));
    pipe.InitBuffer(b_bm, nw_pad * sizeof(uint32_t));
    pipe.InitBuffer(b_cnt, BN * sizeof(int32_t));

    auto rad_ub = b_rad.Get<float>();
    auto ids_ub = b_ids.Get<int32_t>();
    auto pm_ub = b_pm.Get<int32_t>();
    auto sx_ub = b_sx.Get<float>(), sy_ub = b_sy.Get<float>(), sz_ub = b_sz.Get<float>();
    auto px_ub = b_px.Get<float>(), py_ub = b_py.Get<float>(), pz_ub = b_pz.Get<float>();
    auto bm_ub = b_bm.Get<uint32_t>();
    auto cnt_ub = b_cnt.Get<int32_t>();

    dma_load(rad_ub, g_rad, 0, g16);
    dma_load(ids_ub, g_ids, 0, g16);
    dma_load(pm_ub, g_pm, 0, P);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    float xlo[MAX_G], xhi[MAX_G], ylo[MAX_G], yhi[MAX_G], zlo[MAX_G], zhi[MAX_G];

    for (int32_t ci = bid; ci < n_chunks; ci += bnum) {
        int32_t n0 = ci * BN;
        int32_t bn = (N - n0) < BN ? (N - n0) : BN;
        int32_t src_gap = N - bn;

        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        // 3x 2D-strided MTE2 bursts replace 3*S individual DMAs
        dma_load_strided_f32(sx_ub, g_xyz, 0 * sn + n0, static_cast<uint16_t>(S), bn, src_gap);
        dma_load_strided_f32(sy_ub, g_xyz, 1 * sn + n0, static_cast<uint16_t>(S), bn, src_gap);
        dma_load_strided_f32(sz_ub, g_xyz, 2 * sn + n0, static_cast<uint16_t>(S), bn, src_gap);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (int32_t lane = 0; lane < BN; ++lane) cnt_ub.SetValue(lane, 0);

        for (int32_t lane = 0; lane < bn; ++lane) {
            int32_t st = n0 + lane;
            for (int32_t g = 0; g < G; ++g) {
                float xl = 1.0e30f, xh = -1.0e30f;
                float yl = 1.0e30f, yh = -1.0e30f;
                float zl = 1.0e30f, zh = -1.0e30f;
                int32_t base_g = g * 16;
                for (int32_t k = 0; k < 16; ++k) {
                    int32_t idx = base_g + k;
                    int32_t sid = ids_ub.GetValue(idx);
                    float gr = rad_ub.GetValue(idx);
                    float x = (sid >= 0 && sid < S) ? sx_ub.GetValue(sid * BN + lane) : 0.0f;
                    float y = (sid >= 0 && sid < S) ? sy_ub.GetValue(sid * BN + lane) : 0.0f;
                    float z = (sid >= 0 && sid < S) ? sz_ub.GetValue(sid * BN + lane) : 0.0f;
                    px_ub.SetValue(idx, x);
                    py_ub.SetValue(idx, y);
                    pz_ub.SetValue(idx, z);
                    if (gr >= 0.0f) {
                        if (x - gr < xl) xl = x - gr;
                        if (x + gr > xh) xh = x + gr;
                        if (y - gr < yl) yl = y - gr;
                        if (y + gr > yh) yh = y + gr;
                        if (z - gr < zl) zl = z - gr;
                        if (z + gr > zh) zh = z + gr;
                    }
                }
                xlo[g] = xl; xhi[g] = xh;
                ylo[g] = yl; yhi[g] = yh;
                zlo[g] = zl; zhi[g] = zh;
            }

            for (int32_t w = 0; w < NW_AL; ++w) bm_ub.SetValue(w, 0u);
            int32_t hit_c = 0;
            for (int32_t w = 0; w < NW; ++w) {
                uint32_t word = 0u;
                int32_t p0 = w << 5;
                int32_t p1 = (p0 + 32) < P ? (p0 + 32) : P;
                for (int32_t p = p0; p < p1; ++p) {
                    int32_t mv = pm_ub.GetValue(p);
                    int32_t ga = (mv >> 6) & 63;
                    int32_t gb = mv & 63;
                    bool ov = (xhi[ga] >= xlo[gb]) && (xlo[ga] <= xhi[gb]) &&
                              (yhi[ga] >= ylo[gb]) && (ylo[ga] <= yhi[gb]) &&
                              (zhi[ga] >= zlo[gb]) && (zlo[ga] <= zhi[gb]);
                    if (ov) {
                        word |= (1u << (p - p0));
                        ++hit_c;
                    }
                }
                bm_ub.SetValue(w, word);
            }
            cnt_ub.SetValue(lane, hit_c);

            int32_t dst_base = st * (3 * g16);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
            dma_store(g_pack, px_ub, dst_base + 0 * g16, g16);
            dma_store(g_pack, py_ub, dst_base + 1 * g16, g16);
            dma_store(g_pack, pz_ub, dst_base + 2 * g16, g16);
            dma_store(g_bm, bm_ub, st * NW_AL, NW_AL);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_cnt, cnt_ub, n0, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}

extern "C" int64_t call_g1_h4_pack_bmask_ac(
    uint32_t blockDim, void* stream,
    uint64_t xyz_sbh_addr, uint64_t rad_g16_addr, uint64_t ids_addr,
    uint64_t pair_meta_addr, uint64_t packed_addr, uint64_t bmask_addr, uint64_t hit_cnt_addr,
    int32_t N, int32_t S, int32_t G, int32_t P, int32_t NW, int32_t NW_AL
) {
    g1_h4_pack_bmask_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(xyz_sbh_addr), reinterpret_cast<GM_ADDR>(rad_g16_addr),
        reinterpret_cast<GM_ADDR>(ids_addr), reinterpret_cast<GM_ADDR>(pair_meta_addr),
        reinterpret_cast<GM_ADDR>(packed_addr), reinterpret_cast<GM_ADDR>(bmask_addr),
        reinterpret_cast<GM_ADDR>(hit_cnt_addr), N, S, G, P, NW, NW_AL
    );
    return 0;
}
