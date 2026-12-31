// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #4 K7 (Batched Small Cholesky) and
// K8 (SoA Exact Self-Collision Min-Distance).
//   - K7: 950PR register-resident warp-shuffle SIMT for F <= 32 (4 warps/block)
//         + 2D-strided DMA + Axpy Vector SIMD for F <= 64 / non-3510 targets
//   - K8: 3x 2D-strided MTE2 burst DMA + 16-wide Vector SIMD
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t MAX_F = 64;
constexpr int32_t K8_BN = 16;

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
    int32_t src_gap_elems,
    uint32_t dst_stride_blocks = 0
) {
    uint32_t blen = static_cast<uint32_t>(row_elems * sizeof(float));
    uint32_t sstride = static_cast<uint32_t>(src_gap_elems * sizeof(float));
    AscendC::DataCopyExtParams ep{block_count, blen, sstride, dst_stride_blocks, 0};
    AscendC::DataCopyPadExtParams<float> pp{false, 0, 0, 0.0f};
    AscendC::DataCopyPad(dst, src[elem_offset], ep, pp);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k7_chol_warp_vf(
    __gm__ const float* normal,
    __gm__ const float* rhs,
    __gm__ float* out,
    int32_t N_SYS,
    int32_t F
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t stride_w = (N_SYS <= bnum) ? bnum : (bnum * 4);
    int32_t sid0 = (N_SYS <= bnum) ? (wid == 0 ? bid : N_SYS) : (bid * 4 + wid);

    float col[32];
    for (int32_t sid = sid0; sid < N_SYS; sid += stride_w) {
        int32_t a_base = sid * F * F;
        int32_t v_base = sid * F;
        // Coalesced load: lane c loads column c of upper triangle A[r, c]
        for (int32_t r = 0; r < F; ++r) {
            col[r] = (lane < F && r <= lane) ? normal[a_base + r * F + lane] : 0.0f;
        }
        float y_val = (lane < F) ? rhs[v_base + lane] : 0.0f;

        // Upper-triangular Cholesky: A = U^T U in registers
        for (int32_t k = 0; k < F; ++k) {
            float d2 = AscendC::Simt::WarpShflSync(col[k], k, 32);
            if (d2 < 1.0e-20f) d2 = 1.0e-20f;
            float inv_d = AscendC::Simt::Rsqrt(d2);
            if (lane >= k && lane < F) {
                col[k] *= inv_d;
            }
            for (int32_t r = k + 1; r < F; ++r) {
                float u_kr = AscendC::Simt::WarpShflSync(col[k], r, 32);
                if (lane >= r && lane < F) {
                    col[r] -= u_kr * col[k];
                }
            }
        }

        // Forward substitution: U^T y = rhs
        for (int32_t k = 0; k < F; ++k) {
            float yk = AscendC::Simt::WarpShflSync(y_val, k, 32);
            float diag = AscendC::Simt::WarpShflSync(col[k], k, 32);
            if (diag < 1.0e-20f) diag = 1.0e-20f;
            yk /= diag;
            if (lane == k) y_val = yk;
            if (lane > k && lane < F) y_val -= col[k] * yk;
        }

        // Back substitution: U x = y
        for (int32_t r = F - 1; r >= 0; --r) {
            float term = (lane > r && lane < F) ? (col[r] * y_val) : 0.0f;
            term += AscendC::Simt::WarpShflXorSync(term, 16, 32);
            term += AscendC::Simt::WarpShflXorSync(term, 8, 32);
            term += AscendC::Simt::WarpShflXorSync(term, 4, 32);
            term += AscendC::Simt::WarpShflXorSync(term, 2, 32);
            term += AscendC::Simt::WarpShflXorSync(term, 1, 32);
            if (lane == r) {
                float diag = col[r];
                if (diag < 1.0e-20f) diag = 1.0e-20f;
                y_val = (y_val - term) / diag;
            }
        }

        if (lane < F) {
            out[v_base + lane] = y_val;
        }
    }
}

// 950PR 4-warp (128-thread) warp-parallel SIMT K8 exact self-collision min-distance:
//   - 1 warp (32 lanes) per state b -> 224 states in 1 wave across 56 AIV cores
//   - For S_TOT <= 64 (Franka S=61), caches ALL spheres ONCE in 6 warp registers (zero GM sphere
//     reads in the pair loop; 100% WarpShflSync lookup!). Falls back to L1 GM loads for S > 64.
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_k8_self_min_dist_soa_vf(
    __gm__ const float* sph_xyz,
    __gm__ const int32_t* pa,
    __gm__ const int32_t* pb,
    __gm__ const float* rsum,
    __gm__ const uint8_t* valid_p,
    __gm__ float* out,
    int32_t B_TOT,
    int32_t S_TOT,
    int32_t P_TOT
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t sb = S_TOT * B_TOT;
    int32_t b0 = (B_TOT <= bnum) ? (wid == 0 ? bid : B_TOT) : (bid * 4 + wid);
    int32_t stride = (B_TOT <= bnum) ? bnum : (bnum * 4);
    int32_t p_end = ((P_TOT + 31) / 32) * 32;

    if (S_TOT <= 64) {
        int32_t s0 = lane;
        int32_t s1 = lane + 32;
        bool has_s0 = (s0 < S_TOT);
        bool has_s1 = (s1 < S_TOT);
        for (int32_t b = b0; b < B_TOT; b += stride) {
            float sx0 = has_s0 ? sph_xyz[0 * sb + s0 * B_TOT + b] : 0.0f;
            float sy0 = has_s0 ? sph_xyz[1 * sb + s0 * B_TOT + b] : 0.0f;
            float sz0 = has_s0 ? sph_xyz[2 * sb + s0 * B_TOT + b] : 0.0f;
            float sx1 = has_s1 ? sph_xyz[0 * sb + s1 * B_TOT + b] : 0.0f;
            float sy1 = has_s1 ? sph_xyz[1 * sb + s1 * B_TOT + b] : 0.0f;
            float sz1 = has_s1 ? sph_xyz[2 * sb + s1 * B_TOT + b] : 0.0f;

            float mn = 1.0e6f;
            for (int32_t p = lane; p < p_end; p += 32) {
                bool ok = (p < P_TOT) && (valid_p[p] != 0);
                int32_t ia = ok ? pa[p] : 0;
                int32_t ib = ok ? pb[p] : 0;
                float rs = ok ? rsum[p] : 0.0f;
                int32_t ial = ia & 31;
                int32_t ibl = ib & 31;

                float ax0 = AscendC::Simt::WarpShflSync(sx0, ial, 32);
                float ax1 = AscendC::Simt::WarpShflSync(sx1, ial, 32);
                float ay0 = AscendC::Simt::WarpShflSync(sy0, ial, 32);
                float ay1 = AscendC::Simt::WarpShflSync(sy1, ial, 32);
                float az0 = AscendC::Simt::WarpShflSync(sz0, ial, 32);
                float az1 = AscendC::Simt::WarpShflSync(sz1, ial, 32);

                float bx0 = AscendC::Simt::WarpShflSync(sx0, ibl, 32);
                float bx1 = AscendC::Simt::WarpShflSync(sx1, ibl, 32);
                float by0 = AscendC::Simt::WarpShflSync(sy0, ibl, 32);
                float by1 = AscendC::Simt::WarpShflSync(sy1, ibl, 32);
                float bz0 = AscendC::Simt::WarpShflSync(sz0, ibl, 32);
                float bz1 = AscendC::Simt::WarpShflSync(sz1, ibl, 32);

                if (ok) {
                    float dx = ((ia < 32) ? ax0 : ax1) - ((ib < 32) ? bx0 : bx1);
                    float dy = ((ia < 32) ? ay0 : ay1) - ((ib < 32) ? by0 : by1);
                    float dz = ((ia < 32) ? az0 : az1) - ((ib < 32) ? bz0 : bz1);
                    float d = AscendC::Simt::Sqrt(dx * dx + dy * dy + dz * dz) - rs;
                    if (d < mn) mn = d;
                }
            }
            float t = AscendC::Simt::WarpShflXorSync(mn, 16, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 8, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 4, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 2, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 1, 32);
            if (t < mn) mn = t;
            if (lane == 0) {
                out[b] = mn;
            }
        }
    } else {
        for (int32_t b = b0; b < B_TOT; b += stride) {
            float mn = 1.0e6f;
            for (int32_t p = lane; p < P_TOT; p += 32) {
                if (valid_p[p] != 0) {
                    int32_t ia = pa[p];
                    int32_t ib = pb[p];
                    float rs = rsum[p];
                    int32_t oa = ia * B_TOT + b;
                    int32_t ob = ib * B_TOT + b;
                    float dx = sph_xyz[0 * sb + oa] - sph_xyz[0 * sb + ob];
                    float dy = sph_xyz[1 * sb + oa] - sph_xyz[1 * sb + ob];
                    float dz = sph_xyz[2 * sb + oa] - sph_xyz[2 * sb + ob];
                    float d = AscendC::Simt::Sqrt(dx * dx + dy * dy + dz * dz) - rs;
                    if (d < mn) mn = d;
                }
            }
            float t = AscendC::Simt::WarpShflXorSync(mn, 16, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 8, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 4, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 2, 32);
            if (t < mn) mn = t;
            t = AscendC::Simt::WarpShflXorSync(mn, 1, 32);
            if (t < mn) mn = t;
            if (lane == 0) {
                out[b] = mn;
            }
        }
    }
}
#endif

__aicore__ inline void k7_chol_vec_impl(
    GM_ADDR normal_addr,
    GM_ADDR rhs_addr,
    GM_ADDR out_addr,
    int32_t N_SYS,
    int32_t F
) {
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t F_AL = ((F + 7) / 8) * 8;
    if (F_AL < 8) F_AL = 8;

    AscendC::GlobalTensor<float> g_norm, g_rhs, g_out;
    g_norm.SetGlobalBuffer((__gm__ float*)normal_addr);
    g_rhs.SetGlobalBuffer((__gm__ float*)rhs_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_u, b_y, b_x, b_tmp, b_red;
    pipe.InitBuffer(b_u, F * F_AL * sizeof(float));
    pipe.InitBuffer(b_y, F_AL * sizeof(float));
    pipe.InitBuffer(b_x, F_AL * sizeof(float));
    pipe.InitBuffer(b_tmp, F_AL * sizeof(float));
    pipe.InitBuffer(b_red, 8 * sizeof(float));

    auto U = b_u.Get<float>();
    auto y_ub = b_y.Get<float>();
    auto x_ub = b_x.Get<float>();
    auto tmp = b_tmp.Get<float>();
    auto red = b_red.Get<float>();

    float piv[MAX_F];
    float x_loc[MAX_F];

    for (int32_t sid = bid; sid < N_SYS; sid += bnum) {
        int32_t a_base = sid * F * F;
        int32_t v_base = sid * F;
        if (sid != bid) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        }
        // Single 2D-strided MTE2 burst for entire F x F matrix
        dma_load_strided_f32(U, g_norm, a_base, static_cast<uint16_t>(F), F, 0, 0);
        dma_load(y_ub, g_rhs, v_base, F);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (int32_t r = 0; r < F; ++r) {
            int32_t ro = r * F_AL;
            for (int32_t c = 0; c < r; ++c) U.SetValue(ro + c, 0.0f);
            for (int32_t c = F; c < F_AL; ++c) U.SetValue(ro + c, 0.0f);
        }
        for (int32_t r = F; r < F_AL; ++r) y_ub.SetValue(r, 0.0f);

        for (int32_t k = 0; k < F; ++k) {
            int32_t ko = k * F_AL;
            float d2 = U.GetValue(ko + k);
            if (d2 < 1.0e-20f) d2 = 1.0e-20f;
            float inv_d = 1.0f / __sqrtf(d2);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            AscendC::Muls(U[ko], U[ko], inv_d, F);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for (int32_t i = k + 1; i < F; ++i) {
                piv[i] = -U.GetValue(ko + i);
            }
            for (int32_t i = k + 1; i < F; ++i) {
                AscendC::Axpy(U[i * F_AL], U[ko], piv[i], F);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        }

        for (int32_t k = 0; k < F; ++k) {
            float diag = U.GetValue(k * F_AL + k);
            if (diag < 1.0e-20f) diag = 1.0e-20f;
            float yk = y_ub.GetValue(k) / diag;
            x_loc[k] = yk;
            AscendC::Axpy(y_ub, U[k * F_AL], -yk, F);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        }

        AscendC::Duplicate(x_ub, 0.0f, F_AL);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (int32_t i = F - 1; i >= 0; --i) {
            int32_t ro = i * F_AL;
            float s = x_loc[i];
            if (i + 1 < F) {
                AscendC::Mul(tmp, U[ro], x_ub, F);
                AscendC::WholeReduceSum<float>(red, tmp, F, 1, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
                s -= red.GetValue(0);
            }
            float diag = U.GetValue(ro + i);
            if (diag < 1.0e-20f) diag = 1.0e-20f;
            float xi = s / diag;
            x_loc[i] = xi;
            x_ub.SetValue(i, xi);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_out, x_ub, v_base, F);
    }
}

} // namespace

// =============================================================================
// K7: General Batched Small Cholesky Solver (SIMT F<=32, Vector F<=64)
// =============================================================================
extern "C" __global__ __vector__ void k7_chol_simt_ac_kernel(
    GM_ADDR normal_addr,
    GM_ADDR rhs_addr,
    GM_ADDR out_addr,
    int32_t N_SYS,
    int32_t F
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k7_chol_warp_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(normal_addr),
        reinterpret_cast<__gm__ const float*>(rhs_addr),
        reinterpret_cast<__gm__ float*>(out_addr),
        N_SYS, F
    );
#else
    k7_chol_vec_impl(normal_addr, rhs_addr, out_addr, N_SYS, F);
#endif
}

extern "C" __global__ __aicore__ void k7_chol_ac_kernel(
    GM_ADDR normal_addr,
    GM_ADDR rhs_addr,
    GM_ADDR out_addr,
    int32_t N_SYS,
    int32_t F
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    k7_chol_vec_impl(normal_addr, rhs_addr, out_addr, N_SYS, F);
}

extern "C" int64_t call_k7_chol_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t normal_addr,
    uint64_t rhs_addr,
    uint64_t out_addr,
    int32_t N_SYS,
    int32_t F
) {
    k7_chol_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(normal_addr),
        reinterpret_cast<GM_ADDR>(rhs_addr),
        reinterpret_cast<GM_ADDR>(out_addr),
        N_SYS, F
    );
    return 0;
}

// =============================================================================
// K8: Exact Self-Collision Min-Distance from SoA [3, S, B] Spheres
//     3x 2D-strided MTE2 burst DMA + 16-wide Vector SIMD
// =============================================================================
extern "C" __global__ __vector__ void k8_self_min_dist_soa_ac_kernel(
    GM_ADDR sph_xyz_addr, // [3, S, B] float32
    GM_ADDR pa_addr,      // [P] int32
    GM_ADDR pb_addr,      // [P] int32
    GM_ADDR rsum_addr,    // [P] float32
    GM_ADDR valid_p_addr, // [P] uint8
    GM_ADDR out_addr,     // [B] float32
    int32_t B_TOT,
    int32_t S_TOT,
    int32_t P_TOT
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_k8_self_min_dist_soa_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(sph_xyz_addr),
        reinterpret_cast<__gm__ const int32_t*>(pa_addr),
        reinterpret_cast<__gm__ const int32_t*>(pb_addr),
        reinterpret_cast<__gm__ const float*>(rsum_addr),
        reinterpret_cast<__gm__ const uint8_t*>(valid_p_addr),
        reinterpret_cast<__gm__ float*>(out_addr),
        B_TOT, S_TOT, P_TOT
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t sb = S_TOT * B_TOT;
    int32_t n_tiles = (B_TOT + K8_BN - 1) / K8_BN;
    int32_t P_AL = ((P_TOT + 7) / 8) * 8;
    if (P_AL < 8) P_AL = 8;
    int32_t P_U8_AL = ((P_TOT + 31) / 32) * 32;
    if (P_U8_AL < 32) P_U8_AL = 32;

    AscendC::GlobalTensor<float> g_sph, g_rsum, g_out;
    AscendC::GlobalTensor<int32_t> g_pa, g_pb;
    AscendC::GlobalTensor<uint8_t> g_vp;

    g_sph.SetGlobalBuffer((__gm__ float*)sph_xyz_addr);
    g_pa.SetGlobalBuffer((__gm__ int32_t*)pa_addr);
    g_pb.SetGlobalBuffer((__gm__ int32_t*)pb_addr);
    g_rsum.SetGlobalBuffer((__gm__ float*)rsum_addr);
    g_vp.SetGlobalBuffer((__gm__ uint8_t*)valid_p_addr);
    g_out.SetGlobalBuffer((__gm__ float*)out_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sx, b_sy, b_sz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_pa, b_pb, b_rs, b_vp;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_dx, b_dy, b_dz, b_d, b_min;

    pipe.InitBuffer(b_sx, S_TOT * K8_BN * sizeof(float));
    pipe.InitBuffer(b_sy, S_TOT * K8_BN * sizeof(float));
    pipe.InitBuffer(b_sz, S_TOT * K8_BN * sizeof(float));
    pipe.InitBuffer(b_pa, P_AL * sizeof(int32_t));
    pipe.InitBuffer(b_pb, P_AL * sizeof(int32_t));
    pipe.InitBuffer(b_rs, P_AL * sizeof(float));
    pipe.InitBuffer(b_vp, P_U8_AL * sizeof(uint8_t));
    pipe.InitBuffer(b_dx, K8_BN * sizeof(float));
    pipe.InitBuffer(b_dy, K8_BN * sizeof(float));
    pipe.InitBuffer(b_dz, K8_BN * sizeof(float));
    pipe.InitBuffer(b_d, K8_BN * sizeof(float));
    pipe.InitBuffer(b_min, K8_BN * sizeof(float));

    auto sx_ub = b_sx.Get<float>();
    auto sy_ub = b_sy.Get<float>();
    auto sz_ub = b_sz.Get<float>();
    auto pa_ub = b_pa.Get<int32_t>();
    auto pb_ub = b_pb.Get<int32_t>();
    auto rs_ub = b_rs.Get<float>();
    auto vp_ub = b_vp.Get<uint8_t>();
    auto dx_ub = b_dx.Get<float>();
    auto dy_ub = b_dy.Get<float>();
    auto dz_ub = b_dz.Get<float>();
    auto d_ub = b_d.Get<float>();
    auto min_ub = b_min.Get<float>();

    dma_load(pa_ub, g_pa, 0, P_TOT);
    dma_load(pb_ub, g_pb, 0, P_TOT);
    dma_load(rs_ub, g_rsum, 0, P_TOT);
    dma_load(vp_ub, g_vp, 0, P_TOT);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    for (int32_t t = bid; t < n_tiles; t += bnum) {
        int32_t b0 = t * K8_BN;
        int32_t bn = (B_TOT - b0) < K8_BN ? (B_TOT - b0) : K8_BN;
        int32_t bn_al = ((bn + 7) / 8) * 8;
        uint32_t dst_gap_blks = static_cast<uint32_t>((K8_BN - bn_al) / 8);
        int32_t src_gap = B_TOT - bn;

        if (t != bid) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
        }
        // 3x 2D-strided MTE2 burst DMA replaces 3*S_TOT individual DMA calls
        dma_load_strided_f32(sx_ub, g_sph, 0 * sb + b0, static_cast<uint16_t>(S_TOT), bn, src_gap, dst_gap_blks);
        dma_load_strided_f32(sy_ub, g_sph, 1 * sb + b0, static_cast<uint16_t>(S_TOT), bn, src_gap, dst_gap_blks);
        dma_load_strided_f32(sz_ub, g_sph, 2 * sb + b0, static_cast<uint16_t>(S_TOT), bn, src_gap, dst_gap_blks);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        AscendC::Duplicate(min_ub, 1.0e6f, K8_BN);

        for (int32_t p = 0; p < P_TOT; ++p) {
            if (vp_ub.GetValue(p) == 0) continue;
            int32_t ia = pa_ub.GetValue(p) * K8_BN;
            int32_t ib = pb_ub.GetValue(p) * K8_BN;
            float rs = rs_ub.GetValue(p);

            AscendC::Sub(dx_ub, sx_ub[ia], sx_ub[ib], K8_BN);
            AscendC::Sub(dy_ub, sy_ub[ia], sy_ub[ib], K8_BN);
            AscendC::Sub(dz_ub, sz_ub[ia], sz_ub[ib], K8_BN);
            AscendC::Mul(dx_ub, dx_ub, dx_ub, K8_BN);
            AscendC::Mul(dy_ub, dy_ub, dy_ub, K8_BN);
            AscendC::Mul(dz_ub, dz_ub, dz_ub, K8_BN);
            AscendC::Add(d_ub, dx_ub, dy_ub, K8_BN);
            AscendC::Add(d_ub, d_ub, dz_ub, K8_BN);
            AscendC::Sqrt(d_ub, d_ub, K8_BN);
            AscendC::Adds(d_ub, d_ub, -rs, K8_BN);
            AscendC::Min(min_ub, min_ub, d_ub, K8_BN);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_out, min_ub, b0, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
#endif
}

extern "C" int64_t call_k8_self_min_dist_soa_ac(
    uint32_t blockDim,
    void* stream,
    uint64_t sph_xyz_addr,
    uint64_t pa_addr,
    uint64_t pb_addr,
    uint64_t rsum_addr,
    uint64_t valid_p_addr,
    uint64_t out_addr,
    int32_t B_TOT,
    int32_t S_TOT,
    int32_t P_TOT
) {
    k8_self_min_dist_soa_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_xyz_addr),
        reinterpret_cast<GM_ADDR>(pa_addr),
        reinterpret_cast<GM_ADDR>(pb_addr),
        reinterpret_cast<GM_ADDR>(rsum_addr),
        reinterpret_cast<GM_ADDR>(valid_p_addr),
        reinterpret_cast<GM_ADDR>(out_addr),
        B_TOT, S_TOT, P_TOT
    );
    return 0;
}
