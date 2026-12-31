// SPDX-License-Identifier: Apache-2.0
// Native CANN Ascend C kernels for PR #5 humanoid_g1 kinematics & wrench reduction:
//   1. g1_link_wrench_ac_kernel      (OPT 4, 64-wide Vector SIMD with vectorized SP Select)
//   2. g1_fk_forward_soa_ac_kernel   (950PR 64-thread SIMT w/ hardware Sincos & coalesced SoA;
//                                     non-3510 DataCopyPad fallback)
//   3. g1_pose_soa_to_aos_t4_ac_kernel (950PR 128-thread SIMT coalesced SoA->AoS unpack)
#include "kernel_operator.h"
#include <cstdint>

namespace {

constexpr int32_t W_BN = 64;
constexpr int32_t FK_BN = 8;
constexpr int32_t MAX_LINKS = 80;
constexpr int32_t MAX_DOF = 64;
constexpr int32_t MAX_LINK_SPH = 512;
constexpr int32_t FK_SPH_BLK = 16;

__aicore__ inline void ac_sincos(float x, float& s, float& c) {
    constexpr float INV_HALF_PI = 0.636619772367581343f;
    constexpr float HP1 = 1.5707962512969970703f;
    constexpr float HP2 = 7.5497894158615964e-8f;
    constexpr float HP3 = -1.997844754509471e-16f;
    float qf = x * INV_HALF_PI;
    int32_t q = static_cast<int32_t>(qf >= 0.0f ? (qf + 0.5f) : (qf - 0.5f));
    float fq = static_cast<float>(q);
    float r = ((x - fq * HP1) - fq * HP2) - fq * HP3;
    float r2 = r * r;
    float sr = r * (1.0f + r2 * (-0.1666666667f + r2 * (0.0083333333f + r2 * (-0.0001984127f + r2 * (2.7557319e-6f - 2.5052108e-8f * r2)))));
    float cr = 1.0f + r2 * (-0.5f + r2 * (0.0416666667f + r2 * (-0.0013888889f + r2 * (2.4801587e-5f - 2.7557319e-7f * r2))));
    int32_t quad = q & 3;
    if (quad == 0) { s = sr; c = cr; }
    else if (quad == 1) { s = cr; c = -sr; }
    else if (quad == 2) { s = -sr; c = -cr; }
    else { s = -cr; c = sr; }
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
// Zero-stack 128-thread SIMT FK when WRITE_T=1 (reuses L2-cached coalesced out_t_soa as parent table)
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_fk_forward_soa_vf(
    __gm__ const float* q_soa,
    __gm__ const int32_t* parents,
    __gm__ const int32_t* kinds,
    __gm__ const int32_t* joints,
    __gm__ const float* fixed_mat,
    __gm__ const float* offset,
    __gm__ const int32_t* tool_links,
    __gm__ const int32_t* sph_link,
    __gm__ const float* sph_local,
    __gm__ float* out_t_soa,
    __gm__ float* out_pose_soa,
    __gm__ float* out_sph_sbh,
    int32_t N, int32_t L, int32_t D, int32_t T_TOOL, int32_t S,
    int32_t WRITE_SPH
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t w_global = wid * bnum + bid;
    int32_t st0 = w_global * 32 + lane;
    int32_t stride = bnum * 128;
    int32_t sn = S * N;

    for (int32_t st = st0; st < N; st += stride) {
        for (int32_t i = 0; i < L; ++i) {
            int32_t p = parents[i];
            int32_t knd = kinds[i];
            int32_t jnt = joints[i];
            const __gm__ float* fm = &fixed_mat[i * 12];
            float a[12];
            if (i == 0 || p < 0 || p == i) {
                for (int32_t c = 0; c < 12; ++c) a[c] = fm[c];
            } else {
                for (int32_t r = 0; r < 3; ++r) {
                    int32_t pbase = (r * L + p) * 4;
                    float p0 = out_t_soa[(pbase + 0) * N + st];
                    float p1 = out_t_soa[(pbase + 1) * N + st];
                    float p2 = out_t_soa[(pbase + 2) * N + st];
                    float p3 = out_t_soa[(pbase + 3) * N + st];
                    a[r * 4 + 0] = p0 * fm[0] + p1 * fm[4] + p2 * fm[8];
                    a[r * 4 + 1] = p0 * fm[1] + p1 * fm[5] + p2 * fm[9];
                    a[r * 4 + 2] = p0 * fm[2] + p1 * fm[6] + p2 * fm[10];
                    a[r * 4 + 3] = p0 * fm[3] + p1 * fm[7] + p2 * fm[11] + p3;
                }
            }
            float dst[12];
            if (knd >= 0 && jnt >= 0) {
                float ang = offset[i * 2 + 0] * q_soa[jnt * N + st] + offset[i * 2 + 1];
                if (knd < 3) {
                    for (int32_t c = 0; c < 12; ++c) dst[c] = a[c];
                    dst[3] = a[3] + a[knd] * ang;
                    dst[7] = a[7] + a[4 + knd] * ang;
                    dst[11] = a[11] + a[8 + knd] * ang;
                } else {
                    float sv, cv;
                    AscendC::Simt::Sincos(ang, sv, cv);
                    for (int32_t r = 0; r < 3; ++r) {
                        float a0 = a[r * 4 + 0], a1 = a[r * 4 + 1], a2 = a[r * 4 + 2];
                        if (knd == 3) {
                            dst[r * 4 + 0] = a0;
                            dst[r * 4 + 1] = a1 * cv + a2 * sv;
                            dst[r * 4 + 2] = a2 * cv - a1 * sv;
                        } else if (knd == 4) {
                            dst[r * 4 + 0] = a0 * cv - a2 * sv;
                            dst[r * 4 + 1] = a1;
                            dst[r * 4 + 2] = a0 * sv + a2 * cv;
                        } else {
                            dst[r * 4 + 0] = a0 * cv + a1 * sv;
                            dst[r * 4 + 1] = a1 * cv - a0 * sv;
                            dst[r * 4 + 2] = a2;
                        }
                        dst[r * 4 + 3] = a[r * 4 + 3];
                    }
                }
            } else {
                for (int32_t c = 0; c < 12; ++c) dst[c] = a[c];
            }
            for (int32_t r = 0; r < 3; ++r) {
                int32_t idx_base = (r * L + i) * 4;
                out_t_soa[(idx_base + 0) * N + st] = dst[r * 4 + 0];
                out_t_soa[(idx_base + 1) * N + st] = dst[r * 4 + 1];
                out_t_soa[(idx_base + 2) * N + st] = dst[r * 4 + 2];
                out_t_soa[(idx_base + 3) * N + st] = dst[r * 4 + 3];
            }
        }

        for (int32_t ti = 0; ti < T_TOOL; ++ti) {
            int32_t l_id = tool_links[ti];
            int32_t b0 = (0 * L + l_id) * 4;
            int32_t b1 = (1 * L + l_id) * 4;
            int32_t b2 = (2 * L + l_id) * 4;
            float m00 = out_t_soa[(b0 + 0) * N + st], m01 = out_t_soa[(b0 + 1) * N + st], m02 = out_t_soa[(b0 + 2) * N + st];
            float m10 = out_t_soa[(b1 + 0) * N + st], m11 = out_t_soa[(b1 + 1) * N + st], m12 = out_t_soa[(b1 + 2) * N + st];
            float m20 = out_t_soa[(b2 + 0) * N + st], m21 = out_t_soa[(b2 + 1) * N + st], m22 = out_t_soa[(b2 + 2) * N + st];
            float qw, qx, qy, qz;
            if (m22 < 0.0f && m00 > m11) {
                float nv = 1.0f + m00 - m11 - m22;
                qw = m21 - m12; qx = nv; qy = m01 + m10; qz = m02 + m20;
            } else if (m22 < 0.0f) {
                float nv = 1.0f - m00 + m11 - m22;
                qw = m02 - m20; qx = m01 + m10; qy = nv; qz = m12 + m21;
            } else if (m00 < -m11) {
                float nv = 1.0f - m00 - m11 + m22;
                qw = m10 - m01; qx = m02 + m20; qy = m12 + m21; qz = nv;
            } else {
                float nv = 1.0f + m00 + m11 + m22;
                qw = nv; qx = m21 - m12; qy = m02 - m20; qz = m10 - m01;
            }
            float n2 = qw * qw + qx * qx + qy * qy + qz * qz;
            float n2c = n2 > 1.0e-24f ? n2 : 1.0e-24f;
            float inv_n = 1.0f / AscendC::Simt::Sqrt(n2c);
            if (qw < 0.0f) inv_n = -inv_n;
            int32_t pb = ti * 7;
            out_pose_soa[(pb + 0) * N + st] = out_t_soa[(b0 + 3) * N + st];
            out_pose_soa[(pb + 1) * N + st] = out_t_soa[(b1 + 3) * N + st];
            out_pose_soa[(pb + 2) * N + st] = out_t_soa[(b2 + 3) * N + st];
            out_pose_soa[(pb + 3) * N + st] = qw * inv_n;
            out_pose_soa[(pb + 4) * N + st] = qx * inv_n;
            out_pose_soa[(pb + 5) * N + st] = qy * inv_n;
            out_pose_soa[(pb + 6) * N + st] = qz * inv_n;
        }

        if (WRITE_SPH) {
            for (int32_t s = 0; s < S; ++s) {
                int32_t l_id = sph_link[s];
                float lx = sph_local[s * 3 + 0];
                float ly = sph_local[s * 3 + 1];
                float lz = sph_local[s * 3 + 2];
                int32_t b0 = (0 * L + l_id) * 4;
                int32_t b1 = (1 * L + l_id) * 4;
                int32_t b2 = (2 * L + l_id) * 4;
                int32_t off = s * N + st;
                out_sph_sbh[0 * sn + off] = out_t_soa[(b0 + 0) * N + st] * lx + out_t_soa[(b0 + 1) * N + st] * ly + out_t_soa[(b0 + 2) * N + st] * lz + out_t_soa[(b0 + 3) * N + st];
                out_sph_sbh[1 * sn + off] = out_t_soa[(b1 + 0) * N + st] * lx + out_t_soa[(b1 + 1) * N + st] * ly + out_t_soa[(b1 + 2) * N + st] * lz + out_t_soa[(b1 + 3) * N + st];
                out_sph_sbh[2 * sn + off] = out_t_soa[(b2 + 0) * N + st] * lx + out_t_soa[(b2 + 1) * N + st] * ly + out_t_soa[(b2 + 2) * N + st] * lz + out_t_soa[(b2 + 3) * N + st];
            }
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void simt_g1_pose_soa_to_aos_vf(
    __gm__ const float* pose_soa,
    __gm__ float* tpos,
    __gm__ float* tquat,
    int32_t N,
    int32_t T_TOOL
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t wid = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t st0 = (wid * bnum + bid) * 32 + lane;
    int32_t stride = bnum * 128;

    for (int32_t st = st0; st < N; st += stride) {
        for (int32_t ti = 0; ti < T_TOOL; ++ti) {
            int32_t sb = ti * 7;
            int32_t pb = (st * T_TOOL + ti) * 3;
            int32_t qb = (st * T_TOOL + ti) * 4;
            tpos[pb + 0] = pose_soa[(sb + 0) * N + st];
            tpos[pb + 1] = pose_soa[(sb + 1) * N + st];
            tpos[pb + 2] = pose_soa[(sb + 2) * N + st];
            tquat[qb + 0] = pose_soa[(sb + 3) * N + st];
            tquat[qb + 1] = pose_soa[(sb + 4) * N + st];
            tquat[qb + 2] = pose_soa[(sb + 5) * N + st];
            tquat[qb + 3] = pose_soa[(sb + 6) * N + st];
        }
    }
}

// 950PR 256-thread (8-warp) coalesced SIMT OPT 4 Link-Reduced Sphere Wrench Reduction
template <bool T_G0, bool T_G1, bool T_SP>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void simt_g1_link_wrench_vf(
    __gm__ const float* sph,
    __gm__ const float* g0,
    __gm__ const float* s0,
    __gm__ const float* g1,
    __gm__ const float* s1,
    __gm__ const int32_t* sp_ia,
    __gm__ const int32_t* sp_ib,
    __gm__ const float* sp_g,
    __gm__ const float* sp_sc,
    __gm__ const int32_t* l_start,
    __gm__ const int32_t* l_end,
    __gm__ const int32_t* l_sp_idx,
    __gm__ float* w_link,
    int32_t N, int32_t S, int32_t L,
    int32_t S0_MODE, int32_t S1_MODE, int32_t SP_MODE
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t sn = S * N;
    int32_t n_blks = (N + 255) / 256;
    int32_t total_tasks = L * n_blks;

    for (int32_t task = bid; task < total_tasks; task += bnum) {
        int32_t lk = task / n_blks;
        int32_t n_blk = task - lk * n_blks;
        int32_t st = n_blk * 256 + tid;
        if (st >= N) continue;

        int32_t s_lo = l_start[lk];
        int32_t s_hi = l_end[lk];

        float afx = 0.0f, afy = 0.0f, afz = 0.0f;
        float amx = 0.0f, amy = 0.0f, amz = 0.0f;

        if (s_lo < s_hi) {
            float sc0_n = (T_G0 && S0_MODE == 1) ? s0[st] : 1.0f;
            float sc1_n = (T_G1 && S1_MODE == 1) ? s1[st] : 1.0f;
            int32_t ia_v = T_SP ? sp_ia[st] : -1;
            int32_t ib_v = T_SP ? sp_ib[st] : -1;
            float sgx = 0.0f, sgy = 0.0f, sgz = 0.0f;
            if constexpr (T_SP) {
                float spsc = (SP_MODE == 1) ? sp_sc[st] : 1.0f;
                sgx = sp_g[0 * N + st] * spsc;
                sgy = sp_g[1 * N + st] * spsc;
                sgz = sp_g[2 * N + st] * spsc;
            }

            bool sp_hit_any = T_SP && (ia_v >= 0 || ib_v >= 0);
            bool s0_per_sph = (T_G0 && S0_MODE == 2);
            bool s1_per_sph = (T_G1 && S1_MODE == 2);

            for (int32_t k_sp = s_lo; k_sp < s_hi; ++k_sp) {
                int32_t s = l_sp_idx[k_sp];
                int32_t off = s * N + st;
                float sx = sph[0 * sn + off];
                float sy = sph[1 * sn + off];
                float sz = sph[2 * sn + off];

                float fx = 0.0f, fy = 0.0f, fz = 0.0f;
                if constexpr (T_G0) {
                    float sc0 = s0_per_sph ? s0[off] : sc0_n;
                    fx = g0[0 * sn + off] * sc0;
                    fy = g0[1 * sn + off] * sc0;
                    fz = g0[2 * sn + off] * sc0;
                }
                if constexpr (T_G1) {
                    float sc1 = s1_per_sph ? s1[off] : sc1_n;
                    fx += g1[0 * sn + off] * sc1;
                    fy += g1[1 * sn + off] * sc1;
                    fz += g1[2 * sn + off] * sc1;
                }
                if constexpr (T_SP) {
                    if (sp_hit_any) {
                        if (ia_v == s) { fx += sgx; fy += sgy; fz += sgz; }
                        else if (ib_v == s) { fx -= sgx; fy -= sgy; fz -= sgz; }
                    }
                }
                afx += fx; afy += fy; afz += fz;
                amx += sy * fz - sz * fy;
                amy += sz * fx - sx * fz;
                amz += sx * fy - sy * fx;
            }
        }

        int32_t wbase = lk * 6 * N + st;
        w_link[wbase + 0 * N] = afx;
        w_link[wbase + 1 * N] = afy;
        w_link[wbase + 2 * N] = afz;
        w_link[wbase + 3 * N] = amx;
        w_link[wbase + 4 * N] = amy;
        w_link[wbase + 5 * N] = amz;
    }
}
#endif

} // namespace

// =============================================================================
// 1. OPT 4: Link-Reduced Sphere Wrench Reduction (64-wide Vector SIMD, Vectorized SP Select)
// =============================================================================
extern "C" __global__ __vector__ void g1_link_wrench_ac_kernel(
    GM_ADDR sph_addr,     // [3, S, N]
    GM_ADDR g0_addr,      // [3, S, N]
    GM_ADDR s0_addr,      // [N] or [S, N]
    GM_ADDR g1_addr,      // [3, S, N]
    GM_ADDR s1_addr,      // [N] or [S, N]
    GM_ADDR sp_ia_addr,   // [N] int32
    GM_ADDR sp_ib_addr,   // [N] int32
    GM_ADDR sp_g_addr,    // [3, N]
    GM_ADDR sp_sc_addr,   // [N]
    GM_ADDR l_start_addr, // [L] int32
    GM_ADDR l_end_addr,   // [L] int32
    GM_ADDR l_sp_idx_addr,// [S_tot] int32
    GM_ADDR w_link_addr,  // [L, 6, N]
    int32_t N,
    int32_t S,
    int32_t L,
    int32_t HAS_G0,
    int32_t HAS_G1,
    int32_t HAS_SP,
    int32_t S0_MODE,
    int32_t S1_MODE,
    int32_t SP_MODE
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if (HAS_G0 && !HAS_G1 && HAS_SP) {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<true, false, true>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    } else if (HAS_G0 && HAS_G1 && HAS_SP) {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<true, true, true>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    } else if (HAS_G0 && !HAS_G1 && !HAS_SP) {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<true, false, false>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    } else if (HAS_G0 && HAS_G1 && !HAS_SP) {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<true, true, false>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    } else if (!HAS_G0 && HAS_G1 && HAS_SP) {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<false, true, true>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    } else if (!HAS_G0 && HAS_G1 && !HAS_SP) {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<false, true, false>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    } else {
        AscendC::Simt::VF_CALL<simt_g1_link_wrench_vf<false, false, true>>(
            AscendC::Simt::Dim3{256, 1, 1},
            reinterpret_cast<__gm__ const float*>(sph_addr),
            reinterpret_cast<__gm__ const float*>(g0_addr),
            reinterpret_cast<__gm__ const float*>(s0_addr),
            reinterpret_cast<__gm__ const float*>(g1_addr),
            reinterpret_cast<__gm__ const float*>(s1_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ia_addr),
            reinterpret_cast<__gm__ const int32_t*>(sp_ib_addr),
            reinterpret_cast<__gm__ const float*>(sp_g_addr),
            reinterpret_cast<__gm__ const float*>(sp_sc_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_start_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_end_addr),
            reinterpret_cast<__gm__ const int32_t*>(l_sp_idx_addr),
            reinterpret_cast<__gm__ float*>(w_link_addr),
            N, S, L, S0_MODE, S1_MODE, SP_MODE
        );
    }
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t sn = S * N;
    int32_t n_blks = (N + W_BN - 1) / W_BN;
    int32_t total_tasks = L * n_blks;

    AscendC::GlobalTensor<float> g_sph, g_g0, g_s0, g_g1, g_s1, g_spg, g_spsc, g_w;
    AscendC::GlobalTensor<int32_t> g_spia, g_spib, g_ls, g_le, g_lsp;

    g_sph.SetGlobalBuffer((__gm__ float*)sph_addr);
    g_g0.SetGlobalBuffer((__gm__ float*)g0_addr);
    g_s0.SetGlobalBuffer((__gm__ float*)s0_addr);
    g_g1.SetGlobalBuffer((__gm__ float*)g1_addr);
    g_s1.SetGlobalBuffer((__gm__ float*)s1_addr);
    g_spia.SetGlobalBuffer((__gm__ int32_t*)sp_ia_addr);
    g_spib.SetGlobalBuffer((__gm__ int32_t*)sp_ib_addr);
    g_spg.SetGlobalBuffer((__gm__ float*)sp_g_addr);
    g_spsc.SetGlobalBuffer((__gm__ float*)sp_sc_addr);
    g_ls.SetGlobalBuffer((__gm__ int32_t*)l_start_addr);
    g_le.SetGlobalBuffer((__gm__ int32_t*)l_end_addr);
    g_lsp.SetGlobalBuffer((__gm__ int32_t*)l_sp_idx_addr);
    g_w.SetGlobalBuffer((__gm__ float*)w_link_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sx, b_sy, b_sz, b_fx, b_fy, b_fz, b_fx1, b_fy1, b_fz1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_sc0, b_sc1, b_sgx, b_sgy, b_sgz, b_t0, b_t1, b_t2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_afx, b_afy, b_afz, b_amx, b_amy, b_amz;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_ia, b_ib, b_iaf, b_ibf, b_ma, b_mb, b_i, b_lsp;

    pipe.InitBuffer(b_sx, W_BN * sizeof(float));
    pipe.InitBuffer(b_sy, W_BN * sizeof(float));
    pipe.InitBuffer(b_sz, W_BN * sizeof(float));
    pipe.InitBuffer(b_fx, W_BN * sizeof(float));
    pipe.InitBuffer(b_fy, W_BN * sizeof(float));
    pipe.InitBuffer(b_fz, W_BN * sizeof(float));
    pipe.InitBuffer(b_fx1, W_BN * sizeof(float));
    pipe.InitBuffer(b_fy1, W_BN * sizeof(float));
    pipe.InitBuffer(b_fz1, W_BN * sizeof(float));
    pipe.InitBuffer(b_sc0, W_BN * sizeof(float));
    pipe.InitBuffer(b_sc1, W_BN * sizeof(float));
    pipe.InitBuffer(b_sgx, W_BN * sizeof(float));
    pipe.InitBuffer(b_sgy, W_BN * sizeof(float));
    pipe.InitBuffer(b_sgz, W_BN * sizeof(float));
    pipe.InitBuffer(b_t0, W_BN * sizeof(float));
    pipe.InitBuffer(b_t1, W_BN * sizeof(float));
    pipe.InitBuffer(b_t2, W_BN * sizeof(float));
    pipe.InitBuffer(b_afx, W_BN * sizeof(float));
    pipe.InitBuffer(b_afy, W_BN * sizeof(float));
    pipe.InitBuffer(b_afz, W_BN * sizeof(float));
    pipe.InitBuffer(b_amx, W_BN * sizeof(float));
    pipe.InitBuffer(b_amy, W_BN * sizeof(float));
    pipe.InitBuffer(b_amz, W_BN * sizeof(float));
    pipe.InitBuffer(b_ia, W_BN * sizeof(int32_t));
    pipe.InitBuffer(b_ib, W_BN * sizeof(int32_t));
    pipe.InitBuffer(b_iaf, W_BN * sizeof(float));
    pipe.InitBuffer(b_ibf, W_BN * sizeof(float));
    pipe.InitBuffer(b_ma, 32 * sizeof(uint8_t));
    pipe.InitBuffer(b_mb, 32 * sizeof(uint8_t));
    pipe.InitBuffer(b_i, 16 * sizeof(int32_t));
    pipe.InitBuffer(b_lsp, MAX_LINK_SPH * sizeof(int32_t));

    auto sx_ub = b_sx.Get<float>(), sy_ub = b_sy.Get<float>(), sz_ub = b_sz.Get<float>();
    auto fx_ub = b_fx.Get<float>(), fy_ub = b_fy.Get<float>(), fz_ub = b_fz.Get<float>();
    auto fx1_ub = b_fx1.Get<float>(), fy1_ub = b_fy1.Get<float>(), fz1_ub = b_fz1.Get<float>();
    auto sc0_ub = b_sc0.Get<float>(), sc1_ub = b_sc1.Get<float>();
    auto sgx_ub = b_sgx.Get<float>(), sgy_ub = b_sgy.Get<float>(), sgz_ub = b_sgz.Get<float>();
    auto t0_ub = b_t0.Get<float>(), t1_ub = b_t1.Get<float>(), t2_ub = b_t2.Get<float>();
    auto afx_ub = b_afx.Get<float>(), afy_ub = b_afy.Get<float>(), afz_ub = b_afz.Get<float>();
    auto amx_ub = b_amx.Get<float>(), amy_ub = b_amy.Get<float>(), amz_ub = b_amz.Get<float>();
    auto ia_ub = b_ia.Get<int32_t>(), ib_ub = b_ib.Get<int32_t>(), i_ub = b_i.Get<int32_t>();
    auto iaf_ub = b_iaf.Get<float>(), ibf_ub = b_ibf.Get<float>();
    auto ma_ub = b_ma.Get<uint8_t>(), mb_ub = b_mb.Get<uint8_t>();
    auto lsp_ub = b_lsp.Get<int32_t>();

    for (int32_t task = bid; task < total_tasks; task += bnum) {
        int32_t lk = task / n_blks;
        int32_t n_blk = task - lk * n_blks;
        int32_t n0 = n_blk * W_BN;
        int32_t bn = (N - n0) < W_BN ? (N - n0) : W_BN;

        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        dma_load(i_ub, g_ls, lk, 1);
        dma_load(i_ub[8], g_le, lk, 1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        int32_t s_lo = i_ub.GetValue(0);
        int32_t s_hi = i_ub.GetValue(8);
        int32_t s_cnt = s_hi - s_lo;

        AscendC::Duplicate(afx_ub, 0.0f, W_BN);
        AscendC::Duplicate(afy_ub, 0.0f, W_BN);
        AscendC::Duplicate(afz_ub, 0.0f, W_BN);
        AscendC::Duplicate(amx_ub, 0.0f, W_BN);
        AscendC::Duplicate(amy_ub, 0.0f, W_BN);
        AscendC::Duplicate(amz_ub, 0.0f, W_BN);
        AscendC::PipeBarrier<PIPE_V>();

        if (s_cnt > 0) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
            if (s_cnt <= MAX_LINK_SPH) {
                dma_load(lsp_ub, g_lsp, s_lo, s_cnt);
            }
            if (HAS_G0 && S0_MODE == 1) dma_load(sc0_ub, g_s0, n0, bn);
            if (HAS_G1 && S1_MODE == 1) dma_load(sc1_ub, g_s1, n0, bn);
            if (HAS_SP) {
                dma_load(ia_ub, g_spia, n0, bn);
                dma_load(ib_ub, g_spib, n0, bn);
                dma_load(sgx_ub, g_spg, 0 * N + n0, bn);
                dma_load(sgy_ub, g_spg, 1 * N + n0, bn);
                dma_load(sgz_ub, g_spg, 2 * N + n0, bn);
                if (SP_MODE == 1) dma_load(t0_ub, g_spsc, n0, bn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
            if (HAS_SP) {
                for (int32_t i = 0; i < bn; ++i) {
                    iaf_ub.SetValue(i, static_cast<float>(ia_ub.GetValue(i)));
                    ibf_ub.SetValue(i, static_cast<float>(ib_ub.GetValue(i)));
                }
                for (int32_t i = bn; i < W_BN; ++i) {
                    iaf_ub.SetValue(i, -1.0f);
                    ibf_ub.SetValue(i, -1.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
                if (SP_MODE == 1) {
                    AscendC::Mul(sgx_ub, sgx_ub, t0_ub, W_BN);
                    AscendC::Mul(sgy_ub, sgy_ub, t0_ub, W_BN);
                    AscendC::Mul(sgz_ub, sgz_ub, t0_ub, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            for (int32_t k_sp = 0; k_sp < s_cnt; ++k_sp) {
                int32_t s;
                if (s_cnt <= MAX_LINK_SPH) {
                    s = lsp_ub.GetValue(k_sp);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
                    dma_load(i_ub, g_lsp, s_lo + k_sp, 1);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
                    s = i_ub.GetValue(0);
                }
                int32_t off = s * N + n0;

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                dma_load(sx_ub, g_sph, 0 * sn + off, bn);
                dma_load(sy_ub, g_sph, 1 * sn + off, bn);
                dma_load(sz_ub, g_sph, 2 * sn + off, bn);
                if (HAS_G0) {
                    dma_load(fx_ub, g_g0, 0 * sn + off, bn);
                    dma_load(fy_ub, g_g0, 1 * sn + off, bn);
                    dma_load(fz_ub, g_g0, 2 * sn + off, bn);
                    if (S0_MODE == 2) dma_load(sc0_ub, g_s0, off, bn);
                }
                if (HAS_G1) {
                    dma_load(fx1_ub, g_g1, 0 * sn + off, bn);
                    dma_load(fy1_ub, g_g1, 1 * sn + off, bn);
                    dma_load(fz1_ub, g_g1, 2 * sn + off, bn);
                    if (S1_MODE == 2) dma_load(sc1_ub, g_s1, off, bn);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                if (HAS_G0) {
                    if (S0_MODE == 1 || S0_MODE == 2) {
                        AscendC::Mul(fx_ub, fx_ub, sc0_ub, W_BN);
                        AscendC::Mul(fy_ub, fy_ub, sc0_ub, W_BN);
                        AscendC::Mul(fz_ub, fz_ub, sc0_ub, W_BN);
                    }
                } else {
                    AscendC::Duplicate(fx_ub, 0.0f, W_BN);
                    AscendC::Duplicate(fy_ub, 0.0f, W_BN);
                    AscendC::Duplicate(fz_ub, 0.0f, W_BN);
                }

                if (HAS_G1) {
                    if (S1_MODE == 1 || S1_MODE == 2) {
                        AscendC::Mul(fx1_ub, fx1_ub, sc1_ub, W_BN);
                        AscendC::Mul(fy1_ub, fy1_ub, sc1_ub, W_BN);
                        AscendC::Mul(fz1_ub, fz1_ub, sc1_ub, W_BN);
                    }
                    AscendC::Add(fx_ub, fx_ub, fx1_ub, W_BN);
                    AscendC::Add(fy_ub, fy_ub, fy1_ub, W_BN);
                    AscendC::Add(fz_ub, fz_ub, fz1_ub, W_BN);
                }

                if (HAS_SP) {
                    // 100% Vectorized SP force addition/subtraction (zero V_S / S_V stall!)
                    float sf = static_cast<float>(s);
                    AscendC::CompareScalar(ma_ub, iaf_ub, sf, AscendC::CMPMODE::EQ, W_BN);
                    AscendC::CompareScalar(mb_ub, ibf_ub, sf, AscendC::CMPMODE::EQ, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Sub(t1_ub, fx_ub, sgx_ub, W_BN);
                    AscendC::Add(t0_ub, fx_ub, sgx_ub, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(t2_ub, mb_ub, t1_ub, fx_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(fx_ub, ma_ub, t0_ub, t2_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, W_BN);

                    AscendC::Sub(t1_ub, fy_ub, sgy_ub, W_BN);
                    AscendC::Add(t0_ub, fy_ub, sgy_ub, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(t2_ub, mb_ub, t1_ub, fy_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(fy_ub, ma_ub, t0_ub, t2_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, W_BN);

                    AscendC::Sub(t1_ub, fz_ub, sgz_ub, W_BN);
                    AscendC::Add(t0_ub, fz_ub, sgz_ub, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(t2_ub, mb_ub, t1_ub, fz_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(fz_ub, ma_ub, t0_ub, t2_ub, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, W_BN);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Add(afx_ub, afx_ub, fx_ub, W_BN);
                AscendC::Add(afy_ub, afy_ub, fy_ub, W_BN);
                AscendC::Add(afz_ub, afz_ub, fz_ub, W_BN);

                AscendC::Mul(t0_ub, sy_ub, fz_ub, W_BN);
                AscendC::Mul(t1_ub, sz_ub, fy_ub, W_BN);
                AscendC::Sub(t0_ub, t0_ub, t1_ub, W_BN);
                AscendC::Add(amx_ub, amx_ub, t0_ub, W_BN);

                AscendC::Mul(t0_ub, sz_ub, fx_ub, W_BN);
                AscendC::Mul(t1_ub, sx_ub, fz_ub, W_BN);
                AscendC::Sub(t0_ub, t0_ub, t1_ub, W_BN);
                AscendC::Add(amy_ub, amy_ub, t0_ub, W_BN);

                AscendC::Mul(t0_ub, sx_ub, fy_ub, W_BN);
                AscendC::Mul(t1_ub, sy_ub, fx_ub, W_BN);
                AscendC::Sub(t0_ub, t0_ub, t1_ub, W_BN);
                AscendC::Add(amz_ub, amz_ub, t0_ub, W_BN);
            }
        }

        int32_t wbase = lk * 6 * N + n0;
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        dma_store(g_w, afx_ub, wbase + 0 * N, bn);
        dma_store(g_w, afy_ub, wbase + 1 * N, bn);
        dma_store(g_w, afz_ub, wbase + 2 * N, bn);
        dma_store(g_w, amx_ub, wbase + 3 * N, bn);
        dma_store(g_w, amy_ub, wbase + 4 * N, bn);
        dma_store(g_w, amz_ub, wbase + 5 * N, bn);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
#endif
}

extern "C" int64_t call_g1_link_wrench_ac(
    uint32_t blockDim, void* stream,
    uint64_t sph_addr, uint64_t g0_addr, uint64_t s0_addr,
    uint64_t g1_addr, uint64_t s1_addr,
    uint64_t sp_ia_addr, uint64_t sp_ib_addr, uint64_t sp_g_addr, uint64_t sp_sc_addr,
    uint64_t l_start_addr, uint64_t l_end_addr, uint64_t l_sp_idx_addr,
    uint64_t w_link_addr,
    int32_t N, int32_t S, int32_t L,
    int32_t HAS_G0, int32_t HAS_G1, int32_t HAS_SP,
    int32_t S0_MODE, int32_t S1_MODE, int32_t SP_MODE
) {
    g1_link_wrench_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(sph_addr), reinterpret_cast<GM_ADDR>(g0_addr),
        reinterpret_cast<GM_ADDR>(s0_addr), reinterpret_cast<GM_ADDR>(g1_addr),
        reinterpret_cast<GM_ADDR>(s1_addr), reinterpret_cast<GM_ADDR>(sp_ia_addr),
        reinterpret_cast<GM_ADDR>(sp_ib_addr), reinterpret_cast<GM_ADDR>(sp_g_addr),
        reinterpret_cast<GM_ADDR>(sp_sc_addr), reinterpret_cast<GM_ADDR>(l_start_addr),
        reinterpret_cast<GM_ADDR>(l_end_addr), reinterpret_cast<GM_ADDR>(l_sp_idx_addr),
        reinterpret_cast<GM_ADDR>(w_link_addr),
        N, S, L, HAS_G0, HAS_G1, HAS_SP, S0_MODE, S1_MODE, SP_MODE
    );
    return 0;
}

// =============================================================================
// 2. General Kinematic Tree Forward Kinematics (SoA -> T_soa, POSE_soa, SPH_sbh)
//    950PR 64-thread SIMT w/ hardware Sincos + Rsqrt & coalesced SoA accesses
// =============================================================================
extern "C" __global__ __vector__ void g1_fk_forward_soa_simt_ac_kernel(
    GM_ADDR q_soa_addr,
    GM_ADDR parents_addr,
    GM_ADDR kinds_addr,
    GM_ADDR joints_addr,
    GM_ADDR fixed_mat_addr,
    GM_ADDR offset_addr,
    GM_ADDR tool_links_addr,
    GM_ADDR sph_link_addr,
    GM_ADDR sph_local_addr,
    GM_ADDR out_t_soa_addr,
    GM_ADDR out_pose_soa_addr,
    GM_ADDR out_sph_sbh_addr,
    int32_t N, int32_t L, int32_t D, int32_t T_TOOL, int32_t S,
    int32_t WRITE_SPH
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_g1_fk_forward_soa_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(q_soa_addr),
        reinterpret_cast<__gm__ const int32_t*>(parents_addr),
        reinterpret_cast<__gm__ const int32_t*>(kinds_addr),
        reinterpret_cast<__gm__ const int32_t*>(joints_addr),
        reinterpret_cast<__gm__ const float*>(fixed_mat_addr),
        reinterpret_cast<__gm__ const float*>(offset_addr),
        reinterpret_cast<__gm__ const int32_t*>(tool_links_addr),
        reinterpret_cast<__gm__ const int32_t*>(sph_link_addr),
        reinterpret_cast<__gm__ const float*>(sph_local_addr),
        reinterpret_cast<__gm__ float*>(out_t_soa_addr),
        reinterpret_cast<__gm__ float*>(out_pose_soa_addr),
        reinterpret_cast<__gm__ float*>(out_sph_sbh_addr),
        N, L, D, T_TOOL, S, WRITE_SPH
    );
#endif
}

extern "C" __global__ __aicore__ void g1_fk_forward_soa_ac_kernel(
    GM_ADDR q_soa_addr,        // [D, N]
    GM_ADDR parents_addr,      // [L] int32
    GM_ADDR kinds_addr,        // [L] int32
    GM_ADDR joints_addr,       // [L] int32
    GM_ADDR fixed_mat_addr,    // [L, 12] row-major 3x4
    GM_ADDR offset_addr,       // [L, 2] (mul, add)
    GM_ADDR tool_links_addr,   // [T_TOOL] int32
    GM_ADDR sph_link_addr,     // [S] int32
    GM_ADDR sph_local_addr,    // [S, 3]
    GM_ADDR out_t_soa_addr,    // [3*L*4, N]
    GM_ADDR out_pose_soa_addr, // [T_TOOL*7, N]
    GM_ADDR out_sph_sbh_addr,  // [3, S, N]
    int32_t N,
    int32_t L,
    int32_t D,
    int32_t T_TOOL,
    int32_t S,
    int32_t WRITE_T,
    int32_t WRITE_SPH
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t n_tiles = (N + FK_BN - 1) / FK_BN;
    int32_t L_AL = ((L + 7) / 8) * 8;
    int32_t TT_AL = ((T_TOOL + 7) / 8) * 8;
    if (TT_AL < 8) TT_AL = 8;
    int32_t S_AL = ((S + 7) / 8) * 8;
    if (S_AL < 8) S_AL = 8;

    AscendC::GlobalTensor<float> g_q, g_fm, g_off, g_sloc, g_t, g_pose, g_sph;
    AscendC::GlobalTensor<int32_t> g_par, g_knd, g_jnt, g_tl, g_slk;

    g_q.SetGlobalBuffer((__gm__ float*)q_soa_addr);
    g_par.SetGlobalBuffer((__gm__ int32_t*)parents_addr);
    g_knd.SetGlobalBuffer((__gm__ int32_t*)kinds_addr);
    g_jnt.SetGlobalBuffer((__gm__ int32_t*)joints_addr);
    g_fm.SetGlobalBuffer((__gm__ float*)fixed_mat_addr);
    g_off.SetGlobalBuffer((__gm__ float*)offset_addr);
    g_tl.SetGlobalBuffer((__gm__ int32_t*)tool_links_addr);
    g_slk.SetGlobalBuffer((__gm__ int32_t*)sph_link_addr);
    g_sloc.SetGlobalBuffer((__gm__ float*)sph_local_addr);
    g_t.SetGlobalBuffer((__gm__ float*)out_t_soa_addr);
    g_pose.SetGlobalBuffer((__gm__ float*)out_pose_soa_addr);
    g_sph.SetGlobalBuffer((__gm__ float*)out_sph_sbh_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_par, b_knd, b_jnt, b_tl, b_slk;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_fm, b_off, b_sloc, b_q, b_M, b_pose, b_sout;
    pipe.InitBuffer(b_par, L_AL * sizeof(int32_t));
    pipe.InitBuffer(b_knd, L_AL * sizeof(int32_t));
    pipe.InitBuffer(b_jnt, L_AL * sizeof(int32_t));
    pipe.InitBuffer(b_tl, TT_AL * sizeof(int32_t));
    pipe.InitBuffer(b_slk, S_AL * sizeof(int32_t));
    pipe.InitBuffer(b_fm, L_AL * 12 * sizeof(float));
    pipe.InitBuffer(b_off, L_AL * 2 * sizeof(float));
    pipe.InitBuffer(b_sloc, S_AL * 3 * sizeof(float));
    pipe.InitBuffer(b_q, MAX_DOF * FK_BN * sizeof(float));
    pipe.InitBuffer(b_M, L_AL * 12 * FK_BN * sizeof(float));
    pipe.InitBuffer(b_pose, TT_AL * 7 * FK_BN * sizeof(float));
    pipe.InitBuffer(b_sout, FK_SPH_BLK * 3 * FK_BN * sizeof(float));

    auto par_ub = b_par.Get<int32_t>(), knd_ub = b_knd.Get<int32_t>(), jnt_ub = b_jnt.Get<int32_t>();
    auto tl_ub = b_tl.Get<int32_t>(), slk_ub = b_slk.Get<int32_t>();
    auto fm_ub = b_fm.Get<float>(), off_ub = b_off.Get<float>(), sloc_ub = b_sloc.Get<float>();
    auto q_ub = b_q.Get<float>(), M_ub = b_M.Get<float>(), pose_ub = b_pose.Get<float>(), sout_ub = b_sout.Get<float>();

    dma_load(par_ub, g_par, 0, L);
    dma_load(knd_ub, g_knd, 0, L);
    dma_load(jnt_ub, g_jnt, 0, L);
    dma_load(fm_ub, g_fm, 0, L * 12);
    dma_load(off_ub, g_off, 0, L * 2);
    if (T_TOOL > 0) dma_load(tl_ub, g_tl, 0, T_TOOL);
    if (WRITE_SPH && S > 0) {
        dma_load(slk_ub, g_slk, 0, S);
        dma_load(sloc_ub, g_sloc, 0, S * 3);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

    int32_t lp[MAX_LINKS], lk[MAX_LINKS], lj[MAX_LINKS];
    float lmul[MAX_LINKS], ladd[MAX_LINKS];
    for (int32_t i = 0; i < L; ++i) {
        lp[i] = par_ub.GetValue(i);
        lk[i] = knd_ub.GetValue(i);
        lj[i] = jnt_ub.GetValue(i);
        lmul[i] = off_ub.GetValue(i * 2 + 0);
        ladd[i] = off_ub.GetValue(i * 2 + 1);
    }

    float M_buf[MAX_LINKS * 12];
    int32_t sn = S * N;

    for (int32_t t = bid; t < n_tiles; t += bnum) {
        int32_t n0 = t * FK_BN;
        int32_t bn = (N - n0) < FK_BN ? (N - n0) : FK_BN;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        for (int32_t d = 0; d < D; ++d) {
            dma_load(q_ub[d * FK_BN], g_q, d * N + n0, bn);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (int32_t bi = 0; bi < bn; ++bi) {
            for (int32_t i = 0; i < L; ++i) {
                int32_t p = lp[i], knd = lk[i], jnt = lj[i];
                float a[12];
                if (i == 0 || p < 0 || p == i) {
                    for (int32_t c = 0; c < 12; ++c) a[c] = fm_ub.GetValue(i * 12 + c);
                } else {
                    const float* pm = &M_buf[p * 12];
                    for (int32_t r = 0; r < 3; ++r) {
                        for (int32_t c = 0; c < 3; ++c) {
                            a[r * 4 + c] =
                                pm[r * 4 + 0] * fm_ub.GetValue(i * 12 + 0 * 4 + c) +
                                pm[r * 4 + 1] * fm_ub.GetValue(i * 12 + 1 * 4 + c) +
                                pm[r * 4 + 2] * fm_ub.GetValue(i * 12 + 2 * 4 + c);
                        }
                        a[r * 4 + 3] =
                            pm[r * 4 + 0] * fm_ub.GetValue(i * 12 + 0 * 4 + 3) +
                            pm[r * 4 + 1] * fm_ub.GetValue(i * 12 + 1 * 4 + 3) +
                            pm[r * 4 + 2] * fm_ub.GetValue(i * 12 + 2 * 4 + 3) +
                            pm[r * 4 + 3];
                    }
                }
                float* dst = &M_buf[i * 12];
                if (knd >= 0 && jnt >= 0) {
                    float ang = lmul[i] * q_ub.GetValue(jnt * FK_BN + bi) + ladd[i];
                    if (knd < 3) {
                        for (int32_t c = 0; c < 12; ++c) dst[c] = a[c];
                        for (int32_t r = 0; r < 3; ++r) {
                            dst[r * 4 + 3] = a[r * 4 + 3] + a[r * 4 + knd] * ang;
                        }
                    } else {
                        float sv, cv;
                        ac_sincos(ang, sv, cv);
                        for (int32_t r = 0; r < 3; ++r) {
                            float a0 = a[r * 4 + 0], a1 = a[r * 4 + 1], a2 = a[r * 4 + 2];
                            if (knd == 3) {
                                dst[r * 4 + 0] = a0;
                                dst[r * 4 + 1] = a1 * cv + a2 * sv;
                                dst[r * 4 + 2] = a2 * cv - a1 * sv;
                            } else if (knd == 4) {
                                dst[r * 4 + 0] = a0 * cv - a2 * sv;
                                dst[r * 4 + 1] = a1;
                                dst[r * 4 + 2] = a0 * sv + a2 * cv;
                            } else {
                                dst[r * 4 + 0] = a0 * cv + a1 * sv;
                                dst[r * 4 + 1] = a1 * cv - a0 * sv;
                                dst[r * 4 + 2] = a2;
                            }
                            dst[r * 4 + 3] = a[r * 4 + 3];
                        }
                    }
                } else {
                    for (int32_t c = 0; c < 12; ++c) dst[c] = a[c];
                }
                for (int32_t k = 0; k < 12; ++k) {
                    M_ub.SetValue((i * 12 + k) * FK_BN + bi, dst[k]);
                }
            }

            for (int32_t ti = 0; ti < T_TOOL; ++ti) {
                int32_t l_id = tl_ub.GetValue(ti);
                const float* m = &M_buf[l_id * 12];
                float m00 = m[0], m01 = m[1], m02 = m[2];
                float m10 = m[4], m11 = m[5], m12 = m[6];
                float m20 = m[8], m21 = m[9], m22 = m[10];
                float qw, qx, qy, qz;
                if (m22 < 0.0f && m00 > m11) {
                    float nv = 1.0f + m00 - m11 - m22;
                    qw = m21 - m12; qx = nv; qy = m01 + m10; qz = m02 + m20;
                } else if (m22 < 0.0f) {
                    float nv = 1.0f - m00 + m11 - m22;
                    qw = m02 - m20; qx = m01 + m10; qy = nv; qz = m12 + m21;
                } else if (m00 < -m11) {
                    float nv = 1.0f - m00 - m11 + m22;
                    qw = m10 - m01; qx = m02 + m20; qy = m12 + m21; qz = nv;
                } else {
                    float nv = 1.0f + m00 + m11 + m22;
                    qw = nv; qx = m21 - m12; qy = m02 - m20; qz = m10 - m01;
                }
                float n2 = qw * qw + qx * qx + qy * qy + qz * qz;
                float inv_n = 1.0f / __sqrtf(n2 > 1.0e-24f ? n2 : 1.0e-24f);
                if (qw < 0.0f) inv_n = -inv_n;
                pose_ub.SetValue((ti * 7 + 0) * FK_BN + bi, m[3]);
                pose_ub.SetValue((ti * 7 + 1) * FK_BN + bi, m[7]);
                pose_ub.SetValue((ti * 7 + 2) * FK_BN + bi, m[11]);
                pose_ub.SetValue((ti * 7 + 3) * FK_BN + bi, qw * inv_n);
                pose_ub.SetValue((ti * 7 + 4) * FK_BN + bi, qx * inv_n);
                pose_ub.SetValue((ti * 7 + 5) * FK_BN + bi, qy * inv_n);
                pose_ub.SetValue((ti * 7 + 6) * FK_BN + bi, qz * inv_n);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        if (WRITE_T) {
            for (int32_t i = 0; i < L; ++i) {
                for (int32_t r = 0; r < 3; ++r) {
                    for (int32_t c = 0; c < 4; ++c) {
                        int32_t idx_t = (r * L + i) * 4 + c;
                        dma_store(g_t, M_ub[(i * 12 + r * 4 + c) * FK_BN], idx_t * N + n0, bn);
                    }
                }
            }
        }
        for (int32_t ti = 0; ti < T_TOOL; ++ti) {
            for (int32_t f = 0; f < 7; ++f) {
                dma_store(g_pose, pose_ub[(ti * 7 + f) * FK_BN], (ti * 7 + f) * N + n0, bn);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);

        if (WRITE_SPH) {
            for (int32_t s0 = 0; s0 < S; s0 += FK_SPH_BLK) {
                int32_t sb_cur = (S - s0) < FK_SPH_BLK ? (S - s0) : FK_SPH_BLK;
                for (int32_t ks = 0; ks < sb_cur; ++ks) {
                    int32_t s = s0 + ks;
                    int32_t l_id = slk_ub.GetValue(s);
                    float lx = sloc_ub.GetValue(s * 3 + 0);
                    float ly = sloc_ub.GetValue(s * 3 + 1);
                    float lz = sloc_ub.GetValue(s * 3 + 2);
                    int32_t mbase = l_id * 12 * FK_BN;
                    for (int32_t bi = 0; bi < bn; ++bi) {
                        float wx = M_ub.GetValue(mbase + 0 * FK_BN + bi) * lx
                                 + M_ub.GetValue(mbase + 1 * FK_BN + bi) * ly
                                 + M_ub.GetValue(mbase + 2 * FK_BN + bi) * lz
                                 + M_ub.GetValue(mbase + 3 * FK_BN + bi);
                        float wy = M_ub.GetValue(mbase + 4 * FK_BN + bi) * lx
                                 + M_ub.GetValue(mbase + 5 * FK_BN + bi) * ly
                                 + M_ub.GetValue(mbase + 6 * FK_BN + bi) * lz
                                 + M_ub.GetValue(mbase + 7 * FK_BN + bi);
                        float wz = M_ub.GetValue(mbase + 8 * FK_BN + bi) * lx
                                 + M_ub.GetValue(mbase + 9 * FK_BN + bi) * ly
                                 + M_ub.GetValue(mbase + 10 * FK_BN + bi) * lz
                                 + M_ub.GetValue(mbase + 11 * FK_BN + bi);
                        sout_ub.SetValue((ks * 3 + 0) * FK_BN + bi, wx);
                        sout_ub.SetValue((ks * 3 + 1) * FK_BN + bi, wy);
                        sout_ub.SetValue((ks * 3 + 2) * FK_BN + bi, wz);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
                for (int32_t ks = 0; ks < sb_cur; ++ks) {
                    int32_t off = (s0 + ks) * N + n0;
                    dma_store(g_sph, sout_ub[(ks * 3 + 0) * FK_BN], 0 * sn + off, bn);
                    dma_store(g_sph, sout_ub[(ks * 3 + 1) * FK_BN], 1 * sn + off, bn);
                    dma_store(g_sph, sout_ub[(ks * 3 + 2) * FK_BN], 2 * sn + off, bn);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            }
        }
    }
}

extern "C" int64_t call_g1_fk_forward_soa_ac(
    uint32_t blockDim, void* stream,
    uint64_t q_soa_addr, uint64_t parents_addr, uint64_t kinds_addr, uint64_t joints_addr,
    uint64_t fixed_mat_addr, uint64_t offset_addr, uint64_t tool_links_addr,
    uint64_t sph_link_addr, uint64_t sph_local_addr,
    uint64_t out_t_soa_addr, uint64_t out_pose_soa_addr, uint64_t out_sph_sbh_addr,
    int32_t N, int32_t L, int32_t D, int32_t T_TOOL, int32_t S,
    int32_t WRITE_T, int32_t WRITE_SPH
) {
    if (WRITE_T != 0) {
        g1_fk_forward_soa_simt_ac_kernel<<<blockDim, nullptr, stream>>>(
            reinterpret_cast<GM_ADDR>(q_soa_addr), reinterpret_cast<GM_ADDR>(parents_addr),
            reinterpret_cast<GM_ADDR>(kinds_addr), reinterpret_cast<GM_ADDR>(joints_addr),
            reinterpret_cast<GM_ADDR>(fixed_mat_addr), reinterpret_cast<GM_ADDR>(offset_addr),
            reinterpret_cast<GM_ADDR>(tool_links_addr), reinterpret_cast<GM_ADDR>(sph_link_addr),
            reinterpret_cast<GM_ADDR>(sph_local_addr), reinterpret_cast<GM_ADDR>(out_t_soa_addr),
            reinterpret_cast<GM_ADDR>(out_pose_soa_addr), reinterpret_cast<GM_ADDR>(out_sph_sbh_addr),
            N, L, D, T_TOOL, S, WRITE_SPH
        );
    } else {
        g1_fk_forward_soa_ac_kernel<<<blockDim, nullptr, stream>>>(
            reinterpret_cast<GM_ADDR>(q_soa_addr), reinterpret_cast<GM_ADDR>(parents_addr),
            reinterpret_cast<GM_ADDR>(kinds_addr), reinterpret_cast<GM_ADDR>(joints_addr),
            reinterpret_cast<GM_ADDR>(fixed_mat_addr), reinterpret_cast<GM_ADDR>(offset_addr),
            reinterpret_cast<GM_ADDR>(tool_links_addr), reinterpret_cast<GM_ADDR>(sph_link_addr),
            reinterpret_cast<GM_ADDR>(sph_local_addr), reinterpret_cast<GM_ADDR>(out_t_soa_addr),
            reinterpret_cast<GM_ADDR>(out_pose_soa_addr), reinterpret_cast<GM_ADDR>(out_sph_sbh_addr),
            N, L, D, T_TOOL, S, WRITE_T, WRITE_SPH
        );
    }
    return 0;
}

// =============================================================================
// 3. Wave4 OPT: SoA->AoS Tool Pose Unpack (950PR 128-thread SIMT / DMA fallback)
// =============================================================================
extern "C" __global__ __vector__ void g1_pose_soa_to_aos_t4_ac_kernel(
    GM_ADDR pose_soa_addr, // [T*7, N]
    GM_ADDR tpos_addr,     // [N, T*3]
    GM_ADDR tquat_addr,    // [N, T*4]
    int32_t N,
    int32_t T_TOOL
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_g1_pose_soa_to_aos_vf>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(pose_soa_addr),
        reinterpret_cast<__gm__ float*>(tpos_addr),
        reinterpret_cast<__gm__ float*>(tquat_addr),
        N, T_TOOL
    );
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t P_BN = 64;
    constexpr int32_t MAX_T = 16;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t n_tiles = (N + P_BN - 1) / P_BN;

    AscendC::GlobalTensor<float> g_src, g_pos, g_quat;
    g_src.SetGlobalBuffer((__gm__ float*)pose_soa_addr);
    g_pos.SetGlobalBuffer((__gm__ float*)tpos_addr);
    g_quat.SetGlobalBuffer((__gm__ float*)tquat_addr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_in, b_pos, b_quat;
    pipe.InitBuffer(b_in, MAX_T * 7 * P_BN * sizeof(float));
    pipe.InitBuffer(b_pos, P_BN * MAX_T * 3 * sizeof(float));
    pipe.InitBuffer(b_quat, P_BN * MAX_T * 4 * sizeof(float));

    auto in_ub = b_in.Get<float>(), pos_ub = b_pos.Get<float>(), quat_ub = b_quat.Get<float>();

    for (int32_t tile = bid; tile < n_tiles; tile += bnum) {
        int32_t n0 = tile * P_BN;
        int32_t bn = (N - n0) < P_BN ? (N - n0) : P_BN;
        int32_t rows = T_TOOL * 7;

        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(0);
        for (int32_t r = 0; r < rows; ++r) {
            dma_load(in_ub[r * P_BN], g_src, r * N + n0, bn);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);

        for (int32_t bi = 0; bi < bn; ++bi) {
            for (int32_t ti = 0; ti < T_TOOL; ++ti) {
                for (int32_t c = 0; c < 3; ++c) {
                    pos_ub.SetValue((bi * T_TOOL + ti) * 3 + c, in_ub.GetValue((ti * 7 + c) * P_BN + bi));
                }
                for (int32_t c = 0; c < 4; ++c) {
                    quat_ub.SetValue((bi * T_TOOL + ti) * 4 + c, in_ub.GetValue((ti * 7 + 3 + c) * P_BN + bi));
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        dma_store(g_pos, pos_ub, n0 * T_TOOL * 3, bn * T_TOOL * 3);
        dma_store(g_quat, quat_ub, n0 * T_TOOL * 4, bn * T_TOOL * 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
#endif
}

extern "C" int64_t call_g1_pose_soa_to_aos_t4_ac(
    uint32_t blockDim, void* stream,
    uint64_t pose_soa_addr, uint64_t tpos_addr, uint64_t tquat_addr,
    int32_t N, int32_t T_TOOL
) {
    g1_pose_soa_to_aos_t4_ac_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(pose_soa_addr),
        reinterpret_cast<GM_ADDR>(tpos_addr),
        reinterpret_cast<GM_ADDR>(tquat_addr),
        N, T_TOOL
    );
    return 0;
}
