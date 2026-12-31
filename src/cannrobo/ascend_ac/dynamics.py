# SPDX-License-Identifier: Apache-2.0
"""RNEA 前向的原生 Ascend C 32-wide SIMD 内核（昇腾 NPU，无需 PyPTO）。

设计说明：

- **工作单元**：每个 AI Vector Core 每次沿 batch 维向量化处理 ``TILE = 32`` 条状态
  （SoA 布局 ``(D, N_pad)``），在片上 UB 中完成整棵运动树的根到叶（速度/加速度/体空间力）
  与叶到根（子树力累加/关节力矩投影）两趟 Featherstone 递推，消除 Python 逐 link 派发。
- **拓扑重排**：Python 侧通过 :func:`static_cache` 按 ``chain_schedule`` 一次性重排静态表，
  保证内核内 ``i = 0 .. L-1`` 严格满足父先于子、``i = L-1 .. 0`` 严格满足子先于父；
  稳态调用与 NPUGraph 捕获期间零主机同步。
- **完整语义**：覆盖任意分叉树（``L <= 58, D <= 56``）、固定 link、旋转/平移关节、
  mimic 倍率与偏置、``all_movable``、``direct_joints``、外力 ``f_ext`` 及折叠固定体投影
  ``project_external_forces``、以及 ``save_for_backward`` 两种 cache stride（20 与 32）。
- **NPUGraph 兼容**：通过 ``torch.npu.current_stream(q.device).npu_stream`` 直接投递到当前流，
  支持 ``GraphExecutor`` 完整捕获与零退回回放。
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch

from cannrobo import ascend_ac
from cannrobo.backends.torch_ref._math import static_cache
from cannrobo.backends.torch_ref._spatial import (
    chain_schedule,
    local_rotation_translation,
    motion_transform,
    spatial_inertia,
)

#: 内核片上 UB 静态容量上限（覆盖 Franka 13L/7D、41L/9D、人形 G1-49 56L/49D）。
MAX_LINKS = 58
MAX_DOF = 56
TILE = 32
MAX_BLOCKS = 56

#: 累计启动次数与工作量统计（与 ``pypto.dynamics.CALLS`` 对齐）。
CALLS = 0
STATS: dict[str, int] = {"launches": 0, "states": 0}

_RNEA_VEC32_SRC = r"""
#include "kernel_operator.h"
#include <cstdint>

namespace {
constexpr int32_t MAX_L = 58;
constexpr int32_t MAX_D = 56;
constexpr int32_t TILE = 32;

__aicore__ inline void vec_sincos_fp32(
    AscendC::LocalTensor<float>& x, AscendC::LocalTensor<float>& s_out, AscendC::LocalTensor<float>& c_out,
    AscendC::LocalTensor<float>& t0, AscendC::LocalTensor<float>& t1, AscendC::LocalTensor<float>& r,
    AscendC::LocalTensor<float>& r2, AscendC::LocalTensor<float>& sr, AscendC::LocalTensor<float>& cr,
    AscendC::LocalTensor<int32_t>& qi, AscendC::LocalTensor<uint8_t>& m0, AscendC::LocalTensor<uint8_t>& m1
) {
    constexpr float INV_HALF_PI = 0.636619772367581343f;
    constexpr float HP1 = 1.5707962512969970703f;
    constexpr float HP2 = 7.5497894158615964e-8f;
    constexpr float HP3 = -1.997844754509471e-16f;
    AscendC::Muls(t0, x, INV_HALF_PI, TILE);
    AscendC::Cast(qi, t0, AscendC::RoundMode::CAST_RINT, TILE);
    AscendC::Cast(t1, qi, AscendC::RoundMode::CAST_NONE, TILE);
    AscendC::Muls(t0, t1, HP1, TILE); AscendC::Sub(r, x, t0, TILE);
    AscendC::Muls(t0, t1, HP2, TILE); AscendC::Sub(r, r, t0, TILE);
    AscendC::Muls(t0, t1, HP3, TILE); AscendC::Sub(r, r, t0, TILE);
    AscendC::Mul(r2, r, r, TILE);
    AscendC::Muls(t0, r2, -2.5052108e-8f, TILE);
    AscendC::Adds(t0, t0, 2.7557319e-6f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, -0.0001984127f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, 0.0083333333f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, -0.1666666667f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, 1.0f, TILE);
    AscendC::Mul(sr, r, t0, TILE);
    AscendC::Muls(t0, r2, -2.7557319e-7f, TILE);
    AscendC::Adds(t0, t0, 2.4801587e-5f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, -0.0013888889f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, 0.0416666667f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(t0, t0, -0.5f, TILE);
    AscendC::Mul(t0, t0, r2, TILE); AscendC::Adds(cr, t0, 1.0f, TILE);
    AscendC::Muls(t0, t1, 0.25f, TILE);
    AscendC::Cast(qi, t0, AscendC::RoundMode::CAST_FLOOR, TILE);
    AscendC::Cast(t0, qi, AscendC::RoundMode::CAST_NONE, TILE);
    AscendC::Muls(t0, t0, 4.0f, TILE);
    AscendC::Sub(t0, t1, t0, TILE);
    AscendC::Muls(r, sr, -1.0f, TILE);
    AscendC::Muls(r2, cr, -1.0f, TILE);
    AscendC::CompareScalar(m0, t0, 0.5f, AscendC::CMPMODE::LT, TILE);
    AscendC::CompareScalar(m1, t0, 1.5f, AscendC::CMPMODE::LT, TILE);
    AscendC::Select(t1, m0, sr, cr, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
    AscendC::CompareScalar(m0, t0, 2.5f, AscendC::CMPMODE::LT, TILE);
    AscendC::Select(s_out, m0, r, r2, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
    AscendC::Select(s_out, m1, t1, s_out, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
    AscendC::CompareScalar(m0, t0, 0.5f, AscendC::CMPMODE::LT, TILE);
    AscendC::Select(t1, m0, cr, r, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
    AscendC::CompareScalar(m0, t0, 2.5f, AscendC::CMPMODE::LT, TILE);
    AscendC::Select(c_out, m0, r2, sr, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
    AscendC::Select(c_out, m1, t1, c_out, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
}

__aicore__ inline void v_cross3(
    AscendC::LocalTensor<float>& a, int32_t ao, AscendC::LocalTensor<float>& b, int32_t bo,
    AscendC::LocalTensor<float>& out, int32_t oo, AscendC::LocalTensor<float>& t0, AscendC::LocalTensor<float>& t1
) {
    AscendC::Mul(t0, a[ao+1*TILE], b[bo+2*TILE], TILE); AscendC::Mul(t1, a[ao+2*TILE], b[bo+1*TILE], TILE); AscendC::Sub(out[oo+0*TILE], t0, t1, TILE);
    AscendC::Mul(t0, a[ao+2*TILE], b[bo+0*TILE], TILE); AscendC::Mul(t1, a[ao+0*TILE], b[bo+2*TILE], TILE); AscendC::Sub(out[oo+1*TILE], t0, t1, TILE);
    AscendC::Mul(t0, a[ao+0*TILE], b[bo+1*TILE], TILE); AscendC::Mul(t1, a[ao+1*TILE], b[bo+0*TILE], TILE); AscendC::Sub(out[oo+2*TILE], t0, t1, TILE);
}

__aicore__ inline void v_cross3_const(
    const float* a, AscendC::LocalTensor<float>& b, int32_t bo,
    AscendC::LocalTensor<float>& out, int32_t oo, AscendC::LocalTensor<float>& t0, AscendC::LocalTensor<float>& t1
) {
    const int32_t i1[3] = {1, 2, 0};
    const int32_t i2[3] = {2, 0, 1};
    for (int32_t k = 0; k < 3; ++k) {
        float c1 = a[i1[k]], c2 = a[i2[k]];
        bool nz1 = (c1 != 0.0f), nz2 = (c2 != 0.0f);
        if (nz1 && nz2) {
            AscendC::Muls(t0, b[bo + i2[k]*TILE], c1, TILE);
            AscendC::Muls(t1, b[bo + i1[k]*TILE], c2, TILE);
            AscendC::Sub(out[oo + k*TILE], t0, t1, TILE);
        } else if (nz1) {
            AscendC::Muls(out[oo + k*TILE], b[bo + i2[k]*TILE], c1, TILE);
        } else if (nz2) {
            AscendC::Muls(out[oo + k*TILE], b[bo + i1[k]*TILE], -c2, TILE);
        } else {
            AscendC::Duplicate(out[oo + k*TILE], 0.0f, TILE);
        }
    }
}

__aicore__ inline void v_matTvec3_const(
    const float* R, AscendC::LocalTensor<float>& v, int32_t vo,
    AscendC::LocalTensor<float>& out, int32_t oo, AscendC::LocalTensor<float>& t0
) {
    for (int32_t c = 0; c < 3; ++c) {
        bool first = true;
        for (int32_t r = 0; r < 3; ++r) {
            float val = R[r * 3 + c];
            if (val != 0.0f) {
                if (first) {
                    if (val == 1.0f) AscendC::Adds(out[oo+c*TILE], v[vo+r*TILE], 0.0f, TILE);
                    else AscendC::Muls(out[oo+c*TILE], v[vo+r*TILE], val, TILE);
                    first = false;
                } else {
                    if (val == 1.0f) AscendC::Add(out[oo+c*TILE], out[oo+c*TILE], v[vo+r*TILE], TILE);
                    else if (val == -1.0f) AscendC::Sub(out[oo+c*TILE], out[oo+c*TILE], v[vo+r*TILE], TILE);
                    else { AscendC::Muls(t0, v[vo+r*TILE], val, TILE); AscendC::Add(out[oo+c*TILE], out[oo+c*TILE], t0, TILE); }
                }
            }
        }
        if (first) AscendC::Duplicate(out[oo+c*TILE], 0.0f, TILE);
    }
}

__aicore__ inline void v_matvec3_const(
    const float* R, AscendC::LocalTensor<float>& v, int32_t vo,
    AscendC::LocalTensor<float>& out, int32_t oo, AscendC::LocalTensor<float>& t0
) {
    for (int32_t r = 0; r < 3; ++r) {
        bool first = true;
        for (int32_t c = 0; c < 3; ++c) {
            float val = R[r * 3 + c];
            if (val != 0.0f) {
                if (first) {
                    if (val == 1.0f) AscendC::Adds(out[oo+r*TILE], v[vo+c*TILE], 0.0f, TILE);
                    else AscendC::Muls(out[oo+r*TILE], v[vo+c*TILE], val, TILE);
                    first = false;
                } else {
                    if (val == 1.0f) AscendC::Add(out[oo+r*TILE], out[oo+r*TILE], v[vo+c*TILE], TILE);
                    else if (val == -1.0f) AscendC::Sub(out[oo+r*TILE], out[oo+r*TILE], v[vo+c*TILE], TILE);
                    else { AscendC::Muls(t0, v[vo+c*TILE], val, TILE); AscendC::Add(out[oo+r*TILE], out[oo+r*TILE], t0, TILE); }
                }
            }
        }
        if (first) AscendC::Duplicate(out[oo+r*TILE], 0.0f, TILE);
    }
}

__aicore__ inline void v_rot_axisT_inplace(
    int32_t knd, AscendC::LocalTensor<float>& sv, AscendC::LocalTensor<float>& cv,
    AscendC::LocalTensor<float>& w, int32_t wo,
    AscendC::LocalTensor<float>& t0, AscendC::LocalTensor<float>& t1,
    AscendC::LocalTensor<float>& t2, AscendC::LocalTensor<float>& t3
) {
    if (knd == 3) {
        AscendC::Mul(t0, cv, w[wo+1*TILE], TILE); AscendC::Mul(t1, sv, w[wo+2*TILE], TILE);
        AscendC::Mul(t2, cv, w[wo+2*TILE], TILE); AscendC::Mul(t3, sv, w[wo+1*TILE], TILE);
        AscendC::Add(w[wo+1*TILE], t0, t1, TILE);
        AscendC::Sub(w[wo+2*TILE], t2, t3, TILE);
    } else if (knd == 4) {
        AscendC::Mul(t0, cv, w[wo+0*TILE], TILE); AscendC::Mul(t1, sv, w[wo+2*TILE], TILE);
        AscendC::Mul(t2, sv, w[wo+0*TILE], TILE); AscendC::Mul(t3, cv, w[wo+2*TILE], TILE);
        AscendC::Sub(w[wo+0*TILE], t0, t1, TILE);
        AscendC::Add(w[wo+2*TILE], t2, t3, TILE);
    } else if (knd == 5) {
        AscendC::Mul(t0, cv, w[wo+0*TILE], TILE); AscendC::Mul(t1, sv, w[wo+1*TILE], TILE);
        AscendC::Mul(t2, cv, w[wo+1*TILE], TILE); AscendC::Mul(t3, sv, w[wo+0*TILE], TILE);
        AscendC::Add(w[wo+0*TILE], t0, t1, TILE);
        AscendC::Sub(w[wo+1*TILE], t2, t3, TILE);
    }
}

__aicore__ inline void v_rot_axis(
    int32_t knd, AscendC::LocalTensor<float>& sv, AscendC::LocalTensor<float>& cv,
    AscendC::LocalTensor<float>& v, int32_t vo,
    AscendC::LocalTensor<float>& out, int32_t oo,
    AscendC::LocalTensor<float>& t0, AscendC::LocalTensor<float>& t1
) {
    if (knd == 3) {
        AscendC::Adds(out[oo+0*TILE], v[vo+0*TILE], 0.0f, TILE);
        AscendC::Mul(t0, cv, v[vo+1*TILE], TILE); AscendC::Mul(t1, sv, v[vo+2*TILE], TILE); AscendC::Sub(out[oo+1*TILE], t0, t1, TILE);
        AscendC::Mul(t0, sv, v[vo+1*TILE], TILE); AscendC::Mul(t1, cv, v[vo+2*TILE], TILE); AscendC::Add(out[oo+2*TILE], t0, t1, TILE);
    } else if (knd == 4) {
        AscendC::Mul(t0, cv, v[vo+0*TILE], TILE); AscendC::Mul(t1, sv, v[vo+2*TILE], TILE); AscendC::Add(out[oo+0*TILE], t0, t1, TILE);
        AscendC::Adds(out[oo+1*TILE], v[vo+1*TILE], 0.0f, TILE);
        AscendC::Mul(t0, cv, v[vo+2*TILE], TILE); AscendC::Mul(t1, sv, v[vo+0*TILE], TILE); AscendC::Sub(out[oo+2*TILE], t0, t1, TILE);
    } else {
        AscendC::Mul(t0, cv, v[vo+0*TILE], TILE); AscendC::Mul(t1, sv, v[vo+1*TILE], TILE); AscendC::Sub(out[oo+0*TILE], t0, t1, TILE);
        AscendC::Mul(t0, sv, v[vo+0*TILE], TILE); AscendC::Mul(t1, cv, v[vo+1*TILE], TILE); AscendC::Add(out[oo+1*TILE], t0, t1, TILE);
        AscendC::Adds(out[oo+2*TILE], v[vo+2*TILE], 0.0f, TILE);
    }
}

__aicore__ inline void v_matvec6_const(
    const __gm__ float* Im, AscendC::LocalTensor<float>& v, int32_t vo,
    AscendC::LocalTensor<float>& out, int32_t oo, AscendC::LocalTensor<float>& t0
) {
    for (int32_t r = 0; r < 6; ++r) {
        bool first = true;
        const __gm__ float* row = &Im[r * 6];
        for (int32_t c = 0; c < 6; ++c) {
            float val = row[c];
            if (val != 0.0f) {
                if (first) { AscendC::Muls(out[oo+r*TILE], v[vo+c*TILE], val, TILE); first = false; }
                else { AscendC::Muls(t0, v[vo+c*TILE], val, TILE); AscendC::Add(out[oo+r*TILE], out[oo+r*TILE], t0, TILE); }
            }
        }
        if (first) AscendC::Duplicate(out[oo+r*TILE], 0.0f, TILE);
    }
}
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
__simt_callee__ __aicore__ inline void s_cross3(
    const float a[3], const float b[3], float out[3]
) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

__simt_callee__ __aicore__ inline void s_matTvec3(
    const __gm__ float* R, const float v[3], float out[3]
) {
    out[0] = R[0] * v[0] + R[3] * v[1] + R[6] * v[2];
    out[1] = R[1] * v[0] + R[4] * v[1] + R[7] * v[2];
    out[2] = R[2] * v[0] + R[5] * v[1] + R[8] * v[2];
}

__simt_callee__ __aicore__ inline void s_matvec3(
    const __gm__ float* R, const float v[3], float out[3]
) {
    out[0] = R[0] * v[0] + R[1] * v[1] + R[2] * v[2];
    out[1] = R[3] * v[0] + R[4] * v[1] + R[5] * v[2];
    out[2] = R[6] * v[0] + R[7] * v[1] + R[8] * v[2];
}

__simt_callee__ __aicore__ inline void s_rot_axisT_inplace(
    int32_t knd, float sv, float cv, float w[3]
) {
    if (knd == 3) {
        float y = cv * w[1] + sv * w[2];
        float z = cv * w[2] - sv * w[1];
        w[1] = y; w[2] = z;
    } else if (knd == 4) {
        float x = cv * w[0] - sv * w[2];
        float z = sv * w[0] + cv * w[2];
        w[0] = x; w[2] = z;
    } else if (knd == 5) {
        float x = cv * w[0] + sv * w[1];
        float y = cv * w[1] - sv * w[0];
        w[0] = x; w[1] = y;
    }
}

__simt_callee__ __aicore__ inline void s_rot_axis(
    int32_t knd, float sv, float cv, const float v[3], float out[3]
) {
    if (knd == 3) {
        out[0] = v[0];
        out[1] = cv * v[1] - sv * v[2];
        out[2] = sv * v[1] + cv * v[2];
    } else if (knd == 4) {
        out[0] = cv * v[0] + sv * v[2];
        out[1] = v[1];
        out[2] = cv * v[2] - sv * v[0];
    } else {
        out[0] = cv * v[0] - sv * v[1];
        out[1] = sv * v[0] + cv * v[1];
        out[2] = v[2];
    }
}

template <int32_t TNUM>
__simt_vf__ __aicore__ LAUNCH_BOUND(TNUM) inline void simt_rnea_fwd_vf(
    __gm__ const float* __restrict__ q_soa,
    __gm__ const float* __restrict__ qd_soa,
    __gm__ const float* __restrict__ qdd_soa,
    __gm__ float* __restrict__ tau_soa,
    __gm__ const int32_t* __restrict__ topo_i32,
    __gm__ const float* __restrict__ topo_f32,
    __gm__ float* __restrict__ gm_work
) {
    int32_t N_pad = topo_i32[0];
    int32_t N_valid = topo_i32[1];
    int32_t L = topo_i32[2];
    int32_t D = topo_i32[3];
    const __gm__ int32_t* parents = topo_i32 + 4;
    const __gm__ int32_t* kinds = parents + L;
    const __gm__ int32_t* joints = kinds + L;
    const __gm__ float* rot_fixed = topo_f32;
    const __gm__ float* trans_fixed = rot_fixed + L * 9;
    const __gm__ float* mul = trans_fixed + L * 3;
    const __gm__ float* add = mul + L;
    const __gm__ float* inertia_mat = add + L;
    const __gm__ float* g_acc = inertia_mat + L * 36;

    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t stride = bnum * TNUM;

    __gm__ float* blk_work = gm_work + static_cast<int64_t>(bid) * (L * 20 + D) * TNUM;
    __gm__ float* VEL = blk_work;
    __gm__ float* ACC = VEL + L * 6 * TNUM;
    __gm__ float* FRC = ACC + L * 6 * TNUM;
    __gm__ float* SV  = FRC + L * 6 * TNUM;
    __gm__ float* CV  = SV  + L * TNUM;
    __gm__ float* TAU = CV  + L * TNUM;

    float g6[6];
    for (int32_t k = 0; k < 6; ++k) g6[k] = g_acc[k];

    for (int32_t n = bid * TNUM + tid; n < N_valid; n += stride) {
        for (int32_t j = 0; j < D; ++j) TAU[j * TNUM + tid] = 0.0f;

        for (int32_t i = 0; i < L; ++i) {
            int32_t knd = kinds[i], jnt = joints[i], p = parents[i];
            const __gm__ float* rm = &rot_fixed[i * 9];
            float tm[3] = {
                trans_fixed[i * 3 + 0], trans_fixed[i * 3 + 1], trans_fixed[i * 3 + 2]
            };
            bool active = (knd >= 0 && jnt >= 0);
            bool is_pri = active && (knd < 3);
            bool is_rev = active && (knd >= 3);

            float qv = 0.0f, qdv = 0.0f, qddv = 0.0f;
            float tr[3] = {tm[0], tm[1], tm[2]};
            float sv = 0.0f, cv = 1.0f;
            if (active) {
                float m = mul[i];
                qv = q_soa[jnt * N_pad + n] * m + add[i];
                qdv = qd_soa[jnt * N_pad + n] * m;
                qddv = qdd_soa[jnt * N_pad + n] * m;
                if (is_pri) {
                    SV[i * TNUM + tid] = qv;
                    for (int32_t r = 0; r < 3; ++r) tr[r] = qv * rm[r * 3 + knd] + tm[r];
                } else {
                    AscendC::Simt::Sincos(qv, sv, cv);
                    SV[i * TNUM + tid] = sv;
                    CV[i * TNUM + tid] = cv;
                }
            }

            float vi[6], ai[6];
            if (p < 0) {
                for (int32_t k = 0; k < 6; ++k) vi[k] = 0.0f;
                if (active) {
                    int32_t ax = is_rev ? (knd - 3) : (knd + 3);
                    vi[ax] = qdv;
                }
                float mcx[3], mom[3];
                s_cross3(tr, &g6[0], mcx);
                for (int32_t k = 0; k < 3; ++k) mom[k] = g6[k + 3] - mcx[k];
                s_matTvec3(rm, &g6[0], &ai[0]);
                s_matTvec3(rm, mom, &ai[3]);
                if (is_rev) {
                    s_rot_axisT_inplace(knd, sv, cv, &ai[0]);
                    s_rot_axisT_inplace(knd, sv, cv, &ai[3]);
                }
                if (active) {
                    int32_t ax = is_rev ? (knd - 3) : (knd + 3);
                    ai[ax] += qddv;
                }
            } else {
                float vp[6], ap[6];
                for (int32_t k = 0; k < 6; ++k) {
                    vp[k] = VEL[(p * 6 + k) * TNUM + tid];
                    ap[k] = ACC[(p * 6 + k) * TNUM + tid];
                }
                float mcx[3], mom[3];
                s_cross3(tr, &vp[0], mcx);
                for (int32_t k = 0; k < 3; ++k) mom[k] = vp[k + 3] - mcx[k];
                s_matTvec3(rm, &vp[0], &vi[0]);
                s_matTvec3(rm, mom, &vi[3]);
                if (is_rev) {
                    s_rot_axisT_inplace(knd, sv, cv, &vi[0]);
                    s_rot_axisT_inplace(knd, sv, cv, &vi[3]);
                }
                if (active) {
                    int32_t ax = is_rev ? (knd - 3) : (knd + 3);
                    vi[ax] += qdv;
                }

                s_cross3(tr, &ap[0], mcx);
                for (int32_t k = 0; k < 3; ++k) mom[k] = ap[k + 3] - mcx[k];
                s_matTvec3(rm, &ap[0], &ai[0]);
                s_matTvec3(rm, mom, &ai[3]);
                if (is_rev) {
                    s_rot_axisT_inplace(knd, sv, cv, &ai[0]);
                    s_rot_axisT_inplace(knd, sv, cv, &ai[3]);
                    int32_t ax = knd - 3;
                    int32_t a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
                    ai[ax] += qddv;
                    ai[a1] += vi[a2] * qdv;
                    ai[a2] -= vi[a1] * qdv;
                    ai[3 + a1] += vi[3 + a2] * qdv;
                    ai[3 + a2] -= vi[3 + a1] * qdv;
                } else if (is_pri) {
                    int32_t ax = knd;
                    int32_t a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
                    ai[3 + ax] += qddv;
                    ai[3 + a1] += vi[a2] * qdv;
                    ai[3 + a2] -= vi[a1] * qdv;
                }
            }

            for (int32_t k = 0; k < 6; ++k) {
                VEL[(i * 6 + k) * TNUM + tid] = vi[k];
                ACC[(i * 6 + k) * TNUM + tid] = ai[k];
            }

            const __gm__ float* Im = &inertia_mat[i * 36];
            float mom6[6], fi[6];
            for (int32_t r = 0; r < 6; ++r) {
                float s_v = 0.0f, s_a = 0.0f;
                const __gm__ float* row = &Im[r * 6];
                for (int32_t c = 0; c < 6; ++c) {
                    float w = row[c];
                    s_v += w * vi[c];
                    s_a += w * ai[c];
                }
                mom6[r] = s_v;
                fi[r] = s_a;
            }
            float fc0[3], fc1[3], fc2[3];
            s_cross3(&vi[0], &mom6[0], fc0);
            s_cross3(&vi[3], &mom6[3], fc1);
            s_cross3(&vi[0], &mom6[3], fc2);
            for (int32_t k = 0; k < 3; ++k) {
                FRC[(i * 6 + k) * TNUM + tid] = fi[k] + fc0[k] + fc1[k];
                FRC[(i * 6 + k + 3) * TNUM + tid] = fi[k + 3] + fc2[k];
            }
        }

        for (int32_t i = L - 1; i >= 0; --i) {
            int32_t knd = kinds[i], jnt = joints[i], p = parents[i];
            float fi[6];
            for (int32_t k = 0; k < 6; ++k) fi[k] = FRC[(i * 6 + k) * TNUM + tid];
            bool active = (knd >= 0 && jnt >= 0);
            if (active) {
                int32_t ax = (knd >= 3) ? (knd - 3) : (knd + 3);
                TAU[jnt * TNUM + tid] += fi[ax] * mul[i];
            }
            if (p >= 0) {
                const __gm__ float* rm = &rot_fixed[i * 9];
                float tm[3] = {
                    trans_fixed[i * 3 + 0], trans_fixed[i * 3 + 1], trans_fixed[i * 3 + 2]
                };
                float mf[6];
                if (active && knd >= 3) {
                    float tmp0[3], tmp1[3];
                    float sv = SV[i * TNUM + tid], cv = CV[i * TNUM + tid];
                    s_rot_axis(knd, sv, cv, &fi[0], tmp0);
                    s_rot_axis(knd, sv, cv, &fi[3], tmp1);
                    s_matvec3(rm, tmp0, &mf[0]);
                    s_matvec3(rm, tmp1, &mf[3]);
                } else {
                    s_matvec3(rm, &fi[0], &mf[0]);
                    s_matvec3(rm, &fi[3], &mf[3]);
                }
                float tr[3] = {tm[0], tm[1], tm[2]};
                if (active && knd < 3) {
                    float sv = SV[i * TNUM + tid];
                    for (int32_t r = 0; r < 3; ++r) tr[r] = sv * rm[r * 3 + knd] + tm[r];
                }
                float mcx[3];
                s_cross3(tr, &mf[3], mcx);
                for (int32_t k = 0; k < 3; ++k) FRC[(p * 6 + k) * TNUM + tid] += mf[k] + mcx[k];
                for (int32_t k = 3; k < 6; ++k) FRC[(p * 6 + k) * TNUM + tid] += mf[k];
            }
        }
        for (int32_t j = 0; j < D; ++j) tau_soa[j * N_pad + n] = TAU[j * TNUM + tid];
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void cannrobo_rnea_fwd_vec32_ac(
    __gm__ float* q_soa, __gm__ float* qd_soa, __gm__ float* qdd_soa, __gm__ float* tau_soa,
    __gm__ float* fext_soa, __gm__ float* vaf_soa,
    __gm__ int32_t* parents, __gm__ int32_t* kinds, __gm__ int32_t* joints,
    __gm__ float* rot_fixed, __gm__ float* trans_fixed, __gm__ float* mul, __gm__ float* add,
    __gm__ float* inertia_mat, __gm__ float* g_acc,
    int32_t N_pad, int32_t L, int32_t D, int32_t has_fext, int32_t save_vaf
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t bnum = AscendC::GetBlockNum();
    int32_t n_tiles = N_pad / TILE;
    int32_t lp[MAX_L], lk[MAX_L], lj[MAX_L];
    float lmul[MAX_L], ladd[MAX_L], rf[MAX_L * 9], tf[MAX_L * 3], g6[6];
    for (int32_t i = 0; i < L; ++i) {
        lp[i] = parents[i]; lk[i] = kinds[i]; lj[i] = joints[i];
        lmul[i] = mul[i]; ladd[i] = add[i];
        for (int32_t k = 0; k < 9; ++k) rf[i*9+k] = rot_fixed[i*9+k];
        for (int32_t k = 0; k < 3; ++k) tf[i*3+k] = trans_fixed[i*3+k];
    }
    for (int32_t k = 0; k < 6; ++k) g6[k] = g_acc[k];

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_vel, b_acc, b_frc, b_sc, b_tau, b_scr, b_i, b_m0, b_m1;
    pipe.InitBuffer(b_vel, MAX_L * 6 * TILE * sizeof(float));
    pipe.InitBuffer(b_acc, MAX_L * 6 * TILE * sizeof(float));
    pipe.InitBuffer(b_frc, MAX_L * 6 * TILE * sizeof(float));
    pipe.InitBuffer(b_sc,  MAX_L * 2 * TILE * sizeof(float));
    pipe.InitBuffer(b_tau, MAX_D * TILE * sizeof(float));
    pipe.InitBuffer(b_scr, 56 * TILE * sizeof(float));
    pipe.InitBuffer(b_i, TILE * sizeof(int32_t));
    pipe.InitBuffer(b_m0, 64); pipe.InitBuffer(b_m1, 64);

    AscendC::LocalTensor<float> VEL = b_vel.Get<float>(MAX_L * 6 * TILE);
    AscendC::LocalTensor<float> ACC = b_acc.Get<float>(MAX_L * 6 * TILE);
    AscendC::LocalTensor<float> FRC = b_frc.Get<float>(MAX_L * 6 * TILE);
    AscendC::LocalTensor<float> SC  = b_sc.Get<float>(MAX_L * 2 * TILE);
    AscendC::LocalTensor<float> TAU = b_tau.Get<float>(MAX_D * TILE);
    AscendC::LocalTensor<float> S   = b_scr.Get<float>(56 * TILE);
    AscendC::LocalTensor<int32_t> qi = b_i.Get<int32_t>(TILE);
    AscendC::LocalTensor<uint8_t> m0 = b_m0.Get<uint8_t>(64);
    AscendC::LocalTensor<uint8_t> m1 = b_m1.Get<uint8_t>(64);

    AscendC::LocalTensor<float> qv   = S[0*TILE], qdv = S[1*TILE], qddv = S[2*TILE];
    AscendC::LocalTensor<float> t0   = S[3*TILE], t1  = S[4*TILE], t2   = S[5*TILE], t3 = S[6*TILE];
    AscendC::LocalTensor<float> sr   = S[7*TILE], cr  = S[8*TILE], r_s  = S[9*TILE], r2s = S[10*TILE];
    int32_t TR_OFF  = 12 * TILE;
    int32_t MCX_OFF = 16 * TILE;
    int32_t MOM_OFF = 22 * TILE;
    int32_t FC_OFF  = 28 * TILE;
    int32_t PA_OFF  = 34 * TILE;
    int32_t MF_OFF  = 40 * TILE;
    int32_t TMP_OFF = 46 * TILE;

    AscendC::GlobalTensor<float> g_q, g_qd, g_qdd, g_tau, g_fext, g_vaf;
    g_q.SetGlobalBuffer(q_soa, D * N_pad); g_qd.SetGlobalBuffer(qd_soa, D * N_pad);
    g_qdd.SetGlobalBuffer(qdd_soa, D * N_pad); g_tau.SetGlobalBuffer(tau_soa, D * N_pad);
    if (has_fext != 0) g_fext.SetGlobalBuffer(fext_soa, L * 6 * N_pad);
    if (save_vaf != 0) g_vaf.SetGlobalBuffer(vaf_soa, L * 18 * N_pad);

    for (int32_t tid = bid; tid < n_tiles; tid += bnum) {
        int32_t n0 = tid * TILE;
        for (int32_t j = 0; j < D; ++j) AscendC::Duplicate(TAU[j * TILE], 0.0f, TILE);
        for (int32_t i = 0; i < L; ++i) {
            const int32_t knd = lk[i], jnt = lj[i], p = lp[i];
            const int32_t v0 = i * 6 * TILE, sc0 = i * 2 * TILE;
            const float* rm = &rf[i * 9]; const float* tm = &tf[i * 3];
            const bool active = (knd >= 0 && jnt >= 0);
            const bool is_pri = active && (knd < 3);
            const bool is_rev = active && (knd >= 3);

            if (active) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::DataCopy(qv, g_q[jnt * N_pad + n0], TILE);
                AscendC::DataCopy(qdv, g_qd[jnt * N_pad + n0], TILE);
                AscendC::DataCopy(qddv, g_qdd[jnt * N_pad + n0], TILE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                float m = lmul[i];
                if (m != 1.0f) {
                    AscendC::Muls(qv, qv, m, TILE);
                    AscendC::Muls(qdv, qdv, m, TILE);
                    AscendC::Muls(qddv, qddv, m, TILE);
                }
                if (ladd[i] != 0.0f) AscendC::Adds(qv, qv, ladd[i], TILE);
                if (is_pri) {
                    AscendC::Adds(SC[sc0], qv, 0.0f, TILE);
                    for (int32_t r = 0; r < 3; ++r) {
                        AscendC::Muls(t0, qv, rm[r * 3 + knd], TILE);
                        AscendC::Adds(S[TR_OFF + r * TILE], t0, tm[r], TILE);
                    }
                } else {
                    AscendC::LocalTensor<float> sv = SC[sc0];
                    AscendC::LocalTensor<float> cv = SC[sc0 + TILE];
                    vec_sincos_fp32(qv, sv, cv, t0, t1, r_s, r2s, sr, cr, qi, m0, m1);
                }
            }

            if (p < 0) {
                for (int32_t k = 0; k < 6; ++k) AscendC::Duplicate(VEL[v0 + k * TILE], 0.0f, TILE);
                if (active) {
                    int32_t ax = is_rev ? (knd - 3) : (knd + 3);
                    AscendC::Adds(VEL[v0 + ax * TILE], qdv, 0.0f, TILE);
                }
                for (int32_t k = 0; k < 6; ++k) AscendC::Duplicate(S[PA_OFF + k * TILE], g6[k], TILE);
                if (is_pri) v_cross3(S, TR_OFF, S, PA_OFF, S, MCX_OFF, t0, t1);
                else v_cross3_const(tm, S, PA_OFF, S, MCX_OFF, t0, t1);
                for (int32_t k = 0; k < 3; ++k) AscendC::Sub(S[MOM_OFF+k*TILE], S[PA_OFF+(k+3)*TILE], S[MCX_OFF+k*TILE], TILE);
                v_matTvec3_const(rm, S, PA_OFF, ACC, v0, t0);
                v_matTvec3_const(rm, S, MOM_OFF, ACC, v0 + 3*TILE, t0);
                if (is_rev) {
                    AscendC::LocalTensor<float> sv = SC[sc0], cv = SC[sc0 + TILE];
                    v_rot_axisT_inplace(knd, sv, cv, ACC, v0, t0, t1, t2, t3);
                    v_rot_axisT_inplace(knd, sv, cv, ACC, v0 + 3*TILE, t0, t1, t2, t3);
                }
                if (active) {
                    int32_t ax = is_rev ? (knd - 3) : (knd + 3);
                    AscendC::Add(ACC[v0 + ax * TILE], ACC[v0 + ax * TILE], qddv, TILE);
                }
            } else {
                const int32_t pv0 = p * 6 * TILE;
                if (is_pri) v_cross3(S, TR_OFF, VEL, pv0, S, MCX_OFF, t0, t1);
                else v_cross3_const(tm, VEL, pv0, S, MCX_OFF, t0, t1);
                for (int32_t k = 0; k < 3; ++k) AscendC::Sub(S[MOM_OFF+k*TILE], VEL[pv0+(k+3)*TILE], S[MCX_OFF+k*TILE], TILE);
                v_matTvec3_const(rm, VEL, pv0, VEL, v0, t0);
                v_matTvec3_const(rm, S, MOM_OFF, VEL, v0 + 3*TILE, t0);
                if (is_rev) {
                    AscendC::LocalTensor<float> sv = SC[sc0], cv = SC[sc0 + TILE];
                    v_rot_axisT_inplace(knd, sv, cv, VEL, v0, t0, t1, t2, t3);
                    v_rot_axisT_inplace(knd, sv, cv, VEL, v0 + 3*TILE, t0, t1, t2, t3);
                }
                if (active) {
                    int32_t ax = is_rev ? (knd - 3) : (knd + 3);
                    AscendC::Add(VEL[v0 + ax * TILE], VEL[v0 + ax * TILE], qdv, TILE);
                }

                if (is_pri) v_cross3(S, TR_OFF, ACC, pv0, S, MCX_OFF, t0, t1);
                else v_cross3_const(tm, ACC, pv0, S, MCX_OFF, t0, t1);
                for (int32_t k = 0; k < 3; ++k) AscendC::Sub(S[MOM_OFF+k*TILE], ACC[pv0+(k+3)*TILE], S[MCX_OFF+k*TILE], TILE);
                v_matTvec3_const(rm, ACC, pv0, ACC, v0, t0);
                v_matTvec3_const(rm, S, MOM_OFF, ACC, v0 + 3*TILE, t0);
                if (is_rev) {
                    AscendC::LocalTensor<float> sv = SC[sc0], cv = SC[sc0 + TILE];
                    v_rot_axisT_inplace(knd, sv, cv, ACC, v0, t0, t1, t2, t3);
                    v_rot_axisT_inplace(knd, sv, cv, ACC, v0 + 3*TILE, t0, t1, t2, t3);
                    const int32_t ax = knd - 3;
                    const int32_t a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
                    AscendC::Add(ACC[v0 + ax * TILE], ACC[v0 + ax * TILE], qddv, TILE);
                    AscendC::Mul(t0, VEL[v0 + a2 * TILE], qdv, TILE); AscendC::Add(ACC[v0 + a1 * TILE], ACC[v0 + a1 * TILE], t0, TILE);
                    AscendC::Mul(t0, VEL[v0 + a1 * TILE], qdv, TILE); AscendC::Sub(ACC[v0 + a2 * TILE], ACC[v0 + a2 * TILE], t0, TILE);
                    AscendC::Mul(t0, VEL[v0 + (3+a2) * TILE], qdv, TILE); AscendC::Add(ACC[v0 + (3+a1) * TILE], ACC[v0 + (3+a1) * TILE], t0, TILE);
                    AscendC::Mul(t0, VEL[v0 + (3+a1) * TILE], qdv, TILE); AscendC::Sub(ACC[v0 + (3+a2) * TILE], ACC[v0 + (3+a2) * TILE], t0, TILE);
                } else if (is_pri) {
                    const int32_t ax = knd;
                    const int32_t a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
                    AscendC::Add(ACC[v0 + (3 + ax) * TILE], ACC[v0 + (3 + ax) * TILE], qddv, TILE);
                    AscendC::Mul(t0, VEL[v0 + a2 * TILE], qdv, TILE); AscendC::Add(ACC[v0 + (3+a1) * TILE], ACC[v0 + (3+a1) * TILE], t0, TILE);
                    AscendC::Mul(t0, VEL[v0 + a1 * TILE], qdv, TILE); AscendC::Sub(ACC[v0 + (3+a2) * TILE], ACC[v0 + (3+a2) * TILE], t0, TILE);
                }
            }

            const __gm__ float* Im = &inertia_mat[i * 36];
            v_matvec6_const(Im, VEL, v0, S, MOM_OFF, t0);
            v_matvec6_const(Im, ACC, v0, FRC, v0, t0);
            v_cross3(VEL, v0, S, MOM_OFF, S, FC_OFF, t0, t1);
            v_cross3(VEL, v0+3*TILE, S, MOM_OFF+3*TILE, S, MCX_OFF, t0, t1);
            for (int32_t k = 0; k < 3; ++k) AscendC::Add(S[FC_OFF+k*TILE], S[FC_OFF+k*TILE], S[MCX_OFF+k*TILE], TILE);
            v_cross3(VEL, v0, S, MOM_OFF+3*TILE, S, FC_OFF+3*TILE, t0, t1);
            for (int32_t k = 0; k < 6; ++k) AscendC::Add(FRC[v0+k*TILE], FRC[v0+k*TILE], S[FC_OFF+k*TILE], TILE);

            if (has_fext != 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
                for (int32_t k = 0; k < 6; ++k) {
                    AscendC::DataCopy(S[PA_OFF + k * TILE], g_fext[(i * 6 + k) * N_pad + n0], TILE);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
                for (int32_t k = 0; k < 6; ++k) {
                    AscendC::Sub(FRC[v0 + k * TILE], FRC[v0 + k * TILE], S[PA_OFF + k * TILE], TILE);
                }
            }
        }

        for (int32_t i = L - 1; i >= 0; --i) {
            const int32_t knd = lk[i], jnt = lj[i], v0 = i * 6 * TILE;
            const bool active = (knd >= 0 && jnt >= 0);
            if (active) {
                const int32_t ax = (knd >= 3) ? (knd - 3) : (knd + 3);
                float m = lmul[i];
                if (m == 1.0f) {
                    AscendC::Add(TAU[jnt*TILE], TAU[jnt*TILE], FRC[v0+ax*TILE], TILE);
                } else {
                    AscendC::Muls(t0, FRC[v0+ax*TILE], m, TILE);
                    AscendC::Add(TAU[jnt*TILE], TAU[jnt*TILE], t0, TILE);
                }
            }
            const int32_t p = lp[i];
            if (p >= 0) {
                const int32_t pv0 = p * 6 * TILE, sc0 = i * 2 * TILE;
                const float* rm = &rf[i * 9]; const float* tm = &tf[i * 3];
                if (active && knd >= 3) {
                    AscendC::LocalTensor<float> sv = SC[sc0], cv = SC[sc0 + TILE];
                    v_rot_axis(knd, sv, cv, FRC, v0, S, TMP_OFF, t0, t1);
                    v_rot_axis(knd, sv, cv, FRC, v0 + 3*TILE, S, TMP_OFF + 3*TILE, t0, t1);
                    v_matvec3_const(rm, S, TMP_OFF, S, MF_OFF, t0);
                    v_matvec3_const(rm, S, TMP_OFF + 3*TILE, S, MF_OFF + 3*TILE, t0);
                } else {
                    v_matvec3_const(rm, FRC, v0, S, MF_OFF, t0);
                    v_matvec3_const(rm, FRC, v0 + 3*TILE, S, MF_OFF + 3*TILE, t0);
                }
                if (active && knd < 3) {
                    for (int32_t r = 0; r < 3; ++r) {
                        AscendC::Muls(t0, SC[sc0], rm[r * 3 + knd], TILE);
                        AscendC::Adds(S[TR_OFF + r * TILE], t0, tm[r], TILE);
                    }
                    v_cross3(S, TR_OFF, S, MF_OFF + 3*TILE, S, MCX_OFF, t0, t1);
                } else {
                    v_cross3_const(tm, S, MF_OFF + 3*TILE, S, MCX_OFF, t0, t1);
                }
                for (int32_t k = 0; k < 3; ++k) AscendC::Add(S[MF_OFF+k*TILE], S[MF_OFF+k*TILE], S[MCX_OFF+k*TILE], TILE);
                for (int32_t k = 0; k < 6; ++k) AscendC::Add(FRC[pv0+k*TILE], FRC[pv0+k*TILE], S[MF_OFF+k*TILE], TILE);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        for (int32_t j = 0; j < D; ++j) AscendC::DataCopy(g_tau[j * N_pad + n0], TAU[j * TILE], TILE);
        if (save_vaf != 0) {
            for (int32_t i = 0; i < L; ++i) {
                const int32_t v0 = i * 6 * TILE;
                const int32_t base_out = i * 18;
                for (int32_t k = 0; k < 6; ++k) {
                    AscendC::DataCopy(g_vaf[(base_out + k) * N_pad + n0], VEL[v0 + k * TILE], TILE);
                }
                for (int32_t k = 0; k < 6; ++k) {
                    AscendC::DataCopy(g_vaf[(base_out + 6 + k) * N_pad + n0], ACC[v0 + k * TILE], TILE);
                }
                for (int32_t k = 0; k < 6; ++k) {
                    AscendC::DataCopy(g_vaf[(base_out + 12 + k) * N_pad + n0], FRC[v0 + k * TILE], TILE);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

extern "C" int64_t call_cannrobo_rnea_fwd_vec32_ac(
    uint32_t blocks, void* stream,
    uint64_t q_ptr, uint64_t qd_ptr, uint64_t qdd_ptr, uint64_t tau_ptr,
    uint64_t fext_ptr, uint64_t vaf_ptr,
    uint64_t parents_ptr, uint64_t kinds_ptr, uint64_t joints_ptr,
    uint64_t rot_ptr, uint64_t trans_ptr, uint64_t mul_ptr, uint64_t add_ptr,
    uint64_t inertia_ptr, uint64_t g_ptr,
    int32_t N_pad, int32_t L, int32_t D, int32_t has_fext, int32_t save_vaf
) {
    cannrobo_rnea_fwd_vec32_ac<<<blocks, nullptr, stream>>>(
        reinterpret_cast<__gm__ float*>(q_ptr), reinterpret_cast<__gm__ float*>(qd_ptr),
        reinterpret_cast<__gm__ float*>(qdd_ptr), reinterpret_cast<__gm__ float*>(tau_ptr),
        reinterpret_cast<__gm__ float*>(fext_ptr), reinterpret_cast<__gm__ float*>(vaf_ptr),
        reinterpret_cast<__gm__ int32_t*>(parents_ptr), reinterpret_cast<__gm__ int32_t*>(kinds_ptr),
        reinterpret_cast<__gm__ int32_t*>(joints_ptr), reinterpret_cast<__gm__ float*>(rot_ptr),
        reinterpret_cast<__gm__ float*>(trans_ptr), reinterpret_cast<__gm__ float*>(mul_ptr),
        reinterpret_cast<__gm__ float*>(add_ptr), reinterpret_cast<__gm__ float*>(inertia_ptr),
        reinterpret_cast<__gm__ float*>(g_ptr), N_pad, L, D, has_fext, save_vaf);
    return 0;
}

template <int32_t TNUM>
__aicore__ inline void dispatch_rnea_simt(
    GM_ADDR q, GM_ADDR qd, GM_ADDR qdd, GM_ADDR tau,
    GM_ADDR topo_i32, GM_ADDR topo_f32, GM_ADDR gm_work
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_rnea_fwd_vf<TNUM>>(
        AscendC::Simt::Dim3{TNUM, 1, 1},
        reinterpret_cast<__gm__ const float*>(q), reinterpret_cast<__gm__ const float*>(qd),
        reinterpret_cast<__gm__ const float*>(qdd), reinterpret_cast<__gm__ float*>(tau),
        reinterpret_cast<__gm__ const int32_t*>(topo_i32),
        reinterpret_cast<__gm__ const float*>(topo_f32),
        reinterpret_cast<__gm__ float*>(gm_work)
    );
#endif
}

extern "C" __global__ __vector__ void cannrobo_rnea_fwd_simt32_ac(
    GM_ADDR q, GM_ADDR qd, GM_ADDR qdd, GM_ADDR tau,
    GM_ADDR topo_i32, GM_ADDR topo_f32, GM_ADDR gm_work
) {
    dispatch_rnea_simt<32>(q, qd, qdd, tau, topo_i32, topo_f32, gm_work);
}

extern "C" __global__ __vector__ void cannrobo_rnea_fwd_simt128_ac(
    GM_ADDR q, GM_ADDR qd, GM_ADDR qdd, GM_ADDR tau,
    GM_ADDR topo_i32, GM_ADDR topo_f32, GM_ADDR gm_work
) {
    dispatch_rnea_simt<128>(q, qd, qdd, tau, topo_i32, topo_f32, gm_work);
}

extern "C" int64_t call_cannrobo_rnea_fwd_simt32_ac(
    uint32_t blocks, void* stream,
    uint64_t q, uint64_t qd, uint64_t qdd, uint64_t tau,
    uint64_t topo_i32, uint64_t topo_f32, uint64_t gm_work
) {
    cannrobo_rnea_fwd_simt32_ac<<<blocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(qd),
        reinterpret_cast<uint8_t*>(qdd), reinterpret_cast<uint8_t*>(tau),
        reinterpret_cast<uint8_t*>(topo_i32), reinterpret_cast<uint8_t*>(topo_f32),
        reinterpret_cast<uint8_t*>(gm_work));
    return 0;
}

extern "C" int64_t call_cannrobo_rnea_fwd_simt128_ac(
    uint32_t blocks, void* stream,
    uint64_t q, uint64_t qd, uint64_t qdd, uint64_t tau,
    uint64_t topo_i32, uint64_t topo_f32, uint64_t gm_work
) {
    cannrobo_rnea_fwd_simt128_ac<<<blocks, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q), reinterpret_cast<uint8_t*>(qd),
        reinterpret_cast<uint8_t*>(qdd), reinterpret_cast<uint8_t*>(tau),
        reinterpret_cast<uint8_t*>(topo_i32), reinterpret_cast<uint8_t*>(topo_f32),
        reinterpret_cast<uint8_t*>(gm_work));
    return 0;
}
"""

#: 源码哈希登记（修改 ``_RNEA_VEC32_SRC`` 时须同步更新）。
RNEA_VEC32_SOURCE_SHA = "3c8a8189e34c4b1e"
ascend_ac.register("cannrobo_rnea_fwd_vec32_ac", _RNEA_VEC32_SRC, RNEA_VEC32_SOURCE_SHA)

_LIB: ctypes.CDLL | None = None
_SIMT_META_CACHE: dict[tuple[object, ...], torch.Tensor] = {}
_SIMT_TOPO_F32_CACHE: dict[tuple[object, ...], torch.Tensor] = {}
_SIMT_WORK_CACHE: dict[tuple[object, ...], torch.Tensor] = {}


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        ascend_ac.assert_fresh("cannrobo_rnea_fwd_vec32_ac")
        lib = ascend_ac.compile_kernel("cannrobo_rnea_fwd_vec32_ac", _RNEA_VEC32_SRC)
        lib.call_cannrobo_rnea_fwd_vec32_ac.argtypes = (
            [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 15 + [ctypes.c_int32] * 5
        )
        lib.call_cannrobo_rnea_fwd_vec32_ac.restype = ctypes.c_int64
        simt_args = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_uint64] * 7
        for sym in ("call_cannrobo_rnea_fwd_simt32_ac", "call_cannrobo_rnea_fwd_simt128_ac"):
            fn = getattr(lib, sym)
            fn.argtypes = simt_args
            fn.restype = ctypes.c_int64
        _LIB = lib
    return _LIB


@dataclass(frozen=True)
class _RneaTopoPack:
    """按拓扑顺序重排好的静态运动树张量表（驻留目标设备，经 ``static_cache`` 复用）。"""

    order_t: torch.Tensor  #: ``(L,)`` int64：拓扑位置 i -> 原始 link 下标
    inv_order_t: torch.Tensor  #: ``(L,)`` int64：原始 link 下标 -> 拓扑位置 i
    parents_i32: torch.Tensor  #: ``(L,)`` int32（拓扑索引，根为 -1）
    kinds_i32: torch.Tensor  #: ``(L,)`` int32
    joints_i32: torch.Tensor  #: ``(L,)`` int32
    rot_f32: torch.Tensor  #: ``(L, 9)`` fp32
    trans_f32: torch.Tensor  #: ``(L, 3)`` fp32
    mul_f32: torch.Tensor  #: ``(L,)`` fp32
    add_f32: torch.Tensor  #: ``(L,)`` fp32
    inertia_f32: torch.Tensor  #: ``(L, 36)`` fp32
    movable_orig: torch.Tensor  #: ``(L,)`` bool（原始 link 顺序，供 stride=32 写 R/p）
    joint_map_orig: torch.Tensor  #: ``(L,)`` long（原始 link 顺序）
    joint_offset_orig: torch.Tensor  #: ``(2L,)`` fp32（原始 link 顺序）


def build_topo_pack(
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    all_movable: bool,
    direct_joints: bool,
) -> _RneaTopoPack:
    """按 ``chain_schedule`` 重排静态动力学表，保证内核扫描满足父先子后。"""
    dev = fixed_transforms.device
    num_links = int(fixed_transforms.shape[0])
    order = chain_schedule(level_starts, level_links, link_map)
    if len(order) != num_links:
        raise ValueError(f"拓扑调度长度 {len(order)} 与 num_links={num_links} 不一致")
    inv_order = [0] * num_links
    for topo_i, orig_k in enumerate(order):
        inv_order[orig_k] = topo_i

    parents_orig = link_map.tolist()
    jtype_orig = joint_map_type.tolist()
    if direct_joints:
        jidx_orig = list(range(num_links))
        scale_orig = [1.0] * num_links
        off_orig = [0.0] * num_links
        joint_map_orig = torch.arange(num_links, dtype=torch.long, device=dev)
        joint_offset_orig = (
            torch.tensor([1.0, 0.0] * num_links, dtype=torch.float32, device=dev)
        )
    else:
        jidx_orig = joint_map.tolist()
        off2 = joint_offset_map.view(num_links, 2).to(torch.float32)
        scale_orig = off2[:, 0].tolist()
        off_orig = off2[:, 1].tolist()
        joint_map_orig = joint_map.to(torch.long)
        joint_offset_orig = joint_offset_map.to(torch.float32)

    movable_list = [
        all_movable or (jtype_orig[k] != -1 and jidx_orig[k] >= 0) for k in range(num_links)
    ]
    parents_topo: list[int] = []
    kinds_topo: list[int] = []
    joints_topo: list[int] = []
    mul_topo: list[float] = []
    add_topo: list[float] = []
    for topo_i, orig_k in enumerate(order):
        p_orig = parents_orig[orig_k]
        if p_orig < 0 or p_orig == orig_k:
            parents_topo.append(-1)
        else:
            p_topo = inv_order[p_orig]
            if p_topo >= topo_i:
                raise ValueError(f"无效运动树拓扑：link {orig_k} 的父节点 {p_orig} 不在其之前")
            parents_topo.append(p_topo)
        if movable_list[orig_k]:
            kinds_topo.append(int(jtype_orig[orig_k]))
            joints_topo.append(int(jidx_orig[orig_k]))
            mul_topo.append(float(scale_orig[orig_k]))
            add_topo.append(float(off_orig[orig_k]))
        else:
            kinds_topo.append(-1)
            joints_topo.append(-1)
            mul_topo.append(1.0)
            add_topo.append(0.0)

    order_t = torch.tensor(order, dtype=torch.long, device=dev)
    inv_order_t = torch.tensor(inv_order, dtype=torch.long, device=dev)
    ft = fixed_transforms.to(torch.float32).index_select(0, order_t)
    rot_f32 = ft[:, :3, :3].reshape(num_links, 9).contiguous()
    trans_f32 = ft[:, :3, 3].reshape(num_links, 3).contiguous()
    inert_orig = spatial_inertia(link_masses_com.to(torch.float32), link_inertias.to(torch.float32))
    inertia_f32 = inert_orig.index_select(0, order_t).reshape(num_links, 36).contiguous()

    return _RneaTopoPack(
        order_t=order_t,
        inv_order_t=inv_order_t,
        parents_i32=torch.tensor(parents_topo, dtype=torch.int32, device=dev).contiguous(),
        kinds_i32=torch.tensor(kinds_topo, dtype=torch.int32, device=dev).contiguous(),
        joints_i32=torch.tensor(joints_topo, dtype=torch.int32, device=dev).contiguous(),
        rot_f32=rot_f32,
        trans_f32=trans_f32,
        mul_f32=torch.tensor(mul_topo, dtype=torch.float32, device=dev).contiguous(),
        add_f32=torch.tensor(add_topo, dtype=torch.float32, device=dev).contiguous(),
        inertia_f32=inertia_f32,
        movable_orig=torch.tensor(movable_list, dtype=torch.bool, device=dev),
        joint_map_orig=joint_map_orig,
        joint_offset_orig=joint_offset_orig,
    )


def _cached_topo_pack(
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    all_movable: bool,
    direct_joints: bool,
) -> _RneaTopoPack:
    tag = f"ascend_ac_rnea_topo:{int(all_movable)}:{int(direct_joints)}"
    return static_cache(
        tag,
        (
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            level_starts,
            level_links,
        ),
        lambda: build_topo_pack(
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            level_starts,
            level_links,
            all_movable,
            direct_joints,
        ),
    )


def _project_fext_topo(
    f_ext: torch.Tensor,
    pack: _RneaTopoPack,
    batch_size: int,
    num_links: int,
    external_force_link_map: torch.Tensor | None,
    external_force_starts: torch.Tensor | None,
    external_force_links: torch.Tensor | None,
    external_force_transforms: torch.Tensor | None,
    num_original_links: int | None,
    project_external_forces: bool,
) -> torch.Tensor:
    """将公开 ``f_ext`` 投影并重排成拓扑顺序的 ``(B, L, 6)`` fp32 张量。"""
    if not project_external_forces:
        f_orig = f_ext.reshape(batch_size, num_links, 6).to(torch.float32)
        return f_orig.index_select(1, pack.order_t)
    if (
        external_force_link_map is None
        or external_force_starts is None
        or external_force_links is None
        or external_force_transforms is None
    ):
        raise ValueError("project_external_forces=True 缺少外力投影表")
    n_orig = num_links if num_original_links is None else int(num_original_links)
    f_all = f_ext.reshape(batch_size, n_orig, 6).to(torch.float32)

    def _build_proj():
        link_map_l = external_force_link_map.tolist()
        starts_l = external_force_starts.tolist()
        fixed_l = external_force_links.tolist()
        transforms = external_force_transforms.reshape(-1, 12).to(torch.float32)
        x_mats = motion_transform(transforms[:, :9].view(-1, 3, 3), transforms[:, 9:])
        return link_map_l, starts_l, fixed_l, x_mats

    link_map_l, starts_l, fixed_l, x_mats = static_cache(
        "ascend_ac_rnea_fext_proj",
        (
            external_force_link_map,
            external_force_starts,
            external_force_links,
            external_force_transforms,
        ),
        _build_proj,
    )
    projected = []
    for k in range(num_links):
        total = f_all[:, link_map_l[k]]
        for idx in range(starts_l[k], starts_l[k + 1]):
            fixed = fixed_l[idx]
            total = total + f_all[:, fixed] @ x_mats[fixed]
        projected.append(total)
    f_orig = torch.stack(projected, dim=1)
    return f_orig.index_select(1, pack.order_t)


def _simt_buffers(
    dev: torch.device,
    pack: _RneaTopoPack,
    n_pad: int,
    batch_size: int,
    num_links: int,
    num_dof: int,
    blocks: int,
    tnum: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    meta_key = (dev, id(pack), n_pad, batch_size, num_links, num_dof)
    topo_i32 = _SIMT_META_CACHE.get(meta_key)
    if topo_i32 is None:
        header = torch.tensor(
            [n_pad, batch_size, num_links, num_dof], dtype=torch.int32, device=dev
        )
        topo_i32 = torch.cat(
            [header, pack.parents_i32, pack.kinds_i32, pack.joints_i32]
        ).contiguous()
        _SIMT_META_CACHE[meta_key] = topo_i32

    f32_key = (dev, id(pack))
    topo_f32 = _SIMT_TOPO_F32_CACHE.get(f32_key)
    if topo_f32 is None:
        zeros_g = torch.zeros((6,), dtype=torch.float32, device=dev)
        topo_f32 = torch.cat(
            [
                pack.rot_f32.reshape(-1),
                pack.trans_f32.reshape(-1),
                pack.mul_f32.reshape(-1),
                pack.add_f32.reshape(-1),
                pack.inertia_f32.reshape(-1),
                zeros_g,
            ]
        ).contiguous()
        _SIMT_TOPO_F32_CACHE[f32_key] = topo_f32

    work_key = (dev, blocks, num_links, num_dof, tnum)
    gm_work = _SIMT_WORK_CACHE.get(work_key)
    if gm_work is None:
        gm_work = torch.empty(
            (blocks, num_links * 20 + num_dof, tnum), dtype=torch.float32, device=dev
        )
        _SIMT_WORK_CACHE[work_key] = gm_work
    return topo_i32, topo_f32, gm_work


def rnea_forward_ascend_ac(
    tau: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    qdd: torch.Tensor,
    fixed_transforms: torch.Tensor,
    link_masses_com: torch.Tensor,
    link_inertias: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    gravity: torch.Tensor,
    level_starts: torch.Tensor,
    level_links: torch.Tensor,
    forward_cache: torch.Tensor,
    batch_size: int,
    num_links: int,
    num_dof: int,
    threads_per_batch: int = 1,
    all_movable: bool = False,
    direct_joints: bool = False,
    external_force_link_map: torch.Tensor | None = None,
    external_force_starts: torch.Tensor | None = None,
    external_force_links: torch.Tensor | None = None,
    external_force_transforms: torch.Tensor | None = None,
    num_original_links: int | None = None,
    project_external_forces: bool = False,
    f_ext: torch.Tensor | None = None,
    save_for_backward: bool = True,
    backend: str | None = None,
) -> None:
    """用原生 Ascend C 内核执行 RNEA 前向，原地写入 ``tau`` 与可选缓存。

    ``backend="auto"``（默认）在昇腾 950PR 且 ``f_ext is None``、``save_for_backward=False``
    时走实测最快的硬件 SIMT（``simt32``/``simt128``），其余情况（含外力投影、反向缓存、
    非 950PR 架构或 ``backend="vec"``）走可移植 32-wide Vector SIMD。
    """
    global CALLS
    if q.dtype != torch.float32:
        raise ValueError(f"cannrobo.ascend_ac.dynamics 仅支持 float32，收到 {q.dtype}")
    if num_links > MAX_LINKS or num_dof > MAX_DOF:
        raise ValueError(
            f"cannrobo.ascend_ac.dynamics 容量上限 L<={MAX_LINKS}, D<={MAX_DOF}，"
            f"收到 L={num_links}, D={num_dof}"
        )

    chosen = ascend_ac.resolve_backend(backend)
    dev = q.device
    pack = _cached_topo_pack(
        fixed_transforms,
        link_masses_com,
        link_inertias,
        joint_map_type,
        joint_map,
        link_map,
        joint_offset_map,
        level_starts,
        level_links,
        all_movable,
        direct_joints,
    )

    q2 = q.reshape(batch_size, num_dof).contiguous()
    qd2 = qd.reshape(batch_size, num_dof).contiguous()
    qdd2 = qdd.reshape(batch_size, num_dof).contiguous()
    n_pad = ((batch_size + TILE - 1) // TILE) * TILE
    if batch_size == n_pad:
        q_soa = q2.T.contiguous()
        qd_soa = qd2.T.contiguous()
        qdd_soa = qdd2.T.contiguous()
    else:
        pad = n_pad - batch_size
        q_soa = torch.nn.functional.pad(q2.T, (0, pad)).contiguous()
        qd_soa = torch.nn.functional.pad(qd2.T, (0, pad)).contiguous()
        qdd_soa = torch.nn.functional.pad(qdd2.T, (0, pad)).contiguous()

    tau_soa = torch.empty((num_dof, n_pad), device=dev, dtype=torch.float32)
    g_acc = gravity.reshape(6).to(device=dev, dtype=torch.float32).contiguous()

    lib = _get_lib()
    cur_stream = torch.npu.current_stream(dev)

    if chosen == "simt" and f_ext is None and not save_for_backward:
        tnum = 128 if batch_size > 256 else 32
        n_blocks = max(1, min((batch_size + tnum - 1) // tnum, MAX_BLOCKS))
        topo_i32, topo_f32, gm_work = _simt_buffers(
            dev, pack, n_pad, batch_size, num_links, num_dof, n_blocks, tnum
        )
        topo_f32[-6:].copy_(g_acc)
        simt_fn = (
            lib.call_cannrobo_rnea_fwd_simt128_ac
            if tnum == 128
            else lib.call_cannrobo_rnea_fwd_simt32_ac
        )
        with torch.no_grad():
            simt_fn(
                n_blocks,
                ctypes.c_void_p(cur_stream.npu_stream),
                q_soa.data_ptr(),
                qd_soa.data_ptr(),
                qdd_soa.data_ptr(),
                tau_soa.data_ptr(),
                topo_i32.data_ptr(),
                topo_f32.data_ptr(),
                gm_work.data_ptr(),
            )
            tau.reshape(batch_size, num_dof).copy_(tau_soa[:, :batch_size].T)
        CALLS += 1
        STATS["launches"] += 1
        STATS["states"] += batch_size
        return

    has_fext = 0
    fext_soa: torch.Tensor | None = None
    fext_ptr = 0
    if f_ext is not None:
        has_fext = 1
        f_topo = _project_fext_topo(
            f_ext,
            pack,
            batch_size,
            num_links,
            external_force_link_map,
            external_force_starts,
            external_force_links,
            external_force_transforms,
            num_original_links,
            project_external_forces,
        )
        f_t = f_topo.reshape(batch_size, num_links * 6).T
        if batch_size == n_pad:
            fext_soa = f_t.contiguous()
        else:
            fext_soa = torch.nn.functional.pad(f_t, (0, n_pad - batch_size)).contiguous()
        fext_ptr = fext_soa.data_ptr()

    save_vaf = 1 if save_for_backward else 0
    vaf_soa: torch.Tensor | None = None
    vaf_ptr = 0
    if save_for_backward:
        vaf_soa = torch.empty((num_links * 18, n_pad), device=dev, dtype=torch.float32)
        vaf_ptr = vaf_soa.data_ptr()

    n_blocks = min(MAX_BLOCKS, max(1, n_pad // TILE))

    with torch.no_grad():
        lib.call_cannrobo_rnea_fwd_vec32_ac(
            n_blocks,
            ctypes.c_void_p(cur_stream.npu_stream),
            q_soa.data_ptr(),
            qd_soa.data_ptr(),
            qdd_soa.data_ptr(),
            tau_soa.data_ptr(),
            fext_ptr,
            vaf_ptr,
            pack.parents_i32.data_ptr(),
            pack.kinds_i32.data_ptr(),
            pack.joints_i32.data_ptr(),
            pack.rot_f32.data_ptr(),
            pack.trans_f32.data_ptr(),
            pack.mul_f32.data_ptr(),
            pack.add_f32.data_ptr(),
            pack.inertia_f32.data_ptr(),
            g_acc.data_ptr(),
            n_pad,
            num_links,
            num_dof,
            has_fext,
            save_vaf,
        )
        tau.reshape(batch_size, num_dof).copy_(tau_soa[:, :batch_size].T)
        if vaf_soa is not None:
            stride = 32 if threads_per_batch > 1 else 20
            cache = forward_cache.reshape(batch_size, num_links, stride)
            vaf_b = (
                vaf_soa[:, :batch_size]
                .view(num_links, 18, batch_size)
                .permute(2, 0, 1)
                .index_select(1, pack.inv_order_t)
            )
            cache[:, :, 0:18].copy_(vaf_b)
            cache[:, :, 18:20].zero_()
            if threads_per_batch > 1:
                rot, pos, _ = local_rotation_translation(
                    q2,
                    fixed_transforms,
                    joint_map_type,
                    pack.joint_map_orig,
                    pack.joint_offset_orig,
                    pack.movable_orig,
                )
                cache[:, :, 20:29].copy_(rot.reshape(batch_size, num_links, 9))
                cache[:, :, 29:32].copy_(pos)

    CALLS += 1
    STATS["launches"] += 1
    STATS["states"] += batch_size


__all__ = [
    "CALLS",
    "MAX_DOF",
    "MAX_LINKS",
    "RNEA_VEC32_SOURCE_SHA",
    "STATS",
    "TILE",
    "build_topo_pack",
    "rnea_forward_ascend_ac",
]
