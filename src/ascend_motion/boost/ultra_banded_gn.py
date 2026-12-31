"""Ultra-fast fused banded Gauss-Newton primitives (2-color FD, SoA OBB, 64-wide SIMD Cholesky)."""
from __future__ import annotations

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def build_smooth_diff2(k_ctrl: int, device: torch.device | str = "cpu"):
    """Build discrete second-difference operator ``D2`` and endpoint boundary matrix ``B_end``."""
    d2 = np.zeros((k_ctrl, k_ctrl), dtype=np.float32)
    b_end = np.zeros((k_ctrl, 2), dtype=np.float32)
    for i in range(k_ctrl):
        d2[i, i] = -2.0
        if i == 0:
            b_end[i, 0] = 1.0
        else:
            d2[i, i - 1] = 1.0
        if i == k_ctrl - 1:
            b_end[i, 1] = 1.0
        else:
            d2[i, i + 1] = 1.0
    return (
        torch.from_numpy(d2).to(device).contiguous(),
        torch.from_numpy(b_end).to(device).contiguous(),
    )


def build_2color_fd_perturbations(k_ctrl: int, dof: int, eps_fd: float = 1.0e-3, device: torch.device | str = "cpu"):
    """Build ``2*D`` bipartite-colored finite-difference perturbations for a linear-interpolated spline.

    Even knots (``0, 2, ...``) and odd knots (``1, 3, ...``) have disjoint piecewise-linear support,
    allowing all ``K_CTRL * D`` columns of the obstacle Jacobian to be recovered in ``2*D`` perturbed
    rollouts instead of ``K_CTRL * D``.
    """
    p_mat = torch.zeros((2 * dof, k_ctrl, dof), device=device, dtype=torch.float32)
    for d in range(dof):
        p_mat[d, 0::2, d] = eps_fd
        p_mat[dof + d, 1::2, d] = eps_fd
    return p_mat


def build_2color_owner_masks(m_int: torch.Tensor):
    """Build even/odd ``[H, K]`` ownership masks from interpolation matrix ``m_int``."""
    h_eval, k_ctrl = int(m_int.shape[0]), int(m_int.shape[1])
    color_mask = torch.zeros((2, h_eval, k_ctrl), device=m_int.device, dtype=torch.float32)
    for h in range(h_eval):
        for k in range(k_ctrl):
            if float(m_int[h, k].item()) > 0.0:
                color_mask[k % 2, h, k] = 1.0
    return color_mask[0].contiguous(), color_mask[1].contiguous()


if _HAS_TRITON:

    @triton.jit
    def fused_obb_res_sbh_kernel(
        sbh_ptr,
        rad_ptr,
        rinv_ptr,
        tinv_ptr,
        half_ptr,
        en_ptr,
        robs_ptr,
        minsd_ptr,
        margin,
        M_TOT,
        S_TOT: tl.constexpr,
        O_TOT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Coalesced SoA-native Triton OBB residual kernel reading ``[3, S, M]`` sphere planes."""
        ps = tl.program_id(0)
        pm = tl.program_id(1)
        s_offs = ps * BLOCK_S + tl.arange(0, BLOCK_S)[:, None]
        m_offs = pm * BLOCK_M + tl.arange(0, BLOCK_M)[None, :]
        smask = s_offs < S_TOT
        mmask = m_offs < M_TOT
        mask = smask & mmask

        idx = s_offs * M_TOT + m_offs
        plane = S_TOT * M_TOT
        px = tl.load(sbh_ptr + 0 * plane + idx, mask=mask, other=0.0)
        py = tl.load(sbh_ptr + 1 * plane + idx, mask=mask, other=0.0)
        pz = tl.load(sbh_ptr + 2 * plane + idx, mask=mask, other=0.0)
        rr = tl.load(rad_ptr + s_offs, mask=smask, other=0.0)

        min_sd = tl.full([BLOCK_S, BLOCK_M], 1.0e6, tl.float32)
        for o in range(O_TOT):
            en = tl.load(en_ptr + o)
            r00 = tl.load(rinv_ptr + o * 9 + 0)
            r01 = tl.load(rinv_ptr + o * 9 + 1)
            r02 = tl.load(rinv_ptr + o * 9 + 2)
            r10 = tl.load(rinv_ptr + o * 9 + 3)
            r11 = tl.load(rinv_ptr + o * 9 + 4)
            r12 = tl.load(rinv_ptr + o * 9 + 5)
            r20 = tl.load(rinv_ptr + o * 9 + 6)
            r21 = tl.load(rinv_ptr + o * 9 + 7)
            r22 = tl.load(rinv_ptr + o * 9 + 8)
            tx = tl.load(tinv_ptr + o * 3 + 0)
            ty = tl.load(tinv_ptr + o * 3 + 1)
            tz = tl.load(tinv_ptr + o * 3 + 2)
            hx = tl.load(half_ptr + o * 3 + 0)
            hy = tl.load(half_ptr + o * 3 + 1)
            hz = tl.load(half_ptr + o * 3 + 2)

            lx = r00 * px + r01 * py + r02 * pz + tx
            ly = r10 * px + r11 * py + r12 * pz + ty
            lz = r20 * px + r21 * py + r22 * pz + tz
            qx = tl.abs(lx) - hx
            qy = tl.abs(ly) - hy
            qz = tl.abs(lz) - hz
            ox = tl.maximum(qx, 0.0)
            oy = tl.maximum(qy, 0.0)
            oz = tl.maximum(qz, 0.0)
            out_d = tl.sqrt(ox * ox + oy * oy + oz * oz)
            in_d = tl.minimum(tl.maximum(tl.maximum(qx, qy), qz), 0.0)
            sd = out_d + in_d - rr + (1.0 - en) * 10.0
            min_sd = tl.minimum(min_sd, sd)

        robs = tl.maximum(margin - min_sd, 0.0)
        tl.store(robs_ptr + idx, robs, mask=mask)
        tl.store(minsd_ptr + idx, min_sd, mask=mask)

else:
    fused_obb_res_sbh_kernel = None


AC_CHOL56_VEC_SRC = r"""
#include "kernel_operator.h"
#include <cstdint>

constexpr int32_t V = 56;
constexpr int32_t V_PAD = 64;

extern "C" __global__ __aicore__ void chol56_vec_ac(
    __gm__ float* H_ptr, __gm__ float* rhs_ptr, __gm__ float* dx_pad_ptr, int32_t B
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = AscendC::GetBlockIdx();
    int32_t bnum = AscendC::GetBlockNum();

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> u_buf, y_buf, t_buf;
    pipe.InitBuffer(u_buf, V * V_PAD * sizeof(float));
    pipe.InitBuffer(y_buf, V_PAD * sizeof(float));
    pipe.InitBuffer(t_buf, V_PAD * sizeof(float));

    AscendC::LocalTensor<float> U = u_buf.Get<float>(V * V_PAD);
    AscendC::LocalTensor<float> y_ub = y_buf.Get<float>(V_PAD);
    AscendC::LocalTensor<float> tmp = t_buf.Get<float>(V_PAD);
    AscendC::GlobalTensor<float> g_dx;
    g_dx.SetGlobalBuffer(dx_pad_ptr, B * V_PAD);

    for (int32_t b = bid; b < B; b += bnum) {
        const __gm__ float* Hb = H_ptr + b * V * V;
        const __gm__ float* rb = rhs_ptr + b * V;
        for (int32_t i = 0; i < V; ++i) {
            int32_t ro = i * V_PAD;
            for (int32_t j = 0; j < i; ++j) U.SetValue(ro + j, 0.0f);
            for (int32_t j = i; j < V; ++j) U.SetValue(ro + j, 0.5f * (Hb[i * V + j] + Hb[j * V + i]));
            for (int32_t j = V; j < V_PAD; ++j) U.SetValue(ro + j, 0.0f);
        }
        for (int32_t i = 0; i < V; ++i) y_ub.SetValue(i, rb[i]);
        for (int32_t i = V; i < V_PAD; ++i) y_ub.SetValue(i, 0.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

        for (int32_t k = 0; k < V; ++k) {
            AscendC::LocalTensor<float> uk = U[k * V_PAD];
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            for (int32_t j = 0; j < k; ++j) U.SetValue(k * V_PAD + j, 0.0f);
            float d2 = U.GetValue(k * V_PAD + k);
            if (d2 < 1.0e-9f) d2 = 1.0e-9f;
            float inv_d = 1.0f / __sqrtf(d2);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            AscendC::Muls(uk, uk, inv_d, V_PAD);

            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            float piv[V];
            for (int32_t i = k + 1; i < V; ++i) piv[i] = -U.GetValue(k * V_PAD + i);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

            for (int32_t i = k + 1; i < V; ++i) {
                AscendC::LocalTensor<float> ui = U[i * V_PAD];
                AscendC::Muls(tmp, uk, piv[i], V_PAD);
                AscendC::Add(ui, ui, tmp, V_PAD);
            }
        }

        for (int32_t k = 0; k < V; ++k) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            float yk = y_ub.GetValue(k) / U.GetValue(k * V_PAD + k);
            float save_k = yk;
            y_ub.SetValue(k, 0.0f);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);
            AscendC::Muls(tmp, U[k * V_PAD], -yk, V_PAD);
            AscendC::Add(y_ub, y_ub, tmp, V_PAD);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
            y_ub.SetValue(k, save_k);
        }

        float x[V];
        for (int32_t i = 0; i < V; ++i) x[i] = y_ub.GetValue(i);
        for (int32_t i = V - 1; i >= 0; --i) {
            int32_t ro = i * V_PAD;
            float s = x[i];
            for (int32_t k = i + 1; k < V; ++k) s -= U.GetValue(ro + k) * x[k];
            x[i] = s / U.GetValue(ro + i);
        }
        for (int32_t i = 0; i < V; ++i) y_ub.SetValue(i, x[i]);
        for (int32_t i = V; i < V_PAD; ++i) y_ub.SetValue(i, 0.0f);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopy(g_dx[b * V_PAD], y_ub, V_PAD);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
    }
}

extern "C" int64_t call_chol56_vec_ac(
    uint32_t blocks, void* stream, uint64_t H_ptr, uint64_t rhs_ptr, uint64_t dx_pad_ptr, int32_t B
) {
    chol56_vec_ac<<<blocks, nullptr, stream>>>(
        reinterpret_cast<__gm__ float*>(H_ptr),
        reinterpret_cast<__gm__ float*>(rhs_ptr),
        reinterpret_cast<__gm__ float*>(dx_pad_ptr),
        B
    );
    return 0;
}
"""
