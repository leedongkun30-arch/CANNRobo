# SPDX-License-Identifier: Apache-2.0
"""带状 Cholesky 分解与求解的原生 CANN Ascend C 内核（昇腾 NPU，无需 PyPTO）。

覆盖昇腾 NPU 在 ``CANNROBO_PYPTO=0`` 下仅剩的两处阻塞 ``NPUGraph`` 捕获的
``torch.linalg.cholesky_ex`` CPU fallback：

1. **TimeOpt 4-带宽 32 阶带状 Cholesky**（:func:`timeopt_banded_factor_solve`）：
   同时服务 ``timeopt_solver._kernel_factor``（分解 ``S H S + 1e-6 I`` 并求预测步，
   同步输出 ``L``、对角缩放 ``S``、解与正定/有限标志 ``ok``）与
   ``timeopt_solver._kernel_correct``（复用 ``L``、``S`` 求校正步）。
2. **B-Spline Seed Fitter IRLS 通用带状 Cholesky**（:func:`seed_fitter_banded_cholesky_solve`）：
   服务 ``trajectory_seed_fitter._cholesky_solve``（``K <= 32, bandwidth <= 8``），
   按上游带状顺序使用 ``sqrt(max(diag, 1e-20))`` 在片上一次完成分解与前代/回代，
   消除 ``cholesky_ex`` CPU fallback 与 ``bool(failed)`` 主机同步。

执行后端通过 ``CANNROBO_ASCEND_AC_BACKEND=auto|simt|vec``（或显式 ``backend=`` 参数）
选择：``auto`` 在昇腾 950PR（``dav-3510``）上默认走硬件 SIMT（``__simt_vf__`` +
``WarpShflSync``，零 AoS↔SoA 标量转置），在其他架构或 ``backend="vec"`` 时走可移植
Vector SIMD（``vec32``/``vec8`` + MTE2/MTE3 ``DataCopyPad`` DMA）。两套后端均完整支持
``NPUGraph`` 捕获与零退回回放。
"""

from __future__ import annotations

import ctypes

import torch

from cannrobo import ascend_ac

#: 片上 UB 容量上限。
TIMEOPT_CONTROLS = 32
TIMEOPT_BAND = 4
SEED_MAX_K = 32
SEED_MAX_BW = 8
MAX_BLOCKS = 56

#: 累计启动次数与工作量统计。
CALLS = 0
STATS: dict[str, int] = {"timeopt_launches": 0, "seed_launches": 0, "lanes": 0}

_BANDED_CHOL_AC_SRC = r"""
#include "kernel_operator.h"
#include <cstdint>

namespace {
constexpr int32_t TO_N = 32;
constexpr int32_t TO_BW = 4;
constexpr float TO_EPS = 1.0e-6f;
constexpr float DIAG_TINY = 1.0e-20f;
constexpr int32_t SEED_MAX_K = 32;
constexpr int32_t SEED_MAX_BW = 8;

template <int32_t TILE>
__aicore__ inline void run_timeopt_banded(
    GM_ADDR band_in_gm,
    GM_ADDR rhs_in_gm,
    GM_ADDR scale_in_gm,
    GM_ADDR band_out_gm,
    GM_ADDR scale_out_gm,
    GM_ADDR sol_out_gm,
    GM_ADDR ok_out_gm,
    int32_t B,
    int32_t do_factor
) {
    AscendC::GlobalTensor<float> g_band_in, g_rhs_in, g_scale_in, g_band_out, g_scale_out, g_sol_out;
    AscendC::GlobalTensor<uint8_t> g_ok_out;
    g_band_in.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(band_in_gm), B * TO_N * TO_BW);
    g_rhs_in.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rhs_in_gm), B * TO_N);
    g_scale_in.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_in_gm), B * TO_N);
    g_band_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(band_out_gm), B * TO_N * TO_BW);
    g_scale_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale_out_gm), B * TO_N);
    g_sol_out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sol_out_gm), B * TO_N);
    g_ok_out.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(ok_out_gm), B);

    int32_t bid = AscendC::GetBlockIdx();
    int32_t bnum = AscendC::GetBlockNum();
    int32_t n_tiles = (B + TILE - 1) / TILE;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_L, b_S, b_Y, b_scr, b_stg, b_ok, b_m0;
    pipe.InitBuffer(b_L, TO_N * TO_BW * TILE * sizeof(float));
    pipe.InitBuffer(b_S, TO_N * TILE * sizeof(float));
    pipe.InitBuffer(b_Y, TO_N * TILE * sizeof(float));
    pipe.InitBuffer(b_scr, 6 * TILE * sizeof(float));
    pipe.InitBuffer(b_stg, TO_N * TO_BW * sizeof(float));
    pipe.InitBuffer(b_ok, 64);
    pipe.InitBuffer(b_m0, 64);

    AscendC::LocalTensor<float> L = b_L.Get<float>(TO_N * TO_BW * TILE);
    AscendC::LocalTensor<float> SC = b_S.Get<float>(TO_N * TILE);
    AscendC::LocalTensor<float> Y = b_Y.Get<float>(TO_N * TILE);
    AscendC::LocalTensor<float> SCR = b_scr.Get<float>(6 * TILE);
    AscendC::LocalTensor<float> STG = b_stg.Get<float>(TO_N * TO_BW);
    AscendC::LocalTensor<uint8_t> OK_UB = b_ok.Get<uint8_t>(64);
    AscendC::LocalTensor<uint8_t> m0 = b_m0.Get<uint8_t>(64);

    AscendC::LocalTensor<float> val = SCR[0 * TILE];
    AscendC::LocalTensor<float> t0 = SCR[1 * TILE];
    AscendC::LocalTensor<float> ok_f = SCR[2 * TILE];
    AscendC::LocalTensor<float> zeros = SCR[3 * TILE];
    AscendC::LocalTensor<float> ones = SCR[4 * TILE];
    AscendC::LocalTensor<float> eps_v = SCR[5 * TILE];

    AscendC::Duplicate(zeros, 0.0f, TILE);
    AscendC::Duplicate(ones, 1.0f, TILE);
    AscendC::Duplicate(eps_v, TO_EPS, TILE);

    AscendC::DataCopyExtParams cp_band{1, static_cast<uint32_t>(TO_N * TO_BW * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyExtParams cp_vec{1, static_cast<uint32_t>(TO_N * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};

    for (int32_t tid = bid; tid < n_tiles; tid += bnum) {
        int32_t b0 = tid * TILE;
        int32_t n_valid = B - b0;
        if (n_valid > TILE) n_valid = TILE;

        // 1. DMA-load band_in, rhs_in, and (if !do_factor) scale_in into SoA UB.
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < n_valid; ++t) {
            int32_t b = b0 + t;
            AscendC::DataCopyPad(STG, g_band_in[b * TO_N * TO_BW], cp_band, pad_f);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TO_N; ++i) {
                for (int32_t k = 0; k < TO_BW; ++k) {
                    L.SetValue((i * TO_BW + k) * TILE + t, STG.GetValue(i * TO_BW + k));
                }
            }
            AscendC::DataCopyPad(STG, g_rhs_in[b * TO_N], cp_vec, pad_f);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < TO_N; ++i) {
                Y.SetValue(i * TILE + t, STG.GetValue(i));
            }
            if (do_factor == 0) {
                AscendC::DataCopyPad(STG, g_scale_in[b * TO_N], cp_vec, pad_f);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (int32_t i = 0; i < TO_N; ++i) {
                    SC.SetValue(i * TILE + t, STG.GetValue(i));
                }
            }
        }
        // Pad inactive lanes with identity band and zero rhs.
        for (int32_t t = n_valid; t < TILE; ++t) {
            for (int32_t i = 0; i < TO_N; ++i) {
                L.SetValue((i * TO_BW + 0) * TILE + t, 1.0f);
                for (int32_t k = 1; k < TO_BW; ++k) {
                    L.SetValue((i * TO_BW + k) * TILE + t, 0.0f);
                }
                Y.SetValue(i * TILE + t, 0.0f);
                SC.SetValue(i * TILE + t, 1.0f);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Duplicate(ok_f, 1.0f, TILE);

        // 2. Optional diagonal scaling + 4-band Cholesky factorization (branchless SIMD).
        if (do_factor != 0) {
            for (int32_t i = 0; i < TO_N; ++i) {
                AscendC::Maxs(t0, L[(i * TO_BW + 0) * TILE], DIAG_TINY, TILE);
                AscendC::Sqrt(val, t0, TILE);
                AscendC::Div(SC[i * TILE], ones, val, TILE);
            }
            // Scale lower band A[i, k] = H[i, i-k] * s[i] * s[i-k] (+ eps on diagonal).
            for (int32_t i = 0; i < TO_N; ++i) {
                int32_t io = i * TO_BW;
                AscendC::Mul(t0, L[(io + 0) * TILE], SC[i * TILE], TILE);
                AscendC::Mul(t0, t0, SC[i * TILE], TILE);
                AscendC::Add(L[(io + 0) * TILE], t0, eps_v, TILE);
                for (int32_t k = 1; k < TO_BW; ++k) {
                    if (i >= k) {
                        AscendC::Mul(t0, L[(io + k) * TILE], SC[i * TILE], TILE);
                        AscendC::Mul(L[(io + k) * TILE], t0, SC[(i - k) * TILE], TILE);
                    } else {
                        AscendC::Duplicate(L[(io + k) * TILE], 0.0f, TILE);
                    }
                }
            }
            // Banded Cholesky: row i = 0..31.
            for (int32_t i = 0; i < TO_N; ++i) {
                int32_t j_start = (i >= TO_BW - 1) ? (i - (TO_BW - 1)) : 0;
                for (int32_t j = j_start; j < i; ++j) {
                    int32_t k = i - j;
                    AscendC::Adds(val, L[(i * TO_BW + k) * TILE], 0.0f, TILE);
                    for (int32_t m = j_start; m < j; ++m) {
                        AscendC::Mul(t0, L[(i * TO_BW + (i - m)) * TILE], L[(j * TO_BW + (j - m)) * TILE], TILE);
                        AscendC::Sub(val, val, t0, TILE);
                    }
                    AscendC::Div(L[(i * TO_BW + k) * TILE], val, L[(j * TO_BW + 0) * TILE], TILE);
                }
                AscendC::Adds(val, L[(i * TO_BW + 0) * TILE], 0.0f, TILE);
                for (int32_t m = j_start; m < i; ++m) {
                    int32_t d_im = i - m;
                    AscendC::Mul(t0, L[(i * TO_BW + d_im) * TILE], L[(i * TO_BW + d_im) * TILE], TILE);
                    AscendC::Sub(val, val, t0, TILE);
                }
                // Check val > 0 and finite (val - val == 0).
                AscendC::CompareScalar(m0, val, 0.0f, AscendC::CMPMODE::GT, TILE);
                AscendC::Select(ok_f, m0, ok_f, zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
                AscendC::Sub(t0, val, val, TILE);
                AscendC::CompareScalar(m0, t0, 0.0f, AscendC::CMPMODE::EQ, TILE);
                AscendC::Select(ok_f, m0, ok_f, zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
                AscendC::Maxs(val, val, DIAG_TINY, TILE);
                AscendC::Sqrt(L[(i * TO_BW + 0) * TILE], val, TILE);
            }
        }

        // 3. Forward substitution: L y = S * rhs.
        for (int32_t i = 0; i < TO_N; ++i) {
            AscendC::Mul(val, Y[i * TILE], SC[i * TILE], TILE);
            int32_t kmax = (i < TO_BW - 1) ? i : (TO_BW - 1);
            for (int32_t k = 1; k <= kmax; ++k) {
                AscendC::Mul(t0, L[(i * TO_BW + k) * TILE], Y[(i - k) * TILE], TILE);
                AscendC::Sub(val, val, t0, TILE);
            }
            AscendC::Div(Y[i * TILE], val, L[(i * TO_BW + 0) * TILE], TILE);
        }

        // 4. Back substitution: L^T z = y, then sol = z * S + finiteness check.
        for (int32_t i = TO_N - 1; i >= 0; --i) {
            AscendC::Adds(val, Y[i * TILE], 0.0f, TILE);
            int32_t rem = (TO_N - 1) - i;
            int32_t kmax = (rem < TO_BW - 1) ? rem : (TO_BW - 1);
            for (int32_t k = 1; k <= kmax; ++k) {
                AscendC::Mul(t0, L[((i + k) * TO_BW + k) * TILE], Y[(i + k) * TILE], TILE);
                AscendC::Sub(val, val, t0, TILE);
            }
            AscendC::Div(Y[i * TILE], val, L[(i * TO_BW + 0) * TILE], TILE);
        }
        for (int32_t i = 0; i < TO_N; ++i) {
            AscendC::Mul(Y[i * TILE], Y[i * TILE], SC[i * TILE], TILE);
            AscendC::Sub(t0, Y[i * TILE], Y[i * TILE], TILE);
            AscendC::CompareScalar(m0, t0, 0.0f, AscendC::CMPMODE::EQ, TILE);
            AscendC::Select(ok_f, m0, ok_f, zeros, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
        }

        // 5. DMA-write outputs back to GM.
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < n_valid; ++t) {
            int32_t b = b0 + t;
            if (do_factor != 0) {
                for (int32_t i = 0; i < TO_N; ++i) {
                    for (int32_t k = 0; k < TO_BW; ++k) {
                        STG.SetValue(i * TO_BW + k, L.GetValue((i * TO_BW + k) * TILE + t));
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(g_band_out[b * TO_N * TO_BW], STG, cp_band);
                AscendC::PipeBarrier<PIPE_ALL>();

                for (int32_t i = 0; i < TO_N; ++i) {
                    STG.SetValue(i, SC.GetValue(i * TILE + t));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyPad(g_scale_out[b * TO_N], STG, cp_vec);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (int32_t i = 0; i < TO_N; ++i) {
                STG.SetValue(i, Y.GetValue(i * TILE + t));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(g_sol_out[b * TO_N], STG, cp_vec);
            AscendC::PipeBarrier<PIPE_ALL>();
            OK_UB.SetValue(t, static_cast<uint8_t>(ok_f.GetValue(t) > 0.5f ? 1 : 0));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_ok{1, static_cast<uint32_t>(n_valid), 0, 0, 0};
        AscendC::DataCopyPad(g_ok_out[b0], OK_UB, cp_ok);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

template <int32_t TILE>
__aicore__ inline void run_seed_banded(
    GM_ADDR normal_gm,
    GM_ADDR rhs_gm,
    GM_ADDR sol_gm,
    int32_t lanes,
    int32_t K,
    int32_t bw
) {
    AscendC::GlobalTensor<float> g_norm, g_rhs, g_sol;
    g_norm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normal_gm), lanes * K * K);
    g_rhs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rhs_gm), lanes * K);
    g_sol.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sol_gm), lanes * K);

    int32_t bid = AscendC::GetBlockIdx();
    int32_t bnum = AscendC::GetBlockNum();
    int32_t n_tiles = (lanes + TILE - 1) / TILE;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> b_L, b_Y, b_scr, b_stg, b_m0;
    pipe.InitBuffer(b_L, SEED_MAX_K * SEED_MAX_BW * TILE * sizeof(float));
    pipe.InitBuffer(b_Y, SEED_MAX_K * TILE * sizeof(float));
    pipe.InitBuffer(b_scr, 3 * TILE * sizeof(float));
    pipe.InitBuffer(b_stg, SEED_MAX_K * SEED_MAX_K * sizeof(float));
    pipe.InitBuffer(b_m0, 64);

    AscendC::LocalTensor<float> L = b_L.Get<float>(SEED_MAX_K * SEED_MAX_BW * TILE);
    AscendC::LocalTensor<float> Y = b_Y.Get<float>(SEED_MAX_K * TILE);
    AscendC::LocalTensor<float> SCR = b_scr.Get<float>(3 * TILE);
    AscendC::LocalTensor<float> STG = b_stg.Get<float>(SEED_MAX_K * SEED_MAX_K);
    AscendC::LocalTensor<uint8_t> cmp_m = b_m0.Get<uint8_t>(64);

    AscendC::LocalTensor<float> val = SCR[0 * TILE];
    AscendC::LocalTensor<float> t0 = SCR[1 * TILE];
    AscendC::LocalTensor<float> tiny_v = SCR[2 * TILE];
    AscendC::Duplicate(tiny_v, DIAG_TINY, TILE);

    AscendC::DataCopyExtParams cp_mat{1, static_cast<uint32_t>(K * K * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyExtParams cp_vec{1, static_cast<uint32_t>(K * sizeof(float)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f{false, 0, 0, 0.0f};

    for (int32_t tid = bid; tid < n_tiles; tid += bnum) {
        int32_t b0 = tid * TILE;
        int32_t n_valid = lanes - b0;
        if (n_valid > TILE) n_valid = TILE;

        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < n_valid; ++t) {
            int32_t b = b0 + t;
            AscendC::DataCopyPad(STG, g_norm[b * K * K], cp_mat, pad_f);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t row = 0; row < K; ++row) {
                for (int32_t k = 0; k < bw; ++k) {
                    int32_t col = row - k;
                    float v = (col >= 0) ? STG.GetValue(row * K + col) : 0.0f;
                    L.SetValue((row * SEED_MAX_BW + k) * TILE + t, v);
                }
            }
            AscendC::DataCopyPad(STG, g_rhs[b * K], cp_vec, pad_f);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (int32_t row = 0; row < K; ++row) {
                Y.SetValue(row * TILE + t, STG.GetValue(row));
            }
        }
        for (int32_t t = n_valid; t < TILE; ++t) {
            for (int32_t row = 0; row < K; ++row) {
                L.SetValue((row * SEED_MAX_BW + 0) * TILE + t, 1.0f);
                for (int32_t k = 1; k < bw; ++k) {
                    L.SetValue((row * SEED_MAX_BW + k) * TILE + t, 0.0f);
                }
                Y.SetValue(row * TILE + t, 0.0f);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        // Exact upstream column-major banded Cholesky (matching _banded_cholesky_solve).
        for (int32_t col = 0; col < K; ++col) {
            AscendC::Adds(val, L[(col * SEED_MAX_BW + 0) * TILE], 0.0f, TILE);
            int32_t m0 = (col >= bw - 1) ? (col - (bw - 1)) : 0;
            for (int32_t m = m0; m < col; ++m) {
                int32_t d = col - m;
                AscendC::Mul(t0, L[(col * SEED_MAX_BW + d) * TILE], L[(col * SEED_MAX_BW + d) * TILE], TILE);
                AscendC::Sub(val, val, t0, TILE);
            }
            AscendC::CompareScalar(cmp_m, val, DIAG_TINY, AscendC::CMPMODE::GT, TILE);
            AscendC::Select(val, cmp_m, val, tiny_v, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, TILE);
            AscendC::Sqrt(L[(col * SEED_MAX_BW + 0) * TILE], val, TILE);

            int32_t r_end = (col + bw < K) ? (col + bw) : K;
            for (int32_t row = col + 1; row < r_end; ++row) {
                int32_t rc = row - col;
                AscendC::Adds(val, L[(row * SEED_MAX_BW + rc) * TILE], 0.0f, TILE);
                int32_t rm0 = (row >= bw - 1) ? (row - (bw - 1)) : 0;
                for (int32_t m = rm0; m < col; ++m) {
                    AscendC::Mul(
                        t0,
                        L[(row * SEED_MAX_BW + (row - m)) * TILE],
                        L[(col * SEED_MAX_BW + (col - m)) * TILE],
                        TILE
                    );
                    AscendC::Sub(val, val, t0, TILE);
                }
                AscendC::Div(L[(row * SEED_MAX_BW + rc) * TILE], val, L[(col * SEED_MAX_BW + 0) * TILE], TILE);
            }
        }

        // Forward substitution.
        for (int32_t row = 0; row < K; ++row) {
            AscendC::Adds(val, Y[row * TILE], 0.0f, TILE);
            int32_t c0 = (row >= bw - 1) ? (row - (bw - 1)) : 0;
            for (int32_t col = c0; col < row; ++col) {
                AscendC::Mul(t0, L[(row * SEED_MAX_BW + (row - col)) * TILE], Y[col * TILE], TILE);
                AscendC::Sub(val, val, t0, TILE);
            }
            AscendC::Div(Y[row * TILE], val, L[(row * SEED_MAX_BW + 0) * TILE], TILE);
        }

        // Back substitution.
        for (int32_t row = K - 1; row >= 0; --row) {
            AscendC::Adds(val, Y[row * TILE], 0.0f, TILE);
            int32_t c_end = (row + bw < K) ? (row + bw) : K;
            for (int32_t col = row + 1; col < c_end; ++col) {
                AscendC::Mul(t0, L[(col * SEED_MAX_BW + (col - row)) * TILE], Y[col * TILE], TILE);
                AscendC::Sub(val, val, t0, TILE);
            }
            AscendC::Div(Y[row * TILE], val, L[(row * SEED_MAX_BW + 0) * TILE], TILE);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t t = 0; t < n_valid; ++t) {
            for (int32_t row = 0; row < K; ++row) {
                STG.SetValue(row, Y.GetValue(row * TILE + t));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(g_sol[(b0 + t) * K], STG, cp_vec);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
template <int32_t WARPS_PER_BLK>
__simt_vf__ __aicore__ LAUNCH_BOUND(WARPS_PER_BLK * 32) inline void simt_timeopt_warp_vf(
    __gm__ const float* __restrict__ band_in,
    __gm__ const float* __restrict__ rhs_in,
    __gm__ float* __restrict__ band_out,
    __gm__ float* __restrict__ scale_buf,
    __gm__ float* __restrict__ sol_out,
    __gm__ uint8_t* __restrict__ ok_out,
    int32_t b_and_flag
) {
    int32_t B = b_and_flag >> 1;
    int32_t do_factor = b_and_flag & 1;
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t warp_in_blk = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t total_warps = bnum * WARPS_PER_BLK;

    for (int32_t b = bid * WARPS_PER_BLK + warp_in_blk; b < B; b += total_warps) {
        const __gm__ float* h_ptr = band_in + b * TO_N * TO_BW;
        const __gm__ float* r_ptr = rhs_in + b * TO_N;
        __gm__ float* lo_ptr = band_out + b * TO_N * TO_BW;
        __gm__ float* sc_ptr = scale_buf + b * TO_N;
        __gm__ float* so_ptr = sol_out + b * TO_N;

        float h0 = h_ptr[lane * TO_BW + 0];
        float h1 = h_ptr[lane * TO_BW + 1];
        float h2 = h_ptr[lane * TO_BW + 2];
        float h3 = h_ptr[lane * TO_BW + 3];
        float si = 0.0f;
        float l0 = h0, l1 = h1, l2 = h2, l3 = h3;
        int32_t ok_lane = 1;

        if (do_factor != 0) {
            float dc = (h0 > DIAG_TINY) ? h0 : DIAG_TINY;
            si = AscendC::Simt::Rsqrt(dc);
            float s_m1 = AscendC::Simt::WarpShflUpSync(si, 1, 32);
            float s_m2 = AscendC::Simt::WarpShflUpSync(si, 2, 32);
            float s_m3 = AscendC::Simt::WarpShflUpSync(si, 3, 32);
            l0 = si * h0 * si + TO_EPS;
            l1 = (lane >= 1) ? (si * h1 * s_m1) : 0.0f;
            l2 = (lane >= 2) ? (si * h2 * s_m2) : 0.0f;
            l3 = (lane >= 3) ? (si * h3 * s_m3) : 0.0f;

            for (int32_t j = 0; j < TO_N; ++j) {
                float piv = AscendC::Simt::WarpShflSync(l0, j, 32);
                if (lane == j) {
                    if (!(piv > DIAG_TINY) || ((piv - piv) != 0.0f)) {
                        ok_lane = 0;
                        piv = 1.0f;
                    }
                    l0 = AscendC::Simt::Sqrt(piv);
                }
                float Ljj = AscendC::Simt::WarpShflSync(l0, j, 32);
                if (lane == j + 1) l1 /= Ljj;
                else if (lane == j + 2) l2 /= Ljj;
                else if (lane == j + 3) l3 /= Ljj;

                float c1 = (j + 1 < TO_N) ? AscendC::Simt::WarpShflSync(l1, j + 1, 32) : 0.0f;
                float c2 = (j + 2 < TO_N) ? AscendC::Simt::WarpShflSync(l2, j + 2, 32) : 0.0f;
                float c3 = (j + 3 < TO_N) ? AscendC::Simt::WarpShflSync(l3, j + 3, 32) : 0.0f;

                if (lane == j + 1) {
                    l0 -= c1 * c1;
                } else if (lane == j + 2) {
                    l1 -= c2 * c1;
                    l0 -= c2 * c2;
                } else if (lane == j + 3) {
                    l2 -= c3 * c1;
                    l1 -= c3 * c2;
                    l0 -= c3 * c3;
                }
            }
        } else {
            si = sc_ptr[lane];
            if (!(l0 > DIAG_TINY) || ((l0 - l0) != 0.0f)) {
                ok_lane = 0;
                l0 = 1.0f;
            }
        }

        float yi = r_ptr[lane] * si;
        for (int32_t j = 0; j < TO_N; ++j) {
            if (lane == j) yi /= l0;
            float yj = AscendC::Simt::WarpShflSync(yi, j, 32);
            if (lane == j + 1) yi -= l1 * yj;
            else if (lane == j + 2) yi -= l2 * yj;
            else if (lane == j + 3) yi -= l3 * yj;
        }
        for (int32_t j = TO_N - 1; j >= 0; --j) {
            if (lane == j) yi /= l0;
            float zj = AscendC::Simt::WarpShflSync(yi, j, 32);
            float u1 = AscendC::Simt::WarpShflSync(l1, j, 32);
            float u2 = AscendC::Simt::WarpShflSync(l2, j, 32);
            float u3 = AscendC::Simt::WarpShflSync(l3, j, 32);
            if (lane == j - 1) yi -= u1 * zj;
            else if (lane == j - 2) yi -= u2 * zj;
            else if (lane == j - 3) yi -= u3 * zj;
        }

        float sol = yi * si;
        if ((sol - sol) != 0.0f) ok_lane = 0;
        so_ptr[lane] = sol;
        if (do_factor != 0) {
            sc_ptr[lane] = si;
            lo_ptr[lane * TO_BW + 0] = l0;
            lo_ptr[lane * TO_BW + 1] = l1;
            lo_ptr[lane * TO_BW + 2] = l2;
            lo_ptr[lane * TO_BW + 3] = l3;
        }
        for (int32_t off = 16; off > 0; off >>= 1) {
            ok_lane &= AscendC::Simt::WarpShflXorSync(ok_lane, off, 32);
        }
        if (lane == 0) ok_out[b] = static_cast<uint8_t>(ok_lane);
    }
}

template <int32_t WARPS_PER_BLK>
__simt_vf__ __aicore__ LAUNCH_BOUND(WARPS_PER_BLK * 32) inline void simt_seed_warp_vf(
    __gm__ const float* __restrict__ normal_gm,
    __gm__ const float* __restrict__ rhs_gm,
    __gm__ float* __restrict__ sol_gm,
    int32_t lanes,
    int32_t K,
    int32_t bw
) {
    int32_t tid = AscendC::Simt::GetThreadIdx<0>();
    int32_t lane = tid & 31;
    int32_t warp_in_blk = tid >> 5;
    int32_t bid = AscendC::Simt::GetBlockIdx();
    int32_t bnum = AscendC::Simt::GetBlockNum();
    int32_t total_warps = bnum * WARPS_PER_BLK;

    for (int32_t b = bid * WARPS_PER_BLK + warp_in_blk; b < lanes; b += total_warps) {
        const __gm__ float* a_ptr = normal_gm + b * K * K;
        const __gm__ float* r_ptr = rhs_gm + b * K;
        __gm__ float* s_ptr = sol_gm + b * K;

        float lb[SEED_MAX_BW];
        for (int32_t d = 0; d < SEED_MAX_BW; ++d) lb[d] = 0.0f;
        float yi = 0.0f;
        if (lane < K) {
            for (int32_t d = 0; d < bw; ++d) {
                lb[d] = (lane >= d) ? a_ptr[lane * K + (lane - d)] : 0.0f;
            }
            yi = r_ptr[lane];
        } else {
            lb[0] = 1.0f;
        }

        for (int32_t j = 0; j < K; ++j) {
            if (lane == j) {
                float diag = (lb[0] > DIAG_TINY) ? lb[0] : DIAG_TINY;
                lb[0] = AscendC::Simt::Sqrt(diag);
            }
            float Ljj = AscendC::Simt::WarpShflSync(lb[0], j, 32);
            int32_t diff = lane - j;
            if (lane < K && diff >= 1 && diff < bw) {
                lb[diff] /= Ljj;
            }
            float col_v[SEED_MAX_BW];
            for (int32_t d = 1; d < bw; ++d) {
                col_v[d] = (j + d < K) ? AscendC::Simt::WarpShflSync(lb[d], j + d, 32) : 0.0f;
            }
            if (lane < K && diff >= 1 && diff < bw) {
                float cr = col_v[diff];
                for (int32_t c = 1; c <= diff; ++c) {
                    lb[diff - c] -= cr * col_v[c];
                }
            }
        }

        for (int32_t j = 0; j < K; ++j) {
            if (lane == j) yi /= lb[0];
            float yj = AscendC::Simt::WarpShflSync(yi, j, 32);
            int32_t diff = lane - j;
            if (lane < K && diff >= 1 && diff < bw) {
                yi -= lb[diff] * yj;
            }
        }
        for (int32_t j = K - 1; j >= 0; --j) {
            if (lane == j) yi /= lb[0];
            float zj = AscendC::Simt::WarpShflSync(yi, j, 32);
            for (int32_t d = 1; d < bw; ++d) {
                float ud = AscendC::Simt::WarpShflSync(lb[d], j, 32);
                if (lane == j - d) yi -= ud * zj;
            }
        }
        if (lane < K) s_ptr[lane] = yi;
    }
}
#endif
} // namespace

extern "C" __global__ __aicore__ void cannrobo_timeopt_banded_vec32_ac(
    GM_ADDR band_in, GM_ADDR rhs_in, GM_ADDR scale_in,
    GM_ADDR band_out, GM_ADDR scale_out, GM_ADDR sol_out, GM_ADDR ok_out,
    int32_t B, int32_t do_factor
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    run_timeopt_banded<32>(band_in, rhs_in, scale_in, band_out, scale_out, sol_out, ok_out, B, do_factor);
}

extern "C" __global__ __aicore__ void cannrobo_timeopt_banded_vec8_ac(
    GM_ADDR band_in, GM_ADDR rhs_in, GM_ADDR scale_in,
    GM_ADDR band_out, GM_ADDR scale_out, GM_ADDR sol_out, GM_ADDR ok_out,
    int32_t B, int32_t do_factor
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    run_timeopt_banded<8>(band_in, rhs_in, scale_in, band_out, scale_out, sol_out, ok_out, B, do_factor);
}

extern "C" __global__ __aicore__ void cannrobo_seed_banded_vec32_ac(
    GM_ADDR normal, GM_ADDR rhs, GM_ADDR sol, int32_t lanes, int32_t K, int32_t bw
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    run_seed_banded<32>(normal, rhs, sol, lanes, K, bw);
}

extern "C" __global__ __aicore__ void cannrobo_seed_banded_vec8_ac(
    GM_ADDR normal, GM_ADDR rhs, GM_ADDR sol, int32_t lanes, int32_t K, int32_t bw
) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    run_seed_banded<8>(normal, rhs, sol, lanes, K, bw);
}

extern "C" void call_cannrobo_timeopt_banded_vec32_ac(
    uint32_t block_dim, void* stream,
    void* band_in, void* rhs_in, void* scale_in,
    void* band_out, void* scale_out, void* sol_out, void* ok_out,
    int32_t B, int32_t do_factor
) {
    cannrobo_timeopt_banded_vec32_ac<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(band_in), static_cast<uint8_t*>(rhs_in),
        static_cast<uint8_t*>(scale_in), static_cast<uint8_t*>(band_out),
        static_cast<uint8_t*>(scale_out), static_cast<uint8_t*>(sol_out),
        static_cast<uint8_t*>(ok_out), B, do_factor
    );
}

extern "C" void call_cannrobo_timeopt_banded_vec8_ac(
    uint32_t block_dim, void* stream,
    void* band_in, void* rhs_in, void* scale_in,
    void* band_out, void* scale_out, void* sol_out, void* ok_out,
    int32_t B, int32_t do_factor
) {
    cannrobo_timeopt_banded_vec8_ac<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(band_in), static_cast<uint8_t*>(rhs_in),
        static_cast<uint8_t*>(scale_in), static_cast<uint8_t*>(band_out),
        static_cast<uint8_t*>(scale_out), static_cast<uint8_t*>(sol_out),
        static_cast<uint8_t*>(ok_out), B, do_factor
    );
}

extern "C" void call_cannrobo_seed_banded_vec32_ac(
    uint32_t block_dim, void* stream,
    void* normal, void* rhs, void* sol, int32_t lanes, int32_t K, int32_t bw
) {
    cannrobo_seed_banded_vec32_ac<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(normal), static_cast<uint8_t*>(rhs),
        static_cast<uint8_t*>(sol), lanes, K, bw
    );
}

extern "C" void call_cannrobo_seed_banded_vec8_ac(
    uint32_t block_dim, void* stream,
    void* normal, void* rhs, void* sol, int32_t lanes, int32_t K, int32_t bw
) {
    cannrobo_seed_banded_vec8_ac<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(normal), static_cast<uint8_t*>(rhs),
        static_cast<uint8_t*>(sol), lanes, K, bw
    );
}

extern "C" __global__ __vector__ void cannrobo_timeopt_banded_simt_w4_ac(
    GM_ADDR band_in, GM_ADDR rhs_in, GM_ADDR scale_in,
    GM_ADDR band_out, GM_ADDR scale_out, GM_ADDR sol_out, GM_ADDR ok_out,
    int32_t B, int32_t do_factor
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    GM_ADDR sc_buf = (do_factor != 0) ? scale_out : scale_in;
    AscendC::Simt::VF_CALL<simt_timeopt_warp_vf<4>>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(band_in),
        reinterpret_cast<__gm__ const float*>(rhs_in),
        reinterpret_cast<__gm__ float*>(band_out),
        reinterpret_cast<__gm__ float*>(sc_buf),
        reinterpret_cast<__gm__ float*>(sol_out),
        reinterpret_cast<__gm__ uint8_t*>(ok_out),
        (B << 1) | (do_factor & 1)
    );
#else
    run_timeopt_banded<8>(band_in, rhs_in, scale_in, band_out, scale_out, sol_out, ok_out, B, do_factor);
#endif
}

extern "C" __global__ __vector__ void cannrobo_seed_banded_simt_w4_ac(
    GM_ADDR normal, GM_ADDR rhs, GM_ADDR sol, int32_t lanes, int32_t K, int32_t bw
) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AscendC::Simt::VF_CALL<simt_seed_warp_vf<4>>(
        AscendC::Simt::Dim3{128, 1, 1},
        reinterpret_cast<__gm__ const float*>(normal),
        reinterpret_cast<__gm__ const float*>(rhs),
        reinterpret_cast<__gm__ float*>(sol),
        lanes, K, bw
    );
#else
    run_seed_banded<8>(normal, rhs, sol, lanes, K, bw);
#endif
}

extern "C" void call_cannrobo_timeopt_banded_simt_w4_ac(
    uint32_t block_dim, void* stream,
    void* band_in, void* rhs_in, void* scale_in,
    void* band_out, void* scale_out, void* sol_out, void* ok_out,
    int32_t B, int32_t do_factor
) {
    cannrobo_timeopt_banded_simt_w4_ac<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(band_in), static_cast<uint8_t*>(rhs_in),
        static_cast<uint8_t*>(scale_in), static_cast<uint8_t*>(band_out),
        static_cast<uint8_t*>(scale_out), static_cast<uint8_t*>(sol_out),
        static_cast<uint8_t*>(ok_out), B, do_factor
    );
}

extern "C" void call_cannrobo_seed_banded_simt_w4_ac(
    uint32_t block_dim, void* stream,
    void* normal, void* rhs, void* sol, int32_t lanes, int32_t K, int32_t bw
) {
    cannrobo_seed_banded_simt_w4_ac<<<block_dim, nullptr, stream>>>(
        static_cast<uint8_t*>(normal), static_cast<uint8_t*>(rhs),
        static_cast<uint8_t*>(sol), lanes, K, bw
    );
}
"""

_BANDED_CHOL_AC_SHA = "237d44e62ab284be"
ascend_ac.register("banded_cholesky_ac", _BANDED_CHOL_AC_SRC, _BANDED_CHOL_AC_SHA)

_LIB: ctypes.CDLL | None = None
_TO_ARGTYPES = [ctypes.c_uint32] + [ctypes.c_void_p] * 8 + [ctypes.c_int32] * 2
_SEED_ARGTYPES = [ctypes.c_uint32] + [ctypes.c_void_p] * 4 + [ctypes.c_int32] * 3


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        ascend_ac.assert_fresh("banded_cholesky_ac")
        lib = ascend_ac.compile_kernel("banded_cholesky_ac", _BANDED_CHOL_AC_SRC)
        for sym in (
            "call_cannrobo_timeopt_banded_vec32_ac",
            "call_cannrobo_timeopt_banded_vec8_ac",
            "call_cannrobo_timeopt_banded_simt_w4_ac",
        ):
            fn = getattr(lib, sym)
            fn.argtypes = _TO_ARGTYPES
            fn.restype = None
        for sym in (
            "call_cannrobo_seed_banded_vec32_ac",
            "call_cannrobo_seed_banded_vec8_ac",
            "call_cannrobo_seed_banded_simt_w4_ac",
        ):
            fn = getattr(lib, sym)
            fn.argtypes = _SEED_ARGTYPES
            fn.restype = None
        _LIB = lib
    return _LIB


def supports_seed_shape(size: int, bandwidth: int) -> bool:
    """判断 Seed Fitter IRLS 带状系统是否在片上 UB 容量范围内。"""
    return 0 < size <= SEED_MAX_K and 0 < bandwidth <= SEED_MAX_BW


def timeopt_banded_factor_solve(
    band: torch.Tensor,
    rhs: torch.Tensor,
    *,
    diagonal_scale: torch.Tensor | None = None,
    do_factor: bool = True,
    backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """昇腾 NPU 原生 Ascend C 4-带宽 32 阶带状 Cholesky 分解与求解。

    Args:
        band: ``(B, 32, 4)`` fp32，``do_factor=True`` 时为未缩放 Hessian 下带，
            ``do_factor=False`` 时为已分解下三角因子 ``L`` 下带。
        rhs: ``(B, 32)`` fp32 右端向量。
        diagonal_scale: ``(B, 32)`` fp32，``do_factor=False`` 时必须提供。
        do_factor: ``True`` 对应 ``_kernel_factor``，``False`` 对应 ``_kernel_correct``。
        backend: 执行后端（``"auto"`` / ``"simt"`` / ``"vec"``），默认在 950PR 上选用 ``simt``。

    Returns:
        ``(lower_band (B, 32, 4), diag_scale (B, 32), solution (B, 32), ok (B,) bool)``。
    """
    global CALLS
    chosen = ascend_ac.resolve_backend(backend)
    batch = int(band.shape[0])
    dev = band.device
    band_c = band.to(torch.float32).reshape(batch, TIMEOPT_CONTROLS, TIMEOPT_BAND).contiguous()
    rhs_c = rhs.to(torch.float32).reshape(batch, TIMEOPT_CONTROLS).contiguous()
    if do_factor:
        scale_in = rhs_c  # unused when do_factor=True
        band_out = torch.empty_like(band_c)
        scale_out = torch.empty((batch, TIMEOPT_CONTROLS), dtype=torch.float32, device=dev)
    else:
        if diagonal_scale is None:
            raise ValueError("diagonal_scale is required when do_factor=False")
        scale_in = diagonal_scale.to(torch.float32).reshape(batch, TIMEOPT_CONTROLS).contiguous()
        band_out = band_c
        scale_out = scale_in
    sol_out = torch.empty((batch, TIMEOPT_CONTROLS), dtype=torch.float32, device=dev)
    ok_u8 = torch.empty((batch,), dtype=torch.uint8, device=dev)

    if batch > 0:
        stream = torch.npu.current_stream(dev).npu_stream
        lib = _get_lib()
        if chosen == "simt":
            blocks = max(1, min((batch + 3) // 4, MAX_BLOCKS))
            fn = lib.call_cannrobo_timeopt_banded_simt_w4_ac
        else:
            tile = 8 if batch <= 512 else 32
            blocks = max(1, min((batch + tile - 1) // tile, MAX_BLOCKS))
            fn = (
                lib.call_cannrobo_timeopt_banded_vec32_ac
                if tile == 32
                else lib.call_cannrobo_timeopt_banded_vec8_ac
            )
        fn(
            blocks,
            ctypes.c_void_p(stream),
            ctypes.c_void_p(band_c.data_ptr()),
            ctypes.c_void_p(rhs_c.data_ptr()),
            ctypes.c_void_p(scale_in.data_ptr()),
            ctypes.c_void_p(band_out.data_ptr()),
            ctypes.c_void_p(scale_out.data_ptr()),
            ctypes.c_void_p(sol_out.data_ptr()),
            ctypes.c_void_p(ok_u8.data_ptr()),
            batch,
            int(do_factor),
        )
        CALLS += 1
        STATS["timeopt_launches"] += 1
        STATS["lanes"] += batch

    return band_out, scale_out, sol_out, ok_u8 != 0


def seed_fitter_banded_cholesky_solve(
    normal: torch.Tensor,
    rhs: torch.Tensor,
    bandwidth: int,
    *,
    backend: str | None = None,
) -> torch.Tensor:
    """昇腾 NPU 原生 Ascend C IRLS 带状 Cholesky 分解并求解（零主机同步）。

    Args:
        normal: ``(lanes, K, K)`` fp32，仅读取下三角带内元素（``0 <= row - col < bandwidth``）。
        rhs: ``(lanes, K)`` fp32 右端向量。
        bandwidth: 带宽（含对角线，``<= 8``）。
        backend: 执行后端（``"auto"`` / ``"simt"`` / ``"vec"``），默认在 950PR 上选用 ``simt``。

    Returns:
        ``(lanes, K)`` fp32 解向量。
    """
    global CALLS
    chosen = ascend_ac.resolve_backend(backend)
    lanes, size = int(normal.shape[0]), int(normal.shape[1])
    dev = normal.device
    norm_c = normal.to(torch.float32).reshape(lanes, size, size).contiguous()
    rhs_c = rhs.to(torch.float32).reshape(lanes, size).contiguous()
    sol_out = torch.empty((lanes, size), dtype=torch.float32, device=dev)

    if lanes > 0:
        stream = torch.npu.current_stream(dev).npu_stream
        lib = _get_lib()
        if chosen == "simt":
            blocks = max(1, min((lanes + 3) // 4, MAX_BLOCKS))
            fn = lib.call_cannrobo_seed_banded_simt_w4_ac
        else:
            tile = 8 if lanes <= 512 else 32
            blocks = max(1, min((lanes + tile - 1) // tile, MAX_BLOCKS))
            fn = (
                lib.call_cannrobo_seed_banded_vec32_ac
                if tile == 32
                else lib.call_cannrobo_seed_banded_vec8_ac
            )
        fn(
            blocks,
            ctypes.c_void_p(stream),
            ctypes.c_void_p(norm_c.data_ptr()),
            ctypes.c_void_p(rhs_c.data_ptr()),
            ctypes.c_void_p(sol_out.data_ptr()),
            lanes,
            size,
            int(bandwidth),
        )
        CALLS += 1
        STATS["seed_launches"] += 1
        STATS["lanes"] += lanes

    return sol_out


__all__ = [
    "CALLS",
    "MAX_BLOCKS",
    "SEED_MAX_BW",
    "SEED_MAX_K",
    "STATS",
    "TIMEOPT_BAND",
    "TIMEOPT_CONTROLS",
    "seed_fitter_banded_cholesky_solve",
    "supports_seed_shape",
    "timeopt_banded_factor_solve",
]
