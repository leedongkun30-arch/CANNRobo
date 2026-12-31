# SPDX-License-Identifier: Apache-2.0
"""``fused_factor``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

消去固定控制后对 ``S H S + 1e-6 I``（``S = diag(H)^-1/2``）做带宽 3 的带状 Cholesky 分解，
再解预测步右端 ``-gradient``。

## 为什么必须 kernel 化

``torch_ref`` 这一步把带状系统展成稠密 ``(B, 32, 32)``，一次 ``torch.linalg.cholesky_ex``
加一次 ``torch.cholesky_solve`` 做完——cpu / mps 上这是最快的写法，但**昇腾上两个都是
CPU fallback**（``aten::linalg_cholesky_ex`` / ``aten::_cholesky_solve_helper`` 回落 CPU，
清单见 ``docs/pypto-notes.md`` §14.4）。NPUGraph 的捕获区不允许任何主机往返
（``107030 aclrtMemcpy``），于是 ``TrajectoryTimeOpt._timeopt`` 整条捕获不了——这是第一轮
NPUGraph 接完之后 73 个 ``GraphExecutor`` 里**唯一**剩下的那道墙。本 kernel 与
:mod:`cannrobo.pypto.timeopt_correct` 一起把它拆掉。

``cholesky_ex`` 的 ``info`` 标志没有可捕获的等价物：``torch.linalg.cholesky`` 虽然可捕获，
但非正定时**抛异常**；而"用 ``isfinite`` 代替 ``info``"实测是死路——``cholesky_ex`` 对失败
那一项返回的 ``L`` 是有限值（``info=[0,2]`` 时 ``isfinite(L[1]).all()`` 为真），无从检测。
反过来，带状分解里主元就在手上，标志是**顺带**得到的，一次额外比较都不用。

## 设计说明

**工作单元**：一个 SIMT 线程拥有一条轨迹（``items = batch``，franka pose 规划实测 4），
线程内串行走完"消元 → 缩放 → 32 个主元 → 前代 → 回代"。上游用一个 warp 的 32 个 lane
各持一个控制、靠 ``__shfl_sync`` 搬主元与消元因子；950PR 没有 lane shift 指令，跨 lane
搬数据 15–20 ns 而算术 0.3 ns（``docs/pypto-notes.md`` §4.2），所以 shuffle 一律换成
"同一线程读 GM 的另一行"。batch 只有 4 时并行度确实低，但这个 kernel 替掉的是**两次主机
往返**，不是算力。

**不用任何 scratch**：``FusedState`` 里本来就留好了分解结果（``F_FACTOR`` 的 32×4）、缩放
因子（``F_DIAGONAL_SCALE`` 的 32）和解（``F_PREDICTOR`` 的 32）的位置，所以带是**原地**
改写、解直接写进 ``F_PREDICTOR`` 当工作数组。同一线程 GM 写后读在 0.2.1 + CANN 9.1.0 上
实测可靠（§8.1），分解、前代、回代三段全都依赖这一条。

**右看（right-looking），与上游逐字一致**：第 ``pivot`` 步先把第 ``pivot`` 列那 ≤3 个待消元
行除掉主元，再做秩 1 更新。``torch_ref`` 的稠密 ``cholesky_ex`` 走的是 LAPACK 的左看消元
顺序，``seed_fitter_irls`` 那个带状分解也是左看的（Cholesky–Banachiewicz）——**别照抄过来**，
两者与这里只在 ulp 量级有别，但 golden 的容差余量不值得白扔。

**除法与秩 1 更新不会互相踩**：第 ``pivot`` 步里行 ``j`` 的消元因子落在第 ``j - pivot`` 列，
而对行 ``j`` 的秩 1 更新只碰 ``k < j - pivot`` 的列，所以"先把 ≤3 行全除完，再统一做更新"
与上游 warp 同步的语义完全相同。写成两个循环是为了让这一点一眼可查。

**非正定**：主元 ``<= 0`` 或非有限时 ``ok`` 置 0，但算术照常按 ``fmaxf(diagonal, 1e-20)``
跑完（和上游一样），调用方据此把这一步清零、把迭代标为无效。*不*抛错——上游不抛，
``cholesky_ex`` 也不抛。

**``numerical`` 走 int32 中转**：上游形参是 ``bool *``，这里用 int32 暂存再由主机
``copy_`` 成 ``torch.bool``（一次 aten 派发，约 2–3 µs，可捕获）。直接声明
``pl.Tensor[[batch], pl.DT_UINT8]`` 再喂 ``numerical.view(torch.uint8)`` 大概也行
（DT_UINT8 形参本身是支持的，见 :func:`cannrobo.pypto.timeopt.flags_to_int32`），
能省掉那一次派发；没验过，所以没用。

**``index_table`` 换 ``float(i)``**：``i - k < fixed`` 是"整数 lane 下标 vs float 计数"的
比较（上游靠 C 的隐式提升），而 ``pl.simt.cast`` 从 index 类型出发一概被拒，所以查
:func:`cannrobo.pypto.timeopt.index_table`。``i < k`` 的格子单独处理，绝不产生负下标
（SIMT 的 index 是**无符号**的，``i - k`` 会回绕，``if x < 0`` 永不成立）。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# fmaxf / isfinite 的 NaN 语义要求的 if（``pl.simt.max`` 配不上字面量、``max`` builtin
# 不可用）与解析器友好的嵌套 if 都是故意的，见模块 docstring 与
# :mod:`cannrobo.pypto.timeopt`。
# ruff: noqa: SIM102

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 一个 block 的线程数。工作单元只有 ``batch`` 个（实测 4），取 1 让每条轨迹独占一个
#: Vector 核：``workers = min(block_budget, batch)``。
THREADS = 1


def _build(threads, batch):
    """造一个 fused_factor kernel。

    Args:
        threads: 一个 block 的线程数。
        batch: 轨迹数。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    controls = timeopt.CONTROLS
    band = timeopt.BAND
    f_fixed = timeopt.F_FIXED_CONTROLS
    f_valid = timeopt.F_ITERATION_VALID
    f_numerical = timeopt.F_NUMERICAL_OK
    f_gradient = timeopt.F_GRADIENT
    f_scale = timeopt.F_DIAGONAL_SCALE
    f_solution = timeopt.F_PREDICTOR
    f_factor = timeopt.F_FACTOR
    size = timeopt.F_SIZE

    @pl.simt.function
    def reciprocal(value):
        """``1 / fmaxf(value, 1e-20)``；``value`` 是 NaN 时取 ``1e-20``（C 的 fmaxf 语义）。"""
        den = 1e-20
        if value >= 1e-20:
            den = value
        return 1.0 / den

    @pl.simt.function(max_threads=threads)
    def body(state, index_f, flag):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for b in pl.range(start, batch, stride):
            fixed = state[b, f_fixed]

            # --- 消去固定控制（行与列都消）---------------------------------------
            # 上游：band[k] = lane - k < fixed ? float(k == 0) : st[F_FACTOR + lane*4 + k]
            for i in pl.range(0, controls):
                for k in pl.range(0, band):
                    value = 0.0
                    if i >= k:
                        # i - k 这里保证非负，才敢查表（index 是无符号的）。
                        if index_f[i - k] < fixed:
                            if k == 0:
                                value = 1.0
                        else:
                            value = state[b, f_factor + i * band + k]
                    state[b, f_factor + i * band + k] = value

            # --- 缩放因子 S = diag(H)^-1/2 ----------------------------------------
            for i in pl.range(0, controls):
                diagonal = state[b, f_factor + i * band]
                safe = 1e-20
                if diagonal >= 1e-20:
                    safe = diagonal
                state[b, f_scale + i] = pl.simt.rsqrt(safe)

            # --- S H S，再加 1e-6 I ------------------------------------------------
            for i in pl.range(0, controls):
                own = state[b, f_scale + i]
                for k in pl.range(0, band):
                    value = 0.0
                    if i >= k:
                        other = state[b, f_scale + i - k]
                        value = (state[b, f_factor + i * band + k] * own) * other
                    state[b, f_factor + i * band + k] = value
            for i in pl.range(0, controls):
                state[b, f_factor + i * band] = state[b, f_factor + i * band] + 1e-6

            # --- 带状 Cholesky：32 个主元，右看 -----------------------------------
            ok = 1.0
            for pivot in pl.range(0, controls):
                diagonal = state[b, f_factor + pivot * band]
                good = 0.0
                if diagonal > 0.0:
                    if pl.simt.isfinite(diagonal):
                        good = 1.0
                ok = ok * good
                safe = 1e-20
                if diagonal >= 1e-20:
                    safe = diagonal
                inverse_root = pl.simt.rsqrt(safe)
                state[b, f_factor + pivot * band] = safe * inverse_root
                # 先把第 pivot 列的 ≤3 个待消元行除掉主元……
                for offset in pl.range(1, band):
                    row = pivot + offset
                    if row < controls:
                        factor = state[b, f_factor + row * band + offset] * inverse_root
                        state[b, f_factor + row * band + offset] = factor
                # ……再统一做秩 1 更新。行 row 的因子在第 offset 列，更新只碰 k < offset，
                # 所以两段拆开与上游 warp 同步等价（见模块 docstring）。
                for offset in pl.range(1, band):
                    row = pivot + offset
                    if row < controls:
                        factor = state[b, f_factor + row * band + offset]
                        for k in pl.range(0, band):
                            if k < offset:
                                # row - k > pivot 由 k < offset 保证；下标全程非负。
                                other = state[b, f_factor + (row - k) * band + offset - k]
                                state[b, f_factor + row * band + k] = (
                                    state[b, f_factor + row * band + k] - factor * other
                                )

            # --- 预测步右端：rhs = lane < fixed ? 0 : -gradient -------------------
            for i in pl.range(0, controls):
                value = 0.0
                if index_f[i] >= fixed:
                    value = -state[b, f_gradient + i]
                state[b, f_solution + i] = value

            # --- 前代：y_i = (rhs_i*S_i)*inv_i + Σ_{k=1..3} (-L[i,i-k]*inv_i) y_{i-k}
            for i in pl.range(0, controls):
                inverse = reciprocal(state[b, f_factor + i * band])
                total = (state[b, f_solution + i] * state[b, f_scale + i]) * inverse
                for k in pl.range(1, band):
                    if i >= k:
                        coefficient = -state[b, f_factor + i * band + k] * inverse
                        total = pl.simt.fma(coefficient, state[b, f_solution + i - k], total)
                state[b, f_solution + i] = total

            # --- 回代：z_i = y_i*inv_i + Σ_{k=1..3} (-L[i+k,i]*inv_i) z_{i+k} -----
            for reverse in pl.range(0, controls):
                i = controls - 1 - reverse
                inverse = reciprocal(state[b, f_factor + i * band])
                total = state[b, f_solution + i] * inverse
                for k in pl.range(1, band):
                    upper = i + k
                    if upper < controls:
                        coefficient = -state[b, f_factor + upper * band + k] * inverse
                        total = pl.simt.fma(coefficient, state[b, f_solution + upper], total)
                state[b, f_solution + i] = total

            # --- x = S z，并要求解全部有限 ----------------------------------------
            for i in pl.range(0, controls):
                value = state[b, f_solution + i] * state[b, f_scale + i]
                state[b, f_solution + i] = value
                good = 0.0
                if pl.simt.isfinite(value):
                    good = 1.0
                ok = ok * good

            # --- 发布：无效就清零这一步，并把标志乘进 NUMERICAL_OK ----------------
            valid = state[b, f_valid] * ok
            if valid == 0.0:
                for i in pl.range(0, controls):
                    state[b, f_solution + i] = 0.0
            state[b, f_valid] = valid
            numerical_ok = state[b, f_numerical] * valid
            state[b, f_numerical] = numerical_ok
            good = 0.0
            if numerical_ok != 0.0:
                good = 1.0
            flag[b] = pl.simt.cast(good, int32)

    @pl.jit(name=f"curobo_timeopt_factor_{_SHA}_t{threads}_b{batch}_{timeopt.shape_tag(locals())}")
    def kernel(
        state: pl.Tensor[[batch, size], fp32],
        index_f: pl.Tensor[[controls], fp32],
        flag: pl.Tensor[[batch], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(state, index_f, flag))

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
FACTOR_SOURCE_SHA = "2c1a392b74f1089b"

pypto.register("timeopt_factor", _build, FACTOR_SOURCE_SHA)
pypto.assert_fresh("timeopt_factor")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(state, numerical):
    """一次启动完成分解与预测步求解，原地改写 ``state`` 并刷新 ``numerical``。

    参数语义与 ``torch_ref.timeopt_solver._kernel_factor``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    batch = int(state.shape[0])
    if int(numerical.numel()) < batch:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_factor: numerical 只有 {int(numerical.numel())} 个元素，"
            f"需要 {batch}"
        )
    flag = timeopt.scratch("factor_flag", (batch,), torch.int32, state.device)
    kernel = _make_kernel(THREADS, batch)
    kernel[None, timeopt.workers(batch, THREADS)](
        timeopt.check(state, "state", batch * timeopt.F_SIZE, (batch, timeopt.F_SIZE)),
        timeopt.index_table(timeopt.CONTROLS, state.device),
        flag,
    )
    numerical.copy_(flag)


__all__ = ["FACTOR_SOURCE_SHA", "THREADS", "launch"]
