# SPDX-License-Identifier: Apache-2.0
"""``fused_correct``（``timeopt_solver_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

组合校正右端 ``-gradient + affine - centering * centering_rhs``，复用预测步留下的带状因子
求校正方向。

## 为什么必须 kernel 化

和 :mod:`cannrobo.pypto.timeopt_factor` 是同一个理由：``torch_ref`` 这一步用
``torch.cholesky_solve``，在昇腾上是 CPU fallback（``aten::_cholesky_solve_helper``），
NPUGraph 捕获区不接受主机往返。``factor`` 那边换成带状分解之后，如果这边还留着
``cholesky_solve``，``TrajectoryTimeOpt._timeopt`` 照样捕获不了——两个 kernel 必须一起上。

（``torch_ref`` 侧的 ``cholesky_solve`` 也换掉了，换法是 ``cholesky`` + 两次
``solve_triangular``，在 cpu / mps 上逐位相同，见
:func:`cannrobo.backends.torch_ref.timeopt_solver._solve_dense_cholesky`。所以即使
``CANNROBO_PYPTO=0``，这一步也不再是捕获阻塞点；``timeopt_solver.py`` 里剩下的阻塞点
只有 ``factor`` 的 ``cholesky_ex``。``trajectory_seed_fitter.py`` 另有一处 ``cholesky_ex``，
但 npu 上那条路由 :mod:`cannrobo.pypto.seed_fitter_irls` 接走，执行不到。）

## 设计说明

**工作单元**：一个 SIMT 线程拥有一条轨迹（``items = batch``），线程内串行走完"组合右端 →
前代 → 回代"。理由与 ``timeopt_factor`` 相同（950PR 没有 lane shift 指令）。

**不用任何 scratch**：右端直接写进 ``F_CORRECTOR`` 的 32 个格子当工作数组，前代、回代都
原地改写。同一线程 GM 写后读实测可靠（``docs/pypto-notes.md`` §8.1）。

**前代 / 回代与 ``timeopt_factor`` 里的那两段逐字相同**，但只能复制一份过来：PyPTO 的 lint
规则 PL02 要求一个入口文件只许一个 ``@pl.jit``，而裸 ``@pl.simt.function`` helper 只能返回
**一个**标量，这里要出"解 + 是否有限"两样；放到公共模块里当共享 helper 则会让
``pypto.source_sha`` 覆盖不到它（构建缓存按 kernel 名做 key，改了共享体而 ``_build`` 的哈希
没动，就会静默复用旧二进制——正是 ``pypto.assert_fresh`` 要防的那件事）。本组算子对
网格 SDF 做过同样的取舍，见 ``docs/pypto-notes.md`` §11.2。**改动其中一份时必须同步另一份。**

**求解顺序与上游不同，这是已知的 ulp 级差异**：上游 ``scan_banded_recurrence`` 用倍增仿射
扫描（5 轮把前缀翻倍），这里是朴素串行回代。上游自己的注释就写了"composition changes FP32
rounding relative to sequential substitution"，所以两者本来就不逐位相同；串行版与
``torch_ref`` 的稠密 ``cholesky_solve`` 也只在 ulp 量级有别。实测余量见
``docs/pypto-notes.md`` §15。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# fmaxf / isfinite 的 NaN 语义要求的 if 是故意的，见模块 docstring。

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 一个 block 的线程数。工作单元只有 ``batch`` 个，取 1 让每条轨迹独占一个 Vector 核。
THREADS = 1


def _build(threads, batch):
    """造一个 fused_correct kernel。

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
    f_centering = timeopt.F_CENTERING
    f_gradient = timeopt.F_GRADIENT
    f_scale = timeopt.F_DIAGONAL_SCALE
    f_solution = timeopt.F_CORRECTOR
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
    def body(terms, state, index_f, flag):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for b in pl.range(start, batch, stride):
            fixed = state[b, f_fixed]
            centering = state[b, f_centering]

            # --- 校正右端：-gradient + affine - centering * centering_rhs ---------
            for i in pl.range(0, controls):
                value = 0.0
                if index_f[i] >= fixed:
                    left = -state[b, f_gradient + i] + terms[b, 0, i]
                    value = pl.simt.fma(-centering, terms[b, 1, i], left)
                state[b, f_solution + i] = value

            # --- 前代（与 timeopt_factor 逐字相同）-------------------------------
            ok = 1.0
            for i in pl.range(0, controls):
                inverse = reciprocal(state[b, f_factor + i * band])
                total = (state[b, f_solution + i] * state[b, f_scale + i]) * inverse
                for k in pl.range(1, band):
                    if i >= k:
                        coefficient = -state[b, f_factor + i * band + k] * inverse
                        total = pl.simt.fma(coefficient, state[b, f_solution + i - k], total)
                state[b, f_solution + i] = total

            # --- 回代（与 timeopt_factor 逐字相同）-------------------------------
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

            # --- x = S z，并要求解全部有限 ---------------------------------------
            for i in pl.range(0, controls):
                value = state[b, f_solution + i] * state[b, f_scale + i]
                state[b, f_solution + i] = value
                good = 0.0
                if pl.simt.isfinite(value):
                    good = 1.0
                ok = ok * good

            # --- 发布 -------------------------------------------------------------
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

    @pl.jit(name=f"curobo_timeopt_correct_{_SHA}_t{threads}_b{batch}_{timeopt.shape_tag(locals())}")
    def kernel(
        terms: pl.Tensor[[batch, 2, controls], fp32],
        state: pl.Tensor[[batch, size], fp32],
        index_f: pl.Tensor[[controls], fp32],
        flag: pl.Tensor[[batch], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(terms, state, index_f, flag))

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
CORRECT_SOURCE_SHA = "deb9bc2ad870a56d"

pypto.register("timeopt_correct", _build, CORRECT_SOURCE_SHA)
pypto.assert_fresh("timeopt_correct")

_make_kernel = lru_cache(maxsize=4)(_build)


def launch(terms, state, numerical):
    """一次启动完成校正右端组合与求解，原地改写 ``state`` 并刷新 ``numerical``。

    参数语义与 ``torch_ref.timeopt_solver._kernel_correct``（去掉 ``grid``）一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    batch = int(state.shape[0])
    if int(numerical.numel()) < batch:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt_correct: numerical 只有 {int(numerical.numel())} 个元素，"
            f"需要 {batch}"
        )
    controls = timeopt.CONTROLS
    flag = timeopt.scratch("correct_flag", (batch,), torch.int32, state.device)
    kernel = _make_kernel(THREADS, batch)
    kernel[None, timeopt.workers(batch, THREADS)](
        timeopt.check(terms, "terms", batch * 2 * controls, (batch, 2, controls)),
        timeopt.check(state, "state", batch * timeopt.F_SIZE, (batch, timeopt.F_SIZE)),
        timeopt.index_table(controls, state.device),
        flag,
    )
    numerical.copy_(flag)


__all__ = ["CORRECT_SOURCE_SHA", "THREADS", "launch"]
