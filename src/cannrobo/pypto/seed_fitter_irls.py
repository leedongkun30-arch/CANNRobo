# SPDX-License-Identifier: Apache-2.0
"""``solve_irls_kernel``（``seed_fitter/seed_fitter_kernel.cuh``）的 PyPTO-Pro kernel（仅 npu）。

对每个 ``(seed, joint)`` 组装带状法方程（带宽 6，含对角），做带状 Cholesky 分解与前代/回代，
写出候选 knots。种子拟合的 IRLS 每轮调一次。

## 设计说明

**工作单元**：一个 SIMT 线程拥有一个 ``lane = (seed, joint)``（``items = seeds × dof``，
franka 实测 4 × 7 = 28），线程内串行走完"组装 → 分解 → 前代 → 回代"。
线程只写自己 lane 的法方程暂存与 ``candidate_knots[seed, :, joint]``，没有原子操作。

**为什么并行度放在 lane 上**：带状 Cholesky 在**带宽维**是严格串行的（第 ``column`` 个主元
依赖前 5 列），950PR 没有 lane shift 指令、跨 lane 搬数据 15–20 ns 而算术 0.3 ns，所以
并行只能来自 lane 维。上游用一个 warp 并行"同一列的 5 个待消元行"，这里改成线程内串行：
每列只有 ≤5 行 × ≤5 个内积项，总共几百次运算，不值得跨 lane 协作。

**``normal`` / ``rhs`` 放 GM**：SIMT 没有 shared memory、也没有线程局部数组，
``15×6 + 15`` 个 float 塞不进寄存器，只能走 GM 暂存（按 ``(lanes, ...)`` 分行，
线程之间不重叠）。**同一线程内 GM 写后读**在 0.2.1 + CANN 9.1.0 上实测可靠，
分解是原地改写、回代还要读刚写出的 ``candidate_knots``，都依赖这一条。

**下标**：SIMT 的 index 是无符号的，``max(0, column - 5)`` 这种写法会回绕
（``if x < 0`` 永不成立），所以一律写成"先判再减"。``row - offset`` / ``row2 - inner``
等都由循环边界保证非负。

**数值**：fp32，乘加链按上游逐项写（CCE 无条件收缩成 fma，与 nvcc ``--fmad=true`` 一致）。
对角元用 ``sqrt(max(value, 1e-20))``，和上游一样在非正定时继续算而不是报错。

⚠️ 不能加 ``from __future__ import annotations``（见 :mod:`cannrobo.pypto.timeopt`）。
"""

# NaN 语义要求的 if（``min``/``max`` builtins 在 DSL 里不可用）与解析器友好的嵌套 if
# 都是故意的，见模块 docstring。
# ruff: noqa: PLR1730

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import timeopt

#: 法方程带宽（含对角线），与上游 ``NORMAL_BANDWIDTH`` 一致：3..5 阶 B 样条最多 6 个
#: 相互重叠的自由控制点基函数。
BANDWIDTH = 6

#: 一个 block 的线程数。工作单元只有 ``seeds × dof``（实测 28），所以取 1：每个 lane 独占
#: 一个 Vector 核，``workers = min(56, lanes)``。
THREADS = 1


def _build(
    threads,
    seeds,
    steps,
    dof,
    knot_count,
    interpolation_steps,
    diagonal,
    trust,
    irls_epsilon,
):
    """造一个 solve_irls kernel；所有参数都是编译期常量。

    Args:
        threads: 一个 block 的线程数。
        seeds: 种子数。
        steps: 插值时间步数。
        dof: 关节数。
        knot_count: 控制点数（自由控制点是 ``knot_count - 1``，最后一个固定为 goal）。
        interpolation_steps: 每段的插值步数，决定每行覆盖的时间步区间。
        diagonal: ``(regularization + trust_region_regularization) * path_diagonal_scale``，
            已按 fp32 逐步舍入。
        trust: ``trust_region_regularization * path_diagonal_scale``，同上。
        irls_epsilon: IRLS 比值的下限。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    free_knots = knot_count - 1
    lanes = seeds * dof
    band = free_knots * BANDWIDTH

    @pl.simt.function
    def ratio_at(value, limit, eps):
        """``fmaxf(fabsf(value) / limit, eps)``；比值为 NaN 时取 ``eps``（C 的 fmaxf 语义）。"""
        out = eps
        t = pl.simt.abs(value) / limit
        if t >= eps:
            out = t
        return out

    @pl.simt.function(max_threads=threads)
    def body(
        position_residual,
        boundary_velocity,
        boundary_acceleration,
        boundary_jerk,
        current_velocity,
        current_acceleration,
        current_knots,
        goal_position,
        max_velocity,
        max_acceleration,
        max_jerk,
        basis_position,
        basis_velocity,
        basis_acceleration,
        basis_jerk,
        path_normal,
        derivative_scale,
        normal,
        rhs,
        candidate_knots,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for lane in pl.range(start, lanes, stride):
            seed = lane // dof
            joint = lane % dof
            limit_v = max_velocity[joint]
            limit_a = max_acceleration[joint]
            inv_v2 = 1.0 / (limit_v * limit_v)
            inv_a2 = 1.0 / (limit_a * limit_a)
            inv_j2 = 1.0 / (max_jerk[joint] * max_jerk[joint])
            scale = derivative_scale[seed]

            # --- 组装带状法方程与右端 ---------------------------------------------
            for row in pl.range(0, free_knots):
                d0 = 0.0
                d1 = 0.0
                d2 = 0.0
                d3 = 0.0
                d4 = 0.0
                d5 = 0.0
                path_rhs = 0.0
                derivative_rhs = 0.0
                end_step = (row + BANDWIDTH + 1) * interpolation_steps
                if end_step > steps:
                    end_step = steps
                for step in pl.range((row + 1) * interpolation_steps, end_step):
                    pb = basis_position[step, row]
                    vb = basis_velocity[step, row]
                    ab = basis_acceleration[step, row]
                    jb = basis_jerk[step, row]
                    if pb != 0.0 or vb != 0.0 or ab != 0.0 or jb != 0.0:
                        vr = ratio_at(current_velocity[seed, step, joint], limit_v, irls_epsilon)
                        ar = ratio_at(
                            current_acceleration[seed, step, joint], limit_a, irls_epsilon
                        )
                        vrs = vr * vr
                        vw = ((3.0 * vrs) * vrs) * inv_v2
                        aw = (1.5 * ar) * inv_a2
                        bv = vb * vw
                        ba = ab * aw
                        bj = jb * inv_j2
                        d0 = d0 + (
                            (bv * basis_velocity[step, row] + ba * basis_acceleration[step, row])
                            + bj * basis_jerk[step, row]
                        )
                        if row >= 1:
                            col = row - 1
                            d1 = d1 + (
                                (
                                    bv * basis_velocity[step, col]
                                    + ba * basis_acceleration[step, col]
                                )
                                + bj * basis_jerk[step, col]
                            )
                        if row >= 2:
                            col = row - 2
                            d2 = d2 + (
                                (
                                    bv * basis_velocity[step, col]
                                    + ba * basis_acceleration[step, col]
                                )
                                + bj * basis_jerk[step, col]
                            )
                        if row >= 3:
                            col = row - 3
                            d3 = d3 + (
                                (
                                    bv * basis_velocity[step, col]
                                    + ba * basis_acceleration[step, col]
                                )
                                + bj * basis_jerk[step, col]
                            )
                        if row >= 4:
                            col = row - 4
                            d4 = d4 + (
                                (
                                    bv * basis_velocity[step, col]
                                    + ba * basis_acceleration[step, col]
                                )
                                + bj * basis_jerk[step, col]
                            )
                        if row >= 5:
                            col = row - 5
                            d5 = d5 + (
                                (
                                    bv * basis_velocity[step, col]
                                    + ba * basis_acceleration[step, col]
                                )
                                + bj * basis_jerk[step, col]
                            )
                        path_rhs = path_rhs + position_residual[seed, step, joint] * pb
                        derivative_rhs = derivative_rhs - (
                            (
                                bv * boundary_velocity[seed, step, joint]
                                + ba * boundary_acceleration[seed, step, joint]
                            )
                            + bj * boundary_jerk[seed, step, joint]
                        )
                normal[lane, row * BANDWIDTH] = (
                    path_normal[row, row] + scale * d0
                ) + diagonal
                if row >= 1:
                    normal[lane, row * BANDWIDTH + 1] = path_normal[row, row - 1] + scale * d1
                if row >= 2:
                    normal[lane, row * BANDWIDTH + 2] = path_normal[row, row - 2] + scale * d2
                if row >= 3:
                    normal[lane, row * BANDWIDTH + 3] = path_normal[row, row - 3] + scale * d3
                if row >= 4:
                    normal[lane, row * BANDWIDTH + 4] = path_normal[row, row - 4] + scale * d4
                if row >= 5:
                    normal[lane, row * BANDWIDTH + 5] = path_normal[row, row - 5] + scale * d5
                rhs[lane, row] = pl.simt.fma(
                    trust,
                    current_knots[seed, row, joint],
                    pl.simt.fma(scale, derivative_rhs, path_rhs),
                )

            # --- 带状 Cholesky（原地改写 normal） ---------------------------------
            for column in pl.range(0, free_knots):
                value = normal[lane, column * BANDWIDTH]
                low = 0
                if column > BANDWIDTH - 1:
                    low = column - (BANDWIDTH - 1)
                for inner in pl.range(low, column):
                    entry = normal[lane, column * BANDWIDTH + column - inner]
                    value = value - entry * entry
                clipped = 1e-20
                if value >= 1e-20:
                    clipped = value
                normal[lane, column * BANDWIDTH] = pl.simt.sqrt(clipped)
                pivot = normal[lane, column * BANDWIDTH]
                high = column + BANDWIDTH
                if high > free_knots:
                    high = free_knots
                for row2 in pl.range(column + 1, high):
                    value = normal[lane, row2 * BANDWIDTH + row2 - column]
                    low2 = 0
                    if row2 > BANDWIDTH - 1:
                        low2 = row2 - (BANDWIDTH - 1)
                    for inner in pl.range(low2, column):
                        value = value - normal[lane, row2 * BANDWIDTH + row2 - inner] * normal[
                            lane, column * BANDWIDTH + column - inner
                        ]
                    normal[lane, row2 * BANDWIDTH + row2 - column] = value / pivot

            # --- 前代（原地改写 rhs） ---------------------------------------------
            for row in pl.range(0, free_knots):
                value = rhs[lane, row]
                low = 0
                if row > BANDWIDTH - 1:
                    low = row - (BANDWIDTH - 1)
                for col in pl.range(low, row):
                    value = value - normal[lane, row * BANDWIDTH + row - col] * rhs[lane, col]
                rhs[lane, row] = value / normal[lane, row * BANDWIDTH]

            # --- 回代：写进 candidate_knots，并读回刚写的列（同线程 GM 写后读） -----
            for reverse in pl.range(0, free_knots):
                row = free_knots - 1 - reverse
                value = rhs[lane, row]
                high = row + BANDWIDTH
                if high > free_knots:
                    high = free_knots
                for col in pl.range(row + 1, high):
                    value = (
                        value
                        - normal[lane, col * BANDWIDTH + col - row]
                        * candidate_knots[seed, col, joint]
                    )
                candidate_knots[seed, row, joint] = value / normal[lane, row * BANDWIDTH]
            candidate_knots[seed, free_knots, joint] = goal_position[seed, joint]

    @pl.jit(
        name=f"curobo_seed_fitter_irls_{_SHA}_t{threads}_s{seeds}n{steps}d{dof}k{knot_count}"
        f"_{timeopt.shape_tag(locals())}"
    )
    def kernel(
        position_residual: pl.Tensor[[seeds, steps, dof], fp32],
        boundary_velocity: pl.Tensor[[seeds, steps, dof], fp32],
        boundary_acceleration: pl.Tensor[[seeds, steps, dof], fp32],
        boundary_jerk: pl.Tensor[[seeds, steps, dof], fp32],
        current_velocity: pl.Tensor[[seeds, steps, dof], fp32],
        current_acceleration: pl.Tensor[[seeds, steps, dof], fp32],
        current_knots: pl.Tensor[[seeds, knot_count, dof], fp32],
        goal_position: pl.Tensor[[seeds, dof], fp32],
        max_velocity: pl.Tensor[[dof], fp32],
        max_acceleration: pl.Tensor[[dof], fp32],
        max_jerk: pl.Tensor[[dof], fp32],
        basis_position: pl.Tensor[[steps, free_knots], fp32],
        basis_velocity: pl.Tensor[[steps, free_knots], fp32],
        basis_acceleration: pl.Tensor[[steps, free_knots], fp32],
        basis_jerk: pl.Tensor[[steps, free_knots], fp32],
        path_normal: pl.Tensor[[free_knots, free_knots], fp32],
        derivative_scale: pl.Tensor[[seeds], fp32],
        normal: pl.Tensor[[lanes, band], fp32],
        rhs: pl.Tensor[[lanes, free_knots], fp32],
        candidate_knots: pl.Tensor[[seeds, knot_count, dof], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    position_residual,
                    boundary_velocity,
                    boundary_acceleration,
                    boundary_jerk,
                    current_velocity,
                    current_acceleration,
                    current_knots,
                    goal_position,
                    max_velocity,
                    max_acceleration,
                    max_jerk,
                    basis_position,
                    basis_velocity,
                    basis_acceleration,
                    basis_jerk,
                    path_normal,
                    derivative_scale,
                    normal,
                    rhs,
                    candidate_knots,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希（进 kernel 名）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
IRLS_SOURCE_SHA = "75845afac4e5b83d"

pypto.register("seed_fitter_irls", _build, IRLS_SOURCE_SHA)
pypto.assert_fresh("seed_fitter_irls")

_make_kernel = lru_cache(maxsize=8)(_build)


def launch(
    position_residual,
    boundary_velocity,
    boundary_acceleration,
    boundary_jerk,
    current_velocity,
    current_acceleration,
    current_knots,
    goal_position,
    max_velocity,
    max_acceleration,
    max_jerk,
    basis_position,
    basis_velocity,
    basis_acceleration,
    basis_jerk,
    path_normal,
    derivative_scale,
    interpolation_steps,
    regularization,
    trust_region_regularization,
    path_diagonal_scale,
    irls_epsilon,
    candidate_knots,
):
    """一次启动解完全部 ``(seed, joint)`` 的带状 IRLS 系统，原地写 ``candidate_knots``。

    参数语义与
    :func:`cannrobo.backends.torch_ref.trajectory_seed_fitter.launch_solve_irls_kernel` 一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 形状要求。
    """
    timeopt.require_available()
    seeds, steps, dof = (int(v) for v in current_velocity.shape)
    knot_count = int(current_knots.shape[1])
    free_knots = knot_count - 1
    if int(basis_position.shape[1]) != free_knots:
        raise RuntimeError(
            f"cannrobo.pypto.seed_fitter_irls: basis 的列数 {int(basis_position.shape[1])} "
            f"与自由控制点数 {free_knots} 不符"
        )
    # (reg + trust) * path_diagonal_scale 与 trust * path_diagonal_scale 都按 fp32 逐步舍入，
    # 和 kernel 里用 fp32 现算的结果一致（python 的 double 中间值会差最后一位）。
    diagonal = timeopt.f32(
        timeopt.f32(float(regularization) + float(trust_region_regularization))
        * float(path_diagonal_scale)
    )
    trust = timeopt.f32(float(trust_region_regularization) * float(path_diagonal_scale))
    device = current_velocity.device
    lanes = seeds * dof
    kernel = _make_kernel(
        THREADS,
        seeds,
        steps,
        dof,
        knot_count,
        int(interpolation_steps),
        diagonal,
        trust,
        timeopt.f32(float(irls_epsilon)),
    )
    state = (seeds, steps, dof)
    numel = seeds * steps * dof
    kernel[None, timeopt.workers(lanes, THREADS)](
        timeopt.check(position_residual, "position_residual", numel, state),
        timeopt.check(boundary_velocity, "boundary_velocity", numel, state),
        timeopt.check(boundary_acceleration, "boundary_acceleration", numel, state),
        timeopt.check(boundary_jerk, "boundary_jerk", numel, state),
        timeopt.check(current_velocity, "current_velocity", numel, state),
        timeopt.check(current_acceleration, "current_acceleration", numel, state),
        timeopt.check(
            current_knots, "current_knots", seeds * knot_count * dof, (seeds, knot_count, dof)
        ),
        timeopt.check(goal_position, "goal_position", seeds * dof, (seeds, dof)),
        timeopt.check(max_velocity, "max_velocity", dof, (dof,)),
        timeopt.check(max_acceleration, "max_acceleration", dof, (dof,)),
        timeopt.check(max_jerk, "max_jerk", dof, (dof,)),
        timeopt.check(basis_position, "basis_position", steps * free_knots, (steps, free_knots)),
        timeopt.check(basis_velocity, "basis_velocity", steps * free_knots, (steps, free_knots)),
        timeopt.check(
            basis_acceleration, "basis_acceleration", steps * free_knots, (steps, free_knots)
        ),
        timeopt.check(basis_jerk, "basis_jerk", steps * free_knots, (steps, free_knots)),
        timeopt.check(path_normal, "path_normal", free_knots * free_knots, (free_knots, free_knots)),
        timeopt.check(derivative_scale, "derivative_scale", seeds, (seeds,)),
        timeopt.scratch("irls_normal", (lanes, free_knots * BANDWIDTH), torch.float32, device),
        timeopt.scratch("irls_rhs", (lanes, free_knots), torch.float32, device),
        timeopt.check(
            candidate_knots,
            "candidate_knots",
            seeds * knot_count * dof,
            (seeds, knot_count, dof),
        ),
    )
    timeopt.STATS["seed_fitter_irls"] += 1


__all__ = ["BANDWIDTH", "IRLS_SOURCE_SHA", "THREADS", "launch"]
