# SPDX-License-Identifier: Apache-2.0
"""时间最优 B 样条种子拟合（IRLS）。Phase 2。

签名与上游 ``curobo._src.curobolib.backends.cuda_core_backend.trajectory_seed_fitter``
一致，算法对应 ``kernels/trajectory/seed_fitter/seed_fitter_kernel.cuh``。
所有输出都原地写进传入的 buffer，返回值为 ``None``。

上游 ``BSplineTimeOptimalSeedFitter._fit_fixed_shape`` 对这 6 个 kernel 的编排：

1. ``launch_resample_dense_kernel``：把稠密目标路径 ``target_path`` 按弧长重采样到
   ``arc_target``（采样参数 ``arc_progress`` 是 [0,1] 上的进度）。
2. 用全零控制点跑一次 B 样条前向（``trajectory.launch_bspline_interpolation_forward_kernel``），
   得到只由起止边界状态决定的 ``boundary_position/velocity/acceleration/jerk``。
3. ``launch_initialize_fit_kernel``：用预先算好的最小二乘拟合矩阵 ``fit_matrix`` 与边界
   系数，把 ``arc_target`` 投影成初始 ``knots``（最后一个 knot 固定为 goal），同时写出固定
   不变的位置残差 ``position_residual = arc_target - boundary_position``。
4. 把初始 knots 作为 ``current_knots`` 跑前向得到 ``current_velocity/acceleration/jerk``，再用
   ``launch_required_dt_kernel`` 算出每个 seed 满足速度/加速度/加加速度限制所需的最小
   时间步 ``current_dt``。
5. 每一轮 IRLS：
   - ``launch_derivative_scale_kernel``：由当前速度/加速度算 p=6 代理问题的 IRLS 权重，
     再把导数项法方程的迹归一到路径项法方程的迹上，得到每个 seed 的 ``derivative_scale``；
   - ``launch_solve_irls_kernel``：对每个 (seed, joint) 组装带状法方程
     ``path_normal + derivative_scale * (导数项) + 正则``，Cholesky 求解得到
     ``candidate_knots``（带状矩阵按稠密一次分解，见 :func:`_cholesky_solve`）；
   - 用 ``candidate_knots`` 跑前向、``launch_required_dt_kernel`` 得 ``candidate_dt``；
   - ``launch_accept_candidate_kernel``：仅当 ``candidate_dt < current_dt`` 时，把候选
     knots/速度/加速度/加加速度/dt 覆盖到 current 系列 buffer。
6. 循环结束后 ``current_knots`` 即拟合结果，``current_dt`` 即最终所需 dt。

分派：npu 上 :func:`launch_solve_irls_kernel`（带状 Cholesky，6 个 kernel 里派发最多的一个）
走 :mod:`cannrobo.pypto.seed_fitter_irls` 的 PyPTO-Pro kernel——一次启动，每个
``(seed, joint)`` 一个线程，**按上游同样的带状消元顺序**算，所以比本模块的稠密
``cholesky_solve`` 更接近 golden（实测 0.008 对 0.020 倍容差），耗时 4.6–7.4×。
失败直接抛错不静默回退；:data:`USE_PYPTO` 或 ``CANNROBO_PYPTO=0`` 可关。
其余 5 个 kernel 在 npu 上还是 torch 路径（见 ``docs/pypto-notes.md`` §12.7）。
cpu / mps 路径一个字都没改。
"""

from __future__ import annotations

import torch

#: 3..5 阶 B 样条最多有 6 个相互重叠的自由控制点基函数，法方程只保留这一带宽。
_NORMAL_BANDWIDTH = 6

#: npu 上是否把 :func:`launch_solve_irls_kernel` 分派给 PyPTO-Pro kernel（A/B 用）。
#: 环境变量 ``CANNROBO_PYPTO=0`` 也能整体关掉（由 ``pypto.should_dispatch`` 负责）。
USE_PYPTO = True

#: 最近一次 :func:`launch_solve_irls_kernel` 走的路径：``"pypto"`` / ``"torch"``。
LAST_PATH = "torch"


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且未被关闭时走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。"""
    global LAST_PATH
    from cannrobo import pypto

    use = USE_PYPTO and pypto.should_dispatch(tensor)
    LAST_PATH = "pypto" if use else "torch"
    return use


def launch_resample_dense_kernel(
    target_path: torch.Tensor,
    arc_progress: torch.Tensor,
    arc_target: torch.Tensor,
) -> None:
    """按弧长把 ``target_path`` ``[seeds, steps, dof]`` 重采样写入 ``arc_target``。

    每条路径先算相邻点的欧氏距离并累加成弧长表，再对每个 ``arc_progress[k] * 总长``
    二分找到所在线段做线性插值。总长或所在线段长度小于 1e-8 时插值系数取 0
    （即落在线段起点）。
    """
    seeds, steps, dof = target_path.shape
    delta = target_path[:, 1:, :] - target_path[:, :-1, :]
    lengths = torch.sqrt((delta * delta).sum(dim=-1))  # [seeds, steps-1]
    cumulative = torch.zeros(
        (seeds, steps), dtype=target_path.dtype, device=target_path.device
    )
    cumulative[:, 1:] = torch.cumsum(lengths, dim=1)
    total_length = cumulative[:, -1]  # [seeds]

    query = arc_progress.reshape(1, steps) * total_length.reshape(seeds, 1)  # [seeds, steps]
    # 二分：最小的 low∈[0, steps-2] 使 query <= cumulative[low+1]，找不到取 steps-2。
    segment = torch.searchsorted(cumulative[:, 1 : steps - 1].contiguous(), query.contiguous())
    segment = segment.clamp_(max=steps - 2)

    selected_start = torch.gather(cumulative, 1, segment)
    selected_length = torch.gather(lengths, 1, segment)
    valid = (total_length.reshape(seeds, 1) > 1.0e-8) & (selected_length > 1.0e-8)
    safe_length = torch.where(valid, selected_length, torch.ones_like(selected_length))
    alpha = ((query - selected_start) / safe_length).clamp_(0.0, 1.0)
    alpha = torch.where(valid, alpha, torch.zeros_like(alpha))

    index = segment.unsqueeze(-1).expand(seeds, steps, dof)
    start = torch.gather(target_path, 1, index)
    end = torch.gather(target_path, 1, index + 1)
    arc_target.copy_(start + alpha.unsqueeze(-1) * (end - start))


def launch_initialize_fit_kernel(
    arc_target: torch.Tensor,
    boundary_position: torch.Tensor,
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    start_acceleration: torch.Tensor,
    start_jerk: torch.Tensor,
    goal_position: torch.Tensor,
    fit_matrix: torch.Tensor,
    start_position_coefficient: torch.Tensor,
    start_velocity_coefficient: torch.Tensor,
    start_acceleration_coefficient: torch.Tensor,
    start_jerk_coefficient: torch.Tensor,
    goal_position_coefficient: torch.Tensor,
    position_residual: torch.Tensor,
    knots: torch.Tensor,
) -> None:
    """初始化拟合 knots 与固定的位置残差（原地写入）。

    前 ``knot_count - 1`` 个自由 knot 为边界状态的线性组合加上 ``fit_matrix``
    ``[free_knots, steps]`` 对 ``arc_target`` 的投影；最后一个 knot 直接取 goal。
    ``position_residual = arc_target - boundary_position``。
    """
    seeds, _, dof = arc_target.shape
    knot_count = knots.shape[1]
    free_knots = knot_count - 1

    def _boundary(coefficient: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return coefficient[:free_knots].reshape(1, free_knots, 1) * state.reshape(seeds, 1, dof)

    value = _boundary(start_position_coefficient, start_position)
    value = value + _boundary(start_velocity_coefficient, start_velocity)
    value = value + _boundary(start_acceleration_coefficient, start_acceleration)
    value = value + _boundary(start_jerk_coefficient, start_jerk)
    value = value + _boundary(goal_position_coefficient, goal_position)
    value = value + torch.einsum("ks,bsd->bkd", fit_matrix[:free_knots], arc_target)

    knots[:, :free_knots, :] = value
    knots[:, free_knots:, :] = goal_position.reshape(seeds, 1, dof)
    position_residual.copy_(arc_target - boundary_position)


def launch_required_dt_kernel(
    velocity: torch.Tensor,
    acceleration: torch.Tensor,
    jerk: torch.Tensor,
    max_velocity: torch.Tensor,
    max_acceleration: torch.Tensor,
    max_jerk: torch.Tensor,
    trajectory_dt: float,
    dt_epsilon: float,
    required_dt: torch.Tensor,
) -> None:
    """把各阶导数与限幅之比归约成每个 seed 的所需时间步。

    ``scale = max(max|v|/v_max, sqrt(max|a|/a_max), cbrt(max|j|/j_max))``，
    ``required_dt = scale * trajectory_dt * (1 + dt_epsilon)``。
    """
    seeds = velocity.shape[0]
    dof = velocity.shape[-1]
    velocity_score = (velocity.abs() / max_velocity.reshape(1, 1, dof)).reshape(seeds, -1).amax(1)
    acceleration_score = (
        (acceleration.abs() / max_acceleration.reshape(1, 1, dof)).reshape(seeds, -1).amax(1)
    )
    jerk_score = (jerk.abs() / max_jerk.reshape(1, 1, dof)).reshape(seeds, -1).amax(1)
    scale = torch.maximum(
        velocity_score,
        torch.maximum(torch.sqrt(acceleration_score), torch.pow(jerk_score, 1.0 / 3.0)),
    )
    required_dt.copy_(scale * (float(trajectory_dt) * (1.0 + float(dt_epsilon))))


def _irls_weights(
    current_velocity: torch.Tensor,
    current_acceleration: torch.Tensor,
    max_velocity: torch.Tensor,
    max_acceleration: torch.Tensor,
    max_jerk: torch.Tensor,
    irls_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """p=6 IRLS 代理问题的逐点权重。

    返回 ``(velocity_weight, acceleration_weight, inverse_jerk_squared)``，前两个形状
    ``[seeds, steps, dof]``，最后一个 ``[dof]``。
    """
    dof = max_velocity.shape[0]
    max_velocity = max_velocity.reshape(1, 1, dof)
    max_acceleration = max_acceleration.reshape(1, 1, dof)
    inverse_velocity_squared = 1.0 / (max_velocity * max_velocity)
    inverse_acceleration_squared = 1.0 / (max_acceleration * max_acceleration)
    inverse_jerk_squared = 1.0 / (max_jerk * max_jerk)
    velocity_ratio = (current_velocity.abs() / max_velocity).clamp(min=irls_epsilon)
    acceleration_ratio = (current_acceleration.abs() / max_acceleration).clamp(min=irls_epsilon)
    velocity_ratio_squared = velocity_ratio * velocity_ratio
    velocity_weight = (
        3.0 * velocity_ratio_squared * velocity_ratio_squared * inverse_velocity_squared
    )
    acceleration_weight = 1.5 * acceleration_ratio * inverse_acceleration_squared
    return velocity_weight, acceleration_weight, inverse_jerk_squared


def launch_derivative_scale_kernel(
    current_velocity: torch.Tensor,
    current_acceleration: torch.Tensor,
    max_velocity: torch.Tensor,
    max_acceleration: torch.Tensor,
    max_jerk: torch.Tensor,
    basis_velocity: torch.Tensor,
    basis_acceleration: torch.Tensor,
    basis_jerk: torch.Tensor,
    interpolation_steps: int,
    path_normal_trace: float,
    timing_regularization: float,
    irls_epsilon: float,
    velocity_trace_workspace: torch.Tensor,
    acceleration_trace_workspace: torch.Tensor,
    jerk_trace_workspace: torch.Tensor,
    derivative_scale: torch.Tensor,
) -> None:
    """计算每条路径的导数目标缩放系数，写入 ``derivative_scale`` ``[seeds]``。

    对每个时间步只累加 ``[span - 6, span)`` 范围内自由控制点基函数的平方
    （``span = step // interpolation_steps``），乘上 IRLS 权重得到导数项法方程的
    对角迹；``derivative_scale = timing_regularization * path_normal_trace / max(trace/dof, 1e-12)``。
    三个 ``*_trace_workspace`` 分别写入速度/加速度/加加速度项的逐点贡献。
    """
    seeds, steps, dof = current_velocity.shape
    free_knots = basis_velocity.shape[1]
    device = current_velocity.device

    step_index = torch.arange(steps, device=device)
    knot_index = torch.arange(free_knots, device=device)
    span = torch.div(step_index, interpolation_steps, rounding_mode="floor").reshape(steps, 1)
    knot_mask = (knot_index.reshape(1, free_knots) >= span - _NORMAL_BANDWIDTH) & (
        knot_index.reshape(1, free_knots) < span
    )
    knot_mask = knot_mask.to(basis_velocity.dtype)

    def _basis_squared(basis: torch.Tensor) -> torch.Tensor:
        return (basis * basis * knot_mask).sum(dim=1).reshape(1, steps, 1)

    velocity_weight, acceleration_weight, inverse_jerk_squared = _irls_weights(
        current_velocity, current_acceleration, max_velocity, max_acceleration, max_jerk,
        irls_epsilon,
    )
    velocity_trace_workspace.copy_(velocity_weight * _basis_squared(basis_velocity))
    acceleration_trace_workspace.copy_(acceleration_weight * _basis_squared(basis_acceleration))
    jerk_trace_workspace.copy_(
        inverse_jerk_squared.reshape(1, 1, dof) * _basis_squared(basis_jerk)
    )
    trace = (
        velocity_trace_workspace.reshape(seeds, -1).sum(1)
        + acceleration_trace_workspace.reshape(seeds, -1).sum(1)
        + jerk_trace_workspace.reshape(seeds, -1).sum(1)
    ) / float(dof)
    derivative_scale.copy_(
        float(timing_regularization) * float(path_normal_trace) / trace.clamp(min=1.0e-12)
    )


def _banded_cholesky_solve(
    normal: torch.Tensor, rhs: torch.Tensor, bandwidth: int
) -> torch.Tensor:
    """按 kernel 里相同的顺序做带状 Cholesky 分解并求解。

    Args:
        normal: ``[lanes, K, K]``，只用下三角带内（``0 <= row - col < bandwidth``）的元素。
        rhs: ``[lanes, K]``。
        bandwidth: 带宽（含对角线）。

    Returns:
        ``[lanes, K]`` 的解。对角元用 ``sqrt(max(value, 1e-20))`` 防止负值。
    """
    size = normal.shape[1]
    factor = normal.clone()
    for column in range(size):
        value = factor[:, column, column]
        for inner in range(max(0, column - bandwidth + 1), column):
            entry = factor[:, column, inner]
            value = value - entry * entry
        factor[:, column, column] = torch.sqrt(value.clamp(min=1.0e-20))
        pivot = factor[:, column, column]
        for row in range(column + 1, min(size, column + bandwidth)):
            value = factor[:, row, column]
            for inner in range(max(0, row - bandwidth + 1), column):
                value = value - factor[:, row, inner] * factor[:, column, inner]
            factor[:, row, column] = value / pivot

    solution = rhs.clone()
    for row in range(size):
        value = solution[:, row]
        for column in range(max(0, row - bandwidth + 1), row):
            value = value - factor[:, row, column] * solution[:, column]
        solution[:, row] = value / factor[:, row, row]
    for row in range(size - 1, -1, -1):
        value = solution[:, row]
        for column in range(row + 1, min(size, row + bandwidth)):
            value = value - factor[:, column, row] * solution[:, column]
        solution[:, row] = value / factor[:, row, row]
    return solution


def _cholesky_solve(normal: torch.Tensor, rhs: torch.Tensor, bandwidth: int) -> torch.Tensor:
    """稠密 Cholesky 一次求解全部 lane，非正定时退回与 kernel 同序的带状实现。

    ``normal`` 已经是只保留下三角带的稠密 ``[lanes, K, K]``（K 为自由 knot 数，十几阶），
    ``torch.linalg.cholesky_ex`` 只读下三角，batch 维并行，再 ``cholesky_solve``——把带状实现
    按列/行逐步的两千多次派发收成个位数。

    昇腾 NPU 上在未启用 PyPTO 时走原生 CANN Ascend C 带状 Cholesky
    （:func:`cannrobo.ascend_ac.banded_cholesky.seed_fitter_banded_cholesky_solve`），
    避免 ``cholesky_ex`` CPU fallback 与 ``bool(failed)`` 主机同步阻塞 NPUGraph 捕获。

    舍入：稠密消元的顺序与带状逐步不同，解只在 ulp 级别有别。在 golden/franka_v8b 的 6 个
    ``launch_solve_irls_kernel`` 用例上实测（法方程条件数 ≤ 17，解的量级 2.5）：稠密与带状
    的解最大相差 2.1e-6；对 golden 的最大误差/容差比 cpu 0.020、mps 0.019（带状 0.022 / 0.021），
    不被后续 kernel 放大，故采用稠密路径。（连同法方程组装改成拼接后一次矩阵乘，整个
    ``launch_solve_irls_kernel`` 最终是 cpu 0.026、mps 0.019。）

    上游对角元用 ``sqrt(max(value, 1e-20))`` 在非正定时继续算；``cholesky_ex`` 在这种 lane 上
    ``info != 0``、结果无定义，所以只要有一个 lane 分解失败（或解非有限）就整批退回
    :func:`_banded_cholesky_solve`，语义与上游一致。这个判断是每次调用一次主机同步。
    """
    from cannrobo import ascend_ac

    if ascend_ac.should_dispatch(normal, rhs):
        from cannrobo.ascend_ac.banded_cholesky import (
            seed_fitter_banded_cholesky_solve,
            supports_seed_shape,
        )

        if supports_seed_shape(int(normal.shape[1]), int(bandwidth)):
            return seed_fitter_banded_cholesky_solve(normal, rhs, bandwidth)

    lower, info = torch.linalg.cholesky_ex(normal)
    solution = torch.cholesky_solve(rhs[..., None], lower)[..., 0]
    failed = (info != 0).any() | ~torch.isfinite(solution).all()
    if bool(failed):
        return _banded_cholesky_solve(normal, rhs, bandwidth)
    return solution


def launch_solve_irls_kernel(
    position_residual: torch.Tensor,
    boundary_velocity: torch.Tensor,
    boundary_acceleration: torch.Tensor,
    boundary_jerk: torch.Tensor,
    current_velocity: torch.Tensor,
    current_acceleration: torch.Tensor,
    current_knots: torch.Tensor,
    goal_position: torch.Tensor,
    max_velocity: torch.Tensor,
    max_acceleration: torch.Tensor,
    max_jerk: torch.Tensor,
    basis_position: torch.Tensor,
    basis_velocity: torch.Tensor,
    basis_acceleration: torch.Tensor,
    basis_jerk: torch.Tensor,
    path_normal: torch.Tensor,
    derivative_scale: torch.Tensor,
    interpolation_steps: int,
    regularization: float,
    trust_region_regularization: float,
    path_diagonal_scale: float,
    irls_epsilon: float,
    candidate_knots: torch.Tensor,
) -> None:
    """对每个 (seed, joint) 求解一个带状 Cholesky IRLS 系统，写入 ``candidate_knots``。

    第 ``row`` 行只累加时间步 ``[(row+1)*interpolation_steps, (row+7)*interpolation_steps)``
    的贡献。法方程下带为 ``path_normal[row, row-offset] + derivative_scale * 导数项``，
    对角加 ``(regularization + trust_region_regularization) * path_diagonal_scale``；右端为
    位置残差投影加 ``derivative_scale`` 倍的边界导数项，再加信赖域项
    ``trust_region_regularization * path_diagonal_scale * current_knots``。
    最后一个 knot 固定为 ``goal_position``。

    npu 上走 :mod:`cannrobo.pypto.seed_fitter_irls` 的 PyPTO-Pro kernel（一次启动，
    每个 ``(seed, joint)`` 一个线程做带状 Cholesky，失败直接抛错不回退；
    ``USE_PYPTO = False`` 或 ``CANNROBO_PYPTO=0`` 可关掉）。cpu / mps 路径不变。
    """
    if _use_pypto(current_velocity):
        from cannrobo.pypto import seed_fitter_irls

        seed_fitter_irls.launch(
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
        )
        return
    seeds, steps, dof = current_velocity.shape
    knot_count = current_knots.shape[1]
    free_knots = knot_count - 1
    device = current_velocity.device
    dtype = current_velocity.dtype

    step_index = torch.arange(steps, device=device).reshape(1, steps)
    row_index = torch.arange(free_knots, device=device).reshape(free_knots, 1)
    row_mask = (step_index >= (row_index + 1) * interpolation_steps) & (
        step_index < (row_index + _NORMAL_BANDWIDTH + 1) * interpolation_steps
    )
    row_mask = row_mask.to(dtype)  # [free_knots, steps]
    offset = row_index - row_index.reshape(1, free_knots)  # row - column
    band_mask = ((offset >= 0) & (offset < _NORMAL_BANDWIDTH)).to(dtype)  # [K, K]

    velocity_weight, acceleration_weight, inverse_jerk_squared = _irls_weights(
        current_velocity, current_acceleration, max_velocity, max_acceleration, max_jerk,
        irls_epsilon,
    )
    jerk_weight = inverse_jerk_squared.reshape(1, 1, dof).expand(seeds, steps, dof)

    # 行约束后的基函数：masked[row, step] = basis[step, row] * row_mask[row, step]。
    # 速度/加速度/加加速度三项沿时间维拼成 3T，一次矩阵乘完成原来三个 einsum 之和。
    masked_position = basis_position.transpose(0, 1) * row_mask
    basis_stack = torch.cat([basis_velocity, basis_acceleration, basis_jerk], dim=0)  # [3T, K]
    masked_stack = basis_stack.transpose(0, 1) * row_mask.repeat(1, 3)  # [K, 3T]
    weight_stack = torch.cat([velocity_weight, acceleration_weight, jerk_weight], dim=1)
    boundary_stack = torch.cat([boundary_velocity, boundary_acceleration, boundary_jerk], dim=1)
    weight_lanes = weight_stack.transpose(1, 2)  # [seeds, dof, 3T]

    # normal[b, d, r, c] = Σ_t masked[r, t] * weight[b, t, d] * basis[t, c]
    derivative_normal = torch.matmul(masked_stack * weight_lanes[:, :, None, :], basis_stack)
    scale = derivative_scale.reshape(seeds, 1, 1, 1)
    normal = path_normal.reshape(1, 1, free_knots, free_knots) + scale * derivative_normal
    normal = normal * band_mask
    diagonal = (float(regularization) + float(trust_region_regularization)) * float(
        path_diagonal_scale
    )
    normal = normal + diagonal * torch.eye(free_knots, dtype=dtype, device=device)

    # rhs[b, d, r] = Σ_t masked[r, t] * (...)[b, t, d]
    path_rhs = torch.matmul(position_residual.transpose(1, 2), masked_position.transpose(0, 1))
    derivative_rhs = -torch.matmul(
        (weight_stack * boundary_stack).transpose(1, 2), masked_stack.transpose(0, 1)
    )
    trust = float(trust_region_regularization) * float(path_diagonal_scale)
    rhs = (
        path_rhs
        + derivative_scale.reshape(seeds, 1, 1) * derivative_rhs
        + trust * current_knots[:, :free_knots, :].transpose(1, 2)
    )  # [seeds, dof, K]

    solution = _cholesky_solve(
        normal.reshape(seeds * dof, free_knots, free_knots),
        rhs.reshape(seeds * dof, free_knots),
        _NORMAL_BANDWIDTH,
    )
    candidate_knots[:, :free_knots, :] = solution.reshape(seeds, dof, free_knots).transpose(1, 2)
    candidate_knots[:, free_knots:, :] = goal_position.reshape(seeds, 1, dof)


def launch_accept_candidate_kernel(
    candidate_knots: torch.Tensor,
    candidate_velocity: torch.Tensor,
    candidate_acceleration: torch.Tensor,
    candidate_jerk: torch.Tensor,
    candidate_dt: torch.Tensor,
    current_knots: torch.Tensor,
    current_velocity: torch.Tensor,
    current_acceleration: torch.Tensor,
    current_jerk: torch.Tensor,
    current_dt: torch.Tensor,
) -> None:
    """只接受所需时间步更小的候选：把候选状态覆盖到 current 系列 buffer。

    与上游两个 kernel（状态拷贝 + dt 更新）的合并语义一致：判据
    ``candidate_dt < current_dt`` 以更新前的 ``current_dt`` 为准。上游拷贝 knots 时
    复用了状态线程索引，所以只拷贝前 ``min(steps * dof, knot_count * dof)`` 个元素。
    """
    seeds, steps, dof = current_velocity.shape
    knot_count = current_knots.shape[1]
    accept = candidate_dt < current_dt  # [seeds]
    state_accept = accept.reshape(seeds, 1, 1)

    current_velocity.copy_(torch.where(state_accept, candidate_velocity, current_velocity))
    current_acceleration.copy_(
        torch.where(state_accept, candidate_acceleration, current_acceleration)
    )
    current_jerk.copy_(torch.where(state_accept, candidate_jerk, current_jerk))

    copied = min(steps * dof, knot_count * dof)
    new_knots = current_knots.reshape(seeds, -1).clone()
    candidate_flat = candidate_knots.reshape(seeds, -1)
    new_knots[:, :copied] = torch.where(
        accept.reshape(seeds, 1), candidate_flat[:, :copied], new_knots[:, :copied]
    )
    current_knots.copy_(new_knots.reshape(current_knots.shape))

    current_dt.copy_(torch.where(accept, candidate_dt, current_dt))
