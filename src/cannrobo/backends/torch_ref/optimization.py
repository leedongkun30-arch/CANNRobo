# SPDX-License-Identifier: Apache-2.0
"""L-BFGS 与 Wolfe 线搜索。Phase 1。

这三个算子是上游最依赖 CUDA 特性的部分：重度使用 warp shuffle 做 reduction，
把 history buffer 放在 shared memory 里。``launch_lbfgs_compact_step`` 有 769 行，
是整个仓库最大的单个 kernel。

torch_ref 实现不需要关心这些，直接对 batch 维向量化即可；history 维的循环
（two-loop recursion 固有）用 Python for，每轮用 ``torch.where`` 按 batch 掩码。
Metal/AscendC 移植时再处理 shuffle 和 shared memory 的映射。

对应的上游 kernel：

- ``kernels/optimization/line_search/line_search_kernel.cuh``
- ``kernels/optimization/lbfgs/lbfgs_step_kernel.cuh``
- ``kernels/optimization/lbfgs/lbfgs_compact_step_kernel.cuh``

环形 history buffer 的约定（两种 L-BFGS 共用）：

- ``s_buffer`` / ``y_buffer`` 形状 ``(M, B, D, 1)``，``rho_buffer`` 形状 ``(M, B, 1, 1)``，
  第 0 维是**物理槽位**。
- ``history_head[b]`` 是下一对 ``(s, y)`` 要写入的物理槽位，``history_count[b]`` 是
  当前有效对数（≤ M）。有效对按时间顺序占据物理槽位
  ``(head - count) % M, ..., (head - 1) % M``。
- 每次调用先算候选对 ``s = q - x_0``、``y = grad_q - grad_0`` 及其曲率 ``s^T y``。
  只有 ``curvature_update_valid[b]`` 为真且 ``s^T y > 0`` 且有限时才把这一对写进槽位
  ``head``，并在算完方向后把 ``head`` 前进一格、``count = min(count + 1, M)``。
  被拒绝时三个 history buffer 和游标都不动。
- 无论候选对是否被接受，参考点 ``x_0 = q``、``grad_0 = grad_q`` 都会前进。
- ``line_search_status[b] == 5``（STATUS_BACKTRACK）时整个 step 跳过：history、参考点、
  ``step_vec`` 都保持原样，只按当前 ``step_vec`` 重新写一遍 ``candidates``。

分派：mps 输入走 :mod:`cannrobo.metal.optimization` 的 Metal kernel；npu（昇腾）输入走
:mod:`cannrobo.pypto.optimization`（线搜索）与 :mod:`cannrobo.pypto.optimization_lbfgs`
（two-loop step）的 PyPTO-Pro kernel，每次调用**一次** kernel 启动、稳态零 aten 派发。
两条自定义路径都失败直接抛错、不静默回退；cpu / cuda 输入走本文件的 torch 实现。
最近一次走的路径记在 :data:`LAST_PATH`（``"pypto"`` / ``"torch"``），启动计数在
``cannrobo.pypto.optimization.STATS`` / ``CALLS``。``USE_PYPTO = False`` 或环境变量
``CANNROBO_PYPTO=0`` 可强制回 torch 路径（A/B 对照用）。
``launch_lbfgs_compact_step`` 在 npu 上**还是 torch 路径**（franka 默认走 two-loop，
golden 里没有 compact 用例），原因见 :mod:`cannrobo.pypto.optimization_lbfgs` 的
模块 docstring。cpu / mps 两条路径的行为完全没有改变。
"""

from __future__ import annotations

import torch

from cannrobo import metal

#: 线搜索状态码，和 ``line_search_kernel.cuh`` / ``line_search_helpers.cuh`` 一致。
STATUS_BASELINE = 0
STATUS_WOLFE = 1
STATUS_ARMIJO = 2
STATUS_FALLBACK = 4
STATUS_BACKTRACK = 5
#: backtracking 模式下线搜索失败时 ``beta`` 的缩减因子。
BACKTRACK_FACTOR = 0.1
#: ``curobo_constants.h`` 里的 ``fp32Precision``。
_FP32_PRECISION = 1e-6

#: 是否允许分派到 PyPTO-Pro kernel（A/B 对照时置 False）。
USE_PYPTO = True
#: 最近一次调用走的路径：``"pypto"`` / ``"torch"``（mps 的 Metal 分派不改这个值）。
LAST_PATH = "torch"


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且未被关闭时走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。

    判定委托给 :func:`cannrobo.pypto.should_dispatch`（设备、框架可用性、
    ``CANNROBO_PYPTO`` 开关）；这里只多一个本模块级的 A/B 开关。
    """
    global LAST_PATH
    from cannrobo import pypto

    use = USE_PYPTO and pypto.should_dispatch(tensor)
    LAST_PATH = "pypto" if use else "torch"
    return use


def _use_metal(tensor: torch.Tensor) -> bool:
    """输入在 mps 且 Metal 可用时走 ``cannrobo.metal.optimization`` 的自定义 kernel。

    分派只看设备：Metal 编译 / 启动失败直接抛错，不回退到 torch 路径。
    cpu / cuda 张量仍走下面的 torch 实现。
    """
    return tensor.device.type == "mps" and metal.is_available()


def _highest_true_index(mask: torch.Tensor) -> torch.Tensor:
    """返回每行最后一个 True 的列号，没有则 -1。对应 kernel 里的 ``31 - __clz(ballot)``。"""
    columns = torch.arange(mask.shape[-1], device=mask.device, dtype=torch.int32)
    return torch.where(mask, columns, torch.full_like(columns, -1)).amax(dim=-1)


def _gather_history(buffer: torch.Tensor, physical: torch.Tensor) -> torch.Tensor:
    """按每个 batch 各自的物理槽位取 history。

    Args:
        buffer: ``(M, B, ...)`` 的 history buffer。
        physical: ``(B,)`` 的物理槽位下标（long）。

    Returns:
        ``(B, ...)``。
    """
    batch_index = torch.arange(buffer.shape[1], device=buffer.device)
    return buffer[physical, batch_index]


def _write_candidates(
    candidates: torch.Tensor,
    position: torch.Tensor,
    direction: torch.Tensor,
    scales: torch.Tensor,
    beta: torch.Tensor,
) -> None:
    """``candidates[b, p] = position[b] + beta[b] * scales[p] * direction[b]``。"""
    batch_size, v_dim = direction.shape
    step = beta.view(batch_size, 1, 1) * scales.view(1, -1, 1)
    candidates.view(batch_size, -1, v_dim).copy_(
        position.view(batch_size, 1, v_dim) + step * direction.view(batch_size, 1, v_dim)
    )


def _limit_direction(
    direction: torch.Tensor, optimization_step_max: torch.Tensor, scale_step: bool
) -> torch.Tensor:
    """返回 ``-direction / max(1, max_i |direction_i| / step_max_i)``。"""
    if not scale_step:
        return -direction
    ratio = direction.abs() / optimization_step_max.view(1, -1)
    direction_scale = ratio.amax(dim=-1, keepdim=True).clamp_min(1.0)
    return -direction / direction_scale


@torch.no_grad()
def launch_line_search(
    best_cost: torch.Tensor,
    best_action: torch.Tensor,
    best_iteration: torch.Tensor,
    current_iteration: torch.Tensor,
    converged_global: torch.Tensor,
    convergence_iteration: int,
    cost_delta_threshold: float,
    cost_relative_threshold: float,
    exploration_cost: torch.Tensor,
    exploration_action: torch.Tensor,
    exploration_gradient: torch.Tensor,
    exploration_idx: torch.Tensor,
    selected_cost: torch.Tensor,
    selected_action: torch.Tensor,
    selected_gradient: torch.Tensor,
    selected_idx: torch.Tensor,
    search_cost: torch.Tensor,
    search_action: torch.Tensor,
    search_gradient: torch.Tensor,
    step_direction: torch.Tensor,
    search_magnitudes: torch.Tensor,
    line_search_index: torch.Tensor,
    line_search_status: torch.Tensor,
    curvature_update_valid: torch.Tensor,
    armijo_threshold_c_1: float,
    curvature_threshold_c_2: float,
    strong_wolfe: bool,
    approx_wolfe: bool,
    n_linesearch: int,
    opt_dim: int,
    batchsize: int,
    backtracking: bool,
    beta: torch.Tensor,
):
    """在 ``n_linesearch`` 个候选步长中选满足 Wolfe 条件的那个，并更新迭代状态。

    对应 ``kernel_line_search``。调用前 ``exploration_cost/action/gradient`` 保存的是
    **基线点**（上一步的探索点），调用后被改写成本次选出的探索点。

    判据（每个候选 ``c``，``alpha_c = search_magnitudes[c]``，backtracking 时再乘
    ``beta[b]``；``dd_c = search_gradient[c] · step_direction``，``dd_0`` 是基线方向导数）：

    - Armijo：``cost_c <= cost_0 + c_1 * alpha_c * dd_0``。backtracking 还额外要求
      ``cost_c``、``dd_c``、``dd_0`` 有限、``dd_0 < 0`` 且 ``cost_c < cost_0``（严格下降）。
    - 曲率：``strong_wolfe`` 用 ``|dd_c| <= c_2 * |dd_0|``，否则用 ``dd_c >= c_2 * dd_0``。
    - ``wolfe_id`` / ``armijo_id`` 取满足条件的**最大**下标（最大步长）。

    选择规则：

    - ``selected_id = wolfe_id``（无则 -1）。
    - ``strong_wolfe``：``exploration_id = selected_id``。
    - 否则：有 Wolfe 取 ``wolfe_id``；否则有 Armijo 取 ``armijo_id``；否则
      ``approx_wolfe`` 且非 backtracking 时强制取下标 1（``n_linesearch == 1`` 时取 0）；
      再否则 -1。
    - backtracking：``selected_id = exploration_id``；失败（-1）时
      ``beta *= 0.1``，成功时 ``beta = 1``。

    状态位：``line_search_status`` 为 5（backtracking 失败）/ 1（Wolfe）/ 2（Armijo）/
    4（approx_wolfe 的强制探索）/ 0（基线）；``curvature_update_valid = exploration_id >= 0``；
    ``line_search_index = exploration_id``。

    收敛判定用 ``selected_cost``：``cost_delta = best - selected``，
    ``cost_relative = cost_delta / (best + 1e-6)``，两者都超过阈值才更新 best 并记录
    ``best_iteration = current_iteration``；``converged = best_iteration + convergence_iteration
    < current_iteration``。``current_iteration`` 先加一再参与判定。

    mps 输入走 Metal kernel（``metal.optimization.line_search_metal``，单次派发）。

    **整个函数挂 ``@torch.no_grad()``**：上游对应的是纯出参的 C kernel（用 ``data_ptr()``
    写出参，autograd 永远不穿过它），而上游 ``wolfe_line_search`` 是个普通函数、在 grad
    打开的状态下被调用——传进来的 ``search_action`` 是 ``requires_grad_(True)`` 的叶子、
    ``search_cost`` 带着 rollout 的 ``grad_fn``。torch 实现用 ``copy_()`` 写同样的出参，
    于是 ``best_action`` / ``exploration_*`` / ``*_cost`` 这些**跨迭代复用的持久 buffer**
    会被挂进计算图（``grad_fn=CopySlices`` / ``CopyBackwards``），下一轮
    ``cost.backward(retain_graph=False)`` 就撞"二次 backward"，还把整条 rollout 图钉住
    造成内存泄漏。关掉 grad 之后语义与上游完全等价（出参 kernel 没有梯度语义），
    metal / pypto 两条分支本身就是出参 kernel，被一起包住无害。
    兄弟算子 ``launch_lbfgs_step`` 现在安全只是因为上游在 ``LBFGScu.apply`` 里调它
    （``Function.forward`` 自动关 grad），``wolfe_line_search`` 没有这层保护。
    """
    if _use_metal(best_cost):
        from cannrobo.metal.optimization import line_search_metal

        return line_search_metal(
            best_cost,
            best_action,
            best_iteration,
            current_iteration,
            converged_global,
            convergence_iteration,
            cost_delta_threshold,
            cost_relative_threshold,
            exploration_cost,
            exploration_action,
            exploration_gradient,
            exploration_idx,
            selected_cost,
            selected_action,
            selected_gradient,
            selected_idx,
            search_cost,
            search_action,
            search_gradient,
            step_direction,
            search_magnitudes,
            line_search_index,
            line_search_status,
            curvature_update_valid,
            armijo_threshold_c_1,
            curvature_threshold_c_2,
            strong_wolfe,
            approx_wolfe,
            n_linesearch,
            opt_dim,
            batchsize,
            backtracking,
            beta,
        )
    if _use_pypto(best_cost):
        from cannrobo.pypto.optimization import launch_line_search as pypto_line_search

        return pypto_line_search(
            best_cost,
            best_action,
            best_iteration,
            current_iteration,
            converged_global,
            convergence_iteration,
            cost_delta_threshold,
            cost_relative_threshold,
            exploration_cost,
            exploration_action,
            exploration_gradient,
            exploration_idx,
            selected_cost,
            selected_action,
            selected_gradient,
            selected_idx,
            search_cost,
            search_action,
            search_gradient,
            step_direction,
            search_magnitudes,
            line_search_index,
            line_search_status,
            curvature_update_valid,
            armijo_threshold_c_1,
            curvature_threshold_c_2,
            strong_wolfe,
            approx_wolfe,
            n_linesearch,
            opt_dim,
            batchsize,
            backtracking,
            beta,
        )
    device = best_cost.device
    dtype = best_cost.dtype
    n = n_linesearch
    b = batchsize
    d = opt_dim

    direction = step_direction.reshape(b, 1, d)
    baseline_gradient = exploration_gradient.reshape(b, 1, d)
    candidate_gradient = search_gradient.reshape(b, n, d)
    candidate_action = search_action.reshape(b, n, d)
    costs = search_cost.reshape(b, n)
    baseline_cost = exploration_cost.clone()

    baseline_dd = (baseline_gradient * direction).sum(dim=-1)  # (B, 1)
    candidate_dd = (candidate_gradient * direction).sum(dim=-1)  # (B, n)

    alpha = search_magnitudes.reshape(1, n).to(dtype)
    if backtracking:
        alpha = alpha * beta.view(b, 1)
    armijo = costs <= baseline_cost.view(b, 1) + armijo_threshold_c_1 * alpha * baseline_dd
    if backtracking:
        armijo = (
            armijo
            & torch.isfinite(costs)
            & torch.isfinite(candidate_dd)
            & torch.isfinite(baseline_dd)
            & (baseline_dd < 0)
            & (costs < baseline_cost.view(b, 1))
        )
    if strong_wolfe:
        wolfe = armijo & (candidate_dd.abs() <= curvature_threshold_c_2 * baseline_dd.abs())
    else:
        wolfe = armijo & (candidate_dd >= curvature_threshold_c_2 * baseline_dd)

    has_wolfe = wolfe.any(dim=-1)
    has_armijo = armijo.any(dim=-1)
    wolfe_id = _highest_true_index(wolfe)
    armijo_id = _highest_true_index(armijo)
    minus_one = torch.full_like(wolfe_id, -1)

    selected_id = torch.where(has_wolfe, wolfe_id, minus_one)
    if strong_wolfe:
        exploration_id = selected_id
    else:
        if approx_wolfe and not backtracking:
            fallback = torch.full_like(wolfe_id, 1 if n > 1 else 0)
        else:
            fallback = minus_one
        exploration_id = torch.where(
            has_wolfe, wolfe_id, torch.where(has_armijo, armijo_id, fallback)
        )
    if backtracking:
        selected_id = exploration_id
    exploration_found = exploration_id >= 0
    selected_found = selected_id >= 0

    status = torch.where(
        has_wolfe,
        torch.full_like(wolfe_id, STATUS_WOLFE),
        torch.where(
            has_armijo,
            torch.full_like(wolfe_id, STATUS_ARMIJO),
            torch.where(
                exploration_found,
                torch.full_like(wolfe_id, STATUS_FALLBACK),
                torch.full_like(wolfe_id, STATUS_BASELINE),
            ),
        ),
    )
    if backtracking:
        status = torch.where(
            exploration_found, status, torch.full_like(wolfe_id, STATUS_BACKTRACK)
        )
        beta.copy_(torch.where(exploration_found, torch.ones_like(beta), beta * BACKTRACK_FACTOR))

    curvature_update_valid.copy_(exploration_found)
    line_search_index.copy_(exploration_id)
    line_search_status.copy_(status)

    exploration_gather = exploration_id.clamp_min(0).long()
    selected_gather = selected_id.clamp_min(0).long()
    batch_index = torch.arange(b, device=device)
    exploration_cost_value = torch.where(
        exploration_found, costs[batch_index, exploration_gather], baseline_cost
    )
    selected_cost_value = torch.where(
        selected_found, costs[batch_index, selected_gather], baseline_cost
    )
    exploration_cost.copy_(exploration_cost_value)
    selected_cost.copy_(selected_cost_value)

    new_iteration = current_iteration + 1
    cost_delta = best_cost - selected_cost_value
    cost_relative = cost_delta / (best_cost + _FP32_PRECISION)
    update_best = (cost_delta > cost_delta_threshold) & (cost_relative > cost_relative_threshold)
    new_best_iteration = torch.where(update_best, new_iteration, best_iteration)
    converged = new_best_iteration + convergence_iteration < new_iteration
    current_iteration.copy_(new_iteration)
    best_iteration.copy_(new_best_iteration)
    converged_global.copy_(converged.to(converged_global.dtype))
    best_cost.copy_(torch.where(update_best, selected_cost_value, best_cost))

    # 向量输出。先缓存基线，再改写 exploration。
    baseline_action = exploration_action.reshape(b, d).clone()
    baseline_gradient_flat = baseline_gradient.reshape(b, d).clone()
    selected_action_value = candidate_action[batch_index, selected_gather]
    selected_gradient_value = candidate_gradient[batch_index, selected_gather]
    exploration_action_value = candidate_action[batch_index, exploration_gather]
    exploration_gradient_value = candidate_gradient[batch_index, exploration_gather]

    selected_mask = selected_found.view(b, 1)
    exploration_mask = exploration_found.view(b, 1)
    update_mask = update_best.view(b, 1)

    new_selected_action = torch.where(selected_mask, selected_action_value, baseline_action)
    new_selected_gradient = torch.where(
        selected_mask, selected_gradient_value, baseline_gradient_flat
    )
    new_exploration_action = torch.where(
        selected_mask,
        selected_action_value,
        torch.where(exploration_mask, exploration_action_value, baseline_action),
    )
    new_exploration_gradient = torch.where(
        selected_mask,
        selected_gradient_value,
        torch.where(exploration_mask, exploration_gradient_value, baseline_gradient_flat),
    )
    selected_action.view(b, d).copy_(new_selected_action)
    selected_gradient.view(b, d).copy_(new_selected_gradient)
    exploration_action.view(b, d).copy_(new_exploration_action)
    exploration_gradient.view(b, d).copy_(new_exploration_gradient)
    best_action.view(b, d).copy_(
        torch.where(update_mask, new_selected_action, best_action.view(b, d))
    )

    exploration_idx.view(b, n).copy_(exploration_id.view(b, 1).expand(b, n))
    selected_idx.view(b, n).copy_(selected_id.view(b, 1).expand(b, n))


def _lbfgs_curvature_pair(
    q: torch.Tensor,
    grad_q: torch.Tensor,
    x_0: torch.Tensor,
    grad_0: torch.Tensor,
    batch_size: int,
    v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """算候选曲率对及其内积。返回 ``(gradient, position, s, y, s^T y)``。"""
    gradient = grad_q.reshape(batch_size, v_dim)
    position = q.reshape(batch_size, v_dim)
    s = position - x_0.reshape(batch_size, v_dim)
    y = gradient - grad_0.reshape(batch_size, v_dim)
    ys = (y * s).sum(dim=-1)
    return gradient, position, s, y, ys


def _two_loop_direction(
    gradient: torch.Tensor,
    s_buffer: torch.Tensor,
    y_buffer: torch.Tensor,
    rho_buffer: torch.Tensor,
    newest: torch.Tensor,
    active_count: torch.Tensor,
    gamma: torch.Tensor,
    history_m: int,
) -> torch.Tensor:
    """标准 two-loop recursion，返回 ``H * gradient``（未取负、未限幅）。

    Args:
        gradient: ``(B, D)``。
        newest: ``(B,)`` 最新有效对的物理槽位（long）。
        active_count: ``(B,)`` 有效对数（long）。
        gamma: ``(B,)`` 初始逆 Hessian 标量。
    """
    batch_size = gradient.shape[0]
    rho_flat = rho_buffer.reshape(history_m, batch_size)
    s_flat = s_buffer.reshape(history_m, batch_size, -1)
    y_flat = y_buffer.reshape(history_m, batch_size, -1)
    work = gradient.clone()
    alphas: list[torch.Tensor] = []
    physicals: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    zero = torch.zeros_like(gamma)

    # 第一轮：最新 -> 最旧。
    for offset in range(history_m):
        active = offset < active_count
        physical = (newest - offset) % history_m
        s = _gather_history(s_flat, physical)
        y = _gather_history(y_flat, physical)
        rho = _gather_history(rho_flat, physical)
        alpha = torch.where(active, (work * s).sum(dim=-1) * rho, zero)
        work = work - alpha.view(batch_size, 1) * y
        alphas.append(alpha)
        physicals.append(physical)
        masks.append(active)

    work = work * gamma.view(batch_size, 1)

    # 第二轮：最旧 -> 最新，即第一轮的逆序。
    for offset in reversed(range(history_m)):
        physical = physicals[offset]
        active = masks[offset]
        s = _gather_history(s_flat, physical)
        y = _gather_history(y_flat, physical)
        rho = _gather_history(rho_flat, physical)
        beta = (work * y).sum(dim=-1) * rho
        coefficient = torch.where(active, alphas[offset] - beta, zero)
        work = work + coefficient.view(batch_size, 1) * s
    return work


def launch_lbfgs_step(
    step_vec: torch.Tensor,
    candidates: torch.Tensor,
    candidate_scales: torch.Tensor,
    candidate_beta: torch.Tensor,
    rho_buffer: torch.Tensor,
    y_buffer: torch.Tensor,
    s_buffer: torch.Tensor,
    q: torch.Tensor,
    grad_q: torch.Tensor,
    x_0: torch.Tensor,
    grad_0: torch.Tensor,
    history_head: torch.Tensor,
    history_count: torch.Tensor,
    epsilon: float,
    batch_size: int,
    history_m: int,
    v_dim: int,
    stable_mode: bool,
    use_shared_buffers: bool,
    use_geometric_scaling: bool,
    optimization_step_max: torch.Tensor,
    scale_step: bool,
    curvature_update_valid: torch.Tensor,
    line_search_status: torch.Tensor,
) -> list[torch.Tensor]:
    """标准 two-loop recursion 版 L-BFGS，对应 ``kernel_lbfgs_step_circular``。

    流程（每个 batch 独立，``line_search_status == 5`` 的 batch 只重写 ``candidates``）：

    1. 候选对 ``s = q - x_0``、``y = grad_q - grad_0``、``rho = 1 / (s^T y)``。
       ``curvature_update_valid`` 为真且 ``s^T y`` 与 ``rho`` 都 > 0 且有限 → 接受，
       写入物理槽位 ``head``。参考点 ``x_0 / grad_0`` 无条件前进。
    2. ``active_count = min(count + 1, M)``（接受）或 ``count``（拒绝）；
       ``newest = head``（接受）或 ``head - 1``（拒绝），模 M。
    3. two-loop：第一轮从 ``newest`` 往旧走，第二轮反过来。
    4. ``gamma``：有历史时 ``use_geometric_scaling`` 取最新对的 ``sqrt(s^T s / y^T y)``，
       否则 ``1 / (rho_newest * y^T y)``；没历史取 ``epsilon``。``stable_mode`` 下
       ``gamma <= 0`` 或非有限也回退到 ``epsilon``；最后 ``relu``（负数归零，NaN 保留）。
    5. ``scale_step`` 时 ``step = -r / max(1, max_i |r_i| / optimization_step_max[i])``，
       否则 ``step = -r``。
    6. 接受时 ``head = (head + 1) % M``、``count = active_count``。
    7. ``candidates[b, p] = q + candidate_beta[b] * candidate_scales[p] * step``。

    ``use_shared_buffers`` 是 CUDA 的 shared memory 开关，torch_ref 忽略。

    mps 输入走 Metal kernel（``metal.optimization.lbfgs_step_metal``，单次派发）。

    Returns:
        ``[step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]``，和上游一致。
    """
    if _use_metal(step_vec):
        from cannrobo.metal.optimization import lbfgs_step_metal

        return lbfgs_step_metal(
            step_vec,
            candidates,
            candidate_scales,
            candidate_beta,
            rho_buffer,
            y_buffer,
            s_buffer,
            q,
            grad_q,
            x_0,
            grad_0,
            history_head,
            history_count,
            epsilon,
            batch_size,
            history_m,
            v_dim,
            stable_mode,
            use_shared_buffers,
            use_geometric_scaling,
            optimization_step_max,
            scale_step,
            curvature_update_valid,
            line_search_status,
        )
    if _use_pypto(step_vec):
        from cannrobo.pypto.optimization_lbfgs import launch_lbfgs_step as pypto_lbfgs_step

        return pypto_lbfgs_step(
            step_vec,
            candidates,
            candidate_scales,
            candidate_beta,
            rho_buffer,
            y_buffer,
            s_buffer,
            q,
            grad_q,
            x_0,
            grad_0,
            history_head,
            history_count,
            epsilon,
            batch_size,
            history_m,
            v_dim,
            stable_mode,
            use_shared_buffers,
            use_geometric_scaling,
            optimization_step_max,
            scale_step,
            curvature_update_valid,
            line_search_status,
        )
    del use_shared_buffers
    run = line_search_status != STATUS_BACKTRACK
    gradient, position, s, y, ys = _lbfgs_curvature_pair(
        q, grad_q, x_0, grad_0, batch_size, v_dim
    )
    rho = 1.0 / ys
    pair_valid = (
        run
        & curvature_update_valid.to(torch.bool)
        & (ys > 0)
        & torch.isfinite(ys)
        & (rho > 0)
        & torch.isfinite(rho)
    )

    head = history_head.long()
    previous_count = history_count.long()
    batch_index = torch.arange(batch_size, device=step_vec.device)
    rho_flat = rho_buffer.view(history_m, batch_size)
    s_flat = s_buffer.view(history_m, batch_size, v_dim)
    y_flat = y_buffer.view(history_m, batch_size, v_dim)

    # 写入候选对（只对接受的 batch）。
    rho_flat[head, batch_index] = torch.where(pair_valid, rho, rho_flat[head, batch_index])
    valid_column = pair_valid.view(batch_size, 1)
    s_flat[head, batch_index] = torch.where(valid_column, s, s_flat[head, batch_index])
    y_flat[head, batch_index] = torch.where(valid_column, y, y_flat[head, batch_index])
    run_column = run.view(batch_size, 1)
    x_0.view(batch_size, v_dim).copy_(
        torch.where(run_column, position, x_0.view(batch_size, v_dim))
    )
    grad_0.view(batch_size, v_dim).copy_(
        torch.where(run_column, gradient, grad_0.view(batch_size, v_dim))
    )

    active_count = torch.where(
        pair_valid, torch.clamp(previous_count + 1, max=history_m), previous_count
    )
    newest = torch.where(pair_valid, head, head - 1) % history_m
    has_history = active_count > 0

    # gamma 来自最新有效对。
    newest_s = _gather_history(s_flat, newest)
    newest_y = _gather_history(y_flat, newest)
    newest_rho = _gather_history(rho_flat, newest)
    yy = (newest_y * newest_y).sum(dim=-1)
    if use_geometric_scaling:
        ss = (newest_s * newest_s).sum(dim=-1)
        gamma_history = torch.sqrt(ss / yy)
    else:
        gamma_history = 1.0 / (newest_rho * yy)
    gamma = torch.where(has_history, gamma_history, torch.full_like(gamma_history, epsilon))
    if stable_mode:
        gamma = torch.where(
            (gamma <= 0) | ~torch.isfinite(gamma), torch.full_like(gamma, epsilon), gamma
        )
    gamma = torch.where(gamma < 0, torch.zeros_like(gamma), gamma)

    work = _two_loop_direction(
        gradient, s_flat, y_flat, rho_flat, newest, active_count, gamma, history_m
    )
    new_step = _limit_direction(work, optimization_step_max, scale_step)
    step_vec.view(batch_size, v_dim).copy_(
        torch.where(run_column, new_step, step_vec.view(batch_size, v_dim))
    )

    next_head = (head + 1) % history_m
    history_head.copy_(torch.where(pair_valid, next_head, head).to(history_head.dtype))
    history_count.copy_(
        torch.where(pair_valid, active_count, previous_count).to(history_count.dtype)
    )

    _write_candidates(
        candidates, position, step_vec.view(batch_size, v_dim), candidate_scales, candidate_beta
    )
    return [step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]


def launch_lbfgs_compact_step(
    step_vec: torch.Tensor,
    candidates: torch.Tensor,
    candidate_scales: torch.Tensor,
    candidate_beta: torch.Tensor,
    rho_buffer: torch.Tensor,
    y_buffer: torch.Tensor,
    s_buffer: torch.Tensor,
    inverse_r_buffer: torch.Tensor,
    matrix_workspace: torch.Tensor,
    q: torch.Tensor,
    grad_q: torch.Tensor,
    x_0: torch.Tensor,
    grad_0: torch.Tensor,
    history_head: torch.Tensor,
    history_count: torch.Tensor,
    optimization_step_max: torch.Tensor,
    epsilon: float,
    batch_size: int,
    history_m: int,
    v_dim: int,
    shared_matrix_count: int,
    scale_step: bool,
    curvature_update_valid: torch.Tensor,
    use_geometric_scaling: bool,
    line_search_status: torch.Tensor,
) -> list[torch.Tensor]:
    """紧凑表示（Byrd–Nocedal–Schnabel）版 L-BFGS，对应 ``kernel_lbfgs_step_compact``。

    与 two-loop 版的差异：

    - 逻辑顺序覆盖**全部** M 个槽位：逻辑槽位 ``l`` 对应物理槽位
      ``(oldest + l) % M``，``oldest = head + 1``（接受）或 ``head``（拒绝）；
      有效对占逻辑槽位 ``[M - active_count, M)``。未使用的槽位依赖
      ``QuasiNewtonBuffers`` 的不变量：``s = y = 0``、``rho = 1``、``inverse_r`` 对应块为单位阵。
    - 维护 ``inverse_r_buffer[b]``（形状 ``(M, M)``，物理下标）= ``triu(S Y^T)`` 的逆。
      接受新对时只补一列：``inv_R[:, new] = -inv_R_old (S_old y_new) * rho_new``，
      ``inv_R[new, new] = rho_new``。逻辑下三角不读，所以残留的旧行不需要清理。
    - 额外的拒绝规则：``line_search_status == 4`` 且已有历史时，若 ``s^T y * 1e4`` 小于
      所有已存对的最小曲率，拒绝这一对。
    - ``gamma``：接受时用候选对，拒绝时用最新对（``sqrt(s^T s / y^T y)`` 或
      ``s^T y / y^T y``）；非正或非有限回退到 ``epsilon``。
    - 回退到 two-loop：``line_search_status == 4``，或有效对 > 1 且
      ``max(1/rho) * max(rho) > 1e10``（或非有限）。回退路径的 history 更新一样进行。
    - 紧凑方向：``middle = gamma Y Y^T + diag(1/rho)``，``T = middle inv_R``，
      ``u = S g``，``v = Y g``，``y_coef = -gamma inv_R u``，
      ``s_coef = inv_R^T (T u - gamma v)``，``r = gamma g + Y^T y_coef + S^T s_coef``，
      ``step = -r / max(1, max_i |r_i| / step_max_i)``。

    ``matrix_workspace`` / ``shared_matrix_count`` 是 CUDA 的 shared memory 布局参数，
    torch_ref 忽略。

    Returns:
        ``[step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]``，和上游一致。
    """
    del matrix_workspace, shared_matrix_count
    device = step_vec.device
    run = line_search_status != STATUS_BACKTRACK
    gradient, position, s, y, ys = _lbfgs_curvature_pair(
        q, grad_q, x_0, grad_0, batch_size, v_dim
    )
    ss = (s * s).sum(dim=-1)
    yy = (y * y).sum(dim=-1)
    rho = 1.0 / ys
    head = history_head.long()
    previous_count = history_count.long()
    batch_index = torch.arange(batch_size, device=device)
    rho_flat = rho_buffer.view(history_m, batch_size)
    s_flat = s_buffer.view(history_m, batch_size, v_dim)
    y_flat = y_buffer.view(history_m, batch_size, v_dim)
    inverse_r_flat = inverse_r_buffer.view(batch_size, history_m, history_m)
    slots = torch.arange(history_m, device=device)

    fallback_status = line_search_status == STATUS_FALLBACK

    # 已存对的最小曲率（物理槽位 head - count ... head - 1）。
    stored_physical = (head.view(batch_size, 1) - previous_count.view(batch_size, 1) + slots) % (
        history_m
    )
    stored_active = slots.view(1, history_m) < previous_count.view(batch_size, 1)
    stored_rho = rho_flat.transpose(0, 1).gather(1, stored_physical)
    stored_curvature = torch.where(
        stored_active, 1.0 / stored_rho, torch.full_like(stored_rho, torch.finfo(stored_rho.dtype).max)
    )
    minimum_stored_curvature = stored_curvature.amin(dim=-1)
    candidate_scale_valid = (
        (previous_count == 0) | ~fallback_status | (ys * 1.0e4 >= minimum_stored_curvature)
    )
    pair_valid = (
        run
        & curvature_update_valid.to(torch.bool)
        & (ys > 0)
        & torch.isfinite(ys)
        & candidate_scale_valid
        & (rho > 0)
        & torch.isfinite(rho)
    )
    active_count = torch.where(
        pair_valid, torch.clamp(previous_count + 1, max=history_m), previous_count
    )
    newest = torch.where(pair_valid, head, head - 1) % history_m
    oldest = torch.where(pair_valid, head + 1, head) % history_m

    # 写入候选对与参考点。
    rho_flat[head, batch_index] = torch.where(pair_valid, rho, rho_flat[head, batch_index])
    valid_column = pair_valid.view(batch_size, 1)
    s_flat[head, batch_index] = torch.where(valid_column, s, s_flat[head, batch_index])
    y_flat[head, batch_index] = torch.where(valid_column, y, y_flat[head, batch_index])
    run_column = run.view(batch_size, 1)
    x_0.view(batch_size, v_dim).copy_(
        torch.where(run_column, position, x_0.view(batch_size, v_dim))
    )
    grad_0.view(batch_size, v_dim).copy_(
        torch.where(run_column, gradient, grad_0.view(batch_size, v_dim))
    )

    # gamma：接受时用候选对，否则用最新对。
    newest_s = _gather_history(s_flat, newest)
    newest_y = _gather_history(y_flat, newest)
    gamma_s = torch.where(valid_column, s, newest_s)
    gamma_y = torch.where(valid_column, y, newest_y)
    gamma_ss = torch.where(pair_valid, ss, (gamma_s * gamma_s).sum(dim=-1))
    gamma_yy = torch.where(pair_valid, yy, (gamma_y * gamma_y).sum(dim=-1))
    if use_geometric_scaling:
        gamma = torch.sqrt(gamma_ss / gamma_yy)
    else:
        gamma_ys = torch.where(pair_valid, ys, (gamma_s * gamma_y).sum(dim=-1))
        gamma = gamma_ys / gamma_yy
    gamma = torch.where(
        ~(gamma > 0) | ~torch.isfinite(gamma), torch.full_like(gamma, epsilon), gamma
    )

    # 逻辑顺序的 history 面板：logical l -> physical (oldest + l) % M。
    logical_physical = (oldest.view(batch_size, 1) + slots.view(1, history_m)) % history_m
    logical_active = slots.view(1, history_m) >= (history_m - active_count).view(batch_size, 1)
    panel_s = s_flat.transpose(0, 1).gather(
        1, logical_physical.view(batch_size, history_m, 1).expand(-1, -1, v_dim)
    )  # (B, M, D)
    panel_y = y_flat.transpose(0, 1).gather(
        1, logical_physical.view(batch_size, history_m, 1).expand(-1, -1, v_dim)
    )
    logical_rho = rho_flat.transpose(0, 1).gather(1, logical_physical)  # (B, M)

    # 动态范围检查决定是否回退 two-loop。
    active_rho = torch.where(logical_active, logical_rho, torch.zeros_like(logical_rho))
    active_curvature = torch.where(
        logical_active, 1.0 / logical_rho, torch.zeros_like(logical_rho)
    )
    diagonal_dynamic_range = active_curvature.amax(dim=-1) * active_rho.amax(dim=-1)
    range_fallback = (active_count > 1) & (
        ~torch.isfinite(diagonal_dynamic_range) | (diagonal_dynamic_range > 1.0e10)
    )
    use_two_loop_fallback = fallback_status | range_fallback

    # 读取逻辑上三角的 inv(R)，并补上新对那一列。
    row_physical = logical_physical.view(batch_size, history_m, 1).expand(-1, -1, history_m)
    column_physical = logical_physical.view(batch_size, 1, history_m).expand(-1, history_m, -1)
    inverse_r = inverse_r_flat[
        batch_index.view(batch_size, 1, 1), row_physical, column_physical
    ]
    upper = (slots.view(history_m, 1) <= slots.view(1, history_m)).view(1, history_m, history_m)
    inverse_r = torch.where(upper, inverse_r, torch.zeros_like(inverse_r))

    s_dot_g = torch.bmm(panel_s, gradient.view(batch_size, v_dim, 1)).squeeze(-1)  # (B, M)
    y_dot_g = torch.bmm(panel_y, gradient.view(batch_size, v_dim, 1)).squeeze(-1)
    if history_m > 1:
        retained = history_m - 1
        newest_rho = _gather_history(rho_flat, newest)
        s_dot_y_new = torch.bmm(
            panel_s[:, :retained], panel_y[:, retained].view(batch_size, v_dim, 1)
        ).squeeze(-1)  # (B, M-1)
        new_column = -(
            torch.bmm(inverse_r[:, :retained, :retained], s_dot_y_new.view(batch_size, retained, 1))
            .squeeze(-1)
        ) * newest_rho.view(batch_size, 1)
        new_column = torch.cat([new_column, newest_rho.view(batch_size, 1)], dim=-1)  # (B, M)
        column_update = torch.where(
            valid_column, new_column, inverse_r[:, :, retained]
        )
        inverse_r = inverse_r.clone()
        inverse_r[:, :, retained] = column_update
        # 回写到物理下标的持久 buffer：inverse_r_buffer[b, phys(row), newest]。
        scatter_rows = logical_physical  # (B, M)
        current = inverse_r_flat[
            batch_index.view(batch_size, 1), scatter_rows, newest.view(batch_size, 1)
        ]
        inverse_r_flat[
            batch_index.view(batch_size, 1), scatter_rows, newest.view(batch_size, 1)
        ] = torch.where(valid_column, new_column, current)
    else:
        newest_rho = _gather_history(rho_flat, newest)
        inverse_r = torch.where(
            valid_column.view(batch_size, 1, 1), newest_rho.view(batch_size, 1, 1), inverse_r
        )
        inverse_r_flat[batch_index, newest, newest] = torch.where(
            pair_valid, newest_rho, inverse_r_flat[batch_index, newest, newest]
        )

    # 回退路径：two-loop（同 circular kernel，但 gamma 已经在上面算好）。
    two_loop = _two_loop_direction(
        gradient, s_flat, y_flat, rho_flat, newest, active_count, gamma, history_m
    )

    # 紧凑路径。
    gamma_column = gamma.view(batch_size, 1, 1)
    middle = gamma_column * torch.bmm(panel_y, panel_y.transpose(1, 2))
    middle = middle + torch.diag_embed(1.0 / logical_rho)
    transformed = torch.bmm(middle, inverse_r)
    u = s_dot_g.view(batch_size, history_m, 1)
    y_coefficient = -gamma_column * torch.bmm(inverse_r, u)
    rhs = torch.bmm(transformed, u) - gamma_column * y_dot_g.view(batch_size, history_m, 1)
    s_coefficient = torch.bmm(inverse_r.transpose(1, 2), rhs)
    compact = (
        gamma.view(batch_size, 1) * gradient
        + torch.bmm(panel_y.transpose(1, 2), y_coefficient).squeeze(-1)
        + torch.bmm(panel_s.transpose(1, 2), s_coefficient).squeeze(-1)
    )

    work = torch.where(use_two_loop_fallback.view(batch_size, 1), two_loop, compact)
    new_step = _limit_direction(work, optimization_step_max, scale_step)
    step_vec.view(batch_size, v_dim).copy_(
        torch.where(run_column, new_step, step_vec.view(batch_size, v_dim))
    )

    next_head = (head + 1) % history_m
    history_head.copy_(torch.where(pair_valid, next_head, head).to(history_head.dtype))
    history_count.copy_(
        torch.where(pair_valid, active_count, previous_count).to(history_count.dtype)
    )

    _write_candidates(
        candidates, position, step_vec.view(batch_size, v_dim), candidate_scales, candidate_beta
    )
    return [step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]
