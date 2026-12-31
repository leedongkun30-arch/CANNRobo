# SPDX-License-Identifier: Apache-2.0
"""``forward_cspace_position_warp`` kernel（``cost/wp_cspace_position.py``）的纯 torch 替代。

上游 ``PositionCSpaceFunction`` 前向启动一个 ``enable_backward=False`` 的 Warp kernel，
kernel 同时写出代价和对位置/力矩的解析梯度；反向只把保存的梯度乘 cotangent。这里同样
只翻译前向，反向逻辑与上游相同。

kernel 逐 ``(batch, horizon, dof)`` 元素计算（``cost/warp_bound_util.py``）：

- 关节位置上下限先按 ``activation_distance[0]`` 比例向内收缩；若 ``state_dt > 0``，
  再用当前位置 ± 速度限 × dt 进一步收紧。越界部分二次罚 ``0.5 w δ²``，梯度 ``w δ``。
- 力矩限（``compute_effort`` 且 ``weight[1] > 0``）同样处理，梯度写到 ``out_grad_tau``。
- 目标构型项 ``w_t (q - q*)²``（权重为全局权重 × 每关节权重，仅两者乘积 > 0 时生效）。
- ``state_dt > 0`` 时的隐式速度/加速度 L2 正则，权重分别乘 ``dt`` / ``dt²``。

``state_dt`` 与上游一样按 ``idxs_current_state`` 索引。

``current_position`` / ``current_velocity`` 的行数可以少于 ``idxs_current_state`` 的最大值 + 1：
上游 kernel 只在 ``state_dt[cur_id] > 0`` 时读 ``current_position[cur_id]``（``current_velocity``
更只在加速度正则权重 > 0 时读），``dt = 0`` 的 batch 的下标越界是合法输入——批量 IK
（``max_batch_size > 1``）就只给 1 行当前位置、``dt`` 全 0、下标是问题序号。torch 版无条件 gather，
所以把下标钳到合法范围，结果仍由 ``dt > 0`` 掩码屏蔽；``dt > 0`` 且下标越界在上游是未定义行为
（读越界内存），这里按钳住后的行计算。
"""

from __future__ import annotations

import torch

from cannrobo import pypto

#: 是否允许在 npu 上走 PyPTO-Pro kernel；置 ``False`` 强制 torch 路径（测试 / 基准 A-B 对照）。
USE_PYPTO = True


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且没被关掉时走 :mod:`cannrobo.pypto.cost_cspace_position`。"""
    return USE_PYPTO and pypto.should_dispatch(tensor)


def _bound_cost(
    value: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``aggregate_bound_cost``：越界的二次罚及其梯度（界内为 0）。"""
    delta = torch.where(
        value < lower,
        value - lower,
        torch.where(value > upper, value - upper, torch.zeros_like(value)),
    )
    weighted = weight * delta
    return 0.5 * weighted * delta, weighted


def _shrink(lower: torch.Tensor, upper: torch.Tensor, eta: torch.Tensor):
    """``shrink_bounds_with_activation_distance``。"""
    span = upper - lower
    return lower + eta * span, upper - eta * span


def forward_cspace_position(
    pos: torch.Tensor,
    effort: torch.Tensor,
    cspace_target: torch.Tensor,
    cspace_target_idx: torch.Tensor,
    p_b: torch.Tensor,
    effort_b: torch.Tensor,
    weight: torch.Tensor,
    activation_distance: torch.Tensor,
    cspace_target_weight: torch.Tensor,
    cspace_target_dof_weight: torch.Tensor,
    squared_l2_reg_weight: torch.Tensor,
    current_position: torch.Tensor,
    current_velocity: torch.Tensor,
    idxs_current_state: torch.Tensor,
    v_b: torch.Tensor,
    state_dt: torch.Tensor,
    compute_effort: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """kernel 前向。返回 ``(代价, 位置梯度, 力矩梯度)``，形状都是 ``(b, h, dof)``。

    Args:
        pos: ``(b, h, dof)`` 关节位置。
        effort: ``(b, h, dof)`` 关节力矩。
        cspace_target: ``(-1, dof)`` 目标构型。
        cspace_target_idx: ``(b,)`` 每个 batch 用哪一行目标。
        p_b: ``(2, dof)`` 位置下/上限。
        effort_b: ``(2, dof)`` 力矩下/上限。
        weight: ``(2,)`` 位置罚、力矩罚权重。
        activation_distance: ``(2,)`` 位置、力矩的收缩比例。
        cspace_target_weight: ``(1,)``。
        cspace_target_dof_weight: ``(dof,)``。
        squared_l2_reg_weight: ``(2,)`` 速度、加速度正则权重。
        current_position: ``(-1, dof)`` 当前位置。
        current_velocity: ``(-1, dof)`` 当前速度。
        idxs_current_state: ``(b,)``。
        v_b: ``(2, dof)`` 速度下/上限。
        state_dt: 按 ``idxs_current_state`` 索引的时间步。
        compute_effort: 是否计算力矩项。
    """
    b, _, dof = pos.shape
    eta_p = activation_distance[0]
    w = weight[0]
    tau_w = weight[1]

    p_l, p_u = _shrink(p_b[0], p_b[1], eta_p)  # (dof,)
    p_l = p_l.view(1, 1, dof).expand(b, 1, dof)
    p_u = p_u.view(1, 1, dof).expand(b, 1, dof)

    cur_id = idxs_current_state.view(b).long()
    dt = state_dt.reshape(-1)[cur_id].view(b, 1, 1)
    dt_on = dt > 0.0
    # 上游只在 dt > 0 时读这两行，越界下标（批量 IK 只有 1 行当前状态）要钳住，结果由 dt_on 屏蔽。
    cur_rows = current_position.reshape(-1, dof)
    vel_rows = current_velocity.reshape(-1, dof)
    cur_p = cur_rows[cur_id.clamp(0, cur_rows.shape[0] - 1)].view(b, 1, dof)
    cur_v = vel_rows[cur_id.clamp(0, vel_rows.shape[0] - 1)].view(b, 1, dof)
    p_l = torch.where(dt_on, torch.maximum(p_l, cur_p + v_b[0] * dt), p_l)
    p_u = torch.where(dt_on, torch.minimum(p_u, cur_p + v_b[1] * dt), p_u)

    cost, g_p = _bound_cost(pos, p_l, p_u, w)
    g_tau = torch.zeros_like(pos)
    if compute_effort:
        tau_l, tau_u = _shrink(effort_b[0], effort_b[1], activation_distance[1])
        tau_cost, tau_grad = _bound_cost(effort, tau_l, tau_u, tau_w)
        tau_on = tau_w > 0.0
        cost = cost + torch.where(tau_on, tau_cost, torch.zeros_like(tau_cost))
        g_tau = torch.where(tau_on, tau_grad, g_tau)

    target_w = cspace_target_weight[0] * cspace_target_dof_weight  # (dof,)
    target_on = (cspace_target_weight[0] > 0.0) & (target_w > 0.0)
    # 上游 kernel 只在目标权重 > 0 时读 cspace_target[idx]；权重为 0 时调用方可能传过期的下标
    # （BatchMotionPlanner 预热 c-space 规划时 target 只有 1 行、下标却是 pose 规划留下的）。
    # 无条件 gather 要把下标钳到合法范围，结果仍由 target_on 屏蔽。
    target_rows = cspace_target.reshape(-1, dof)
    target_idx = cspace_target_idx.view(b).long().clamp(0, target_rows.shape[0] - 1)
    target_p = target_rows[target_idx].view(b, 1, dof)
    error = pos - target_p
    cost = cost + torch.where(target_on, target_w * error * error, torch.zeros_like(error))
    g_p = g_p + torch.where(target_on, 2.0 * target_w * error, torch.zeros_like(error))

    safe_dt = torch.where(dt_on, dt, torch.ones_like(dt))
    vel_w = squared_l2_reg_weight[0] * safe_dt
    acc_w = squared_l2_reg_weight[1] * safe_dt * safe_dt
    v_implied = (pos - cur_p) / safe_dt
    a_implied = (v_implied - cur_v) / safe_dt
    vel_on = dt_on & (vel_w > 0.0)
    acc_on = dt_on & (acc_w > 0.0)
    zero = torch.zeros_like(pos)
    cost = cost + torch.where(vel_on, 0.5 * vel_w * v_implied * v_implied, zero)
    g_p = g_p + torch.where(vel_on, vel_w * v_implied / safe_dt, zero)
    cost = cost + torch.where(acc_on, 0.5 * acc_w * a_implied * a_implied, zero)
    g_p = g_p + torch.where(acc_on, acc_w * a_implied / (safe_dt * safe_dt), zero)
    return cost, g_p, g_tau


class PositionCSpaceFunction(torch.autograd.Function):
    """上游 ``cost.wp_cspace_position.PositionCSpaceFunction`` 的 torch 版，签名一致。"""

    @staticmethod
    def forward(
        ctx,
        pos,
        joint_torque,
        target_joint_position,
        idxs_target_joint_position,
        p_l,
        effort_limit,
        weight,
        activation_distance,
        cspace_target_weight,
        cspace_target_dof_weight,
        squared_l2_regularization_weight,
        current_position,
        current_velocity,
        idxs_current_state,
        v_b,
        state_dt,
        out_cost,
        out_gp,
        out_gtau,
        use_grad_input,
        compute_effort,
    ):
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(
            target_joint_position,
            idxs_target_joint_position,
            p_l,
            effort_limit,
            weight,
            activation_distance,
            cspace_target_weight,
            cspace_target_dof_weight,
            squared_l2_regularization_weight,
            current_position,
            current_velocity,
            idxs_current_state,
            v_b,
            state_dt,
        )
        write_state_grad = pos.requires_grad
        write_effort_grad = bool(compute_effort) and joint_torque.requires_grad
        if _use_pypto(pos):
            # npu：单个 PyPTO-Pro kernel 直接写代价与两个梯度缓冲（失败直接抛出，不回退）。
            from cannrobo.pypto import cost_cspace_position as pypto_cspace_position

            pypto_cspace_position.launch(
                pos,
                joint_torque,
                target_joint_position,
                idxs_target_joint_position,
                p_l,
                effort_limit,
                weight,
                activation_distance,
                cspace_target_weight,
                cspace_target_dof_weight,
                squared_l2_regularization_weight,
                current_position,
                current_velocity,
                idxs_current_state,
                v_b,
                state_dt,
                out_cost,
                out_gp,
                out_gtau,
                compute_effort,
                write_state_grad,
                write_effort_grad,
            )
        else:
            cost, g_p, g_tau = forward_cspace_position(
                pos,
                joint_torque,
                target_joint_position,
                idxs_target_joint_position,
                p_l,
                effort_limit,
                weight,
                activation_distance,
                cspace_target_weight,
                cspace_target_dof_weight,
                squared_l2_regularization_weight,
                current_position,
                current_velocity,
                idxs_current_state,
                v_b,
                state_dt,
                compute_effort,
            )
            out_cost.copy_(cost.view(out_cost.shape))
            # 与 Warp 版一致：只在需要梯度时写梯度缓冲，否则保留调用方缓冲里的旧值。
            if write_state_grad:
                out_gp.copy_(g_p.view(out_gp.shape))
            if write_effort_grad:
                out_gtau.copy_(g_tau.view(out_gtau.shape))
        ctx.use_grad_input = use_grad_input
        ctx.compute_effort = compute_effort
        ctx.save_for_backward(out_gp, out_gtau)
        return out_cost

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out_cost):
        p_grad, tau_grad = ctx.saved_tensors
        p_g = None
        e_g = None
        if grad_out_cost is not None:
            if ctx.needs_input_grad[0]:
                p_g = p_grad * grad_out_cost if ctx.use_grad_input else p_grad
            if ctx.compute_effort and ctx.needs_input_grad[1]:
                e_g = tau_grad * grad_out_cost if ctx.use_grad_input else tau_grad
        return (p_g, e_g) + (None,) * 19


__all__ = ["PositionCSpaceFunction", "forward_cspace_position"]
