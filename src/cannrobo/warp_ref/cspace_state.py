# SPDX-License-Identifier: Apache-2.0
"""``forward_cspace_state_warp`` kernel（``cost/wp_cspace_state.py``）的纯 torch 替代。

上游 ``StateCSpaceFunction`` 前向启动一个 ``enable_backward=False`` 的 Warp kernel，逐
``(batch, horizon, dof)`` 元素同时写出代价和对位置/速度/加速度/加加速度/力矩的解析梯度；
反向只把保存的梯度缓冲乘 cotangent。这里只翻译前向，反向逻辑与上游相同。

kernel 逐元素计算（``cost/warp_bound_util.py``）：

- 五组上下限（位置、速度、加速度、加加速度、力矩）各按 ``activation_distance[i]`` 比例向内
  收缩，越界部分二次罚 ``0.5 w δ²``、梯度 ``w δ``；力矩项只在 ``compute_effort`` 且
  ``weight[4] > 0`` 时计入。
- ``retime_weights`` 时速度/加速度/加加速度罚的权重分别乘 ``dt``/``dt²``/``dt³``；
  ``retime_regularization_weights`` 时速度/加速度/加加速度正则权重同样乘，能量正则乘 ``dt``。
- 目标构型项 ``w_t (q - q*)²``：全局权重在非末步再乘 ``cspace_non_terminal_weight_factor``，
  然后乘每关节权重，仅两者都 > 0 时生效。
- 速度/加速度/加加速度/力矩的 L2 正则（权重 > 0 时），以及能量正则
  ``w (τ v dt)²``（``compute_effort`` 且权重 > 0）。

``dt`` 按 batch 取 ``state_dt[b]``。设备无关、fp32、整体向量化。张量在 mps 上且 Metal 可用时，
``StateCSpaceFunction.forward`` 改走 :mod:`cannrobo.metal.cost` 的单个 kernel；在 npu 上且
PyPTO 可用时走 :mod:`cannrobo.pypto.cost_cspace_state` 的单个 kernel（``USE_PYPTO = False``
或环境变量 ``CANNROBO_PYPTO=0`` 可强制回 torch 路径）。两条 kernel 路径出错都直接抛出。
"""

from __future__ import annotations

import torch

from cannrobo import pypto
from cannrobo.metal import cost as metal_cost
from cannrobo.warp_ref.cspace_position import _bound_cost, _shrink

#: 是否允许在 npu 上走 PyPTO-Pro kernel；置 ``False`` 强制 torch 路径（测试 / 基准 A-B 对照）。
USE_PYPTO = True


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且没被关掉时走 PyPTO kernel。"""
    return USE_PYPTO and pypto.should_dispatch(tensor)


def _l2(value: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``aggregate_squared_l2_regularization``：``0.5 w v²`` 与梯度 ``w v``。"""
    weighted = weight * value
    return 0.5 * weighted * value, weighted


def forward_cspace_state(
    pos: torch.Tensor,
    vel: torch.Tensor,
    acc: torch.Tensor,
    jerk: torch.Tensor,
    effort: torch.Tensor,
    state_dt: torch.Tensor,
    target_joint_position: torch.Tensor,
    idxs_target_joint_position: torch.Tensor,
    p_b: torch.Tensor,
    v_b: torch.Tensor,
    a_b: torch.Tensor,
    j_b: torch.Tensor,
    effort_b: torch.Tensor,
    weight: torch.Tensor,
    activation_distance: torch.Tensor,
    squared_l2_regularization_weights: torch.Tensor,
    cspace_target_weight: torch.Tensor,
    cspace_non_terminal_weight_factor: torch.Tensor,
    cspace_target_dof_weight: torch.Tensor,
    compute_effort: bool,
    retime_weights: bool,
    retime_regularization_weights: bool,
) -> tuple[torch.Tensor, ...]:
    """kernel 前向。返回 ``(代价, g_p, g_v, g_a, g_j, g_tau)``，形状都是 ``(b, h, dof)``。"""
    b, h, dof = pos.shape
    dt = state_dt.reshape(b).view(b, 1, 1)
    one = torch.ones_like(dt)
    dt_sq = dt * dt
    dt_cu = dt_sq * dt

    w_bounds = [weight[i] * one for i in range(5)]
    w_reg = [squared_l2_regularization_weights[i] * one for i in range(5)]
    if retime_weights:
        w_bounds[1] = dt * w_bounds[1]
        w_bounds[2] = dt_sq * w_bounds[2]
        w_bounds[3] = dt_cu * w_bounds[3]
    if retime_regularization_weights:
        w_reg[0] = dt * w_reg[0]
        w_reg[1] = dt_sq * w_reg[1]
        w_reg[2] = dt_cu * w_reg[2]
        w_reg[4] = dt * w_reg[4]

    zero = torch.zeros_like(pos)
    cost = torch.zeros_like(pos)
    g_p = torch.zeros_like(pos)
    g_v = torch.zeros_like(pos)
    g_a = torch.zeros_like(pos)
    g_j = torch.zeros_like(pos)
    g_tau = torch.zeros_like(pos)

    for i, (value, bounds, grad) in enumerate(
        ((pos, p_b, g_p), (vel, v_b, g_v), (acc, a_b, g_a), (jerk, j_b, g_j))
    ):
        lower, upper = _shrink(bounds[0], bounds[1], activation_distance[i])
        c, g = _bound_cost(value, lower, upper, w_bounds[i])
        cost = cost + c
        grad += g
    if compute_effort:
        lower, upper = _shrink(effort_b[0], effort_b[1], activation_distance[4])
        c, g = _bound_cost(effort, lower, upper, w_bounds[4])
        on = w_bounds[4] > 0.0
        cost = cost + torch.where(on, c, zero)
        g_tau = g_tau + torch.where(on, g, zero)

    step = torch.arange(h, device=pos.device).view(1, h, 1)
    target_w = cspace_target_weight[0]
    target_w = torch.where(
        target_w > 0.0,
        target_w * torch.where(step < h - 1, cspace_non_terminal_weight_factor[0], 1.0),
        target_w,
    )  # (1, h, 1)
    target_wd = target_w * cspace_target_dof_weight.view(1, 1, dof)
    target_on = (target_w > 0.0) & (target_wd > 0.0)
    # 上游 kernel 只在目标权重 > 0 时才读 target_joint_position[idx]；权重为 0 时调用方可能传
    # 过期的下标（例如 BatchMotionPlanner 预热 c-space 规划时 target 只有 1 行、下标却是 pose 规划
    # 留下的 0..B-1）。这里无条件 gather，所以把下标钳到合法范围，结果仍由 target_on 屏蔽；
    # 权重 > 0 且下标越界在上游是未定义行为，不在对齐范围内。
    target_rows = target_joint_position.reshape(-1, dof)
    target_idx = idxs_target_joint_position.reshape(b).to(torch.int64)
    target_idx = target_idx.clamp(0, target_rows.shape[0] - 1)
    target_p = target_rows[target_idx].view(b, 1, dof)
    error = pos - target_p
    cost = cost + torch.where(target_on, target_wd * error * error, zero)
    g_p = g_p + torch.where(target_on, 2.0 * target_wd * error, zero)

    for value, grad_name, w in ((vel, "v", w_reg[0]), (acc, "a", w_reg[1]), (jerk, "j", w_reg[2])):
        c, g = _l2(value, w)
        on = w > 0.0
        cost = cost + torch.where(on, c, zero)
        if grad_name == "v":
            g_v = g_v + torch.where(on, g, zero)
        elif grad_name == "a":
            g_a = g_a + torch.where(on, g, zero)
        else:
            g_j = g_j + torch.where(on, g, zero)

    if compute_effort:
        c, g = _l2(effort, w_reg[3])
        on = w_reg[3] > 0.0
        cost = cost + torch.where(on, c, zero)
        g_tau = g_tau + torch.where(on, g, zero)
        # 能量正则 w (τ v dt)²
        energy = effort * vel * dt
        on = w_reg[4] > 0.0
        cost = cost + torch.where(on, w_reg[4] * energy * energy, zero)
        g_tau = g_tau + torch.where(on, 2.0 * w_reg[4] * energy * vel * dt, zero)
        g_v = g_v + torch.where(on, 2.0 * w_reg[4] * energy * effort * dt, zero)

    return cost, g_p, g_v, g_a, g_j, g_tau


class StateCSpaceFunction(torch.autograd.Function):
    """上游 ``cost.wp_cspace_state.StateCSpaceFunction`` 的 torch 版，签名一致。"""

    @staticmethod
    def forward(
        ctx,
        pos,
        vel,
        acc,
        jerk,
        joint_torque,
        state_dt,
        target_joint_position,
        idxs_target_joint_position,
        p_b,
        v_b,
        a_b,
        j_b,
        effort_limit,
        weight,
        activation_distance,
        squared_l2_regularization_weights,
        cspace_target_weight,
        cspace_non_terminal_weight_factor,
        cspace_target_dof_weight,
        out_cost,
        out_gp,
        out_gv,
        out_ga,
        out_gj,
        out_gtau,
        retime_weights: bool,
        retime_regularization_weights: bool,
        use_grad_input: bool,
        compute_effort: bool,
    ):
        if target_joint_position.ndim == 1:
            target_joint_position = target_joint_position.unsqueeze(0)
        write_state_grad = (
            pos.requires_grad or vel.requires_grad or acc.requires_grad or jerk.requires_grad
        )
        write_effort_grad = compute_effort and joint_torque.requires_grad
        if metal_cost.should_dispatch(pos):
            # mps：单个 Metal kernel 直接写代价与梯度缓冲（失败直接抛出，不回退）。
            # forward 内 autograd 已关闭，不再 detach/view（每个在 mps 上都是一次派发）。
            metal_cost.launch_cspace_state(
                pos,
                vel,
                acc,
                jerk,
                joint_torque,
                state_dt,
                target_joint_position,
                idxs_target_joint_position,
                p_b,
                v_b,
                a_b,
                j_b,
                effort_limit,
                weight,
                activation_distance,
                squared_l2_regularization_weights,
                cspace_target_weight,
                cspace_non_terminal_weight_factor,
                cspace_target_dof_weight,
                out_cost,
                out_gp,
                out_gv,
                out_ga,
                out_gj,
                out_gtau,
                compute_effort=compute_effort,
                write_state_grad=write_state_grad,
                write_effort_grad=write_effort_grad,
                retime_weights=retime_weights,
                retime_regularization_weights=retime_regularization_weights,
            )
        elif _use_pypto(pos):
            # npu：单个 PyPTO-Pro kernel 直接写代价与五个梯度缓冲（失败直接抛出，不回退）。
            from cannrobo.pypto import cost_cspace_state as pypto_cspace_state

            # 上游保证这五个状态张量都是 (b, h, dof)，所以不发 ``view``（每次都是一次派发）。
            pypto_cspace_state.launch(
                pos,
                vel,
                acc,
                jerk,
                joint_torque,
                state_dt,
                target_joint_position,
                idxs_target_joint_position,
                p_b,
                v_b,
                a_b,
                j_b,
                effort_limit,
                weight,
                activation_distance,
                squared_l2_regularization_weights,
                cspace_target_weight,
                cspace_non_terminal_weight_factor,
                cspace_target_dof_weight,
                out_cost,
                out_gp,
                out_gv,
                out_ga,
                out_gj,
                out_gtau,
                compute_effort,
                write_state_grad,
                write_effort_grad,
                retime_weights,
                retime_regularization_weights,
            )
        else:
            StateCSpaceFunction._forward_torch(
                pos,
                vel,
                acc,
                jerk,
                joint_torque,
                state_dt,
                target_joint_position,
                idxs_target_joint_position,
                p_b,
                v_b,
                a_b,
                j_b,
                effort_limit,
                weight,
                activation_distance,
                squared_l2_regularization_weights,
                cspace_target_weight,
                cspace_non_terminal_weight_factor,
                cspace_target_dof_weight,
                out_cost,
                out_gp,
                out_gv,
                out_ga,
                out_gj,
                out_gtau,
                compute_effort,
                retime_weights,
                retime_regularization_weights,
                write_state_grad,
                write_effort_grad,
            )

        ctx.save_for_backward(out_gp, out_gv, out_ga, out_gj, out_gtau)
        ctx.use_grad_input = use_grad_input
        ctx.compute_effort = compute_effort
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(
            state_dt,
            target_joint_position,
            idxs_target_joint_position,
            p_b,
            v_b,
            a_b,
            j_b,
            effort_limit,
            weight,
            activation_distance,
            cspace_target_weight,
            cspace_non_terminal_weight_factor,
            cspace_target_dof_weight,
            out_gp,
            out_gv,
            out_ga,
            out_gj,
            out_gtau,
        )
        return out_cost

    @staticmethod
    def _forward_torch(
        pos,
        vel,
        acc,
        jerk,
        joint_torque,
        state_dt,
        target_joint_position,
        idxs_target_joint_position,
        p_b,
        v_b,
        a_b,
        j_b,
        effort_limit,
        weight,
        activation_distance,
        squared_l2_regularization_weights,
        cspace_target_weight,
        cspace_non_terminal_weight_factor,
        cspace_target_dof_weight,
        out_cost,
        out_gp,
        out_gv,
        out_ga,
        out_gj,
        out_gtau,
        compute_effort,
        retime_weights,
        retime_regularization_weights,
        write_state_grad,
        write_effort_grad,
    ) -> None:
        """非 mps 路径：torch 实现算完后拷进输出缓冲。"""
        b, h, dof = vel.shape
        cost, g_p, g_v, g_a, g_j, g_tau = forward_cspace_state(
            pos.detach().view(b, h, dof),
            vel.detach().view(b, h, dof),
            acc.detach().view(b, h, dof),
            jerk.detach().view(b, h, dof),
            joint_torque.detach().view(b, h, dof),
            state_dt.detach(),
            target_joint_position.detach(),
            idxs_target_joint_position.detach(),
            p_b,
            v_b,
            a_b,
            j_b,
            effort_limit,
            weight,
            activation_distance,
            squared_l2_regularization_weights,
            cspace_target_weight,
            cspace_non_terminal_weight_factor,
            cspace_target_dof_weight,
            compute_effort,
            retime_weights,
            retime_regularization_weights,
        )
        out_cost.copy_(cost.view(out_cost.shape))
        # 与 Warp 版一致：只在需要梯度时写梯度缓冲，否则保留调用方缓冲里的旧值。
        if write_state_grad:
            out_gp.copy_(g_p.view(out_gp.shape))
            out_gv.copy_(g_v.view(out_gv.shape))
            out_ga.copy_(g_a.view(out_ga.shape))
            out_gj.copy_(g_j.view(out_gj.shape))
        if write_effort_grad:
            out_gtau.copy_(g_tau.view(out_gtau.shape))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out_cost):
        p_grad, v_grad, a_grad, j_grad, tau_grad = ctx.saved_tensors
        grads = [None] * 5
        if grad_out_cost is not None:
            for i, saved in enumerate((p_grad, v_grad, a_grad, j_grad)):
                if ctx.needs_input_grad[i]:
                    grads[i] = saved * grad_out_cost if ctx.use_grad_input else saved
            if ctx.compute_effort and ctx.needs_input_grad[4]:
                grads[4] = tau_grad * grad_out_cost if ctx.use_grad_input else tau_grad
        return tuple(grads) + (None,) * 24


__all__ = ["StateCSpaceFunction", "forward_cspace_state"]
