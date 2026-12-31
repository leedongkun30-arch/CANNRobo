# SPDX-License-Identifier: Apache-2.0
"""``goalset_pose_distance`` Warp kernel（``cost/wp_tool_pose.py``）的纯 torch 替代。

上游结构：``ToolPoseDistance``（``torch.autograd.Function``）前向启动一个按 ``num_goalset``
特化的 Warp kernel，kernel 同时写出代价、距离和**解析梯度**（``out_position_gradient``、
``out_rotation_gradient``）；反向不再启动 kernel，只把保存的解析梯度乘上游传入的 cotangent。
所以这里只需要把前向 kernel 翻译成 torch，反向逻辑原样保留。

kernel 的数学（``cost/wp_pose_metric.py``）：

- 位置：``d = M_p (p - p*)``，代价 ``0.5 w_p dᵀ(p - p*)``，梯度 ``w_p d``，距离 <= 容差时清零。
- 旋转：误差四元数 ``q q*⁻¹`` 归一化并取最短弧半球，残差 ``e = 2 vec(q_err)``，
  代价 ``w_r eᵀ M_r e``，角速度 cotangent ``Lᵀ (2 w_r M_r e)``，``L`` 是残差对左乘微小
  旋转的精确线性化；再映射成 wxyz 四元数 cotangent ``2 (0, ω) q / (q·q)``。
- goalset 维上取总代价最小（并列取第一个）的目标；``error_frame == GOAL`` 的 link 先把
  当前位姿变到目标坐标系再算，梯度最后旋回世界系。
- ``h >= valid_steps[b]`` 或度量迹为 0 的条目输出全零。

全部按 ``(batch, horizon, link, goalset)`` 向量化，不依赖 goalset 个数的编译期常量。
张量在 mps 上且 Metal 可用时，``ToolPoseDistance.forward`` 改走 :mod:`cannrobo.metal.cost`
的单个 kernel（同一语义的直译）；在 npu 上且 PyPTO 可用时走
:mod:`cannrobo.pypto.cost_pose` 的单个 kernel（``USE_PYPTO = False`` 或环境变量
``CANNROBO_PYPTO=0`` 可强制回 torch 路径，A/B 对照用）。其它设备仍用这里的 torch 实现。
两条 kernel 路径出错都直接抛出，不静默回退。
"""

from __future__ import annotations

import torch

from cannrobo import pypto
from cannrobo.metal import cost as metal_cost
from cannrobo.warp_ref.quat import (
    quat_inverse,
    quat_mul,
    quat_normalize,
    quat_rotate,
    transform_inverse,
    transform_multiply,
)

#: 是否允许在 npu 上走 PyPTO-Pro kernel；置 ``False`` 强制 torch 路径（测试 / 基准 A-B 对照）。
USE_PYPTO = True


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且没被关掉时走 PyPTO kernel。"""
    return USE_PYPTO and pypto.should_dispatch(tensor)


def _canonicalize_error_quaternion(q: torch.Tensor) -> torch.Tensor:
    """归一化并选最短弧半球；``w == 0`` 时按 x、y、z 字典序定号（与 Warp 版一致）。"""
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    flip = w < 0.0
    flip_at_pi = torch.where(
        x != 0.0, x < 0.0, torch.where(y != 0.0, y < 0.0, torch.where(z != 0.0, z < 0.0, flip))
    )
    flip = torch.where(w == 0.0, flip_at_pi, flip)
    return torch.where(flip.unsqueeze(-1), -q, q)


def compute_rotation_error(
    current_quat: torch.Tensor, target_quat: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回最短弧四元数向量残差 ``(..., 3)`` 和它对左乘微小旋转的线性化 ``(..., 3, 3)``。"""
    err = _canonicalize_error_quaternion(quat_mul(current_quat, quat_inverse(target_quat)))
    s, v0, v1, v2 = err.unbind(-1)
    rotation_error = 2.0 * err[..., 1:]
    linearization = torch.stack(
        (
            torch.stack((s, v2, -v1), dim=-1),
            torch.stack((-v2, s, v0), dim=-1),
            torch.stack((v1, -v0, s), dim=-1),
        ),
        dim=-2,
    )
    return rotation_error, linearization


def _mat_vec(m: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (m * v.unsqueeze(-2)).sum(-1)


def _trace(matrix: torch.Tensor) -> torch.Tensor:
    """最后两维方阵的迹（``(..., n, n) -> (...)``）。

    ``diagonal`` 返回的是一个步长为 ``n + 1`` 的非连续视图。昇腾（CANN 8.x /
    torch_npu 2.12）上直接对这种视图做 ``sum`` 会读错内存：例如
    ``(1, 81, 1, 3, 3)`` 的度量矩阵，正确的迹只有 ``{0, 3}`` 两个值，npu 上会给出
    一堆与输入无关的小量（实测相对误差 0.9~1.4）。触发条件是"视图里存在步长退化
    （某个 size-1 维的步长与外层维相同）且总元素数不太小"：``(1, 8, 1, 3, 3)``
    还对，``(1, 81, 1, 3, 3)``、``(16, 1, 14, 3, 3)``、``(81, 1, 3, 3)`` 都错；
    ``einsum("...ii->...")`` 走同一条路径，同样错。先物化成连续张量再 reduce 就正确。

    这个度量矩阵只有 ``(..., 3, 3)`` 这么大，各设备上多出的一次拷贝可以忽略；
    所以不按设备分支，统一先 ``contiguous()``。
    """
    return matrix.diagonal(dim1=-2, dim2=-1).contiguous().sum(-1)


def compute_quadratic_pose_metric(
    current_position: torch.Tensor,
    target_position: torch.Tensor,
    current_quat: torch.Tensor,
    target_quat: torch.Tensor,
    position_metric: torch.Tensor,
    rotation_metric: torch.Tensor,
    position_tolerance: torch.Tensor,
    rotation_tolerance: torch.Tensor,
    position_weight: torch.Tensor,
    rotation_weight: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """二次型位姿度量，对应 Warp ``compute_quadratic_pose_metric``。

    所有参数按前导维广播；返回 ``(位置代价, 旋转代价, 位置距离, 旋转距离,
    位置梯度(..., 3), 角速度梯度(..., 3))``。
    """
    delta = current_position - target_position
    metric_delta = _mat_vec(position_metric, delta)
    pos_d2 = (delta * metric_delta).sum(-1).clamp_min(0.0)
    pos_dist = torch.sqrt(pos_d2)
    pos_cost = 0.5 * position_weight * pos_d2
    pos_grad = position_weight * metric_delta
    pos_off = pos_dist <= position_tolerance
    pos_cost = torch.where(pos_off, torch.zeros_like(pos_cost), pos_cost)
    pos_dist = torch.where(pos_off, torch.zeros_like(pos_dist), pos_dist)
    pos_grad = torch.where(pos_off.unsqueeze(-1), torch.zeros_like(pos_grad), pos_grad)

    rot_trace = _trace(rotation_metric)
    rot_on = (rot_trace > 0.0) & (rotation_weight != 0.0)
    rot_err, lin = compute_rotation_error(current_quat, target_quat)
    metric_err = _mat_vec(rotation_metric, rot_err)
    rot_d2 = (rot_err * metric_err).sum(-1).clamp_min(0.0)
    rot_dist = torch.sqrt(rot_d2)
    rot_cost = rotation_weight * rot_d2
    err_grad = 2.0 * rotation_weight * metric_err
    rot_grad = _mat_vec(lin.transpose(-1, -2), err_grad)
    rot_off = ~rot_on | (rot_dist <= rotation_tolerance)
    rot_cost = torch.where(rot_off, torch.zeros_like(rot_cost), rot_cost)
    rot_dist = torch.where(rot_off, torch.zeros_like(rot_dist), rot_dist)
    rot_grad = torch.where(rot_off.unsqueeze(-1), torch.zeros_like(rot_grad), rot_grad)
    return pos_cost, rot_cost, pos_dist, rot_dist, pos_grad, rot_grad


def angular_cotangent_to_wxyz_quaternion_cotangent(
    angular: torch.Tensor, current_quat: torch.Tensor
) -> torch.Tensor:
    """世界系角速度 cotangent -> wxyz 四元数 cotangent：``2 (0, ω) q / (q·q)``。"""
    angular_quat = torch.cat((torch.zeros_like(angular[..., :1]), angular), dim=-1)
    return (
        2.0
        * quat_mul(angular_quat, current_quat)
        / (current_quat * current_quat).sum(-1, keepdim=True)
    )


def goalset_pose_distance(
    current_position: torch.Tensor,
    current_quat: torch.Tensor,
    goal_position: torch.Tensor,
    goal_quat: torch.Tensor,
    idxs_goal: torch.Tensor,
    valid_steps: torch.Tensor,
    position_orientation_weight: torch.Tensor,
    position_metric: torch.Tensor,
    rotation_metric: torch.Tensor,
    pose_tolerance: torch.Tensor,
    error_frame: torch.Tensor,
    goal_frame_value: int,
) -> tuple[torch.Tensor, ...]:
    """``goalset_pose_distance`` kernel 的前向。

    Args:
        current_position: ``(b, h, l, 3)``。
        current_quat: ``(b, h, l, 4)`` wxyz。
        goal_position: ``(g, gh, l, n, 3)``，``gh`` 为 1 或 ``h``。
        goal_quat: ``(g, gh, l, n, 4)``。
        idxs_goal: ``(b,)`` 或 ``(b, 1)``，每个 batch 选用的目标组。
        valid_steps: ``(b,)`` int32。
        position_orientation_weight: ``(2,)``。
        position_metric: ``(2l, 3, 3)``，前 ``l`` 个用于末步，后 ``l`` 个用于中间步。
        rotation_metric: 同上。
        pose_tolerance: ``(2l, 2)``。
        error_frame: ``(l,)`` int32。
        goal_frame_value: ``PoseErrorFrame.GOAL`` 的整数值。

    Returns:
        ``(out_distance(b, h, 2l), 位置距离, 旋转距离, 位置梯度(b, h, l, 3),
        四元数梯度(b, h, l, 4), goalset 下标(b, h, l) int32)``。
    """
    b, h, num_links, _ = current_position.shape
    goal_horizon, num_goalset = goal_position.shape[1], goal_position.shape[3]
    device = current_position.device

    h_idx = torch.arange(h, device=device).view(1, h, 1)
    l_idx = torch.arange(num_links, device=device).view(1, 1, num_links)
    steps = valid_steps.view(b, 1, 1).long()
    criteria = torch.where(h_idx < steps - 1, l_idx + num_links, l_idx).expand(b, h, num_links)
    tolerance = pose_tolerance[criteria]
    pos_metric = position_metric[criteria]
    rot_metric = rotation_metric[criteria]
    trace = _trace(pos_metric) + _trace(rot_metric)
    inactive = (trace <= 0.0) | (h_idx >= steps)

    goal_batch = idxs_goal.view(b, 1, 1, 1).long()
    step = h_idx.view(1, h, 1, 1)
    if goal_horizon == 1:
        step = torch.zeros_like(step)  # 目标不随 horizon 变化，但索引仍要沿 h 广播
    n_idx = torch.arange(num_goalset, device=device).view(1, 1, 1, num_goalset)
    goal_p = goal_position[goal_batch, step, l_idx.view(1, 1, num_links, 1), n_idx]
    goal_q = goal_quat[goal_batch, step, l_idx.view(1, 1, num_links, 1), n_idx]

    cur_p = current_position.unsqueeze(3).expand_as(goal_p)
    cur_q = current_quat.unsqueeze(3).expand_as(goal_q)
    use_goal = (error_frame.view(1, 1, num_links, 1) == goal_frame_value).unsqueeze(-1)

    inv_p, inv_q = transform_inverse(goal_p, goal_q)
    goal_frame_p, goal_frame_q = transform_multiply(inv_p, inv_q, cur_p, cur_q)
    identity = torch.zeros_like(goal_q)
    identity[..., 0] = 1.0
    metric_cur_p = torch.where(use_goal, goal_frame_p, cur_p)
    metric_cur_q = torch.where(use_goal, goal_frame_q, cur_q)
    metric_goal_p = torch.where(use_goal, torch.zeros_like(goal_p), goal_p)
    metric_goal_q = torch.where(use_goal, identity, goal_q)

    pos_cost, rot_cost, pos_dist, rot_dist, pos_grad, rot_grad = compute_quadratic_pose_metric(
        metric_cur_p,
        metric_goal_p,
        metric_cur_q,
        metric_goal_q,
        pos_metric.unsqueeze(3),
        rot_metric.unsqueeze(3),
        tolerance[..., 0:1],
        tolerance[..., 1:2],
        position_orientation_weight[0],
        position_orientation_weight[1],
    )

    best = torch.argmin(pos_cost + rot_cost, dim=-1, keepdim=True)  # (b, h, l, 1)，并列取首个

    def pick(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return torch.gather(x, 3, best).squeeze(3)
        index = best.unsqueeze(-1).expand(b, h, num_links, 1, x.shape[-1])
        return torch.gather(x, 3, index).squeeze(3)

    pos_cost, rot_cost, pos_dist, rot_dist = map(pick, (pos_cost, rot_cost, pos_dist, rot_dist))
    pos_grad, rot_grad, best_goal_q = map(pick, (pos_grad, rot_grad, goal_q))

    use_goal_3 = use_goal.squeeze(3)
    pos_grad = torch.where(use_goal_3, quat_rotate(best_goal_q, pos_grad), pos_grad)
    rot_grad = torch.where(use_goal_3, quat_rotate(best_goal_q, rot_grad), rot_grad)
    quat_grad = angular_cotangent_to_wxyz_quaternion_cotangent(rot_grad, current_quat)

    zero = torch.zeros((), dtype=pos_cost.dtype, device=device)
    pos_cost = torch.where(inactive, zero, pos_cost)
    rot_cost = torch.where(inactive, zero, rot_cost)
    pos_dist = torch.where(inactive, zero, pos_dist)
    rot_dist = torch.where(inactive, zero, rot_dist)
    inactive_vec = inactive.unsqueeze(-1)
    pos_grad = torch.where(inactive_vec, zero, pos_grad)
    quat_grad = torch.where(inactive_vec, zero, quat_grad)
    goalset_idx = torch.where(inactive, torch.zeros_like(best.squeeze(3)), best.squeeze(3))

    out_distance = torch.stack((pos_cost, rot_cost), dim=-1).view(b, h, 2 * num_links)
    return out_distance, pos_dist, rot_dist, pos_grad, quat_grad, goalset_idx.to(torch.int32)


class ToolPoseDistance(torch.autograd.Function):
    """上游 ``cost.wp_tool_pose.ToolPoseDistance`` 的 torch 版，签名一致。

    ``warp_kernel`` 参数被忽略（goalset 个数直接取自 ``goal_position`` 的形状）；
    反向逻辑与上游相同：把前向写出的解析梯度乘上 ``grad_distance`` 中对应的位置/旋转项。
    """

    @staticmethod
    def forward(
        ctx,
        current_position,
        current_quat,
        goal_position,
        goal_quat,
        idxs_goal,
        position_orientation_weight,
        position_metric,
        rotation_metric,
        pose_tolerance,
        error_frame,
        out_distance,
        out_position_distance,
        out_rotation_distance,
        out_position_gradient,
        out_rotation_gradient,
        out_goalset_idx,
        use_grad_input,
        warp_kernel,
        valid_steps=None,
    ):
        from cannrobo._src.cost.tool_pose_criteria import PoseErrorFrame

        ctx.set_materialize_grads(False)
        if goal_position.ndim == 4:
            goal_position = goal_position.unsqueeze(1)
            goal_quat = goal_quat.unsqueeze(1)
        batch_size, horizon = current_position.shape[:2]
        if valid_steps is None:
            valid_steps = torch.full(
                (batch_size,), horizon, device=current_position.device, dtype=torch.int32
            )
        ctx.use_grad_input = use_grad_input
        ctx.input_count = len(ctx.needs_input_grad)

        if metal_cost.should_dispatch(current_position):
            # mps：单个 Metal kernel 直接写六个缓冲（编译/启动失败直接抛出，不回退）。
            metal_cost.launch_goalset_pose_distance(
                current_position,
                current_quat,
                goal_position,
                goal_quat,
                idxs_goal,
                valid_steps,
                position_orientation_weight,
                position_metric,
                rotation_metric,
                pose_tolerance,
                error_frame,
                int(PoseErrorFrame.GOAL),
                out_distance,
                out_position_distance,
                out_rotation_distance,
                out_position_gradient,
                out_rotation_gradient,
                out_goalset_idx,
            )
        elif _use_pypto(current_position):
            # npu：单个 PyPTO-Pro kernel 直接写六个缓冲（编译/启动失败直接抛出，不回退）。
            from cannrobo.pypto import cost_pose as pypto_cost_pose

            pypto_cost_pose.launch(
                current_position,
                current_quat,
                goal_position,
                goal_quat,
                idxs_goal,
                valid_steps,
                position_orientation_weight,
                position_metric,
                rotation_metric,
                pose_tolerance,
                error_frame,
                int(PoseErrorFrame.GOAL),
                out_distance,
                out_position_distance,
                out_rotation_distance,
                out_position_gradient,
                out_rotation_gradient,
                out_goalset_idx,
            )
        else:
            results = goalset_pose_distance(
                current_position,
                current_quat,
                goal_position,
                goal_quat,
                idxs_goal,
                valid_steps,
                position_orientation_weight,
                position_metric,
                rotation_metric,
                pose_tolerance,
                error_frame,
                int(PoseErrorFrame.GOAL),
            )
            for buf, value in zip(
                (
                    out_distance,
                    out_position_distance,
                    out_rotation_distance,
                    out_position_gradient,
                    out_rotation_gradient,
                    out_goalset_idx,
                ),
                results,
            ):
                buf.copy_(value.view(buf.shape))

        ctx.mark_non_differentiable(out_position_distance, out_rotation_distance, out_goalset_idx)
        ctx.save_for_backward(out_position_gradient, out_rotation_gradient)
        return out_distance, out_position_distance, out_rotation_distance, out_goalset_idx

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_distance, grad_position_distance, grad_rotation_distance, grad_idx):
        del grad_position_distance, grad_rotation_distance, grad_idx
        position_input_gradient = None
        quaternion_input_gradient = None
        if grad_distance is not None and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            position_gradient, rotation_gradient = ctx.saved_tensors
            if ctx.needs_input_grad[0]:
                if ctx.use_grad_input:
                    position_input_gradient = position_gradient * grad_distance[
                        :, :, 0::2
                    ].unsqueeze(-1)
                else:
                    position_input_gradient = position_gradient
            if ctx.needs_input_grad[1]:
                if ctx.use_grad_input:
                    quaternion_input_gradient = rotation_gradient * grad_distance[
                        :, :, 1::2
                    ].unsqueeze(-1)
                else:
                    quaternion_input_gradient = rotation_gradient
        return (position_input_gradient, quaternion_input_gradient) + (None,) * (
            ctx.input_count - 2
        )


__all__ = [
    "ToolPoseDistance",
    "angular_cotangent_to_wxyz_quaternion_cotangent",
    "compute_quadratic_pose_metric",
    "compute_rotation_error",
    "goalset_pose_distance",
]
