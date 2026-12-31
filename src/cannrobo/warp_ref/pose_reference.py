# SPDX-License-Identifier: Apache-2.0
"""``_sample_pose_reference`` kernel（``trajectory/wp_pose_reference.py``）的纯 torch 替代。

上游 ``sample_pose_reference`` 对每个 ``(lane, sample, link, goal)`` 在路点序列上按几何进度
线性插值位置、SLERP 插值四元数（``enable_backward=False``，无反向），结果就地写进
``out_position``/``out_quaternion``：

- ``progress[lane, sample]``（非有限值按 0 处理）截到 ``[0, 1]`` 后乘 ``active - 1``
  （``active = horizon - 2 * padding``），整数部分截到 ``active - 2`` 得区间，小数部分是 ``t``；
- 路点下标 ``(routes[lane] * horizon + interval + padding) * width + item``，``width = links * goals``；
- 四元数先把 ``qb`` 翻到与 ``qa`` 同半球，再按 Warp ``quat_slerp``（``q0 * exp(t * log(q0⁻¹ q1))``
  的轴角形式）插值，公式逐式对应 ``warp/native/quat.h``。

设备无关、fp32、整体向量化。
"""

from __future__ import annotations

import torch

from cannrobo.warp_ref.quat import quat_inverse, quat_mul


def _quat_to_axis_angle(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp ``quat_to_axis_angle``（输入 wxyz）：``axis = ±normalize(v)``，``angle = 2 atan2(|v|, |w|)``。

    ``normalize`` 在 Warp 里长度为 0 时返回零向量。
    """
    w = q[..., 0]
    v = q[..., 1:]
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    positive = length > 0.0
    unit = torch.where(
        positive, v / torch.where(positive, length, torch.ones_like(length)), torch.zeros_like(v)
    )
    axis = torch.where((w < 0.0).unsqueeze(-1), -unit, unit)
    angle = 2.0 * torch.atan2(length.squeeze(-1), w.abs())
    return axis, angle


def _quat_from_axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Warp ``quat_from_axis_angle``，返回 wxyz。"""
    half = angle * 0.5
    return torch.cat((torch.cos(half).unsqueeze(-1), axis * torch.sin(half).unsqueeze(-1)), dim=-1)


def quat_slerp(qa: torch.Tensor, qb: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Warp ``quat_slerp(q0, q1, t)``：``q0 * from_axis_angle(axis(q0⁻¹ q1), t * angle)``，wxyz。

    ``t`` 的形状要能与 ``qa.shape[:-1]`` 广播。
    """
    axis, angle = _quat_to_axis_angle(quat_mul(quat_inverse(qa), qb))
    return quat_mul(qa, _quat_from_axis_angle(axis, t * angle))


def sample_pose_reference(
    position: torch.Tensor,
    quaternion: torch.Tensor,
    progress: torch.Tensor,
    routes: torch.Tensor,
    out_position: torch.Tensor,
    out_quaternion: torch.Tensor,
    padding: int,
) -> None:
    """就地写出稠密的线性/SLERP 参考位姿 ``[lanes, samples, links, goalset, 3/4]``。

    Args:
        position: ``[goals, horizon, links, goalset, 3]`` 路点位置。
        quaternion: ``[goals, horizon, links, goalset, 4]`` 路点四元数（wxyz）。
        progress: ``[lanes, samples]`` 每个样本的几何进度。
        routes: ``[lanes]`` 每条 lane 用哪条路点序列（int32）。
        out_position: ``[lanes, samples, links, goalset, 3]`` 输出缓冲。
        out_quaternion: ``[lanes, samples, links, goalset, 4]`` 输出缓冲。
        padding: 路点序列两端各有几个填充步。
    """
    batch, samples, links, goals, _ = out_position.shape
    horizon = position.shape[1]
    width = links * goals
    active = horizon - 2 * padding

    pos = position.detach().reshape(-1, 3)
    quat = quaternion.detach().reshape(-1, 4)
    sample_progress = progress.detach().reshape(batch, samples).to(pos.dtype)
    sample_progress = torch.where(
        torch.isfinite(sample_progress), sample_progress, torch.zeros_like(sample_progress)
    )
    coordinate = sample_progress.clamp(0.0, 1.0) * float(active - 1)
    interval = torch.clamp(coordinate.to(torch.int32), max=active - 2)
    t = (coordinate - interval.to(pos.dtype)).view(batch, samples, 1, 1)
    a = 1.0 - t

    route = routes.detach().reshape(batch).to(torch.int64)
    base = (route.view(batch, 1) * horizon + interval.to(torch.int64) + padding) * width
    item = torch.arange(width, device=pos.device, dtype=torch.int64)
    first = base.view(batch, samples, 1) + item
    last = first + width

    out_position.copy_((a * pos[first] + t * pos[last]).view(out_position.shape))
    qa = quat[first]
    qb = quat[last]
    qb = torch.where((qa * qb).sum(-1, keepdim=True) < 0.0, -qb, qb)
    out_quaternion.copy_(quat_slerp(qa, qb, t.view(batch, samples, 1)).view(out_quaternion.shape))


__all__ = ["quat_slerp", "sample_pose_reference"]
