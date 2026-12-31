# SPDX-License-Identifier: Apache-2.0
"""端到端：``MotionRetargeter``（人形 g1，35 自由度含浮动基座）在非 CUDA 设备上跑通。

照 ``examples/getting_started/humanoid_retargeting.py`` 的 Level 2（IK + 自碰撞）：14 个工具帧
全部跟踪。目标序列不用 SOMA/BVH 数据而是自造一段**可达**运动：左肩 pitch 关节在前几帧线性
转 0.4 rad，随后保持，所有工具帧目标都取自同一组关节位形的 FK。第 0 帧走全局 IK（多种子），
之后是带速度正则的局部 IK，跟踪有滞后，所以断言分两段：首帧在位置容差内，保持段误差单调下降
并在末帧收敛到 1 cm 内。

高自由度自碰撞走 ``self_collision_distance_link_aabb``，其 CUDA shared memory 容量查询由
compat 的桩回答。设备由 ``CANNROBO_DEVICE`` 控制，默认 ``cpu``。
"""

from __future__ import annotations

import itertools
import time

import pytest
import test_e2e
import torch
from test_e2e import (
    DEVICE,
    _assert_within_limits,
    assert_no_warp_launch_on_non_warp_device,
)

# fixture 要在本模块命名空间里可见，用赋值而不是 import，避免与测试函数参数同名冲突。
backend_installed = test_e2e.backend_installed
warp_launch_counter = test_e2e.warp_launch_counter

pytestmark = pytest.mark.e2e

ROBOT = "unitree_g1_29dof_retarget.yml"
NUM_FRAMES = 8
RAMP_FRAMES = 4
SHOULDER_SWING = 0.4
NUM_SEEDS_GLOBAL = 16
POSITION_TOLERANCE = 0.005
FINAL_TRACKING_ERROR = 0.01


def test_motion_retargeter_sequence(backend_installed, warp_launch_counter) -> None:
    """全帧跟踪：首帧全局 IK 达容差，保持段误差单调收敛，关节有限且在限内。"""
    from cannrobo.kinematics import Kinematics, KinematicsCfg
    from cannrobo.motion_retargeter import (
        MotionRetargeter,
        MotionRetargeterCfg,
        SequenceGoalToolPose,
    )
    from cannrobo.types import DeviceCfg, JointState, ToolPoseCriteria

    device_cfg = DeviceCfg(device=DEVICE, dtype=torch.float32)
    frames = Kinematics(
        KinematicsCfg.from_robot_yaml_file(ROBOT, device_cfg=device_cfg)
    ).tool_frames
    assert len(frames) == 14, f"g1 重定向模型应有 14 个工具帧，得到 {frames}"
    criteria = {
        frame: ToolPoseCriteria.track_pose(
            xyz=[1.0, 1.0, 1.0], rpy=[0.067, 0.067, 0.067], device_cfg=device_cfg
        )
        for frame in frames
    }
    t0 = time.perf_counter()
    retargeter = MotionRetargeter(
        MotionRetargeterCfg.create(
            robot=ROBOT,
            tool_pose_criteria=criteria,
            num_envs=1,
            self_collision_check=True,
            num_seeds_global=NUM_SEEDS_GLOBAL,
            position_tolerance=POSITION_TOLERANCE,
            device_cfg=device_cfg,
        )
    )
    t_init = time.perf_counter() - t0
    assert retargeter.tool_frames == frames
    assert retargeter.num_dof > 29, "g1 重定向模型应包含浮动基座的 6 个虚拟关节"

    q0 = retargeter.default_joint_state.position.view(1, -1).clone()
    joint = retargeter.joint_names.index("left_shoulder_pitch_joint")
    targets_q = q0.repeat(NUM_FRAMES, 1)
    for t in range(NUM_FRAMES):
        targets_q[t, joint] -= SHOULDER_SWING * min(t, RAMP_FRAMES - 1) / (RAMP_FRAMES - 1)
    # Kinematics.compute_kinematics 返回内部缓冲区，后面还会再算 FK，这里必须拷贝。
    target_tool = retargeter.kinematics.compute_kinematics(
        JointState.from_position(targets_q, joint_names=retargeter.joint_names)
    ).tool_poses
    target_position = target_tool.position.reshape(NUM_FRAMES, len(frames), 3).clone()
    target_quaternion = target_tool.quaternion.reshape(NUM_FRAMES, len(frames), 4).clone()
    sequence = SequenceGoalToolPose(
        tool_frames=frames,
        position=target_position.view(NUM_FRAMES, 1, len(frames), 1, 3).clone(),
        quaternion=target_quaternion.view(NUM_FRAMES, 1, len(frames), 1, 4).clone(),
    )

    t0 = time.perf_counter()
    result = retargeter.solve_sequence(sequence)
    t_solve = time.perf_counter() - t0

    solution = result.joint_state.position
    assert solution.shape == (1, NUM_FRAMES, retargeter.num_dof), f"结果形状 {solution.shape}"
    assert solution.device.type == DEVICE.type
    assert torch.isfinite(solution).all(), "重定向结果含非有限值"
    limits = retargeter.kinematics.get_joint_limits()
    _assert_within_limits("position", solution[0], limits.position)

    solved_tool = retargeter.kinematics.compute_kinematics(
        JointState.from_position(solution[0], joint_names=retargeter.joint_names)
    ).tool_poses
    errors = (solved_tool.position.reshape(NUM_FRAMES, len(frames), 3) - target_position).norm(
        dim=-1
    )
    per_frame = errors.max(dim=-1).values
    assert per_frame[0].item() < POSITION_TOLERANCE, (
        f"首帧全局 IK 最大工具帧误差 {per_frame[0].item():.4f} m 超过容差"
    )
    hold = per_frame[RAMP_FRAMES - 1 :].tolist()
    assert all(a > b for a, b in itertools.pairwise(hold)), f"保持段误差没有单调下降：{hold}"
    assert hold[-1] < FINAL_TRACKING_ERROR, f"末帧最大工具帧误差 {hold[-1]:.4f} m 未收敛到 1 cm"
    # 解确实跟着目标动了：肩关节朝目标方向转过去。
    assert (solution[0, -1, joint] - q0[0, joint]).item() < -0.5 * SHOULDER_SWING
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(
        f"retargeter device={DEVICE} init {t_init:.1f} s, {NUM_FRAMES} frames in {t_solve:.1f} s, "
        f"per-frame max error {[round(e, 4) for e in per_frame.tolist()]}"
    )
