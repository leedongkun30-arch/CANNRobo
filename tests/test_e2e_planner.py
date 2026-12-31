# SPDX-License-Identifier: Apache-2.0
"""端到端：``MotionPlanner`` 其余公开规划接口与 ``BatchMotionPlanner`` 在非 CUDA 设备上跑通。

覆盖 ``plan_cspace()``、goalset 规划（``max_goalset>1`` 的 ``plan_pose``）、
``plan_pose_waypoints()``（照 ``examples/getting_started/cartesian_waypoints.py``）以及
``BatchMotionPlanner.plan_cspace()/plan_pose()``。图规划器一律 PRM（RRT 自带 CUDA kernel，
compat 已在配置入口禁用），``use_cuda_graph`` 关闭。单目标 ``plan_pose`` 见 test_e2e.py。

设备由 ``CANNROBO_DEVICE`` 控制，默认 ``cpu``。
"""

from __future__ import annotations

import time

import pytest
import test_e2e
import torch
from test_e2e import (
    DEVICE,
    ORIENTATION_TOLERANCE,
    POSITION_TOLERANCE,
    _assert_within_limits,
    assert_no_warp_launch_on_non_warp_device,
)

# fixture 要在本模块命名空间里可见，用赋值而不是 import，避免与测试函数参数同名冲突。
backend_installed = test_e2e.backend_installed
warp_launch_counter = test_e2e.warp_launch_counter

pytestmark = pytest.mark.e2e

NUM_GOALSET = 3
NUM_WAYPOINTS = 4
#: 笛卡尔路径容差 (m, rad)：路径点之间与终点。
PATH_TOLERANCE = (0.01, 0.1)
FINAL_TOLERANCE = (POSITION_TOLERANCE, ORIENTATION_TOLERANCE)
BATCH_SIZE = 2


def _planner_config(**overrides):
    from cannrobo.motion_planner import MotionPlannerCfg
    from cannrobo.types import DeviceCfg

    return MotionPlannerCfg.create(
        robot="franka.yml",
        scene_model="collision_test.yml",
        graph_planner_algorithm="prm",
        position_tolerance=POSITION_TOLERANCE,
        orientation_tolerance=ORIENTATION_TOLERANCE,
        use_cuda_graph=False,
        device_cfg=DeviceCfg(device=DEVICE, dtype=torch.float32),
        **overrides,
    )


@pytest.fixture(scope="module")
def planner(backend_installed):
    """支持 goalset 的规划器，模块内共享（预热一次）。"""
    from cannrobo.motion_planner import MotionPlanner

    t0 = time.perf_counter()
    planner = MotionPlanner(_planner_config(max_goalset=NUM_GOALSET))
    planner.warmup(enable_graph=True, num_warmup_iterations=1)
    print(f"planner init+warmup {time.perf_counter() - t0:.1f} s on {DEVICE}")
    return planner


def _start_state(planner):
    from cannrobo.types import JointState

    return JointState.from_position(
        planner.default_joint_state.position.view(1, -1).clone(), joint_names=planner.joint_names
    )


def _tool_position(planner, position: torch.Tensor) -> torch.Tensor:
    """``position [N, dof]`` 的工具位置 ``[N, 3]``（单工具帧）。"""
    from cannrobo.types import JointState

    state = JointState.from_position(position, joint_names=planner.joint_names)
    return planner.compute_kinematics(state).tool_poses.position.reshape(position.shape[0], 3)


def _interpolated_arm_plan(planner, result, q_start):
    """取出单问题插值轨迹的规划关节部分 ``[T, dof]``，并校验起点、有限性与关节限。"""
    plan = result.get_interpolated_plan()
    assert plan.position.ndim == 4, f"插值轨迹维度 {plan.position.shape}"
    plan = plan[:, 0]
    assert plan.position.shape[0] == 1 and plan.position.shape[-2] > 1, "插值轨迹为空"
    assert plan.position.device.type == DEVICE.type
    arm = [plan.joint_names.index(name) for name in q_start.joint_names]
    positions = plan.position[0][:, arm]
    assert torch.allclose(positions[0], q_start.position[0], atol=1e-4), "插值轨迹起点不是起始位形"
    limits = planner.kinematics.config.kinematics_config.joint_limits
    _assert_within_limits("position", positions, limits.position)
    return positions


def test_plan_cspace(planner, warp_launch_counter) -> None:
    """关节空间规划：成功、轨迹从起点到终点、有限且在关节限内。"""
    q_start = _start_state(planner)
    q_goal = q_start.clone()
    q_goal.position[:, 0] += 0.2
    q_goal.position[:, 3] -= 0.2

    t0 = time.perf_counter()
    result = planner.plan_cspace(q_goal, q_start, max_attempts=1, enable_graph_attempt=0)
    elapsed = time.perf_counter() - t0
    assert result is not None, "plan_cspace 返回 None"
    assert bool(result.success.all()), "plan_cspace 失败"
    positions = _interpolated_arm_plan(planner, result, q_start)
    assert torch.allclose(positions[-1], q_goal.position[0], atol=1e-3), (
        f"插值轨迹终点偏离目标位形 {(positions[-1] - q_goal.position[0]).abs().max().item():.4g}"
    )
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(f"plan_cspace {elapsed * 1000:.0f} ms solve_time={result.solve_time * 1000:.0f} ms")


def test_plan_pose_goalset(planner, warp_launch_counter) -> None:
    """goalset 规划：三个候选目标中选一个到达，末端落在所选目标的容差内。"""
    from cannrobo.types import GoalToolPose

    q_start = _start_state(planner)
    candidates = q_start.position.repeat(NUM_GOALSET, 1).clone()
    candidates[:, 0] += torch.tensor([0.3, -0.3, 0.2], device=DEVICE)
    tool = planner.compute_kinematics(
        type(q_start).from_position(candidates, joint_names=q_start.joint_names)
    ).tool_poses
    position = tool.position.reshape(NUM_GOALSET, 3)
    quaternion = tool.quaternion.reshape(NUM_GOALSET, 4)
    goal = GoalToolPose(
        planner.tool_frames,
        position.view(1, 1, 1, NUM_GOALSET, 3).contiguous(),
        quaternion.view(1, 1, 1, NUM_GOALSET, 4).contiguous(),
    )
    assert goal.num_goalset == NUM_GOALSET

    t0 = time.perf_counter()
    result = planner.plan_pose(goal, q_start, max_attempts=1, enable_graph_attempt=0)
    elapsed = time.perf_counter() - t0
    assert result is not None, "goalset plan_pose 返回 None"
    assert bool(result.success.all()), "goalset 规划失败"
    positions = _interpolated_arm_plan(planner, result, q_start)
    end_errors = (_tool_position(planner, positions[-1:]) - position).norm(dim=-1)
    selected = int(result.goalset_index.reshape(-1)[0])
    assert 0 <= selected < NUM_GOALSET, f"goalset_index 越界：{selected}"
    assert end_errors[selected].item() < POSITION_TOLERANCE, (
        f"末端到所选目标 {selected} 的误差 {end_errors[selected].item():.4f} m 超过容差"
    )
    assert int(end_errors.argmin()) == selected, (
        f"所选目标 {selected} 不是末端最近的目标：{end_errors.tolist()}"
    )
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(f"goalset plan {elapsed * 1000:.0f} ms selected={selected} errors={end_errors.tolist()}")


def test_plan_pose_waypoints(planner, warp_launch_counter) -> None:
    """笛卡尔路径点规划：全部路径点在路径容差内、终点在终点容差内。"""
    from cannrobo.types import GoalToolPose

    q_start = _start_state(planner)
    tool = planner.compute_kinematics(q_start).tool_poses
    p0 = tool.position.reshape(3)
    quaternion = tool.quaternion.reshape(4)
    steps = torch.arange(1, NUM_WAYPOINTS + 1, device=DEVICE, dtype=torch.float32)
    offsets = torch.stack([torch.zeros_like(steps), 0.03 * steps, 0.02 * steps], dim=-1)
    waypoints = GoalToolPose(
        planner.tool_frames,
        (p0 + offsets).view(1, NUM_WAYPOINTS, 1, 1, 3).contiguous(),
        quaternion.view(1, 1, 1, 1, 4).repeat(1, NUM_WAYPOINTS, 1, 1, 1).contiguous(),
    )

    t0 = time.perf_counter()
    result = planner.plan_pose_waypoints(
        waypoints,
        q_start,
        path_tolerance=PATH_TOLERANCE,
        final_tolerance=FINAL_TOLERANCE,
        max_attempts=2,
        outer_iterations=4,
    )
    elapsed = time.perf_counter() - t0
    assert result is not None, "plan_pose_waypoints 返回 None（终点 IK 无解）"
    assert bool(result.success.all()), "路径点规划失败"
    assert result.path_position_error is not None and result.path_rotation_error is not None
    assert torch.isfinite(result.path_position_error).all()
    assert result.path_position_error.max().item() <= PATH_TOLERANCE[0], (
        f"路径位置误差 {result.path_position_error.max().item():.4f} m 超过 {PATH_TOLERANCE[0]}"
    )
    assert result.path_rotation_error.max().item() <= PATH_TOLERANCE[1], (
        f"路径姿态误差 {result.path_rotation_error.max().item():.4f} rad 超过 {PATH_TOLERANCE[1]}"
    )
    positions = _interpolated_arm_plan(planner, result, q_start)
    end_error = (_tool_position(planner, positions[-1:])[0] - (p0 + offsets[-1])).norm().item()
    assert end_error < FINAL_TOLERANCE[0], f"末点位置误差 {end_error:.4f} m 超过终点容差"
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(
        f"waypoints plan {elapsed * 1000:.0f} ms "
        f"path_err={result.path_position_error.max().item():.4g} end_err={end_error:.4g}"
    )


@pytest.fixture(scope="module")
def batch_planner(backend_installed):
    from cannrobo.batch_motion_planner import BatchMotionPlanner

    t0 = time.perf_counter()
    planner = BatchMotionPlanner(_planner_config(max_batch_size=BATCH_SIZE))
    planner.warmup(enable_graph=False, num_warmup_iterations=1)
    print(f"batch planner init+warmup {time.perf_counter() - t0:.1f} s on {DEVICE}")
    return planner


def _batch_end_positions(planner, result) -> torch.Tensor:
    """批量结果的每个问题插值轨迹末点 ``[B, dof]``（按 ``interpolated_last_tstep`` 截取）。"""
    trajectory = result.interpolated_trajectory
    last = result.interpolated_last_tstep.reshape(-1)
    assert trajectory.position.shape[0] == BATCH_SIZE and last.shape[0] == BATCH_SIZE
    assert trajectory.position.device.type == DEVICE.type
    arm = [trajectory.joint_names.index(name) for name in planner.joint_names]
    ends = []
    for b in range(BATCH_SIZE):
        n = int(last[b])
        assert n > 1, f"问题 {b} 的插值轨迹为空"
        segment = trajectory.position[b, 0, :n][:, arm]
        assert torch.isfinite(segment).all(), f"问题 {b} 的插值轨迹含非有限值"
        ends.append(segment[-1])
    return torch.stack(ends)


def test_batch_motion_planner(batch_planner, warp_launch_counter) -> None:
    """``BatchMotionPlanner``：两个问题并行的 plan_cspace 与 plan_pose 都成功且各自到达目标。"""
    from cannrobo.types import GoalToolPose, JointState

    q0 = batch_planner.default_joint_state.position.view(1, -1).repeat(BATCH_SIZE, 1).clone()
    starts = JointState.from_position(q0, joint_names=batch_planner.joint_names)
    goals = starts.clone()
    goals.position[0, 0] += 0.2
    goals.position[1, 0] -= 0.2

    t0 = time.perf_counter()
    result = batch_planner.plan_cspace(goals, starts)
    t_cspace = time.perf_counter() - t0
    assert result is not None and bool(result.success.all()), "批量 plan_cspace 失败"
    ends = _batch_end_positions(batch_planner, result)
    assert torch.allclose(ends, goals.position, atol=1e-3), "批量 plan_cspace 末点偏离各自目标"

    tool = batch_planner.compute_kinematics(goals).tool_poses
    goal_pose = GoalToolPose(
        batch_planner.tool_frames,
        tool.position.reshape(BATCH_SIZE, 1, 1, 1, 3).contiguous(),
        tool.quaternion.reshape(BATCH_SIZE, 1, 1, 1, 4).contiguous(),
    )
    t0 = time.perf_counter()
    result = batch_planner.plan_pose(goal_pose, starts)
    t_pose = time.perf_counter() - t0
    assert result is not None and bool(result.success.all()), "批量 plan_pose 失败"
    ends = _batch_end_positions(batch_planner, result)
    end_tool = batch_planner.compute_kinematics(
        JointState.from_position(ends, joint_names=batch_planner.joint_names)
    ).tool_poses.position.reshape(BATCH_SIZE, 3)
    errors = (end_tool - tool.position.reshape(BATCH_SIZE, 3)).norm(dim=-1)
    assert errors.max().item() < POSITION_TOLERANCE, f"批量 plan_pose 末端误差 {errors.tolist()}"
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(f"batch plan_cspace {t_cspace * 1000:.0f} ms, plan_pose {t_pose * 1000:.0f} ms")
