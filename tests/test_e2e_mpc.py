# SPDX-License-Identifier: Apache-2.0
"""端到端：上游 ``ModelPredictiveControl`` 在非 CUDA 设备上跑通并收敛。

流程照上游 ``examples/getting_started/reactive_control.py``：默认位形出发，目标是当前工具位姿
沿 +Y 偏 0.2 m，每步 ``optimize_action_sequence`` 后取当前状态边界样本之后的下一条命令
（``action_sequence[:, 1]``）回灌为当前状态——即假定机器人精确执行命令（例子里用
``JointTargetServo`` 模拟一个有滞后的伺服，这里不引入伺服动态，只看 MPC 本身的收敛）。
与例子的另一处差别：例子用 ``update_goal_tool_poses_with_graph_seed``（IK + RRT + B 样条种子），
RRT 自带 CUDA kernel（compat 已在配置入口禁用），这里改用上游提供的
``update_goal_tool_poses(..., run_ik=False)`` 只设笛卡尔目标——这正是上游图种子失败时的
回退路径。``use_cuda_graph`` 关闭。

设备由 ``CANNROBO_DEVICE`` 控制，默认 ``cpu``。
"""

from __future__ import annotations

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

#: 控制步数与目标偏移。cpu 上每步约 2.5 s（200 次 warm-start 迭代），30 步内误差从 0.2 m 收到 1 cm 内。
NUM_STEPS = 30
GOAL_OFFSET_Y = 0.2
#: 末端误差上限：至少比初始 0.2 m 下降一个数量级。
FINAL_POSITION_ERROR = 0.02


def _state(position: torch.Tensor, joint_names: list[str], velocity=None, acceleration=None):
    """带零速度/加速度的关节状态（同上游例子的 ``_make_joint_state``）。"""
    from cannrobo.types import JointState

    state = JointState.from_position(position, joint_names=joint_names)
    state.velocity = torch.zeros_like(position) if velocity is None else velocity
    state.acceleration = torch.zeros_like(position) if acceleration is None else acceleration
    return state


def test_mpc_tracks_offset_pose(backend_installed, warp_launch_counter) -> None:
    """MPC 若干步后末端位姿误差显著下降，动作序列有限且在关节限内。"""
    from cannrobo.model_predictive_control import ModelPredictiveControl, ModelPredictiveControlCfg
    from cannrobo.types import DeviceCfg, GoalToolPose

    config = ModelPredictiveControlCfg.create(
        robot="franka.yml",
        scene_model="collision_table.yml",
        use_cuda_graph=False,
        optimization_dt=0.025,
        interpolation_steps=4,
        num_seeds=1,
        device_cfg=DeviceCfg(device=DEVICE, dtype=torch.float32),
    )
    mpc = ModelPredictiveControl(config)
    limits = mpc.kinematics.get_joint_limits()

    current = _state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
    mpc.setup(current)

    goal_poses = mpc.compute_kinematics(current).tool_poses.to_dict()
    target_link = mpc.tool_frames[0]
    goal_poses[target_link].position[..., 1] += GOAL_OFFSET_Y
    goal = GoalToolPose.from_poses(goal_poses, ordered_tool_frames=mpc.tool_frames, num_goalset=1)
    assert goal.position.device.type == DEVICE.type
    # 上游：MPC 状态带控制步长 dt，IK 会把它当成单步速度上限，0.2 m 外的目标 IK 必然不成立
    # （图种子路径也因此先清掉 dt）。这里只设笛卡尔目标，由 MPC 的位姿代价驱动。
    assert mpc.update_goal_tool_poses(goal, run_ik=False) is True
    goal_position = goal.position.reshape(-1, 3)[0]

    def position_error(state) -> float:
        tool = mpc.compute_kinematics(state).tool_poses.position.reshape(-1, 3)[0]
        return float((tool - goal_position).norm())

    errors = [position_error(current)]
    assert abs(errors[0] - GOAL_OFFSET_Y) < 1e-4, "初始误差应等于目标偏移"
    step_times = []
    successes = []
    for _ in range(NUM_STEPS):
        t0 = time.perf_counter()
        result = mpc.optimize_action_sequence(current)
        step_times.append(time.perf_counter() - t0)
        actions = result.action_sequence
        assert actions is not None and actions.position.shape[1] > 0, "MPC 没有返回动作序列"
        assert actions.position.device.type == DEVICE.type
        for name in ("position", "velocity", "acceleration"):
            assert torch.isfinite(getattr(actions, name)).all(), f"动作序列 {name} 含非有限值"
        _assert_within_limits("action position", actions.position[0], limits.position)
        successes.append(bool(result.success.all()))
        # 第 0 个样本是当前状态边界，第 1 个是下一条命令；detach 断开与上一步优化图的联系。
        current = _state(
            actions.position[:, 1, :].detach().clone(),
            mpc.joint_names,
            velocity=actions.velocity[:, 1, :].detach().clone(),
            acceleration=actions.acceleration[:, 1, :].detach().clone(),
        )
        errors.append(position_error(current))

    assert all(torch.isfinite(torch.tensor(errors))), "末端误差含非有限值"
    assert errors[-1] < FINAL_POSITION_ERROR, (
        f"{NUM_STEPS} 步后末端位置误差 {errors[-1]:.4f} m 未降到 {FINAL_POSITION_ERROR}"
    )
    assert errors[-1] < errors[NUM_STEPS // 2] < errors[0], f"误差没有持续下降：{errors}"
    # 收敛后的步必须可行（碰撞/关节限/动力学约束全部满足）；过渡阶段允许个别步报不可行。
    assert all(successes[-5:]), f"末 5 步有不可行的 MPC 步：{successes}"
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(
        f"mpc device={DEVICE} steps={NUM_STEPS} error {errors[0]:.4f} -> {errors[-1]:.4f} m, "
        f"step time first={step_times[0] * 1000:.0f} ms "
        f"median={sorted(step_times)[len(step_times) // 2] * 1000:.0f} ms, "
        f"feasible steps {sum(successes)}/{NUM_STEPS}, errors={[round(e, 4) for e in errors]}"
    )
