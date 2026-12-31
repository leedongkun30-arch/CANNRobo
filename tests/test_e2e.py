# SPDX-License-Identifier: Apache-2.0
"""端到端：注入 torch_ref 后端后，让上游 cuRobo 的公开 API 在非 CUDA 设备上跑通。

这是 Phase 1 的退出条件（见 docs/PLAN.md）：``InverseKinematics.solve_pose()`` 在 CPU 上
给出有效解。算子级对齐由 test_parity.py 负责，这里只看上游整条流水线能否串起来——
包括不走 ``backends`` 派发层的 Warp kernel。

需要在本环境安装上游 cuRobo（不带 CUDA extra）。缺失时报错，不 skip。
设备由 ``CANNROBO_DEVICE`` 控制，默认 ``cpu``。
"""

from __future__ import annotations

import os

import pytest
import torch

pytestmark = pytest.mark.e2e

DEVICE = torch.device(os.getenv("CANNROBO_DEVICE", "cpu"))


#: 设备 -> 后端名。compat 只从后端名得知目标设备（``resolve_device``），所以 MPS 上要装
#: ``mps`` 后端（算子仍委托 torch_ref），compat 才会把 Warp kernel 换成 torch 版；
#: cpu 上装 ``torch_ref``，不打 Warp 补丁，走上游 Warp CPU 路径。
BACKEND_FOR_DEVICE = {"cpu": "torch_ref", "mps": "mps", "npu": "ascend"}

#: pose 规划的位姿容差（米 / 弧度），显式传给 ``MotionPlannerCfg.create``，末点校验也用它。
POSITION_TOLERANCE = 0.005
ORIENTATION_TOLERANCE = 0.05

#: 时间最优重定时默认打开：IRLS 求解器（``timeopt_solver``）与路径采样
#: （``trajectory_timeopt``）都已由 ``install()`` 换成 torch 版。设
#: ``CANNROBO_E2E_TIMEOPT=0`` 可关掉，只跑 trajopt + 插值。
ENABLE_TIMEOPT = os.getenv("CANNROBO_E2E_TIMEOPT", "1") == "1"


@pytest.fixture(scope="module")
def backend_installed():
    """按目标设备注入后端。必须早于任何 cannrobo 功能模块的导入。"""
    import cannrobo

    if cannrobo.installed() is None:
        cannrobo.install(BACKEND_FOR_DEVICE[DEVICE.type])
    return cannrobo.installed()


def test_forward_kinematics(backend_installed) -> None:
    """FK 在目标设备上跑通，工具位姿形状正确且有限。"""
    from cannrobo.kinematics import Kinematics, KinematicsCfg
    from cannrobo.types import DeviceCfg, JointState

    config = KinematicsCfg.from_robot_yaml_file(
        "franka.yml", device_cfg=DeviceCfg(device=DEVICE, dtype=torch.float32)
    )
    robot = Kinematics(config)
    q = torch.zeros(4, robot.get_dof(), device=DEVICE, dtype=torch.float32)
    state = robot.compute_kinematics(JointState.from_position(q, joint_names=robot.joint_names))

    position = state.tool_poses.position
    assert position.device.type == DEVICE.type
    assert torch.isfinite(position).all()


def test_inverse_kinematics_single_pose(backend_installed) -> None:
    """单目标 IK：Phase 1 退出条件。"""
    from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from cannrobo.types import DeviceCfg, GoalToolPose, Pose

    config = InverseKinematicsCfg.create(
        robot="franka.yml",
        num_seeds=8,
        device_cfg=DeviceCfg(device=DEVICE, dtype=torch.float32),
        use_cuda_graph=False,
    )
    ik = InverseKinematics(config)
    goal = Pose(
        position=torch.tensor([[0.4, 0.0, 0.4]], device=DEVICE, dtype=torch.float32),
        quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE, dtype=torch.float32),
    )
    result = ik.solve_pose(GoalToolPose.from_poses({ik.tool_frames[0]: goal}, num_goalset=1))

    assert bool(result.success.any()), "IK 未找到解"
    assert result.position_error.min().item() < 5e-3, "位置误差超过 5 mm"


@pytest.mark.skipif(DEVICE.type != "mps", reason="MPS 的 IK rollout 延迟分配")
@pytest.mark.parametrize("solve_easy_first", [False, True])
def test_ik_particle_rollout_after_early_exit(backend_installed, solve_easy_first) -> None:
    """相同 solver 先靠 LM 成功，再强制进入 MPPI，两次都要求解成功。"""
    from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from cannrobo.types import DeviceCfg, GoalToolPose, Pose

    cfg = InverseKinematicsCfg.create(
        robot="franka.yml",
        num_seeds=8,
        max_batch_size=2,
        device_cfg=DeviceCfg(device=DEVICE),
        use_cuda_graph=False,
    )
    ik = InverseKinematics(cfg)
    goal = GoalToolPose.from_poses(
        {
            ik.tool_frames[0]: Pose(
                position=torch.tensor([[0.4, 0.0, 0.4]] * 2, device=DEVICE),
                quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device=DEVICE),
            )
        },
        num_goalset=1,
    )
    particle = ik.optimizer.optimizers[0]._core
    rollout = particle.rollout_fn
    initial_size = rollout.batch_size
    if solve_easy_first:
        assert ik.solve_pose(goal).success.all()
        assert rollout.batch_size == initial_size < particle.total_num_particles
    cfg.exit_early = False
    assert ik.solve_pose(goal).success.all()
    assert rollout.batch_size == particle.total_num_particles
    particle.update_num_problems(2)
    assert rollout.batch_size == 2 * particle.config.num_particles


def _plan_pose_config(enable_timeopt: bool, enable_inverse_dynamics: bool):
    """pose 规划配置：PRM 图规划器（RRT 自带 CUDA 模板 kernel，不在本阶段范围）。"""
    from cannrobo.motion_planner import MotionPlannerCfg
    from cannrobo.types import DeviceCfg

    return MotionPlannerCfg.create(
        robot="franka.yml",
        scene_model="collision_test.yml",
        graph_planner_algorithm="prm",
        enable_inverse_dynamics=enable_inverse_dynamics,
        enable_timeopt=enable_timeopt,
        position_tolerance=POSITION_TOLERANCE,
        orientation_tolerance=ORIENTATION_TOLERANCE,
        use_cuda_graph=False,
        device_cfg=DeviceCfg(device=DEVICE, dtype=torch.float32),
    )


def _assert_within_limits(name: str, values: torch.Tensor, limits: torch.Tensor) -> None:
    """``values [T, dof]`` 逐关节落在 ``limits [2, dof]``（下限、上限）之内。"""
    assert torch.isfinite(values).all(), f"{name} 含非有限值"
    lower, upper = limits[0].to(values.device), limits[1].to(values.device)
    low = (values - lower[None]).amin(0)
    high = (upper[None] - values).amin(0)
    assert bool((low >= 0).all() and (high >= 0).all()), (
        f"{name} 超出模型限：最大越下限 {(-low).clamp(min=0).max().item():.4g}，"
        f"最大越上限 {(-high).clamp(min=0).max().item():.4g}"
    )


def _check_retimed_plan(planner, result, plan, arm: list[int], enable_inverse_dynamics: bool):
    """时间最优重定时后的轨迹：时长 > 0，速度/加速度/加加速度（以及力矩）在模型限内。

    限值从 ``planner`` 的运动学模型读（``joint_limits``，形状 ``[2, dof]``），不硬编码。
    """
    from cannrobo.types import JointState

    limits = planner.kinematics.config.kinematics_config.joint_limits
    duration = result.timeopt_duration
    assert duration is not None, "开启 timeopt 后结果应带 timeopt_duration"
    assert torch.isfinite(duration).all() and bool((duration > 0).all()), (
        f"重定时时长无效：{duration}"
    )
    assert plan.dt is not None and float(plan.dt.min()) > 0, "重定时轨迹缺少正的采样间隔"
    steps = plan.position.shape[-2]
    assert float((plan.dt * (steps - 1)).max()) > 0, "重定时轨迹时长不为正"

    for name in ("velocity", "acceleration", "jerk"):
        values = getattr(plan, name)
        assert values is not None, f"重定时轨迹缺少 {name}"
        _assert_within_limits(name, values[0][:, arm], getattr(limits, name))

    if enable_inverse_dynamics:
        # 与上游 TrajectoryTimeOpt.__init__ 同样的方式从运动学模型构造逆动力学
        # （默认重力，与 solver_timeopt 在 transition model 不带动力学时的取值一致）。
        from cannrobo._src.robot.dynamics.dynamics import Dynamics
        from cannrobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg

        kinematics_cfg = planner.kinematics.config
        dynamics = Dynamics(
            DynamicsCfg(kinematics_cfg.kinematics_config, kinematics_cfg.device_cfg, [0.0, 0.0, -9.81])
        )
        assert limits.effort is not None, "模型没有 effort 限，无法校验力矩"
        state = JointState(
            position=plan.position[0][:, arm].contiguous(),
            velocity=plan.velocity[0][:, arm].contiguous(),
            acceleration=plan.acceleration[0][:, arm].contiguous(),
        )
        dynamics.setup_batch_size(steps)
        torque = dynamics.compute_inverse_dynamics(state)
        _assert_within_limits("torque", torque, limits.effort)


@pytest.mark.parametrize(
    "enable_inverse_dynamics", [False, True], ids=["kinematic", "inverse_dynamics"]
)
def test_plan_pose(backend_installed, enable_inverse_dynamics: bool) -> None:
    """完整 pose 规划（IK + 图规划 + 轨迹优化 + 时间最优重定时 + 插值）在目标设备上跑通。

    流程照上游 ``examples/getting_started/motion_planning.py::pose_planning_example``：
    默认关节位形出发，目标是第 0 关节偏 0.2 rad 后的工具位姿，场景里有
    ``collision_test.yml`` 的长方体障碍。断言规划成功、轨迹有限、插值轨迹可用、
    末点位姿误差在规划器容差内；开启 timeopt 时再查时长与关节限
    （开启逆动力学时还查力矩在 effort 限内）。Phase 2 退出条件。
    """
    from cannrobo.motion_planner import MotionPlanner
    from cannrobo.types import JointState

    planner = MotionPlanner(_plan_pose_config(ENABLE_TIMEOPT, enable_inverse_dynamics))
    planner.warmup(enable_graph=True, num_warmup_iterations=1)

    q_start = JointState.from_position(
        planner.default_joint_state.position.unsqueeze(0), joint_names=planner.joint_names
    )
    q_goal = q_start.clone()
    q_goal.position[:, 0] += 0.2
    goal_pose = planner.compute_kinematics(q_goal).tool_poses.as_goal()

    result = planner.plan_pose(goal_pose, q_start, max_attempts=1, enable_graph_attempt=0)

    assert result is not None, "plan_pose 返回 None"
    assert bool(result.success.any()), f"pose 规划失败：{result.status}"
    assert result.js_solution is not None and torch.isfinite(result.js_solution.position).all(), (
        "优化轨迹含非有限值"
    )

    plan = result.get_interpolated_plan()
    # 上游返回 [batch, seed, horizon, dof]（单个 batch、单个 seed），照例子取 [:, 0]。
    assert plan.position.ndim == 4, f"插值轨迹维度 {plan.position.shape}"
    plan = plan[:, 0]
    assert plan.position.shape[0] == 1 and plan.position.shape[-2] > 1, "插值轨迹为空"
    assert plan.position.device.type == DEVICE.type
    assert torch.isfinite(plan.position).all(), "插值轨迹含非有限值"
    # 插值轨迹是全自由度（含锁定/夹爪关节），按关节名取出规划关节再和起点比。
    arm = [plan.joint_names.index(name) for name in q_start.joint_names]
    assert torch.allclose(
        plan.position[0, 0, arm], q_start.position[0], atol=1e-4
    ), "插值轨迹起点不是起始位形"

    # 末点位姿误差：用规划器自己的 FK 复算，容差取配置的 position/orientation_tolerance。
    goal_tool = planner.compute_kinematics(q_goal).tool_poses
    end_state = JointState.from_position(plan.position[:, -1, arm], joint_names=q_start.joint_names)
    end_tool = planner.compute_kinematics(end_state).tool_poses
    position_error = (end_tool.position - goal_tool.position).norm(dim=-1)
    assert position_error.max().item() < POSITION_TOLERANCE, (
        f"末点位置误差 {position_error.max().item():.4f} m 超过 {POSITION_TOLERANCE}"
    )
    # 姿态误差取两四元数间的旋转角 2·acos(|<q1, q2>|)，单位弧度。
    quat_dot = (end_tool.quaternion * goal_tool.quaternion).sum(-1).abs().clamp(max=1.0)
    rotation_error = 2.0 * torch.acos(quat_dot)
    assert rotation_error.max().item() < ORIENTATION_TOLERANCE, (
        f"末点姿态误差 {rotation_error.max().item():.4f} rad 超过 {ORIENTATION_TOLERANCE}"
    )
    if ENABLE_TIMEOPT:
        _check_retimed_plan(planner, result, plan, arm, enable_inverse_dynamics)
    # 完整三次样条 + 样条插值：走 SplineTrajectory 的设备守卫与注入的 interpolate_spline。
    spline = result.get_trajectory()
    assert spline.control_points.device.type == DEVICE.type
    sampled = spline.interpolate(0.05)
    assert sampled.position.ndim == 3 and sampled.position.shape[-2] > 1, "样条插值为空"
    assert torch.isfinite(sampled.position).all(), "样条插值含非有限值"
    assert torch.allclose(
        sampled.position[0, 0], q_start.position[0], atol=1e-4
    ), "样条插值起点不是起始位形"
    assert torch.allclose(
        sampled.position[0, -1], plan.position[0, -1, arm], atol=1e-3
    ), "样条插值终点与插值轨迹终点不一致"

    print(
        f"plan_pose timeopt={ENABLE_TIMEOPT} inverse_dynamics={enable_inverse_dynamics} "
        f"solve_time={result.solve_time * 1000.0:.1f} ms "
        f"timeopt_time={getattr(result, 'timeopt_time', 0.0) * 1000.0:.1f} ms "
        f"source={result.trajectory_source}"
    )


@pytest.fixture
def warp_launch_counter(monkeypatch):
    """统计本测试期间 ``wp.launch``/``wp.launch_tiled`` 的调用次数。

    Warp 只有 cpu/cuda 设备：mps 等设备上 compat 已把 Warp kernel 换成 ``warp_ref`` 的 torch 版，
    任何一次 launch 都说明有 kernel 漏替换（在 mps 上会直接报错或静默回落到 cpu 张量）。
    用 :func:`assert_no_warp_launch_on_non_warp_device` 收尾。
    """
    import warp as wp

    counts = {"launch": 0, "launch_tiled": 0}
    for name in counts:
        orig = getattr(wp, name)

        def wrapped(*args, _orig=orig, _name=name, **kwargs):
            counts[_name] += 1
            return _orig(*args, **kwargs)

        monkeypatch.setattr(wp, name, wrapped)
    return counts


def assert_no_warp_launch_on_non_warp_device(counts: dict[str, int]) -> None:
    """目标设备不是 cpu/cuda 时，要求 0 次 Warp launch；cpu 上走上游 Warp，不限制。"""
    if DEVICE.type in ("cpu", "cuda"):
        return
    assert counts["launch"] == 0 and counts["launch_tiled"] == 0, (
        f"{DEVICE} 上发生了 Warp launch：{counts}，有 Warp kernel 没有被 warp_ref 替换"
    )


#: 网格障碍：trimesh 生成的 icosphere，半径 5 cm。
MESH_OBSTACLE_RADIUS = 0.05


def _mesh_scene_model(center: list[float]) -> dict:
    """``collision_test.yml`` 的长方体 + 一个放在 ``center`` 的 icosphere 网格（顶点/面内联）。"""
    import trimesh

    ball = trimesh.creation.icosphere(subdivisions=2, radius=MESH_OBSTACLE_RADIUS)
    return {
        "cuboid": {
            "table": {"dims": [1.4, 1.4, 0.05], "pose": [0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0]},
        },
        "mesh": {
            "ball": {
                "pose": [*center, 1.0, 0.0, 0.0, 0.0],
                "vertices": ball.vertices.astype("float32").tolist(),
                "faces": ball.faces.astype("int32").reshape(-1).tolist(),
            }
        },
    }


#: 网格障碍测试的目标：起点工具位姿沿 +Y 平移的距离，网格球放在平移路径的中点。
MESH_GOAL_OFFSET_Y = 0.3


def test_plan_pose_mesh_obstacle(backend_installed, warp_launch_counter) -> None:
    """带网格障碍的 pose 规划：icosphere 挡在起点与目标工具位置连线的中点上，规划成功并绕开它。

    网格障碍走上游 ``MeshData``（Warp ``wp.Mesh`` / ``mesh_query_point``）；非 Warp 设备上由
    compat 注入 ``warp_ref.mesh`` 的 torch 版（``MeshData.__post_init__``/``_load_mesh_to_warp``
    与 ``WarpMeshQuery``），场景碰撞的 mesh 分支在 ``warp_ref.scene_collision`` 内部接上。
    目标是起点工具位姿沿 +Y 平移 0.3 m（姿态不变）。断言：规划成功、末点位置在容差内、插值轨迹上
    工具中心始终在球外（直线路径会穿过球心，所以必须绕行）。
    """
    from cannrobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from cannrobo.types import DeviceCfg, GoalToolPose, JointState

    device_cfg = DeviceCfg(device=DEVICE, dtype=torch.float32)
    # 先用无障碍的规划器算起点工具位姿，再据此摆目标与网格。
    probe = MotionPlanner(
        MotionPlannerCfg.create(
            robot="franka.yml",
            graph_planner_algorithm="prm",
            use_cuda_graph=False,
            device_cfg=device_cfg,
        )
    )
    q_start = JointState.from_position(
        probe.default_joint_state.position.unsqueeze(0), joint_names=probe.joint_names
    )
    start_tool = probe.compute_kinematics(q_start).tool_poses
    start_position = start_tool.position.reshape(3).clone()
    quaternion = start_tool.quaternion.reshape(4).clone()
    probe.destroy()
    offset = torch.tensor([0.0, MESH_GOAL_OFFSET_Y, 0.0], device=DEVICE)
    goal_position = start_position + offset
    center = (start_position + 0.5 * offset).tolist()
    goal = GoalToolPose(
        probe.tool_frames,
        goal_position.view(1, 1, 1, 1, 3).contiguous(),
        quaternion.view(1, 1, 1, 1, 4).contiguous(),
    )

    planner = MotionPlanner(
        MotionPlannerCfg.create(
            robot="franka.yml",
            scene_model=_mesh_scene_model(center),
            graph_planner_algorithm="prm",
            enable_timeopt=ENABLE_TIMEOPT,
            position_tolerance=POSITION_TOLERANCE,
            orientation_tolerance=ORIENTATION_TOLERANCE,
            use_cuda_graph=False,
            device_cfg=device_cfg,
        )
    )
    planner.warmup(enable_graph=True, num_warmup_iterations=1)
    result = planner.plan_pose(goal, q_start, max_attempts=2, enable_graph_attempt=0)
    assert result is not None and bool(result.success.any()), "带网格障碍的 pose 规划失败"

    plan = result.get_interpolated_plan()[:, 0]
    assert plan.position.device.type == DEVICE.type and torch.isfinite(plan.position).all()
    arm = [plan.joint_names.index(name) for name in q_start.joint_names]
    positions = plan.position[0][:, arm]
    tool = planner.compute_kinematics(
        JointState.from_position(positions, joint_names=q_start.joint_names)
    ).tool_poses
    tool_position = tool.position.reshape(positions.shape[0], 3)
    end_error = (tool_position[-1] - goal_position).norm().item()
    assert end_error < POSITION_TOLERANCE, f"末点位置误差 {end_error:.4f} m 超过容差"
    clearance = (tool_position - torch.tensor(center, device=DEVICE)).norm(dim=-1).min().item()
    assert clearance > MESH_OBSTACLE_RADIUS, (
        f"插值轨迹上工具中心离网格球心最近 {clearance:.4f} m，进入了半径 {MESH_OBSTACLE_RADIUS} 的球"
    )
    assert_no_warp_launch_on_non_warp_device(warp_launch_counter)
    print(f"plan_pose mesh obstacle device={DEVICE} solve_time={result.solve_time * 1000:.0f} ms clearance={clearance:.3f}")
