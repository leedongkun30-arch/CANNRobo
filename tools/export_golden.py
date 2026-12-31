#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""在 H200 上导出 golden 数据。

需要一台装好上游 cuRobo 的 CUDA 机器。导出的数据连同上游 commit hash 一起存档，
上游版本变了就要重新导出。

用法：

    python tools/export_golden.py --robot franka --mode pose --out golden/franka_pose
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def upstream_commit() -> str | None:
    """返回已安装 cuRobo 的 git commit，取不到则返回 None。"""
    try:
        import cannrobo

        repo = Path(cannrobo.upstream.__file__).resolve().parent.parent
    except ImportError:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="franka", help="robot 配置名，如 franka、ur5e、g1")
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "fk", "selfcoll", "dyn", "ik", "ik_goalset", "ik_collision", "pose"],
        help="录制哪种工作负载，默认全部",
    )
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument(
        "--max-per-op", type=int, default=3, help="每个算子最多录几次（默认 3）"
    )
    parser.add_argument(
        "--no-inverse-dynamics",
        action="store_true",
        help="关掉逆动力学，对应 Phase 1-3 的配置",
    )
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("错误：需要 CUDA 设备。本脚本只能在基线机上跑。", file=sys.stderr)
        return 1

    from cannrobo.golden import record

    out = Path(args.out)
    with record(out, max_per_op=args.max_per_op) as counts:
        _run_workload(args)

    commit = upstream_commit()
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "upstream_commit": commit,
                "robot": args.robot,
                "mode": args.mode,
                "inverse_dynamics": not args.no_inverse_dynamics,
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "ops": dict(sorted((k, v) for k, v in counts.items() if "|" not in k)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    total = sum(v for k, v in counts.items() if "|" not in k)
    n_ops = sum(1 for k in counts if "|" not in k)
    print(f"录制了 {total} 次调用，覆盖 {n_ops} 个算子 -> {out}")
    if commit is None:
        print("警告：取不到上游 commit hash，请手动记录在 provenance.json 里")
    return 0


def _run_workload(args: argparse.Namespace) -> None:
    """跑目标工作负载，触发需要录制的 kernel。

    每个子负载都是独立的 try 块：一个失败不影响其他负载继续录。
    失败会打印出来，不会静默跳过。
    """
    robot_file = args.robot if args.robot.endswith(".yml") else f"{args.robot}.yml"
    modes = (
        ["fk", "selfcoll", "dyn", "ik", "ik_goalset", "ik_collision", "pose"]
        if args.mode == "all"
        else [args.mode]
    )

    failures: list[tuple[str, str]] = []
    for mode in modes:
        print(f"--- 录制 {mode}")
        try:
            _WORKLOADS[mode](robot_file, args)
        except Exception as error:  # noqa: BLE001 — 单个负载失败不该中断整轮导出
            print(f"    失败：{type(error).__name__}: {error}", file=sys.stderr)
            failures.append((mode, f"{type(error).__name__}: {error}"))

    if failures:
        print(f"\n{len(failures)}/{len(modes)} 个负载失败：", file=sys.stderr)
        for mode, message in failures:
            print(f"  {mode}: {message}", file=sys.stderr)


def _workload_fk(robot_file: str, args: argparse.Namespace) -> None:
    """FK：单次 + 批量 + 可微（触发 kinematics 前向与反向）。"""
    import torch
    from cannrobo.kinematics import Kinematics, KinematicsCfg
    from cannrobo.types import JointState

    robot = Kinematics(KinematicsCfg.from_robot_yaml_file(robot_file))
    dof = robot.get_dof()

    for batch in (1, 64):
        q = torch.rand(batch, dof, device="cuda", dtype=torch.float32)
        robot.compute_kinematics(JointState.from_position(q, joint_names=robot.joint_names))

    # 可微 FK，触发 kinematics 反向和雅可比反向
    q = torch.rand(8, dof, device="cuda", dtype=torch.float32, requires_grad=True)
    state = robot.compute_kinematics(JointState.from_position(q, joint_names=robot.joint_names))
    # 用随机权重而不是 .sum()：sum 的广播梯度 stride 为 0，上游的连续性检查会拒绝
    weight = torch.rand_like(state.tool_poses.position)
    (state.tool_poses.position * weight).sum().backward()

    # 反传经过工具雅可比，触发 launch_kinematics_jacobian_backward
    robot_jac = Kinematics(KinematicsCfg.from_robot_yaml_file(robot_file), compute_jacobian=True)
    q = torch.rand(8, dof, device="cuda", dtype=torch.float32, requires_grad=True)
    state = robot_jac.compute_kinematics(
        JointState.from_position(q, joint_names=robot_jac.joint_names)
    )
    jac_weight = torch.rand_like(state.tool_jacobians)
    (state.tool_jacobians * jac_weight).sum().backward()


def _workload_selfcoll(robot_file: str, args: argparse.Namespace) -> None:
    """随机构型直接打自碰撞算子：三种 reduction × 是否算梯度。

    规划负载里自碰撞多半无穿透且 compute_grad=False，覆盖不到距离公式和梯度；
    随机关节角大概率自碰撞，这里保证录到带穿透、带梯度的用例。
    """
    import torch
    from cannrobo._src.curobolib.cuda_ops.geometry import SelfCollisionDistance
    from cannrobo.kinematics import Kinematics, KinematicsCfg
    from cannrobo.types import JointState

    robot = Kinematics(KinematicsCfg.from_robot_yaml_file(robot_file))
    cfg = robot.get_self_collision_config()
    batch = 16
    q = torch.rand(batch, robot.get_dof(), device="cuda", dtype=torch.float32) * 6.0 - 3.0
    spheres = robot.compute_kinematics(
        JointState.from_position(q, joint_names=robot.joint_names)
    ).robot_spheres  # (batch, 1, n, 4)
    _, horizon, n_spheres, _ = spheres.shape
    n_pairs = cfg.collision_pairs.shape[0]
    weight = torch.tensor(1.0, device="cuda", dtype=torch.float32)

    modes = [(False, False), (True, False), (False, True)]  # global-max / sum / per-sphere
    for sum_collisions, per_sphere in modes:
        for compute_grad in (False, True):
            out_distance = torch.zeros(batch, horizon, 1, device="cuda", dtype=torch.float32)
            out_grad = torch.zeros(batch, horizon, n_spheres, 4, device="cuda", dtype=torch.float32)
            pair_distance = torch.zeros(batch * horizon, n_pairs, device="cuda", dtype=torch.float32)
            sparse = torch.zeros(batch, horizon, n_spheres, device="cuda", dtype=torch.uint8)
            store_pair = not (sum_collisions or per_sphere)
            SelfCollisionDistance.apply(
                spheres.detach().clone().requires_grad_(compute_grad),
                out_distance,
                out_grad,
                pair_distance,
                sparse,
                weight,
                cfg.sphere_padding,
                cfg.collision_pairs,
                cfg.max_threads_per_block,
                store_pair,
                compute_grad,
                sum_collisions,
                per_sphere,
            )


def _workload_dyn(robot_file: str, args: argparse.Namespace) -> None:
    """随机构型直接打逆动力学：RNEA 前向 + 反向、CRBA 前向 + 反向，带与不带负载。

    规划负载只在无梯度的时间最优重定时里调 RNEA 前向（``save_for_backward=False``），
    录不到 rnea_backward 与 CRBA。这里用上游 ``Dynamics`` 的公开入口，在关节限内随机
    q/qd/qdd 上调用并 ``.backward()``；负载分两种：工具 link 上带梯度的外力 ``f_ext``
    （触发 ``grad_f_ext`` 与固定 link 投影），以及末端 link 质量加大（``update_link_mass``）。
    """
    import torch
    from cannrobo._src.robot.dynamics.dynamics import Dynamics
    from cannrobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
    from cannrobo._src.state.state_joint import JointState
    from cannrobo._src.types.device_cfg import DeviceCfg
    from cannrobo.kinematics import KinematicsCfg

    device_cfg = DeviceCfg()
    kp = KinematicsCfg.from_robot_yaml_file(robot_file, device_cfg=device_cfg).kinematics_config
    dynamics = Dynamics(DynamicsCfg(kinematics_config=kp, device_cfg=device_cfg))
    batch, dof = 16, kp.num_dof
    dynamics.setup_batch_size(batch_size=batch)

    lower, upper = kp.joint_limits.position[0], kp.joint_limits.position[1]
    generator = torch.Generator(device="cuda").manual_seed(0)

    def _rand(scale: float) -> torch.Tensor:
        return torch.rand(batch, dof, device="cuda", dtype=torch.float32, generator=generator) * scale

    def _state() -> JointState:
        q = lower + _rand(1.0) * (upper - lower)
        return JointState(
            position=q.requires_grad_(True),
            velocity=(_rand(4.0) - 2.0).requires_grad_(True),
            acceleration=(_rand(10.0) - 5.0).requires_grad_(True),
        )

    def _run(f_ext: torch.Tensor | None) -> None:
        state = _state()
        tau = dynamics.compute_inverse_dynamics(state, f_ext=f_ext)
        (tau * torch.rand_like(tau)).sum().backward()
        q = state.position.detach().clone().requires_grad_(True)
        mass_matrix = dynamics.compute_mass_matrix(q)
        (mass_matrix * torch.rand_like(mass_matrix)).sum().backward()

    # 无负载
    _run(None)
    # 负载 1：工具 link 上的外力/力矩（带梯度），其余 link 为零
    tool_idx = kp.link_name_to_idx_map[kp.tool_frames[0]]
    f_ext = torch.zeros(batch, kp.num_links, 6, device="cuda", dtype=torch.float32)
    f_ext[:, tool_idx] = torch.rand(batch, 6, device="cuda", generator=generator) * 10.0 - 5.0
    _run(f_ext.requires_grad_(True))
    # 负载 2：末端 link 质量加大（改惯性参数，折叠后的模型随之刷新）
    dynamics.update_link_mass(kp.tool_frames[0], float(kp.link_masses_com[tool_idx, 3]) + 1.5)
    _run(None)


def _workload_ik(robot_file: str, args: argparse.Namespace) -> None:
    """单目标 IK 与批量 IK（触发 L-BFGS、线搜索、自碰撞）。"""
    import torch
    from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from cannrobo.types import GoalToolPose, Pose

    # 单目标
    ik = InverseKinematics(
        InverseKinematicsCfg.create(robot=robot_file, num_seeds=32)
    )
    target = ik.tool_frames[0]
    goal = Pose(
        position=torch.tensor([[0.4, 0.0, 0.4]], device="cuda", dtype=torch.float32),
        quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32),
    )
    ik.solve_pose(GoalToolPose.from_poses({target: goal}, num_goalset=1))

    # 批量
    n_poses = 64
    ik_batch = InverseKinematics(
        InverseKinematicsCfg.create(
            robot=robot_file, num_seeds=32, max_batch_size=n_poses
        )
    )
    positions = torch.zeros(n_poses, 3, device="cuda", dtype=torch.float32)
    positions[:, 0] = torch.linspace(0.2, 0.8, n_poses)
    positions[:, 2] = 0.4
    quaternions = torch.zeros(n_poses, 4, device="cuda", dtype=torch.float32)
    quaternions[:, 0] = 1.0
    goals = Pose(position=positions, quaternion=quaternions)
    ik_batch.solve_pose(
        GoalToolPose.from_poses({ik_batch.tool_frames[0]: goals}, num_goalset=1)
    )


def _workload_ik_goalset(robot_file: str, args: argparse.Namespace) -> None:
    """goalset IK：一组候选位姿里任意一个可达即成功。"""
    import torch
    from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from cannrobo.types import GoalToolPose, Pose

    num_goalset = 8
    ik = InverseKinematics(
        InverseKinematicsCfg.create(
            robot=robot_file, num_seeds=32, max_goalset=num_goalset
        )
    )
    # GoalToolPose.from_poses 要求位置形状为 [batch * num_goalset, 3]
    positions = torch.zeros(num_goalset, 3, device="cuda", dtype=torch.float32)
    positions[:, 0] = torch.linspace(0.3, 0.6, num_goalset)
    positions[:, 2] = 0.4
    quaternions = torch.zeros(num_goalset, 4, device="cuda", dtype=torch.float32)
    quaternions[:, 0] = 1.0
    goals = Pose(position=positions, quaternion=quaternions)
    ik.solve_pose(
        GoalToolPose.from_poses({ik.tool_frames[0]: goals}, num_goalset=num_goalset)
    )


def _workload_ik_collision(robot_file: str, args: argparse.Namespace) -> None:
    """带场景碰撞的 IK（触发世界碰撞与自碰撞的多种 reduction 路径）。"""
    import torch
    from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from cannrobo.types import GoalToolPose, Pose

    ik = InverseKinematics(
        InverseKinematicsCfg.create(
            robot=robot_file,
            scene_model="collision_test.yml",
            num_seeds=32,
        )
    )
    goal = Pose(
        position=torch.tensor([[0.4, 0.0, 0.4]], device="cuda", dtype=torch.float32),
        quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda", dtype=torch.float32),
    )
    ik.solve_pose(GoalToolPose.from_poses({ik.tool_frames[0]: goal}, num_goalset=1))


def _workload_pose(robot_file: str, args: argparse.Namespace) -> None:
    """完整 pose 规划：IK -> RRT -> 轨迹优化 -> 时间最优重定时。"""
    from cannrobo.motion_planner import MotionPlanner, MotionPlannerCfg
    from cannrobo.types import JointState

    create_kwargs = {
        "robot": robot_file,
        "scene_model": "collision_test.yml",
        "graph_planner_algorithm": "rrt",
    }
    if args.no_inverse_dynamics:
        create_kwargs["enable_inverse_dynamics"] = False

    planner = MotionPlanner(MotionPlannerCfg.create(**create_kwargs))
    planner.warmup(enable_graph=True, num_warmup_iterations=5)

    q_start = JointState.from_position(
        planner.default_joint_state.position.unsqueeze(0),
        joint_names=planner.joint_names,
    )
    q_goal = q_start.clone()
    q_goal.position[:, 0] += 0.2
    goal_pose = planner.compute_kinematics(q_goal).tool_poses.as_goal()

    result = planner.plan_pose(goal_pose, q_start, max_attempts=1, enable_graph_attempt=0)
    if result is not None:
        # 触发 trajectory_timeopt 的 interpolate_spline
        result.get_interpolated_plan()

    # 关节空间规划走的是另一条种子路径
    planner.plan_cspace(q_goal, q_start, max_attempts=1)


#: 负载名 -> 实现。
_WORKLOADS = {
    "fk": _workload_fk,
    "selfcoll": _workload_selfcoll,
    "dyn": _workload_dyn,
    "ik": _workload_ik,
    "ik_goalset": _workload_ik_goalset,
    "ik_collision": _workload_ik_collision,
    "pose": _workload_pose,
}


if __name__ == "__main__":
    sys.exit(main())
