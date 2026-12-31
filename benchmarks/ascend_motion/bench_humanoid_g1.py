"""Matched Unitree G1 29-DoF Whole-Body Humanoid Benchmark (GPU CUDA vs Ascend 910B3 NPU).

Evaluates official NVIDIA cuRobo v0.9.0 `unitree_g1_29dof.yml` (29-DoF, 4 tool frames:
left_wrist_yaw_link, right_wrist_yaw_link, left_ankle_roll_link, right_ankle_roll_link;
35 collision links + self-collision + tabletop obstacle `collision_table.yml`):
  Suite 1: Multi-link Whole-Body Collision-Free IK (10 frozen single-query tasks, official ik_benchmark settings)
  Suite 2: Multi-link Whole-Body Collision-Free Batched IK (batch=16, 5 timed repeats)
  Suite 3: Whole-Body 29-DoF Collision-Free Motion Planning (10 frozen reaching tasks, MotionPlanner.plan_pose)
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch


def setup_backend(backend: str, use_graph: bool, use_triton_v2: bool, stack: ExitStack):
    import curobo.runtime as runtime

    runtime.torch_compile = False
    runtime.cuda_graphs = bool(use_graph)
    runtime.enable_cuda_event_timer = False

    if backend == "npu":
        import torch_npu  # noqa: F401
        torch.npu.set_device(0)
        torch.npu.matmul.allow_hf32 = False
        torch.npu.config.allow_internal_format = False
        device = torch.device("npu:0")
        sync = lambda: torch.npu.synchronize(device)
        dev_name = torch.npu.get_device_name(0)
    else:
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        sync = lambda: torch.cuda.synchronize(device)
        dev_name = torch.cuda.get_device_name(0)

    installed_hooks = []
    if backend == "npu":
        # Cache constant B-spline boundary matrix on device so NPUGraph capture never runs H2D new_tensor!
        try:
            from curobo._src.curobolib.cuda_ops import torch_bspline as _tb
            _bc_cache = {}
            def _cached_boundary_controls(state, row_indices, dt, degree, relative_boundary):
                position = state[0].reshape(-1, state[0].shape[-1]).index_select(0, row_indices)
                key = (position.device, position.dtype, int(degree), bool(relative_boundary))
                coeff_t = _bc_cache.get(key)
                if coeff_t is None:
                    coefficients = _tb._BOUNDARY[degree]
                    if degree == 3 and relative_boundary:
                        coefficients = (*coefficients[:2], (0.0, 0.0, 0.0, 1.0))
                    coeff_t = position.new_tensor(coefficients)
                    _bc_cache[key] = coeff_t
                fixed = position.new_zeros((position.shape[0], degree + 1, position.shape[-1]))
                if not relative_boundary:
                    fixed = fixed + position.unsqueeze(1)
                for order, (derivative, coeff) in enumerate(zip(state[1:], coeff_t), 1):
                    derivative = derivative.reshape(-1, derivative.shape[-1]).index_select(0, row_indices)
                    fixed = fixed + (derivative * dt[:, None].pow(order)).unsqueeze(1) * coeff.view(1, -1, 1)
                return position, fixed
            _tb._boundary_controls = _cached_boundary_controls
            installed_hooks.append("cached_bspline_boundary")
        except Exception:
            pass
    if backend == "npu" and use_triton_v2:
        from pathlib import Path as _P
        _kit = _P("<WORKSPACE_ROOT>/fast-prm-pilot120-910b-20261208-CX7yFA")
        _src = _kit / "data/curobo-v0.9.0-timeopt-study"
        for name, mod_name, fn_name, kwargs in (
            ("triton_v2_cuboid", "triton_v2_cuboid", "install_s1_collision", {"enable_batch_world": True}),
            ("triton_v2fast_bspline", "triton_v2fast_bspline", "install_s2_bspline_v090", {}),
            ("triton_v2_kinematics", "triton_v2_kinematics", "install_s2_kinematics", {}),
            ("triton_v2fast_rnea", "triton_v2fast_rnea", "install_s3_rnea_v090", {}),
            ("triton_v2fast_costs", "triton_v2fast_costs", "install_s3_costs_v090", {}),
            (
                "v2fast_npu_graph",
                "v2fast_npu_graph",
                "install_s4_npu_graph_and_lbfgs_v090",
                {"enable_graph": bool(use_graph), "enable_triton_lbfgs": True},
            ),
            ("v2_host_accel", "v2_host_accel", "install_wave3a_host_accel", {}),
            ("v2fast_fitter", "run_v2fast_stepwise", "install_v2fast_fitter", {"checkout": _src, "kit": _kit, "enable_graph": bool(use_graph)}),
        ):
            try:
                mod = __import__(mod_name)
                cm = getattr(mod, fn_name)(**kwargs)
                if hasattr(cm, "__enter__"):
                    stack.enter_context(cm)
                installed_hooks.append(name)
            except Exception as exc:
                installed_hooks.append(f"{name}_SKIP({type(exc).__name__}:{exc})")

    return device, sync, dev_name, installed_hooks


def build_ik_solver(device_cfg, batch_size: int, use_graph: bool, num_seeds: int = 16):
    from curobo._src.solver.solver_ik import IKSolver
    from curobo._src.solver.solver_ik_cfg import IKSolverCfg

    cfg = IKSolverCfg.create(
        robot="unitree_g1_29dof.yml",
        optimizer_configs=["ik/lbfgs_ik.yml"],
        metrics_rollout="metrics_base.yml",
        transition_model="ik/transition_ik.yml",
        scene_model="collision_table.yml",
        use_cuda_graph=use_graph,
        num_seeds=num_seeds,
        position_tolerance=0.005,
        optimizer_collision_activation_distance=0.0025,
        self_collision_check=True,
        device_cfg=device_cfg,
        override_iters_for_multi_link_ik=160,
        seed_solver_num_seeds=32,
        max_batch_size=batch_size,
        load_collision_spheres=True,
    )
    cfg.use_lm_seed = True
    return IKSolver(cfg)


def build_motion_planner(device_cfg, use_graph: bool, backend: str = "cuda", args=None):
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    cfg = MotionPlannerCfg.create(
        robot="unitree_g1_29dof.yml",
        scene_model="collision_table.yml",
        device_cfg=device_cfg,
        num_ik_seeds=16,
        num_trajopt_seeds=4,
        use_cuda_graph=use_graph,
        enable_timeopt=True,
        fit_graph_seed_to_bspline=True,
    )
    return MotionPlanner(cfg)


def sample_valid_configs(ik_solver, n: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    accepted = []
    count = 0
    for ratio in range(10, 101, 10):
        samples = ik_solver.sample_configs(max(n * 2, 32), rejection_ratio=ratio)
        if len(samples):
            chunk = samples[: n - count]
            accepted.append(chunk)
            count += len(chunk)
        if count >= n:
            return torch.cat(accepted, dim=0)[:n]
    raise RuntimeError(f"Only sampled {count}/{n} valid G1 configs")


def generate_or_load_tasks(tasks_path: Path, device_cfg, n_ik: int, n_batch: int, n_plan: int):
    if tasks_path.is_file():
        return json.loads(tasks_path.read_text(encoding="utf-8"))

    ik = build_ik_solver(device_cfg, batch_size=max(n_ik, n_batch), use_graph=False)
    q_ik_single = sample_valid_configs(ik, n_ik, seed=42).detach().cpu().tolist()
    q_ik_batches = [
        sample_valid_configs(ik, n_batch, seed=100 + i).detach().cpu().tolist()
        for i in range(5)
    ]
    # For motion planning, start from valid collision-free start configs (retract or sampled) -> sampled targets
    q_starts = sample_valid_configs(ik, n_plan, seed=200).detach().cpu().tolist()
    q_goals = sample_valid_configs(ik, n_plan, seed=300).detach().cpu().tolist()
    n_spheres = int(ik.kinematics.total_spheres)
    dof = int(ik.kinematics.get_dof())
    tool_frames = list(ik.kinematics.tool_frames)
    del ik

    data = {
        "robot": "unitree_g1_29dof.yml",
        "scene": "collision_table.yml",
        "dof": dof,
        "total_spheres": n_spheres,
        "tool_frames": tool_frames,
        "ik_single_q": q_ik_single,
        "ik_batch_q": q_ik_batches,
        "plan_start_q": q_starts,
        "plan_goal_q": q_goals,
    }
    tasks_path.parent.mkdir(parents=True, exist_ok=True)
    tasks_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cuda", "npu"), required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--use-graph", action="store_true")
    parser.add_argument("--triton-v2", action="store_true")
    parser.add_argument("--n-ik", type=int, default=10)
    parser.add_argument("--ik-batch", type=int, default=16)
    parser.add_argument("--n-plan", type=int, default=10)
    parser.add_argument("--skip-plan", action="store_true")
    parser.add_argument("--only-plan", action="store_true")
    args, _unknown = parser.parse_known_args()

    with ExitStack() as stack:
        device, sync, dev_name, hooks = setup_backend(args.backend, args.use_graph, args.triton_v2, stack)
        _run_suites(args, device, sync, dev_name, hooks)


def _run_suites(args, device, sync, dev_name, hooks):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg

    device_cfg = DeviceCfg(device=device)
    tasks = generate_or_load_tasks(args.tasks, device_cfg, args.n_ik, args.ik_batch, args.n_plan)
    print(
        f"[G1 29-DoF] backend={args.backend} device={dev_name} graph={args.use_graph} "
        f"dof={tasks['dof']} spheres={tasks['total_spheres']} tools={tasks['tool_frames']} hooks={hooks}",
        flush=True,
    )

    result = {
        "robot": tasks["robot"],
        "scene": tasks["scene"],
        "dof": tasks["dof"],
        "total_spheres": tasks["total_spheres"],
        "tool_frames": tasks["tool_frames"],
        "backend": args.backend,
        "device": dev_name,
        "use_graph": bool(args.use_graph),
        "triton_v2": bool(args.triton_v2),
        "hooks": hooks,
    }

    # --- Suite 1: Single-query 4-limb whole-body collision-free IK (10 frozen tasks) ---
    if not args.only_plan:
        print("=== Suite 1: Whole-Body 29-DoF Multi-Link IK (batch=1, 10 tasks) ===", flush=True)
    if not args.only_plan:
        ik1 = build_ik_solver(device_cfg, batch_size=1, use_graph=args.use_graph, num_seeds=16)
        ik1.config.exit_early = False
        q0 = torch.tensor(tasks["ik_single_q"][0], dtype=torch.float32, device=device).unsqueeze(0)
        for _ in range(3):
            ik1.reset_seed()
            goal = ik1.compute_kinematics(JointState.from_position(q0)).tool_poses.as_goal()
            ik1.solve_pose(goal_tool_poses=goal, seed_config=None)
        sync()
        ik1.config.exit_early = True

        s1_rows = []
        for idx, q_list in enumerate(tasks["ik_single_q"][: args.n_ik]):
            ik1.reset_seed()
            qt = torch.tensor(q_list, dtype=torch.float32, device=device).unsqueeze(0)
            goal = ik1.compute_kinematics(JointState.from_position(qt)).tool_poses.as_goal()
            sync()
            t0 = time.perf_counter()
            res = ik1.solve_pose(goal_tool_poses=goal, seed_config=None)
            sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok = bool(res.success.view(-1)[0].item())
            p_err = float(res.position_error.view(-1)[0].item()) * 1000.0
            r_err = float(res.rotation_error.view(-1)[0].item()) * 180.0 / np.pi
            s1_rows.append({"idx": idx, "ms": round(dt_ms, 3), "success": ok, "pos_err_mm": round(p_err, 3), "rot_err_deg": round(r_err, 3)})
            print(f"  [IK-1 #{idx:02d}] {dt_ms:7.2f} ms | ok={ok} | pos={p_err:.2f}mm rot={r_err:.2f}deg", flush=True)
        s1_ms = [r["ms"] for r in s1_rows]
        result["ik_single"] = {
            "count": len(s1_rows),
            "success": sum(1 for r in s1_rows if r["success"]),
            "min_ms": round(min(s1_ms), 2),
            "p50_ms": round(statistics.median(s1_ms), 2),
            "max_ms": round(max(s1_ms), 2),
            "rows": s1_rows,
        }
        del ik1

        # --- Suite 2: Batched 4-limb whole-body collision-free IK (batch=16, 5 repeats) ---
        print(f"=== Suite 2: Whole-Body 29-DoF Multi-Link Batched IK (batch={args.ik_batch}, 5 repeats) ===", flush=True)
        ikb = build_ik_solver(device_cfg, batch_size=args.ik_batch, use_graph=args.use_graph, num_seeds=16)
        ikb.config.exit_early = False
        qb0 = torch.tensor(tasks["ik_batch_q"][0][: args.ik_batch], dtype=torch.float32, device=device)
        for _ in range(3):
            ikb.reset_seed()
            goal = ikb.compute_kinematics(JointState.from_position(qb0)).tool_poses.as_goal()
            ikb.solve_pose(goal_tool_poses=goal, seed_config=None)
        sync()
        ikb.config.exit_early = True

        s2_rows = []
        for idx, qb_list in enumerate(tasks["ik_batch_q"]):
            ikb.reset_seed()
            qt = torch.tensor(qb_list[: args.ik_batch], dtype=torch.float32, device=device)
            goal = ikb.compute_kinematics(JointState.from_position(qt)).tool_poses.as_goal()
            sync()
            t0 = time.perf_counter()
            res = ikb.solve_pose(goal_tool_poses=goal, seed_config=None)
            sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            succ = int(torch.count_nonzero(res.success).item())
            s2_rows.append({"idx": idx, "ms": round(dt_ms, 3), "success": succ, "batch": len(qt)})
            print(f"  [IK-B{len(qt)} #{idx:02d}] {dt_ms:7.2f} ms | ok={succ}/{len(qt)} ({dt_ms/len(qt):.2f} ms/query)", flush=True)
        s2_ms = [r["ms"] for r in s2_rows]
        result["ik_batch"] = {
            "batch_size": args.ik_batch,
            "repeats": len(s2_rows),
            "success_rate_pct": round(100.0 * sum(r["success"] for r in s2_rows) / (len(s2_rows) * args.ik_batch), 2),
            "min_ms": round(min(s2_ms), 2),
            "p50_ms": round(statistics.median(s2_ms), 2),
            "max_ms": round(max(s2_ms), 2),
            "p50_per_query_ms": round(statistics.median(s2_ms) / args.ik_batch, 2),
            "rows": s2_rows,
        }
        del ikb

    # --- Suite 3: Whole-Body 29-DoF Collision-Free Motion Planning (10 frozen tasks) ---
    if not args.skip_plan:
        print("=== Suite 3: Whole-Body 29-DoF Motion Planning (10 tasks) ===", flush=True)
        try:
            mp = build_motion_planner(device_cfg, use_graph=args.use_graph, backend=args.backend, args=args)
            if args.backend == "npu":
                from triton_v2fast_timeopt import install_v2fast_timeopt
                from v2_stage1_stage2 import optimize_v2_prm_and_ik
                optimize_v2_prm_and_ik(mp)
                stack_plan = ExitStack()
                stack_plan.enter_context(
                    install_v2fast_timeopt(
                        mp.trajopt_solver,
                        scale=0.95,
                        enable_triton_band=bool(args.triton_v2),
                        enable_triton_sparse=bool(args.triton_v2),
                        enable_triton_rnea=bool(args.triton_v2),
                        enable_graph=bool(args.use_graph),
                    )
                )
            else:
                stack_plan = ExitStack()
            with stack_plan:
                # Warmup 2x
                qs0 = JointState.from_position(
                    torch.tensor(tasks["plan_start_q"][0], dtype=torch.float32, device=device).unsqueeze(0),
                    joint_names=mp.kinematics.joint_names,
                )
                qg0 = torch.tensor(tasks["plan_goal_q"][0], dtype=torch.float32, device=device).unsqueeze(0)
                goal0 = mp.kinematics.compute_kinematics(JointState.from_position(qg0)).tool_poses.as_goal()
                for _ in range(2):
                    mp.plan_pose(goal0, qs0, max_attempts=5, enable_graph_attempt=2)
                sync()

                s3_rows = []
                for idx in range(args.n_plan):
                    qs = JointState.from_position(
                        torch.tensor(tasks["plan_start_q"][idx], dtype=torch.float32, device=device).unsqueeze(0),
                        joint_names=mp.kinematics.joint_names,
                    )
                    qg = torch.tensor(tasks["plan_goal_q"][idx], dtype=torch.float32, device=device).unsqueeze(0)
                    goal = mp.kinematics.compute_kinematics(JointState.from_position(qg)).tool_poses.as_goal()
                    sync()
                    t0 = time.perf_counter()
                    res = mp.plan_pose(goal, qs, max_attempts=5, enable_graph_attempt=2)
                    sync()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ok = bool(res.success.view(-1)[0].item())
                    ik_ms = float(getattr(res, "ik_time", 0.0) or 0.0) * 1000.0
                    to_ms = float(getattr(res, "trajopt_time", 0.0) or 0.0) * 1000.0
                    gr_ms = float(getattr(res, "graph_time", 0.0) or 0.0) * 1000.0
                    s3_rows.append({
                        "idx": idx,
                        "ms": round(dt_ms, 2),
                        "success": ok,
                        "ik_ms": round(ik_ms, 2),
                        "graph_ms": round(gr_ms, 2),
                        "trajopt_ms": round(to_ms, 2),
                    })
                    print(
                        f"  [PLAN #{idx:02d}] {dt_ms:8.2f} ms (ik={ik_ms:.1f} gr={gr_ms:.1f} to={to_ms:.1f}) | ok={ok}",
                        flush=True,
                    )
                s3_ms = [r["ms"] for r in s3_rows]
                result["motion_plan"] = {
                    "count": len(s3_rows),
                    "success": sum(1 for r in s3_rows if r["success"]),
                    "min_ms": round(min(s3_ms), 2),
                    "p50_ms": round(statistics.median(s3_ms), 2),
                    "max_ms": round(max(s3_ms), 2),
                    "ik_p50_ms": round(statistics.median([r["ik_ms"] for r in s3_rows]), 2),
                    "trajopt_p50_ms": round(statistics.median([r["trajopt_ms"] for r in s3_rows]), 2),
                    "rows": s3_rows,
                }
            del mp
        except Exception as exc:
            import traceback
            traceback.print_exc()
            result["motion_plan_error"] = f"{type(exc).__name__}: {exc}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("=== G1 29-DOF BENCHMARK DONE ===", flush=True)


if __name__ == "__main__":
    main()
