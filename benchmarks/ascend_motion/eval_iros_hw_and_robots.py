"""Measured Ascend 910B3 Hardware 3-Law Roofline Micro-Benchmarks (Fig. 1) + Expanded Unseen 4-Robot Suite.

Measures on real Ascend 910B3 silicon:
  1. Law 1 (Flat-Batch Regime): NPUGraph batched FK + SceneCollision + SelfCollision latency & throughput
     for B in [1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096] on Franka (65 sph).
  2. Law 2 (Serial-Depth Dispatch Bound): Eager PyTorch-NPU host dispatch vs. monolithic NPUGraph replay
     across N in [1, 5, 10, 25, 50, 100, 200] sequential optimization iterations.
  3. Law 3 (AI Cube Boundary): AI Cube FP32 GEMM (K^{-1} @ g) vs. torch.linalg.cholesky + cholesky_solve
     across matrix sizes d in [32, 64, 112, 224, 384, 512, 768, 1024].
  4. Expanded Zero-Shot 4-Robot Generalization (v3-Mega vs CubePlan v8, single locked config):
     - ur10e (32 tasks), dual_ur10e (24 tasks), unitree_g1_29dof (10 official frozen), unitree_g1 49-DoF (24 tasks).
"""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch
import torch_npu

from run_v2fast_stepwise import install_v2fast_fitter
from triton_v2_cuboid import install_s1_collision
from triton_v2_kinematics import install_s2_kinematics
from triton_v2fast_bspline import install_s2_bspline_v090
from triton_v2fast_costs import install_s3_costs_v090
from triton_v2fast_rnea import install_s3_rnea_v090
from triton_v2fast_timeopt import install_v2fast_timeopt
from v2fast_npu_graph import install_s4_npu_graph_and_lbfgs_v090
from v2_host_accel import install_wave3a_host_accel
from v2_stage1_stage2 import optimize_v2_prm_and_ik
from v2fast_npu_native import (
    patch_timeopt_npu_cfg,
    configure_npu_native_trajopt_settings,
    install_v2fast_npu_native,
    prewarm_ik_lbfgs_graph,
    prewarm_rrt_graphs,
)
from npu_stage2_algorithms import _NPUBatchStateEvaluator
from npu_cubeplan import install_cubeplan
import eval_iros_cubeplan as ev_cp


def bench_law1_flat_batch(cfg, sync):
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    old = Path("<WORKSPACE_ROOT>/fast-prm-pilot120-910b-20261208-CX7yFA")
    src = old / "data/curobo-v0.9.0-timeopt-study"
    rows = []
    with install_v2fast_fitter(src, old, enable_graph=True):
        mcfg = MotionPlannerCfg.create(
            robot="franka.yml", scene_model="collision_table.yml",
            collision_cache={"obb": 41}, device_cfg=cfg,
            num_ik_seeds=32, num_trajopt_seeds=4, random_seed=2,
            use_cuda_graph=True, optimizer_collision_activation_distance=0.0025,
            graph_planner_algorithm="rrt", fit_graph_seed_to_bspline=True, enable_timeopt=True,
        )
        planner = MotionPlanner(mcfg)
    q0 = planner.default_joint_state.position.reshape(1, 1, -1)
    for B in (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        ev = _NPUBatchStateEvaluator(planner, B, 1, activation_distance=0.004)
        ev.prewarm()
        q_in = q0.expand(B, 1, -1).contiguous()
        for _ in range(10):
            ev.eval_max_pen(q_in)
        sync()
        iters = 80
        t0 = perf_counter()
        for _ in range(iters):
            ev.eval_max_pen(q_in)
        sync()
        ms = (perf_counter() - t0) * 1000.0 / iters
        rows.append({"batch_states": B, "latency_ms": round(ms, 4), "states_per_ms": round(B / ms, 1)})
        print(f"  [Law 1] B={B:4d} -> {ms:.4f} ms ({B/ms:.1f} states/ms)", flush=True)
        del ev
        torch.npu.empty_cache()
    return rows


def bench_law2_serial_depth(device, sync):
    rows = []
    B, D = 4, 112
    x0 = torch.randn(B, D, device=device, dtype=torch.float32)
    g0 = torch.randn(B, D, device=device, dtype=torch.float32)
    for N in (1, 5, 10, 25, 50, 100, 200):
        # Eager dispatch
        x = x0.clone()
        for _ in range(5):
            for _ in range(N):
                x = x - 0.01 * g0
                _ = (x * g0).sum(dim=-1)
        sync()
        reps = 30 if N <= 50 else 15
        t0 = perf_counter()
        for _ in range(reps):
            x = x0.clone()
            for _ in range(N):
                x = x - 0.01 * g0
                s = (x * g0).sum(dim=-1)
        sync()
        eager_ms = (perf_counter() - t0) * 1000.0 / reps

        # Captured monolithic NPUGraph
        x_in = x0.clone()
        g_in = g0.clone()
        def body():
            xt = x_in
            for _ in range(N):
                xt = xt - 0.01 * g_in
                st = (xt * g_in).sum(dim=-1)
            return xt, st
        for _ in range(2):
            body()
        sync()
        gr = torch.npu.NPUGraph()
        with torch.npu.graph(gr):
            out = body()
        sync()
        for _ in range(10):
            gr.replay()
        sync()
        t0 = perf_counter()
        for _ in range(50):
            gr.replay()
        sync()
        graph_ms = (perf_counter() - t0) * 1000.0 / 50
        rows.append({"serial_steps": N, "eager_ms": round(eager_ms, 4), "graph_ms": round(graph_ms, 4), "speedup": round(eager_ms / max(graph_ms, 1e-6), 2)})
        print(f"  [Law 2] N={N:3d} -> eager={eager_ms:.3f} ms | graph={graph_ms:.3f} ms ({eager_ms/graph_ms:.1f}x)", flush=True)
    return rows


def bench_law3_cube_vs_cholesky(device, sync):
    rows = []
    B = 4
    for d in (32, 64, 112, 224, 384, 512, 768, 1024):
        # Build SPD tridiagonal-like CHOMP metric K
        eye = torch.eye(d, device=device, dtype=torch.float32)
        diag_off = torch.zeros(d, d, device=device, dtype=torch.float32)
        idx = torch.arange(d - 1, device=device)
        diag_off[idx, idx + 1] = -0.25
        diag_off[idx + 1, idx] = -0.25
        K = (2.0 * eye + diag_off).contiguous()
        K_inv = torch.linalg.inv(K.cpu()).to(device).contiguous()
        g = torch.randn(B, d, device=device, dtype=torch.float32)
        g_col = g.unsqueeze(-1).contiguous()
        K_b = K.unsqueeze(0).expand(B, d, d).contiguous()

        # AI Cube FP32 GEMM: g @ K_inv (precomputed inverse matmul)
        for _ in range(10):
            _ = torch.matmul(g, K_inv)
        sync()
        iters = 200
        t0 = perf_counter()
        for _ in range(iters):
            _ = torch.matmul(g, K_inv)
        sync()
        gemm_us = (perf_counter() - t0) * 1e6 / iters

        # Dense Cholesky factorization + solve (runtime SPD solve)
        for _ in range(5):
            L = torch.linalg.cholesky(K_b)
            _ = torch.cholesky_solve(g_col, L)
        sync()
        c_iters = 30
        t0 = perf_counter()
        for _ in range(c_iters):
            L = torch.linalg.cholesky(K_b)
            _ = torch.cholesky_solve(g_col, L)
        sync()
        chol_us = (perf_counter() - t0) * 1e6 / c_iters
        rows.append({"dim": d, "cube_gemm_us": round(gemm_us, 2), "cholesky_us": round(chol_us, 2), "ratio": round(chol_us / max(gemm_us, 1e-6), 2)})
        print(f"  [Law 3] d={d:4d} -> AI-Cube GEMM={gemm_us:7.1f} us | Cholesky={chol_us:9.1f} us ({chol_us/gemm_us:.1f}x)", flush=True)
    return rows


def bench_expanded_4robots(cfg, sync):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.pose import Pose
    from curobo._src.types.tool_pose import GoalToolPose
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    old = Path("<WORKSPACE_ROOT>/fast-prm-pilot120-910b-20261208-CX7yFA")
    src = old / "data/curobo-v0.9.0-timeopt-study"
    g1_frozen_path = Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209/g1_29dof_frozen_tasks.json")
    g1_frozen = json.loads(g1_frozen_path.read_text())

    robot_specs = [
        ("ur10e", "ur10e.yml", "collision_table.yml", 32),
        ("dual_ur10e", "dual_ur10e.yml", "collision_table.yml", 24),
        ("unitree_g1_29dof", "unitree_g1_29dof.yml", "collision_table.yml", 10),
        ("unitree_g1", "unitree_g1.yml", "collision_table.yml", 24),
    ]
    out = {}
    for name, robot_yml, scene_yml, n_tasks in robot_specs:
        out[name] = {}
        for arm in ("v3_mega", "cubeplan_v8"):
            with ExitStack() as st:
                with install_v2fast_fitter(src, old, enable_graph=True):
                    mcfg = MotionPlannerCfg.create(
                        robot=robot_yml, scene_model=scene_yml,
                        collision_cache={"obb": 32}, device_cfg=cfg,
                        num_ik_seeds=32, num_trajopt_seeds=4, random_seed=2,
                        use_cuda_graph=True, optimizer_collision_activation_distance=0.0025,
                        graph_planner_algorithm="rrt", fit_graph_seed_to_bspline=True, enable_timeopt=True,
                    )
                    configure_npu_native_trajopt_settings(mcfg, inner_iters=15, check_interval=15, max_iters=60)
                    planner = MotionPlanner(mcfg)
                st.enter_context(install_v2fast_timeopt(
                    planner.trajopt_solver, scale=0.95, enable_triton_band=True,
                    enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
                ))
                optimize_v2_prm_and_ik(planner)
                ts = planner.trajopt_solver
                st.enter_context(install_v2fast_npu_native(
                    ts, planner=planner, finetune_attempts=0, finetune_iters=30, lazy_finetune=True,
                    enable_unified_graphs=True, enable_unified_preopt=True, enable_post_accel=True,
                    opt_activation_add_m=0.008, enable_analytic_linfit=True, disable_event_timers=True,
                    self_coll_ktop_cap=64, escalate_attempt_threshold=4, enable_rrt_accel=True, decouple_opt_rnea=False,
                ))
                cp_ctx = st.enter_context(install_cubeplan(planner)) if arm == "cubeplan_v8" else None

                if name == "unitree_g1_29dof":
                    starts_q = torch.tensor(g1_frozen["plan_start_q"], device=cfg.device, dtype=torch.float32)
                    goals_q = torch.tensor(g1_frozen["plan_goal_q"], device=cfg.device, dtype=torch.float32)
                else:
                    starts_q, goals_q = ev_cp.sample_valid_pairs(planner, n_tasks, seed=42)

                def _goal_from_q(q_1d):
                    js_g = JointState.from_position(q_1d.view(1, -1), joint_names=planner.joint_names)
                    kin = planner.kinematics.compute_kinematics(js_g)
                    tp = kin.tool_poses
                    poses = {}
                    for fi, fname in enumerate(planner.tool_frames):
                        poses[fname] = Pose(
                            position=tp.position.reshape(len(planner.tool_frames), 3)[fi : fi + 1].contiguous(),
                            quaternion=tp.quaternion.reshape(len(planner.tool_frames), 4)[fi : fi + 1].contiguous(),
                        )
                    return GoalToolPose.from_poses(poses, ordered_tool_frames=planner.tool_frames)

                js0 = JointState.from_position(starts_q[0:1], joint_names=planner.joint_names)
                gt0 = _goal_from_q(goals_q[0])
                if cp_ctx is not None:
                    cp_ctx["state"]["bypass_enabled"] = False
                ts._npu_native_force_escalation = True
                planner.plan_pose(gt0, js0, max_attempts=5, enable_graph_attempt=1)
                ts._npu_native_force_escalation = False
                prewarm_ik_lbfgs_graph(planner, lambda: planner.plan_pose(gt0, js0, max_attempts=5, enable_graph_attempt=1))
                for _ in range(3):
                    planner.plan_pose(gt0, js0, max_attempts=5, enable_graph_attempt=1)
                prewarm_rrt_graphs(planner)
                if cp_ctx is not None:
                    cp_ctx["state"]["bypass_enabled"] = True
                    cp_ctx["state"]["force_eval_seed"] = True
                    for _ in range(4):
                        planner.plan_pose(gt0, js0, max_attempts=5, enable_graph_attempt=1)
                    cp_ctx["state"]["force_eval_seed"] = False
                sync()
                planner.reset_seed()
                if cp_ctx is not None:
                    cp_ctx["cube_prm"]._call_counter = 0

                times, ok_cnt, nan_cnt = [], 0, 0
                for ti in range(int(starts_q.shape[0])):
                    torch.manual_seed(2)
                    js_s = JointState.from_position(starts_q[ti : ti + 1], joint_names=planner.joint_names)
                    gt_t = _goal_from_q(goals_q[ti])
                    sync()
                    t0 = perf_counter()
                    res = planner.plan_pose(gt_t, js_s, max_attempts=10, enable_graph_attempt=1)
                    sync()
                    dt = (perf_counter() - t0) * 1000.0
                    ok = bool(res is not None and res.success.view(-1)[0].item())
                    if ok and res.interpolated_trajectory is not None:
                        if not bool(torch.isfinite(res.interpolated_trajectory.position).all().item()):
                            nan_cnt += 1
                    ok_cnt += int(ok)
                    times.append(dt)

                rec = {
                    "dof": int(planner.kinematics.dof),
                    "spheres": int(getattr(planner.kinematics, "total_spheres", 0)),
                    "links": int(len(planner.tool_frames)),
                    "ok": ok_cnt,
                    "count": int(starts_q.shape[0]),
                    "nan": nan_cnt,
                    "min_ms": round(min(times), 2),
                    "p50_ms": round(statistics.median(times), 2),
                    "mean_ms": round(statistics.mean(times), 2),
                    "max_ms": round(max(times), 2),
                }
                if cp_ctx is not None:
                    rec["prm"] = dict(cp_ctx["cube_prm"].stats)
                out[name][arm] = rec
                print(f"  [4ROBOT {name:17s} | {arm:11s}] ok={ok_cnt}/{rec['count']} nan={nan_cnt} min={rec['min_ms']:6.2f} p50={rec['p50_ms']:6.2f} mean={rec['mean_ms']:6.2f} max={rec['max_ms']:6.2f}", flush=True)
            torch.npu.empty_cache()
    return out


def main():
    from curobo import runtime
    from curobo._src.types.device_cfg import DeviceCfg

    runtime.torch_compile = False
    runtime.cuda_graphs = True
    device = torch.device("npu:0")
    cfg = DeviceCfg(device=device)
    sync = lambda: torch.npu.synchronize(device)

    with ExitStack() as stack:
        stack.enter_context(install_s1_collision(enable_batch_world=True))
        stack.enter_context(install_s2_kinematics())
        stack.enter_context(install_s2_bspline_v090())
        stack.enter_context(install_s3_costs_v090())
        stack.enter_context(install_s3_rnea_v090())
        stack.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
        stack.enter_context(install_wave3a_host_accel())
        stack.enter_context(patch_timeopt_npu_cfg(255, 8))

        print("=== LAW 1: Flat-Batch Scaling ===", flush=True)
        law1 = bench_law1_flat_batch(cfg, sync)
        print("=== LAW 2: Serial-Depth Dispatch Bound ===", flush=True)
        law2 = bench_law2_serial_depth(device, sync)
        print("=== LAW 3: AI Cube GEMM vs Cholesky ===", flush=True)
        law3 = bench_law3_cube_vs_cholesky(device, sync)
        print("=== EXPANDED 4-ROBOT GENERALIZATION ===", flush=True)
        robots = bench_expanded_4robots(cfg, sync)

    out_path = Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209/results/cubeplan_v8_hw_and_robots.json")
    out_path.write_text(json.dumps({"law1": law1, "law2": law2, "law3": law3, "robots": robots}, indent=2), encoding="utf-8")
    print(f"SAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
