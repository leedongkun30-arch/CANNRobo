"""Phase 3 Full Benchmark: CubePlan (Unified NPU-Native Motion Planning) on Franka 120 (0/3kg C++-Certified) + 4 Robots."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch
import torch_npu

import run_fast_prm_npu as base_fast
from run_v2fast_stepwise import install_v2fast_fitter, attach_stage_timer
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
from npu_cubeplan import install_cubeplan


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def run_all120(args):
    old = Path("<WORKSPACE_ROOT>/fast-prm-pilot120-910b-20261208-CX7yFA")
    ns = argparse.Namespace(
        kit=old,
        source=(old / "data/curobo-v0.9.0-timeopt-study").resolve(strict=True),
        pilot=old / "pilot",
        matched_worlds=old / "frozen-input.json",
        proof_library=old / "geometry/libfranka_geometry.so",
        proof_library_sha256=(old / "geometry/lib.sha256").read_text().strip().split()[0],
    )

    from curobo import runtime
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    import timeopt_pose as stock

    runtime.torch_compile = False
    runtime.cuda_graphs = True
    device = torch.device("npu:0")
    cfg = DeviceCfg(device=device)
    sync = lambda: torch.npu.synchronize(device)

    base_fast.verify_source(ns.source)
    requests = base_fast.bind_requests(ns.pilot)
    _, loaded = base_fast.load_models(ns.source, ns.kit)
    worlds, _ = base_fast.bind_worlds(ns.matched_worlds, requests)
    capacity = max(len(boxes) for _, boxes in worlds.values())

    records = []
    telemetry = {}
    with ExitStack() as stack:
        stack.enter_context(install_s1_collision(enable_batch_world=True))
        stack.enter_context(install_s2_kinematics())
        stack.enter_context(install_s2_bspline_v090())
        stack.enter_context(install_s3_costs_v090())
        stack.enter_context(install_s3_rnea_v090())
        stack.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
        stack.enter_context(install_wave3a_host_accel())
        stack.enter_context(patch_timeopt_npu_cfg(255, 8))

        for mass in args.masses:
            models = base_fast.models_for_mass(loaded, mass)
            proof = base_fast.make_proof(ns, models)
            for dataset in ("motion_benchmaker", "mpinets"):
                ds_sel = [(i, r) for i, r in enumerate(requests) if r["dataset"] == dataset]
                t_setup = perf_counter()
                robot = base_fast.bind_robot(torch, ns.source, cfg, dataset, loaded[dataset], models[dataset], mass)
                with ExitStack() as ds_stack:
                    torque_calls = ds_stack.enter_context(stock.rollout_dynamics(robot))
                    with install_v2fast_fitter(ns.source, ns.kit, enable_graph=True):
                        opts = base_fast.planner_kwargs(robot, cfg, capacity)
                        opts["use_cuda_graph"] = True
                        opts["graph_planner_algorithm"] = "rrt"
                        settings = MotionPlannerCfg.create(**opts)
                        configure_npu_native_trajopt_settings(
                            settings,
                            inner_iters=args.inner_iters,
                            check_interval=args.inner_iters,
                            max_iters=args.max_iters,
                        )
                        planner = MotionPlanner(settings)

                    ds_stack.enter_context(install_v2fast_timeopt(
                        planner.trajopt_solver, scale=0.95, enable_triton_band=True,
                        enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
                    ))
                    optimize_v2_prm_and_ik(planner)
                    ts = planner.trajopt_solver
                    ds_stack.enter_context(install_v2fast_npu_native(
                        ts, planner=planner, finetune_attempts=0, finetune_iters=2 * args.inner_iters,
                        lazy_finetune=True, enable_unified_graphs=True, enable_unified_preopt=True,
                        enable_post_accel=True, opt_activation_add_m=0.008, enable_analytic_linfit=True,
                        disable_event_timers=True, self_coll_ktop_cap=64,
                        escalate_attempt_threshold=args.escalate_threshold, enable_rrt_accel=True, decouple_opt_rnea=False,
                    ))
                    cp_ctx = ds_stack.enter_context(install_cubeplan(
                        planner,
                        enable_homotopy_shortlist=True,
                        enable_fused_fastcertify=not args.no_fastcertify,
                        enable_fastcertify_on_prm=not args.no_fastcertify,
                        enable_cube_prm=True,
                        enable_chomp_lbfgs=args.chomp_alpha > 0.0,
                        enable_adaptive_seed_ik=args.adaptive_seed_ik,
                        chomp_alpha=args.chomp_alpha,
                    ))

                    # Prewarm TrajOpt graphs first (bypass OFF), then FastCertify path (bypass ON)
                    warm_row = ds_sel[0][1]
                    warm_scene, _ = worlds[warm_row["case_id"]]
                    cp_ctx["state"]["bypass_enabled"] = False
                    ts._npu_native_force_escalation = True
                    base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    ts._npu_native_force_escalation = False
                    prewarm_ik_lbfgs_graph(planner, lambda: base_fast.plan(planner, cfg, warm_scene, warm_row, sync))
                    for _ in range(3):
                        base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    prewarm_rrt_graphs(planner)
                    if not args.no_fastcertify:
                        cp_ctx["state"]["bypass_enabled"] = True
                        cp_ctx["state"]["force_eval_seed"] = True
                        for _ in range(4):
                            base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                        cp_ctx["state"]["force_eval_seed"] = False
                    sync()
                    planner.reset_seed()
                    if cp_ctx["cube_prm"] is not None:
                        cp_ctx["cube_prm"]._call_counter = 0

                    # Reset telemetry counters
                    for k in cp_ctx["shortlist"].stats:
                        cp_ctx["shortlist"].stats[k] = 0.0 if k.endswith("_ms") else 0
                    for k in cp_ctx["cube_prm"].stats:
                        cp_ctx["cube_prm"].stats[k] = 0.0 if k.endswith("_ms") else 0
                    cp_ctx["state"]["bypass_attempts"] = 0
                    cp_ctx["state"]["bypass_successes"] = 0
                    cp_ctx["state"]["bypass_total_ms"] = 0.0

                    print(f"[warmed] {args.arm_name} mass={mass:g}kg ds={dataset} t={perf_counter()-t_setup:.2f}s", flush=True)

                    enabled_box = [False]
                    st_totals, st_restores = attach_stage_timer(planner, sync, enabled_box, sync_stages=False)
                    try:
                        for i_done, (idx, row) in enumerate(ds_sel, 1):
                            torch.manual_seed(2)
                            scene, boxes = worlds[row["case_id"]]
                            for k in st_totals:
                                st_totals[k] = 0.0 if k.endswith("_ms") else 0
                            enabled_box[0] = True
                            try:
                                reply, plan_ms, req_ms = base_fast.plan(planner, cfg, scene, row, sync)
                            finally:
                                enabled_box[0] = False
                            arrays = {}
                            try:
                                verdict = base_fast.audit_result(reply, planner, row, boxes, proof, arrays)
                            except Exception as err:
                                verdict = {"native_success": False, "accepted": False, "status": f"err:{err}"}
                            rec = {
                                "index": idx, "case_id": row["case_id"], "dataset": dataset,
                                "scene_family": row["scene_family"], "payload_kg": mass,
                                "status": verdict["status"],
                                "accepted": bool(verdict.get("accepted")),
                                "planned_duration_s": verdict.get("planned_duration_s"),
                                "plan_ms": round(plan_ms, 3),
                                "attempts": int(getattr(planner, "_last_planning_attempts", 0)),
                                "stages": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st_totals.items()},
                            }
                            records.append(rec)
                            if i_done % 20 == 0 or not rec["accepted"] or rec["plan_ms"] > 100.0:
                                print(
                                    f"  [{i_done:2d}/{len(ds_sel):2d}] {mass:g}kg {row['case_id']:32s} "
                                    f"plan={plan_ms:6.2f}ms att={rec['attempts']} status={rec['status']} "
                                    f"dur={rec['planned_duration_s'] or 0:.2f}s",
                                    flush=True,
                                )
                    finally:
                        for restore in st_restores:
                            restore()

                    telemetry[f"{mass:g}kg:{dataset}"] = {
                        "shortlist": dict(cp_ctx["shortlist"].stats),
                        "cube_prm": dict(cp_ctx["cube_prm"].stats),
                        "fastcertify": {
                            "attempts": cp_ctx["state"]["bypass_attempts"],
                            "successes": cp_ctx["state"]["bypass_successes"],
                            "avg_ms": round(cp_ctx["state"]["bypass_total_ms"] / max(cp_ctx["state"]["bypass_attempts"], 1), 2),
                        },
                    }
            torch.npu.empty_cache()

    summary = {}
    for mass in args.masses:
        sub = [r for r in records if r["payload_kg"] == mass]
        ms = [r["plan_ms"] for r in sub]
        durs = [r["planned_duration_s"] for r in sub if r["planned_duration_s"] is not None]
        summary[f"{mass:g}kg"] = {
            "count": len(sub),
            "certified": sum(1 for r in sub if r["accepted"]),
            "att1_count": sum(1 for r in sub if r["attempts"] == 1),
            "min_ms": round(min(ms), 2),
            "p50_ms": _pct(ms, 0.50),
            "p75_ms": _pct(ms, 0.75),
            "p90_ms": _pct(ms, 0.90),
            "mean_ms": round(statistics.mean(ms), 2),
            "p95_ms": _pct(ms, 0.95),
            "max_ms": round(max(ms), 2),
            "dur_p50_s": round(statistics.median(durs), 3) if durs else None,
            "dur_mean_s": round(statistics.mean(durs), 3) if durs else None,
        }
        print(f"\n=== CUBEPLAN SUMMARY [{args.arm_name}] {mass:g}kg ===", flush=True)
        print(json.dumps(summary[f"{mass:g}kg"], indent=2), flush=True)

    print("\n=== CUBEPLAN TELEMETRY ===", flush=True)
    print(json.dumps(telemetry, indent=2), flush=True)

    out_path = args.output_dir / f"{args.arm_name}_all120.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"arm": args.arm_name, "summary": summary, "telemetry": telemetry, "records": records}, indent=2), encoding="utf-8")
    print(f"SAVED: {out_path}", flush=True)


def sample_valid_pairs(mp, n_tasks: int, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ik = mp.ik_solver
    acc = []
    cnt = 0
    for ratio in range(10, 101, 10):
        s = ik.sample_configs(max(n_tasks * 4, 32), rejection_ratio=ratio)
        if len(s):
            acc.append(s)
            cnt += len(s)
        if cnt >= 2 * n_tasks:
            break
    all_q = torch.cat(acc, dim=0)[: 2 * n_tasks]
    return all_q[:n_tasks], all_q[n_tasks : 2 * n_tasks]


def run_4robots(args):
    from curobo import runtime
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    runtime.torch_compile = False
    runtime.cuda_graphs = True
    device = torch.device("npu:0")
    device_cfg = DeviceCfg(device=device)
    sync = lambda: torch.npu.synchronize(device)

    root = Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209")
    old = root.parent / "fast-prm-pilot120-910b-20261208-CX7yFA"
    source = (old / "data/curobo-v0.9.0-timeopt-study").resolve(strict=True)
    g1_frozen = json.loads((root / "g1_29dof_frozen_tasks.json").read_text(encoding="utf-8"))

    robots = [
        ("ur10e", "ur10e.yml", "collision_table.yml", 16),
        ("dual_ur10e", "dual_ur10e.yml", "collision_table.yml", 16),
        ("unitree_g1_29dof", "unitree_g1_29dof.yml", "collision_table.yml", 16),
        ("unitree_g1", "unitree_g1.yml", "collision_table.yml", 16),
    ]

    summary = {}
    with ExitStack() as outer:
        outer.enter_context(install_s1_collision(enable_batch_world=True))
        outer.enter_context(install_s2_kinematics())
        outer.enter_context(install_s2_bspline_v090())
        outer.enter_context(install_s3_costs_v090())
        outer.enter_context(install_s3_rnea_v090())
        outer.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
        outer.enter_context(install_wave3a_host_accel())
        outer.enter_context(patch_timeopt_npu_cfg(255, 8))

        for rname, ryml, syml, n_ik in robots:
            print(f"\n=== [CUBEPLAN 4-ROBOTS: {rname}] ===", flush=True)
            with ExitStack() as rstack:
                with install_v2fast_fitter(source, old, enable_graph=True):
                    cfg = MotionPlannerCfg.create(
                        robot=ryml, scene_model=syml, device_cfg=device_cfg,
                        num_ik_seeds=n_ik, num_trajopt_seeds=4,
                        use_cuda_graph=True, enable_timeopt=True,
                        fit_graph_seed_to_bspline=True, graph_planner_algorithm="rrt",
                    )
                    configure_npu_native_trajopt_settings(
                        cfg, inner_iters=args.inner_iters, check_interval=args.inner_iters, max_iters=args.max_iters
                    )
                    mp = MotionPlanner(cfg)

                rstack.enter_context(install_v2fast_timeopt(
                    mp.trajopt_solver, scale=0.95, enable_triton_band=True,
                    enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
                ))
                optimize_v2_prm_and_ik(mp)
                ts = mp.trajopt_solver
                rstack.enter_context(install_v2fast_npu_native(
                    ts, planner=mp, finetune_attempts=0, finetune_iters=2 * args.inner_iters,
                    lazy_finetune=True, enable_unified_graphs=True, enable_unified_preopt=True,
                    enable_post_accel=True, opt_activation_add_m=0.007, enable_analytic_linfit=True,
                    disable_event_timers=True, self_coll_ktop_cap=64,
                    escalate_attempt_threshold=args.escalate_threshold, enable_rrt_accel=True, decouple_opt_rnea=False,
                ))
                cp_ctx = rstack.enter_context(install_cubeplan(
                    mp,
                    enable_homotopy_shortlist=True,
                    enable_fused_fastcertify=not args.no_fastcertify,
                    enable_fastcertify_on_prm=not args.no_fastcertify,
                    enable_cube_prm=True,
                    enable_chomp_lbfgs=args.chomp_alpha > 0.0,
                    enable_adaptive_seed_ik=args.adaptive_seed_ik,
                    chomp_alpha=args.chomp_alpha,
                ))

                dof = int(mp.kinematics.get_dof())
                sph = int(mp.kinematics.total_spheres)
                links = len(mp.kinematics.tool_frames)
                if rname == "unitree_g1_29dof":
                    n_eval = len(g1_frozen["plan_start_q"])
                    starts = torch.tensor(g1_frozen["plan_start_q"], dtype=torch.float32, device=device)
                    goals = torch.tensor(g1_frozen["plan_goal_q"], dtype=torch.float32, device=device)
                else:
                    n_eval = 8
                    starts, goals = sample_valid_pairs(mp, n_eval, seed=42)

                qs0 = JointState.from_position(starts[0:1], joint_names=mp.kinematics.joint_names)
                g0 = mp.kinematics.compute_kinematics(JointState.from_position(goals[0:1])).tool_poses.as_goal()
                cp_ctx["state"]["bypass_enabled"] = False
                ts._npu_native_force_escalation = True
                mp.plan_pose(g0, qs0, max_attempts=5, enable_graph_attempt=1)
                ts._npu_native_force_escalation = False
                prewarm_ik_lbfgs_graph(mp, lambda: mp.plan_pose(g0, qs0, max_attempts=5, enable_graph_attempt=1))
                for _ in range(3):
                    mp.plan_pose(g0, qs0, max_attempts=5, enable_graph_attempt=1)
                prewarm_rrt_graphs(mp)
                if not args.no_fastcertify:
                    cp_ctx["state"]["bypass_enabled"] = True
                    cp_ctx["state"]["force_eval_seed"] = True
                    for _ in range(4):
                        mp.plan_pose(g0, qs0, max_attempts=5, enable_graph_attempt=1)
                    cp_ctx["state"]["force_eval_seed"] = False
                sync()
                mp.reset_seed()
                if cp_ctx["cube_prm"] is not None:
                    cp_ctx["cube_prm"]._call_counter = 0

                for k in cp_ctx["shortlist"].stats:
                    cp_ctx["shortlist"].stats[k] = 0.0 if k.endswith("_ms") else 0
                for k in cp_ctx["cube_prm"].stats:
                    cp_ctx["cube_prm"].stats[k] = 0.0 if k.endswith("_ms") else 0
                cp_ctx["state"]["bypass_attempts"] = 0
                cp_ctx["state"]["bypass_successes"] = 0
                cp_ctx["state"]["bypass_total_ms"] = 0.0

                rows = []
                nan_cnt = 0
                for idx in range(n_eval):
                    torch.manual_seed(2)
                    qs = JointState.from_position(starts[idx : idx + 1], joint_names=mp.kinematics.joint_names)
                    goal = mp.kinematics.compute_kinematics(JointState.from_position(goals[idx : idx + 1])).tool_poses.as_goal()
                    sync()
                    t0 = perf_counter()
                    res = mp.plan_pose(goal, qs, max_attempts=10, enable_graph_attempt=1)
                    sync()
                    dt_ms = (perf_counter() - t0) * 1000.0
                    ok = bool(res is not None and res.success.view(-1)[0].item())
                    if ok and res.interpolated_trajectory is not None:
                        if not bool(torch.isfinite(res.interpolated_trajectory.position).all().item()):
                            nan_cnt += 1
                    att = int(getattr(mp, "_last_planning_attempts", 0))
                    rows.append({"idx": idx, "ms": round(dt_ms, 2), "ok": ok, "att": att})
                    print(f"  [{rname} #{idx:02d}] {dt_ms:7.2f} ms | ok={ok} att={att}", flush=True)

                ms_list = [r["ms"] for r in rows]
                summary[rname] = {
                    "dof": dof, "spheres": sph, "links": links,
                    "count": n_eval, "ok": sum(1 for r in rows if r["ok"]), "nan": nan_cnt,
                    "min_ms": round(min(ms_list), 2),
                    "p50_ms": round(statistics.median(ms_list), 2),
                    "mean_ms": round(statistics.mean(ms_list), 2),
                    "max_ms": round(max(ms_list), 2),
                    "shortlist": dict(cp_ctx["shortlist"].stats),
                    "cube_prm": dict(cp_ctx["cube_prm"].stats),
                    "fastcertify": {
                        "attempts": cp_ctx["state"]["bypass_attempts"],
                        "successes": cp_ctx["state"]["bypass_successes"],
                        "avg_ms": round(cp_ctx["state"]["bypass_total_ms"] / max(cp_ctx["state"]["bypass_attempts"], 1), 2),
                    },
                    "rows": rows,
                }
                print(
                    f"  ==> {rname}: ok={summary[rname]['ok']}/{n_eval} nan={nan_cnt} "
                    f"min={summary[rname]['min_ms']} p50={summary[rname]['p50_ms']} "
                    f"mean={summary[rname]['mean_ms']} max={summary[rname]['max_ms']} ms | "
                    f"fastcert={summary[rname]['fastcertify']} prm={summary[rname]['cube_prm']}",
                    flush=True,
                )
            torch.npu.empty_cache()

    out_path = args.output_dir / f"{args.arm_name}_4robots.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSAVED: {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm-name", type=str, default="cubeplan_v1")
    p.add_argument("--output-dir", type=Path, default=Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209/results"))
    p.add_argument("--inner-iters", type=int, default=12)
    p.add_argument("--max-iters", type=int, default=48)
    p.add_argument("--escalate-threshold", type=int, default=3)
    p.add_argument("--chomp-alpha", type=float, default=0.65)
    p.add_argument("--no-fastcertify", action="store_true")
    p.add_argument("--adaptive-seed-ik", action="store_true")
    p.add_argument("--masses", type=float, nargs="+", default=[0.0, 3.0])
    p.add_argument("--skip-all120", action="store_true")
    p.add_argument("--skip-4robots", action="store_true")
    args = p.parse_args()

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False

    if not args.skip_all120:
        run_all120(args)
    if not args.skip_4robots:
        run_4robots(args)


if __name__ == "__main__":
    main()
