"""Full Official cuRobo v2-Fast Corpus Benchmark (2,590 canonical problems x 2 payloads = 5,180 C++-certified plans).

Loads ALL 800 MotionBenchMaker + ALL 1,800 MpiNets problems from pilot/source/*.yaml, applies the exact
canonical cuRobo v2-Fast filter (collision_buffer_ik >= 0 -> 799 MBM + 1,791 MpiNets = 2,590 problems),
runs either CubePlan v8 (single locked config) or v3-Mega (kernel-only Triton+NPUGraph+BiRRT baseline),
and independently certifies EVERY trajectory with compiled AArch64 C++ cone-sweep (libfranka_geometry.so)
and NumPy RNEA torque/kinematic/pose checks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch
import torch_npu
import yaml

import run_fast_prm_npu as base_fast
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
from npu_cubeplan import install_cubeplan


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(s[idx], 2)


def load_full_2590(pilot_dir: Path):
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    requests = []
    worlds = {}
    max_cap = 0
    for dataset, filename in base_fast.RAW_FILES.items():
        raw_path = pilot_dir / "source" / filename
        corpus = yaml.load(raw_path.read_bytes(), Loader=loader)
        for family, probs in corpus.items():
            for raw_idx, prob in enumerate(probs):
                if prob.get("collision_buffer_ik", -1) < 0:
                    continue
                case_id = f"{dataset}:{family}:{raw_idx}"
                row = {
                    "case_id": case_id,
                    "dataset": dataset,
                    "scene_family": family,
                    "raw_index_0based": raw_idx,
                    "start": prob["start"],
                    "goal_pose": prob["goal_pose"],
                    "obstacles": prob["obstacles"],
                }
                scene, boxes = base_fast.normalized_world(row)
                if len(boxes) > max_cap:
                    max_cap = len(boxes)
                worlds[case_id] = (scene, boxes)
                requests.append(row)
    return requests, worlds, max_cap


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    ms_all = [r["plan_ms"] for r in rows]
    succ_rows = [r for r in rows if r["accepted"]]
    ms_succ = [r["plan_ms"] for r in succ_rows]
    durs = [r["planned_duration_s"] for r in succ_rows if r["planned_duration_s"] is not None]
    pos_mm = [r["pos_err_mm"] for r in succ_rows if r["pos_err_mm"] is not None]
    rot_deg = [r["rot_err_deg"] for r in succ_rows if r["rot_err_deg"] is not None]
    return {
        "count": n,
        "native_success": sum(1 for r in rows if r["native_success"]),
        "certified": len(succ_rows),
        "cert_pct": round(100.0 * len(succ_rows) / n, 2),
        "att1_count": sum(1 for r in rows if r["attempts"] == 1),
        "att1_pct": round(100.0 * sum(1 for r in rows if r["attempts"] == 1) / n, 2),
        "all_min_ms": round(min(ms_all), 2),
        "all_p50_ms": _pct(ms_all, 0.50),
        "all_p75_ms": _pct(ms_all, 0.75),
        "all_p90_ms": _pct(ms_all, 0.90),
        "all_p95_ms": _pct(ms_all, 0.95),
        "all_p98_ms": _pct(ms_all, 0.98),
        "all_mean_ms": round(statistics.mean(ms_all), 2),
        "all_max_ms": round(max(ms_all), 2),
        "succ_p50_ms": _pct(ms_succ, 0.50),
        "succ_mean_ms": round(statistics.mean(ms_succ), 2) if ms_succ else 0.0,
        "succ_p98_ms": _pct(ms_succ, 0.98),
        "dur_p50_s": round(statistics.median(durs), 3) if durs else None,
        "dur_mean_s": round(statistics.mean(durs), 3) if durs else None,
        "pos_err_p50_mm": round(statistics.median(pos_mm), 4) if pos_mm else None,
        "pos_err_mean_mm": round(statistics.mean(pos_mm), 4) if pos_mm else None,
        "pos_err_p98_mm": _pct(pos_mm, 0.98) if pos_mm else None,
        "rot_err_mean_deg": round(statistics.mean(rot_deg), 4) if rot_deg else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["cubeplan_v8", "v3_mega"], required=True)
    ap.add_argument("--masses", type=float, nargs="+", default=[0.0, 3.0])
    ap.add_argument("--inner-iters", type=int, default=15)
    ap.add_argument("--max-iters", type=int, default=60)
    ap.add_argument("--escalate-threshold", type=int, default=4)
    ap.add_argument("--chomp-alpha", type=float, default=0.65)
    ap.add_argument("--out-name", type=str, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209/results"))
    args = ap.parse_args()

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

    t_load = perf_counter()
    base_fast.verify_source(ns.source)
    _, loaded = base_fast.load_models(ns.source, ns.kit)
    requests, worlds, capacity = load_full_2590(ns.pilot)
    print(f"[loaded full corpus] arm={args.arm} n_problems={len(requests)} capacity={capacity} t={perf_counter()-t_load:.2f}s", flush=True)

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
                ds_sel = [r for r in requests if r["dataset"] == dataset]
                t_setup = perf_counter()
                robot = base_fast.bind_robot(torch, ns.source, cfg, dataset, loaded[dataset], models[dataset], mass)
                with ExitStack() as ds_stack:
                    ds_stack.enter_context(stock.rollout_dynamics(robot))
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
                    cp_ctx = None
                    if args.arm == "cubeplan_v8":
                        cp_ctx = ds_stack.enter_context(install_cubeplan(
                            planner,
                            enable_homotopy_shortlist=True,
                            enable_fused_fastcertify=True,
                            enable_fastcertify_on_prm=True,
                            enable_cube_prm=True,
                            enable_chomp_lbfgs=args.chomp_alpha > 0.0,
                            chomp_alpha=args.chomp_alpha,
                        ))

                    warm_row = ds_sel[0]
                    warm_scene, _ = worlds[warm_row["case_id"]]
                    if cp_ctx is not None:
                        cp_ctx["state"]["bypass_enabled"] = False
                    ts._npu_native_force_escalation = True
                    base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    ts._npu_native_force_escalation = False
                    prewarm_ik_lbfgs_graph(planner, lambda: base_fast.plan(planner, cfg, warm_scene, warm_row, sync))
                    for _ in range(3):
                        base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    prewarm_rrt_graphs(planner)
                    if cp_ctx is not None:
                        cp_ctx["state"]["bypass_enabled"] = True
                        cp_ctx["state"]["force_eval_seed"] = True
                        for _ in range(4):
                            base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                        cp_ctx["state"]["force_eval_seed"] = False
                    sync()
                    planner.reset_seed()
                    if cp_ctx is not None:
                        cp_ctx["cube_prm"]._call_counter = 0
                        for k in cp_ctx["shortlist"].stats:
                            cp_ctx["shortlist"].stats[k] = 0.0 if k.endswith("_ms") else 0
                        for k in cp_ctx["cube_prm"].stats:
                            cp_ctx["cube_prm"].stats[k] = 0.0 if k.endswith("_ms") else 0
                        cp_ctx["state"]["bypass_attempts"] = 0
                        cp_ctx["state"]["bypass_successes"] = 0
                        cp_ctx["state"]["bypass_total_ms"] = 0.0

                    print(f"[warmed] {args.arm} mass={mass:g}kg ds={dataset} n={len(ds_sel)} t={perf_counter()-t_setup:.2f}s", flush=True)
                    t_ds0 = perf_counter()
                    ds_cert = 0
                    ds_ms_sum = 0.0
                    for i_done, row in enumerate(ds_sel, 1):
                        torch.manual_seed(2)
                        scene, boxes = worlds[row["case_id"]]
                        reply, plan_ms, _ = base_fast.plan(planner, cfg, scene, row, sync)
                        try:
                            verdict = base_fast.audit_result(reply, planner, row, boxes, proof, {})
                        except Exception as err:
                            verdict = {"native_success": False, "accepted": False, "status": f"err:{err}"}
                        acc = bool(verdict.get("accepted"))
                        ds_cert += int(acc)
                        ds_ms_sum += plan_ms
                        pe_m = verdict.get("position_error_m")
                        re_r = verdict.get("orientation_error_rad")
                        rec = {
                            "case_id": row["case_id"],
                            "dataset": dataset,
                            "scene_family": row["scene_family"],
                            "payload_kg": mass,
                            "native_success": bool(verdict.get("native_success")),
                            "accepted": acc,
                            "status": verdict.get("status", "unknown"),
                            "plan_ms": round(plan_ms, 3),
                            "attempts": int(getattr(planner, "_last_planning_attempts", 0)),
                            "planned_duration_s": round(verdict["planned_duration_s"], 4) if verdict.get("planned_duration_s") is not None else None,
                            "pos_err_mm": round(float(pe_m) * 1000.0, 4) if pe_m is not None else None,
                            "rot_err_deg": round(math.degrees(float(re_r)), 4) if re_r is not None else None,
                        }
                        records.append(rec)
                        if i_done % 250 == 0 or i_done == len(ds_sel):
                            print(
                                f"  [{args.arm} {mass:g}kg {dataset}] {i_done:4d}/{len(ds_sel)} "
                                f"cert={ds_cert}/{i_done} ({100.0*ds_cert/i_done:.2f}%) "
                                f"running_mean={ds_ms_sum/i_done:.2f}ms elapsed={perf_counter()-t_ds0:.1f}s",
                                flush=True,
                            )

                    if cp_ctx is not None:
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
    per_dataset = {}
    per_family = {}
    for mass in args.masses:
        mk = f"{mass:g}kg"
        sub = [r for r in records if r["payload_kg"] == mass]
        summary[mk] = summarize_group(sub)
        per_dataset[mk] = {
            ds: summarize_group([r for r in sub if r["dataset"] == ds])
            for ds in ("motion_benchmaker", "mpinets")
        }
        fam_map = defaultdict(list)
        for r in sub:
            fam_map[f"{r['dataset']}:{r['scene_family']}"].append(r)
        per_family[mk] = {fk: summarize_group(frows) for fk, frows in sorted(fam_map.items())}
        print(f"\n=== FULL 2590 SUMMARY [{args.arm}] {mk} ===", flush=True)
        print(json.dumps(summary[mk], indent=2), flush=True)
        print(f"--- Per Dataset [{args.arm}] {mk} ---", flush=True)
        print(json.dumps(per_dataset[mk], indent=2), flush=True)

    out_path = args.output_dir / args.out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": args.arm,
        "total_problems_per_mass": len(requests),
        "capacity": capacity,
        "summary": summary,
        "per_dataset": per_dataset,
        "per_family": per_family,
        "telemetry": telemetry,
        "records": records,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"SAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
