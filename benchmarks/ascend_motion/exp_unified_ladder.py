"""Unified Single-Harness Evaluation Ladder for AscendMotion (Ascend 910B3 & 950PR).

Cleanly separates EVERY systems engineering rung (100% unmodified stock cuRoboV2-Fast algorithm)
from EVERY algorithmic co-design pillar in ONE single deterministic harness:

  Systems Porting Baselines (100% Stock cuRoboV2-Fast Algo: LBFGS 25/50/50 + Finetune + TimeOpt 511/10 + BiRRT):
    - B2_pure_port          : Pure 1:1 Triton + NPUGraph kernel port (0% custom patches)
    - B3_sys_hygiene        : + Zero-sync host accel & dead-RNEA removal (100% stock algo)
    - B4_unif_graph_stock   : + Bit-exact end-to-end static NPUGraph unification (pre-opt, post-opt,
                              TimeOpt, RRT growth, analytic linear fit, self-coll top-k cap; 100% stock algo!)
    - B4_stock_plus_cert    : Safety-matched control = B4_unif_graph_stock + modular Pillar 3 Lipschitz Certifier

  AscendMotion Co-Design Progression (All atop B4 in the exact same harness):
    - P2a_depth_collapse    : B4 + Serial-Depth Collapse (Adaptive 15/60 early-exit L-BFGS w/ lazy finetune
                              + 255/8 Banded-IPM TimeOpt + 8mm opt repulsion margin)
    - P1_on_B4              : B4 + Pillar 1 (Wave-Parallel Multi-Homotopy Seeding) directly atop stock B4
    - P2a_plus_P1           : B4 + Serial-Depth Collapse + Pillar 1
    - AM_speed              : AscendMotion Speed Mode (B4 + Pillar 1 + Full Pillar 2: Depth Collapse + Direct TimeOpt + CHOMP GEMM)
    - AM_cert               : AscendMotion-Cert Mode (AM_speed + Pillar 3 Batched Continuous Lipschitz Certifier,
                              using principled 0.0mm discrete ir4 contact bound since Pillar 3 certifies exact continuous safety!)
    - AM_cert_tc2           : Legacy AM_cert with +2mm discrete ir4 cushion (for clean comparison)
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch_npu

import run_fast_prm_npu as base_fast
from eval_iros_full2590 import load_full_2590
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
from triton_v2fast_post_accel import install_v2fast_post_accel
from v2fast_npu_native import (
    patch_timeopt_npu_cfg,
    configure_npu_native_trajopt_settings,
    install_v2fast_npu_native,
    install_unified_end2end_graphs,
    install_analytic_linear_seed_fitter,
    install_adaptive_self_coll_topk,
    install_v2_rrt_accel,
    install_disable_event_timers,
    prewarm_ik_lbfgs_graph,
    prewarm_rrt_graphs,
)
from npu_cubeplan import install_cubeplan
from npu_lipschitz_certifier import install_lipschitz_certification

ROOT = Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209")
OLD = ROOT.parent / "fast-prm-pilot120-910b-20261208-CX7yFA"

ARM_SPECS = {
    "B2_pure_port":              dict(hyg=False, unif=False, depth=False, p1=False, p2_full=False, chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "B3_sys_hygiene":            dict(hyg=True,  unif=False, depth=False, p1=False, p2_full=False, chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "B4_unif_graph_stock":       dict(hyg=True,  unif=True,  depth=False, p1=False, p2_full=False, chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "B4_stock_plus_cert":        dict(hyg=True,  unif=True,  depth=False, p1=False, p2_full=False, chomp=False, native_bypass=False, p3=True,  tc_mm=0.0),
    "P2a_depth_collapse":        dict(hyg=True,  unif=True,  depth=True,  p1=False, p2_full=False, chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "P2a_plus_cert":             dict(hyg=True,  unif=True,  depth=True,  p1=False, p2_full=False, chomp=False, native_bypass=False, p3=True,  tc_mm=0.0),
    "P1_on_B4":                  dict(hyg=True,  unif=True,  depth=False, p1=True,  p2_full=False, chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "P2a_plus_P1":               dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=False, chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "P2a_P1_native_bypass":      dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=False, chomp=False, native_bypass=True,  p3=False, tc_mm=0.0),
    "P2a_P1_native_bypass_cert": dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=False, chomp=False, native_bypass=True,  p3=True,  tc_mm=0.0),
    "AM_speed_nochomp_tc0":      dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=True,  chomp=False, native_bypass=False, p3=False, tc_mm=0.0),
    "AM_cert_nochomp":           dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=True,  chomp=False, native_bypass=False, p3=True,  tc_mm=0.0),
    "AM_speed_tc0":              dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=True,  chomp=True,  native_bypass=False, p3=False, tc_mm=0.0),
    "AM_speed":                  dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=True,  chomp=True,  native_bypass=False, p3=False, tc_mm=2.0),
    "AM_cert":                   dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=True,  chomp=True,  native_bypass=False, p3=True,  tc_mm=0.0),
    "AM_cert_tc2":               dict(hyg=True,  unif=True,  depth=True,  p1=True,  p2_full=True,  chomp=True,  native_bypass=False, p3=True,  tc_mm=2.0),
}


def _sha256_file(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, required=True, choices=list(ARM_SPECS.keys()))
    ap.add_argument("--scope", type=str, default="120", choices=["120", "full"])
    ap.add_argument("--masses", type=float, nargs="+", default=[0.0, 3.0])
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-dir", type=str, default="results/unified_ladder")
    args = ap.parse_args()

    spec = ARM_SPECS[args.arm]
    ns = argparse.Namespace(
        kit=OLD,
        source=(OLD / "data/curobo-v0.9.0-timeopt-study").resolve(strict=True),
        pilot=OLD / "pilot",
        matched_worlds=OLD / "frozen-input.json",
        proof_library=OLD / "geometry/libfranka_geometry.so",
        proof_library_sha256=(OLD / "geometry/lib.sha256").read_text().strip().split()[0],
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

    _, loaded = base_fast.load_models(ns.source, ns.kit)
    if args.scope == "full":
        requests, worlds, capacity = load_full_2590(ns.pilot)
    else:
        requests = base_fast.bind_requests(ns.pilot)
        worlds, _ = base_fast.bind_worlds(ns.matched_worlds, requests)
        capacity = max(len(b) for _, b in worlds.values())

    records = []
    telemetry = {}
    with ExitStack() as stack:
        # Shared 1:1 Triton + NPUGraph operator substrate (identical across ALL arms)
        stack.enter_context(install_s1_collision(enable_batch_world=True))
        stack.enter_context(install_s2_kinematics())
        stack.enter_context(install_s2_bspline_v090())
        stack.enter_context(install_s3_costs_v090())
        stack.enter_context(install_s3_rnea_v090())
        stack.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
        if spec["hyg"]:
            stack.enter_context(install_wave3a_host_accel())
        if spec["depth"]:
            stack.enter_context(patch_timeopt_npu_cfg(255, 8))

        for mass in args.masses:
            models = base_fast.models_for_mass(loaded, mass)
            proof = base_fast.make_proof(ns, models)
            for dataset in ("motion_benchmaker", "mpinets"):
                ds_all = [r for r in requests if r["dataset"] == dataset]
                ds_sel = [r for i, r in enumerate(ds_all) if (i % args.num_shards) == args.shard_id]
                if not ds_sel:
                    continue
                robot = base_fast.bind_robot(torch, ns.source, cfg, dataset, loaded[dataset], models[dataset], mass)
                with ExitStack() as ds_stack:
                    ds_stack.enter_context(stock.rollout_dynamics(robot))
                    with install_v2fast_fitter(ns.source, ns.kit, enable_graph=True):
                        opts = base_fast.planner_kwargs(robot, cfg, capacity)
                        opts["use_cuda_graph"] = True
                        opts["graph_planner_algorithm"] = "rrt"
                        if spec.get("native_bypass", False):
                            opts["always_run_trajopt"] = False
                            opts["run_trajopt_on_graph_seed"] = False
                        settings = MotionPlannerCfg.create(**opts)
                        if spec["depth"]:
                            configure_npu_native_trajopt_settings(settings, inner_iters=15, check_interval=15, max_iters=60)
                        planner = MotionPlanner(settings)

                    ds_stack.enter_context(install_v2fast_timeopt(
                        planner.trajopt_solver, scale=0.95, enable_triton_band=True,
                        enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
                    ))
                    if spec["hyg"]:
                        optimize_v2_prm_and_ik(planner)

                    ts = planner.trajopt_solver
                    if spec["unif"] and not spec["depth"]:
                        # 100% BIT-EXACT static graph unification + zero-math-change kernels, STOCK L-BFGS/finetune/TimeOpt!
                        ds_stack.enter_context(install_v2fast_post_accel())
                        ds_stack.enter_context(install_unified_end2end_graphs(ts, enable_unified_preopt=True))
                        ds_stack.enter_context(install_analytic_linear_seed_fitter(ts, planner))
                        ds_stack.enter_context(install_disable_event_timers())
                        ds_stack.enter_context(install_adaptive_self_coll_topk(64))
                        ds_stack.enter_context(install_v2_rrt_accel(planner, auto_prewarm=True, enable_shortcut=True))
                    elif spec["depth"]:
                        ds_stack.enter_context(install_v2fast_npu_native(
                            ts, planner=planner, finetune_attempts=0, finetune_iters=30,
                            lazy_finetune=True, enable_unified_graphs=True, enable_unified_preopt=True,
                            enable_post_accel=True, opt_activation_add_m=0.008, enable_analytic_linfit=True,
                            disable_event_timers=True, self_coll_ktop_cap=64,
                            escalate_attempt_threshold=4, enable_rrt_accel=True, decouple_opt_rnea=False,
                        ))

                    cp_ctx = None
                    if spec["p1"] or spec["p2_full"]:
                        cp_ctx = ds_stack.enter_context(install_cubeplan(
                            planner,
                            enable_homotopy_shortlist=spec["p1"],
                            enable_fused_fastcertify=spec["p2_full"],
                            enable_fastcertify_on_prm=spec["p2_full"],
                            enable_cube_prm=spec["p1"],
                            enable_chomp_lbfgs=spec.get("chomp", spec["p2_full"]),
                            chomp_alpha=0.65,
                            trajopt_cert_clearance_m=spec["tc_mm"] * 1e-3,
                        ))

                    native_bypass_stats = {"calls": 0, "hits": 0}
                    if spec.get("native_bypass", False):
                        # Graph-safe upstream native seed-bypass: prevent ResultProcessor NPUGraph
                        # recapture thrashing (~969 ms) while preserving 100% upstream _evaluate_seed_impl logic!
                        orig_eval_seed = ts._evaluate_seed_impl
                        def _graphsafe_native_eval(*a, _orig=orig_eval_seed, _ts=ts, _st=native_bypass_stats, **kw):
                            _st["calls"] += 1
                            rp = _ts._result_processor
                            old_cg = getattr(rp, "_use_cuda_graph", None)
                            if old_cg is not None:
                                rp._use_cuda_graph = False
                            try:
                                res = _orig(*a, **kw)
                            finally:
                                if old_cg is not None:
                                    rp._use_cuda_graph = old_cg
                            if res is not None and bool(torch.count_nonzero(res.success).item()):
                                _st["hits"] += 1
                            return res
                        ts._evaluate_seed_impl = _graphsafe_native_eval

                    lip_cert = None
                    if spec["p3"]:
                        lip_cert = ds_stack.enter_context(install_lipschitz_certification(planner, batch_size=256))

                    # Clean steady-state warmup (identical protocol across all arms)
                    warm_row = ds_all[0]
                    warm_scene, _ = worlds[warm_row["case_id"]]
                    if cp_ctx is not None:
                        cp_ctx["state"]["bypass_enabled"] = False
                    if spec["depth"]:
                        ts._npu_native_force_escalation = True
                        base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                        ts._npu_native_force_escalation = False
                    prewarm_ik_lbfgs_graph(planner, lambda: base_fast.plan(planner, cfg, warm_scene, warm_row, sync))
                    for _ in range(3):
                        base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    if spec["unif"]:
                        prewarm_rrt_graphs(planner)
                    if cp_ctx is not None and spec["p2_full"]:
                        cp_ctx["state"]["bypass_enabled"] = True
                        cp_ctx["state"]["force_eval_seed"] = True
                        for _ in range(4):
                            base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                        cp_ctx["state"]["force_eval_seed"] = False
                    sync()
                    planner.reset_seed()
                    if lip_cert is not None:
                        for k in lip_cert.stats:
                            lip_cert.stats[k] = 0.0 if k.endswith("_ms") else 0
                    if cp_ctx is not None:
                        cp_ctx["state"]["bypass_attempts"] = 0
                        cp_ctx["state"]["bypass_successes"] = 0
                        cp_ctx["state"]["bypass_total_ms"] = 0.0
                    native_bypass_stats["calls"] = 0
                    native_bypass_stats["hits"] = 0

                    t0 = perf_counter()
                    ds_ok = 0
                    ds_nat = 0
                    ms_arr = []
                    for row in ds_sel:
                        torch.manual_seed(2)
                        scene, boxes = worlds[row["case_id"]]
                        bp_before = (cp_ctx["state"]["bypass_successes"] if cp_ctx is not None else 0) + native_bypass_stats["hits"]
                        reply, plan_ms, _ = base_fast.plan(planner, cfg, scene, row, sync)
                        bp_after = (cp_ctx["state"]["bypass_successes"] if cp_ctx is not None else 0) + native_bypass_stats["hits"]
                        arr_buf = {}
                        try:
                            verdict = base_fast.audit_result(reply, planner, row, boxes, proof, arr_buf)
                        except Exception as err:
                            verdict = {"native_success": False, "accepted": False, "status": f"err:{err}"}
                        acc = bool(verdict.get("accepted"))
                        nat = bool(verdict.get("native_success"))
                        ds_ok += int(acc)
                        ds_nat += int(nat)
                        ms_arr.append(plan_ms)
                        pe_m = verdict.get("position_error_m")
                        re_r = verdict.get("orientation_error_rad")
                        pl_rad = None
                        tau_frac = None
                        if acc and "verified_sample_torque" in arr_buf:
                            try:
                                tau_arr = np.asarray(arr_buf["verified_sample_torque"], dtype=float)
                                lo_e, hi_e = proof.models[dataset]["limits_effort"]
                                lim_e = np.maximum(np.abs(lo_e), np.abs(hi_e))
                                tau_frac = round(float(np.max(np.abs(tau_arr) / np.maximum(lim_e, 1e-6))), 4)
                            except Exception:
                                pass
                        records.append({
                            "case_id": row["case_id"],
                            "dataset": dataset,
                            "scene_family": row["scene_family"],
                            "payload_kg": mass,
                            "native_success": nat,
                            "accepted": acc,
                            "status": verdict.get("status", "unknown"),
                            "plan_ms": round(plan_ms, 3),
                            "attempts": int(getattr(planner, "_last_planning_attempts", 0)),
                            "bypass_hit": bool(bp_after > bp_before),
                            "planned_duration_s": round(float(verdict["planned_duration_s"]), 4) if verdict.get("planned_duration_s") is not None else None,
                            "issued_duration_s": round(float(verdict["issued_duration_s"]), 4) if verdict.get("issued_duration_s") is not None else None,
                            "peak_torque_frac": tau_frac,
                            "pos_err_mm": round(float(pe_m) * 1e3, 4) if pe_m is not None else None,
                            "rot_err_deg": round(float(re_r) * 57.2957795, 4) if re_r is not None else None,
                        })
                    arr = np.array(ms_arr, float)
                    ds_tel = {}
                    if lip_cert is not None:
                        ds_tel["lipschitz"] = dict(lip_cert.stats)
                    if cp_ctx is not None:
                        ds_tel["bypass"] = {
                            "attempts": int(cp_ctx["state"]["bypass_attempts"]),
                            "successes": int(cp_ctx["state"]["bypass_successes"]),
                            "total_ms": round(float(cp_ctx["state"]["bypass_total_ms"]), 3),
                        }
                        if cp_ctx.get("chomp_stats") is not None:
                            ds_tel["chomp"] = dict(cp_ctx["chomp_stats"])
                    if spec.get("native_bypass", False):
                        ds_tel["native_bypass"] = dict(native_bypass_stats)
                    if ds_tel:
                        telemetry[f"{mass:g}kg:{dataset}"] = ds_tel
                    print(
                        f"[{args.arm} s{args.shard_id}/{args.num_shards}] {mass:g}kg {dataset}: "
                        f"ok={ds_ok}/{len(ds_sel)} fail={ds_nat - ds_ok} "
                        f"p50={np.percentile(arr,50,method='linear'):.2f} mean={arr.mean():.2f} "
                        f"p95={np.percentile(arr,95,method='linear'):.2f} wall={perf_counter()-t0:.1f}s",
                        flush=True,
                    )
                torch.npu.empty_cache()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = f"_shard{args.shard_id}" if args.num_shards > 1 else ""
    out_path = out_dir / f"910b3_{args.scope}_{args.arm}{suf}.json"
    provenance = {
        "exp_unified_ladder.py": _sha256_file(ROOT / "exp_unified_ladder.py"),
        "npu_cubeplan.py": _sha256_file(ROOT / "npu_cubeplan.py"),
        "v2fast_npu_native.py": _sha256_file(ROOT / "v2fast_npu_native.py"),
        "v2_host_accel.py": _sha256_file(ROOT / "v2_host_accel.py"),
        "npu_stage3_trajopt_algorithms.py": _sha256_file(ROOT / "npu_stage3_trajopt_algorithms.py"),
        "npu_lipschitz_certifier.py": _sha256_file(ROOT / "npu_lipschitz_certifier.py"),
        "libfranka_geometry.so": _sha256_file(OLD / "geometry/libfranka_geometry.so"),
        "frozen-input.json": _sha256_file(OLD / "frozen-input.json"),
    }
    out_path.write_text(json.dumps({
        "device": torch.npu.get_device_name(0),
        "arm": args.arm,
        "scope": args.scope,
        "spec": spec,
        "provenance": provenance,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "telemetry": telemetry,
        "records": records,
    }, indent=2), encoding="utf-8")
    # Print pooled summary per payload
    for mass in args.masses:
        sub = [r for r in records if float(r["payload_kg"]) == float(mass)]
        ms = np.array([r["plan_ms"] for r in sub], float)
        ok_ms = np.array([r["plan_ms"] for r in sub if r["accepted"]], float)
        ok = sum(1 for r in sub if r["accepted"])
        fail = sum(1 for r in sub if r["native_success"] and not r["accepted"])
        print(f"SUMMARY {args.arm} {mass:g}kg: ok={ok}/{len(sub)} ({100*ok/len(sub):.2f}%) fail={fail} "
              f"p50={np.percentile(ms,50,method='linear'):.2f} mean={ms.mean():.2f} "
              f"certMn={ok_ms.mean() if len(ok_ms) else 0:.2f} p95={np.percentile(ms,95,method='linear'):.2f}", flush=True)
    print(f"SAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
