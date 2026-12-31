"""Unified stepwise ablation & full 120-problem benchmark runner for cuRobo v2-Fast (v0.9.0) on Ascend 910B3.

Uses the 100% untouched independent proof kit (common-proof-kit-v1 + AArch64 libfranka_geometry.so)
and exact stock Fast PRM algorithm (32 IK / 4 TrajOpt seeds, 50 initial + 25 finetune iters,
max_attempts=20, enable_graph_attempt=1, fit_graph_seed_to_bspline=True, TimeOpt 0.95 reserve).

Arms (strictly cumulative):
  B0: Stock eager TorchNPU (fast-prm-pilot120 baseline)
  S1: + Triton-Ascend Fused Swept+Speed Cuboid (LEGACY_SWEEP=False) & No-Grad PRM Cuboid + UB Self-Coll + Batch World
  S2: + Triton-Ascend Cube-Core B-Spline (relative_boundary=True) & Constant-Folded SoA Kinematics
  S3: + Triton-Ascend SoA 2-Pass RNEA (NpuPoseTorque) & CSpace State/Position + Quadratic ToolPose
  S4: + Native Ascend NPUGraph (GraphExecutor) & Unlimited-M Triton L-BFGS + Fused Wolfe
  S5: + Triton Banded-3 Cholesky/Solve + NPUGraph TimeOpt (with TritonRnea) + PRM/IK Dead-RNEA Removal
"""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import torch_npu

import run_fast_prm_npu as base_fast
from triton_v2_cuboid import install_s1_collision
from triton_v2_kinematics import install_s2_kinematics
from triton_v2fast_bspline import install_s2_bspline_v090
from triton_v2fast_costs import install_s3_costs_v090
from triton_v2fast_rnea import install_s3_rnea_v090
from triton_v2fast_timeopt import install_v2fast_timeopt
from v2fast_npu_graph import install_s4_npu_graph_and_lbfgs_v090
from v2_host_accel import install_wave3a_host_accel
from v2_stage1_stage2 import optimize_v2_prm_and_ik
from triton_v2_prm import install_v2_prm_accel

PANEL15 = [0, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 103, 110, 113]


def pct(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] * (1.0 - (idx - lo)) + s[hi] * (idx - lo)


def attach_stage_timer(planner, sync, enabled_box, sync_stages=False):
    totals = {
        "ik_ms": 0.0, "prm_ms": 0.0, "fitter_ms": 0.0, "trajopt_ms": 0.0, "timeopt_ms": 0.0,
        "ik_calls": 0, "prm_calls": 0, "fitter_calls": 0, "trajopt_calls": 0, "timeopt_calls": 0,
    }
    restores = []

    def wrap(obj, attr, key_ms, key_calls):
        if obj is None or not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)

        @wraps(orig)
        def timed(*args, **kwargs):
            if not enabled_box[0]:
                return orig(*args, **kwargs)
            if sync_stages:
                sync()
            t0 = perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                if sync_stages:
                    sync()
                totals[key_ms] += (perf_counter() - t0) * 1000.0
                totals[key_calls] += 1

        setattr(obj, attr, timed)
        restores.append(lambda: setattr(obj, attr, orig))

    wrap(planner.ik_solver, "solve_pose", "ik_ms", "ik_calls")
    wrap(planner.graph_planner, "find_path", "prm_ms", "prm_calls")
    if getattr(planner, "graph_seed_fitter", None) is not None:
        wrap(planner.graph_seed_fitter, "fit", "fitter_ms", "fitter_calls")
    wrap(planner.trajopt_solver, "solve_pose", "trajopt_ms", "trajopt_calls")
    # Also time TimeOptSolver.timeopt cleanly (subset of trajopt_ms, reported separately!)
    from curobo._src.solver.solver_timeopt import TimeOptSolver
    wrap(TimeOptSolver, "timeopt", "timeopt_ms", "timeopt_calls")
    return totals, restores


_FITTER_SCALAR_CACHE = {}


def _cached_scalar(ref: torch.Tensor, val: float) -> torch.Tensor:
    key = (ref.device, ref.dtype, float(val))
    t = _FITTER_SCALAR_CACHE.get(key)
    if t is None:
        t = ref.new_tensor(float(val))
        _FITTER_SCALAR_CACHE[key] = t
    return t


@contextmanager
def install_v2fast_fitter(checkout: Path, kit: Path, enable_graph: bool = False):
    """Install the exact pinned packed-native graph-seed fitter with optional zero-H2D NPUGraph."""
    from types import SimpleNamespace
    from curobo._src.motion import motion_planner

    fitter_root = str((kit / "src/compat/fast-seed-fitter").resolve())
    if fitter_root not in sys.path:
        sys.path.insert(0, fitter_root)
    import packed_irls
    import torch_fit_steps
    from packed_irls import load_packed_irls_fitter
    from seed_fitter_variants import load_packed_native_fitter, rebind

    original = motion_planner._create_graph_seed_fitter

    def create(config, trajopt_solver, num_lanes):
        if not config.fit_graph_seed_to_bspline:
            return original(config, trajopt_solver, num_lanes)
        transition = trajopt_solver.transition_model
        if transition.control_space not in motion_planner.ControlSpace.bspline_types():
            return original(config, trajopt_solver, num_lanes)
        _, fitter_type = load_packed_native_fitter(
            checkout, load_packed_irls_fitter, torch, torch_fit_steps, packed_irls
        )
        if enable_graph:
            from triton_v2fast_bspline import triton_bspline_launch_forward
            from triton_v2fast_fitter import (
                fast_derivative_scale_kernel,
                fast_initialize_fit_kernel,
                fast_packed_irls_kernel,
                triton_resample_dense_kernel,
            )

            orig_solve = fitter_type._solve_irls_step
            orig_resample = fitter_type._resample_by_arc_length
            orig_fit_fixed = fitter_type._fit_fixed_shape
            orig_launch_fwd = fitter_type._launch_forward
            orig_traj_cu = orig_launch_fwd.__globals__["trajectory_cu"]
            kernels = SimpleNamespace(**{
                **vars(orig_solve.__globals__["seed_fitter_cu"]),
                "launch_resample_dense_kernel": triton_resample_dense_kernel,
                "launch_initialize_fit_kernel": fast_initialize_fit_kernel,
                "launch_derivative_scale_kernel": fast_derivative_scale_kernel,
                "launch_solve_irls_kernel": fast_packed_irls_kernel,
            })
            traj_kernels = SimpleNamespace(**{
                **vars(orig_traj_cu),
                "launch_bspline_interpolation_forward_kernel": (
                    lambda *a, _fb=orig_traj_cu.launch_bspline_interpolation_forward_kernel: triton_bspline_launch_forward(*a, _fallback=_fb)
                ),
            })

            class GraphPackedNativeFitter(fitter_type):
                _resample_by_arc_length = rebind(orig_resample, seed_fitter_cu=kernels)
                _solve_irls_step = rebind(orig_solve, seed_fitter_cu=kernels)
                _fit_fixed_shape = rebind(orig_fit_fixed, seed_fitter_cu=kernels)
                _launch_forward = rebind(orig_launch_fwd, trajectory_cu=traj_kernels)

                @torch.no_grad()
                def fit(self, target_position, start_state, goal_position):
                    self._initialize_normal_operator()
                    cur_lanes = int(target_position.shape[0])
                    n_lanes = int(self.config.num_lanes)
                    if cur_lanes != n_lanes:
                        # Support dynamic multi-env batch sizes (e.g. B=1..max_batch_size).
                        if cur_lanes > n_lanes and cur_lanes % n_lanes == 0:
                            outs = []
                            s_all = self._start(start_state)
                            for off in range(0, cur_lanes, n_lanes):
                                sl = slice(off, off + n_lanes)
                                tp_c = target_position[sl].contiguous()
                                st_c = tuple(t[sl].contiguous() for t in s_all)
                                gp_c = goal_position[sl].contiguous()
                                if hasattr(torch, "npu") and torch.npu.is_current_stream_capturing():
                                    outs.append(self._fit_fixed_shape(tp_c, *st_c, gp_c))
                                else:
                                    outs.append(self._executor(tp_c, *st_c, gp_c, clone_outputs=True))
                            return torch.cat(outs, dim=0)
                        self._validate_fit_inputs(target_position, start_state, goal_position)
                    self._validate_fit_inputs(target_position, start_state, goal_position)
                    if hasattr(torch, "npu") and torch.npu.is_current_stream_capturing():
                        return self._fit_fixed_shape(
                            target_position,
                            *self._start(start_state),
                            goal_position,
                        )
                    return self._executor(
                        target_position,
                        *self._start(start_state),
                        goal_position,
                        clone_outputs=False,
                    )

            eff_lanes = int(num_lanes) * max(1, int(getattr(config, "max_batch_size", 1)))
            fitter = GraphPackedNativeFitter.from_transition_model(transition, eff_lanes, use_cuda_graph=False)
            fitter._executor._use_cuda_graph = True
            return fitter
        return fitter_type.from_transition_model(transition, num_lanes, use_cuda_graph=False)

    with patch.object(motion_planner, "_create_graph_seed_fitter", create):
        yield


def create_planner_v090(robot, cfg, capacity, use_graph: bool):
    from curobo._src.graph_planner.graph_planner_prm import PRMGraphPlanner
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    import timeopt_stock_cuda as native

    opts = base_fast.planner_kwargs(robot, cfg, capacity)
    opts["use_cuda_graph"] = bool(use_graph)
    settings = MotionPlannerCfg.create(**opts)
    planner = MotionPlanner(settings)
    native.require(
        type(planner.graph_planner) is PRMGraphPlanner
        and settings.fit_graph_seed_to_bspline
        and settings.trajopt_solver_config.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics
        and settings.trajopt_solver_config.enable_timeopt
        and settings.trajopt_solver_config.initial_check_interval == 50,
        "PRM plan dynamics/timeopt profile changed",
    )
    return planner


def main():
    parser = argparse.ArgumentParser()
    for name in ("pilot", "source", "kit", "matched-worlds"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--proof-library", type=Path, required=True)
    parser.add_argument("--proof-library-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("B0", "S1", "S2", "S3", "S4", "S5"), required=True)
    parser.add_argument("--masses", type=float, nargs="+", default=[0.0, 3.0])
    parser.add_argument("--indices", type=int, nargs="+", default=None)
    parser.add_argument("--panel15", action="store_true")
    parser.add_argument("--all120", action="store_true")
    parser.add_argument("--sync-stages", action="store_true")
    args = parser.parse_args()

    if args.all120:
        indices = list(range(120))
    elif args.panel15:
        indices = list(PANEL15)
    elif args.indices is not None:
        indices = list(args.indices)
    else:
        indices = list(PANEL15)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    torch.npu.config.allow_internal_format = False

    from curobo import runtime
    from curobo._src.types.device_cfg import DeviceCfg
    from fast_integrated_fitter_probe_v2 import install_overlay, verify_config
    import timeopt_pose as stock

    arm_level = {"B0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 5}[args.arm]
    use_graph = arm_level >= 4

    runtime.torch_compile = False
    runtime.cuda_graphs = use_graph
    device = torch.device("npu:0")
    cfg = DeviceCfg(device=device)
    sync = lambda: torch.npu.synchronize(device)

    args.source = args.source.resolve(strict=True)
    base_fast.verify_source(args.source)
    requests = base_fast.bind_requests(args.pilot)
    _, loaded = base_fast.load_models(args.source, args.kit)
    worlds, world_hash = base_fast.bind_worlds(args.matched_worlds, requests)
    capacity = max(len(boxes) for _, boxes in worlds.values())
    selected_all = [(idx, requests[idx]) for idx in indices]

    records = []
    stage_notes = []

    with ExitStack() as outer:
        if arm_level >= 1:
            outer.enter_context(install_s1_collision(enable_batch_world=True))
        if arm_level >= 2:
            outer.enter_context(install_s2_bspline_v090())
            outer.enter_context(install_s2_kinematics())
        if arm_level >= 3:
            outer.enter_context(install_s3_rnea_v090())
            outer.enter_context(install_s3_costs_v090())
        if arm_level >= 4:
            outer.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
            outer.enter_context(install_wave3a_host_accel())
        if arm_level >= 5:
            outer.enter_context(install_v2_prm_accel())

        for mass in args.masses:
            models = base_fast.models_for_mass(loaded, mass)
            proof = base_fast.make_proof(args, models)
            for dataset in ("motion_benchmaker", "mpinets"):
                ds_sel = [(idx, r) for idx, r in selected_all if r["dataset"] == dataset]
                if not ds_sel:
                    continue
                random.seed(2)
                np.random.seed(2)
                torch.manual_seed(2)
                t_setup = perf_counter()
                robot = base_fast.bind_robot(torch, args.source, cfg, dataset, loaded[dataset], models[dataset], mass)

                with ExitStack() as pstack:
                    torque_calls = pstack.enter_context(stock.rollout_dynamics(robot))
                    with install_v2fast_fitter(args.source, args.kit, enable_graph=(arm_level >= 5)):
                        planner = create_planner_v090(robot, cfg, capacity, use_graph=use_graph)
                    verify_config(planner.graph_seed_fitter)
                    pstack.enter_context(install_v2fast_timeopt(
                        planner.trajopt_solver,
                        scale=0.95,
                        enable_triton_band=(arm_level >= 5),
                        enable_triton_rnea=(arm_level >= 3),
                        enable_graph=(arm_level >= 5),
                        enable_triton_sparse=(arm_level >= 5),
                    ))
                    if arm_level >= 5:
                        s5_info = optimize_v2_prm_and_ik(planner)
                        stage_notes.append({"mass": mass, "dataset": dataset, **s5_info})
                    print(f"[built] arm={args.arm} mass={mass:g}kg dataset={dataset} t={perf_counter()-t_setup:.2f}s", flush=True)

                    enabled_box = [False]
                    st_totals, st_restores = attach_stage_timer(planner, sync, enabled_box, sync_stages=args.sync_stages)
                    try:
                        # Two unscored warmups per dataset & mass (identical to official Fast PRM protocol!)
                        warm_row = ds_sel[0][1]
                        warm_scene, _ = worlds[warm_row["case_id"]]
                        for wi in range(2):
                            tw = perf_counter()
                            base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                            print(f"[warmup {wi+1}/2] done in {perf_counter()-tw:.2f}s", flush=True)
                        if planner.graph_planner is not None:
                            _ws = torch.zeros((2, planner.graph_planner.action_dim), device=device, dtype=torch.float32)
                            planner.graph_planner.check_samples_feasibility(_ws)
                            planner.graph_planner.reset_buffer()
                            sync()
                        print(
                            f"[warmed] arm={args.arm} mass={mass:g}kg dataset={dataset} "
                            f"setup_and_warmup_s={perf_counter()-t_setup:.2f}",
                            flush=True,
                        )

                        for i_done, (idx, row) in enumerate(ds_sel, 1):
                            torch.manual_seed(2)
                            scene, boxes = worlds[row["case_id"]]
                            for k in st_totals:
                                st_totals[k] = 0.0 if k.endswith("_ms") else 0
                            before_tc = Counter(torque_calls)
                            enabled_box[0] = True
                            try:
                                reply, plan_ms, req_ms = base_fast.plan(planner, cfg, scene, row, sync)
                            finally:
                                enabled_box[0] = False
                            delta_tc = dict(Counter(torque_calls) - before_tc)
                            t_aud = perf_counter()
                            arrays = {}
                            try:
                                verdict = base_fast.audit_result(reply, planner, row, boxes, proof, arrays)
                            except (ValueError, KeyError, AttributeError) as err:
                                verdict = {
                                    "native_success": reply is not None and bool(reply.success.item()),
                                    "accepted": False,
                                    "status": "audit_unavailable",
                                    "detail": str(err),
                                }
                            audit_ms = (perf_counter() - t_aud) * 1000.0
                            rec = {
                                "index": idx,
                                "case_id": row["case_id"],
                                "request_sha256": row["request_sha256"],
                                "dataset": dataset,
                                "scene_family": row["scene_family"],
                                "payload_kg": mass,
                                "n_cuboids": len(boxes),
                                "status": verdict["status"],
                                "native_success": bool(verdict.get("native_success")),
                                "accepted": bool(verdict.get("accepted")),
                                "geometry_certified": verdict.get("geometry_certified"),
                                "kinematic_certified": verdict.get("kinematic_certified"),
                                "torque_certified": verdict.get("sampled_torque_within_limits"),
                                "planned_duration_s": verdict.get("planned_duration_s"),
                                "issued_duration_s": verdict.get("issued_duration_s"),
                                "plan_ms": round(plan_ms, 3),
                                "upload_ms": round(max(req_ms - plan_ms, 0.0), 3),
                                "audit_ms": round(audit_ms, 3),
                                "route_calls": planner.last_graph_calls,
                                "rollout_torque_calls": delta_tc,
                                "stages": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st_totals.items()},
                            }
                            records.append(rec)
                            print(
                                f"  [{i_done:3d}/{len(ds_sel):3d}] idx={idx:3d} {mass:g}kg {row['case_id']:40s} "
                                f"plan={rec['plan_ms']:8.1f}ms (ik={st_totals['ik_ms']:.1f} prm={st_totals['prm_ms']:.1f} "
                                f"fit={st_totals['fitter_ms']:.1f} traj={st_totals['trajopt_ms']:.1f} to={st_totals['timeopt_ms']:.1f}) "
                                f"status={rec['status']}",
                                flush=True,
                            )
                    finally:
                        for fn in reversed(st_restores):
                            fn()
                    del planner
                del robot
                torch.npu.empty_cache()

    summary = {}
    for mass in args.masses:
        sub = [r for r in records if r["payload_kg"] == mass]
        if not sub:
            continue
        pms = [r["plan_ms"] for r in sub]
        acc_pms = [r["plan_ms"] for r in sub if r["accepted"]]
        summary[f"{mass:g}kg"] = {
            "count": len(sub),
            "certified": sum(1 for r in sub if r["accepted"]),
            "native_success": sum(1 for r in sub if r["native_success"]),
            "statuses": dict(Counter(r["status"] for r in sub)),
            "min_ms": round(min(pms), 2),
            "p50_ms": round(statistics.median(pms), 2),
            "p95_ms": round(pct(pms, 0.95), 2),
            "max_ms": round(max(pms), 2),
            "accepted_p50_ms": round(statistics.median(acc_pms), 2) if acc_pms else None,
            "ik_p50_ms": round(statistics.median([r["stages"]["ik_ms"] for r in sub]), 2),
            "prm_p50_ms": round(statistics.median([r["stages"]["prm_ms"] for r in sub]), 2),
            "fitter_p50_ms": round(statistics.median([r["stages"]["fitter_ms"] for r in sub]), 2),
            "trajopt_p50_ms": round(statistics.median([r["stages"]["trajopt_ms"] for r in sub]), 2),
            "timeopt_p50_ms": round(statistics.median([r["stages"]["timeopt_ms"] for r in sub]), 2),
            "upload_p50_ms": round(statistics.median([r["upload_ms"] for r in sub]), 2),
        }

    out = {
        "arm": args.arm,
        "device": torch.npu.get_device_name(0),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "matched_worlds_sha256": world_hash,
        "indices": indices,
        "masses": args.masses,
        "stage_notes": stage_notes,
        "summary": summary,
        "records": records,
    }
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import os, sys, traceback
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
