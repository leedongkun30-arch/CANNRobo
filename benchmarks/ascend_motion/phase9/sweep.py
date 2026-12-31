"""Run the Phase 9 Franka benchmark and audit each native success."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import json
import os
os.environ["TRITON_CACHE_DIR"] = "/workspace/phase9/triton-cache"
os.environ["WARP_CACHE_PATH"] = "/workspace/phase9/warp-cache"
from pathlib import Path
from time import perf_counter
import types
from types import SimpleNamespace

import torch
import torch._dynamo

torch._dynamo.config.disable = True

import sys

# Pure-Python import stub for optional NVIDIA cuda.* (replaced at runtime by Triton-Ascend TimeOpt)
if "cuda.core" not in sys.modules:
    _cuda_mod = types.ModuleType("cuda")
    _cuda_mod.__path__ = []
    _cuda_core = types.ModuleType("cuda.core")
    _cuda_bind = types.ModuleType("cuda.bindings")
    _cuda_bind.__path__ = []
    _cuda_rt = types.ModuleType("cuda.bindings.runtime")
    _cuda_drv = types.ModuleType("cuda.bindings.driver")

    class _DummyCudaObj:
        def __init__(self, *a, **kw):
            pass

        def __call__(self, *a, **kw):
            return None

    for _attr in ("LaunchConfig", "Device", "Program", "ProgramOptions", "ObjectCode", "Stream", "launch"):
        setattr(_cuda_core, _attr, _DummyCudaObj)
    _cuda_mod.core = _cuda_core
    _cuda_mod.bindings = _cuda_bind
    _cuda_bind.runtime = _cuda_rt
    _cuda_bind.driver = _cuda_drv
    sys.modules["cuda"] = _cuda_mod
    sys.modules["cuda.core"] = _cuda_core
    sys.modules["cuda.bindings"] = _cuda_bind
    sys.modules["cuda.bindings.runtime"] = _cuda_rt
    sys.modules["cuda.bindings.driver"] = _cuda_drv

import numpy as np
import torch_npu
import yaml

import run_fast_prm_npu as base_fast
from batched_numpy_inverse_dynamics import BatchedInverseDynamics
from compiled_geometry import CompiledGeometry
from franka_cases import Franka, scene_arrays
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
import v2fast_npu_native
from v2fast_npu_native import (
    patch_timeopt_npu_cfg,
    prewarm_ik_lbfgs_graph,
    prewarm_rrt_graphs,
)
from npu_cubeplan import install_cubeplan
from npu_lipschitz_certifier import install_lipschitz_certification

SHARED = Path("/workspace/shared")
CUROBO_DIR = SHARED / "curobo_patched"
DATASET_DIR = SHARED / "dataset"
KIT_DIR = Path("/workspace/phase9/src/runtime")
FAMILIES = ["bookshelf_small_panda", "cubby_neutral_goal", "box_panda_flipped", "cage_panda"]
AM_CP = dict(
    enable_homotopy_shortlist=True,
    enable_fused_fastcertify=True,
    enable_fastcertify_on_prm=True,
    enable_cube_prm=True,
    enable_chomp_lbfgs=True,
    chomp_alpha=0.65,
    wide_seed_ik_sphere_threshold=0,
    proxy_sphere_threshold=120,
)
MODEL_FIELDS = (
    "fixed_transforms",
    "link_map",
    "joint_map",
    "joint_map_type",
    "joint_offset_map",
    "link_masses_com",
    "link_inertias",
)
LIMIT_FIELDS = ("position", "velocity", "acceleration", "jerk", "effort")
GRAPH_CNT = {"capture": 0, "replay": 0, "capture_err": 0}


def _install_graph_counters():
    g_cls = torch.npu.NPUGraph
    orig_cb = g_cls.capture_begin
    orig_rp = g_cls.replay

    def capture_begin(self, *a, **k):
        GRAPH_CNT["capture"] += 1
        try:
            return orig_cb(self, *a, **k)
        except Exception:
            GRAPH_CNT["capture_err"] += 1
            raise

    def replay(self, *a, **k):
        GRAPH_CNT["replay"] += 1
        return orig_rp(self, *a, **k)

    g_cls.capture_begin = capture_begin
    g_cls.replay = replay


def _bind_robot_standalone(cfg, dataset: str, mass: float):
    from curobo._src.types.robot import RobotCfg

    width = base_fast.WIDTH[dataset]
    model_data = yaml.safe_load((CUROBO_DIR / "curobo/content/configs/robot/franka.yml").read_bytes())["robot_cfg"]
    model_data["load_dynamics"] = True
    kin = model_data["kinematics"]
    kin["collision_sphere_buffer"] = 0.0
    kin["collision_link_names"].remove("attached_object")
    kin["tool_frames"] = ["panda_hand"]
    kin["lock_joints"] = {name: width for name in ("panda_finger_joint1", "panda_finger_joint2")}
    robot = RobotCfg.create(model_data, device_cfg=cfg)
    params = robot.kinematics.kinematics_config
    ix = params.link_name_to_idx_map["attached_object"]
    assert ix == 12 and params.link_name_to_idx_map["panda_hand"] == 9 and int(params.link_map[ix]) == 9
    masses = params.link_masses_com.clone()
    masses[ix, 3] = float(mass)
    inertias = params.link_inertias.clone()
    if mass == 0.0:
        inertias[ix] = 0.0
    else:
        # Ensure nominal payload inertia matches the canonical 1e-4 diagonal payload cube
        if float(inertias[ix, :3].abs().max().item()) == 0.0:
            inertias[ix, :6] = torch.tensor([1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0], device=inertias.device, dtype=inertias.dtype)
    params = replace(params, link_masses_com=masses, link_inertias=inertias)
    robot = replace(
        robot,
        kinematics=replace(robot.kinematics, kinematics_config=params),
        dynamics=replace(robot.dynamics, kinematics_config=params),
    )
    raw = {k: getattr(params, k).detach().cpu().numpy().copy() for k in MODEL_FIELDS}
    for lf in LIMIT_FIELDS:
        raw[f"limits_{lf}"] = getattr(params.joint_limits, lf).detach().cpu().numpy().copy()
    return robot, raw


def _make_proof_standalone(raw_models: dict):
    dynamics = {}
    for ds, raw in raw_models.items():
        args = {k: raw[k] for k in MODEL_FIELDS}
        args["joint_offset_map"] = args["joint_offset_map"].reshape(-1, 2)
        dynamics[ds] = BatchedInverseDynamics(SimpleNamespace(arguments=args))
    return SimpleNamespace(
        robot={ds: Franka(CUROBO_DIR, finger_position=w) for ds, w in base_fast.WIDTH.items()},
        models=raw_models,
        dynamics=dynamics,
        scene_arrays=scene_arrays,
        compiled=CompiledGeometry,
        transport="compiled-x86_64",
    )


def _load_dataset_rows(need_ids: set[str] | None):
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    all_rows = []
    max_cap = 0
    for dataset, filename in base_fast.RAW_FILES.items():
        corpus = yaml.load((DATASET_DIR / filename).read_bytes(), Loader=loader)
        for family, probs in corpus.items():
            for raw_idx, prob in enumerate(probs):
                if prob.get("collision_buffer_ik", -1) < 0:
                    continue
                obs = prob["obstacles"]
                max_cap = max(max_cap, sum(len(v) for v in obs.values()))
                all_rows.append({
                    "case_id": f"{dataset}:{family}:{raw_idx}",
                    "dataset": dataset,
                    "scene_family": family,
                    "raw_index_0based": raw_idx,
                    "start": prob["start"],
                    "goal_pose": prob["goal_pose"],
                    "obstacles": obs,
                })
    if need_ids is None:
        worlds = {r["case_id"]: base_fast.normalized_world(r) for r in all_rows}
    else:
        ids = set(need_ids)
        for ds in ("motion_benchmaker", "mpinets"):
            for r in all_rows:
                if r["dataset"] == ds:
                    ids.add(r["case_id"])
                    break
        worlds = {r["case_id"]: base_fast.normalized_world(r) for r in all_rows if r["case_id"] in ids}
    return all_rows, worlds, max_cap


def _pct(v, q):
    return round(float(np.percentile(np.asarray(v, dtype=np.float64), q)), 3) if v else None


def _summ(rows):
    if not rows:
        return {"count": 0}
    ms = [r["plan_ms"] for r in rows]
    st = Counter(r["status"] for r in rows)
    return {
        "count": len(rows),
        "certified": sum(r["accepted"] for r in rows),
        "native_success": sum(r["native_success"] for r in rows),
        "cpp_external_rejections": st.get("independent_reject", 0),
        "native_reject": st.get("native_reject", 0),
        "no_native_plan": st.get("no_native_plan", 0),
        "plan_ms_mean": round(float(np.mean(ms)), 3),
        "plan_ms_median": _pct(ms, 50),
        "plan_ms_p95": _pct(ms, 95),
        "plan_ms_p98": _pct(ms, 98),
        "plan_ms_max": round(float(np.max(ms)), 3),
        "direct_timeopt_hits": sum(r["direct_timeopt_hit"] for r in rows),
        "direct_timeopt_hit_rate": round(sum(r["direct_timeopt_hit"] for r in rows) / len(rows), 4),
        "prm_queries": sum(r["prm_used"] for r in rows),
        "prm_rate": round(sum(r["prm_used"] for r in rows) / len(rows), 4),
        "attempts1_rate": round(sum(r["attempts"] == 1 for r in rows) / len(rows), 4),
        "lip_cert_rejected": sum(r["d_lip_rejected"] for r in rows),
        "lip_cert_waves": sum(r["d_lip_total_waves"] for r in rows),
        "lip_cert_ms_sum": round(sum(r["d_lip_total_ms"] for r in rows), 3),
        "npugraph_captures_in_timed_region": sum(r["d_graph_capture"] for r in rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=60, help="60 for stratified 4x15 probe, 0 for full 2590")
    ap.add_argument("--smoke-n", type=int, default=0)
    ap.add_argument("--mass", type=float, default=3.0)
    ap.add_argument("--masses", type=float, nargs="+", default=None)
    ap.add_argument("--family", type=str, default=None)
    ap.add_argument("--stream-a", action="store_true")
    ap.add_argument("--stream-b", action="store_true")
    ap.add_argument("--octree", action="store_true")
    ap.add_argument("--p4b", action="store_true")
    ap.add_argument("--p4a", action="store_true")
    ap.add_argument("--p5a", action="store_true")
    ap.add_argument("--p6a", action="store_true")
    ap.add_argument("--p6b", action="store_true")
    ap.add_argument("--check-interval", type=int, default=None)
    ap.add_argument("--prefer-fit4", action="store_true")
    ap.add_argument("--no-lin", action="store_true")
    ap.add_argument("--retry-octree", action="store_true")
    ap.add_argument("--p8a", action="store_true")
    args = ap.parse_args()

    from curobo import runtime
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
    import timeopt_pose as stock

    if torch_npu.npu.device_count() != 1 or torch.npu.current_device() != 0:
        raise RuntimeError("Expected one NPU mapped to logical device 0")
    runtime.torch_compile = False
    runtime.cuda_graphs = True
    device = torch.device("npu:0")
    cfg = DeviceCfg(device=device)
    sync = lambda: torch.npu.synchronize(device)
    _install_graph_counters()

    # Load rows first to determine which worlds to materialize
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    if args.family:
        all_meta = []
        for dataset, filename in base_fast.RAW_FILES.items():
            corpus = yaml.load((DATASET_DIR / filename).read_bytes(), Loader=loader)
            for family, probs in corpus.items():
                if family == args.family:
                    for raw_idx, prob in enumerate(probs):
                        if prob.get("collision_buffer_ik", -1) >= 0:
                            all_meta.append(f"{dataset}:{family}:{raw_idx}")
        need_ids = set(all_meta)
    elif args.limit == 60 or args.smoke_n > 0:
        all_meta = []
        for dataset, filename in base_fast.RAW_FILES.items():
            corpus = yaml.load((DATASET_DIR / filename).read_bytes(), Loader=loader)
            for family, probs in corpus.items():
                for raw_idx, prob in enumerate(probs):
                    if prob.get("collision_buffer_ik", -1) >= 0:
                        all_meta.append((dataset, family, f"{dataset}:{family}:{raw_idx}"))
        sel = []
        for fam in FAMILIES:
            sel.extend([cid for _, f, cid in all_meta if f == fam][:15])
        if args.smoke_n > 0:
            ds_seen = Counter()
            sel_smoke = []
            for cid in sel:
                ds = cid.split(":")[0]
                if ds_seen[ds] < args.smoke_n:
                    ds_seen[ds] += 1
                    sel_smoke.append(cid)
            sel = sel_smoke
        need_ids = set(sel)
    else:
        need_ids = None

    requests, worlds, capacity = _load_dataset_rows(need_ids)
    sel_ids = need_ids if need_ids is not None else {r["case_id"] for r in requests}
    dev_name = torch.npu.get_device_name(0)
    print(f"[p3-probe] device={dev_name} rows={len(sel_ids)} cap={capacity} mass={args.mass} stream_a={args.stream_a}", flush=True)

    records = []
    telemetry = {}
    p6a_stats = None
    with ExitStack() as stack:
        stack.enter_context(install_s1_collision(enable_batch_world=True))
        stack.enter_context(install_s2_kinematics())
        stack.enter_context(install_s2_bspline_v090())
        stack.enter_context(install_s3_costs_v090())
        stack.enter_context(install_s3_rnea_v090())
        stack.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
        stack.enter_context(install_wave3a_host_accel())
        stack.enter_context(patch_timeopt_npu_cfg(255, 8))
        if args.octree or args.retry_octree:
            os.environ["AM_OCTREE_TIER2"] = "1"
        else:
            os.environ.pop("AM_OCTREE_TIER2", None)
        if args.stream_b:
            from stream_b_patch import install_stream_b
            stack.enter_context(install_stream_b())
        if args.stream_a:
            from stream_a_patch import install_stream_a
            stack.enter_context(install_stream_a())
        if args.p4a:
            from p4a_timeopt_patch import install_p4a_timeopt
            stack.enter_context(install_p4a_timeopt())
        if args.p4b:
            from p4b_stream_b import install_p4b_stream_b
            stack.enter_context(install_p4b_stream_b())
        ci = int(args.check_interval) if args.check_interval is not None else (
            int(os.environ["AM_P5A_CHECK_INTERVAL"]) if os.environ.get("AM_P5A_CHECK_INTERVAL", "").strip() else 10
        )
        os.environ["AM_P5A_CHECK_INTERVAL"] = str(ci)
        prefer_fit4 = bool(args.prefer_fit4 or os.environ.get("AM_P6B_PREFER_FIT4") == "1")
        if prefer_fit4:
            os.environ["AM_P6B_PREFER_FIT4"] = "1"
        print(f"[p3-probe] check_interval={ci} prefer_fit4={prefer_fit4} enable_lin={not args.no_lin} octree_tier2={bool(args.octree)}", flush=True)
        if args.p5a:
            from p5a_lbfgs_patch import install_p5a_lbfgs
            stack.enter_context(install_p5a_lbfgs(enable_host_rrt=True, trajopt_check_interval=ci))
        if args.p6a:
            from phase8_cpp import install_p6a_cpp
            p6a_stats = stack.enter_context(install_p6a_cpp())

        masses = [float(m) for m in (args.masses if args.masses else [args.mass])]
        for cur_mass in masses:
            robots = {}
            raw_models = {}
            for ds in ("motion_benchmaker", "mpinets"):
                robots[ds], raw_models[ds] = _bind_robot_standalone(cfg, ds, cur_mass)
            proof = _make_proof_standalone(raw_models)
            for dataset in ("motion_benchmaker", "mpinets"):
                ds_full = [r for r in requests if r["dataset"] == dataset]
                ds_all = [r for r in ds_full if r["case_id"] in sel_ids]
                if not ds_all:
                    continue
                robot = robots[dataset]
                with ExitStack() as ds_stack:
                    ds_stack.enter_context(stock.rollout_dynamics(robot))
                    with install_v2fast_fitter(CUROBO_DIR, KIT_DIR, enable_graph=True):
                        opts = base_fast.planner_kwargs(robot, cfg, capacity)
                        opts["use_cuda_graph"] = True
                        opts["graph_planner_algorithm"] = "rrt"
                        settings = MotionPlannerCfg.create(**opts)
                        v2fast_npu_native.configure_npu_native_trajopt_settings(settings, inner_iters=15, check_interval=15, max_iters=60)
                        planner = MotionPlanner(settings)
                    ds_stack.enter_context(install_v2fast_timeopt(
                        planner.trajopt_solver, scale=0.95, enable_triton_band=True,
                        enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
                    ))
                    optimize_v2_prm_and_ik(planner)
                    ts = planner.trajopt_solver
                    ds_stack.enter_context(v2fast_npu_native.install_v2fast_npu_native(
                        ts, planner=planner, finetune_attempts=0, finetune_iters=30,
                        lazy_finetune=True, enable_unified_graphs=True, enable_unified_preopt=True,
                        enable_post_accel=True, opt_activation_add_m=0.008, enable_analytic_linfit=True,
                        disable_event_timers=True, self_coll_ktop_cap=64,
                        escalate_attempt_threshold=4, enable_rrt_accel=True, decouple_opt_rnea=False,
                    ))
                    if args.p8a:
                        from p8a_adaptive_patch import (
                            snapshot_global_hooks,
                            snapshot_mp_hooks,
                            attach_wide_retry_dispatch,
                            warm_wide_retry_planner,
                            install_p8a_adaptive,
                        )
                        b4_rrt_fns = snapshot_global_hooks()
                        orig_mp_hooks = snapshot_mp_hooks()
                    from wave_traj import install_p8b_trajopt_patch
                    ds_stack.enter_context(install_p8b_trajopt_patch(ts, planner=planner))
                    cp_ctx = ds_stack.enter_context(install_cubeplan(planner, **dict(AM_CP, enable_octree_tier2=bool(args.octree or args.retry_octree), retry_only_octree=bool(args.retry_octree))))
                    if args.p8a:
                        p4_mp_hooks = snapshot_mp_hooks()
                    lip_cert = ds_stack.enter_context(
                        install_lipschitz_certification(planner, batch_size=256, require_exact_evaluators=True)
                    )
                    wide_planner = None
                    set_in_wide = None
                    if args.p8a:
                        with install_v2fast_fitter(CUROBO_DIR, KIT_DIR, enable_graph=True):
                            opts16 = base_fast.planner_kwargs(robot, cfg, capacity)
                            opts16["use_cuda_graph"] = True
                            opts16["graph_planner_algorithm"] = "rrt"
                            opts16["num_trajopt_seeds"] = 16
                            opts16["num_ik_seeds"] = 64
                            settings16 = MotionPlannerCfg.create(**opts16)
                            v2fast_npu_native.configure_npu_native_trajopt_settings(settings16, inner_iters=15, check_interval=15, max_iters=60)
                            wide_planner = MotionPlanner(settings16)
                        ds_stack.enter_context(install_v2fast_timeopt(
                            wide_planner.trajopt_solver, scale=0.95, enable_triton_band=True,
                            enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
                        ))
                        optimize_v2_prm_and_ik(wide_planner)
                        ts16 = wide_planner.trajopt_solver
                        ds_stack.enter_context(v2fast_npu_native.install_v2fast_npu_native(
                            ts16, planner=wide_planner, finetune_attempts=1, finetune_iters=30,
                            lazy_finetune=False, enable_unified_graphs=True, enable_unified_preopt=True,
                            enable_post_accel=True, opt_activation_add_m=0.008, enable_analytic_linfit=True,
                            disable_event_timers=True, self_coll_ktop_cap=64,
                            escalate_attempt_threshold=1, enable_rrt_accel=True, decouple_opt_rnea=False,
                        ))
                        b16_rrt_fns = snapshot_global_hooks()
                        from p7b_trajopt_patch import install_p7b_trajopt_patch
                        ds_stack.enter_context(install_p7b_trajopt_patch(ts16))
                        ds_stack.enter_context(install_lipschitz_certification(
                            wide_planner, batch_size=256, require_exact_evaluators=True
                        ))
                        wide_stats = ds_stack.enter_context(install_p8a_adaptive(
                            wide_planner, None,
                            wide_planner=None,
                            enable_start_cert=False,
                            enable_prm_cpp_cache=False,
                            enable_rrt_cpp_loop=True,
                            ik_fail_early_exit=0,
                            dedup_failed_seeds=True,
                        ))
                        set_in_wide = attach_wide_retry_dispatch(
                            ds_stack, planner, wide_planner, b4_rrt_fns, b16_rrt_fns, orig_mp_hooks, p4_mp_hooks
                        )
                        assert wide_planner._plan_pose_single.__name__ == "_wrap_wpps"
                        assert wide_planner._p8_seed_mode == "graph"
                        print("[P8] C0 guard attached, wide P7B, IK=64, start=4, max=12, FT=1", flush=True)
                    # Warmup
                    warm_row = ds_full[0]
                    warm_scene, _ = worlds[warm_row["case_id"]]
                    cp_ctx["state"]["bypass_enabled"] = False
                    ts._npu_native_force_escalation = True
                    base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    ts._npu_native_force_escalation = False
                    prewarm_ik_lbfgs_graph(planner, lambda: base_fast.plan(planner, cfg, warm_scene, warm_row, sync))
                    for _ in range(3):
                        base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    ts._npu_native_force_escalation = True
                    base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    ts._npu_native_force_escalation = False
                    prewarm_rrt_graphs(planner)
                    cp_ctx["state"]["bypass_enabled"] = True
                    cp_ctx["state"]["force_eval_seed"] = True
                    for _ in range(4):
                        base_fast.plan(planner, cfg, warm_scene, warm_row, sync)
                    # Also warm non-linear homotopy arch path (e.g. cubby:1 / bookshelf:2) once if ds_all has one!
                    if len(ds_all) > 2:
                        for w_cand in ds_all[:3]:
                            w_sc, _ = worlds[w_cand["case_id"]]
                            base_fast.plan(planner, cfg, w_sc, w_cand, sync)
                    cp_ctx["state"]["force_eval_seed"] = False
                    if args.p4b:
                        try:
                            sik_w = getattr(planner.ik_solver, "seed_ik_solver", None)
                            if sik_w is not None and sik_w.dof == 7:
                                from curobo._src.types.tool_pose import GoalToolPose
                                _q_d = torch.zeros((1, sik_w.config.num_seeds, 7), device=device, dtype=torch.float32)
                                _gp16 = torch.zeros((1, 1, 1, 2, 3), device=device, dtype=torch.float32)
                                _gq16 = torch.zeros((1, 1, 1, 2, 4), device=device, dtype=torch.float32)
                                _gq16[..., 0] = 1.0
                                sik_w._optimize(_q_d, GoalToolPose(tool_frames=list(sik_w.tool_frames), position=_gp16, quaternion=_gq16), 1)
                        except Exception:
                            pass
                    if args.p8a and wide_planner is not None:
                        warm_wide_retry_planner(
                            wide_planner, cfg, warm_scene, warm_row, sync,
                            base_fast.plan, prewarm_ik_lbfgs_graph, prewarm_rrt_graphs, set_in_wide, finetune_attempts=1,
                        )
                    p6b_ctx = None
                    if args.p6b:
                        from prefetch_direct import install_p6b_direct
                        p6b_ctx = install_p6b_direct(planner, cp_ctx, lip_cert, enable_lin=not args.no_lin, prefer_fit4=prefer_fit4)
                        p6b_ctx.prewarm(warm_row["start"], warm_row["goal_pose"])
                    p8a_ctx = None
                    if args.p8a:
                        p8a_ctx = ds_stack.enter_context(install_p8a_adaptive(
                            planner,
                            cp_ctx,
                            wide_planner=wide_planner,
                            wide_start_attempt=4,
                            wide_max_attempts=12,
                            wide_finetune_attempts=1,
                            enable_start_cert=True,
                            ik_fail_early_exit=2,
                            dedup_failed_seeds=True,
                        ))
                    sync()
                    planner.reset_seed()
                    cp_ctx["cube_prm"]._call_counter = 0
                    for k in cp_ctx["shortlist"].stats:
                        cp_ctx["shortlist"].stats[k] = 0.0 if k.endswith("_ms") else 0
                    for k in cp_ctx["cube_prm"].stats:
                        cp_ctx["cube_prm"].stats[k] = 0.0 if k.endswith("_ms") else 0
                    cp_ctx["state"]["bypass_attempts"] = 0
                    cp_ctx["state"]["bypass_successes"] = 0
                    cp_ctx["state"]["bypass_total_ms"] = 0.0
                    if p8a_ctx is not None:
                        for _pk in list(p8a_ctx.keys()):
                            if isinstance(p8a_ctx[_pk], (int, float)):
                                p8a_ctx[_pk] = 0.0 if _pk.endswith("_ms") else 0
                    for k in lip_cert.stats:
                        lip_cert.stats[k] = 0.0 if k.endswith("_ms") else 0
                    if p6b_ctx is not None:
                        for k, v in list(p6b_ctx.stats.items()):
                            p6b_ctx.stats[k] = 0.0 if isinstance(v, float) else ("" if isinstance(v, str) else 0)

                    def snap():
                        s = {
                            "bypass_attempts": cp_ctx["state"]["bypass_attempts"],
                            "bypass_successes": cp_ctx["state"]["bypass_successes"],
                            "graph_capture": GRAPH_CNT["capture"],
                            "graph_replay": GRAPH_CNT["replay"],
                            "graph_capture_err": GRAPH_CNT["capture_err"],
                        }
                        s.update({f"prm_{k}": v for k, v in cp_ctx["cube_prm"].stats.items()})
                        s.update({f"lip_{k}": v for k, v in lip_cert.stats.items()})
                        if p6a_stats is not None:
                            s.update({k:v for k,v in p6a_stats.items() if k.startswith(("p8b_", "trajopt_cpp_"))})
                        s.update({k:v for k,v in ts._p7b_stats.items() if k.startswith("fin_")})
                        if args.p8a:
                            s.update({"wide_"+k:v for k,v in ts16._p7b_stats.items()})
                            s["wide_calls"] = p8a_ctx["wide_calls"]
                            s["wide_successes"] = p8a_ctx["wide_successes"]
                        return s

                    t_ds0 = perf_counter()
                    for row in ds_all:
                        torch.manual_seed(2)
                        scene, boxes = worlds[row["case_id"]]
                        s0 = snap()
                        reply, plan_ms, _ = base_fast.plan(planner, cfg, scene, row, sync)
                        s1 = snap()
                        try:
                            verdict = base_fast.audit_result(reply, planner, row, boxes, proof, {})
                        except Exception as err:
                            verdict = {"native_success": False, "accepted": False, "status": f"err:{err}"}
                        if verdict.get("native_success") and not verdict.get("accepted"):
                            print(f"[EXT_REJ] {cur_mass} {row['case_id']} {verdict}", flush=True)
                        d = {k: s1[k] - s0[k] for k in s0}
                        pe_m = verdict.get("position_error_m")
                        re_r = verdict.get("orientation_error_rad")
                        direct = d["bypass_successes"] > 0
                        records.append({
                            "case_id": row["case_id"],
                            "dataset": dataset,
                            "scene_family": row["scene_family"],
                            "payload_kg": cur_mass,
                            "attached_kg": cur_mass,
                            "native_success": bool(verdict.get("native_success")),
                            "accepted": bool(verdict.get("accepted")),
                            "status": verdict.get("status", "unknown"),
                            "plan_ms": round(plan_ms, 3),
                            "attempts": int(getattr(planner, "_last_planning_attempts", 0)),
                            "planned_duration_s": round(float(verdict["planned_duration_s"]), 4) if verdict.get("planned_duration_s") is not None else None,
                            "pos_err_mm": round(float(pe_m) * 1e3, 4) if pe_m is not None else None,
                            "rot_err_deg": round(float(re_r) * 57.2957795, 4) if re_r is not None else None,
                            "direct_timeopt_hit": bool(direct),
                            "prm_used": bool(d.get("prm_calls", 0) > 0),
                            "path": "direct_timeopt" if direct else "lbfgs",
                            **{f"d_{k}": (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()},
                        })
                        if len(records)%500==0:
                            print("[P8] completed",len(records),flush=True)
                    ds_recs = [r for r in records if r["dataset"] == dataset and r["payload_kg"] == cur_mass]
                    print(
                        f"[p3-probe] {dataset}: n={len(ds_recs)} cert={sum(r['accepted'] for r in ds_recs)} "
                        f"mean={np.mean([r['plan_ms'] for r in ds_recs]):.2f}ms wall={perf_counter()-t_ds0:.1f}s",
                        flush=True,
                    )
                    if p6b_ctx is not None:
                        print(f"[P6B] {dataset}: py={p6b_ctx.stats} cpp={p6b_ctx.disp.stats() if hasattr(p6b_ctx, 'disp') else None}", flush=True)
                    telemetry[f"{cur_mass:g}kg:{dataset}"] = {
                        "shortlist": dict(cp_ctx["shortlist"].stats),
                        "cube_prm": dict(cp_ctx["cube_prm"].stats),
                        "bypass": {
                            "attempts": cp_ctx["state"]["bypass_attempts"],
                            "successes": cp_ctx["state"]["bypass_successes"],
                            "total_ms": round(cp_ctx["state"]["bypass_total_ms"], 2),
                        },
                        "lipschitz_cert": dict(lip_cert.stats),
                        "wide_stats": (dict(wide_stats) if args.p8a else None),
                        "p8a": (dict(p8a_ctx) if p8a_ctx is not None else None),
                        "p6b": ({"py": dict(p6b_ctx.stats), "cpp": dict(p6b_ctx.disp.stats())} if (p6b_ctx is not None and getattr(p6b_ctx, 'disp', None) is not None) else (dict(p6b_ctx.stats) if p6b_ctx is not None else None)),
                    }
                torch.npu.empty_cache()
    fams = sorted({r["scene_family"] for r in records})
    out = {
        "device": dev_name,
        "physical_npu": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "stream_a": bool(args.stream_a),
        "stream_b": bool(args.stream_b),
        "octree_tier2": bool(args.octree),
        "retry_only_octree": bool(args.retry_octree),
        "p5a_check_interval": ci,
        "p5a_chomp": False,
        "prefer_fit4": prefer_fit4,
        "enable_lin": not args.no_lin,
        "p6a": bool(args.p6a),
        "p6b": bool(args.p6b),
        "p8a": bool(args.p8a),
        "adaptive_config": (dict(wide_start_attempt=4, wide_max_attempts=12, wide_finetune_attempts=1,
                                 wide_ik_seeds=64, wide_p7b=True) if args.p8a else None),
        "p6a_stats": p6a_stats,
        "masses": masses,
        "payload_kg": masses[0] if len(masses) == 1 else masses,
        "overall": _summ(records),
        "per_mass": {f"{m:g}kg": _summ([r for r in records if r["payload_kg"] == m]) for m in masses},
        "per_family": {f: _summ([r for r in records if r["scene_family"] == f]) for f in fams},
        "npugraph_fallbacks": {
            "timed_region_captures": sum(r["d_graph_capture"] for r in records),
            "capture_errors": sum(r["d_graph_capture_err"] for r in records),
        },
        "telemetry": telemetry,
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"SAVED {args.out} overall={json.dumps(out['overall'])}", flush=True)


if __name__ == "__main__":
    main()
