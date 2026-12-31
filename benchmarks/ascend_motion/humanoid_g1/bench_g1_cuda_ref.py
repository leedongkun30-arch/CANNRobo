"""1:1 Unitree G1 (29-DoF & 49-DoF) CUDA GPU reference benchmark.

Mirrors ``benchmarks/ascend_motion/humanoid_g1/ref/baseline.py`` (same frozen task files,
SHA-256 checks, solver seed counts, TimeOpt settings, FP32 precision, graph
capture guard, and synchronized timing protocol) on an NVIDIA CUDA GPU
(e.g., RTX 4090 / RTX 5090 / GB10).

Pure-Python helpers (``load_verified_tasks``, ``summarize_suite_rows``,
``parse_sha256_manifest``) do not import ``torch`` or ``curobo`` so they can be
tested offline on any machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

SUITES: Dict[str, Tuple[int, int, int, str]] = {
    "ik_single": (29, 16, 1, "g1_29dof_tasks_32.json"),
    "ik_batch": (29, 5, 16, "g1_29dof_tasks_32.json"),
    "plan29": (29, 32, 1, "g1_29dof_tasks_32.json"),
    "plan49": (49, 24, 1, "g1_49dof_tasks_24.json"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256_manifest(manifest_path: Path) -> Dict[str, str]:
    digests: Dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise ValueError(f"Malformed SHA-256 manifest line: {line!r}")
        digest, fname = parts[0].lower(), parts[-1].lstrip("*")
        digests[Path(fname).name] = digest
    return digests


def load_verified_tasks(
    tasks_dir: Path,
    manifest_name: str = "tasks.sha256",
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """Load frozen G1 task JSONs and fail closed on any SHA-256 mismatch."""
    manifest_path = tasks_dir / manifest_name
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing task SHA-256 manifest: {manifest_path}")
    expected = parse_sha256_manifest(manifest_path)
    required = ("g1_29dof_tasks_32.json", "g1_49dof_tasks_24.json")
    loaded: Dict[str, Dict[str, Any]] = {}
    actual_digests: Dict[str, str] = {}
    for name in required:
        if name not in expected:
            raise ValueError(f"Manifest {manifest_path} missing entry for {name}")
        path = tasks_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen task file: {path}")
        actual = sha256_file(path)
        if actual != expected[name]:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {expected[name]}, got {actual}"
            )
        loaded[name] = json.loads(path.read_text(encoding="utf-8"))
        actual_digests[name] = actual
    return loaded, actual_digests


def summarize_suite_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate timing, success, and duration statistics."""
    if not rows:
        return {
            "calls": 0,
            "total": 0,
            "verified_success": 0,
            "plan_ms": {"n": 0, "mean": None, "p50": None, "p95": None, "max": None},
            "planned_duration_s": {"n": 0, "mean": None, "p50": None, "p95": None, "max": None},
            "timed_graph": {"captures": 0, "fallbacks": 0, "replays": 0},
        }
    ms = np.asarray([float(r["plan_ms"]) for r in rows], dtype=np.float64)
    total = 0
    verified = 0
    durs: List[float] = []
    caps = falls = reps = 0
    for r in rows:
        vs = r.get("verified_success")
        if isinstance(vs, list):
            total += len(vs)
            verified += sum(int(bool(x)) for x in vs)
        elif isinstance(vs, (bool, int)):
            total += 1
            verified += int(bool(vs))
        elif isinstance(r.get("success"), list):
            total += len(r["success"])
            verified += sum(int(bool(x)) for x in r["success"])
        else:
            total += 1
            verified += int(bool(r.get("success")))
        dur = r.get("planned_duration_s")
        if dur is not None and np.isfinite(dur) and (
            (isinstance(vs, list) and any(vs))
            or (isinstance(vs, bool) and vs)
            or (vs is None and bool(r.get("success")))
        ):
            durs.append(float(dur))
        g = r.get("graph") or {}
        caps += int(g.get("captures", 0))
        falls += int(g.get("fallbacks", 0))
        reps += int(g.get("replays", 0))

    dur_arr = np.asarray(durs, dtype=np.float64) if durs else np.empty(0, dtype=np.float64)

    def _stats(arr: np.ndarray) -> Dict[str, Any]:
        if arr.size == 0:
            return {"n": 0, "mean": None, "p50": None, "p95": None, "max": None}
        return {
            "n": int(arr.size),
            "mean": float(np.mean(arr)),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "max": float(np.max(arr)),
        }

    return {
        "calls": len(rows),
        "total": total,
        "verified_success": verified,
        "plan_ms": _stats(ms),
        "planned_duration_s": _stats(dur_arr),
        "timed_graph": {"captures": caps, "fallbacks": falls, "replays": reps},
    }


def _extract_world_obbs(scene_model: Any, content_root: Path) -> List[Dict[str, Any]]:
    """Extract cuboid obstacle definitions from a scene dict or YAML path."""
    scene_dict: Dict[str, Any] = {}
    if isinstance(scene_model, dict):
        scene_dict = scene_model
    elif isinstance(scene_model, str):
        cand = content_root / "configs/world" / scene_model
        if cand.is_file():
            scene_dict = yaml.safe_load(cand.read_bytes()) or {}
    obbs: List[Dict[str, Any]] = []
    cuboid = scene_dict.get("cuboid") or {}
    for name, spec in cuboid.items():
        pose = spec.get("pose") or [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        dims = spec.get("dims") or [0.1, 0.1, 0.1]
        obbs.append({
            "name": str(name),
            "pos": [float(x) for x in pose[:3]],
            "quat": [float(x) for x in pose[3:7]],
            "size": [float(d) * 0.5 for d in dims[:3]],
        })
    return obbs


def _extract_active_traj(
    js: Any,
    active_names: Sequence[str],
    solver_kin: Any,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    pos_t = getattr(js, "position", None)
    if pos_t is None:
        return None
    vel_t = getattr(js, "velocity", None)
    acc_t = getattr(js, "acceleration", None)
    pos_np = pos_t.detach().cpu().numpy().reshape(-1, pos_t.shape[-1])
    vel_np = vel_t.detach().cpu().numpy().reshape(-1, vel_t.shape[-1]) if vel_t is not None else np.zeros_like(pos_np)
    acc_np = acc_t.detach().cpu().numpy().reshape(-1, acc_t.shape[-1]) if acc_t is not None else np.zeros_like(pos_np)
    names = getattr(js, "joint_names", None)
    if names is None:
        names = (
            list(active_names)
            if pos_np.shape[-1] == len(active_names)
            else list(getattr(solver_kin, "all_articulated_joint_names", active_names))
        )
    names = list(names)
    if len(names) != pos_np.shape[-1]:
        return None
    idx = [names.index(k) for k in active_names]
    return pos_np[:, idx], vel_np[:, idx], acc_np[:, idx]


def _run_cuda_suite(
    suite_name: str,
    task_data: Dict[str, Any],
    curobo_root: Optional[Path],
    max_attempts: int,
    allow_tf32: bool,
    export_traj_dir: Optional[Path],
    strict_graph_guard: bool,
) -> Dict[str, Any]:
    import torch
    from unittest.mock import patch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available on this host.")
    if curobo_root is not None:
        sys.path.insert(0, str(curobo_root))

    from curobo._src.solver.solver_ik import IKSolver
    from curobo._src.solver.solver_ik_cfg import IKSolverCfg
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.util.cuda_graph_util import GraphExecutor
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    random.seed(2)
    np.random.seed(2)
    torch.manual_seed(2)
    torch.cuda.manual_seed_all(2)

    dof, n_calls, batch_size, _ = SUITES[suite_name]
    is_plan = suite_name.startswith("plan")
    device = torch.device("cuda:0")
    cfg = DeviceCfg(device=device)

    content_root = (
        curobo_root / "curobo/content"
        if curobo_root is not None
        else Path(__file__).resolve().parents[3] / "deps/curobo/content"
    )
    robot_cfg_path = content_root / "configs/robot" / task_data["robot"]
    robot = yaml.safe_load(robot_cfg_path.read_bytes())
    robot["kinematics"]["lock_joints"] = task_data["lock_joints"] or None
    world_obbs = _extract_world_obbs(task_data["scene"], content_root)

    graph_state = {"active": False, "captures": 0, "replays": 0, "fallbacks": 0}
    patches = []

    def _watch(cls: Any, attr: str, key: str) -> None:
        orig = getattr(cls, attr)

        def _wrapped(obj: Any, *a: Any, **kw: Any) -> Any:
            graph_state[key] += 1
            if strict_graph_guard and graph_state["active"] and key != "replays":
                raise RuntimeError(f"Timed CUDA graph {key} detected during {attr}")
            return orig(obj, *a, **kw)

        p = patch.object(cls, attr, _wrapped)
        p.start()
        patches.append(p)

    _watch(torch.cuda.CUDAGraph, "capture_begin", "captures")
    _watch(torch.cuda.CUDAGraph, "replay", "replays")
    _watch(GraphExecutor, "_execute_direct", "fallbacks")

    def _measure(fn: Any) -> Tuple[Any, float, Dict[str, int]]:
        torch.cuda.synchronize()
        prev = (graph_state["captures"], graph_state["replays"], graph_state["fallbacks"])
        graph_state["active"] = True
        try:
            t0 = time.perf_counter_ns()
            res = fn()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter_ns() - t0) / 1e6
        finally:
            graph_state["active"] = False
        delta = {
            "captures": graph_state["captures"] - prev[0],
            "replays": graph_state["replays"] - prev[1],
            "fallbacks": graph_state["fallbacks"] - prev[2],
        }
        return res, wall_ms, delta

    def _get_batch_q(idx: int, is_goal: bool = True) -> np.ndarray:
        if is_plan:
            key = "plan_goal_q" if is_goal else "plan_start_q"
            arr = np.asarray([task_data[key][idx]], dtype=np.float32)
        elif batch_size == 1:
            arr = np.asarray([task_data["ik_single_q"][idx]], dtype=np.float32)
        else:
            arr = np.asarray(task_data["ik_batch_q"][idx], dtype=np.float32)
        if arr.shape != (batch_size, dof):
            raise RuntimeError(f"Unexpected task batch shape {arr.shape}, expected {(batch_size, dof)}")
        return arr

    try:
        if is_plan:
            options = MotionPlannerCfg.create(
                robot=robot,
                scene_model=task_data["scene"],
                device_cfg=cfg,
                num_ik_seeds=16,
                num_trajopt_seeds=4,
                use_cuda_graph=True,
                enable_timeopt=True,
                fit_graph_seed_to_bspline=True,
            )
            solver = MotionPlanner(options)
            prm = solver.graph_planner

            def _warm_prm(num_warmup_iterations: int, max_batch_size: int) -> None:
                size = max_batch_size
                for i in range(num_warmup_iterations):
                    begin = (i * size) % max(1, len(task_data["plan_start_q"]) - size + 1)
                    s_arr = np.asarray(task_data["plan_start_q"][begin : begin + size], dtype=np.float32)
                    g_arr = np.asarray(task_data["plan_goal_q"][begin : begin + size], dtype=np.float32)
                    if s_arr.shape != (size, dof) or g_arr.shape != (size, dof):
                        continue
                    prm.find_path(
                        x_start=torch.tensor(s_arr, dtype=torch.float32, device=device),
                        x_goal=torch.tensor(g_arr, dtype=torch.float32, device=device),
                    )
                    prm.reset_buffer()
                prm.reset_seed()

            if prm is not None:
                with patch.object(prm, "warmup", _warm_prm):
                    solver.warmup(enable_graph=True, num_warmup_iterations=2)
            else:
                solver.warmup(enable_graph=True, num_warmup_iterations=2)
        else:
            ik_cfg = IKSolverCfg.create(
                robot=robot,
                scene_model=task_data["scene"],
                device_cfg=cfg,
                num_seeds=16,
                use_cuda_graph=True,
                max_batch_size=batch_size,
            )
            solver = IKSolver(ik_cfg)
            solver.config.exit_early = False

        kin = solver.kinematics
        if kin.get_dof() != task_data["dof"] or list(kin.joint_names) != task_data["joint_names"]:
            raise RuntimeError("Joint layout mismatch vs frozen task file")

        # Mirror baseline.py warmup iterations (2 for plan, 3 for IK) on real shapes.
        # On plan suites, run one untimed enable_graph_attempt=1 pass so PRM graph
        # capture happens strictly during warmup.
        for wi in range(2 if is_plan else 3):
            solver.reset_seed()
            q_wg = torch.tensor(_get_batch_q(0, is_goal=True), dtype=torch.float32, device=device)
            g_w = kin.compute_kinematics(JointState.from_position(q_wg)).tool_poses.as_goal()
            if is_plan:
                q_ws = torch.tensor(_get_batch_q(0, is_goal=False), dtype=torch.float32, device=device)
                s_w = JointState.from_position(q_ws, joint_names=kin.joint_names)
                solver.plan_pose(g_w, s_w, max_attempts=max_attempts, enable_graph_attempt=1 if wi == 0 else 2)
            else:
                solver.solve_pose(goal_tool_poses=g_w, seed_config=None)
            torch.cuda.synchronize()
        if not is_plan:
            solver.config.exit_early = True

        rows: List[Dict[str, Any]] = []
        exporter = None
        if export_traj_dir is not None and is_plan:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rollout"))
            from export_trajectories import save_trajectory_bundle

            exporter = save_trajectory_bundle

        for idx in range(n_calls):
            solver.reset_seed()
            q_g = torch.tensor(_get_batch_q(idx, is_goal=True), dtype=torch.float32, device=device)
            goal_pose = kin.compute_kinematics(JointState.from_position(q_g)).tool_poses.as_goal()
            if is_plan:
                q_s = torch.tensor(_get_batch_q(idx, is_goal=False), dtype=torch.float32, device=device)
                start_state = JointState.from_position(q_s, joint_names=kin.joint_names)
                res, wall_ms, delta = _measure(
                    lambda: solver.plan_pose(goal_pose, start_state, max_attempts=max_attempts, enable_graph_attempt=2)
                )
                ok = bool(res is not None and res.success is not None and bool(res.success.reshape(-1)[0].item()))
                dur = None
                if ok:
                    plan = None
                    if hasattr(res, "get_interpolated_plan"):
                        try:
                            plan = res.get_interpolated_plan()
                        except Exception:
                            plan = None
                    if plan is None:
                        plan = getattr(res, "interpolated_trajectory", None) or getattr(res, "js_solution", None)
                    dt_t = getattr(plan, "dt", None) if plan is not None else None
                    if dt_t is None:
                        dt_t = getattr(res, "optimized_dt", None)
                    if plan is not None and dt_t is not None:
                        dt_val = float(dt_t.reshape(-1)[0].item() if hasattr(dt_t, "reshape") else dt_t)
                        extracted = _extract_active_traj(plan, task_data["joint_names"], kin)
                        if extracted is not None and dt_val > 0.0 and np.isfinite(dt_val):
                            pos_np, vel_np, acc_np = extracted
                            dur = float((pos_np.shape[0] - 1) * dt_val)
                            if exporter is not None and np.isfinite(pos_np).all() and np.isfinite(vel_np).all() and np.isfinite(acc_np).all():
                                exporter(
                                    export_traj_dir,
                                    f"{suite_name}_task{idx:02d}",
                                    q=pos_np,
                                    qd=vel_np,
                                    qdd=acc_np,
                                    dt=dt_val,
                                    joint_names=list(task_data["joint_names"]),
                                    robot=task_data["robot"],
                                    payload_kg=0.0,
                                    payload_link="",
                                    world_obbs=world_obbs,
                                    metadata={"backend": "cuda", "suite": suite_name, "task_idx": idx},
                                )
                pos_err = float(res.position_error.max().item()) if (res is not None and getattr(res, "position_error", None) is not None) else None
                rot_err = float(res.rotation_error.max().item()) if (res is not None and getattr(res, "rotation_error", None) is not None) else None
                rows.append({
                    "idx": idx,
                    "plan_ms": wall_ms,
                    "graph": delta,
                    "success": [ok],
                    "verified_success": [ok],
                    "attempts": int(getattr(res, "attempts", 0) or 0) if res is not None else 0,
                    "planned_duration_s": dur,
                    "position_error": pos_err,
                    "rotation_error": rot_err,
                })
            else:
                res, wall_ms, delta = _measure(
                    lambda: solver.solve_pose(goal_tool_poses=goal_pose, seed_config=None)
                )
                succ = [bool(x) for x in res.success.detach().cpu().reshape(-1).tolist()]
                pos_err = float(res.position_error.max().item()) if getattr(res, "position_error", None) is not None else None
                rot_err = float(res.rotation_error.max().item()) if getattr(res, "rotation_error", None) is not None else None
                rows.append({
                    "idx": idx,
                    "plan_ms": wall_ms,
                    "graph": delta,
                    "success": succ,
                    "verified_success": succ,
                    "position_error": pos_err,
                    "rotation_error": rot_err,
                })

        summary = summarize_suite_rows(rows)
        print(
            f"[bench_g1_cuda_ref] {suite_name}: {summary['verified_success']}/{summary['total']} "
            f"mean={summary['plan_ms']['mean']:.3f}ms p50={summary['plan_ms']['p50']:.3f}ms "
            f"p95={summary['plan_ms']['p95']:.3f}ms graph={summary['timed_graph']}",
            flush=True,
        )
        return {
            "suite": suite_name,
            "dof": dof,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "dtype": "TF32" if allow_tf32 else "FP32",
            "max_attempts": max_attempts,
            "strict_graph_guard": strict_graph_guard,
            "warmup_graph": dict(graph_state),
            "summary": summary,
            "rows": rows,
        }
    finally:
        for p in patches:
            p.stop()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="1:1 Unitree G1 CUDA reference benchmark")
    ap.add_argument("--suite", choices=list(SUITES) + ["all"], default="all")
    ap.add_argument("--tasks-dir", type=Path, default=Path(__file__).resolve().parent / "tasks")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--curobo-root", type=Path, default=None)
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--allow-tf32", action="store_true")
    ap.add_argument("--no-strict-graph-guard", action="store_true")
    ap.add_argument("--export-traj-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    tasks, digests = load_verified_tasks(args.tasks_dir)
    selected = list(SUITES) if args.suite == "all" else [args.suite]
    report: Dict[str, Any] = {
        "backend": "cuda",
        "task_sha256": digests,
        "suites": {},
    }
    for s in selected:
        _, _, _, fname = SUITES[s]
        res = _run_cuda_suite(
            s,
            tasks[fname],
            args.curobo_root,
            args.max_attempts,
            args.allow_tf32,
            args.export_traj_dir,
            strict_graph_guard=not args.no_strict_graph_guard,
        )
        report["device"] = res["device"]
        report["suites"][s] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote CUDA report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
