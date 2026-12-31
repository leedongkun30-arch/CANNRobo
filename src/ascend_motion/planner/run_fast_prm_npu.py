"""Measure the released Fast PRM with eager Torch lowering on the frozen 120 cases."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import ctypes
from dataclasses import replace
from hashlib import sha256
from inspect import signature
import json
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np
import yaml

import hybrid_common_command_proof as proof_module
import hybrid_public_crossed_service as previous
import hybrid_public_loaded_clock as clock
import timeopt_pose as stock
import timeopt_stock_cuda as native


MANIFEST_SHA = "e357400ac0733b169229905b10d58192f2e923e4252afde423128d75729d5c49"
WORLDS_SHA = "c8b6c535a9586913505ab8b239ff027d4c0499515ebf783049b1af7c6a8fed95"
BUNDLE_SHA = "0343238a03277fd5c74c9f9d1dde3f548f9455e4132310a96736ed838be25ea3"
ORIG_PROOF_SHA = "01c43a0bc7053c68fd46510fcd14377f14878e3313d291c74a85b9520bbe80bb"
PROOF_SHA = "2be7e6098721af8c9f3b9f88a97357ca026a308a4fe4233e887efc04ae6b41d5"  # proof-manifest-blind.json (8/8 exact + DWARF-stripped x86-64)
MASS = {"torque0": 0.0, "torque3": 3.0}
WIDTH = {"motion_benchmaker": 0.04, "mpinets": 0.025}
RAW_FILES = {"motion_benchmaker": "mb_set.yaml", "mpinets": "mpinets_set.yaml"}
JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
DEVICE_MASKS = {"CUDA_VISIBLE_DEVICES": "-1", "ASCEND_VISIBLE_DEVICES": "", "ASCEND_RT_VISIBLE_DEVICES": "",
                "NPU_VISIBLE_DEVICES": ""}
SOURCE_TREE = "d2673849895baa92dd24fef846c660993b3a2df4"
LEASE_950PR = Path("<WORKSPACE_ROOT>/run/npu.lock")


def canonical(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def setup_runtime(args):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.check:
        return torch, torch.device("cpu"), lambda: None, {"device": "cpu"}

    import torch_npu

    physical = os.environ.get("FAST_PRM_LEASED_CARD", "")
    native.require(len(physical) == 1 and physical in "01234567"
                   and all(os.getenv(key) == physical for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES",
                                                                  "NPU_VISIBLE_DEVICES"))
                   and os.getenv("CUDA_VISIBLE_DEVICES") in ("", "-1"), "Use the one-card host guard")
    if args.board == "950pr":
        from fcntl import LOCK_EX, LOCK_NB, flock

        with LEASE_950PR.open("rb") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise RuntimeError("950PR canonical lease is required")
    native.require(torch.npu.device_count() == 1, "Expected one logical NPU")
    torch.npu.set_device(0)
    name = torch.npu.get_device_name(0)
    native.require(("950PR" if args.board == "950pr" else "910B3") in name.upper(), f"Unexpected card: {name}")
    device = torch.device("npu:0")
    return torch, device, lambda: torch.npu.synchronize(device), {
        "device": name, "physical": int(physical), "torch_npu": torch_npu.__version__,
        "cann": os.getenv("CANN_ROOT") or os.getenv("ASCEND_HOME_PATH"), "source": str(args.source),
    }


def source_git(source, *command):
    git = ["git", "-c", f"safe.directory={source}", "-C", str(source)]
    return subprocess.check_output([*git, *command], env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})


def verify_source(source):
    native.require(source_git(source, "rev-parse", "HEAD").decode().strip() == native.COMMIT,
                   "Expected exact released Fast source commit")
    native.require(not source_git(source, "diff", "--cached", "--name-only", SOURCE_TREE)
                   and not source_git(source, "diff", "--name-only"),
                   "Expected pinned Torch compatibility source tree")


def bind_requests(pilot):
    manifest_bytes = (pilot / "manifest.json").read_bytes()
    native.require(sha256(manifest_bytes).hexdigest() == MANIFEST_SHA, "Pilot manifest hash changed")
    manifest = json.loads(manifest_bytes)
    corpus = {}
    for dataset, filename in RAW_FILES.items():
        data = (pilot / "source" / filename).read_bytes()
        native.require(sha256(data).hexdigest() == manifest["sources"][dataset]["sha256"], f"Raw hash changed: {filename}")
        corpus[dataset] = yaml.load(data, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))

    requests = []
    for row in manifest["cases"]:
        dataset = row["dataset"]
        problem = corpus[dataset][row["source_group"]][row["raw_index_0based"]]
        request = {key: problem[key] for key in ("start", "goal_pose", "obstacles")}
        native.require(problem["collision_buffer_ik"] >= 0 and canonical(request) == row["request_sha256"],
                       f"Source request changed: {row['case_id']}")
        requests.append({**row, **request})
    native.require(len({row["case_id"] for row in requests}) == 120, "Expected 120 distinct requests")
    return requests


def normalized_world(row):
    from curobo._src.geom.types import SceneCfg
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.types.pose import Pose

    cpu = DeviceCfg(device="cpu")
    raw = deepcopy(row["obstacles"])
    for obstacles in raw.values():
        for obstacle in obstacles.values():
            obstacle["device_cfg"] = cpu
    from_list = Pose.from_list

    def from_cpu(pose, device_cfg=cpu, q_xyzw=False):
        return from_list(pose, device_cfg=device_cfg, q_xyzw=q_xyzw)

    with patch.object(Pose, "from_list", from_cpu):
        scene = SceneCfg.create(raw).get_obb_world()
    boxes = [{"name": box.name, "pose": np.asarray(box.pose).tolist(), "dims": np.asarray(box.dims).tolist()}
             for box in scene.cuboid]
    native.require(len({box["name"] for box in boxes}) == len(boxes), f"Duplicate cuboid: {row['case_id']}")
    return scene, boxes


def bind_worlds(path, requests):
    from curobo._src.geom.types import SceneCfg

    frozen = json.loads(path.read_bytes())
    cases = frozen["cases"]
    native.require(frozen["manifest_sha256"] == MANIFEST_SHA and canonical(cases) == frozen["content_sha256"] == WORLDS_SHA,
                   "Shared normalized scene roster changed")
    native.require(len(cases) == len(requests), "Shared scene roster count changed")
    worlds = {}
    for request, row in zip(requests, cases, strict=True):
        native.require(all(row[key] == request[key] for key in ("case_id", "request_sha256", "start"))
                       and row["target"] == request["goal_pose"] and row["finger_position"] == WIDTH[row["dataset"]],
                       "Shared normalized scene roster differs from the pinned source request")
        scene = SceneCfg.create({"cuboid": deepcopy(row["cuboid"])})
        boxes = [{"name": name, **box} for name, box in row["cuboid"].items()]
        worlds[row["case_id"]] = scene, boxes
    return worlds, frozen["content_sha256"]


def load_models(source, kit):
    manifest, loaded, _ = clock.read_bundle(kit / "shared-loaded-clock-pack-v1.zip", BUNDLE_SHA)
    for path, digest in manifest["stock_source_hashes"].items():
        native.require(sha256(source_git(source, "show", f"{native.COMMIT}:{path}")).hexdigest() == digest,
                       f"Fast released source hash changed: {path}")
    return manifest, loaded


def models_for_mass(loaded, mass):
    models = deepcopy(loaded)
    for model in models.values():
        native.require(np.array_equal(model["link_masses_com"][12], [0.0, 0.0, 0.0, 3.0])
                       and np.allclose(model["link_inertias"][12, :6], [1e-4, 1e-4, 1e-4, 0.0, 0.0, 0.0],
                                       rtol=0, atol=3e-12), "Invalid stock 3 kg COM or inertia")
        if mass == 0.0:
            model["link_masses_com"][12] = 0.0
            model["link_inertias"][12] = 0.0
    return models


def make_proof(args, models):
    root = args.kit / "common-proof-kit-v1"
    if args.proof_library is None:
        return proof_module.Proof(root, PROOF_SHA, args.source, models, args.proof_backend)

    # Verify every archived proof file before loading the same C++ source's
    # AArch64 build through the archive's existing ctypes binding.
    proof = proof_module.Proof(root, PROOF_SHA, args.source, models, "python")
    native.require(native.digest(args.proof_library) == args.proof_library_sha256,
                   "Unexpected AArch64 geometry binary")
    load_library = ctypes.CDLL

    def use_target_library(path, *values, **kwargs):
        native.require(Path(path).resolve() == (root / "libfranka_geometry.so").resolve(),
                       "Unexpected library load in the canonical geometry wrapper")
        return load_library(str(args.proof_library.resolve()), *values, **kwargs)

    with patch.object(ctypes, "CDLL", use_target_library):
        library = proof_module.load_file("fast_prm_arm_geometry", root / "compiled_geometry.py")
    proof.transport = "compiled-aarch64"
    proof.compiled = library.CompiledGeometry
    return proof


def bind_robot(torch, source, cfg, dataset, loaded, model, mass):
    representative = {"request": {"finger_position": WIDTH[dataset]}}
    robot, _ = previous.bind_cuda_model(torch, source, cfg, representative, loaded)
    params = robot.kinematics.kinematics_config
    if mass == 0.0:
        params = replace(params, **{
            key: torch.from_numpy(model[key]).to(cfg.device).contiguous()
            for key in ("link_masses_com", "link_inertias")
        })
        robot = replace(robot, kinematics=replace(robot.kinematics, kinematics_config=params),
                        dynamics=replace(robot.dynamics, kinematics_config=params))
    for key in native.MODEL_FIELDS:
        native.require(native.same_bits(getattr(params, key).detach().cpu().numpy(), model[key]),
                       f"Mismatched planner and independent model: {dataset} / {key}")
    return robot


def cpu_locked_link_poses(loader, q, links, params):
    import torch

    from curobo._src.curobolib.backends.torch_kinematics import TorchKinematics
    from curobo._src.types.pose import Pose

    q = q.to(**loader.device_cfg.as_torch_dict()).view(1, 1, -1)
    env = torch.zeros((1,), device=q.device, dtype=torch.int32)
    position, rotation, *_ = TorchKinematics(params)(q, env, False, False, False)
    indices = torch.tensor([loader.tool_frames.index(link) for link in links], device=q.device, dtype=torch.long)
    return Pose(position=position[:, 0].index_select(1, indices), quaternion=rotation[:, 0].index_select(1, indices))


def planner_kwargs(robot, cfg, capacity):
    from curobo._src.motion.motion_trajectory_timeopt_cfg import TrajectoryTimeOptCfg
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    stock.verify_tagged_defaults(MotionPlanner, MotionPlannerCfg)
    timeopt_defaults = TrajectoryTimeOptCfg.__dataclass_fields__
    native.require(all(timeopt_defaults[key].default == .95 for key in ("limit_scale", "jerk_limit_scale")),
                   "Stock TimeOpt is not configured with 0.95 reserves")
    options = dict(
        robot=robot, scene_model="collision_table.yml", collision_cache={"obb": capacity}, device_cfg=cfg,
        num_ik_seeds=32, num_trajopt_seeds=4, random_seed=2, use_cuda_graph=False,
        optimizer_collision_activation_distance=0.0025, graph_planner_algorithm="prm",
        fit_graph_seed_to_bspline=True, enable_timeopt=True,
    )
    signature(MotionPlannerCfg.create).bind(**options)
    return options


def create_planner(robot, cfg, capacity):
    from curobo._src.graph_planner.graph_planner_prm import PRMGraphPlanner
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    settings = MotionPlannerCfg.create(**planner_kwargs(robot, cfg, capacity))
    planner = MotionPlanner(settings)
    native.require(type(planner.graph_planner) is PRMGraphPlanner and settings.fit_graph_seed_to_bspline
                   and settings.trajopt_solver_config.metrics_rollout_config.transition_model_cfg.compute_inverse_dynamics
                   and settings.trajopt_solver_config.enable_timeopt
                   and settings.trajopt_solver_config.initial_check_interval == 50,
                   "PRM plan dynamics/timeopt profile changed")
    return planner


@contextmanager
def planner_context(source, robot, cfg, capacity):
    from fast_integrated_fitter_probe_v2 import install_overlay, verify_config
    from fast_loaded_prm_fresh8 import torch_npu_timer

    with ExitStack() as stack:
        torque_calls = stack.enter_context(stock.rollout_dynamics(robot))
        with install_overlay()(source, "packed-native"):
            planner = create_planner(robot, cfg, capacity)
        verify_config(planner.graph_seed_fitter)
        stack.enter_context(torch_npu_timer(planner.trajopt_solver, .95))
        yield planner, torque_calls


def audit_result(reply, planner, row, boxes, proof, arrays):
    if reply is None:
        return {"native_success": False, "accepted": False, "status": "no_native_plan"}
    succeeded = bool(reply.success.item())
    verdict = {"native_success": succeeded, "accepted": False,
               "status": "independent_reject" if succeeded else "native_reject"}
    if not succeeded:
        return verdict

    metadata = stock.distinct_native_readback(reply, arrays)
    dataset = row["dataset"]
    joints = list(planner.joint_names)
    native.require(tuple(joints) == JOINT_NAMES, "Unexpected active joint order")
    command, clipping = previous.observe_issued(arrays, metadata, joints, WIDTH[dataset])
    assessment, torque = score_issued(command, row, boxes, proof)
    arrays["verified_sample_torque"] = torque
    arrays["issued_time"] = command["time"]
    verdict.update(**assessment, interpolation=clipping,
                   planned_duration_s=float(reply.timeopt_duration.item()) if reply.timeopt_duration is not None else None)
    return verdict


def score_issued(command, row, boxes, proof):
    dataset, target = row["dataset"], row["goal_pose"]
    positions = command["position"]
    verify_robot = proof.robot[dataset]
    world = proof.scene_arrays({"boxes": boxes})
    if proof.compiled is None:
        certificate = proof.certify_polyline(verify_robot, positions, world, target)
    else:
        with proof.compiled(verify_robot, world) as geometry:
            certificate = geometry.direct(positions, mode="cone")
    position_error, rotation_error = verify_robot.errors(positions[-1], target)
    start_error = float(np.max(np.abs(positions[0] - row["start"])))
    torque = proof.dynamics[dataset].evaluate(positions, command["velocity"], command["acceleration"])
    margins = {}
    for field, values in {**command, "effort": torque}.items():
        if field == "time":
            continue
        lower, upper = proof.models[dataset][f"limits_{field}"]
        native.require(np.isfinite(values).all(), f"Nonfinite issued {field}")
        margins[field] = float(np.minimum(values - lower, upper - values).min())
    geometry_passed = bool(certificate["certified"] and position_error <= .005 and rotation_error <= .05
                           and start_error <= 1e-5 and margins["position"] >= -1e-4)
    kinematics_passed = geometry_passed and min(margins[key] for key in ("velocity", "acceleration", "jerk")) >= -1e-4
    torque_passed = margins["effort"] >= -1e-4
    accepted = kinematics_passed and torque_passed
    return dict(accepted=accepted, status="certified" if accepted else "independent_reject",
                geometry_certified=geometry_passed, kinematic_certified=kinematics_passed,
                sampled_torque_within_limits=torque_passed, torque_certified=accepted,
                issued_polyline_collision_certified=bool(certificate["certified"]),
                collision_certificate=certificate,
                position_error_m=float(position_error), orientation_error_rad=float(rotation_error),
                start_error_rad=start_error, signed_sampled_limit_margins=margins,
                issued_duration_s=float(command["time"][-1])), torque


def plan(planner, cfg, scene, row, sync):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.pose import Pose
    from curobo._src.types.tool_pose import GoalToolPose

    request_start = perf_counter()
    planner.scene_collision_checker.clear_cache()
    planner.update_world(scene)
    planner.reset_seed()
    start = JointState.from_position(cfg.to_device([row["start"]]), joint_names=list(planner.joint_names))
    target = row["goal_pose"]
    pose = Pose.from_list(target["position_xyz"] + target["quaternion_wxyz"], device_cfg=cfg)
    goal = GoalToolPose.from_poses({"panda_hand": pose}, ordered_tool_frames=planner.tool_frames)
    sync()
    started = perf_counter()
    reply = planner.plan_pose(goal, start, max_attempts=20, enable_graph_attempt=1,
                              finetune_attempts=1, outer_iterations=1)
    sync()
    completed = perf_counter()
    return reply, (completed - started) * 1000, (completed - request_start) * 1000


def summarize(records):
    by_mass = {}
    for mass in sorted({row["payload_kg"] for row in records}):
        cohort = [row for row in records if row["payload_kg"] == mass]
        accepted = [row for row in cohort if row["accepted"]]
        values = {"measured": len(cohort), "statuses": dict(Counter(row["status"] for row in cohort))}
        for field in ("native_success", "geometry_certified", "kinematic_certified", "sampled_torque_within_limits", "accepted"):
            values[field] = sum(bool(row.get(field)) for row in cohort)
        for name, subset in (("all", cohort), ("accepted", accepted)):
            values[f"{name}_p50_ms"] = {key: float(np.median([row[key] for row in subset])) if subset else None
                                       for key in ("plan_ms", "request_to_native_return_ms", "audit_ms", "request_to_verdict_ms")}
        by_mass[str(mass)] = values
    return by_mass


def run(args, requests, loaded, worlds, capacity, world_hash, runtime_data):
    from curobo import runtime
    from curobo._src.types.device_cfg import DeviceCfg

    torch, device, sync, hardware = runtime_data
    runtime.torch_compile = False
    runtime.cuda_graphs = False
    cfg = DeviceCfg(device=device)
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    configuration = {"manifest_sha256": MANIFEST_SHA, "matched_worlds_sha256": world_hash,
                     "cuRobo_commit": native.COMMIT, "device": hardware,
                     "torch": str(torch.__version__), "backend": "tagged_fast_torch_eager", "pypto": False,
                     "source_tree": SOURCE_TREE, "seed_fitter": "packed-native",
                     "cuda_graph": False, "base_seed": 2,
                     "online_ik_seeds": 32, "trajopt_seeds": 4, "initial_iterations": 50,
                     "finetune_iterations": 25, "maximum_attempts": 20, "route": "prm",
                     "curobo_timeopt": True, "timeopt_limit_scale": .95, "timeopt_jerk_limit_scale": .95,
                     "dynamics": True, "obb_cache": capacity, "range": [args.start_index, args.stop_index],
                     "geometry_transport": "compiled-aarch64" if args.proof_library else args.proof_backend,
                     "geometry_binary_sha256": args.proof_library_sha256,
                     "timing": "two unscored warmups per dataset and payload, then one synchronous plan_pose and separate issued audit per case",
                     "audit": "independent conservative collision check on issued linear segments; signed limits and NumPy RNEA at issued samples"}
    (directory / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    records = []
    for mode in args.mode:
        mass = MASS[mode]
        models = models_for_mass(loaded, mass)
        proof = make_proof(args, models)
        for dataset in RAW_FILES:
            panel = [row for row in requests if row["dataset"] == dataset]
            if not panel:
                continue
            random.seed(2)
            np.random.seed(2)
            torch.manual_seed(2)
            robot = bind_robot(torch, args.source, cfg, dataset, loaded[dataset], models[dataset], mass)
            with planner_context(args.source, robot, cfg, capacity) as (planner, torque_calls):
                warm_case = panel[0]
                warm_scene, _ = worlds[warm_case["case_id"]]
                for _ in range(2):
                    plan(planner, cfg, warm_scene, warm_case, sync)
                print(f"{mode} {dataset} warmed", flush=True)
                for row in panel:
                    torch.manual_seed(2)
                    scene, boxes = worlds[row["case_id"]]
                    record = measured_request(directory, planner, cfg, scene, boxes, row, mode, proof, sync, torque_calls)
                    records.append(record)
            del planner, robot
            torch.npu.empty_cache()
    native.require(len(records) == len(requests) * len(args.mode), "Incomplete scored roster")
    (directory / "summary.json").write_text(json.dumps(summarize(records), indent=2) + "\n", encoding="utf-8")


def measured_request(directory, planner, cfg, scene, boxes, row, mode, proof, sync, torque_calls):
    key = f"{mode}-{row['case_id'].replace(':', '-')}"
    before = Counter(torque_calls)
    reply, plan_ms, request_to_return_ms = plan(planner, cfg, scene, row, sync)
    rollout_calls = dict(Counter(torque_calls) - before)
    graph_calls = planner.last_graph_calls
    start_audit = perf_counter()
    arrays = {}
    try:
        verdict = audit_result(reply, planner, row, boxes, proof, arrays)
    except (ValueError, KeyError, AttributeError) as error:
        verdict = {"native_success": reply is not None and bool(reply.success.item()),
                   "accepted": False, "status": "audit_unavailable", "detail": str(error)}
    audit_ms = (perf_counter() - start_audit) * 1000
    record = {**{field: row[field] for field in ("case_id", "dataset", "scene_family", "request_sha256")},
              **verdict, "payload_kg": MASS[mode], "obb_sha256": canonical(boxes),
              "route_calls": graph_calls, "rollout_torque_calls": rollout_calls,
              "plan_ms": plan_ms, "request_to_native_return_ms": request_to_return_ms,
              "audit_ms": audit_ms, "request_to_verdict_ms": request_to_return_ms + audit_ms}
    if arrays:
        np.savez_compressed(directory / f"{key}.npz", **arrays)
    with (directory / "results.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    print(key, verdict["status"], f"{plan_ms:.2f} ms", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "source", "kit", "matched-worlds"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--board", choices=("950pr", "910b"), required=True)
    parser.add_argument("--proof-backend", choices=("compiled", "python"), default="compiled")
    parser.add_argument("--proof-library", type=Path)
    parser.add_argument("--proof-library-sha256")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stop-index", type=int, default=120)
    parser.add_argument("--mode", nargs="+", choices=MASS, default=list(MASS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.check and any(os.environ.get(key) != value for key, value in DEVICE_MASKS.items()):
        parser.error("Mask all accelerator devices during CPU preflight")
    if not args.check and args.output is None:
        parser.error("Live measurements require a fresh output path")
    if len(set(args.mode)) != len(args.mode):
        parser.error("Choose each payload mode once")
    if bool(args.proof_library) != bool(args.proof_library_sha256) or (args.proof_library and args.board != "910b"):
        parser.error("The alternate compiled proof library is only for AArch64 and requires a SHA-256")
    if not 0 <= args.start_index < args.stop_index <= 120:
        parser.error("Invalid frozen range")

    args.source = args.source.resolve(strict=True)
    verify_source(args.source)
    requests = bind_requests(args.pilot)
    _, loaded = load_models(args.source, args.kit)
    runtime_data = setup_runtime(args)
    import curobo

    native.require(Path(curobo.__file__).resolve().is_relative_to(args.source), "Unexpected Fast source import")
    if args.check:
        import torch

        native.require(not torch.cuda.is_available(), "The CPU preflight can see CUDA")
    worlds, world_hash = bind_worlds(args.matched_worlds, requests)
    capacity = max(len(boxes) for _, boxes in worlds.values())
    if args.check:
        from fast_integrated_fitter_probe_v2 import install_overlay
        from fast_integrated_timeopt import build_torch_timer
        from curobo._src.motion.motion_trajectory_timeopt_cfg import TrajectoryTimeOptCfg
        from curobo._src.types.device_cfg import DeviceCfg
        from curobo._src.robot.loader.kinematics_loader import KinematicsLoader

        torch, device, _, _ = runtime_data
        cfg = DeviceCfg(device=device)
        for mass in MASS.values():
            models = models_for_mass(loaded, mass)
            proof = make_proof(args, models)
            for dataset in RAW_FILES:
                row = next(row for row in requests if row["dataset"] == dataset)
                world = proof.scene_arrays({"boxes": worlds[row["case_id"]][1]})
                state = np.asarray([row["start"]])
                if proof.compiled is None:
                    proof.certify_polyline(proof.robot[dataset], state, world, row["goal_pose"])
                else:
                    with proof.compiled(proof.robot[dataset], world) as geometry:
                        geometry.direct(np.repeat(state, 2, axis=0), mode="cone")
                native.require(np.isfinite(proof.dynamics[dataset].evaluate(state, state * 0, state * 0)).all(),
                               "Independent RNEA preflight returned nonfinite effort")
                with patch.object(KinematicsLoader, "_get_link_poses", cpu_locked_link_poses):
                    robot = bind_robot(torch, args.source, cfg, dataset, loaded[dataset], models[dataset], mass)
                planner_kwargs(robot, cfg, capacity)
                with install_overlay()(args.source, "packed-native"):
                    timer = build_torch_timer(TrajectoryTimeOptCfg(robot=robot.kinematics, use_cuda_graph=False))
                    native.require(timer.config.limit_scale == timer.config.jerk_limit_scale == .95,
                                   "Torch TimeOpt did not retain release reserves")
        counts_match = all(len(normalized_world(row)[1]) == len(worlds[row["case_id"]][1]) for row in requests)
        native.require(counts_match, "Fast and V2 normalizers differ on the number of cuboids")
        print(json.dumps({"status": "ok", "cases": dict(Counter(row["dataset"] for row in requests)),
                          "modes": MASS, "matched_worlds_sha256": world_hash,
                          "maximum_cuboids": capacity, "entry": curobo.__file__,
                          "route": "prm", "timeopt_scale": .95, "models_and_timers_checked": 4,
                          "planner_calls": 0, "full_planner_requires_device": True}))
    else:
        run(args, requests[args.start_index:args.stop_index], loaded, worlds, capacity, world_hash, runtime_data)


if __name__ == "__main__":
    main()
