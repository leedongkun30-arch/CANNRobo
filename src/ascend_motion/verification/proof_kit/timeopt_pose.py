"""Run a frozen loaded Fast target-pose request and preserve its native output."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from inspect import signature, unwrap
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from timeopt_950pr import BUNDLE_SHA, CHECKOUT, PROJECT, SOURCE_TREE, WORKSPACE, elapsed_ms, now
from timeopt_stock_cuda import (COMMIT, GPU_NAME, LIMIT_FIELDS, MODEL_FIELDS, digest, dump, mask_devices,
                                npz_arrays, read_bundle, require, same_bits)

POSE_ID = "motion_benchmaker:table_pick_panda_89"
POSE_SOURCE = "research/fast-payload-native/cuda-parity/native-rnea-v4/development.json"
POSE_SOURCE_SHA = "33a0dc52b0d677d0448ca198c6f9e5b68db17159f58319b810380cf5c615ed22"
GEOMETRY_SHA = "479094645c8a0a671abf5a0021d92c6ae43b3a2d2e757b2727b51dd34952a4d2"
STOCK_PATHS = (
    "curobo/_src/motion/motion_planner.py",
    "curobo/_src/motion/motion_planner_cfg.py",
    "curobo/_src/motion/motion_trajectory_timeopt.py",
    "curobo/_src/motion/motion_trajectory_timeopt_cfg.py",
    "curobo/_src/solver/solver_timeopt.py",
    "curobo/_src/solver/solver_trajopt.py",
    "curobo/_src/solver/solver_trajopt_result.py",
    "curobo/_src/transition/robot_state_transition.py",
    "curobo/content/configs/task/metrics_base.yml",
    "curobo/content/configs/robot/franka.yml",
)
PROFILES = {
    "stock": {
        "use_cuda_graph": True, "enable_timeopt": True, "graph_planner_algorithm": "prm",
        "fit_graph_seed_to_bspline": True, "attempts": 20, "rrt_start_attempt": 1,
        "selected_seed_retime": None, "requested_interpolation_dt_s": .025,
    },
    "study": {
        "use_cuda_graph": False, "enable_timeopt": False, "graph_planner_algorithm": "rrt",
        "fit_graph_seed_to_bspline": False, "rrt_shortcut_path": False, "attempts": 2,
        "rrt_start_attempt": 1, "selected_seed_retime": [1023, .945],
        "requested_interpolation_dt_s": .025, "ik_lm_seed": True,
    },
}
STATE_FIELDS = ("position", "velocity", "acceleration", "jerk", "dt", "knot", "knot_dt")
FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]


def stock_source(checkout):
    paths = STOCK_PATHS
    prefix = ["git", "-C", str(checkout)]
    return {name: digest(subprocess.check_output(prefix + ["show", f"{COMMIT}:{name}"]))
            for name in paths}


def frozen_pose(case):
    require(case["id"] == POSE_ID and case["geometry_sha256"] == GEOMETRY_SHA
            and case["dataset"] == "motion_benchmaker" and case["finger_position"] == .04
            and case["target"]["frame"] == "panda_hand" and len(case["boxes"]) == 13,
            "Unexpected frozen target-pose request")
    start = np.asarray(case["start"], dtype=np.float32)
    goal = np.asarray(case["target"]["position_xyz"] + case["target"]["quaternion_wxyz"],
                      dtype=np.float32)
    boxes = np.array([item["pose"] + item["dims"] for item in case["boxes"]], dtype=np.float32)
    names = [item["name"] for item in case["boxes"]]
    require(start.shape == (7,) and goal.shape == (7,) and boxes.shape == (13, 10)
            and np.isfinite(np.r_[start, goal, boxes.ravel()]).all()
            and len(set(names)) == len(names) and (boxes[:, 7:] > 0).all(),
            "Malformed pose or static cuboid world")
    body = start.tobytes() + goal.tobytes() + boxes.tobytes()
    return start, goal, boxes, names, digest(body)


def freeze(args):
    original = WORKSPACE / POSE_SOURCE
    require(digest(original) == POSE_SOURCE_SHA, "The independently indexed pose roster differs")
    case = json.loads(original.read_bytes())["cases"][0]
    _, _, _, _, pose_sha = frozen_pose(case)
    meta, _, models = read_bundle(args.fixed_stage_bundle, BUNDLE_SHA)
    with ZipFile(args.fixed_stage_bundle) as archive:
        model = archive.read("loaded-model.npz")
    recipe = {"public_commit": COMMIT, "fixture_source_sha256": POSE_SOURCE_SHA,
              "pose_input_fp32_sha256": pose_sha, "case": case, "model_sha256": digest(model),
              "fixed_stage_bundle_sha256": BUNDLE_SHA, "joint_names": meta["joint_names"],
              "profiles": PROFILES, "stock_source_sha256": stock_source(args.checkout)}
    require(models["loaded"]["link_masses_com"][12, 3] == np.float32(3), "Changed payload mass")
    with ZipFile(args.bundle, "x") as pack:
        pack.writestr("request.json", json.dumps(recipe, indent=2))
        pack.writestr("loaded-model.npz", model)
    print(f"Frozen loaded target-pose bundle {digest(args.bundle)}")


def read_pose_bundle(path, expected):
    require(digest(path) == expected, "Frozen target-pose bundle differs")
    with ZipFile(path) as pack:
        ordered = json.loads(pack.read("request.json"))
        model = pack.read("loaded-model.npz")
    pose = frozen_pose(ordered["case"])
    require(ordered["public_commit"] == COMMIT and ordered["fixture_source_sha256"] == POSE_SOURCE_SHA
            and ordered["model_sha256"] == digest(model) and ordered["pose_input_fp32_sha256"] == pose[-1]
            and ordered["profiles"] == PROFILES and ordered["fixed_stage_bundle_sha256"] == BUNDLE_SHA,
            "Loaded pose bundle conditions differ")
    return ordered, npz_arrays(model), pose


def configure_source(args, recipe):
    if args.backend in ("cpu", "npu"):
        info = {"commit": COMMIT, "tree": SOURCE_TREE}
        git = ["git", "-C", str(args.checkout)]
        require(subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == COMMIT
                and subprocess.check_output(git + ["write-tree"], text=True).strip() == SOURCE_TREE
                and subprocess.run(git + ["diff", "--quiet", "--"]).returncode == 0,
                "TimeOpt study source tree differs")
    else:
        stock = recipe["stock_source_sha256"]
        require(all(digest(args.checkout / name) == expected for name, expected in stock.items()),
                "Local source fails the release-code fingerprint")
        info = {"commit": COMMIT, "tagged_source_sha256": stock}
    sys.path.insert(0, str(args.checkout))
    if args.backend in ("cpu", "npu"):
        sys.path.insert(1, str(WORKSPACE / "research/native/deps"))
    import curobo
    import torch
    from curobo import runtime
    from curobo._src.types.device_cfg import DeviceCfg

    require(Path(curobo.__file__).resolve().parent == args.checkout / "curobo",
            "Unexpected imported planner source")
    runtime.torch_compile = False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    info.update(torch_version=str(torch.__version__), platform=platform.platform(), backend=args.backend)
    if args.backend == "cpu":
        require(not torch.cuda.is_available(), "CPU input proof requires device masking")
        return torch, DeviceCfg("cpu"), lambda: None, info
    if args.backend == "npu":
        import torch_npu

        card = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        require(card in tuple(map(str, range(8))) and os.environ.get("ASCEND_VISIBLE_DEVICES") == card
                and os.environ.get("TIMEOPT_LEASED_950PR") == card
                and Path("/proc/self/fd/9").resolve() == WORKSPACE / "run/npu.lock",
                "Run in the one-card idle 950PR lease")
        api = torch.npu
        name = api.get_device_name(0)
        require("950PR" in name.upper(), "Expected a 950PR")
        info.update(device=name, physical_card=int(card), torch_npu=torch_npu.__version__)
    else:
        api = torch.cuda
        name = api.get_device_name(0)
        require(name == GPU_NAME, "Unexpected local comparator")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        info.update(device=name, cuda_runtime=torch.version.cuda)
    require(api.device_count() == 1, "Use one visible accelerator")
    api.set_device(0)
    return torch, DeviceCfg(args.backend + ":0"), api.synchronize, info


def robot_model(torch, checkout, cfg, recipe, frozen, cpu_lock):
    import yaml
    from curobo._src.robot.loader.kinematics_loader import KinematicsLoader
    from curobo._src.types.robot import RobotCfg

    robot_yaml = checkout / "curobo/content/configs/robot/franka.yml"
    require(digest(robot_yaml) == recipe["stock_source_sha256"][robot_yaml.relative_to(checkout).as_posix()],
            "Source robot YAML differs")
    data = yaml.safe_load(robot_yaml.read_bytes())["robot_cfg"]
    data["load_dynamics"] = True
    options = data["kinematics"]
    options["tool_frames"] = ["panda_hand"]
    options["collision_link_names"].remove("attached_object")
    with patch.object(KinematicsLoader, "_get_link_poses", cpu_lock) if cpu_lock else nullcontext():
        robot = RobotCfg.create(data, device_cfg=cfg)
    params = robot.kinematics.kinematics_config
    require(params.link_name_to_idx_map["attached_object"] == 12
            and params.link_name_to_idx_map["panda_hand"] == 9
            and params.joint_names == recipe["joint_names"]
            and params.lock_jointstate.position.tolist() == [float(np.float32(.04))] * 2,
            "Unexpected robot link indices or nominal locked state")
    masses = params.link_masses_com.clone()
    masses[12, 3] = 3.0
    params = replace(params, link_masses_com=masses)
    candidate = {key: getattr(params, key) for key in MODEL_FIELDS}
    candidate.update({f"limits_{key}": getattr(params.joint_limits, key) for key in LIMIT_FIELDS})
    adoption = {"fixed_transform_max_abs_before_frozen_binding": 0.0,
                "fixed_transform_runtime_exact": True}
    for key, value in candidate.items():
        generated = value.detach().cpu().numpy()
        reference = frozen[key]
        if key == "fixed_transforms" and not same_bits(generated, reference):
            require(generated.shape == reference.shape and generated.dtype == reference.dtype
                    and np.isfinite(generated).all(), "Runtime fixed transform layout differs")
            mismatch = float(np.max(np.abs(generated - reference)))
            require(mismatch <= 2e-6,
                    f"Runtime generated fixed transforms exceed the frozen geometry tolerance: {mismatch} rad/m")
            require(params._dynamics_model is None,
                    "Robot dynamics was initialized before binding exact frozen transforms")
            value.copy_(torch.from_numpy(reference).to(value.device))
            adoption = {"fixed_transform_max_abs_before_frozen_binding": mismatch,
                        "fixed_transform_runtime_exact": False}
        require(same_bits(value.detach().cpu().numpy(), reference),
                f"Runtime nominal robot differs from the frozen 3 kg model: {key}")
    bound = replace(robot, kinematics=replace(robot.kinematics, kinematics_config=params),
                    dynamics=replace(robot.dynamics, kinematics_config=params))
    return bound, adoption


class UnsupportedPose(ValueError):
    """This full-pose profile cannot be audited without changing its requested operation."""


def verify_tagged_defaults(MotionPlanner, MotionPlannerCfg):
    cfg = signature(MotionPlannerCfg.create).parameters
    call = signature(MotionPlanner.plan_pose).parameters
    expected = PROFILES["stock"]
    actual = {k: cfg[k].default for k in ("use_cuda_graph", "enable_timeopt",
                                          "graph_planner_algorithm", "fit_graph_seed_to_bspline")}
    actual.update(attempts=call["max_attempts"].default,
                  rrt_start_attempt=call["enable_graph_attempt"].default,
                  selected_seed_retime=None, requested_interpolation_dt_s=cfg["interpolation_dt"].default)
    require(actual == expected, "Public tag defaults changed")


def host(tensor):
    return tensor.detach().cpu().contiguous().numpy().copy()


def append_state(packet, tag, state):
    if state is None:
        return None
    for name in STATE_FIELDS:
        tensor = getattr(state, name, None)
        if tensor is not None:
            packet[f"{tag}_{name}"] = host(tensor)
    return {"joint_names": list(state.joint_names or ()), "fields": [
        field for field in STATE_FIELDS if f"{tag}_{field}" in packet]}


class NpuPoseTorque:
    """Use the add-on's exact link recursion in the existing native effort rollouts."""

    def __init__(self, cfg, counts, control):
        import torch
        from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward

        self.config = cfg
        self.counts = counts
        self.control = control
        self.recursion = TorchRneaForward(cfg.kinematics_config, cfg.device_cfg.device,
                                          tuple(cfg.gravity))
        original = TorchRneaForward.__call__
        self.forward = unwrap(original)
        require(self.forward is not original
                and digest(Path(self.forward.__code__.co_filename))
                    == "7d7b3493f713683cc3a3b031833375840ef76cbe0e27d0d4fa0582749dbf9151",
                "The differentiable Torch lowering differs from the public add-on")
        self.dtype = torch.float32

    def setup_batch_size(self, batch_size, horizon=1):
        require(batch_size > 0 and horizon > 0, "Unsupported rollout dimensions")

    def compute_inverse_dynamics(self, js, f_ext=None):
        if f_ext is not None or js.velocity is None or js.acceleration is None:
            raise UnsupportedPose("Torch rollout torque requires q, qd, qdd and no external wrench")
        self.counts[self.control] = self.counts.get(self.control, 0) + 1
        return self.forward(self.recursion, js.position, js.velocity, js.acceleration)


@contextmanager
def rollout_dynamics(robot):
    from curobo._src.transition.robot_state_transition import RobotStateTransition

    original = RobotStateTransition._create_dynamics
    counts = {}

    def create(transition):
        if transition.config.robot_config is not robot:
            raise UnsupportedPose("Unknown robot in the isolated payload-planning process")
        require(transition.config.compute_inverse_dynamics and robot.dynamics is not None,
                "The published rollout did not enable 3 kg inverse dynamics")
        label = transition.config.control_space.name
        counts.setdefault(label, 0)
        return NpuPoseTorque(robot.dynamics, counts, label)

    require(original is not None, "Missing original rollout inverse-dynamics seam")
    with patch.object(RobotStateTransition, "_create_dynamics", create):
        yield counts


@contextmanager
def observe_native_timer():
    """Copy candidates before result selection and possible workspace reuse."""
    from curobo._src.solver.solver_timeopt import TimeOptSolver

    snapshots = []
    original = TimeOptSolver.timeopt

    def capture(timer, native, current_state, num_seeds):
        result = original(timer, native, current_state, num_seeds)
        begin = perf_counter_ns()
        timed = timer.optimizer._result
        published, counts, success, duration = result
        profile = timer.optimizer.config
        snapshots.append({
            "duration": duration.detach().clone(), "counts": counts.detach().clone(),
            "valid": success.detach().clone(), "controls": native.knot.detach().clone(),
            "knot_dt": native.knot_dt.detach().clone(), "goal": native.position[:, -1].detach().clone(),
            "timing_controls": timed.timing_controls.detach().clone(),
            "timing_status": timed.status.detach().clone(),
            "profile": [profile.num_intervals, profile.limit_scale, profile.jerk_limit_scale,
                        profile.max_iterations, profile.use_cuda_graph],
            "snapshot_enqueue_ms": elapsed_ms(begin),
        })
        return result

    with patch.object(TimeOptSolver, "timeopt", capture):
        yield snapshots


def selected_cubic(torch, native, current, planner):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.control_space import ControlSpace

    if (native.trajectory_source != "trajopt"
            or planner.trajopt_solver.transition_model.control_space is not ControlSpace.BSPLINE_3):
        raise UnsupportedPose(f"Only the actual selected TrajOpt cubic is registered ({native.trajectory_source})")
    solution = native.js_solution
    if (solution is None or solution.knot is None or solution.knot_dt is None
            or native.solution is None or solution.knot.shape != native.solution.shape
            or not torch.equal(solution.knot, native.solution)
            or solution.knot.numel() != 16 * 7 or solution.knot_dt.numel() != 1):
        raise UnsupportedPose("Planner output omitted an auditable selected action or clock")
    names = list(solution.joint_names or ())
    active = list(planner.joint_names)
    if names not in (active, active + FINGER_JOINTS) or solution.position.shape[-1] != len(names):
        raise UnsupportedPose("The returned native joint order differs")
    if len(names) == 9:
        locked = solution.position[..., 7:]
        if not bool(torch.isfinite(locked).all() & ((locked - .04).abs() <= 1e-6).all()):
            raise UnsupportedPose("The public planner changed a frozen finger position")
        for name in ("velocity", "acceleration", "jerk"):
            derivative = getattr(solution, name)
            if derivative is None or bool(derivative[..., 7:].count_nonzero()):
                raise UnsupportedPose(f"The public planner changed a locked finger {name}")
    position = solution.position.reshape(-1, len(names))[..., :7]
    if (not bool(torch.isfinite(position).all())
            or not torch.allclose(position[0], current.position[0], atol=5e-6, rtol=0)
            or not bool(torch.isfinite(solution.knot_dt).all())
            or not bool((solution.knot_dt > 0).all())):
        raise UnsupportedPose("Invalid selected start, path or knot interval")
    for name in ("velocity", "acceleration", "jerk"):
        value = getattr(current, name)
        if value is not None and bool(value.count_nonzero()):
            raise UnsupportedPose("Selected-cubic study supports stationary starts only")
    start = JointState.from_position(current.position.clone(), joint_names=list(planner.joint_names))
    return solution.knot.reshape(1, 16, 7).contiguous().clone(), start, position[-1:].contiguous().clone(), (
        solution.knot_dt.reshape(1).contiguous().clone())


def selected_native_clock(snapshots, packet, native, boundary):
    controls, start, goal, dt = map(host, (boundary[0], boundary[1].position, boundary[2], boundary[3]))
    output_duration = host(native.timeopt_duration).reshape(-1) if native.timeopt_duration is not None else []
    if len(output_duration) != 1:
        raise UnsupportedPose("Native per-seed TimeOpt omitted a selected duration")
    answers = []
    manifest = []
    for index, snapshot in enumerate(snapshots):
        snap = {key: host(value) for key, value in snapshot.items() if hasattr(value, "detach")}
        packet.update({f"stock_attempt_{index}_{key}": value for key, value in snap.items()})
        manifest.append({key: value for key, value in snapshot.items() if not hasattr(value, "detach")})
        for i, candidate in enumerate(snap["duration"]):
            if (snap["valid"][i] and same_bits(controls[0], snap["controls"][i])
                    and same_bits(goal[0], snap["goal"][i])
                    and same_bits(dt, snap["knot_dt"][i:i + 1])
                    and same_bits(output_duration, snap["duration"][i:i + 1])):
                answers.append((index, i, snap["timing_controls"][i]))
    if not answers or not all(same_bits(row[2], answers[0][2]) for row in answers):
        raise UnsupportedPose("Cannot bind selected cubic and duration to unique native timing coefficients")
    # Identical snapshot matches may arise from identical retained candidates.
    packet["selected_timing_controls"] = answers[0][2]
    packet["selected_duration"] = output_duration
    return manifest, [list(row[:2]) for row in answers]


def study_timer(backend, robot, planner):
    from curobo._src.motion.motion_trajectory_timeopt_cfg import TrajectoryTimeOptCfg

    config = TrajectoryTimeOptCfg(robot=robot.kinematics, n_knots=planner.trajopt_solver.action_horizon,
                                  gravity=tuple(robot.dynamics.gravity), num_intervals=1023,
                                  limit_scale=.945, jerk_limit_scale=.945, use_cuda_graph=False)
    if backend == "cuda":
        from curobo._src.motion.motion_trajectory_timeopt import TrajectoryTimeOpt
        from curobo._src.robot.dynamics.dynamics import Dynamics

        dynamics = Dynamics(robot.dynamics)
        dynamics.setup_batch_size(401)
        return TrajectoryTimeOpt(config), dynamics.compute_inverse_dynamics
    from curobo._src.motion.motion_torch_trajectory_timeopt import TorchTrajectoryTimeOpt
    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward

    dynamics = TorchRneaForward(robot.kinematics.kinematics_config, robot.device_cfg.device, config.gravity)
    return TorchTrajectoryTimeOpt(config, dynamics, use_banded_factor=True), (
        lambda js: dynamics(js.position, js.velocity, js.acceleration))


def configure_planner(torch, recipe, pose, cfg, robot, profile):
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    verify_tagged_defaults(MotionPlanner, MotionPlannerCfg)
    raw = PROFILES[profile]
    _, _, boxes, names, _ = pose
    kwargs = {"robot": robot, "scene_model": {"cuboid": {
        name: {"pose": row[:7].tolist(), "dims": row[7:].tolist()} for name, row in zip(names, boxes)
    }}, "device_cfg": cfg, "random_seed": recipe["case"]["seed"]}
    if profile == "study":
        kwargs.update(use_cuda_graph=raw["use_cuda_graph"], enable_timeopt=raw["enable_timeopt"],
                      fit_graph_seed_to_bspline=raw["fit_graph_seed_to_bspline"],
                      graph_planner_algorithm=raw["graph_planner_algorithm"],
                      rrt_planner_config={"shortcut_path": raw["rrt_shortcut_path"]})
    setup = MotionPlannerCfg.create(**kwargs)
    if profile == "study":
        setup.ik_solver_config.use_lm_seed = raw["ik_lm_seed"]
    require(setup.ik_solver_config.num_seeds == 32 and setup.trajopt_solver_config.num_seeds == 4,
            "Expected release single-pose seed work (32 IK / 4 TrajOpt)")
    return MotionPlanner, setup


def archive_packet(output, row, packet):
    if packet:
        destination = output / f"request-{row['repeat']}.npz"
        np.savez_compressed(destination, **packet)
        row.update(packet=destination.name, packet_sha256=digest(destination))


def distinct_native_readback(native, packet):
    states = {"js_solution": native.js_solution, "raw_interpolated": native.interpolated_trajectory}
    manifest = {key: append_state(packet, key, state) for key, state in states.items()}
    public_error = None
    try:
        public = native.get_interpolated_plan()
    except ValueError as error:
        public, public_error = None, str(error)
    manifest["public_interpolated"] = append_state(packet, "public_interpolated", public)
    for name in ("success", "interpolated_last_tstep", "timeopt_duration", "solution"):
        value = getattr(native, name)
        if value is not None:
            packet[f"planner_{name}"] = host(value)
    ts = packet.get("planner_interpolated_last_tstep")
    return {
        "states": manifest,
        "raw_capacity": states["raw_interpolated"].position.shape[-2]
            if states["raw_interpolated"] is not None else None,
        "public_samples": public.position.shape[-2] if public is not None else None,
        "public_readback_error": public_error,
        "interpolation_count": ts.reshape(-1).tolist() if ts is not None else None,
        "interpolation_timeopt_reported_ms": float(native.timeopt_time) * 1000,
    }


def model_preflight(args, recipe, model, pose, torch, cfg, info):
    sys.path.insert(1, str(WORKSPACE / "research/native"))
    from smoke_benchmark_finger_geometry import cpu_lock_link_poses
    from curobo._src.state.state_joint import JointState
    from curobo.tests._src.robot.dynamics.rnea_numpy_reference import rnea

    robot, adoption = robot_model(torch, args.checkout, cfg, recipe, model, cpu_lock_link_poses)
    position = torch.from_numpy(pose[0])[None]
    velocity = position.sin() * .13
    acceleration = position.cos() * .24
    zero = torch.zeros_like(position)
    state = JointState(position=position, velocity=velocity, acceleration=acceleration)
    calls = {}
    lowered = NpuPoseTorque(robot.dynamics, calls, "preflight")
    position.requires_grad_(True)
    torque = lowered.compute_inverse_dynamics(state)
    gradient = torch.autograd.grad(torque.sum(), position)[0]
    fields = {key: model[key] for key in MODEL_FIELDS}
    fields["joint_offset_map"] = fields["joint_offset_map"].reshape(-1, 2)
    oracle = rnea(pose[0], host(velocity)[0], host(acceleration)[0], **fields)[0]
    require(np.allclose(host(torque)[0], oracle, atol=5e-5, rtol=1e-5), "Torque oracle disagrees")
    require(bool(torch.isfinite(gradient).all()) and bool(gradient.abs().max() > 0),
            "Loaded Torch inverse dynamics must provide an autograd path")
    cfgs = {}
    for profile in PROFILES:
        try:
            configure_planner(torch, recipe, pose, cfg, robot, profile)
        except ValueError as error:
            require(str(error) == "LBFGS requires a CUDA or NPU device",
                    "Unexpected CPU planner setup failure")
            cfgs[profile] = {"verified_tagged_defaults": True, "planner_cpu_status": "unsupported",
                             "reason": str(error), "settings": PROFILES[profile]}
        else:
            cfgs[profile] = {"verified_tagged_defaults": True, "planner_cpu_status": "configured"}
    report = {"status": "preflight", "platform": info, "runner_sha256": digest(Path(__file__)),
              "bundle_sha256": args.bundle_sha256, "pose_input_sha256": pose[-1],
              "pose_id": POSE_ID, "model_sha256": recipe["model_sha256"],
              "model_binding": adoption, "nominal_payload_kg": 3, "cpu_model_effort_check_max_error_nm": float(
                  np.max(np.abs(host(torque)[0] - oracle))),
              "cpu_loaded_gradient_max_abs": float(host(gradient.abs().max())),
              "profiles": cfgs,
              "scope": "loaded public RobotCfg, tagged API defaults, RNEA and autograd preflight"}
    dump(args.output / "record.json", report, exclusive=True)
    print(json.dumps(report, indent=2), flush=True)


def actual_request(args, recipe, model, pose, torch, cfg, sync, info, record):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.pose import Pose
    from curobo._src.types.tool_pose import GoalToolPose

    path = args.output / "record.json"
    times = PROFILES[args.profile]
    seed = recipe["case"]["seed"]
    began = perf_counter_ns()
    robot, record["model_binding"] = robot_model(torch, args.checkout, cfg, recipe, model, None)
    dump(path, record)
    start_values, target_values, boxes, names, _ = pose
    fields = ("use_cuda_graph", "enable_timeopt", "graph_planner_algorithm", "fit_graph_seed_to_bspline")
    torch.manual_seed(seed)
    with ExitStack() as stack:
        torque_calls = stack.enter_context(rollout_dynamics(robot)) if args.backend == "npu" else {}
        native_clock = stack.enter_context(observe_native_timer()) if args.profile == "stock" else []
        cls, configuration = configure_planner(torch, recipe, pose, cfg, robot, args.profile)
        planner = cls(configuration)
        sync()
        record.update(phase="ready", planner_setup_ms=elapsed_ms(began),
                      **{key: getattr(configuration, key, times.get(key)) for key in fields},
                      solver_seeds={"ik": planner.ik_solver.config.num_seeds,
                                    "trajopt": planner.trajopt_solver.config.num_seeds})
        dump(path, record)
        timer = None
        for repeat in range(args.warm_repeats + 1):
            row = {"repeat": repeat, "stage": "request"}
            record["rows"].append(row)
            dump(path, record)
            torch.manual_seed(seed)
            planner.reset_seed()
            native_clock.clear()
            before_torque = torque_calls.copy()
            began = perf_counter_ns()
            current = JointState.from_position(torch.from_numpy(start_values.copy()).to(cfg.device)[None],
                                               joint_names=list(planner.joint_names))
            goal = GoalToolPose.from_poses({"panda_hand": Pose.from_list(target_values.tolist(), device_cfg=cfg)})
            require(same_bits(host(current.position[0]), start_values), "Start pose round trip changed")
            sync()
            row["request_inputs_ms"] = elapsed_ms(began)
            began = perf_counter_ns()
            if args.profile == "stock":
                native = planner.plan_pose(goal, current)
            else:
                native = planner.plan_pose(goal, current, max_attempts=times["attempts"],
                                           enable_graph_attempt=times["rrt_start_attempt"])
            sync()
            row.update(native_plan_wall_ms=elapsed_ms(began), stage="native_readback",
                       graph_calls=[{"success": call.success, "growth_steps": call.growth_steps,
                                     "solve_ms": 1000 * call.solve_time}
                                    for call in getattr(planner, "last_graph_call_telemetry", ())],
                       native_rollout_torque_calls={k: v - before_torque.get(k, 0)
                                                   for k, v in torque_calls.items()})
            if native is None:
                row.update(stage="no_plan", native_success=False)
                dump(path, record)
                continue
            result = {}
            began = perf_counter_ns()
            row["native_success"] = bool(native.success.numel() == 1 and native.success.reshape(-1)[0])
            row["trajectory_source"] = native.trajectory_source
            row["native_interpolation"] = distinct_native_readback(native, result)
            row["raw_native_readback_ms"] = elapsed_ms(began)
            if not row["native_success"]:
                row.update(stage="native_rejected")
                archive_packet(args.output, row, result)
                dump(path, record)
                continue
            try:
                controls, initial, endpoint, dt = boundary = selected_cubic(torch, native, current, planner)
                result.update(selected_start=host(initial.position[0]), selected_controls=host(controls[0]),
                              selected_goal=host(endpoint[0]), selected_knot_dt=host(dt[0]))
                if args.backend == "npu" and not all(row["native_rollout_torque_calls"].get(k, 0)
                                                     for k in ("POSITION", "BSPLINE_3")):
                    raise UnsupportedPose("Payload-aware IK or TrajOpt effort evaluation didn't run")
                if args.profile == "stock":
                    profile, evidence = selected_native_clock(native_clock, result, native, boundary)
                    require(all(s["profile"] == [511, .95, .95, 10, True] for s in profile),
                            "Stock integrated TimeOpt options differ")
                    row.update(stock_timing_observations=profile, stock_selected_observation=evidence,
                               stage="needs_cpu_audit")
                else:
                    if timer is None:
                        began = perf_counter_ns()
                        timer = study_timer(args.backend, robot, planner)
                        sync()
                        row["retimer_setup_ms"] = elapsed_ms(began)
                    solver, torque = timer
                    began = perf_counter_ns()
                    timing = solver.timeopt(*boundary)
                    sync()
                    solve = elapsed_ms(began)
                    result.update(timing_status=host(timing.status), timing_success=host(timing.success),
                                  selected_timing_controls=host(timing.timing_controls[0]),
                                  selected_duration=host(timing.duration))
                    row["selected_timeopt_wall_ms"] = solve
                    if bool(timing.success[0]):
                        began = perf_counter_ns()
                        clock = timing.duration[:, None] * torch.linspace(0, 1, 401, device=cfg.device)
                        commands = solver.sample(clock)
                        effort = torque(commands)
                        sync()
                        row["sample_and_effort_device_ms"] = elapsed_ms(began)
                        began = perf_counter_ns()
                        append_state(result, "study_controller", commands)
                        result.update(study_controller_time=host(clock[0]),
                                      study_controller_torque=host(effort[0]))
                        row.update(study_controller_readback_ms=elapsed_ms(began), stage="needs_cpu_audit")
                    else:
                        row["stage"] = "retime_rejected"
            except UnsupportedPose as error:
                row.update(stage="unsupported_native_result", reason=str(error))
            archive_packet(args.output, row, result)
            dump(path, record)
    record.update(phase="complete", finished_utc=now())
    dump(path, record)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check", "run"))
    parser.add_argument("--backend", choices=("cpu", "npu", "cuda"), default="cpu")
    parser.add_argument("--profile", choices=PROFILES, default="study")
    parser.add_argument("--checkout", type=Path, default=CHECKOUT)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--fixed-stage-bundle", type=Path)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warm-repeats", type=int, choices=range(4), default=2)
    args = parser.parse_args()
    args.checkout = args.checkout.resolve(strict=True)
    if args.mode == "freeze":
        mask_devices()
        require(args.fixed_stage_bundle is not None, "Supply the pinned fixed-stage input")
        freeze(args)
        return
    require(args.output and args.output.is_dir() and not any(args.output.iterdir())
            and args.bundle_sha256, "Use a new output directory and a pinned request bundle")
    recipe, model, pose = read_pose_bundle(args.bundle, args.bundle_sha256)
    if args.mode == "check":
        require(args.backend == "cpu", "Preflight is CPU only")
        mask_devices()
        torch, cfg, _, info = configure_source(args, recipe)
        model_preflight(args, recipe, model, pose, torch, cfg, info)
        return

    require(args.backend != "cpu", "Actual pose timing requires the registered accelerator")
    record = {"phase": "setup", "backend": args.backend, "profile": args.profile,
              "settings": PROFILES[args.profile], "bundle_sha256": args.bundle_sha256,
              "pose_input_sha256": pose[-1], "model_sha256": recipe["model_sha256"],
              "pose_id": POSE_ID, "payload_kg": 3, "rows": [], "created_utc": now(),
              "runner_sha256": digest(Path(__file__))}
    path = args.output / "record.json"
    if args.backend == "npu" and args.profile == "stock":
        record.update(phase="unsupported_release_profile",
                      reason="Tagged in-planner TimeOpt explicitly requires CUDA FP32. "
                             "The release graph and seed-fitter settings have no matching NPU profile.")
        dump(path, record, exclusive=True)
        return
    dump(path, record, exclusive=True)
    try:
        torch, cfg, sync, info = configure_source(args, recipe)
        record["platform"] = info
        actual_request(args, recipe, model, pose, torch, cfg, sync, info, record)
    except Exception as error:
        record.update(phase="runtime_error", error_type=type(error).__name__, error=str(error))
        dump(path, record)
        raise


if __name__ == "__main__":
    main()
