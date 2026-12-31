"""Paired live public service profiles using the same portable loaded-command proof."""

import argparse
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import hybrid_common_command_proof as verify
import hybrid_public_loaded_clock as clock
import timeopt_pose as stock
import timeopt_stock_cuda as native
from timeopt_pose_audit import issued_clock


SCHEMA = "hybrid-public-crossed-live-service-v1"
ARMS = ("hybrid_npu", "stock_cuda")
DEADLINE_MS = 10_000
PHASES = ("first", "warm1", "warm2", "warm3")


def ms(begin):
    return (perf_counter_ns() - begin) / 1e6


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def request_geometry(row):
    data = row["request"]
    return {**data, "id": row["public_key"], "dataset": row["case"][0], "seed": row["seed"],
            "boxes": [{"name": name, **box} for name, box in data["cuboid"].items()]}


def register(args, bundle, original):
    record = {
        "schema": SCHEMA, "exposed_registry_sha256": args.registry_sha,
        "clock_bundle_sha256": args.bundle_sha, "proof_manifest_sha256": args.proof_sha,
        "program_sha256": digest(Path(__file__)),
        "portable_verifier_source_sha256": digest(Path(verify.__file__)),
        "stock_source_sha256": stock.stock_source(args.source),
        "source_archive_commit": native.COMMIT, "geometry_proof_backend": args.proof_backend,
        "request_count_per_arm": len(original["cases"]), "phases": PHASES, "deadline_ms": DEADLINE_MS,
        "primary_scale": .95, "reserve_sensitivity_scale": .945,
        "hybrid": {
            "solver": bundle["settings"], "route": original["live_policy"],
            "initializer": "Frozen one-step proof from live CPU front end with explicit resident TimeOpt graph owner",
        },
        "stock": {"solver": stock.PROFILES["stock"],
                  "timing_limit_scale": args.cuda_timeopt_scale,
                  "geometry_route": "Published stock v0.9.0 Python PRM default",
                  "benchmark_builder_sha256": original.get("builder_sha256"),
                  "comparison_policy": "Original FK/IK/PRM/TrajOpt/integrated TimeOpt; only load and immutable numeric transforms bind shared fixture"},
        "scope": "Exposed live regression. The common 0.95 NumPy score is primary and both arms report .945 reserve sensitivity.",
    }
    # No benchmark builder is executed by this native Python API profile.
    record["stock"].pop("benchmark_builder_sha256")
    native.dump(args.output, record, exclusive=True)
    print(digest(args.output))


def load_registered(args):
    registry = json.loads(args.registry.read_bytes())
    native.require(digest(args.registry) == args.registry_sha and len(registry["cases"]) == 8
                   and registry["input_model_bundle_sha256"] == args.bundle_sha
                   and tuple(registry["phases"]) == PHASES, "Wrong exposed live registry")
    native.require(digest(args.proof_root / "proof-manifest.json") == args.proof_sha,
                   "Wrong portable proof kit")
    if args.action != "register":
        crossed = json.loads(args.crossed.read_bytes())
        native.require(digest(args.crossed) == args.crossed_sha and crossed["schema"] == SCHEMA
                       and crossed["exposed_registry_sha256"] == args.registry_sha
                       and crossed["clock_bundle_sha256"] == args.bundle_sha
                       and crossed["proof_manifest_sha256"] == args.proof_sha
                       and crossed["program_sha256"] == digest(Path(__file__))
                       and crossed["portable_verifier_source_sha256"] == digest(Path(verify.__file__))
                       and crossed["geometry_proof_backend"] == args.proof_backend
                       and crossed["deadline_ms"] == DEADLINE_MS, "Crossed registration differs")
        for row in registry["cases"]:
            payload = json.dumps(row["request"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            native.require(clock.sha(payload) == row["payload_sha256"], "Exposed public numeric payload changed")
    return registry


def bind_cuda_model(torch, checkout, cfg, row, reference):
    from curobo._src.types.robot import RobotCfg
    import yaml

    model_data = yaml.safe_load((checkout / "curobo/content/configs/robot/franka.yml").read_bytes())["robot_cfg"]
    model_data["load_dynamics"] = True
    kin = model_data["kinematics"]
    kin["collision_sphere_buffer"] = 0.0
    kin["collision_link_names"].remove("attached_object")
    kin["tool_frames"] = ["panda_hand"]
    width = row["request"]["finger_position"]
    kin["lock_joints"] = {name: width for name in stock.FINGER_JOINTS}
    robot = RobotCfg.create(model_data, device_cfg=cfg)
    params = robot.kinematics.kinematics_config
    ix = params.link_name_to_idx_map["attached_object"]
    native.require(ix == 12 and params.link_name_to_idx_map["panda_hand"] == 9
                   and int(params.link_map[ix]) == 9, "Unexpected stock payload attachment")
    masses = params.link_masses_com.clone()
    masses[ix, 3] = 3.0
    params = replace(params, link_masses_com=masses)
    native.require(np.all(params.lock_jointstate.position.detach().cpu().numpy() == np.float32(width)),
                   "Native planner finger configuration differs")
    before = None
    for field in native.MODEL_FIELDS:
        tensor = getattr(params, field)
        real = tensor.detach().cpu().numpy()
        expected = reference[field]
        if field == "fixed_transforms" and not native.same_bits(real, expected):
            native.require(real.shape == expected.shape and real.dtype == expected.dtype
                           and np.isfinite(real).all(), "Unexpected stock transforms")
            before = float(np.max(np.abs(real-expected)))
            native.require(before <= 2e-6 and params._dynamics_model is None,
                           "Stock transform differs from common numeric model")
            tensor.copy_(torch.from_numpy(expected).to(cfg.device))
        native.require(native.same_bits(tensor.detach().cpu().numpy(), expected),
                       f"Stock loaded model differs at {field}")
    for field in native.LIMIT_FIELDS:
        actual = getattr(params.joint_limits, field).detach().cpu().numpy()
        native.require(native.same_bits(actual, reference[f"limits_{field}"]), f"Stock limits differ at {field}")
    robot = replace(robot, kinematics=replace(robot.kinematics, kinematics_config=params),
                    dynamics=replace(robot.dynamics, kinematics_config=params))
    return robot, {"normalized_fixed_transform_max_abs": before, "finger_position": width}


def selected_cuda(torch, native_plan, start, planner, width):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.control_space import ControlSpace

    candidate = native_plan.js_solution
    active = list(planner.joint_names)
    native.require(native_plan.trajectory_source == "trajopt" and candidate is not None
                   and planner.trajopt_solver.transition_model.control_space is ControlSpace.BSPLINE_3,
                   "Unsupported released trajectory source")
    names = list(candidate.joint_names or ())
    native.require(names in (active, active + stock.FINGER_JOINTS), "Stock spline joint order differs")
    if len(names) == 9:
        native.require(bool(torch.isfinite(candidate.position[..., 7:]).all())
                       and bool(((candidate.position[..., 7:]-width).abs() <= 1e-6).all())
                       and all(not bool(getattr(candidate, key)[..., 7:].count_nonzero())
                               for key in ("velocity","acceleration","jerk")), "Selected spline fingers changed")
    native.require(candidate.knot is not None and candidate.knot.numel() == 112
                   and candidate.knot_dt is not None and candidate.knot_dt.numel() == 1
                   and torch.equal(candidate.knot, native_plan.solution),
                   "The native plan omitted its selected cubic or clock")
    position = candidate.position.reshape(-1, len(names))[:, :7]
    native.require(bool(torch.isfinite(position).all()) and
                   torch.allclose(position[0], start.position[0], rtol=0, atol=5e-6),
                   "Selected native cubic starts elsewhere")
    return (candidate.knot.reshape(1,16,7).contiguous().clone(),
            JointState.from_position(start.position.clone(), joint_names=active),
            position[-1:].contiguous().clone(), candidate.knot_dt.reshape(1).contiguous().clone())


def observe_issued(arrays, it, active, width):
    names = it["states"]["public_interpolated"]["joint_names"]
    native.require(names in (active, active + stock.FINGER_JOINTS), "Issued stock joint order differs")
    clock, clipping = issued_clock(arrays, it)
    tracks = {key: arrays[f"public_interpolated_{key}"].reshape(-1, len(names))
              for key in ("position","velocity","acceleration","jerk")}
    if len(names) == 9:
        native.require(np.allclose(tracks["position"][:,7:], width, rtol=0, atol=1e-6)
                       and all(not np.any(tracks[key][:,7:]) for key in ("velocity","acceleration","jerk")),
                       "The issued plan has moving or relocated fingers")
    return {**{key: value[:, :7] for key, value in tracks.items()}, "time": clock}, clipping


def stock_one(torch, sync, row, planner, scene, cfg, proof, captured, timing_scale):
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.pose import Pose
    from curobo._src.types.tool_pose import GoalToolPose

    sync()
    started = perf_counter_ns()
    case = request_geometry(row)
    planner.scene_collision_checker.clear_cache()
    planner.update_world(scene)
    torch.manual_seed(case["seed"])
    planner.reset_seed()
    captured.clear()
    start = JointState.from_position(cfg.to_device([case["start"]]), joint_names=list(planner.joint_names))
    pose = case["target"]["position_xyz"] + case["target"]["quaternion_wxyz"]
    goal = GoalToolPose.from_poses({"panda_hand": Pose.from_list(pose, device_cfg=cfg)})
    reply = planner.plan_pose(goal, start)
    sync()
    planning_done = ms(started)
    arrays = {}
    result = {"case": row["public_key"], "request_to_native_return_ms": planning_done}
    if reply is None:
        result["status"] = "no_native_plan"
    else:
        requested = stock.distinct_native_readback(reply, arrays)
        result["native_interpolation"] = requested
        if not bool(reply.success.numel() == 1 and reply.success.reshape(-1)[0]):
            result["status"] = "native_reject"
        else:
            try:
                expected = selected_cuda(torch, reply, start, planner, case["finger_position"])
                profile, exact = stock.selected_native_clock(captured, arrays, reply, expected)
                native.require(all(entry["profile"] == [511, timing_scale, timing_scale, 10, True] for entry in profile),
                               "The integrated TimeOpt profile differs from its registration")
                source = {key: stock.host(v) for key,v in (
                    ("controls",expected[0][0]), ("start",expected[1].position[0]),
                    ("goal",expected[2][0]), ("knot_dt",expected[3][0]),
                )}
                native.require(native.same_bits(source["start"], np.asarray(case["start"],np.float32)),
                               "The stock source does not bind the exact request start")
                commands, clipping = observe_issued(arrays, requested, list(planner.joint_names),
                                                    case["finger_position"])
                coeffs = arrays["selected_timing_controls"]
                duration = arrays["selected_duration"].item()
                native.require(abs(float(commands["time"][-1])-duration) <= 5e-6,
                               "Publication samples are outside the selected native clock")
                staged = ms(started)
                verdict = proof.check({**commands, "timing_controls": coeffs}, source, case)
                result.update(status=verdict["status"], payload_proof=verdict, selector_matches=exact,
                              stock_timing_profiles=profile, independent_proof_ms=ms(started)-staged,
                              native_clipping=clipping)
                arrays.update({f"selected_{key}":value for key,value in source.items()})
            except (ValueError, stock.UnsupportedPose) as err:
                result.update(status="unsupported_native_result", audit_error=str(err))
    result["request_to_verified_packet_ms"] = ms(started)
    result["accepted_by_deadline"] = result["status"] == "certified" and (
        result["request_to_verified_packet_ms"] <= DEADLINE_MS
    )
    if result["status"] == "certified" and not result["accepted_by_deadline"]:
        result["status"] = "late_certified"
    return result, arrays


def save_result(folder, record):
    branch = folder / "record.partial"
    native.dump(branch, record)
    branch.replace(folder / "record.json")


@contextmanager
def integrated_timeopt_profile(scale):
    """Keep the released native solver and change its two numerical reserves."""
    if scale == .95:
        yield
        return
    from curobo._src.solver import solver_timeopt

    original = solver_timeopt.TrajectoryTimeOptCfg

    def configured(*values, **settings):
        return original(*values, **settings, limit_scale=scale, jerk_limit_scale=scale)

    with patch.object(solver_timeopt, "TrajectoryTimeOptCfg", configured):
        yield


def run_cuda(args, registry, meta, models, manifest):
    import os
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    for name, expected in manifest["stock_source_sha256"].items():
        native.require(digest(args.source / name) == expected, f"Unpublished stock source at {name}")
    config = type("CudaConfig", (), {"backend": "cuda", "checkout": args.source.resolve()})
    torch, _, sync, device_info = clock.provider(config, meta)
    from curobo import runtime
    from curobo._src.geom.types import SceneCfg
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

    runtime.torch_compile = False
    dev = DeviceCfg("cuda:0")
    stock.verify_tagged_defaults(MotionPlanner, MotionPlannerCfg)
    proof = verify.Proof(args.proof_root, args.proof_sha, args.source, models, args.proof_backend)
    args.output.mkdir(mode=0o700)
    record = {"schema": SCHEMA, "backend": "stock_cuda", "trial_count": len(registry["cases"])*len(PHASES),
              "phases": PHASES, "paired_registration_sha256": args.crossed_sha, "device": device_info,
              "trials": [], "setup": []}
    save_result(args.output, record)
    timing_scale = manifest["stock"].get("timing_limit_scale", .95)
    with integrated_timeopt_profile(timing_scale), stock.observe_native_timer() as captured:
        for slot, row in enumerate(registry["cases"]):
            launched = perf_counter_ns()
            try:
                robot, binding = bind_cuda_model(torch, args.source, dev, row, models[row["case"][0]])
                config = MotionPlannerCfg.create(robot=robot, scene_model={"cuboid": row["request"]["cuboid"]},
                                                 device_cfg=dev, random_seed=row["seed"])
                native.require(config.ik_solver_config.use_cuda_graph
                               and config.trajopt_solver_config.use_cuda_graph
                               and config.trajopt_solver_config.enable_timeopt
                               and config.graph_planner_algorithm == "prm" and config.fit_graph_seed_to_bspline,
                               "Nondefault released pose profile")
                native.require(config.ik_solver_config.num_seeds == 32
                               and config.trajopt_solver_config.num_seeds == 4, "Wrong released seed budget")
                planner = MotionPlanner(config)
                scene = SceneCfg.create({"cuboid": row["request"]["cuboid"]})
                sync()
                setup = {"status": "ready", "setup_ms": ms(launched), **binding}
            except Exception as error:
                setup = {"status": "setup_error", "setup_ms": ms(launched),
                         "error": f"{type(error).__name__}: {error}"}
            record["setup"].append(setup)
            for repeat, phase in enumerate(PHASES):
                begin = perf_counter_ns()
                try:
                    if setup["status"] != "ready":
                        raise RuntimeError(setup["error"])
                    item, arrays = stock_one(torch, sync, row, planner, scene, dev, proof, captured, timing_scale)
                except Exception as error:
                    item, arrays = ({"case": row["public_key"], "status": "worker_exception",
                                    "accepted_by_deadline": False, "request_error_ms": ms(begin),
                                    "error": f"{type(error).__name__}: {error}"}, {})
                item.update(slot=slot, phase=phase, repeat=repeat)
                if arrays:
                    file = args.output / f"issued-{slot:02d}-{repeat}.npz"
                    with file.open("xb") as f:
                        np.savez_compressed(f, **arrays)
                    item.update(packet=file.name, packet_sha256=digest(file))
                record["trials"].append(item)
                save_result(args.output, record)
                print(row["public_key"], phase, item["status"], flush=True)


def run_hybrid(args, original, meta, models, packets):
    import hybrid_public_live_service as hybrid

    proof = verify.Proof(args.proof_root, args.proof_sha, hybrid.frontend.MODEL_CHECKOUT, models, args.proof_backend)

    def common_contexts(ignored_models, ignored_torch):
        def certificate(_mode, arrays, case, source, _spline, _spans, _oracle, _limits):
            return proof.check(arrays, source, case)

        fit_curve = lambda start, controls, goal: verify.cubic_boundary(
            {"start": start, "controls": controls, "goal": goal},
        )
        return certificate, fit_curve, {key: (None, None) for key in models}

    args.checkout, args.sha256 = args.source, args.bundle_sha
    args.registration_sha = args.registry_sha
    args.backend = "npu"
    with patch.object(hybrid, "numpy_contexts", common_contexts):
        hybrid.run(args, original, models, packets, meta)
    native.dump(args.output / "paired-registration.json",
                {"crossed_sha256": args.crossed_sha, "proof_sha256": args.proof_sha,
                 "compiled_or_numpy": args.proof_backend}, exclusive=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest="action", required=True)
    for name in ("register", "check", "run"):
        sub = commands.add_parser(name)
        for path in ("registry", "bundle", "proof-root", "source"):
            sub.add_argument(f"--{path}", type=Path, required=True)
        for key in ("registry-sha", "bundle-sha", "proof-sha"):
            sub.add_argument(f"--{key}", required=True)
        sub.add_argument("--proof-backend", choices=("compiled","numpy"), default="compiled")
        if name == "register":
            sub.add_argument("--cuda-timeopt-scale", type=float, choices=(.95, .94), default=.95)
        if name != "register":
            sub.add_argument("--crossed", type=Path, required=True)
            sub.add_argument("--crossed-sha", required=True)
        if name != "check":
            sub.add_argument("--output", type=Path, required=True)
        if name == "run":
            sub.add_argument("--arm", choices=ARMS, required=True)
    args = p.parse_args()
    original = load_registered(args)
    bundle, models, packets = clock.read_bundle(args.bundle,args.bundle_sha)
    if args.action == "register":
        register(args, bundle, original)
    elif args.action == "check":
        checked = verify.Proof(args.proof_root, args.proof_sha, args.source, models, args.proof_backend)
        print(json.dumps({"requests":len(original["cases"]), "arms":ARMS,
                          "proof":checked.transport, "device_used":False}))
    elif args.arm == "stock_cuda":
        run_cuda(args, original, bundle, models, json.loads(args.crossed.read_bytes()))
    else:
        run_hybrid(args, original, bundle, models, packets)


if __name__ == "__main__":
    main()
