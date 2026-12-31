"""Archive exact 3kg cubics and run identical-boundary TimeOpt component clocks."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import timeopt_stock_cuda as native


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parents[2] / "ascend_motion"
RUNS = PROJECT.parents[1] / "runs/ascend-motion-port"
PUBLIC = RUNS / "public-geometry-freeze-20261202T084452Z"
SCHEMA = "hybrid-public-fixed-cubic-loaded-clock-v1"
MODELS = ("motion_benchmaker", "mpinets")
SHAPE = {"start": (7,), "controls": (16, 7), "goal": (7,), "knot_dt": ()}
CLOCK_WORKER = "Fixed FP32 cubic, device upload/staging, TimeOpt, 401 points, torque, synchronization and host readback"
WARM_REPEATS = 3


def sha(value):
    return sha256(value).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(valid, text):
    if not valid:
        raise ValueError(text)


def mask_cpu():
    for key in ("CUDA_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
        os.environ[key] = ""
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


def archive_boundary(values):
    for key, dims in SHAPE.items():
        value = values[key]
        require(value.shape == dims and value.dtype == np.dtype("<f4") and np.isfinite(value).all(),
                f"Wrong native path array {key}")
    require(float(values["knot_dt"]) == float(np.float32(.1))
            and np.array_equal(values["controls"][-1], values["goal"]), "Invalid path boundary")
    return values


def native_hashes(checkout):
    git = ["git", "-C", str(checkout)]
    require(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == native.COMMIT,
            "Use the pretrained stock Fast tag as source")
    extras = subprocess.check_output(
        [*git, "ls-tree", "-r", "--name-only", native.COMMIT, "--",
         "curobo/_src/curobolib/kernels/trajectory/timeopt", "curobo/_src/curobolib/kernels/dynamics"],
        text=True,
    ).splitlines()
    names = dict.fromkeys((*native.BASELINE_SOURCE_PATHS, *extras))
    return {name: sha(subprocess.check_output([*git, "show", f"{native.COMMIT}:{name}"])) for name in names}


def public_case(public_manifest, row):
    shards = {entry["id"]: entry for entry in public_manifest["shards"]}
    descriptor = shards[row["source_shard"]]
    content = (PUBLIC / descriptor["case_file"]).read_bytes()
    require(sha(content) == descriptor["case_file_sha256"], "Source public shard differs")
    case = json.loads(content)["cases"][row["slot"]]
    payload = json.dumps(case, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(sha(payload) == row["payload_sha256"] and case["case"] == row["case"], "Wrong numeric public request")
    return case


def freeze_bundle(args):
    mask_cpu()
    from freeze_public_hybrid_study import boundary, PILOT_SHA

    record = read(args.export)
    require(record["schema"] == "hybrid-public-exposed-retime-export-v1"
            and record["cpu_pilot_registration_sha256"] == PILOT_SHA, "Unexpected cubic transfer")
    run = Path(record["cpu_pilot_path"]).resolve(strict=True)
    require(run.is_relative_to(RUNS.resolve()) and run.name.startswith("hybrid-public-frontend-cpu-"),
            "Read only the exposed public pilot")
    require(sha((PUBLIC / "manifest.json").read_bytes()) == record["public_manifest_sha256"],
            "Public manifest differs")
    require(sha((run / "summary.json").read_bytes()) == record["cpu_pilot_summary_sha256"], "Wrong public pilot")
    manifest = read(PUBLIC / "manifest.json")
    native.cpu_support(WORKSPACE)
    import warp
    warp.config.kernel_cache_dir = str(args.output.parent / "warp-cache")
    from check_payload_component import official_models, with_mass, FINGERS, shared
    entries = {}
    joint_names = None
    for dataset in MODELS:
        config = with_mass(official_models(dataset)[0], 3).kinematics_config
        model = {name: getattr(config, name).detach().cpu().numpy() for name in native.MODEL_FIELDS}
        model.update({f"limits_{name}": getattr(config.joint_limits, name).cpu().numpy() for name in native.LIMIT_FIELDS})
        require(model["link_masses_com"][12, 3] == np.float32(3.0) and model["link_map"][12] == 9,
                "The fixed numeric payload changed")
        entries[f"{dataset}-model.npz"] = native.npz_bytes(model)
        if joint_names is None:
            joint_names = list(config.joint_names)
        require(joint_names == list(config.joint_names), "Opposite hand profiles change arm names")
    packets = []
    for index, row in enumerate(record["unique_cubics"]):
        path = run / row["run_file"]
        require(path.parent == run and sha(path.read_bytes()) == row["raw_packet_sha256"], "Changed prior cubic")
        data, identity = boundary(path)
        require(identity == row["boundary_sha256"] and row["finger_position"] == FINGERS[row["dataset"]],
                "The cubic or locked hand identity differs")
        case = public_case(manifest, row["member"])
        require(np.array_equal(np.asarray(case["start"], np.float32), data["start"]), "Cubic start is not exact")
        entry = f"cubic-{index:02d}.npz"
        archive_boundary(data)
        entries[entry] = native.npz_bytes(data)
        packets.append({"packet": entry, "case": case, **row})
    require(len(packets) == 10 and len(record["trials"]) == 36, "Wrong exposed denominator")
    details = {
        "schema": SCHEMA, "commit": native.COMMIT, "gravity": list(shared.GRAVITY),
        "joint_names": joint_names, "settings": record["clock"], "cubics": packets,
        "trial_map": record["trials"], "profiles": record["counts"],
        "bundle_entry_sha256": {name: sha(data) for name, data in entries.items()},
        "stock_source_hashes": native_hashes(args.checkout),
        "input_export_sha256": sha(args.export.read_bytes()),
    }
    require(args.output.resolve().is_relative_to(RUNS.resolve()), "Archive under canonical public runs")
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as output:
        for name, values in entries.items():
            output.writestr(name, values)
        output.writestr("manifest.json", json.dumps(details, sort_keys=True, indent=2, allow_nan=False))
    print(native.digest(args.output))


def read_bundle(path, expected):
    require(native.digest(path) == expected, "Shared provider bundle hash differs")
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        require(manifest["schema"] == SCHEMA and manifest["commit"] == native.COMMIT,
                "Incorrect shared provider registration")
        data = {name: archive.read(name) for name in manifest["bundle_entry_sha256"]}
    require({name: sha(blob) for name, blob in data.items()} == manifest["bundle_entry_sha256"],
            "A shared provider input changed")
    model = {key: native.npz_arrays(data[f"{key}-model.npz"]) for key in MODELS}
    packets = [(row, archive_boundary(native.npz_arrays(data[row["packet"]]))) for row in manifest["cubics"]]
    require(len(packets) == 10 and len(manifest["trial_map"]) == 36, "Incomplete registered inputs")
    settings = manifest["settings"]
    require(settings["payload_kg"] == 3 and settings["controls"] == 16 and settings["commands"] == 401
            and settings["intervals"] == 1023 and settings["iterations"] == 10
            and settings["limit_scale"] == settings["jerk_limit_scale"] == .945, "Incorrect clock policy")
    return manifest, model, packets


def audit_support():
    native.cpu_support(WORKSPACE)
    from affine import independent, limits_of, payload
    from probe_timeopt_box_cpu import spline_from_retimmer_inputs
    return independent, limits_of, payload.fixture, spline_from_retimmer_inputs


def provider(args, manifest):
    if args.backend == "cuda":
        torch, _, _, _ = native.stock_module(args.checkout, manifest)
        require(torch.cuda.device_count() == 1, "Exactly one CUDA device must be visible")
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
        require(torch.cuda.get_device_name(device) == native.GPU_NAME, "Wrong matched RTX model")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return torch, device, lambda: torch.cuda.synchronize(device), {
            "device": torch.cuda.get_device_name(device), "cuda": torch.version.cuda,
        }
    from timeopt_950pr import configure
    return configure(args.checkout, args.backend)


def pack_input(torch, device, arrays):
    from curobo._src.state.state_joint import JointState

    staged = [torch.from_numpy(arrays[key]).to(device).clone().contiguous() for key in native.BOUNDARY]
    boundary = (staged[1][None], JointState.from_position(staged[0][None]), staged[2][None], staged[3].reshape(1))
    require(boundary[1].position.data_ptr() == staged[0].data_ptr(), "The staged start does not alias native input")
    return staged, boundary


def attach_worker(torch, device, meta, model, arrays, sync, backend):
    from curobo._src.motion.motion_trajectory_timeopt_cfg import TrajectoryTimeOptCfg
    from curobo._src.robot.types.kinematics_params import KinematicsParams
    from curobo._src.types.device_cfg import DeviceCfg

    names = meta["joint_names"]
    robot = native.robot_from_arrays(torch, DeviceCfg, KinematicsParams, model, names, device)
    params = robot.kinematics_config
    for key in native.MODEL_FIELDS:
        require(native.same_bits(model[key], getattr(params, key).cpu().numpy()), f"Model staging changed {key}")
    for key in native.LIMIT_FIELDS:
        require(native.same_bits(model[f"limits_{key}"], getattr(params.joint_limits, key).cpu().numpy()),
                f"Limit staging changed {key}")
    cfg = TrajectoryTimeOptCfg(robot=robot, n_knots=16, gravity=tuple(meta["gravity"]),
                               batch_size=1, num_intervals=1023, max_iterations=10,
                               use_cuda_graph=backend == "cuda", limit_scale=.945, jerk_limit_scale=.945)
    staged, boundary = pack_input(torch, device, arrays)
    steps = torch.linspace(0, 1, 401, device=device, dtype=torch.float32)
    setup = {}
    if backend == "cuda":
        from curobo._src.motion.motion_trajectory_timeopt import TrajectoryTimeOpt
        from curobo._src.robot.dynamics.dynamics import Dynamics
        from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg

        solver = TrajectoryTimeOpt(cfg)
        dynamics = Dynamics(DynamicsCfg(params, robot.device_cfg, list(cfg.gravity)))
        dynamics.setup_batch_size(401)
        return staged, lambda: native.call_native(torch, solver, dynamics, boundary, steps), setup

    from curobo._src.motion.motion_torch_trajectory_timeopt import TorchTrajectoryTimeOpt
    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward
    from timeopt_950pr import capture, readback, retime, sample

    dynamics = TorchRneaForward(params, device, cfg.gravity)
    solver = TorchTrajectoryTimeOpt(cfg, dynamics, use_banded_factor=True)
    solver._setup_path(True)

    def eager():
        sync()
        started = perf_counter_ns()
        value = readback(sample(solver, dynamics, *retime(solver, boundary, steps)))
        sync()
        return value, {"host_array_wall_ms": (perf_counter_ns() - started) / 1e6}

    if backend == "cpu":
        return staged, eager, setup

    ref, _ = eager()
    graph, bound_values, constants, stream, setup = capture(torch, device, solver, dynamics, boundary, steps, sync)

    def replay():
        _ = constants, stream
        sync()
        began = perf_counter_ns()
        graph.replay()
        sync()
        host = readback(bound_values)
        sync()
        return host, {"host_array_wall_ms": (perf_counter_ns() - began) / 1e6}

    tested, _ = replay()
    require(all(native.same_bits(value, ref[k]) for k, value in tested.items()), "Exposed graph calibration differs")
    return staged, replay, {**setup, "exposed_eager_vs_graph_bitwise": True}


def run_clock(args, meta, models, packets):
    if args.backend in ("cpu", "npu"):
        require(args.output.resolve().is_relative_to(RUNS.resolve()), "Use canonical CPU/NPU runs")
    if args.backend == "cpu":
        mask_cpu()
    args.checkout = args.checkout.resolve()
    torch, device, sync, info = provider(args, meta)
    args.output.mkdir(mode=0o700)
    receipt = {"schema": SCHEMA, "backend": args.backend, "bundle_sha256": args.sha256,
               "runtime": info, "runner_sha256": native.digest(Path(__file__)),
               "scope": CLOCK_WORKER, "runs": [], "setups": {}}
    contexts = {}
    for dataset, raw in models.items():
        before = perf_counter_ns()
        calibration = next(arrays for row, arrays in packets if row["dataset"] == dataset)
        contexts[dataset] = attach_worker(torch, device, meta, raw, calibration, sync, args.backend)
        receipt["setups"][dataset] = {
            **contexts[dataset][2], "shared_context_setup_ms": (perf_counter_ns()-before)/1e6,
        }
    phase_count = 1 if args.backend == "cpu" else 1 + WARM_REPEATS
    for phase in range(phase_count):
        for index, (row, arrays) in enumerate(packets):
            staged, call, _ = contexts[row["dataset"]]
            sync()
            began = perf_counter_ns()
            for key, target in zip(native.BOUNDARY, staged, strict=True):
                target.copy_(torch.from_numpy(arrays[key]).to(device))
            sync()
            upload = (perf_counter_ns()-began)/1e6
            output, timers = call()
            total = (perf_counter_ns()-began)/1e6
            require(output["position"].shape == (1, 401, 7), "Wrong 401-command packet")
            file = args.output / f"phase-{phase}-cubic-{index}.npz"
            with file.open("xb") as archive:
                np.savez_compressed(archive, **output)
            receipt["runs"].append({
                "boundary_sha256": row["boundary_sha256"], "phase": phase, "file": file.name,
                "packet_sha256": native.digest(file), "upload_ms": upload,
                "upload_through_host_ms": total, **timers,
            })
            temp = args.output / "record.partial"
            native.dump(temp, receipt)
            temp.replace(args.output / "record.json")
    print(json.dumps({"backend": args.backend, "provider_calls": len(receipt["runs"]),
                      "archive": str(args.output / "record.json")}))


def read_issued(path):
    archive = native.npz_arrays(path.read_bytes())
    for name in ("position", "velocity", "acceleration", "jerk", "torque", "time", "timing_controls"):
        require(name in archive and archive[name].shape[0] == 1, f"Wrong issued {name} layout")
    return {**{name: archive[name][0] for name in (
        "position", "velocity", "acceleration", "jerk", "torque", "time", "timing_controls",
    )}, "timing_success": archive["timing_success"][0]}


def audit_host(args, meta, models, packets):
    mask_cpu()
    independent, scales, fixture, to_cubic = audit_support()
    import torch
    from types import SimpleNamespace
    contexts = {}
    for dataset, raw in models.items():
        numeric = SimpleNamespace(**{name: torch.from_numpy(raw[name]) for name in native.MODEL_FIELDS})
        numeric.joint_limits = SimpleNamespace(**{key: torch.from_numpy(raw[f"limits_{key}"]) for key in native.LIMIT_FIELDS})
        contexts[dataset] = (fixture.BatchedInverseDynamics(fixture.NumPyInverseDynamics(numeric)),
                             tuple(item.numpy() for item in scales(numeric)))
    record = read(args.run / "record.json")
    require(record["bundle_sha256"] == args.sha256, "Provider used a different packed boundary")
    inputs = {row["boundary_sha256"]: (row, values) for row, values in packets}
    status = {}
    case_audit = []
    for item in record["runs"]:
        row, arrays = inputs[item["boundary_sha256"]]
        path = args.run / item["file"]
        require(path.parent == args.run and native.digest(path) == item["packet_sha256"], "Changed issued packet")
        q = read_issued(path)
        wanted = row["case"]
        case = {**wanted, "dataset": row["dataset"], "boxes": [
            {"name": key, **value} for key, value in wanted["cuboid"].items()
        ]}
        oracle, limits = contexts[row["dataset"]]
        began = perf_counter_ns()
        curve, spans = to_cubic(arrays["start"], arrays["controls"], arrays["goal"])
        proof = independent("native_timeopt", q, case, arrays, curve, spans, oracle, limits)
        seconds_ms = (perf_counter_ns()-began) / 1e6
        case_audit.append({"proof": proof, "identical_numpy_audit_ms": seconds_ms, **item})
        status[(item["phase"], item["boundary_sha256"])] = proof["status"]
    trials = []
    for row in meta["trial_map"]:
        for profile, source in row["profiles"].items():
            boundary = source["boundary_sha256"]
            expected = [status.get((phase, boundary), "missing_provider") for phase in range(1 + WARM_REPEATS)]
            trials.append({"request_slot": row["request_slot"], "attempt": row["attempt"], "profile": profile,
                           "source": source, "provider_certification": expected if boundary else None})
    native.dump(args.output, {
        "backend": record["backend"], "bundle_sha256": args.sha256,
        "scope": "Common host NumPy model proof time only. Provider clock and this replay are separate.",
        "provider": case_audit, "all_registered_frontend_slots": trials,
    }, exclusive=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    freeze = modes.add_parser("pack")
    freeze.add_argument("--export", type=Path, required=True)
    freeze.add_argument("--checkout", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    for mode in ("check", "run", "audit"):
        item = modes.add_parser(mode)
        item.add_argument("--bundle", type=Path, required=True)
        item.add_argument("--sha256", required=True)
        if mode in ("run", "audit"):
            item.add_argument("--output", type=Path, required=True)
        if mode == "run":
            item.add_argument("--backend", choices=("cpu", "npu", "cuda"), required=True)
            item.add_argument("--checkout", type=Path, required=True)
        if mode == "audit":
            item.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        freeze_bundle(args)
    else:
        manifest, models, packets = read_bundle(args.bundle, args.sha256)
        if args.action == "check":
            print(json.dumps({"loaded_numeric_models": list(models), "unique_exact_cubics": len(packets),
                              "all_cpu_profile_slots": len(manifest["trial_map"]), "device_used": False}))
        elif args.action == "run":
            run_clock(args, manifest, models, packets)
        else:
            audit_host(args, manifest, models, packets)


if __name__ == "__main__":
    main()
