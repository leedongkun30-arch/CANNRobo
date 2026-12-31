"""Run tagged NVIDIA Fast TimeOpt on immutable archived paths and audit on masked CPU."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np


COMMIT = "42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83"
BOUNDARY = ("start", "controls", "goal", "knot_dt")
PROFILES = {"tagged_511": (511, .95), "research_1023": (1023, .945)}
FACTORIAL_PROFILES = {
    "tagged_511": (511, .95), "margin_511": (511, .945),
    "grid_1023": (1023, .95), "research_1023": (1023, .945),
}
ARCHIVED_TWO_ARM_RUNNER = "660fef2be9230de387ba7e110f198b3962e59b534231dbb576428b7fb37da64d"

MODEL_FIELDS = ("fixed_transforms", "link_map", "joint_map", "joint_map_type", "joint_offset_map",
                "link_masses_com", "link_inertias")
LIMIT_FIELDS = ("position", "velocity", "acceleration", "jerk", "effort")
COMMAND_FIELDS = ("position", "velocity", "acceleration", "jerk", "torque")
GPU_NAME = "NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU"
BASELINE_SOURCE_PATHS = (
    "curobo/_src/motion/motion_trajectory_timeopt.py",
    "curobo/_src/motion/motion_trajectory_timeopt_cfg.py",
    "curobo/_src/motion/motion_trajectory_timeopt_result.py",
    "curobo/_src/trajectory/timeopt/timeopt_basis.py",
    "curobo/_src/trajectory/timeopt/timeopt_solver.py",
    "curobo/_src/curobolib/backends/cuda_core_backend/trajectory_timeopt.py",
    "curobo/_src/robot/dynamics/dynamics.py",
    "curobo/_src/robot/dynamics/dynamics_cfg.py",
    "curobo/_src/robot/types/kinematics_params.py",
    "curobo/_src/util/cuda_graph_util.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return sha256(value if isinstance(value, bytes) else value.read_bytes()).hexdigest()


def mask_devices():
    for key in ("CUDA_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
        os.environ[key] = ""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


def cpu_support(root):
    research = root / "research"
    native = research / "native"
    payload = research / "fast-payload-native"
    sys.path[:0] = [str(path) for path in (
        native / "curobo-v0.9.0", native / "deps", payload / "uniform-dynamics", payload,
        research / "fast-payload-component", research / "fast-payload-vjp", native, root,
        research / "native-v2-obstruction", research / "native-v2-validation", research / "fast-cross-device",
        research / "cubic-command-certificate" / "native-progress",
    )]


def npz_bytes(arrays):
    sink = BytesIO()
    np.savez(sink, **arrays)
    return sink.getvalue()


def npz_arrays(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as pack:
        return {name: pack[name].copy() for name in pack.files}


def freeze(args):
    from timeopt_parity_preflight import CUDA_REPORTS, TRANSFER_SHA, GRAPH_ROOT, GRAPH_V3
    from timeopt_parity_preflight import GRAPH_SOURCE, GRAPH_SLOTS, GRAPH_RAW_SHA
    from timeopt_parity_preflight import checked_json, checked_path

    mask_devices()
    cpu_support(args.workspace)
    from check_payload_component import official_models, with_mass

    prior = checked_path(args.workspace, CUDA_REPORTS + "/timeopt-stage-inputs.zip", TRANSFER_SHA)
    with ZipFile(prior) as pack:
        unloaded_manifest = json.loads(pack.read("bundle.json"))
        unloaded_model = pack.read("model.npz")
    require(digest(unloaded_model) == unloaded_manifest["model_sha256"], "Changed unloaded model")
    entries = {}
    cases = []
    for slot, row in enumerate(unloaded_manifest["fixtures"]):
        source = checked_json(args.workspace, row["archived_source"], row["archived_source_sha256"])
        names = ("current_state", "selected_raw_controls", "terminal_state", "native_knot_dt_s")
        require(all(source[key] == row[key] for key in names), "Changed unloaded fixture bytes")
        shape = {key: np.array(row[field], dtype=np.float32)
                 for key, field in zip(BOUNDARY, names)}
        packet = f"unloaded-{slot}.npz"
        entries[packet] = npz_bytes(shape)
        cases.append({"model": "unloaded", "name": row["fixture"], "packet": packet,
                      "upstream_sha256": row["archived_source_sha256"]})
    graph = checked_json(args.workspace, f"{GRAPH_ROOT}/{GRAPH_V3}/record.json", GRAPH_RAW_SHA)
    for slot, receipt in GRAPH_SLOTS.items():
        row = graph["originals"][str(slot)]
        source = checked_path(args.workspace, f"{GRAPH_SOURCE}/{receipt}/graph-fixed/cubic.npz",
                              row["source_sha256"])
        packet = f"loaded-{slot}.npz"
        entries[packet] = source.read_bytes()
        cases.append({"model": "loaded", "name": row["case"], "slot": slot, "packet": packet,
                      "upstream_sha256": row["source_sha256"]})
    loaded = with_mass(official_models("motion_benchmaker")[0], 3).kinematics_config
    require(loaded.joint_names == unloaded_manifest["joint_names"], "Joint names differ")
    loaded_model = {name: getattr(loaded, name).detach().numpy() for name in MODEL_FIELDS}
    loaded_model.update({f"limits_{name}": getattr(loaded.joint_limits, name).detach().numpy()
                         for name in LIMIT_FIELDS})
    entries["unloaded-model.npz"] = unloaded_model
    entries["loaded-model.npz"] = npz_bytes(loaded_model)
    tree = args.source.resolve()
    args_git = ["git", "-C", str(tree)]
    paths = BASELINE_SOURCE_PATHS + tuple(subprocess.check_output(
        args_git + ["ls-tree", "-r", "--name-only", COMMIT, "--",
                    "curobo/_src/curobolib/kernels/trajectory/timeopt",
                    "curobo/_src/curobolib/kernels/dynamics"], text=True).splitlines())
    require(len(paths) >= 16, "Incomplete stock source")
    sources = {path: digest(subprocess.check_output(args_git + ["show", f"{COMMIT}:{path}"]))
               for path in paths}
    manifest = {"tag": "v0.9.0", "commit": COMMIT, "stock_source_hashes": sources,
                "profile_defaults": PROFILES, "joint_names": unloaded_manifest["joint_names"],
                "gravity": unloaded_manifest["settings"]["gravity"], "cases": cases,
                "bundle_entry_sha256": {name: digest(raw) for name, raw in entries.items()},
                "original_unloaded_bundle_sha256": TRANSFER_SHA,
                "original_loaded_graph_receipt_sha256": GRAPH_RAW_SHA}
    with ZipFile(args.output, "x") as pack:
        for name, value in entries.items():
            pack.writestr(name, value)
        pack.writestr("manifest.json", json.dumps(manifest, indent=2))
    print(f"Frozen {len(cases)} exact cubic paths and two model tensors: {digest(args.output)}")


def read_bundle(path, expected):
    require(digest(path) == expected, "Frozen bundle hash mismatch")
    with ZipFile(path) as bundle:
        meta = json.loads(bundle.read("manifest.json"))
        require(meta["tag"] == "v0.9.0" and meta["commit"] == COMMIT
                and len(meta["cases"]) == 6, "Incorrect bundle profile")
        entries = {name: bundle.read(name) for name in meta["bundle_entry_sha256"]}
    require(meta["bundle_entry_sha256"] == {k: digest(v) for k, v in entries.items()},
            "Bundle contents changed")
    cases = []
    for row in meta["cases"]:
        archive = npz_arrays(entries[row["packet"]])
        shape = {k: archive[k] for k in BOUNDARY}
        for key, expected_shape in zip(BOUNDARY, ((7,), (16, 7), (7,), ())):
            value = shape[key]
            require(value.dtype == np.float32 and value.shape == expected_shape
                    and np.isfinite(value).all(), f"Invalid {row['name']} {key}")
        require(float(shape["knot_dt"]) > 0, "Original dt must be positive")
        cases.append((row, shape))
    models = {name: npz_arrays(entries[f"{name}-model.npz"]) for name in ("loaded", "unloaded")}
    return meta, cases, models


def stock_module(source, meta):
    for path, expected in meta["stock_source_hashes"].items():
        require(digest(source / path) == expected, f"Tagged TimeOpt source differs: {path}")
    sys.path.insert(0, str(source))
    import torch
    import curobo
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.robot.types.kinematics_params import KinematicsParams
    from curobo._src.motion.motion_trajectory_timeopt_cfg import TrajectoryTimeOptCfg

    require(Path(curobo.__file__).resolve().parent == source / "curobo",
            "Imported a different cuRobo checkout")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    return torch, DeviceCfg, KinematicsParams, TrajectoryTimeOptCfg


def robot_from_arrays(torch, DeviceCfg, KinematicsParams, raw, names, device):
    def tensor(name):
        return torch.from_numpy(raw[name]).to(device).contiguous()

    params = SimpleNamespace(
        **{name: tensor(name) for name in MODEL_FIELDS},
        joint_limits=SimpleNamespace(**{name: tensor(f"limits_{name}") for name in LIMIT_FIELDS}),
        num_dof=len(names), joint_names=names, num_links=len(raw["link_map"]), _dynamics_model=None,
    )
    KinematicsParams._compute_link_level_order(params)
    params.n_tree_levels = len(params.link_level_offsets) - 1
    return SimpleNamespace(kinematics_config=params, device_cfg=DeviceCfg(device))


def profiles(robot, batch, cfg_type, gravity):
    default = cfg_type(robot=robot, batch_size=batch, gravity=tuple(gravity))
    require((default.num_intervals, default.limit_scale, default.jerk_limit_scale,
             default.max_iterations, default.timing_controls, default.n_knots, default.use_cuda_graph)
            == (511, .95, .95, 10, 32, 16, True), "Tagged TimeOpt defaults differ")
    return {
        name: default if name == "tagged_511" else cfg_type(
            robot=robot, batch_size=batch, gravity=tuple(gravity), num_intervals=intervals,
            limit_scale=scale, jerk_limit_scale=scale)
        for name, (intervals, scale) in PROFILES.items()
    }


def dump(path, body, *, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(body, stream, indent=2, allow_nan=False)
        stream.write("\n")


def same_bits(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def call_native(torch, solver, rnea, boundary, steps):
    controls, start, goal, knot_dt = boundary
    sync = torch.cuda.synchronize
    sync()
    start_wall = perf_counter_ns()
    result = solver.timeopt(controls, start, goal, knot_dt)
    sync()
    solved_wall = perf_counter_ns()
    times = result.duration[:, None] * steps
    sample = solver.sample(times)
    torque = rnea.compute_inverse_dynamics(sample)
    sync()
    device_wall = perf_counter_ns()
    output = {**{k: getattr(sample, k) for k in COMMAND_FIELDS if k != "torque"},
              "torque": torque, "time": times, "timing_controls": result.timing_controls,
              "timing_status": result.status, "timing_success": result.success,
              "optimization_ok": result.optimization_ok, "geometry_position": result.joint_state.position,
              "geometry_progress": result.path_parameter, "duration": result.duration}
    packed = {k: v.clone().cpu().numpy().copy() for k, v in output.items()}
    sync()
    finished = perf_counter_ns()
    return packed, {"solve_wall_ms": (solved_wall - start_wall) / 1e6,
                    "sample_and_torque_wall_ms": (device_wall - solved_wall) / 1e6,
                    "finished_device_wall_ms": (device_wall - start_wall) / 1e6,
                    "host_array_wall_ms": (finished - start_wall) / 1e6,
                    "solve_graph_active": solver._executor._graph is not None,
                    "sample_graph_active": solver._sample_executor._graph is not None}


def run(args, meta, cases, models, native):
    torch, DeviceCfg, KinematicsParams, cfg_type = native
    from curobo._src.motion.motion_trajectory_timeopt import TrajectoryTimeOpt
    from curobo._src.robot.dynamics.dynamics import Dynamics
    from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
    from curobo._src.state.state_joint import JointState

    require(args.output.is_dir() and not any(args.output.iterdir()), "Use a fresh output directory")
    require(torch.cuda.device_count() == 1, "Use one visible CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_properties(device)
    require(gpu.name == GPU_NAME, f"Unexpected local GPU: {gpu.name}")
    setups = []
    record = {"phase": "setup", "rows": [], "setups": setups,
              "study": "Native CUDA Fast TimeOpt on exact fixed-path inputs",
              "timing_scope": "resident exact cubic, stock solve, 401 requests, native RNEA and host arrays",
              "profiles": PROFILES, "samples": 401, "warm_repeats": args.warm_repeats,
              "gpu": {"name": gpu.name, "capability": [gpu.major, gpu.minor],
                      "total_memory": gpu.total_memory, "cuda": torch.version.cuda},
              "host": platform.platform(), "torch": str(torch.__version__),
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "bundle_sha256": args.sha256, "runner_sha256": digest(Path(__file__)),
              "native_source_sha256": meta["stock_source_hashes"], "case_inputs": meta["cases"],
              "model_sha256": {name: meta["bundle_entry_sha256"][f"{name}-model.npz"] for name in models}}
    record_path = args.output / "record.json"
    dump(record_path, record, exclusive=True)
    workers = {}
    for name, batch in (("unloaded", 1), ("unloaded", 4), ("loaded", 1)):
        selected = [(row, shape) for row, shape in cases if row["model"] == name]
        groups = []
        for offset in range(0, len(selected), batch):
            group = selected[offset:offset + batch]
            host = [np.stack([shape[key] for _, shape in group]) for key in BOUNDARY]
            resident = [torch.from_numpy(value).to(device).contiguous() for value in host]
            require(all(same_bits(value.cpu().numpy(), arr)
                        for value, arr in zip(resident, host)), "Frozen FP32 input round-trip differs")
            start = JointState.from_position(resident[0], joint_names=meta["joint_names"].copy())
            groups.append(([row for row, _ in group], (resident[1], start, *resident[2:])))
        robot = robot_from_arrays(torch, DeviceCfg, KinematicsParams, models[name], meta["joint_names"], device)
        for label, cfg in profiles(robot, batch, cfg_type, meta["gravity"]).items():
            torch.cuda.synchronize()
            began = perf_counter_ns()
            solver = TrajectoryTimeOpt(cfg)
            rnea = Dynamics(DynamicsCfg(robot.kinematics_config, robot.device_cfg, list(cfg.gravity)))
            rnea.setup_batch_size(batch * 401)
            steps = torch.linspace(0, 1, 401, device=device, dtype=torch.float32)
            torch.cuda.synchronize()
            setups.append({"model": name, "batch": batch, "profile": label,
                           "construction_wall_ms": (perf_counter_ns() - began) / 1e6})
            workers[(name, batch, label)] = (solver, rnea, steps, groups)
    record["phase"] = "timing"
    dump(record_path, record)
    for count in range(args.warm_repeats + 1):
        keys = list(workers)
        for name, batch, label in (keys if count % 2 == 0 else keys[::-1]):
            solver, rnea, steps, groups = workers[(name, batch, label)]
            for index, (members, boundary) in enumerate(groups):
                output, times = call_native(torch, solver, rnea, boundary, steps)
                path = args.output / f"{name}-{batch}-{label}-{count}-{index}.npz"
                np.savez_compressed(path, **output)
                record["rows"].append({"repeat": count, "model": name, "batch": batch,
                                       "profile": label, "index": index, "cases": [row["name"] for row in members],
                                       "file": path.name, "file_sha256": digest(path), **times})
                print(f"{name} B{batch} {label} rep={count} slot={index}: "
                      f"{times['host_array_wall_ms']:.3f} ms", flush=True)
                dump(record_path, record)
    record["phase"] = "complete"
    dump(record_path, record)
    print(f"Native CUDA TimeOpt archives saved at {record_path}", flush=True)


def cpu_check(meta, cases, models, native):
    torch, DeviceCfg, KinematicsParams, cfg_type = native
    from curobo._src.robot.dynamics.dynamics import _collapse_fixed_bodies

    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "Preflight requires accelerator visibility disabled")
    for name, raw in models.items():
        values = robot_from_arrays(torch, DeviceCfg, KinematicsParams, raw, meta["joint_names"],
                                   torch.device("cpu"))
        for field in MODEL_FIELDS:
            require(same_bits(getattr(values.kinematics_config, field).numpy(), raw[field]),
                    f"Changed {name} model tensor {field}")
        reduced = _collapse_fixed_bodies(values.kinematics_config)
        require(reduced.num_links >= len(meta["joint_names"]), "Invalid reduced dynamics model")
        profiles(values, 1, cfg_type, meta["gravity"])
    print(f"Pinned tagged source, {len(cases)} exact frozen cubics and both raw dynamics models pass CPU preflight")


def issued_limits(packet, model, scale):
    minima = {}
    for field, origin in zip(("velocity", "acceleration", "jerk", "torque"), LIMIT_FIELDS[1:]):
        low, high = model[f"limits_{origin}"] * scale
        if field != "torque":
            high = np.minimum(-low, high)
            low = -high
        minima[field] = float(np.minimum(packet[field] - low, high - packet[field]).min())
    return minima


def unloaded_audit(legacy, named_fixture, packet, batch):
    portable = {f"controller_{key}": packet[key] for key in (*COMMAND_FIELDS, "time")}
    portable.update({key: packet[key] for key in ("timing_controls", "geometry_position",
                                                 "geometry_progress", "duration")})
    portable["numeric_ok"] = packet["optimization_ok"]
    name = named_fixture[1]["fixture"]
    return legacy.conformance([named_fixture], {batch: {name: portable}},
                              named_fixture[1]["joint_names"])[0]["cpu_by_batch_size"][str(batch)]


def audit(args, meta, cases, models):
    cpu_support(args.workspace)
    import torch
    import bench_timeopt_cpu_batch as legacy
    from affine import independent, payload, spline_from_retimmer_inputs

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(not torch.cuda.is_available(), "Audit must have all devices masked")
    legacy.source_snapshot()
    path = args.output / "record.json"
    raw = json.loads(path.read_bytes())
    known_runners = [digest(Path(__file__))]
    if not args.factorial:
        known_runners.append(ARCHIVED_TWO_ARM_RUNNER)
    require(raw["phase"] == "complete" and raw["bundle_sha256"] == args.sha256
            and raw["runner_sha256"] in known_runners
            and raw["profiles"] == {k: list(v) for k, v in PROFILES.items()}
            and raw["native_source_sha256"] == meta["stock_source_hashes"]
            and raw["gpu"]["name"] == GPU_NAME and raw["case_inputs"] == meta["cases"],
            "Incomplete or mismatched native CUDA record")
    require(raw["model_sha256"] == {kind: meta["bundle_entry_sha256"][f"{kind}-model.npz"]
                                   for kind in models}, "Raw CUDA model receipt differs")
    fixture_by_name = {item[1]["fixture"]: item for item in legacy.load_fixtures()}
    params = payload.fixture.with_mass(payload.fixture.official_models("motion_benchmaker")[0],
                                       3).kinematics_config
    expected_loaded = models["loaded"]
    require(all(same_bits(getattr(params, field).numpy(), expected_loaded[field])
                for field in MODEL_FIELDS), "Loaded CPU oracle and frozen hardware model disagree")
    oracle = payload.fixture.BatchedInverseDynamics(payload.fixture.NumPyInverseDynamics(params))
    reference = {row["name"]: (row, shape) for row, shape in cases}
    for name, (_, shape) in reference.items():
        if name not in fixture_by_name:
            continue
        _, baseline, _ = fixture_by_name[name]
        require(all(same_bits(shape[k], np.asarray(baseline[v], dtype=np.float32))
                    for k, v in zip(BOUNDARY, ("current_state", "selected_raw_controls",
                                              "terminal_state", "native_knot_dt_s"))),
                f"Independent source differs for {name}")
    keys = [(kind, batch, label) for kind, batch in (
        ("unloaded", 1), ("unloaded", 4), ("loaded", 1)) for label in PROFILES]
    order = []
    for count in range(raw["warm_repeats"] + 1):
        for kind, batch, label in (keys if count % 2 == 0 else keys[::-1]):
            names = [row["name"] for row, _ in cases if row["model"] == kind]
            for offset in range(0, len(names), batch):
                order.append((count, kind, batch, label, offset // batch, names[offset:offset + batch]))
    actual = [(x["repeat"], x["model"], x["batch"], x["profile"], x["index"], x["cases"])
              for x in raw["rows"]]
    require(actual == order, "A scheduled profile/repetition/case output is missing")
    unique = {}
    results = []
    for row in raw["rows"]:
        packet_path = args.output / row["file"]
        require(packet_path.resolve().parent == args.output.resolve()
                and digest(packet_path) == row["file_sha256"]
                and row["solve_graph_active"] is True and row["sample_graph_active"] is True,
                "Raw native graph receipt changed")
        data = npz_arrays(packet_path.read_bytes())
        for index, name in enumerate(row["cases"]):
            case, shape = reference[name]
            packet = {key: array if key == "geometry_progress" else array[index]
                      for key, array in data.items()}
            content = digest(b"".join(np.asarray(packet[k]).tobytes() for k in sorted(packet)))
            key = (name, row["profile"], row["batch"], content)
            if key not in unique:
                grade = {"status": "internal_rejected"}
                if bool(packet["timing_success"]) and all(np.isfinite(x).all() for x in packet.values()):
                    scale = PROFILES[row["profile"]][1]
                    if case["model"] == "loaded":
                        loaded_case = payload.input_case(case["slot"])
                        curve, spans = spline_from_retimmer_inputs(*(shape[k] for k in BOUNDARY[:3]))
                        bounds = tuple(expected_loaded[f"limits_{f}"] * scale for f in LIMIT_FIELDS[1:])
                        grade = independent("native_timeopt", packet, loaded_case, shape,
                                            curve, spans, oracle, bounds)
                    else:
                        grade = unloaded_audit(legacy, fixture_by_name[name], packet, row["batch"])
                        grade["status"] = "certified" if grade["passed"] else "proof_rejected"
                    margins = issued_limits(packet, models[case["model"]], scale)
                    grade["issued_planning_scale_margins"] = margins
                    grade["issued_shared_0p95_margins"] = issued_limits(packet, models[case["model"]], .95)
                    if min(margins.values()) < -1e-4:
                        grade["status"] = "proof_rejected"
                unique[key] = grade
            results.append({"case": name, "profile": row["profile"], "batch": row["batch"],
                            "repeat": row["repeat"], "packet_digest": content,
                            "native_status": int(packet["timing_status"]),
                            "native_success": bool(packet["timing_success"]), "grade": unique[key]})
    summary = []
    for kind, batch, label in keys:
        labels = {row["name"] for row, _ in cases if row["model"] == kind}
        calls = [row for row in raw["rows"] if (row["model"], row["batch"], row["profile"])
                 == (kind, batch, label)]
        states = [x for x in results if x["case"] in labels and (x["batch"], x["profile"])
                  == (batch, label)]
        warmed = [x for x in states if x["repeat"] > 0]
        sweeps = [sum(x["host_array_wall_ms"] for x in calls if x["repeat"] == n)
                  for n in range(1, raw["warm_repeats"] + 1)]
        summary.append({"model": kind, "batch": batch, "profile": label,
                        "scheduled_cases": len(labels), "warm_exports": len(warmed),
                        "warm_certified": sum(x["grade"]["status"] == "certified" for x in warmed),
                        "warm_sweep_host_median_ms": median(sweeps),
                        "first_call_host_ms": calls[0]["host_array_wall_ms"]})
    report = {"raw_sha256": digest(path), "bundle_sha256": args.sha256,
              "independent_cpu": "fixed cubic and 401 commands, independent dynamics and OBB model",
              "independent_unique_packets": len(unique), "summary": summary, "results": results}
    dump(args.output / "cpu-audit.json", report, exclusive=True)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "check", "run", "audit"))
    cli.add_argument("--workspace", type=Path, default=Path("<WORKSPACE_ROOT>"))
    cli.add_argument("--source", type=Path)
    cli.add_argument("--bundle", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--warm-repeats", type=int, choices=range(1, 9), default=4)
    cli.add_argument("--factorial", action="store_true",
                     help="Cross 511/1023 intervals with both .95/.945 planning scales")
    args = cli.parse_args()
    if args.factorial:
        global PROFILES
        PROFILES = FACTORIAL_PROFILES
    if args.mode != "run":
        mask_devices()
    if args.mode == "freeze":
        require(args.source and args.output, "Freeze requires source and output")
        freeze(args)
        return
    require(args.bundle and args.sha256, "Bundle and its SHA-256 are required")
    meta, cases, models = read_bundle(args.bundle, args.sha256)
    if args.mode == "audit":
        require(args.output and args.output.is_dir(), "Audit requires the scored raw output directory")
        audit(args, meta, cases, models)
        return
    require(args.source and args.source.is_dir(), "Stock public source is required")
    stock = stock_module(args.source.resolve(), meta)
    if args.mode == "check":
        cpu_check(meta, cases, models, stock)
    else:
        require(args.output is not None, "Run requires a fresh output directory")
        run(args, meta, cases, models, stock)


if __name__ == "__main__":
    main()
