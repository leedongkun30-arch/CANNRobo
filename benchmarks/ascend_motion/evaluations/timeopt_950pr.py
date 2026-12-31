"""Execute the frozen Fast TimeOpt 2x2 with the canonical Torch lowering."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from timeopt_stock_cuda import (BOUNDARY, COMMAND_FIELDS, COMMIT, FACTORIAL_PROFILES, LIMIT_FIELDS,
                                MODEL_FIELDS, digest, dump, mask_devices, npz_arrays, read_bundle,
                                require, robot_from_arrays, same_bits)

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = Path("<WORKSPACE_ROOT>")
CHECKOUT = PROJECT / "data/curobo-v0.9.0-timeopt-study"
SOURCE_TREE = "d2673849895baa92dd24fef846c660993b3a2df4"
BUNDLE_SHA = "0bb79c631c30876d76049c4d377c89448fbc7ef56bcce96d4eefe3e771d8fe0e"
GRAPH_HELPER = "research/fast-payload-native/retime-graph/retained_constants.py"
GRAPH_HELPER_SHA = "6d3346d705d001615de295c9b4abd103c5c29ec31511e4dea14f11b7944f9c44"
COHORTS = {"unloaded-1": ("unloaded", 1), "unloaded-4": ("unloaded", 4), "loaded-1": ("loaded", 1)}
MAX_GRAPH_ALLOCATED_GROWTH = 768 * 1024 * 1024


def now():
    return datetime.now(timezone.utc).isoformat()


def elapsed_ms(began):
    return (perf_counter_ns() - began) / 1e6


def configure(checkout, backend):
    git = ["git", "-C", str(checkout)]
    receipt = {"commit": COMMIT, "tree": SOURCE_TREE}
    require(subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == COMMIT
            and subprocess.check_output(git + ["write-tree"], text=True).strip() == SOURCE_TREE
            and subprocess.run(git + ["diff", "--quiet", "--"]).returncode == 0,
            "The reconstructed source checkout differs from the locked TimeOpt tree")
    sys.path[:0] = [str(checkout), str(WORKSPACE / "research/native/deps")]
    import torch
    import curobo

    require(Path(curobo.__file__).resolve().parent == checkout / "curobo",
            "The evaluator imported another cuRobo checkout")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    info = {"backend": backend, "source": receipt, "torch_version": str(torch.__version__),
            "runner_sha256": digest(Path(__file__)),
            "shared_helpers_sha256": digest(Path(__file__).with_name("timeopt_stock_cuda.py"))}
    if backend == "cpu":
        require(not torch.cuda.is_available(), "The CPU arm must be accelerator-masked")
        return torch, torch.device("cpu"), lambda: None, info
    import torch_npu

    physical = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    require(physical in tuple(map(str, range(8)))
            and os.environ.get("ASCEND_VISIBLE_DEVICES") == physical
            and os.environ.get("TIMEOPT_LEASED_950PR") == physical
            and Path("/proc/self/fd/9").resolve() == WORKSPACE / "run/npu.lock",
            "The worker must inherit the canonical one-card idle lease")
    require(torch.npu.device_count() == 1, "The worker must see one device")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    name = torch.npu.get_device_name(device)
    require("950PR" in name.upper(), "Expected a physical 950PR")
    sync = lambda: torch.npu.synchronize(device)
    info.update(device_name=name, physical_card=int(physical), torch_npu_version=torch_npu.__version__,
                cann_include=os.environ.get("ASCEND_HOME_PATH"))
    return torch, device, sync, info


def model_on_device(torch, device, raw, names):
    from curobo._src.robot.types.kinematics_params import KinematicsParams
    from curobo._src.types.device_cfg import DeviceCfg

    robot = robot_from_arrays(torch, DeviceCfg, KinematicsParams, raw, names, device)
    params = robot.kinematics_config
    for name in MODEL_FIELDS:
        require(same_bits(getattr(params, name).cpu().numpy(), raw[name]),
                f"Model tensor device round trip differs: {name}")
    for name in LIMIT_FIELDS:
        require(same_bits(getattr(params.joint_limits, name).cpu().numpy(), raw[f"limits_{name}"]),
                f"Model limit device round trip differs: {name}")
    return robot


def prove_payload(models):
    unloaded, loaded = (models[k] for k in ("unloaded", "loaded"))
    masses = unloaded["link_masses_com"].copy()
    require(masses.shape == (13, 4) and loaded["link_map"][12] == 9
            and loaded["joint_map_type"][12] == -1
            and np.array_equal(loaded["fixed_transforms"][12], np.eye(3, 4))
            and loaded["link_masses_com"][12, 3] == np.float32(3.0),
            "The 3 kg load is not the frozen fixed attached_object")
    masses[12, 3] = 3.0
    require(loaded.keys() == unloaded.keys() and same_bits(masses, loaded["link_masses_com"])
            and all(same_bits(unloaded[key], loaded[key]) for key in loaded if key != "link_masses_com"),
            "The loaded model changes fields other than the frozen payload mass")


def prepare_groups(torch, device, inputs, batch, names):
    from curobo._src.state.state_joint import JointState

    groups = []
    for index in range(0, len(inputs), batch):
        group = inputs[index:index + batch]
        host = tuple(np.stack([shape[key] for _, shape in group]) for key in BOUNDARY)
        device_inputs = tuple(torch.from_numpy(value).to(device).contiguous() for value in host)
        require(all(same_bits(value.cpu().numpy(), expected)
                    for value, expected in zip(device_inputs, host)), "Frozen input round trip differs")
        groups.append(([row for row, _ in group], device_inputs))
    staged = tuple(v.clone() for v in groups[0][1])
    start = JointState.from_position(staged[0], joint_names=list(names))
    return groups, staged, (staged[1], start, *staged[2:])


def stage(staged, values):
    for target, value in zip(staged, values):
        target.copy_(value)


def retime(solver, boundary, steps):
    result = solver.timeopt(*boundary)
    return result, result.duration[:, None] * steps


def sample(solver, rnea, result, times):
    js = solver.sample(times)
    torque = rnea(js.position, js.velocity, js.acceleration)
    return {**{key: getattr(js, key) for key in COMMAND_FIELDS if key != "torque"},
            "torque": torque, "time": times, "timing_controls": result.timing_controls,
            "timing_status": result.status, "timing_success": result.success,
            "optimization_ok": result.optimization_ok, "geometry_position": result.joint_state.position,
            "geometry_progress": result.path_parameter, "duration": result.duration}


def readback(packet):
    return {key: tensor.clone().cpu().numpy().copy() for key, tensor in packet.items()}


def measured_eager(solver, rnea, boundary, steps, sync, began):
    result, times = retime(solver, boundary, steps)
    sync()
    done_solve = elapsed_ms(began)
    output = sample(solver, rnea, result, times)
    sync()
    done_device = elapsed_ms(began)
    host = readback(output)
    sync()
    return host, {"solve_wall_ms": done_solve,
                  "sample_and_torque_wall_ms": done_device - done_solve,
                  "finished_device_wall_ms": done_device, "host_array_wall_ms": elapsed_ms(began)}


def graph_hook():
    path = WORKSPACE / GRAPH_HELPER
    require(digest(path) == GRAPH_HELPER_SHA, "Retained capture constants implementation changed")
    spec = importlib.util.spec_from_file_location("pinned_timeopt_capture_constants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.preallocate_capture_constants


def capture(torch, device, solver, rnea, boundary, steps, sync):
    require(all(hasattr(torch.npu, name) for name in ("NPUGraph", "graph", "Stream", "memory_allocated")),
            "NPUGraph API is unavailable on this torch_npu")
    current = torch.npu.current_stream(device)
    stream = torch.npu.Stream(device=device)
    stream.wait_stream(current)
    with torch.npu.stream(stream):
        sample(solver, rnea, *retime(solver, boundary, steps))
    current.wait_stream(stream)
    sync()
    preallocated = graph_hook()
    before = torch.npu.memory_allocated(device)
    began = perf_counter_ns()
    graph = torch.npu.NPUGraph()
    with preallocated(device) as constants:
        sync()
        with torch.npu.graph(graph, stream=stream):
            packet = sample(solver, rnea, *retime(solver, boundary, steps))
    sync()
    elapsed = elapsed_ms(began)
    growth = torch.npu.memory_allocated(device) - before
    require(growth <= MAX_GRAPH_ALLOCATED_GROWTH, "Configured graph allocation budget exceeded")
    return graph, packet, constants, stream, {"single_capture_ms": elapsed,
                                              "capture_allocated_growth_bytes": growth}


def graph_compare(directory, record, expected):
    require(record["phase"] == "complete" and record["arm"] == "eager"
            and record["platform"]["backend"] == "npu"
            and record["bundle_sha256"] == BUNDLE_SHA and record["profile_matrix"] == expected,
            "Graph requires a completed matched NPU eager receipt")
    archive = {}
    for row in record["rows"]:
        key = (row["cohort"], row["profile"], row["repeat"], row["index"])
        path = directory / row["file"]
        require(key not in archive and path.resolve().parent == directory.resolve()
                and digest(path) == row["file_sha256"], "Changed eager selection or packet")
        archive[key] = row
    return archive


def check_graph_output(packet, directory, expectation):
    eager = npz_arrays((directory / expectation["file"]).read_bytes())
    return (packet.keys() == eager.keys()
            and all(same_bits(packet[field], eager[field]) for field in packet))


def torque_preflight(torch, device, robots, cases, gravity):
    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward
    from curobo.tests._src.robot.dynamics.rnea_numpy_reference import rnea

    positions = np.stack([shape["start"] for _, shape in cases])
    state = torch.from_numpy(positions).to(device)
    velocity, acceleration = state.sin() * .13, state.cos() * .24
    zero = torch.zeros_like(state)
    result = {}
    gravity_delta = {}
    for kind, robot in robots.items():
        model = robot.kinematics_config
        dynamics = TorchRneaForward(model, device, tuple(gravity))
        predicted = dynamics(state, velocity, acceleration).cpu().numpy()
        geometry = {name: getattr(model, name).cpu().numpy() for name in MODEL_FIELDS}
        geometry["joint_offset_map"] = geometry["joint_offset_map"].reshape(-1, 2)
        expected = np.stack([rnea(q, qd, qdd, **geometry)[0]
                             for q, qd, qdd in zip(positions, velocity.cpu().numpy(),
                                                   acceleration.cpu().numpy())])
        require(np.allclose(predicted, expected, atol=5e-5, rtol=1e-5),
                "Public reference NumPy RNEA does not match the frozen model")
        gravity_delta[kind] = dynamics(state, zero, zero).cpu().numpy()
        result[kind] = {"max_abs_torque_error_nm": float(np.max(np.abs(predicted - expected))),
                        "link_count": model.num_links, "reduced_joint_order": model.joint_names}
    effect = float(np.max(np.abs(gravity_delta["loaded"] - gravity_delta["unloaded"])))
    require(effect > 1, "The payload fixture does not materially change gravity torque")
    return {"forward_rnea": result, "gravity_torque_payload_effect_max_nm": effect}


def run(args, meta, cases, models, torch, device, sync, info):
    from curobo._src.motion.motion_torch_trajectory_timeopt import TorchTrajectoryTimeOpt
    from curobo._src.motion.motion_trajectory_timeopt_cfg import TrajectoryTimeOptCfg
    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward

    profiles = {k: list(v) for k, v in FACTORIAL_PROFILES.items()}
    require(args.output.is_dir() and not any(args.output.iterdir()), "Use a fresh scored directory")
    selected_cohorts = (args.cohort,) if args.cohort else tuple(COHORTS)
    selected_profiles = (args.profile,) if args.profile else tuple(profiles)
    record = {"phase": "checking", "created_utc": now(), "arm": args.arm,
              "platform": info, "bundle_sha256": BUNDLE_SHA, "profile_matrix": profiles,
              "selected_cohorts": selected_cohorts, "selected_profiles": selected_profiles,
              "case_inputs": meta["cases"], "model_sha256": {
                  k: meta["bundle_entry_sha256"][f"{k}-model.npz"] for k in models
              }, "solver": "TorchTrajectoryTimeOpt/TorchRneaForward/explicit banded",
              "scope": "resident exact fixed cubic; 401 sample commands; full-grid and status readback",
              "sample_count": 401, "warm_repeats": args.warm_repeats,
              "setups": [], "rows": []}
    record_path = args.output / "record.json"
    dump(record_path, record, exclusive=True)
    if args.arm == "graph":
        eager_record_path = args.eager_evidence / "record.json"
        eager_record = json.loads(eager_record_path.read_bytes())
        expected = graph_compare(args.eager_evidence, eager_record, profiles)
        require(eager_record["model_sha256"] == record["model_sha256"]
                and eager_record["case_inputs"] == record["case_inputs"]
                and all(eager_record["platform"][key] == info[key] for key in (
                    "source", "torch_version", "torch_npu_version", "device_name")),
                "Eager and graph model, source, runtime or path differ")
        record["eager_compare_sha256"] = digest(eager_record_path)
        record["graph_helper_sha256"] = GRAPH_HELPER_SHA
    prove_payload(models)
    robots = {kind: model_on_device(torch, device, data, meta["joint_names"])
              for kind, data in models.items()}
    if args.backend == "cpu":
        record["payload_preflight"] = torque_preflight(torch, device, robots, cases, meta["gravity"])
    record["phase"] = "timing"
    dump(record_path, record)
    for cohort in selected_cohorts:
        kind, batch = COHORTS[cohort]
        group_cases = [(row, shape) for row, shape in cases if row["model"] == kind]
        groups, staged, boundary = prepare_groups(torch, device, group_cases, batch, meta["joint_names"])
        for label in selected_profiles:
            intervals, scale = profiles[label]
            sync()
            started = perf_counter_ns()
            cfg = TrajectoryTimeOptCfg(robot=robots[kind], gravity=tuple(meta["gravity"]),
                                       batch_size=batch, num_intervals=intervals,
                                       limit_scale=scale, jerk_limit_scale=scale, use_cuda_graph=False)
            rnea = TorchRneaForward(robots[kind].kinematics_config, device, cfg.gravity)
            solver = TorchTrajectoryTimeOpt(cfg, rnea, use_banded_factor=True)
            steps = torch.linspace(0, 1, record["sample_count"], dtype=torch.float32, device=device)
            sync()
            setup = {"cohort": cohort, "profile": label, "construction_wall_ms": elapsed_ms(started)}
            retained = None
            if args.arm == "graph":
                stage(staged, groups[0][1])
                sync()
                retained = capture(torch, device, solver, rnea, boundary, steps, sync)
                setup.update(retained[-1])
            record["setups"].append(setup)
            dump(record_path, record)
            baseline = {}
            for repeat in range(args.warm_repeats + 1):
                for index, (metadata, values) in enumerate(groups):
                    sync()
                    began = perf_counter_ns()
                    stage(staged, values)
                    if args.arm == "eager":
                        result, clocks = measured_eager(solver, rnea, boundary, steps, sync, began)
                    else:
                        graph, packet, constants, stream, graph_metadata = retained
                        graph.replay()
                        sync()
                        wall = elapsed_ms(began)
                        result = readback(packet)
                        sync()
                        clocks = {"finished_device_wall_ms": wall, "host_array_wall_ms": elapsed_ms(began)}
                    stamp = digest(b"".join(result[key].tobytes() for key in sorted(result)))
                    baseline.setdefault(index, stamp)
                    packet = args.output / f"{cohort}-{label}-{repeat}-{index}.npz"
                    np.savez_compressed(packet, **result)
                    row = {"cohort": cohort, "model": kind, "batch": batch, "profile": label,
                           "repeat": repeat, "index": index,
                           "cases": [item["name"] for item in metadata],
                           "file": packet.name, "file_sha256": digest(packet), "stable_vs_first":
                               baseline[index] == stamp, **clocks}
                    if args.arm == "graph":
                        reference = expected.get((cohort, label, repeat, index))
                        require(reference is not None and reference["cases"] == row["cases"]
                                and reference["stable_vs_first"], "Missing stable exact eager reference")
                        row["exact_eager_arrays"] = check_graph_output(result, args.eager_evidence, reference)
                    record["rows"].append(row)
                    dump(record_path, record)
                    if args.arm == "graph":
                        require(row["exact_eager_arrays"], "Graph outputs differ from recorded eager arrays")
                print(f"{args.arm} {cohort} {label} rep={repeat}: "
                      f"{sum(x['host_array_wall_ms'] for x in record['rows'] if x['cohort'] == cohort and x['profile'] == label and x['repeat'] == repeat):.3f} ms",
                      flush=True)
            if retained is not None:
                del retained, graph, constants, stream, graph_metadata
                gc.collect()
            del solver, rnea
    record["phase"] = "complete"
    record["finished_utc"] = now()
    dump(record_path, record)
    print(f"TimeOpt output receipt: {record_path}", flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=("cpu", "npu"), required=True)
    cli.add_argument("--arm", choices=("eager", "graph"), default="eager")
    cli.add_argument("--checkout", type=Path, default=CHECKOUT)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cohort", choices=COHORTS)
    cli.add_argument("--profile", choices=FACTORIAL_PROFILES)
    cli.add_argument("--warm-repeats", type=int, choices=range(5), default=4)
    cli.add_argument("--eager-evidence", type=Path)
    args = cli.parse_args()
    if args.backend == "cpu":
        mask_devices()
    if args.arm == "graph":
        require(args.backend == "npu" and args.eager_evidence is not None
                and args.cohort is not None and args.profile is not None,
                "Graph requires one NPU context and the earlier exact eager reference")
    meta, cases, models = read_bundle(args.bundle, BUNDLE_SHA)
    intermediates = configure(args.checkout.resolve(strict=True), args.backend)
    run(args, meta, cases, models, *intermediates)


if __name__ == "__main__":
    main()
