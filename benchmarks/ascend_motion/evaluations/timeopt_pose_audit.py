"""Verify loaded-pose output masks, raw interpolation, and issued motion on CPU."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from timeopt_pose import FINGER_JOINTS, POSE_ID, PROFILES, WORKSPACE, read_pose_bundle
from timeopt_stock_cuda import (LIMIT_FIELDS, MODEL_FIELDS, cpu_support, digest, dump, mask_devices,
                                npz_arrays, require, same_bits)

DYNAMICS_FIELDS = ("position", "velocity", "acceleration", "jerk")
ARCHIVE_VALID = (
    "research/fast-payload-native/cuda-parity/runs/"
    "timer-native-native-graph-0-20261201T192618258Z"
)


def matrix(x, dof):
    require(x.ndim >= 2 and x.shape[-1] == dof and all(n == 1 for n in x.shape[:-2]),
            "Expected one selected active-joint trajectory")
    return x.reshape(-1, dof)


def scalar(a, label):
    require(a is not None and a.size == 1 and np.isfinite(a).all(), f"Invalid {label}")
    return float(a.reshape(-1)[0])


def issued_clock(packet, trim):
    count = trim["public_samples"]
    capacity = trim["raw_capacity"]
    clipped = trim["interpolation_count"]
    require(type(count) is int and type(capacity) is int and 2 <= count <= capacity,
            "Missing independent public/raw interpolation length")
    if clipped is None:
        require(count == capacity, "Public trim occurred without an interpolated count")
    else:
        require(clipped == [count], "Public source length differs from the released count")
        raw_count = packet["planner_interpolated_last_tstep"]
        require(raw_count.dtype.kind in ("i", "u") and raw_count.size == 1
                and raw_count.reshape(-1).tolist() == clipped, "Saved native interpolation count differs")
    width = packet["raw_interpolated_position"].shape[-1]
    require(width in (7, 9), "Unexpected public-state width")
    for field in DYNAMICS_FIELDS:
        raw = matrix(packet[f"raw_interpolated_{field}"], width)
        issued = matrix(packet[f"public_interpolated_{field}"], width)
        require(raw.shape[0] == capacity and issued.shape[0] == count
                and same_bits(raw[:count], issued), f"Public trajectory does not match a raw prefix: {field}")
    dt = packet["public_interpolated_dt"]
    require(same_bits(dt, packet["raw_interpolated_dt"]), "Trimming changes the native dt")
    proposed = scalar(dt, "raw issued dt")
    require(proposed > 0, "Public interpolation needs positive dt")
    return np.arange(count, dtype=dt.dtype) * dt.reshape(-1)[0], {
        "raw_capacity": capacity, "issued_samples": count, "trailing_buffer_samples": capacity - count,
        "public_uniform_dt_s": proposed, "public_last_sample_s": (count - 1) * proposed,
    }


def cpu_context(model, case):
    mask_devices()
    cpu_support(WORKSPACE)
    import torch
    from affine import independent, payload, spline_from_retimmer_inputs
    from franka_audit_adaptive import certify_adaptive
    from franka_cases import Franka, scene_arrays
    from probe_timeopt_box_cpu import independent_dynamic_validation

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(not torch.cuda.is_available(), "Mask all devices for independent loaded-pose audit")
    params = payload.fixture.with_mass(payload.fixture.official_models("motion_benchmaker")[0],
                                       3).kinematics_config
    require(all(same_bits(getattr(params, key).numpy(), model[key]) for key in MODEL_FIELDS)
            and all(same_bits(getattr(params.joint_limits, key).numpy(), model[f"limits_{key}"])
                    for key in LIMIT_FIELDS), "Independent CPU torque oracle differs from request model")
    oracle = payload.fixture.BatchedInverseDynamics(payload.fixture.NumPyInverseDynamics(params))
    world = Franka(payload.fixture.REPO, finger_position=case["finger_position"])
    scene = scene_arrays(case)
    return SimpleNamespace(oracle=oracle, world=world, scene=scene, certify_adaptive=certify_adaptive,
                           independent=independent, spline=spline_from_retimmer_inputs,
                           dense=independent_dynamic_validation)


def issue_bounds(ctrl, model, scale):
    margins = {}
    for field, source in zip((*DYNAMICS_FIELDS, "torque"), LIMIT_FIELDS):
        lo, hi = model[f"limits_{source}"]
        if field != "position":
            lo, hi = np.maximum(lo, lo * scale), np.minimum(hi, hi * scale)
        margins[field] = float(np.minimum(ctrl[field] - lo, hi - ctrl[field]).min())
    return margins


def cpu_issued_track(ctrl, case, model, context):
    if not all(np.isfinite(ctrl[key]).all() for key in DYNAMICS_FIELDS):
        return {"status": "nonfinite_public_commands"}
    torque = context.oracle.evaluate(ctrl["position"], ctrl["velocity"], ctrl["acceleration"])
    proof = context.certify_adaptive(context.world, ctrl["position"], context.scene, case["target"])
    margins = issue_bounds({**ctrl, "torque": torque}, model, .95)
    return {"status": "certified" if proof["certified"] and min(margins.values()) >= -1e-4
            else "independent_rejection", "geometry": proof, "common_limit_min_margin": margins,
            "torque_computation": "independent NumPy RNEA from returned position, velocity and acceleration"}


def timed_audit(ctrl, shape, timing_controls, case, model, context, scale):
    if not all(np.isfinite(v).all() for v in ctrl.values()):
        return {"status": "nonfinite"}
    compiled = {**ctrl, "timing_controls": timing_controls}
    curve, spans = context.spline(*(shape[key] for key in ("start", "controls", "goal")))
    pairs = [tuple(model[f"limits_{k}"] * scale) for k in LIMIT_FIELDS[1:]]
    grade = context.independent("native_timeopt", compiled, case, shape, curve, spans, context.oracle, pairs)
    if "dynamics_dense_valid" not in grade:
        return grade
    symmetric = [np.minimum(-lo, hi) for lo, hi in pairs[:3]]
    dense = context.dense(curve, spans, timing_controls, context.oracle, (*symmetric, *pairs[3]))
    margins = issue_bounds(compiled, model, scale)
    grade["dense_dynamics"] = dense
    grade["issued_bounds_min_margin"] = margins
    grade["scale"] = scale
    if not dense["valid"] or min(margins.values()) < -1e-4:
        grade["status"] = "proof_rejected"
    return grade


def active_track(packet, tag, returned, active):
    require(returned in (active, active + FINGER_JOINTS),
            "The returned joint order differs from the nominal Panda")
    states = {k: matrix(packet[f"{tag}_{k}"], len(returned)) for k in DYNAMICS_FIELDS}
    if len(returned) == 9:
        require(np.allclose(states["position"][:, 7:], .04, rtol=0, atol=1e-6)
                and all(np.count_nonzero(states[k][:, 7:]) == 0 for k in DYNAMICS_FIELDS[1:]),
                "A native output changed the nominal finger positions or their derivatives")
    return {k: value[:, :7].copy() for k, value in states.items()}


def check_selected_cubic(packet, pose, names, state_names):
    require(packet["planner_success"].size == 1 and bool(packet["planner_success"].reshape(-1)[0]),
            "Audited cubic requires native success")
    selected = {key: packet[f"selected_{key}"] for key in ("start", "controls", "goal", "knot_dt")}
    current = active_track(packet, "js_solution", state_names, names)["position"]
    require(same_bits(selected["start"], pose[0])
            and same_bits(selected["goal"], current[-1])
            and same_bits(selected["controls"], packet["planner_solution"].reshape(16, 7))
            and same_bits(selected["controls"], packet["js_solution_knot"].reshape(16, 7))
            and same_bits(selected["knot_dt"], packet["js_solution_knot_dt"].reshape(()))
            and scalar(selected["knot_dt"], "native selected knot_dt") > 0,
            "Retime was not bound to the actual selected static cubic")
    return selected


def check_selected_stock(packet, row, native_count):
    duration = packet["selected_duration"]
    require(same_bits(duration, packet["planner_timeopt_duration"].reshape(-1)),
            "Selected integrated timer duration changed")
    for attempt, i in row["stock_selected_observation"]:
        key = f"stock_attempt_{attempt}_"
        valid = packet[key + "valid"]
        require(bool(valid[i]) and packet[key + "counts"][i] == native_count
                and same_bits(duration, packet[key + "duration"][i:i + 1])
                and same_bits(packet["selected_controls"], packet[key + "controls"][i])
                and same_bits(packet["selected_goal"], packet[key + "goal"][i])
                and same_bits(packet["selected_timing_controls"], packet[key + "timing_controls"][i]),
                "Public clipped stream differs from retained integrated timer")


def review_packet(packet, row, record, recipe, model, pose, context):
    result = {"repeat": row["repeat"], "planner_stage": row["stage"],
              "native_success": row["native_success"], "certified": False}
    if not row.get("native_interpolation", {}).get("public_samples"):
        return {**result, "audit_stage": "missing_public_command"}
    native_time, clipping = issued_clock(packet, row["native_interpolation"])
    case = recipe["case"]
    names = recipe["joint_names"]
    states = row["native_interpolation"]["states"]
    returned = states["public_interpolated"]["joint_names"]
    require(states["raw_interpolated"]["joint_names"] == returned, "Public and raw joint order differs")
    issued = active_track(packet, "public_interpolated", returned, names)
    result["native_interpolation"] = clipping
    result["native_command"] = cpu_issued_track(issued, case, model, context)
    if row["stage"] != "needs_cpu_audit":
        return {**result, "audit_stage": row["stage"]}
    shape = check_selected_cubic(packet, pose, names, states["js_solution"]["joint_names"])
    duration = scalar(packet["selected_duration"], "selected model motion duration")
    if record["profile"] == "stock":
        require(abs(float(native_time[-1]) - duration) <= 5e-6 and any(row["stock_selected_observation"]),
                "Public native sampling end does not match the tagged TimeOpt clock")
        check_selected_stock(packet, row, len(native_time))
        torque = context.oracle.evaluate(issued["position"], issued["velocity"], issued["acceleration"])
        cmd = {**issued, "time": native_time, "torque": torque}
        torque_origin = "independent NumPy inverse dynamics of public native samples"
    else:
        require(bool(packet["timing_success"][0]), "The research retimer failed")
        cmd = {key: matrix(packet[f"study_controller_{key}"], 7) for key in DYNAMICS_FIELDS}
        cmd.update(time=packet["study_controller_time"], torque=packet["study_controller_torque"])
        require(cmd["time"].shape == (401,) and abs(float(cmd["time"][-1]) - duration) <= 5e-6,
                "The study must return all 401 exact clock samples")
        torque_origin = "same accelerator inverse-dynamics raw readback, checked against CPU"
    result["timed_controller"] = timed_audit(cmd, shape, packet["selected_timing_controls"],
                                             case, model, context, .95)
    if record["profile"] == "study":
        result["study_0p945_sensitivity"] = timed_audit(
            cmd, shape, packet["selected_timing_controls"], case, model, context, .945)
    result.update(audit_stage="complete", modeled_travel_s=duration,
                  timed_controller_samples=len(cmd["time"]), timed_controller_torque_origin=torque_origin,
                  certified=result["timed_controller"]["status"] == "certified")
    return result


def evaluate(run, bundle, sha, output):
    recipe, model, pose = read_pose_bundle(bundle, sha)
    raw = run / "record.json"
    record = json.loads(raw.read_bytes())
    require(record["pose_id"] == POSE_ID and record["bundle_sha256"] == sha
            and record["pose_input_sha256"] == pose[-1] and record["model_sha256"] == recipe["model_sha256"]
            and record["settings"] == PROFILES[record["profile"]], "Pose result binding differs")
    audit = {"source_sha256": digest(raw), "released_scope": record["phase"], "rows": []}
    if record["phase"] == "unsupported_release_profile":
        dump(output, {**audit, "reason": record["reason"]}, exclusive=True)
        return
    context = cpu_context(model, recipe["case"])
    for row in record["rows"]:
        if "packet" not in row:
            audit["rows"].append({"repeat": row["repeat"], "planner_stage": row["stage"],
                                  "certified": False})
            continue
        path = run / row["packet"]
        require(path.resolve().parent == run.resolve() and digest(path) == row["packet_sha256"],
                "Loaded pose archive differs")
        try:
            grade = review_packet(npz_arrays(path.read_bytes()), row, record, recipe, model, pose, context)
        except (KeyError, ValueError) as error:
            grade = {"repeat": row["repeat"], "planner_stage": row["stage"], "certified": False,
                     "audit_stage": "unavailable_or_unsupported_readback", "reason": str(error)}
        audit["rows"].append(grade)
    dump(output, audit, exclusive=True)


def archival_preflight(bundle, sha, output):
    recipe, model, _ = read_pose_bundle(bundle, sha)
    context = cpu_context(model, recipe["case"])
    root = WORKSPACE / ARCHIVE_VALID
    archived = json.loads((root / "record.json").read_bytes())
    receipts = []
    for r in archived["outcomes"][:2]:
        packet_path = root / r["file"]
        require(digest(packet_path) == r["sha256"], "Archived actual CUDA sample changed")
        x = npz_arrays(packet_path.read_bytes())
        ctrl = {key: x[key] for key in (*DYNAMICS_FIELDS, "torque", "time")}
        shape = {key: x[key] for key in ("start", "controls", "goal")}
        grade = timed_audit(ctrl, shape, x["timing_controls"], recipe["case"], model, context, .945)
        receipts.append({"repeat": r["repeat"], "raw_packet_sha256": r["sha256"], "audit": grade})
    require([item["audit"]["status"] for item in receipts] == ["certified", "proof_rejected"],
            "Independent audit must preserve the known official first/warm distinctions")
    dump(output, {"scope": "archived tagged timer outputs; no new pose plan executed", "rows": receipts},
         exclusive=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--bundle-sha256", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.run:
        evaluate(args.run, args.bundle, args.bundle_sha256, args.output)
    else:
        archival_preflight(args.bundle, args.bundle_sha256, args.output)
    print(f"Masked CPU loaded-pose audit saved at {args.output}")


if __name__ == "__main__":
    main()
