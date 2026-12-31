"""One portable independent verifier for loaded native and hybrid controller packets."""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.interpolate import BSpline


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cubic_boundary(source):
    controls, start, goal = (source[key] for key in ("controls", "start", "goal"))
    require(controls.shape == (16, 7) and start.shape == goal.shape == (7,),
            "Invalid fixed-path command binding")
    points = np.concatenate((np.repeat(start[None], 4, 0), controls[:-1], np.repeat(goal[None], 3, 0)))
    spans = len(controls) + 3
    spline = BSpline((np.arange(spans + 7) - 3) / spans, points.astype(np.float64), 3)
    return spline, spans


def time_basis(coeff):
    count = len(coeff)
    require(count == 32 and np.isfinite(coeff).all(), "Wrong static TimeOpt clock controls")
    return BSpline(np.r_[np.zeros(3), np.linspace(0, 1, count - 2), np.ones(3)], np.eye(count), 3)


def invert_time(basis, coeff, times):
    nodes, weights = np.polynomial.legendre.leggauss(8)
    nodes, weights = 0.5 * (nodes + 1), 0.5 * weights

    def elapsed(left, right):
        width = right - left
        progress = left[:, None] + width[:, None] * nodes
        squared_speed = basis(progress) @ coeff
        require(np.all(squared_speed > 0), "The integrated clock has nonpositive square speed")
        return width * ((squared_speed ** -0.5) @ weights)

    grid = np.linspace(0, 1, 1024)
    clock = np.r_[0, np.cumsum(elapsed(grid[:-1], grid[1:]))]
    target = times.astype(np.float64).clip(0, clock[-1])
    index = np.searchsorted(clock, target, side="right").clip(1, 1023) - 1
    left, right = grid[index], grid[index+1]
    phase = np.interp(target, clock, grid)
    for _ in range(5):
        error = clock[index] + elapsed(left, phase) - target
        phase = (phase - error * np.sqrt(basis(phase) @ coeff)).clip(left, right)
    return phase, abs(float(times[-1]) - clock[-1])


class Proof:
    def __init__(self, root, manifest_sha256, model_checkout, raw_models, transport):
        receipt = root / "proof-manifest.json"
        require(sha256(receipt.read_bytes()).hexdigest() == manifest_sha256, "Wrong portable proof manifest")
        hashes = json.loads(receipt.read_bytes())["files_sha256"]
        for name, expected in hashes.items():
            require(sha256((root / name).read_bytes()).hexdigest() == expected, f"Proof source differs: {name}")
        sys.path.insert(0, str(root))
        from franka_cases import Franka, scene_arrays
        from franka_audit_adaptive import certify_adaptive

        for name in ("franka_cases", "franka_audit", "franka_audit_adaptive"):
            have = Path(sys.modules[name].__file__)
            require(sha256(have.read_bytes()).hexdigest() == hashes[name + ".py"], "Canonical geometry import differs")
        cubic = load_file("hybrid_portable_native_curve_certificate", root / "native_curve_certificate.py")
        dynamics = load_file("hybrid_portable_rnea", root / "batched_numpy_inverse_dynamics.py")
        self.certify_spline = cubic
        self.certify_polyline = certify_adaptive
        self.scene_arrays = scene_arrays
        self.compiled = None
        if transport == "compiled":
            self.compiled = load_file("hybrid_portable_compiled_geometry", root / "compiled_geometry.py").CompiledGeometry
        self.robot = {dataset: Franka(model_checkout, finger_position=width)
                      for dataset, width in (("motion_benchmaker", .04), ("mpinets", .025))}
        self.models = raw_models
        self.dynamics = {}
        for dataset, raw in raw_models.items():
            args = {name: raw[name] for name in (
                "fixed_transforms", "link_map", "joint_map", "joint_map_type",
                "joint_offset_map", "link_masses_com", "link_inertias",
            )}
            args["joint_offset_map"] = args["joint_offset_map"].reshape(-1, 2)
            self.dynamics[dataset] = dynamics.BatchedInverseDynamics(SimpleNamespace(arguments=args))
        self.transport = transport

    def geometry(self, robot, spline, spans, positions, case):
        grown = {**case, "boxes": [{**box, "dims": [x + .006 for x in box["dims"]]} for box in case["boxes"]]}
        results = {}
        for name, task in (("nominal", case), ("grown", grown)):
            world = self.scene_arrays(task)
            if self.compiled is None:
                cubic = self.certify_spline.certify_spline(spline, spans, robot, world, case["target"])
                polyline_ok = self.certify_polyline(robot, positions, world, case["target"])["certified"]
            else:
                with self.compiled(robot, world) as compiled:
                    current = compiled.direct(positions, mode="cone")
                    position_error, angle = robot.errors(positions[-1], case["target"])
                    within = bool(np.all(positions >= robot.lower) and np.all(positions <= robot.upper))
                    polyline_ok = current["certified"] and position_error <= .005 and angle <= .05 and within
                    with patch.object(self.certify_spline, "_clearances",
                                      lambda _robot, values, _scene: compiled.clearances(values)):
                        cubic = self.certify_spline.certify_spline(spline, spans, robot, world, case["target"])
            results[name] = {"cubic": bool(cubic["certified"]), "issued": bool(polyline_ok)}
        return results

    def check(self, packet, source, case):
        if not bool(packet.get("timing_success", True)):
            return {"status": "retimer_rejected", "passes_0p95": False, "passes_0p945": False}
        q, dq, ddq, jerk = (np.asarray(packet[key]) for key in ("position", "velocity", "acceleration", "jerk"))
        time, coeff = (np.asarray(packet[key]) for key in ("time", "timing_controls"))
        if not all(x.shape == q.shape and x.ndim == 2 and x.shape[1] == 7 and np.isfinite(x).all()
                   for x in (q, dq, ddq, jerk)) or len(q) < 2:
            return {"status": "malformed_command", "passes_0p95": False, "passes_0p945": False}
        if (time.shape != (len(q),) or not np.isfinite(time).all() or time[0] != 0
                or not np.all(np.diff(time) > 0)):
            return {"status": "malformed_clock", "passes_0p95": False, "passes_0p945": False}

        spline, spans = cubic_boundary(source)
        basis = time_basis(coeff)
        phases, duration_error = invert_time(basis, coeff, time)
        path_error = float(np.max(np.abs(spline(phases)-q)))
        endpoint_error = float(np.max(np.abs(q[[0,-1]] - [source["start"], source["goal"]])))
        dataset = case["dataset"]
        oracle = self.dynamics[dataset]
        model = self.models[dataset]
        tau = oracle.evaluate(q, dq, ddq)
        torque_error = float(np.max(np.abs(tau-packet["torque"]))) if "torque" in packet else 0.0
        geom = self.geometry(self.robot[dataset], spline, spans, q, case)
        boundary = np.arange(1, spans) / spans
        probes = np.r_[np.linspace(0, 1, 2049), np.nextafter(boundary, 0.0), boundary]
        x, dx, ddx = [(basis(probes, nu=k) @ coeff)[:, None] for k in range(3)]
        require(np.all(x > 0), "Independent dense clock has a nonpositive squared speed")
        q0, q1, q2, q3 = [spline(probes, nu=k) for k in range(4)]
        dense_velocity = np.sqrt(x)*q1
        dense_acceleration = x*q2 + 0.5*dx*q1
        dense_jerk = np.sqrt(x)*(x*q3 + 1.5*dx*q2 + 0.5*ddx*q1)
        dense_torque = oracle.evaluate(q0, dense_velocity, dense_acceleration)
        common = all(geom["nominal"].values()) and path_error < 5e-6 and endpoint_error < 5e-6 and (
            duration_error < 5e-6 and np.isfinite(torque_error) and torque_error < 3e-4
        )
        scales = {}
        for suffix, scale in (("0p95", .95), ("0p945", .945)):
            limits = [model["limits_" + key] * scale for key in ("velocity", "acceleration", "jerk", "effort")]
            issued = [float(np.minimum(observed - lower, upper - observed).min()) for observed, (lower, upper)
                      in zip((dq, ddq, jerk, tau), limits, strict=True)]
            symmetric = [np.minimum(-lower, upper) for lower, upper in limits[:3]]
            ratios = [float((np.abs(values) / bound).max()) for values, bound in zip(
                (dense_velocity, dense_acceleration, dense_jerk), symmetric, strict=True,
            )]
            low, high = limits[3]
            effort = float(np.minimum(dense_torque-low, high-dense_torque).min())
            scales[suffix] = {"issued_margins": issued, "dense_motion_limit_ratios": ratios,
                              "dense_effort_signed_margin_nm": effort,
                              "pass": bool(common and min(issued) >= -1e-4 and max(ratios) <= 1+2e-5 and effort >= -1e-4)}
        return {
            "status": "certified" if scales["0p95"]["pass"] else "proof_rejected",
            "passes_0p95": scales["0p95"]["pass"], "passes_0p945": scales["0p945"]["pass"],
            "geometry": geom, "geometry_backend": self.transport, "dense_samples": len(probes),
            "signed_dynamic_scales": scales, "curve_residual_rad": path_error, "timing_residual_s": duration_error,
            "endpoint_residual_rad": endpoint_error, "torque_reference_error_nm": torque_error,
            "torque_source": "verified packet torque" if "torque" in packet else "computed by common NumPy proof",
        }
