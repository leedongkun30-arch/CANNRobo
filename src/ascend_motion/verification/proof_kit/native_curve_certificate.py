"""Conservative continuous sphere/OBB certificate for a cubic joint curve."""

import numpy as np

from franka_audit import clearance_motion_bounds
from franka_audit_adaptive import _clearances
from franka_cases import POSITION_TOL, ROTATION_TOL


def certify_spline(spline, spans, model, scene, target):
    """Bound model clearance throughout each cubic using Bezier total variation."""
    points = np.arange(spans + 1) / spans
    q = spline(points)[..., :7]
    tangent = spline(points, nu=1)[..., :7] / spans
    shape = np.stack((q[:-1], q[:-1] + tangent[:-1] / 3,
                      q[1:] - tangent[1:] / 3, q[1:]), axis=1)
    endpoint = _clearances(model, q, scene)
    left_clearance, right_clearance = endpoint[:-1], endpoint[1:]
    motion = np.stack(clearance_motion_bounds(model), axis=1)
    minimum_sampled = endpoint.min(axis=0)
    bound = np.full(2, np.inf)
    samples, unresolved = len(q), len(shape)
    for depth in range(17):
        envelope = np.abs(np.diff(shape, axis=1)).sum(axis=1)
        lower = np.minimum(left_clearance, right_clearance) - 0.5 * (envelope @ motion)
        limits = ((shape >= model.lower) & (shape <= model.upper)).all(axis=(1, 2))
        accepted = (lower > 1e-9).all(axis=1) & limits
        bound = np.minimum(bound, lower[accepted].min(axis=0, initial=np.inf))
        unresolved = int((~accepted).sum())
        if not unresolved or depth == 16 or samples + unresolved > 16384:
            break
        shape = shape[~accepted]
        left_clearance, right_clearance = left_clearance[~accepted], right_clearance[~accepted]
        a, b, c = np.moveaxis(0.5 * (shape[:, :-1] + shape[:, 1:]), 1, 0)
        d, e = 0.5 * (a + b), 0.5 * (b + c)
        midpoint = 0.5 * (d + e)
        middle_clearance = _clearances(model, midpoint, scene)
        minimum_sampled = np.minimum(minimum_sampled, middle_clearance.min(0))
        samples += len(midpoint)
        if (minimum_sampled <= 0).any():
            break
        shape = np.concatenate(
            (np.stack((shape[:, 0], a, d, midpoint), 1), np.stack((midpoint, e, c, shape[:, 3]), 1))
        )
        left_clearance, right_clearance = (
            np.concatenate((left_clearance, middle_clearance)),
            np.concatenate((middle_clearance, right_clearance)),
        )
    pose, rotation = model.errors(q[-1], target)
    certified = not unresolved and pose <= POSITION_TOL and rotation <= ROTATION_TOL
    return {
        "certified": bool(certified),
        "samples": samples,
        "unresolved": unresolved,
        "world_clearance_lower_bound_m": float(bound[0]) if certified else None,
        "self_clearance_lower_bound_m": float(bound[1]) if certified else None,
        "minimum_sampled_world_m": float(minimum_sampled[0]),
        "minimum_sampled_self_m": float(minimum_sampled[1]),
        "position_error_m": float(pose),
        "rotation_error_deg": float(np.degrees(rotation)),
    }

