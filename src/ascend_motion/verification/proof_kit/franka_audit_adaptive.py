"""Certify continuous Franka clearance by subdividing only unresolved intervals."""

import numpy as np

from franka_audit import clearance_motion_bounds
from franka_cases import POSITION_TOL, ROTATION_TOL


def _clearances(model, points, scene):
    # Bound temporary sphere-by-obstacle arrays for long paths.
    worlds, selves = [], []
    for batch in range(0, len(points), 128):
        world, self_clearance = model.clearances(points[batch:batch + 128], scene)
        worlds.append(world)
        selves.append(self_clearance)
    return np.column_stack((np.concatenate(worlds), np.concatenate(selves)))


def certify_adaptive(model, path, scene, target):
    """Conservatively certify each linear joint-space segment against sphere/OBB geometry."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 7 or not len(path) or not np.isfinite(path).all():
        raise ValueError("expected a nonempty finite trajectory with 7 joints")

    position_error, rotation_error = model.errors(path[-1], target)
    within_limits = bool(np.all(path >= model.lower) and np.all(path <= model.upper))
    pose_ok = position_error <= POSITION_TOL and rotation_error <= ROTATION_TOL
    validation = {
        "valid": False,
        "joint_limits": within_limits,
        "collision_free": False,
        "samples": 0,
        "world_clearance_m": None,
        "self_clearance_m": None,
        "position_error_m": float(position_error),
        "rotation_error_deg": float(np.degrees(rotation_error)),
    }
    result = {"validated_samples": validation, "certified": False}
    if not within_limits or not pose_ok:
        return result

    values = _clearances(model, path, scene)
    samples = len(values)
    minimum = values.min(axis=0)
    bounds = np.full(2, np.inf)
    unresolved = max(len(path) - 1, 0)

    if len(path) == 1:
        bounds = minimum
    else:
        motion = np.stack(clearance_motion_bounds(model), axis=1)
        left, right = path[:-1], path[1:]
        left_values, right_values = values[:-1], values[1:]

        # Each endpoint bounds clearance throughout an interval. The nearer
        # endpoint is within half the total possible motion at every point.
        for depth in range(17):
            if np.any(minimum <= 0):
                break
            maximum_motion = np.abs(right - left) @ motion
            lower = np.minimum(left_values, right_values) - 0.5 * maximum_motion
            safe = np.all(lower > 1e-9, axis=1)
            bounds = np.minimum(bounds, lower[safe].min(axis=0, initial=np.inf))
            unresolved = int(np.count_nonzero(~safe))
            if not unresolved or depth == 16 or samples + unresolved > 16384:
                break
            left, right = left[~safe], right[~safe]
            left_values, right_values = left_values[~safe], right_values[~safe]
            middle = 0.5 * (left + right)
            middle_values = _clearances(model, middle, scene)
            minimum = np.minimum(minimum, middle_values.min(axis=0))
            samples += len(middle)
            left, right = np.concatenate((left, middle)), np.concatenate((middle, right))
            left_values, right_values = (
                np.concatenate((left_values, middle_values)),
                np.concatenate((middle_values, right_values)),
            )

    sampled_clear = bool(np.all(minimum > 0))
    validation.update(
        valid=sampled_clear,
        collision_free=sampled_clear,
        samples=samples,
        world_clearance_m=float(minimum[0]) if len(scene[0]) else None,
        self_clearance_m=float(minimum[1]),
    )
    certified = bool(sampled_clear and not unresolved and np.all(bounds > 1e-9))
    result.update(
        certified=certified,
        certificate_samples=samples,
        world_clearance_lower_bound_m=float(bounds[0]) if certified and len(scene[0]) else None,
        self_clearance_lower_bound_m=float(bounds[1]) if certified else None,
    )
    return result

