"""Conservatively bound the clearance between sampled states on Franka paths."""

import argparse
import json
from pathlib import Path

import numpy as np

from franka_cases import Franka, densify, scene_arrays


def clearance_motion_bounds(model):
    # Rotational speed of a point is bounded by angular speed times its distance
    # to the joint axis. Sum the downstream offset lengths to bound that distance.
    ancestors = {model.base: np.zeros(7, dtype=bool)}
    link_bounds = {model.base: np.zeros(7)}
    for parent, child, offset, rotation, axis, index, kind in model.joints:
        if kind == "prismatic":
            offset = offset + (rotation @ axis) * model.finger_position
        link_bounds[child] = link_bounds[parent] + ancestors[parent] * np.linalg.norm(offset)
        ancestors[child] = ancestors[parent].copy()
        if index is not None:
            ancestors[child][index] = True
    sphere_bounds = np.concatenate([
        link_bounds[link] + np.linalg.norm(model.local_centers[link], axis=1)[:, None]
        * ancestors[link]
        for link in model.sphere_links
    ])
    world_bounds = sphere_bounds.max(axis=0)
    self_bounds = (sphere_bounds[model.pair_a] + sphere_bounds[model.pair_b]).max(axis=0)
    return world_bounds, self_bounds


def certify(model, path, scene, target):
    validation = model.validate(path, scene, target)
    result = {"validated_samples": validation, "certified": False}
    if not validation["valid"]:
        return result
    world_motion, self_motion = clearance_motion_bounds(model)
    for step in (0.01, 0.002, 0.0005, 0.000125):
        samples = densify(np.asarray(path), step)
        sample_deltas = np.abs(np.diff(samples, axis=0))
        world_max_motion = (sample_deltas @ world_motion).max(initial=0) * 0.5
        self_max_motion = (sample_deltas @ self_motion).max(initial=0) * 0.5
        world_min, self_min = np.inf, np.inf
        for begin in range(0, len(samples), 256):
            world, self_clearance = model.clearances(samples[begin:begin + 256], scene)
            world_min = min(world_min, world.min())
            self_min = min(self_min, self_clearance.min())
        world_bound = float(world_min - world_max_motion)
        self_bound = float(self_min - self_max_motion)
        result.update(
            certified=world_bound > 0 and self_bound > 0,
            certificate_step_rad=step,
            certificate_samples=len(samples),
            world_clearance_lower_bound_m=world_bound if len(scene[0]) else None,
            self_clearance_lower_bound_m=self_bound,
        )
        if result["certified"]:
            break
    return result


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curobo", type=Path, default=directory.parent / "curobo-v0.9.0")
    parser.add_argument("--cases", type=Path, default=directory / "franka_cases.json")
    parser.add_argument("--reference", type=Path, default=directory / "franka_reference.json")
    parser.add_argument("--output", type=Path, default=directory / "franka_audit.json")
    args = parser.parse_args()
    model = Franka(args.curobo)
    paths = json.loads(args.reference.read_text())
    results = {}
    for case in json.loads(args.cases.read_text()):
        witness = paths[case["id"]]
        if witness["found"]:
            results[case["id"]] = certify(model, witness["path"], scene_arrays(case), case["target"])
        else:
            results[case["id"]] = {"certified": False, "witness_missing": True}
        print(case["id"], results[case["id"]], flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

