"""Franka Panda sphere/OBB validation of a small official benchmark subset."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml


EDGE_STEP = 0.01
POSITION_TOL = 0.005
ROTATION_TOL = 0.05
SCENES = (
    ("table_pick_panda", "easy", 2),
    ("box_panda", "medium", 2),
    ("bookshelf_small_panda", "hard", 2),
    ("cage_panda", "hard", 2),
)


def skew(a):
    x, y, z = a
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def axis_rotation(axis, angle):
    angle = np.asarray(angle)[..., None, None]
    cross = skew(axis)
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * (cross @ cross)


def quat_rotation(wxyz):
    q = np.asarray(wxyz, dtype=float)
    q = q / np.linalg.norm(q)
    w, xyz = q[0], q[1:]
    cross = skew(xyz)
    return np.eye(3) + 2 * w * cross + 2 * (cross @ cross)


def xml_vector(element, key, default):
    return np.fromstring(element.get(key, default), sep=" ")


def load_yaml(path):
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return yaml.load(path.read_text(), Loader=loader)


class Franka:
    def __init__(self, curobo_path, finger_position=0.04):
        content = Path(curobo_path) / "curobo/content"
        cfg = load_yaml(content / "configs/robot/franka.yml")["robot_cfg"]["kinematics"]
        urdf = ET.parse(content / "assets" / cfg["urdf_path"]).getroot()
        self.base = cfg["base_link"]
        self.tool = cfg["tool_frames"][0]
        self.finger_position = float(finger_position)
        self.names = tuple(f"panda_joint{i}" for i in range(1, 8))
        limits = {joint.get("name"): joint.find("limit") for joint in urdf.findall("joint")}
        self.lower = np.array([float(limits[name].get("lower")) for name in self.names])
        self.upper = np.array([float(limits[name].get("upper")) for name in self.names])
        self.joints = []
        known_links = {self.base}
        for joint in urdf.findall("joint"):
            parent, child = (joint.find(key).get("link") for key in ("parent", "child"))
            if parent not in known_links:
                continue
            known_links.add(child)
            origin = joint.find("origin")
            translation = xml_vector(origin, "xyz", "0 0 0")
            roll, pitch, yaw = xml_vector(origin, "rpy", "0 0 0")
            rotation = axis_rotation([0, 0, 1], yaw) @ axis_rotation([0, 1, 0], pitch)
            rotation = rotation @ axis_rotation([1, 0, 0], roll)
            axis_element = joint.find("axis")
            axis = xml_vector(axis_element, "xyz", "0 0 0") if axis_element is not None else np.zeros(3)
            name = joint.get("name")
            index = self.names.index(name) if name in self.names else None
            self.joints.append((parent, child, translation, rotation, axis, index, joint.get("type")))

        sphere_cfg = cfg["collision_spheres"]
        self.sphere_links = tuple(link for link in cfg["collision_link_names"] if link in sphere_cfg)
        self.local_centers = {
            link: np.asarray([s["center"] for s in sphere_cfg[link]]) for link in self.sphere_links
        }
        self.radii = np.array([s["radius"] for link in self.sphere_links for s in sphere_cfg[link]])
        sphere_links = [link for link in self.sphere_links for _ in sphere_cfg[link]]
        ignores = cfg["self_collision_ignore"]
        padding = cfg["self_collision_buffer"]
        pairs = [
            (a, b)
            for a, link_a in enumerate(sphere_links)
            for b, link_b in enumerate(sphere_links)
            if a < b and link_a != link_b
            and link_b not in ignores.get(link_a, ()) and link_a not in ignores.get(link_b, ())
        ]
        self.pair_a, self.pair_b = np.asarray(pairs).T
        padded = self.radii + np.array([padding.get(link, 0) for link in sphere_links])
        self.pair_radii = padded[self.pair_a] + padded[self.pair_b]

    def frames(self, q):
        q = np.asarray(q, dtype=float)
        translations = {self.base: np.zeros(q.shape[:-1] + (3,))}
        rotations = {self.base: np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3))}
        for parent, child, offset, fixed_rotation, axis, index, kind in self.joints:
            parent_rotation = rotations[parent]
            rotation = parent_rotation @ fixed_rotation
            translation = translations[parent] + (parent_rotation @ offset)
            if index is not None:
                rotation = rotation @ axis_rotation(axis, q[..., index])
            elif kind == "prismatic":
                translation = translation + (rotation @ axis) * self.finger_position
            translations[child], rotations[child] = translation, rotation
        return translations, rotations

    def centers(self, q):
        translations, rotations = self.frames(q)
        return np.concatenate([
            self.local_centers[link] @ rotations[link].swapaxes(-1, -2)
            + translations[link][..., None, :]
            for link in self.sphere_links
        ], axis=-2)

    def errors(self, q, target):
        translations, rotations = self.frames(q)
        rotation = quat_rotation(target["quaternion_wxyz"])
        distance = np.linalg.norm(translations[self.tool] - target["position_xyz"], axis=-1)
        relative = np.swapaxes(rotations[self.tool], -1, -2) @ rotation
        angle = np.arccos(np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) * 0.5, -1, 1))
        return distance, angle

    def clearances(self, q, scene):
        centers = self.centers(q)
        translations, rotations, half_extents = scene
        if len(translations):
            local = np.einsum("...sbi,bij->...sbj",
                              centers[..., None, :] - translations, rotations, optimize=True)
            box = np.abs(local) - half_extents
            signed = (np.linalg.norm(np.maximum(box, 0), axis=-1)
                      + np.minimum(box.max(axis=-1), 0))
            world = (signed - self.radii[:, None]).min(axis=(-2, -1))
        else:
            world = np.full(centers.shape[:-2], np.inf)
        distance = np.linalg.norm(centers[..., self.pair_a, :] - centers[..., self.pair_b, :], axis=-1)
        self_clearance = (distance - self.pair_radii).min(axis=-1)
        return world, self_clearance

    def validate(self, path, scene, target, step=EDGE_STEP):
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 7 or not len(path) or not np.isfinite(path).all():
            raise ValueError("expected a nonempty finite trajectory with 7 joints")
        samples = densify(path, step)
        world, self_clearance = self.clearances(samples, scene)
        xyz, angle = self.errors(path[-1], target)
        within_limits = bool(np.all(path >= self.lower) and np.all(path <= self.upper))
        collision_free = bool(np.all(world > 0) and np.all(self_clearance > 0))
        return {
            "valid": bool(within_limits and collision_free and xyz <= POSITION_TOL and angle <= ROTATION_TOL),
            "joint_limits": within_limits,
            "collision_free": collision_free,
            "samples": len(samples),
            "world_clearance_m": float(world.min()) if len(scene[0]) else None,
            "self_clearance_m": float(self_clearance.min()),
            "position_error_m": float(xyz),
            "rotation_error_deg": float(np.degrees(angle)),
        }


def densify(path, step):
    if len(path) == 1:
        return path
    edges = []
    for begin, end in zip(path[:-1], path[1:]):
        length = np.max(np.abs(end - begin))
        edges.append(np.linspace(begin, end, max(1, math.ceil(length / step)), endpoint=False))
    return np.concatenate([*edges, path[-1:]])


def extract_boxes(problem):
    obstacles = problem["obstacles"]
    unsupported = {kind for kind, group in obstacles.items() if group} - {"cuboid", "cylinder"}
    if unsupported:
        raise ValueError(f"unsupported obstacle kinds: {unsupported}")
    boxes = [{"name": name, "pose": obstacle["pose"], "dims": obstacle["dims"]}
             for name, obstacle in obstacles.get("cuboid", {}).items()]
    boxes += [
        {"name": name, "pose": obstacle["pose"],
         "dims": [2 * obstacle["radius"], 2 * obstacle["radius"], obstacle["height"]]}
        for name, obstacle in obstacles.get("cylinder", {}).items()
    ]
    return boxes


def scene_arrays(case):
    boxes = case["boxes"]
    return (
        np.asarray([box["pose"][:3] for box in boxes]).reshape(-1, 3),
        np.asarray([quat_rotation(box["pose"][3:]) for box in boxes]).reshape(-1, 3, 3),
        0.5 * np.asarray([box["dims"] for box in boxes]).reshape(-1, 3),
    )


def classify(model, problem):
    start = np.asarray(problem["start"])
    goal = problem["goal_pose"]
    if problem["collision_buffer_ik"] < 0 or goal["frame"] != model.tool:
        return None
    case = {"start": start.tolist(), "target": goal, "boxes": extract_boxes(problem)}
    scene = scene_arrays(case)
    start_test = model.validate([start], scene, goal)
    if not (start_test["collision_free"] and start_test["joint_limits"]):
        return None
    ik = np.unique(np.asarray(problem["goal_ik"]), axis=0)
    if not ik.size:
        return None
    world, self_clearance = model.clearances(ik, scene)
    xyz, angle = model.errors(ik, goal)
    valid_ik = np.all((model.lower <= ik) & (ik <= model.upper), axis=1)
    valid_ik &= (xyz <= POSITION_TOL) & (angle <= ROTATION_TOL)
    valid_ik &= (world > 0) & (self_clearance > 0)
    ik = ik[valid_ik]
    if not ik.size:
        return None
    ik = ik[np.argsort(np.linalg.norm(ik - start, axis=1))]
    tests = [model.validate([start, end], scene, goal) for end in ik]
    direct_ix = next((i for i, result in enumerate(tests) if result["valid"]), None)
    if direct_ix is None and not all(result["world_clearance_m"] < -0.002 for result in tests):
        return None
    chosen = 0 if direct_ix is None else direct_ix
    case["ik"] = ik.tolist()
    case["direct"] = tests[chosen]
    case["direct_goal_index"] = chosen
    case["max_straight_world_clearance_m"] = max(result["world_clearance_m"] for result in tests)
    return case


def select(model, dataset):
    cases = []
    for group, difficulty, limit in SCENES:
        found = 0
        for index, problem in enumerate(dataset[group]):
            case = classify(model, problem)
            if case is None or case["direct"]["valid"] != (difficulty == "easy"):
                continue
            case.update(id=f"motion_benchmaker:{group}_{index}", difficulty=difficulty)
            cases.append(case)
            print(case["id"], len(case["ik"]), len(case["boxes"]), case["direct"])
            found += 1
            if found == limit:
                break
        if found < limit:
            raise RuntimeError(f"{group}: only {found} suitable queries")
    return cases


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curobo", type=Path, default=directory.parent / "curobo-v0.9.0")
    parser.add_argument("--robometrics", type=Path, default=directory.parent / "robometrics")
    parser.add_argument("--output", type=Path, default=directory / "franka_cases.json")
    args = parser.parse_args()
    dataset_path = args.robometrics / "robometrics/content/dataset/mb_set.yaml"
    cases = select(Franka(args.curobo), load_yaml(dataset_path))
    args.output.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

