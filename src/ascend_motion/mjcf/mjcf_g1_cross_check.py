"""Local G1 reference round trip. Run with python3 src/ascend_motion/mjcf/mjcf_g1_cross_check.py."""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from mjcf_spec_parser import cspace_arrays, parse_mjcf, parse_mjcf_string

PROJECT = Path(__file__).resolve().parents[3]
CONTENT = Path(
    os.environ.get("CUROBO_CONTENT_DIR", PROJECT / "deps/curobo/content")
)
CONFIGS = ("unitree_g1_29dof.yml", "unitree_g1.yml")
REPORT = PROJECT / "docs/assets/humanoid_g1/mjcf_g1_cross_check.json"
TOL = 1e-12


def sources(content, config):
    path = content / "configs/robot" / config
    k = yaml.safe_load(path.read_text())["kinematics"]
    return k, ET.parse(content / "assets" / k["urdf_path"]).getroot()


def _text(values):
    return " ".join(map(str, values))


def fixture(k, robot):
    """Serialize the G1 URDF link tree and raw cuRobo collision proxies as MJCF."""
    root = ET.Element("mujoco", model=robot.get("name"))
    ET.SubElement(root, "compiler", angle="radian", eulerseq="XYZ")
    world = ET.SubElement(root, "worldbody")
    actuators = ET.SubElement(root, "actuator")
    links = {link.get("name"): link for link in robot.findall("link")}
    children = defaultdict(list)
    for joint in robot.findall("joint"):
        children[joint.find("parent").attrib["link"]].append(joint)

    # Collapse the six identity, massless YAML frames into ordered scalar
    # joints on the pelvis. This keeps the URDF links and their local frames.
    base = []
    previous = k["base_link"]
    for extra in k["extra_links"].values():
        if extra["parent_link_name"] != previous or extra["fixed_transform"] != [
            0,
            0,
            0,
            1,
            0,
            0,
            0,
        ]:
            raise ValueError("Expected the G1 identity base chain")
        previous = extra["link_name"]
        base.append(extra)
    if base[-1].get("child_link_name") != "pelvis":
        raise ValueError("Base chain must connect to pelvis")

    def add(parent, name, joint=None):
        body = ET.SubElement(parent, "body", name=name)
        if joint is not None:
            origin = joint.find("origin")
            if origin is not None:
                body.set("pos", origin.get("xyz", "0 0 0"))
                body.set("euler", origin.get("rpy", "0 0 0"))
        inertia = links[name].find("inertial")
        if inertia is not None:
            origin = inertia.find("origin")
            tensor = inertia.find("inertia").attrib
            if origin.get("rpy", "0 0 0") != "0 0 0":
                raise ValueError("G1 fixture requires unrotated URDF inertia axes")
            ET.SubElement(
                body,
                "inertial",
                pos=origin.get("xyz"),
                mass=inertia.find("mass").get("value"),
                fullinertia=_text(
                    tensor[key] for key in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
                ),
            )
        if name == "pelvis":
            for extra in base:
                axis, mode = extra["joint_type"].split("_")
                ET.SubElement(
                    body,
                    "joint",
                    name=extra["joint_name"],
                    type={"PRISM": "slide", "ROT": "hinge"}[mode],
                    axis=_text(int(c == axis) for c in "XYZ"),
                    limited="true",
                    range=_text(extra["joint_limits"]),
                )
        if joint is not None and joint.get("type") != "fixed":
            limits = joint.find("limit").attrib
            jname = joint.attrib["name"]
            ET.SubElement(
                body,
                "joint",
                name=jname,
                type={"revolute": "hinge", "prismatic": "slide"}[joint.get("type")],
                axis=joint.find("axis").get("xyz"),
                limited="true",
                range=_text([limits["lower"], limits["upper"]]),
            )
            effort = limits["effort"]
            ET.SubElement(
                actuators,
                "motor",
                joint=jname,
                forcelimited="true",
                forcerange=f"-{effort} {effort}",
            )
        for s in k["collision_spheres"].get(name, []):
            ET.SubElement(
                body,
                "geom",
                type="sphere",
                pos=_text(s["center"]),
                size=str(s["radius"]),
            )
        for child in children[name]:
            add(body, child.find("child").get("link"), child)

    add(world, k["base_link"])
    return ET.tostring(root, encoding="utf-8")


def _xyz(node, key="xyz"):
    text = "0 0 0" if node is None else node.get(key, "0 0 0")
    return np.array(text.split(), dtype=float)


def _rpy_matrix(origin):
    rpy = _xyz(origin, "rpy")
    cr, cp, cy = np.cos(rpy)
    sr, sp, sy = np.sin(rpy)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _quat_matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def compare(spec, k, robot):
    """Read expected values from the original documents independently of MJCF."""
    errors = {}

    def check(metric, actual, expected):
        diff = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        if not np.isfinite(diff) or diff > TOL:
            raise ValueError(f"{metric} mismatch: max absolute error {diff}")
        errors[metric] = max(errors.get(metric, 0.0), diff)

    def require(condition, label):
        if not condition:
            raise ValueError(f"Mismatch in {label}")

    names = k["cspace"]["joint_names"]
    joints = {j["name"]: j for j in spec["joints"]}
    require(set(names) == joints.keys() and len(names) == len(joints), "cspace names")
    packed = cspace_arrays(spec, names)
    urdf = {
        j.get("name"): j for j in robot.findall("joint") if j.get("type") != "fixed"
    }
    base = {x["joint_name"]: x for x in k["extra_links"].values()}
    require(set(names) == urdf.keys() | base.keys(), "URDF and YAML joint coverage")
    require(
        [joints[n]["name"] for n in names if n in base]
        == next(b["joints"] for b in spec["bodies"] if b["name"] == "pelvis"),
        "base order",
    )
    for i, name in enumerate(names):
        j = joints[name]
        if name in urdf:
            src = urdf[name]
            lim = src.find("limit")
            limits = [float(lim.get(key)) for key in ("lower", "upper")]
            axis = _xyz(src.find("axis"))
            body = src.find("child").get("link")
            kind = "hinge" if src.get("type") == "revolute" else "slide"
            effort = float(lim.get("effort"))
            check("effort_range", packed["effort_range"][i], [-effort, effort])
        else:
            extra = base[name]
            limits = extra["joint_limits"]
            axis = np.eye(3)["XYZ".index(extra["joint_type"][0])]
            kind = "slide" if extra["joint_type"].endswith("PRISM") else "hinge"
            body = "pelvis"
        require(j["limited"] and j["type"] == kind and j["body"] == body, name)
        check("joint_pos", j["pos"], [0, 0, 0])
        check("axis", packed["axis"][i], axis)
        check("joint_range", packed["range"][i], limits)

    bodies = {b["name"]: b for b in spec["bodies"]}
    links = {x.get("name"): x for x in robot.findall("link")}
    require(bodies.keys() == links.keys(), "link coverage")
    parents = {x.find("child").get("link"): x for x in robot.findall("joint")}
    n_inertial = 0
    for name, link in links.items():
        b = bodies[name]
        joint = parents.get(name)
        parent = "world" if joint is None else joint.find("parent").get("link")
        origin = None if joint is None else joint.find("origin")
        require(b["parent"] == parent, name + " parent")
        check("body_pos", b["pos"], _xyz(origin))
        check("body_rotation_matrix", _quat_matrix(b["quat"]), _rpy_matrix(origin))
        src, got = link.find("inertial"), b["inertial"]
        require((src is None) == (got is None), name + " inertial")
        if src is not None:
            n_inertial += 1
            check("mass", got["mass"], float(src.find("mass").get("value")))
            check("com", got["pos"], _xyz(src.find("origin")))
            tensor = src.find("inertia")
            expected = [
                [float(tensor.get("i" + "".join(sorted((x, y))))) for y in "xyz"]
                for x in "xyz"
            ]
            check("inertia_tensor", got["tensor"], expected)

    spheres = defaultdict(list)
    require(not spec["unsupported_collision_geoms"], "unsupported geoms")
    for g in spec["geoms"]:
        require(g["type"] == "sphere", "collision type")
        spheres[g["body"]].append(g["pos"] + g["size"])
    require(
        spheres.keys()
        == k["collision_spheres"].keys()
        == set(k["collision_link_names"]),
        "collision link coverage",
    )
    for name, rows in k["collision_spheres"].items():
        require(len(rows) == len(spheres[name]), name + " sphere count")
        expected = np.array(sorted(s["center"] + [s["radius"]] for s in rows))
        actual = np.array(sorted(spheres[name]))
        check("sphere_center", actual[:, :3], expected[:, :3])
        check("sphere_radius", actual[:, 3], expected[:, 3])
    return {
        "passed": True,
        "urdf": k["urdf_path"],
        "urdf_joints": len(urdf),
        "yaml_base_joints": len(base),
        "cspace_joints": len(names),
        "effort_ranges": len(urdf),
        "bodies": len(bodies),
        "inertials": n_inertial,
        "collision_links": len(spheres),
        "collision_spheres": len(spec["geoms"]),
        "spheres_per_link": {n: len(spheres[n]) for n in sorted(spheres)},
        "max_absolute_error": errors,
    }


def cross_check(content=CONTENT):
    results = {}
    for config in CONFIGS:
        k, robot = sources(content, config)
        spec = parse_mjcf_string(fixture(k, robot))
        results[config] = compare(spec, k, robot)
    real = []
    for path in sorted((content / "assets").rglob("*")):
        if path.suffix.lower() not in (".xml", ".mjcf") or not path.is_file():
            continue
        if ET.parse(path).getroot().tag == "mujoco":
            spec = parse_mjcf(path)
            real.append(
                {
                    "path": str(path.relative_to(content)),
                    "joints": len(spec["joints"]),
                    "collision_geoms": len(spec["geoms"]),
                }
            )
    return {
        "fixture_round_trip_passed": True,
        "method": "G1 URDF + cuRobo YAML -> generated MJCF XML -> parser -> source comparison",
        "scope": "Six identity base frames folded into pelvis joints. Raw YAML spheres in link coordinates. No simulator compilation or independent vendor MJCF parity.",
        "absolute_tolerance": TOL,
        "relative_tolerance": 0,
        "asset_mjcf_files": real,
        "configs": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--content", type=Path, default=CONTENT)
    cli.add_argument("--output", type=Path, default=REPORT)
    args = cli.parse_args()
    report = cross_check(args.content)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
