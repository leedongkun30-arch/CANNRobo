"""Read local MJCF robot specs without a simulation runtime.

parse_mjcf(path) and parse_mjcf_string(xml) return JSON-compatible data.
Bodies are parent-first, poses are local (wxyz), and angles are radians.
Fixed links are bodies without joints. Inertia tensors are about the COM
in body axes. Only explicit inertials are read, never inferred from meshes.
Collision geoms use contact masks, not visual group numbers. Unsupported
collision shapes are listed separately. This is a spec reader, not a compiler.
"""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def _numbers(text, count=None):
    v = np.array(str(text).split(), dtype=float)
    if (
        not v.size
        or (count is not None and v.size != count)
        or not np.isfinite(v).all()
    ):
        raise ValueError(f"Invalid vector {text!r}, expected {count} finite values")
    return v


def _scalar(value):
    return float(_numbers(value, 1)[0])


def _unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Zero or invalid axis/quaternion")
    return v / norm


def _mul(q, r):
    a, b = q[1:], r[1:]
    return np.r_[q[0] * r[0] - a @ b, q[0] * b + r[0] * a + np.cross(a, b)]


def _rotation(q):
    w, x, y, z = q
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def _axis_angle(axis, angle):
    return np.r_[math.cos(angle / 2), math.sin(angle / 2) * _unit(axis)]


def _align_z(vector):
    x, y, z = _unit(vector)
    if x == y == 0:
        return np.array([1, 0, 0, 0] if z > 0 else [0, 1, 0, 0])
    return _axis_angle(np.array([-y, x, 0]), math.atan2(math.hypot(x, y), z))


_ORIENT = {"quat", "axisangle", "euler", "zaxis", "xyaxes"}


def _merge(base, attrs):
    merged = base.copy()
    if _ORIENT.intersection(attrs):
        for key in _ORIENT:
            merged.pop(key, None)
    merged.update(attrs)
    return merged


def _defaults(root):
    classes = {"main": {}}

    def visit(node, parent, name):
        values = parent.copy()
        for child in node:
            if child.tag != "default":
                values[child.tag] = _merge(values.get(child.tag, {}), child.attrib)
        classes[name] = values
        for child in node.findall("default"):
            visit(child, values, child.attrib["class"])

    for node in root.findall("default"):
        visit(node, classes["main"], node.get("class", "main"))
    return classes


def _boolean(value):
    if value not in ("true", "false", "1", "0"):
        raise ValueError(f"Invalid boolean {value!r}")
    return value in ("true", "1")


class _Reader:
    def __init__(self, root):
        if root.tag != "mujoco" or root.find("worldbody") is None:
            raise ValueError("Expected <mujoco> with <worldbody>")
        for tag in ("include", "replicate", "frame", "attach", "composite", "flexcomp"):
            if root.find(".//" + tag) is not None:
                raise ValueError(f"Expand <{tag}> before parsing")
        compiler = root.find("compiler")
        opts = {} if compiler is None else compiler.attrib
        angle = opts.get("angle", "degree")
        if (
            angle not in ("degree", "radian")
            or opts.get("coordinate", "local") != "local"
        ):
            raise ValueError("Expected local coordinates and degree or radian angles")
        self.scale = math.pi / 180 if angle == "degree" else 1.0
        self.seq = opts.get("eulerseq", "xyz")
        if len(self.seq) != 3 or any(c not in "xyzXYZ" for c in self.seq):
            raise ValueError("Invalid eulerseq")
        self.auto = _boolean(opts.get("autolimits", "true"))
        self.classes = _defaults(root)
        self.bodies = {}
        self.joints = {}
        self.geoms = []
        self.unsupported = []
        self.actuators = []

    def attrs(self, node, inherited):
        name = node.get("class", inherited)
        if name not in self.classes:
            raise ValueError(f"Unknown default class {name!r}")
        defaults = self.classes[name]
        base = defaults.get(node.tag, {})
        if node.tag in ("motor", "position", "velocity", "intvelocity", "damper"):
            base = _merge(defaults.get("general", {}), base)
        return _merge(base, node.attrib)

    def pose(self, a):
        if len(_ORIENT.intersection(a)) > 1 or "xyaxes" in a:
            raise ValueError("Expected one of quat, axisangle, euler or zaxis")
        if "axisangle" in a:
            v = _numbers(a["axisangle"], 4)
            q = _axis_angle(v[:3], v[3] * self.scale)
        elif "euler" in a:
            q = np.array([1.0, 0, 0, 0])
            for c, angle in zip(self.seq, _numbers(a["euler"], 3) * self.scale):
                rot = _axis_angle(np.eye(3)["xyz".index(c.lower())], angle)
                q = _mul(q, rot) if c.islower() else _mul(rot, q)
        elif "zaxis" in a:
            q = _align_z(_numbers(a["zaxis"], 3))
        else:
            q = _numbers(a.get("quat", "1 0 0 0"), 4)
        return {
            "pos": _numbers(a.get("pos", "0 0 0"), 3).tolist(),
            "quat": _unit(q).tolist(),
        }

    def inertia(self, node):
        if node is None:
            return None
        a = node.attrib
        result = dict(mass=_scalar(a["mass"]), **self.pose(a))
        if "fullinertia" in a:
            if "diaginertia" in a or _ORIENT.intersection(a):
                raise ValueError("fullinertia already specifies body-frame axes")
            xx, yy, zz, xy, xz, yz = _numbers(a["fullinertia"], 6)
            result["fullinertia"] = [float(x) for x in (xx, yy, zz, xy, xz, yz)]
            matrix = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        else:
            d = _numbers(a["diaginertia"], 3)
            result["diaginertia"] = d.tolist()
            rot = _rotation(result["quat"])
            matrix = rot @ np.diag(d) @ rot.T
        result["tensor"] = matrix.tolist()
        return result

    def limit(self, a, prefix="", scale=1.0):
        flag, key = prefix + "limited", prefix + "range"
        bounds = (_numbers(a[key], 2) * scale).tolist() if key in a else None
        mode = a.get(flag, "auto")
        if mode == "auto":
            if bounds is not None and not self.auto:
                raise ValueError(f"Set {flag} explicitly when autolimits=false")
            enabled = bounds is not None
        else:
            enabled = _boolean(mode)
        if enabled and (bounds is None or bounds[0] >= bounds[1]):
            raise ValueError(f"Invalid or missing {key}")
        return {flag: enabled, key: bounds}

    def joint(self, node, body, cls):
        if node.tag == "freejoint":
            a = dict(node.attrib, type="free")
        else:
            a = self.attrs(node, cls)
        kind = a.get("type", "hinge")
        if kind not in ("hinge", "slide", "ball", "free"):
            raise ValueError(f"Unknown joint type {kind}")
        name = a.get("name", f"@joint{len(self.joints)}")
        if name in self.joints:
            raise ValueError(f"Duplicate joint {name}")
        axis = None
        if kind in ("hinge", "slide"):
            axis = _unit(_numbers(a.get("axis", "0 0 1"), 3)).tolist()
        scale = self.scale if kind in ("hinge", "ball") else 1.0
        j = dict(
            name=name,
            body=body,
            type=kind,
            axis=axis,
            pos=_numbers(a.get("pos", "0 0 0"), 3).tolist(),
            damping=_scalar(a.get("damping", 0)),
            armature=_scalar(a.get("armature", 0)),
            **self.limit(a, scale=scale),
            **self.limit(a, "actuatorfrc"),
        )
        j["effort_range"] = j["actuatorfrcrange"] if j["actuatorfrclimited"] else None
        self.joints[name] = j
        return name

    def geom(self, node, body, cls):
        a = self.attrs(node, cls)
        ct, ca = int(a.get("contype", 1)), int(a.get("conaffinity", 1))
        if ct == ca == 0:
            return
        kind = a.get("type", "sphere")
        g = {
            "body": body,
            "name": a.get("name"),
            "type": kind,
            "contype": ct,
            "conaffinity": ca,
        }
        dims = {"sphere": 1, "capsule": 2, "box": 3}
        if kind not in dims:
            self.unsupported.append(g)
            return
        size = _numbers(a["size"])
        if "fromto" in a:
            if kind == "sphere":
                raise ValueError("Sphere does not support fromto")
            ends = _numbers(a["fromto"], 6)
            delta = ends[3:] - ends[:3]
            g.update(
                fromto=ends.tolist(),
                pos=((ends[:3] + ends[3:]) / 2).tolist(),
                quat=_align_z(delta).tolist(),
            )
            size = np.array([size[0]] * (dims[kind] - 1) + [np.linalg.norm(delta) / 2])
        else:
            g.update(self.pose(a))
            size = size[: dims[kind]]
        if len(size) != dims[kind] or np.any(size <= 0):
            raise ValueError(f"Invalid {kind} size on {body}")
        self.geoms.append(dict(g, size=size.tolist()))

    def tree(self, node, parent="world", cls="main"):
        if node.tag == "body":
            a = self.attrs(node, cls)
            name = a.get("name", f"@body{len(self.bodies)}")
            if name in self.bodies or name == "world":
                raise ValueError(f"Duplicate or reserved body {name}")
            cls = a.get("childclass", cls)
            self.bodies[name] = dict(
                name=name,
                parent=parent,
                **self.pose(a),
                inertial=self.inertia(node.find("inertial")),
                joints=[],
            )
            parent = name
        for child in node:
            if child.tag == "body":
                self.tree(child, parent, cls)
            elif child.tag in ("joint", "freejoint"):
                self.bodies[parent]["joints"].append(self.joint(child, parent, cls))
            elif child.tag == "geom":
                self.geom(child, parent, cls)

    def read(self, root):
        for world in root.findall("worldbody"):
            self.tree(world)
        for node in root.findall("actuator/*"):
            a = self.attrs(node, "main")
            target = a.get("joint", a.get("jointinparent"))
            if target is None or target not in self.joints:
                raise ValueError(
                    f"Expected direct actuator with known joint, got {target!r}"
                )
            gear = _numbers(a.get("gear", "1"))
            act = dict(
                name=a.get("name"),
                type=node.tag,
                joint=target,
                gear=gear.tolist(),
                **self.limit(a, "force"),
                **self.limit(a, "ctrl"),
            )
            # A motor maps control directly to force. Servo control limits
            # constrain targets and cannot be interpreted as torque bounds.
            bounds = act["forcerange"] if act["forcelimited"] else None
            if node.tag == "motor" and act["ctrllimited"]:
                ctrl = act["ctrlrange"]
                bounds = ctrl if bounds is None else np.clip(ctrl, *bounds).tolist()
            act["effort_range"] = None
            if bounds is not None and self.joints[target]["axis"] is not None:
                act["effort_range"] = sorted(float(gear[0]) * v for v in bounds)
            self.actuators.append(act)
        for name, joint in self.joints.items():
            drives = [a["effort_range"] for a in self.actuators if a["joint"] == name]
            if drives and None not in drives:
                total = np.sum(drives, axis=0)
                if joint["actuatorfrclimited"]:
                    total = np.clip(total, *joint["actuatorfrcrange"])
                joint["effort_range"] = total.tolist()
        return {
            "model": root.get("model"),
            "bodies": list(self.bodies.values()),
            "joints": list(self.joints.values()),
            "actuators": self.actuators,
            "geoms": self.geoms,
            "unsupported_collision_geoms": self.unsupported,
        }


def parse_mjcf_string(xml):
    """Parse MJCF text or bytes. No imports, includes or mesh files are loaded."""
    root = ET.fromstring(xml)
    return _Reader(root).read(root)


def parse_mjcf(path):
    """Parse a local MJCF file."""
    return parse_mjcf_string(Path(path).read_bytes())


def cspace_arrays(spec, joint_names):
    """Pack scalar joints in caller order, with +/- infinity for absent limits."""
    by_name = {j["name"]: j for j in spec["joints"]}
    joints = [by_name[n] for n in joint_names]
    if len(set(joint_names)) != len(joints) or any(j["axis"] is None for j in joints):
        raise ValueError("Expected unique scalar joints")
    unbounded = [-np.inf, np.inf]
    return {
        "axis": np.array([j["axis"] for j in joints], dtype=float).reshape(-1, 3),
        "range": np.array(
            [j["range"] if j["limited"] else unbounded for j in joints], dtype=float
        ).reshape(-1, 2),
        "effort_range": np.array(
            [j["effort_range"] or unbounded for j in joints], dtype=float
        ).reshape(-1, 2),
        "damping": np.array([j["damping"] for j in joints]),
        "armature": np.array([j["armature"] for j in joints]),
    }
