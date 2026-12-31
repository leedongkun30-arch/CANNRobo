# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the MJCF, FP64, frozen-task and rollout tools."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).absolute().parents[1]
SRC = ROOT / "src" / "ascend_motion"
BENCH = ROOT / "benchmarks" / "ascend_motion"
TASKS = BENCH / "humanoid_g1" / "tasks"
ASSETS = ROOT / "docs" / "assets" / "humanoid_g1"
DIGESTS = {
    "g1_29dof_tasks_32.json": "3a8dca1449ff3271c66fc1d6a4031f5578fc5fbab9343557c581c4f6e024e170",
    "g1_49dof_tasks_24.json": "ee1feb57a07358d7e1fba2dbb692c459f72cf958db161729deb94dd10d70dd01",
}


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mjcf = _load(SRC / "mjcf/mjcf_spec_parser.py")
rollout = _load(BENCH / "rollout/mujoco_rollout_validator.py")
bundles = _load(BENCH / "rollout/export_trajectories.py")
compare = _load(BENCH / "humanoid_g1/compare_npu_vs_cuda.py")
cuda = _load(BENCH / "humanoid_g1/bench_g1_cuda_ref.py")


def _model(tree, header="", tail=""):
    return mjcf.parse_mjcf_string(f"<mujoco>{header}<worldbody>{tree}</worldbody>{tail}</mujoco>")


def test_body_frames_and_inertias():
    spec = _model("""
      <body name="pelvis" pos="0 0 1" quat="2 0 0 0">
        <freejoint name="floating"/>
        <inertial mass="3" pos="0 .1 0" fullinertia="3 4 5 .1 .2 -.3"/>
        <body name="hip" euler="90 90 0">
          <inertial mass="1" pos="0 0 .05" diaginertia="2 3 4" axisangle="0 0 2 90"/>
          <body name="knee" axisangle="0 1 0 180"><joint type="ball" range="0 90"/></body>
        </body>
      </body>""")
    pelvis, hip, knee = spec["bodies"]
    assert [b["parent"] for b in spec["bodies"]] == ["world", "pelvis", "hip"]
    assert pelvis["quat"] == [1, 0, 0, 0]
    assert pelvis["pos"] == [0, 0, 1]
    assert pelvis["inertial"]["tensor"] == [[3, 0.1, 0.2], [0.1, 4, -0.3], [0.2, -0.3, 5]]
    np.testing.assert_allclose(hip["quat"], [0.5] * 4)
    np.testing.assert_allclose(hip["inertial"]["tensor"], np.diag([3, 2, 4]), atol=1e-14)
    np.testing.assert_allclose(knee["quat"], [0, 0, 1, 0], atol=1e-14)
    assert spec["joints"][0]["type"] == "free"
    assert spec["joints"][1]["range"] == [0, math.pi / 2]
    with pytest.raises(ValueError):
        mjcf.cspace_arrays(spec, ["floating"])
    json.dumps(spec, allow_nan=False)


def test_defaults_and_cspace_order():
    spec = _model(
        """
        <body childclass="leg"><joint name="hip" range="-90 90"/>
          <body><joint name="knee" type="slide" axis="0 0 -2" range="0 .2"/>
          <joint name="wheel" limited="false" range="-10 10"/></body>
        </body>""",
        """<default><joint damping="2"/><default class="leg">
        <joint axis="0 3 0" armature=".25"/></default></default>""",
    )
    packed = mjcf.cspace_arrays(spec, ["knee", "hip", "wheel"])
    np.testing.assert_equal(packed["axis"], [[0, 0, -1], [0, 1, 0], [0, 1, 0]])
    np.testing.assert_equal(
        packed["range"], [[0, 0.2], [-math.pi / 2, math.pi / 2], [-np.inf, np.inf]]
    )
    np.testing.assert_equal(packed["damping"], [2] * 3)
    np.testing.assert_equal(packed["armature"], [0.25] * 3)


def test_drive_limits():
    spec = _model(
        """
        <body><joint name="hip" actuatorfrcrange="-6 9"/>
        <joint name="knee"/><joint name="ankle"/></body>""",
        tail="""<actuator>
        <motor joint="hip" gear="-2" ctrlrange="-5 6" forcerange="-4 3"/>
        <motor joint="hip" ctrlrange="-1 2"/>
        <position joint="knee" ctrlrange="-1 1"/>
        <position joint="ankle" ctrlrange="-1 1" forcerange="-4 5"/>
        </actuator>""",
    )
    assert spec["actuators"][0]["effort_range"] == [-6, 8]
    assert [j["effort_range"] for j in spec["joints"]] == [[-6, 9], None, [-4, 5]]


def test_collision_masks_and_endpoints():
    spec = _model("""
        <geom type="box" size="1 2 3" quat="0 0 0 1" pos="1 0 2"/>
        <body name="leg">
          <geom type="mesh" mesh="visual" contype="0" conaffinity="0"/>
          <geom type="sphere" size=".12" contype="0"/>
          <geom type="capsule" size=".1" fromto="1 2 3 3 2 3"/>
          <geom type="box" size=".2" fromto="0 0 1 0 0 -3"/>
          <geom type="capsule" size=".1 .5" pos="0 .3 0"/>
          <geom type="mesh" mesh="collision"/>
        </body>""")
    box, sphere, cap, vertical, short = spec["geoms"]
    assert (box["body"], box["quat"], box["pos"], box["size"]) == (
        "world",
        [0, 0, 0, 1],
        [1, 0, 2],
        [1, 2, 3],
    )
    assert sphere["size"] == [0.12]
    assert cap["pos"] == [2, 2, 3]
    assert cap["size"] == [0.1, 1]
    np.testing.assert_allclose(cap["quat"], [2**-0.5, 0, 2**-0.5, 0])
    assert vertical["quat"] == [0, 1, 0, 0]
    assert vertical["size"] == [0.2, 0.2, 2]
    assert short["size"] == [0.1, 0.5]
    assert len(spec["unsupported_collision_geoms"]) == 1


@pytest.mark.parametrize(
    "snippet",
    [
        '<joint axis="0 0 0"/>',
        '<joint limited="true"/>',
        '<joint range="2 -2"/>',
        '<joint name="a"/><joint name="a"/>',
        '<geom size="nan"/>',
        '<geom size="-1"/>',
        '<geom type="capsule" size=".2" fromto="0 0 0 0 0 0"/>',
        '<body quat="0 0 0 0"/>',
        "<frame/>",
    ],
)
def test_invalid_mjcf(snippet):
    with pytest.raises(ValueError):
        _model(f"<body>{snippet}</body>")


def test_invalid_limits_and_actuator_reference():
    with pytest.raises(ValueError):
        _model('<body><joint range="-1 1"/></body>', '<compiler autolimits="false"/>')
    with pytest.raises(ValueError):
        _model("", tail='<actuator><motor joint="missing"/></actuator>')


def test_g1_cross_check_project_root(monkeypatch):
    monkeypatch.setitem(sys.modules, "mjcf_spec_parser", mjcf)
    check = _load(SRC / "mjcf/mjcf_g1_cross_check.py")
    assert check.PROJECT == ROOT.resolve()
    assert (check.PROJECT / "pyproject.toml").is_file()


@pytest.mark.parametrize(
    ("script", "references"),
    [
        ("humanoid_g1/run_g1_cuda.sh", ["benchmarks/ascend_motion/humanoid_g1/run_g1_cuda.sh"]),
        ("phase9/stage.sh", ["src/ascend_motion/phase9/", "benchmarks/ascend_motion/phase9/"]),
    ],
)
def test_launcher_paths(script, references):
    launcher = BENCH / script
    subprocess.run(["bash", "-n", launcher], check=True)
    source = launcher.read_text(encoding="utf-8")
    assert '/../../.."' in source
    for reference in references:
        assert reference in source


@pytest.mark.e2e
def test_g1_reference_round_trip_and_corruption(monkeypatch, tmp_path):
    """Use cuRobo's robot assets without importing the simulator or CUDA backend."""
    monkeypatch.setitem(sys.modules, "mjcf_spec_parser", mjcf)
    check = _load(SRC / "mjcf/mjcf_g1_cross_check.py")
    if "CUROBO_CONTENT_DIR" in os.environ:
        content = Path(os.environ["CUROBO_CONTENT_DIR"])
    else:
        package = importlib.util.find_spec("curobo")
        assert package and package.origin, "Set CUROBO_CONTENT_DIR to the cuRobo content directory"
        content = Path(package.origin).parent / "content"
    report = check.cross_check(content)
    for cfg, expected in zip(check.CONFIGS, [(29, 35, 35, 400), (43, 49, 49, 674)], strict=True):
        result = report["configs"][cfg]
        keys = ("urdf_joints", "cspace_joints", "collision_links", "collision_spheres")
        assert tuple(result[k] for k in keys) == expected
        for metric in ("axis", "joint_range", "effort_range", "sphere_center", "sphere_radius"):
            assert result["max_absolute_error"][metric] == 0
    config, robot = check.sources(content, check.CONFIGS[0])
    path = tmp_path / "g1.xml"
    path.write_bytes(check.fixture(config, robot))
    spec = mjcf.parse_mjcf(path)
    assert check.compare(spec, config, robot)["collision_spheres"] == 400
    joints = {j["name"]: j for j in spec["joints"]}
    knee = joints["left_knee_joint"]
    assert knee["range"] == [-0.087267, 2.8798]
    assert knee["axis"] == [0, 1, 0]
    assert knee["effort_range"] == [-139, 139]
    assert joints["base_j_xtheta"]["range"] == [-16, 16]
    for item in report["asset_mjcf_files"]:
        if item["path"].startswith("assets/robot/g1/"):
            check.compare(mjcf.parse_mjcf(content / item["path"]), config, robot)
    for section, key in (
        ("joints", "axis"),
        ("joints", "range"),
        ("geoms", "size"),
        ("geoms", "pos"),
        ("geoms", "body"),
    ):
        damaged = mjcf.parse_mjcf(path)
        row = damaged[section][0]
        if key == "body":
            row[key] = "world"
        else:
            row[key][0] += 0.01
        with pytest.raises(ValueError):
            check.compare(damaged, config, robot)


def test_fp64_vertical_slider():
    dynamics = _load(SRC / "verification/proof_kit/batched_numpy_inverse_dynamics.py")
    # A vertical prismatic joint supports a 2 kg mass against gravity.
    args = {
        "fixed_transforms": np.stack([np.eye(3, 4)] * 2),
        "link_masses_com": np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]),
        "link_inertias": np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]] * 2),
        "link_map": [-1, 0],
        "joint_map": [-1, 0],
        "joint_map_type": [-1, 2],
        "joint_offset_map": np.array([[1.0, 0.0]] * 2),
    }
    model = dynamics.BatchedInverseDynamics(SimpleNamespace(arguments=args))
    q = np.zeros((3, 1))
    accel = np.array([[-9.81], [0.0], [2.0]])
    force = model.evaluate(q, q, accel)
    assert force.dtype == np.float64
    np.testing.assert_allclose(force, [[0.0], [19.62], [23.62]], rtol=1e-14)
    with pytest.raises(ValueError, match="finite"):
        model.evaluate(q, q, np.full_like(q, np.nan))


def test_frozen_tasks(tmp_path):
    tasks, digests = cuda.load_verified_tasks(TASKS)
    assert digests == DIGESTS
    for name, count in zip(DIGESTS, (32, 24), strict=True):
        starts, goals = tasks[name]["plan_start_q"], tasks[name]["plan_goal_q"]
        assert len(starts) == len(goals) == count
        assert len({(tuple(s), tuple(g)) for s, g in zip(starts, goals, strict=True)}) == count
    for name in (*DIGESTS, "tasks.sha256"):
        shutil.copyfile(TASKS / name, tmp_path / name)
    with (tmp_path / "g1_49dof_tasks_24.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cuda.load_verified_tasks(tmp_path)


def test_summary_includes_unsuccessful_calls():
    rows = [
        {
            "plan_ms": ms,
            "verified_success": [dur is not None],
            "planned_duration_s": dur,
            "graph": {"captures": 0, "fallbacks": 0, "replays": replays},
        }
        for ms, dur, replays in [(10.0, 1.2, 5), (80.0, None, 10), (30.0, 1.6, 8)]
    ]
    summary = cuda.summarize_suite_rows(rows)
    assert (summary["verified_success"], summary["total"]) == (2, 3)
    assert summary["plan_ms"]["mean"] == 40.0
    assert summary["plan_ms"]["p50"] == 30.0
    assert summary["planned_duration_s"]["mean"] == pytest.approx(1.4)
    assert summary["timed_graph"]["replays"] == 23


def test_comparison_tables_and_digest_guard():
    def summary(mean, count):
        return {
            "verified_success": count - 1,
            "total": count,
            "plan_ms": {"mean": mean, "p50": mean / 2, "p95": mean * 3},
            "planned_duration_s": {"mean": 1.25},
        }

    npu = {"source_sha256": DIGESTS, "suites": {}}
    gpu = {"task_sha256": DIGESTS.copy(), "device": "GB10", "suites": {}}
    for dof, count in [(29, 32), (49, 24)]:
        key = f"plan{dof}"
        npu["suites"][key] = {
            "dof": dof,
            "baseline": summary(300, count),
            "optimized": summary(248, count),
        }
        gpu["suites"][key] = {"summary": summary(100, count)}
    rows = compare.build_comparison_rows(npu, gpu)
    assert [row["npu_over_cuda_mean"] for row in rows] == [2.48, 2.48]
    md = compare.render_markdown(rows, "950PR", "GB10")
    tex = compare.render_latex(rows, "950PR", "GB10")
    assert "AscendMotion-Cert+" in md and "2.48×" in md
    assert r"\label{tab:g1_npu_vs_cuda}" in tex and "GB10" in tex
    gpu["task_sha256"]["g1_29dof_tasks_32.json"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compare.build_comparison_rows(npu, gpu)


TABLE = {"name": "table", "pos": [0.4, 0.0, 0.2], "quat": [1, 0, 0, 0], "size": [0.3, 0.4, 0.05]}


def test_trajectory_bundle_integrity(tmp_path):
    data = np.random.default_rng(7).normal(size=(3, 12, 7))
    archive, meta = bundles.save_trajectory_bundle(
        tmp_path,
        "bookshelf:0",
        q=data[0],
        qd=data[1],
        qdd=data[2],
        dt=0.025,
        joint_names=[f"j{i}" for i in range(7)],
        robot="franka.yml",
        payload_kg=3.0,
        payload_link="panda_hand",
        world_obbs=[TABLE],
    )
    arrays, info = bundles.load_trajectory_bundle(meta, verify_hash=True)
    for key, expected in zip(("q", "qd", "qdd"), data, strict=True):
        np.testing.assert_allclose(arrays[key], expected)
    assert info["payload_kg"] == 3.0 and info["world_obbs"] == [TABLE]
    archive.write_bytes(archive.read_bytes() + b"\x00")
    with pytest.raises(ValueError):
        bundles.load_trajectory_bundle(meta, verify_hash=True)


def test_rollout_payload_and_obstacles():
    xml = rollout.build_rollout_mjcf(
        '<mujoco><worldbody><body name="panda_hand"><joint name="j"/></body></worldbody></mujoco>',
        [TABLE, dict(TABLE, name="obs_wall", quat=[0.70710678, 0, 0, 0.70710678])],
        payload={"link": "panda_hand", "mass_kg": 3.0, "half_extents": [0.04] * 3},
    )
    spec = mjcf.parse_mjcf_string(xml)
    payload = next(b for b in spec["bodies"] if b["name"] == "attached_payload")
    assert payload["parent"] == "panda_hand" and payload["inertial"]["mass"] == 3.0
    geoms = {g["name"]: g for g in spec["geoms"]}
    assert {"obs_table", "obs_wall", "payload_geom"} <= geoms.keys()
    for key in ("pos", "size"):
        assert geoms["obs_table"][key] == TABLE[key]


def test_g1_base_and_contact_exclusions():
    model = """<mujoco><worldbody><body name="pelvis"><freejoint name="fj"/></body>
      <body name="hip"/></worldbody><actuator><position joint="fj"/></actuator></mujoco>"""
    fixed = ET.fromstring(
        rollout.prepare_g1_rollout_xml(
            model,
            [TABLE],
            fixed_base=True,
            self_collision_ignore={"pelvis": ["hip"], "hip": ["pelvis"]},
        )
    )
    assert fixed.find(".//freejoint") is None and fixed.find("actuator") is None
    assert fixed.find(".//geom[@name='obs_table']") is not None
    (pair,) = fixed.findall("contact/exclude")
    assert (pair.get("body1"), pair.get("body2")) == ("hip", "pelvis")
    floating = ET.fromstring(
        rollout.prepare_g1_rollout_xml(
            model,
            [TABLE],
            fixed_base=False,
            self_collision_ignore={"pelvis": ["missing", "pelvis"], "world": ["obs_table"]},
        )
    )
    names = {j.get("name") for j in floating.iter("joint")}
    assert {"base_j_x", "base_j_ztheta"} <= names
    assert not floating.findall("contact/exclude")


@pytest.mark.parametrize(
    "error,torque,contacts,passed",
    [
        (0.005, 8.0, 0, True),
        (0.005, 8.0, 2, False),
        (0.005, 16.0, 0, False),
        (0.105, 8.0, 0, False),
        (np.nan, 8.0, 0, False),
    ],
)
def test_rollout_gates(error, torque, contacts, passed):
    state = {
        "q_ref": np.zeros((10, 2)),
        "q_sim": np.full((10, 2), error),
        "tau": np.full((10, 2), torque),
        "unintended_contacts": contacts,
    }
    audit = rollout.evaluate_rollout_audit(state, [10.0, 10.0])
    assert bool(audit["passed"]) == passed
    if passed:
        assert audit["max_torque_ratio"] == pytest.approx(0.8)
    if np.isnan(error):
        assert not audit["finite"]


def test_per_joint_pd_and_contact_fields():
    kp, kd = rollout.compute_per_joint_pd_gains([5.0, 25.0, 120.0, 1e6])
    assert kp.shape == kd.shape == (4,)
    assert kp[0] < kp[2] and kp[3] <= 900.0
    state = {
        "q_ref": np.zeros((6, 2)),
        "q_sim": np.full((6, 2), 0.002),
        "tau": np.full((6, 2), 4.0),
        "obs_count": 1,
        "obs_contacts": 0,
        "self_contacts": 0,
    }
    audit = rollout.evaluate_rollout_audit(state, [10.0, 1e6])
    assert audit["passed"] and audit["max_torque_ratio"] == pytest.approx(0.4)
    for key in ("obs_count", "obs_contacts", "self_contacts"):
        assert audit[key] == state[key]


@pytest.mark.parametrize(
    "directory",
    [SRC / "verification", SRC / "mjcf", BENCH],
    ids=["verification", "mjcf", "benchmarks"],
)
def test_validator_sources(directory):
    private = re.compile(
        r"/(?:Users|dev/shm)/|(?:123\.60|203\.156)\.|blue[a-z]\d+|a\d-\d{3}|(?:model|ascend)(?:arts|cloud)",
        re.IGNORECASE,
    )
    sources = [
        p
        for p in directory.rglob("*")
        if p.suffix in {".py", ".sh", ".cpp", ".h", ".json", ".sha256"}
        and not p.name.startswith("._")
    ]
    assert any(p.suffix == ".py" for p in sources)
    for path in sources:
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            ast.parse(text, filename=str(path))
        assert not private.search(text), path


@pytest.mark.parametrize(
    "name",
    [
        "demo_g1_comparison.gif",
        "perf_waterfall_g1.png",
        "demo_keyframe_g1_29.png",
        "demo_keyframe_g1_49.png",
    ],
)
def test_comparison_assets(name):
    data = (ASSETS / name).read_bytes()
    if name.endswith(".gif"):
        assert data.startswith((b"GIF87a", b"GIF89a")) and data.endswith(b";")
    else:
        assert data.startswith(b"\x89PNG\r\n\x1a\n") and data[-8:-4] == b"IEND"
