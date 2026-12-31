"""MuJoCo / MuJoCo-Warp physics rollout validator and video frame renderer.

Pure-Python scene injection (``build_rollout_mjcf``) and fail-closed auditing
(``evaluate_rollout_audit``) run anywhere with only ``numpy`` and the standard
library. Executing rollouts requires ``mujoco`` (``--backend mujoco``) or
``mujoco_warp`` + ``warp`` (``--backend mjwarp``).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _fmt_vec(values: Sequence[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def _box_diag_inertia(mass: float, half_extents: Sequence[float]) -> List[float]:
    hx, hy, hz = (float(x) for x in half_extents)
    lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
    ix = mass * (ly * ly + lz * lz) / 12.0
    iy = mass * (lx * lx + lz * lz) / 12.0
    iz = mass * (lx * lx + ly * ly) / 12.0
    return [ix, iy, iz]


def build_rollout_mjcf(
    base_mjcf_xml: str,
    world_obbs: Sequence[Dict[str, Any]],
    payload: Optional[Dict[str, Any]] = None,
) -> str:
    """Inject static OBB obstacles and an optional rigid payload into an MJCF XML string.

    Each OBB dict expects ``{"name": str, "pos": [x,y,z], "quat": [w,x,y,z], "size": [hx,hy,hz]}``
    (half-extents in meters). Injected obstacle geoms receive an ``obs_`` prefix
    with ``contype="1" conaffinity="1"`` so contact audits can classify them
    deterministically.

    Optional ``payload`` expects ``{"link": str, "mass_kg": float}`` plus
    optional ``pos``, ``quat``, ``half_extents`` (default ``[0.04, 0.04, 0.04]``).
    """
    root = ET.fromstring(base_mjcf_xml)
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("MJCF missing <worldbody> element")

    for i, obb in enumerate(world_obbs):
        raw_name = str(obb.get("name", f"box_{i}"))
        geom_name = raw_name if raw_name.startswith("obs_") else f"obs_{raw_name}"
        pos = obb.get("pos", [0.0, 0.0, 0.0])
        quat = obb.get("quat", [1.0, 0.0, 0.0, 0.0])
        size = obb["size"]
        if len(pos) != 3 or len(quat) != 4 or len(size) != 3:
            raise ValueError(f"Invalid OBB geometry for {geom_name}")
        if any(float(s) <= 0.0 or not np.isfinite(s) for s in size):
            raise ValueError(f"OBB half-extents must be finite and positive for {geom_name}")
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": geom_name,
                "type": "box",
                "pos": _fmt_vec(pos),
                "quat": _fmt_vec(quat),
                "size": _fmt_vec(size),
                "contype": "1",
                "conaffinity": "1",
                "rgba": "0.75 0.35 0.25 0.85",
            },
        )

    if payload is not None and float(payload.get("mass_kg", 0.0)) > 0.0:
        target_link = str(payload["link"])
        mass_kg = float(payload["mass_kg"])
        pos = payload.get("pos", [0.0, 0.0, 0.0])
        quat = payload.get("quat", [1.0, 0.0, 0.0, 0.0])
        half_ext = payload.get("half_extents", [0.04, 0.04, 0.04])
        if len(half_ext) != 3 or any(float(h) <= 0.0 for h in half_ext):
            raise ValueError("Payload half_extents must be 3 positive numbers")
        parent = next(
            (b for b in root.iter("body") if b.attrib.get("name") == target_link),
            None,
        )
        if parent is None:
            raise ValueError(f"Payload attachment link {target_link!r} not found in MJCF")
        pbody = ET.SubElement(
            parent,
            "body",
            {"name": "attached_payload", "pos": _fmt_vec(pos), "quat": _fmt_vec(quat)},
        )
        diag = _box_diag_inertia(mass_kg, half_ext)
        ET.SubElement(
            pbody,
            "inertial",
            {"pos": "0 0 0", "mass": f"{mass_kg:.9g}", "diaginertia": _fmt_vec(diag)},
        )
        ET.SubElement(
            pbody,
            "geom",
            {
                "name": "payload_geom",
                "type": "box",
                "size": _fmt_vec(half_ext),
                "contype": "1",
                "conaffinity": "1",
                "rgba": "0.2 0.55 0.85 0.9",
            },
        )

    return ET.tostring(root, encoding="unicode")


def compute_per_joint_pd_gains(
    torque_limits: Sequence[float],
    kp_scale: float = 6.0,
    kd_ratio: float = 0.08,
    kp_min: float = 40.0,
    kp_max: float = 900.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale per-joint PD gains proportionally to each actuator's torque limit.

    Virtual/unconstrained joints (limit >= 1e5) receive stiff virtual-base gains
    capped at ``kp_max``, while real physical joints scale smoothly with their
    actuator limit so small wrist/finger actuators avoid aggressive saturation.
    """
    lim = np.asarray(torque_limits, dtype=np.float64)
    if lim.ndim != 1 or np.any(~np.isfinite(lim)) or np.any(lim <= 0.0):
        raise ValueError("torque_limits must be a 1D vector of finite positive values")
    kp = np.clip(kp_scale * lim, kp_min, kp_max)
    kd = np.clip(kd_ratio * kp, 2.0, 120.0)
    return kp, kd


def prepare_g1_rollout_xml(
    base_mjcf_xml: str,
    world_obbs: Sequence[Dict[str, Any]],
    *,
    fixed_base: bool,
    payload: Optional[Dict[str, Any]] = None,
    base_z: float = 0.8,
    width: int = 1280,
    height: int = 720,
    strip_actuators: bool = True,
    self_collision_ignore: Optional[Dict[str, Sequence[str]]] = None,
) -> str:
    """Build a rollout MJCF with injected OBBs, clean base joints, and 1280x720 visuals."""
    xml_text = build_rollout_mjcf(base_mjcf_xml, world_obbs, payload=payload)
    root = ET.fromstring(xml_text)

    if strip_actuators:
        for tag in ("actuator", "keyframe"):
            for el in list(root.findall(tag)):
                root.remove(el)

    pelvis = next((b for b in root.iter("body") if b.attrib.get("name") == "pelvis"), None)
    if pelvis is not None:
        fj = pelvis.find("freejoint")
        if fixed_base:
            if fj is not None:
                pelvis.remove(fj)
            pelvis.set("pos", f"0 0 {float(base_z):.9g}")
        elif fj is not None:
            idx = list(pelvis).index(fj)
            pelvis.remove(fj)
            pelvis.set("pos", "0 0 0")
            virtual_joints = [
                ("base_j_x", "slide", "1 0 0"),
                ("base_j_y", "slide", "0 1 0"),
                ("base_j_z", "slide", "0 0 1"),
                ("base_j_xtheta", "hinge", "1 0 0"),
                ("base_j_ytheta", "hinge", "0 1 0"),
                ("base_j_ztheta", "hinge", "0 0 1"),
            ]
            for offset, (jname, jtype, axis) in enumerate(virtual_joints):
                j_el = ET.Element(
                    "joint",
                    {
                        "name": jname,
                        "type": jtype,
                        "axis": axis,
                        "armature": "0",
                        "damping": "0",
                        "frictionloss": "0",
                    },
                )
                pelvis.insert(idx + offset, j_el)

    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(int(width)))
    glob.set("offheight", str(int(height)))
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", "0.45 0.45 0.45")
    headlight.set("diffuse", "0.65 0.65 0.65")

    worldbody = root.find("worldbody")
    if worldbody is not None:
        if worldbody.find("light") is None:
            ET.SubElement(
                worldbody,
                "light",
                {
                    "pos": "2.5 -2.5 3.5",
                    "dir": "-0.5 0.5 -0.8",
                    "diffuse": "0.9 0.9 0.9",
                    "specular": "0.3 0.3 0.3",
                },
            )
            ET.SubElement(
                worldbody,
                "light",
                {
                    "pos": "-2.5 2.0 2.5",
                    "dir": "0.5 -0.4 -0.7",
                    "diffuse": "0.45 0.45 0.5",
                    "specular": "0.1 0.1 0.1",
                },
            )
        if worldbody.find("camera[@name='audit_cam']") is None:
            ET.SubElement(
                worldbody,
                "camera",
                {
                    "name": "audit_cam",
                    "pos": "2.4 -2.2 1.45",
                    "xyaxes": "0.68 0.73 0 -0.27 0.25 0.93",
                },
            )

    if self_collision_ignore:
        body_names = {b.attrib["name"] for b in root.iter("body") if "name" in b.attrib}
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        existing = {
            tuple(sorted((el.attrib.get("body1", ""), el.attrib.get("body2", ""))))
            for el in contact.findall("exclude")
        }
        for b1, others in self_collision_ignore.items():
            if b1 not in body_names:
                continue
            for b2 in others:
                if b2 not in body_names or b1 == b2:
                    continue
                pair = tuple(sorted((b1, b2)))
                if pair in existing:
                    continue
                existing.add(pair)
                ET.SubElement(contact, "exclude", {"body1": pair[0], "body2": pair[1]})

    return ET.tostring(root, encoding="unicode")


def evaluate_rollout_audit(
    trace: Dict[str, Any],
    torque_limits: Sequence[float],
    max_joint_err_limit_rad: float = 0.05,
    max_torque_ratio_limit: float = 1.0,
) -> Dict[str, Any]:
    """Fail-closed physics audit for a executed trajectory rollout trace."""
    q_ref = np.asarray(trace["q_ref"], dtype=np.float64)
    q_sim = np.asarray(trace["q_sim"], dtype=np.float64)
    tau = np.asarray(trace["tau"], dtype=np.float64)
    lim = np.asarray(torque_limits, dtype=np.float64)

    if q_ref.shape != q_sim.shape or q_ref.shape != tau.shape or q_ref.ndim != 2:
        raise ValueError(
            f"Trace shape mismatch: q_ref={q_ref.shape}, q_sim={q_sim.shape}, tau={tau.shape}"
        )
    if lim.shape != (q_ref.shape[1],) or np.any(lim <= 0.0):
        raise ValueError("torque_limits must match DoF and be strictly positive")

    finite = bool(
        np.isfinite(q_ref).all() and np.isfinite(q_sim).all() and np.isfinite(tau).all()
    )
    if not finite:
        return {
            "finite": False,
            "unintended_contacts": int(trace.get("unintended_contacts", 0)),
            "max_torque_ratio": float("inf"),
            "max_joint_err_rad": float("inf"),
            "rms_joint_err_rad": float("inf"),
            "passed": False,
            "failure_reasons": ["nonfinite_state_or_torque"],
        }

    err = np.abs(q_sim - q_ref)
    max_err = float(np.max(err))
    rms_err = float(np.sqrt(np.mean(err * err)))
    physical_mask = lim < 1e5
    if np.any(physical_mask):
        max_tau_ratio = float(np.max(np.abs(tau[:, physical_mask]) / lim[physical_mask].reshape(1, -1)))
    else:
        max_tau_ratio = float(np.max(np.abs(tau) / lim.reshape(1, -1)))
    obs_contacts = int(trace.get("obs_contacts", 0))
    self_contacts = int(trace.get("self_contacts", 0))
    if "unintended_contacts" in trace:
        contacts = int(trace["unintended_contacts"])
    else:
        contacts = obs_contacts + self_contacts

    reasons: List[str] = []
    if contacts > 0:
        reasons.append(f"unintended_contacts={contacts}")
    if max_tau_ratio > max_torque_ratio_limit:
        reasons.append(f"max_torque_ratio={max_tau_ratio:.4f}>{max_torque_ratio_limit:.4f}")
    if max_err > max_joint_err_limit_rad:
        reasons.append(f"max_joint_err_rad={max_err:.5f}>{max_joint_err_limit_rad:.5f}")

    return {
        "finite": True,
        "obs_count": int(trace.get("obs_count", 0)),
        "obs_contacts": obs_contacts,
        "self_contacts": self_contacts,
        "unintended_contacts": contacts,
        "max_torque_ratio": max_tau_ratio,
        "max_joint_err_rad": max_err,
        "rms_joint_err_rad": rms_err,
        "passed": len(reasons) == 0,
        "failure_reasons": reasons,
    }


def _encode_video(frame_dir: Path, video_out: Path, fps: int = 30) -> None:
    video_out.parent.mkdir(parents=True, exist_ok=True)
    frames = sorted(frame_dir.glob("frame_*.png"))
    if not frames:
        raise RuntimeError(f"No frames rendered in {frame_dir}")
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(str(video_out), fps=fps) as writer:
            for fp in frames:
                writer.append_data(imageio.imread(fp))
        return
    except ImportError:
        pass
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%05d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_out),
    ]
    subprocess.run(cmd, check=True)


def run_mujoco_rollout(
    base_mjcf_path: Path,
    bundle_path: Path,
    *,
    backend: str = "mujoco",
    substeps: int = 10,
    kp: float = 200.0,
    kd: float = 20.0,
    render_dir: Optional[Path] = None,
    video_out: Optional[Path] = None,
    width: int = 1280,
    height: int = 720,
) -> Dict[str, Any]:
    """Execute a closed-loop PD + inverse-dynamics rollout audit in MuJoCo or MuJoCo-Warp."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_trajectories import load_trajectory_bundle

    arrays, meta = load_trajectory_bundle(bundle_path)
    payload = (
        {"link": meta["payload_link"], "mass_kg": meta["payload_kg"]}
        if float(meta.get("payload_kg", 0.0)) > 0.0 and meta.get("payload_link")
        else None
    )
    scene_xml = build_rollout_mjcf(
        base_mjcf_path.read_text(encoding="utf-8"),
        meta.get("world_obbs", []),
        payload=payload,
    )

    if backend == "mjwarp":
        try:
            import mujoco  # noqa: F401
            import mujoco_warp  # noqa: F401
            import warp  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo-Warp backend requires `mujoco`, `warp` (Ascend or CUDA build), "
                "and `mujoco_warp` installed."
            ) from exc
        raise NotImplementedError(
            "Batch MuJoCo-Warp rollout hook is staged; run `--backend mujoco` for single-trajectory "
            "CPU physics validation and video rendering."
        )

    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "CPU rollout validation requires `mujoco` (`pip install mujoco`)."
        ) from exc

    model = mujoco.MjModel.from_xml_string(scene_xml)
    data = mujoco.MjData(model)
    dt = float(meta["dt"])
    model.opt.timestep = dt / float(substeps)

    q_ref, qd_ref, qdd_ref = arrays["q"], arrays["qd"], arrays["qdd"]
    joint_names = meta["joint_names"]
    qpos_idx = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names])
    dof_idx = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in joint_names])
    torque_limits = np.array([
        max(abs(float(model.jnt_actfrcrange[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 0])),
            abs(float(model.jnt_actfrcrange[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n), 1])))
        for n in joint_names
    ], dtype=np.float64)
    torque_limits = np.where(torque_limits > 0.0, torque_limits, 1e6)

    data.qpos[qpos_idx] = q_ref[0]
    data.qvel[dof_idx] = qd_ref[0]
    mujoco.mj_forward(model, data)

    renderer = None
    if render_dir is not None:
        render_dir.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=height, width=width)
        import imageio.v2 as imageio

    q_sim = np.zeros_like(q_ref)
    tau_log = np.zeros_like(q_ref)
    unintended_contacts = 0
    geom_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(model.ngeom)]

    for t in range(q_ref.shape[0]):
        q_sim[t] = data.qpos[qpos_idx]
        if renderer is not None:
            renderer.update_scene(data)
            imageio.imwrite(render_dir / f"frame_{t:05d}.png", renderer.render())
        if t == q_ref.shape[0] - 1:
            tau_log[t] = tau_log[t - 1] if t > 0 else 0.0
            break
        for _ in range(substeps):
            data.qacc[:] = 0.0
            data.qacc[dof_idx] = qdd_ref[t]
            mujoco.mj_inverse(model, data)
            ff = data.qfrc_inverse[dof_idx].copy()
            tau = ff + kp * (q_ref[t] - data.qpos[qpos_idx]) + kd * (qd_ref[t] - data.qvel[dof_idx])
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[dof_idx] = np.clip(tau, -torque_limits, torque_limits)
            mujoco.mj_step(model, data)
            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                if con.dist < -1e-4:
                    g1, g2 = geom_names[con.geom1], geom_names[con.geom2]
                    if g1.startswith("obs_") or g2.startswith("obs_"):
                        unintended_contacts += 1
                    elif not (g1 == "payload_geom" or g2 == "payload_geom"):
                        unintended_contacts += 1
        tau_log[t] = data.qfrc_applied[dof_idx]

    if renderer is not None:
        renderer.close()
    if render_dir is not None and video_out is not None:
        _encode_video(render_dir, video_out, fps=max(1, int(round(1.0 / dt))))

    audit = evaluate_rollout_audit(
        {
            "q_ref": q_ref,
            "q_sim": q_sim,
            "tau": tau_log,
            "unintended_contacts": unintended_contacts,
        },
        torque_limits=torque_limits,
    )
    return {"case_id": meta["case_id"], "backend": backend, "audit": audit}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MuJoCo / MuJoCo-Warp rollout validator")
    ap.add_argument("--mjcf", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--backend", choices=("mujoco", "mjwarp"), default="mujoco")
    ap.add_argument("--substeps", type=int, default=10)
    ap.add_argument("--kp", type=float, default=200.0)
    ap.add_argument("--kd", type=float, default=20.0)
    ap.add_argument("--render-dir", type=Path, default=None)
    ap.add_argument("--video-out", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    result = run_mujoco_rollout(
        args.mjcf,
        args.bundle,
        backend=args.backend,
        substeps=args.substeps,
        kp=args.kp,
        kd=args.kd,
        render_dir=args.render_dir,
        video_out=args.video_out,
    )
    txt = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if result["audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
