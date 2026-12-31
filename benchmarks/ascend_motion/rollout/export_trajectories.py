"""Standardized trajectory bundle saver/loader for MuJoCo rollout auditing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_trajectory_bundle(
    out_dir: Path,
    case_id: str,
    *,
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    dt: float,
    joint_names: Sequence[str],
    robot: str,
    payload_kg: float = 0.0,
    payload_link: str = "",
    world_obbs: Optional[Sequence[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    """Write ``<case_id>.npz`` and ``<case_id>.meta.json`` with SHA-256."""
    safe_id = case_id.replace("/", "__").replace(":", "__")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    q_arr = np.asarray(q, dtype=np.float64)
    qd_arr = np.asarray(qd, dtype=np.float64)
    qdd_arr = np.asarray(qdd, dtype=np.float64)
    if q_arr.ndim != 2 or q_arr.shape != qd_arr.shape or q_arr.shape != qdd_arr.shape:
        raise ValueError(
            f"Expected matching 2D (T, D) arrays, got q={q_arr.shape}, qd={qd_arr.shape}, qdd={qdd_arr.shape}"
        )
    if q_arr.shape[1] != len(joint_names):
        raise ValueError(f"joint_names length {len(joint_names)} != D={q_arr.shape[1]}")
    if dt <= 0 or not np.isfinite(dt):
        raise ValueError(f"Invalid dt={dt}")
    if not (np.isfinite(q_arr).all() and np.isfinite(qd_arr).all() and np.isfinite(qdd_arr).all()):
        raise ValueError("Nonfinite value in trajectory arrays")

    npz_path = out_dir / f"{safe_id}.npz"
    meta_path = out_dir / f"{safe_id}.meta.json"
    np.savez_compressed(npz_path, q=q_arr, qd=qd_arr, qdd=qdd_arr)

    meta: Dict[str, Any] = {
        "case_id": case_id,
        "npz_file": npz_path.name,
        "npz_sha256": _sha256_file(npz_path),
        "steps": int(q_arr.shape[0]),
        "dof": int(q_arr.shape[1]),
        "dt": float(dt),
        "duration_s": float((q_arr.shape[0] - 1) * dt),
        "joint_names": list(joint_names),
        "robot": str(robot),
        "payload_kg": float(payload_kg),
        "payload_link": str(payload_link),
        "world_obbs": list(world_obbs or []),
        "metadata": dict(metadata or {}),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npz_path, meta_path


def load_trajectory_bundle(meta_or_npz: Path, verify_hash: bool = True) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Load a trajectory bundle and verify its SHA-256 digest."""
    path = Path(meta_or_npz)
    if path.suffix == ".npz":
        meta_path = path.with_suffix(".meta.json")
        npz_path = path
    else:
        meta_path = path
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npz_path = meta_path.parent / meta["npz_file"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if verify_hash:
        actual = _sha256_file(npz_path)
        if actual != meta["npz_sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {npz_path.name}: expected {meta['npz_sha256']}, got {actual}"
            )
    with np.load(npz_path) as data:
        arrays = {k: np.asarray(data[k], dtype=np.float64) for k in ("q", "qd", "qdd")}
    return arrays, meta
