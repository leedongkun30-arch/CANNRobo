"""OBB-DeepSets neural path seed predictor for AscendMotion Stage 1 direct routing.

Predicts ``n_seeds`` (default 8) interior B-spline control knot sequences from a permutation-invariant
set of oriented bounding box features ``[M, 7]`` (center, half-extents, enable flag) and endpoint
joint states ``[q_start, q_goal]``. Every predicted candidate is strictly gated downstream by the
exact continuous Stage 3 Lipschitz verifier before acceptance.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


def quat_wxyz_to_rotmat_np(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float32)
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )


def parse_obbs_and_feats_np(obs_dict: dict | None, max_m: int = 32):
    """Parse cuboid/cylinder obstacles into padded OBB transforms and 7D DeepSets features."""
    r_invs, t_invs, halfs, enables, feats = [], [], [], [], []
    if obs_dict:
        for key, items in obs_dict.items():
            vals = items.values() if isinstance(items, dict) else items
            if key == "cuboid":
                for it in vals:
                    pose, dims = it["pose"], it["dims"]
                    rot = quat_wxyz_to_rotmat_np(pose[3], pose[4], pose[5], pose[6])
                    rt = rot.T
                    trans = np.array(pose[:3], dtype=np.float32)
                    half = 0.5 * np.array(dims, dtype=np.float32)
                    r_invs.append(rt)
                    t_invs.append(-(rt @ trans))
                    halfs.append(half)
                    enables.append(1.0)
                    feats.append(np.array([trans[0], trans[1], trans[2], half[0], half[1], half[2], 1.0], dtype=np.float32))
            elif key == "cylinder":
                for it in vals:
                    pose = it["pose"]
                    rad, height = float(it["radius"]), float(it["height"])
                    rot = quat_wxyz_to_rotmat_np(pose[3], pose[4], pose[5], pose[6])
                    rt = rot.T
                    trans = np.array(pose[:3], dtype=np.float32)
                    half = np.array([rad, rad, 0.5 * height], dtype=np.float32)
                    r_invs.append(rt)
                    t_invs.append(-(rt @ trans))
                    halfs.append(half)
                    enables.append(1.0)
                    feats.append(np.array([trans[0], trans[1], trans[2], half[0], half[1], half[2], 1.0], dtype=np.float32))

    n_live = min(len(enables), max_m)
    r_pad = np.broadcast_to(np.eye(3, dtype=np.float32), (max_m, 3, 3)).copy()
    t_pad = np.zeros((max_m, 3), dtype=np.float32)
    h_pad = np.ones((max_m, 3), dtype=np.float32)
    e_pad = np.zeros((max_m,), dtype=np.float32)
    f_pad = np.zeros((max_m, 7), dtype=np.float32)
    for idx in range(n_live):
        r_pad[idx] = r_invs[idx]
        t_pad[idx] = t_invs[idx]
        h_pad[idx] = halfs[idx]
        e_pad[idx] = enables[idx]
        f_pad[idx] = feats[idx]
    return r_pad, t_pad, h_pad, e_pad, f_pad, n_live


class OBBDeepSetsV2(nn.Module):
    """Permutation-invariant OBB encoder with multi-seed waypoint residual head.

    Default configuration (``hid=256, n_seeds=8, k_ctrl=4, dof=7``) has ``168,800`` parameters
    (336 KB in FP16) and executes in ``21.93 us`` under Ascend 950PR NPUGraph replay.
    """

    def __init__(self, hid: int = 256, n_seeds: int = 8, k_ctrl: int = 4, dof: int = 7):
        super().__init__()
        self.n_seeds = int(n_seeds)
        self.k_ctrl = int(k_ctrl)
        self.dof = int(dof)
        out_dim = self.n_seeds * self.k_ctrl * self.dof
        self.enc = nn.Sequential(
            nn.Linear(7, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + 2 * self.dof, hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.GELU(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, obbs: torch.Tensor, qg: torch.Tensor) -> torch.Tensor:
        if obbs.ndim == 2:
            feat = self.enc(obbs).amax(dim=0, keepdim=True)
            return self.head(torch.cat([feat, qg], dim=-1)).view(self.n_seeds, self.k_ctrl, self.dof)
        feat = self.enc(obbs).amax(dim=1)
        return self.head(torch.cat([feat, qg], dim=-1)).view(-1, self.n_seeds, self.k_ctrl, self.dof)


def build_interp_matrices(k_ctrl: int, h_eval: int, device: torch.device | str = "cpu"):
    """Build piecewise-linear interpolation matrices mapping ``k_ctrl`` knots + 2 endpoints to ``h_eval`` states."""
    u = np.linspace(0.0, 1.0, h_eval, dtype=np.float32) * (k_ctrl + 1)
    m_int = np.zeros((h_eval, k_ctrl), dtype=np.float32)
    m_end = np.zeros((h_eval, 2), dtype=np.float32)
    for h, s in enumerate(u):
        i0 = min(int(math.floor(s)), k_ctrl)
        i1 = i0 + 1
        w1 = float(s - i0)
        w0 = 1.0 - w1
        for idx, w in ((i0, w0), (i1, w1)):
            if idx == 0:
                m_end[h, 0] += w
            elif idx == k_ctrl + 1:
                m_end[h, 1] += w
            else:
                m_int[h, idx - 1] += w
    return (
        torch.from_numpy(m_int).to(device).contiguous(),
        torch.from_numpy(m_end).to(device).contiguous(),
    )


def build_heuristic_arch_offsets(k_ctrl: int, n_total: int = 8, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build deterministic sinusoidal arch offsets for hybrid heuristic + neural Stage 1 seeding."""
    arch = torch.sin(torch.linspace(0.0, math.pi, k_ctrl + 2, device=device)[1:-1])[:, None]
    dirs = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -0.55, 0.0, 0.45, 0.0, 0.0, 0.0],
        [0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -0.85, 0.0, 0.70, 0.0, 0.0, 0.0],
        [0.80, -0.45, 0.0, 0.35, 0.0, 0.0, 0.0],
        [-0.80, -0.45, 0.0, 0.35, 0.0, 0.0, 0.0],
        [0.0, 0.40, 0.0, -0.55, 0.0, 0.0, 0.0],
    ]
    return torch.stack(
        [arch * torch.tensor(dirs[i], device=device, dtype=torch.float32)[None, :] for i in range(n_total)],
        dim=0,
    ).contiguous()


def path_length(u_knots: torch.Tensor, q_start: torch.Tensor, q_goal: torch.Tensor) -> torch.Tensor:
    """Return joint-space polyline length for batched interior knots ``[B, K, D]``."""
    batch = u_knots.shape[0]
    qs = q_start.view(1, 1, -1).expand(batch, 1, -1)
    qg = q_goal.view(1, 1, -1).expand(batch, 1, -1)
    full = torch.cat([qs, u_knots, qg], dim=1)
    return (full[:, 1:, :] - full[:, :-1, :]).norm(dim=-1).sum(dim=-1)
