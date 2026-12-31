"""Phase 2.5: 3-State Flat Multi-Res Octree + Offline Pose Bitmask AND + 2-Tier Homotopy Gating."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl

WS_MIN = -1.0
WS_MAX = 1.0
WS_SPAN = 2.0
RES1 = 16
DX1 = WS_SPAN / RES1  # 0.125 m
N_VOX1 = RES1 ** 3    # 4096
N_WORDS1 = N_VOX1 // 64  # 64 int64 words
RES2 = 32
DX2 = WS_SPAN / RES2  # 0.0625 m
N_VOX2 = RES2 ** 3    # 32768


@triton.jit
def _octree_rasterize_both_kernel(
    pack_ptr,          # [O, 24]
    count_ptr,         # [1] int32
    olayer_ptr,        # [O] int32
    full_layer16_ptr,  # [4096] int32 (OR of layers strictly containing 16^3 cell)
    any_occ16_ptr,     # [4096] int32 (1 if any enabled box overlaps 16^3 cell)
    full_layer32_ptr,  # [32768] int32 (OR of layers strictly containing 32^3 cell)
    O: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Fused Level-1 (16^3) + Level-2 (32^3) 3-state Octree rasterizer (100% conservative)."""
    pid = tl.program_id(0)
    v2 = pid * BLOCK_V + tl.arange(0, BLOCK_V)
    mask2 = v2 < 32768

    iz2 = v2 & 31
    iy2 = (v2 >> 5) & 31
    ix2 = v2 >> 10
    cx2 = -1.0 + (ix2.to(tl.float32) + 0.5) * 0.0625
    cy2 = -1.0 + (iy2.to(tl.float32) + 0.5) * 0.0625
    cz2 = -1.0 + (iz2.to(tl.float32) + 0.5) * 0.0625
    hs2 = 0.03125

    full32 = tl.zeros([BLOCK_V], dtype=tl.int32)

    # First 4096 indices also rasterize Level-1 16^3 cells in the same pass!
    do_l1 = pid * BLOCK_V < 4096
    v1 = pid * BLOCK_V + tl.arange(0, BLOCK_V)
    mask1 = v1 < 4096
    iz1 = v1 & 15
    iy1 = (v1 >> 4) & 15
    ix1 = v1 >> 8
    cx1 = -1.0 + (ix1.to(tl.float32) + 0.5) * 0.125
    cy1 = -1.0 + (iy1.to(tl.float32) + 0.5) * 0.125
    cz1 = -1.0 + (iz1.to(tl.float32) + 0.5) * 0.125
    hs1 = 0.0625
    full16 = tl.zeros([BLOCK_V], dtype=tl.int32)
    any16 = tl.zeros([BLOCK_V], dtype=tl.int32)

    nb_live = tl.minimum(tl.load(count_ptr), O)
    for box in range(0, nb_live):
        b_off = box * 24
        en_f = tl.load(pack_ptr + b_off + 15)
        if en_f > 0.5:
            r00 = tl.load(pack_ptr + b_off + 0); r01 = tl.load(pack_ptr + b_off + 1); r02 = tl.load(pack_ptr + b_off + 2)
            r10 = tl.load(pack_ptr + b_off + 3); r11 = tl.load(pack_ptr + b_off + 4); r12 = tl.load(pack_ptr + b_off + 5)
            r20 = tl.load(pack_ptr + b_off + 6); r21 = tl.load(pack_ptr + b_off + 7); r22 = tl.load(pack_ptr + b_off + 8)
            tx = tl.load(pack_ptr + b_off + 9); ty = tl.load(pack_ptr + b_off + 10); tz = tl.load(pack_ptr + b_off + 11)
            hx = tl.load(pack_ptr + b_off + 12); hy = tl.load(pack_ptr + b_off + 13); hz = tl.load(pack_ptr + b_off + 14)
            layer = tl.load(olayer_ptr + box)

            arx = tl.abs(r00) + tl.abs(r01) + tl.abs(r02)
            ary = tl.abs(r10) + tl.abs(r11) + tl.abs(r12)
            arz = tl.abs(r20) + tl.abs(r21) + tl.abs(r22)

            # Level 2: 32^3 strict full containment
            lx2 = r00 * cx2 + r01 * cy2 + r02 * cz2 + tx
            ly2 = r10 * cx2 + r11 * cy2 + r12 * cz2 + ty
            lz2 = r20 * cx2 + r21 * cy2 + r22 * cz2 + tz
            in_full32 = (
                (tl.abs(lx2) + arx * hs2 <= hx)
                & (tl.abs(ly2) + ary * hs2 <= hy)
                & (tl.abs(lz2) + arz * hs2 <= hz)
            )
            full32 = tl.where(in_full32, full32 | layer, full32)

            # Level 1: 16^3 full containment & conservative any-overlap
            if do_l1:
                lx1 = r00 * cx1 + r01 * cy1 + r02 * cz1 + tx
                ly1 = r10 * cx1 + r11 * cy1 + r12 * cz1 + ty
                lz1 = r20 * cx1 + r21 * cy1 + r22 * cz1 + tz
                in_full16 = (
                    (tl.abs(lx1) + arx * hs1 <= hx)
                    & (tl.abs(ly1) + ary * hs1 <= hy)
                    & (tl.abs(lz1) + arz * hs1 <= hz)
                )
                in_any16 = (
                    (tl.abs(lx1) - arx * hs1 <= hx)
                    & (tl.abs(ly1) - ary * hs1 <= hy)
                    & (tl.abs(lz1) - arz * hs1 <= hz)
                )
                full16 = tl.where(in_full16, full16 | layer, full16)
                any16 = tl.where(in_any16, 1, any16)

    tl.store(full_layer32_ptr + v2, full32, mask=mask2)
    if do_l1:
        tl.store(full_layer16_ptr + v1, full16, mask=mask1)
        tl.store(any_occ16_ptr + v1, any16, mask=mask1)


@triton.jit
def _octree_pack_bitmask16_kernel(
    full_layer16_ptr,  # [4096] int32
    any_occ16_ptr,     # [4096] int32
    pow2_ptr,          # [64] int64
    out_full_bits_ptr, # [64] int64
    out_any_bits_ptr,  # [64] int64
):
    """Pack 4096 voxel flags into 64 int64 bitmask words (one CTA per word)."""
    w = tl.program_id(0)
    b = tl.arange(0, 64)
    idx = w * 64 + b
    bits = tl.load(pow2_ptr + b)
    fl = tl.load(full_layer16_ptr + idx)
    ao = tl.load(any_occ16_ptr + idx)
    f_word = tl.sum(tl.where(fl != 0, bits, tl.zeros([64], dtype=tl.int64)), axis=0)
    a_word = tl.sum(tl.where(ao != 0, bits, tl.zeros([64], dtype=tl.int64)), axis=0)
    tl.store(out_full_bits_ptr + w, f_word)
    tl.store(out_any_bits_ptr + w, a_word)


@triton.jit
def _octree_prune_sbh_kernel(
    sph_xyz_ptr,       # [3, S, B*H]
    radii_ptr,         # [S]
    smask_ptr,         # [S] int32
    full_layer32_ptr,  # [32768] int32
    out_prune_ptr,     # [B] int32 (1 if pruned, 0 if must check exact OBB)
    B,
    H: tl.constexpr,
    S: tl.constexpr,
    USE_MASK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Conservative 3-state candidate pre-pruner:
    Sets out_prune_ptr[b] = 1 ONLY IF some robot sphere center (rad >= 0) lands strictly
    inside a 32^3 full_occ voxel matching its layer mask -> 100.0% Recall guarantee!
    """
    b = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    mh = h < H
    bh = B * H
    sn = S * bh
    hit_any = 0
    for s_id in range(0, S):
        rad = tl.load(radii_ptr + s_id)
        if rad >= 0.0:
            smask_s = -1
            if USE_MASK:
                smask_s = tl.load(smask_ptr + s_id)
            off = s_id * bh + b * H + h
            px = tl.load(sph_xyz_ptr + 0 * sn + off, mask=mh, other=99.0)
            py = tl.load(sph_xyz_ptr + 1 * sn + off, mask=mh, other=99.0)
            pz = tl.load(sph_xyz_ptr + 2 * sn + off, mask=mh, other=99.0)
            in_ws = (
                mh
                & (px >= -1.0) & (px < 1.0)
                & (py >= -1.0) & (py < 1.0)
                & (pz >= -1.0) & (pz < 1.0)
            )
            ix = tl.maximum(tl.minimum(tl.floor((px + 1.0) * 16.0).to(tl.int32), 31), 0)
            iy = tl.maximum(tl.minimum(tl.floor((py + 1.0) * 16.0).to(tl.int32), 31), 0)
            iz = tl.maximum(tl.minimum(tl.floor((pz + 1.0) * 16.0).to(tl.int32), 31), 0)
            vidx = (ix << 10) + (iy << 5) + iz
            occ = tl.load(full_layer32_ptr + vidx, mask=in_ws, other=0)
            coll = in_ws & ((occ & smask_s) != 0)
            if tl.sum(coll.to(tl.int32), 0) > 0:
                hit_any = 1
    tl.store(out_prune_ptr + b, hit_any)


class NPUOctree3State:
    """Zero-cache 3-State Multi-Res Octree (16^3 + 32^3) + Offline 4,096 Pose Bitmask Bank on NPU."""

    def __init__(self, device: torch.device, max_boxes: int = 128):
        self.device = device
        self.max_boxes = int(max_boxes)
        self.full_layer16 = torch.zeros((N_VOX1,), device=device, dtype=torch.int32)
        self.any_occ16 = torch.zeros((N_VOX1,), device=device, dtype=torch.int32)
        self.full_layer32 = torch.zeros((N_VOX2,), device=device, dtype=torch.int32)
        self.world_full_bits = torch.zeros((N_WORDS1,), device=device, dtype=torch.int64)
        self.world_any_bits = torch.zeros((N_WORDS1,), device=device, dtype=torch.int64)
        # Signed int64 power-of-2 LUT (bit 63 = -2^63 via uint64 view)
        p2_u64 = np.uint64(1) << np.arange(64, dtype=np.uint64)
        self.pow2_i64 = torch.from_numpy(p2_u64.view(np.int64)).to(device=device).contiguous()
        self.zeros64 = torch.zeros((1, N_WORDS1), device=device, dtype=torch.int64)

    def build_zero_cache(self, pack_buf: torch.Tensor, count_i32: torch.Tensor, olayer_i32: Optional[torch.Tensor], O: int):
        """Time-inside-query Zero-Cache rasterizer from live cuboid pack_buf [1, O, 24]."""
        ol = olayer_i32 if olayer_i32 is not None else torch.ones((O,), device=self.device, dtype=torch.int32)
        pb = pack_buf.reshape(-1)
        block_v = 256
        grid_v = (triton.cdiv(N_VOX2, block_v),)
        _octree_rasterize_both_kernel[grid_v](
            pb, count_i32, ol,
            self.full_layer16, self.any_occ16, self.full_layer32,
            O=O, BLOCK_V=block_v,
        )
        _octree_pack_bitmask16_kernel[(N_WORDS1,)](
            self.full_layer16, self.any_occ16, self.pow2_i64,
            self.world_full_bits, self.world_any_bits,
        )

    def filter_pose_bank(self, pose_mask_i64: torch.Tensor):
        """Bitwise Pose-World AND on NPU (returns strict-free and non-interior-free masks)."""
        # Native torch.bitwise_and on NPU int64 [P, 64] & [1, 64]
        and_any = torch.bitwise_and(pose_mask_i64, self.world_any_bits.unsqueeze(0))
        free_any = torch.eq(and_any, 0).all(dim=-1)
        and_full = torch.bitwise_and(pose_mask_i64, self.world_full_bits.unsqueeze(0))
        free_full = torch.eq(and_full, 0).all(dim=-1)
        return free_any, free_full

    def prune_candidates(
        self,
        sph_xyz_sbh: torch.Tensor,
        radii: torch.Tensor,
        smask_i32: Optional[torch.Tensor],
        B: int,
        H: int,
        S: int,
        out_prune_i32: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if out_prune_i32 is None:
            out_prune_i32 = torch.empty((B,), device=self.device, dtype=torch.int32)
        use_mask = smask_i32 is not None
        sm = smask_i32 if use_mask else radii.view(torch.int32)
        bh_blk = triton.next_power_of_2(max(H, 16))
        _octree_prune_sbh_kernel[(B,)](
            sph_xyz_sbh, radii, sm, self.full_layer32, out_prune_i32,
            B, H=H, S=S, USE_MASK=use_mask, BLOCK_H=bh_blk,
        )
        return out_prune_i32


def build_or_load_pose_bank(
    bank_path: Path,
    rm,
    sf_cost,
    device: torch.device,
    num_poses: int = 4096,
    seed: int = 202612,
) -> dict:
    """Build (or load) 4,096 self-collision-free Franka pose bitmask bank via batched FK on NPU."""
    if bank_path.exists():
        data = torch.load(str(bank_path), map_location="cpu", weights_only=True)
        if int(data["q"].shape[0]) == num_poses and tuple(data["pose_mask"].shape) == (num_poses, N_WORDS1):
            return {k: v.to(device=device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}

    from curobo._src.state.state_joint import JointState

    cspace = rm.get_joint_limits()
    q_min = cspace.position[0].to(device=device, dtype=torch.float32)
    q_max = cspace.position[1].to(device=device, dtype=torch.float32)
    dof = int(rm.dof)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    kept_q = []
    kept_tool = []
    kept_masks = []
    p2_u64 = np.uint64(1) << np.arange(64, dtype=np.uint64)
    pow2 = torch.from_numpy(p2_u64.view(np.int64)).to(device=device)

    with torch.no_grad():
        while sum(x.shape[0] for x in kept_q) < num_poses:
            u = torch.rand((2048, dof), generator=gen).to(device=device)
            q_try = q_min + u * (q_max - q_min)
            ks = rm.compute_kinematics(JointState.from_position(q_try.unsqueeze(1)))
            if sf_cost is not None:
                sf_pen = sf_cost.forward(ks.robot_spheres).reshape(2048)
                ok = sf_pen <= 1e-6
            else:
                ok = torch.ones((2048,), device=device, dtype=torch.bool)
            q_ok = q_try[ok]
            if q_ok.shape[0] == 0:
                continue
            sph = ks.robot_spheres[ok, 0]  # [K, S, 4]
            tool_xyz = ks.tool_poses.position[ok, 0, :3] if hasattr(ks, "tool_poses") else sph[:, -1, :3]
            if tool_xyz.ndim > 2:
                tool_xyz = tool_xyz[:, 0, :3]
            radii = sph[0, :, 3]
            lmap = getattr(getattr(rm, "kinematics_config", None), "link_sphere_idx_map", None)
            if lmap is not None:
                valid_s = (radii >= 0.0) & (lmap.to(device) >= 2)
            else:
                valid_s = radii >= 0.0
            sph_v = sph[:, valid_s, :3]  # [K, Sv, 3]
            in_ws = (
                (sph_v[..., 0] >= WS_MIN) & (sph_v[..., 0] < WS_MAX)
                & (sph_v[..., 1] >= WS_MIN) & (sph_v[..., 1] < WS_MAX)
                & (sph_v[..., 2] >= WS_MIN) & (sph_v[..., 2] < WS_MAX)
            )
            ix = ((sph_v[..., 0] - WS_MIN) / DX1).floor().long().clamp(0, RES1 - 1)
            iy = ((sph_v[..., 1] - WS_MIN) / DX1).floor().long().clamp(0, RES1 - 1)
            iz = ((sph_v[..., 2] - WS_MIN) / DX1).floor().long().clamp(0, RES1 - 1)
            vidx = ix * 256 + iy * 16 + iz  # [K, Sv]
            k_cnt = q_ok.shape[0]
            occ_flat = torch.zeros((k_cnt, N_VOX1), device=device, dtype=torch.int64)
            occ_flat.scatter_add_(1, vidx, in_ws.to(torch.int64)); occ_flat = (occ_flat > 0).to(torch.int64)
            occ_words = (occ_flat.view(k_cnt, N_WORDS1, 64) * pow2.view(1, 1, 64)).sum(dim=-1)
            kept_q.append(q_ok)
            kept_tool.append(tool_xyz)
            kept_masks.append(occ_words)

    q_bank = torch.cat(kept_q, dim=0)[:num_poses].contiguous()
    tool_bank = torch.cat(kept_tool, dim=0)[:num_poses].contiguous()
    mask_bank = torch.cat(kept_masks, dim=0)[:num_poses].contiguous()
    bank_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"q": q_bank.cpu(), "tool_xyz": tool_bank.cpu(), "pose_mask": mask_bank.cpu()},
        str(bank_path),
    )
    return {"q": q_bank, "tool_xyz": tool_bank, "pose_mask": mask_bank}
