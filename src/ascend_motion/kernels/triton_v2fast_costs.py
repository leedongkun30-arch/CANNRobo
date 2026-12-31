"""S3b (v2-Fast v0.9.0): Fused Triton-Ascend CSpace State Cost, CSpace Position Cost,
and Universal Quadratic Tool Pose Cost (all L>=1, G>=1, GH in {1, H}) for cuRobo v0.9.0 on Ascend 910B3.
"""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from triton_v2_costs import triton_position_cost, triton_state_cost


@triton.jit
def _v2_quadratic_tool_pose_kernel(
    cur_p_ptr, cur_q_ptr,       # [B, H, L, 3], [B, H, L, 4]
    goal_p_ptr, goal_q_ptr,     # [NG, GH, L, G, 3], [NG, GH, L, G, 4]
    idxs_goal_ptr,              # [B] int32
    valid_steps_ptr,            # [B] int32
    weights_ptr,                # [2] (wp, wq)
    pos_m_ptr,                  # [2*L, 9] (term Lx9, oth Lx9)
    rot_m_ptr,                  # [2*L, 9] (term Lx9, oth Lx9)
    pose_tol_ptr,               # [2*L, 2] (term Lx2, oth Lx2)
    err_frame_ptr,              # [L] int32
    out_dist_ptr,               # [B, H, L*2]
    out_pdist_ptr,              # [B, H, L]
    out_rdist_ptr,              # [B, H, L]
    out_pgrad_ptr,              # [B, H, L, 3]
    out_rgrad_ptr,              # [B, H, L, 4]
    out_gidx_ptr,               # [B, H, L] int32/int64
    B,
    H,
    L: tl.constexpr,
    G: tl.constexpr,
    GOAL_H_VARY: tl.constexpr,
    BLOCK_H: tl.constexpr,
    POSE_IS_SOA: tl.constexpr = False,
):
    """Universal contiguous/tiled quadratic tool pose kernel (v0.9.0, L=1): supports any G>=1, GH in {1, H}.
    2D grid (B, cdiv(H, BLOCK_H)) saturates all 40 AI cores + fast zero-skip for inactive blocks!"""
    b = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    l = 0
    cnt = tl.load(valid_steps_ptr + b)
    gid_raw = tl.load(idxs_goal_ptr + b)
    gid = tl.where(cnt > 0, gid_raw, 0)

    # Terminal [l*9..l*9+8] and other [(L+l)*9..] 3x3 metrics (all scalars!)
    tm_off = l * 9
    om_off = (L + l) * 9
    tp00 = tl.load(pos_m_ptr + tm_off + 0); tp01 = tl.load(pos_m_ptr + tm_off + 1); tp02 = tl.load(pos_m_ptr + tm_off + 2)
    tp10 = tl.load(pos_m_ptr + tm_off + 3); tp11 = tl.load(pos_m_ptr + tm_off + 4); tp12 = tl.load(pos_m_ptr + tm_off + 5)
    tp20 = tl.load(pos_m_ptr + tm_off + 6); tp21 = tl.load(pos_m_ptr + tm_off + 7); tp22 = tl.load(pos_m_ptr + tm_off + 8)
    op00 = tl.load(pos_m_ptr + om_off + 0); op01 = tl.load(pos_m_ptr + om_off + 1); op02 = tl.load(pos_m_ptr + om_off + 2)
    op10 = tl.load(pos_m_ptr + om_off + 3); op11 = tl.load(pos_m_ptr + om_off + 4); op12 = tl.load(pos_m_ptr + om_off + 5)
    op20 = tl.load(pos_m_ptr + om_off + 6); op21 = tl.load(pos_m_ptr + om_off + 7); op22 = tl.load(pos_m_ptr + om_off + 8)

    tr00 = tl.load(rot_m_ptr + tm_off + 0); tr01 = tl.load(rot_m_ptr + tm_off + 1); tr02 = tl.load(rot_m_ptr + tm_off + 2)
    tr10 = tl.load(rot_m_ptr + tm_off + 3); tr11 = tl.load(rot_m_ptr + tm_off + 4); tr12 = tl.load(rot_m_ptr + tm_off + 5)
    tr20 = tl.load(rot_m_ptr + tm_off + 6); tr21 = tl.load(rot_m_ptr + tm_off + 7); tr22 = tl.load(rot_m_ptr + tm_off + 8)
    or00 = tl.load(rot_m_ptr + om_off + 0); or01 = tl.load(rot_m_ptr + om_off + 1); or02 = tl.load(rot_m_ptr + om_off + 2)
    or10 = tl.load(rot_m_ptr + om_off + 3); or11 = tl.load(rot_m_ptr + om_off + 4); or12 = tl.load(rot_m_ptr + om_off + 5)
    or20 = tl.load(rot_m_ptr + om_off + 6); or21 = tl.load(rot_m_ptr + om_off + 7); or22 = tl.load(rot_m_ptr + om_off + 8)

    t_tol_p = tl.load(pose_tol_ptr + l * 2 + 0); t_tol_r = tl.load(pose_tol_ptr + l * 2 + 1)
    o_tol_p = tl.load(pose_tol_ptr + (L + l) * 2 + 0); o_tol_r = tl.load(pose_tol_ptr + (L + l) * 2 + 1)

    w_gf = tl.where(tl.load(err_frame_ptr + l) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    wq_nz = tl.where(wq != 0.0, 1.0, 0.0)

    c = tl.arange(0, 4)
    c2 = tl.arange(0, 2)
    hi = tl.arange(0, BLOCK_H)

    h = h0 + hi
    mh = h < H
    bhl = (b * H + h) * L + l

    is_term = h >= (cnt - 1)
    pm00 = tl.where(is_term, tp00, op00); pm01 = tl.where(is_term, tp01, op01); pm02 = tl.where(is_term, tp02, op02)
    pm10 = tl.where(is_term, tp10, op10); pm11 = tl.where(is_term, tp11, op11); pm12 = tl.where(is_term, tp12, op12)
    pm20 = tl.where(is_term, tp20, op20); pm21 = tl.where(is_term, tp21, op21); pm22 = tl.where(is_term, tp22, op22)

    rm00 = tl.where(is_term, tr00, or00); rm01 = tl.where(is_term, tr01, or01); rm02 = tl.where(is_term, tr02, or02)
    rm10 = tl.where(is_term, tr10, or10); rm11 = tl.where(is_term, tr11, or11); rm12 = tl.where(is_term, tr12, or12)
    rm20 = tl.where(is_term, tr20, or20); rm21 = tl.where(is_term, tr21, or21); rm22 = tl.where(is_term, tr22, or22)

    tol_p = tl.where(is_term, t_tol_p, o_tol_p)
    tol_r = tl.where(is_term, t_tol_r, o_tol_r)
    rot_tr = rm00 + rm11 + rm22
    pos_tr = pm00 + pm11 + pm22
    active = mh & (h < cnt) & ((pos_tr + rot_tr) > 0.0)

    if L == 1:
        if tl.sum(active.to(tl.int32), axis=0) == 0:
            z_h = tl.zeros([BLOCK_H], dtype=tl.float32)
            z_i = tl.zeros([BLOCK_H], dtype=out_gidx_ptr.dtype.element_ty)
            tl.store(out_pdist_ptr + bhl, z_h, mask=mh)
            tl.store(out_rdist_ptr + bhl, z_h, mask=mh)
            tl.store(out_gidx_ptr + bhl, z_i, mask=mh)
            tl.store(out_dist_ptr + bhl[:, None] * 2 + c2[None, :], tl.zeros([BLOCK_H, 2], dtype=tl.float32), mh[:, None])
            if POSE_IS_SOA:
                n_tot = B * H
                tl.store(out_pgrad_ptr + 0 * n_tot + bhl, z_h, mask=mh)
                tl.store(out_pgrad_ptr + 1 * n_tot + bhl, z_h, mask=mh)
                tl.store(out_pgrad_ptr + 2 * n_tot + bhl, z_h, mask=mh)
                tl.store(out_rgrad_ptr + 0 * n_tot + bhl, z_h, mask=mh)
                tl.store(out_rgrad_ptr + 1 * n_tot + bhl, z_h, mask=mh)
                tl.store(out_rgrad_ptr + 2 * n_tot + bhl, z_h, mask=mh)
                tl.store(out_rgrad_ptr + 3 * n_tot + bhl, z_h, mask=mh)
            else:
                tl.store(out_pgrad_ptr + bhl[:, None] * 3 + c[None, :], tl.zeros([BLOCK_H, 4], dtype=tl.float32), mh[:, None] & (c[None, :] < 3))
                tl.store(out_rgrad_ptr + bhl[:, None] * 4 + c[None, :], tl.zeros([BLOCK_H, 4], dtype=tl.float32), mh[:, None])
            return

    if (L == 1) and POSE_IS_SOA:
        n_tot = B * H
        cpx = tl.load(cur_p_ptr + 0 * n_tot + bhl, mask=mh, other=0.0)
        cpy = tl.load(cur_p_ptr + 1 * n_tot + bhl, mask=mh, other=0.0)
        cpz = tl.load(cur_p_ptr + 2 * n_tot + bhl, mask=mh, other=0.0)
        cqw = tl.load(cur_p_ptr + 3 * n_tot + bhl, mask=mh, other=1.0)
        cqx = tl.load(cur_p_ptr + 4 * n_tot + bhl, mask=mh, other=0.0)
        cqy = tl.load(cur_p_ptr + 5 * n_tot + bhl, mask=mh, other=0.0)
        cqz = tl.load(cur_p_ptr + 6 * n_tot + bhl, mask=mh, other=0.0)
    elif L == 1:
        p_tile = tl.trans(tl.load(cur_p_ptr + bhl[:, None] * 3 + c[None, :], mh[:, None] & (c[None, :] < 3), other=0.0))
        q_tile = tl.trans(tl.load(cur_q_ptr + bhl[:, None] * 4 + c[None, :], mh[:, None], other=0.0))
        p_flat = tl.reshape(p_tile, (4 * BLOCK_H,))
        q_flat = tl.reshape(q_tile, (4 * BLOCK_H,))
        cpx = tl.gather(p_flat, 0 * BLOCK_H + hi, 0)
        cpy = tl.gather(p_flat, 1 * BLOCK_H + hi, 0)
        cpz = tl.gather(p_flat, 2 * BLOCK_H + hi, 0)
        cqw = tl.gather(q_flat, 0 * BLOCK_H + hi, 0)
        cqx = tl.gather(q_flat, 1 * BLOCK_H + hi, 0)
        cqy = tl.gather(q_flat, 2 * BLOCK_H + hi, 0)
        cqz = tl.gather(q_flat, 3 * BLOCK_H + hi, 0)
    else:
        cpx = tl.load(cur_p_ptr + bhl * 3 + 0, mask=mh, other=0.0)
        cpy = tl.load(cur_p_ptr + bhl * 3 + 1, mask=mh, other=0.0)
        cpz = tl.load(cur_p_ptr + bhl * 3 + 2, mask=mh, other=0.0)
        cqw = tl.load(cur_q_ptr + bhl * 4 + 0, mask=mh, other=1.0)
        cqx = tl.load(cur_q_ptr + bhl * 4 + 1, mask=mh, other=0.0)
        cqy = tl.load(cur_q_ptr + bhl * 4 + 2, mask=mh, other=0.0)
        cqz = tl.load(cur_q_ptr + bhl * 4 + 3, mask=mh, other=0.0)

    inv_cq2 = 2.0 / tl.maximum(cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz, 1.0e-30)

    best_score = tl.full([BLOCK_H], float("inf"), dtype=tl.float32)
    best_cp = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_cq = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_dp = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_dq = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_fpx = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_fpy = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_fpz = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_gqw = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_gqx = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_gqy = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_gqz = tl.zeros([BLOCK_H], dtype=tl.float32)
    best_gidx = tl.zeros([BLOCK_H], dtype=tl.int32)

    for g_idx in range(0, G):
        if GOAL_H_VARY:
            ghl = ((gid * H + h) * L + l) * G + g_idx
            if (L == 1) and (G == 1):
                gp_tile = tl.trans(tl.load(goal_p_ptr + ghl[:, None] * 3 + c[None, :], mh[:, None] & (c[None, :] < 3), other=0.0))
                gq_tile = tl.trans(tl.load(goal_q_ptr + ghl[:, None] * 4 + c[None, :], mh[:, None], other=0.0))
                gp_flat = tl.reshape(gp_tile, (4 * BLOCK_H,))
                gq_flat = tl.reshape(gq_tile, (4 * BLOCK_H,))
                gpx = tl.gather(gp_flat, 0 * BLOCK_H + hi, 0)
                gpy = tl.gather(gp_flat, 1 * BLOCK_H + hi, 0)
                gpz = tl.gather(gp_flat, 2 * BLOCK_H + hi, 0)
                gqw = tl.gather(gq_flat, 0 * BLOCK_H + hi, 0)
                gqx = tl.gather(gq_flat, 1 * BLOCK_H + hi, 0)
                gqy = tl.gather(gq_flat, 2 * BLOCK_H + hi, 0)
                gqz = tl.gather(gq_flat, 3 * BLOCK_H + hi, 0)
            else:
                gpx = tl.load(goal_p_ptr + ghl * 3 + 0, mask=mh, other=0.0)
                gpy = tl.load(goal_p_ptr + ghl * 3 + 1, mask=mh, other=0.0)
                gpz = tl.load(goal_p_ptr + ghl * 3 + 2, mask=mh, other=0.0)
                gqw = tl.load(goal_q_ptr + ghl * 4 + 0, mask=mh, other=1.0)
                gqx = tl.load(goal_q_ptr + ghl * 4 + 1, mask=mh, other=0.0)
                gqy = tl.load(goal_q_ptr + ghl * 4 + 2, mask=mh, other=0.0)
                gqz = tl.load(goal_q_ptr + ghl * 4 + 3, mask=mh, other=0.0)
        else:
            g_off = (gid * L + l) * G + g_idx
            gpx = tl.load(goal_p_ptr + g_off * 3 + 0)
            gpy = tl.load(goal_p_ptr + g_off * 3 + 1)
            gpz = tl.load(goal_p_ptr + g_off * 3 + 2)
            gqw = tl.load(goal_q_ptr + g_off * 4 + 0)
            gqx = tl.load(goal_q_ptr + g_off * 4 + 1)
            gqy = tl.load(goal_q_ptr + g_off * 4 + 2)
            gqz = tl.load(goal_q_ptr + g_off * 4 + 3)

        iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
        k_s = 2.0 * iqw * iqw - 1.0
        kg_s = 2.0 * gqw * gqw - 1.0

        dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
        dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
        crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
        dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
        dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
        dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
        dx = w_gf * dx_gf + w_ngf * dx0
        dy = w_gf * dy_gf + w_ngf * dy0
        dz = w_gf * dz_gf + w_ngf * dz0

        rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
        rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
        ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
        rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

        rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
        rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
        ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
        rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

        rw_raw = w_gf * rw_a + w_ngf * rw_b
        rvx_raw = w_gf * rx_a1 + w_ngf * rx_b1
        rvy_raw = w_gf * ry_a1 + w_ngf * ry_b1
        rvz_raw = w_gf * rz_a1 + w_ngf * rz_b1

        mdx = pm00 * dx + pm01 * dy + pm02 * dz
        mdy = pm10 * dx + pm11 * dy + pm12 * dz
        mdz = pm20 * dx + pm21 * dy + pm22 * dz
        pos_sq_raw = dx * mdx + dy * mdy + dz * mdz
        pos_nan = pos_sq_raw != pos_sq_raw
        pos_sq = tl.where(pos_nan, pos_sq_raw, tl.maximum(pos_sq_raw, 0.0))
        dist_p_raw = tl.sqrt(pos_sq)
        live_pos = dist_p_raw > tol_p
        cost_p = tl.where(active & pos_nan, pos_sq_raw, tl.where(active & live_pos, 0.5 * wp * pos_sq, 0.0))
        dist_p = tl.where(active & pos_nan, pos_sq_raw, tl.where(active & live_pos, dist_p_raw, 0.0))
        gpx_l = tl.where(live_pos, wp * mdx, 0.0)
        gpy_l = tl.where(live_pos, wp * mdy, 0.0)
        gpz_l = tl.where(live_pos, wp * mdz, 0.0)

        rnrm = tl.maximum(tl.sqrt(rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw), 1.0e-20)
        inv_rn = 1.0 / rnrm
        rw = rw_raw * inv_rn; rvx = rvx_raw * inv_rn; rvy = rvy_raw * inv_rn; rvz = rvz_raw * inv_rn
        first = tl.where(rvx != 0.0, rvx, tl.where(rvy != 0.0, rvy, rvz))
        flip = (rw < 0.0) | ((rw == 0.0) & (first < 0.0))
        rw = tl.where(flip, -rw, rw)
        rvx = tl.where(flip, -rvx, rvx)
        rvy = tl.where(flip, -rvy, rvy)
        rvz = tl.where(flip, -rvz, rvz)

        ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz
        mex = rm00 * ex + rm01 * ey + rm02 * ez
        mey = rm10 * ex + rm11 * ey + rm12 * ez
        mez = rm20 * ex + rm21 * ey + rm22 * ez
        rot_sq_raw = ex * mex + ey * mey + ez * mez
        rot_nan = rot_sq_raw != rot_sq_raw
        rot_sq = tl.where(rot_nan, rot_sq_raw, tl.maximum(rot_sq_raw, 0.0))
        dist_q_raw = tl.sqrt(rot_sq)
        live_rot = (dist_q_raw > tol_r) & (rot_tr > 0.0) & (wq_nz > 0.5)
        cost_q = tl.where(active & rot_nan, rot_sq_raw, tl.where(active & live_rot, wq * rot_sq, 0.0))
        dist_q = tl.where(active & rot_nan, rot_sq_raw, tl.where(active & live_rot, dist_q_raw, 0.0))

        gx_r = 2.0 * wq * mex; gy_r = 2.0 * wq * mey; gz_r = 2.0 * wq * mez
        ax_g = tl.where(live_rot, rw * gx_r + (rvy * gz_r - rvz * gy_r), 0.0)
        ay_g = tl.where(live_rot, rw * gy_r + (rvz * gx_r - rvx * gz_r), 0.0)
        az_g = tl.where(live_rot, rw * gz_r + (rvx * gy_r - rvy * gx_r), 0.0)

        dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
        gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
        gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
        gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
        fpx = tl.where(active, w_gf * gpx_r + w_ngf * gpx_l, 0.0)
        fpy = tl.where(active, w_gf * gpy_r + w_ngf * gpy_l, 0.0)
        fpz = tl.where(active, w_gf * gpz_r + w_ngf * gpz_l, 0.0)

        da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
        ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
        ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
        az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
        fax = w_gf * ax_r + w_ngf * ax_g
        fay = w_gf * ay_r + w_ngf * ay_g
        faz = w_gf * az_r + w_ngf * az_g

        gqw_o = tl.where(active, -(fax * cqx + fay * cqy + faz * cqz) * inv_cq2, 0.0)
        gqx_o = tl.where(active, (fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2, 0.0)
        gqy_o = tl.where(active, (fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2, 0.0)
        gqz_o = tl.where(active, (faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2, 0.0)

        if G == 1:
            best_cp = cost_p; best_cq = cost_q
            best_dp = dist_p; best_dq = dist_q
            best_fpx = fpx; best_fpy = fpy; best_fpz = fpz
            best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o
        else:
            score = cost_p + cost_q
            upd = (g_idx == 0) | (score < best_score)
            best_score = tl.where(upd, score, best_score)
            best_cp = tl.where(upd, cost_p, best_cp)
            best_cq = tl.where(upd, cost_q, best_cq)
            best_dp = tl.where(upd, dist_p, best_dp)
            best_dq = tl.where(upd, dist_q, best_dq)
            best_fpx = tl.where(upd, fpx, best_fpx)
            best_fpy = tl.where(upd, fpy, best_fpy)
            best_fpz = tl.where(upd, fpz, best_fpz)
            best_gqw = tl.where(upd, gqw_o, best_gqw)
            best_gqx = tl.where(upd, gqx_o, best_gqx)
            best_gqy = tl.where(upd, gqy_o, best_gqy)
            best_gqz = tl.where(upd, gqz_o, best_gqz)
            best_gidx = tl.where(upd, g_idx, best_gidx)

    final_gidx = tl.where(active, best_gidx, 0).to(out_gidx_ptr.dtype.element_ty)
    tl.store(out_pdist_ptr + bhl, best_dp, mask=mh)
    tl.store(out_rdist_ptr + bhl, best_dq, mask=mh)
    tl.store(out_gidx_ptr + bhl, final_gidx, mask=mh)

    if L == 1:
        dist_tile = tl.where(c2[:, None] == 0, best_cp[None, :], best_cq[None, :])
        tl.store(out_dist_ptr + bhl[:, None] * 2 + c2[None, :], tl.trans(dist_tile), mh[:, None])
        if POSE_IS_SOA:
            n_tot = B * H
            tl.store(out_pgrad_ptr + 0 * n_tot + bhl, best_fpx, mask=mh)
            tl.store(out_pgrad_ptr + 1 * n_tot + bhl, best_fpy, mask=mh)
            tl.store(out_pgrad_ptr + 2 * n_tot + bhl, best_fpz, mask=mh)
            tl.store(out_rgrad_ptr + 0 * n_tot + bhl, best_gqw, mask=mh)
            tl.store(out_rgrad_ptr + 1 * n_tot + bhl, best_gqx, mask=mh)
            tl.store(out_rgrad_ptr + 2 * n_tot + bhl, best_gqy, mask=mh)
            tl.store(out_rgrad_ptr + 3 * n_tot + bhl, best_gqz, mask=mh)
        else:
            pgrad_tile = tl.where(c[:, None] == 0, best_fpx[None, :], tl.where(c[:, None] == 1, best_fpy[None, :], best_fpz[None, :]))
            tl.store(out_pgrad_ptr + bhl[:, None] * 3 + c[None, :], tl.trans(pgrad_tile), mh[:, None] & (c[None, :] < 3))
            rgrad_tile = tl.where(
                c[:, None] == 0, best_gqw[None, :],
                tl.where(c[:, None] == 1, best_gqx[None, :], tl.where(c[:, None] == 2, best_gqy[None, :], best_gqz[None, :])),
            )
            tl.store(out_rgrad_ptr + bhl[:, None] * 4 + c[None, :], tl.trans(rgrad_tile), mh[:, None])
    else:
        tl.store(out_dist_ptr + bhl * 2 + 0, best_cp, mask=mh)
        tl.store(out_dist_ptr + bhl * 2 + 1, best_cq, mask=mh)
        tl.store(out_pgrad_ptr + bhl * 3 + 0, best_fpx, mask=mh)
        tl.store(out_pgrad_ptr + bhl * 3 + 1, best_fpy, mask=mh)
        tl.store(out_pgrad_ptr + bhl * 3 + 2, best_fpz, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 0, best_gqw, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 1, best_gqx, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 2, best_gqy, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 3, best_gqz, mask=mh)


_QUAD_TERM_ONLY_CACHE = {}


def _is_quad_term_only(pos_m, rot_m, n_links):
    key = (pos_m.data_ptr(), rot_m.data_ptr(), pos_m._version, rot_m._version, n_links)
    val = _QUAD_TERM_ONLY_CACHE.get(key)
    if val is not None:
        return val
    try:
        from v2_host_accel import is_in_npu_graph_capture
        if is_in_npu_graph_capture():
            return False
    except Exception:
        pass
    pm_oth = pos_m.reshape(2 * n_links, 9)[n_links:]
    rm_oth = rot_m.reshape(2 * n_links, 9)[n_links:]
    val = bool(float(pm_oth.abs().max().item()) == 0.0 and float(rm_oth.abs().max().item()) == 0.0)
    if len(_QUAD_TERM_ONLY_CACHE) > 256:
        _QUAD_TERM_ONLY_CACHE.clear()
    _QUAD_TERM_ONLY_CACHE[key] = val
    return val


@triton.jit
def _v2_quadratic_tool_pose_term_kernel(
    cur_p_ptr, cur_q_ptr,       # AoS: [B, H, 3], [B, H, 4]; SoA: cur_p_ptr=[7, B*H]
    goal_p_ptr, goal_q_ptr,     # [NG, G, 3], [NG, G, 4] (L=1, GH=1)
    idxs_goal_ptr,              # [B] int32
    valid_steps_ptr,            # [B] int32
    weights_ptr,                # [2] (wp, wq)
    pos_m_ptr,                  # [2, 9] (term 9, oth 9)
    rot_m_ptr,                  # [2, 9] (term 9, oth 9)
    pose_tol_ptr,               # [2, 2] (term 2, oth 2)
    err_frame_ptr,              # [1] int32
    out_dist_ptr,               # [B, H, 2]
    out_pdist_ptr,              # [B, H]
    out_rdist_ptr,              # [B, H]
    out_pgrad_ptr,              # AoS: [B, H, 3]; SoA: [3, B*H]
    out_rgrad_ptr,              # AoS: [B, H, 4]; SoA: [4, B*H]
    out_gidx_ptr,               # [B, H] int32/int64
    B,
    H: tl.constexpr,
    G: tl.constexpr,
    BH: tl.constexpr,           # next_power_of_2(max(H, 16)) <= 128
    POSE_IS_SOA: tl.constexpr,
):
    """Wave 3A+3B ultra-lean scalar terminal-only quadratic tool pose kernel (optional Direct-SoA!)."""
    b = tl.program_id(0)
    cnt = tl.load(valid_steps_ptr + b)
    gid_raw = tl.load(idxs_goal_ptr + b)
    gid = tl.where(cnt > 0, gid_raw, 0)

    tp00 = tl.load(pos_m_ptr + 0); tp01 = tl.load(pos_m_ptr + 1); tp02 = tl.load(pos_m_ptr + 2)
    tp10 = tl.load(pos_m_ptr + 3); tp11 = tl.load(pos_m_ptr + 4); tp12 = tl.load(pos_m_ptr + 5)
    tp20 = tl.load(pos_m_ptr + 6); tp21 = tl.load(pos_m_ptr + 7); tp22 = tl.load(pos_m_ptr + 8)
    tr00 = tl.load(rot_m_ptr + 0); tr01 = tl.load(rot_m_ptr + 1); tr02 = tl.load(rot_m_ptr + 2)
    tr10 = tl.load(rot_m_ptr + 3); tr11 = tl.load(rot_m_ptr + 4); tr12 = tl.load(rot_m_ptr + 5)
    tr20 = tl.load(rot_m_ptr + 6); tr21 = tl.load(rot_m_ptr + 7); tr22 = tl.load(rot_m_ptr + 8)
    t_tol_p = tl.load(pose_tol_ptr + 0); t_tol_r = tl.load(pose_tol_ptr + 1)

    w_gf = tl.where(tl.load(err_frame_ptr + 0) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    wq_nz = tl.where(wq != 0.0, 1.0, 0.0)

    t_rot_tr = tr00 + tr11 + tr22
    t_pos_tr = tp00 + tp11 + tp22
    t_h = cnt - 1
    t_active = (cnt > 0) & (t_h < H) & ((t_pos_tr + t_rot_tr) > 0.0)
    safe_h = tl.maximum(tl.minimum(t_h, H - 1), 0)
    bh_t = b * H + safe_h
    n_tot = B * H

    if POSE_IS_SOA:
        cpx = tl.load(cur_p_ptr + 0 * n_tot + bh_t)
        cpy = tl.load(cur_p_ptr + 1 * n_tot + bh_t)
        cpz = tl.load(cur_p_ptr + 2 * n_tot + bh_t)
        cqw = tl.load(cur_p_ptr + 3 * n_tot + bh_t)
        cqx = tl.load(cur_p_ptr + 4 * n_tot + bh_t)
        cqy = tl.load(cur_p_ptr + 5 * n_tot + bh_t)
        cqz = tl.load(cur_p_ptr + 6 * n_tot + bh_t)
    else:
        cpx = tl.load(cur_p_ptr + bh_t * 3 + 0)
        cpy = tl.load(cur_p_ptr + bh_t * 3 + 1)
        cpz = tl.load(cur_p_ptr + bh_t * 3 + 2)
        cqw = tl.load(cur_q_ptr + bh_t * 4 + 0)
        cqx = tl.load(cur_q_ptr + bh_t * 4 + 1)
        cqy = tl.load(cur_q_ptr + bh_t * 4 + 2)
        cqz = tl.load(cur_q_ptr + bh_t * 4 + 3)
    inv_cq2 = 2.0 / tl.maximum(cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz, 1.0e-30)

    best_score = float("inf")
    best_cp = 0.0; best_cq = 0.0
    best_dp = 0.0; best_dq = 0.0
    best_fpx = 0.0; best_fpy = 0.0; best_fpz = 0.0
    best_gqw = 0.0; best_gqx = 0.0; best_gqy = 0.0; best_gqz = 0.0
    best_gidx = 0

    for g_idx in range(0, G):
        g_off = gid * G + g_idx
        gpx = tl.load(goal_p_ptr + g_off * 3 + 0)
        gpy = tl.load(goal_p_ptr + g_off * 3 + 1)
        gpz = tl.load(goal_p_ptr + g_off * 3 + 2)
        gqw = tl.load(goal_q_ptr + g_off * 4 + 0)
        gqx = tl.load(goal_q_ptr + g_off * 4 + 1)
        gqy = tl.load(goal_q_ptr + g_off * 4 + 2)
        gqz = tl.load(goal_q_ptr + g_off * 4 + 3)

        iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
        k_s = 2.0 * iqw * iqw - 1.0
        kg_s = 2.0 * gqw * gqw - 1.0

        dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
        dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
        crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
        dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
        dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
        dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
        dx = w_gf * dx_gf + w_ngf * dx0
        dy = w_gf * dy_gf + w_ngf * dy0
        dz = w_gf * dz_gf + w_ngf * dz0

        rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
        rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
        ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
        rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

        rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
        rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
        ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
        rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

        rw_raw = w_gf * rw_a + w_ngf * rw_b
        rvx_raw = w_gf * rx_a1 + w_ngf * rx_b1
        rvy_raw = w_gf * ry_a1 + w_ngf * ry_b1
        rvz_raw = w_gf * rz_a1 + w_ngf * rz_b1

        mdx = tp00 * dx + tp01 * dy + tp02 * dz
        mdy = tp10 * dx + tp11 * dy + tp12 * dz
        mdz = tp20 * dx + tp21 * dy + tp22 * dz
        pos_sq = tl.maximum(dx * mdx + dy * mdy + dz * mdz, 0.0)
        dist_p_raw = tl.sqrt(pos_sq)
        live_pos = dist_p_raw > t_tol_p
        cost_p = tl.where(t_active & live_pos, 0.5 * wp * pos_sq, 0.0)
        dist_p = tl.where(t_active & live_pos, dist_p_raw, 0.0)
        gpx_l = tl.where(live_pos, wp * mdx, 0.0)
        gpy_l = tl.where(live_pos, wp * mdy, 0.0)
        gpz_l = tl.where(live_pos, wp * mdz, 0.0)

        rnrm = tl.maximum(tl.sqrt(rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw), 1.0e-20)
        inv_rn = 1.0 / rnrm
        rw = rw_raw * inv_rn; rvx = rvx_raw * inv_rn; rvy = rvy_raw * inv_rn; rvz = rvz_raw * inv_rn
        first = tl.where(rvx != 0.0, rvx, tl.where(rvy != 0.0, rvy, rvz))
        flip = (rw < 0.0) | ((rw == 0.0) & (first < 0.0))
        rw = tl.where(flip, -rw, rw)
        rvx = tl.where(flip, -rvx, rvx)
        rvy = tl.where(flip, -rvy, rvy)
        rvz = tl.where(flip, -rvz, rvz)

        ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz
        mex = tr00 * ex + tr01 * ey + tr02 * ez
        mey = tr10 * ex + tr11 * ey + tr12 * ez
        mez = tr20 * ex + tr21 * ey + tr22 * ez
        rot_sq = tl.maximum(ex * mex + ey * mey + ez * mez, 0.0)
        dist_q_raw = tl.sqrt(rot_sq)
        live_rot = (dist_q_raw > t_tol_r) & (t_rot_tr > 0.0) & (wq_nz > 0.5)
        cost_q = tl.where(t_active & live_rot, wq * rot_sq, 0.0)
        dist_q = tl.where(t_active & live_rot, dist_q_raw, 0.0)

        gx_r = 2.0 * wq * mex; gy_r = 2.0 * wq * mey; gz_r = 2.0 * wq * mez
        ax_g = tl.where(live_rot, rw * gx_r + (rvy * gz_r - rvz * gy_r), 0.0)
        ay_g = tl.where(live_rot, rw * gy_r + (rvz * gx_r - rvx * gz_r), 0.0)
        az_g = tl.where(live_rot, rw * gz_r + (rvx * gy_r - rvy * gx_r), 0.0)

        dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
        gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
        gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
        gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
        fpx = tl.where(t_active, w_gf * gpx_r + w_ngf * gpx_l, 0.0)
        fpy = tl.where(t_active, w_gf * gpy_r + w_ngf * gpy_l, 0.0)
        fpz = tl.where(t_active, w_gf * gpz_r + w_ngf * gpz_l, 0.0)

        da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
        ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
        ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
        az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
        fax = w_gf * ax_r + w_ngf * ax_g
        fay = w_gf * ay_r + w_ngf * ay_g
        faz = w_gf * az_r + w_ngf * az_g

        gqw_o = tl.where(t_active, -(fax * cqx + fay * cqy + faz * cqz) * inv_cq2, 0.0)
        gqx_o = tl.where(t_active, (fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2, 0.0)
        gqy_o = tl.where(t_active, (fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2, 0.0)
        gqz_o = tl.where(t_active, (faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2, 0.0)

        if G == 1:
            best_cp = cost_p; best_cq = cost_q
            best_dp = dist_p; best_dq = dist_q
            best_fpx = fpx; best_fpy = fpy; best_fpz = fpz
            best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o
        else:
            score = cost_p + cost_q
            upd = (g_idx == 0) | (score < best_score)
            best_score = tl.where(upd, score, best_score)
            best_cp = tl.where(upd, cost_p, best_cp)
            best_cq = tl.where(upd, cost_q, best_cq)
            best_dp = tl.where(upd, dist_p, best_dp)
            best_dq = tl.where(upd, dist_q, best_dq)
            best_fpx = tl.where(upd, fpx, best_fpx)
            best_fpy = tl.where(upd, fpy, best_fpy)
            best_fpz = tl.where(upd, fpz, best_fpz)
            best_gqw = tl.where(upd, gqw_o, best_gqw)
            best_gqx = tl.where(upd, gqx_o, best_gqx)
            best_gqy = tl.where(upd, gqy_o, best_gqy)
            best_gqz = tl.where(upd, gqz_o, best_gqz)
            best_gidx = tl.where(upd, g_idx, best_gidx)

    hi = tl.arange(0, BH)
    mh = hi < H
    i2 = tl.arange(0, 2 * BH)

    final_gidx = tl.where(t_active, best_gidx, 0)
    is_th = hi == t_h
    base_bh = b * H + hi
    tl.store(out_pdist_ptr + base_bh, tl.where(is_th, best_dp, 0.0), mask=mh)
    tl.store(out_rdist_ptr + base_bh, tl.where(is_th, best_dq, 0.0), mask=mh)
    tl.store(
        out_gidx_ptr + base_bh,
        tl.where(is_th, final_gidx, 0).to(out_gidx_ptr.dtype.element_ty),
        mask=mh,
    )
    t2 = t_h * 2
    tl.store(
        out_dist_ptr + b * (2 * H) + i2,
        tl.where(i2 == t2, best_cp, tl.where(i2 == t2 + 1, best_cq, 0.0)),
        mask=i2 < (2 * H),
    )
    if POSE_IS_SOA:
        tl.store(out_pgrad_ptr + 0 * n_tot + base_bh, tl.where(is_th, best_fpx, 0.0), mask=mh)
        tl.store(out_pgrad_ptr + 1 * n_tot + base_bh, tl.where(is_th, best_fpy, 0.0), mask=mh)
        tl.store(out_pgrad_ptr + 2 * n_tot + base_bh, tl.where(is_th, best_fpz, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 0 * n_tot + base_bh, tl.where(is_th, best_gqw, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 1 * n_tot + base_bh, tl.where(is_th, best_gqx, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 2 * n_tot + base_bh, tl.where(is_th, best_gqy, 0.0), mask=mh)
        tl.store(out_rgrad_ptr + 3 * n_tot + base_bh, tl.where(is_th, best_gqz, 0.0), mask=mh)
    else:
        i4 = tl.arange(0, 4 * BH)
        t3 = t_h * 3
        tl.store(
            out_pgrad_ptr + b * (3 * H) + i4,
            tl.where(i4 == t3, best_fpx, tl.where(i4 == t3 + 1, best_fpy, tl.where(i4 == t3 + 2, best_fpz, 0.0))),
            mask=i4 < (3 * H),
        )
        t4 = t_h * 4
        tl.store(
            out_rgrad_ptr + b * (4 * H) + i4,
            tl.where(
                i4 == t4, best_gqw,
                tl.where(i4 == t4 + 1, best_gqx, tl.where(i4 == t4 + 2, best_gqy, tl.where(i4 == t4 + 3, best_gqz, 0.0))),
            ),
            mask=i4 < (4 * H),
        )


@triton.jit
def _v2_quadratic_tool_pose_multilink_kernel(
    cur_p_ptr, cur_q_ptr,       # [B, H, L, 3], [B, H, L, 4]
    goal_p_ptr, goal_q_ptr,     # [NG, GH, L, G, 3], [NG, GH, L, G, 4]
    idxs_goal_ptr,              # [B] int32
    valid_steps_ptr,            # [B] int32
    weights_ptr,                # [2] (wp, wq)
    pos_m_ptr,                  # [2*L, 9]
    rot_m_ptr,                  # [2*L, 9]
    pose_tol_ptr,               # [2*L, 2]
    err_frame_ptr,              # [L] int32
    out_dist_ptr,               # [B, H, L*2]
    out_pdist_ptr,              # [B, H, L]
    out_rdist_ptr,              # [B, H, L]
    out_pgrad_ptr,              # [B, H, L, 3]
    out_rgrad_ptr,              # [B, H, L, 4]
    out_gidx_ptr,               # [B, H, L] int32/int64
    H,
    L: tl.constexpr,
    G: tl.constexpr,
    GOAL_H_VARY: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Multi-link (L > 1) quadratic tool pose kernel using structured scf.for (Ascend UB-aligned)."""
    b = tl.program_id(0)
    l = tl.program_id(1)
    cnt = tl.load(valid_steps_ptr + b)
    gid_raw = tl.load(idxs_goal_ptr + b)
    gid = tl.where(cnt > 0, gid_raw, 0)

    tm_off = l * 9
    om_off = (L + l) * 9
    tp00 = tl.load(pos_m_ptr + tm_off + 0); tp01 = tl.load(pos_m_ptr + tm_off + 1); tp02 = tl.load(pos_m_ptr + tm_off + 2)
    tp10 = tl.load(pos_m_ptr + tm_off + 3); tp11 = tl.load(pos_m_ptr + tm_off + 4); tp12 = tl.load(pos_m_ptr + tm_off + 5)
    tp20 = tl.load(pos_m_ptr + tm_off + 6); tp21 = tl.load(pos_m_ptr + tm_off + 7); tp22 = tl.load(pos_m_ptr + tm_off + 8)
    op00 = tl.load(pos_m_ptr + om_off + 0); op01 = tl.load(pos_m_ptr + om_off + 1); op02 = tl.load(pos_m_ptr + om_off + 2)
    op10 = tl.load(pos_m_ptr + om_off + 3); op11 = tl.load(pos_m_ptr + om_off + 4); op12 = tl.load(pos_m_ptr + om_off + 5)
    op20 = tl.load(pos_m_ptr + om_off + 6); op21 = tl.load(pos_m_ptr + om_off + 7); op22 = tl.load(pos_m_ptr + om_off + 8)

    tr00 = tl.load(rot_m_ptr + tm_off + 0); tr01 = tl.load(rot_m_ptr + tm_off + 1); tr02 = tl.load(rot_m_ptr + tm_off + 2)
    tr10 = tl.load(rot_m_ptr + tm_off + 3); tr11 = tl.load(rot_m_ptr + tm_off + 4); tr12 = tl.load(rot_m_ptr + tm_off + 5)
    tr20 = tl.load(rot_m_ptr + tm_off + 6); tr21 = tl.load(rot_m_ptr + tm_off + 7); tr22 = tl.load(rot_m_ptr + tm_off + 8)
    or00 = tl.load(rot_m_ptr + om_off + 0); or01 = tl.load(rot_m_ptr + om_off + 1); or02 = tl.load(rot_m_ptr + om_off + 2)
    or10 = tl.load(rot_m_ptr + om_off + 3); or11 = tl.load(rot_m_ptr + om_off + 4); or12 = tl.load(rot_m_ptr + om_off + 5)
    or20 = tl.load(rot_m_ptr + om_off + 6); or21 = tl.load(rot_m_ptr + om_off + 7); or22 = tl.load(rot_m_ptr + om_off + 8)

    t_tol_p = tl.load(pose_tol_ptr + l * 2 + 0); t_tol_r = tl.load(pose_tol_ptr + l * 2 + 1)
    o_tol_p = tl.load(pose_tol_ptr + (L + l) * 2 + 0); o_tol_r = tl.load(pose_tol_ptr + (L + l) * 2 + 1)
    w_gf = tl.where(tl.load(err_frame_ptr + l) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    wq_nz = tl.where(wq != 0.0, 1.0, 0.0)
    hi = tl.arange(0, BLOCK_H)

    for h0 in range(0, H, BLOCK_H):
        h = h0 + hi
        mh = h < H
        bhl = (b * H + h) * L + l

        cpx = tl.load(cur_p_ptr + bhl * 3 + 0, mask=mh, other=0.0)
        cpy = tl.load(cur_p_ptr + bhl * 3 + 1, mask=mh, other=0.0)
        cpz = tl.load(cur_p_ptr + bhl * 3 + 2, mask=mh, other=0.0)
        cqw = tl.load(cur_q_ptr + bhl * 4 + 0, mask=mh, other=1.0)
        cqx = tl.load(cur_q_ptr + bhl * 4 + 1, mask=mh, other=0.0)
        cqy = tl.load(cur_q_ptr + bhl * 4 + 2, mask=mh, other=0.0)
        cqz = tl.load(cur_q_ptr + bhl * 4 + 3, mask=mh, other=0.0)
        inv_cq2 = 2.0 / tl.maximum(cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz, 1.0e-30)

        is_term = h >= (cnt - 1)
        pm00 = tl.where(is_term, tp00, op00); pm01 = tl.where(is_term, tp01, op01); pm02 = tl.where(is_term, tp02, op02)
        pm10 = tl.where(is_term, tp10, op10); pm11 = tl.where(is_term, tp11, op11); pm12 = tl.where(is_term, tp12, op12)
        pm20 = tl.where(is_term, tp20, op20); pm21 = tl.where(is_term, tp21, op21); pm22 = tl.where(is_term, tp22, op22)
        rm00 = tl.where(is_term, tr00, or00); rm01 = tl.where(is_term, tr01, or01); rm02 = tl.where(is_term, tr02, or02)
        rm10 = tl.where(is_term, tr10, or10); rm11 = tl.where(is_term, tr11, or11); rm12 = tl.where(is_term, tr12, or12)
        rm20 = tl.where(is_term, tr20, or20); rm21 = tl.where(is_term, tr21, or21); rm22 = tl.where(is_term, tr22, or22)
        tol_p = tl.where(is_term, t_tol_p, o_tol_p)
        tol_r = tl.where(is_term, t_tol_r, o_tol_r)
        rot_tr = rm00 + rm11 + rm22
        pos_tr = pm00 + pm11 + pm22
        active = mh & (h < cnt) & ((pos_tr + rot_tr) > 0.0)

        best_score = tl.full([BLOCK_H], float("inf"), dtype=tl.float32)
        best_cp = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_cq = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_dp = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_dq = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_fpx = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_fpy = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_fpz = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_gqw = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_gqx = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_gqy = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_gqz = tl.zeros([BLOCK_H], dtype=tl.float32)
        best_gidx = tl.zeros([BLOCK_H], dtype=tl.int32)

        for g_idx in range(0, G):
            if GOAL_H_VARY:
                ghl = ((gid * H + h) * L + l) * G + g_idx
                gpx = tl.load(goal_p_ptr + ghl * 3 + 0, mask=mh, other=0.0)
                gpy = tl.load(goal_p_ptr + ghl * 3 + 1, mask=mh, other=0.0)
                gpz = tl.load(goal_p_ptr + ghl * 3 + 2, mask=mh, other=0.0)
                gqw = tl.load(goal_q_ptr + ghl * 4 + 0, mask=mh, other=1.0)
                gqx = tl.load(goal_q_ptr + ghl * 4 + 1, mask=mh, other=0.0)
                gqy = tl.load(goal_q_ptr + ghl * 4 + 2, mask=mh, other=0.0)
                gqz = tl.load(goal_q_ptr + ghl * 4 + 3, mask=mh, other=0.0)
            else:
                g_off = (gid * L + l) * G + g_idx
                gpx = tl.load(goal_p_ptr + g_off * 3 + 0)
                gpy = tl.load(goal_p_ptr + g_off * 3 + 1)
                gpz = tl.load(goal_p_ptr + g_off * 3 + 2)
                gqw = tl.load(goal_q_ptr + g_off * 4 + 0)
                gqx = tl.load(goal_q_ptr + g_off * 4 + 1)
                gqy = tl.load(goal_q_ptr + g_off * 4 + 2)
                gqz = tl.load(goal_q_ptr + g_off * 4 + 3)

            iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
            k_s = 2.0 * iqw * iqw - 1.0
            kg_s = 2.0 * gqw * gqw - 1.0

            dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
            dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
            crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
            dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
            dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
            dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
            dx = w_gf * dx_gf + w_ngf * dx0
            dy = w_gf * dy_gf + w_ngf * dy0
            dz = w_gf * dz_gf + w_ngf * dz0

            rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
            rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
            ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
            rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

            rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
            rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
            ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
            rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

            rw_raw = w_gf * rw_a + w_ngf * rw_b
            rvx_raw = w_gf * rx_a1 + w_ngf * rx_b1
            rvy_raw = w_gf * ry_a1 + w_ngf * ry_b1
            rvz_raw = w_gf * rz_a1 + w_ngf * rz_b1

            mdx = pm00 * dx + pm01 * dy + pm02 * dz
            mdy = pm10 * dx + pm11 * dy + pm12 * dz
            mdz = pm20 * dx + pm21 * dy + pm22 * dz
            pos_sq = tl.maximum(dx * mdx + dy * mdy + dz * mdz, 0.0)
            dist_p_raw = tl.sqrt(pos_sq)
            live_pos = dist_p_raw > tol_p
            cost_p = tl.where(active & live_pos, 0.5 * wp * pos_sq, 0.0)
            dist_p = tl.where(active & live_pos, dist_p_raw, 0.0)
            gpx_l = tl.where(live_pos, wp * mdx, 0.0)
            gpy_l = tl.where(live_pos, wp * mdy, 0.0)
            gpz_l = tl.where(live_pos, wp * mdz, 0.0)

            rnrm = tl.maximum(tl.sqrt(rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw), 1.0e-20)
            inv_rn = 1.0 / rnrm
            rw = rw_raw * inv_rn; rvx = rvx_raw * inv_rn; rvy = rvy_raw * inv_rn; rvz = rvz_raw * inv_rn
            first = tl.where(rvx != 0.0, rvx, tl.where(rvy != 0.0, rvy, rvz))
            flip = (rw < 0.0) | ((rw == 0.0) & (first < 0.0))
            rw = tl.where(flip, -rw, rw)
            rvx = tl.where(flip, -rvx, rvx)
            rvy = tl.where(flip, -rvy, rvy)
            rvz = tl.where(flip, -rvz, rvz)

            ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz
            mex = rm00 * ex + rm01 * ey + rm02 * ez
            mey = rm10 * ex + rm11 * ey + rm12 * ez
            mez = rm20 * ex + rm21 * ey + rm22 * ez
            rot_sq = tl.maximum(ex * mex + ey * mey + ez * mez, 0.0)
            dist_q_raw = tl.sqrt(rot_sq)
            live_rot = (dist_q_raw > tol_r) & (rot_tr > 0.0) & (wq_nz > 0.5)
            cost_q = tl.where(active & live_rot, wq * rot_sq, 0.0)
            dist_q = tl.where(active & live_rot, dist_q_raw, 0.0)

            gx_r = 2.0 * wq * mex; gy_r = 2.0 * wq * mey; gz_r = 2.0 * wq * mez
            ax_g = tl.where(live_rot, rw * gx_r + (rvy * gz_r - rvz * gy_r), 0.0)
            ay_g = tl.where(live_rot, rw * gy_r + (rvz * gx_r - rvx * gz_r), 0.0)
            az_g = tl.where(live_rot, rw * gz_r + (rvx * gy_r - rvy * gx_r), 0.0)

            dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
            gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
            gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
            gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
            fpx = tl.where(active, w_gf * gpx_r + w_ngf * gpx_l, 0.0)
            fpy = tl.where(active, w_gf * gpy_r + w_ngf * gpy_l, 0.0)
            fpz = tl.where(active, w_gf * gpz_r + w_ngf * gpz_l, 0.0)

            da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
            ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
            ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
            az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
            fax = w_gf * ax_r + w_ngf * ax_g
            fay = w_gf * ay_r + w_ngf * ay_g
            faz = w_gf * az_r + w_ngf * az_g

            gqw_o = tl.where(active, -(fax * cqx + fay * cqy + faz * cqz) * inv_cq2, 0.0)
            gqx_o = tl.where(active, (fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2, 0.0)
            gqy_o = tl.where(active, (fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2, 0.0)
            gqz_o = tl.where(active, (faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2, 0.0)

            if G == 1:
                best_cp = cost_p; best_cq = cost_q
                best_dp = dist_p; best_dq = dist_q
                best_fpx = fpx; best_fpy = fpy; best_fpz = fpz
                best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o
            else:
                score = cost_p + cost_q
                upd = (g_idx == 0) | (score < best_score)
                best_score = tl.where(upd, score, best_score)
                best_cp = tl.where(upd, cost_p, best_cp); best_cq = tl.where(upd, cost_q, best_cq)
                best_dp = tl.where(upd, dist_p, best_dp); best_dq = tl.where(upd, dist_q, best_dq)
                best_fpx = tl.where(upd, fpx, best_fpx); best_fpy = tl.where(upd, fpy, best_fpy); best_fpz = tl.where(upd, fpz, best_fpz)
                best_gqw = tl.where(upd, gqw_o, best_gqw); best_gqx = tl.where(upd, gqx_o, best_gqx)
                best_gqy = tl.where(upd, gqy_o, best_gqy); best_gqz = tl.where(upd, gqz_o, best_gqz)
                best_gidx = tl.where(upd, g_idx, best_gidx)

        final_gidx = tl.where(active, best_gidx, 0).to(out_gidx_ptr.dtype.element_ty)
        tl.store(out_pdist_ptr + bhl, best_dp, mask=mh)
        tl.store(out_rdist_ptr + bhl, best_dq, mask=mh)
        tl.store(out_gidx_ptr + bhl, final_gidx, mask=mh)
        tl.store(out_dist_ptr + bhl * 2 + 0, best_cp, mask=mh)
        tl.store(out_dist_ptr + bhl * 2 + 1, best_cq, mask=mh)
        tl.store(out_pgrad_ptr + bhl * 3 + 0, best_fpx, mask=mh)
        tl.store(out_pgrad_ptr + bhl * 3 + 1, best_fpy, mask=mh)
        tl.store(out_pgrad_ptr + bhl * 3 + 2, best_fpz, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 0, best_gqw, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 1, best_gqx, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 2, best_gqy, mask=mh)
        tl.store(out_rgrad_ptr + bhl * 4 + 3, best_gqz, mask=mh)




@triton.jit
def _v2_quadratic_tool_pose_zero_all_kernel(
    out_dist_ptr,   # [N, 2]
    out_pdist_ptr,  # [N]
    out_rdist_ptr,  # [N]
    out_pgrad_ptr,  # [N, 3]
    out_rgrad_ptr,  # [N, 4]
    out_gidx_ptr,   # [N]
    N,
    BLOCK_N: tl.constexpr,
):
    """Fused 1-launch coalesced zero-fill of all 6 quadratic tool pose outputs."""
    p = tl.program_id(0)
    idx = p * BLOCK_N + tl.arange(0, BLOCK_N)
    m = idx < N
    z = tl.zeros([BLOCK_N], dtype=tl.float32)
    zi = tl.zeros([BLOCK_N], dtype=out_gidx_ptr.dtype.element_ty)
    tl.store(out_pdist_ptr + idx, z, mask=m)
    tl.store(out_rdist_ptr + idx, z, mask=m)
    tl.store(out_gidx_ptr + idx, zi, mask=m)

    idx2 = p * (2 * BLOCK_N) + tl.arange(0, 2 * BLOCK_N)
    tl.store(out_dist_ptr + idx2, tl.zeros([2 * BLOCK_N], dtype=tl.float32), mask=idx2 < (2 * N))

    i3 = tl.arange(0, 4 * BLOCK_N)
    idx3 = p * (3 * BLOCK_N) + i3
    tl.store(out_pgrad_ptr + idx3, tl.zeros([4 * BLOCK_N], dtype=tl.float32), mask=(i3 < (3 * BLOCK_N)) & (idx3 < (3 * N)))

    idx4 = p * (4 * BLOCK_N) + i3
    tl.store(out_rgrad_ptr + idx4, tl.zeros([4 * BLOCK_N], dtype=tl.float32), mask=idx4 < (4 * N))


@triton.jit
def _v2_unpack_pose_metrics_soa_kernel(
    soa_f_ptr,      # [4, L, B] -> (pdist, rdist, dist0, dist1)
    soa_gi_ptr,     # [L, B] int32
    out_dist_ptr,   # [B, L, 2]
    out_pdist_ptr,  # [B, L]
    out_rdist_ptr,  # [B, L]
    out_gidx_ptr,   # [B, L]
    B,
    L: tl.constexpr,
    TL: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Coalesced 2D UB transpose unpacking [4, L, B] + [L, B] -> AoS [B, L] & [B, L, 2] with ZERO strided stores!"""
    b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    li = tl.arange(0, TL)
    mb = b < B
    ml = li < L
    m_in = ml[:, None] & mb[None, :]
    m_out = mb[:, None] & ml[None, :]
    lb = L * B

    pd = tl.load(soa_f_ptr + 0 * lb + li[:, None] * B + b[None, :], mask=m_in, other=0.0)
    rd = tl.load(soa_f_ptr + 1 * lb + li[:, None] * B + b[None, :], mask=m_in, other=0.0)
    d0 = tl.load(soa_f_ptr + 2 * lb + li[:, None] * B + b[None, :], mask=m_in, other=0.0)
    d1 = tl.load(soa_f_ptr + 3 * lb + li[:, None] * B + b[None, :], mask=m_in, other=0.0)
    gi = tl.load(soa_gi_ptr + li[:, None] * B + b[None, :], mask=m_in, other=0)

    tl.store(out_pdist_ptr + b[:, None] * L + li[None, :], tl.trans(pd), mask=m_out)
    tl.store(out_rdist_ptr + b[:, None] * L + li[None, :], tl.trans(rd), mask=m_out)
    tl.store(out_gidx_ptr + b[:, None] * L + li[None, :], tl.trans(gi).to(out_gidx_ptr.dtype.element_ty), mask=m_out)

    d01 = tl.reshape(tl.join(tl.trans(d0), tl.trans(d1)), (BLOCK_B, TL * 2))
    c2 = tl.arange(0, TL * 2)
    tl.store(out_dist_ptr + b[:, None] * (2 * L) + c2[None, :], d01, mask=mb[:, None] & (c2[None, :] < (2 * L)))


@triton.jit
def _v2_pack_aos_pose_h1_to_soa_kernel(
    cur_p_ptr, cur_q_ptr,  # [B, L, 3], [B, L, 4]
    pose_soa_ptr,          # [L * 7, B]
    B,
    L: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Coalesced 2D UB transpose packing AoS [B, L, 3/4] -> SoA [L*7, B] when FK pose_soa is absent."""
    b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    l = tl.program_id(1)
    mb = b < B
    c4 = tl.arange(0, 4)
    p = tl.load(cur_p_ptr + (b[:, None] * L + l) * 3 + c4[None, :], mask=mb[:, None] & (c4[None, :] < 3), other=0.0)
    q = tl.load(cur_q_ptr + (b[:, None] * L + l) * 4 + c4[None, :], mask=mb[:, None], other=0.0)
    tl.store(pose_soa_ptr + (l * 7 + c4[:, None]) * B + b[None, :], tl.trans(p), mask=(c4[:, None] < 3) & mb[None, :])
    tl.store(pose_soa_ptr + (l * 7 + 3 + c4[:, None]) * B + b[None, :], tl.trans(q), mask=mb[None, :])


@triton.jit
def _v2_unpack_grad_soa_h1_to_aos_kernel(
    pgrad_soa_ptr, rgrad_soa_ptr,  # [L*3, B], [L*4, B]
    out_pgrad_ptr, out_rgrad_ptr,  # [B, L, 3], [B, L, 4]
    B,
    L: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Coalesced 2D UB transpose unpacking SoA grads [L*3/4, B] -> AoS [B, L, 3/4] when WRITE_GRAD_SOA=False."""
    b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    l = tl.program_id(1)
    mb = b < B
    c4 = tl.arange(0, 4)
    pg = tl.load(pgrad_soa_ptr + (l * 3 + c4[:, None]) * B + b[None, :], mask=(c4[:, None] < 3) & mb[None, :], other=0.0)
    rg = tl.load(rgrad_soa_ptr + (l * 4 + c4[:, None]) * B + b[None, :], mask=mb[None, :], other=0.0)
    tl.store(out_pgrad_ptr + (b[:, None] * L + l) * 3 + c4[None, :], tl.trans(pg), mask=mb[:, None] & (c4[None, :] < 3))
    tl.store(out_rgrad_ptr + (b[:, None] * L + l) * 4 + c4[None, :], tl.trans(rg), mask=mb[:, None])


@triton.jit
def _v2_quadratic_tool_pose_h1_soa_kernel(
    pose_soa_ptr,   # [L*7, B] 100% unit-stride!
    goal_p_ptr,     # [NG, 1, L, G, 3]
    goal_q_ptr,     # [NG, 1, L, G, 4]
    idxs_goal_ptr,  # [B] int32
    valid_steps_ptr,# [B] int32
    weights_ptr,    # [2]
    pos_m_ptr,      # [2*L, 9]
    rot_m_ptr,      # [2*L, 9]
    pose_tol_ptr,   # [2*L, 2]
    err_frame_ptr,  # [L] int32
    out_mf_ptr,     # [4, L, B] (pdist, rdist, dist0, dist1) 100% unit-stride!
    out_mgi_ptr,    # [L, B] int32 100% unit-stride!
    out_pgrad_ptr,  # [L*3, B] 100% unit-stride!
    out_rgrad_ptr,  # [L*4, B] 100% unit-stride!
    B,
    L: tl.constexpr,
    G: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """100% Zero-Gather, 100% Unit-Stride SoA Multi-Link H==1 Quadratic Tool Pose (IK & SeedIK).
    Scalar group-peeling handles ANY arbitrary idxs_goal pattern with ZERO indirect vector gathers in IR!
    """
    b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    l = tl.program_id(1)
    mb = b < B

    gid = tl.load(idxs_goal_ptr + b, mask=mb, other=0)
    cnt = tl.load(valid_steps_ptr + b, mask=mb, other=0)
    valid_step = mb & (cnt > 0)

    tm_off = l * 9
    tp00 = tl.load(pos_m_ptr + tm_off + 0); tp01 = tl.load(pos_m_ptr + tm_off + 1); tp02 = tl.load(pos_m_ptr + tm_off + 2)
    tp10 = tl.load(pos_m_ptr + tm_off + 3); tp11 = tl.load(pos_m_ptr + tm_off + 4); tp12 = tl.load(pos_m_ptr + tm_off + 5)
    tp20 = tl.load(pos_m_ptr + tm_off + 6); tp21 = tl.load(pos_m_ptr + tm_off + 7); tp22 = tl.load(pos_m_ptr + tm_off + 8)
    tr00 = tl.load(rot_m_ptr + tm_off + 0); tr01 = tl.load(rot_m_ptr + tm_off + 1); tr02 = tl.load(rot_m_ptr + tm_off + 2)
    tr10 = tl.load(rot_m_ptr + tm_off + 3); tr11 = tl.load(rot_m_ptr + tm_off + 4); tr12 = tl.load(rot_m_ptr + tm_off + 5)
    tr20 = tl.load(rot_m_ptr + tm_off + 6); tr21 = tl.load(rot_m_ptr + tm_off + 7); tr22 = tl.load(rot_m_ptr + tm_off + 8)

    tol_p = tl.load(pose_tol_ptr + l * 2 + 0)
    tol_r = tl.load(pose_tol_ptr + l * 2 + 1)
    w_gf = tl.where(tl.load(err_frame_ptr + l) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    wq_nz = tl.where(wq != 0.0, 1.0, 0.0)
    rot_tr = tr00 + tr11 + tr22
    pos_tr = tp00 + tp11 + tp22
    active = valid_step & ((pos_tr + rot_tr) > 0.0)

    lb = l * 7
    cpx = tl.load(pose_soa_ptr + (lb + 0) * B + b, mask=mb, other=0.0)
    cpy = tl.load(pose_soa_ptr + (lb + 1) * B + b, mask=mb, other=0.0)
    cpz = tl.load(pose_soa_ptr + (lb + 2) * B + b, mask=mb, other=0.0)
    cqw = tl.load(pose_soa_ptr + (lb + 3) * B + b, mask=mb, other=1.0)
    cqx = tl.load(pose_soa_ptr + (lb + 4) * B + b, mask=mb, other=0.0)
    cqy = tl.load(pose_soa_ptr + (lb + 5) * B + b, mask=mb, other=0.0)
    cqz = tl.load(pose_soa_ptr + (lb + 6) * B + b, mask=mb, other=0.0)
    inv_cq2 = 2.0 / tl.maximum(cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz, 1.0e-30)

    best_score = tl.full([BLOCK_B], float("inf"), dtype=tl.float32)
    best_cp = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_cq = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_dp = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_dq = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_fpx = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_fpy = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_fpz = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_gqw = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_gqx = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_gqy = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_gqz = tl.zeros([BLOCK_B], dtype=tl.float32)
    best_gidx = tl.zeros([BLOCK_B], dtype=tl.int32)

    b0 = tl.program_id(0) * BLOCK_B
    g_a = tl.load(idxs_goal_ptr + tl.minimum(b0, B - 1))
    g_m = tl.load(idxs_goal_ptr + tl.minimum(b0 + (BLOCK_B // 2), B - 1))
    g_z = tl.load(idxs_goal_ptr + tl.minimum(b0 + BLOCK_B - 1, B - 1))
    all_1 = tl.sum((valid_step & (gid != g_a)).to(tl.int32), axis=0) == 0
    all_2 = tl.sum((valid_step & (gid != g_a) & (gid != g_z)).to(tl.int32), axis=0) == 0
    all_3 = tl.sum((valid_step & (gid != g_a) & (gid != g_m) & (gid != g_z)).to(tl.int32), axis=0) == 0
    is_ga = gid == g_a
    is_gm = gid == g_m
    bi_loc = tl.arange(0, BLOCK_B)

    for g_idx in range(0, G):
        if all_1:
            gh0 = (g_a * L + l) * G + g_idx
            gpx = tl.full([BLOCK_B], tl.load(goal_p_ptr + gh0 * 3 + 0), dtype=tl.float32)
            gpy = tl.full([BLOCK_B], tl.load(goal_p_ptr + gh0 * 3 + 1), dtype=tl.float32)
            gpz = tl.full([BLOCK_B], tl.load(goal_p_ptr + gh0 * 3 + 2), dtype=tl.float32)
            gqw = tl.full([BLOCK_B], tl.load(goal_q_ptr + gh0 * 4 + 0), dtype=tl.float32)
            gqx = tl.full([BLOCK_B], tl.load(goal_q_ptr + gh0 * 4 + 1), dtype=tl.float32)
            gqy = tl.full([BLOCK_B], tl.load(goal_q_ptr + gh0 * 4 + 2), dtype=tl.float32)
            gqz = tl.full([BLOCK_B], tl.load(goal_q_ptr + gh0 * 4 + 3), dtype=tl.float32)
        elif all_2:
            gh0 = (g_a * L + l) * G + g_idx
            gh1 = (g_z * L + l) * G + g_idx
            gpx = tl.where(is_ga, tl.load(goal_p_ptr + gh0 * 3 + 0), tl.load(goal_p_ptr + gh1 * 3 + 0))
            gpy = tl.where(is_ga, tl.load(goal_p_ptr + gh0 * 3 + 1), tl.load(goal_p_ptr + gh1 * 3 + 1))
            gpz = tl.where(is_ga, tl.load(goal_p_ptr + gh0 * 3 + 2), tl.load(goal_p_ptr + gh1 * 3 + 2))
            gqw = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 0), tl.load(goal_q_ptr + gh1 * 4 + 0))
            gqx = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 1), tl.load(goal_q_ptr + gh1 * 4 + 1))
            gqy = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 2), tl.load(goal_q_ptr + gh1 * 4 + 2))
            gqz = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 3), tl.load(goal_q_ptr + gh1 * 4 + 3))
        elif all_3:
            gh0 = (g_a * L + l) * G + g_idx
            gh1 = (g_m * L + l) * G + g_idx
            gh2 = (g_z * L + l) * G + g_idx
            gpx = tl.where(is_ga, tl.load(goal_p_ptr + gh0 * 3 + 0), tl.where(is_gm, tl.load(goal_p_ptr + gh1 * 3 + 0), tl.load(goal_p_ptr + gh2 * 3 + 0)))
            gpy = tl.where(is_ga, tl.load(goal_p_ptr + gh0 * 3 + 1), tl.where(is_gm, tl.load(goal_p_ptr + gh1 * 3 + 1), tl.load(goal_p_ptr + gh2 * 3 + 1)))
            gpz = tl.where(is_ga, tl.load(goal_p_ptr + gh0 * 3 + 2), tl.where(is_gm, tl.load(goal_p_ptr + gh1 * 3 + 2), tl.load(goal_p_ptr + gh2 * 3 + 2)))
            gqw = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 0), tl.where(is_gm, tl.load(goal_q_ptr + gh1 * 4 + 0), tl.load(goal_q_ptr + gh2 * 4 + 0)))
            gqx = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 1), tl.where(is_gm, tl.load(goal_q_ptr + gh1 * 4 + 1), tl.load(goal_q_ptr + gh2 * 4 + 1)))
            gqy = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 2), tl.where(is_gm, tl.load(goal_q_ptr + gh1 * 4 + 2), tl.load(goal_q_ptr + gh2 * 4 + 2)))
            gqz = tl.where(is_ga, tl.load(goal_q_ptr + gh0 * 4 + 3), tl.where(is_gm, tl.load(goal_q_ptr + gh1 * 4 + 3), tl.load(goal_q_ptr + gh2 * 4 + 3)))
        else:
            gpx = tl.zeros([BLOCK_B], dtype=tl.float32)
            gpy = tl.zeros([BLOCK_B], dtype=tl.float32)
            gpz = tl.zeros([BLOCK_B], dtype=tl.float32)
            gqw = tl.full([BLOCK_B], 1.0, dtype=tl.float32)
            gqx = tl.zeros([BLOCK_B], dtype=tl.float32)
            gqy = tl.zeros([BLOCK_B], dtype=tl.float32)
            gqz = tl.zeros([BLOCK_B], dtype=tl.float32)
            for k in range(0, BLOCK_B):
                if (b0 + k) < B:
                    gk = tl.load(idxs_goal_ptr + b0 + k)
                    ghk = (gk * L + l) * G + g_idx
                    mk = bi_loc == k
                    gpx = tl.where(mk, tl.load(goal_p_ptr + ghk * 3 + 0), gpx)
                    gpy = tl.where(mk, tl.load(goal_p_ptr + ghk * 3 + 1), gpy)
                    gpz = tl.where(mk, tl.load(goal_p_ptr + ghk * 3 + 2), gpz)
                    gqw = tl.where(mk, tl.load(goal_q_ptr + ghk * 4 + 0), gqw)
                    gqx = tl.where(mk, tl.load(goal_q_ptr + ghk * 4 + 1), gqx)
                    gqy = tl.where(mk, tl.load(goal_q_ptr + ghk * 4 + 2), gqy)
                    gqz = tl.where(mk, tl.load(goal_q_ptr + ghk * 4 + 3), gqz)

        iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
        k_s = 2.0 * iqw * iqw - 1.0
        kg_s = 2.0 * gqw * gqw - 1.0

        dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
        dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
        crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
        dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
        dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
        dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
        dx = w_gf * dx_gf + w_ngf * dx0
        dy = w_gf * dy_gf + w_ngf * dy0
        dz = w_gf * dz_gf + w_ngf * dz0

        rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
        rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
        ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
        rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

        rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
        rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
        ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
        rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

        rw_raw = w_gf * rw_a + w_ngf * rw_b
        rvx_raw = w_gf * rx_a1 + w_ngf * rx_b1
        rvy_raw = w_gf * ry_a1 + w_ngf * ry_b1
        rvz_raw = w_gf * rz_a1 + w_ngf * rz_b1

        mdx = tp00 * dx + tp01 * dy + tp02 * dz
        mdy = tp10 * dx + tp11 * dy + tp12 * dz
        mdz = tp20 * dx + tp21 * dy + tp22 * dz
        pos_sq_raw = dx * mdx + dy * mdy + dz * mdz
        pos_nan = pos_sq_raw != pos_sq_raw
        pos_sq = tl.where(pos_nan, pos_sq_raw, tl.maximum(pos_sq_raw, 0.0))
        dist_p_raw = tl.sqrt(pos_sq)
        live_pos = dist_p_raw > tol_p
        cost_p = tl.where(active & pos_nan, pos_sq_raw, tl.where(active & live_pos, 0.5 * wp * pos_sq, 0.0))
        dist_p = tl.where(active & pos_nan, pos_sq_raw, tl.where(active & live_pos, dist_p_raw, 0.0))
        gpx_l = tl.where(live_pos, wp * mdx, 0.0)
        gpy_l = tl.where(live_pos, wp * mdy, 0.0)
        gpz_l = tl.where(live_pos, wp * mdz, 0.0)

        rnrm = tl.maximum(tl.sqrt(rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw), 1.0e-20)
        inv_rn = 1.0 / rnrm
        rw = rw_raw * inv_rn; rvx = rvx_raw * inv_rn; rvy = rvy_raw * inv_rn; rvz = rvz_raw * inv_rn
        first = tl.where(rvx != 0.0, rvx, tl.where(rvy != 0.0, rvy, rvz))
        flip = (rw < 0.0) | ((rw == 0.0) & (first < 0.0))
        rw = tl.where(flip, -rw, rw)
        rvx = tl.where(flip, -rvx, rvx)
        rvy = tl.where(flip, -rvy, rvy)
        rvz = tl.where(flip, -rvz, rvz)

        ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz
        mex = tr00 * ex + tr01 * ey + tr02 * ez
        mey = tr10 * ex + tr11 * ey + tr12 * ez
        mez = tr20 * ex + tr21 * ey + tr22 * ez
        rot_sq_raw = ex * mex + ey * mey + ez * mez
        rot_nan = rot_sq_raw != rot_sq_raw
        rot_sq = tl.where(rot_nan, rot_sq_raw, tl.maximum(rot_sq_raw, 0.0))
        dist_q_raw = tl.sqrt(rot_sq)
        live_rot = (dist_q_raw > tol_r) & (rot_tr > 0.0) & (wq_nz > 0.5)
        cost_q = tl.where(active & rot_nan, rot_sq_raw, tl.where(active & live_rot, wq * rot_sq, 0.0))
        dist_q = tl.where(active & rot_nan, rot_sq_raw, tl.where(active & live_rot, dist_q_raw, 0.0))

        gx_r = 2.0 * wq * mex; gy_r = 2.0 * wq * mey; gz_r = 2.0 * wq * mez
        ax_g = tl.where(live_rot, rw * gx_r + (rvy * gz_r - rvz * gy_r), 0.0)
        ay_g = tl.where(live_rot, rw * gy_r + (rvz * gx_r - rvx * gz_r), 0.0)
        az_g = tl.where(live_rot, rw * gz_r + (rvx * gy_r - rvy * gx_r), 0.0)

        dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
        gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
        gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
        gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
        fpx = tl.where(active, w_gf * gpx_r + w_ngf * gpx_l, 0.0)
        fpy = tl.where(active, w_gf * gpy_r + w_ngf * gpy_l, 0.0)
        fpz = tl.where(active, w_gf * gpz_r + w_ngf * gpz_l, 0.0)

        da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
        ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
        ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
        az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
        fax = w_gf * ax_r + w_ngf * ax_g
        fay = w_gf * ay_r + w_ngf * ay_g
        faz = w_gf * az_r + w_ngf * az_g

        gqw_o = tl.where(active, -(fax * cqx + fay * cqy + faz * cqz) * inv_cq2, 0.0)
        gqx_o = tl.where(active, (fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2, 0.0)
        gqy_o = tl.where(active, (fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2, 0.0)
        gqz_o = tl.where(active, (faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2, 0.0)

        if G == 1:
            best_cp = cost_p; best_cq = cost_q
            best_dp = dist_p; best_dq = dist_q
            best_fpx = fpx; best_fpy = fpy; best_fpz = fpz
            best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o
        else:
            score = cost_p + cost_q
            upd = (g_idx == 0) | (score < best_score)
            best_score = tl.where(upd, score, best_score)
            best_cp = tl.where(upd, cost_p, best_cp); best_cq = tl.where(upd, cost_q, best_cq)
            best_dp = tl.where(upd, dist_p, best_dp); best_dq = tl.where(upd, dist_q, best_dq)
            best_fpx = tl.where(upd, fpx, best_fpx); best_fpy = tl.where(upd, fpy, best_fpy); best_fpz = tl.where(upd, fpz, best_fpz)
            best_gqw = tl.where(upd, gqw_o, best_gqw); best_gqx = tl.where(upd, gqx_o, best_gqx)
            best_gqy = tl.where(upd, gqy_o, best_gqy); best_gqz = tl.where(upd, gqz_o, best_gqz)
            best_gidx = tl.where(upd, g_idx, best_gidx)

    l_off = l * B + b
    lb_tot = L * B
    tl.store(out_mf_ptr + 0 * lb_tot + l_off, best_dp, mask=mb)
    tl.store(out_mf_ptr + 1 * lb_tot + l_off, best_dq, mask=mb)
    tl.store(out_mf_ptr + 2 * lb_tot + l_off, best_cp, mask=mb)
    tl.store(out_mf_ptr + 3 * lb_tot + l_off, best_cq, mask=mb)
    tl.store(out_mgi_ptr + l_off, tl.where(active, best_gidx, 0), mask=mb)

    tl.store(out_pgrad_ptr + (l * 3 + 0) * B + b, best_fpx, mask=mb)
    tl.store(out_pgrad_ptr + (l * 3 + 1) * B + b, best_fpy, mask=mb)
    tl.store(out_pgrad_ptr + (l * 3 + 2) * B + b, best_fpz, mask=mb)
    tl.store(out_rgrad_ptr + (l * 4 + 0) * B + b, best_gqw, mask=mb)
    tl.store(out_rgrad_ptr + (l * 4 + 1) * B + b, best_gqx, mask=mb)
    tl.store(out_rgrad_ptr + (l * 4 + 2) * B + b, best_gqy, mask=mb)
    tl.store(out_rgrad_ptr + (l * 4 + 3) * B + b, best_gqz, mask=mb)


@triton.jit
def _v2_quadratic_tool_pose_ml_term_kernel(
    cur_p_ptr, cur_q_ptr,       # AoS: [B, H, L, 3/4]; SoA: cur_p_ptr=[L*7, B*H]
    goal_p_ptr, goal_q_ptr,     # [NG, GH, L, G, 3/4]
    idxs_goal_ptr,              # [B] int32
    valid_steps_ptr,            # [B] int32
    weights_ptr,                # [2]
    pos_m_ptr,                  # [2*L, 9]
    rot_m_ptr,                  # [2*L, 9]
    pose_tol_ptr,               # [2*L, 2]
    err_frame_ptr,              # [L] int32
    out_dist_ptr,               # [B, H, L, 2] (pre-zeroed!)
    out_pdist_ptr,              # [B, H, L] (pre-zeroed!)
    out_rdist_ptr,              # [B, H, L] (pre-zeroed!)
    out_pgrad_ptr,              # [B, H, L, 3] or [L*3, B*H] (pre-zeroed!)
    out_rgrad_ptr,              # [B, H, L, 4] or [L*4, B*H] (pre-zeroed!)
    out_gidx_ptr,               # [B, H, L] (pre-zeroed!)
    B,
    H: tl.constexpr,
    L: tl.constexpr,
    G: tl.constexpr,
    GOAL_H_VARY: tl.constexpr,
    POSE_IS_SOA: tl.constexpr,
    WRITE_GRAD_SOA: tl.constexpr,
):
    """Scalar-per-(b,l) Multi-Link Terminal-Only Quadratic Tool Pose (TrajOpt: B*L tiny terminal poses!)."""
    b = tl.program_id(0)
    l = tl.program_id(1)
    cnt = tl.load(valid_steps_ptr + b)
    h_t = cnt - 1
    if (cnt <= 0) | (h_t >= H):
        return

    gid = tl.load(idxs_goal_ptr + b)
    tm_off = l * 9
    tp00 = tl.load(pos_m_ptr + tm_off + 0); tp01 = tl.load(pos_m_ptr + tm_off + 1); tp02 = tl.load(pos_m_ptr + tm_off + 2)
    tp10 = tl.load(pos_m_ptr + tm_off + 3); tp11 = tl.load(pos_m_ptr + tm_off + 4); tp12 = tl.load(pos_m_ptr + tm_off + 5)
    tp20 = tl.load(pos_m_ptr + tm_off + 6); tp21 = tl.load(pos_m_ptr + tm_off + 7); tp22 = tl.load(pos_m_ptr + tm_off + 8)
    tr00 = tl.load(rot_m_ptr + tm_off + 0); tr01 = tl.load(rot_m_ptr + tm_off + 1); tr02 = tl.load(rot_m_ptr + tm_off + 2)
    tr10 = tl.load(rot_m_ptr + tm_off + 3); tr11 = tl.load(rot_m_ptr + tm_off + 4); tr12 = tl.load(rot_m_ptr + tm_off + 5)
    tr20 = tl.load(rot_m_ptr + tm_off + 6); tr21 = tl.load(rot_m_ptr + tm_off + 7); tr22 = tl.load(rot_m_ptr + tm_off + 8)
    rot_tr = tr00 + tr11 + tr22
    pos_tr = tp00 + tp11 + tp22
    if (pos_tr + rot_tr) <= 0.0:
        return

    tol_p = tl.load(pose_tol_ptr + l * 2 + 0)
    tol_r = tl.load(pose_tol_ptr + l * 2 + 1)
    w_gf = tl.where(tl.load(err_frame_ptr + l) == 1, 1.0, 0.0)
    w_ngf = 1.0 - w_gf
    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    wq_nz = tl.where(wq != 0.0, 1.0, 0.0)

    n_tot = B * H
    n_idx = b * H + h_t
    bhl = n_idx * L + l
    if POSE_IS_SOA:
        lb = l * 7
        cpx = tl.load(cur_p_ptr + (lb + 0) * n_tot + n_idx)
        cpy = tl.load(cur_p_ptr + (lb + 1) * n_tot + n_idx)
        cpz = tl.load(cur_p_ptr + (lb + 2) * n_tot + n_idx)
        cqw = tl.load(cur_p_ptr + (lb + 3) * n_tot + n_idx)
        cqx = tl.load(cur_p_ptr + (lb + 4) * n_tot + n_idx)
        cqy = tl.load(cur_p_ptr + (lb + 5) * n_tot + n_idx)
        cqz = tl.load(cur_p_ptr + (lb + 6) * n_tot + n_idx)
    else:
        cpx = tl.load(cur_p_ptr + bhl * 3 + 0)
        cpy = tl.load(cur_p_ptr + bhl * 3 + 1)
        cpz = tl.load(cur_p_ptr + bhl * 3 + 2)
        cqw = tl.load(cur_q_ptr + bhl * 4 + 0)
        cqx = tl.load(cur_q_ptr + bhl * 4 + 1)
        cqy = tl.load(cur_q_ptr + bhl * 4 + 2)
        cqz = tl.load(cur_q_ptr + bhl * 4 + 3)
    inv_cq2 = 2.0 / tl.maximum(cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz, 1.0e-30)

    best_score = float("inf")
    best_cp = 0.0; best_cq = 0.0; best_dp = 0.0; best_dq = 0.0
    best_fpx = 0.0; best_fpy = 0.0; best_fpz = 0.0
    best_gqw = 0.0; best_gqx = 0.0; best_gqy = 0.0; best_gqz = 0.0
    best_gidx = 0

    for g_idx in range(0, G):
        if GOAL_H_VARY:
            ghl = ((gid * H + h_t) * L + l) * G + g_idx
        else:
            ghl = (gid * L + l) * G + g_idx
        gpx = tl.load(goal_p_ptr + ghl * 3 + 0)
        gpy = tl.load(goal_p_ptr + ghl * 3 + 1)
        gpz = tl.load(goal_p_ptr + ghl * 3 + 2)
        gqw = tl.load(goal_q_ptr + ghl * 4 + 0)
        gqx = tl.load(goal_q_ptr + ghl * 4 + 1)
        gqy = tl.load(goal_q_ptr + ghl * 4 + 2)
        gqz = tl.load(goal_q_ptr + ghl * 4 + 3)

        iqw = gqw; iqx = -gqx; iqy = -gqy; iqz = -gqz
        k_s = 2.0 * iqw * iqw - 1.0
        kg_s = 2.0 * gqw * gqw - 1.0

        dx0 = cpx - gpx; dy0 = cpy - gpy; dz0 = cpz - gpz
        dot_iv = iqx * dx0 + iqy * dy0 + iqz * dz0
        crx = iqy * dz0 - iqz * dy0; cry = iqz * dx0 - iqx * dz0; crz = iqx * dy0 - iqy * dx0
        dx_gf = dx0 * k_s + iqx * (2.0 * dot_iv) + (2.0 * iqw) * crx
        dy_gf = dy0 * k_s + iqy * (2.0 * dot_iv) + (2.0 * iqw) * cry
        dz_gf = dz0 * k_s + iqz * (2.0 * dot_iv) + (2.0 * iqw) * crz
        dx = w_gf * dx_gf + w_ngf * dx0
        dy = w_gf * dy_gf + w_ngf * dy0
        dz = w_gf * dz_gf + w_ngf * dz0

        rw_a = iqw * cqw - (iqx * cqx + iqy * cqy + iqz * cqz)
        rx_a1 = iqw * cqx + cqw * iqx + (iqy * cqz - iqz * cqy)
        ry_a1 = iqw * cqy + cqw * iqy + (iqz * cqx - iqx * cqz)
        rz_a1 = iqw * cqz + cqw * iqz + (iqx * cqy - iqy * cqx)

        rw_b = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)
        rx_b1 = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)
        ry_b1 = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)
        rz_b1 = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)

        rw_raw = w_gf * rw_a + w_ngf * rw_b
        rvx_raw = w_gf * rx_a1 + w_ngf * rx_b1
        rvy_raw = w_gf * ry_a1 + w_ngf * ry_b1
        rvz_raw = w_gf * rz_a1 + w_ngf * rz_b1

        mdx = tp00 * dx + tp01 * dy + tp02 * dz
        mdy = tp10 * dx + tp11 * dy + tp12 * dz
        mdz = tp20 * dx + tp21 * dy + tp22 * dz
        pos_sq = tl.maximum(dx * mdx + dy * mdy + dz * mdz, 0.0)
        dist_p_raw = tl.sqrt(pos_sq)
        live_pos = dist_p_raw > tol_p
        cost_p = tl.where(live_pos, 0.5 * wp * pos_sq, 0.0)
        dist_p = tl.where(live_pos, dist_p_raw, 0.0)
        gpx_l = tl.where(live_pos, wp * mdx, 0.0)
        gpy_l = tl.where(live_pos, wp * mdy, 0.0)
        gpz_l = tl.where(live_pos, wp * mdz, 0.0)

        rnrm = tl.maximum(tl.sqrt(rw_raw * rw_raw + rvx_raw * rvx_raw + rvy_raw * rvy_raw + rvz_raw * rvz_raw), 1.0e-20)
        inv_rn = 1.0 / rnrm
        rw = rw_raw * inv_rn; rvx = rvx_raw * inv_rn; rvy = rvy_raw * inv_rn; rvz = rvz_raw * inv_rn
        first = tl.where(rvx != 0.0, rvx, tl.where(rvy != 0.0, rvy, rvz))
        flip = (rw < 0.0) | ((rw == 0.0) & (first < 0.0))
        rw = tl.where(flip, -rw, rw)
        rvx = tl.where(flip, -rvx, rvx)
        rvy = tl.where(flip, -rvy, rvy)
        rvz = tl.where(flip, -rvz, rvz)

        ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz
        mex = tr00 * ex + tr01 * ey + tr02 * ez
        mey = tr10 * ex + tr11 * ey + tr12 * ez
        mez = tr20 * ex + tr21 * ey + tr22 * ez
        rot_sq = tl.maximum(ex * mex + ey * mey + ez * mez, 0.0)
        dist_q_raw = tl.sqrt(rot_sq)
        live_rot = (dist_q_raw > tol_r) & (rot_tr > 0.0) & (wq_nz > 0.5)
        cost_q = tl.where(live_rot, wq * rot_sq, 0.0)
        dist_q = tl.where(live_rot, dist_q_raw, 0.0)

        gx_r = 2.0 * wq * mex; gy_r = 2.0 * wq * mey; gz_r = 2.0 * wq * mez
        ax_g = tl.where(live_rot, rw * gx_r + (rvy * gz_r - rvz * gy_r), 0.0)
        ay_g = tl.where(live_rot, rw * gy_r + (rvz * gx_r - rvx * gz_r), 0.0)
        az_g = tl.where(live_rot, rw * gz_r + (rvx * gy_r - rvy * gx_r), 0.0)

        dp_g = gqx * gpx_l + gqy * gpy_l + gqz * gpz_l
        gpx_r = gpx_l * kg_s + gqx * (2.0 * dp_g) + (2.0 * gqw) * (gqy * gpz_l - gqz * gpy_l)
        gpy_r = gpy_l * kg_s + gqy * (2.0 * dp_g) + (2.0 * gqw) * (gqz * gpx_l - gqx * gpz_l)
        gpz_r = gpz_l * kg_s + gqz * (2.0 * dp_g) + (2.0 * gqw) * (gqx * gpy_l - gqy * gpx_l)
        fpx = w_gf * gpx_r + w_ngf * gpx_l
        fpy = w_gf * gpy_r + w_ngf * gpy_l
        fpz = w_gf * gpz_r + w_ngf * gpz_l

        da_g = gqx * ax_g + gqy * ay_g + gqz * az_g
        ax_r = ax_g * kg_s + gqx * (2.0 * da_g) + (2.0 * gqw) * (gqy * az_g - gqz * ay_g)
        ay_r = ay_g * kg_s + gqy * (2.0 * da_g) + (2.0 * gqw) * (gqz * ax_g - gqx * az_g)
        az_r = az_g * kg_s + gqz * (2.0 * da_g) + (2.0 * gqw) * (gqx * ay_g - gqy * ax_g)
        fax = w_gf * ax_r + w_ngf * ax_g
        fay = w_gf * ay_r + w_ngf * ay_g
        faz = w_gf * az_r + w_ngf * az_g

        gqw_o = -(fax * cqx + fay * cqy + faz * cqz) * inv_cq2
        gqx_o = (fax * cqw + (fay * cqz - faz * cqy)) * inv_cq2
        gqy_o = (fay * cqw + (faz * cqx - fax * cqz)) * inv_cq2
        gqz_o = (faz * cqw + (fax * cqy - fay * cqx)) * inv_cq2

        score = cost_p + cost_q
        if (g_idx == 0) | (score < best_score):
            best_score = score
            best_cp = cost_p; best_cq = cost_q
            best_dp = dist_p; best_dq = dist_q
            best_fpx = fpx; best_fpy = fpy; best_fpz = fpz
            best_gqw = gqw_o; best_gqx = gqx_o; best_gqy = gqy_o; best_gqz = gqz_o
            best_gidx = g_idx

    tl.store(out_pdist_ptr + bhl, best_dp)
    tl.store(out_rdist_ptr + bhl, best_dq)
    tl.store(out_gidx_ptr + bhl, tl.cast(best_gidx, out_gidx_ptr.dtype.element_ty))
    tl.store(out_dist_ptr + bhl * 2 + 0, best_cp)
    tl.store(out_dist_ptr + bhl * 2 + 1, best_cq)
    if WRITE_GRAD_SOA:
        tl.store(out_pgrad_ptr + (l * 3 + 0) * n_tot + n_idx, best_fpx)
        tl.store(out_pgrad_ptr + (l * 3 + 1) * n_tot + n_idx, best_fpy)
        tl.store(out_pgrad_ptr + (l * 3 + 2) * n_tot + n_idx, best_fpz)
        tl.store(out_rgrad_ptr + (l * 4 + 0) * n_tot + n_idx, best_gqw)
        tl.store(out_rgrad_ptr + (l * 4 + 1) * n_tot + n_idx, best_gqx)
        tl.store(out_rgrad_ptr + (l * 4 + 2) * n_tot + n_idx, best_gqy)
        tl.store(out_rgrad_ptr + (l * 4 + 3) * n_tot + n_idx, best_gqz)
    else:
        tl.store(out_pgrad_ptr + bhl * 3 + 0, best_fpx)
        tl.store(out_pgrad_ptr + bhl * 3 + 1, best_fpy)
        tl.store(out_pgrad_ptr + bhl * 3 + 2, best_fpz)
        tl.store(out_rgrad_ptr + bhl * 4 + 0, best_gqw)
        tl.store(out_rgrad_ptr + bhl * 4 + 1, best_gqx)
        tl.store(out_rgrad_ptr + bhl * 4 + 2, best_gqy)
        tl.store(out_rgrad_ptr + bhl * 4 + 3, best_gqz)


def triton_quadratic_tool_pose(
    current_position, current_quat, goal_position, goal_quat, idxs_goal, valid_steps,
    weights, position_metric, rotation_metric, pose_tolerance, error_frame,
    out_distance, out_position_distance, out_rotation_distance, out_position_gradient,
    out_rotation_gradient, out_goalset_idx,
    _fallback=None,
):
    import triton_v2_costs as tcosts
    from triton_v2_kinematics import _SOA_POSE_BY_PTR, materialize_aos_pose

    if (
        current_position.device.type != "npu"
        or current_position.dtype != torch.float32
        or goal_position.ndim != 5
    ):
        materialize_aos_pose(current_position, current_quat)
        return _fallback(
            current_position, current_quat, goal_position, goal_quat, idxs_goal, valid_steps,
            weights, position_metric, rotation_metric, pose_tolerance, error_frame,
            out_distance, out_position_distance, out_rotation_distance, out_position_gradient,
            out_rotation_gradient, out_goalset_idx,
        )
    b, h, n_links, _ = current_position.shape
    gh = int(goal_position.shape[1])
    n_goalset = int(goal_position.shape[3])
    if (gh != 1 and gh != h) or int(goal_position.shape[2]) != n_links or n_goalset < 1 or n_goalset > 64:
        materialize_aos_pose(current_position, current_quat)
        return _fallback(
            current_position, current_quat, goal_position, goal_quat, idxs_goal, valid_steps,
            weights, position_metric, rotation_metric, pose_tolerance, error_frame,
            out_distance, out_position_distance, out_rotation_distance, out_position_gradient,
            out_rotation_gradient, out_goalset_idx,
        )
    pgb = getattr(current_position, "_soa_pose", None)
    if pgb is None:
        pgb = _SOA_POSE_BY_PTR.get((current_position.data_ptr(), current_quat.data_ptr()))
    read_soa = bool(
        pgb is not None
        and pgb["n_tools"] == n_links
        and pgb["n"] == b * h
        and pgb.get("pose_soa") is not None
    )
    term_only_ml = bool(n_links > 1 and n_goalset <= 16 and _is_quad_term_only(position_metric, rotation_metric, n_links))
    use_soa = bool(
        read_soa
        and (not tcosts._POSE_USE_GRAD_INPUT)
        and (
            (n_links == 1 and pgb.get("aos_skipped", False))
            or (h == 1 and n_goalset <= 16)
            or term_only_ml
        )
    )
    if not read_soa:
        materialize_aos_pose(current_position, current_quat)
    if h == 1 and n_goalset <= 16 and n_links <= 16:
        dev = current_position.device
        if read_soa:
            pose_soa_in = pgb["pose_soa"].view(-1)
        else:
            pose_soa_in = torch.empty((n_links * 7, b), device=dev, dtype=torch.float32)
            p_bb = 64 if b >= 64 else 32
            _v2_pack_aos_pose_h1_to_soa_kernel[(triton.cdiv(b, p_bb), n_links)](
                current_position.contiguous().view(-1),
                current_quat.contiguous().view(-1),
                pose_soa_in.view(-1),
                b, L=n_links, BLOCK_B=p_bb,
            )
            pose_soa_in = pose_soa_in.view(-1)
        if use_soa:
            pg_soa = out_position_gradient.view(-1)
            rg_soa = out_rotation_gradient.view(-1)
        else:
            pg_soa = torch.empty((n_links * 3, b), device=dev, dtype=torch.float32).view(-1)
            rg_soa = torch.empty((n_links * 4, b), device=dev, dtype=torch.float32).view(-1)
        used_ac_h1 = False
        if out_goalset_idx.dtype == torch.int32:
            try:
                from ascend_motion.native_cann import (
                    launch_g1_pose_h1_fused1d_ac,
                    should_use_native_cann,
                )

                if should_use_native_cann():
                    used_ac_h1 = launch_g1_pose_h1_fused1d_ac(
                        pose_soa_in.view(n_links * 7, b),
                        goal_position.contiguous().view(-1, 1, n_links, n_goalset, 3),
                        goal_quat.contiguous().view(-1, 1, n_links, n_goalset, 4),
                        idxs_goal.reshape(-1).to(torch.int32).contiguous(),
                        valid_steps.reshape(-1).to(torch.int32).contiguous(),
                        weights.reshape(-1).contiguous(),
                        position_metric.contiguous().view(-1),
                        rotation_metric.contiguous().view(-1),
                        pose_tolerance.contiguous().view(-1),
                        error_frame.reshape(-1).to(torch.int32).contiguous(),
                        out_distance.view(b, n_links, 2),
                        out_position_distance.view(b, n_links),
                        out_rotation_distance.view(b, n_links),
                        out_goalset_idx.view(b, n_links),
                        pg_soa.view(n_links * 3, b),
                        rg_soa.view(n_links * 4, b),
                    )
            except (ImportError, RuntimeError, OSError):
                used_ac_h1 = False
        u_bb = 64 if b >= 64 else 32
        if not used_ac_h1:
            tmp_mf = torch.empty((4, n_links, b), device=dev, dtype=torch.float32)
            tmp_mgi = torch.empty((n_links, b), device=dev, dtype=torch.int32)
            bb = 64 if b >= 64 else 32
            _v2_quadratic_tool_pose_h1_soa_kernel[(triton.cdiv(b, bb), n_links)](
                pose_soa_in,
                goal_position.contiguous().view(-1),
                goal_quat.contiguous().view(-1),
                idxs_goal.reshape(-1).to(torch.int32).contiguous(),
                valid_steps.reshape(-1).to(torch.int32).contiguous(),
                weights.reshape(-1).contiguous(),
                position_metric.contiguous().view(-1),
                rotation_metric.contiguous().view(-1),
                pose_tolerance.contiguous().view(-1),
                error_frame.reshape(-1).to(torch.int32).contiguous(),
                tmp_mf.view(-1),
                tmp_mgi.view(-1),
                pg_soa,
                rg_soa,
                b, L=n_links, G=n_goalset, BLOCK_B=bb,
                enable_fp_fusion=True,
            )
            tl_l = triton.next_power_of_2(max(n_links, 2)) if n_links > 1 else 2
            _v2_unpack_pose_metrics_soa_kernel[(triton.cdiv(b, u_bb),)](
                tmp_mf.view(-1), tmp_mgi.view(-1),
                out_distance.view(-1), out_position_distance.view(-1),
                out_rotation_distance.view(-1), out_goalset_idx.view(-1),
                b, L=n_links, TL=tl_l, BLOCK_B=u_bb,
            )
        if use_soa:
            pgb["ptrs"] = (out_position_gradient.data_ptr(), out_rotation_gradient.data_ptr())
        else:
            _v2_unpack_grad_soa_h1_to_aos_kernel[(triton.cdiv(b, u_bb), n_links)](
                pg_soa, rg_soa,
                out_position_gradient.view(-1), out_rotation_gradient.view(-1),
                b, L=n_links, BLOCK_B=u_bb,
            )
        return
    if n_links == 1 and gh == 1 and h <= 128 and n_goalset <= 16 and _is_quad_term_only(position_metric, rotation_metric, n_links):
        bh = triton.next_power_of_2(max(h, 16))
        _v2_quadratic_tool_pose_term_kernel[(b,)](
            pgb["pose_soa"].view(-1) if use_soa else current_position.contiguous().view(-1),
            pgb["pose_soa"].view(-1) if use_soa else current_quat.contiguous().view(-1),
            goal_position.contiguous().view(-1),
            goal_quat.contiguous().view(-1),
            idxs_goal.reshape(-1).to(torch.int32).contiguous(),
            valid_steps.reshape(-1).to(torch.int32).contiguous(),
            weights.reshape(-1).contiguous(),
            position_metric.contiguous().view(-1),
            rotation_metric.contiguous().view(-1),
            pose_tolerance.contiguous().view(-1),
            error_frame.reshape(-1).to(torch.int32).contiguous(),
            out_distance.view(-1),
            out_position_distance.view(-1),
            out_rotation_distance.view(-1),
            out_position_gradient.view(-1),
            out_rotation_gradient.view(-1),
            out_goalset_idx.view(-1),
            b,
            H=h,
            G=n_goalset,
            BH=bh,
            POSE_IS_SOA=use_soa,
            enable_fp_fusion=True,
        )
        if use_soa:
            pgb["ptrs"] = (out_position_gradient.data_ptr(), out_rotation_gradient.data_ptr())
        return
    if term_only_ml:
        n_bhl = b * h * n_links
        _v2_quadratic_tool_pose_zero_all_kernel[(triton.cdiv(n_bhl, 256),)](
            out_distance.view(-1),
            out_position_distance.view(-1),
            out_rotation_distance.view(-1),
            out_position_gradient.view(-1),
            out_rotation_gradient.view(-1),
            out_goalset_idx.view(-1),
            n_bhl,
            BLOCK_N=256,
        )
        _v2_quadratic_tool_pose_ml_term_kernel[(b, n_links)](
            pgb["pose_soa"].view(-1) if read_soa else current_position.contiguous().view(-1),
            pgb["pose_soa"].view(-1) if read_soa else current_quat.contiguous().view(-1),
            goal_position.contiguous().view(-1),
            goal_quat.contiguous().view(-1),
            idxs_goal.reshape(-1).to(torch.int32).contiguous(),
            valid_steps.reshape(-1).to(torch.int32).contiguous(),
            weights.reshape(-1).contiguous(),
            position_metric.contiguous().view(-1),
            rotation_metric.contiguous().view(-1),
            pose_tolerance.contiguous().view(-1),
            error_frame.reshape(-1).to(torch.int32).contiguous(),
            out_distance.view(-1),
            out_position_distance.view(-1),
            out_rotation_distance.view(-1),
            out_position_gradient.view(-1),
            out_rotation_gradient.view(-1),
            out_goalset_idx.view(-1),
            b,
            H=h,
            L=n_links,
            G=n_goalset,
            GOAL_H_VARY=(gh > 1),
            POSE_IS_SOA=read_soa,
            WRITE_GRAD_SOA=use_soa,
            enable_fp_fusion=True,
        )
        if use_soa:
            pgb["ptrs"] = (out_position_gradient.data_ptr(), out_rotation_gradient.data_ptr())
        return
    if n_links > 1:
        ml_bh = 16 if h <= 16 else 32
        _v2_quadratic_tool_pose_multilink_kernel[(b, n_links)](
            current_position.contiguous().view(-1),
            current_quat.contiguous().view(-1),
            goal_position.contiguous().view(-1),
            goal_quat.contiguous().view(-1),
            idxs_goal.reshape(-1).to(torch.int32).contiguous(),
            valid_steps.reshape(-1).to(torch.int32).contiguous(),
            weights.reshape(-1).contiguous(),
            position_metric.contiguous().view(-1),
            rotation_metric.contiguous().view(-1),
            pose_tolerance.contiguous().view(-1),
            error_frame.reshape(-1).to(torch.int32).contiguous(),
            out_distance.view(-1),
            out_position_distance.view(-1),
            out_rotation_distance.view(-1),
            out_position_gradient.view(-1),
            out_rotation_gradient.view(-1),
            out_goalset_idx.view(-1),
            h,
            L=n_links,
            G=n_goalset,
            GOAL_H_VARY=(gh > 1),
            BLOCK_H=ml_bh,
            enable_fp_fusion=True,
        )
        return
    block_h = 64 if (h > 32 and n_links == 1 and n_goalset == 1) else (32 if h > 16 else 16)
    _v2_quadratic_tool_pose_kernel[(b, triton.cdiv(h, block_h))](
        pgb["pose_soa"].view(-1) if use_soa else current_position.contiguous().view(-1),
        pgb["pose_soa"].view(-1) if use_soa else current_quat.contiguous().view(-1),
        goal_position.contiguous().view(-1),
        goal_quat.contiguous().view(-1),
        idxs_goal.reshape(-1).to(torch.int32).contiguous(),
        valid_steps.reshape(-1).to(torch.int32).contiguous(),
        weights.reshape(-1).contiguous(),
        position_metric.contiguous().view(-1),
        rotation_metric.contiguous().view(-1),
        pose_tolerance.contiguous().view(-1),
        error_frame.reshape(-1).to(torch.int32).contiguous(),
        out_distance.view(-1),
        out_position_distance.view(-1),
        out_rotation_distance.view(-1),
        out_position_gradient.view(-1),
        out_rotation_gradient.view(-1),
        out_goalset_idx.view(-1),
        b,
        h,
        L=n_links,
        G=n_goalset,
        GOAL_H_VARY=(gh > 1),
        BLOCK_H=block_h,
        POSE_IS_SOA=use_soa,
        enable_fp_fusion=True,
    )
    if use_soa:
        pgb["ptrs"] = (out_position_gradient.data_ptr(), out_rotation_gradient.data_ptr())


@contextmanager
def install_s3_costs_v090():
    from curobo._src.cost import (
        torch_cspace_position,
        torch_cspace_state,
        torch_tool_pose,
        wp_cspace_position,
        wp_cspace_state,
        wp_tool_pose,
    )
    import triton_v2_costs as tcosts
    import triton_v2_kinematics as tkin
    import triton_v2_rnea as trnea
    try:
        import triton_v2fast_bspline as tbspline
    except Exception:
        tbspline = None

    orig_state = torch_cspace_state.state_cost
    orig_pos = torch_cspace_position.position_cost
    orig_quad = torch_tool_pose.quadratic_tool_pose
    orig_state_fwd = wp_cspace_state.StateCSpaceFunction.forward
    orig_pose_fwd = wp_tool_pose.ToolPoseDistance.forward
    st_ugi_idx = tcosts._find_param_idx(orig_state_fwd, "use_grad_input")
    tp_ugi_idx = tcosts._find_param_idx(orig_pose_fwd, "use_grad_input")

    def wrapped_state_fwd(*args, **kwargs):
        prev = tcosts._STATE_USE_GRAD_INPUT
        if "use_grad_input" in kwargs:
            tcosts._STATE_USE_GRAD_INPUT = bool(kwargs["use_grad_input"])
        elif st_ugi_idx >= 0 and len(args) > st_ugi_idx:
            tcosts._STATE_USE_GRAD_INPUT = bool(args[st_ugi_idx])
        else:
            tcosts._STATE_USE_GRAD_INPUT = True
        try:
            return orig_state_fwd(*args, **kwargs)
        finally:
            tcosts._STATE_USE_GRAD_INPUT = prev

    def wrapped_pose_fwd(*args, **kwargs):
        prev = tcosts._POSE_USE_GRAD_INPUT
        if "use_grad_input" in kwargs:
            tcosts._POSE_USE_GRAD_INPUT = bool(kwargs["use_grad_input"])
        elif tp_ugi_idx >= 0 and len(args) > tp_ugi_idx:
            tcosts._POSE_USE_GRAD_INPUT = bool(args[tp_ugi_idx])
        else:
            tcosts._POSE_USE_GRAD_INPUT = True
        try:
            return orig_pose_fwd(*args, **kwargs)
        finally:
            tcosts._POSE_USE_GRAD_INPUT = prev

    def wrapped_state(*args, **kwargs):
        return triton_state_cost(*args, _fallback=orig_state, **kwargs)

    def wrapped_pos(*args, **kwargs):
        return triton_position_cost(*args, _fallback=orig_pos, **kwargs)

    def wrapped_quad(*args, **kwargs):
        return triton_quadratic_tool_pose(*args, _fallback=orig_quad, **kwargs)

    orig_skip_pose = tkin.SKIP_AOS_POSE_ON_GRAD
    orig_skip_tau = trnea.SKIP_AOS_TAU_ON_GRAD
    orig_skip_bsp = getattr(tbspline, "SKIP_AOS_BSPLINE_ON_GRAD", False) if tbspline is not None else False

    with ExitStack() as stack:
        tkin.SKIP_AOS_POSE_ON_GRAD = True
        trnea.SKIP_AOS_TAU_ON_GRAD = True
        if tbspline is not None:
            tbspline.SKIP_AOS_BSPLINE_ON_GRAD = True
        stack.enter_context(patch.object(wp_cspace_state.StateCSpaceFunction, "forward", staticmethod(wrapped_state_fwd)))
        stack.enter_context(patch.object(wp_tool_pose.ToolPoseDistance, "forward", staticmethod(wrapped_pose_fwd)))
        stack.enter_context(patch.object(torch_cspace_state, "state_cost", wrapped_state))
        stack.enter_context(patch.object(wp_cspace_state, "state_cost", wrapped_state))
        stack.enter_context(patch.object(torch_cspace_position, "position_cost", wrapped_pos))
        stack.enter_context(patch.object(wp_cspace_position, "position_cost", wrapped_pos))
        stack.enter_context(patch.object(torch_tool_pose, "quadratic_tool_pose", wrapped_quad))
        stack.enter_context(patch.object(wp_tool_pose, "quadratic_tool_pose", wrapped_quad))
        try:
            yield
        finally:
            tkin.SKIP_AOS_POSE_ON_GRAD = orig_skip_pose
            trnea.SKIP_AOS_TAU_ON_GRAD = orig_skip_tau
            if tbspline is not None:
                tbspline.SKIP_AOS_BSPLINE_ON_GRAD = orig_skip_bsp
