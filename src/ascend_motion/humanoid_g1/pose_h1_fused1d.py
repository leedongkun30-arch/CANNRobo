"""OPT 18: Coalesced 1D Fused H==1 Quadratic Tool Pose + AoS Metric Unpack (0.000e+00 bit-exact, zero strided stores!)."""
from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CANN-only containers without triton
    triton = None
    tl = None


def _jit_or_stub(fn):
    return triton.jit(fn) if triton is not None else fn


@_jit_or_stub
def _v2_quadratic_tool_pose_h1_soa_fused1d_kernel(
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
    out_dist_ptr,   # [B, L, 2] coalesced AoS!
    out_pdist_ptr,  # [B, L] coalesced AoS!
    out_rdist_ptr,  # [B, L] coalesced AoS!
    out_gidx_ptr,   # [B, L] coalesced AoS!
    out_pgrad_ptr,  # [L*3, B] 100% unit-stride!
    out_rgrad_ptr,  # [L*4, B] 100% unit-stride!
    B,
    L: tl.constexpr,
    TL: tl.constexpr,
    G: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fuses _v2_quadratic_tool_pose_h1_soa_kernel + _v2_unpack_pose_metrics_soa_kernel into 1 launch.
    Loops statically over L links in UB and emits 2D-transposed coalesced AoS metric stores (zero strided stores!).
    """
    b0 = tl.program_id(0) * BLOCK_B
    b = b0 + tl.arange(0, BLOCK_B)
    mb = b < B

    gid = tl.load(idxs_goal_ptr + b, mask=mb, other=0)
    cnt = tl.load(valid_steps_ptr + b, mask=mb, other=0)
    valid_step = mb & (cnt > 0)

    wp = tl.load(weights_ptr + 0)
    wq = tl.load(weights_ptr + 1)
    wq_nz = tl.where(wq != 0.0, 1.0, 0.0)

    g_a = tl.load(idxs_goal_ptr + tl.minimum(b0, B - 1))
    g_m = tl.load(idxs_goal_ptr + tl.minimum(b0 + (BLOCK_B // 2), B - 1))
    g_z = tl.load(idxs_goal_ptr + tl.minimum(b0 + BLOCK_B - 1, B - 1))
    all_1 = tl.sum((valid_step & (gid != g_a)).to(tl.int32), axis=0) == 0
    all_2 = tl.sum((valid_step & (gid != g_a) & (gid != g_z)).to(tl.int32), axis=0) == 0
    all_3 = tl.sum((valid_step & (gid != g_a) & (gid != g_m) & (gid != g_z)).to(tl.int32), axis=0) == 0
    is_ga = gid == g_a
    is_gm = gid == g_m
    bi_loc = tl.arange(0, BLOCK_B)

    li = tl.arange(0, TL)
    l2i = tl.arange(0, TL * 2)
    pd_mat = tl.zeros([TL, BLOCK_B], dtype=tl.float32)
    rd_mat = tl.zeros([TL, BLOCK_B], dtype=tl.float32)
    gi_mat = tl.zeros([TL, BLOCK_B], dtype=tl.int32)
    d_mat = tl.zeros([TL * 2, BLOCK_B], dtype=tl.float32)

    for l in tl.static_range(0, L):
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

        # Unit-stride SoA gradient stores
        tl.store(out_pgrad_ptr + (l * 3 + 0) * B + b, best_fpx, mask=mb)
        tl.store(out_pgrad_ptr + (l * 3 + 1) * B + b, best_fpy, mask=mb)
        tl.store(out_pgrad_ptr + (l * 3 + 2) * B + b, best_fpz, mask=mb)
        tl.store(out_rgrad_ptr + (l * 4 + 0) * B + b, best_gqw, mask=mb)
        tl.store(out_rgrad_ptr + (l * 4 + 1) * B + b, best_gqx, mask=mb)
        tl.store(out_rgrad_ptr + (l * 4 + 2) * B + b, best_gqy, mask=mb)
        tl.store(out_rgrad_ptr + (l * 4 + 3) * B + b, best_gqz, mask=mb)

        # Pack metrics into UB [TL, BLOCK_B] and [2*TL, BLOCK_B] for coalesced AoS stores!
        ml_eq = li[:, None] == l
        pd_mat = tl.where(ml_eq, best_dp[None, :], pd_mat)
        rd_mat = tl.where(ml_eq, best_dq[None, :], rd_mat)
        gi_mat = tl.where(ml_eq, tl.where(active, best_gidx, 0)[None, :], gi_mat)
        d_mat = tl.where(l2i[:, None] == (l * 2), best_cp[None, :], d_mat)
        d_mat = tl.where(l2i[:, None] == (l * 2 + 1), best_cq[None, :], d_mat)

    ml = li < L
    m_out = mb[:, None] & ml[None, :]
    m_out2 = mb[:, None] & (l2i[None, :] < (2 * L))
    tl.store(out_pdist_ptr + b[:, None] * L + li[None, :], tl.trans(pd_mat), mask=m_out)
    tl.store(out_rdist_ptr + b[:, None] * L + li[None, :], tl.trans(rd_mat), mask=m_out)
    tl.store(out_gidx_ptr + b[:, None] * L + li[None, :], tl.trans(gi_mat).to(out_gidx_ptr.dtype.element_ty), mask=m_out)
    tl.store(out_dist_ptr + b[:, None] * (2 * L) + l2i[None, :], tl.trans(d_mat), mask=m_out2)
