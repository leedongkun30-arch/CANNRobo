"""Phase 4 Stream B: Persistent 1-Kernel PyPTO 0.3.0 SIMT Franka SeedIK Solver."""


from functools import lru_cache
import linecache
import math
import torch


def _get_pl():
    try:
        import pypto_pro.language as pl
        return pl
    except ImportError:
        import pypto.language as pl
        return pl


def _emit_fk_and_jac_franka(out: list[str], ft_list: tuple, rot_scale: float):
    """Emit straight-line Franka links 0..9 FK + 6x7 Jacobian in scalar registers.
    Assumes link_map = [0,0,1,2,3,4,5,6,7,8,9,...], joint_map_type[1..7] == 5 (Rz),
    offset=(1.0, 0.0), links 8 & 9 fixed, tool_link=9.
    """
    # Link 0 = Identity
    # Link 1..7: parent = i - 1, revolute Z (kind=5) with q{i-1}
    # Link 8, 9: fixed transforms
    for i in range(1, 10):
        ft = ft_list[i]  # 12 floats: row0(4), row1(4), row2(4)
        p = i - 1
        # Compute A_i = R_parent * FT_i (3x4), skipping zero terms!
        if p == 0:
            for r in range(3):
                for c in range(4):
                    v = ft[r * 4 + c]
                    out.append(f"a{i}_{r}{c} = {v!r}")
        else:
            for r in range(3):
                for c in range(3):
                    terms = []
                    for k in range(3):
                        v = ft[k * 4 + c]
                        if abs(v) > 1e-12:
                            if abs(v - 1.0) < 1e-12:
                                terms.append(f"r{p}_{r}{k}")
                            elif abs(v + 1.0) < 1e-12:
                                terms.append(f"(-r{p}_{r}{k})")
                            else:
                                terms.append(f"({v!r} * r{p}_{r}{k})")
                    expr = " + ".join(terms) if terms else "0.0"
                    out.append(f"a{i}_{r}{c} = {expr}")
                # translation column c == 3: r_p * t_ft + p_p
                t_terms = [f"r{p}_{r}3"]
                for k in range(3):
                    v = ft[k * 4 + 3]
                    if abs(v) > 1e-12:
                        if abs(v - 1.0) < 1e-12:
                            t_terms.append(f"r{p}_{r}{k}")
                        elif abs(v + 1.0) < 1e-12:
                            t_terms.append(f"(-r{p}_{r}{k})")
                        else:
                            t_terms.append(f"({v!r} * r{p}_{r}{k})")
                out.append(f"a{i}_{r}3 = " + " + ".join(t_terms))

        if 1 <= i <= 7:
            j = i - 1
            out.append(f"c{i} = pl.simt.cos(q{j}); s{i} = pl.simt.sin(q{j})")
            for r in range(3):
                out.append(f"r{i}_{r}0 = a{i}_{r}0 * c{i} + a{i}_{r}1 * s{i}")
                out.append(f"r{i}_{r}1 = a{i}_{r}1 * c{i} - a{i}_{r}0 * s{i}")
                out.append(f"r{i}_{r}2 = a{i}_{r}2")
                out.append(f"r{i}_{r}3 = a{i}_{r}3")
        else:
            for r in range(3):
                for c in range(4):
                    out.append(f"r{i}_{r}{c} = a{i}_{r}{c}")

    # Tool link 9 position: px, py, pz
    out.append("cpx = r9_03; cpy = r9_13; cpz = r9_23")
    # Tool link 9 rot -> quat (cqw, cqx, cqy, cqz) matching triton_v2_kinematics exactly
    out.append("m00 = r9_00; m01 = r9_01; m02 = r9_02")
    out.append("m10 = r9_10; m11 = r9_11; m12 = r9_12")
    out.append("m20 = r9_20; m21 = r9_21; m22 = r9_22")
    out.append("if m22 < 0.0:")
    out.append("    if m00 > m11:")
    out.append("        nv = 1.0 + m00 - m11 - m22")
    out.append("        qw_r = m21 - m12; qx_r = nv; qy_r = m01 + m10; qz_r = m02 + m20")
    out.append("    else:")
    out.append("        nv = 1.0 - m00 + m11 - m22")
    out.append("        qw_r = m02 - m20; qx_r = m01 + m10; qy_r = nv; qz_r = m12 + m21")
    out.append("else:")
    out.append("    if m00 < -m11:")
    out.append("        nv = 1.0 - m00 - m11 + m22")
    out.append("        qw_r = m10 - m01; qx_r = m02 + m20; qy_r = m12 + m21; qz_r = nv")
    out.append("    else:")
    out.append("        nv = 1.0 + m00 + m11 + m22")
    out.append("        qw_r = nv; qx_r = m21 - m12; qy_r = m02 - m20; qz_r = m10 - m01")
    out.append("qn2 = qw_r * qw_r + qx_r * qx_r + qy_r * qy_r + qz_r * qz_r")
    out.append("if qn2 < 1.0e-24:")
    out.append("    qn2 = 1.0e-24")
    out.append("qsc = pl.simt.rsqrt(qn2)")
    out.append("if qw_r < 0.0:")
    out.append("    qsc = -qsc")
    out.append("cqw = qw_r * qsc; cqx = qx_r * qsc; cqy = qy_r * qsc; cqz = qz_r * qsc")

    # 6x7 Jacobian columns j=0..6 (axis=col2 of r{j+1}, origin=col3 of r{j+1}), scaled rows 3..5 by rot_scale
    for j in range(7):
        lk = j + 1
        out.append(f"ax{j} = r{lk}_02; ay{j} = r{lk}_12; az{j} = r{lk}_22")
        out.append(f"rx{j} = cpx - r{lk}_03; ry{j} = cpy - r{lk}_13; rz{j} = cpz - r{lk}_23")
        out.append(f"j0_{j} = ay{j} * rz{j} - az{j} * ry{j}")
        out.append(f"j1_{j} = az{j} * rx{j} - ax{j} * rz{j}")
        out.append(f"j2_{j} = ax{j} * ry{j} - ay{j} * rx{j}")
        out.append(f"j3_{j} = {rot_scale!r} * ax{j}")
        out.append(f"j4_{j} = {rot_scale!r} * ay{j}")
        out.append(f"j5_{j} = {rot_scale!r} * az{j}")


def _emit_eval_state(
    out: list[str],
    prefix: str,
    ft_list: tuple,
    g_cnt: int,
    w_p: float,
    w_o: float,
    w_jl: float,
    amin_list: tuple,
    amax_list: tuple,
    rot_scale: float,
):
    """Emit FK + Jac + PoseCost + J^T r + JLim for joints q0..q6, writing prefix_* outputs."""
    _emit_fk_and_jac_franka(out, ft_list, rot_scale)

    # Pose cost over g = 0..g_cnt-1
    if g_cnt == 1:
        out.append("dx = cpx - gp0_x; dy = cpy - gp0_y; dz = cpz - gp0_z")
        out.append("iqw = gq0_w; iqx = -gq0_x; iqy = -gq0_y; iqz = -gq0_z")
        out.append("rw_r = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)")
        out.append("rvx_r = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)")
        out.append("rvy_r = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)")
        out.append("rvz_r = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)")
        out.append("pos_sq = dx * dx + dy * dy + dz * dz")
        out.append("if pos_sq < 0.0: pos_sq = 0.0")
        out.append("best_dp = pl.simt.sqrt(pos_sq)")
        out.append(f"best_cp = {0.5 * w_p!r} * pos_sq")
        out.append(f"fpx = {w_p!r} * dx; fpy = {w_p!r} * dy; fpz = {w_p!r} * dz")
        out.append("if best_dp <= 0.0:")
        out.append("    best_cp = 0.0; fpx = 0.0; fpy = 0.0; fpz = 0.0")
        out.append("rnrm2 = rw_r * rw_r + rvx_r * rvx_r + rvy_r * rvy_r + rvz_r * rvz_r")
        out.append("if rnrm2 < 1.0e-40: rnrm2 = 1.0e-40")
        out.append("inv_rn = pl.simt.rsqrt(rnrm2)")
        out.append("rw = rw_r * inv_rn; rvx = rvx_r * inv_rn; rvy = rvy_r * inv_rn; rvz = rvz_r * inv_rn")
        out.append("first_r = rvx if rvx != 0.0 else (rvy if rvy != 0.0 else rvz)")
        out.append("if (rw < 0.0) or ((rw == 0.0) and (first_r < 0.0)):")
        out.append("    rw = -rw; rvx = -rvx; rvy = -rvy; rvz = -rvz")
        out.append("ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz")
        out.append("rot_sq = ex * ex + ey * ey + ez * ez")
        out.append("best_dq = pl.simt.sqrt(rot_sq)")
        out.append(f"best_cq = {w_o!r} * rot_sq")
        out.append(f"gxr = {2.0 * w_o!r} * ex; gyr = {2.0 * w_o!r} * ey; gzr = {2.0 * w_o!r} * ez")
        out.append("fax = rw * gxr + (rvy * gzr - rvz * gyr)")
        out.append("fay = rw * gyr + (rvz * gxr - rvx * gzr)")
        out.append("faz = rw * gzr + (rvx * gyr - rvy * gxr)")
        out.append("if best_dq <= 0.0:")
        out.append("    best_cq = 0.0; fax = 0.0; fay = 0.0; faz = 0.0")
    else:
        out.append("best_sc = 1.0e38; best_dp = 0.0; best_dq = 0.0; best_cp = 0.0; best_cq = 0.0")
        out.append("fpx = 0.0; fpy = 0.0; fpz = 0.0; fax = 0.0; fay = 0.0; faz = 0.0")
        out.append(f"for gi in pl.range(0, {g_cnt}):")
        out.append("    gpx = goal_pos[gi, 0]; gpy = goal_pos[gi, 1]; gpz = goal_pos[gi, 2]")
        out.append("    iqw = goal_quat[gi, 0]; iqx = -goal_quat[gi, 1]; iqy = -goal_quat[gi, 2]; iqz = -goal_quat[gi, 3]")
        out.append("    dx = cpx - gpx; dy = cpy - gpy; dz = cpz - gpz")
        out.append("    rw_r = cqw * iqw - (cqx * iqx + cqy * iqy + cqz * iqz)")
        out.append("    rvx_r = cqw * iqx + iqw * cqx + (cqy * iqz - cqz * iqy)")
        out.append("    rvy_r = cqw * iqy + iqw * cqy + (cqz * iqx - cqx * iqz)")
        out.append("    rvz_r = cqw * iqz + iqw * cqz + (cqx * iqy - cqy * iqx)")
        out.append("    pos_sq = dx * dx + dy * dy + dz * dz")
        out.append("    dp_g = pl.simt.sqrt(pos_sq)")
        out.append(f"    cp_g = {0.5 * w_p!r} * pos_sq if dp_g > 0.0 else 0.0")
        out.append("    rnrm2 = rw_r * rw_r + rvx_r * rvx_r + rvy_r * rvy_r + rvz_r * rvz_r")
        out.append("    if rnrm2 < 1.0e-40: rnrm2 = 1.0e-40")
        out.append("    inv_rn = pl.simt.rsqrt(rnrm2)")
        out.append("    rw = rw_r * inv_rn; rvx = rvx_r * inv_rn; rvy = rvy_r * inv_rn; rvz = rvz_r * inv_rn")
        out.append("    first_r = rvx if rvx != 0.0 else (rvy if rvy != 0.0 else rvz)")
        out.append("    if (rw < 0.0) or ((rw == 0.0) and (first_r < 0.0)):")
        out.append("        rw = -rw; rvx = -rvx; rvy = -rvy; rvz = -rvz")
        out.append("    ex = 2.0 * rvx; ey = 2.0 * rvy; ez = 2.0 * rvz")
        out.append("    rot_sq = ex * ex + ey * ey + ez * ez")
        out.append("    dq_g = pl.simt.sqrt(rot_sq)")
        out.append(f"    cq_g = {w_o!r} * rot_sq if dq_g > 0.0 else 0.0")
        out.append("    sc_g = cp_g + cq_g")
        out.append("    if (gi == 0) or (sc_g < best_sc):")
        out.append("        best_sc = sc_g; best_dp = dp_g; best_dq = dq_g; best_cp = cp_g; best_cq = cq_g")
        out.append(f"        if dp_g > 0.0: fpx = {w_p!r} * dx; fpy = {w_p!r} * dy; fpz = {w_p!r} * dz")
        out.append("        else: fpx = 0.0; fpy = 0.0; fpz = 0.0")
        out.append("        if dq_g > 0.0:")
        out.append(f"            gxr = {2.0 * w_o!r} * ex; gyr = {2.0 * w_o!r} * ey; gzr = {2.0 * w_o!r} * ez")
        out.append("            fax = rw * gxr + (rvy * gzr - rvz * gyr)")
        out.append("            fay = rw * gyr + (rvz * gxr - rvx * gzr)")
        out.append("            faz = rw * gzr + (rvx * gyr - rvy * gxr)")
        out.append("        else: fax = 0.0; fay = 0.0; faz = 0.0")

    # Joint limit + jTerror + error_norm + scaled diag_sq
    out.append(f"{prefix}_pe = best_dp")
    out.append(f"{prefix}_oe = best_dq")
    out.append("jl_sum = 0.0")
    for j in range(7):
        # J^T @ wrench (note: unscaled Jacobian rows 3..5 dot fa == ax*fax+ay*fay+az*faz)
        out.append(
            f"jte_p{j} = (j0_{j} * fpx + j1_{j} * fpy + j2_{j} * fpz) "
            f"+ (ax{j} * fax + ay{j} * fay + az{j} * faz)"
        )
        out.append(f"uv{j} = q{j} - {amax_list[j]!r}; lv{j} = {amin_list[j]!r} - q{j}")
        out.append(f"if uv{j} < 0.0: uv{j} = 0.0")
        out.append(f"if lv{j} < 0.0: lv{j} = 0.0")
        out.append(f"jle{j} = {w_jl!r} * (lv{j} + uv{j})")
        out.append(f"jld{j} = 0.0")
        out.append(f"if lv{j} > 0.0: jld{j} = jld{j} - {w_jl!r}")
        out.append(f"if uv{j} > 0.0: jld{j} = jld{j} + {w_jl!r}")
        out.append(f"jte{j} = jte_p{j} + jld{j} * jle{j}")
        out.append(f"dsq{j} = jld{j} * jld{j}")
        out.append(f"jl_sum = jl_sum + jle{j} * jle{j}")
        if prefix == "cur":
            out.append(f"cur_q{j} = q{j}; cur_jte{j} = jte{j}; cur_dsq{j} = dsq{j}")
            for r in range(6):
                out.append(f"cur_j{r}_{j} = j{r}_{j}")
        else:
            out.append(f"cand_q{j} = q{j}; cand_jte{j} = jte{j}; cand_dsq{j} = dsq{j}")
            for r in range(6):
                out.append(f"cand_j{r}_{j} = j{r}_{j}")
    out.append(f"{prefix}_err = best_cp + best_cq + 0.5 * jl_sum")


@lru_cache(None)
def compile_franka_seedik_pypto(
    b: int,
    n_iters: int,
    g_cnt: int,
    ft_list: tuple,
    amin_list: tuple,
    amax_list: tuple,
    lam_init: float,
    lam_fac: float,
    lam_min: float,
    lam_max: float,
    rho_min: float,
    pos_tol: float,
    ori_tol: float,
    w_p: float,
    w_o: float,
    w_jl: float,
    check_jlim: bool,
    threads: int = 4,
):
    pl = _get_pl()
    fp32 = pl.DT_FP32
    u8 = pl.DT_UINT8
    rot_scale = math.sqrt(2.0 * w_o) if w_p == 1.0 else math.sqrt(2.0 * w_o)

    def _body_source() -> str:
        out = []
        if g_cnt == 1:
            out.append("gp0_x = goal_pos[0, 0]; gp0_y = goal_pos[0, 1]; gp0_z = goal_pos[0, 2]")
            out.append("gq0_w = goal_quat[0, 0]; gq0_x = goal_quat[0, 1]; gq0_y = goal_quat[0, 2]; gq0_z = goal_quat[0, 3]")
        for j in range(7):
            out.append(f"q{j} = q_in[row, {j}]")
        out.append(f"damp = {lam_init!r}")

        # Initial evaluation -> populates cur_q*, cur_jte*, cur_j*, cur_dsq*, cur_err, cur_pe, cur_oe
        _emit_eval_state(out, "cur", ft_list, g_cnt, w_p, w_o, w_jl, amin_list, amax_list, rot_scale)

        # Persistent LM loop
        out.append(f"for it in pl.range(0, {n_iters}):")
        loop = []
        # 1. Build lower triangle A = cur_J^T cur_J + diag(damp + cur_dsq^2)
        for i in range(7):
            loop.append(f"a{i}_{i} = damp + cur_dsq{i}")
            for k in range(i):
                loop.append(f"a{i}_{k} = 0.0")
        for r in range(6):
            for i in range(7):
                for k in range(i + 1):
                    loop.append(f"a{i}_{k} = a{i}_{k} + cur_j{r}_{i} * cur_j{r}_{k}")

        # 2. Cholesky A = L L^T
        for j in range(7):
            acc = f"a{j}_{j}"
            for k in range(j):
                acc += f" - l{j}_{k} * l{j}_{k}"
            loop.append(f"s{j} = {acc}")
            loop.append(f"if s{j} < 1.0e-20:")
            loop.append(f"    s{j} = 1.0e-20")
            loop.append(f"d{j} = pl.simt.sqrt(s{j})")
            loop.append(f"inv{j} = 1.0 / d{j}")
            for i in range(j + 1, 7):
                s = f"a{i}_{j}"
                for k in range(j):
                    s += f" - l{i}_{k} * l{j}_{k}"
                loop.append(f"l{i}_{j} = ({s}) * inv{j}")

        # 3. Fwd/Bwd solve L L^T dx = -cur_jte
        for i in range(7):
            rhs = f"-cur_jte{i}"
            for k in range(i):
                rhs += f" - l{i}_{k} * y{k}"
            loop.append(f"y{i} = ({rhs}) * inv{i}")
        for i in range(6, -1, -1):
            rhs = f"y{i}"
            for k in range(i + 1, 7):
                rhs += f" - l{k}_{i} * dx{k}"
            loop.append(f"dx{i} = ({rhs}) * inv{i}")

        loop.append("pred = 0.0")
        for i in range(7):
            loop.append(f"q{i} = cur_q{i} + dx{i}")
            loop.append(f"pred = pred + dx{i} * (damp * dx{i} - cur_jte{i})")
        loop.append("pred = 0.5 * pred")

        # 4. Evaluate candidate q0..q6
        _emit_eval_state(loop, "cand", ft_list, g_cnt, w_p, w_o, w_jl, amin_list, amax_list, rot_scale)

        # 5. Trust-region check (matching SeedIterationStateManager v0.9.0)
        loop.append("act = cur_err - cand_err")
        loop.append("ratio = act / (pred + 1.0e-8)")
        loop.append("acc = (pred > 0.0) and pl.simt.isfinite(pred) and pl.simt.isfinite(ratio) and (act >= 0.0) and (ratio >= " + repr(rho_min) + ")")
        loop.append("if acc:")
        loop.append(f"    damp = damp / {lam_fac!r}")
        loop.append(f"    if damp < {lam_min!r}: damp = {lam_min!r}")
        loop.append("    cur_err = cand_err; cur_pe = cand_pe; cur_oe = cand_oe")
        for j in range(7):
            loop.append(f"    cur_q{j} = cand_q{j}; cur_jte{j} = cand_jte{j}; cur_dsq{j} = cand_dsq{j}")
            for r in range(6):
                loop.append(f"    cur_j{r}_{j} = cand_j{r}_{j}")
        loop.append("else:")
        loop.append(f"    damp = damp * {lam_fac!r}")
        loop.append(f"    if damp > {lam_max!r}: damp = {lam_max!r}")

        for ln in loop:
            out.append("    " + ln)

        # Store final state & convergence
        for j in range(7):
            out.append(f"out_q[row, {j}] = cur_q{j}")
        out.append("out_pe[row] = cur_pe")
        out.append("out_oe[row] = cur_oe")
        conds = [f"(cur_pe < {pos_tol!r})", f"(cur_oe < {ori_tol!r})"]
        if check_jlim:
            for j in range(7):
                conds.append(f"(cur_q{j} > {amin_list[j]!r}) and (cur_q{j} < {amax_list[j]!r})")
        out.append("ok = " + " and ".join(conds))
        out.append("out_succ[row] = pl.simt.cast(1 if ok else 0, pl.DT_UINT8)")

        inner = "\n".join("        " + ln for ln in out)
        return (
            "def body(q_in, goal_pos, goal_quat, out_q, out_pe, out_oe, out_succ):\n"
            f"    start = pl.simt.block_idx().x * {threads} + pl.simt.linear_thread_idx()\n"
            "    step = pl.simt.grid_dim().x * pl.simt.block_dim().x\n"
            f"    for row in pl.range(start, {b}, step):\n{inner}\n"
        )

    source = _body_source()
    fname = f"<p4b_seedik b{b} it{n_iters} g{g_cnt} t{threads}>"
    linecache.cache[fname] = (len(source), None, source.splitlines(True), fname)
    ns = {"pl": pl}
    exec(compile(source, fname, "exec"), ns)
    body = pl.vector_function(mode="simt", max_threads=threads)(ns["body"])

    @pl.jit(name=f"am_p4b_seedik_b{b}_it{n_iters}_g{g_cnt}_t{threads}")
    def kernel(
        q_in: pl.Tensor[[b, 7], fp32],
        goal_pos: pl.Tensor[[g_cnt, 3], fp32],
        goal_quat: pl.Tensor[[g_cnt, 4], fp32],
        out_q: pl.Tensor[[b, 7], fp32],
        out_pe: pl.Tensor[[b], fp32],
        out_oe: pl.Tensor[[b], fp32],
        out_succ: pl.Tensor[[b], u8],
    ):
        with pl.section_vector():
            body[threads](q_in, goal_pos, goal_quat, out_q, out_pe, out_oe, out_succ)

    return kernel


def launch_franka_seedik_pypto(
    q_in: torch.Tensor,
    goal_pos: torch.Tensor,
    goal_quat: torch.Tensor,
    n_iters: int,
    ft_list: tuple,
    amin_list: tuple,
    amax_list: tuple,
    lam_init: float,
    lam_fac: float,
    lam_min: float,
    lam_max: float,
    rho_min: float,
    pos_tol: float,
    ori_tol: float,
    w_p: float,
    w_o: float,
    w_jl: float,
    check_jlim: bool,
    out_q: torch.Tensor,
    out_pe: torch.Tensor,
    out_oe: torch.Tensor,
    out_succ_bool: torch.Tensor,
    threads: int = 4,
):
    b = int(q_in.shape[0])
    g_cnt = int(goal_pos.shape[0])
    workers = max(1, min(56, (b + threads - 1) // threads))
    kern = compile_franka_seedik_pypto(
        b=b, n_iters=n_iters, g_cnt=g_cnt,
        ft_list=ft_list, amin_list=amin_list, amax_list=amax_list,
        lam_init=lam_init, lam_fac=lam_fac, lam_min=lam_min, lam_max=lam_max,
        rho_min=rho_min, pos_tol=pos_tol, ori_tol=ori_tol,
        w_p=w_p, w_o=w_o, w_jl=w_jl, check_jlim=check_jlim, threads=threads,
    )
    kern[None, workers](
        q_in.contiguous(),
        goal_pos.contiguous(),
        goal_quat.contiguous(),
        out_q,
        out_pe,
        out_oe,
        out_succ_bool.view(torch.uint8),
    )
