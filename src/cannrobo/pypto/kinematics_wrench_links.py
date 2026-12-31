# SPDX-License-Identifier: Apache-2.0
"""按 link 并行计算关节梯度。每组 16 个 lane 处理一个 batch · horizon 样本。

每个 link 按原下标顺序累加球体、工具位姿和质心的贡献，再将六个分量写入 UB。
同步后，各关节并行投影其子树的 wrench。第二次同步保护下一轮复用的 UB。
"""

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto.kinematics import JOINT_X_PRISM, JOINT_X_ROT, _shape_tag

_TINY = 1.1754943508222875e-38
THREADS = 128
LINK_LANES = 16

#: 走片上版本的 link 数上限。UB 暂存是 ``num_links × 6 × 8`` 个 fp32，也就是
#: ``num_links × 192`` 字节。原作者按 64 个 link（12 KiB）设计并在 **950DT +
#: PyPTO 0.3** 上验过，但 **950PR + PyPTO 0.2.1 放不下**：实测逐档试（每档一个新进程，
#: 因为一挂就会污染后面所有 device 操作）——
#:
#: | ``num_links`` | 13 | 16 | 24 | 32 | 40 | 48 | 56 | 60 | 64 |
#: |---|---|---|---|---|---|---|---|---|---|
#: | 结果 | 对 | 对 | 对 | 对 | 对 | **挂** | **挂** | **挂** | **挂** |
#:
#: 对的那几档与 CPU 参考的最大绝对差 ≤ 4e-6；挂的是 ``device error type 3,
#: error code 507035``（异步错误在 ``torch.npu.synchronize()`` 上炸出来），
#: **是硬件级 fault，不是报错回退**——整个进程后续所有 device 操作全废。
#: 所以上限取实测安全的 **40**（7.5 KiB），超过的运动树沿用通用 kernel。
#:
#: ⚠️ 这不是假想场景：上游 ``unitree_g1.yml`` 有 49 个碰撞 link，正好在挂的区间里。
#: franka 只有 13 个，不受影响，片上版本的加速照拿。
#: 换硬件 / 换 PyPTO 版本之后要重新量这一档，别照抄。
MAX_LINKS = 40


def _build(
    threads,
    batch,
    num_links,
    n_joints,
    n_tool,
    num_spheres,
    sphere_grad_stride,
    sphere_cfg_envs,
    sphere_cfg_stride,
    horizon,
    off_jtype,
    off_tool,
    off_sphere_offset,
    off_csr_off,
    off_csr_data,
    off_sub_off,
    off_sub_data,
    int_len,
    off_joffset,
    off_mass,
    float_len,
    compute_com,
    has_addend,
):
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    tool_rows = max(n_tool, 1)
    joint_cols = max(n_joints, 1)
    wrench_cols = num_links * 6
    env_rows = max(-(-batch // max(horizon, 1)), 1)
    step_h = max(horizon, 1)
    off_sphere_indices = off_sphere_offset + num_links + 1
    group_width = LINK_LANES
    groups = threads // group_width
    tile_cols = ((groups + 7) // 8) * 8

    @pl.simt.function(max_threads=threads)
    def body(
        itab,
        ftab,
        cumul,
        spheres_cfg,
        env_idx,
        grad_pos,
        grad_quat,
        grad_spheres,
        grad_addend,
        grad_com,
        batch_com,
        wrench,
        grad_out,
    ):
        tid = pl.simt.linear_thread_idx()
        lane = tid % group_width
        group = tid // group_width
        first = pl.simt.block_idx().x * groups
        stride = pl.simt.grid_dim().x * groups
        for begin in pl.range(first, batch, stride):
            b = begin + group
            if b < batch:
                env = env_idx[b // step_h]
                for sl in pl.range(lane, num_links, group_width):
                    moment_x = 0.0
                    moment_y = 0.0
                    moment_z = 0.0
                    force_x = 0.0
                    force_y = 0.0
                    force_z = 0.0
                    row = off_sphere_offset + sl
                    for index in pl.range(itab[row], itab[row + 1]):
                        s = itab[off_sphere_indices + index]
                        fx = grad_spheres[b, s, 0]
                        fy = grad_spheres[b, s, 1]
                        fz = grad_spheres[b, s, 2]
                        if has_addend:
                            fx = fx + grad_addend[b, s, 0]
                            fy = fy + grad_addend[b, s, 1]
                            fz = fz + grad_addend[b, s, 2]
                        cx = spheres_cfg[env, s, 0]
                        cy = spheres_cfg[env, s, 1]
                        cz = spheres_cfg[env, s, 2]
                        px = (
                            (cumul[b, sl, 0] * cx + cumul[b, sl, 1] * cy) + cumul[b, sl, 2] * cz
                        ) + cumul[b, sl, 3]
                        py = (
                            (cumul[b, sl, 4] * cx + cumul[b, sl, 5] * cy) + cumul[b, sl, 6] * cz
                        ) + cumul[b, sl, 7]
                        pz = (
                            (cumul[b, sl, 8] * cx + cumul[b, sl, 9] * cy) + cumul[b, sl, 10] * cz
                        ) + cumul[b, sl, 11]
                        moment_x = moment_x + (py * fz - pz * fy)
                        moment_y = moment_y + (pz * fx - px * fz)
                        moment_z = moment_z + (px * fy - py * fx)
                        force_x = force_x + fx
                        force_y = force_y + fy
                        force_z = force_z + fz
                    for t in pl.range(0, n_tool):
                        tl = itab[off_tool + t]
                        if tl == sl:
                            t00 = cumul[b, tl, 0]
                            t01 = cumul[b, tl, 1]
                            t02 = cumul[b, tl, 2]
                            t10 = cumul[b, tl, 4]
                            t11 = cumul[b, tl, 5]
                            t12 = cumul[b, tl, 6]
                            t20 = cumul[b, tl, 8]
                            t21 = cumul[b, tl, 9]
                            t22 = cumul[b, tl, 10]
                            if t22 < 0.0:
                                if t00 > t11:
                                    nn = ((1.0 + t00) - t11) - t22
                                    qw = t21 - t12
                                    qx = nn
                                    qy = t01 + t10
                                    qz = t20 + t02
                                else:
                                    nn = ((1.0 - t00) + t11) - t22
                                    qw = t02 - t20
                                    qx = t01 + t10
                                    qy = nn
                                    qz = t12 + t21
                            else:
                                if t00 < -t11:
                                    nn = ((1.0 - t00) - t11) + t22
                                    qw = t10 - t01
                                    qx = t20 + t02
                                    qy = t12 + t21
                                    qz = nn
                                else:
                                    nn = ((1.0 + t00) + t11) + t22
                                    qw = -nn
                                    qx = t12 - t21
                                    qy = t20 - t02
                                    qz = t01 - t10
                            # 同前向：SIMT 里没有 builtins，这个兜底只能写成 if（见 kinematics.py）。
                            if nn < _TINY:  # noqa: PLR1730
                                nn = _TINY
                            qs = 0.5 * pl.simt.rsqrt(nn)
                            qw = qw * qs
                            qx = qx * qs
                            qy = qy * qs
                            qz = qz * qs
                            inv = pl.simt.rsqrt(((qw * qw + qx * qx) + qy * qy) + qz * qz)
                            if qw < 0.0:
                                inv = -inv
                            qw = qw * inv
                            qx = qx * inv
                            qy = qy * inv
                            qz = qz * inv
                            gx = grad_pos[b, t, 0]
                            gy = grad_pos[b, t, 1]
                            gz = grad_pos[b, t, 2]
                            dw = grad_quat[b, t, 0]
                            dx = grad_quat[b, t, 1]
                            dy = grad_quat[b, t, 2]
                            dz = grad_quat[b, t, 3]
                            # 左扰动 q(delta) = [1, delta/2] * q，与上游
                            # quaternion_cotangent_to_angular 逐项对应。
                            angx = 0.5 * (((-qx * dw + qw * dx) - qz * dy) + qy * dz)
                            angy = 0.5 * (((-qy * dw + qz * dx) + qw * dy) - qx * dz)
                            angz = 0.5 * (((-qz * dw - qy * dx) + qx * dy) + qw * dz)
                            tx = cumul[b, tl, 3]
                            ty = cumul[b, tl, 7]
                            tz = cumul[b, tl, 11]
                            moment_x = moment_x + ((ty * gz - tz * gy) + angx)
                            moment_y = moment_y + ((tz * gx - tx * gz) + angy)
                            moment_z = moment_z + ((tx * gy - ty * gx) + angz)
                            force_x = force_x + gx
                            force_y = force_y + gy
                            force_z = force_z + gz
                    # --- 质心余切：有质量的 link 各分到 (m_l / M) * dL/dcom ---------------
                    if compute_com:
                        total = batch_com[b, 3]
                        if total > 0.0:
                            cgx = grad_com[b, 0]
                            cgy = grad_com[b, 1]
                            cgz = grad_com[b, 2]
                            cl = sl
                            mass = ftab[off_mass + 4 * cl + 3]
                            if mass > 0.0:
                                share = mass / total
                                mfx = share * cgx
                                mfy = share * cgy
                                mfz = share * cgz
                                mx = ftab[off_mass + 4 * cl]
                                my = ftab[off_mass + 4 * cl + 1]
                                mz = ftab[off_mass + 4 * cl + 2]
                                cpx = (
                                    (cumul[b, cl, 0] * mx + cumul[b, cl, 1] * my)
                                    + cumul[b, cl, 2] * mz
                                ) + cumul[b, cl, 3]
                                cpy = (
                                    (cumul[b, cl, 4] * mx + cumul[b, cl, 5] * my)
                                    + cumul[b, cl, 6] * mz
                                ) + cumul[b, cl, 7]
                                cpz = (
                                    (cumul[b, cl, 8] * mx + cumul[b, cl, 9] * my)
                                    + cumul[b, cl, 10] * mz
                                ) + cumul[b, cl, 11]
                                moment_x = moment_x + (cpy * mfz - cpz * mfy)
                                moment_y = moment_y + (cpz * mfx - cpx * mfz)
                                moment_z = moment_z + (cpx * mfy - cpy * mfx)
                                force_x = force_x + mfx
                                force_y = force_y + mfy
                                force_z = force_z + mfz
                    wrench[sl * 6 + 0, group] = moment_x
                    wrench[sl * 6 + 1, group] = moment_y
                    wrench[sl * 6 + 2, group] = moment_z
                    wrench[sl * 6 + 3, group] = force_x
                    wrench[sl * 6 + 4, group] = force_y
                    wrench[sl * 6 + 5, group] = force_z
            pl.simt.syncthreads()
            if b < batch:
                for j in pl.range(lane, n_joints, group_width):
                    acc = 0.0
                    jrow = off_csr_off + j
                    for e in pl.range(itab[jrow], itab[jrow + 1]):
                        lk = itab[off_csr_data + e]
                        kt = itab[off_jtype + lk]
                        if kt >= JOINT_X_PRISM:
                            smx = 0.0
                            smy = 0.0
                            smz = 0.0
                            sfx = 0.0
                            sfy = 0.0
                            sfz = 0.0
                            srow = off_sub_off + lk
                            for u in pl.range(itab[srow], itab[srow + 1]):
                                ol = itab[off_sub_data + u] * 6
                                smx = smx + wrench[ol, group]
                                smy = smy + wrench[ol + 1, group]
                                smz = smz + wrench[ol + 2, group]
                                sfx = sfx + wrench[ol + 3, group]
                                sfy = sfy + wrench[ol + 4, group]
                                sfz = sfz + wrench[ol + 5, group]
                            sc = ftab[off_joffset + 2 * lk]
                            if kt >= JOINT_X_ROT:
                                col = kt - JOINT_X_ROT
                                axx = cumul[b, lk, col]
                                axy = cumul[b, lk, 4 + col]
                                axz = cumul[b, lk, 8 + col]
                                ox = cumul[b, lk, 3]
                                oy = cumul[b, lk, 7]
                                oz = cumul[b, lk, 11]
                                lvx = oy * sfz - oz * sfy
                                lvy = oz * sfx - ox * sfz
                                lvz = ox * sfy - oy * sfx
                                acc = acc + sc * (
                                    (axx * (smx - lvx) + axy * (smy - lvy)) + axz * (smz - lvz)
                                )
                            else:
                                # 平移关节的轴列号就是关节类型本身（0/1/2 对应 x/y/z）。
                                acc = acc + sc * (
                                    (cumul[b, lk, kt] * sfx + cumul[b, lk, 4 + kt] * sfy)
                                    + cumul[b, lk, 8 + kt] * sfz
                                )
                    grad_out[b, j] = acc
            pl.simt.syncthreads()

    @pl.jit(
        name=f"curobo_kin_wrench_links_{_SHA}_t{threads}_b{batch}L{num_links}J{n_joints}"
        f"_{_shape_tag(locals())}"
    )
    def kernel(
        itab: pl.Tensor[[int_len], int32],
        ftab: pl.Tensor[[float_len], fp32],
        cumul: pl.Tensor[[batch, num_links, 12], fp32],
        spheres_cfg: pl.Tensor[[sphere_cfg_envs, sphere_cfg_stride, 4], fp32],
        env_idx: pl.Tensor[[env_rows], int32],
        grad_pos: pl.Tensor[[batch, tool_rows, 3], fp32],
        grad_quat: pl.Tensor[[batch, tool_rows, 4], fp32],
        grad_spheres: pl.Tensor[[batch, sphere_grad_stride, 4], fp32],
        grad_addend: pl.Tensor[[batch, sphere_grad_stride, 4], fp32],
        grad_com: pl.Tensor[[batch, 4], fp32],
        batch_com: pl.Tensor[[batch, 4], fp32],
        grad_out: pl.Tensor[[batch, joint_cols], fp32],
    ):
        scratch = pl.make_tile(
            pl.TileType(shape=[wrench_cols, tile_cols], dtype=fp32, target_memory=pl.MemorySpace.Vec),
            addr=0,
        )
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    itab,
                    ftab,
                    cumul,
                    spheres_cfg,
                    env_idx,
                    grad_pos,
                    grad_quat,
                    grad_spheres,
                    grad_addend,
                    grad_com,
                    batch_com,
                    scratch,
                    grad_out,
                ),
            )

    return kernel


_SHA = pypto.source_sha(_build)
pypto.register("kin_wrench_links", _build, "5a9dfe32943c1daf")
pypto.assert_fresh("kin_wrench_links")
make_kernel = lru_cache(maxsize=32)(_build)
