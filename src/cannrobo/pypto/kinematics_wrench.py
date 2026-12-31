# SPDX-License-Identifier: Apache-2.0
"""link-wrench 反向的 PyPTO-Pro kernel（仅 npu 设备）。

复刻上游 ``kernels/kinematics/kinematics_backward_kernel.cuh``，设计照
:mod:`cannrobo.metal.kinematics` 的 ``kinematics_link_wrench_backward``。语义与各 map
的编码见 :mod:`cannrobo.backends.torch_ref.kinematics` 的
``launch_kinematics_link_wrench_backward`` docstring。

## 设计说明

在支持的小型运动树上，入口选择按 link 并行的片上版本，见
:mod:`cannrobo.pypto.kinematics_wrench_links`。以下说明描述原有的通用路径。

**工作单元**：一个 SIMT 线程负责一个 ``batch·horizon`` 项 ``b``，线程内两步走完：

1. 把球体 / 工具位姿 / 质心的余切折算成各 link 上的世界系 wrench ``(moment, force)``，
   累加进这个线程私有的一段 GM 暂存（上游放 shared memory，CUDA 版用 ``atomicAdd``；
   这里每个线程只碰自己那 ``L × 6`` 个格子，**没有任何原子操作**，累加顺序固定为
   球体序 → 工具序 → link 序，与 ``torch_ref`` 的 ``index_add_`` 顺序一致，结果可复现）。
2. 对每个关节 ``j`` 取 ``joint_links_data`` 列出的 link ``l``，把 ``l`` 子树里所有 link 的
   wrench 求和，再投影到关节轴：旋转 ``scale * axis · (moment - origin × force)``、
   平移 ``scale * axis · force``。

**为什么不拆成"每 (b, link) 一个线程算 wrench" + "每 (b, 关节) 一个线程投影"两次启动**：
总工作量不变（第 1 步的工作就是 S + T + L 次折算，和线程怎么切无关），而 ``b`` 这一个轴在
``num_bh`` 达到几百以上时已经把 56 个核铺满；拆开只是多付一次启动。小 ``num_bh`` 时更是
纯启动地板。所以维持一次启动，和 Metal 版一致。

**子树求和不用位运算**：上游与 Metal 版在 kernel 里逐字 ``ctz`` 取 influence bitmask 的位；
这里改成主机侧把 bitmask 一次展开成按 link 升序的 CSR（见
:func:`cannrobo.pypto.kinematics._subtree_csr`），设备侧只剩
``pl.range(off[l], off[l+1])`` 的变长遍历。少了每个 link 一次位运算，而且累加顺序天然等于
``torch_ref`` 那个 ``einsum`` 沿 link 下标升序的顺序。
（顺便：int32 的运行时 ``>>`` / ``&`` 在 0.2.1 上实测可用，见 ``docs/pypto-notes.md`` §8.1，
所以这是选择而不是绕路。）

**内存**：零 UB 占用。一块 ``batch × L × 6`` 的 fp32 GM 暂存（``L = 13`` / batch 2000 时
624 KB），由 :func:`cannrobo.pypto.kinematics._scratch` 持有、只增不减。

**特化**：形状与 ``compute_com`` / ``grad_spheres_addend`` 两个开关都是闭包常量，按
``lru_cache`` 缓存编译产物。两个开关落在最外层（``compute_com``）和球体循环里
（``has_addend``，每球一次标量比较，相对每球 ~25 次 GM 访存可忽略）。

**数值**：fp32，乘加链按 ``torch_ref`` / Metal 的逐项写法写，不用 ``pl.simt.fma``。

验证边界同 :mod:`cannrobo.pypto.kinematics`。⚠️ 同样**不能**加
``from __future__ import annotations``。
"""

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto.kinematics import (
    JOINT_X_PRISM,
    JOINT_X_ROT,
    _env_index,
    _in,
    _out,
    _pack_tables,
    _scratch,
    _shape_tag,
    _workers,
)

#: block 宽度的**覆盖**值；``None`` 表示按工作项数自动挑，取法与前向 kernel 相同
#: （:func:`cannrobo.pypto.cost_common.fill_threads`，理由见
#: :data:`cannrobo.pypto.kinematics.THREADS` 的注释）。
#:
#: 原来跟着前向一起写死 64，于是真实 ``batch_size = 324`` 时只有 ``ceil(324/64) = 6`` 个
#: block、**56 个核只用 6 个**。按真实规模扫参（卡 6，固定输入直接调 launch，取 min，µs；
#: 每一档输出都逐位相同）：
#:
#: | ``THREADS`` | 4 | **6** | **8** | 16 | **32** | **64** | 128 |
#: |---|---:|---:|---:|---:|---:|---:|---:|
#: | ``num_bh=324``（mpc） | 184.2 | 151.1 | **144.7** | 156.2 | 171.6 | 207.8 | 368.9 |
#: | ``num_bh=972``（plan） | 343.4 | 253.7 | 256.0 | 222.4 | **176.2** | 212.8 | 325.5 |
#:
#: ``fill_threads`` 给 324 → 6（151.1，比 64 快 1.38×；实测最优的 8 是 144.7，差 4%）、
#: 972 → 18（比 64 略好）。没有为这两档单独写表驱动——差的那几个百分点撑不起又一条特例。
THREADS = None

#: ``float`` 的最小正规数，四元数分支里给 ``rsqrt`` 兜底。
_TINY = 1.1754943508222875e-38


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
    off_sphere_link,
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
    """造一个 link-wrench 反向 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        batch: ``batch_size``。
        num_links / n_joints / n_tool / num_spheres: ``L`` / ``J`` / ``T`` / 球数。
        sphere_grad_stride: ``grad_spheres`` 每个 batch 项的球体槽位数（可大于球数）。
        sphere_cfg_envs / sphere_cfg_stride: ``robot_spheres`` 的前两维。
        horizon: 多 env 选球体配置时的 ``b // horizon``。
        compute_com: 是否把质心余切计入 wrench。
        has_addend: 是否有 ``grad_spheres_addend``（没有时该形参传 ``grad_spheres`` 自己，
            kernel 不读它）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    tool_rows = max(n_tool, 1)
    joint_cols = max(n_joints, 1)
    wrench_cols = num_links * 6
    env_rows = max(-(-batch // max(horizon, 1)), 1)
    step_h = max(horizon, 1)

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
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for b in pl.range(start, batch, stride):
            for i in pl.range(0, wrench_cols):
                wrench[b, i] = 0.0

            # --- 球体余切：force = dL/dp，moment = p_world × force --------------
            env = env_idx[b // step_h]
            for s in pl.range(0, num_spheres):
                sl = itab[off_sphere_link + s]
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
                base = sl * 6
                wrench[b, base] = wrench[b, base] + (py * fz - pz * fy)
                wrench[b, base + 1] = wrench[b, base + 1] + (pz * fx - px * fz)
                wrench[b, base + 2] = wrench[b, base + 2] + (px * fy - py * fx)
                wrench[b, base + 3] = wrench[b, base + 3] + fx
                wrench[b, base + 4] = wrench[b, base + 4] + fy
                wrench[b, base + 5] = wrench[b, base + 5] + fz

            # --- 工具位姿余切：moment = p × force + 四元数余切折成的世界系角余切 ---
            for t in pl.range(0, n_tool):
                tl = itab[off_tool + t]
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
                tbase = tl * 6
                wrench[b, tbase] = wrench[b, tbase] + ((ty * gz - tz * gy) + angx)
                wrench[b, tbase + 1] = wrench[b, tbase + 1] + ((tz * gx - tx * gz) + angy)
                wrench[b, tbase + 2] = wrench[b, tbase + 2] + ((tx * gy - ty * gx) + angz)
                wrench[b, tbase + 3] = wrench[b, tbase + 3] + gx
                wrench[b, tbase + 4] = wrench[b, tbase + 4] + gy
                wrench[b, tbase + 5] = wrench[b, tbase + 5] + gz

            # --- 质心余切：有质量的 link 各分到 (m_l / M) * dL/dcom ---------------
            if compute_com:
                total = batch_com[b, 3]
                if total > 0.0:
                    cgx = grad_com[b, 0]
                    cgy = grad_com[b, 1]
                    cgz = grad_com[b, 2]
                    for cl in pl.range(0, num_links):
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
                            cbase = cl * 6
                            wrench[b, cbase] = wrench[b, cbase] + (cpy * mfz - cpz * mfy)
                            wrench[b, cbase + 1] = wrench[b, cbase + 1] + (cpz * mfx - cpx * mfz)
                            wrench[b, cbase + 2] = wrench[b, cbase + 2] + (cpx * mfy - cpy * mfx)
                            wrench[b, cbase + 3] = wrench[b, cbase + 3] + mfx
                            wrench[b, cbase + 4] = wrench[b, cbase + 4] + mfy
                            wrench[b, cbase + 5] = wrench[b, cbase + 5] + mfz

            # --- 子树 wrench 求和 + 投影到关节轴 ----------------------------------
            for j in pl.range(0, n_joints):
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
                            smx = smx + wrench[b, ol]
                            smy = smy + wrench[b, ol + 1]
                            smz = smz + wrench[b, ol + 2]
                            sfx = sfx + wrench[b, ol + 3]
                            sfy = sfy + wrench[b, ol + 4]
                            sfz = sfz + wrench[b, ol + 5]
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

    @pl.jit(
        name=f"curobo_kin_wrench_{_SHA}_t{threads}_b{batch}L{num_links}J{n_joints}"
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
        wrench: pl.Tensor[[batch, wrench_cols], fp32],
        grad_out: pl.Tensor[[batch, joint_cols], fp32],
    ):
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
                    wrench,
                    grad_out,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里治构建缓存按名字做 key 这条（DSL 限制 II-12）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
WRENCH_SOURCE_SHA = "78914a97247a4519"

pypto.register("kin_wrench", _build, WRENCH_SOURCE_SHA)
# 导入期校验一次；放进调用路径会很贵（1.6 ms/次），见 :mod:`cannrobo.pypto.kinematics`。
pypto.assert_fresh("kin_wrench")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(
    grad_out,
    grad_nlinks_pos,
    grad_nlinks_quat,
    grad_spheres,
    grad_center_of_mass,
    batch_center_of_mass,
    global_cumul_mat,
    robot_spheres,
    link_masses_com,
    joint_map_type,
    joint_link_influence_words,
    joint_links_data,
    joint_links_offsets,
    joint_offset_map,
    tool_frame_map,
    link_sphere_map,
    env_query_idx,
    batch_size,
    horizon,
    num_envs,
    n_joints,
    num_spheres,
    compute_com,
    grad_spheres_addend=None,
):
    """启动 link-wrench 反向 kernel（一次启动），``grad_out`` 全量覆盖写入。

    Raises:
        RuntimeError: 张量不在 npu 上 / dtype 不对 / 不连续 / 元素数不够，或拓扑表不合法。
    """
    from cannrobo.backends.torch_ref._math import static_cache

    device = global_cumul_mat.device
    num_links = int(global_cumul_mat.shape[-3])
    n_tool = int(tool_frame_map.shape[0])
    num_spheres = max(int(num_spheres), 0)
    compute_com = bool(compute_com)
    has_addend = grad_spheres_addend is not None and num_spheres > 0

    # 每个 link 占 6 行，每行 8 个 fp32。上限是**实测**的，见
    # kinematics_wrench_links.MAX_LINKS 的注记（950PR 上 48 个 link 就会把卡打挂）。
    # 更大的运动树和没有碰撞球的调用沿用原 kernel。
    from cannrobo.pypto import kinematics_wrench_links as links

    cooperative = 0 < num_links <= links.MAX_LINKS and 0 < n_joints <= 64 and num_spheres > 0
    sources = [joint_map_type, joint_offset_map, tool_frame_map, joint_links_data]
    sources += [joint_links_offsets, joint_link_influence_words, link_masses_com]
    if num_spheres:
        sources.append(link_sphere_map)
    tables = static_cache(
        f"pypto_kin_wrench:{num_links}:{n_joints}:{num_spheres}",
        tuple(sources),
        lambda: _pack_tables(
            device,
            num_links,
            n_joints,
            joint_map_type,
            joint_offset_map,
            # 反向用不到 fixed_transform（累积变换是输入），但 fp32 表的布局两个 kernel
            # 共用，所以这里塞一块同形状的零；它永远不会被读到。
            torch.zeros(num_links, 3, 4),
            link_masses_com,
            tool_frame_map=tool_frame_map,
            link_sphere_map=link_sphere_map[:num_spheres] if num_spheres else None,
            csr=(joint_links_data, joint_links_offsets, n_joints, True),
            influence_words=joint_link_influence_words,
            group_spheres=cooperative,
        ),
    )

    joint_cols = max(n_joints, 1)
    cumul = _in(
        global_cumul_mat,
        "global_cumul_mat",
        batch_size * num_links * 12,
        (batch_size, num_links, 12),
    )
    out = _out(grad_out, "grad_out", batch_size * joint_cols, (batch_size, joint_cols))

    if n_tool:
        gpos = _in(
            grad_nlinks_pos, "grad_nlinks_pos", batch_size * n_tool * 3, (batch_size, n_tool, 3)
        )
        gquat = _in(
            grad_nlinks_quat, "grad_nlinks_quat", batch_size * n_tool * 4, (batch_size, n_tool, 4)
        )
    else:
        gpos = _scratch("wb_pos_dummy", (batch_size, 1, 3), torch.float32, device, zero=True)
        gquat = _scratch("wb_quat_dummy", (batch_size, 1, 4), torch.float32, device, zero=True)

    if num_spheres:
        grad_stride = grad_spheres.numel() // (batch_size * 4)
        cfg_envs = int(robot_spheres.shape[0])
        cfg_stride = int(robot_spheres.shape[-2])
        if grad_stride < num_spheres or cfg_stride < num_spheres:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: num_spheres={num_spheres} 超过球体 buffer"
                f"（梯度 {grad_stride}、配置 {cfg_stride}）"
            )
        numel = batch_size * grad_stride * 4
        gsph = _in(grad_spheres, "grad_spheres", numel, (batch_size, grad_stride, 4))
        gadd = (
            _in(grad_spheres_addend, "grad_spheres_addend", numel, (batch_size, grad_stride, 4))
            if has_addend
            else gsph
        )
        cfg = _in(
            robot_spheres, "robot_spheres", cfg_envs * cfg_stride * 4, (cfg_envs, cfg_stride, 4)
        )
    else:
        grad_stride = 1
        cfg_envs = 1
        cfg_stride = 1
        gsph = _scratch("wb_sph_dummy", (batch_size, 1, 4), torch.float32, device, zero=True)
        gadd = gsph
        cfg = _scratch("wb_cfg_dummy", (1, 1, 4), torch.float32, device, zero=True)

    if compute_com:
        gcom = _in(grad_center_of_mass, "grad_center_of_mass", batch_size * 4, (batch_size, 4))
        bcom = _in(batch_center_of_mass, "batch_center_of_mass", batch_size * 4, (batch_size, 4))
    else:
        gcom = _scratch("wb_gcom_dummy", (batch_size, 4), torch.float32, device, zero=True)
        bcom = gcom

    env_idx = _env_index(
        env_query_idx, num_envs if num_spheres else 1, batch_size, horizon, device
    )

    off = tables.offsets
    threads = THREADS if THREADS is not None else cc.fill_threads(batch_size)
    if cooperative:
        build = links.make_kernel
        threads = links.THREADS
        sphere_table = off["sphere_offset"]
        states_per_block = threads // links.LINK_LANES
        scratch_args = ()
    else:
        build = _make_kernel
        sphere_table = off["sphere_link"]
        states_per_block = threads
        scratch_args = (_scratch("wrench", (batch_size, num_links * 6), torch.float32, device),)
    kernel = build(
        threads,
        batch_size,
        num_links,
        n_joints,
        n_tool,
        num_spheres,
        grad_stride,
        cfg_envs,
        cfg_stride,
        max(horizon, 1),
        off["jtype"],
        off["tool"],
        sphere_table,
        off["csr_off"],
        off["csr_data"],
        off["sub_off"],
        off["sub_data"],
        int(tables.itab.numel()),
        off["joffset"],
        off["mass"],
        int(tables.ftab.numel()),
        compute_com,
        has_addend,
    )
    kernel[None, _workers(batch_size, states_per_block)](
        tables.itab,
        tables.ftab,
        cumul,
        cfg,
        env_idx,
        gpos,
        gquat,
        gsph,
        gadd,
        gcom,
        bcom,
        *scratch_args,
        out,
    )


__all__ = ["THREADS", "WRENCH_SOURCE_SHA", "launch"]
