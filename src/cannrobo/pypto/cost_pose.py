# SPDX-License-Identifier: Apache-2.0
"""goalset 位姿代价（``cost/wp_tool_pose.py`` + ``wp_pose_metric.py``）的 PyPTO-Pro kernel。

设计稿是 :mod:`cannrobo.metal.cost` 的 ``goalset_pose_distance``，一比一搬过来。语义与
``warp_ref`` 的 torch 版（:func:`cannrobo.warp_ref.pose_metric.goalset_pose_distance`）
完全一致，反向仍由 ``autograd.Function`` 的 ``backward`` 乘 cotangent。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(batch, horizon, link)``，goalset 维在线程内**串行**
取总代价最小的目标（并列取第一个，和 torch 的 ``argmin`` 一致）。线程只写自己那一行的六个
输出缓冲，没有原子操作，结果与 worker 数无关。``items = b·h·l``（franka 的 IK 是 32×1×1、
trajopt 是 32×31×1），量级 10^1–10^3，所以 ``threads`` 要取小才铺得开核
（``workers = ceil(items/threads)``，见 ``docs/pypto-notes.md`` §8.3）。

**内存**：零 UB 占用，无 GM 暂存。线程内活跃字节约 45 个 fp32 寄存器（当前位姿 7 +
两个 3×3 度量 18 + 最优候选 15 + 临时）。

**⚠️ 迹要在 kernel 里自己算**：``warp_ref`` 的 ``_trace`` 必须先 ``.contiguous()``，因为
``diagonal(dim1=-2, dim2=-1).sum(-1)`` 在昇腾上会读错内存（见 ``pose_metric.py`` 的
``_trace`` docstring）。kernel 里直接 ``m[c, 0, 0] + m[c, 1, 1] + m[c, 2, 2]``，绕开整条路径。

**helper 只能返回一个标量**（实测 ``ParserTypeError F00001``），所以四元数乘和旋转按分量写成
若干各返回一个标量的 ``@pl.simt.function``，每个重算一次公共子表达式（几个 flop，比
GM 往返便宜得多）。

**数值**：fp32，逐式对应 ``warp/native/quat.h`` 与 torch 版：归一化用**除法**（不是乘倒数）、
``qq`` 按 w、x、y、z 顺序求和、``2 (0, ω) q`` 先乘 2 再除 ``qq``——都是为了和 CPU 参考的
舍入链对齐。乘加没有显式写 fma，因为 CCE 默认就收缩，显式与不显式逐位相同。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。

⚠️ 本文件不能加 ``from __future__ import annotations``（会让 ``@pl.jit`` 静默失效）。
"""

# SIMT kernel 源码对这三条 lint 整文件例外（不是疏忽）：
# - SIM102：嵌套 ``if`` 不能随手合成 ``and``。闭包常量上的 ``if`` 靠的是折叠，把它和运行时
#   比较混进同一个 ``and`` 没有验过；而且"外层条件成立才读内层的张量"这种短路语义在
#   kernel 里是实打实的（越界槽位不能去读参数表）。
# - PLR1730 / SIM114：``max()`` / ``min()`` / 推导式这些 Python builtins 在 SIMT 里不可用
#   （见 docs/pypto-notes.md §3.6），钳位与取大只能写成 ``if`` 或 ``pl.simt.max/min``。
#   （``pl.simt.max/min`` 其实接受 Python 字面量——notes §3.6 那条"配不上字面量"已被推翻；
#   本文件里仍把 0.0 落到局部变量，纯粹是写的时候还没有这个结论，行为上没有差别。）
# ruff: noqa: SIM102, PLR1730, SIM114

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc

#: 一个 block 的线程数。``items = b·h·l``（10^1–10^3），取小才铺得开核；实测扫描见
#: ``docs/pypto-notes.md`` §11.3。基准脚本靠改这个模块级变量扫描，所以它必须进 kernel 名。
THREADS = 32

_MODULE = "cannrobo.pypto.cost_pose"

#: 启动统计（可观测性）。
STATS = {"pose": 0}


def _build(
    threads,
    num_rows,
    batch,
    horizon,
    num_links,
    goal_horizon,
    num_goalset,
    goal_rows,
    goal_batch_rows,
    num_criteria,
    goal_frame_value,
):
    """造一个 goalset 位姿代价 kernel。所有参数都是编译期常量（Python int）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        num_rows: ``batch * horizon * num_links``。
        batch / horizon / num_links: ``b`` / ``h`` / ``l``。
        goal_horizon: 目标的 horizon 维（1 或 ``h``）。
        num_goalset: goalset 维长度 ``n``。
        goal_rows: ``goal_batch_rows * goal_horizon * num_links * num_goalset``，
            ``goal_position`` 平铺后的行数。
        goal_batch_rows: ``goal_position`` 的第 0 维。
        num_criteria: ``2 * num_links``（度量 / 容差表的行数）。
        goal_frame_value: ``PoseErrorFrame.GOAL`` 的整数值。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    rows_per_batch = horizon * num_links
    goal_per_step = num_links * num_goalset
    #: 目标是否随 horizon 变化（闭包 bool，取址公式二选一）。
    goal_has_horizon = goal_horizon > 1

    @pl.simt.function
    def rot_x(qw, qx, qy, qz, vx, vy, vz):
        """``wp.quat_rotate(q, v)`` 的 x 分量。"""
        c = 2.0 * qw * qw - 1.0
        d = 2.0 * (qx * vx + qy * vy + qz * vz)
        return vx * c + qx * d + (qy * vz - qz * vy) * qw * 2.0

    @pl.simt.function
    def rot_y(qw, qx, qy, qz, vx, vy, vz):
        """``wp.quat_rotate(q, v)`` 的 y 分量。"""
        c = 2.0 * qw * qw - 1.0
        d = 2.0 * (qx * vx + qy * vy + qz * vz)
        return vy * c + qy * d + (qz * vx - qx * vz) * qw * 2.0

    @pl.simt.function
    def rot_z(qw, qx, qy, qz, vx, vy, vz):
        """``wp.quat_rotate(q, v)`` 的 z 分量。"""
        c = 2.0 * qw * qw - 1.0
        d = 2.0 * (qx * vx + qy * vy + qz * vz)
        return vz * c + qz * d + (qx * vy - qy * vx) * qw * 2.0

    @pl.simt.function
    def qm_w(aw, ax, ay, az, bw, bx, by, bz):
        """Hamilton 积 ``a * b`` 的 w 分量（wxyz，``warp/native/quat.h``）。"""
        return aw * bw - ax * bx - ay * by - az * bz

    @pl.simt.function
    def qm_x(aw, ax, ay, az, bw, bx, by, bz):
        """Hamilton 积的 x 分量。"""
        return aw * bx + bw * ax + ay * bz - by * az

    @pl.simt.function
    def qm_y(aw, ax, ay, az, bw, bx, by, bz):
        """Hamilton 积的 y 分量。"""
        return aw * by + bw * ay + az * bx - bz * ax

    @pl.simt.function
    def qm_z(aw, ax, ay, az, bw, bx, by, bz):
        """Hamilton 积的 z 分量。"""
        return aw * bz + bw * az + ax * by - bx * ay

    @pl.simt.function(max_threads=threads)
    def body(
        current_position,
        current_quat,
        goal_position,
        goal_quat,
        idxs_goal,
        valid_steps,
        pos_rot_weight,
        position_metric,
        rotation_metric,
        pose_tolerance,
        error_frame,
        out_distance,
        out_position_distance,
        out_rotation_distance,
        out_position_gradient,
        out_rotation_gradient,
        out_goalset_idx,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        pw = pos_rot_weight[0]
        rw = pos_rot_weight[1]
        for row in pl.range(start, num_rows, step):
            b_idx = row // rows_per_batch
            rest = row - b_idx * rows_per_batch
            h_idx = rest // num_links
            l_idx = rest - h_idx * num_links
            steps = valid_steps[b_idx]
            # 末步用前 l 行准则，中间步用后 l 行（与上游 criteria_index 一致）。
            # ⚠️ 上游写的是 ``h_id < steps - 1``，这里**不能照抄**：``pl.range`` 的循环下标在
            # SIMT 里是无符号 ``index``，``steps == 0`` 时 ``steps - 1`` 会在混合比较里回绕成
            # 巨大正数，分支恒真。改写成等价的 ``h_idx + 1 < steps``，两侧全程非负。
            crit = l_idx
            if h_idx + 1 < steps:
                crit = num_links + l_idx
            pm00 = position_metric[crit, 0, 0]
            pm01 = position_metric[crit, 0, 1]
            pm02 = position_metric[crit, 0, 2]
            pm10 = position_metric[crit, 1, 0]
            pm11 = position_metric[crit, 1, 1]
            pm12 = position_metric[crit, 1, 2]
            pm20 = position_metric[crit, 2, 0]
            pm21 = position_metric[crit, 2, 1]
            pm22 = position_metric[crit, 2, 2]
            rm00 = rotation_metric[crit, 0, 0]
            rm01 = rotation_metric[crit, 0, 1]
            rm02 = rotation_metric[crit, 0, 2]
            rm10 = rotation_metric[crit, 1, 0]
            rm11 = rotation_metric[crit, 1, 1]
            rm12 = rotation_metric[crit, 1, 2]
            rm20 = rotation_metric[crit, 2, 0]
            rm21 = rotation_metric[crit, 2, 1]
            rm22 = rotation_metric[crit, 2, 2]
            # 度量迹为 0 或超出 valid_steps 的条目输出全零（迹在这里自己算，不走 diagonal）
            inactive = 0
            if pm00 + pm11 + pm22 + rm00 + rm11 + rm22 <= 0.0:
                inactive = 1
            if h_idx >= steps:
                inactive = 1
            if inactive == 1:
                out_distance[row, 0] = 0.0
                out_distance[row, 1] = 0.0
                out_position_distance[row] = 0.0
                out_rotation_distance[row] = 0.0
                out_position_gradient[row, 0] = 0.0
                out_position_gradient[row, 1] = 0.0
                out_position_gradient[row, 2] = 0.0
                out_rotation_gradient[row, 0] = 0.0
                out_rotation_gradient[row, 1] = 0.0
                out_rotation_gradient[row, 2] = 0.0
                out_rotation_gradient[row, 3] = 0.0
                out_goalset_idx[row] = 0
            else:
                ptol = pose_tolerance[crit, 0]
                rtol = pose_tolerance[crit, 1]
                sel = idxs_goal[b_idx]
                use_goal = 0
                if error_frame[l_idx] == goal_frame_value:
                    use_goal = 1
                cpx = current_position[row, 0]
                cpy = current_position[row, 1]
                cpz = current_position[row, 2]
                cqw = current_quat[row, 0]
                cqx = current_quat[row, 1]
                cqy = current_quat[row, 2]
                cqz = current_quat[row, 3]
                if goal_has_horizon:
                    base = (sel * goal_horizon + h_idx) * goal_per_step + l_idx * num_goalset
                else:
                    base = sel * goal_per_step + l_idx * num_goalset
                best_total = -1.0
                best_slot = 0
                bpc = 0.0
                brc = 0.0
                bpd = 0.0
                brd = 0.0
                bpgx = 0.0
                bpgy = 0.0
                bpgz = 0.0
                brgx = 0.0
                brgy = 0.0
                brgz = 0.0
                bgqw = 1.0
                bgqx = 0.0
                bgqy = 0.0
                bgqz = 0.0
                for k in pl.range(0, num_goalset):
                    gi = base + k
                    gpx = goal_position[gi, 0]
                    gpy = goal_position[gi, 1]
                    gpz = goal_position[gi, 2]
                    gqw = goal_quat[gi, 0]
                    gqx = goal_quat[gi, 1]
                    gqy = goal_quat[gi, 2]
                    gqz = goal_quat[gi, 3]
                    mcpx = cpx
                    mcpy = cpy
                    mcpz = cpz
                    mcqw = cqw
                    mcqx = cqx
                    mcqy = cqy
                    mcqz = cqz
                    mgpx = gpx
                    mgpy = gpy
                    mgpz = gpz
                    mgqw = gqw
                    mgqx = gqx
                    mgqy = gqy
                    mgqz = gqz
                    tqw = 1.0
                    tqx = 0.0
                    tqy = 0.0
                    tqz = 0.0
                    if use_goal == 1:
                        # transform_multiply(transform_inverse(goal), current)
                        iqx = -gqx
                        iqy = -gqy
                        iqz = -gqz
                        ipx = -rot_x(gqw, iqx, iqy, iqz, gpx, gpy, gpz)
                        ipy = -rot_y(gqw, iqx, iqy, iqz, gpx, gpy, gpz)
                        ipz = -rot_z(gqw, iqx, iqy, iqz, gpx, gpy, gpz)
                        mcpx = rot_x(gqw, iqx, iqy, iqz, cpx, cpy, cpz) + ipx
                        mcpy = rot_y(gqw, iqx, iqy, iqz, cpx, cpy, cpz) + ipy
                        mcpz = rot_z(gqw, iqx, iqy, iqz, cpx, cpy, cpz) + ipz
                        mcqw = qm_w(gqw, iqx, iqy, iqz, cqw, cqx, cqy, cqz)
                        mcqx = qm_x(gqw, iqx, iqy, iqz, cqw, cqx, cqy, cqz)
                        mcqy = qm_y(gqw, iqx, iqy, iqz, cqw, cqx, cqy, cqz)
                        mcqz = qm_z(gqw, iqx, iqy, iqz, cqw, cqx, cqy, cqz)
                        mgpx = 0.0
                        mgpy = 0.0
                        mgpz = 0.0
                        mgqw = 1.0
                        mgqx = 0.0
                        mgqy = 0.0
                        mgqz = 0.0
                        tqw = gqw
                        tqx = gqx
                        tqy = gqy
                        tqz = gqz
                    # --- compute_quadratic_pose_metric：位置项 --------------------
                    dx = mcpx - mgpx
                    dy = mcpy - mgpy
                    dz = mcpz - mgpz
                    mdx = pm00 * dx + pm01 * dy + pm02 * dz
                    mdy = pm10 * dx + pm11 * dy + pm12 * dz
                    mdz = pm20 * dx + pm21 * dy + pm22 * dz
                    pd2 = dx * mdx + dy * mdy + dz * mdz
                    if pd2 < 0.0:
                        pd2 = 0.0
                    pdist = pl.simt.sqrt(pd2)
                    pcost = 0.5 * pw * pd2
                    pgx = pw * mdx
                    pgy = pw * mdy
                    pgz = pw * mdz
                    if pdist <= ptol:
                        pcost = 0.0
                        pdist = 0.0
                        pgx = 0.0
                        pgy = 0.0
                        pgz = 0.0
                    # --- 旋转项 --------------------------------------------------
                    rcost = 0.0
                    rdist = 0.0
                    rgx = 0.0
                    rgy = 0.0
                    rgz = 0.0
                    if rm00 + rm11 + rm22 > 0.0:
                        if rw != 0.0:
                            # conj(目标四元数)：实参一律先落到局部变量（helper 的字面量 /
                            # 表达式实参没验过，不冒这个险）
                            cgx = -mgqx
                            cgy = -mgqy
                            cgz = -mgqz
                            eqw = qm_w(mcqw, mcqx, mcqy, mcqz, mgqw, cgx, cgy, cgz)
                            eqx = qm_x(mcqw, mcqx, mcqy, mcqz, mgqw, cgx, cgy, cgz)
                            eqy = qm_y(mcqw, mcqx, mcqy, mcqz, mgqw, cgx, cgy, cgz)
                            eqz = qm_z(mcqw, mcqx, mcqy, mcqz, mgqw, cgx, cgy, cgz)
                            # quat_normalize：长度 > 0 时**除以**长度（和 torch 版同一条链）
                            elen = pl.simt.sqrt(eqw * eqw + eqx * eqx + eqy * eqy + eqz * eqz)
                            if elen > 0.0:
                                eqw = eqw / elen
                                eqx = eqx / elen
                                eqy = eqy / elen
                                eqz = eqz / elen
                            else:
                                eqw = 1.0
                                eqx = 0.0
                                eqy = 0.0
                                eqz = 0.0
                            # 最短弧半球；w == 0 时按 x、y、z 字典序定号
                            flip = 0
                            if eqw < 0.0:
                                flip = 1
                            if eqw == 0.0:
                                if eqx != 0.0:
                                    if eqx < 0.0:
                                        flip = 1
                                elif eqy != 0.0:
                                    if eqy < 0.0:
                                        flip = 1
                                elif eqz != 0.0:
                                    if eqz < 0.0:
                                        flip = 1
                            if flip == 1:
                                eqw = -eqw
                                eqx = -eqx
                                eqy = -eqy
                                eqz = -eqz
                            rex = 2.0 * eqx
                            rey = 2.0 * eqy
                            rez = 2.0 * eqz
                            mex = rm00 * rex + rm01 * rey + rm02 * rez
                            mey = rm10 * rex + rm11 * rey + rm12 * rez
                            mez = rm20 * rex + rm21 * rey + rm22 * rez
                            rd2 = rex * mex + rey * mey + rez * mez
                            if rd2 < 0.0:
                                rd2 = 0.0
                            rdist = pl.simt.sqrt(rd2)
                            rcost = rw * rd2
                            eg0 = 2.0 * rw * mex
                            eg1 = 2.0 * rw * mey
                            eg2 = 2.0 * rw * mez
                            # transpose(L) * g，L = [[s, v2, -v1], [-v2, s, v0], [v1, -v0, s]]
                            rgx = eqw * eg0 - eqz * eg1 + eqy * eg2
                            rgy = eqz * eg0 + eqw * eg1 - eqx * eg2
                            rgz = -eqy * eg0 + eqx * eg1 + eqw * eg2
                            if rdist <= rtol:
                                rcost = 0.0
                                rdist = 0.0
                                rgx = 0.0
                                rgy = 0.0
                                rgz = 0.0
                    total = pcost + rcost
                    take = 0
                    if best_total < 0.0:
                        take = 1
                    elif total < best_total:
                        take = 1
                    if take == 1:
                        best_total = total
                        best_slot = k
                        bpc = pcost
                        brc = rcost
                        bpd = pdist
                        brd = rdist
                        bpgx = pgx
                        bpgy = pgy
                        bpgz = pgz
                        brgx = rgx
                        brgy = rgy
                        brgz = rgz
                        bgqw = tqw
                        bgqx = tqx
                        bgqy = tqy
                        bgqz = tqz
                # --- GOAL 误差系：梯度旋回世界系 ---------------------------------
                fpx = bpgx
                fpy = bpgy
                fpz = bpgz
                frx = brgx
                fry = brgy
                frz = brgz
                if use_goal == 1:
                    fpx = rot_x(bgqw, bgqx, bgqy, bgqz, bpgx, bpgy, bpgz)
                    fpy = rot_y(bgqw, bgqx, bgqy, bgqz, bpgx, bpgy, bpgz)
                    fpz = rot_z(bgqw, bgqx, bgqy, bgqz, bpgx, bpgy, bpgz)
                    frx = rot_x(bgqw, bgqx, bgqy, bgqz, brgx, brgy, brgz)
                    fry = rot_y(bgqw, bgqx, bgqy, bgqz, brgx, brgy, brgz)
                    frz = rot_z(bgqw, bgqx, bgqy, bgqz, brgx, brgy, brgz)
                # angular_cotangent_to_wxyz_quaternion_cotangent：2 (0, ω) q / (q·q)
                qq = cqw * cqw + cqx * cqx + cqy * cqy + cqz * cqz
                azero = 0.0
                qgw = 2.0 * qm_w(azero, frx, fry, frz, cqw, cqx, cqy, cqz) / qq
                qgx = 2.0 * qm_x(azero, frx, fry, frz, cqw, cqx, cqy, cqz) / qq
                qgy = 2.0 * qm_y(azero, frx, fry, frz, cqw, cqx, cqy, cqz) / qq
                qgz = 2.0 * qm_z(azero, frx, fry, frz, cqw, cqx, cqy, cqz) / qq
                out_distance[row, 0] = bpc
                out_distance[row, 1] = brc
                out_position_distance[row] = bpd
                out_rotation_distance[row] = brd
                out_position_gradient[row, 0] = fpx
                out_position_gradient[row, 1] = fpy
                out_position_gradient[row, 2] = fpz
                out_rotation_gradient[row, 0] = qgw
                out_rotation_gradient[row, 1] = qgx
                out_rotation_gradient[row, 2] = qgy
                out_rotation_gradient[row, 3] = qgz
                out_goalset_idx[row] = best_slot

    @pl.jit(name=f"curobo_cost_pose_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        current_position: pl.Tensor[[num_rows, 3], fp32],
        current_quat: pl.Tensor[[num_rows, 4], fp32],
        goal_position: pl.Tensor[[goal_rows, 3], fp32],
        goal_quat: pl.Tensor[[goal_rows, 4], fp32],
        idxs_goal: pl.Tensor[[batch], int32],
        valid_steps: pl.Tensor[[batch], int32],
        pos_rot_weight: pl.Tensor[[2], fp32],
        position_metric: pl.Tensor[[num_criteria, 3, 3], fp32],
        rotation_metric: pl.Tensor[[num_criteria, 3, 3], fp32],
        pose_tolerance: pl.Tensor[[num_criteria, 2], fp32],
        error_frame: pl.Tensor[[num_links], int32],
        out_distance: pl.Tensor[[num_rows, 2], fp32],
        out_position_distance: pl.Tensor[[num_rows], fp32],
        out_rotation_distance: pl.Tensor[[num_rows], fp32],
        out_position_gradient: pl.Tensor[[num_rows, 3], fp32],
        out_rotation_gradient: pl.Tensor[[num_rows, 4], fp32],
        out_goalset_idx: pl.Tensor[[num_rows], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    current_position,
                    current_quat,
                    goal_position,
                    goal_quat,
                    idxs_goal,
                    valid_steps,
                    pos_rot_weight,
                    position_metric,
                    rotation_metric,
                    pose_tolerance,
                    error_frame,
                    out_distance,
                    out_position_distance,
                    out_rotation_distance,
                    out_position_gradient,
                    out_rotation_gradient,
                    out_goalset_idx,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
POSE_SOURCE_SHA = "05d657e4ba0061a4"

pypto.register("cost_pose", _build, POSE_SOURCE_SHA)
pypto.assert_fresh("cost_pose")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(
    current_position,
    current_quat,
    goal_position,
    goal_quat,
    idxs_goal,
    valid_steps,
    position_orientation_weight,
    position_metric,
    rotation_metric,
    pose_tolerance,
    error_frame,
    goal_frame_value,
    out_distance,
    out_position_distance,
    out_rotation_distance,
    out_position_gradient,
    out_rotation_gradient,
    out_goalset_idx,
):
    """启动 goalset 位姿代价 kernel，结果写进六个输出缓冲。

    形状与 :func:`cannrobo.warp_ref.pose_metric.goalset_pose_distance` 相同
    （``goal_position`` 已经是 5 维 ``(g, gh, l, n, 3)``）。``out_goalset_idx`` 必须是 int32。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    if not pypto.is_available():
        raise RuntimeError(f"{_MODULE}: PyPTO-Pro 不可用")
    b, h, num_links, _ = current_position.shape
    goal_batch_rows = int(goal_position.shape[0])
    goal_horizon = int(goal_position.shape[1])
    num_goalset = int(goal_position.shape[3])
    num_rows = b * h * num_links
    if num_rows == 0:
        return
    goal_rows = goal_batch_rows * goal_horizon * num_links * num_goalset
    num_criteria = int(position_metric.shape[0])

    cur_p = cc.as_in(current_position, "current_position", num_rows * 3, (num_rows, 3), _MODULE)
    cur_q = cc.as_in(current_quat, "current_quat", num_rows * 4, (num_rows, 4), _MODULE)
    goal_p = cc.as_in(goal_position, "goal_position", goal_rows * 3, (goal_rows, 3), _MODULE)
    goal_q = cc.as_in(goal_quat, "goal_quat", goal_rows * 4, (goal_rows, 4), _MODULE)
    sel = cc.as_int(idxs_goal, "idxs_goal", b, (b,), _MODULE)
    steps = cc.as_int(valid_steps, "valid_steps", b, (b,), _MODULE)
    weight = cc.as_in(
        position_orientation_weight, "position_orientation_weight", 2, (2,), _MODULE
    )
    pmetric = cc.as_in(
        position_metric, "position_metric", num_criteria * 9, (num_criteria, 3, 3), _MODULE
    )
    rmetric = cc.as_in(
        rotation_metric, "rotation_metric", num_criteria * 9, (num_criteria, 3, 3), _MODULE
    )
    tol = cc.as_in(
        pose_tolerance, "pose_tolerance", num_criteria * 2, (num_criteria, 2), _MODULE
    )
    frame = cc.as_int(error_frame, "error_frame", num_links, (num_links,), _MODULE)
    o_dist = cc.as_out(out_distance, "out_distance", num_rows * 2, (num_rows, 2), _MODULE)
    o_pd = cc.as_out(
        out_position_distance, "out_position_distance", num_rows, (num_rows,), _MODULE
    )
    o_rd = cc.as_out(
        out_rotation_distance, "out_rotation_distance", num_rows, (num_rows,), _MODULE
    )
    o_pg = cc.as_out(
        out_position_gradient, "out_position_gradient", num_rows * 3, (num_rows, 3), _MODULE
    )
    o_rg = cc.as_out(
        out_rotation_gradient, "out_rotation_gradient", num_rows * 4, (num_rows, 4), _MODULE
    )
    o_idx = cc.as_out(
        out_goalset_idx,
        "out_goalset_idx",
        num_rows,
        (num_rows,),
        _MODULE,
        dtype=torch.int32,
    )

    threads = THREADS
    kernel = _make_kernel(
        threads,
        num_rows,
        b,
        h,
        num_links,
        goal_horizon,
        num_goalset,
        goal_rows,
        goal_batch_rows,
        num_criteria,
        int(goal_frame_value),
    )
    kernel[None, cc.workers(num_rows, threads)](
        cur_p,
        cur_q,
        goal_p,
        goal_q,
        sel,
        steps,
        weight,
        pmetric,
        rmetric,
        tol,
        frame,
        o_dist,
        o_pd,
        o_rd,
        o_pg,
        o_rg,
        o_idx,
    )
    STATS["pose"] += 1


__all__ = ["POSE_SOURCE_SHA", "STATS", "THREADS", "launch"]
