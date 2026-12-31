# SPDX-License-Identifier: Apache-2.0
"""正运动学 / 碰撞球体 / 雅可比的 PyPTO-Pro kernel（仅 npu 设备）+ 公共分派层。

复刻上游 ``kernels/kinematics/kinematics_forward_kernel.cuh`` 与
``kinematics_forward_helper.cuh``。全部 map 的编码、四元数约定、3x4 仿射布局见
:mod:`cannrobo.backends.torch_ref.kinematics` 的模块 docstring，这里只记实现。
设计上一比一照搬 :mod:`cannrobo.metal.kinematics`（它已经做过"按拓扑深度分层 →
每线程一个 batch 项沿链串行"这一步改写），不从 CUDA 版重想。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：先由每个 block 的前 ``groups`` 个线程各处理一个状态，沿运动链递推
累积变换，并写工具位姿、质心和雅可比。所有线程完成这一阶段后在 block 内同步一次。
第二阶段按状态分组，每组至多 16 个线程沿球编号跨步计算世界坐标。各组只读同一个
block 第一阶段已经写完的变换，不跨 block 取数。两阶段沿用相同的状态起点和步长，
即使发生 grid-stride 循环也不复用尚未读完的行。尾部没有状态的线程也参加屏障。

三个前向入口仍共用一次启动，没有新增暂存区或原子操作。没有球体时只有第一阶段。
每个状态内的运动链递推与每球的乘加顺序不变。

**为什么沿链串行**：运动链是严格的串行递推（``cumul[l] = cumul[parent[l]] @ local[l]``），
跨 lane 搬数据 15–20 ns 而算术 0.3 ns，且没有 lane shift 指令——log 深度的并行化实测比串行
更慢。运动链阶段的并行度来自外层独立轴 ``batch × horizon``。

**内存**：零 UB 占用（SIMT 直通 GM，不 ``make_tile`` / 不 ``pl.load``）。线程内的活跃字节约
30 个 fp32 寄存器（父变换 12 + 本地列 12 + 临时）。``write_global_cumul=False`` 时累积变换
写进 :func:`_scratch` 持有的 GM 暂存，不动调用方的 ``global_cumul_mat``。**线程内对 GM 的
写后读**（父 link 的累积变换）在 0.2.1 + CANN 9.1.0 上实测正确，见 ``docs/pypto-notes.md``。

**球体并行**：此前按相邻球复用同一 link 变换，见 ``docs/pypto-notes.md`` §28。
在 950PR_9589 上，Franka 的 65 个球由单个线程串行处理仍需约一半前向时间。
改由同组线程同时读相邻球，按各自 link 直接查累积变换，不要求映射有序。
线程数扫描和完整规划验证见 ``docs/perf.md`` 昇腾第十九轮。

⚠️ **"把父变换也留在寄存器里"那条试过，退掉了。** 链递推现在每个 link 要从 GM 读回父
link 的 12 个标量，而 ``parent == l - 1`` 几乎总成立，留在寄存器里能把 ``kinematics``
从 32.2 压到 **22.3 µs/次（1.44×）**——但同一次 profile 里 ``optimization_lbfgs``
**稳定从 28.4 涨到 37–39 µs**，净账比不改还差 0.8 ms。细节与判据见 §28.2。

**拓扑表**：和 Metal 版一样打包成一块 int32 表 + 一块 fp32 表，但**段偏移是 Python 闭包常量
而不是表头里的运行时读**（SIMT 的形参 shape 本来就是编译期常量，段长度自然也是），比 Metal
版少一层间址。打包经 ``static_cache`` 按源张量身份缓存，稳态下没有主机同步；打包时顺带查
下标范围（kernel 里越界读写不会报错）。

**特化**：SIMT 的 Tensor 形参必须是静态 shape（``pl.DYNAMIC`` 会被 ``pl.simt.launch`` 拒），
所以 ``(batch, L, J, T, 球数, 各 buffer 的 stride, num_envs, horizon)`` 和两个开关都是闭包
常量，按 :func:`functools.lru_cache` 缓存编译产物。cuRobo 一次求解内这些量不变。
``compute_com`` / 雅可比开关走**闭包 bool 上的 `if`**（实测会被正确折叠，见
``docs/pypto-notes.md`` 新增的 §8.1）：它们在线程体的最外层，每线程最多测一次，
不像自碰撞那个算子的模式开关落在内层循环里，所以不必拆成多个函数体。

**数值**：fp32。乘加链按 ``torch_ref`` / Metal 的逐项写法写（``((p0*c0+p1*c1)+p2*c2)+p3``），
**不用** ``pl.simt.fma``：Metal 版实测显式 fma 对 golden 并不更近。四元数四分支 + 归一化 +
``w >= 0`` 与上游 ``quaternion_from_rotation_matrix`` 逐项对应。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR
（本轮为 950PR_9589，平台描述符报 64 个 Vector 核）、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。别的工具链上必须重新验证。

⚠️ **本文件不能加 ``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，
``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数（症状是启动时
``TypeError: 'function' object is not subscriptable``）。
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc

#: 可手动覆盖每个 block 的总线程数。默认按状态数决定并行的运动链数，
#: 再增加球体阶段的线程。batch_size 已包含 horizon，不能再乘一次。
#: 运动链分配依据见 docs/pypto-notes.md §21。
THREADS = None
_SPHERE_LANES = 16


#: 关节类型编码（上游 ``kinematics_constants.h``；与 ``torch_ref._math`` 的常量一致）。
JOINT_X_PRISM = 0
JOINT_Z_PRISM = 2
JOINT_X_ROT = 3

#: ``float`` 的最小正规数，四元数分支里给 ``rsqrt`` 兜底（与 torch 的 ``finfo.tiny`` 同值）。
_TINY = 1.1754943508222875e-38

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 PyPTO。
STATS = {"kin_forward": 0, "kin_wrench": 0}

#: 入口调用次数。
CALLS = {
    "launch_kinematics_forward": 0,
    "launch_kinematics_forward_spheres": 0,
    "launch_kinematics_forward_spheres_jacobian": 0,
    "launch_kinematics_link_wrench_backward": 0,
}


def _build(
    threads,
    lanes,
    batch,
    num_links,
    n_joints,
    n_tool,
    num_spheres,
    sphere_out_stride,
    sphere_cfg_envs,
    sphere_cfg_stride,
    horizon,
    off_jtype,
    off_jmap,
    off_parent,
    off_tool,
    off_sphere_link,
    off_csr_off,
    off_csr_data,
    int_len,
    off_fixed,
    off_joffset,
    off_mass,
    float_len,
    compute_com,
    with_jacobian,
):
    """造一个前向 kernel。所有参数都是编译期常量（Python int / bool）。

    段偏移（``off_*``）由 :func:`_pack_tables` 算出，在这里当闭包常量用，所以 kernel 里
    读表是 ``itab[off_jtype + l]`` 这种一次间址，不需要先读表头。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        lanes: 球体阶段每个状态的线程数，整除 threads。
        batch: ``batch_size``，即 ``batch * horizon`` 展平后的总数。
        num_links: link 数 ``L``。
        n_joints: 广义坐标数 ``J``。
        n_tool: 工具坐标系数 ``T``；为 0 时工具循环为空。
        num_spheres: 要写的球体数；为 0 时球体循环为空、球体 buffer 一个字节都不碰。
        sphere_out_stride: ``batch_robot_spheres`` 每个 batch 项的球体槽位数（可大于
            ``num_spheres``，多出的槽位不写）。
        sphere_cfg_envs / sphere_cfg_stride: ``robot_spheres`` 的前两维。
        horizon: 多 env 选球体配置时的 ``b // horizon``。
        compute_com: 是否写质心。
        with_jacobian: 是否写雅可比。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    tool_rows = max(n_tool, 1)
    joint_cols = max(n_joints, 1)
    env_rows = max(-(-batch // max(horizon, 1)), 1)
    step_h = max(horizon, 1)
    groups = threads // lanes

    @pl.simt.function(max_threads=threads)
    def body(
        itab,
        ftab,
        joint_vec,
        spheres_cfg,
        env_idx,
        cumul,
        link_pos,
        link_quat,
        out_spheres,
        out_com,
        out_jac,
    ):
        tid = pl.simt.linear_thread_idx()
        first = pl.simt.block_idx().x * groups
        step = pl.simt.grid_dim().x * groups
        # 前 groups 个线程递推运动链，其余线程跳过循环，仍须到达屏障。
        start = first + tid
        if tid >= groups:
            start = batch
        for b in pl.range(start, batch, step):
            # --- 根 link：直接取 fixed_transform[0]，不乘关节变换 ------------------
            for i in pl.range(0, 12):
                cumul[b, 0, i] = ftab[off_fixed + i]

            # --- 沿链递推：local = F_l @ J_l(q)，再左乘父 link 的累积变换 ----------
            for l in pl.range(1, num_links):
                base = off_fixed + l * 12
                c00 = ftab[base]
                c01 = ftab[base + 1]
                c02 = ftab[base + 2]
                c03 = ftab[base + 3]
                c10 = ftab[base + 4]
                c11 = ftab[base + 5]
                c12 = ftab[base + 6]
                c13 = ftab[base + 7]
                c20 = ftab[base + 8]
                c21 = ftab[base + 9]
                c22 = ftab[base + 10]
                c23 = ftab[base + 11]
                jt = itab[off_jtype + l]
                if jt >= JOINT_X_PRISM:
                    angle = (
                        ftab[off_joffset + 2 * l] * joint_vec[b, itab[off_jmap + l]]
                        + ftab[off_joffset + 2 * l + 1]
                    )
                    if jt <= JOINT_Z_PRISM:
                        # 平移：第四列加上 angle 乘以 fixed 的第 jt 列。
                        c03 = c03 + angle * ftab[base + jt]
                        c13 = c13 + angle * ftab[base + 4 + jt]
                        c23 = c23 + angle * ftab[base + 8 + jt]
                    else:
                        sn = pl.simt.sin(angle)
                        cs = pl.simt.cos(angle)
                        if jt == JOINT_X_ROT:
                            n01 = c01 * cs + sn * c02
                            n11 = c11 * cs + sn * c12
                            n21 = c21 * cs + sn * c22
                            c02 = c02 * cs - sn * c01
                            c12 = c12 * cs - sn * c11
                            c22 = c22 * cs - sn * c21
                            c01 = n01
                            c11 = n11
                            c21 = n21
                        elif jt == JOINT_X_ROT + 1:
                            n00 = c00 * cs - sn * c02
                            n10 = c10 * cs - sn * c12
                            n20 = c20 * cs - sn * c22
                            c02 = c02 * cs + sn * c00
                            c12 = c12 * cs + sn * c10
                            c22 = c22 * cs + sn * c20
                            c00 = n00
                            c10 = n10
                            c20 = n20
                        else:
                            n00 = c00 * cs + sn * c01
                            n10 = c10 * cs + sn * c11
                            n20 = c20 * cs + sn * c21
                            c01 = c01 * cs - sn * c00
                            c11 = c11 * cs - sn * c10
                            c21 = c21 * cs - sn * c20
                            c00 = n00
                            c10 = n10
                            c20 = n20
                p = itab[off_parent + l]
                for r in pl.range(0, 3):
                    p0 = cumul[b, p, r * 4]
                    p1 = cumul[b, p, r * 4 + 1]
                    p2 = cumul[b, p, r * 4 + 2]
                    p3 = cumul[b, p, r * 4 + 3]
                    cumul[b, l, r * 4] = (p0 * c00 + p1 * c10) + p2 * c20
                    cumul[b, l, r * 4 + 1] = (p0 * c01 + p1 * c11) + p2 * c21
                    cumul[b, l, r * 4 + 2] = (p0 * c02 + p1 * c12) + p2 * c22
                    cumul[b, l, r * 4 + 3] = ((p0 * c03 + p1 * c13) + p2 * c23) + p3

            # --- 工具位姿（位置 + 四元数 wxyz，归一化且 w >= 0） ------------------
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
                # SIMT 里没有 builtins（``max()`` 不可用），而 ``pl.simt.max`` 要求两侧同
                # dtype、配不上 Python 字面量，所以这个兜底只能写成 if。
                if nn < _TINY:  # noqa: PLR1730
                    nn = _TINY
                scale = 0.5 * pl.simt.rsqrt(nn)
                qw = qw * scale
                qx = qx * scale
                qy = qy * scale
                qz = qz * scale
                inv = pl.simt.rsqrt(((qw * qw + qx * qx) + qy * qy) + qz * qz)
                if qw < 0.0:
                    inv = -inv
                link_quat[b, t, 0] = qw * inv
                link_quat[b, t, 1] = qx * inv
                link_quat[b, t, 2] = qy * inv
                link_quat[b, t, 3] = qz * inv
                link_pos[b, t, 0] = cumul[b, tl, 3]
                link_pos[b, t, 1] = cumul[b, tl, 7]
                link_pos[b, t, 2] = cumul[b, tl, 11]

            # --- 质量加权质心 -----------------------------------------------------
            if compute_com:
                cwx = 0.0
                cwy = 0.0
                cwz = 0.0
                total = 0.0
                for cl in pl.range(0, num_links):
                    mass = ftab[off_mass + 4 * cl + 3]
                    if mass > 0.0:
                        mx = ftab[off_mass + 4 * cl]
                        my = ftab[off_mass + 4 * cl + 1]
                        mz = ftab[off_mass + 4 * cl + 2]
                        px = (
                            (cumul[b, cl, 0] * mx + cumul[b, cl, 1] * my) + cumul[b, cl, 2] * mz
                        ) + cumul[b, cl, 3]
                        py = (
                            (cumul[b, cl, 4] * mx + cumul[b, cl, 5] * my) + cumul[b, cl, 6] * mz
                        ) + cumul[b, cl, 7]
                        pz = (
                            (cumul[b, cl, 8] * mx + cumul[b, cl, 9] * my) + cumul[b, cl, 10] * mz
                        ) + cumul[b, cl, 11]
                        cwx = cwx + mass * px
                        cwy = cwy + mass * py
                        cwz = cwz + mass * pz
                        total = total + mass
                if total > 0.0:
                    out_com[b, 0] = cwx / total
                    out_com[b, 1] = cwy / total
                    out_com[b, 2] = cwz / total
                else:
                    out_com[b, 0] = 0.0
                    out_com[b, 1] = 0.0
                    out_com[b, 2] = 0.0
                out_com[b, 3] = total

            # --- 几何雅可比（世界系，前三行线速度、后三行角速度） ------------------
            if with_jacobian:
                for tt in pl.range(0, n_tool):
                    etl = itab[off_tool + tt]
                    ex = cumul[b, etl, 3]
                    ey = cumul[b, etl, 7]
                    ez = cumul[b, etl, 11]
                    for j in pl.range(0, n_joints):
                        lx = 0.0
                        ly = 0.0
                        lz = 0.0
                        ax = 0.0
                        ay = 0.0
                        az = 0.0
                        row = off_csr_off + tt * n_joints + j
                        for e in pl.range(itab[row], itab[row + 1]):
                            lk = itab[off_csr_data + e]
                            kt = itab[off_jtype + lk]
                            if kt >= JOINT_X_PRISM:
                                sc = ftab[off_joffset + 2 * lk]
                                if kt >= JOINT_X_ROT:
                                    col = kt - JOINT_X_ROT
                                    jwx = sc * cumul[b, lk, col]
                                    jwy = sc * cumul[b, lk, 4 + col]
                                    jwz = sc * cumul[b, lk, 8 + col]
                                    dx = ex - cumul[b, lk, 3]
                                    dy = ey - cumul[b, lk, 7]
                                    dz = ez - cumul[b, lk, 11]
                                    lx = lx + (jwy * dz - jwz * dy)
                                    ly = ly + (jwz * dx - jwx * dz)
                                    lz = lz + (jwx * dy - jwy * dx)
                                    ax = ax + jwx
                                    ay = ay + jwy
                                    az = az + jwz
                                else:
                                    lx = lx + sc * cumul[b, lk, kt]
                                    ly = ly + sc * cumul[b, lk, 4 + kt]
                                    lz = lz + sc * cumul[b, lk, 8 + kt]
                        out_jac[b, tt, 0, j] = lx
                        out_jac[b, tt, 1, j] = ly
                        out_jac[b, tt, 2, j] = lz
                        out_jac[b, tt, 3, j] = ax
                        out_jac[b, tt, 4, j] = ay
                        out_jac[b, tt, 5, j] = az

        if num_spheres > 0:
            # 只在当前 block 内重分配状态，每个球恰好有一个写入者。
            pl.simt.syncthreads()
            lane = tid % lanes
            for b in pl.range(first + tid // lanes, batch, step):
                # --- 碰撞球体（局部系球心变到世界系，半径原样） -----------------------
                env = env_idx[b // step_h]
                for s in pl.range(lane, num_spheres, lanes):
                    sl = itab[off_sphere_link + s]
                    m0 = cumul[b, sl, 0]
                    m1 = cumul[b, sl, 1]
                    m2 = cumul[b, sl, 2]
                    m3 = cumul[b, sl, 3]
                    m4 = cumul[b, sl, 4]
                    m5 = cumul[b, sl, 5]
                    m6 = cumul[b, sl, 6]
                    m7 = cumul[b, sl, 7]
                    m8 = cumul[b, sl, 8]
                    m9 = cumul[b, sl, 9]
                    m10 = cumul[b, sl, 10]
                    m11 = cumul[b, sl, 11]
                    sx = spheres_cfg[env, s, 0]
                    sy = spheres_cfg[env, s, 1]
                    sz = spheres_cfg[env, s, 2]
                    out_spheres[b, s, 0] = ((m0 * sx + m1 * sy) + m2 * sz) + m3
                    out_spheres[b, s, 1] = ((m4 * sx + m5 * sy) + m6 * sz) + m7
                    out_spheres[b, s, 2] = ((m8 * sx + m9 * sy) + m10 * sz) + m11
                    out_spheres[b, s, 3] = spheres_cfg[env, s, 3]

    @pl.jit(
        name=f"curobo_kin_fwd_{_SHA}_t{threads}_b{batch}L{num_links}J{n_joints}"
        f"_{_shape_tag(locals())}"
    )
    def kernel(
        itab: pl.Tensor[[int_len], int32],
        ftab: pl.Tensor[[float_len], fp32],
        joint_vec: pl.Tensor[[batch, joint_cols], fp32],
        spheres_cfg: pl.Tensor[[sphere_cfg_envs, sphere_cfg_stride, 4], fp32],
        env_idx: pl.Tensor[[env_rows], int32],
        cumul: pl.Tensor[[batch, num_links, 12], fp32],
        link_pos: pl.Tensor[[batch, tool_rows, 3], fp32],
        link_quat: pl.Tensor[[batch, tool_rows, 4], fp32],
        out_spheres: pl.Tensor[[batch, sphere_out_stride, 4], fp32],
        out_com: pl.Tensor[[batch, 4], fp32],
        out_jac: pl.Tensor[[batch, tool_rows, 6, joint_cols], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    itab,
                    ftab,
                    joint_vec,
                    spheres_cfg,
                    env_idx,
                    cumul,
                    link_pos,
                    link_quat,
                    out_spheres,
                    out_com,
                    out_jac,
                ),
            )

    return kernel


def _shape_tag(scope):
    """把影响 codegen 的全部闭包常量压成 12 位十六进制，戳进 kernel 名。

    PyPTO 的构建缓存按 kernel 名做 key（DSL 限制 II-12）。形状在 ``@pl.jit`` 的签名里，
    实测换形状结果仍然对（试点的 ``test_other_shapes_match_cpu``），但那条没有独立验证
    "签名进不进缓存 key"；把形状也摁进名字是一次性的保险。

    Args:
        scope: ``_build`` 里的 ``locals()``（只取 int / bool，跳过 DSL 对象）。
    """
    import hashlib

    # 用 ``type(v) in`` 而不是 ``isinstance``：DSL 的 DType 可能是 IntEnum，混进来会让
    # 同一份 kernel 在不同 pypto 版本下得到不同的名字。
    items = sorted(
        (k, v) for k, v in scope.items() if type(v) in (int, bool) and not k.startswith("_")
    )
    return hashlib.sha256(repr(items).encode()).hexdigest()[:12]


#: ``_build`` 的实际源码哈希，戳进 kernel 名里：改了函数体自动等于换了一个 kernel，
#: 缓存不可能复用。⚠️ 它**不覆盖**模块级全局（:data:`THREADS`）和形状，所以那些必须
#: 另外出现在名字里（``t{threads}`` 与 :func:`_shape_tag`）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行，否则 :func:`assert_fresh` 报错。
FORWARD_SOURCE_SHA = "06bc1b564970800c"

pypto.register("kin_forward", _build, FORWARD_SOURCE_SHA)
# 在**导入期**校验一次，不是每次调用：``assert_fresh`` 要 ``inspect.getsource`` + sha256，
# 实测 1.6 ms/次，放进调用路径会把几百 µs 的调用变成 ms 级（试点踩过）。
pypto.assert_fresh("kin_forward")

_make_kernel = lru_cache(maxsize=32)(_build)


# --------------------------------------------------------------------------------------
# 拓扑表打包
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KinTables:
    """打包好的拓扑表（npu 上两块连续张量）与各段的编译期偏移。

    Attributes:
        itab: int32 表，依次是 ``joint_map_type`` / ``joint_map`` / ``link_map`` /
            ``tool_frame_map`` / ``link_sphere_map`` / CSR ``offsets`` / CSR ``data`` /
            子树 CSR ``offsets`` / 子树 CSR ``data``（缺省的段长度为 0）。
        ftab: fp32 表，依次是 ``fixed_transform (12L)`` / ``joint_offset_map (2L)`` /
            ``link_masses_com (4L)``。
        offsets: 段名 -> 元素偏移，全是 Python int，当闭包常量用。
    """

    itab: torch.Tensor
    ftab: torch.Tensor
    offsets: dict


def _ints(tensor):
    """静态下标表搬到 cpu 的 int32 一维视图（打包时做一次，之后靠 ``static_cache`` 复用）。"""
    return tensor.detach().to("cpu", torch.int32).reshape(-1)


def _check_range(values, low, high, name):
    """下标表取值必须落在 ``[low, high)``；kernel 里越界不报错，所以在打包时查。"""
    if values.numel() and (int(values.min()) < low or int(values.max()) >= high):
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: {name} 取值 "
            f"[{int(values.min())}, {int(values.max())}] 超出 [{low}, {high})"
        )


def _subtree_csr(influence_words, num_links):
    """把 ``(L, ceil(L/32))`` 的 int32 子树 bitmask 展开成按 link 升序的 CSR。

    上游（和 Metal 版）在 kernel 里逐字取位；这里改成主机侧一次展开成 CSR：设备侧就只剩
    ``pl.range(off[l], off[l+1])`` 的变长遍历，既省掉每个 link 一次位运算，也让累加顺序
    与 ``torch_ref`` 的 ``einsum``（沿 link 下标升序）完全一致。

    Args:
        influence_words: ``(L, W)`` int32 当 uint32 用，第 ``l`` 行 bit ``k`` 置位表示
            link ``k`` 在 link ``l`` 的子树里（含自身）。
        num_links: ``L``。

    Returns:
        ``(offsets (L+1,) int32, data (K,) int32)``，cpu 张量。
    """
    words = influence_words.detach().to("cpu", torch.int32).reshape(num_links, -1)
    out_links = torch.arange(num_links)
    bits = torch.bitwise_and(
        torch.bitwise_right_shift(words[:, out_links // 32], (out_links % 32)[None]), 1
    )
    counts = bits.sum(1)
    offsets = torch.zeros(num_links + 1, dtype=torch.int32)
    offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
    data = bits.nonzero()[:, 1].to(torch.int32).contiguous()
    return offsets, data


def _pack_tables(
    device,
    num_links,
    n_joints,
    joint_map_type,
    joint_offset_map,
    fixed_transform,
    link_masses_com,
    joint_map=None,
    link_map=None,
    tool_frame_map=None,
    link_sphere_map=None,
    csr=None,
    influence_words=None,
    group_spheres=False,
):
    """把拓扑表打包成 :class:`KinTables`（两块张量 + 编译期段偏移）。

    Args:
        csr: ``(data, offsets, 行数, single_link_special)``；``single_link_special`` 且
            ``data`` 长度恰为行数时按上游 ``SingleLinkPerJoint`` 直接用 ``data[j]``。
        influence_words: 给反向用的子树 bitmask，给了就展开成子树 CSR。

    Raises:
        RuntimeError: 表长度 / 下标范围 / 拓扑序不对。
    """
    jtype = _ints(joint_map_type)
    if jtype.numel() != num_links:
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: joint_map_type 长 {jtype.numel()}，"
            f"与 link 数 {num_links} 不符"
        )
    _check_range(jtype, -1, 6, "joint_map_type")
    movable = jtype >= 0
    empty = torch.zeros(0, dtype=torch.int32)
    jmap = parent = tool = sphere_link = csr_off = csr_data = sub_off = sub_data = empty

    if joint_map is not None:
        jmap = _ints(joint_map)
        if jmap.numel() != num_links:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: joint_map 长 {jmap.numel()}，"
                f"与 link 数 {num_links} 不符"
            )
        _check_range(jmap[movable], 0, n_joints, "joint_map（非固定 link）")
    if link_map is not None:
        parent = _ints(link_map)
        if parent.numel() != num_links:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: link_map 长 {parent.numel()}，"
                f"与 link 数 {num_links} 不符"
            )
        if num_links > 1 and bool((parent[1:] >= torch.arange(1, num_links, dtype=torch.int32)).any()):
            raise RuntimeError("cannrobo.pypto.kinematics: link_map 必须满足 link_map[l] < l")
        _check_range(parent, 0, num_links, "link_map")
    if tool_frame_map is not None:
        tool = _ints(tool_frame_map)
        _check_range(tool, 0, num_links, "tool_frame_map")
    if link_sphere_map is not None:
        sphere_link = _ints(link_sphere_map)
        _check_range(sphere_link, 0, num_links, "link_sphere_map")
    if csr is not None:
        data, offsets, num_rows, single = csr
        csr_data = _ints(data)
        if single and csr_data.numel() == num_rows:
            csr_off = torch.arange(num_rows + 1, dtype=torch.int32)
        else:
            csr_off = _ints(offsets)[: num_rows + 1]
        if csr_off.numel() != num_rows + 1:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: CSR offsets 长 {csr_off.numel()}，需要 {num_rows + 1}"
            )
        if bool((csr_off[1:] < csr_off[:-1]).any()):
            raise RuntimeError("cannrobo.pypto.kinematics: CSR offsets 必须单调不减")
        _check_range(csr_off, 0, csr_data.numel() + 1, "CSR offsets")
        _check_range(csr_data, 0, num_links, "CSR data")
    if influence_words is not None:
        words = influence_words.numel() // max(num_links, 1)
        if words * num_links != influence_words.numel() or words * 32 < num_links:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: joint_link_influence_words 元素数 "
                f"{influence_words.numel()} 与 link 数 {num_links} 不符"
            )
        sub_off, sub_data = _subtree_csr(influence_words, num_links)

    sections = [
        ("jtype", jtype),
        ("jmap", jmap),
        ("parent", parent),
        ("tool", tool),
        ("sphere_link", sphere_link),
        ("csr_off", csr_off),
        ("csr_data", csr_data),
        ("sub_off", sub_off),
        ("sub_data", sub_data),
    ]
    if group_spheres:
        counts = torch.bincount(sphere_link.long(), minlength=num_links)
        starts = torch.cat([torch.zeros(1, dtype=torch.int32), counts.cumsum(0).int()])
        indices = torch.argsort(sphere_link, stable=True).int()
        sections.extend([("sphere_offset", starts), ("sphere_indices", indices)])
    offsets = {}
    cursor = 0
    for name, section in sections:
        offsets[name] = cursor
        cursor += section.numel()
    itab = torch.cat([s for _, s in sections])

    def _floats(tensor, numel, name):
        flat = tensor.detach().to("cpu", torch.float32).reshape(-1)
        if flat.numel() != numel:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: {name} 元素数 {flat.numel()}，需要 {numel}"
            )
        return flat

    fixed = _floats(fixed_transform, num_links * 12, "fixed_transform")
    joffset = _floats(joint_offset_map, num_links * 2, "joint_offset_map")
    mass = _floats(link_masses_com, num_links * 4, "link_masses_com")
    offsets["fixed"] = 0
    offsets["joffset"] = fixed.numel()
    offsets["mass"] = fixed.numel() + joffset.numel()
    ftab = torch.cat([fixed, joffset, mass])
    return KinTables(itab.contiguous().to(device), ftab.contiguous().to(device), offsets)


# --------------------------------------------------------------------------------------
# 张量检查与暂存
# --------------------------------------------------------------------------------------

#: 暂存 / 哑形参 buffer（只增不减）。SIMT 的形参 shape 是编译期常量，所以元素数必须**精确**
#: 匹配，不能像 Metal 版那样复用一块更大的 buffer——按 (名字, 形状, dtype, 设备) 做 key，
#: **缓存的是已经 reshape 好的张量**：每次调用再 ``.view()`` 一次就是一次 aten 派发，
#: 而本算子的 host 侧成本和设备时间同量级（实测拆解见 ``docs/pypto-notes.md`` §8.3）。
_SCRATCH = {}


def _scratch(name, shape, dtype, device, zero=False):
    """取一块形状正好是 ``shape`` 的暂存 buffer。``zero`` 只在首次创建时清零。"""
    key = (name, shape, dtype, str(device))
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = (torch.zeros if zero else torch.empty)(*shape, dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


def _out(tensor, name, numel, shape):
    """输出 buffer：必须是 npu 上 fp32 的连续张量且元素数够，返回按 kernel 声明 shape 的视图。

    元素数正好、形状也正好时**原样返回**（零 aten 派发）；形状不对才 ``view``，
    buffer 比需要的宽才先切片。

    Raises:
        RuntimeError: 设备 / dtype / 连续性 / 元素数不满足。非连续直接报错而不是悄悄拷贝，
            是为了让"调用方传了个奇怪的视图"立刻可见（上游的输出 buffer 都是连续的）。
    """
    if tensor.device.type != "npu":
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: {name} 必须在 npu 上，现在是 {tensor.device}"
        )
    if tensor.dtype != torch.float32:
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: {name} 的 dtype 应为 float32，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.pypto.kinematics: {name} 必须是连续张量")
    total = tensor.numel()
    if total < numel:
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: {name} 只有 {total} 个元素，至少需要 {numel}"
        )
    if total == numel:
        return tensor if tuple(tensor.shape) == shape else tensor.view(*shape)
    return tensor.view(-1)[:numel].view(*shape)


def _in(tensor, name, numel, shape):
    """只读 fp32 输入：必要时 ``detach`` / 转 fp32 / ``contiguous``（稳态下零拷贝）。"""
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return _out(tensor, name, numel, shape)


@lru_cache(maxsize=1)
def block_budget():
    """当前 Stream 能用的 Vector block 数。

    **不硬编码** 28 / 56：950PR 有 28/56 和 32/64 两个只差核数的硅版，从平台描述符读。
    结果缓存——每次调用都要这个值，而 ``get_platform_info()`` 不是零成本。
    """
    from pypto_pro.runtime.platform import get_platform_info

    return int(get_platform_info().vector_core_num)


def _workers(work_items, threads):
    """Host 侧 worker 数：不超过 block 预算，也不超过数据块数。

    grid-stride 循环保证 worker 少于数据块时也覆盖全部工作；超预算的请求会在设备执行前被拒。
    """
    return max(1, min(block_budget(), math.ceil(work_items / threads)))


def _env_rows(batch_size, horizon):
    """``env_query_idx`` 实际要读到的行数：``ceil(batch_size / horizon)``。"""
    return max(-(-batch_size // max(horizon, 1)), 1)


def _env_index(env_query_idx, num_envs, batch_size, horizon, device):
    """给 kernel 的 int32 ``env_query_idx``。

    ``num_envs <= 1`` 时上游一律用第 0 套球体配置，这里返回一块缓存的全零表——比在 kernel
    里按闭包常量分支少一层分支，代价是每线程一次 GM 读。

    Raises:
        RuntimeError: 多 env 时 ``env_query_idx`` 行数不够，或它不在 npu 上。
    """
    rows = _env_rows(batch_size, horizon)
    if num_envs <= 1:
        return _scratch("env_zero", (rows,), torch.int32, device, zero=True)
    if env_query_idx is None or env_query_idx.numel() < rows:
        got = 0 if env_query_idx is None else env_query_idx.numel()
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: env_query_idx 长 {got}，需要至少 {rows}"
        )
    if env_query_idx.device.type != "npu":
        raise RuntimeError(
            f"cannrobo.pypto.kinematics: env_query_idx 必须在 npu 上，"
            f"现在是 {env_query_idx.device}"
        )
    if (
        env_query_idx.dtype == torch.int32
        and env_query_idx.dim() == 1
        and env_query_idx.numel() == rows
        and env_query_idx.is_contiguous()
    ):
        return env_query_idx  # 常见情形：零 aten 派发（host 成本和设备时间同量级）
    flat = env_query_idx.detach().reshape(-1)[:rows]
    if flat.dtype != torch.int32:
        flat = flat.to(torch.int32)
    return flat.contiguous()


# --------------------------------------------------------------------------------------
# 公共入口
# --------------------------------------------------------------------------------------


def kinematics_forward_pypto(
    link_pos,
    link_quat,
    batch_robot_spheres,
    batch_center_of_mass,
    batch_jacobian,
    global_cumul_mat,
    joint_vec,
    fixed_transform,
    robot_spheres,
    link_masses_com,
    joint_map_type,
    joint_map,
    link_map,
    tool_frame_map,
    link_sphere_map,
    tool_joint_links_data,
    tool_joint_links_offsets,
    joint_offset_map,
    env_query_idx,
    num_envs,
    batch_size,
    horizon,
    n_joints,
    num_spheres,
    write_global_cumul=True,
    compute_com=False,
):
    """一次启动算完 FK（+ 球体 / 质心 / 雅可比），原地写调用方的 buffer。

    参数语义与 :func:`cannrobo.backends.torch_ref.kinematics.launch_kinematics_forward_spheres_jacobian`
    完全一致。``batch_robot_spheres`` / ``robot_spheres`` / ``link_sphere_map`` 为 ``None`` 或
    ``num_spheres == 0`` 时球体 buffer 一个字节都不碰；``batch_jacobian`` 为 ``None`` 时不写
    雅可比；``compute_com`` 为 False 时不动质心 buffer；``write_global_cumul=False`` 时累积
    变换落在内部暂存里、不动 ``global_cumul_mat``。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不在 npu 上 / dtype 不对 / 不连续 / 太小。
    """
    if batch_size <= 0:
        return
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.kinematics: PyPTO-Pro 不可用")

    from cannrobo.backends.torch_ref._math import static_cache

    device = joint_vec.device
    num_links = fixed_transform.shape[0]
    n_tool = int(tool_frame_map.shape[0])
    with_spheres = num_spheres > 0 and batch_robot_spheres is not None
    num_spheres = int(num_spheres) if with_spheres else 0
    with_jacobian = batch_jacobian is not None
    compute_com = bool(compute_com)

    sources = [fixed_transform, joint_map_type, joint_map, link_map, tool_frame_map]
    sources.append(joint_offset_map)
    sources.append(link_masses_com)
    if with_spheres:
        sources.append(link_sphere_map)
    if with_jacobian:
        sources += [tool_joint_links_data, tool_joint_links_offsets]
    tables = static_cache(
        f"pypto_kin_fwd:{num_links}:{n_joints}:{num_spheres}:{with_jacobian}",
        tuple(sources),
        lambda: _pack_tables(
            device,
            num_links,
            n_joints,
            joint_map_type,
            joint_offset_map,
            fixed_transform,
            link_masses_com,
            joint_map=joint_map,
            link_map=link_map,
            tool_frame_map=tool_frame_map,
            link_sphere_map=link_sphere_map[:num_spheres] if with_spheres else None,
            csr=(
                (tool_joint_links_data, tool_joint_links_offsets, n_tool * n_joints, False)
                if with_jacobian
                else None
            ),
        ),
    )

    tool_rows = max(n_tool, 1)
    joint_cols = max(n_joints, 1)
    jv = _in(joint_vec, "joint_vec", batch_size * joint_cols, (batch_size, joint_cols))
    if write_global_cumul:
        cumul = _out(
            global_cumul_mat,
            "global_cumul_mat",
            batch_size * num_links * 12,
            (batch_size, num_links, 12),
        )
    else:
        cumul = _scratch("cumul", (batch_size, num_links, 12), torch.float32, device)

    if n_tool:
        pos = _out(link_pos, "link_pos", batch_size * n_tool * 3, (batch_size, n_tool, 3))
        quat = _out(link_quat, "link_quat", batch_size * n_tool * 4, (batch_size, n_tool, 4))
    else:
        pos = _scratch("pos_dummy", (batch_size, 1, 3), torch.float32, device)
        quat = _scratch("quat_dummy", (batch_size, 1, 4), torch.float32, device)

    if with_spheres:
        sphere_out_stride = batch_robot_spheres.numel() // (batch_size * 4)
        cfg_envs = int(robot_spheres.shape[0])
        cfg_stride = int(robot_spheres.shape[-2])
        if sphere_out_stride < num_spheres or cfg_stride < num_spheres:
            raise RuntimeError(
                f"cannrobo.pypto.kinematics: num_spheres={num_spheres} 超过球体 buffer"
                f"（输出 {sphere_out_stride}、配置 {cfg_stride}）"
            )
        spheres_out = _out(
            batch_robot_spheres,
            "batch_robot_spheres",
            batch_size * sphere_out_stride * 4,
            (batch_size, sphere_out_stride, 4),
        )
        cfg = _in(
            robot_spheres, "robot_spheres", cfg_envs * cfg_stride * 4, (cfg_envs, cfg_stride, 4)
        )
    else:
        sphere_out_stride = 1
        cfg_envs = 1
        cfg_stride = 1
        spheres_out = _scratch("sph_dummy", (batch_size, 1, 4), torch.float32, device)
        cfg = _scratch("cfg_dummy", (1, 1, 4), torch.float32, device, zero=True)

    if compute_com:
        com = _out(batch_center_of_mass, "batch_center_of_mass", batch_size * 4, (batch_size, 4))
    else:
        com = _scratch("com_dummy", (batch_size, 4), torch.float32, device)

    if with_jacobian:
        jac = _out(
            batch_jacobian,
            "batch_jacobian",
            batch_size * tool_rows * 6 * joint_cols,
            (batch_size, tool_rows, 6, joint_cols),
        )
    else:
        jac = _scratch(
            "jac_dummy", (batch_size, tool_rows, 6, joint_cols), torch.float32, device
        )

    env_idx = _env_index(
        env_query_idx, num_envs if with_spheres else 1, batch_size, horizon, device
    )

    off = tables.offsets
    lanes = max(1, min(_SPHERE_LANES, num_spheres))
    if THREADS is None:
        groups = cc.fill_threads(batch_size)
        lanes = min(lanes, 256 // groups)
        threads = groups * lanes
    else:
        threads = THREADS
        lanes = math.gcd(threads, lanes)
        groups = threads // lanes
    kernel = _make_kernel(
        threads,
        lanes,
        batch_size,
        num_links,
        n_joints,
        n_tool,
        num_spheres,
        sphere_out_stride,
        cfg_envs,
        cfg_stride,
        max(horizon, 1),
        off["jtype"],
        off["jmap"],
        off["parent"],
        off["tool"],
        off["sphere_link"],
        off["csr_off"],
        off["csr_data"],
        int(tables.itab.numel()),
        off["fixed"],
        off["joffset"],
        off["mass"],
        int(tables.ftab.numel()),
        compute_com,
        with_jacobian,
    )
    kernel[None, _workers(batch_size, groups)](
        tables.itab,
        tables.ftab,
        jv,
        cfg,
        env_idx,
        cumul,
        pos,
        quat,
        spheres_out,
        com,
        jac,
    )
    STATS["kin_forward"] += 1


def link_wrench_backward_pypto(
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
    """link 位姿 / 球体 / 质心的余切回传到关节空间，``grad_out`` 全量覆盖写入。

    参数语义与 :func:`cannrobo.backends.torch_ref.kinematics.launch_kinematics_link_wrench_backward`
    一致（``backward_threads`` 是 CUDA 的启动参数，这里没有）。实现见
    :mod:`cannrobo.pypto.kinematics_wrench`。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    if batch_size <= 0 or n_joints <= 0:
        return
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.kinematics: PyPTO-Pro 不可用")

    from cannrobo.pypto import kinematics_wrench

    kinematics_wrench.launch(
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
        grad_spheres_addend,
    )
    STATS["kin_wrench"] += 1


__all__ = [
    "CALLS",
    "FORWARD_SOURCE_SHA",
    "STATS",
    "THREADS",
    "KinTables",
    "block_budget",
    "kinematics_forward_pypto",
    "link_wrench_backward_pypto",
]
