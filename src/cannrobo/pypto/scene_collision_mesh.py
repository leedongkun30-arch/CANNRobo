# SPDX-License-Identifier: Apache-2.0
"""场景障碍碰撞（离散）里**三角网格**存储的 PyPTO-Pro kernel（仅 npu）。

公共约定、分派判据与写缓冲规则见 :mod:`cannrobo.pypto.scene_collision` 的模块 docstring；
扫掠版在 :mod:`cannrobo.pypto.scene_collision_swept_mesh`。这里只记网格特有的部分。
设计稿是 :mod:`cannrobo.metal.scene_collision` 的 ``#ifdef CANNROBO_MESH`` 分支
（``sdf_mesh``），算法则**一比一照抄** :mod:`cannrobo.pypto.mesh` 的查询 kernel
（落格 → Ericson 最近点 → 三轴 Woop 射线投票），所以同一台机器上两条路径的取舍完全一致。

## 为什么单独一个 kernel 而不是给解析版加一个 ``kind``

框架 lint 规则 PL02：一个入口文件只许一个 ``@pl.jit``。而且 ``kind`` 的死分支**仍然会被解析**
（见 scene_collision 的 "参数列的静态下标要按 stride 夹住"），把网格那三百行塞进解析版会让
长方体 / 胶囊 / 圆柱的编译一起变慢、形参也要跟着多带 5 个。所以网格是独立模块、独立二进制，
解析几何体那三种一个字节都没动。

## 缓冲布局

一种网格存储里所有网格的扁平缓冲拼成一条 fp32（``mesh_f``）+ 一条 int32（``mesh_i``），
外加每槽位 16 个 int32 的偏移表 ``mesh_tab``。拼装在 :mod:`cannrobo.mesh_pack`
（纯 torch、设备无关，**和 Metal 侧共用同一份**），每一列的含义见那个模块的 docstring。

⚠️ ``mesh_tab`` 的形参声明里 **16 是写死的字面量**（``pl.Tensor[[num_flat * 16], int32]``），
而 kernel 体里用的是闭包常量 ``tab_stride = sc.MESH_TABLE_STRIDE``。真要改这个 stride，
两处都得改（而且它是缓冲格式的一部分，Metal 侧也要跟着改）。

与 Metal 版的**一处差别**：半对角线 ``half_diag`` 不从偏移表第 12 列按位取回，而是另收一条
fp32 的 ``half_diag``（上游 ``_ObstacleSet`` 本来就有这张表，直接喂）。原因是 SIMT 里
"int32 读出来再按位重解释成 fp32"没有验过，而多一个形参是零成本的
（``pl.simt.cast`` 是**数值**转换，不是位重解释，不能拿来代替）。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：和解析版完全相同——一个 SIMT 线程一个 ``(状态, 球)``，障碍循环在 kernel 内，
每个线程只写自己那一行，零原子、零 UB。网格查询的那两层 CSR 循环套在障碍循环里面，
所以一个线程最深四层（grid-stride / 障碍 / 候选三角形 / 射线候选）。

**符号只在命中时才投票**：Metal 的 ``sdf_mesh`` 在"包围盒就够远"或"最近距离 ≥ max_distance"
时直接返回 ``(max_distance, 0, 0, 0)``，根本不算符号；torch 版对所有"可能有结果"的点都投票
但只在有结果时用。两者等价，这里按 Metal 那条写（省掉三轴射线遍历）。

**``max_distance = max(half_diag, radius + eta)``**，无结果时 SDF 取 ``max_distance``、梯度 0；
有结果时 ``sdf = dist · sign``、梯度 ``-(cl - pt) / dist``（``dist <= 1e-6`` 时 0）——
与上游 ``data_mesh.compute_local_sdf_with_grad`` / ``mesh_sdf_with_grad`` 逐式对应。
``dist`` 按 ``cl - pt`` **重算**（而不是 ``sqrt(best_sq)``），和 Metal / torch 版同一口径。

**AABB 下界剔除**：障碍循环里，在层位掩码之后、坐标变换之前，先用球的查询盒
``[c - ra, c + ra]``（``ra = radius + eta``）和该槽位的世界 AABB 做分离轴测试，分离就整个
槽位跳过。三件事值得写清楚：

1. **这是等价变换，不是近似。** 一个槽位对输出的贡献整块挂在 ``if pen > 0.0``（即
   ``sv < ra``）下面，而 ``tcost`` / ``tg*`` 都是累加。分离轴成立 ⇒ 球心到 AABB 内任何点
   的距离 > ra ⇒ 到网格（在自己 AABB 里）的距离 > ra ⇒ ``pen <= 0`` ⇒ 贡献恒为 0。
   所以剔除掉的槽位**逐位**不影响 ``distance`` / ``gradient``。穿透（``sv < 0``）也不漏：
   球心在 AABB 外 ra 以上，就不可能在网格内部。
2. **语义有上游背书。** 上游只给扫掠路径写了
   ``data_mesh.compute_swept_sphere_clearance_lower_bound``，离散路径没有同名函数——
   但那个函数在"没有前一位置、也没有后一位置"时，``sweep_min/max_world`` 就是
   ``current_world ∓ radius_vector``，正是这里的球查询盒；而
   ``wp_sweep_collision_kernel`` 在 ``h_idx == 0`` 上就是这么调它的，命中就
   ``continue`` 整个槽位。所以这不是我们自创的启发式，是上游同族 kernel 的退化特例。
   本仓库扫掠版（:mod:`cannrobo.pypto.scene_collision_swept_mesh`）已经照抄了它。
3. **外部提供的网格会自动不剔除。** 上游把 ``world_bounds[..., 4:7]`` 初始化成
   ``torch.inf``，禁用槽位时也写回 ``inf``（``data_mesh.py``）。于是 ``lo = -inf``、
   ``hi = +inf``，两个比较都不成立、``near`` 保持 1 —— 和上游 docstring 说的
   "unbounded bounds therefore return zero here, which safely disables broad-phase
   rejection" 是同一个行为，而且**不需要特判**。球心是 NaN 时两个比较也都不成立
   （同上游 ``> 0.0`` 对 NaN 为假），一样落到不剔除。

关掉它可以设 ``CANNROBO_PYPTO_MESH_CULL=0``（只为 A/B 与排查，默认开）。开关是编译期
常量、进 kernel 名，所以两条路径各自一个二进制，不存在"开关在热路径上判一次"的开销。

**数值上与 Metal 版不同的两处**（都是昇腾侧拿不到的东西，不是疏忽）：

1. **并列时取面序号最小**这条判据在 npu 上**不成立**。CCE 无条件把 ``a * b + c`` 收缩成 fma，
   这个 DSL 写不出"不收缩"的乘加（``docs/pypto-notes.md`` §10.2 / §12.3），所以两个等距候选的
   ``dist²`` 不再逐位相等，谁更小取决于舍入。Metal 侧是靠整库 ``fp contract(off)`` 才逐位
   复现上游的。**这条差异不是本模块引入的**：``pypto/mesh.py`` 的查询 kernel 早就是这样，
   而昇腾上的网格 SDF 一直走它（``TorchMesh.query_point`` 在 npu 上分派到 PyPTO），
   所以并入前后"选哪个面"的行为相同，容差判据也沿用那边的结论。
2. ``pl.simt.sqrt`` 偏小 1 ulp（§12.1）。这里**没有**做 fma 残差修正：``dist`` 只经
   ``sdf = dist · sign`` → ``pen = ra - sdf`` → 二次 / 线性激活，没有抵消放大的环节
   （相对误差 1e-7 量级），而 ``pypto/mesh.py`` 的 ``distance`` 输出也是裸 ``pl.simt.sqrt``——
   在这里加修正反而会让两条路径不一致。实测误差见 notes。

**没有 ``continue``**（0.2.1 里没验过）：循环体用 ``if <条件>:`` 整块包起来。Ericson 的七级
分支改写成"先无条件算完 ``d1..d6 / va / vb / vc``，再按 ``if/elif`` 选"——这些量没有副作用也
没有除法，逐位相同，而除法只在被选中的分支里求值。两条都和 ``pypto/mesh.py`` 一致。

**轴置换不查表**：``pypto/mesh.py`` 为三轴射线循环带了一张 ``axperm``，因为它要
``points[i, kx]`` 这种"GM 里按运行时轴号取分量"。这里的局部点在寄存器里，所以改成在 ``kz``
上做 ``if/elif`` 直接选分量（``kz=0 → (py, pz, px)``，与 ``kx=(kz+1)%3`` 等价），
顺带省掉一个形参和一张表。

**⚠️ 无符号 index**：``pl.range`` 的下标是无符号的，和它做减法会回绕（§9.1）。本 kernel 里所有
下标运算只有加法与乘法（``fp_o + 6``、``vabc_o + 9 * tri``、``roff_o + rcell``），
"还没有候选"用 ``have == 0`` 而不是 ``best_sq < 0``，和 ``pypto/mesh.py`` 同一处置。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。别的工具链上必须重新验证。

⚠️ **本文件不能加 ``from __future__ import annotations``**（会让 ``@pl.jit`` 静默失效）。
"""

# SIMT kernel 源码对这两条 lint 整文件例外（同 scene_collision.py，不是疏忽）：
# - SIM102：嵌套 ``if`` 不能随手合成 ``and``（闭包常量折叠 + "外层成立才读内层张量"的短路语义）。
# - PLR1730：``max()`` / ``min()`` 在 SIMT 里不可用，钳位只能写成 ``if``。
# ruff: noqa: SIM102, PLR1730

import os
from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto import scene_collision as sc

#: 一个 block 的线程数。工作单元与解析离散版相同（``items = b·h·n``），但每个线程要串行遍历
#: 几十个候选三角形、全是标量 GM 访存，和 :mod:`cannrobo.pypto.mesh` 的查询 kernel 同形状
#: ——受**访存延迟**支配，所以"每核多塞线程"比"多用几个核"值钱。
#:
#: 实测（A5 卡 4，``plan_pose_mesh`` 的那个场景：长方体 + icosphere + torus，只量**本 kernel**
#: 的启动，µs，每点 3 次取最小；两次独立扫描逐项复现到 0.3% 以内）：
#:
#: | threads | 64 | 128 | **256** | 512 | 1024 |
#: |---|---:|---:|---:|---:|---:|
#: | items=60512（b=32 h=31 n=61，trajopt 规模） | 5203 | 3121 | **1942** | 1882 | 2925 |
#: | items=1891（b=1 h=31，MPC 规模） | 616 | 589 | **625** | 773 | 1631 |
#:
#: 64 → 256 是 2.7×（正是"访存延迟支配 -> 宽 block"那条规律，比 :mod:`cannrobo.pypto.mesh`
#: 的查询 kernel 的最优点 128 还要宽一档，因为这里每个线程还要串行跑完一整圈障碍）；
#: 1024 处回退，和别的 kernel 在 1024/2048 的回退同源（寄存器压力）。
#: 取 **256**：大规模下只比最优的 512 慢 3%，小规模下只比最优的 128 慢 6%，而 512 在小规模下
#: 差 31%——两头都不是最差。基准脚本靠改这个模块级变量扫描，所以它必须进 kernel 名
#: （源码哈希覆盖不到模块级全局）。
THREADS = 256

#: AABB 下界剔除的开关（默认开）。设 ``CANNROBO_PYPTO_MESH_CULL=0`` 关掉，只为 A/B
#: 与排查用——剔除是等价变换（见模块 docstring），关掉只会更慢，不会更准。
#: 它是**编译期常量**、进 kernel 名，所以两条路径各自一个二进制。
#: 和 :data:`THREADS` 一样是模块级全局，源码哈希覆盖不到，必须自己进名字。
CULL = os.getenv("CANNROBO_PYPTO_MESH_CULL", "1") != "0"

_INF = float("inf")


def _build(
    threads,
    num_rows,
    num_spheres,
    horizon,
    batch,
    max_n,
    num_envs,
    num_flat,
    mask_rows,
    num_f,
    num_i,
    overwrite,
    sum_distance,
    cull,
):
    """造一个离散**网格**碰撞 kernel。所有参数都是编译期常量（Python int / bool）。

    参数含义同 :func:`cannrobo.pypto.scene_collision._build`，只是没有 ``kind`` / ``stride``
    （本 kernel 固定是网格），另加：

    Args:
        num_f: 拼接后 fp32 几何缓冲的元素数。
        num_i: 拼接后 int32 几何缓冲的元素数。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    sdf_eps = sc.SDF_EPS
    tab_stride = sc.MESH_TABLE_STRIDE
    clear_pad = bool(overwrite) and not bool(sum_distance)

    @pl.simt.function
    def rot_x(qw, qx, qy, qz, vx, vy, vz):
        """``wp.quat_rotate(q, v)`` 的 x 分量（``warp/native/quat.h`` 的展开式）。"""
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
    def act_cost(pen, eta):
        """``apply_collision_activation`` 的代价项（``eta`` 内二次、外线性，穿透 <= 0 时 0）。"""
        value = 0.0
        if pen > 0.0:
            if pen > eta:
                value = pen - 0.5 * eta
            else:
                value = 0.5 * pen * pen / eta
        return value

    @pl.simt.function
    def act_scale(pen, eta):
        """``apply_collision_activation`` 的梯度比例。"""
        value = 0.0
        if pen > 0.0:
            if pen > eta:
                value = 1.0
            else:
                value = pen / eta
        return value

    @pl.simt.function(max_threads=threads)
    def body(
        spheres,
        weight,
        activation,
        env_idx,
        mask,
        enable,
        count,
        layers,
        inv_pose,
        world_bounds,
        half_diag,
        mesh_f,
        mesh_i,
        mesh_tab,
        distance,
        gradient,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        eta = activation[0]
        w = weight[0]
        for row in pl.range(start, num_rows, step):
            state = row // num_spheres
            lane = row - state * num_spheres
            b_idx = state // horizon
            env = env_idx[b_idx]
            # env 越界（含层位掩码行越界）的状态输出 inf 代价、零梯度，与上游一致。
            ok = 0
            if env >= 0:
                if env < num_envs:
                    ok = 1
            if mask_rows > 1:
                if ok == 1:
                    if env >= mask_rows:
                        ok = 0
            cx = spheres[row, 0]
            cy = spheres[row, 1]
            cz = spheres[row, 2]
            radius = spheres[row, 3]
            ra = radius + eta
            tcost = 0.0
            tgx = 0.0
            tgy = 0.0
            tgz = 0.0
            if ok == 1:
                if radius >= 0.0:
                    if mask_rows > 1:
                        sph_mask = mask[env, lane]
                    else:
                        sph_mask = mask[0, lane]
                    n_env = count[env]
                    for j in pl.range(0, max_n):
                        if j < n_env:
                            flat = env * max_n + j
                            if pl.simt.cast(enable[flat], int32) == 1:
                                if (layers[flat] & sph_mask) != 0:
                                    # --- 下界剔除：球的查询盒与世界 AABB 的分离轴 -----
                                    # 上游 compute_swept_sphere_clearance_lower_bound 在
                                    # "没有前后位置"时的特例（扫掠盒收成一点、再各向
                                    # 外扩 ra），扫掠 kernel 的 h_idx == 0 就走这一支。
                                    near = 1
                                    if cull:
                                        lo = world_bounds[flat, 0] - world_bounds[flat, 4]
                                        hi = world_bounds[flat, 0] + world_bounds[flat, 4]
                                        if cx + ra < lo:
                                            near = 0
                                        if cx - ra > hi:
                                            near = 0
                                        if near == 1:
                                            lo = world_bounds[flat, 1] - world_bounds[flat, 5]
                                            hi = world_bounds[flat, 1] + world_bounds[flat, 5]
                                            if cy + ra < lo:
                                                near = 0
                                            if cy - ra > hi:
                                                near = 0
                                        if near == 1:
                                            lo = world_bounds[flat, 2] - world_bounds[flat, 6]
                                            hi = world_bounds[flat, 2] + world_bounds[flat, 6]
                                            if cz + ra < lo:
                                                near = 0
                                            if cz - ra > hi:
                                                near = 0
                                    if near == 1:
                                        qw = inv_pose[flat, 3]
                                        qx = inv_pose[flat, 4]
                                        qy = inv_pose[flat, 5]
                                        qz = inv_pose[flat, 6]
                                        # wp.transform_point(inv_t, world)
                                        px = rot_x(qw, qx, qy, qz, cx, cy, cz) + inv_pose[flat, 0]
                                        py = rot_y(qw, qx, qy, qz, cx, cy, cz) + inv_pose[flat, 1]
                                        pz = rot_z(qw, qx, qy, qz, cx, cy, cz) + inv_pose[flat, 2]
                                        # === 网格 SDF（data_mesh.compute_local_sdf_with_grad）===
                                        row_o = flat * tab_stride
                                        fp_o = mesh_tab[row_o]
                                        n_valid = mesh_tab[row_o + 11]
                                        max_d = ra
                                        if half_diag[flat] > ra:
                                            max_d = half_diag[flat]
                                        max_sq = max_d * max_d
                                        sv = max_d
                                        sgx = 0.0
                                        sgy = 0.0
                                        sgz = 0.0
                                        # 点到有效三角形包围盒的距离（两项里最多一项非零）
                                        bx = 0.0
                                        if px < mesh_f[fp_o + 6]:
                                            bx = mesh_f[fp_o + 6] - px
                                        elif px > mesh_f[fp_o + 9]:
                                            bx = px - mesh_f[fp_o + 9]
                                        by = 0.0
                                        if py < mesh_f[fp_o + 7]:
                                            by = mesh_f[fp_o + 7] - py
                                        elif py > mesh_f[fp_o + 10]:
                                            by = py - mesh_f[fp_o + 10]
                                        bz = 0.0
                                        if pz < mesh_f[fp_o + 8]:
                                            bz = mesh_f[fp_o + 8] - pz
                                        elif pz > mesh_f[fp_o + 11]:
                                            bz = pz - mesh_f[fp_o + 11]
                                        maybe = 0
                                        if bx * bx + by * by + bz * bz < max_sq:
                                            maybe = 1
                                        if n_valid == 0:
                                            maybe = 0
                                        if maybe == 1:
                                            vabc_o = mesh_tab[row_o + 1]
                                            coff_o = mesh_tab[row_o + 5]
                                            cdata_o = mesh_tab[row_o + 6]
                                            g_cell = mesh_tab[row_o + 9]
                                            g_cell_f = pl.simt.cast(mesh_tab[row_o + 9], fp32)
                                            # --- 落格：格内取该格的候选 CSR，格外退回全量 ----
                                            rxf = pl.simt.floor(
                                                (px - mesh_f[fp_o]) * mesh_f[fp_o + 3]
                                            )
                                            ryf = pl.simt.floor(
                                                (py - mesh_f[fp_o + 1]) * mesh_f[fp_o + 4]
                                            )
                                            rzf = pl.simt.floor(
                                                (pz - mesh_f[fp_o + 2]) * mesh_f[fp_o + 5]
                                            )
                                            inside = 0
                                            if rxf >= 0.0 and rxf < g_cell_f:
                                                inside = 1
                                            if ryf >= 0.0 and ryf < g_cell_f:
                                                inside = inside + 1
                                            if rzf >= 0.0 and rzf < g_cell_f:
                                                inside = inside + 1
                                            lo_k = 0
                                            hi_k = n_valid
                                            use_csr = 0
                                            if inside == 3:
                                                cell = (
                                                    pl.simt.cast(rxf, int32) * g_cell
                                                    + pl.simt.cast(ryf, int32)
                                                ) * g_cell + pl.simt.cast(rzf, int32)
                                                lo_k = mesh_i[coff_o + cell]
                                                hi_k = mesh_i[coff_o + cell + 1]
                                                use_csr = 1
                                            # --- 最近点：Ericson，严格小于 + 候选按序号升序 ---
                                            have = 0
                                            best_sq = 0.0
                                            best_o = 0
                                            best_u = 0.0
                                            best_v = 0.0
                                            best_w = 0.0
                                            for k in pl.range(lo_k, hi_k):
                                                tri = k
                                                if use_csr != 0:
                                                    tri = mesh_i[cdata_o + k]
                                                vo = vabc_o + 9 * tri
                                                ax = mesh_f[vo]
                                                ay = mesh_f[vo + 1]
                                                az = mesh_f[vo + 2]
                                                tbx = mesh_f[vo + 3]
                                                tby = mesh_f[vo + 4]
                                                tbz = mesh_f[vo + 5]
                                                tcx = mesh_f[vo + 6]
                                                tcy = mesh_f[vo + 7]
                                                tcz = mesh_f[vo + 8]
                                                abx = tbx - ax
                                                aby = tby - ay
                                                abz = tbz - az
                                                acx = tcx - ax
                                                acy = tcy - ay
                                                acz = tcz - az
                                                apx = px - ax
                                                apy = py - ay
                                                apz = pz - az
                                                d1 = abx * apx + aby * apy + abz * apz
                                                d2 = acx * apx + acy * apy + acz * apz
                                                bpx = px - tbx
                                                bpy = py - tby
                                                bpz = pz - tbz
                                                d3 = abx * bpx + aby * bpy + abz * bpz
                                                d4 = acx * bpx + acy * bpy + acz * bpz
                                                cpx = px - tcx
                                                cpy = py - tcy
                                                cpz = pz - tcz
                                                d5 = abx * cpx + aby * cpy + abz * cpz
                                                d6 = acx * cpx + acy * cpy + acz * cpz
                                                vc = d1 * d4 - d3 * d2
                                                vb = d5 * d2 - d1 * d6
                                                va = d3 * d6 - d5 * d4
                                                e43 = d4 - d3
                                                e56 = d5 - d6
                                                c1 = 0
                                                if d1 <= 0.0 and d2 <= 0.0:
                                                    c1 = 1
                                                c2 = 0
                                                if d3 >= 0.0 and d4 <= d3:
                                                    c2 = 1
                                                c3 = 0
                                                if vc <= 0.0 and d1 >= 0.0:
                                                    c3 = 1
                                                if d3 > 0.0:
                                                    c3 = 0
                                                c4 = 0
                                                if d6 >= 0.0 and d5 <= d6:
                                                    c4 = 1
                                                c5 = 0
                                                if vb <= 0.0 and d2 >= 0.0:
                                                    c5 = 1
                                                if d6 > 0.0:
                                                    c5 = 0
                                                c6 = 0
                                                if va <= 0.0 and e43 >= 0.0:
                                                    c6 = 1
                                                if e56 < 0.0:
                                                    c6 = 0
                                                if c1 == 1:
                                                    vv = 0.0
                                                    ww = 0.0
                                                elif c2 == 1:
                                                    vv = 1.0
                                                    ww = 0.0
                                                elif c3 == 1:
                                                    vv = d1 / (d1 - d3)
                                                    ww = 0.0
                                                elif c4 == 1:
                                                    vv = 0.0
                                                    ww = 1.0
                                                elif c5 == 1:
                                                    vv = 0.0
                                                    ww = d2 / (d2 - d6)
                                                elif c6 == 1:
                                                    ww = e43 / (e43 + e56)
                                                    vv = 1.0 - ww
                                                else:
                                                    denom = 1.0 / (va + vb + vc)
                                                    vv = vb * denom
                                                    ww = vc * denom
                                                uu = 1.0 - vv - ww
                                                dx = (uu * ax + vv * tbx + ww * tcx) - px
                                                dy = (uu * ay + vv * tby + ww * tcy) - py
                                                dz = (uu * az + vv * tbz + ww * tcz) - pz
                                                sq = dx * dx + dy * dy + dz * dz
                                                if have == 0 or sq < best_sq:
                                                    have = 1
                                                    best_sq = sq
                                                    best_o = vo
                                                    best_u = uu
                                                    best_v = vv
                                                    best_w = ww
                                            if have == 1 and best_sq < max_sq:
                                                clx = (
                                                    best_u * mesh_f[best_o]
                                                    + best_v * mesh_f[best_o + 3]
                                                    + best_w * mesh_f[best_o + 6]
                                                )
                                                cly = (
                                                    best_u * mesh_f[best_o + 1]
                                                    + best_v * mesh_f[best_o + 4]
                                                    + best_w * mesh_f[best_o + 7]
                                                )
                                                clz = (
                                                    best_u * mesh_f[best_o + 2]
                                                    + best_v * mesh_f[best_o + 5]
                                                    + best_w * mesh_f[best_o + 8]
                                                )
                                                ddx = clx - px
                                                ddy = cly - py
                                                ddz = clz - pz
                                                dist = pl.simt.sqrt(
                                                    ddx * ddx + ddy * ddy + ddz * ddz
                                                )
                                                # --- 符号：三轴射线 Woop 测试的多数投票 -----
                                                abc_o = mesh_tab[row_o + 2]
                                                lo_o = mesh_tab[row_o + 3]
                                                hi_o = mesh_tab[row_o + 4]
                                                roff_o = mesh_tab[row_o + 7]
                                                rdata_o = mesh_tab[row_o + 8]
                                                g_ray = mesh_tab[row_o + 10]
                                                g_ray_max = (
                                                    pl.simt.cast(mesh_tab[row_o + 10], fp32) - 1.0
                                                )
                                                votes = 0
                                                for kz in pl.range(0, 3):
                                                    # kx = (kz+1)%3、ky = (kz+2)%3；局部点在寄存器
                                                    # 里，所以按 kz 直接选分量（不查置换表）
                                                    kx = 1
                                                    ky = 2
                                                    rpx = py
                                                    rpy = pz
                                                    rpz = px
                                                    if kz == 1:
                                                        kx = 2
                                                        ky = 0
                                                        rpx = pz
                                                        rpy = px
                                                        rpz = py
                                                    elif kz == 2:
                                                        kx = 0
                                                        ky = 1
                                                        rpx = px
                                                        rpy = py
                                                        rpz = pz
                                                    cxf = pl.simt.floor(
                                                        (rpx - mesh_f[fp_o + 12 + 2 * kz])
                                                        * mesh_f[fp_o + 18 + 2 * kz]
                                                    )
                                                    if cxf < 0.0:
                                                        cxf = 0.0
                                                    if cxf > g_ray_max:
                                                        cxf = g_ray_max
                                                    cyf = pl.simt.floor(
                                                        (rpy - mesh_f[fp_o + 13 + 2 * kz])
                                                        * mesh_f[fp_o + 19 + 2 * kz]
                                                    )
                                                    if cyf < 0.0:
                                                        cyf = 0.0
                                                    if cyf > g_ray_max:
                                                        cyf = g_ray_max
                                                    rcell = (
                                                        kz * g_ray * g_ray
                                                        + pl.simt.cast(cyf, int32) * g_ray
                                                        + pl.simt.cast(cxf, int32)
                                                    )
                                                    found = 0
                                                    best_tt = 0.0
                                                    back = 0
                                                    for e in pl.range(
                                                        mesh_i[roff_o + rcell],
                                                        mesh_i[roff_o + rcell + 1],
                                                    ):
                                                        tri2 = mesh_i[rdata_o + e]
                                                        lo3 = lo_o + 3 * tri2
                                                        hi3 = hi_o + 3 * tri2
                                                        # 投影 AABB 预筛（命中的三角形一定含该点）
                                                        inbox = 0
                                                        if (
                                                            rpx >= mesh_f[lo3 + kx]
                                                            and rpx <= mesh_f[hi3 + kx]
                                                        ):
                                                            inbox = 1
                                                        if (
                                                            rpy >= mesh_f[lo3 + ky]
                                                            and rpy <= mesh_f[hi3 + ky]
                                                        ):
                                                            inbox = inbox + 1
                                                        if rpz <= mesh_f[hi3 + kz]:
                                                            inbox = inbox + 1
                                                        if inbox == 3:
                                                            ao = abc_o + 9 * tri2
                                                            a_x = mesh_f[ao + kx] - rpx
                                                            a_y = mesh_f[ao + ky] - rpy
                                                            b_x = mesh_f[ao + 3 + kx] - rpx
                                                            b_y = mesh_f[ao + 3 + ky] - rpy
                                                            c_x = mesh_f[ao + 6 + kx] - rpx
                                                            c_y = mesh_f[ao + 6 + ky] - rpy
                                                            uw = c_x * b_y - c_y * b_x
                                                            vw = a_x * c_y - a_y * c_x
                                                            ww2 = b_x * a_y - b_y * a_x
                                                            det = (uw + vw) + ww2
                                                            neg = 0
                                                            if uw < 0.0 or vw < 0.0:
                                                                neg = 1
                                                            if ww2 < 0.0:
                                                                neg = 1
                                                            pos = 0
                                                            if uw > 0.0 or vw > 0.0:
                                                                pos = 1
                                                            if ww2 > 0.0:
                                                                pos = 1
                                                            okf = 1
                                                            if neg == 1 and pos == 1:
                                                                okf = 0
                                                            if det == 0.0:
                                                                okf = 0
                                                            if okf == 1:
                                                                a_z = mesh_f[ao + kz] - rpz
                                                                b_z = mesh_f[ao + 3 + kz] - rpz
                                                                c_z = mesh_f[ao + 6 + kz] - rpz
                                                                tt = (
                                                                    (uw * a_z + vw * b_z)
                                                                    + ww2 * c_z
                                                                ) / det
                                                                if tt >= 0.0:
                                                                    if found == 0:
                                                                        best_tt = tt
                                                                        found = 1
                                                                        back = 0
                                                                        if det < 0.0:
                                                                            back = 1
                                                                    elif tt < best_tt:
                                                                        best_tt = tt
                                                                        back = 0
                                                                        if det < 0.0:
                                                                            back = 1
                                                    if found == 1 and back == 1:
                                                        votes = votes + 1
                                                sv = dist
                                                if votes >= 2:
                                                    sv = -dist
                                                if dist > sdf_eps:
                                                    sgx = -ddx / dist
                                                    sgy = -ddy / dist
                                                    sgz = -ddz / dist
                                        # --- 激活并把梯度旋回世界系 ---------------------
                                        pen = ra - sv
                                        if pen > 0.0:
                                            scale = act_scale(pen, eta)
                                            gx = scale * sgx
                                            gy = scale * sgy
                                            gz = scale * sgz
                                            tcost = tcost + act_cost(pen, eta)
                                            # quat_rotate(quat_inverse(q), g)；共轭先落局部变量
                                            cjx = -qx
                                            cjy = -qy
                                            cjz = -qz
                                            tgx = tgx + rot_x(qw, cjx, cjy, cjz, gx, gy, gz)
                                            tgy = tgy + rot_y(qw, cjx, cjy, cjz, gx, gy, gz)
                                            tgz = tgz + rot_z(qw, cjx, cjy, cjz, gx, gy, gz)
            wcost = w * tcost
            wgx = w * tgx
            wgy = w * tgy
            wgz = w * tgz
            if ok == 0:
                wcost = _INF
                wgx = 0.0
                wgy = 0.0
                wgz = 0.0
            # --- 写缓冲（上游 overwrite_output 规则）-----------------------------
            if sum_distance:
                gradient[row, 3] = wcost
            elif overwrite:
                distance[row] = wcost
            else:
                if wcost > 0.0:
                    distance[row] = distance[row] + wcost
            if overwrite:
                gradient[row, 0] = wgx
                gradient[row, 1] = wgy
                gradient[row, 2] = wgz
                if clear_pad:
                    gradient[row, 3] = 0.0
            else:
                if wcost > 0.0:
                    gradient[row, 0] = gradient[row, 0] + wgx
                    gradient[row, 1] = gradient[row, 1] + wgy
                    gradient[row, 2] = gradient[row, 2] + wgz

    @pl.jit(name=f"curobo_scene_mesh_{_SHA}_t{threads}_c{int(cull)}_{cc.shape_tag(locals())}")
    def kernel(
        spheres: pl.Tensor[[num_rows, 4], fp32],
        weight: pl.Tensor[[1], fp32],
        activation: pl.Tensor[[1], fp32],
        env_idx: pl.Tensor[[batch], int32],
        mask: pl.Tensor[[mask_rows, num_spheres], int32],
        enable: pl.Tensor[[num_flat], uint8],
        count: pl.Tensor[[num_envs], int32],
        layers: pl.Tensor[[num_flat], int32],
        inv_pose: pl.Tensor[[num_flat, 8], fp32],
        world_bounds: pl.Tensor[[num_flat, 8], fp32],
        half_diag: pl.Tensor[[num_flat], fp32],
        mesh_f: pl.Tensor[[num_f], fp32],
        mesh_i: pl.Tensor[[num_i], int32],
        mesh_tab: pl.Tensor[[num_flat * 16], int32],
        distance: pl.Tensor[[num_rows], fp32],
        gradient: pl.Tensor[[num_rows, 4], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    spheres,
                    weight,
                    activation,
                    env_idx,
                    mask,
                    enable,
                    count,
                    layers,
                    inv_pose,
                    world_bounds,
                    half_diag,
                    mesh_f,
                    mesh_i,
                    mesh_tab,
                    distance,
                    gradient,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里：改了函数体自动等于换了一个 kernel。
#: ⚠️ 它**不覆盖**模块级全局（:data:`THREADS`）和形状，所以那些另外出现在名字里。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行，否则 :func:`assert_fresh` 报错。
MESH_SPHERE_SOURCE_SHA = "121397a206a8d7ce"

pypto.register("scene_sphere_mesh_collision", _build, MESH_SPHERE_SOURCE_SHA)
# 在**导入期**校验一次，不是每次调用（``assert_fresh`` 实测 1.6 ms/次）。
pypto.assert_fresh("scene_sphere_mesh_collision")

_make_kernel = lru_cache(maxsize=16)(_build)


def launch(
    spheres,
    w,
    eta,
    env_idx,
    mask,
    mask_rows,
    distance,
    gradient,
    obs,
    shape,
    overwrite,
    sum_distance,
):
    """启动一次离散网格碰撞 kernel。

    Args:
        spheres, w, eta, env_idx, mask, mask_rows, distance, gradient:
            :func:`cannrobo.pypto.scene_collision.common_args` 的返回值。
        obs: 网格存储的 ``_ObstacleSet``（必须有启用的网格槽位）。
        shape: ``(num_rows, num_spheres, horizon, batch)``。
        overwrite: 是否覆盖写缓冲（第一种存储）。
        sum_distance: 代价是否按状态求和。
    """
    num_rows, n, h, b = shape
    (
        enable,
        count,
        layers,
        inv_pose,
        world_bounds,
        half_diag,
        mesh_f,
        mesh_i,
        mesh_tab,
        max_n,
        num_envs,
        num_flat,
    ) = sc.mesh_args(obs)
    kernel = _make_kernel(
        THREADS,
        num_rows,
        n,
        h,
        b,
        max_n,
        num_envs,
        num_flat,
        mask_rows,
        int(mesh_f.numel()),
        int(mesh_i.numel()),
        bool(overwrite),
        bool(sum_distance),
        bool(CULL),
    )
    kernel[None, cc.workers(num_rows, THREADS)](
        spheres,
        w,
        eta,
        env_idx,
        mask,
        enable,
        count,
        layers,
        inv_pose,
        world_bounds,
        half_diag,
        mesh_f,
        mesh_i,
        mesh_tab,
        distance,
        gradient,
    )
    sc.STATS["sphere_collision_mesh"] += 1


__all__ = ["MESH_SPHERE_SOURCE_SHA", "THREADS", "launch"]
