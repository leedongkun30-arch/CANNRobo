# SPDX-License-Identifier: Apache-2.0
"""场景障碍碰撞（扫掠）里**三角网格**存储的 PyPTO-Pro kernel（仅 npu）。

公共约定见 :mod:`cannrobo.pypto.scene_collision`，网格缓冲布局与数值口径见
:mod:`cannrobo.pypto.scene_collision_mesh`（那里写了"和 Metal 版不同的两处"：并列取舍与
``sqrt``）。扫掠本身的语义与 :mod:`cannrobo.pypto.scene_collision_swept` 相同。
这里只记本模块特有的两条。

## 为什么要做扫掠版（而不是只做离散版）

实测 ``plan_pose_mesh`` 的 ``--breakdown``（A5 卡 4，并入前）：

| 算子 | 调用 | 耗时 | 占比 | aten 派发 |
|---|---:|---:|---:|---:|
| ``SweptSphereObstacleCollision.forward`` | 77 | 659 ms | 36.6% | 132671 |
| ``TorchMesh.query_point``（被上面两项调用） | 472 | 299 ms | 16.6% | 4741 |
| ``SphereObstacleCollision.forward`` | 87 | 191 ms | 10.6% | 21828 |

**扫掠比离散贵 3.4 倍**（它每个障碍最多求 5 次 SDF，每次都是一整趟网格查询），
两项合起来是整个负载 80% 的派发。只做离散版最多拿掉四分之一，所以两个都做。

## 把 5 个采样点压到**一处** SDF（和解析版的"两处"不同）

解析版（``scene_collision_swept.py``）把 SDF 内联了两处：当前点一处、段内采样点一处。
网格 SDF 有三百行（落格 + Ericson + 三轴射线），复制两份会把编译时间和出错面都翻倍，
所以这里把"当前点"也并进采样循环：

```text
for seg in pl.range(0, 3):      # seg 0 = 当前点，seg 1 = 前半段，seg 2 = 后半段
    seg == 0: half = +大数、jump = 0、dir = 0  -> 采样点就是当前点，循环体跑一次就 break
    seg >= 1: 常规的"跳步 + 不超过半段长度"
```

累加顺序因此仍然是解析版那个**单一累加器**：``A``（当前点）→ 每条半段开头再加一次 ``A``
→ 段内采样点依次加。和 Metal 版的 ``A + (A+s₁+s₂) + (A+s₃+s₄)`` 结合方式不同（Metal 是
三项分别求和再相加），这一条在解析版就已经如此、容差内一致，不是网格引入的。

``seg == 0`` 的提前退出写成嵌套的 ``if seg == 0: if s > 0: break``，而不是把采样次数做成
运行时的 ``pl.range`` 上界——后者没必要冒险，``break`` 在 0.2.1 里是验过的（§11.1）。

## 下界剔除

网格走和胶囊 / 圆柱同一条分支：扫掠盒与世界 AABB 的分离轴（上游
``compute_swept_sphere_clearance_lower_bound`` 的非长方体分支），所以这个 kernel 里没有
长方体那条"按当前点扩张"的代码。

⚠️ **本文件不能加 ``from __future__ import annotations``**（会让 ``@pl.jit`` 静默失效）。
"""

# SIMT kernel 源码对这两条 lint 整文件例外（同 scene_collision.py，不是疏忽）：
# - SIM102：嵌套 ``if`` 不能随手合成 ``and``。
# - PLR1730：``max()`` / ``min()`` 在 SIMT 里不可用，钳位只能写成 ``if``。
# ruff: noqa: SIM102, PLR1730

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto import scene_collision as sc

#: 一个 block 的线程数。和离散网格版同形状（访存延迟支配），但每个线程最多求 5 次网格 SDF。
#: 实测（同离散版的口径，µs，每点 3 次取最小；两次独立扫描复现到 0.3% 以内）：
#:
#: | threads | 64 | 128 | **256** | 512 | 1024 |
#: |---|---:|---:|---:|---:|---:|
#: | items=60512（b=32 h=31 n=61） | 5423 | 3223 | **2471** | 3086 | 4813 |
#: | items=1891（b=1 h=31） | 327 | 348 | **341** | 394 | 585 |
#:
#: 256 在两种规模下都是最优或并列最优（小规模三档几乎并列，被启动地板支配），取 **256**；
#: 这和解析扫掠版（``scene_collision_swept.THREADS = 256``）正好同一档，但原因不同：那边是
#: 寄存器/访存都重，这边纯粹是网格遍历的访存延迟。注意 512 在这里已经开始回退（+25%），
#: 比离散网格版（512 仍是最优）更早——每线程 5 次 SDF 的寄存器压力更大。
#: 基准脚本靠改这个模块级变量扫描，所以它必须进 kernel 名。
THREADS = 256

_MODULE = "cannrobo.pypto.scene_collision_swept_mesh"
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
    use_speed_metric,
):
    """造一个扫掠**网格**碰撞 kernel。所有参数都是编译期常量（Python int / bool）。

    参数含义同 :func:`cannrobo.pypto.scene_collision_mesh._build`，另加：

    Args:
        use_speed_metric: 是否在加权之后套用速度度量。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    sdf_eps = sc.SDF_EPS
    tab_stride = sc.MESH_TABLE_STRIDE
    clear_pad = bool(overwrite) and not bool(sum_distance)
    samples = sc.SWEEP_STEPS - 1
    last_step = horizon - 1
    #: ``seg == 0``（当前点）用的"半段长度"：任何 ``jump`` 都比它小，所以循环体一定跑一次。
    big_half = 1.0e30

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
    def act_cost(pen, eta):
        """``apply_collision_activation`` 的代价项。"""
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

    @pl.simt.function
    def sweep_jump(pen, ra):
        """``compute_sweep_jump``：下一个采样点沿半段前进多远。"""
        value = pen
        if pen <= 0.0:
            clearance = -pen
            value = ra
            if clearance < 1000.0:
                value = pl.simt.max(clearance, ra)
        return value

    @pl.simt.function(max_threads=threads)
    def body(
        spheres,
        weight,
        activation,
        speed_dt,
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
            h_idx = state - b_idx * horizon
            env = env_idx[b_idx]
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
            # --- 前后邻居与扫掠盒（compute_swept_sphere_* 的准备部分）--------------
            hp = 0
            if h_idx > 0:
                hp = 1
            hn = 0
            if h_idx < last_step:
                hn = 1
            prev_x = cx
            prev_y = cy
            prev_z = cz
            next_x = cx
            next_y = cy
            next_z = cz
            smin_x = cx
            smin_y = cy
            smin_z = cz
            smax_x = cx
            smax_y = cy
            smax_z = cz
            if hp == 1:
                prow = row - num_spheres
                prev_x = spheres[prow, 0]
                prev_y = spheres[prow, 1]
                prev_z = spheres[prow, 2]
                mx = 0.5 * (cx + prev_x)
                my = 0.5 * (cy + prev_y)
                mz = 0.5 * (cz + prev_z)
                smin_x = pl.simt.min(smin_x, mx)
                smin_y = pl.simt.min(smin_y, my)
                smin_z = pl.simt.min(smin_z, mz)
                smax_x = pl.simt.max(smax_x, mx)
                smax_y = pl.simt.max(smax_y, my)
                smax_z = pl.simt.max(smax_z, mz)
            if hn == 1:
                nrow = row + num_spheres
                next_x = spheres[nrow, 0]
                next_y = spheres[nrow, 1]
                next_z = spheres[nrow, 2]
                mx = 0.5 * (cx + next_x)
                my = 0.5 * (cy + next_y)
                mz = 0.5 * (cz + next_z)
                smin_x = pl.simt.min(smin_x, mx)
                smin_y = pl.simt.min(smin_y, my)
                smin_z = pl.simt.min(smin_z, mz)
                smax_x = pl.simt.max(smax_x, mx)
                smax_y = pl.simt.max(smax_y, my)
                smax_z = pl.simt.max(smax_z, mz)
            smin_x = smin_x - ra
            smin_y = smin_y - ra
            smin_z = smin_z - ra
            smax_x = smax_x + ra
            smax_y = smax_y + ra
            smax_z = smax_z + ra

            tcost = 0.0
            tgx = 0.0
            tgy = 0.0
            tgz = 0.0
            if ok == 1:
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
                                # --- 下界剔除：扫掠盒与世界 AABB 的分离轴 ----------
                                clear = 0.0
                                done = 0
                                lo = world_bounds[flat, 0] - world_bounds[flat, 4]
                                hi = world_bounds[flat, 0] + world_bounds[flat, 4]
                                if smax_x < lo:
                                    clear = lo - smax_x
                                    done = 1
                                elif smin_x > hi:
                                    clear = smin_x - hi
                                    done = 1
                                if done == 0:
                                    lo = world_bounds[flat, 1] - world_bounds[flat, 5]
                                    hi = world_bounds[flat, 1] + world_bounds[flat, 5]
                                    if smax_y < lo:
                                        clear = lo - smax_y
                                        done = 1
                                    elif smin_y > hi:
                                        clear = smin_y - hi
                                        done = 1
                                if done == 0:
                                    lo = world_bounds[flat, 2] - world_bounds[flat, 6]
                                    hi = world_bounds[flat, 2] + world_bounds[flat, 6]
                                    if smax_z < lo:
                                        clear = lo - smax_z
                                    elif smin_z > hi:
                                        clear = smin_z - hi
                                if clear <= 0.0:
                                    qw = inv_pose[flat, 3]
                                    qx = inv_pose[flat, 4]
                                    qy = inv_pose[flat, 5]
                                    qz = inv_pose[flat, 6]
                                    ipx = inv_pose[flat, 0]
                                    ipy = inv_pose[flat, 1]
                                    ipz = inv_pose[flat, 2]
                                    lcx = rot_x(qw, qx, qy, qz, cx, cy, cz) + ipx
                                    lcy = rot_y(qw, qx, qy, qz, cx, cy, cz) + ipy
                                    lcz = rot_z(qw, qx, qy, qz, cx, cy, cz) + ipz
                                    lpx = lcx
                                    lpy = lcy
                                    lpz = lcz
                                    lnx = lcx
                                    lny = lcy
                                    lnz = lcz
                                    if hp == 1:
                                        lpx = rot_x(qw, qx, qy, qz, prev_x, prev_y, prev_z) + ipx
                                        lpy = rot_y(qw, qx, qy, qz, prev_x, prev_y, prev_z) + ipy
                                        lpz = rot_z(qw, qx, qy, qz, prev_x, prev_y, prev_z) + ipz
                                    if hn == 1:
                                        lnx = rot_x(qw, qx, qy, qz, next_x, next_y, next_z) + ipx
                                        lny = rot_y(qw, qx, qy, qz, next_x, next_y, next_z) + ipy
                                        lnz = rot_z(qw, qx, qy, qz, next_x, next_y, next_z) + ipz
                                    # 槽位的网格各分段偏移（整个采样循环共用）
                                    row_o = flat * tab_stride
                                    fp_o = mesh_tab[row_o]
                                    vabc_o = mesh_tab[row_o + 1]
                                    abc_o = mesh_tab[row_o + 2]
                                    lo_o = mesh_tab[row_o + 3]
                                    hi_o = mesh_tab[row_o + 4]
                                    coff_o = mesh_tab[row_o + 5]
                                    cdata_o = mesh_tab[row_o + 6]
                                    roff_o = mesh_tab[row_o + 7]
                                    rdata_o = mesh_tab[row_o + 8]
                                    g_cell = mesh_tab[row_o + 9]
                                    g_ray = mesh_tab[row_o + 10]
                                    n_valid = mesh_tab[row_o + 11]
                                    g_cell_f = pl.simt.cast(mesh_tab[row_o + 9], fp32)
                                    g_ray_max = (
                                        pl.simt.cast(mesh_tab[row_o + 10], fp32) - 1.0
                                    )
                                    max_d = ra
                                    if half_diag[flat] > ra:
                                        max_d = half_diag[flat]
                                    max_sq = max_d * max_d
                                    ccost = 0.0
                                    cgx = 0.0
                                    cgy = 0.0
                                    cgz = 0.0
                                    cur_pen = 0.0
                                    cur_cost = 0.0
                                    cur_gx = 0.0
                                    cur_gy = 0.0
                                    cur_gz = 0.0
                                    # seg 0 = 当前点，seg 1 = 前半段，seg 2 = 后半段
                                    for seg in pl.range(0, 3):
                                        go = 0
                                        half = big_half
                                        jump = 0.0
                                        dirx = 0.0
                                        diry = 0.0
                                        dirz = 0.0
                                        if seg == 0:
                                            go = 1
                                        else:
                                            hseg = hp
                                            tnx = lpx
                                            tny = lpy
                                            tnz = lpz
                                            if seg == 2:
                                                hseg = hn
                                                tnx = lnx
                                                tny = lny
                                                tnz = lnz
                                            if hseg == 1:
                                                ssx = tnx - lcx
                                                ssy = tny - lcy
                                                ssz = tnz - lcz
                                                half = 0.5 * pl.simt.sqrt(
                                                    ssx * ssx + ssy * ssy + ssz * ssz
                                                )
                                                if half > 0.0:
                                                    go = 1
                                                    ccost = ccost + cur_cost
                                                    cgx = cgx + cur_gx
                                                    cgy = cgy + cur_gy
                                                    cgz = cgz + cur_gz
                                                    jump = sweep_jump(cur_pen, ra)
                                                    den = half
                                                    if den < 0.001:
                                                        den = 0.001
                                                    dirx = 0.5 / den * ssx
                                                    diry = 0.5 / den * ssy
                                                    dirz = 0.5 / den * ssz
                                        if go == 1:
                                            for s in pl.range(0, samples):
                                                if jump >= half:
                                                    break
                                                if seg == 0:
                                                    # 当前点只求一次（seg 0 的 half 是大数，
                                                    # 靠这条退出而不是靠运行时循环上界）
                                                    if s > 0:
                                                        break
                                                px = lcx + jump * dirx
                                                py = lcy + jump * diry
                                                pz = lcz + jump * dirz
                                                # === 网格 SDF（唯一一处内联）=======
                                                sv = max_d
                                                sgx = 0.0
                                                sgy = 0.0
                                                sgz = 0.0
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
                                                    rxf = pl.simt.floor(
                                                        (px - mesh_f[fp_o]) * mesh_f[fp_o + 3]
                                                    )
                                                    ryf = pl.simt.floor(
                                                        (py - mesh_f[fp_o + 1])
                                                        * mesh_f[fp_o + 4]
                                                    )
                                                    rzf = pl.simt.floor(
                                                        (pz - mesh_f[fp_o + 2])
                                                        * mesh_f[fp_o + 5]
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
                                                        dx = (
                                                            uu * ax + vv * tbx + ww * tcx
                                                        ) - px
                                                        dy = (
                                                            uu * ay + vv * tby + ww * tcy
                                                        ) - py
                                                        dz = (
                                                            uu * az + vv * tbz + ww * tcz
                                                        ) - pz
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
                                                        votes = 0
                                                        for kz in pl.range(0, 3):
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
                                                                (
                                                                    rpx
                                                                    - mesh_f[
                                                                        fp_o + 12 + 2 * kz
                                                                    ]
                                                                )
                                                                * mesh_f[fp_o + 18 + 2 * kz]
                                                            )
                                                            if cxf < 0.0:
                                                                cxf = 0.0
                                                            if cxf > g_ray_max:
                                                                cxf = g_ray_max
                                                            cyf = pl.simt.floor(
                                                                (
                                                                    rpy
                                                                    - mesh_f[
                                                                        fp_o + 13 + 2 * kz
                                                                    ]
                                                                )
                                                                * mesh_f[fp_o + 19 + 2 * kz]
                                                            )
                                                            if cyf < 0.0:
                                                                cyf = 0.0
                                                            if cyf > g_ray_max:
                                                                cyf = g_ray_max
                                                            rcell = (
                                                                kz * g_ray * g_ray
                                                                + pl.simt.cast(cyf, int32)
                                                                * g_ray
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
                                                                inbox = 0
                                                                if (
                                                                    rpx >= mesh_f[lo3 + kx]
                                                                    and rpx
                                                                    <= mesh_f[hi3 + kx]
                                                                ):
                                                                    inbox = 1
                                                                if (
                                                                    rpy >= mesh_f[lo3 + ky]
                                                                    and rpy
                                                                    <= mesh_f[hi3 + ky]
                                                                ):
                                                                    inbox = inbox + 1
                                                                if rpz <= mesh_f[hi3 + kz]:
                                                                    inbox = inbox + 1
                                                                if inbox == 3:
                                                                    ao = abc_o + 9 * tri2
                                                                    a_x = (
                                                                        mesh_f[ao + kx] - rpx
                                                                    )
                                                                    a_y = (
                                                                        mesh_f[ao + ky] - rpy
                                                                    )
                                                                    b_x = (
                                                                        mesh_f[ao + 3 + kx]
                                                                        - rpx
                                                                    )
                                                                    b_y = (
                                                                        mesh_f[ao + 3 + ky]
                                                                        - rpy
                                                                    )
                                                                    c_x = (
                                                                        mesh_f[ao + 6 + kx]
                                                                        - rpx
                                                                    )
                                                                    c_y = (
                                                                        mesh_f[ao + 6 + ky]
                                                                        - rpy
                                                                    )
                                                                    uw = (
                                                                        c_x * b_y - c_y * b_x
                                                                    )
                                                                    vw = (
                                                                        a_x * c_y - a_y * c_x
                                                                    )
                                                                    ww2 = (
                                                                        b_x * a_y - b_y * a_x
                                                                    )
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
                                                                        a_z = (
                                                                            mesh_f[ao + kz]
                                                                            - rpz
                                                                        )
                                                                        b_z = (
                                                                            mesh_f[
                                                                                ao + 3 + kz
                                                                            ]
                                                                            - rpz
                                                                        )
                                                                        c_z = (
                                                                            mesh_f[
                                                                                ao + 6 + kz
                                                                            ]
                                                                            - rpz
                                                                        )
                                                                        tt = (
                                                                            (
                                                                                uw * a_z
                                                                                + vw * b_z
                                                                            )
                                                                            + ww2 * c_z
                                                                        ) / det
                                                                        if tt >= 0.0:
                                                                            if found == 0:
                                                                                best_tt = tt
                                                                                found = 1
                                                                                back = 0
                                                                                if (
                                                                                    det
                                                                                    < 0.0
                                                                                ):
                                                                                    back = 1
                                                                            elif tt < best_tt:
                                                                                best_tt = tt
                                                                                back = 0
                                                                                if (
                                                                                    det
                                                                                    < 0.0
                                                                                ):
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
                                                # --- 激活并累加（单一累加器）-------
                                                pen = ra - sv
                                                pcost = act_cost(pen, eta)
                                                pscale = act_scale(pen, eta)
                                                pgx = pscale * sgx
                                                pgy = pscale * sgy
                                                pgz = pscale * sgz
                                                ccost = ccost + pcost
                                                cgx = cgx + pgx
                                                cgy = cgy + pgy
                                                cgz = cgz + pgz
                                                if seg == 0:
                                                    cur_pen = pen
                                                    cur_cost = pcost
                                                    cur_gx = pgx
                                                    cur_gy = pgy
                                                    cur_gz = pgz
                                                jump = jump + sweep_jump(pen, ra)
                                    if ccost > 0.0:
                                        tcost = tcost + ccost
                                        cjx = -qx
                                        cjy = -qy
                                        cjz = -qz
                                        tgx = tgx + rot_x(qw, cjx, cjy, cjz, cgx, cgy, cgz)
                                        tgy = tgy + rot_y(qw, cjx, cjy, cjz, cgx, cgy, cgz)
                                        tgz = tgz + rot_z(qw, cjx, cjy, cjz, cgx, cgy, cgz)
            wcost = w * tcost
            wgx = w * tgx
            wgy = w * tgy
            wgz = w * tgz
            # --- apply_speed_metric_to_contribution ------------------------------
            if use_speed_metric:
                if tcost > 0.0:
                    if hp == 1:
                        if hn == 1:
                            if wcost > 0.0:
                                prow = row - num_spheres
                                nrow = row + num_spheres
                                dt = speed_dt[0]
                                if dt < 1.0e-6:
                                    dt = 1.0e-6
                                inv_dt = 0.5 / dt
                                vx = inv_dt * (spheres[nrow, 0] - spheres[prow, 0])
                                vy = inv_dt * (spheres[nrow, 1] - spheres[prow, 1])
                                vz = inv_dt * (spheres[nrow, 2] - spheres[prow, 2])
                                speed = pl.simt.sqrt(vx * vx + vy * vy + vz * vz)
                                if speed >= 1.0e-3:
                                    inv_dt2 = 1.0 / (dt * dt)
                                    ax2 = inv_dt2 * (
                                        spheres[prow, 0] + spheres[nrow, 0] - 2.0 * cx
                                    )
                                    ay2 = inv_dt2 * (
                                        spheres[prow, 1] + spheres[nrow, 1] - 2.0 * cy
                                    )
                                    az2 = inv_dt2 * (
                                        spheres[prow, 2] + spheres[nrow, 2] - 2.0 * cz
                                    )
                                    nvx = vx / speed
                                    nvy = vy / speed
                                    nvz = vz / speed
                                    sp2 = speed * speed
                                    kvx = ax2 / sp2
                                    kvy = ay2 / sp2
                                    kvz = az2 / sp2
                                    dg = nvx * wgx + nvy * wgy + nvz * wgz
                                    ogx = wgx - dg * nvx
                                    ogy = wgy - dg * nvy
                                    ogz = wgz - dg * nvz
                                    dk = nvx * kvx + nvy * kvy + nvz * kvz
                                    okx = kvx - dk * nvx
                                    oky = kvy - dk * nvy
                                    okz = kvz - dk * nvz
                                    wgx = speed * (ogx - wcost * okx)
                                    wgy = speed * (ogy - wcost * oky)
                                    wgz = speed * (ogz - wcost * okz)
                                    wcost = speed * wcost
            if radius < 0.0:
                wcost = 0.0
                wgx = 0.0
                wgy = 0.0
                wgz = 0.0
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

    @pl.jit(name=f"curobo_scene_swept_mesh_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        spheres: pl.Tensor[[num_rows, 4], fp32],
        weight: pl.Tensor[[1], fp32],
        activation: pl.Tensor[[1], fp32],
        speed_dt: pl.Tensor[[1], fp32],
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
                    speed_dt,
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


#: ``_build`` 的实际源码哈希，戳进 kernel 名里。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
MESH_SWEPT_SOURCE_SHA = "536ed841aae12e4e"

pypto.register("scene_swept_mesh_collision", _build, MESH_SWEPT_SOURCE_SHA)
pypto.assert_fresh("scene_swept_mesh_collision")

_make_kernel = lru_cache(maxsize=16)(_build)


def launch(
    spheres,
    w,
    eta,
    dt,
    env_idx,
    mask,
    mask_rows,
    distance,
    gradient,
    obs,
    shape,
    overwrite,
    sum_distance,
    use_speed_metric,
):
    """启动一次扫掠网格碰撞 kernel。

    Args:
        spheres, w, eta, env_idx, mask, mask_rows, distance, gradient:
            :func:`cannrobo.pypto.scene_collision.common_args` 的返回值。
        dt: ``speed_dt``（``use_speed_metric`` 为假时是占位，kernel 不读）。
        obs: 网格存储的 ``_ObstacleSet``（必须有启用的网格槽位）。
        shape: ``(num_rows, num_spheres, horizon, batch)``。
        overwrite: 是否覆盖写缓冲（第一种存储）。
        sum_distance: 代价是否按状态求和。
        use_speed_metric: 是否套用速度度量。
    """
    num_rows, n, h, b = shape
    (
        enable,
        count,
        layers,
        inv_pose,
        bounds,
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
        bool(use_speed_metric),
    )
    kernel[None, cc.workers(num_rows, THREADS)](
        spheres,
        w,
        eta,
        dt,
        env_idx,
        mask,
        enable,
        count,
        layers,
        inv_pose,
        bounds,
        half_diag,
        mesh_f,
        mesh_i,
        mesh_tab,
        distance,
        gradient,
    )
    sc.STATS["swept_sphere_collision_mesh"] += 1


__all__ = ["MESH_SWEPT_SOURCE_SHA", "THREADS", "launch"]
