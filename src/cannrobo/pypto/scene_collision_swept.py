# SPDX-License-Identifier: Apache-2.0
"""场景障碍碰撞（扫掠，含速度度量）的 PyPTO-Pro kernel（仅 npu）。

设计稿是 :mod:`cannrobo.metal.scene_collision` 的 ``swept_sphere_collision``，公共约定、
分派判据与写缓冲规则见 :mod:`cannrobo.pypto.scene_collision` 的模块 docstring。这里只记
扫掠特有的部分。

**工作单元**：一个线程一个 ``(状态, 球)``，也就是一个扫掠段的中心。线程读自己前后一步的
球心（``row ∓ num_spheres``），对每个参与的障碍：先用世界 AABB 下界剔除，再在"当前点 +
前/后两条半段上最多各 ``SWEEP_STEPS - 1 = 2`` 个采样点"上求 SDF 并累加激活代价与梯度，
最后把局部梯度旋回世界系。可选速度度量（中心差分速度、曲率投影）在加权之后、
写缓冲之前。只写自己那一行，没有原子操作。

**两处 SDF 内联**：helper 只能返回一个标量（实测），所以 SDF 按 ``kind`` 的闭包分支内联。
把"前半段 / 后半段"做成一层 ``pl.range(0, 2)`` 的运行时循环（邻居点用运行时 ``if seg == 1``
选），把 5 个采样点压到 **2 处**代码：当前点 1 处、段内采样点 1 处。
``break`` 在 ``pl.range`` 里实测可用（``docs/pypto-notes.md`` §3 没有这条），段内提前退出
就直接写 ``break``，和 Metal / Warp 的控制流一一对应。

**三角网格槽位在 :mod:`cannrobo.pypto.scene_collision_swept_mesh`**（独立 kernel，PL02）。
本模块的 :func:`launch` 按 :func:`cannrobo.pypto.scene_collision.storage_kind` 把网格存储
转给它，解析几何体的二进制没动。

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
# ruff: noqa: SIM102, PLR1730

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc
from cannrobo.pypto import scene_collision as sc

#: 一个 block 的线程数。工作单元与离散版相同（``items = b·h·n``），但本 kernel 每个障碍
#: 最多求 5 次 SDF，寄存器与 GM 访存都重得多，所以 block 宽度在这里**是**有收益的
#: （离散版基本持平）。实测（µs，mean，3 次取最小；``items`` 见下）：
#:
#: | threads | 64 | 128 | 256 | 512 | 1024 |
#: |---|---:|---:|---:|---:|---:|
#: | items=515840 | 1321 | 650 | 354 | **312** | 494 |
#: | items=2015 | 191 | 184 | 186 | 208 | 282 |
#:
#: 大规模下 ``workers`` 恒为 56，所以加宽 block 纯粹是给每核多塞线程来隐藏 GM 访存延迟
#: （1024 处因寄存器压力回退，和自碰撞算子在 2048 处的回退同源）；``items`` 只有 2015 时
#: 整个调用被启动地板支配，宽度几乎无关。取 **256**：在 ``items ≥ 14336``（含 franka
#: trajopt 的 32×31×65）时仍是满 56 个核，大规模下只比最优的 512 慢 13%，小规模下又不比
#: 最优的 128 慢多少——两头都不是最差。详见 ``docs/pypto-notes.md`` §11.3。
#: 基准脚本靠改这个模块级变量扫描，所以它必须进 kernel 名（源码哈希覆盖不到模块级全局）。
THREADS = 256

_MODULE = "cannrobo.pypto.scene_collision_swept"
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
    kind,
    stride,
    overwrite,
    sum_distance,
    use_speed_metric,
):
    """造一个扫掠碰撞 kernel。所有参数都是编译期常量（Python int / bool）。

    参数含义同 :func:`cannrobo.pypto.scene_collision._build`，另加：

    Args:
        use_speed_metric: 是否在加权之后套用速度度量。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    sdf_eps = sc.SDF_EPS
    # 用闭包 Python bool 而不是 ``kind == 常量``：``if <闭包 bool>`` 是实测最确定会被折叠的形式。
    is_cuboid = kind == sc.KIND_CUBOID
    is_capsule = kind == sc.KIND_CAPSULE
    is_cylinder = kind == sc.KIND_CYLINDER
    clear_pad = bool(overwrite) and not bool(sum_distance)
    samples = sc.SWEEP_STEPS - 1
    last_step = horizon - 1
    #: ``kind`` 的死分支也会被解析，参数列号按真实 stride 夹住（见 scene_collision 的 docstring）。
    col = [min(k, stride - 1) for k in range(8)]
    c0, c1, c2, c3, c4, c5, c6, c7 = col
    loop_n = max_n if kind != sc.KIND_EMPTY else 0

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
        params,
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
            # --- 前后邻居、扫掠盒与 reach（compute_swept_sphere_* 的准备部分）--------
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
            reach = 0.0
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
                dx = pl.simt.abs(prev_x - cx)
                dy = pl.simt.abs(prev_y - cy)
                dz = pl.simt.abs(prev_z - cz)
                reach = 0.5 * pl.simt.max(dx, pl.simt.max(dy, dz))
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
                dx = pl.simt.abs(next_x - cx)
                dy = pl.simt.abs(next_y - cy)
                dz = pl.simt.abs(next_z - cz)
                reach = pl.simt.max(reach, 0.5 * pl.simt.max(dx, pl.simt.max(dy, dz)))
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
                for j in pl.range(0, loop_n):
                    if j < n_env:
                        flat = env * max_n + j
                        if pl.simt.cast(enable[flat], int32) == 1:
                            if (layers[flat] & sph_mask) != 0:
                                # --- compute_swept_sphere_clearance_lower_bound -----
                                clear = 0.0
                                zz = 0.0
                                if is_cuboid:
                                    qr = ra + reach
                                    d0 = (
                                        pl.simt.abs(cx - world_bounds[flat, 0])
                                        - world_bounds[flat, 4]
                                        - qr
                                    )
                                    d1 = (
                                        pl.simt.abs(cy - world_bounds[flat, 1])
                                        - world_bounds[flat, 5]
                                        - qr
                                    )
                                    d2 = (
                                        pl.simt.abs(cz - world_bounds[flat, 2])
                                        - world_bounds[flat, 6]
                                        - qr
                                    )
                                    clear = pl.simt.max(
                                        pl.simt.max(d0, d1), pl.simt.max(d2, zz)
                                    )
                                else:
                                    # 扫掠盒与世界 AABB 的分离轴，按 x、y、z 顺序取第一个命中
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
                                        lpx = (
                                            rot_x(qw, qx, qy, qz, prev_x, prev_y, prev_z) + ipx
                                        )
                                        lpy = (
                                            rot_y(qw, qx, qy, qz, prev_x, prev_y, prev_z) + ipy
                                        )
                                        lpz = (
                                            rot_z(qw, qx, qy, qz, prev_x, prev_y, prev_z) + ipz
                                        )
                                    if hn == 1:
                                        lnx = (
                                            rot_x(qw, qx, qy, qz, next_x, next_y, next_z) + ipx
                                        )
                                        lny = (
                                            rot_y(qw, qx, qy, qz, next_x, next_y, next_z) + ipy
                                        )
                                        lnz = (
                                            rot_z(qw, qx, qy, qz, next_x, next_y, next_z) + ipz
                                        )
                                    # === SDF 内联处 1：当前点 ======================
                                    sv = 0.0
                                    sgx = 0.0
                                    sgy = 0.0
                                    sgz = 0.0
                                    if is_cuboid:
                                        ex = pl.simt.abs(lcx) - params[flat, c0] * 0.5
                                        ey = pl.simt.abs(lcy) - params[flat, c1] * 0.5
                                        ez = pl.simt.abs(lcz) - params[flat, c2] * 0.5
                                        ox = pl.simt.max(ex, zz)
                                        oy = pl.simt.max(ey, zz)
                                        oz = pl.simt.max(ez, zz)
                                        outside = pl.simt.sqrt(ox * ox + oy * oy + oz * oz)
                                        mq = pl.simt.max(ex, pl.simt.max(ey, ez))
                                        sv = outside + pl.simt.min(mq, zz)
                                        if outside > sdf_eps:
                                            inv = -1.0 / outside
                                            sgx = ox * inv
                                            sgy = oy * inv
                                            sgz = oz * inv
                                            if lcx < 0.0:
                                                sgx = -sgx
                                            if lcy < 0.0:
                                                sgy = -sgy
                                            if lcz < 0.0:
                                                sgz = -sgz
                                        elif pl.simt.abs(ex - mq) < sdf_eps:
                                            sgx = -1.0
                                            if lcx < 0.0:
                                                sgx = 1.0
                                        elif pl.simt.abs(ey - mq) < sdf_eps:
                                            sgy = -1.0
                                            if lcy < 0.0:
                                                sgy = 1.0
                                        else:
                                            sgz = -1.0
                                            if lcz < 0.0:
                                                sgz = 1.0
                                    elif is_capsule:
                                        pax = lcx - params[flat, c0]
                                        pay = lcy - params[flat, c1]
                                        paz = lcz - params[flat, c2]
                                        axx = params[flat, c3]
                                        axy = params[flat, c4]
                                        axz = params[flat, c5]
                                        seg_len = params[flat, c6]
                                        t = 0.0
                                        if seg_len > sdf_eps:
                                            t = pax * axx + pay * axy + paz * axz
                                            if t < 0.0:
                                                t = 0.0
                                            elif t > seg_len:
                                                t = seg_len
                                        dx = pax - t * axx
                                        dy = pay - t * axy
                                        dz = paz - t * axz
                                        dl = pl.simt.sqrt(dx * dx + dy * dy + dz * dz)
                                        sv = dl - params[flat, c7]
                                        sgx = -1.0
                                        if dl > sdf_eps:
                                            inv = -1.0 / dl
                                            sgx = dx * inv
                                            sgy = dy * inv
                                            sgz = dz * inv
                                        elif seg_len > sdf_eps:
                                            refx = 1.0
                                            refy = 0.0
                                            if pl.simt.abs(axx) > pl.simt.abs(axy):
                                                refx = 0.0
                                                refy = 1.0
                                            nx = -axz * refy
                                            ny = axz * refx
                                            nz = axx * refy - axy * refx
                                            nl = pl.simt.sqrt(nx * nx + ny * ny + nz * nz)
                                            if nl > sdf_eps:
                                                sgx = -nx / nl
                                                sgy = -ny / nl
                                                sgz = -nz / nl
                                    elif is_cylinder:
                                        radial = pl.simt.sqrt(lcx * lcx + lcy * lcy)
                                        rd = radial - params[flat, c0]
                                        ad = pl.simt.abs(lcz) - 0.5 * params[flat, c1]
                                        ox = pl.simt.max(rd, zz)
                                        oz = pl.simt.max(ad, zz)
                                        outside = pl.simt.sqrt(ox * ox + oz * oz)
                                        sv = outside + pl.simt.min(pl.simt.max(rd, ad), zz)
                                        if outside > sdf_eps:
                                            if ox > 0.0:
                                                if radial > sdf_eps:
                                                    scale = -ox / (outside * radial)
                                                    sgx = scale * lcx
                                                    sgy = scale * lcy
                                            if oz > 0.0:
                                                sgz = -oz / outside
                                                if lcz < 0.0:
                                                    sgz = -sgz
                                        elif rd >= ad:
                                            if radial > sdf_eps:
                                                sgx = -lcx / radial
                                                sgy = -lcy / radial
                                            else:
                                                sgx = -1.0
                                        else:
                                            sgz = -1.0
                                            if lcz < 0.0:
                                                sgz = 1.0
                                    cur_pen = ra - sv
                                    cur_cost = act_cost(cur_pen, eta)
                                    cur_scale = act_scale(cur_pen, eta)
                                    cur_gx = cur_scale * sgx
                                    cur_gy = cur_scale * sgy
                                    cur_gz = cur_scale * sgz
                                    ccost = cur_cost
                                    cgx = cur_gx
                                    cgy = cur_gy
                                    cgz = cur_gz
                                    # --- 两条半段（seg=0 前、seg=1 后）------------
                                    for seg in pl.range(0, 2):
                                        hseg = hp
                                        tnx = lpx
                                        tny = lpy
                                        tnz = lpz
                                        if seg == 1:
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
                                                for _s in pl.range(0, samples):
                                                    if jump >= half:
                                                        break
                                                    ptx = lcx + jump * dirx
                                                    pty = lcy + jump * diry
                                                    ptz = lcz + jump * dirz
                                                    # === SDF 内联处 2：段内采样点 ===
                                                    sv2 = 0.0
                                                    g2x = 0.0
                                                    g2y = 0.0
                                                    g2z = 0.0
                                                    if is_cuboid:
                                                        ex = (
                                                            pl.simt.abs(ptx)
                                                            - params[flat, c0] * 0.5
                                                        )
                                                        ey = (
                                                            pl.simt.abs(pty)
                                                            - params[flat, c1] * 0.5
                                                        )
                                                        ez = (
                                                            pl.simt.abs(ptz)
                                                            - params[flat, c2] * 0.5
                                                        )
                                                        ox = pl.simt.max(ex, zz)
                                                        oy = pl.simt.max(ey, zz)
                                                        oz = pl.simt.max(ez, zz)
                                                        outside = pl.simt.sqrt(
                                                            ox * ox + oy * oy + oz * oz
                                                        )
                                                        mq = pl.simt.max(
                                                            ex, pl.simt.max(ey, ez)
                                                        )
                                                        sv2 = outside + pl.simt.min(mq, zz)
                                                        if outside > sdf_eps:
                                                            inv = -1.0 / outside
                                                            g2x = ox * inv
                                                            g2y = oy * inv
                                                            g2z = oz * inv
                                                            if ptx < 0.0:
                                                                g2x = -g2x
                                                            if pty < 0.0:
                                                                g2y = -g2y
                                                            if ptz < 0.0:
                                                                g2z = -g2z
                                                        elif pl.simt.abs(ex - mq) < sdf_eps:
                                                            g2x = -1.0
                                                            if ptx < 0.0:
                                                                g2x = 1.0
                                                        elif pl.simt.abs(ey - mq) < sdf_eps:
                                                            g2y = -1.0
                                                            if pty < 0.0:
                                                                g2y = 1.0
                                                        else:
                                                            g2z = -1.0
                                                            if ptz < 0.0:
                                                                g2z = 1.0
                                                    elif is_capsule:
                                                        pax = ptx - params[flat, c0]
                                                        pay = pty - params[flat, c1]
                                                        paz = ptz - params[flat, c2]
                                                        axx = params[flat, c3]
                                                        axy = params[flat, c4]
                                                        axz = params[flat, c5]
                                                        seg_len = params[flat, c6]
                                                        t = 0.0
                                                        if seg_len > sdf_eps:
                                                            t = (
                                                                pax * axx
                                                                + pay * axy
                                                                + paz * axz
                                                            )
                                                            if t < 0.0:
                                                                t = 0.0
                                                            elif t > seg_len:
                                                                t = seg_len
                                                        dx = pax - t * axx
                                                        dy = pay - t * axy
                                                        dz = paz - t * axz
                                                        dl = pl.simt.sqrt(
                                                            dx * dx + dy * dy + dz * dz
                                                        )
                                                        sv2 = dl - params[flat, c7]
                                                        g2x = -1.0
                                                        if dl > sdf_eps:
                                                            inv = -1.0 / dl
                                                            g2x = dx * inv
                                                            g2y = dy * inv
                                                            g2z = dz * inv
                                                        elif seg_len > sdf_eps:
                                                            refx = 1.0
                                                            refy = 0.0
                                                            if pl.simt.abs(
                                                                axx
                                                            ) > pl.simt.abs(axy):
                                                                refx = 0.0
                                                                refy = 1.0
                                                            nx = -axz * refy
                                                            ny = axz * refx
                                                            nz = axx * refy - axy * refx
                                                            nl = pl.simt.sqrt(
                                                                nx * nx + ny * ny + nz * nz
                                                            )
                                                            if nl > sdf_eps:
                                                                g2x = -nx / nl
                                                                g2y = -ny / nl
                                                                g2z = -nz / nl
                                                    elif is_cylinder:
                                                        radial = pl.simt.sqrt(
                                                            ptx * ptx + pty * pty
                                                        )
                                                        rd = radial - params[flat, c0]
                                                        ad = (
                                                            pl.simt.abs(ptz)
                                                            - 0.5 * params[flat, c1]
                                                        )
                                                        ox = pl.simt.max(rd, zz)
                                                        oz = pl.simt.max(ad, zz)
                                                        outside = pl.simt.sqrt(
                                                            ox * ox + oz * oz
                                                        )
                                                        sv2 = outside + pl.simt.min(
                                                            pl.simt.max(rd, ad), zz
                                                        )
                                                        if outside > sdf_eps:
                                                            if ox > 0.0:
                                                                if radial > sdf_eps:
                                                                    scale = -ox / (
                                                                        outside * radial
                                                                    )
                                                                    g2x = scale * ptx
                                                                    g2y = scale * pty
                                                            if oz > 0.0:
                                                                g2z = -oz / outside
                                                                if ptz < 0.0:
                                                                    g2z = -g2z
                                                        elif rd >= ad:
                                                            if radial > sdf_eps:
                                                                g2x = -ptx / radial
                                                                g2y = -pty / radial
                                                            else:
                                                                g2x = -1.0
                                                        else:
                                                            g2z = -1.0
                                                            if ptz < 0.0:
                                                                g2z = 1.0
                                                    pen2 = ra - sv2
                                                    scale2 = act_scale(pen2, eta)
                                                    ccost = ccost + act_cost(pen2, eta)
                                                    cgx = cgx + scale2 * g2x
                                                    cgy = cgy + scale2 * g2y
                                                    cgz = cgz + scale2 * g2z
                                                    jump = jump + sweep_jump(pen2, ra)
                                    if ccost > 0.0:
                                        tcost = tcost + ccost
                                        # 共轭先落到局部变量，不给 helper 传表达式实参。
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
                                    ax = inv_dt2 * (
                                        spheres[prow, 0] + spheres[nrow, 0] - 2.0 * cx
                                    )
                                    ay = inv_dt2 * (
                                        spheres[prow, 1] + spheres[nrow, 1] - 2.0 * cy
                                    )
                                    az = inv_dt2 * (
                                        spheres[prow, 2] + spheres[nrow, 2] - 2.0 * cz
                                    )
                                    nvx = vx / speed
                                    nvy = vy / speed
                                    nvz = vz / speed
                                    sp2 = speed * speed
                                    kvx = ax / sp2
                                    kvy = ay / sp2
                                    kvz = az / sp2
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

    @pl.jit(name=f"curobo_scene_swept_{_SHA}_t{threads}_k{kind}_{cc.shape_tag(locals())}")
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
        params: pl.Tensor[[num_flat, stride], fp32],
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
                    params,
                    distance,
                    gradient,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
SWEPT_SOURCE_SHA = "6df55770831e6b1d"

pypto.register("scene_swept_collision", _build, SWEPT_SOURCE_SHA)
pypto.assert_fresh("scene_swept_collision")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(
    query_spheres,
    buffer,
    storages,
    weight,
    activation_distance,
    speed_dt,
    enable_speed_metric,
    env_query_idx,
    use_multi_env,
    sum_distance,
    sphere_collision_mask,
):
    """扫掠碰撞：每种障碍存储启动一次 kernel，就地写 ``buffer``。

    参数与 :func:`cannrobo.warp_ref.scene_collision.swept_sphere_collision_forward` 相同。

    Raises:
        RuntimeError: 张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    from cannrobo.pypto import scene_collision_sum, scene_collision_swept_mesh

    b, h, n, _ = query_spheres.shape
    num_states = b * h
    num_rows = num_states * n
    spheres, w, eta, env_idx, mask, mask_rows, distance, gradient = sc.common_args(
        query_spheres,
        buffer,
        weight,
        activation_distance,
        env_query_idx,
        use_multi_env,
        sphere_collision_mask,
    )
    if enable_speed_metric:
        dt = cc.as_in(speed_dt, "speed_dt", 1, (1,), _MODULE)
    else:
        dt = eta  # 占位：use_speed_metric=False 时 kernel 不读
    threads = THREADS
    worker_count = cc.workers(num_rows, threads)
    for idx, obs in enumerate(storages):
        if sc.storage_kind(obs) == sc.KIND_MESH:
            # 三角网格是独立 kernel（PL02：一个入口文件一个 ``@pl.jit``）
            scene_collision_swept_mesh.launch(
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
                (num_rows, n, h, b),
                idx == 0,
                bool(sum_distance),
                bool(enable_speed_metric),
            )
            if sum_distance:
                scene_collision_sum.launch(distance, gradient, num_states, n, idx == 0)
                sc.STATS["state_sum"] += 1
            continue
        (
            enable,
            count,
            layers,
            inv_pose,
            bounds,
            params,
            max_n,
            num_envs,
            num_flat,
            kind,
            stride,
        ) = sc._storage_args(obs)
        kernel = _make_kernel(
            threads,
            num_rows,
            n,
            h,
            b,
            max_n,
            num_envs,
            num_flat,
            mask_rows,
            kind,
            stride,
            idx == 0,
            bool(sum_distance),
            bool(enable_speed_metric),
        )
        kernel[None, worker_count](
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
            params,
            distance,
            gradient,
        )
        sc.STATS["swept_sphere_collision"] += 1
        if sum_distance:
            scene_collision_sum.launch(distance, gradient, num_states, n, idx == 0)
            sc.STATS["state_sum"] += 1


__all__ = ["SWEPT_SOURCE_SHA", "THREADS", "launch"]
