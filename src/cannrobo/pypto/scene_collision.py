# SPDX-License-Identifier: Apache-2.0
"""场景障碍碰撞（离散）的 PyPTO-Pro kernel（仅 npu）+ 两个入口共用的分派层。

设计稿是 :mod:`cannrobo.metal.scene_collision`（它已经把上游 Warp 的
``wp.launch_tiled``"一个 block 管一个状态、lane 沿球展开"改写成"一个线程一个 ``(状态, 球)``、
障碍循环在 kernel 内"），这里一比一搬过来，不从 Warp 版重想。扫掠版在
:mod:`cannrobo.pypto.scene_collision_swept`，``sum_distance`` 的逐状态求和在
:mod:`cannrobo.pypto.scene_collision_sum`（框架 lint 规则 PL02：一个入口文件一个
``@pl.jit``）。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(状态, 球)``，即 ``batch · horizon · num_spheres`` 行；
线程按 grid-stride 跨步覆盖。每个线程**只写自己那一行** ``distance[row]`` /
``gradient[row, :]``，没有任何原子操作；障碍的累加顺序固定为槽位序 ``j = 0..max_n-1``，
与 ``warp_ref`` 的 ``cost.sum(-1)`` / ``grad.sum(-2)`` 同序，所以结果与 worker 数无关。

**内存**：零 UB 占用（SIMT 直通 GM，不 ``make_tile`` / 不 ``pl.load``）。线程内活跃字节约
40 个 fp32 寄存器。``sum_distance`` 需要跨球归约（一次全局屏障），SIMT 只有 block 内
``syncthreads``，所以拆成同一 Stream 上的第二个 kernel；中间值借 ``gradient[..., 3]``
暂存（它本来就恒为 0），不额外申请 buffer——和 Metal 版同一手法。

**每种障碍存储一次启动**：第一种覆盖写缓冲、之后的在代价 > 0 时累加，与上游
``overwrite_output`` 规则一致。存储类型 ``kind`` 是编译期常量，所以一次调用里有几种存储就编
几份二进制（最多 3 种解析几何体 + 空存储）。

**特化**：SIMT 的 Tensor 形参必须是静态 shape（``pl.DYNAMIC`` 会被 ``pl.simt.launch`` 拒），
所以 ``(num_rows, num_spheres, horizon, max_n, num_envs, mask_rows, stride)`` 与
``kind`` / ``overwrite`` / ``sum_distance`` 都是 Python 闭包常量，按 ``lru_cache`` 缓存编译产物。

**SDF 为什么内联而不是 helper**：实测 ``@pl.simt.function`` 的 helper
**只能返回 None 或一个标量**（``ParserTypeError F00001``），而 SDF 要出 ``(sdf, grad)`` 四个值。
让 helper 写进 GM 暂存行再读回也可行（实测对），但扫掠版每个障碍最多求 5 次 SDF，
8 次额外 GM 访存 × 5 不划算。所以 SDF 按 ``kind`` 的闭包 ``if/elif/else`` **内联**
（闭包常量上的分支实测被正确折叠），离散版 1 处、扫掠版 2 处。
四元数旋转反过来可以用 helper：按分量写三个 helper 各返回一个标量，每个重算一次
``c`` / ``d``（6 flop），比 GM 往返便宜得多。

**参数列的静态下标要按 stride 夹住**：``kind`` 的死分支仍然会被解析，长方体的 ``stride``
只有 4 而胶囊分支要读 ``params[flat, 7]``——静态越界下标会被解析器拒。所以列号一律写成
``min(k, stride - 1)``（build 期的 Python ``min``），死分支读到的列无所谓。

**数值**：fp32，乘加链按 Warp / Metal 的展开式逐项写。**不要为"要不要显式 fma"花时间**：
实测 CCE 默认就把 ``a * b + c`` 收缩成 fma，``pl.simt.fma(a, b, c)`` 与 ``a * b + c`` 逐位相同，
这个 DSL 写不出"不收缩"的乘加。``inf`` 用于 ``env_idx`` 越界的状态（``float("inf")`` 当闭包常量，
实测可用）。

**三角网格槽位在独立的两个模块里**：:mod:`cannrobo.pypto.scene_collision_mesh`（离散）与
:mod:`cannrobo.pypto.scene_collision_swept_mesh`（扫掠）。框架 lint 规则 PL02 要求一个入口
文件一个 ``@pl.jit``，而且 ``kind`` 的死分支仍然会被解析（见下面"参数列的静态下标"那条），
所以网格那三百行没有塞进本模块的 ``kind`` 分支里——解析几何体的二进制一个字节都没动。
本模块只负责"这种存储交给谁"（:func:`storage_kind`）与网格缓冲的整理（:func:`mesh_args`）。
没有启用槽位的网格 / 体素存储仍按空存储处理（贡献为零、障碍循环长度 0），与上游一致。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。别的工具链上必须重新验证。

⚠️ **本文件不能加 ``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，
``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数。
"""

# SIMT kernel 源码对这三条 lint 整文件例外（不是疏忽）：
# - SIM102：嵌套 ``if`` 不能随手合成 ``and``。闭包常量上的 ``if`` 靠的是折叠，把它和运行时
#   比较混进同一个 ``and`` 没有验过；而且"外层条件成立才读内层的张量"这种短路语义在
#   kernel 里是实打实的（越界槽位不能去读参数表）。
# - PLR1730 / SIM114：``max()`` / ``min()`` / 推导式这些 Python builtins 在 SIMT 里不可用
#   （见 docs/pypto-notes.md §3.6），钳位与取大只能写成 ``if`` 或 ``pl.simt.max/min``。
#   （``pl.simt.max/min`` 其实接受 Python 字面量——notes §3.6 那条"配不上字面量"已被推翻；
#   本文件里仍把 0.0 落到局部变量，纯粹是写的时候还没有这个结论，行为上没有差别。）
# ruff: noqa: SIM102

import os
from functools import lru_cache

import torch

from cannrobo import mesh_pack, pypto
from cannrobo.pypto import cost_common as cc

#: 一个 block 的线程数。工作单元是 ``(状态, 球)``，``items = b·h·n``（franka 的 trajopt 是
#: 32×31×65 ≈ 6.5e4、MPC 是 1×31×65 ≈ 2e3）。实测（µs，mean，3 次取最小）：
#:
#: | threads | 64 | 128 | 256 | 512 | 1024 |
#: |---|---:|---:|---:|---:|---:|
#: | items=515840 | 402 | 230 | 235 | 269 | 198 |
#: | items=2015 | — | 289 | 375 | 456 | 426 |
#:
#: 和扫掠版不同，这个 kernel 每个障碍只求一次 SDF、寄存器很松，128 往上基本持平
#: （大规模下 1024 略好但在小规模下明显变差）。取 **128**：它在小规模下最好、大规模下
#: 离最优 15% 以内。详见 ``docs/pypto-notes.md`` §11.3。基准脚本靠改这个模块级变量扫描，
#: 所以它必须进 kernel 名（源码哈希覆盖不到模块级全局——试点时真撞过）。
THREADS = 128

#: kernel 里的存储类型码（与 :mod:`cannrobo.metal.scene_collision` 相同）。
#: :data:`KIND_MESH` 不进本模块的 kernel——网格是独立的两个模块
#: （:mod:`cannrobo.pypto.scene_collision_mesh` / ``scene_collision_swept_mesh``），
#: 这里只用它做"这种存储该交给谁"的标记。
KIND_EMPTY = 0
KIND_CUBOID = 1
KIND_CAPSULE = 2
KIND_CYLINDER = 3
KIND_MESH = 4

#: 网格槽位表每行的 int32 个数（布局见 :mod:`cannrobo.mesh_pack`）。
MESH_TABLE_STRIDE = mesh_pack.MESH_TABLE_STRIDE

_KIND_OF = {"CuboidData": KIND_CUBOID, "CapsuleData": KIND_CAPSULE, "CylinderData": KIND_CYLINDER}

#: 有启用网格槽位的调用是否也走 PyPTO kernel；``False``（或环境变量
#: ``CANNROBO_PYPTO_SCENE_MESH=0``）时这类调用整次回到 torch 路径——即网格并入前的行为，
#: 基准 A/B 用。和 Metal 侧的 ``warp_ref.scene_collision.USE_METAL_MESH`` 对应，但放在这里
#: （而不是分派层）是因为分派层只问 :func:`storage_supported`。
USE_MESH = os.getenv("CANNROBO_PYPTO_SCENE_MESH", "1") != "0"

#: 与上游 ``_SDF_EPS`` 一致。
SDF_EPS = 1.0e-6
#: 上游 ``SWEEP_STEPS``（扫掠版用，放这里让两个 kernel 共用一个定义）。
SWEEP_STEPS = 3

_MODULE = "cannrobo.pypto.scene_collision"
_INF = float("inf")

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 PyPTO。
#: ``*_mesh`` 是网格存储的两个 kernel，``mesh_geometry_builds`` / ``mesh_table_builds``
#: 是网格几何缓冲拼接与槽位表的（重）建次数（与 Metal 侧同名）。
STATS = {
    "sphere_collision": 0,
    "swept_sphere_collision": 0,
    "state_sum": 0,
    "sphere_collision_mesh": 0,
    "swept_sphere_collision_mesh": 0,
    "mesh_geometry_builds": 0,
    "mesh_table_builds": 0,
}

#: 入口调用次数。
CALLS = {"sphere_collision_forward": 0, "swept_sphere_collision_forward": 0}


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
):
    """造一个离散碰撞 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        num_rows: ``batch * horizon * num_spheres``。
        num_spheres: 每个状态的球数 ``n``。
        horizon: ``h``（用来从状态号拆出 batch 号）。
        batch: ``b``，即 ``env_idx`` 的行数。
        max_n: 这种存储的槽位数；``kind == KIND_EMPTY`` 时障碍循环长度取 0。
        num_envs: 环境数。
        num_flat: ``num_envs * max_n``，平铺槽位数（各存储张量的首维）。
        mask_rows: ``sphere_collision_mask`` 的行数（1 或 ``num_envs``）。
        kind: :data:`KIND_CUBOID` / :data:`KIND_CAPSULE` / :data:`KIND_CYLINDER` /
            :data:`KIND_EMPTY`。
        stride: ``params`` 每槽位的 float 个数。
        overwrite: 是否覆盖写缓冲（第一种存储）。
        sum_distance: 代价是否按状态求和（这里只把每球代价暂存到 ``gradient[..., 3]``）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    #: ``kind`` 的死分支也会被解析，所以参数列号按真实 stride 夹住（见模块 docstring）。
    col = [min(k, stride - 1) for k in range(8)]
    c0, c1, c2, c3, c4, c5, c6, c7 = col
    loop_n = max_n if kind != KIND_EMPTY else 0
    # 用闭包 Python bool 而不是 ``kind == 常量``：``if <闭包 bool>`` 是实测最确定会被折叠的形式。
    is_cuboid = kind == KIND_CUBOID
    is_capsule = kind == KIND_CAPSULE
    is_cylinder = kind == KIND_CYLINDER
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
                    for j in pl.range(0, loop_n):
                        if j < n_env:
                            flat = env * max_n + j
                            if pl.simt.cast(enable[flat], int32) == 1:
                                if (layers[flat] & sph_mask) != 0:
                                    qw = inv_pose[flat, 3]
                                    qx = inv_pose[flat, 4]
                                    qy = inv_pose[flat, 5]
                                    qz = inv_pose[flat, 6]
                                    # wp.transform_point(inv_t, world)
                                    px = rot_x(qw, qx, qy, qz, cx, cy, cz) + inv_pose[flat, 0]
                                    py = rot_y(qw, qx, qy, qz, cx, cy, cz) + inv_pose[flat, 1]
                                    pz = rot_z(qw, qx, qy, qz, cx, cy, cz) + inv_pose[flat, 2]
                                    # --- 局部 SDF 与梯度（data_*.py 的 compute_local_sdf_with_grad）
                                    sv = 0.0
                                    sgx = 0.0
                                    sgy = 0.0
                                    sgz = 0.0
                                    zero = 0.0
                                    if is_cuboid:
                                        hx = params[flat, c0] * 0.5
                                        hy = params[flat, c1] * 0.5
                                        hz = params[flat, c2] * 0.5
                                        ex = pl.simt.abs(px) - hx
                                        ey = pl.simt.abs(py) - hy
                                        ez = pl.simt.abs(pz) - hz
                                        ox = pl.simt.max(ex, zero)
                                        oy = pl.simt.max(ey, zero)
                                        oz = pl.simt.max(ez, zero)
                                        outside = pl.simt.sqrt(ox * ox + oy * oy + oz * oz)
                                        mq = pl.simt.max(ex, pl.simt.max(ey, ez))
                                        sv = outside + pl.simt.min(mq, zero)
                                        if outside > SDF_EPS:
                                            inv = -1.0 / outside
                                            sgx = ox * inv
                                            sgy = oy * inv
                                            sgz = oz * inv
                                            if px < 0.0:
                                                sgx = -sgx
                                            if py < 0.0:
                                                sgy = -sgy
                                            if pz < 0.0:
                                                sgz = -sgz
                                        elif pl.simt.abs(ex - mq) < SDF_EPS:
                                            sgx = -1.0
                                            if px < 0.0:
                                                sgx = 1.0
                                        elif pl.simt.abs(ey - mq) < SDF_EPS:
                                            sgy = -1.0
                                            if py < 0.0:
                                                sgy = 1.0
                                        else:
                                            sgz = -1.0
                                            if pz < 0.0:
                                                sgz = 1.0
                                    elif is_capsule:
                                        pax = px - params[flat, c0]
                                        pay = py - params[flat, c1]
                                        paz = pz - params[flat, c2]
                                        axx = params[flat, c3]
                                        axy = params[flat, c4]
                                        axz = params[flat, c5]
                                        seg_len = params[flat, c6]
                                        t = 0.0
                                        if seg_len > SDF_EPS:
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
                                        if dl > SDF_EPS:
                                            inv = -1.0 / dl
                                            sgx = dx * inv
                                            sgy = dy * inv
                                            sgz = dz * inv
                                        elif seg_len > SDF_EPS:
                                            # 球心落在轴线上：取垂直于轴的固定法向
                                            refx = 1.0
                                            refy = 0.0
                                            if pl.simt.abs(axx) > pl.simt.abs(axy):
                                                refx = 0.0
                                                refy = 1.0
                                            nx = -axz * refy
                                            ny = axz * refx
                                            nz = axx * refy - axy * refx
                                            nl = pl.simt.sqrt(nx * nx + ny * ny + nz * nz)
                                            if nl > SDF_EPS:
                                                sgx = -nx / nl
                                                sgy = -ny / nl
                                                sgz = -nz / nl
                                    elif is_cylinder:
                                        radial = pl.simt.sqrt(px * px + py * py)
                                        rd = radial - params[flat, c0]
                                        ad = pl.simt.abs(pz) - 0.5 * params[flat, c1]
                                        ox = pl.simt.max(rd, zero)
                                        oz = pl.simt.max(ad, zero)
                                        outside = pl.simt.sqrt(ox * ox + oz * oz)
                                        sv = outside + pl.simt.min(pl.simt.max(rd, ad), zero)
                                        if outside > SDF_EPS:
                                            if ox > 0.0:
                                                if radial > SDF_EPS:
                                                    scale = -ox / (outside * radial)
                                                    sgx = scale * px
                                                    sgy = scale * py
                                            if oz > 0.0:
                                                sgz = -oz / outside
                                                if pz < 0.0:
                                                    sgz = -sgz
                                        elif rd >= ad:
                                            if radial > SDF_EPS:
                                                sgx = -px / radial
                                                sgy = -py / radial
                                            else:
                                                sgx = -1.0
                                        else:
                                            sgz = -1.0
                                            if pz < 0.0:
                                                sgz = 1.0
                                    # --- 激活并把梯度旋回世界系 ---------------------
                                    pen = ra - sv
                                    if pen > 0.0:
                                        scale = act_scale(pen, eta)
                                        gx = scale * sgx
                                        gy = scale * sgy
                                        gz = scale * sgz
                                        tcost = tcost + act_cost(pen, eta)
                                        # wp.transform_vector(transform_inverse(inv_t), g)
                                        # == quat_rotate(quat_inverse(q), g)；共轭先落到局部
                                        # 变量，不给 helper 传表达式实参（没验过）。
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
            # 每个 if/elif 链里只放闭包常量，运行时条件一律嵌在里面：既不混两类条件，
            # 也不用 ``not <闭包 bool>``（没验过）。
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

    @pl.jit(
        name=f"curobo_scene_sphere_{_SHA}_t{threads}_k{kind}_{cc.shape_tag(locals())}"
    )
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
                    env_idx,
                    mask,
                    enable,
                    count,
                    layers,
                    inv_pose,
                    params,
                    distance,
                    gradient,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里：改了函数体自动等于换了一个 kernel，
#: 缓存不可能复用。⚠️ 它**不覆盖**模块级全局（:data:`THREADS`、:data:`SDF_EPS`）和形状，
#: 所以那些必须另外出现在名字里（``t{threads}`` 与 :func:`cost_common.shape_tag`）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行，否则 :func:`assert_fresh` 报错。
SPHERE_SOURCE_SHA = "bd46c51d54601c7c"

pypto.register("scene_sphere_collision", _build, SPHERE_SOURCE_SHA)
# 在**导入期**校验一次，不是每次调用：``assert_fresh`` 要 ``inspect.getsource`` + sha256，
# 实测 1.6 ms/次，放进调用路径会把几百 µs 的调用变成 ms 级（试点踩过）。
pypto.assert_fresh("scene_sphere_collision")

_make_kernel = lru_cache(maxsize=32)(_build)


# --------------------------------------------------------------------------------------
# 分派判据与存储整理（两个入口共用）
# --------------------------------------------------------------------------------------


def storage_supported(obs):
    """这种障碍存储能否交给 PyPTO kernel。

    解析几何体（长方体 / 胶囊 / 圆柱）、三角网格、以及**没有启用槽位**的网格 / 体素存储都可以。
    只有 :data:`USE_MESH` 被关掉时，有启用网格槽位的存储才算不支持（调用方整次回退 torch）。
    """
    if obs.kind in _KIND_OF:
        return True
    if obs.kind == "MeshData":
        return USE_MESH or not obs.meshes
    # 体素：``_ObstacleSet`` 构造时已确认没有启用的障碍。
    return obs.kind == "VoxelData"


def storage_kind(obs):
    """这种存储该交给哪个 kernel：:data:`KIND_MESH` 走网格模块，其余走本模块的解析版。

    没有启用槽位的网格存储按空存储（:data:`KIND_EMPTY`）处理——贡献为零、障碍循环长度 0，
    与上游一致，不必为它编一份网格二进制。
    """
    if obs.kind == "MeshData" and obs.meshes:
        return KIND_MESH
    return _KIND_OF.get(obs.kind, KIND_EMPTY)


def mesh_args(obs):
    """把一种**网格**障碍存储整理成网格 kernel 的缓冲与常量参数。

    几何缓冲（``mesh_f`` / ``mesh_i``）与槽位表由 :func:`cannrobo.mesh_pack.mesh_buffers`
    拼装（和 Metal 侧共用一份纯 torch 代码），每个网格的分段取自
    :func:`cannrobo.pypto.mesh.buffers`——也就是网格最近点查询 kernel 用的那一份，
    所以同一个进程里两条路径共享同一批缓冲，不会各建一套。

    Returns:
        ``(enable, count, layers, inv_pose, world_bounds, half_diag, mesh_f, mesh_i,
        mesh_tab, max_n, num_envs, num_flat)``。

    Raises:
        RuntimeError: 有启用的槽位解析不出网格（不静默按"查不到结果"算过去）。
    """
    from cannrobo.pypto import mesh as pypto_mesh

    num_envs = int(obs.num_envs)
    max_n = int(obs.max_n)
    num_flat = max(num_envs * max_n, 1)
    missing = [idx for idx in obs.meshes if idx not in obs.mesh_slots]
    if missing:
        raise RuntimeError(
            f"{_MODULE}: 网格槽位 {missing} 启用了但解析不出 TorchMesh，"
            "不能按'查不到结果'算过去——请检查 MeshData.mesh_ids 的载入"
        )
    mesh_f, mesh_i, mesh_tab = mesh_pack.mesh_buffers(
        obs, pypto_mesh.buffers, "_pypto_mesh", "_pypto_geometry", STATS
    )
    return (
        cc.as_out(obs.enable, "enable", num_flat, (num_flat,), _MODULE, dtype=torch.uint8),
        cc.as_int(obs.count, "count", num_envs, (num_envs,), _MODULE),
        cc.as_int(obs.layers, "obstacle_layers", num_flat, (num_flat,), _MODULE),
        cc.as_in(obs.inv_pose, "inv_pose", num_flat * 8, (num_flat, 8), _MODULE),
        cc.as_in(obs.world_bounds, "world_bounds", num_flat * 8, (num_flat, 8), _MODULE),
        cc.as_in(obs.half_diag, "half_diag", num_flat, (num_flat,), _MODULE),
        cc.as_in(mesh_f, "mesh_f", mesh_f.numel(), (mesh_f.numel(),), _MODULE),
        cc.as_int(mesh_i, "mesh_i", mesh_i.numel(), (mesh_i.numel(),), _MODULE),
        cc.as_int(
            mesh_tab,
            "mesh_tab",
            num_flat * MESH_TABLE_STRIDE,
            (num_flat * MESH_TABLE_STRIDE,),
            _MODULE,
        ),
        max_n,
        num_envs,
        num_flat,
    )


def _storage_args(obs):
    """把一种障碍存储整理成 kernel 的缓冲与常量参数。

    Returns:
        ``(enable, count, layers, inv_pose, world_bounds, params, max_n, num_envs,
        num_flat, kind, stride)``。
    """
    num_envs = int(obs.num_envs)
    max_n = int(obs.max_n)
    num_flat = max(num_envs * max_n, 1)
    kind = _KIND_OF.get(obs.kind, KIND_EMPTY)
    params = obs.params if obs.params is not None else obs.inv_pose
    stride = int(params.shape[-1])
    return (
        cc.as_out(obs.enable, "enable", num_flat, (num_flat,), _MODULE, dtype=torch.uint8),
        cc.as_int(obs.count, "count", num_envs, (num_envs,), _MODULE),
        cc.as_int(obs.layers, "obstacle_layers", num_flat, (num_flat,), _MODULE),
        cc.as_in(obs.inv_pose, "inv_pose", num_flat * 8, (num_flat, 8), _MODULE),
        cc.as_in(obs.world_bounds, "world_bounds", num_flat * 8, (num_flat, 8), _MODULE),
        cc.as_in(params, "params", num_flat * stride, (num_flat, stride), _MODULE),
        max_n,
        num_envs,
        num_flat,
        kind,
        stride,
    )


def common_args(
    query_spheres,
    buffer,
    weight,
    activation_distance,
    env_query_idx,
    use_multi_env,
    sphere_collision_mask,
):
    """两个 kernel 共用的输入：球、权重、激活距离、env 下标、层位掩码、输出缓冲。

    Returns:
        ``(spheres, weight, activation, env_idx, mask, mask_rows, distance, gradient)``。

    Raises:
        RuntimeError: 张量不在 npu 上 / dtype 不对 / 不连续 / 缓冲比查询球小。
    """
    b, h, n, _ = query_spheres.shape
    num_rows = b * h * n
    spheres = cc.as_in(query_spheres, "query_spheres", num_rows * 4, (num_rows, 4), _MODULE)
    distance = cc.as_out(buffer.distance, "buffer.distance", num_rows, (num_rows,), _MODULE)
    gradient = cc.as_out(
        buffer.gradient, "buffer.gradient", num_rows * 4, (num_rows, 4), _MODULE
    )
    w = cc.as_in(weight, "weight", 1, (1,), _MODULE)
    eta = cc.as_in(activation_distance, "activation_distance", 1, (1,), _MODULE)
    mask = sphere_collision_mask
    if mask.numel() % n != 0:
        raise RuntimeError(f"{_MODULE}: sphere_collision_mask 与球数 {n} 不匹配")
    mask_rows = mask.numel() // n
    mask = cc.as_int(mask, "sphere_collision_mask", mask_rows * n, (mask_rows, n), _MODULE)
    if use_multi_env:
        env_idx = cc.as_int(env_query_idx, "env_query_idx", b, (b,), _MODULE)
    else:
        # 单环境：上游一律用第 0 套，这里喂一块缓存的全零表，比在 kernel 里再加一层分支便宜。
        env_idx = cc.scratch("scene_env_zero", (b,), torch.int32, spheres.device, zero=True)
    return spheres, w, eta, env_idx, mask, mask_rows, distance, gradient


def sphere_collision_forward_pypto(
    query_spheres,
    buffer,
    storages,
    weight,
    activation_distance,
    env_query_idx,
    use_multi_env,
    sum_distance,
    sphere_collision_mask,
):
    """离散碰撞：每种障碍存储启动一次 kernel，就地写 ``buffer``。

    语义与 :func:`cannrobo.warp_ref.scene_collision.sphere_collision_forward` 相同。

    Args:
        query_spheres: ``(b, h, n, 4)`` 球心与半径（npu、fp32）。
        buffer: 上游 ``CollisionBuffer``。
        storages: 每种存储的 ``_ObstacleSet``（按 ``scene.get_valid_data()`` 顺序，
            第一种覆盖写），每项都须满足 :func:`storage_supported`。
        其余参数与上游 ``SphereObstacleCollision.forward`` 相同。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    if not pypto.is_available():
        raise RuntimeError(f"{_MODULE}: PyPTO-Pro 不可用")
    b, h, n, _ = query_spheres.shape
    num_states = b * h
    num_rows = num_states * n
    if num_rows == 0 or not storages:
        return

    from cannrobo.pypto import scene_collision_mesh, scene_collision_sum

    spheres, w, eta, env_idx, mask, mask_rows, distance, gradient = common_args(
        query_spheres,
        buffer,
        weight,
        activation_distance,
        env_query_idx,
        use_multi_env,
        sphere_collision_mask,
    )
    threads = THREADS
    worker_count = cc.workers(num_rows, threads)
    for idx, obs in enumerate(storages):
        if storage_kind(obs) == KIND_MESH:
            # 三角网格是独立 kernel（PL02：一个入口文件一个 ``@pl.jit``）
            scene_collision_mesh.launch(
                spheres,
                w,
                eta,
                env_idx,
                mask,
                mask_rows,
                distance,
                gradient,
                obs,
                (num_rows, n, h, b),
                idx == 0,
                bool(sum_distance),
            )
            if sum_distance:
                scene_collision_sum.launch(distance, gradient, num_states, n, idx == 0)
                STATS["state_sum"] += 1
            continue
        (
            enable,
            count,
            layers,
            inv_pose,
            _bounds,
            params,
            max_n,
            num_envs,
            num_flat,
            kind,
            stride,
        ) = _storage_args(obs)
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
        )
        kernel[None, worker_count](
            spheres,
            w,
            eta,
            env_idx,
            mask,
            enable,
            count,
            layers,
            inv_pose,
            params,
            distance,
            gradient,
        )
        STATS["sphere_collision"] += 1
        if sum_distance:
            scene_collision_sum.launch(distance, gradient, num_states, n, idx == 0)
            STATS["state_sum"] += 1
    CALLS["sphere_collision_forward"] += 1


def swept_sphere_collision_forward_pypto(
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
    """扫掠碰撞（含速度度量）：实现在 :mod:`cannrobo.pypto.scene_collision_swept`。

    语义与 :func:`cannrobo.warp_ref.scene_collision.swept_sphere_collision_forward` 相同。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    if not pypto.is_available():
        raise RuntimeError(f"{_MODULE}: PyPTO-Pro 不可用")
    if query_spheres.shape[0] * query_spheres.shape[1] * query_spheres.shape[2] == 0:
        return
    if not storages:
        return

    from cannrobo.pypto import scene_collision_swept

    scene_collision_swept.launch(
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
    )
    CALLS["swept_sphere_collision_forward"] += 1


__all__ = [
    "CALLS",
    "KIND_CAPSULE",
    "KIND_CUBOID",
    "KIND_CYLINDER",
    "KIND_EMPTY",
    "KIND_MESH",
    "MESH_TABLE_STRIDE",
    "SDF_EPS",
    "SPHERE_SOURCE_SHA",
    "STATS",
    "SWEEP_STEPS",
    "THREADS",
    "USE_MESH",
    "common_args",
    "mesh_args",
    "sphere_collision_forward_pypto",
    "storage_kind",
    "storage_supported",
    "swept_sphere_collision_forward_pypto",
]
