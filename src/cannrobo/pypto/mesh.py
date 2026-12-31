# SPDX-License-Identifier: Apache-2.0
"""``TorchMesh.query_point`` 的 PyPTO-Pro kernel（仅 npu 设备）。

:mod:`cannrobo.warp_ref.mesh` 的 torch 版每次查询要 1000 多次小算子派发与 1–2 次主机同步，
网格场景规划里每轮调几百次，派发开销占了总时间九成。这里把整条查询写成"每线程一个查询点"
的 SIMT kernel，一次启动、零同步。设计**一比一照抄** :mod:`cannrobo.metal.mesh` 的
``mesh_query_point``（含它的 ``MESH_QUERY_MSL`` 共用片段），算法与 torch 版逐分支一致：

1. **落格**：点到有效三角形包围盒的距离不小于 ``max_distance`` 直接判无结果、符号 ``+1``；
   否则落到建网格时的 3D 均匀网格（``TorchMesh._build_cell_grid``），格内点遍历该格的
   候选 CSR，格外点遍历全部有效三角形。
2. **最近点**：对每个候选做 Ericson ``closest_point_to_triangle``（分支优先级、加减乘的次序
   与 Warp / torch 版相同；细长三角形已在建网格时剔除），``dist² < best`` 严格比较、候选按
   序号升序遍历，所以**并列时取面序号最小**；最后 ``dist² < max_dist²`` 才算找到。
3. **符号**：不是法向也不是 winding number，而是三轴射线多数投票（这条结论来自 Metal 版的
   笔记）：三轴射线各取投影 2D 均匀网格（``TorchMesh._build_ray_grids``）所在格的候选，做
   Woop 射线-三角形测试（``Sx = Sy = 0``、``Sz = 1``，``U/V/W`` 直接乘减），最近命中
   （``t`` 严格更小）朝向背面记一票，三票里 ≥ 2 票为内部 ``-1``，否则 ``+1``。
   与 torch / Metal 版一样**只对"可能有结果"的点投票**，其余固定 ``+1``。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个查询点，按 grid-stride 跨步覆盖。线程**只写自己那一行**
``out_result / out_face / out_closest / out_flt[:, i]``，零原子、零 UB 占用，结果与 worker
数无关。这和 Metal 版的分解完全相同，也和 Warp 的 BVH 遍历不同（我们没有 BVH，用的是建网格时
预计算的均匀网格候选表）。

**为什么一个 kernel 而不是"最近点 + 符号"两个**：两步的工作单元相同（都是每点一个线程），
拆开要多付一次启动（实测 40–90 µs，和本 kernel 在 10^3 点规模下的设备时间同量级），而且
符号那步还要重新读一遍点。Metal 版同样是一个 kernel。

**为什么不用固定形状的稠密候选掩码**（torch 版那种 ``(P, K)`` 分档）：Metal 版记过这条结论
——"固定形状稠密掩码反而更慢、元素吞吐才是瓶颈"。SIMT 直通 GM 的变长 CSR 遍历正是这个结论
指向的写法。

**内存**：零 UB 占用。没有任何 GM 暂存——每个点的中间量（best 的 5 个标量、射线投票的 3 个
标量）都在寄存器里，约 40 个 fp32。

**没有 ``continue``**（0.2.1 里没验过）：循环体用 ``if <条件>:`` 整块包起来代替，和试点同样的
写法。Ericson 的七级分支优先级改写成"先无条件算完 ``d1..d6 / va / vb / vc``，再按
``if/elif`` 选分支"：这些量没有副作用也没有除法，算出来和原版逐位相同，而**除法只在被选中的
分支里求值**，所以数值与 Metal / Warp 版一致。条件里每个 ``and`` / ``or`` 只有两个操作数
（0.2.1 实测过的形状），三个条件的合取拆成"先置位再按第三个条件复位"。

**特化**：SIMT 的 Tensor 形参必须是静态 shape，所以**点数 ``n`` 也是编译期常量**，按
:func:`functools.lru_cache` 缓存编译产物。⚠️ 这意味着点数变化的调用方会触发多次 JIT 编译
（编译子进程有 60 s 硬上限）；cuRobo 一次求解里球数 × batch × horizon 不变，所以稳态下只编
一次。真要支持任意点数得把点拷进分档 buffer 再用运行时循环边界，那要多 4–5 次 aten 派发，
没量到之前不换。

**数值**：fp32，按 Metal / Warp 的字面式逐项写。**没有在"要不要 fma"上花时间**：CCE 默认就
把 ``a*b+c`` 收缩成 fma，与显式 ``pl.simt.fma`` 逐位相同，这个 DSL 写不出"不收缩"的乘加
（Metal 版靠 ``#pragma METAL fp contract(off)`` 拿到的逐位一致在这里拿不到，只能用容差判据）。
浮点除法与 ``pl.simt.sqrt`` / ``floor`` / ``cast(fp32 -> int32)`` 都是探针实测过的。

⚠️ **SIMT 里 ``pl.range`` 的循环下标是无符号 ``index``**：和它做减法得到的"负数"会回绕成巨大
正数，``if x < 0:`` 永不成立，而且**只有跨过 0 的那些项会错**，小样本完全看不出。所以本 kernel
里一个负数标志位都没有：候选的"还没有结果"用 ``have == 0`` 而不是 ``best_t < 0``
（``best_t`` 在全量回退那条路上就是循环下标），所有下标运算都是加法与乘法。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR
（``get_soc_version() == 260``，平台描述符报 56 个 Vector 核）、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。别的工具链上必须重新验证。

⚠️ **本文件不能加 ``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，
``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数。
另外：``@pl.jit`` 的形参注解**必须逐个写成字面的 ``pl.Tensor[[...], dtype]``**，
用 Python 变量起别名会报 ``Unsupported type annotation``（探针实测）。
"""

import math
from functools import lru_cache

import torch

from cannrobo import pypto

#: 一个 block 的线程数。工作单元是查询点，``items`` 在 10^3–10^4。
#: 实测（圆环 2304 面 / 5000 点，µs，mean）：16→1487、32→1172、64→870、**128→477**、
#: 256→503、512→622；1024 点时 64→411、128→416（基本并列）。所以取 **128**。
#: ⚠️ 这和运动学那组"让 ``ceil(items/threads)`` 落在 56 附近"的规律**不同**：这个 kernel 的
#: 每个线程要串行遍历几十个候选三角形、全是标量 GM 访存，和自碰撞那个算子一样受**访存延迟**
#: 支配，所以"每个核上多塞线程"比"多用几个核"更值钱（128 时只有 40 个 worker，仍然最快）。
#: 基准脚本靠改这个模块级变量做扫描，所以它必须经 :func:`_make_kernel` 进 kernel 名。
THREADS = 128

#: 已经由本模块执行的 ``query_point`` 次数（测试与基准用来确认走了 PyPTO）。
STATS = {"mesh_query_point": 0}
CALLS = {"query_point": 0}


def _build(threads, n, num_valid, num_faces, g_cell, g_ray, num_cand, num_ray):
    """造网格查询 kernel。所有参数都是编译期常量（Python int）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        n: 查询点数。
        num_valid: 有效（非细长）三角形数 ``Tv``。
        num_faces: 全部三角形数 ``T``（射线测试不剔除细长三角形，与 Warp 一致）。
        g_cell: 3D 均匀网格每轴格数。
        g_ray: 三轴投影 2D 均匀网格每轴格数。
        num_cand: 3D 格候选表长度（至少 1）。
        num_ray: 三轴 2D 格候选表长度（至少 1）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    cells = g_cell * g_cell * g_cell + 1
    ray_cells = 3 * g_ray * g_ray + 1
    g_cell_f = float(g_cell)
    g_ray_max = float(g_ray - 1)

    @pl.simt.function(max_threads=threads)
    def body(
        points,
        max_d,
        vabc,
        valid_faces,
        coff,
        cdata,
        abc,
        tri_lo,
        tri_hi,
        roff,
        rdata,
        fpar,
        axperm,
        out_result,
        out_face,
        out_closest,
        out_flt,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for i in pl.range(start, n, step):
            px = points[i, 0]
            py = points[i, 1]
            pz = points[i, 2]
            md = max_d[i]
            max_sq = md * md
            # 默认值：没结果时 face = -1、u = v = 0、closest = 查询点、sign = +1；
            # distance 由主机侧预填 inf（SIMT 里不写 inf 字面量）。
            out_result[i] = 0
            out_face[i] = -1
            out_flt[0, i] = 1.0
            out_flt[1, i] = 0.0
            out_flt[2, i] = 0.0
            out_closest[i, 0] = px
            out_closest[i, 1] = py
            out_closest[i, 2] = pz

            # 点到网格包围盒的距离：两项里最多一项非零，所以 if/elif 等价于 max(.,0) 之和。
            bx = 0.0
            if px < fpar[6]:
                bx = fpar[6] - px
            elif px > fpar[9]:
                bx = px - fpar[9]
            by = 0.0
            if py < fpar[7]:
                by = fpar[7] - py
            elif py > fpar[10]:
                by = py - fpar[10]
            bz = 0.0
            if pz < fpar[8]:
                bz = fpar[8] - pz
            elif pz > fpar[11]:
                bz = pz - fpar[11]

            if bx * bx + by * by + bz * bz < max_sq:
                # --- 落格：格内取该格的候选 CSR，格外退回全量有效三角形 ---------
                rxf = pl.simt.floor((px - fpar[0]) * fpar[3])
                ryf = pl.simt.floor((py - fpar[1]) * fpar[4])
                rzf = pl.simt.floor((pz - fpar[2]) * fpar[5])
                inside = 0
                if rxf >= 0.0 and rxf < g_cell_f:
                    inside = 1
                if ryf >= 0.0 and ryf < g_cell_f:
                    inside = inside + 1
                if rzf >= 0.0 and rzf < g_cell_f:
                    inside = inside + 1
                lo_k = 0
                hi_k = num_valid
                use_csr = 0
                if inside == 3:
                    cell = (
                        pl.simt.cast(rxf, int32) * g_cell + pl.simt.cast(ryf, int32)
                    ) * g_cell + pl.simt.cast(rzf, int32)
                    lo_k = coff[cell]
                    hi_k = coff[cell + 1]
                    use_csr = 1

                # ``have`` 而不是 ``best_t = -1``：``best_t`` 会被赋成 ``pl.range`` 的循环
                # 下标（全量回退那条路），而 SIMT 里循环下标是**无符号** ``index``，和它比
                # ``< 0`` 不可靠（L-BFGS 那个 kernel 就是这么越界的）。全程不依赖负数。
                have = 0
                best_sq = 0.0
                best_t = 0
                best_u = 0.0
                best_v = 0.0
                best_w = 0.0
                for k in pl.range(lo_k, hi_k):
                    t = k
                    if use_csr != 0:
                        t = cdata[k]
                    ax = vabc[t, 0, 0]
                    ay = vabc[t, 0, 1]
                    az = vabc[t, 0, 2]
                    tbx = vabc[t, 1, 0]
                    tby = vabc[t, 1, 1]
                    tbz = vabc[t, 1, 2]
                    tcx = vabc[t, 2, 0]
                    tcy = vabc[t, 2, 1]
                    tcz = vabc[t, 2, 2]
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
                    # Ericson 的七个分支：条件先各自置位（每个 and 只两项），再 if/elif 选。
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
                    # 严格小于 + 候选按序号升序 => 并列取面序号最小的那个。
                    # ``have == 0`` 是"还没有候选"（Metal 版用 ``best.sq = INFINITY``，
                    # SIMT 里不写 inf 字面量）；两侧都是纯比较，``or`` 没有短路副作用。
                    if have == 0 or sq < best_sq:
                        have = 1
                        best_sq = sq
                        best_t = t
                        best_u = uu
                        best_v = vv
                        best_w = ww

                if have == 1 and best_sq < max_sq:
                    out_result[i] = 1
                    out_face[i] = valid_faces[best_t]
                    out_flt[1, i] = best_u
                    out_flt[2, i] = best_v
                    out_closest[i, 0] = (
                        best_u * vabc[best_t, 0, 0]
                        + best_v * vabc[best_t, 1, 0]
                        + best_w * vabc[best_t, 2, 0]
                    )
                    out_closest[i, 1] = (
                        best_u * vabc[best_t, 0, 1]
                        + best_v * vabc[best_t, 1, 1]
                        + best_w * vabc[best_t, 2, 1]
                    )
                    out_closest[i, 2] = (
                        best_u * vabc[best_t, 0, 2]
                        + best_v * vabc[best_t, 1, 2]
                        + best_w * vabc[best_t, 2, 2]
                    )
                    out_flt[3, i] = pl.simt.sqrt(best_sq)

                # --- 符号：三轴射线 Woop 测试的多数投票 -------------------------
                votes = 0
                for kz in pl.range(0, 3):
                    kx = axperm[3 * kz]
                    ky = axperm[3 * kz + 1]
                    rpx = points[i, kx]
                    rpy = points[i, ky]
                    rpz = points[i, kz]
                    cxf = pl.simt.floor((rpx - fpar[12 + 2 * kz]) * fpar[18 + 2 * kz])
                    if cxf < 0.0:  # noqa: PLR1730
                        cxf = 0.0
                    if cxf > g_ray_max:  # noqa: PLR1730
                        cxf = g_ray_max
                    cyf = pl.simt.floor((rpy - fpar[13 + 2 * kz]) * fpar[19 + 2 * kz])
                    if cyf < 0.0:  # noqa: PLR1730
                        cyf = 0.0
                    if cyf > g_ray_max:  # noqa: PLR1730
                        cyf = g_ray_max
                    rcell = (
                        kz * g_ray * g_ray
                        + pl.simt.cast(cyf, int32) * g_ray
                        + pl.simt.cast(cxf, int32)
                    )
                    found = 0
                    best_tt = 0.0
                    back = 0
                    for e in pl.range(roff[rcell], roff[rcell + 1]):
                        t = rdata[e]
                        # 投影 AABB 预筛（射线命中的三角形的投影 AABB 一定含该点，所以不漏）
                        inbox = 0
                        if rpx >= tri_lo[t, kx] and rpx <= tri_hi[t, kx]:
                            inbox = 1
                        if rpy >= tri_lo[t, ky] and rpy <= tri_hi[t, ky]:
                            inbox = inbox + 1
                        if rpz <= tri_hi[t, kz]:
                            inbox = inbox + 1
                        if inbox == 3:
                            a_x = abc[t, 0, kx] - rpx
                            a_y = abc[t, 0, ky] - rpy
                            b_x = abc[t, 1, kx] - rpx
                            b_y = abc[t, 1, ky] - rpy
                            c_x = abc[t, 2, kx] - rpx
                            c_y = abc[t, 2, ky] - rpy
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
                                a_z = abc[t, 0, kz] - rpz
                                b_z = abc[t, 1, kz] - rpz
                                c_z = abc[t, 2, kz] - rpz
                                tt = ((uw * a_z + vw * b_z) + ww2 * c_z) / det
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
                if votes >= 2:
                    out_flt[0, i] = -1.0

    @pl.jit(
        name=f"curobo_mesh_query_{_SHA}_t{threads}_n{n}v{num_valid}f{num_faces}"
        f"_gc{g_cell}gr{g_ray}c{num_cand}r{num_ray}"
    )
    def kernel(
        points: pl.Tensor[[n, 3], fp32],
        max_d: pl.Tensor[[n], fp32],
        vabc: pl.Tensor[[num_valid, 3, 3], fp32],
        valid_faces: pl.Tensor[[num_valid], int32],
        coff: pl.Tensor[[cells], int32],
        cdata: pl.Tensor[[num_cand], int32],
        abc: pl.Tensor[[num_faces, 3, 3], fp32],
        tri_lo: pl.Tensor[[num_faces, 3], fp32],
        tri_hi: pl.Tensor[[num_faces, 3], fp32],
        roff: pl.Tensor[[ray_cells], int32],
        rdata: pl.Tensor[[num_ray], int32],
        fpar: pl.Tensor[[24], fp32],
        axperm: pl.Tensor[[9], int32],
        out_result: pl.Tensor[[n], uint8],
        out_face: pl.Tensor[[n], int32],
        out_closest: pl.Tensor[[n, 3], fp32],
        out_flt: pl.Tensor[[4, n], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    points,
                    max_d,
                    vabc,
                    valid_faces,
                    coff,
                    cdata,
                    abc,
                    tri_lo,
                    tri_hi,
                    roff,
                    rdata,
                    fpar,
                    axperm,
                    out_result,
                    out_face,
                    out_closest,
                    out_flt,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里治 II-12 的缓存复用。
#: ⚠️ 它**不覆盖**模块级全局（:data:`THREADS`）和形状，所以那些另外出现在名字里。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
MESH_SOURCE_SHA = "7a3620dc48632301"

pypto.register("mesh_query_point", _build, MESH_SOURCE_SHA)
# 导入期校验一次；放进调用路径会很贵，见 :mod:`cannrobo.pypto.geometry`。
pypto.assert_fresh("mesh_query_point")

_make_kernel = lru_cache(maxsize=32)(_build)


def buffers(mesh):
    """从 ``TorchMesh`` 建网格时的张量派生 kernel 用的扁平缓冲，缓存在 ``mesh._pypto_buffers``。

    布局与 :func:`cannrobo.metal.mesh.buffers` 相同，只有两处差别：``valid_faces`` 用 int32
    （SIMT 里 int64 没必要，面数远小于 2^31，主机侧再转回 int64），并多一张 ``axperm``
    （三轴的 ``(kx, ky, kz)`` 置换表，让 kernel 里的轴循环不必算 ``% 3``）。
    ``TorchMesh`` 建好后不可变，所以缓存永不失效。

    9 个几何分段的键名（``fp``/``vabc``/``abc``/``lo``/``hi``/``coff``/``cdata``/``roff``/``rdata``）
    与 :data:`cannrobo.mesh_pack.FLOAT_SEGMENTS` / ``INT_SEGMENTS`` 一致，所以这个 dict 可以
    直接当 :func:`cannrobo.mesh_pack.mesh_buffers` 的分段来源——场景碰撞的网格变体靠这条
    复用同一份缓冲（见 :mod:`cannrobo.pypto.scene_collision_mesh`）。

    Raises:
        RuntimeError: 候选 CSR 的总长超出 int32。
    """
    cached = getattr(mesh, "_pypto_buffers", None)
    if cached is not None:
        return cached
    dev = mesh.device
    lo, inv_cell, g_cell, coff, cdata, _counts, mesh_lo, mesh_hi = mesh._cells
    origin, rinv, g_ray, table, _comp, lo_t, hi_t, _perm = mesh._ray
    n_t = int(mesh._a.shape[0])
    on = table != n_t
    roff = torch.zeros(table.shape[0] + 1, dtype=torch.int32, device=dev)
    roff[1:] = torch.cumsum(on.sum(1), 0).to(torch.int32)
    rdata = table[on].to(torch.int32)  # 建缓冲时一次同步
    fpar = torch.cat(
        (
            lo.reshape(3),
            inv_cell.reshape(3),
            mesh_lo.reshape(3),
            mesh_hi.reshape(3),
            origin.reshape(6),
            rinv.reshape(6),
        )
    ).to(torch.float32)
    if int(cdata.shape[0]) >= 2**31:
        raise RuntimeError("cannrobo.pypto.mesh: 3D 格候选表超过 int32 能表示的长度")
    axperm = torch.tensor(
        [[(k + 1) % 3, (k + 2) % 3, k] for k in range(3)], dtype=torch.int32, device=dev
    ).reshape(-1)
    # SIMT 形参的 shape 是编译期常量、不能为 0：空候选表补一项哑数据（CSR 偏移全 0 读不到）。
    if cdata.numel() == 0:
        cdata = torch.zeros(1, dtype=cdata.dtype, device=dev)
    if rdata.numel() == 0:
        rdata = torch.zeros(1, dtype=torch.int32, device=dev)
    out = {
        "vabc": mesh._vabc.contiguous(),
        "valid_faces": mesh._valid_faces.to(torch.int32).contiguous(),
        "coff": coff.to(torch.int32).contiguous(),
        "cdata": cdata.to(torch.int32).contiguous(),
        "abc": torch.stack((mesh._a, mesh._b, mesh._c), 1).contiguous(),
        "lo": lo_t[2, :, :n_t].T.contiguous(),
        "hi": hi_t[2, :, :n_t].T.contiguous(),
        "roff": roff.contiguous(),
        "rdata": rdata.contiguous(),
        "fp": fpar.contiguous(),
        "axperm": axperm.contiguous(),
        "g_cell": int(g_cell),
        "g_ray": int(g_ray),
        "num_faces": n_t,
    }
    mesh._pypto_buffers = out
    return out


@lru_cache(maxsize=1)
def block_budget():
    """当前 Stream 能用的 Vector block 数（不硬编码 28 / 56，从平台描述符读）。"""
    from pypto_pro.runtime.platform import get_platform_info

    return int(get_platform_info().vector_core_num)


def _workers(work_items, threads):
    """Host 侧 worker 数：不超过 block 预算，也不超过数据块数。"""
    return max(1, min(block_budget(), math.ceil(work_items / threads)))


def query_point(mesh, points, max_d):
    """用 PyPTO kernel 做 ``TorchMesh.query_point``；输入须在 npu 上且已整理成 ``(N, 3)`` / ``(N,)``。

    网格没有有效三角形（``mesh._num_valid == 0``）时 ``_cells`` 没有候选表，调用方应走 torch 版。

    Raises:
        RuntimeError: PyPTO 不可用、点不在 npu 上或网格没有有效三角形（调用方应先判断再分派）。
    """
    from cannrobo.warp_ref.mesh import MeshQueryPoint

    if not pypto.is_available() or points.device.type != "npu" or mesh._num_valid == 0:
        raise RuntimeError(
            "cannrobo.pypto.mesh: 只在 npu 设备、PyPTO 可用且网格有有效三角形时能用"
        )
    n = int(points.shape[0])
    dev = points.device
    # kernel 对每个线程写满 result / face / sign / u / v / closest，distance 只在命中时写，
    # 所以 ``flt`` 预填 inf（SIMT 里不写 inf 字面量）。
    result = torch.empty(n, dtype=torch.uint8, device=dev)
    face32 = torch.empty(n, dtype=torch.int32, device=dev)
    closest = torch.empty(n, 3, dtype=torch.float32, device=dev)
    flt = torch.full((4, n), float("inf"), dtype=torch.float32, device=dev)
    if n:
        buf = buffers(mesh)
        kernel = _make_kernel(
            THREADS,
            n,
            int(mesh._num_valid),
            buf["num_faces"],
            buf["g_cell"],
            buf["g_ray"],
            int(buf["cdata"].numel()),
            int(buf["rdata"].numel()),
        )
        kernel[None, _workers(n, THREADS)](
            points.contiguous(),
            max_d.contiguous(),
            buf["vabc"],
            buf["valid_faces"],
            buf["coff"],
            buf["cdata"],
            buf["abc"],
            buf["lo"],
            buf["hi"],
            buf["roff"],
            buf["rdata"],
            buf["fp"],
            buf["axperm"],
            result,
            face32,
            closest,
            flt,
        )
        STATS["mesh_query_point"] += 1
    CALLS["query_point"] += 1
    sign, u, v, dist = flt.unbind(0)
    return MeshQueryPoint(result.to(torch.bool), sign, face32.to(torch.int64), u, v, closest, dist)


__all__ = ["CALLS", "MESH_SOURCE_SHA", "STATS", "THREADS", "block_budget", "buffers", "query_point"]
