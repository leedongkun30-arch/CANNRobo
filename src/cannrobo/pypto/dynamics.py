# SPDX-License-Identifier: Apache-2.0
"""RNEA 前向（逆动力学）的 PyPTO-Pro kernel（仅 npu 设备）+ 动力学组的公共分派层。

复刻上游 ``kernels/dynamics/rnea_forward_kernel.cuh``（辅助函数在 ``spatial_algebra.cuh``
与 ``rnea_helpers.cuh``）。空间代数约定、惯量编码、``forward_cache`` 布局、mimic 倍率与
外力投影的语义全部见 :mod:`cannrobo.backends.torch_ref.dynamics` 的模块 docstring，
这里只记实现。**本组算子没有 Metal 版设计稿**（Metal 侧没做逆动力学），所以是对着
``.cuh`` 直接写的，但沿用了运动学那组"每线程一个 batch 项、沿链串行、零原子"的分解。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 batch 项 ``b``，在线程内跑完整的三趟 RNEA
（根到叶算 ``v, a`` → 逐 link 算 ``f`` → 叶到根传力并抽取 ``tau``）。线程**只写自己那
一段** ``tau[b] / forward_cache[b]``，没有任何原子操作；``tau`` 的 mimic 累加顺序固定为
``reversed(order)``，与 ``torch_ref`` 的 ``index_add_``（按 entries 追加顺序）一致，
所以结果与 worker 数无关、逐次可复现。CUDA 版是 TPB 个线程协作一个 batch 项 +
``atomicAdd(tau)`` + warp 内归约，这里整条链串行、并行度全部来自 batch 轴。

**为什么不拆成三个 kernel**：三趟之间有真正的数据依赖（链方向的串行递推），拆开要么需要
跨 block 屏障（SIMT 没有），要么要多付 2 次启动（实测 40–90 µs，和本 kernel 的设备时间
同量级）。batch 轴在 ``batch_size >= 56 × threads`` 时就已经把 56 个 vector 核铺满。

**内存**：零 UB 占用（SIMT 直通 GM，不 ``make_tile`` / 不 ``pl.load``）。线程内的活跃字节约
50 个 fp32 寄存器（``R, p`` 12 + ``v, a`` 12 + ``I·v, I·a`` 12 + 临时）。``L × 6`` 的
wrench 塞不进寄存器，所以每个 link 的 ``v / a / f / R / p`` 写在一块**每线程独占**的 GM
暂存里，布局**刻意与 ``forward_cache`` 的 stride-32 版逐字相同**：

| 槽位 | 内容 |
|---|---|
| ``[0:6]`` | ``v`` |
| ``[6:12]`` | ``a``（含科氏项） |
| ``[12:18]`` | ``f``（已累加子树力） |
| ``[18:20]`` | 0 |
| ``[20:29]`` | ``R``（行主序） |
| ``[29:32]`` | ``p`` |

于是 ``save_for_backward and threads_per_batch > 1`` 这个主路径上**直接把调用方的
``forward_cache`` 当暂存用**：没有额外 buffer、没有拷贝、没有多余的 GM 写。
``stride == 20`` 时用内部暂存，最后多一个 ``L × 20`` 的拷贝循环；不保存时只用暂存。
**线程内对 GM 的写后读**（父 link 的 ``v/a``、子 link 累加到父的 ``f``）在 0.2.1 +
CANN 9.1.0 上实测正确，见 ``docs/pypto-notes.md``。

**没有任何运行时分支开关**：f_ext 的三种情形（没有 / 有但不投影 / 有且投影）统一成"投影"
一条路径——不投影时 ``ext_link_map[k] = k`` 且投影 CSR 为空，没有 f_ext 时喂一块
``(batch, 1, 6)`` 的常零 buffer 并让 ``ext_link_map`` 全 0。``stride == 20`` 的缓存拷贝用
``pl.range(0, 0)`` 的空循环关掉而不是用 ``if``。这样 kernel 里一个闭包 ``if`` 都没有，
也就不存在"闭包常量没被折叠"这一类风险（代价是没有 f_ext 时每 link 多 6 次 GM 读）。

**拓扑表**：和运动学那组一样打包成一块 int32 表 + 一块 fp32 表，段偏移是 Python 闭包常量
（SIMT 形参 shape 本来就是编译期常量），比"表头里存偏移"少一层间址。``level_starts /
level_links`` 的 maximal-chain 层级调度在**主机侧**展开成根到叶的 link 顺序 ``order``
（以及它的逆序），设备侧只剩 ``itab[off_order + oi]`` 一次查表——省掉 kernel 里的
``chain_map`` 游走，而且 ``tau`` 的累加顺序天然等于 ``torch_ref``。打包经 ``static_cache``
按源张量身份缓存，稳态下没有主机同步。

**特化**：SIMT 的 Tensor 形参必须是静态 shape（``pl.DYNAMIC`` 会被 ``pl.simt.launch`` 拒），
所以 ``(batch, L, D, f_ext 行数, 缓存 stride)`` 和两个开关都是闭包常量，按
:func:`functools.lru_cache` 缓存编译产物。

**数值**：fp32。``R, p`` 按上游 ``compute_local_Rp`` 的逐轴显式式子写（和
``torch_ref`` 的 ``c·1 + (1-c)aa^T + s·skew(a)`` 数学等价、但与 CUDA golden 的舍入一致）；
``I·u`` 用上游的高效式（``h = v_lin + ω×c``、``I·u = [Ic·ω + m(c×h); m·h]``）而不是
``torch_ref`` 的 6×6 矩阵乘，两者数学等价。**没有在"要不要 fma"上花时间**：CCE 默认就把
``a*b+c`` 收缩成 fma，与显式 ``pl.simt.fma`` 逐位相同，这个 DSL 写不出"不收缩"的乘加，
所以只能用容差判据（实测误差与 ``torch_ref`` 自己跑在 npu 上同量级，见 §8.4 那张表的读法）。

⚠️ **SIMT 里 ``pl.range`` 的循环下标是无符号 ``index``**：和它做减法得到的"负数"会回绕成巨大
正数，``if x < 0:`` 永不成立，而且**只有跨过 0 的那些项会错**。本 kernel 逐条查过：所有循环
下标（``oi`` / ``ri`` / ``b`` / ``j`` / ``ee`` / ``ci`` / ``cj``）只参与加法与乘法，没有一处
减法；唯一用到负数的是 ``sidx`` / ``jt``（固定 link 取 -1）与 ``parent``，它们全部来自
**int32 张量读**而不是循环下标，``>= 0`` 的判定在真实规模的分叉树用例上和 CPU 逐元素对齐
（用例里就有固定 link）。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR
（``get_soc_version() == 260``，平台描述符报 56 个 Vector 核）、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。别的工具链上必须重新验证。

⚠️ **本文件不能加 ``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，
``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数（症状是启动时
``TypeError: 'function' object is not subscriptable``）。
"""

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache

import torch

from cannrobo import pypto

#: 一个 block 的线程数。工作单元是 batch 项，数量级 10^1–10^4，所以要的是"把 block 铺到
#: 尽量多的核上"：``workers = min(56, ceil(batch / THREADS))``，THREADS 越小参与的核越多。
#: 和运动学那组同形（见 ``docs/pypto-notes.md`` §8.3），实测扫描见本组的笔记一节。
#: 基准脚本靠改这个模块级变量做扫描，所以它必须经 :func:`_make_kernel` 进 kernel 名
#: （源码哈希只覆盖 ``_build`` 的函数体，覆盖不到模块级全局——试点踩过一次）。
THREADS = 64

#: 旋转关节的类型起点（上游 ``kinematics_constants.h``；平移是 0/1/2）。
JOINT_X_ROT = 3

#: ``forward_cache`` 的两种 stride（上游 ``dynamics_constants.h``）。
CACHE_STRIDE = 20
CACHE_STRIDE_WITH_TRANSFORMS = 32

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 PyPTO。
STATS = {"rnea_forward": 0}

#: 入口调用次数。
CALLS = {"launch_rnea_forward": 0}


def _build(
    threads,
    batch,
    num_links,
    num_dof,
    fext_rows,
    cache_rows,
    cache_cols,
    copy_links,
    off_order,
    off_rorder,
    off_parent,
    off_isroot,
    off_jidx,
    off_sidx,
    off_jtype,
    off_extmap,
    off_extstart,
    off_extlink,
    int_len,
    off_fixed,
    off_scale,
    off_boff,
    off_mc,
    off_inert,
    off_grav,
    off_exttf,
    float_len,
):
    """造一个 RNEA 前向 kernel。所有参数都是编译期常量（Python int）。

    段偏移（``off_*``）由 :func:`_pack_tables` 算出，在这里当闭包常量用，所以 kernel 里
    读表是 ``itab[off_jtype + k]`` 这种一次间址，不需要先读表头。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        batch: ``batch_size``。
        num_links: link 数 ``L``。
        num_dof: 广义坐标数 ``D``。
        fext_rows: ``f_ext`` 的中间维（投影时是原 link 数，否则是 ``L``；无外力时 1）。
        cache_rows / cache_cols: stride-20 缓存拷贝的目标形状（不拷贝时 ``(1, 1)``）。
        copy_links: 缓存拷贝循环的上界，为 0 时整段不执行（替代闭包 ``if``）。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32

    @pl.simt.function(max_threads=threads)
    def body(itab, ftab, q, qd, qdd, f_ext, tau, cache, work):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for b in pl.range(start, batch, step):
            for j in pl.range(0, num_dof):
                tau[b, j] = 0.0

            # ======== 趟 1+2（根到叶）：局部变换、v、a，然后 f = I·a + v ×* (I·v) - f_ext
            # f 只依赖本 link 的 v/a，所以和趟 1 合成一个循环（上游拆开是为了让 TPB 个
            # 线程分摊 link，这里一个线程包一条链，合并能省一遍 GM 往返）。
            for oi in pl.range(0, num_links):
                k = itab[off_order + oi]

                # ---- compute_local_Rp：旋转关节 R = R_fix·R_axis(θ)，平移关节 p += R_fix[:,ax]·θ
                base = off_fixed + k * 12
                r00 = ftab[base]
                r01 = ftab[base + 1]
                r02 = ftab[base + 2]
                p0 = ftab[base + 3]
                r10 = ftab[base + 4]
                r11 = ftab[base + 5]
                r12 = ftab[base + 6]
                p1 = ftab[base + 7]
                r20 = ftab[base + 8]
                r21 = ftab[base + 9]
                r22 = ftab[base + 10]
                p2 = ftab[base + 11]

                sidx = itab[off_sidx + k]
                qe = 0.0
                qde = 0.0
                qdde = 0.0
                if sidx >= 0:
                    jj = itab[off_jidx + k]
                    mult = ftab[off_scale + k]
                    qe = mult * q[b, jj] + ftab[off_boff + k]
                    qde = mult * qd[b, jj]
                    qdde = mult * qdd[b, jj]

                jt = itab[off_jtype + k]
                if jt >= JOINT_X_ROT:
                    sn = pl.simt.sin(qe)
                    cs = pl.simt.cos(qe)
                    if jt == JOINT_X_ROT:
                        n01 = cs * r01 + sn * r02
                        n11 = cs * r11 + sn * r12
                        n21 = cs * r21 + sn * r22
                        r02 = cs * r02 - sn * r01
                        r12 = cs * r12 - sn * r11
                        r22 = cs * r22 - sn * r21
                        r01 = n01
                        r11 = n11
                        r21 = n21
                    elif jt == JOINT_X_ROT + 1:
                        n00 = cs * r00 - sn * r02
                        n10 = cs * r10 - sn * r12
                        n20 = cs * r20 - sn * r22
                        r02 = sn * r00 + cs * r02
                        r12 = sn * r10 + cs * r12
                        r22 = sn * r20 + cs * r22
                        r00 = n00
                        r10 = n10
                        r20 = n20
                    else:
                        n00 = cs * r00 + sn * r01
                        n10 = cs * r10 + sn * r11
                        n20 = cs * r20 + sn * r21
                        r01 = cs * r01 - sn * r00
                        r11 = cs * r11 - sn * r10
                        r21 = cs * r21 - sn * r20
                        r00 = n00
                        r10 = n10
                        r20 = n20
                elif jt >= 0:
                    if jt == 0:
                        p0 = p0 + r00 * qe
                        p1 = p1 + r10 * qe
                        p2 = p2 + r20 * qe
                    elif jt == 1:
                        p0 = p0 + r01 * qe
                        p1 = p1 + r11 * qe
                        p2 = p2 + r21 * qe
                    else:
                        p0 = p0 + r02 * qe
                        p1 = p1 + r12 * qe
                        p2 = p2 + r22 * qe

                work[b, k, 20] = r00
                work[b, k, 21] = r01
                work[b, k, 22] = r02
                work[b, k, 23] = r10
                work[b, k, 24] = r11
                work[b, k, 25] = r12
                work[b, k, 26] = r20
                work[b, k, 27] = r21
                work[b, k, 28] = r22
                work[b, k, 29] = p0
                work[b, k, 30] = p1
                work[b, k, 31] = p2

                # ---- v = X·v_parent（根为 0）、a = X·a_parent（根为 X·gravity）
                # spatial_Xv：X·[ω; v] = [R^T·ω; R^T·(v + ω×p)]
                if itab[off_isroot + k] != 0:
                    vw0 = 0.0
                    vw1 = 0.0
                    vw2 = 0.0
                    vl0 = 0.0
                    vl1 = 0.0
                    vl2 = 0.0
                    sw0 = ftab[off_grav]
                    sw1 = ftab[off_grav + 1]
                    sw2 = ftab[off_grav + 2]
                    sl0 = ftab[off_grav + 3]
                    sl1 = ftab[off_grav + 4]
                    sl2 = ftab[off_grav + 5]
                else:
                    pk = itab[off_parent + k]
                    uw0 = work[b, pk, 0]
                    uw1 = work[b, pk, 1]
                    uw2 = work[b, pk, 2]
                    ul0 = work[b, pk, 3]
                    ul1 = work[b, pk, 4]
                    ul2 = work[b, pk, 5]
                    t0 = ul0 + (uw1 * p2 - uw2 * p1)
                    t1 = ul1 + (uw2 * p0 - uw0 * p2)
                    t2 = ul2 + (uw0 * p1 - uw1 * p0)
                    vw0 = r00 * uw0 + r10 * uw1 + r20 * uw2
                    vw1 = r01 * uw0 + r11 * uw1 + r21 * uw2
                    vw2 = r02 * uw0 + r12 * uw1 + r22 * uw2
                    vl0 = r00 * t0 + r10 * t1 + r20 * t2
                    vl1 = r01 * t0 + r11 * t1 + r21 * t2
                    vl2 = r02 * t0 + r12 * t1 + r22 * t2
                    sw0 = work[b, pk, 6]
                    sw1 = work[b, pk, 7]
                    sw2 = work[b, pk, 8]
                    sl0 = work[b, pk, 9]
                    sl1 = work[b, pk, 10]
                    sl2 = work[b, pk, 11]
                g0 = sl0 + (sw1 * p2 - sw2 * p1)
                g1 = sl1 + (sw2 * p0 - sw0 * p2)
                g2 = sl2 + (sw0 * p1 - sw1 * p0)
                aw0 = r00 * sw0 + r10 * sw1 + r20 * sw2
                aw1 = r01 * sw0 + r11 * sw1 + r21 * sw2
                aw2 = r02 * sw0 + r12 * sw1 + r22 * sw2
                al0 = r00 * g0 + r10 * g1 + r20 * g2
                al1 = r01 * g0 + r11 * g1 + r21 * g2
                al2 = r02 * g0 + r12 * g1 + r22 * g2

                # ---- v[s] += q̇、a[s] += q̈、a += crm(v)·S q̇（motion_cross_S）
                # 六个分支逐字对应上游的 switch；SIMT 里没法用运行时下标读寄存器，
                # 而把 v/a 放 GM 再按 sidx 读写要多 8 次 GM 往返，所以展开成 if/elif。
                if sidx == 0:
                    vw0 = vw0 + qde
                    aw0 = aw0 + qdde
                    aw1 = aw1 + vw2 * qde
                    aw2 = aw2 - vw1 * qde
                    al1 = al1 + vl2 * qde
                    al2 = al2 - vl1 * qde
                elif sidx == 1:
                    vw1 = vw1 + qde
                    aw1 = aw1 + qdde
                    aw0 = aw0 - vw2 * qde
                    aw2 = aw2 + vw0 * qde
                    al0 = al0 - vl2 * qde
                    al2 = al2 + vl0 * qde
                elif sidx == 2:
                    vw2 = vw2 + qde
                    aw2 = aw2 + qdde
                    aw0 = aw0 + vw1 * qde
                    aw1 = aw1 - vw0 * qde
                    al0 = al0 + vl1 * qde
                    al1 = al1 - vl0 * qde
                elif sidx == 3:
                    vl0 = vl0 + qde
                    al0 = al0 + qdde
                    al1 = al1 + vw2 * qde
                    al2 = al2 - vw1 * qde
                elif sidx == 4:
                    vl1 = vl1 + qde
                    al1 = al1 + qdde
                    al0 = al0 - vw2 * qde
                    al2 = al2 + vw0 * qde
                elif sidx == 5:
                    vl2 = vl2 + qde
                    al2 = al2 + qdde
                    al0 = al0 + vw1 * qde
                    al1 = al1 - vw0 * qde

                work[b, k, 0] = vw0
                work[b, k, 1] = vw1
                work[b, k, 2] = vw2
                work[b, k, 3] = vl0
                work[b, k, 4] = vl1
                work[b, k, 5] = vl2
                work[b, k, 6] = aw0
                work[b, k, 7] = aw1
                work[b, k, 8] = aw2
                work[b, k, 9] = al0
                work[b, k, 10] = al1
                work[b, k, 11] = al2

                # ---- f = I·a + v ×* (I·v) - f_ext（spatial_inertia_times_vec 的高效式）
                mb = off_mc + 4 * k
                cx = ftab[mb]
                cy = ftab[mb + 1]
                cz = ftab[mb + 2]
                mass = ftab[mb + 3]
                ib = off_inert + 6 * k
                ixx = ftab[ib]
                iyy = ftab[ib + 1]
                izz = ftab[ib + 2]
                ixy = ftab[ib + 3]
                ixz = ftab[ib + 4]
                iyz = ftab[ib + 5]

                ha0 = al0 + aw1 * cz - aw2 * cy
                ha1 = al1 + aw2 * cx - aw0 * cz
                ha2 = al2 + aw0 * cy - aw1 * cx
                ia3 = mass * ha0
                ia4 = mass * ha1
                ia5 = mass * ha2
                ia0 = (ixx * aw0 + ixy * aw1 + ixz * aw2) + mass * (cy * ha2 - cz * ha1)
                ia1 = (ixy * aw0 + iyy * aw1 + iyz * aw2) + mass * (cz * ha0 - cx * ha2)
                ia2 = (ixz * aw0 + iyz * aw1 + izz * aw2) + mass * (cx * ha1 - cy * ha0)

                hv0 = vl0 + vw1 * cz - vw2 * cy
                hv1 = vl1 + vw2 * cx - vw0 * cz
                hv2 = vl2 + vw0 * cy - vw1 * cx
                iv3 = mass * hv0
                iv4 = mass * hv1
                iv5 = mass * hv2
                iv0 = (ixx * vw0 + ixy * vw1 + ixz * vw2) + mass * (cy * hv2 - cz * hv1)
                iv1 = (ixy * vw0 + iyy * vw1 + iyz * vw2) + mass * (cz * hv0 - cx * hv2)
                iv2 = (ixz * vw0 + iyz * vw1 + izz * vw2) + mass * (cx * hv1 - cy * hv0)

                # force_cross(v, I·v)
                x0 = -vw2 * iv1 + vw1 * iv2 - vl2 * iv4 + vl1 * iv5
                x1 = vw2 * iv0 - vw0 * iv2 + vl2 * iv3 - vl0 * iv5
                x2 = -vw1 * iv0 + vw0 * iv1 - vl1 * iv3 + vl0 * iv4
                x3 = -vw2 * iv4 + vw1 * iv5
                x4 = vw2 * iv3 - vw0 * iv5
                x5 = -vw1 * iv3 + vw0 * iv4

                # 外力：统一走"投影"路径。不投影时 ext_link_map[k] = k 且 CSR 为空；
                # 没有外力时 f_ext 是一块常零 buffer 且 ext_link_map 全 0。
                ol = itab[off_extmap + k]
                e0 = f_ext[b, ol, 0]
                e1 = f_ext[b, ol, 1]
                e2 = f_ext[b, ol, 2]
                e3 = f_ext[b, ol, 3]
                e4 = f_ext[b, ol, 4]
                e5 = f_ext[b, ol, 5]
                for ee in pl.range(itab[off_extstart + k], itab[off_extstart + k + 1]):
                    fl = itab[off_extlink + ee]
                    tb = off_exttf + fl * 12
                    y0 = f_ext[b, fl, 0]
                    y1 = f_ext[b, fl, 1]
                    y2 = f_ext[b, fl, 2]
                    y3 = f_ext[b, fl, 3]
                    y4 = f_ext[b, fl, 4]
                    y5 = f_ext[b, fl, 5]
                    # spatial_XTf：X^T·f = [R·n + p×(R·f_lin); R·f_lin]
                    w0 = ftab[tb] * y3 + ftab[tb + 1] * y4 + ftab[tb + 2] * y5
                    w1 = ftab[tb + 3] * y3 + ftab[tb + 4] * y4 + ftab[tb + 5] * y5
                    w2 = ftab[tb + 6] * y3 + ftab[tb + 7] * y4 + ftab[tb + 8] * y5
                    z0 = ftab[tb] * y0 + ftab[tb + 1] * y1 + ftab[tb + 2] * y2
                    z1 = ftab[tb + 3] * y0 + ftab[tb + 4] * y1 + ftab[tb + 5] * y2
                    z2 = ftab[tb + 6] * y0 + ftab[tb + 7] * y1 + ftab[tb + 8] * y2
                    q0 = ftab[tb + 9]
                    q1 = ftab[tb + 10]
                    q2 = ftab[tb + 11]
                    e0 = e0 + (z0 + (q1 * w2 - q2 * w1))
                    e1 = e1 + (z1 + (q2 * w0 - q0 * w2))
                    e2 = e2 + (z2 + (q0 * w1 - q1 * w0))
                    e3 = e3 + w0
                    e4 = e4 + w1
                    e5 = e5 + w2

                work[b, k, 12] = ia0 + x0 - e0
                work[b, k, 13] = ia1 + x1 - e1
                work[b, k, 14] = ia2 + x2 - e2
                work[b, k, 15] = ia3 + x3 - e3
                work[b, k, 16] = ia4 + x4 - e4
                work[b, k, 17] = ia5 + x5 - e5
                work[b, k, 18] = 0.0
                work[b, k, 19] = 0.0

            # ======== 趟 3（叶到根）：τ_j += scale·f[s]，f_parent += X^T·f
            for ri in pl.range(0, num_links):
                k = itab[off_rorder + ri]
                sidx = itab[off_sidx + k]
                if sidx >= 0:
                    jj = itab[off_jidx + k]
                    tau[b, jj] = tau[b, jj] + ftab[off_scale + k] * work[b, k, 12 + sidx]
                if itab[off_isroot + k] == 0:
                    pk = itab[off_parent + k]
                    n0 = work[b, k, 12]
                    n1 = work[b, k, 13]
                    n2 = work[b, k, 14]
                    m0 = work[b, k, 15]
                    m1 = work[b, k, 16]
                    m2 = work[b, k, 17]
                    c00 = work[b, k, 20]
                    c01 = work[b, k, 21]
                    c02 = work[b, k, 22]
                    c10 = work[b, k, 23]
                    c11 = work[b, k, 24]
                    c12 = work[b, k, 25]
                    c20 = work[b, k, 26]
                    c21 = work[b, k, 27]
                    c22 = work[b, k, 28]
                    d0 = work[b, k, 29]
                    d1 = work[b, k, 30]
                    d2 = work[b, k, 31]
                    w0 = c00 * m0 + c01 * m1 + c02 * m2
                    w1 = c10 * m0 + c11 * m1 + c12 * m2
                    w2 = c20 * m0 + c21 * m1 + c22 * m2
                    z0 = c00 * n0 + c01 * n1 + c02 * n2
                    z1 = c10 * n0 + c11 * n1 + c12 * n2
                    z2 = c20 * n0 + c21 * n1 + c22 * n2
                    work[b, pk, 12] = work[b, pk, 12] + (z0 + (d1 * w2 - d2 * w1))
                    work[b, pk, 13] = work[b, pk, 13] + (z1 + (d2 * w0 - d0 * w2))
                    work[b, pk, 14] = work[b, pk, 14] + (z2 + (d0 * w1 - d1 * w0))
                    work[b, pk, 15] = work[b, pk, 15] + w0
                    work[b, pk, 16] = work[b, pk, 16] + w1
                    work[b, pk, 17] = work[b, pk, 17] + w2

            # ======== stride == 20 的 forward_cache：把暂存的前 20 个槽位搬过去。
            # ``copy_links`` 为 0 时这是个空循环（``pl.range(0, 0)`` 实测直接走过去），
            # 所以不需要闭包 ``if``，也就没有"常量没被折叠"的风险。
            for ci in pl.range(0, copy_links):
                crow = b * num_links + ci
                for cj in pl.range(0, 20):
                    cache[crow, cj] = work[b, ci, cj]

    @pl.jit(
        name=f"curobo_rnea_fwd_{_SHA}_t{threads}_b{batch}L{num_links}D{num_dof}"
        f"_{_shape_tag(locals())}"
    )
    def kernel(
        itab: pl.Tensor[[int_len], int32],
        ftab: pl.Tensor[[float_len], fp32],
        q: pl.Tensor[[batch, num_dof], fp32],
        qd: pl.Tensor[[batch, num_dof], fp32],
        qdd: pl.Tensor[[batch, num_dof], fp32],
        f_ext: pl.Tensor[[batch, fext_rows, 6], fp32],
        tau: pl.Tensor[[batch, num_dof], fp32],
        cache: pl.Tensor[[cache_rows, cache_cols], fp32],
        work: pl.Tensor[[batch, num_links, 32], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(itab, ftab, q, qd, qdd, f_ext, tau, cache, work),
            )

    return kernel


def _shape_tag(scope):
    """把影响 codegen 的全部闭包常量压成 12 位十六进制，戳进 kernel 名。

    PyPTO 的构建缓存按 kernel 名做 key（DSL 限制 II-12），而
    :func:`cannrobo.pypto.source_sha` 只覆盖 ``_build`` 的函数体，覆盖不到形状与段偏移。

    Args:
        scope: ``_build`` 里的 ``locals()``（只取 int / bool，跳过 DSL 对象）。
    """
    # 用 ``type(v) in`` 而不是 ``isinstance``：DSL 的 DType 可能是 IntEnum，混进来会让
    # 同一份 kernel 在不同 pypto 版本下得到不同的名字。
    items = sorted(
        (k, v) for k, v in scope.items() if type(v) in (int, bool) and not k.startswith("_")
    )
    return hashlib.sha256(repr(items).encode()).hexdigest()[:12]


#: ``_build`` 的实际源码哈希，戳进 kernel 名里：改了函数体自动等于换了一个 kernel。
#: ⚠️ 它**不覆盖**模块级全局（:data:`THREADS`）和形状，所以那些必须另外出现在名字里。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行，否则 :func:`assert_fresh` 报错。
RNEA_FORWARD_SOURCE_SHA = "00acfbdc4db4aaae"

pypto.register("rnea_forward", _build, RNEA_FORWARD_SOURCE_SHA)
# 在**导入期**校验一次，不是每次调用：``assert_fresh`` 要 ``inspect.getsource`` + sha256，
# 实测 1.6 ms/次，放进调用路径会把几百 µs 的调用变成 ms 级（试点踩过）。
pypto.assert_fresh("rnea_forward")

_make_kernel = lru_cache(maxsize=32)(_build)


# --------------------------------------------------------------------------------------
# 拓扑表打包（本模块与 dynamics_* 的其余 kernel 共用）
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DynTables:
    """打包好的拓扑表（npu 上两块连续张量）与各段的编译期偏移。

    Attributes:
        itab: int32 表，依次是 ``order`` / ``rorder`` / ``parent`` / ``isroot`` /
            ``jidx`` / ``sidx`` / ``jtype`` / ``ext_map`` / ``ext_starts`` / ``ext_links``。
        ftab: fp32 表，依次是 ``fixed_transforms (12L)`` / ``scale (L)`` / ``offset (L)`` /
            ``link_masses_com (4L)`` / ``link_inertias (6L)`` / ``gravity (6)`` /
            ``external_force_transforms (12·n)``。
        offsets: 段名 -> 元素偏移，全是 Python int，当闭包常量用。
        order: 根到叶的 link 顺序（主机侧，给其余 kernel 复用）。
    """

    itab: torch.Tensor
    ftab: torch.Tensor
    offsets: dict
    order: list


def _pack_tables(
    device,
    num_links,
    num_dof,
    fixed_transforms,
    link_masses_com,
    link_inertias,
    joint_map_type,
    joint_map,
    link_map,
    joint_offset_map,
    level_starts,
    level_links,
    gravity,
    all_movable,
    direct_joints,
    ext_link_map=None,
    ext_starts=None,
    ext_links=None,
    ext_transforms=None,
    project=False,
    fext_rows=1,
):
    """把拓扑表打包成 :class:`DynTables`（两块张量 + 编译期段偏移）。

    ``sidx`` 的取值即上游 ``get_s_index``（旋转 ``jtype-3``、平移 ``3+jtype``），不可动的
    link 取 -1——kernel 用 ``sidx >= 0`` 当"可动"判据，所以这里必须保证两者等价。
    ``all_movable`` 且某个 link 的 ``joint_map_type`` 为 -1 时 ``get_s_index`` 会返回 -1，
    而 ``torch_ref`` 的 ``unit_spatial(-1, ...)`` 实际写的是 ``e[5]``，这里照它取 5。

    ``project`` 为假时 ``ext_map[k] = k``、投影 CSR 全 0，于是 kernel 的"投影"路径退化成
    "直接读 ``f_ext[b, k]``"；没有外力时调用方喂一块常零 buffer 并让 ``ext_map`` 全 0。

    Raises:
        RuntimeError: 表长度 / 下标范围 / 拓扑序不对。
    """
    from cannrobo.backends.torch_ref._spatial import chain_schedule, s_index

    def ints(tensor):
        return tensor.detach().to("cpu", torch.int64).reshape(-1).tolist()

    jtype = ints(joint_map_type)
    if len(jtype) != num_links:
        raise RuntimeError(
            f"cannrobo.pypto.dynamics: joint_map_type 长 {len(jtype)}，"
            f"与 link 数 {num_links} 不符"
        )
    parents = ints(link_map)
    if len(parents) != num_links:
        raise RuntimeError(
            f"cannrobo.pypto.dynamics: link_map 长 {len(parents)}，与 link 数 {num_links} 不符"
        )

    if direct_joints:
        jidx = list(range(num_links))
        scale = [1.0] * num_links
        boff = [0.0] * num_links
    else:
        jidx = ints(joint_map)
        if len(jidx) != num_links:
            raise RuntimeError(
                f"cannrobo.pypto.dynamics: joint_map 长 {len(jidx)}，"
                f"与 link 数 {num_links} 不符"
            )
        jo = joint_offset_map.detach().to("cpu", torch.float32).reshape(-1)
        if jo.numel() != 2 * num_links:
            raise RuntimeError(
                f"cannrobo.pypto.dynamics: joint_offset_map 元素数 {jo.numel()}，"
                f"需要 {2 * num_links}"
            )
        jo = jo.reshape(num_links, 2)
        scale = jo[:, 0].tolist()
        boff = jo[:, 1].tolist()

    movable = [bool(all_movable or (jtype[k] != -1 and jidx[k] >= 0)) for k in range(num_links)]
    sidx = []
    for k in range(num_links):
        if not movable[k]:
            sidx.append(-1)
            continue
        if jidx[k] < 0 or jidx[k] >= num_dof:
            raise RuntimeError(
                f"cannrobo.pypto.dynamics: link {k} 可动但 joint_map[{k}] = {jidx[k]} "
                f"不在 [0, {num_dof}) 里"
            )
        s = s_index(jtype[k])
        sidx.append(5 if s < 0 else s)

    order = chain_schedule(level_starts, level_links, link_map)
    if sorted(order) != list(range(num_links)):
        raise RuntimeError(
            "cannrobo.pypto.dynamics: level_starts/level_links 展开出的 link 顺序不是 "
            f"0..{num_links - 1} 的排列（得到 {len(order)} 项）"
        )
    for pos, k in enumerate(order):
        pk = parents[k]
        if not (pk < 0 or pk == k) and order.index(pk) >= pos:
            raise RuntimeError(
                f"cannrobo.pypto.dynamics: link {k} 的父 {pk} 在展开顺序里不在它前面"
            )

    isroot = [1 if (parents[k] < 0 or parents[k] == k) else 0 for k in range(num_links)]
    parent_safe = [max(parents[k], 0) for k in range(num_links)]

    empty_i = torch.zeros(0, dtype=torch.int64)
    if project:
        ext_map = ints(ext_link_map)
        ext_off = ints(ext_starts)[: num_links + 1]
        ext_idx = ints(ext_links)
        if len(ext_map) != num_links or len(ext_off) != num_links + 1:
            raise RuntimeError(
                "cannrobo.pypto.dynamics: external_force_link_map / _starts 长度与 link 数不符"
            )
        bad = [v for v in ext_map + ext_idx if v < 0 or v >= fext_rows]
        if bad:
            raise RuntimeError(
                f"cannrobo.pypto.dynamics: 外力 link 下标 {bad[0]} 不在 [0, {fext_rows}) 里"
            )
        if any(ext_off[i + 1] < ext_off[i] for i in range(num_links)):
            raise RuntimeError("cannrobo.pypto.dynamics: external_force_starts 必须单调不减")
        if ext_off[-1] > len(ext_idx):
            raise RuntimeError("cannrobo.pypto.dynamics: external_force_starts 越过 _links 末尾")
        ext_idx_t = torch.tensor(ext_idx, dtype=torch.int64) if ext_idx else empty_i
    else:
        ext_map = [k if k < fext_rows else 0 for k in range(num_links)]
        ext_off = [0] * (num_links + 1)
        ext_idx_t = empty_i

    sections = [
        ("order", torch.tensor(order, dtype=torch.int64)),
        ("rorder", torch.tensor(order[::-1], dtype=torch.int64)),
        ("parent", torch.tensor(parent_safe, dtype=torch.int64)),
        ("isroot", torch.tensor(isroot, dtype=torch.int64)),
        ("jidx", torch.tensor([max(v, 0) for v in jidx], dtype=torch.int64)),
        ("sidx", torch.tensor(sidx, dtype=torch.int64)),
        ("jtype", torch.tensor(jtype, dtype=torch.int64)),
        ("extmap", torch.tensor(ext_map, dtype=torch.int64)),
        ("extstart", torch.tensor(ext_off, dtype=torch.int64)),
        ("extlink", ext_idx_t),
    ]
    offsets = {}
    cursor = 0
    for name, section in sections:
        offsets[name] = cursor
        cursor += section.numel()
    itab = torch.cat([s for _, s in sections]).to(torch.int32)

    def floats(tensor, numel, name):
        flat = tensor.detach().to("cpu", torch.float32).reshape(-1)
        if flat.numel() < numel:
            raise RuntimeError(
                f"cannrobo.pypto.dynamics: {name} 元素数 {flat.numel()}，需要 {numel}"
            )
        return flat[:numel]

    fixed = floats(fixed_transforms, num_links * 12, "fixed_transforms")
    mc = floats(link_masses_com, num_links * 4, "link_masses_com")
    inert_full = floats(link_inertias, num_links * 8, "link_inertias").reshape(num_links, 8)
    inert = inert_full[:, :6].reshape(-1).contiguous()
    grav = floats(gravity, 6, "gravity")
    if project:
        ext_tf = floats(
            ext_transforms,
            12 * (int(ext_transforms.numel()) // 12),
            "external_force_transforms",
        )
    else:
        ext_tf = torch.zeros(0, dtype=torch.float32)

    fsections = [
        ("fixed", fixed),
        ("scale", torch.tensor(scale, dtype=torch.float32)),
        ("boff", torch.tensor(boff, dtype=torch.float32)),
        ("mc", mc),
        ("inert", inert),
        ("grav", grav),
        ("exttf", ext_tf),
    ]
    cursor = 0
    for name, section in fsections:
        offsets[name] = cursor
        cursor += section.numel()
    ftab = torch.cat([s for _, s in fsections])

    return DynTables(
        itab.contiguous().to(device), ftab.contiguous().to(device), offsets, order
    )


# --------------------------------------------------------------------------------------
# 张量检查与暂存（与 :mod:`cannrobo.pypto.kinematics` 同构）
# --------------------------------------------------------------------------------------

#: 暂存 / 哑形参 buffer（只增不减）。SIMT 的形参 shape 是编译期常量，元素数必须**精确**
#: 匹配，所以按 (名字, 形状, dtype, 设备) 做 key，**缓存的是已经 reshape 好的张量**：
#: 每次调用再 ``.view()`` 一次就是一次 aten 派发（npu 上 2–3 µs）。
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
            是为了让"调用方传了个奇怪的视图"立刻可见。
    """
    if tensor.device.type != "npu":
        raise RuntimeError(
            f"cannrobo.pypto.dynamics: {name} 必须在 npu 上，现在是 {tensor.device}"
        )
    if tensor.dtype != torch.float32:
        raise RuntimeError(
            f"cannrobo.pypto.dynamics: {name} 的 dtype 应为 float32，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.pypto.dynamics: {name} 必须是连续张量")
    total = tensor.numel()
    if total < numel:
        raise RuntimeError(
            f"cannrobo.pypto.dynamics: {name} 只有 {total} 个元素，至少需要 {numel}"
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


# --------------------------------------------------------------------------------------
# 公共入口
# --------------------------------------------------------------------------------------


def rnea_forward_pypto(
    tau,
    q,
    qd,
    qdd,
    fixed_transforms,
    link_masses_com,
    link_inertias,
    joint_map_type,
    joint_map,
    link_map,
    joint_offset_map,
    gravity,
    level_starts,
    level_links,
    forward_cache,
    batch_size,
    num_links,
    num_dof,
    threads_per_batch=1,
    all_movable=False,
    direct_joints=False,
    external_force_link_map=None,
    external_force_starts=None,
    external_force_links=None,
    external_force_transforms=None,
    num_original_links=None,
    project_external_forces=False,
    f_ext=None,
    save_for_backward=True,
):
    """一次启动算完 RNEA 前向，原地写 ``tau``（全量覆盖）与可选的 ``forward_cache``。

    参数语义与 :func:`cannrobo.backends.torch_ref.dynamics.launch_rnea_forward` 完全一致
    （``chain_map`` / ``n_levels`` 由 ``level_starts`` / ``level_links`` 蕴含，这里不要）。
    ``threads_per_batch`` 只决定 ``forward_cache`` 的 stride（1 -> 20，否则 32 并附带
    ``R, p``），不影响数值。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不在 npu 上 / dtype 不对 / 不连续 / 太小。
    """
    if batch_size <= 0 or num_dof <= 0 or num_links <= 0:
        return
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.dynamics: PyPTO-Pro 不可用")

    from cannrobo.backends.torch_ref._math import static_cache

    device = q.device
    project = bool(project_external_forces) and f_ext is not None
    n_orig = num_links if num_original_links is None else int(num_original_links)
    if f_ext is None:
        fext_rows = 1
    else:
        fext_rows = n_orig if project else num_links

    sources = [
        fixed_transforms,
        link_masses_com,
        link_inertias,
        joint_map_type,
        link_map,
        level_starts,
        level_links,
        gravity,
    ]
    if not direct_joints:
        sources += [joint_map, joint_offset_map]
    if project:
        sources += [
            external_force_link_map,
            external_force_starts,
            external_force_links,
            external_force_transforms,
        ]
    tables = static_cache(
        f"pypto_rnea_tables:{num_links}:{num_dof}:{int(all_movable)}:{int(direct_joints)}"
        f":{int(project)}:{fext_rows}",
        tuple(sources),
        lambda: _pack_tables(
            device,
            num_links,
            num_dof,
            fixed_transforms,
            link_masses_com,
            link_inertias,
            joint_map_type,
            joint_map,
            link_map,
            joint_offset_map,
            level_starts,
            level_links,
            gravity,
            bool(all_movable),
            bool(direct_joints),
            ext_link_map=external_force_link_map,
            ext_starts=external_force_starts,
            ext_links=external_force_links,
            ext_transforms=external_force_transforms,
            project=project,
            fext_rows=fext_rows,
        ),
    )

    numel_q = batch_size * num_dof
    q2 = _in(q, "q", numel_q, (batch_size, num_dof))
    qd2 = _in(qd, "qd", numel_q, (batch_size, num_dof))
    qdd2 = _in(qdd, "qdd", numel_q, (batch_size, num_dof))
    tau2 = _out(tau, "tau", numel_q, (batch_size, num_dof))

    if f_ext is None:
        # 常零 buffer：让 kernel 的外力路径无条件可走（见模块 docstring）。
        fe = _scratch("fext_zero", (batch_size, 1, 6), torch.float32, device, zero=True)
    else:
        fe = _in(f_ext, "f_ext", batch_size * fext_rows * 6, (batch_size, fext_rows, 6))

    stride = CACHE_STRIDE_WITH_TRANSFORMS if threads_per_batch > 1 else CACHE_STRIDE
    save = bool(save_for_backward)
    work_shape = (batch_size, num_links, CACHE_STRIDE_WITH_TRANSFORMS)
    work_numel = batch_size * num_links * CACHE_STRIDE_WITH_TRANSFORMS
    if save and stride == CACHE_STRIDE_WITH_TRANSFORMS:
        # 主路径：暂存布局就是 stride-32 的缓存布局，直接写调用方的 buffer。
        work = _out(forward_cache, "forward_cache", work_numel, work_shape)
        cache = _scratch("cache_dummy", (1, 1), torch.float32, device, zero=True)
        copy_links = 0
    else:
        work = _scratch("work", work_shape, torch.float32, device)
        if save:
            cache = _out(
                forward_cache,
                "forward_cache",
                batch_size * num_links * CACHE_STRIDE,
                (batch_size * num_links, CACHE_STRIDE),
            )
            copy_links = num_links
        else:
            cache = _scratch("cache_dummy", (1, 1), torch.float32, device, zero=True)
            copy_links = 0

    off = tables.offsets
    threads = THREADS
    kernel = _make_kernel(
        threads,
        batch_size,
        num_links,
        num_dof,
        fext_rows if f_ext is not None else 1,
        int(cache.shape[0]),
        int(cache.shape[1]),
        copy_links,
        off["order"],
        off["rorder"],
        off["parent"],
        off["isroot"],
        off["jidx"],
        off["sidx"],
        off["jtype"],
        off["extmap"],
        off["extstart"],
        off["extlink"],
        int(tables.itab.numel()),
        off["fixed"],
        off["scale"],
        off["boff"],
        off["mc"],
        off["inert"],
        off["grav"],
        off["exttf"],
        int(tables.ftab.numel()),
    )
    kernel[None, _workers(batch_size, threads)](
        tables.itab, tables.ftab, q2, qd2, qdd2, fe, tau2, cache, work
    )
    STATS["rnea_forward"] += 1
    CALLS["launch_rnea_forward"] += 1


__all__ = [
    "CACHE_STRIDE",
    "CACHE_STRIDE_WITH_TRANSFORMS",
    "CALLS",
    "RNEA_FORWARD_SOURCE_SHA",
    "STATS",
    "THREADS",
    "DynTables",
    "block_budget",
    "rnea_forward_pypto",
]
