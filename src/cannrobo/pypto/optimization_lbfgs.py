# SPDX-License-Identifier: Apache-2.0
"""L-BFGS two-loop step 的 PyPTO-Pro kernel（仅 npu 设备）。

复刻上游 ``kernel_lbfgs_step_circular``（``kernels/optimization/lbfgs/lbfgs_step_kernel.cuh``），
设计稿是 :mod:`cannrobo.metal.optimization` 的 ``lbfgs_step``。环形 history buffer 的约定、
``gamma`` 的几种取法、``line_search_status == 5`` 的跳过语义，完整说明见
:func:`cannrobo.backends.torch_ref.optimization.launch_lbfgs_step` 与
:mod:`cannrobo.backends.torch_ref.optimization` 的模块 docstring。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 block 负责**一个 batch**，block 里的 ``THREADS = 32`` 个线程沿变量维
``v_dim`` 展开；history 维 ``history_m`` 仍然串行（two-loop recursion 在 history 维本来就是
串行的，第 i 轮的 ``work`` 依赖第 i-1 轮）。

⚠️ **这一版推翻了上一版的工作单元划分，因为上一版的前提是错的。** 上一版写的是"一个线程
一个 batch，并行度来自 batch 维（franka 真实规模 32）"。实测三个负载实际调用的形状是：

| 负载 | B | M | D | 次/轮 | ms/次（旧 kernel） |
|---|---:|---:|---:|---:|---:|
| ``mpc_step`` | **1** | 27 | 112 | 200 | 0.733 |
| ``plan_pose_timeopt`` | **4** | 26 | 112 | 75 | 0.933 |
| ``plan_pose_mesh`` | **4** | 26 | 112 | 100 | 0.985 |

**没有一个负载是 B=32 或 D=7**（那两个数字来自 §9.7 的合成基准，不是真实调用）。
B=4 时 ``workers(4, 32) == 1``，四条轨迹挤在同一个 block 里，所以 56 个核只用到 1 个，
而且 B=4 反而比 B=1 更慢。D=112 才是真实规模，这正好是可以沿变量维展开的那一维。

**``THREADS`` 必须是 32——这不是扫参扫出来的最优点，而是一道台阶。** 每次调用需要
``2M+3 ≈ 57`` 次跨线程归约，所以成败全看一次归约（含屏障）要多少时间。实测
（``docs/pypto-notes.md`` §16.2，骨架 kernel，M=27 D=112）：

| ``THREADS`` | 32 | 64 | 128 |
|---|---:|---:|---:|
| 一次归约的开销 | **0.43 µs** | 2.98 µs | 5.64 µs |
| 骨架总时间 (B=1) | **113.9 µs** | 237.2 µs | 372.1 µs |

**一个 warp 之内 ``syncthreads`` 几乎不要钱，跨 warp 就要 1.5 µs 一次**；57 次归约把
T≥64 的收益全吃掉。元素级循环反过来是越宽越好（T=128 的无归约下界是 50.7 µs
vs T=32 的 89.2 µs），但归约占主导，所以取 32。

**归约结果由每个线程独立算出。** 旧版和线搜索一样，先写每线程的分段和，再由 0 号线程
顺序合并并写回，最后全体读结果。第一个屏障等上轮读完，第二个等分段和写完，第三个
等 0 号线程写完结果。现在保留前两个屏障，所有线程按相同的 lane 顺序取数并合并，
结果直接留在本线程。没有线程覆盖刚写入的分段和，因此无需第三个屏障。下次复用
同一段暂存前仍要等上次所有读者完成，不能依赖 warp 锁步。见 ``docs/perf.md`` 昇腾第二十轮。

``partial`` 每个 batch 仍用两段共 256 字节的 GM 暂存。合并时每段最多先读 32 个 fp32
标量，再按原顺序求和，``ss`` 和 ``yy`` 分别合并。求和可略去没有变量的末尾线程，
它们的累加器始终为 0。步长缩放的最大值保留全部线程和原有比较顺序。

**一遍元素循环也要钱：axpy 和下一次点积合成一遍。** 把归约数压到 `2M+3` 之后，剩下的
一半时间是元素级循环本身——`D=112`、`THREADS=32` 下一遍（读两个向量、写一个）约 0.26 µs
（§16.3 那张表的"不归约下界" 29 µs ÷ 108 遍）。two-loop 的原始写法每个 offset 要两遍：
先 `work·s` 的点积，归约出 `alpha` 之后再 `work -= alpha·y` 的 axpy。但 **offset o 的 axpy
和 offset o+1 的点积访问的是同一批 `work` 元素、而且在同一个线程里**，所以可以写成一遍：

```
w = fma(-alpha_prev, y_prev[i], work[i]);  work[i] = w;  mine = fma(w, s_cur[i], mine)
```

两轮各省 `M-1` 遍，再把"第一轮尾 axpy + `work *= gamma` + 第二轮首个点积"合成一遍，
元素遍数 **115 → 61**。**逐位不变**：同一条 `madd`、同一条 lane 分段求和顺序，
只是把 `work` 的一次存回-读回换成寄存器直传（fp32 存回再读回是精确的）。
代价是两轮各多一个 `offset == 0` 的分支（线程一致，不是逐元素分支）和两个循环携带的标量。

和线搜索一样**不复刻 CUDA 的 shuffle 归约树**：``torch_ref`` 用朴素 ``torch.sum`` 的
two-loop 已经通过 parity，说明求和顺序差异在容差内。实测这一版**比上一版更准**：
对 float64 真值，``partial_history`` 用例上旧版（一条 0..D-1 的 fma 链）相对误差 5.3e-3、
新版（32 个 lane 的分段和再按 lane 序合并）4.6e-3——分段和本来就比一条长链条件数好。
验算方法见 ``docs/pypto-notes.md`` §16.3。

**`work` 驻寄存器，body 是生成的。** 合并遍数之后每个 offset 每元素还剩 4 次 GM 访问
（读 `work`、读 `y`、写 `work`、读 `s`），其中两次是 `work` 自己。而 `work` 只有 D 个 fp32、
是纯 scratch（没有调用方读它），`THREADS = 32` 下每线程只占 `slots = ceil(D / 32)` 格——
**完全可以驻寄存器**，那样每 offset 只剩读 `s`、读 `y` 两次。按实测的 **24 ns / 次 GM 元素访问**
（`perf.md` 第十二轮校出来的）算：`53 offset × 3.5 元素 × 2 次 ≈ 8.8 µs/次调用`。

PyPTO 没有线程局部数组（§3），所以槽位只能是**展开的具名标量** `w0..w{slots-1}`；
而槽位个数随 `v_dim` 变，所以 body 整体**由生成器产出**（办法同
:mod:`cannrobo.pypto.lm_solve`：`exec` + 塞 `linecache` 让解析器取得到源码）。
生成器里元素级的那几处各只写一个模板，`{w}` / `{t}` / `{i}` 三个占位符按形态展开成
寄存器槽位或 `work[base + i]`，所以**元素级逻辑只有一份**，`slots > _SLOT_MAX` 时
出的就是驻寄存器之前那一版的 GM 循环、行为一个字节不变。

**仍然逐位不变。** 展开的顺序和 `pl.range(tid, D, THREADS)` 的迭代顺序一样
（slot k ↔ `i = tid + k·THREADS`），所以 `mine` 的累加顺序、`partial` 的合并顺序、
每一条 `madd` 都没动。`D` 不是 `THREADS` 整数倍时最后一格带 `if tid < D % THREADS` 守卫,
正好对应原来那条循环在后面几个线程上少转一圈。

**GM 暂存三块**（SIMT 直通 GM 路线下没有线程局部数组、也没有 shared memory）：

- ``work``，``(batch, v_dim)`` fp32——two-loop 的工作向量，对应 CUDA 的寄存器数组
  ``work[ITEMS]``。**``slots <= _SLOT_MAX`` 时这块不被 kernel 碰**（工作向量驻寄存器，
  见上一节），但形参和 scratch 仍然保留：这样 ``launch_lbfgs_step`` 不用跟着
  ``v_dim`` 分两套参数表，代价只是一块用不到的 GM；
- ``alpha``，``(batch, history_m)`` fp32——第一轮算出的 ``alpha``，对应 CUDA 的
  threadgroup 数组 ``alpha_buffer``；
- ``partial``，``(batch, 2, THREADS)`` fp32——归约用的每线程分段和。两份是因为
  ``ss`` 与 ``yy`` 在同一相里各要一份（省一对屏障）。

三块都由 :func:`cannrobo.pypto.optimization.scratch` 持有、按元素数精确匹配（SIMT 形参
shape 是编译期常量，不能复用更大的 buffer）。

**零原子操作**：每个 block 只写自己那个 batch 的 ``step_vec`` / ``candidates`` 行、
``partial`` 的自己那两段，以及 ``history_head`` / ``history_count`` 格子；history buffer
的写入也只落在自己那一列 ``[*, b, *]``。所以结果与 worker 数无关。

**block 内的单写者**：``rho_buffer`` / ``alpha_buffer`` / ``history_head`` /
``history_count`` 这四处是 batch 级标量，由 ``tid == 0`` 独占写。其余标量
（``head``、``pair_valid``、``active_count``、``gamma``、下标…）每个线程各自重算一遍——
它们都从各线程相同的归约值推出来，重算比再加一对屏障便宜。

**``status == 5``（STATUS_BACKTRACK）的跳过**：整个 step 跳过——history、参考点、
``step_vec`` 全部保持原样，只按当前 ``step_vec`` 重新写一遍 ``candidates``。这在 kernel 里是
一个 batch 级的 ``if``（上游是 threadgroup 一致的提前 return）。

**开关走张量**：``stable_mode`` / ``use_geometric_scaling`` / ``scale_step`` 与 ``epsilon``
做成按值缓存的常量张量，不进编译签名（理由见
:mod:`cannrobo.pypto.optimization` 的模块 docstring）。编译签名只剩
``(batch, history_m, v_dim, candidate_count)``。

**``use_shared_buffers`` 忽略**：它是 CUDA 的 shared memory 开关，和 ``torch_ref`` /
Metal 版一样忽略。

**``launch_lbfgs_compact_step`` 没有做**：franka 默认走 two-loop（``golden_min`` 的
``franka_v7`` / ``franka_v8b`` 里全部是 ``launch_lbfgs_step``，没有一例 compact），
而紧凑表示版需要维护 ``inverse_r_buffer``（``(M, M)`` 的上三角逆）、额外的曲率拒绝规则、
以及"回退 two-loop"的动态范围判定，是上游 769 行的最大单个 kernel。npu 上它仍然走
``torch_ref`` 的 torch 实现，功能正确、只是派发多。

**不能写 ``from __future__ import annotations``**，``assert_fresh`` 只在导入期调用：
原因同 :mod:`cannrobo.pypto.optimization`。**验证边界**同上。
"""

import linecache
from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import bspline_common as bc
from cannrobo.pypto import optimization as opt

_MODULE = "cannrobo.pypto.optimization_lbfgs"

#: ``work`` 最多驻多少个寄存器槽位（``slots = ceil(v_dim / THREADS)``）。
#: 8 对应 ``v_dim <= 256``，盖住全部真实负载（D=112）和单测里的大变量维（D=224）。
#: 更大的 ``v_dim`` 走生成器里的 GM 形态，行为和驻寄存器之前完全一样。
#: **往上调要重新量**：槽位是真寄存器，和 kernel 里其余约 15 个标量抢同一份预算。
_SLOT_MAX = 8

#: 生成的 body 的形参表，顺序必须和 :func:`kernel` 里 ``pl.simt.launch`` 的 ``args`` 一致。
_BODY_ARGS = (
    "step_vec",
    "candidates",
    "candidate_scales",
    "candidate_beta",
    "rho_buffer",
    "y_buffer",
    "s_buffer",
    "q",
    "grad_q",
    "x_0",
    "grad_0",
    "history_head",
    "history_count",
    "optimization_step_max",
    "curvature_update_valid",
    "line_search_status",
    "work",
    "alpha_buffer",
    "partial",
    "params",
    "flags",
)

#: 每个 block 处理一条轨迹，线程沿变量维分工。跨 warp 的代价见模块说明。
THREADS = 32


def _build(batch, history_m, v_dim, candidate_count, use_fma):
    """造一个 L-BFGS step kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        batch: batch 大小 B。
        history_m: 环形 history 的槽位数 M。
        v_dim: 变量维 D。
        candidate_count: ``candidate_scales`` 的个数 P。
        use_fma: 累加链写成 ``pl.simt.fma`` 还是字面的 ``a * b + c``。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    vector_rows = batch * v_dim
    history_rows = history_m * batch * v_dim
    rho_rows = history_m * batch
    candidate_rows = batch * candidate_count * v_dim
    alpha_rows = batch * history_m
    partial_rows = batch * 2 * THREADS
    status_backtrack = opt.STATUS_BACKTRACK

    @pl.simt.function
    def mul_add(a, b, c):
        return pl.simt.fma(a, b, c)

    @pl.simt.function
    def mul_add_plain(a, b, c):
        return a * b + c

    madd = mul_add if use_fma else mul_add_plain

    @pl.simt.function
    def write_candidates(q, step_vec, scales, candidate_beta, candidates, b, tid):
        """``candidates[b, p, i] = q[b, i] + beta[b] * scales[p] * step[b, i]``。

        复刻 ``write_lbfgs_candidates``：``fma(beta * scales[p], step, origin)``。
        变量维按 ``tid`` 跨步分摊给 block 内的线程。
        """
        multiplier = candidate_beta[b]
        for i in pl.range(tid, v_dim, THREADS):
            origin = q[b * v_dim + i]
            direction = step_vec[b * v_dim + i]
            for p in pl.range(0, candidate_count):
                scale = multiplier * scales[p]
                candidates[(b * candidate_count + p) * v_dim + i] = madd(scale, direction, origin)

    # ---- body 是生成的 ----------------------------------------------------
    # ``work`` 向量驻寄存器：``slots = ceil(D / THREADS)`` 个具名标量 ``w0..w{slots-1}``。
    # PyPTO 没有线程局部数组（§3），所以槽位只能是展开的具名标量；而槽位个数随 ``v_dim``
    # 变，于是整个 body 由下面的生成器产出（办法同 :mod:`cannrobo.pypto.lm_solve`）。
    # ``slots > _SLOT_MAX`` 时生成器改出 GM 版的元素循环（和驻寄存器之前的那一版一样），
    # 所以大 ``v_dim`` 的行为一个字节都没变。
    #
    # ⚠️ 生成器必须定义在 ``_build`` **里面**，否则 ``pypto.source_sha(_build)`` 哈希不到它，
    # 改了生成逻辑会**静默复用**上一次编译的二进制（§25.3 踩过）。
    full_slots = v_dim // THREADS
    tail_width = v_dim % THREADS
    slots = full_slots + (1 if tail_width else 0)
    use_registers = slots <= _SLOT_MAX

    def _body_source():
        """造 body 的源码。元素级的那几处按 ``use_registers`` 出两种形态。

        模板里的占位符：``{w}`` 是 work 的那一格（寄存器 ``w3`` 或 ``work[base + i]``），
        ``{t}`` 是本格的临时量，``{i}`` 是变量维下标（``tid + 96`` 或循环变量 ``i``）。
        一个模板两种形态都对，所以元素级逻辑只写一遍。
        """
        bv = batch * v_dim

        def idx(k):
            return "tid" if k == 0 else f"tid + {k * THREADS}"

        def emit(indent, lines):
            out = []
            if use_registers:
                for k in range(slots):
                    rendered = [ln.format(w=f"w{k}", t=f"t{k}", i=idx(k)) for ln in lines]
                    if k == full_slots and tail_width:
                        # 最后一格只有前 tail_width 个线程有份（D 不是 THREADS 的整数倍）。
                        out.append(f"{indent}if tid < {tail_width}:")
                        out.extend(f"{indent}    {ln}" for ln in rendered)
                    else:
                        out.extend(f"{indent}{ln}" for ln in rendered)
            else:
                out.append(f"{indent}for i in pl.range(tid, {v_dim}, {THREADS}):")
                out.extend(
                    f"{indent}    " + ln.format(w="work[base + i]", t="t", i="i") for ln in lines
                )
            return out

        # 曲率对提交 + 参考点前进 + work 初始化为梯度。``{w} = gradient`` 在两种形态下
        # 分别是"写寄存器"和"写 GM"，所以这一处也用同一个模板。
        commit = [
            "gradient = grad_q[base + {i}]",
            "position = q[base + {i}]",
            "y = gradient - grad_0[base + {i}]",
            "s = position - x_0[base + {i}]",
            "if pair_valid != 0:",
            "    y_buffer[history_base + {i}] = y",
            "    s_buffer[history_base + {i}] = s",
            "grad_0[base + {i}] = gradient",
            "x_0[base + {i}] = position",
            "{w} = gradient",
        ]
        dot_s = ["mine = madd({w}, s_buffer[slot_base + {i}], mine)"]
        fused_1 = [
            "{t} = madd(-alpha_prev, y_buffer[prev_base + {i}], {w})",
            "{w} = {t}",
            "mine = madd({t}, s_buffer[slot_base + {i}], mine)",
        ]
        fused_gamma = [
            "{t} = madd(-alpha_prev, y_buffer[prev_base + {i}], {w})",
            "{t} = {t} * gamma_relu",
            "{w} = {t}",
            "mine = madd({t}, y_buffer[second_base + {i}], mine)",
        ]
        scale_only = ["{w} = {w} * gamma_relu"]
        fused_2 = [
            "{t} = madd(coefficient, s_buffer[prev_base + {i}], {w})",
            "{w} = {t}",
            "mine = madd({t}, y_buffer[slot_base + {i}], mine)",
        ]
        tail_2 = ["{w} = madd(coefficient, s_buffer[prev_base + {i}], {w})"]
        max_pass = [
            "ratio = pl.simt.abs({w}) / optimization_step_max[{i}]",
            "mine = pl.simt.max(mine, ratio)",
        ]
        step_write = ["step_vec[base + {i}] = -{w} / direction_scale"]

        def emit_reduction(indent, *parts, maximum=False):
            """生成同一轮归约。每项依次为暂存区起点、线程局部值和合并结果名。"""
            # 复用前等上轮所有读者完成，读取前等本轮所有写者完成。
            out = [indent + "pl.simt.syncthreads()"]
            for slot, value, _ in parts:
                out.append(f"{indent}partial[{slot} + tid] = {value}")
            out.append(indent + "pl.simt.syncthreads()")

            lanes = THREADS if maximum else min(THREADS, v_dim)
            for slot, _, target in parts:
                for k in range(lanes):
                    out.append(f"{indent}p{k} = partial[{slot} + {k}]")
                initial = "p0" if maximum else "0.0"
                out.append(f"{indent}{target} = {initial}")
                for k in range(lanes):
                    expr = f"pl.simt.max({target}, p{k})" if maximum else f"{target} + p{k}"
                    out.append(f"{indent}{target} = {expr}")
            return out

        L = []
        a = L.append
        a("def body(")
        for name in _BODY_ARGS:
            a(f"    {name},")
        a("):")
        a("    epsilon = params[0]")
        a("    stable_mode = flags[0]")
        a("    use_geometric_scaling = flags[1]")
        a("    scale_step = flags[2]")
        a("    # 一个 block 一个 batch；block 数不够时沿 batch 维 grid-stride。")
        a("    tid = pl.simt.linear_thread_idx()")
        a(f"    for b in pl.range(pl.simt.block_idx().x, {batch}, pl.simt.grid_dim().x):")
        a(f"        slot = b * {2 * THREADS}")
        a(f"        slot_yy = slot + {THREADS}")
        a(f"        if line_search_status[b] == {status_backtrack}:")
        a("            # 整个 step 跳过：保留上一次的方向与全部 history / 参考点，只重写候选。")
        a("            write_candidates(")
        a("                q, step_vec, candidate_scales, candidate_beta, candidates, b, tid")
        a("            )")
        a("        else:")
        a("            head = history_head[b]")
        a("            previous_count = history_count[b]")
        a(f"            base = b * {v_dim}")
        if use_registers:
            a("            # 先无条件定义每一格：最后一格在 tid >= tail 的线程上一直不被赋值，")
            a("            # 而后面每一处用它的地方都带同一个 tid 守卫，所以值用不到；")
            a("            # 但解析期要求先定义后使用，这几行是给解析器看的。")
            for k in range(slots):
                a(f"            w{k} = 0.0")
        a("")
        a("            # 候选曲率对的内积 s^T y。")
        a("            mine = 0.0")
        a(f"            for i in pl.range(tid, {v_dim}, {THREADS}):")
        a("                y = grad_q[base + i] - grad_0[base + i]")
        a("                s = q[base + i] - x_0[base + i]")
        a("                mine = madd(y, s, mine)")
        L.extend(emit_reduction(" " * 12, ("slot", "mine", "numerator")))
        a("            rho = 1.0 / numerator")
        a("            pair_valid = 0")
        a("            if (")
        a("                pl.simt.cast(curvature_update_valid[b], pl.DT_INT32) != 0")
        a("                and numerator > 0.0")
        a("                and pl.simt.isfinite(numerator)")
        a("                and rho > 0.0")
        a("                and pl.simt.isfinite(rho)")
        a("            ):")
        a("                pair_valid = 1")
        a("            if pair_valid != 0 and tid == 0:")
        a(f"                rho_buffer[head * {batch} + b] = rho")
        a("")
        a("            # 第二遍：曲率有效才提交候选对；参考点无条件前进；work 初始化为梯度。")
        a(f"            history_base = head * {bv} + base")
        L.extend(emit(" " * 12, commit))
        a("")
        a("            # ⚠️ 环形下标**一律先加 M 再减**，不许出现负的中间值再靠 `< 0` 兜回来：")
        a("            # pl.range 的循环下标在 SIMT 里是无符号的，减出来的负数会回绕成巨大的")
        a("            # 正数，于是 `if x < 0:` 永远不成立，结果是用越界下标静默读到垃圾。")
        a("            active_count = previous_count")
        a(f"            newest = head + {history_m - 1}")
        a("            if pair_valid != 0:")
        a("                active_count = previous_count + 1")
        a(f"                if previous_count + 1 > {history_m}:")
        a(f"                    active_count = {history_m}")
        a(f"                newest = head + {history_m}")
        a(f"            if newest >= {history_m}:")
        a(f"                newest = newest - {history_m}")
        a(f"            first_active_logical = {history_m} - active_count")
        a(f"            oldest = newest + {history_m} - active_count + 1")
        a(f"            if oldest >= {history_m}:")
        a(f"                oldest = oldest - {history_m}")
        a(f"            if oldest >= {history_m}:")
        a(f"                oldest = oldest - {history_m}")
        a("")
        a("            # 第一轮：最新 -> 最旧。每个 offset 的 axpy 和**下一个** offset 的点积")
        a("            # 写在同一处（碰的是同一格 work、同一个线程），最后一个 offset 的 axpy")
        a("            # 留到 gamma 那一处收尾。")
        a("            alpha_prev = 0.0")
        a("            prev_base = 0")
        a("            for offset in pl.range(0, active_count):")
        a(f"                logical = {history_m - 1} - offset")
        a(f"                physical = newest + {history_m} - offset")
        a(f"                if physical >= {history_m}:")
        a(f"                    physical = physical - {history_m}")
        a(f"                slot_base = physical * {bv} + base")
        a("                mine = 0.0")
        a("                if offset == 0:")
        L.extend(emit(" " * 20, dot_s))
        a("                else:")
        L.extend(emit(" " * 20, fused_1))
        L.extend(emit_reduction(" " * 16, ("slot", "mine", "history_dot")))
        a(f"                alpha = history_dot * rho_buffer[physical * {batch} + b]")
        a("                if tid == 0:")
        a(f"                    alpha_buffer[b * {history_m} + logical] = alpha")
        a("                alpha_prev = alpha")
        a("                prev_base = slot_base")
        a("")
        a("            # gamma 来自最新有效对（只读 history，不碰 work）。")
        a(f"            newest_base = newest * {bv} + base")
        a("            mine_ss = 0.0")
        a("            mine_yy = 0.0")
        a("            if active_count > 0:")
        a(f"                for i in pl.range(tid, {v_dim}, {THREADS}):")
        a("                    s = s_buffer[newest_base + i]")
        a("                    y = y_buffer[newest_base + i]")
        a("                    if use_geometric_scaling != 0:")
        a("                        mine_ss = madd(s, s, mine_ss)")
        a("                    mine_yy = madd(y, y, mine_yy)")
        L.extend(emit_reduction(" " * 12, ("slot", "mine_ss", "ss"), ("slot_yy", "mine_yy", "yy")))
        a("            gamma = epsilon")
        a("            if active_count > 0:")
        a("                if use_geometric_scaling != 0:")
        a("                    gamma = pl.simt.sqrt(ss / yy)")
        a("                else:")
        a(f"                    gamma = 1.0 / (rho_buffer[newest * {batch} + b] * yy)")
        a("            if stable_mode != 0:")
        a("                # 上游：gamma <= 0 || isinf || isnan → epsilon。这里是先假定坏、")
        a("                # 只有 >0 且有限才翻成好，NaN 自然落进 epsilon（NaN > 0 为假）。")
        a("                unstable = 1")
        a("                if gamma > 0.0 and pl.simt.isfinite(gamma):")
        a("                    unstable = 0")
        a("                if unstable != 0:")
        a("                    gamma = epsilon")
        a("            # relu：负数归零，NaN 保留（NaN < 0 为假，所以 NaN 走不进这个分支）。")
        a("            gamma_relu = gamma")
        a("            if gamma < 0.0:")
        a("                gamma_relu = 0.0")
        a("            # 这一处同时做三件事：第一轮的尾 axpy、work *= gamma、第二轮 offset 0")
        a("            # 的点积。active_count == 0 时没有尾 axpy、也不进第二轮，只缩放。")
        a("            mine = 0.0")
        a("            if active_count > 0:")
        a(f"                second_base = oldest * {bv} + base")
        L.extend(emit(" " * 16, fused_gamma))
        a("            else:")
        L.extend(emit(" " * 16, scale_only))
        a("")
        a("            # 第二轮：最旧 -> 最新，即第一轮的逆序。同样把 axpy 和下一个点积合在")
        a("            # 一处；offset 0 的点积是上面那一处算好的（mine）。")
        a("            coefficient = 0.0")
        a("            prev_base = 0")
        a("            for offset in pl.range(0, active_count):")
        a("                logical = first_active_logical + offset")
        a("                physical = oldest + offset")
        a(f"                if physical >= {history_m}:")
        a(f"                    physical = physical - {history_m}")
        a(f"                slot_base = physical * {bv} + base")
        a("                if offset != 0:")
        a("                    mine = 0.0")
        L.extend(emit(" " * 20, fused_2))
        L.extend(emit_reduction(" " * 16, ("slot", "mine", "history_dot")))
        a(f"                beta_h = history_dot * rho_buffer[physical * {batch} + b]")
        a(f"                coefficient = alpha_buffer[b * {history_m} + logical] - beta_h")
        a("                prev_base = slot_base")
        a("")
        a("            # 第二轮的尾 axpy。")
        a("            if active_count > 0:")
        L.extend(emit(" " * 16, tail_2))
        a("")
        a("            direction_scale = 1.0")
        a("            if scale_step != 0:")
        a("                mine = 0.0")
        L.extend(emit(" " * 16, max_pass))
        L.extend(emit_reduction(" " * 16, ("slot", "mine", "local_scale"), maximum=True))
        a("                direction_scale = pl.simt.max(local_scale, 1.0)")
        L.extend(emit(" " * 12, step_write))
        a("")
        a("            if pair_valid != 0 and tid == 0:")
        a("                next_head = head + 1")
        a(f"                if next_head == {history_m}:")
        a("                    next_head = 0")
        a("                history_head[b] = next_head")
        a("                history_count[b] = active_count")
        a("")
        a("            # 这里**不需要**屏障：write_candidates 读 step_vec 的下标和上面写它的")
        a("            # 那一处同一条 stride（都是 i ≡ tid mod THREADS），是同一线程写后读")
        a("            # （§8.1 实测可靠），没有跨线程依赖。")
        a("            write_candidates(")
        a("                q, step_vec, candidate_scales, candidate_beta, candidates, b, tid")
        a("            )")
        return "\n".join(L) + "\n"

    # ``exec`` 出来的函数 ``inspect.getsource`` 取不到，塞进 linecache 让 PyPTO 的解析器
    # 能读到源码（CPython 的 ``getsourcefile`` 最后一条分支正是 ``filename in linecache.cache``）。
    source = _body_source()
    filename = f"<{_MODULE} b{batch}m{history_m}d{v_dim}p{candidate_count}f{int(use_fma)}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {
        "pl": pl,
        "madd": madd,
        "write_candidates": write_candidates,
    }
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102
    body = pl.simt.function(max_threads=THREADS)(namespace["body"])

    @pl.jit(
        name=f"curobo_lbfgs_step_{_SHA}_t{THREADS}_b{batch}m{history_m}"
        f"d{v_dim}p{candidate_count}f{int(use_fma)}"
    )
    def kernel(
        step_vec: pl.Tensor[[vector_rows], fp32],
        candidates: pl.Tensor[[candidate_rows], fp32],
        candidate_scales: pl.Tensor[[candidate_count], fp32],
        candidate_beta: pl.Tensor[[batch], fp32],
        rho_buffer: pl.Tensor[[rho_rows], fp32],
        y_buffer: pl.Tensor[[history_rows], fp32],
        s_buffer: pl.Tensor[[history_rows], fp32],
        q: pl.Tensor[[vector_rows], fp32],
        grad_q: pl.Tensor[[vector_rows], fp32],
        x_0: pl.Tensor[[vector_rows], fp32],
        grad_0: pl.Tensor[[vector_rows], fp32],
        history_head: pl.Tensor[[batch], int32],
        history_count: pl.Tensor[[batch], int32],
        optimization_step_max: pl.Tensor[[v_dim], fp32],
        curvature_update_valid: pl.Tensor[[batch], uint8],
        line_search_status: pl.Tensor[[batch], int32],
        work: pl.Tensor[[vector_rows], fp32],
        alpha_buffer: pl.Tensor[[alpha_rows], fp32],
        partial: pl.Tensor[[partial_rows], fp32],
        params: pl.Tensor[[1], fp32],
        flags: pl.Tensor[[3], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=THREADS,
                args=(
                    step_vec,
                    candidates,
                    candidate_scales,
                    candidate_beta,
                    rho_buffer,
                    y_buffer,
                    s_buffer,
                    q,
                    grad_q,
                    x_0,
                    grad_0,
                    history_head,
                    history_count,
                    optimization_step_max,
                    curvature_update_valid,
                    line_search_status,
                    work,
                    alpha_buffer,
                    partial,
                    params,
                    flags,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（治"改体不改名复用旧二进制"）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
LBFGS_SOURCE_SHA = "5126d4b99dc021f1"

pypto.register("lbfgs_step", _build, LBFGS_SOURCE_SHA)
pypto.assert_fresh("lbfgs_step")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch_lbfgs_step(
    step_vec,
    candidates,
    candidate_scales,
    candidate_beta,
    rho_buffer,
    y_buffer,
    s_buffer,
    q,
    grad_q,
    x_0,
    grad_0,
    history_head,
    history_count,
    epsilon,
    batch_size,
    history_m,
    v_dim,
    stable_mode,
    use_shared_buffers,
    use_geometric_scaling,
    optimization_step_max,
    scale_step,
    curvature_update_valid,
    line_search_status,
):
    """标准 two-loop recursion 版 L-BFGS，对应上游 ``kernel_lbfgs_step_circular``（一次启动）。

    语义与 :func:`cannrobo.backends.torch_ref.optimization.launch_lbfgs_step` 完全相同，
    原地改写同一批 buffer。``use_shared_buffers`` 是 CUDA 的 shared memory 开关，忽略。

    Returns:
        ``[step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]``，和上游一致。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / dtype / 连续 / 元素数。
    """
    del use_shared_buffers
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.optimization_lbfgs: PyPTO-Pro 不可用")
    if batch_size == 0 or v_dim == 0 or history_m == 0:
        return [step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]

    device = step_vec.device
    candidate_count = candidate_scales.numel()
    vector_rows = batch_size * v_dim
    history_rows = history_m * batch_size * v_dim
    if candidates.numel() != batch_size * candidate_count * v_dim:
        raise RuntimeError(
            f"cannrobo.pypto.optimization_lbfgs: candidates 元素数 {candidates.numel()} 与 "
            f"B×P×D = {batch_size}×{candidate_count}×{v_dim} 不符"
        )

    f32 = bc.flat_f32
    args = (
        f32(step_vec, "step_vec", vector_rows),
        f32(candidates, "candidates", batch_size * candidate_count * v_dim),
        f32(candidate_scales, "candidate_scales", candidate_count),
        f32(candidate_beta, "candidate_beta", batch_size),
        f32(rho_buffer, "rho_buffer", history_m * batch_size),
        f32(y_buffer, "y_buffer", history_rows),
        f32(s_buffer, "s_buffer", history_rows),
        f32(q, "q", vector_rows),
        f32(grad_q, "grad_q", vector_rows),
        f32(x_0, "x_0", vector_rows),
        f32(grad_0, "grad_0", vector_rows),
        bc.flat_i32(history_head, "history_head", batch_size),
        bc.flat_i32(history_count, "history_count", batch_size),
        f32(optimization_step_max, "optimization_step_max", v_dim),
        bc.flat_u8(curvature_update_valid, "curvature_update_valid", batch_size),
        bc.flat_i32(line_search_status, "line_search_status", batch_size),
        opt.scratch("lbfgs_work", vector_rows, torch.float32, device),
        opt.scratch("lbfgs_alpha", batch_size * history_m, torch.float32, device),
        opt.scratch("lbfgs_partial", batch_size * 2 * THREADS, torch.float32, device),
    )
    params = bc.const_f32((float(epsilon),), device)
    flags = bc.const_flags(
        (int(bool(stable_mode)), int(bool(use_geometric_scaling)), int(bool(scale_step))),
        device,
    )

    kernel = _make_kernel(batch_size, history_m, v_dim, candidate_count, bool(opt.USE_FMA))
    # 一个 block 一个 batch（不是 workers(batch, THREADS)——那样 B=4 会挤进同一个 block、
    # 只用 1 个核，见模块 docstring 的实测表）。超出 block 预算时 body 沿 batch grid-stride。
    kernel[None, bc.blocks(batch_size)](*args, params, flags)
    opt.STATS["lbfgs_step"] += 1
    opt.CALLS["lbfgs_step"] += 1
    return [step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]


__all__ = ["LBFGS_SOURCE_SHA", "THREADS", "launch_lbfgs_step"]
