# SPDX-License-Identifier: Apache-2.0
"""Wolfe 线搜索的 PyPTO-Pro kernel（仅 npu 设备），兼 L-BFGS 两个模块的公共主机侧层。

复刻上游 ``kernel_line_search``（``kernels/optimization/line_search/line_search_kernel.cuh``），
设计稿是 :mod:`cannrobo.metal.optimization` 的 ``line_search``。判据、选择规则与状态位的
完整说明见 :func:`cannrobo.backends.torch_ref.optimization.launch_line_search` 的 docstring。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责**一个 batch**，变量维（``opt_dim``）与候选维
（``n_linesearch``）都在线程内串行。上游是"一个 block 一个 batch、线程沿变量维展开、
warp shuffle 做归约"；950PR 上**没有 UB 级原子、也没有 lane shift 指令**，跨 lane 搬数据
15–20 ns 而算术 0.3 ns，所以把归约换成线程内串行、靠**并行 batch 维**吃核数是更划算的
改写（``docs/pypto-notes.md`` 第 3 条的通用模式）。franka 的真实规模是
``batch = 32、opt_dim = 7、n_linesearch = 3``——每个线程 ``(3+1) × 7 = 28`` 次 fma，
整个 kernel 32 个线程，完全被 ~110 µs 的启动地板支配。

**为什么不复刻 CUDA 的 shuffle 归约树**：Metal 版复刻了（它有 simdgroup，几乎零成本）。
这里不复刻，依据是**``torch_ref`` 用朴素 ``torch.sum`` 已经通过 parity**——说明这条方向
导数归约的求和顺序差异不影响 Wolfe 判据的符号，也不影响输出容差。串行 fma 链的精度
不低于 shuffle 树，所以同样安全；真要复刻就得开一块 ``(batch, 32)`` 的 GM 暂存做
"下半加上半"的五级树，用 60 次 GM 读写换 1 ulp，不值得。实测结论记在
``docs/pypto-notes.md``。

**零 UB 占用、零原子操作、零暂存**：每个线程只写自己那个 batch 的格子。

**开关与阈值走张量，不进编译签名**：``strong_wolfe`` / ``approx_wolfe`` / ``backtracking``
和四个浮点阈值做成两张按值缓存的常量张量（:func:`bspline_common.const_flags` /
:func:`bspline_common.const_f32`）。理由有两条：(1) SIMT 里 ``if <闭包 Python bool>:``
的行为没有保证（解析器不执行函数体），张量读出来的 int32 做条件是实测可行的；
(2) 开关不进 kernel 名 → 换一组开关不用重编，编译签名只剩
``(batch, n_linesearch, opt_dim)``。

**uint8 输出只写字面量**：``converged_global`` / ``curvature_update_valid`` 用
``if ...: x[b] = 1 else: x[b] = 0`` 而不是 ``x[b] = flag``——SIMT 里往 uint8 写**计算出来的
值**不行（``pl.simt.cast(x, DT_UINT8)`` 被拒），只能写整数字面量。

**不能写 ``from __future__ import annotations``**：PEP 563 会让 ``@pl.jit`` 静默失效。
``assert_fresh`` 只在导入期调用，不进调用路径。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。
"""

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto import bspline_common as bc

#: 一个 block 的线程数，固定 **32**：工作单元已经从"一个线程一个 batch"改成"一个 block 一个
#: batch、线程沿 ``opt_dim`` 展开"，而 32 是**一个 warp**——`syncthreads` 在 warp 之内几乎
#: 不要钱、跨 warp 1.5 µs 一次（``docs/pypto-notes.md`` §16.3），归约密集的 kernel 必须留在
#: 一个 warp 里。
#:
#: 原来的理由是"``items`` 就是 batch（franka 的 IK / trajopt 是 32，MPC 是 1），所以要取小"。
#: **"取小"这个方向对，但它救不了 batch = 1**：实测 ``mpc_step`` 的线搜索真实规模是
#: ``batch = 1、opt_dim = 112、n_linesearch = 4``，``ceil(1/32) = 1`` 个 block——
#: 整个 kernel **只有 1 个线程**在跑 ``(4+1) × 112 = 560`` 次串行 GM fma，56 个核里 55 个闲着。
#: 所以这里和 :mod:`cannrobo.pypto.optimization_lbfgs` 做了同一件事：换并行维。
#: 归约只有 ``1 + n_linesearch = 5`` 个（基线方向导数 + 每个候选一个），比 L-BFGS 的 57 个少
#: 一个数量级，所以屏障开销更不是问题。
#:
#: 下面这句旧注记保留作记录：实测 32/64/128/256 在 franka 的真实规模上没有可测差异
#: （完全被 ~110 µs 的启动地板支配），这个值是按规律选的而不是扫出来的。
THREADS = 32

#: 累加链是否写成 ``pl.simt.fma``（上游 CUDA 就是 fma；留开关是为了出问题时能 A/B）。
USE_FMA = True

#: 线搜索状态码，和 ``line_search_helpers.cuh`` 一致。
STATUS_BASELINE = 0
STATUS_WOLFE = 1
STATUS_ARMIJO = 2
STATUS_FALLBACK = 4
STATUS_BACKTRACK = 5

#: backtracking 模式下线搜索失败时 ``beta`` 的缩减因子。
BACKTRACK_FACTOR = 0.1

#: ``curobo_constants.h`` 里的 ``fp32Precision``。
FP32_PRECISION = 1e-6

#: 两个 kernel 的启动次数（可观测性）。
STATS = {"line_search": 0, "lbfgs_step": 0}

#: 两个入口的调用次数。
CALLS = {"line_search": 0, "lbfgs_step": 0}

#: GM 暂存（只增不减）：L-BFGS 的 two-loop 工作向量与 alpha 槽位。
_SCRATCH = {}


def scratch(name, numel, dtype, device):
    """取一块**正好** ``numel`` 个元素的 GM 暂存。

    SIMT 的 Tensor 形参 shape 是编译期常量，所以不能像 Metal 版那样复用一块更大的
    buffer——shape 不同就是另一份二进制。按 ``(名字, 元素数, 设备)`` 做 key。
    """
    key = f"{name}:{numel}:{device}"
    buffer = _SCRATCH.get(key)
    if buffer is None:
        buffer = torch.empty(max(numel, 1), dtype=dtype, device=device)
        _SCRATCH[key] = buffer
    return buffer


def _build(batch, n_linesearch, opt_dim, use_fma):
    """造一个线搜索 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        batch: batch 大小 B。
        n_linesearch: 候选步长个数 N。
        opt_dim: 变量维 D。
        use_fma: 方向导数的累加链写成 ``pl.simt.fma`` 还是字面的 ``a * b + c``。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    vector_rows = batch * opt_dim
    partial_rows = batch * THREADS
    search_rows = batch * n_linesearch * opt_dim
    cost_rows = batch * n_linesearch
    precision = FP32_PRECISION
    factor = BACKTRACK_FACTOR

    @pl.simt.function
    def mul_add(a, b, c):
        return pl.simt.fma(a, b, c)

    @pl.simt.function
    def mul_add_plain(a, b, c):
        return a * b + c

    madd = mul_add if use_fma else mul_add_plain

    @pl.simt.function
    def reduce_sum(partial, slot, tid, value):
        """``value`` 在 block 内求和并广播。三个屏障，理由同
        :mod:`cannrobo.pypto.optimization_lbfgs`：第一个等所有线程读完上一次的结果。
        """
        pl.simt.syncthreads()
        partial[slot + tid] = value
        pl.simt.syncthreads()
        if tid == 0:
            acc = 0.0
            for k in pl.range(0, THREADS):
                acc = acc + partial[slot + k]
            partial[slot] = acc
        pl.simt.syncthreads()
        return partial[slot]

    @pl.simt.function(max_threads=THREADS)
    def body(
        best_cost,
        best_action,
        best_iteration,
        current_iteration,
        converged_global,
        exploration_cost,
        exploration_action,
        exploration_gradient,
        exploration_idx,
        selected_cost,
        selected_action,
        selected_gradient,
        selected_idx,
        search_cost,
        search_action,
        search_gradient,
        step_direction,
        search_magnitudes,
        line_search_index,
        line_search_status,
        curvature_update_valid,
        beta,
        partial,
        params,
        flags,
    ):
        delta_threshold = params[0]
        relative_threshold = params[1]
        armijo_c1 = params[2]
        curvature_c2 = params[3]
        strong_wolfe = flags[0]
        approx_fallback = flags[1]
        backtracking = flags[2]
        convergence_iteration = flags[3]
        # 一个 block 一个 batch，block 内线程沿 opt_dim 展开（block 数不够时沿 batch
        # grid-stride）。理由见 :data:`THREADS`：真实规模 batch = 1，原来的
        # "一个线程一个 batch" 等于整个 kernel 只有一个线程在干活。
        tid = pl.simt.linear_thread_idx()
        for b in pl.range(pl.simt.block_idx().x, batch, pl.simt.grid_dim().x):
            base = b * opt_dim
            slot = b * THREADS
            baseline_cost = exploration_cost[b]
            beta_value = beta[b]

            # 基线方向导数。必须在改写 exploration_gradient 之前算完。
            # 每个线程只碰自己那些 i，而下面写回 exploration_gradient 用的也是同一批下标，
            # 所以"必须在改写之前算完"这条由**同一线程**的顺序保证，不需要额外屏障。
            mine = 0.0
            for i in pl.range(tid, opt_dim, THREADS):
                mine = madd(
                    exploration_gradient[base + i], step_direction[base + i], mine
                )
            baseline_dd = reduce_sum(partial, slot, tid, mine)

            # 候选按下标升序扫，满足条件就覆盖记录 → 最终留下的是**最大**下标
            # （等价于上游的 31 - __clz(ballot)）。
            wolfe_id = -1
            armijo_id = -1
            for c in pl.range(0, n_linesearch):
                alpha = search_magnitudes[c]
                if backtracking != 0:
                    alpha = alpha * beta_value
                candidate_base = (b * n_linesearch + c) * opt_dim
                mine = 0.0
                for i in pl.range(tid, opt_dim, THREADS):
                    mine = madd(
                        search_gradient[candidate_base + i],
                        step_direction[base + i],
                        mine,
                    )
                candidate_dd = reduce_sum(partial, slot, tid, mine)
                candidate_cost = search_cost[b * n_linesearch + c]
                armijo = 0
                if candidate_cost <= baseline_cost + armijo_c1 * alpha * baseline_dd:
                    armijo = 1
                if backtracking != 0 and armijo != 0:
                    # backtracking 还额外要求三个量有限、方向确实下降、代价严格减小。
                    strict = 0
                    if (
                        pl.simt.isfinite(candidate_cost)
                        and pl.simt.isfinite(candidate_dd)
                        and pl.simt.isfinite(baseline_dd)
                        and baseline_dd < 0.0
                        and candidate_cost < baseline_cost
                    ):
                        strict = 1
                    armijo = strict
                wolfe = 0
                if armijo != 0:
                    if strong_wolfe != 0:
                        if pl.simt.abs(candidate_dd) <= curvature_c2 * pl.simt.abs(baseline_dd):
                            wolfe = 1
                    else:
                        if candidate_dd >= curvature_c2 * baseline_dd:
                            wolfe = 1
                if armijo != 0:
                    armijo_id = c
                if wolfe != 0:
                    wolfe_id = c

            selected_id = -1
            if wolfe_id >= 0:
                selected_id = wolfe_id
            # strong_wolfe 只认 Wolfe；否则 Wolfe → Armijo → approx_wolfe 的强制探索下标。
            if strong_wolfe != 0:
                exploration_id = selected_id
            elif wolfe_id >= 0:
                exploration_id = wolfe_id
            elif armijo_id >= 0:
                exploration_id = armijo_id
            else:
                exploration_id = approx_fallback
            if backtracking != 0:
                selected_id = exploration_id

            status = STATUS_BASELINE
            if wolfe_id >= 0:
                status = STATUS_WOLFE
            elif armijo_id >= 0:
                status = STATUS_ARMIJO
            elif exploration_id >= 0:
                status = STATUS_FALLBACK
            if backtracking != 0:
                if exploration_id < 0:
                    status = STATUS_BACKTRACK
                    beta[b] = beta_value * factor
                else:
                    beta[b] = 1.0

            # uint8 输出只能写整数字面量（见模块 docstring）。
            if exploration_id >= 0:
                curvature_update_valid[b] = 1
            else:
                curvature_update_valid[b] = 0
            line_search_index[b] = exploration_id
            line_search_status[b] = status

            exploration_cost_value = baseline_cost
            if exploration_id >= 0:
                exploration_cost_value = search_cost[b * n_linesearch + exploration_id]
            selected_cost_value = baseline_cost
            if selected_id >= 0:
                selected_cost_value = search_cost[b * n_linesearch + selected_id]
            exploration_cost[b] = exploration_cost_value
            selected_cost[b] = selected_cost_value

            # 收敛判定：current_iteration 先加一再参与。
            iteration = current_iteration[b] + 1
            best_iter = best_iteration[b]
            best = best_cost[b]
            cost_delta = best - selected_cost_value
            cost_relative = cost_delta / (best + precision)
            update_best = 0
            if cost_delta > delta_threshold and cost_relative > relative_threshold:
                update_best = 1
            if update_best != 0:
                best_iter = iteration
            current_iteration[b] = iteration
            best_iteration[b] = best_iter
            if best_iter + convergence_iteration < iteration:
                converged_global[b] = 1
            else:
                converged_global[b] = 0
            if update_best != 0:
                best_cost[b] = selected_cost_value

            for i in pl.range(tid, opt_dim, THREADS):
                offset = base + i
                if selected_id >= 0:
                    candidate_offset = (b * n_linesearch + selected_id) * opt_dim + i
                    action = search_action[candidate_offset]
                    gradient = search_gradient[candidate_offset]
                    exploration_action[offset] = action
                    exploration_gradient[offset] = gradient
                    selected_action[offset] = action
                    selected_gradient[offset] = gradient
                    if update_best != 0:
                        best_action[offset] = action
                else:
                    baseline_action = exploration_action[offset]
                    baseline_gradient = exploration_gradient[offset]
                    selected_action[offset] = baseline_action
                    selected_gradient[offset] = baseline_gradient
                    if update_best != 0:
                        best_action[offset] = baseline_action
                    if exploration_id >= 0:
                        exploration_offset = (
                            b * n_linesearch + exploration_id
                        ) * opt_dim + i
                        exploration_action[offset] = search_action[exploration_offset]
                        exploration_gradient[offset] = search_gradient[exploration_offset]

            for c in pl.range(0, n_linesearch):
                exploration_idx[b * n_linesearch + c] = exploration_id
                selected_idx[b * n_linesearch + c] = selected_id

    @pl.jit(
        name=f"curobo_line_search_{_SHA}_t{THREADS}_b{batch}n{n_linesearch}"
        f"d{opt_dim}f{int(use_fma)}"
    )
    def kernel(
        best_cost: pl.Tensor[[batch], fp32],
        best_action: pl.Tensor[[vector_rows], fp32],
        best_iteration: pl.Tensor[[batch], int32],
        current_iteration: pl.Tensor[[batch], int32],
        converged_global: pl.Tensor[[batch], uint8],
        exploration_cost: pl.Tensor[[batch], fp32],
        exploration_action: pl.Tensor[[vector_rows], fp32],
        exploration_gradient: pl.Tensor[[vector_rows], fp32],
        exploration_idx: pl.Tensor[[cost_rows], int32],
        selected_cost: pl.Tensor[[batch], fp32],
        selected_action: pl.Tensor[[vector_rows], fp32],
        selected_gradient: pl.Tensor[[vector_rows], fp32],
        selected_idx: pl.Tensor[[cost_rows], int32],
        search_cost: pl.Tensor[[cost_rows], fp32],
        search_action: pl.Tensor[[search_rows], fp32],
        search_gradient: pl.Tensor[[search_rows], fp32],
        step_direction: pl.Tensor[[vector_rows], fp32],
        search_magnitudes: pl.Tensor[[n_linesearch], fp32],
        line_search_index: pl.Tensor[[batch], int32],
        line_search_status: pl.Tensor[[batch], int32],
        curvature_update_valid: pl.Tensor[[batch], uint8],
        beta: pl.Tensor[[batch], fp32],
        partial: pl.Tensor[[partial_rows], fp32],
        params: pl.Tensor[[4], fp32],
        flags: pl.Tensor[[4], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=THREADS,
                args=(
                    best_cost,
                    best_action,
                    best_iteration,
                    current_iteration,
                    converged_global,
                    exploration_cost,
                    exploration_action,
                    exploration_gradient,
                    exploration_idx,
                    selected_cost,
                    selected_action,
                    selected_gradient,
                    selected_idx,
                    search_cost,
                    search_action,
                    search_gradient,
                    step_direction,
                    search_magnitudes,
                    line_search_index,
                    line_search_status,
                    curvature_update_valid,
                    beta,
                    partial,
                    params,
                    flags,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（治"改体不改名复用旧二进制"）。
#: 影响 codegen 的常量全部也在名字里（``t{THREADS}`` 与 ``(batch, N, D)``、``use_fma``）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
LINE_SEARCH_SOURCE_SHA = "354e17b3af14d803"

pypto.register("line_search", _build, LINE_SEARCH_SOURCE_SHA)
pypto.assert_fresh("line_search")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch_line_search(
    best_cost,
    best_action,
    best_iteration,
    current_iteration,
    converged_global,
    convergence_iteration,
    cost_delta_threshold,
    cost_relative_threshold,
    exploration_cost,
    exploration_action,
    exploration_gradient,
    exploration_idx,
    selected_cost,
    selected_action,
    selected_gradient,
    selected_idx,
    search_cost,
    search_action,
    search_gradient,
    step_direction,
    search_magnitudes,
    line_search_index,
    line_search_status,
    curvature_update_valid,
    armijo_threshold_c_1,
    curvature_threshold_c_2,
    strong_wolfe,
    approx_wolfe,
    n_linesearch,
    opt_dim,
    batchsize,
    backtracking,
    beta,
):
    """Wolfe 线搜索，对应上游 ``kernel_line_search``（一次 kernel 启动）。

    语义与 :func:`cannrobo.backends.torch_ref.optimization.launch_line_search` 完全相同，
    原地改写同一批 buffer。三种模式（strong_wolfe / approx_wolfe / backtracking）全部实现，
    且**不进编译签名**——开关走常量张量，所以换模式不触发重编。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / dtype / 连续 / 元素数。
    """
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.optimization: PyPTO-Pro 不可用")
    if batchsize == 0 or opt_dim == 0 or n_linesearch == 0:
        return
    device = best_cost.device
    vector_rows = batchsize * opt_dim
    cost_rows = batchsize * n_linesearch
    search_rows = cost_rows * opt_dim

    f32 = bc.flat_f32
    i32 = bc.flat_i32
    u8 = bc.flat_u8
    args = (
        f32(best_cost, "best_cost", batchsize),
        f32(best_action, "best_action", vector_rows),
        i32(best_iteration, "best_iteration", batchsize),
        i32(current_iteration, "current_iteration", batchsize),
        u8(converged_global, "converged_global", batchsize),
        f32(exploration_cost, "exploration_cost", batchsize),
        f32(exploration_action, "exploration_action", vector_rows),
        f32(exploration_gradient, "exploration_gradient", vector_rows),
        i32(exploration_idx, "exploration_idx", cost_rows),
        f32(selected_cost, "selected_cost", batchsize),
        f32(selected_action, "selected_action", vector_rows),
        f32(selected_gradient, "selected_gradient", vector_rows),
        i32(selected_idx, "selected_idx", cost_rows),
        f32(search_cost, "search_cost", cost_rows),
        f32(search_action, "search_action", search_rows),
        f32(search_gradient, "search_gradient", search_rows),
        f32(step_direction, "step_direction", vector_rows),
        f32(search_magnitudes, "search_magnitudes", n_linesearch),
        i32(line_search_index, "line_search_index", batchsize),
        i32(line_search_status, "line_search_status", batchsize),
        u8(curvature_update_valid, "curvature_update_valid", batchsize),
        f32(beta, "beta", batchsize),
        scratch("ls_partial", batchsize * THREADS, torch.float32, device),
    )
    # approx_wolfe 的强制探索下标在 host 侧算好：-1 表示没有强制探索。
    if approx_wolfe and not backtracking:
        approx_fallback = 1 if n_linesearch > 1 else 0
    else:
        approx_fallback = -1
    params = bc.const_f32(
        (
            float(cost_delta_threshold),
            float(cost_relative_threshold),
            float(armijo_threshold_c_1),
            float(curvature_threshold_c_2),
        ),
        device,
    )
    flags = bc.const_flags(
        (
            int(bool(strong_wolfe)),
            int(approx_fallback),
            int(bool(backtracking)),
            int(convergence_iteration),
        ),
        device,
    )

    kernel = _make_kernel(batchsize, n_linesearch, opt_dim, bool(USE_FMA))
    # 一个 block 一个 batch（不是 workers(batchsize, THREADS)——真实 batch = 1 时那样
    # 只有 1 个 block / 1 个核，见 :data:`THREADS`）。超预算时 body 沿 batch grid-stride。
    kernel[None, bc.blocks(batchsize)](*args, params, flags)
    STATS["line_search"] += 1
    CALLS["line_search"] += 1


__all__ = [
    "BACKTRACK_FACTOR",
    "CALLS",
    "LINE_SEARCH_SOURCE_SHA",
    "STATS",
    "STATUS_ARMIJO",
    "STATUS_BACKTRACK",
    "STATUS_BASELINE",
    "STATUS_FALLBACK",
    "STATUS_WOLFE",
    "THREADS",
    "USE_FMA",
    "launch_line_search",
    "scratch",
]
