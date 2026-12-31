# SPDX-License-Identifier: Apache-2.0
"""Levenberg-Marquardt 一步更新的 PyPTO-Pro kernel：**分解 + 两次回代 + 收尾，合成一个**。

替换 :func:`cannrobo.warp_ref.lm_step.lm_step` 里 ``torch.linalg.cholesky`` 之后的
整条链。动机是 ``ik_batch_64x32`` 的设备侧账单（``docs/pypto-notes.md`` §24）：

| | 次/轮 | µs/次 | ms/轮 | 占比 |
|---|---:|---:|---:|---:|
| ``aclnnLinalgCholesky_CholeskyAiCore_Cholesky`` | 16 | 425.9 | 6.81 | **47.1%** |
| ``aclnnMul_MulAiCore_Mul``（展开回代自己的） | 754 | 3.5 | 2.63 | 18.2% |
| ``aclnnDiv_RealDivAiCore_RealDiv`` | 240 | 3.7 | 0.88 | 6.1% |
| ``aclnnSub_SubAiCore_Sub`` | 738 | 1.1 | 0.82 | 5.7% |

合起来 **11.1 ms / 14.9 ms**。这些**全都已经在 AiCore 上**，所以不是 §24 那一类
（AiCPU）问题，也不是"换并行维"那一类——**账单上的钱是启动费，不是算力**：
~140 个小 kernel，每个只干 2048×(1~49) 个 fp32 乘加。
照搬 §24 的"展开成 aten 小算子"已经量过是反方向的（``torch.linalg.cholesky``
434.6 µs vs 展开 683.6 µs，**0.64×**），所以唯一的路是**把这 ~140 个 kernel 收成 1 个**。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：**一个线程一个方程组**。真实规模是 ``n = 2048`` 个 7 阶系统、每轮 16 次，
所以并行度全部来自 ``n``——2048 远大于 56 个核，不存在 §21 那种"栅格量比核数还小"的问题。
``dim`` 方向（7）完全**不并行**：Cholesky 在 ``j`` 上本来就是串行的，摊到线程上只会
换来一堆跨 lane 的屏障（§16 量过，跨 warp 归约约 1.5 µs/次）。

**线程内是全展开的直线代码，因子留在寄存器里。** ``dim`` 是编译期常量，所以
:func:`_build` 里用 ``_body_source`` **生成**源码：``d{j}`` / ``l{i}_{j}`` 是
``d(d+1)/2 = 28`` 个具名标量，加 ``y{i}`` / ``x{i}`` 共 42 个活寄存器，
``dim = 7`` 时一共 58 条语句、**一个循环都没有**。

为什么非得生成源码（而不是写三层 ``pl.range``）：

1. PyPTO 的 SIMT 子集**不接受 Python 的 ``for``**，即使迭代的是编译期常量列表
   （``ParserSyntaxError F00002``，§3），所以"按 ``dim`` 展开"在 DSL 里写不出来。
2. ``pl.range`` 版的三层循环上界是**运行期**的（``pl.range(0, j)``），编译器没法展开；
   而且 PyPTO **没有线程局部数组也没有共享内存**（§3），7×7 的因子只能落 GM，
   于是 Cholesky 那条串行依赖链变成 ~140 次 GM 往返。
   **这一版写过并且量过**（见 ``docs/pypto-notes.md`` §25 的表），所以才换成生成源码。

``_body_source`` 定义在 :func:`_build` **里面**是故意的：
:func:`cannrobo.pypto.source_sha` 只哈希 ``_build`` 的源码，生成器放在外面就会出现
"改了生成逻辑但登记哈希没变"→ 静默复用上一次编译的二进制。

**内存**：零 GM 暂存。每个线程读 ``d²+2d = 63`` 个 fp32、写 ``d+1 = 8`` 个。
``a`` 是 ``(n, dim, dim)`` 行主序，所以同一 lane 读的 49 个元素连续、相邻 lane 相隔
``d²`` 个元素——换成 ``(dim, dim, n)`` 能让相邻 lane 连续，但那要先转置（多一个 kernel），
没做，也没量过。

**不单独写 Cholesky kernel。** 分解、前代、回代、``new_position``、``pred_reduction``
全在一个线程里一路做完：拆成几个 kernel 等于把省下来的启动费又花回去。

⚠️ **与 torch 路径的一处行为差异**：``torch.linalg.cholesky`` 在矩阵非正定时**抛异常**，
本 kernel 不抛——``pl.simt.sqrt`` 对负数给 NaN，然后 NaN 一路传下去。
这里 ``A = JᵀJ + λI``、``λ > 0``，所以数学上必然正定；上游的 Warp tile 版同样不抛。
这是**记录在案的差异**，不是忘了判。

⚠️ 本文件不能加 ``from __future__ import annotations``（会让 ``@pl.jit`` 静默失效）。
"""

import linecache
from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc

#: 一个 block 的线程数，**固定 32**。``ik_batch_64x32`` 整负载、**开 graph**、
#: 同会话交替与 torch 路径对照（空闲卡）：
#:
#: | ``THREADS`` | 16 | **32** | 37 | 64 | 128 |
#: |---|---:|---:|---:|---:|---:|
#: | ms | 3.6 | **3.4** | 3.4 | 3.4 | 3.3 |
#: | 对 torch 路径 | 4.03× | 4.26× | 4.31× | 4.33× | 4.38× |
#:
#: **32 往上是平的**（差别落在噪声里），16 略差。取 32 = 一个 warp：它在平台段的
#: 最窄一档，而且 ``n`` 小于 32 时（``ik_seeds_8`` 的 ``n = 8``）正好一个 block
#: 一个 warp 兜住，不用去赌更窄的宽度。换成 ``cc.fill_threads`` 也行（它给 37），
#: 固定下来只是为了让 ``n`` 变化时 kernel 名不跟着变、少编译几份。
#:
#: ⚠️ **别信这个 kernel 的"关 graph 扫参"**：同一组宽度在**关 graph**下量出来是
#: "只有 32 快、其余慢 8.6 倍"的悬崖，而那是**别人占着同一张卡**时的假象——
#: 换空闲卡 + 开 graph 之后曲线整个变平。两次都记在 ``docs/pypto-notes.md`` §25.4。
THREADS = 32

#: 走本 kernel 的维数上限。展开量是 ``d³/6``、活寄存器约 ``d²/2``，``d`` 大了会溢出
#: 寄存器；LM 的 ``d`` 就是 ``action_dim``（franka 是 7）。
MAX_DIM = 8

_MODULE = "cannrobo.pypto.lm_solve"

#: 启动统计（可观测性）。
STATS = {"lm_solve": 0}


def _build(threads, n, dim):
    """造一个 "分解 + 求解 + 收尾" kernel。三个参数都是编译期常量（Python int）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        n: 方程组个数（= 工作项数）。
        dim: 方程组阶数（``action_dim``）。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32

    def _body_source():
        """把 ``dim`` 阶的 "Cholesky + 前代 + 回代 + 收尾" 写成全展开的直线代码。

        命名：``d{j}`` 是 ``L`` 的对角元，``l{i}_{j}``（``i > j``）是下三角元，
        ``y{i}`` 是前代结果，``x{i}`` 是 ``δ``。生成的每一行都只依赖前面的行。
        """
        out = []
        # A = L Lᵀ，逐列：先对角元，再该列的下三角元。
        for j in range(dim):
            sub = "".join(f" - l{j}_{k} * l{j}_{k}" for k in range(j))
            out.append(f"d{j} = pl.simt.sqrt(a[row, {j}, {j}]{sub})")
            for i in range(j + 1, dim):
                sub = "".join(f" - l{i}_{k} * l{j}_{k}" for k in range(j))
                out.append(f"l{i}_{j} = (a[row, {i}, {j}]{sub}) / d{j}")
        # L y = -JᵀR（负号在这里吃掉，省一个 aten kernel）。
        for i in range(dim):
            sub = "".join(f" - l{i}_{k} * y{k}" for k in range(i))
            out.append(f"y{i} = (-jt_error[row, {i}]{sub}) / d{i}")
        # Lᵀ δ = y，倒着解。
        for i in range(dim - 1, -1, -1):
            sub = "".join(f" - l{k}_{i} * x{k}" for k in range(i + 1, dim))
            out.append(f"x{i} = (y{i}{sub}) / d{i}")
        # 收尾：和上游 kernel 同一个表达式。
        out.append("lam = lambda_damping[row]")
        for i in range(dim):
            out.append(f"out_pos[row, {i}] = joint_position_in[row, {i}] + x{i}")
            term = f"x{i} * (lam * x{i} - jt_error[row, {i}])"
            out.append(f"pred = {term}" if i == 0 else f"pred = pred + {term}")
        out.append("out_pred[row] = 0.5 * pred")
        inner = "\n".join(" " * 12 + line for line in out)
        return (
            "def body(a, jt_error, lambda_damping, joint_position_in, out_pos, out_pred):\n"
            f"    start = pl.simt.block_idx().x * {threads} + pl.simt.linear_thread_idx()\n"
            "    step = pl.simt.grid_dim().x * pl.simt.block_dim().x\n"
            f"    for row in pl.range(start, {n}, step):\n{inner}\n"
        )

    # PyPTO 的解析器要能 ``inspect.getsource`` 到 body，而 exec 出来的函数默认取不到源码。
    # 把源码塞进 linecache 之后 ``inspect.getsourcefile`` 就认这个假文件名
    # （CPython 的 ``getsourcefile`` 最后一条分支正是 ``filename in linecache.cache``）。
    source = _body_source()
    filename = f"<{_MODULE} d{dim} t{threads} n{n}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"pl": pl}
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102
    body = pl.simt.function(max_threads=threads)(namespace["body"])

    @pl.jit(name=f"curobo_lm_solve_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        a: pl.Tensor[[n, dim, dim], fp32],
        jt_error: pl.Tensor[[n, dim], fp32],
        lambda_damping: pl.Tensor[[n], fp32],
        joint_position_in: pl.Tensor[[n, dim], fp32],
        out_pos: pl.Tensor[[n, dim], fp32],
        out_pred: pl.Tensor[[n], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(a, jt_error, lambda_damping, joint_position_in, out_pos, out_pred),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
LM_SOLVE_SOURCE_SHA = "a70d922c80865974"

pypto.register("lm_solve", _build, LM_SOLVE_SOURCE_SHA)
pypto.assert_fresh("lm_solve")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(a, jt_error, lambda_damping, joint_position_in, out_pos, out_pred):
    """一步 LM 更新：就地写 ``out_pos`` ``(n, dim)`` 与 ``out_pred`` ``(n,)``。

    ``a`` 是 ``(n, dim, dim)`` 的 ``JᵀJ + λI``（**不是**它的 Cholesky 因子——分解在
    kernel 里做）。形状语义见 :func:`cannrobo.warp_ref.lm_step.lm_step`。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    if not pypto.is_available():
        raise RuntimeError(f"{_MODULE}: PyPTO-Pro 不可用")
    n, dim, _ = a.shape
    if n == 0:
        return
    threads = THREADS if THREADS is not None else cc.fill_threads(n)
    kernel = _make_kernel(threads, n, dim)
    kernel[None, cc.workers(n, threads)](
        cc.as_in(a, "a", n * dim * dim, (n, dim, dim), _MODULE),
        cc.as_in(jt_error, "jt_error", n * dim, (n, dim), _MODULE),
        cc.as_in(lambda_damping, "lambda_damping", n, (n,), _MODULE),
        cc.as_in(joint_position_in, "joint_position_in", n * dim, (n, dim), _MODULE),
        cc.as_out(out_pos, "out_pos", n * dim, (n, dim), _MODULE),
        cc.as_out(out_pred, "out_pred", n, (n,), _MODULE),
    )
    STATS["lm_solve"] += 1


__all__ = ["LM_SOLVE_SOURCE_SHA", "MAX_DIM", "STATS", "THREADS", "launch"]
