# SPDX-License-Identifier: Apache-2.0
"""c-space L2 距离代价（``cost/wp_torch_cspace_dist.py`` 的 ``forward_l2_warp``）的 PyPTO-Pro kernel。

Metal 版没有这个算子，直接按上游 Warp kernel 与
:func:`cannrobo.warp_ref.cspace_dist.forward_l2` 翻译；反向仍由 ``autograd.Function`` 的
``backward`` 乘 cotangent，逐 dof 代价的求和（``out_cost_dof.sum(-1)``）也仍在 torch 里。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(batch, horizon, dof)`` 元素，纯逐元素。
``items = b·h·dof``（IK 是 32×1×7），所以 ``threads`` 取小。

**权重为 0 的元素一个字节都不写**（缓冲里保留旧值），和上游 kernel 的早退完全一致——
这是这个算子唯一容易写错的语义，torch 版靠 ``torch.where(active, ..., 旧值)`` 复现，
kernel 版直接 ``if w != 0.0:`` 包住两次写。

**内存**：零 UB 占用，无 GM 暂存，线程内不到 10 个 fp32 寄存器。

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
# ruff: noqa: PLR1730

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import cost_common as cc

#: 一个 block 的线程数。``items = b·h·dof``（10^2–10^3），取小才铺得开核。
THREADS = 32

_MODULE = "cannrobo.pypto.cost_l2"

#: 启动统计（可观测性）。
STATS = {"l2": 0}


def _build(threads, num_rows, batch, horizon, dof, num_targets, write_grad):
    """造一个 L2 距离代价 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        num_rows: ``batch * horizon * dof``。
        batch / horizon / dof: 状态张量的三个维度。
        num_targets: ``target`` 的行数。
        write_grad: 是否写位置梯度缓冲。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    rows_per_batch = horizon * dof
    last_step = horizon - 1

    @pl.simt.function(max_threads=threads)
    def body(
        pos,
        target,
        target_idx,
        weight,
        terminal_dof_weight,
        non_terminal_dof_weight,
        out_cost,
        out_gp,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        w0 = weight[0]
        for row in pl.range(start, num_rows, step):
            b_id = row // rows_per_batch
            rest = row - b_id * rows_per_batch
            h_id = rest // dof
            d_id = rest - h_id * dof
            if h_id < last_step:
                rw = non_terminal_dof_weight[d_id]
            else:
                rw = terminal_dof_weight[d_id]
            w = rw * w0
            # 权重为 0 时上游直接 return：一个字节都不写，缓冲保留旧值。
            if w != 0.0:
                t_id = target_idx[b_id]
                if t_id < 0:
                    t_id = 0
                if t_id >= num_targets:
                    t_id = 0
                err = pos[b_id, h_id, d_id] - target[t_id, d_id]
                out_cost[b_id, h_id, d_id] = w * err * err
                if write_grad:
                    out_gp[b_id, h_id, d_id] = 2.0 * w * err

    @pl.jit(name=f"curobo_cost_l2_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        pos: pl.Tensor[[batch, horizon, dof], fp32],
        target: pl.Tensor[[num_targets, dof], fp32],
        target_idx: pl.Tensor[[batch], int32],
        weight: pl.Tensor[[1], fp32],
        terminal_dof_weight: pl.Tensor[[dof], fp32],
        non_terminal_dof_weight: pl.Tensor[[dof], fp32],
        out_cost: pl.Tensor[[batch, horizon, dof], fp32],
        out_gp: pl.Tensor[[batch, horizon, dof], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    pos,
                    target,
                    target_idx,
                    weight,
                    terminal_dof_weight,
                    non_terminal_dof_weight,
                    out_cost,
                    out_gp,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
L2_SOURCE_SHA = "a2786bff82664567"

pypto.register("cost_l2", _build, L2_SOURCE_SHA)
pypto.assert_fresh("cost_l2")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(
    pos,
    target,
    target_idx,
    weight,
    terminal_dof_weight,
    non_terminal_dof_weight,
    out_cost_dof,
    out_gp,
    write_grad,
):
    """启动 L2 距离代价 kernel；逐 dof 代价与梯度就地写进调用方缓冲。

    形状与 :func:`cannrobo.warp_ref.cspace_dist.forward_l2` 相同；
    ``non_terminal_dof_weight`` 只用平铺后的前 ``dof`` 个元素（与上游 kernel 的寻址一致）。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / fp32 / 连续 / 元素数要求。
    """
    if not pypto.is_available():
        raise RuntimeError(f"{_MODULE}: PyPTO-Pro 不可用")
    b, h, dof = pos.shape
    num_rows = b * h * dof
    if num_rows == 0:
        return
    shape = (b, h, dof)
    num_targets = max(target.numel() // dof, 1)

    threads = THREADS
    kernel = _make_kernel(threads, num_rows, b, h, dof, num_targets, bool(write_grad))
    kernel[None, cc.workers(num_rows, threads)](
        cc.as_in(pos, "pos", num_rows, shape, _MODULE),
        cc.as_in(target, "target", num_targets * dof, (num_targets, dof), _MODULE),
        cc.as_int(target_idx, "target_idx", b, (b,), _MODULE),
        cc.as_in(weight, "weight", 1, (1,), _MODULE),
        cc.as_in(terminal_dof_weight, "terminal_dof_weight", dof, (dof,), _MODULE),
        cc.as_in(non_terminal_dof_weight, "non_terminal_dof_weight", dof, (dof,), _MODULE),
        cc.as_out(out_cost_dof, "out_cost_dof", num_rows, shape, _MODULE),
        cc.as_out(out_gp, "out_gp", num_rows, shape, _MODULE),
    )
    STATS["l2"] += 1


__all__ = ["L2_SOURCE_SHA", "STATS", "THREADS", "launch"]
