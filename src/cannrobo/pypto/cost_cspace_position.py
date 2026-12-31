# SPDX-License-Identifier: Apache-2.0
"""c-space 位置代价（``cost/wp_cspace_position.py``）的 PyPTO-Pro kernel（仅 npu）。

Metal 版没有这个算子，所以这里直接按上游 Warp kernel ``_forward_cspace_position`` 与
``warp_ref`` 的 :func:`cannrobo.warp_ref.cspace_position.forward_cspace_position` 翻译；
反向仍由 ``autograd.Function`` 的 ``backward`` 乘 cotangent。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(batch, horizon, dof)`` 元素，纯逐元素，没有跨线程
依赖。``items = b·h·dof``（IK 是 32×1×7 ≈ 2e2），量级小，所以 ``threads`` 取小。

**内存**：零 UB 占用，无 GM 暂存。线程内约 20 个 fp32 寄存器。

**``dt > 0`` 才读当前状态**：上游在 ``state_dt[cur_id] > 0`` 时才读 ``current_position``、
在加速度正则权重 > 0 时才读 ``current_velocity``——批量 IK 只给 1 行当前状态、``dt`` 全 0、
下标却是问题序号，所以这两个读必须在门里面（torch 版做不到条件 gather，只能钳下标 + 掩码，
kernel 版反而更贴上游）。为了不在设备上读到越界内存，行下标仍按行数钳住。

**``dt`` 幂的结合顺序照抄上游 Warp**（``acc_reg_w *= dt_sq``，不是 ``* dt * dt``）：
和 ``warp_ref`` 的 torch 版差一个 ulp 量级，但和 Warp oracle 逐式一致。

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

#: 一个 block 的线程数。``items = b·h·dof``（10^2–10^3），取小才铺得开核。
THREADS = 32

_MODULE = "cannrobo.pypto.cost_cspace_position"

#: 启动统计（可观测性）。
STATS = {"cspace_position": 0}


def _build(
    threads,
    num_rows,
    batch,
    horizon,
    dof,
    num_targets,
    num_states,
    num_dt,
    compute_effort,
    write_state_grad,
    write_effort_grad,
):
    """造一个 c-space 位置代价 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        num_rows: ``batch * horizon * dof``。
        batch / horizon / dof: 状态张量的三个维度。
        num_targets: ``cspace_target`` 的行数。
        num_states: ``current_position`` / ``current_velocity`` 的行数。
        num_dt: ``state_dt`` 的元素数。
        compute_effort: 是否计入力矩限。
        write_state_grad: 是否写位置梯度缓冲。
        write_effort_grad: 是否写力矩梯度缓冲。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    rows_per_batch = horizon * dof

    @pl.simt.function
    def bound_delta(value, lower, upper):
        """``aggregate_bound_cost`` 的越界量（界内 0，等价于上游的早退）。"""
        delta = 0.0
        if value < lower:
            delta = value - lower
        elif value > upper:
            delta = value - upper
        return delta

    @pl.simt.function(max_threads=threads)
    def body(
        pos,
        effort,
        cspace_target,
        cspace_target_idx,
        p_b,
        effort_b,
        weight,
        activation_distance,
        cspace_target_weight,
        cspace_target_dof_weight,
        reg_weight,
        current_position,
        current_velocity,
        idxs_current_state,
        v_b,
        state_dt,
        out_cost,
        out_gp,
        out_gtau,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        eta_p = activation_distance[0]
        eta_tau = activation_distance[1]
        w = weight[0]
        tau_w = weight[1]
        for row in pl.range(start, num_rows, step):
            b_id = row // rows_per_batch
            rest = row - b_id * rows_per_batch
            h_id = rest // dof
            d_id = rest - h_id * dof
            cur_id = idxs_current_state[b_id]
            # 行下标钳住（上游不钳，但设备上越界读比钳住危险）
            dt_id = cur_id
            if dt_id < 0:
                dt_id = 0
            if dt_id >= num_dt:
                dt_id = 0
            row_id = cur_id
            if row_id < 0:
                row_id = 0
            if row_id >= num_states:
                row_id = 0
            dt = state_dt[dt_id]
            # --- 位置限：先按激活距离收缩，dt > 0 时再用速度限收紧 -----------------
            lower = p_b[0, d_id]
            upper = p_b[1, d_id]
            span = upper - lower
            p_lo = lower + eta_p * span
            p_hi = upper - eta_p * span
            cur_p = 0.0
            if dt > 0.0:
                cur_p = current_position[row_id, d_id]
                # 实参一律先落到局部变量（表达式实参没验过）
                reach_lo = cur_p + v_b[0, d_id] * dt
                reach_hi = cur_p + v_b[1, d_id] * dt
                p_lo = pl.simt.max(p_lo, reach_lo)
                p_hi = pl.simt.min(p_hi, reach_hi)
            cp = pos[b_id, h_id, d_id]
            delta = bound_delta(cp, p_lo, p_hi)
            wd = w * delta
            cost = 0.5 * wd * delta
            gp = wd
            gt = 0.0
            if compute_effort:
                if tau_w > 0.0:
                    lower = effort_b[0, d_id]
                    upper = effort_b[1, d_id]
                    span = upper - lower
                    tau_lo = lower + eta_tau * span
                    tau_hi = upper - eta_tau * span
                    ce = effort[b_id, h_id, d_id]
                    delta = bound_delta(ce, tau_lo, tau_hi)
                    wd = tau_w * delta
                    cost = cost + 0.5 * wd * delta
                    gt = gt + wd
            # --- 目标构型项 ------------------------------------------------------
            tw = cspace_target_weight[0]
            if tw > 0.0:
                tw = tw * cspace_target_dof_weight[d_id]
                if tw > 0.0:
                    t_id = cspace_target_idx[b_id]
                    if t_id < 0:
                        t_id = 0
                    if t_id >= num_targets:
                        t_id = 0
                    err = cp - cspace_target[t_id, d_id]
                    cost = cost + tw * err * err
                    gp = gp + 2.0 * tw * err
            # --- dt > 0 时的隐式速度 / 加速度 L2 正则（权重乘 dt 幂）--------------
            if dt > 0.0:
                vw = reg_weight[0]
                aw = reg_weight[1]
                if vw > 0.0 or aw > 0.0:
                    dt_sq = dt * dt
                    vw = vw * dt
                    aw = aw * dt_sq
                    v_imp = (cp - cur_p) / dt
                    if vw > 0.0:
                        cost = cost + 0.5 * vw * v_imp * v_imp
                        gp = gp + vw * v_imp / dt
                    if aw > 0.0:
                        a_imp = (v_imp - current_velocity[row_id, d_id]) / dt
                        cost = cost + 0.5 * aw * a_imp * a_imp
                        gp = gp + aw * a_imp / dt_sq
            out_cost[b_id, h_id, d_id] = cost
            if write_state_grad:
                out_gp[b_id, h_id, d_id] = gp
            if write_effort_grad:
                out_gtau[b_id, h_id, d_id] = gt

    @pl.jit(name=f"curobo_cost_cspace_pos_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        pos: pl.Tensor[[batch, horizon, dof], fp32],
        effort: pl.Tensor[[batch, horizon, dof], fp32],
        cspace_target: pl.Tensor[[num_targets, dof], fp32],
        cspace_target_idx: pl.Tensor[[batch], int32],
        p_b: pl.Tensor[[2, dof], fp32],
        effort_b: pl.Tensor[[2, dof], fp32],
        weight: pl.Tensor[[2], fp32],
        activation_distance: pl.Tensor[[2], fp32],
        cspace_target_weight: pl.Tensor[[1], fp32],
        cspace_target_dof_weight: pl.Tensor[[dof], fp32],
        reg_weight: pl.Tensor[[2], fp32],
        current_position: pl.Tensor[[num_states, dof], fp32],
        current_velocity: pl.Tensor[[num_states, dof], fp32],
        idxs_current_state: pl.Tensor[[batch], int32],
        v_b: pl.Tensor[[2, dof], fp32],
        state_dt: pl.Tensor[[num_dt], fp32],
        out_cost: pl.Tensor[[batch, horizon, dof], fp32],
        out_gp: pl.Tensor[[batch, horizon, dof], fp32],
        out_gtau: pl.Tensor[[batch, horizon, dof], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    pos,
                    effort,
                    cspace_target,
                    cspace_target_idx,
                    p_b,
                    effort_b,
                    weight,
                    activation_distance,
                    cspace_target_weight,
                    cspace_target_dof_weight,
                    reg_weight,
                    current_position,
                    current_velocity,
                    idxs_current_state,
                    v_b,
                    state_dt,
                    out_cost,
                    out_gp,
                    out_gtau,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
CSPACE_POSITION_SOURCE_SHA = "5be46691dfb36d61"

pypto.register("cost_cspace_position", _build, CSPACE_POSITION_SOURCE_SHA)
pypto.assert_fresh("cost_cspace_position")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(
    pos,
    effort,
    cspace_target,
    cspace_target_idx,
    p_b,
    effort_b,
    weight,
    activation_distance,
    cspace_target_weight,
    cspace_target_dof_weight,
    squared_l2_reg_weight,
    current_position,
    current_velocity,
    idxs_current_state,
    v_b,
    state_dt,
    out_cost,
    out_gp,
    out_gtau,
    compute_effort,
    write_state_grad,
    write_effort_grad,
):
    """启动 c-space 位置代价 kernel，结果写进代价与两个梯度缓冲。

    形状与 :func:`cannrobo.warp_ref.cspace_position.forward_cspace_position` 相同。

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
    num_targets = max(cspace_target.numel() // dof, 1)
    num_states = max(current_position.numel() // dof, 1)
    num_dt = state_dt.numel()

    def state(tensor, name):
        return cc.as_in(tensor, name, num_rows, shape, _MODULE)

    def limit(tensor, name):
        return cc.as_in(tensor, name, 2 * dof, (2, dof), _MODULE)

    threads = THREADS
    kernel = _make_kernel(
        threads,
        num_rows,
        b,
        h,
        dof,
        num_targets,
        num_states,
        num_dt,
        bool(compute_effort),
        bool(write_state_grad),
        bool(write_effort_grad),
    )
    kernel[None, cc.workers(num_rows, threads)](
        state(pos, "pos"),
        state(effort, "joint_torque"),
        cc.as_in(
            cspace_target, "cspace_target", num_targets * dof, (num_targets, dof), _MODULE
        ),
        cc.as_int(cspace_target_idx, "cspace_target_idx", b, (b,), _MODULE),
        limit(p_b, "p_l"),
        limit(effort_b, "effort_limit"),
        cc.as_in(weight, "weight", 2, (2,), _MODULE),
        cc.as_in(activation_distance, "activation_distance", 2, (2,), _MODULE),
        cc.as_in(cspace_target_weight, "cspace_target_weight", 1, (1,), _MODULE),
        cc.as_in(cspace_target_dof_weight, "cspace_target_dof_weight", dof, (dof,), _MODULE),
        cc.as_in(squared_l2_reg_weight, "squared_l2_regularization_weight", 2, (2,), _MODULE),
        cc.as_in(
            current_position,
            "current_position",
            num_states * dof,
            (num_states, dof),
            _MODULE,
        ),
        cc.as_in(
            current_velocity,
            "current_velocity",
            num_states * dof,
            (num_states, dof),
            _MODULE,
        ),
        cc.as_int(idxs_current_state, "idxs_current_state", b, (b,), _MODULE),
        limit(v_b, "v_b"),
        cc.as_in(state_dt, "state_dt", num_dt, (num_dt,), _MODULE),
        cc.as_out(out_cost, "out_cost", num_rows, shape, _MODULE),
        cc.as_out(out_gp, "out_gp", num_rows, shape, _MODULE),
        cc.as_out(out_gtau, "out_gtau", num_rows, shape, _MODULE),
    )
    STATS["cspace_position"] += 1


__all__ = ["CSPACE_POSITION_SOURCE_SHA", "STATS", "THREADS", "launch"]
