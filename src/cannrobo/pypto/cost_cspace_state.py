# SPDX-License-Identifier: Apache-2.0
"""c-space 状态代价（``cost/wp_cspace_state.py`` + ``warp_bound_util.py``）的 PyPTO-Pro kernel。

设计稿是 :mod:`cannrobo.metal.cost` 的 ``forward_cspace_state``，一比一搬过来；语义与
``warp_ref`` 的 :func:`cannrobo.warp_ref.cspace_state.forward_cspace_state` 一致，反向仍由
``autograd.Function`` 的 ``backward`` 乘 cotangent。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(batch, horizon, dof)`` 元素，纯逐元素，没有任何
跨线程依赖，线程只写自己那一格的六个缓冲。``items = b·h·dof``（franka 的 trajopt 是
32×31×7 ≈ 7e3、MPC 是 1×31×7 ≈ 2e2），所以 ``threads`` 取中等偏小。

**内存**：零 UB 占用，无 GM 暂存。线程内约 25 个 fp32 寄存器。

**五个开关全是闭包常量**（``compute_effort`` / ``write_state_grad`` / ``write_effort_grad``
/ ``retime_weights`` / ``retime_regularization_weights``），对应 Metal 版那个 ``flags`` 位图。
``write_*_grad`` 为假时**一个字节都不碰**梯度缓冲（保留调用方的旧值，与 Warp 一致）。

**``aggregate_bound_cost`` 的早退换成"越界量为 0 时照算"**：上游在界内直接 ``return``，
这里让 helper 只返回越界量 ``delta``（界内为 0），代价与梯度照常乘——``w * 0`` 与
``0.5 * 0 * 0`` 都是 0，和早退完全等价，而且少一层分支。torch 版用的也是这条等价式。

**数值**：fp32，``dt`` 幂与权重的乘法顺序逐式照抄上游（``dt_sq * w``、``dt_cu * w``）。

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

#: 一个 block 的线程数。``items = b·h·dof``（10^2–10^4），实测扫描见
#: ``docs/pypto-notes.md`` §11.3。基准脚本靠改这个模块级变量扫描，所以它必须进 kernel 名。
THREADS = 64

_MODULE = "cannrobo.pypto.cost_cspace_state"

#: 启动统计（可观测性）。
STATS = {"cspace_state": 0}


def _build(
    threads,
    num_rows,
    batch,
    horizon,
    dof,
    num_targets,
    compute_effort,
    write_state_grad,
    write_effort_grad,
    retime_weights,
    retime_regularization_weights,
):
    """造一个 c-space 状态代价 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        threads: 一个 block 的线程数（同时进 kernel 名）。
        num_rows: ``batch * horizon * dof``。
        batch / horizon / dof: 状态张量的三个维度。
        num_targets: ``target_joint_position`` 的行数。
        compute_effort: 是否计入力矩限与力矩 / 能量正则。
        write_state_grad: 是否写位置 / 速度 / 加速度 / 加加速度梯度缓冲。
        write_effort_grad: 是否写力矩梯度缓冲。
        retime_weights: 限罚权重是否乘 ``dt`` 幂。
        retime_regularization_weights: 正则权重是否乘 ``dt`` 幂。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    rows_per_batch = horizon * dof
    last_step = horizon - 1

    @pl.simt.function
    def bound_delta(value, lower, upper, eta):
        """``shrink_bounds_with_activation_distance`` + 越界量（界内 0）。

        上游 ``aggregate_bound_cost`` 在界内直接 return；这里返回 0，调用方照常乘权重，
        结果完全相同（``w * 0 == 0``）。
        """
        span = upper - lower
        lo = lower + eta * span
        hi = upper - eta * span
        delta = 0.0
        if value < lo:
            delta = value - lo
        elif value > hi:
            delta = value - hi
        return delta

    @pl.simt.function(max_threads=threads)
    def body(
        pos,
        vel,
        acc,
        jerk,
        effort,
        state_dt,
        target_joint_position,
        idxs_target,
        p_b,
        v_b,
        a_b,
        j_b,
        effort_b,
        weight,
        activation_distance,
        reg_weight,
        cspace_target_weight,
        cspace_non_terminal_weight_factor,
        cspace_target_dof_weight,
        out_cost,
        out_gp,
        out_gv,
        out_ga,
        out_gj,
        out_gtau,
    ):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        eta_p = activation_distance[0]
        eta_v = activation_distance[1]
        eta_a = activation_distance[2]
        eta_j = activation_distance[3]
        eta_e = activation_distance[4]
        for row in pl.range(start, num_rows, step):
            b_id = row // rows_per_batch
            rest = row - b_id * rows_per_batch
            h_id = rest // dof
            d_id = rest - h_id * dof
            dt = state_dt[b_id]
            w0 = weight[0]
            w1 = weight[1]
            w2 = weight[2]
            w3 = weight[3]
            w4 = weight[4]
            r0 = reg_weight[0]
            r1 = reg_weight[1]
            r2 = reg_weight[2]
            r3 = reg_weight[3]
            r4 = reg_weight[4]
            dt_sq = dt * dt
            dt_cu = dt_sq * dt
            if retime_weights:
                w1 = dt * w1
                w2 = dt_sq * w2
                w3 = dt_cu * w3
            if retime_regularization_weights:
                r0 = dt * r0
                r1 = dt_sq * r1
                r2 = dt_cu * r2
                r4 = dt * r4
            cp = pos[b_id, h_id, d_id]
            cv = vel[b_id, h_id, d_id]
            ca = acc[b_id, h_id, d_id]
            cjk = jerk[b_id, h_id, d_id]
            # --- 五组限的二次罚（aggregate_bound_cost）---------------------------
            delta = bound_delta(cp, p_b[0, d_id], p_b[1, d_id], eta_p)
            wd = w0 * delta
            cost = 0.5 * wd * delta
            gp = wd
            delta = bound_delta(cv, v_b[0, d_id], v_b[1, d_id], eta_v)
            wd = w1 * delta
            cost = cost + 0.5 * wd * delta
            gv = wd
            delta = bound_delta(ca, a_b[0, d_id], a_b[1, d_id], eta_a)
            wd = w2 * delta
            cost = cost + 0.5 * wd * delta
            ga = wd
            delta = bound_delta(cjk, j_b[0, d_id], j_b[1, d_id], eta_j)
            wd = w3 * delta
            cost = cost + 0.5 * wd * delta
            gj = wd
            ce = 0.0
            gt = 0.0
            if compute_effort:
                ce = effort[b_id, h_id, d_id]
                if w4 > 0.0:
                    delta = bound_delta(ce, effort_b[0, d_id], effort_b[1, d_id], eta_e)
                    wd = w4 * delta
                    cost = cost + 0.5 * wd * delta
                    gt = gt + wd
            # --- 目标构型项（非末步衰减 × 每关节权重）----------------------------
            tw = cspace_target_weight[0]
            if tw > 0.0:
                if h_id < last_step:
                    tw = tw * cspace_non_terminal_weight_factor[0]
            if tw > 0.0:
                tw = tw * cspace_target_dof_weight[d_id]
                if tw > 0.0:
                    # 上游只在权重 > 0 时读目标；越界下标在上游是未定义行为，这里钳住，
                    # 免得在设备上读到别人的内存（钳法与 torch 版一致）。
                    t_id = idxs_target[b_id]
                    if t_id < 0:
                        t_id = 0
                    if t_id >= num_targets:
                        t_id = 0
                    err = cp - target_joint_position[t_id, d_id]
                    cost = cost + tw * err * err
                    gp = gp + 2.0 * tw * err
            # --- L2 正则与能量正则 ----------------------------------------------
            if r0 > 0.0:
                wd = r0 * cv
                cost = cost + 0.5 * wd * cv
                gv = gv + wd
            if r1 > 0.0:
                wd = r1 * ca
                cost = cost + 0.5 * wd * ca
                ga = ga + wd
            if r2 > 0.0:
                wd = r2 * cjk
                cost = cost + 0.5 * wd * cjk
                gj = gj + wd
            if compute_effort:
                if r3 > 0.0:
                    wd = r3 * ce
                    cost = cost + 0.5 * wd * ce
                    gt = gt + wd
                if r4 > 0.0:
                    energy = ce * cv * dt
                    cost = cost + r4 * energy * energy
                    gt = gt + 2.0 * r4 * energy * cv * dt
                    gv = gv + 2.0 * r4 * energy * ce * dt
            out_cost[b_id, h_id, d_id] = cost
            if write_state_grad:
                out_gp[b_id, h_id, d_id] = gp
                out_gv[b_id, h_id, d_id] = gv
                out_ga[b_id, h_id, d_id] = ga
                out_gj[b_id, h_id, d_id] = gj
            if write_effort_grad:
                out_gtau[b_id, h_id, d_id] = gt

    @pl.jit(name=f"curobo_cost_cspace_state_{_SHA}_t{threads}_{cc.shape_tag(locals())}")
    def kernel(
        pos: pl.Tensor[[batch, horizon, dof], fp32],
        vel: pl.Tensor[[batch, horizon, dof], fp32],
        acc: pl.Tensor[[batch, horizon, dof], fp32],
        jerk: pl.Tensor[[batch, horizon, dof], fp32],
        effort: pl.Tensor[[batch, horizon, dof], fp32],
        state_dt: pl.Tensor[[batch], fp32],
        target_joint_position: pl.Tensor[[num_targets, dof], fp32],
        idxs_target: pl.Tensor[[batch], int32],
        p_b: pl.Tensor[[2, dof], fp32],
        v_b: pl.Tensor[[2, dof], fp32],
        a_b: pl.Tensor[[2, dof], fp32],
        j_b: pl.Tensor[[2, dof], fp32],
        effort_b: pl.Tensor[[2, dof], fp32],
        weight: pl.Tensor[[5], fp32],
        activation_distance: pl.Tensor[[5], fp32],
        reg_weight: pl.Tensor[[5], fp32],
        cspace_target_weight: pl.Tensor[[1], fp32],
        cspace_non_terminal_weight_factor: pl.Tensor[[1], fp32],
        cspace_target_dof_weight: pl.Tensor[[dof], fp32],
        out_cost: pl.Tensor[[batch, horizon, dof], fp32],
        out_gp: pl.Tensor[[batch, horizon, dof], fp32],
        out_gv: pl.Tensor[[batch, horizon, dof], fp32],
        out_ga: pl.Tensor[[batch, horizon, dof], fp32],
        out_gj: pl.Tensor[[batch, horizon, dof], fp32],
        out_gtau: pl.Tensor[[batch, horizon, dof], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=threads,
                args=(
                    pos,
                    vel,
                    acc,
                    jerk,
                    effort,
                    state_dt,
                    target_joint_position,
                    idxs_target,
                    p_b,
                    v_b,
                    a_b,
                    j_b,
                    effort_b,
                    weight,
                    activation_distance,
                    reg_weight,
                    cspace_target_weight,
                    cspace_non_terminal_weight_factor,
                    cspace_target_dof_weight,
                    out_cost,
                    out_gp,
                    out_gv,
                    out_ga,
                    out_gj,
                    out_gtau,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（:data:`THREADS` 另外以 ``t{threads}`` 进名字）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行。
CSPACE_STATE_SOURCE_SHA = "7a26fab562ce3804"

pypto.register("cost_cspace_state", _build, CSPACE_STATE_SOURCE_SHA)
pypto.assert_fresh("cost_cspace_state")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch(
    pos,
    vel,
    acc,
    jerk,
    effort,
    state_dt,
    target_joint_position,
    idxs_target_joint_position,
    p_b,
    v_b,
    a_b,
    j_b,
    effort_b,
    weight,
    activation_distance,
    squared_l2_regularization_weights,
    cspace_target_weight,
    cspace_non_terminal_weight_factor,
    cspace_target_dof_weight,
    out_cost,
    out_gp,
    out_gv,
    out_ga,
    out_gj,
    out_gtau,
    compute_effort,
    write_state_grad,
    write_effort_grad,
    retime_weights,
    retime_regularization_weights,
):
    """启动 c-space 状态代价 kernel，结果写进代价与五个梯度缓冲。

    形状与 :func:`cannrobo.warp_ref.cspace_state.forward_cspace_state` 相同。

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
    num_targets = max(target_joint_position.numel() // dof, 1)

    def state(tensor, name):
        return cc.as_in(tensor, name, num_rows, shape, _MODULE)

    def out(tensor, name):
        return cc.as_out(tensor, name, num_rows, shape, _MODULE)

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
        bool(compute_effort),
        bool(write_state_grad),
        bool(write_effort_grad),
        bool(retime_weights),
        bool(retime_regularization_weights),
    )
    # 开关为假时 kernel 一个字节都不碰对应 buffer（保留调用方旧值），但形参必须在，
    # 所以照常绑定——调用方的梯度缓冲一直是 (b, h, dof) 的连续张量，不需要哑 buffer。
    kernel[None, cc.workers(num_rows, threads)](
        state(pos, "pos"),
        state(vel, "vel"),
        state(acc, "acc"),
        state(jerk, "jerk"),
        state(effort, "effort"),
        cc.as_in(state_dt, "state_dt", b, (b,), _MODULE),
        cc.as_in(
            target_joint_position,
            "target_joint_position",
            num_targets * dof,
            (num_targets, dof),
            _MODULE,
        ),
        cc.as_int(idxs_target_joint_position, "idxs_target_joint_position", b, (b,), _MODULE),
        limit(p_b, "p_b"),
        limit(v_b, "v_b"),
        limit(a_b, "a_b"),
        limit(j_b, "j_b"),
        limit(effort_b, "effort_limit"),
        cc.as_in(weight, "weight", 5, (5,), _MODULE),
        cc.as_in(activation_distance, "activation_distance", 5, (5,), _MODULE),
        cc.as_in(
            squared_l2_regularization_weights,
            "squared_l2_regularization_weights",
            5,
            (5,),
            _MODULE,
        ),
        cc.as_in(cspace_target_weight, "cspace_target_weight", 1, (1,), _MODULE),
        cc.as_in(
            cspace_non_terminal_weight_factor,
            "cspace_non_terminal_weight_factor",
            1,
            (1,),
            _MODULE,
        ),
        cc.as_in(cspace_target_dof_weight, "cspace_target_dof_weight", dof, (dof,), _MODULE),
        out(out_cost, "out_cost"),
        out(out_gp, "out_gp"),
        out(out_gv, "out_gv"),
        out(out_ga, "out_ga"),
        out(out_gj, "out_gj"),
        out(out_gtau, "out_gtau"),
    )
    STATS["cspace_state"] += 1


__all__ = ["CSPACE_STATE_SOURCE_SHA", "STATS", "THREADS", "launch"]
