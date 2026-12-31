# SPDX-License-Identifier: Apache-2.0
"""每个时间步满足速度/加速度/加加速度上限所需 dt 的 PyPTO-Pro kernel（仅 npu 设备）。

复刻上游 ``bspline_time_scaled_dt_kernel``，设计稿是 :mod:`cannrobo.metal.bspline` 的
``bspline_time_scaled_dt``。B 样条求值部分与 :mod:`cannrobo.pypto.bspline` 完全同构
（同样的常量表、同样的 ``basis_at`` / ``fixed_knot`` helper、同样的边界语义），这里只记差异。

## 设计说明

**工作单元**：一个 SIMT 线程负责一个 ``(batch, 时间步)``，dof 维在线程内串行取最大缩放。
上游是 warp 内 shuffle 取 max（max 与顺序无关，所以串行与并行逐位相同）。
线程只写 ``out_dt_per_timestep[b * T + h]`` 这一个格子，没有原子操作。

**为什么不并行 dof**：输出是沿 dof 的 max，跨线程归约需要 UB 级原子（950PR 没有）或
换一次 kernel 启动（~110 µs 的启动地板）。franka 的 dof 是 7，串行 7 次完胜一次额外启动。

**只算 (v, a, j)，不算位置**：上游 ``bspline_eval`` 返回 ``float4`` 然后只用 y/z/w。
位置那条点积链不影响另外三条，所以这里整条跳过——省掉四分之一的基函数计算，
结果逐位相同。

**开立方**：SIMT 没有 ``pl.simt.pow``（实测，技能库文档里没写），用
``exp2(log2(x) * (1/3))`` 代替 ``pow(x, 1/3)``。与 ``torch.pow`` 对比最大相对误差
**1.4e-07**（随机 0–100 的 64 个点），``x == 0`` 时给 0（``log2(0) = -inf``、
``exp2(-inf) = 0``）；缩放系数的量级在 1e0，这个误差比 golden 的 rtol 低三个数量级。

**dt 上下限**：``minimum_dt`` / ``maximum_dt`` 为负表示不钳位。这里把"钳不钳"和"钳到多少"
一起放进一张按值缓存的 fp32 常量张量（不钳位时下限用 0、上限用 fp32 最大值，而
``required_dt >= 0`` 恒成立，所以等价）。好处是阈值不进编译签名，换一组阈值不用重编。
代价：``required_dt`` 为 NaN 时 ``max/min`` 的结果取决于硬件语义，而上游不钳位时会保留
NaN——轨迹已经发散的场景，不在判据内。

**不能写 ``from __future__ import annotations``**，``assert_fresh`` 只在导入期调用：
原因同 :mod:`cannrobo.pypto.bspline`。

**验证边界**同 :mod:`cannrobo.pypto.bspline`。
"""

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import bspline_common as bc

#: 一个 block 的线程数。``items = batch * padded_horizon``（franka 真实规模 4×81 = 324 行），
#: 按 ``workers = min(vector_core_num, ceil(items / threads))`` 取 64 → 6 个核。这个规模完全被
#: ~100 µs 的启动地板支配，扫宽度量不出差异，所以按规律选而不是扫出来的。
THREADS = 64

#: fp32 的最大有限值，用作"不钳位"时的上限。
_FP32_MAX = 3.4028234663852886e38


def _build(batch, tsteps, dof, n_knots, degree, n_state, n_goal, n_dt, n_impl, use_fma):
    """造一个 time-scaled dt kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        batch: 轨迹条数 B。
        tsteps: ``padded_horizon``。
        dof: 关节数。
        n_knots: 控制点个数。
        degree: 样条阶数 3/4/5。
        n_state: 起始状态张量的元素数（四个 ``start_*`` 必须一致）。
        n_goal: 目标状态张量的元素数。
        n_dt: ``traj_dt`` 的元素数。
        n_impl: 隐式终点标志张量的元素数。
        use_fma: 累加链写成 ``pl.simt.fma`` 还是字面的 ``a * b + c``。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    support = degree + 1
    padded_n_knots = n_knots + support
    knot_stride = n_knots * dof
    num_rows = batch * tsteps
    n_index = tsteps + 1
    steps_limit = (tsteps - 1) // padded_n_knots
    precision = bc.FP32_PRECISION
    one_third = 1.0 / 3.0

    @pl.simt.function
    def mul_add(a, b, c):
        return pl.simt.fma(a, b, c)

    @pl.simt.function
    def mul_add_plain(a, b, c):
        return a * b + c

    madd = mul_add if use_fma else mul_add_plain

    @pl.simt.function
    def basis_at(coeff, factor, i, t, order):
        """``order`` 阶基函数的第 ``i`` 项，与 :mod:`cannrobo.pypto.bspline` 同一份算法。"""
        acc = 0.0
        for j in pl.range(0, support - order):
            power = factor[order, j]
            for _m in pl.range(0, degree - j - order):
                power = power * t
            acc = madd(coeff[i, j], power, acc)
        return acc

    @pl.simt.function
    def fixed_knot(coeff, j, c_vel, c_acc, c_jerk, kdt, kdt2, kdt3):
        """边界固定节点第 ``j`` 项（位置项已被减成 0）。"""
        value = (coeff[0, j] * c_vel) * kdt
        value = madd(coeff[1, j] * c_acc, kdt2, value)
        value = madd(coeff[2, j] * c_jerk, kdt3, value)
        return value

    @pl.simt.function(max_threads=THREADS)
    def body(
        out_dt_per_timestep,
        u_position,
        start_position,
        start_velocity,
        start_acceleration,
        start_jerk,
        goal_position,
        goal_velocity,
        goal_acceleration,
        goal_jerk,
        start_index,
        goal_index,
        traj_dt,
        implicit,
        horizon_source,
        max_velocity,
        max_acceleration,
        max_jerk,
        limits,
        basis_coeff,
        fixed_coeff,
        order_factor,
        index_f32,
    ):
        epsilon = limits[0]
        lower = limits[1]
        upper = limits[2]
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for tid in pl.range(start, num_rows, stride):
            b = tid // tsteps
            h = tid - b * tsteps

            b_offset = start_index[b]
            goal_offset = goal_index[b]
            dt_raw = traj_dt[goal_offset]
            use_implicit = pl.simt.cast(implicit[goal_offset], int32)

            # 与 :mod:`cannrobo.pypto.bspline` 同一套写法：整除单调，先除再钳 steps。
            steps_raw = horizon_source[b] // padded_n_knots
            steps = steps_raw
            if steps_raw > steps_limit:
                steps = steps_limit

            dt_clamped = dt_raw
            if dt_raw < precision:
                dt_clamped = precision
            steps_f = index_f32[steps]
            knot_dt = dt_clamped * steps_f
            knot_dt_2 = knot_dt * knot_dt
            knot_dt_3 = knot_dt * knot_dt * knot_dt

            knot_idx = 0
            t_mod = 0.0
            if steps > 0:
                quotient = h // steps
                knot_idx = quotient
                t_mod = index_f32[h] / steps_f - index_f32[quotient]
            if knot_idx >= padded_n_knots:
                knot_idx = padded_n_knots - 1
                t_mod = 1.0

            need_start = 0
            if knot_idx < support:
                need_start = 1
            need_goal = 0
            if use_implicit != 0:
                if knot_idx > n_knots - 1:
                    need_goal = 1
            else:
                if knot_idx > n_knots:
                    need_goal = 1

            loop_start = support - knot_idx
            loop_implicit = knot_idx - n_knots + 1
            loop_replicate = knot_idx - n_knots

            scale = 0.0
            for d in pl.range(0, dof):
                c_position = 0.0
                c_velocity = 0.0
                c_acceleration = 0.0
                c_jerk = 0.0
                if need_start != 0:
                    ci = b_offset * dof + d
                    c_position = start_position[ci]
                    c_velocity = start_velocity[ci]
                    c_acceleration = start_acceleration[ci]
                    c_jerk = start_jerk[ci]
                elif need_goal != 0:
                    ci = goal_offset * dof + d
                    c_position = goal_position[ci]
                    c_velocity = -goal_velocity[ci]
                    c_acceleration = goal_acceleration[ci]
                    c_jerk = -goal_jerk[ci]

                position_offset = 0.0
                if need_start != 0 or (need_goal != 0 and use_implicit != 0):
                    position_offset = c_position

                replicate_value = u_position[b * knot_stride + (n_knots - 1) * dof + d]

                # 只算一/二/三阶导数：位置那条链不影响它们，整条跳过。
                accumulator_1 = 0.0
                accumulator_2 = 0.0
                accumulator_3 = 0.0
                for i in pl.range(0, support):
                    source = knot_idx - support + i
                    window = 0.0
                    if source >= 0 and source < n_knots:
                        window = u_position[b * knot_stride + source * dof + d]
                    window = window - position_offset
                    if need_start != 0:
                        if i < loop_start:
                            window = fixed_knot(
                                fixed_coeff,
                                knot_idx + i,
                                c_velocity,
                                c_acceleration,
                                c_jerk,
                                knot_dt,
                                knot_dt_2,
                                knot_dt_3,
                            )
                    elif need_goal != 0:
                        if use_implicit != 0 and i >= support - loop_implicit:
                            window = fixed_knot(
                                fixed_coeff,
                                2 * support - 1 - loop_implicit - i,
                                c_velocity,
                                c_acceleration,
                                c_jerk,
                                knot_dt,
                                knot_dt_2,
                                knot_dt_3,
                            )
                        elif use_implicit == 0 and i >= support - loop_replicate:
                            window = replicate_value
                    accumulator_1 = madd(
                        window, basis_at(basis_coeff, order_factor, i, t_mod, 1), accumulator_1
                    )
                    accumulator_2 = madd(
                        window, basis_at(basis_coeff, order_factor, i, t_mod, 2), accumulator_2
                    )
                    accumulator_3 = madd(
                        window, basis_at(basis_coeff, order_factor, i, t_mod, 3), accumulator_3
                    )

                velocity = accumulator_1 / knot_dt
                acceleration = accumulator_2 / knot_dt_2
                jerk = accumulator_3 / knot_dt_3
                velocity_scale = pl.simt.abs(velocity) / max_velocity[d]
                acceleration_scale = pl.simt.sqrt(pl.simt.abs(acceleration) / max_acceleration[d])
                # 没有 pl.simt.pow：exp2(log2(x)/3) 代替 pow(x, 1/3)，实测相对误差 1.4e-07。
                jerk_ratio = pl.simt.abs(jerk) / max_jerk[d]
                # ratio 为 0 时原样留 0（log2(0) 虽然给 -inf、exp2 再给 0，但省掉两次超越函数），
                # 为 NaN 时原样留 NaN（与上游 pow(NaN, 1/3) 一致）。
                jerk_scale = jerk_ratio
                if jerk_ratio > 0.0:
                    jerk_scale = pl.simt.exp2(pl.simt.log2(jerk_ratio) * one_third)
                scale = pl.simt.max(
                    scale, pl.simt.max(velocity_scale, pl.simt.max(acceleration_scale, jerk_scale))
                )

            required = dt_raw * scale * (1.0 + epsilon)
            required = pl.simt.max(required, lower)
            required = pl.simt.min(required, upper)
            out_dt_per_timestep[tid] = required

    @pl.jit(
        name=f"curobo_bspline_tsdt_{_SHA}_t{THREADS}_b{batch}h{tsteps}d{dof}"
        f"k{n_knots}g{degree}s{n_state}l{n_goal}m{n_dt}i{n_impl}f{int(use_fma)}"
    )
    def kernel(
        out_dt_per_timestep: pl.Tensor[[num_rows], fp32],
        u_position: pl.Tensor[[batch * knot_stride], fp32],
        start_position: pl.Tensor[[n_state], fp32],
        start_velocity: pl.Tensor[[n_state], fp32],
        start_acceleration: pl.Tensor[[n_state], fp32],
        start_jerk: pl.Tensor[[n_state], fp32],
        goal_position: pl.Tensor[[n_goal], fp32],
        goal_velocity: pl.Tensor[[n_goal], fp32],
        goal_acceleration: pl.Tensor[[n_goal], fp32],
        goal_jerk: pl.Tensor[[n_goal], fp32],
        start_index: pl.Tensor[[batch], int32],
        goal_index: pl.Tensor[[batch], int32],
        traj_dt: pl.Tensor[[n_dt], fp32],
        implicit: pl.Tensor[[n_impl], uint8],
        horizon_source: pl.Tensor[[batch], int32],
        max_velocity: pl.Tensor[[dof], fp32],
        max_acceleration: pl.Tensor[[dof], fp32],
        max_jerk: pl.Tensor[[dof], fp32],
        limits: pl.Tensor[[3], fp32],
        basis_coeff: pl.Tensor[[support, support], fp32],
        fixed_coeff: pl.Tensor[[3, support], fp32],
        order_factor: pl.Tensor[[4, support], fp32],
        index_f32: pl.Tensor[[n_index], fp32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=THREADS,
                args=(
                    out_dt_per_timestep,
                    u_position,
                    start_position,
                    start_velocity,
                    start_acceleration,
                    start_jerk,
                    goal_position,
                    goal_velocity,
                    goal_acceleration,
                    goal_jerk,
                    start_index,
                    goal_index,
                    traj_dt,
                    implicit,
                    horizon_source,
                    max_velocity,
                    max_acceleration,
                    max_jerk,
                    limits,
                    basis_coeff,
                    fixed_coeff,
                    order_factor,
                    index_f32,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里（治"改体不改名复用旧二进制"）。
#: 影响 codegen 的常量全部也在名字里（``t{THREADS}`` 与形状、阶数、``use_fma``）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
TIME_SCALED_SOURCE_SHA = "6b3b1f6748e9163e"

pypto.register("bspline_time_scaled_dt", _build, TIME_SCALED_SOURCE_SHA)
pypto.assert_fresh("bspline_time_scaled_dt")

_make_kernel = lru_cache(maxsize=32)(_build)


def launch_time_scaled_dt(
    out_dt_per_timestep,
    u_position,
    start_state,
    goal_state,
    start_idx,
    goal_idx,
    traj_dt,
    use_implicit_goal_state,
    max_velocity,
    max_acceleration,
    max_jerk,
    epsilon,
    minimum_dt,
    maximum_dt,
    batch_size,
    padded_horizon,
    dof,
    n_knots,
    degree,
):
    """每个时间步所需的绝对 dt，对应上游 ``bspline_time_scaled_dt_kernel``（一次 kernel 启动）。

    语义与 :func:`cannrobo.backends.torch_ref.trajectory.launch_bspline_time_scaled_dt_kernel`
    相同：按关节取 ``max(|v|/v_max, sqrt(|a|/a_max), cbrt(|j|/j_max))`` 的最大值作为缩放系数，
    ``required_dt = dt * scale * (1 + epsilon)``，``minimum_dt`` / ``maximum_dt`` 为负时不钳位。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / dtype / 连续 / 元素数。
        ValueError: 阶数不在 3/4/5 里。
    """
    from cannrobo.pypto.bspline import _states

    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.bspline_time_scaled_dt: PyPTO-Pro 不可用")
    bc.support_size(degree)
    num_rows = batch_size * padded_horizon
    if num_rows == 0:
        return

    device = u_position.device
    out_dt = bc.out_f32(out_dt_per_timestep, "out_dt_per_timestep", num_rows)
    u_flat = bc.flat_f32(u_position, "u_position", batch_size * n_knots * dof)
    starts, n_state = _states(start_state, "start", dof)
    goals, n_goal = _states(goal_state, "goal", dof)
    start_i = bc.flat_i32(start_idx, "start_idx", batch_size)
    goal_i = bc.flat_i32(goal_idx, "goal_idx", batch_size)
    dt_src = bc.flat_f32(traj_dt, "traj_dt", 1)
    impl = bc.flat_u8(use_implicit_goal_state, "use_implicit_goal_state", 1)
    horizon_i = bc.const_i32(padded_horizon - 1, batch_size, device)
    v_max = bc.flat_f32(max_velocity, "max_velocity", dof)
    a_max = bc.flat_f32(max_acceleration, "max_acceleration", dof)
    j_max = bc.flat_f32(max_jerk, "max_jerk", dof)
    # 不钳位（阈值为负）时下限用 0、上限用 fp32 最大值：required_dt >= 0 恒成立，所以等价。
    lower = max(float(minimum_dt), 0.0)
    upper = float(maximum_dt) if float(maximum_dt) >= 0.0 else _FP32_MAX
    limits = bc.const_f32((float(epsilon), lower, upper), device)
    basis_coeff, fixed_coeff, order_factor = bc.tables(degree, device)
    index_table = bc.index_f32(padded_horizon + 1, device)

    kernel = _make_kernel(
        batch_size,
        padded_horizon,
        dof,
        n_knots,
        degree,
        n_state,
        n_goal,
        dt_src.numel(),
        impl.numel(),
        bool(bc.USE_FMA),
    )
    kernel[None, bc.workers(num_rows, THREADS)](
        out_dt,
        u_flat,
        starts[0],
        starts[1],
        starts[2],
        starts[3],
        goals[0],
        goals[1],
        goals[2],
        goals[3],
        start_i,
        goal_i,
        dt_src,
        impl,
        horizon_i,
        v_max,
        a_max,
        j_max,
        limits,
        basis_coeff,
        fixed_coeff,
        order_factor,
        index_table,
    )
    bc.STATS["bspline_time_scaled_dt"] += 1
    bc.CALLS["time_scaled_dt"] += 1


__all__ = ["THREADS", "TIME_SCALED_SOURCE_SHA", "launch_time_scaled_dt"]
