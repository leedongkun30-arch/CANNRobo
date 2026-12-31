# SPDX-License-Identifier: Apache-2.0
"""B 样条前向插值的 PyPTO-Pro kernel（仅 npu 设备）：前向与"统一 dt"两个入口共用一份 kernel。

复刻上游 ``interpolate_bspline_kernel`` 与 ``interpolate_bspline_single_dt_kernel``
（``kernels/trajectory/bspline/bspline_kernel.cuh``）。样条参数化（阶数、虚拟节点、边界约束、
基函数）的完整说明见 :mod:`cannrobo.backends.torch_ref._bspline` 的模块 docstring，
设计稿是 :mod:`cannrobo.metal.bspline` 的 ``bspline_forward`` / ``bspline_single_dt``。

## 设计说明（SKILL.md 要求的 kernel 设计注记）

**工作单元**：一个 SIMT 线程负责一个 ``(batch, 时间步, dof)``，即 ``batch * T * dof`` 个
独立行，线程按 grid-stride 跨步覆盖。线程**只写自己那一行**的
``out_position/velocity/acceleration/jerk``，没有任何原子操作、没有跨线程依赖，
所以结果逐位确定、与 worker 数无关。``h == 0 && d == 0`` 的线程顺带写 ``out_dt[b]``
（和上游同一条规则）。

**为什么两个入口共用一份 kernel**：前向与 single_dt 只差两处——每条轨迹的
``padded_horizon`` 和 dt 从哪儿取。把这两处抽成两个**逐条轨迹的张量形参**：

- ``horizon_src[b]``：前向传一张全是 ``T - 1`` 的常量张量（:func:`bspline_common.const_i32`
  缓存），于是 ``min(horizon_src[b], T-1) + 1 == T``，和 single_dt 的
  ``min(interpolation_horizon[b], T-1) + 1`` 走同一条代码；
- ``dt_index[b]``：前向传 ``goal_idx``（dt 取 ``traj_dt[goal_idx[b]]``），single_dt 传一张
  全 0 的常量张量（dt 取 ``interpolation_dt[0]``）。

好处是**一份源码、一份二进制**（形状相同时），而不是两份几乎一样的函数体——PyPTO 的
解析器不执行函数体，用闭包 flag 分支反而会在设备侧留下真分支。

**为什么 SIMT 而不是 VF**：每行的计算是"按 ``knot_idx`` 取 S 个控制点 → 数据相关的边界
覆盖 → 四条点积链"，连续轴是 dof（franka 只有 1 或 7），而外层 ``batch × T`` 已经有
10^1–10^4 行可铺。SIMT 直通 GM 把 CUDA / Metal 的 kernel 一比一搬过来，完全绕开 UB 地址
手算、bank conflict、``pl.store`` 忽略 stride 这一整类静默错误。**零 UB 占用。**

**为什么常量表走 GM 而不是写成字面量**：三个阶数 × 四阶导数的系数矩阵写成字面量就得给
每个阶数各写一份函数体（解析器不执行函数体，Python 层的 ``for`` 不会被展开）。做成
``(S,S)`` / ``(3,S)`` / ``(4,S)`` 的 fp32 张量之后**一份源码覆盖 3/4/5 三个阶数**，
表最大 144 B、L2 常驻。``float(i)`` 同理走 ``idx_f32`` 查表：SIMT 里 ``pl.simt.cast``
从 ``index`` 出发一概被拒，而 ``t = float(h)/float(steps) - float(h/steps)`` 三个量都是
循环下标或整数除法的结果。

**数值**：fp32，点积链、基函数矩阵乘与固定节点的多项式都走 ``pl.simt.fma``
（:data:`bspline_common.USE_FMA`，进 kernel 名所以可以 A/B）。实测 ``basis_at`` 的输出与
``torch_ref._bspline.basis_all``（Dekker 两积模拟 fma）**逐位相等**——950PR 的硬件 fma
和 nvcc 的收缩结果一致。这条和自碰撞那条链（两种写法都拿不到逐位一致）相反，原因是
加加速度要除以 ``knot_dt^3``（``knot_dt = 0.025`` 时放大 6.4e4 倍），普通乘加的 1 ulp
会被放大到容差之上。

**不能写 ``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，
``@pl.jit`` 解析不出 ``pl.Tensor[...]``，于是**静默**退化成返回原始 Python 函数。
``assert_fresh`` 只在导入期调用，不进调用路径（1.6 ms/次）。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。
"""

from functools import lru_cache

from cannrobo import pypto
from cannrobo.pypto import bspline_common as bc

#: 一个 block 的线程数。按 ``workers = min(vector_core_num, ceil(items / threads))`` 选：
#: ``items = batch * T * dof``，最大的入口是 single_dt（franka 真实规模 4×1000×7 = 28000 行），
#: 256 恰好把 worker 数顶到 56 个核全开。放大到 batch 256（1.79M 行）实测扫描
#: （µs，mean）：64→681、128→352、**256→207**、512→275、1024→452，256 是极值点、两侧都回退。
#: 前向入口的 ``items`` 只有 81 行（franka 的 MPC 是 1×81×1），这时 worker 只有 1 个，
#: 但整次调用 107 µs 里设备时间只占几 µs——完全被启动地板支配，调宽度换不到任何东西，
#: 所以两个入口共用这一个值（也让它们共用同一份二进制）。
THREADS = 256


def _build(batch, tsteps, dof, n_knots, degree, n_state, n_goal, n_dt, n_impl, use_fma):
    """造一个前向求值 kernel。所有参数都是编译期常量（Python int / bool）。

    Args:
        batch: 轨迹条数 B。
        tsteps: 求值的时间步个数 T（前向 = ``padded_horizon``，single_dt = ``max_out_tsteps``）。
        dof: 关节数。
        n_knots: 控制点个数。
        degree: 样条阶数 3/4/5。
        n_state: 起始状态张量的元素数（四个 ``start_*`` 必须一致）。
        n_goal: 目标状态张量的元素数（四个 ``goal_*`` 必须一致）。
        n_dt: dt 源张量的元素数。
        n_impl: 隐式终点标志张量的元素数。
        use_fma: 累加链写成 ``pl.simt.fma`` 还是字面的 ``a * b + c``。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象，用 ``kernel[None, workers](...)`` 启动。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    support = degree + 1
    padded_n_knots = n_knots + support
    knot_stride = n_knots * dof
    num_rows = batch * tsteps * dof
    n_index = tsteps + 1
    steps_limit = (tsteps - 1) // padded_n_knots
    precision = bc.FP32_PRECISION

    # 两个一行的乘加 helper，在 Python 层选一个：闭包里的 Python bool 做条件会在设备侧
    # 留下真分支（解析器不执行函数体），而没被选中的 @pl.simt.function 永远不会被解析，
    # 所以多写一个版本是零成本的。
    @pl.simt.function
    def mul_add(a, b, c):
        return pl.simt.fma(a, b, c)

    @pl.simt.function
    def mul_add_plain(a, b, c):
        return a * b + c

    madd = mul_add if use_fma else mul_add_plain

    @pl.simt.function
    def basis_at(coeff, factor, i, t, order):
        """``order`` 阶基函数的第 ``i`` 项，复刻 ``BSplineBasisMatrix<D>::compute_*_basis``。

        ``t_powers[j] = factor[order][j] * t * t * ...``（从左到右乘 ``degree-j-order`` 次），
        然后 ``acc = fma(C[i][j], t_powers[j], acc)`` 按列 j 升序累加——和上游同一个舍入顺序。
        ``order`` 是运行时实参，所以两层循环的边界都是运行时算术（实测可行）。
        """
        acc = 0.0
        for j in pl.range(0, support - order):
            power = factor[order, j]
            for _m in pl.range(0, degree - j - order):
                power = power * t
            acc = madd(coeff[i, j], power, acc)
        return acc

    @pl.simt.function
    def fixed_knot(coeff, j, c_vel, c_acc, c_jerk, kdt, kdt2, kdt3):
        """边界固定节点第 ``j`` 项，复刻 ``apply_boundary_constraints``。

        位置项在求值前已被整体减成 0，所以只剩速度 / 加速度 / 加加速度三项：
        ``0 + cv*v*dt + ca*a*dt^2 + cj*j*dt^3``，后两项是 fma。
        """
        value = (coeff[0, j] * c_vel) * kdt
        value = madd(coeff[1, j] * c_acc, kdt2, value)
        value = madd(coeff[2, j] * c_jerk, kdt3, value)
        return value

    @pl.simt.function(max_threads=THREADS)
    def body(
        out_position,
        out_velocity,
        out_acceleration,
        out_jerk,
        out_dt,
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
        dt_source,
        dt_index,
        implicit,
        horizon_source,
        basis_coeff,
        fixed_coeff,
        order_factor,
        index_f32,
    ):
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        stride = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for tid in pl.range(start, num_rows, stride):
            # 与上游同一套线性化：tid = b * (T*dof) + h * dof + d。
            hd = tid // dof
            d = tid - hd * dof
            b = hd // tsteps
            h = hd - b * tsteps

            b_offset = start_index[b]
            goal_offset = goal_index[b]
            dt_raw = dt_source[dt_index[b]]
            use_implicit = pl.simt.cast(implicit[goal_offset], int32)

            # padded_horizon = min(horizon_source[b], T - 1) + 1，每段步数由它决定。
            # 整除是单调的，所以先钳 horizon 再除等于先除再钳 steps——后者少一个
            # "自己和自己比较再赋值给自己"的写法（SIMT 里没有 min/max builtin，而
            # pl.simt.min 要求两侧同 dtype，整数侧配不上 Python 字面量）。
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

            # 落在哪一段、段内局部参数；超出最后一段的时间步钳到最后一段并取 t = 1。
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

            # 边界状态：起点取 (p, v, a, j)，隐式终点取 (p, -v, a, -j)（上游约定）。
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

            # 起点段与隐式终点段先整体减去边界位置，固定节点的位置项随之为 0。
            position_offset = 0.0
            if need_start != 0 or (need_goal != 0 and use_implicit != 0):
                position_offset = c_position

            loop_start = support - knot_idx
            loop_implicit = knot_idx - n_knots + 1
            loop_replicate = knot_idx - n_knots
            # 复制终点时被复制的那一项恒为最后一个控制点：
            # knot_idx - S + (S - loop_replicate - 1) == n_knots - 1。
            replicate_value = u_position[b * knot_stride + (n_knots - 1) * dof + d]

            accumulator_0 = 0.0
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
                accumulator_0 = madd(
                    window, basis_at(basis_coeff, order_factor, i, t_mod, 0), accumulator_0
                )
                accumulator_1 = madd(
                    window, basis_at(basis_coeff, order_factor, i, t_mod, 1), accumulator_1
                )
                accumulator_2 = madd(
                    window, basis_at(basis_coeff, order_factor, i, t_mod, 2), accumulator_2
                )
                accumulator_3 = madd(
                    window, basis_at(basis_coeff, order_factor, i, t_mod, 3), accumulator_3
                )

            out_position[tid] = position_offset + accumulator_0
            out_velocity[tid] = accumulator_1 / knot_dt
            out_acceleration[tid] = accumulator_2 / knot_dt_2
            out_jerk[tid] = accumulator_3 / knot_dt_3
            if h == 0 and d == 0:
                out_dt[b] = dt_raw

    @pl.jit(
        name=f"curobo_bspline_eval_{_SHA}_t{THREADS}_b{batch}h{tsteps}d{dof}"
        f"k{n_knots}g{degree}s{n_state}l{n_goal}m{n_dt}i{n_impl}f{int(use_fma)}"
    )
    def kernel(
        out_position: pl.Tensor[[num_rows], fp32],
        out_velocity: pl.Tensor[[num_rows], fp32],
        out_acceleration: pl.Tensor[[num_rows], fp32],
        out_jerk: pl.Tensor[[num_rows], fp32],
        out_dt: pl.Tensor[[batch], fp32],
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
        dt_source: pl.Tensor[[n_dt], fp32],
        dt_index: pl.Tensor[[batch], int32],
        implicit: pl.Tensor[[n_impl], uint8],
        horizon_source: pl.Tensor[[batch], int32],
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
                    out_position,
                    out_velocity,
                    out_acceleration,
                    out_jerk,
                    out_dt,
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
                    dt_source,
                    dt_index,
                    implicit,
                    horizon_source,
                    basis_coeff,
                    fixed_coeff,
                    order_factor,
                    index_f32,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里。PyPTO 的构建缓存按 kernel 名做 key，
#: 改了函数体而不改名会**静默**复用上一次编译的二进制（结果逐位可复现，和"改动没生效"
#: 无法区分）。把哈希放进名字就让"改了函数体"自动等于"换了一个 kernel"。
#:
#: ⚠️ 这个哈希**只覆盖 :func:`_build` 的源码**，不覆盖它引用的模块级全局。所以凡是影响
#: codegen 的常量都必须**同时出现在 kernel 名里**（这里是 ``t{THREADS}`` 与全部形状、
#: 阶数、``use_fma``）。试点真撞上过（改了 THREADS 但名字没变）。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希。改了 :func:`_build` 必须同步更新这一行，否则 :func:`pypto.assert_fresh` 报错。
EVAL_SOURCE_SHA = "424e8a6035679605"

pypto.register("bspline_eval", _build, EVAL_SOURCE_SHA)
# 在**导入期**校验一次，不是每次调用：它要 inspect.getsource + sha256，实测 1.6 ms/次。
pypto.assert_fresh("bspline_eval")

_make_kernel = lru_cache(maxsize=32)(_build)


def _states(group, name, dof):
    """把一组 ``(p, v, a, j)`` 整理成一维 fp32 视图，并要求四者元素数一致。

    四个张量按同一个 ``offset * dof + d`` 寻址，元素数不同就说明调用约定变了。

    Raises:
        RuntimeError: 四者元素数不一致，或任一不满足 npu / fp32 / 连续。
    """
    count = group[0].numel()
    flat = []
    for tensor, suffix in zip(group, ("position", "velocity", "acceleration", "jerk")):
        if tensor.numel() != count:
            raise RuntimeError(
                f"cannrobo.pypto.bspline: {name}_{suffix} 的元素数 {tensor.numel()} 与 "
                f"{name}_position 的 {count} 不一致"
            )
        flat.append(bc.flat_f32(tensor, f"{name}_{suffix}", dof))
    return flat, count


def _launch(
    out_position,
    out_velocity,
    out_acceleration,
    out_jerk,
    out_dt,
    knots,
    start_state,
    goal_state,
    start_idx,
    goal_idx,
    dt_source,
    dt_index,
    implicit,
    horizon_source,
    batch_size,
    tsteps,
    dof,
    n_knots,
    degree,
):
    """两个入口的公共启动路径：检查张量、取表、算 worker 数、启动一次 kernel。"""
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.bspline: PyPTO-Pro 不可用")
    bc.support_size(degree)
    num_rows = batch_size * tsteps * dof
    if num_rows == 0:
        return

    device = knots.device
    out_p = bc.out_f32(out_position, "out_position", num_rows)
    out_v = bc.out_f32(out_velocity, "out_velocity", num_rows)
    out_a = bc.out_f32(out_acceleration, "out_acceleration", num_rows)
    out_j = bc.out_f32(out_jerk, "out_jerk", num_rows)
    out_d = bc.out_f32(out_dt, "out_dt", batch_size)
    u_flat = bc.flat_f32(knots, "knots", batch_size * n_knots * dof)
    starts, n_state = _states(start_state, "start", dof)
    goals, n_goal = _states(goal_state, "goal", dof)
    start_i = bc.flat_i32(start_idx, "start_idx", batch_size)
    goal_i = bc.flat_i32(goal_idx, "goal_idx", batch_size)
    dt_src = bc.flat_f32(dt_source, "dt_source", 1)
    dt_i = bc.flat_i32(dt_index, "dt_index", batch_size)
    impl = bc.flat_u8(implicit, "use_implicit_goal_state", 1)
    horizon_i = bc.flat_i32(horizon_source, "horizon_source", batch_size)
    basis_coeff, fixed_coeff, order_factor = bc.tables(degree, device)
    index_table = bc.index_f32(tsteps + 1, device)

    kernel = _make_kernel(
        batch_size,
        tsteps,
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
        out_p,
        out_v,
        out_a,
        out_j,
        out_d,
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
        dt_i,
        impl,
        horizon_i,
        basis_coeff,
        fixed_coeff,
        order_factor,
        index_table,
    )
    bc.STATS["bspline_eval"] += 1


def launch_forward(
    out_position,
    out_velocity,
    out_acceleration,
    out_jerk,
    out_dt,
    u_position,
    start_state,
    goal_state,
    start_idx,
    goal_idx,
    traj_dt,
    use_implicit_goal_state,
    batch_size,
    padded_horizon,
    dof,
    n_knots,
    degree,
):
    """B 样条前向插值，对应上游 ``interpolate_bspline_kernel``（一次 kernel 启动）。

    语义与 :func:`cannrobo.backends.torch_ref.trajectory.launch_bspline_interpolation_forward_kernel`
    相同：每条轨迹的 dt 取 ``traj_dt[goal_idx[b]]``、隐式终点标志取
    ``use_implicit_goal_state[goal_idx[b]]``，全部 ``padded_horizon`` 个时间步都写出，
    ``out_dt[b]`` 写入**未钳位**的 dt。

    Args:
        start_state: 未按下标取过的 ``(p, v, a, j)``，kernel 内按 ``start_idx[b]`` 的平铺行号寻址。
        goal_state: 同上，按 ``goal_idx[b]`` 寻址。
        padded_horizon: 时间步个数 T（上游把它当 ``horizon`` 传）。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不在 npu 上 / dtype 不对 / 不连续 / 太小。
        ValueError: 阶数不在 3/4/5 里。
    """
    _launch(
        out_position,
        out_velocity,
        out_acceleration,
        out_jerk,
        out_dt,
        u_position,
        start_state,
        goal_state,
        start_idx,
        goal_idx,
        traj_dt,
        # 前向的 dt 取 traj_dt[goal_idx[b]]，所以 dt_index 就是 goal_idx。
        goal_idx,
        use_implicit_goal_state,
        # 整个 batch 共用 padded_horizon = T，等价于 horizon_source[b] = T - 1。
        bc.const_i32(padded_horizon - 1, batch_size, u_position.device),
        batch_size,
        padded_horizon,
        dof,
        n_knots,
        degree,
    )
    bc.CALLS["forward"] += 1


def launch_single_dt(
    out_position,
    out_velocity,
    out_acceleration,
    out_jerk,
    out_dt,
    knots,
    start_state,
    goal_state,
    start_idx,
    goal_idx,
    interpolation_dt,
    use_implicit_goal_state,
    interpolation_horizon,
    batch_size,
    max_out_tsteps,
    dof,
    n_knots,
    degree,
):
    """统一 dt、各条轨迹 horizon 不同的 B 样条插值，对应上游
    ``interpolate_bspline_single_dt_kernel``（一次 kernel 启动）。

    每条轨迹 ``padded_horizon = min(interpolation_horizon[b], max_out_tsteps - 1) + 1``；
    dt 对所有轨迹都是 ``interpolation_dt[0]``。上游不提前退出超过 horizon 的线程，所以
    全部 ``max_out_tsteps`` 个时间步都写出，多出的停在终点（``t_mod`` 钳到 1）。

    Raises:
        RuntimeError: PyPTO 不可用，或张量不满足 npu / dtype / 连续 / 元素数。
        ValueError: 阶数不在 3/4/5 里。
    """
    _launch(
        out_position,
        out_velocity,
        out_acceleration,
        out_jerk,
        out_dt,
        knots,
        start_state,
        goal_state,
        start_idx,
        goal_idx,
        interpolation_dt,
        # dt 统一取 interpolation_dt[0]。
        bc.const_i32(0, batch_size, knots.device),
        use_implicit_goal_state,
        interpolation_horizon,
        batch_size,
        max_out_tsteps,
        dof,
        n_knots,
        degree,
    )
    bc.CALLS["single_dt"] += 1


__all__ = ["EVAL_SOURCE_SHA", "THREADS", "launch_forward", "launch_single_dt"]
