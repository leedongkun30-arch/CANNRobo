# SPDX-License-Identifier: Apache-2.0
"""B 样条插值与微分算子。Phase 2。

签名与上游 ``curobo._src.curobolib.backends.cuda_core_backend.trajectory`` 一致。
输出全部原地写进传入的 buffer，返回 ``None``。样条参数化（阶数、虚拟节点、
边界约束、基函数）见 :mod:`cannrobo.backends.torch_ref._bspline` 的模块文档。

所有算子都对 ``batch x 时间步 x 导数阶`` 向量化；只依赖形状的索引表与基函数表按
``(degree, n_knots, padded_horizon, device, dtype)`` 缓存（见 :mod:`_bspline` 与
:func:`_backward_tables`）。前向唯一的 Python 循环是支撑宽度 S = D + 1 上的模拟 fma 累加链
（S - 1 次），它决定与 nvcc fma 收缩一致的舍入顺序，不能并行成一次 matmul；反向在梯度
容差下不需要，用一次 ``einsum``（哪些链必须保留 fma 的实验结论见 ``_bspline`` 模块文档）。

输入在 mps 上且 Metal 可用时，四个 B 样条入口直接分派到 :mod:`cannrobo.metal.bspline` 的
自定义 kernel（上游 CUDA kernel 的直译，每次调用一次 kernel 启动、零 aten 派发）；失败直接抛错，
不回退到下面的 torch 实现。cpu / cuda 路径不变。``evaluate_trajectory`` 只被本模块调用
（seed_fitter / timeopt 只借用 ``_bspline.fma``），所以在入口分派就覆盖了全部调用方。

输入在 npu（昇腾）上时，同样四个入口分派到 PyPTO-Pro kernel：前向与 single_dt 共用
:mod:`cannrobo.pypto.bspline`（一份 kernel、两个入口），时间缩放走
:mod:`cannrobo.pypto.bspline_time_scaled_dt`，反向走
:mod:`cannrobo.pypto.bspline_backward`；每次调用**一次** kernel 启动，稳态零 aten 派发。
失败直接抛错、不静默回退。最近一次走的路径记在 :data:`LAST_PATH`（``"pypto"`` / ``"torch"``），
启动计数在 ``cannrobo.pypto.bspline_common.STATS`` / ``CALLS``。
``USE_PYPTO = False`` 或环境变量 ``CANNROBO_PYPTO=0`` 可强制回 torch 路径（A/B 对照用）。
cpu / mps 两条路径的行为完全没有改变。
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

from cannrobo.backends.torch_ref._bspline import (
    basis_all,
    evaluate_trajectory,
    support_size,
)
from cannrobo.backends.torch_ref._stub import not_implemented
from cannrobo.metal import bspline as metal_bspline

_PHASE = "Phase 2"

#: 是否允许分派到 PyPTO-Pro kernel（A/B 对照时置 False）。
USE_PYPTO = True
#: 最近一次调用走的路径：``"pypto"`` / ``"torch"``（mps 的 Metal 分派不改这个值）。
LAST_PATH = "torch"


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且未被关闭时走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。

    判定委托给 :func:`cannrobo.pypto.should_dispatch`（它负责设备、框架可用性和
    ``CANNROBO_PYPTO`` 开关）；这里只多一个本模块级的 A/B 开关。
    """
    global LAST_PATH
    from cannrobo import pypto

    use = USE_PYPTO and pypto.should_dispatch(tensor)
    LAST_PATH = "pypto" if use else "torch"
    return use


def _rows(x: torch.Tensor, dof: int) -> torch.Tensor:
    """按上游 ``ptr[offset * dof + d]`` 的平铺寻址把状态张量看成 ``(-1, dof)``。"""
    return x.reshape(-1, dof)


def _flat(x: torch.Tensor) -> torch.Tensor:
    """按上游 ``ptr[i]`` 的平铺寻址把张量看成一维。"""
    return x.reshape(-1)


def _write(dst: torch.Tensor, src: torch.Tensor) -> None:
    """把 ``src`` 原地写进 ``dst``（形状以 ``dst`` 为准）。"""
    dst.copy_(src.reshape(dst.shape))


def _write_prefix(dst: torch.Tensor, src: torch.Tensor) -> None:
    """按平铺顺序原地写入 ``dst`` 的前 ``src.numel()`` 个元素。"""
    dst.view(-1)[: src.numel()].copy_(src.reshape(-1))


def _gather_states(
    states: tuple[torch.Tensor, ...], offset: torch.Tensor, dof: int
) -> tuple[torch.Tensor, ...]:
    """把 ``(p, v, a, j)`` 各按 ``offset`` 取成 ``(B, dof)``（先堆叠，一次索引）。"""
    stacked = torch.stack([_rows(s, dof) for s in states])[:, offset]
    return tuple(stacked.unbind(0))


# ============================================================================
# B 样条轨迹算子
# ============================================================================


def launch_bspline_interpolation_forward_kernel(
    out_position: torch.Tensor,
    out_velocity: torch.Tensor,
    out_acceleration: torch.Tensor,
    out_jerk: torch.Tensor,
    out_dt: torch.Tensor,
    u_position: torch.Tensor,
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    start_acceleration: torch.Tensor,
    start_jerk: torch.Tensor,
    goal_position: torch.Tensor,
    goal_velocity: torch.Tensor,
    goal_acceleration: torch.Tensor,
    goal_jerk: torch.Tensor,
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    batch_size: int,
    horizon: int,
    dof: int,
    n_knots: int,
    bspline_degree: int,
):
    """B 样条前向插值，对应上游 ``interpolate_bspline_kernel``。

    这里的 ``horizon`` 实际是 ``padded_horizon = out_position.shape[1]``（上游如此传参）。
    每条轨迹的 dt 取 ``traj_dt[goal_idx[b]]``，隐式终点标志取
    ``use_implicit_goal_state[goal_idx[b]]``，起止状态分别按 ``start_idx`` / ``goal_idx``
    的平铺行号索引。全部 ``padded_horizon`` 个时间步都写出，``out_dt[b]`` 写入 dt。
    """
    B, T = batch_size, horizon
    if metal_bspline.should_dispatch(u_position):
        metal_bspline.launch_forward(
            out_position,
            out_velocity,
            out_acceleration,
            out_jerk,
            out_dt,
            u_position,
            (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk),
            start_idx,
            goal_idx,
            traj_dt,
            use_implicit_goal_state,
            B,
            T,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    if _use_pypto(u_position):
        from cannrobo.pypto.bspline import launch_forward

        launch_forward(
            out_position,
            out_velocity,
            out_acceleration,
            out_jerk,
            out_dt,
            u_position,
            (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk),
            start_idx,
            goal_idx,
            traj_dt,
            use_implicit_goal_state,
            B,
            T,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    start_off = _flat(start_idx)[:B].long()
    goal_off = _flat(goal_idx)[:B].long()
    dt = _flat(traj_dt)[goal_off]
    implicit = _flat(use_implicit_goal_state)[goal_off].bool()

    pos, vel, acc, jerk = evaluate_trajectory(
        u_position.reshape(B, n_knots, dof),
        _gather_states(
            (start_position, start_velocity, start_acceleration, start_jerk), start_off, dof
        ),
        _gather_states((goal_position, goal_velocity, goal_acceleration, goal_jerk), goal_off, dof),
        dt,
        implicit,
        T,
        T,
        bspline_degree,
    )
    _write(out_position, pos)
    _write(out_velocity, vel)
    _write(out_acceleration, acc)
    _write(out_jerk, jerk)
    _write_prefix(out_dt, dt)


def launch_bspline_time_scaled_dt_kernel(
    out_dt_per_timestep: torch.Tensor,
    u_position: torch.Tensor,
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    start_acceleration: torch.Tensor,
    start_jerk: torch.Tensor,
    goal_position: torch.Tensor,
    goal_velocity: torch.Tensor,
    goal_acceleration: torch.Tensor,
    goal_jerk: torch.Tensor,
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    max_velocity: torch.Tensor,
    max_acceleration: torch.Tensor,
    max_jerk: torch.Tensor,
    epsilon: float,
    minimum_dt: float,
    maximum_dt: float,
    batch_size: int,
    horizon: int,
    dof: int,
    n_knots: int,
    bspline_degree: int,
) -> None:
    """每个时间步满足速度/加速度/加加速度上限所需的绝对 dt，对应上游
    ``bspline_time_scaled_dt_kernel``。

    先用与前向完全相同的参数化求出 ``(v, a, j)``，再按关节取
    ``max(|v|/v_max, sqrt(|a|/a_max), cbrt(|j|/j_max))`` 的最大值作为缩放系数：
    ``required_dt = dt * scale * (1 + epsilon)``。``minimum_dt`` / ``maximum_dt``
    为负时表示不钳位。结果写入 ``out_dt_per_timestep[b, h]``。
    """
    B, T = batch_size, horizon
    if metal_bspline.should_dispatch(u_position):
        metal_bspline.launch_time_scaled_dt(
            out_dt_per_timestep,
            u_position,
            (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk),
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
            B,
            T,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    if _use_pypto(u_position):
        from cannrobo.pypto.bspline_time_scaled_dt import launch_time_scaled_dt

        launch_time_scaled_dt(
            out_dt_per_timestep,
            u_position,
            (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk),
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
            B,
            T,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    start_off = _flat(start_idx)[:B].long()
    goal_off = _flat(goal_idx)[:B].long()
    dt = _flat(traj_dt)[goal_off]
    implicit = _flat(use_implicit_goal_state)[goal_off].bool()

    _, vel, acc, jerk = evaluate_trajectory(
        u_position.reshape(B, n_knots, dof),
        _gather_states(
            (start_position, start_velocity, start_acceleration, start_jerk), start_off, dof
        ),
        _gather_states((goal_position, goal_velocity, goal_acceleration, goal_jerk), goal_off, dof),
        dt,
        implicit,
        T,
        T,
        bspline_degree,
    )
    v_max = _flat(max_velocity)[:dof]
    a_max = _flat(max_acceleration)[:dof]
    j_max = _flat(max_jerk)[:dof]
    velocity_scale = vel.abs() / v_max
    acceleration_scale = torch.sqrt(acc.abs() / a_max)
    jerk_scale = torch.pow(jerk.abs() / j_max, 1.0 / 3.0)
    scale = torch.maximum(velocity_scale, torch.maximum(acceleration_scale, jerk_scale))
    scale = scale.amax(dim=-1)  # (B,T)

    required_dt = dt[:, None] * scale * (1.0 + epsilon)
    if minimum_dt >= 0.0:
        required_dt = torch.clamp_min(required_dt, minimum_dt)
    if maximum_dt >= 0.0:
        required_dt = torch.clamp_max(required_dt, maximum_dt)
    _write(out_dt_per_timestep, required_dt)


@dataclass(frozen=True)
class _BackwardTables:
    """反向只依赖 ``(degree, n_knots, padded_horizon)`` 的索引表与基函数表。"""

    oh_idx: torch.Tensor  #: ``(n*steps*S,)`` 控制点 k、插值步 i、支撑 j 读取的时间步。
    k_last_or_more: torch.Tensor  #: ``(1,n,1)`` ``k >= n_knots - 1``。
    x_before: torch.Tensor  #: ``(S,S,1)`` ``x_before[j][x] = x < j``，复制终点的累加掩码。
    pos_first_step: torch.Tensor  #: ``(1,4,steps,1,1)`` 位置阶且 ``i == 0``。
    basis_rev: torch.Tensor  #: ``(4,n,steps,S)`` 倒序基函数 ``basis[S-1-j]``。


@functools.lru_cache(maxsize=32)
def _backward_tables(
    degree: int, n_knots: int, padded_horizon: int, device: torch.device, dtype: torch.dtype
) -> _BackwardTables:
    """按 ``(degree, n_knots, padded_horizon, device, dtype)`` 缓存反向表。

    ``steps`` 由 ``padded_horizon`` 与 ``n_knots`` 决定，表没有其它失效条件。
    读取的时间步 ``(k + 1 + j) * steps + i`` 最大为 ``(n_knots + S) * steps - 1``，
    恒小于 ``padded_horizon``，所以上游的越界判定在这里恒为真，不需要掩码。
    """
    S = support_size(degree)
    steps = (padded_horizon - 1) // (n_knots + S)
    k = torch.arange(n_knots, device=device)
    i = torch.arange(steps, device=device)
    j = torch.arange(S, device=device)
    # 控制点 k、插值步 i 读取的时间步：(k + 1 + j) * steps + i。
    oh = (k[:, None, None] + 1 + j[None, None, :]) * steps + i[None, :, None]  # (n,steps,S)
    h_idx = (k[:, None] + degree) * steps + i[None, :]  # (n,steps)
    t_mod = h_idx.to(dtype) / float(steps) - torch.div(h_idx, steps, rounding_mode="floor").to(
        dtype
    )
    basis_rev = basis_all(t_mod, degree).flip(-1).permute(2, 0, 1, 3).contiguous()  # (4,n,steps,S)
    order = torch.arange(4, device=device)
    return _BackwardTables(
        oh_idx=oh.reshape(-1),
        k_last_or_more=(k >= n_knots - 1)[None, :, None],
        x_before=(j[None, :] < j[:, None])[..., None],
        pos_first_step=((order == 0)[:, None] & (i == 0)[None, :])[None, :, :, None, None],
        basis_rev=basis_rev,
    )


def launch_bspline_interpolation_backward_kernel(
    out_grad_position: torch.Tensor,
    grad_position: torch.Tensor,
    grad_velocity: torch.Tensor,
    grad_acceleration: torch.Tensor,
    grad_jerk: torch.Tensor,
    traj_dt: torch.Tensor,
    dt_idx: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    batch_size: int,
    padded_horizon: int,
    dof: int,
    n_knots: int,
    bspline_degree: int,
    use_direct_polynomial: bool,
):
    """B 样条反向：把轨迹各阶导数的梯度累加回控制点，对应上游 ``bspline_backward_kernel``。

    累加方式（支撑宽度 S = D + 1，``steps = (padded_horizon - 1) // (n_knots + S)``）：

    - 控制点 k 出现在第 ``k + 1 + j`` 段（``j = 0..S-1``）的支撑位置 ``S - 1 - j``，
      所以第 j 个梯度与基函数倒序配对：``sum_j g[j] * basis[S - 1 - j]``。
    - 每段内 ``steps`` 个插值点各自求值后相加；各阶导数分别除以 ``knot_dt`` 的
      1/2/3 次幂，这里 ``knot_dt = traj_dt[dt_idx[b]] * steps``（反向不做 1e-6 下限）。
    - 隐式终点模式下 ``k >= n_knots - 1`` 的控制点不参与前向，梯度置 0；每个控制点的
      结果互不相关，所以在最后的 ``(B, n, dof)`` 上清零，与上游先清梯度再累加等价。
    - 复制终点模式下最后一个控制点被复制进尾部窗口，于是它的 ``g[x]`` 要加上所有
      ``g[j], j > x``（倒序前缀和，只在 ``k = n_knots - 1`` 这一片上算），再把补的那个
      时间步 ``h = horizon`` 的**位置**梯度加到每一项。

    批量结构：四阶梯度堆成 ``(B, 4, padded_horizon, dof)`` 一次 ``index_select`` 取出
    ``(B, 4, n, steps, S, dof)``，与缓存的倒序基函数表走一条 ``S - 1`` 次模拟 fma 的
    累加链得到 ``(B, 4, n, steps, dof)``，再除以 ``[1, dt, dt^2, dt^3]`` 按阶、按步相加。

    ``use_direct_polynomial`` 上游未使用，这里同样忽略。
    """
    del use_direct_polynomial
    B = batch_size
    horizon = padded_horizon - 1
    if horizon < 5:
        raise RuntimeError("horizon must be greater than 5")
    S = support_size(bspline_degree)
    steps = horizon // (n_knots + S)
    if steps < 1:
        raise ValueError(
            f"horizon={horizon} 不足以给 {n_knots + S} 个（含虚拟）节点各分配一个插值步"
        )
    if metal_bspline.should_dispatch(grad_position):
        metal_bspline.launch_backward(
            out_grad_position,
            grad_position,
            grad_velocity,
            grad_acceleration,
            grad_jerk,
            traj_dt,
            dt_idx,
            use_implicit_goal_state,
            B,
            padded_horizon,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    if _use_pypto(grad_position):
        from cannrobo.pypto.bspline_backward import launch_backward

        launch_backward(
            out_grad_position,
            grad_position,
            grad_velocity,
            grad_acceleration,
            grad_jerk,
            traj_dt,
            dt_idx,
            use_implicit_goal_state,
            B,
            padded_horizon,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    device = grad_position.device
    dtype = grad_position.dtype
    tb = _backward_tables(bspline_degree, n_knots, padded_horizon, device, dtype)

    dt_off = _flat(dt_idx)[:B].long()
    use_goal = _flat(use_implicit_goal_state)[dt_off].bool()[:, None, None]  # (B,1,1)
    knot_dt = _flat(traj_dt)[dt_off] * float(steps)  # (B,)

    g_pos = grad_position.reshape(B, padded_horizon, dof)
    grads = torch.stack(
        [
            g_pos,
            grad_velocity.reshape(B, padded_horizon, dof),
            grad_acceleration.reshape(B, padded_horizon, dof),
            grad_jerk.reshape(B, padded_horizon, dof),
        ],
        dim=1,
    )
    g = grads.index_select(2, tb.oh_idx).view(B, 4, n_knots, steps, S, dof)

    # 复制终点：最后一个控制点 g[x] += g[j]（j = 1..S-1 依次累加，与上游同序），
    # 再加补的那个时间步 h = horizon 的位置梯度（只在 interpolation_idx == 0 时加一次）。
    g_last = g[:, :, n_knots - 1]  # (B,4,steps,S,dof)
    rep = g_last
    for jj in range(1, S):
        rep = rep + torch.where(tb.x_before[jj], g_last[..., jj : jj + 1, :], 0.0)
    rep = rep + torch.where(tb.pos_first_step, g_pos[:, None, horizon, None, None, :], 0.0)
    g_last = torch.where(use_goal[..., None, None], g_last, rep)
    g = torch.cat([g[:, :, : n_knots - 1], g_last[:, :, None]], dim=2)

    # 倒序配对的点积 sum_j g[j] * basis[S-1-j]：(B, 4, n, steps, dof)。梯度容差下不需要 fma 链。
    acc = torch.einsum("bknisd,knis->bknid", g, tb.basis_rev)
    kdt = knot_dt[:, None]
    kdt2 = kdt * kdt
    kdt3 = kdt2 * kdt
    scale = torch.cat([torch.ones_like(kdt), kdt, kdt2, kdt3], dim=1)  # (B,4)
    per_order = (acc / scale[:, :, None, None, None]).unbind(1)
    total = per_order[0] + per_order[1] + per_order[2] + per_order[3]
    grad_knots = total.sum(dim=2)  # (B,n,dof)
    grad_knots = torch.where(use_goal & tb.k_last_or_more, 0.0, grad_knots)
    _write(out_grad_position, grad_knots)


def launch_bspline_interpolation_single_dt_kernel(
    out_position: torch.Tensor,
    out_velocity: torch.Tensor,
    out_acceleration: torch.Tensor,
    out_jerk: torch.Tensor,
    out_dt: torch.Tensor,
    knots: torch.Tensor,
    knot_dt: torch.Tensor,
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    start_acceleration: torch.Tensor,
    start_jerk: torch.Tensor,
    goal_position: torch.Tensor,
    goal_velocity: torch.Tensor,
    goal_acceleration: torch.Tensor,
    goal_jerk: torch.Tensor,
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    interpolation_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    interpolation_horizon: torch.Tensor,
    batch_size: int,
    max_out_tsteps: int,
    dof: int,
    n_knots: int,
    bspline_degree: int,
):
    """统一 dt、各条轨迹 horizon 不同的 B 样条插值，对应上游
    ``interpolate_bspline_single_dt_kernel``。

    每条轨迹 ``padded_horizon = min(interpolation_horizon[b], max_out_tsteps - 1) + 1``，
    据此决定每段插值步数；dt 对所有轨迹都是 ``interpolation_dt[0]``。上游不会提前退出
    超过 horizon 的线程，所以全部 ``max_out_tsteps`` 个时间步都写出，多出的停在终点。
    ``knot_dt`` 上游未使用。``out_dt[b]`` 写入 dt。
    """
    del knot_dt
    B, T = batch_size, max_out_tsteps
    if metal_bspline.should_dispatch(knots):
        metal_bspline.launch_single_dt(
            out_position,
            out_velocity,
            out_acceleration,
            out_jerk,
            out_dt,
            knots,
            (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk),
            start_idx,
            goal_idx,
            interpolation_dt,
            use_implicit_goal_state,
            interpolation_horizon,
            B,
            T,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    if _use_pypto(knots):
        from cannrobo.pypto.bspline import launch_single_dt

        launch_single_dt(
            out_position,
            out_velocity,
            out_acceleration,
            out_jerk,
            out_dt,
            knots,
            (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk),
            start_idx,
            goal_idx,
            interpolation_dt,
            use_implicit_goal_state,
            interpolation_horizon,
            B,
            T,
            dof,
            n_knots,
            bspline_degree,
        )
        return
    device = knots.device
    start_off = _flat(start_idx)[:B].long()
    goal_off = _flat(goal_idx)[:B].long()
    dt_value = _flat(interpolation_dt)[0]
    dt = dt_value.expand(B)
    implicit = _flat(use_implicit_goal_state)[goal_off].bool()
    new_horizon = torch.clamp_max(_flat(interpolation_horizon)[:B].long(), T - 1)
    padded = (new_horizon + 1).to(device)

    pos, vel, acc, jerk = evaluate_trajectory(
        knots.reshape(B, n_knots, dof),
        _gather_states(
            (start_position, start_velocity, start_acceleration, start_jerk), start_off, dof
        ),
        _gather_states((goal_position, goal_velocity, goal_acceleration, goal_jerk), goal_off, dof),
        dt,
        implicit,
        padded,
        T,
        bspline_degree,
    )
    _write(out_position, pos)
    _write(out_velocity, vel)
    _write(out_acceleration, acc)
    _write(out_jerk, jerk)
    _write_prefix(out_dt, dt)


# ============================================================================
# legacy 路径（franka 负载未触发，无 golden）
# ============================================================================


def launch_differentiation_position_forward_kernel(
    out_position: torch.Tensor,
    out_velocity: torch.Tensor,
    out_acceleration: torch.Tensor,
    out_jerk: torch.Tensor,
    out_dt: torch.Tensor,
    u_position: torch.Tensor,
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    start_acceleration: torch.Tensor,
    goal_position: torch.Tensor,
    goal_velocity: torch.Tensor,
    goal_acceleration: torch.Tensor,
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    batch_size: int,
    horizon: int,
    dof: int,
):
    """有限差分位置前向（``position_clique_loop_idx_kernel``）。

    legacy 路径，franka 负载未触发，没有 golden，暂不实现。
    """
    not_implemented("launch_differentiation_position_forward_kernel", _PHASE)


def launch_differentiation_position_backward_kernel(
    out_grad_position: torch.Tensor,
    grad_position: torch.Tensor,
    grad_velocity: torch.Tensor,
    grad_acceleration: torch.Tensor,
    grad_jerk: torch.Tensor,
    traj_dt: torch.Tensor,
    dt_idx: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    batch_size: int,
    horizon: int,
    dof: int,
):
    """有限差分位置反向（``position_clique_loop_idx_bwd_kernel``）。

    legacy 路径，franka 负载未触发，没有 golden，暂不实现。
    """
    not_implemented("launch_differentiation_position_backward_kernel", _PHASE)


def launch_integration_acceleration_kernel(
    out_position: torch.Tensor,
    out_velocity: torch.Tensor,
    out_acceleration: torch.Tensor,
    out_jerk: torch.Tensor,
    u_acc: torch.Tensor,
    start_position: torch.Tensor,
    start_velocity: torch.Tensor,
    start_acceleration: torch.Tensor,
    start_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    batch_size: int,
    horizon: int,
    dof: int,
    use_rk2: bool = True,
):
    """加速度积分（``acceleration_loop_idx[_rk2]_kernel``）。

    legacy 路径，franka 负载未触发，没有 golden，暂不实现。
    """
    not_implemented("launch_integration_acceleration_kernel", _PHASE)
