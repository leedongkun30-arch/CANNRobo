# SPDX-License-Identifier: Apache-2.0
"""均匀 B 样条的基函数、边界固定节点与批量求值，供 trajectory.py 复用。

对应上游 ``kernels/trajectory/bspline/`` 下的 ``bspline_basis_matrix.cuh``、
``bspline_boundary_constraint.cuh`` 与 ``bspline_interpolation.cuh``。

参数化摘要（阶数 D，支撑宽度 S = D + 1）：

- 控制点 ``u_position`` 形状 ``(batch, n_knots, dof)``。左右各虚拟补 S 个节点，
  ``padded_n_knots = n_knots + S``；``horizon = padded_horizon - 1``，
  每段插值步数 ``steps = horizon // padded_n_knots``，节点间隔
  ``knot_dt = max(dt, 1e-6) * steps``。
- 时间步 h 落在第 ``knot_idx = h // steps`` 段，局部参数 ``t = h/steps - knot_idx``；
  超出最后一段的时间步钳到最后一段并取 ``t = 1``。
- 第 knot_idx 段的局部支撑是 ``u[knot_idx - S + i]``，``i = 0..S-1``，越界处先置 0。
- 起点边界（``knot_idx < S``）：用起始状态 ``(p, v, a, j)`` 经阶数相关的系数表算出
  S 个固定节点 ``fixed[i] = Cp[i] p + Cv[i] v dt + Ca[i] a dt^2 + Cj[i] j dt^3``，
  覆盖支撑窗口中落在控制点之前的位置。
- 终点边界分两种：``use_implicit_goal`` 为真时（``knot_idx > n_knots - 1``）用目标状态
  ``(p, -v, a, -j)`` 算固定节点并**倒序**填入窗口尾部（最后一个控制点被忽略）；
  为假时（``knot_idx > n_knots``）把最后一个控制点复制到窗口尾部，让轨迹静止。
- 起点或隐式终点边界段先把窗口整体减去边界位置再求值，避免 fp32 抵消误差。
  减掉之后固定节点的位置项恒为 0，所以固定节点只由 ``(v, a, j)`` 三项算出。
- 基函数走上游的 MATRIX 后端：``basis = C_D @ [t^D, ..., t, 1]``，k 阶导数只用前
  ``S - k`` 列并乘以降阶因子；速度/加速度/加加速度分别除以 ``knot_dt`` 的 1/2/3 次幂。

批量化结构（本模块不在 Python 里按支撑宽度 S、导数阶或边界情形分支）：

- 只依赖 ``(degree, n_knots, T, steps)`` 的量全部进"表"（:class:`_Tables`）：每个时间步的
  ``knot_idx``、``t``、四阶基函数 ``(T, 4, S)``、控制点 gather 索引、越界掩码，以及两张
  "窗口来源"索引表（隐式终点 / 复制终点各一张，起点覆盖已并入）。窗口来源索引指向
  ``[控制点窗口 S 项 | 起点固定节点 S 项 | 终点固定节点 S 项]`` 这个拼接后的候选张量，
  一次 ``gather`` 就得到支撑窗口，边界用索引表而不是分支表达。
- 前向 / 单 dt / 时间缩放三个算子的 ``padded_horizon`` 对整个 batch 相同时（python int），
  表按 ``(degree, n_knots, T, device, dtype)`` 缓存（:func:`_static_tables`，LRU 32 项）；
  表只由这几个键决定，键变了就是另一张表，没有别的失效条件。``padded_horizon`` 逐条
  轨迹不同时（单 dt 路径）表在设备上按 ``(B, T)`` 现算，不缓存。
- 四阶导数的点积一次算出 ``(B, T, 4, dof)``，之后一次除以 ``[1, dt, dt^2, dt^3]``。

数值细节：nvcc 默认把 ``acc += a * b`` 收缩成 fma。基函数的矩阵乘和节点与基函数的
点积都是这样的累加链；加加速度要再除以 ``knot_dt^3``（``knot_dt = 0.025`` 时放大
64000 倍），fp32 一个 ulp 的差别就会超出容差。所以这里用误差无损变换
（Dekker 两积 + 两和）在纯 fp32 里模拟 fma，不依赖 float64，MPS 等没有双精度的
设备也能跑。

哪些累加链必须保留 fma（把 golden 用例逐阶换成普通 ``a*b+c`` 后看最差"误差/允许值"）：

- 基函数链 ``C_D @ t_powers``：静态表路径下只在建表时算一次，代价可忽略，直接保留 fma；
  单 dt 路径逐调用现算，批到 ``(B, T, 4, S)`` 上只有 S 次模拟 fma。
- 节点 × 基函数的点积链（本模块 :func:`evaluate_trajectory`）：位置、速度换成普通乘加
  能过 forward 容差（rtol 1e-4 / atol 1e-5，最差 0.02× / 0.59×），**加速度与加加速度不行**
  （19× 与 1262×，单 dt 用例 3140×）——二阶/三阶差分 ``-w0 + 3w1 - 3w2 + w3`` 大项抵消后再
  除以 ``knot_dt^2`` / ``knot_dt^3``，普通乘加的 1 ulp 被放大到 1e-4 量级。所以四阶一起走
  同一条 fma 链（``S - 1`` 次模拟 fma，批到 ``(B, T, 4, dof)`` 上，拆开反而多派发）。
- 反向的 ``sum_j g[j] * basis[S-1-j]`` 链（trajectory.py）：梯度容差（rtol 1e-3 / atol 1e-4）
  下换成普通乘加最差 0.32×，一次 ``einsum`` 也是 0.32×（cpu）/ 0.01×（mps 的矩阵乘本身走
  fma），都能过，所以反向用 ``einsum``，不保留 fma 链。
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import torch

#: 上游 ``fp32Precision``，用于 ``knot_dt`` 的下限。
FP32_PRECISION = 1e-6

#: 均匀 B 样条基矩阵 ``C_D``，``basis = C_D @ [t^D, ..., t, 1]``（``bspline_basis_matrix.cuh``）。
_BASIS_MATRIX: dict[int, list[list[float]]] = {
    3: [
        [-1.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0, 1.0 / 6.0],
        [3.0 / 6.0, -6.0 / 6.0, 0.0, 4.0 / 6.0],
        [-3.0 / 6.0, 3.0 / 6.0, 3.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 0.0, 0.0, 0.0],
    ],
    4: [
        [1.0 / 24.0, -4.0 / 24.0, 6.0 / 24.0, -4.0 / 24.0, 1.0 / 24.0],
        [-4.0 / 24.0, 12.0 / 24.0, -6.0 / 24.0, -12.0 / 24.0, 11.0 / 24.0],
        [6.0 / 24.0, -12.0 / 24.0, -6.0 / 24.0, 12.0 / 24.0, 11.0 / 24.0],
        [-4.0 / 24.0, 4.0 / 24.0, 6.0 / 24.0, 4.0 / 24.0, 1.0 / 24.0],
        [1.0 / 24.0, 0.0, 0.0, 0.0, 0.0],
    ],
    5: [
        [-1.0 / 120.0, 5.0 / 120.0, -10.0 / 120.0, 10.0 / 120.0, -5.0 / 120.0, 1.0 / 120.0],
        [5.0 / 120.0, -20.0 / 120.0, 20.0 / 120.0, 20.0 / 120.0, -50.0 / 120.0, 26.0 / 120.0],
        [-10.0 / 120.0, 30.0 / 120.0, 0.0, -60.0 / 120.0, 0.0, 66.0 / 120.0],
        [10.0 / 120.0, -20.0 / 120.0, -20.0 / 120.0, 20.0 / 120.0, 50.0 / 120.0, 26.0 / 120.0],
        [-5.0 / 120.0, 5.0 / 120.0, 10.0 / 120.0, 10.0 / 120.0, 5.0 / 120.0, 1.0 / 120.0],
        [1.0 / 120.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
}

#: 边界固定节点系数，行依次是位置/速度/加速度/加加速度（``bspline_boundary_constraint.cuh``）。
_FIXED_KNOT_COEFFS: dict[int, list[list[float]]] = {
    3: [
        [1.0, 1.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0, 2.0],
        [1.0 / 3.0, -1.0 / 6.0, 1.0 / 3.0, 11.0 / 6.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    4: [
        [1.0, 1.0, 1.0, 1.0, 1.0],
        [-3.0 / 2.0, -1.0 / 2.0, 1.0 / 2.0, 3.0 / 2.0, 5.0 / 2.0],
        [11.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, 11.0 / 12.0, 35.0 / 12.0],
        [-3.0 / 12.0, 1.0 / 12.0, -1.0 / 12.0, 3.0 / 12.0, 25.0 / 12.0],
    ],
    5: [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        [1.75, 0.25, -0.25, 0.25, 1.75, 4.25],
        [-0.833333, 0.083333, 0.0, -0.083333, 0.833333, 3.75],
    ],
}


#: Veltkamp 拆分常数 2^12 + 1：把 24 位 fp32 尾数拆成两个 12 位的半字。
_SPLIT = 4097.0


def _split(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Veltkamp 拆分：``a = hi + lo``，两半各只占 12 位尾数，乘积在 fp32 里精确。"""
    ca = a * _SPLIT
    hi = ca - (ca - a)
    return hi, a - hi


def _fma_split(
    a: torch.Tensor, b: torch.Tensor, bh: torch.Tensor, bl: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """:func:`fma` 的内部版本，``b`` 的拆分 ``(bh, bl)`` 由调用方预先算好（基函数表可缓存）。"""
    p = a * b
    ah, al = _split(a)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    s = p + c
    bb = s - p
    t = (p - (s - bb)) + (c - bb)
    return s + (t + e)


def fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """纯 fp32 模拟 ``fma(a, b, c) = round(a * b + c)``，与 CUDA 的 fma 收缩对齐。

    Dekker 两积把 ``a * b`` 精确拆成 ``p + e``，两和把 ``p + c`` 精确拆成 ``s + t``，
    最后 ``s + (t + e)`` 只舍入一次。极少数平局情形会和硬件 fma 差一个 ulp。
    输入必须是 fp32 张量（或可广播的 python 数）。
    """
    a = torch.as_tensor(a, dtype=c.dtype, device=c.device)
    b = torch.as_tensor(b, dtype=c.dtype, device=c.device)
    bh, bl = _split(b)
    return _fma_split(a, b, bh, bl, c)


def support_size(degree: int) -> int:
    """支撑宽度 S = D + 1，同时校验阶数是否被上游支持。"""
    if degree not in _BASIS_MATRIX:
        raise ValueError(f"B 样条阶数只支持 {sorted(_BASIS_MATRIX)}，收到 {degree}")
    return degree + 1


def basis_all(t: torch.Tensor, degree: int) -> torch.Tensor:
    """位置/速度/加速度/加加速度四组基函数一次算出，形状 ``t.shape + (4, S)``。

    与上游 MATRIX 后端一致：``basis_k[i] = sum_j C[i][j] * d^k/dt^k (t^(D-j))``，
    k 阶导数只有前 ``S - k`` 列非零，系数是 ``(D-j)(D-j-1)...(D-j-k+1)``。
    上游 ``t_powers`` 写成 ``factor * t * t * ...`` 从左到右乘，这里用掩码在 ``(4, S)``
    上同步走 D 步保持同样的舍入顺序；累加链按列 j 顺序走 S 次模拟 fma，
    k 阶导数多出来的列系数为 0（``fma(0, x, acc) == acc``），结果与逐阶单算完全一致。
    """
    S = support_size(degree)
    device, dtype = t.device, t.dtype
    coeff = _BASIS_MATRIX[degree]
    factor = [[1.0] * S for _ in range(4)]
    exponent = [[0] * S for _ in range(4)]
    cmat = [[[0.0] * S for _ in range(S)] for _ in range(4)]
    for k in range(4):
        for j in range(S):
            if j < S - k:
                for m in range(k):
                    factor[k][j] *= degree - j - m
                exponent[k][j] = degree - j - k
                for i in range(S):
                    cmat[k][i][j] = coeff[i][j]
            else:
                factor[k][j] = 0.0
                exponent[k][j] = -1
    factor_t = torch.tensor(factor, dtype=dtype, device=device)
    exponent_t = torch.tensor(exponent, device=device)
    cmat_t = torch.tensor(cmat, dtype=dtype, device=device)  # (4, S, S) [k, i, j]

    t_ = t[..., None, None]
    term = factor_t.expand(t.shape + (4, S))
    for m in range(degree):
        term = torch.where(m < exponent_t, term * t_, term)  # (..., 4, S) [k, j]
    acc = cmat_t[:, :, 0] * term[..., :, 0, None]
    for j in range(1, S):
        acc = fma(cmat_t[:, :, j], term[..., :, j, None], acc)  # (..., 4, S) [k, i]
    return acc


@dataclass(frozen=True)
class _Tables:
    """只依赖 ``(degree, n_knots, T, steps)`` 的逐时间步表，``Bt`` 为 1（静态缓存）或 B。"""

    steps_f: torch.Tensor  #: ``(Bt,)`` 每段步数，fp32。
    start: torch.Tensor  #: ``(Bt, T, 1)`` 起点边界段。
    goal_impl: torch.Tensor  #: ``(Bt, T, 1)`` 隐式终点模式下的终点边界段（且非起点）。
    gather_idx: torch.Tensor  #: ``(Bt, T*S, 1)`` 控制点窗口的 gather 索引（已钳位）。
    valid: torch.Tensor  #: ``(Bt, T, S, 1)`` 窗口位置是否落在控制点内。
    sel_impl: torch.Tensor  #: ``(Bt, T, S, 1)`` 隐式终点模式的窗口来源索引（候选张量 3S 项）。
    sel_rep: torch.Tensor  #: ``(Bt, T, S, 1)`` 复制终点模式的窗口来源索引。
    basis_cols: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]
    """按支撑位置 i 预先切好的 ``(basis, hi, lo)``，各 ``(Bt, T, 4, 1)``；hi/lo 是 Veltkamp 两半。"""
    fixed_coeffs: torch.Tensor  #: ``(3, S)`` 固定节点的速度/加速度/加加速度系数。


def _build_tables(
    degree: int, n_knots: int, T: int, steps: torch.Tensor, dtype: torch.dtype
) -> _Tables:
    """按每条轨迹的 ``steps``（``(Bt,)`` long）在设备上算出 :class:`_Tables`。"""
    S = support_size(degree)
    device = steps.device
    padded_n_knots = n_knots + S

    has_steps = (steps > 0)[:, None]
    steps_safe = steps.clamp_min(1)[:, None]
    h = torch.arange(T, device=device)[None, :]
    knot_idx = torch.where(has_steps, torch.div(h, steps_safe, rounding_mode="floor"), 0)
    t_mod = torch.where(has_steps, h.to(dtype) / steps_safe.to(dtype) - knot_idx.to(dtype), 0.0)
    overflow = knot_idx >= padded_n_knots
    knot_idx = torch.where(overflow, padded_n_knots - 1, knot_idx)
    t_mod = torch.where(overflow, 1.0, t_mod)  # (Bt, T)
    Bt = knot_idx.shape[0]

    tt = torch.arange(S, device=device)
    src = (knot_idx - S)[:, :, None] + tt  # (Bt, T, S)
    valid = (src >= 0) & (src < n_knots)
    gather_idx = src.clamp(0, n_knots - 1).reshape(Bt, T * S, 1)

    start = knot_idx < S
    goal_impl = (knot_idx > n_knots - 1) & ~start
    goal_rep = (knot_idx > n_knots) & ~start
    loop_impl = (knot_idx - n_knots + 1)[:, :, None]
    loop_rep = (knot_idx - n_knots)[:, :, None]
    k3 = knot_idx[:, :, None]
    base = tt.expand(Bt, T, S)
    # 候选张量布局：[控制点窗口 0..S-1 | 起点固定节点 S..2S-1 | 终点固定节点 2S..3S-1]。
    m_start = start[:, :, None] & (k3 + tt < S)
    i_start = S + (k3 + tt).clamp(0, S - 1)
    m_impl = goal_impl[:, :, None] & (tt >= S - loop_impl)
    i_impl = 2 * S + (2 * S - 1 - loop_impl - tt).clamp(0, S - 1)
    m_rep = goal_rep[:, :, None] & (tt >= S - loop_rep)
    i_rep = (S - loop_rep - 1).clamp(0, S - 1).expand(Bt, T, S)
    sel_impl = torch.where(m_start, i_start, torch.where(m_impl, i_impl, base))
    sel_rep = torch.where(m_start, i_start, torch.where(m_rep, i_rep, base))

    basis = basis_all(t_mod, degree)  # (Bt, T, 4, S)
    basis_hi, basis_lo = _split(basis)
    basis_cols = tuple(
        (basis[..., i, None], basis_hi[..., i, None], basis_lo[..., i, None]) for i in range(S)
    )
    fixed_coeffs = torch.tensor(_FIXED_KNOT_COEFFS[degree][1:], dtype=dtype, device=device)
    return _Tables(
        steps_f=steps.to(dtype),
        start=start[:, :, None],
        goal_impl=goal_impl[:, :, None],
        gather_idx=gather_idx,
        valid=valid[..., None],
        sel_impl=sel_impl[..., None],
        sel_rep=sel_rep[..., None],
        basis_cols=basis_cols,
        fixed_coeffs=fixed_coeffs,
    )


@functools.lru_cache(maxsize=32)
def _static_tables(
    degree: int, n_knots: int, T: int, device: torch.device, dtype: torch.dtype
) -> _Tables:
    """整个 batch 共用 ``padded_horizon = T`` 时的表（``Bt = 1``），按键缓存。

    ``steps = (T - 1) // (n_knots + S)`` 由键完全决定，所以表没有其它失效条件；
    键里的 ``device`` 保证表与输入同设备，``dtype`` 固定 fp32 的舍入顺序。
    """
    S = support_size(degree)
    steps = torch.tensor([(T - 1) // (n_knots + S)], device=device)
    return _build_tables(degree, n_knots, T, steps, dtype)


def evaluate_trajectory(
    u_position: torch.Tensor,
    start_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    goal_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    interpolated_dt: torch.Tensor,
    use_implicit_goal: torch.Tensor,
    padded_horizon: torch.Tensor | int,
    num_timesteps: int,
    degree: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """批量求 B 样条轨迹的位置、速度、加速度、加加速度。

    对应上游 ``interpolate_bspline_trajectory``，一次算完 ``batch x num_timesteps x dof``。

    Args:
        u_position: 控制点 ``(B, n_knots, dof)``。
        start_state: 每条轨迹已按 ``start_idx`` 取好的起始 ``(p, v, a, j)``，各 ``(B, dof)``。
        goal_state: 已按 ``goal_idx`` 取好的目标 ``(p, v, a, j)``，各 ``(B, dof)``；
            内部按上游约定取 ``(p, -v, a, -j)``。
        interpolated_dt: 每条轨迹的插值 dt ``(B,)``。
        use_implicit_goal: 每条轨迹是否用隐式终点约束 ``(B,)`` bool。
        padded_horizon: 每条轨迹的 ``horizon + 1``；决定每段插值步数。python int 表示
            整个 batch 相同，走缓存的静态表；``(B,)`` 张量则逐条轨迹在设备上建表。
        num_timesteps: 实际求值的时间步个数 T（前向等于 padded_horizon，
            single_dt 路径等于 ``max_out_tsteps``，多出的时间步停在终点）。
        degree: 样条阶数。

    Returns:
        ``(pos, vel, acc, jerk)``，各 ``(B, T, dof)`` fp32。
    """
    B, n_knots, dof = u_position.shape
    S = support_size(degree)
    T = num_timesteps
    dtype = u_position.dtype
    device = u_position.device

    if isinstance(padded_horizon, int):
        tb = _static_tables(degree, n_knots, T, device, dtype)
    else:
        S_ = n_knots + S
        steps = torch.div(padded_horizon.long() - 1, S_, rounding_mode="floor")  # (B,)
        tb = _build_tables(degree, n_knots, T, steps, dtype)

    knot_dt = torch.clamp_min(interpolated_dt, FP32_PRECISION) * tb.steps_f  # (B,)
    implicit = use_implicit_goal.bool()[:, None, None]  # (B,1,1)
    kdt = knot_dt[:, None, None, None]
    kdt2 = kdt * kdt
    kdt3 = kdt2 * kdt

    # 起点 / 终点固定节点 (B, 2, S, dof)：位置项减去边界位置后恒为 0，只剩三项。
    sp, sv, sa, sj = start_state
    gp, gv, ga, gj = goal_state
    vel2 = torch.stack([sv, -gv], dim=1)[:, :, None, :]
    acc2 = torch.stack([sa, ga], dim=1)[:, :, None, :]
    jerk2 = torch.stack([sj, -gj], dim=1)[:, :, None, :]
    cf = tb.fixed_coeffs[:, None, :, None]  # (3, 1, S, 1)
    fixed = (cf[0] * vel2) * kdt + (cf[1] * acc2) * kdt2 + (cf[2] * jerk2) * kdt3

    # 控制点窗口，边界位置偏移，候选拼接后按来源索引一次 gather 得到支撑窗口。
    knots = torch.gather(u_position, 1, tb.gather_idx.expand(B, T * S, dof)).view(B, T, S, dof)
    knots = torch.where(tb.valid, knots, 0.0)
    offset = torch.where(
        tb.start, sp[:, None, :], torch.where(implicit & tb.goal_impl, gp[:, None, :], 0.0)
    )  # (B, T, dof)
    knots = knots - offset[:, :, None, :]
    candidates = torch.cat(
        [knots, fixed[:, 0:1].expand(B, T, S, dof), fixed[:, 1:2].expand(B, T, S, dof)], dim=2
    )
    sel = torch.where(implicit[..., None], tb.sel_impl, tb.sel_rep)
    window = torch.gather(candidates, 2, sel.expand(B, T, S, dof))[:, :, None].unbind(3)

    # 四阶导数一条 fma 链：(B, T, 4, dof)。
    acc = window[0] * tb.basis_cols[0][0]
    for i in range(1, S):
        acc = _fma_split(window[i], *tb.basis_cols[i], acc)
    scale = torch.cat(
        [torch.ones_like(knot_dt)[:, None], kdt.view(B, 1), kdt2.view(B, 1), kdt3.view(B, 1)], dim=1
    )  # (B, 4)
    out = acc / scale[:, None, :, None]
    return offset + out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]
