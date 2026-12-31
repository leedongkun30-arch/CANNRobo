# SPDX-License-Identifier: Apache-2.0
"""时间最优重定时（timeopt）IRLS/原对偶求解器的 torch 实现与设备分派。

上游 ``curobo/_src/trajectory/timeopt/timeopt_solver.py``（commit 8991ec1）的
``CudaTimeOptSolver`` 在 host 侧编排一串 NVRTC kernel：``prepare_path`` /
``prepare_coefficients`` / ``solve(iterations)``（每轮 assemble → factor_reduce →
factor → affine → correct_reduce → correct → bounds → search_bounds → search →
accept）/ ``finish``。所有 kernel 都经实例方法 ``_launch(name, grid, *arguments)``
启动，参数是张量与 int 标量。

本模块提供两层：

- 模块级 :func:`launch`：按 kernel 名选择实现，**原地写入**传入的张量，
  语义逐一对应 ``kernels/trajectory/timeopt/`` 下的 ``timeopt_io_kernel.cuh``、
  ``timeopt_solver_kernel.cuh`` 与 ``timeopt_path_helpers.cuh``。golden 回放直接调用它
  （``_launch = launch``）。mps 的装配、仿射、步长、线搜索和三处跨 tile 归约由
  :mod:`cannrobo.metal.timeopt_solver` 实现，``USE_METAL_SOLVER = False`` 可单独关闭。
  npu 由 :mod:`cannrobo.pypto.timeopt` 登记可用的 PyPTO-Pro kernel，
  ``USE_PYPTO = False`` 可关。其余步骤走本文件的 torch 实现。设备 kernel 失败直接抛错。
- :class:`TimeOptSolver`：host 侧编排。上游模块顶层 ``from cuda.core import LaunchConfig``，
  没装 ``cuda-python`` 时整个模块导入即失败，无法继承 ``CudaTimeOptSolver`` 再只覆盖
  ``_launch``；所以这里**逐字复制**了上游 ``__init__`` / ``prepare_output`` /
  ``prepare_path`` / ``prepare_coefficients`` / ``finish`` / ``_initialize`` /
  ``_predict`` / ``_correct`` / ``_search_and_accept`` / ``solve``（它们只用 numpy/torch，
  不碰 CUDA），只把 ``_launch`` 换成 :func:`launch`。

数据布局（B 批、T 个 tile、每 tile 64 条记录、N = 64T）：

- ``meta (N, 2)`` int32：每条记录的 ``(kind, item)``，kind ∈ {关节约束 0、正控制 1、
  时长采样 2、填充 3}；``offsets (T,)`` 是 tile 的首个局部控制下标；``starts (30,)`` 是
  每个支撑区间对应的 tile 范围。
- ``basis (3, points, 4)``：每个网格点上 4 个局部控制的 B 样条值及一、二阶导。
- ``path (4, B, points, dof)``：空间路径对进度 s 的位置与一、二、三阶导；
  ``torque (B, 3, points, dof)``：逆动力学系数 A/B/g（``tau = g + A x'/2 + B x``）。
- ``state (B, 336)``：每条路径的求解器状态，偏移见 :class:`_StateOffset`。
- ``rows (4, B, N, 4)`` / ``bounds (2, B, N)`` / ``jacobian (B, N, 4)``：约束行；
  ``row_state (4, 7, B, N)``：每条记录 7 个约束面的 slack / dual / 仿射乘积 / 对偶方向。
- ``partials (B, T, 16)``：每 tile 的归约结果（assemble 与 affine 复用、布局不同）。

数值约定：全部 fp32，设备无关。上游用 nvcc ``--fmad=true --prec-div=false
--prec-sqrt=false`` 编译，``a * b + c`` 会被收缩成 fma；这里凡是会被收缩的表达式都用
:func:`cannrobo.backends.torch_ref.trajectory_timeopt.fma`（mps 上是 Metal 的硬件 fma，
其余设备在纯 fp32 里 Dekker 模拟），收缩规则按 LLVM
的习惯：``x*y + z`` 融合左侧乘积（``fma(x, y, z)``，``z`` 若是乘积先单独舍入）。
block 内的归约（``warp_sum`` / ``reduce_sums`` / ``fused_block_sum``）按 CUDA 的
shuffle 树原样折半相加，lane 跨步的循环先按 lane 顺序累加再折半，保证求和顺序一致。
``rsqrtf`` / 近似除法 / ``sqrtf`` 的最后一位差异无法复现，依靠容差吸收。
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from cannrobo.backends.torch_ref._bspline import _FIXED_KNOT_COEFFS
from cannrobo.backends.torch_ref.trajectory_timeopt import (
    _evaluate_cubic,
    _f32,
    fma,
    fmax,
    fmin,
)
from cannrobo.metal import timeopt as metal_timeopt
from cannrobo.metal import timeopt_solver as metal_solver

if TYPE_CHECKING:
    from cannrobo._src.trajectory.timeopt.timeopt_basis import TimeOptProblem


class _StateOffset(IntEnum):
    """``state`` 里的 float 偏移，与 ``timeopt_common.cuh`` 的 ``FusedState`` 一致。

    标量占前 16 个，每个向量保留 32 个，带状因子每个控制保留 4 个。
    """

    SPEED_SCALE = 0
    FIXED_CONTROLS = 1
    BEST_COST = 2
    PRIMAL_STEP = 3
    DUAL_STEP = 4
    ACCEPTED = 5
    ITERATION_VALID = 6
    NUMERICAL_OK = 7
    GAP = 9
    CENTERING = 10
    CONTROLS = 16
    BEST_CONTROLS = 48
    GRADIENT = 80
    DIAGONAL_SCALE = 112
    PREDICTOR = 144
    CORRECTOR = 176
    FACTOR = 208
    SIZE = 336


#: CUDA block 的线程数、warp 数，决定归约树的形状。
_THREADS = 256
_WARP = 32
_WARPS = _THREADS // _WARP
#: 每个 tile 的记录数（每条记录 4 个 lane 分别处理速度/加速度/力矩/加加速度）。
_RECORDS_PER_TILE = _THREADS // 4
_CONTROLS = 32
_CONSTRAINTS_PER_RECORD = 7
_PARTIALS_PER_TILE = 16
_LINE_SEARCH_STEPS = 8
#: 带宽为 3 的带状矩阵：``F_FACTOR + lane*4 + k`` 存 ``H[lane, lane-k]``。
_BAND = 4

#: 记录类型（``TimeOptRecord``）。
_JOINT_LIMITS, _POSITIVE_CONTROL, _DURATION = 0, 1, 2
#: ``row_state`` 的四个平面（``RowState``）。
_ROW_SLACK, _ROW_DUAL, _ROW_AFFINE_PRODUCT, _ROW_DUAL_DIRECTION = 0, 1, 2, 3
#: ``partials`` 两种布局（``AssemblyPartial`` / ``AffinePartial``）。
_ASSEMBLY_GRADIENT, _ASSEMBLY_HESSIAN, _ASSEMBLY_INVALID = 0, 4, 15
_AFFINE_RHS, _AFFINE_CENTERING_RHS = 0, 4
_AFFINE_PRIMAL_BOUND, _AFFINE_DUAL_BOUND, _AFFINE_MOMENTS = 8, 9, 10
#: 下三角 4x4 的打包顺序 ``i*(i+1)/2 + j``。
_LOWER = [(i, j) for i in range(4) for j in range(i + 1)]
_LOWER_I = [i for i, _ in _LOWER]
_LOWER_J = [j for _, j in _LOWER]
#: 7 个约束面各属于哪个 family、取正还是负方向（``_constraint_planes`` 的展开表）。
_PLANE_FAMILY = [0, 1, 1, 2, 2, 3, 3]
_PLANE_SIGN = [1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
#: 每个 family 的 ``(正面, 负面)`` 下标；family 0 只有第 0 面，两处都填 0。
_FAMILY_POS = [0, 1, 3, 5]
_FAMILY_NEG = [0, 2, 4, 6]


class _Constants:
    """按设备缓存的常量下标/符号张量，避免每次派发都从 Python 列表建张量并拷到设备。"""

    _cache: ClassVar[dict[str, _Constants]] = {}

    def __init__(self, device: torch.device) -> None:
        long = torch.long
        self.lower_i = torch.tensor(_LOWER_I, dtype=long, device=device)
        self.lower_j = torch.tensor(_LOWER_J, dtype=long, device=device)
        self.plane_family = torch.tensor(_PLANE_FAMILY, dtype=long, device=device)
        self.plane_sign = torch.tensor(_PLANE_SIGN, dtype=torch.float32, device=device)[
            :, None, None
        ]
        self.family_pos = torch.tensor(_FAMILY_POS, dtype=long, device=device)
        self.family_neg = torch.tensor(_FAMILY_NEG, dtype=long, device=device)
        self.pair_pos = torch.tensor(_FAMILY_POS[1:], dtype=long, device=device)
        self.pair_neg = torch.tensor(_FAMILY_NEG[1:], dtype=long, device=device)
        self.has_negative = torch.tensor([False, True, True, True], device=device)[:, None, None]
        self.eye_eps = torch.eye(_CONTROLS, dtype=torch.float32, device=device) * 1e-6
        self.lane = torch.arange(_CONTROLS, device=device)
        self.band_k = torch.arange(_BAND, device=device)
        i, k = self.lane[:, None], self.band_k[None, :]
        row, column = self.lane[:, None], self.lane[None, :]
        distance = (row - column).abs()
        self.to_dense = torch.where(
            distance < _BAND, torch.maximum(row, column) * _BAND + distance, -1
        ).reshape(-1)
        self.dense_mask = (self.to_dense >= 0).to(torch.float32)
        self.to_band = torch.where(i >= k, i * _CONTROLS + (i - k), -1).reshape(-1)
        self.band_mask = (self.to_band >= 0).to(torch.float32)
        self.identity_band = (k == 0).to(torch.float32).expand(_CONTROLS, _BAND)
        self.lane_minus_k = i - k

    @classmethod
    def get(cls, device: torch.device) -> _Constants:
        key = str(device)
        consts = cls._cache.get(key)
        if consts is None:
            consts = cls._cache[key] = cls(device)
        return consts


def _pick(x: torch.Tensor, index: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """``x.index_select(dim, index)``：用缓存的设备端下标做 gather，不走 Python 列表索引。"""
    return torch.index_select(x, dim, index)


# ---------------------------------------------------------------------------
# 归约与小工具
# ---------------------------------------------------------------------------


def _fold(x: torch.Tensor, op: Callable) -> torch.Tensor:
    """沿最后一维按 shuffle 树折半归约（``value = op(value[i], value[i + n/2])``）。

    最后一维长度必须是 2 的幂；求和时与 CUDA ``warp_sum`` 的舍入顺序逐位一致。
    """
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError(f"归约宽度必须是 2 的幂，收到 {n}")
    while n > 1:
        n //= 2
        x = op(x[..., :n], x[..., n : 2 * n])
    return x[..., 0]


def _pad_last(x: torch.Tensor, width: int, fill: float) -> torch.Tensor:
    """把最后一维补齐到 ``width`` 的整数倍，补 ``fill``。"""
    rem = (-x.shape[-1]) % width
    if rem:
        x = torch.cat([x, x.new_full((*x.shape[:-1], rem), fill)], dim=-1)
    return x


def _strided(x: torch.Tensor, threads: int, op: Callable, fill: float) -> torch.Tensor:
    """模拟 ``for (i = tid; i < n; i += threads) acc = op(acc, x[i])``。

    返回每个线程的累加值 ``(..., threads)``；线程的首个元素直接作为初值
    （``0 + v == v``、``fmin(inf, v) == v``），与 CUDA 的初值语义一致。
    """
    x = _pad_last(x, threads, fill)
    x = x.reshape(*x.shape[:-1], -1, threads)
    acc = x[..., 0, :]
    for chunk in range(1, x.shape[-2]):
        acc = op(acc, x[..., chunk, :])
    return acc


def _warp_sum(x: torch.Tensor) -> torch.Tensor:
    """``warp_sum``：32 个 lane 的 shuffle 树求和。"""
    return _fold(x, torch.add)


def _block_sum(x: torch.Tensor) -> torch.Tensor:
    """``fused_block_sum`` / ``reduce_sums``：先每 warp 树求和，再对 8 个 warp 树求和。"""
    x = x.reshape(*x.shape[:-1], _WARPS, _WARP)
    return _fold(_fold(x, torch.add), torch.add)


def _block_min(x: torch.Tensor) -> torch.Tensor:
    """``fused_block_min``：``fminf`` 与顺序无关，直接折半。"""
    return _fold(x, fmin)


def _block_max(x: torch.Tensor) -> torch.Tensor:
    """上游用 ``-fused_block_min(-x)`` 取最大值。"""
    return _fold(x, fmax)


def _dot4(a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``dot4``：``a.x*y0 + a.y*y1 + a.z*y2 + a.w*y3`` 的 fma 收缩形式。"""
    if metal_timeopt.should_dispatch(a):
        return metal_timeopt.dot4(a, y)
    acc = a[..., 1] * y[..., 1]
    acc = fma(a[..., 0], y[..., 0], acc)
    acc = fma(a[..., 2], y[..., 2], acc)
    return fma(a[..., 3], y[..., 3], acc)


def _outer(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``fused_outer``：``weight * a[i] * a[j]`` 的打包下三角 ``(..., 10)``，10 项一次算完。"""
    c = _Constants.get(a.device)
    return (weight[..., None] * _pick(a, c.lower_i, -1)) * _pick(a, c.lower_j, -1)


def _boundary(value: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """``fused_boundary``：沿方向 ``delta`` 走到 ``value`` 归零的最大步长。"""
    inf = _f32(float("inf"), value)
    return torch.where(delta < 0.0, -value / fmin(delta, _f32(-1e-30, value)), inf)


def _gather4(source: torch.Tensor, base: int, first: torch.Tensor) -> torch.Tensor:
    """取 ``source[b, base + first[n] + k]``，``k = 0..3`` -> ``(B, N, 4)``。"""
    batch = source.shape[0]
    index = base + first[None, :, None] + torch.arange(4, device=source.device)[None, None, :]
    index = index.expand(batch, -1, -1).reshape(batch, -1)
    return torch.gather(source, 1, index).reshape(batch, first.shape[0], 4)


def _write(target: torch.Tensor, mask: torch.Tensor, value: torch.Tensor) -> None:
    """只在 ``mask`` 为真处原地写入 ``value``，其余保持原值（对应 kernel 里的条件写）。"""
    target.copy_(torch.where(mask, value, target))


def _scale_bounds(
    v: torch.Tensor,
    a: torch.Tensor,
    j: torch.Tensor,
    dynamic: torch.Tensor,
    g: torch.Tensor,
    vlim: torch.Tensor,
    alim: torch.Tensor,
    jlim: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """平方速度缩放的采样区间 ``[lo, hi]`` 与有效性（``coefficients`` / ``output`` 共用）。

    ``v``/``a``/``j`` 是绝对值，``dynamic``/``g`` 是力矩的线性项与重力项；关节限
    ``(dof,)`` 沿最后一维广播。
    """
    hi = torch.full_like(v, float("inf"))
    lo = torch.zeros_like(v)
    ratio = vlim / v
    hi = torch.where(v > 0.0, fmin(hi, ratio * ratio), hi)
    hi = torch.where(a > 0.0, fmin(hi, alim / a), hi)
    hi = torch.where(j > 0.0, fmin(hi, torch.pow(jlim / j, _f32(2.0 / 3.0, v))), hi)
    left = (lower - g) / dynamic
    right = (upper - g) / dynamic
    nonzero = dynamic != 0.0
    lo = torch.where(nonzero, fmax(lo, fmin(left, right)), lo)
    hi = torch.where(nonzero, fmin(hi, fmax(left, right)), hi)
    valid = valid & torch.where(nonzero, True, (g >= lower) & (g <= upper))
    return hi, lo, valid


def _tile_bounds(
    hi: torch.Tensor, lo: torch.Tensor, valid: torch.Tensor, tiles: int, out: torch.Tensor
) -> None:
    """按 256 项一个 tile 做 block 归约，写 ``out (B, tiles, 3) = (min hi, max lo, min valid)``。"""
    batch = hi.shape[0]
    width = tiles * _THREADS
    hi = _pad_last(hi.reshape(batch, -1), width, float("inf")).reshape(batch, tiles, _THREADS)
    lo = _pad_last(lo.reshape(batch, -1), width, 0.0).reshape(batch, tiles, _THREADS)
    ok = _pad_last(valid.reshape(batch, -1).to(hi.dtype), width, 1.0).reshape(
        batch, tiles, _THREADS
    )
    out[:, :, 0] = _block_min(hi)
    out[:, :, 1] = _block_max(lo)
    out[:, :, 2] = _block_min(ok)


def _reduce_bounds(bounds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """跨 tile 合并 ``(B, tiles, 3)`` 的区间：``fused_seed`` / ``fused_output_status`` 的前半段。"""
    hi = _block_min(_strided(bounds[:, :, 0], _THREADS, fmin, float("inf")))
    lo = _block_max(_strided(bounds[:, :, 1], _THREADS, fmax, 0.0))
    valid = _block_min(_strided(bounds[:, :, 2], _THREADS, fmin, 1.0))
    return hi, lo, valid != 0.0


def _records(meta: torch.Tensor, offsets: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """每条记录的 ``(kind, item, 所在 tile 的首控制下标)``，全部 ``(N,)`` int64。"""
    first = offsets.long().repeat_interleave(_RECORDS_PER_TILE)
    return meta[:, 0].long(), meta[:, 1].long(), first


def _per_thread_sums(values: torch.Tensor, tiles: int) -> torch.Tensor:
    """``reduce_sums``：``values (B, N, 4, 16)`` 按线程 ``record*4 + family`` 排布后归约到 tile。"""
    batch = values.shape[0]
    flat = values.reshape(batch, tiles, _THREADS, _PARTIALS_PER_TILE).transpose(-1, -2)
    return _block_sum(flat)


# ---------------------------------------------------------------------------
# 输入与路径采样（timeopt_io_kernel.cuh）
# ---------------------------------------------------------------------------


def _kernel_inputs_and_path(
    grid,
    controls: torch.Tensor,
    start: torch.Tensor,
    goal: torch.Tensor,
    velocity: torch.Tensor,
    acceleration: torch.Tensor,
    jerk: torch.Tensor,
    knot_dt: torch.Tensor,
    reference_speed: torch.Tensor,
    saved_controls: torch.Tensor,
    saved_start: torch.Tensor,
    saved_goal: torch.Tensor,
    valid: torch.Tensor,
    stationary: torch.Tensor,
    segments: torch.Tensor,
    local: torch.Tensor,
    path: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    qdd: torch.Tensor,
    knots: int,
    dof: int,
    points: int,
    batch_size: int,
    start_offset: int,
) -> None:
    """``fused_inputs_and_path``：采样路径、保存输入、检查有限性与静止性。

    起点侧 4 个边界控制点由 ``compute_fixed_knots<3>`` 从 ``(start, velocity, acceleration,
    jerk)`` 与 ``knot_dt`` 算出；每个网格点按 ``segments``/``local`` 取 4 个支撑控制点
    （边界 / 优化变量 / 终点）求位置与一、二、三阶导，写入 ``path`` 以及逆动力学用的
    三组状态 ``q``/``qd``/``qdd``。``reference_speed[b] = (1/duration^2, 是否固定起点)``。
    """
    batch = controls.shape[0]
    device = controls.device
    spans = knots + 3 - start_offset
    dt = knot_dt
    dt2 = dt * dt
    dt3 = dt2 * dt
    coeffs = _FIXED_KNOT_COEFFS[3]
    boundary = []
    for i in range(4):
        acc = coeffs[0][i] * start
        acc = fma(coeffs[1][i] * velocity, dt[:, None], acc)
        acc = fma(coeffs[2][i] * acceleration, dt2[:, None], acc)
        acc = fma(coeffs[3][i] * jerk, dt3[:, None], acc)
        boundary.append(acc)
    boundary = torch.stack(boundary, dim=1)  # (B, 4, dof)

    index = segments.long()[None, :, None] + start_offset + torch.arange(4, device=device)
    index = index.expand(batch, -1, -1)  # (B, points, 4)
    from_start = index < 4
    from_goal = index >= knots + 3

    def gather(points_tensor: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        count = points_tensor.shape[1]
        flat = idx.clamp(0, count - 1).reshape(batch, -1)
        picked = torch.gather(points_tensor, 1, flat[:, :, None].expand(-1, -1, dof))
        return picked.reshape(batch, points, 4, dof)

    support = gather(controls, index - 4)
    support = torch.where(from_start[..., None], gather(boundary, index), support)
    support = torch.where(from_goal[..., None], goal[:, None, None, :], support)
    values = _evaluate_cubic(support, local[None, :].expand(batch, -1), spans)
    for k in range(4):
        path[k].copy_(values[k])
    q[:, 0].copy_(values[0])
    q[:, 1].copy_(values[0])
    q[:, 2].copy_(values[0])
    qd[:, 0].zero_()
    qd[:, 1].zero_()
    qd[:, 2].copy_(values[1])
    qdd[:, 0].zero_()
    qdd[:, 1].copy_(values[1])
    qdd[:, 2].copy_(values[2])

    duration = dt * float(spans)
    one = _f32(1.0, dt)
    speed = torch.zeros_like(dt) if start_offset else one / (duration * duration)
    if start_offset:
        finite = torch.ones(batch, dtype=torch.bool, device=device)
    else:
        finite = (dt > 0.0) & torch.isfinite(dt) & (speed > 0.0) & torch.isfinite(speed)
    saved_controls.copy_(controls)
    finite &= torch.isfinite(controls).all(dim=(1, 2))
    constant = (controls[:, : knots - 1] == start[:, None, :]).all(dim=(1, 2))
    static_start = ((velocity == 0.0) & (acceleration == 0.0) & (jerk == 0.0)).all(dim=1)
    saved_start.copy_(boundary)
    finite &= torch.isfinite(boundary).all(dim=(1, 2))
    constant &= (boundary == start[:, None, :]).all(dim=(1, 2))
    saved_goal.copy_(goal)
    finite &= torch.isfinite(start).all(dim=1) & torch.isfinite(goal).all(dim=1)
    constant &= (start == goal).all(dim=1)
    valid.copy_(finite)
    stationary.copy_(constant)
    reference_speed[:, 0] = speed
    reference_speed[:, 1] = (~static_start).to(speed.dtype) if not start_offset else 0.0


def _kernel_coefficients_and_seed_bounds(
    grid,
    path: torch.Tensor,
    torque: torch.Tensor,
    coefficients: torch.Tensor,
    vlim: torch.Tensor,
    alim: torch.Tensor,
    jlim: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    out: torch.Tensor,
    points: int,
    dof: int,
    batch_size: int,
    tiles: int,
    enable_inverse_dynamics: int,
) -> None:
    """``fused_coefficients_and_seed_bounds``：从三组逆动力学结果提取 A/B/g 并求均匀速度种子区间。

    均匀平方速度下 ``qdot = q'``、``qddot = q''``、``tau = g + A x'/2 + B x``；
    ``torque[b, 0]`` 是重力项 g，``torque[b, 1] - g`` 是 A，``torque[b, 2] - g`` 是 B。
    关闭逆动力学时系数全为 0，不读未初始化的 ``torque``。
    """
    batch = path.shape[1]
    v = path[1].abs()
    a = path[2].abs()
    j = path[3].abs()
    if enable_inverse_dynamics:
        g = torque[:, 0]
        dynamic = torque[:, 2] - g
        coefficients[:, 0] = torque[:, 1] - g
    else:
        g = torch.zeros_like(v)
        dynamic = torch.zeros_like(v)
        coefficients[:, 0] = 0.0
    coefficients[:, 1] = dynamic
    coefficients[:, 2] = g
    valid = (
        torch.isfinite(v)
        & torch.isfinite(a)
        & torch.isfinite(j)
        & torch.isfinite(dynamic)
        & torch.isfinite(g)
    )
    hi, lo, valid = _scale_bounds(v, a, j, dynamic, g, vlim, alim, jlim, lower, upper, valid)
    _tile_bounds(hi.reshape(batch, -1), lo.reshape(batch, -1), valid, tiles, out)


def _fused_seed(
    seed_bounds: torch.Tensor,
    reference_speed: torch.Tensor,
    state: torch.Tensor,
    feasible: torch.Tensor,
    numerical: torch.Tensor,
    uniform: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``fused_seed``：合并种子区间，初始化时间律控制与求解器状态。

    Returns:
        ``(base, valid)``：平方速度缩放 ``(B,)`` 与种子是否可行 ``(B,)`` bool。
    """
    hi, lo, valid = _reduce_bounds(seed_bounds)
    valid &= (hi > 0.0) & (hi >= lo)
    hi = torch.where(torch.isfinite(hi), hi, 1.0)
    reference = reference_speed[:, 0]
    fixed_start = reference_speed[:, 1] != 0.0
    reference_ok = (reference > 0.0) & torch.isfinite(reference)
    valid = torch.where(
        fixed_start, reference_ok, torch.where(reference != 0.0, valid & reference_ok, valid)
    )
    one = _f32(1.0, hi)
    tiny = _f32(1e-12, hi)
    margin = _f32(1e-4, hi) * (hi - lo)
    base = torch.where(
        fixed_start,
        torch.where(valid, reference, one),
        torch.where(valid, fmax(0.5 * (hi + lo), tiny), one),
    )
    y = torch.where(~fixed_start & valid, fma(-_f32(1e-4, hi), hi - lo, hi) / base, one)
    slow = ~fixed_start & (reference != 0.0) & valid
    base = torch.where(
        slow,
        fmax(fmin(reference, hi - margin), fmax(lo + margin, tiny)),
        base,
    )
    y = torch.where(slow, one, y)

    state[:, _StateOffset.CONTROLS : _StateOffset.CONTROLS + _CONTROLS] = y[:, None]
    state[:, _StateOffset.BEST_CONTROLS : _StateOffset.BEST_CONTROLS + _CONTROLS] = y[:, None]
    state[:, _StateOffset.SPEED_SCALE] = base
    state[:, _StateOffset.FIXED_CONTROLS] = torch.where(fixed_start, 2.0, 0.0)
    best_cost = torch.rsqrt(y)
    state[:, _StateOffset.BEST_COST] = best_cost
    state[:, _StateOffset.ACCEPTED] = 0.0
    state[:, _StateOffset.ITERATION_VALID] = 1.0
    state[:, _StateOffset.NUMERICAL_OK] = 1.0
    feasible.copy_(valid)
    numerical.fill_(True)
    uniform.copy_(best_cost * torch.rsqrt(base))
    return base, valid


# ---------------------------------------------------------------------------
# 求解器 kernel（timeopt_solver_kernel.cuh）
# ---------------------------------------------------------------------------


def _kernel_prepare(
    grid,
    meta: torch.Tensor,
    offsets: torch.Tensor,
    basis: torch.Tensor,
    path: torch.Tensor,
    torque: torch.Tensor,
    vlim: torch.Tensor,
    alim: torch.Tensor,
    jlim: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    seed_bounds: torch.Tensor,
    reference_speed: torch.Tensor,
    state: torch.Tensor,
    feasible: torch.Tensor,
    numerical: torch.Tensor,
    uniform: torch.Tensor,
    rows: torch.Tensor,
    bounds: torch.Tensor,
    points: int,
    dof: int,
    batch_size: int,
    tiles: int,
    seed_tiles: int,
) -> None:
    """``fused_prepare``：初始化时间律并构造每条记录的线性约束行。

    关节记录的四行分别是平方速度、加速度、力矩、加加速度的线性因子（正负成对约束
    共用一组导数）；正控制记录在自己的局部控制上放 ``-1``；时长记录不写行。
    固定起点（参考时间律）时 s=0 处速度/加速度/力矩是常数，整行置零排除在障碍外。
    """
    base, valid = _fused_seed(seed_bounds, reference_speed, state, feasible, numerical, uniform)
    batch = state.shape[0]
    size = tiles * _RECORDS_PER_TILE
    kind, item, first = _records(meta, offsets)
    joint = kind == _JOINT_LIMITS
    positive = kind == _POSITIVE_CONTROL
    count = points * dof
    item_joint = torch.where(joint, item, 0)
    point = item_joint // dof
    j_index = item_joint % dof
    n = basis[0][point][None]  # (1, N, 4)
    np_ = basis[1][point][None]
    npp = basis[2][point][None]
    q1 = path[1].reshape(batch, count)[:, item_joint][..., None]
    q2 = path[2].reshape(batch, count)[:, item_joint][..., None]
    q3 = path[3].reshape(batch, count)[:, item_joint][..., None]
    dynamic_a = torque[:, 0].reshape(batch, count)[:, item_joint][..., None]
    dynamic_b = torque[:, 1].reshape(batch, count)[:, item_joint][..., None]
    gravity = torque[:, 2].reshape(batch, count)[:, item_joint]
    lo_j, up_j = lower[j_index], upper[j_index]
    tau_scale = fmax(fmax(lo_j.abs(), up_j.abs()), _f32(1e-12, lower))[None]
    upper_bound = (up_j[None] - gravity) / tau_scale
    lower_bound = (gravity - lo_j[None]) / tau_scale
    scale = base[:, None, None]
    v2 = (vlim * vlim)[j_index][None, :, None]
    a0 = scale * (((q1 * q1) * n) / v2)
    a1 = scale * (fma(q2, n, (0.5 * q1) * np_) / alim[j_index][None, :, None])
    a2 = scale * (fma(0.5 * dynamic_a, np_, dynamic_b * n) / tau_scale[..., None])
    a3 = scale * (fma(0.5 * q1, npp, fma(q3, n, (1.5 * q2) * np_)) / jlim[j_index][None, :, None])

    active = joint[None] & valid[:, None]  # (B, N)
    fixed_point = active & (point == 0)[None] & (reference_speed[:, 1] != 0.0)[:, None]
    one_hot = -(torch.arange(4, device=meta.device)[None] == (item - first)[:, None]).to(
        rows.dtype
    )  # (N, 4)
    zero = torch.zeros_like(a0)
    rows_out = []
    for family, a in enumerate((a0, a1, a2, a3)):
        value = torch.where(active[..., None], a, zero)
        if family < 3:
            value = torch.where(fixed_point[..., None], zero, value)
        if family == 0:
            value = torch.where(positive[None, :, None], one_hot[None], value)
        rows_out.append(value)
    ones = torch.ones(batch, size, dtype=rows.dtype, device=rows.device)
    ub = torch.where(active & ~fixed_point, upper_bound, ones)
    ub = torch.where(positive[None], 0.0, ub)
    lb = torch.where(active & ~fixed_point, lower_bound, ones)
    writable = (kind != _DURATION)[None, :]
    for family in range(4):
        _write(rows[family], writable[..., None], rows_out[family])
    _write(bounds[0], writable, ub)
    _write(bounds[1], writable, lb)


def _plane_masks(joint: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """7 个约束面的记录掩码 ``(7, 1, N)``：第 0 面覆盖关节与正控制记录，其余只覆盖关节记录。"""
    return torch.stack([joint | positive] + [joint] * (_CONSTRAINTS_PER_RECORD - 1))[:, None]


def _family_masks(joint: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
    """4 个 family 的记录掩码 ``(4, 1, N)``：family 0 含正控制记录。"""
    return torch.stack([joint | positive, joint, joint, joint])[:, None]


def _stack_rows(rows: torch.Tensor, jacobian: torch.Tensor) -> torch.Tensor:
    """每个 family 的系数行 ``(4, B, N, 4)``：加加速度行用非线性 Jacobian。"""
    return torch.cat([rows[:3], jacobian[None]], dim=0)


def _fused_dual(
    row_state: torch.Tensor,
    initialize: bool,
    accepted: torch.Tensor,
    dual_step: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """``fused_dual``（7 个面一起）：首轮取 1e-4，之后若上一步被接受就沿对偶方向走一步并下限 1e-12。

    Returns:
        更新后的对偶 ``(7, B, N)``。
    """
    dual = row_state[_ROW_DUAL]
    if initialize:
        dual = torch.full_like(dual, 1e-4)
    else:
        stepped = fmax(
            fma(dual_step[None, :, None], row_state[_ROW_DUAL_DIRECTION], dual),
            _f32(1e-12, dual),
        )
        dual = torch.where(accepted[None, :, None] != 0.0, stepped, dual)
    _write(row_state[_ROW_DUAL], mask, dual)
    return dual


def _kernel_assemble(
    grid,
    meta: torch.Tensor,
    offsets: torch.Tensor,
    basis: torch.Tensor,
    rows: torch.Tensor,
    bounds: torch.Tensor,
    state: torch.Tensor,
    row_state: torch.Tensor,
    jacobian: torch.Tensor,
    partials: torch.Tensor,
    points: int,
    duration_points: int,
    dof: int,
    batch_size: int,
    tiles: int,
    initialize: int,
) -> None:
    """``fused_assemble``：更新 slack/dual，装配每个 tile 的局部梯度与打包 Hessian。

    关节记录：速度行线性；加速度/力矩行线性且正负成对；加加速度行乘以
    ``sqrt(scale * x)`` 后非线性，其 Jacobian 存入 ``jacobian``，并补上二阶项。
    时长记录贡献目标 ``mean(rsqrt(x))`` 的梯度与 Hessian。``partials[..., 15]`` 累计
    非正或非有限的 slack 个数。

    4 个 family / 7 个约束面在首维堆叠一次算完（无 Python 循环）；每个元素的乘加顺序
    与逐 family 版本相同，结果逐位一致。
    """
    batch = state.shape[0]
    size = meta.shape[0]
    kind, item, first = _records(meta, offsets)
    joint = kind == _JOINT_LIMITS
    positive = kind == _POSITIVE_CONTROL
    duration = kind == _DURATION
    y4 = _gather4(state, _StateOffset.CONTROLS, first)
    scale = state[:, _StateOffset.SPEED_SCALE][:, None]
    accepted = state[:, _StateOffset.ACCEPTED]
    dual_step = state[:, _StateOffset.DUAL_STEP]
    tiny = _f32(1e-12, state)
    zero = torch.zeros((), dtype=state.dtype, device=state.device)
    point = torch.where(joint, item // dof, 0)
    n4 = basis[0][point][None]  # (1, N, 4)
    x = scale * _dot4(n4, y4)
    root = torch.sqrt(x)  # (B, N)
    plane_mask = _plane_masks(joint, positive)  # (7, 1, N)
    family_mask = _family_masks(joint, positive)  # (4, 1, N)

    value = _dot4(rows, y4[None])  # (4, B, N)
    cross = (0.5 * scale) / root
    jac3 = fma(root[..., None], rows[3], (cross * value[3])[..., None] * n4)
    _write(jacobian, family_mask[1, ..., None], jac3)
    jac = _stack_rows(rows, jac3)  # (4, B, N, 4)
    v = torch.cat([value[:3], (root * value[3])[None]], dim=0)

    # 7 个约束面的 slack：第 0 面 ``(1 或 0) - v0``，其余 ``ub - v`` / ``lb + v`` 成对。
    ub = torch.stack([torch.ones_like(v[0]), bounds[0], torch.ones_like(v[0])])  # (3, B, N)
    lb = torch.stack([torch.ones_like(v[0]), bounds[1], torch.ones_like(v[0])])
    slack = torch.cat(
        [
            (torch.where(positive, 0.0, 1.0)[None] - v[0])[None],
            torch.stack([ub - v[1:], lb + v[1:]], dim=1).reshape(6, batch, size),
        ],
        dim=0,
    )  # (7, B, N)
    dual = _fused_dual(row_state, bool(initialize), accepted, dual_step, plane_mask)
    _write(row_state[_ROW_SLACK], plane_mask, slack)
    fine = (slack > 0.0) & torch.isfinite(slack)
    invalid = ~torch.stack([fine[0], fine[1] & fine[2], fine[3] & fine[4], fine[5] & fine[6]])
    weight = dual / fmax(slack, tiny)  # (7, B, N)
    c = _Constants.get(state.device)
    weight = torch.cat([weight[:1], _pick(weight, c.pair_pos) + _pick(weight, c.pair_neg)], dim=0)
    hessian = _outer(jac, weight)  # (4, B, N, 10)

    # family 3 的二阶项。
    second = (((-0.25 * scale) * scale) * value[3]) / (x * root)
    diff = dual[5] - dual[6]
    a4, n4i = rows[3], n4
    a_i, a_j = _pick(a4, c.lower_i, -1), _pick(a4, c.lower_j, -1)
    n_i, n_j = _pick(n4i, c.lower_i, -1), _pick(n4i, c.lower_j, -1)
    inner = fma(a_i, n_j, n_i * a_j)
    bracket = fma(cross[..., None], inner, (second[..., None] * n_i) * n_j)
    hessian3 = fma(diff[..., None], bracket, hessian[3])
    hessian = torch.cat([hessian[:3], hessian3[None]], dim=0)
    hessian = torch.where(family_mask[..., None], hessian, zero)
    invalid = torch.where(family_mask, invalid.to(state.dtype), zero)

    # 时长记录（family 0）：目标函数 mean(rsqrt(x)) 的梯度与 Hessian。
    d4 = basis[0][torch.where(duration, item, 0)][None]
    z = fmax(_dot4(d4, y4), _f32(1e-20, state))
    root_z = torch.rsqrt(z)
    w = _f32(1.0, state) / float(duration_points)
    g = ((-0.5 * w) * root_z) / z
    h = (-1.5 * g) / z
    duration_mask = duration[None, :, None]
    gradient0 = torch.where(duration_mask, g[..., None] * d4, zero)
    hessian0 = torch.where(duration_mask, _outer(d4.expand(batch, -1, -1), h), hessian[0])
    gradient = torch.cat([gradient0[None], torch.zeros_like(hessian[1:, ..., :4])], dim=0)
    hessian = torch.cat([hessian0[None], hessian[1:]], dim=0)
    values = torch.cat(
        [gradient, hessian, torch.zeros_like(invalid[..., None]), invalid[..., None]], dim=-1
    )  # (4, B, N, 16)
    partials.copy_(_per_thread_sums(values.permute(1, 2, 0, 3), tiles))


def _span_ranges(
    starts: torch.Tensor, row: torch.Tensor, column: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[starts[max(0, row-3)], starts[min(column, 28) + 1])``：覆盖 ``row``/``column`` 的 tile 范围。"""
    starts = starts.long()
    begin = starts[(row - 3).clamp(min=0)]
    end = starts[column.clamp(max=_CONTROLS - _BAND) + 1]
    return begin, end


def _lane_strided_gather(
    partials: torch.Tensor,
    offsets: torch.Tensor,
    begin: torch.Tensor,
    end: torch.Tensor,
    entry: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """模拟 ``for (tile = begin + lane; tile < end; tile += 32) value += partials[tile][entry]``。

    ``entry(tile_offsets)`` 给出每个 tile 上要读的 ``partials`` 列（已按 tile 首控制平移）。
    返回每个 slot 的 warp 求和 ``(B, slots)``。
    """
    tiles = partials.shape[1]
    span = torch.arange(tiles, device=partials.device)
    tile = begin[:, None] + span[None]  # (slots, tiles)
    inside = tile < end[:, None]
    tile = tile.clamp(max=tiles - 1)
    column = entry(offsets.long()[tile])
    column = torch.where(inside, column, 0).clamp(0, _PARTIALS_PER_TILE - 1)
    flat = tile.reshape(-1) * _PARTIALS_PER_TILE + column.reshape(-1)
    picked = partials.reshape(partials.shape[0], -1)[:, flat].reshape(-1, *tile.shape)
    picked = torch.where(inside[None], picked, 0.0)
    return _warp_sum(_strided(picked, _WARP, torch.add, 0.0))


def _kernel_factor_reduce(
    grid,
    partials: torch.Tensor,
    offsets: torch.Tensor,
    starts: torch.Tensor,
    state: torch.Tensor,
    tiles: int,
) -> None:
    """``fused_factor_reduce``：把各 tile 的打包 Hessian/梯度归约成带状矩阵与梯度向量。

    ``F_FACTOR + row*4 + k`` 收 ``H[row, row-k]``（``k = 0..3``），``F_GRADIENT + row`` 收梯度；
    另一个 block 统计无效 slack 数并写 ``F_ITERATION_VALID``。
    """
    device = state.device
    invalid = _block_sum(_strided(partials[:, :, _ASSEMBLY_INVALID], _THREADS, torch.add, 0.0))
    state[:, _StateOffset.ITERATION_VALID] = (invalid == 0.0).to(state.dtype)

    slot = torch.arange(_CONTROLS * _BAND, device=device)
    row = slot // _BAND
    column = row - slot % _BAND
    begin, end = _span_ranges(starts, row, column.clamp(min=0))
    end = torch.where(column >= 0, end, begin)
    band = _lane_strided_gather(
        partials,
        offsets,
        begin,
        end,
        lambda o: (
            _ASSEMBLY_HESSIAN
            + (row[:, None] - o) * (row[:, None] - o + 1) // 2
            + (column[:, None] - o)
        ),
    )
    state[:, _StateOffset.FACTOR : _StateOffset.FACTOR + _CONTROLS * _BAND] = band

    grow = torch.arange(_CONTROLS, device=device)
    begin, end = _span_ranges(starts, grow, grow)
    gradient = _lane_strided_gather(
        partials, offsets, begin, end, lambda o: _ASSEMBLY_GRADIENT + (grow[:, None] - o)
    )
    state[:, _StateOffset.GRADIENT : _StateOffset.GRADIENT + _CONTROLS] = gradient


def _band_to_dense(band: torch.Tensor) -> torch.Tensor:
    """``band (B, 32, 4)``（``band[:, i, k] = M[i, i-k]``）展成对称稠密 ``(B, 32, 32)``。

    稠密元素 ``(i, j)`` 取打平带里 ``max(i,j)*4 + |i-j|`` 处的值，带外元素按掩码清零；
    下标常量见 :class:`_Constants`。
    """
    c = _Constants.get(band.device)
    dense = _pick(band.reshape(band.shape[0], -1), c.to_dense.clamp(min=0), 1) * c.dense_mask
    return dense.reshape(-1, _CONTROLS, _CONTROLS)


def _lower_band_to_dense(band: torch.Tensor) -> torch.Tensor:
    """``band (B, 32, 4)`` 只取下三角展成稠密 ``L (B, 32, 32)``（上三角为 0）。"""
    return torch.tril(_band_to_dense(band))


def _dense_to_band(dense: torch.Tensor) -> torch.Tensor:
    """稠密下三角 ``(B, 32, 32)`` 收回带 ``(B, 32, 4)``，``i < k`` 处填 0。"""
    c = _Constants.get(dense.device)
    band = _pick(dense.reshape(dense.shape[0], -1), c.to_band.clamp(min=0), 1) * c.band_mask
    return band.reshape(-1, _CONTROLS, _BAND)


def _solve_dense_cholesky(
    lower: torch.Tensor, diagonal_scale: torch.Tensor, rhs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``solve_banded_cholesky``：``x = S L^-T L^-1 S rhs``，用两次三角回代一次完成。

    不用 ``torch.cholesky_solve``：它在昇腾上是 CPU fallback
    （``aten::_cholesky_solve_helper``），NPUGraph 捕获区不接受主机往返，整条
    ``TrajectoryTimeOpt._timeopt`` 会因此捕获不了。``solve_triangular`` 两次与
    ``cholesky_solve`` 在 cpu 与 mps 上实测**逐位相同**（同 :func:`warp_ref.lm_step`
    里的同一处替换），所以这不是数值分支，也不按设备分叉。

    Returns:
        ``(solution (B, 32), ok (B,))``；``ok`` 要求解全部有限。
    """
    scaled_rhs = (rhs * diagonal_scale)[..., None]
    forward = torch.linalg.solve_triangular(lower, scaled_rhs, upper=False)
    solution = torch.linalg.solve_triangular(lower.transpose(-1, -2), forward, upper=True)[..., 0]
    solution = solution * diagonal_scale
    return solution, torch.isfinite(solution).all(dim=1)


def _publish_step(
    state: torch.Tensor,
    numerical: torch.Tensor,
    offset: int,
    solution: torch.Tensor,
    ok: torch.Tensor,
) -> None:
    """把一次解写到 ``offset`` 向量并更新迭代/数值有效标志。"""
    valid = state[:, _StateOffset.ITERATION_VALID] * ok.to(state.dtype)
    state[:, offset : offset + _CONTROLS] = torch.where(valid[:, None] != 0.0, solution, 0.0)
    state[:, _StateOffset.ITERATION_VALID] = valid
    state[:, _StateOffset.NUMERICAL_OK] = state[:, _StateOffset.NUMERICAL_OK] * valid
    numerical.copy_(state[:, _StateOffset.NUMERICAL_OK] != 0.0)


def _kernel_factor(grid, state: torch.Tensor, numerical: torch.Tensor) -> None:
    """``fused_factor``：消去固定控制后做 Cholesky 分解，并解预测步右端 ``-gradient``。

    上游 ``factor_banded_cholesky`` 对 ``S H S + 1e-6 I``（``S = diag(H)^-1/2``）按 32 个主元
    逐步做带状分解，再用倍增仿射扫描前代/回代；这里把带状系统（带宽 4）展成稠密
    ``(B, 32, 32)``，一次 ``torch.linalg.cholesky_ex`` + ``cholesky_solve`` 完成（batch 维并行，
    cpu/mps 原生支持），写回的 ``F_FACTOR`` 仍是 ``L`` 的 4 条带。固定控制（``F_FIXED_CONTROLS``
    之前的行列）先置成单位阵再分解，与上游一致。

    舍入：稠密 Cholesky 的消元顺序与带状逐步 + 倍增扫描不同，``L`` 与解只在 ulp 级别有别。
    在 golden/franka_v8b 的 factor/correct 用例上实测最大误差是容差的 0.06 倍（原带状实现
    0.03 倍），分解后的矩阵条件数 ~10–80，差异不被后续 kernel 放大，故采用稠密路径。
    非正定（``info != 0``）或非有限的分解让 ``ok`` 为假，上游用 ``fmax(diag, 1e-20)`` 继续算，
    这里对应的 ``F_FACTOR`` 内容不同，但该路径上解会被 ``_publish_step`` 清零、迭代标为无效，
    下一轮 ``factor_reduce`` 会重写整个带。

    昇腾 NPU 上优先分派给 :mod:`cannrobo.pypto.timeopt_factor`，未使用 PyPTO 时可通过
    :mod:`cannrobo.ascend_ac.banded_cholesky` 在设备上完成带状分解并返回非正定标志。
    两者均不可用时走稠密路径，``torch.linalg.cholesky_ex`` 会退回 CPU，阻塞 NPUGraph 捕获。
    ``cholesky_ex`` 的 ``info`` 没有可捕获的等价物（``linalg.cholesky`` 非正定时抛异常，
    而 ``cholesky_ex`` 对失败项返回的 ``L`` 是有限值，``isfinite`` 检测不出来），
    详见 ``docs/pypto-notes.md`` §15。
    """
    batch = state.shape[0]
    c = _Constants.get(state.device)
    fixed = state[:, _StateOffset.FIXED_CONTROLS][:, None, None]
    band = state[:, _StateOffset.FACTOR : _StateOffset.FACTOR + _CONTROLS * _BAND]
    band = band.reshape(batch, _CONTROLS, _BAND)
    band = torch.where(c.lane_minus_k[None] < fixed, c.identity_band, band)
    gradient = state[:, _StateOffset.GRADIENT : _StateOffset.GRADIENT + _CONTROLS]
    rhs = torch.where(c.lane[None] < fixed[:, :, 0], 0.0, -gradient)

    from cannrobo import ascend_ac

    if ascend_ac.should_dispatch(state):
        from cannrobo.ascend_ac.banded_cholesky import timeopt_banded_factor_solve

        lower_band, diagonal_scale, solution, ok = timeopt_banded_factor_solve(
            band, rhs, do_factor=True
        )
        state[:, _StateOffset.FACTOR : _StateOffset.FACTOR + _CONTROLS * _BAND] = lower_band.reshape(
            batch, -1
        )
        state[:, _StateOffset.DIAGONAL_SCALE : _StateOffset.DIAGONAL_SCALE + _CONTROLS] = (
            diagonal_scale
        )
        _publish_step(state, numerical, _StateOffset.PREDICTOR, solution, ok)
        return

    tiny = _f32(1e-20, state)
    diagonal_scale = torch.rsqrt(fmax(band[:, :, 0], tiny))  # (B, 32)
    scaled = (_band_to_dense(band) * diagonal_scale[:, :, None]) * diagonal_scale[:, None, :]
    scaled = scaled + c.eye_eps
    lower, info = torch.linalg.cholesky_ex(scaled)
    ok = (info == 0) & torch.isfinite(lower).all(dim=(1, 2))
    solution, solve_ok = _solve_dense_cholesky(lower, diagonal_scale, rhs)
    state[:, _StateOffset.FACTOR : _StateOffset.FACTOR + _CONTROLS * _BAND] = _dense_to_band(
        lower
    ).reshape(batch, -1)
    state[:, _StateOffset.DIAGONAL_SCALE : _StateOffset.DIAGONAL_SCALE + _CONTROLS] = diagonal_scale
    _publish_step(state, numerical, _StateOffset.PREDICTOR, solution, solve_ok & ok)


def _plane_directions(
    rows: torch.Tensor, jacobian: torch.Tensor, step: torch.Tensor
) -> torch.Tensor:
    """7 个约束面沿 ``step`` 的 slack 方向 ``ds (7, B, N)``：正面 ``-a·step``，负面取反。"""
    c = _Constants.get(step.device)
    ds_positive = -_dot4(_stack_rows(rows, jacobian), step[None])  # (4, B, N)
    return _pick(ds_positive, c.plane_family) * c.plane_sign


def _family_step_bounds(
    slack: torch.Tensor,
    ds: torch.Tensor,
    dual: torch.Tensor,
    dl: torch.Tensor,
    family_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """每个 family 的原始/对偶步长上界 ``(4, B, N)``：面上 ``fused_boundary`` 的 ``fmin``。

    与逐面版本一样从 ``inf`` 开始依次 ``fmin``（family 0 两次取同一面），``NaN`` 的处理
    与上游 ``fminf`` 一致；非活跃记录保持 ``inf``。
    """
    inf = float("inf")
    c = _Constants.get(slack.device)
    primal = _boundary(slack, ds)
    dual_bound = _boundary(dual, dl)
    start = torch.full_like(primal[:4], inf)
    ap = fmin(fmin(start, _pick(primal, c.family_pos)), _pick(primal, c.family_neg))
    ad = fmin(fmin(start, _pick(dual_bound, c.family_pos)), _pick(dual_bound, c.family_neg))
    return torch.where(family_mask, ap, inf), torch.where(family_mask, ad, inf)


def _tile_min(values: torch.Tensor, tiles: int) -> torch.Tensor:
    """``(4, B, N)`` 按线程 ``record*4 + family`` 排布后每 tile 取 ``fused_block_min``。"""
    batch = values.shape[1]
    return _block_min(values.permute(1, 2, 0).reshape(batch, tiles, _THREADS))


def _kernel_affine(
    grid,
    meta: torch.Tensor,
    offsets: torch.Tensor,
    rows: torch.Tensor,
    jacobian: torch.Tensor,
    state: torch.Tensor,
    row_state: torch.Tensor,
    partials: torch.Tensor,
    batch_size: int,
    tiles: int,
) -> None:
    """``fused_affine``：用预测步算仿射对偶方向、互补乘积、步长上界与校正右端的两部分。

    ``partials`` 布局：``[0:4]`` 仿射右端、``[4:8]`` 中心化右端、``[8]``/``[9]`` 原始/对偶
    步长上界（tile 内最小）、``[10:14]`` 四个互补矩 ``Σ s·λ, Σ ds·λ, Σ s·dλ, Σ ds·dλ``。
    7 个约束面堆叠在首维一次算完；每个 family 的两面按上游顺序（先正后负）累加。
    """
    kind, _, first = _records(meta, offsets)
    joint = kind == _JOINT_LIMITS
    positive = kind == _POSITIVE_CONTROL
    plane_mask = _plane_masks(joint, positive)
    family_mask = _family_masks(joint, positive)
    predictor = _gather4(state, _StateOffset.PREDICTOR, first)
    tiny = _f32(1e-12, state)
    zero = torch.zeros((), dtype=state.dtype, device=state.device)
    a4 = _stack_rows(rows, jacobian)  # (4, B, N, 4)
    ds = _plane_directions(rows, jacobian, predictor)  # (7, B, N)
    s = row_state[_ROW_SLACK]
    dual = row_state[_ROW_DUAL]
    safe = fmax(s, tiny)
    dl = fma(-(dual / safe), ds, -dual)
    product = ds * dl
    _write(row_state[_ROW_AFFINE_PRODUCT], plane_mask, product)
    ap, ad = _family_step_bounds(s, ds, dual, dl, family_mask)

    c = _Constants.get(state.device)
    left_term = (product * c.plane_sign) / safe  # 正面 product/safe，负面 -product/safe
    right_term = c.plane_sign / safe
    has_negative = c.has_negative
    pos, neg = c.family_pos, c.family_neg
    left = _pick(left_term, pos) + torch.where(has_negative, _pick(left_term, neg), zero)
    right = _pick(right_term, pos) + torch.where(has_negative, _pick(right_term, neg), zero)
    sp, sn = _pick(s, pos), _pick(s, neg)
    dp, dn = _pick(dual, pos), _pick(dual, neg)
    dsp, dsn = _pick(ds, pos), _pick(ds, neg)
    dlp, dln = _pick(dl, pos), _pick(dl, neg)
    zeros = torch.zeros_like(sp)
    m0 = fma(sp, dp, zeros)
    m1 = fma(dsp, dp, zeros)
    m2 = fma(sp, dlp, zeros)
    m3 = zeros + _pick(product, pos)
    m0 = torch.where(has_negative, fma(sn, dn, m0), m0)
    m1 = torch.where(has_negative, fma(dsn, dn, m1), m1)
    m2 = torch.where(has_negative, fma(sn, dln, m2), m2)
    m3 = torch.where(has_negative, m3 + _pick(product, neg), m3)
    values = torch.cat(
        [
            a4 * left[..., None],
            a4 * right[..., None],
            torch.zeros_like(a4[..., :2]),
            torch.stack([m0, m1, m2, m3], dim=-1),
            torch.zeros_like(a4[..., :2]),
        ],
        dim=-1,
    )  # (4, B, N, 16)
    values = torch.where(family_mask[..., None], values, zero)
    partials.copy_(_per_thread_sums(values.permute(1, 2, 0, 3), tiles))
    partials[:, :, _AFFINE_PRIMAL_BOUND] = _tile_min(ap, tiles)
    partials[:, :, _AFFINE_DUAL_BOUND] = _tile_min(ad, tiles)


def _kernel_correct_reduce(
    grid,
    partials: torch.Tensor,
    offsets: torch.Tensor,
    starts: torch.Tensor,
    terms: torch.Tensor,
    state: torch.Tensor,
    tiles: int,
    constraints: int,
) -> None:
    """``fused_correct_reduce``：归约校正右端的两部分，并由互补矩算对偶间隙与中心化参数。"""
    device = state.device
    # 两个右端（仿射 / 中心化）共用同一组 tile 范围：拼成 64 个 slot 一次 gather + 归约。
    row = torch.arange(_CONTROLS, device=device).repeat(2)
    # ``base`` 是 ``[_AFFINE_RHS] * 32 + [_AFFINE_CENTERING_RHS] * 32``，两个编译期常量。
    # 以前写成 ``torch.tensor([...], device=device).repeat_interleave(_CONTROLS)``——
    # **主机列表 → 设备张量会等整条命令队列排空**，代价随队列深度线性涨（mps 上量过：
    # 队列空 0.21 ms、深 800 时 2.0 ms、深 3200 时 7.0 ms）。这个 kernel 在求解器中段调用，
    # 队列正深，一次就是 5.6 ms，占 ``plan_pose_timeopt`` 墙钟的 27.6%。
    # 改成只用设备侧工厂加整数算术：同样的值、同样的 int64，但一次主机往返都没有。
    # ``torch.arange(..., device=...)`` 本身不等队列（量过，恒 ~14 µs）。
    half = torch.arange(2 * _CONTROLS, device=device) // _CONTROLS
    base = half * (_AFFINE_CENTERING_RHS - _AFFINE_RHS) + _AFFINE_RHS
    begin, end = _span_ranges(starts, row, row)
    gathered = _lane_strided_gather(
        partials, offsets, begin, end, lambda o: base[:, None] + (row[:, None] - o)
    )
    terms.copy_(gathered.reshape(-1, 2, _CONTROLS))
    # 步长上界两列、互补矩四列各堆成一维，一棵归约树算完（每列的折半顺序不变）。
    bound_columns = partials[:, :, _AFFINE_PRIMAL_BOUND : _AFFINE_DUAL_BOUND + 1].transpose(1, 2)
    bound = _block_min(_strided(bound_columns, _THREADS, fmin, float("inf")))  # (B, 2)
    ap, ad = bound[:, 0], bound[:, 1]
    moment_columns = partials[:, :, _AFFINE_MOMENTS : _AFFINE_MOMENTS + 4].transpose(1, 2)
    moments = _block_sum(_strided(moment_columns, _THREADS, torch.add, 0.0)).unbind(1)  # 4 x (B,)
    one = _f32(1.0, state)
    ap = fmin(ap, one)
    ad = fmin(ad, one)
    gap = moments[0] / float(constraints)
    gap_aff = fma(ap * ad, moments[3], fma(ad, moments[2], fma(ap, moments[1], moments[0])))
    gap_aff = gap_aff / float(constraints)
    ratio = fmin(fmax(gap_aff / fmax(gap, _f32(1e-30, state)), _f32(0.0, state)), one)
    state[:, _StateOffset.GAP] = gap
    state[:, _StateOffset.CENTERING] = ((ratio * ratio) * ratio) * gap


def _kernel_correct(
    grid, terms: torch.Tensor, state: torch.Tensor, numerical: torch.Tensor
) -> None:
    """``fused_correct``：组合校正右端并复用预测步的因子求校正方向。

    ``F_FACTOR`` 里的 4 条带展成稠密下三角 ``L`` 后一次 ``cholesky_solve``（见
    :func:`_kernel_factor` 关于舍入差异的说明）。
    """
    batch = state.shape[0]
    lane = torch.arange(_CONTROLS, device=state.device)
    band = state[:, _StateOffset.FACTOR : _StateOffset.FACTOR + _CONTROLS * _BAND]
    gradient = state[:, _StateOffset.GRADIENT : _StateOffset.GRADIENT + _CONTROLS]
    centering = state[:, _StateOffset.CENTERING][:, None]
    rhs = fma(-centering, terms[:, 1], -gradient + terms[:, 0])
    rhs = torch.where(lane[None] < state[:, _StateOffset.FIXED_CONTROLS][:, None], 0.0, rhs)
    diagonal_scale = state[:, _StateOffset.DIAGONAL_SCALE : _StateOffset.DIAGONAL_SCALE + _CONTROLS]

    from cannrobo import ascend_ac

    if ascend_ac.should_dispatch(state):
        from cannrobo.ascend_ac.banded_cholesky import timeopt_banded_factor_solve

        _, _, solution, ok = timeopt_banded_factor_solve(
            band.reshape(batch, _CONTROLS, _BAND),
            rhs,
            diagonal_scale=diagonal_scale,
            do_factor=False,
        )
        _publish_step(state, numerical, _StateOffset.CORRECTOR, solution, ok)
        return

    lower = _lower_band_to_dense(band.reshape(batch, _CONTROLS, _BAND))
    solution, ok = _solve_dense_cholesky(lower, diagonal_scale, rhs)
    _publish_step(state, numerical, _StateOffset.CORRECTOR, solution, ok)


def _kernel_bounds(
    grid,
    meta: torch.Tensor,
    offsets: torch.Tensor,
    rows: torch.Tensor,
    jacobian: torch.Tensor,
    state: torch.Tensor,
    row_state: torch.Tensor,
    step_bounds: torch.Tensor,
    batch_size: int,
    tiles: int,
) -> None:
    """``fused_bounds``：沿校正方向算最终对偶方向与每 tile 的原始/对偶步长上界。

    7 个约束面堆叠在首维一次算完。
    """
    kind, _, first = _records(meta, offsets)
    joint = kind == _JOINT_LIMITS
    positive = kind == _POSITIVE_CONTROL
    plane_mask = _plane_masks(joint, positive)
    family_mask = _family_masks(joint, positive)
    corrector = _gather4(state, _StateOffset.CORRECTOR, first)
    centering = state[:, _StateOffset.CENTERING][None, :, None]
    tiny = _f32(1e-12, state)
    ds = _plane_directions(rows, jacobian, corrector)  # (7, B, N)
    s = row_state[_ROW_SLACK]
    dual = row_state[_ROW_DUAL]
    correction = row_state[_ROW_AFFINE_PRODUCT] - centering
    dl = -dual - fma(dual, ds, correction) / fmax(s, tiny)
    _write(row_state[_ROW_DUAL_DIRECTION], plane_mask, dl)
    ap, ad = _family_step_bounds(s, ds, dual, dl, family_mask)
    step_bounds[:, :, 0] = _tile_min(ap, tiles)
    step_bounds[:, :, 1] = _tile_min(ad, tiles)


def _kernel_search_bounds(grid, step_bounds: torch.Tensor, state: torch.Tensor, tiles: int) -> None:
    """``fused_search_bounds``：跨 tile 取最小步长上界，乘 0.995 并封顶 1。"""
    inf = float("inf")
    shrink = _f32(0.995, state)
    one = _f32(1.0, state)
    ap = _block_min(_strided(step_bounds[:, :, 0], _THREADS, fmin, inf))
    ad = _block_min(_strided(step_bounds[:, :, 1], _THREADS, fmin, inf))
    state[:, _StateOffset.PRIMAL_STEP] = fmin(shrink * ap, one)
    state[:, _StateOffset.DUAL_STEP] = fmin(shrink * ad, one)


def _kernel_search(
    grid,
    meta: torch.Tensor,
    offsets: torch.Tensor,
    basis: torch.Tensor,
    rows: torch.Tensor,
    bounds: torch.Tensor,
    state: torch.Tensor,
    masks: torch.Tensor,
    points: int,
    dof: int,
    batch_size: int,
    tiles: int,
) -> None:
    """``fused_search<Candidates>``：对 8 个折半步长候选检查全部采样约束，按组写拒绝位掩码。

    候选 ``c`` 的控制是 ``controls + (primal_step / 2^c) * corrector``（上游显式用
    ``__fadd_rn``/``__fmul_rn`` 禁止收缩，这里就是普通乘加）。迭代无效时整组位全置 1。
    ``masks (B, tiles * groups)``，每个 tile 的 ``groups`` 个条目各覆盖 ``8 / groups`` 个候选。
    4 个 family × 8 个候选在一个 ``(4, B, N, 8)`` 张量上一次判定：每个 family 的可行条件写成
    ``value < 上界 且 -value < 下界``（速度/正控制行下界取 ``inf``，等价于只查上界）。
    """
    batch = state.shape[0]
    device = state.device
    groups = masks.shape[1] // tiles
    per_group = _LINE_SEARCH_STEPS // groups
    kind, item, first = _records(meta, offsets)
    joint = kind == _JOINT_LIMITS
    positive = kind == _POSITIVE_CONTROL
    family_mask = _family_masks(joint, positive)[..., None]  # (4, 1, N, 1)
    controls = _gather4(state, _StateOffset.CONTROLS, first)[:, :, None, :]
    corrector = _gather4(state, _StateOffset.CORRECTOR, first)[:, :, None, :]
    halves = torch.pow(2.0, torch.arange(_LINE_SEARCH_STEPS, device=device, dtype=state.dtype))
    steps = (state[:, _StateOffset.PRIMAL_STEP][:, None] / halves[None])[:, None, :, None]
    candidates = controls + steps * corrector  # (B, N, 8, 4)
    scale = state[:, _StateOffset.SPEED_SCALE][:, None, None]
    n4 = basis[0][torch.where(joint, item // dof, 0)][None, :, None, :]
    roots = torch.sqrt(scale * _dot4(n4, candidates))  # (B, N, 8)
    value = _dot4(rows[:, :, :, None, :], candidates[None])  # (4, B, N, 8)
    value = torch.cat([value[:3], (value[3] * roots)[None]], dim=0)
    one = torch.ones_like(bounds[0])
    upper = torch.stack([torch.where(positive, 0.0, 1.0)[None].expand_as(one), one, bounds[0], one])
    lower = torch.stack([torch.full_like(one, float("inf")), one, bounds[1], one])
    valid = torch.isfinite(value) & (value < upper[..., None]) & (-value < lower[..., None])
    rejected = family_mask & ~valid  # (4, B, N, 8)
    per_tile = rejected.permute(1, 2, 0, 3).reshape(batch, tiles, _THREADS, _LINE_SEARCH_STEPS)
    per_tile = per_tile.any(dim=2)
    iteration_valid = (state[:, _StateOffset.ITERATION_VALID] != 0.0)[:, None, None]
    bits = torch.where(iteration_valid, per_tile, True).to(torch.int32)
    step_idx = torch.arange(_LINE_SEARCH_STEPS, device=device, dtype=torch.int32)
    weights = (torch.ones_like(step_idx) << step_idx)[None, None]
    grouped = (bits * weights).reshape(batch, tiles, groups, per_group).sum(dim=-1)
    masks.copy_(grouped.reshape(batch, tiles * groups).to(masks.dtype))


def _kernel_accept(
    grid,
    masks: torch.Tensor,
    basis: torch.Tensor,
    point_first: torch.Tensor,
    state: torch.Tensor,
    output: torch.Tensor,
    mask_count: int,
    duration_points: int,
) -> None:
    """``fused_accept``：取第一个全程可行的候选步长更新控制，算时长并保留最优控制。

    ``output = best_controls * speed_scale`` 是物理平方速度的样条系数。
    """
    batch = state.shape[0]
    device = state.device
    indices = torch.arange(_LINE_SEARCH_STEPS, device=device, dtype=masks.dtype)
    # 移位的两个操作数先显式对齐形状再算：昇腾的 aclnnRightShift 不做广播，输出形状按
    # 第一个输入推断，(B, mask_count, 1) >> (1, 1, 8) 会报 out 形状不符。
    shifted, shift = torch.broadcast_tensors(masks[:, :, None], indices[None, None])
    rejected = ((shifted.contiguous() >> shift.contiguous()) & 1).ne(0).any(dim=1)  # (B, 8)
    accepted = torch.where(~rejected, indices.long(), _LINE_SEARCH_STEPS).amin(dim=1)
    found = accepted < _LINE_SEARCH_STEPS
    state[:, _StateOffset.ACCEPTED] = found.to(state.dtype)
    halves = (torch.ones_like(accepted) << accepted.clamp(max=_LINE_SEARCH_STEPS - 1)).to(
        state.dtype
    )
    step = (state[:, _StateOffset.PRIMAL_STEP] / halves)[:, None]
    controls = state[:, _StateOffset.CONTROLS : _StateOffset.CONTROLS + _CONTROLS]
    corrector = state[:, _StateOffset.CORRECTOR : _StateOffset.CORRECTOR + _CONTROLS]
    controls.copy_(torch.where(found[:, None], controls + step * corrector, controls))

    weight = _f32(1.0, state) / float(duration_points)
    c4 = _gather4(state, _StateOffset.CONTROLS, point_first.long()[:duration_points])
    inverse_speed = torch.rsqrt(
        fmax(_dot4(basis[0][None, :duration_points], c4), _f32(1e-20, state))
    )
    chunks = _pad_last(inverse_speed, _THREADS, 0.0).reshape(batch, -1, _THREADS)
    value = torch.zeros((batch, _THREADS), dtype=state.dtype, device=device)
    for chunk in range(chunks.shape[1]):
        value = fma(weight, chunks[:, chunk], value)
    cost = _block_sum(value)
    improved = (state[:, _StateOffset.ITERATION_VALID] != 0.0) & (
        cost < state[:, _StateOffset.BEST_COST]
    )
    best = state[:, _StateOffset.BEST_CONTROLS : _StateOffset.BEST_CONTROLS + _CONTROLS]
    best.copy_(torch.where(improved[:, None], controls, best))
    output.copy_(best * state[:, _StateOffset.SPEED_SCALE][:, None])
    state[:, _StateOffset.BEST_COST] = torch.where(improved, cost, state[:, _StateOffset.BEST_COST])


# ---------------------------------------------------------------------------
# 输出（timeopt_io_kernel.cuh）
# ---------------------------------------------------------------------------


def _kernel_output(
    grid,
    timing: torch.Tensor,
    basis: torch.Tensor,
    first: torch.Tensor,
    path: torch.Tensor,
    torque: torch.Tensor,
    vlim: torch.Tensor,
    alim: torch.Tensor,
    jlim: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    time_basis: torch.Tensor,
    time_first: torch.Tensor,
    time_weights: torch.Tensor,
    partial_bounds: torch.Tensor,
    dt: torch.Tensor,
    output: torch.Tensor,
    output_torque: torch.Tensor,
    points: int,
    dof: int,
    batch_size: int,
    intervals: int,
    tiles: int,
) -> None:
    """``fused_output``：按最终时间律重建关节状态与力矩，算每段时长与采样缩放区间。

    链式法则：``qdot = q' sqrt(x)``、``qddot = q'' x + q' x'/2``、
    ``jerk = sqrt(x) (q''' x + 1.5 q'' x' + 0.5 q' x'')``；``tau = g + A x'/2 + B x``。
    ``dt[b, i]`` 是第 i 个均匀区间上 ``rsqrt(x)`` 的 6 点 Gauss-Legendre 积分除以区间数。
    """
    batch = timing.shape[0]
    c4 = _gather4(timing, 0, first.long())  # (B, points, 4)
    x = _dot4(basis[0][None], c4)[..., None]
    xp = _dot4(basis[1][None], c4)[..., None]
    xpp = _dot4(basis[2][None], c4)[..., None]
    root = torch.sqrt(fmax(x, _f32(0.0, x)))
    q1, q2, q3 = path[1], path[2], path[3]
    velocity = q1 * root
    acceleration = fma(q2, x, (0.5 * q1) * xp)
    jerk = root * fma(0.5 * q1, xpp, fma(q3, x, (1.5 * q2) * xp))
    dynamic = fma(0.5 * torque[:, 0], xp, torque[:, 1] * x)
    g = torque[:, 2]
    v, a, j = velocity.abs(), acceleration.abs(), jerk.abs()
    valid = (
        (x > 0.0)
        & torch.isfinite(x)
        & torch.isfinite(v)
        & torch.isfinite(a)
        & torch.isfinite(j)
        & torch.isfinite(dynamic)
        & torch.isfinite(g)
    )
    hi, lo, valid = _scale_bounds(v, a, j, dynamic, g, vlim, alim, jlim, lower, upper, valid)
    count = intervals + 1
    output[0].copy_(path[0][:, :count])
    output[1].copy_(velocity[:, :count])
    output[2].copy_(acceleration[:, :count])
    output[3].copy_(jerk[:, :count])
    output_torque.copy_((dynamic + g)[:, :count])
    _tile_bounds(hi, lo, valid, tiles, partial_bounds)

    nodes = time_weights.shape[0]
    tc = _gather4(timing, 0, time_first.long())  # (B, intervals * nodes, 4)
    inverse_speed = torch.rsqrt(fmax(_dot4(time_basis[None], tc), _f32(1e-20, timing)))
    inverse_speed = inverse_speed.reshape(batch, intervals, nodes)
    value = torch.zeros((batch, intervals), dtype=timing.dtype, device=timing.device)
    for k in range(nodes):
        value = fma(time_weights[k], inverse_speed[:, :, k], value)
    dt.copy_(value / float(intervals))


def _kernel_finish(
    grid,
    bounds: torch.Tensor,
    initialized: torch.Tensor,
    uniform: torch.Tensor,
    numerical: torch.Tensor,
    input_valid: torch.Tensor,
    stationary: torch.Tensor,
    output_uniform: torch.Tensor,
    output_numerical: torch.Tensor,
    success: torch.Tensor,
    status: torch.Tensor,
    timing: torch.Tensor,
    dt: torch.Tensor,
    output_timing: torch.Tensor,
    output: torch.Tensor,
    torque: torch.Tensor,
    time: torch.Tensor,
    intervals: int,
    dof: int,
    batch_size: int,
    tiles: int,
) -> None:
    """``fused_finish``：判定成功状态，失败的输出置 NaN，并把 ``dt`` 前缀积分成累计时间。

    状态码：0 成功、1 种子不可行、2 采样校验失败、3 输入非有限。累计时间按 CUDA 的
    "warp 内 Hillis-Steele 扫描 + warp 间前缀 + 块间进位" 顺序相加，以复现相同舍入。
    """
    batch = timing.shape[0]
    hi, lo, valid = _reduce_bounds(bounds)
    one = _f32(1.0, hi)
    slack = _f32(2e-5, hi)
    valid &= (
        (hi > 0.0)
        & (hi >= lo)
        & (hi >= one - slack)
        & (lo <= one + slack)
        & initialized
        & input_valid
    )
    success.copy_(valid)
    status.copy_(
        torch.where(~input_valid, 3, torch.where(~initialized, 1, torch.where(valid, 0, 2))).to(
            status.dtype
        )
    )
    output_uniform.copy_(
        torch.where(stationary, 0.0, torch.where(initialized, uniform, float("inf")))
    )
    output_numerical.copy_(numerical & initialized & input_valid)

    output_timing.copy_(timing)
    nan = float("nan")
    failed = ~valid
    output.copy_(torch.where(failed[None, :, None, None], nan, output))
    torque.copy_(torch.where(failed[:, None, None], nan, torque))
    time[:, 0] = torch.where(valid, 0.0, nan)

    chunks = _pad_last(dt, _THREADS, 0.0).reshape(batch, -1, _WARPS, _WARP)
    carry = torch.zeros((batch,), dtype=dt.dtype, device=dt.device)
    scanned = []
    for chunk in range(chunks.shape[1]):
        value = chunks[:, chunk]  # (B, warps, lanes)
        offset = 1
        while offset < _WARP:
            shifted = torch.cat([torch.zeros_like(value[..., :offset]), value[..., :-offset]], -1)
            value = value + shifted
            offset *= 2
        warp_sums = value[..., -1]  # (B, warps)
        prefix = []
        running = carry
        for warp in range(_WARPS):
            prefix.append(running)
            running = running + warp_sums[:, warp]
        value = value + torch.stack(prefix, dim=1)[..., None]
        carry = value[:, -1, -1]
        scanned.append(value.reshape(batch, -1))
    cumulative = torch.cat(scanned, dim=1)[:, :intervals]
    time[:, 1:] = torch.where(
        failed[:, None], nan, torch.where(stationary[:, None], 0.0, cumulative)
    )


# ---------------------------------------------------------------------------
# 派发
# ---------------------------------------------------------------------------

#: kernel 名 -> 纯 torch 实现，名字与上游 ``_launch(name, ...)`` 的 ``name`` 一致。
_KERNELS: dict[str, Callable[..., None]] = {
    "inputs_and_path": _kernel_inputs_and_path,
    "coefficients_and_seed_bounds": _kernel_coefficients_and_seed_bounds,
    "prepare": _kernel_prepare,
    "assemble": _kernel_assemble,
    "factor_reduce": _kernel_factor_reduce,
    "factor": _kernel_factor,
    "affine": _kernel_affine,
    "correct_reduce": _kernel_correct_reduce,
    "correct": _kernel_correct,
    "bounds": _kernel_bounds,
    "search_bounds": _kernel_search_bounds,
    "search": _kernel_search,
    "accept": _kernel_accept,
    "output": _kernel_output,
    "finish": _kernel_finish,
}


#: npu 上是否把已 kernel 化的求解器 kernel 分派给 PyPTO-Pro（测试 / 基准里用来做 A/B）。
#: 环境变量 ``CANNROBO_PYPTO=0`` 也能整体关掉（由 ``pypto.should_dispatch`` 负责）。
USE_PYPTO = True

#: 仅关闭求解器的整步融合，保留 Metal dot4、fma 与采样，用于同进程 A/B。
USE_METAL_SOLVER = True

#: 最近一次 :func:`launch` 走的路径：``"metal"`` / ``"pypto"`` / ``"torch"``。
LAST_PATH = "torch"


def _use_pypto(name: str, arguments: tuple) -> bool:
    """这次 ``launch`` 是否该走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。

    判定条件：该 kernel 已经 kernel 化、第一个张量参数在 npu 上、框架可用且没被关掉。
    与 ``geometry`` / ``kinematics`` 一致——**失败直接抛错，不静默回退**，所以这里只判断
    "要不要走"，不判断"能不能走"。
    """
    global LAST_PATH
    LAST_PATH = "torch"
    if not USE_PYPTO:
        return False
    from cannrobo import pypto
    from cannrobo.pypto import timeopt as pypto_timeopt

    if name not in pypto_timeopt.kernel_names():
        return False
    first = next((a for a in arguments if isinstance(a, torch.Tensor)), None)
    if first is None or not pypto.should_dispatch(first):
        return False
    LAST_PATH = "pypto"
    return True


def launch(name: str, grid: int | tuple[int, int] | list[int], *arguments: object) -> None:
    """按 kernel 名选择 Metal、PyPTO 或 torch 实现，原地写入传入的张量。

    Args:
        name: 上游 ``_launch`` 的 kernel 名（不含 ``fused_`` 前缀与模板参数）。
        grid: 上游的 launch grid，这里不需要——所有尺寸都从张量形状与尾部 int 参数得到。
        *arguments: 与上游 ``_launch`` 完全相同的位置参数（张量与 int）。

    Raises:
        KeyError: 未知的 kernel 名。
    """
    kernel = _KERNELS.get(name)
    if kernel is None:
        raise KeyError(f"timeopt_solver 没有名为 {name!r} 的 kernel，可用：{sorted(_KERNELS)}")
    global LAST_PATH
    if (
        USE_METAL_SOLVER
        and name in metal_solver.KERNELS
        and metal_timeopt.should_dispatch(arguments[0])
    ):
        metal_solver.launch(name, *arguments)
        LAST_PATH = "metal"
        return
    if _use_pypto(name, arguments):
        from cannrobo.pypto import timeopt as pypto_timeopt

        pypto_timeopt.launch(name, *arguments)
        return
    kernel(grid, *arguments)


#: golden 回放按 ``timeopt_solver._launch.<kernel>`` 解析到这里（录制时已去掉 self）。
_launch = launch


# ---------------------------------------------------------------------------
# host 侧编排：复制自上游 CudaTimeOptSolver
# ---------------------------------------------------------------------------

_RECORDS_PER_TILE_HOST = 64
_CONSTRAINTS_PER_RECORD_HOST = 7  # Squared velocity and signed acceleration, torque, jerk.
_PARTIALS_PER_TILE_HOST = 16
_LINE_SEARCH_STEPS_HOST = 8


class TimeOptSolver:
    """固定预算的预测/校正原对偶求解器，每轮一次带状分解；host 侧编排与上游一致。

    除 ``_launch`` 外，所有方法逐字复制自上游
    ``curobo._src.trajectory.timeopt.timeopt_solver.CudaTimeOptSolver``（commit 8991ec1）。
    不继承的原因：上游模块顶层 ``from cuda.core import LaunchConfig``，没有 ``cuda-python``
    的环境根本导入不了那个模块。``compat.patch_timeopt_solver`` 在非 CUDA 目标上把上游的
    ``CudaTimeOptSolver`` 符号换成本类。
    """

    _search_candidates = 2

    def __init__(self, evaluation: TimeOptProblem) -> None:
        """每个采样点/关节分配一条记录，成对的限制共用导数。"""
        from cannrobo._src.util.logging import log_and_raise

        self.evaluation = evaluation
        self.device = evaluation.path.device
        self.batch = evaluation.batch_size
        self.controls = evaluation.basis.count
        self.points, self.dof = evaluation.path.shape[-2:]
        if self.controls != 32:
            log_and_raise("Trajectory timeopt requires 32 timing controls")
        basis = evaluation.basis
        first = np.clip(
            np.searchsorted(basis.breaks_cpu, evaluation.grid_cpu, side="right") - 1,
            0,
            self.controls - 4,
        )
        columns = first[:, None] + np.arange(4)
        local_basis = np.stack(
            [
                np.take_along_axis(basis.spline(evaluation.grid_cpu, nu=k), columns, 1)
                for k in range(3)
            ]
        )
        self.basis = basis.tensor(local_basis)
        self.point_first = torch.as_tensor(first, device=self.device, dtype=torch.int32)
        # Duration uses the uniform prefix of the constraint basis and support.
        # Knot guard points only constrain. No second basis or weight table is needed.
        duration_points = evaluation.num_intervals + 1
        # Four lanes evaluate velocity, acceleration, torque and jerk for each record.
        count = self.points * self.dof
        # Record kinds match TimeOptRecord: joint limits, positive control,
        # duration samples, and padding. Each tile has one common support span.
        types = np.r_[
            np.zeros(count, dtype=np.int32), np.full(self.controls, 1), np.full(duration_points, 2)
        ]
        items = np.r_[np.arange(count), np.arange(self.controls), np.arange(duration_points)]
        support = np.r_[
            np.repeat(first, self.dof),
            np.minimum(np.arange(self.controls), self.controls - 4),
            first[:duration_points],
        ]
        metadata, offsets, starts = [], [], [0]
        for span in range(self.controls - 3):
            ids = np.flatnonzero(support == span)
            padded = (
                (len(ids) + _RECORDS_PER_TILE_HOST - 1) // _RECORDS_PER_TILE_HOST
            ) * _RECORDS_PER_TILE_HOST
            tile = np.zeros((padded, 2), dtype=np.int32)
            tile[:, 0] = 3
            tile[: len(ids), 0], tile[: len(ids), 1] = types[ids], items[ids]
            metadata.append(tile)
            offsets.extend([span] * (padded // _RECORDS_PER_TILE_HOST))
            starts.append(len(offsets))
        self.tiles = len(offsets)
        self.meta = torch.as_tensor(np.concatenate(metadata), device=self.device)
        self.offsets = torch.as_tensor(offsets, device=self.device, dtype=torch.int32)
        self.starts = torch.as_tensor(starts, device=self.device, dtype=torch.int32)
        self.constraint_count = _CONSTRAINTS_PER_RECORD_HOST * count + self.controls
        shape = (self.batch, self.tiles * _RECORDS_PER_TILE_HOST)
        # Rows: [family, batch, record, local control]. Bounds hold the positive
        # and negative torque limits; the other families use unit bounds.
        self.rows = evaluation.path.new_empty((4, *shape, 4))
        self.bounds = evaluation.path.new_empty((2, *shape))
        # Only the nonlinear jerk derivative changes during optimization.
        self.jacobian = evaluation.path.new_empty((*shape, 4))
        # Slack, dual, affine complementarity product, final dual direction.
        self.row_state = evaluation.path.new_empty((4, _CONSTRAINTS_PER_RECORD_HOST, *shape))
        # Assembly and affine correction reuse this buffer with separate layouts
        # documented by AssemblyPartial and AffinePartial in the CUDA header.
        self.partials = evaluation.path.new_empty((self.batch, self.tiles, _PARTIALS_PER_TILE_HOST))
        self.corrector_terms = evaluation.path.new_empty((self.batch, 2, self.controls))
        self.step_bounds = evaluation.path.new_empty((self.batch, self.tiles, 2))
        self.candidate_masks = torch.empty(
            (self.batch, self.tiles * (_LINE_SEARCH_STEPS_HOST // self._search_candidates)),
            device=self.device,
            dtype=torch.int32,
        )
        self.state = evaluation.path.new_empty((self.batch, _StateOffset.SIZE))
        self.output = evaluation.path.new_empty((self.batch, self.controls))
        self.feasible = torch.empty(self.batch, device=self.device, dtype=torch.bool)
        self.numerical_ok = torch.empty_like(self.feasible)
        self.uniform_duration = evaluation.path.new_empty((self.batch,))
        self.seed_tiles = (count + 255) // 256
        # Prepared seed bounds survive output validation and repeated solves.
        self.seed_bounds = evaluation.path.new_empty((self.batch, self.seed_tiles, 3))
        self.output_bounds = torch.empty_like(self.seed_bounds)
        # float2 per lane: supplied squared speed and whether start derivatives fix it.
        self.reference_speed = evaluation.path.new_zeros((self.batch, 2))

    def prepare_output(
        self, time_basis: torch.Tensor, weights: torch.Tensor, intervals: int
    ) -> None:
        """为均匀输出网格缓存局部求积支撑与收尾缓冲。"""
        nodes, _ = np.polynomial.legendre.leggauss(6)
        points = (np.arange(intervals)[:, None] + 0.5 * (nodes + 1)) / intervals
        first = np.clip(
            (points.ravel() * (self.controls - 3)).astype(np.int32), 0, self.controls - 4
        )
        indices = torch.as_tensor(
            first[:, None] + np.arange(4), device=self.device, dtype=torch.int64
        )
        self.time_basis = time_basis.gather(1, indices).contiguous()
        self.time_first = torch.as_tensor(first, device=self.device)
        self.time_weights = weights
        self.intervals = intervals
        self.dt = self.output.new_empty((self.batch, intervals))

    def prepare_path(
        self,
        controls: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        velocity: torch.Tensor,
        acceleration: torch.Tensor,
        jerk: torch.Tensor,
        knot_dt: torch.Tensor,
        saved_controls: torch.Tensor,
        saved_start: torch.Tensor,
        saved_goal: torch.Tensor,
        valid: torch.Tensor,
        stationary: torch.Tensor,
        segments: torch.Tensor,
        local: torch.Tensor,
        q: torch.Tensor,
        qd: torch.Tensor,
        qdd: torch.Tensor,
        start_offset: int,
    ) -> None:
        """采样路径并保留输入，同时检查几何是否有限、是否静止。"""
        self._launch(
            "inputs_and_path",
            (self.seed_tiles, self.batch),
            controls,
            start,
            goal,
            velocity,
            acceleration,
            jerk,
            knot_dt,
            self.reference_speed,
            saved_controls,
            saved_start,
            saved_goal,
            valid,
            stationary,
            segments,
            local,
            self.evaluation.path,
            q,
            qd,
            qdd,
            controls.shape[1],
            self.dof,
            self.points,
            self.batch,
            start_offset,
        )

    def prepare_coefficients(
        self, torque: torch.Tensor, enable_inverse_dynamics: bool = True
    ) -> None:
        """从逆动力学状态 ``[B,3,G,D]`` 提取 A/B/C 与种子区间。"""
        ev = self.evaluation
        self._launch(
            "coefficients_and_seed_bounds",
            (self.seed_tiles, self.batch),
            ev.path,
            torque,
            ev.torque_coefficients,
            *ev.limits,
            self.seed_bounds,
            self.points,
            self.dof,
            self.batch,
            self.seed_tiles,
            int(enable_inverse_dynamics),
        )

    def finish(
        self,
        timing: torch.Tensor,
        initialized: torch.Tensor,
        uniform: torch.Tensor,
        numerical: torch.Tensor,
        input_valid: torch.Tensor,
        stationary: torch.Tensor,
        output_timing: torch.Tensor,
        output_uniform: torch.Tensor,
        output_numerical: torch.Tensor,
        output_success: torch.Tensor,
        output_status: torch.Tensor,
        output_joints: torch.Tensor,
        output_torque: torch.Tensor,
        output_times: torch.Tensor,
    ) -> None:
        """重建状态、校验采样缩放区间、在均匀网格上积分时间。"""
        ev = self.evaluation
        self._launch(
            "output",
            (self.seed_tiles, self.batch),
            timing,
            self.basis,
            self.point_first,
            ev.path,
            ev.torque_coefficients,
            *ev.limits,
            self.time_basis,
            self.time_first,
            self.time_weights,
            self.output_bounds,
            self.dt,
            output_joints,
            output_torque,
            self.points,
            self.dof,
            self.batch,
            self.intervals,
            self.seed_tiles,
        )
        self._launch(
            "finish",
            self.batch,
            self.output_bounds,
            initialized,
            uniform,
            numerical,
            input_valid,
            stationary,
            output_uniform,
            output_numerical,
            output_success,
            output_status,
            timing,
            self.dt,
            output_timing,
            output_joints,
            output_torque,
            output_times,
            self.intervals,
            self.dof,
            self.batch,
            self.seed_tiles,
        )

    def _launch(self, name: str, grid: int | tuple[int, int], *arguments: object) -> None:
        """派发到纯 torch 实现（替代上游的 NVRTC 启动）。"""
        launch(name, grid, *arguments)

    def _initialize(self) -> None:
        """初始化参考或计算得到的均匀时间律与局部约束行。"""
        ev = self.evaluation
        self._launch(
            "prepare",
            (self.tiles, self.batch),
            self.meta,
            self.offsets,
            self.basis,
            ev.path,
            ev.torque_coefficients,
            *ev.limits,
            self.seed_bounds,
            self.reference_speed,
            self.state,
            self.feasible,
            self.numerical_ok,
            self.uniform_duration,
            self.rows,
            self.bounds,
            self.points,
            self.dof,
            self.batch,
            self.tiles,
            self.seed_tiles,
        )

    def _predict(self, initialize: bool) -> None:
        """装配系统、分解下带、求解预测步右端。"""
        self._launch(
            "assemble",
            (self.tiles, self.batch),
            self.meta,
            self.offsets,
            self.basis,
            self.rows,
            self.bounds,
            self.state,
            self.row_state,
            self.jacobian,
            self.partials,
            self.points,
            self.evaluation.num_intervals + 1,
            self.dof,
            self.batch,
            self.tiles,
            int(initialize),
        )
        self._launch(
            "factor_reduce",
            (5 * self.controls // 8 + 1, self.batch),
            self.partials,
            self.offsets,
            self.starts,
            self.state,
            self.tiles,
        )
        self._launch("factor", self.batch, self.state, self.numerical_ok)

    def _correct(self) -> None:
        """构造中心化校正并用预测步的因子求解。"""
        self._launch(
            "affine",
            (self.tiles, self.batch),
            self.meta,
            self.offsets,
            self.rows,
            self.jacobian,
            self.state,
            self.row_state,
            self.partials,
            self.batch,
            self.tiles,
        )
        self._launch(
            "correct_reduce",
            (self.controls // 8 + 1, self.batch),
            self.partials,
            self.offsets,
            self.starts,
            self.corrector_terms,
            self.state,
            self.tiles,
            self.constraint_count,
        )
        self._launch("correct", self.batch, self.corrector_terms, self.state, self.numerical_ok)

    def _search_and_accept(self) -> None:
        """检查全部 8 个步长并保留最优的可行时间律控制。"""
        self._launch(
            "bounds",
            (self.tiles, self.batch),
            self.meta,
            self.offsets,
            self.rows,
            self.jacobian,
            self.state,
            self.row_state,
            self.step_bounds,
            self.batch,
            self.tiles,
        )
        self._launch("search_bounds", self.batch, self.step_bounds, self.state, self.tiles)
        self._launch(
            "search",
            (self.candidate_masks.shape[1], self.batch),
            self.meta,
            self.offsets,
            self.basis,
            self.rows,
            self.bounds,
            self.state,
            self.candidate_masks,
            self.points,
            self.dof,
            self.batch,
            self.tiles,
        )
        self._launch(
            "accept",
            self.batch,
            self.candidate_masks,
            self.basis,
            self.point_first,
            self.state,
            self.output,
            self.candidate_masks.shape[1],
            self.evaluation.num_intervals + 1,
        )

    def solve(self, iterations: int) -> tuple[torch.Tensor, ...]:
        """返回时间律控制、种子可行性、均匀时长与数值状态。

        改变路径或动力学数据后先调 ``prepare_coefficients``。恰好执行 ``iterations`` 轮更新。
        """
        self._initialize()
        for iteration in range(iterations):
            self._predict(initialize=iteration == 0)
            self._correct()
            self._search_and_accept()
        return self.output, self.feasible, self.uniform_duration, self.numerical_ok


__all__ = ["TimeOptSolver", "launch"]
