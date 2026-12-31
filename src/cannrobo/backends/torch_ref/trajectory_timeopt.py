# SPDX-License-Identifier: Apache-2.0
"""时间最优重定时（timeopt）的路径采样与完整样条插值。

签名与上游 ``curobo._src.curobolib.backends.cuda_core_backend.trajectory_timeopt`` 一致：
:func:`sample`、:func:`interpolate_spline`、:func:`_spline_tables`。上游这个模块不走
``backends`` 的 lazy proxy，而是被 ``motion/motion_trajectory_timeopt.py`` 与
``trajectory/trajectory_spline.py`` 直接 import，所以由 :func:`cannrobo.backends.install`
通过 ``sys.modules`` 注入（见那里的 ``DIRECT_IMPORT_MODULES``）。

对应的 CUDA 源码在 ``kernels/trajectory/timeopt/`` 下：

- ``timeopt_path_kernel.cuh`` ``sample_with_progress_kernel``：:func:`sample`。
- ``trajectory_spline_kernel.cuh`` ``interpolate_spline_kernel``：:func:`interpolate_spline`。
- ``timeopt_path_helpers.cuh``：三者共用的 ``timing_state`` / ``progress_at_time`` /
  ``sample_joint``。

参数化摘要：

- 空间路径是均匀三次 B 样条（``BSplineBasisPolynomial<3>``），归一化进度 ``s ∈ [0,1]``
  映射到 ``coordinate = s * spans``，``segment = min(int(coordinate), spans - 1)``，
  局部参数 ``local = coordinate - segment``，节点间隔 ``knot_dt = 1 / spans``。
- 时间律是 clamped 三次样条表示的平方速度 ``x(s) = (ds/dt)^2``，系数 ``timing [B,32]``，
  静态多项式表 ``polynomial [29,4,32]``（``CubicTimingBasis``：第 ``span`` 个区间上
  ``x = a0 l^3 + a1 l^2 + a2 l + a3``，``a_p = Σ_k polynomial[span,p,span+k] * timing[span+k]``，
  ``l = s - span/29``）。
- ``time [B,G]`` 是均匀进度节点上的累计秒数；给定物理时刻 ``t`` 反解进度 ``s``：先二分找
  所在 cell，线性初值，再做 5 步带 6 点 Gauss-Legendre 求积（``nodes``/``weights``）的
  安全 Newton；``t <= 0`` 取 0，``t >= duration`` 取 1。
- 链式法则：``q' = q_s * sqrt(x)``，``q'' = q_ss * x + q_s * x_s / 2``，
  ``q''' = sqrt(x) * (q_sss * x + 1.5 q_ss * x_s + 0.5 q_s * x_ss)``。

分派：mps 上 :func:`sample` 与 :func:`interpolate_spline` 各走一个 Metal kernel
（:mod:`cannrobo.metal.timeopt`，上游 kernel 的直译，每次调用一次派发，失败不回退；
``CANNROBO_METAL_TIMEOPT=0`` 可关）；npu 上 :func:`sample` 走
:mod:`cannrobo.pypto.timeopt_sample` 的 PyPTO-Pro kernel（同样一次启动、失败不回退，
实测 63–107×，见 ``docs/pypto-notes.md`` §12；:data:`USE_PYPTO` 或
``CANNROBO_PYPTO=0`` 可关）。:func:`interpolate_spline` 在 npu 上还是 torch 路径
（单条轨迹的冷路径，调用频率低）。cpu 与关掉分派时走本模块的 torch 实现。

torch 实现对 ``batch x 采样点`` 向量化：Newton 保留 5 步 Python 循环，每步把 6 个求积点与
当前点堆成一维一次求 ``timing_state``；四组基函数点积堆成一维，只在支撑宽度 4 上走累加链。
所有运算保持 fp32。nvcc 会把 ``a * b + c`` 收缩成 fma，这里只在对齐必须的链上用
:func:`fma`（cpu 上是 ``_bspline.fma`` 的 Dekker 模拟，一次约 26 个派发）。
逐条链换成不收缩的乘加、在 4 个 golden 用例上量出的最大误差/容差比（全部 fma 时 0.73）：

- 最终状态的时间律系数累加 ``a[p] += polynomial * timing``：不用 fma 升到 11.8，**必须**。
- 样条基函数点积（位置/速度/加速度/加加速度，后三者再除以 ``knot_dt`` 的幂放大）：
  不用 fma 升到 3.8，**必须**。
- 最终状态的 Horner 求值 ``x / x_s / x_ss``：不用 fma 比值不变，但逐位不同的元素数变多
  （4204 → 4294），保留（只在出口算一次）。
- Newton 残差 ``t_cell + (s - left) * elapsed - target``：golden 上分辨不出，但它是近乎抵消的
  差，保留 fma（每步一次）。
- Newton 内部的系数累加、Horner、求积点位置、求积和：换成普通乘加后输出逐位不变
  （迭代自校正），**不用 fma**。Metal kernel 里 fma 是一条指令，仍全部按 nvcc 的收缩写。
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

import torch

from cannrobo.backends.torch_ref._bspline import fma as _dekker_fma
from cannrobo.metal import timeopt as metal_timeopt

if TYPE_CHECKING:
    from cannrobo._src.trajectory.trajectory_spline import SplineTrajectory

#: 时间律样条的系数个数与 Newton 求积点数，与上游 ``_spline_tables`` 以及
#: ``timeopt_common.cuh`` 的 ``TIMEOPT_CONTROLS`` 一致。
TIMING_CONTROLS = 32
QUADRATURE_NODES = 6

#: 上游 ``progress_at_time`` 里对平方速度与 cell 时长的下限。
_EPS = 1e-20

#: 安全 Newton 的迭代次数（``timeopt_path_helpers.cuh``）。
_NEWTON_ITERATIONS = 5

#: ``_polynomial_window`` 的缓存：``id(polynomial) -> (polynomial, window)``。
_WINDOW_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

#: npu 上是否把 :func:`sample` 分派给 PyPTO-Pro kernel（测试 / 基准里用来做 A/B）。
#: 环境变量 ``CANNROBO_PYPTO=0`` 也能整体关掉（由 ``pypto.should_dispatch`` 负责）。
USE_PYPTO = True

#: 最近一次 :func:`sample` 走的路径：``"metal"`` / ``"pypto"`` / ``"torch"``。
LAST_PATH = "torch"


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且未被关闭时走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。"""
    global LAST_PATH
    from cannrobo import pypto

    use = USE_PYPTO and pypto.should_dispatch(tensor)
    LAST_PATH = "pypto" if use else "torch"
    return use


def fma(
    a: torch.Tensor | float, b: torch.Tensor | float, c: torch.Tensor
) -> torch.Tensor:
    """``fma(a, b, c)``：mps 上走逐元素 Metal kernel（硬件 fma，一次启动），其余设备走 Dekker 模拟。

    Dekker 模拟（:func:`cannrobo.backends.torch_ref._bspline.fma`）一次约 26 个算子，是 timeopt
    求解器（``timeopt_solver.py``，也用这个函数）各 kernel 派发数的主要来源；Metal 版在 mps 上
    实测 ~19 µs 对 ~70-95 µs，且与 nvcc 的收缩逐位相同。``CANNROBO_METAL_TIMEOPT=0`` 时
    mps 也退回 Dekker 模拟。
    """
    if metal_timeopt.should_dispatch(c):
        return metal_timeopt.fma(a, b, c)
    return _dekker_fma(a, b, c)


def _mul_add(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """不收缩的 ``a * b + c``（两次舍入），用在 golden 判定为不需要 fma 的链上。"""
    return a * b + c


def fmin(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``torch.fmin``：昇腾上换成等价的可捕获写法。

    ``torch.fmin`` / ``torch.fmax`` 在昇腾上**没有 NPU 实现**，torch_npu 用主机往返顶上，
    于是 NPUGraph 捕获区直接拒绝（``copy_between_host_and_device ... 107030``），
    ``TrajectoryTimeOpt._timeopt`` 整条捕获不了——而这两个函数在重定时这条路上有 43 处。
    见 ``docs/pypto-notes.md`` §14.4。

    替代写法 ``where(isnan(a), b, where(isnan(b), a, minimum(a, b)))`` 与 ``torch.fmin``
    在 ``nan`` / ``±inf`` / ``±0`` / 常规值的 **121 种组合上逐位相同**（cpu 与 mps 都验过，
    按 int32 位型比较，所以 ``±0`` 和 ``NaN`` 的区分也算在内）。``torch.minimum`` 会传播
    NaN、``fmin`` 取非 NaN 的那个，两层 ``where`` 正是补上这个差别。

    **所以这不是数值分支，只是实现选择**：别的设备仍走原生 ``torch.fmin``（1 次派发），
    昇腾走 5 次派发的等价式——它替掉的是一次主机往返，eager 下也不亏，开 graph 后派发数
    根本不计入。
    """
    if a.device.type == "npu":
        return torch.where(a.isnan(), b, torch.where(b.isnan(), a, torch.minimum(a, b)))
    return torch.fmin(a, b)


def fmax(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``torch.fmax``：昇腾上换成等价的可捕获写法。理由与验证同 :func:`fmin`。"""
    if a.device.type == "npu":
        return torch.where(a.isnan(), b, torch.where(b.isnan(), a, torch.maximum(a, b)))
    return torch.fmax(a, b)


#: ``(值的 hex, dtype, device) -> 0 维常量张量``。见 :func:`_f32`。
_F32_CACHE: dict[tuple[str, torch.dtype, torch.device], torch.Tensor] = {}


def _f32(value: float, like: torch.Tensor) -> torch.Tensor:
    """把 python 标量先舍入成 ``like.dtype`` 的 0 维张量，避免以 double 参与运算。

    **按 (值, dtype, device) 缓存**，不是每次都建：``torch.tensor(标量, device=非 cpu)``
    是一次主机→设备拷贝，而昇腾的 NPUGraph 捕获区不允许主机往返——``TrajectoryTimeOpt``
    的 ``_timeopt`` 就因为这一行捕获不了（见 ``docs/pypto-notes.md``）。调用点的取值是固定的
    一小组（``0.0`` / :data:`_EPS` / ``1.0`` / ``nan`` / 插值步长），所以缓存不会无界增长。

    key 用 ``float.hex()`` 而不是浮点本身：``float("nan") != float("nan")``，拿 nan 当 key
    会每次 miss，nan 那一路就照旧每次拷贝。返回共享张量，调用方不得就地修改。
    """
    key = (float(value).hex(), like.dtype, like.device)
    cached = _F32_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(float(value), dtype=like.dtype, device=like.device)
        _F32_CACHE[key] = cached
    return cached


def _polynomial_window(polynomial: torch.Tensor) -> torch.Tensor:
    """把 ``polynomial (spans_t, 4, count)`` 取成每个区间的局部窗口 ``(spans_t, 4, 4)``。

    ``window[span, p, k] = polynomial[span, p, span + k]``。表是按设备缓存的静态张量，
    窗口按 ``id`` 缓存（同时持有原表的引用，避免 ``id`` 复用）。
    """
    cached = _WINDOW_CACHE.get(id(polynomial))
    if cached is not None and cached[0] is polynomial:
        return cached[1]
    spans_t, _, count = polynomial.shape
    support = polynomial.shape[1]
    column = torch.arange(spans_t, device=polynomial.device)[:, None, None] + torch.arange(
        support, device=polynomial.device
    )
    window = torch.gather(polynomial, 2, column.expand(spans_t, polynomial.shape[1], support))
    window = window.contiguous()
    if len(_WINDOW_CACHE) > 8:
        _WINDOW_CACHE.clear()
    _WINDOW_CACHE[id(polynomial)] = (polynomial, window)
    del count
    return window


def _timing_state(
    polynomial: torch.Tensor, timing: torch.Tensor, s: torch.Tensor, derivatives: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``timing_state``：在进度 ``s`` 处求平方速度 ``x`` 及其一、二阶导。

    Args:
        polynomial: 静态多项式表 ``(spans_t, 4, count)``。
        timing: 时间律系数 ``(B, count)``。
        s: 进度 ``(B, N)``。
        derivatives: 为 False 时只算 ``x``（Newton 内部用），返回的后两项无意义。

    Returns:
        ``(x, x_s, x_ss)``，各 ``(B, N)``。
    """
    spans_t, powers, count = polynomial.shape
    batch, samples = s.shape
    span = (s * float(spans_t)).long().clamp(0, spans_t - 1)
    local = s - span.to(s.dtype) / float(spans_t)

    # a[p] = Σ_k polynomial[span, p, span + k] * timing[b, span + k]，k 从 0 到 3 顺序累加。
    # 多项式表按 (span, p, k) 预先取成 (spans_t, 4, 4) 的局部窗口，每点一次行索引。
    window = _polynomial_window(polynomial)
    support = window.shape[2]
    coeff = window[span.reshape(-1)].reshape(batch, samples, powers, support)
    column = span[:, :, None] + torch.arange(support, device=s.device)  # (B,N,4)
    weight = torch.gather(timing[:, None, :].expand(batch, samples, count), 2, column)  # (B,N,4)
    # derivatives=False 只在 Newton 内部用：迭代自校正，不需要 fma（见模块 docstring）。
    accumulate = fma if derivatives else _mul_add
    a = accumulate(coeff[..., 0], weight[..., 0, None], torch.zeros_like(coeff[..., 0]))
    for k in range(1, support):
        a = accumulate(coeff[..., k], weight[..., k, None], a)
    a0, a1, a2, a3 = a.unbind(-1)

    if not derivatives:
        x = ((a0 * local + a1) * local + a2) * local + a3
        return x, x, x
    x = fma(fma(fma(a0, local, a1), local, a2), local, a3)
    x_s = fma(fma(3.0 * a0, local, 2.0 * a1), local, a2)
    x_ss = fma(6.0 * a0, local, 2.0 * a1)
    return x, x_s, x_ss


def _progress_at_time(
    polynomial: torch.Tensor,
    timing: torch.Tensor,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    time: torch.Tensor,
    requested: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """``progress_at_time``：把物理时刻反解成进度，并返回该进度处的 ``(x, x_s, x_ss)``。

    Args:
        polynomial: 静态多项式表 ``(spans_t, 4, count)``。
        timing: 时间律系数 ``(B, count)``。
        nodes: 求积点 ``(Q,)``，已映射到 ``[0,1]``。
        weights: 求积权重 ``(Q,)``，已乘 1/2。
        time: 均匀进度节点上的累计秒数 ``(B, G)``，``intervals = G - 1``。
        requested: 要求的时刻 ``(B, N)``；NaN 按上游 ``fmaxf`` 语义当作 0。

    Returns:
        ``(s, (x, x_s, x_ss))``，各 ``(B, N)``。
    """
    intervals = time.shape[1] - 1
    duration = time[:, -1:]  # (B,1)
    target = fmin(duration, fmax(_f32(0.0, requested), requested))

    # 上游的二分查找：最大的 lo 使 time[lo] <= target（time 单调不减时等价于 searchsorted）。
    lo = torch.searchsorted(time, target, right=True) - 1
    cell = lo.clamp(0, intervals - 1)
    left = cell.to(requested.dtype) / float(intervals)
    right = (cell + 1).to(requested.dtype) / float(intervals)
    t_cell = torch.gather(time, 1, cell)
    t_next = torch.gather(time, 1, cell + 1)
    width = fmax(t_next - t_cell, _f32(_EPS, requested))
    s = left + (right - left) * (target - t_cell) / width

    eps = _f32(_EPS, requested)
    batch, samples = requested.shape
    quadrature = nodes.shape[0]
    left_q = left[..., None]
    for _ in range(_NEWTON_ITERATIONS):
        # 6 个求积点与当前点 s 堆成最后一维，一次 timing_state 算完 (B, N, Q + 1)。
        offset = s - left
        points = torch.cat([offset[..., None] * nodes + left_q, s[..., None]], dim=-1)
        x_all, _, _ = _timing_state(
            polynomial, timing, points.reshape(batch, -1), derivatives=False
        )
        x_all = fmax(x_all.reshape(batch, samples, quadrature + 1), eps)
        # 求积和按 k 从小到大顺序累加（cumsum 即顺序部分和），不模拟 fma。
        elapsed = (torch.rsqrt(x_all[..., :quadrature]) * weights).cumsum(-1)[..., -1]
        # 收敛后 t_cell + (s - left) * elapsed 与 target 几乎抵消，这里必须按 nvcc 的 fma
        # 收缩只舍入一次，否则残差的符号/大小会差出半个 ulp，s 就会差 1 ulp。
        residual = fma(offset, elapsed, t_cell) - target
        s = fmax(left, fmin(right, s - residual * torch.sqrt(x_all[..., quadrature])))

    s = torch.where(target <= 0.0, 0.0, torch.where(target >= duration, 1.0, s))
    return s, _timing_state(polynomial, timing, s)


def _cubic_basis(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``BSplineBasisPolynomial<3>`` 的位置/速度/加速度/加加速度基函数，各 ``t.shape + (4,)``。"""
    t2 = t * t
    t3 = t2 * t
    one_t = 1.0 - t
    position = torch.stack(
        [
            one_t * one_t * one_t / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ],
        dim=-1,
    )
    velocity = torch.stack(
        [
            -3.0 * one_t * one_t / 6.0,
            (9.0 * t2 - 12.0 * t) / 6.0,
            (-9.0 * t2 + 6.0 * t + 3.0) / 6.0,
            3.0 * t2 / 6.0,
        ],
        dim=-1,
    )
    acceleration = torch.stack(
        [
            6.0 * one_t / 6.0,
            (18.0 * t - 12.0) / 6.0,
            (-18.0 * t + 6.0) / 6.0,
            6.0 * t / 6.0,
        ],
        dim=-1,
    )
    jerk = torch.stack(
        [torch.full_like(t, v) for v in (-1.0, 3.0, -3.0, 1.0)],
        dim=-1,
    )
    return position, velocity, acceleration, jerk


def _evaluate_cubic(
    support: torch.Tensor, local: torch.Tensor, spans: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``BSplineContext<3>`` 对局部支撑求位置与对进度的一、二、三阶导。

    Args:
        support: 局部 4 个控制点 ``(B, N, 4, D)``。
        local: 段内参数 ``(B, N)``。
        spans: 段数，``knot_dt = 1 / spans``。

    Returns:
        ``(p, v, a, j)``，各 ``(B, N, D)``。速度/加速度/加加速度用减去首控制点的窗口求值
        （上游 ``centered``），并分别除以 ``knot_dt`` 的 1/2/3 次幂。
    """
    centered = support - support[:, :, :1, :]
    knot_dt = _f32(1.0, local) / float(spans)
    knot_dt_2 = knot_dt * knot_dt
    knot_dt_3 = knot_dt * knot_dt * knot_dt
    bases = _cubic_basis(local)

    # 四组点积堆成 (B, N, 4 阶, 4 支撑, D) 一起走支撑维的累加链。
    window = torch.stack([support, centered, centered, centered], dim=2)
    basis = torch.stack(bases, dim=2)[..., None]  # (B,N,4 阶,4 支撑,1)
    acc = fma(window[:, :, :, 0], basis[:, :, :, 0], torch.zeros_like(window[:, :, :, 0]))
    for i in range(1, window.shape[3]):
        acc = fma(window[:, :, :, i], basis[:, :, :, i], acc)
    return (
        acc[:, :, 0],
        acc[:, :, 1] / knot_dt,
        acc[:, :, 2] / knot_dt_2,
        acc[:, :, 3] / knot_dt_3,
    )


def _chain_rule(
    derivatives: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    x: torch.Tensor,
    x_s: torch.Tensor,
    x_ss: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """把对进度的导数换成对物理时间的导数，``x = (ds/dt)^2``。"""
    p, v, a, j = derivatives
    speed = torch.sqrt(fmax(_f32(0.0, x), x))[..., None]
    x = x[..., None]
    x_s = x_s[..., None]
    x_ss = x_ss[..., None]
    return (
        p,
        v * speed,
        a * x + 0.5 * v * x_s,
        speed * (j * x + 1.5 * a * x_s + 0.5 * v * x_ss),
    )


def _segment(coordinate: torch.Tensor, spans: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``segment = min(int(coordinate), spans - 1)`` 与段内参数 ``coordinate - segment``。"""
    segment = coordinate.long().clamp(max=spans - 1)
    return segment, coordinate - segment.to(coordinate.dtype)


def sample(
    controls: torch.Tensor,
    start: torch.Tensor,
    goal: torch.Tensor,
    timing: torch.Tensor,
    polynomial: torch.Tensor,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    time: torch.Tensor,
    requested: torch.Tensor,
    success: torch.Tensor,
    stationary: torch.Tensor,
    output: torch.Tensor,
    progress: torch.Tensor,
    start_offset: int,
) -> None:
    """``sample_with_progress_kernel``：在要求的时刻采样关节状态并给出参考进度。

    Args:
        controls: 优化器持有的空间控制点 ``(B, knots, D)``。
        start: 起点侧四个边界控制点 ``(B, 4, D)``。
        goal: 终点控制点 ``(B, D)``，在窗口末端重复。
        timing: 时间律系数 ``(B, 32)``。
        polynomial: 静态多项式表 ``(29, 4, 32)``。
        nodes: 求积点 ``(6,)``。
        weights: 求积权重 ``(6,)``。
        time: 累计秒数 ``(B, G)``。
        requested: 要求的时刻 ``(B, N)``。
        success: 每条轨迹是否求解成功 ``(B,)`` bool；失败的整条写 NaN。
        stationary: 每条轨迹是否静止 ``(B,)`` bool；静止的导数写 0。
        output: 原地写入的关节状态 ``(4, B, N, D)``：位置/速度/加速度/加加速度。
        progress: 原地写入的参考进度 ``(B, N)``，取值 ``[0, 1]``。
        start_offset: 0 表示参考时间律模式（支撑窗口含全部 4 个起点边界控制点），
            1 表示静态种子模式（跳过第一个边界控制点）。

    完整的支撑窗口索引 ``ci = segment + start_offset + k``：``ci < 4`` 取 ``start``，
    ``ci >= knots + 3`` 取 ``goal``，否则取 ``controls[ci - 4]``。``requested`` 落在
    ``[0, duration]`` 之外或轨迹静止时，位置取端点、导数写 0。
    """
    if metal_timeopt.should_dispatch(controls):
        metal_timeopt.launch_sample(
            controls,
            start,
            goal,
            timing,
            polynomial,
            nodes,
            weights,
            time,
            requested,
            success,
            stationary,
            output,
            progress,
            start_offset,
        )
        return
    if _use_pypto(controls):
        from cannrobo.pypto import timeopt_sample

        timeopt_sample.launch(
            controls,
            start,
            goal,
            timing,
            polynomial,
            nodes,
            weights,
            time,
            requested,
            success,
            stationary,
            output,
            progress,
            start_offset,
        )
        return
    batch, knots, dof = controls.shape
    samples = requested.shape[1]
    spans = knots + 3 - start_offset
    device = controls.device

    s, (x, x_s, x_ss) = _progress_at_time(polynomial, timing, nodes, weights, time, requested)
    coordinate = s * float(spans)
    progress.copy_(
        fmin(
            _f32(1.0, coordinate),
            fmax(
                _f32(0.0, coordinate), (coordinate + float(start_offset) - 1.0) / float(knots + 2)
            ),
        )
    )
    segment, local = _segment(coordinate, spans)

    support_width = start.shape[1]
    ci = segment[:, :, None] + start_offset + torch.arange(support_width, device=device)  # (B,N,4)
    from_start = ci < support_width
    from_goal = ci >= knots + 3

    def gather_points(points: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        count = points.shape[1]
        flat = index.clamp(0, count - 1).reshape(batch, -1)
        picked = torch.gather(points, 1, flat[:, :, None].expand(batch, flat.shape[1], dof))
        return picked.reshape(batch, samples, support_width, dof)

    support = gather_points(controls, ci - support_width)
    support = torch.where(from_start[..., None], gather_points(start, ci), support)
    support = torch.where(from_goal[..., None], goal[:, None, None, :], support)

    values = _chain_rule(_evaluate_cubic(support, local, spans), x, x_s, x_ss)

    duration = time[:, -1:]
    tail = (requested < 0.0) | (requested > duration) | stationary[:, None]
    invalid = (~success[:, None]) | ~torch.isfinite(requested)
    nan = _f32(float("nan"), output)
    for k, value in enumerate(values):
        if k > 0:
            value = torch.where(tail[..., None], 0.0, value)
        output[k].copy_(torch.where(invalid[..., None], nan, value))


@cache
def _spline_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """按设备缓存静态时间律多项式表与 Gauss-Legendre 求积表，与上游同源。

    直接复用上游的 ``CubicTimingBasis``（scipy 构造的 clamped 三次 B 样条），
    保证表内容与 CUDA 路径逐 bit 相同。
    """
    import numpy as np

    from cannrobo._src.trajectory.timeopt.timeopt_basis import CubicTimingBasis

    basis = CubicTimingBasis(TIMING_CONTROLS, device)
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE_NODES)
    return basis.polynomial, basis.tensor((nodes + 1) / 2), basis.tensor(weights / 2)


def interpolate_spline(trajectory: SplineTrajectory, samples: int, dt: float) -> torch.Tensor:
    """``interpolate_spline_kernel``：把一条完整样条按 ``dt`` 等间隔插值成 ``[4, 1, N, D]``。

    Args:
        trajectory: 完整轨迹，``control_points (1, C, D)``；``timing`` 是 ``UniformTiming``
            （有 ``knot_dt``）或 ``TimeOptTiming``（有 ``controls`` 与 ``time``）。
            这里按属性鸭子类型区分，不依赖上游类。
        samples: 采样点数 N，最后一个点固定落在 ``duration``。
        dt: 采样间隔（秒），按 fp32 参与运算。

    Returns:
        新分配的 ``(4, 1, N, D)`` fp32 张量。

    均匀时间律下 ``s = t / duration``、``x = 1 / duration^2``；时间最优时间律下走
    :func:`_progress_at_time`。``duration == 0`` 时 ``s = 0``、导数为 0。
    """
    points = trajectory.control_points
    timing = trajectory.timing
    count, dof = points.shape[1], points.shape[2]
    spans = count - 3
    retimed = not hasattr(timing, "knot_dt")
    polynomial, nodes, weights = _spline_tables(points.device)
    if metal_timeopt.should_dispatch(points):
        return metal_timeopt.launch_interpolate_spline(
            points,
            None if retimed else timing.knot_dt,
            timing.controls if retimed else None,
            timing.time if retimed else None,
            polynomial,
            nodes,
            weights,
            samples,
            dt,
        )
    output = points.new_empty((4, 1, samples, dof))

    if retimed:
        time = timing.time
        duration = time[:, -1:]
    else:
        duration = (timing.knot_dt[:1] * float(spans))[:, None]
    dt_f32 = _f32(dt, points)
    index = torch.arange(samples, device=points.device, dtype=points.dtype)[None, :]
    requested = fmin(duration, index * dt_f32)
    requested[:, -1:] = duration

    positive = duration > 0
    x = torch.where(positive, _f32(1.0, duration) / (duration * duration), 0.0).expand(1, samples)
    zero = torch.zeros_like(x)
    if retimed:
        s_opt, (x_opt, x_s, x_ss) = _progress_at_time(
            polynomial, timing.controls, nodes, weights, time, requested
        )
        zero_duration = duration == 0
        s = torch.where(zero_duration, 0.0, s_opt)
        x = torch.where(zero_duration, x, x_opt)
        x_s = torch.where(zero_duration, zero, x_s)
        x_ss = torch.where(zero_duration, zero, x_ss)
    else:
        s = torch.where(positive, requested / duration, 0.0)
        x_s = zero
        x_ss = zero

    coordinate = fmin(_f32(1.0, s), fmax(_f32(0.0, s), s)) * float(spans)
    segment, local = _segment(coordinate, spans)
    support_width = 4
    ci = (segment[:, :, None] + torch.arange(support_width, device=points.device)).reshape(1, -1)
    support = torch.gather(points, 1, ci[:, :, None].expand(1, ci.shape[1], dof))
    support = support.reshape(1, samples, support_width, dof)

    values = _chain_rule(_evaluate_cubic(support, local, spans), x, x_s, x_ss)
    for k, value in enumerate(values):
        output[k].copy_(value)
    return output
