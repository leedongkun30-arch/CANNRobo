# SPDX-License-Identifier: Apache-2.0
"""``trajectory_timeopt.interpolate_spline`` 的自洽验证。

这不是 golden 对齐：``interpolate_spline`` 的调用路径（``SplineTrajectory.interpolate``）
这轮没有录到 golden。这里验证的是从 ``trajectory_spline_kernel.cuh`` 源码能推出的性质：

1. 均匀时间律下，位置/速度/加速度/加加速度与 scipy 在 float64 里对同一组控制点求的
   cardinal 三次 B 样条及其导数一致（独立实现，不共享任何代码）。
2. 时间最优时间律下，与已经对齐 golden 的 :func:`sample` 一致：把完整控制点按上游
   ``_spline_trajectory`` 的拼法反拆成 ``start / controls / goal``，两个 kernel 共用
   ``progress_at_time`` 与链式法则，两种 ``start_offset`` 下结果都应逐点相同。
3. 常数平方速度 ``x(s) ≡ c`` 的时间最优时间律等价于 ``knot_dt = 1 / (sqrt(c) * spans)``
   的均匀时间律，两条路径的输出应一致（检验 Newton 反解与解析解一致）。
4. 采样数翻倍（``N' = 2N - 1``）后偶数下标的采样时刻与原来逐位相同，输出也应逐位相同。
5. 端点：第一个采样落在 ``s = 0``、最后一个落在 ``duration``（``s = 1``）。

fp32 对 float64 的容差：位置/速度取 ``rtol=1e-4, atol=1e-5``（与 golden 的前向容差一致）；
加速度/加加速度各除以 ``knot_dt^2`` / ``knot_dt^3``（这里放大 ``spans^2`` / ``spans^3`` 倍），
fp32 噪声随之放大，所以按各自量级给 ``atol = 1e-5 * max|ref|``，不是放宽相对容差。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from cannrobo._src.trajectory.timeopt.timeopt_basis import CubicTimingBasis
from cannrobo._src.trajectory.trajectory_spline import (
    SplineTrajectory,
    TimeOptTiming,
    UniformTiming,
)
from scipy.interpolate import BSpline

from cannrobo.backends.torch_ref import trajectory_timeopt as timeopt

DEVICE = torch.device("cpu")
JOINTS = 5
CONTROLS = 13  # knots = CONTROLS - 6 = 7 (start_offset=0) 或 CONTROLS - 5 = 8 (start_offset=1)


def _controls(seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    points = torch.rand(1, CONTROLS, JOINTS, generator=gen) * 2.0 - 1.0
    # 上游路径两端各重复三个控制点（起点边界 / goal 扩展三份），这样端点位置就是控制点本身。
    points[:, :3] = points[:, :1]
    points[:, -3:] = points[:, -1:]
    return points.contiguous()


def _reference(points: torch.Tensor, s: np.ndarray) -> list[np.ndarray]:
    """scipy float64 的 cardinal 三次 B 样条：对进度 s 的 0..3 阶导，各 ``(N, D)``。"""
    count = points.shape[1]
    spans = count - 3
    knots = (np.arange(count + 4) - 3) / spans
    spline = BSpline(knots, points[0].double().numpy(), 3, extrapolate=False)
    s = np.clip(s, 0.0, 1.0)
    # 右端点 s=1 在 scipy 的半开区间约定下要取左极限
    s = np.nextafter(s, -1.0, where=s >= 1.0, out=s.copy())
    return [spline(s, nu=k) for k in range(4)]


def _assert_close(actual: torch.Tensor, reference: np.ndarray, name: str) -> None:
    actual_np = actual.cpu().double().numpy()
    scale = max(float(np.max(np.abs(reference))), 1.0)
    assert np.allclose(actual_np, reference, rtol=1e-4, atol=1e-5 * scale), (
        f"{name} 与 float64 参考不一致，最大误差 {np.max(np.abs(actual_np - reference)):.3e}"
    )


def _timeopt_timing(seed: int, intervals: int) -> TimeOptTiming:
    """随机正的平方速度系数，并在 float64 里积分出均匀进度节点上的累计时间。"""
    rng = np.random.default_rng(seed)
    coefficients = rng.uniform(0.5, 3.0, size=timeopt.TIMING_CONTROLS)
    basis = CubicTimingBasis(timeopt.TIMING_CONTROLS, DEVICE)
    fine = np.linspace(0.0, 1.0, intervals * 400 + 1)
    inverse_speed = 1.0 / np.sqrt(basis.spline(fine) @ coefficients)
    cumulative = np.concatenate(
        ([0.0], np.cumsum((inverse_speed[1:] + inverse_speed[:-1]) / 2 * np.diff(fine)))
    )
    time = cumulative[::400]
    return TimeOptTiming(
        torch.tensor(coefficients[None], dtype=torch.float32),
        torch.tensor(time[None], dtype=torch.float32),
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_uniform_matches_scipy_reference(seed: int) -> None:
    points = _controls(seed)
    spans = CONTROLS - 3
    knot_dt = 0.07
    trajectory = SplineTrajectory(
        points, [f"j{i}" for i in range(JOINTS)], UniformTiming(torch.tensor([knot_dt]))
    )
    duration = knot_dt * spans
    # 41 个采样会让 i/40 恰好落在节点 k/10 上；加加速度在节点处不连续，fp32 的 s 会落在
    # 节点左右任意一侧，与 float64 参考比对没有意义，所以取互质的 39 个区间避开节点。
    samples = 40
    dt = duration / (samples - 1)
    out = timeopt.interpolate_spline(trajectory, samples, dt)
    assert out.shape == (4, 1, samples, JOINTS) and out.dtype == torch.float32

    requested = np.minimum(duration, np.arange(samples, dtype=np.float32) * np.float32(dt)).astype(
        np.float64
    )
    requested[-1] = duration
    reference = _reference(points, requested / duration)
    for k, name in enumerate(("position", "velocity", "acceleration", "jerk")):
        _assert_close(out[k, 0], reference[k] / duration**k, name)

    # 端点就是（重复的）首尾控制点
    torch.testing.assert_close(out[0, 0, 0], points[0, 0])
    torch.testing.assert_close(out[0, 0, -1], points[0, -1])


@pytest.mark.parametrize("start_offset", [0, 1])
def test_timeopt_matches_sample(start_offset: int) -> None:
    """与已对齐 golden 的 sample 逐点一致：两个 kernel 共用进度反解与链式法则。"""
    points = _controls(3)
    timing = _timeopt_timing(3, intervals=24)
    trajectory = SplineTrajectory(points, [f"j{i}" for i in range(JOINTS)], timing)
    samples = 57
    duration = float(timing.time[0, -1])
    dt = duration / (samples - 1)
    out = timeopt.interpolate_spline(trajectory, samples, dt)

    # 按上游 _spline_trajectory 的拼法反拆：points = [boundary, controls[:-1], goal x3]
    boundary = points[:, : 4 - start_offset]
    start = torch.cat((torch.zeros(1, start_offset, JOINTS), boundary), dim=1).contiguous()
    knots = CONTROLS - 6 + start_offset
    controls = torch.cat(
        (points[:, 4 - start_offset : CONTROLS - 3], torch.zeros(1, 1, JOINTS)), dim=1
    )
    assert controls.shape[1] == knots
    goal = points[:, -1].contiguous()
    polynomial, nodes, weights = timeopt._spline_tables(DEVICE)
    requested = torch.minimum(
        timing.time[:, -1:],
        torch.arange(samples, dtype=torch.float32)[None] * torch.tensor(dt, dtype=torch.float32),
    )
    requested[:, -1] = timing.time[0, -1]
    sampled = torch.empty(4, 1, samples, JOINTS)
    progress = torch.empty(1, samples)
    timeopt.sample(
        controls.contiguous(),
        start,
        goal,
        timing.controls,
        polynomial,
        nodes,
        weights,
        timing.time,
        requested,
        torch.ones(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool),
        sampled,
        progress,
        start_offset,
    )
    assert torch.equal(sampled, out), "interpolate_spline 与 sample 不一致"
    assert bool(progress[0, 0] >= 0) and bool(progress[0, -1] <= 1)
    assert bool((progress[0, 1:] >= progress[0, :-1]).all()), "进度应单调"


def test_constant_speed_timeopt_equals_uniform() -> None:
    """x(s) ≡ c 时时间最优时间律退化成均匀时间律：Newton 反解应给出解析解 s = t / duration。"""
    points = _controls(5)
    spans = CONTROLS - 3
    speed_sq = 2.25
    intervals = 16
    grid = np.linspace(0.0, 1.0, intervals + 1) / np.sqrt(speed_sq)
    timing = TimeOptTiming(
        torch.full((1, timeopt.TIMING_CONTROLS), speed_sq, dtype=torch.float32),
        torch.tensor(grid[None], dtype=torch.float32),
    )
    duration = float(timing.time[0, -1])
    uniform = UniformTiming(torch.tensor([duration / spans], dtype=torch.float32))
    names = [f"j{i}" for i in range(JOINTS)]
    samples = 34  # 33 个区间与 10 段互质，避开加加速度不连续的节点
    dt = duration / (samples - 1)
    retimed = timeopt.interpolate_spline(SplineTrajectory(points, names, timing), samples, dt)
    plain = timeopt.interpolate_spline(SplineTrajectory(points, names, uniform), samples, dt)
    for k, name in enumerate(("position", "velocity", "acceleration", "jerk")):
        _assert_close(retimed[k, 0], plain[k, 0].double().numpy(), name)


def test_refinement_is_consistent() -> None:
    """采样数 2N-1 时，偶数下标的时刻 (2i)*(dt/2) 与 i*dt 在 fp32 里逐位相同，输出也应逐位相同。"""
    points = _controls(7)
    timing = _timeopt_timing(7, intervals=20)
    trajectory = SplineTrajectory(points, [f"j{i}" for i in range(JOINTS)], timing)
    duration = float(timing.time[0, -1])
    coarse_n = 25
    dt = float(np.float32(duration / (coarse_n - 1)))
    coarse = timeopt.interpolate_spline(trajectory, coarse_n, dt)
    fine = timeopt.interpolate_spline(trajectory, 2 * coarse_n - 1, dt / 2)
    assert torch.equal(fine[:, :, ::2], coarse)
    # 端点落在 s=0 与 s=1：位置等于（重复的）首尾控制点，且样条外导数为零的性质不在这里验证
    torch.testing.assert_close(coarse[0, 0, 0], points[0, 0])
    torch.testing.assert_close(coarse[0, 0, -1], points[0, -1])
