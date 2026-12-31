# SPDX-License-Identifier: Apache-2.0
"""``metal/timeopt.py``：mps 上 ``trajectory_timeopt.sample`` / ``interpolate_spline`` 确实走 Metal。

与 golden 的对齐由 ``tests/test_parity.py`` 的 mps 一组覆盖（那里的 mps 路径现在就是 Metal）；
这里验证分派本身：启动计数增加、结果与同一输入在 cpu 上的 torch 实现一致（含失败轨迹写 NaN、
静止轨迹与区间外时刻导数写 0、NaN 时刻、两种 ``start_offset``、均匀与时间最优两种时间律、
零时长）、非连续输出缓冲、以及 ``CANNROBO_METAL_TIMEOPT=0`` 能关掉分派；另外验证求解器用的
逐元素 ``fma3`` kernel 与 fp64 参考逐位相同。没有 MPS 时整组 skip。

采样时刻取随机数，避开样条节点：加加速度在节点处不连续，两条路径的进度差 1 ulp 就会落到
节点两侧，比对没有意义。

容差：进度按 golden 的前向容差（:func:`compare`）；位置与各阶导数用
``rtol=1e-4, atol=1e-5 * max(1, max|ref|)``（与 ``tests/test_timeopt_interp.py`` 同一约定）——
加速度/加加速度是 ``spans^2`` / ``spans^3`` 量级的项相消，近零元素的 fp32 噪声按该阶的量级算，
而 Metal 与 torch 两条路径的进度本来就允许差几个 ulp（Newton 内部 torch 不模拟 fma）。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cannrobo._src.trajectory.trajectory_spline import TimeOptTiming, UniformTiming

from cannrobo.backends.torch_ref import trajectory_timeopt as timeopt
from cannrobo.golden.compare import compare
from cannrobo.metal import timeopt as metal_timeopt

pytestmark = pytest.mark.skipif(
    not metal_timeopt.is_enabled(),
    reason="本机没有 MPS / Metal kernel 不可用，跳过 Metal timeopt 测试",
)

MPS = torch.device("mps")
CPU = torch.device("cpu")
BATCH, KNOTS, DOF, SAMPLES, INTERVALS = 5, 9, 7, 61, 24


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    actual_np, expected_np = actual.cpu().numpy(), expected.cpu().numpy()
    finite = expected_np[np.isfinite(expected_np)]
    scale = max(float(np.max(np.abs(finite))) if finite.size else 0.0, 1.0)
    assert np.allclose(actual_np, expected_np, rtol=1e-4, atol=1e-5 * scale, equal_nan=True), (
        f"{name} 与 torch 实现不一致，最大误差 "
        f"{np.nanmax(np.abs(actual_np.astype(np.float64) - expected_np)):.3e}（量级 {scale:.3e}）"
    )


def _timing(gen: torch.Generator, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
    """随机正的平方速度系数，以及与之自洽的均匀进度节点累计时间（float64 梯形积分）。"""
    from cannrobo._src.trajectory.timeopt.timeopt_basis import CubicTimingBasis

    coefficients = torch.rand(batch, timeopt.TIMING_CONTROLS, generator=gen) * 2.5 + 0.5
    basis = CubicTimingBasis(timeopt.TIMING_CONTROLS, CPU)
    fine = np.linspace(0.0, 1.0, INTERVALS * 200 + 1)
    speed = basis.spline(fine) @ coefficients.double().numpy().T  # (F, B)
    inverse = 1.0 / np.sqrt(speed)
    steps = (inverse[1:] + inverse[:-1]) / 2 * np.diff(fine)[:, None]
    cumulative = np.concatenate((np.zeros((1, batch)), np.cumsum(steps, axis=0)))
    return coefficients, torch.tensor(cumulative[::200].T.copy(), dtype=torch.float32)


def _sample_inputs(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    timing, time = _timing(gen, BATCH)
    requested = torch.rand(BATCH, SAMPLES, generator=gen) * time[:, -1:]
    requested[:, 0] = 0.0
    requested[:, -1] = time[:, -1]
    requested[0, 3] = -0.1  # 区间外：位置取端点、导数写 0
    requested[0, 4] = time[0, -1] + 0.2
    requested[1, 5] = float("nan")  # 非有限时刻：整点写 NaN
    success = torch.tensor([True, True, False, True, True])
    stationary = torch.tensor([False, False, False, True, False])
    return {
        "controls": torch.rand(BATCH, KNOTS, DOF, generator=gen) * 2 - 1,
        "start": torch.rand(BATCH, 4, DOF, generator=gen) * 2 - 1,
        "goal": torch.rand(BATCH, DOF, generator=gen) * 2 - 1,
        "timing": timing,
        "time": time,
        "requested": requested,
        "success": success,
        "stationary": stationary,
    }


def _run_sample(
    inputs: dict[str, torch.Tensor], device: torch.device, start_offset: int
) -> tuple[torch.Tensor, torch.Tensor]:
    polynomial, nodes, weights = timeopt._spline_tables(device)
    moved = {key: value.to(device) for key, value in inputs.items()}
    output = torch.full((4, BATCH, SAMPLES, DOF), 123.0, device=device)
    progress = torch.full((BATCH, SAMPLES), 123.0, device=device)
    timeopt.sample(
        moved["controls"],
        moved["start"],
        moved["goal"],
        moved["timing"],
        polynomial,
        nodes,
        weights,
        moved["time"],
        moved["requested"],
        moved["success"],
        moved["stationary"],
        output,
        progress,
        start_offset,
    )
    return output.cpu(), progress.cpu()


@pytest.mark.parametrize("start_offset", [0, 1])
def test_sample_dispatches_to_metal_and_matches_torch(start_offset: int) -> None:
    inputs = _sample_inputs(start_offset)
    before = metal_timeopt.LAUNCH_COUNTS["sample"]
    output, progress = _run_sample(inputs, MPS, start_offset)
    assert metal_timeopt.LAUNCH_COUNTS["sample"] == before + 1
    expected_output, expected_progress = _run_sample(inputs, CPU, start_offset)
    assert metal_timeopt.LAUNCH_COUNTS["sample"] == before + 1  # cpu 不分派

    compare(progress, expected_progress, name="metal.timeopt.progress")
    for k, name in enumerate(("position", "velocity", "acceleration", "jerk")):
        _assert_close(output[k], expected_output[k], f"metal.timeopt.{name}")
    # 掩码语义逐位一致
    assert torch.isnan(output[:, 2]).all() and torch.isnan(output[:, 1, 5]).all()
    assert (output[1:, 3] == 0).all() and (output[1:, 0, 3] == 0).all()
    assert (output[1:, 0, 4] == 0).all()
    assert torch.isfinite(output[0, 3]).all()


def test_sample_noncontiguous_output() -> None:
    inputs = _sample_inputs(7)
    polynomial, nodes, weights = timeopt._spline_tables(MPS)
    moved = {key: value.to(MPS) for key, value in inputs.items()}
    wide = torch.zeros(4, BATCH, SAMPLES, 2 * DOF, device=MPS)
    wide_progress = torch.zeros(BATCH, 2 * SAMPLES, device=MPS)
    output, progress = wide[..., ::2], wide_progress[:, ::2]
    assert not output.is_contiguous() and not progress.is_contiguous()
    timeopt.sample(
        moved["controls"],
        moved["start"],
        moved["goal"],
        moved["timing"],
        polynomial,
        nodes,
        weights,
        moved["time"],
        moved["requested"],
        moved["success"],
        moved["stationary"],
        output,
        progress,
        0,
    )
    expected_output, expected_progress = _run_sample(inputs, MPS, 0)
    assert torch.equal(progress.cpu(), expected_progress)
    assert torch.equal(output.cpu().nan_to_num(nan=7.0), expected_output.nan_to_num(nan=7.0))
    assert (wide[..., 1::2] == 0).all() and (wide_progress[:, 1::2] == 0).all()


def _trajectory(points: torch.Tensor, timing: object, device: torch.device) -> SimpleNamespace:
    """鸭子类型的轨迹：上游 ``SplineTrajectory`` 构造时拒绝 mps 存储，这里只需要两个属性。"""
    if isinstance(timing, UniformTiming):
        moved: object = SimpleNamespace(knot_dt=timing.knot_dt.to(device))
    else:
        moved = SimpleNamespace(controls=timing.controls.to(device), time=timing.time.to(device))
    return SimpleNamespace(control_points=points.to(device), timing=moved)


@pytest.mark.parametrize("kind", ["uniform", "timeopt", "zero_duration"])
def test_interpolate_dispatches_to_metal_and_matches_torch(kind: str) -> None:
    gen = torch.Generator().manual_seed(11)
    points = torch.rand(1, 13, DOF, generator=gen) * 2 - 1
    if kind == "uniform":
        timing: object = UniformTiming(torch.tensor([0.07]))
        duration = 0.07 * 10
    elif kind == "zero_duration":
        timing = UniformTiming(torch.tensor([0.0]))
        duration = 0.0
    else:
        coefficients, time = _timing(gen, 1)
        timing = TimeOptTiming(coefficients, time)
        duration = float(time[0, -1])
    samples = 40  # 39 个区间与 10 段互质，采样点不落在节点上
    dt = duration / (samples - 1) if duration > 0 else 0.01

    before = metal_timeopt.LAUNCH_COUNTS["interpolate"]
    actual = timeopt.interpolate_spline(_trajectory(points, timing, MPS), samples, dt)
    assert metal_timeopt.LAUNCH_COUNTS["interpolate"] == before + 1
    assert actual.device.type == "mps" and actual.shape == (4, 1, samples, DOF)
    expected = timeopt.interpolate_spline(_trajectory(points, timing, CPU), samples, dt)
    assert metal_timeopt.LAUNCH_COUNTS["interpolate"] == before + 1
    for k, name in enumerate(("position", "velocity", "acceleration", "jerk")):
        _assert_close(actual[k], expected[k], f"metal.interpolate.{kind}.{name}")
    if kind == "zero_duration":
        assert (actual[1:] == 0).all()


def test_env_switch_disables_metal_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CANNROBO_METAL_TIMEOPT", "0")
    assert not metal_timeopt.is_enabled()
    inputs = _sample_inputs(3)
    before = dict(metal_timeopt.LAUNCH_COUNTS)
    output, progress = _run_sample(inputs, MPS, 1)
    assert metal_timeopt.LAUNCH_COUNTS == before
    expected_output, expected_progress = _run_sample(inputs, CPU, 1)
    compare(progress, expected_progress, name="torch-mps.timeopt.progress")
    for k in range(4):
        _assert_close(output[k], expected_output[k], f"torch-mps.timeopt.{k}")


def _fma_reference(a: object, b: object, c: object) -> np.ndarray:
    """float64 里 ``a * b`` 精确（两个 24 位尾数），加 ``c`` 后舍入到 fp32。"""

    def as64(value: object) -> np.ndarray | float:
        return value.cpu().numpy().astype(np.float64) if isinstance(value, torch.Tensor) else value

    return np.float32(as64(a) * as64(b) + as64(c))


def test_fma_kernel_is_exact_with_broadcast_scalars_and_views() -> None:
    """逐元素 ``fma3``：同形状、广播、python 标量、0 维张量、非连续/带偏移视图都与参考逐位相同。"""
    gen = torch.Generator().manual_seed(5)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=gen).to(MPS)

    big = rand(7, 3, 5)
    cases = [
        (rand(4, 8, 64), rand(4, 8, 64), rand(4, 8, 64)),
        (rand(4, 8, 64), rand(8, 64), 2.0),
        (rand(8, 1), rand(4, 1, 64), rand(4, 8, 64)),
        (rand(4, 8, 64, 4)[..., 1], rand(1, 8, 64), rand(4, 1, 1)),
        (-1.5, rand(3, 5), rand(5)),
        (rand(()), rand(3, 5), rand(3, 1)),
        (rand(4, 8, 64)[:, :, ::2], rand(32), rand(4, 8, 32)),
        (big[2], big[:3, 1], big[4]),
    ]
    before = metal_timeopt.LAUNCH_COUNTS["fma"]
    for index, (a, b, c) in enumerate(cases):
        actual = metal_timeopt.fma(a, b, c).cpu().numpy()
        expected = _fma_reference(a, b, c)
        assert actual.shape == expected.shape, f"用例 {index} 形状不一致"
        assert np.array_equal(actual, expected), f"用例 {index} 与 fp64 参考不逐位相同"
    assert metal_timeopt.LAUNCH_COUNTS["fma"] == before + len(cases)


def test_metal_library_cache_uses_source_content(monkeypatch: pytest.MonkeyPatch) -> None:
    from cannrobo import metal

    monkeypatch.setattr(metal, "_LIBRARIES", {})
    monkeypatch.setattr(torch.mps, "compile_shader", lambda source: object())
    first = metal.load_library("probe", "source 1")
    assert first is metal.load_library("probe", bytearray(b"source 1").decode())
    assert first is not metal.load_library("probe", "source 2")


def test_dot4_matches_separate_fma_launches() -> None:
    """带偏移的非连续切片和广播在融合后保留逐项舍入。"""
    from cannrobo.backends.torch_ref.timeopt_solver import _dot4

    gen = torch.Generator().manual_seed(91)
    a = torch.randn(3, 1, 9, generator=gen).to(MPS)[..., 1::2]
    b = torch.randn(1, 5, 4, generator=gen).to(MPS)
    reference = a[..., 1] * b[..., 1]
    for i in (0, 2, 3):
        reference = metal_timeopt.fma(a[..., i], b[..., i], reference)
    count = metal_timeopt.LAUNCH_COUNTS["dot4"]
    assert torch.equal(_dot4(a, b).view(torch.int32), reference.view(torch.int32))
    assert metal_timeopt.LAUNCH_COUNTS["dot4"] == count + 1
    assert _dot4(a[:0], b).shape == (0, 5)


def test_solver_fma_dispatches_by_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """求解器用的 ``fma``：mps 走 Metal，cpu 与关掉开关时走 Dekker 模拟，三者结果一致。"""
    gen = torch.Generator().manual_seed(9)
    a, b, c = (torch.randn(6, 33, generator=gen) for _ in range(3))
    before = metal_timeopt.LAUNCH_COUNTS["fma"]
    on_mps = timeopt.fma(a.to(MPS), b.to(MPS), c.to(MPS)).cpu()
    assert metal_timeopt.LAUNCH_COUNTS["fma"] == before + 1
    on_cpu = timeopt.fma(a, b, c)
    monkeypatch.setenv("CANNROBO_METAL_TIMEOPT", "0")
    emulated = timeopt.fma(a.to(MPS), b.to(MPS), c.to(MPS)).cpu()
    assert metal_timeopt.LAUNCH_COUNTS["fma"] == before + 1
    assert torch.equal(on_mps, on_cpu) and torch.equal(on_mps, emulated)
    assert np.array_equal(on_mps.numpy(), _fma_reference(a, b, c))
