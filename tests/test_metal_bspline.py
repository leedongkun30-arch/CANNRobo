# SPDX-License-Identifier: Apache-2.0
"""``metal/bspline.py``：mps 上四个 B 样条入口确实走 Metal kernel。

与 H200 golden 的对齐由 ``tests/test_parity.py`` 的 mps 一组覆盖（那里的 mps 路径现在就是 Metal）；
这里验证分派本身：启动计数增加、结果与同一输入在 cpu 上的 torch 实现一致（阶数 3/4/5 ×
隐式/复制终点，另加逐条轨迹混合）、反向与 autograd 穿过 torch 前向一致、每次调用的 aten 派发
是个位数、非连续输出缓冲与 int64 下标、``CANNROBO_METAL_BSPLINE=0`` 能关掉分派。
没有 MPS 时整组 skip。

容差：Metal 用硬件 fma，torch 版用 Dekker 两积模拟，少数元素会差 1 ulp；加速度/加加速度是大项
抵消后再除以 ``knot_dt`` 的 2/3 次幂，零点附近的元素按逐元素相对误差没有意义，所以这里统一按
"误差 / 该张量最大幅值" 比（:func:`_assert_close`）。
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cannrobo.backends.torch_ref import _bspline, trajectory
from cannrobo.metal import bspline as metal_bspline

pytestmark = pytest.mark.skipif(
    not metal_bspline.is_enabled(),
    reason="本机没有 MPS / Metal kernel 不可用，跳过 Metal B 样条测试",
)

MPS = torch.device("mps")
CPU = torch.device("cpu")

#: (阶数, 终点模式)；模式 0 复制终点、1 隐式终点、2 逐条轨迹交替。
GRID = [(degree, mode) for degree in (3, 4, 5) for mode in (0, 1)] + [(3, 2), (5, 2)]

_STATE_KEYS = ("sp", "sv", "sa", "sj", "gp", "gv", "ga", "gj")


class _CountDispatch(TorchDispatchMode):
    """数 aten 派发次数（与 ``tools/bench.py --count`` 同一机制）。"""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += 1
        return func(*args, **(kwargs or {}))


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str, rel: float) -> None:
    """最大绝对误差不超过 ``rel * max|expected|``（外加 1e-7 兜底全零张量）。"""
    actual, expected = actual.cpu().double(), expected.cpu().double()
    assert actual.shape == expected.shape, f"{name} 形状不一致"
    assert torch.isfinite(actual).all(), f"{name} 含非有限值"
    error = (actual - expected).abs().max().item()
    allowed = rel * expected.abs().max().item() + 1e-7
    assert error <= allowed, f"{name} 最大误差 {error:.3e} 超过允许值 {allowed:.3e}"


def _inputs(
    degree: int, mode: int, seed: int = 0, batch: int = 5, n_knots: int = 8, dof: int = 7
) -> dict:
    """随机用例：状态表行数多于 batch，``start_idx`` / ``goal_idx`` 是打乱的行号。

    ``padded_horizon = (n_knots + S) * steps + 1``，即 horizon 恰好是每段步数的整数倍。
    """
    gen = torch.Generator().manual_seed(seed)
    steps = 3
    rows = batch + 2
    data = {key: torch.randn(rows, dof, generator=gen) * 0.3 for key in _STATE_KEYS}
    data["u"] = torch.randn(batch, n_knots, dof, generator=gen) * 0.5
    data["sidx"] = torch.randperm(rows, generator=gen)[:batch].to(torch.int32)
    data["gidx"] = torch.randperm(rows, generator=gen)[:batch].to(torch.int32)
    data["dt"] = torch.rand(rows, generator=gen) * 0.05 + 0.01
    data["implicit"] = (
        (torch.arange(rows) % 2).to(torch.uint8)
        if mode == 2
        else torch.full((rows,), mode, dtype=torch.uint8)
    )
    data["shape"] = (batch, (n_knots + degree + 1) * steps + 1, dof, n_knots)
    return data


def _on(data: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in data.items()}


def _forward(data: dict, degree: int, device: torch.device) -> list[torch.Tensor]:
    x = _on(data, device)
    batch, horizon, dof, n_knots = data["shape"]
    outs = [torch.zeros(batch, horizon, dof, device=device) for _ in range(4)]
    outs.append(torch.zeros(batch, device=device))
    trajectory.launch_bspline_interpolation_forward_kernel(
        *outs,
        x["u"],
        *(x[k] for k in _STATE_KEYS),
        x["sidx"],
        x["gidx"],
        x["dt"],
        x["implicit"],
        batch,
        horizon,
        dof,
        n_knots,
        degree,
    )
    return outs


def _backward(
    data: dict, grads: list[torch.Tensor], degree: int, device: torch.device
) -> torch.Tensor:
    x = _on(data, device)
    batch, horizon, dof, n_knots = data["shape"]
    out = torch.zeros(batch, n_knots, dof, device=device)
    trajectory.launch_bspline_interpolation_backward_kernel(
        out,
        *(g.to(device) for g in grads),
        x["dt"],
        x["gidx"],
        x["implicit"],
        batch,
        horizon,
        dof,
        n_knots,
        degree,
        False,
    )
    return out


def _random_grads(data: dict, seed: int) -> list[torch.Tensor]:
    batch, horizon, dof, _ = data["shape"]
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(batch, horizon, dof, generator=gen) for _ in range(4)]


@pytest.mark.parametrize(("degree", "mode"), GRID)
def test_forward_dispatches_to_metal_and_matches_torch(degree: int, mode: int) -> None:
    """mps 前向启动一次 Metal kernel，四阶输出与 cpu 上的 torch 实现一致。"""
    data = _inputs(degree, mode, seed=degree * 10 + mode)
    before = dict(metal_bspline.LAUNCH_COUNTS)
    actual = _forward(data, degree, MPS)
    assert metal_bspline.LAUNCH_COUNTS["forward"] == before["forward"] + 1
    expected = _forward(data, degree, CPU)
    assert metal_bspline.LAUNCH_COUNTS["forward"] == before["forward"] + 1  # cpu 不走 Metal
    for name, a, e in zip(("position", "velocity", "acceleration", "jerk"), actual, expected):
        _assert_close(a, e, f"forward[{degree},{mode}].{name}", rel=2e-6)
    assert torch.equal(actual[4].cpu(), expected[4])


@pytest.mark.parametrize(("degree", "mode"), GRID)
def test_backward_dispatches_to_metal_and_matches_torch_and_autograd(
    degree: int, mode: int
) -> None:
    """mps 反向启动一次 Metal kernel，与 cpu 的 torch 反向、与 autograd 穿过 torch 前向都一致。"""
    data = _inputs(degree, mode, seed=degree * 10 + mode + 100)
    grads = _random_grads(data, seed=degree)
    horizon = data["shape"][1]

    before = metal_bspline.LAUNCH_COUNTS["backward"]
    actual = _backward(data, grads, degree, MPS)
    assert metal_bspline.LAUNCH_COUNTS["backward"] == before + 1
    _assert_close(actual, _backward(data, grads, degree, CPU), f"backward[{degree},{mode}]", 1e-5)

    u = data["u"].clone().requires_grad_(True)
    start = tuple(data[k][data["sidx"].long()] for k in _STATE_KEYS[:4])
    goal = tuple(data[k][data["gidx"].long()] for k in _STATE_KEYS[4:])
    outs = _bspline.evaluate_trajectory(
        u,
        start,
        goal,
        data["dt"][data["gidx"].long()],
        data["implicit"][data["gidx"].long()].bool(),
        horizon,
        horizon,
        degree,
    )
    (reference,) = torch.autograd.grad(sum((o * g).sum() for o, g in zip(outs, grads)), u)
    assert reference.abs().max() > 0
    _assert_close(actual, reference, f"backward-vs-autograd[{degree},{mode}]", 1e-4)
    if mode == 1:
        # 隐式终点：最后一个控制点不参与前向，梯度恒为 0。
        assert torch.count_nonzero(actual[:, -1]) == 0


@pytest.mark.parametrize("degree", [3, 4, 5])
def test_single_dt_and_time_scaled_dt_match_torch(degree: int) -> None:
    """单 dt（逐条轨迹 horizon 不同，含超过 ``max_out_tsteps`` 的）与时间缩放 dt 走 Metal 且一致。"""
    data = _inputs(degree, 2, seed=degree + 200)
    batch, horizon, dof, n_knots = data["shape"]
    interpolation_dt = torch.tensor([0.02])
    interpolation_horizon = torch.tensor(
        [horizon - 1, horizon + 7, horizon // 2, n_knots + degree + 1, horizon - 3],
        dtype=torch.int32,
    )
    limits = [torch.rand(dof, generator=torch.Generator().manual_seed(i)) + 0.5 for i in range(3)]

    def single(device: torch.device) -> list[torch.Tensor]:
        x = _on(data, device)
        outs = [torch.zeros(batch, horizon, dof, device=device) for _ in range(4)]
        outs.append(torch.zeros(batch, device=device))
        trajectory.launch_bspline_interpolation_single_dt_kernel(
            *outs,
            x["u"],
            x["dt"],
            *(x[k] for k in _STATE_KEYS),
            x["sidx"],
            x["gidx"],
            interpolation_dt.to(device),
            x["implicit"],
            interpolation_horizon.to(device),
            batch,
            horizon,
            dof,
            n_knots,
            degree,
        )
        return outs

    def scaled(device: torch.device, minimum: float, maximum: float) -> torch.Tensor:
        x = _on(data, device)
        out = torch.zeros(batch, horizon, device=device)
        trajectory.launch_bspline_time_scaled_dt_kernel(
            out,
            x["u"],
            *(x[k] for k in _STATE_KEYS),
            x["sidx"],
            x["gidx"],
            x["dt"],
            x["implicit"],
            *(limit.to(device) for limit in limits),
            0.05,
            minimum,
            maximum,
            batch,
            horizon,
            dof,
            n_knots,
            degree,
        )
        return out

    before = dict(metal_bspline.LAUNCH_COUNTS)
    actual = single(MPS)
    assert metal_bspline.LAUNCH_COUNTS["single_dt"] == before["single_dt"] + 1
    expected = single(CPU)
    for name, a, e in zip(("position", "velocity", "acceleration", "jerk"), actual, expected):
        _assert_close(a, e, f"single_dt[{degree}].{name}", rel=2e-6)
    assert torch.equal(actual[4].cpu(), expected[4])

    for minimum, maximum in ((-1.0, -1.0), (0.05, 0.4)):
        got = scaled(MPS, minimum, maximum)
        ref = scaled(CPU, minimum, maximum)
        _assert_close(got, ref, f"time_scaled_dt[{degree},{minimum},{maximum}]", rel=1e-5)
        if minimum >= 0.0:
            assert got.min().item() >= minimum - 1e-7 and got.max().item() <= maximum + 1e-7
    assert metal_bspline.LAUNCH_COUNTS["time_scaled_dt"] == before["time_scaled_dt"] + 2


def test_aten_dispatches_per_call_are_single_digit() -> None:
    """前向与反向各一次调用的 aten 派发都小于 10（torch 路径是 170 / 79）。"""
    data = _inputs(3, 1)
    grads = [g.to(MPS) for g in _random_grads(data, seed=1)]
    x = _on(data, MPS)
    batch, horizon, dof, n_knots = data["shape"]
    outs = [torch.zeros(batch, horizon, dof, device=MPS) for _ in range(4)]
    outs.append(torch.zeros(batch, device=MPS))
    out_grad = torch.zeros(batch, n_knots, dof, device=MPS)
    states = [x[k] for k in _STATE_KEYS]

    with _CountDispatch() as forward_count:
        trajectory.launch_bspline_interpolation_forward_kernel(
            *outs, x["u"], *states, x["sidx"], x["gidx"], x["dt"], x["implicit"],
            batch, horizon, dof, n_knots, 3,
        )  # fmt: skip
    with _CountDispatch() as backward_count:
        trajectory.launch_bspline_interpolation_backward_kernel(
            out_grad, *grads, x["dt"], x["gidx"], x["implicit"],
            batch, horizon, dof, n_knots, 3, False,
        )  # fmt: skip
    assert forward_count.count < 10, f"前向 aten 派发 {forward_count.count}"
    assert backward_count.count < 10, f"反向 aten 派发 {backward_count.count}"


def test_noncontiguous_outputs_int64_index_and_bool_flags() -> None:
    """非连续输出缓冲、int64 下标、bool 标志也走 Metal，结果写回调用方的视图。"""
    degree = 4
    data = _inputs(degree, 2, seed=7)
    expected = _forward(data, degree, MPS)
    x = _on(data, MPS)
    batch, horizon, dof, n_knots = data["shape"]
    wide = [torch.zeros(batch, horizon, 2 * dof, device=MPS) for _ in range(4)]
    views = [w[:, :, ::2] for w in wide]
    out_dt = torch.full((batch + 3,), -1.0, device=MPS)
    assert not views[0].is_contiguous()

    before = metal_bspline.LAUNCH_COUNTS["forward"]
    trajectory.launch_bspline_interpolation_forward_kernel(
        *views,
        out_dt,
        x["u"],
        *(x[k] for k in _STATE_KEYS),
        x["sidx"].long(),
        x["gidx"].long(),
        x["dt"],
        x["implicit"].bool(),
        batch,
        horizon,
        dof,
        n_knots,
        degree,
    )
    assert metal_bspline.LAUNCH_COUNTS["forward"] == before + 1
    for w, e in zip(wide, expected):
        assert torch.equal(w[:, :, ::2].cpu(), e.cpu())
        assert torch.count_nonzero(w[:, :, 1::2]) == 0
    assert torch.equal(out_dt[:batch].cpu(), expected[4].cpu())
    assert torch.all(out_dt[batch:] == -1.0)  # 只写前 batch 个


def test_env_switch_disables_dispatch_and_errors_are_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``CANNROBO_METAL_BSPLINE=0`` 回到 torch 实现；Metal 路径的错误直接抛出，不回退。"""
    data = _inputs(3, 0, seed=11)
    reference = _forward(data, 3, MPS)
    before = dict(metal_bspline.LAUNCH_COUNTS)
    monkeypatch.setenv("CANNROBO_METAL_BSPLINE", "0")
    fallback = _forward(data, 3, MPS)
    assert metal_bspline.LAUNCH_COUNTS == before
    for name, a, e in zip(("position", "velocity", "acceleration", "jerk"), reference, fallback):
        _assert_close(a, e, f"env-off.{name}", rel=2e-6)
    monkeypatch.delenv("CANNROBO_METAL_BSPLINE")

    with pytest.raises(ValueError, match="阶数"):
        _forward(data, 6, MPS)
    batch, horizon, dof, n_knots = data["shape"]
    x = _on(data, MPS)
    outs = [torch.zeros(batch, horizon, dof, device=MPS) for _ in range(4)]
    outs.append(torch.zeros(batch, device=MPS))
    with pytest.raises(RuntimeError, match="元素"):
        trajectory.launch_bspline_interpolation_forward_kernel(
            *outs, x["u"][:-1], *(x[k] for k in _STATE_KEYS), x["sidx"], x["gidx"], x["dt"],
            x["implicit"], batch, horizon, dof, n_knots, 3,
        )  # fmt: skip
    assert metal_bspline.LAUNCH_COUNTS == before
