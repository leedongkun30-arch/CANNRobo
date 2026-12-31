# SPDX-License-Identifier: Apache-2.0
"""``trajectory_timeopt.fmin`` / ``fmax`` 与 ``torch.fmin`` / ``torch.fmax`` 逐位等价。

这两个包装存在的唯一理由是昇腾：``torch.fmin`` / ``torch.fmax`` 在 NPU 上没有实现，
torch_npu 用主机往返顶上，于是 NPUGraph 捕获区直接拒绝，``TrajectoryTimeOpt._timeopt``
整条捕获不了（见 ``docs/pypto-notes.md`` §14.4）。昇腾上改走
``where(isnan(a), b, where(isnan(b), a, minimum(a, b)))``。

包装的 docstring 声称这**不是数值分支**——两种写法逐位相同。本文件就是守住那句话：
按 **int32 位型**比较（所以 ``±0`` 的符号和 ``NaN`` 都算在内），覆盖 ``nan`` / ``±inf`` /
``±0`` / 次正规 / 大数的全部有序对。设备档按本机可用性决定，npu 在场时它走的正是等价式那条路。

``torch.minimum`` 传播 NaN 而 ``fmin`` 取非 NaN 的那一个，两层 ``where`` 正是补这个差别；
如果以后有人想把等价式简化成单纯的 ``minimum``，这里的 nan 组合会立刻报错。
"""

from __future__ import annotations

import importlib
import itertools

import pytest
import torch

from cannrobo.backends.torch_ref.trajectory_timeopt import fmax, fmin

#: 覆盖所有需要区分的浮点类别。全部有序对共 ``len(VALUES)**2`` 组。
VALUES = (
    float("nan"),
    float("inf"),
    float("-inf"),
    -0.0,
    0.0,
    -1.5,
    1.5,
    3.25,
    -7.0,
    1e-38,  # 次正规附近
    1e38,  # 接近 fp32 上限
)


def _npu_available() -> bool:
    """npu 是 torch 的 privateuse1 后端，只有 ``import torch_npu`` 之后才注册。"""
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pass
    npu = getattr(torch, "npu", None)
    return npu is not None and npu.is_available()


def _device_names() -> tuple[str, ...]:
    names = ["cpu"]
    if torch.backends.mps.is_available():
        names.append("mps")
    if _npu_available():
        names.append("npu")
    return tuple(names)


#: 参数化的设备档：cpu 恒有，mps / npu 按可用性加入。
DEVICE_NAMES = _device_names()


def _operands(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``VALUES`` 的全部有序对，拆成两条 fp32 张量。"""
    pairs = list(itertools.product(VALUES, VALUES))
    left = torch.tensor([p[0] for p in pairs], dtype=torch.float32, device=device)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.float32, device=device)
    return left, right


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    """按 int32 位型比较，失败时报出具体的操作数组合。"""
    got = actual.cpu().view(torch.int32)
    want = expected.cpu().view(torch.int32)
    if torch.equal(got, want):
        return
    pairs = list(itertools.product(VALUES, VALUES))
    bad = (got != want).nonzero().flatten().tolist()
    detail = ", ".join(
        f"{name}{pairs[i]} = {actual.cpu()[i].item()!r}，应为 {expected.cpu()[i].item()!r}"
        for i in bad[:6]
    )
    raise AssertionError(f"{name} 与 torch.{name} 逐位不同，共 {len(bad)} 处：{detail}")


@pytest.mark.parametrize("device", DEVICE_NAMES)
def test_fmin_matches_torch_bitwise(device: str) -> None:
    """``fmin`` 在全部有序对上与 ``torch.fmin`` 逐位相同。"""
    left, right = _operands(device)
    _assert_bitwise(fmin(left, right), torch.fmin(left, right), "fmin")


@pytest.mark.parametrize("device", DEVICE_NAMES)
def test_fmax_matches_torch_bitwise(device: str) -> None:
    """``fmax`` 在全部有序对上与 ``torch.fmax`` 逐位相同。"""
    left, right = _operands(device)
    _assert_bitwise(fmax(left, right), torch.fmax(left, right), "fmax")


@pytest.mark.parametrize("device", DEVICE_NAMES)
def test_nan_is_not_propagated(device: str) -> None:
    """明确钉住与 ``torch.minimum`` / ``torch.maximum`` 的差别：NaN 不传播。

    这条在 ``fmin`` 退化成 ``minimum`` 时失败，而上面两条逐位比较也会失败——
    双保险是故意的：等价式最容易被"简化"掉的就是这两层 ``where``。
    """
    nan = torch.tensor([float("nan"), 2.0], dtype=torch.float32, device=device)
    other = torch.tensor([5.0, float("nan")], dtype=torch.float32, device=device)
    assert fmin(nan, other).cpu().tolist() == [5.0, 2.0]
    assert fmax(nan, other).cpu().tolist() == [5.0, 2.0]
    assert torch.isnan(torch.minimum(nan, other)).all().item()


@pytest.mark.parametrize("device", DEVICE_NAMES)
def test_both_nan_stays_nan(device: str) -> None:
    """两个操作数都是 NaN 时结果仍是 NaN（``fmin`` 的语义，别被 ``where`` 吃掉）。"""
    nan = torch.full((4,), float("nan"), dtype=torch.float32, device=device)
    assert torch.isnan(fmin(nan, nan)).all().item()
    assert torch.isnan(fmax(nan, nan)).all().item()
