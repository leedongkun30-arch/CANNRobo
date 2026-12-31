# SPDX-License-Identifier: Apache-2.0
"""加载 golden 数据并做数值比对。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: 前向输出的容差，见 docs/PLAN.md Phase 1。
FORWARD_TOL = {"rtol": 1e-4, "atol": 1e-5}

#: 梯度的容差，比前向松一档。
GRADIENT_TOL = {"rtol": 1e-3, "atol": 1e-4}


@dataclass
class Case:
    """一次录制下来的算子调用。"""

    op: str
    index: int
    path: Path
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    returns: list[Any] = field(default_factory=list)
    scalars: dict[str, Any] = field(default_factory=dict)


def cases(golden_dir: str | Path, op: str | None = None) -> Iterator[Case]:
    """遍历 golden 目录下的用例。

    Args:
        golden_dir: :func:`cannrobo.golden.record` 的输出目录。
        op: 只取这个算子的用例，形如 ``kinematics.launch_kinematics_forward``。

    Raises:
        FileNotFoundError: 目录不存在或为空。golden 数据缺失时测试应当报错，
            不应 skip —— 跳过的测试不算验证。
    """
    import numpy as np

    root = Path(golden_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"golden 目录不存在：{root}。先在 H200 上跑 tools/export_golden.py"
        )

    files = sorted(root.glob(f"{op}.*.npz" if op else "*.npz"))
    if not files:
        raise FileNotFoundError(f"{root} 下没有匹配的 golden 数据（op={op}）")

    for path in files:
        op_name, index, _ = path.name.rsplit(".", 2)
        with np.load(path, allow_pickle=False) as data:
            case = Case(op=op_name, index=int(index), path=path)
            for key in data.files:
                section, _, field_name = key.partition("__")
                if field_name == "__scalars__":
                    if section == "in":
                        case.scalars = json.loads(str(data[key]))
                    continue
                if section == "in":
                    case.inputs[field_name] = data[key]
                elif section == "out":
                    case.outputs[field_name] = data[key]
                elif section == "ret":
                    case.returns.append(data[key])
            yield case


def compare(actual: Any, expected: Any, *, name: str, gradient: bool = False) -> None:
    """比对单个张量，不一致时抛 AssertionError 并带上最大误差。

    Args:
        actual: 本后端算出的结果。
        expected: golden 数据。
        name: 出错信息里显示的字段名。
        gradient: 梯度用更松的容差。

    Raises:
        AssertionError: 超出容差。
    """
    import numpy as np

    tol = GRADIENT_TOL if gradient else FORWARD_TOL
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)

    if actual_np.shape != expected_np.shape:
        raise AssertionError(
            f"{name} 形状不一致：本后端 {actual_np.shape}，golden {expected_np.shape}"
        )

    if np.allclose(actual_np, expected_np, equal_nan=True, **tol):
        return

    diff = np.abs(actual_np.astype(np.float64) - expected_np.astype(np.float64))
    allowed = tol["atol"] + tol["rtol"] * np.abs(expected_np.astype(np.float64))
    # 报最违反容差的元素（误差/允许值最大），而不是绝对误差最大的元素：
    # 后者在大数值张量里往往其实在容差内，会误导排查方向。
    ratio = np.where(np.isfinite(diff), diff / np.maximum(allowed, np.finfo(np.float64).tiny), 0.0)
    worst = int(np.nanargmax(ratio))
    n_bad = int(np.count_nonzero(ratio > 1.0))
    raise AssertionError(
        f"{name} 超出容差（rtol={tol['rtol']}, atol={tol['atol']}）："
        f"{n_bad}/{diff.size} 个元素越界；最严重的在平铺索引 {worst}，"
        f"本后端 {actual_np.flat[worst]!r}，golden {expected_np.flat[worst]!r}，"
        f"误差 {diff.flat[worst]:.3e} 是允许值的 {ratio.flat[worst]:.1f} 倍；"
        f"最大绝对误差 {np.nanmax(diff):.3e}。不要放宽容差了事，先查清原因。"
    )
