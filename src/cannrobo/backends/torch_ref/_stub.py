# SPDX-License-Identifier: Apache-2.0
"""未实现算子的占位实现。"""

from __future__ import annotations


def not_implemented(name: str, phase: str) -> None:
    """抛出带有计划指引的 NotImplementedError。

    Args:
        name: 算子名。
        phase: docs/PLAN.md 里负责该算子的阶段。
    """
    raise NotImplementedError(
        f"{name} 尚未在 torch_ref 后端实现（{phase}）。"
        " 进度见 docs/kernel-inventory.md，实现顺序见 docs/PLAN.md。"
    )
