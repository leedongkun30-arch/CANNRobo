# SPDX-License-Identifier: Apache-2.0
"""Metal 自定义 kernel 的公共载入层（Phase 2 后半）。

每个热点算子的 MSL 源码放在本包下各自的模块里（如 ``metal/lbfgs.py``），通过
:func:`load_library` 编译并按 ``(名字, 源码内容)`` 缓存。只在 ``torch.backends.mps``
可用且 ``torch.mps.compile_shader`` 存在时可用；cpu / cuda 设备仍走各自的 torch 实现，
调用方用 :func:`is_available` 与张量设备决定分派。

约定：
- kernel 用 fp32，buffer 布局与调用方的 ``contiguous()`` 张量一致，形状经 ``uint`` 常量
  buffer 传入，不在 MSL 里硬编码机器人常数。
- 需要与 golden 逐位对齐的累加链在 MSL 里显式写 ``fma``，与 nvcc 的收缩规则一致。
"""

from __future__ import annotations

from typing import Any

import torch

_LIBRARIES: dict[tuple[str, str], Any] = {}


def is_available() -> bool:
    """当前环境能否编译并运行 Metal kernel。"""
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()) and hasattr(
        torch.mps, "compile_shader"
    )


def load_library(name: str, source: str) -> Any:
    """编译一段 MSL 源码，按 (name, 源码内容) 缓存已编译的库。

    Args:
        name: 库名，只用于缓存键与错误信息。
        source: 完整 MSL 源码（含 ``#include <metal_stdlib>``）。

    Returns:
        ``torch.mps.compile_shader`` 返回的库对象，kernel 以属性形式调用。

    Raises:
        RuntimeError: Metal 不可用。
    """
    if not is_available():
        raise RuntimeError("Metal kernel 不可用：需要 MPS 设备与 torch.mps.compile_shader")
    key = (name, source)
    library = _LIBRARIES.get(key)
    if library is None:
        library = torch.mps.compile_shader(source)
        _LIBRARIES[key] = library
    return library
