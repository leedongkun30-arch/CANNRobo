# SPDX-License-Identifier: Apache-2.0
"""CANNRobo 为昇腾 NPU、Apple Silicon 和 CPU 提供运动规划算子。

典型用法（必须在导入 cannrobo 功能模块之前注入后端）::

    import cannrobo
    cannrobo.install("ascend")

    from cannrobo.motion_planner import MotionPlanner  # 之后才导入

:func:`install` 除了替换算子派发层，还会通过 :mod:`cannrobo.compat` 处理上游
派发层之外的 CUDA 假设（``DeviceCfg`` 默认设备、``torch.cuda`` 流/事件/graph 等）；
目标设备是 CUDA 时这部分是 no-op。
"""

from importlib import import_module

from ._aliases import MODULES as _MODULES
from .backends import BACKENDS, install, installed

__all__ = ["BACKENDS", "__version__", "compat", "install", "installed", "resolve_device"]
__version__ = "0.0.1"


def resolve_device(backend: str | None = None):
    """返回 ``backend`` 对应的 torch device。

    Args:
        backend: 后端名，``None`` 时取当前已注入的后端。

    Returns:
        torch.device: ``mps`` -> mps，``ascend`` -> npu，其余 -> cpu。

    Raises:
        RuntimeError: 对应设备不可用。
    """
    import torch

    name = backend or installed() or "torch_ref"

    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS 不可用，检查 macOS 和 PyTorch 版本")
        return torch.device("mps")

    if name == "ascend":
        # torch_npu 要先导入才会注册 npu 设备与 torch.npu 命名空间（部分镜像靠 .pth
        # 自动导入，不能依赖）。导不进来就当成 NPU 不可用。
        try:
            import_module("torch_npu")
        except ImportError:
            pass
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            raise RuntimeError("NPU 不可用，检查 CANN 和 torch_npu 是否装好")
        return torch.device("npu")

    return torch.device("cpu")


def __getattr__(name: str):
    if name in _MODULES:
        return import_module(f"{__name__}.{name}")
    if name == "compat":
        return import_module("cannrobo.compat")
    if name == "upstream":
        # 机器人资源和 golden 版本信息属于上游发行包。
        return import_module("curobo")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
