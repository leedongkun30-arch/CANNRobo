# SPDX-License-Identifier: Apache-2.0
"""把 cuRobo 的 CUDA 后端派发层替换成可移植后端。

上游 ``curobo._src.curobolib.backends`` 用模块级 ``__getattr__`` 返回 lazy proxy，
proxy 存在模块的 ``_PROXIES`` 字典里。我们把字典里的条目换掉，上游和 CANNRobo 通过
该包导入的算子（如 ``kinematics``）就会使用我们的实现。

必须在 cuRobo 的任何功能模块被导入**之前**调用 :func:`install`，
否则已经绑定到 proxy 的模块不会更新。

有一个例外：时间最优重定时的后端模块 ``cuda_core_backend.trajectory_timeopt`` 不在
proxy 列表里，上游的 ``motion/motion_trajectory_timeopt.py`` 与
``trajectory/trajectory_spline.py`` 直接按完整路径 import 它。对这种模块我们把
``sys.modules`` 里的对应条目预先指向自己的实现（见 :data:`DIRECT_IMPORT_MODULES`），
后续的 ``import`` 就会命中我们的模块而不会去加载上游那份（它顶层 ``from cuda.core import``）。

派发层之外的 CUDA 假设（``DeviceCfg`` 默认设备、``torch.cuda`` 流/事件/graph 等）
由 :mod:`cannrobo.compat` 在 :func:`install` 末尾按目标设备处理。
"""

from __future__ import annotations

import importlib
import sys

#: 上游 backends 包里的子模块名，顺序无关。
MODULE_NAMES = (
    "dynamics",
    "geometry",
    "kinematics",
    "optimization",
    "pba",
    "trajectory",
    "trajectory_seed_fitter",
)

#: 上游**不**走 lazy proxy、而是被直接 ``import`` 的后端模块名。
#: 这些模块在 proxy 字典里没有条目，所以换字典对它们无效；:func:`install` 改为把
#: ``sys.modules["<上游 cuda_core_backend 包>.<name>"]`` 指向实现包里的同名模块，
#: 并挂到上游包的属性上，``from ... import name`` 与 ``import ....name`` 两种写法都会命中。
#: 代价是必须赶在上游第一次 import 它之前注入，和 proxy 的时序要求一致。
DIRECT_IMPORT_MODULES = ("trajectory_timeopt",)

#: 上游 CUDA 后端实现包的完整路径，:data:`DIRECT_IMPORT_MODULES` 的注入点。
UPSTREAM_BACKEND_PACKAGE = "curobo._src.curobolib.backends.cuda_core_backend"

#: 可选后端 -> 实现包的导入路径。
BACKENDS = {
    "torch_ref": "cannrobo.backends.torch_ref",
    "mps": "cannrobo.backends.mps",
    "ascend": "cannrobo.backends.ascend",
}

_installed: str | None = None


def installed() -> str | None:
    """返回当前已注入的后端名，未注入则返回 ``None``。"""
    return _installed


def install(backend: str) -> None:
    """把 ``backend`` 注入上游的 backends 派发层。

    Args:
        backend: :data:`BACKENDS` 中的键名。

    Raises:
        ValueError: 后端名未知。
        RuntimeError: cuRobo 的功能模块已经导入，注入会失效。
    """
    global _installed

    if backend not in BACKENDS:
        raise ValueError(f"未知后端 {backend!r}，可选：{sorted(BACKENDS)}")

    # 上游 cuda_ops 一旦导入就已经绑定了 proxy 对象，这时候再换字典没用。
    if "curobo._src.curobolib.cuda_ops.kinematics" in sys.modules:
        raise RuntimeError(
            "curobo 的算子模块已经导入，install() 必须在导入 cannrobo 功能模块之前调用"
        )
    # 直接 import 的模块同理：上游那份一旦进了 sys.modules（或已被调用方绑定），再替换也没用。
    for name in DIRECT_IMPORT_MODULES:
        existing = sys.modules.get(f"{UPSTREAM_BACKEND_PACKAGE}.{name}")
        if existing is not None and not existing.__name__.startswith("cannrobo."):
            raise RuntimeError(
                f"上游 {UPSTREAM_BACKEND_PACKAGE}.{name} 已经导入，"
                "install() 必须在导入 cannrobo 功能模块之前调用"
            )

    upstream = importlib.import_module("curobo._src.curobolib.backends")
    impl = importlib.import_module(BACKENDS[backend])

    proxies = getattr(upstream, "_PROXIES", None)
    if proxies is None:
        raise RuntimeError(
            "上游 backends 模块没有 _PROXIES，派发层结构可能已变更，"
            "请检查 docs/architecture.md 里记录的上游 commit"
        )

    for name in MODULE_NAMES:
        proxies[name] = importlib.import_module(f"{impl.__name__}.{name}")

    # 上游 cuda_core_backend 包的 __init__ 是空的，导入它不会碰 cuda.core。
    package = importlib.import_module(UPSTREAM_BACKEND_PACKAGE)
    for name in DIRECT_IMPORT_MODULES:
        module = importlib.import_module(f"{impl.__name__}.{name}")
        sys.modules[f"{UPSTREAM_BACKEND_PACKAGE}.{name}"] = module
        setattr(package, name, module)

    _installed = backend

    # 派发层换好之后，再处理上游派发层之外的 CUDA 假设（DeviceCfg 默认设备、
    # 流/事件/graph 工具函数等）。目标设备是 cuda 时 compat.apply 是 no-op。
    # 延迟导入：cannrobo/__init__.py 反过来依赖本模块，避免循环导入。
    from cannrobo import compat, resolve_device

    compat.apply(resolve_device(backend))
