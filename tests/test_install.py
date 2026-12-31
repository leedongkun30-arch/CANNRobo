# SPDX-License-Identifier: Apache-2.0
"""后端注入和导入兼容性自检。功能模块测试需要上游 cuRobo，无需 golden 数据。"""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

import cannrobo
from cannrobo.backends import DIRECT_IMPORT_MODULES, MODULE_NAMES, UPSTREAM_BACKEND_PACKAGE


def test_implementation_modules_use_cannrobo() -> None:
    """本地实现由 cannrobo 加载，使用同一份后端和 PyPTO 注册表。"""
    script = """
from importlib import import_module
import sys

import cannrobo

assert 'curobo' not in sys.modules
for suffix in ('backends', 'backends.torch_ref.geometry', 'pypto.optimization',
               'metal.cost', 'golden.compare', 'compat', 'npugraph'):
    name = f'cannrobo.{suffix}'
    module = import_module(name)
    assert module.__spec__.name == module.__name__ == name
assert cannrobo.pypto.REGISTRY['line_search'][0] is cannrobo.pypto.optimization._build
cannrobo.install('torch_ref')
assert cannrobo.backends.installed() == 'torch_ref'
assert cannrobo.BACKENDS['torch_ref'] == 'cannrobo.backends.torch_ref'
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_dispatch_switches(monkeypatch) -> None:
    """模块导入后可以开关派发，取消设置后恢复默认值。"""
    from types import SimpleNamespace

    from cannrobo import ascend_ac, pypto
    from cannrobo.metal import cost

    npu = SimpleNamespace(device=SimpleNamespace(type="npu"))
    for key, module, enabled in [
        ("CANNROBO_ASCEND_AC", ascend_ac, lambda: ascend_ac.should_dispatch(npu)),
        ("CANNROBO_PYPTO", pypto, lambda: pypto.should_dispatch(npu)),
        ("CANNROBO_METAL_COST", cost, cost.is_enabled),
    ]:
        monkeypatch.setattr(module, "is_available", lambda: True)
        monkeypatch.setenv(key, "0")
        assert not enabled(), key
        monkeypatch.setenv(key, "1")
        assert enabled(), key
        monkeypatch.delenv(key)
        assert enabled(), key


def test_functional_modules_share_upstream_identity() -> None:
    """新入口延迟导入，并复用同一份类、运行时和上游模块元数据。"""
    script = """
import sys
before = set(sys.modules)
import cannrobo

assert not {'torch', 'curobo', 'cannrobo.compat'} & (set(sys.modules) - before)
cannrobo.install('torch_ref')
from cannrobo.kinematics import Kinematics
from cannrobo import types
import cannrobo.motion_planner as planner
import cannrobo._src.runtime as runtime

assert cannrobo.upstream is sys.modules['curobo']
assert Kinematics is sys.modules['curobo.kinematics'].Kinematics
assert types is sys.modules['curobo.types']
assert types.DeviceCfg is sys.modules['curobo._src.types.device_cfg'].DeviceCfg
assert planner is sys.modules['curobo.motion_planner']
assert planner.__spec__.name == planner.__name__ == 'curobo.motion_planner'
assert runtime is sys.modules['curobo._src.runtime']
assert 'cuda.core' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError, match="未知后端"):
        cannrobo.install("cuda")


@pytest.mark.parametrize("backend", ["torch_ref", "mps", "ascend"])
def test_backend_exposes_all_modules(backend: str) -> None:
    """每个后端都要提供上游派发层需要的 7 个子模块，以及直接 import 的模块。"""
    package = cannrobo.BACKENDS[backend]
    for name in MODULE_NAMES + DIRECT_IMPORT_MODULES:
        importlib.import_module(f"{package}.{name}")


def _device_available(backend: str) -> bool:
    """``install(backend)`` 需要的设备在本机是否存在。

    ``install()`` 会调 :func:`cannrobo.resolve_device`，设备不在就按设计报错，
    所以注入测试只能在有对应设备的机器上跑：Mac 上是 ``mps``，昇腾机上是 ``ascend``。
    """
    import torch

    if backend == "mps":
        return torch.backends.mps.is_available()
    if backend == "ascend":
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return False
        npu = getattr(torch, "npu", None)
        return npu is not None and npu.is_available()
    return True


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(
                not _device_available(name),
                reason=f"本机没有 {name} 对应的设备，install() 会按设计报错（硬件条件）",
            ),
        )
        for name in ("torch_ref", "mps", "ascend")
    ],
)
def test_direct_import_modules_injected(backend: str) -> None:
    """install() 之后，上游两种 import 写法拿到的 trajectory_timeopt 都是我们的模块。

    在子进程里跑：注入必须发生在导入 cannrobo 功能模块之前，当前进程里其它测试可能已经导过。
    """
    script = "\n".join(
        [
            "import sys",
            "import cannrobo",
            "assert 'cannrobo.compat' not in sys.modules",
            "assert 'curobo' not in sys.modules",
            f"cannrobo.install({backend!r})",
            f"assert cannrobo.installed() == {backend!r}",
            f"from {UPSTREAM_BACKEND_PACKAGE} import trajectory_timeopt as a",
            f"import {UPSTREAM_BACKEND_PACKAGE}.trajectory_timeopt as b",
            "assert a is b, (a, b)",
            f"assert a.__name__ == '{cannrobo.BACKENDS[backend]}.trajectory_timeopt', a.__name__",
            "import cannrobo._src.trajectory.trajectory_spline as spline",
            "assert spline is sys.modules['curobo._src.trajectory.trajectory_spline']",
            "from cannrobo._src.curobolib.backends.cuda_core_backend import trajectory_timeopt",
            "assert trajectory_timeopt is a",
            "assert 'cuda.core' not in sys.modules",
        ]
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_install_rejects_already_imported_upstream_module() -> None:
    """上游 trajectory_timeopt 已经进了 sys.modules 时 install() 必须报错而不是静默失效。"""
    script = "\n".join(
        [
            "import sys, types, pytest",
            "import cannrobo",
            f"name = '{UPSTREAM_BACKEND_PACKAGE}.trajectory_timeopt'",
            "sys.modules[name] = types.ModuleType(name)",
            "with pytest.raises(RuntimeError, match='已经导入'):",
            "    cannrobo.install('torch_ref')",
        ]
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_stub_error_points_at_plan() -> None:
    """未实现的算子要给出明确的下一步指引，而不是裸 NotImplementedError。"""
    from cannrobo.backends.torch_ref import pba

    with pytest.raises(NotImplementedError, match="docs/PLAN.md"):
        pba.launch_pba3d()
