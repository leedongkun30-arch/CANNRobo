# SPDX-License-Identifier: Apache-2.0
"""原生 CANN Ascend C（``bisheng``）算子载入、编译缓存与分派层（昇腾 NPU）。

本包面向标准 CANN 9.2+ 工具链与 ``torch_npu`` 环境，**不依赖** ``pypto_pro``：
直接调用 CANN 自带的 ``bisheng`` 编译器将自包含 Ascend C 源码编成共享库并按源码
SHA-256 哈希落盘缓存（源码任何改动都会生成新的缓存文件名，不存在按符号名复用的旧二进制陷阱）。

约定：

- 仅在 ``npu`` 设备、检测到可用 ``bisheng`` 与 Ascend C 头文件，且未通过
  ``CANNROBO_ASCEND_AC=0`` 关闭时启用分派；
- ``CANNROBO_ASCEND_AC_CACHE_DIR`` 指定缓存根目录，``CANNROBO_ASCEND_AC_RNEA=0`` 单独关闭 RNEA；
- ``CANNROBO_ASCEND_AC_BACKEND`` 选择执行后端（``auto`` / ``simt`` / ``vec``；``auto`` 在
  昇腾 950PR ``dav-3510`` 上默认使用实测最快的硬件 ``simt``，其他架构自动回退可移植 ``vec``）；
- cpu / mps / cuda 路径完全不受影响；
- 编译或启动失败直接抛错，不静默回退。
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

#: 已登记的 Ascend C 源码：名字 -> (源码字符串, 登记的 sha256 前 16 位)。
REGISTRY: dict[str, tuple[str, str]] = {}

_AVAILABLE: bool | None = None
_SO_CACHE: dict[str, ctypes.CDLL] = {}

#: 昇腾 950PR 的默认 ``bisheng`` 架构参数，可通过 ``CANNROBO_ASCEND_AC_SOC`` 覆盖。
DEFAULT_NPU_ARCH = "dav-3510"

#: 执行后端选项：``auto`` 在 950PR 上默认选最快的硬件 ``simt``，其他架构回退到可移植 ``vec``。
SUPPORTED_BACKENDS = ("auto", "simt", "vec")
DEFAULT_BACKEND = "simt"
_SIMT_ARCHS = ("dav-3510",)


def target_arch(arch: str | None = None) -> str:
    """解析目标 NPU 编译架构（默认 ``dav-3510``）。"""
    return (
        arch
        or os.getenv("CANNROBO_ASCEND_AC_SOC")
        or os.getenv("CANNROBO_ASCEND_ARCH")
        or DEFAULT_NPU_ARCH
    )


def resolve_backend(backend: str | None = None, *, arch: str | None = None) -> str:
    """解析 Ascend C 执行后端（``simt`` 或 ``vec``）。

    优先级：显式参数 ``backend`` > 环境变量 ``CANNROBO_ASCEND_AC_BACKEND`` > ``"auto"``。
    ``"auto"`` 在昇腾 950PR（``dav-3510``）上选择实测最快的硬件 ``simt``，
    在其他架构上自动回退到标准可移植 Vector SIMD（``vec``）。
    """
    raw = os.getenv("CANNROBO_ASCEND_AC_BACKEND", "auto") if backend is None else backend
    choice = raw.strip().lower()
    if choice not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"不支持的 Ascend C 后端 {raw!r}，可选：{', '.join(SUPPORTED_BACKENDS)}"
        )
    npu_arch = target_arch(arch)
    if choice == "auto":
        return DEFAULT_BACKEND if npu_arch in _SIMT_ARCHS else "vec"
    if choice == "simt" and npu_arch not in _SIMT_ARCHS:
        raise ValueError(f"硬件 SIMT 后端仅支持 {_SIMT_ARCHS}，当前目标架构为 {npu_arch!r}")
    return choice


def source_sha(src: str) -> str:
    """返回 Ascend C 源码字符串的 sha256 前 16 位。"""
    return hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]


def register(name: str, src: str, recorded_sha: str) -> str:
    """登记一段 Ascend C 内核源码及其预期哈希，供构建期与单元测试校验。"""
    if name in REGISTRY and REGISTRY[name][0] != src:
        raise ValueError(f"Ascend C kernel {name!r} 重复注册且源码不同")
    REGISTRY[name] = (src, recorded_sha)
    return src


def assert_fresh(name: str) -> None:
    """校验已登记 Ascend C 源码的哈希与记录值一致。"""
    src, recorded = REGISTRY[name]
    actual = source_sha(src)
    if actual != recorded:
        raise RuntimeError(
            f"Ascend C kernel {name!r} 源码已变更但登记哈希未更新："
            f"登记 {recorded}，实际 {actual}。"
        )


def _find_cann_home() -> Path | None:
    """定位包含 ``include/ascendc`` 或 ``compiler/tikcpp`` 的 CANN 安装根目录。"""
    candidates: list[str] = []
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        val = os.getenv(env_key)
        if val:
            candidates.append(val)
    bisheng = shutil.which("bisheng")
    if bisheng:
        candidates.append(str(Path(bisheng).resolve().parent.parent))
    candidates.extend(
        (
            "/usr/local/Ascend/cann-9.2.0",
            "/usr/local/Ascend/cann",
            "/usr/local/Ascend/ascend-toolkit/latest",
        )
    )
    for raw in candidates:
        home = Path(raw)
        if (home / "include" / "ascendc").is_dir() or (home / "compiler" / "tikcpp").is_dir():
            return home
    return None


def is_available() -> bool:
    """当前进程能否编译并运行原生 CANN Ascend C 内核。"""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE

    _AVAILABLE = False
    try:
        import torch

        try:
            importlib.import_module("torch_npu")
        except ImportError:
            pass
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            return _AVAILABLE
        if shutil.which("bisheng") is None:
            return _AVAILABLE
        if _find_cann_home() is None:
            return _AVAILABLE
    except (ImportError, OSError, RuntimeError, AttributeError):
        return _AVAILABLE

    _AVAILABLE = True
    return _AVAILABLE


def should_dispatch(*tensors: Any) -> bool:
    """输入张量是否应分派到原生 Ascend C 内核。"""
    if os.getenv("CANNROBO_ASCEND_AC", "1") == "0":
        return False
    if not tensors or not is_available():
        return False
    return all(getattr(t, "device", None) is not None and t.device.type == "npu" for t in tensors)


def compile_kernel(
    name: str,
    src: str,
    *,
    arch: str | None = None,
    cache_dir: str | Path | None = None,
) -> ctypes.CDLL:
    """用 CANN ``bisheng`` 编译 Ascend C 源码并返回载入后的 ``CDLL``。

    编译产物按 ``(name, arch, sha256(src))`` 缓存于进程内存与磁盘目录中，
    关闭 FP 收缩（``-ffp-contract=off``）以保持与纯 FP32 参考实现一致。
    """
    bisheng = shutil.which("bisheng")
    if bisheng is None:
        raise RuntimeError("未找到 bisheng 编译器，无法编译 Ascend C 内核")
    home = _find_cann_home()
    if home is None:
        raise RuntimeError("未找到 CANN Ascend C 头文件目录（检查 ASCEND_HOME_PATH）")

    npu_arch = target_arch(arch)
    digest = hashlib.sha256(f"{npu_arch}\n{src}".encode()).hexdigest()[:16]
    cache_key = f"{name}_{npu_arch}_{digest}"
    loaded = _SO_CACHE.get(cache_key)
    if loaded is not None:
        return loaded

    cdir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(
            os.getenv("CANNROBO_ASCEND_AC_CACHE_DIR")
            or os.getenv("CANNROBO_ASCEND_AC_CACHE")
            or tempfile.gettempdir()
        )
        / "cannrobo_ascend_ac"
    )
    cdir.mkdir(parents=True, exist_ok=True)
    cpp_path = cdir / f"{cache_key}.cpp"
    so_path = cdir / f"{cache_key}.so"
    if not so_path.is_file():
        cpp_path.write_text(src, encoding="utf-8")
        include_dirs = [
            home / "include",
            home / "pkg_inc",
            home / "pkg_inc" / "runtime",
            home / "pkg_inc" / "profiling",
            home / "compiler" / "tikcpp" / "tikcfw" / "interface",
            home / "compiler" / "tikcpp" / "tikcfw" / "impl",
            home / "compiler" / "tikcpp" / "tikcfw" / "inner_interface",
            home / "include" / "ascendc",
        ]
        inc_flags = [f"-I{d}" for d in include_dirs if d.is_dir()]
        tmp_so = cdir / f"{cache_key}.{os.getpid()}.tmp.so"
        cmd = [
            bisheng,
            f"--npu-arch={npu_arch}",
            "-fPIC",
            "-shared",
            "-xasc",
            "-DREGISTER_BASE",
            "-O3",
            "-std=c++17",
            "-ffp-contract=off",
            "-mllvm",
            "-cce-aicore-stack-size=0x8000",
            "-mllvm",
            "-cce-aicore-function-stack-size=0x8000",
            "-mllvm",
            "-cce-aicore-record-overflow=false",
            "-mllvm",
            "-cce-aicore-addr-transform",
            "-mllvm",
            "-cce-aicore-dcci-insert-for-scalar=false",
            "--cce-auto-sync=off",
            *inc_flags,
            f"-L{home / 'lib64'}",
            "-lruntime",
            "-lascendcl",
            str(cpp_path),
            "-o",
            str(tmp_so),
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    _SO_CACHE[cache_key] = lib
    return lib


__all__ = [
    "DEFAULT_BACKEND",
    "DEFAULT_NPU_ARCH",
    "REGISTRY",
    "SUPPORTED_BACKENDS",
    "assert_fresh",
    "compile_kernel",
    "is_available",
    "register",
    "resolve_backend",
    "should_dispatch",
    "source_sha",
    "target_arch",
]
