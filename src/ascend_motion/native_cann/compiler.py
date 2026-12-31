# SPDX-License-Identifier: Apache-2.0
"""JIT compiler and ctypes loader for native CANN ``bisheng`` Ascend C kernels."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_ASCENDC_DIR = Path(__file__).resolve().parent / "ascendc"


def ascendc_source_path(filename: str) -> Path:
    """Return the path to a bundled Ascend C ``.cpp`` kernel source file."""
    return _ASCENDC_DIR / filename


def read_ascendc_source(filename: str) -> str:
    """Load the UTF-8 source of a bundled Ascend C kernel."""
    return ascendc_source_path(filename).read_text(encoding="utf-8")


def has_bisheng() -> bool:
    """Return True when the CANN ``bisheng`` Ascend C compiler is on PATH."""
    return shutil.which("bisheng") is not None


def _default_cache_dir() -> Path:
    env_dir = os.environ.get("ASCEND_MOTION_CANN_CACHE", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "ascendmotion_native_cann_ac"


def _resolve_cann_home() -> str:
    for key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH"):
        val = os.environ.get(key, "").strip()
        if val and Path(val).is_dir():
            return val
    for cand in ("/usr/local/Ascend/cann", "/usr/local/Ascend/cann-9.2.0"):
        if Path(cand).is_dir():
            return cand
    return "/usr/local/Ascend/cann-9.2.0"


def _build_bisheng_cmd(
    cpp_path: Path,
    so_path: Path,
    extra_flags: Sequence[str] = (),
) -> list[str]:
    home = _resolve_cann_home()
    try:
        import pypto_pro.runtime.compile_config as cc

        cfg = cc.get_jit_compile_config()
        arch_cands = [k for k in cfg.kernel_targets if "3510" in str(k)]
        if arch_cands:
            arch = arch_cands[0]
            tgt = cfg.kernel_targets[arch]["vec"]
            flags = cfg.build_bisheng_flags(
                toolkit_home=home,
                arch=arch,
                target=tgt,
                enable_print_debug=False,
            )
            llvm = cfg.build_llvm_args(arch)
            inc = cfg.runtime_include_flags(home)
            return [
                "bisheng",
                *flags,
                *extra_flags,
                *llvm,
                *inc,
                f"-I{home}/compiler/tikcpp/tikcfw/interface",
                f"-I{home}/compiler/tikcpp/tikcfw/impl",
                f"-I{home}/compiler/tikcpp/tikcfw/inner_interface",
                f"-I{home}/include/ascendc",
                f"-L{home}/lib64",
                "-lruntime",
                "-lascendcl",
                str(cpp_path),
                "-o",
                str(so_path),
            ]
    except (ImportError, RuntimeError, AttributeError, KeyError):
        pass

    npu_arch = (
        os.environ.get("ASCEND_MOTION_NPU_ARCH", "").strip()
        or os.environ.get("CANNROBO_ASCEND_AC_SOC", "").strip()
        or "dav-3510"
    )
    home_p = Path(home)
    include_dirs = [
        home_p / "include",
        home_p / "pkg_inc",
        home_p / "pkg_inc" / "runtime",
        home_p / "pkg_inc" / "profiling",
        home_p / "compiler" / "tikcpp" / "tikcfw" / "interface",
        home_p / "compiler" / "tikcpp" / "tikcfw" / "impl",
        home_p / "compiler" / "tikcpp" / "tikcfw" / "inner_interface",
        home_p / "include" / "ascendc",
    ]
    inc_flags = [f"-I{d}" for d in include_dirs if d.is_dir()]
    return [
        "bisheng",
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
        *extra_flags,
        *inc_flags,
        f"-L{home_p / 'lib64'}",
        "-lruntime",
        "-lascendcl",
        str(cpp_path),
        "-o",
        str(so_path),
    ]


def compile_ascendc_so(
    name: str,
    src: str,
    *,
    extra_flags: Sequence[str] = (),
    cache_dir: Path | str | None = None,
) -> ctypes.CDLL | None:
    """Compile an Ascend C kernel source into a cached shared library.

    Returns ``None`` when ``bisheng`` is unavailable on the current host.
    """
    if not has_bisheng():
        return None
    flag_sig = "|".join(extra_flags)
    hsh = hashlib.sha256(f"{src}\n//{flag_sig}".encode()).hexdigest()[:16]
    cache_key = f"{name}_{hsh}"
    cached = _LIB_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    cpp_path = cdir / f"{cache_key}.cpp"
    so_path = cdir / f"{cache_key}.so"
    if not so_path.exists():
        tmp_cpp = cdir / f".{cache_key}.{os.getpid()}.cpp"
        tmp_so = cdir / f".{cache_key}.{os.getpid()}.so"
        tmp_cpp.write_text(src, encoding="utf-8")
        cmd = _build_bisheng_cmd(tmp_cpp, tmp_so, extra_flags=extra_flags)
        subprocess.run(cmd, check=True)
        os.replace(tmp_cpp, cpp_path)
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    _LIB_CACHE[cache_key] = lib
    return lib


def compile_bundled_ascendc(
    filename: str,
    *,
    extra_flags: Sequence[str] = (),
    cache_dir: Path | str | None = None,
) -> ctypes.CDLL | None:
    """Compile a bundled ``.cpp`` kernel from ``native_cann/ascendc/``."""
    stem = Path(filename).stem
    return compile_ascendc_so(
        stem,
        read_ascendc_source(filename),
        extra_flags=extra_flags,
        cache_dir=cache_dir,
    )


def npu_stream_ptr(device) -> ctypes.c_void_p:
    """Return the active NPU stream handle (NPUGraph-capture compatible)."""
    import torch

    return ctypes.c_void_p(int(torch.npu.current_stream(device).npu_stream))


__all__ = [
    "ascendc_source_path",
    "compile_ascendc_so",
    "compile_bundled_ascendc",
    "has_bisheng",
    "npu_stream_ptr",
    "read_ascendc_source",
]
