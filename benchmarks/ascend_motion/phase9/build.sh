#!/usr/bin/env bash
set -euo pipefail
cd /workspace/phase9/src
g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC franka_geometry.cpp -o runtime/libfranka_geometry.so
g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC runtime/cpp/deep.cpp -o deep.so
python3 - <<'PY'
from pathlib import Path
import subprocess
import sysconfig

import torch
import torch_npu
from torch.utils import cpp_extension

toolkit = Path("/usr/local/Ascend/ascend-toolkit/latest")
backend = Path(torch_npu.__file__).parent
includes = [toolkit / "include", toolkit / "include/super_kernel", backend / "include",
            sysconfig.get_path("include"), *cpp_extension.include_paths()]
libs = [*cpp_extension.library_paths(), backend / "lib", toolkit / "lib64"]
for name in ("p6a_cpp_trajopt", "p7a_cpp_prm", "p6b_cpp_direct", "p8b_wave"):
    output = Path("runtime") if name in ("p6a_cpp_trajopt", "p7a_cpp_prm") else Path(".")
    flags = ["-ffp-contract=off"] if name == "p8b_wave" else []
    if output == Path("."):
        flags.append("-fvisibility=hidden")
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC", *flags,
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        *(f"-I{p}" for p in includes), f"runtime/cpp/{name}.cpp",
        "-o", str(output / f"{name}.so"), *(f"-L{p}" for p in libs),
        *(f"-Wl,-rpath,{p}" for p in libs),
        "-ltorch", "-ltorch_cpu", "-ltorch_python", "-lc10", "-ltorch_npu", "-lascendcl",
    ], check=True)
PY
