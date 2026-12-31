# SPDX-License-Identifier: Apache-2.0
"""Levenberg-Marquardt 一步更新的 Metal kernel：**分解 + 两次回代 + 收尾，合成一个**。

替换 :func:`cannrobo.warp_ref.lm_step.lm_step` 里 ``torch.linalg.cholesky`` 之后的
整条链，和 :mod:`cannrobo.pypto.lm_solve`（昇腾版）同一个分解，逐句对应。

## 为什么要这个 kernel

``ik_batch_64x32`` 在 mps 上的不同步画像里，``LevenbergMarquardtStep.__call__``
占墙钟 **71.1%**（23.8 / 33.4 ms）。但账不在"派发条数"上——按语句拆开
（真实形状 ``n = 2048``、``r = 13``、``d = 7``，CPU 时间，取最小值）：

| 语句 | 派发 | CPU µs | 占比 |
|---|---:|---:|---:|
| ``J^T J``（bmm） | 7 | 42.0 | 4.4% |
| ``torch.eye`` | 1 | 3.0 | 0.3% |
| ``a = jtj + lam * eye`` | 3 | 8.5 | 0.9% |
| **``torch.linalg.cholesky``** | **2** | **567.4** | **59.3%** |
| 两次回代（展开版 56 个小算子） | 209 | 320.6 | 33.5% |
| 收尾 | 7 | 15.5 | 1.6% |

**两次派发花掉 567 µs**，因为 ``torch.linalg.cholesky`` 在 mps 上**会同步**：
它必须把 ``info`` 读回主机才能在非正定时抛 ``LinAlgError``。实测
``torch.linalg.cholesky_ex``（同样的 ``L``、逐位相同，但 ``info`` 留在设备上）
只要 **9.5 µs** CPU。同步之外它的 GPU 时间本身也不便宜：含同步量到
``n = 32`` 时 155 µs、``n = 2048`` 时 512 µs——**几乎不随批量变**，所以那是
一批小矩阵被拆成很多次提交，不是算力。

所以这里和昇腾那边是同一个结论、不同的病因：钱在**启动与同步**上，不在算力上，
唯一的路是把这一串收成一个 kernel。

## 设计说明

**工作单元**：**一个线程一个方程组**，和 :mod:`cannrobo.pypto.lm_solve` 一致。
真实规模是 2048 个 7 阶系统、每轮 16 次，并行度全部来自 ``n``。``dim`` 方向
（7）完全不并行：Cholesky 在 ``j`` 上本来就是串行的，摊到 lane 上只换来一堆
``threadgroup_barrier``。

**线程内是全展开的直线代码，因子留在寄存器里。** ``dim`` 是编译期常量，所以
:func:`_msl_source` **生成** MSL：``d{j}`` / ``l{i}_{j}`` 是 ``d(d+1)/2`` 个具名
标量，加 ``y{i}`` / ``x{i}``，``dim = 7`` 时 42 个活标量、一个循环都没有。
写成 ``for`` 加 ``float L[49]`` 也能编过，但运行期下标会把数组赶出寄存器
（Metal 的 ``thread`` 地址空间只在静态下标时才留在寄存器里），那正是
昇腾那版量过的反方向。生成的源码按 ``(名字, 源码内容)`` 缓存编译产物，
``dim`` 一台机器上只有一个值（``action_dim``），所以只编一份。

**不单独写 Cholesky kernel**：拆成几个等于把省下的启动费又花回去。

**不写 ``fma``。** 这里的 golden 是**纯 CPU torch**（LAPACK，不收缩），和
:mod:`cannrobo.metal.geometry` 同一个取舍：写成 ``fma`` 只会离 golden 更远。
``#pragma METAL fp math_mode(safe)`` 关掉快速数学，所以 ``a - l * l`` 不会被
编译器自己收缩成 fma。

⚠️ **与 torch 路径的一处行为差异**（和昇腾版同一条，记录在案，不是忘了判）：
``torch.linalg.cholesky`` 在矩阵非正定时**抛异常**，本 kernel 不抛——
``sqrt`` 对负数给 NaN，然后 NaN 一路传下去。这里 ``A = JᵀJ + λI``、``λ > 0``，
所以数学上必然正定；上游的 Warp tile 版同样不抛。

**只支持 fp32、连续张量、``dim <= MAX_DIM``**。不满足直接抛错，不静默回退——
是否该走本 kernel 由调用方用 :func:`should_dispatch` 与 ``dim`` 判断。

**验证边界**：Apple M5、macOS 26.7、PyTorch 2.15（``torch.mps.compile_shader``）。
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch

from cannrobo.metal import is_available, load_library

#: kernel 的派发次数，测试用来确认 mps 下没有静默走 torch 路径。
LAUNCH_COUNTS: dict[str, int] = {"lm_solve": 0}

#: 走本 kernel 的维数上限。展开量是 ``d³/6``、活标量约 ``d²/2``，``d`` 大了会溢出
#: 寄存器。LM 的 ``d`` 就是 ``action_dim``（franka 是 7）；取 8 与
#: :data:`cannrobo.pypto.lm_solve.MAX_DIM` 一致，好让两个后端的回退边界同形。
MAX_DIM = 8

#: 一个 threadgroup 的线程数。只影响占用率，不影响结果（线程之间无交互）。
#: 256 是 Apple GPU 上的常用宽度；``n`` 比它小时按 ``n`` 取。
GROUP_SIZE = 256


def is_enabled() -> bool:
    """Metal LM kernel 是否可用且未被 ``CANNROBO_METAL_LM=0`` 关闭。"""
    return os.getenv("CANNROBO_METAL_LM", "1") != "0" and is_available()


def should_dispatch(tensor: torch.Tensor) -> bool:
    """``tensor`` 在 mps 上且 Metal LM kernel 可用时返回 True。"""
    return tensor.device.type == "mps" and is_enabled()


def _msl_source(dim: int) -> str:
    """把 ``dim`` 阶的 "Cholesky + 前代 + 回代 + 收尾" 写成全展开的 MSL 直线代码。

    命名与 :mod:`cannrobo.pypto.lm_solve` 一致：``d{j}`` 是 ``L`` 的对角元，
    ``l{i}_{j}``（``i > j``）是下三角元，``y{i}`` 是前代结果，``x{i}`` 是 ``δ``。
    生成的每一行只依赖前面的行。
    """
    body: list[str] = []
    # A = L Lᵀ，逐列：先对角元，再该列的下三角元。读 A 的下三角（A 对称）。
    for j in range(dim):
        sub = "".join(f" - l{j}_{k} * l{j}_{k}" for k in range(j))
        body.append(f"const float d{j} = sqrt(A[{j * dim + j}]{sub});")
        for i in range(j + 1, dim):
            sub = "".join(f" - l{i}_{k} * l{j}_{k}" for k in range(j))
            body.append(f"const float l{i}_{j} = (A[{i * dim + j}]{sub}) / d{j};")
    # L y = -JᵀR（负号在这里吃掉，省一个 aten kernel）。
    for i in range(dim):
        sub = "".join(f" - l{i}_{k} * y{k}" for k in range(i))
        body.append(f"const float y{i} = (-g[{i}]{sub}) / d{i};")
    # Lᵀ δ = y，倒着解。
    for i in range(dim - 1, -1, -1):
        sub = "".join(f" - l{k}_{i} * x{k}" for k in range(i + 1, dim))
        body.append(f"const float x{i} = (y{i}{sub}) / d{i};")
    # 收尾：和上游 kernel 同一个表达式，累加顺序也一样。
    body.append("const float lam = lambda_damping[row];")
    for i in range(dim):
        body.append(f"out_pos[base + {i}] = joint_position_in[base + {i}] + x{i};")
    for i in range(dim):
        term = f"x{i} * (lam * x{i} - g[{i}])"
        body.append(f"float pred = {term};" if i == 0 else f"pred += {term};")
    body.append("out_pred[row] = 0.5f * pred;")

    inner = "\n".join(" " * 4 + line for line in body)
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "#pragma METAL fp math_mode(safe)\n"
        "\n"
        f"// dim = {dim}，全展开；一个线程一个方程组。\n"
        "kernel void lm_solve(\n"
        "    device float* out_pos [[buffer(0)]],\n"
        "    device float* out_pred [[buffer(1)]],\n"
        "    device const float* a [[buffer(2)]],\n"
        "    device const float* jt_error [[buffer(3)]],\n"
        "    device const float* lambda_damping [[buffer(4)]],\n"
        "    device const float* joint_position_in [[buffer(5)]],\n"
        "    constant uint& n [[buffer(6)]],\n"
        "    uint row [[thread_position_in_grid]])\n"
        "{\n"
        "    if (row >= n) {\n"
        "        return;\n"
        "    }\n"
        f"    const uint base = row * {dim}u;\n"
        f"    const device float* A = a + row * {dim * dim}u;\n"
        "    const device float* g = jt_error + base;\n"
        f"{inner}\n"
        "}\n"
    )


@lru_cache(maxsize=8)
def _library(dim: int):
    """按 ``dim`` 编译并缓存一份库（``load_library`` 另外按源码内容缓存）。"""
    return load_library(f"lm_solve_d{dim}", _msl_source(dim))


def _f32(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """fp32 连续输入；``compile_shader`` 不检查 dtype，必须在这里保证。"""
    if tensor.dtype != torch.float32:
        raise TypeError(f"Metal LM kernel 只支持 fp32，{name} 为 {tensor.dtype}")
    return tensor.contiguous()


def lm_solve_metal(
    a: torch.Tensor,
    jt_error: torch.Tensor,
    lambda_damping: torch.Tensor,
    joint_position_in: torch.Tensor,
    out_pos: torch.Tensor,
    out_pred: torch.Tensor,
) -> None:
    """一步 LM 更新：就地写 ``out_pos`` ``(n, dim)`` 与 ``out_pred`` ``(n,)``。

    ``a`` 是 ``(n, dim, dim)`` 的 ``JᵀJ + λI``（**不是**它的 Cholesky 因子——分解在
    kernel 里做）。形状语义见 :func:`cannrobo.warp_ref.lm_step.lm_step`。

    Raises:
        RuntimeError: Metal 不可用。
        ValueError: 形状不符，或 ``dim > MAX_DIM``。
        TypeError: 不是 fp32。
    """
    if not is_enabled():
        raise RuntimeError("Metal LM kernel 不可用")
    if a.ndim != 3 or a.shape[1] != a.shape[2]:
        raise ValueError(f"a 需要 (n, dim, dim)，实际 {tuple(a.shape)}")
    n, dim, _ = a.shape
    if dim > MAX_DIM:
        raise ValueError(f"Metal LM kernel 只支持 dim <= {MAX_DIM}，实际 {dim}")
    for name, tensor, shape in (
        ("jt_error", jt_error, (n, dim)),
        ("joint_position_in", joint_position_in, (n, dim)),
        ("out_pos", out_pos, (n, dim)),
        ("lambda_damping", lambda_damping, (n,)),
        ("out_pred", out_pred, (n,)),
    ):
        if tuple(tensor.shape) != shape:
            raise ValueError(f"{name} 需要 {shape}，实际 {tuple(tensor.shape)}")
    if n == 0:
        return
    if not out_pos.is_contiguous() or not out_pred.is_contiguous():
        raise ValueError("out_pos / out_pred 必须连续（kernel 原地写）")

    _library(dim).lm_solve(
        _f32(out_pos, "out_pos"),
        _f32(out_pred, "out_pred"),
        _f32(a, "a"),
        _f32(jt_error, "jt_error"),
        _f32(lambda_damping, "lambda_damping"),
        _f32(joint_position_in, "joint_position_in"),
        n,
        threads=n,
        group_size=min(GROUP_SIZE, n),
    )
    LAUNCH_COUNTS["lm_solve"] += 1


__all__ = [
    "GROUP_SIZE",
    "LAUNCH_COUNTS",
    "MAX_DIM",
    "is_enabled",
    "lm_solve_metal",
    "should_dispatch",
]
