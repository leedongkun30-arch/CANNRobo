# SPDX-License-Identifier: Apache-2.0
"""timeopt 重定时求解器与采样的 PyPTO-Pro 公共层（仅 npu 设备）。

本文件**没有** ``@pl.jit``：它只放分派表与各 kernel 模块共用的主机侧工具
（暂存 buffer、张量检查、worker 数、形状标签）。每个 kernel 自己一个 ``timeopt_*.py``
（lint 规则 PL02：一个入口文件只许一个 ``@pl.jit``）。

## 已经 kernel 化的（按 docs/pypto-notes.md 的优先级）

| kernel | 工作单元与线程分配 | items |
|---|---|---|
| ``assemble`` | 一个 ``(batch, tile)``，线程内串行扫 64 条记录 × 4 个 family | ``B × tiles`` |
| ``affine`` | 同上 | ``B × tiles`` |
| ``bounds`` | 32 个线程分摊一个 tile 的记录与步长归约 | ``B × tiles`` |
| ``factor_reduce`` | 一个带状 Hessian 元素、梯度分量或迭代有效位，保持 32 lane 求和顺序 | ``B × 161`` |
| ``factor`` | 一条轨迹，线程内串行走完 32 个主元的带状 Cholesky 与前代/回代 | ``B`` |
| ``correct`` | 一条轨迹，复用 ``factor`` 的带状因子再解一次 | ``B`` |
| ``correct_reduce`` | 一个 ``(batch, slot)``，slot<32 归约右端、slot==32 归约矩与步长 | ``B × 33`` |
| ``search_bounds`` | 一条轨迹的原始和对偶步长上界 | ``B`` |
| ``search`` | 16 个线程共享一个 ``(batch, tile, 候选组)`` | ``B × tiles × groups`` |
| ``accept`` | 一条轨迹一个 32 线程 block，代价仍按原顺序累加 | ``B`` |

``assemble`` 和 ``affine`` 的 tile 内归约（CUDA 用 256 线程的 shuffle 树）在这里变成**线程内串行累加**：950PR 没有
lane shift 指令、跨 lane 搬数据 15–20 ns 而算术 0.3 ns，log 深度归约实测比串行更慢
（见 ``docs/pypto-notes.md`` §4.2）。并行度全部来自 ``batch × tile`` 这两个独立轴。
代价是求和顺序与 CUDA 的树不同（ulp 量级，实测见 §12）。

## 数值

fp32。**CCE 无条件把 ``a * b + c`` 收缩成 fma**（探针实测：``a*b+c`` 与
``pl.simt.fma(a,b,c)`` 在 4096 个随机样本上逐位相同），和上游 nvcc 的
``--fmad=true`` 一致。所以本组 kernel 一律用显式 ``pl.simt.fma`` 写乘加链——不是为了
"打开" fma（关不掉），而是为了**钉死哪一个乘积被融合**：同一条
``a0*y0 + a1*y1`` 编译器可以融合任意一侧，显式写出来才能和 ``torch_ref``
（以及 golden）的结合顺序对齐。

``fmaxf`` / ``fminf`` 的 NaN 语义（一侧 NaN 取另一侧）不能写成 ``pl.simt.max``
（它要求两侧同 dtype，配不上字面量），也不能写成 ``if a < b``（NaN 比较全假，
方向会错）。统一写成"先把结果设成字面量那一侧，再用 ``>=`` / ``<=`` 覆盖"：

```python
safe = 1e-12
if slack >= 1e-12:        # slack 是 NaN 时不成立 -> safe 保持 1e-12，同 fmaxf
    safe = slack
```

⚠️ **本文件以及 ``timeopt_*.py`` / ``seed_fitter_*.py`` 都不能加
``from __future__ import annotations``**：PEP 563 把形参注解变成字符串，``@pl.jit``
解析不出 ``pl.Tensor[...]``，于是静默退化成返回原始 Python 函数。

**验证边界**：pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR、Python 3.12.13、
torch 2.12.0 + torch_npu 2.12.0。
"""

import math
from functools import lru_cache

import torch

from cannrobo import pypto

#: ``timeopt_common.cuh`` 的编译期常量，主机侧也要用。
THREADS_CUDA = 256
RECORDS_PER_TILE = 64
CONTROLS = 32
PARTIALS_PER_TILE = 16
LINE_SEARCH_STEPS = 8
CONSTRAINTS_PER_RECORD = 7
BAND = 4

#: ``FusedState`` 的 float 偏移（与 ``torch_ref.timeopt_solver._StateOffset`` 一致）。
F_SPEED_SCALE = 0
F_FIXED_CONTROLS = 1
F_BEST_COST = 2
F_PRIMAL_STEP = 3
F_DUAL_STEP = 4
F_ACCEPTED = 5
F_ITERATION_VALID = 6
F_NUMERICAL_OK = 7
F_GAP = 9
F_CENTERING = 10
F_CONTROLS = 16
F_BEST_CONTROLS = 48
F_GRADIENT = 80
F_DIAGONAL_SCALE = 112
F_PREDICTOR = 144
F_CORRECTOR = 176
F_FACTOR = 208
F_SIZE = 336

#: 启动计数（按 kernel 名），测试与基准据此确认确实走了 PyPTO。
STATS = {
    "assemble": 0,
    "affine": 0,
    "bounds": 0,
    "factor_reduce": 0,
    "factor": 0,
    "correct": 0,
    "correct_reduce": 0,
    "search_bounds": 0,
    "search": 0,
    "accept": 0,
    "sample": 0,
    "seed_fitter_irls": 0,
}

#: 已经 kernel 化的求解器 kernel 名 -> 模块名。其余 kernel 仍走 torch_ref。
_MODULES = {
    "assemble": "timeopt_assemble",
    "affine": "timeopt_affine",
    "bounds": "timeopt_bounds",
    "factor_reduce": "timeopt_factor_reduce",
    "factor": "timeopt_factor",
    "correct": "timeopt_correct",
    "correct_reduce": "timeopt_correct_reduce",
    "search_bounds": "timeopt_search_bounds",
    "search": "timeopt_search",
    "accept": "timeopt_accept",
}

#: 已载入的 kernel 模块（避免每次调用都走 ``importlib``）。
_LOADED = {}


def kernel_names():
    """已经 kernel 化的求解器 kernel 名集合（``torch_ref`` 的分派表据此判断）。"""
    return frozenset(_MODULES)


def launch(name, *arguments):
    """按 kernel 名分派到对应模块的 ``launch``，原地写入传入的张量。

    Args:
        name: 上游 ``_launch`` 的 kernel 名，必须在 :func:`kernel_names` 里。
        *arguments: 与 ``torch_ref.timeopt_solver`` 的 ``_kernel_<name>``
            去掉首个 ``grid`` 之后完全相同的位置参数。

    Raises:
        KeyError: 这个 kernel 还没有 PyPTO 实现。
        RuntimeError: PyPTO 不可用，或张量不满足 npu / dtype / 连续 / 形状要求。
    """
    module = _LOADED.get(name)
    if module is None:
        import importlib

        module = importlib.import_module(f"cannrobo.pypto.{_MODULES[name]}")
        _LOADED[name] = module
    module.launch(*arguments)
    STATS[name] += 1


# --------------------------------------------------------------------------------------
# 主机侧工具
# --------------------------------------------------------------------------------------

#: 暂存 / 哑形参 buffer（只增不减）。SIMT 的形参 shape 是编译期常量，所以元素数必须**精确**
#: 匹配；按 ``(名字, 形状, dtype, 设备)`` 做 key，**缓存的是已经 reshape 好的张量**
#: （每次调用再 ``.view()`` 一次就是一次 aten 派发，约 2–3 µs）。
_SCRATCH = {}


def scratch(name, shape, dtype, device, zero=False):
    """取一块形状正好是 ``shape`` 的暂存 buffer。``zero`` 只在首次创建时清零。"""
    key = (name, shape, dtype, str(device))
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = (torch.zeros if zero else torch.empty)(*shape, dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


def check(tensor, name, numel, shape, dtype=torch.float32):
    """npu 上 ``dtype`` 的连续张量且元素数够；返回按 kernel 声明 shape 的视图。

    元素数正好、形状也正好时**原样返回**（零 aten 派发）；形状不对才 ``view``，
    buffer 比需要的宽才先切片。

    Raises:
        RuntimeError: 设备 / dtype / 连续性 / 元素数不满足。不静默拷贝，也不静默回退。
    """
    if tensor.device.type != "npu":
        raise RuntimeError(
            f"cannrobo.pypto.timeopt: {name} 必须在 npu 上，现在是 {tensor.device}"
        )
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.pypto.timeopt: {name} 必须是连续张量")
    total = tensor.numel()
    if total < numel:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt: {name} 只有 {total} 个元素，至少需要 {numel}"
        )
    if total == numel:
        return tensor if tuple(tensor.shape) == shape else tensor.view(*shape)
    return tensor.view(-1)[:numel].view(*shape)


def flags_to_int32(tensor, name, numel, device):
    """bool / uint8 标志位转成 kernel 能吃的 int32（``torch.bool`` 形参会被直接拒）。

    探针实测：``pl.Tensor[[n], pl.DT_UINT8]`` 形参喂 ``torch.bool`` 张量报
    ``dtype mismatch: expected torch.uint8, got torch.bool``，所以主机侧转一次
    （一次 aten 派发，约 2–3 µs）。缓存目标 buffer，不每次新分配。
    """
    if tensor.numel() < numel:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt: {name} 只有 {tensor.numel()} 个元素，需要 {numel}"
        )
    if tensor.dtype == torch.int32 and tensor.is_contiguous() and tensor.numel() == numel:
        return tensor.view(numel)
    buf = scratch(f"flag_{name}", (numel,), torch.int32, device)
    buf.copy_(tensor.reshape(-1)[:numel])
    return buf


def index_table(length, device):
    """``[0.0, 1.0, ..., length-1]`` 的 fp32 查表，用来把**循环下标 / index 类型**转成 float。

    ``pl.simt.cast`` 从 index 类型出发一概被拒（DSL 限制 §3.3），而 ``pl.range`` 的下标、
    字面量算术的结果都是 index；要 ``float(cell)`` 只能查表。``pl.simt.cast(x, DT_INT32)``
    的结果是 int32（有符号），**那个**可以直接 cast 回 fp32。

    按 ``(长度, 设备)`` 缓存，所以稳态下没有分配也没有 H2D 拷贝。
    """
    key = ("index_f32", length, torch.float32, str(device))
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = torch.arange(length, dtype=torch.float32, device=device)
        _SCRATCH[key] = buf
    return buf


@lru_cache(maxsize=1)
def block_budget():
    """当前 Stream 能用的 Vector block 数。

    **不硬编码** 28 / 56：950PR 有 28/56 和 32/64 两个只差核数的硅版，从平台描述符读。
    """
    from pypto_pro.runtime.platform import get_platform_info

    return int(get_platform_info().vector_core_num)


def workers(items, threads):
    """worker（block）数：不超过 block 预算，也不超过数据块数。

    grid-stride 循环保证 worker 少于数据块时也覆盖全部工作；超预算的请求会在设备执行前被拒。
    """
    return max(1, min(block_budget(), math.ceil(items / threads)))


def shape_tag(scope):
    """把影响 codegen 的全部闭包常量压成 12 位十六进制，戳进 kernel 名。

    PyPTO 的构建缓存按 kernel 名做 key，而源码哈希只覆盖 ``_build`` 的函数体，
    覆盖不到形状与模块级常量。用 ``type(v) in (int, bool)`` 而不是 ``isinstance``：
    DSL 的 ``DType`` 可能是 ``IntEnum``，混进来会让同一份 kernel 在不同版本下换名字。
    """
    import hashlib

    items = sorted(
        (k, v) for k, v in scope.items() if type(v) in (int, bool) and not k.startswith("_")
    )
    return hashlib.sha256(repr(items).encode()).hexdigest()[:12]


def f32(value):
    """把 python double 常量先舍到 fp32 再当闭包常量用（``1/n`` 这种必须这样）。"""
    import struct

    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def require_available():
    """PyPTO 不可用就直接抛错（本组算子不静默回退）。"""
    if not pypto.is_available():
        raise RuntimeError("cannrobo.pypto.timeopt: PyPTO-Pro 不可用")


def tile_layout(meta, offsets, partials):
    """从张量形状反推 ``(batch, tiles, size)`` 并校验三者自洽。

    Raises:
        RuntimeError: ``meta`` 的记录数不是 ``tiles * 64``。
    """
    batch, tiles = int(partials.shape[0]), int(partials.shape[1])
    size = int(meta.shape[0])
    if size != tiles * RECORDS_PER_TILE or int(offsets.numel()) != tiles:
        raise RuntimeError(
            f"cannrobo.pypto.timeopt: meta/offsets/partials 不自洽："
            f"meta {size} 条、offsets {int(offsets.numel())} 个、tiles {tiles}"
        )
    return batch, tiles, size


__all__ = [
    "BAND",
    "CONSTRAINTS_PER_RECORD",
    "CONTROLS",
    "LINE_SEARCH_STEPS",
    "PARTIALS_PER_TILE",
    "RECORDS_PER_TILE",
    "STATS",
    "block_budget",
    "check",
    "f32",
    "flags_to_int32",
    "kernel_names",
    "launch",
    "require_available",
    "scratch",
    "shape_tag",
    "tile_layout",
    "workers",
]
