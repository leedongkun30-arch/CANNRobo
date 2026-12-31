# SPDX-License-Identifier: Apache-2.0
"""场景碰撞与代价函数两组 PyPTO-Pro kernel 的公共 host 侧工具（不含任何 ``@pl.jit``）。

两组算子一共 7 个 kernel 分布在 7 个 ``.py`` 里（框架 lint 规则 PL02：一个入口文件只许一个
``@pl.jit``），它们对张量检查、暂存 buffer、worker 数、kernel 名里的形状标签的需求完全相同，
所以集中在这里。``cannrobo.pypto.geometry`` / ``kinematics`` 各自有一份等价的私有实现
（它们先写、独立演进），本模块不动它们。

模块名叫 ``cost_common`` 只是因为允许改动的文件名受限于 ``pypto/cost*.py`` 与
``pypto/scene_collision*.py`` 两个模式；它同时服务于场景碰撞那三个 kernel。

**本文件没有 ``@pl.jit``，所以可以写 ``from __future__ import annotations``**——但为了和同组
其它模块保持一致（那些文件一律不能加，见 ``docs/pypto-notes.md`` §3.1）这里也不加。

host 侧成本的两条规矩（运动学那组实测把 host 侧从 42 µs 压到 23 µs 靠的就是这两条，见
``docs/pypto-notes.md`` §8.3；npu 上一次 aten 派发约 2–3 µs）：

1. :func:`as_out` / :func:`as_in` 在"元素数正好、形状也正好"时**原样返回**，不发 ``view``；
2. :func:`scratch` 缓存的是**已经 reshape 好的张量**，不是一维 buffer 再每次 ``.view()``。
"""

import hashlib
import math
from functools import lru_cache

import torch


def require_npu(tensor, name, module):
    """张量必须在 npu 上，否则直接报错（本包不静默回退）。

    Raises:
        RuntimeError: 不在 npu 上。
    """
    if tensor.device.type != "npu":
        raise RuntimeError(f"{module}: {name} 必须在 npu 上，现在是 {tensor.device}")
    return tensor


def as_out(tensor, name, numel, shape, module, dtype=torch.float32):
    """输出 / 原地 buffer：检查设备、dtype、连续性与元素数，返回 kernel 声明 shape 的视图。

    Args:
        tensor: 调用方的 buffer。
        name: 报错里用的名字。
        numel: kernel 实际要访问的元素数。
        shape: kernel 形参声明的 shape（元组）。
        module: 报错前缀（调用方模块名）。
        dtype: 要求的 dtype。

    Raises:
        RuntimeError: 设备 / dtype / 连续性 / 元素数不满足。非连续直接报错而不是悄悄拷贝——
            上游的输出 buffer 都是连续的，奇怪的视图应该立刻可见。
    """
    require_npu(tensor, name, module)
    if tensor.dtype != dtype:
        raise RuntimeError(f"{module}: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}")
    if not tensor.is_contiguous():
        raise RuntimeError(f"{module}: {name} 必须是连续张量")
    total = tensor.numel()
    if total < numel:
        raise RuntimeError(f"{module}: {name} 只有 {total} 个元素，至少需要 {numel}")
    if total == numel:
        return tensor if tuple(tensor.shape) == tuple(shape) else tensor.view(*shape)
    return tensor.view(-1)[:numel].view(*shape)


def as_in(tensor, name, numel, shape, module):
    """只读 fp32 输入：必要时 ``detach`` / 转 fp32 / ``contiguous``（稳态下零拷贝）。"""
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return as_out(tensor, name, numel, shape, module)


def as_int(tensor, name, numel, shape, module):
    """只读 int32 输入（调用方常给 int64 下标或 uint32 位图）。

    ``uint32`` 按位**重解释**成 int32（``view``，不拷贝）：只用于 ``(a & b) != 0``
    这种判断，int32 的按位与和 uint32 结果的零/非零完全一致，而 torch 的 uint32
    位运算在各设备上支持不全。
    """
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.dtype == torch.uint32:
        tensor = tensor.view(torch.int32)
    elif tensor.dtype != torch.int32:
        tensor = tensor.to(torch.int32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return as_out(tensor, name, numel, shape, module, dtype=torch.int32)


#: 暂存 / 哑形参 buffer（只增不减）。SIMT 的形参 shape 是编译期常量，所以元素数必须**精确**
#: 匹配，不能像 Metal 版那样复用一块更大的 buffer——按 (名字, 形状, dtype, 设备) 做 key，
#: **缓存已经 reshape 好的张量**（每次再 ``.view()`` 就是一次 aten 派发）。
_SCRATCH = {}


def scratch(name, shape, dtype, device, zero=False):
    """取一块形状正好是 ``shape`` 的暂存 buffer。``zero`` 只在首次创建时清零。"""
    key = (name, tuple(shape), dtype, str(device))
    buf = _SCRATCH.get(key)
    if buf is None:
        buf = (torch.zeros if zero else torch.empty)(*shape, dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf


@lru_cache(maxsize=1)
def block_budget():
    """当前 Stream 能用的 Vector block 数。

    **不硬编码** 28 / 56：950PR 有 28/56 和 32/64 两个只差核数的硅版，从平台描述符读。
    结果缓存——每次调用都要这个值，而 ``get_platform_info()`` 不是零成本。
    """
    from pypto_pro.runtime.platform import get_platform_info

    return int(get_platform_info().vector_core_num)


def fill_threads(work_items, low=4, high=128):
    """给"一个线程一个工作项"的小 kernel 挑 block 宽度：**最窄但仍然铺满核预算**的那一档。

    ``workers = ceil(items / threads)``，上限是核预算，所以 ``threads`` 越宽、worker 越少。
    工作项少的时候宽 block 会把工作挤到少数几个核上：实测 ``scene_collision_sum`` 在
    ``items = 324``（``mpc_step`` 的真实规模）下 ``threads = 32`` 只用到 11 个核、121.8 µs，
    而 ``ceil(324/56) = 6`` 用到 54 个核、55.0 µs（**2.22×**，输出逐位相同）。

    夹在 ``[low, high]``：太窄浪费 block 内的向量宽度，太宽又回到"核闲着"。``high = 128``
    也是实测点——同一个 kernel 在 ``items = 26244`` 时最优正是 128。
    完整测量见 ``docs/pypto-notes.md`` §20.3。

    Args:
        work_items: 工作项数（一个线程一个）。
        low: 最窄的 block 宽度。
        high: 最宽的 block 宽度。
    """
    budget = block_budget()
    return max(low, min(high, -(-int(work_items) // max(budget, 1))))


def workers(items, threads):
    """Host 侧 worker 数：``min(block 预算, ceil(items / threads))``。

    grid-stride 循环保证 worker 少于数据块时也覆盖全部工作；超预算的请求会在设备执行前被拒，
    所以这里必须夹住。选 ``threads`` 时要先算 ``items``：让 ``ceil(items / threads)`` 落在
    block 预算附近才用得满核（见 ``docs/pypto-notes.md`` §8.3）。
    """
    return max(1, min(block_budget(), math.ceil(items / threads)))


def shape_tag(scope):
    """把影响 codegen 的全部闭包常量压成 12 位十六进制，戳进 kernel 名。

    PyPTO 的构建缓存按 kernel 名做 key（DSL 限制 II-12），而 ``pypto.source_sha`` 只覆盖
    ``_build`` 的函数体，覆盖不到形状、模块级全局和模式开关。本组算子的闭包常量有 10–20 个，
    逐个写进名字太长，所以排序后取哈希。

    Args:
        scope: ``_build`` 里的 ``locals()``（只取 int / bool，跳过 DSL 对象）。
    """
    # 用 ``type(v) in`` 而不是 ``isinstance``：DSL 的 DType 可能是 IntEnum，混进来会让同一份
    # kernel 在不同 pypto 版本下得到不同的名字。
    items = sorted(
        (k, v) for k, v in scope.items() if type(v) in (int, bool) and not k.startswith("_")
    )
    return hashlib.sha256(repr(items).encode()).hexdigest()[:12]


__all__ = [
    "as_in",
    "as_int",
    "as_out",
    "block_budget",
    "require_npu",
    "scratch",
    "shape_tag",
    "workers",
]
