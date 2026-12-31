# SPDX-License-Identifier: Apache-2.0
"""PyPTO-Pro kernel 的公共载入与分派层（昇腾 NPU）。

和 :mod:`cannrobo.metal` 对应：每个热点算子一个模块，模块里是 ``@pl.jit`` 写的
kernel 加 Python 包装，签名与 ``backends/torch_ref`` 的 ``launch_*`` 一致，仅在 npu
设备上分派；cpu / mps / cuda 走各自原有的实现。

## 框架约定（来自 pypto-gym 的 lint 规则与 build-guide，违反会被构建期校验拦住）

- 每个入口文件**只允许一个** ``@pl.jit`` kernel（lint 规则 PL02，S0 级）。所以一个算子
  一个 ``.py``，多个 kernel 要拆成多个模块。
- 必须 ``import pypto_pro.language as pl``，禁用非 Pro 的 ``pypto.frontend``（PL01）。
- kernel **没有返回值**，输出张量和输入一样声明成形参，靠 ``pl.store`` 写回。
- 启动形式是 ``kernel[grid, block_dim](*args)``；``block_dim`` 是参与执行的 Vector /
  Cube / CV 执行组数量，含义取决于 ``pl.section_vector()`` / ``pl.section_cube()``。
- 向量算术必须写在 ``@pl.vector_function`` 里用 ``vf.*``；cube matmul 从 ``pl.gemm`` 起步。
- ``@pl.jit`` 用 ``inspect.getsource`` 读源码，**不能用 exec 动态生成 kernel**；
  需要多份特化时靠 ``tiling_key=`` / ``datatype=`` 参数化，或真落盘成多个 ``.py``。

## 运行环境（容器内，缺一项就跑不起来）

| 变量 | 原因 |
|---|---|
| Python 必须是 ``/usr/local/python3.12.13/bin/python3`` | 容器默认 3.11 缺 ``Python.h``，``import pypto`` 直接 RuntimeError |
| ``PYTHONPATH=$ASCEND_HOME_PATH/python/site-packages`` | python3.12 不在 CANN 的默认搜索路径里 |
| ``ASCEND_PROCESS_LOG_PATH`` | 不设则 CANN 往只读的 ``/root`` 写日志 |
| ``PYTHONDONTWRITEBYTECODE=1`` | 容器 rootfs 只读 |
| ``ASCEND_RT_VISIBLE_DEVICES`` | **物理**卡号；torch 的 ``npu:0`` 不等于物理 0 |

## 静默陷阱：构建缓存按 kernel 的 ``co_name`` 做 key

改了 kernel 函数体但没改函数名，会**拿到上一次编译的二进制**，而且结果字节级一致，
和"优化没生效"无法区分。所以本包要求：每个 kernel 注册时记录其源码哈希，
:func:`assert_fresh` 在调用前校验记录值与实际源码一致；源码变了必须同时改 kernel 名
（惯例是名字末尾带 ``_<sha8>``）并更新记录值，否则测试会失败。
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import os
from collections.abc import Callable
from typing import Any

#: 已注册的 kernel：名字 -> (函数, 记录的源码 sha256 前 16 位)
REGISTRY: dict[str, tuple[Callable[..., Any], str]] = {}

_AVAILABLE: bool | None = None


def is_available() -> bool:
    """当前进程能否编译并运行 PyPTO-Pro kernel。

    需要同时满足：torch 的 npu 后端可用（装了 torch_npu 且有卡）、``pypto_pro``
    可导入。结果缓存，因为导入 pypto_pro 本身不便宜。
    """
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
        importlib.import_module("pypto_pro.language")
    except Exception:  # noqa: BLE001 — 探测可用性，任何失败都只代表"不可用"
        return _AVAILABLE

    _AVAILABLE = True
    return _AVAILABLE


def source_sha(fn: Callable[..., Any]) -> str:
    """kernel 源码的 sha256 前 16 位。

    取的是**被装饰函数**的源码。``@pl.jit`` 返回的对象通常把原函数挂在
    ``__wrapped__`` 或 ``.func`` 上，这里逐个尝试，取不到就退回对象本身。

    Raises:
        TypeError: 拿不到源码（例如 kernel 是动态生成的——框架本身也不支持那样做）。
    """
    target = fn
    for attr in ("__wrapped__", "func", "fn", "_func"):
        inner = getattr(target, attr, None)
        if callable(inner):
            target = inner
            break
    try:
        text = inspect.getsource(target)
    except (OSError, TypeError) as error:
        raise TypeError(f"取不到 kernel 源码，无法做新鲜度校验：{fn!r}") from error
    return hashlib.sha256(inspect.cleandoc(text).encode()).hexdigest()[:16]


def register(name: str, fn: Callable[..., Any], recorded_sha: str) -> Callable[..., Any]:
    """登记一个 kernel 及其源码哈希，返回原函数方便直接用在赋值语句里。

    Args:
        name: 注册名，建议与 kernel 函数名一致。
        fn: ``@pl.jit`` 装饰后的 kernel 对象。
        recorded_sha: 作者写死在模块里的源码哈希（:func:`source_sha` 的值）。

    Raises:
        ValueError: 同名 kernel 重复注册。
    """
    if name in REGISTRY and REGISTRY[name][0] is not fn:
        raise ValueError(f"kernel {name!r} 重复注册")
    REGISTRY[name] = (fn, recorded_sha)
    return fn


def assert_fresh(name: str) -> None:
    """校验已注册 kernel 的源码没有在未改名的情况下被改动。

    见模块 docstring 的"静默陷阱"一节：构建缓存按函数名做 key，改体不改名会拿到旧二进制。

    Raises:
        RuntimeError: 实际源码哈希与登记值不一致。
        KeyError: 该名字没有注册过。
    """
    fn, recorded = REGISTRY[name]
    actual = source_sha(fn)
    if actual != recorded:
        raise RuntimeError(
            f"kernel {name!r} 的源码变了但登记的哈希没更新："
            f"登记 {recorded}，实际 {actual}。PyPTO 的构建缓存按函数名做 key，"
            "改了函数体必须同时改 kernel 名（末尾 _<sha8>）并更新登记值，"
            "否则会静默复用上一次编译的二进制。"
        )


def should_dispatch(*tensors: Any) -> bool:
    """这些张量是否应该走 PyPTO kernel。

    要求全部在 npu 上、框架可用，且没有用环境变量关掉。

    Args:
        *tensors: 参与判断的张量，通常是算子的主要输入。
    """
    if os.getenv("CANNROBO_PYPTO", "1") == "0":
        return False
    if not tensors or not is_available():
        return False
    return all(getattr(t, "device", None) is not None and t.device.type == "npu" for t in tensors)
