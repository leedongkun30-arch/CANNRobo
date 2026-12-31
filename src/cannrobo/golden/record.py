# SPDX-License-Identifier: Apache-2.0
"""在 H200 上录制上游 CUDA 后端的调用。

做法是 monkeypatch ``curobo._src.curobolib.backends.cuda_core_backend.*`` 里的
``launch_*`` 函数：调用前存一份输入，调用后存一份输出（上游输出张量是原地写入的，
所以必须在调用后再读一次），落盘成 ``.npz``。

只在基线机上用。录制会同步 CUDA 流并拷回主机，开销很大，不要用录制时的时间做性能数据。
"""

from __future__ import annotations

import contextlib
import importlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

#: 上游 cuda_core_backend 下需要拦截的模块。
_TARGET_MODULES = (
    "dynamics",
    "geometry",
    "kinematics",
    "optimization",
    "pba",
    "trajectory",
    "trajectory_seed_fitter",
    "pose_refiner",
    "trajectory_timeopt",
)

#: 不走 ``launch_*`` 命名的模块要额外拦截的公开函数。
#: trajectory_timeopt 的内部派发函数 ``_launch`` 收到的是 ``data_ptr()`` 整数指针，
#: 录不到输入，所以必须在公开函数 ``sample`` 这一层录（全是张量参数）。
#: ``interpolate_spline`` 的首个参数是 dataclass，当前快照格式不支持，不录。
_EXTRA_HOOKS = {
    "trajectory_timeopt": ("sample",),
}

#: 不在 cuda_core_backend 下、自己用 cuda.core 启动 kernel 的类：
#: (模块路径, 类名, 方法名, kernel 名所在的位置参数下标——不含 self)。
#: 方法收到的实参是张量（data_ptr 在方法内部才取），所以在方法层录能回放。
#: 录制时去掉 self，并把 kernel 名拼进算子名，形如 ``timeopt_solver._launch.factor``。
_CLASS_HOOKS = (
    ("curobo._src.trajectory.timeopt.timeopt_solver", "CudaTimeOptSolver", "_launch", 0),
)


def _is_tensor(value: Any) -> bool:
    import torch

    return isinstance(value, torch.Tensor)


def _snapshot(name: str, args: tuple, kwargs: dict) -> dict[str, Any]:
    """把位置参数和关键字参数里的张量转成 numpy，标量原样保留。"""
    import torch

    out: dict[str, Any] = {}
    scalars: dict[str, Any] = {}

    def put(key: str, value: Any) -> None:
        if _is_tensor(value):
            out[key] = value.detach().to("cpu", torch.float32 if value.is_floating_point() else None).numpy()
        elif isinstance(value, (int, float, bool, str)) or value is None:
            scalars[key] = value
        elif isinstance(value, (tuple, list)) and all(isinstance(v, int) for v in value):
            scalars[key] = list(value)

    for index, value in enumerate(args):
        put(f"arg{index}", value)
    for key, value in kwargs.items():
        put(key, value)

    out["__scalars__"] = json.dumps(scalars)
    return out


def _scalar_key(args: tuple, kwargs: dict) -> str:
    """只由标量参数构成的分桶键，不触碰张量。"""
    scalars = [
        f"arg{i}={v!r}"
        for i, v in enumerate(args)
        if isinstance(v, (int, float, bool, str, tuple, list)) or v is None
    ]
    scalars += [
        f"{k}={v!r}"
        for k, v in kwargs.items()
        if isinstance(v, (int, float, bool, str, tuple, list)) or v is None
    ]
    return ",".join(scalars)


def _fingerprint(args: tuple, kwargs: dict) -> tuple:
    """张量参数的廉价指纹：每个张量取 (形状, 求和, 首元素)。仅用于桶内去重。"""
    items: list = []
    for value in list(args) + list(kwargs.values()):
        if _is_tensor(value):
            flat = value.detach().reshape(-1)
            total = float(flat.float().sum().item()) if flat.numel() else 0.0
            first = float(flat[0].float().item()) if flat.numel() else 0.0
            items.append((tuple(value.shape), total, first))
    return tuple(items)


@contextlib.contextmanager
def record(out_dir: str | Path, max_per_op: int = 3) -> Iterator[Counter]:
    """录制上下文。

    Args:
        out_dir: 落盘目录，每次调用写一个 ``<op>.<序号>.npz``。
        max_per_op: 每个算子最多录几次。cuRobo 一次规划里同一个 kernel 会被调
            几百次，全录会占满磁盘；默认取前几次，已经足够做数值对齐。

    Yields:
        各算子的录制计数。
    """
    import numpy as np
    import torch

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    seen: dict[str, set] = {}
    patched: list[tuple[Any, str, Any]] = []

    def wrap(
        module: Any,
        func_name: str,
        original: Any,
        strip_self: bool = False,
        name_index: int | None = None,
    ) -> Any:
        def wrapper(*call_args: Any, **kwargs: Any) -> Any:
            args = call_args[1:] if strip_self else call_args
            op = f"{module.__name__.rsplit('.', 1)[-1]}.{func_name}"
            if name_index is not None and len(args) > name_index:
                op = f"{op}.{args[name_index]}"
            # 捕获 CUDA graph 期间不能把张量拷回主机，否则会打断捕获；
            # 被捕获的调用在 warmup 阶段已经以 eager 方式出现过，跳过不丢覆盖。
            if torch.cuda.is_current_stream_capturing():
                return original(*call_args, **kwargs)
            # 按标量参数组合分桶：同一算子的不同 flag 组合（如 compute_grad、
            # reduction 模式）各录 max_per_op 次，否则只会录到最先出现的那种配置。
            # 桶键只看标量，不碰张量，这样未录制的调用没有额外开销。
            bucket = f"{op}|{_scalar_key(args, kwargs)}"
            if counts[bucket] >= max_per_op:
                return original(*call_args, **kwargs)
            # 同一桶内去重：warmup 会用完全相同的输入反复调用，录三次同一调用没有意义。
            # 指纹只在桶未满时算，调用次数有限，开销可接受。
            fingerprint = _fingerprint(args, kwargs)
            if fingerprint in seen.setdefault(bucket, set()):
                return original(*call_args, **kwargs)
            seen[bucket].add(fingerprint)

            index = counts[op]
            counts[op] += 1
            counts[bucket] += 1
            before = _snapshot(op, args, kwargs)
            result = original(*call_args, **kwargs)
            torch.cuda.synchronize()
            after = _snapshot(op, args, kwargs)

            payload = {f"in__{k}": v for k, v in before.items()}
            payload.update({f"out__{k}": v for k, v in after.items()})
            if _is_tensor(result):
                payload["ret__0"] = result.detach().cpu().numpy()
            elif isinstance(result, (list, tuple)):
                for i, item in enumerate(result):
                    if _is_tensor(item):
                        payload[f"ret__{i}"] = item.detach().cpu().numpy()

            np.savez_compressed(out_path / f"{op}.{index}.npz", **payload)
            return result

        return wrapper

    for name in _TARGET_MODULES:
        module_path = f"curobo._src.curobolib.backends.cuda_core_backend.{name}"
        try:
            module = importlib.import_module(module_path)
        except ImportError:
            continue
        extra = _EXTRA_HOOKS.get(name, ())
        for attr in dir(module):
            if not (attr.startswith(("launch_", "self_collision")) or attr in extra):
                continue
            # launch_kernel 是所有 kernel 共用的底层启动函数，录它没有意义
            if attr == "launch_kernel":
                continue
            original = getattr(module, attr)
            if not callable(original):
                continue
            patched.append((module, attr, original))
            setattr(module, attr, wrap(module, attr, original))

    for module_path, class_name, method_name, name_index in _CLASS_HOOKS:
        try:
            module = importlib.import_module(module_path)
        except ImportError:
            continue
        cls = getattr(module, class_name)
        original = getattr(cls, method_name)
        patched.append((cls, method_name, original))
        setattr(
            cls,
            method_name,
            wrap(module, method_name, original, strip_self=True, name_index=name_index),
        )

    try:
        yield counts
    finally:
        for module, attr, original in patched:
            setattr(module, attr, original)
        per_op = {key: value for key, value in counts.items() if "|" not in key}
        (out_path / "manifest.json").write_text(
            json.dumps(dict(sorted(per_op.items())), indent=2, ensure_ascii=False)
        )
