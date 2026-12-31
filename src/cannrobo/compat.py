# SPDX-License-Identifier: Apache-2.0
"""处理上游 cuRobo 在派发层之外的 CUDA 假设，让它在非 CUDA 设备上跑通。

上游 ``curobo._src`` 除了 ``curobolib/backends`` 这一层算子派发之外，还散落着一些
对 CUDA 的硬编码假设（``DeviceCfg`` 默认设备、``torch.cuda.Event`` 计时、流同步、
CUDA graph 捕获等）。本模块在 :func:`cannrobo.install` 时按目标设备打上最小补丁：

- **只改上游自己的工具函数/类**（``cuda_stream_util``、``cuda_event_timer`` 等），
  不伪造全局 ``torch.cuda`` 命名空间。
- 对于没有工具函数可替换、直接在模块里写 ``torch.cuda.xxx`` 的少数文件，只在**那个
  模块的命名空间**里把 ``torch`` 这个名字换成一个薄代理，代理只改写 ``cuda`` 子命名空间
  中的几个函数，其余属性原样转发给真 torch。
- 目标设备是 ``cuda`` 时整个模块是 no-op。

每个补丁都是幂等的，并记录在 :func:`applied` 里供测试与排查。
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import time
import types
from contextlib import contextmanager, nullcontext
from functools import wraps
from typing import Any

import numpy as np
import torch

from cannrobo import npugraph
from cannrobo.npugraph import patch_npu_graph_executor

log = logging.getLogger("cannrobo.compat")

#: 已应用的补丁名 -> 简短说明。空表示尚未应用（或目标就是 cuda，无需补丁）。
_applied: dict[str, str] = {}

#: 当前 shim 针对的目标设备。
_target_device: torch.device | None = None


def applied() -> dict[str, str]:
    """返回已应用补丁的只读快照。"""
    return dict(_applied)


def target_device() -> torch.device | None:
    """返回 :func:`apply` 最近一次使用的目标设备。"""
    return _target_device


def _is_cuda(device: Any) -> bool:
    """``device`` 是否是 CUDA 设备；``None``/字符串/``torch.device`` 都接受。"""
    if device is None:
        return False
    return torch.device(device).type == "cuda"


# ---------------------------------------------------------------------------
# 1. DeviceCfg 默认设备
# ---------------------------------------------------------------------------


def patch_device_cfg_default(device: torch.device) -> None:
    """把上游 ``DeviceCfg`` 的默认 ``device`` 改成 ``device``。

    针对 ``curobo._src.types.device_cfg.DeviceCfg``：它是 frozen dataclass，字段默认
    ``torch.device("cuda", 0)``，上游有一百多处裸 ``DeviceCfg()``（例如
    ``robot/types/link_params.py``、``types/pose.py``）。dataclass 的默认值存在三个地方，
    三处都要改：

    1. 类属性 ``DeviceCfg.device``；
    2. ``__dataclass_fields__["device"].default``（``dataclasses.fields()``/``replace()``
       用它）；
    3. 生成的 ``__init__.__defaults__`` 元组（真正决定 ``DeviceCfg()`` 的行为）。
       位置用 ``inspect.signature`` 定位，不硬编码下标。
    """
    module = importlib.import_module("curobo._src.types.device_cfg")
    cls = module.DeviceCfg

    cls.device = device
    cls.__dataclass_fields__["device"].default = device

    init = cls.__init__
    params = [
        p
        for p in inspect.signature(init).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY) and p.default is not p.empty
    ]
    names = [p.name for p in params]
    if "device" not in names:
        raise RuntimeError("DeviceCfg.__init__ 没有带默认值的 device 参数，上游结构已变更")
    defaults = list(init.__defaults__)
    if len(defaults) != len(names):
        raise RuntimeError("DeviceCfg.__init__.__defaults__ 与签名不一致，上游结构已变更")
    defaults[names.index("device")] = device
    init.__defaults__ = tuple(defaults)

    _applied["device_cfg_default"] = f"DeviceCfg 默认 device -> {device}"


# ---------------------------------------------------------------------------
# 2. 计时：CudaEventTimer -> 墙钟
# ---------------------------------------------------------------------------


def _make_wall_clock_timer(base: type) -> type:
    """生成 ``base``（上游 ``CudaEventTimer``）的墙钟子类，API 完全一致。"""

    class WallClockTimer(base):  # type: ignore[misc,valid-type]
        """用 ``time.perf_counter`` 替代 CUDA event 的计时器。

        非 CUDA 设备上没有 event 可录；因为我们的后端算子都是同步执行的，墙钟就是
        准确的耗时。``stream`` 参数被忽略。
        """

        def __init__(self):
            self._t_start: float | None = None
            self._t_checkpoints: list[tuple[str, float]] = []
            self._intervals: dict[str, float] = {}

        def start(self, stream=None):
            self._t_checkpoints = []
            self._intervals = {}
            self._t_start = time.perf_counter()
            return self

        def checkpoint(self, name: str, stream=None):
            if not name:
                raise ValueError("checkpoint name must be non-empty")
            if self._t_start is not None:
                self._t_checkpoints.append((name, time.perf_counter()))
            return self

        def stop(self, final_interval: str | None = None, stream=None) -> float:
            if self._t_start is None:
                self._intervals = {}
                return 0.0
            end = time.perf_counter()
            previous = self._t_start
            intervals: dict[str, float] = {}
            for name, t in self._t_checkpoints:
                intervals[name] = intervals.get(name, 0.0) + (t - previous)
                previous = t
            if final_interval is not None:
                if not final_interval:
                    raise ValueError("final interval name must be non-empty")
                intervals[final_interval] = intervals.get(final_interval, 0.0) + (end - previous)
            self._intervals = intervals
            return end - self._t_start

        @property
        def intervals(self) -> dict[str, float]:
            return dict(self._intervals)

    WallClockTimer.__name__ = base.__name__
    WallClockTimer.__qualname__ = base.__qualname__
    return WallClockTimer


def patch_cuda_event_timer() -> None:
    """用墙钟计时器替换 ``curobo._src.util.cuda_event_timer.CudaEventTimer``。

    上游类在 ``runtime.cuda_event_timers`` 为真时无条件创建 ``torch.cuda.Event``，在
    没有 CUDA 的 torch 里直接抛 ``RuntimeError``。替换成子类后 ``isinstance`` 检查仍成立。
    """
    module = importlib.import_module("curobo._src.util.cuda_event_timer")
    base = module.CudaEventTimer
    _applied["cuda_event_timer"] = "CudaEventTimer -> time.perf_counter 墙钟"
    if getattr(base, "_cannrobo_wall_clock", False):
        return
    timer = _make_wall_clock_timer(base)
    timer._cannrobo_wall_clock = True
    module.CudaEventTimer = timer


# ---------------------------------------------------------------------------
# 3. 流同步：cuda_stream_util
# ---------------------------------------------------------------------------


def patch_cuda_stream_util() -> None:
    """让 ``curobo._src.util.cuda_stream_util`` 的三个函数在非 CUDA 设备上退化为空操作。

    - ``cuda_stream_context``：非 CUDA 设备 -> ``nullcontext``；
    - ``synchronize_cuda_streams``：非 CUDA 设备 -> 什么都不做；
    - ``create_cuda_stream_pair``：非 CUDA 设备 -> ``(None, None)``。

    三者都按传入的 ``device`` 判断，CUDA 设备仍走上游原函数。上游用
    ``runtime.cuda_streams`` 开关已经能关掉它们，这里额外兜底是为了防止调用方显式传
    ``enabled=True``。
    """
    module = importlib.import_module("curobo._src.util.cuda_stream_util")
    _applied["cuda_stream_util"] = "非 CUDA 设备上流上下文/同步/创建退化为空操作"
    if getattr(module, "_cannrobo_patched", False):
        return

    orig_ctx = module.cuda_stream_context
    orig_sync = module.synchronize_cuda_streams
    orig_pair = module.create_cuda_stream_pair

    @contextmanager
    def cuda_stream_context(stream_name, streams_dict, events_dict, device, enabled=None):
        if not _is_cuda(device):
            with nullcontext():
                yield
            return
        with orig_ctx(stream_name, streams_dict, events_dict, device, enabled):
            yield

    def synchronize_cuda_streams(events_dict, device, enabled=None):
        if not _is_cuda(device):
            return None
        return orig_sync(events_dict, device, enabled)

    def create_cuda_stream_pair(device, enabled=None):
        if not _is_cuda(device):
            return None, None
        return orig_pair(device, enabled)

    for fn, orig in (
        (cuda_stream_context, orig_ctx),
        (synchronize_cuda_streams, orig_sync),
        (create_cuda_stream_pair, orig_pair),
    ):
        fn.__doc__ = orig.__doc__
        fn.__wrapped__ = orig  # type: ignore[attr-defined]

    module.cuda_stream_context = cuda_stream_context
    module.synchronize_cuda_streams = synchronize_cuda_streams
    module.create_cuda_stream_pair = create_cuda_stream_pair
    module._cannrobo_patched = True


# ---------------------------------------------------------------------------
# 4. runtime 开关：CUDA graph / 多流 明确禁用
# ---------------------------------------------------------------------------


def disable_cuda_runtime_features(device: torch.device | str | None = None) -> None:
    """关掉 ``curobo._src.runtime`` 里只有 CUDA 才有意义的开关，并留日志。

    ``cuda_streams`` 一律关掉：多流并行在非 CUDA 设备上不存在。

    ``cuda_graphs`` 按目标设备分流：

    - 昇腾且 ``torch.npu`` 有完整的 NPUGraph 能力：**保持原值（True）**。这个开关不只
      决定 ``GraphExecutor`` 要不要捕获，``processor_ik_result``/``processor_trajopt_result``
      也直接读它来决定走不走 graph 友好的分支；捕获已经由
      :func:`cannrobo.npugraph.patch_npu_graph_executor` 接到 NPUGraph 上了。
    - 其它设备（mps/cpu，或 torch_npu 没有 NPUGraph）：关掉。这不是静默降级——缺哪个
      ``torch.npu`` 属性会写进日志和 :func:`applied` 的说明里。

    ``cuda_event_timers`` 保持原值：计时由 :func:`patch_cuda_event_timer` 接管。

    Args:
        device: 目标设备。``None`` 当作"不是昇腾"处理（关掉两个开关）。
    """
    runtime = importlib.import_module("curobo._src.runtime")
    is_npu = device is not None and torch.device(device).type == "npu"
    graph_missing = npugraph.missing_npu_attrs() if is_npu else None
    keep_graphs = is_npu and not graph_missing

    flags = ("cuda_streams",) if keep_graphs else ("cuda_graphs", "cuda_streams")
    changed = []
    for flag in flags:
        if getattr(runtime, flag, False):
            setattr(runtime, flag, False)
            changed.append(flag)
    if changed:
        log.warning("cannrobo: 目标设备 %s，已禁用 curobo runtime 开关 %s", device, changed)

    if keep_graphs:
        note = (
            f"runtime.cuda_streams = False；cuda_graphs 保持 "
            f"{runtime.cuda_graphs}（昇腾走 NPUGraph 捕获）"
        )
    elif graph_missing:
        note = (
            f"runtime.cuda_graphs/cuda_streams = False（改动: {changed}）；"
            f"昇腾上 torch.npu 缺少 {graph_missing}，NPUGraph 捕获不可用"
        )
    else:
        note = f"runtime.cuda_graphs/cuda_streams = False（改动: {changed}）"
    _applied["runtime_flags"] = note


# ---------------------------------------------------------------------------
# 5. 模块级 torch 代理：处理散落的 torch.cuda.* 直接调用
# ---------------------------------------------------------------------------


class _CudaNamespaceShim:
    """``torch.cuda`` 的薄代理：只改写少数函数，其余属性转发给真 ``torch.cuda``。

    改写规则（只在被显式注入的上游模块里生效）：

    - ``is_current_stream_capturing()``：昇腾上**如实转发**
      ``torch.npu.is_current_stream_capturing()``，其它设备 -> ``False``。上游有 5 处读它
      来决定"走捕获友好的内联路径还是走 GraphExecutor"
      （``motion_trajectory_timeopt`` 3 处、``trajectory_seed_fitter``、
      ``trajectory_spline``）；在捕获中返回 False 会让上游去 replay 一个嵌套 graph 或者做
      主机同步，前者 torch_npu 明确不支持、后者直接让捕获失败。
    - ``device(dev)`` 上下文：非 CUDA 设备 -> ``nullcontext``；CUDA 设备 -> 原函数。
    - ``synchronize(device=None)``：昇腾上转发 ``torch.npu.synchronize()``——昇腾的算子是
      **异步**派发的，这里空操作等于让上游的"同步后再读结果/计时"失效。正在捕获时例外，
      必须空操作：捕获区里同步会报 ``107027 Not allow to synchronize captured-stream``。
      mps/cpu 上仍是空操作（算子同步执行），CUDA 设备 -> 原函数。
    - ``current_device()``：非 CUDA 下没有意义，抛清晰的 ``RuntimeError``。
    - ``get_device_capability()``：非 CUDA 下返回 ``(0, 0)``（没有 compute capability），
      让上游 "capability 不够则不用某 CUDA 专属算子" 的分支自然走通用路径。
    - ``get_device_properties()``：非 CUDA 下抛清晰的 ``RuntimeError``——SM 数、shared
      memory 大小只用于 CUDA kernel 的 launch 策略，伪造一个值只会掩盖问题；调用到这里
      说明走进了 CUDA 专属路径。
    """

    def __init__(
        self,
        real_cuda: types.ModuleType,
        launch_policy_sm_count: int | None = None,
        npu_target: bool = False,
    ):
        self._real = real_cuda
        self._launch_policy_sm_count = launch_policy_sm_count
        #: 目标设备是昇腾：``is_current_stream_capturing``/``synchronize`` 转发到 torch.npu。
        self._npu_target = npu_target
        #: 解析好的 ``torch.npu``，见 :meth:`_npu`。
        self._npu_ns = npugraph.npu_namespace() if npu_target else None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def set_npu_target(self, npu_target: bool) -> None:
        """重新 apply 时刷新目标设备标记（见 :func:`patch_module_torch_namespace` 的幂等处理）。"""
        self._npu_target = npu_target
        self._npu_ns = npugraph.npu_namespace() if npu_target else None

    def _npu(self) -> Any | None:
        """目标是昇腾且 ``torch.npu`` 可用时返回它，否则 ``None``。

        构造时解析一次就缓存：``is_current_stream_capturing`` 在上游是热路径
        （``trajectory_spline.interpolate``、``trajectory_seed_fitter.fit`` 每次迭代都读），
        每次都去数 8 个 ``hasattr`` 不值得。
        """
        return self._npu_ns

    def is_current_stream_capturing(self) -> bool:
        npu = self._npu()
        return bool(npu.is_current_stream_capturing()) if npu is not None else False

    def device(self, device):
        """``torch.cuda.device(dev)`` 上下文：非 CUDA 设备 -> ``nullcontext``。"""
        if _is_cuda(device):
            return self._real.device(device)
        return nullcontext()

    def synchronize(self, device=None) -> None:
        if _is_cuda(device):
            self._real.synchronize(device)
            return
        npu = self._npu()
        if npu is None:
            return
        # 捕获区里同步会直接让捕获失败（107027），这里必须让路；上游调用点本来也是
        # 在 is_current_stream_capturing() 的 False 分支里才需要同步。
        if npu.is_current_stream_capturing():
            return
        # device 可能是 cpu（上游有几处传张量所在设备），torch.npu.synchronize 只认 npu
        # 设备或 None；传不认的东西不如同步当前 npu 设备。
        if device is not None and torch.device(device).type == "npu":
            npu.synchronize(torch.device(device))
        else:
            npu.synchronize()

    def current_device(self) -> int:
        raise RuntimeError(
            "cannrobo: torch.cuda.current_device() 在非 CUDA 设备上不可用，"
            "调用方走进了 CUDA 专属路径"
        )

    def get_device_properties(self, device=None):
        if _is_cuda(device):
            return self._real.get_device_properties(device)
        if self._launch_policy_sm_count is not None:
            # 只用于 launch 策略的模块（见 TORCH_SHIM_LAUNCH_POLICY_MODULES）：给一个
            # 只有 multi_processor_count 的对象，其它属性访问会 AttributeError 而不是拿到假值。
            return types.SimpleNamespace(multi_processor_count=self._launch_policy_sm_count)
        raise RuntimeError(
            f"cannrobo: torch.cuda.get_device_properties({device!r}) 在非 CUDA 设备上"
            "不可用；该值只用于 CUDA kernel 的 launch 策略，调用方走进了 CUDA 专属路径"
        )

    def get_device_capability(self, device=None):
        if _is_cuda(device):
            return self._real.get_device_capability(device)
        # 非 CUDA 设备没有 compute capability。返回 (0, 0) 让上游 "capability < 8 则不用
        # compact L-BFGS 算子" 这类分支自然走到通用路径（compact 布局依赖 shared memory
        # 大小，是 CUDA 专属的 launch 策略）。
        log.debug("cannrobo: get_device_capability(%r) 在非 CUDA 设备上返回 (0, 0)", device)
        return (0, 0)


#: 昇腾的 ``aclnnArange`` 的 dtype 支持表里只有 float 与 int32/int64，窄整型直接抛
#: （``arange_out_op_api ... call aclnnArange failed``）。
_NARROW_INT_DTYPES = (torch.int8, torch.int16, torch.uint8)


class _TorchModuleShim(types.ModuleType):
    """``torch`` 的薄代理：``cuda`` 属性换成 :class:`_CudaNamespaceShim`，其余转发。

    用 ``ModuleType`` 子类是为了让 ``torch.xxx`` 的属性查找失败时走 ``__getattr__``
    转发到真 torch；``isinstance(x, torch.Tensor)``、``torch.float32`` 等都拿到真对象。

    另外改写 ``arange``：dtype 是窄整型（int8/int16/uint8）时先用 int32 生成再转过去。
    上游 ``dynamics._has_direct_joints`` 用 ``joint_map.dtype``（int16）调 ``arange``，
    昇腾上没有这个 dtype 的 kernel；int32 生成再转的结果在各设备上逐位相同。
    """

    def __init__(
        self,
        real: types.ModuleType,
        launch_policy_sm_count: int | None = None,
        npu_target: bool = False,
    ):
        super().__init__(real.__name__, real.__doc__)
        self.__dict__["_real"] = real
        self.__dict__["cuda"] = _CudaNamespaceShim(
            real.cuda, launch_policy_sm_count, npu_target=npu_target
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_real"], name)

    def arange(self, *args, **kwargs):
        real = self.__dict__["_real"]
        dtype = kwargs.get("dtype")
        if dtype in _NARROW_INT_DTYPES:
            return real.arange(*args, **{**kwargs, "dtype": torch.int32}).to(dtype)
        return real.arange(*args, **kwargs)


#: 直接调用 ``torch.cuda.*`` 且没有上游工具函数可替换的模块，以及注入原因。
#: 只列 Phase 1（FK/IK/轨迹优化）会触达、且本身能在无 CUDA 环境导入的模块。
#: 以下模块**不**注入，原因见 docstring 末尾：
#:
#: - ``trajectory/timeopt/timeopt_solver``：模块顶层 ``from cuda.core import LaunchConfig``，
#:   无 CUDA 时导入不了；由 :data:`CUDA_ONLY_MODULES` 放桩、再由
#:   :func:`patch_timeopt_solver` 把 ``CudaTimeOptSolver`` 换成 torch 版求解器。它的
#:   ``torch.cuda.current_stream`` 只在被替换掉的 ``_launch`` 里，无需注入。
#:   ``motion/motion_trajectory_timeopt`` 则**要**注入（见下表）：它的
#:   ``cuda_core_backend.trajectory_timeopt`` 依赖已由 ``backends.install`` 注入 torch 版。
#: - ``graph_planner/rrt/*``、``trajectory/trajectory_spline.interpolate``：代码里显式
#:   ``log_and_raise("... requires a CUDA device")``，是上游有意的 CUDA 专属实现。
#: - ``perception/*``：Phase 1 不触达，等对应后端算子就绪后再按需加入；
#:   ``geom/collision/wp_autograd.py``、``robot/dynamics/dynamics.py`` 只用
#:   ``get_device_properties`` 选 launch 策略，走 :data:`TORCH_SHIM_LAUNCH_POLICY_MODULES`。
TORCH_SHIM_MODULES: dict[str, str] = {
    "curobo._src.optim.gradient.lbfgs": (
        "_get_compact_layout 查 get_device_capability/get_device_properties 选 compact 算子；"
        "非 CUDA 下抛清晰错误而不是 'Torch not compiled with CUDA enabled'"
    ),
    "curobo._src.trajectory.trajectory_seed_fitter": (
        "fit() 里 torch.cuda.is_current_stream_capturing() 决定走 graph 内路径还是 executor"
    ),
    "curobo._src.trajectory.trajectory_spline": (
        "interpolate() 里 with torch.cuda.device(...) + is_current_stream_capturing() 守卫"
    ),
    "curobo._src.motion.motion_trajectory_timeopt": (
        "_setup_path()/timeopt()/sample() 里 torch.cuda.is_current_stream_capturing() "
        "决定是否走 GraphExecutor；非 CUDA 设备上没有捕获"
    ),
    "curobo._src.solver.solver_mpc": (
        "update_goal_tool_poses_with_graph_seed() 用 torch.cuda.synchronize 收尾计时；"
        "非 CUDA 设备上算子同步执行，退化为空操作"
    ),
}


#: 非 CUDA 设备上报给 launch 策略的 "SM 数"。
#:
#: 上游 ``geom/collision/wp_autograd.py`` 用 ``get_device_properties().multi_processor_count``
#: 经 ``select_collision_block_dim`` 选 ``wp.launch_tiled`` 的 ``block_dim``，这只影响
#: Warp tile 的宽度，不影响数值。非 CUDA 设备没有 SM 的概念：cpu 上 Warp 用单线程顺序
#: 模拟一个 tile 的所有 lane，取 1 个 "SM" 让 ``blocks_per_sm`` 最大、从而选出最窄的
#: block（64/128），tile 内串行开销最小；其它设备上这些 kernel 已换成 warp_ref 的 torch
#: 版，根本不读这个值。用户仍可用上游 ``runtime.kernel_launch_sm_count`` 覆盖。
NON_CUDA_LAUNCH_POLICY_SM_COUNT = 1

#: 只把 ``get_device_properties`` 用于 launch 策略的模块 -> 原因。这些模块注入的代理在
#: 非 CUDA 设备上返回 ``multi_processor_count=NON_CUDA_LAUNCH_POLICY_SM_COUNT``，而不是
#: 像 :data:`TORCH_SHIM_MODULES` 那样抛错。
TORCH_SHIM_LAUNCH_POLICY_MODULES: dict[str, str] = {
    "curobo._src.geom.collision.wp_autograd": (
        "SphereObstacleCollision/SweptSphereObstacleCollision.forward 用 "
        "get_device_properties().multi_processor_count 选 tiled kernel 的 block_dim"
    ),
    "curobo._src.robot.dynamics.dynamics": (
        "Dynamics._update_runtime_rnea_policy 用 get_device_properties().multi_processor_count "
        "选 RNEA 的 threads_per_batch；只影响 forward cache 的 stride，torch_ref 两种都支持"
    ),
}


def patch_module_torch_namespace(
    module_name: str, reason: str = "", launch_policy_sm_count: int | None = None
) -> bool:
    """把 ``module_name`` 模块里的全局名 ``torch`` 换成 :class:`_TorchModuleShim`。

    模块尚未导入时先导入它（这正是 install() 需要早于功能模块导入的原因之一：
    我们只在自己确定要注入的模块上这么做，不影响其它模块）。

    Args:
        module_name: 要注入的上游模块。
        reason: 登记在 :func:`applied` 里的说明。
        launch_policy_sm_count: 不为 ``None`` 时，代理的 ``get_device_properties`` 在非
            CUDA 设备上返回只含 ``multi_processor_count`` 的对象（launch 策略专用），
            否则抛 ``RuntimeError``。

    Returns:
        bool: 本次是否实际做了替换（已替换过或模块没有 ``torch`` 全局名时返回 False）。
    """
    module = importlib.import_module(module_name)
    current = module.__dict__.get("torch")
    if current is None:
        return False
    _applied[f"torch_shim:{module_name}"] = reason or "模块内 torch.cuda.* 直接调用"
    npu_target = _target_device is not None and _target_device.type == "npu"
    if isinstance(current, _TorchModuleShim):
        # 幂等：已注入过的模块只把目标设备标记刷新一遍，不重新包一层代理。
        current.cuda.set_npu_target(npu_target)
        return False
    module.__dict__["torch"] = _TorchModuleShim(
        current, launch_policy_sm_count, npu_target=npu_target
    )
    return True


# ---------------------------------------------------------------------------
# 6. 放宽上游写死的 "必须是 CUDA 张量" 守卫
# ---------------------------------------------------------------------------

#: 需要放宽设备守卫的上游模块 -> (守卫消息里的特征子串或其元组, 原因)。
#: 这些守卫只检查 ``tensor.is_cuda``，不是数值正确性检查；上游写它们是因为后端只有 CUDA。
CUDA_GUARDS: dict[str, tuple[str, str]] = {
    "curobo._src.robot.loader.kinematics_loader": (
        "is not on cuda",
        (
            "_get_link_poses 在锁关节时用 FK 算固定变换，入口有 "
            "`if not q.is_cuda: log_and_raise`；FK 本身已走我们的派发层，"
            "这个守卫对非 CUDA 后端是误报"
        ),
    ),
    "curobo._src.optim.gradient.lbfgs": (
        "LBFGS requires a CUDA device",
        "LBFGSOptConfig.__post_init__ 里的设备守卫；L-BFGS 的算子已走我们的派发层",
    ),
    "curobo._src.trajectory.trajectory_spline": (
        ("SplineTrajectory supports CPU and CUDA storage", "Interpolation requires CUDA"),
        (
            "SplineTrajectory.__post_init__ 只认 cpu/cuda 存储、interpolate() 只认 CUDA；"
            "两者都只是设备守卫，插值算子 interpolate_spline 已由 install() 注入 torch 版"
        ),
    ),
}


def relax_cuda_guard(
    module_name: str, needle: str | tuple[str, ...], reason: str = ""
) -> bool:
    """把 ``module_name`` 里的 ``log_and_raise`` 换成只放过指定 CUDA 守卫消息的包装。

    包装只拦截消息包含 ``needle``（一条或多条特征子串）的调用（记一条 debug 日志后返回），
    其它消息原样抛出。如果上游改了守卫措辞，守卫会重新生效并响亮地失败，而不是被静默吞掉。

    Returns:
        bool: 本次是否实际做了替换。
    """
    needles = (needle,) if isinstance(needle, str) else tuple(needle)
    module = importlib.import_module(module_name)
    orig = module.__dict__.get("log_and_raise")
    if orig is None:
        return False
    _applied[f"cuda_guard:{module_name}"] = reason or f"放过 {needles!r} 守卫"
    if getattr(orig, "_cannrobo_relaxed", False):
        return False

    def log_and_raise(txt: str, *args, **kwargs):
        if any(n in str(txt) for n in needles):
            log.debug("cannrobo: 放过 %s 的 CUDA 守卫: %s", module_name, txt)
            return None
        return orig(txt, *args, **kwargs)

    log_and_raise.__doc__ = orig.__doc__
    log_and_raise.__wrapped__ = orig  # type: ignore[attr-defined]
    log_and_raise._cannrobo_relaxed = True  # type: ignore[attr-defined]
    module.__dict__["log_and_raise"] = log_and_raise
    return True


# ---------------------------------------------------------------------------
# 6b. dataclass __post_init__ 里 raise ValueError 的设备守卫
# ---------------------------------------------------------------------------


def relax_seed_fitter_cfg_guard() -> bool:
    """放过 ``BSplineTimeOptimalSeedFitterCfg.__post_init__`` 的 "requires a CUDA device" 守卫。

    针对 ``curobo._src.trajectory.trajectory_seed_fitter.BSplineTimeOptimalSeedFitterCfg``：
    它不用 ``log_and_raise`` 而是直接 ``raise ValueError``，所以不能走
    :func:`relax_cuda_guard`。守卫后面只剩一个 dtype 检查，这里拦住那条固定消息的
    ``ValueError`` 后把 dtype 检查补回来，其它消息原样抛出。种子拟合的算子
    （``trajectory_seed_fitter`` 后端）已走我们的派发层。幂等。

    Returns:
        bool: 本次是否实际做了替换。
    """
    module = importlib.import_module("curobo._src.trajectory.trajectory_seed_fitter")
    cls = module.BSplineTimeOptimalSeedFitterCfg
    needle = "BSplineTimeOptimalSeedFitter requires a CUDA device"
    _applied["cuda_guard:trajectory_seed_fitter.BSplineTimeOptimalSeedFitterCfg"] = (
        f"__post_init__ 里 raise ValueError('{needle}')，非 CUDA 下放过并补回 dtype 检查"
    )
    orig = cls.__post_init__
    if getattr(orig, "_cannrobo_relaxed", False):
        return False

    def __post_init__(self):
        try:
            orig(self)
        except ValueError as exc:
            if str(exc) != needle:
                raise
            log.debug("cannrobo: 放过 BSplineTimeOptimalSeedFitterCfg 的 CUDA 守卫")
            if self.device_cfg.dtype != torch.float32:
                raise ValueError("BSplineTimeOptimalSeedFitter requires float32") from None

    __post_init__.__doc__ = orig.__doc__
    __post_init__.__wrapped__ = orig  # type: ignore[attr-defined]
    __post_init__._cannrobo_relaxed = True  # type: ignore[attr-defined]
    cls.__post_init__ = __post_init__
    return True


# ---------------------------------------------------------------------------
# 7. Warp kernel -> 纯 torch 替代（仅 Warp 不支持的设备）
# ---------------------------------------------------------------------------

#: Warp kernel 的上游包装符号 -> ``cannrobo.warp_ref`` 里的替代类名。
#: 键是 ``(上游模块, 符号名)``。同一个类在定义模块和 ``from ... import`` 它的调用模块里
#: 各有一个名字，两处都要换；清单只含 FK、IK 与 pose 规划路径实际触达的 kernel
#: （``TransformPose`` 是 ``pose_multiply`` 广播分支用的同族 kernel，一并替换）。
#: ``sample_pose_reference`` 是普通函数而不是 ``autograd.Function``，替换方式相同。
WARP_KERNEL_PATCHES: dict[tuple[str, str], str] = {
    ("curobo._src.geom.transform", "BatchTransformPose"): "BatchTransformPose",
    ("curobo._src.geom.transform", "TransformPose"): "TransformPose",
    ("curobo._src.geom.transform", "PoseInverse"): "PoseInverse",
    ("curobo._src.geom.transform", "QuatToMatrix"): "QuatToMatrix",
    ("curobo._src.cost.wp_tool_pose", "ToolPoseDistance"): "ToolPoseDistance",
    ("curobo._src.cost.cost_tool_pose", "ToolPoseDistance"): "ToolPoseDistance",
    ("curobo._src.cost.wp_cspace_position", "PositionCSpaceFunction"): "PositionCSpaceFunction",
    ("curobo._src.cost.cost_cspace_position", "PositionCSpaceFunction"): "PositionCSpaceFunction",
    ("curobo._src.optim.util.levenberg_marquardt_step", "LevenbergMarquardtStep"): (
        "LevenbergMarquardtStep"
    ),
    ("curobo._src.solver.seed_ik.seed_ik_solver", "LevenbergMarquardtStep"): (
        "LevenbergMarquardtStep"
    ),
    # 以下是 pose 规划（图规划 + 轨迹优化 + 插值）路径额外触达的 kernel。
    ("curobo._src.trajectory.wp_pose_reference", "sample_pose_reference"): "sample_pose_reference",
    ("curobo._src.cost.cost_tool_pose", "sample_pose_reference"): "sample_pose_reference",
    ("curobo._src.cost.wp_torch_cspace_dist", "L2DistFunction"): "L2DistFunction",
    ("curobo._src.cost.cost_cspace_dist", "L2DistFunction"): "L2DistFunction",
    ("curobo._src.cost.wp_cspace_state", "StateCSpaceFunction"): "StateCSpaceFunction",
    ("curobo._src.cost.cost_cspace_state", "StateCSpaceFunction"): "StateCSpaceFunction",
    ("curobo._src.geom.collision.wp_autograd", "SphereObstacleCollision"): (
        "SphereObstacleCollision"
    ),
    ("curobo._src.geom.collision.checker_collision", "SphereObstacleCollision"): (
        "SphereObstacleCollision"
    ),
    ("curobo._src.geom.collision.wp_autograd", "SweptSphereObstacleCollision"): (
        "SweptSphereObstacleCollision"
    ),
    ("curobo._src.geom.collision.checker_collision", "SweptSphereObstacleCollision"): (
        "SweptSphereObstacleCollision"
    ),
    # 网格障碍：球体拟合与 SDF 查询用的 Warp 网格查询类（定义模块 + 三个按名字 import 的调用模块）。
    # 场景碰撞的 mesh 分支在 warp_ref.scene_collision 内部经 mesh_ids 接上，不需要额外符号。
    ("curobo._src.geom.sphere_fit.wp_mesh_query", "WarpMeshQuery"): "TorchMeshQuery",
    ("curobo._src.geom.sphere_fit.metrics", "WarpMeshQuery"): "TorchMeshQuery",
    ("curobo._src.geom.sphere_fit.fit_voxel", "WarpMeshQuery"): "TorchMeshQuery",
    ("curobo._src.geom.sphere_fit.fit_morphit", "WarpMeshQuery"): "TorchMeshQuery",
}

#: Warp 路径上需要替换的**类属性**（方法）-> ``cannrobo.warp_ref`` 里的替代函数名。
#: 键是 ``(上游模块, 类名, 属性名)``。与 :data:`WARP_KERNEL_PATCHES` 的区别：替代函数在
#: cpu/cuda 设备上会回调记录在 ``_cannrobo_original`` 上的上游原方法（同一进程里 cpu 上的
#: 上游 Warp 路径要继续可用），所以原方法必须在首次替换时记下。
#: 目前只有 ``MeshData``：``__post_init__`` 无条件 ``wp.device_from_torch(device)``（mps 上抛
#: ``Unsupported Torch device``），``_load_mesh_to_warp`` 构造 ``wp.Mesh``。
WARP_CLASS_ATTRIBUTE_PATCHES: dict[tuple[str, str, str], str] = {
    ("curobo._src.geom.data.data_mesh", "MeshData", "__post_init__"): "mesh_data_post_init",
    ("curobo._src.geom.data.data_mesh", "MeshData", "_load_mesh_to_warp"): "load_mesh_to_torch",
}


def warp_supports(device: Any) -> bool:
    """Warp 是否能在 ``device`` 上启动 kernel：只有 cpu 和 cuda。"""
    return torch.device(device).type in ("cpu", "cuda")


def patch_warp_kernels(device: torch.device | str) -> bool:
    """在 Warp 不支持的设备上，把上游的 Warp ``autograd.Function`` 换成纯 torch 版。

    针对 :data:`WARP_KERNEL_PATCHES` 列出的具体上游符号与 :data:`WARP_CLASS_ATTRIBUTE_PATCHES`
    列出的类方法；``device`` 是 cpu/cuda 时什么都
    不做并返回 ``False``（保持上游 Warp 路径）。替换类上记录 ``_cannrobo_original``
    指向上游原类，供对齐测试拿到 Warp 参考实现；重复调用是幂等的。

    Returns:
        bool: 是否对该设备生效（而不是本次是否实际替换了符号）。
    """
    if warp_supports(device):
        log.debug("cannrobo.compat: %s 由 Warp 原生支持，不替换 Warp kernel", device)
        return False

    from cannrobo import warp_ref

    for (module_name, symbol), ref_name in WARP_KERNEL_PATCHES.items():
        module = importlib.import_module(module_name)
        current = module.__dict__.get(symbol)
        if current is None:
            raise RuntimeError(f"{module_name} 里没有 {symbol}，上游结构已变更")
        replacement = getattr(warp_ref, ref_name)
        _applied[f"warp_ref:{module_name}.{symbol}"] = f"Warp kernel -> warp_ref.{ref_name}"
        if current is replacement:
            continue
        if getattr(replacement, "_cannrobo_original", None) is None:
            replacement._cannrobo_original = current
        module.__dict__[symbol] = replacement
    for (module_name, class_name, attribute), ref_name in WARP_CLASS_ATTRIBUTE_PATCHES.items():
        cls = getattr(importlib.import_module(module_name), class_name, None)
        if cls is None:
            raise RuntimeError(f"{module_name} 里没有 {class_name}，上游结构已变更")
        current = cls.__dict__.get(attribute)
        if current is None:
            raise RuntimeError(f"{module_name}.{class_name} 里没有 {attribute}，上游结构已变更")
        replacement = getattr(warp_ref, ref_name)
        _applied[f"warp_ref:{module_name}.{class_name}.{attribute}"] = (
            f"Warp 方法 -> warp_ref.{ref_name}（cpu/cuda 设备上回调原方法）"
        )
        if current is replacement:
            continue
        if getattr(replacement, "_cannrobo_original", None) is None:
            replacement._cannrobo_original = current
        setattr(cls, attribute, replacement)
    return True


# ---------------------------------------------------------------------------
# 7b. Warp CPU：打开多 lane 的 tile 执行
# ---------------------------------------------------------------------------


def enable_warp_cpu_blocks() -> bool:
    """让 Warp 在 cpu 设备上按真实 ``block_dim`` 执行 ``wp.launch_tiled``。

    Warp（1.19）的 cpu 设备默认把所有 tiled launch 的 ``block_dim`` 压成 1
    （``warp.config.enable_cpu_blocks = False``），只有 lane 0 会执行。上游的场景碰撞
    tile kernel（``geom/collision/wp_collision_kernel.py`` / ``wp_sweep_collision_kernel.py``）
    靠 lane 在球之间跨步（``sphere_lane += block_dim``），单 lane 下每个状态只检查第 0 个球，
    碰撞代价静默丢失——这是只在 CUDA 上验证过的假设。cpu 目标上在任何 kernel 启动之前打开
    这个开关；其它设备不用 Warp，不碰。幂等。

    Returns:
        bool: 本次是否实际改了开关。
    """
    import warp as wp

    _applied["warp_cpu_blocks"] = "warp.config.enable_cpu_blocks = True（tiled kernel 多 lane）"
    if getattr(wp.config, "enable_cpu_blocks", None) is None:
        raise RuntimeError("本机 Warp 没有 config.enable_cpu_blocks，版本与预期不符")
    if wp.config.enable_cpu_blocks:
        return False
    wp.config.enable_cpu_blocks = True
    log.info("cannrobo.compat: 已打开 warp.config.enable_cpu_blocks，tiled kernel 按多 lane 执行")
    return True


# ---------------------------------------------------------------------------
# 8. DeviceCfg.device 规范化：带上设备下标
# ---------------------------------------------------------------------------


def canonical_device(device: Any) -> torch.device:
    """把 ``device`` 规范成 torch 张量实际报告的形式：非 cpu 设备补上下标 0。

    ``torch.device("mps") != torch.device("mps", 0)``，而 mps 上创建的张量一律报告
    ``mps:0``。上游有几十处 ``tensor.device != device_cfg.device`` 的严格比较
    （``tool_pose_criteria``、``cost_tool_velocity_limit`` 等），CUDA 下之所以没问题是因为
    上游默认 ``torch.device("cuda", 0)`` 本来就带下标。cpu 设备没有下标，原样返回。
    """
    device = torch.device(device)
    if device.type != "cpu" and device.index is None:
        return torch.device(device.type, 0)
    return device


def patch_device_cfg_canonical_index() -> None:
    """让 ``DeviceCfg.__post_init__`` 把不带下标的非 cpu 设备规范成 ``<type>:0``。

    针对 ``curobo._src.types.device_cfg.DeviceCfg``：它是 frozen dataclass，上游的
    ``__post_init__`` 只把字符串转成 ``torch.device``；这里在其后追加
    :func:`canonical_device`。用户传 ``torch.device("mps")`` 时，配置里的设备与张量设备
    才能通过上游的 ``!=`` 比较。幂等。
    """
    module = importlib.import_module("curobo._src.types.device_cfg")
    cls = module.DeviceCfg
    _applied["device_cfg_canonical_index"] = "DeviceCfg.device 非 cpu 设备补下标 0"
    orig = cls.__post_init__
    if getattr(orig, "_cannrobo_canonical", False):
        return

    def __post_init__(self):
        orig(self)
        object.__setattr__(self, "device", canonical_device(self.device))

    __post_init__.__doc__ = orig.__doc__
    __post_init__.__wrapped__ = orig  # type: ignore[attr-defined]
    __post_init__._cannrobo_canonical = True  # type: ignore[attr-defined]
    cls.__post_init__ = __post_init__


# ---------------------------------------------------------------------------
# 9. 只能靠 CUDA 的模块：用明确报错的桩替代，让导入链走通
# ---------------------------------------------------------------------------

#: 模块顶层就 ``from cuda.core import ...`` 的上游模块 -> 需要暴露的类名列表。
#: 这些模块实现的是 CUDA 专属功能，但位于公开 API 的导入链上（例如
#: ``curobo.motion_planner`` -> ``solver_trajopt`` -> ``solver_timeopt`` ->
#: ``motion_trajectory_timeopt`` -> ``timeopt_solver``），没有 ``cuda-python`` 时整个
#: ``MotionPlanner`` 都导入不了。桩类只在**构造**时抛清晰的 ``RuntimeError``；随后
#: :func:`patch_timeopt_solver` 会把桩模块里的 ``CudaTimeOptSolver`` 换成 torch 版求解器，
#: 所以正常 ``install()`` 之后不会构造到桩类。
CUDA_ONLY_MODULES: dict[str, tuple[str, ...]] = {
    # IRLS 时间最优重定时求解器（``kernels/trajectory/timeopt/``）；torch 版见
    # backends/torch_ref/timeopt_solver.py，由 patch_timeopt_solver 注入。
    "curobo._src.trajectory.timeopt.timeopt_solver": ("CudaTimeOptSolver",),
}


def _make_cuda_only_stub(module_name: str, class_name: str) -> type:
    """生成 ``module_name.class_name`` 的桩类：构造即抛 ``RuntimeError``。"""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            f"cannrobo: {module_name}.{class_name} 是 CUDA 专属实现，"
            f"在 {_target_device} 上不可用（本机没有 cuda-python）。"
            "install() 会用 torch 版实现替换该类；走到这里说明 compat 的替换补丁没有生效"
        )

    stub = type(class_name, (), {"__init__": __init__, "__module__": module_name})
    stub.__doc__ = f"{module_name}.{class_name} 在非 CUDA 设备上的桩，构造即报错。"
    stub._cannrobo_cuda_only_stub = True  # type: ignore[attr-defined]
    return stub


def stub_cuda_only_module(module_name: str, class_names: tuple[str, ...]) -> bool:
    """若 ``module_name`` 因缺少 ``cuda`` 包而导入失败，就在 ``sys.modules`` 放一个桩模块。

    先尝试正常导入：能导入（装了 cuda-python）就什么都不做，保持上游行为；只有
    ``ModuleNotFoundError`` 且缺的是 ``cuda``/``cuda.*`` 时才放桩，其它导入错误原样抛出。
    桩模块只有 ``class_names`` 里的类，每个类构造即抛 ``RuntimeError``。幂等。

    Returns:
        bool: 本次是否实际放了桩。
    """
    import sys

    _applied[f"cuda_only_stub:{module_name}"] = (
        f"顶层 import cuda.core，非 CUDA 设备上用桩替代（{', '.join(class_names)} 构造即报错）"
    )
    existing = sys.modules.get(module_name)
    if existing is not None and getattr(existing, "_cannrobo_cuda_only_stub", False):
        return False
    try:
        importlib.import_module(module_name)
        return False
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing != "cuda" and not missing.startswith("cuda."):
            raise
    log.warning(
        "cannrobo: %s 需要 cuda-python，已用桩替代；%s 在 %s 上不可用",
        module_name,
        ", ".join(class_names),
        _target_device,
    )
    stub = types.ModuleType(module_name, f"{module_name} 的 cannrobo 桩（CUDA 专属功能）。")
    for class_name in class_names:
        setattr(stub, class_name, _make_cuda_only_stub(module_name, class_name))
    stub._cannrobo_cuda_only_stub = True  # type: ignore[attr-defined]
    stub.__all__ = list(class_names)  # type: ignore[attr-defined]
    sys.modules[module_name] = stub
    # 让 ``import a.b.c`` 之后的属性访问 ``a.b.c`` 也拿到桩。
    parent_name, _, child = module_name.rpartition(".")
    if parent_name:
        setattr(importlib.import_module(parent_name), child, stub)
    return True


# ---------------------------------------------------------------------------
# 9b. 自碰撞 launch 策略：shared memory 容量查询
# ---------------------------------------------------------------------------

#: 上游 ``cost/cost_self_collision.py`` 绕过派发层直接 ``from ... import`` 的模块与函数。
SELF_COLLISION_POLICY_MODULE = "curobo._src.curobolib.backends.cuda_core_backend.geometry"
SELF_COLLISION_POLICY_FUNCTIONS = (
    "get_self_collision_shared_memory_size",
    "get_device_max_shared_memory",
)


def stub_self_collision_shared_memory_policy() -> bool:
    """在没有 cuda-python 时，为自碰撞的 shared memory 容量查询放一个 torch 语义的桩模块。

    上游 ``SelfCollisionCost.__init__``（``cost/cost_self_collision.py``）在
    ``use_link_aabb`` 时直接从上游 ``cuda_core_backend.geometry`` 导入
    ``get_self_collision_shared_memory_size`` 和 ``get_device_max_shared_memory``，不走派发层；
    该模块顶层 ``from cuda.core import LaunchConfig``，没有 cuda-python 就导入失败。高自由度
    机器人（如人形 g1，``use_link_aabb=True``）因此连代价函数都构造不出来。

    这两个函数只用来决定 "AABB 加速的自碰撞 kernel 是否放得进 SM 的 shared memory，放不下就
    退回精确 kernel"，是 CUDA 的 launch 策略。非 CUDA 后端的 ``self_collision_distance`` 与
    ``self_collision_distance_link_aabb`` 都是纯 torch 实现，没有 shared memory 限制，桩里
    两者都返回 0（0 字节需求 vs 0 字节上限 -> "放得下"），上游于是始终选 AABB 路径。
    ``get_device_max_shared_memory`` 收到 CUDA 设备时抛错而不是返回 0：那说明走进了本不该
    由桩回答的路径。能正常导入上游模块（装了 cuda-python）时什么都不做。幂等。

    Returns:
        bool: 本次是否实际放了桩。
    """
    import sys

    _applied[f"cuda_only_stub:{SELF_COLLISION_POLICY_MODULE}"] = (
        "自碰撞 shared memory 容量查询 -> 非 CUDA 设备上恒为 0（总走 AABB 路径）"
    )
    existing = sys.modules.get(SELF_COLLISION_POLICY_MODULE)
    if existing is not None and getattr(existing, "_cannrobo_cuda_only_stub", False):
        return False
    try:
        importlib.import_module(SELF_COLLISION_POLICY_MODULE)
        return False
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing != "cuda" and not missing.startswith("cuda."):
            raise

    def get_self_collision_shared_memory_size(
        num_spheres: int,
        num_collision_links: int = 0,
        sum_collisions: bool = False,
        per_sphere_max_collisions: bool = False,
    ) -> int:
        """非 CUDA 后端的自碰撞算子不用 shared memory，需求恒为 0 字节。"""
        return 0

    def get_device_max_shared_memory(device) -> int:
        """非 CUDA 设备没有 shared memory 的概念，上限记为 0 字节；CUDA 设备不该问到这里。"""
        if _is_cuda(device):
            raise RuntimeError(
                "cannrobo: get_device_max_shared_memory 收到 CUDA 设备，但本机没有 "
                "cuda-python，上游 CUDA 后端不可用"
            )
        return 0

    log.warning(
        "cannrobo: %s 需要 cuda-python，已用桩替代；自碰撞 shared memory 容量查询在 %s 上恒为 0",
        SELF_COLLISION_POLICY_MODULE,
        _target_device,
    )
    stub = types.ModuleType(
        SELF_COLLISION_POLICY_MODULE, f"{SELF_COLLISION_POLICY_MODULE} 的 cannrobo 桩（launch 策略）。"
    )
    stub.get_self_collision_shared_memory_size = get_self_collision_shared_memory_size
    stub.get_device_max_shared_memory = get_device_max_shared_memory
    stub._cannrobo_cuda_only_stub = True  # type: ignore[attr-defined]
    stub.__all__ = list(SELF_COLLISION_POLICY_FUNCTIONS)  # type: ignore[attr-defined]
    sys.modules[SELF_COLLISION_POLICY_MODULE] = stub
    parent_name, _, child = SELF_COLLISION_POLICY_MODULE.rpartition(".")
    setattr(importlib.import_module(parent_name), child, stub)
    return True


# ---------------------------------------------------------------------------
# 9c. RRT 图规划器：CUDA 专属，非 CUDA 设备上明确禁用
# ---------------------------------------------------------------------------

#: 定义 ``_resolve_graph_planner_selection``（``MotionPlannerCfg`` 的算法校验）的上游模块。
MOTION_PLANNER_CFG_MODULE = "curobo._src.motion.motion_planner_cfg"
#: 定义 ``MPCSolverCfg``（``use_graph_seed`` 会创建 RRT 规划器）的上游模块。
MPC_CFG_MODULE = "curobo._src.solver.solver_mpc_cfg"


def _rrt_unavailable_message(where: str) -> str:
    return (
        f"cannrobo: {where} 需要 RRT 图规划器，而上游 RRT（graph_planner/rrt/）自带 CUDA 模板 "
        f"kernel，在 {_target_device} 上不可用；MotionPlanner 请用 graph_planner_algorithm='prm'，"
        "MPC 请用 use_graph_seed=False 并通过 update_goal_tool_poses 设定目标"
    )


def disable_rrt_graph_planner() -> bool:
    """非 CUDA 设备上把选择 RRT 的配置入口改成清晰报错，而不是在首次规划时才失败。

    上游 RRT（``graph_planner/rrt/``）直接生成并启动 CUDA 模板 kernel，其输入校验
    ``_validate_cuda_tensor`` 要到 **warmup/plan 时**才抛 "start_nodes must be a CUDA tensor"，
    配置与构造阶段都不会报错。这里在两个配置入口提前拦截并留一条 warning：

    - ``motion_planner_cfg._resolve_graph_planner_selection``：``MotionPlannerCfg`` 的
      ``__post_init__`` 用它校验 ``graph_planner_algorithm``，选 ``"rrt"`` 时抛 ``RuntimeError``
      （上游默认 ``"prm"`` 不受影响，PRM 只经 rollout 用到已替换的运动学/碰撞）；
    - ``MPCSolverCfg.create``：``use_graph_seed=True`` 会构造 ``BiRRTPlanner``，同样抛错。

    ``MotionRetargeter`` 内部的 IK/MPC 都不开图种子，不受影响。幂等。

    Returns:
        bool: 本次是否实际做了替换。
    """
    planner_cfg = importlib.import_module(MOTION_PLANNER_CFG_MODULE)
    mpc_cfg = importlib.import_module(MPC_CFG_MODULE)
    _applied["rrt_disabled"] = (
        "非 CUDA 设备上 graph_planner_algorithm='rrt' / MPC use_graph_seed=True 在配置阶段即报错"
    )
    orig_resolve = planner_cfg.__dict__.get("_resolve_graph_planner_selection")
    if orig_resolve is None:
        raise RuntimeError(f"{MOTION_PLANNER_CFG_MODULE} 里没有 _resolve_graph_planner_selection，上游结构已变更")
    if getattr(orig_resolve, "_cannrobo_rrt_guard", False):
        return False

    def _resolve_graph_planner_selection(graph_planner_algorithm: str) -> str:
        algorithm = orig_resolve(graph_planner_algorithm)
        if planner_cfg.is_rrt_graph_planner_algorithm(algorithm):
            message = _rrt_unavailable_message(f"graph_planner_algorithm={algorithm!r}")
            log.warning(message)
            raise RuntimeError(message)
        return algorithm

    _resolve_graph_planner_selection.__doc__ = orig_resolve.__doc__
    _resolve_graph_planner_selection.__wrapped__ = orig_resolve  # type: ignore[attr-defined]
    _resolve_graph_planner_selection._cannrobo_rrt_guard = True  # type: ignore[attr-defined]
    planner_cfg.__dict__["_resolve_graph_planner_selection"] = _resolve_graph_planner_selection

    cls = mpc_cfg.MPCSolverCfg
    orig_create = inspect.getattr_static(cls, "create")
    orig_create_fn = getattr(orig_create, "__func__", None)
    if orig_create_fn is None:
        raise RuntimeError("MPCSolverCfg.create 不再是 staticmethod，上游结构已变更")

    def create(*args, use_graph_seed: bool = False, **kwargs):
        if use_graph_seed:
            message = _rrt_unavailable_message("MPCSolverCfg.create(use_graph_seed=True)")
            log.warning(message)
            raise RuntimeError(message)
        return orig_create_fn(*args, use_graph_seed=use_graph_seed, **kwargs)

    create.__doc__ = orig_create_fn.__doc__
    create.__wrapped__ = orig_create_fn  # type: ignore[attr-defined]
    cls.create = staticmethod(create)
    return True


# ---------------------------------------------------------------------------
# 10. 时间最优重定时求解器：CudaTimeOptSolver -> torch 版 TimeOptSolver
# ---------------------------------------------------------------------------

#: 定义 ``CudaTimeOptSolver`` 的上游模块（无 cuda-python 时是 :func:`stub_cuda_only_module` 的桩）。
TIMEOPT_SOLVER_MODULE = "curobo._src.trajectory.timeopt.timeopt_solver"
#: 按名字 import 了 ``CudaTimeOptSolver`` 的调用方，需要一并替换自己命名空间里的绑定。
TIMEOPT_CALLER_MODULE = "curobo._src.motion.motion_trajectory_timeopt"


def _timeopt_solver_class() -> type:
    """当前已注入后端包里的 ``timeopt_solver.TimeOptSolver``；未 install 时取 torch_ref。"""
    from cannrobo import backends

    name = backends.installed() or "torch_ref"
    module = importlib.import_module(f"{backends.BACKENDS[name]}.timeopt_solver")
    return module.TimeOptSolver


def patch_timeopt_solver() -> bool:
    """把上游 ``CudaTimeOptSolver`` 换成 torch 版 ``TimeOptSolver``。

    针对 :data:`TIMEOPT_SOLVER_MODULE` 与 :data:`TIMEOPT_CALLER_MODULE` 两个命名空间里的
    ``CudaTimeOptSolver`` 符号：前者可能是上游真模块（装了 cuda-python 但目标不是 CUDA）或
    :func:`stub_cuda_only_module` 放的桩，后者在导入时已按名字绑定了该类，所以要分别替换。
    替换类上记录 ``_cannrobo_original`` 指向上游原类（桩不算）。幂等。

    Returns:
        bool: 本次是否实际替换了符号。
    """
    replacement = _timeopt_solver_class()
    _applied[f"timeopt_solver:{TIMEOPT_SOLVER_MODULE}.CudaTimeOptSolver"] = (
        f"CudaTimeOptSolver -> {replacement.__module__}.{replacement.__name__}"
    )
    changed = False
    for module_name in (TIMEOPT_SOLVER_MODULE, TIMEOPT_CALLER_MODULE):
        module = importlib.import_module(module_name)
        current = module.__dict__.get("CudaTimeOptSolver")
        if current is None:
            raise RuntimeError(f"{module_name} 里没有 CudaTimeOptSolver，上游结构已变更")
        if current is replacement:
            continue
        if getattr(replacement, "_cannrobo_original", None) is None and not getattr(
            current, "_cannrobo_cuda_only_stub", False
        ):
            replacement._cannrobo_original = current
        module.__dict__["CudaTimeOptSolver"] = replacement
        changed = True
    return changed


def relax_trajectory_timeopt_guard() -> bool:
    """放过 ``TrajectoryTimeOpt.__init__`` 的 "requires a CUDA float32 model" 守卫并补回 dtype 检查。

    守卫是一条合并了设备与 dtype 的固定消息，用 :func:`relax_cuda_guard` 放过后 dtype 检查
    也没了，这里在 ``__init__`` 外再包一层把 float32 检查补回来。求解器
    （:func:`patch_timeopt_solver`）与采样算子（``backends.install`` 注入的
    ``trajectory_timeopt``）都已是 torch 版。幂等。

    Returns:
        bool: 本次是否实际包装了 ``__init__``。
    """
    needle = "Trajectory timeopt requires a CUDA float32 model"
    relax_cuda_guard(
        TIMEOPT_CALLER_MODULE,
        needle,
        "TrajectoryTimeOpt.__init__ 的设备守卫；求解器与采样算子已换成 torch 版",
    )
    module = importlib.import_module(TIMEOPT_CALLER_MODULE)
    cls = module.TrajectoryTimeOpt
    _applied["cuda_guard:motion_trajectory_timeopt.TrajectoryTimeOpt.dtype"] = (
        f"放过 '{needle}' 后在 __init__ 外补回 float32 dtype 检查"
    )
    orig = cls.__init__
    if getattr(orig, "_cannrobo_relaxed", False):
        return False

    def __init__(self, config):
        if config.robot.device_cfg.dtype != torch.float32:
            raise ValueError("Trajectory timeopt requires a float32 model")
        orig(self, config)

    __init__.__doc__ = orig.__doc__
    __init__.__wrapped__ = orig  # type: ignore[attr-defined]
    __init__._cannrobo_relaxed = True  # type: ignore[attr-defined]
    cls.__init__ = __init__
    return True


# ---------------------------------------------------------------------------
# 11. uint32 的 ones：昇腾的 aclnn 算子不收 DT_UINT32
# ---------------------------------------------------------------------------

#: 上游 ``KinematicsParams`` 所在模块。
KINEMATICS_PARAMS_MODULE = "curobo._src.robot.types.kinematics_params"


#: 用 ``torch.ones``/``torch.ones_like`` 造 uint32 张量的上游模块 ->
#: （说明, 是否必须保持 uint32 dtype）。昇腾上这两个调用会抛
#: ``aclnnInplaceOne`` / ``aclnnInplaceFillScalar ... DT_UINT32``。
#:
#: 第二项为 ``True`` 表示下游会校验 dtype 必须是 ``uint32``（只能用 int32 的 uint32
#: 视图）；为 ``False`` 表示上游随后还会对该张量做 ``fill_`` 这类原地操作，昇腾上
#: uint32 的原地算子同样没有实现，只能整条链路留在 int32 位型。
#: ``data_mesh`` 的 ``__post_init__`` 在非 Warp 设备上已被 ``warp_ref.mesh_data_post_init``
#: 替换（那边按同样规则选 dtype），仍然列进来是为了 cpu/cuda 上回调原方法的那条路径。
UINT32_ONES_MODULES: dict[str, tuple[str, bool]] = {
    "curobo._src.geom.data.data_cuboid": ("CuboidData.__post_init__ 的 obstacle_layers", False),
    "curobo._src.geom.data.data_capsule": ("CapsuleData.__post_init__ 的 obstacle_layers", False),
    "curobo._src.geom.data.data_cylinder": ("CylinderData.__post_init__ 的 obstacle_layers", False),
    "curobo._src.geom.data.data_mesh": ("MeshData.__post_init__ 的 obstacle_layers", False),
    "curobo._src.geom.data.data_voxel": ("VoxelData.__post_init__ 的 obstacle_layers", False),
    "curobo._src.geom.collision.buffer_collision": (
        (
            "CollisionBuffer 的 default_sphere_collision_mask；checker_collision 校验它"
            "必须是 contiguous uint32，所以只能用 int32 的 uint32 视图"
        ),
        True,
    ),
}


class _Uint32OnesTorchShim(types.ModuleType):
    """``torch`` 的薄代理：只改写 ``ones`` / ``ones_like`` 的 uint32 情形，其余转发真 ``torch``。

    昇腾的 ``aclnnInplaceOne`` / ``aclnnInplaceFillScalar`` 的 dtype 支持表里没有
    ``DT_UINT32``，``torch.ones(..., dtype=torch.uint32)`` 直接抛。替代构造是 int32 的
    ``ones``：

    - ``keep_uint32_view=True``：再 ``view(torch.uint32)``，dtype 与上游一致（cpu/mps
      上原本就能用 uint32，保持现有行为）。
    - ``keep_uint32_view=False``（昇腾）：**留在 int32**。因为昇腾上 uint32 张量的
      ``fill_``、比较、位运算同样没有实现，上游随后的 ``obstacle_layers[i].fill_(1)``
      会再炸一次；而障碍层掩码的所有消费端（上游
      ``data_collision_layers.collision_layers_from_torch``、我们的
      ``warp_ref.scene_collision`` 与 ``metal.scene_collision``）都是按 int32 读位，
      位型不变、语义不变。
    """

    def __init__(self, real: types.ModuleType, keep_uint32_view: bool = True):
        super().__init__(real.__name__, real.__doc__)
        self.__dict__["_real"] = real
        self.__dict__["_keep_uint32_view"] = keep_uint32_view

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_real"], name)

    def _int32_ones(self, factory, args, kwargs):
        """用 int32 调 ``factory``，再按策略决定是否 ``view(torch.uint32)``。"""
        ones = factory(*args, **{**kwargs, "dtype": torch.int32})
        return ones.view(torch.uint32) if self.__dict__["_keep_uint32_view"] else ones

    def ones(self, *args, **kwargs):
        real = self.__dict__["_real"]
        if kwargs.get("dtype") is torch.uint32:
            return self._int32_ones(real.ones, args, kwargs)
        return real.ones(*args, **kwargs)

    def ones_like(self, input, *args, **kwargs):  # 参数名对齐 torch
        real = self.__dict__["_real"]
        if kwargs.get("dtype") is torch.uint32:
            return self._int32_ones(real.ones_like, (input, *args), kwargs)
        return real.ones_like(input, *args, **kwargs)


def patch_module_uint32_ones(
    module_name: str, reason: str = "", keep_uint32_view: bool = True
) -> bool:
    """把 ``module_name`` 里的全局名 ``torch`` 换成 :class:`_Uint32OnesTorchShim`。幂等。

    Args:
        module_name: 要注入的上游模块。
        reason: 登记在 :func:`applied` 里的说明。
        keep_uint32_view: 见 :class:`_Uint32OnesTorchShim`；昇腾上传 ``False``。

    Returns:
        bool: 本次是否实际做了替换（已替换过或模块没有 ``torch`` 全局名时返回 False）。
    """
    module = importlib.import_module(module_name)
    current = module.__dict__.get("torch")
    if current is None:
        return False
    tail = "，仍按 uint32 视图返回" if keep_uint32_view else "，掩码整条链路留在 int32"
    _applied[f"uint32_ones:{module_name}"] = (
        reason or "torch.ones(dtype=uint32)"
    ) + "；昇腾不支持 DT_UINT32 的 fill" + tail
    if isinstance(current, _Uint32OnesTorchShim):
        if current.__dict__["_keep_uint32_view"] == keep_uint32_view:
            return False
        current.__dict__["_keep_uint32_view"] = keep_uint32_view
        return True
    module.__dict__["torch"] = _Uint32OnesTorchShim(current, keep_uint32_view)
    return True


def patch_sphere_collision_mask_alloc() -> bool:
    """让 ``KinematicsParams`` 的 ``sphere_collision_mask`` 用 int32 的 ones 按位重解释成 uint32。

    针对 ``curobo._src.robot.types.kinematics_params.KinematicsParams.__post_init__``：
    它在掩码缺省时 ``torch.ones(..., dtype=torch.uint32, device=...)``，而昇腾的
    ``aclnnInplaceOne`` / ``aclnnZero`` / ``aclnnNe`` 等算子的 dtype 支持表里没有
    ``DT_UINT32``（报 "Tensor self not implemented for DT_UINT32"），``ones`` 直接抛。
    ``torch.empty`` 和 int32 -> uint32 的 ``view`` 在昇腾上都可用，所以这里在原
    ``__post_init__`` 之前先把掩码填好（全 1 = 所有球参与碰撞，与上游语义一致），
    上游那条分支就不会再走到 ``ones``。上游随后的
    ``_validate_sphere_collision_mask`` 要求 uint32 且 contiguous，``view`` 两者都满足。

    各设备行为一致（cpu/mps 上原本的 ``ones`` 也能用，这里只是换了构造方式，值与
    dtype 不变），所以不按设备分支。幂等。

    Returns:
        bool: 本次是否实际包装了 ``__post_init__``。
    """
    module = importlib.import_module(KINEMATICS_PARAMS_MODULE)
    cls = module.KinematicsParams
    _applied["sphere_collision_mask_alloc"] = (
        "KinematicsParams 的 sphere_collision_mask 改用 int32 ones 的 uint32 视图"
        "（昇腾 aclnn 不支持 DT_UINT32 的 ones）"
    )
    orig = cls.__post_init__
    if getattr(orig, "_cannrobo_u32_alloc", False):
        return False

    def __post_init__(self):
        if self.link_spheres is not None and self.sphere_collision_mask is None:
            self.sphere_collision_mask = torch.ones(
                self.link_spheres.shape[:2],
                dtype=torch.int32,
                device=self.link_spheres.device,
            ).view(torch.uint32)
        orig(self)

    __post_init__.__doc__ = orig.__doc__
    __post_init__.__wrapped__ = orig  # type: ignore[attr-defined]
    __post_init__._cannrobo_u32_alloc = True  # type: ignore[attr-defined]
    cls.__post_init__ = __post_init__
    return True


# ---------------------------------------------------------------------------
# 12. 非 CUDA 热路径主机/PRM 编排优化（零上游源码改动，逐位等价）
# ---------------------------------------------------------------------------


class _NoopRecordFunction:
    """未开启 profiler 时替代 ``torch.autograd.profiler.record_function`` 的空包装。

    既支持 ``@profiler.record_function("name")`` 装饰器（直接返回原函数，消除热路径上的
    ``_record_function_enter_new`` / ``_record_function_exit`` 派发与 Python 包装帧），
    也支持 ``with profiler.record_function("name"):`` 上下文写法。
    """

    __slots__ = ("name",)
    _cannrobo_noop = True

    def __init__(self, name: str = "", args: Any = None):
        self.name = name

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> bool:
        return False

    def __call__(self, func: Any) -> Any:
        return func


def patch_profiler_record_function() -> bool:
    """在未请求分析时把 ``record_function`` 替换成零开销空实现。

    上游 cuRobo 在 ~196 处热路径方法上挂了 ``@profiler.record_function(...)``
    （同时覆盖 ``torch.autograd.profiler`` 与 ``torch.profiler`` 两个入口），
    即便不开启 profiler，每次调用仍产生 ``_record_function_enter_new`` /
    ``_record_function_exit`` 派发（IK 占 542/3035、MPC 占 4914/20275）。
    在 :func:`apply` 开头（早于上游模块导入）替换后，所有装饰器在导入期直接返回原函数。
    环境变量 ``CANNROBO_KEEP_PROFILER=1`` 可保留原实现以供 PyTorch profiler 采集。幂等。

    Returns:
        bool: 本次是否实际做了替换。
    """
    if os.getenv("CANNROBO_KEEP_PROFILER", "0") == "1":
        return False

    import torch.autograd.profiler as autograd_prof
    import torch.profiler as torch_prof

    _applied["profiler_record_function"] = (
        "未开启分析时 record_function 退化为零开销空实现（CANNROBO_KEEP_PROFILER=1 可恢复）"
    )
    changed = False
    for mod in (autograd_prof, torch_prof):
        current = getattr(mod, "record_function", None)
        if current is None or getattr(current, "_cannrobo_noop", False):
            continue
        if getattr(_NoopRecordFunction, "_cannrobo_original", None) is None:
            _NoopRecordFunction._cannrobo_original = current  # type: ignore[attr-defined]
        mod.record_function = _NoopRecordFunction  # type: ignore[assignment]
        changed = True
    return changed


def patch_halton_reset() -> bool:
    """用位生成器状态快照替代 ``HaltonSequencer.reset`` 里的 ``copy.deepcopy``。

    SciPy ``Halton.reset()`` 每次重置都对 ``rng_seed`` 做一次完整的 ``copy.deepcopy``；
    构造时缓存 ``qmc.rng.bit_generator.state``，重置时直接恢复该状态并清零
    ``qmc.num_generated``，生成序列与上游逐位一致。幂等。

    Returns:
        bool: 本次是否实际做了替换。
    """
    module = importlib.import_module("curobo._src.util.sampling.sequencer_halton")
    cls = module.HaltonSequencer
    _applied["halton_reset"] = "HaltonSequencer.reset 改用 bit_generator.state 快照恢复（逐位等价）"
    if getattr(cls.reset, "_cannrobo_fast_halton", False):
        return False

    orig_init = cls.__init__
    orig_reset = cls.reset

    @wraps(orig_init)
    def __init__(self, ndims: int, seed: int = 123, scramble: bool = True):
        orig_init(self, ndims, seed=seed, scramble=scramble)
        try:
            self._cannrobo_rng_state = self.qmc.rng.bit_generator.state
        except AttributeError:
            self._cannrobo_rng_state = None

    @wraps(orig_reset)
    def reset(self) -> None:
        state = getattr(self, "_cannrobo_rng_state", None)
        if state is None:
            rng_seed = getattr(self.qmc, "rng_seed", None)
            bg = getattr(rng_seed, "bit_generator", None)
            if bg is not None:
                state = bg.state
                self._cannrobo_rng_state = state
        if state is not None:
            self.qmc.rng.bit_generator.state = state
            self.qmc.num_generated = 0
            return
        orig_reset(self)

    __init__._cannrobo_fast_halton = True  # type: ignore[attr-defined]
    reset._cannrobo_fast_halton = True  # type: ignore[attr-defined]
    cls.__init__ = __init__
    cls.reset = reset
    return True


def patch_prm_node_manager() -> bool:
    """消除 PRM 节点去重、路网入库、连边回传与椭球采样的冗余同步和 3D 广播分配。

    针对四个具体上游符号（数值与节点编号分配与上游完全一致）：

    1. ``DistanceNeighborCalculator.jit_get_unique_nodes``：把布尔掩码写零
       ``dist[mask] = 0.0`` 换成无同步的 ``torch.where``；NPU 上用 ``np.unique`` 绕开
       AiCPU ``torch.unique``，MPS/CPU 上留在设备端避免额外 H2D。
    2. ``GraphNodeManager.add_nodes_to_roadmap``：把 ``(M, V, D)`` 3D 广播距离换成
       2D ``torch.cdist(..., compute_mode="donot_use_mm_for_euclid_dist")``，并用
       ``cumsum`` + ``torch.where`` 消除 ``_jit_add_new_nodes`` 里的多次 ``.any()``
       与 ``masked_scatter_`` 同步。
    3. ``GraphNodeManager.register_nodes_and_connections``：把 3 次独立的 D2H 拷贝
       合并成单次 ``torch.stack(...).cpu().numpy()``。
    4. ``NodeSamplingStrategy.jit_transform_unit_ball_to_ellipsoid_householder``：
       把两个标量张量 ``if`` 分支换成设备端 ``torch.where``，消除每次椭球采样的两次主机同步。

    幂等。

    Returns:
        bool: 本次是否实际做了替换。
    """
    dist_mod = importlib.import_module("curobo._src.graph_planner.graph.node_distance")
    mgr_mod = importlib.import_module("curobo._src.graph_planner.graph.node_manager")
    samp_mod = importlib.import_module("curobo._src.graph_planner.graph.node_sampling_strategy")
    dist_cls = dist_mod.DistanceNeighborCalculator
    mgr_cls = mgr_mod.GraphNodeManager
    samp_cls = samp_mod.NodeSamplingStrategy

    _applied["prm_node_manager"] = (
        "PRM 节点管理与椭球采样：2D cdist、无布尔掩码同步、单次 D2H 合并与设备端 where"
    )
    if getattr(mgr_cls.add_nodes_to_roadmap, "_cannrobo_fast_prm", False):
        return False

    orig_unique = dist_cls.jit_get_unique_nodes
    orig_add_nodes = mgr_cls.add_nodes_to_roadmap
    orig_register = mgr_cls.register_nodes_and_connections
    orig_householder = samp_cls.jit_transform_unit_ball_to_ellipsoid_householder

    def _fast_jit_get_unique_nodes(
        nodes: torch.Tensor,
        distance_weight: torch.Tensor,
        node_similarity_threshold: float,
        action_dim: int,
    ):
        node_positions = nodes[:, :action_dim] * distance_weight
        dist_node = torch.cdist(
            node_positions,
            node_positions,
            p=2.0,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        if node_similarity_threshold > 0.0:
            dist_node = torch.where(
                dist_node <= node_similarity_threshold,
                dist_node.new_zeros(()),
                dist_node,
            )
        _, idx = torch.min(dist_node, dim=-1)
        if nodes.device.type == "npu":
            u_idx_np, inv_np = np.unique(idx.cpu().numpy(), return_inverse=True)
            u_idx = torch.from_numpy(u_idx_np).to(device=nodes.device, non_blocking=True)
            inv = torch.from_numpy(inv_np).to(device=nodes.device, non_blocking=True)
            return nodes.index_select(0, u_idx), inv
        unique_idx, inverse_idx = torch.unique(idx, return_inverse=True)
        return nodes.index_select(0, unique_idx), inverse_idx

    @wraps(orig_add_nodes)
    def _fast_add_nodes_to_roadmap(
        self, nodes: torch.Tensor, add_exact_node: bool = False
    ) -> torch.Tensor:
        d = self.action_dim
        used = self._used_node_count
        if len(nodes.shape) != 2 or nodes.shape[1] != d or used == 0:
            return orig_add_nodes(self, nodes, add_exact_node=add_exact_node)

        sim_thresh = 0.0 if add_exact_node else self.config.cspace_similarity_threshold
        unique_nodes, n_inv = self.distance_calculator.get_unique_nodes(nodes, sim_thresh)

        w = self.distance_calculator.cspace_distance_weight
        u_pos = unique_nodes[:, :d] * w
        valid_pos = self._preallocated_node_buffer[:used, :d] * w
        dist_rm = torch.cdist(
            u_pos,
            valid_pos,
            p=2.0,
            compute_mode="donot_use_mm_for_euclid_dist",
        )
        dist, closest_idx = torch.min(dist_rm, dim=-1)

        node_exists = dist <= sim_thresh
        new_mask = ~node_exists
        n_unique = unique_nodes.shape[0]
        dev = unique_nodes.device
        dtype = unique_nodes.dtype

        if dev.type == "npu":
            exists_np = node_exists.cpu().numpy()
            closest_np = closest_idx.cpu().numpy()
            add_pos = np.flatnonzero(~exists_np)
            n_add = int(add_pos.size)
            if self._preallocated_node_buffer.shape[0] <= used + n_add:
                return orig_add_nodes(self, nodes, add_exact_node=add_exact_node)
            out_idx_np = closest_np.astype(np.float32, copy=True)
            if n_add > 0:
                if n_add == n_unique:
                    to_add = unique_nodes
                else:
                    add_idx_t = torch.from_numpy(add_pos).to(device=dev, non_blocking=True)
                    to_add = unique_nodes.index_select(0, add_idx_t)
                new_ids = torch.arange(used, used + n_add, device=dev, dtype=dtype)
                self._preallocated_node_buffer[used : used + n_add, :d].copy_(to_add)
                self._preallocated_node_buffer[used : used + n_add, d].copy_(new_ids)
                out_idx_np[add_pos] = np.arange(used, used + n_add, dtype=np.float32)
                self._used_node_count = used + n_add
            idx_col = torch.from_numpy(out_idx_np).to(
                device=dev, dtype=dtype, non_blocking=True
            ).unsqueeze(1)
            node_set_u = torch.cat([unique_nodes, idx_col], dim=-1)
            return node_set_u.index_select(0, n_inv)

        add_idx = torch.nonzero(new_mask, as_tuple=False).squeeze(1)
        n_add = int(add_idx.shape[0])
        if self._preallocated_node_buffer.shape[0] <= used + n_add:
            return orig_add_nodes(self, nodes, add_exact_node=add_exact_node)

        if n_add == 0:
            out_idx = closest_idx.to(dtype=dtype)
        elif n_add == n_unique:
            new_ids = torch.arange(used, used + n_add, device=dev, dtype=dtype)
            self._preallocated_node_buffer[used : used + n_add, :d].copy_(unique_nodes)
            self._preallocated_node_buffer[used : used + n_add, d].copy_(new_ids)
            self._used_node_count = used + n_add
            out_idx = new_ids
        else:
            to_add = unique_nodes.index_select(0, add_idx)
            new_ids = torch.arange(used, used + n_add, device=dev, dtype=dtype)
            self._preallocated_node_buffer[used : used + n_add, :d].copy_(to_add)
            self._preallocated_node_buffer[used : used + n_add, d].copy_(new_ids)
            self._used_node_count = used + n_add
            new_prefix = torch.cumsum(new_mask.to(torch.int64), dim=0)
            new_slot_ids = (used - 1 + new_prefix).to(dtype=dtype)
            out_idx = torch.where(node_exists, closest_idx.to(dtype=dtype), new_slot_ids)

        node_set_u = torch.cat([unique_nodes, out_idx.unsqueeze(1)], dim=-1)
        return node_set_u.index_select(0, n_inv)

    @wraps(orig_register)
    def _fast_register_nodes_and_connections(
        self, node_set: torch.Tensor, start_nodes: torch.Tensor, add_exact_node: bool = False
    ):
        d = self.action_dim
        nodes_in_roadmap = self.add_nodes_to_roadmap(
            nodes=node_set[:, :d], add_exact_node=add_exact_node
        )
        edge_distance = self.distance_calculator.calculate_weighted_distance(
            start_nodes[:, :d], nodes_in_roadmap[:, :d]
        )
        triples = (
            torch.stack(
                [
                    start_nodes[:, d].to(dtype=edge_distance.dtype),
                    nodes_in_roadmap[:, d].to(dtype=edge_distance.dtype),
                    edge_distance,
                ],
                dim=1,
            )
            .to(device="cpu")
            .numpy()
        )
        s_ids = triples[:, 0].astype(np.int64).tolist()
        g_ids = triples[:, 1].astype(np.int64).tolist()
        dists = triples[:, 2].tolist()
        edge_list = [[s_ids[x], g_ids[x], dists[x]] for x in range(len(dists))]
        self.graph_path_finder.add_edges(edge_list)
        return True

    def _fast_householder(
        x_start: torch.Tensor,
        x_goal: torch.Tensor,
        distance_weight: torch.Tensor,
        max_sampling_radius: torch.Tensor,
        action_dim: int,
        rot_frame_col: torch.Tensor,
        unit_ball_samples: torch.Tensor,
        low_bounds: torch.Tensor,
        high_bounds: torch.Tensor,
    ) -> torch.Tensor:
        direction = x_goal - x_start
        direction_norm = torch.norm(direction * distance_weight)
        min_sampling_radius = direction_norm
        direction = direction / direction_norm

        e1 = torch.zeros_like(direction)
        e1[0] = 1.0
        sign = torch.where(direction[0] >= 0.0, -1.0, 1.0)
        v = direction + sign * e1
        v_norm = torch.norm(v)
        v = torch.where(
            v_norm > 1e-10,
            v / torch.clamp(v_norm, min=1e-10),
            torch.zeros_like(direction),
        )

        h_mat = rot_frame_col - 2.0 * torch.outer(v, v)
        scale_values = torch.empty_like(x_start)
        scale_values[0:1] = max_sampling_radius / 2.0
        scale_values[1:] = (max_sampling_radius**2 - min_sampling_radius**2) / 2.0

        transform = h_mat * scale_values.unsqueeze(0)
        x_center = (x_start + x_goal) / 2.0
        x_samples = ((unit_ball_samples @ transform.T) / distance_weight) + x_center
        return torch.clamp(x_samples, low_bounds, high_bounds).contiguous()

    _fast_jit_get_unique_nodes.__wrapped__ = orig_unique  # type: ignore[attr-defined]
    _fast_jit_get_unique_nodes._cannrobo_fast_prm = True  # type: ignore[attr-defined]
    _fast_add_nodes_to_roadmap._cannrobo_fast_prm = True  # type: ignore[attr-defined]
    _fast_register_nodes_and_connections._cannrobo_fast_prm = True  # type: ignore[attr-defined]
    _fast_householder.__wrapped__ = orig_householder  # type: ignore[attr-defined]
    _fast_householder._cannrobo_fast_prm = True  # type: ignore[attr-defined]

    dist_cls.jit_get_unique_nodes = staticmethod(_fast_jit_get_unique_nodes)
    mgr_cls.add_nodes_to_roadmap = _fast_add_nodes_to_roadmap
    mgr_cls.register_nodes_and_connections = _fast_register_nodes_and_connections
    samp_cls.jit_transform_unit_ball_to_ellipsoid_householder = staticmethod(_fast_householder)
    return True


def patch_linear_connector_prefix_early_out() -> bool:
    """为 ``LinearConnector.connect`` 启用逐位等价的前缀切片早退。

    当待检点数 ``batch_size * point_count`` 超过可行性缓冲容量且 ``point_count >= 16`` 时，
    按 ``[t0:t1)`` 前缀分片依次调用 ``_check_feasibility_fn``，并在设备端立即淘汰已经出现
    首个不可行点的边，避免为已撞障的边继续计算尾部所有采样点。
    返回的 ``endpoint`` / ``reached`` / ``progressed`` 与全量评估逐位一致。幂等。

    Returns:
        bool: 本次是否实际做了替换。
    """
    module = importlib.import_module("curobo._src.graph_planner.graph.connector_linear")
    cls = module.LinearConnector
    result_cls = module.LinearConnectionResult

    _applied["linear_connector_prefix_early_out"] = (
        "LinearConnector.connect 前缀切片早退（淘汰首个不可行点之后的尾部评估，逐位等价）"
    )
    if getattr(cls.connect, "_cannrobo_prefix_early_out", False):
        return False

    orig_connect = cls.connect

    @wraps(orig_connect)
    def _prefix_sliced_connect(
        self,
        start: torch.Tensor,
        goal: torch.Tensor,
        env_query_idx: torch.Tensor | None = None,
        goal_query_idx: torch.Tensor | None = None,
        cspace_resolution: float | None = None,
    ):
        self._validate_connection_inputs(
            start,
            goal,
            env_query_idx=env_query_idx,
            goal_query_idx=goal_query_idx,
            cspace_resolution=cspace_resolution,
        )
        line_points = self._compute_steering_line_points(
            start,
            goal,
            cspace_resolution=cspace_resolution,
        )
        batch_size, point_count, _ = line_points.shape
        buf_sz = 2000
        owner_fn = getattr(self._check_feasibility_fn, "__self__", None)
        if owner_fn is not None and hasattr(owner_fn, "config"):
            buf_sz = int(getattr(owner_fn.config, "feasibility_buffer_size", 2000))

        def _eval_feas(
            pts: torch.Tensor,
            env_sub: torch.Tensor | None,
            goal_sub: torch.Tensor | None,
            span: int,
        ) -> torch.Tensor:
            if env_sub is None and goal_sub is None:
                return self._check_feasibility_fn(pts)
            route_kwargs: dict[str, torch.Tensor] = {}
            if env_sub is not None:
                route_kwargs["env_query_idx"] = env_sub.repeat_interleave(span)
            if goal_sub is not None:
                route_kwargs["goal_query_idx"] = goal_sub.repeat_interleave(span)
            return self._check_feasibility_fn(pts, **route_kwargs)

        if batch_size * point_count <= buf_sz or point_count < 16:
            flat_points = line_points.reshape(batch_size * point_count, self.action_dim)
            feasible = (
                _eval_feas(flat_points, env_query_idx, goal_query_idx, point_count)
                .reshape(batch_size, point_count)
                .to(dtype=torch.bool)
            )
            endpoint, reached = self._find_last_feasible_point(line_points, feasible, point_count)
        else:
            dev = line_points.device
            active_idx = torch.arange(batch_size, device=dev, dtype=torch.int64)
            first_inf = torch.full((batch_size,), point_count, device=dev, dtype=torch.int64)
            t0 = 0
            while t0 < point_count and active_idx.shape[0] > 0:
                n_act = int(active_idx.shape[0])
                target_pts = buf_sz if t0 == 0 else (2 * buf_sz)
                step = max(1, target_pts // n_act)
                t1 = min(point_count, t0 + step)
                if point_count - t1 > 0 and (point_count - t1) * n_act <= (buf_sz // 2):
                    t1 = point_count
                span = t1 - t0
                if n_act == batch_size:
                    pts_sub = (
                        line_points[:, t0:t1, :]
                        .contiguous()
                        .reshape(n_act * span, self.action_dim)
                    )
                    env_sub = env_query_idx
                    goal_sub = goal_query_idx
                else:
                    pts_sub = (
                        line_points.index_select(0, active_idx)[:, t0:t1, :]
                        .contiguous()
                        .reshape(n_act * span, self.action_dim)
                    )
                    env_sub = (
                        None if env_query_idx is None else env_query_idx.index_select(0, active_idx)
                    )
                    goal_sub = (
                        None
                        if goal_query_idx is None
                        else goal_query_idx.index_select(0, active_idx)
                    )
                feas_sub = (
                    _eval_feas(pts_sub, env_sub, goal_sub, span)
                    .reshape(n_act, span)
                    .to(dtype=torch.bool)
                )
                idx_s = self._preallocated_idx_buffer[:span].view(1, span)
                loc_inf = torch.where(~feas_sub, idx_s, span).min(dim=1).values
                still_active = loc_inf == span
                first_inf[active_idx] = torch.where(still_active, point_count, t0 + loc_inf)
                if t1 < point_count:
                    keep = torch.nonzero(still_active, as_tuple=False).squeeze(1)
                    active_idx = active_idx.index_select(0, keep)
                t0 = t1

            idx = torch.where(
                first_inf < point_count,
                first_inf - 1,
                point_count - 1,
            ).clamp(min=0)
            b_idx = torch.arange(batch_size, device=dev)
            endpoint = line_points[b_idx, idx]
            reached = first_inf == point_count

        weighted_progress = torch.max(
            torch.abs((endpoint - start) * self.cspace_distance_weight), dim=-1
        ).values
        progressed = weighted_progress > self.cspace_similarity_threshold
        return result_cls(
            endpoint=endpoint,
            reached=reached,
            progressed=progressed,
        )

    _prefix_sliced_connect._cannrobo_prefix_early_out = True  # type: ignore[attr-defined]
    cls.connect = _prefix_sliced_connect
    return True


def _resize_ik_particles(core, num_problems: int) -> None:
    """保留上游 MPPI 的采样与分布初始化。首次使用 rollout 时由 update_params 按粒子数扩容。"""
    if num_problems <= 0:
        raise ValueError("num_problems 必须为正")
    core.config.num_problems = num_problems
    core.total_num_particles = num_problems * core.config.num_particles
    core.problem_col = torch.arange(num_problems, dtype=torch.long, device=core.device_cfg.device)
    core.initialize_samples()
    core.reset_distribution()
    for rollout in core._rollout_list:
        # 活跃目标按上游方式更新。缩小时及时释放上一批的大缓冲区。
        if (
            rollout._num_particles_goal is not None
            or (rollout.batch_size or 0) > core.total_num_particles
        ):
            rollout.update_batch_size(core.total_num_particles)


def _patch_mps_ik_particles() -> None:
    """仅在 MPS 的标准 IK/MPPI 上推迟首次 rollout 扩容，LM 成功即可省去整批缓冲区。"""
    from cannrobo._src.optim.particle.mppi import MPPI
    from cannrobo._src.rollout.rollout_robot import RobotRollout
    from cannrobo._src.solver.solver_ik import IKSolver

    original = IKSolver.__init__
    if not getattr(original, "_cannrobo_particles", False):

        @wraps(original)
        def init(solver, *args, **kwargs):
            original(solver, *args, **kwargs)
            if solver.device_cfg.device.type == "mps" and solver.config.exit_early:
                for stage in solver.optimizer.optimizers:
                    if type(stage) is MPPI and all(
                        type(r) is RobotRollout for r in stage._core._rollout_list
                    ):
                        stage._core.update_num_problems = types.MethodType(
                            _resize_ik_particles, stage._core
                        )

        init._cannrobo_particles = True
        IKSolver.__init__ = init
    _applied["mps_ik_particles"] = "MPS IK 首次使用 MPPI rollout 时分配缓冲区"


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def apply(device: torch.device | str, extra_modules: dict[str, str] | None = None) -> dict[str, str]:
    """按目标 ``device`` 应用全部 shim。目标是 CUDA 时为 no-op。

    Args:
        device: :func:`cannrobo.resolve_device` 得到的目标设备。
        extra_modules: 额外需要注入 torch 代理的模块名 -> 原因，默认只用
            :data:`TORCH_SHIM_MODULES`。

    Returns:
        dict: 本次调用后已应用的补丁快照（CUDA 设备上为空字典）。
    """
    global _target_device

    device = torch.device(device)
    _target_device = device
    if device.type == "cuda":
        log.debug("cannrobo.compat: 目标设备是 CUDA，不应用任何 shim")
        return applied()

    # 非 cpu 设备补上下标（mps -> mps:0），与张量实际报告的设备一致；cpu 不变。
    device = canonical_device(device)
    _target_device = device
    # 必须早于下面任何上游模块导入：让 ~196 处 @profiler.record_function 装饰器直接返回原函数。
    patch_profiler_record_function()
    patch_device_cfg_default(device)
    patch_device_cfg_canonical_index()
    patch_sphere_collision_mask_alloc()
    # 昇腾上 uint32 张量的 fill_/比较/位运算都没有实现，障碍层掩码整条链路留 int32 位型；
    # 其它设备保持上游的 uint32 dtype 不变。
    for name, (reason, dtype_checked) in UINT32_ONES_MODULES.items():
        patch_module_uint32_ones(name, reason, dtype_checked or device.type != "npu")
    patch_cuda_event_timer()
    patch_cuda_stream_util()
    disable_cuda_runtime_features(device)
    # 昇腾：把上游唯一的 graph 入口 GraphExecutor 接到 torch.npu.NPUGraph 上。必须早于
    # 下面的 torch 代理注入——代理里 is_current_stream_capturing 的转发要和这里一致。
    _applied["npu_graph_executor"] = patch_npu_graph_executor(device)

    # 顶层 import cuda.core 的 CUDA 专属模块：先放桩让下面要注入的调用方（以及
    # MotionPlanner 的导入链）能导入。
    for name, class_names in CUDA_ONLY_MODULES.items():
        stub_cuda_only_module(name, class_names)
    # 自碰撞代价函数绕过派发层直接 import 的 launch 策略函数。
    stub_self_collision_shared_memory_policy()

    modules = dict(TORCH_SHIM_MODULES)
    if extra_modules:
        modules.update(extra_modules)
    for name, reason in modules.items():
        patch_module_torch_namespace(name, reason)
    for name, reason in TORCH_SHIM_LAUNCH_POLICY_MODULES.items():
        patch_module_torch_namespace(name, reason, NON_CUDA_LAUNCH_POLICY_SM_COUNT)
    for name, (needle, reason) in CUDA_GUARDS.items():
        relax_cuda_guard(name, needle, reason)
    relax_seed_fitter_cfg_guard()
    # Warp 只有 cpu/cuda 设备：其它设备上把 Warp kernel 换成纯 torch 版，cpu 下不碰。
    patch_warp_kernels(device)
    # cpu 上走上游 Warp：tiled kernel 要按真实 block_dim 跑，否则碰撞只查每个状态的第 0 个球。
    if device.type == "cpu":
        enable_warp_cpu_blocks()
    # RRT 图规划器是 CUDA 专属：在配置入口明确禁用，不等到规划时才失败。
    disable_rrt_graph_planner()
    # 时间最优重定时：求解器换成 torch 版，并放过 TrajectoryTimeOpt 的设备守卫。
    patch_timeopt_solver()
    relax_trajectory_timeopt_guard()
    if os.getenv("CANNROBO_HOST_OPT", "1") != "0":
        patch_halton_reset()
        patch_prm_node_manager()
        patch_linear_connector_prefix_early_out()
    if device.type == "mps":
        _patch_mps_ik_particles()

    log.info("cannrobo.compat: 已为 %s 应用 %d 个 shim", device, len(_applied))
    return applied()


def reset_for_tests() -> None:
    """仅供单元测试：清空记录。不会撤销已打的补丁（进程内 monkeypatch 不可逆），
    但再次 apply/patch_* 时即使补丁已存在也会重新登记。"""
    _applied.clear()


__all__: list[str] = [
    "CUDA_GUARDS",
    "CUDA_ONLY_MODULES",
    "KINEMATICS_PARAMS_MODULE",
    "MOTION_PLANNER_CFG_MODULE",
    "MPC_CFG_MODULE",
    "NON_CUDA_LAUNCH_POLICY_SM_COUNT",
    "SELF_COLLISION_POLICY_FUNCTIONS",
    "SELF_COLLISION_POLICY_MODULE",
    "TIMEOPT_CALLER_MODULE",
    "TIMEOPT_SOLVER_MODULE",
    "TORCH_SHIM_LAUNCH_POLICY_MODULES",
    "TORCH_SHIM_MODULES",
    "UINT32_ONES_MODULES",
    "WARP_CLASS_ATTRIBUTE_PATCHES",
    "WARP_KERNEL_PATCHES",
    "applied",
    "apply",
    "canonical_device",
    "disable_cuda_runtime_features",
    "disable_rrt_graph_planner",
    "enable_warp_cpu_blocks",
    "patch_cuda_event_timer",
    "patch_cuda_stream_util",
    "patch_device_cfg_canonical_index",
    "patch_device_cfg_default",
    "patch_halton_reset",
    "patch_linear_connector_prefix_early_out",
    "patch_module_torch_namespace",
    "patch_module_uint32_ones",
    "patch_npu_graph_executor",
    "patch_prm_node_manager",
    "patch_profiler_record_function",
    "patch_sphere_collision_mask_alloc",
    "patch_timeopt_solver",
    "patch_warp_kernels",
    "relax_cuda_guard",
    "relax_seed_fitter_cfg_guard",
    "relax_trajectory_timeopt_guard",
    "stub_cuda_only_module",
    "stub_self_collision_shared_memory_policy",
    "target_device",
    "warp_supports",
]

