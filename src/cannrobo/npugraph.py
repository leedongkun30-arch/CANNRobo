# SPDX-License-Identifier: Apache-2.0
"""把上游 ``GraphExecutor`` 的 CUDA graph 捕获换成昇腾的 ``torch.npu.NPUGraph`` 捕获回放。

昇腾上所有负载都是**启动受限**的：每次派发固定 7–15 µs 的主机开销，`plan_pose_timeopt`
一次规划要派发上万次，耗时几乎等于 `派发次数 × 单次开销`。H200 上开/关 CUDA graph 差
20–70 倍，说明把"Python 逐个启动 kernel"换成"一次捕获、多次回放"是唯一能把昇腾拉进
同一量级的杠杆。

上游 ``curobo._src.util.cuda_graph_util.GraphExecutor`` 是整个 cuRobo **唯一**的 graph
入口（其余模块只是构造它），所以这里只需要替换它的三个点：

1. ``__init__`` 末尾的设备门 ``type != "cuda" -> use_cuda_graph = False``；
2. ``_initialize_cuda_graph``：改用 ``torch.npu`` 的捕获 API；
3. ``debug_dump``：``NPUGraph.debug_dump`` 在当前 CANN 上会从 ACL 层抛错，包一层说清原因。

``reset()`` **不需要改**：``NPUGraph.reset()`` 存在且语义与 ``CUDAGraph.reset()`` 一致
（实测 reset 后可以重新捕获、原 graph 再 ``replay()`` 会明确抛
"Called NPUGraph::replay without a preceding successful capture"，不是静默返回旧值）。

探清的 NPUGraph 能力边界（torch_npu 2.12.0 / CANN 9.1.0-beta.1 / Ascend950PR 实测）：

- ``torch.npu.graph(g, pool=..., stream=...)`` 的签名是
  ``(npu_graph, pool=None, stream=None, auto_dispatch_capture=False, capture_error_mode='global')``，
  ``pool`` 与 ``stream`` 两个 kwarg 都真的生效，可以照抄上游的调用形式。
- **PyPTO 的 ``kernel[grid, block](...)`` 启动跟着 torch 的当前流走**：侧流预热 + 侧流捕获
  之后改输入再 ``replay()``，输出跟着变（不是旧值也不是全 0）。四种组合（默认流/侧流 ×
  有/无 pool）都正确，所以保留上游的侧流做法——torch_npu 自己的 DFX 提示把 "default
  stream" 列为捕获失败的常见原因，侧流更稳。
- 捕获区内部新分配张量可以（``_graph_output`` 就是这么来的），地址跨 ``replay()`` 稳定。
  但和 CUDA 一样**捕获本身不执行**：捕获刚结束时输出张量里是预热留下的值，要第一次
  ``replay()`` 之后才是真结果。
- 捕获区里任何主机同步都会**硬抛错**（``.item()``/``nonzero()``/``torch.npu.synchronize()``
  都报 ``107027 Not allow to synchronize captured-stream``），不会静默算错。这正是
  ``torch.npu.is_current_stream_capturing()`` 必须如实转发的原因。
- 捕获一次只要 2.5–3.6 ms（上游注释说 CUDA 上 100–500 ms），首次调用的延迟可以忽略。
- 同一进程 20 个 NPUGraph 并存、共用或各用 pool handle 都没有互相干扰。
- 少数 aten 算子在昇腾上是 **CPU fallback** 实现（``cholesky_solve``、``linalg.solve``、
  ``linalg.lu_factor``、``linalg.inv``），torch_npu 用主机往返顶上，捕获区里不允许，
  整个 capture_fn 就捕获不了。这类 executor 由 :data:`_capture_fallbacks` 登记后退回
  直接执行，**看得见**哪一段没吃到 graph。
"""

from __future__ import annotations

import gc
import importlib
import logging
import time
from typing import Any

import torch

log = logging.getLogger("cannrobo.npugraph")

#: 捕获回放需要的 ``torch.npu`` 属性。缺任何一个就说明这个 torch_npu 版本没有 NPUGraph，
#: 必须明确报出来而不是默默退回逐个启动。
REQUIRED_NPU_ATTRS: tuple[str, ...] = (
    "NPUGraph",
    "graph",
    "graph_pool_handle",
    "Stream",
    "stream",
    "current_stream",
    "synchronize",
    "is_current_stream_capturing",
)

#: 上游 ``GraphExecutor`` 所在模块。
GRAPH_EXECUTOR_MODULE = "curobo._src.util.cuda_graph_util"

#: 捕获前在侧流上预热的次数，与上游 ``_initialize_cuda_graph`` 一致。
WARMUP_RUNS = 3

#: True 时捕获失败直接抛错，不退回直接执行。排查"为什么这个 executor 没走 graph"时打开。
STRICT_CAPTURE = False

#: 捕获失败、因此退回逐个启动的 ``capture_fn`` 名 -> 失败原因（首行）。
#:
#: 这个字典就是"不静默降级"的落脚点：昇腾上少数 aten 算子是 torch_npu 用**主机往返**
#: 实现的（CPU fallback），捕获区里不允许这种同步拷贝，于是整个 capture_fn 捕获不了。
#: 已知的一例是 ``torch.cholesky_solve``（``aten::_cholesky_solve_helper`` 没有 NPU
#: 实现），它在 ``cannrobo/warp_ref/lm_step.py`` 的 LM 更新里，影响 seed-IK 这一支。
#: 这类 executor 会原地退回直接执行，同时在这里留名、打 WARNING，并被 ``tools/bench.py``
#: 写进结果 JSON——看得见哪几段没吃到 graph，而不是看着"graph 开了"却没有加速。
_capture_fallbacks: dict[str, str] = {}

#: ``capture_fn`` 名 -> 尝试捕获的次数。cuRobo 一个 planner 会为**同一个方法**构造多个
#: executor（不同形状、不同 solver 实例），所以光有名字看不出"4 个里挂了 1 个"还是
#: "4 个全挂"。和 :data:`_capture_failures` 一起，就能算出每个名字下的失败比例。
_capture_attempts: dict[str, int] = {}

#: ``capture_fn`` 名 -> 捕获失败的次数。
_capture_failures: dict[str, int] = {}

#: 全局计数：尝试 / 成功 / 退回的 executor 数，以及累计捕获耗时（秒）。
_capture_stats: dict[str, float] = {
    "attempted": 0.0,
    "captured": 0.0,
    "fallback": 0.0,
    "capture_seconds": 0.0,
}


def capture_fallbacks() -> dict[str, dict[str, Any]]:
    """返回退回直接执行的 ``capture_fn`` -> ``{reason, failed, attempted}``（只读快照）。

    ``failed`` / ``attempted`` 是同名 ``capture_fn`` 下失败的 executor 数与构造的 executor
    总数，用来看清损失有多大：同一个方法可能被几个 executor 捕获，只挂一个和全挂不是一回事。
    ``reason`` 以挡住捕获的那一行源码位置开头（见 :func:`_blocking_site`）。
    """
    return {
        name: {
            "reason": reason,
            "failed": _capture_failures.get(name, 0),
            "attempted": _capture_attempts.get(name, 0),
        }
        for name, reason in _capture_fallbacks.items()
    }


def capture_stats() -> dict[str, float]:
    """返回 ``{attempted, captured, fallback, capture_seconds}`` 的全局计数。

    ``captured > 0`` 是"这一轮真的在走 NPUGraph"最直接的证据：开关对了但一次都没捕获
    （比如 ``store_debug=True`` 把 graph 关了）和真的开了 graph，在这个数上分得开。
    ``fallback / attempted`` 就是**没吃到 graph 的 executor 比例**。
    """
    return dict(_capture_stats)


def reset_capture_fallbacks() -> None:
    """清空捕获失败记录与捕获计数（测试与分段 bench 用）。"""
    _capture_fallbacks.clear()
    _capture_attempts.clear()
    _capture_failures.clear()
    _capture_stats.update(attempted=0.0, captured=0.0, fallback=0.0, capture_seconds=0.0)


def npu_namespace() -> Any | None:
    """返回可用于捕获回放的 ``torch.npu``，能力不全时返回 ``None``。

    ``torch.npu`` 只有在 ``import torch_npu`` 之后才存在，而部分镜像靠 ``.pth`` 自动导入，
    不能依赖；这里不负责导入（``cannrobo.resolve_device`` 已经做过），只做能力检查。
    """
    npu = getattr(torch, "npu", None)
    if npu is None:
        return None
    missing = [name for name in REQUIRED_NPU_ATTRS if not hasattr(npu, name)]
    if missing:
        log.warning("cannrobo: torch.npu 缺少 %s，NPUGraph 捕获不可用", missing)
        return None
    return npu


def npugraph_available() -> bool:
    """当前环境能不能做 NPUGraph 捕获回放。"""
    return npu_namespace() is not None


def missing_npu_attrs() -> list[str]:
    """返回 ``torch.npu`` 缺失的捕获相关属性，供调用方写出明确的原因。"""
    npu = getattr(torch, "npu", None)
    if npu is None:
        return ["<torch.npu 不存在，torch_npu 没装或没导入>"]
    return [name for name in REQUIRED_NPU_ATTRS if not hasattr(npu, name)]


def _recompute_use_graph(device: Any, use_cuda_graph: bool | None, runtime: Any) -> bool:
    """按上游"设备门之前"的逻辑重算 ``use_cuda_graph``，再换成 npu 的可用性判断。

    上游 ``GraphExecutor.__init__`` 依次做三件事：``None -> runtime.cuda_graphs``、
    ``and runtime.cuda_graphs``、最后 ``device.type != "cuda" -> False``。我们要的是前两步
    的结果，所以照原逻辑重算，而不是去猜被第三步打掉之前的值。
    """
    want = runtime.cuda_graphs if use_cuda_graph is None else use_cuda_graph
    if not runtime.cuda_graphs:
        want = False
    if not want:
        return False
    return torch.device(device).type == "npu" and npugraph_available()


def _capture_name(capture_fn: Any) -> str:
    """``capture_fn`` 的可读名字：优先 ``__qualname__``，绑定方法带上所属类。"""
    owner = getattr(capture_fn, "__self__", None)
    name = getattr(capture_fn, "__qualname__", None) or getattr(
        capture_fn, "__name__", repr(capture_fn)
    )
    return f"{type(owner).__name__}.{name}" if owner is not None else str(name)


def _blocking_site(exc: BaseException) -> str:
    """从异常栈里挑出"挡住捕获的那一行"。

    捕获失败的报错只说 ``copy_between_host_and_device_opapi``，看不出是哪个算子。
    异常是在捕获区里**同步**抛出来的，所以栈顶那一串正是 capture_fn 执行到的位置；
    取最深的一帧业务代码（跳过 torch / torch_npu 内部和本模块自己），
    直接给出"去改哪一行"。
    """
    best = ""
    tb = exc.__traceback__
    while tb is not None:
        path = tb.tb_frame.f_code.co_filename
        if path != __file__ and "/torch/" not in path and "/torch_npu/" not in path:
            best = f"{_short_path(path)}:{tb.tb_lineno}"
        tb = tb.tb_next
    return best


def _short_path(path: str) -> str:
    """把绝对路径截到看得懂又不啰嗦的长度。"""
    for marker in ("cannrobo/", "curobo/_src/", "tests/", "tools/"):
        if marker in path:
            return marker + path.split(marker, 1)[1]
    return path.rsplit("/", 1)[-1]


def _record_capture_fallback(capture_fn: Any, exc: BaseException) -> None:
    """登记一次"捕获不了、退回逐个启动"，并按首次出现打 WARNING。

    同一个 ``capture_fn`` 在一个进程里可能被多个 executor 构造，只在第一次时打日志，
    否则一次规划能刷出几十条一样的警告。
    """
    name = _capture_name(capture_fn)
    reason = str(exc).splitlines()[0]
    site = _blocking_site(exc)
    if site:
        reason = f"{site} -> {reason}"
    first = name not in _capture_fallbacks
    _capture_fallbacks[name] = reason
    _capture_failures[name] = _capture_failures.get(name, 0) + 1
    _capture_stats["fallback"] += 1
    if first:
        log.warning(
            "cannrobo: NPUGraph 捕获 %s 失败，这一段退回逐个启动（不会吃到 graph 的加速）。"
            "原因：%s。常见根因是某个 aten 算子在昇腾上是 CPU fallback 实现"
            "（捕获区不允许主机往返拷贝）",
            name,
            reason,
        )


def _enable_debug_mode(graph: Any) -> None:
    """对应上游 ``if runtime.debug_cuda_graphs: graph.enable_debug_mode()``。

    这个分支只有调用方手动打开 ``runtime.debug_cuda_graphs`` 才会走到，所以不能靠测试
    兜住，必须显式处理方法缺失与底层报错两种情况——**静默忽略等于骗调用方**：
    他明确要求了调试模式，结果什么都没开。
    """
    enable = getattr(graph, "enable_debug_mode", None)
    if enable is None:
        raise RuntimeError(
            "cannrobo: runtime.debug_cuda_graphs=True 要求 graph 支持调试模式，"
            "但这个 torch_npu 的 NPUGraph 没有 enable_debug_mode()；"
            "把 runtime.debug_cuda_graphs 关掉再跑"
        )
    try:
        enable()
    except RuntimeError as exc:
        raise RuntimeError(
            "cannrobo: NPUGraph.enable_debug_mode() 失败，昇腾上开不了 graph 调试模式；"
            "把 runtime.debug_cuda_graphs 关掉再跑"
        ) from exc
    log.warning("cannrobo: NPUGraph 调试模式已开启（runtime.debug_cuda_graphs=True）")


def _initialize_npu_graph(self, inputs) -> None:
    """``GraphExecutor._initialize_cuda_graph`` 的 npu 版，步骤与上游一一对应。

    上游每一步在这里的对应物：``gc.collect()`` 原样保留（上一批 executor 被回收时的
    graph 销毁要在捕获开始前落地）、``torch.cuda.synchronize`` -> ``torch.npu.synchronize``、
    ``graph_pool_handle``/``Stream``/``wait_stream``/侧流预热 3 次/``CUDAGraph`` ->
    ``NPUGraph``、``torch.cuda.graph(...)`` -> ``torch.npu.graph(...)``。
    """
    npu = npu_namespace()
    if npu is None:
        # 走到这里说明 __init__ 判定可用、调用时又不可用了，属于环境被动过，明确抛错。
        raise RuntimeError(
            f"cannrobo: NPUGraph 捕获不可用（torch.npu 缺少 {missing_npu_attrs()}），"
            "但该 GraphExecutor 已按可用来构造"
        )
    runtime = importlib.import_module("curobo._src.runtime")

    gc.collect()
    npu.synchronize(self._device)

    self._graph_input = self._prepare_inputs(inputs)

    mem_pool = npu.graph_pool_handle()
    stream = npu.Stream(device=self._device)
    stream.wait_stream(npu.current_stream(device=self._device))

    # 预热：首次调用会触发 aten 算子选型、PyPTO kernel 的 JIT 编译和工作区分配，
    # 这些都带主机同步，绝不能落在捕获区里。
    with npu.stream(stream):
        for _ in range(WARMUP_RUNS):
            self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)

    npu.current_stream(self._device).wait_stream(stream)

    self._graph = npu.NPUGraph()
    if getattr(runtime, "debug_cuda_graphs", False):
        _enable_debug_mode(self._graph)

    name = _capture_name(self._capture_fn)
    _capture_attempts[name] = _capture_attempts.get(name, 0) + 1
    _capture_stats["attempted"] += 1

    started = time.perf_counter()
    try:
        with npu.graph(self._graph, pool=mem_pool, stream=stream):
            self._graph_output = self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)
    except RuntimeError as exc:
        self._graph = None
        if STRICT_CAPTURE:
            raise RuntimeError(
                f"cannrobo: 捕获 {_capture_name(self._capture_fn)} 失败，"
                "STRICT_CAPTURE=True 不退回直接执行"
            ) from exc
        _record_capture_fallback(self._capture_fn, exc)
        self._use_cuda_graph = False
        self._initialize_direct(inputs)
        return

    _capture_stats["captured"] += 1
    _capture_stats["capture_seconds"] += time.perf_counter() - started

    if not isinstance(self._graph_output, tuple):
        self._graph_output = (self._graph_output,)


def _debug_dump_npu(self, file_path: str) -> None:
    """``GraphExecutor.debug_dump`` 的 npu 版：把 ACL 的报错换成说得清的错误。

    ``NPUGraph.debug_dump`` 这个方法存在，但当前 CANN（9.1.0-beta.1）底下的
    ``AclmdlRIDebugJsonPrint`` 直接返回错误码，裸着抛出来只会看到一串 ACL 内部信息。
    这里原样调用、失败时补上原因——不吞掉，也不假装 dump 成功。
    """
    if not (self._use_cuda_graph and self._graph is not None):
        return
    try:
        self._graph.debug_dump(file_path)
    except RuntimeError as exc:
        raise RuntimeError(
            f"cannrobo: NPUGraph.debug_dump({file_path!r}) 失败。该方法在 torch_npu 里存在，"
            "但当前 CANN 的 AclmdlRIDebugJsonPrint 返回错误码，graph 结构导不出来；"
            "排查 graph 请改用 ASCEND_GLOBAL_LOG_LEVEL 的 runtime 日志"
        ) from exc


def patch_npu_graph_executor(device: torch.device) -> str:
    """让上游 ``GraphExecutor`` 在 ``device`` 是 npu 时走 NPUGraph 捕获回放。

    只改三个点（见模块 docstring）；``__call__``/``replay``/``warmup``/``reset``/
    ``static_inputs`` 全部沿用上游实现，因为 NPUGraph 的 ``replay``/``reset`` 和
    ``CUDAGraph`` 行为一致。

    Args:
        device: 目标设备。不是 npu 时整个函数是 no-op。

    Returns:
        str: 登记到 ``compat.applied()`` 的人话说明。
    """
    module = importlib.import_module(GRAPH_EXECUTOR_MODULE)
    cls = module.GraphExecutor

    if torch.device(device).type != "npu":
        return f"目标设备 {device} 不是 npu，GraphExecutor 未改动"

    missing = missing_npu_attrs()
    if missing:
        # 不静默降级：说清为什么没开，让 disable_cuda_runtime_features 把开关也关掉。
        return f"torch.npu 缺少 {missing}，NPUGraph 捕获不可用，GraphExecutor 未改动"

    if getattr(cls, "_cannrobo_npugraph_patched", False):
        return "GraphExecutor 走 torch.npu.NPUGraph 捕获回放（侧流预热 3 次 + 独立 pool）"

    orig_init = cls.__init__

    def __init__(
        self,
        capture_fn,
        device,
        use_cuda_graph=None,
        clone_outputs=True,
        clone_inputs=True,
        **capture_fn_kwargs,
    ):
        orig_init(
            self,
            capture_fn=capture_fn,
            device=device,
            use_cuda_graph=use_cuda_graph,
            clone_outputs=clone_outputs,
            clone_inputs=clone_inputs,
            **capture_fn_kwargs,
        )
        # 上游 __init__ 末尾的设备门把一切非 cuda 设备打成 False，这里按它设备门之前的
        # 逻辑重算，npu 上恢复成 True。executor 的设备不是 npu（比如 cpu）时保持 False。
        runtime = importlib.import_module("curobo._src.runtime")
        self._use_cuda_graph = _recompute_use_graph(device, use_cuda_graph, runtime)

    __init__.__doc__ = orig_init.__doc__
    __init__.__wrapped__ = orig_init  # type: ignore[attr-defined]

    cls.__init__ = __init__
    cls._initialize_cuda_graph = _initialize_npu_graph
    cls.debug_dump = _debug_dump_npu
    cls._cannrobo_npugraph_patched = True

    log.info("cannrobo: GraphExecutor 已切到 torch.npu.NPUGraph 捕获回放")
    return "GraphExecutor 走 torch.npu.NPUGraph 捕获回放（侧流预热 3 次 + 独立 pool）"


__all__ = [
    "GRAPH_EXECUTOR_MODULE",
    "REQUIRED_NPU_ATTRS",
    "STRICT_CAPTURE",
    "WARMUP_RUNS",
    "capture_fallbacks",
    "capture_stats",
    "missing_npu_attrs",
    "npu_namespace",
    "npugraph_available",
    "patch_npu_graph_executor",
    "reset_capture_fallbacks",
]
