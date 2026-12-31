# SPDX-License-Identifier: Apache-2.0
"""NPUGraph 捕获回放的单元测试。

分两组：

- **不需要 npu** 的：补丁幂等、非 npu 设备上 ``GraphExecutor`` 不被改动、能力探测函数
  在没有 ``torch.npu`` 时如实报缺什么。这些在 Mac/cpu 上也跑。
- **需要 npu + NPUGraph** 的：捕获-replay 的数值正确（aten 与 PyPTO 各一个）、
  ``reset()`` 之后能重新捕获、捕获不了的 ``capture_fn`` 退回直接执行且被登记、
  ``is_current_stream_capturing``/``synchronize`` 两个 shim 的行为。
  环境不满足时整组 skip——这是环境不具备，不是掩盖失败。
"""

from __future__ import annotations

import os

import pytest
import torch

import cannrobo
from cannrobo import compat, npugraph

CPU = torch.device("cpu")

_BACKEND_FOR_DEVICE = {"cpu": "torch_ref", "mps": "mps", "npu": "ascend"}
_DEVICE_NAME = os.getenv("CANNROBO_DEVICE", "cpu").split(":")[0]
if cannrobo.installed() is None:
    cannrobo.install(_BACKEND_FOR_DEVICE[_DEVICE_NAME])

#: 整组 npu 测试的前提：目标设备是昇腾，而且 torch.npu 的捕获 API 齐全。
_npu_ready = _DEVICE_NAME == "npu" and npugraph.npugraph_available()
requires_npugraph = pytest.mark.skipif(
    not _npu_ready,
    reason=f"需要 CANNROBO_DEVICE=npu 且 torch.npu 支持 NPUGraph（缺 {npugraph.missing_npu_attrs()}）",
)


def _graph_executor_cls():
    import importlib

    return importlib.import_module(npugraph.GRAPH_EXECUTOR_MODULE).GraphExecutor


# ---------------------------------------------------------------------------
# 不依赖 npu 的部分
# ---------------------------------------------------------------------------


def test_required_attrs_cover_what_the_capture_uses() -> None:
    """能力探测列表必须覆盖 _initialize_npu_graph 真正用到的每个 torch.npu 名字。"""
    used = {
        "NPUGraph",
        "graph",
        "graph_pool_handle",
        "Stream",
        "stream",
        "current_stream",
        "synchronize",
        "is_current_stream_capturing",
    }
    assert used <= set(npugraph.REQUIRED_NPU_ATTRS)


def test_patch_is_noop_for_non_npu_device() -> None:
    """非 npu 设备上 GraphExecutor 的三个方法一个都不换，说明里写清原因。"""
    cls = _graph_executor_cls()
    before = (cls.__init__, cls._initialize_cuda_graph, cls.debug_dump)
    note = npugraph.patch_npu_graph_executor(CPU)
    assert "不是 npu" in note
    assert (cls.__init__, cls._initialize_cuda_graph, cls.debug_dump) == before


@pytest.mark.skipif(_DEVICE_NAME == "npu", reason="npu 上 GraphExecutor 本来就该被改")
def test_apply_leaves_graph_executor_alone_on_non_npu() -> None:
    """完整 apply(cpu) 之后 GraphExecutor 仍是上游实现，_applied 里有明确记录。"""
    cls = _graph_executor_cls()
    before = cls._initialize_cuda_graph
    compat.reset_for_tests()
    applied = compat.apply(CPU)
    assert cls._initialize_cuda_graph is before
    assert not getattr(cls, "_cannrobo_npugraph_patched", False)
    assert "npu_graph_executor" in applied
    assert "不是 npu" in applied["npu_graph_executor"]


@pytest.mark.skipif(_DEVICE_NAME == "npu", reason="npu 上要保持 cuda_graphs=True")
def test_runtime_flags_still_disable_graphs_off_npu() -> None:
    """mps/cpu 上 cuda_graphs 仍然被关掉（传 None 当作"不是昇腾"）。"""
    from cannrobo._src import runtime

    compat.disable_cuda_runtime_features(CPU)
    assert runtime.cuda_graphs is False
    assert runtime.cuda_streams is False
    compat.disable_cuda_runtime_features(None)
    assert runtime.cuda_graphs is False


def test_patch_is_idempotent() -> None:
    """重复调用 patch 不叠加包装：第二次拿到的方法和第一次是同一个对象。"""
    cls = _graph_executor_cls()
    first_note = npugraph.patch_npu_graph_executor(torch.device(_DEVICE_NAME))
    snapshot = (cls.__init__, cls._initialize_cuda_graph, cls.debug_dump)
    second_note = npugraph.patch_npu_graph_executor(torch.device(_DEVICE_NAME))
    assert (cls.__init__, cls._initialize_cuda_graph, cls.debug_dump) == snapshot
    assert first_note == second_note


# ---------------------------------------------------------------------------
# 需要 npu + NPUGraph 的部分
# ---------------------------------------------------------------------------


@requires_npugraph
def test_runtime_keeps_cuda_graphs_on_npu() -> None:
    """昇腾上 cuda_graphs 要保持 True（上游 processor_* 直接读它），cuda_streams 仍关。"""
    from cannrobo._src import runtime

    runtime.cuda_graphs = True
    runtime.cuda_streams = True
    compat.disable_cuda_runtime_features(torch.device("npu", 0))
    assert runtime.cuda_graphs is True
    assert runtime.cuda_streams is False


@requires_npugraph
def test_graph_executor_captures_aten() -> None:
    """纯 aten 的 capture_fn：replay 跟着输入变，而不是返回捕获时的旧值。"""
    cls = _graph_executor_cls()
    npugraph.patch_npu_graph_executor(torch.device("npu", 0))
    device = torch.device("npu", 0)

    def fn(a, b):
        return a * 2.0 + b

    npugraph.reset_capture_fallbacks()
    executor = cls(fn, device=device, use_cuda_graph=True, clone_outputs=True)
    a = torch.ones(256, device=device)
    b = torch.full((256,), 3.0, device=device)
    assert executor._use_cuda_graph is True

    out = executor(a, b)
    # 真的捕获了一个 graph，而不是开关对了却走回逐个启动。
    stats = npugraph.capture_stats()
    assert (stats["attempted"], stats["captured"], stats["fallback"]) == (1.0, 1.0, 0.0)
    assert stats["capture_seconds"] > 0.0
    torch.testing.assert_close(out, torch.full((256,), 5.0, device=device))

    out = executor(a * 4.0, b)
    torch.testing.assert_close(out, torch.full((256,), 11.0, device=device))


@requires_npugraph
def test_graph_executor_captures_pypto_kernel() -> None:
    """``@pl.jit`` 的 PyPTO kernel 启动也要被录进 graph 并正确回放。

    这是整件事的关键前提：本仓库 20+ 个自定义 kernel 都是 ``kernel[grid, block](...)``
    这样启动的，如果这类启动漏在 graph 之外，replay 出来的就是捕获时的旧值——所以这里
    必须断言"换了输入，输出跟着变"，而不是只断言"没报错"。

    kernel 在测试里现写一个最小的（本仓库的 pypto 算子都要带 layout 对象，不适合做
    单元测试的被测对象）；``@pl.jit`` 的启动路径和生产代码是同一条。
    """
    pytest.importorskip("pypto_pro", reason="需要容器内的 pypto_pro")
    import pypto_pro.language as pl

    cls = _graph_executor_cls()
    npugraph.patch_npu_graph_executor(torch.device("npu", 0))
    device = torch.device("npu", 0)

    size = 512
    threads = 64

    @pl.simt.function(max_threads=threads)
    def body(src, dst):
        start = pl.simt.block_idx().x * threads + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for i in pl.range(start, size, step):
            dst[i] = src[i] * 2.0 + 1.0

    @pl.jit(name="test_npugraph_scale_add_v1")
    def kernel(src: pl.Tensor[[size], pl.DT_FP32], dst: pl.Tensor[[size], pl.DT_FP32]):
        with pl.section_vector():
            pl.simt.launch(body, threads=threads, args=(src, dst))

    dst = torch.zeros(size, device=device)

    def fn(src):
        kernel[None, 16](src, dst)
        return dst

    executor = cls(fn, device=device, use_cuda_graph=True, clone_outputs=True)
    assert executor._use_cuda_graph is True

    out = executor(torch.ones(size, device=device))
    torch.testing.assert_close(out, torch.full((size,), 3.0, device=device))

    out2 = executor(torch.full((size,), 4.0, device=device))
    torch.testing.assert_close(out2, torch.full((size,), 9.0, device=device))


@requires_npugraph
def test_reset_allows_recapture() -> None:
    """reset() 之后 executor 能用新形状重新捕获（NPUGraph.reset 语义与 CUDAGraph 一致）。"""
    cls = _graph_executor_cls()
    npugraph.patch_npu_graph_executor(torch.device("npu", 0))
    device = torch.device("npu", 0)

    def fn(a):
        return a * 2.0 + 1.0

    executor = cls(fn, device=device, use_cuda_graph=True, clone_outputs=True)
    out = executor(torch.ones(128, device=device))
    torch.testing.assert_close(out, torch.full((128,), 3.0, device=device))

    executor.reset()
    assert executor.is_initialized is False
    out = executor(torch.full((64,), 2.0, device=device))
    torch.testing.assert_close(out, torch.full((64,), 5.0, device=device))


@requires_npugraph
def test_uncapturable_fn_falls_back_and_is_recorded() -> None:
    """捕获不了的 capture_fn 要退回直接执行，而且必须留名——不许静默假装开了 graph。

    被测对象用 ``torch.cholesky_solve``：昇腾上 ``aten::_cholesky_solve_helper`` 没有 NPU
    实现，torch_npu 用主机往返顶上，捕获区里不允许这种同步拷贝。本仓库真正踩到这一条的是
    ``cannrobo/warp_ref/lm_step.py`` 里的 LM 更新（影响 seed-IK 那一支）。
    """
    cls = _graph_executor_cls()
    npugraph.patch_npu_graph_executor(torch.device("npu", 0))
    device = torch.device("npu", 0)
    npugraph.reset_capture_fallbacks()

    dim = 8

    def lm_like(matrix, rhs):
        chol = torch.linalg.cholesky(matrix)
        return torch.cholesky_solve(rhs, chol)

    matrix = torch.eye(dim, device=device).expand(16, dim, dim).contiguous() * 2.0
    rhs = torch.ones(16, dim, 1, device=device)
    reference = lm_like(matrix, rhs).clone()

    executor = cls(lm_like, device=device, use_cuda_graph=True, clone_outputs=True)
    out = executor(matrix, rhs)

    # 数值仍然对（退回的是执行方式，不是结果），但 executor 自己知道没在走 graph。
    torch.testing.assert_close(out, reference)
    assert executor._use_cuda_graph is False
    fallbacks = npugraph.capture_fallbacks()
    matching = [info for name, info in fallbacks.items() if "lm_like" in name]
    assert matching, fallbacks
    # 记录里要看得出"同名的几个 executor 里挂了几个"，否则读数的人会低估损失。
    assert matching[0]["failed"] == 1
    assert matching[0]["attempted"] == 1
    # reason 要带上"挡住捕获的那一行"，否则只看到一句 ACL 报错，查不出改哪
    assert "test_npugraph.py:" in matching[0]["reason"], matching[0]["reason"]
    assert npugraph.capture_stats()["fallback"] == 1.0
    npugraph.reset_capture_fallbacks()


@requires_npugraph
def test_strict_capture_raises_instead_of_falling_back() -> None:
    """STRICT_CAPTURE=True 时捕获失败直接抛错，供排查"这段为什么没走 graph"。"""
    cls = _graph_executor_cls()
    npugraph.patch_npu_graph_executor(torch.device("npu", 0))
    device = torch.device("npu", 0)

    def lm_like(matrix, rhs):
        return torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))

    matrix = torch.eye(8, device=device).expand(4, 8, 8).contiguous() * 2.0
    rhs = torch.ones(4, 8, 1, device=device)
    executor = cls(lm_like, device=device, use_cuda_graph=True)
    npugraph.STRICT_CAPTURE = True
    try:
        with pytest.raises(RuntimeError, match="STRICT_CAPTURE"):
            executor(matrix, rhs)
    finally:
        npugraph.STRICT_CAPTURE = False
        npugraph.reset_capture_fallbacks()


@requires_npugraph
def test_is_current_stream_capturing_is_forwarded() -> None:
    """注入上游模块的 torch 代理必须如实报告"正在捕获"，否则上游会走错分支。"""
    shim = compat._TorchModuleShim(torch, npu_target=True)
    assert shim.cuda.is_current_stream_capturing() is False

    device = torch.device("npu", 0)
    x = torch.ones(64, device=device)
    y = torch.zeros(64, device=device)
    for _ in range(3):
        y.copy_(x * 2.0)
    torch.npu.synchronize()

    seen = {}
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        seen["inside"] = shim.cuda.is_current_stream_capturing()
        # 捕获中 synchronize 必须被 shim 挡掉；真同步会让捕获失败（107027）。
        shim.cuda.synchronize(device)
        y.copy_(x * 2.0)
    torch.npu.synchronize()
    assert seen["inside"] is True
    assert shim.cuda.is_current_stream_capturing() is False
    graph.reset()


@requires_npugraph
def test_shim_synchronize_actually_syncs_outside_capture() -> None:
    """捕获之外 shim 的 synchronize 要真同步：昇腾算子是异步派发的，空操作是隐患。"""
    shim = compat._TorchModuleShim(torch, npu_target=True)
    device = torch.device("npu", 0)
    a = torch.ones(1024, 1024, device=device)
    b = a @ a
    shim.cuda.synchronize(device)
    # 同步返回后结果必须已经就绪：下面这次读取不应再触发等待（只检查数值正确）。
    torch.testing.assert_close(b[0, 0], torch.tensor(1024.0, device=device))
