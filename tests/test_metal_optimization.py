# SPDX-License-Identifier: Apache-2.0
"""L-BFGS step 与 Wolfe 线搜索的 Metal kernel：分派、对齐与派发数。

1. mps 输入调用 ``launch_lbfgs_step`` / ``launch_line_search`` 时确实走了 Metal
   （``metal.optimization.call_counts`` 增加），而不是 torch 路径。
2. 连续若干次迭代后，mps 上的全部 buffer 与 cpu torch 路径在 ``FORWARD_TOL`` 内一致，
   含 backtracking 线搜索与 ``line_search_status == 5`` 的跳过路径。
3. 每次调用的 aten 派发数为个位数（torch 路径是 900 / 137 次）。
4. 不满足 kernel 前提（非连续的原地 buffer）时直接抛错，不静默回退。

没有 MPS 的机器整文件 skip：这是硬件条件，不是实现问题；cpu 路径由 parity 测试覆盖。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cannrobo import metal
from cannrobo.backends.torch_ref import optimization as opt
from cannrobo.golden.compare import compare

if not metal.is_available():
    pytest.skip(
        "本机没有 MPS 或 torch.mps.compile_shader，Metal 优化器 kernel 无法运行（硬件条件）",
        allow_module_level=True,
    )

from cannrobo.metal import optimization as metal_opt

BATCH, HISTORY, DIM, PROBES = 5, 4, 9, 3


class _LbfgsState:
    """一套 L-BFGS buffer，布局与 ``QuasiNewtonBuffers.resize`` 一致。"""

    def __init__(self, device: torch.device) -> None:
        f = {"dtype": torch.float32, "device": device}
        self.step_vec = torch.zeros(BATCH, DIM, **f)
        self.candidates = torch.zeros(BATCH, PROBES, DIM, **f)
        self.scales = torch.linspace(0.1, 1.0, PROBES, **f)
        self.beta = torch.ones(BATCH, **f)
        self.rho = torch.zeros(HISTORY, BATCH, 1, 1, **f)
        self.y = torch.zeros(HISTORY, BATCH, DIM, 1, **f)
        self.s = torch.zeros(HISTORY, BATCH, DIM, 1, **f)
        self.x_0 = torch.zeros(BATCH, DIM, 1, **f)
        self.grad_0 = torch.zeros(BATCH, DIM, 1, **f)
        self.head = torch.zeros(BATCH, dtype=torch.int32, device=device)
        self.count = torch.zeros(BATCH, dtype=torch.int32, device=device)
        self.step_max = torch.full((DIM,), 0.5, **f)

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)
            for name in (
                "step_vec",
                "candidates",
                "rho",
                "y",
                "s",
                "x_0",
                "grad_0",
                "head",
                "count",
            )
        }

    def step(
        self, q: torch.Tensor, grad_q: torch.Tensor, status: torch.Tensor, valid: torch.Tensor
    ) -> list[torch.Tensor]:
        return opt.launch_lbfgs_step(
            self.step_vec,
            self.candidates,
            self.scales,
            self.beta,
            self.rho,
            self.y,
            self.s,
            q,
            grad_q.view(BATCH, 1, DIM),
            self.x_0,
            self.grad_0,
            self.head,
            self.count,
            0.01,
            BATCH,
            HISTORY,
            DIM,
            True,
            True,
            True,
            self.step_max,
            True,
            valid,
            status,
        )


def _lbfgs_inputs(seed: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """生成若干轮 (q, grad_q, status, valid)，覆盖接受 / 拒绝 / 跳过三种 batch。"""
    rng = np.random.default_rng(seed)
    rounds = []
    for iteration in range(HISTORY + 3):
        q = rng.standard_normal((BATCH, DIM)).astype(np.float32)
        grad_q = (q + 0.1 * rng.standard_normal((BATCH, DIM))).astype(np.float32)
        status = np.zeros(BATCH, dtype=np.int32)
        valid = np.ones(BATCH, dtype=bool)
        if iteration >= 2:
            status[iteration % BATCH] = opt.STATUS_BACKTRACK
            valid[(iteration + 1) % BATCH] = False
            grad_q[(iteration + 2) % BATCH] = -q[(iteration + 2) % BATCH]  # s^T y < 0 被拒
        rounds.append((q, grad_q, status, valid))
    return rounds


def _assert_same(cpu: dict[str, torch.Tensor], mps: dict[str, torch.Tensor], where: str) -> None:
    for name, expected in cpu.items():
        actual = mps[name].cpu().numpy()
        if expected.dtype.is_floating_point:
            compare(actual, expected.numpy(), name=f"{where}.{name}")
        else:
            np.testing.assert_array_equal(actual, expected.numpy(), err_msg=f"{where}.{name}")


def test_lbfgs_step_metal_matches_torch() -> None:
    """mps 上连续迭代的 L-BFGS 与 cpu torch 路径一致，且每次调用都走了 Metal。"""
    cpu_state = _LbfgsState(torch.device("cpu"))
    mps_state = _LbfgsState(torch.device("mps"))
    before = metal_opt.call_counts["lbfgs_step"]
    for index, (q, grad_q, status, valid) in enumerate(_lbfgs_inputs(0)):
        returned = {}
        for device, state in (("cpu", cpu_state), ("mps", mps_state)):
            tensors = [torch.from_numpy(a).to(device) for a in (q, grad_q, status, valid)]
            returned[device] = state.step(*tensors)
        _assert_same(cpu_state.buffers(), mps_state.buffers(), f"round{index}")
        assert len(returned["mps"]) == 6
        assert returned["mps"][0] is mps_state.step_vec
    assert metal_opt.call_counts["lbfgs_step"] - before == len(_lbfgs_inputs(0))


class _LineSearchState:
    """线搜索的全部原地 buffer。"""

    def __init__(self, device: torch.device, rng: np.random.Generator) -> None:
        f = {"dtype": torch.float32, "device": device}
        i = {"dtype": torch.int32, "device": device}
        self.best_cost = torch.full((BATCH,), 10.0, **f)
        self.best_action = torch.zeros(BATCH, DIM, **f)
        self.best_iteration = torch.zeros(BATCH, **i)
        self.current_iteration = torch.zeros(BATCH, **i)
        self.converged = torch.zeros(BATCH, dtype=torch.uint8, device=device)
        self.exploration_cost = torch.full((BATCH,), 5.0, **f)
        self.exploration_action = torch.from_numpy(
            rng.standard_normal((BATCH, 1, DIM)).astype(np.float32)
        ).to(device)
        self.exploration_gradient = torch.from_numpy(
            rng.standard_normal((BATCH, 1, DIM)).astype(np.float32)
        ).to(device)
        self.exploration_idx = torch.zeros(BATCH * PROBES, **i)
        self.selected_cost = torch.zeros(BATCH, **f)
        self.selected_action = torch.zeros(BATCH, 1, DIM, **f)
        self.selected_gradient = torch.zeros(BATCH, 1, DIM, **f)
        self.selected_idx = torch.zeros(BATCH * PROBES, **i)
        self.magnitudes = torch.tensor([0.1, 0.5, 1.0], **f)
        self.index = torch.zeros(BATCH, **i)
        self.status = torch.zeros(BATCH, **i)
        self.valid = torch.zeros(BATCH, dtype=torch.bool, device=device)
        self.beta = torch.ones(BATCH, **f)

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)
            for name in (
                "best_cost",
                "best_action",
                "best_iteration",
                "current_iteration",
                "converged",
                "exploration_cost",
                "exploration_action",
                "exploration_gradient",
                "exploration_idx",
                "selected_cost",
                "selected_action",
                "selected_gradient",
                "selected_idx",
                "index",
                "status",
                "valid",
                "beta",
            )
        }

    def search(
        self,
        cost: torch.Tensor,
        action: torch.Tensor,
        gradient: torch.Tensor,
        direction: torch.Tensor,
        *,
        strong_wolfe: bool,
        approx_wolfe: bool,
        backtracking: bool,
    ) -> None:
        opt.launch_line_search(
            self.best_cost,
            self.best_action,
            self.best_iteration,
            self.current_iteration,
            self.converged,
            2,
            1e-3,
            1e-3,
            self.exploration_cost,
            self.exploration_action,
            self.exploration_gradient,
            self.exploration_idx,
            self.selected_cost,
            self.selected_action,
            self.selected_gradient,
            self.selected_idx,
            cost,
            action,
            gradient,
            direction,
            self.magnitudes,
            self.index,
            self.status,
            self.valid,
            1e-4,
            0.9,
            strong_wolfe,
            approx_wolfe,
            PROBES,
            DIM,
            BATCH,
            backtracking,
            self.beta,
        )


@pytest.mark.parametrize(
    ("strong_wolfe", "approx_wolfe", "backtracking"),
    [(False, True, False), (True, False, False), (False, False, True)],
)
def test_line_search_metal_matches_torch(
    strong_wolfe: bool, approx_wolfe: bool, backtracking: bool
) -> None:
    """三种线搜索模式下 mps 与 cpu torch 路径的全部状态一致，且每次调用都走了 Metal。"""
    rng = np.random.default_rng(1)
    cpu_state = _LineSearchState(torch.device("cpu"), np.random.default_rng(1))
    mps_state = _LineSearchState(torch.device("mps"), np.random.default_rng(1))
    before = metal_opt.call_counts["line_search"]
    rounds = 6
    for index in range(rounds):
        # 候选代价围绕基线随机分布，让 Wolfe / Armijo / 无候选三种情形都出现。
        cost = (5.0 + rng.standard_normal((BATCH, PROBES, 1)) * 2.0).astype(np.float32)
        cost[index % BATCH] = 9.0  # 该 batch 全部候选失败
        action = rng.standard_normal((BATCH, PROBES, DIM)).astype(np.float32)
        direction = -rng.random((BATCH, 1, DIM)).astype(np.float32)
        gradient = (0.3 * rng.standard_normal((BATCH, PROBES, DIM))).astype(np.float32)
        for device, state in (("cpu", cpu_state), ("mps", mps_state)):
            tensors = [torch.from_numpy(a).to(device) for a in (cost, action, gradient, direction)]
            state.search(
                *tensors,
                strong_wolfe=strong_wolfe,
                approx_wolfe=approx_wolfe,
                backtracking=backtracking,
            )
        _assert_same(cpu_state.buffers(), mps_state.buffers(), f"round{index}")
    assert metal_opt.call_counts["line_search"] - before == rounds
    statuses = set(cpu_state.status.tolist())
    assert statuses, "没有产生任何状态"


def _count_dispatches(fn) -> int:
    class Counter(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.count += 1
            return func(*args, **(kwargs or {}))

    counter = Counter()
    with counter:
        fn()
    torch.mps.synchronize()
    return counter.count


def test_metal_dispatch_count_is_single_digit() -> None:
    """两算子每次调用的 aten 派发数为个位数（torch 路径分别是约 900 / 137 次）。"""
    state = _LbfgsState(torch.device("mps"))
    q, grad_q, status, valid = _lbfgs_inputs(2)[0]
    tensors = [torch.from_numpy(a).to("mps") for a in (q, grad_q, status, valid)]
    state.step(*tensors)  # 预热：编译 kernel
    assert _count_dispatches(lambda: state.step(*tensors)) < 10

    search = _LineSearchState(torch.device("mps"), np.random.default_rng(3))
    rng = np.random.default_rng(4)
    cost = torch.from_numpy((5.0 + rng.standard_normal((BATCH, PROBES, 1))).astype(np.float32))
    action = torch.from_numpy(rng.standard_normal((BATCH, PROBES, DIM)).astype(np.float32))
    gradient = torch.from_numpy(rng.standard_normal((BATCH, PROBES, DIM)).astype(np.float32))
    direction = torch.from_numpy(-rng.random((BATCH, 1, DIM)).astype(np.float32))
    args = [t.to("mps") for t in (cost, action, gradient, direction)]
    kwargs = {"strong_wolfe": False, "approx_wolfe": True, "backtracking": False}
    search.search(*args, **kwargs)
    assert _count_dispatches(lambda: search.search(*args, **kwargs)) < 10


def test_metal_precondition_failure_raises() -> None:
    """原地 buffer 非连续时直接抛错，而不是静默回退到 torch 路径。"""
    state = _LbfgsState(torch.device("mps"))
    state.step_vec = torch.zeros(BATCH, DIM * 2, device="mps")[:, ::2]
    q, grad_q, status, valid = _lbfgs_inputs(5)[0]
    tensors = [torch.from_numpy(a).to("mps") for a in (q, grad_q, status, valid)]
    before = metal_opt.call_counts["lbfgs_step"]
    with pytest.raises(RuntimeError, match="连续"):
        state.step(*tensors)
    assert metal_opt.call_counts["lbfgs_step"] == before
