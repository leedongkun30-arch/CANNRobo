# SPDX-License-Identifier: Apache-2.0
"""``launch_lbfgs_compact_step`` 的自检测试（没有 golden 数据，franka 默认不走这条路径）。

紧凑表示（Byrd–Nocedal–Schnabel）与 two-loop recursion 在数学上是同一个
``H_k = gamma I + ...`` 的两种算法，只要两者用同样的 ``gamma``、同样的 history 且紧凑路径
没有触发回退，``step_vec`` 应当一致。上游两者的 ``gamma`` 定义相同（接受新对时用候选对，
拒绝时用最新对；几何缩放 ``sqrt(s^T s / y^T y)`` 或 ``s^T y / y^T y``），所以这里直接
用本仓库的 ``launch_lbfgs_step`` 作参照。

这是**自检**，不是 golden 对齐：验证的是从 kernel 源码推出的性质——

1. 二次型目标上连续迭代（含环形 buffer 回绕），紧凑版与 two-loop 版给出一致的方向；
2. ``inverse_r_buffer`` 在有效槽位上等于 ``triu(S Y^T)`` 的逆（``QuasiNewtonBuffers.
   rebuild_compact_state`` 的定义）；
3. ``line_search_status == 5`` 时只重写 ``candidates``；
4. 曲率非正的候选对被拒绝，history 与游标不动但参考点前进；
5. ``line_search_status == 4`` 走 two-loop 回退，结果与 ``launch_lbfgs_step`` 一致。
"""

from __future__ import annotations

import torch

from cannrobo.backends.torch_ref.optimization import (
    launch_lbfgs_compact_step,
    launch_lbfgs_step,
)
from cannrobo.golden.compare import FORWARD_TOL

DEVICE = torch.device("cpu")


class _State:
    """一套 L-BFGS buffer，布局与 ``QuasiNewtonBuffers.resize`` 一致。"""

    def __init__(self, batch: int, history: int, dim: int, probes: int, compact: bool) -> None:
        f = {"dtype": torch.float32, "device": DEVICE}
        self.batch, self.history, self.dim = batch, history, dim
        self.step_vec = torch.zeros(batch, dim, **f)
        self.candidates = torch.zeros(batch, probes, dim, **f)
        self.scales = torch.linspace(0.1, 1.0, probes, **f)
        self.beta = torch.ones(batch, **f)
        self.rho = torch.full((history, batch, 1, 1), 1.0 if compact else 0.0, **f)
        self.y = torch.zeros(history, batch, dim, 1, **f)
        self.s = torch.zeros(history, batch, dim, 1, **f)
        self.x_0 = torch.zeros(batch, dim, 1, **f)
        self.grad_0 = torch.zeros(batch, dim, 1, **f)
        self.head = torch.zeros(batch, dtype=torch.int32, device=DEVICE)
        self.count = torch.zeros(batch, dtype=torch.int32, device=DEVICE)
        self.step_max = torch.full((dim,), 0.5, **f)
        self.inverse_r = torch.eye(history, **f).expand(batch, -1, -1).clone()
        self.workspace = torch.empty(1, **f)
        self.compact = compact

    def step(
        self,
        q: torch.Tensor,
        grad_q: torch.Tensor,
        status: torch.Tensor,
        valid: torch.Tensor,
        *,
        scale_step: bool = True,
        geometric: bool = True,
        epsilon: float = 0.01,
    ) -> list[torch.Tensor]:
        if self.compact:
            return launch_lbfgs_compact_step(
                self.step_vec,
                self.candidates,
                self.scales,
                self.beta,
                self.rho,
                self.y,
                self.s,
                self.inverse_r,
                self.workspace,
                q,
                grad_q.view(self.batch, 1, self.dim),
                self.x_0,
                self.grad_0,
                self.head,
                self.count,
                self.step_max,
                epsilon,
                self.batch,
                self.history,
                self.dim,
                0,
                scale_step,
                valid,
                geometric,
                status,
            )
        return launch_lbfgs_step(
            self.step_vec,
            self.candidates,
            self.scales,
            self.beta,
            self.rho,
            self.y,
            self.s,
            q,
            grad_q.view(self.batch, 1, self.dim),
            self.x_0,
            self.grad_0,
            self.head,
            self.count,
            epsilon,
            self.batch,
            self.history,
            self.dim,
            True,
            False,
            geometric,
            self.step_max,
            scale_step,
            valid,
            status,
        )


def _spd(batch: int, dim: int, generator: torch.Generator) -> torch.Tensor:
    """每个 batch 一个条件数温和的 SPD 矩阵。"""
    a = torch.randn(batch, dim, dim, generator=generator)
    return a @ a.transpose(1, 2) / dim + torch.eye(dim)


def _run_quadratic(
    states: list[_State],
    iterations: int,
    *,
    batch: int,
    dim: int,
    seed: int,
    geometric: bool = True,
    status_value: int = 1,
) -> list[list[torch.Tensor]]:
    """在 ``0.5 x^T A x`` 上迭代，所有 state 喂同样的 ``(q, grad_q)`` 序列。

    Returns:
        每个 state 每次迭代后的 ``step_vec`` 副本。
    """
    generator = torch.Generator().manual_seed(seed)
    a = _spd(batch, dim, generator)
    x = torch.randn(batch, dim, generator=generator)
    status = torch.full((batch,), status_value, dtype=torch.int32)
    valid = torch.ones(batch, dtype=torch.bool)
    grad = (a @ x.unsqueeze(-1)).squeeze(-1)
    for state in states:
        state.x_0.copy_(x.view(batch, dim, 1))
        state.grad_0.copy_(grad.view(batch, dim, 1))
    history: list[list[torch.Tensor]] = [[] for _ in states]
    for _ in range(iterations):
        grad = (a @ x.unsqueeze(-1)).squeeze(-1)
        for index, state in enumerate(states):
            state.step(x.clone(), grad.clone(), status, valid, geometric=geometric)
            history[index].append(state.step_vec.clone())
        # 用第一个 state 的方向前进，保证各 state 看到同一序列。
        x = x + 0.7 * states[0].step_vec
    return history


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    torch.testing.assert_close(actual, expected, msg=name, **FORWARD_TOL)


def test_compact_matches_two_loop_on_quadratic() -> None:
    """二次型上连续 12 步（M=4，回绕三次），紧凑版与 two-loop 版方向一致。"""
    batch, history, dim = 16, 4, 7
    for geometric in (True, False):
        two_loop = _State(batch, history, dim, 3, compact=False)
        compact = _State(batch, history, dim, 3, compact=True)
        steps = _run_quadratic(
            [two_loop, compact], 12, batch=batch, dim=dim, seed=3, geometric=geometric
        )
        for iteration, (expected, actual) in enumerate(zip(steps[0], steps[1])):
            _assert_close(actual, expected, f"geometric={geometric} iter={iteration} step_vec")
        _assert_close(compact.candidates, two_loop.candidates, "candidates")
        assert torch.equal(compact.head, two_loop.head)
        assert torch.equal(compact.count, two_loop.count)
        assert torch.equal(compact.count, torch.full_like(compact.count, history))
        _assert_close(compact.s, two_loop.s, "s_buffer")
        _assert_close(compact.y, two_loop.y, "y_buffer")
        _assert_close(compact.rho, two_loop.rho, "rho_buffer")


def test_inverse_r_is_inverse_of_upper_triangular_sty() -> None:
    """``inverse_r_buffer`` 的有效块等于 ``inv(triu(S Y^T))``（按时间顺序）。"""
    batch, history, dim = 8, 5, 6
    for iterations in (3, 9):  # 未填满 / 已回绕
        compact = _State(batch, history, dim, 2, compact=True)
        _run_quadratic([compact], iterations, batch=batch, dim=dim, seed=11)
        for b in range(batch):
            count = int(compact.count[b])
            head = int(compact.head[b])
            # 第一步 s = y = 0 被拒绝，所以有效对数比迭代次数少一。
            assert count == min(iterations - 1, history)
            logical = (torch.arange(count) + head - count) % history
            s = compact.s[logical, b, :, 0].double()
            y = compact.y[logical, b, :, 0].double()
            upper = torch.triu(s @ y.T)
            expected = torch.linalg.inv(upper)
            actual = compact.inverse_r[b][logical[:, None], logical[None, :]].double()
            # kernel 只读写逻辑上三角；回绕后被覆盖的槽位在下三角留有旧值，
            # 上游不清理（rebuild_compact_state 也只写上三角），所以只比上三角。
            torch.testing.assert_close(torch.triu(actual), expected, rtol=1e-3, atol=1e-4)
            torch.testing.assert_close(
                compact.rho[logical, b, 0, 0].double(), 1.0 / torch.diagonal(upper),
                rtol=1e-4, atol=1e-6,
            )
            # 未使用的槽位保持单位阵。
            unused = torch.tensor([i for i in range(history) if i not in logical.tolist()])
            if unused.numel():
                assert torch.equal(
                    compact.inverse_r[b][unused[:, None], unused[None, :]],
                    torch.eye(unused.numel()),
                )


def test_backtrack_status_only_rewrites_candidates() -> None:
    """``line_search_status == 5``：history、参考点、step_vec 都不动，只按旧 step 写 candidates。"""
    batch, history, dim = 4, 3, 5
    compact = _State(batch, history, dim, 3, compact=True)
    _run_quadratic([compact], 2, batch=batch, dim=dim, seed=5)
    snapshot = {
        name: getattr(compact, name).clone()
        for name in ("step_vec", "rho", "y", "s", "x_0", "grad_0", "head", "count", "inverse_r")
    }
    q = torch.randn(batch, dim)
    grad_q = torch.randn(batch, dim)
    status = torch.full((batch,), 5, dtype=torch.int32)
    compact.beta.fill_(0.1)
    compact.step(q, grad_q, status, torch.ones(batch, dtype=torch.bool))
    for name, before in snapshot.items():
        assert torch.equal(getattr(compact, name), before), name
    expected = q.view(batch, 1, dim) + 0.1 * compact.scales.view(1, -1, 1) * snapshot[
        "step_vec"
    ].view(batch, 1, dim)
    _assert_close(compact.candidates, expected, "candidates")


def test_rejected_pair_keeps_history_but_advances_reference() -> None:
    """``s^T y <= 0`` 或 ``curvature_update_valid`` 为假：history 不动，``x_0/grad_0`` 前进。"""
    batch, history, dim = 6, 3, 4
    compact = _State(batch, history, dim, 2, compact=True)
    _run_quadratic([compact], 2, batch=batch, dim=dim, seed=7)
    before = {name: getattr(compact, name).clone() for name in ("rho", "y", "s", "head", "count")}
    x_prev = compact.x_0.clone().view(batch, dim)
    g_prev = compact.grad_0.clone().view(batch, dim)
    s = torch.randn(batch, dim)
    # 前 3 个 batch：负曲率；后 3 个 batch：正曲率但 curvature_update_valid=False。
    y = torch.cat([-s[:3], s[3:]], dim=0)
    valid = torch.tensor([True, True, True, False, False, False])
    q = x_prev + s
    grad_q = g_prev + y
    compact.step(q, grad_q, torch.ones(batch, dtype=torch.int32), valid)
    for name, value in before.items():
        assert torch.equal(getattr(compact, name), value), name
    assert torch.equal(compact.x_0.view(batch, dim), q)
    assert torch.equal(compact.grad_0.view(batch, dim), grad_q)
    assert torch.isfinite(compact.step_vec).all()


def test_fallback_status_uses_two_loop() -> None:
    """``line_search_status == 4`` 时紧凑版走 two-loop 回退，和 ``launch_lbfgs_step`` 一致。"""
    batch, history, dim = 8, 4, 6
    two_loop = _State(batch, history, dim, 3, compact=False)
    compact = _State(batch, history, dim, 3, compact=True)
    steps = _run_quadratic(
        [two_loop, compact], 6, batch=batch, dim=dim, seed=13, status_value=4
    )
    for iteration, (expected, actual) in enumerate(zip(steps[0], steps[1])):
        _assert_close(actual, expected, f"iter={iteration} step_vec")
    assert torch.equal(compact.head, two_loop.head)
    assert torch.equal(compact.count, two_loop.count)
