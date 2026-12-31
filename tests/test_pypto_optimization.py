# SPDX-License-Identifier: Apache-2.0
"""线搜索与 L-BFGS step 的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式：

- **golden 是纯 CPU torch**——就是 ``backends/torch_ref/optimization.py`` 的实现，在
  ``torch.device("cpu")`` 上跑、不 import ``torch_npu``。输入工厂自带固定 seed，
  两边用同一份输入；两个算子都是**原地改写**，所以每次调用都从同一份初值重新建 buffer。
- **阈值硬编码在本文件里**（:data:`RTOL` / :data:`ATOL`），整数与标志位要求**精确相等**。
- **每个用例都跑真实规模**：``batch = 32``、``history_m = 8``、``v_dim = 7``、
  ``n_linesearch = 3``，和 golden 里 franka 的 IK / trajopt 完全一致；另外加一组
  ``v_dim = 224``（= 32 步 × 7 关节）的大变量维，覆盖"串行扫变量维"的长链。

覆盖矩阵（线搜索）：

- **三种模式全覆盖**：``strong_wolfe`` / ``approx_wolfe`` / ``backtracking``，加上
  "两个都关"的朴素 Wolfe。输入由一个二次模型造出来（:func:`_line_search_problem`），
  曲率系数横跨 batch，所以 Wolfe / 仅 Armijo / 都不满足三种情形都真的出现——
  用例里**断言状态直方图确实覆盖到**，否则这条测试什么都没验证。
- backtracking 失败时 ``beta *= 0.1``、成功时 ``beta = 1``，状态写 5。
- ``n_linesearch == 1``（``approx_wolfe`` 的强制探索下标退化成 0）。

覆盖矩阵（L-BFGS）：

- ``use_geometric_scaling`` / ``stable_mode`` / ``scale_step`` 的组合。
- **环形 history 回绕**：连续跑 ``history_m + 3`` 步，``history_head`` 绕过 0 一次以上，
  每步都比全部输出与两个游标。
- **曲率被拒**：构造 ``s^T y <= 0`` 的 batch，history buffer 与游标必须一个字节都不动。
- **``line_search_status == 5`` 跳过**：``step_vec`` / 参考点 / history 全部保持原样，
  只重写 ``candidates``。
- ``launch_lbfgs_compact_step`` 在 npu 上仍走 torch（本次没做），用例断言它不碰 PyPTO 的
  启动计数——把"没做"这件事钉在测试里，而不是只写在 docstring 里。

没有 npu 时整组 skip —— 这是**硬件条件**，不是实现缺陷。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.backends.torch_ref import optimization as to
from cannrobo.pypto import optimization as po

#: 需要真实硬件的用例都挂这个标记（源码哈希那条不挂，任何机器都跑）。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 优化器测试",
)

NPU = "npu:0"
CPU = "cpu"

#: 真实规模，与 golden 里 franka 的 IK / trajopt 完全一致。
BATCH = 32
HISTORY_M = 8
V_DIM = 7
N_LINESEARCH = 3
#: 大变量维的额外一组：32 步 × 7 关节，覆盖"线程内串行扫变量维"的长链。
BIG_V_DIM = 224

#: 浮点输出的容差，**硬编码**。实测（batch 32、v_dim 7/224，与纯 CPU torch 比）
#: 最大绝对误差：线搜索的全部输出 0（逐位相等）；L-BFGS 的 ``step_vec`` 8.9e-08、
#: ``candidates`` 2.4e-07、``rho_buffer`` 4.1e+03（量级 1.7e+08，相对 2.4e-05）。
#: ``rho = 1/(s^T y)`` 在 ``s^T y`` 接近 0 时量级会冲到 1e8，所以判据必须以相对误差为主。
RTOL = 1.0e-4
ATOL = 1.0e-5

#: 线搜索的 Wolfe 阈值，与 golden 的 franka 配置一致。
ARMIJO_C1 = 1.0e-5
CURVATURE_C2 = 0.9
CONVERGENCE_ITERATION = 10


# ============================================================================
# 线搜索
# ============================================================================


def _line_search_problem(seed, batch, v_dim, n_linesearch):
    """按二次模型造一组线搜索输入，让三种判据情形都真的出现。

    令 ``dd0 = grad0 · direction < 0``（下降方向），候选代价取
    ``cost_c = cost0 + alpha_c * dd0 * (1 - curvature_b * alpha_c / 2)``，
    候选梯度取 ``grad_c = grad0 * (1 - curvature_b * alpha_c)``。于是：

    - ``curvature_b * alpha_c >= 2`` → Armijo 都不满足（代价反而上升）；
    - ``0.1 <= curvature_b * alpha_c < 2`` → Wolfe 满足（``dd_c >= 0.9 * dd0``）；
    - ``curvature_b * alpha_c < 0.1`` → 只满足 Armijo。

    ``curvature_b`` 在 batch 上横跨 ``[-1, 12]``：上界取到 12 是为了让最大的那几个 batch
    连**最小**的步长都不满足 Armijo（``curvature_b * alpha_min >= 2``），这样 backtracking
    模式下"全部候选都失败 → 状态 5、``beta`` 缩减"这条分支才会被走到。
    """
    gen = torch.Generator().manual_seed(seed)
    grad0 = (torch.rand(batch, v_dim, generator=gen) - 0.5) * 2.0
    direction = -grad0
    dd0 = (grad0 * direction).sum(dim=-1, keepdim=True)  # (B,1) < 0
    alpha = torch.linspace(0.25, 1.0, n_linesearch).reshape(1, n_linesearch, 1)
    curvature = torch.linspace(-1.0, 12.0, batch).reshape(batch, 1, 1)
    cost0 = 1.0 + torch.rand(batch, 1, generator=gen)
    cost = cost0.reshape(batch, 1, 1) + alpha * dd0.reshape(batch, 1, 1) * (
        1.0 - curvature * alpha * 0.5
    )
    scale = 1.0 - curvature * alpha  # (B, N, 1)
    search_gradient = grad0.reshape(batch, 1, v_dim) * scale
    search_action = grad0.reshape(batch, 1, v_dim) + alpha * direction.reshape(batch, 1, v_dim)
    return {
        "best_cost": cost0.reshape(batch) + 0.5,
        "best_action": torch.full((batch, v_dim), -3.0),
        "best_iteration": torch.full((batch,), 2, dtype=torch.int32),
        "current_iteration": torch.full((batch,), 7, dtype=torch.int32),
        "converged_global": torch.zeros(batch, dtype=torch.uint8),
        "exploration_cost": cost0.reshape(batch),
        "exploration_action": torch.full((batch, v_dim), -5.0),
        "exploration_gradient": grad0.clone(),
        "exploration_idx": torch.full((batch * n_linesearch,), -9, dtype=torch.int32),
        "selected_cost": torch.full((batch,), -9.0),
        "selected_action": torch.full((batch, v_dim), -9.0),
        "selected_gradient": torch.full((batch, v_dim), -9.0),
        "selected_idx": torch.full((batch * n_linesearch,), -9, dtype=torch.int32),
        "search_cost": cost.reshape(batch, n_linesearch),
        "search_action": search_action.contiguous(),
        "search_gradient": search_gradient.contiguous(),
        "step_direction": direction.clone(),
        "search_magnitudes": alpha.reshape(n_linesearch).contiguous(),
        "line_search_index": torch.full((batch,), -9, dtype=torch.int32),
        "line_search_status": torch.full((batch,), -9, dtype=torch.int32),
        "curvature_update_valid": torch.zeros(batch, dtype=torch.bool),
        "beta": torch.full((batch,), 0.5),
    }


def _run_line_search(device, problem, strong_wolfe, approx_wolfe, backtracking, use_pypto=True):
    """在 ``device`` 上跑一次线搜索，返回 cpu 上的全部 buffer、启动数与路径。"""
    data = {key: value.clone().to(device) for key, value in problem.items()}
    batch = data["best_cost"].numel()
    v_dim = data["step_direction"].shape[-1]
    n_linesearch = data["search_magnitudes"].numel()
    before = dict(po.STATS)
    old = to.USE_PYPTO
    to.USE_PYPTO = use_pypto
    try:
        to.launch_line_search(
            data["best_cost"],
            data["best_action"],
            data["best_iteration"],
            data["current_iteration"],
            data["converged_global"],
            CONVERGENCE_ITERATION,
            0.0,
            0.0,
            data["exploration_cost"],
            data["exploration_action"],
            data["exploration_gradient"],
            data["exploration_idx"],
            data["selected_cost"],
            data["selected_action"],
            data["selected_gradient"],
            data["selected_idx"],
            data["search_cost"],
            data["search_action"],
            data["search_gradient"],
            data["step_direction"],
            data["search_magnitudes"],
            data["line_search_index"],
            data["line_search_status"],
            data["curvature_update_valid"],
            ARMIJO_C1,
            CURVATURE_C2,
            strong_wolfe,
            approx_wolfe,
            n_linesearch,
            v_dim,
            batch,
            backtracking,
            data["beta"],
        )
        path = to.LAST_PATH
    finally:
        to.USE_PYPTO = old
    if device == NPU:
        torch.npu.synchronize()
    launched = {key: po.STATS[key] - before[key] for key in before}
    return {key: value.cpu() for key, value in data.items()}, launched, path


def _assert_same(got, ref, name):
    """浮点按 :data:`RTOL` / :data:`ATOL` 比，整数与标志位要求精确相等。"""
    for key, value in got.items():
        if value.dtype in (torch.int32, torch.int64, torch.uint8, torch.bool):
            assert torch.equal(value, ref[key]), f"{name}.{key} 不精确相等"
        else:
            torch.testing.assert_close(
                value,
                ref[key],
                rtol=RTOL,
                atol=ATOL,
                msg=lambda text, k=key: f"{name}.{k}: {text}",
            )


@pytest.mark.parametrize("v_dim", [V_DIM, BIG_V_DIM], ids=["dof7", "dim224"])
@pytest.mark.parametrize(
    ("strong_wolfe", "approx_wolfe", "backtracking"),
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
    ids=["plain_wolfe", "strong_wolfe", "approx_wolfe", "backtracking"],
)
@requires_npu
def test_line_search_matches_cpu(
    strong_wolfe: bool, approx_wolfe: bool, backtracking: bool, v_dim: int
) -> None:
    """线搜索三种模式（加朴素 Wolfe）下全部 22 个 buffer 与纯 CPU torch 参考一致。

    顺带断言这组输入**真的**覆盖到多种状态（Wolfe / 仅 Armijo / 都不满足），
    否则"模式都实现了"这句话没有判据。
    """
    problem = _line_search_problem(11, BATCH, v_dim, N_LINESEARCH)
    got, launched, path = _run_line_search(NPU, problem, strong_wolfe, approx_wolfe, backtracking)
    assert path == "pypto"
    assert launched == {"line_search": 1, "lbfgs_step": 0}
    ref, _, ref_path = _run_line_search(CPU, problem, strong_wolfe, approx_wolfe, backtracking)
    assert ref_path == "torch", "cpu 输入绝不能走 PyPTO"

    statuses = set(got["line_search_status"].tolist())
    assert len(statuses) >= 2, f"这组输入只产生了状态 {statuses}，等于没覆盖到分支"
    assert statuses <= {0, 1, 2, 4, 5}, f"出现了未定义的状态码 {statuses}"
    _assert_same(got, ref, f"line_search/s{strong_wolfe}a{approx_wolfe}b{backtracking}/d{v_dim}")


@requires_npu
def test_line_search_backtracking_beta_and_status() -> None:
    """backtracking：失败的 batch 状态写 5 且 ``beta *= 0.1``，成功的写 ``beta = 1``。

    这两条是 backtracking 模式独有的副作用，和"选哪个候选"是两件事，单独验。
    """
    problem = _line_search_problem(12, BATCH, V_DIM, N_LINESEARCH)
    got, _, _ = _run_line_search(NPU, problem, False, False, True)
    ref, _, _ = _run_line_search(CPU, problem, False, False, True)
    failed = got["line_search_status"] == po.STATUS_BACKTRACK
    assert failed.any(), "这组输入应当有 batch 线搜索失败（否则覆盖不到 beta 缩减）"
    assert (~failed).any(), "这组输入应当有 batch 线搜索成功"
    torch.testing.assert_close(
        got["beta"][failed], problem["beta"][failed] * po.BACKTRACK_FACTOR, rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(
        got["beta"][~failed], torch.ones_like(got["beta"][~failed]), rtol=RTOL, atol=ATOL
    )
    assert torch.all(got["curvature_update_valid"][failed] == 0)
    _assert_same(got, ref, "line_search/backtracking_beta")


@pytest.mark.parametrize("approx_wolfe", [False, True], ids=["plain", "approx"])
@requires_npu
def test_line_search_single_candidate_matches_cpu(approx_wolfe: bool) -> None:
    """``n_linesearch == 1``：``approx_wolfe`` 的强制探索下标从 1 退化成 0。"""
    problem = _line_search_problem(13, BATCH, V_DIM, 1)
    got, _, path = _run_line_search(NPU, problem, False, approx_wolfe, False)
    assert path == "pypto"
    ref, _, _ = _run_line_search(CPU, problem, False, approx_wolfe, False)
    _assert_same(got, ref, f"line_search/n1/approx={approx_wolfe}")


@requires_npu
def test_line_search_disabled_falls_back_to_torch() -> None:
    """``USE_PYPTO = False`` 时 npu 输入走 torch 路径，一次 kernel 都不启动。"""
    problem = _line_search_problem(14, BATCH, V_DIM, N_LINESEARCH)
    _, launched, path = _run_line_search(NPU, problem, False, True, False, use_pypto=False)
    assert path == "torch"
    assert all(value == 0 for value in launched.values()), launched


# ============================================================================
# L-BFGS step
# ============================================================================


def _lbfgs_problem(seed, batch, history_m, v_dim, candidate_count=3):
    """造一组 L-BFGS 输入：history 已经半满、游标散落在各个槽位。

    ``history_head`` 故意取 ``b % history_m``，让环形 buffer 的起点在 batch 之间各不相同
    （上游的物理槽位是逐 batch 独立的，写错成全 batch 共用一个 head 的实现在这里会挂）。

    **曲率必须是良态的**：history 的 ``y`` 和候选对的 ``y`` 都按 ``y = s * d``（``d`` 逐元素
    取 ``[0.5, 1.5]``）造出来，于是 ``s^T y = Σ d_i s_i^2`` 没有大项抵消、``rho = 1/(s^T y)``
    停在 1e2 量级。用**独立随机**的 ``s`` 和 ``y`` 是不行的：``s^T y`` 会偶然落到 1e-6，
    ``rho`` 冲到 1e5，two-loop 把 fp32 的 1 ulp 放大成整个 ``step_vec`` 的符号差——
    这时 npu 与 cpu 的差异是**输入病态**而不是实现不一致（实测过，差 0.4 / 限幅 0.2）。
    真实求解里 ``y`` 本来就是 ``s`` 经 Hessian 映射来的，所以这样造才是真实规模。
    ``b % 5 == 0`` 的 batch 把 ``d`` 取负，制造一组**良态但曲率为负**的候选对（会被拒）。
    """
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.rand(*shape, generator=gen) - 0.5) * 2.0 * scale

    s_buffer = rand(history_m, batch, v_dim, 1, scale=0.1)
    y_buffer = s_buffer * (0.5 + torch.rand(history_m, batch, v_dim, 1, generator=gen))
    rho = 1.0 / (s_buffer * y_buffer).sum(dim=2, keepdim=True)
    x_0 = rand(batch, v_dim)
    grad_0 = rand(batch, v_dim)
    step = rand(batch, v_dim, scale=0.05)
    curvature = 0.5 + torch.rand(batch, v_dim, generator=gen)
    curvature[torch.arange(batch) % 5 == 0] *= -1.0
    return {
        "step_vec": torch.full((batch, v_dim), -9.0),
        "candidates": torch.full((batch, candidate_count, v_dim), -9.0),
        "candidate_scales": torch.tensor([0.25, 0.5, 1.0][:candidate_count]),
        "candidate_beta": 0.5 + torch.rand(batch, generator=gen),
        "rho_buffer": rho.contiguous(),
        "y_buffer": y_buffer.contiguous(),
        "s_buffer": s_buffer.contiguous(),
        "q": x_0 + step,
        "grad_q": grad_0 + step * curvature,
        "x_0": x_0,
        "grad_0": grad_0,
        "history_head": (torch.arange(batch, dtype=torch.int32) % history_m),
        "history_count": torch.full((batch,), history_m // 2, dtype=torch.int32),
        "optimization_step_max": torch.full((v_dim,), 0.2),
        "curvature_update_valid": torch.ones(batch, dtype=torch.bool),
        "line_search_status": torch.ones(batch, dtype=torch.int32),
    }


def _run_lbfgs(
    device,
    problem,
    stable_mode=True,
    use_geometric_scaling=True,
    scale_step=True,
    use_pypto=True,
    epsilon=0.01,
):
    """在 ``device`` 上跑一次 L-BFGS step，返回 cpu 上的全部 buffer、启动数与路径。"""
    data = {key: value.clone().to(device) for key, value in problem.items()}
    batch = data["step_vec"].shape[0]
    v_dim = data["step_vec"].shape[1]
    history_m = data["s_buffer"].shape[0]
    before = dict(po.STATS)
    old = to.USE_PYPTO
    to.USE_PYPTO = use_pypto
    try:
        returned = to.launch_lbfgs_step(
            data["step_vec"],
            data["candidates"],
            data["candidate_scales"],
            data["candidate_beta"],
            data["rho_buffer"],
            data["y_buffer"],
            data["s_buffer"],
            data["q"],
            data["grad_q"],
            data["x_0"],
            data["grad_0"],
            data["history_head"],
            data["history_count"],
            epsilon,
            batch,
            history_m,
            v_dim,
            stable_mode,
            True,  # use_shared_buffers，CUDA 的 shared memory 开关，被忽略
            use_geometric_scaling,
            data["optimization_step_max"],
            scale_step,
            data["curvature_update_valid"],
            data["line_search_status"],
        )
        path = to.LAST_PATH
    finally:
        to.USE_PYPTO = old
    if device == NPU:
        torch.npu.synchronize()
    launched = {key: po.STATS[key] - before[key] for key in before}
    names = ["step_vec", "rho_buffer", "y_buffer", "s_buffer", "x_0", "grad_0"]
    assert [t.data_ptr() for t in returned] == [data[n].data_ptr() for n in names], (
        "返回值必须是原地改写的那几个 buffer 本身，顺序与上游一致"
    )
    return {key: value.cpu() for key, value in data.items()}, launched, path


@pytest.mark.parametrize("v_dim", [V_DIM, BIG_V_DIM], ids=["dof7", "dim224"])
@pytest.mark.parametrize("scale_step", [True, False], ids=["scale_step", "no_scale"])
@pytest.mark.parametrize("geometric", [True, False], ids=["geometric", "rho_gamma"])
@pytest.mark.parametrize("stable", [True, False], ids=["stable", "unstable"])
@requires_npu
def test_lbfgs_step_matches_cpu(
    stable: bool, geometric: bool, scale_step: bool, v_dim: int
) -> None:
    """L-BFGS step：四个开关的全部组合下六个输出 buffer 与纯 CPU torch 参考一致。

    顺带检查启动数就是设计里的 1 次，以及 ``candidates`` 每个格子都被写到。
    """
    problem = _lbfgs_problem(21, BATCH, HISTORY_M, v_dim)
    got, launched, path = _run_lbfgs(NPU, problem, stable, geometric, scale_step)
    assert path == "pypto"
    assert launched == {"line_search": 0, "lbfgs_step": 1}
    assert not (got["candidates"] == -9.0).any(), "candidates 有格子没被写到"
    ref, _, ref_path = _run_lbfgs(CPU, problem, stable, geometric, scale_step)
    assert ref_path == "torch", "cpu 输入绝不能走 PyPTO"
    _assert_same(got, ref, f"lbfgs/s{stable}g{geometric}c{scale_step}/d{v_dim}")


@requires_npu
def test_lbfgs_ring_history_wraps_around() -> None:
    """环形 history 回绕：连续跑 ``history_m + 3`` 步，``head`` 至少绕过 0 一次。

    每一步都换一组 ``q`` / ``grad_q``（真实求解里也是这样），npu 与 cpu 各自独立演进，
    每步比全部输出与两个游标。只跑一步是看不出回绕的——物理槽位算错（比如少取一次模）
    要到 head 从 M-1 跳回 0 那一步才暴露。
    """
    problem = _lbfgs_problem(22, BATCH, HISTORY_M, V_DIM)
    gen = torch.Generator().manual_seed(23)
    states = {
        device: {key: value.clone().to(device) for key, value in problem.items()}
        for device in (NPU, CPU)
    }
    seen_heads = set()
    for step in range(HISTORY_M + 3):
        delta_q = (torch.rand(BATCH, V_DIM, generator=gen) - 0.5) * 0.1
        # y 与 s 同向（曲率为正），保证每一步都被接受——否则 head 不前进，回绕就验不到。
        delta_g = delta_q * (0.5 + torch.rand(BATCH, V_DIM, generator=gen))
        snapshots = {}
        for device, data in states.items():
            data["q"] = (data["x_0"].cpu() + delta_q).to(device)
            data["grad_q"] = (data["grad_0"].cpu() + delta_g).to(device)
            to.USE_PYPTO = device == NPU
            to.launch_lbfgs_step(
                data["step_vec"],
                data["candidates"],
                data["candidate_scales"],
                data["candidate_beta"],
                data["rho_buffer"],
                data["y_buffer"],
                data["s_buffer"],
                data["q"],
                data["grad_q"],
                data["x_0"],
                data["grad_0"],
                data["history_head"],
                data["history_count"],
                0.01,
                BATCH,
                HISTORY_M,
                V_DIM,
                True,
                True,
                True,
                data["optimization_step_max"],
                True,
                data["curvature_update_valid"],
                data["line_search_status"],
            )
            if device == NPU:
                torch.npu.synchronize()
            snapshots[device] = {key: value.cpu().clone() for key, value in data.items()}
        to.USE_PYPTO = True
        seen_heads.update(snapshots[NPU]["history_head"].tolist())
        _assert_same(snapshots[NPU], snapshots[CPU], f"lbfgs/ring/step{step}")
    assert seen_heads == set(range(HISTORY_M)), (
        f"history_head 没有覆盖全部槽位（看到 {sorted(seen_heads)}），回绕没被验到"
    )
    assert torch.all(snapshots[NPU]["history_count"] == HISTORY_M), "history 应该已经填满"


@requires_npu
def test_lbfgs_curvature_rejected_leaves_history_untouched() -> None:
    """曲率被拒（``s^T y <= 0`` 或 ``curvature_update_valid`` 为假）时 history 一个字节都不动。

    三组 batch 混着放：``b % 3 == 0`` 让 ``y = -3 s``（``s^T y < 0``）、``b % 3 == 1`` 直接把
    ``curvature_update_valid`` 置假、``b % 3 == 2`` 正常接受。这样两条拒绝理由和接受路径
    同时出现，"整个 kernel 都不更新"或"全都更新"的实现都挂得掉。参考点 ``x_0`` / ``grad_0``
    **无论接受与否都要前进**（上游如此），所以这条同时验了"该动的动、不该动的不动"。
    """
    problem = _lbfgs_problem(24, BATCH, HISTORY_M, V_DIM)
    s = (torch.rand(BATCH, V_DIM, generator=torch.Generator().manual_seed(25)) - 0.5) * 0.1
    index = torch.arange(BATCH)
    flip = (index % 3 == 0).reshape(BATCH, 1)
    problem["q"] = problem["x_0"] + s
    problem["grad_q"] = problem["grad_0"] + torch.where(flip, -3.0 * s, 2.0 * s)
    valid = torch.ones(BATCH, dtype=torch.bool)
    valid[index % 3 == 1] = False
    problem["curvature_update_valid"] = valid
    rejected = (index % 3 == 0) | (index % 3 == 1)

    got, _, path = _run_lbfgs(NPU, problem, epsilon=0.01)
    assert path == "pypto"
    ref, _, _ = _run_lbfgs(CPU, problem, epsilon=0.01)
    assert rejected.any() and (~rejected).any(), "三组都要有"
    assert torch.equal(got["history_head"][rejected], problem["history_head"][rejected]), (
        "被拒时 head 不许前进"
    )
    assert torch.equal(got["history_count"][rejected], problem["history_count"][rejected]), (
        "被拒时 count 不许变"
    )
    assert torch.equal(got["s_buffer"][:, rejected], problem["s_buffer"][:, rejected]), (
        "被拒时 s_buffer 不许写"
    )
    assert torch.equal(got["y_buffer"][:, rejected], problem["y_buffer"][:, rejected]), (
        "被拒时 y_buffer 不许写"
    )
    assert torch.equal(got["rho_buffer"][:, rejected], problem["rho_buffer"][:, rejected]), (
        "被拒时 rho_buffer 不许写"
    )
    accepted = ~rejected
    assert torch.equal(
        got["history_head"][accepted],
        (problem["history_head"][accepted] + 1) % HISTORY_M,
    ), "接受时 head 要前进一格"
    torch.testing.assert_close(got["x_0"], problem["q"], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(got["grad_0"], problem["grad_q"], rtol=RTOL, atol=ATOL)
    _assert_same(got, ref, "lbfgs/curvature_rejected")


@requires_npu
def test_lbfgs_status_backtrack_skips_step() -> None:
    """``line_search_status == 5`` 的 batch 整个 step 跳过，只重写 ``candidates``。

    被跳过的 batch：``step_vec`` / ``x_0`` / ``grad_0`` / history / 游标全部保持原样，
    而 ``candidates`` 要按**当前**（没更新的）``step_vec`` 重算。混着放一半正常 batch，
    这样"提前返回"写成整个 kernel 返回的实现会在另一半上挂。
    """
    problem = _lbfgs_problem(26, BATCH, HISTORY_M, V_DIM)
    problem["step_vec"] = (
        torch.rand(BATCH, V_DIM, generator=torch.Generator().manual_seed(27)) - 0.5
    )
    status = torch.ones(BATCH, dtype=torch.int32)
    status[::2] = po.STATUS_BACKTRACK
    problem["line_search_status"] = status
    mask = status == po.STATUS_BACKTRACK

    got, _, path = _run_lbfgs(NPU, problem)
    assert path == "pypto"
    ref, _, _ = _run_lbfgs(CPU, problem)
    _assert_same(got, ref, "lbfgs/status5")

    assert torch.equal(got["step_vec"][mask], problem["step_vec"][mask]), (
        "跳过的 batch 改了 step_vec"
    )
    assert torch.equal(got["x_0"][mask], problem["x_0"][mask]), "跳过的 batch 改了 x_0"
    assert torch.equal(got["grad_0"][mask], problem["grad_0"][mask]), "跳过的 batch 改了 grad_0"
    assert torch.equal(got["history_head"][mask], problem["history_head"][mask])
    assert torch.equal(got["history_count"][mask], problem["history_count"][mask])
    assert not (got["candidates"] == -9.0).any(), "跳过的 batch 也要重写 candidates"
    assert not torch.equal(got["step_vec"][~mask], problem["step_vec"][~mask]), (
        "没跳过的 batch 应该更新了 step_vec"
    )


@pytest.mark.parametrize("head", [0, 1, 13, 26], ids=["head0", "head1", "head13", "head26"])
@requires_npu
def test_lbfgs_mpc_shape_full_history_regression(head: int) -> None:
    """回归：MPC 的真实形状（``batch = 1``、``history_m = 27``、``v_dim = 112``）、history 填满。

    这是**真实撞上过的静默错误**的最小化版本：``history_count == history_m`` 时第一轮要从
    ``newest`` 一路走到 ``newest - (M-1)``，只要 ``head`` 不等于 ``M-1``，环形下标就会跨过 0。
    早先的实现写成 ``physical = newest - offset`` 再用 ``if physical < 0:`` 兜回来，而
    ``pl.range`` 的循环下标在 SIMT 里是**无符号**的，减出来的"负数"回绕成巨大正数、
    ``< 0`` 永不成立 → 用越界下标读 history → 读到垃圾甚至 NaN。症状极有欺骗性：
    ``head == M - 1`` 的用例全对，MPC 跑到第 330 次调用才整条 ``step_vec`` 变 NaN。
    所以这条用例把 ``head`` 参数化到 4 个位置，``head0`` / ``head1`` / ``head13`` 都必须跨 0。
    """
    problem = _lbfgs_problem(29, 1, 27, 112)
    problem["history_head"] = torch.full((1,), head, dtype=torch.int32)
    problem["history_count"] = torch.full((1,), 27, dtype=torch.int32)
    got, launched, path = _run_lbfgs(NPU, problem)
    assert path == "pypto"
    assert launched == {"line_search": 0, "lbfgs_step": 1}
    assert not got["step_vec"].isnan().any(), "step_vec 出现 NaN（环形下标越界）"
    assert torch.isfinite(got["candidates"]).all(), "candidates 不是有限值"
    ref, _, _ = _run_lbfgs(CPU, problem)
    _assert_same(got, ref, f"lbfgs/mpc_shape/head{head}")


@requires_npu
def test_lbfgs_plan_shape_four_blocks() -> None:
    """规划负载的真实形状（``batch = 4``、``history_m = 26``、``v_dim = 112``）。

    这条盯的是**跨 block**：kernel 从"一个线程一个 batch"改成"一个 block 一个 batch、
    线程沿 ``v_dim`` 展开"之后，B=4 从"同一个 block 里的 4 个线程"变成"4 个 block"。
    ``_lbfgs_problem`` 让每个 batch 的 ``history_head`` 各不相同（``b % history_m``），
    所以 block 与 batch 的映射写错（例如漏了 grid-stride、或把 ``block_idx`` 当成线程号）
    会立刻串台。``v_dim = 112 = 3 × 32 + 16`` 同时覆盖"不是 THREADS 整数倍"的尾巴。
    """
    problem = _lbfgs_problem(31, 4, 26, 112)
    got, launched, path = _run_lbfgs(NPU, problem)
    assert path == "pypto"
    assert launched == {"line_search": 0, "lbfgs_step": 1}
    assert torch.isfinite(got["step_vec"]).all(), "step_vec 不是有限值"
    assert not (got["candidates"] == -9.0).any(), "candidates 有格子没被写到"
    ref, _, ref_path = _run_lbfgs(CPU, problem)
    assert ref_path == "torch"
    _assert_same(got, ref, "lbfgs/plan_shape_b4")


@pytest.mark.parametrize("v_dim", [7, 31, 32, 33, 257])
@requires_npu
def test_lbfgs_mixed_history_reductions(v_dim: int, monkeypatch) -> None:
    """同一 block 跨步处理不同有效历史长度，覆盖尾部、空历史、回绕和 GM 工作向量。"""
    from cannrobo.pypto import bspline_common as bc

    monkeypatch.setattr(bc, "blocks", lambda _: 2)
    problem = _lbfgs_problem(40, 6, 5, v_dim)
    problem["history_count"][:] = torch.tensor([0, 1, 2, 5, 4, 3])
    problem["line_search_status"][4] = 5
    got, launched, path = _run_lbfgs(NPU, problem)
    assert path == "pypto" and launched["lbfgs_step"] == 1
    ref, _, _ = _run_lbfgs(CPU, problem)
    _assert_same(got, ref, f"lbfgs/mixed_history/{v_dim}")


@requires_npu
def test_lbfgs_curvature_reduction_lane_order() -> None:
    """按 lane 原序累加时，2**24 后的 1 被舍掉，抵消后末项 1 决定曲率有效。"""
    problem = _lbfgs_problem(41, 1, 3, 32)
    problem["q"].fill_(1.0)
    problem["x_0"].zero_()
    problem["grad_q"].zero_()
    problem["grad_0"].zero_()
    problem["grad_0"][0, :4] = torch.tensor([-(2**24), -1, 2**24, -1])
    problem["history_count"].zero_()
    got, launched, path = _run_lbfgs(NPU, problem)
    assert path == "pypto" and launched["lbfgs_step"] == 1
    assert got["history_count"].item() == 1
    assert got["history_head"].item() == 1
    assert got["rho_buffer"][0, 0].item() == 1.0


@requires_npu
def test_lbfgs_result_independent_of_batch_packing() -> None:
    """同一条轨迹单独跑（B=1）和跟别人一起跑（B=4）必须**逐位**相同。

    一个 block 只读写自己那个 batch 的数据，归约也只在 block 内，所以每个 batch 的
    算术序列与 batch 大小无关——结果应当逐位一致，而不只是在容差内。这条是新划分的
    直接判据：``partial`` 暂存的分段（``b * 2 * THREADS``）要是算错，B=4 的 block
    之间就会互相踩归约中间值，而这种踩在容差比较下可能看起来"差不多对"。
    """
    batch, history_m, v_dim = 4, 26, 112
    problem = _lbfgs_problem(33, batch, history_m, v_dim)
    together, _, _ = _run_lbfgs(NPU, problem)

    # 按 batch 维切出单条。s/y 是 (M, B, D, 1)、rho 是 (M, B, 1, 1)，batch 在 dim 1。
    batch_dim_1 = ("rho_buffer", "y_buffer", "s_buffer")
    no_batch = ("candidate_scales", "optimization_step_max")
    for item in range(batch):
        single = {}
        for key, value in problem.items():
            if key in no_batch:
                single[key] = value.clone()
            elif key in batch_dim_1:
                single[key] = value[:, item : item + 1].clone()
            else:
                single[key] = value[item : item + 1].clone()
        alone, _, _ = _run_lbfgs(NPU, single)
        for key, value in alone.items():
            if key in no_batch:
                continue
            if key in batch_dim_1:
                expected = together[key][:, item : item + 1]
            else:
                expected = together[key][item : item + 1]
            assert torch.equal(value, expected), f"batch {item} 的 {key} 单独跑与一起跑不逐位相同"


@requires_npu
def test_compact_step_stays_on_torch() -> None:
    """``launch_lbfgs_compact_step`` 本次没做：npu 输入仍走 torch，不碰 PyPTO 启动计数。

    把"没做"钉在测试里。franka 默认走 two-loop，所以这条路径只是派发多，不影响正确性；
    原因见 :mod:`cannrobo.pypto.optimization_lbfgs` 的模块 docstring。
    """
    problem = _lbfgs_problem(28, 4, HISTORY_M, V_DIM)
    data = {key: value.clone().to(NPU) for key, value in problem.items()}
    identity = torch.eye(HISTORY_M).reshape(1, HISTORY_M, HISTORY_M).expand(4, -1, -1).contiguous()
    before = dict(po.STATS)
    to.launch_lbfgs_compact_step(
        data["step_vec"],
        data["candidates"],
        data["candidate_scales"],
        data["candidate_beta"],
        data["rho_buffer"],
        data["y_buffer"],
        data["s_buffer"],
        identity.to(NPU),
        torch.zeros(1, device=NPU),
        data["q"],
        data["grad_q"],
        data["x_0"],
        data["grad_0"],
        data["history_head"],
        data["history_count"],
        data["optimization_step_max"],
        0.01,
        4,
        HISTORY_M,
        V_DIM,
        0,
        True,
        data["curvature_update_valid"],
        True,
        data["line_search_status"],
    )
    torch.npu.synchronize()
    assert {key: po.STATS[key] - before[key] for key in before} == {
        "line_search": 0,
        "lbfgs_step": 0,
    }


def test_source_hashes_are_registered_and_fresh() -> None:
    """两个优化器 kernel 的源码哈希登记都是新鲜的（不挂硬件标记，任何机器都跑）。"""
    from cannrobo.pypto import optimization, optimization_lbfgs  # noqa: F401

    for name in ("line_search", "lbfgs_step"):
        assert name in pypto.REGISTRY, f"{name} 没有登记"
        pypto.assert_fresh(name)
