# SPDX-License-Identifier: Apache-2.0
"""LM 一步更新的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式：

- **golden 是纯 CPU torch**——就是 :func:`cannrobo.warp_ref.lm_step.lm_step` 本身在
  ``torch.device("cpu")`` 上跑（cpu 不是 npu，所以它走 ``linalg.cholesky`` +
  :func:`~cannrobo.warp_ref.lm_step._solve_triangular_unrolled` 那条路）。
  输入工厂自带固定 seed，两边用同一份输入。
- **阈值硬编码在本文件里**（:data:`RTOL` / :data:`ATOL`）。
- **真实规模**：``n = 2048``、``r = 13``、``d = 7``，就是 ``ik_batch_64x32`` 的形状
  （探针量过：每轮 16 次 LM，每次 2048 个 7 阶系统）。另外三组小规模：``n = 32``
  （``ik_seeds_32``）、``n = 8``（``ik_seeds_8``，**比一个 warp 还窄**）、``n = 100``
  （不是 32 的整数倍，盯住尾巴那个 block）。上一轮就是因为**只验了大规模**而让
  ``ik_seeds_8/32`` 退了 15%（§24.4），所以小规模必须一起验。

覆盖矩阵：

- 两种规模（2048 / 32）下 ``new_position`` 与 ``pred_reduction`` 都对 CPU golden。
- **确实走了 kernel**：比 ``STATS`` 启动计数，而不是只看结果对不对——结果对也可能是
  静默回退到 torch 路径（本仓库不允许静默回退，这条测试就是把它钉住）。
- ``d > MAX_DIM`` 时**不**走 kernel（启动计数不动），结果仍然正确。
- ``CANNROBO_PYPTO=0`` 时不走 kernel。
- **病态一点的问题**：``lambda_damping`` 小到 1e-4，条件数上去之后仍要在容差内。
- ``LevenbergMarquardtStep.__call__`` 这一层（上游协议）也走同一条路。
- 源码哈希那条**任何机器都跑**，不挂硬件标记。

没有 npu 时整组 skip —— 这是**硬件条件**，不是实现缺陷。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.pypto import lm_solve as pls
from cannrobo.warp_ref import lm_step as wl

#: 需要真实硬件的用例都挂这个标记（源码哈希那条不挂）。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO LM 求解测试",
)

NPU = "npu:0"
CPU = "cpu"

#: ``ik_batch_64x32`` 的真实规模（探针量过）。
N_BIG = 2048
#: ``ik_seeds_32`` 的规模——上一轮漏掉小规模吃过亏（§24.4），这里必须一起验。
N_SMALL = 32
#: ``ik_seeds_8`` 的规模，**比一个 warp 还窄**（``THREADS = 32``），所以有一批 lane
#: 的 ``start`` 直接 ``>= n``、一次循环都不进——这条专门盯住那个边界。
N_TINY = 8
#: 不是 32 的整数倍，盯住"最后一个 block 只有一部分 lane 有活"的尾巴。
N_RAGGED = 100
N_RESIDUALS = 13
ACTION_DIM = 7

#: 浮点输出的容差，**硬编码**。两边都是 fp32 的 7 阶 Cholesky，消元顺序相同但
#: CCE 无条件把 ``a*b+c`` 收成 fma、而 torch 侧没有，所以不可能逐位相同。
RTOL = 1.0e-4
ATOL = 1.0e-5


def _lm_problem(seed, n, n_residuals=N_RESIDUALS, dim=ACTION_DIM, damping=1.0):
    """造一组 LM 输入（CPU、fp32、固定 seed）。

    ``jacobian`` 取标准正态，于是 ``JᵀJ`` 的谱大致落在 Marchenko-Pastur 区间上
    （``r = 13``、``d = 7``，所以满秩、条件数适中）；``lambda_damping`` 在
    ``[damping, 2*damping)`` 上均匀取，保证 ``A = JᵀJ + λI`` 正定。
    """
    gen = torch.Generator().manual_seed(seed)
    return {
        "jacobian": torch.randn(n, n_residuals, dim, generator=gen),
        "jt_error": torch.randn(n, dim, generator=gen),
        "lambda_damping": damping * (1.0 + torch.rand(n, generator=gen)),
        "joint_position_in": torch.randn(n, dim, generator=gen),
    }


def _to(problem, device):
    return {k: v.to(device) for k, v in problem.items()}


def _assert_close(got, want, name):
    torch.testing.assert_close(got.cpu(), want, rtol=RTOL, atol=ATOL, msg=lambda m: f"{name}: {m}")


# ============================================================================
# 数值
# ============================================================================


@requires_npu
@pytest.mark.parametrize("n", [N_BIG, N_SMALL, N_TINY, N_RAGGED])
@pytest.mark.parametrize("damping", [1.0, 1.0e-4])
def test_matches_cpu_torch(n, damping):
    """npu 上的 kernel 与纯 CPU torch 的 ``lm_step`` 一致，两种规模 × 两种阻尼。"""
    problem = _lm_problem(seed=20261126 + n, n=n, damping=damping)
    want_pos, want_pred = wl.lm_step(**problem)

    before = pls.STATS["lm_solve"]
    got_pos, got_pred = wl.lm_step(**_to(problem, NPU))
    assert pls.STATS["lm_solve"] == before + 1, "没走 PyPTO kernel（静默回退了？）"

    _assert_close(got_pos, want_pos, "new_position")
    _assert_close(got_pred, want_pred, "pred_reduction")


@requires_npu
def test_solution_satisfies_normal_equations():
    """独立判据：``(JᵀJ + λI) δ = -JᵀR`` 的残差要小。

    和上一条不同——这条不拿 torch 当参照，而是直接验 ``δ`` 解的就是那个方程组，
    所以**两边同时写错**也能被抓到。
    """
    problem = _lm_problem(seed=7, n=N_SMALL)
    got_pos, _ = wl.lm_step(**_to(problem, NPU))
    delta = (got_pos.cpu() - problem["joint_position_in"]).unsqueeze(-1)

    jac = problem["jacobian"]
    a = jac.transpose(-1, -2) @ jac + problem["lambda_damping"].view(-1, 1, 1) * torch.eye(
        ACTION_DIM
    )
    residual = (a @ delta).squeeze(-1) + problem["jt_error"]
    scale = problem["jt_error"].abs().amax()
    assert residual.abs().amax() < RTOL * scale, f"法方程残差过大：{residual.abs().amax()}"


@requires_npu
def test_upstream_call_protocol_uses_kernel():
    """``LevenbergMarquardtStep.__call__``（上游协议那一层）也走同一条路。"""
    problem = _to(_lm_problem(seed=11, n=N_SMALL), NPU)
    want_pos, want_pred = wl.lm_step(**_lm_problem(seed=11, n=N_SMALL))

    class _State:
        batch_size = N_SMALL
        n_residuals = N_RESIDUALS
        action_dim = ACTION_DIM
        jacobian = problem["jacobian"]
        jTerror = problem["jt_error"]
        lambda_damping = problem["lambda_damping"]
        joint_position_in = problem["joint_position_in"]
        joint_position_out = torch.zeros_like(problem["joint_position_in"])
        pred_reduction = torch.zeros_like(problem["lambda_damping"])

    step = wl.LevenbergMarquardtStep(ACTION_DIM, N_RESIDUALS)
    before = pls.STATS["lm_solve"]
    pos, pred = step(_State())
    assert pls.STATS["lm_solve"] == before + 1, "上游协议那一层没走 PyPTO kernel"
    _assert_close(pos, want_pos, "joint_position_out")
    _assert_close(pred, want_pred, "pred_reduction")


# ============================================================================
# 不该走 kernel 的情形
# ============================================================================


@requires_npu
def test_big_dim_falls_back_to_torch():
    """``d > MAX_DIM`` 时不走 kernel，但结果仍然正确。"""
    dim = pls.MAX_DIM + 1
    problem = _lm_problem(seed=3, n=N_SMALL, n_residuals=dim + 4, dim=dim)
    want_pos, want_pred = wl.lm_step(**problem)

    before = pls.STATS["lm_solve"]
    got_pos, got_pred = wl.lm_step(**_to(problem, NPU))
    assert pls.STATS["lm_solve"] == before, f"d={dim} 不该走 kernel"
    _assert_close(got_pos, want_pos, "new_position")
    _assert_close(got_pred, want_pred, "pred_reduction")


@requires_npu
def test_env_switch_off(monkeypatch):
    """``CANNROBO_PYPTO=0`` 时不走 kernel。"""
    monkeypatch.setenv("CANNROBO_PYPTO", "0")
    problem = _to(_lm_problem(seed=5, n=N_SMALL), NPU)
    before = pls.STATS["lm_solve"]
    wl.lm_step(**problem)
    assert pls.STATS["lm_solve"] == before, "环境变量关掉之后还是走了 kernel"


@requires_npu
def test_module_switch_off(monkeypatch):
    """``USE_PYPTO = False`` 时不走 kernel。"""
    monkeypatch.setattr(wl, "USE_PYPTO", False)
    problem = _to(_lm_problem(seed=5, n=N_SMALL), NPU)
    before = pls.STATS["lm_solve"]
    wl.lm_step(**problem)
    assert pls.STATS["lm_solve"] == before, "模块开关关掉之后还是走了 kernel"


# ============================================================================
# 源码哈希（任何机器都跑）
# ============================================================================


def test_source_sha_registered():
    """``_build`` 的源码哈希与登记值一致——改了 kernel 必须同步改登记值。

    PyPTO 的构建缓存按函数名做 key，不同步就会静默复用上一次编译的二进制。
    """
    assert pypto.source_sha(pls._build) == pls.LM_SOLVE_SOURCE_SHA
