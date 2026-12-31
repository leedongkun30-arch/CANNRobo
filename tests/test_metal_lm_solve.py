# SPDX-License-Identifier: Apache-2.0
"""LM 一步更新的 Metal kernel：mps 上确实走了 Metal、与**纯 CPU** torch 一致。

照 `tests/test_pypto_lm_solve.py` 的范式（那是昇腾版的同一个 kernel）：

- **golden 是纯 CPU torch**——就是 :func:`cannrobo.warp_ref.lm_step.lm_step` 本身在
  ``torch.device("cpu")`` 上跑（cpu 不是 mps，所以它走 ``linalg.cholesky`` +
  内置 ``solve_triangular`` 那条路）。输入工厂自带固定 seed，两边用同一份输入。
- **阈值硬编码在本文件里**（:data:`RTOL` / :data:`ATOL`），与昇腾版同一组。
- **真实规模**：``n = 2048``、``r = 13``、``d = 7``，就是 ``ik_batch_64x32`` 的形状
  （探针量过：每轮 16 次 LM，每次 2048 个 7 阶系统）。另外三组小规模：``n = 32``
  （``ik_seeds_8`` / ``ik_seeds_32`` 都是这个）、``n = 8``、``n = 100``
  （不是 ``GROUP_SIZE`` 的整数倍，盯住最后一个 threadgroup 里越界的那些 lane）。
  昇腾那边就是因为**只验了大规模**而让 ``ik_seeds_8/32`` 退了 15%，所以小规模必须一起验。
- **维数边界**：``d = 1 / 2 / 8``。``d = 1`` 时生成的代码里一个减法都没有（空的
  ``sub`` 串），``d = MAX_DIM`` 是活标量最多的一档，两头都要验。

覆盖矩阵：

- 四种规模 × 两种阻尼下 ``new_position`` 与 ``pred_reduction`` 都对 CPU golden。
- **确实走了 kernel**：比 :data:`~cannrobo.metal.lm_solve.LAUNCH_COUNTS`，而不是
  只看结果对不对——结果对也可能是静默回退到 torch 路径（本仓库不允许静默回退）。
- **独立判据**：直接验 ``(JᵀJ + λI) δ = -JᵀR`` 的残差，不拿 torch 当参照。
- ``d > MAX_DIM`` 时**不**走 kernel，结果仍然正确。
- ``CANNROBO_METAL_LM=0`` 与 ``is_enabled`` 被关掉时都不走 kernel。
- 生成源码那两条**任何机器都跑**，不挂硬件标记。

没有 mps 时数值用例整组 skip —— 这是**硬件条件**，不是实现缺陷。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo.metal import lm_solve as mls
from cannrobo.warp_ref import lm_step as wl

#: 需要真实 mps 的用例都挂这个标记（生成源码那两条不挂）。
requires_mps = pytest.mark.skipif(
    not mls.is_available(),
    reason="硬件条件：需要 mps 设备与 torch.mps.compile_shader，跳过 Metal LM 求解测试",
)

MPS = "mps"
N_BIG = 2048
N_SMALL = 32
N_TINY = 8
#: 不是 ``GROUP_SIZE``（256）的整数倍，盯住最后一个 threadgroup 的越界 lane。
N_RAGGED = 100
N_RESIDUALS = 13
ACTION_DIM = 7

#: 浮点输出的容差，**硬编码**。两边都是 fp32 的 7 阶 Cholesky、消元顺序相同，但
#: golden 走 LAPACK、kernel 走 MSL，不可能逐位相同。实测最大相对差：良态
#: 1.6e-7~4.7e-7，``λ = 1e-4`` 那档 1.4e-5。
RTOL = 1.0e-4
ATOL = 1.0e-5


def _lm_problem(seed, n, n_residuals=N_RESIDUALS, dim=ACTION_DIM, damping=1.0):
    """造一组 LM 输入（CPU、fp32、固定 seed）。

    ``jacobian`` 取标准正态，于是 ``JᵀJ`` 满秩、条件数适中；``lambda_damping`` 在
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


@requires_mps
@pytest.mark.parametrize("n", [N_BIG, N_SMALL, N_TINY, N_RAGGED])
@pytest.mark.parametrize("damping", [1.0, 1.0e-4])
def test_matches_cpu_torch(n, damping):
    """mps 上的 kernel 与纯 CPU torch 的 ``lm_step`` 一致，四种规模 × 两种阻尼。"""
    problem = _lm_problem(seed=20261201 + n, n=n, damping=damping)
    want_pos, want_pred = wl.lm_step(**problem)

    before = mls.LAUNCH_COUNTS["lm_solve"]
    got_pos, got_pred = wl.lm_step(**_to(problem, MPS))
    torch.mps.synchronize()
    assert mls.LAUNCH_COUNTS["lm_solve"] == before + 1, "没走 Metal kernel（静默回退了？）"

    _assert_close(got_pos, want_pos, "new_position")
    _assert_close(got_pred, want_pred, "pred_reduction")


@requires_mps
@pytest.mark.parametrize("dim", [1, 2, mls.MAX_DIM])
def test_dim_boundaries(dim):
    """维数的两头：``d = 1``（生成的代码里没有减法项）与 ``d = MAX_DIM``（活标量最多）。"""
    problem = _lm_problem(seed=4 + dim, n=N_SMALL, n_residuals=dim + 4, dim=dim)
    want_pos, want_pred = wl.lm_step(**problem)

    before = mls.LAUNCH_COUNTS["lm_solve"]
    got_pos, got_pred = wl.lm_step(**_to(problem, MPS))
    torch.mps.synchronize()
    assert mls.LAUNCH_COUNTS["lm_solve"] == before + 1, f"d={dim} 没走 Metal kernel"
    _assert_close(got_pos, want_pos, "new_position")
    _assert_close(got_pred, want_pred, "pred_reduction")


@requires_mps
def test_solution_satisfies_normal_equations():
    """独立判据：``(JᵀJ + λI) δ = -JᵀR`` 的残差要小。

    和上一条不同——这条不拿 torch 当参照，而是直接验 ``δ`` 解的就是那个方程组，
    所以**两边同时写错**也能被抓到。
    """
    problem = _lm_problem(seed=7, n=N_SMALL)
    got_pos, _ = wl.lm_step(**_to(problem, MPS))
    torch.mps.synchronize()
    delta = (got_pos.cpu() - problem["joint_position_in"]).unsqueeze(-1)

    jac = problem["jacobian"]
    a = jac.transpose(-1, -2) @ jac + problem["lambda_damping"].view(-1, 1, 1) * torch.eye(
        ACTION_DIM
    )
    residual = (a @ delta).squeeze(-1) + problem["jt_error"]
    scale = problem["jt_error"].abs().amax()
    assert residual.abs().amax() < RTOL * scale, f"法方程残差过大：{residual.abs().amax()}"


@requires_mps
def test_upstream_call_protocol_uses_kernel():
    """``LevenbergMarquardtStep.__call__``（上游协议那一层）也走同一条路。"""
    problem = _to(_lm_problem(seed=11, n=N_SMALL), MPS)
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
    before = mls.LAUNCH_COUNTS["lm_solve"]
    pos, pred = step(_State())
    torch.mps.synchronize()
    assert mls.LAUNCH_COUNTS["lm_solve"] == before + 1, "上游协议那一层没走 Metal kernel"
    _assert_close(pos, want_pos, "joint_position_out")
    _assert_close(pred, want_pred, "pred_reduction")


# ============================================================================
# 不该走 kernel 的情形
# ============================================================================


@requires_mps
def test_big_dim_falls_back_to_torch():
    """``d > MAX_DIM`` 时不走 kernel，但结果仍然正确。"""
    dim = mls.MAX_DIM + 1
    problem = _lm_problem(seed=3, n=N_SMALL, n_residuals=dim + 4, dim=dim)
    want_pos, want_pred = wl.lm_step(**problem)

    before = mls.LAUNCH_COUNTS["lm_solve"]
    got_pos, got_pred = wl.lm_step(**_to(problem, MPS))
    torch.mps.synchronize()
    assert mls.LAUNCH_COUNTS["lm_solve"] == before, f"d={dim} 不该走 kernel"
    _assert_close(got_pos, want_pos, "new_position")
    _assert_close(got_pred, want_pred, "pred_reduction")


@requires_mps
def test_env_switch_off(monkeypatch):
    """``CANNROBO_METAL_LM=0`` 时不走 kernel，结果仍然正确。"""
    monkeypatch.setenv("CANNROBO_METAL_LM", "0")
    problem = _lm_problem(seed=5, n=N_SMALL)
    want_pos, _ = wl.lm_step(**problem)
    before = mls.LAUNCH_COUNTS["lm_solve"]
    got_pos, _ = wl.lm_step(**_to(problem, MPS))
    torch.mps.synchronize()
    assert mls.LAUNCH_COUNTS["lm_solve"] == before, "环境变量关掉之后还是走了 kernel"
    _assert_close(got_pos, want_pos, "new_position")


@requires_mps
def test_module_switch_off(monkeypatch):
    """``is_enabled`` 被关掉时不走 kernel。"""
    monkeypatch.setattr(mls, "is_enabled", lambda: False)
    problem = _to(_lm_problem(seed=5, n=N_SMALL), MPS)
    before = mls.LAUNCH_COUNTS["lm_solve"]
    wl.lm_step(**problem)
    torch.mps.synchronize()
    assert mls.LAUNCH_COUNTS["lm_solve"] == before, "模块开关关掉之后还是走了 kernel"


@requires_mps
def test_bad_shape_raises_instead_of_falling_back():
    """形状不对时直接抛错，不静默回退（本仓库不允许静默回退）。"""
    problem = _to(_lm_problem(seed=9, n=N_SMALL), MPS)
    a = problem["jacobian"].transpose(-1, -2) @ problem["jacobian"]
    out_pos = torch.empty_like(problem["joint_position_in"])
    out_pred = torch.empty(N_SMALL, device=MPS)
    with pytest.raises(ValueError, match="jt_error"):
        mls.lm_solve_metal(
            a,
            problem["jt_error"][:-1],
            problem["lambda_damping"],
            problem["joint_position_in"],
            out_pos,
            out_pred,
        )
    with pytest.raises(ValueError, match="dim <="):
        big = mls.MAX_DIM + 1
        mls.lm_solve_metal(
            torch.zeros(2, big, big, device=MPS),
            torch.zeros(2, big, device=MPS),
            torch.zeros(2, device=MPS),
            torch.zeros(2, big, device=MPS),
            torch.zeros(2, big, device=MPS),
            torch.zeros(2, device=MPS),
        )


# ============================================================================
# 生成的源码（任何机器都跑）
# ============================================================================


@pytest.mark.parametrize("dim", [1, 2, 7, mls.MAX_DIM])
def test_generated_source_is_straight_line(dim):
    """生成的 MSL 必须是**全展开的直线代码**：一个循环都没有。

    这是本 kernel 快的全部原因——写成 ``for`` 加 ``float L[d*d]`` 也能编过，但运行期
    下标会把数组赶出寄存器（Metal 的 ``thread`` 地址空间只在静态下标时才留在寄存器里）。
    所以"没有循环"是实现约束，不是风格偏好，钉死它。
    """
    source = mls._msl_source(dim)
    assert "for (" not in source and "while (" not in source, "生成的 MSL 里不该有循环"
    assert "#pragma METAL fp math_mode(safe)" in source, "必须关掉快速数学"
    assert "fma(" not in source, "golden 是不收缩的 LAPACK，这里不该写 fma"
    # d(d+1)/2 个因子 + d 个 y + d 个 x
    assert source.count("const float ") == dim * (dim + 1) // 2 + 2 * dim + 1


def test_generated_source_matches_cholesky_by_hand():
    """``dim = 2`` 的生成结果逐行写死，改了生成器必须有人重新看一眼这几行。"""
    # 注意过滤条件：形参里的 ``device const float* a`` 是 ``const float*``（没有空格），
    # 所以按 "const float " 开头筛，才只拿到生成的那几条声明。
    body = [
        line.strip()
        for line in mls._msl_source(2).splitlines()
        if line.strip().startswith("const float ")
    ]
    assert body == [
        "const float d0 = sqrt(A[0]);",
        "const float l1_0 = (A[2]) / d0;",
        "const float d1 = sqrt(A[3] - l1_0 * l1_0);",
        "const float y0 = (-g[0]) / d0;",
        "const float y1 = (-g[1] - l1_0 * y0) / d1;",
        "const float x1 = (y1) / d1;",
        "const float x0 = (y0 - l1_0 * x1) / d0;",
        "const float lam = lambda_damping[row];",
    ]
