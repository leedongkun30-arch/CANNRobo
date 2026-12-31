# SPDX-License-Identifier: Apache-2.0
"""种子拟合 IRLS 带状 Cholesky 的 PyPTO-Pro kernel 专项测试。

参考值是**纯 CPU torch**（同一个 ``backends/torch_ref.trajectory_seed_fitter`` 跑在
``torch.device("cpu")`` 上），阈值硬编码在本文件里。规模取 golden 里 franka 的真实形状：
4 个种子、81 个时间步、7 个关节、16 个控制点（15 个自由控制点）、带宽 6。

IRLS 是迭代的，所以 :func:`test_solve_irls_rounds_match_cpu` 把"解一次 → 用解当下一轮的
current_knots"连做 12 轮：带状消元在带宽维是串行的，``column - 5`` 这类下标在 SIMT 的
**无符号 index** 上会回绕，而回绕只影响"跨过 0 的那几列"，单轮小样本很容易全绿。

没有 npu 时整组 skip（硬件条件）；源码哈希那条不挂硬件标记。
"""

from __future__ import annotations

import pytest
import torch

#: 容差：法方程条件数在 20 以内、解的量级 1，留一个数量级余量。
ATOL = 1e-5
RTOL = 1e-4

SEEDS = 4
STEPS = 81
DOF = 7
KNOTS = 16
FREE_KNOTS = KNOTS - 1
INTERPOLATION_STEPS = 4
ROUNDS = 12

#: 没装 torch_npu 的机器上 ``torch.device("npu:0")`` 在导入期就抛，所以设备一律用字符串。
NPU = "npu:0"


def _npu_available() -> bool:
    from cannrobo import pypto

    return pypto.is_available()


requires_npu = pytest.mark.skipif(
    not _npu_available(),
    reason="硬件条件：需要 Ascend NPU（torch_npu 可用）且能导入 pypto_pro",
)


def _basis(generator: torch.Generator) -> tuple[torch.Tensor, ...]:
    """每个时间步在 ``[span-6, span)`` 的自由控制点上非零的基函数（位置/速度/加速度/加加速度）。

    用"带状、非负、按行归一"的真实形状而不是全随机：法方程必须正定，否则
    ``sqrt(max(v, 1e-20))`` 的兜底分支会吃掉所有用例。
    """
    position = torch.zeros(STEPS, FREE_KNOTS)
    for step in range(STEPS):
        span = step // INTERPOLATION_STEPS
        low = max(0, span - 6)
        for knot in range(low, min(FREE_KNOTS, span)):
            position[step, knot] = 1.0 + float(torch.rand(1, generator=generator))
        row = position[step]
        total = float(row.sum())
        if total > 0:
            position[step] = row / total
    scale = 1.0 / (INTERPOLATION_STEPS * 0.01)
    velocity = position * scale
    acceleration = position * (scale**2) * 0.5
    jerk = position * (scale**3) * 0.25
    return position, velocity, acceleration, jerk


def _inputs(device: str, seed: int = 20261115) -> dict:
    """造一套真实规模的 IRLS 输入（固定 seed）。"""
    generator = torch.Generator().manual_seed(seed)
    position, velocity, acceleration, jerk = _basis(generator)
    # 路径项法方程：基函数的 Gram 矩阵，天然对称正定且只有带内非零。
    path_normal = position.transpose(0, 1) @ position
    data = {
        "position_residual": 0.1 * torch.randn(SEEDS, STEPS, DOF, generator=generator),
        "boundary_velocity": 0.2 * torch.randn(SEEDS, STEPS, DOF, generator=generator),
        "boundary_acceleration": 0.2 * torch.randn(SEEDS, STEPS, DOF, generator=generator),
        "boundary_jerk": 0.2 * torch.randn(SEEDS, STEPS, DOF, generator=generator),
        "current_velocity": 0.9 * torch.randn(SEEDS, STEPS, DOF, generator=generator),
        "current_acceleration": 1.5 * torch.randn(SEEDS, STEPS, DOF, generator=generator),
        "current_knots": 0.5 * torch.randn(SEEDS, KNOTS, DOF, generator=generator),
        "goal_position": torch.randn(SEEDS, DOF, generator=generator),
        "max_velocity": torch.full((DOF,), 1.5),
        "max_acceleration": torch.full((DOF,), 3.0),
        "max_jerk": torch.full((DOF,), 20.0),
        "basis_position": position,
        "basis_velocity": velocity,
        "basis_acceleration": acceleration,
        "basis_jerk": jerk,
        "path_normal": path_normal,
        "derivative_scale": torch.tensor([2.4e8, 2.42e8, 2.35e8, 2.36e8]),
        "candidate_knots": torch.zeros(SEEDS, KNOTS, DOF),
    }
    moved = {k: v.to(device).contiguous() for k, v in data.items()}
    return moved


def _solve(data: dict) -> None:
    """调用公共入口 ``launch_solve_irls_kernel``（标量与 golden 里那次调用一致）。"""
    from cannrobo.backends.torch_ref import trajectory_seed_fitter as fitter

    fitter.launch_solve_irls_kernel(
        data["position_residual"],
        data["boundary_velocity"],
        data["boundary_acceleration"],
        data["boundary_jerk"],
        data["current_velocity"],
        data["current_acceleration"],
        data["current_knots"],
        data["goal_position"],
        data["max_velocity"],
        data["max_acceleration"],
        data["max_jerk"],
        data["basis_position"],
        data["basis_velocity"],
        data["basis_acceleration"],
        data["basis_jerk"],
        data["path_normal"],
        data["derivative_scale"],
        INTERPOLATION_STEPS,
        1e-06,
        0.05,
        1.9175891876220703,
        1e-06,
        data["candidate_knots"],
    )


def _worst(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """最大 ``误差 / (atol + rtol*|参考|)``；NaN 位置不一致返回 inf。"""
    a = actual.detach().to("cpu", torch.float32)
    e = expected.detach().to("cpu", torch.float32)
    if bool((torch.isnan(a) != torch.isnan(e)).any()):
        return float("inf")
    a = torch.nan_to_num(a, nan=0.0)
    e = torch.nan_to_num(e, nan=0.0)
    return float(((a - e).abs() / (ATOL + RTOL * e.abs())).max())


def test_source_hash_is_registered_and_fresh() -> None:
    """源码哈希登记过且与实际一致（构建缓存按 kernel 名做 key）。"""
    from cannrobo import pypto
    from cannrobo.pypto import seed_fitter_irls  # noqa: F401

    assert "seed_fitter_irls" in pypto.REGISTRY
    pypto.assert_fresh("seed_fitter_irls")


@requires_npu
def test_solve_irls_rounds_match_cpu() -> None:
    """12 轮"解完当下一轮的 current_knots"后仍与纯 CPU torch 一致。"""
    from cannrobo.backends.torch_ref import trajectory_seed_fitter as fitter
    from cannrobo.pypto import timeopt as pypto_timeopt

    fitter.USE_PYPTO = False
    reference = _inputs("cpu")
    fitter.USE_PYPTO = True
    actual = _inputs(NPU)
    before = pypto_timeopt.STATS["seed_fitter_irls"]
    worst = 0.0
    for round_index in range(1, ROUNDS + 1):
        fitter.USE_PYPTO = False
        _solve(reference)
        reference["current_knots"] = reference["candidate_knots"].clone()
        fitter.USE_PYPTO = True
        _solve(actual)
        actual["current_knots"] = actual["candidate_knots"].clone()
        ratio = _worst(actual["candidate_knots"], reference["candidate_knots"])
        worst = max(worst, ratio)
        assert ratio <= 1.0, f"第 {round_index} 轮超出容差：最大 误差/容差 = {ratio:.3f}"
    print(f"12 轮后 candidate_knots 的最大 误差/容差：{worst:.4f}")
    assert pypto_timeopt.STATS["seed_fitter_irls"] == before + ROUNDS, "启动次数不对"
    assert fitter.LAST_PATH == "pypto"


@requires_npu
def test_solve_irls_torch_on_npu_reference() -> None:
    """同一个 ``torch_ref`` 跑在 npu 上的误差（对照行，用来分离 npu fp32 本身的误差）。"""
    from cannrobo.backends.torch_ref import trajectory_seed_fitter as fitter

    fitter.USE_PYPTO = False
    reference = _inputs("cpu")
    _solve(reference)
    fallback = _inputs(NPU)
    _solve(fallback)
    fitter.USE_PYPTO = True
    print(
        "torch@npu（USE_PYPTO=False）的最大 误差/容差："
        f"{_worst(fallback['candidate_knots'], reference['candidate_knots']):.4f}"
    )


@requires_npu
def test_solve_irls_dispatch_can_be_disabled() -> None:
    """``USE_PYPTO = False`` 时 npu 上一次 PyPTO 都不启动。"""
    from cannrobo.backends.torch_ref import trajectory_seed_fitter as fitter
    from cannrobo.pypto import timeopt as pypto_timeopt

    before = pypto_timeopt.STATS["seed_fitter_irls"]
    fitter.USE_PYPTO = False
    try:
        _solve(_inputs(NPU))
    finally:
        fitter.USE_PYPTO = True
    assert pypto_timeopt.STATS["seed_fitter_irls"] == before
    assert fitter.LAST_PATH == "torch"


@requires_npu
def test_solve_irls_rejects_mismatched_basis() -> None:
    """``basis`` 的列数与自由控制点数不符时直接抛错。"""
    from cannrobo.pypto import seed_fitter_irls

    data = _inputs(NPU)
    with pytest.raises(RuntimeError, match="自由控制点"):
        seed_fitter_irls.launch(
            data["position_residual"],
            data["boundary_velocity"],
            data["boundary_acceleration"],
            data["boundary_jerk"],
            data["current_velocity"],
            data["current_acceleration"],
            data["current_knots"],
            data["goal_position"],
            data["max_velocity"],
            data["max_acceleration"],
            data["max_jerk"],
            data["basis_position"][:, :-1].contiguous(),
            data["basis_velocity"][:, :-1].contiguous(),
            data["basis_acceleration"][:, :-1].contiguous(),
            data["basis_jerk"][:, :-1].contiguous(),
            data["path_normal"],
            data["derivative_scale"],
            INTERPOLATION_STEPS,
            1e-06,
            0.05,
            1.9175891876220703,
            1e-06,
            data["candidate_knots"],
        )
