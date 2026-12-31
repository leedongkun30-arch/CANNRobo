# SPDX-License-Identifier: Apache-2.0
"""B 样条四个 PyPTO-Pro 入口：npu 上确实走了 PyPTO、与**纯 CPU** torch 参考一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式（源自 pypto-gym 的 ``engram_gate``）：

- **golden 是纯 CPU torch**——就是 ``backends/torch_ref/trajectory.py`` 的实现，在
  ``torch.device("cpu")`` 上跑、不 import ``torch_npu``、不碰任何 npu 代码路径。
  输入工厂 :func:`_problem` 自带固定 seed，参考值和被测值用同一份输入。
- **阈值硬编码在本文件里**（:data:`TOL`），不从环境变量或 fixture 取，也不按失败情况放宽。
  各阶导数的绝对容差按 ``dt`` 的幂放大，理由见 :data:`TOL` 的注释。
- **每个用例都跑真实规模**：``batch = 32``、``padded_horizon = 81``、``dof = 7``、
  ``n_knots = 16``，比 golden 里 franka 的真实形状（batch 1~4）大一档；single_dt 另外用
  ``max_out_tsteps = 1000``（和 franka 一致）。PyPTO 的几类静默错误是"小样本过、大样本挂"，
  所以主张"对齐"必须以真实规模为据。

覆盖矩阵：

- 阶数 3 / 4 / 5 × 隐式终点 / 复制终点，四个入口各一组。
- **反向与 autograd 穿过前向一致**：对同一份输入，用 CPU 上 ``_bspline.evaluate_trajectory``
  的 autograd 求 ``J^T g``，和 npu 反向 kernel 比。需要先把上游反向**不累加**的那些
  时间步的梯度清零，见 :func:`_mask_backward_grads` 的注释——这是上游的既有行为，
  不是本实现的近似。
- dt 下限（``traj_dt < 1e-6`` 时 ``knot_dt`` 取 ``1e-6 * steps``）。
- ``padded_horizon`` 刚好只够一个插值步（``steps == 1``）的边界形状。
- single_dt 的逐条轨迹 horizon（含被 ``max_out_tsteps - 1`` 钳住的那条）。
- time_scaled_dt 的 dt 上下限钳位开 / 关。
- 启动计数：每个入口每次调用**恰好 1 次** kernel 启动。
- 分派开关：``USE_PYPTO = False`` 时 npu 输入回 torch 路径、一次 kernel 都不启动。
- 输入不合法（不在 npu / 阶数不支持）直接抛错，不静默回退。

没有 npu 时整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的 ``pypto_pro``），
不是实现缺陷。运行方式见 ``docs/pypto-notes.md``。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.backends.torch_ref import trajectory as tt
from cannrobo.pypto import bspline_common as bc

#: 需要真实硬件的用例都挂这个标记。**不是**模块级 ``pytestmark``：源码哈希那条用例在
#: 任何机器上都要跑（它不碰设备），这样 Mac 上的日常回归也能拦住陈旧的哈希登记。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO B 样条测试",
)

#: 设备用**字符串**而不是 ``torch.device``：没装 torch_npu 的机器上 ``torch.device("npu:0")``
#: 在**导入期**就抛，整个模块连 collect 都过不去（本该 skip 的变成 error）。
NPU = "npu:0"
CPU = "cpu"

#: 真实规模：比 golden 里 franka 的 batch 1~4 大一档，形状其余部分与 franka 一致。
BATCH = 32
PADDED_HORIZON = 81
DOF = 7
N_KNOTS = 16
#: single_dt 的输出时间步上限，与 franka 一致。
MAX_OUT_TSTEPS = 1000
#: 插值 dt，与 franka 的 ``traj_dt`` 同量级。
DT = 0.025

DEGREES = (3, 4, 5)

#: 判据常数，**硬编码**：``|Δ| <= TOLERANCE * max(1, max|ref|)``。
#:
#: 为什么以**整个张量的量级**为基准而不是逐元素的相对误差：节点 × 基函数的点积链在
#: 一 / 二 / 三阶导数上是一 / 二 / 三阶差分（``-w0 + 3w1 - 3w2 + w3`` 这种形式），大项抵消
#: 之后**单个元素可以接近 0，而它的绝对误差仍然是"链里最大项"的几个 ulp**。所以逐元素
#: 的 ``rtol`` 在这些元素上是没有意义的判据——它会要求 fp32 做到它本来做不到的事。
#:
#: 实测（batch 32 / 7 dof / 16 控制点、阶数 3/4/5 × 两种终点模式 × 四个入口，共 30 组，
#: 与**纯 CPU** torch 参考比）的 ``max|Δ| / max|ref|``：position 1.4e-06、velocity 4.1e-06、
#: acceleration 1.1e-07、jerk 1.8e-06、scaled_dt 1.1e-06、grad 1.0e-06、out_dt 0（逐位相等）。
#: fp32 的 eps 是 1.2e-07，所以最差的 velocity 约等于 34 个 ulp——对三阶差分的条件数来说
#: 正常。这里取 **5e-05**（约 12 倍余量，也足够吸收换一组随机 seed 的尾部）。
#:
#: 这个判据仍然拦得住实现错误：实现级的错误（读错 history 槽位、少一轮循环、
#: 边界覆盖写错）量级在 1e-2~1e0，和 5e-05 差三到五个数量级。**逐位对齐**的判据由
#: ``tests/test_parity.py`` 对 H200 golden 负责（实测前向与 single_dt 对 golden 逐位相等）。
TOLERANCE = 5.0e-5

#: ``out_dt`` 只是把输入的 dt 原样搬过去，要求**精确相等**，不给容差。
EXACT_OUTPUTS = ("dt",)


def _problem(seed, batch, dof, n_knots, implicit, dt=DT):
    """随机控制点 + 起止状态 + 下标表，量级与 franka 的真实数据同阶。

    起止状态各有 4 行（上游允许多条轨迹共用同一组边界状态，``start_idx`` / ``goal_idx``
    指行号），所以顺带覆盖"下标不是 0"这条。
    """
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape, scale):
        return (torch.rand(*shape, generator=gen) - 0.5) * 2.0 * scale

    rows = 4
    return {
        "knots": rand(batch, n_knots, dof, scale=1.5),
        "start": (
            rand(rows, dof, scale=1.5),
            rand(rows, dof, scale=1.0),
            rand(rows, dof, scale=5.0),
            rand(rows, dof, scale=50.0),
        ),
        "goal": (
            rand(rows, dof, scale=1.5),
            rand(rows, dof, scale=1.0),
            rand(rows, dof, scale=5.0),
            rand(rows, dof, scale=50.0),
        ),
        "start_idx": (torch.arange(batch, dtype=torch.int32) % rows),
        "goal_idx": ((torch.arange(batch, dtype=torch.int32) + 1) % rows),
        "traj_dt": torch.full((rows,), dt),
        "implicit": torch.full((rows,), 1 if implicit else 0, dtype=torch.uint8),
    }


def _to(value, device):
    """把 :func:`_problem` 的结果整体搬到某个设备（tuple 递归）。"""
    if isinstance(value, dict):
        return {key: _to(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_to(item, device) for item in value)
    return value.to(device)


def _outputs(batch, tsteps, dof, device):
    """四个状态输出 + ``out_dt``，预填非零陈旧值（确认每个格子都被写到）。"""
    return {
        "position": torch.full((batch, tsteps, dof), -7.0, device=device),
        "velocity": torch.full((batch, tsteps, dof), -7.0, device=device),
        "acceleration": torch.full((batch, tsteps, dof), -7.0, device=device),
        "jerk": torch.full((batch, tsteps, dof), -7.0, device=device),
        "dt": torch.full((batch,), -7.0, device=device),
    }


def _assert_same(got, ref, name):
    """逐个输出按 :data:`TOLERANCE` × 张量量级比对；``out_dt`` 要求精确相等。

    先要求**非有限元素的位置完全一致**，再只在有限元素上比数值。退化配置
    （``padded_horizon - 1 < n_knots + S`` 时每段步数为 0 → ``knot_dt == 0`` → 除零）下
    ``torch_ref`` 与 kernel 都给 inf/NaN，这是上游语义；"位置一致"才是这种情形下的判据，
    拿 NaN 去算容差只会把 atol 本身变成 NaN。
    """
    for key, value in got.items():
        if key in EXACT_OUTPUTS:
            assert torch.equal(value, ref[key]), f"{name}.{key} 不精确相等"
            continue
        finite = torch.isfinite(ref[key])
        assert torch.equal(finite, torch.isfinite(value)), (
            f"{name}.{key} 的非有限元素位置与参考不一致"
        )
        if not finite.any():
            continue
        scale = max(float(ref[key][finite].abs().amax()), 1.0)
        torch.testing.assert_close(
            value[finite],
            ref[key][finite],
            rtol=0.0,
            atol=TOLERANCE * scale,
            msg=lambda text, k=key, s=scale: (
                f"{name}.{k}（张量量级 {s:.3e}，允许 {TOLERANCE * s:.3e}）: {text}"
            ),
        )


def _run_forward(device, problem, degree, batch, tsteps, dof, n_knots, use_pypto=True):
    """在 ``device`` 上跑一次前向，返回 cpu 上的输出、启动数与路径。"""
    data = _to(problem, device)
    out = _outputs(batch, tsteps, dof, device)
    before = dict(bc.STATS)
    old = tt.USE_PYPTO
    tt.USE_PYPTO = use_pypto
    try:
        tt.launch_bspline_interpolation_forward_kernel(
            out["position"],
            out["velocity"],
            out["acceleration"],
            out["jerk"],
            out["dt"],
            data["knots"],
            *data["start"],
            *data["goal"],
            data["start_idx"],
            data["goal_idx"],
            data["traj_dt"],
            data["implicit"],
            batch,
            tsteps,
            dof,
            n_knots,
            degree,
        )
        path = tt.LAST_PATH
    finally:
        tt.USE_PYPTO = old
    if device == NPU:
        torch.npu.synchronize()
    launched = {key: bc.STATS[key] - before[key] for key in before}
    return {key: value.cpu() for key, value in out.items()}, launched, path


def _run_single_dt(device, problem, degree, batch, tsteps, dof, n_knots, horizons):
    """在 ``device`` 上跑一次统一 dt 插值。"""
    data = _to(problem, device)
    out = _outputs(batch, tsteps, dof, device)
    before = dict(bc.STATS)
    tt.launch_bspline_interpolation_single_dt_kernel(
        out["position"],
        out["velocity"],
        out["acceleration"],
        out["jerk"],
        out["dt"],
        data["knots"],
        torch.zeros(1, device=device),  # knot_dt，上游未使用
        *data["start"],
        *data["goal"],
        data["start_idx"],
        data["goal_idx"],
        data["traj_dt"][:1],
        data["implicit"],
        horizons.to(device),
        batch,
        tsteps,
        dof,
        n_knots,
        degree,
    )
    if device == NPU:
        torch.npu.synchronize()
    launched = {key: bc.STATS[key] - before[key] for key in before}
    return {key: value.cpu() for key, value in out.items()}, launched, tt.LAST_PATH


def _run_time_scaled(device, problem, degree, batch, tsteps, dof, n_knots, limits):
    """在 ``device`` 上跑一次时间缩放 dt。``limits`` 是 ``(epsilon, min_dt, max_dt)``。"""
    data = _to(problem, device)
    out = torch.full((batch, tsteps), -7.0, device=device)
    before = dict(bc.STATS)
    tt.launch_bspline_time_scaled_dt_kernel(
        out,
        data["knots"],
        *data["start"],
        *data["goal"],
        data["start_idx"],
        data["goal_idx"],
        data["traj_dt"],
        data["implicit"],
        torch.full((dof,), 2.0, device=device),
        torch.full((dof,), 10.0, device=device),
        torch.full((dof,), 500.0, device=device),
        *limits,
        batch,
        tsteps,
        dof,
        n_knots,
        degree,
    )
    if device == NPU:
        torch.npu.synchronize()
    launched = {key: bc.STATS[key] - before[key] for key in before}
    return {"scaled_dt": out.cpu()}, launched, tt.LAST_PATH


def _grad_inputs(seed, batch, tsteps, dof):
    """反向的四阶梯度输入，量级按 ``dt`` 的幂反向缩小（真实梯度就是这个形状）。"""
    gen = torch.Generator().manual_seed(seed)

    def rand(scale):
        return (torch.rand(batch, tsteps, dof, generator=gen) - 0.5) * 2.0 * scale

    return rand(1.0), rand(0.1), rand(0.01), rand(0.001)


def _run_backward(device, problem, grads, degree, batch, tsteps, dof, n_knots):
    """在 ``device`` 上跑一次反向。"""
    data = _to(problem, device)
    out = torch.full((batch, n_knots, dof), -7.0, device=device)
    before = dict(bc.STATS)
    tt.launch_bspline_interpolation_backward_kernel(
        out,
        *[g.to(device) for g in grads],
        data["traj_dt"],
        data["goal_idx"],
        data["implicit"],
        batch,
        tsteps,
        dof,
        n_knots,
        degree,
        False,
    )
    if device == NPU:
        torch.npu.synchronize()
    launched = {key: bc.STATS[key] - before[key] for key in before}
    return {"grad": out.cpu()}, launched, tt.LAST_PATH


# ============================================================================
# 前向
# ============================================================================


@pytest.mark.parametrize("implicit", [True, False], ids=["implicit_goal", "replicate_goal"])
@pytest.mark.parametrize("degree", DEGREES)
@requires_npu
def test_forward_matches_cpu(degree: int, implicit: bool) -> None:
    """前向：npu 输入走 PyPTO，四个状态输出与 ``out_dt`` 都与纯 CPU torch 参考一致。

    顺带检查启动数就是设计里的 1 次，以及每个格子都被写到（预填的 -7 不许留下）。
    """
    problem = _problem(11, BATCH, DOF, N_KNOTS, implicit)
    got, launched, path = _run_forward(
        NPU, problem, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS
    )
    assert path == "pypto"
    assert launched == {"bspline_eval": 1, "bspline_time_scaled_dt": 0, "bspline_backward": 0}
    ref, _, ref_path = _run_forward(
        CPU, problem, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS
    )
    assert ref_path == "torch", "cpu 输入绝不能走 PyPTO"
    for key, value in got.items():
        assert not (value == -7.0).all(), f"{key} 整块没被写到"
    _assert_same(got, ref, f"forward/d{degree}/implicit={implicit}")


@requires_npu
def test_forward_dt_floor_matches_cpu() -> None:
    """``traj_dt`` 低于 ``1e-6`` 时 ``knot_dt`` 取下限，与 CPU 参考一致。

    这条单独验是因为下限只在 kernel 内部生效（``out_dt`` 写的是**未钳位**的 dt），
    错写成"钳位后的 dt"会让 ``out_dt`` 对不上而四个状态输出照样对。
    """
    problem = _problem(12, BATCH, DOF, N_KNOTS, True, dt=1.0e-9)
    got, _, path = _run_forward(NPU, problem, 3, BATCH, PADDED_HORIZON, DOF, N_KNOTS)
    assert path == "pypto"
    ref, _, _ = _run_forward(CPU, problem, 3, BATCH, PADDED_HORIZON, DOF, N_KNOTS)
    assert torch.allclose(got["dt"], torch.full_like(got["dt"], 1.0e-9)), "out_dt 应是未钳位的 dt"
    _assert_same(got, ref, "forward/dt_floor")


@pytest.mark.parametrize("degree", DEGREES)
@requires_npu
def test_forward_minimum_steps_matches_cpu(degree: int) -> None:
    """``padded_horizon`` 刚好只够每个（含虚拟）节点一个插值步（``steps == 1``）。

    这是形状的下边界：``knot_idx`` 直接等于 ``h``、``t_mod`` 恒为 0，边界覆盖的
    ``loop_size`` 取到两端极值。
    """
    tsteps = N_KNOTS + degree + 1 + 1
    problem = _problem(13, BATCH, DOF, N_KNOTS, True)
    got, _, path = _run_forward(NPU, problem, degree, BATCH, tsteps, DOF, N_KNOTS)
    assert path == "pypto"
    ref, _, _ = _run_forward(CPU, problem, degree, BATCH, tsteps, DOF, N_KNOTS)
    _assert_same(got, ref, f"forward/min_steps/d{degree}")


@requires_npu
def test_forward_disabled_falls_back_to_torch() -> None:
    """``USE_PYPTO = False`` 时 npu 输入走 torch 路径，一次 kernel 都不启动（A/B 对照用）。"""
    problem = _problem(14, BATCH, DOF, N_KNOTS, True)
    _, launched, path = _run_forward(
        NPU, problem, 3, BATCH, PADDED_HORIZON, DOF, N_KNOTS, use_pypto=False
    )
    assert path == "torch"
    assert all(value == 0 for value in launched.values()), launched


# ============================================================================
# 统一 dt
# ============================================================================


@pytest.mark.parametrize("implicit", [True, False], ids=["implicit_goal", "replicate_goal"])
@pytest.mark.parametrize("degree", DEGREES)
@requires_npu
def test_single_dt_matches_cpu(degree: int, implicit: bool) -> None:
    """统一 dt：逐条轨迹 horizon 不同（含一条超过 ``max_out_tsteps - 1`` 被钳住的）。

    ``max_out_tsteps`` 远大于各条轨迹的 horizon，所以大多数时间步都落在"超出最后一段"
    的分支里（``t_mod`` 钳到 1、停在终点）——这正是上游"不提前退出"的语义。

    最短的那条取 23 而不是 franka 的 21：阶数 5 时 ``n_knots + S = 22``，horizon 21 会让
    每段步数变成 0、``knot_dt == 0``、整条轨迹除零成 inf/NaN（上游语义，``torch_ref``
    也一样）。那是退化配置，不是这条用例想验的东西。
    """
    horizons = torch.tensor(
        [23, 41, 81, MAX_OUT_TSTEPS + 50] * (BATCH // 4), dtype=torch.int32
    )
    problem = _problem(21, BATCH, DOF, N_KNOTS, implicit)
    got, launched, path = _run_single_dt(
        NPU, problem, degree, BATCH, MAX_OUT_TSTEPS, DOF, N_KNOTS, horizons
    )
    assert path == "pypto"
    assert launched == {"bspline_eval": 1, "bspline_time_scaled_dt": 0, "bspline_backward": 0}
    ref, _, _ = _run_single_dt(
        CPU, problem, degree, BATCH, MAX_OUT_TSTEPS, DOF, N_KNOTS, horizons
    )
    _assert_same(got, ref, f"single_dt/d{degree}/implicit={implicit}")


# ============================================================================
# 时间缩放 dt
# ============================================================================


@pytest.mark.parametrize(
    "limits",
    [(0.001, -1.0, -1.0), (0.001, 0.002, 0.2), (0.0, 0.05, 0.06)],
    ids=["no_clamp", "both_clamp", "tight_clamp"],
)
@pytest.mark.parametrize("implicit", [True, False], ids=["implicit_goal", "replicate_goal"])
@pytest.mark.parametrize("degree", DEGREES)
@requires_npu
def test_time_scaled_dt_matches_cpu(degree: int, implicit: bool, limits) -> None:
    """时间缩放 dt：三阶缩放取最大、``epsilon`` 放大、上下限钳位开 / 关都要对。

    ``tight_clamp`` 那组把上下限夹得很窄，保证两条钳位分支都真的被走到。
    开立方在 SIMT 里是 ``exp2(log2(x)/3)``（没有 ``pl.simt.pow``），这条也顺带验了它。
    """
    problem = _problem(31, BATCH, DOF, N_KNOTS, implicit)
    got, launched, path = _run_time_scaled(
        NPU, problem, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS, limits
    )
    assert path == "pypto"
    assert launched == {"bspline_eval": 0, "bspline_time_scaled_dt": 1, "bspline_backward": 0}
    ref, _, _ = _run_time_scaled(
        CPU, problem, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS, limits
    )
    _assert_same(got, ref, f"time_scaled/d{degree}/implicit={implicit}/{limits}")


# ============================================================================
# 反向
# ============================================================================


@pytest.mark.parametrize("implicit", [True, False], ids=["implicit_goal", "replicate_goal"])
@pytest.mark.parametrize("degree", DEGREES)
@requires_npu
def test_backward_matches_cpu(degree: int, implicit: bool) -> None:
    """反向：控制点梯度与纯 CPU torch 参考一致（含隐式终点下末尾控制点置 0 这条）。"""
    problem = _problem(41, BATCH, DOF, N_KNOTS, implicit)
    grads = _grad_inputs(42, BATCH, PADDED_HORIZON, DOF)
    got, launched, path = _run_backward(
        NPU, problem, grads, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS
    )
    assert path == "pypto"
    assert launched == {"bspline_eval": 0, "bspline_time_scaled_dt": 0, "bspline_backward": 1}
    ref, _, _ = _run_backward(
        CPU, problem, grads, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS
    )
    if implicit:
        assert torch.all(got["grad"][:, N_KNOTS - 1] == 0.0), "隐式终点下末尾控制点梯度应为 0"
    _assert_same(got, ref, f"backward/d{degree}/implicit={implicit}")


def _mask_backward_grads(grads, degree, n_knots, padded_horizon, implicit):
    """把上游反向**不累加**的时间步梯度清零，让 autograd 的 ``J^T g`` 可比。

    上游只累加 ``h < extended_horizon = (n_knots + S) * steps`` 的时间步，外加复制终点时
    补的那一个 ``h = horizon`` 的**位置**梯度。阶数 3 时 ``extended_horizon == horizon``，
    所以只差最后那一个时间步；阶数 4/5 时 ``steps`` 变小，``[extended_horizon, horizon]``
    这一段整体不参与——那一段的前向值只依赖最后一个控制点（``knot_idx`` 溢出被钳到最后
    一段，窗口整段被复制/固定），上游就是不累加它们。这是**上游的既有行为**，``torch_ref``
    与本 kernel 都如实复刻，所以比 autograd 之前要先把这些项去掉。
    """
    support = degree + 1
    steps = (padded_horizon - 1) // (n_knots + support)
    extended = (n_knots + support) * steps
    horizon = padded_horizon - 1
    masked = [g.clone() for g in grads]
    for g in masked:
        g[:, extended:] = 0.0
    if not implicit:
        masked[0][:, horizon] = grads[0][:, horizon]
    return tuple(masked)


@pytest.mark.parametrize("implicit", [True, False], ids=["implicit_goal", "replicate_goal"])
@pytest.mark.parametrize("degree", DEGREES)
@requires_npu
def test_backward_matches_autograd_through_forward(degree: int, implicit: bool) -> None:
    """反向 kernel 等于 autograd 穿过前向求的 ``J^T g``。

    这条和 :func:`test_backward_matches_cpu` 不重复：后者只说明 kernel 和 ``torch_ref``
    的反向实现一致，这条说明**两者都真的是前向的转置**（上游的反向是手写的，不是自动
    求导出来的）。前向用 CPU 上的 ``_bspline.evaluate_trajectory``（``torch_ref`` 的前向
    内核）跑 autograd。
    """
    from cannrobo.backends.torch_ref._bspline import evaluate_trajectory

    problem = _problem(43, BATCH, DOF, N_KNOTS, implicit)
    grads = _mask_backward_grads(
        _grad_inputs(44, BATCH, PADDED_HORIZON, DOF), degree, N_KNOTS, PADDED_HORIZON, implicit
    )
    got, _, path = _run_backward(
        NPU, problem, grads, degree, BATCH, PADDED_HORIZON, DOF, N_KNOTS
    )
    assert path == "pypto"

    knots = problem["knots"].clone().requires_grad_(True)
    start_rows = problem["start_idx"].long()
    goal_rows = problem["goal_idx"].long()
    outputs = evaluate_trajectory(
        knots,
        tuple(s[start_rows] for s in problem["start"]),
        tuple(g[goal_rows] for g in problem["goal"]),
        problem["traj_dt"][goal_rows],
        problem["implicit"][goal_rows].bool(),
        PADDED_HORIZON,
        PADDED_HORIZON,
        degree,
    )
    (expected,) = torch.autograd.grad(outputs, knots, grad_outputs=grads)
    _assert_same({"grad": got["grad"]}, {"grad": expected}, f"bwd_autograd/d{degree}/i{implicit}")


# ============================================================================
# 错误路径与登记
# ============================================================================


@requires_npu
def test_cpu_tensor_raises() -> None:
    """张量不在 npu 上时直接抛错，不静默回退（分派层只看设备，不做设备搬运）。"""
    from cannrobo.pypto.bspline import launch_forward

    problem = _problem(51, 2, DOF, N_KNOTS, True)
    out = _outputs(2, PADDED_HORIZON, DOF, CPU)
    with pytest.raises(RuntimeError, match="必须在 npu 上"):
        launch_forward(
            out["position"],
            out["velocity"],
            out["acceleration"],
            out["jerk"],
            out["dt"],
            problem["knots"],
            problem["start"],
            problem["goal"],
            problem["start_idx"],
            problem["goal_idx"],
            problem["traj_dt"],
            problem["implicit"],
            2,
            PADDED_HORIZON,
            DOF,
            N_KNOTS,
            3,
        )


@requires_npu
def test_unsupported_degree_raises() -> None:
    """阶数不在 3/4/5 里时抛 ``ValueError``（与 ``_bspline.support_size`` 同一条判据）。"""
    problem = _problem(52, 2, DOF, N_KNOTS, True)
    with pytest.raises(ValueError, match="B 样条阶数"):
        _run_forward(NPU, problem, 6, 2, PADDED_HORIZON, DOF, N_KNOTS)


def test_source_hashes_are_registered_and_fresh() -> None:
    """三个 B 样条 kernel 的源码哈希登记都是新鲜的。

    PyPTO 的构建缓存按 kernel 名做 key，改了函数体不改名会静默复用旧二进制。模块导入期
    已经校验过一次，这个用例把它变成一条**显式的**测试（也让没有 npu 的机器拦得住陈旧登记）。
    """
    from cannrobo.pypto import bspline, bspline_backward, bspline_time_scaled_dt  # noqa: F401

    for name in ("bspline_eval", "bspline_time_scaled_dt", "bspline_backward"):
        assert name in pypto.REGISTRY, f"{name} 没有登记"
        pypto.assert_fresh(name)
