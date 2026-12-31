# SPDX-License-Identifier: Apache-2.0
"""四个代价函数的 PyPTO-Pro kernel：与**纯 CPU** torch 参考一致。

覆盖 ``goalset_pose_distance``（:mod:`cannrobo.pypto.cost_pose`）、
``forward_cspace_state``（:mod:`cannrobo.pypto.cost_cspace_state`）、
``forward_cspace_position``（:mod:`cannrobo.pypto.cost_cspace_position`）、
``forward_l2``（:mod:`cannrobo.pypto.cost_l2`）。

范式同 ``tests/test_pypto_geometry.py`` / ``tests/test_pypto_scene_collision.py``：

- **golden 是纯 CPU torch**——就是 ``warp_ref`` 里那四个 ``forward_*`` 函数，在
  ``torch.device("cpu")`` 上跑。参考值和被测值用同一份输入，输入工厂自带固定 seed。
  ``tests/test_warp_ref.py`` 的 cpu 一组已经把这些 torch 实现对齐到上游 Warp，
  所以这里把 kernel 对齐到 torch 实现就等于对齐到 Warp。
- **阈值硬编码在本文件里**（:data:`ATOL` / :data:`RTOL` / :data:`GRAD_ATOL` /
  :data:`GRAD_RTOL`），不按失败情况放宽。``out_goalset_idx`` 要求**逐元素精确相等**。
- **每个用例都跑真实规模**：trajopt 的 ``32 × 31`` 与 IK 的 ``256 × 1``，和 golden 里
  franka 的真实形状同量级。

覆盖的语义点（每一条都是容易写错的地方）：

- 位姿：goalset 并列取第一个、``valid_steps`` 截断、度量迹为 0 的条目清零、
  ``GOAL`` 误差系（当前位姿先变到目标系、梯度再旋回世界系）、误差四元数 ``w == 0`` 时按
  x、y、z 字典序定号、``goal_horizon`` 为 1 与为 ``h`` 两种寻址；
- c-space 状态：五组限 × ``compute_effort``、``retime_weights`` /
  ``retime_regularization_weights``、目标项的非末步衰减与每关节权重、L2 与能量正则、
  ``write_state_grad`` / ``write_effort_grad`` 为假时**一个字节都不碰**梯度缓冲；
- c-space 位置：``state_dt > 0`` 才生效的速度限收紧与隐式速度 / 加速度正则（用例里混了
  ``dt == 0`` 的 batch）、目标下标钳位、力矩限；
- L2：权重为 0 的元素不写缓冲（保留旧值），末步 / 非末步两套每关节权重。

没有 npu 时整组 skip —— 这是**硬件条件**，不是实现缺陷。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.warp_ref import cspace_dist as ref_l2
from cannrobo.warp_ref import cspace_position as ref_cp
from cannrobo.warp_ref import cspace_state as ref_cs
from cannrobo.warp_ref import pose_metric as ref_pose

#: 需要真实硬件的用例都挂这个标记（源码哈希那条不挂，Mac 上也要跑）。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 代价函数测试",
)

NPU = "npu:0"

#: 前向量的容差。实测最大绝对误差：位姿 1.2e-06、c-space 状态 3.1e-05、
#: c-space 位置 7.3e-04（但那一项参考值量级 6.1e+03，相对误差 4.8e-07）、L2 逐位相等。
#: 所以判据是 ``|diff| <= ATOL + RTOL * |ref|``，两档都留了一个数量级以上余量。
ATOL = 1.0e-4
RTOL = 1.0e-4
#: 梯度的容差，比前向松一档（和 golden 的 ``GRADIENT_TOL`` 同思路）。
GRAD_ATOL = 1.0e-3
GRAD_RTOL = 1.0e-3

#: trajopt 的真实规模。
BIG = (32, 31)
#: IK 的真实规模（batch 大、horizon 为 1）。
IK = (256, 1)
#: franka 的自由度。
DOF = 7


def _assert_close(actual, expected, name: str, *, gradient: bool = False) -> None:
    """按硬编码容差比；不一致时报出最大误差与它发生在哪个参考值上。"""
    got = actual.detach().cpu().float().reshape(-1)
    ref = expected.detach().cpu().float().reshape(-1)
    assert got.numel() == ref.numel(), f"{name} 元素数不一致：{got.numel()} vs {ref.numel()}"
    atol, rtol = (GRAD_ATOL, GRAD_RTOL) if gradient else (ATOL, RTOL)
    diff = (got - ref).abs()
    bound = atol + rtol * ref.abs()
    worst = int(torch.argmax(diff - bound))
    assert bool((diff <= bound).all()), (
        f"{name} 超出容差（atol={atol}, rtol={rtol}）：最大绝对误差 "
        f"{float(diff.max()):.3e}，发生在参考值 {float(ref[worst]):.3e} 处"
    )


def _to(mapping: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in mapping.items()}


# ---------------------------------------------------------------------------
# 不挂硬件标记：任何机器上都跑
# ---------------------------------------------------------------------------


def test_source_hashes_are_registered_and_fresh() -> None:
    """四个 kernel 的源码哈希登记值必须和实际源码一致（构建缓存按 kernel 名做 key）。"""
    from cannrobo.pypto import cost_cspace_position, cost_cspace_state, cost_l2, cost_pose

    assert cost_pose.POSE_SOURCE_SHA
    assert cost_cspace_state.CSPACE_STATE_SOURCE_SHA
    assert cost_cspace_position.CSPACE_POSITION_SOURCE_SHA
    assert cost_l2.L2_SOURCE_SHA
    for name in ("cost_pose", "cost_cspace_state", "cost_cspace_position", "cost_l2"):
        pypto.assert_fresh(name)  # 不一致会抛 RuntimeError


# ---------------------------------------------------------------------------
# goalset 位姿代价
# ---------------------------------------------------------------------------


def _goal_frame_value() -> int:
    from cannrobo._src.cost.tool_pose_criteria import PoseErrorFrame

    return int(PoseErrorFrame.GOAL)


_POSE_ORDER = (
    "current_position",
    "current_quat",
    "goal_position",
    "goal_quat",
    "idxs_goal",
    "valid_steps",
    "position_orientation_weight",
    "position_metric",
    "rotation_metric",
    "pose_tolerance",
    "error_frame",
)


def _pose_inputs(b, h, links, goalset, goal_horizon_full, seed=11) -> dict:
    """位姿代价的输入。固定让：一行位置度量迹为 0、一行旋转度量迹为 0、
    一个 link 用 ``GOAL`` 误差系、两个 batch 的 ``valid_steps`` 被截断。"""
    gen = torch.Generator().manual_seed(seed)
    goal_h = h if goal_horizon_full else 1

    def quat(*shape):
        q = torch.randn(*shape, 4, generator=gen)
        return q / q.norm(dim=-1, keepdim=True)

    position_metric = torch.zeros(2 * links, 3, 3)
    rotation_metric = torch.zeros(2 * links, 3, 3)
    for i in range(2 * links):
        position_metric[i] = torch.eye(3) * (0.5 + 0.5 * float(i % 3))
        rotation_metric[i] = torch.eye(3) * (0.3 + 0.2 * float(i % 2))
    position_metric[0] = 0.0  # 位置 + 旋转迹都为 0 -> 整条输出清零
    rotation_metric[0] = 0.0
    rotation_metric[links] = 0.0  # 只有旋转迹为 0 -> 旋转项清零、位置项照算
    tolerance = torch.zeros(2 * links, 2)
    tolerance[:, 0] = 0.01
    tolerance[:, 1] = 0.02
    error_frame = torch.zeros(links, dtype=torch.int32)
    error_frame[links - 1] = _goal_frame_value()
    steps = torch.full((b,), h, dtype=torch.int32)
    if b > 2 and h > 2:
        steps[1] = h - 2  # valid_steps 截断
        steps[2] = 1
    return {
        "current_position": torch.randn(b, h, links, 3, generator=gen) * 0.3,
        "current_quat": quat(b, h, links),
        "goal_position": torch.randn(b, goal_h, links, goalset, 3, generator=gen) * 0.3,
        "goal_quat": quat(b, goal_h, links, goalset),
        "idxs_goal": torch.arange(b, dtype=torch.int32),
        "valid_steps": steps,
        "position_orientation_weight": torch.tensor([2.0, 1.5]),
        "position_metric": position_metric,
        "rotation_metric": rotation_metric,
        "pose_tolerance": tolerance,
        "error_frame": error_frame,
    }


def _pose_outputs(b, h, links, device):
    """六个输出缓冲，全部填哨兵 9（kernel 必须整体覆盖）。"""
    return [
        torch.full((b, h, 2 * links), 9.0, device=device),
        torch.full((b, h, links), 9.0, device=device),
        torch.full((b, h, links), 9.0, device=device),
        torch.full((b, h, links, 3), 9.0, device=device),
        torch.full((b, h, links, 4), 9.0, device=device),
        torch.full((b, h, links), 9, dtype=torch.int32, device=device),
    ]


def _run_pose(x: dict):
    """kernel 路径：返回六个输出缓冲。"""
    from cannrobo.pypto import cost_pose

    b, h, links, _ = x["current_position"].shape
    device = x["current_position"].device
    out = _pose_outputs(b, h, links, device)
    cost_pose.launch(*[x[k] for k in _POSE_ORDER], _goal_frame_value(), *out)
    return out


def _pose_names():
    return ("out_distance", "position_distance", "rotation_distance", "position_gradient",
            "quaternion_gradient")


@requires_npu
@pytest.mark.parametrize(
    "shape,links,goalset,goal_horizon_full",
    [
        (BIG, 1, 1, False),
        (BIG, 1, 10, True),
        (BIG, 2, 4, False),
        (IK, 3, 10, False),
    ],
)
def test_pose_matches_cpu(shape, links: int, goalset: int, goal_horizon_full: bool) -> None:
    """位姿代价：六个输出都对上纯 CPU torch 参考，goalset 下标逐元素相等。"""
    b, h = shape
    x = _pose_inputs(b, h, links, goalset, goal_horizon_full)
    reference = ref_pose.goalset_pose_distance(*[x[k] for k in _POSE_ORDER], _goal_frame_value())
    out = _run_pose(_to(x, NPU))
    for i, name in enumerate(_pose_names()):
        _assert_close(out[i], reference[i], f"pose.{name}", gradient=name.endswith("gradient"))
    assert torch.equal(
        out[5].cpu().reshape(-1), reference[5].cpu().reshape(-1).to(torch.int32)
    ), "goalset 下标必须逐元素相等（并列取第一个）"


@requires_npu
def test_pose_goalset_tie_takes_first() -> None:
    """两个目标代价**逐位相等**时取 goalset 下标最小的那个（与 torch 的 argmin 一致）。"""
    b, h, links, goalset = 4, 2, 1, 3
    x = _pose_inputs(b, h, links, goalset, False, seed=5)
    # 让三个目标完全相同 -> 三条代价逐位相等
    x["goal_position"][:] = x["goal_position"][:, :, :, 0:1]
    x["goal_quat"][:] = x["goal_quat"][:, :, :, 0:1]
    x["valid_steps"][:] = h
    x["position_metric"][0] = torch.eye(3)
    x["rotation_metric"][0] = torch.eye(3)
    reference = ref_pose.goalset_pose_distance(*[x[k] for k in _POSE_ORDER], _goal_frame_value())
    out = _run_pose(_to(x, NPU))
    assert int(out[5].max()) == 0, "并列时必须取第一个目标"
    assert torch.equal(out[5].cpu().reshape(-1), reference[5].cpu().reshape(-1).to(torch.int32))


@requires_npu
def test_pose_zero_w_error_quaternion_sign() -> None:
    """误差四元数 ``w == 0``（180° 旋转）时按 x、y、z 字典序定号，与 torch 版一致。

    当前姿态取 ``(0, ±1, 0, 0)`` / ``(0, 0, ±1, 0)`` / ``(0, 0, 0, ±1)``、目标取单位四元数，
    这样 ``q q*⁻¹`` 的 w 分量**精确**为 0（长度为 1，归一化是除以 1），正好压到那条分支。
    """
    b, h, links, goalset = 6, 1, 1, 1
    x = _pose_inputs(b, h, links, goalset, False, seed=9)
    x["valid_steps"][:] = h
    x["position_metric"][0] = torch.eye(3)
    x["rotation_metric"][0] = torch.eye(3)
    x["error_frame"][:] = 0  # 走世界系，免得目标系变换把 w == 0 这条性质破坏掉
    x["pose_tolerance"][:] = 0.0
    axes = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -1.0],
        ]
    )
    x["current_quat"][:] = axes.view(b, 1, 1, 4)
    x["goal_quat"][:] = torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 1, 1, 4)
    reference = ref_pose.goalset_pose_distance(*[x[k] for k in _POSE_ORDER], _goal_frame_value())
    out = _run_pose(_to(x, NPU))
    for i, name in enumerate(_pose_names()):
        _assert_close(out[i], reference[i], f"pose_w0.{name}", gradient=name.endswith("gradient"))


@requires_npu
def test_pose_launch_count() -> None:
    """一次入口调用只有一次 kernel 启动。"""
    from cannrobo.pypto import cost_pose

    before = cost_pose.STATS["pose"]
    _run_pose(_to(_pose_inputs(4, 3, 2, 2, False), NPU))
    assert cost_pose.STATS["pose"] - before == 1


# ---------------------------------------------------------------------------
# c-space 状态代价
# ---------------------------------------------------------------------------

_CS_ORDER = (
    "pos", "vel", "acc", "jerk", "effort", "state_dt", "target", "idxs",
    "p_b", "v_b", "a_b", "j_b", "e_b", "weight", "eta", "reg", "tw", "ntf", "dofw",
)


def _cs_inputs(b, h, dof, seed=12) -> dict:
    """c-space 状态代价的输入。界取得比数据窄，保证每一组限都有越界元素。
    ``dofw`` 的第 0 项为 0（目标项对那个关节不生效）。"""
    gen = torch.Generator().manual_seed(seed)
    return {
        "pos": torch.randn(b, h, dof, generator=gen) * 1.5,
        "vel": torch.randn(b, h, dof, generator=gen) * 2.0,
        "acc": torch.randn(b, h, dof, generator=gen) * 4.0,
        "jerk": torch.randn(b, h, dof, generator=gen) * 8.0,
        "effort": torch.randn(b, h, dof, generator=gen) * 10.0,
        "state_dt": torch.rand(b, generator=gen) * 0.1 + 0.02,
        "target": torch.randn(3, dof, generator=gen),
        "idxs": torch.arange(b, dtype=torch.int32) % 3,
        "p_b": torch.stack((-torch.ones(dof), torch.ones(dof))),
        "v_b": torch.stack((-2 * torch.ones(dof), 2 * torch.ones(dof))),
        "a_b": torch.stack((-4 * torch.ones(dof), 4 * torch.ones(dof))),
        "j_b": torch.stack((-8 * torch.ones(dof), 8 * torch.ones(dof))),
        "e_b": torch.stack((-9 * torch.ones(dof), 9 * torch.ones(dof))),
        "weight": torch.tensor([1.0, 0.5, 0.25, 0.125, 0.3]),
        "eta": torch.tensor([0.05, 0.1, 0.05, 0.02, 0.01]),
        "reg": torch.tensor([0.4, 0.2, 0.1, 0.05, 0.02]),
        "tw": torch.tensor([1.3]),
        "ntf": torch.tensor([0.2]),
        "dofw": torch.linspace(0.0, 1.0, dof),
    }


@requires_npu
@pytest.mark.parametrize("shape", [BIG, IK])
@pytest.mark.parametrize("compute_effort", [False, True])
@pytest.mark.parametrize("retime", [False, True])
def test_cspace_state_matches_cpu(shape, compute_effort: bool, retime: bool) -> None:
    """c-space 状态代价：代价与五个梯度都对上纯 CPU torch 参考。"""
    from cannrobo.pypto import cost_cspace_state

    b, h = shape
    x = _cs_inputs(b, h, DOF)
    reference = ref_cs.forward_cspace_state(
        *[x[k] for k in _CS_ORDER], compute_effort, retime, retime
    )
    d = _to(x, NPU)
    out = [torch.full((b, h, DOF), 9.0, device=NPU) for _ in range(6)]
    cost_cspace_state.launch(
        *[d[k] for k in _CS_ORDER], *out,
        compute_effort, True, compute_effort, retime, retime,
    )
    names = ("cost", "g_p", "g_v", "g_a", "g_j", "g_tau")
    for i in range(6 if compute_effort else 5):
        _assert_close(out[i], reference[i], f"cspace_state.{names[i]}", gradient=i > 0)


@requires_npu
def test_cspace_state_grad_flags_leave_buffers_untouched() -> None:
    """``write_state_grad`` / ``write_effort_grad`` 为假时梯度缓冲一个字节都不碰。"""
    from cannrobo.pypto import cost_cspace_state

    b, h = 8, 5
    d = _to(_cs_inputs(b, h, DOF), NPU)
    out = [torch.full((b, h, DOF), 9.0, device=NPU) for _ in range(6)]
    cost_cspace_state.launch(
        *[d[k] for k in _CS_ORDER], *out, True, False, False, False, False
    )
    assert not bool(torch.isclose(out[0], torch.tensor(9.0, device=NPU)).all()), "代价必须写"
    for i in range(1, 6):
        assert bool((out[i] == 9.0).all()), f"第 {i} 个梯度缓冲不该被写"


# ---------------------------------------------------------------------------
# c-space 位置代价
# ---------------------------------------------------------------------------

_CP_ORDER = (
    "pos", "effort", "target", "target_idx", "p_b", "e_b", "weight", "eta", "tw",
    "dofw", "reg", "cur_p", "cur_v", "cur_idx", "v_b", "dt",
)


def _cp_inputs(b, h, dof, with_dt: bool, seed=13) -> dict:
    """c-space 位置代价的输入。``with_dt`` 时 ``state_dt`` 里**混有 0**（第 0 行），
    用来压"``dt > 0`` 才读当前状态、才算隐式速度 / 加速度正则"这条分支。"""
    gen = torch.Generator().manual_seed(seed)
    n_states = 4
    dt = torch.rand(n_states, generator=gen) * 0.1 + 0.02 if with_dt else torch.zeros(n_states)
    if with_dt:
        dt[0] = 0.0
    return {
        "pos": torch.randn(b, h, dof, generator=gen) * 1.5,
        "effort": torch.randn(b, h, dof, generator=gen) * 10.0,
        "target": torch.randn(3, dof, generator=gen),
        "target_idx": torch.arange(b, dtype=torch.int32) % 3,
        "p_b": torch.stack((-torch.ones(dof), torch.ones(dof))),
        "e_b": torch.stack((-9 * torch.ones(dof), 9 * torch.ones(dof))),
        "weight": torch.tensor([1.0, 0.4]),
        "eta": torch.tensor([0.05, 0.02]),
        "tw": torch.tensor([1.1]),
        "dofw": torch.linspace(0.0, 1.0, dof),
        "reg": torch.tensor([0.3, 0.15]),
        "cur_p": torch.randn(n_states, dof, generator=gen) * 0.5,
        "cur_v": torch.randn(n_states, dof, generator=gen) * 0.5,
        "cur_idx": torch.arange(b, dtype=torch.int32) % n_states,
        "v_b": torch.stack((-2 * torch.ones(dof), 2 * torch.ones(dof))),
        "dt": dt,
    }


@requires_npu
@pytest.mark.parametrize("shape", [BIG, IK])
@pytest.mark.parametrize("compute_effort", [False, True])
@pytest.mark.parametrize("with_dt", [False, True])
def test_cspace_position_matches_cpu(shape, compute_effort: bool, with_dt: bool) -> None:
    """c-space 位置代价：代价与两个梯度都对上纯 CPU torch 参考。"""
    from cannrobo.pypto import cost_cspace_position

    b, h = shape
    x = _cp_inputs(b, h, DOF, with_dt)
    reference = ref_cp.forward_cspace_position(*[x[k] for k in _CP_ORDER], compute_effort)
    d = _to(x, NPU)
    out = [torch.full((b, h, DOF), 9.0, device=NPU) for _ in range(3)]
    cost_cspace_position.launch(
        *[d[k] for k in _CP_ORDER], *out, compute_effort, True, compute_effort
    )
    names = ("cost", "g_p", "g_tau")
    for i in range(3 if compute_effort else 2):
        _assert_close(out[i], reference[i], f"cspace_position.{names[i]}", gradient=i > 0)


@requires_npu
def test_cspace_position_grad_flags_leave_buffers_untouched() -> None:
    """``write_state_grad`` / ``write_effort_grad`` 为假时梯度缓冲一个字节都不碰。"""
    from cannrobo.pypto import cost_cspace_position

    b, h = 8, 5
    d = _to(_cp_inputs(b, h, DOF, True), NPU)
    out = [torch.full((b, h, DOF), 9.0, device=NPU) for _ in range(3)]
    cost_cspace_position.launch(*[d[k] for k in _CP_ORDER], *out, True, False, False)
    assert bool((out[1] == 9.0).all()), "位置梯度缓冲不该被写"
    assert bool((out[2] == 9.0).all()), "力矩梯度缓冲不该被写"


# ---------------------------------------------------------------------------
# L2 距离代价
# ---------------------------------------------------------------------------

_L2_ORDER = ("pos", "target", "idx", "weight", "term", "nonterm")


def _l2_inputs(b, h, dof, seed=14) -> dict:
    """L2 代价的输入。``dof 0`` 两套权重都为 0（任何步都不写缓冲）；
    ``dof 1`` 只有非末步权重为 0（只有末步会写）。"""
    gen = torch.Generator().manual_seed(seed)
    terminal = torch.linspace(0.1, 1.0, dof)
    non_terminal = torch.linspace(1.0, 0.1, dof)
    terminal[0] = 0.0
    non_terminal[0] = 0.0
    non_terminal[1] = 0.0
    return {
        "pos": torch.randn(b, h, dof, generator=gen),
        "target": torch.randn(3, dof, generator=gen),
        "idx": torch.arange(b, dtype=torch.int32) % 3,
        "weight": torch.tensor([0.7]),
        "term": terminal,
        "nonterm": non_terminal,
    }


@requires_npu
@pytest.mark.parametrize("shape", [BIG, IK])
def test_l2_matches_cpu_and_skips_zero_weight(shape) -> None:
    """L2 代价：权重非 0 的元素对上 CPU 参考，权重为 0 的元素**保留缓冲旧值**。"""
    from cannrobo.pypto import cost_l2

    b, h = shape
    x = _l2_inputs(b, h, DOF)
    cost, grad, active = ref_l2.forward_l2(*[x[k] for k in _L2_ORDER])
    sentinel = torch.full((b, h, DOF), 9.0)
    ref_cost = torch.where(active, cost, sentinel)
    ref_grad = torch.where(active, grad, sentinel)
    d = _to(x, NPU)
    out_cost = torch.full((b, h, DOF), 9.0, device=NPU)
    out_grad = torch.full((b, h, DOF), 9.0, device=NPU)
    cost_l2.launch(*[d[k] for k in _L2_ORDER], out_cost, out_grad, True)
    _assert_close(out_cost, ref_cost, "l2.cost")
    _assert_close(out_grad, ref_grad, "l2.grad", gradient=True)
    # 语义锚点：dof 0 全程保留哨兵；dof 1 只有末步被写
    assert bool((out_cost[:, :, 0] == 9.0).all()), "权重为 0 的 dof 不该被写"
    if h > 1:
        assert bool((out_cost[:, :-1, 1] == 9.0).all()), "非末步权重为 0 的 dof 不该被写"
        assert not bool((out_cost[:, -1, 1] == 9.0).any()), "末步权重非 0 的 dof 必须被写"


@requires_npu
def test_l2_grad_flag_leaves_buffer_untouched() -> None:
    """``write_grad`` 为假时梯度缓冲一个字节都不碰。"""
    from cannrobo.pypto import cost_l2

    b, h = 8, 5
    d = _to(_l2_inputs(b, h, DOF), NPU)
    out_cost = torch.full((b, h, DOF), 9.0, device=NPU)
    out_grad = torch.full((b, h, DOF), 9.0, device=NPU)
    cost_l2.launch(*[d[k] for k in _L2_ORDER], out_cost, out_grad, False)
    assert bool((out_grad == 9.0).all()), "梯度缓冲不该被写"
    assert not bool((out_cost == 9.0).all()), "代价必须写"
