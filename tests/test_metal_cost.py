# SPDX-License-Identifier: Apache-2.0
"""``metal/cost.py``：mps 上 ``ToolPoseDistance`` / ``StateCSpaceFunction`` 确实走 Metal kernel。

与 Warp 的数值对齐由 ``tests/test_warp_ref.py`` 的 mps 一组覆盖（那里的 mps 路径现在就是 Metal）；
这里只验证分派本身：启动计数增加、结果与同一输入的 torch 实现一致、梯度缓冲的写入开关、
非连续输出缓冲、以及 ``CANNROBO_METAL_COST=0`` 能关掉分派。没有 MPS 时整组 skip。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import warp_ref
from cannrobo.golden.compare import compare
from cannrobo.metal import cost as metal_cost
from cannrobo.warp_ref.cspace_state import forward_cspace_state
from cannrobo.warp_ref.pose_metric import goalset_pose_distance

pytestmark = pytest.mark.skipif(
    not metal_cost.is_enabled(), reason="本机没有 MPS / Metal kernel 不可用，跳过 Metal 代价测试"
)

MPS = torch.device("mps")
CPU = torch.device("cpu")


def _random_quat(gen: torch.Generator, *shape: int) -> torch.Tensor:
    q = torch.randn(*shape, 4, generator=gen)
    return q / q.norm(dim=-1, keepdim=True)


def _psd(gen: torch.Generator, n: int) -> torch.Tensor:
    a = torch.randn(n, 3, 3, generator=gen)
    return a @ a.transpose(-1, -2)


def _pose_inputs(gen: torch.Generator, num_goalset: int = 3) -> dict[str, torch.Tensor]:
    b, h, links, goals = 4, 3, 2, 5
    position_metric = _psd(gen, 2 * links)
    rotation_metric = _psd(gen, 2 * links)
    rotation_metric[1] = 0.0
    position_metric[links + 1] = 0.0
    rotation_metric[links + 1] = 0.0
    return {
        "current_position": torch.randn(b, h, links, 3, generator=gen),
        "current_quat": _random_quat(gen, b, h, links),
        "goal_position": torch.randn(goals, h, links, num_goalset, 3, generator=gen),
        "goal_quat": _random_quat(gen, goals, h, links, num_goalset),
        "idxs_goal": torch.tensor([[4], [0], [2], [1]], dtype=torch.int32),
        "valid_steps": torch.tensor([h, h - 1, 1, h], dtype=torch.int32),
        "position_orientation_weight": torch.tensor([1.7, 0.6]),
        "position_metric": position_metric,
        "rotation_metric": rotation_metric,
        "pose_tolerance": torch.rand(2 * links, 2, generator=gen) * 0.3,
        "error_frame": torch.tensor([1, 0], dtype=torch.int32),  # GOAL, WORLD
    }


def _pose_buffers(b: int, h: int, links: int, device: torch.device) -> list[torch.Tensor]:
    f = {"device": device, "dtype": torch.float32}
    return [
        torch.zeros(b, h, 2 * links, **f),
        torch.zeros(b, h, links, **f),
        torch.zeros(b, h, links, **f),
        torch.zeros(b, h, links, 3, **f),
        torch.zeros(b, h, links, 4, **f),
        torch.zeros(b, h, links, device=device, dtype=torch.int32),
    ]


def test_pose_distance_dispatches_to_metal_and_matches_torch() -> None:
    """mps 上 ``ToolPoseDistance.forward`` 启动一次 Metal kernel，六个缓冲与 torch 实现一致。"""
    from cannrobo._src.cost.tool_pose_criteria import PoseErrorFrame

    inputs = _pose_inputs(torch.Generator().manual_seed(3))
    b, h, links, _ = inputs["current_position"].shape
    x = {k: v.to(MPS) for k, v in inputs.items()}
    bufs = _pose_buffers(b, h, links, MPS)
    cur_p = x["current_position"].clone().requires_grad_(True)
    cur_q = x["current_quat"].clone().requires_grad_(True)

    before = metal_cost.LAUNCH_COUNTS["pose"]
    out = warp_ref.ToolPoseDistance.apply(
        cur_p,
        cur_q,
        x["goal_position"],
        x["goal_quat"],
        x["idxs_goal"],
        x["position_orientation_weight"],
        x["position_metric"],
        x["rotation_metric"],
        x["pose_tolerance"],
        x["error_frame"],
        *bufs,
        True,
        None,
        x["valid_steps"],
    )
    torch.mps.synchronize()
    assert metal_cost.LAUNCH_COUNTS["pose"] == before + 1

    expected = goalset_pose_distance(
        *(inputs[k] for k in ("current_position", "current_quat", "goal_position", "goal_quat")),
        inputs["idxs_goal"],
        inputs["valid_steps"],
        inputs["position_orientation_weight"],
        inputs["position_metric"],
        inputs["rotation_metric"],
        inputs["pose_tolerance"],
        inputs["error_frame"],
        int(PoseErrorFrame.GOAL),
    )
    names = ("distance", "position_distance", "rotation_distance", "position_gradient")
    for name, actual, ref in zip(names, bufs[:4], expected[:4]):
        compare(actual.cpu(), ref, name=f"metal.pose.{name}", gradient="gradient" in name)
    compare(bufs[4].cpu(), expected[4], name="metal.pose.rotation_gradient", gradient=True)
    assert torch.equal(bufs[5].cpu(), expected[5])
    assert expected[5].max() > 0  # 用例里确实选到了非 0 号目标

    cotangent = torch.randn(out[0].shape, generator=torch.Generator().manual_seed(5)).to(MPS)
    g_p, g_q = torch.autograd.grad(out[0], (cur_p, cur_q), cotangent)
    compare(
        g_p.cpu(),
        expected[3] * cotangent.cpu()[:, :, 0::2].unsqueeze(-1),
        name="metal.pose.d_position",
        gradient=True,
    )
    compare(
        g_q.cpu(),
        expected[4] * cotangent.cpu()[:, :, 1::2].unsqueeze(-1),
        name="metal.pose.d_quat",
        gradient=True,
    )


def test_pose_distance_noncontiguous_buffers_and_int64_index() -> None:
    """非连续输出缓冲与 int64 的 ``idxs_goal`` 也能走 Metal，结果写回调用方的视图。"""
    inputs = _pose_inputs(torch.Generator().manual_seed(8), num_goalset=1)
    b, h, links, _ = inputs["current_position"].shape
    x = {k: v.to(MPS) for k, v in inputs.items()}
    x["idxs_goal"] = x["idxs_goal"].to(torch.int64)
    wide = _pose_buffers(b, h, 2 * links, MPS)  # 每个缓冲的 link 维取前半，形成非连续视图
    bufs = [t[:, :, : t.shape[2] // 2] for t in wide]
    assert not bufs[0].is_contiguous()
    contiguous = _pose_buffers(b, h, links, MPS)
    args = (
        x["goal_position"],
        x["goal_quat"],
        x["idxs_goal"],
        x["position_orientation_weight"],
        x["position_metric"],
        x["rotation_metric"],
        x["pose_tolerance"],
        x["error_frame"],
    )
    warp_ref.ToolPoseDistance.apply(
        x["current_position"], x["current_quat"], *args, *bufs, True, None, x["valid_steps"]
    )
    warp_ref.ToolPoseDistance.apply(
        x["current_position"], x["current_quat"], *args, *contiguous, True, None, x["valid_steps"]
    )
    torch.mps.synchronize()
    for full, view, ref in zip(wide, bufs, contiguous):
        assert torch.equal(view.cpu(), ref.cpu())
        assert full[:, :, full.shape[2] // 2 :].abs().sum().item() == 0.0  # 视图之外没被碰
    assert contiguous[0].abs().sum().item() > 0


def _cspace_inputs(gen: torch.Generator) -> dict[str, torch.Tensor]:
    b, h, dof, n_target = 3, 5, 4, 2

    def limits(scale: float) -> torch.Tensor:
        lower = -(torch.rand(dof, generator=gen) + 0.5) * scale
        upper = (torch.rand(dof, generator=gen) + 0.5) * scale
        return torch.stack((lower, upper))

    dof_weight = torch.ones(dof)
    dof_weight[1] = 0.0
    return {
        "pos": torch.randn(b, h, dof, generator=gen) * 1.5,
        "vel": torch.randn(b, h, dof, generator=gen) * 3.0,
        "acc": torch.randn(b, h, dof, generator=gen) * 8.0,
        "jerk": torch.randn(b, h, dof, generator=gen) * 30.0,
        "joint_torque": torch.randn(b, h, dof, generator=gen) * 40.0,
        "state_dt": torch.tensor([0.0, 0.3, 0.8]),
        "target_joint_position": torch.randn(n_target, dof, generator=gen) * 0.5,
        "idxs_target_joint_position": torch.tensor([1, 1, 0], dtype=torch.int32),
        "p_b": limits(1.0),
        "v_b": limits(2.0),
        "a_b": limits(5.0),
        "j_b": limits(20.0),
        "effort_limit": limits(30.0),
        "weight": torch.tensor([3.0, 1.5, 0.8, 0.4, 0.9]),
        "activation_distance": torch.tensor([0.1, 0.05, 0.0, 0.02, 0.1]),
        "squared_l2_regularization_weights": torch.tensor([0.3, 0.2, 0.0, 0.1, 0.05]),
        "cspace_target_weight": torch.tensor([1.3]),
        "cspace_non_terminal_weight_factor": torch.tensor([0.25]),
        "cspace_target_dof_weight": dof_weight,
    }


_CSPACE_PARAM_KEYS = (
    "state_dt",
    "target_joint_position",
    "idxs_target_joint_position",
    "p_b",
    "v_b",
    "a_b",
    "j_b",
    "effort_limit",
    "weight",
    "activation_distance",
    "squared_l2_regularization_weights",
    "cspace_target_weight",
    "cspace_non_terminal_weight_factor",
    "cspace_target_dof_weight",
)


def _run_cspace(inputs, device, *, requires_grad: bool, compute_effort: bool, retime: bool):
    x = {k: v.to(device) for k, v in inputs.items()}
    b, h, dof = x["pos"].shape
    leaves = [
        x[k].clone().requires_grad_(requires_grad)
        for k in ("pos", "vel", "acc", "jerk", "joint_torque")
    ]
    bufs = [torch.full((b, h, dof), 7.0, device=device) for _ in range(6)]
    cost = warp_ref.StateCSpaceFunction.apply(
        *leaves, *(x[k] for k in _CSPACE_PARAM_KEYS), *bufs, retime, retime, True, compute_effort
    )
    return cost, bufs, leaves


@pytest.mark.parametrize("compute_effort", [False, True])
@pytest.mark.parametrize("retime", [False, True])
def test_cspace_state_dispatches_to_metal_and_matches_torch(
    compute_effort: bool, retime: bool
) -> None:
    """mps 上 ``StateCSpaceFunction.forward`` 启动一次 Metal kernel，代价与梯度缓冲与 torch 一致。"""
    inputs = _cspace_inputs(torch.Generator().manual_seed(23))
    before = metal_cost.LAUNCH_COUNTS["cspace"]
    cost, bufs, leaves = _run_cspace(
        inputs, MPS, requires_grad=True, compute_effort=compute_effort, retime=retime
    )
    torch.mps.synchronize()
    assert metal_cost.LAUNCH_COUNTS["cspace"] == before + 1

    expected = forward_cspace_state(
        *(inputs[k] for k in ("pos", "vel", "acc", "jerk", "joint_torque")),
        *(inputs[k] for k in _CSPACE_PARAM_KEYS),
        compute_effort,
        retime,
        retime,
    )
    assert expected[0].abs().sum() > 0
    names = ("cost", "gp", "gv", "ga", "gj", "gtau")
    for name, actual, ref in zip(names, bufs, expected):
        if name == "gtau" and not compute_effort:
            assert torch.all(actual == 7.0)  # 不算力矩时不写力矩梯度缓冲
            continue
        compare(actual.cpu(), ref, name=f"metal.cspace.{name}", gradient=name != "cost")

    cotangent = torch.randn(cost.shape, generator=torch.Generator().manual_seed(14)).to(MPS)
    grads = torch.autograd.grad(cost, leaves, cotangent, allow_unused=True)
    for name, g, ref in zip(names[1:], grads, expected[1:]):
        if g is None:
            assert name == "gtau" and not compute_effort
            continue
        compare(g.cpu(), ref * cotangent.cpu(), name=f"metal.cspace.d_{name}", gradient=True)


def test_cspace_state_keeps_gradient_buffers_without_requires_grad() -> None:
    """输入不需要梯度时，Metal 路径与 Warp 一样不碰梯度缓冲，只写代价。"""
    inputs = _cspace_inputs(torch.Generator().manual_seed(31))
    cost, bufs, _ = _run_cspace(inputs, MPS, requires_grad=False, compute_effort=True, retime=True)
    torch.mps.synchronize()
    assert cost.abs().sum().item() > 0
    for buf in bufs[1:]:
        assert torch.all(buf == 7.0)


def test_cspace_state_clamps_stale_target_index() -> None:
    """目标权重为 0 时越界下标不读越界内存，结果与 cpu torch 实现一致。"""
    inputs = _cspace_inputs(torch.Generator().manual_seed(29))
    inputs["target_joint_position"] = inputs["target_joint_position"][:1].clone()
    inputs["idxs_target_joint_position"] = torch.tensor([0, 1, 3], dtype=torch.int32)
    inputs["cspace_target_weight"] = torch.tensor([0.0])
    cost, _, _ = _run_cspace(inputs, MPS, requires_grad=True, compute_effort=False, retime=False)
    ref, _, _ = _run_cspace(inputs, CPU, requires_grad=True, compute_effort=False, retime=False)
    compare(cost.detach().cpu(), ref.detach(), name="metal.cspace.cost(stale idx)")


def test_env_switch_disables_metal_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_METAL_COST=0`` 时两个 Function 回到 torch 路径，启动计数不变。"""
    monkeypatch.setenv("CANNROBO_METAL_COST", "0")
    assert not metal_cost.should_dispatch(torch.zeros(1, device=MPS))
    before = dict(metal_cost.LAUNCH_COUNTS)
    inputs = _cspace_inputs(torch.Generator().manual_seed(1))
    _run_cspace(inputs, MPS, requires_grad=True, compute_effort=True, retime=False)
    pose = _pose_inputs(torch.Generator().manual_seed(2), num_goalset=2)
    b, h, links, _ = pose["current_position"].shape
    x = {k: v.to(MPS) for k, v in pose.items()}
    warp_ref.ToolPoseDistance.apply(
        x["current_position"],
        x["current_quat"],
        x["goal_position"],
        x["goal_quat"],
        x["idxs_goal"],
        x["position_orientation_weight"],
        x["position_metric"],
        x["rotation_metric"],
        x["pose_tolerance"],
        x["error_frame"],
        *_pose_buffers(b, h, links, MPS),
        True,
        None,
        x["valid_steps"],
    )
    torch.mps.synchronize()
    assert metal_cost.LAUNCH_COUNTS == before
