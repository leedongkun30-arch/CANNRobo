# SPDX-License-Identifier: Apache-2.0
"""``cannrobo.warp_ref`` 与上游 Warp kernel 的数值对齐测试。

参考实现是上游在 **Warp CPU 设备**上跑出的结果（本机 Warp 1.19 只有 cpu 设备）。
每个替代 kernel 都用随机输入分别跑：

1. 上游 ``torch.autograd.Function``（Warp，cpu）；
2. ``warp_ref`` 的 torch 版（cpu）；
3. ``warp_ref`` 的 torch 版（加速设备，输入 ``.to(device)``）；

比对前向输出和反向梯度，容差用 ``golden/compare.py`` 的 ``FORWARD_TOL``/``GRADIENT_TOL``。
这是与参考实现的对齐，不是自洽检查；超出容差先查算法，不放宽容差。

需要安装上游 cuRobo（缺失时报错，不 skip）。参数化的设备档按本机可用性决定
（见 :data:`DEVICE_NAMES`）：cpu 恒有，mps / npu 各看对应后端是否可用。
npu 一档会走到 ``warp_ref`` 各模块的 PyPTO-Pro 分派（``CANNROBO_PYPTO=0`` 可关掉，
此时同一档退回 npu 上的纯 torch 实现，判据和容差不变）。
上游的 Warp 原类通过替代类上的 ``_cannrobo_original`` 或模块原符号拿到，所以即使同一
进程里 ``compat.patch_warp_kernels`` 已经打过补丁，这里对照的仍是 Warp 版。
"""

from __future__ import annotations

import importlib

import pytest
import torch

from cannrobo import warp_ref
from cannrobo.golden.compare import compare

CPU = torch.device("cpu")


def _npu_available() -> bool:
    """npu 是 torch 的 privateuse1 后端，只有 ``import torch_npu`` 之后才注册。"""
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pass
    npu = getattr(torch, "npu", None)
    return npu is not None and npu.is_available()


def _device_names() -> tuple[str, ...]:
    names = ["cpu"]
    if torch.backends.mps.is_available():
        names.append("mps")
    if _npu_available():
        names.append("npu")
    return tuple(names)


#: 参数化的设备档：cpu 恒有，mps / npu 按可用性加入（oracle 始终是 Warp cpu）。
DEVICE_NAMES = _device_names()


@pytest.fixture(scope="module", autouse=True)
def _init_warp() -> None:
    """上游部分 Function 的前向不调用 ``init_warp``，这里统一初始化 Warp（只有 cpu 设备）。

    另外：Warp cpu 默认把 tiled launch 的 ``block_dim`` 压成 1，上游碰撞 tile kernel 会只查
    每个状态的第 0 个球，参考值就是错的；这里和 compat 一样打开多 lane 执行。碰撞 Function 的
    前向还会查 ``torch.cuda.get_device_properties`` 选 block 宽度，给它注入 launch 策略代理。

    有 npu 档时还要补上 :func:`compat.apply` 在昇腾上打的 uint32 补丁：上游各障碍存储的
    ``__post_init__`` 用 ``torch.ones_like(..., dtype=torch.uint32)`` 分配 ``obstacle_layers``，
    而昇腾的 ``aclnnInplaceFillScalar`` 的 dtype 支持表里没有 ``DT_UINT32``。这和
    ``install("ascend")`` 走的是同一条 compat 入口，没有放宽任何判据；没有 npu 的机器上
    （本地 Mac）这段不执行，cpu/mps 两档的行为与之前完全一致。
    """
    import warp as wp

    from cannrobo import compat

    compat.enable_warp_cpu_blocks()
    wp.init()
    compat.patch_module_torch_namespace(
        "curobo._src.geom.collision.wp_autograd", "test", compat.NON_CUDA_LAUNCH_POLICY_SM_COUNT
    )
    if "npu" in DEVICE_NAMES:
        for name, (reason, dtype_checked) in compat.UINT32_ONES_MODULES.items():
            compat.patch_module_uint32_ones(name, reason, dtype_checked)


def _device(name: str) -> torch.device:
    if name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("本机没有 MPS，跳过 mps 一组（cpu 一组仍对齐 Warp）")
    # npu 带下标：上游有若干处严格的 device 相等比较，``npu`` != ``npu:0``。
    return torch.device(name, 0) if name == "npu" else torch.device(name)


def _oracle(module_name: str, symbol: str):
    """拿到上游的 Warp 版符号；若已被 compat 替换，则从替代类的记录里取原类。"""
    current = getattr(importlib.import_module(module_name), symbol)
    original = getattr(current, "_cannrobo_original", None)
    return current if original is None else original


def _to(device: torch.device, *tensors: torch.Tensor) -> list[torch.Tensor]:
    return [t.detach().to(device) for t in tensors]


def _random_quat(gen: torch.Generator, *shape: int, scale: bool = False) -> torch.Tensor:
    q = torch.randn(*shape, 4, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True)
    if scale:
        q = q * (0.8 + 0.4 * torch.rand(*shape, 1, generator=gen))
    return q


def _check(actual: torch.Tensor, expected: torch.Tensor, name: str, gradient: bool = False) -> None:
    compare(actual.detach().cpu(), expected.detach().cpu(), name=name, gradient=gradient)


# ---------------------------------------------------------------------------
# geom/transform.py
# ---------------------------------------------------------------------------


def _run_transform(
    fn_cls, device: torch.device, inputs: list[torch.Tensor], n_extra: int, backward: bool = True
):
    """跑 ``fn_cls.apply(*inputs, None * n_extra)``，返回输出和对每个输入的梯度。

    ``backward=False`` 时只跑前向（输入不带 grad），梯度返回空列表。
    """
    leaves = [t.to(device).requires_grad_(backward) for t in inputs]
    outputs = fn_cls.apply(*leaves, *([None] * n_extra))
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    if not backward:
        return [o.detach() for o in outputs], []
    gen = torch.Generator().manual_seed(7)
    cotangents = [torch.randn(o.shape, generator=gen).to(device) for o in outputs]
    grads = torch.autograd.grad(outputs, leaves, cotangents, allow_unused=True)
    grads = [torch.zeros_like(leaf) if g is None else g for leaf, g in zip(leaves, grads)]
    return [o.detach() for o in outputs], grads


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("scaled", [False, True])
def test_batch_transform_pose_matches_warp(device_name: str, scaled: bool) -> None:
    """``BatchTransformPose``：前向两个输出 + 四个输入的梯度都要对上 Warp。"""
    device = _device(device_name)
    gen = torch.Generator().manual_seed(1)
    b = 37
    inputs = [
        torch.randn(b, 3, generator=gen),
        _random_quat(gen, b, scale=scaled),
        torch.randn(b, 3, generator=gen),
        _random_quat(gen, b, scale=scaled),
    ]
    ref_out, ref_grad = _run_transform(
        _oracle("curobo._src.geom.transform", "BatchTransformPose"), CPU, inputs, 6
    )
    out, grad = _run_transform(warp_ref.BatchTransformPose, device, inputs, 6)
    for name, a, e in zip(("position", "quaternion"), out, ref_out):
        _check(a, e, f"BatchTransformPose.{name}")
    for name, a, e in zip(("d_p1", "d_q1", "d_p2", "d_q2"), grad, ref_grad):
        _check(a, e, f"BatchTransformPose.{name}", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
def test_transform_pose_matches_warp(device_name: str) -> None:
    """``TransformPose``（单位姿左乘一批）：前向对上 Warp；

    上游该类的反向误用了逐元素 kernel（对 ``(1, 3)`` 的输入按 batch 维启动，Warp CPU
    不做越界检查，会读写越界甚至让进程崩溃），所以**不跑上游的反向**；反向改用
    ``BatchTransformPose`` 的 Warp 伴随做参考：把单个位姿扩展成一批后，对它的梯度等于
    逐元素梯度沿 batch 求和。
    """
    device = _device(device_name)
    gen = torch.Generator().manual_seed(2)
    b = 23
    p1 = torch.randn(1, 3, generator=gen)
    q1 = _random_quat(gen, 1)
    p2 = torch.randn(b, 3, generator=gen)
    q2 = _random_quat(gen, b)

    ref_out, _ = _run_transform(
        _oracle("curobo._src.geom.transform", "TransformPose"),
        CPU,
        [p1, q1, p2, q2],
        6,
        backward=False,
    )
    out, grad = _run_transform(warp_ref.TransformPose, device, [p1, q1, p2, q2], 6)
    for name, a, e in zip(("position", "quaternion"), out, ref_out):
        _check(a, e, f"TransformPose.{name}")

    expanded = [p1.expand(b, 3).contiguous(), q1.expand(b, 4).contiguous(), p2, q2]
    _, ref_grad = _run_transform(
        _oracle("curobo._src.geom.transform", "BatchTransformPose"), CPU, expanded, 6
    )
    _check(grad[0], ref_grad[0].sum(0, keepdim=True), "TransformPose.d_p1", gradient=True)
    _check(grad[1], ref_grad[1].sum(0, keepdim=True), "TransformPose.d_q1", gradient=True)
    _check(grad[2], ref_grad[2], "TransformPose.d_p2", gradient=True)
    _check(grad[3], ref_grad[3], "TransformPose.d_q2", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("scaled", [False, True])
def test_pose_inverse_matches_warp(device_name: str, scaled: bool) -> None:
    """``PoseInverse``：前向 + 梯度。"""
    device = _device(device_name)
    gen = torch.Generator().manual_seed(3)
    b = 41
    inputs = [torch.randn(b, 3, generator=gen), _random_quat(gen, b, scale=scaled)]
    ref_out, ref_grad = _run_transform(
        _oracle("curobo._src.geom.transform", "PoseInverse"), CPU, inputs, 4
    )
    out, grad = _run_transform(warp_ref.PoseInverse, device, inputs, 4)
    for name, a, e in zip(("position", "quaternion"), out, ref_out):
        _check(a, e, f"PoseInverse.{name}")
    for name, a, e in zip(("d_p", "d_q"), grad, ref_grad):
        _check(a, e, f"PoseInverse.{name}", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("scaled", [False, True])
def test_quat_to_matrix_matches_warp(device_name: str, scaled: bool) -> None:
    """``QuatToMatrix``：前向 + 梯度（Warp 不归一化四元数，缩放过的也要一致）。"""
    device = _device(device_name)
    gen = torch.Generator().manual_seed(4)
    inputs = [_random_quat(gen, 53, scale=scaled)]
    ref_out, ref_grad = _run_transform(
        _oracle("curobo._src.geom.transform", "QuatToMatrix"), CPU, inputs, 2
    )
    out, grad = _run_transform(warp_ref.QuatToMatrix, device, inputs, 2)
    _check(out[0], ref_out[0], "QuatToMatrix.matrix")
    _check(grad[0], ref_grad[0], "QuatToMatrix.d_q", gradient=True)


# ---------------------------------------------------------------------------
# cost/wp_tool_pose.py: goalset_pose_distance
# ---------------------------------------------------------------------------


def _psd(gen: torch.Generator, *shape: int) -> torch.Tensor:
    a = torch.randn(*shape, 3, 3, generator=gen)
    return a @ a.transpose(-1, -2)


def _pose_distance_inputs(
    gen: torch.Generator, num_goalset: int, goal_horizon_full: bool, scaled_quat: bool
) -> dict[str, torch.Tensor]:
    b, h, links, goals = 3, 4, 2, 5
    gh = h if goal_horizon_full else 1
    position_metric = _psd(gen, 2 * links)
    rotation_metric = _psd(gen, 2 * links)
    position_metric[1] = 0.0  # 末步第二个 link 只有旋转项
    rotation_metric[2] = 0.0  # 中间步第一个 link 只有位置项
    position_metric[links + 1] = 0.0  # 中间步第二个 link 迹为 0 -> 整条清零
    rotation_metric[links + 1] = 0.0
    tolerance = torch.rand(2 * links, 2, generator=gen) * 0.3
    tolerance[0, 0] = 0.0
    valid_steps = torch.tensor([h, h - 1, 1], dtype=torch.int32)
    return {
        "current_position": torch.randn(b, h, links, 3, generator=gen),
        "current_quat": _random_quat(gen, b, h, links, scale=scaled_quat),
        "goal_position": torch.randn(goals, gh, links, num_goalset, 3, generator=gen),
        "goal_quat": _random_quat(gen, goals, gh, links, num_goalset),
        "idxs_goal": torch.tensor([[4], [0], [2]], dtype=torch.int32),
        "valid_steps": valid_steps,
        "position_orientation_weight": torch.tensor([1.7, 0.6]),
        "position_metric": position_metric,
        "rotation_metric": rotation_metric,
        "pose_tolerance": tolerance,
        "error_frame": torch.tensor([1, 0], dtype=torch.int32),  # GOAL, WORLD
    }


def _run_pose_distance(fn_cls, device, inputs, num_goalset: int, use_grad_input: bool):
    """跑 ``ToolPoseDistance.apply``，返回 ``(前向输出, 梯度缓冲, 反向梯度)``。"""
    x = {k: v.to(device) for k, v in inputs.items()}
    b, h, links, _ = x["current_position"].shape
    f = {"device": device, "dtype": torch.float32}
    bufs = {
        "out_distance": torch.zeros(b, h, 2 * links, **f),
        "out_position_distance": torch.zeros(b, h, links, **f),
        "out_rotation_distance": torch.zeros(b, h, links, **f),
        "out_position_gradient": torch.zeros(b, h, links, 3, **f),
        "out_rotation_gradient": torch.zeros(b, h, links, 4, **f),
        "out_goalset_idx": torch.zeros(b, h, links, device=device, dtype=torch.int32),
    }
    from cannrobo._src.cost.wp_tool_pose import create_goalset_pose_distance_kernel_with_constants

    kernel = create_goalset_pose_distance_kernel_with_constants(num_goalset)
    cur_p = x["current_position"].clone().requires_grad_(True)
    cur_q = x["current_quat"].clone().requires_grad_(True)
    outputs = fn_cls.apply(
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
        *bufs.values(),
        use_grad_input,
        kernel,
        x["valid_steps"],
    )
    gen = torch.Generator().manual_seed(11)
    cotangent = torch.randn(outputs[0].shape, generator=gen).to(device)
    g_p, g_q = torch.autograd.grad(outputs[0], (cur_p, cur_q), cotangent)
    return (
        [o.detach() for o in outputs],
        [bufs["out_position_gradient"], bufs["out_rotation_gradient"]],
        [g_p, g_q],
    )


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("num_goalset", [1, 3])
@pytest.mark.parametrize("goal_horizon_full", [False, True])
@pytest.mark.parametrize("use_grad_input", [True, False])
def test_goalset_pose_distance_matches_warp(
    device_name: str, num_goalset: int, goal_horizon_full: bool, use_grad_input: bool
) -> None:
    """``ToolPoseDistance``：代价/距离/goalset 下标、解析梯度缓冲、反向梯度都对上 Warp。

    用例覆盖：GOAL 与 WORLD 两种误差坐标系、``valid_steps`` 截断、只有位置或只有旋转
    的度量、迹为 0 的整条清零、容差为 0 与非 0、goalset 取最小。
    """
    device = _device(device_name)
    gen = torch.Generator().manual_seed(5)
    inputs = _pose_distance_inputs(gen, num_goalset, goal_horizon_full, scaled_quat=False)
    oracle = _oracle("curobo._src.cost.wp_tool_pose", "ToolPoseDistance")
    ref_out, ref_buf, ref_grad = _run_pose_distance(
        oracle, CPU, inputs, num_goalset, use_grad_input
    )
    out, buf, grad = _run_pose_distance(
        warp_ref.ToolPoseDistance, device, inputs, num_goalset, use_grad_input
    )

    names = ("distance", "position_distance", "rotation_distance", "goalset_idx")
    for name, a, e in zip(names, out, ref_out):
        if name == "goalset_idx":
            assert torch.equal(a.cpu(), e.cpu()), "goalset 下标与 Warp 不一致"
        else:
            _check(a, e, f"ToolPoseDistance.{name}")
    # 至少要有活跃项，否则这个用例什么都没测到。
    assert ref_out[0].abs().sum() > 0
    assert (ref_out[3] > 0).any() or num_goalset == 1
    for name, a, e in zip(("position_gradient", "rotation_gradient"), buf, ref_buf):
        _check(a, e, f"ToolPoseDistance.{name}", gradient=True)
    for name, a, e in zip(("d_position", "d_quaternion"), grad, ref_grad):
        _check(a, e, f"ToolPoseDistance.{name}", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
def test_goalset_pose_distance_scaled_quaternion_matches_warp(device_name: str) -> None:
    """当前四元数未归一化时（``q·q != 1``），四元数 cotangent 的归一化分母也要与 Warp 一致。"""
    device = _device(device_name)
    gen = torch.Generator().manual_seed(6)
    inputs = _pose_distance_inputs(gen, 2, True, scaled_quat=True)
    oracle = _oracle("curobo._src.cost.wp_tool_pose", "ToolPoseDistance")
    ref_out, ref_buf, _ = _run_pose_distance(oracle, CPU, inputs, 2, True)
    out, buf, _ = _run_pose_distance(warp_ref.ToolPoseDistance, device, inputs, 2, True)
    _check(out[0], ref_out[0], "ToolPoseDistance.distance(scaled)")
    _check(buf[1], ref_buf[1], "ToolPoseDistance.rotation_gradient(scaled)", gradient=True)


# ---------------------------------------------------------------------------
# cost/wp_cspace_position.py: forward_cspace_position
# ---------------------------------------------------------------------------


def _cspace_inputs(gen: torch.Generator, target_weight: float) -> dict[str, torch.Tensor]:
    b, h, dof, n_state = 4, 5, 6, 3
    lower = -torch.rand(dof, generator=gen) - 1.0
    upper = torch.rand(dof, generator=gen) + 1.0
    dof_weight = torch.ones(dof)
    dof_weight[2] = 0.0
    dof_weight[3] = 2.5
    return {
        # 位置范围故意大于关节限，保证一部分越界
        "pos": torch.randn(b, h, dof, generator=gen) * 1.5,
        "joint_torque": torch.randn(b, h, dof, generator=gen) * 60.0,
        "target_joint_position": torch.randn(n_state, dof, generator=gen) * 0.5,
        "idxs_target_joint_position": torch.tensor([2, 0, 1, 1], dtype=torch.int32),
        "p_l": torch.stack((lower, upper)),
        "effort_limit": torch.stack((-torch.full((dof,), 50.0), torch.full((dof,), 50.0))),
        "weight": torch.tensor([3.0, 0.7]),
        "activation_distance": torch.tensor([0.1, 0.05]),
        "cspace_target_weight": torch.tensor([target_weight]),
        "cspace_target_dof_weight": dof_weight,
        "squared_l2_regularization_weight": torch.tensor([0.4, 0.2]),
        "current_position": torch.randn(n_state, dof, generator=gen) * 0.5,
        "current_velocity": torch.randn(n_state, dof, generator=gen),
        "idxs_current_state": torch.tensor([1, 2, 0, 2], dtype=torch.int32),
        "v_b": torch.stack((-torch.full((dof,), 2.0), torch.full((dof,), 2.0))),
        # 第 0 个状态 dt=0 -> 对应 batch 不做速度收紧与正则
        "state_dt": torch.tensor([0.0, 0.5, 0.2]),
    }


def _run_cspace(fn_cls, device, inputs, use_grad_input: bool, compute_effort: bool):
    x = {k: v.to(device) for k, v in inputs.items()}
    b, h, dof = x["pos"].shape
    pos = x["pos"].clone().requires_grad_(True)
    tau = x["joint_torque"].clone().requires_grad_(True)
    out_cost = torch.zeros(b, h, dof, device=device)
    out_gp = torch.zeros(b, h, dof, device=device)
    out_gtau = torch.zeros(b, h, dof, device=device)
    cost = fn_cls.apply(
        pos,
        tau,
        x["target_joint_position"],
        x["idxs_target_joint_position"],
        x["p_l"],
        x["effort_limit"],
        x["weight"],
        x["activation_distance"],
        x["cspace_target_weight"],
        x["cspace_target_dof_weight"],
        x["squared_l2_regularization_weight"],
        x["current_position"],
        x["current_velocity"],
        x["idxs_current_state"],
        x["v_b"],
        x["state_dt"],
        out_cost,
        out_gp,
        out_gtau,
        use_grad_input,
        compute_effort,
    )
    gen = torch.Generator().manual_seed(12)
    cotangent = torch.randn(cost.shape, generator=gen).to(device)
    g_pos, g_tau = torch.autograd.grad(cost, (pos, tau), cotangent, allow_unused=True)
    g_tau = torch.zeros_like(tau) if g_tau is None else g_tau
    return cost.detach(), [out_gp, out_gtau], [g_pos, g_tau]


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("compute_effort", [False, True])
@pytest.mark.parametrize("use_grad_input", [True, False])
@pytest.mark.parametrize("target_weight", [0.0, 1.3])
def test_cspace_position_matches_warp(
    device_name: str, compute_effort: bool, use_grad_input: bool, target_weight: float
) -> None:
    """``PositionCSpaceFunction``：代价、两个梯度缓冲、反向梯度都对上 Warp。

    用例覆盖：位置越界、dt=0 与 dt>0（速度收紧 + 速度/加速度正则）、力矩项开关、
    目标项开关及每关节权重为 0。
    """
    device = _device(device_name)
    gen = torch.Generator().manual_seed(8)
    inputs = _cspace_inputs(gen, target_weight)
    oracle = _oracle("curobo._src.cost.wp_cspace_position", "PositionCSpaceFunction")
    ref_cost, ref_buf, ref_grad = _run_cspace(oracle, CPU, inputs, use_grad_input, compute_effort)
    cost, buf, grad = _run_cspace(
        warp_ref.PositionCSpaceFunction, device, inputs, use_grad_input, compute_effort
    )
    assert ref_cost.abs().sum() > 0
    _check(cost, ref_cost, "PositionCSpaceFunction.cost")
    _check(buf[0], ref_buf[0], "PositionCSpaceFunction.out_gp", gradient=True)
    _check(buf[1], ref_buf[1], "PositionCSpaceFunction.out_gtau", gradient=True)
    _check(grad[0], ref_grad[0], "PositionCSpaceFunction.d_pos", gradient=True)
    _check(grad[1], ref_grad[1], "PositionCSpaceFunction.d_tau", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
def test_cspace_position_ignores_stale_target_index_when_weight_zero(device_name: str) -> None:
    """目标权重为 0 时，越界的 ``idxs_target_joint_position`` 不影响结果，且对上 Warp。

    上游 kernel 只在 ``cspace_target_weight > 0`` 时读目标，权重为 0 时越界下标是合法输入
    （``BatchMotionPlanner`` 预热 c-space 规划时就是这样）；torch 版必须钳住下标而不是越界。
    """
    device = _device(device_name)
    inputs = _cspace_inputs(torch.Generator().manual_seed(9), 0.0)
    inputs["target_joint_position"] = inputs["target_joint_position"][:1].clone()
    inputs["idxs_target_joint_position"] = torch.tensor([0, 2, 1, 5], dtype=torch.int32)
    oracle = _oracle("curobo._src.cost.wp_cspace_position", "PositionCSpaceFunction")
    ref_cost, ref_buf, ref_grad = _run_cspace(oracle, CPU, inputs, True, False)
    cost, buf, grad = _run_cspace(warp_ref.PositionCSpaceFunction, device, inputs, True, False)
    assert ref_cost.abs().sum() > 0
    _check(cost, ref_cost, "PositionCSpaceFunction.cost(stale target idx)")
    _check(buf[0], ref_buf[0], "PositionCSpaceFunction.out_gp(stale target idx)", gradient=True)
    _check(grad[0], ref_grad[0], "PositionCSpaceFunction.d_pos(stale target idx)", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("compute_effort", [False, True])
def test_cspace_position_batch_with_single_current_state_matches_warp(
    device_name: str, compute_effort: bool
) -> None:
    """batch > 1 而 ``current_position`` 只有 1 行、``idxs_current_state`` 取到问题序号时对上 Warp。

    批量 IK（``max_batch_size > 1``）就是这种输入：``dt`` 对越界的下标为 0，上游 kernel 此时不读
    ``current_position[cur_id]``；下标 0 的 batch ``dt > 0``，要走速度收紧与速度/加速度正则。
    torch 版必须钳住下标而不是越界（mps 上越界是异步报错，位置具有误导性）。
    """
    device = _device(device_name)
    inputs = _cspace_inputs(torch.Generator().manual_seed(11), 1.3)
    inputs["current_position"] = inputs["current_position"][:1].clone()
    inputs["current_velocity"] = inputs["current_velocity"][:1].clone()
    inputs["idxs_current_state"] = torch.tensor([0, 3, 1, 2], dtype=torch.int32)
    inputs["state_dt"] = torch.tensor([0.5, 0.0, 0.0, 0.0])
    oracle = _oracle("curobo._src.cost.wp_cspace_position", "PositionCSpaceFunction")
    ref_cost, ref_buf, ref_grad = _run_cspace(oracle, CPU, inputs, True, compute_effort)
    cost, buf, grad = _run_cspace(
        warp_ref.PositionCSpaceFunction, device, inputs, True, compute_effort
    )
    assert ref_cost.abs().sum() > 0
    _check(cost, ref_cost, "PositionCSpaceFunction.cost(batch, 1 current state)")
    _check(
        buf[0], ref_buf[0], "PositionCSpaceFunction.out_gp(batch, 1 current state)", gradient=True
    )
    _check(
        buf[1], ref_buf[1], "PositionCSpaceFunction.out_gtau(batch, 1 current state)", gradient=True
    )
    _check(
        grad[0], ref_grad[0], "PositionCSpaceFunction.d_pos(batch, 1 current state)", gradient=True
    )


# ---------------------------------------------------------------------------
# optim/util/levenberg_marquardt_step.py: _lm_solve_tiled
# ---------------------------------------------------------------------------


def _run_lm(step_cls, device, jac, jt_err, lam, q_in):
    from cannrobo._src.optim.util.levenberg_marquardt_step import LevenbergMarquardtState

    n, r, d = jac.shape
    jac, jt_err, lam, q_in = _to(device, jac, jt_err, lam, q_in)
    q_out = torch.zeros(n, d, device=device)
    pred = torch.zeros(n, device=device)
    state = LevenbergMarquardtState(
        jacobian=jac,
        jTerror=jt_err,
        lambda_damping=lam,
        joint_position_in=q_in,
        joint_position_out=q_out,
        pred_reduction=pred,
    )
    out_q, out_pred = step_cls(d, r, tile_threads=64)(state)
    assert out_q is q_out and out_pred is pred, "结果必须就地写进 state 的输出缓冲"
    return out_q.detach(), out_pred.detach()


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("n_res,dof", [(7, 7), (13, 7), (18, 12)])
def test_lm_step_matches_warp(device_name: str, n_res: int, dof: int) -> None:
    """``LevenbergMarquardtStep``（无反向）：新关节位置与预测下降量都对上 Warp tile kernel。

    阻尼从 1e-3 到 1e3 跨量级取值。残差数 >= 自由度（seed IK 里 ``joint_limit_weight>0``
    时恒成立）保证 ``J^T J`` 满秩；残差数 < 自由度时 ``J^T J`` 奇异、λ=1e-3 下条件数 ~1e6，
    MPS 与 CPU 的 fp32 Cholesky 舍入差被放大到 ~1e-4 相对误差，那不是算法差异，
    也不是 seed IK 会进入的区间，所以不作为对齐用例。
    """
    device = _device(device_name)
    gen = torch.Generator().manual_seed(9)
    n = 16
    jac = torch.randn(n, n_res, dof, generator=gen)
    jt_err = torch.randn(n, dof, generator=gen)
    lam = torch.logspace(-3, 3, n)
    q_in = torch.randn(n, dof, generator=gen)
    oracle = _oracle("curobo._src.optim.util.levenberg_marquardt_step", "LevenbergMarquardtStep")
    ref_q, ref_pred = _run_lm(oracle, CPU, jac, jt_err, lam, q_in)
    out_q, out_pred = _run_lm(warp_ref.LevenbergMarquardtStep, device, jac, jt_err, lam, q_in)
    _check(out_q, ref_q, "LevenbergMarquardtStep.joint_position_out")
    _check(out_pred, ref_pred, "LevenbergMarquardtStep.pred_reduction")


# ---------------------------------------------------------------------------
# trajectory/wp_pose_reference.py: _sample_pose_reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("padding", [0, 1])
def test_sample_pose_reference_matches_warp(device_name: str, padding: int) -> None:
    """``sample_pose_reference``（无反向）：线性位置与 SLERP 四元数都对上 Warp。

    进度覆盖 <0、>1、NaN、恰好落在路点上和区间末尾；路线下标乱序；两路点四元数有点积为负的对。
    """
    device = _device(device_name)
    gen = torch.Generator().manual_seed(21)
    goals, horizon, links, goalset = 3, 7, 2, 2
    lanes, samples = 4, 6
    position = torch.randn(goals, horizon, links, goalset, 3, generator=gen)
    quaternion = _random_quat(gen, goals, horizon, links, goalset)
    quaternion[1, 3] = -quaternion[1, 3]  # 制造点积为负的相邻对
    progress = torch.rand(lanes, samples, generator=gen)
    progress[0, 0] = -0.3
    progress[0, 1] = 1.7
    progress[1, 0] = float("nan")
    progress[1, 1] = 1.0
    progress[2, 0] = 0.0
    progress[2, 1] = 0.5
    routes = torch.tensor([2, 0, 1, 0], dtype=torch.int32)

    def run(fn, dev):
        args = [t.to(dev) for t in (position, quaternion, progress, routes)]
        out_p = torch.zeros(lanes, samples, links, goalset, 3, device=dev)
        out_q = torch.zeros(lanes, samples, links, goalset, 4, device=dev)
        fn(*args, out_p, out_q, padding)
        return out_p, out_q

    ref_p, ref_q = run(
        _oracle("curobo._src.trajectory.wp_pose_reference", "sample_pose_reference"), CPU
    )
    out_p, out_q = run(warp_ref.sample_pose_reference, device)
    assert torch.isfinite(ref_p).all() and torch.isfinite(ref_q).all()
    _check(out_p, ref_p, "sample_pose_reference.position")
    _check(out_q, ref_q, "sample_pose_reference.quaternion")


# ---------------------------------------------------------------------------
# cost/wp_torch_cspace_dist.py: forward_l2_warp
# ---------------------------------------------------------------------------


def _run_l2(fn_cls, device, inputs, use_grad_input: bool):
    x = {k: v.to(device) for k, v in inputs.items()}
    b, h, dof = x["pos"].shape
    pos = x["pos"].clone().requires_grad_(True)
    # 预填哨兵值：权重为 0 的元素 kernel 不写缓冲，哨兵必须原样保留。
    out_cost = torch.full((b, h, dof), 7.0, device=device)
    out_gp = torch.full((b, h, dof), 7.0, device=device)
    cost = fn_cls.apply(
        pos,
        x["target"],
        x["target_idx"],
        x["weight"],
        x["terminal_dof_weight"],
        x["non_terminal_dof_weight"],
        out_cost,
        out_gp,
        use_grad_input,
    )
    cotangent = torch.randn(cost.shape, generator=torch.Generator().manual_seed(13)).to(device)
    (g_pos,) = torch.autograd.grad(cost, (pos,), cotangent)
    return cost.detach(), out_cost, out_gp, g_pos


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("use_grad_input", [True, False])
def test_l2_dist_matches_warp(device_name: str, use_grad_input: bool) -> None:
    """``L2DistFunction``：代价、两个缓冲（含权重为 0 处不写入的语义）、反向梯度都对上 Warp。"""
    device = _device(device_name)
    gen = torch.Generator().manual_seed(22)
    b, h, dof, n_target = 3, 4, 5, 2
    terminal = torch.rand(dof, generator=gen) + 0.5
    terminal[1] = 0.0
    non_terminal = torch.rand(dof, generator=gen)
    non_terminal[3] = 0.0
    inputs = {
        "pos": torch.randn(b, h, dof, generator=gen),
        "target": torch.randn(n_target, dof, generator=gen),
        "target_idx": torch.tensor([1, 0, 1], dtype=torch.int32),
        "weight": torch.tensor([2.5]),
        "terminal_dof_weight": terminal,
        "non_terminal_dof_weight": non_terminal,
    }
    oracle = _oracle("curobo._src.cost.wp_torch_cspace_dist", "L2DistFunction")
    ref = _run_l2(oracle, CPU, inputs, use_grad_input)
    out = _run_l2(warp_ref.L2DistFunction, device, inputs, use_grad_input)
    assert (ref[1] == 7.0).any(), "用例应包含权重为 0、缓冲不被写入的元素"
    _check(out[0], ref[0], "L2DistFunction.cost")
    _check(out[1], ref[1], "L2DistFunction.out_cost_dof")
    _check(out[2], ref[2], "L2DistFunction.out_gp", gradient=True)
    _check(out[3], ref[3], "L2DistFunction.d_pos", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
def test_l2_dist_ignores_stale_target_index_when_weight_zero(device_name: str) -> None:
    """权重为 0 时，越界的 ``target_idx`` 不影响结果（上游 kernel 此时不读目标），且对上 Warp。"""
    device = _device(device_name)
    gen = torch.Generator().manual_seed(24)
    b, h, dof = 3, 4, 5
    inputs = {
        "pos": torch.randn(b, h, dof, generator=gen),
        "target": torch.randn(1, dof, generator=gen),
        "target_idx": torch.tensor([0, 2, 1], dtype=torch.int32),  # 只有 1 行目标，2、1 越界
        "weight": torch.tensor([0.0]),
        "terminal_dof_weight": torch.rand(dof, generator=gen) + 0.5,
        "non_terminal_dof_weight": torch.rand(dof, generator=gen) + 0.5,
    }
    oracle = _oracle("curobo._src.cost.wp_torch_cspace_dist", "L2DistFunction")
    ref = _run_l2(oracle, CPU, inputs, True)
    out = _run_l2(warp_ref.L2DistFunction, device, inputs, True)
    assert (ref[1] == 7.0).all(), "权重为 0 时缓冲应原样保留哨兵"
    _check(out[0], ref[0], "L2DistFunction.cost(stale target idx)")
    _check(out[1], ref[1], "L2DistFunction.out_cost_dof(stale target idx)")
    _check(out[2], ref[2], "L2DistFunction.out_gp(stale target idx)", gradient=True)
    _check(out[3], ref[3], "L2DistFunction.d_pos(stale target idx)", gradient=True)


# ---------------------------------------------------------------------------
# cost/wp_cspace_state.py: forward_cspace_state_warp
# ---------------------------------------------------------------------------


def _cspace_state_inputs(gen: torch.Generator) -> dict[str, torch.Tensor]:
    b, h, dof, n_target = 3, 5, 4, 2

    def limits(scale: float) -> torch.Tensor:
        lower = -(torch.rand(dof, generator=gen) + 0.5) * scale
        upper = (torch.rand(dof, generator=gen) + 0.5) * scale
        return torch.stack((lower, upper))

    dof_weight = torch.ones(dof)
    dof_weight[1] = 0.0
    dof_weight[2] = 1.7
    return {
        # 幅值故意超过各自的限，保证一部分越界
        "pos": torch.randn(b, h, dof, generator=gen) * 1.5,
        "vel": torch.randn(b, h, dof, generator=gen) * 3.0,
        "acc": torch.randn(b, h, dof, generator=gen) * 8.0,
        "jerk": torch.randn(b, h, dof, generator=gen) * 30.0,
        "joint_torque": torch.randn(b, h, dof, generator=gen) * 40.0,
        # 第 0 个 batch dt=0：retime 后速度/加速度/加加速度项权重为 0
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


def _run_cspace_state(fn_cls, device, inputs, flags: dict[str, bool]):
    x = {k: v.to(device) for k, v in inputs.items()}
    b, h, dof = x["pos"].shape
    leaves = [
        x[k].clone().requires_grad_(True) for k in ("pos", "vel", "acc", "jerk", "joint_torque")
    ]
    bufs = [torch.full((b, h, dof), 7.0, device=device) for _ in range(6)]
    cost = fn_cls.apply(
        *leaves,
        x["state_dt"],
        x["target_joint_position"],
        x["idxs_target_joint_position"],
        x["p_b"],
        x["v_b"],
        x["a_b"],
        x["j_b"],
        x["effort_limit"],
        x["weight"],
        x["activation_distance"],
        x["squared_l2_regularization_weights"],
        x["cspace_target_weight"],
        x["cspace_non_terminal_weight_factor"],
        x["cspace_target_dof_weight"],
        *bufs,
        flags["retime_weights"],
        flags["retime_regularization_weights"],
        flags["use_grad_input"],
        flags["compute_effort"],
    )
    cotangent = torch.randn(cost.shape, generator=torch.Generator().manual_seed(14)).to(device)
    grads = torch.autograd.grad(cost, leaves, cotangent, allow_unused=True)
    grads = [torch.zeros_like(leaf) if g is None else g for leaf, g in zip(leaves, grads)]
    return cost.detach(), bufs, grads


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("compute_effort", [False, True])
@pytest.mark.parametrize("retime", [False, True])
@pytest.mark.parametrize("use_grad_input", [True, False])
def test_cspace_state_matches_warp(
    device_name: str, compute_effort: bool, retime: bool, use_grad_input: bool
) -> None:
    """``StateCSpaceFunction``：代价、六个缓冲、五个输入的反向梯度都对上 Warp。

    用例覆盖：五组限各有越界、``activation_distance`` 为 0 与非 0、dt=0 与 dt>0 的 retime、
    目标项的非末步衰减与每关节权重为 0、正则权重为 0、力矩项与能量正则开关。
    """
    device = _device(device_name)
    inputs = _cspace_state_inputs(torch.Generator().manual_seed(23))
    flags = {
        "retime_weights": retime,
        "retime_regularization_weights": retime,
        "use_grad_input": use_grad_input,
        "compute_effort": compute_effort,
    }
    oracle = _oracle("curobo._src.cost.wp_cspace_state", "StateCSpaceFunction")
    ref_cost, ref_bufs, ref_grads = _run_cspace_state(oracle, CPU, inputs, flags)
    cost, bufs, grads = _run_cspace_state(warp_ref.StateCSpaceFunction, device, inputs, flags)
    assert ref_cost.abs().sum() > 0
    _check(cost, ref_cost, "StateCSpaceFunction.cost")
    names = ("out_cost", "out_gp", "out_gv", "out_ga", "out_gj", "out_gtau")
    for name, a, e in zip(names, bufs, ref_bufs):
        _check(a, e, f"StateCSpaceFunction.{name}", gradient=name != "out_cost")
    for name, a, e in zip(("d_pos", "d_vel", "d_acc", "d_jerk", "d_tau"), grads, ref_grads):
        _check(a, e, f"StateCSpaceFunction.{name}", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
def test_cspace_state_ignores_stale_target_index_when_weight_zero(device_name: str) -> None:
    """目标权重为 0 时，越界的 ``idxs_target_joint_position`` 不影响结果，且对上 Warp。

    上游 kernel 只在 ``cspace_target_weight > 0`` 时读目标，所以权重为 0 时传过期/越界下标是
    合法输入（``BatchMotionPlanner`` 预热 c-space 规划时就是 1 行目标 + pose 规划留下的下标）。
    torch 版无条件 gather，必须钳住下标而不是越界（mps 上越界是异步断言，整条流水线崩掉）。
    """
    device = _device(device_name)
    inputs = _cspace_state_inputs(torch.Generator().manual_seed(29))
    inputs["target_joint_position"] = inputs["target_joint_position"][:1].clone()  # 只剩 1 行
    inputs["idxs_target_joint_position"] = torch.tensor([0, 1, 3], dtype=torch.int32)  # 1、3 越界
    inputs["cspace_target_weight"] = torch.tensor([0.0])
    flags = {
        "retime_weights": False,
        "retime_regularization_weights": False,
        "use_grad_input": True,
        "compute_effort": False,
    }
    oracle = _oracle("curobo._src.cost.wp_cspace_state", "StateCSpaceFunction")
    ref_cost, ref_bufs, ref_grads = _run_cspace_state(oracle, CPU, inputs, flags)
    cost, bufs, grads = _run_cspace_state(warp_ref.StateCSpaceFunction, device, inputs, flags)
    assert ref_cost.abs().sum() > 0
    _check(cost, ref_cost, "StateCSpaceFunction.cost(stale target idx)")
    for name, a, e in zip(("out_cost", "out_gp"), bufs[:2], ref_bufs[:2]):
        _check(a, e, f"StateCSpaceFunction.{name}(stale target idx)", gradient=name != "out_cost")
    _check(grads[0], ref_grads[0], "StateCSpaceFunction.d_pos(stale target idx)", gradient=True)


# ---------------------------------------------------------------------------
# geom/collision/wp_autograd.py: tiled_collision_kernel / tiled_swept_collision_kernel
# ---------------------------------------------------------------------------


def _move_obstacle_data(data, device_cfg):
    """把上游障碍存储（dataclass）整体搬到 ``device_cfg.device``，保留 ``obstacle_layers``。"""
    import dataclasses

    if data is None:
        return None
    kwargs = {f.name: getattr(data, f.name) for f in dataclasses.fields(data) if f.init}
    kwargs = {
        k: (v.to(device_cfg.device) if isinstance(v, torch.Tensor) else v)
        for k, v in kwargs.items()
    }
    kwargs["device_cfg"] = device_cfg
    moved = type(data)(**kwargs)
    moved.obstacle_layers = data.obstacle_layers.to(device_cfg.device)
    return moved


def _collision_scene(device: torch.device):
    """两个环境、三种解析障碍的场景：含旋转位姿、禁用槽位、非公共层、退化（零长）胶囊。

    用上游 API 在 cpu 上构造（它内部用 Warp 做位姿求逆），再整体搬到目标设备。
    """
    from cannrobo._src.geom.data.data_capsule import CapsuleData
    from cannrobo._src.geom.data.data_cuboid import CuboidData
    from cannrobo._src.geom.data.data_cylinder import CylinderData
    from cannrobo._src.geom.data.data_scene import SceneData
    from cannrobo._src.geom.types import Capsule, Cuboid, Cylinder
    from cannrobo._src.types.device_cfg import DeviceCfg

    cpu_cfg = DeviceCfg(device=CPU)
    cuboids = CuboidData.create_cache(4, 2, cpu_cfg)
    cuboids.add(Cuboid(name="a", pose=[0.3, 0.0, 0.2, 1, 0, 0, 0], dims=[0.2, 0.3, 0.4]), 0)
    cuboids.add(
        Cuboid(name="b", pose=[-0.2, 0.1, 0.0, 0.9238795, 0, 0, 0.3826834], dims=[0.5, 0.1, 0.2]), 0
    )
    cuboids.add(Cuboid(name="off", pose=[0.0, 0.0, 0.0, 1, 0, 0, 0], dims=[2.0, 2.0, 2.0]), 0)
    cuboids.set_enabled("off", False, 0)
    cuboids.add(Cuboid(name="c", pose=[0.0, 0.0, 0.0, 1, 0, 0, 0], dims=[0.3, 0.3, 0.3]), 1)
    capsules = CapsuleData.create_cache(3, 2, cpu_cfg)
    capsules.add(
        Capsule(
            name="p",
            pose=[0.1, 0.2, -0.1, 0.7071068, 0.7071068, 0, 0],
            radius=0.08,
            base=[0, 0, -0.2],
            tip=[0, 0, 0.2],
        ),
        0,
    )
    capsules.add(
        Capsule(name="q", pose=[0, 0, 0, 1, 0, 0, 0], radius=0.05, base=[0, 0, 0], tip=[0, 0, 0]), 1
    )
    cylinders = CylinderData.create_cache(3, 2, cpu_cfg)
    cylinders.add(
        Cylinder(
            name="y", pose=[-0.1, -0.2, 0.1, 0.9659258, 0, 0.258819, 0], radius=0.1, height=0.3
        ),
        0,
    )
    scene = SceneData(
        cuboids=cuboids, capsules=capsules, cylinders=cylinders, num_envs=2, device_cfg=cpu_cfg
    )
    scene.set_obstacle_layers("b", 2, 0)  # 只有层位 2 的球会撞到 b
    if device == CPU:
        return scene
    cfg = DeviceCfg(device=device)
    return SceneData(
        cuboids=_move_obstacle_data(cuboids, cfg),
        capsules=_move_obstacle_data(capsules, cfg),
        cylinders=_move_obstacle_data(cylinders, cfg),
        num_envs=2,
        device_cfg=cfg,
    )


def _collision_inputs(gen: torch.Generator) -> dict[str, torch.Tensor]:
    b, h, n = 3, 4, 6
    spheres = torch.randn(b, h, n, 4, generator=gen) * 0.25
    spheres[..., 3] = torch.rand(b, h, n, generator=gen) * 0.1
    spheres[0, 1, 2, 3] = -1.0  # 半径为负：不参与
    mask = torch.ones(1, n, dtype=torch.int32)
    mask[0, 0] = 2  # 只在层 2（撞 b，不撞公共层）
    mask[0, 1] = 3  # 两层都在
    return {
        "spheres": spheres,
        "mask": mask.view(torch.uint32),
        "env_query_idx": torch.tensor([0, 1, 5], dtype=torch.int32),  # 5 越界 -> inf
        "weight": torch.tensor([1.5]),
        "activation_distance": torch.tensor([0.05]),
        "max_distance": torch.tensor([1.0]),
        "speed_dt": torch.tensor([0.1]),
    }


def _run_collision(fn_cls, device, inputs, swept, speed_metric, use_multi_env, sum_distance):
    from cannrobo._src.geom.collision.buffer_collision import CollisionBuffer
    from cannrobo._src.types.device_cfg import DeviceCfg

    scene = _collision_scene(device)
    x = {k: v.to(device) for k, v in inputs.items()}
    spheres = x["spheres"].clone().requires_grad_(True)
    buffer = CollisionBuffer.from_shape(spheres.shape, DeviceCfg(device=device))
    buffer.distance.fill_(7.0)  # 哨兵：第一种存储必须整体覆盖
    buffer.gradient.fill_(7.0)
    args = [spheres, buffer, scene, x["weight"], x["activation_distance"], x["max_distance"]]
    if swept:
        args += [x["speed_dt"], speed_metric]
    args += [x["env_query_idx"], use_multi_env, True, sum_distance, x["mask"]]
    out = fn_cls.apply(*args)
    cotangent = torch.randn(out.shape, generator=torch.Generator().manual_seed(15)).to(device)
    (g_spheres,) = torch.autograd.grad(out, (spheres,), cotangent)
    return out.detach(), buffer.distance, buffer.gradient, g_spheres


def _check_with_inf(
    actual: torch.Tensor, expected: torch.Tensor, name: str, gradient: bool = False
):
    """``inf`` 的位置必须一致，其余有限元素按容差比。"""
    a, e = actual.detach().cpu(), expected.detach().cpu()
    assert torch.equal(torch.isinf(a), torch.isinf(e)), f"{name} 的 inf 位置与 Warp 不一致"
    finite = torch.isfinite(e)
    compare(a[finite], e[finite], name=name, gradient=gradient)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("swept,speed_metric", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("use_multi_env", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
def test_scene_collision_matches_warp(
    device_name: str, swept: bool, speed_metric: bool, use_multi_env: bool, sum_distance: bool
) -> None:
    """``SphereObstacleCollision`` / ``SweptSphereObstacleCollision``：输出、距离与梯度缓冲、
    反向梯度都对上 Warp tile kernel。

    场景含长方体、胶囊、圆柱三种存储（第一种覆盖、后两种累加）、旋转位姿、禁用槽位、层位掩码、
    负半径球、多环境与越界 env（``inf``）、``sum_distance`` 两种缓冲布局；扫掠版另覆盖速度度量。
    """
    device = _device(device_name)
    inputs = _collision_inputs(torch.Generator().manual_seed(24))
    symbol = "SweptSphereObstacleCollision" if swept else "SphereObstacleCollision"
    oracle = _oracle("curobo._src.geom.collision.wp_autograd", symbol)
    ref = _run_collision(oracle, CPU, inputs, swept, speed_metric, use_multi_env, sum_distance)
    out = _run_collision(
        getattr(warp_ref, symbol), device, inputs, swept, speed_metric, use_multi_env, sum_distance
    )
    finite_cost = ref[0][torch.isfinite(ref[0])]
    assert (finite_cost > 0).any(), "用例应含碰撞"
    if not sum_distance:
        assert (finite_cost == 0).any(), "用例应含无碰撞的球"
    if use_multi_env:
        assert torch.isinf(ref[0]).any(), "越界 env 应产生 inf"
    _check_with_inf(out[0], ref[0], f"{symbol}.output")
    _check_with_inf(out[1], ref[1], f"{symbol}.distance")
    _check(out[2], ref[2], f"{symbol}.gradient", gradient=True)
    _check(out[3], ref[3], f"{symbol}.d_spheres", gradient=True)


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
def test_scene_collision_obstacle_cache_follows_scene_updates(device_name: str) -> None:
    """``_ObstacleSet`` 缓存：重复调用复用同一对象；就地改 ``enable``/``inv_pose`` 后结果仍对上
    Warp（缓存持有视图）；换掉张量对象后缓存重建。"""
    from cannrobo.warp_ref.scene_collision import _obstacle_set

    device = _device(device_name)
    inputs = _collision_inputs(torch.Generator().manual_seed(24))
    oracle = _oracle("curobo._src.geom.collision.wp_autograd", "SweptSphereObstacleCollision")
    ref_scene = _collision_scene(CPU)
    scene = _collision_scene(device)
    first = _obstacle_set(scene.cuboids)
    assert _obstacle_set(scene.cuboids) is first, "场景未变时必须复用缓存"

    def run(fn_cls, sc, dev):
        from cannrobo._src.geom.collision.buffer_collision import CollisionBuffer
        from cannrobo._src.types.device_cfg import DeviceCfg

        x = {k: v.to(dev) for k, v in inputs.items()}
        spheres = x["spheres"].clone().requires_grad_(True)
        buffer = CollisionBuffer.from_shape(spheres.shape, DeviceCfg(device=dev))
        out = fn_cls.apply(
            spheres,
            buffer,
            sc,
            x["weight"],
            x["activation_distance"],
            x["max_distance"],
            x["speed_dt"],
            True,
            x["env_query_idx"],
            True,
            True,
            False,
            x["mask"],
        )
        (g,) = torch.autograd.grad(out, (spheres,), torch.ones_like(out))
        return out.detach(), g

    def check(tag):
        ref = run(oracle, ref_scene, CPU)
        out = run(warp_ref.SweptSphereObstacleCollision, scene, device)
        _check_with_inf(out[0], ref[0], f"cache.{tag}.output")
        _check(out[1], ref[1], f"cache.{tag}.d_spheres", gradient=True)

    check("initial")
    # 就地启用被禁用的大长方体 "off"：视图跟随，不重建
    for sc in (ref_scene, scene):
        sc.cuboids.enable[0, 2] = 1
    assert _obstacle_set(scene.cuboids) is first
    check("enable_inplace")
    # 就地平移 "a" 的逆位姿
    for sc in (ref_scene, scene):
        sc.cuboids.inv_pose[0, 0, 0] += 0.15
    assert _obstacle_set(scene.cuboids) is first
    check("pose_inplace")
    # 换成新张量对象：缓存失效重建
    for sc in (ref_scene, scene):
        sc.cuboids.dims = sc.cuboids.dims.clone()
        sc.cuboids.dims[0, 1, :3] *= 1.5
    second = _obstacle_set(scene.cuboids)
    assert second is not first
    check("dims_replaced")
    assert _obstacle_set(scene.cuboids) is second


def test_scene_collision_rejects_enabled_mesh_or_voxel() -> None:
    """网格/体素没有 torch SDF：存储里有启用的障碍时明确报错，而不是静默跳过。"""
    from cannrobo._src.geom.data.data_mesh import MeshData

    from cannrobo.warp_ref.scene_collision import _ObstacleSet

    class _FakeMesh:
        """只带 _ObstacleSet 需要的字段，count>0 代表有启用的网格。"""

        max_n = 1
        num_envs = 1
        enable = torch.ones(1, 1, dtype=torch.uint8)
        count = torch.ones(1, dtype=torch.int32)
        obstacle_layers = torch.ones(1, 1, dtype=torch.uint32)
        inv_pose = torch.zeros(1, 1, 8)
        world_bounds = torch.zeros(1, 1, 8)

    _FakeMesh.__name__ = MeshData.__name__
    with pytest.raises(NotImplementedError, match="MeshData"):
        _ObstacleSet(_FakeMesh())
    _FakeMesh.count = torch.zeros(1, dtype=torch.int32)
    assert _ObstacleSet(_FakeMesh()).params is None  # 空存储允许，贡献为零
