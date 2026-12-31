# SPDX-License-Identifier: Apache-2.0
"""对照 H200 导出的 golden 数据，逐个算子回放并比对。

每个用例是上游一次 ``launch_*`` 调用的完整快照：调用前的全部参数、调用后的全部
张量参数（上游输出是原地写入的）以及返回值。回放时把输入搬到目标设备，调用
torch_ref 的同名函数，然后比对**每一个**张量参数——没变的输入也比，这样能顺带
抓到实现错误地改写了输入的情况。

golden 数据缺失时这些测试会报错，不会 skip —— 跳过的测试不算验证。

环境变量：
- ``CANNROBO_GOLDEN``：golden 目录，冒号分隔可给多个，默认三个数据集并集
- ``CANNROBO_DEVICE``：回放设备，默认 ``cpu``，可设 ``mps``
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from cannrobo.golden import cases, compare
from cannrobo.golden.compare import Case

pytestmark = pytest.mark.parity

#: 多个 golden 目录用冒号分隔；一个算子在任一目录有用例就回放全部命中的目录。
GOLDEN_DIRS = [
    Path(item)
    for item in os.getenv(
        "CANNROBO_GOLDEN",
        "golden/franka_v7:golden/franka_v8b:golden/franka_v10_dyn",
    ).split(":")
    if item
]
GOLDEN_DIR = GOLDEN_DIRS[0]
DEVICE = torch.device(os.getenv("CANNROBO_DEVICE", "cpu"))

#: 对齐范围内的算子：实现顺序即 docs/PLAN.md 的顺序。
#: 列在这里但 golden 里没有的算子会报错，提醒补录。
OPS = [
    # Phase 1
    "kinematics.launch_kinematics_forward",
    "kinematics.launch_kinematics_forward_spheres",
    "kinematics.launch_kinematics_forward_spheres_jacobian",
    "kinematics.launch_kinematics_jacobian_backward",
    "kinematics.launch_kinematics_link_wrench_backward",
    "geometry.self_collision_distance",
    "optimization.launch_line_search",
    "optimization.launch_lbfgs_step",
    # Phase 2
    "trajectory.launch_bspline_interpolation_forward_kernel",
    "trajectory.launch_bspline_interpolation_backward_kernel",
    "trajectory.launch_bspline_interpolation_single_dt_kernel",
    "trajectory.launch_bspline_time_scaled_dt_kernel",
    "trajectory_seed_fitter.launch_resample_dense_kernel",
    "trajectory_seed_fitter.launch_initialize_fit_kernel",
    "trajectory_seed_fitter.launch_required_dt_kernel",
    "trajectory_seed_fitter.launch_derivative_scale_kernel",
    "trajectory_seed_fitter.launch_solve_irls_kernel",
    "trajectory_seed_fitter.launch_accept_candidate_kernel",
    # Phase 2：timeopt 采样（公开函数级快照，全是张量 + start_offset）
    "trajectory_timeopt.sample",
    # Phase 2：timeopt IRLS 求解器（golden 目录 franka_v8_timeopt_solver；按 kernel 名录制
    # ``_launch``，去掉 self，arg0 是 kernel 名、arg1 是 grid，其后是张量与 int）
    "timeopt_solver._launch.inputs_and_path",
    "timeopt_solver._launch.coefficients_and_seed_bounds",
    "timeopt_solver._launch.prepare",
    "timeopt_solver._launch.assemble",
    "timeopt_solver._launch.factor_reduce",
    "timeopt_solver._launch.factor",
    "timeopt_solver._launch.affine",
    "timeopt_solver._launch.correct_reduce",
    "timeopt_solver._launch.correct",
    "timeopt_solver._launch.bounds",
    "timeopt_solver._launch.search_bounds",
    "timeopt_solver._launch.search",
    "timeopt_solver._launch.accept",
    "timeopt_solver._launch.output",
    "timeopt_solver._launch.finish",
    # Phase 4：逆动力学（golden 目录 franka_v9_dyn）
    "dynamics.launch_rnea_forward",
    "dynamics.launch_rnea_backward",
    "dynamics.launch_crba_forward",
    "dynamics.launch_crba_backward",
]

#: 算子名里带这些词的，其输出按梯度容差比对。快照里位置参数只有 ``arg<i>`` 这种名字，
#: 没法按参数名判断，所以按算子判断：反向算子的输出就是梯度。
_GRADIENT_OPS = ("backward",)


def _to_tensor(value: np.ndarray) -> torch.Tensor:
    """numpy -> 目标设备上的 torch 张量，保留整数/布尔 dtype 与 0 维形状。"""
    # 不能用 np.ascontiguousarray：它会把 0 维数组升成 (1,)，而上游有 0 维的 weight 标量。
    tensor = torch.from_numpy(np.array(value, copy=True, order="C"))
    if tensor.dtype == torch.float64:
        tensor = tensor.to(torch.float32)
    return tensor.to(DEVICE)


def _rebuild_call(case: Case) -> tuple[list[Any], dict[str, Any], dict[str, torch.Tensor]]:
    """把快照还原成 ``(args, kwargs, 可变张量表)``。

    位置参数按 ``arg<i>`` 排序还原；标量来自 ``scalars``。返回的张量表以参数名为键，
    调用后用它逐个和 golden 的调用后状态比对。
    """
    tensors: dict[str, torch.Tensor] = {
        key: _to_tensor(value) for key, value in case.inputs.items()
    }
    values: dict[str, Any] = {**case.scalars, **tensors}

    positional = sorted(
        (int(key[3:]), key) for key in values if key.startswith("arg") and key[3:].isdigit()
    )
    args = [values[key] for _, key in positional]
    kwargs = {key: value for key, value in values.items() if not key.startswith("arg")}
    return args, kwargs, tensors


def _resolve(op: str):
    """按前两段 ``<模块>.<函数>`` 解析；第三段（如 ``_launch`` 的 kernel 名）由回放时的 arg0 传入。"""
    module_name, func_name = op.split(".", 2)[:2]
    module = importlib.import_module(f"cannrobo.backends.torch_ref.{module_name}")
    return getattr(module, func_name)


def _replay(case: Case) -> None:
    func = _resolve(case.op)
    args, kwargs, tensors = _rebuild_call(case)

    result = func(*args, **kwargs)

    gradient = any(hint in case.op for hint in _GRADIENT_OPS)
    for name, expected in case.outputs.items():
        actual = tensors[name]
        compare(actual.cpu().numpy(), expected, name=f"{case.op}[{case.index}].{name}", gradient=gradient)

    if case.returns:
        returned = result if isinstance(result, (list, tuple)) else [result]
        assert len(returned) == len(case.returns), (
            f"{case.op} 返回值个数不一致：本后端 {len(returned)}，golden {len(case.returns)}"
        )
        for index, (actual, expected) in enumerate(zip(returned, case.returns)):
            compare(actual.cpu().numpy(), expected, name=f"{case.op}[{case.index}].ret{index}")


def _exclusions() -> dict[str, str]:
    """数值上不可判定的用例清单（tests/golden_exclusions.json），每条带理由。"""
    path = Path(__file__).with_name("golden_exclusions.json")
    data = json.loads(path.read_text())
    return {key: value for key, value in data.items() if not key.startswith("_")}


@pytest.mark.parametrize("op", OPS)
def test_op_matches_golden(op: str) -> None:
    """逐个算子回放全部 golden 用例，排除清单里的用例跳过并打印理由。"""
    loaded: list[Case] = []
    for golden_dir in GOLDEN_DIRS:
        try:
            loaded.extend(cases(golden_dir, op=op))
        except FileNotFoundError:
            continue
    assert loaded, f"{op} 在 {[str(d) for d in GOLDEN_DIRS]} 里都没有 golden 用例"
    excluded = _exclusions()
    replayed = 0
    for case in loaded:
        key = f"{case.path.parent.name}/{case.op}/{case.index}"
        if key in excluded:
            print(f"排除 {key}：{excluded[key]}")
            continue
        _replay(case)
        replayed += 1
    assert replayed, f"{op} 的用例全部被排除，等于没有验证"


@pytest.mark.parametrize("golden_dir", GOLDEN_DIRS, ids=lambda d: d.name)
def test_golden_data_present(golden_dir: Path) -> None:
    """每个 golden 目录必须存在且有 provenance 记录。"""
    assert golden_dir.is_dir(), (
        f"golden 目录不存在：{golden_dir}。"
        " 先在 H200 上跑 tools/export_golden.py，见 docs/PLAN.md Phase 0"
    )
    assert (golden_dir / "provenance.json").is_file(), (
        "缺少 provenance.json，无法确认 golden 数据对应的上游 commit"
    )
