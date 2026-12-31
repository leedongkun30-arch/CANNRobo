# SPDX-License-Identifier: Apache-2.0
"""compat shim 的单元测试：不需要 GPU，但需要安装上游 cuRobo（缺失时报错，不 skip）。

只测 shim 自身的行为（DeviceCfg 默认值改对、工具函数退化、CUDA 目标下 no-op），
不跑上游流水线——那是 test_e2e.py 的事。
"""

from __future__ import annotations

import inspect
import os
import time

import pytest
import torch

import cannrobo
from cannrobo import compat

CPU = torch.device("cpu")

# compat.apply() 要注入 motion_trajectory_timeopt，而它顶层 import 的
# cuda_core_backend.trajectory_timeopt 必须先由 backends.install() 换成 torch 版；
# 这里按生产路径先 install（本文件按字母序最先导入 curobo，满足 install 的时序要求）。
# pytest 收集阶段会导入所有测试文件（即使被 -m 反选），所以这里装的后端会影响同进程里的
# e2e 测试：必须按 CANNROBO_DEVICE 选后端，和 tests/test_e2e.py 保持一致，否则 mps 的
# e2e 会被抢先装成 cpu 目标、Warp 补丁不生效。
_BACKEND_FOR_DEVICE = {"cpu": "torch_ref", "mps": "mps", "npu": "ascend"}
if cannrobo.installed() is None:
    cannrobo.install(_BACKEND_FOR_DEVICE[os.getenv("CANNROBO_DEVICE", "cpu")])


def test_apply_is_noop_for_cuda_target() -> None:
    """目标设备是 cuda 时不应打任何补丁，DeviceCfg 默认值保持原样。"""
    from cannrobo._src.types.device_cfg import DeviceCfg

    before = DeviceCfg.__init__.__defaults__
    compat.reset_for_tests()
    assert compat.apply(torch.device("cuda", 0)) == {}
    assert compat.target_device() == torch.device("cuda", 0)
    assert DeviceCfg.__init__.__defaults__ == before


def test_device_cfg_default_patched_everywhere() -> None:
    """类属性、dataclass 字段默认、__init__ 默认三处都要改到。"""
    from dataclasses import fields

    from cannrobo._src.types.device_cfg import DeviceCfg

    compat.patch_device_cfg_default(CPU)

    assert DeviceCfg.device == CPU
    assert DeviceCfg().device == CPU
    assert {f.name: f.default for f in fields(DeviceCfg)}["device"] == CPU
    sig = inspect.signature(DeviceCfg.__init__)
    assert sig.parameters["device"].default == CPU
    # 其它字段的默认值不能被挪位。
    assert DeviceCfg().dtype == torch.float32
    assert DeviceCfg(dtype=torch.float16).collision_geometry_dtype == torch.float32


def test_wall_clock_timer_replaces_cuda_event_timer() -> None:
    """替换后的计时器与上游 API 一致，且是上游类的子类。"""
    import cannrobo._src.util.cuda_event_timer as mod

    compat.patch_cuda_event_timer()
    timer_cls = mod.CudaEventTimer
    assert getattr(timer_cls, "_cannrobo_wall_clock", False)
    assert timer_cls.__name__ == "CudaEventTimer"
    assert timer_cls.__mro__[1].__module__ == mod.__name__  # 上游原类的子类

    timer = timer_cls().start()
    time.sleep(0.01)
    timer.checkpoint("a")
    elapsed = timer.stop(final_interval="b")
    assert elapsed >= 0.01
    assert set(timer.intervals) == {"a", "b"}
    assert abs(sum(timer.intervals.values()) - elapsed) < 1e-6
    # 未 start 直接 stop：与上游一样返回 0.0。
    assert timer_cls().stop() == 0.0
    with pytest.raises(ValueError):
        timer_cls().start().checkpoint("")


def test_cuda_stream_util_degrades_on_cpu() -> None:
    """非 CUDA 设备上流工具退化为空操作，即使显式 enabled=True。"""
    import cannrobo._src.util.cuda_stream_util as mod

    compat.patch_cuda_stream_util()
    assert mod.create_cuda_stream_pair(CPU, enabled=True) == (None, None)
    assert mod.synchronize_cuda_streams({}, CPU, enabled=True) is None
    with mod.cuda_stream_context("x", {}, {}, CPU, enabled=True):
        pass
    # 幂等：再 patch 一次不会套两层。
    fn = mod.create_cuda_stream_pair
    compat.patch_cuda_stream_util()
    assert mod.create_cuda_stream_pair is fn


def test_runtime_flags_disabled() -> None:
    """CUDA graph 与多流开关被明确关掉。"""
    from cannrobo._src import runtime

    compat.disable_cuda_runtime_features()
    assert runtime.cuda_graphs is False
    assert runtime.cuda_streams is False


def test_torch_namespace_shim_behaviour() -> None:
    """模块级 torch 代理：只改写 cuda 子命名空间的少数函数，其余原样转发。"""
    shim = compat._TorchModuleShim(torch)
    assert shim.Tensor is torch.Tensor
    assert shim.float32 is torch.float32
    assert shim.cuda.is_available() is torch.cuda.is_available()
    assert shim.cuda.is_current_stream_capturing() is False
    assert shim.cuda.synchronize(CPU) is None
    assert shim.cuda.get_device_capability(CPU) == (0, 0)
    with pytest.raises(RuntimeError, match="get_device_properties"):
        shim.cuda.get_device_properties(CPU)
    with pytest.raises(RuntimeError, match="current_device"):
        shim.cuda.current_device()


def test_patch_module_torch_namespace_is_idempotent() -> None:
    """注入目标模块后，模块内的 torch 名字是代理；重复注入返回 False。"""
    import importlib

    name = "curobo._src.optim.gradient.lbfgs"
    compat.patch_module_torch_namespace(name, "test")
    mod = importlib.import_module(name)
    assert isinstance(mod.torch, compat._TorchModuleShim)
    assert compat.patch_module_torch_namespace(name, "test") is False


def test_relax_cuda_guard_only_swallows_matching_message() -> None:
    """守卫包装只放过指定消息，其它 log_and_raise 照常抛。"""
    import importlib

    name = "curobo._src.optim.gradient.lbfgs"
    compat.relax_cuda_guard(name, "LBFGS requires a CUDA device")
    mod = importlib.import_module(name)
    assert mod.log_and_raise("LBFGS requires a CUDA device") is None
    with pytest.raises(ValueError, match="something else"):
        mod.log_and_raise("something else")


def test_apply_cpu_records_all_patches() -> None:
    """完整 apply(cpu) 后记录里要有每一类补丁。"""
    compat.reset_for_tests()
    applied = compat.apply(CPU)
    expected = {"device_cfg_default", "cuda_event_timer", "cuda_stream_util", "runtime_flags"}
    assert expected <= set(applied)
    assert any(k.startswith("torch_shim:") for k in applied)
    assert any(k.startswith("cuda_guard:") for k in applied)


def test_patch_warp_kernels_noop_for_warp_devices() -> None:
    """cpu/cuda 由 Warp 原生支持：不替换任何符号，也不留记录。"""
    from cannrobo._src.geom import transform

    before = transform.BatchTransformPose
    compat.reset_for_tests()
    assert compat.patch_warp_kernels(CPU) is False
    assert compat.patch_warp_kernels(torch.device("cuda", 0)) is False
    assert not any(k.startswith("warp_ref:") for k in compat.applied())
    assert transform.BatchTransformPose is before
    assert compat.warp_supports("cpu") and compat.warp_supports("cuda:1")
    assert not compat.warp_supports("mps") and not compat.warp_supports(torch.device("mps", 0))


def test_canonical_device_adds_index_for_non_cpu() -> None:
    """``mps`` -> ``mps:0``，cpu 和已带下标的设备原样返回。"""
    assert compat.canonical_device("mps") == torch.device("mps", 0)
    assert compat.canonical_device(torch.device("mps")) == torch.device("mps", 0)
    assert compat.canonical_device("cuda:1") == torch.device("cuda", 1)
    assert compat.canonical_device("cpu") == torch.device("cpu")


def test_device_cfg_canonical_index_patch() -> None:
    """``DeviceCfg(device=torch.device("mps"))`` 之后 ``.device`` 应是 ``mps:0``，cpu 不变。"""
    from cannrobo._src.types.device_cfg import DeviceCfg

    compat.patch_device_cfg_canonical_index()
    compat.patch_device_cfg_canonical_index()  # 幂等
    assert DeviceCfg(device=torch.device("mps")).device == torch.device("mps", 0)
    assert DeviceCfg(device="mps").device == torch.device("mps", 0)
    assert DeviceCfg(device=CPU).device == CPU
    assert "device_cfg_canonical_index" in compat.applied()


def test_patch_warp_kernels_replaces_symbols_for_mps() -> None:
    """mps 目标：清单里每个上游符号都换成 warp_ref 的类，原类留在 ``_cannrobo_original``；幂等。

    注意这个替换在进程内不可逆；test_warp_ref.py 通过 ``_cannrobo_original`` 取 Warp 原类。
    """
    import importlib

    from cannrobo import warp_ref

    compat.reset_for_tests()
    assert compat.patch_warp_kernels(torch.device("mps")) is True
    assert compat.patch_warp_kernels("mps:0") is True  # 幂等
    for (module_name, symbol), ref_name in compat.WARP_KERNEL_PATCHES.items():
        module = importlib.import_module(module_name)
        replacement = getattr(warp_ref, ref_name)
        assert getattr(module, symbol) is replacement, f"{module_name}.{symbol} 未替换"
        original = replacement._cannrobo_original
        assert original is not replacement
        assert original.__module__.startswith("curobo._src"), "原类应来自上游"
        assert f"warp_ref:{module_name}.{symbol}" in compat.applied()
    # 同一个上游类在定义模块和调用模块里都被换掉。
    from cannrobo._src.cost import cost_tool_pose, wp_tool_pose

    assert cost_tool_pose.ToolPoseDistance is wp_tool_pose.ToolPoseDistance


def test_cuda_only_module_stub_raises_on_construction() -> None:
    """顶层 import cuda.core 的模块用桩替代：可导入、桩类构造即报清晰错误、幂等。"""
    import importlib
    import sys

    name = "curobo._src.trajectory.timeopt.timeopt_solver"
    compat.reset_for_tests()
    compat.stub_cuda_only_module(name, ("CudaTimeOptSolver",))
    module = importlib.import_module(name)
    assert sys.modules[name] is module
    assert getattr(module, "_cannrobo_cuda_only_stub", False), "本机没有 cuda-python，应放桩"
    # 桩类本身构造即报错；install() 之后模块里的 CudaTimeOptSolver 已被 torch 版替换
    # （见 test_timeopt_solver_replaced_by_torch_class），所以这里直接造一个桩类来验。
    stub_class = compat._make_cuda_only_stub(name, "CudaTimeOptSolver")
    with pytest.raises(RuntimeError, match="CUDA 专属"):
        stub_class(None)
    assert compat.stub_cuda_only_module(name, ("CudaTimeOptSolver",)) is False
    assert f"cuda_only_stub:{name}" in compat.applied()
    # 父包属性也指向桩，`from cannrobo._src.trajectory.timeopt import timeopt_solver` 才一致。
    parent = importlib.import_module("cannrobo._src.trajectory.timeopt")
    assert parent.timeopt_solver is module


def test_timeopt_solver_replaced_by_torch_class() -> None:
    """桩模块与调用方命名空间里的 CudaTimeOptSolver 都换成 torch 版 TimeOptSolver，幂等。"""
    import importlib

    from cannrobo.backends.torch_ref.timeopt_solver import TimeOptSolver

    compat.reset_for_tests()
    compat.stub_cuda_only_module(compat.TIMEOPT_SOLVER_MODULE, ("CudaTimeOptSolver",))
    compat.patch_timeopt_solver()
    solver_module = importlib.import_module(compat.TIMEOPT_SOLVER_MODULE)
    caller_module = importlib.import_module(compat.TIMEOPT_CALLER_MODULE)
    assert solver_module.CudaTimeOptSolver is TimeOptSolver
    assert caller_module.CudaTimeOptSolver is TimeOptSolver
    assert compat.patch_timeopt_solver() is False
    assert f"timeopt_solver:{compat.TIMEOPT_SOLVER_MODULE}.CudaTimeOptSolver" in compat.applied()


def test_trajectory_timeopt_guard_relaxed_but_dtype_check_kept() -> None:
    """TrajectoryTimeOpt 的 "requires a CUDA float32 model" 守卫放过，但 float32 检查仍在。"""
    import importlib
    import types

    compat.reset_for_tests()
    compat.relax_trajectory_timeopt_guard()
    assert compat.relax_trajectory_timeopt_guard() is False
    module = importlib.import_module(compat.TIMEOPT_CALLER_MODULE)
    # 守卫消息被放过（返回 None），其它消息照旧抛出。
    assert module.log_and_raise("Trajectory timeopt requires a CUDA float32 model") is None
    with pytest.raises(ValueError, match="something else"):
        module.log_and_raise("something else")
    # dtype 检查补回：float16 模型在进入上游 __init__ 之前就被拒绝。
    config = types.SimpleNamespace(
        robot=types.SimpleNamespace(device_cfg=types.SimpleNamespace(dtype=torch.float16))
    )
    with pytest.raises(ValueError, match="float32"):
        module.TrajectoryTimeOpt(config)
    assert "cuda_guard:motion_trajectory_timeopt.TrajectoryTimeOpt.dtype" in compat.applied()


def test_seed_fitter_cfg_guard_relaxed_but_dtype_check_kept() -> None:
    """``BSplineTimeOptimalSeedFitterCfg`` 在 cpu 上可构造；float32 以外仍按上游报错。"""
    from cannrobo._src.trajectory.trajectory_seed_fitter import BSplineTimeOptimalSeedFitterCfg
    from cannrobo._src.types.control_space import ControlSpace
    from cannrobo._src.types.device_cfg import DeviceCfg
    from cannrobo._src.types.spline_layout import SplineLayout

    compat.relax_seed_fitter_cfg_guard()
    assert compat.relax_seed_fitter_cfg_guard() is False  # 幂等
    n_knots, steps, space = 8, 4, ControlSpace.BSPLINE_3
    horizon = SplineLayout(n_knots, space, steps).native_horizon

    def make(dtype):
        return BSplineTimeOptimalSeedFitterCfg(
            n_knots=n_knots,
            interpolation_steps=steps,
            control_space=space,
            rollout_horizon=horizon,
            num_lanes=2,
            dof=3,
            device_cfg=DeviceCfg(device=CPU, dtype=dtype),
        )

    assert make(torch.float32).device_cfg.device == CPU
    with pytest.raises(ValueError, match="requires float32"):
        make(torch.float16)
    # 其它校验（与设备无关）原样生效。
    with pytest.raises(ValueError, match="n_knots"):
        BSplineTimeOptimalSeedFitterCfg(
            n_knots=1,
            interpolation_steps=steps,
            control_space=space,
            rollout_horizon=horizon,
            num_lanes=2,
            dof=3,
            device_cfg=DeviceCfg(device=CPU),
        )


def test_launch_policy_shim_reports_sm_count_only_where_requested() -> None:
    """launch 策略专用代理给出 ``multi_processor_count``；普通代理仍抛错；``cuda.device`` 退化。"""
    import importlib
    from contextlib import nullcontext

    policy = compat._TorchModuleShim(torch, compat.NON_CUDA_LAUNCH_POLICY_SM_COUNT)
    props = policy.cuda.get_device_properties(CPU)
    assert props.multi_processor_count == compat.NON_CUDA_LAUNCH_POLICY_SM_COUNT
    with pytest.raises(AttributeError):
        _ = props.total_memory  # 不伪造别的属性
    plain = compat._TorchModuleShim(torch)
    with pytest.raises(RuntimeError, match="get_device_properties"):
        plain.cuda.get_device_properties(CPU)
    assert isinstance(plain.cuda.device(CPU), nullcontext)
    with plain.cuda.device(torch.device("mps", 0)):
        pass

    name = "curobo._src.geom.collision.wp_autograd"
    compat.patch_module_torch_namespace(name, "test", compat.NON_CUDA_LAUNCH_POLICY_SM_COUNT)
    mod = importlib.import_module(name)
    assert mod.torch.cuda.get_device_properties(CPU).multi_processor_count >= 1
    # 该值只喂给上游的 block_dim 选择，结果必须是上游支持的 block 宽度。
    block = mod.select_collision_block_dim(64, 70, compat.NON_CUDA_LAUNCH_POLICY_SM_COUNT, False)
    assert block in (32, 64, 128, 256, 512, 1024)


def test_relax_cuda_guard_accepts_multiple_needles() -> None:
    """``trajectory_spline`` 有两条设备守卫，一次包装都放过；别的消息照常抛。"""
    import importlib

    name = "curobo._src.trajectory.trajectory_spline"
    needles, reason = compat.CUDA_GUARDS[name]
    compat.relax_cuda_guard(name, needles, reason)
    mod = importlib.import_module(name)
    assert mod.log_and_raise("SplineTrajectory supports CPU and CUDA storage") is None
    assert mod.log_and_raise("Interpolation requires CUDA; CPU values support controller handoff") is None
    with pytest.raises(ValueError, match="dt must be"):
        mod.log_and_raise("dt must be finite and positive")


def test_enable_warp_cpu_blocks_opts_in_multi_lane_tiles() -> None:
    """cpu 目标打开 ``warp.config.enable_cpu_blocks``，否则 tiled kernel 只跑 lane 0；幂等。"""
    import warp as wp

    compat.reset_for_tests()
    compat.enable_warp_cpu_blocks()
    assert wp.config.enable_cpu_blocks is True
    assert compat.enable_warp_cpu_blocks() is False
    assert "warp_cpu_blocks" in compat.applied()


def test_apply_cpu_records_plan_pose_patches() -> None:
    """pose 规划路径新增的补丁在 apply(cpu) 后都有记录。"""
    compat.reset_for_tests()
    applied = compat.apply(CPU)
    assert "warp_cpu_blocks" in applied
    assert "cuda_only_stub:curobo._src.trajectory.timeopt.timeopt_solver" in applied
    assert "timeopt_solver:curobo._src.trajectory.timeopt.timeopt_solver.CudaTimeOptSolver" in applied
    assert "cuda_guard:curobo._src.motion.motion_trajectory_timeopt" in applied
    assert "cuda_guard:motion_trajectory_timeopt.TrajectoryTimeOpt.dtype" in applied
    assert "torch_shim:curobo._src.motion.motion_trajectory_timeopt" in applied
    assert "torch_shim:curobo._src.robot.dynamics.dynamics" in applied
    assert "cuda_guard:trajectory_seed_fitter.BSplineTimeOptimalSeedFitterCfg" in applied
    assert "cuda_guard:curobo._src.trajectory.trajectory_spline" in applied
    assert "torch_shim:curobo._src.geom.collision.wp_autograd" in applied
    assert "torch_shim:curobo._src.trajectory.trajectory_spline" in applied
    # cpu 目标不替换 Warp kernel。
    assert not any(k.startswith("warp_ref:") for k in applied)


def test_self_collision_shared_memory_policy_stub() -> None:
    """自碰撞 shared memory 容量查询：没有 cuda-python 时放桩，两函数恒为 0，CUDA 设备报错，幂等。"""
    import importlib
    import sys

    name = compat.SELF_COLLISION_POLICY_MODULE
    compat.reset_for_tests()
    compat.stub_self_collision_shared_memory_policy()
    module = importlib.import_module(name)
    assert sys.modules[name] is module
    assert getattr(module, "_cannrobo_cuda_only_stub", False), "本机没有 cuda-python，应放桩"
    for fn in compat.SELF_COLLISION_POLICY_FUNCTIONS:
        assert callable(getattr(module, fn))
    # 需求 0 字节、上限 0 字节 -> 上游 `aabb_shared_memory > device_shared_memory` 为假，走 AABB。
    assert module.get_self_collision_shared_memory_size(1200, 40, True, False) == 0
    assert module.get_device_max_shared_memory(torch.device("cpu")) == 0
    with pytest.raises(RuntimeError, match="CUDA"):
        module.get_device_max_shared_memory(torch.device("cuda", 0))
    assert compat.stub_self_collision_shared_memory_policy() is False
    assert f"cuda_only_stub:{name}" in compat.applied()
    # 上游 `from ...cuda_core_backend.geometry import ...` 走父包属性，也要指向桩。
    parent = importlib.import_module(name.rpartition(".")[0])
    assert parent.geometry is module
    # 上游自碰撞代价函数的 import 语句原样可用。
    from cannrobo._src.curobolib.backends.cuda_core_backend.geometry import (
        get_device_max_shared_memory,
        get_self_collision_shared_memory_size,
    )

    assert get_self_collision_shared_memory_size(10) == 0
    assert get_device_max_shared_memory(torch.device("cpu")) == 0


def test_apply_cpu_records_mpc_patches() -> None:
    """MPC 路径的补丁登记在 applied() 里：solver_mpc 的 torch 代理与自碰撞 launch 策略桩。"""
    import importlib

    compat.reset_for_tests()
    applied = compat.apply("cpu")
    assert "torch_shim:curobo._src.solver.solver_mpc" in applied
    assert f"cuda_only_stub:{compat.SELF_COLLISION_POLICY_MODULE}" in applied
    module = importlib.import_module("cannrobo._src.solver.solver_mpc")
    assert isinstance(module.torch, compat._TorchModuleShim)
    # 图种子路径收尾的 torch.cuda.synchronize(device) 在非 CUDA 设备上是空操作。
    module.torch.cuda.synchronize(torch.device("cpu"))


def test_rrt_graph_planner_disabled_on_non_cuda() -> None:
    """RRT（CUDA 专属）在配置入口即报清晰错误：planner 的 'rrt' 与 MPC 的 use_graph_seed；prm 不受影响。"""
    import importlib

    compat.reset_for_tests()
    compat.apply("cpu")
    assert "rrt_disabled" in compat.applied()
    planner_cfg = importlib.import_module(compat.MOTION_PLANNER_CFG_MODULE)
    assert planner_cfg._resolve_graph_planner_selection("prm") == "prm"
    with pytest.raises(RuntimeError, match="RRT"):
        planner_cfg._resolve_graph_planner_selection("rrt")
    # 非法算法名仍是上游的校验错误，不被吞掉。
    with pytest.raises(ValueError, match="graph_planner_algorithm must be one of"):
        planner_cfg._resolve_graph_planner_selection("astar")
    mpc_cfg = importlib.import_module(compat.MPC_CFG_MODULE)
    with pytest.raises(RuntimeError, match="use_graph_seed"):
        mpc_cfg.MPCSolverCfg.create(robot="franka.yml", use_graph_seed=True)
    assert compat.disable_rrt_graph_planner() is False


def test_patch_warp_kernels_replaces_mesh_symbols_and_class_attributes() -> None:
    """mps 目标：网格查询类的四个符号与 ``MeshData`` 的两个方法都换成 warp_ref 版，原方法可回调；幂等。"""
    import importlib

    from cannrobo import warp_ref

    compat.reset_for_tests()
    assert compat.patch_warp_kernels(torch.device("mps")) is True
    for module_name in (
        "curobo._src.geom.sphere_fit.wp_mesh_query",
        "curobo._src.geom.sphere_fit.metrics",
        "curobo._src.geom.sphere_fit.fit_voxel",
        "curobo._src.geom.sphere_fit.fit_morphit",
    ):
        assert (module_name, "WarpMeshQuery") in compat.WARP_KERNEL_PATCHES
        assert importlib.import_module(module_name).WarpMeshQuery is warp_ref.TorchMeshQuery
    assert warp_ref.TorchMeshQuery._cannrobo_original.__name__ == "WarpMeshQuery"

    data_mesh = importlib.import_module("cannrobo._src.geom.data.data_mesh")
    for (module_name, class_name, attribute), ref_name in compat.WARP_CLASS_ATTRIBUTE_PATCHES.items():
        cls = getattr(importlib.import_module(module_name), class_name)
        replacement = getattr(warp_ref, ref_name)
        assert cls.__dict__[attribute] is replacement, f"{class_name}.{attribute} 未替换"
        original = replacement._cannrobo_original
        assert original is not replacement and callable(original)
        assert original.__qualname__.startswith(class_name), "原方法应是上游类的方法"
        assert f"warp_ref:{module_name}.{class_name}.{attribute}" in compat.applied()
    assert data_mesh.MeshData.__post_init__ is warp_ref.mesh_data_post_init
    assert data_mesh.MeshData._load_mesh_to_warp is warp_ref.load_mesh_to_torch
    # 幂等：再打一次不会把替代函数自己记成"原方法"。
    assert compat.patch_warp_kernels("mps:0") is True
    assert warp_ref.mesh_data_post_init._cannrobo_original is not warp_ref.mesh_data_post_init


def test_profiler_record_function_noop_patch() -> None:
    """未开启 profiler 时 record_function 退化为零开销空实现，装饰器直接返回原函数；幂等。"""
    import torch.autograd.profiler as autograd_prof
    import torch.profiler as torch_prof

    compat.reset_for_tests()
    compat.patch_profiler_record_function()
    assert compat.patch_profiler_record_function() is False
    assert "profiler_record_function" in compat.applied()
    assert autograd_prof.record_function is compat._NoopRecordFunction
    assert torch_prof.record_function is compat._NoopRecordFunction

    def sample(x: int) -> int:
        return x + 1

    assert autograd_prof.record_function("tag")(sample) is sample
    with torch_prof.record_function("ctx"):
        assert sample(2) == 3


def test_halton_reset_is_bit_exact() -> None:
    """``HaltonSequencer.reset`` 快照恢复与上游 ``scipy.stats.qmc.Halton.reset`` 逐位相同。"""
    import numpy as np
    from cannrobo._src.util.sampling.sequencer_halton import HaltonSequencer
    from scipy.stats.qmc import Halton

    compat.reset_for_tests()
    compat.patch_halton_reset()
    assert compat.patch_halton_reset() is False
    assert "halton_reset" in compat.applied()

    seq = HaltonSequencer(ndims=7, seed=123, scramble=True)
    ref = Halton(d=7, seed=123, scramble=True)
    a0 = seq.random(64)
    r0 = ref.random(64)
    assert np.array_equal(a0, r0)

    seq.reset()
    ref.reset()
    a1 = seq.random(64)
    r1 = ref.random(64)
    assert np.array_equal(a1, r1)
    assert np.array_equal(a0, a1)


def test_prm_node_manager_and_householder_parity() -> None:
    """PRM 节点去重/入库/连边与 Householder 椭球采样和上游逐位一致。"""
    import types

    from cannrobo._src.graph_planner.graph.node_distance import DistanceNeighborCalculator
    from cannrobo._src.graph_planner.graph.node_manager import GraphNodeManager
    from cannrobo._src.graph_planner.graph.node_sampling_strategy import NodeSamplingStrategy
    from cannrobo._src.types.device_cfg import DeviceCfg

    compat.reset_for_tests()
    compat.patch_prm_node_manager()
    assert compat.patch_prm_node_manager() is False
    assert "prm_node_manager" in compat.applied()

    gen = torch.Generator().manual_seed(7)
    w = torch.ones(4, dtype=torch.float32)
    pts = torch.randn(16, 4, generator=gen)
    pts[3] = pts[0] + 1e-4
    pts[9] = pts[2]
    orig_unique = DistanceNeighborCalculator.jit_get_unique_nodes.__wrapped__
    u_ref, inv_ref = orig_unique(pts, w, 0.01, 4)
    u_opt, inv_opt = DistanceNeighborCalculator.jit_get_unique_nodes(pts, w, 0.01, 4)
    assert torch.equal(u_opt, u_ref)
    assert torch.equal(inv_opt, inv_ref)

    # Householder 椭球采样：正/负首分量与零向量退化分支均与上游一致。
    orig_hh = NodeSamplingStrategy.jit_transform_unit_ball_to_ellipsoid_householder.__wrapped__
    unit_ball = torch.randn(12, 4, generator=gen) * 0.2
    low = torch.full((4,), -2.0)
    high = torch.full((4,), 2.0)
    eye = torch.eye(4)
    for x_start, x_goal in (
        (torch.zeros(4), torch.tensor([0.5, 0.2, -0.1, 0.3])),
        (torch.zeros(4), torch.tensor([-0.5, 0.2, -0.1, 0.3])),
        (torch.zeros(4), torch.tensor([0.6, 0.0, 0.0, 0.0])),
    ):
        r_max = torch.tensor(1.5)
        ref_s = orig_hh(x_start, x_goal, w, r_max, 4, eye, unit_ball, low, high)
        opt_s = NodeSamplingStrategy.jit_transform_unit_ball_to_ellipsoid_householder(
            x_start, x_goal, w, r_max, 4, eye, unit_ball, low, high
        )
        assert torch.allclose(opt_s, ref_s, atol=1e-6, rtol=1e-6)

    # GraphNodeManager 入库与连边：批量入库（全新增、部分重复、全重复）逐位一致。
    class _StubFinder:
        def __init__(self) -> None:
            self.edges: list[list[float]] = []

        def add_edges(self, edges: list[list[float]]) -> None:
            self.edges.extend(edges)

    cfg = types.SimpleNamespace(
        steer_buffer_size=32, max_nodes=64, cspace_similarity_threshold=0.05
    )
    aux = types.SimpleNamespace(action_dim=4)
    calc = DistanceNeighborCalculator(4, w, DeviceCfg(device=CPU))
    finder_opt = _StubFinder()
    finder_ref = _StubFinder()
    mgr_opt = GraphNodeManager(cfg, calc, finder_opt, aux, DeviceCfg(device=CPU))
    mgr_ref = GraphNodeManager(cfg, calc, finder_ref, aux, DeviceCfg(device=CPU))

    seed_nodes = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    s_opt = mgr_opt.add_initial_exact_nodes_to_roadmap(seed_nodes)
    s_ref = mgr_ref.add_initial_exact_nodes_to_roadmap(seed_nodes)
    assert torch.equal(s_opt, s_ref)

    orig_reg = GraphNodeManager.register_nodes_and_connections.__wrapped__
    batches = [
        torch.tensor([[0.5, 0.0, 0.0, 0.0], [1.5, 0.0, 0.0, 0.0]]),  # 全新增
        torch.tensor([[0.51, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),  # 部分重复
        torch.tensor([[0.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),  # 全重复
    ]
    start_pair = s_opt[:2]
    for b in batches:
        node_set = torch.cat([b, torch.zeros(b.shape[0], 1)], dim=-1)
        mgr_opt.register_nodes_and_connections(node_set, start_pair)
        orig_reg(mgr_ref, node_set, start_pair)
    assert mgr_opt.n_nodes == mgr_ref.n_nodes
    assert torch.equal(mgr_opt.valid_node_buffer, mgr_ref.valid_node_buffer)
    assert len(finder_opt.edges) == len(finder_ref.edges)
    for e_opt, e_ref in zip(finder_opt.edges, finder_ref.edges):
        assert e_opt[0] == e_ref[0] and e_opt[1] == e_ref[1]
        assert abs(e_opt[2] - e_ref[2]) < 1e-6


def test_linear_connector_prefix_early_out_is_bit_exact() -> None:
    """``LinearConnector.connect`` 前缀切片早退与全量评估逐位一致，且显著减少评估点数。"""
    import types

    from cannrobo._src.graph_planner.graph.connector_linear import LinearConnector
    from cannrobo._src.types.device_cfg import DeviceCfg

    compat.reset_for_tests()
    compat.patch_linear_connector_prefix_early_out()
    assert compat.patch_linear_connector_prefix_early_out() is False
    assert "linear_connector_prefix_early_out" in compat.applied()

    cfg = types.SimpleNamespace(
        device_cfg=DeviceCfg(device=CPU),
        cspace_similarity_threshold=0.05,
        steer_buffer_size=128,
    )

    class _Checker:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(feasibility_buffer_size=64)
            self.evaluated = 0

        def check(self, pts: torch.Tensor) -> torch.Tensor:
            self.evaluated += int(pts.shape[0])
            # 第 0 维超过 0.35 判定撞障，制造不同边在不同前缀位置早退。
            return pts[:, 0] <= 0.35

    checker_opt = _Checker()
    checker_ref = _Checker()
    conn_opt = LinearConnector(cfg)
    conn_ref = LinearConnector(cfg)
    w = torch.ones(4, dtype=torch.float32)
    conn_opt.set_dependencies(4, w, checker_opt.check)
    conn_ref.set_dependencies(4, w, checker_ref.check)

    start = torch.zeros(16, 4)
    start[:, 0] = torch.linspace(-0.2, 0.5, 16)
    goal = start.clone()
    goal[:, 0] += 1.5
    goal[0, 0] = 0.2  # 整条边可行

    res_opt = conn_opt.connect(start, goal)
    res_ref = LinearConnector.connect.__wrapped__(conn_ref, start, goal)
    assert torch.equal(res_opt.endpoint, res_ref.endpoint)
    assert torch.equal(res_opt.reached, res_ref.reached)
    assert torch.equal(res_opt.progressed, res_ref.progressed)
    assert checker_opt.evaluated < checker_ref.evaluated
