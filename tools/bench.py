# SPDX-License-Identifier: Apache-2.0
"""CANNRobo（cpu / mps / npu）的可重复基准与性能画像脚本。

用法::

    python tools/bench.py --device cpu --out bench_cpu.json
    python tools/bench.py --device mps --out bench_mps.json --breakdown --count
    python tools/bench.py --device npu --out bench_npu.json --count      # 昇腾，走 ascend 后端
    python tools/bench.py --compare bench_cpu.json bench_mps.json      # 打印 mps/cpu 比值表

``--device cpu|mps|npu`` 都注入本仓库的后端（分别是 ``torch_ref`` / ``mps`` / ``ascend``）——
npu 上**我们就是实现方**，所以和 cpu/mps 同路径；只有 ``--device cuda`` 是上游原生基线，
不注入后端。

每个工作负载：构造（含上游 ``warmup``）-> 首轮（mps 上含 Metal 编译、npu 上含 PyPTO JIT
编译）-> ``--repeat`` 轮取中位数与最小值。mps / npu 下每轮前后设备同步。

``--breakdown`` 再跑 ``--profile-runs`` 轮，给每个后端算子（``launch_*``、
``self_collision_*``、``timeopt_solver`` 的 kernel、``trajectory_timeopt``、warp_ref 的
``autograd.Function`` 与 ``TorchMesh.query_point``；cpu 上是 ``wp.launch``）打点计时。mps 下
每次打点前后同步，所以打点轮的总时间会比未打点轮长，差值即"同步失真"，一并记录。
算子时间之外的部分记作"上游 Python 编排"。

``--count`` 用 ``torch.utils._python_dispatch.TorchDispatchMode`` 数一轮里 aten 算子的派发次数
（每次派发在 mps 上对应至少一次 Metal kernel 提交），按当前所在的后端算子归属；同时统计会触发
主机同步的派发（``_local_scalar_dense``、``nonzero``、拷到 cpu 的 ``_to_copy``、布尔掩码索引）、
**主机 -> 异步设备的张量构造**（``torch.tensor(device=mps)`` 这类，派发层看不见但会等队列排空）、
dtype 转换与非连续输入，并 monkeypatch ``Tensor.item/tolist/cpu/numpy/__bool__`` 等按调用点归因。

不改 src/。设备由 ``--device`` 选；``--mps-fallback 0``（默认）保证 mps 上没有算子静默回退 cpu。
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

BACKEND_FOR_DEVICE = {"cpu": "torch_ref", "mps": "mps", "npu": "ascend"}

#: 需要显式同步才能量到真实耗时的设备（启动是异步的）。
ASYNC_DEVICES = ("mps", "npu")

#: 仅 ``--device cuda``（上游原生 CUDA 基线，不注入 cannrobo 后端）时可为 True，由 --cuda-graph 设置。
USE_CUDA_GRAPH = False
POSITION_TOLERANCE = 0.005
ORIENTATION_TOLERANCE = 0.05
ALL_WORKLOADS = (
    "fk_1",
    "fk_64",
    "fk_1024",
    "ik_seeds_8",
    "ik_seeds_32",
    "ik_seeds_128",
    "ik_batch_64x32",
    "plan_pose_timeopt",
    "plan_pose_timeopt_invdyn",
    "mpc_step",
    "mesh_query_3000x2304",
    "mesh_query_warp_3000x2304",
    "plan_pose_mesh",
)
#: 会把设备端数据拉回主机（隐式同步）的 aten 派发。
SYNC_OPS = {"_local_scalar_dense", "nonzero", "masked_select", "item", "equal", "allclose"}


def _device_namespace(torch, device: str):
    """``torch.mps`` / ``torch.cuda`` / ``torch.npu``（npu 要先 import torch_npu 才注册）。"""
    if device == "npu":
        import importlib

        try:
            importlib.import_module("torch_npu")
        except ImportError:
            pass
    return getattr(torch, device, None)


def _synchronize(torch, device: str) -> None:
    ns = _device_namespace(torch, device) if device != "cpu" else None
    if ns is not None:
        ns.synchronize()


# ---------------------------------------------------------------------------
# 计时与计数基础设施
# ---------------------------------------------------------------------------


class Record:
    __slots__ = ("calls", "exclusive", "inclusive")

    def __init__(self) -> None:
        self.calls = 0
        self.inclusive = 0.0
        self.exclusive = 0.0


class Instrument:
    """算子打点：独占/包含时间、aten 派发计数、主机同步计数。"""

    def __init__(self, device: str, sync: bool):
        import torch

        self.torch = torch
        self.device = device
        self.sync = sync and device in ASYNC_DEVICES
        self.stack: list[str] = []
        self.child: list[float] = []
        self.times: dict[str, Record] = collections.defaultdict(Record)
        self.op_counts: dict[str, collections.Counter] = collections.defaultdict(
            collections.Counter
        )
        self.sync_ops: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        self.sync_sites: collections.Counter = collections.Counter()
        self.dtype_conv: collections.Counter = collections.Counter()
        self.noncontig: collections.Counter = collections.Counter()
        self.dtype_hist: collections.Counter = collections.Counter()
        self.py_sync: collections.Counter = collections.Counter()
        self._restore: list[Callable[[], None]] = []

    # -- 计时 ----------------------------------------------------------------

    def _sync(self) -> None:
        if self.sync:
            _synchronize(self.torch, self.device)

    def timed(self, fn: Callable, label: str) -> Callable:
        inst = self

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            inst._sync()
            t0 = time.perf_counter()
            inst.stack.append(label)
            inst.child.append(0.0)
            try:
                return fn(*args, **kwargs)
            finally:
                inst._sync()
                dt = time.perf_counter() - t0
                inst.stack.pop()
                child = inst.child.pop()
                rec = inst.times[label]
                rec.calls += 1
                rec.inclusive += dt
                rec.exclusive += dt - child
                if inst.child:
                    inst.child[-1] += dt

        wrapped._bench_wrapped = True  # type: ignore[attr-defined]
        return wrapped

    def _patch_attr(self, owner: Any, attr: str, value: Any) -> None:
        # 类上的方法可能定义在基类（如 Tensor.item 在 torch._C.TensorBase），恢复时要删掉
        # 子类上的遮蔽属性而不是把基类方法复制到子类上。
        if isinstance(owner, type) and attr not in owner.__dict__:
            setattr(owner, attr, value)
            self._restore.append(lambda: delattr(owner, attr))
            return
        original = owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)
        setattr(owner, attr, value)
        self._restore.append(lambda: setattr(owner, attr, original))

    def install_timers(self) -> list[str]:
        """给后端算子与 Warp 替代实现打点，返回打点目标列表。"""
        torch = self.torch
        labels: list[str] = []
        backends = sys.modules["curobo._src.curobolib.backends"]
        for name, module in backends._PROXIES.items():
            for attr, fn in list(vars(module).items()):
                if not callable(fn) or getattr(fn, "_bench_wrapped", False):
                    continue
                if not attr.startswith(("launch_", "self_collision_")):
                    continue
                if not getattr(fn, "__module__", "").startswith("cannrobo"):
                    continue
                label = f"{name}.{attr}"
                self._patch_attr(module, attr, self.timed(fn, label))
                labels.append(label)
        timeopt_mod = sys.modules.get(
            "curobo._src.curobolib.backends.cuda_core_backend.trajectory_timeopt"
        )
        if timeopt_mod is not None:
            for attr in ("sample", "interpolate_spline"):
                fn = getattr(timeopt_mod, attr, None)
                if fn is not None:
                    label = f"trajectory_timeopt.{attr}"
                    self._patch_attr(timeopt_mod, attr, self.timed(fn, label))
                    labels.append(label)
        # 时间最优重定时求解器：按 kernel 名打点。
        from cannrobo import compat

        solver_cls = compat._timeopt_solver_class()
        orig_launch = solver_cls._launch
        inst = self

        def _launch(self_solver, kernel_name, grid, *arguments):
            return inst.timed(
                lambda: orig_launch(self_solver, kernel_name, grid, *arguments),
                f"timeopt_solver.{kernel_name}",
            )()

        self._patch_attr(solver_cls, "_launch", _launch)
        labels.append("timeopt_solver.<kernel>")
        # TorchMesh 在 cpu 上也能跑（mesh_query 负载），两种设备都打点。
        from cannrobo.warp_ref.mesh import TorchMesh

        self._patch_attr(
            TorchMesh,
            "query_point",
            self.timed(TorchMesh.query_point, "warp_ref.TorchMesh.query_point"),
        )
        labels.append("warp_ref.TorchMesh.query_point")
        # warp_ref：autograd.Function 的 forward/backward、LM 步的 __call__、普通函数。
        if self.device != "cpu":
            from cannrobo import warp_ref

            for cls_name in warp_ref.__all__:
                obj = getattr(warp_ref, cls_name)
                if isinstance(obj, type) and issubclass(obj, torch.autograd.Function):
                    for method in ("forward", "backward"):
                        raw = obj.__dict__.get(method)
                        if raw is None:
                            continue
                        fn = raw.__func__ if isinstance(raw, staticmethod) else raw
                        label = f"warp_ref.{cls_name}.{method}"
                        self._patch_attr(obj, method, staticmethod(self.timed(fn, label)))
                        labels.append(label)
                elif isinstance(obj, type) and "__call__" in obj.__dict__:
                    label = f"warp_ref.{cls_name}.__call__"
                    self._patch_attr(obj, "__call__", self.timed(obj.__dict__["__call__"], label))
                    labels.append(label)
            for module_name, symbol in compat.WARP_KERNEL_PATCHES:
                if symbol == "sample_pose_reference":
                    module = sys.modules[module_name]
                    fn = module.__dict__[symbol]
                    self._patch_attr(
                        module, symbol, self.timed(fn, "warp_ref.sample_pose_reference")
                    )
            labels.append("warp_ref.sample_pose_reference")
        else:
            import warp as wp

            for attr in ("launch", "launch_tiled"):
                orig = getattr(wp, attr)

                def make(orig_fn):
                    def launch(kernel, *args, **kwargs):
                        key = getattr(kernel, "key", None) or getattr(kernel, "__name__", "?")
                        return inst.timed(lambda: orig_fn(kernel, *args, **kwargs), f"warp.{key}")()

                    return launch

                self._patch_attr(wp, attr, make(orig))
            labels.append("warp.<kernel>")
        return labels

    def uninstall(self) -> None:
        while self._restore:
            self._restore.pop()()

    # -- aten 派发计数 ----------------------------------------------------------

    def dispatch_mode(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        inst = self
        torch = self.torch

        class Counter(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                name = func.overloadpacket.__name__
                owner = inst.stack[-1] if inst.stack else "<upstream>"
                inst.op_counts[owner][name] += 1
                first = None
                noncontig = False
                for a in args:
                    if isinstance(a, torch.Tensor):
                        if first is None:
                            first = a
                        if a.dim() > 1 and not a.is_contiguous():
                            noncontig = True
                if first is not None:
                    inst.dtype_hist[str(first.dtype).replace("torch.", "")] += 1
                if noncontig:
                    inst.noncontig[name] += 1
                is_sync = name in SYNC_OPS
                if name in ("index", "index_put_", "index_put", "_index_put_impl_"):
                    idx = args[1] if len(args) > 1 else kwargs.get("indices")
                    if idx and any(
                        isinstance(t, torch.Tensor) and t.dtype == torch.bool for t in idx
                    ):
                        is_sync = True
                        name = name + "[bool mask]"
                if name in ("_to_copy", "to", "copy_"):
                    target_dtype = kwargs.get("dtype")
                    target_device = kwargs.get("device")
                    if name == "copy_" and len(args) > 1 and isinstance(args[1], torch.Tensor):
                        if args[0].dtype != args[1].dtype:
                            inst.dtype_conv[f"{args[1].dtype}->{args[0].dtype}"] += 1
                        if args[0].device.type != args[1].device.type:
                            is_sync = True
                            name = f"copy_[{args[1].device.type}->{args[0].device.type}]"
                    elif first is not None:
                        if target_dtype is not None and target_dtype != first.dtype:
                            inst.dtype_conv[f"{first.dtype}->{target_dtype}"] += 1
                        if (
                            target_device is not None
                            and torch.device(target_device).type != first.device.type
                        ):
                            is_sync = True
                            name = (
                                f"_to_copy[{first.device.type}->{torch.device(target_device).type}]"
                            )
                if is_sync:
                    inst.sync_ops[owner][name] += 1
                    inst.sync_sites[f"{name} @ {_caller_site()}"] += 1
                return func(*args, **kwargs)

        return Counter()

    # -- Python 层主机同步 ---------------------------------------------------------

    def install_py_sync_counters(self) -> None:
        torch = self.torch
        inst = self
        target = self.device

        def wrap(owner, attr, label):
            orig = getattr(owner, attr)

            def wrapped(self_or_arg, *args, **kwargs):
                tensor = self_or_arg if isinstance(self_or_arg, torch.Tensor) else None
                if tensor is None and args and isinstance(args[0], torch.Tensor):
                    tensor = args[0]
                if tensor is None or tensor.device.type == target:
                    inst.py_sync[f"{label} @ {_caller_site()}"] += 1
                return orig(self_or_arg, *args, **kwargs)

            self._patch_attr(owner, attr, wrapped)

        for attr in (
            "item",
            "tolist",
            "cpu",
            "numpy",
            "__bool__",
            "__float__",
            "__int__",
            "__index__",
            "nonzero",
        ):
            wrap(torch.Tensor, attr, f"Tensor.{attr}")
        wrap(torch, "nonzero", "torch.nonzero")

        # 主机列表 / cpu 张量 -> 异步设备。这条路在**派发层看不见**（不是 _to_copy），
        # 但在 mps 上会等整条命令队列排空，代价随队列深度线性涨（量过：队列深 0 / 800 /
        # 3200 时一次 0.21 / 2.0 / 7.0 ms）。曾经有一处这样的常量构造占了
        # plan_pose_timeopt 墙钟的 27.6%，而当时的 sync 计数是 0——所以单独记一类。
        if target in ASYNC_DEVICES:

            def wrap_h2d(owner: Any, attr: str, label: str, host_source: Callable) -> None:
                orig = getattr(owner, attr)

                def wrapped(*args, **kwargs):
                    if host_source(args, kwargs):
                        inst.py_sync[f"{label} @ {_caller_site()}"] += 1
                    return orig(*args, **kwargs)

                self._patch_attr(owner, attr, wrapped)

            def to_async_device(args: tuple, kwargs: dict) -> bool:
                device = kwargs.get("device")
                if device is None:
                    device = next(
                        (a for a in args[1:] if isinstance(a, (str, torch.device))), None
                    )
                return device is not None and torch.device(device).type == target

            def host_to_async(args: tuple, kwargs: dict) -> bool:
                return (
                    bool(args)
                    and isinstance(args[0], torch.Tensor)
                    and args[0].device.type == "cpu"
                    and to_async_device(args, kwargs)
                )

            def new_on_async(args: tuple, kwargs: dict) -> bool:
                return to_async_device((None, *args), kwargs)

            wrap_h2d(torch, "tensor", f"torch.tensor(device={target})", new_on_async)
            wrap_h2d(torch, "as_tensor", f"torch.as_tensor(device={target})", new_on_async)
            wrap_h2d(torch.Tensor, "to", f"Tensor.to({target}) from cpu", host_to_async)
        ns = _device_namespace(torch, target) if target in ASYNC_DEVICES else None
        if ns is not None:
            orig_sync = ns.synchronize

            def synchronize(*args, **kwargs):
                inst.py_sync[f"torch.{target}.synchronize @ {_caller_site()}"] += 1
                return orig_sync(*args, **kwargs)

            self._patch_attr(ns, "synchronize", synchronize)


def _caller_site() -> str:
    """最近的 cannrobo / 上游 curobo 调用帧，形如 ``xpu:kinematics.py:_write_jacobian``。"""
    frame = sys._getframe(2)
    fallback = "other"
    while frame is not None:
        filename = frame.f_code.co_filename
        if "cannrobo" in filename:
            return f"xpu:{os.path.basename(filename)}:{frame.f_code.co_name}"
        if "/curobo/" in filename and "site-packages/torch" not in filename:
            fallback = f"upstream:{os.path.basename(filename)}:{frame.f_code.co_name}"
            return fallback
        frame = frame.f_back
    return fallback


# ---------------------------------------------------------------------------
# 工作负载
# ---------------------------------------------------------------------------


class Workload:
    """``setup()`` 构造并预热，``run()`` 执行一次被测调用，``check()`` 返回是否成功。"""

    name = ""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.last: Any = None

    def setup(self) -> None:
        raise NotImplementedError

    def run(self) -> None:
        raise NotImplementedError

    def check(self) -> bool:
        return True

    def info(self) -> dict[str, Any]:
        return {}


class Context:
    def __init__(self, device: str):
        import torch

        self.torch = torch
        self.device_name = device
        # cuda / npu 带下标，与上游 DeviceCfg 默认的 cuda:0 一致（上游有严格的 device 相等比较）
        self.device = torch.device(device, 0) if device in ("cuda", "npu") else torch.device(device)

    def device_cfg(self):
        from cannrobo.types import DeviceCfg

        return DeviceCfg(device=self.device, dtype=self.torch.float32)

    def sync(self) -> None:
        if self.device_name != "cpu":
            _synchronize(self.torch, self.device_name)


class FK(Workload):
    def __init__(self, ctx: Context, batch: int):
        super().__init__(ctx)
        self.batch = batch
        self.name = f"fk_{batch}"

    def setup(self) -> None:
        from cannrobo.kinematics import Kinematics, KinematicsCfg
        from cannrobo.types import JointState

        torch = self.ctx.torch
        config = KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=self.ctx.device_cfg())
        self.robot = Kinematics(config)
        gen = torch.Generator().manual_seed(0)
        q = (torch.rand(self.batch, self.robot.get_dof(), generator=gen) - 0.5).to(self.ctx.device)
        self.state = JointState.from_position(q, joint_names=self.robot.joint_names)
        self.compute_spheres = bool(getattr(self.robot, "compute_spheres", True))

    def run(self) -> None:
        self.last = self.robot.compute_kinematics(self.state)

    def check(self) -> bool:
        spheres = self.last.robot_spheres
        return bool(self.ctx.torch.isfinite(self.last.tool_poses.position).all()) and (
            spheres is not None and spheres.shape[-2] > 0
        )

    def info(self) -> dict[str, Any]:
        return {
            "batch": self.batch,
            "compute_spheres": self.compute_spheres,
            "num_spheres": int(self.last.robot_spheres.shape[-2])
            if self.last is not None
            else None,
        }


def _goal_from_fk(solver, q_offsets):
    """用求解器自身的 FK 从 ``default + offsets`` 算目标位姿（保证可达）。"""
    from cannrobo.types import GoalToolPose, JointState, Pose

    q = solver.default_joint_position.view(1, -1) + q_offsets
    state = JointState.from_position(q, joint_names=solver.joint_names)
    tool = solver.compute_kinematics(state).tool_poses
    n = q.shape[0]
    pose = Pose(
        position=tool.position.reshape(n, 3).contiguous(),
        quaternion=tool.quaternion.reshape(n, 4).contiguous(),
    )
    return GoalToolPose.from_poses({solver.tool_frames[0]: pose}, num_goalset=1), tool


class IK(Workload):
    def __init__(self, ctx: Context, num_seeds: int, batch: int = 1):
        super().__init__(ctx)
        self.num_seeds = num_seeds
        self.batch = batch
        self.name = f"ik_seeds_{num_seeds}" if batch == 1 else f"ik_batch_{batch}x{num_seeds}"

    def setup(self) -> None:
        from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg

        torch = self.ctx.torch
        config = InverseKinematicsCfg.create(
            robot="franka.yml",
            num_seeds=self.num_seeds,
            max_batch_size=self.batch,
            device_cfg=self.ctx.device_cfg(),
            use_cuda_graph=USE_CUDA_GRAPH,
        )
        self.ik = InverseKinematics(config)
        gen = torch.Generator().manual_seed(0)
        offsets = (
            torch.rand(self.batch, self.ik.default_joint_position.numel(), generator=gen) - 0.5
        )
        offsets = (offsets * 0.6).to(self.ctx.device)
        if self.batch == 1:
            offsets.zero_()
            offsets[0, 0] = 0.2
        self.goal, self.goal_tool = _goal_from_fk(self.ik, offsets)

    def run(self) -> None:
        self.last = self.ik.solve_pose(self.goal)

    def check(self) -> bool:
        result = self.last
        return (
            bool(result.success.all()) and float(result.position_error.max()) < POSITION_TOLERANCE
        )

    def info(self) -> dict[str, Any]:
        result = self.last
        return {
            "num_seeds": self.num_seeds,
            "batch": self.batch,
            "success": int(result.success.sum()),
            "position_error_max": float(result.position_error.max()),
            "solve_time_ms": float(result.solve_time) * 1000.0,
        }


class PlanPose(Workload):
    def __init__(self, ctx: Context, name: str, inverse_dynamics: bool, mesh: bool = False):
        super().__init__(ctx)
        self.name = name
        self.inverse_dynamics = inverse_dynamics
        self.mesh = mesh

    def _scene(self, center):
        if not self.mesh:
            return "collision_test.yml"
        import trimesh

        ball = trimesh.creation.icosphere(subdivisions=2, radius=0.05)
        return {
            "cuboid": {
                "table": {"dims": [1.4, 1.4, 0.05], "pose": [0.0, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0]},
            },
            "mesh": {
                "ball": {
                    "pose": [*center, 1.0, 0.0, 0.0, 0.0],
                    "vertices": ball.vertices.astype("float32").tolist(),
                    "faces": ball.faces.astype("int32").reshape(-1).tolist(),
                }
            },
        }

    def setup(self) -> None:
        from cannrobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from cannrobo.types import GoalToolPose, JointState

        torch = self.ctx.torch
        device = self.ctx.device
        probe = MotionPlanner(
            MotionPlannerCfg.create(
                robot="franka.yml",
                graph_planner_algorithm="prm",
                use_cuda_graph=USE_CUDA_GRAPH,
                device_cfg=self.ctx.device_cfg(),
            )
        )
        self.q_start = JointState.from_position(
            probe.default_joint_state.position.unsqueeze(0), joint_names=probe.joint_names
        )
        if self.mesh:
            start_tool = probe.compute_kinematics(self.q_start).tool_poses
            start_position = start_tool.position.reshape(3).clone()
            quaternion = start_tool.quaternion.reshape(4).clone()
            offset = torch.tensor([0.0, 0.3, 0.0], device=device)
            goal_position = start_position + offset
            center = (start_position + 0.5 * offset).tolist()
            self.goal = GoalToolPose(
                probe.tool_frames,
                goal_position.view(1, 1, 1, 1, 3).contiguous(),
                quaternion.view(1, 1, 1, 1, 4).contiguous(),
            )
            self.goal_position = goal_position
        else:
            q_goal = self.q_start.clone()
            q_goal.position[:, 0] += 0.2
            self.goal = probe.compute_kinematics(q_goal).tool_poses.as_goal()
            self.goal_position = probe.compute_kinematics(q_goal).tool_poses.position.reshape(3)
            center = None
        probe.destroy()
        self.planner = MotionPlanner(
            MotionPlannerCfg.create(
                robot="franka.yml",
                scene_model=self._scene(center),
                graph_planner_algorithm="prm",
                enable_inverse_dynamics=self.inverse_dynamics,
                enable_timeopt=True,
                position_tolerance=POSITION_TOLERANCE,
                orientation_tolerance=ORIENTATION_TOLERANCE,
                use_cuda_graph=USE_CUDA_GRAPH,
                device_cfg=self.ctx.device_cfg(),
            )
        )
        self.planner.warmup(enable_graph=True, num_warmup_iterations=1)

    def run(self) -> None:
        self.last = self.planner.plan_pose(
            self.goal, self.q_start, max_attempts=2 if self.mesh else 1, enable_graph_attempt=0
        )

    def check(self) -> bool:
        result = self.last
        if result is None or not bool(result.success.any()):
            return False
        from cannrobo.types import JointState

        plan = result.get_interpolated_plan()[:, 0]
        arm = [plan.joint_names.index(n) for n in self.q_start.joint_names]
        end = JointState.from_position(
            plan.position[:, -1, arm], joint_names=self.q_start.joint_names
        )
        tool = self.planner.compute_kinematics(end).tool_poses.position.reshape(3)
        return float((tool - self.goal_position).norm()) < POSITION_TOLERANCE

    def info(self) -> dict[str, Any]:
        result = self.last
        return {
            "inverse_dynamics": self.inverse_dynamics,
            "mesh_obstacle": self.mesh,
            "solve_time_ms": float(result.solve_time) * 1000.0 if result is not None else None,
            "timeopt_time_ms": float(getattr(result, "timeopt_time", 0.0) or 0.0) * 1000.0,
            "trajectory_source": str(getattr(result, "trajectory_source", "")),
        }


class MPCStep(Workload):
    name = "mpc_step"
    WARMUP_STEPS = 5

    def setup(self) -> None:
        from cannrobo.model_predictive_control import (
            ModelPredictiveControl,
            ModelPredictiveControlCfg,
        )
        from cannrobo.types import GoalToolPose, JointState

        torch = self.ctx.torch
        config = ModelPredictiveControlCfg.create(
            robot="franka.yml",
            scene_model="collision_table.yml",
            use_cuda_graph=USE_CUDA_GRAPH,
            optimization_dt=0.025,
            interpolation_steps=4,
            num_seeds=1,
            device_cfg=self.ctx.device_cfg(),
        )
        self.mpc = ModelPredictiveControl(config)

        def state(position, velocity=None, acceleration=None):
            s = JointState.from_position(position, joint_names=self.mpc.joint_names)
            s.velocity = torch.zeros_like(position) if velocity is None else velocity
            s.acceleration = torch.zeros_like(position) if acceleration is None else acceleration
            return s

        self._state = state
        self.current = state(self.mpc.default_joint_position.clone().unsqueeze(0))
        self.mpc.setup(self.current)
        goal_poses = self.mpc.compute_kinematics(self.current).tool_poses.to_dict()
        goal_poses[self.mpc.tool_frames[0]].position[..., 1] += 0.2
        goal = GoalToolPose.from_poses(
            goal_poses, ordered_tool_frames=self.mpc.tool_frames, num_goalset=1
        )
        assert self.mpc.update_goal_tool_poses(goal, run_ik=False)
        self.goal_position = goal.position.reshape(-1, 3)[0]
        for _ in range(self.WARMUP_STEPS):
            self.run()

    def run(self) -> None:
        result = self.mpc.optimize_action_sequence(self.current)
        actions = result.action_sequence
        self.current = self._state(
            actions.position[:, 1, :].detach().clone(),
            actions.velocity[:, 1, :].detach().clone(),
            actions.acceleration[:, 1, :].detach().clone(),
        )
        self.last = result

    def check(self) -> bool:
        return bool(self.ctx.torch.isfinite(self.last.action_sequence.position).all())

    def info(self) -> dict[str, Any]:
        tool = self.mpc.compute_kinematics(self.current).tool_poses.position.reshape(-1, 3)[0]
        return {
            "feasible": bool(self.last.success.all()),
            "position_error_m": float((tool - self.goal_position).norm()),
        }


def _torus_and_points(ctx: Context, n_points: int = 3000):
    import numpy as np
    import trimesh

    mesh = trimesh.creation.torus(0.3, 0.1, major_sections=48, minor_sections=24)
    gen = np.random.default_rng(0)
    pts = ((gen.random((n_points, 3)) - 0.5) * 1.2).astype("float32")
    return mesh, pts


class MeshQuery(Workload):
    name = "mesh_query_3000x2304"

    def setup(self) -> None:
        from cannrobo.warp_ref.mesh import TorchMesh

        mesh, pts = _torus_and_points(self.ctx)
        self.mesh = TorchMesh.from_trimesh(mesh, self.ctx.device)
        self.points = self.ctx.torch.as_tensor(pts, device=self.ctx.device)
        self.num_faces = int(mesh.faces.shape[0])

    def run(self) -> None:
        self.last = self.mesh.query_point(self.points, 1.0)

    def check(self) -> bool:
        return bool(self.last.result.any())

    def info(self) -> dict[str, Any]:
        return {"points": int(self.points.shape[0]), "triangles": self.num_faces}


class MeshQueryWarp(Workload):
    """cpu 上游真实路径的参考：Warp ``wp.Mesh`` + ``mesh_query_point``（只在 cpu 有效）。"""

    name = "mesh_query_warp_3000x2304"

    def setup(self) -> None:
        if self.ctx.device_name != "cpu":
            raise RuntimeError("Warp 只有 cpu 设备")
        import numpy as np
        import warp as wp

        wp.init()
        mesh, pts = _torus_and_points(self.ctx)
        self.num_faces = int(mesh.faces.shape[0])
        v = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device="cpu")
        f = wp.array(np.ravel(mesh.faces).astype(np.int32), dtype=wp.int32, device="cpu")
        self.wp_mesh = wp.Mesh(points=v, indices=f)
        self.pts = wp.array(pts, dtype=wp.vec3, device="cpu")
        self.max_d = wp.array(
            np.full(pts.shape[0], 1.0, dtype=np.float32), dtype=float, device="cpu"
        )
        self.out_sign = wp.zeros(pts.shape[0], dtype=float, device="cpu")
        self.out_dist = wp.zeros(pts.shape[0], dtype=float, device="cpu")

        @wp.kernel
        def kernel(
            mesh_id: wp.uint64,
            points: wp.array(dtype=wp.vec3),
            max_d: wp.array(dtype=float),
            out_sign: wp.array(dtype=float),
            out_dist: wp.array(dtype=float),
        ):
            tid = wp.tid()
            r = wp.mesh_query_point(mesh_id, points[tid], max_d[tid])
            if r.result:
                cl = wp.mesh_eval_position(mesh_id, r.face, r.u, r.v)
                out_sign[tid] = r.sign
                out_dist[tid] = wp.length(cl - points[tid])
            else:
                out_sign[tid] = 0.0
                out_dist[tid] = 0.0

        self.kernel = kernel
        self.wp = wp

    def run(self) -> None:
        self.wp.launch(
            self.kernel,
            dim=self.pts.shape[0],
            inputs=[self.wp_mesh.id, self.pts, self.max_d, self.out_sign, self.out_dist],
            device="cpu",
        )
        self.wp.synchronize()

    def check(self) -> bool:
        return bool((self.out_dist.numpy() > 0).any())

    def info(self) -> dict[str, Any]:
        return {"points": int(self.pts.shape[0]), "triangles": self.num_faces, "engine": "warp-cpu"}


def make_workload(name: str, ctx: Context) -> Workload:
    if name.startswith("fk_"):
        return FK(ctx, int(name.split("_")[1]))
    if name.startswith("ik_seeds_"):
        return IK(ctx, int(name.rsplit("_", 1)[1]))
    if name.startswith("ik_batch_"):
        batch, seeds = name[len("ik_batch_") :].split("x")
        return IK(ctx, int(seeds), int(batch))
    if name == "plan_pose_timeopt":
        return PlanPose(ctx, name, inverse_dynamics=False)
    if name == "plan_pose_timeopt_invdyn":
        return PlanPose(ctx, name, inverse_dynamics=True)
    if name == "plan_pose_mesh":
        return PlanPose(ctx, name, inverse_dynamics=False, mesh=True)
    if name == "mpc_step":
        return MPCStep(ctx)
    if name == "mesh_query_3000x2304":
        return MeshQuery(ctx)
    if name == "mesh_query_warp_3000x2304":
        return MeshQueryWarp(ctx)
    raise ValueError(f"未知工作负载 {name!r}")


# ---------------------------------------------------------------------------
# 执行
# ---------------------------------------------------------------------------


def _time_once(ctx: Context, fn: Callable[[], None]) -> float:
    ctx.sync()
    t0 = time.perf_counter()
    fn()
    ctx.sync()
    return (time.perf_counter() - t0) * 1000.0


def run_workload(name: str, ctx: Context, args) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "device": ctx.device_name}
    try:
        work = make_workload(name, ctx)
        t0 = time.perf_counter()
        work.setup()
        ctx.sync()
        out["setup_s"] = time.perf_counter() - t0
        out["first_ms"] = _time_once(ctx, work.run)
        out["first_ok"] = work.check()
        samples = [_time_once(ctx, work.run) for _ in range(args.repeat)]
        out["samples_ms"] = samples
        out["median_ms"] = statistics.median(samples)
        out["min_ms"] = min(samples)
        out["max_ms"] = max(samples)
        out["ok"] = work.check()
        out["info"] = work.info()
        print(
            f"  {name:<28s} setup {out['setup_s']:7.1f}s  first {out['first_ms']:10.1f} ms"
            f"  median {out['median_ms']:10.1f} ms  min {out['min_ms']:10.1f} ms  ok={out['ok']}",
            flush=True,
        )
        if args.breakdown and not name.startswith("mesh_query_warp"):
            out["breakdown"] = _breakdown(ctx, work, args)
        if args.count and not name.startswith("mesh_query_warp"):
            out["counts"] = _count(ctx, work)
    except Exception as exc:  # noqa: BLE001 - 基准要继续跑其它负载
        import traceback

        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()
        print(f"  {name:<28s} ERROR {out['error']}", flush=True)
    return out


def _breakdown(ctx: Context, work: Workload, args) -> dict[str, Any]:
    inst = Instrument(ctx.device_name, sync=True)
    try:
        inst.install_timers()
        walls = [_time_once(ctx, work.run) for _ in range(args.profile_runs)]
    finally:
        inst.uninstall()
    wall = sum(walls) / len(walls)
    rows = []
    for label, rec in inst.times.items():
        rows.append(
            {
                "op": label,
                "calls": rec.calls / args.profile_runs,
                "exclusive_ms": rec.exclusive * 1000.0 / args.profile_runs,
                "inclusive_ms": rec.inclusive * 1000.0 / args.profile_runs,
            }
        )
    rows.sort(key=lambda r: -r["exclusive_ms"])
    op_total = sum(r["exclusive_ms"] for r in rows)
    result = {
        "instrumented_wall_ms": wall,
        "profile_runs": args.profile_runs,
        "operator_ms": op_total,
        "orchestration_ms": wall - op_total,
        "ops": rows,
    }
    print(
        f"    [breakdown] wall {wall:.1f} ms = ops {op_total:.1f} + upstream {wall - op_total:.1f}"
    )
    for r in rows[:8]:
        print(
            f"      {r['op']:<52s} {r['calls']:8.1f} calls  {r['exclusive_ms']:9.1f} ms"
            f"  ({r['exclusive_ms'] / max(wall, 1e-9) * 100:5.1f}%)"
        )
    return result


def _count(ctx: Context, work: Workload) -> dict[str, Any]:
    inst = Instrument(ctx.device_name, sync=False)
    try:
        inst.install_timers()
        inst.install_py_sync_counters()
        with inst.dispatch_mode():
            work.run()
    finally:
        inst.uninstall()
    per_owner = {}
    total = 0
    for owner, counter in inst.op_counts.items():
        n = sum(counter.values())
        total += n
        calls = inst.times[owner].calls if owner in inst.times else 1
        per_owner[owner] = {
            "aten_ops": n,
            "calls": calls,
            "ops_per_call": n / max(calls, 1),
            "top": counter.most_common(6),
        }
    sync_total = sum(sum(c.values()) for c in inst.sync_ops.values())
    result = {
        "aten_ops_total": total,
        "per_owner": dict(sorted(per_owner.items(), key=lambda kv: -kv[1]["aten_ops"])),
        "sync_ops_total": sync_total,
        "sync_ops_by_owner": {k: dict(v) for k, v in inst.sync_ops.items()},
        "sync_sites": inst.sync_sites.most_common(30),
        "py_sync_sites": inst.py_sync.most_common(30),
        "dtype_conversions": dict(inst.dtype_conv),
        "dtype_hist": dict(inst.dtype_hist),
        "noncontiguous_input_ops": inst.noncontig.most_common(12),
        "noncontiguous_input_total": sum(inst.noncontig.values()),
    }
    print(
        f"    [count] aten dispatches {total}, host-sync dispatches {sync_total}, "
        f"noncontig-input ops {result['noncontiguous_input_total']}"
    )
    for owner, row in list(result["per_owner"].items())[:8]:
        print(f"      {owner:<52s} {row['aten_ops']:8d} ops  {row['ops_per_call']:8.1f} /call")
    return result


def _machine_meta(device: str) -> dict[str, Any]:
    import torch

    return {
        "device": device,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "cuda_graph": USE_CUDA_GRAPH,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        **_graph_meta(device),
        **(_npu_meta(torch) if device == "npu" else {}),
    }


def _graph_meta(device: str) -> dict[str, Any]:
    """这一轮 graph 到底开没开：区分"请求开"和"运行时真的开着"。

    ``cuda_graph`` 只是命令行请求；真正决定 ``GraphExecutor`` 要不要捕获的是
    ``runtime.cuda_graphs`` 加上设备门。两个都记下来，省得事后分不清一轮数字是开 graph
    还是关 graph 跑出来的。
    """
    if device == "cuda":
        return {"graph_backend": "cuda" if USE_CUDA_GRAPH else None}
    if device != "npu":
        return {"graph_backend": None}
    import cannrobo._src.runtime as cannrobo_runtime

    from cannrobo import npugraph

    available = npugraph.npugraph_available()
    active = bool(USE_CUDA_GRAPH and cannrobo_runtime.cuda_graphs and available)
    return {
        "graph_backend": "npugraph" if active else None,
        "runtime_cuda_graphs": cannrobo_runtime.cuda_graphs,
        "npugraph_available": available,
        "npugraph_missing_attrs": npugraph.missing_npu_attrs(),
        # 捕获失败而退回逐个启动的 capture_fn：开了 graph 却没加速时先看这里。
        "npugraph_capture_fallbacks": npugraph.capture_fallbacks(),
        # captures>0 才说明这一轮真的在走 NPUGraph；capture_seconds 是首次捕获的总开销。
        **{f"npugraph_{k}": v for k, v in npugraph.capture_stats().items()},
    }


def _npu_meta(torch) -> dict[str, Any]:
    """昇腾侧的环境身份：torch_npu 版本、soc、物理卡号、PyPTO 是否真的在分派。"""
    meta: dict[str, Any] = {
        "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        "pypto_env": os.getenv("CANNROBO_PYPTO"),
    }
    try:
        import torch_npu

        meta["torch_npu"] = torch_npu.__version__
        meta["npu_name"] = torch.npu.get_device_name(0)
    except Exception as exc:  # noqa: BLE001 — 元信息，拿不到就记原因
        meta["torch_npu"] = f"<{exc}>"
    try:
        from cannrobo import pypto

        meta["pypto_available"] = pypto.is_available()
        meta["pypto_dispatching"] = pypto.should_dispatch(torch.zeros(1, device="npu:0"))
    except Exception as exc:  # noqa: BLE001
        meta["pypto_available"] = f"<{exc}>"
    return meta


def _compare_labels(data: list[dict[str, Any]]) -> list[str]:
    """列名：设备名；同一设备出现多次时用 PyPTO 开关 / 文件序号区分。"""
    labels = [
        f"{d['meta']['device']}-nopypto"
        if d["meta"].get("pypto_env") == "0"
        else d["meta"]["device"]
        for d in data
    ]
    # 还有重名的（同设备、同开关跑了两份）就加文件序号。
    return [f"{name}#{i + 1}" if labels.count(name) > 1 else name for i, name in enumerate(labels)]


def compare(paths: list[str]) -> None:
    data = []
    for p in paths:
        with open(p) as fh:
            data.append(json.load(fh))
    labels = _compare_labels(data)
    by_dev = dict(zip(labels, (d["workloads"] for d in data)))
    if len(by_dev) < 2:
        raise SystemExit("--compare 需要至少两个结果文件（设备或 PyPTO 开关不同）")
    # 基准列：有 cpu 就用 cpu（和原来的 mps/cpu 表一致），否则用第一个文件。
    base_name = "cpu" if "cpu" in by_dev else labels[0]
    base = by_dev.pop(base_name)
    header = f"{'workload':<28s} {base_name + ' median':>12s} {base_name + ' min':>10s}"
    for dev in by_dev:
        header += (
            f" {dev + ' first':>11s} {dev + ' median':>12s} {dev + ' min':>10s}"
            f" {dev + '/' + base_name:>8s}"
        )
    print(header)

    def f(row, key):
        return f"{row[key]:.1f}" if row and key in row else "-"

    for name in ALL_WORKLOADS:
        b = base.get(name)
        others = {dev: rows.get(name) for dev, rows in by_dev.items()}
        if b is None and not any(others.values()):
            continue
        line = f"{name:<28s} {f(b, 'median_ms'):>12s} {f(b, 'min_ms'):>10s}"
        for row in others.values():
            ratio = "-"
            if b and row and "median_ms" in b and "median_ms" in row:
                ratio = f"{row['median_ms'] / b['median_ms']:.2f}"
            line += (
                f" {f(row, 'first_ms'):>11s} {f(row, 'median_ms'):>12s}"
                f" {f(row, 'min_ms'):>10s} {ratio:>8s}"
            )
        print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=("cpu", "mps", "npu", "cuda"), default="cpu")
    parser.add_argument(
        "--cuda-graph",
        choices=("0", "1"),
        default="1",
        help=(
            "--device cuda / npu：是否启用 graph 捕获回放（cuda 走上游 CUDAGraph，"
            "npu 走 torch.npu.NPUGraph）。上游的生产配置是启用；mps/cpu 上没有 graph，"
            "这个开关被忽略"
        ),
    )
    parser.add_argument("--workloads", nargs="*", default=list(ALL_WORKLOADS))
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--profile-runs", type=int, default=1, help="--breakdown 的打点轮数")
    parser.add_argument("--breakdown", action="store_true", help="按后端算子分解时间")
    parser.add_argument("--count", action="store_true", help="统计 aten 派发数与主机同步点")
    parser.add_argument("--mps-fallback", choices=("0", "1"), default="0")
    parser.add_argument("--out", default=None, help="JSON 输出路径")
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="比较多个 JSON（有 cpu 则以 cpu 为基准列；同设备多份按 PyPTO 开关区分）",
    )
    args = parser.parse_args(argv)

    if args.compare:
        compare(args.compare)
        return 0

    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = args.mps_fallback
    import torch

    global USE_CUDA_GRAPH
    if args.device == "cuda":
        # 上游原生 CUDA 基线：不注入后端、不打补丁；打点与派发计数依赖 cannrobo，不支持。
        if args.breakdown or args.count:
            parser.error("--breakdown / --count 不支持 --device cuda")
        USE_CUDA_GRAPH = args.cuda_graph == "1"
    else:
        import cannrobo

        if cannrobo.installed() is None:
            cannrobo.install(BACKEND_FOR_DEVICE[args.device])
        if args.device == "npu":
            from cannrobo import npugraph

            want = args.cuda_graph == "1"
            if want and not npugraph.npugraph_available():
                parser.error(
                    f"--cuda-graph 1 要求 torch.npu 支持 NPUGraph，当前缺少 "
                    f"{npugraph.missing_npu_attrs()}"
                )
            USE_CUDA_GRAPH = want
            # 关 graph 的那一轮要是真基线：有些 GraphExecutor 不传 use_cuda_graph，
            # 走的是 runtime.cuda_graphs，光把 solver 配置置 False 关不干净。
            import cannrobo._src.runtime as cannrobo_runtime

            cannrobo_runtime.cuda_graphs = want
    torch.manual_seed(0)
    ctx = Context(args.device)
    workloads = [
        w
        for w in args.workloads
        if not (w.startswith("mesh_query_warp") and args.device != "cpu")
        and not (w.startswith("mesh_query") and args.device == "cuda")  # TorchMesh 是本仓库的实现
    ]
    print(
        f"device={args.device} torch={torch.__version__} repeat={args.repeat} workloads={workloads}"
    )
    results = {"meta": _machine_meta(args.device), "args": vars(args), "workloads": {}}
    for name in workloads:
        results["workloads"][name] = run_workload(name, ctx, args)
        # 捕获失败只在 executor 第一次初始化时才知道，所以每跑完一个负载刷一遍。
        results["meta"].update(_graph_meta(args.device))
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1, ensure_ascii=False)
    meta = results["meta"]
    if meta.get("graph_backend") == "npugraph":
        attempted = int(meta["npugraph_attempted"])
        captured = int(meta["npugraph_captured"])
        fallback = int(meta["npugraph_fallback"])
        print(
            f"  NPUGraph: {attempted} 个 executor 尝试捕获，成功 {captured}、退回 {fallback}"
            f"（没吃到 graph 的比例 {fallback / attempted:.0%}）；"
            f"首次捕获总开销 {meta['npugraph_capture_seconds'] * 1e3:.0f} ms"
            if attempted
            else "  NPUGraph: 一个 executor 都没尝试捕获"
        )
    fallbacks = meta.get("npugraph_capture_fallbacks") or {}
    if fallbacks:
        print(f"  注意：{len(fallbacks)} 个 capture_fn 捕获不了、退回逐个启动：")
        for fn_name, info in fallbacks.items():
            print(
                f"    {fn_name} ({info['failed']}/{info['attempted']} 个 executor): "
                f"{info['reason'][:100]}"
            )
    if args.out:
        print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
