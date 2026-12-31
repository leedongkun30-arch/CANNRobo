#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""批量扫描：把 batch 放大到吞吐饱和，用来做"同等算力 / 同等带宽"的换算对比。

``tools/bench.py`` 的负载都很小，在 H200 和 M5 上都是启动受限，耗时不随 batch 变化，
直接拿它们除以硬件规格比没有意义。这里对两类负载扫 batch：

- ``fk``：带碰撞球的正运动学，单个 kernel，吞吐 = 构型数 / 秒；
- ``ik``：批量 IK（每个问题 ``--seeds`` 个种子），吞吐 = 问题数 / 秒，同时报成功率。

用法（两台机器同一脚本）::

    python tools/scale_bench.py --device mps  --out scale_mps.json
    python tools/scale_bench.py --device npu  --out scale_npu.json      # 昇腾，走 ascend 后端
    python tools/scale_bench.py --device cuda --out scale_h200.json     # 上游原生，不注入后端

``--device cuda`` 时上游按生产配置启用 CUDA graph（``--cuda-graph 0`` 可关）。
``--device npu`` 和 cpu/mps 一样注入本仓库的后端（``ascend``），因为 npu 上我们就是实现方。
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

BACKEND_FOR_DEVICE = {"cpu": "torch_ref", "mps": "mps", "npu": "ascend"}


def _sync(torch, device: str) -> None:
    if device == "cpu":
        return
    # npu 要先 import torch_npu 才有 torch.npu 命名空间；install("ascend") 已经做过。
    ns = getattr(torch, device, None)
    if ns is not None:
        ns.synchronize()


def _time(torch, device: str, fn, warmup: int, repeat: int) -> tuple[float, float]:
    """返回 (中位秒, 最小秒)。"""
    for _ in range(warmup):
        fn()
    _sync(torch, device)
    samples = []
    for _ in range(repeat):
        _sync(torch, device)
        start = time.perf_counter()
        fn()
        _sync(torch, device)
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), min(samples)


def run_fk(torch, device_cfg, device: str, batches: list[int], repeat: int) -> list[dict]:
    from cannrobo.kinematics import Kinematics, KinematicsCfg
    from cannrobo.types import JointState

    robot = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml", device_cfg=device_cfg))
    rows = []
    for batch in batches:
        gen = torch.Generator().manual_seed(0)
        q = (torch.rand(batch, robot.get_dof(), generator=gen) * 2.0 - 1.0).to(
            device_cfg.device, torch.float32
        )
        state = JointState.from_position(q, joint_names=robot.joint_names)
        median, best = _time(torch, device, lambda s=state: robot.compute_kinematics(s), 3, repeat)
        rows.append(
            {"batch": batch, "median_ms": median * 1e3, "min_ms": best * 1e3, "per_s": batch / best}
        )
        print(f"  fk  batch {batch:>8}  median {median * 1e3:9.3f} ms  {batch / best:14.0f} 构型/s")
    return rows


def run_ik(
    torch, device_cfg, device: str, batches: list[int], seeds: int, repeat: int, cuda_graph: bool
) -> list[dict]:
    from cannrobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
    from cannrobo.types import GoalToolPose, Pose

    rows = []
    for batch in batches:
        ik = InverseKinematics(
            InverseKinematicsCfg.create(
                robot="franka.yml",
                num_seeds=seeds,
                max_batch_size=batch,
                device_cfg=device_cfg,
                use_cuda_graph=cuda_graph,
            )
        )
        positions = torch.zeros(batch, 3, dtype=torch.float32)
        positions[:, 0] = torch.linspace(0.3, 0.7, batch)
        positions[:, 1] = torch.linspace(-0.3, 0.3, batch)
        positions[:, 2] = 0.4
        quaternions = torch.zeros(batch, 4, dtype=torch.float32)
        quaternions[:, 0] = 1.0
        goals = Pose(
            position=positions.to(device_cfg.device), quaternion=quaternions.to(device_cfg.device)
        )
        goal = GoalToolPose.from_poses({ik.tool_frames[0]: goals}, num_goalset=1)
        last: dict = {}

        def solve(g=goal, solver=ik, box=last):
            box["result"] = solver.solve_pose(g)

        median, best = _time(torch, device, solve, 2, repeat)
        success = float(last["result"].success.float().mean().item())
        rows.append(
            {
                "batch": batch,
                "seeds": seeds,
                "median_ms": median * 1e3,
                "min_ms": best * 1e3,
                "per_s": batch / best,
                "success": success,
            }
        )
        print(
            f"  ik  batch {batch:>8} x{seeds}  median {median * 1e3:9.2f} ms"
            f"  {batch / best:12.0f} 问题/s  成功率 {success:.3f}"
        )
        del ik
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps", "npu", "cuda"), required=True)
    parser.add_argument(
        "--cuda-graph",
        choices=("0", "1"),
        default="1",
        help="--device cuda / npu：是否启用 graph 捕获回放；mps/cpu 上忽略",
    )
    parser.add_argument("--fk-batches", type=int, nargs="*", default=[10**k for k in range(2, 7)])
    parser.add_argument("--ik-batches", type=int, nargs="*", default=[64, 256, 1024, 4096])
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch

    if args.device != "cuda":
        import cannrobo

        cannrobo.install(BACKEND_FOR_DEVICE[args.device])

    from cannrobo.types import DeviceCfg

    # cuda / npu 带下标：上游有若干处严格的 device 相等比较，``npu`` != ``npu:0``。
    device = (
        torch.device(args.device, 0)
        if args.device in ("cuda", "npu")
        else torch.device(args.device)
    )
    device_cfg = DeviceCfg(device=device, dtype=torch.float32)
    # cuda 走上游 CUDAGraph，npu 走 torch.npu.NPUGraph；mps/cpu 上没有 graph。
    cuda_graph = args.device in ("cuda", "npu") and args.cuda_graph == "1"
    graph_backend = None
    if cuda_graph:
        graph_backend = "cuda" if args.device == "cuda" else "npugraph"
    if args.device == "npu":
        from cannrobo import npugraph

        if cuda_graph and not npugraph.npugraph_available():
            parser.error(
                f"--cuda-graph 1 要求 torch.npu 支持 NPUGraph，当前缺少 "
                f"{npugraph.missing_npu_attrs()}"
            )
        # 关 graph 那一轮要是真基线：不传 use_cuda_graph 的 GraphExecutor 读的是这个开关。
        import cannrobo._src.runtime as cannrobo_runtime

        cannrobo_runtime.cuda_graphs = cuda_graph

    result = {
        "device": args.device,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "npu": torch.npu.get_device_name(0) if args.device == "npu" else None,
        "cuda_graph": cuda_graph,
        "graph_backend": graph_backend,
        "pypto_env": os.getenv("CANNROBO_PYPTO"),
        "fk": run_fk(torch, device_cfg, args.device, args.fk_batches, args.repeat),
        "ik": run_ik(
            torch, device_cfg, args.device, args.ik_batches, args.seeds, args.repeat, cuda_graph
        ),
    }
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
