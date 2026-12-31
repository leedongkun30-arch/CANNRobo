# SPDX-License-Identifier: Apache-2.0
"""用 FetchBench（CoRL 2024）的 benchmark 场景做跨设备碰撞 parity。

用例来自 https://github.com/princeton-vl/FetchBench-CORL2024（BSD-3-Clause），
索引在 ``tests/data/fetchbench_cases.json``（100 个场景 × 60 个任务），几何由
``tools/fetchbench_extract.py`` 从上游的 ``asset_release`` 包提取——**那个包不随本仓库
分发**（其中 Acronym 部分是 CC BY-NC 4.0），所以没有清单时这一组整体跳过。

清单位置：``CANNROBO_FETCHBENCH`` 指定，或默认 ``golden/fetchbench/manifest.json``。

## 测什么，以及为什么不测规划成功率

这里**不**断言"规划成功"。FetchBench 是一个用来暴露方法失败的基准——它报的是成功率，
没有"必须通过"的判据，拿它当 pass/fail 会把一个基准变成一个随环境飘的测试。

真正有确定 oracle 的是：**同一个场景、同一批球，cpu 上的 `torch_ref` 与加速设备
（mps / npu）必须给出同样的碰撞距离与梯度**。所以这一组把 FetchBench 的场景当
**输入复杂度**用——真实货架 / 抽屉 / 桌面的凹面网格、几十个碰撞体、物体密集摆放——
来验我们这条碰撞 + 网格 SDF 的链路，判据和 ``tests/test_warp_ref_mesh.py`` 一致。

规划成功率那种评测属于 ``tools/`` 下的基准脚本，不属于 pytest。
"""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest
import torch

CPU = torch.device("cpu")
#: 每个用例取前几个任务（一个任务 = 一组物体摆放）。清单里每个用例最多 60 个。
TASKS_PER_CASE = 2
#: 参与 parity 的用例数上限——这一组是正确性而不是覆盖率，不需要跑满 100 个。
MAX_CASES = 4
RTOL, ATOL = 2e-4, 2e-4


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return bool(getattr(torch, "npu", None) and torch.npu.is_available())


def _accel_device_names() -> tuple[str, ...]:
    names = []
    if torch.backends.mps.is_available():
        names.append("mps")
    if _npu_available():
        names.append("npu")
    return tuple(names) or ("mps",)


ACCEL_DEVICE_NAMES = _accel_device_names()


try:  # 复用现有网格测试的注入 helper（同一条依赖：上游 curobo + trimesh）
    import test_warp_ref_mesh as mesh_tests
except Exception:  # noqa: BLE001 - 缺依赖时整组会被 requires_deps 跳过
    mesh_tests = None


def _manifest_path() -> pathlib.Path:
    env = os.getenv("CANNROBO_FETCHBENCH")
    if env:
        return pathlib.Path(env).expanduser()
    return pathlib.Path(__file__).resolve().parent.parent / "golden/fetchbench/manifest.json"


def _deps_ok() -> bool:
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("curobo", "trimesh"))


requires_manifest = pytest.mark.skipif(
    not _manifest_path().is_file(),
    reason=(
        "环境条件：没有 FetchBench 清单。先下 asset_release 包，再跑 "
        "tools/fetchbench_extract.py --asset-path ... --out golden/fetchbench"
    ),
)
requires_deps = pytest.mark.skipif(not _deps_ok(), reason="环境条件：需要上游 curobo 与 trimesh")


@pytest.fixture(scope="module", autouse=True)
def _init_warp() -> None:
    """同 ``tests/test_warp_ref_mesh.py``：初始化 Warp（cpu）并打开 tiled 多 lane。

    cpu 这一侧跑的是**上游 Warp CPU**（本仓库的约定：cpu 走 Warp，mps / npu 由 compat
    换成 ``warp_ref``），所以它就是这一组的 oracle。
    """
    if not _deps_ok():
        return
    import warp as wp

    from cannrobo import compat

    compat.enable_warp_cpu_blocks()
    wp.init()
    compat.patch_module_torch_namespace(
        "curobo._src.geom.collision.wp_autograd", "test", compat.NON_CUDA_LAUNCH_POLICY_SM_COUNT
    )
    if _npu_available():
        for name, (reason, dtype_checked) in compat.UINT32_ONES_MODULES.items():
            compat.patch_module_uint32_ones(name, reason, dtype_checked)


@pytest.fixture(scope="module")
def manifest() -> dict:
    path = _manifest_path()
    data = json.loads(path.read_text())
    data["_root"] = path.parent
    return data


def _case_ids(data: dict) -> list[str]:
    return [c["name"] for c in data["cases"][:MAX_CASES]]


def _scene_cfg(case: dict, root: pathlib.Path, task: dict):
    """把清单里的一个 (用例, 任务) 变成 cuRobo 的 ``SceneCfg``。

    位姿都是 ``[x, y, z, qw, qx, qy, qz]``（提取时已从 IsaacGym 的 xyzw 搬好），
    场景网格在提取时已经烤成 Z-up，所以这里直接用，不再做任何坐标变换。
    """
    import trimesh
    from cannrobo._src.geom.types import Mesh, SceneCfg

    meshes = []
    for i, rel in enumerate(case["scene_meshes"]):
        loaded = trimesh.load_mesh(str(root / rel))
        meshes.append(
            Mesh(
                name=f"scene_{i}",
                pose=list(case["scene_pose"]),
                vertices=np.asarray(loaded.vertices, dtype=np.float32),
                faces=np.asarray(loaded.faces, dtype=np.int32),
            )
        )
    for j, (obj, pose) in enumerate(zip(case["objects"], task["object_poses"])):
        loaded = trimesh.load_mesh(str(root / obj["mesh"]))
        meshes.append(
            Mesh(
                name=f"obj_{j}",
                pose=list(pose),
                vertices=np.asarray(loaded.vertices, dtype=np.float32),
                faces=np.asarray(loaded.faces, dtype=np.int32),
            )
        )
    return SceneCfg(mesh=meshes)


def _build_scene(cfg, device: torch.device):
    from cannrobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from cannrobo._src.types.device_cfg import DeviceCfg

    return SceneCollision.from_config(
        SceneCollisionCfg(device_cfg=DeviceCfg(device=device, dtype=torch.float32), scene_model=cfg)
    )


def _query_spheres(seed: int, batch: int, horizon: int, count: int) -> torch.Tensor:
    """在场景前方的工作空间里撒一批查询球（形状 ``(b, h, n, 4)``）。"""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.rand(batch, horizon, count, 3, generator=gen)
    centers[..., 0] = centers[..., 0] * 0.9 + 0.1  # x ∈ [0.1, 1.0]
    centers[..., 1] = centers[..., 1] * 0.8 - 0.4  # y ∈ [-0.4, 0.4]
    centers[..., 2] = centers[..., 2] * 0.8  # z ∈ [0, 0.8]
    radii = torch.rand(batch, horizon, count, 1, generator=gen) * 0.03 + 0.01
    return torch.cat((centers, radii), dim=-1)


def _run(scene, spheres: torch.Tensor, swept: bool):
    from cannrobo._src.geom.collision.buffer_collision import CollisionBuffer

    device = scene.device_cfg.device
    x = spheres.to(device).clone().requires_grad_(True)
    buffer = CollisionBuffer.from_shape(x.shape, scene.device_cfg)
    weight = torch.tensor([1.0], device=device)
    eta = torch.tensor([0.03], device=device)
    if swept:
        out = scene.checker.get_swept_sphere_distance(
            scene.data,
            x,
            buffer,
            weight,
            eta,
            torch.tensor([0.1], device=device),
            True,
            None,
            True,
        )
    else:
        out = scene.checker.get_sphere_distance(scene.data, x, buffer, weight, eta, None, True)
    cotangent = torch.randn(out.shape, generator=torch.Generator().manual_seed(9)).to(device)
    (grad,) = torch.autograd.grad(out, (x,), cotangent)
    return out.detach().cpu(), buffer.gradient.detach().cpu(), grad.cpu()


@requires_deps
@requires_manifest
def test_manifest_matches_the_vendored_index(manifest: dict) -> None:
    """清单里的用例必须是索引的子集，且字段齐全——提取工具改坏了这里会先红。"""
    index = json.loads(
        (pathlib.Path(__file__).resolve().parent / "data/fetchbench_cases.json").read_text()
    )
    known = {c["name"]: c for c in index["cases"]}
    assert manifest["cases"], "清单里没有用例"
    for case in manifest["cases"]:
        assert case["name"] in known, f"{case['name']} 不在索引里"
        assert case["family"] == known[case["name"]]["family"]
        assert len(case["scene_meshes"]) >= 1, f"{case['name']} 没有场景网格"
        assert case["tasks"], f"{case['name']} 没有任务"
        assert len(case["robot_pose"]) == 7 and len(case["scene_pose"]) == 7
        for task in case["tasks"]:
            assert len(task["object_poses"]) == len(case["objects"])
            assert 0 <= task["target_object"] < max(len(case["objects"]), 1)


@requires_deps
@requires_manifest
@pytest.mark.parametrize("swept", [False, True], ids=["discrete", "swept"])
@pytest.mark.parametrize("device_name", ACCEL_DEVICE_NAMES)
def test_collision_matches_cpu(monkeypatch, manifest: dict, device_name: str, swept: bool) -> None:
    """FetchBench 真实场景下，加速设备的碰撞距离 / 梯度与 cpu 的 ``torch_ref`` 一致。

    每个用例取前 :data:`TASKS_PER_CASE` 个任务（不同的物体摆放 = 不同的网格位姿组合）。

    ⚠️ 顺序要紧：**cpu 的 Warp 参考必须在注入之前跑完**。碰撞 ``Function`` 的模块符号是
    整体替换的（见 ``test_warp_ref_mesh._inject``），注入之后 cpu 那一侧就不再是 Warp 了。
    """
    if device_name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("本机没有 MPS")
    if device_name == "npu" and not _npu_available():
        pytest.skip("本机没有 NPU")
    device = torch.device(device_name, 0)
    root = manifest["_root"]

    checked = 0
    for case in manifest["cases"][:MAX_CASES]:
        for t_idx, task in enumerate(case["tasks"][:TASKS_PER_CASE]):
            cfg_ref = _scene_cfg(case, root, task)
            cfg_dev = _scene_cfg(case, root, task)
            spheres = _query_spheres(seed=17 + t_idx, batch=2, horizon=4, count=24)
            tag = f"{case['name']}/task{t_idx}/{device_name}/{'swept' if swept else 'discrete'}"

            ref = _run(_build_scene(cfg_ref, CPU), spheres, swept)
            with monkeypatch.context() as patched:
                mesh_tests._inject(patched)
                got = _run(_build_scene(cfg_dev, device), spheres, swept)
            assert bool((ref[0] != 0).any()), f"{tag}: 参考侧全是 0，这组球没碰到任何东西"
            for field, a, e in zip(("cost", "gradient", "d_spheres"), got, ref):
                torch.testing.assert_close(
                    a,
                    e,
                    rtol=RTOL,
                    atol=ATOL,
                    msg=lambda m, f=field, g=tag: f"{g}.{f}: {m}",
                )
            checked += 1
    assert checked, "一个 (用例, 任务) 都没跑到"
