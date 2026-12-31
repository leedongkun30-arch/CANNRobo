# SPDX-License-Identifier: Apache-2.0
"""场景碰撞的 Metal kernel：mps 上确实走了 Metal、与 torch 路径一致、不支持的场景回退。

Warp 对照在 ``tests/test_warp_ref.py`` 与 ``tests/test_warp_ref_mesh.py``（mps 一组自动走 Metal）；
这里复用它们的场景与输入，只检查分派本身（含带网格障碍的场景）。没有 MPS / Metal 时整组 skip。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import metal, warp_ref
from cannrobo.golden.compare import compare
from cannrobo.warp_ref import scene_collision as sc

pytestmark = pytest.mark.skipif(
    not metal.is_available(), reason="本机没有 MPS / torch.mps.compile_shader，跳过 Metal 碰撞测试"
)

MPS = torch.device("mps")


@pytest.fixture(autouse=True)
def _restore_flags():
    """每个用例结束后恢复 ``USE_METAL`` / ``USE_METAL_MESH``。"""
    old = sc.USE_METAL, sc.USE_METAL_MESH
    yield
    sc.USE_METAL, sc.USE_METAL_MESH = old


def _run(swept: bool, speed_metric: bool, use_multi_env: bool, sum_distance: bool, use_metal: bool):
    import test_warp_ref as ref_tests

    from cannrobo.metal import scene_collision as msc

    sc.USE_METAL = use_metal
    inputs = ref_tests._collision_inputs(torch.Generator().manual_seed(24))
    fn = warp_ref.SweptSphereObstacleCollision if swept else warp_ref.SphereObstacleCollision
    before = dict(msc.STATS)
    out = ref_tests._run_collision(
        fn, MPS, inputs, swept, speed_metric, use_multi_env, sum_distance
    )
    torch.mps.synchronize()
    launched = {k: msc.STATS[k] - before[k] for k in before}
    return out, launched


@pytest.mark.parametrize("swept,speed_metric", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("use_multi_env", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
def test_mps_dispatches_to_metal_and_matches_torch(
    swept: bool, speed_metric: bool, use_multi_env: bool, sum_distance: bool
) -> None:
    """mps 输入走 Metal（三种存储各一次派发，``sum_distance`` 再各一次求和），结果与 torch 路径一致。"""
    out_metal, launched = _run(swept, speed_metric, use_multi_env, sum_distance, use_metal=True)
    assert sc.LAST_PATH == "metal"
    kernel = "swept_sphere_collision" if swept else "sphere_collision"
    assert launched[kernel] == 3, launched
    assert launched["state_sum"] == (3 if sum_distance else 0), launched

    out_torch, launched = _run(swept, speed_metric, use_multi_env, sum_distance, use_metal=False)
    assert sc.LAST_PATH == "torch"
    assert all(v == 0 for v in launched.values()), launched
    names = ("output", "distance", "gradient", "d_spheres")
    for name, a, e in zip(names, out_metal, out_torch):
        a, e = a.detach().cpu(), e.detach().cpu()
        assert torch.equal(torch.isinf(a), torch.isinf(e)), f"{name} 的 inf 位置不一致"
        finite = torch.isfinite(e)
        compare(a[finite], e[finite], name=f"metal.{name}", gradient=name != "output")


def test_cpu_input_stays_on_torch() -> None:
    """cpu 输入不碰 Metal。"""
    import test_warp_ref as ref_tests

    from cannrobo.metal import scene_collision as msc

    inputs = ref_tests._collision_inputs(torch.Generator().manual_seed(24))
    before = dict(msc.STATS)
    ref_tests._run_collision(
        warp_ref.SweptSphereObstacleCollision, torch.device("cpu"), inputs, True, True, True, False
    )
    assert sc.LAST_PATH == "torch"
    assert msc.STATS == before


def test_storage_support_rules() -> None:
    """解析几何体、网格（有无启用槽位都行）与空体素存储可走 Metal。"""
    from types import SimpleNamespace

    from cannrobo.metal import scene_collision as msc

    assert msc.storage_supported(SimpleNamespace(kind="CuboidData", meshes={}))
    assert msc.storage_supported(SimpleNamespace(kind="CapsuleData", meshes={}))
    assert msc.storage_supported(SimpleNamespace(kind="CylinderData", meshes={}))
    assert msc.storage_supported(SimpleNamespace(kind="MeshData", meshes={}))
    assert msc.storage_supported(SimpleNamespace(kind="VoxelData", meshes={}))
    assert msc.storage_supported(SimpleNamespace(kind="MeshData", meshes={0: object()}))
    assert not msc.storage_supported(SimpleNamespace(kind="SomethingElse", meshes={}))


def test_metal_errors_are_not_swallowed() -> None:
    """Metal 路径的输入检查失败直接抛出，不静默回退到 torch。"""
    from cannrobo.metal import scene_collision as msc

    spheres = torch.zeros(1, 1, 2, 4, device=MPS)
    buffer = SimpleBuffer(torch.zeros(1, 1, 2, device=MPS), torch.zeros(1, 1, 2, 4, device=MPS))
    cpu_weight = torch.tensor([1.0])  # 不在 mps 上
    with pytest.raises(RuntimeError, match="weight"):
        msc.sphere_collision_forward(
            spheres,
            buffer,
            [object()],  # 输入检查先于存储整理
            cpu_weight,
            torch.tensor([0.0], device=MPS),
            None,
            False,
            False,
            torch.ones(1, 2, dtype=torch.int32, device=MPS),
        )


class SimpleBuffer:
    """只带 ``distance`` / ``gradient`` 的最小 CollisionBuffer 替身。"""

    def __init__(self, distance: torch.Tensor, gradient: torch.Tensor):
        self.distance = distance
        self.gradient = gradient


# ---------------------------------------------------------------------------
# 带网格障碍的场景（长方体 + icosphere + torus，同 tests/test_warp_ref_mesh.py）
# ---------------------------------------------------------------------------


@pytest.fixture
def mesh_scene(monkeypatch):
    """注入 torch 版 kernel 后在 mps 上建含网格的上游 ``SceneCollision``，并给出机器人球轨迹。"""
    import numpy as np
    import test_warp_ref_mesh as mesh_tests

    with monkeypatch.context() as m:
        mesh_tests._inject(m)
        scene = mesh_tests._build_scene(torch.device("mps", 0))
        spheres = mesh_tests._robot_sphere_trajectory(np.random.default_rng(21), b=3, h=5)
        yield scene, spheres


def _run_mesh_scene(scene, spheres: torch.Tensor, swept: bool, use_metal: bool):
    """跑一次场景碰撞，返回 ``((代价, 梯度缓冲, 反向梯度), 各 kernel / 缓冲重建的增量)``。"""
    import test_warp_ref_mesh as mesh_tests

    from cannrobo.metal import scene_collision as msc

    sc.USE_METAL = use_metal
    before = dict(msc.STATS)
    out = mesh_tests._run_scene(scene, spheres, swept)
    torch.mps.synchronize()
    return out, {k: msc.STATS[k] - before[k] for k in before}


def _assert_same(out_metal, out_torch, label: str) -> None:
    for name, a, e in zip(("cost", "gradient", "d_spheres"), out_metal, out_torch):
        compare(a, e, name=f"{label}.{name}", gradient=name != "cost")


@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_dispatches_to_metal_and_matches_torch(mesh_scene, swept: bool) -> None:
    """有启用网格槽位的场景在 mps 上走 Metal（每种存储一次派发），结果与 torch 路径一致。"""
    scene, spheres = mesh_scene
    num_storages = len(scene.data.get_valid_data())
    assert scene.data.meshes.get_active_count() == 2 and num_storages >= 2

    out_metal, launched = _run_mesh_scene(scene, spheres, swept, use_metal=True)
    assert sc.LAST_PATH == "metal"
    kernel = "swept_sphere_collision" if swept else "sphere_collision"
    assert launched[kernel] == num_storages, launched
    assert launched["mesh_geometry_builds"] == 1 and launched["mesh_table_builds"] == 1, launched
    assert (out_metal[0] > 0).any()

    # 第二次调用：缓冲都在缓存里
    _, launched = _run_mesh_scene(scene, spheres, swept, use_metal=True)
    assert launched["mesh_geometry_builds"] == 0 and launched["mesh_table_builds"] == 0, launched

    out_torch, launched = _run_mesh_scene(scene, spheres, swept, use_metal=False)
    assert sc.LAST_PATH == "torch"
    assert all(v == 0 for v in launched.values()), launched
    _assert_same(out_metal, out_torch, "mesh_scene")


def test_mesh_scene_metal_mesh_switch(mesh_scene) -> None:
    """``USE_METAL_MESH = False`` 只让有启用网格的调用回到 torch；关掉全部网格后又走 Metal。"""
    scene, spheres = mesh_scene
    sc.USE_METAL_MESH = False
    _run_mesh_scene(scene, spheres, True, use_metal=True)
    assert sc.LAST_PATH == "torch"
    scene.data.meshes.set_enabled("ball", False)
    scene.data.meshes.set_enabled("ring", False)
    _run_mesh_scene(scene, spheres, True, use_metal=True)
    assert sc.LAST_PATH == "metal"


@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_single_digit_dispatches(mesh_scene, monkeypatch, swept: bool) -> None:
    """带网格的场景每次碰撞前向只有个位数的 aten 派发、没有主机同步算子。"""
    from torch.utils._python_dispatch import TorchDispatchMode

    scene, spheres = mesh_scene
    _run_mesh_scene(scene, spheres, swept, use_metal=True)  # 预热：编译 kernel、建缓冲
    names: list[str] = []

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            names.append(str(func))
            return func(*args, **(kwargs or {}))

    attr = "swept_sphere_collision_forward" if swept else "sphere_collision_forward"
    forward = getattr(sc, attr)

    def counted(*args, **kwargs):
        with Count():
            return forward(*args, **kwargs)

    monkeypatch.setattr(sc, attr, counted)
    _run_mesh_scene(scene, spheres, swept, use_metal=True)
    assert sc.LAST_PATH == "metal"
    assert 0 < len(names) < 10, names
    assert not any("_local_scalar_dense" in n or "nonzero" in n for n in names), names


@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_follows_enable_and_pose_updates(mesh_scene, swept: bool) -> None:
    """网格 enable 切换、位姿就地更新后 Metal 结果跟随（与 torch 路径一致），几何缓冲不重建。"""
    from cannrobo._src.types.pose import Pose

    scene, spheres = mesh_scene
    meshes = scene.data.meshes
    base, _ = _run_mesh_scene(scene, spheres, swept, use_metal=True)

    # 关掉 icosphere：只重建槽位表，不重新拼接几何缓冲
    meshes.set_enabled("ball", False)
    off, launched = _run_mesh_scene(scene, spheres, swept, use_metal=True)
    assert sc.LAST_PATH == "metal"
    assert launched["mesh_geometry_builds"] == 0 and launched["mesh_table_builds"] == 1, launched
    assert not torch.equal(off[0], base[0]), "关掉一个网格后代价应变化"
    ref, _ = _run_mesh_scene(scene, spheres, swept, use_metal=False)
    _assert_same(off, ref, "mesh_scene.disabled")

    # 重新打开：回到原结果
    meshes.set_enabled("ball", True)
    on, launched = _run_mesh_scene(scene, spheres, swept, use_metal=True)
    assert launched["mesh_geometry_builds"] == 0, launched
    _assert_same(on, base, "mesh_scene.reenabled")

    # 位姿就地更新：不重建任何缓冲，结果跟随
    pose = Pose.from_list([0.15, 0.0, 0.2, 0.9238795, 0.3826834, 0.0, 0.0], scene.device_cfg)
    meshes.update_pose("ball", w_obj_pose=pose)
    moved, launched = _run_mesh_scene(scene, spheres, swept, use_metal=True)
    assert sc.LAST_PATH == "metal"
    assert launched["mesh_geometry_builds"] == 0 and launched["mesh_table_builds"] == 0, launched
    assert not torch.equal(moved[0], base[0]), "移动网格后代价应变化"
    ref, _ = _run_mesh_scene(scene, spheres, swept, use_metal=False)
    _assert_same(moved, ref, "mesh_scene.moved")


@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_multi_env_matches_torch(monkeypatch, swept: bool) -> None:
    """多 env：每个 env 的网格槽位不同（槽位表按 ``env * max_n + j`` 寻址），Metal 与 torch 路径一致。"""
    import numpy as np
    import test_warp_ref_mesh as mesh_tests
    from cannrobo._src.geom.collision.buffer_collision import CollisionBuffer
    from cannrobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from cannrobo._src.types.device_cfg import DeviceCfg

    from cannrobo.metal import scene_collision as msc

    device = torch.device("mps", 0)
    env0 = mesh_tests._scene_cfg()
    env1 = mesh_tests._scene_cfg()
    env1.mesh = env1.mesh[::-1]  # 槽位顺序对调
    env1.mesh[0].pose = [0.1, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0]
    spheres = mesh_tests._robot_sphere_trajectory(np.random.default_rng(5), b=4, h=4)
    env_idx = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device=device)

    def run(scene, use_metal: bool):
        sc.USE_METAL = use_metal
        x = spheres.to(device).clone().requires_grad_(True)
        buffer = CollisionBuffer.from_shape(x.shape, scene.device_cfg)
        weight = torch.tensor([1.0], device=device)
        eta = torch.tensor([0.03], device=device)
        if swept:
            dt = torch.tensor([0.1], device=device)
            out = scene.checker.get_swept_sphere_distance(
                scene.data, x, buffer, weight, eta, dt, True, env_idx, True
            )
        else:
            out = scene.checker.get_sphere_distance(scene.data, x, buffer, weight, eta, env_idx, True)
        (g,) = torch.autograd.grad(out.sum(), (x,))
        return out.detach().cpu(), buffer.gradient.detach().cpu(), g.cpu()

    with monkeypatch.context() as m:
        mesh_tests._inject(m)
        cfg = SceneCollisionCfg(
            device_cfg=DeviceCfg(device=device, dtype=torch.float32), scene_model=[env0, env1]
        )
        scene = SceneCollision.from_config(cfg)
        assert scene.data.num_envs == 2
        before = msc.STATS["mesh_geometry_builds"]
        out_metal = run(scene, True)
        assert sc.LAST_PATH == "metal"
        assert msc.STATS["mesh_geometry_builds"] == before + 1
        out_torch = run(scene, False)
        assert sc.LAST_PATH == "torch"
    assert (out_metal[0] > 0).any()
    _assert_same(out_metal, out_torch, "mesh_scene.multi_env")
