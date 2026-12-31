# SPDX-License-Identifier: Apache-2.0
"""场景障碍碰撞的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 参考一致。

参照 ``tests/test_pypto_geometry.py`` 的范式：

- **golden 是纯 CPU torch**——就是 :mod:`cannrobo.warp_ref.scene_collision` 的 torch 实现，
  在 ``torch.device("cpu")`` 上跑（cpu 输入永远不会分派到任何 kernel）。参考值和被测值用
  同一份输入，输入工厂 :func:`_scene` / :func:`_inputs` 自带固定 seed，不跨模块 import。
  这条链之所以够：``tests/test_warp_ref.py`` 的 cpu 一组已经把 ``warp_ref`` 的 torch 实现
  对齐到**上游 Warp**，这里再把 PyPTO kernel 对齐到同一份 torch 实现。
- **阈值硬编码在本文件里**（:data:`ATOL` / :data:`RTOL` / :data:`GRAD_ATOL` /
  :data:`GRAD_RTOL`），不从环境变量或 fixture 取，也不按失败情况放宽。``inf`` 的位置要求
  **逐元素一致**（它标记 ``env_idx`` 越界的状态，没有容差一说）。
- **每个用例都跑真实规模**：:data:`BIG` 是 ``8 × 31`` 个状态 × 65 球 = 16120 个线程行，
  和 franka 的 trajopt 规模同量级。小样本单独一组，但只是额外的边界用例——PyPTO 的静默
  错误是 1/1000 量级的，"小样本过"什么都不能说明。

覆盖矩阵：

- 离散 / 扫掠 / 扫掠 + 速度度量；
- 多环境（含 ``env_idx`` 越界 → ``inf``）与单环境；
- ``sum_distance`` 两种缓冲布局（逐球 / 逐状态求和）；
- 层位掩码 1 行与多行（``mask_rows``）；
- 三种解析几何体：长方体（第一种存储**覆盖写**）、胶囊（含退化的零长胶囊）、圆柱
  （后两种存储**累加**）；禁用槽位、``count`` 截断、非公共层；
- 负半径球（不参与）；
- 有启用网格槽位的存储整次回退 torch 路径（本轮没做三角网格 SDF）；
- 启动计数：每种存储一次，``sum_distance`` 时再各一次逐状态求和；
- 多种形状：SIMT 的形参 shape 是编译期常量，换形状会编新二进制，这一组同时验证
  "换形状结果仍然对"和"一个进程里多份特化能共存"。

没有 npu 时整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的 ``pypto_pro``），
不是实现缺陷。运行方式见 ``docs/pypto-notes.md``。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cannrobo import pypto
from cannrobo.warp_ref import scene_collision as sc
from cannrobo.warp_ref.quat import quat_inverse, quat_rotate

#: 需要真实硬件的用例都挂这个标记。**不是**模块级 ``pytestmark``：源码哈希那条用例在任何
#: 机器上都要跑（它不碰设备），这样 Mac 上的日常回归也能拦住陈旧的哈希登记。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 场景碰撞测试",
)

NPU = "npu:0"

#: 代价（``buffer.distance``）的容差。实测最大绝对误差 1.5e-05（扫掠 + 速度度量 +
#: ``sum_distance``，65 球求和的顺序差异），留一个数量级余量。
ATOL = 1.0e-4
#: 代价的相对容差。实测最大相对误差 ~5e-07。
RTOL = 1.0e-4
#: 梯度（``buffer.gradient``）的容差，比代价松一档——和 golden 的 ``GRADIENT_TOL`` 同思路。
#: 实测最大绝对误差 1.1e-04，而同一份 torch 实现**跑在 npu 上**的误差是 1.5e-04，
#: 即 kernel 的误差不比 npu 自身的 fp32 误差大。
GRAD_ATOL = 1.0e-3
GRAD_RTOL = 1.0e-3

#: 主判据用的真实规模：8 × 31 个状态 × 65 球 = 16120 个线程行。
BIG = (8, 31, 65)
#: 额外的小样本边界用例（``horizon`` 很短，扫掠的"没有前驱 / 没有后继"两条边界都压到）。
SMALL = (2, 3, 6)


# ---------------------------------------------------------------------------
# 输入工厂（自带，固定 seed）
# ---------------------------------------------------------------------------


class _Buffer:
    """只带 ``distance`` / ``gradient`` 的最小 ``CollisionBuffer`` 替身。

    两个缓冲都填 7.0 当哨兵：第一种存储必须整体**覆盖**，不能留下旧值。
    """

    def __init__(self, b: int, h: int, n: int, device: str):
        self.distance = torch.full((b, h, n), 7.0, device=device)
        self.gradient = torch.full((b, h, n, 4), 7.0, device=device)


class _Scene:
    """只带 ``get_valid_data()`` 的最小 ``SceneData`` 替身。"""

    def __init__(self, data: list):
        self._data = data

    def get_valid_data(self) -> list:
        return self._data


def _storage(kind, num_envs, max_n, poses, counts, enables, layers, params, bound_radii, device):
    """造一个鸭子类型的障碍存储（字段就是 ``_ObstacleSet`` 要读的那些）。

    ``kind`` 是类名——``_ObstacleSet`` 用 ``type(data).__name__`` 判存储类型。
    ``inv_pose`` 由位姿求逆得到（世界 → 障碍局部系，与上游 ``update_pose`` 的约定一致）；
    ``world_bounds`` 用"位姿中心 + 各轴同一个保守半径"的包围盒，保证扫掠的下界剔除
    不会误剔除（两条路径读同一份 bounds，所以具体数值只影响覆盖率、不影响可比性）。
    """
    obj = type(kind, (object,), {})()
    obj.max_n = max_n
    obj.num_envs = num_envs
    obj.enable = torch.tensor(enables, dtype=torch.uint8).view(num_envs, max_n).to(device)
    obj.count = torch.tensor(counts, dtype=torch.int32).to(device)
    obj.obstacle_layers = (
        torch.tensor(layers, dtype=torch.int32).view(num_envs, max_n).view(torch.uint32).to(device)
    )
    pose = torch.tensor(poses, dtype=torch.float32).view(num_envs, max_n, 7)
    position = pose[..., 0:3]
    quat = pose[..., 3:7]
    quat = quat / quat.norm(dim=-1, keepdim=True)
    inv_quat = quat_inverse(quat)
    inv_pose = torch.zeros(num_envs, max_n, 8)
    inv_pose[..., 0:3] = -quat_rotate(inv_quat, position)
    inv_pose[..., 3:7] = inv_quat
    obj.inv_pose = inv_pose.to(device)
    bounds = torch.zeros(num_envs, max_n, 8)
    bounds[..., 0:3] = position
    bounds[..., 4:7] = torch.tensor(bound_radii, dtype=torch.float32).view(num_envs, max_n, 1)
    obj.world_bounds = bounds.to(device)
    table = torch.tensor(params, dtype=torch.float32).view(num_envs, max_n, -1).to(device)
    if kind == "CuboidData":
        obj.dims = table
    else:
        obj.params = table
    return obj


def _scene(device: str) -> _Scene:
    """2 个环境、三种解析障碍的场景（顺序决定覆盖 / 累加）。

    长方体：旋转位姿、一个禁用槽位、一个只在层位 2 的槽位、``count`` 截断；
    胶囊：env 1 那个是**退化的零长胶囊**（走 SDF 的轴线兜底分支）；圆柱：两个 env 各一个。
    """
    cuboids = _storage(
        "CuboidData",
        2,
        4,
        poses=[
            [0.3, 0.0, 0.2, 1, 0, 0, 0],
            [-0.2, 0.1, 0.0, 0.9238795, 0, 0, 0.3826834],
            [0.0, 0.0, 0.0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0.0, 0.0, 0.0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ],
        counts=[3, 1],
        enables=[1, 1, 0, 0, 1, 0, 0, 0],
        layers=[1, 2, 1, 1, 1, 1, 1, 1],
        params=[
            [0.2, 0.3, 0.4, 0],
            [0.5, 0.1, 0.2, 0],
            [2.0, 2.0, 2.0, 0],
            [0, 0, 0, 0],
            [0.3, 0.3, 0.3, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        bound_radii=[0.3, 0.3, 1.8, 0.1, 0.3, 0.1, 0.1, 0.1],
        device=device,
    )
    capsules = _storage(
        "CapsuleData",
        2,
        3,
        poses=[
            [0.1, 0.2, -0.1, 0.7071068, 0.7071068, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0.0, 0.0, 0.0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ],
        counts=[1, 1],
        enables=[1, 0, 0, 1, 0, 0],
        layers=[1, 1, 1, 1, 1, 1],
        params=[
            [0, 0, -0.2, 0, 0, 1.0, 0.4, 0.08],
            [0, 0, 0, 0, 0, 1.0, 0.0, 0.05],
            [0, 0, 0, 0, 0, 1.0, 0.0, 0.05],
            [0, 0, 0, 0, 0, 1.0, 0.0, 0.05],  # 退化：零长胶囊
            [0, 0, 0, 0, 0, 1.0, 0.0, 0.05],
            [0, 0, 0, 0, 0, 1.0, 0.0, 0.05],
        ],
        bound_radii=[0.3, 0.1, 0.1, 0.1, 0.1, 0.1],
        device=device,
    )
    cylinders = _storage(
        "CylinderData",
        2,
        2,
        poses=[
            [-0.1, -0.2, 0.1, 0.9659258, 0, 0.258819, 0],
            [0, 0, 0, 1, 0, 0, 0],
            [0.15, 0.15, 0.0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ],
        counts=[1, 1],
        enables=[1, 0, 1, 0],
        layers=[1, 1, 1, 1],
        params=[[0.1, 0.3, 0, 0], [0.05, 0.1, 0, 0], [0.12, 0.25, 0, 0], [0.05, 0.1, 0, 0]],
        bound_radii=[0.25, 0.1, 0.25, 0.1],
        device=device,
    )
    return _Scene([cuboids, capsules, cylinders])


def _inputs(shape: tuple[int, int, int], mask_rows: int, seed: int = 24) -> dict:
    """查询球与标量输入。固定让一个球半径为负（不参与），env 下标里固定有一个越界值。"""
    b, h, n = shape
    gen = torch.Generator().manual_seed(seed)
    spheres = torch.randn(b, h, n, 4, generator=gen) * 0.25
    spheres[..., 3] = torch.rand(b, h, n, generator=gen) * 0.1
    spheres[0, 1, 2, 3] = -1.0  # 半径为负：不参与
    mask = torch.ones(mask_rows, n, dtype=torch.int32)
    mask[0, 0] = 2  # 只在层位 2（撞长方体 "b"，不撞公共层）
    mask[0, 1] = 3  # 两层都在
    if mask_rows > 1:
        mask[1, 0] = 1
    return {
        "spheres": spheres,
        "mask": mask.view(torch.uint32),
        "env": torch.arange(b, dtype=torch.int32) % 3,  # 2 越界（只有 2 个 env）-> inf
        "weight": torch.tensor([1.5]),
        "eta": torch.tensor([0.05]),
        "dt": torch.tensor([0.1]),
    }


def _run(device, scene, x, *, swept, speed, multi_env, sum_distance) -> _Buffer:
    """跑一次前向，返回写好的缓冲。"""
    b, h, n, _ = x["spheres"].shape
    buffer = _Buffer(b, h, n, device)
    args = [x["spheres"].to(device), buffer, scene, x["weight"].to(device), x["eta"].to(device)]
    if swept:
        args += [x["dt"].to(device), speed]
    args += [x["env"].to(device), multi_env, sum_distance, x["mask"].to(device)]
    if swept:
        sc.swept_sphere_collision_forward(*args)
    else:
        sc.sphere_collision_forward(*args)
    return buffer


def _assert_close(actual, expected, name: str, *, gradient: bool = False) -> None:
    """``inf`` 位置必须逐元素一致，其余元素按硬编码容差比。"""
    got = actual.detach().cpu().float()
    ref = expected.detach().cpu().float()
    assert got.shape == ref.shape, f"{name} 形状不一致：{got.shape} vs {ref.shape}"
    assert torch.equal(torch.isinf(got), torch.isinf(ref)), f"{name} 的 inf 位置不一致"
    finite = torch.isfinite(ref)
    atol, rtol = (GRAD_ATOL, GRAD_RTOL) if gradient else (ATOL, RTOL)
    diff = (got[finite] - ref[finite]).abs()
    bound = atol + rtol * ref[finite].abs()
    worst = int(torch.argmax(diff - bound)) if diff.numel() else 0
    assert bool((diff <= bound).all()), (
        f"{name} 超出容差（atol={atol}, rtol={rtol}）：最大绝对误差 "
        f"{float(diff.max()):.3e}，发生在参考值 {float(ref[finite][worst]):.3e} 处"
    )


# ---------------------------------------------------------------------------
# 不挂硬件标记：任何机器上都跑
# ---------------------------------------------------------------------------


def test_source_hashes_are_registered_and_fresh() -> None:
    """五个 kernel 的源码哈希登记值必须和实际源码一致。

    PyPTO 的构建缓存按 kernel 名做 key，改了 ``_build`` 的函数体而不更新登记值会**静默**
    复用上一次编译的二进制。这条用例不挂硬件标记，所以 Mac 上的日常回归也能拦住。
    """
    from cannrobo.pypto import (
        scene_collision,
        scene_collision_mesh,
        scene_collision_sum,
        scene_collision_swept,
        scene_collision_swept_mesh,
    )

    assert scene_collision.SPHERE_SOURCE_SHA
    assert scene_collision_swept.SWEPT_SOURCE_SHA
    assert scene_collision_sum.SUM_SOURCE_SHA
    assert scene_collision_mesh.MESH_SPHERE_SOURCE_SHA
    assert scene_collision_swept_mesh.MESH_SWEPT_SOURCE_SHA
    for name in (
        "scene_sphere_collision",
        "scene_swept_collision",
        "scene_state_sum",
        "scene_sphere_mesh_collision",
        "scene_swept_mesh_collision",
    ):
        pypto.assert_fresh(name)  # 不一致会抛 RuntimeError


def test_storage_support_rules() -> None:
    """解析几何体、三角网格与空体素存储都可走 PyPTO；``USE_MESH`` 关掉时网格回退 torch。"""
    from cannrobo.pypto import scene_collision as kernel

    for kind in ("CuboidData", "CapsuleData", "CylinderData"):
        assert kernel.storage_supported(SimpleNamespace(kind=kind, meshes={}))
    assert kernel.storage_supported(SimpleNamespace(kind="VoxelData", meshes={}))
    # 没有启用槽位的网格存储按空存储处理（贡献为零）
    empty_mesh = SimpleNamespace(kind="MeshData", meshes={})
    with_mesh = SimpleNamespace(kind="MeshData", meshes={0: object()})
    assert kernel.storage_supported(empty_mesh)
    assert kernel.storage_kind(empty_mesh) == kernel.KIND_EMPTY
    assert kernel.storage_supported(with_mesh)
    assert kernel.storage_kind(with_mesh) == kernel.KIND_MESH
    assert not kernel.storage_supported(SimpleNamespace(kind="SomethingElse", meshes={}))
    old = kernel.USE_MESH
    try:
        kernel.USE_MESH = False
        assert not kernel.storage_supported(with_mesh)
        assert kernel.storage_supported(empty_mesh)
    finally:
        kernel.USE_MESH = old


def test_mesh_args_rejects_unresolvable_enabled_slot() -> None:
    """启用的网格槽位解析不出 ``TorchMesh`` 时明确报错，不按"查不到结果"静默算过去。"""
    from cannrobo.pypto import scene_collision as kernel

    obs = SimpleNamespace(kind="MeshData", num_envs=1, max_n=2, meshes={1: object()}, mesh_slots={})
    with pytest.raises(RuntimeError, match="解析不出"):
        kernel.mesh_args(obs)


# ---------------------------------------------------------------------------
# 需要 npu
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _restore_flag():
    """每个用例结束后恢复 ``USE_PYPTO`` 与网格开关 ``USE_MESH``。"""
    from cannrobo.pypto import scene_collision as kernel

    old = sc.USE_PYPTO
    old_mesh = kernel.USE_MESH
    yield
    sc.USE_PYPTO = old
    kernel.USE_MESH = old_mesh


@requires_npu
@pytest.mark.parametrize("spheres,overwrite", [(6, True), (16, False), (17, True), (65, False)])
def test_state_sum_preserves_order_and_clears_scratch(spheres: int, overwrite: bool) -> None:
    """覆盖整组、尾球及跨步状态，要求 fp32 顺序累加、只清空暂存列且不碰距离尾部。"""
    from cannrobo.pypto import scene_collision_sum

    states = 8205 if spheres == 65 else 97
    distance = torch.full((states * spheres,), 7.0)
    gradient = torch.randn(states * spheres, 4, generator=torch.Generator().manual_seed(24))
    # 改成分组求和会丢失抵消后的 1.0。第二个例子跨越展开边界。
    gradient[:3, 3] = torch.tensor([1e8, -1e8, 1.0])
    if spheres >= 17:
        gradient[spheres + 14 : spheres + 17, 3] = torch.tensor([1e8, -1e8, 1.0])
    total = torch.zeros(states)
    for k in range(spheres):
        total += gradient[k::spheres, 3]

    d, g = distance.to(NPU), gradient.to(NPU)
    scene_collision_sum.launch(d, g, states, spheres, overwrite)
    distance[:states] = total if overwrite else distance[:states] + total
    gradient[:, 3] = 0.0
    assert torch.equal(d.cpu(), distance)
    assert torch.equal(g.cpu(), gradient)


@requires_npu
@pytest.mark.parametrize("multi_env", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
@pytest.mark.parametrize("mask_rows", [1, 2])
def test_discrete_matches_cpu(multi_env: bool, sum_distance: bool, mask_rows: int) -> None:
    """离散碰撞：真实规模下代价与梯度缓冲都对上纯 CPU torch 参考。"""
    x = _inputs(BIG, mask_rows)
    ref = _run(
        "cpu",
        _scene("cpu"),
        x,
        swept=False,
        speed=False,
        multi_env=multi_env,
        sum_distance=sum_distance,
    )
    assert sc.LAST_PATH == "torch"
    got = _run(
        NPU,
        _scene(NPU),
        x,
        swept=False,
        speed=False,
        multi_env=multi_env,
        sum_distance=sum_distance,
    )
    assert sc.LAST_PATH == "pypto", "npu 输入必须走 PyPTO，而不是悄悄回到 torch"

    finite = torch.isfinite(ref.distance)
    assert bool((ref.distance[finite] > 0).any()), "用例应含碰撞"
    if not sum_distance:
        assert bool((ref.distance[finite] == 0).any()), "用例应含无碰撞的球"
    if multi_env:
        assert bool(torch.isinf(ref.distance).any()), "越界 env 应产生 inf"
    _assert_close(got.distance, ref.distance, "distance")
    _assert_close(got.gradient, ref.gradient, "gradient", gradient=True)


@requires_npu
@pytest.mark.parametrize("speed", [False, True])
@pytest.mark.parametrize("multi_env", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
def test_swept_matches_cpu(speed: bool, multi_env: bool, sum_distance: bool) -> None:
    """扫掠碰撞（可选速度度量）：真实规模下代价与梯度缓冲都对上纯 CPU torch 参考。"""
    x = _inputs(BIG, 1)
    ref = _run(
        "cpu",
        _scene("cpu"),
        x,
        swept=True,
        speed=speed,
        multi_env=multi_env,
        sum_distance=sum_distance,
    )
    got = _run(
        NPU, _scene(NPU), x, swept=True, speed=speed, multi_env=multi_env, sum_distance=sum_distance
    )
    assert sc.LAST_PATH == "pypto"

    finite = torch.isfinite(ref.distance)
    assert bool((ref.distance[finite] > 0).any()), "用例应含碰撞"
    _assert_close(got.distance, ref.distance, "distance")
    _assert_close(got.gradient, ref.gradient, "gradient", gradient=True)


@requires_npu
@pytest.mark.parametrize("swept", [False, True])
def test_small_shape_matches_cpu(swept: bool) -> None:
    """小形状边界用例：``horizon = 3`` 把扫掠"无前驱 / 无后继"两条边界都压到。

    顺带验证 SIMT 的多份形状特化能在同一个进程里共存（它们在 :data:`BIG` 之后才编）。
    """
    x = _inputs(SMALL, 1, seed=7)
    ref = _run(
        "cpu", _scene("cpu"), x, swept=swept, speed=swept, multi_env=True, sum_distance=False
    )
    got = _run(NPU, _scene(NPU), x, swept=swept, speed=swept, multi_env=True, sum_distance=False)
    assert sc.LAST_PATH == "pypto"
    _assert_close(got.distance, ref.distance, "distance")
    _assert_close(got.gradient, ref.gradient, "gradient", gradient=True)


@requires_npu
def test_negative_radius_sphere_contributes_nothing() -> None:
    """半径为负的球代价为 0、梯度为 0（哨兵 7.0 必须被覆盖掉）。"""
    x = _inputs(BIG, 1)
    got = _run(NPU, _scene(NPU), x, swept=True, speed=True, multi_env=False, sum_distance=False)
    assert float(got.distance[0, 1, 2]) == 0.0
    assert torch.equal(got.gradient[0, 1, 2], torch.zeros(4, device=got.gradient.device))


@requires_npu
@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
def test_launch_counts(swept: bool, sum_distance: bool) -> None:
    """每种障碍存储一次碰撞 kernel；``sum_distance`` 时再各一次逐状态求和。"""
    from cannrobo.pypto import scene_collision as kernel

    before = dict(kernel.STATS)
    x = _inputs(SMALL, 1)
    _run(NPU, _scene(NPU), x, swept=swept, speed=False, multi_env=False, sum_distance=sum_distance)
    delta = {k: kernel.STATS[k] - before[k] for k in before}
    name = "swept_sphere_collision" if swept else "sphere_collision"
    assert delta[name] == 3, delta
    assert delta["state_sum"] == (3 if sum_distance else 0), delta
    assert delta["swept_sphere_collision" if not swept else "sphere_collision"] == 0, delta


@requires_npu
def test_use_pypto_flag_forces_torch_path() -> None:
    """``USE_PYPTO = False`` 时 npu 输入也走 torch，且两条路径结果一致（A/B 对照用）。"""
    from cannrobo.pypto import scene_collision as kernel

    x = _inputs(SMALL, 1)
    got = _run(NPU, _scene(NPU), x, swept=True, speed=True, multi_env=True, sum_distance=False)
    assert sc.LAST_PATH == "pypto"
    before = dict(kernel.STATS)
    sc.USE_PYPTO = False
    fallback = _run(NPU, _scene(NPU), x, swept=True, speed=True, multi_env=True, sum_distance=False)
    assert sc.LAST_PATH == "torch"
    assert kernel.STATS == before, "USE_PYPTO=False 时不应该有任何 kernel 启动"
    _assert_close(got.distance, fallback.distance, "distance")
    _assert_close(got.gradient, fallback.gradient, "gradient", gradient=True)


@requires_npu
def test_input_errors_are_not_swallowed() -> None:
    """PyPTO 路径的输入检查失败直接抛出，不静默回退到 torch。"""
    from cannrobo.pypto import scene_collision as kernel

    x = _inputs(SMALL, 1)
    b, h, n, _ = x["spheres"].shape
    buffer = _Buffer(b, h, n, NPU)
    with pytest.raises(RuntimeError, match="weight"):
        kernel.sphere_collision_forward_pypto(
            x["spheres"].to(NPU),
            buffer,
            _scene(NPU).get_valid_data(),
            x["weight"],  # 还在 cpu 上
            x["eta"].to(NPU),
            None,
            False,
            False,
            x["mask"].to(NPU),
        )


# ---------------------------------------------------------------------------
# 带网格障碍的场景（长方体 + icosphere + torus，同 tests/test_warp_ref_mesh.py）
#
# 判据是"PyPTO 路径 vs 同一台 npu 上的 torch 路径"：两条路径的网格最近点都由
# cannrobo.pypto.mesh 的查询 kernel 算（TorchMesh.query_point 在 npu 上就分派到它），
# 所以"等距并列选哪个面"完全一致，剩下的只是浮点结合顺序的差异。
# 与**上游 Warp** 的对照在 tests/test_warp_ref_mesh.py::test_scene_collision_with_mesh_matches_warp
# （它的 npu 一组自动走这里的新 kernel）。
# ---------------------------------------------------------------------------


def _mesh_scene_deps() -> bool:
    """上游 ``curobo`` 与 ``trimesh`` 是否可导入（容器里的 python3.12 没有，venv 有）。"""
    import importlib.util

    return all(importlib.util.find_spec(m) is not None for m in ("curobo", "trimesh"))


#: 网格场景用例需要上游 ``SceneCollision`` 与 trimesh 来建场景（和 ``tests/test_warp_ref_mesh.py``
#: 同一条依赖）。这是**环境条件**，不是实现缺陷：A5 上用 ``run_venv_mesh.sh`` 跑这一组。
requires_mesh_scene = pytest.mark.skipif(
    not _mesh_scene_deps(),
    reason="环境条件：需要上游 curobo 与 trimesh 才能建含网格的场景（用 venv 跑）",
)


@pytest.fixture(scope="module")
def _npu_uint32_patch():
    """补上 :func:`compat.apply` 在昇腾上打的 uint32 补丁（同 ``tests/test_warp_ref_mesh.py``）。

    上游各障碍存储的 ``__post_init__`` 用 ``ones_like(dtype=uint32)`` 分配
    ``obstacle_layers``，而昇腾的 fill 不支持 ``DT_UINT32``。本文件其余用例自己造鸭子类型的
    存储、不碰上游 dataclass，所以这个补丁只给网格场景那几条用（幂等，不还原）。
    """
    from cannrobo import compat

    for name, (reason, dtype_checked) in compat.UINT32_ONES_MODULES.items():
        compat.patch_module_uint32_ones(name, reason, dtype_checked)


@pytest.fixture
def mesh_scene(monkeypatch, _npu_uint32_patch):
    """注入 torch 版 kernel 后在 npu 上建含网格的上游 ``SceneCollision``，并给出机器人球轨迹。"""
    import numpy as np
    import test_warp_ref_mesh as mesh_tests

    with monkeypatch.context() as m:
        mesh_tests._inject(m)
        scene = mesh_tests._build_scene(torch.device(NPU))
        spheres = mesh_tests._robot_sphere_trajectory(np.random.default_rng(21), b=3, h=5)
        yield scene, spheres


def _run_mesh_scene(scene, spheres: torch.Tensor, swept: bool, use_pypto: bool):
    """跑一次场景碰撞，返回 ``((代价, 梯度缓冲, 反向梯度), 各 kernel / 缓冲重建的增量)``。"""
    import test_warp_ref_mesh as mesh_tests

    from cannrobo.pypto import scene_collision as kernel

    sc.USE_PYPTO = use_pypto
    before = dict(kernel.STATS)
    out = mesh_tests._run_scene(scene, spheres, swept)
    torch.npu.synchronize()
    return out, {k: kernel.STATS[k] - before[k] for k in before}


def _assert_same_scene(got, ref, label: str) -> None:
    for name, a, e in zip(("cost", "gradient", "d_spheres"), got, ref):
        _assert_close(a, e, f"{label}.{name}", gradient=name != "cost")


@requires_mesh_scene
@requires_npu
@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_dispatches_to_pypto_and_matches_torch(mesh_scene, swept: bool) -> None:
    """有启用网格槽位的场景在 npu 上走 PyPTO（每种存储一次启动），结果与 torch 路径一致。"""
    scene, spheres = mesh_scene
    num_storages = len(scene.data.get_valid_data())
    assert scene.data.meshes.get_active_count() == 2 and num_storages >= 2

    got, launched = _run_mesh_scene(scene, spheres, swept, use_pypto=True)
    assert sc.LAST_PATH == "pypto", "有启用网格的调用必须走 PyPTO，而不是悄悄回到 torch"
    name = "swept_sphere_collision" if swept else "sphere_collision"
    # 长方体走解析 kernel，网格走网格 kernel，两者加起来等于存储数
    assert launched[name] + launched[f"{name}_mesh"] == num_storages, launched
    assert launched[f"{name}_mesh"] == 1, launched
    assert launched["mesh_geometry_builds"] == 1 and launched["mesh_table_builds"] == 1, launched
    assert (got[0] > 0).any()

    # 第二次调用：缓冲都在缓存里
    _, launched = _run_mesh_scene(scene, spheres, swept, use_pypto=True)
    assert launched["mesh_geometry_builds"] == 0 and launched["mesh_table_builds"] == 0, launched

    ref, launched = _run_mesh_scene(scene, spheres, swept, use_pypto=False)
    assert sc.LAST_PATH == "torch"
    assert all(v == 0 for v in launched.values()), launched
    _assert_same_scene(got, ref, "mesh_scene")


@requires_mesh_scene
@requires_npu
def test_mesh_scene_use_mesh_switch(mesh_scene) -> None:
    """``USE_MESH = False`` 只让有启用网格的调用回到 torch；关掉全部网格后又走 PyPTO。"""
    from cannrobo.pypto import scene_collision as kernel

    scene, spheres = mesh_scene
    kernel.USE_MESH = False
    _run_mesh_scene(scene, spheres, True, use_pypto=True)
    assert sc.LAST_PATH == "torch"
    scene.data.meshes.set_enabled("ball", False)
    scene.data.meshes.set_enabled("ring", False)
    _run_mesh_scene(scene, spheres, True, use_pypto=True)
    assert sc.LAST_PATH == "pypto"


@requires_mesh_scene
@requires_npu
@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_single_digit_dispatches(mesh_scene, monkeypatch, swept: bool) -> None:
    """带网格的场景每次碰撞前向只有个位数的 aten 派发、没有主机同步算子。

    这条就是本轮要拿的那笔：并入前每次扫掠前向有 1723 次 aten 派发（网格最近点那套 torch
    胶水），并入后只剩整理输入的那几次。
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    scene, spheres = mesh_scene
    _run_mesh_scene(scene, spheres, swept, use_pypto=True)  # 预热：编译 kernel、建缓冲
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
    _run_mesh_scene(scene, spheres, swept, use_pypto=True)
    assert sc.LAST_PATH == "pypto"
    assert 0 < len(names) < 10, names
    assert not any("_local_scalar_dense" in n or "nonzero" in n for n in names), names


@requires_mesh_scene
@requires_npu
@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_follows_enable_and_pose_updates(mesh_scene, swept: bool) -> None:
    """网格 enable 切换、位姿就地更新后 PyPTO 结果跟随（与 torch 路径一致），几何缓冲不重建。"""
    from cannrobo._src.types.pose import Pose

    scene, spheres = mesh_scene
    meshes = scene.data.meshes
    base, _ = _run_mesh_scene(scene, spheres, swept, use_pypto=True)

    # 关掉 icosphere：只重建槽位表，不重新拼接几何缓冲
    meshes.set_enabled("ball", False)
    off, launched = _run_mesh_scene(scene, spheres, swept, use_pypto=True)
    assert sc.LAST_PATH == "pypto"
    assert launched["mesh_table_builds"] == 1, launched
    assert not torch.equal(off[0], base[0]), "关掉一个网格后代价应变化"
    ref, _ = _run_mesh_scene(scene, spheres, swept, use_pypto=False)
    _assert_same_scene(off, ref, "mesh_scene.disabled")

    # 重新打开：回到原结果
    meshes.set_enabled("ball", True)
    on, _ = _run_mesh_scene(scene, spheres, swept, use_pypto=True)
    _assert_same_scene(on, base, "mesh_scene.reenabled")

    # 位姿就地更新：不重建任何缓冲，结果跟随
    pose = Pose.from_list([0.15, 0.0, 0.2, 0.9238795, 0.3826834, 0.0, 0.0], scene.device_cfg)
    meshes.update_pose("ball", w_obj_pose=pose)
    moved, launched = _run_mesh_scene(scene, spheres, swept, use_pypto=True)
    assert sc.LAST_PATH == "pypto"
    assert launched["mesh_geometry_builds"] == 0 and launched["mesh_table_builds"] == 0, launched
    assert not torch.equal(moved[0], base[0]), "移动网格后代价应变化"
    ref, _ = _run_mesh_scene(scene, spheres, swept, use_pypto=False)
    _assert_same_scene(moved, ref, "mesh_scene.moved")


@requires_mesh_scene
@requires_npu
@pytest.mark.parametrize("swept", [False, True])
def test_mesh_scene_multi_env_matches_torch(monkeypatch, _npu_uint32_patch, swept: bool) -> None:
    """多 env：每个 env 的网格槽位不同（槽位表按 ``env * max_n + j`` 寻址），两条路径一致。"""
    import numpy as np
    import test_warp_ref_mesh as mesh_tests
    from cannrobo._src.geom.collision.buffer_collision import CollisionBuffer
    from cannrobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from cannrobo._src.types.device_cfg import DeviceCfg

    from cannrobo.pypto import scene_collision as kernel

    device = torch.device(NPU)
    env0 = mesh_tests._scene_cfg()
    env1 = mesh_tests._scene_cfg()
    env1.mesh = env1.mesh[::-1]  # 槽位顺序对调
    env1.mesh[0].pose = [0.1, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0]
    spheres = mesh_tests._robot_sphere_trajectory(np.random.default_rng(5), b=4, h=4)
    env_idx = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device=device)

    def run(scene, use_pypto: bool):
        sc.USE_PYPTO = use_pypto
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
            out = scene.checker.get_sphere_distance(
                scene.data, x, buffer, weight, eta, env_idx, True
            )
        (g,) = torch.autograd.grad(out.sum(), (x,))
        return out.detach().cpu(), buffer.gradient.detach().cpu(), g.cpu()

    with monkeypatch.context() as m:
        mesh_tests._inject(m)
        cfg = SceneCollisionCfg(
            device_cfg=DeviceCfg(device=device, dtype=torch.float32), scene_model=[env0, env1]
        )
        scene = SceneCollision.from_config(cfg)
        assert scene.data.num_envs == 2
        before = kernel.STATS["mesh_geometry_builds"]
        got = run(scene, True)
        assert sc.LAST_PATH == "pypto"
        assert kernel.STATS["mesh_geometry_builds"] == before + 1
        ref = run(scene, False)
        assert sc.LAST_PATH == "torch"
    assert (got[0] > 0).any()
    _assert_same_scene(got, ref, "mesh_scene.multi_env")


@requires_mesh_scene
@requires_npu
@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
def test_mesh_scene_sum_distance_matches_torch(mesh_scene, swept: bool, sum_distance: bool) -> None:
    """``sum_distance`` 两种缓冲布局都对：网格 kernel 把每球代价暂存到 ``gradient[..., 3]``，
    再由 ``state_sum`` 逐状态求和。

    上游 checker 的 ``get_*_sphere_distance`` 不暴露 ``sum_distance``，所以这条直接调
    ``warp_ref.scene_collision`` 的前向函数（PyPTO 路径 vs 同一台 npu 上的 torch 路径）。
    """
    scene, spheres = mesh_scene
    device = torch.device(NPU)
    x = spheres.to(device)
    b, h, n, _ = x.shape
    weight = torch.tensor([1.0], device=device)
    eta = torch.tensor([0.03], device=device)
    dt = torch.tensor([0.1], device=device)
    mask = torch.ones(1, n, dtype=torch.int32, device=device).view(torch.uint32)
    forward = sc.swept_sphere_collision_forward if swept else sc.sphere_collision_forward

    def run(use_pypto: bool):
        sc.USE_PYPTO = use_pypto
        buffer = _Buffer(b, h, n, str(device))
        if swept:
            forward(x, buffer, scene.data, weight, eta, dt, True, None, False, sum_distance, mask)
        else:
            forward(x, buffer, scene.data, weight, eta, None, False, sum_distance, mask)
        torch.npu.synchronize()
        return buffer

    got = run(True)
    assert sc.LAST_PATH == "pypto"
    ref = run(False)
    assert sc.LAST_PATH == "torch"
    if sum_distance:
        # 逐状态求和只写前 b*h 个元素，后面的是未定义的残留，不比
        _assert_close(
            got.distance.reshape(-1)[: b * h], ref.distance.reshape(-1)[: b * h], "sum.distance"
        )
    else:
        _assert_close(got.distance, ref.distance, "distance")
    _assert_close(got.gradient, ref.gradient, "gradient", gradient=True)


@requires_mesh_scene
@requires_npu
@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("sum_distance", [False, True])
def test_mesh_only_scene_overwrite_matches_torch(
    monkeypatch, _npu_uint32_patch, swept: bool, sum_distance: bool
) -> None:
    """只有网格存储的场景：网格 kernel 成了**第一种**存储，走覆盖写那一支。

    其余网格用例的场景里长方体在前，网格永远是累加写（``overwrite=False``）。这条专门压
    ``overwrite=True``：缓冲必须整体被覆盖（``_Buffer`` 填的哨兵 7.0 不能留下），
    且 ``sum_distance=False`` 时还要把暂存位 ``gradient[..., 3]`` 清零（``clear_pad``）。
    """
    import numpy as np
    import test_warp_ref_mesh as mesh_tests
    from cannrobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from cannrobo._src.geom.types import SceneCfg
    from cannrobo._src.types.device_cfg import DeviceCfg

    from cannrobo.pypto import scene_collision as kernel

    device = torch.device(NPU)
    spheres = mesh_tests._robot_sphere_trajectory(np.random.default_rng(21), b=3, h=5)
    x = spheres.to(device)
    b, h, n, _ = x.shape
    weight = torch.tensor([1.0], device=device)
    eta = torch.tensor([0.08], device=device)
    dt = torch.tensor([0.1], device=device)
    mask = torch.ones(1, n, dtype=torch.int32, device=device).view(torch.uint32)
    forward = sc.swept_sphere_collision_forward if swept else sc.sphere_collision_forward
    name = "swept_sphere_collision_mesh" if swept else "sphere_collision_mesh"

    with monkeypatch.context() as m:
        mesh_tests._inject(m)
        cfg = SceneCollisionCfg(
            device_cfg=DeviceCfg(device=device, dtype=torch.float32),
            scene_model=SceneCfg(mesh=mesh_tests._scene_cfg().mesh),
        )
        scene = SceneCollision.from_config(cfg)
        valid = scene.data.get_valid_data()
        assert len(valid) == 1 and type(valid[0]).__name__ == "MeshData", valid

        def run(use_pypto: bool):
            sc.USE_PYPTO = use_pypto
            before = dict(kernel.STATS)
            buffer = _Buffer(b, h, n, str(device))
            if swept:
                forward(
                    x, buffer, scene.data, weight, eta, dt, True, None, False, sum_distance, mask
                )
            else:
                forward(x, buffer, scene.data, weight, eta, None, False, sum_distance, mask)
            torch.npu.synchronize()
            return buffer, {k: kernel.STATS[k] - before[k] for k in before}

        got, launched = run(True)
        assert sc.LAST_PATH == "pypto"
        assert launched[name] == 1, launched
        ref, _ = run(False)
        assert sc.LAST_PATH == "torch"

    assert not torch.isinf(ref.distance).any()
    if sum_distance:
        assert bool((ref.distance.reshape(-1)[: b * h] > 0).any()), "用例应含碰撞"
        _assert_close(
            got.distance.reshape(-1)[: b * h], ref.distance.reshape(-1)[: b * h], "sum.distance"
        )
    else:
        assert bool((ref.distance > 0).any()), "用例应含碰撞"
        # 覆盖写：哨兵 7.0 一个都不能留下（参考路径同样是覆盖写）
        assert not bool((got.distance == 7.0).all()), "第一种存储必须覆盖整个 distance 缓冲"
        _assert_close(got.distance, ref.distance, "distance")
    _assert_close(got.gradient, ref.gradient, "gradient", gradient=True)


@requires_mesh_scene
@requires_npu
def test_mesh_cull_is_bit_exact(mesh_scene) -> None:
    """开 / 关 AABB 下界剔除必须**逐位**相同，不是"在容差内"。

    剔除是等价变换而不是近似：一个槽位对输出的贡献整块挂在 ``if pen > 0.0`` 下面，
    而分离轴成立就保证 ``pen <= 0``（见
    :mod:`cannrobo.pypto.scene_collision_mesh` 的模块 docstring）。所以这里用
    ``torch.equal`` 而不是 ``assert_close``——只要有一位不同，就说明下界算错了
    （剔掉了本该贡献代价的槽位），而那种错在容差比较下很可能看起来"差不多对"。
    """
    from cannrobo.pypto import scene_collision_mesh as mesh_kernel

    scene, spheres = mesh_scene
    old = mesh_kernel.CULL
    try:
        mesh_kernel.CULL = True
        with_cull, _ = _run_mesh_scene(scene, spheres, False, True)
        mesh_kernel.CULL = False
        without_cull, _ = _run_mesh_scene(scene, spheres, False, True)
    finally:
        mesh_kernel.CULL = old
    assert bool((without_cull[0] > 0).any()), "用例应含碰撞，否则这条测不到东西"
    for name, a, e in zip(("cost", "gradient", "d_spheres"), with_cull, without_cull):
        assert torch.equal(a, e), f"开剔除与关剔除的 {name} 不逐位相同"


@requires_mesh_scene
@requires_npu
def test_mesh_cull_bit_exact_across_the_threshold(mesh_scene) -> None:
    """把球摆到剔除阈值两侧扫一遍，每个位置都要求开 / 关剔除逐位相同。

    这条盯的是**比较方向写反或差一**（``<`` 写成 ``<=``、``cx + ra`` 写成 ``cx - ra``）。
    判据只能是"开关两种结果相同"，**不能**是"相切的球一定有代价"：世界 AABB 只是网格的
    一个包围盒，球刚好搭上 AABB 时离真正的网格面可能还很远、代价本来就是 0。
    所以这里扫 AABB 边界附近的一串位置，逐位比，并且要求这串里**既有**代价非 0 的
    位置**也有**代价为 0 的——否则就是在空跑。
    """
    import test_warp_ref_mesh as mesh_tests

    from cannrobo.pypto import scene_collision as kernel
    from cannrobo.pypto import scene_collision_mesh as mesh_kernel

    scene, _ = mesh_scene
    # 找出网格那种存储，取它第一个启用槽位的世界 AABB（kernel 读的就是这一份）
    bounds = None
    for storage in scene.data.get_valid_data():
        if type(storage).__name__ == "MeshData":
            flat_bounds = storage.world_bounds.view(-1, 8)
            flat_enable = storage.enable.view(-1)
            for slot in range(flat_enable.numel()):
                if int(flat_enable[slot]) != 0 and torch.isfinite(flat_bounds[slot, 4]):
                    bounds = flat_bounds[slot].tolist()
                    break
        if bounds is not None:
            break
    assert bounds is not None, "mesh_scene 里应当有启用且 AABB 有界的网格槽位"
    center_x, lo_extent = bounds[0], bounds[4]
    lo = center_x - lo_extent

    radius = 0.05
    eta = 0.03  # 和 test_warp_ref_mesh._run_scene 里写死的 eta 一致
    ra = radius + eta
    # x = lo - ra 正是分离轴的临界点（cx + ra == lo）：左边会被剔、右边不会
    offsets = (-0.05, -0.01, -1e-4, 0.0, 1e-4, 0.01, 0.05, 0.2)
    # 球轨迹的形状是 (b, h, n, 4)：这里 b = h = 1，八个球摆在阈值两侧
    spheres = torch.zeros(1, 1, len(offsets), 4)
    for idx, delta in enumerate(offsets):
        spheres[0, 0, idx, 0] = lo - ra + delta
        spheres[0, 0, idx, 1] = bounds[1]
        spheres[0, 0, idx, 2] = bounds[2]
        spheres[0, 0, idx, 3] = radius
    spheres = spheres.to(NPU)

    def run(cull: bool):
        mesh_kernel.CULL = cull
        sc.USE_PYPTO = True
        before = dict(kernel.STATS)
        out = mesh_tests._run_scene(scene, spheres, False)
        torch.npu.synchronize()
        return out, {k: kernel.STATS[k] - before[k] for k in before}

    old_flag = mesh_kernel.CULL
    try:
        with_cull, launched = run(True)
        without_cull, _ = run(False)
    finally:
        mesh_kernel.CULL = old_flag
    assert launched["sphere_collision_mesh"] >= 1, launched
    cost = without_cull[0].reshape(-1)
    assert bool((cost > 0).any()), "扫的这串位置里应当有代价非 0 的"
    assert bool((cost == 0).any()), "扫的这串位置里应当有代价为 0 的（否则没跨过阈值）"
    for name, a, e in zip(("cost", "gradient", "d_spheres"), with_cull, without_cull):
        assert torch.equal(a, e), f"阈值附近开 / 关剔除的 {name} 不逐位相同"
