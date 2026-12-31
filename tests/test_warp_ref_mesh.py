# SPDX-License-Identifier: Apache-2.0
"""``cannrobo.warp_ref.mesh``（``TorchMesh``）与上游 Warp 网格查询的数值对齐测试。

oracle 是本机 Warp CPU：``wp.Mesh`` + ``wp.mesh_query_point`` / ``wp.mesh_eval_position``，以及
上游 ``sphere_fit/wp_mesh_query.py`` 的三个 kernel 和场景碰撞 ``autograd.Function``。torch 版分别在
本机可用的每个设备上跑，容差用 ``golden/compare.py`` 的 ``FORWARD_TOL`` / ``GRADIENT_TOL``，不放宽。

关于最近点并列：查询点到两个三角形的距离在 fp32 下相等（典型是垂足落在公共边/顶点上，或远离网格、
距离差低于 fp32 分辨率）时，Warp 取 BVH 遍历顺序先遇到的面，torch 版取面序号最小的；距离相同、
最近点可能不同。这类点在随机点云里约千分之一。测试里把"最近点坐标超出 FORWARD_TOL"的点单独拿
出来：断言它们的面不同（面相同而最近点不同是真错误）、到两个最近点的距离都一致（都是最小值）、
占比很小；最近点坐标与 SDF 梯度只在其余点上比。

需要安装上游 cuRobo（缺失时报错，不 skip）。参数化的设备档按本机可用性决定
（见 :data:`DEVICE_NAMES`）：cpu 恒有，mps / npu 各看对应后端是否可用。npu 一档会走到
``TorchMesh.query_point`` 的 PyPTO-Pro 分派（``CANNROBO_PYPTO=0`` 可关掉）。
"""

from __future__ import annotations

import importlib
import importlib.resources

import numpy as np
import pytest
import torch
import trimesh

from cannrobo import warp_ref
from cannrobo.golden.compare import FORWARD_TOL, compare
from cannrobo.warp_ref.mesh import (
    TorchMesh,
    TorchMeshQuery,
    load_mesh_to_torch,
    mesh_data_post_init,
    mesh_sdf_with_grad,
)

CPU = torch.device("cpu")
#: 并列点允许的最大占比。
TIE_MAX_FRACTION = 0.01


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

#: 只在加速设备上有意义的用例（cpu 那一侧是 Warp oracle，不是被测项）。没有加速设备时
#: 退回 ``("mps",)``，由 :func:`_device` 给出和以前一样的 skip 说明。
ACCEL_DEVICE_NAMES = tuple(n for n in DEVICE_NAMES if n != "cpu") or ("mps",)


@pytest.fixture(scope="module", autouse=True)
def _init_warp() -> None:
    """同 ``tests/test_warp_ref.py``：初始化 Warp（cpu）、打开 tiled 多 lane、注入 launch 策略代理。

    有 npu 档时还要补上 :func:`compat.apply` 在昇腾上打的 uint32 补丁（障碍存储的
    ``obstacle_layers`` 用 ``ones_like(dtype=uint32)`` 分配，昇腾的 fill 不支持
    ``DT_UINT32``）。没有 npu 的机器上这段不执行。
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
    return torch.device(name, 0) if name != "cpu" else CPU


def _check(actual, expected, name: str, gradient: bool = False) -> None:
    compare(
        torch.as_tensor(actual).detach().cpu(),
        torch.as_tensor(expected).detach().cpu(),
        name=name,
        gradient=gradient,
    )


# ---------------------------------------------------------------------------
# 网格与点云
# ---------------------------------------------------------------------------

MESHES = {
    "box": lambda: trimesh.creation.box((0.4, 0.3, 0.5)),
    "icosphere": lambda: trimesh.creation.icosphere(subdivisions=3, radius=0.3),
    # 有凹面
    "torus": lambda: trimesh.creation.torus(0.3, 0.1, major_sections=48, minor_sections=24),
    "annulus": lambda: trimesh.creation.annulus(0.1, 0.3, 0.2),
}


def _points(gen: np.random.Generator, n: int) -> np.ndarray:
    """覆盖内部、表面附近与远处的点。"""
    return ((gen.random((n, 3)) - 0.5) * 1.2).astype(np.float32)


def _warp_mesh(mesh: trimesh.Trimesh):
    import warp as wp

    v = wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device="cpu")
    f = wp.array(np.ravel(mesh.faces).astype(np.int32), dtype=wp.int32, device="cpu")
    return wp.Mesh(points=v, indices=f)


_ORACLE_KERNEL = None


def _oracle_kernel():
    """``wp.mesh_query_point`` + ``wp.mesh_eval_position`` 的直接 oracle kernel（cpu）。"""
    global _ORACLE_KERNEL
    if _ORACLE_KERNEL is not None:
        return _ORACLE_KERNEL
    import warp as wp

    @wp.kernel
    def kernel(
        mesh_id: wp.uint64,
        pts: wp.array(dtype=wp.vec3),
        max_d: wp.array(dtype=float),
        out_result: wp.array(dtype=wp.int32),
        out_sign: wp.array(dtype=float),
        out_face: wp.array(dtype=wp.int32),
        out_closest: wp.array(dtype=wp.vec3),
        out_dist: wp.array(dtype=float),
    ):
        tid = wp.tid()
        r = wp.mesh_query_point(mesh_id, pts[tid], max_d[tid])
        if r.result:
            cl = wp.mesh_eval_position(mesh_id, r.face, r.u, r.v)
            out_result[tid] = 1
            out_sign[tid] = r.sign
            out_face[tid] = r.face
            out_closest[tid] = cl
            out_dist[tid] = wp.length(cl - pts[tid])
        else:
            out_result[tid] = 0
            out_sign[tid] = 0.0
            out_face[tid] = -1
            out_closest[tid] = pts[tid]
            out_dist[tid] = 0.0

    _ORACLE_KERNEL = kernel
    return kernel


def _oracle_query(
    mesh: trimesh.Trimesh, pts: np.ndarray, max_d: np.ndarray
) -> dict[str, np.ndarray]:
    import warp as wp

    wm = _warp_mesh(mesh)
    n = len(pts)
    outs = {
        "result": wp.zeros(n, dtype=wp.int32, device="cpu"),
        "sign": wp.zeros(n, dtype=float, device="cpu"),
        "face": wp.zeros(n, dtype=wp.int32, device="cpu"),
        "closest": wp.zeros(n, dtype=wp.vec3, device="cpu"),
        "dist": wp.zeros(n, dtype=float, device="cpu"),
    }
    wp.launch(
        _oracle_kernel(),
        dim=n,
        inputs=[
            wm.id,
            wp.array(pts, dtype=wp.vec3, device="cpu"),
            wp.array(max_d, dtype=float, device="cpu"),
            *outs.values(),
        ],
        device="cpu",
    )
    return {k: v.numpy().copy() for k, v in outs.items()}


def _split_ties(
    closest_ref: np.ndarray,
    closest_out: np.ndarray,
    face_ref: np.ndarray,
    face_out: np.ndarray,
    found,
):
    """返回 ``(agree, near_tie)``。

    ``near_tie``：有结果、最近点坐标超出 ``FORWARD_TOL`` 的点——只允许出现在面不同的点上
    （面相同而最近点不同是真错误，直接断言失败）。面不同但最近点一致（公共边/顶点上的精确并列）
    算 ``agree``，正常比对。
    """
    diff = np.abs(closest_out - closest_ref)
    allowed = FORWARD_TOL["atol"] + FORWARD_TOL["rtol"] * np.abs(closest_ref)
    differs = (diff > allowed).any(-1)
    near_tie = found & differs
    assert (face_ref != face_out)[near_tie].all(), "面相同但最近点不同：不是并列，是算法错误"
    return found & ~differs, near_tie


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("mesh_name", list(MESHES))
def test_mesh_query_point_matches_warp(device_name: str, mesh_name: str) -> None:
    """``TorchMesh.query_point`` 对上 ``wp.mesh_query_point``：有无结果、符号、距离、最近点。

    点云含内部点与三档 ``max_distance``（含被截断的）。
    """
    device = _device(device_name)
    tm = MESHES[mesh_name]()
    gen = np.random.default_rng(3)
    n = 4000
    pts = _points(gen, n)
    max_d = gen.choice([0.05, 0.2, 10.0], size=n).astype(np.float32)
    ref = _oracle_query(tm, pts, max_d)

    mesh = TorchMesh.from_trimesh(tm, device)
    q = mesh.query_point(torch.as_tensor(pts, device=device), torch.as_tensor(max_d, device=device))
    found = q.result.cpu().numpy()
    assert found.any() and not found.all(), "用例应同时含有结果与被 max_distance 截断的点"
    assert np.array_equal(found, ref["result"] == 1), "有无结果与 Warp 不一致"
    sign = q.sign.cpu().numpy()
    assert (sign[found] < 0).any() and (sign[found] > 0).any(), "用例应含内部与外部点"
    assert np.array_equal(sign[found], ref["sign"][found]), "符号与 Warp 不一致"
    assert (q.face.cpu().numpy()[~found] == -1).all()

    dist = q.distance.cpu().numpy()
    _check(dist[found], ref["dist"][found], f"{mesh_name}.distance")
    closest = q.closest.cpu().numpy()
    agree, tie = _split_ties(ref["closest"], closest, ref["face"], q.face.cpu().numpy(), found)
    _check(closest[agree], ref["closest"][agree], f"{mesh_name}.closest")
    # 并列点：Warp 的最近点到查询点的距离必须与 torch 的一样是最小值
    if tie.any():
        warp_dist = np.linalg.norm(ref["closest"][tie] - pts[tie], axis=-1)
        _check(dist[tie], warp_dist, f"{mesh_name}.tie_distance")
    assert tie.sum() <= TIE_MAX_FRACTION * found.sum(), (
        f"最近点不一致的点过多（{tie.sum()}/{found.sum()}），不只是并列"
    )
    # 重心坐标回代等于最近点
    pos = mesh.eval_position(q.face.clamp_min(0), q.u, q.v).cpu().numpy()
    _check(pos[found], closest[found], f"{mesh_name}.eval_position")


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("mesh_name", ["icosphere", "torus"])
def test_mesh_sdf_with_grad_matches_warp_convention(device_name: str, mesh_name: str) -> None:
    """``mesh_sdf_with_grad``（上游 ``data_mesh.compute_local_sdf_with_grad`` 的约定）。

    用 oracle 的最近点按上游公式算 ``sdf = dist·sign``、``grad = -(cl - pt)/dist``，
    ``max_distance = max(半对角线, query_distance)``，无结果处返回 ``max_distance``、零梯度。
    """
    device = _device(device_name)
    tm = MESHES[mesh_name]()
    gen = np.random.default_rng(5)
    n = 3000
    pts = _points(gen, n)
    half_diag = 0.5 * float(np.linalg.norm(tm.bounds[1] - tm.bounds[0]))
    query_distance = gen.choice([0.02, 0.1, 0.8], size=n).astype(np.float32)
    max_d = np.maximum(half_diag, query_distance).astype(np.float32)
    ref = _oracle_query(tm, pts, max_d)
    found = ref["result"] == 1
    assert found.any() and not found.all()
    delta = ref["closest"] - pts
    ref_dist = np.linalg.norm(delta, axis=-1)
    ref_sdf = np.where(found, ref_dist * ref["sign"], max_d)
    safe = np.where(ref_dist > 1e-6, ref_dist, 1.0)
    ref_grad = np.where((found & (ref_dist > 1e-6))[:, None], -delta / safe[:, None], 0.0)

    mesh = TorchMesh.from_trimesh(tm, device)
    out = mesh_sdf_with_grad(
        mesh,
        torch.as_tensor(pts, device=device),
        torch.tensor(half_diag, device=device),
        torch.as_tensor(query_distance, device=device),
    ).cpu()
    _check(out[:, 0], ref_sdf, f"{mesh_name}.sdf")
    q = mesh.query_point(torch.as_tensor(pts, device=device), torch.as_tensor(max_d, device=device))
    agree, tie = _split_ties(
        ref["closest"], q.closest.cpu().numpy(), ref["face"], q.face.cpu().numpy(), found
    )
    _check(out[agree, 1:], ref_grad[agree], f"{mesh_name}.grad", gradient=True)
    _check(out[~found, 1:], np.zeros((int((~found).sum()), 3)), f"{mesh_name}.grad_no_result")
    assert tie.sum() <= TIE_MAX_FRACTION * found.sum()


# ---------------------------------------------------------------------------
# sphere_fit/wp_mesh_query.py 的三个 kernel
# ---------------------------------------------------------------------------


def _oracle_mesh_query_kernels(tm: trimesh.Trimesh, pts: np.ndarray, max_distance: float):
    """直接启动上游 ``_query_outside_kernel`` / ``_sdf_forward_kernel`` / ``_closest_point_kernel``。

    上游 ``WarpMeshQuery.__init__`` 把无下标的设备强制改成 ``cuda:0``，cpu 上建不出来，所以绕过它。
    """
    import warp as wp

    mq = importlib.import_module("cannrobo._src.geom.sphere_fit.wp_mesh_query")
    wm = _warp_mesh(tm)
    n = len(pts)
    p = wp.array(pts, dtype=wp.vec3, device="cpu")
    outside = wp.zeros(n, dtype=wp.bool, device="cpu")
    sdf = wp.zeros(n, dtype=float, device="cpu")
    grad = wp.zeros(n, dtype=wp.vec3, device="cpu")
    closest = wp.zeros(n, dtype=wp.vec3, device="cpu")
    sdf2 = wp.zeros(n, dtype=float, device="cpu")
    wp.launch(
        mq._query_outside_kernel, dim=n, inputs=[wm.id, p, outside, max_distance], device="cpu"
    )
    wp.launch(
        mq._sdf_forward_kernel, dim=n, inputs=[wm.id, p, sdf, grad, max_distance], device="cpu"
    )
    wp.launch(
        mq._closest_point_kernel,
        dim=n,
        inputs=[wm.id, p, closest, sdf2, max_distance],
        device="cpu",
    )
    return (
        outside.numpy().copy(),
        sdf.numpy().copy(),
        grad.numpy().copy(),
        closest.numpy().copy(),
        sdf2.numpy().copy(),
    )


@pytest.mark.parametrize("device_name", DEVICE_NAMES)
@pytest.mark.parametrize("mesh_name", ["box", "torus"])
def test_torch_mesh_query_matches_upstream_kernels(device_name: str, mesh_name: str) -> None:
    """``TorchMeshQuery`` 的三个方法对上上游 ``wp_mesh_query`` 的三个 kernel（含 ``WarpSphereSDFFunction`` 反向）。"""
    device = _device(device_name)
    tm = MESHES[mesh_name]()
    gen = np.random.default_rng(11)
    n = 3000
    pts = _points(gen, n)
    tq = TorchMeshQuery(tm, device)
    ref_outside, ref_sdf, ref_grad, ref_closest, ref_sdf2 = _oracle_mesh_query_kernels(
        tm, pts, tq._max_distance
    )
    x = torch.as_tensor(pts, device=device)
    outside = tq.query_outside_mask(x).cpu().numpy()
    assert (~outside).any(), "用例应含内部点"
    assert np.array_equal(outside, ref_outside), "内外掩码与 Warp 不一致"
    sdf, grad = tq.query_sdf(x)
    _check(sdf, ref_sdf, f"{mesh_name}.query_sdf.sdf")
    closest, sdf2 = tq.query_closest_point(x)
    _check(sdf2, ref_sdf2, f"{mesh_name}.query_closest_point.sdf")
    # 并列点按面区分（见模块 docstring）
    ref_q = _oracle_query(tm, pts, np.full(n, tq._max_distance, np.float32))
    q = tq.mesh.query_point(x, tq._max_distance)
    found = q.result.cpu().numpy()
    assert found.all(), "max_distance 取包围盒对角线 + 余量，所有点都应有结果"
    agree, tie = _split_ties(
        ref_q["closest"], q.closest.cpu().numpy(), ref_q["face"], q.face.cpu().numpy(), found
    )
    assert tie.sum() <= TIE_MAX_FRACTION * n
    _check(grad.cpu().numpy()[agree], ref_grad[agree], f"{mesh_name}.query_sdf.grad", gradient=True)
    _check(closest.cpu().numpy()[agree], ref_closest[agree], f"{mesh_name}.closest")
    # 上游 WarpSphereSDFFunction 鸭子类型地用 TorchMeshQuery：反向 = cotangent * grad
    mq = importlib.import_module("cannrobo._src.geom.sphere_fit.wp_mesh_query")
    leaf = x.clone().requires_grad_(True)
    out = mq.WarpSphereSDFFunction.apply(leaf, tq)
    cot = torch.randn(n, generator=torch.Generator().manual_seed(2)).to(device)
    (g,) = torch.autograd.grad(out, (leaf,), cot)
    _check(out, ref_sdf, f"{mesh_name}.autograd.sdf")
    _check(
        g.cpu().numpy()[agree],
        cot.cpu().numpy()[agree, None] * ref_grad[agree],
        f"{mesh_name}.autograd.grad",
        gradient=True,
    )


# ---------------------------------------------------------------------------
# 场景级：上游 SceneCollision + 含网格的 SceneCfg
# ---------------------------------------------------------------------------


def _franka_spheres() -> np.ndarray:
    """franka.yml 里的碰撞球（link 局部坐标）``(n, 4)``，作为真实的机器人球体布局。"""
    import yaml

    import cannrobo

    path = importlib.resources.files(cannrobo.upstream).joinpath("content/configs/robot/franka.yml")
    data = yaml.safe_load(path.read_text())

    def find(node, key):
        if isinstance(node, dict):
            if key in node:
                return node[key]
            for value in node.values():
                hit = find(value, key)
                if hit is not None:
                    return hit
        return None

    spheres = find(data, "collision_spheres")
    assert isinstance(spheres, dict) and spheres, "franka.yml 里没有 collision_spheres"
    rows = [
        [*s["center"], s["radius"]] for link in spheres.values() for s in link if s["radius"] > 0.0
    ]
    return np.asarray(rows, dtype=np.float32)


def _random_rigid(gen: np.random.Generator, scale: float) -> tuple[np.ndarray, np.ndarray]:
    q = gen.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rot, (gen.random(3) - 0.5) * scale


def _robot_sphere_trajectory(gen: np.random.Generator, b: int, h: int) -> torch.Tensor:
    """franka 碰撞球经随机刚体变换摆进场景，``h`` 步之间做小位移形成轨迹：``(b, h, n, 4)``。"""
    base = _franka_spheres()
    out = np.zeros((b, h, base.shape[0], 4), dtype=np.float32)
    for i in range(b):
        rot, trans = _random_rigid(gen, 0.6)
        step = (gen.random(3) - 0.5) * 0.08
        for j in range(h):
            out[i, j, :, :3] = base[:, :3] @ rot.T + trans + j * step
            out[i, j, :, 3] = base[:, 3]
    return torch.as_tensor(out)


def _scene_cfg():
    """长方体 + 两个网格障碍（凸的 icosphere、带凹面的 torus），网格由 trimesh 生成并给出位姿。"""
    from cannrobo._src.geom.types import Cuboid, Mesh, SceneCfg

    ico = MESHES["icosphere"]()
    torus = MESHES["torus"]()
    return SceneCfg(
        cuboid=[Cuboid(name="table", dims=[1.0, 1.0, 0.05], pose=[0.0, 0.0, -0.3, 1, 0, 0, 0])],
        mesh=[
            Mesh(
                name="ball",
                pose=[0.25, 0.1, 0.1, 0.9238795, 0.0, 0.3826834, 0.0],
                vertices=np.asarray(ico.vertices, dtype=np.float32),
                faces=np.asarray(ico.faces, dtype=np.int32),
            ),
            Mesh(
                name="ring",
                pose=[-0.2, -0.1, 0.05, 0.7071068, 0.7071068, 0.0, 0.0],
                vertices=np.asarray(torus.vertices, dtype=np.float32),
                faces=np.asarray(torus.faces, dtype=np.int32),
            ),
        ],
    )


def _inject(monkeypatch) -> None:
    """临时注入（不等 compat）：WARP_KERNEL_PATCHES 全部符号 + MeshData 的两个方法。

    MeshData 的替换函数在 cpu/cuda 设备上回调 ``_cannrobo_original``。碰撞 ``Function`` 的
    模块符号是整体替换的，所以 cpu 的 Warp 参考要在注入前跑完；``monkeypatch.context()``
    退出时全部还原。
    """
    from cannrobo._src.geom.data import data_mesh

    from cannrobo import compat

    for (module_name, symbol), ref_name in compat.WARP_KERNEL_PATCHES.items():
        module = importlib.import_module(module_name)
        replacement = getattr(warp_ref, ref_name)
        if getattr(replacement, "_cannrobo_original", None) is None:
            replacement._cannrobo_original = getattr(module, symbol)
        monkeypatch.setattr(module, symbol, replacement)
    for name, replacement in (
        ("__post_init__", mesh_data_post_init),
        ("_load_mesh_to_warp", load_mesh_to_torch),
    ):
        current = data_mesh.MeshData.__dict__[name]
        if getattr(replacement, "_cannrobo_original", None) is None:
            replacement._cannrobo_original = current
        monkeypatch.setattr(data_mesh.MeshData, name, replacement)


def _restore_warp_oracles(monkeypatch) -> None:
    """cpu 参考必须走上游 Warp 类：若同一进程里 compat 已把碰撞 Function 换成 torch 版，临时换回原类。"""
    checker = importlib.import_module("cannrobo._src.geom.collision.checker_collision")
    for symbol in ("SphereObstacleCollision", "SweptSphereObstacleCollision"):
        current = getattr(checker, symbol)
        original = getattr(current, "_cannrobo_original", None)
        if original is not None:
            monkeypatch.setattr(checker, symbol, original)


def _build_scene(device: torch.device):
    from cannrobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
    from cannrobo._src.types.device_cfg import DeviceCfg

    cfg = SceneCollisionCfg(
        device_cfg=DeviceCfg(device=device, dtype=torch.float32), scene_model=_scene_cfg()
    )
    return SceneCollision.from_config(cfg)


def _run_scene(scene, spheres: torch.Tensor, swept: bool):
    from cannrobo._src.geom.collision.buffer_collision import CollisionBuffer

    device = scene.device_cfg.device
    x = spheres.to(device).clone().requires_grad_(True)
    buffer = CollisionBuffer.from_shape(x.shape, scene.device_cfg)
    weight = torch.tensor([1.0], device=device)
    eta = torch.tensor([0.03], device=device)
    if swept:
        out = scene.checker.get_swept_sphere_distance(
            scene.data, x, buffer, weight, eta, torch.tensor([0.1], device=device), True, None, True
        )
    else:
        out = scene.checker.get_sphere_distance(scene.data, x, buffer, weight, eta, None, True)
    cot = torch.randn(out.shape, generator=torch.Generator().manual_seed(9)).to(device)
    (g,) = torch.autograd.grad(out, (x,), cot)
    return out.detach().cpu(), buffer.gradient.detach().cpu(), g.cpu()


@pytest.mark.parametrize("device_name", ACCEL_DEVICE_NAMES)
@pytest.mark.parametrize("swept", [False, True])
def test_scene_collision_with_mesh_matches_warp(monkeypatch, swept: bool, device_name: str) -> None:
    """上游 ``SceneCollision`` 加载含网格障碍的场景：cpu（Warp）与加速设备（TorchMesh 注入）的
    机器人球体碰撞代价、梯度缓冲与反向梯度一致。

    场景：长方体（第一种存储，覆盖写）+ icosphere 与 torus 两个网格（累加）；球体是 franka 的
    碰撞球经随机刚体变换摆放、沿轨迹小位移。代价、梯度缓冲、反向梯度对所有球比（固定种子下
    没有球落在最近点并列处；若出现，会表现为代价一致而个别球梯度方向不同）。
    """
    device = _device(device_name)
    gen = np.random.default_rng(21)
    spheres = _robot_sphere_trajectory(gen, b=3, h=5)
    with monkeypatch.context() as m:
        _restore_warp_oracles(m)
        scene_cpu = _build_scene(CPU)
        assert scene_cpu.data.has_meshes() and scene_cpu.data.meshes.get_active_count() == 2
        ref_out, ref_grad_buf, ref_grad = _run_scene(scene_cpu, spheres, swept)
        assert (ref_out > 0).any() and (ref_out == 0).any(), "用例应同时含碰撞与无碰撞的球"

        # 网格确实参与了：去掉网格只剩长方体，碰撞的球应变少
        collided = int((ref_out > 0).sum())
        scene_cpu.data.meshes.set_enabled("ball", False)
        scene_cpu.data.meshes.set_enabled("ring", False)
        box_out, _, _ = _run_scene(scene_cpu, spheres, swept)
        assert int((box_out > 0).sum()) < collided, "网格障碍应产生额外的碰撞代价"

    with monkeypatch.context() as m:
        _inject(m)
        scene_dev = _build_scene(device)
        assert scene_dev.data.meshes.get_active_count() == 2
        assert all(
            isinstance(c.mesh, TorchMesh) and c.mesh.device == device
            for c in scene_dev.data.meshes.wp_cache.values()
        ), f"{device_name} 上的 MeshData 应持有 TorchMesh"
        out, grad_buf, grad = _run_scene(scene_dev, spheres, swept)

    _check(out, ref_out, "scene.cost")
    _check(grad_buf, ref_grad_buf, "scene.gradient", gradient=True)
    _check(grad, ref_grad, "scene.d_spheres", gradient=True)


def test_mesh_data_rejects_warp_mesh_ids_on_torch_path() -> None:
    """``MeshData`` 里的 id 不是 TorchMesh（例如上游 ``wp.Mesh``）时明确报错，不静默跳过。"""
    from cannrobo._src.geom.data.data_mesh import MeshData

    from cannrobo.warp_ref.scene_collision import _ObstacleSet

    class _Fake:
        max_n = 1
        num_envs = 1
        enable = torch.ones(1, 1, dtype=torch.uint8)
        count = torch.ones(1, dtype=torch.int32)
        obstacle_layers = torch.ones(1, 1, dtype=torch.uint32)
        inv_pose = torch.zeros(1, 1, 8)
        world_bounds = torch.zeros(1, 1, 8)
        dims = torch.ones(1, 1, 4)
        mesh_ids = torch.full((1, 1), 10**12, dtype=torch.int64)

    _Fake.__name__ = MeshData.__name__
    with pytest.raises(NotImplementedError, match="不是 TorchMesh"):
        _ObstacleSet(_Fake())
    mesh = TorchMesh.from_trimesh(MESHES["box"]())
    _Fake.mesh_ids = torch.full((1, 1), mesh.id, dtype=torch.int64)
    obs = _ObstacleSet(_Fake())
    assert obs.meshes[0] is mesh
