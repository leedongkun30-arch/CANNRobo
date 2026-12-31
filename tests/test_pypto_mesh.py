# SPDX-License-Identifier: Apache-2.0
"""``TorchMesh.query_point`` 的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式：

- **golden 是纯 CPU torch**——就是 ``warp_ref/mesh.py`` 的 ``_query_point_torch``
  （``backend="torch"``），在 ``torch.device("cpu")`` 上跑、不 import ``torch_npu``。
  它本身已经和**上游 Warp CPU** 对齐（``tests/test_warp_ref_mesh.py``，在 Mac 上跑），
  所以这条链等价于"与 Warp 逐点一致"。
- **网格工厂自带在本文件里**（盒子 / UV 球 / 圆环 / 两个分离的盒子，纯 torch 生成，
  不依赖 ``trimesh``——容器里没有）。每个网格都按有符号体积校正朝向，保证法向一致朝外。
  UV 球的两极有退化三角形，顺带覆盖"细长三角形在最近点里被剔除、在射线测试里不剔除"。
- **阈值硬编码在本文件里**（:data:`REL`），不从环境变量或 fixture 取，也不按失败情况放宽。
  ``result`` / ``sign`` 要求**逐元素精确相等**；``distance`` / ``closest`` / ``u`` / ``v``
  用相对容差。
- **``face`` 的判据是自洽性，不是"取面序号最小"**：kernel 里候选按序号升序遍历 + 严格
  ``<``，所以在**同一台设备上**并列时取的是面序号最小的那个（``tests/test_metal_mesh.py``
  就是这么断言的）。但这里比的是两台设备：CCE 默认把 ``a*b+c`` 收缩成 fma、这个 DSL 写不出
  不收缩的乘加，所以两个等距三角形的 ``dist²`` 在 npu 上不再逐位相等，谁更小取决于舍入，
  "取最小"在跨设备比对里**不成立**。所以对面序号不同的点改判三件事：两边的 ``distance``
  相同（上面已经全局比过）、kernel 报的 ``closest`` 确实落在它报的那个面上
  （用 ``(u, v, 1-u-v)`` 重建）、``‖closest − point‖`` 就是它报的 ``distance``。
- **每个用例都跑真实规模**：5000 个查询点 × 1500–2300 个三角形，``max_distance`` 混合
  0.05 / 0.2 / 10.0 三档（覆盖"包围盒就判无结果"、"落格命中"、"全量回退"三条路径）。

没有 npu 时**除源码哈希那条之外**整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的
``pypto_pro``），不是实现缺陷。
"""

from __future__ import annotations

import math

import pytest
import torch

from cannrobo import pypto
from cannrobo.warp_ref.mesh import TorchMesh

#: 需要真实硬件的用例都挂这个标记（源码哈希那条不挂，Mac 上也要跑）。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 网格查询测试",
)

#: 相对容差：最大绝对误差不得超过 ``REL × max|参考值|``（外加 1e-7 兜底全零张量）。
#: 与 ``tests/test_geometry_aabb.py`` 同一口径。
REL = 1.0e-5

#: 允许"面序号不同"的点占比上限。都是 fp32 下距离并列的点：盒子只有 12 个大三角形、
#: ``max_distance = 10`` 的远处点到好几个三角形等距，所以占比可以很高（实测见
#: ``docs/pypto-notes.md``）。真正的正确性证据是 ``distance`` 相等 + 最近点自洽。
TIE_MAX_FRACTION = 0.5

NPU = "npu:0"
CPU = "cpu"


def _orient_outward(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """按有符号体积校正朝向：闭合且绕向一致的网格体积为正时法向朝外。"""
    a = vertices[faces[:, 0]]
    b = vertices[faces[:, 1]]
    c = vertices[faces[:, 2]]
    volume = (a * torch.cross(b, c, dim=-1)).sum() / 6.0
    return faces if volume > 0 else faces.flip(1)


def _box(dx: float, dy: float, dz: float, center=(0.0, 0.0, 0.0)) -> tuple:
    """轴对齐盒子：8 顶点、12 三角形。"""
    hx, hy, hz = dx / 2.0, dy / 2.0, dz / 2.0
    corners = [
        (sx * hx + center[0], sy * hy + center[1], sz * hz + center[2])
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    vertices = torch.tensor(corners, dtype=torch.float32)
    quads = [
        (0, 1, 3, 2),  # x-
        (4, 6, 7, 5),  # x+
        (0, 4, 5, 1),  # y-
        (2, 3, 7, 6),  # y+
        (0, 2, 6, 4),  # z-
        (1, 5, 7, 3),  # z+
    ]
    faces = []
    for p, q, r, s in quads:
        faces.append((p, q, r))
        faces.append((p, r, s))
    return vertices, _orient_outward(vertices, torch.tensor(faces, dtype=torch.int64))


def _grid_faces(nu: int, nv: int, wrap_v: bool) -> torch.Tensor:
    """``(nu, nv)`` 参数网格的四边形三角化；``wrap_v`` 为真时 v 方向也首尾相接。"""
    faces = []
    v_max = nv if wrap_v else nv - 1
    for i in range(nu):
        i1 = (i + 1) % nu
        for j in range(v_max):
            j1 = (j + 1) % nv
            p00 = i * nv + j
            p10 = i1 * nv + j
            p11 = i1 * nv + j1
            p01 = i * nv + j1
            faces.append((p00, p10, p11))
            faces.append((p00, p11, p01))
    return torch.tensor(faces, dtype=torch.int64)


def _uv_sphere(radius: float, nu: int = 40, nv: int = 20) -> tuple:
    """UV 球：两极有退化（细长）三角形，正好覆盖细长三角形的两条不同处理。"""
    pts = []
    for i in range(nu):
        phi = 2.0 * math.pi * i / nu
        for j in range(nv):
            theta = math.pi * j / (nv - 1)
            pts.append(
                (
                    radius * math.sin(theta) * math.cos(phi),
                    radius * math.sin(theta) * math.sin(phi),
                    radius * math.cos(theta),
                )
            )
    vertices = torch.tensor(pts, dtype=torch.float32)
    return vertices, _orient_outward(vertices, _grid_faces(nu, nv, wrap_v=False))


def _torus(major: float, minor: float, nu: int = 48, nv: int = 24) -> tuple:
    """圆环：非凸、亏格 1，射线投票要穿过两层壁。"""
    pts = []
    for i in range(nu):
        phi = 2.0 * math.pi * i / nu
        for j in range(nv):
            theta = 2.0 * math.pi * j / nv
            rr = major + minor * math.cos(theta)
            pts.append((rr * math.cos(phi), rr * math.sin(phi), minor * math.sin(theta)))
    vertices = torch.tensor(pts, dtype=torch.float32)
    return vertices, _orient_outward(vertices, _grid_faces(nu, nv, wrap_v=True))


def _two_boxes() -> tuple:
    """两个分离的盒子：3D 均匀网格里有大量空格子，覆盖"格内无候选"这条。"""
    v0, f0 = _box(0.3, 0.3, 0.3, center=(-0.35, 0.0, 0.0))
    v1, f1 = _box(0.2, 0.5, 0.2, center=(0.4, 0.1, 0.0))
    return torch.cat((v0, v1)), torch.cat((f0, f1 + v0.shape[0]))


MESHES = {
    "box": lambda: _box(0.4, 0.3, 0.5),
    "uv_sphere": lambda: _uv_sphere(0.3),
    "torus": lambda: _torus(0.3, 0.1),
    "two_boxes": _two_boxes,
}


def _problem(seed: int, n: int = 5000):
    """随机查询点与混合三档的 ``max_distance``（固定 seed 的 ``torch.Generator``）。"""
    gen = torch.Generator().manual_seed(seed)
    points = (torch.rand(n, 3, generator=gen) - 0.5) * 1.2
    tier = torch.randint(3, (n,), generator=gen)
    max_d = torch.tensor([0.05, 0.2, 10.0])[tier]
    return points.contiguous(), max_d.contiguous()


def _assert_close(actual: torch.Tensor, expect: torch.Tensor, name: str) -> float:
    """最大绝对误差不超过 ``REL × max|参考值|``；返回最大绝对误差。"""
    got = actual.detach().to(CPU).double()
    ref = expect.detach().to(CPU).double()
    assert got.shape == ref.shape, f"{name} 形状不符：{got.shape} vs {ref.shape}"
    if got.numel() == 0:
        return 0.0
    assert bool(torch.isfinite(got).all()), f"{name} 含非有限值"
    error = float((got - ref).abs().max())
    allowed = REL * float(ref.abs().max()) + 1.0e-7
    assert error <= allowed, f"{name} 最大误差 {error:.3e} 超过允许值 {allowed:.3e}"
    return error


def _stats() -> int:
    from cannrobo.pypto import mesh as pmesh

    return pmesh.STATS["mesh_query_point"]


def _case(mesh_name: str, seed: int = 7, n: int = 5000) -> dict:
    """npu 的 PyPTO kernel 与纯 CPU torch 参考比对（有无结果、符号、距离、最近点、面序号）。"""
    vertices, faces = MESHES[mesh_name]()
    cpu_mesh = TorchMesh(vertices, faces)
    npu_mesh = TorchMesh(vertices.to(NPU), faces.to(NPU))
    points, max_d = _problem(seed, n)

    ref = cpu_mesh.query_point(points, max_d, backend="torch")
    assert cpu_mesh.last_backend == "torch"
    before = _stats()
    got = npu_mesh.query_point(points.to(NPU), max_d.to(NPU))
    assert npu_mesh.last_backend == "pypto", "npu 上应当自动走 PyPTO"
    assert _stats() == before + 1, "每次查询应当恰好一次 kernel 启动"
    assert hasattr(npu_mesh, "_pypto_buffers"), "扁平缓冲应缓存在 TorchMesh 上"

    found_ref = ref.result.to(CPU)
    found_got = got.result.to(CPU)
    assert torch.equal(found_ref, found_got), f"{mesh_name}: result 必须逐元素相等"
    assert bool(found_ref.any()) and not bool(found_ref.all()), "用例应当同时有命中与不命中"
    assert torch.equal(ref.sign.to(CPU), got.sign.to(CPU)), f"{mesh_name}: sign 必须逐元素相等"
    assert bool((got.sign.to(CPU)[found_got] < 0).any()), "应当有判为内部的点"

    face_ref = ref.face.to(CPU)
    face_got = got.face.to(CPU)
    assert bool((face_got[~found_got] == -1).all()), "没结果时 face 必须是 -1"
    assert bool(torch.isinf(got.distance.to(CPU)[~found_got]).all()), "没结果时距离必须是 inf"

    errors = {
        "distance": _assert_close(
            got.distance.to(CPU)[found_got], ref.distance.to(CPU)[found_ref], "distance"
        )
    }
    same_face = (face_ref == face_got) & found_ref
    for name in ("closest", "u", "v"):
        a = getattr(ref, name).to(CPU)
        b = getattr(got, name).to(CPU)
        errors[name] = _assert_close(b[same_face], a[same_face], f"{mesh_name}.{name}")

    tie = found_ref & (face_ref != face_got)
    assert int(tie.sum()) <= TIE_MAX_FRACTION * int(found_ref.sum()), (
        f"{mesh_name}: 面序号不同的点占比 {int(tie.sum())}/{int(found_ref.sum())} 过高"
    )
    if int(tie.sum()):
        # 自洽性：closest 必须落在 kernel 自己报的那个面上，且距离就是它报的 distance。
        faces_tie = face_got[tie]
        uu = got.u.to(CPU)[tie].unsqueeze(-1)
        vv = got.v.to(CPU)[tie].unsqueeze(-1)
        rebuilt = (
            cpu_mesh._a[faces_tie] * uu
            + cpu_mesh._b[faces_tie] * vv
            + cpu_mesh._c[faces_tie] * (1.0 - uu - vv)
        )
        got_closest = got.closest.to(CPU)[tie]
        _assert_close(got_closest, rebuilt, f"{mesh_name}.closest(并列点按面重建)")
        _assert_close(
            (got_closest - points[tie]).norm(dim=-1),
            got.distance.to(CPU)[tie],
            f"{mesh_name}.distance(并列点自洽)",
        )
    errors["tie"] = int(tie.sum())
    errors["found"] = int(found_ref.sum())
    return errors


# ---------------------------------------------------------------------------
# 源码哈希：不挂硬件标记，任何机器上都跑
# ---------------------------------------------------------------------------


def test_source_hash_is_registered_and_fresh() -> None:
    """``_build`` 的源码改了但登记的哈希没更新时必须失败（见 ``docs/pypto-notes.md`` §2.3）。"""
    from cannrobo.pypto import mesh as pmesh

    pypto.assert_fresh("mesh_query_point")
    assert len(pmesh.MESH_SOURCE_SHA) == 16


def test_mesh_factories_are_closed_and_outward() -> None:
    """网格工厂自检（不碰设备）：有符号体积为正、面下标不越界、有效三角形数合理。"""
    for name, factory in MESHES.items():
        vertices, faces = factory()
        a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
        volume = float((a * torch.cross(b, c, dim=-1)).sum() / 6.0)
        assert volume > 0.0, f"{name} 的有符号体积应为正（法向朝外）"
        assert int(faces.min()) >= 0 and int(faces.max()) < vertices.shape[0]
        mesh = TorchMesh(vertices, faces)
        assert 0 < mesh._num_valid <= mesh.num_faces
        if name == "uv_sphere":
            assert mesh._num_valid < mesh.num_faces, "UV 球两极应当有被剔除的细长三角形"


# ---------------------------------------------------------------------------
# 真实规模
# ---------------------------------------------------------------------------


@requires_npu
@pytest.mark.parametrize("mesh_name", list(MESHES))
def test_query_matches_cpu(mesh_name: str) -> None:
    """5000 个查询点 × 混合三档 ``max_distance``，四种网格。"""
    _case(mesh_name)


@requires_npu
def test_far_points_report_no_result() -> None:
    """全部点都远在 ``max_distance`` 之外：无结果、符号 +1、距离 inf、最近点等于查询点。"""
    vertices, faces = MESHES["box"]()
    mesh = TorchMesh(vertices.to(NPU), faces.to(NPU))
    points = torch.full((512, 3), 50.0)
    out = mesh.query_point(points.to(NPU), 0.1)
    assert mesh.last_backend == "pypto"
    assert not bool(out.result.to(CPU).any())
    assert bool((out.sign.to(CPU) == 1.0).all())
    assert bool(torch.isinf(out.distance.to(CPU)).all())
    assert torch.equal(out.closest.to(CPU), points)
    assert bool((out.face.to(CPU) == -1).all())


@requires_npu
def test_scalar_max_distance_and_small_batches() -> None:
    """标量 ``max_distance``（会 ``expand`` 成非连续视图）与小批量（1 / 7 个点）。"""
    vertices, faces = MESHES["torus"]()
    cpu_mesh = TorchMesh(vertices, faces)
    npu_mesh = TorchMesh(vertices.to(NPU), faces.to(NPU))
    for n in (1, 7, 63):
        points, _ = _problem(21, n)
        ref = cpu_mesh.query_point(points, 10.0, backend="torch")
        got = npu_mesh.query_point(points.to(NPU), 10.0)
        assert npu_mesh.last_backend == "pypto"
        assert torch.equal(ref.result.to(CPU), got.result.to(CPU))
        assert torch.equal(ref.sign.to(CPU), got.sign.to(CPU))
        _assert_close(got.distance.to(CPU), ref.distance.to(CPU), f"distance[n={n}]")


@requires_npu
def test_empty_query_does_not_launch() -> None:
    """空输入不启动 kernel，输出形状仍然正确。"""
    vertices, faces = MESHES["box"]()
    mesh = TorchMesh(vertices.to(NPU), faces.to(NPU))
    before = _stats()
    out = mesh.query_point(torch.zeros(0, 3, device=NPU), 1.0)
    assert _stats() == before
    assert out.result.shape == (0,) and out.closest.shape == (0, 3)


@requires_npu
def test_repeated_calls_stay_correct() -> None:
    """同一份 kernel 连续调用多次：缓存的扁平缓冲与输出 buffer 复用不会把结果带脏。"""
    for index in range(24):
        _case("torus", seed=200 + index, n=777)


# ---------------------------------------------------------------------------
# 分派开关与错误处理
# ---------------------------------------------------------------------------


@requires_npu
def test_env_switch_disables_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_PYPTO=0`` 时回到 torch 路径（A/B 对照用）。"""
    monkeypatch.setenv("CANNROBO_PYPTO", "0")
    vertices, faces = MESHES["box"]()
    mesh = TorchMesh(vertices.to(NPU), faces.to(NPU))
    points, max_d = _problem(5, 128)
    before = _stats()
    mesh.query_point(points.to(NPU), max_d.to(NPU))
    assert mesh.last_backend == "torch"
    assert _stats() == before


@requires_npu
def test_explicit_backend_selection() -> None:
    """``backend="pypto"`` 强制走 kernel，``backend="torch"`` 强制走 torch；未知名字报错。"""
    vertices, faces = MESHES["box"]()
    mesh = TorchMesh(vertices.to(NPU), faces.to(NPU))
    points, max_d = _problem(6, 64)
    mesh.query_point(points.to(NPU), max_d.to(NPU), backend="torch")
    assert mesh.last_backend == "torch"
    mesh.query_point(points.to(NPU), max_d.to(NPU), backend="pypto")
    assert mesh.last_backend == "pypto"
    with pytest.raises(ValueError, match="未知 backend"):
        mesh.query_point(points.to(NPU), max_d.to(NPU), backend="nope")
