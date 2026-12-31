# SPDX-License-Identifier: Apache-2.0
"""``cannrobo.metal.mesh``：``TorchMesh.query_point`` 的 Metal kernel 与 torch 版对齐、且在 mps 上默认分派。

与 Warp CPU 的对齐由 ``tests/test_warp_ref_mesh.py`` 的 mps 一组覆盖（自动走 Metal）；这里只比
同一网格上 Metal 与 torch 版的结果：有无结果、符号、距离、最近点逐位一致；面序号只允许在
"距离并列"的点上不同（torch 版渐进求解时候选不是按序号升序，并列取谁不固定；Metal 固定取最小），
此时 ``distance`` 仍逐位相等。
没有 MPS 的机器上整组 skip。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh

from cannrobo.warp_ref.mesh import TorchMesh

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="本机没有 MPS，Metal kernel 不可用"
)

MESHES = {
    "box": lambda: trimesh.creation.box((0.4, 0.3, 0.5)),
    "icosphere": lambda: trimesh.creation.icosphere(subdivisions=3, radius=0.3),
    "torus": lambda: trimesh.creation.torus(0.3, 0.1, major_sections=48, minor_sections=24),
    "annulus": lambda: trimesh.creation.annulus(0.1, 0.3, 0.2),
}


def _points(gen: np.random.Generator, n: int) -> np.ndarray:
    return ((gen.random((n, 3)) - 0.5) * 1.2).astype(np.float32)


@pytest.mark.parametrize("mesh_name", list(MESHES))
def test_metal_matches_torch(mesh_name: str) -> None:
    from cannrobo.metal import mesh as metal_mesh

    device = torch.device("mps")
    mesh = TorchMesh.from_trimesh(MESHES[mesh_name](), device)
    gen = np.random.default_rng(7)
    n = 5000
    pts = torch.as_tensor(_points(gen, n), device=device)
    max_d = torch.as_tensor(gen.choice([0.05, 0.2, 10.0], size=n).astype(np.float32), device=device)
    before = metal_mesh.calls
    ref = mesh.query_point(pts, max_d, backend="torch")
    assert mesh.last_backend == "torch"
    out = mesh.query_point(pts, max_d, backend="metal")
    assert mesh.last_backend == "metal"
    assert metal_mesh.calls == before + 1
    torch.mps.synchronize()
    for name in ("result", "sign", "distance", "closest", "u", "v"):
        a = getattr(ref, name).cpu()
        b = getattr(out, name).cpu()
        if name in ("result", "sign", "distance"):
            assert torch.equal(a, b), f"{mesh_name}.{name} 与 torch 版不一致"
    found = ref.result.cpu()
    face_a, face_b = ref.face.cpu(), out.face.cpu()
    same_face = face_a == face_b
    # 面相同时最近点与重心坐标逐位一致
    for name in ("closest", "u", "v"):
        a = getattr(ref, name).cpu()
        b = getattr(out, name).cpu()
        assert torch.equal(a[same_face], b[same_face]), f"{mesh_name}.{name} 面相同但值不同"
    # 面不同只允许在并列点上：到两个最近点的距离相同（distance 已逐位相等），且占比很小
    tie = found & ~same_face
    assert (face_b[tie] <= face_a[tie]).all(), "Metal 并列时应取面序号最小的"
    # 远处点（max_distance 10）到多个三角形的距离在 fp32 下相等的很多，并列占比可到一成
    assert tie.sum() <= 0.15 * found.sum()
    assert (face_b[~found] == -1).all()
    assert found.any() and not found.all()
    assert (out.sign.cpu()[found] < 0).any()


def test_default_dispatch_uses_metal_on_mps() -> None:
    """mps 上不传 backend 时自动走 Metal；cpu 上走 torch。"""
    from cannrobo.metal import mesh as metal_mesh

    tm = MESHES["icosphere"]()
    pts = torch.as_tensor(_points(np.random.default_rng(1), 300))
    before = metal_mesh.calls
    cpu_mesh = TorchMesh.from_trimesh(tm, "cpu")
    cpu_mesh.query_point(pts, 1.0)
    assert cpu_mesh.last_backend == "torch"
    assert metal_mesh.calls == before
    mesh = TorchMesh.from_trimesh(tm, "mps")
    q = mesh.query_point(pts.to("mps"), 1.0)
    assert mesh.last_backend == "metal"
    assert metal_mesh.calls == before + 1
    assert hasattr(mesh, "_metal_buffers"), "扁平缓冲应缓存在 TorchMesh 上"
    assert q.result.device.type == "mps" and q.closest.shape == (300, 3)
    # 空输入不派发 kernel
    q0 = mesh.query_point(torch.zeros(0, 3, device="mps"), 1.0)
    assert q0.result.shape == (0,)


def test_single_dispatch() -> None:
    """一次 Metal 查询只有个位数的 aten 派发、没有主机同步算子。"""
    from torch.utils._python_dispatch import TorchDispatchMode

    mesh = TorchMesh.from_trimesh(MESHES["torus"](), "mps")
    pts = torch.as_tensor(_points(np.random.default_rng(2), 3000), device="mps")
    mesh.query_point(pts, 1.0)  # 预热：编译 kernel、建缓冲
    names: list[str] = []

    class Count(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            names.append(str(func))
            return func(*args, **(kwargs or {}))

    with Count():
        mesh.query_point(pts, 1.0)
    assert len(names) < 10, names
    assert not any("_local_scalar_dense" in n or "nonzero" in n for n in names), names
