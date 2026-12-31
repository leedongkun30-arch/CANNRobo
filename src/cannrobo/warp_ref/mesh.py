# SPDX-License-Identifier: Apache-2.0
"""三角网格最近点 / 符号距离查询（Warp ``wp.Mesh`` + ``wp.mesh_query_point``）的纯 torch 替代。

上游在三处用 Warp 的网格查询：

- ``geom/data/data_mesh.py``：``MeshData._load_mesh_to_warp`` 把 trimesh 顶点/面建成 ``wp.Mesh``
  （BVH），``compute_local_sdf_with_grad`` 在碰撞 kernel 里对每个球心调 ``wp.mesh_query_point``
  得到带符号距离与梯度；
- ``geom/sphere_fit/wp_mesh_query.py``：``WarpMeshQuery`` 的三个 kernel（内外掩码、SDF+梯度、
  最近点）供球体拟合（``fit_voxel`` / ``fit_morphit`` / ``metrics``）使用。

Warp 在 macOS 只有 cpu 设备、``wp.from_torch`` 不接受 mps 张量，所以非 cpu/cuda 设备上这些路径
要换成这里的 :class:`TorchMesh`。设备无关、fp32、不依赖第三方 BVH 库。

Warp ``mesh_query_point`` 的语义（``warp/native/mesh.h``，Warp 1.19，``wp.Mesh`` 默认不开
``support_winding_number``，``wp.mesh_query_point`` 对应原生 ``mesh_query_point``）：

1. **最近点**：遍历所有三角形（BVH 只是剪枝），跳过"退化/细长"三角形
   （``|e0×e1| / (|e0|²+|e1|²+|e2|²) < 1e-6``），用 Ericson 的 ``closest_point_to_triangle``
   求重心坐标 ``(u, v, w)``、最近点 ``c = u·p + v·q + w·r``；只接受**严格**小于 ``max_dist`` 的
   结果（``dist² < max_dist²``），否则 ``result = False``。
2. **符号**：不是法向也不是 winding number，而是 ``mesh_query_inside_ray_tracing``：从查询点沿
   ``+x``、``+y``、``+z`` 各发一条射线，对每条射线取 **最近命中**（Woop 射线-三角形测试，
   ``t >= 0``）的朝向：命中背面（``det < 0``，即三角形法向与射线同向）记一票"在内部"；
   三票里 ≥ 2 票为内部则 ``sign = -1``，否则 ``+1``。符号判定不受 ``max_dist`` 限制，扫描整个
   网格，所以要求网格封闭、面朝外一致。
3. ``mesh_eval_position(face, u, v)`` 返回 ``u·p + v·q + (1-u-v)·r``，上游用它取最近点。

这里逐条复现：最近点用同一套 Ericson 分支顺序（结果在三角形内部/边/顶点处的重心坐标与 Warp
一致）；符号用同样的三轴射线多数投票（Woop 测试的 ``U/V/W`` 在 fp32 下直接乘减，Warp 用 FMA 的
``diff_product`` 并在恰好为 0 时用 double 重算——只影响射线恰好穿过边/顶点的测度零情形）。
最近点并列（查询点到两个三角形等距，典型是落在公共边/顶点的垂足上）时 Warp 取 BVH 遍历先遇到的
面，这里取面序号最小的，``face`` 可能不同但距离与最近点坐标相同。

算法与复杂度（``P`` 个查询点、``T`` 个三角形；设计目标是 mps 这类"派发/同步开销主导、
逐元素算子吞吐只有每毫秒几百万元素"的设备——一次 ``(1e4, 320)`` 的逐元素算子约 1 ms，
而精确最近点要 130 多次这样的算子，所以既不能对 ``(P, T)`` 稠密算，也不能用 ``nonzero``
逐块压缩候选）：

- 最近点：建网格时在"有效三角形包围盒外扩半条对角线"的区域上建 3D 均匀网格，每个格子预存一份
  **对格内任意点都足以求出精确最近三角形的候选列表**（``u_c = min_v maxdist(格, v)`` 是格内任意
  点最近距离的上界，列表取 ``mindist(格, AABB_t) ≤ u_c`` 的三角形，见 :meth:`TorchMesh._build_cell_grid`）。
  查询时每个点只做 ``O(1)`` 个小算子落格、取候选数，把候选数一次性取回主机（第一次同步），按候选数
  分档（``8, 16, 32, …``），每档以固定 ``K`` 列的定长候选表做精确 Ericson 最近点、``argmin``；
  候选对多的档先只算每点 AABB 下界最近的 8 个候选，用第 9 个候选的下界判定是否已精确，只有
  判定失败的点再算全部候选（第二次同步）。网格外的点若到网格盒的距离
  已不小于 ``max_dist`` 直接判无结果，否则按全部三角形算。全程没有 ``nonzero``/布尔索引，
  每次查询最多两次主机同步（原实现每块每轴一次，一次查询约 20 次）。
- 符号的三轴射线测试：建网格时三轴各建投影 AABB 的 2D 均匀网格（固定容量 ``C``，通常是 ``T``
  的几十分之一），查询时三轴合并成 ``(3, P, C)`` 一批做 Woop 测试，``argmin`` 取最近命中；
  形状固定、零同步。
- 所有 ``(P, K)`` / ``(3, P, C)`` 的中间量按 ``chunk_elements``（默认 2^22 个元素）分块；
  网格表随 ``T`` 线性增长（候选表条目上限 2^24，超出自动把格数减半）。适用规模是几百到几万个
  三角形、每次几千到几十万个查询点；球心附近"到所有三角形几乎等距"的点仍要算全部三角形，
  那是精确算法的固有代价。

梯度：SDF 对查询点的梯度是最近点方向。两处上游 kernel 的约定不同，这里各自照抄——
``data_mesh.compute_local_sdf_with_grad`` 返回 ``-(cl - pt)/|cl - pt|``（不乘符号，
``|cl - pt| <= 1e-6`` 时为 0），``wp_mesh_query._sdf_forward_kernel`` 返回
``(pt - cl)/|pt - cl| · sign``（``|pt - cl| <= 1e-8`` 时为 0）。

注入清单（由 ``compat`` 统一处理，本模块不改 ``compat.py``）：

- 模块符号替换（可直接追加进 ``WARP_KERNEL_PATCHES``，右侧是 ``warp_ref`` 里的名字）：

  - ``("curobo._src.geom.sphere_fit.wp_mesh_query", "WarpMeshQuery")`` -> ``TorchMeshQuery``
  - ``("curobo._src.geom.sphere_fit.metrics", "WarpMeshQuery")`` -> ``TorchMeshQuery``
  - ``("curobo._src.geom.sphere_fit.fit_voxel", "WarpMeshQuery")`` -> ``TorchMeshQuery``
  - ``("curobo._src.geom.sphere_fit.fit_morphit", "WarpMeshQuery")`` -> ``TorchMeshQuery``
    （``WarpSphereSDFFunction`` 只调 ``mesh_query.query_sdf``，鸭子类型兼容，不必替换）

- 类属性替换（``MeshData`` 的方法，``WARP_KERNEL_PATCHES`` 目前只支持模块级符号，需要在
  compat 里加一条"类属性"注入，并同样把原函数记到替换函数的 ``_cannrobo_original`` 上，
  因为替换函数在 cpu/cuda 设备上会回调原函数——同一进程里 cpu 上的上游 Warp 路径要继续可用）：

  - ``curobo._src.geom.data.data_mesh.MeshData.__post_init__`` -> :func:`mesh_data_post_init`
    （上游无条件 ``wp.device_from_torch(device)``，mps 上直接抛 ``Unsupported Torch device``）
  - ``curobo._src.geom.data.data_mesh.MeshData._load_mesh_to_warp`` -> :func:`load_mesh_to_torch`
    （非 Warp 设备上建 :class:`TorchMesh` 并放进 ``wp_cache``，``mesh_ids`` 存 TorchMesh 的 id）

- 场景碰撞的 mesh 分支已在 :mod:`cannrobo.warp_ref.scene_collision` 内部通过
  ``mesh_ids`` -> :meth:`TorchMesh.from_id` 接上，不需要额外注入；``MeshData.update_from_warp_id``
  （外部 Warp 网格 id，感知路径）不在范围内，遇到非 TorchMesh 的 id 会明确报错。
"""

from __future__ import annotations

import bisect
import itertools
import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from cannrobo.metal import is_available as metal_available

#: 与 Warp ``mesh_query_point`` 一致的细长三角形阈值。
SLIVER_EPS = 1.0e-6
#: ``data_mesh._SDF_EPS``：最近点与查询点重合时梯度取 0。
SDF_EPS = 1.0e-6
#: ``wp_mesh_query._sdf_forward_kernel`` 的梯度阈值。
QUERY_GRAD_EPS = 1.0e-8
#: 分块时 ``P×T`` 中间张量的元素数上限。
DEFAULT_CHUNK_ELEMENTS = 1 << 22
#: 射线投票用的 2D 均匀网格每轴最大格数。
_RAY_GRID_MAX = 64
#: 粗筛的相对/绝对余量：只会多留候选，不会漏掉真正的最近三角形。
_PRUNE_REL = 1.0e-5
_PRUNE_ABS = 1.0e-12
#: 最近点查询用的 3D 均匀网格：每轴格数的上限与下限、候选表总条目数上限（超出就把格数减半）。
#:
#: ``_CELL_GRID_MAX`` 维持 24。**量过把它抬到 48 的效果，没有采纳**，记录在这里省得重做：
#: 48 下候选表从 6.3 M 涨到 26.4 M（25 → 106 MB），离散 / 扫掠两个网格 kernel 自己
#: **1.55× / 1.60×**（A5 卡 4，固定输入，809.4 → 521.4 µs、1398.1 → 874.6 µs），
#: 再细到 80 还能到 1.86× / 2.02× 但候选表要 335 MB。**没采纳的理由是收益只停在 kernel 一级**：
#:
#: - `plan_pose_mesh` 的整负载**量不出来**——同一设置下每轮网格 kernel 的启动数在
#:   158–663 之间跳（规划器迭代轮数随数值微动而变），墙钟跟着启动数走而不是跟着设置走；
#:   分两次跑的 bench 还给出 193.5 → 214.1 ms（0.90×，更差）。
#: - mps 上是平的（同一棵树各跑 3 次，最好 min 395.4 vs 395.2 ms）——所以它**不是**
#:   设备无关的收益，只在 npu 的 kernel 一级成立。
#: - 代价是实打实的：真实网格的建表时间 **7–8×**（本机 uv_sphere 0.063 → 0.468 s、
#:   torus 0.088 → 0.725 s），本机全量测试 14.8 → 30.4 s。
#:
#: 要网格查询吞吐、又付得起建表时间的人，把这一个常量改成 48 即可（正确性不受影响：
#: 候选判据 ``mindist(格, AABB_t) ≤ u_c`` 是保守的，细化只会让候选集变成仍然含真正最近
#: 三角形的子集；板上 pypto 59 / warp_ref 134 / parity 41 / e2e 11 在 48 下全过）。
#: ``_CELL_TABLE_MAX`` 是每个网格的显存护栏（最多 ``1<<24`` 条 = 67 MB），不要跟着改。
_CELL_GRID_MAX = 24
_CELL_GRID_MIN = 4
_CELL_TABLE_MAX = 1 << 24
#: 起始格数按"每个有效三角形摊到几个格子"定：``g = clamp(∛(faces · 本常量), MIN, MAX)``。
#: 原来起始格数**直接取上限**，于是一个 12 面的长方体也去建 24³ = 13824 个格子、
#: 候选表 0.09 M 条——纯属给小网格白建。按面数定之后：12 面 → ``g=10``（表 0.01 M，9× 小）、
#: 24 面 → ``g=13``；而 164 面以上一律被上限夹成 24，**所以真实网格的行为一个字节都没变**。
#: 86 这个数是从"抬上限"那组实测反推的（1280 面在 ``g=48`` 最优，``48³/1280 ≈ 86``），
#: 留着是为了上限真要抬到 48 时这条规则直接就是对的。
_CELL_CELLS_PER_FACE = 86
#: 候选数分档：每个点按候选三角形数归入不小于它的最小档，同档的点用同一固定候选数 ``K`` 做精确计算。
_TIER_MIN = 8
#: 相邻两档合并的阈值：并档多算的点—三角形对不超过这个数就合并。
_TIER_MERGE = 1 << 17
#: 渐进求解：一档的点—候选对不少于 ``_PROGRESSIVE_MIN_PAIRS`` 且 ``K > _PROGRESSIVE_FIRST`` 时，先只对
#: 每个点按 AABB 下界最近的 ``_PROGRESSIVE_FIRST`` 个候选精确求解，用第 ``_PROGRESSIVE_FIRST + 1`` 个
#: 候选的下界判定是否已经精确，只有判定失败的点再算全部候选（多一次主机同步）。
_PROGRESSIVE_MIN_PAIRS = 1 << 17
_PROGRESSIVE_FIRST = 8

def _pypto_dispatch(points: torch.Tensor) -> bool:
    """点是否应该走 :mod:`cannrobo.pypto.mesh` 的 kernel（只加 npu 这一条分派）。

    判定委托给 :func:`cannrobo.pypto.should_dispatch`（它负责设备、框架可用性和
    ``CANNROBO_PYPTO`` 开关）。cpu / mps / cuda 的行为一个字都没变。
    """
    from cannrobo import pypto

    return pypto.should_dispatch(points)


_IDS = itertools.count(1)
_REGISTRY: weakref.WeakValueDictionary[int, TorchMesh] = weakref.WeakValueDictionary()


@dataclass
class MeshQueryPoint:
    """:meth:`TorchMesh.query_point` 的结果，字段对应 Warp ``MeshQueryPoint``。

    ``result`` 为 False 的位置：``face = -1``、``u = v = 0``、``closest`` 等于查询点、
    ``distance = inf``。``sign`` 的射线投票不受 ``max_distance`` 限制，但 :meth:`TorchMesh.query_point`
    只对"到网格包围盒的距离小于 ``max_distance``"的点做投票（其余点不可能有结果，上游所有用法
    也只在 ``result`` 为 True 时读 ``sign``），这些点的 ``sign`` 固定为 ``+1``；要对任意点求符号用
    :meth:`TorchMesh.query_inside`。
    """

    result: torch.Tensor
    sign: torch.Tensor
    face: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    closest: torch.Tensor
    distance: torch.Tensor


def _dot3(ax, ay, az, bx, by, bz):
    """Warp ``dot(vec3, vec3)`` 的求和顺序：``x·x + y·y + z·z``。"""
    return ax * bx + ay * by + az * bz


def _closest_point_to_triangle(tri: tuple[torch.Tensor, ...], p: torch.Tensor):
    """Warp ``closest_point_to_triangle``（Ericson）的稠密向量化版。

    Args:
        tri: 三角形标量 ``(ax, ay, az, bx, by, bz, cx, cy, cz, abx, aby, abz, acx, acy, acz)``，
            每个 ``(T,)``（全部三角形）或 ``(Pc, T)``（每个点各自的候选）。
        p: ``(Pc, 3)`` 查询点。

    Returns:
        ``(Pc, T)`` 的重心坐标 ``(u, v, w)`` 与最近点到查询点的距离平方 ``dsq``。全程只用
        ``(Pc, T)`` 标量中间量（不出现 ``(Pc, T, 3)``），每对的加法/乘法顺序与 Warp 逐项一致
        （``ab·(p − a)`` 先减后点积；展开成 ``ab·p − ab·a`` 的矩阵乘形式会在舍入量级上改变
        最近点，对贴近表面的点其 SDF 梯度方向就对不上 Warp）。
        分支顺序与 Warp 完全一致：顶点 a、顶点 b、边 ab、顶点 c、边 ac、边 bc、面内。
    """
    ax, ay, az, bx, by, bz, cx, cy, cz, abx, aby, abz, acx, acy, acz = (
        t if t.dim() == 2 else t[None] for t in tri
    )
    px, py, pz = (p[:, i, None] for i in range(3))
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = _dot3(abx, aby, abz, apx, apy, apz)
    d2 = _dot3(acx, acy, acz, apx, apy, apz)
    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = _dot3(abx, aby, abz, bpx, bpy, bpz)
    d4 = _dot3(acx, acy, acz, bpx, bpy, bpz)
    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = _dot3(abx, aby, abz, cpx, cpy, cpz)
    d6 = _dot3(acx, acy, acz, cpx, cpy, cpz)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    zero = torch.zeros_like(d1)
    one = torch.ones_like(d1)
    e43 = d4 - d3
    e56 = d5 - d6

    r1 = (d1 <= 0.0) & (d2 <= 0.0)
    r2 = (d3 >= 0.0) & (d4 <= d3)
    r3 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    r4 = (d6 >= 0.0) & (d5 <= d6)
    r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    r6 = (va <= 0.0) & (e43 >= 0.0) & (e56 >= 0.0)

    v3 = d1 / (d1 - d3)
    w5 = d2 / (d2 - d6)
    w6 = e43 / (e43 + e56)
    denom = 1.0 / (va + vb + vc)
    v7 = vb * denom
    w7 = vc * denom

    # 从最后一个分支往前覆盖，保证"第一个为真的分支"胜出。
    v = v7
    w = w7
    v = torch.where(r6, 1.0 - w6, v)
    w = torch.where(r6, w6, w)
    v = torch.where(r5, zero, v)
    w = torch.where(r5, w5, w)
    v = torch.where(r4, zero, v)
    w = torch.where(r4, one, w)
    v = torch.where(r3, v3, v)
    w = torch.where(r3, zero, w)
    v = torch.where(r2, one, v)
    w = torch.where(r2, zero, w)
    v = torch.where(r1, zero, v)
    w = torch.where(r1, zero, w)
    u = 1.0 - v - w
    # Warp：closest = u·a + v·b + w·c，dist² = dot(closest − p, closest − p)
    dx = (u * ax + v * bx + w * cx) - px
    dy = (u * ay + v * by + w * cy) - py
    dz = (u * az + v * bz + w * cz) - pz
    return u, v, w, _dot3(dx, dy, dz, dx, dy, dz)


class TorchMesh:
    """带预计算三角形数据的三角网格，提供与 Warp ``mesh_query_point`` 同语义的批量查询。

    Args:
        vertices: ``(V, 3)`` 顶点，任意可转 fp32 张量的对象；张量的设备决定网格所在设备。
        faces: ``(T, 3)`` 或平铺的 ``(3T,)`` 三角形顶点下标。
        chunk_elements: 分块时 ``P×T`` 中间张量的元素数上限。

    每个实例有进程内唯一的整数 ``id``（从 1 起），可写进上游 ``MeshData.mesh_ids`` 并用
    :meth:`from_id` 取回，对应 ``wp.Mesh.id``。
    """

    def __init__(self, vertices: Any, faces: Any, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS):
        points = torch.as_tensor(
            np.asarray(vertices) if not torch.is_tensor(vertices) else vertices
        )
        points = points.to(torch.float32).reshape(-1, 3)
        indices = torch.as_tensor(np.asarray(faces) if not torch.is_tensor(faces) else faces)
        indices = indices.to(torch.int64).reshape(-1, 3).to(points.device)
        if indices.numel() and (indices.min() < 0 or indices.max() >= points.shape[0]):
            raise ValueError("cannrobo.warp_ref.mesh: 面的顶点下标越界")
        self.points = points.contiguous()
        self.indices = indices.contiguous()
        self.chunk_elements = int(chunk_elements)
        self.id = next(_IDS)
        #: 最近一次 :meth:`query_point` 实际用的后端（``"torch"`` / ``"metal"`` / ``"pypto"``）。
        self.last_backend: str | None = None
        self._precompute()
        _REGISTRY[self.id] = self

    # ------------------------------------------------------------------
    # 构造 / 元信息
    # ------------------------------------------------------------------

    @classmethod
    def from_trimesh(cls, mesh: Any, device: torch.device | str = "cpu", **kwargs) -> TorchMesh:
        """从 ``trimesh.Trimesh`` 构造。"""
        device = torch.device(device)
        vertices = torch.as_tensor(np.asarray(mesh.vertices, dtype=np.float32), device=device)
        faces = torch.as_tensor(np.asarray(mesh.faces, dtype=np.int64), device=device)
        return cls(vertices, faces, **kwargs)

    @staticmethod
    def from_id(mesh_id: int) -> TorchMesh:
        """按 ``id`` 取回网格；不是本进程 :class:`TorchMesh` 的 id（例如 Warp 网格 id）时报错。"""
        mesh = _REGISTRY.get(int(mesh_id))
        if mesh is None:
            raise KeyError(
                f"cannrobo.warp_ref.mesh: 网格 id {int(mesh_id)} 不是本进程的 TorchMesh"
                "（可能是 wp.Mesh 的 id，或网格已被释放）"
            )
        return mesh

    @property
    def device(self) -> torch.device:
        return self.points.device

    @property
    def num_faces(self) -> int:
        return int(self.indices.shape[0])

    def to(self, device: torch.device | str) -> TorchMesh:
        """搬到另一设备，返回**新的**网格（新 id）；同设备时返回自身。"""
        device = torch.device(device)
        if device == self.points.device:
            return self
        return TorchMesh(self.points.to(device), self.indices.to(device), self.chunk_elements)

    def bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        """顶点的轴对齐包围盒 ``(min_xyz, max_xyz)``。"""
        return self.points.amin(0), self.points.amax(0)

    def _precompute(self) -> None:
        a = self.points[self.indices[:, 0]]
        b = self.points[self.indices[:, 1]]
        c = self.points[self.indices[:, 2]]
        self._a, self._b, self._c = a, b, c
        e0 = b - a
        e1 = c - a
        e2 = c - b
        normal = torch.cross(e0, e1, dim=-1)
        self._normal = normal
        ratio = torch.linalg.vector_norm(normal, dim=-1) / (
            (e0 * e0).sum(-1) + (e1 * e1).sum(-1) + (e2 * e2).sum(-1)
        )
        # 0/0 -> nan，也按细长处理（与 Warp 的 ``< 1e-6`` 分支一致：nan 不会 continue，但
        # 退化三角形 Ericson 分支里 denom 为 inf，Warp 也得不到有效结果；这里直接剔除）。
        # 建网格时的 ``nonzero``/``item`` 同步只发生一次。
        valid = ratio >= SLIVER_EPS
        self._valid_faces = valid.nonzero(as_tuple=True)[0]
        # 射线测试不跳过细长三角形（与 Warp 一致）：三轴各建一张投影 AABB 的 2D 均匀网格
        self._ray = self._build_ray_grids(a, b, c)
        va, vb, vc = a[valid], b[valid], c[valid]
        self._va, self._vb, self._vc = va, vb, vc
        ab = vb - va
        ac = vc - va
        # 最近点查询用的逐分量三角形标量，15 个 (Tv + 1,)；末尾一项是候选表的哨兵（全零）
        pad = torch.zeros(1, dtype=a.dtype, device=a.device)
        parts = (*va.unbind(-1), *vb.unbind(-1), *vc.unbind(-1), *ab.unbind(-1), *ac.unbind(-1))
        self._tri = torch.stack([torch.cat((t, pad)) for t in parts]).contiguous()  # (15, Tv+1)
        self._vabc = torch.stack((va, vb, vc), 1).contiguous()  # (Tv, 3, 3)
        self._num_valid = int(va.shape[0])
        self._cells = self._build_cell_grid(va, vb, vc)
        # 二级细筛用的有效三角形 AABB 中心/半长 (3, Tv + 1)，哨兵列为 inf（上下界都是 inf，自动排除）
        lo_t = torch.minimum(torch.minimum(va, vb), vc)
        hi_t = torch.maximum(torch.maximum(va, vb), vc)
        inf3 = torch.full((1, 3), float("inf"), dtype=a.dtype, device=a.device)
        self._box = torch.cat(
            (torch.cat((0.5 * (lo_t + hi_t), inf3)), torch.cat((0.5 * (hi_t - lo_t), inf3))), 1
        ).T.contiguous()  # (6, Tv+1)：中心 xyz、半长 xyz

    def _build_cell_grid(self, va, vb, vc) -> tuple:
        """为最近点查询建 3D 均匀网格的候选表（建网格时一次性计算，含主机同步）。

        网格覆盖"有效三角形包围盒外扩半条对角线"的区域，每轴 ``G`` 格。每个格子 ``c`` 记录
        **对格内任意点都足以求出精确最近三角形**的候选列表：

        - 上界 ``u_c = min_v maxdist(c, v)``（格内任意点到最近顶点的距离不超过它，也就是真实最近
          距离的上界）；
        - 候选 ``L_c = { t : mindist(c, AABB_t) ≤ u_c·(1 + 1e-5) + 1e-12 }``——不在 ``L_c`` 里的三角形
          到格内任意点的距离都严格大于 ``u_c``，既不会成为最近也不会并列。

        列表按三角形序号升序存成 CSR（``offsets(G³+1,)``、``data(total,)`` int32）。总条目数超过
        :data:`_CELL_TABLE_MAX` 时把 ``G`` 减半重建（最少 :data:`_CELL_GRID_MIN`）。球心附近这类
        "到所有三角形几乎等距"的格子列表会接近全部三角形，那是精确算法的固有代价。

        Returns:
            ``(lo(3,), inv_cell(3,), g, offsets, data, counts(G³,), mesh_lo(3,), mesh_hi(3,))``：
            最后两项是有效三角形的包围盒。
        """
        dev = va.device
        n_t = va.shape[0]
        if n_t == 0:
            z = torch.zeros(3, dtype=va.dtype, device=dev)
            return (
                z,
                z,
                1,
                torch.zeros(2, dtype=torch.int64, device=dev),
                torch.zeros(0, dtype=torch.int32, device=dev),
                torch.zeros(1, dtype=torch.int64, device=dev),
            )
        lo_t = torch.minimum(torch.minimum(va, vb), vc)
        hi_t = torch.maximum(torch.maximum(va, vb), vc)
        box_c = 0.5 * (lo_t + hi_t)
        box_h = 0.5 * (hi_t - lo_t)
        verts = self.points[torch.unique(self.indices[self._valid_faces].reshape(-1))]
        mesh_lo = lo_t.amin(0)
        mesh_hi = hi_t.amax(0)
        margin = 0.5 * torch.linalg.vector_norm(mesh_hi - mesh_lo)
        lo = mesh_lo - margin
        hi = mesh_hi + margin
        # 起始格数按有效面数开立方（见 _CELL_CELLS_PER_FACE），再夹到 [MIN, MAX]
        g = round((max(n_t, 1) * _CELL_CELLS_PER_FACE) ** (1.0 / 3.0))
        g = max(_CELL_GRID_MIN, min(_CELL_GRID_MAX, g))
        while True:
            h = (hi - lo) / g
            ijk = torch.stack(
                torch.meshgrid(*(torch.arange(g, device=dev),) * 3, indexing="ij"), -1
            ).reshape(-1, 3)
            center = lo + (ijk.to(va.dtype) + 0.5) * h  # (G³, 3)
            half = 0.5 * h
            n_c = center.shape[0]
            counts = torch.zeros(n_c, dtype=torch.int64, device=dev)
            step = max(1, self.chunk_elements // max(n_t, verts.shape[0]))
            masks = []
            for s0 in range(0, n_c, step):
                cc = center[s0 : s0 + step]
                # u_c：格到每个顶点的最远距离的最小值
                u_sq = None
                for i in range(3):
                    d = (verts[None, :, i] - cc[:, i, None]).abs() + half[i]
                    u_sq = d * d if u_sq is None else u_sq + d * d
                u_sq = u_sq.amin(1) * (1.0 + _PRUNE_REL) + _PRUNE_ABS
                # mindist(c, AABB_t)²
                d_sq = None
                for i in range(3):
                    d = (
                        (box_c[None, :, i] - cc[:, i, None]).abs() - (box_h[None, :, i] + half[i])
                    ).clamp_min(0.0)
                    d_sq = d * d if d_sq is None else d_sq + d * d
                m = d_sq <= u_sq[:, None]
                counts[s0 : s0 + step] = m.sum(1)
                masks.append(m)
            total = int(counts.sum().item())
            if total <= _CELL_TABLE_MAX or g <= _CELL_GRID_MIN:
                break
            g = max(_CELL_GRID_MIN, g // 2)
        data = torch.cat([m.nonzero(as_tuple=True)[1] for m in masks]).to(torch.int32)
        offsets = torch.zeros(n_c + 1, dtype=torch.int64, device=dev)
        offsets[1:] = torch.cumsum(counts, 0)
        return lo, 1.0 / h, g, offsets, data, counts, mesh_lo, mesh_hi

    def _build_ray_grids(self, a, b, c) -> tuple:
        """为三轴射线各建投影平面上的 2D 均匀网格，并打包成三轴共用的固定形状表（建网格时一次性计算）。

        轴 ``kz`` 的射线方向 ``+e_kz``，投影平面为 ``(kx, ky) = ((kz+1)%3, (kz+2)%3)``。每个格子记录
        投影 AABB（外扩 ``1e-5·包围盒对角线``）与之相交的全部三角形序号（升序），补齐到三轴统一的
        容量 ``C``（最多的格子的三角形数），空位填哨兵 ``T``——哨兵对应一个全零"三角形"，Woop 测试
        里 ``det = 0`` 必定 miss。查询时每个点只取所在格子的 ``C`` 个候选，三轴合并成一批
        ``(3, Pc, C)`` 张量一次算完：形状固定、没有主机同步；射线命中的三角形的投影 AABB 一定含有
        该点，所以不漏。格数 ``G = min(ceil(sqrt(T)), 64)``；``C`` 通常只有 ``T`` 的几十分之一。

        Returns:
            ``(origin(3,1,2), inv_cell(3,1,2), g, table(3*G*G, C), comp(9, 3, T+1), lo(3, 3, T+1),
            hi(3, 3, T+1), perm(3, 3))``：``comp[q, kz]`` 是轴 ``kz`` 下按 ``(kx, ky, kz)`` 重排的
            顶点分量（``q`` = a 的 3 个分量、b 的 3 个、c 的 3 个），``lo/hi[kz]`` 同样重排，
            ``perm[kz] = (kx, ky, kz)``。
        """
        dev = a.device
        n_t = a.shape[0]
        lo_all = torch.minimum(torch.minimum(a, b), c)
        hi_all = torch.maximum(torch.maximum(a, b), c)
        if n_t:
            eps = 1.0e-5 * torch.linalg.vector_norm(self.points.amax(0) - self.points.amin(0))
        else:
            eps = torch.zeros((), dtype=a.dtype, device=dev)
        lo_all = lo_all - eps
        hi_all = hi_all + eps
        g = max(1, min(_RAY_GRID_MAX, int(np.ceil(np.sqrt(max(n_t, 1))))))
        perm = torch.tensor([[(k + 1) % 3, (k + 2) % 3, k] for k in range(3)], device=dev)
        origins, inv_cells, tables = [], [], []
        for kz in range(3):
            kx, ky = (kz + 1) % 3, (kz + 2) % 3
            if n_t:
                origin = lo_all.amin(0)[[kx, ky]]
                extent = (hi_all.amax(0) - lo_all.amin(0))[[kx, ky]].clamp_min(1.0e-12)
            else:
                origin = torch.zeros(2, dtype=a.dtype, device=dev)
                extent = torch.ones(2, dtype=a.dtype, device=dev)
            inv_cell = g / extent
            # 每个三角形覆盖的格子范围（含边界）
            lo2 = lo_all[:, [kx, ky]]
            hi2 = hi_all[:, [kx, ky]]
            i0 = ((lo2 - origin) * inv_cell).floor().clamp(0, g - 1).to(torch.int64)
            i1 = ((hi2 - origin) * inv_cell).floor().clamp(0, g - 1).to(torch.int64)
            span = i1 - i0 + 1  # (T, 2)
            per_tri = span[:, 0] * span[:, 1]
            total = int(per_tri.sum().item()) if n_t else 0
            if total:
                tri = torch.repeat_interleave(torch.arange(n_t, device=dev), per_tri)
                first = torch.cumsum(per_tri, 0) - per_tri
                local = torch.arange(total, device=dev) - torch.repeat_interleave(first, per_tri)
                nx = span[tri, 0]
                cell = (i0[tri, 1] + local // nx) * g + (i0[tri, 0] + local % nx)
                order = torch.argsort(cell * n_t + tri)
                cell = cell[order]
                tri = tri[order]
                per_cell = torch.bincount(cell, minlength=g * g)
                cap = int(per_cell.amax().item())
                cell_first = torch.cumsum(per_cell, 0) - per_cell
                pos = torch.arange(total, device=dev) - cell_first[cell]
                table = torch.full((g * g, cap), n_t, dtype=torch.int64, device=dev)
                table[cell, pos] = tri
            else:
                table = torch.full((g * g, 1), n_t, dtype=torch.int64, device=dev)
            origins.append(origin)
            inv_cells.append(inv_cell)
            tables.append(table)
        cap = max(t.shape[1] for t in tables)
        table = torch.stack(
            [
                torch.cat(
                    (t, torch.full((g * g, cap - t.shape[1]), n_t, dtype=torch.int64, device=dev)),
                    1,
                )
                for t in tables
            ]
        ).view(3 * g * g, cap)
        pad = torch.zeros(1, 3, dtype=a.dtype, device=dev)
        inf = torch.full((1, 3), float("inf"), dtype=a.dtype, device=dev)
        verts = torch.cat(
            (torch.cat((a, pad)), torch.cat((b, pad)), torch.cat((c, pad))), 1
        )  # (T+1, 9)
        comp = torch.stack(
            [verts.view(-1, 3, 3)[:, :, perm[kz]] for kz in range(3)], 1
        )  # (T+1, 3, 3, 3)
        comp = comp.permute(2, 3, 1, 0).reshape(9, 3, n_t + 1).contiguous()
        lo_t = torch.stack([torch.cat((lo_all, inf))[:, perm[kz]] for kz in range(3)], 0)
        hi_t = torch.stack([torch.cat((hi_all, -inf))[:, perm[kz]] for kz in range(3)], 0)
        return (
            torch.stack(origins).view(3, 1, 2),
            torch.stack(inv_cells).view(3, 1, 2),
            g,
            table,
            comp,
            lo_t.permute(0, 2, 1).contiguous(),  # (3, 3, T+1)
            hi_t.permute(0, 2, 1).contiguous(),
            perm,
        )

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def _check_points(self, points: torch.Tensor) -> torch.Tensor:
        if points.device != self.points.device:
            raise ValueError(
                f"cannrobo.warp_ref.mesh: 查询点在 {points.device}，网格在 {self.points.device}"
            )
        return points.detach().to(torch.float32).reshape(-1, 3)

    def _lower_bounds(self, p: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        """``(Pc, K)``：点到候选表里每个三角形 AABB 的距离平方（真实距离平方的下界）；哨兵列为 inf。"""
        box = self._box[:, table]  # (6, Pc, K)，一次 gather
        d_lo = None
        for i in range(3):
            lo = ((p[:, i, None] - box[i]).abs() - box[3 + i]).clamp_min(0.0)
            d_lo = lo * lo if d_lo is None else d_lo + lo * lo
        return d_lo

    def _closest_fixed_k(self, p: torch.Tensor, idx: torch.Tensor | None):
        """对 ``(Pc, 3)`` 点各按定长候选表 ``idx`` ``(Pc, K)`` 做精确最近点；``idx`` 为 None 时对全部
        有效三角形稠密计算。

        候选表按三角形序号升序、不足补哨兵 ``Tv``（哨兵的距离置 ``inf``），``argmin`` 并列取序号
        最小——与遍历全部三角形的结果相同。

        Returns:
            ``(best, best_sq, u, v, closest)``：``best`` 是有效三角形的局部序号 ``(Pc,)``。
        """
        n_t = self._num_valid
        if idx is None:
            tri = self._tri[:, :n_t].unbind(0)
        else:
            tri = self._tri[:, idx].unbind(0)  # 一次 gather -> 15 个 (Pc, K)
        uu, vv, ww, dsq = _closest_point_to_triangle(tri, p)
        if idx is None:
            j = dsq.argmin(1, keepdim=True)
            best = j.squeeze(1)
        else:
            dsq = torch.where(idx == n_t, torch.full_like(dsq, float("inf")), dsq)
            j = dsq.argmin(1, keepdim=True)
            best = idx.gather(1, j).squeeze(1)
        best_sq = dsq.gather(1, j).squeeze(1)
        bu = uu.gather(1, j)
        bv = vv.gather(1, j)
        bw = ww.gather(1, j)
        # 与 Warp 同样的运算顺序：u·a + v·b + w·c
        abc = self._vabc[best]  # (Pc, 3, 3)
        ck = bu * abc[:, 0] + bv * abc[:, 1] + bw * abc[:, 2]
        return best, best_sq, bu.squeeze(1), bv.squeeze(1), ck

    @staticmethod
    def _tiers(sorted_counts: list[int], n_t: int) -> list[tuple[int, int, int]]:
        """按升序候选数把点分档：返回 ``(起, 止, K)``，候选数为 0 的点不在任何档里。

        档的 ``K`` 从 :data:`_TIER_MIN` 起倍增到 ``n_t``；相邻两档若把低档并入高档多算的
        点—三角形对不超过 ``_TIER_MERGE`` 个，就合并（省一轮算子派发比省那点计算更值）。
        """
        n = len(sorted_counts)
        pos = bisect.bisect_right(sorted_counts, 0)
        tiers: list[tuple[int, int, int]] = []
        k = _TIER_MIN
        while pos < n:
            k = min(k, n_t)
            hi = bisect.bisect_right(sorted_counts, k, pos)
            if hi > pos:
                tiers.append((pos, hi, k))
                pos = hi
            k *= 2
        merged: list[tuple[int, int, int]] = []
        for lo, hi, k in tiers:
            if merged and (merged[-1][1] - merged[-1][0]) * (k - merged[-1][2]) <= _TIER_MERGE:
                merged[-1] = (merged[-1][0], hi, k)
            else:
                merged.append((lo, hi, k))
        return merged

    def _query_closest(self, points: torch.Tensor, max_sq: torch.Tensor):
        """最近点部分：返回 ``(found, face, u, v, closest, dist, active)``，不含符号。

        ``active`` 是可能有结果的点的下标（到网格包围盒的距离小于 ``max_distance``），
        None 表示全部点都可能有结果。

        每个点先落到 3D 均匀网格的格子（见 :meth:`_build_cell_grid`），候选数就是该格列表的长度，
        只有 ``O(N)`` 个小算子、没有 ``(N, T)`` 的稠密遍历；网格之外的点若到网格盒的距离已不小于
        ``max_distance`` 则直接判无结果，否则按全部三角形算。把每点候选数一次性取回主机
        （**每次查询唯一的一次同步**），按候选数分档（见 :meth:`_tiers`；候选数为 0 的点跳过），
        每档从 CSR 取出固定 ``K`` 列的候选表做精确 Ericson 最近点（见 :meth:`_closest_fixed_k`），
        按整数下标写回；候选对多的档先只算每点 AABB 下界最近的 :data:`_PROGRESSIVE_FIRST` 个候选，
        用下一个候选的下界判定精确性，只有判定失败的点（第二次同步取回个数）再算全部候选；
        每档内部按 ``chunk_elements`` 分块，没有 ``nonzero``/布尔索引。
        mps 上一次 ``(1e4, 320)`` 的逐元素算子约 1 ms 而精确最近点要 130 多次，所以不做稠密计算。
        ``dist² < max_dist²`` 才算找到。
        """
        n = points.shape[0]
        dev = points.device
        n_t = self._num_valid
        buf_best = torch.zeros(n, dtype=torch.int64, device=dev)
        buf_sq = torch.full((n,), float("inf"), dtype=points.dtype, device=dev)
        buf_u = torch.zeros(n, dtype=points.dtype, device=dev)
        buf_v = torch.zeros_like(buf_u)
        buf_ck = points.clone()
        bufs = (buf_best, buf_sq, buf_u, buf_v, buf_ck)
        if n == 0 or n_t == 0:
            return self._finish_closest(points, max_sq, bufs) + (None,)
        lo, inv_cell, g, offsets, data, cell_counts, mesh_lo, mesh_hi = self._cells
        rel = (points - lo) * inv_cell
        ijk = rel.floor()
        inside = ((ijk >= 0) & (ijk < g)).all(1)
        ijk = ijk.clamp(0, g - 1).to(torch.int64)
        cell = (ijk[:, 0] * g + ijk[:, 1]) * g + ijk[:, 2]
        # 到有效三角形包围盒的距离 ≥ max_distance 的点不可能有结果；网格外的其余点按全部三角形算
        d_box = (mesh_lo - points).clamp_min(0.0) + (points - mesh_hi).clamp_min(0.0)
        far = (d_box * d_box).sum(1) >= max_sq
        count = torch.where(far, 0, torch.where(inside, cell_counts[cell], n_t))
        order = torch.argsort(count)
        sorted_counts = count[order].tolist()  # 主机同步
        n_zero = bisect.bisect_right(sorted_counts, 0)
        active = order[n_zero:] if n_zero else None
        for t0, t1, k in self._tiers(sorted_counts, n_t):
            step = max(1, self.chunk_elements // k)
            for s in range(t0, t1, step):
                e = min(t1, s + step)
                idx = order[s:e]
                p = points[idx]
                if k >= n_t:
                    self._store_closest(idx, self._closest_fixed_k(p, None), bufs)
                    continue
                ar = torch.arange(k, device=dev).view(1, k)
                first = offsets[cell[idx]].view(-1, 1)
                on = ar < count[idx].view(-1, 1)
                pos = torch.where(on, first + ar, torch.zeros_like(first))
                table = torch.where(on, data[pos].to(torch.int64), torch.full_like(pos, n_t))
                k1 = _PROGRESSIVE_FIRST
                if k <= k1 or (e - s) * k < _PROGRESSIVE_MIN_PAIRS:
                    self._store_closest(idx, self._closest_fixed_k(p, table), bufs)
                    continue
                # 渐进求解：先算 AABB 下界最近的 k1 个候选，用第 k1+1 个候选的下界判定是否已精确
                d_lo, perm = self._lower_bounds(p, table).sort(1)
                near = table.gather(1, perm[:, :k1])
                result = self._closest_fixed_k(p, near)
                self._store_closest(idx, result, bufs)
                exact = d_lo[:, k1] > result[1] * (1.0 + _PRUNE_REL) + _PRUNE_ABS
                retry = torch.argsort(exact.to(torch.int8))  # 判定失败的点排在前面
                n_retry = int((~exact).sum().item())  # 第二次主机同步
                if n_retry:
                    sub = retry[:n_retry]
                    self._store_closest(idx[sub], self._closest_fixed_k(p[sub], table[sub]), bufs)
        return self._finish_closest(points, max_sq, bufs) + (active,)

    @staticmethod
    def _store_closest(idx, result, bufs) -> None:
        """把一档的 ``(best, best_sq, u, v, closest)`` 按整数下标写进缓冲。"""
        for buf, val in zip(bufs, result):
            buf[idx] = val

    def _finish_closest(self, points, max_sq, bufs):
        """由缓冲整理出 ``(found, face, u, v, closest, dist)``：``dist² < max_dist²`` 才算找到。"""
        buf_best, buf_sq, buf_u, buf_v, buf_ck = bufs
        ok = buf_sq < max_sq
        zero = torch.zeros_like(buf_u)
        no_face = torch.full_like(buf_best, -1)
        face = torch.where(ok, self._valid_faces[buf_best], no_face) if self._num_valid else no_face
        u = torch.where(ok, buf_u, zero)
        v = torch.where(ok, buf_v, zero)
        closest = torch.where(ok[:, None], buf_ck, points)
        dist = torch.where(ok, torch.sqrt(buf_sq), torch.full_like(buf_sq, float("inf")))
        return ok, face, u, v, closest, dist

    def query_inside(self, points: torch.Tensor) -> torch.Tensor:
        """Warp ``mesh_query_inside_ray_tracing``：三轴射线最近命中朝向的多数投票。

        三轴各用建网格时的 2D 均匀网格取每个点所在格子的 ``C`` 个候选三角形（见
        :meth:`_build_ray_grids`），三轴合并成 ``(3, Pc, C)`` 一批做 Woop 测试，``argmin`` 取最近命中
        （并列取序号最小的三角形）；形状固定、没有主机同步。

        Returns:
            ``(N,)`` fp32，内部 ``-1``、外部 ``+1``。
        """
        points = self._check_points(points)
        n = points.shape[0]
        dev = points.device
        if n == 0 or self._a.shape[0] == 0:
            return torch.ones(n, dtype=torch.float32, device=dev)
        origin, inv_cell, g, table, comp, lo_t, hi_t, perm = self._ray
        cap = table.shape[1]
        vote = torch.zeros(n, dtype=torch.int32, device=dev)
        inf = float("inf")
        axis_base = (torch.arange(3, device=dev) * (g * g)).view(3, 1)
        step = max(1, self.chunk_elements // (3 * cap))
        for s in range(0, n, step):
            e = min(n, s + step)
            m = e - s
            # (3, Pc, 3)：每轴按 (kx, ky, kz) 重排的点坐标
            pp = points[s:e][:, perm].permute(1, 0, 2)
            cell2 = ((pp[:, :, :2] - origin) * inv_cell).floor().clamp(0, g - 1).to(torch.int64)
            cell = cell2[:, :, 1] * g + cell2[:, :, 0] + axis_base  # (3, Pc)
            idx = table[cell.reshape(-1)].view(3, m, cap)
            flat = idx.view(3, -1)
            px = pp[:, :, 0, None]
            py = pp[:, :, 1, None]
            pz = pp[:, :, 2, None]

            def pick(src: torch.Tensor, flat=flat, m=m) -> torch.Tensor:
                return src.gather(1, flat).view(3, m, cap)

            # 掩码：射线 +e_kz 只可能命中投影 AABB 含 (p_kx, p_ky) 且上界不低于 p_kz 的三角形
            cand = (
                (px >= pick(lo_t[:, 0]))
                & (px <= pick(hi_t[:, 0]))
                & (py >= pick(lo_t[:, 1]))
                & (py <= pick(hi_t[:, 1]))
                & (pz <= pick(hi_t[:, 2]))
            )
            # 射线方向 e_kz：Woop 变换里 Sx = Sy = 0、Sz = 1
            a_x = pick(comp[0]) - px
            a_y = pick(comp[1]) - py
            b_x = pick(comp[3]) - px
            b_y = pick(comp[4]) - py
            c_x = pick(comp[6]) - px
            c_y = pick(comp[7]) - py
            uu = c_x * b_y - c_y * b_x
            vv = a_x * c_y - a_y * c_x
            ww = b_x * a_y - b_y * a_x
            det = uu + vv + ww
            neg = (uu < 0.0) | (vv < 0.0) | (ww < 0.0)
            pos = (uu > 0.0) | (vv > 0.0) | (ww > 0.0)
            miss = (neg & pos) | (det == 0.0) | ~cand
            a_z = pick(comp[2]) - pz
            b_z = pick(comp[5]) - pz
            c_z = pick(comp[8]) - pz
            t = (uu * a_z + vv * b_z + ww * c_z) / det
            miss = miss | (t < 0.0)
            t = torch.where(miss, torch.full_like(t, inf), t)
            j = t.argmin(2, keepdim=True)
            hit = torch.isfinite(t.gather(2, j).squeeze(2))
            back = det.gather(2, j).squeeze(2) < 0.0
            vote[s:e] = (hit & back).to(torch.int32).sum(0)
        return torch.where(vote >= 2, -torch.ones(n, device=dev), torch.ones(n, device=dev))

    def query_point(
        self,
        points: torch.Tensor,
        max_distance: float | torch.Tensor,
        *,
        backend: str | None = None,
    ) -> MeshQueryPoint:
        """与 ``wp.mesh_query_point(id, point, max_distance)`` 同语义的批量查询。

        Args:
            points: ``(N, 3)``，与网格同设备。
            max_distance: 标量或 ``(N,)``；只接受严格小于它的最近点。
            backend: ``None`` 自动：点在 mps 上、Metal 可用且网格有有效三角形时走
                :mod:`cannrobo.metal.mesh` 的单 kernel（一次派发、零同步）；点在 npu 上、
                PyPTO-Pro 可用且网格有有效三角形时走 :mod:`cannrobo.pypto.mesh` 的单 kernel
                （一次启动、零同步）；否则走这里的 torch 版。``"torch"`` / ``"metal"`` /
                ``"pypto"`` 强制指定（后两者在不可用时直接报错，不回退）。实际用的后端记在
                :attr:`last_backend`。
        """
        points = self._check_points(points)
        if backend is None:
            use_metal = points.device.type == "mps" and self._num_valid > 0 and metal_available()
            use_pypto = not use_metal and self._num_valid > 0 and _pypto_dispatch(points)
        elif backend in ("torch", "metal", "pypto"):
            use_metal = backend == "metal"
            use_pypto = backend == "pypto"
        else:
            raise ValueError(f"cannrobo.warp_ref.mesh: 未知 backend {backend!r}")
        self.last_backend = "metal" if use_metal else ("pypto" if use_pypto else "torch")
        max_d = self._max_distance(points, max_distance)
        if use_metal:
            from cannrobo.metal import mesh as metal_mesh

            return metal_mesh.query_point(self, points, max_d)
        if use_pypto:
            from cannrobo.pypto import mesh as pypto_mesh

            return pypto_mesh.query_point(self, points, max_d)
        return self._query_point_torch(points, max_d)

    @staticmethod
    def _max_distance(points: torch.Tensor, max_distance: float | torch.Tensor) -> torch.Tensor:
        """把 ``max_distance`` 整理成与点同设备的 ``(N,)`` fp32。"""
        n = points.shape[0]
        if torch.is_tensor(max_distance):
            max_d = max_distance.detach().to(points.device, torch.float32).reshape(-1)
            if max_d.numel() == 1:
                max_d = max_d.expand(n)
            elif max_d.numel() != n:
                raise ValueError("max_distance 必须是标量或与点数相同")
        else:
            max_d = torch.full((n,), float(max_distance), dtype=torch.float32, device=points.device)
        return max_d

    def _query_point_torch(self, points: torch.Tensor, max_d: torch.Tensor) -> MeshQueryPoint:
        """torch 版查询（任意设备）：最近点见 :meth:`_query_closest`，符号见 :meth:`query_inside`。"""
        n = points.shape[0]
        found, face, u, v, closest, dist, active = self._query_closest(points, max_d * max_d)
        if active is None:
            sign = self.query_inside(points)
        else:
            # 只对可能有结果的点做射线投票（见 MeshQueryPoint 的说明），其余固定 +1
            sign = torch.ones(n, dtype=torch.float32, device=points.device)
            if active.numel():
                sign[active] = self.query_inside(points[active])
        return MeshQueryPoint(found, sign, face, u, v, closest, dist)

    def eval_position(self, face: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``wp.mesh_eval_position``：``u·p + v·q + (1-u-v)·r``。"""
        w = 1.0 - u - v
        return self._a[face] * u[:, None] + self._b[face] * v[:, None] + self._c[face] * w[:, None]


# ----------------------------------------------------------------------
# 上游 kernel 的等价函数
# ----------------------------------------------------------------------


def mesh_sdf_with_grad(
    mesh: TorchMesh, local_pt: torch.Tensor, half_diag: torch.Tensor, query_distance: torch.Tensor
) -> torch.Tensor:
    """``data_mesh.compute_local_sdf_with_grad``（MeshData 重载）：返回 ``(M, 4)``。

    ``max_distance = max(half_diag, query_distance)``（``half_diag`` 是网格包围盒对角线的一半，
    ``query_distance`` 是 ``radius + eta``）；无结果时 ``(max_distance, 0, 0, 0)``；有结果时
    ``sdf = dist · sign``，梯度 ``-(cl - pt)/dist``（``dist <= 1e-6`` 时为 0）。
    """
    pts = local_pt.reshape(-1, 3)
    max_d = torch.maximum(
        torch.as_tensor(half_diag, device=pts.device, dtype=pts.dtype), query_distance.reshape(-1)
    )
    max_d = max_d.expand(pts.shape[0]) if max_d.numel() == 1 else max_d
    q = mesh.query_point(pts, max_d)
    delta = q.closest - pts
    dist = torch.sqrt((delta * delta).sum(-1))
    safe = torch.where(dist > SDF_EPS, dist, torch.ones_like(dist))
    grad = torch.where((dist > SDF_EPS)[:, None], -delta / safe[:, None], torch.zeros_like(delta))
    sdf = torch.where(q.result, dist * q.sign, max_d)
    grad = torch.where(q.result[:, None], grad, torch.zeros_like(grad))
    return torch.cat((sdf[:, None], grad), dim=-1).reshape(local_pt.shape[:-1] + (4,))


class TorchMeshQuery:
    """``sphere_fit.wp_mesh_query.WarpMeshQuery`` 的 torch 版，公开方法与返回约定一致。

    Args:
        mesh: ``trimesh.Trimesh``。
        device: 查询点所在设备（上游要求 cuda，这里任意）。
    """

    def __init__(self, mesh: Any, device: torch.device | str):
        self.device = torch.device(device)
        self._mesh = TorchMesh.from_trimesh(mesh, self.device)
        box_dims = np.asarray(mesh.bounds[1]) - np.asarray(mesh.bounds[0])
        self._max_distance = float(np.linalg.norm(box_dims)) + 0.01

    @property
    def mesh(self) -> TorchMesh:
        return self._mesh

    def _query(self, points: torch.Tensor) -> tuple[torch.Tensor, MeshQueryPoint]:
        pts = points.detach().contiguous().to(torch.float32)
        return pts, self._mesh.query_point(pts, self._max_distance)

    def query_outside_mask(self, points: torch.Tensor) -> torch.Tensor:
        """``_query_outside_kernel``：有结果且 ``sign < 0`` 才算内部，其余为 True（外部）。"""
        _, q = self._query(points)
        return ~(q.result & (q.sign < 0.0))

    def query_sdf(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``_sdf_forward_kernel``：``(sdf, grad)``，梯度 ``(pt - cl)/dist · sign``。"""
        pts, q = self._query(points)
        delta = pts - q.closest
        dist = torch.sqrt((delta * delta).sum(-1))
        far = dist > QUERY_GRAD_EPS
        safe = torch.where(far, dist, torch.ones_like(dist))
        grad = torch.where(
            far[:, None], delta / safe[:, None] * q.sign[:, None], torch.zeros_like(delta)
        )
        sdf = torch.where(q.result, dist * q.sign, torch.full_like(dist, self._max_distance))
        grad = torch.where(q.result[:, None], grad, torch.zeros_like(grad))
        return sdf, grad

    def query_closest_point(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``_closest_point_kernel``：``(closest, sdf)``，无结果时最近点取查询点本身。"""
        pts, q = self._query(points)
        delta = pts - q.closest
        dist = torch.sqrt((delta * delta).sum(-1))
        sdf = torch.where(q.result, dist * q.sign, torch.full_like(dist, self._max_distance))
        return q.closest.clone(), sdf


# ----------------------------------------------------------------------
# MeshData 钩子
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class TorchMeshCache:
    """``data_mesh.WarpMeshCache`` 的 torch 版：字段同名，``mesh`` 是 :class:`TorchMesh`。"""

    name: str
    mesh_id: int
    vertices: torch.Tensor
    faces: torch.Tensor
    mesh: TorchMesh

    def get_bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mesh.bounds()


def _warp_supports(device: Any) -> bool:
    return torch.device(device).type in ("cpu", "cuda")


def _original(fn: Any, name: str):
    original = getattr(fn, "_cannrobo_original", None)
    if original is None:
        raise RuntimeError(
            f"cannrobo.warp_ref.mesh: {name} 没记录上游原函数（_cannrobo_original），"
            "cpu/cuda 设备上无法回退到 Warp 路径"
        )
    return original


def mesh_data_post_init(self) -> None:
    """``MeshData.__post_init__`` 的替代：非 Warp 设备上不再调 ``wp.device_from_torch``。"""
    if _warp_supports(self.device_cfg.device):
        return _original(mesh_data_post_init, "MeshData.__post_init__")(self)
    # 用 int32 的全 1 构造：昇腾的 aclnn 算子不收 DT_UINT32，``ones_like(dtype=uint32)``
    # 直接抛，之后上游的 ``obstacle_layers[i].fill_(1)`` 同样抛，所以昇腾上就留在 int32
    # 位型（消费端都 ``view(torch.int32)`` 后按位读）；其它设备保持上游的 uint32 dtype。
    layers = torch.ones_like(self.enable, dtype=torch.int32)
    if layers.device.type != "npu":
        layers = layers.view(torch.uint32)
    self.obstacle_layers = layers


def load_mesh_to_torch(self, mesh: Any) -> Any:
    """``MeshData._load_mesh_to_warp`` 的替代：非 Warp 设备上建 :class:`TorchMesh`。"""
    if _warp_supports(self.device_cfg.device):
        return _original(load_mesh_to_torch, "MeshData._load_mesh_to_warp")(self, mesh)
    verts, faces = mesh.get_mesh_data()
    device = self.device_cfg.device
    vertices = torch.as_tensor(np.asarray(verts, dtype=np.float32), device=device)
    indices = torch.as_tensor(np.asarray(faces, dtype=np.int64).reshape(-1, 3), device=device)
    torch_mesh = TorchMesh(vertices, indices)
    return TorchMeshCache(mesh.name, torch_mesh.id, vertices, indices, torch_mesh)


__all__ = [
    "MeshQueryPoint",
    "TorchMesh",
    "TorchMeshCache",
    "TorchMeshQuery",
    "load_mesh_to_torch",
    "mesh_data_post_init",
    "mesh_sdf_with_grad",
]
