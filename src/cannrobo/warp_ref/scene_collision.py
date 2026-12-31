# SPDX-License-Identifier: Apache-2.0
"""场景碰撞 tile kernel（``geom/collision/wp_autograd.py``）的纯 torch 替代。

上游 ``SphereObstacleCollision`` / ``SweptSphereObstacleCollision`` 对每种障碍物存储
（``CuboidData``/``CapsuleData``/``CylinderData``/``MeshData``/``VoxelData``）各启动一次
``wp.launch_tiled``（``wp_collision_kernel.py`` / ``wp_sweep_collision_kernel.py``，
``enable_backward=False``），把代价和解析梯度累加进 ``CollisionBuffer``；反向只把梯度缓冲乘
cotangent。这里按 ``(状态, 球, 障碍槽)`` 整体向量化地翻译前向，反向与上游相同。

逐球逻辑（``wp_collision_common.py`` + 各 ``data_*.py`` 的 SDF）：

- 球心经 ``inv_pose``（世界到障碍局部系）变换后求局部 SDF 及梯度；
  ``penetration = radius + eta - sdf``，>0 时按 ``apply_collision_activation``
  （``eta`` 内二次、外线性）得代价与梯度比例，梯度用 ``inv_pose`` 的共轭旋转回世界系；
- 只统计 ``enable`` 且 ``obstacle_layers & sphere_collision_mask != 0`` 的障碍；半径 < 0
  的球不计；``env_idx`` 越界的状态输出 ``inf`` 代价、零梯度；
- 扫掠版在相邻两步的中点线段上最多再采 ``SWEEP_STEPS - 1 = 2`` 个点（步长由当前穿透深度
  保守给出），先用障碍世界 AABB 做下界剔除；可选速度度量（中心差分速度、曲率投影）；
- 第一种存储（``data_idx == 0``）覆盖写缓冲，之后的存储在代价 > 0 时累加；
  ``sum_distance`` 模式下代价按状态求和写进缓冲平铺后的前 ``batch * horizon`` 个元素，
  梯度仍逐球写。

解析 SDF 覆盖长方体、胶囊、圆柱；网格走 :mod:`cannrobo.warp_ref.mesh`：``MeshData.mesh_ids``
里必须是本进程 :class:`~cannrobo.warp_ref.mesh.TorchMesh` 的 id（由注入后的
``MeshData._load_mesh_to_warp`` 写入），每个启用的网格槽位对落在它上面的球心做一次批量查询，
SDF / 梯度 / ``max_distance = max(包围盒半对角线, radius + eta)`` 的约定照抄上游
``data_mesh.compute_local_sdf_with_grad``。``mesh_ids`` 不是 TorchMesh（Warp 网格 id）或体素存储里
**有启用的**障碍时直接抛 ``NotImplementedError``（空存储贡献为零，与上游一致）。
设备无关、fp32。

障碍存储的张量视图（:class:`_ObstacleSet`）按存储对象缓存（见 :func:`_obstacle_set`），每次碰撞
调用只做一次 Python 级的身份/版本检查，不重建、不做任何主机同步；前向里也没有 ``.item()`` /
``nonzero`` / 布尔索引，网格槽位按 ``env`` 相等的掩码写回。

分派：输入在 mps、:func:`cannrobo.metal.is_available` 且本次所有存储都能交给 Metal（解析几何体、
网格，或没有启用槽位的体素存储）时，前向走 :mod:`cannrobo.metal.scene_collision` 的自定义
kernel（每种存储一次派发），否则走这里的 torch 实现；两条路径写同一个 ``CollisionBuffer``，反向相同。
最近一次走的路径记在 :data:`LAST_PATH`，``USE_METAL = False`` 可强制 torch 路径（A/B 对照用）；
``USE_METAL_MESH = False``（或环境变量 ``CANNROBO_METAL_SCENE_MESH=0``）只让**有启用网格**的调用
回到 torch 路径，解析几何体照常走 Metal。Metal 路径出错直接抛出，不回退。

输入在 npu 上时同理走 :mod:`cannrobo.pypto.scene_collision` 的 PyPTO-Pro kernel
（:data:`LAST_PATH` 记 ``"pypto"``，``USE_PYPTO = False`` 或环境变量 ``CANNROBO_PYPTO=0``
可强制 torch 路径）。三角网格槽位也已并入：``cannrobo.pypto.scene_collision.USE_MESH = False``
（或环境变量 ``CANNROBO_PYPTO_SCENE_MESH=0``）只让**有启用网格**的调用回到 torch 路径，
解析几何体照常走 PyPTO；没有启用槽位的网格 / 体素存储按空存储处理。
PyPTO 路径出错同样直接抛出，不回退。
"""

from __future__ import annotations

import os
import weakref
from typing import Any, ClassVar

import torch

from cannrobo import metal, pypto
from cannrobo.metal import scene_collision as metal_scene_collision
from cannrobo.warp_ref.mesh import TorchMesh, mesh_sdf_with_grad
from cannrobo.warp_ref.quat import quat_inverse, quat_rotate

#: 与上游 ``_SDF_EPS`` 一致。
SDF_EPS = 1.0e-6
#: 上游 ``SWEEP_STEPS``。
SWEEP_STEPS = 3


# ---------------------------------------------------------------------------
# 障碍存储 -> 张量视图
# ---------------------------------------------------------------------------


def _layers_as_int32(layers: torch.Tensor) -> torch.Tensor:
    """把 uint32 位图按位**重解释**为 int32 视图（不拷贝）。

    只用于 ``(a & b) != 0`` 这种按位判断，int32 的按位与和 uint32 结果的零/非零完全一致；
    torch 的 uint32 位运算在各设备上支持不全。
    """
    return layers.view(torch.int32)


class _ObstacleSet:
    """一种障碍存储在计算时需要的张量视图（扁平化成 ``num_envs * max_n`` 个槽位）。

    所有字段都是上游存储张量的**视图**（``reshape``/dtype 重解释，不拷贝），上游就地更新
    （``update_pose`` 写 ``inv_pose``、``enable_obstacle`` 写 ``enable``、``count``）会直接反映到
    视图里；只有依赖 ``dims`` 的 ``half_diag`` 与依赖 ``mesh_ids``/``enable``/``count`` 的
    ``meshes`` / ``mesh_slots`` 是派生量，由 :meth:`fresh` 用张量 ``_version`` 检查。

网格分支的缓冲按后端各挂一对属性，由 :func:`cannrobo.mesh_pack.mesh_buffers` 按需填充：
    Metal 用 ``_metal_mesh`` / ``_metal_geometry``，PyPTO 用 ``_pypto_mesh`` / ``_pypto_geometry``
    （两边的分段数值相同，但各自 kernel 要的形式不同，所以缓冲不共用）。前者是几何缓冲加槽位表，
    随本对象重建而失效；后者是拼接后的几何缓冲，:func:`_obstacle_set` 重建本对象时把旧对象的
    **两对都**交过来，网格对象没变就复用，所以 ``enable`` 切换、``dims`` 变化只重建槽位表，
    网格增删才重新拼接。
    """

    #: 必须保持同一对象的上游字段（视图跟随就地写）。
    _IDENTITY_FIELDS: ClassVar[tuple[str, ...]] = (
        "enable",
        "count",
        "obstacle_layers",
        "inv_pose",
        "world_bounds",
    )
    #: 派生量（``half_diag``、``meshes``）依赖的上游字段：对象不变且 ``_version`` 不变才算新鲜。
    _VERSION_FIELDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "MeshData": ("dims", "mesh_ids", "enable", "count"),
    }

    def __init__(self, data: Any):
        self.kind = type(data).__name__
        self.max_n = int(data.max_n)
        self.num_envs = int(data.num_envs)
        self.enable = data.enable.reshape(-1)
        self.count = data.count.reshape(-1)
        self.layers = _layers_as_int32(data.obstacle_layers.reshape(-1))
        self.inv_pose = data.inv_pose.reshape(-1, 8)
        self.world_bounds = data.world_bounds.reshape(-1, 8)
        self.analytic = self.kind in ("CuboidData", "CapsuleData", "CylinderData")
        #: 启用槽位（平铺下标）-> TorchMesh。
        self.meshes: dict[int, TorchMesh] = {}
        #: ``count`` 内全部 id 可解析的槽位 -> TorchMesh（含未启用的；Metal 几何缓冲按它拼接）。
        self.mesh_slots: dict[int, TorchMesh] = {}
        self.half_diag: torch.Tensor | None = None
        self._metal_mesh: Any = None
        self._metal_geometry: Any = None
        self._pypto_mesh: Any = None
        self._pypto_geometry: Any = None
        if self.kind == "CuboidData":
            self.params = data.dims.reshape(self.num_envs * self.max_n, -1)
        elif self.kind in ("CapsuleData", "CylinderData"):
            self.params = data.params.reshape(self.num_envs * self.max_n, -1)
        elif self.kind == "MeshData":
            self.params = None
            self.meshes, self.mesh_slots = self._torch_meshes(data)
            if self.meshes:
                dims = data.dims.reshape(self.num_envs * self.max_n, -1)[:, :3]
                self.half_diag = 0.5 * torch.linalg.vector_norm(dims, dim=-1)
        else:
            self.params = None
            if self.count.sum().item() > 0:
                raise NotImplementedError(
                    f"cannrobo.warp_ref: {self.kind} 的 SDF 依赖 Warp 的体素查询，"
                    "没有 torch 实现；非 cpu/cuda 设备上只支持长方体、胶囊、圆柱、网格障碍"
                )
        # 缓存签名：身份字段记对象，派生字段再记 ``_version``；``reshape`` 若退化成拷贝
        # （上游张量不连续），则该字段也按版本检查。
        self._fields = list(self._IDENTITY_FIELDS)
        views = [self.enable, self.count, self.layers, self.inv_pose, self.world_bounds]
        if self.params is not None:
            self._fields.append("dims" if self.kind == "CuboidData" else "params")
            views.append(self.params)
        self._identity = [getattr(data, f) for f in self._fields]
        copied = [v.data_ptr() != t.data_ptr() for v, t in zip(views, self._identity)]
        self._versions = [
            (f, getattr(data, f), getattr(data, f)._version)
            for f in self._VERSION_FIELDS.get(self.kind, ())
            if getattr(data, f, None) is not None
        ]
        self._versions += [
            (f, t, t._version) for f, t, c in zip(self._fields, self._identity, copied) if c
        ]

    def fresh(self, data: Any) -> bool:
        """缓存是否仍对应 ``data`` 的当前内容（见类 docstring 的失效条件）。"""
        if type(data).__name__ != self.kind:
            return False
        for f, t in zip(self._fields, self._identity):
            if getattr(data, f, None) is not t:
                return False
        for f, t, ver in self._versions:
            cur = getattr(data, f, None)
            if cur is not t or cur._version != ver:
                return False
        return True

    def _torch_meshes(self, data: Any) -> tuple[dict[int, TorchMesh], dict[int, TorchMesh]]:
        """``(启用槽位 -> TorchMesh, count 内全部可解析槽位 -> TorchMesh)``（键是平铺下标）。

        启用槽位的 id 不是 TorchMesh 时明确报错；未启用槽位的 id 解析不了（或网格在别的设备上）
        就不收进第二个字典。这里的 ``nonzero``/``tolist`` 同步只在（重）建缓存时发生一次。
        """
        slot = torch.arange(self.max_n, device=self.count.device).view(1, -1)
        in_count = (slot < self.count.view(-1, 1)).reshape(-1)
        enabled = (self.enable == 1).tolist()
        meshes: dict[int, TorchMesh] = {}
        slots: dict[int, TorchMesh] = {}
        count_idx = in_count.nonzero(as_tuple=True)[0].tolist()
        active_idx = [i for i in count_idx if enabled[i]]
        if not active_idx:
            return meshes, slots  # 空存储：贡献为零，与上游一致
        mesh_ids = getattr(data, "mesh_ids", None)
        if mesh_ids is None:
            raise NotImplementedError(
                "cannrobo.warp_ref: MeshData 没有 mesh_ids，无法取得 TorchMesh；"
                "非 cpu/cuda 设备上网格必须经注入后的 MeshData._load_mesh_to_warp 载入"
            )
        ids = mesh_ids.reshape(-1).tolist()
        for flat_idx in active_idx:
            mesh_id = int(ids[flat_idx])
            try:
                meshes[flat_idx] = TorchMesh.from_id(mesh_id)
            except KeyError as exc:
                raise NotImplementedError(
                    f"cannrobo.warp_ref: MeshData 槽位 {flat_idx} 的网格 id {mesh_id} 不是 "
                    "TorchMesh（Warp 网格 id 或外部网格），非 cpu/cuda 设备上无法查询"
                ) from exc
            if meshes[flat_idx].device != mesh_ids.device:
                raise ValueError(
                    f"cannrobo.warp_ref: MeshData 在 {mesh_ids.device}，"
                    f"槽位 {flat_idx} 的 TorchMesh 在 {meshes[flat_idx].device}"
                )
        for flat_idx in count_idx:
            mesh = meshes.get(flat_idx)
            if mesh is None:
                try:
                    mesh = TorchMesh.from_id(int(ids[flat_idx]))
                except KeyError:
                    continue
                if mesh.device != mesh_ids.device:
                    continue
            slots[flat_idx] = mesh
        return meshes, slots

    def enabled(self, env: torch.Tensor) -> torch.Tensor:
        """``is_obs_enabled``：``(S, max_n)`` 布尔，``env`` 是已夹到合法范围的 ``(S,)`` 下标。"""
        slot = torch.arange(self.max_n, device=env.device).view(1, -1)
        flat = env.view(-1, 1) * self.max_n + slot
        return (slot < self.count[env].view(-1, 1)) & (self.enable[flat] == 1)

    def flat(self, env: torch.Tensor) -> torch.Tensor:
        """``(S, max_n)`` 槽位平铺下标。"""
        slot = torch.arange(self.max_n, device=env.device).view(1, -1)
        return env.view(-1, 1) * self.max_n + slot


#: 障碍存储对象 id -> ``(弱引用, _ObstacleSet)``。
_OBSTACLE_CACHE: dict[int, tuple[weakref.ref, _ObstacleSet]] = {}
_OBSTACLE_CACHE_MAX = 64


def _obstacle_set(data: Any) -> _ObstacleSet:
    """按障碍存储对象缓存的 :class:`_ObstacleSet`。

    失效条件（任一成立即重建）：

    - ``data`` 对象被释放（弱引用回调删除缓存项）或 id 被新对象复用；
    - ``enable`` / ``count`` / ``obstacle_layers`` / ``inv_pose`` / ``world_bounds`` /
      ``dims``（长方体、网格）/ ``params``（胶囊、圆柱）任一字段被**换成新张量**
      （就地写入不需要失效：缓存持有的是视图）；
    - 派生量的来源被就地修改：网格存储的 ``dims`` / ``mesh_ids`` / ``enable`` / ``count``
      的 ``_version`` 变化（``half_diag``、``meshes`` 要重算）；``reshape`` 退化成拷贝的字段同理。

    因失效而重建时，旧对象两个后端的网格几何缓冲（``_metal_geometry`` / ``_pypto_geometry``）
    都交给新对象：网格对象没变（例如只是 ``enable`` 切换）就不重新拼接，只重建槽位表。

    不能取弱引用的对象不缓存。缓存最多 :data:`_OBSTACLE_CACHE_MAX` 项，超出时淘汰最早的。
    """
    key = id(data)
    entry = _OBSTACLE_CACHE.get(key)
    metal_geometry = None
    pypto_geometry = None
    if entry is not None:
        ref, obs = entry
        if ref() is data and obs.fresh(data):
            return obs
        if ref() is data:
            metal_geometry = obs._metal_geometry
            pypto_geometry = obs._pypto_geometry
        del _OBSTACLE_CACHE[key]
    obs = _ObstacleSet(data)
    obs._metal_geometry = metal_geometry
    obs._pypto_geometry = pypto_geometry
    try:
        ref = weakref.ref(data, lambda _r, _k=key: _OBSTACLE_CACHE.pop(_k, None))
    except TypeError:
        return obs
    if len(_OBSTACLE_CACHE) >= _OBSTACLE_CACHE_MAX:
        del _OBSTACLE_CACHE[next(iter(_OBSTACLE_CACHE))]
    _OBSTACLE_CACHE[key] = (ref, obs)
    return obs


# ---------------------------------------------------------------------------
# 解析 SDF（局部系），逐式对应上游 data_*.py
# ---------------------------------------------------------------------------


def _sdf_cuboid(params: torch.Tensor, pt: torch.Tensor) -> torch.Tensor:
    """长方体 ``compute_local_sdf_with_grad``：``params[..., :3]`` 是全长。返回 ``(..., 4)``。"""
    half = params[..., :3] * 0.5
    q = pt.abs() - half
    c = q.clamp_min(0.0)
    outside = torch.sqrt((c * c).sum(-1, keepdim=True))
    max_q = q.amax(-1, keepdim=True)
    sdf = outside + torch.clamp_max(max_q, 0.0)

    is_out = outside > SDF_EPS
    safe = torch.where(is_out, outside, torch.ones_like(outside))
    g_out = c * (-1.0 / safe)
    g_out = torch.where(pt < 0.0, -g_out, g_out)

    near_x = (q[..., :1] - max_q).abs() < SDF_EPS
    near_y = (q[..., 1:2] - max_q).abs() < SDF_EPS
    sign = torch.where(pt < 0.0, torch.ones_like(pt), -torch.ones_like(pt))
    axis_x = near_x
    axis_y = ~near_x & near_y
    axis_z = ~near_x & ~near_y
    g_in = torch.cat((axis_x, axis_y, axis_z), dim=-1).to(pt.dtype) * sign
    grad = torch.where(is_out, g_out, g_in)
    return torch.cat((sdf, grad), dim=-1)


def _sdf_cylinder(params: torch.Tensor, pt: torch.Tensor) -> torch.Tensor:
    """圆柱 ``compute_local_sdf_with_grad``：``params[..., 0]`` 半径、``[1]`` 高。"""
    x, y, z = pt.unbind(-1)
    radial = torch.sqrt(x * x + y * y)
    radial_delta = radial - params[..., 0]
    axial_delta = z.abs() - 0.5 * params[..., 1]
    out_r = radial_delta.clamp_min(0.0)
    out_a = axial_delta.clamp_min(0.0)
    outside = torch.sqrt(out_r * out_r + out_a * out_a)
    sdf = outside + torch.clamp_max(torch.maximum(radial_delta, axial_delta), 0.0)

    one = torch.ones_like(outside)
    is_out = outside > SDF_EPS
    safe_out = torch.where(is_out, outside, one)
    safe_r = torch.where(radial > SDF_EPS, radial, one)
    # 外部
    radial_on = is_out & (out_r > 0.0) & (radial > SDF_EPS)
    scale = torch.where(radial_on, -out_r / (safe_out * safe_r), torch.zeros_like(one))
    gx_out = scale * x
    gy_out = scale * y
    gz_out = torch.where(out_a > 0.0, -out_a / safe_out, torch.zeros_like(one))
    gz_out = torch.where(z < 0.0, -gz_out, gz_out)
    # 内部：径向更近
    radial_face = radial_delta >= axial_delta
    radial_ok = radial > SDF_EPS
    gx_in_r = torch.where(radial_ok, -x / safe_r, -one)
    gy_in_r = torch.where(radial_ok, -y / safe_r, torch.zeros_like(one))
    gz_in_a = torch.where(z < 0.0, one, -one)
    gx = torch.where(is_out, gx_out, torch.where(radial_face, gx_in_r, torch.zeros_like(one)))
    gy = torch.where(is_out, gy_out, torch.where(radial_face, gy_in_r, torch.zeros_like(one)))
    gz = torch.where(is_out, gz_out, torch.where(radial_face, torch.zeros_like(one), gz_in_a))
    return torch.stack((sdf, gx, gy, gz), dim=-1)


def _sdf_capsule(params: torch.Tensor, pt: torch.Tensor) -> torch.Tensor:
    """胶囊 ``compute_local_sdf_with_grad``：``params = [base_xyz, axis_xyz, length, radius]``。"""
    base = params[..., 0:3]
    axis = params[..., 3:6]
    length = params[..., 6]
    radius = params[..., 7]
    pa = pt - base
    t = (pa * axis).sum(-1)
    t = torch.where(length > SDF_EPS, t.clamp(torch.zeros_like(t), length), torch.zeros_like(t))
    delta = pa - t.unsqueeze(-1) * axis
    delta_len = torch.sqrt((delta * delta).sum(-1))
    sdf = delta_len - radius

    one = torch.ones_like(delta_len)
    far = delta_len > SDF_EPS
    safe = torch.where(far, delta_len, one)
    g_far = delta * (-1.0 / safe).unsqueeze(-1)
    # 球心落在线段上：取垂直于轴的固定法向
    ref_y = axis[..., 0].abs() > axis[..., 1].abs()
    reference = torch.where(
        ref_y.unsqueeze(-1),
        axis.new_tensor([0.0, 1.0, 0.0]).expand_as(axis),
        axis.new_tensor([1.0, 0.0, 0.0]).expand_as(axis),
    )
    normal = torch.cross(axis, reference, dim=-1)
    normal_len = torch.linalg.vector_norm(normal, dim=-1)
    normal_ok = (length > SDF_EPS) & (normal_len > SDF_EPS)
    safe_n = torch.where(normal_ok, normal_len, one)
    g_axis = -normal / safe_n.unsqueeze(-1)
    g_fallback = axis.new_tensor([-1.0, 0.0, 0.0]).expand_as(axis)
    g_near = torch.where(normal_ok.unsqueeze(-1), g_axis, g_fallback)
    grad = torch.where(far.unsqueeze(-1), g_far, g_near)
    return torch.cat((sdf.unsqueeze(-1), grad), dim=-1)


def _sdf_mesh(
    obs: _ObstacleSet, pt: torch.Tensor, flat: torch.Tensor, query_distance: torch.Tensor
) -> torch.Tensor:
    """网格 ``compute_local_sdf_with_grad``：``pt`` ``(S, n, max_n, 3)``，按槽位分别批量查询。

    ``flat`` ``(S, max_n)`` 是槽位平铺下标，``query_distance`` 可广播到 ``(S, n, max_n)``
    （``radius + eta``）。没有网格的槽位 SDF 取 +inf（之后被参与掩码滤掉）。

    槽位 ``flat_idx = env * max_n + j`` 的网格对**全部**状态的第 ``j`` 列球心做一次查询，再按
    "状态的 env 等于该槽位的 env"的掩码写回——形状固定、没有主机同步；多环境场景下其它 env
    的状态会多算一次网格查询（结果丢弃），单环境时没有浪费。
    """
    s, n, max_n, _ = pt.shape
    sdf = torch.full((s, n, max_n), float("inf"), dtype=pt.dtype, device=pt.device)
    grad = torch.zeros((s, n, max_n, 3), dtype=pt.dtype, device=pt.device)
    qd = query_distance.expand(s, n, max_n)
    env = flat[:, 0] // max_n  # (S,)
    for flat_idx, mesh in obs.meshes.items():
        j = flat_idx % max_n
        local = pt[:, :, j]  # (S, n, 3)
        out = mesh_sdf_with_grad(
            mesh, local.reshape(-1, 3), obs.half_diag[flat_idx], qd[:, :, j].reshape(-1)
        ).view(s, n, 4)
        on = (env == flat_idx // max_n).view(s, 1)
        sdf[:, :, j] = torch.where(on, out[..., 0], sdf[:, :, j])
        grad[:, :, j] = torch.where(on.unsqueeze(-1), out[..., 1:], grad[:, :, j])
    return torch.cat((sdf.unsqueeze(-1), grad), dim=-1)


def _sdf_with_grad(
    obs: _ObstacleSet,
    params: torch.Tensor | None,
    pt: torch.Tensor,
    flat: torch.Tensor,
    query_distance: torch.Tensor,
) -> torch.Tensor:
    """按存储类型求局部 SDF 与梯度，``params``/``pt`` 已广播到同样的前导维 ``(S, n, max_n)``。"""
    if obs.kind == "CuboidData":
        return _sdf_cuboid(params, pt)
    if obs.kind == "CylinderData":
        return _sdf_cylinder(params, pt)
    if obs.kind == "CapsuleData":
        return _sdf_capsule(params, pt)
    if obs.kind == "MeshData":
        return _sdf_mesh(obs, pt, flat, query_distance)
    # 体素：构造时已确认没有启用的障碍，SDF 取 +inf -> 永不穿透。
    sdf = torch.full(pt.shape[:-1] + (1,), float("inf"), dtype=pt.dtype, device=pt.device)
    return torch.cat((sdf, torch.zeros_like(pt)), dim=-1)


def _activate(penetration: torch.Tensor, eta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``apply_collision_activation``：返回 ``(cost, grad_scale)``，穿透 <= 0 时都为 0。"""
    linear = penetration > eta
    cost = torch.where(linear, penetration - 0.5 * eta, 0.5 * penetration * penetration / eta)
    scale = torch.where(linear, torch.ones_like(penetration), penetration / eta)
    on = penetration > 0.0
    return torch.where(on, cost, torch.zeros_like(cost)), torch.where(
        on, scale, torch.zeros_like(scale)
    )


def _contribution(sdf_result: torch.Tensor, radius_adjusted: torch.Tensor, eta: torch.Tensor):
    """``compute_activated_sdf_contribution``：返回 ``(penetration, cost, local_grad)``。"""
    penetration = -sdf_result[..., 0] + radius_adjusted
    cost, scale = _activate(penetration, eta)
    return penetration, cost, scale.unsqueeze(-1) * sdf_result[..., 1:]


def _sweep_jump(penetration: torch.Tensor, radius_adjusted: torch.Tensor) -> torch.Tensor:
    """``compute_sweep_jump``。"""
    clearance = -penetration
    far = torch.where(
        clearance >= 1000.0, radius_adjusted, torch.maximum(clearance, radius_adjusted)
    )
    return torch.where(penetration > 0.0, penetration, far)


# ---------------------------------------------------------------------------
# 公共准备与写回
# ---------------------------------------------------------------------------


def _prepare(query_spheres, env_query_idx, use_multi_env, sphere_collision_mask, obs: _ObstacleSet):
    """算出每个状态的 env 下标、有效性与 ``(S, n, max_n)`` 的障碍参与掩码。"""
    b, h, n, _ = query_spheres.shape
    device = query_spheres.device
    if use_multi_env:
        env = env_query_idx.reshape(b).to(torch.int64).repeat_interleave(h)
    else:
        env = torch.zeros(b * h, dtype=torch.int64, device=device)
    mask = _layers_as_int32(sphere_collision_mask)
    mask_env = env if mask.shape[0] > 1 else torch.zeros_like(env)
    valid_env = (env >= 0) & (env < obs.num_envs) & (mask_env >= 0) & (mask_env < mask.shape[0])
    env_c = env.clamp(0, obs.num_envs - 1)
    mask_env_c = mask_env.clamp(0, mask.shape[0] - 1)
    flat = obs.flat(env_c)  # (S, max_n)
    layer_hit = (obs.layers[flat].view(-1, 1, obs.max_n) & mask[mask_env_c].view(-1, n, 1)) != 0
    participate = (obs.enabled(env_c).view(-1, 1, obs.max_n) & layer_hit) & valid_env.view(-1, 1, 1)
    return env_c, valid_env, flat, participate


def _world_to_local(obs: _ObstacleSet, flat: torch.Tensor, pt: torch.Tensor):
    """``transform_point(inv_t, pt)``：``pt`` ``(S, n, 1, 3)`` -> ``(S, n, max_n, 3)``，并返回 ``inv_quat``。"""
    inv_pose = obs.inv_pose[flat]  # (S, max_n, 8)
    inv_p = inv_pose[..., 0:3].unsqueeze(1)
    inv_q = inv_pose[..., 3:7].unsqueeze(1)
    return quat_rotate(inv_q, pt) + inv_p, inv_q


def _write_outputs(
    buffer, weighted_cost, weighted_grad, overwrite: bool, sum_distance: bool, b, h, n
):
    """按上游 kernel 的规则把 ``(S, n)`` 代价与 ``(S, n, 3)`` 梯度写进缓冲。"""
    distance = buffer.distance.view(-1)
    gradient = buffer.gradient.view(-1, 4)
    positive = weighted_cost > 0.0
    if sum_distance:
        state_cost = weighted_cost.sum(-1)
        if overwrite:
            distance[: b * h] = state_cost
        else:
            distance[: b * h] += state_cost
    else:
        sphere = distance[: b * h * n].view(-1, n)
        if overwrite:
            sphere.copy_(weighted_cost)
        else:
            sphere.copy_(torch.where(positive, sphere + weighted_cost, sphere))
    grad = gradient[: b * h * n].view(-1, n, 4)
    if overwrite:
        grad[..., :3] = weighted_grad
        grad[..., 3] = 0.0
    else:
        grad[..., :3] = torch.where(
            positive.unsqueeze(-1), grad[..., :3] + weighted_grad, grad[..., :3]
        )


def _finish(weighted_cost, weighted_grad, valid_env):
    """``env_idx`` 无效的状态：代价 ``inf``、梯度 0。"""
    inf = torch.full_like(weighted_cost, float("inf"))
    cost = torch.where(valid_env.view(-1, 1), weighted_cost, inf)
    grad = torch.where(valid_env.view(-1, 1, 1), weighted_grad, torch.zeros_like(weighted_grad))
    return cost, grad


# ---------------------------------------------------------------------------
# 分派（mps 上优先 Metal kernel）
# ---------------------------------------------------------------------------

#: 是否允许在 mps 上走 Metal kernel；置 ``False`` 强制 torch 路径（测试 / 基准 A-B 对照）。
USE_METAL = True
#: 有启用网格槽位的调用是否也走 Metal；``False``（或环境变量 ``CANNROBO_METAL_SCENE_MESH=0``）
#: 时这类调用整次走 torch 路径（网格分支加入前的行为，基准 A/B 用）。
USE_METAL_MESH = os.getenv("CANNROBO_METAL_SCENE_MESH", "1") != "0"
#: 是否允许在 npu 上走 PyPTO-Pro kernel；置 ``False`` 强制 torch 路径（测试 / 基准 A-B 对照）。
USE_PYPTO = True
#: 最近一次前向实际走的路径：``"metal"``、``"pypto"`` 或 ``"torch"``。
LAST_PATH = "torch"


def _metal_storages(query_spheres: torch.Tensor, valid_data: list) -> list[_ObstacleSet] | None:
    """能走 Metal 时返回各存储的 :class:`_ObstacleSet`（顺序同 ``valid_data``），否则 ``None``。

    条件：``USE_METAL``、输入在 mps、Metal 可用，且每种存储都满足
    :func:`cannrobo.metal.scene_collision.storage_supported`（解析几何体与网格；体素存储有
    启用槽位时 ``_ObstacleSet`` 构造就抛 ``NotImplementedError``）；``USE_METAL_MESH`` 为假时
    有启用网格的调用走 torch。不满足条件之外的任何错误（编译失败、缓冲不连续…）都直接抛出。
    """
    global LAST_PATH
    if not USE_METAL or query_spheres.device.type != "mps" or not metal.is_available():
        LAST_PATH = "torch"
        return None
    storages = [_obstacle_set(data) for data in valid_data]
    if not all(metal_scene_collision.storage_supported(obs) for obs in storages) or (
        not USE_METAL_MESH and any(obs.meshes for obs in storages)
    ):
        LAST_PATH = "torch"
        return None
    LAST_PATH = "metal"
    return storages


def _pypto_storages(query_spheres: torch.Tensor, valid_data: list) -> list[_ObstacleSet] | None:
    """能走 PyPTO 时返回各存储的 :class:`_ObstacleSet`（顺序同 ``valid_data``），否则 ``None``。

    条件：``USE_PYPTO``、输入在 npu、PyPTO 可用（且没有被 ``CANNROBO_PYPTO=0`` 关掉），
    且每种存储都满足 :func:`cannrobo.pypto.scene_collision.storage_supported`——解析几何体、
    三角网格，以及**没有启用槽位**的体素存储。有启用网格槽位的调用只在
    ``pypto.scene_collision.USE_MESH`` 被关掉时才整次回到 torch 路径。
    不满足条件之外的任何错误都直接抛出，不回退。

    输入不在 npu 上时**不动** :data:`LAST_PATH`（那条路径由 :func:`_metal_storages` 记）。
    """
    global LAST_PATH
    if not USE_PYPTO or not pypto.should_dispatch(query_spheres):
        return None
    from cannrobo.pypto import scene_collision as pypto_scene_collision

    storages = [_obstacle_set(data) for data in valid_data]
    if not all(pypto_scene_collision.storage_supported(obs) for obs in storages):
        LAST_PATH = "torch"
        return None
    LAST_PATH = "pypto"
    return storages


# ---------------------------------------------------------------------------
# 离散碰撞
# ---------------------------------------------------------------------------


def sphere_collision_forward(
    query_spheres,
    buffer,
    scene,
    weight,
    activation_distance,
    env_query_idx,
    use_multi_env,
    sum_distance,
    sphere_collision_mask,
) -> None:
    """``SphereObstacleCollision.forward`` 的数值部分，就地写 ``buffer``。"""
    b, h, n, _ = query_spheres.shape
    valid_data = scene.get_valid_data()
    if not valid_data:
        buffer.zero_()
        return
    storages = _metal_storages(query_spheres, valid_data)
    if storages is not None:
        metal_scene_collision.sphere_collision_forward(
            query_spheres,
            buffer,
            storages,
            weight,
            activation_distance,
            env_query_idx,
            use_multi_env,
            sum_distance,
            sphere_collision_mask,
        )
        return
    storages = _pypto_storages(query_spheres, valid_data)
    if storages is not None:
        from cannrobo.pypto import scene_collision as pypto_scene_collision

        pypto_scene_collision.sphere_collision_forward_pypto(
            query_spheres,
            buffer,
            storages,
            weight,
            activation_distance,
            env_query_idx,
            use_multi_env,
            sum_distance,
            sphere_collision_mask,
        )
        return
    spheres = query_spheres.detach().reshape(b * h, n, 4)
    center = spheres[..., :3].unsqueeze(2)
    radius = spheres[..., 3]
    eta = activation_distance.reshape(-1)[0]
    w = weight.reshape(-1)[0]
    radius_adjusted = (radius + eta).unsqueeze(-1)  # (S, n, 1)
    for data_idx, data in enumerate(valid_data):
        obs = _obstacle_set(data)
        _, valid_env, flat, participate = _prepare(
            query_spheres, env_query_idx, use_multi_env, sphere_collision_mask, obs
        )
        local, inv_q = _world_to_local(obs, flat, center)
        params = obs.params[flat].unsqueeze(1) if obs.params is not None else None
        sdf = _sdf_with_grad(obs, params, local, flat, radius_adjusted)
        _, cost, grad_local = _contribution(sdf, radius_adjusted, eta)
        grad_world = quat_rotate(quat_inverse(inv_q), grad_local)
        on = participate & (radius >= 0.0).unsqueeze(-1) & (cost > 0.0)
        cost = torch.where(on, cost, torch.zeros_like(cost))
        grad_world = torch.where(on.unsqueeze(-1), grad_world, torch.zeros_like(grad_world))
        weighted_cost, weighted_grad = _finish(w * cost.sum(-1), w * grad_world.sum(-2), valid_env)
        _write_outputs(buffer, weighted_cost, weighted_grad, data_idx == 0, sum_distance, b, h, n)


class SphereObstacleCollision(torch.autograd.Function):
    """上游 ``geom.collision.wp_autograd.SphereObstacleCollision`` 的 torch 版，签名一致。"""

    @staticmethod
    def forward(
        ctx,
        query_spheres,
        buffer,
        scene,
        weight,
        activation_distance,
        max_distance,
        env_query_idx,
        use_multi_env,
        return_loss,
        sum_distance,
        sphere_collision_mask,
    ):
        b, h = query_spheres.shape[:2]
        sphere_collision_forward(
            query_spheres,
            buffer,
            scene,
            weight,
            activation_distance,
            env_query_idx,
            use_multi_env,
            sum_distance,
            sphere_collision_mask,
        )
        ctx.return_loss = return_loss
        ctx.save_for_backward(buffer.gradient)
        if sum_distance:
            return buffer.distance.view(-1)[: b * h].view(b, h, 1)
        return buffer.distance

    @staticmethod
    def backward(ctx, grad_output):
        grad_sph = None
        if ctx.needs_input_grad[0]:
            (grad_buffer,) = ctx.saved_tensors
            grad_sph = grad_buffer
            if ctx.return_loss:
                grad_sph = grad_buffer * grad_output.unsqueeze(-1)
        return (grad_sph,) + (None,) * 10


# ---------------------------------------------------------------------------
# 扫掠碰撞
# ---------------------------------------------------------------------------


def _segment_contribution(
    obs,
    params,
    flat,
    local_current,
    local_neighbor,
    radius_adjusted,
    eta,
    current_pen,
    current_cost,
    current_grad,
    has_neighbor,
):
    """``compute_sweep_segment_contribution``，返回 ``(cost, local_grad)``，无邻居时为 0。"""
    segment = local_neighbor - local_current
    half_dist = torch.linalg.vector_norm(segment, dim=-1) * 0.5
    active = has_neighbor & (half_dist > 0.0)
    cost = torch.where(active, current_cost, torch.zeros_like(current_cost))
    grad = torch.where(active.unsqueeze(-1), current_grad, torch.zeros_like(current_grad))
    jump = _sweep_jump(current_pen, radius_adjusted)
    direction = (0.5 / half_dist.clamp_min(0.001)).unsqueeze(-1) * segment
    for _ in range(SWEEP_STEPS - 1):
        step_on = active & (jump < half_dist)
        pt = local_current + jump.unsqueeze(-1) * direction
        sdf = _sdf_with_grad(obs, params, pt, flat, radius_adjusted)
        pen, c, g = _contribution(sdf, radius_adjusted, eta)
        cost = cost + torch.where(step_on, c, torch.zeros_like(c))
        grad = grad + torch.where(step_on.unsqueeze(-1), g, torch.zeros_like(g))
        jump = torch.where(step_on, jump + _sweep_jump(pen, radius_adjusted), jump)
    return cost, grad


def _aabb_clearance_lower_bound(obs, flat, current, sweep_min, sweep_max, radius_adjusted, reach):
    """``compute_swept_sphere_clearance_lower_bound``：长方体按当前点扩张，胶囊/圆柱按扫掠盒分离。"""
    bounds = obs.world_bounds[flat].unsqueeze(1)  # (S, 1, max_n, 8)
    center = bounds[..., 0:3]
    extent = bounds[..., 4:7]
    if obs.kind == "CuboidData":
        d = (current - center).abs() - extent - (radius_adjusted + reach).unsqueeze(-1)
        return torch.maximum(d.amax(-1), torch.zeros_like(d[..., 0]))
    lo = center - extent
    hi = center + extent
    zero = torch.zeros_like(lo[..., 0])
    result = zero
    decided = torch.zeros_like(zero, dtype=torch.bool)
    for axis in range(3):
        below = sweep_max[..., axis] < lo[..., axis]
        above = sweep_min[..., axis] > hi[..., axis]
        value = torch.where(
            below, lo[..., axis] - sweep_max[..., axis], sweep_min[..., axis] - hi[..., axis]
        )
        hit = ~decided & (below | above)
        result = torch.where(hit, value, result)
        decided = decided | hit
    return result


def _speed_metric(cost, grad, spheres, speed_dt, h):
    """``apply_speed_metric_to_contribution``：``cost``/``grad`` 是 ``(S, n)``/``(S, n, 3)`` 加权贡献。"""
    s, n = cost.shape
    pts = spheres[..., :3].view(-1, h, n, 3)
    prev_pt = torch.roll(pts, 1, dims=1)
    next_pt = torch.roll(pts, -1, dims=1)
    step = torch.arange(h, device=cost.device).view(1, h, 1)
    interior = ((step > 0) & (step < h - 1)).expand(pts.shape[0], h, n).reshape(s, n)
    dt = torch.clamp_min(speed_dt.reshape(-1)[0], 1e-6)
    velocity = (0.5 / dt * (next_pt - prev_pt)).reshape(s, n, 3)
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    on = interior & (cost > 0.0) & (speed >= 1e-3)
    safe_speed = torch.where(on, speed, torch.ones_like(speed))
    acceleration = ((1.0 / (dt * dt)) * (prev_pt + next_pt - 2.0 * pts.view(-1, h, n, 3))).reshape(
        s, n, 3
    )
    unit = velocity / safe_speed.unsqueeze(-1)
    curvature = acceleration / (safe_speed * safe_speed).unsqueeze(-1)
    orth_grad = grad - (unit * grad).sum(-1, keepdim=True) * unit
    orth_curv = curvature - (unit * curvature).sum(-1, keepdim=True) * unit
    new_grad = safe_speed.unsqueeze(-1) * (orth_grad - cost.unsqueeze(-1) * orth_curv)
    new_cost = safe_speed * cost
    return torch.where(on, new_cost, cost), torch.where(on.unsqueeze(-1), new_grad, grad)


def swept_sphere_collision_forward(
    query_spheres,
    buffer,
    scene,
    weight,
    activation_distance,
    speed_dt,
    enable_speed_metric,
    env_query_idx,
    use_multi_env,
    sum_distance,
    sphere_collision_mask,
) -> None:
    """``SweptSphereObstacleCollision.forward`` 的数值部分，就地写 ``buffer``。"""
    b, h, n, _ = query_spheres.shape
    valid_data = scene.get_valid_data()
    if not valid_data:
        buffer.zero_()
        return
    storages = _metal_storages(query_spheres, valid_data)
    if storages is not None:
        metal_scene_collision.swept_sphere_collision_forward(
            query_spheres,
            buffer,
            storages,
            weight,
            activation_distance,
            speed_dt,
            enable_speed_metric,
            env_query_idx,
            use_multi_env,
            sum_distance,
            sphere_collision_mask,
        )
        return
    storages = _pypto_storages(query_spheres, valid_data)
    if storages is not None:
        from cannrobo.pypto import scene_collision as pypto_scene_collision

        pypto_scene_collision.swept_sphere_collision_forward_pypto(
            query_spheres,
            buffer,
            storages,
            weight,
            activation_distance,
            speed_dt,
            enable_speed_metric,
            env_query_idx,
            use_multi_env,
            sum_distance,
            sphere_collision_mask,
        )
        return
    spheres = query_spheres.detach().reshape(b * h, n, 4)
    s = b * h
    radius = spheres[..., 3]
    eta = activation_distance.reshape(-1)[0]
    w = weight.reshape(-1)[0]
    radius_adjusted = (radius + eta).unsqueeze(-1)  # (S, n, 1)

    pts = spheres[..., :3].view(b, h, n, 3)
    step = torch.arange(h, device=spheres.device).view(1, h, 1)
    has_previous = (step > 0).expand(b, h, n).reshape(s, n)
    has_following = (step < h - 1).expand(b, h, n).reshape(s, n)
    current = pts.reshape(s, n, 3)
    previous = torch.where(
        has_previous.unsqueeze(-1), torch.roll(pts, 1, dims=1).reshape(s, n, 3), current
    )
    following = torch.where(
        has_following.unsqueeze(-1), torch.roll(pts, -1, dims=1).reshape(s, n, 3), current
    )
    prev_reach = 0.5 * (previous - current).abs().amax(-1)
    next_reach = 0.5 * (following - current).abs().amax(-1)
    reach = torch.maximum(
        torch.where(has_previous, prev_reach, torch.zeros_like(prev_reach)),
        torch.where(has_following, next_reach, torch.zeros_like(next_reach)),
    )
    prev_mid = 0.5 * (current + previous)
    next_mid = 0.5 * (current + following)
    sweep_min = torch.minimum(current, torch.minimum(prev_mid, next_mid)) - radius_adjusted
    sweep_max = torch.maximum(current, torch.maximum(prev_mid, next_mid)) + radius_adjusted

    for data_idx, data in enumerate(valid_data):
        obs = _obstacle_set(data)
        _, valid_env, flat, participate = _prepare(
            query_spheres, env_query_idx, use_multi_env, sphere_collision_mask, obs
        )
        reach_m = reach.unsqueeze(-1)
        clearance = _aabb_clearance_lower_bound(
            obs,
            flat,
            current.unsqueeze(2),
            sweep_min.unsqueeze(2),
            sweep_max.unsqueeze(2),
            radius_adjusted,
            reach_m,
        )
        participate = participate & (clearance <= 0.0)
        params = obs.params[flat].unsqueeze(1) if obs.params is not None else None
        local_current, inv_q = _world_to_local(obs, flat, current.unsqueeze(2))
        local_previous, _ = _world_to_local(obs, flat, previous.unsqueeze(2))
        local_following, _ = _world_to_local(obs, flat, following.unsqueeze(2))
        ra = radius_adjusted.expand(s, n, obs.max_n)

        sdf = _sdf_with_grad(obs, params, local_current, flat, ra)
        current_pen, current_cost, current_grad = _contribution(sdf, ra, eta)
        cost = current_cost
        grad = current_grad
        hp = has_previous.unsqueeze(-1).expand(s, n, obs.max_n)
        hf = has_following.unsqueeze(-1).expand(s, n, obs.max_n)
        c, g = _segment_contribution(
            obs,
            params,
            flat,
            local_current,
            local_previous,
            ra,
            eta,
            current_pen,
            current_cost,
            current_grad,
            hp,
        )
        cost, grad = cost + c, grad + g
        c, g = _segment_contribution(
            obs,
            params,
            flat,
            local_current,
            local_following,
            ra,
            eta,
            current_pen,
            current_cost,
            current_grad,
            hf,
        )
        cost, grad = cost + c, grad + g

        grad_world = quat_rotate(quat_inverse(inv_q), grad)
        on = participate & (cost > 0.0)
        cost = torch.where(on, cost, torch.zeros_like(cost))
        grad_world = torch.where(on.unsqueeze(-1), grad_world, torch.zeros_like(grad_world))
        total_cost = cost.sum(-1)
        weighted_cost = w * total_cost
        weighted_grad = w * grad_world.sum(-2)
        if enable_speed_metric:
            weighted_cost, weighted_grad = _speed_metric(
                weighted_cost, weighted_grad, spheres, speed_dt, h
            )
        negative = radius < 0.0
        weighted_cost = torch.where(negative, torch.zeros_like(weighted_cost), weighted_cost)
        weighted_grad = torch.where(
            negative.unsqueeze(-1), torch.zeros_like(weighted_grad), weighted_grad
        )
        weighted_cost, weighted_grad = _finish(weighted_cost, weighted_grad, valid_env)
        _write_outputs(buffer, weighted_cost, weighted_grad, data_idx == 0, sum_distance, b, h, n)


class SweptSphereObstacleCollision(torch.autograd.Function):
    """上游 ``geom.collision.wp_autograd.SweptSphereObstacleCollision`` 的 torch 版，签名一致。"""

    @staticmethod
    def forward(
        ctx,
        query_spheres,
        buffer,
        scene,
        weight,
        activation_distance,
        max_distance,
        speed_dt,
        enable_speed_metric,
        env_query_idx,
        use_multi_env,
        return_loss,
        sum_distance,
        sphere_collision_mask,
    ):
        b, h = query_spheres.shape[:2]
        swept_sphere_collision_forward(
            query_spheres,
            buffer,
            scene,
            weight,
            activation_distance,
            speed_dt,
            enable_speed_metric,
            env_query_idx,
            use_multi_env,
            sum_distance,
            sphere_collision_mask,
        )
        ctx.return_loss = return_loss
        ctx.save_for_backward(buffer.gradient)
        if sum_distance:
            return buffer.distance.view(-1)[: b * h].view(b, h, 1)
        return buffer.distance

    @staticmethod
    def backward(ctx, grad_output):
        grad_sph = None
        if ctx.needs_input_grad[0]:
            (grad_buffer,) = ctx.saved_tensors
            grad_sph = grad_buffer
            if ctx.return_loss:
                grad_sph = grad_buffer * grad_output.unsqueeze(-1)
        return (grad_sph,) + (None,) * 12


__all__ = [
    "SphereObstacleCollision",
    "SweptSphereObstacleCollision",
    "sphere_collision_forward",
    "swept_sphere_collision_forward",
]
