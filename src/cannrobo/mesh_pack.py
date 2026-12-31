# SPDX-License-Identifier: Apache-2.0
"""一种网格障碍存储里所有网格的扁平缓冲拼接 + 每槽位偏移表（纯 torch，设备无关）。

Metal（:mod:`cannrobo.metal.scene_collision`）与昇腾（:mod:`cannrobo.pypto.scene_collision_mesh`
/ ``scene_collision_swept_mesh``）的网格碰撞 kernel 要的是**同一套**缓冲布局：

- 一条 fp32 大缓冲 ``f``：每个网格依次拼 :data:`FLOAT_SEGMENTS`；
- 一条 int32 大缓冲 ``i``：每个网格依次拼 :data:`INT_SEGMENTS`；
- 一张 ``(num_envs * max_n, 16)`` 的 int32 偏移表 ``table``：每个槽位一行，kernel 靠它从两条
  大缓冲里切出"这个槽位的网格"的各段。

拼装全是 torch 索引与 ``cat``，和设备、和 kernel 语言都无关，所以提到这里给两边共用
（原先只有 Metal 一份）。两边唯一的差别是**每个网格的分段从哪来**：Metal 用
:func:`cannrobo.metal.mesh.buffers`、昇腾用 :func:`cannrobo.pypto.mesh.buffers`
（两者的 9 个分段数值相同，只有各自 kernel 另外要的东西不一样），所以 :func:`mesh_buffers`
把它当参数 ``segments`` 传进来。

偏移表每行 16 个 int32，含义（``MESH_TABLE_STRIDE`` 取 16 而不是 13 是为了对齐，末 3 项补齐）：

| 列 | 含义 |
|---:|---|
| 0 | ``fp`` 在 ``f`` 里的起始下标（24 个浮点参数：格原点 / 1 格长 / 网格包围盒 / 三轴 2D 格） |
| 1 | ``vabc``：``(Tv, 3, 3)`` 有效（非细长）三角形的三个顶点 |
| 2 | ``abc``：``(T, 3, 3)`` **全部**三角形的顶点（射线测试不剔除细长三角形） |
| 3 | ``lo``：``(T, 3)`` 外扩后的三角形 AABB 下界 |
| 4 | ``hi``：``(T, 3)`` 同上界 |
| 5 | ``coff`` 在 ``i`` 里的起始下标：``(G³+1,)`` 3D 格候选 CSR 的偏移 |
| 6 | ``cdata``：3D 格候选 CSR 的数据（有效三角形局部序号） |
| 7 | ``roff``：``(3·G²+1,)`` 三轴投影 2D 格候选 CSR 的偏移 |
| 8 | ``rdata``：三轴 2D 格候选 CSR 的数据（全部三角形的序号） |
| 9 | ``g_cell``：3D 均匀网格每轴格数 |
| 10 | ``g_ray``：三轴投影 2D 均匀网格每轴格数 |
| 11 | ``n_valid``：有效三角形数 ``Tv``；**0 表示这个槽位没有可查询的网格** |
| 12 | ``half_diag`` 的 fp32 **位模式**（Metal 侧用 ``as_type<float>`` 取回；昇腾侧不读这一列，
       它另外收一条 fp32 的 ``half_diag``，因为 SIMT 里没验过位重解释） |
| 13–15 | 补齐（恒 0） |

没有网格的槽位整行为 0（``n_valid = 0``，kernel 读到就当"查不到结果"）。这类槽位不可能同时是
启用的——``_ObstacleSet`` 构造时已校验，调用方另外会再确认一次（见
``pypto.scene_collision._mesh_args``），不做静默回退。
"""

from __future__ import annotations

from typing import Any

import torch

#: 偏移表每行的 int32 个数。
MESH_TABLE_STRIDE = 16

#: 浮点 / int32 分段名，按拼接顺序（也就是偏移表第 0–8 列的顺序）。
FLOAT_SEGMENTS = ("fp", "vabc", "abc", "lo", "hi")
INT_SEGMENTS = ("coff", "cdata", "roff", "rdata")


class MeshGeometry:
    """若干网格的扁平缓冲拼成的两条大缓冲，以及每个网格各分段的起始偏移。

    Attributes:
        meshes: 参与拼接的 TorchMesh（按首次出现的槽位顺序、去重；强引用，保证身份比较有效）。
        f: 拼接后的 fp32 缓冲，每个网格依次是 :data:`FLOAT_SEGMENTS`。
        i: 拼接后的 int32 缓冲，每个网格依次是 :data:`INT_SEGMENTS`。
        rows: 每个网格的槽位表前 12 项（9 个偏移 + ``g_cell``、``g_ray``、``n_valid``）。
    """

    def __init__(self, meshes: list[Any], device: torch.device, segments: Any):
        self.meshes = meshes
        f_parts: list[torch.Tensor] = []
        i_parts: list[torch.Tensor] = []
        self.rows: list[list[int]] = []
        f_off = i_off = 0
        for mesh in meshes:
            if mesh._num_valid == 0:
                # 没有有效三角形：n_valid = 0，kernel 直接返回 max_distance（与 torch 版一致）
                self.rows.append([0] * 12)
                continue
            buf = segments(mesh)
            row: list[int] = []
            for name in FLOAT_SEGMENTS:
                row.append(f_off)
                f_parts.append(_segment(buf[name], f"mesh.{name}", torch.float32))
                f_off += f_parts[-1].numel()
            for name in INT_SEGMENTS:
                row.append(i_off)
                i_parts.append(_segment(buf[name], f"mesh.{name}", torch.int32))
                i_off += i_parts[-1].numel()
            if f_off >= 2**31 or i_off >= 2**31:
                raise RuntimeError("cannrobo.mesh_pack: 网格缓冲偏移超出 int32")
            self.rows.append(
                [*row, int(mesh._cells[2]), int(mesh._ray[2]), int(mesh._num_valid)]
            )
        # 全部网格都没有有效三角形时留一个占位元素（kernel 不会读）
        self.f = torch.cat(f_parts) if f_parts else torch.zeros(1, device=device)
        self.i = (
            torch.cat(i_parts) if i_parts else torch.zeros(1, dtype=torch.int32, device=device)
        )

    def same(self, meshes: list[Any]) -> bool:
        """是否就是这组网格（同样的对象、同样的顺序）。"""
        return len(meshes) == len(self.meshes) and all(a is b for a, b in zip(meshes, self.meshes))


def _segment(tensor: torch.Tensor, name: str, dtype: torch.dtype) -> torch.Tensor:
    """一个分段必须是该 dtype 的张量，摊平成一维返回（不检查设备：拼出来的大缓冲由调用方检查）。

    Raises:
        RuntimeError: dtype 不对（分段都是建网格时派生的，dtype 错了说明派生代码出了问题）。
    """
    if tensor.dtype != dtype:
        raise RuntimeError(f"cannrobo.mesh_pack: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}")
    return tensor.reshape(-1)


def mesh_buffers(
    obs: Any,
    segments: Any,
    cache_attr: str,
    geometry_attr: str,
    stats: dict[str, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """网格存储的 kernel 缓冲 ``(浮点几何, int32 几何, 槽位表)``，缓存在 ``obs`` 上。

    - **几何缓冲**（:class:`MeshGeometry`，存在 ``obs.<geometry_attr>``）只取决于
      ``obs.mesh_slots`` 里出现的网格对象（``count`` 内、id 可解析的全部槽位，**不看 enable**）
      及其顺序。``_ObstacleSet`` 因 ``enable`` / ``dims`` 变化重建时，调用方把旧对象的
      ``_metal_geometry`` 交给新对象，网格对象没变就原样复用；只有网格增删 / 换成别的网格才
      重新拼接。``TorchMesh`` 不可变，所以单个网格的分段永不失效。
    - **槽位表**（``obs.<cache_attr>``，``(num_envs * max_n, 16)`` int32）随 ``_ObstacleSet``
      一起重建（``mesh_ids`` / ``count`` / ``enable`` / ``dims`` 的 ``_version`` 变化），只是一次
      小张量上传；位姿、``enable``、层位图由 kernel 每次直接读上游张量，就地更新不需要重建。

    Args:
        obs: ``_ObstacleSet``（要 ``mesh_slots`` / ``num_envs`` / ``max_n`` / ``enable`` /
            ``half_diag``）。
        segments: ``mesh -> dict``，给出一个网格的 9 个分段（见模块 docstring）。
        cache_attr: 存槽位表三元组的属性名（Metal ``"_metal_mesh"``、昇腾 ``"_pypto_mesh"``）。
        geometry_attr: 存 :class:`MeshGeometry` 的属性名。
        stats: 可选的计数字典，按 ``mesh_geometry_builds`` / ``mesh_table_builds`` 自增。
    """
    cached = getattr(obs, cache_attr, None)
    if cached is not None:
        return cached
    slots: dict[int, Any] = obs.mesh_slots
    unique: list[Any] = []
    index: dict[int, int] = {}
    for mesh in slots.values():
        if id(mesh) not in index:
            index[id(mesh)] = len(unique)
            unique.append(mesh)
    device = obs.enable.device
    geometry = getattr(obs, geometry_attr, None)
    if geometry is None or not geometry.same(unique):
        geometry = MeshGeometry(unique, device, segments)
        if stats is not None:
            stats["mesh_geometry_builds"] += 1
    num_flat = int(obs.num_envs) * int(obs.max_n)
    rows = [[0] * MESH_TABLE_STRIDE for _ in range(num_flat)]
    for flat_idx, mesh in slots.items():
        rows[flat_idx][:12] = geometry.rows[index[id(mesh)]]
    table = torch.tensor(rows, dtype=torch.int32, device=device)
    # 半对角线按位存进第 12 列（设备上完成，不同步）
    table[:, 12] = obs.half_diag.to(torch.float32).contiguous().view(torch.int32)
    if stats is not None:
        stats["mesh_table_builds"] += 1
    setattr(obs, geometry_attr, geometry)
    setattr(obs, cache_attr, (geometry.f, geometry.i, table))
    return getattr(obs, cache_attr)


__all__ = [
    "FLOAT_SEGMENTS",
    "INT_SEGMENTS",
    "MESH_TABLE_STRIDE",
    "MeshGeometry",
    "mesh_buffers",
]
