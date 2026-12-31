# SPDX-License-Identifier: Apache-2.0
"""正运动学、碰撞球体位置、雅可比矩阵。Phase 1 优先级最高。

签名与上游 ``curobo._src.curobolib.backends.cuda_core_backend.kinematics`` 一致。
上游所有输出张量都是预分配后原地写入，这里必须保持同样的语义：
不要返回新张量，要写进传入的 ``link_pos`` / ``link_quat`` 等 buffer。

约定：fp32，四元数 wxyz，单位米/弧度。``global_cumul_mat`` 是每个 link 的
3x4 累积变换矩阵 ``[R | t]``（行主序 12 个 float），反向算子依赖它，所以前向必须正确填充。

各 map 的编码（从上游 kernel 与 ``KinematicsParams`` / ``KinematicsLoader`` 读出，
供后续 Metal 移植参考）：

- ``joint_map_type[l]`` (int8, ``L``)：link ``l`` 与父 link 之间关节的类型，
  ``-1`` 固定，``0/1/2`` 沿 x/y/z 平移，``3/4/5`` 绕 x/y/z 旋转。
- ``joint_map[l]`` (int16, ``L``)：该关节对应 ``joint_vec`` 的列；固定 link 为 ``-1``。
  mimic 关节指向被模仿的主动关节列，靠 ``joint_offset_map`` 做线性映射。
- ``joint_offset_map`` (fp32, ``2L``)：按 link 交错存 ``[scale, offset]``，
  关节值 ``= scale * q[joint_map[l]] + offset``；``scale`` 同时也是雅可比和反向里的轴向符号。
- ``link_map[l]`` (int16, ``L``)：父 link 下标，要求 ``link_map[l] < l``；``link_map[0] = 0``。
- ``fixed_transform[l]`` (fp32, ``L x 3 x 4``)：父 link 到关节坐标系的静态变换，
  关节变换右乘其后：``local_l = F_l @ J_l(q)``。link 0 的累积变换直接取 ``fixed_transform[0]``。
- ``tool_frame_map[t]`` (int16, ``T``)：第 ``t`` 个输出位姿对应的 link 下标。
- ``link_sphere_map[s]`` (int16, ``S``)：球体 ``s`` 所属 link。
- ``robot_spheres`` (fp32, ``num_envs x S x 4``)：局部系球体 ``(x, y, z, r)``；
  ``num_envs > 1`` 时第 ``b`` 个 batch 用第 ``env_query_idx[b // horizon]`` 套，否则一律用第 0 套。
- ``tool_joint_links_data`` / ``tool_joint_links_offsets`` (int16)：CSR，行号
  ``t * n_joints + j``，每行列出影响工具系 ``t``、属于关节 ``j`` 的 link 下标
  （多个表示 mimic）。``offsets`` 长 ``T * n_joints + 1``。
- ``joint_links_data`` / ``joint_links_offsets`` (int16)：CSR，关节 ``j`` 对应的 link 下标列表，
  ``offsets`` 长 ``n_joints + 1``。``data`` 长度恰等于 ``n_joints`` 时上游走
  ``SingleLinkPerJoint`` 特化，直接用 ``data[j]``。
- ``joint_link_influence_words`` (int32 当 uint32 用, ``L x ceil(L/32)``)：
  第 ``l`` 行是 link ``l`` 的子树 bitmask（含自身），bit ``k`` 置位表示
  link ``k`` 的位姿受 link ``l`` 的关节影响。
- ``link_masses_com`` (fp32, ``L x 4``)：``(cx, cy, cz, mass)``，``mass <= 0`` 的 link 不计入质心。
- ``batch_size`` 是 ``batch * horizon`` 展平后的总数；所有 batch 张量的前两维都按它展平。

分派：输入在 mps 且 :func:`cannrobo.metal.kinematics.is_enabled` 时，三个前向入口与
``launch_kinematics_link_wrench_backward`` 改走 :mod:`cannrobo.metal.kinematics` 的自定义
kernel（每次调用一次 kernel 启动；拓扑表打包成 kernel 友好的扁平布局并经 ``static_cache``
缓存）。Metal 路径失败直接抛错，不回退到下面的 torch 实现；cpu / cuda 输入始终走 torch 实现。

输入在 npu（昇腾）上时，同样这四个入口改走 :mod:`cannrobo.pypto.kinematics` 的 PyPTO-Pro
kernel，每次调用也是一次 kernel 启动；失败直接抛错、不静默回退。最近一次走的路径记在
:data:`LAST_PATH`，启动计数在 ``cannrobo.pypto.kinematics.STATS`` / ``CALLS``。
``USE_PYPTO = False``（模块级，A/B 对照用）或环境变量 ``CANNROBO_PYPTO=0`` 可强制回 torch。

``launch_kinematics_jacobian_backward`` 调用极少（只在雅可比本身要求梯度时才走到，上游也是
冷路径），**mps 与 npu 都保留 torch 实现**：它的条目表是 ``(求导 link, 列 link)`` 的二重展开，
kernel 化的收益远低于前四个入口，而正确性风险（五个掩码 × 严格祖先判定）要高得多。
cpu / mps 两条路径的行为完全没有改变。
"""

from __future__ import annotations

import torch

from cannrobo.backends.torch_ref._math import (
    JOINT_X_PRISM,
    JOINT_X_ROT,
    JOINT_Z_PRISM,
    JOINT_Z_ROT,
    as_long,
    center_of_mass,
    cumulative_transforms,
    env_sphere_config,
    link_plan,
    link_poses,
    local_link_transforms_h,
    quaternion_cotangent_to_angular,
    quaternion_wxyz_from_matrix,
    static_cache,
    transform_points,
    transform_points_h,
    transform_spheres,
)
from cannrobo.metal import kinematics as metal_kinematics

#: 是否允许分派到 PyPTO-Pro kernel（A/B 对照时置 False）。
USE_PYPTO = True
#: 最近一次**走到 npu 判定**的调用取了哪条路径：``"pypto"`` / ``"torch"``。
#: mps 的 Metal 分派在它之前就 return 了，不更新这个变量（Metal 路径看
#: ``cannrobo.metal.kinematics.LAUNCH_COUNTS``）。
LAST_PATH = "torch"


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且未被关闭时走 PyPTO kernel；顺带记录 :data:`LAST_PATH`。

    判定委托给 :func:`cannrobo.pypto.should_dispatch`（它负责设备、框架可用性和
    ``CANNROBO_PYPTO`` 开关）；这里只多一个模块级的 A/B 开关。
    """
    global LAST_PATH
    from cannrobo import pypto

    use = USE_PYPTO and pypto.should_dispatch(tensor)
    LAST_PATH = "pypto" if use else "torch"
    return use


def _forward_cumul(
    joint_vec: torch.Tensor,
    fixed_transform: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    batch_size: int,
    n_joints: int,
) -> torch.Tensor:
    """FK 主干：返回 ``(B, L, 3, 4)`` 的累积变换。"""
    q = joint_vec.reshape(batch_size, n_joints)
    plan = link_plan(
        fixed_transform, joint_map_type, joint_map, link_map, joint_offset_map, q.dtype
    )
    local_h = local_link_transforms_h(q, plan)
    return cumulative_transforms(local_h, plan, fixed_transform)


def _write_poses_and_com(
    link_pos: torch.Tensor,
    link_quat: torch.Tensor,
    batch_center_of_mass: torch.Tensor,
    cumul: torch.Tensor,
    tool_frame_map: torch.Tensor,
    link_masses_com: torch.Tensor,
    batch_size: int,
    compute_com: bool,
) -> None:
    """把工具位姿（和质心）原地写进输出 buffer。"""
    n_tool = tool_frame_map.shape[0]
    pos, quat = link_poses(cumul, tool_frame_map)
    link_pos.view(batch_size, n_tool, 3).copy_(pos)
    link_quat.view(batch_size, n_tool, 4).copy_(quat)
    if compute_com:
        batch_center_of_mass.view(batch_size, 4).copy_(center_of_mass(cumul, link_masses_com))


def _write_spheres(
    batch_robot_spheres: torch.Tensor,
    cumul: torch.Tensor,
    robot_spheres: torch.Tensor,
    link_sphere_map: torch.Tensor,
    env_query_idx: torch.Tensor,
    num_envs: int,
    batch_size: int,
    horizon: int,
    num_spheres: int,
) -> None:
    """把世界系球体原地写进 ``batch_robot_spheres``；``num_spheres == 0`` 时上游不写，这里也不写。"""
    if num_spheres <= 0:
        return
    spheres = env_sphere_config(
        robot_spheres[:, :num_spheres], env_query_idx, num_envs, batch_size, horizon
    )
    world = transform_spheres(cumul, spheres, link_sphere_map[:num_spheres])
    batch_robot_spheres.view(batch_size, -1, 4)[:, :num_spheres].copy_(world)


class _JointLinkPlan:
    """CSR 关节-link 表展开成的扁平条目列表（按张量身份缓存，见 :func:`_joint_link_plan`）。

    每个条目是 CSR 里的一个 ``(行, link)``，只保留旋转/平移关节的 link（固定 link 没有贡献）。

    Attributes:
        rows: ``(K,)`` long，条目所属的 CSR 行号。
        links: ``(K,)`` long，link 下标。
        axis_onehot: ``(1, K, 1, 4)``，取该 link 旋转矩阵第 ``axis`` 列的 one-hot。
        scale: ``(1, K, 1)``，``joint_offset_map`` 的轴向符号。
        is_rot: ``(1, K, 1)`` bool。
        identity: 条目恰好是 ``行 r -> 第 r 个条目`` 的一一对应（每行一个 link，
            按行号递增），此时结果不需要 ``index_add_`` 就能直接整块写出。
        rows_list / links_list: 对应的 Python 列表。
    """

    def __init__(
        self,
        joint_map_type: torch.Tensor,
        data: torch.Tensor,
        offsets: torch.Tensor,
        joint_offset_map: torch.Tensor,
        num_rows: int,
        dtype: torch.dtype,
        single_link_special: bool,
    ) -> None:
        jtype = joint_map_type.tolist()
        data_list = data.tolist()
        if single_link_special and len(data_list) == num_rows:
            offsets_list = list(range(num_rows + 1))  # 上游 SingleLinkPerJoint 特化：直接用 data[j]
        else:
            offsets_list = offsets.tolist()
        rows: list[int] = []
        links: list[int] = []
        axis: list[int] = []
        is_rot: list[bool] = []
        for row in range(num_rows):
            for link in data_list[offsets_list[row] : offsets_list[row + 1]]:
                kind = jtype[link]
                if JOINT_X_ROT <= kind <= JOINT_Z_ROT:
                    axis.append(kind - JOINT_X_ROT)
                    is_rot.append(True)
                elif JOINT_X_PRISM <= kind <= JOINT_Z_PRISM:
                    axis.append(kind - JOINT_X_PRISM)
                    is_rot.append(False)
                else:
                    continue
                rows.append(row)
                links.append(link)
        self._fill(joint_map_type, joint_offset_map, rows, links, axis, is_rot, num_rows, dtype)

    @classmethod
    def from_entries(
        cls,
        joint_map_type: torch.Tensor,
        joint_offset_map: torch.Tensor,
        rows: list[int],
        links: list[int],
        dtype: torch.dtype,
    ) -> _JointLinkPlan:
        """从已展开的 ``(行, link)`` 列表构造；所有 link 必须是旋转/平移关节。"""
        jtype = joint_map_type.tolist()
        axis = []
        is_rot = []
        for link in links:
            kind = jtype[link]
            rot = JOINT_X_ROT <= kind <= JOINT_Z_ROT
            axis.append(kind - (JOINT_X_ROT if rot else JOINT_X_PRISM))
            is_rot.append(rot)
        plan = cls.__new__(cls)
        plan._fill(joint_map_type, joint_offset_map, rows, links, axis, is_rot, -1, dtype)
        return plan

    def _fill(
        self,
        joint_map_type: torch.Tensor,
        joint_offset_map: torch.Tensor,
        rows: list[int],
        links: list[int],
        axis: list[int],
        is_rot: list[bool],
        num_rows: int,
        dtype: torch.dtype,
    ) -> None:
        device = joint_map_type.device
        self.rows_list = rows
        self.links_list = links
        self.identity = rows == list(range(num_rows))
        self.rows = torch.tensor(rows, device=device, dtype=torch.long)
        self.links = torch.tensor(links, device=device, dtype=torch.long)
        self.is_rot = torch.tensor(is_rot, device=device)[None, :, None]
        axis_t = torch.tensor(axis, device=device, dtype=torch.long)
        self.axis_onehot = (torch.arange(4, device=device)[None] == axis_t[:, None]).to(dtype)[
            None, :, None, :
        ]
        scale = joint_offset_map.view(-1, 2)[:, 0].to(dtype)
        self.scale = scale.index_select(0, self.links)[None, :, None]


def _joint_link_plan(
    joint_map_type: torch.Tensor,
    data: torch.Tensor,
    offsets: torch.Tensor,
    joint_offset_map: torch.Tensor,
    num_rows: int,
    dtype: torch.dtype,
    single_link_special: bool = False,
) -> _JointLinkPlan:
    """:class:`_JointLinkPlan` 的缓存入口；``single_link_special`` 对应上游 ``SingleLinkPerJoint``。"""
    return static_cache(
        f"joint_link_plan:{num_rows}:{dtype}:{single_link_special}",
        (joint_map_type, data, offsets, joint_offset_map),
        lambda: _JointLinkPlan(
            joint_map_type, data, offsets, joint_offset_map, num_rows, dtype, single_link_special
        ),
    )


def _joint_axis_and_origin(cumul: torch.Tensor, plan: _JointLinkPlan, scaled: bool = True):
    """每个条目的关节轴 ``R[:, axis]``（``scaled`` 时乘 ``scale``）与关节原点，各 ``(B, K, 3)``。"""
    mats = cumul.index_select(1, plan.links)  # (B, K, 3, 4)
    axis = (mats * plan.axis_onehot).sum(-1)
    if scaled:
        axis = plan.scale * axis
    return axis, mats[..., 3]


def _write_jacobian(
    batch_jacobian: torch.Tensor,
    cumul: torch.Tensor,
    joint_map_type: torch.Tensor,
    tool_frame_map: torch.Tensor,
    tool_joint_links_data: torch.Tensor,
    tool_joint_links_offsets: torch.Tensor,
    joint_offset_map: torch.Tensor,
    batch_size: int,
    n_joints: int,
) -> None:
    """几何雅可比 ``(B, T, 6, n_joints)``，前三行线速度、后三行角速度，世界系。

    对应上游 ``write_kinematic_jacobian_column``：列 ``(t, j)`` 是 CSR 行
    ``t * n_joints + j`` 列出的所有 link 的贡献之和；旋转关节
    ``lin = axis x (p_ee - p_joint), ang = axis``，平移关节 ``lin = axis``，
    其中 ``axis = scale * R_joint[:, axis_idx]``。

    CSR 展平成 ``K`` 个 ``(行, link)`` 条目后一次算完；每行一个 link 时直接整块写出，
    否则用 ``index_add_`` 按行累加（mimic 关节）。
    """
    n_tool = tool_frame_map.shape[0]
    num_rows = n_tool * n_joints
    jac = batch_jacobian.view(batch_size, n_tool, 6, n_joints)
    plan = _joint_link_plan(
        joint_map_type,
        tool_joint_links_data,
        tool_joint_links_offsets,
        joint_offset_map,
        num_rows,
        cumul.dtype,
    )
    if plan.links.numel() == 0:
        jac.zero_()
        return
    tool_links = static_cache(
        "jac_tool_links",
        (tool_frame_map, tool_joint_links_data, tool_joint_links_offsets, joint_map_type),
        lambda: as_long(tool_frame_map).index_select(
            0, torch.tensor([r // n_joints for r in plan.rows_list], device=cumul.device)
        ),
    )
    axis, origin = _joint_axis_and_origin(cumul, plan)
    ee_pos = cumul.index_select(1, tool_links)[..., :3, 3]  # (B, K, 3)
    lin = torch.where(plan.is_rot, torch.linalg.cross(axis, ee_pos - origin), axis)
    ang = torch.where(plan.is_rot, axis, torch.zeros_like(axis))
    contrib = torch.cat([lin, ang], dim=-1)  # (B, K, 6)
    if plan.identity:
        rows = contrib
    else:
        rows = torch.zeros(batch_size, num_rows, 6, device=cumul.device, dtype=cumul.dtype)
        rows.index_add_(1, plan.rows, contrib)
    jac.copy_(rows.view(batch_size, n_tool, n_joints, 6).transpose(-1, -2))


def launch_kinematics_forward(
    link_pos: torch.Tensor,
    link_quat: torch.Tensor,
    batch_center_of_mass: torch.Tensor,
    global_cumul_mat: torch.Tensor,
    joint_vec: torch.Tensor,
    fixed_transform: torch.Tensor,
    link_masses_com: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    batch_size: int,
    horizon: int,
    n_joints: int,
    compute_com: bool = False,
):
    """FK，不输出碰撞球体。

    按 ``link_map`` 给出的拓扑顺序遍历 link，每个 link 的变换是父 link 的累积变换
    乘以 ``fixed_transform`` 再乘以关节变换；``joint_map_type`` 区分固定/旋转/平移，
    mimic 关节靠 ``joint_offset_map`` 的线性映射表达。``global_cumul_mat`` 总是写入。
    """
    if metal_kinematics.should_dispatch(joint_vec):
        metal_kinematics.kinematics_forward_metal(
            link_pos,
            link_quat,
            None,
            batch_center_of_mass,
            None,
            global_cumul_mat,
            joint_vec,
            fixed_transform,
            None,
            link_masses_com,
            joint_map_type,
            joint_map,
            link_map,
            tool_frame_map,
            None,
            None,
            None,
            joint_offset_map,
            None,
            1,
            batch_size,
            horizon,
            n_joints,
            0,
            True,
            compute_com,
        )
        return
    if _use_pypto(joint_vec):
        from cannrobo.pypto.kinematics import CALLS, kinematics_forward_pypto

        kinematics_forward_pypto(
            link_pos,
            link_quat,
            None,
            batch_center_of_mass,
            None,
            global_cumul_mat,
            joint_vec,
            fixed_transform,
            None,
            link_masses_com,
            joint_map_type,
            joint_map,
            link_map,
            tool_frame_map,
            None,
            None,
            None,
            joint_offset_map,
            None,
            1,
            batch_size,
            horizon,
            n_joints,
            0,
            True,
            compute_com,
        )
        CALLS["launch_kinematics_forward"] += 1
        return
    cumul = _forward_cumul(
        joint_vec,
        fixed_transform,
        joint_map_type,
        joint_map,
        link_map,
        joint_offset_map,
        batch_size,
        n_joints,
    )
    global_cumul_mat.view(batch_size, -1, 3, 4).copy_(cumul)
    _write_poses_and_com(
        link_pos,
        link_quat,
        batch_center_of_mass,
        cumul,
        tool_frame_map,
        link_masses_com,
        batch_size,
        compute_com,
    )


def launch_kinematics_forward_spheres(
    link_pos: torch.Tensor,
    link_quat: torch.Tensor,
    batch_robot_spheres: torch.Tensor,
    batch_center_of_mass: torch.Tensor,
    global_cumul_mat: torch.Tensor,
    joint_vec: torch.Tensor,
    fixed_transform: torch.Tensor,
    robot_spheres: torch.Tensor,
    link_masses_com: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    link_sphere_map: torch.Tensor,
    joint_offset_map: torch.Tensor,
    env_query_idx: torch.Tensor,
    num_envs: int,
    batch_size: int,
    horizon: int,
    n_joints: int,
    num_spheres: int,
    write_global_cumul: bool = True,
    compute_com: bool = False,
):
    """FK + 碰撞球体位置。``batch_robot_spheres`` 最后一维是 ``(x, y, z, r)``。

    ``num_spheres`` 是模板参数语义：为 0 时球体 buffer 原样不动。
    ``write_global_cumul=False`` 时不写 ``global_cumul_mat``。
    """
    if metal_kinematics.should_dispatch(joint_vec):
        metal_kinematics.kinematics_forward_metal(
            link_pos,
            link_quat,
            batch_robot_spheres,
            batch_center_of_mass,
            None,
            global_cumul_mat,
            joint_vec,
            fixed_transform,
            robot_spheres,
            link_masses_com,
            joint_map_type,
            joint_map,
            link_map,
            tool_frame_map,
            link_sphere_map,
            None,
            None,
            joint_offset_map,
            env_query_idx,
            num_envs,
            batch_size,
            horizon,
            n_joints,
            num_spheres,
            write_global_cumul,
            compute_com,
        )
        return
    if _use_pypto(joint_vec):
        from cannrobo.pypto.kinematics import CALLS, kinematics_forward_pypto

        kinematics_forward_pypto(
            link_pos,
            link_quat,
            batch_robot_spheres,
            batch_center_of_mass,
            None,
            global_cumul_mat,
            joint_vec,
            fixed_transform,
            robot_spheres,
            link_masses_com,
            joint_map_type,
            joint_map,
            link_map,
            tool_frame_map,
            link_sphere_map,
            None,
            None,
            joint_offset_map,
            env_query_idx,
            num_envs,
            batch_size,
            horizon,
            n_joints,
            num_spheres,
            write_global_cumul,
            compute_com,
        )
        CALLS["launch_kinematics_forward_spheres"] += 1
        return
    cumul = _forward_cumul(
        joint_vec,
        fixed_transform,
        joint_map_type,
        joint_map,
        link_map,
        joint_offset_map,
        batch_size,
        n_joints,
    )
    if write_global_cumul:
        global_cumul_mat.view(batch_size, -1, 3, 4).copy_(cumul)
    _write_spheres(
        batch_robot_spheres,
        cumul,
        robot_spheres,
        link_sphere_map,
        env_query_idx,
        num_envs,
        batch_size,
        horizon,
        num_spheres,
    )
    _write_poses_and_com(
        link_pos,
        link_quat,
        batch_center_of_mass,
        cumul,
        tool_frame_map,
        link_masses_com,
        batch_size,
        compute_com,
    )


def launch_kinematics_forward_spheres_jacobian(
    link_pos: torch.Tensor,
    link_quat: torch.Tensor,
    batch_robot_spheres: torch.Tensor,
    batch_center_of_mass: torch.Tensor,
    batch_jacobian: torch.Tensor,
    global_cumul_mat: torch.Tensor,
    joint_vec: torch.Tensor,
    fixed_transform: torch.Tensor,
    robot_spheres: torch.Tensor,
    link_masses_com: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    link_sphere_map: torch.Tensor,
    tool_joint_links_data: torch.Tensor,
    tool_joint_links_offsets: torch.Tensor,
    joint_offset_map: torch.Tensor,
    env_query_idx: torch.Tensor,
    num_envs: int,
    batch_size: int,
    horizon: int,
    n_joints: int,
    num_spheres: int,
    write_global_cumul: bool = True,
    compute_com: bool = False,
):
    """FK + 球体 + 工具坐标系雅可比。

    ``tool_joint_links_data`` / ``_offsets`` 是 CSR 式的稀疏表，行号 ``t * n_joints + j``，
    列出影响工具系 ``t`` 且属于关节 ``j`` 的 link；没有贡献的列写 0。
    ``batch_jacobian`` 布局 ``(B, T, 6, n_joints)``。
    """
    if metal_kinematics.should_dispatch(joint_vec):
        metal_kinematics.kinematics_forward_metal(
            link_pos,
            link_quat,
            batch_robot_spheres,
            batch_center_of_mass,
            batch_jacobian,
            global_cumul_mat,
            joint_vec,
            fixed_transform,
            robot_spheres,
            link_masses_com,
            joint_map_type,
            joint_map,
            link_map,
            tool_frame_map,
            link_sphere_map,
            tool_joint_links_data,
            tool_joint_links_offsets,
            joint_offset_map,
            env_query_idx,
            num_envs,
            batch_size,
            horizon,
            n_joints,
            num_spheres,
            write_global_cumul,
            compute_com,
        )
        return
    if _use_pypto(joint_vec):
        from cannrobo.pypto.kinematics import CALLS, kinematics_forward_pypto

        kinematics_forward_pypto(
            link_pos,
            link_quat,
            batch_robot_spheres,
            batch_center_of_mass,
            batch_jacobian,
            global_cumul_mat,
            joint_vec,
            fixed_transform,
            robot_spheres,
            link_masses_com,
            joint_map_type,
            joint_map,
            link_map,
            tool_frame_map,
            link_sphere_map,
            tool_joint_links_data,
            tool_joint_links_offsets,
            joint_offset_map,
            env_query_idx,
            num_envs,
            batch_size,
            horizon,
            n_joints,
            num_spheres,
            write_global_cumul,
            compute_com,
        )
        CALLS["launch_kinematics_forward_spheres_jacobian"] += 1
        return
    cumul = _forward_cumul(
        joint_vec,
        fixed_transform,
        joint_map_type,
        joint_map,
        link_map,
        joint_offset_map,
        batch_size,
        n_joints,
    )
    if write_global_cumul:
        global_cumul_mat.view(batch_size, -1, 3, 4).copy_(cumul)
    _write_spheres(
        batch_robot_spheres,
        cumul,
        robot_spheres,
        link_sphere_map,
        env_query_idx,
        num_envs,
        batch_size,
        horizon,
        num_spheres,
    )
    _write_poses_and_com(
        link_pos,
        link_quat,
        batch_center_of_mass,
        cumul,
        tool_frame_map,
        link_masses_com,
        batch_size,
        compute_com,
    )
    _write_jacobian(
        batch_jacobian,
        cumul,
        joint_map_type,
        tool_frame_map,
        tool_joint_links_data,
        tool_joint_links_offsets,
        joint_offset_map,
        batch_size,
        n_joints,
    )


def launch_kinematics_jacobian_backward(
    grad_out: torch.Tensor,
    grad_jacobian: torch.Tensor,
    global_cumul_mat: torch.Tensor,
    joint_map_type: torch.Tensor,
    tool_joint_links_data: torch.Tensor,
    tool_joint_links_offsets: torch.Tensor,
    joint_link_influence_words: torch.Tensor,
    joint_offset_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    batch_size: int,
    n_joints: int,
    accumulate: bool,
):
    """雅可比余切直接收缩成关节梯度，对应上游 ``compute_jacobian_derivatives``。

    ``accumulate=True`` 时累加到 ``grad_out``，否则覆盖（所有关节列都会被写）。

    对每个广义坐标 ``j``（求导变量）和工具系 ``t``，CSR 行 ``t * n_joints + j`` 给出
    驱动它的物理 link 集合 ``d``（多个 = mimic）；对雅可比的每一列 ``c``，CSR 行
    ``t * n_joints + c`` 给出该列的物理 link 集合。``d`` 对列 ``c`` 的导数取决于
    ``d`` 是否是 ``c`` 的严格祖先（``joint_link_influence_words[d]`` 的 bit ``c`` 且
    ``d != c``）：

    - 列为旋转关节：``d`` 旋转时 ``d_ang = d_axis x c_axis``（仅严格祖先），
      ``d_lin = d_ang x (p_tool - p_c) + c_axis x (d_axis x (p_tool - p_d))
      - c_axis x (d_axis x (p_c - p_d))``（后两项第一项恒有，第二项仅严格祖先）；
      ``d`` 平移且不是严格祖先时 ``d_lin = c_axis x d_axis``。
    - 列为平移关节：仅当 ``d`` 旋转且为严格祖先时 ``d_lin = d_axis x c_axis``。

    轴向量都带 ``joint_offset_map`` 的 ``scale``。``joint_link_influence_words``
    是 ``(L, ceil(L/32))`` 的 int32 当 uint32 用的子树 bitmask。
    """
    device, dtype = global_cumul_mat.device, global_cumul_mat.dtype
    num_links = global_cumul_mat.shape[-3]
    n_tool = tool_frame_map.shape[0]
    cumul = global_cumul_mat.view(batch_size, num_links, 3, 4)
    grad_jac = grad_jacobian.view(batch_size, n_tool, 6, n_joints)
    out = grad_out.view(batch_size, n_joints)

    pairs = static_cache(
        f"jac_backward_pairs:{n_joints}:{dtype}",
        (
            joint_map_type,
            tool_joint_links_data,
            tool_joint_links_offsets,
            joint_link_influence_words,
            joint_offset_map,
            tool_frame_map,
        ),
        lambda: _JacobianBackwardPairs(
            joint_map_type,
            tool_joint_links_data,
            tool_joint_links_offsets,
            joint_link_influence_words,
            joint_offset_map,
            tool_frame_map,
            num_links,
            n_joints,
            dtype,
        ),
    )
    if pairs.num_pairs == 0:
        if not accumulate:
            out.zero_()
        return
    cross = torch.linalg.cross

    d_plan, c_plan = pairs.d_plan, pairs.c_plan
    d_axis, d_pos = _joint_axis_and_origin(cumul, d_plan)  # (B, P, 3)
    c_axis, c_pos = _joint_axis_and_origin(cumul, c_plan)
    tool_pos = cumul.index_select(1, pairs.tool_links)[..., :3, 3]
    # 余切按 (t, c) 列取出：grad_jac (B, T, 6, J) -> (B, T*J, 6)。
    g = grad_jac.transpose(-1, -2).reshape(batch_size, n_tool * n_joints, 6)
    g = g.index_select(1, pairs.grad_cols)  # (B, P, 6)
    g_lin, g_ang = g[..., :3], g[..., 3:]

    term_dc = cross(d_axis, c_axis)  # d_ang（旋转-旋转、严格祖先）
    term_a = cross(term_dc, tool_pos - c_pos)
    term_b = cross(c_axis, cross(d_axis, tool_pos - d_pos))
    term_c = cross(c_axis, cross(d_axis, c_pos - d_pos))
    term_cd = cross(c_axis, d_axis)  # 列旋转、求导平移、非严格祖先
    d_lin = pairs.m_rr_strict * term_a + pairs.m_rr * term_b
    d_lin = d_lin - pairs.m_rr_strict * term_c
    d_lin = d_lin + pairs.m_rp_loose * term_cd
    ang_part = pairs.m_rr_strict[..., 0] * (g_ang * term_dc).sum(-1)
    lin_part = pairs.m_c_rot[..., 0] * (g_lin * d_lin).sum(-1)
    lin_part = lin_part + pairs.m_pr_strict[..., 0] * (g_lin * term_dc).sum(-1)
    total = torch.zeros(batch_size, n_joints, device=device, dtype=dtype)
    total.index_add_(1, pairs.joints, ang_part)
    total.index_add_(1, pairs.joints, lin_part)
    if accumulate:
        out += total
    else:
        out.copy_(total)


class _JacobianBackwardPairs:
    """``launch_kinematics_jacobian_backward`` 的条目表：每个条目是一对 ``(求导 link d, 列 link c)``。

    对每个 ``(t, j)`` 的驱动 link ``d`` 与每个 ``(t, c)`` 的列 link ``c`` 展开，只保留
    ``d`` 为旋转/平移关节的条目。各掩码 ``(1, P, 1)`` 浮点 0/1：

    - ``m_rr``：``d`` 旋转且 ``c`` 旋转；``m_rr_strict``：再加 ``d`` 是 ``c`` 的严格祖先；
    - ``m_rp_loose``：``c`` 旋转、``d`` 平移且不是严格祖先；
    - ``m_c_rot``：``c`` 旋转；``m_pr_strict``：``c`` 平移、``d`` 旋转且严格祖先。
    """

    def __init__(
        self,
        joint_map_type: torch.Tensor,
        data: torch.Tensor,
        offsets: torch.Tensor,
        influence_words: torch.Tensor,
        joint_offset_map: torch.Tensor,
        tool_frame_map: torch.Tensor,
        num_links: int,
        n_joints: int,
        dtype: torch.dtype,
    ) -> None:
        device = joint_map_type.device
        jtype = joint_map_type.tolist()
        data_list = data.tolist()
        offsets_list = offsets.tolist()
        tool_links = tool_frame_map.tolist()
        # 下方本就需要主机列表，先拷压缩位图，避免传回展开后的 L × L 矩阵。
        influence = _influence_mask(influence_words.cpu(), num_links).bool().tolist()
        n_tool = len(tool_links)

        def _kind(link: int) -> tuple[bool, bool]:
            kind = jtype[link]
            return JOINT_X_ROT <= kind <= JOINT_Z_ROT, JOINT_X_PRISM <= kind <= JOINT_Z_PRISM

        def _row(tool_idx: int, joint_idx: int) -> list[int]:
            row = tool_idx * n_joints + joint_idx
            return data_list[offsets_list[row] : offsets_list[row + 1]]

        d_rows: list[int] = []
        d_links: list[int] = []
        c_rows: list[int] = []
        c_links: list[int] = []
        joints: list[int] = []
        tools: list[int] = []
        cols: list[int] = []
        masks: list[list[float]] = []
        for joint_idx in range(n_joints):
            for tool_idx in range(n_tool):
                for d_link in _row(tool_idx, joint_idx):
                    d_rev, d_prism = _kind(d_link)
                    if not d_rev and not d_prism:
                        continue
                    for column_idx in range(n_joints):
                        for c_link in _row(tool_idx, column_idx):
                            c_rev, c_prism = _kind(c_link)
                            if not c_rev and not c_prism:
                                continue
                            strict = d_link != c_link and influence[d_link][c_link]
                            masks.append(
                                [
                                    float(d_rev and c_rev),
                                    float(d_rev and c_rev and strict),
                                    float(c_rev and d_prism and not strict),
                                    float(c_rev),
                                    float(c_prism and d_rev and strict),
                                ]
                            )
                            d_rows.append(tool_idx * n_joints + joint_idx)
                            d_links.append(d_link)
                            c_rows.append(tool_idx * n_joints + column_idx)
                            c_links.append(c_link)
                            joints.append(joint_idx)
                            tools.append(tool_links[tool_idx])
                            cols.append(tool_idx * n_joints + column_idx)
        self.num_pairs = len(joints)
        if self.num_pairs == 0:
            return
        self.d_plan = _JointLinkPlan.from_entries(
            joint_map_type, joint_offset_map, d_rows, d_links, dtype
        )
        self.c_plan = _JointLinkPlan.from_entries(
            joint_map_type, joint_offset_map, c_rows, c_links, dtype
        )
        self.joints = torch.tensor(joints, device=device, dtype=torch.long)
        self.tool_links = torch.tensor(tools, device=device, dtype=torch.long)
        self.grad_cols = torch.tensor(cols, device=device, dtype=torch.long)
        mask_t = torch.tensor(masks, device=device, dtype=dtype).T[:, None, :, None]  # (5, 1, P, 1)
        self.m_rr, self.m_rr_strict, self.m_rp_loose, self.m_c_rot, self.m_pr_strict = mask_t


def _influence_mask(joint_link_influence_words: torch.Tensor, num_links: int) -> torch.Tensor:
    """把 ``(L, ceil(L/32))`` 的 int32 bitmask 展开成 ``(L, L)`` 的 0/1 浮点矩阵。

    ``mask[l, k] = 1`` 表示 link ``k`` 受 link ``l`` 的关节影响。int32 当 uint32 用，
    算术右移后 ``& 1`` 取到的位与无符号语义一致。
    """
    # torch_npu 2.10 在 950PR 上展开位图时产生错误的祖先关系。仅在静态拓扑
    # 首次构建时在 CPU 解码，torch_ref 的 wrench 路径仍在原设备缓存展开的掩码。
    device = joint_link_influence_words.device
    if device.type == "npu":
        joint_link_influence_words = joint_link_influence_words.cpu()
    words = joint_link_influence_words.view(num_links, -1).to(torch.int32)
    out_links = torch.arange(num_links, device=words.device)
    word_of = words[:, out_links // 32]  # (L, L)
    bits = torch.bitwise_and(torch.bitwise_right_shift(word_of, (out_links % 32)[None]), 1)
    return bits.to(device=device, dtype=torch.float32)


def launch_kinematics_link_wrench_backward(
    grad_out: torch.Tensor,
    grad_nlinks_pos: torch.Tensor,
    grad_nlinks_quat: torch.Tensor,
    grad_spheres: torch.Tensor,
    grad_center_of_mass: torch.Tensor,
    batch_center_of_mass: torch.Tensor,
    global_cumul_mat: torch.Tensor,
    robot_spheres: torch.Tensor,
    link_masses_com: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_link_influence_words: torch.Tensor,
    joint_links_data: torch.Tensor,
    joint_links_offsets: torch.Tensor,
    joint_offset_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    link_sphere_map: torch.Tensor,
    env_query_idx: torch.Tensor,
    batch_size: int,
    horizon: int,
    num_envs: int,
    n_joints: int,
    num_spheres: int,
    compute_com: bool,
    backward_threads: int | None = None,
    grad_spheres_addend: torch.Tensor | None = None,
):
    """link 位姿/球体/质心梯度回传到关节空间，对应上游 ``kinematics_link_wrench_backward_kernel``。

    算法分两步：

    1. 把每个输出的余切向量折算成所属 link 上的世界系 wrench ``(moment, force)``：
       - 球体：``force = dL/dp``，``moment = p_world x force``；
       - 工具位姿：``force = dL/dp``，``moment = p x force + angular(dL/dq)``，
         其中 ``angular`` 用左扰动把四元数余切转成世界系角余切；
       - 质心（``compute_com``）：每个有质量的 link 分到 ``(m_l / M) * dL/dcom``，
         ``moment = com_l_world x force``。
    2. 对每个关节 ``j``，取 ``joint_links_data`` 列出的 link ``l``，用
       ``joint_link_influence_words[l]`` 的 bitmask 把子树所有 link 的 wrench 求和，
       再投影到关节轴：旋转关节 ``scale * axis . (moment - origin x force)``，
       平移关节 ``scale * axis . force``。

    ``grad_out`` 全量覆盖写入（所有关节列都会被写）。``backward_threads`` 是上游按 SM
    数量选的 CUDA 启动参数，这里忽略。

    第 2 步把 CSR 展平成条目一次算完（见 :class:`_JointLinkPlan`）；bitmask、CSR、
    ``joint_map_type`` 派生的常量按张量身份缓存，稳态下没有主机同步。
    """
    if metal_kinematics.should_dispatch(global_cumul_mat):
        metal_kinematics.link_wrench_backward_metal(
            grad_out,
            grad_nlinks_pos,
            grad_nlinks_quat,
            grad_spheres,
            grad_center_of_mass,
            batch_center_of_mass,
            global_cumul_mat,
            robot_spheres,
            link_masses_com,
            joint_map_type,
            joint_link_influence_words,
            joint_links_data,
            joint_links_offsets,
            joint_offset_map,
            tool_frame_map,
            link_sphere_map,
            env_query_idx,
            batch_size,
            horizon,
            num_envs,
            n_joints,
            num_spheres,
            compute_com,
            grad_spheres_addend,
        )
        return
    if _use_pypto(global_cumul_mat):
        from cannrobo.pypto.kinematics import CALLS, link_wrench_backward_pypto

        link_wrench_backward_pypto(
            grad_out,
            grad_nlinks_pos,
            grad_nlinks_quat,
            grad_spheres,
            grad_center_of_mass,
            batch_center_of_mass,
            global_cumul_mat,
            robot_spheres,
            link_masses_com,
            joint_map_type,
            joint_link_influence_words,
            joint_links_data,
            joint_links_offsets,
            joint_offset_map,
            tool_frame_map,
            link_sphere_map,
            env_query_idx,
            batch_size,
            horizon,
            num_envs,
            n_joints,
            num_spheres,
            compute_com,
            grad_spheres_addend,
        )
        CALLS["launch_kinematics_link_wrench_backward"] += 1
        return
    device, dtype = global_cumul_mat.device, global_cumul_mat.dtype
    num_links = global_cumul_mat.shape[-3]
    n_tool = tool_frame_map.shape[0]
    cumul = global_cumul_mat.view(batch_size, num_links, 3, 4)

    moment = torch.zeros(batch_size, num_links, 3, device=device, dtype=dtype)
    force = torch.zeros(batch_size, num_links, 3, device=device, dtype=dtype)

    if num_spheres > 0:
        sphere_grad = grad_spheres.view(batch_size, -1, 4)[:, :num_spheres, :3]
        if grad_spheres_addend is not None:
            sphere_grad = (
                sphere_grad + grad_spheres_addend.view(batch_size, -1, 4)[:, :num_spheres, :3]
            )
        sphere_links = as_long(link_sphere_map[:num_spheres])
        spheres = env_sphere_config(
            robot_spheres[:, :num_spheres], env_query_idx, num_envs, batch_size, horizon
        )
        sphere_world = transform_points_h(cumul.index_select(1, sphere_links), spheres[0])
        force.index_add_(1, sphere_links, sphere_grad)
        moment.index_add_(1, sphere_links, torch.linalg.cross(sphere_world, sphere_grad))

    if n_tool > 0:
        tool_links = as_long(tool_frame_map)
        pos_grad = grad_nlinks_pos.view(batch_size, n_tool, 3)
        quat_grad = grad_nlinks_quat.view(batch_size, n_tool, 4)
        frames = cumul.index_select(1, tool_links)
        quat = quaternion_wxyz_from_matrix(frames)
        angular = quaternion_cotangent_to_angular(quat, quat_grad)
        force.index_add_(1, tool_links, pos_grad)
        moment.index_add_(1, tool_links, torch.linalg.cross(frames[..., :3, 3], pos_grad) + angular)

    if compute_com:
        total_mass = batch_center_of_mass.view(batch_size, 4)[:, 3:4]  # (B, 1)
        com_grad = grad_center_of_mass.view(batch_size, 4)[:, :3]  # (B, 3)
        mass = link_masses_com[:, 3].to(dtype)
        active = ((mass > 0)[None] & (total_mass > 0)).to(dtype)  # (B, L)
        safe_total = torch.where(total_mass > 0, total_mass, torch.ones_like(total_mass))
        scale = active * mass[None] / safe_total  # (B, L)
        com_force = scale[..., None] * com_grad[:, None, :]
        com_world = transform_points(cumul, link_masses_com[None, :, :3].to(dtype))
        force += com_force
        moment += torch.linalg.cross(com_world, com_force)

    mask = static_cache(
        f"influence_mask:{num_links}:{dtype}",
        (joint_link_influence_words,),
        lambda: _influence_mask(joint_link_influence_words, num_links).to(dtype),
    )  # (L, L)
    # subtree[b, l] = sum_k mask[l, k] * wrench[b, k]，力矩和力并成 (B, L, 6) 一次乘完。
    subtree = torch.einsum("lk,bkc->blc", mask, torch.cat([moment, force], dim=-1))

    plan = _joint_link_plan(
        joint_map_type,
        joint_links_data,
        joint_links_offsets,
        joint_offset_map,
        n_joints,
        dtype,
        single_link_special=True,
    )
    out = grad_out.view(batch_size, n_joints)
    if plan.links.numel() == 0:
        out.zero_()
        return
    axis, origin = _joint_axis_and_origin(cumul, plan, scaled=False)  # (B, K, 3)
    sub = subtree.index_select(1, plan.links)  # (B, K, 6)
    sub_moment, sub_force = sub[..., :3], sub[..., 3:]
    lever = torch.linalg.cross(origin, sub_force)
    proj_rot = (axis * (sub_moment - lever)).sum(-1)
    proj_prism = (axis * sub_force).sum(-1)
    contrib = plan.scale[..., 0] * torch.where(plan.is_rot[..., 0], proj_rot, proj_prism)  # (B, K)
    if plan.identity:
        out.copy_(contrib)
    else:
        out.zero_()
        out.index_add_(1, plan.rows, contrib)
