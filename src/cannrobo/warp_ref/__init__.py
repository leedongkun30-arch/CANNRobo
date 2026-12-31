# SPDX-License-Identifier: Apache-2.0
"""上游 cuRobo 中不走 ``backends`` 派发层的 Warp kernel 的纯 torch 等价实现。

Warp 只有 cpu/cuda 两种设备（macOS 上只有 cpu），所以在 MPS/NPU 上凡是 ``wp.launch``
的路径都跑不通。本包为 FK、IK 与 pose 规划路径实际触达的 kernel 提供设备无关、fp32、
按 batch 向量化的 torch 版本，由 :func:`cannrobo.compat.patch_warp_kernels` 在目标
设备不是 cpu/cuda 时注入到上游模块；cpu/cuda 下保持上游 Warp 路径不变。

模块对应关系（上游文件 -> 本包模块）：

- ``geom/transform.py`` 的 ``BatchTransformPose``/``TransformPose``/``PoseInverse``/
  ``QuatToMatrix`` -> :mod:`cannrobo.warp_ref.transform`
- ``cost/wp_tool_pose.py`` 的 ``ToolPoseDistance`` -> :mod:`cannrobo.warp_ref.pose_metric`
- ``cost/wp_cspace_position.py`` 的 ``PositionCSpaceFunction``
  -> :mod:`cannrobo.warp_ref.cspace_position`
- ``optim/util/levenberg_marquardt_step.py`` 的 ``LevenbergMarquardtStep``（tile kernel，
  ``wp.launch_tiled``）-> :mod:`cannrobo.warp_ref.lm_step`

pose 规划（图规划 + 轨迹优化）路径额外触达的 kernel：

- ``trajectory/wp_pose_reference.py`` 的 ``sample_pose_reference``
  -> :mod:`cannrobo.warp_ref.pose_reference`
- ``cost/wp_torch_cspace_dist.py`` 的 ``L2DistFunction`` -> :mod:`cannrobo.warp_ref.cspace_dist`
- ``cost/wp_cspace_state.py`` 的 ``StateCSpaceFunction`` -> :mod:`cannrobo.warp_ref.cspace_state`
- ``geom/collision/wp_autograd.py`` 的 ``SphereObstacleCollision`` /
  ``SweptSphereObstacleCollision``（tile kernel）-> :mod:`cannrobo.warp_ref.scene_collision`
- ``geom/data/data_mesh.py`` 的 ``wp.Mesh`` 构造 / ``wp.mesh_query_point``、
  ``geom/sphere_fit/wp_mesh_query.py`` 的 ``WarpMeshQuery`` -> :mod:`cannrobo.warp_ref.mesh`
  （``TorchMesh``：纯 torch 的最近点 / 三轴射线符号判定；注入清单见该模块 docstring）

数值对齐以本机 Warp CPU 为参考，见 ``tests/test_warp_ref.py``。
"""

from cannrobo.warp_ref.cspace_dist import L2DistFunction
from cannrobo.warp_ref.cspace_position import PositionCSpaceFunction
from cannrobo.warp_ref.cspace_state import StateCSpaceFunction
from cannrobo.warp_ref.lm_step import LevenbergMarquardtStep
from cannrobo.warp_ref.mesh import (
    TorchMesh,
    TorchMeshQuery,
    load_mesh_to_torch,
    mesh_data_post_init,
)
from cannrobo.warp_ref.pose_metric import ToolPoseDistance
from cannrobo.warp_ref.pose_reference import sample_pose_reference
from cannrobo.warp_ref.scene_collision import (
    SphereObstacleCollision,
    SweptSphereObstacleCollision,
)
from cannrobo.warp_ref.transform import (
    BatchTransformPose,
    PoseInverse,
    QuatToMatrix,
    TransformPose,
)

__all__ = [
    "BatchTransformPose",
    "L2DistFunction",
    "LevenbergMarquardtStep",
    "PoseInverse",
    "PositionCSpaceFunction",
    "QuatToMatrix",
    "SphereObstacleCollision",
    "StateCSpaceFunction",
    "SweptSphereObstacleCollision",
    "ToolPoseDistance",
    "TorchMesh",
    "TorchMeshQuery",
    "TransformPose",
    "load_mesh_to_torch",
    "mesh_data_post_init",
    "sample_pose_reference",
]
