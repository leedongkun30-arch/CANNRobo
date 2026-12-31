# 算子清单与进度

上游 commit `8991ec1`。31 个 `launch_*` 函数 + 34 个 Warp kernel。

图例：`todo` 未开始 / `ref` torch_ref 已对齐 golden / `ref(自洽)` 无 golden，自洽或等价验证 /
`metal` Metal 已实现 / `ascendc` AscendC 已实现

**现状（2026-11-12）：** 39 个算子对齐 golden（含 timeopt `sample`、重定时求解器 15 个、逆动力学 4 个），3 个自洽验证，
3 个 legacy 路径未触发。全部在 **cpu 与 mps 上同样通过**。
e2e：FK、单目标 IK、**完整 pose 规划（PRM + 轨迹优化 + 插值）** 在 Mac 的 cpu、mps 上都跑通；
mps 上 0 次 Warp 启动。pose 规划 e2e 默认打开 `enable_timeopt`，并参数化 `enable_inverse_dynamics`，cpu/mps 各 4 项通过。

golden 数据集：`golden/franka_v7`（默认；录制按标量参数组合分桶并去重，173 例，
含带穿透/带梯度的自碰撞与 timeopt）和更早的 `franka_all` / `franka_v4`，都来自 H200、
上游 `8991ec1`，不入库。数值上不可判定的用例列在 `tests/golden_exclusions.json`，每条带理由。

## kinematics(5)— Phase 1 优先

| 函数 | 状态 | 备注 |
|---|---|---|
| `launch_kinematics_forward` | ref | FK，不输出球体 |
| `launch_kinematics_forward_spheres` | ref | FK + 碰撞球体位置 |
| `launch_kinematics_forward_spheres_jacobian` | ref | FK + 球体 + 雅可比 |
| `launch_kinematics_jacobian_backward` | todo | 雅可比反向；golden v4 已录到，待实现 |
| `launch_kinematics_link_wrench_backward` | ref | 需要逆动力学时才用 |

## geometry(2)— Phase 1 优先

| 函数 | 状态 | 备注 |
|---|---|---|
| `self_collision_distance` | ref | 三种 reduction 模式 |
| `self_collision_distance_link_aabb` | ref(自洽) | 无 golden（franka 不走），与精确版自洽 + 闭式用例 |

## optimization(3)— Phase 1 优先

| 函数 | 状态 | 备注 |
|---|---|---|
| `launch_line_search` | ref | Wolfe 条件线搜索 |
| `launch_lbfgs_step` | ref | 重度使用 shuffle + shared memory |
| `launch_lbfgs_compact_step` | ref(自洽) | 无 golden（franka 默认 two-loop），与 two-loop 版等价验证 |

## trajectory(7)— Phase 2

| 函数 | 状态 |
|---|---|
| `launch_bspline_interpolation_forward_kernel` | ref |
| `launch_bspline_interpolation_backward_kernel` | ref |
| `launch_bspline_interpolation_single_dt_kernel` | ref |
| `launch_bspline_time_scaled_dt_kernel` | ref |
| `launch_differentiation_position_forward_kernel` | todo(legacy) |
| `launch_differentiation_position_backward_kernel` | todo(legacy) |
| `launch_integration_acceleration_kernel` | todo(legacy) |

## trajectory_seed_fitter(6)— Phase 2

| 函数 | 状态 |
|---|---|
| `launch_resample_dense_kernel` | ref |
| `launch_initialize_fit_kernel` | ref |
| `launch_required_dt_kernel` | ref |
| `launch_derivative_scale_kernel` | ref |
| `launch_solve_irls_kernel` | ref |
| `launch_accept_candidate_kernel` | ref |

## trajectory_timeopt(2)— Phase 2，不走 proxy，经 sys.modules 注入

| 函数 | 状态 | 备注 |
|---|---|---|
| `sample` | ref | 进度反解 + 样条采样；golden 在公开函数层录（`_launch` 只有裸指针） |
| `interpolate_spline` | ref(自洽) | 首参是 dataclass，快照格式不支持；与 scipy float64 样条和已对齐的 `sample` 自洽 |

## timeopt_solver(15)— IRLS 时间最优重定时，不走 proxy，compat 注入 TimeOptSolver

15 步均有 `ref`，对应 `golden/franka_v8b`。复用上游 host 编排，替换 kernel 启动。
MPS 的整步分派见 `metal/timeopt_solver.py`，性能与回归见 `perf.md` 的 mps 第九轮。

| MPS 路径 | 步骤 |
|---|---|
| Metal | `assemble`、`factor_reduce`、`affine`、`correct_reduce`、`bounds`、`search_bounds`、`search` |
| torch 编排 | `inputs_and_path`、`coefficients_and_seed_bounds`、`prepare`、`factor`、`correct`、`accept`、`output`、`finish` |

## dynamics(4)— 已对齐 golden/franka_v10_dyn（dyn 负载：随机构型直接打算子）

| 函数 | 状态 | 备注 |
|---|---|---|
| `launch_rnea_forward` | ref | tau 误差 ≤2.3e-5；forward_cache 一个抵消元素按理由排除 |
| `launch_rnea_backward` | ref | 含 grad_f_ext、折叠固定 link 的外力投影 |
| `launch_crba_forward` | ref | 质量矩阵 |
| `launch_crba_backward` | ref | 允许非对称上游梯度 |

空间代数工具在 `_spatial.py`。规划路径只触发 rnea_forward，其余三个靠 dyn 负载录到。

## pba(1)— Phase 4，感知建图用

| 函数 | 状态 |
|---|---|
| `launch_pba3d` | todo |

## pose_refiner(5)— Phase 4，位姿标定用，非规划必需

`launch_pose_refiner_count_valid_depth`、`_initialize_state`、`_solve_candidate`、
`_accept_candidate`、`_copy_best_pose` — 全部 todo。

## Warp kernel(34)

不走 `backends` 派发层，分散在这些文件里：

- `cost/`：`wp_cspace_position`、`wp_cspace_state`、`wp_torch_cspace_dist`、
  `warp_bound_util`、`wp_pose_metric`、`cost_tool_pose`、`wp_tool_velocity_limit`
- `geom/`：`wp_collision_common`、`wp_sweep_collision_kernel`、`wp_speed_metric`、
  `wp_mesh_query`、`transform`、`mesh_triangulation`、`data_capsule`、`data_voxel`
- `trajectory/`：`trajectory_interpolation_warp`
- `perception/mapper/`：TSDF、ESDF(JFA)、marching cubes、深度滤波、
  LiDAR 积分、量化 — Phase 4 或直接换方案
- `solver/processor_ik_result`

**已替代（FK + 单目标 IK 路径，`src/cannrobo/warp_ref/`，对照本机 Warp CPU 54 例全过）：**
`geom/transform` 的 `QuatToMatrix` / `PoseInverse` / `BatchTransformPose` / `TransformPose`、
`cost/wp_tool_pose` 的 `goalset_pose_distance`、`cost/wp_cspace_position` 的
`forward_cspace_position`（内联了 `warp_bound_util`）、`optim/util/levenberg_marquardt_step`
的 LM tiled solve；pose 规划路径新增位姿参考 SLERP、L2 距离、cspace 状态代价、场景碰撞 /
扫掠碰撞 / 速度度量（解析 SDF：长方体/胶囊/圆柱）；**三角网格障碍**（`warp_ref/mesh.py`，逐条复现
Warp `mesh_query_point` 的 Ericson 最近点 + 三轴射线投票符号，含 sphere_fit 的三个 mesh kernel）。
体素障碍仍 NotImplementedError。共 122 例对照 Warp CPU 通过。

其中 **LM tiled solve 在 mps 与 npu 上各有一个自定义 kernel**（`metal/lm_solve.py` /
`pypto/lm_solve.py`，同一个分解：分解 + 两次回代 + 收尾合成一个）。torch 路径仍是
`d > 8` 与两个开关关掉时的退路，两边都跑过 e2e。

**注意：** `warp.config.enable_cpu_blocks` 默认 False，Warp CPU 的 tiled launch 只跑 lane 0，
上游碰撞 tile kernel 靠 lane 跨步——不打开的话 cpu 上碰撞代价会静默漏检。cpu 目标在 install 时打开。

**实测（Mac）：** Warp 1.19 在 macOS 只有 `cpu` 设备，且 `wp.from_torch` 不接受 mps 张量。
所以 CPU 路径可以直接用上游 Warp；**MPS 路径必须用 torch 改写**，本机的 Warp CPU 实现
正好可以当对照 oracle。改写放在 `src/cannrobo/warp_ref/`，仅在非 cpu/cuda 设备时由
`compat` 注入。昇腾同理。`perception/` 可以整体跳过。
