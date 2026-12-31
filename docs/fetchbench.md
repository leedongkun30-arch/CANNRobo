# FetchBench 用例作为测试集

把 [FetchBench（CoRL 2024）](https://github.com/princeton-vl/FetchBench-CORL2024) 的 100 个
benchmark 用例接进本仓库，用来在**真实复杂场景**下验碰撞 + 网格 SDF 这条链路。
论文：<https://arxiv.org/abs/2406.11793>。

## 为什么这个基准合适

- **机器人是 Franka Panda**——和本仓库 golden 数据用的同一个，机器人侧不用改任何东西。
- 场景是 Infinigen 程序化生成的货架 / 抽屉 / 柜子 / 桌面，**凹面、密集、几十个碰撞体**，
  比我们自造的"长方体 + icosphere + torus"难得多。
- 上游自己就用 cuRobo 做运动规划（`fetch_mesh_curobo.py`），所以场景到 `WorldConfig`
  的映射有现成参照。

## 规模

| | |
|---|---|
| 用例 | **100** 个（`benchmark_eval`） |
| 场景家族 | **13** 类（CellShelfDesk / DrawerShelf / LargeShelf / LayerShelf / LargeShelfDesk / RoundTable / DeskWall / SingleDoorCabinetDesk / Desk / DoubleDoorCabinet / Drawer / EketShelf / TriangleShelfDesk） |
| 每用例任务 | **60** 个（一个任务 = 一组物体摆放 + 一个目标物体） |
| 合计 | **6000** 个 fetch 任务 |

## ⚠️ 用例不是自包含的：许可边界

上游仓库（BSD-3-Clause）里 `config/scene/benchmark_eval/*.yaml` **只有索引**——场景工厂路径
加任务数，三行。真正的几何在它单独分发的 `asset_release.zip` 里（Google Drive，手动下载），
而那个包中的物体与抓取来自 **Acronym 数据集，许可是 CC BY-NC 4.0（非商用）**。

所以分工是：

| 东西 | 在哪 | 为什么 |
|---|---|---|
| 用例索引（100 条） | `tests/data/fetchbench_cases.json`，**入库** | BSD-3 的元数据，10 KB |
| 场景几何 / 物体网格 / 抓取位姿 | 使用者自己下 `asset_release.zip` | CC BY-NC 4.0，**不能**随 Apache-2.0 的本仓库分发 |
| 合成后的可跑清单 | `golden/fetchbench/`（已在 `.gitignore`） | 同上 |

## 怎么用

1. 从上游 README 给的链接下 `asset_release.zip` 并解压（解压后应含 `Task/` 与
   `benchmark_scenes/`）。
2. 提取：

```bash
python tools/fetchbench_extract.py --asset-path /path/to/asset_release --out golden/fetchbench
```

先拿一两个用例试：

```bash
python tools/fetchbench_extract.py --asset-path ... --out golden/fetchbench --family EketShelf --limit 2
```

3. 跑测试（清单不在时整组跳过）：

```bash
pytest tests/test_fetchbench.py                       # mps / cpu
CANNROBO_DEVICE=npu pytest tests/test_fetchbench.py # 昇腾
CANNROBO_FETCHBENCH=/elsewhere/manifest.json pytest tests/test_fetchbench.py
```

## 测什么，以及为什么不测规划成功率

这一组**不**断言"规划成功"。FetchBench 是用来**暴露方法失败**的基准——它报的是成功率，
没有"必须通过"的判据；拿它当 pass/fail 会把一个基准变成一个随环境飘的测试。

有确定 oracle 的是另一件事：**同一个场景、同一批查询球，cpu 上的上游 Warp 与加速设备
（mps / npu）必须给出同样的碰撞距离与梯度**。所以这里把 FetchBench 的场景当
**输入复杂度**用，判据和 `tests/test_warp_ref_mesh.py` 一致（`rtol/atol = 2e-4`）。

规划成功率那类评测属于 `tools/` 下的基准脚本，不属于 pytest。

## 三个必须复刻的约定

弄错任何一个，几何就是错的，而且错得"看起来像能跑"。都是从上游代码读出来的，不是猜的：

1. **场景网格是 Y-up 的。** 上游 `load_scene_asset` 左乘
   `[[1,0,0],[0,0,-1],[0,1,0]]` 转成 Z-up。提取工具把这个变换**烤进导出的 `.obj`**，
   所以清单里的网格已经是 Z-up，位姿直接用，测试侧不再做任何坐标变换。
2. **四元数顺序。** IsaacGym / FetchBench 存 `xyzw`，cuRobo 要 `wxyz`
   （上游自己也在 `fetch_mesh_curobo.py` 里做这个搬移）。提取时就搬好，清单里一律 `wxyz`。
3. **`grasp_poses.npy` 要右乘一个绕 Z 的 90° 旋转**（`.h5` 那一支不用）——见
   `load_object_asset`。

## 资产包布局（提取工具依赖的）

来源：`InfiniGym/isaacgymenvs/tasks/fetch/utils/load_utils.py`。

```
ASSET_PATH/
  Task/<scene_dir>/                 # scene_dir 见索引，如 benchmark_eval/EketShelf/EketShelfSceneFactory_18
    asset_config.json               # robot / scene / object / combo / camera 各自的 asset_root
    rearrange_config.npz            # robot_pose, scene_pose, object_poses, camera_poses, object_labels
    task_config.npz                 # task_init_state (T, actors, 13), task_obj_index, task_obj_label, task_camera_pose
  benchmark_scenes/<Type>/assets/scene_<idx>/
    metadata.npy                    # 该场景的 .obj 文件名列表
    <name>.obj ...  support.json  collider.json  robot_cam_config.npy  asset.urdf
  <object asset_root>/
    metadata.npy  stable_poses.npy  grasp_poses.h5|npy  isaac_label_*.npy  + 网格
```

`task_init_state` 里 actor 的顺序同上游 `_create_envs`：**robot, scene, table, objects…**，
所以物体的根状态从 `actors - len(objects)` 开始。**60 个任务是存下来的，不是运行时采样的**
——这点对可复现的测试集很关键（我一开始以为是 RNG 采样，查 `_create_env_tasks` 才确认）。

## 没做的

- **提取工具只在合成资产包上验过。** 我没有 `asset_release.zip`（Google Drive 手动下载），
  所以按上面那份布局造了一棵合成资产树来验整条链：转换器 → 清单 → 测试 → cpu/mps parity
  全过，Y-up→Z-up 与 `xyzw→wxyz` 都用几何断言核过（`0.8/0.05/0.6` 的盒子转出来是
  `0.8/0.6/0.05`）。**真资产上第一次跑可能还要调**，尤其是
  `object_config` 的 `asset_root` 是绝对路径还是相对 `ASSET_PATH`（工具两种都接）、
  以及物体目录里网格文件的实际命名（工具按 `*.obj` / `*.stl` / `*.ply` 找第一个）。
- **抓取位姿提出来了但测试还没用**：清单里有 `objects[].grasps`（`(N,4,4)`）与
  `grasp_success`，可以直接喂 IK / 运动规划，但那属于"成功率评测"，见上。
- **没有把 `support.json` / `collider.json` / 相机位姿**提进清单——当前这组 parity 不需要。
- 桌面（`table`）在 FetchBench 里是一个单独的 actor，尺寸来自 `table_asset[i]['dim']`
  （运行时配置而非资产文件），所以**清单里没有桌面**；当前场景网格已含支撑结构，
  parity 不受影响，但做规划评测时要把它补上。
