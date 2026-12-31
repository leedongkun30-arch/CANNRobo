# SPDX-License-Identifier: Apache-2.0
"""把 FetchBench（CoRL 2024）的 100 个 benchmark 用例提取成本仓库可跑的测试集。

上游：https://github.com/princeton-vl/FetchBench-CORL2024（BSD-3-Clause，
(c) 2024 Princeton Vision & Learning Lab），论文 https://arxiv.org/abs/2406.11793 。

## 为什么需要这个工具（而不是直接把用例放进仓库）

用例**不是自包含的**。仓库里 ``config/scene/benchmark_eval/*.yaml`` 只有 100 行索引
（场景工厂路径 + 任务数），真正的场景几何、物体网格、抓取位姿都在它单独分发的
``asset_release.zip`` 里，需要手动从 Google Drive 下载。而且那个包里的物体与抓取来自
**Acronym 数据集，许可是 CC BY-NC 4.0（非商用）**——所以它不能随本仓库（Apache-2.0）分发。

因此分工是：索引进仓库（``tests/data/fetchbench_cases.json``，BSD-3 的元数据，很小），
几何由使用者自己下载，这个工具把两者合成一份自包含的清单。

## 资产包的布局（从上游代码读出来的，不是猜的）

``InfiniGym/isaacgymenvs/tasks/fetch/utils/load_utils.py``：

```
ASSET_PATH/
  Task/<scene_dir>/                     # scene_dir 见索引，如 benchmark_eval/EketShelf/EketShelfSceneFactory_18
    asset_config.json                   # robot/scene/object/combo/camera 各自的 asset_root + urdf_file
    rearrange_config.npz                # robot_pose, scene_pose, object_poses, camera_poses, object_labels
    task_config.npz                     # task_init_state, task_obj_index, task_obj_label, task_camera_pose
  benchmark_scenes/<Type>/assets/scene_<idx>/
    metadata.npy                        # 该场景的 .obj 文件名列表
    <name>.obj ...                      # 碰撞体网格
    support.json  collider.json  robot_cam_config.npy  asset.urdf
  <object asset_root>/
    metadata.npy  stable_poses.npy  grasp_poses.h5|npy  isaac_label_*.npy  + 网格
```

## 三个必须复刻的约定（弄错了几何就是错的）

1. **场景网格是 Y-up 的**，上游在 ``load_scene_asset`` 里左乘
   ``[[1,0,0],[0,0,-1],[0,1,0]]`` 转成 Z-up。本工具把这个变换**烤进导出的 .obj**，
   所以清单里的网格已经是 Z-up，位姿直接用。
2. **四元数顺序**：IsaacGym / FetchBench 存的是 ``xyzw``，cuRobo 要 ``wxyz``
   （上游自己也在 ``fetch_mesh_curobo.py`` 里做这个搬移）。
3. ``grasp_poses.npy`` 这一支还要右乘一个绕 Z 的 90° 旋转（``.h5`` 那一支不用）——
   见 ``load_object_asset``。本工具照抄。

## 输出

``<out>/manifest.json`` + ``<out>/meshes/*.obj``。清单是**自包含**的：位姿都在机器人基座系，
网格是相对 ``<out>`` 的路径，不依赖 ``ASSET_PATH``，也不依赖 cuRobo 的 assets 目录。

用法::

    python tools/fetchbench_extract.py --asset-path /path/to/asset_release --out golden/fetchbench
    python tools/fetchbench_extract.py --asset-path ... --out ... --family EketShelf --limit 2

然后 ``tests/test_fetchbench.py`` 会自动发现 ``--out`` 指向的清单（或用
``CANNROBO_FETCHBENCH`` 指定），没有清单时整组跳过。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

#: 上游 ``load_scene_asset`` 对场景网格做的 Y-up → Z-up 变换。
_Y_UP_TO_Z_UP = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))

#: ``grasp_poses.npy`` 分支要右乘的旋转（``load_object_asset``）。
_NPY_GRASP_FIX = (
    (0.0, -1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 1.0),
)


def _xyzw_to_wxyz(q):
    """IsaacGym 的 ``xyzw`` → cuRobo 的 ``wxyz``。"""
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def _load_npy(path, allow_pickle=False):
    import numpy as np

    if not path.exists():
        raise FileNotFoundError(path)
    return np.load(path, allow_pickle=allow_pickle)


def _scene_mesh_paths(scene_root):
    """``metadata.npy`` 列出的 ``.obj``，按上游顺序。"""
    names = _load_npy(scene_root / "metadata.npy")
    return [scene_root / f"{n!s}.obj" for n in names.tolist()]


def _export_mesh(src, out_meshes, apply_y_up_fix):
    """把一个网格导出到 ``out_meshes``，必要时烤进 Y-up → Z-up；返回相对路径。

    按源路径 + 是否变换做内容无关的去重（同一个 .obj 在多个用例里会重复出现）。
    """
    import numpy as np
    import trimesh

    tag = hashlib.sha256(f"{src}|{int(apply_y_up_fix)}".encode()).hexdigest()[:16]
    dst = out_meshes / f"{src.stem}_{tag}.obj"
    rel = f"meshes/{dst.name}"
    if dst.exists():
        return rel

    loaded = trimesh.load_mesh(str(src))
    if isinstance(loaded, trimesh.Trimesh):
        meshes = [loaded]
    else:
        meshes = list(loaded.geometry.values())
    merged = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    if apply_y_up_fix:
        transform = np.eye(4)
        transform[:3, :3] = np.asarray(_Y_UP_TO_Z_UP, dtype=np.float64)
        merged = merged.copy()
        merged.apply_transform(transform)
    merged.export(str(dst))
    return rel


def _object_mesh_path(asset_root):
    """物体资产目录里的网格文件。上游用 urdf 引用，这里直接找同目录的网格。"""
    for pattern in ("*.obj", "*.stl", "*.ply"):
        hits = sorted(asset_root.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{asset_root} 下找不到 .obj/.stl/.ply")


def _grasp_poses(asset_root):
    """返回 ``(N, 4, 4)`` 的抓取位姿与成功标志；没有抓取数据时返回 ``(None, None)``。"""
    import numpy as np

    h5 = asset_root / "grasp_poses.h5"
    npy = asset_root / "grasp_poses.npy"
    if h5.exists():
        try:
            import h5py
        except ImportError:  # pragma: no cover - 取决于环境
            return None, None
        with h5py.File(str(h5), "r") as handle:
            poses = np.array(handle["grasps/transforms"])
            success = np.array(handle["grasps/qualities/flex/object_in_gripper"])
        return poses, success
    if npy.exists():
        poses = np.array(np.load(npy, allow_pickle=True).tolist())
        poses = poses @ np.asarray(_NPY_GRASP_FIX, dtype=poses.dtype)
        return poses, np.ones((len(poses),), dtype="float32")
    return None, None


def _extract_case(case, asset_path, out_dir, max_tasks, keep_grasps):
    """提取一个用例。返回清单条目，缺资产时抛 ``FileNotFoundError``。"""
    import numpy as np

    env_dir = asset_path / "Task" / case["scene_dir"]
    config = json.loads((env_dir / "asset_config.json").read_text())
    rearrange = _load_npy(env_dir / "rearrange_config.npz", allow_pickle=True)
    tasks = _load_npy(env_dir / "task_config.npz", allow_pickle=True)

    out_meshes = out_dir / "meshes"
    out_meshes.mkdir(parents=True, exist_ok=True)

    # --- 场景（静态碰撞体）。位姿在世界系，网格已烤成 Z-up ---------------------
    scene_root = pathlib.Path(config["scene_config"]["asset_root"])
    if not scene_root.is_absolute():
        scene_root = asset_path / scene_root
    scene_meshes = [
        _export_mesh(p, out_meshes, apply_y_up_fix=True) for p in _scene_mesh_paths(scene_root)
    ]
    scene_pose = np.asarray(rearrange["scene_pose"])[0]
    robot_pose = np.asarray(rearrange["robot_pose"])[0]

    # --- 物体 ---------------------------------------------------------------
    objects = []
    for entry in config["object_config"]:
        root = pathlib.Path(entry["asset_root"])
        if not root.is_absolute():
            root = asset_path / root
        item = {
            "name": root.name,
            "mesh": _export_mesh(_object_mesh_path(root), out_meshes, apply_y_up_fix=False),
        }
        if keep_grasps:
            poses, success = _grasp_poses(root)
            if poses is not None:
                item["grasps"] = poses.astype("float32").round(6).tolist()
                item["grasp_success"] = success.astype("float32").tolist()
        objects.append(item)

    # --- 任务：每个任务一组物体位姿 + 一个目标物体 -----------------------------
    init_state = np.asarray(tasks["task_init_state"])  # (T, actors, 13)
    obj_index = np.asarray(tasks["task_obj_index"])
    n_tasks = min(int(case["num_tasks"]), len(init_state), max_tasks or len(init_state))
    # actor 顺序同上游 _create_envs：robot, scene, table, objects...
    first_object_actor = init_state.shape[1] - len(objects)
    task_list = []
    for t in range(n_tasks):
        state = init_state[t]
        poses = []
        for j in range(len(objects)):
            row = state[first_object_actor + j]
            poses.append([*[float(v) for v in row[0:3]], *_xyzw_to_wxyz(row[3:7])])
        task_list.append({"object_poses": poses, "target_object": int(obj_index[t])})

    return {
        "name": case["name"],
        "family": case["family"],
        "scene_dir": case["scene_dir"],
        "robot_pose": [*[float(v) for v in robot_pose[0:3]], *_xyzw_to_wxyz(robot_pose[3:7])],
        "scene_pose": [*[float(v) for v in scene_pose[0:3]], *_xyzw_to_wxyz(scene_pose[3:7])],
        "scene_meshes": scene_meshes,
        "objects": objects,
        "tasks": task_list,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asset-path", required=True, help="FetchBench asset_release 的根目录")
    parser.add_argument("--out", required=True, help="输出目录（清单 + 网格）")
    parser.add_argument(
        "--cases",
        default=str(
            pathlib.Path(__file__).resolve().parent.parent / "tests/data/fetchbench_cases.json"
        ),
        help="用例索引 JSON",
    )
    parser.add_argument("--family", action="append", help="只提这些场景家族（可多次给）")
    parser.add_argument("--limit", type=int, help="最多提几个用例")
    parser.add_argument("--max-tasks", type=int, help="每个用例最多提几个任务（默认全部 60）")
    parser.add_argument("--no-grasps", action="store_true", help="不提取抓取位姿（清单会小很多）")
    args = parser.parse_args(argv)

    asset_path = pathlib.Path(args.asset_path).expanduser().resolve()
    if not (asset_path / "Task").is_dir():
        print(
            f"{asset_path} 下没有 Task/ 目录。--asset-path 要指向 FetchBench 的 "
            "asset_release 根目录（解压后含 Task/ 与 benchmark_scenes/）。",
            file=sys.stderr,
        )
        return 2

    index = json.loads(pathlib.Path(args.cases).read_text())
    cases = index["cases"]
    if args.family:
        wanted = set(args.family)
        cases = [c for c in cases if c["family"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print("筛选之后没有用例", file=sys.stderr)
        return 2

    out_dir = pathlib.Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extracted, skipped = [], []
    for case in cases:
        try:
            extracted.append(
                _extract_case(case, asset_path, out_dir, args.max_tasks, not args.no_grasps)
            )
        except (FileNotFoundError, KeyError) as exc:
            skipped.append((case["name"], f"{type(exc).__name__}: {exc}"))
        print(f"\r提取 {len(extracted)}/{len(cases)}（跳过 {len(skipped)}）", end="", flush=True)
    print()

    manifest = {
        "source": index["source"],
        "source_license": index["source_license"],
        "paper": index["paper"],
        "note": (
            "由 tools/fetchbench_extract.py 从 FetchBench 的 asset_release 生成。"
            "网格与抓取位姿源自 FetchBench 的资产包（其中 Acronym 部分 CC BY-NC 4.0），"
            "**不要**把这个目录提交进仓库。"
        ),
        "asset_path": str(asset_path),
        "cases": extracted,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n"
    )
    total_tasks = sum(len(c["tasks"]) for c in extracted)
    meshes = len(list((out_dir / "meshes").glob("*.obj"))) if (out_dir / "meshes").is_dir() else 0
    print(f"写入 {out_dir / 'manifest.json'}")
    print(f"  用例 {len(extracted)} 个、任务 {total_tasks} 个、网格 {meshes} 份")
    if skipped:
        print(f"  跳过 {len(skipped)} 个（资产缺失）：")
        for name, why in skipped[:5]:
            print(f"    {name}: {why}")
        if len(skipped) > 5:
            print(f"    …另外 {len(skipped) - 5} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
