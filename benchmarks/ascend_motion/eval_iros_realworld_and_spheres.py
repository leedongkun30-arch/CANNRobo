"""Universal Real-World Scene Representations & High-Sphere Clutter Scaling (61 vs 310 spheres).

Head-to-head A/B comparison on Ascend 910B3:
  Arm A: v2-Fast NPU-Native v3-Mega (Baseline)
  Arm B: CubePlan v2 (Unified NPU-Native Algorithm)

Benchmarks:
  1. 3D High-Poly Mesh (25.6k triangles)
  2. 64^3 FP16 Voxel ESDF (262k voxels)
  3. All-5-Types Mixed (Cuboid + Capsule + Cylinder + Voxel + 20k-Mesh)
  4. Cluttered Mesh+Cuboid Grasping — 61 Spheres (No Grasped Object)
  5. Cluttered Mesh+Cuboid Grasping — 310 Spheres (+249 Active Grasped Object Spheres, FetchBench-scale!)
"""
from __future__ import annotations

import copy
from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
import torch
import torch_npu
import trimesh

from curobo import runtime
from curobo._src.geom.types import SceneCfg, Cuboid, Capsule, Cylinder, VoxelGrid, Mesh
from curobo._src.motion.motion_planner import MotionPlanner
from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.pose import Pose
from curobo._src.types.tool_pose import GoalToolPose
from curobo._src.util.config_io import join_path, load_yaml
from curobo._src.util_file import get_robot_configs_path

from run_v2fast_stepwise import install_v2fast_fitter
from triton_v2_cuboid import install_s1_collision
from triton_v2_kinematics import install_s2_kinematics
from triton_v2fast_bspline import install_s2_bspline_v090
from triton_v2fast_costs import install_s3_costs_v090
from triton_v2fast_rnea import install_s3_rnea_v090
from triton_v2fast_timeopt import install_v2fast_timeopt
from v2fast_npu_graph import install_s4_npu_graph_and_lbfgs_v090
from v2_host_accel import install_wave3a_host_accel
from v2_stage1_stage2 import optimize_v2_prm_and_ik
from v2fast_npu_native import (
    patch_timeopt_npu_cfg,
    configure_npu_native_trajopt_settings,
    install_v2fast_npu_native,
    prewarm_ik_lbfgs_graph,
    prewarm_rrt_graphs,
)
from npu_cubeplan import install_cubeplan

ROOT = Path("<WORKSPACE_ROOT>/v2-fast-stepwise-910b3-20261209")
OLD_DIR = ROOT.parent / "fast-prm-pilot120-910b-20261208-CX7yFA"
SRC_DIR = (OLD_DIR / "data/curobo-v0.9.0-timeopt-study").resolve(strict=True)


def make_highpoly_mesh(name, center, radius=0.11, subdivisions=5):
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    verts = np.asarray(m.vertices, dtype=np.float32)
    faces = np.asarray(m.faces, dtype=np.int32)
    return Mesh(
        name=name,
        pose=[center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0],
        vertices=verts.tolist(),
        faces=faces.tolist(),
    ), len(faces)


def make_voxel_esdf(name, center, dev, dims=(0.64, 0.64, 0.64), voxel_size=0.01):
    nx, ny, nz = [int(round(d / voxel_size)) for d in dims]
    xs = (np.arange(nx, dtype=np.float32) - (nx - 1) * 0.5) * voxel_size
    ys = (np.arange(ny, dtype=np.float32) - (ny - 1) * 0.5) * voxel_size
    zs = (np.arange(nz, dtype=np.float32) - (nz - 1) * 0.5) * voxel_size
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    qx = np.abs(gx) - 0.09
    qy = np.abs(gy) - 0.09
    qz = np.abs(gz) - 0.20
    out_d = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
    in_d = np.minimum(np.maximum(np.maximum(qx, qy), qz), 0.0)
    feat = torch.tensor(out_d + in_d, dtype=torch.float16, device=dev)
    return VoxelGrid(
        name=name,
        pose=[center[0], center[1], center[2], 1.0, 0.0, 0.0, 0.0],
        dims=list(dims),
        voxel_size=voxel_size,
        feature_tensor=feat,
        feature_dtype=torch.float16,
    )


def make_franka_robot_cfg(extra_attached_spheres: int = 4):
    robot_dict = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    rc = copy.deepcopy(robot_dict["robot_cfg"])
    rc["kinematics"]["extra_collision_spheres"]["attached_object"] = int(extra_attached_spheres)
    return {"robot_cfg": rc}


def activate_attached_spheres(planner, n_active: int):
    """Fill attached_object sphere slots with realistic active grasped-object spheres (radius > 0)."""
    if n_active <= 0:
        return
    # Build a compact 0.06m grasped object grid in front of panda_hand (z in [0.105, 0.165])
    xs = np.linspace(-0.025, 0.025, 6, dtype=np.float32)
    ys = np.linspace(-0.025, 0.025, 6, dtype=np.float32)
    zs = np.linspace(0.11, 0.16, 7, dtype=np.float32)
    pts = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)[:n_active]
    sph_t = torch.zeros((n_active, 4), device=planner.device_cfg.device, dtype=torch.float32)
    sph_t[:, :3] = torch.from_numpy(pts).to(planner.device_cfg.device)
    sph_t[:, 3] = 0.012
    # Apply to kinematics and all rollouts' kinematics_config.link_spheres
    seen = set()
    kin_list = [planner.kinematics]
    for solver in (planner.ik_solver, planner.trajopt_solver):
        if hasattr(solver, "kinematics"):
            kin_list.append(solver.kinematics)
        core = getattr(solver, "core", None)
        if core is not None:
            for ro in [getattr(core, "metrics_rollout", None)] + list(getattr(core, "additional_metrics_rollouts", {}).values()) + list(getattr(core, "optimizer_rollouts", [])):
                if ro is not None and hasattr(ro, "transition_model") and hasattr(ro.transition_model, "robot_model"):
                    kin_list.append(ro.transition_model.robot_model)
    for k in kin_list:
        if k is None or id(k) in seen:
            continue
        seen.add(id(k))
        kcfg = getattr(k, "kinematics_config", None) or getattr(getattr(k, "config", None), "kinematics_config", None)
        if kcfg is None:
            continue
        idx = kcfg.get_sphere_index_from_link_name("attached_object")
        if idx is not None and len(idx) >= n_active:
            if kcfg.link_spheres.ndim == 3:
                kcfg.link_spheres[:, idx[:n_active]] = sph_t.unsqueeze(0)
            else:
                kcfg.link_spheres[idx[:n_active]] = sph_t


def eval_arm(label, arm_name, robot_cfg, scene_cfg, cache_cfg, goals_list, n_active_attached, dev, device_cfg):
    sync = lambda: torch.npu.synchronize(dev)
    use_cubeplan = arm_name.startswith("cubeplan")
    inner_iters = 12 if use_cubeplan else 20
    max_iters = 48 if use_cubeplan else 50
    esc_thr = 3

    with ExitStack() as rstack:
        with install_v2fast_fitter(SRC_DIR, OLD_DIR, enable_graph=True):
            cfg = MotionPlannerCfg.create(
                robot=robot_cfg,
                scene_model=scene_cfg,
                device_cfg=device_cfg,
                collision_cache=cache_cfg,
                use_cuda_graph=True,
                enable_timeopt=True,
                fit_graph_seed_to_bspline=True,
                graph_planner_algorithm="rrt",
                num_trajopt_seeds=4,
                num_ik_seeds=32,
                store_debug=False,
            )
            configure_npu_native_trajopt_settings(
                cfg, inner_iters=inner_iters, check_interval=inner_iters, max_iters=max_iters
            )
            planner = MotionPlanner(cfg)

        rstack.enter_context(install_v2fast_timeopt(
            planner.trajopt_solver, scale=0.95, enable_triton_band=True,
            enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=True,
        ))
        optimize_v2_prm_and_ik(planner)
        ts = planner.trajopt_solver
        rstack.enter_context(install_v2fast_npu_native(
            ts, planner=planner, finetune_attempts=0, finetune_iters=(2 * inner_iters) if use_cubeplan else inner_iters,
            lazy_finetune=True, enable_unified_graphs=True, enable_unified_preopt=True,
            enable_post_accel=True, opt_activation_add_m=0.007, enable_analytic_linfit=True,
            disable_event_timers=True, self_coll_ktop_cap=64,
            escalate_attempt_threshold=esc_thr, enable_rrt_accel=True, decouple_opt_rnea=False,
        ))
        if n_active_attached > 0:
            activate_attached_spheres(planner, n_active_attached)

        cp_ctx = None
        if use_cubeplan:
            cp_ctx = rstack.enter_context(install_cubeplan(
                planner,
                enable_homotopy_shortlist=True,
                enable_fused_fastcertify=True,
                enable_fastcertify_on_prm=True,
                enable_cube_prm=True,
                enable_chomp_lbfgs=True,
                chomp_alpha=0.65,
            ))
            if n_active_attached > 0:
                # Propagate active spheres to ALL certifier rollouts (cert1 and cert4)
                kcfg0 = planner.kinematics.kinematics_config
                idx0 = kcfg0.get_sphere_index_from_link_name("attached_object")
                for ir_c in getattr(cp_ctx["certifier"], "all_irs", [cp_ctx["certifier"].ir1]):
                    kcfg1 = ir_c.transition_model.robot_model.kinematics_config
                    idx1 = kcfg1.get_sphere_index_from_link_name("attached_object")
                    if kcfg1.link_spheres.ndim == 3:
                        kcfg1.link_spheres[:, idx1] = kcfg0.link_spheres[:, idx0]
                    else:
                        kcfg1.link_spheres[idx1] = kcfg0.link_spheres[idx0]

        tot_sph = int(planner.kinematics.total_spheres)
        q_start = torch.tensor([[0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]], device=dev, dtype=torch.float32)
        js_start = JointState.from_position(q_start, joint_names=planner.joint_names)
        ee_link = planner.tool_frames[0]
        gt0 = GoalToolPose.from_poses({ee_link: Pose.from_list(goals_list[0], device_cfg)}, ordered_tool_frames=planner.tool_frames)

        # Warmup both TrajOpt and FastCertify graphs
        if cp_ctx is not None:
            cp_ctx["state"]["bypass_enabled"] = False
        ts._npu_native_force_escalation = True
        planner.plan_pose(gt0, js_start, max_attempts=5, enable_graph_attempt=1)
        ts._npu_native_force_escalation = False
        prewarm_ik_lbfgs_graph(planner, lambda: planner.plan_pose(gt0, js_start, max_attempts=5, enable_graph_attempt=1))
        for _ in range(3):
            planner.plan_pose(gt0, js_start, max_attempts=5, enable_graph_attempt=1)
        prewarm_rrt_graphs(planner)
        if cp_ctx is not None:
            cp_ctx["state"]["bypass_enabled"] = True
            cp_ctx["state"]["force_eval_seed"] = True
            for _ in range(4):
                planner.plan_pose(gt0, js_start, max_attempts=5, enable_graph_attempt=1)
            cp_ctx["state"]["force_eval_seed"] = False
            for k in cp_ctx["shortlist"].stats:
                cp_ctx["shortlist"].stats[k] = 0.0 if k.endswith("_ms") else 0
            for k in cp_ctx["cube_prm"].stats:
                cp_ctx["cube_prm"].stats[k] = 0.0 if k.endswith("_ms") else 0
            cp_ctx["state"]["bypass_attempts"] = 0
            cp_ctx["state"]["bypass_successes"] = 0
            cp_ctx["state"]["bypass_total_ms"] = 0.0
        sync()
        planner.reset_seed()
        if cp_ctx is not None and cp_ctx["cube_prm"] is not None:
            cp_ctx["cube_prm"]._call_counter = 0

        times = []
        ok_cnt = 0
        pos_errs = []
        rot_errs = []
        cur_js = js_start
        for idx, gp in enumerate(goals_list):
            torch.manual_seed(2)
            gt = GoalToolPose.from_poses({ee_link: Pose.from_list(gp, device_cfg)}, ordered_tool_frames=planner.tool_frames)
            sync()
            t0 = perf_counter()
            res = planner.plan_pose(gt, cur_js, max_attempts=10, enable_graph_attempt=1)
            sync()
            dt = (perf_counter() - t0) * 1000.0
            ok = bool(res is not None and res.success.view(-1)[0].item())
            ok_cnt += int(ok)
            times.append(dt)
            pe = float(res.position_error.view(-1)[0].item()) * 1e3 if (res is not None and res.position_error is not None) else -1.0
            re = math.degrees(float(res.rotation_error.view(-1)[0].item())) if (res is not None and res.rotation_error is not None) else -1.0
            pos_errs.append(pe)
            rot_errs.append(re)
            if ok and res.interpolated_trajectory is not None:
                n_steps = int(res.interpolated_last_tstep.view(-1)[0].item())
                pos_end = res.interpolated_trajectory.position.reshape(-1, res.interpolated_trajectory.position.shape[-1])[n_steps - 1 : n_steps, : len(js_start.joint_names)].contiguous()
                cur_js = JointState.from_position(pos_end, joint_names=js_start.joint_names)

        out = {
            "scene": label,
            "arm": arm_name,
            "spheres": tot_sph,
            "ok": ok_cnt,
            "count": len(goals_list),
            "p50_ms": round(statistics.median(times), 2),
            "mean_ms": round(statistics.mean(times), 2),
            "max_ms": round(max(times), 2),
            "max_pos_err_mm": round(max(pos_errs), 2),
            "max_rot_err_deg": round(max(rot_errs), 2),
            "times": [round(t, 2) for t in times],
        }
        if cp_ctx is not None:
            out["fastcertify"] = {
                "att": cp_ctx["state"]["bypass_attempts"],
                "succ": cp_ctx["state"]["bypass_successes"],
                "avg_ms": round(cp_ctx["state"]["bypass_total_ms"] / max(cp_ctx["state"]["bypass_attempts"], 1), 2),
            }
            out["cube_prm"] = dict(cp_ctx["cube_prm"].stats)
        print(
            f"  [{label:36s} | {arm_name:11s} | {tot_sph:3d} sph] "
            f"ok={ok_cnt}/{len(goals_list)} p50={out['p50_ms']:6.2f}ms mean={out['mean_ms']:6.2f}ms "
            f"max={out['max_ms']:6.2f}ms pos<={out['max_pos_err_mm']:.2f}mm",
            flush=True,
        )
        return out


def main():
    runtime.torch_compile = False
    runtime.cuda_graphs = True
    dev = torch.device("npu:0")
    device_cfg = DeviceCfg(device=dev, dtype=torch.float32)

    goals = [
        [0.45,  0.30, 0.42, 0.0, 1.0, 0.0, 0.0],
        [0.45, -0.30, 0.42, 0.0, 1.0, 0.0, 0.0],
        [0.50,  0.25, 0.55, 0.0, 1.0, 0.0, 0.0],
        [0.50, -0.25, 0.55, 0.0, 1.0, 0.0, 0.0],
        [0.42,  0.32, 0.35, 0.0, 1.0, 0.0, 0.0],
        [0.42, -0.32, 0.35, 0.0, 1.0, 0.0, 0.0],
        [0.55,  0.20, 0.48, 0.0, 1.0, 0.0, 0.0],
        [0.55, -0.20, 0.48, 0.0, 1.0, 0.0, 0.0],
    ]

    m1, nf1 = make_highpoly_mesh("mesh_obs_1", [0.46, 0.0, 0.42], radius=0.11, subdivisions=5)
    m2, nf2 = make_highpoly_mesh("mesh_obs_2", [0.46, 0.0, 0.16], radius=0.09, subdivisions=4)
    sc_mesh = SceneCfg(mesh=[m1, m2])
    sc_vox = SceneCfg(voxel=[make_voxel_esdf("esdf_pillar", [0.46, 0.0, 0.35], dev)])
    sc_all5 = SceneCfg(
        cuboid=[Cuboid(name="table", pose=[0.5, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0], dims=[1.2, 1.2, 0.1])],
        capsule=[Capsule(name="cap_bar", pose=[0.46, 0.0, 0.68, 1.0, 0.0, 0.0, 0.0], radius=0.04, base=[0.0, -0.15, 0.0], tip=[0.0, 0.15, 0.0])],
        cylinder=[Cylinder(name="cyl_post", pose=[0.65, 0.18, 0.30, 1.0, 0.0, 0.0, 0.0], radius=0.05, height=0.50)],
        voxel=[make_voxel_esdf("esdf_box", [0.46, 0.0, 0.32], dev, dims=(0.48, 0.48, 0.48), voxel_size=0.015)],
        mesh=[make_highpoly_mesh("mesh_sphere", [0.35, -0.12, 0.25], radius=0.07, subdivisions=5)[0]],
    )
    sc_clutter = SceneCfg(
        cuboid=[
            Cuboid(name="table", pose=[0.5, 0.0, -0.05, 1.0, 0.0, 0.0, 0.0], dims=[1.2, 1.2, 0.1]),
            Cuboid(name="pillar_l", pose=[0.44, 0.08, 0.32, 1.0, 0.0, 0.0, 0.0], dims=[0.10, 0.06, 0.36]),
            Cuboid(name="pillar_r", pose=[0.44, -0.08, 0.32, 1.0, 0.0, 0.0, 0.0], dims=[0.10, 0.06, 0.36]),
        ],
        mesh=[m1, m2],
    )

    cases = [
        (f"3D Mesh ({nf1 + nf2} tris)", make_franka_robot_cfg(4), sc_mesh, {"obb": 8, "mesh": 4}, 0),
        ("64^3 FP16 Voxel ESDF (262k)", make_franka_robot_cfg(4), sc_vox, {"obb": 8, "voxel": 2}, 0),
        ("All-5-Types Mixed (Mesh+Vox+...)", make_franka_robot_cfg(4), sc_all5, {"obb": 8, "capsule": 4, "cylinder": 4, "voxel": 2, "mesh": 4}, 0),
        ("Clutter Mesh+OBB (61 spheres)", make_franka_robot_cfg(4), sc_clutter, {"obb": 16, "mesh": 4}, 0),
        ("Clutter Mesh+OBB (310 spheres)", make_franka_robot_cfg(253), sc_clutter, {"obb": 16, "mesh": 4}, 249),
    ]

    import sys
    only_310 = "--only-310" in sys.argv
    only_cubeplan = "--only-cubeplan" in sys.argv
    out_name = "cubeplan_v2_realworld_and_spheres.json"
    for i_a, a in enumerate(sys.argv):
        if a == "--out-name" and i_a + 1 < len(sys.argv):
            out_name = sys.argv[i_a + 1]
    if only_310:
        cases = [cases[-1]]
    arms = ("cubeplan_v7",) if only_cubeplan else ("v3_mega", "cubeplan_v7")

    results = []
    with ExitStack() as outer:
        outer.enter_context(install_s1_collision(enable_batch_world=True))
        outer.enter_context(install_s2_kinematics())
        outer.enter_context(install_s2_bspline_v090())
        outer.enter_context(install_s3_costs_v090())
        outer.enter_context(install_s3_rnea_v090())
        outer.enter_context(install_s4_npu_graph_and_lbfgs_v090(enable_graph=True, enable_triton_lbfgs=True))
        outer.enter_context(install_wave3a_host_accel())
        outer.enter_context(patch_timeopt_npu_cfg(255, 8))

        for label, rcfg, scfg, ccfg, n_act in cases:
            for arm in arms:
                r = eval_arm(label, arm, rcfg, scfg, ccfg, goals, n_act, dev, device_cfg)
                results.append(r)
                torch.npu.empty_cache()

    out_path = ROOT / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSAVED: {out_path}", flush=True)


if __name__ == "__main__":
    main()
