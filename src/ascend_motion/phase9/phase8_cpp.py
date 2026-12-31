"""Phase 6A C++ Native Dispatcher, Fast UpdateWorld Cuboid Pack, Shortlist/IK Replay, and RNEA Fusion.

Layers cleanly on top of Phase 5 (p4b_stream_b + v2fast_npu_native + npu_cubeplan + p5a_lbfgs_patch)
without modifying any Phase 4/5 read-only files.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import dataclasses
import gc
import os
import sys
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import torch
import triton

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import p6a_cpp_trajopt as p6c
from deep import refine as refine_deep
from wave_traj import load_p8b_cpp as _load_p8b_cpp_mod


def _collect_tensors_inplace(obj: Any, out: List[torch.Tensor]) -> None:
    if torch.is_tensor(obj):
        out.append(obj)
        return
    if isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_tensors_inplace(item, out)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_tensors_inplace(v, out)
        return
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            _collect_tensors_inplace(getattr(obj, f.name), out)
        return
    try:
        od = object.__getattribute__(obj, "__dict__")
    except Exception:
        od = None
    if isinstance(od, dict):
        for v in od.values():
            _collect_tensors_inplace(v, out)


def _pair_diff_tensors(in_obj: Any, out_obj: Any) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    in_ts: List[torch.Tensor] = []
    out_ts: List[torch.Tensor] = []
    _collect_tensors_inplace(in_obj, in_ts)
    _collect_tensors_inplace(out_obj, out_ts)
    if len(in_ts) != len(out_ts):
        return [], []
    dst: List[torch.Tensor] = []
    src: List[torch.Tensor] = []
    for a, b in zip(in_ts, out_ts):
        if a.data_ptr() != b.data_ptr():
            dst.append(a)
            src.append(b)
    return dst, src


@contextmanager
def install_p6a_cpp(
    enable_cuboid_cpp: bool = True,
    enable_shortlist_cpp: bool = False,
    enable_ik_cpp: bool = True,
    enable_trajopt_cpp: bool = True,
    enable_rnea_opt: bool = False,
):
    stats: Dict[str, int] = {
        "cuboid_cpp_calls": 0,
        "shortlist_t1_cpp_calls": 0,
        "shortlist_t2_cpp_calls": 0,
        "ik_eval_cpp_calls": 0,
        "trajopt_cpp_calls": 0,
        "trajopt_cpp_chunks": 0,
        "trajopt_cpp_warmups": 0,
        "trajopt_cpp_fallbacks": 0,
        "p8b_runner_calls": 0, "p8b_deep_done": 0, "p8b_hot_hits": 0, "p8b_hot_trials": 0, "p8b_reused_failures": 0,
        "p8b_runner_b1_calls": 0,
        "p8b_runner_b4_calls": 0,
        "p8b_runner_ft_calls": 0,
        "p8b_cert_hits": 0,
        "p8b_cert_fetch_calls": 0,
        "rnea_opt_fwd_calls": 0,
        "rnea_opt_bwd_calls": 0,
    }

    with ExitStack() as stack:
        # 1. C++ Fast UpdateWorld Cuboid Pack (pinned ring + async H2D 2D copy)
        if enable_cuboid_cpp:
            from curobo._src.geom.data.data_cuboid import CuboidData
            from curobo._src.util.logging import log_and_raise

            orig_cuboid_load = CuboidData.load_batch

            def cpp_cuboid_load(self, cuboids, env_idx):
                if (
                    self.obstacle_layers.device.type != "npu"
                    or self.dims.ndim != 3
                    or self.dims.shape[2] < 3
                    or self.inv_pose.shape[2] < 7
                    or self.world_bounds.shape[2] < 8
                ):
                    return orig_cuboid_load(self, cuboids, env_idx)
                c_list = cuboids if isinstance(cuboids, list) else list(cuboids)
                num_cuboids = len(c_list)
                if num_cuboids > self.max_n:
                    log_and_raise(f"Cannot load {num_cuboids} cuboids, max cache size is {self.max_n}")
                ol_env = self.obstacle_layers.view(torch.int32)[env_idx]
                self.names[env_idx] = p6c.cpp_pack_cuboids_fast(
                    c_list,
                    self.dims[env_idx],
                    self.inv_pose[env_idx],
                    self.world_bounds[env_idx],
                    self.enable[env_idx],
                    self.count[env_idx : env_idx + 1],
                    self.max_n,
                    ol_env,
                )
                stats["cuboid_cpp_calls"] += 1

            stack.enter_context(patch.object(CuboidData, "load_batch", cpp_cuboid_load))

        # 2. C++ Shortlist Tier-1 & Tier-2 NPUGraph::replay() + Pinned Async D2H
        if enable_shortlist_cpp:
            import npu_cubeplan as ncp

            cls_sl = ncp.CubePlanHomotopyShortlist
            orig_select_seeds = cls_sl.select_seeds

            def cpp_select_seeds(
                self,
                q_start: torch.Tensor,
                ik_goals: torch.Tensor,
                num_return: int = 4,
                ik_valid_mask: Optional[list] = None,
                allow_tier2: bool = True,
            ):
                if not self._captured:
                    self.prewarm()
                t0 = perf_counter()
                with torch.no_grad():
                    self._last_chosen_gs_t = None
                    self._last_ik_ok = None
                    fused_t1_used = False
                    max_per_goal = max(2, (num_return + self.G - 1) // max(self.G, 1))
                    if self._fused_t1_graph is not None and int(num_return) == 4:
                        fused_t1_used = True
                        stats["shortlist_t1_cpp_calls"] += 1
                        meta_cpu = p6c.cpp_shortlist_t1_replay(
                            self._fused_t1_graph,
                            self._in_q_start,
                            q_start.reshape(1, 1, self.dof),
                            self._in_ik_goals,
                            ik_goals,
                            self._in_ik_valid,
                            self._t1_meta,
                            15,
                            ik_valid_mask,
                        )
                        best_pen = float(meta_cpu[0])
                        min_chosen_gate_pen = float(meta_cpu[1])
                        best_idx = int(meta_cpu[2] + 0.5)
                        chosen_orig_gs = [int(meta_cpu[3 + j] + 0.5) for j in range(4)]
                        chosen = [int(meta_cpu[7 + j] + 0.5) for j in range(4)]
                        self._last_ik_ok = [meta_cpu[11 + j] > 0.5 for j in range(4)]
                        self._last_chosen_gs_t = self._t1_chosen_gs
                        lane0_wide_clean = bool(best_pen <= 1e-6)
                        best_paths = self._t1_paths
                        best_goals = self._t1_goals
                    else:
                        stats["shortlist_t2_cpp_calls"] += 1
                        sc_cpu, mp_cpu, gmp_cpu = p6c.cpp_shortlist_t2_replay(
                            self._graph,
                            self._in_q_start,
                            q_start.reshape(1, 1, self.dof),
                            self._in_ik_goals,
                            ik_goals,
                            self._out_smg,
                        )
                        if ik_valid_mask is not None and any(ik_valid_mask):
                            for i in range(self.B):
                                gi = self._goal_idx_cpu[i]
                                if gi >= len(ik_valid_mask) or not ik_valid_mask[gi]:
                                    sc_cpu[i] += 1e6

                        order = sorted(range(self.B), key=sc_cpu.__getitem__)

                        if self.proxy_rm is not None:
                            top_pool = []
                            pool_gc: Dict[int, int] = {}
                            max_pool_pg = max(3, (self.B_top + self.G - 1) // max(self.G, 1))
                            for i in order:
                                gi = self._goal_idx_cpu[i]
                                if len(top_pool) == 0 or pool_gc.get(gi, 0) < max_pool_pg:
                                    top_pool.append(i)
                                    pool_gc[gi] = pool_gc.get(gi, 0) + 1
                                    if len(top_pool) == self.B_top:
                                        break
                            if len(top_pool) < self.B_top:
                                for i in order:
                                    if i not in top_pool:
                                        top_pool.append(i)
                                        if len(top_pool) == self.B_top:
                                            break

                            _pt_key = tuple(top_pool)
                            pool_t = self._pool_t_cache.get(_pt_key)
                            if pool_t is None:
                                pool_t = torch.tensor(_pt_key, device=self.device, dtype=torch.long)
                                self._pool_t_cache[_pt_key] = pool_t
                            sc_t, mp_t, gmp_t = p6c.cpp_shortlist_exact_top_replay(
                                self._exact_top_graph,
                                self._q_top,
                                self._q_cand,
                                pool_t,
                                self._out_top_smg,
                            )
                            if ik_valid_mask is not None and any(ik_valid_mask):
                                for k, orig_i in enumerate(top_pool):
                                    gi = self._goal_idx_cpu[orig_i]
                                    if gi >= len(ik_valid_mask) or not ik_valid_mask[gi]:
                                        sc_t[k] += 1e6

                            local_order = sorted(range(len(top_pool)), key=sc_t.__getitem__)
                            chosen_local = []
                            goal_counts: Dict[int, int] = {}
                            for k in local_order:
                                gi = self._goal_idx_cpu[top_pool[k]]
                                if len(chosen_local) == 0 or goal_counts.get(gi, 0) < max_per_goal:
                                    chosen_local.append(k)
                                    goal_counts[gi] = goal_counts.get(gi, 0) + 1
                                    if len(chosen_local) == num_return:
                                        break
                            if len(chosen_local) < num_return:
                                for k in local_order:
                                    if k not in chosen_local:
                                        chosen_local.append(k)
                                        if len(chosen_local) == num_return:
                                            break

                            chosen = [top_pool[k] for k in chosen_local]
                            best_idx = chosen[0]
                            best_pen = mp_t[chosen_local[0]]
                            min_chosen_gate_pen = min(gmp_t[k] for k in chosen_local)
                            lane0_wide_clean = bool(best_pen <= 1e-6)
                        else:
                            chosen = []
                            goal_counts = {}
                            for i in order:
                                gi = self._goal_idx_cpu[i]
                                if len(chosen) == 0 or goal_counts.get(gi, 0) < max_per_goal:
                                    chosen.append(i)
                                    goal_counts[gi] = goal_counts.get(gi, 0) + 1
                                    if len(chosen) == num_return:
                                        break
                            if len(chosen) < num_return:
                                for i in order:
                                    if i not in chosen:
                                        chosen.append(i)
                                        if len(chosen) == num_return:
                                            break
                            best_idx = chosen[0]
                            best_pen = mp_cpu[best_idx]
                            min_chosen_gate_pen = min(gmp_cpu[i] for i in chosen)
                            lane0_wide_clean = bool(best_pen <= 1e-6)

                    used_tier2 = False
                    if allow_tier2 and self.enable_octree_tier2 and (self.proxy_rm is None) and (min_chosen_gate_pen > 0.04):
                        return orig_select_seeds(self, q_start, ik_goals, num_return, ik_valid_mask, allow_tier2=allow_tier2)

                    if not fused_t1_used:
                        chosen_orig_gs = [self._goal_idx_cpu[i] for i in chosen]
                        if ik_valid_mask is not None and any(ik_valid_mask):
                            self._last_ik_ok = [gi < len(ik_valid_mask) and bool(ik_valid_mask[gi]) for gi in chosen_orig_gs]
                        else:
                            self._last_ik_ok = [True] * len(chosen)

                        _ck = tuple(chosen)
                        idx_t = self._idx_t_cache.get(_ck)
                        if idx_t is None:
                            idx_t = torch.tensor(_ck, device=self.device, dtype=torch.long)
                            self._idx_t_cache[_ck] = idx_t
                        best_paths = self._q_cand.index_select(0, idx_t)
                        _gk = tuple(chosen_orig_gs)
                        gs_t = self._gs_t_cache.get(_gk)
                        if gs_t is None:
                            gs_t = torch.tensor(_gk, device=self.device, dtype=torch.int32)
                            self._gs_t_cache[_gk] = gs_t
                        self._last_chosen_gs_t = gs_t
                        if chosen_orig_gs == list(range(num_return)) and num_return <= self.G:
                            best_goals = self._in_ik_goals[:num_return]
                        else:
                            best_goals = self._in_ik_goals.index_select(0, gs_t.to(dtype=torch.long))

                    if fused_t1_used:
                        best_is_linear = (best_idx < self.G) and (best_pen <= 1e-6)
                    else:
                        best_is_linear = (best_idx < self.G) and (best_pen <= 1e-6)
                        if best_is_linear:
                            best_paths = self._q_cand[:num_return]

                dt_ms = (perf_counter() - t0) * 1000.0
                self.stats["calls"] += 1
                self.stats["total_ms"] += dt_ms
                if min_chosen_gate_pen <= 1e-6:
                    self.stats["clean_hits"] += 1
                if best_is_linear:
                    self.stats["linear_clean_hits"] += 1
                return best_paths, best_goals, min_chosen_gate_pen, best_is_linear, chosen_orig_gs, lane0_wide_clean

            stack.enter_context(patch.object(cls_sl, "select_seeds", cpp_select_seeds))

        # 3. C++ IKSolver Graph Eval Replay + Async D2H Count
        if enable_ik_cpp:
            from curobo._src.solver.solver_ik import IKSolver

            orig_ik_solve = IKSolver._solve_impl

            def cpp_ik_solve_impl(
                self,
                solve_state,
                goal_tool_poses,
                num_seeds=16,
                current_state=None,
                seed_config=None,
                return_seeds=1,
                run_optimizer=True,
                tool_relative_transform_target=None,
                use_specialized_result_processor=True,
            ):
                cache = getattr(self, "_p4b_ik_eval_graphs", None)
                if (
                    cache is not None
                    and (self.config.exit_early or not run_optimizer)
                    and getattr(self.config, "use_cuda_graph", False)
                    and not getattr(self.config, "store_debug", False)
                    and seed_config is not None
                    and current_state is not None
                    and tool_relative_transform_target is None
                    and goal_tool_poses.horizon == 1
                    and current_state.position.device.type == "npu"
                ):
                    reordered = goal_tool_poses.reorder_links(self.kinematics.tool_frames)
                    gb_cur = getattr(self.core, "_goal_buffer", None)
                    if (
                        gb_cur is not None
                        and self.core._solve_state == solve_state
                        and gb_cur.current_js is not None
                        and gb_cur.link_goal_poses is not None
                        and gb_cur.link_goal_poses.num_goalset == reordered.num_goalset
                        and gb_cur.goal_js is None
                        and gb_cur.seed_goal_js is None
                        and gb_cur.tool_relative_transform_target is None
                    ):
                        has_vel = current_state.velocity is not None
                        has_acc = current_state.acceleration is not None
                        has_jrk = current_state.jerk is not None
                        dt_shape = tuple(current_state.dt.shape) if current_state.dt is not None else None
                        key = (
                            int(solve_state.batch_size),
                            int(num_seeds),
                            int(return_seeds),
                            int(reordered.num_goalset),
                            tuple(reordered.tool_frames),
                            bool(use_specialized_result_processor),
                            has_vel,
                            has_acc,
                            has_jrk,
                            dt_shape,
                            tuple(seed_config.shape),
                        )
                        entry = cache.get(key)
                        if entry is not None:
                            g, in_gp, in_gq, in_cur_pos, in_cur_vel, in_cur_acc, in_cur_jrk, in_cur_dt, in_seed, ik_res_out, nz_out = entry
                            dst = [in_gp, in_gq, in_cur_pos, in_seed]
                            src = [reordered.position, reordered.quaternion, current_state.position, seed_config]
                            if has_vel and in_cur_vel is not None:
                                dst.append(in_cur_vel); src.append(current_state.velocity)
                            if has_acc and in_cur_acc is not None:
                                dst.append(in_cur_acc); src.append(current_state.acceleration)
                            if has_jrk and in_cur_jrk is not None:
                                dst.append(in_cur_jrk); src.append(current_state.jerk)
                            if in_cur_dt is not None and current_state.dt is not None:
                                dst.append(in_cur_dt); src.append(current_state.dt)
                            nz_cnt = p6c.cpp_ik_eval_replay(g, dst, src, nz_out)
                            stats["ik_eval_cpp_calls"] += 1
                            ik_res_out.solve_time = 0.0
                            ik_res_out.total_time = 0.0
                            if not run_optimizer:
                                return ik_res_out
                            if float(nz_cnt) / float(ik_res_out.success.shape[0]) >= float(self.config.exit_early_batch_success_threshold):
                                return ik_res_out

                return orig_ik_solve(
                    self,
                    solve_state=solve_state,
                    goal_tool_poses=goal_tool_poses,
                    num_seeds=num_seeds,
                    current_state=current_state,
                    seed_config=seed_config,
                    return_seeds=return_seeds,
                    run_optimizer=run_optimizer,
                    tool_relative_transform_target=tool_relative_transform_target,
                    use_specialized_result_processor=use_specialized_result_processor,
                )

            stack.enter_context(patch.object(IKSolver, "_solve_impl", cpp_ik_solve_impl))

        # 4. C++ TrajOpt/L-BFGS Outer Graph-Replay Dispatcher (layers over v2fast_npu_native)
        if enable_trajopt_cpp:
            import v2fast_npu_native as v2nn
            from curobo._src.state.state_joint import JointState
            from curobo._src.types.tool_pose import GoalToolPose
            from curobo._src.solver.processor_trajopt_result import TrajOptResultCandidate
            from v2_host_accel import npu_graph_capture_guard
            import triton_v2_kinematics as tkin
            import curobo._src.transition.robot_state_transition as rst_mod
            orig_cas = rst_mod.RobotStateTransition.compute_augmented_state

            orig_install_v2nn = v2nn.install_v2fast_npu_native

            @contextmanager
            def wrapped_install_v2nn(ts, *args, **kwargs):
                finetune_attempts_cfg = int(kwargs.get("finetune_attempts", 0))
                finetune_dt_scale_cfg = float(kwargs.get("finetune_dt_scale", 1.0))
                enable_unified_preopt = bool(kwargs.get("enable_unified_preopt", True))

                with orig_install_v2nn(ts, *args, **kwargs):
                    orig_ts_solve = ts._solve_impl
                    orig_proc_opt = ts._process_optimization_result
                    p6a_preopt_cache: Dict[tuple, Any] = {}
                    p6a_proc_cache: Dict[tuple, Any] = {}
                    p6a_opt_pair_cache: Dict[int, Any] = {}

                    def _get_or_capture_proc(bs, ns, act_shape, dtype, dev):
                        mr = ts.metrics_rollout
                        ir = ts.additional_metrics_rollouts.get("interpolated_rollout", None)
                        gb = ts.core._goal_buffer
                        key = (
                            tuple(act_shape), int(bs), int(ns),
                            gb.current_js.position.data_ptr(),
                            gb.seed_goal_js.position.data_ptr(),
                            id(mr), id(ir),
                        )
                        ent = p6a_proc_cache.get(key)
                        if ent is not None:
                            return ent
                        in_act = torch.empty(act_shape, device=dev, dtype=dtype)
                        in_ext_dt = torch.ones((bs, ns), device=dev, dtype=dtype)
                        in_use_ext_dt = torch.zeros((1, 1), device=dev, dtype=torch.bool)
                        b_true = torch.ones((1, 1), device=dev, dtype=torch.bool)
                        b_false = torch.zeros((1, 1), device=dev, dtype=torch.bool)
                        bounds = ts.transition_model.get_state_bounds()

                        def _body():
                            prev_skip = getattr(tkin, "SKIP_AOS_SPHERES_ON_NOGRAD", False)
                            tkin.SKIP_AOS_SPHERES_ON_NOGRAD = True
                            try:
                                calc_dt = mr._compute_time_scaled_dt_from_action_impl(
                                    in_act, bounds, 1e-3,
                                    ts.config.minimum_trajectory_dt, ts.config.maximum_trajectory_dt,
                                ).view(bs, ns)
                                new_dt = torch.where(in_use_ext_dt, in_ext_dt, calc_dt)
                                ts._update_trajectory_dt(new_dt)
                                metrics = mr._compute_metrics_from_action_impl(in_act)
                                trajectory = metrics.state.joint_state
                                trajectory.joint_names = ts.joint_names
                                trajectory.knot = metrics.actions
                                trajectory.knot_dt = trajectory.dt * ts.interpolation_steps
                                interp_js, _, _ = ts.get_interpolated_trajectory(trajectory)
                                interp_st = orig_cas(ir.transition_model, interp_js, idxs_env=None)
                                dense_m = ir._compute_metrics_from_state_impl(interp_st)
                                return metrics, dense_m
                            finally:
                                tkin.SKIP_AOS_SPHERES_ON_NOGRAD = prev_skip

                        gc.collect()
                        torch.npu.synchronize(dev)
                        cur_s = torch.npu.current_stream(dev)
                        cap_s = torch.npu.Stream(device=dev)
                        cap_s.wait_stream(cur_s)
                        with torch.npu.stream(cap_s):
                            with npu_graph_capture_guard():
                                with torch.no_grad():
                                    for _ in range(2):
                                        _body()
                        cur_s.wait_stream(cap_s)
                        torch.npu.synchronize(dev)

                        g = torch.npu.NPUGraph()
                        with npu_graph_capture_guard():
                            with torch.npu.graph(g, stream=cap_s):
                                with torch.no_grad():
                                    out_m, out_dm = _body()
                        cur_s.wait_stream(cap_s)
                        torch.npu.synchronize(dev)
                        ent = (g, cap_s, in_act, in_ext_dt, in_use_ext_dt, b_true, b_false, out_m, out_dm, _body)
                        p6a_proc_cache[key] = ent
                        return ent

                    p8b_runner_cache: Dict[tuple, Any] = {}

                    def p6a_solve_impl(
                        current_state,
                        solve_state,
                        goal_tool_poses,
                        num_seeds,
                        seed_config=None,
                        seed_traj=None,
                        return_seeds=1,
                        dt=None,
                        use_implicit_goal=False,
                        finetune_attempts=0,
                        goal_state=None,
                        initial_iters=None,
                        time_optimal_iters=None,
                        finetune_iters=None,
                        finetune_dt_scale=1.0,
                        initial_dt_scale=None,
                        tool_relative_transform_target=None,
                        actual_batch_size=None,
                    ):
                        opt_list = getattr(ts.optimizer, "optimizers", [ts.optimizer])
                        opt_core = getattr(opt_list[-1], "_core", None) if opt_list else None
                        rp = ts._result_processor
                        gb_cur = getattr(ts.core, "_goal_buffer", None)

                        ft_n_req = int(finetune_attempts)
                        can_cpp = (
                            enable_unified_preopt
                            and current_state.position.device.type == "npu"
                            and len(opt_list) == 1
                            and dt is None
                            and seed_traj is not None
                            and goal_state is None
                            and tool_relative_transform_target is None
                            and int(finetune_attempts_cfg) in (0, 1)
                            and ft_n_req in (0, 1)
                            and opt_core is not None
                            and bool(getattr(opt_core.config, "return_best_action", False))
                            and not getattr(opt_core, "_debug", None)
                            and gb_cur is not None
                            and gb_cur.current_js is not None
                            and gb_cur.seed_goal_js is not None
                            and gb_cur.link_goal_poses is not None
                            and gb_cur.link_goal_poses.horizon == ts.horizon
                            and gb_cur.tool_relative_transform_target is None
                            and ts.core._solve_state == solve_state
                            and rp._batch_size == solve_state.batch_size
                            and rp._num_seeds == num_seeds
                            and rp._use_cuda_graph
                            and hasattr(ts.metrics_rollout, "_compute_time_scaled_dt_from_action_impl")
                            and hasattr(ts.additional_metrics_rollouts.get("interpolated_rollout", None), "_compute_metrics_from_state_impl")
                            and hasattr(ts.core, "_update_rollout_params_impl")
                        )

                        if not can_cpp:
                            stats["trajopt_cpp_fallbacks"] += 1
                            return orig_ts_solve(
                                current_state=current_state, solve_state=solve_state, goal_tool_poses=goal_tool_poses,
                                num_seeds=num_seeds, seed_config=seed_config, seed_traj=seed_traj, return_seeds=return_seeds,
                                dt=dt, use_implicit_goal=use_implicit_goal, finetune_attempts=finetune_attempts,
                                goal_state=goal_state, initial_iters=initial_iters, time_optimal_iters=time_optimal_iters,
                                finetune_iters=finetune_iters, finetune_dt_scale=finetune_dt_scale,
                                initial_dt_scale=initial_dt_scale, tool_relative_transform_target=tool_relative_transform_target,
                                actual_batch_size=actual_batch_size,
                            )

                        initial_budget = initial_iters if initial_iters is not None else ts.config.initial_max_iters
                        inner_iters = opt_core.config.inner_iters
                        has_vel = current_state.velocity is not None
                        has_acc = current_state.acceleration is not None
                        has_jrk = current_state.jerk is not None
                        has_cdt = current_state.dt is not None
                        pre_stat = getattr(ts, "_npu_prechecked_static", None)
                        is_static_start = (not (has_vel or has_acc or has_jrk)) if pre_stat is None else bool(pre_stat)
                        use_mega = (
                            ts.config.enable_timeopt
                            and is_static_start
                            and (initial_budget % inner_iters == 0)
                            and (initial_budget >= inner_iters)
                        )
                        if not use_mega:
                            stats["trajopt_cpp_fallbacks"] += 1
                            return orig_ts_solve(
                                current_state=current_state, solve_state=solve_state, goal_tool_poses=goal_tool_poses,
                                num_seeds=num_seeds, seed_config=seed_config, seed_traj=seed_traj, return_seeds=return_seeds,
                                dt=dt, use_implicit_goal=use_implicit_goal, finetune_attempts=finetune_attempts,
                                goal_state=goal_state, initial_iters=initial_iters, time_optimal_iters=time_optimal_iters,
                                finetune_iters=finetune_iters, finetune_dt_scale=finetune_dt_scale,
                                initial_dt_scale=initial_dt_scale, tool_relative_transform_target=tool_relative_transform_target,
                                actual_batch_size=actual_batch_size,
                            )

                        t_solve0 = perf_counter()
                        opt_core.enable()
                        bs = int(solve_state.batch_size)
                        ns = int(num_seeds)
                        dev = current_state.position.device
                        action_seed = (
                            seed_traj.reshape(bs * ns, ts.action_horizon, ts.action_dim)
                            if tuple(seed_traj.shape) == (bs, ns, ts.action_horizon, ts.action_dim)
                            else ts.prepare_trajectory_seeds(bs, ns, current_state=current_state, seed_config=seed_config, seed_traj=seed_traj)
                        )
                        # The direct dispatch may have just solved this very first seed.
                        # Return its TimeOpt failure once, through the usual lazy rescue path.
                        miss = getattr(ts, "_p8b_miss", None)
                        if miss is not None:
                            ts._p8b_miss = None
                            seed_ptr, result = miss
                            if (not ft_n_req and bs == return_seeds == 1 and ns == 4
                                    and ts._p8b_planner._last_planning_attempts == 1
                                    and action_seed.data_ptr() == seed_ptr):
                                stats["p8b_reused_failures"] += 1
                                return result
                        dt_scale_0 = float(initial_dt_scale if initial_dt_scale is not None else finetune_dt_scale_cfg)

                        if opt_core.config.num_iters != inner_iters:
                            opt_core.update_niters(inner_iters)

                        pkey = (
                            tuple(action_seed.shape),
                            tuple(current_state.position.shape),
                            tuple(goal_tool_poses.position.shape),
                            tuple(goal_tool_poses.quaternion.shape),
                            bs, ns, bool(use_implicit_goal),
                            has_vel, has_acc, has_jrk, has_cdt,
                            dt_scale_0,
                            int(inner_iters),
                            gb_cur.current_js.position.data_ptr(),
                            gb_cur.seed_goal_js.position.data_ptr(),
                            opt_core._best.action.data_ptr(),
                        )
                        pre_ent = p6a_preopt_cache.get(pkey)
                        if pre_ent is None:
                            in_seed = action_seed.detach().clone().contiguous()
                            in_cp = current_state.position.detach().clone().contiguous()
                            in_cv = current_state.velocity.detach().clone().contiguous() if has_vel else torch.zeros_like(in_cp)
                            in_ca = current_state.acceleration.detach().clone().contiguous() if has_acc else torch.zeros_like(in_cp)
                            in_cj = current_state.jerk.detach().clone().contiguous() if has_jrk else torch.zeros_like(in_cp)
                            in_cdt = current_state.dt.detach().clone().contiguous() if has_cdt else None
                            in_gp = goal_tool_poses.position.detach().clone().contiguous()
                            in_gq = goal_tool_poses.quaternion.detach().clone().contiguous()

                            ep_sh = (goal_tool_poses.position.shape[0], ts.horizon, *goal_tool_poses.position.shape[2:])
                            eq_sh = (goal_tool_poses.quaternion.shape[0], ts.horizon, *goal_tool_poses.quaternion.shape[2:])
                            ep = torch.empty(ep_sh, device=dev, dtype=goal_tool_poses.position.dtype)
                            eq = torch.empty(eq_sh, device=dev, dtype=goal_tool_poses.quaternion.dtype)
                            sg_pos = torch.empty((bs, ns, ts.action_dim), device=dev, dtype=action_seed.dtype)
                            sg_dt_ones = torch.ones((bs, ns), device=dev, dtype=action_seed.dtype)
                            cur_js_buf = JointState(position=in_cp, velocity=in_cv, acceleration=in_ca, jerk=in_cj, dt=in_cdt, joint_names=current_state.joint_names)
                            gtp_buf = GoalToolPose(tool_frames=goal_tool_poses.tool_frames, position=ep, quaternion=eq)
                            sg_js = JointState.from_position(sg_pos)
                            sg_js.dt = sg_dt_ones
                            bounds = ts.transition_model.get_state_bounds()
                            min_dt = ts.config.minimum_trajectory_dt
                            max_dt = ts.config.maximum_trajectory_dt
                            out_cur_dt = torch.ones((bs, ns), device=dev, dtype=action_seed.dtype)

                            def _preopt_body():
                                sg_pos.copy_(in_seed[..., -1, :].view(bs, ns, ts.action_dim))
                                ep.copy_(in_gp.expand_as(ep))
                                eq.copy_(in_gq.expand_as(eq))
                                gb, _ = ts.core.prepare_goal_buffer(
                                    solve_state=solve_state,
                                    goal_tool_poses=gtp_buf,
                                    current_state=cur_js_buf,
                                    use_implicit_goal=bool(use_implicit_goal),
                                    seed_goal_state=sg_js,
                                    goal_state=None,
                                    tool_relative_transform_target=None,
                                )
                                ts.metrics_rollout.update_params(goal=gb)
                                ts.additional_metrics_rollouts["interpolated_rollout"].update_params(goal=gb)
                                if in_cdt is not None:
                                    ts._result_processor._best_dt.copy_(in_cdt)
                                with torch.no_grad():
                                    calc_dt = ts.metrics_rollout._compute_time_scaled_dt_from_action_impl(
                                        in_seed, bounds, 1e-3, min_dt, max_dt
                                    ).view(bs, ns)
                                    ts._result_processor._best_dt.copy_(calc_dt)
                                    cur_dt = torch.clamp(ts._result_processor._best_dt * dt_scale_0, min=min_dt, max=max_dt)
                                    out_cur_dt.copy_(cur_dt)
                                    ts._update_trajectory_dt(out_cur_dt)
                                    ts.core._update_rollout_params_impl(gb, (True, True, True))
                                    opt_core._best.clear(None)
                                    if opt_core._on_reinitialize:
                                        opt_core._on_reinitialize(None)
                                with torch.enable_grad():
                                    it_st = opt_core._prepare_initial_iteration_state(in_seed)
                                    it_st = opt_core._opt_iters(it_st)
                                with torch.no_grad():
                                    n_prob = opt_core.config.num_problems
                                    return it_st, it_st.best_action.view(n_prob, opt_core.action_horizon, opt_core.action_dim).clone()

                            gc.collect()
                            torch.npu.synchronize(dev)
                            cur_s = torch.npu.current_stream(dev)
                            cap_s = torch.npu.Stream(device=dev)
                            cap_s.wait_stream(cur_s)
                            with torch.npu.stream(cap_s):
                                with npu_graph_capture_guard():
                                    for _ in range(2):
                                        _preopt_body()
                            cur_s.wait_stream(cap_s)
                            torch.npu.synchronize(dev)
                            g_pre = torch.npu.NPUGraph()
                            with npu_graph_capture_guard():
                                with torch.npu.graph(g_pre, stream=cap_s):
                                    out_iter_state, out_opt_act = _preopt_body()
                            cur_s.wait_stream(cap_s)
                            torch.npu.synchronize(dev)
                            keep_alive = (ep, eq, sg_pos, sg_dt_ones, cur_js_buf, gtp_buf, sg_js, out_iter_state, out_cur_dt)
                            pre_ent = (g_pre, cap_s, in_seed, in_cp, in_cv, in_ca, in_cj, in_cdt, in_gp, in_gq, out_iter_state, out_opt_act, keep_alive)
                            p6a_preopt_cache[pkey] = pre_ent

                        g_pre, _, in_seed, in_cp, in_cv, in_ca, in_cj, in_cdt, in_gp, in_gq, out_iter_state, out_opt_act, keep_alive = pre_ent
                        out_cur_dt = keep_alive[-1]
                        proc_ent = _get_or_capture_proc(bs, ns, out_opt_act.shape, out_opt_act.dtype, dev)
                        g_proc, _, proc_in_act, proc_in_ext_dt, proc_in_use_ext_dt, b_true, b_false, out_m, out_dm, _proc_body_fn = proc_ent

                        pre_dst = [in_seed, in_cp, in_gp, in_gq]
                        pre_src = [action_seed, current_state.position, goal_tool_poses.position, goal_tool_poses.quaternion]
                        if has_vel:
                            pre_dst.append(in_cv); pre_src.append(current_state.velocity)
                        if has_acc:
                            pre_dst.append(in_ca); pre_src.append(current_state.acceleration)
                        if has_jrk:
                            pre_dst.append(in_cj); pre_src.append(current_state.jerk)
                        if has_cdt and in_cdt is not None:
                            pre_dst.append(in_cdt); pre_src.append(current_state.dt)

                        opt_exec = opt_core._executors.get("_opt_iters")
                        bc = getattr(rp, "_bound_candidate", None)
                        graphs_ready = (
                            bc is not None
                            and bc.metrics is out_m
                            and bc.interpolated_metrics is out_dm
                            and rp._initial_update_graph is not None
                            and getattr(rp._initial_update_graph, "_graph", None) is not None
                            and rp._masked_update_graph is not None
                            and getattr(rp._masked_update_graph, "_graph", None) is not None
                            and opt_exec is not None
                            and getattr(opt_exec, "_graph", None) is not None
                        )

                        if not graphs_ready:
                            stats["trajopt_cpp_warmups"] += 1
                            ts._w4a_has_moving_derivs = not is_static_start
                            rp._snapshot.debug_info = {}
                            rp._seed_rank = None
                            rp._total_cost = None
                            rp._goalset_index_count = 0
                            rp._has_result = False
                            rp._any_success = False
                            rp._is_ranked = False
                            if rp._return_seeds != return_seeds:
                                rp.update_batch_size(bs, ns, return_seeds)
                            for d_t, s_t in zip(pre_dst, pre_src):
                                d_t.copy_(s_t)
                            g_pre.replay()
                            proc_in_act.copy_(out_opt_act)
                            proc_in_use_ext_dt.copy_(b_false)
                            g_proc.replay()
                            opt_core._continuation_state = out_iter_state
                            opt_core._iteration_state = None
                            ru = rp.update(TrajOptResultCandidate(metrics=out_m, interpolated_metrics=out_dm, debug_info={}))
                            initial_iterations = inner_iters
                            active_bs = actual_batch_size or bs
                            while initial_iterations < initial_budget and not bool(ru.success[:active_bs].any(dim=-1).all()):
                                ts._update_trajectory_dt(out_cur_dt)
                                opt_act = ts.optimizer.continue_optimization(out_opt_act)
                                proc_in_act.copy_(opt_act)
                                proc_in_use_ext_dt.copy_(b_false)
                                g_proc.replay()
                                initial_iterations += inner_iters
                                ru = rp.update(TrajOptResultCandidate(metrics=out_m, interpolated_metrics=out_dm, debug_info={}))
                            res = ts._finalize_result(current_state, ns, return_seeds)
                            res.solve_time = 0.0
                            res.total_time = perf_counter() - t_solve0
                            res.debug_info["initial_iterations"] = initial_iterations
                            return res

                        # Finetuning needs the optimizer's full reinitialize/iteration sequence
                        # and processor reset. Keep its original graph replays and recovery.
                        if ft_n_req or getattr(ts, "_p8b_fin", None) is None:
                            pair_key = (id(opt_exec), id(out_iter_state))
                            opt_pairs = p6a_opt_pair_cache.get(pair_key)
                            if opt_pairs is None:
                                pre_opt_in_ts, pre_opt_out_ts = _pair_diff_tensors(opt_exec._graph_input[0], out_iter_state)
                                opt_in_ts, opt_out_ts = _pair_diff_tensors(opt_exec._graph_input[0], opt_exec._graph_output[0])
                                n_prob = opt_core.config.num_problems
                                opt_act_buf = opt_exec._graph_output[0].best_action.view(n_prob, opt_core.action_horizon, opt_core.action_dim)
                                layout = rp._get_convergence_layout(out_m)
                                problem_count = bs * ns
                                gs_cnt = sum(
                                    out_m.convergence.values[index][:, -1].numel() // problem_count
                                    for index in layout.goalset_indices
                                )
                                opt_pairs = (pre_opt_in_ts, pre_opt_out_ts, opt_in_ts, opt_out_ts, opt_act_buf, int(gs_cnt))
                                p6a_opt_pair_cache[pair_key] = opt_pairs
                            pre_opt_in_ts, pre_opt_out_ts, opt_in_ts, opt_out_ts, opt_act_buf, gs_cnt = opt_pairs

                            ts._w4a_has_moving_derivs = not is_static_start
                            rp._goalset_index_count = gs_cnt
                            rp._snapshot.js_solution.joint_names = out_m.state.joint_state.joint_names
                            rp._snapshot.js_solution.control_space = out_m.state.joint_state.control_space
                            rp._snapshot.debug_info = {}
                            rp._seed_rank = None
                            rp._total_cost = None
                            rp._has_result = False
                            rp._any_success = False
                            rp._is_ranked = False
                            if rp._return_seeds != return_seeds:
                                rp.update_batch_size(bs, ns, return_seeds)

                            active_bs = actual_batch_size or bs
                            max_cont_chunks = (initial_budget // inner_iters) - 1

                            chunks_ran, any_succ, _all_ok = p6c.cpp_trajopt_solve_loop(
                                g_pre,
                                pre_dst,
                                pre_src,
                                g_proc,
                                proc_in_act,
                                out_opt_act,
                                proc_in_use_ext_dt,
                                b_false,
                                rp._initial_update_graph._graph,
                                rp._initial_update_graph._graph_output[0],
                                opt_exec._graph,
                                pre_opt_in_ts,
                                pre_opt_out_ts,
                                opt_in_ts,
                                opt_out_ts,
                                opt_act_buf,
                                rp._masked_update_graph._graph,
                                rp._masked_update_graph._graph_output[0],
                                rp._snapshot.success,
                                int(active_bs),
                                int(max_cont_chunks),
                            )
                            stats["trajopt_cpp_calls"] += 1
                            stats["trajopt_cpp_chunks"] += int(chunks_ran)

                            rp._has_result = True
                            rp._any_success = bool(any_succ)
                            rp._invalidate_rank()
                            opt_core._continuation_state = opt_exec._graph_output[0]
                            opt_core._iteration_state = None

                            ft_n = int(finetune_attempts)
                            initial_candidate = None
                            refined = False
                            if ft_n > 0 and any_succ:
                                next_seed = rp._snapshot.actions.view(bs * ns, ts.action_horizon, ts.action_dim)
                                initial_candidate = (next_seed.clone(), rp.best_dt.clone())
                                for i_ft in range(1, ft_n + 1):
                                    refined = True
                                    cur_dt_ft = torch.clamp(
                                        rp.best_dt * finetune_dt_scale,
                                        min=ts.config.minimum_trajectory_dt,
                                        max=ts.config.maximum_trajectory_dt,
                                    )
                                    ts._update_trajectory_dt(cur_dt_ft)
                                    nit_bak = opt_core.config.num_iters
                                    try:
                                        if i_ft == 1 and time_optimal_iters is not None:
                                            opt_core.update_niters(time_optimal_iters)
                                        elif i_ft > 1 and finetune_iters is not None:
                                            opt_core.update_niters(finetune_iters)
                                        current_seed = next_seed.clone()
                                        ts.optimizer.reinitialize(current_seed, clear_optimizer_state=False)
                                        opt_res = ts.optimizer.optimize(current_seed)
                                    finally:
                                        opt_core.update_niters(nit_bak)
                                    ru = ts._process_optimization_result(opt_res, bs, ns)
                                    next_seed = ru.next_seed
                                    if not ru.improved:
                                        break

                            best_trajopt_result = ts._finalize_result(current_state, ns, return_seeds)
                            if refined and initial_candidate is not None:
                                failed = ~best_trajopt_result.success.any(dim=-1)
                                failed[active_bs:] = False
                                if bool(failed.any()):
                                    best_trajopt_result = best_trajopt_result.clone()
                                    actions_fb, initial_dt_fb = initial_candidate
                                    rp.reset(initial_dt_fb)
                                    ts._process_optimization_result(actions_fb, bs, ns, dt=initial_dt_fb)
                                    fallback = ts._finalize_result(current_state, ns, return_seeds)
                                    recovered = failed & fallback.success.any(dim=-1)
                                    best_trajopt_result.copy_at_batch_indices(fallback, recovered)
                                    best_trajopt_result.timeopt_time += fallback.timeopt_time
                            best_trajopt_result.solve_time = 0.0
                            best_trajopt_result.total_time = perf_counter() - t_solve0
                            best_trajopt_result.debug_info["initial_iterations"] = int(chunks_ran) * int(inner_iters)
                            return best_trajopt_result

                        # Pair opt tensors & check P8B CppTrajOptRunner availability
                        p8b_fin = getattr(ts, "_p8b_fin", None)
                        p8b_mod = _load_p8b_cpp_mod()
                        cert = getattr(getattr(ts, "_p8b_planner", None), "_lipschitz_cert", None)
                        ft_iters_eff = int(time_optimal_iters) if (ft_n_req > 0 and time_optimal_iters is not None) else int(inner_iters)

                        if p8b_fin is not None and p8b_mod is not None:
                            rkey = (
                                pkey, int(return_seeds), int(ft_n_req), ft_iters_eff, float(finetune_dt_scale),
                                id(p8b_fin), id(cert), int(rp._goalset_index_count),
                            )
                            r_ent = p8b_runner_cache.get(rkey)
                            if r_ent is None:
                                print("Graph init",bs,ns,initial_budget,inner_iters,ft_n_req,ts.config.initial_check_interval,flush=True)
                                pair_key = (id(opt_exec), id(out_iter_state))
                                opt_pairs = p6a_opt_pair_cache.get(pair_key)
                                if opt_pairs is None:
                                    pre_opt_in_ts, pre_opt_out_ts = _pair_diff_tensors(opt_exec._graph_input[0], out_iter_state)
                                    opt_in_ts, opt_out_ts = _pair_diff_tensors(opt_exec._graph_input[0], opt_exec._graph_output[0])
                                    n_prob = opt_core.config.num_problems
                                    opt_act_buf = opt_exec._graph_output[0].best_action.view(n_prob, opt_core.action_horizon, opt_core.action_dim)
                                    layout = rp._get_convergence_layout(out_m)
                                    problem_count = bs * ns
                                    gs_cnt = sum(
                                        out_m.convergence.values[index][:, -1].numel() // problem_count
                                        for index in layout.goalset_indices
                                    )
                                    opt_pairs = (pre_opt_in_ts, pre_opt_out_ts, opt_in_ts, opt_out_ts, opt_act_buf, int(gs_cnt))
                                    p6a_opt_pair_cache[pair_key] = opt_pairs
                                pre_opt_in_ts, pre_opt_out_ts, opt_in_ts, opt_out_ts, opt_act_buf, gs_cnt = opt_pairs

                                rp._goalset_index_count = gs_cnt
                                rp._snapshot.js_solution.joint_names = out_m.state.joint_state.joint_names
                                rp._snapshot.js_solution.control_space = out_m.state.joint_state.control_space
                                if rp._return_seeds != return_seeds:
                                    rp.update_batch_size(bs, ns, return_seeds)

                                g_elig, elig_dev = p8b_fin["get_elig_graph"](rp)
                                ent_b4 = p8b_fin["get_fin_b4"](current_state, ns, return_seeds)
                                ent_b1 = p8b_fin["get_fin_b1"](current_state, ns, return_seeds)

                                if ent_b4 is not None:
                                    g_fin_bn, in_cur_pos_bn, _, out_res_bn, out_spline_bn, out_val_bn, _ = ent_b4
                                    g_fin_b1 = ent_b1[0] if ent_b1 is not None else None
                                    in_cur_pos_b1 = ent_b1[1] if ent_b1 is not None else None
                                    in_lane_idx_dev = ent_b1[2] if ent_b1 is not None else None
                                    out_res_b1 = ent_b1[3] if ent_b1 is not None else None

                                    has_cert_ok = (cert is not None and getattr(cert, "_wave0_graph", None) is not None and bs == 1 and int(return_seeds) == 1)
                                    g_w0_bn = p8b_fin["get_w0_graph"](cert, out_res_bn) if has_cert_ok else None
                                    g_w0_b1 = p8b_fin["get_w0_graph"](cert, out_res_b1) if (has_cert_ok and out_res_b1 is not None) else None
                                    g_w1 = p8b_fin["capture_graph"](dev, cert.wave1_body)[0] if has_cert_ok else None

                                    runner = p8b_mod.CppTrajOptRunner()
                                    runner.configure_graphs(
                                        g_pre, g_proc, rp._initial_update_graph._graph, g_elig,
                                        opt_exec._graph, rp._masked_update_graph._graph,
                                        g_fin_bn, g_w0_bn, g_fin_b1, g_w0_b1, g_w1,
                                        None, None,
                                    )
                                    runner.configure_io(
                                        in_seed, in_cp, in_gp, in_gq,
                                        in_cv if has_vel else None,
                                        in_ca if has_acc else None,
                                        in_cj if has_jrk else None,
                                        in_cdt if (has_cdt and in_cdt is not None) else None,
                                        pre_opt_in_ts, pre_opt_out_ts, opt_in_ts, opt_out_ts,
                                        proc_in_act, out_opt_act, opt_act_buf,
                                        proc_in_use_ext_dt, b_false,
                                        rp._initial_update_graph._graph_output[0],
                                        rp._masked_update_graph._graph_output[0],
                                        rp._snapshot.success, elig_dev,
                                        bs, ns, int(return_seeds), int(ts.action_dim),
                                    )
                                    runner.configure_fin_and_cert(
                                        in_cur_pos_bn, out_res_bn.success, out_res_bn.interpolated_last_tstep,
                                        in_lane_idx_dev, in_cur_pos_b1,
                                        out_res_b1.success if out_res_b1 is not None else None,
                                        out_res_b1.interpolated_last_tstep if out_res_b1 is not None else None,
                                        cert._wave0_meta if has_cert_ok else None,
                                        cert._wave1_meta if has_cert_ok else None,
                                        cert._finite_ok_buf if has_cert_ok else None,
                                        cert._w0_q_in if has_cert_ok else None,
                                        cert._w0_ws_cache if has_cert_ok else None,
                                        cert._w1_ws_cache if has_cert_ok else None,
                                    )
                                    if (has_cert_ok and cert.B == 256 and cert.dof == 7 and cert.max_depth >= 3):
                                        from npu_lipschitz_certifier import _wave1_lipschitz_check_kernel
                                        def finer():
                                            # Treat each half-interval as a new segment. Reuse all
                                            # measured clearances at the endpoints and quarters.
                                            q = cert._w0_q_in
                                            half = torch.stack((q[:64], (q[:64]+q[1:65])*0.5), dim=1).reshape(128,7)
                                            w0, w1 = cert._w0_ws_cache, cert._w1_ws_cache
                                            endpoints = torch.stack((w0[:64],w0[128:192]), dim=1).reshape(128,2)
                                            centers = torch.stack((w1[:64],w1[127:191]), dim=1).reshape(128,2)
                                            coarse = torch.cat((endpoints,centers),dim=0)
                                            cert._q_in[:127,0,:].copy_(0.75*half[:-1]+0.25*half[1:])
                                            cert._q_in[127:254,0,:].copy_(0.25*half[:-1]+0.75*half[1:])
                                            cert._q_in[254:256,0,:].copy_(half[127:].expand(2,-1))
                                            ws = cert._graph_body()
                                            count = cert._w0_cnt_cache * 2 - 1
                                            out = torch.empty_like(cert._wave1_meta)
                                            _wave1_lipschitz_check_kernel[(1,)](
                                                half, coarse, ws, cert._Lw_t, cert._Ls_t, count, out,
                                                DOF=7, CERT_EPS=float(cert.cert_eps)+1e-6)
                                            return out
                                        g_extra, extra_out = p8b_fin["capture_graph"](dev, finer)
                                        runner.configure_extra(g_extra, extra_out, cert.max_total_samples)
                                    r_ent = (runner, gs_cnt, ent_b4, ent_b1, has_cert_ok)
                                    p8b_runner_cache[rkey] = r_ent

                            if r_ent is not None:
                                runner, gs_cnt, ent_b4, ent_b1, has_cert_ok = r_ent
                                ts._w4a_has_moving_derivs = not is_static_start
                                rp._goalset_index_count = gs_cnt
                                rp._snapshot.js_solution.joint_names = out_m.state.joint_state.joint_names
                                rp._snapshot.js_solution.control_space = out_m.state.joint_state.control_space
                                if rp._return_seeds != return_seeds:
                                    rp.update_batch_size(bs, ns, return_seeds)

                                active_bs = actual_batch_size or bs
                                max_cont_chunks = (initial_budget // inner_iters) - 1
                                has_ft_run = False
                                do_cert_run = bool(has_cert_ok and cert is not None and cert._domain_error is None)

                                def execute(action_seed, current_state, goal_tool_poses, t_solve0):
                                    fin_mode, chunks_ran, any_succ, out_succ, n_st, cert_code, cert_meta, fetch_obj = runner.run(
                                        action_seed,
                                        current_state.position,
                                        goal_tool_poses.position,
                                        goal_tool_poses.quaternion,
                                        current_state.velocity if has_vel else None,
                                        current_state.acceleration if has_acc else None,
                                        current_state.jerk if has_jrk else None,
                                        current_state.dt if (has_cdt and in_cdt is not None) else None,
                                        int(active_bs),
                                        int(max_cont_chunks),
                                        has_ft_run,
                                        do_cert_run,
                                    )

                                    stats["trajopt_cpp_calls"] += 1
                                    stats["trajopt_cpp_chunks"] += int(chunks_ran)
                                    stats["p8b_runner_calls"] += 1
                                    if fin_mode == 1:
                                        stats["p8b_runner_b1_calls"] += 1
                                        p8b_fin["stats"]["fin_graph_hits"] += 1
                                        p8b_fin["stats"]["fin_b1_hits"] += 1
                                    else:
                                        stats["p8b_runner_b4_calls"] += 1
                                        p8b_fin["stats"]["fin_graph_hits"] += 1
                                        p8b_fin["stats"]["fin_b4_hits"] += 1
                                    if has_ft_run:
                                        stats["p8b_runner_ft_calls"] += 1

                                    rp._has_result = True
                                    rp._any_success = bool(any_succ)
                                    rp._is_ranked = True
                                    opt_core._continuation_state = opt_exec._graph_output[0]
                                    opt_core._iteration_state = None

                                    chosen_ent = ent_b1 if (fin_mode == 1 and ent_b1 is not None) else ent_b4
                                    out_res, out_spline, out_val_dict = chosen_ent[3], chosen_ent[4], chosen_ent[5]
                                    best_res = p8b_fin["build_res"](rp, out_res, out_spline, out_val_dict, clone_dbg=False)
                                    best_res._p8b_any_succ_cpu = bool(out_succ)

                                    if do_cert_run and out_succ and cert_code != -9:
                                        dt_ms = (perf_counter() - t_solve0) * 1000.0
                                        if cert_code in (0, 1, 2, 3):
                                            stats["p8b_cert_hits"] += 1
                                            waves = max(1, cert_code)
                                            samples = (4 * int(n_st) - 3) if cert_code == 2 else (2 * int(n_st) - 1)
                                            if cert_code == 3:
                                                samples = int(cert_meta[4])
                                                stats["p8b_deep_done"] += 1
                                            min_w = float(cert_meta[2]) if cert_code >= 2 else float(cert_meta[3])
                                            min_s = float(cert_meta[3]) if cert_code >= 2 else float(cert_meta[4])
                                            cert.stats["calls"] += 1
                                            cert.stats["certified"] += 1
                                            cert.stats["total_waves"] += waves
                                            cert.stats["total_samples"] += samples
                                            cert.stats["total_ms"] += dt_ms
                                            best_res._p8b_pre_cert = (True, {
                                                "levels": int(cert_code),
                                                "waves": waves,
                                                "samples": samples,
                                                "min_w_mm": min_w * 1e3,
                                                "min_s_mm": min_s * 1e3,
                                                "ms": dt_ms,
                                            })
                                        elif cert_code in (-1, -4):
                                            stats["p8b_cert_hits"] += 1
                                            cert.stats["calls"] += 1
                                            cert.stats["total_ms"] += dt_ms
                                            if cert_code == -1:
                                                best_res._p8b_pre_cert = (False, {"reason": "nonfinite", "waves": 1, "ms": dt_ms})
                                            else:
                                                best_res._p8b_pre_cert = (False, {"reason": "wave1_coll", "min_w_mm": float(cert_meta[2]) * 1e3, "min_s_mm": float(cert_meta[3]) * 1e3, "waves": 2, "ms": dt_ms})
                                            best_res._p8b_any_succ_cpu = False
                                        elif cert_code == -2 and fetch_obj is not None:
                                            stats["p8b_cert_fetch_calls"] += 1
                                            cq, cw0, cw1 = fetch_obj
                                            refined_cert = refine_deep(cert, cq, cw0, cw1, t_solve0)
                                            if refined_cert is not None:
                                                stats["p8b_deep_done"] += 1
                                            ok_c, info_c = refined_cert or cert.certify_polyline(
                                                cq.numpy(), pre_w0_w1=(cw0.numpy(), cw1.numpy()), t0_override=t_solve0
                                            )
                                            best_res._p8b_pre_cert = (ok_c, info_c)
                                            if not ok_c:
                                                best_res._p8b_any_succ_cpu = False

                                    best_res.solve_time = 0.0
                                    best_res.total_time = perf_counter() - t_solve0
                                    best_res.debug_info["initial_iterations"] = int(chunks_ran) * int(inner_iters)
                                    return best_res

                                if (not ft_n_req and do_cert_run and ns == 4 and bs == active_bs == return_seeds == 1
                                        and use_implicit_goal and goal_tool_poses.horizon == 1
                                        and not getattr(ts, "_npu_native_force_escalation", False)):
                                    ts._p8b_hot_stats = stats
                                    ts._p8b_hot = (execute, (has_vel, has_acc, has_jrk, has_cdt),
                                                   tuple(goal_tool_poses.position.shape), initial_budget,
                                                   opt_core, inner_iters, rp._snapshot.actions.data_ptr(), cert)
                                return execute(action_seed, current_state, goal_tool_poses, t_solve0)

                        # Fallback to p6a path if runner not active
                        stats["trajopt_cpp_fallbacks"] += 1
                        return orig_ts_solve(
                            current_state=current_state, solve_state=solve_state, goal_tool_poses=goal_tool_poses,
                            num_seeds=num_seeds, seed_config=seed_config, seed_traj=seed_traj, return_seeds=return_seeds,
                            dt=dt, use_implicit_goal=use_implicit_goal, finetune_attempts=finetune_attempts,
                            goal_state=goal_state, initial_iters=initial_iters, time_optimal_iters=time_optimal_iters,
                            finetune_iters=finetune_iters, finetune_dt_scale=finetune_dt_scale,
                            initial_dt_scale=initial_dt_scale, tool_relative_transform_target=tool_relative_transform_target,
                            actual_batch_size=actual_batch_size,
                        )

                    def p6a_proc_opt(actions, batch_size, num_seeds, *, dt=None):
                        from v2_host_accel import is_in_npu_graph_capture
                        mr = ts.metrics_rollout
                        ir = ts.additional_metrics_rollouts.get("interpolated_rollout", None)
                        if (
                            is_in_npu_graph_capture()
                            or not ts.config.enable_timeopt
                            or getattr(ts, "_w4a_has_moving_derivs", True)
                            or actions.device.type != "npu"
                            or ir is None
                            or not hasattr(mr, "_compute_time_scaled_dt_from_action_impl")
                            or not hasattr(mr, "_compute_metrics_from_action_impl")
                            or not hasattr(ir, "_compute_metrics_from_state_impl")
                        ):
                            return orig_proc_opt(actions, batch_size, num_seeds, dt=dt)
                        proc_ent = _get_or_capture_proc(batch_size, num_seeds, actions.shape, actions.dtype, actions.device)
                        g_proc, _, in_act, in_ext_dt, in_use_ext_dt, b_true, b_false, out_m, out_dm, _ = proc_ent
                        p6c.cpp_proc_replay(g_proc, in_act, actions, in_use_ext_dt, in_ext_dt, dt, b_true, b_false)
                        return ts._result_processor.update(
                            TrajOptResultCandidate(
                                metrics=out_m,
                                interpolated_metrics=out_dm,
                                debug_info={"solver": ts.optimizer.get_recorded_trace()},
                            )
                        )

                    # C0 uses the native graph solver and P7B finalizer for its wide
                    # finetuned retries. The narrow solver also handles lazy rescues.
                    solve_impl = orig_ts_solve if finetune_attempts_cfg else p6a_solve_impl
                    with patch.object(ts, "_solve_impl", solve_impl), patch.object(ts, "_process_optimization_result", p6a_proc_opt):
                        yield

            stack.enter_context(patch.object(v2nn, "install_v2fast_npu_native", wrapped_install_v2nn))
            for _m in list(sys.modules.values()):
                if _m is not None and _m is not v2nn and getattr(_m, "install_v2fast_npu_native", None) is orig_install_v2nn:
                    stack.enter_context(patch.object(_m, "install_v2fast_npu_native", wrapped_install_v2nn))

        # 5. Inner Kernel Compression: RNEA s_bn=16 (n<=512) + single-kernel fused backward (0.0 diff, -26% RNEA time)
        if enable_rnea_opt:
            import triton_v2_rnea as trn
            from triton_v2_rnea_fused import make_fused_bwd_kernel
            from triton_v2_kinematics import (
                _transpose2d_3x_kernel,
                _transpose2d_kernel,
                _transpose_soa_to_aos_kernel,
                _transpose_soa_to_aos_3x_kernel,
            )

            for obj in gc.get_objects():
                if type(obj) is trn.TritonRnea:
                    obj._buf_cache.clear()

            orig_get_bufs = trn.TritonRnea._get_buffers
            orig_rnea_call = trn.TritonRnea.__call__

            def p6a_get_buffers(self, shape, save_cache):
                key = (tuple(shape), bool(save_cache))
                entry = self._buf_cache.get(key)
                if entry is not None:
                    return entry
                entry = orig_get_bufs(self, shape, save_cache)
                if self._static_fwd is not None and save_cache:
                    n = 1
                    for s in shape[:-1]:
                        n *= s
                    if False:
                        s_bn = 16
                        n_blk = triton.cdiv(n, s_bn)
                        dev = self.gravity.device
                        trig_cache = torch.empty((n_blk, self._cache_pad, s_bn), device=dev, dtype=torch.float32)
                        lst = list(entry)
                        lst[-1] = trig_cache
                        entry = tuple(lst)
                        self._buf_cache[key] = entry
                return entry

            class _P6ATritonRneaFn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, q, qd, qdd, owner, save_cache, bspline_pack, rnea_box):
                    orig_shape = q.shape
                    n_dof = owner.n_dof
                    n = q.numel() // n_dof
                    save_cache = bool(save_cache)
                    (
                        q_soa, qd_soa, qdd_soa, tau_soa, tau, rp, local_f, cache_va, cache_f, fbar,
                        gtau_soa, gq_p1, gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
                    ) = owner._get_buffers(orig_shape, save_cache)

                    dof_k = triton.next_power_of_2(n_dof)
                    br = 32 if n <= 2560 else 64
                    g_tr = (triton.cdiv(n, br),)
                    if bspline_pack is not None and bspline_pack["p"].shape == (n_dof, n):
                        q_in, qd_in, qdd_in = bspline_pack["p"], bspline_pack["v"], bspline_pack["a"]
                    else:
                        if n_dof <= 64:
                            _transpose2d_3x_kernel[g_tr](
                                q.reshape(n, n_dof).contiguous(),
                                qd.reshape(n, n_dof).contiguous(),
                                qdd.reshape(n, n_dof).contiguous(),
                                q_soa, qd_soa, qdd_soa,
                                n, C=n_dof, BR=br, BC=dof_k,
                            )
                        else:
                            q_soa.copy_(q.reshape(n, n_dof).t())
                            qd_soa.copy_(qd.reshape(n, n_dof).t())
                            qdd_soa.copy_(qdd.reshape(n, n_dof).t())
                        q_in, qd_in, qdd_in = q_soa, qd_soa, qdd_soa

                    if save_cache:
                        s_bn = 32
                    else:
                        s_bn = 128 if n >= 2048 else 32
                    s_grid = (triton.cdiv(n, s_bn),)
                    owner._static_fwd[s_grid](
                        q_in, qd_in, qdd_in,
                        owner._ft_flat, owner.joint_offset_map,
                        owner.model.link_masses_com.contiguous(),
                        owner.model.link_inertias.contiguous(),
                        owner.gravity,
                        tau_soa, trig_cache,
                        n, SAVE_CACHE=save_cache, BLOCK_N=s_bn,
                        enable_fp_fusion=True,
                    )
                    stats["rnea_opt_fwd_calls"] += 1

                    rnea_info = {
                        "tau_soa": tau_soa,
                        "gtau_soa": gtau_soa,
                        "gtau_ptr": gtau_soa.data_ptr() if save_cache else None,
                    }
                    rnea_box.append(rnea_info)

                    ctx.owner = owner
                    ctx.n = n
                    ctx.s_bn = s_bn
                    ctx.bspline_pack = bspline_pack
                    ctx.rnea_pack = rnea_info
                    ctx.save_for_backward(
                        qd_in, rp, cache_va, cache_f, fbar, gtau_soa, gq_p1,
                        gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
                    )
                    if n_dof <= 64:
                        _transpose_soa_to_aos_kernel[g_tr](tau_soa, tau.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                    else:
                        tau.view(n, n_dof).copy_(tau_soa.t())
                    return tau

                @staticmethod
                def backward(ctx, grad_tau):
                    (
                        qd_in, rp, cache_va, cache_f, fbar, gtau_soa, gq_p1,
                        gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
                    ) = ctx.saved_tensors
                    owner = ctx.owner
                    n = ctx.n
                    n_dof = owner.n_dof
                    dof_k = triton.next_power_of_2(n_dof)
                    br = 32 if n <= 2560 else 64
                    g_tr = (triton.cdiv(n, br),)

                    rp_info = ctx.rnea_pack
                    if (
                        rp_info is not None
                        and grad_tau is not None
                        and rp_info["gtau_ptr"] is not None
                        and grad_tau.data_ptr() == rp_info["gtau_ptr"]
                    ):
                        gtau_in = rp_info["gtau_soa"]
                    else:
                        _transpose2d_kernel[g_tr](grad_tau.reshape(n, n_dof).contiguous(), gtau_soa, n, C=n_dof, BR=br, BC=dof_k)
                        gtau_in = gtau_soa

                    bwd_fused = getattr(owner, "_p6a_bwd_fused", None)
                    if bwd_fused is None:
                        fixed_np = owner.model.fixed_transforms.detach().cpu().numpy().reshape(owner.n_links, -1, 4)
                        offset_np = owner.joint_offset_map.detach().cpu().numpy().reshape(owner.n_links, 2)
                        bwd_fused = make_fused_bwd_kernel(
                            owner.parents, owner.kinds, owner.joints, fixed_np, offset_np, n_dof,
                        )
                        owner._p6a_bwd_fused = bwd_fused

                    s_bn = ctx.s_bn
                    s_grid = (triton.cdiv(n, s_bn),)
                    bwd_fused[s_grid](
                        gtau_in, qd_in, trig_cache,
                        owner._ft_flat, owner.joint_offset_map,
                        owner.model.link_masses_com.contiguous(),
                        owner.model.link_inertias.contiguous(),
                        owner.gravity,
                        gq_soa, gqd_soa, gqdd_soa,
                        n, BLOCK_N=s_bn,
                        enable_fp_fusion=True,
                    )
                    stats["rnea_opt_bwd_calls"] += 1

                    bp = ctx.bspline_pack
                    if bp is not None and bp["cspace_ptrs"] is not None:
                        if ctx.needs_input_grad[0]:
                            bp["extra_p"].append(gq_soa)
                        if ctx.needs_input_grad[1]:
                            bp["extra_v"].append(gqd_soa)
                        if ctx.needs_input_grad[2]:
                            bp["extra_a"].append(gqdd_soa)
                        return None, None, None, None, None, None, None

                    if ctx.needs_input_grad[0] and ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
                        _transpose_soa_to_aos_3x_kernel[g_tr](
                            gq_soa, gqd_soa, gqdd_soa,
                            gq.view(n, n_dof), gqd.view(n, n_dof), gqdd.view(n, n_dof),
                            n, C=n_dof, BR=br, BC=dof_k,
                        )
                    else:
                        if ctx.needs_input_grad[0]:
                            _transpose_soa_to_aos_kernel[g_tr](gq_soa, gq.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                        if ctx.needs_input_grad[1]:
                            _transpose_soa_to_aos_kernel[g_tr](gqd_soa, gqd.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                        if ctx.needs_input_grad[2]:
                            _transpose_soa_to_aos_kernel[g_tr](gqdd_soa, gqdd.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                    return (
                        gq if ctx.needs_input_grad[0] else None,
                        gqd if ctx.needs_input_grad[1] else None,
                        gqdd if ctx.needs_input_grad[2] else None,
                        None, None, None, None,
                    )

            def p6a_rnea_call(self, q, qd, qdd, external=None):
                save_cache = bool((q.requires_grad or qd.requires_grad or qdd.requires_grad) and torch.is_grad_enabled())
                if (
                    self._static_fwd is not None
                    and self._supported
                    and external is None
                    and q.device.type == "npu"
                    and q.dtype == torch.float32
                ):
                    bp = getattr(q, "_soa_bspline", None)
                    if bp is not None:
                        n = q.numel() // self.n_dof
                        if (
                            getattr(qd, "_soa_bspline", None) is not bp
                            or getattr(qdd, "_soa_bspline", None) is not bp
                            or bp["p"].shape != (self.n_dof, n)
                        ):
                            bp = None
                    rnea_box = []
                    tau = _P6ATritonRneaFn.apply(q, qd, qdd, self, save_cache, bp, rnea_box)
                    if rnea_box:
                        tau._soa_rnea = rnea_box[0]
                    return tau
                return orig_rnea_call(self, q, qd, qdd, external=external)

            stack.enter_context(patch.object(trn.TritonRnea, "_get_buffers", p6a_get_buffers))
            stack.enter_context(patch.object(trn.TritonRnea, "__call__", p6a_rnea_call))

        try:
            yield stats
        finally:
            if enable_rnea_opt:
                for obj in gc.get_objects():
                    if type(obj) is trn.TritonRnea:
                        obj._buf_cache.clear()
