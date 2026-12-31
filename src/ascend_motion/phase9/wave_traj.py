"""Phase 8B: Lossless B=1 Single-Converged TimeOpt + Graph-Bound W0 Cert + C++ Finalization."""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Dict

import torch

_P8B_CPP = None


def load_p8b_cpp():
    global _P8B_CPP
    if _P8B_CPP is not None:
        return _P8B_CPP if _P8B_CPP is not False else None
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(os.path.dirname(here), "p8b_wave.so"),
        os.path.join(here, "p8b_wave.so"),
    ):
        if os.path.exists(cand):
            spec = importlib.util.spec_from_file_location("p8b_cpp_trajopt", cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("p8b_cpp_trajopt", mod)
            spec.loader.exec_module(mod)
            _P8B_CPP = mod
            return mod
    _P8B_CPP = False
    return None


class _NoSyncTimer:
    def __init__(self, *args, **kwargs):
        self._t0 = 0.0

    def start(self):
        self._t0 = perf_counter()
        return self

    def stop(self):
        return perf_counter() - self._t0


def _make_isolated_ir_b1(ir4):
    ro = type(ir4)(
        ir4.config,
        scene_collision_checker=ir4.scene_collision_checker,
        use_cuda_graph=False,
    )
    ro.rollout_instance_name = "interpolated_rollout"
    if hasattr(ir4, "transition_model") and hasattr(ir4.transition_model, "robot_dynamics"):
        ro.transition_model.robot_dynamics = ir4.transition_model.robot_dynamics
    ro.update_batch_size(1)
    return ro


def _make_timeopt_b1(ts, ir_b1):
    orig_to = ts._timeopt
    orig_ir = ts.additional_metrics_rollouts["interpolated_rollout"]
    ts._timeopt = None
    ts.additional_metrics_rollouts["interpolated_rollout"] = ir_b1
    try:
        to_b1 = ts._ensure_timeopt(1)
    finally:
        ts._timeopt = orig_to
        ts.additional_metrics_rollouts["interpolated_rollout"] = orig_ir
    from types import SimpleNamespace
    isolated = SimpleNamespace(_dense_reference_progress=None, _dense_reference_counts=None,
        additional_metrics_rollouts={"interpolated_rollout": ir_b1}, spline_layout=ts.spline_layout)
    to_b1._set_reference_samples = lambda prog, n: type(ts)._set_dense_reference_samples(isolated, prog, n)
    return to_b1


def _copy_goal_reg_b1(dst, src, lane_idx_t: torch.Tensor, dof: int):
    if dst is None or src is None:
        return
    if getattr(dst, "link_goal_poses", None) is not None and getattr(src, "link_goal_poses", None) is not None:
        sp, sq = src.link_goal_poses.position, src.link_goal_poses.quaternion
        dp, dq = dst.link_goal_poses.position, dst.link_goal_poses.quaternion
        dp.copy_(sp[:1, -1:].expand_as(dp) if sp.shape != dp.shape else sp)
        dq.copy_(sq[:1, -1:].expand_as(dq) if sq.shape != dq.shape else sq)
    if getattr(dst, "current_js", None) is not None and getattr(src, "current_js", None) is not None:
        sp = src.current_js.position
        dp = dst.current_js.position
        dp.copy_(sp[:1].expand_as(dp) if sp.shape != dp.shape else sp)
    if getattr(dst, "seed_goal_js", None) is not None and getattr(src, "seed_goal_js", None) is not None:
        sf = src.seed_goal_js.position.reshape(-1, dof)
        sel = sf[:1] if sf.shape[0] == 1 else sf.index_select(0, lane_idx_t)
        dst.seed_goal_js.position.copy_(sel.view_as(dst.seed_goal_js.position))
    if (
        getattr(dst, "seed_enable_implicit_goal_js", None) is not None
        and getattr(src, "seed_enable_implicit_goal_js", None) is not None
    ):
        se = src.seed_enable_implicit_goal_js.reshape(-1)
        sel_e = se[:1] if se.shape[0] == 1 else se.index_select(0, lane_idx_t)
        dst.seed_enable_implicit_goal_js.copy_(sel_e.view_as(dst.seed_enable_implicit_goal_js))
    if getattr(dst, "idxs_env", None) is not None and getattr(src, "idxs_env", None) is not None:
        dst.idxs_env.copy_(src.idxs_env[:1].view_as(dst.idxs_env))


@contextmanager
def install_p8b_trajopt_patch(ts, planner=None):
    """Capture B=4 and lossless B=1 TimeOpt finalization + W0 Lipschitz CppNPUGraphs."""
    from curobo._src.state.state_joint import JointState
    from curobo._src.transition.robot_state_transition_cfg import ControlSpace
    from curobo._src.solver.solver_trajopt_result import TrajOptSolverResult
    from v2_host_accel import npu_graph_capture_guard
    import curobo._src.transition.robot_state_transition as rst_mod
    import curobo._src.solver.solver_trajopt as st_mod
    import triton_v2_kinematics as tkin

    cpp_mod = load_p8b_cpp()
    orig_cas = rst_mod.RobotStateTransition.compute_augmented_state

    orig_st_timer = getattr(st_mod, "CudaEventTimer", None)
    p6a_mod = sys.modules.get("p6a_cpp_patch") or sys.modules.get("p8b_cpp_patch")
    orig_p6a_timer = getattr(p6a_mod, "CudaEventTimer", None) if p6a_mod is not None else None
    if getattr(ts, "_npu_disable_event_timers", False):
        st_mod.CudaEventTimer = _NoSyncTimer
        if p6a_mod is not None and orig_p6a_timer is not None:
            p6a_mod.CudaEventTimer = _NoSyncTimer

    # Allocate the 1-lane rollout before any 4-lane graphs bind their buffers.
    ir_source = ts.additional_metrics_rollouts["interpolated_rollout"]
    ir_b1 = _make_isolated_ir_b1(ir_source)
    to_b1 = _make_timeopt_b1(ts, ir_b1)
    orig_finalize = ts._finalize_result
    fin_b4_cache: Dict[tuple, Any] = {}
    fin_b1_cache: Dict[tuple, Any] = {}
    elig_cache: Dict[tuple, Any] = {}
    w0_cache: Dict[tuple, Any] = {}
    stats: Dict[str, int] = {
        "fin_graph_hits": 0,
        "fin_b1_hits": 0,
        "fin_b4_hits": 0,
        "fin_graph_captures": 0,
        "fin_b1_captures": 0,
        "fin_fallbacks": 0,
    }
    ts._p7b_stats = stats
    ts._p8b_planner = planner

    try:
        from triton_v2fast_timeopt_sparse import triton_sample_at_times as _triton_sample_fn
    except Exception:
        _triton_sample_fn = None

    def _build_res_from_out(rp, out_res, out_spline, out_val_dict, clone_dbg: bool = True):
        dbg = rp._clone_debug_info(rp._snapshot.debug_info) if clone_dbg else {}
        dbg["validation"] = out_val_dict
        return TrajOptSolverResult(
            success=out_res.success,
            solution=out_res.solution,
            js_solution=out_res.js_solution,
            position_error=out_res.position_error,
            rotation_error=out_res.rotation_error,
            goalset_index=out_res.goalset_index,
            solve_time=0.0,
            total_time=0.0,
            timeopt_time=0.0,
            timeopt_duration=out_res.timeopt_duration,
            interpolated_trajectory=out_res.interpolated_trajectory,
            interpolated_last_tstep=out_res.interpolated_last_tstep,
            optimized_seeds=out_res.optimized_seeds,
            spline_trajectory=out_spline,
            seed_rank=out_res.seed_rank,
            batch_size=out_res.batch_size,
            num_seeds=out_res.num_seeds,
            trajectory_source=out_res.trajectory_source,
            position_tolerance=out_res.position_tolerance,
            orientation_tolerance=out_res.orientation_tolerance,
            minimum_trajectory_dt=out_res.minimum_trajectory_dt,
            maximum_trajectory_dt=out_res.maximum_trajectory_dt,
            debug_info=dbg,
        )

    def _capture_graph(dev, body_fn):
        gc.collect()
        torch.npu.synchronize(dev)
        cur_s = torch.npu.current_stream(dev)
        cap_s = torch.npu.Stream(device=dev)

        cap_s.wait_stream(cur_s)
        with torch.npu.stream(cap_s):
            with npu_graph_capture_guard(), torch.no_grad():
                for _ in range(2):
                    body_fn()
        cur_s.wait_stream(cap_s)
        torch.npu.synchronize(dev)

        g = cpp_mod.P8BNpuGraph()
        cap_s.wait_stream(cur_s)
        with torch.npu.stream(cap_s):
            with npu_graph_capture_guard(), torch.no_grad():
                g.capture_begin(0, 0)
                outs = body_fn()
                g.capture_end()
        cur_s.wait_stream(cap_s)
        torch.npu.synchronize(dev)
        g.replay()
        torch.npu.synchronize(dev)
        return g, outs

    def get_elig_graph(rp):
        snap = rp._snapshot
        key = (snap.path_valid.data_ptr(), snap.position_error.data_ptr(), snap.rotation_error.data_ptr())
        ent = elig_cache.get(key)
        if ent is not None:
            return ent
        dev = snap.path_valid.device
        pos_tol = float(rp._config.position_tolerance)
        rot_tol = float(rp._config.orientation_tolerance)
        elig_dev = torch.zeros(snap.path_valid.numel(), device=dev, dtype=torch.uint8)

        def _elig_body():
            m = (
                snap.path_valid
                & (snap.position_error < pos_tol)
                & (snap.rotation_error < rot_tol)
            ).reshape(-1).to(torch.uint8)
            elig_dev.copy_(m)
            return elig_dev

        g_elig, _ = _capture_graph(dev, _elig_body)
        ent = (g_elig, elig_dev)
        elig_cache[key] = ent
        return ent

    def get_fin_b4(current_state, num_seeds: int, return_seeds: int):
        rp = ts._result_processor
        snap = rp._snapshot
        bs = int(rp._batch_size)
        lanes = bs * int(num_seeds)
        ptrs = (
            snap.actions.data_ptr(),
            snap.js_solution.dt.data_ptr(),
            snap.js_solution.position.data_ptr(),
            snap.success.data_ptr(),
            int(rp._goalset_index_count),
        )
        key = (bs, int(num_seeds), int(return_seeds), lanes, ptrs)
        ent = fin_b4_cache.get(key)
        if ent is not None:
            return ent
        if cpp_mod is None or len(fin_b4_cache) >= 4:
            return None
        timeopt = ts._ensure_timeopt(lanes)
        ir = timeopt.rollout
        if not hasattr(ir, "_compute_metrics_from_state_impl"):
            return None

        dev = current_state.position.device
        in_cur_pos = current_state.position.detach().clone().contiguous()
        start_static = JointState(position=in_cur_pos, joint_names=current_state.joint_names)
        offsets = torch.arange(bs, device=dev)[:, None] * int(num_seeds)

        opt = timeopt.optimizer
        if getattr(opt, "_reference", None) is not True and hasattr(opt, "_setup_path"):
            opt._setup_path(True)

        def _fin_body():
            prev_skip = getattr(tkin, "SKIP_AOS_SPHERES_ON_NOGRAD", False)
            prev_opt_g = getattr(opt, "_use_npu_graph", False)
            prev_sample = opt.sample
            prev_ir_cms = ir.compute_metrics_from_state
            prev_tm_cas = ir.transition_model.compute_augmented_state
            tkin.SKIP_AOS_SPHERES_ON_NOGRAD = True
            opt._use_npu_graph = False
            if _triton_sample_fn is not None:
                def _direct_triton_sample(times):
                    states, prog = _triton_sample_fn(
                        opt._controls, opt._start_boundary, opt._goal, opt._timing,
                        opt._basis.polynomial, opt._nodes, opt._weights, opt._times,
                        times, opt._success, opt._stationary, int(not opt._reference),
                    )
                    opt._sample_progress = prog
                    return JointState(
                        position=states[0], velocity=states[1], acceleration=states[2], jerk=states[3],
                        joint_names=opt._result.joint_state.joint_names,
                    )
                opt.sample = _direct_triton_sample
            ir.compute_metrics_from_state = ir._compute_metrics_from_state_impl
            ir.transition_model.compute_augmented_state = lambda js, idxs_env=None: orig_cas(ir.transition_model, js, idxs_env=idxs_env)
            try:
                native_in = rp.get_interpolation_input()
                interpolated, counts, timeopt_success, timeopt_duration = timeopt.timeopt(
                    native_in, start_static, int(num_seeds)
                )
                to_succ_v = timeopt_success.view(bs, int(num_seeds))
                to_dur_v = timeopt_duration.view(bs, int(num_seeds))
                rp._bound_interpolated_trajectory = interpolated.view(bs, int(num_seeds), interpolated.shape[-2], ts.action_dim)
                if rp._return_seeds != int(return_seeds):
                    rp.update_batch_size(bs, int(num_seeds), int(return_seeds))
                rp._finalize_graph_impl(counts.view(bs, int(num_seeds)), to_succ_v, to_dur_v)
                out_res = rp._final_result
                spline = opt._spline_trajectory()
                if int(return_seeds) != int(num_seeds):
                    spline = spline._select((offsets + out_res.seed_rank).reshape(-1))
                masks = timeopt.validation_masks
                val_dict = {}
                for name, values in masks.items():
                    values = values.reshape(bs, int(num_seeds))
                    sel = (
                        values
                        if int(return_seeds) == int(num_seeds)
                        else values.gather(1, out_res.seed_rank[:, : int(return_seeds)])
                    )
                    val_dict[name] = sel.clone()
                return out_res, spline, val_dict
            finally:
                tkin.SKIP_AOS_SPHERES_ON_NOGRAD = prev_skip
                opt._use_npu_graph = prev_opt_g
                opt.sample = prev_sample
                ir.compute_metrics_from_state = prev_ir_cms
                ir.transition_model.compute_augmented_state = prev_tm_cas

        g_fin, (out_res, out_spline, out_val_dict) = _capture_graph(dev, _fin_body)
        stats["fin_graph_captures"] += 1
        ent = (g_fin, in_cur_pos, ptrs, out_res, out_spline, out_val_dict, offsets)
        fin_b4_cache[key] = ent
        return ent

    def get_fin_b1(current_state, num_seeds: int, return_seeds: int):
        rp = ts._result_processor
        snap = rp._snapshot
        bs = int(rp._batch_size)
        if bs != 1 or int(num_seeds) != 4 or int(return_seeds) != 1 or cpp_mod is None:
            return None
        ptrs = (
            snap.actions.data_ptr(),
            snap.js_solution.dt.data_ptr(),
            snap.js_solution.position.data_ptr(),
            snap.success.data_ptr(),
            int(rp._goalset_index_count),
        )
        key = (bs, int(num_seeds), int(return_seeds), ptrs)
        ent = fin_b1_cache.get(key)
        if ent is not None:
            return ent
        if len(fin_b1_cache) >= 4:
            return None

        ir4 = ts.additional_metrics_rollouts.get("interpolated_rollout", None)
        if ir4 is None or not hasattr(ir4, "_compute_metrics_from_state_impl"):
            return None

        dev = current_state.position.device
        dof = int(ts.action_dim)
        K = int(ts.action_horizon)
        if not hasattr(ir_b1, "_compute_metrics_from_state_impl"):
            return None

        # Pre-initialize ir_b1 goal registry from current ts.core._goal_buffer once before capture
        gb_cur = getattr(ts.core, "_goal_buffer", None)
        if gb_cur is not None:
            goal1 = gb_cur.clone()
            goal1.num_seeds = 1
            pose = goal1.link_goal_poses
            if pose is not None and pose.horizon > 1:
                goal1.link_goal_poses = type(pose)(tool_frames=pose.tool_frames,
                    position=pose.position[:, -1:].clone(), quaternion=pose.quaternion[:, -1:].clone())
            for field in vars(goal1):
                value = getattr(goal1, field)
                if field.startswith("idxs_") and torch.is_tensor(value):
                    setattr(goal1, field, value[:1].contiguous().clone())
            if goal1.seed_goal_js is not None:
                seed = goal1.seed_goal_js
                goal1.seed_goal_js = JointState.from_position(seed.position[:, :1].clone(), joint_names=seed.joint_names)
                if seed.dt is not None:
                    goal1.seed_goal_js.dt = seed.dt.reshape(1, -1)[:, :1].clone()
            if goal1.seed_enable_implicit_goal_js is not None:
                goal1.seed_enable_implicit_goal_js = goal1.seed_enable_implicit_goal_js.reshape(1, -1)[:, :1].clone()
            ir_b1.update_params(goal=goal1)

        in_cur_pos = current_state.position.detach().clone().contiguous()
        in_lane_idx = torch.zeros((1,), device=dev, dtype=torch.int64)
        start_static = JointState(position=in_cur_pos, joint_names=current_state.joint_names)
        native_all = rp.get_interpolation_input()
        nat1_pos = torch.empty_like(native_all.position[:1])
        native1 = JointState.from_position(nat1_pos, joint_names=native_all.joint_names)
        native1.control_space = native_all.control_space
        native1.knot = torch.zeros((1, K, dof), device=dev, dtype=torch.float32)
        native1.knot_dt = torch.ones((1,), device=dev, dtype=torch.float32)
        inf_t = torch.tensor([[float("inf")]], device=dev, dtype=torch.float32)

        opt = to_b1.optimizer
        if getattr(opt, "_reference", None) is not True and hasattr(opt, "_setup_path"):
            opt._setup_path(True)

        def _fin_b1_body():
            prev_skip = getattr(tkin, "SKIP_AOS_SPHERES_ON_NOGRAD", False)
            prev_opt_g = getattr(opt, "_use_npu_graph", False)
            prev_sample = opt.sample
            prev_ir_cms = ir_b1.compute_metrics_from_state
            prev_tm_cas = ir_b1.transition_model.compute_augmented_state
            tkin.SKIP_AOS_SPHERES_ON_NOGRAD = True
            opt._use_npu_graph = False
            if _triton_sample_fn is not None:
                def _direct_triton_sample(times):
                    states, prog = _triton_sample_fn(
                        opt._controls, opt._start_boundary, opt._goal, opt._timing,
                        opt._basis.polynomial, opt._nodes, opt._weights, opt._times,
                        times, opt._success, opt._stationary, int(not opt._reference),
                    )
                    opt._sample_progress = prog
                    return JointState(
                        position=states[0], velocity=states[1], acceleration=states[2], jerk=states[3],
                        joint_names=opt._result.joint_state.joint_names,
                    )
                opt.sample = _direct_triton_sample
            ir_b1.compute_metrics_from_state = ir_b1._compute_metrics_from_state_impl
            ir_b1.transition_model.compute_augmented_state = lambda js, idxs_env=None: orig_cas(ir_b1.transition_model, js, idxs_env=idxs_env)
            try:
                nat_now = rp.get_interpolation_input()
                native1.knot.copy_(nat_now.knot.index_select(0, in_lane_idx))
                native1.knot_dt.copy_(nat_now.knot_dt.index_select(0, in_lane_idx))
                native1.position.copy_(nat_now.position.index_select(0, in_lane_idx))

                if ir_b1.start_state is not None:
                    ir_b1.start_state.position.copy_(in_cur_pos.expand_as(ir_b1.start_state.position))
                _copy_goal_reg_b1(ir_b1._metrics_goal, ir4._metrics_goal, in_lane_idx, dof)
                _copy_goal_reg_b1(ir_b1._num_particles_goal, ir4._num_particles_goal, in_lane_idx, dof)

                interpolated1, counts1, to_succ1, to_dur1 = to_b1.timeopt(native1, start_static, 1)
                final_succ1 = (to_succ1.view(1, 1) & torch.isfinite(to_dur1).view(1, 1))
                fb_lane = torch.argmin(snap.seed_cost, dim=-1, keepdim=True)
                out_rank = torch.where(final_succ1, in_lane_idx.view(1, 1), fb_lane)
                flat_idx = out_rank.view(1)
                total_cost1 = torch.where(final_succ1, to_dur1.view(1, 1), inf_t)

                sol_1 = snap.actions.view(4, K, dof).index_select(0, flat_idx).view(1, 1, K, dof)
                js_1 = rp._get_full_dof_from_solution(rp._select_joint_state(snap.js_solution, flat_idx, 1))
                js_1.knot_dt = js_1.dt * rp._config.interpolation_steps
                js_1.knot = sol_1
                pos_err_1 = snap.position_error.view(4).index_select(0, flat_idx).view(1, 1)
                rot_err_1 = snap.rotation_error.view(4).index_select(0, flat_idx).view(1, 1)
                gs_idx_1 = (
                    rp._select_tensor(snap.goalset_index[..., : rp._goalset_index_count], flat_idx, 1)
                    if rp._goalset_index_count > 0 else None
                )
                H_full = int(interpolated1.shape[-2])
                interp_1 = rp._get_full_dof_from_solution(interpolated1.view(1, 1, H_full, dof))
                counts_1 = counts1.view(1, 1).clone()
                dur_1 = to_dur1.view(1, 1).clone()
                spline_1 = opt._spline_trajectory()
                val_dict_1 = {name: values.reshape(1, 1).clone() for name, values in to_b1.validation_masks.items()}

                out_res_1 = TrajOptSolverResult(
                    success=final_succ1.clone(),
                    solution=sol_1,
                    js_solution=js_1,
                    position_error=pos_err_1,
                    rotation_error=rot_err_1,
                    goalset_index=gs_idx_1,
                    solve_time=0.0,
                    total_time=0.0,
                    debug_info={},
                    optimized_seeds=sol_1,
                    metrics=None,
                    position_tolerance=rp._config.position_tolerance,
                    orientation_tolerance=rp._config.orientation_tolerance,
                    seed_rank=out_rank.clone(),
                    timeopt_duration=dur_1,
                    seed_cost=total_cost1.clone(),
                    batch_size=1,
                    num_seeds=1,
                    total_cost_reshaped=total_cost1.clone(),
                    interpolated_trajectory=interp_1,
                    interpolated_last_tstep=counts_1,
                    interpolated_metrics=None,
                    minimum_trajectory_dt=rp._config.minimum_trajectory_dt,
                    maximum_trajectory_dt=rp._config.maximum_trajectory_dt,
                )
                return out_res_1, spline_1, val_dict_1
            finally:
                tkin.SKIP_AOS_SPHERES_ON_NOGRAD = prev_skip
                opt._use_npu_graph = prev_opt_g
                opt.sample = prev_sample
                ir_b1.compute_metrics_from_state = prev_ir_cms
                ir_b1.transition_model.compute_augmented_state = prev_tm_cas

        g_fin_1, (out_res_1, out_spline_1, out_val_dict_1) = _capture_graph(dev, _fin_b1_body)
        stats["fin_b1_captures"] += 1
        ent = (g_fin_1, in_cur_pos, in_lane_idx, out_res_1, out_spline_1, out_val_dict_1, (ir_b1, to_b1, native1, start_static, inf_t, gb_cur))
        fin_b1_cache[key] = ent
        return ent

    def get_w0_graph(cert, out_res):
        if cert is None or getattr(cert, "_wave0_graph", None) is None or cpp_mod is None:
            return None
        it = getattr(out_res, "interpolated_trajectory", None)
        tstep = getattr(out_res, "interpolated_last_tstep", None)
        if it is None or tstep is None or tstep.numel() != 1:
            return None
        if it.position.shape[-1] < cert.dof or it.position.stride(-1) != 1:
            return None
        key = (
            id(cert),
            it.position.data_ptr(),
            it.velocity.data_ptr(),
            it.acceleration.data_ptr(),
            it.jerk.data_ptr(),
            tstep.data_ptr(),
        )
        g = w0_cache.get(key)
        if g is not None:
            return g
        if len(w0_cache) >= 16:
            return None

        def _w0_body():
            return cert.wave0_body_from_res_tensors(it.position, it.velocity, it.acceleration, it.jerk, tstep)

        g_w0, _ = _capture_graph(it.position.device, _w0_body)
        w0_cache[key] = g_w0
        return g_w0

    def p8b_finalize_result(
        current_state: JointState,
        num_seeds: int,
        return_seeds: int,
        seed_valid_mask=None,
    ) -> TrajOptSolverResult:
        rp = ts._result_processor
        if (
            cpp_mod is None
            or current_state.position.device.type != "npu"
            or not ts.config.enable_timeopt
            or seed_valid_mask is not None
            or not getattr(rp, "_use_cuda_graph", False)
            or not bool(getattr(ts, "_npu_prechecked_static", False))
        ):
            stats["fin_fallbacks"] += 1
            return orig_finalize(current_state, num_seeds, return_seeds, seed_valid_mask=seed_valid_mask)

        snap = getattr(rp, "_snapshot", None)
        if snap is None or snap.js_solution.control_space != ControlSpace.BSPLINE_3:
            stats["fin_fallbacks"] += 1
            return orig_finalize(current_state, num_seeds, return_seeds, seed_valid_mask=seed_valid_mask)

        bs = int(rp._batch_size)
        if fin_b1_cache and bs == 1 and int(num_seeds) == 4 and int(return_seeds) == 1:
            get_fin_b4(current_state, num_seeds, return_seeds)
            g_elig, elig_dev = get_elig_graph(rp)
            ent_b1 = get_fin_b1(current_state, num_seeds, return_seeds)
            if ent_b1 is not None:
                g_elig.replay()
                elig_list = elig_dev.cpu().tolist()
                if sum(1 for x in elig_list if x) == 1:
                    k_elig = elig_list.index(1)
                    g_fin_1, in_cur_pos, in_lane_idx, out_res, out_spline, out_val_dict, _ = ent_b1
                    in_lane_idx.fill_(k_elig)
                    in_cur_pos.copy_(current_state.position)
                    g_fin_1.replay()
                    rp._has_result = True
                    rp._is_ranked = True
                    stats["fin_graph_hits"] += 1
                    stats["fin_b1_hits"] += 1
                    return _build_res_from_out(rp, out_res, out_spline, out_val_dict)

        ent_b4 = get_fin_b4(current_state, num_seeds, return_seeds)
        if ent_b4 is None:
            stats["fin_fallbacks"] += 1
            return orig_finalize(current_state, num_seeds, return_seeds, seed_valid_mask=seed_valid_mask)
        g_fin, in_cur_pos, _, out_res, out_spline, out_val_dict, _ = ent_b4
        in_cur_pos.copy_(current_state.position)
        g_fin.replay()
        rp._has_result = True
        rp._is_ranked = True
        stats["fin_graph_hits"] += 1
        stats["fin_b4_hits"] += 1
        return _build_res_from_out(rp, out_res, out_spline, out_val_dict)

    ts._p8b_fin = {
        "get_elig_graph": get_elig_graph,
        "get_fin_b4": get_fin_b4,
        "get_fin_b1": get_fin_b1,
        "get_w0_graph": get_w0_graph,
        "build_res": _build_res_from_out,
        "capture_graph": _capture_graph,
        "stats": stats,
        "cpp_mod": cpp_mod,
    }
    ts._finalize_result = p8b_finalize_result
    try:
        yield stats
    finally:
        ts._finalize_result = orig_finalize
        if orig_st_timer is not None:
            st_mod.CudaEventTimer = orig_st_timer
        if p6a_mod is not None and orig_p6a_timer is not None:
            p6a_mod.CudaEventTimer = orig_p6a_timer
