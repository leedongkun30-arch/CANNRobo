"""Phase 7B host-gap & graph fusion patch for TrajOpt finalization and timers."""
from __future__ import annotations

import gc
import os
import sys
import importlib.util
from contextlib import contextmanager
from time import perf_counter
from typing import Any, Dict

import torch

_P6B_CPP = None

def _load_cpp():
    global _P6B_CPP
    if _P6B_CPP is not None:
        return _P6B_CPP if _P6B_CPP is not False else None
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(os.path.dirname(here), "p6b_cpp_direct.so"),
        os.path.join(here, "p6b_cpp_direct.so"),
    ):
        if os.path.exists(cand):
            spec = importlib.util.spec_from_file_location("p6b_cpp_direct", cand)
            mod = importlib.util.module_from_spec(spec)
            sys.modules.setdefault("p6b_cpp_direct", mod)
            spec.loader.exec_module(mod)
            _P6B_CPP = mod
            return mod
    _P6B_CPP = False
    return None


class _NoSyncTimer:
    def __init__(self, *args, **kwargs):
        self._t0 = 0.0

    def start(self):
        self._t0 = perf_counter()
        return self

    def stop(self):
        return perf_counter() - self._t0


@contextmanager
def install_p7b_trajopt_patch(ts):
    """Capture TrajOpt _finalize_result (TimeOpt + rollout validation + rp.finalize + spline) in one CppNPUGraph."""
    from curobo._src.state.state_joint import JointState
    from curobo._src.transition.robot_state_transition_cfg import ControlSpace
    from curobo._src.solver.solver_trajopt_result import TrajOptSolverResult
    from v2_host_accel import npu_graph_capture_guard
    import curobo._src.transition.robot_state_transition as rst_mod
    import curobo._src.solver.solver_trajopt as st_mod
    import triton_v2_kinematics as tkin

    cpp_mod = _load_cpp()
    orig_cas = rst_mod.RobotStateTransition.compute_augmented_state

    # Patch CudaEventTimer in p6a_cpp_patch and solver_trajopt when event timers are disabled
    orig_st_timer = getattr(st_mod, "CudaEventTimer", None)
    p6a_mod = sys.modules.get("p6a_cpp_patch")
    orig_p6a_timer = getattr(p6a_mod, "CudaEventTimer", None) if p6a_mod is not None else None
    if getattr(ts, "_npu_disable_event_timers", False):
        st_mod.CudaEventTimer = _NoSyncTimer
        if p6a_mod is not None and orig_p6a_timer is not None:
            p6a_mod.CudaEventTimer = _NoSyncTimer

    orig_finalize = ts._finalize_result
    fin_cache: Dict[tuple, Any] = {}
    stats = {"fin_graph_hits": 0, "fin_graph_captures": 0, "fin_fallbacks": 0}
    ts._p7b_stats = stats

    def p7b_finalize_result(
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
        lanes = bs * int(num_seeds)
        ptrs = (
            snap.actions.data_ptr(),
            snap.js_solution.dt.data_ptr(),
            snap.js_solution.position.data_ptr(),
            snap.success.data_ptr(),
        )
        key = (bs, int(num_seeds), int(return_seeds), lanes, ptrs)
        ent = fin_cache.get(key)

        if ent is not None:
            g_fin, in_cur_pos, _, out_res, out_spline, out_val_dict, offsets = ent
            in_cur_pos.copy_(current_state.position)
            g_fin.replay()
            rp._has_result = True
            rp._is_ranked = True
            stats["fin_graph_hits"] += 1
            dbg = rp._clone_debug_info(rp._snapshot.debug_info)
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

        # First-time capture of fused CppNPUGraph g_finalize
        native = rp.get_interpolation_input()
        if len(fin_cache) >= 4:
            stats["fin_fallbacks"] += 1
            return orig_finalize(current_state, num_seeds, return_seeds, seed_valid_mask=seed_valid_mask)
        timeopt = ts._ensure_timeopt(lanes)
        ir = timeopt.rollout
        if not hasattr(ir, "_compute_metrics_from_state_impl"):
            stats["fin_fallbacks"] += 1
            return orig_finalize(current_state, num_seeds, return_seeds, seed_valid_mask=seed_valid_mask)

        dev = current_state.position.device
        in_cur_pos = current_state.position.detach().clone().contiguous()
        start_static = JointState(position=in_cur_pos, joint_names=current_state.joint_names)
        offsets = torch.arange(bs, device=dev)[:, None] * int(num_seeds)
        ptrs = (
            native.knot.data_ptr(),
            native.knot_dt.data_ptr(),
            native.position.data_ptr(),
            rp._snapshot.success.data_ptr(),
        )

        # Pre-setup reference mode on optimizer before graph capture
        opt = timeopt.optimizer
        if getattr(opt, "_reference", None) is not True and hasattr(opt, "_setup_path"):
            opt._setup_path(True)

        # Prepare direct triton sampler wrapper when _use_npu_graph=False inside capture
        try:
            from triton_v2fast_timeopt_sparse import triton_sample_at_times as _triton_sample_fn
        except Exception:
            _triton_sample_fn = None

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
                rp._finalize_graph_impl(
                    counts.view(bs, int(num_seeds)),
                    to_succ_v,
                    to_dur_v,
                )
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

        gc.collect()
        torch.npu.synchronize(dev)
        cur_s = torch.npu.current_stream(dev)
        cap_s = torch.npu.Stream(device=dev)

        cap_s.wait_stream(cur_s)
        with torch.npu.stream(cap_s):
            with npu_graph_capture_guard(), torch.no_grad():
                for _ in range(2):
                    _fin_body()
        cur_s.wait_stream(cap_s)
        torch.npu.synchronize(dev)

        in_cur_pos.copy_(current_state.position)
        g_fin = cpp_mod.CppNPUGraph()
        cap_s.wait_stream(cur_s)
        with torch.npu.stream(cap_s):
            with npu_graph_capture_guard(), torch.no_grad():
                g_fin.capture_begin(0, 0)
                out_res, out_spline, out_val_dict = _fin_body()
                g_fin.capture_end()
        cur_s.wait_stream(cap_s)
        torch.npu.synchronize(dev)
        g_fin.replay()
        torch.npu.synchronize(dev)

        ent = (g_fin, in_cur_pos, ptrs, out_res, out_spline, out_val_dict, offsets)
        fin_cache[key] = ent
        stats["fin_graph_captures"] += 1
        rp._has_result = True
        rp._is_ranked = True

        dbg = rp._clone_debug_info(rp._snapshot.debug_info)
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

    ts._finalize_result = p7b_finalize_result
    try:
        yield stats
    finally:
        ts._finalize_result = orig_finalize
        if orig_st_timer is not None:
            st_mod.CudaEventTimer = orig_st_timer
        if p6a_mod is not None and orig_p6a_timer is not None:
            p6a_mod.CudaEventTimer = orig_p6a_timer
