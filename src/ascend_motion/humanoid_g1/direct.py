"""Phase 6 Stream 6B: C++ Native DirectTimeOpt Dispatcher + E2E Fast-Path Mega-Graphs."""
from __future__ import annotations

import gc
import os
import importlib.util
from pathlib import Path
from time import perf_counter
from typing import Optional

import torch
import numpy as np


def _load_p6b_cpp():
    import p6b_cpp_direct
    return p6b_cpp_direct


class P6BDirectFastPath:
    def __init__(self, planner, cp_ctx, lip_cert, *, enable_lin: bool = True, enable_arch: bool = True, prefer_fit4: bool = False):
        self.planner = planner
        self.cp_ctx = cp_ctx
        self.lip_cert = lip_cert
        self.enable_lin = bool(enable_lin)
        self.enable_arch = bool(enable_arch)
        self.prefer_fit4 = bool(prefer_fit4 or os.environ.get("AM_P6B_PREFER_FIT4") == "1")
        self._last_is_lin = False
        self.cpp_mod = _load_p6b_cpp()
        self.disp = self.cpp_mod.CppDirectDispatcher()
        self.device = planner.trajopt_solver.device_cfg.device
        self.dof = int(planner.trajopt_solver.action_dim)
        self.K = int(planner.trajopt_solver.action_horizon)
        self.captured = False
        self._skip_cert1_once = False
        self._skip_eval_once = False
        self._knots4_stash = None
        self._false_succ = torch.zeros((1, 1), device=self.device, dtype=torch.bool)
        self._fail_eval_res = None
        self._using_ik_res_o = False
        self._ik_stash = None
        self._sl_stash = None
        self._tier2_fit4_cand = None
        self._gs_cache = {}
        self.stats = {
            "calls": 0,
            "lin_cert_hits": 0,
            "arch_cert_hits": 0,
            "fit4_cert_hits": 0,
            "tier2_fit1_hits": 0,
            "tier2_fit4_hits": 0,
            "wave1_npu_hits": 0,
            "wave1_rescues": 0,
            "fallbacks": 0,
            "cpp_ms": 0.0,
            "skips": 0,
            "skip_reason": "",
        }

    def prewarm(self, warm_start_q, warm_goal_pose):
        if self.captured:
            return
        from curobo._src.state.state_joint import JointState
        from curobo._src.types.tool_pose import GoalToolPose
        from v2_host_accel import npu_graph_capture_guard

        planner = self.planner
        ts = planner.trajopt_solver
        ik_s = planner.ik_solver
        sik_s = getattr(ik_s, "seed_ik_solver", None)
        sl = self.cp_ctx["shortlist"]
        cert_cascade = self.cp_ctx["certifier"]
        c1 = cert_cascade.cert1
        c4 = cert_cascade.cert4
        ik_coll_eval = self.cp_ctx.get("ik_coll_eval", None)
        seed_fitter_4 = getattr(planner, "graph_seed_fitter", None)
        if sik_s is None or sl is None or sl._fused_t1_graph is None or seed_fitter_4 is None:
            print(
                f"[P6B] prewarm abort: sik={sik_s is not None} sl={sl is not None} "
                f"fused_t1={getattr(sl, str(), None) is not None} sf4={seed_fitter_4 is not None}",
                flush=True,
            )
            return

        dev = self.device
        dof = self.dof
        K = self.K
        n_traj = int(ts.config.num_seeds)
        n_ik_eval = int(ik_s.config.num_seeds)
        m_wide = int(sik_s.config.num_seeds)

        self._in_q_start = torch.tensor(warm_start_q, device=dev, dtype=torch.float32).reshape(1, dof).contiguous()
        g_warm = warm_goal_pose.reorder_links(ik_s.kinematics.tool_frames)
        self._in_gp = g_warm.position.clone().contiguous()
        self._in_gq = g_warm.quaternion.clone().contiguous()
        self._gtp_buf = GoalToolPose(
            tool_frames=list(ik_s.kinematics.tool_frames),
            position=self._in_gp,
            quaternion=self._in_gq,
        )
        self._check_vaj = torch.zeros((3, dof), device=dev, dtype=torch.float32)
        self._check_rows = self._check_vaj.unbind(0)
        self._sl_meta_npu = torch.zeros((16,), device=dev, dtype=torch.float32)
        self._end_meta_npu = torch.zeros((12,), device=dev, dtype=torch.float32)

        # Multi-frame goals require the same full IK refinement as TrajOpt.
        # Preserve the graph input storage while refreshing each ranked solution.
        self._ik_thresh=0.5
        self._n_traj=n_traj
        ik_res=ik_s.solve_pose(self._gtp_buf,return_seeds=n_traj,
                              current_state=JointState.from_position(self._in_q_start,
                              joint_names=list(planner.joint_names)))
        # solve_pose may return the graph-owned object on every replay.
        # Replace fields only on a private view, never on the captured result.
        from copy import copy
        ik_res=copy(ik_res)
        for name in ("solution","success","position_error","rotation_error"):
            setattr(ik_res,name,getattr(ik_res,name).clone())

        self._cur_js_c1 = JointState(
            position=self._in_q_start,
            velocity=c1._cur_zero,
            acceleration=c1._cur_zero,
            jerk=c1._cur_zero,
            joint_names=c1.joint_names,
        )

        for cert in (c1,c4):
            q=self._in_q_start.expand(cert.lanes,-1).contiguous()
            current=cert._normalize_current_state(self._cur_js_c1)
            cert._update_goal_for_ro(cert.ir_fast,False,ts.core._solve_state,
                                     self._gtp_buf,current,True,q,None,None)
        ro4 = c4.ir_fast
        if c4._ones_imp is None:
            ref4 = ro4._num_particles_goal.seed_enable_implicit_goal_js
            if ref4 is not None:
                c4._ones_imp = torch.ones_like(ref4)
                c4._zeros_imp = torch.zeros_like(ref4)
        self._cur_js_c4 = JointState(
            position=self._in_q_start,
            velocity=c4._cur_zero,
            acceleration=c4._cur_zero,
            jerk=c4._cur_zero,
            joint_names=c4.joint_names,
        )
        seed_fitter_4._initialize_normal_operator()
        self._fit4_cur_pos = torch.zeros((4, dof), device=dev, dtype=torch.float32)
        self._fit4_js = JointState(position=self._fit4_cur_pos)
        self._fit4_st_tup = seed_fitter_4._start(self._fit4_js)

        fitter_1 = type(seed_fitter_4).from_transition_model(ts.transition_model, 1, use_cuda_graph=False)
        fitter_1._initialize_normal_operator()
        self._fitter_1 = fitter_1
        H_roll = int(fitter_1.config.rollout_horizon)
        sl_h = int(sl.H)
        t_up = torch.linspace(0.0, float(sl_h - 1), H_roll, dtype=torch.float32)
        lo = t_up.floor().long().clamp(0, sl_h - 2)
        w = t_up - lo.float()
        m_cpu = torch.zeros((H_roll, sl_h), dtype=torch.float32)
        rows = torch.arange(H_roll, dtype=torch.long)
        m_cpu[rows, lo] = 1.0 - w
        m_cpu[rows, lo + 1] += w
        self._M_up_1 = m_cpu.to(device=dev).contiguous()
        self._fit1_cur_pos = torch.zeros((1, dof), device=dev, dtype=torch.float32)
        self._fit1_js = JointState(position=self._fit1_cur_pos)
        self._fit1_st_tup = fitter_1._start(self._fit1_js)

        pos_lim = ts.transition_model.get_state_bounds().position
        lo_lim, hi_lim = pos_lim[0].to(dev), pos_lim[1].to(dev)
        q_mid = (0.5 * (lo_lim + hi_lim)).unsqueeze(0).contiguous()
        span = float((hi_lim[0] - lo_lim[0]).item())
        delta = min(0.05, max(1e-3, 0.25 * span))
        import curobo._src.motion.motion_planner as mp_mod
        z_js = JointState.from_position(q_mid, joint_names=list(planner.joint_names))
        o_cfg = (q_mid + delta).unsqueeze(1).repeat(1, 1, 1)
        fitted_lin = mp_mod._fit_linear_seed_trajectories_eager(z_js, o_cfg, K, fitter_1)
        self._alpha_lin = ((fitted_lin[0, 0, :, 0] - q_mid[0, 0]) / delta).detach().view(1, K, 1).contiguous()

        dt_i = float(ts.config.interpolation_dt)
        fast_lim = (c1.fast_capacity - 1) * dt_i - 1e-4
        full_lim = (c1.full_capacity - 1) * dt_i
        fast_lim4 = (c4.fast_capacity - 1) * dt_i - 1e-4
        full_lim4 = (c4.full_capacity - 1) * dt_i
        ro1 = c1.ir_fast
        if c1._ones_imp is None:
            ref_impl = ro1._num_particles_goal.seed_enable_implicit_goal_js
            if ref_impl is not None:
                c1._ones_imp = torch.ones_like(ref_impl)
                c1._zeros_imp = torch.zeros_like(ref_impl)

        def _ik_sl_body():
            nz_t = torch.count_nonzero(ik_res.success)

            ik_succ_f = ik_res.success.reshape(n_traj)
            first_good = torch.argmax(ik_succ_f.to(torch.int32)).view(1)
            good_sol = ik_res.solution.reshape(n_traj, dof).index_select(0, first_good).view(1, 1, dof)
            seed_filled = torch.where(ik_succ_f.view(1, n_traj, 1), ik_res.solution.view(1, n_traj, dof), good_sol)

            sl._in_q_start.copy_(self._in_q_start.view(1, 1, dof))
            sl._in_ik_goals[:n_traj].copy_(seed_filled[0])
            sl._in_ik_valid[:n_traj].copy_(ik_succ_f)
            sl_paths, sl_goals, sl_gs, sl_meta15 = sl._fused_t1_body()

            self._sl_meta_npu[:15].copy_(sl_meta15)
            count_checked = torch.where((self._check_vaj != 0).any(), -1., nz_t.to(torch.float32))
            self._sl_meta_npu[15:16].copy_(count_checked.view(1))
            return ik_res, seed_filled, sl_paths, sl_goals, sl_gs

        def _c1_w0_tail(knots_1, sl_goals, sl_gs, ik_res):
            c1._knot_buf.copy_(knots_1)
            c1._pos_buf[:, 0, :].copy_(self._in_q_start.view(1, dof))
            c1._pos_buf[:, 1, :].copy_(sl_goals[0:1])
            ro1.start_state.position.copy_(self._in_q_start.expand_as(ro1.start_state.position))
            if ro1.start_state.velocity is not None:
                ro1.start_state.velocity.copy_(c1._cur_zero.expand_as(ro1.start_state.velocity))
            if ro1.start_state.acceleration is not None:
                ro1.start_state.acceleration.copy_(c1._cur_zero.expand_as(ro1.start_state.acceleration))
            if ro1.start_state.jerk is not None:
                ro1.start_state.jerk.copy_(c1._cur_zero.expand_as(ro1.start_state.jerk))
            for g_dst in (ro1._metrics_goal, ro1._num_particles_goal):
                if g_dst.link_goal_poses is not None:
                    dst_p = g_dst.link_goal_poses.position
                    dst_q = g_dst.link_goal_poses.quaternion
                    dst_p.copy_(self._in_gp.expand_as(dst_p) if self._in_gp.shape != dst_p.shape else self._in_gp)
                    dst_q.copy_(self._in_gq.expand_as(dst_q) if self._in_gq.shape != dst_q.shape else self._in_gq)
                if g_dst.current_js is not None:
                    g_dst.current_js.position.copy_(self._in_q_start.expand_as(g_dst.current_js.position))
                if g_dst.seed_goal_js is not None:
                    g_dst.seed_goal_js.position.copy_(sl_goals[0:1].view_as(g_dst.seed_goal_js.position))
                if c1._ones_imp is not None and g_dst.seed_enable_implicit_goal_js is not None:
                    g_dst.seed_enable_implicit_goal_js.copy_(c1._ones_imp)

            sampled_g, counts_g, succ_g, dur_g = c1._run_timeopt_solver(c1.timeopt_fast, self._cur_js_c1, is_full=False)
            ok0_b = ik_res.success.reshape(-1).index_select(0, sl_gs[0:1]).view(1)
            any_win = succ_g.reshape(1) & ok0_b
            o_cnt = counts_g.reshape(-1)[0:1]
            o_dur = dur_g.reshape(-1)[0:1]
            need_full = (~any_win) & torch.isfinite(o_dur) & (o_dur >= fast_lim) & (o_dur < full_lim)
            w0_meta5 = self.lip_cert.wave0_body_cnt(sampled_g.position[0], o_cnt)
            pe0 = ik_res.position_error.reshape(-1).index_select(0, sl_gs[0:1]).view(1)
            re0 = ik_res.rotation_error.reshape(-1).index_select(0, sl_gs[0:1]).view(1)

            self._end_meta_npu[0:1].copy_(any_win.to(torch.float32))
            self._end_meta_npu[1:2].copy_(o_cnt.to(torch.float32))
            self._end_meta_npu[2:3].copy_(o_dur)
            self._end_meta_npu[3:8].copy_(w0_meta5)
            self._end_meta_npu[8:9].copy_(need_full.to(torch.float32))
            self._end_meta_npu[9:10].copy_(pe0)
            self._end_meta_npu[10:11].copy_(re0)
            self._end_meta_npu[11:12].zero_()
            H_i = int(sampled_g.position.shape[-2])
            o_pos = sampled_g.position[0:1].view(1, 1, H_i, dof)
            o_vel = sampled_g.velocity[0:1].view(1, 1, H_i, dof) if sampled_g.velocity is not None else None
            o_acc = sampled_g.acceleration[0:1].view(1, 1, H_i, dof) if sampled_g.acceleration is not None else None
            o_jrk = sampled_g.jerk[0:1].view(1, 1, H_i, dof) if sampled_g.jerk is not None else None
            o_dt = sampled_g.dt.reshape(-1)[0:1].view(1, 1) if sampled_g.dt is not None else None
            o_sol = c1._knot_buf[0:1].view(1, 1, K, dof)
            return o_pos, o_vel, o_acc, o_jrk, o_dt, o_cnt.view(1, 1), o_dur.view(1, 1), o_sol, any_win.view(1, 1), pe0.view(1, 1), re0.view(1, 1)

        def _lin_c1_w0_body(sl_goals, sl_gs, ik_res):
            q0 = self._in_q_start.view(1, 1, dof)
            qg = sl_goals[0:1].view(1, 1, dof)
            knots_lin = (q0 + self._alpha_lin * (qg - q0)).contiguous()
            return _c1_w0_tail(knots_lin, sl_goals, sl_gs, ik_res)

        def _fit1_c1_w0_body(sl_paths, sl_goals, sl_gs, ik_res):
            self._fit1_cur_pos.copy_(self._in_q_start.view(1, dof))
            dwp1 = torch.matmul(self._M_up_1, sl_paths[0:1]).contiguous()
            knots_fit1 = fitter_1._fit_fixed_shape(dwp1, *self._fit1_st_tup, sl_goals[0:1]).reshape(1, K, dof)
            return _c1_w0_tail(knots_fit1, sl_goals, sl_gs, ik_res)

        def _fit4_c4_w0_body(sl_paths, sl_goals, sl_gs, ik_res):
            self._fit4_cur_pos.copy_(self._in_q_start.expand(4, dof))
            dwp4 = torch.matmul(self._M_up_1, sl_paths).contiguous()
            knots_4 = seed_fitter_4._fit_fixed_shape(dwp4, *self._fit4_st_tup, sl_goals).reshape(4, K, dof)
            c4._knot_buf.copy_(knots_4)
            c4._pos_buf[:, 0, :].copy_(self._in_q_start.expand(4, dof))
            c4._pos_buf[:, 1, :].copy_(sl_goals)
            ro4.start_state.position.copy_(self._in_q_start.expand_as(ro4.start_state.position))
            if ro4.start_state.velocity is not None:
                ro4.start_state.velocity.copy_(c4._cur_zero.expand_as(ro4.start_state.velocity))
            if ro4.start_state.acceleration is not None:
                ro4.start_state.acceleration.copy_(c4._cur_zero.expand_as(ro4.start_state.acceleration))
            if ro4.start_state.jerk is not None:
                ro4.start_state.jerk.copy_(c4._cur_zero.expand_as(ro4.start_state.jerk))
            for g_dst in (ro4._metrics_goal, ro4._num_particles_goal):
                if g_dst.link_goal_poses is not None:
                    dst_p = g_dst.link_goal_poses.position
                    dst_q = g_dst.link_goal_poses.quaternion
                    dst_p.copy_(self._in_gp.expand_as(dst_p) if self._in_gp.shape != dst_p.shape else self._in_gp)
                    dst_q.copy_(self._in_gq.expand_as(dst_q) if self._in_gq.shape != dst_q.shape else self._in_gq)
                if g_dst.current_js is not None:
                    g_dst.current_js.position.copy_(self._in_q_start.expand_as(g_dst.current_js.position))
                if g_dst.seed_goal_js is not None:
                    g_dst.seed_goal_js.position.copy_(sl_goals.view_as(g_dst.seed_goal_js.position))
                if c4._ones_imp is not None and g_dst.seed_enable_implicit_goal_js is not None:
                    g_dst.seed_enable_implicit_goal_js.copy_(c4._ones_imp)

            sampled_g, counts_g, succ_g, dur_g = c4._run_timeopt_solver(c4.timeopt_fast, self._cur_js_c4, is_full=False)
            ok_vec4 = ik_res.success.reshape(-1).index_select(0, sl_gs)
            valid_win = succ_g.reshape(4) & ok_vec4
            any_win = valid_win.any().view(1)
            dur_clean = torch.where(valid_win, dur_g.reshape(4), c4._inf_t)
            min_dur = dur_clean.min()
            use_l0 = valid_win[0] & (dur_clean[0] <= min_dur * 1.15)
            best_l_0d = torch.where(use_l0, c4._z_i64, torch.argmin(dur_clean))
            best_l_1d = best_l_0d.view(1)
            orig_g_best = sl_gs.index_select(0, best_l_1d)
            o_cnt = counts_g.reshape(-1).index_select(0, best_l_1d)
            o_dur = dur_g.reshape(-1).index_select(0, best_l_1d)
            need_full = (~any_win) & torch.isfinite(o_dur) & (o_dur >= fast_lim4) & (o_dur < full_lim4)
            H_i = int(sampled_g.position.shape[-2])
            win_pos = sampled_g.position.index_select(0, best_l_1d).view(H_i, dof)
            w0_meta5 = self.lip_cert.wave0_body_cnt(win_pos, o_cnt)
            pe0 = ik_res.position_error.reshape(-1).index_select(0, orig_g_best).view(1)
            re0 = ik_res.rotation_error.reshape(-1).index_select(0, orig_g_best).view(1)

            self._end_meta_npu[0:1].copy_(any_win.to(torch.float32))
            self._end_meta_npu[1:2].copy_(o_cnt.to(torch.float32))
            self._end_meta_npu[2:3].copy_(o_dur)
            self._end_meta_npu[3:8].copy_(w0_meta5)
            self._end_meta_npu[8:9].copy_(need_full.to(torch.float32))
            self._end_meta_npu[9:10].copy_(pe0)
            self._end_meta_npu[10:11].copy_(re0)
            self._end_meta_npu[11:12].copy_(best_l_1d.to(torch.float32))

            o_pos = win_pos.view(1, 1, H_i, dof)
            o_vel = sampled_g.velocity.index_select(0, best_l_1d).view(1, 1, H_i, dof) if sampled_g.velocity is not None else None
            o_acc = sampled_g.acceleration.index_select(0, best_l_1d).view(1, 1, H_i, dof) if sampled_g.acceleration is not None else None
            o_jrk = sampled_g.jerk.index_select(0, best_l_1d).view(1, 1, H_i, dof) if sampled_g.jerk is not None else None
            o_dt = sampled_g.dt.reshape(-1).index_select(0, best_l_1d).view(1, 1) if sampled_g.dt is not None else None
            o_sol = c4._knot_buf.index_select(0, best_l_1d).view(1, 1, K, dof)
            return o_pos, o_vel, o_acc, o_jrk, o_dt, o_cnt.view(1, 1), o_dur.view(1, 1), o_sol, any_win.view(1, 1), pe0.view(1, 1), re0.view(1, 1)

        gc.collect()
        torch.npu.synchronize(dev)
        cur_s = torch.npu.current_stream(dev)
        cap_s = torch.npu.Stream(device=dev)

        def _capture_cpp_graph(fn, *fn_args):
            cap_s.wait_stream(cur_s)
            with torch.npu.stream(cap_s):
                with npu_graph_capture_guard(), torch.set_grad_enabled(fn is _ik_sl_body):
                    for _ in range(2):
                        fn(*fn_args)
            cur_s.wait_stream(cap_s)
            torch.npu.synchronize(dev)
            g = self.cpp_mod.CppNPUGraph()
            cap_s.wait_stream(cur_s)
            with torch.npu.stream(cap_s):
                with npu_graph_capture_guard(), torch.set_grad_enabled(fn is _ik_sl_body):
                    g.capture_begin(0, 0)
                    out = fn(*fn_args)
                    g.capture_end()
            cur_s.wait_stream(cap_s)
            torch.npu.synchronize(dev)
            g.replay()
            torch.npu.synchronize(dev)
            return g, out

        from unittest.mock import patch
        from curobo._src.util.cuda_graph_util import GraphExecutor
        def inline(executor,*inputs,**kw):
            return executor._capture_fn(*inputs,**executor._capture_fn_kwargs)
        g_ik_sl, (ik_res_o, seed_filled_o, sl_paths_o, sl_goals_o, sl_gs_o) = _capture_cpp_graph(_ik_sl_body)
        from contextlib import ExitStack
        from types import MethodType
        from triton_v2fast_timeopt_sparse import triton_sample_at_times

        def timing(opt,controls,start,goal,knot_dt=None):
            derivs=tuple(getattr(start,key) if getattr(start,key,None) is not None else opt._zeros
                         for key in ("velocity","acceleration","jerk"))
            if opt._reference != (knot_dt is not None):
                opt._setup_path(knot_dt is not None)
            valid,ref,fixed=opt._prepare(controls,getattr(start,"position",start),goal,derivs,knot_dt)
            solved=opt._solver.solve(opt.config.max_iterations,ref,fixed)
            opt._finish(*solved,valid)
            opt._has_result=True
            opt._sample_progress=None
            return opt._result

        def sample(opt,times):
            states,opt._sample_progress=triton_sample_at_times(
                opt._controls,opt._start_boundary,opt._goal,opt._timing,opt._basis.polynomial,
                opt._nodes,opt._weights,opt._times,times.contiguous(),opt._success,opt._stationary,
                int(not opt._reference))
            return JointState(position=states[0],velocity=states[1],acceleration=states[2],
                              jerk=states[3],joint_names=opt._result.joint_state.joint_names.copy())

        with ExitStack() as inline_stack:
            inline_stack.enter_context(patch.object(GraphExecutor,"__call__",inline))
            for opt in (c1.timeopt_fast.optimizer,c4.timeopt_fast.optimizer):
                inline_stack.enter_context(patch.object(opt,"timeopt",MethodType(timing,opt)))
                inline_stack.enter_context(patch.object(opt,"sample",MethodType(sample,opt)))
            g_lin, lin_out = _capture_cpp_graph(_lin_c1_w0_body, sl_goals_o, sl_gs_o, ik_res_o)
            g_fit1, fit1_out = _capture_cpp_graph(_fit1_c1_w0_body, sl_paths_o, sl_goals_o, sl_gs_o, ik_res_o)
            g_fit4, fit4_out = _capture_cpp_graph(_fit4_c4_w0_body, sl_paths_o, sl_goals_o, sl_gs_o, ik_res_o)
        g_wave1, w1_meta_out = _capture_cpp_graph(self.lip_cert.wave1_body)

        def _df_fb_body(sl_paths, sl_goals):
            self._fit4_cur_pos.copy_(self._in_q_start.expand(4, dof))
            dwp4 = torch.matmul(self._M_up_1, sl_paths).contiguous()
            return seed_fitter_4._fit_fixed_shape(dwp4, *self._fit4_st_tup, sl_goals).reshape(1, 4, K, dof)

        g_df_fb, self._df_out = _capture_cpp_graph(_df_fb_body, sl_paths_o, sl_goals_o)
        self._g_df_fb = g_df_fb

        self._g_ik_sl = g_ik_sl
        self._g_lin = g_lin
        self._g_fit1 = g_fit1
        self._g_fit4 = g_fit4
        self._g_wave1 = g_wave1
        self._cap_s = cap_s
        self._ik_res_o = ik_res_o
        self._seed_filled_o = seed_filled_o
        self._sl_paths_o = sl_paths_o
        self._sl_goals_o = sl_goals_o
        self._sl_gs_o = sl_gs_o
        self._lin_out = lin_out
        self._fit1_out = fit1_out
        self._fit4_out = fit4_out
        self._w1_meta_out = w1_meta_out
        self._c1 = c1
        self._c4 = c4
        self._sl = sl
        self._ts = ts

        self.disp.configure(
            g_ik_sl,
            g_lin,
            g_fit1,
            g_fit4,
            g_wave1,
            self._in_q_start,
            self._in_gp,
            self._in_gq,
            self._sl_meta_npu,
            self._end_meta_npu,
            self.lip_cert._wave1_meta,
            float(sl.G),
            bool(self.prefer_fit4),
        )
        self.disp.set_df_fb(g_df_fb)
        c1._last_implicit_fast = True
        c1._last_static_fast = True
        c4._last_implicit_fast = True
        c4._last_static_fast = True
        self._TrajOptSolverResult = __import__("curobo._src.solver.solver_trajopt_result", fromlist=["TrajOptSolverResult"]).TrajOptSolverResult
        self._JointState = JointState
        self.captured = True
        print("[P6B] captured C++ E2E mega-graphs (g_ik_sl, g_lin, g_fit1, g_fit4, g_wave1)", flush=True)

    def _build_cert_result(self, status: int, end_meta, t0: float, *, from_cert_seed: bool = False, is_tier2: bool = False):
        TrajOptSolverResult = self._TrajOptSolverResult
        JointState = self._JointState

        c1 = self._c1
        cp_state = self.cp_ctx["state"]
        out_t = self._lin_out if status == 2 else (self._fit1_out if status == 3 else self._fit4_out)
        o_pos, o_vel, o_acc, o_jrk, o_dt, o_cnt, o_dur, o_sol, o_succ, pe0, re0 = out_t
        any_win = end_meta[0] > 0.5
        if not any_win:
            return None

        best_cnt = int(end_meta[1] + 0.5)
        w0_ok = (end_meta[3] > 0.5) or (end_meta[4] > 0.5)
        w0_valid = end_meta[5] > 0.5
        w1_npu_ok = (len(end_meta) >= 16) and (end_meta[12] > 0.5) and (end_meta[13] > 0.5)

        if w0_valid and w0_ok:
            levels = 0 if end_meta[3] > 0.5 else 1
            waves = 1
            samples = 2 * best_cnt - 1
            min_w_mm = float(end_meta[6]) * 1e3
            min_s_mm = float(end_meta[7]) * 1e3
            self.lip_cert.stats["calls"] += 1
            self.lip_cert.stats["certified"] += 1
            self.lip_cert.stats["total_waves"] += 1
            self.lip_cert.stats["total_samples"] += samples
        elif w1_npu_ok:
            levels = 2
            waves = 2
            samples = 4 * best_cnt - 3
            min_w_mm = float(end_meta[14]) * 1e3
            min_s_mm = float(end_meta[15]) * 1e3
            self.stats["wave1_npu_hits"] += 1
            self.lip_cert.stats["calls"] += 1
            self.lip_cert.stats["certified"] += 1
            self.lip_cert.stats["total_waves"] += 2
            self.lip_cert.stats["total_samples"] += samples
        elif 2 <= best_cnt <= int(o_pos.shape[-2]):
            # Long paths exceed the 128-edge cone tile. Check every returned
            # point plus midpoints in bounded graph batches, matching the G1
            # sampled-path gate. Report this separately from continuous proofs.
            pos=o_pos[0,0,:best_cnt,:self.dof].detach().cpu().numpy()
            if self.lip_cert._domain_error or not np.isfinite(pos).all():
                return None
            points=np.concatenate((pos,.5*(pos[1:]+pos[:-1])))
            clearance,waves=self.lip_cert.eval_clearances_batch(points)
            if not np.isfinite(clearance).all() or clearance.min()<=0:
                return None
            self.stats['sampled_checks']=self.stats.get('sampled_checks',0)+1
            samples=len(points)
            levels=-1
            min_w_mm,min_s_mm=(clearance.min(axis=0)*1000).tolist()
        else:
            return None

        if not from_cert_seed:
            cp_state["bypass_attempts"] += 1
            cp_state["bypass_successes"] += 1
        if is_tier2:
            if status == 3:
                self.stats["tier2_fit1_hits"] += 1
            else:
                self.stats["tier2_fit4_hits"] += 1
        elif status == 2:
            self.stats["lin_cert_hits"] += 1
        elif status == 3:
            self.stats["arch_cert_hits"] += 1
        else:
            self.stats["fit4_cert_hits"] += 1

        self.planner._last_planning_attempts = 1
        interp_owned = JointState(
            position=o_pos,
            velocity=o_vel,
            acceleration=o_acc,
            jerk=o_jrk,
            dt=o_dt,
            joint_names=c1.joint_names,
        )
        tot_s = perf_counter() - t0
        return TrajOptSolverResult(
            success=o_succ,
            solution=o_sol,
            js_solution=interp_owned,
            position_error=pe0,
            rotation_error=re0,
            solve_time=0.0,
            total_time=tot_s,
            timeopt_time=tot_s,
            timeopt_duration=o_dur,
            interpolated_trajectory=interp_owned,
            interpolated_last_tstep=o_cnt,
            seed_rank=c1._seed_rank0,
            batch_size=1,
            num_seeds=1,
            trajectory_source="linear_fit",
            position_tolerance=c1.ts.config.position_tolerance,
            orientation_tolerance=c1.ts.config.orientation_tolerance,
            minimum_trajectory_dt=c1.ts.config.minimum_trajectory_dt,
            maximum_trajectory_dt=c1.ts.config.maximum_trajectory_dt,
            debug_info={
                "trajectory_source": "linear_fit",
                "direct_nlane": (4 if status == 4 else 1),
                "winning_lane": int(end_meta[11] + 0.5),
                "fastcert_ok": True,
                "fastcert_cnt": best_cnt,
                "lipschitz_lane_results": {
                    0: {
                        "certified": levels>=0,
                        "sample_checked": True,
                        "levels": levels,
                        "waves": waves,
                        "samples": samples,
                        "min_w_mm": min_w_mm,
                        "min_s_mm": min_s_mm,
                    }
                },
                "lipschitz_waves": waves,
            },
        )

    def solve_stashed(self, ts, state, goal, initial_iters):
        entry = getattr(ts, "_p8b_hot", None)
        if (entry is None or self._ik_stash is None or self._sl_stash is None
                or self._knots4_stash is None or not (self._sl_stash[2] > 1e-6)
                or not getattr(ts, "_npu_prechecked_static", False)
                or getattr(ts, "_npu_native_force_escalation", False)):
            return None
        execute, flags, shape, budget, core, inner, ptr, cert = entry
        if (cert._domain_error is not None or tuple(goal.position.shape) != shape
                or (initial_iters is not None and initial_iters != budget)
                or core.config.num_iters != inner or ts._result_processor._snapshot.actions.data_ptr() != ptr
                or flags != (state.velocity is not None, state.acceleration is not None,
                             state.jerk is not None, state.dt is not None)):
            return None
        ts._p8b_hot_stats["p8b_hot_trials"] += 1
        res = execute(self._knots4_stash.view(4, self.K, self.dof), state, goal, perf_counter())
        pre = getattr(res, "_p8b_pre_cert", None)
        if pre is None and not res._p8b_any_succ_cpu:
            ts._p8b_miss = (self._knots4_stash.data_ptr(), res)
        if pre is None or not pre[0] or not res._p8b_any_succ_cpu:
            return None
        ts._p8b_hot_stats["p8b_hot_hits"] += 1
        res.debug_info.update(trajectory_source="trajopt", fastcert_ok=True,
                              lipschitz_lane_results={0: {"certified": bool(pre[0]),
                        "sample_checked": True, **pre[1]}},
                              lipschitz_waves=pre[1].get("waves", 0))
        res.trajectory_source = "trajopt"
        return res

    def try_dispatch(self, goal_tool_poses, current_state, **kwargs):
        if (
            not self.captured
            or getattr(self.planner, "_warming_up", False)
            or not self.cp_ctx["state"].get("bypass_enabled", False)
            or self.cp_ctx["state"].get("force_eval_seed", False)
            or kwargs.get("tool_relative_transform_target", None) is not None
            or not bool(kwargs.get("use_implicit_goal", True))
            or int(kwargs.get("enable_graph_attempt", 1)) < 1
            or goal_tool_poses.position.shape != self._in_gp.shape
            or goal_tool_poses.quaternion.shape != self._in_gq.shape
            or list(goal_tool_poses.tool_frames) != list(self._gtp_buf.tool_frames)
            or tuple(current_state.position.shape) != (1, self.dof)
        ):
            self.stats["skips"] += 1
            return None

        t0 = perf_counter()
        self._knots4_stash = None
        self._skip_eval_once = False
        self.stats["calls"] += 1
        for dst, src in zip(self._check_rows, (current_state.velocity, current_state.acceleration, current_state.jerk)):
            if src is None:
                dst.zero_()
            elif src.numel() == self.dof and src.dtype == dst.dtype:
                dst.copy_(src.view(-1))
            else:
                return None
        ranked=self.planner.ik_solver.solve_pose(goal_tool_poses,return_seeds=self._n_traj,
                                                 current_state=current_state.clone())
        for name in ("solution","success","position_error","rotation_error"):
            getattr(self._ik_res_o,name).copy_(getattr(ranked,name))
        status, sl_meta, end_meta = self.disp.dispatch_fastpath(
            current_state.position,
            goal_tool_poses.position,
            goal_tool_poses.quaternion,
            self._ik_thresh,
            self.enable_lin,
            self.enable_arch,
        )
        dt_cpp = (perf_counter() - t0) * 1000.0
        self.stats["cpp_ms"] += dt_cpp
        key=f"route_{status}"
        self.stats[key]=self.stats.get(key,0)+1

        sl = self._sl
        if status in (2, 3, 4):
            res = self._build_cert_result(status, end_meta, t0, from_cert_seed=False)
            if res is not None:
                sl.stats["calls"] += 1
                if sl_meta[1] <= 1e-6:
                    sl.stats["clean_hits"] += 1
                if status == 2:
                    sl.stats["linear_clean_hits"] += 1
                return res

        self.stats["fallbacks"] += 1
        if status >= 1:
            sl.stats["calls"] += 1
            best_pen = float(sl_meta[0])
            min_gmp = float(sl_meta[1])
            best_idx = int(sl_meta[2] + 0.5)
            chosen_orig_gs = [int(sl_meta[3 + j] + 0.5) for j in range(4)]
            chosen_ok = [sl_meta[11 + j] > 0.5 for j in range(4)]
            is_lin = (best_idx < sl.G) and (best_pen <= 1e-6)
            if min_gmp <= 1e-6:
                sl.stats["clean_hits"] += 1
            if is_lin:
                sl.stats["linear_clean_hits"] += 1
            self._checked_static = current_state
            self._ik_stash = ranked
            self._ik_stash._p8b_ik_count = int(sl_meta[15])
            self._sl_stash = (
                self._sl_paths_o,
                self._sl_goals_o,
                min_gmp,
                is_lin,
                chosen_orig_gs,
                bool(best_pen <= 1e-6),
                chosen_ok,
                self._sl_gs_o,
                best_pen,
                best_idx,
            )
            if status == 1:
                self._knots4_stash = self._df_out
            elif status == 4:
                self._knots4_stash = self._c4._knot_buf.view(1, 4, self.K, self.dof)
                self._skip_eval_once = True
            if status in (2, 3, 4):
                self._skip_cert1_once = True
        return None


def install_p6b_direct(planner, cp_ctx, lip_cert, *, enable_lin: bool = True, enable_arch: bool = True, prefer_fit4: bool = False):
    p6b = P6BDirectFastPath(planner, cp_ctx, lip_cert, enable_lin=enable_lin, enable_arch=enable_arch, prefer_fit4=prefer_fit4)
    planner._p6b_direct = p6b

    orig_pp = planner.plan_pose
    orig_ik_solve = planner.ik_solver.solve_pose
    sl = cp_ctx["shortlist"]
    orig_sl_select = sl.select_seeds
    cert_cascade = cp_ctx["certifier"]
    orig_cert_seed = cert_cascade.certify_seed

    def wrapped_pp(goal_tool_poses, current_state, *args, **kwargs):
        p6b._ik_stash = None
        p6b._sl_stash = None
        p6b._skip_cert1_once = False
        p6b._using_ik_res_o = False
        p6b._tier2_fit4_cand = None
        p6b._last_is_lin = False
        sl._p6b_t1_skip = None
        p6b._checked_static = None
        res = p6b.try_dispatch(goal_tool_poses, current_state, **kwargs)
        if res is not None or not planner.config.enable_trajopt:
            planner._last_planning_attempts=1
            return res
        # The fast path already evaluated Direct. Continue with TrajOpt,
        # avoiding a second capture of the same TimeOpt stages.
        prev=cp_ctx["state"]["bypass_enabled"]
        cp_ctx["state"]["bypass_enabled"]=False
        try:
            return orig_pp(goal_tool_poses, current_state, *args, **kwargs)
        finally:
            cp_ctx["state"]["bypass_enabled"]=prev
            planner.trajopt_solver._p8b_miss = None
            p6b._checked_static = None
            p6b._ik_stash = None
            p6b._sl_stash = None
            p6b._skip_cert1_once = False
            p6b._using_ik_res_o = False
            p6b._tier2_fit4_cand = None
        p6b._last_is_lin = False
        sl._p6b_t1_skip = None

    def wrapped_ik_solve(*args, **kwargs):
        if p6b._ik_stash is not None:
            res = p6b._ik_stash
            p6b._ik_stash = None
            p6b._using_ik_res_o = True
            cp_ctx["state"]["last_ik"] = res
            cp_ctx["state"]["last_ik_succ_cpu"] = ([True] * res.success.numel() if res._p8b_ik_count == res.success.numel() else None)
            return res
        p6b._using_ik_res_o = False
        return orig_ik_solve(*args, **kwargs)

    def wrapped_sl_select(q_start, ik_goals, num_return=4, ik_valid_mask=None, allow_tier2=True, **kwargs):
        if p6b._sl_stash is not None and int(num_return) == 4:
            paths, goals, min_gmp, is_lin, orig_gs, l0_wide, chosen_ok, gs_t, best_pen, best_idx = p6b._sl_stash
            p6b._sl_stash = None
            p6b._last_is_lin = bool(is_lin)
            sl._last_used_tier2 = False
            if not (allow_tier2 and sl.enable_octree_tier2 and (sl.proxy_rm is None) and (min_gmp > 0.04)):
                sl._last_chosen_gs_t = gs_t
                sl._last_ik_ok = chosen_ok
                return paths, goals, min_gmp, is_lin, orig_gs, l0_wide
            sl._p6b_t1_skip = (best_pen, min_gmp, best_idx, orig_gs, chosen_ok, gs_t, paths, goals)
        res = orig_sl_select(q_start, ik_goals, num_return=num_return, ik_valid_mask=ik_valid_mask, allow_tier2=allow_tier2, **kwargs)
        paths_2, goals_2, min_gmp_2, is_lin_2, orig_gs_2, l0_wide_2 = res
        p6b._last_is_lin = bool(is_lin_2)
        if (
            False and p6b._using_ik_res_o
            and p6b.captured
            and int(num_return) == 4
            and (not is_lin_2)
            and l0_wide_2
            and (min_gmp_2 <= 1e-6)
            and (int(paths_2.shape[0]) == 4)
            and len(orig_gs_2) == 4
        ):
            gk = tuple(int(x) for x in orig_gs_2)
            gs_t = p6b._gs_cache.get(gk)
            if gs_t is None:
                gs_t = torch.tensor(gk, device=p6b.device, dtype=torch.int64)
                p6b._gs_cache[gk] = gs_t
            p6b._tier2_fit4_cand = (paths_2, goals_2, gs_t)
        return res

    def wrapped_cert_seed(
        current_state, solve_state, goal_tool_poses, seed_traj, use_implicit_goal, return_seeds, trajectory_source,
        *args, **kwargs
    ):
        if p6b._skip_eval_once:
            p6b._skip_eval_once = False
            if p6b._fail_eval_res is None:
                from curobo._src.solver.solver_trajopt_result import TrajOptSolverResult
                p6b._fail_eval_res = TrajOptSolverResult(
                    success=p6b._false_succ, total_time=0.0, solve_time=0.0, debug_info={"fastcert_ok": False}
                )
            p6b._fail_eval_res._p8b_any_succ_cpu = False
            return p6b._fail_eval_res
        cand = p6b._tier2_fit4_cand
        p6b._tier2_fit4_cand = None
        p6b._last_is_lin = False
        sl._p6b_t1_skip = None
        if (
            cand is not None
            and kwargs.get("goal_state", None) is None
            and kwargs.get("tool_relative_transform_target", None) is None
            and bool(use_implicit_goal)
            and int(solve_state.batch_size) == 1
            and int(return_seeds) == 1
            and goal_tool_poses.position.shape == p6b._in_gp.shape
            and goal_tool_poses.quaternion.shape == p6b._in_gq.shape
            and tuple(current_state.position.shape) == (1, p6b.dof)
        ):
            t0 = perf_counter()
            paths_2, goals_2, gs_2 = cand
            p6b._sl_paths_o.copy_(paths_2)
            p6b._sl_goals_o.copy_(goals_2)
            p6b._sl_gs_o.copy_(gs_2)
            if p6b.prefer_fit4:
                end_meta = p6b.disp.replay_fit4(
                    current_state.position,
                    goal_tool_poses.position,
                    goal_tool_poses.quaternion,
                )
                st_r = 4
            else:
                st_r, end_meta = p6b.disp.replay_fit1(
                    current_state.position,
                    goal_tool_poses.position,
                    goal_tool_poses.quaternion,
                    True,
                )
            res = p6b._build_cert_result(st_r, end_meta, t0, from_cert_seed=True, is_tier2=True)
            if res is not None:
                return res
            p6b._skip_cert1_once = True

        if p6b._skip_cert1_once or (p6b.prefer_fit4 and not getattr(p6b, "_last_is_lin", False)):
            p6b._skip_cert1_once = False
            kwargs["prefer_multi_lane"] = True
            kwargs["prefer_single_lane"] = False
        return orig_cert_seed(
            current_state, solve_state, goal_tool_poses, seed_traj, use_implicit_goal, return_seeds, trajectory_source,
            *args, **kwargs
        )

    planner.plan_pose = wrapped_pp
    planner.ik_solver.solve_pose = wrapped_ik_solve
    sl.select_seeds = wrapped_sl_select
    cert_cascade.certify_seed = wrapped_cert_seed
    return p6b
