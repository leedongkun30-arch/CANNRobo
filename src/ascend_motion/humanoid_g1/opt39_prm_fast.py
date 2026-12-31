"""OPT 39: 100% Bit-Exact PRM AoS-Skip Fix (39a) + Zero-AiCPU Lazy Slice Interpolation LinearConnector (39b)."""
from __future__ import annotations

import os
from unittest.mock import patch
import numpy as np
import torch


def install_opt39(stack) -> dict:
    info = {}

    # 39a: Directly wrap PRMGraphPlanner._compute_sample_feasibility (+ _with_env) AFTER install_v2_prm_accel
    # so tkin.SKIP_AOS_PRM_FEAS=True is ALWAYS active during PRM feasibility graph capture!
    if os.environ.get("G1_OPT39_PRM_AOS", "1") == "1":
        import triton_v2_kinematics as tkin
        from curobo._src.graph_planner.graph_planner_prm import PRMGraphPlanner

        def _wrap_prm_feas(orig_fn):
            def _run(self, *args, **kwargs):
                old_p = getattr(tkin, "SKIP_AOS_PRM_FEAS", False)
                tkin.SKIP_AOS_PRM_FEAS = True
                try:
                    return orig_fn(self, *args, **kwargs)
                finally:
                    tkin.SKIP_AOS_PRM_FEAS = old_p
            return _run

        for mname in ("_compute_sample_feasibility", "_compute_sample_feasibility_with_env"):
            if hasattr(PRMGraphPlanner, mname):
                stack.enter_context(patch.object(PRMGraphPlanner, mname, _wrap_prm_feas(getattr(PRMGraphPlanner, mname))))
        info["prm_aos_fix"] = True

    # 39b: Zero-AiCPU Lazy On-The-Fly Slice Interpolation in LinearConnector.connect (100% bit-exact!).
    # Eliminates materializing full (B, P, D) line_points (up to 196 MB single-chunk peak in plan49), eliminates 3D slice copies,
    # and uses host np.flatnonzero (NEVER AiCPU torch.nonzero on Ascend 950PR!).
    if os.environ.get("G1_OPT39_LAZY_LC", "1") == "1":
        from curobo._src.graph_planner.graph.connector_linear import (
            LinearConnectionResult,
            LinearConnector,
        )
        orig_lc = LinearConnector.connect

        def _lazy_prefix_connect(
            self,
            start: torch.Tensor,
            goal: torch.Tensor,
            env_query_idx=None,
            goal_query_idx=None,
            cspace_resolution=None,
        ):
            if env_query_idx is not None or goal_query_idx is not None:
                return orig_lc(
                    self, start, goal,
                    env_query_idx=env_query_idx,
                    goal_query_idx=goal_query_idx,
                    cspace_resolution=cspace_resolution,
                )
            self._validate_connection_inputs(
                start, goal,
                env_query_idx=None, goal_query_idx=None,
                cspace_resolution=cspace_resolution,
            )
            direction = goal - start
            weighted_direction = direction * self.cspace_distance_weight
            max_component_change = torch.max(torch.abs(weighted_direction))
            resolution = (
                self.cspace_similarity_threshold if cspace_resolution is None else cspace_resolution
            )
            segment_count = max(1, int(torch.ceil(max_component_change / resolution).item()))
            point_count = segment_count + 1
            if point_count > self.config.steer_buffer_size:
                return orig_lc(
                    self, start, goal,
                    env_query_idx=None, goal_query_idx=None,
                    cspace_resolution=cspace_resolution,
                )
            interp = self._preallocated_steer_buffer[:point_count] / segment_count
            batch_size = int(start.shape[0])
            buf_sz = 2000
            owner_fn = getattr(self._check_feasibility_fn, "__self__", None)
            if owner_fn is not None and hasattr(owner_fn, "config"):
                buf_sz = int(getattr(owner_fn.config, "feasibility_buffer_size", 2000))

            if batch_size * point_count <= buf_sz or point_count < 16:
                line_points = start.unsqueeze(1) + interp.view(1, point_count, 1) * direction.unsqueeze(1)
                flat_points = line_points.reshape(batch_size * point_count, self.action_dim)
                feasible = self._check_feasibility_fn(flat_points).reshape(batch_size, point_count).to(dtype=torch.bool)
                endpoint, reached = self._find_last_feasible_point(line_points, feasible, point_count)
            else:
                dev = start.device
                active_np = np.arange(batch_size, dtype=np.int64)
                act_start = start
                act_dir = direction
                first_inf_np = np.full((batch_size,), point_count, dtype=np.int64)
                t0 = 0
                target_mult = 1
                while t0 < point_count and active_np.size > 0:
                    n_act = int(active_np.size)
                    target_pts = buf_sz if t0 == 0 else (target_mult * buf_sz)
                    step = max(1, target_pts // n_act)
                    t1 = min(point_count, t0 + step)
                    if point_count - t1 > 0 and (point_count - t1) * n_act <= (buf_sz // 2):
                        t1 = point_count
                    span = t1 - t0
                    pts_sub = (
                        act_start.unsqueeze(1) + interp[t0:t1].view(1, span, 1) * act_dir.unsqueeze(1)
                    ).reshape(n_act * span, self.action_dim)
                    feas_sub = self._check_feasibility_fn(pts_sub).reshape(n_act, span).to(dtype=torch.bool)
                    idx_s = self._preallocated_idx_buffer[:span].view(1, span)
                    loc_inf = torch.where(~feas_sub, idx_s, span).min(dim=1).values.cpu().numpy()
                    hit = loc_inf < span
                    if hit.any():
                        first_inf_np[active_np[hit]] = t0 + loc_inf[hit]
                        keep_np = np.flatnonzero(~hit)
                        new_act = int(keep_np.size)
                        active_np = active_np[keep_np]
                        if new_act > 0 and t1 < point_count:
                            keep_t = torch.from_numpy(keep_np).to(device=dev, non_blocking=True)
                            act_start = act_start.index_select(0, keep_t)
                            act_dir = act_dir.index_select(0, keep_t)
                        drop_frac = (n_act - new_act) / max(n_act, 1)
                        if drop_frac < 0.05:
                            target_mult = min(4, target_mult * 2)
                        elif drop_frac < 0.15:
                            target_mult = min(2, max(1, target_mult))
                        else:
                            target_mult = 1
                    else:
                        target_mult = min(4, target_mult * 2)
                    t0 = t1

                first_inf_t = torch.from_numpy(first_inf_np).to(device=dev, non_blocking=True)
                idx = torch.where(first_inf_t < point_count, first_inf_t - 1, point_count - 1).clamp(min=0)
                endpoint = start + interp.index_select(0, idx).unsqueeze(1) * direction
                reached = first_inf_t == point_count

            weighted_progress = torch.max(
                torch.abs((endpoint - start) * self.cspace_distance_weight), dim=-1
            ).values
            progressed = weighted_progress > self.cspace_similarity_threshold
            return LinearConnectionResult(
                endpoint=endpoint,
                reached=reached,
                progressed=progressed,
            )

        stack.enter_context(patch.object(LinearConnector, "connect", _lazy_prefix_connect))
        info["lazy_prefix_lc"] = True

    bufsz_override = int(os.environ.get("G1_OPT39_PRM_BUFSZ", "0"))
    if bufsz_override > 0:
        from curobo._src.graph_planner.graph_planner_prm import PRMGraphPlanner
        orig_prm_init = PRMGraphPlanner.__init__
        def _prm_init_bufsz(self, config, *a, **kw):
            config.feasibility_buffer_size = bufsz_override
            return orig_prm_init(self, config, *a, **kw)
        stack.enter_context(patch.object(PRMGraphPlanner, "__init__", _prm_init_bufsz))
        info["prm_bufsz"] = bufsz_override
    return info
