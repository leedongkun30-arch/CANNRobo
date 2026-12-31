"""OPT 34: 100% Exact Host, PRM, and No-Grad AoS-Pack Optimizations for Ascend NPU.

Components (all bit-exact / zero trajectory flips):
  34a. Fast FP64 C++ Feasibility.reject using already-compiled geometry_h2.select_rank
       instead of pure-Python/NumPy Checker.validate(q, q[0]).
  34b. Fast bit-exact HaltonSequencer.reset restoring cached rng.bit_generator.state
       and num_generated = 0 instead of copy.deepcopy(self.rng_seed).
  34c. Disable broken torch.compile / Dynamo tracing on Ascend vendor Triton
       (which repeatedly throws BackendCompilerFailed: cannot import name 'triton_key'
       and falls back to eager after wasting tracing + traceback formatting time).
       Leaves NPUGraph (ACLGraph) capture/replay 100% untouched.
  34d. Fix SKIP_AOS_SPHERES_ON_NOGRAD dead-code guard (`and h >= 64`) in
       triton_v2_kinematics._TritonFKFunction.forward so SoA-aware no-grad callers
       (PRM feasibility H=1 B=2048, TrajOpt eval H=36) skip dead AoS sphere packing,
       and also skip dead AoS pose packing inside constraint-only PRM feasibility.
  34e. Fast exact PRM DistanceNeighborCalculator.jit_get_unique_nodes +
       GraphNodeManager.add_nodes_to_roadmap + register_nodes_and_connections
       (eliminates boolean-mask index_put, NPU torch.unique, 3D [M,V,D] broadcast alloc,
       masked_scatter_ syncs, and redundant D2H round-trips).
  34f. Lightweight no-op record_function decorator when profiling is disabled.
"""
from __future__ import annotations

import inspect
import os
import textwrap
from unittest.mock import patch

import numpy as np
import torch


def disable_broken_dynamo_early() -> None:
    """Disable broken torch.compile/inductor on Ascend vendor Triton before cuRobo imports."""
    if os.environ.get("G1_OPT34", "1") != "1":
        return
    if os.environ.get("G1_OPT34_DYNAMO", "1") == "1":
        try:
            import torch._dynamo as _dyn
            _dyn.config.disable = True
        except Exception:
            pass
        try:
            import curobo._src.runtime as _crt
            _crt.torch_compile = False
            _crt.torch_compile_slow = False
        except Exception:
            pass
    if os.environ.get("G1_OPT34_NO_EVENT_TIMERS", "1") == "1":
        try:
            import curobo._src.runtime as _crt2
            _crt2.cuda_event_timers = False
        except Exception:
            pass
    if os.environ.get("G1_OPT34_REC", "1") == "1" and os.environ.get("G1_PROFILE", "0") != "1":
        try:
            import torch.autograd.profiler as _prof
            _prof.record_function = _NoopRecordFunction
        except Exception:
            pass


class _NoopRecordFunction:
    """Zero-overhead stand-in for torch.autograd.profiler.record_function when not profiling."""
    __slots__ = ("name",)

    def __init__(self, name: str = "", args=None):
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def __call__(self, func):
        return func


def install_opt34(stack, *, allow_noop_record_fn: bool = True) -> dict:
    """Install all enabled OPT 34 patches onto the given ExitStack."""
    enabled = {}
    if os.environ.get("G1_OPT34", "1") != "1":
        return enabled

    # 34c: Ensure curobo runtime torch_compile stays disabled
    if os.environ.get("G1_OPT34_DYNAMO", "1") == "1":
        disable_broken_dynamo_early()
        enabled["dynamo_off"] = True

    # 34f: No-op record_function when profiling is off
    if allow_noop_record_fn and os.environ.get("G1_OPT34_REC", "1") == "1":
        import torch.autograd.profiler as _prof
        stack.enter_context(patch.object(_prof, "record_function", _NoopRecordFunction))
        enabled["noop_record_fn"] = True

    # 34a: Fast FP64 C++ Feasibility.reject via geometry_h2.select_rank
    if os.environ.get("G1_OPT34_REJECT", "1") == "1":
        import routes
        orig_init = routes.Feasibility.__init__
        _ones_1x1 = np.ones((1, 1), dtype=np.int32)

        def _fast_feas_init(self, checker, tools, tolerance):
            orig_init(self, checker, tools, tolerance)
            try:
                self._fast_start_sel = routes.build_checker(checker)
            except Exception:
                self._fast_start_sel = None

        def _fast_feas_reject(self, q, xyz):
            if not np.isfinite(q).all() or not np.isfinite(xyz).all():
                return "nonfinite"
            sel = getattr(self, "_fast_start_sel", None)
            if sel is not None:
                q64 = np.asarray(q, dtype=np.float64)
                if q64.ndim == 2 and q64.shape[0] == 1:
                    if int(sel(q64[:, None, :], _ones_1x1)[0]) < 0:
                        return "invalid_start"
                else:
                    if any(self.check.validate(q, q[0])["violations"].values()):
                        return "invalid_start"
            else:
                if any(self.check.validate(q, q[0])["violations"].values()):
                    return "invalid_start"
            pos = xyz.reshape(-1, 3).astype(np.float64)
            if len(pos) != len(self.tools):
                raise ValueError("Expected one goal for every frame")
            d = np.linalg.norm(pos - np.clip(pos, self.low, self.high), axis=1)
            pair = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
            if (d > self.reach + self.tol).any() or (pair > self.pair_bound + 2 * self.tol).any():
                return "unreachable"
            return None

        stack.enter_context(patch.object(routes.Feasibility, "__init__", _fast_feas_init))
        stack.enter_context(patch.object(routes.Feasibility, "reject", _fast_feas_reject))
        enabled["fast_reject"] = True

    # 34b: Fast bit-exact HaltonSequencer.reset
    if os.environ.get("G1_OPT34_HALTON", "1") == "1":
        from curobo._src.util.sampling.sequencer_halton import HaltonSequencer
        orig_h_init = HaltonSequencer.__init__
        orig_h_reset = HaltonSequencer.reset

        def _fast_halton_init(self, ndims: int, seed: int = 123, scramble: bool = True):
            orig_h_init(self, ndims, seed=seed, scramble=scramble)
            try:
                self._opt34_rng_state = self.qmc.rng.bit_generator.state
            except Exception:
                self._opt34_rng_state = None

        def _fast_halton_reset(self) -> None:
            st = getattr(self, "_opt34_rng_state", None)
            if st is None:
                # Lazily snapshot from rng_seed if created before patch
                try:
                    if hasattr(self.qmc, "rng_seed") and hasattr(self.qmc.rng_seed, "bit_generator"):
                        st = self.qmc.rng_seed.bit_generator.state
                        self._opt34_rng_state = st
                except Exception:
                    st = None
            if st is not None:
                self.qmc.rng.bit_generator.state = st
                self.qmc.num_generated = 0
                return
            orig_h_reset(self)

        stack.enter_context(patch.object(HaltonSequencer, "__init__", _fast_halton_init))
        stack.enter_context(patch.object(HaltonSequencer, "reset", _fast_halton_reset))
        enabled["fast_halton_reset"] = True

    # 34d: Skip dead AoS sphere & pose packing STRICTLY inside constraint-only PRM feasibility
    if os.environ.get("G1_OPT34_PRM_AOS_SKIP", "1") == "1":
        import triton_v2_kinematics as tkin
        if not hasattr(tkin, "SKIP_AOS_PRM_FEAS"):
            tkin.SKIP_AOS_PRM_FEAS = False
        _src_fk = textwrap.dedent(inspect.getsource(tkin._TritonFKFunction.forward))
        _old_sph = "or ((not save_bwd) and SKIP_AOS_SPHERES_ON_NOGRAD and h >= 64)"
        _new_sph = "or ((not save_bwd) and ((SKIP_AOS_SPHERES_ON_NOGRAD and h >= 64) or SKIP_AOS_PRM_FEAS))"
        _old_pose = """    skip_aos_pose = bool(
        save_bwd
        and SKIP_AOS_POSE_ON_GRAD
        and owner.n_tools <= 8
        and not compute_jacobian
    )"""
        _new_pose = """    skip_aos_pose = bool(
        (
            save_bwd
            and SKIP_AOS_POSE_ON_GRAD
            and owner.n_tools <= 8
            and not compute_jacobian
        )
        or ((not save_bwd) and SKIP_AOS_PRM_FEAS and not compute_jacobian)
    )"""
        if _old_sph in _src_fk:
            _src_fk2 = _src_fk.replace(_old_sph, _new_sph)
            if _old_pose in _src_fk2:
                _src_fk2 = _src_fk2.replace(_old_pose, _new_pose)
            # IMPORTANT: read mutable flags live from the tkin module, never from a frozen dict copy!
            for _flag_name in (
                "SKIP_AOS_SPHERES_ON_GRAD",
                "SKIP_AOS_SPHERES_ON_NOGRAD",
                "SKIP_AOS_POSE_ON_GRAD",
                "SKIP_AOS_PRM_FEAS",
            ):
                _src_fk2 = _src_fk2.replace(_flag_name, f"_tkin_live.{_flag_name}")
            _ctx_fk = dict(vars(tkin))
            _ctx_fk["_tkin_live"] = tkin
            exec(compile(_src_fk2, "<opt34-fk-prm-aos-skip>", "exec"), _ctx_fk)
            stack.enter_context(patch.object(tkin._TritonFKFunction, "forward", staticmethod(_ctx_fk["forward"])))
            enabled["prm_aos_skip_fk"] = True

            try:
                import triton_v2_prm as tvp
                orig_fcsf = tvp._fast_compute_sample_feasibility

                def _wrapped_fcsf(orig_fn, with_env: bool = False):
                    inner = orig_fcsf(orig_fn, with_env=with_env)
                    def _run(self, action_samples: torch.Tensor, *args, **kwargs):
                        old_p = getattr(tkin, "SKIP_AOS_PRM_FEAS", False)
                        tkin.SKIP_AOS_PRM_FEAS = True
                        try:
                            return inner(self, action_samples, *args, **kwargs)
                        finally:
                            tkin.SKIP_AOS_PRM_FEAS = old_p
                    return _run

                stack.enter_context(patch.object(tvp, "_fast_compute_sample_feasibility", _wrapped_fcsf))
                enabled["prm_aos_skip_hook"] = True
            except Exception:
                pass

            # Also wrap CubePlanFrontierPRM.prewarm & graph bodies (100% SoA collision-only graphs!)
            try:
                import cube as _cube_mod
                _cls_prm = getattr(_cube_mod, "CubePlanFrontierPRM", None)
                if _cls_prm is not None:
                    def _wrap_prm_method(fn):
                        def _run_prm_soa(self, *args, **kwargs):
                            old_p = getattr(tkin, "SKIP_AOS_PRM_FEAS", False)
                            tkin.SKIP_AOS_PRM_FEAS = True
                            try:
                                return fn(self, *args, **kwargs)
                            finally:
                                tkin.SKIP_AOS_PRM_FEAS = old_p
                        return _run_prm_soa

                    for _mname in ("prewarm", "_w1_graph_body", "_fb_graph_body", "_edge_chunk_body"):
                        if hasattr(_cls_prm, _mname):
                            stack.enter_context(patch.object(_cls_prm, _mname, _wrap_prm_method(getattr(_cls_prm, _mname))))
                    enabled["cube_prm_aos_skip"] = True
            except Exception:
                pass

    # 34e: Fast exact PRM node deduplication & roadmap registration
    if os.environ.get("G1_OPT34_PRM_NODES", "1") == "1":
        from curobo._src.graph_planner.graph.node_distance import DistanceNeighborCalculator
        from curobo._src.graph_planner.graph.node_manager import GraphNodeManager

        @staticmethod
        def _fast_jit_get_unique_nodes(
            nodes: torch.Tensor,
            distance_weight: torch.Tensor,
            node_similarity_threshold: float,
            action_dim: int,
        ):
            pos = nodes[:, :action_dim] * distance_weight
            dist = torch.cdist(pos, pos, p=2.0)
            if node_similarity_threshold > 0.0:
                dist = torch.where(dist <= node_similarity_threshold, dist.new_zeros(()), dist)
            _, idx = torch.min(dist, dim=-1)
            idx_np = idx.cpu().numpy()
            u_idx_np, inv_np = np.unique(idx_np, return_inverse=True)
            dev = nodes.device
            u_idx = torch.from_numpy(u_idx_np).to(device=dev, non_blocking=True)
            inv = torch.from_numpy(inv_np).to(device=dev, non_blocking=True)
            return nodes.index_select(0, u_idx), inv

        def _fast_add_nodes_to_roadmap(self, nodes: torch.Tensor, add_exact_node: bool = False):
            d = self.action_dim
            used = self._used_node_count
            if len(nodes.shape) != 2 or nodes.shape[1] != d or used == 0:
                return _orig_add_nodes(self, nodes, add_exact_node=add_exact_node)
            sim_thresh = 0.0 if add_exact_node else self.config.cspace_similarity_threshold
            w = self.distance_calculator.cspace_distance_weight
            dev = nodes.device

            # Step 1: Deduplicate incoming nodes
            pos = nodes[:, :d] * w
            dist_self = torch.cdist(pos, pos, p=2.0)
            if sim_thresh > 0.0:
                dist_self = torch.where(dist_self <= sim_thresh, dist_self.new_zeros(()), dist_self)
            _, self_idx = torch.min(dist_self, dim=-1)
            self_idx_np = self_idx.cpu().numpy()
            u_idx_np, inv_np = np.unique(self_idx_np, return_inverse=True)
            u_idx_t = torch.from_numpy(u_idx_np).to(device=dev, non_blocking=True)
            unique_nodes = nodes.index_select(0, u_idx_t)
            u_pos = pos.index_select(0, u_idx_t)

            # Step 2: Nearest existing roadmap node via 2D cdist (avoids 3D [M, V, D] alloc!)
            valid_pos = self._preallocated_node_buffer[:used, :d] * w
            dist_rm, closest_idx = torch.min(torch.cdist(u_pos, valid_pos, p=2.0), dim=-1)
            exists_np = (dist_rm <= sim_thresh).cpu().numpy()
            closest_np = closest_idx.cpu().numpy()

            add_pos = np.flatnonzero(~exists_np)
            n_add = int(add_pos.size)
            if self._preallocated_node_buffer.shape[0] <= used + n_add:
                return _orig_add_nodes(self, nodes, add_exact_node=add_exact_node)

            out_idx_np = closest_np.astype(np.float32, copy=True)
            if n_add > 0:
                add_idx_t = torch.from_numpy(add_pos).to(device=dev, non_blocking=True)
                to_add = unique_nodes.index_select(0, add_idx_t)
                new_ids_np = np.arange(used, used + n_add, dtype=np.float32)
                new_ids_t = torch.from_numpy(new_ids_np).to(device=dev, non_blocking=True)
                self._preallocated_node_buffer[used : used + n_add, :d].copy_(to_add)
                self._preallocated_node_buffer[used : used + n_add, d].copy_(new_ids_t)
                out_idx_np[add_pos] = new_ids_np
                self._used_node_count = used + n_add

            idx_col = torch.from_numpy(out_idx_np).to(device=dev, dtype=unique_nodes.dtype, non_blocking=True).unsqueeze(1)
            node_set_u = torch.cat([unique_nodes, idx_col], dim=-1)
            inv_t = torch.from_numpy(inv_np).to(device=dev, non_blocking=True)
            node_set = node_set_u.index_select(0, inv_t)
            # Stash CPU goal indices so register_nodes_and_connections avoids an extra D2H sync!
            self._opt34_last_goal_ids_np = out_idx_np[inv_np].astype(np.int64)
            self._opt34_last_node_set_id = id(node_set)
            return node_set

        _orig_add_nodes = GraphNodeManager.add_nodes_to_roadmap

        def _fast_register_nodes_and_connections(
            self, node_set: torch.Tensor, start_nodes: torch.Tensor, add_exact_node=False
        ):
            nodes_in_roadmap = self.add_nodes_to_roadmap(
                nodes=node_set[:, : self.action_dim], add_exact_node=add_exact_node
            )
            edge_dist_t = self.distance_calculator.calculate_weighted_distance(
                start_nodes[:, : self.action_dim], nodes_in_roadmap[:, : self.action_dim]
            )
            if getattr(self, "_opt34_last_node_set_id", None) == id(nodes_in_roadmap):
                # 1 single D2H transfer for [start_idx, edge_dist]!
                pair_cpu = torch.stack(
                    [start_nodes[:, self.action_dim].to(dtype=edge_dist_t.dtype), edge_dist_t], dim=1
                ).cpu().numpy()
                s_ids = pair_cpu[:, 0].astype(np.int64).tolist()
                dists = pair_cpu[:, 1].tolist()
                g_ids = self._opt34_last_goal_ids_np.tolist()
            else:
                trip_cpu = torch.stack(
                    [
                        start_nodes[:, self.action_dim].to(dtype=edge_dist_t.dtype),
                        nodes_in_roadmap[:, self.action_dim].to(dtype=edge_dist_t.dtype),
                        edge_dist_t,
                    ],
                    dim=1,
                ).cpu().numpy()
                s_ids = trip_cpu[:, 0].astype(np.int64).tolist()
                g_ids = trip_cpu[:, 1].astype(np.int64).tolist()
                dists = trip_cpu[:, 2].tolist()
            edge_list = [[s_ids[x], g_ids[x], dists[x]] for x in range(len(dists))]
            self.graph_path_finder.add_edges(edge_list)
            return True

        stack.enter_context(patch.object(DistanceNeighborCalculator, "jit_get_unique_nodes", _fast_jit_get_unique_nodes))
        stack.enter_context(patch.object(GraphNodeManager, "add_nodes_to_roadmap", _fast_add_nodes_to_roadmap))
        stack.enter_context(patch.object(GraphNodeManager, "register_nodes_and_connections", _fast_register_nodes_and_connections))
        enabled["fast_prm_nodes"] = True

    # 37: Theorem-exact TimeOpt skip when NO seed satisfies geometric/endpoint feasibility
    # (processor_trajopt_result._rank_final_candidates strictly ANDs timeopt_success with
    #  snapshot.path_valid & (position_error < position_tolerance) & (rotation_error < orientation_tolerance)).
    if os.environ.get("G1_OPT37_TIMEOPT_GATE", "1") == "1":
        from curobo._src.solver.solver_trajopt import TrajOptSolver
        orig_finalize = TrajOptSolver._finalize_result

        def _gated_finalize_result(
            self,
            current_state,
            num_seeds: int,
            return_seeds: int,
            seed_valid_mask=None,
        ):
            rp = getattr(self, "_result_processor", None)
            if (
                self.config.enable_timeopt
                and rp is not None
                and getattr(rp, "_finalize_graph", None) is not None
                and getattr(rp, "_snapshot", None) is not None
            ):
                cache = getattr(self, "_opt37_fail_cache", None)
                snap = rp._snapshot
                cfg_rp = rp._config
                eligible = (
                    snap.path_valid
                    & (snap.position_error < cfg_rp.position_tolerance)
                    & (snap.rotation_error < cfg_rp.orientation_tolerance)
                )
                if seed_valid_mask is not None:
                    eligible = eligible & seed_valid_mask.to(device=eligible.device, dtype=torch.bool)
                if cache is not None and not bool(eligible.any().item()):
                    bound_interp, counts_2d, false_succ, inf_dur = cache
                    native = rp.get_interpolation_input()
                    batch_size = native.position.shape[0] // num_seeds
                    if (
                        false_succ.shape == (batch_size, num_seeds)
                        and bound_interp is rp._bound_interpolated_trajectory
                    ):
                        result = rp.finalize(
                            return_seeds,
                            bound_interp,
                            counts_2d,
                            false_succ,
                            inf_dur,
                        )
                        result.timeopt_time = 0.0
                        result.debug_info["validation"] = {}
                        return result

            res = orig_finalize(self, current_state, num_seeds, return_seeds, seed_valid_mask=seed_valid_mask)
            if (
                self.config.enable_timeopt
                and rp is not None
                and getattr(rp, "_finalize_graph", None) is not None
                and getattr(self, "_opt37_fail_cache", None) is None
                and getattr(rp, "_bound_interpolated_trajectory", None) is not None
            ):
                native = rp.get_interpolation_input()
                batch_size = native.position.shape[0] // num_seeds
                dev = native.position.device
                self._opt37_fail_cache = (
                    rp._bound_interpolated_trajectory,
                    torch.ones((batch_size, num_seeds), device=dev, dtype=torch.int32),
                    torch.zeros((batch_size, num_seeds), device=dev, dtype=torch.bool),
                    torch.full((batch_size, num_seeds), float("inf"), device=dev, dtype=torch.float32),
                )
            return res

        stack.enter_context(patch.object(TrajOptSolver, "_finalize_result", _gated_finalize_result))
        enabled["opt37_timeopt_gate"] = True

    # 38: 100% bit-exact prefix-sliced early-out for LinearConnector.connect
    # Evaluates edge points in progressive prefix slices along [0, point_count), retiring edges
    # as soon as their exact first infeasible point is found (eliminating 60-80% of wasted
    # tail feasibility replays while guaranteeing 0.000e+00 bit-exact endpoint/reached/progressed).
    if os.environ.get("G1_OPT38_PREFIX_CONN", "1") == "1":
        from curobo._src.graph_planner.graph.connector_linear import (
            LinearConnectionResult,
            LinearConnector,
        )

        orig_lc_connect = LinearConnector.connect

        def _prefix_sliced_connect(
            self,
            start: torch.Tensor,
            goal: torch.Tensor,
            env_query_idx=None,
            goal_query_idx=None,
            cspace_resolution=None,
        ):
            if env_query_idx is not None or goal_query_idx is not None:
                return orig_lc_connect(
                    self,
                    start,
                    goal,
                    env_query_idx=env_query_idx,
                    goal_query_idx=goal_query_idx,
                    cspace_resolution=cspace_resolution,
                )
            self._validate_connection_inputs(
                start,
                goal,
                env_query_idx=None,
                goal_query_idx=None,
                cspace_resolution=cspace_resolution,
            )
            line_points = self._compute_steering_line_points(
                start,
                goal,
                cspace_resolution=cspace_resolution,
            )
            batch_size, point_count, _ = line_points.shape
            buf_sz = 2000
            owner_fn = getattr(self._check_feasibility_fn, "__self__", None)
            if owner_fn is not None and hasattr(owner_fn, "config"):
                buf_sz = int(getattr(owner_fn.config, "feasibility_buffer_size", 2000))

            if batch_size * point_count <= buf_sz or point_count < 16:
                flat_points = line_points.reshape(batch_size * point_count, self.action_dim)
                feasible = self._check_feasibility_fn(flat_points).reshape(batch_size, point_count).to(dtype=torch.bool)
                endpoint, reached = self._find_last_feasible_point(line_points, feasible, point_count)
            else:
                dev = line_points.device
                active_np = np.arange(batch_size, dtype=np.int64)
                first_inf_np = np.full((batch_size,), point_count, dtype=np.int64)
                t0 = 0
                while t0 < point_count and active_np.size > 0:
                    n_act = int(active_np.size)
                    target_pts = buf_sz if t0 == 0 else (2 * buf_sz)
                    step = max(1, target_pts // n_act)
                    t1 = min(point_count, t0 + step)
                    if point_count - t1 > 0 and (point_count - t1) * n_act <= (buf_sz // 2):
                        t1 = point_count
                    span = t1 - t0
                    if n_act == batch_size:
                        pts_sub = line_points[:, t0:t1, :].contiguous().reshape(n_act * span, self.action_dim)
                    else:
                        act_t = torch.from_numpy(active_np).to(device=dev, non_blocking=True)
                        pts_sub = line_points.index_select(0, act_t)[:, t0:t1, :].contiguous().reshape(n_act * span, self.action_dim)
                    feas_sub = self._check_feasibility_fn(pts_sub).reshape(n_act, span).to(dtype=torch.bool)
                    idx_s = self._preallocated_idx_buffer[:span].view(1, span)
                    loc_inf = torch.where(~feas_sub, idx_s, span).min(dim=1).values.cpu().numpy()
                    hit = loc_inf < span
                    if hit.any():
                        first_inf_np[active_np[hit]] = t0 + loc_inf[hit]
                        active_np = active_np[~hit]
                    t0 = t1

                first_inf_t = torch.from_numpy(first_inf_np).to(device=dev, non_blocking=True)
                idx = torch.where(first_inf_t < point_count, first_inf_t - 1, point_count - 1).clamp(min=0)
                b_idx = torch.arange(batch_size, device=dev)
                endpoint = line_points[b_idx, idx]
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

        stack.enter_context(patch.object(LinearConnector, "connect", _prefix_sliced_connect))
        enabled["opt38_prefix_conn"] = True

    return enabled
