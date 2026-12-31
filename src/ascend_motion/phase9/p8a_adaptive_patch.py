"""Stream 7A: Physical Feasibility Certificate + Wide-Batch NPU Retry + C++ PRM/RRT.

Components:
1. C++ PRM Graph Kernel + C++ Batched BiRRT Growth Loop (p7a_cpp_prm.so).
2. Exact 0-FP Physical Feasibility Certificate via pre-captured B=1 NPU start-state
   evaluator at metrics_rollout activation_distance=0.002 + IK early exit.
3. Wide-Batch NPU Parallel Retry (B=16 auxiliary planner with CubePlanFrontierPRM,
   C++ PRM/RRT, and safe non-unified TimeOpt post-graph) on attempts >= 2.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import os
import sys
from time import perf_counter
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import torch

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import p7a_cpp_prm


def _quantized_key(t: torch.Tensor, scale: float = 1000.0) -> bytes:
    arr = (t.detach().to(dtype=torch.float32) * scale).round().to(dtype=torch.int32).cpu().numpy()
    return hashlib.blake2b(arr.tobytes(), digest_size=16).digest()


@contextmanager
def install_p8a_adaptive(
    planner,
    cp_ctx: Optional[dict] = None,
    *,
    wide_planner=None,
    wide_start_attempt: int = 4,
    wide_max_attempts: int = 12,
    wide_finetune_attempts: int = 1,
    enable_start_cert: bool = True,
    start_cert_act_m: float = 0.002,
    enable_prm_cpp_cache: bool = True,
    enable_prm_cache: bool = False,
    enable_rrt_cpp_loop: bool = True,
    rrt_check_stride: int = 4,
    ik_fail_early_exit: int = 2,
    dedup_failed_seeds: bool = True,
    skip_failed_graph_trajopt: bool = False,
    max_consec_dup: int = 5,
):
    stats: Dict[str, float | int] = {
        "prm_calls": 0,
        "prm_cache_hits": 0,
        "prm_cache_misses": 0,
        "prm_cache_fresh_div": 0,
        "prm_cache_w1_hits": 0,
        "prm_cache_w2_hits": 0,
        "prm_cache_w3_hits": 0,
        "prm_cpp_ms": 0.0,
        "rrt_cpp_calls": 0,
        "rrt_cpp_fallbacks": 0,
        "rrt_cpp_iters": 0,
        "rrt_cpp_ms": 0.0,
        "ik_early_exits": 0,
        "start_cert_exits": 0,
        "wide_calls": 0,
        "wide_successes": 0,
        "dup_trajopt_skips": 0,
        "dup_early_exits": 0,
        "graph_fail_trajopt_skips": 0,
    }

    world_ver = [0]
    prm_cache: Dict[Tuple, dict] = {}
    last_pad_key = [None]
    force_fresh_prm = [False]
    pending_world = [None]
    wide_dirty = [False]

    start_eval = None
    q_start_buf = None
    if enable_start_cert:
        from npu_stage2_algorithms import _NPUBatchStateEvaluator
        start_eval = _NPUBatchStateEvaluator(planner, 1, 1, activation_distance=float(start_cert_act_m))
        start_eval.prewarm()
        q_start_buf = torch.zeros((1, 1, start_eval.dof), device=start_eval.device, dtype=torch.float32)

    def _invalidate_world():
        world_ver[0] += 1
        prm_cache.clear()
        last_pad_key[0] = None
        force_fresh_prm[0] = False

    with ExitStack() as stack:
        orig_update_world = planner.update_world
        scc = getattr(planner, "scene_collision_checker", None)
        orig_clear_cache = getattr(scc, "clear_cache", None) if scc is not None else None

        def tracked_update_world(*a, **kw):
            _invalidate_world()
            if a:
                pending_world[0] = a[0]
            elif "world_cfg" in kw:
                pending_world[0] = kw["world_cfg"]
            wide_dirty[0] = True
            return orig_update_world(*a, **kw)

        stack.enter_context(patch.object(planner, "update_world", tracked_update_world))
        if orig_clear_cache is not None:
            def tracked_clear_cache(*a, **kw):
                _invalidate_world()
                return orig_clear_cache(*a, **kw)
            stack.enter_context(patch.object(scc, "clear_cache", tracked_clear_cache))

        # ------------------------------------------------------------------
        # 1. C++ PRM Graph Kernel + Persistent Static-World Roadmap Cache
        # ------------------------------------------------------------------
        cube_prm = cp_ctx.get("cube_prm") if isinstance(cp_ctx, dict) else None
        if enable_prm_cpp_cache and cube_prm is not None:
            from curobo._src.graph_planner.result import GraphPlannerResult

            def _eval_and_build_layer(
                V_nodes_np: np.ndarray,
                G: int,
                gv_int: List[int],
                n_old: int,
                dmat_prev: torch.Tensor,
                ok_u: List[int],
                ok_v: List[int],
                ok_w: List[float],
                c_start_idx: List[int],
                c_goal_idx: List[int],
                skip_internal: bool = False,
                is_incremental: bool = False,
            ):
                V = int(V_nodes_np.shape[0])
                V_t = torch.from_numpy(np.ascontiguousarray(V_nodes_np, dtype=np.float32))
                dmat_t, eu_t, ev_t = p7a_cpp_prm.cpp_prm_build_edges(
                    V_t, G, gv_int, cube_prm.k_nn, cube_prm.max_edges,
                    n_old, dmat_prev, ok_u, ok_v, c_start_idx, c_goal_idx,
                    skip_internal, is_incremental,
                )
                out_u, out_v, out_w, dist, parent, succ_cpu = p7a_cpp_prm.cpp_prm_eval_chunks_and_search(
                    cube_prm._edge_chunk_graph,
                    cube_prm._euv_buf,
                    cube_prm._edge_ok_out,
                    eu_t,
                    ev_t,
                    dmat_t,
                    V,
                    G,
                    gv_int,
                    cube_prm.max_edges,
                    ok_u,
                    ok_v,
                    ok_w,
                )
                return dmat_t, out_u, out_v, out_w, dist, parent, succ_cpu

            def _filter_internal_edges(ok_u: List[int], ok_v: List[int], ok_w: List[float], G: int):
                ru, rv, rw = [], [], []
                for u, v, w in zip(ok_u, ok_v, ok_w):
                    if (u == 0 or u >= 1 + G) and (v == 0 or v >= 1 + G):
                        ru.append(int(u))
                        rv.append(int(v))
                        rw.append(float(w))
                return ru, rv, rw

            def _run_bridge_wave(
                V_nodes_np: np.ndarray,
                G: int,
                gv_int: List[int],
                dmat_t: torch.Tensor,
                ok_u: List[int],
                ok_v: List[int],
                ok_w: List[float],
                dist_cur: List[float],
                n_cap: int,
                is_w3: bool,
            ):
                V_old = int(V_nodes_np.shape[0])
                if V_old >= cube_prm._V_cap:
                    return V_nodes_np, dmat_t, ok_u, ok_v, ok_w, dist_cur, None, [False] * G

                if is_w3 and cube_prm._prm_act_m > 0.0:
                    if cube_prm.node_eval.sc_cost is not None:
                        cube_prm.node_eval.sc_cost.config.activation_distance.fill_(0.0)
                    if cube_prm.edge_eval.sc_cost is not None:
                        cube_prm.edge_eval.sc_cost.config.activation_distance.fill_(0.0)

                goal_srcs = [1 + g for g in range(G) if gv_int[g]] or [1]
                cs_list = [i for i, d in enumerate(dist_cur) if d < 5e8] or [0]
                dist_g, _ = p7a_cpp_prm.cpp_prm_dijkstra(V_old, ok_u, ok_v, ok_w, goal_srcs)
                cg_list = [i for i, d in enumerate(dist_g) if d < 5e8] or goal_srcs

                dmat_cur = dmat_t.numpy()
                cs_arr = np.asarray(cs_list, dtype=np.int64)
                cg_arr = np.asarray(cg_list, dtype=np.int64)
                d_fg = dmat_cur[np.ix_(cs_arr, cg_arr)]
                flat_d = d_fg.ravel()
                flat_k = min(16, int(flat_d.size))
                if flat_k == 0:
                    return V_nodes_np, dmat_t, ok_u, ok_v, ok_w, dist_cur, None, [False] * G
                if flat_k < int(flat_d.size):
                    top_f = np.argpartition(flat_d, flat_k - 1)[:flat_k]
                    top_f = top_f[np.argsort(flat_d[top_f])]
                else:
                    top_f = np.argsort(flat_d)
                Ng_len = int(cg_arr.size)
                u_f_idx = cs_arr[top_f // Ng_len]
                v_f_idx = cg_arr[top_f % Ng_len]
                rep16 = np.arange(16, dtype=np.int64) % flat_k
                small_arr = cg_arr if int(cg_arr.size) <= int(cs_arr.size) else cs_arr
                if int(small_arr.size) <= 16:
                    s_f_idx = small_arr[np.arange(16, dtype=np.int64) % int(small_arr.size)]
                else:
                    d_to_opp = d_fg.min(axis=0) if (small_arr is cg_arr) else d_fg.min(axis=1)
                    ord_s = np.argsort(d_to_opp)
                    s_f_idx = small_arr[ord_s[:16]]
                uv_np = np.concatenate(
                    [V_nodes_np[u_f_idx[rep16]], V_nodes_np[v_f_idx[rep16]], V_nodes_np[s_f_idx]],
                    axis=0,
                ).astype(np.float32, copy=False)

                cube_prm._call_counter += 1
                off = (cube_prm._call_counter * cube_prm.n_pool) % (7 * cube_prm.n_pool)
                cube_prm._fb_uv_buf.copy_(torch.from_numpy(uv_np))
                cube_prm._fb_U.copy_(cube_prm._halton_bank[off : off + cube_prm.n_pool])
                cube_prm._fb_graph.replay()
                free_mask_w = cube_prm._fb_free_out.cpu().tolist()
                max_add = min(n_cap, cube_prm._V_cap - V_old)
                picked_w = [i for i, ok in enumerate(free_mask_w) if ok][:max_add]
                if not picked_w:
                    return V_nodes_np, dmat_t, ok_u, ok_v, ok_w, dist_cur, None, [False] * G

                pw_t = torch.tensor(picked_w, device=cube_prm.device, dtype=torch.long)
                free_w = cube_prm.node_eval._q_in[:, 0, :].index_select(0, pw_t)
                V_new = V_old + len(picked_w)
                cube_prm._V_pad[V_old:V_new].copy_(free_w)
                V_nodes_np = np.concatenate([V_nodes_np, free_w.cpu().numpy()], axis=0)
                dmat_next, out_u, out_v, out_w, dist_next, parent_next, succ_cpu = _eval_and_build_layer(
                    V_nodes_np, G, gv_int, V_old, dmat_t, ok_u, ok_v, ok_w,
                    cs_list, cg_list, skip_internal=False, is_incremental=True,
                )
                return V_nodes_np, dmat_next, out_u, out_v, out_w, dist_next, parent_next, succ_cpu

            orig_prm_find = cube_prm.find_path

            def fast_prm_find(graph_starts, graph_goals, query_mask=None, interpolation_steps=72):
                if not cube_prm._prm_graphs_captured:
                    cube_prm.prewarm()
                G = int(graph_goals.shape[0])
                if G > cube_prm.G_max:
                    return orig_prm_find(graph_starts, graph_goals, query_mask=query_mask, interpolation_steps=interpolation_steps)

                t0 = perf_counter()
                cube_prm.stats["calls"] += 1
                stats["prm_calls"] += 1
                q_start = graph_starts[0:1]
                if query_mask is None:
                    gv_cpu = [True] * G
                else:
                    gv_cpu = [bool(v) for v in query_mask.reshape(G).to(dtype=torch.bool).cpu().tolist()]
                gv_int = [1 if v else 0 for v in gv_cpu]

                qs_np = q_start.detach().to(dtype=torch.float32).cpu().numpy()
                qg_np = graph_goals.detach().to(dtype=torch.float32).cpu().numpy()
                ckey = (world_ver[0], qs_np.tobytes(), G)
                ent = None if (not enable_prm_cache or force_fresh_prm[0]) else prm_cache.get(ckey)
                if force_fresh_prm[0]:
                    stats["prm_cache_fresh_div"] += 1
                    force_fresh_prm[0] = False

                with torch.no_grad():
                    relaxed_w3 = False
                    try:
                        path_seqs = None
                        succ_out = [False] * G
                        if ent is None:
                            stats["prm_cache_misses"] += 1
                            cube_prm._call_counter += 1
                            off = (cube_prm._call_counter * cube_prm.n_pool) % (7 * cube_prm.n_pool)
                            cube_prm._w1_qs.copy_(q_start)
                            if G == cube_prm.G_max:
                                cube_prm._w1_qg.copy_(graph_goals)
                            else:
                                wrap_idx = (torch.arange(cube_prm.G_max, device=cube_prm.device) % G).long()
                                cube_prm._w1_qg.copy_(graph_goals.index_select(0, wrap_idx))
                            cube_prm._w1_U.copy_(cube_prm._halton_bank[off : off + cube_prm.n_pool])
                            cube_prm._w1_graph.replay()
                            free_mask_cpu = cube_prm._w1_free_out.cpu().tolist()
                            q_pool1 = cube_prm.node_eval._q_in[:, 0, :]
                            picked1 = cube_prm._select_quota_indices_cpu(free_mask_cpu)
                            if not picked1:
                                dt_ms = (perf_counter() - t0) * 1000.0
                                cube_prm.stats["total_ms"] += dt_ms
                                stats["prm_cpp_ms"] += dt_ms
                                return None

                            max_w1 = max(0, cube_prm._V_cap - (1 + G))
                            picked1 = picked1[:max_w1]
                            p1_t = torch.tensor(picked1, device=cube_prm.device, dtype=torch.long)
                            free1 = q_pool1.index_select(0, p1_t)
                            V = 1 + G + len(picked1)
                            cube_prm._V_pad[0:1].copy_(q_start)
                            cube_prm._V_pad[1 : 1 + G].copy_(graph_goals)
                            cube_prm._V_pad[1 + G : V].copy_(free1)
                            V_nodes_np = cube_prm._V_pad[:V].cpu().numpy()

                            dmat_t, ok_u, ok_v, ok_w, dist_cur, parent_cur, succ_cpu = _eval_and_build_layer(
                                V_nodes_np, G, gv_int, 0, torch.empty(0, dtype=torch.float32),
                                [], [], [], [], [], skip_internal=False, is_incremental=False,
                            )
                            if any(succ_cpu):
                                cube_prm.stats["wave1_hits"] += 1
                                path_seqs, succ_out = cube_prm._backtrack_indices(parent_cur, succ_cpu, G)
                            else:
                                V_nodes_np, dmat_t, ok_u, ok_v, ok_w, dist_cur, parent_w2, succ_cpu = _run_bridge_wave(
                                    V_nodes_np, G, gv_int, dmat_t, ok_u, ok_v, ok_w, dist_cur, 128, is_w3=False
                                )
                                if any(succ_cpu) and parent_w2 is not None:
                                    cube_prm.stats["frontier_wave2_hits"] += 1
                                    path_seqs, succ_out = cube_prm._backtrack_indices(parent_w2, succ_cpu, G)

                            ru, rv, rw = _filter_internal_edges(ok_u, ok_v, ok_w, G)
                            ent = {
                                "V_rm_np": np.ascontiguousarray(V_nodes_np[1 + G :], dtype=np.float32),
                                "rm_ok_u": ru,
                                "rm_ok_v": rv,
                                "rm_ok_w": rw,
                                "V_w3_extra": None,
                                "w3_ok_u": [],
                                "w3_ok_v": [],
                                "w3_ok_w": [],
                            }
                            prm_cache[ckey] = ent
                            last_pad_key[0] = ckey

                            if path_seqs is None or not any(succ_out):
                                relaxed_w3 = True
                                V_1mm_len = int(V_nodes_np.shape[0])
                                V_nodes_np, dmat_t, ok_u3, ok_v3, ok_w3, dist_cur, parent_w3, succ_cpu = _run_bridge_wave(
                                    V_nodes_np, G, gv_int, dmat_t, ok_u, ok_v, ok_w, dist_cur, 96, is_w3=True
                                )
                                if int(V_nodes_np.shape[0]) > V_1mm_len:
                                    ru3, rv3, rw3 = _filter_internal_edges(ok_u3, ok_v3, ok_w3, G)
                                    ent["V_w3_extra"] = np.ascontiguousarray(V_nodes_np[V_1mm_len:], dtype=np.float32)
                                    ent["w3_ok_u"] = ru3
                                    ent["w3_ok_v"] = rv3
                                    ent["w3_ok_w"] = rw3
                                if any(succ_cpu) and parent_w3 is not None:
                                    cube_prm.stats["frontier_wave3_hits"] += 1
                                    path_seqs, succ_out = cube_prm._backtrack_indices(parent_w3, succ_cpu, G)
                        else:
                            stats["prm_cache_hits"] += 1
                            V_rm_np = ent["V_rm_np"]
                            N_rm = int(V_rm_np.shape[0])
                            V = 1 + G + N_rm
                            cube_prm._V_pad[0:1].copy_(q_start)
                            cube_prm._V_pad[1 : 1 + G].copy_(graph_goals)
                            if last_pad_key[0] != ckey and N_rm > 0:
                                cube_prm._V_pad[1 + G : V].copy_(torch.from_numpy(V_rm_np).to(device=cube_prm.device))
                                last_pad_key[0] = ckey
                            V_nodes_np = np.concatenate([qs_np, qg_np, V_rm_np], axis=0)

                            dmat_t, ok_u, ok_v, ok_w, dist_cur, parent_cur, succ_cpu = _eval_and_build_layer(
                                V_nodes_np, G, gv_int, 0, torch.empty(0, dtype=torch.float32),
                                ent["rm_ok_u"], ent["rm_ok_v"], ent["rm_ok_w"], [], [],
                                skip_internal=True, is_incremental=False,
                            )
                            if any(succ_cpu):
                                cube_prm.stats["wave1_hits"] += 1
                                stats["prm_cache_w1_hits"] += 1
                                path_seqs, succ_out = cube_prm._backtrack_indices(parent_cur, succ_cpu, G)
                            else:
                                V_nodes_np, dmat_t, ok_u, ok_v, ok_w, dist_cur, parent_w2, succ_cpu = _run_bridge_wave(
                                    V_nodes_np, G, gv_int, dmat_t, ok_u, ok_v, ok_w, dist_cur, 96, is_w3=False
                                )
                                if int(V_nodes_np.shape[0]) > V:
                                    ru, rv, rw = _filter_internal_edges(ok_u, ok_v, ok_w, G)
                                    ent["V_rm_np"] = np.ascontiguousarray(V_nodes_np[1 + G :], dtype=np.float32)
                                    ent["rm_ok_u"] = ru
                                    ent["rm_ok_v"] = rv
                                    ent["rm_ok_w"] = rw
                                    last_pad_key[0] = ckey
                                if any(succ_cpu) and parent_w2 is not None:
                                    cube_prm.stats["frontier_wave2_hits"] += 1
                                    stats["prm_cache_w2_hits"] += 1
                                    path_seqs, succ_out = cube_prm._backtrack_indices(parent_w2, succ_cpu, G)
                                else:
                                    # Only run 1 clean Wave-3 check on new goals (never pile/cache old Wave-3 edges that could suppress BiRRT!)
                                    relaxed_w3 = True
                                    cube_prm.node_eval.sc_cost.config.activation_distance.fill_(0.0)
                                    cube_prm.edge_eval.sc_cost.config.activation_distance.fill_(0.0)
                                    V_nodes_np, dmat3, ok_u3, ok_v3, ok_w3, dist3, parent_w3, succ_cpu = _run_bridge_wave(
                                        V_nodes_np, G, gv_int, dmat_t, ok_u, ok_v, ok_w, dist_cur, 64, is_w3=True
                                    )
                                    if any(succ_cpu) and parent_w3 is not None:
                                        cube_prm.stats["frontier_wave3_hits"] += 1
                                        stats["prm_cache_w3_hits"] += 1
                                        path_seqs, succ_out = cube_prm._backtrack_indices(parent_w3, succ_cpu, G)

                        if path_seqs is None or not any(succ_out):
                            dt_ms = (perf_counter() - t0) * 1000.0
                            cube_prm.stats["total_ms"] += dt_ms
                            stats["prm_cpp_ms"] += dt_ms
                            return None

                        wp = cube_prm._shortcut_and_interpolate(path_seqs, V_nodes_np, interpolation_steps)
                        succ = torch.tensor(succ_out, device=cube_prm.device, dtype=torch.bool)
                    finally:
                        if relaxed_w3:
                            if cube_prm.node_eval.sc_cost is not None:
                                cube_prm.node_eval.sc_cost.config.activation_distance.fill_(cube_prm._prm_act_m)
                            if cube_prm.edge_eval.sc_cost is not None:
                                cube_prm.edge_eval.sc_cost.config.activation_distance.fill_(cube_prm._prm_act_m)

                dt_ms = (perf_counter() - t0) * 1000.0
                cube_prm.stats["total_ms"] += dt_ms
                stats["prm_cpp_ms"] += dt_ms
                return GraphPlannerResult(success=succ, interpolated_waypoints=wp, solve_time=dt_ms / 1000.0)

            stack.enter_context(patch.object(cube_prm, "find_path", fast_prm_find))

        # ------------------------------------------------------------------
        # 2. C++ Batched BiRRT Growth Loop + Batched Halton Proposals
        # ------------------------------------------------------------------
        gp = getattr(planner, "graph_planner", None)
        if enable_rrt_cpp_loop and gp is not None and hasattr(gp, "_run_growth_steps"):
            from curobo._src.graph_planner.rrt import torch_rrt_search as trrt
            from curobo._src.graph_planner.rrt.planner_bi_rrt import _RRTConnectionRecord

            rrt_graph_cache = None
            exec_fn = getattr(planner, "_p7a_rrt_exec_fn", None) or trrt.TorchRRTGrowthStep.execute
            for cell in (exec_fn.__closure__ or ()):
                val = cell.cell_contents
                if isinstance(val, dict):
                    rrt_graph_cache = val
                    break

            orig_run_growth_steps = gp._run_growth_steps

            def fast_run_growth_steps(request, state, workspace, padded_env, padded_goal, profile_checkpoint):
                if (
                    rrt_graph_cache is None
                    or gp.config.sample_projection is not None
                    or not isinstance(workspace, trrt.TorchRRTWorkspace)
                    or len(workspace.growth_steps) != 2
                    or not isinstance(workspace.growth_steps[0], trrt.TorchRRTGrowthStep)
                ):
                    stats["rrt_cpp_fallbacks"] += 1
                    return orig_run_growth_steps(request, state, workspace, padded_env, padded_goal, profile_checkpoint)

                gs0 = workspace.growth_steps[0]
                gs1 = workspace.growth_steps[1]
                ws_B = int(workspace.batch_size)
                S = int(gp.config.samples_per_iteration)
                D = int(gp.resources.action_dim)
                prop_shape = (ws_B, S, D)
                qa_ptr = workspace.query_active.data_ptr()
                env_ptr = padded_env.data_ptr()
                e0 = rrt_graph_cache.get((id(gs0), prop_shape, qa_ptr, env_ptr))
                e1 = rrt_graph_cache.get((id(gs1), prop_shape, qa_ptr, env_ptr))
                if e0 is None or e1 is None:
                    stats["rrt_cpp_fallbacks"] += 1
                    return orig_run_growth_steps(request, state, workspace, padded_env, padded_goal, profile_checkpoint)

                t_rrt0 = perf_counter()
                g0, _, in_prop_0, _ = e0
                g1, _, in_prop_1, _ = e1
                iteration_budget = int(gp.config.max_iterations + gp.config.failure_extension_iterations)
                if not any(state.active_host) or all(
                    solved or not valid for solved, valid in zip(state.group_solved, state.group_valid_host)
                ):
                    return 0, {}, {}

                proposals_all = gp.resources.sampler.generate_action_samples(
                    iteration_budget * ws_B * S
                ).reshape(iteration_budget, ws_B, S, D)

                init_active = [1 if x else 0 for x in state.active_host[: request.batch_size]]
                group_ids = [int(x) for x in state.group_ids_host[: request.batch_size]]
                group_valid = [1 if x else 0 for x in state.group_valid_host]

                growth_steps, conn_out, sc_out, gc_out, qa_out, lane_solve_iter = p7a_cpp_prm.cpp_rrt_growth_loop(
                    g0,
                    g1,
                    in_prop_0,
                    in_prop_1,
                    proposals_all,
                    workspace.query_active,
                    workspace.path_reconstruction.connection_indices,
                    workspace.start_tree.counts,
                    workspace.goal_tree.counts,
                    int(request.batch_size),
                    iteration_budget,
                    int(rrt_check_stride),
                    init_active,
                    group_ids,
                    group_valid,
                )

                for b in range(int(request.batch_size)):
                    if not state.active_host[b]:
                        continue
                    if not qa_out[b]:
                        s_idx = int(conn_out[2 * b])
                        g_idx = int(conn_out[2 * b + 1])
                        if s_idx >= 0 and g_idx >= 0:
                            group_index = state.group_ids_host[b]
                            it_val = int(lane_solve_iter[b]) if int(lane_solve_iter[b]) > 0 else int(growth_steps)
                            state.connection_records.append(
                                _RRTConnectionRecord(
                                    lane=b,
                                    start_index=s_idx,
                                    goal_index=g_idx,
                                    iterations=it_val,
                                    start_count=int(sc_out[b]),
                                    goal_count=int(gc_out[b]),
                                )
                            )
                            state.group_solved[group_index] = True
                            state.active_host[b] = False

                stats["rrt_cpp_calls"] += 1
                stats["rrt_cpp_iters"] += int(growth_steps)
                stats["rrt_cpp_ms"] += (perf_counter() - t_rrt0) * 1000.0
                return int(growth_steps), {}, {}

            stack.enter_context(patch.object(gp, "_run_growth_steps", fast_run_growth_steps))

        # ------------------------------------------------------------------
        # 3. Zero-Loss Retry Guard in MotionPlanner._plan_pose_single
        # ------------------------------------------------------------------
        if ik_fail_early_exit > 0 or dedup_failed_seeds or enable_start_cert or wide_planner is not None:
            from curobo._src.motion import motion_planner as mp_mod

            orig_pps = planner._plan_pose_single

            def guarded_plan_pose_single(
                goal_tool_poses,
                current_state,
                use_implicit_goal: bool = True,
                max_attempts: int = 20,
                enable_graph_attempt: int = 1,
                tool_relative_transform_target=None,
                finetune_attempts: int = 1,
                initial_iters: Optional[int] = None,
            ):
                if getattr(planner, "_warming_up", False) or int(max_attempts) <= 1:
                    return orig_pps(
                        goal_tool_poses,
                        current_state,
                        use_implicit_goal=use_implicit_goal,
                        max_attempts=max_attempts,
                        enable_graph_attempt=enable_graph_attempt,
                        tool_relative_transform_target=tool_relative_transform_target,
                        finetune_attempts=finetune_attempts,
                        initial_iters=initial_iters,
                    )

                ts = planner.trajopt_solver
                planner._reset_graph_telemetry()
                trajopt_result = None
                total_time = 0.0
                solve_time = 0.0
                og_current_state = current_state.clone()
                num_seeds = ts.config.num_seeds
                planner._last_planning_attempts = 0
                reusable_ik_result = None

                consec_ik_fail = 0
                seen_failed_trajopt = set()
                consec_dup = 0
                consec_graph_fail = 0
                esc_thresh = int(getattr(ts, "_npu_native_escalate_attempt_threshold", 4))
                cp_state = cp_ctx.get("state") if isinstance(cp_ctx, dict) else None

                for current_attempt in range(max_attempts):
                    if current_attempt == 0 and start_eval is not None:
                        q_start_buf[0, 0].copy_(og_current_state.position.view(-1)[: start_eval.dof])
                        if float(start_eval.eval_max_pen(q_start_buf)[0].item()) > 1e-6:
                            stats["start_cert_exits"] += 1
                            break
                    if wide_planner is not None and current_attempt >= int(wide_start_attempt):
                        if wide_dirty[0] and pending_world[0] is not None:
                            wide_planner.scene_collision_checker.clear_cache()
                            wide_planner.update_world(pending_world[0])
                            wide_dirty[0] = False
                        _ts16 = getattr(wide_planner, "trajopt_solver", None)
                        _prev_pre = getattr(_ts16, "_npu_prechecked_static", None) if _ts16 is not None else None
                        if _ts16 is not None:
                            _ts16._npu_prechecked_static = getattr(ts, "_npu_prechecked_static", None)
                        try:
                            wide_res = wide_planner._plan_pose_single(
                                goal_tool_poses,
                                og_current_state,
                                use_implicit_goal=use_implicit_goal,
                                max_attempts=int(wide_max_attempts),
                                enable_graph_attempt=0,
                                tool_relative_transform_target=tool_relative_transform_target,
                                finetune_attempts=int(wide_finetune_attempts),
                                initial_iters=initial_iters,
                            )
                        finally:
                            if _ts16 is not None:
                                _ts16._npu_prechecked_static = _prev_pre
                        planner._last_planning_attempts = current_attempt + int(getattr(wide_planner, "_last_planning_attempts", 0))
                        stats["wide_calls"] += 1
                        if wide_res is not None:
                            if torch.count_nonzero(wide_res.success) > 0:
                                stats["wide_successes"] += 1
                            wide_res.total_time += total_time
                            wide_res.solve_time += solve_time
                            return wide_res
                        break
                    planner._last_planning_attempts = current_attempt + 1
                    current_state_iter = og_current_state.clone()
                    reuse_ik_result = (
                        current_attempt == enable_graph_attempt
                        and planner.graph_planner is not None
                        and reusable_ik_result is not None
                    )
                    if reuse_ik_result:
                        ik_result = reusable_ik_result
                        reusable_ik_result = None
                    else:
                        reusable_ik_result = None
                        ik_result = planner.ik_solver.solve_pose(
                            goal_tool_poses,
                            return_seeds=num_seeds,
                            current_state=current_state_iter,
                            tool_relative_transform_target=tool_relative_transform_target,
                        )
                        total_time += ik_result.total_time
                        solve_time += ik_result.solve_time

                    success_count = int(torch.count_nonzero(ik_result.success).item())
                    if success_count == 0:
                        consec_ik_fail += 1
                        if ik_fail_early_exit > 0 and consec_ik_fail >= int(ik_fail_early_exit) and consec_ik_fail == current_attempt + 1:
                            stats["ik_early_exits"] += 1
                            break
                        continue
                    consec_ik_fail = 0

                    if current_attempt + 1 == enable_graph_attempt and planner.graph_planner is not None:
                        reusable_ik_result = ik_result

                    seed_config = ik_result.solution
                    ik_success = ik_result.success
                    if success_count < num_seeds:
                        good_solution = seed_config[ik_success][0].view(1, 1, -1)
                        seed_config = torch.where(
                            ik_success.unsqueeze(-1),
                            seed_config,
                            good_solution,
                        )

                    seed_fitter = getattr(planner, "graph_seed_fitter", None) if use_implicit_goal else None
                    _wide_mode = getattr(planner, "_p8_seed_mode", None)
                    _use_graph = (
                        current_attempt >= enable_graph_attempt
                        and planner.graph_planner is not None
                    )
                    if _wide_mode is None or not _use_graph:
                        seed_traj = mp_mod._fit_linear_seed_trajectories(
                            current_state_iter,
                            seed_config,
                            ts.action_horizon,
                            seed_fitter,
                        )
                    trajectory_source = "linear_fit" if seed_fitter is not None else "linear"
                    used_graph_seed = False
                    finetune_dt_scale = 0.6
                    time_optimal_iters = 25
                    finetune_iters = 25
                    if _use_graph:
                        graph_seed = planner._get_graph_seed_trajectories(
                            current_state_iter,
                            seed_config,
                            goal_valid=ik_success,
                            use_bspline_fitter=use_implicit_goal,
                        )
                        if graph_seed is None:
                            continue
                        seed_traj = graph_seed
                        trajectory_source = "graph_fit" if seed_fitter is not None else "graph"
                        used_graph_seed = True
                        if skip_failed_graph_trajopt and current_attempt >= 2:
                            gs_ok = getattr(planner, "_last_graph_seed_success", None)
                            if gs_ok is not None and not bool(torch.any(gs_ok).item()):
                                consec_graph_fail += 1
                                if consec_graph_fail >= 6 and (current_attempt + 1) != esc_thresh:
                                    stats["graph_fail_trajopt_skips"] += 1
                                    continue
                            else:
                                consec_graph_fail = 0

                    # If PRM succeeded on this attempt, mark that next attempt should sample fresh PRM diversity if TrajOpt fails
                    prm_used_clean = bool(cp_state and cp_state.get("prm_clean_seed", False))

                    if dedup_failed_seeds and current_attempt >= 2:
                        is_esc = (current_attempt + 1 >= esc_thresh) or bool(getattr(ts, "_npu_native_force_escalation", False))
                        fp = (_quantized_key(seed_config), _quantized_key(seed_traj), is_esc)
                        if fp in seen_failed_trajopt:
                            stats["dup_trajopt_skips"] += 1
                            consec_dup += 1
                            if prm_used_clean:
                                force_fresh_prm[0] = True
                            if max_consec_dup > 0 and is_esc and consec_dup >= int(max_consec_dup):
                                stats["dup_early_exits"] += 1
                                break
                            continue
                        consec_dup = 0

                    if mp_mod._should_evaluate_seed_before_trajopt(
                        planner.config, used_graph_seed
                    ) and mp_mod._can_evaluate_seed(planner.config, seed_fitter, planner._warming_up):
                        seed_result = ts.evaluate_pose_seed(
                            goal_tool_poses,
                            current_state_iter,
                            seed_traj,
                            use_implicit_goal=use_implicit_goal,
                            trajectory_source=trajectory_source,
                            seed_valid_mask=(planner._last_graph_seed_success if used_graph_seed else None),
                            tool_relative_transform_target=tool_relative_transform_target,
                        )
                        total_time += seed_result.total_time
                        if torch.count_nonzero(seed_result.success) > 0:
                            seed_result.total_time = total_time
                            seed_result.solve_time = solve_time
                            return seed_result
                        if not planner.config.enable_trajopt:
                            trajopt_result = seed_result
                            continue

                    trajopt_result = ts.solve_pose(
                        goal_tool_poses,
                        current_state_iter,
                        seed_config=seed_config,
                        seed_traj=seed_traj,
                        use_implicit_goal=use_implicit_goal,
                        finetune_attempts=finetune_attempts,
                        initial_iters=initial_iters,
                        finetune_dt_scale=finetune_dt_scale,
                        time_optimal_iters=time_optimal_iters,
                        finetune_iters=finetune_iters,
                        tool_relative_transform_target=tool_relative_transform_target,
                    )
                    total_time += trajopt_result.total_time
                    solve_time += trajopt_result.solve_time
                    trajopt_result.debug_info["trajectory_source"] = "trajopt"
                    trajopt_result.trajectory_source = "trajopt"
                    if torch.count_nonzero(trajopt_result.success) > 0:
                        break
                    if prm_used_clean:
                        force_fresh_prm[0] = True
                    if dedup_failed_seeds and current_attempt >= 1:
                        is_esc = (current_attempt + 1 >= esc_thresh) or bool(getattr(ts, "_npu_native_force_escalation", False))
                        seen_failed_trajopt.add((_quantized_key(seed_config), _quantized_key(seed_traj), is_esc))

                if trajopt_result is not None:
                    trajopt_result.total_time = total_time
                    trajopt_result.solve_time = solve_time
                return trajopt_result

            stack.enter_context(patch.object(planner, "_plan_pose_single", guarded_plan_pose_single))

        yield stats


def snapshot_global_hooks() -> dict:
    """Snapshot class-level RRT and TimeOptSolver hooks installed by v2fast_npu_native."""
    from curobo._src.graph_planner.rrt import torch_rrt_search as trrt
    from curobo._src.graph_planner.rrt.resources_rrt_planner import RRTPlannerResources
    from curobo._src.solver.solver_timeopt import TimeOptSolver

    return {
        "feas": RRTPlannerResources._compute_sample_feasibility,
        "feas_env": RRTPlannerResources._compute_sample_feasibility_with_env,
        "extend": trrt.TorchRRTGrowthStep._extend,
        "execute": trrt.TorchRRTGrowthStep.execute,
        "reconstruct": trrt.reconstruct,
        "timeopt": TimeOptSolver.timeopt,
    }


def snapshot_mp_hooks() -> dict:
    """Snapshot module-level MotionPlanner seed-fitting hooks."""
    from curobo._src.motion import motion_planner as mp_mod

    return {
        "fit_lin": mp_mod._fit_linear_seed_trajectories,
        "should_eval": mp_mod._should_evaluate_seed_before_trajopt,
    }


def attach_wide_retry_dispatch(
    ds_stack: ExitStack,
    planner,
    wide_planner,
    b4_hooks: dict,
    b16_hooks: dict,
    orig_mp_hooks: dict,
    p4_mp_hooks: dict,
):
    """Route global RRT, TimeOptSolver, and mp_mod hooks cleanly between primary B=4 and wide B=16 planners."""
    from curobo._src.graph_planner.rrt import torch_rrt_search as trrt
    from curobo._src.graph_planner.rrt.resources_rrt_planner import RRTPlannerResources
    from curobo._src.motion import motion_planner as mp_mod
    from curobo._src.solver.solver_timeopt import TimeOptSolver

    wide_res = wide_planner.graph_planner.resources
    wide_ws_set = {id(w) for w in wide_planner.graph_planner._torch_workspaces.values()}
    wide_ro_ids = {id(r) for r in wide_planner.trajopt_solver.additional_metrics_rollouts.values()}
    wide_ro_ids.add(id(wide_planner.trajopt_solver.metrics_rollout))
    wide_lanes = int(wide_planner.trajopt_solver.config.num_seeds)
    b4_lanes = int(planner.trajopt_solver.config.num_seeds)

    planner._p7a_rrt_exec_fn = b4_hooks["execute"]
    wide_planner._p7a_rrt_exec_fn = b16_hooks["execute"]
    in_wide = [False]

    def _d_feas(self_res, *a, **kw):
        return (b16_hooks if self_res is wide_res else b4_hooks)["feas"](self_res, *a, **kw)

    def _d_feas_env(self_res, *a, **kw):
        return (b16_hooks if self_res is wide_res else b4_hooks)["feas_env"](self_res, *a, **kw)

    def _d_extend(self_step, *a, **kw):
        return (b16_hooks if getattr(self_step, "planner", None) is wide_planner else b4_hooks)["extend"](self_step, *a, **kw)

    def _d_execute(self_step, *a, **kw):
        return (b16_hooks if getattr(self_step, "planner", None) is wide_planner else b4_hooks)["execute"](self_step, *a, **kw)

    def _d_reconstruct(workspace, *a, **kw):
        is_w = id(workspace) in wide_ws_set or any(
            workspace is w for w in wide_planner.graph_planner._torch_workspaces.values()
        )
        return (b16_hooks if is_w else b4_hooks)["reconstruct"](workspace, *a, **kw)

    def _d_timeopt(self_to, *a, **kw):
        is_w = (int(getattr(self_to, "lanes", 0)) == wide_lanes) or (id(getattr(self_to, "rollout", None)) in wide_ro_ids)
        return (b16_hooks if is_w else b4_hooks)["timeopt"](self_to, *a, **kw)

    def _d_fit_lin(current_state, seed_config, action_horizon, seed_fitter, *a, **kw):
        if in_wide[0] or int(seed_config.shape[1]) != b4_lanes:
            return orig_mp_hooks["fit_lin"](current_state, seed_config, action_horizon, seed_fitter, *a, **kw)
        return p4_mp_hooks["fit_lin"](current_state, seed_config, action_horizon, seed_fitter, *a, **kw)

    def _d_should_eval(*a, **kw):
        if in_wide[0]:
            return False  # Wide retry uses the warmed trajopt path.
        return p4_mp_hooks["should_eval"](*a, **kw)

    ds_stack.enter_context(patch.object(wide_planner, "_p8_seed_mode", 'graph', create=True))
    orig_wpps = wide_planner._plan_pose_single

    def _wrap_wpps(*a, **kw):
        in_wide[0] = True
        try:
            return orig_wpps(*a, **kw)
        finally:
            in_wide[0] = False

    ds_stack.enter_context(patch.object(RRTPlannerResources, "_compute_sample_feasibility", _d_feas))
    ds_stack.enter_context(patch.object(RRTPlannerResources, "_compute_sample_feasibility_with_env", _d_feas_env))
    ds_stack.enter_context(patch.object(trrt.TorchRRTGrowthStep, "_extend", _d_extend))
    ds_stack.enter_context(patch.object(trrt.TorchRRTGrowthStep, "execute", _d_execute))
    ds_stack.enter_context(patch.object(trrt, "reconstruct", _d_reconstruct))
    ds_stack.enter_context(patch.object(TimeOptSolver, "timeopt", _d_timeopt))
    ds_stack.enter_context(patch.object(mp_mod, "_fit_linear_seed_trajectories", _d_fit_lin))
    ds_stack.enter_context(patch.object(mp_mod, "_should_evaluate_seed_before_trajopt", _d_should_eval))
    ds_stack.enter_context(patch.object(wide_planner, "_plan_pose_single", _wrap_wpps))
    return lambda flag: in_wide.__setitem__(0, bool(flag))


def warm_wide_retry_planner(
    wide_planner,
    cfg,
    warm_scene,
    warm_row,
    sync,
    base_plan_fn,
    prewarm_ik_lbfgs_fn,
    prewarm_rrt_fn,
    set_in_wide,
    finetune_attempts: int = 1,
):
    """Prewarm wide B=16 retry planner (IK L-BFGS, BiRRT, TrajOpt escalation, and TrajOpt L-BFGS) with 0 post-warmup captures."""
    from curobo._src.motion import motion_planner as mp_mod
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.pose import Pose
    from curobo._src.types.tool_pose import GoalToolPose

    ts16 = wide_planner.trajopt_solver
    lanes = int(ts16.config.num_seeds)
    set_in_wide(True)
    try:
        ts16._npu_native_force_escalation = True
        base_plan_fn(wide_planner, cfg, warm_scene, warm_row, sync)
        ts16._npu_native_force_escalation = False
        prewarm_ik_lbfgs_fn(wide_planner, lambda: base_plan_fn(wide_planner, cfg, warm_scene, warm_row, sync))
        for _ in range(2):
            base_plan_fn(wide_planner, cfg, warm_scene, warm_row, sync)
        prewarm_rrt_fn(wide_planner, lane_count=lanes)

        wide_planner.scene_collision_checker.clear_cache()
        wide_planner.update_world(warm_scene)
        st = JointState.from_position(cfg.to_device([warm_row["start"]]), joint_names=list(wide_planner.joint_names))
        tg = warm_row["goal_pose"]
        pose = Pose.from_list(tg["position_xyz"] + tg["quaternion_wxyz"], device_cfg=cfg)
        goal = GoalToolPose.from_poses({"panda_hand": pose}, ordered_tool_frames=wide_planner.tool_frames)
        with patch.object(mp_mod, "_should_evaluate_seed_before_trajopt", return_value=False):
            for force_esc in (False, True):
                ts16._npu_native_force_escalation = force_esc
                wide_planner.plan_pose(goal, st, max_attempts=2, enable_graph_attempt=0, finetune_attempts=int(finetune_attempts))

        far_pose = Pose.from_list([3.0, 0.0, 1.0] + tg["quaternion_wxyz"], device_cfg=cfg)
        far_goal = GoalToolPose.from_poses({"panda_hand": far_pose}, ordered_tool_frames=wide_planner.tool_frames)
        wide_planner.ik_solver.solve_pose(far_goal, return_seeds=lanes, current_state=st)
        seed_q = st.position.view(1, 1, -1).expand(1, lanes, -1).contiguous()
        seed_t = st.position.view(1, 1, 1, -1).expand(1, lanes, ts16.action_horizon, -1).contiguous()
        _ft_list = (0, 1) if int(finetune_attempts) == 0 else (int(finetune_attempts),)
        for _ft in _ft_list:
            for force_esc in (False, True):
                ts16._npu_prechecked_static = True
                ts16._npu_native_force_escalation = force_esc
                ts16.solve_pose(far_goal, st, seed_config=seed_q, seed_traj=seed_t, use_implicit_goal=True, finetune_attempts=_ft)
        ts16._npu_prechecked_static = None
        ts16._npu_native_force_escalation = False
    finally:
        set_in_wide(False)
    sync()

# Compatibility with Phase 7 callers.
install_p7a_retry = install_p8a_adaptive
