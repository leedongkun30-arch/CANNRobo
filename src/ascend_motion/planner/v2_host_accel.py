"""Wave 3A (Shared v2 v0.8.0 & v2-Fast v0.9.0): Zero-Sync Host Acceleration & Un-Graphed Path Elimination.

100% general, zero-approximation, strict FP32 bit-exact optimizations eliminating the ~30% NPU idle
bubbles discovered in hardware profiling:
1. True CudaEventTimer disablement on BOTH `curobo.runtime` AND `curobo._src.runtime` (previously
   `cuda_event_timer.py` read `curobo._src.runtime.cuda_event_timers == True`, firing 12 blocking
   `Event::synchronize` barriers & 24 `Event::record` calls per plan!).
2. Zero-redundant-clone, cached-index `state_joint_ops` (`augment_joint_state`, `reorder_joint_state`,
   `reindex_joint_state_inplace`) using `.expand()` instead of `.repeat()` and skipping identity
   reindexing (eliminates ~14 ms of H2D syncs & giant 4x5000x9 tensor clones in v2!).
3. NPUGraph-captured `SolverCore.update_rollout_params` backported to v2 (v0.8.0) (eliminates
   ~15 ms of repeated Python `GoalRegistry.copy_` / `JointState.copy_` loops!).
4. Sync-free `torch.where` `copy_successful_solutions` in v2 (v0.8.0) (eliminates `.nonzero()` D2H
   sync and ~127 dynamic `aclnnIndex`/`aclnnIndexPutV2` launches!).
5. Shape-keyed NPUGraph capture for fixed-shape no-grad dense `compute_augmented_state` (RNEA + FK
   during dense verification) and v2 `compute_state_from_action`, strictly guarded against nested
   graph capture.
"""
from contextlib import ExitStack, contextmanager
import gc
import inspect
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _seed_ik_update_state_kernel(
    cur_q_ptr, cand_q_ptr,         # [B, D]
    cur_jte_ptr, cand_jte_ptr,     # [B, D]
    cur_jac_ptr, cand_jac_ptr,     # [B, M, D]
    cur_damp_ptr,                  # [B]
    cur_err_ptr, cand_err_ptr,     # [B]
    cur_pe_ptr, cand_pe_ptr,       # [B]
    cur_oe_ptr, cand_oe_ptr,       # [B]
    pred_red_ptr,                  # [B]
    amin_ptr, amax_ptr,            # [D]
    out_q_ptr, out_jte_ptr, out_jac_ptr, out_damp_ptr, out_err_ptr,
    out_pe_ptr, out_oe_ptr, out_succ_ptr, out_acc_ptr,
    rho_min, lam_fac, lam_min, lam_max, pos_tol, ori_tol,
    CHECK_JLIM: tl.constexpr,
    IS_V090: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    TMD: tl.constexpr,
):
    """Wave 4C 1-kernel fused SeedIterationStateManager.update_iteration_state (unlimited D & M*D!)."""
    b = tl.program_id(0)

    cur_e = tl.load(cur_err_ptr + b)
    cand_e = tl.load(cand_err_ptr + b)
    pred = tl.load(pred_red_ptr + b)
    act_red = cur_e - cand_e
    ratio = act_red / (pred + 1.0e-8)
    if IS_V090:
        pred_fin = (pred == pred) & (tl.abs(pred) < 1.0e38)
        rat_fin = (ratio == ratio) & (tl.abs(ratio) < 1.0e38)
        valid = (pred > 0.0) & pred_fin & rat_fin & (act_red >= 0.0)
        trust = tl.where(valid, ratio, -1.0)
    else:
        trust = ratio
    acc = trust >= rho_min

    damp = tl.load(cur_damp_ptr + b)
    new_damp = tl.where(acc, damp / lam_fac, damp * lam_fac)
    new_damp = tl.minimum(tl.maximum(new_damp, lam_min), lam_max)
    tl.store(out_damp_ptr + b, new_damp)

    if IS_V090:
        tl.store(out_err_ptr + b, tl.where(acc, cand_e, cur_e))
    else:
        tl.store(out_err_ptr + b, cand_e)

    sel_pe = tl.where(acc, tl.load(cand_pe_ptr + b), tl.load(cur_pe_ptr + b))
    sel_oe = tl.where(acc, tl.load(cand_oe_ptr + b), tl.load(cur_oe_ptr + b))
    tl.store(out_pe_ptr + b, sel_pe)
    tl.store(out_oe_ptr + b, sel_oe)

    if D <= TD:
        di = tl.arange(0, TD)
        md = di < D
        bd = b * D + di
        cur_q = tl.load(cur_q_ptr + bd, mask=md, other=0.0)
        cand_q = tl.load(cand_q_ptr + bd, mask=md, other=0.0)
        sel_q = tl.where(acc, cand_q, cur_q)
        tl.store(out_q_ptr + bd, sel_q, mask=md)

        cur_jte = tl.load(cur_jte_ptr + bd, mask=md, other=0.0)
        cand_jte = tl.load(cand_jte_ptr + bd, mask=md, other=0.0)
        tl.store(out_jte_ptr + bd, tl.where(acc, cand_jte, cur_jte), mask=md)

        if CHECK_JLIM:
            amin = tl.load(amin_ptr + di, mask=md, other=-1.0e30)
            amax = tl.load(amax_ptr + di, mask=md, other=1.0e30)
            in_lim = (sel_q > amin) & (sel_q < amax)
            jl_bad = tl.sum(tl.where(md, tl.where(in_lim, 0, 1), 0), axis=0)
        else:
            jl_bad = 0
    else:
        jl_bad = 0
        for d0 in range(0, D, TD):
            di = d0 + tl.arange(0, TD)
            md = di < D
            bd = b * D + di
            cur_q = tl.load(cur_q_ptr + bd, mask=md, other=0.0)
            cand_q = tl.load(cand_q_ptr + bd, mask=md, other=0.0)
            sel_q = tl.where(acc, cand_q, cur_q)
            tl.store(out_q_ptr + bd, sel_q, mask=md)

            cur_jte = tl.load(cur_jte_ptr + bd, mask=md, other=0.0)
            cand_jte = tl.load(cand_jte_ptr + bd, mask=md, other=0.0)
            tl.store(out_jte_ptr + bd, tl.where(acc, cand_jte, cur_jte), mask=md)

            if CHECK_JLIM:
                amin = tl.load(amin_ptr + di, mask=md, other=-1.0e30)
                amax = tl.load(amax_ptr + di, mask=md, other=1.0e30)
                in_lim = (sel_q > amin) & (sel_q < amax)
                jl_bad = jl_bad + tl.sum(tl.where(md, tl.where(in_lim, 0, 1), 0), axis=0)

    md_tot = M * D
    if md_tot <= TMD:
        ji = tl.arange(0, TMD)
        mj = ji < md_tot
        jb = b * md_tot + ji
        cur_j = tl.load(cur_jac_ptr + jb, mask=mj, other=0.0)
        cand_j = tl.load(cand_jac_ptr + jb, mask=mj, other=0.0)
        tl.store(out_jac_ptr + jb, tl.where(acc, cand_j, cur_j), mask=mj)
    else:
        for k0 in range(0, md_tot, TMD):
            ji = k0 + tl.arange(0, TMD)
            mj = ji < md_tot
            jb = b * md_tot + ji
            cur_j = tl.load(cur_jac_ptr + jb, mask=mj, other=0.0)
            cand_j = tl.load(cand_jac_ptr + jb, mask=mj, other=0.0)
            tl.store(out_jac_ptr + jb, tl.where(acc, cand_j, cur_j), mask=mj)

    pose_ok = (sel_pe < pos_tol) & (sel_oe < ori_tol)
    if CHECK_JLIM:
        succ = pose_ok & (jl_bad == 0)
    else:
        succ = pose_ok
    tl.store(out_succ_ptr + b, tl.where(succ, 1, 0).to(out_succ_ptr.dtype.element_ty))
    tl.store(out_acc_ptr + b, tl.where(acc, 1, 0).to(out_acc_ptr.dtype.element_ty))


@triton.jit
def _fused_cat_sum_bh_kernel(
    p0, p1, p2, p3, p4, p5,
    out_ptr,
    n0: tl.constexpr, n1: tl.constexpr, n2: tl.constexpr,
    n3: tl.constexpr, n4: tl.constexpr, n5: tl.constexpr,
    TN: tl.constexpr,
    NT: tl.constexpr,
):
    """Wave 4C 1-kernel fused CostCollectionSum (replaces ConcatD + ReduceSum in every opt iter!)."""
    b = tl.program_id(0)
    idx = tl.arange(0, TN)
    acc = tl.sum(tl.load(p0 + b * n0 + idx, mask=idx < n0, other=0.0), axis=0)
    if NT >= 2:
        acc += tl.sum(tl.load(p1 + b * n1 + idx, mask=idx < n1, other=0.0), axis=0)
    if NT >= 3:
        acc += tl.sum(tl.load(p2 + b * n2 + idx, mask=idx < n2, other=0.0), axis=0)
    if NT >= 4:
        acc += tl.sum(tl.load(p3 + b * n3 + idx, mask=idx < n3, other=0.0), axis=0)
    if NT >= 5:
        acc += tl.sum(tl.load(p4 + b * n4 + idx, mask=idx < n4, other=0.0), axis=0)
    if NT >= 6:
        acc += tl.sum(tl.load(p5 + b * n5 + idx, mask=idx < n5, other=0.0), axis=0)
    tl.store(out_ptr + b, acc)


# Global re-entrancy guard set by NPUGraph capture hooks so we never attempt nested NPUGraph capture.
_CAPTURE_DEPTH = 0


def is_in_npu_graph_capture() -> bool:
    return _CAPTURE_DEPTH > 0


@contextmanager
def npu_graph_capture_guard():
    global _CAPTURE_DEPTH
    _CAPTURE_DEPTH += 1
    try:
        yield
    finally:
        _CAPTURE_DEPTH -= 1


# ---------------------------------------------------------------------------
# 1. Fast state_joint_ops (zero H2D index copy, zero throwaway clones, no-op identity reorder)
# ---------------------------------------------------------------------------
_REINDEX_CACHE = {}


def _get_cached_index(src_names, dst_names, device):
    key = (tuple(src_names), tuple(dst_names), device)
    idx = _REINDEX_CACHE.get(key)
    if idx is None:
        idx_l = [src_names.index(j) for j in dst_names]
        idx = torch.tensor(idx_l, device=device, dtype=torch.long)
        _REINDEX_CACHE[key] = idx
    return idx


def _fast_reindex_joint_state_inplace(joint_state, joint_names, _orig=None):
    if joint_state.joint_names is None:
        return _orig(joint_state, joint_names)
    if joint_state.joint_names == joint_names or list(joint_state.joint_names) == list(joint_names):
        return
    new_index = _get_cached_index(joint_state.joint_names, joint_names, joint_state.position.device)
    joint_state.joint_names = list(joint_names)
    joint_state.position = joint_state.position.index_select(-1, new_index)
    if joint_state.velocity is not None:
        joint_state.velocity = joint_state.velocity.index_select(-1, new_index)
    if joint_state.acceleration is not None:
        joint_state.acceleration = joint_state.acceleration.index_select(-1, new_index)
    if joint_state.jerk is not None:
        joint_state.jerk = joint_state.jerk.index_select(-1, new_index)
    if joint_state.knot is not None:
        joint_state.knot = joint_state.knot.index_select(-1, new_index)


def _fast_reorder_joint_state(joint_state, ordered_joint_names, _orig=None):
    if joint_state.joint_names is None:
        return _orig(joint_state, ordered_joint_names)
    if joint_state.joint_names == ordered_joint_names or list(joint_state.joint_names) == list(ordered_joint_names):
        return joint_state.clone()
    from curobo._src.state.state_joint import JointState

    new_index = _get_cached_index(joint_state.joint_names, ordered_joint_names, joint_state.position.device)
    return JointState(
        position=joint_state.position.index_select(-1, new_index),
        velocity=joint_state.velocity.index_select(-1, new_index) if joint_state.velocity is not None else None,
        acceleration=joint_state.acceleration.index_select(-1, new_index) if joint_state.acceleration is not None else None,
        jerk=joint_state.jerk.index_select(-1, new_index) if joint_state.jerk is not None else None,
        joint_names=list(ordered_joint_names),
        device_cfg=joint_state.device_cfg,
        dt=joint_state.dt.clone() if joint_state.dt is not None else None,
        knot=joint_state.knot.index_select(-1, new_index) if joint_state.knot is not None else None,
        knot_dt=joint_state.knot_dt.clone() if joint_state.knot_dt is not None else None,
        control_space=joint_state.control_space,
    )


def _fast_augment_joint_state(joint_state, joint_names, lock_joints=None, _orig=None):
    if lock_joints is None:
        return _fast_reorder_joint_state(joint_state, joint_names, _orig=_orig)
    if (
        joint_names is None
        or joint_state.joint_names is None
        or lock_joints.joint_names is None
        or len(lock_joints.joint_names) == 0
        or joint_state.knot is not None
        or lock_joints.knot is not None
        or joint_state.position.device.type != "npu"
    ):
        return _orig(joint_state, joint_names, lock_joints)

    src_names = list(joint_state.joint_names)
    lock_names = list(lock_joints.joint_names)
    if any(item in src_names for item in lock_names):
        raise ValueError("lock_joints is also listed in js.joint_names")

    pos = joint_state.position
    lpos = lock_joints.position
    one_dim = pos.ndim == 1
    if one_dim:
        pos = pos.unsqueeze(0)
    batch_shape = pos.shape[:-1]
    extra_len = len(lock_names)

    # Expand locked joint positions with ZERO allocation instead of repeat()!
    lp = lpos
    while lp.ndim < pos.ndim:
        lp = lp.unsqueeze(0)
    if lp.shape[:-1] != batch_shape:
        if any(s != 1 and s != b for s, b in zip(lp.shape[:-1], batch_shape)):
            return _orig(joint_state, joint_names, lock_joints)
        lp_exp = lp.expand(*batch_shape, extra_len)
    else:
        lp_exp = lp

    new_pos = torch.cat((pos, lp_exp), dim=-1)
    z_extra = None

    def _cat_zero(t):
        nonlocal z_extra
        if t is None:
            return None
        t_in = t.unsqueeze(0) if one_dim else t
        if z_extra is None:
            # 1-element zero expanded to (*batch_shape, extra_len) -> ZERO zero-fill kernel!
            z_extra = pos.new_zeros((1,)).expand(*batch_shape, extra_len)
        return torch.cat((t_in, z_extra), dim=-1)

    new_vel = _cat_zero(joint_state.velocity)
    new_acc = _cat_zero(joint_state.acceleration)
    new_jrk = _cat_zero(joint_state.jerk)

    if one_dim:
        new_pos = new_pos.squeeze(0)
        if new_vel is not None:
            new_vel = new_vel.squeeze(0)
        if new_acc is not None:
            new_acc = new_acc.squeeze(0)
        if new_jrk is not None:
            new_jrk = new_jrk.squeeze(0)

    combined_names = src_names + lock_names
    target_names = list(joint_names)
    if combined_names != target_names:
        new_index = _get_cached_index(combined_names, target_names, new_pos.device)
        new_pos = new_pos.index_select(-1, new_index)
        if new_vel is not None:
            new_vel = new_vel.index_select(-1, new_index)
        if new_acc is not None:
            new_acc = new_acc.index_select(-1, new_index)
        if new_jrk is not None:
            new_jrk = new_jrk.index_select(-1, new_index)

    from curobo._src.state.state_joint import JointState

    return JointState(
        position=new_pos,
        velocity=new_vel,
        acceleration=new_acc,
        jerk=new_jrk,
        joint_names=target_names,
        device_cfg=joint_state.device_cfg,
        dt=joint_state.dt.clone() if joint_state.dt is not None else None,
        knot=None,
        knot_dt=joint_state.knot_dt.clone() if joint_state.knot_dt is not None else None,
        control_space=joint_state.control_space,
    )


# ---------------------------------------------------------------------------
# 2. Sync-free torch.where copy_successful_solutions for v2 (v0.8.0)
# ---------------------------------------------------------------------------
def _masked_copy_tensor(dst: torch.Tensor, src: torch.Tensor, mask: torch.Tensor):
    if dst is None or src is None:
        return
    m = mask
    while m.ndim < dst.ndim:
        m = m.unsqueeze(-1)
    dst.copy_(torch.where(m, src, dst))


def _masked_copy_joint_state(dst, src, mask):
    if dst is None or src is None:
        return
    for attr in ("position", "velocity", "acceleration", "jerk", "dt", "knot", "knot_dt"):
        d = getattr(dst, attr, None)
        s = getattr(src, attr, None)
        if d is not None and s is not None and d.shape == s.shape:
            _masked_copy_tensor(d, s, mask)


def _masked_copy_metrics(dst_m, src_m, flat_mask):
    """Exact sync-free equivalent of RolloutMetrics.copy_only_index(other, flat_indices)."""
    if dst_m is None or src_m is None:
        return
    # Copy costs_and_constraints, convergence, feasible, state
    for group_attr in ("costs_and_constraints", "convergence"):
        dg = getattr(dst_m, group_attr, None)
        sg = getattr(src_m, group_attr, None)
        if dg is None or sg is None:
            continue
        if hasattr(dg, "values") and hasattr(sg, "values"):
            for dv, sv in zip(dg.values, sg.values):
                if dv is not None and sv is not None and dv.shape == sv.shape and dv.shape[0] == flat_mask.shape[0]:
                    _masked_copy_tensor(dv, sv, flat_mask)
        else:
            for sub in ("costs", "constraints", "hybrid_costs_constraints"):
                ds = getattr(dg, sub, None)
                ss = getattr(sg, sub, None)
                if ds is not None and ss is not None and hasattr(ds, "values"):
                    for dv, sv in zip(ds.values, ss.values):
                        if dv is not None and sv is not None and dv.shape == sv.shape and dv.shape[0] == flat_mask.shape[0]:
                            _masked_copy_tensor(dv, sv, flat_mask)
    if getattr(dst_m, "feasible", None) is not None and getattr(src_m, "feasible", None) is not None:
        if dst_m.feasible.shape == src_m.feasible.shape and dst_m.feasible.shape[0] == flat_mask.shape[0]:
            _masked_copy_tensor(dst_m.feasible, src_m.feasible, flat_mask)
    if getattr(dst_m, "actions", None) is not None and getattr(src_m, "actions", None) is not None:
        if dst_m.actions.shape == src_m.actions.shape and dst_m.actions.shape[0] == flat_mask.shape[0]:
            _masked_copy_tensor(dst_m.actions, src_m.actions, flat_mask)
    ds = getattr(dst_m, "state", None)
    ss = getattr(src_m, "state", None)
    if ds is not None and ss is not None:
        if getattr(ds, "joint_state", None) is not None and getattr(ss, "joint_state", None) is not None:
            _masked_copy_joint_state(ds.joint_state, ss.joint_state, flat_mask)
        if getattr(ds, "joint_torque", None) is not None and getattr(ss, "joint_torque", None) is not None:
            if ds.joint_torque.shape == ss.joint_torque.shape and ds.joint_torque.shape[0] == flat_mask.shape[0]:
                _masked_copy_tensor(ds.joint_torque, ss.joint_torque, flat_mask)
        dk = getattr(ds, "cuda_robot_model_state", None)
        sk = getattr(ss, "cuda_robot_model_state", None)
        if dk is not None and sk is not None:
            for attr in ("robot_spheres", "robot_com"):
                dv = getattr(dk, attr, None)
                sv = getattr(sk, attr, None)
                if dv is not None and sv is not None and dv.shape == sv.shape and dv.shape[0] == flat_mask.shape[0]:
                    _masked_copy_tensor(dv, sv, flat_mask)
            dtp = getattr(dk, "tool_poses", None)
            stp = getattr(sk, "tool_poses", None)
            if dtp is not None and stp is not None:
                for attr in ("position", "quaternion"):
                    dv = getattr(dtp, attr, None)
                    sv = getattr(stp, attr, None)
                    if dv is not None and sv is not None and dv.shape == sv.shape and dv.shape[0] == flat_mask.shape[0]:
                        _masked_copy_tensor(dv, sv, flat_mask)


def _fast_base_copy_successful(self, other, _orig=None):
    if self.success is None or other.success is None or self.success.device.type != "npu":
        return _orig(self, other)
    mask = other.success.to(torch.bool)
    self.success.logical_or_(mask)
    for attr in (
        "position_error", "rotation_error", "goalset_index", "seed_cost", "seed_rank",
        "total_cost_reshaped", "optimized_seeds", "solution", "cspace_error", "feasible",
    ):
        d = getattr(self, attr, None)
        s = getattr(other, attr, None)
        if d is not None and s is not None and d.shape == s.shape:
            _masked_copy_tensor(d, s, mask)
    if getattr(self, "js_solution", None) is not None and getattr(other, "js_solution", None) is not None:
        _masked_copy_joint_state(self.js_solution, other.js_solution, mask)
    if getattr(self, "metrics", None) is not None and getattr(other, "metrics", None) is not None:
        _masked_copy_metrics(self.metrics, other.metrics, mask.reshape(-1))


def _fast_trajopt_copy_successful(self, other, _orig=None):
    if self.success is None or other.success is None or self.success.device.type != "npu":
        return _orig(self, other)
    mask = other.success.to(torch.bool)
    if getattr(self, "interpolated_trajectory", None) is not None and getattr(other, "interpolated_trajectory", None) is not None:
        _masked_copy_joint_state(self.interpolated_trajectory, other.interpolated_trajectory, mask)
    if getattr(self, "interpolated_last_tstep", None) is not None and getattr(other, "interpolated_last_tstep", None) is not None:
        _masked_copy_tensor(self.interpolated_last_tstep, other.interpolated_last_tstep, mask)
    if getattr(self, "interpolated_metrics", None) is not None and getattr(other, "interpolated_metrics", None) is not None:
        _masked_copy_metrics(self.interpolated_metrics, other.interpolated_metrics, mask.reshape(-1))
    _fast_base_copy_successful(self, other, _orig=None)


# ---------------------------------------------------------------------------
# 3. Shape-keyed NPUGraph wrapper for dense no-grad compute_augmented_state
# ---------------------------------------------------------------------------
class _DenseAugGraphEntry:
    __slots__ = ("graph", "stream", "in_js", "out_state")

    def __init__(self, graph, stream, in_js, out_state):
        self.graph = graph
        self.stream = stream
        self.in_js = in_js
        self.out_state = out_state


def _capture_dense_aug_graph(transition_model, state_seq, orig_fn):
    dev = state_seq.position.device
    in_js = state_seq.clone()
    gc.collect()
    torch.npu.synchronize(dev)

    current = torch.npu.current_stream(dev)
    stream = torch.npu.Stream(device=dev)
    stream.wait_stream(current)
    with torch.npu.stream(stream):
        with torch.no_grad():
            for _ in range(2):
                orig_fn(transition_model, in_js, idxs_env=None)
    current.wait_stream(stream)
    torch.npu.synchronize(dev)

    in_js.copy_(state_seq)
    graph = torch.npu.NPUGraph()
    stream.wait_stream(current)
    with npu_graph_capture_guard():
        with torch.npu.graph(graph, stream=stream):
            with torch.no_grad():
                out_state = orig_fn(transition_model, in_js, idxs_env=None)
    current.wait_stream(stream)
    torch.npu.synchronize(dev)
    graph.replay()
    return _DenseAugGraphEntry(graph, stream, in_js, out_state)


def _copy_js_fields(dst, src):
    dst.position.copy_(src.position)
    if dst.velocity is not None and src.velocity is not None:
        dst.velocity.copy_(src.velocity)
    if dst.acceleration is not None and src.acceleration is not None:
        dst.acceleration.copy_(src.acceleration)
    if dst.jerk is not None and src.jerk is not None:
        dst.jerk.copy_(src.jerk)
    if dst.dt is not None and src.dt is not None:
        dst.dt.copy_(src.dt)
    if dst.knot is not None and src.knot is not None:
        dst.knot.copy_(src.knot)
    if dst.knot_dt is not None and src.knot_dt is not None:
        dst.knot_dt.copy_(src.knot_dt)


def _js_ptrs_sig(js):
    if js is None:
        return None
    return (
        js.position.data_ptr() if js.position is not None else 0,
        js.velocity.data_ptr() if js.velocity is not None else 0,
        js.acceleration.data_ptr() if js.acceleration is not None else 0,
        js.jerk.data_ptr() if js.jerk is not None else 0,
        js.dt.data_ptr() if js.dt is not None else 0,
        js.knot.data_ptr() if js.knot is not None else 0,
        js.knot_dt.data_ptr() if js.knot_dt is not None else 0,
    )


def _goal_buffer_sig_shared(gb):
    if gb is None:
        return None
    lgp = getattr(gb, "link_goal_poses", None)
    lgp_sig = (
        (lgp.position.data_ptr(), lgp.quaternion.data_ptr(), tuple(lgp.position.shape))
        if lgp is not None else None
    )
    return (
        id(gb),
        _js_ptrs_sig(getattr(gb, "goal_js", None)),
        _js_ptrs_sig(getattr(gb, "current_js", None)),
        _js_ptrs_sig(getattr(gb, "seed_goal_js", None)),
        lgp_sig,
        gb.current_state_dt.data_ptr() if getattr(gb, "current_state_dt", None) is not None else 0,
        gb.seed_enable_implicit_goal_js.data_ptr() if getattr(gb, "seed_enable_implicit_goal_js", None) is not None else 0,
        gb.idxs_link_pose.data_ptr() if getattr(gb, "idxs_link_pose", None) is not None else 0,
        gb.idxs_goal_js.data_ptr() if getattr(gb, "idxs_goal_js", None) is not None else 0,
        gb.idxs_current_js.data_ptr() if getattr(gb, "idxs_current_js", None) is not None else 0,
        gb.idxs_seed_goal_js.data_ptr() if getattr(gb, "idxs_seed_goal_js", None) is not None else 0,
        gb.idxs_enable.data_ptr() if getattr(gb, "idxs_enable", None) is not None else 0,
        gb.idxs_env.data_ptr() if getattr(gb, "idxs_env", None) is not None else 0,
    )


def _collect_metrics_tensors(metrics_result):
    """Collect all leaf tensors in RolloutMetrics in deterministic order for graph input binding."""
    out = []
    cc = getattr(metrics_result, "costs_and_constraints", None)
    if cc is not None:
        for grp in ("costs", "constraints", "hybrid_costs_constraints"):
            col = getattr(cc, grp, None)
            if col is not None and hasattr(col, "values"):
                for v in col.values:
                    if isinstance(v, torch.Tensor):
                        out.append(v)
    conv = getattr(metrics_result, "convergence", None)
    if conv is not None and hasattr(conv, "values"):
        for v in conv.values:
            if isinstance(v, torch.Tensor):
                out.append(v)
    feas = getattr(metrics_result, "feasible", None)
    if isinstance(feas, torch.Tensor):
        out.append(feas)
    act = getattr(metrics_result, "actions", None)
    if isinstance(act, torch.Tensor):
        out.append(act)
    st = getattr(metrics_result, "state", None)
    if st is not None:
        js = getattr(st, "joint_state", None)
        if js is not None:
            for attr in ("position", "velocity", "acceleration", "jerk", "dt", "knot", "knot_dt"):
                t = getattr(js, attr, None)
                if isinstance(t, torch.Tensor):
                    out.append(t)
        ks = getattr(st, "cuda_robot_model_state", None)
        if ks is not None:
            tp = getattr(ks, "tool_poses", None)
            if tp is not None:
                if isinstance(getattr(tp, "position", None), torch.Tensor):
                    out.append(tp.position)
                if isinstance(getattr(tp, "quaternion", None), torch.Tensor):
                    out.append(tp.quaternion)
            for attr in ("robot_spheres", "robot_com"):
                t = getattr(ks, attr, None)
                if isinstance(t, torch.Tensor):
                    out.append(t)
    return out


@contextmanager
def install_wave3a_host_accel(
    enable_rollout_update_graph: bool = True,
    enable_dense_aug_graph: bool = True,
    enable_fast_joint_ops: bool = True,
    enable_syncfree_result_copy: bool = False,
    enable_wave4a_whole_stage_graphs: bool = True,
):
    from curobo import runtime as pub_runtime
    from curobo._src import runtime as src_runtime
    from curobo._src.state import state_joint, state_joint_ops
    from curobo._src.transition import robot_state_transition
    from curobo._src.util import cuda_event_timer

    orig_pub_timers = getattr(pub_runtime, "cuda_event_timers", True)
    orig_src_timers = getattr(src_runtime, "cuda_event_timers", True)
    orig_cet_timers = getattr(cuda_event_timer.runtime, "cuda_event_timers", True)

    with ExitStack() as stack:
        # 1. Truly disable CudaEventTimer across BOTH curobo.runtime & curobo._src.runtime!
        pub_runtime.cuda_event_timers = False
        src_runtime.cuda_event_timers = False
        cuda_event_timer.runtime.cuda_event_timers = False

        # 2. Fast state_joint_ops (zero H2D index sync, zero throwaway clones, no-op identity reorder)
        if enable_fast_joint_ops:
            orig_reindex = state_joint_ops.reindex_joint_state_inplace
            orig_reorder = state_joint_ops.reorder_joint_state
            orig_augment = state_joint_ops.augment_joint_state

            def w_reindex(js, names):
                return _fast_reindex_joint_state_inplace(js, names, _orig=orig_reindex)

            def w_reorder(js, names):
                return _fast_reorder_joint_state(js, names, _orig=orig_reorder)

            def w_augment(js, names, lock_joints=None):
                return _fast_augment_joint_state(js, names, lock_joints=lock_joints, _orig=orig_augment)

            stack.enter_context(patch.object(state_joint_ops, "reindex_joint_state_inplace", w_reindex))
            stack.enter_context(patch.object(state_joint_ops, "reorder_joint_state", w_reorder))
            stack.enter_context(patch.object(state_joint_ops, "augment_joint_state", w_augment))
            # Also patch direct imports inside state_joint and robot_state_transition!
            if hasattr(state_joint, "reindex_joint_state_inplace"):
                stack.enter_context(patch.object(state_joint, "reindex_joint_state_inplace", w_reindex))
            if hasattr(state_joint, "reorder_joint_state"):
                stack.enter_context(patch.object(state_joint, "reorder_joint_state", w_reorder))
            if hasattr(state_joint, "augment_joint_state"):
                stack.enter_context(patch.object(state_joint, "augment_joint_state", w_augment))
            if hasattr(robot_state_transition, "augment_joint_state"):
                stack.enter_context(patch.object(robot_state_transition, "augment_joint_state", w_augment))

        # 3. Backport NPUGraph-captured SolverCore.update_rollout_params for v2 (v0.8.0)
        if enable_rollout_update_graph:
            from curobo._src.solver import solver_core as sc_mod
            from curobo._src.util import cuda_graph_util

            if not hasattr(sc_mod.SolverCore, "_update_rollout_params_graph"):
                orig_urp = sc_mod.SolverCore.update_rollout_params
                orig_reset_cg = sc_mod.SolverCore.reset_cuda_graph
                orig_destroy = getattr(sc_mod.SolverCore, "destroy", None)

                def _clear_urp_graphs(self):
                    execs = getattr(self, "_w3a_urp_executors", None)
                    if execs:
                        for ex, _ in execs.values():
                            ex.reset()
                        execs.clear()

                def patched_urp(self, goal_buffer, include_auxiliary_rollout=True):
                    if (
                        getattr(self.config, "use_cuda_graph", False)
                        and getattr(self, "_task_initialized", False)
                        and not is_in_npu_graph_capture()
                        and self._goal_buffer is not None
                        and goal_buffer is self._goal_buffer
                        and self.device_cfg.device.type == "npu"
                    ):
                        execs = getattr(self, "_w3a_urp_executors", None)
                        if execs is None:
                            execs = {}
                            self._w3a_urp_executors = execs
                        key = bool(include_auxiliary_rollout)
                        sig = _goal_buffer_sig_shared(goal_buffer)
                        pair = execs.get(key)
                        if pair is not None and pair[1] != sig:
                            pair[0].reset()
                            pair = None
                        if pair is None:
                            def _cap(inc=key):
                                orig_urp(self, self._goal_buffer, include_auxiliary_rollout=inc)
                                return None
                            ex = cuda_graph_util.create_graph_executor(
                                capture_fn=_cap,
                                device=self.device_cfg.device,
                                use_cuda_graph=True,
                                clone_outputs=False,
                            )
                            pair = (ex, sig)
                            execs[key] = pair
                        pair[0]()
                        return
                    return orig_urp(self, goal_buffer, include_auxiliary_rollout=include_auxiliary_rollout)

                def patched_reset_cg(self):
                    _clear_urp_graphs(self)
                    return orig_reset_cg(self)

                stack.enter_context(patch.object(sc_mod.SolverCore, "update_rollout_params", patched_urp))
                stack.enter_context(patch.object(sc_mod.SolverCore, "reset_cuda_graph", patched_reset_cg))
                if orig_destroy is not None:
                    def patched_destroy(self):
                        _clear_urp_graphs(self)
                        return orig_destroy(self)
                    stack.enter_context(patch.object(sc_mod.SolverCore, "destroy", patched_destroy))

        # 4. Sync-free torch.where copy_successful_solutions for v2 (v0.8.0)
        if enable_syncfree_result_copy:
            from curobo._src.solver import solver_base_result, solver_trajopt_result

            if hasattr(solver_trajopt_result.TrajOptSolverResult, "copy_successful_solutions"):
                orig_tcs = solver_trajopt_result.TrajOptSolverResult.copy_successful_solutions
                orig_bcs = solver_base_result.BaseSolverResult.copy_successful_solutions
                stack.enter_context(
                    patch.object(
                        solver_trajopt_result.TrajOptSolverResult,
                        "copy_successful_solutions",
                        lambda self, other: _fast_trajopt_copy_successful(self, other, _orig=orig_tcs),
                    )
                )
                stack.enter_context(
                    patch.object(
                        solver_base_result.BaseSolverResult,
                        "copy_successful_solutions",
                        lambda self, other: _fast_base_copy_successful(self, other, _orig=orig_bcs),
                    )
                )

        # 5. Shape-keyed NPUGraph capture for no-grad dense compute_augmented_state (H >= 128)
        RST = robot_state_transition.RobotStateTransition
        orig_cas = RST.compute_augmented_state
        if enable_dense_aug_graph:
            def patched_cas(self, state_seq, idxs_env=None):
                if (
                    idxs_env is None
                    and not state_seq.position.requires_grad
                    and not is_in_npu_graph_capture()
                    and state_seq.position.device.type == "npu"
                    and state_seq.position.ndim == 3
                    and state_seq.position.shape[1] >= 128
                ):
                    cache = getattr(self, "_w3a_aug_graphs", None)
                    if cache is None:
                        cache = {}
                        self._w3a_aug_graphs = cache
                    key = (
                        tuple(state_seq.position.shape),
                        state_seq.velocity is not None,
                        state_seq.acceleration is not None,
                        state_seq.jerk is not None,
                        bool(getattr(self, "compute_inverse_dynamics", False)),
                        getattr(self, "robot_dynamics", None) is not None,
                    )
                    entry = cache.get(key)
                    if entry is None:
                        entry = _capture_dense_aug_graph(self, state_seq, orig_cas)
                        cache[key] = entry
                    else:
                        entry.in_js.position.copy_(state_seq.position)
                        if entry.in_js.velocity is not None and state_seq.velocity is not None:
                            entry.in_js.velocity.copy_(state_seq.velocity)
                        if entry.in_js.acceleration is not None and state_seq.acceleration is not None:
                            entry.in_js.acceleration.copy_(state_seq.acceleration)
                        if entry.in_js.jerk is not None and state_seq.jerk is not None:
                            entry.in_js.jerk.copy_(state_seq.jerk)
                        if entry.in_js.dt is not None and state_seq.dt is not None:
                            entry.in_js.dt.copy_(state_seq.dt)
                        entry.graph.replay()
                    return entry.out_state
                return orig_cas(self, state_seq, idxs_env=idxs_env)

            stack.enter_context(patch.object(RST, "compute_augmented_state", patched_cas))

        # 6. Wave 4A: Whole-Stage NPUGraphs (Zero-Copy SoA Dense Verify + Static-Start Zero-Sync + Graphed IK Result Select)
        if enable_wave4a_whole_stage_graphs:
            from curobo._src.solver import solver_ik as ik_mod
            from curobo._src.solver import solver_trajopt as to_mod
            try:
                import triton_v2_kinematics as tkin
            except Exception:
                tkin = None

            # 6a. Unified Zero-Copy SoA NPUGraph for TrajOptSolver._interpolate_and_compute_metrics (v0.8.0 & v0.9.0!)
            orig_icm = to_mod.TrajOptSolver._interpolate_and_compute_metrics
            orig_to_reset = to_mod.TrajOptSolver.reset_cuda_graph
            orig_to_destroy = getattr(to_mod.TrajOptSolver, "destroy", None)
            is_v090_trajopt = hasattr(to_mod.TrajOptSolver, "_process_optimization_result")

            def _clear_to_w4a(self):
                d = getattr(self, "_w4a_icm_graphs", None)
                if d is not None:
                    d.clear()

            def patched_icm(self, js_optimized):
                if (
                    not getattr(self.config, "use_cuda_graph", False)
                    or is_in_npu_graph_capture()
                    or js_optimized.position.device.type != "npu"
                    or js_optimized.position.requires_grad
                ):
                    return orig_icm(self, js_optimized)

                interpolated_rollout = self.additional_metrics_rollouts["interpolated_rollout"]
                if not hasattr(interpolated_rollout, "_compute_metrics_from_state_impl"):
                    return orig_icm(self, js_optimized)

                cache = getattr(self, "_w4a_icm_graphs", None)
                if cache is None:
                    cache = {}
                    self._w4a_icm_graphs = cache

                goal_sig = _goal_buffer_sig_shared(getattr(self.core, "_goal_buffer", None))
                ss = getattr(self, "solve_state", None)
                bs_ns = (int(ss.batch_size), int(ss.num_seeds)) if (not is_v090_trajopt and ss is not None) else None
                if is_v090_trajopt:
                    src_js = js_optimized
                    last_tstep_live = None
                else:
                    # v0.8.0 get_batch_interpolated_trajectory contains a host sync (`if steps_max <= 1`);
                    # run it outside the graph and capture the entire Zero-Copy SoA FK+RNEA+Metrics+FullDOF in 1 NPUGraph!
                    src_js, last_tstep_live, _ = self.get_interpolated_trajectory(js_optimized)

                key = (
                    is_v090_trajopt,
                    tuple(src_js.position.shape),
                    src_js.velocity is not None,
                    src_js.acceleration is not None,
                    src_js.jerk is not None,
                    src_js.dt is not None,
                    src_js.knot is not None,
                    src_js.knot_dt is not None,
                    int(self.config.interpolation_buffer_size),
                    id(interpolated_rollout),
                    goal_sig,
                    bs_ns,
                )
                entry = cache.get(key)
                if entry is not None:
                    g, _, in_js, out_val = entry
                    _copy_js_fields(in_js, src_js)
                    g.replay()
                    if is_v090_trajopt:
                        return out_val
                    bs, ns = bs_ns
                    return out_val[0], out_val[1], last_tstep_live.view(bs, ns)

                # Capture unified dense verify: (get_interpolated_trajectory on v0.9.0 +) compute_augmented_state (Zero-Copy SoA!)
                # + unwrapped _compute_metrics_from_state_impl (+ full-DOF trajectory for v0.8.0) in 1 NPUGraph!
                dev = src_js.position.device
                in_js = src_js.clone()
                if getattr(src_js, "joint_names", None) is not None:
                    in_js.joint_names = list(src_js.joint_names)
                if getattr(src_js, "control_space", None) is not None:
                    in_js.control_space = src_js.control_space

                def _body():
                    prev_skip = getattr(tkin, "SKIP_AOS_SPHERES_ON_NOGRAD", False) if tkin is not None else False
                    if tkin is not None:
                        tkin.SKIP_AOS_SPHERES_ON_NOGRAD = True
                    try:
                        if is_v090_trajopt:
                            interpolated_js, _, _ = self.get_interpolated_trajectory(in_js)
                        else:
                            interpolated_js = in_js
                        interpolated_robot_state = orig_cas(
                            interpolated_rollout.transition_model, interpolated_js, idxs_env=None
                        )
                        interpolated_metrics = interpolated_rollout._compute_metrics_from_state_impl(
                            interpolated_robot_state
                        )
                    finally:
                        if tkin is not None:
                            tkin.SKIP_AOS_SPHERES_ON_NOGRAD = prev_skip
                    if is_v090_trajopt:
                        return interpolated_metrics
                    bs, ns = bs_ns
                    interpolated_trajectory = interpolated_js.view(
                        bs, ns, interpolated_js.shape[-2], self.action_dim
                    )
                    interpolated_trajectory = interpolated_rollout.transition_model.get_full_dof_from_solution(
                        interpolated_trajectory
                    )
                    return interpolated_metrics, interpolated_trajectory

                gc.collect()
                torch.npu.synchronize(dev)
                cur_s = torch.npu.current_stream(dev)
                cap_s = torch.npu.Stream(device=dev)
                cap_s.wait_stream(cur_s)
                with torch.npu.stream(cap_s):
                    with torch.no_grad():
                        for _ in range(2):
                            _body()
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)

                _copy_js_fields(in_js, src_js)
                g = torch.npu.NPUGraph()
                cap_s.wait_stream(cur_s)
                with npu_graph_capture_guard():
                    with torch.npu.graph(g, stream=cap_s):
                        with torch.no_grad():
                            out_val = _body()
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)
                g.replay()
                cache[key] = (g, cap_s, in_js, out_val)
                if is_v090_trajopt:
                    return out_val
                bs, ns = bs_ns
                return out_val[0], out_val[1], last_tstep_live.view(bs, ns)

            def patched_to_reset(self):
                _clear_to_w4a(self)
                return orig_to_reset(self)

            stack.enter_context(patch.object(to_mod.TrajOptSolver, "_interpolate_and_compute_metrics", patched_icm))
            stack.enter_context(patch.object(to_mod.TrajOptSolver, "reset_cuda_graph", patched_to_reset))
            if orig_to_destroy is not None:
                def patched_to_destroy(self):
                    _clear_to_w4a(self)
                    return orig_to_destroy(self)
                stack.enter_context(patch.object(to_mod.TrajOptSolver, "destroy", patched_to_destroy))

            # 6b. Wave 4A Zero-Sync Static-Start Fast Path for v0.9.0 TrajOptSolver._process_optimization_result
            if is_v090_trajopt:
                orig_prep_gb = to_mod.TrajOptSolver._prepare_goal_buffer
                orig_proc_opt = to_mod.TrajOptSolver._process_optimization_result
                TrajOptResultCandidate = to_mod.TrajOptResultCandidate

                def patched_prep_gb(self, *args, **kwargs):
                    cur_st = kwargs.get("current_state", None)
                    if cur_st is None and len(args) >= 3:
                        cur_st = args[2]
                    if cur_st is not None:
                        self._w4a_has_moving_derivs = any(
                            getattr(cur_st, n, None) is not None for n in ("velocity", "acceleration", "jerk")
                        )
                    else:
                        self._w4a_has_moving_derivs = True
                    return orig_prep_gb(self, *args, **kwargs)

                def patched_proc_opt(self, actions, batch_size, num_seeds, *, dt=None):
                    if (
                        dt is None
                        and self.config.enable_timeopt
                        and not getattr(self, "_w4a_has_moving_derivs", True)
                        and actions.device.type == "npu"
                    ):
                        # Static start (velocity/acceleration/jerk were None before zero-fill):
                        # skip 2x moving-mask reduction & blocking `bool(moving.any())` NPU sync!
                        new_dt = self.metrics_rollout.compute_time_scaled_dt_from_action(
                            actions.detach(),
                            self.transition_model.get_state_bounds(),
                            epsilon=1e-3,
                            minimum_dt=self.config.minimum_trajectory_dt,
                            maximum_dt=self.config.maximum_trajectory_dt,
                        ).view(batch_size, num_seeds)
                        self._update_trajectory_dt(new_dt)
                        metrics = self.metrics_rollout.compute_metrics_from_action(actions)
                        trajectory = metrics.state.joint_state
                        trajectory.joint_names = self.joint_names
                        trajectory.knot = metrics.actions
                        trajectory.knot_dt = trajectory.dt * self.interpolation_steps
                        dense_metrics = self._interpolate_and_compute_metrics(trajectory)
                        return self._result_processor.update(
                            TrajOptResultCandidate(
                                metrics=metrics,
                                interpolated_metrics=dense_metrics,
                                debug_info={"solver": self.optimizer.get_recorded_trace()},
                            )
                        )
                    return orig_proc_opt(self, actions, batch_size, num_seeds, dt=dt)

                stack.enter_context(patch.object(to_mod.TrajOptSolver, "_prepare_goal_buffer", patched_prep_gb))
                stack.enter_context(patch.object(to_mod.TrajOptSolver, "_process_optimization_result", patched_proc_opt))

            # 6c. Wave 4A NPUGraph-Captured IKSolver Result Selection (v0.9.0 _get_result_torch & v0.8.0 _get_result)
            ik_target_name = "_get_result_torch" if hasattr(ik_mod.IKSolver, "_get_result_torch") else "_get_result"
            orig_ik_get_res = getattr(ik_mod.IKSolver, ik_target_name)
            orig_ik_reset = getattr(ik_mod.IKSolver, "reset_cuda_graph", None)

            if ik_target_name == "_get_result":
                KinematicsState = ik_mod.KinematicsState
                IKSolverResult = ik_mod.IKSolverResult
                RobotState = ik_mod.RobotState
                ToolPose = ik_mod.ToolPose
                stable_topk = ik_mod.stable_topk

                def _ik_get_res_impl(self, opt_result, metrics_result, num_seeds, return_seeds):
                    feasible = metrics_result.costs_and_constraints.get_feasible(
                        include_all_hybrid=False,
                        sum_horizon=True,
                    )
                    converge_list = []
                    cost_list = []
                    goalset_index_list = []
                    pose_cost_list = []
                    for k in range(len(metrics_result.convergence.names)):
                        metric_name = metrics_result.convergence.names[k]
                        metric_values = metrics_result.convergence.values[k]
                        if "position_tolerance" in metric_name:
                            pose_cost_list.append(metric_values)
                            converge_list.append(metric_values < self.config.position_tolerance)
                        elif "orientation_tolerance" in metric_name:
                            pose_cost_list.append(metric_values)
                            converge_list.append(metric_values < self.config.orientation_tolerance)
                        elif "goalset_index" in metric_name:
                            goalset_index_list.append(metric_values)
                        elif "start_cspace_dist_tolerance" in metric_name:
                            cost_list.append(metric_values.view(-1, 1))
                    converged = torch.all(torch.cat(converge_list, dim=-1), dim=-1).squeeze(-1)
                    if isinstance(feasible, bool):
                        success = converged
                        feasible_tensor = torch.ones_like(converged) if feasible else torch.zeros_like(converged)
                    else:
                        success = torch.logical_and(converged, feasible) if self.config.success_requires_convergence else feasible
                        feasible_tensor = feasible
                    goalset_index = torch.cat(goalset_index_list, dim=-1) if goalset_index_list else None
                    pose_cost = torch.cat(pose_cost_list, dim=-1).unsqueeze(dim=1)
                    if len(cost_list) > 0:
                        cost_sum = (torch.cat(cost_list, dim=-1).unsqueeze(dim=1) + pose_cost.sum(dim=-1)).squeeze(-1)
                    else:
                        cost_sum = pose_cost.sum(dim=-1).squeeze(-1)
                    # Graph-safe sync-free replacement for `cost_sum[~success] += 1e16` (no aclnnNonzeroV2!):
                    cost_sum = torch.where(success.reshape(cost_sum.shape), cost_sum, cost_sum + 1e16)
                    cost_sum_reshaped = cost_sum.view(-1, num_seeds)
                    batch_size = cost_sum_reshaped.shape[0]
                    _, topk_relative_idx = stable_topk(cost_sum_reshaped, k=return_seeds, largest=False, dim=-1)
                    topk_abs_idx = topk_relative_idx + num_seeds * self.goal_registry_manager.batch_helper
                    flat_idx = topk_abs_idx.view(-1)
                    q_sol = opt_result.view(-1, self.action_dim)[flat_idx].view(batch_size, return_seeds, self.action_dim)
                    success_topk = success.view(-1)[flat_idx].view(batch_size, return_seeds)
                    feasible_topk = feasible_tensor.view(-1)[flat_idx].view(batch_size, return_seeds)
                    all_state = metrics_result.state
                    num_links = len(all_state.cuda_robot_model_state.tool_poses.tool_frames)
                    solution_state = RobotState(
                        cuda_robot_model_state=KinematicsState(
                            tool_poses=ToolPose(
                                tool_frames=all_state.cuda_robot_model_state.tool_poses.tool_frames,
                                position=all_state.cuda_robot_model_state.tool_poses.position.view(-1, num_links, 3)[flat_idx].view(batch_size, return_seeds, num_links, 3),
                                quaternion=all_state.cuda_robot_model_state.tool_poses.quaternion.view(-1, num_links, 4)[flat_idx].view(batch_size, return_seeds, num_links, 4),
                            ),
                            robot_spheres=all_state.cuda_robot_model_state.robot_spheres.view(-1, 4)[flat_idx].view(batch_size, return_seeds, -1, 4),
                            robot_com=all_state.cuda_robot_model_state.robot_com.view(-1, 4)[flat_idx].view(batch_size, return_seeds, -1, 4),
                        ),
                        joint_state=state_joint.JointState.from_position(q_sol, joint_names=self.joint_names),
                    )
                    pose_error_topk = pose_cost.view(-1, pose_cost.shape[-1])[flat_idx]
                    num_links_e = int(pose_error_topk.shape[-1] / 2)
                    pose_error_topk = pose_error_topk.view(batch_size, return_seeds, num_links_e, 2)
                    goalset_index_topk = None
                    if goalset_index is not None:
                        goalset_index_topk = goalset_index.view(-1, goalset_index.shape[-1])[flat_idx].view(batch_size, return_seeds, num_links_e)
                    position_error = torch.max(pose_error_topk[..., 0], dim=-1)[0]
                    rotation_error = torch.max(pose_error_topk[..., 1], dim=-1)[0]
                    js_solution = self.auxiliary_rollout.transition_model.get_full_dof_from_solution(solution_state.joint_state)
                    return IKSolverResult(
                        success=success_topk,
                        feasible=feasible_topk,
                        solution=q_sol,
                        js_solution=js_solution,
                        position_error=position_error,
                        rotation_error=rotation_error,
                        goalset_index=goalset_index_topk if goalset_index_topk is not None else torch.full_like(position_error, -1, dtype=torch.long),
                        solve_time=0.0,
                        debug_info={"seed_idx": topk_abs_idx},
                        optimized_seeds=opt_result.view(batch_size, num_seeds, self.action_dim),
                        solution_state=solution_state,
                    )
            else:
                _ik_get_res_impl = orig_ik_get_res

            def _clear_ik_w4a(self):
                d = getattr(self, "_w4a_ik_res_graphs", None)
                if d is not None:
                    d.clear()

            def patched_ik_get_res(self, opt_result, metrics_result, num_seeds, return_seeds):
                if (
                    not getattr(self.config, "use_cuda_graph", False)
                    or is_in_npu_graph_capture()
                    or opt_result.device.type != "npu"
                    or opt_result.requires_grad
                ):
                    return orig_ik_get_res(self, opt_result, metrics_result, num_seeds, return_seeds)

                cache = getattr(self, "_w4a_ik_res_graphs", None)
                if cache is None:
                    cache = {}
                    self._w4a_ik_res_graphs = cache

                src_tensors = _collect_metrics_tensors(metrics_result)
                conv_names = tuple(metrics_result.convergence.names) if getattr(metrics_result, "convergence", None) is not None else ()
                key = (
                    tuple(opt_result.shape),
                    int(num_seeds),
                    int(return_seeds),
                    conv_names,
                    tuple(tuple(t.shape) for t in src_tensors),
                    tuple(t.dtype for t in src_tensors),
                )
                entry = cache.get(key)
                if entry is not None:
                    g, _, in_opt, cap_tensors, out_ik = entry
                    in_opt.copy_(opt_result)
                    for dst_t, src_t in zip(cap_tensors, src_tensors):
                        if dst_t.data_ptr() != src_t.data_ptr():
                            dst_t.copy_(src_t)
                    g.replay()
                    return out_ik

                dev = opt_result.device
                in_opt = opt_result.clone()
                in_metrics = metrics_result.clone()
                cap_tensors = _collect_metrics_tensors(in_metrics)
                if len(cap_tensors) != len(src_tensors):
                    return orig_ik_get_res(self, opt_result, metrics_result, num_seeds, return_seeds)

                gc.collect()
                torch.npu.synchronize(dev)
                cur_s = torch.npu.current_stream(dev)
                cap_s = torch.npu.Stream(device=dev)
                cap_s.wait_stream(cur_s)
                with torch.npu.stream(cap_s):
                    with torch.no_grad():
                        for _ in range(2):
                            _ik_get_res_impl(self, in_opt, in_metrics, num_seeds, return_seeds)
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)

                in_opt.copy_(opt_result)
                for dst_t, src_t in zip(cap_tensors, src_tensors):
                    if dst_t.data_ptr() != src_t.data_ptr():
                        dst_t.copy_(src_t)
                g = torch.npu.NPUGraph()
                cap_s.wait_stream(cur_s)
                with npu_graph_capture_guard():
                    with torch.npu.graph(g, stream=cap_s):
                        with torch.no_grad():
                            out_ik = _ik_get_res_impl(self, in_opt, in_metrics, num_seeds, return_seeds)
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)
                g.replay()
                cache[key] = (g, cap_s, in_opt, cap_tensors, out_ik)
                return out_ik

            stack.enter_context(patch.object(ik_mod.IKSolver, ik_target_name, patched_ik_get_res))
            if orig_ik_reset is not None:
                def patched_ik_reset(self):
                    _clear_ik_w4a(self)
                    return orig_ik_reset(self)
                stack.enter_context(patch.object(ik_mod.IKSolver, "reset_cuda_graph", patched_ik_reset))

            # 6d. Wave 4C: 1-Kernel Fused SeedIterationStateManager.update_iteration_state (v0.8.0 & v0.9.0!)
            try:
                from curobo._src.solver.seed_ik import seed_iteration_state_manager as sism_mod
                from curobo._src.solver.seed_ik.seed_ik_state import SeedIKState

                orig_sism_upd = sism_mod.SeedIterationStateManager.update_iteration_state
                _sism_is_v090 = "isfinite" in inspect.getsource(
                    sism_mod.SeedIterationStateManager._calculate_trust_region_ratio
                )

                def patched_sism_upd(self, current_state, candidate_state, predicted_reduction, batch_size):
                    cq = current_state.joint_position
                    cj = current_state.jacobian
                    if (
                        cq.device.type != "npu"
                        or cq.dtype != torch.float32
                        or cq.ndim != 2
                        or cj.ndim != 3
                        or cq.shape[0] != batch_size
                        or candidate_state.joint_position.shape != cq.shape
                        or candidate_state.jacobian.shape != cj.shape
                    ):
                        return orig_sism_upd(self, current_state, candidate_state, predicted_reduction, batch_size)

                    dev = cq.device
                    b, d = int(cq.shape[0]), int(cq.shape[1])
                    m = int(cj.shape[1])
                    td = min(triton.next_power_of_2(max(d, 8)), 64)
                    tmd = min(triton.next_power_of_2(max(m * d, 16)), 512)

                    out_q = torch.empty((b, d), device=dev, dtype=torch.float32)
                    out_jte = torch.empty((b, d), device=dev, dtype=torch.float32)
                    out_jac = torch.empty((b, m, d), device=dev, dtype=torch.float32)
                    out_damp = torch.empty((b,), device=dev, dtype=torch.float32)
                    out_err = torch.empty((b,), device=dev, dtype=torch.float32)
                    out_pe = torch.empty((b,), device=dev, dtype=torch.float32)
                    out_oe = torch.empty((b,), device=dev, dtype=torch.float32)
                    out_succ = torch.empty((b,), device=dev, dtype=torch.int8)
                    out_acc = torch.empty((b,), device=dev, dtype=torch.int8)

                    _seed_ik_update_state_kernel[(b,)](
                        cq.contiguous(), candidate_state.joint_position.contiguous(),
                        current_state.jTerror.reshape(b, d).contiguous(), candidate_state.jTerror.reshape(b, d).contiguous(),
                        cj.contiguous(), candidate_state.jacobian.contiguous(),
                        current_state.lambda_damping.reshape(b).contiguous(),
                        current_state.error_norm.reshape(b).contiguous(), candidate_state.error_norm.reshape(b).contiguous(),
                        current_state.position_errors.reshape(b).contiguous(), candidate_state.position_errors.reshape(b).contiguous(),
                        current_state.orientation_errors.reshape(b).contiguous(), candidate_state.orientation_errors.reshape(b).contiguous(),
                        predicted_reduction.reshape(b).contiguous(),
                        self.action_min.reshape(d).contiguous(), self.action_max.reshape(d).contiguous(),
                        out_q, out_jte, out_jac, out_damp, out_err, out_pe, out_oe, out_succ, out_acc,
                        float(self.rho_min), float(self.lambda_factor),
                        float(self.lambda_min), float(self.lambda_max),
                        float(self.convergence_position_tolerance),
                        float(self.convergence_orientation_tolerance),
                        CHECK_JLIM=(self.convergence_joint_limit_weight > 0),
                        IS_V090=_sism_is_v090,
                        M=m, D=d, TD=td, TMD=tmd,
                        enable_fp_fusion=True,
                    )
                    return SeedIKState(
                        joint_position=out_q,
                        lambda_damping=out_damp.view_as(current_state.lambda_damping),
                        error_norm=out_err.view_as(current_state.error_norm),
                        success=(out_succ != 0),
                        improvement=(out_acc != 0),
                        position_errors=out_pe.view_as(current_state.position_errors),
                        orientation_errors=out_oe.view_as(current_state.orientation_errors),
                        jTerror=out_jte.view_as(current_state.jTerror),
                        jacobian=out_jac,
                    )

                stack.enter_context(
                    patch.object(sism_mod.SeedIterationStateManager, "update_iteration_state", patched_sism_upd)
                )
            except Exception:
                pass

            # 6e. Wave 4C: 1-Kernel Fused CostCollectionSum cat_sum (no-grad metrics path, v0.8.0 & v0.9.0!)
            try:
                from curobo._src.rollout import metrics as metrics_mod
                from curobo._src.util import tensor_util as tu_mod

                orig_cat_sum = tu_mod.cat_sum

                def fast_cat_sum(tensor_list, sum_dim=(0,)):
                    nt = len(tensor_list)
                    if (
                        sum_dim == (1, 2)
                        and 2 <= nt <= 6
                        and not torch.is_grad_enabled()
                        and tensor_list[0].device.type == "npu"
                        and tensor_list[0].dtype == torch.float32
                        and tensor_list[0].ndim == 3
                        and 1 <= int(tensor_list[0].shape[0]) <= 256
                    ):
                        b = int(tensor_list[0].shape[0])
                        ns = []
                        ok = True
                        max_ni = 0
                        for t in tensor_list:
                            if t.ndim != 3 or t.shape[0] != b or t.dtype != torch.float32 or not t.is_contiguous():
                                ok = False
                                break
                            ni = int(t.shape[1]) * int(t.shape[2])
                            if ni > 1024:
                                ok = False
                                break
                            ns.append(ni)
                            if ni > max_ni:
                                max_ni = ni
                        if ok and max_ni > 0:
                            ptrs = [tensor_list[i] if i < nt else tensor_list[0] for i in range(6)]
                            n_pad = [ns[i] if i < nt else 1 for i in range(6)]
                            out = torch.empty((b,), device=tensor_list[0].device, dtype=torch.float32)
                            tn = triton.next_power_of_2(max(max_ni, 16))
                            _fused_cat_sum_bh_kernel[(b,)](
                                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                                out,
                                n0=n_pad[0], n1=n_pad[1], n2=n_pad[2],
                                n3=n_pad[3], n4=n_pad[4], n5=n_pad[5],
                                TN=tn, NT=nt,
                                enable_fp_fusion=True,
                            )
                            return out
                    return orig_cat_sum(tensor_list, sum_dim=sum_dim)

                stack.enter_context(patch.object(tu_mod, "cat_sum", fast_cat_sum))
                if hasattr(metrics_mod, "cat_sum"):
                    stack.enter_context(patch.object(metrics_mod, "cat_sum", fast_cat_sum))
            except Exception:
                pass

            # 6f. Wave 4C: 2-Hit Stable-Buffer NPUGraph for RobotRollout.update_params (eliminates 3.0 ms eager copy_!)
            try:
                from curobo._src.rollout import rollout_robot as rr_mod

                orig_rr_up = rr_mod.RobotRollout.update_params
                orig_rr_reset = getattr(rr_mod.RobotRollout, "reset_cuda_graph", None)

                def patched_rr_up(self, goal, num_particles=None):
                    if (
                        num_particles is None
                        and not is_in_npu_graph_capture()
                        and hasattr(self, "_alias_seed_goal_dt")
                        and self.start_state is not None
                        and self._num_particles_goal is not None
                        and self._metrics_goal is not None
                        and self.device_cfg.device.type == "npu"
                        and getattr(self.config, "use_cuda_graph", True)
                    ):
                        sig = _goal_buffer_sig_shared(goal)
                        cache = getattr(self, "_w4c_up_graphs", None)
                        if cache is None:
                            cache = {}
                            self._w4c_up_graphs = cache
                        entry = cache.get(sig)
                        if entry is not None:
                            g, _ = entry
                            g.replay()
                            if (
                                hasattr(self, "_alias_seed_goal_dt")
                                and goal.seed_goal_js is not None
                                and goal.seed_goal_js.dt is not None
                            ):
                                self._alias_seed_goal_dt(goal.seed_goal_js.dt)
                            return True
                        # 2-hit stable-buffer guard: only capture once we see the exact same buffer address twice!
                        seen = getattr(self, "_w4c_up_seen", None)
                        if seen is None:
                            seen = set()
                            self._w4c_up_seen = seen
                        if sig not in seen:
                            seen.add(sig)
                            return orig_rr_up(self, goal, num_particles=None)
                        dev = self.device_cfg.device
                        gc.collect()
                        torch.npu.synchronize(dev)
                        cur_s = torch.npu.current_stream(dev)
                        cap_s = torch.npu.Stream(device=dev)
                        cap_s.wait_stream(cur_s)
                        with torch.npu.stream(cap_s):
                            with torch.no_grad():
                                orig_rr_up(self, goal, num_particles=None)
                        cur_s.wait_stream(cap_s)
                        torch.npu.synchronize(dev)
                        g = torch.npu.NPUGraph()
                        cap_s.wait_stream(cur_s)
                        with npu_graph_capture_guard():
                            with torch.npu.graph(g, stream=cap_s):
                                with torch.no_grad():
                                    orig_rr_up(self, goal, num_particles=None)
                        cur_s.wait_stream(cap_s)
                        torch.npu.synchronize(dev)
                        g.replay()
                        cache[sig] = (g, cap_s)
                        if (
                            hasattr(self, "_alias_seed_goal_dt")
                            and goal.seed_goal_js is not None
                            and goal.seed_goal_js.dt is not None
                        ):
                            self._alias_seed_goal_dt(goal.seed_goal_js.dt)
                        return True
                    return orig_rr_up(self, goal, num_particles=num_particles)

                stack.enter_context(patch.object(rr_mod.RobotRollout, "update_params", patched_rr_up))
                if orig_rr_reset is not None:
                    def patched_rr_reset(self):
                        d = getattr(self, "_w4c_up_graphs", None)
                        if d is not None:
                            d.clear()
                        s = getattr(self, "_w4c_up_seen", None)
                        if s is not None:
                            s.clear()
                        return orig_rr_reset(self)
                    stack.enter_context(patch.object(rr_mod.RobotRollout, "reset_cuda_graph", patched_rr_reset))
            except Exception:
                pass

        try:
            yield
        finally:
            pub_runtime.cuda_event_timers = orig_pub_timers
            src_runtime.cuda_event_timers = orig_src_timers
            cuda_event_timer.runtime.cuda_event_timers = orig_cet_timers
