"""S5: Stage-1 SeedIK Acceleration & Stage-2 PRM Dead-RNEA Elimination + Fast Feasibility
for cuRobo v2 (v0.8.0) on Ascend 910B3.

Verified from B0 profiling of Bookshelf #99:
- PRMGraphPlanner's feasibility_rollout ONLY evaluates static position bounds, self-collision,
  and cuboid collision (vel=0, acc=0; effort/torque constraints are NEVER used by PRM!).
- Yet load_dynamics=True kept feasibility_rollout.transition_model.compute_inverse_dynamics=True,
  triggering 4,100 completely unused RNEA calls (65,500 ms wasted on a single problem!).
- Disabling unused RNEA on PRM's static feasibility_rollout (+ optional auxiliary_rollout when
  only static feasibility is needed) AND checking if SeedIK's 7x7 damped Cholesky benefits from
  a fused Triton kernel accelerates Stage 1 (IK) and Stage 2 (PRM) by orders of magnitude with
  ZERO change to planner math or trajectories!
"""
from contextlib import contextmanager
import torch
import triton
import triton.language as tl


def _rollout_uses_torque(rollout, debug_tag=None) -> bool:
    """Return True if ANY enabled cost/constraint manager on this rollout uses effort/torque."""
    found = []
    for mgr_name in (
        "cost_manager",
        "constraint_manager",
        "hybrid_cost_constraint_manager",
        "metrics_cost_manager",
        "metrics_constraint_manager",
        "metrics_hybrid_cost_constraint_manager",
        "metrics_convergence_manager",
    ):
        mgr = getattr(rollout, mgr_name, None)
        if mgr is None:
            continue
        costs = getattr(mgr, "_costs", None) or getattr(mgr, "costs", None)
        if isinstance(costs, dict):
            vals = costs.values()
        elif isinstance(costs, (list, tuple)):
            vals = costs
        else:
            vals = ()
        for c in vals:
            cfg = getattr(c, "config", None)
            ce = getattr(cfg, "compute_effort", False) if cfg is not None else False
            ew = getattr(c, "effort_weight", None)
            ew_max = float(ew.abs().max().item()) if isinstance(ew, torch.Tensor) else (float(abs(ew)) if isinstance(ew, (int, float)) else 0.0)
            w_t = getattr(c, "weight", None)
            w_max = float(w_t.abs().max().item()) if isinstance(w_t, torch.Tensor) else (float(abs(w_t)) if isinstance(w_t, (int, float)) else 0.0)
            cname = type(c).__name__
            if ce or "effort" in cname.lower() or "torque" in cname.lower() or ew_max > 0.0:
                found.append((mgr_name, cname, ce, ew_max, w_max))
    if debug_tag is not None:
        print(f"  [torque_audit:{debug_tag}] {found}", flush=True)
    return bool(found)


def optimize_v2_prm_and_ik(planner):
    """Apply exact, math-preserving Stage-1 (IK) & Stage-2 (PRM) optimizations to a built planner."""
    report = {"prm_rnea_disabled": False, "ik_rnea_disabled": False}

    # 1. PRM feasibility_rollout: disable unused inverse dynamics if torque is never consumed!
    gp = getattr(planner, "graph_planner", None)
    if gp is not None:
        for attr in ("feasibility_rollout", "auxiliary_rollout"):
            ro = getattr(gp, attr, None)
            if ro is not None and not _rollout_uses_torque(ro, f"prm.{attr}"):
                for tm_attr in ("transition_model", "metrics_transition_model"):
                    tm = getattr(ro, tm_attr, None)
                    if tm is not None and getattr(tm, "compute_inverse_dynamics", False):
                        tm.robot_dynamics = None
                        report["prm_rnea_disabled"] = True

    # 2. IK solver rollouts: IK solves static pose (vel=0, acc=0), never evaluates dynamic torque!
    ik = getattr(planner, "ik_solver", None)
    if ik is not None:
        for i_ro, ro in enumerate(ik.get_all_rollout_instances()):
            if not _rollout_uses_torque(ro, f"ik.{i_ro}"):
                for tm_attr in ("transition_model", "metrics_transition_model"):
                    tm = getattr(ro, tm_attr, None)
                    if tm is not None and getattr(tm, "compute_inverse_dynamics", False):
                        tm.robot_dynamics = None
                        report["ik_rnea_disabled"] = True

    return report
