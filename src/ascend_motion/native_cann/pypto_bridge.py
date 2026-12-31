# SPDX-License-Identifier: Apache-2.0
"""Wave A bridge connecting PR #4/#5 AscendMotion operators to CANNRobo PyPTO-Pro
and existing ``bisheng`` Ascend C kernels.
"""

from __future__ import annotations

import importlib

# Mapping of PR #4/#5 Triton-Ascend hot-path files to their native CANN / PyPTO counterparts.
PYPTO_AND_AC_BRIDGE_MAP: tuple[dict[str, str], ...] = (
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2_rnea.py",
        "target": "humanoid_g1/rnea.py (bisheng AC) + cannrobo.pypto.dynamics",
        "backend": "cann+pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2fast_rnea.py",
        "target": "humanoid_g1/rnea.py (bisheng AC) + cannrobo.pypto.dynamics",
        "backend": "cann+pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2fast_fitter.py",
        "target": "cannrobo.pypto.seed_fitter_irls + native_cann.k7_chol_ac",
        "backend": "cann+pypto",
        "status": "bridged+converted",
    },
    {
        "pr": "PR #4",
        "source": "kernels/fast_seed_fitter/packed_irls.py",
        "target": "cannrobo.pypto.seed_fitter_irls.launch_solve_irls_kernel",
        "backend": "pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2fast_bspline.py",
        "target": "cannrobo.pypto.bspline{,_backward,_time_scaled_dt} + native_cann.k5a",
        "backend": "cann+pypto",
        "status": "bridged+converted",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2_kinematics.py",
        "target": "cannrobo.pypto.kinematics{,_wrench,_wrench_links}",
        "backend": "pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2_cuboid.py",
        "target": "cannrobo.pypto.geometry* + native_cann.g1_cuboid_hoist_ac",
        "backend": "cann+pypto",
        "status": "bridged+converted",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2_scene_collision.py",
        "target": "cannrobo.pypto.scene_collision*",
        "backend": "pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2_costs.py",
        "target": "cannrobo.pypto.cost_{pose,l2,cspace_position,cspace_state}",
        "backend": "pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2fast_costs.py",
        "target": "cannrobo.pypto.cost_* + native_cann.k14{b,c,d}",
        "backend": "cann+pypto",
        "status": "bridged+converted",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2fast_timeopt.py",
        "target": "cannrobo.pypto.timeopt* + phase9/ascendc/stream_a_timeopt_ac56.cpp",
        "backend": "cann+pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "kernels/triton_v2fast_timeopt_sparse.py",
        "target": "cannrobo.pypto.timeopt* + phase9/ascendc/stream_a_timeopt_ac56.cpp",
        "backend": "cann+pypto",
        "status": "bridged",
    },
    {
        "pr": "PR #4",
        "source": "lbfgs_kopt/kernels_lbfgs.py",
        "target": "native_cann/ascendc/kopt_lbfgs_ac.cpp + kopt_lbfgs_k4_k5b_ac.cpp + kopt_bspline_timeopt_ac.cpp",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #4",
        "source": "lbfgs_kopt/kernels_hotpath.py",
        "target": "native_cann/ascendc/kopt_chol_selfcoll_ac.cpp (K7/K8) + kopt_hotpath_k9_k13_ac.cpp (K9/K10)",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #4",
        "source": "lbfgs_kopt/kernels_timeopt.py",
        "target": "native_cann/ascendc/kopt_bspline_timeopt_ac.cpp (K11a) + kopt_hotpath_k9_k13_ac.cpp (K12/K13a-c)",
        "backend": "cann+pypto",
        "status": "converted+bridged",
    },
    {
        "pr": "PR #4",
        "source": "lbfgs_kopt/kernels_wave4.py",
        "target": "native_cann/ascendc/kopt_lbfgs_k4_k5b_ac.cpp (K14a) + kopt_bspline_timeopt_ac.cpp (K14b/c/d) + g1_cuboid_hoist_ac.cpp (K14f)",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #4",
        "source": "boost/ultra_banded_gn.py",
        "target": "chol56_vec_ac (existing bisheng AC) + native_cann.k7_chol_ac",
        "backend": "cann",
        "status": "native",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/lbfgs_fused1_dyn.py",
        "target": "native_cann/ascendc/kopt_lbfgs_ac.cpp + cannrobo.pypto.optimization_lbfgs",
        "backend": "cann+pypto",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/pose_h1_fused1d.py",
        "target": "native_cann/ascendc/g1_pose_h1_ac.cpp + cannrobo.pypto.cost_pose",
        "backend": "cann+pypto",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/s23_opt40.py",
        "target": "native_cann/ascendc/g1_s23_selfcoll_ac.cpp",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/cuboid_ks_hoist.py",
        "target": "native_cann/ascendc/g1_cuboid_hoist_ac.cpp",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/h4_collision_soa.py",
        "target": "native_cann/ascendc/g1_h4_bmask_ac.cpp + humanoid_g1/bmask_compact_ac.cpp + native_cann/ascendc/g1_s23_selfcoll_ac.cpp",
        "backend": "cann",
        "status": "converted+native",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/wrench_link_red.py",
        "target": "native_cann/ascendc/g1_wrench_fk_ac.cpp (g1_link_wrench_ac_kernel)",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/fk_adapter.py",
        "target": "native_cann/ascendc/g1_wrench_fk_ac.cpp (g1_fk_forward_soa_ac_kernel)",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/wave4_opt.py",
        "target": "native_cann/ascendc/g1_wrench_fk_ac.cpp (g1_link_wrench_ac + g1_pose_soa_to_aos_t4_ac)",
        "backend": "cann",
        "status": "converted",
    },
    {
        "pr": "PR #5",
        "source": "humanoid_g1/rnea.py",
        "target": "rnea_fwd_ac / rnea_fwd_vec32_ac (bisheng AC) + cannrobo.pypto.dynamics",
        "backend": "cann+pypto",
        "status": "native",
    },
)


def try_import_pypto_module(name: str):
    """Import ``cannrobo.pypto.<name>`` cleanly if available, else return None."""
    try:
        return importlib.import_module(f"cannrobo.pypto.{name}")
    except (ImportError, RuntimeError, OSError):
        return None


def launch_irls_pypto_bridge(*args, **kwargs) -> bool:
    """Delegate packed IRLS seed fitting to ``cannrobo.pypto.seed_fitter_irls`` when available."""
    mod = try_import_pypto_module("seed_fitter_irls")
    if mod is None:
        return False
    from cannrobo import pypto

    if not pypto.is_available():
        return False
    mod.launch_solve_irls_kernel(*args, **kwargs)
    return True


def launch_rnea_pypto_bridge(*args, **kwargs) -> bool:
    """Delegate RNEA forward pass to ``cannrobo.pypto.dynamics`` when available."""
    mod = try_import_pypto_module("dynamics")
    if mod is None:
        return False
    from cannrobo import pypto

    if not pypto.is_available():
        return False
    mod.launch_rnea_forward(*args, **kwargs)
    return True


def launch_lbfgs_pypto_bridge(*args, **kwargs) -> bool:
    """Delegate L-BFGS two-loop step to ``cannrobo.pypto.optimization_lbfgs`` when available."""
    mod = try_import_pypto_module("optimization_lbfgs")
    if mod is None:
        return False
    from cannrobo import pypto

    if not pypto.is_available():
        return False
    mod.launch_lbfgs_step(*args, **kwargs)
    return True


__all__ = [
    "PYPTO_AND_AC_BRIDGE_MAP",
    "launch_irls_pypto_bridge",
    "launch_lbfgs_pypto_bridge",
    "launch_rnea_pypto_bridge",
    "try_import_pypto_module",
]
