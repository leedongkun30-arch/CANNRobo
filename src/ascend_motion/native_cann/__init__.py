# SPDX-License-Identifier: Apache-2.0
"""Native CANN (``bisheng`` Ascend C) and PyPTO-Pro backend for AscendMotion PR #4/#5.

Environment controls:
- ``ASCEND_MOTION_BACKEND=auto|cann|pypto|triton|torch`` (default: ``auto``)
- ``ASCEND_MOTION_NATIVE_CANN=1`` (forces ``cann`` native ``bisheng`` Ascend C backend)
- ``ASCEND_MOTION_CANN_CACHE=<dir>`` (optional cache directory for compiled ``.so`` files)

When ``auto`` is active, native CANN ``bisheng`` Ascend C is preferred on Ascend NPUs
when ``bisheng`` is present, followed by ``pypto`` (``cannrobo.pypto``), followed by
``triton`` (Triton-Ascend fallback), and finally ``torch`` (CPU reference).
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Mapping

from .compiler import (
    ascendc_source_path,
    compile_ascendc_so,
    compile_bundled_ascendc,
    has_bisheng,
    npu_stream_ptr,
    read_ascendc_source,
)
from .launchers import (
    launch_g1_cuboid_static_hoist_ac,
    launch_g1_pose_h1_fused1d_ac,
    launch_g1_s23_opt40_ac,
    launch_k5a_bspline_pack_ctrl_ac,
    launch_k5c_wolfe_update_best_ac,
    launch_k7_chol_ac,
    launch_k8_self_min_dist_soa_ac,
    launch_k11_required_dt_ac,
    launch_k14b_tool_pose_conv_err_ac,
    launch_k14c_l2_dist_ac,
    launch_k14d_sc_binary_ac,
    launch_lbfgs_fused1_dyn_ac,
    ref_g1_cuboid_static_hoist,
    ref_g1_pose_h1_fused1d,
    ref_g1_s23_opt40,
    ref_k5c_wolfe_update_best,
    ref_k7_chol,
    ref_k8_self_min_dist_soa,
    ref_lbfgs_fused1_dyn,
)
from .launchers_wavec import (
    launch_g1_fk_forward_soa_ac,
    launch_g1_h4_pack_bmask_ac,
    launch_g1_h4_precompute_rad_ac,
    launch_g1_link_wrench_ac,
    launch_g1_pose_soa_to_aos_t4_ac,
    launch_k4_lbfgs_chomp_ac,
    launch_k5b_cat_sum_bh_ac,
    launch_k9_shortlist_build_cand_ac,
    launch_k9_shortlist_score_ac,
    launch_k10_exact_obb_min_dist_soa_ac,
    launch_k12_ik_rank_gather_ac,
    launch_k13a_init_fit_ac,
    launch_k13b_timeopt_status_copy_ac,
    launch_k13c_val_masks_ac,
    launch_k14a_octree_prune_ac,
    ref_g1_fk_forward_soa,
    ref_g1_h4_pack_bmask,
    ref_g1_link_wrench,
    ref_k4_lbfgs_chomp,
)
from .pypto_bridge import (
    PYPTO_AND_AC_BRIDGE_MAP,
    launch_irls_pypto_bridge,
    launch_lbfgs_pypto_bridge,
    launch_rnea_pypto_bridge,
    try_import_pypto_module,
)

VALID_BACKENDS = ("auto", "cann", "pypto", "triton", "torch")


def has_triton() -> bool:
    """Return True when ``triton`` is importable in the current interpreter."""
    return importlib.util.find_spec("triton") is not None


def has_pypto() -> bool:
    """Return True when ``pypto_pro`` is importable in the current interpreter."""
    return importlib.util.find_spec("pypto_pro") is not None


def has_npu() -> bool:
    """Return True when ``torch.npu`` is available."""
    try:
        import torch

        npu = getattr(torch, "npu", None)
        return bool(npu is not None and npu.is_available())
    except (ImportError, RuntimeError, AttributeError):
        return False


def resolve_backend(env: Mapping[str, str] | None = None) -> str:
    """Resolve the active AscendMotion kernel backend."""
    src = os.environ if env is None else env
    if str(src.get("ASCEND_MOTION_NATIVE_CANN", "")).strip() == "1":
        return "cann"
    raw = str(src.get("ASCEND_MOTION_BACKEND", "auto")).strip().lower()
    if raw in ("cann", "pypto", "triton", "torch"):
        return raw
    if raw not in ("", "auto"):
        raise ValueError(f"Unsupported ASCEND_MOTION_BACKEND={raw!r}; expected one of {VALID_BACKENDS}")
    if has_npu() and has_bisheng():
        return "cann"
    if has_npu() and has_pypto():
        return "pypto"
    if has_triton():
        return "triton"
    return "torch"


def should_use_native_cann(env: Mapping[str, str] | None = None) -> bool:
    """Return True when native CANN Ascend C kernels should be preferred."""
    return resolve_backend(env) == "cann"


def should_use_native_cann_fallback_only(env: Mapping[str, str] | None = None) -> bool:
    """Return True for Ascend C kernels that are slower than Triton on 950PR.

    Activates only when Triton is unavailable (CANN-only containers) or when
    ``ASCEND_MOTION_NATIVE_CANN=1`` is explicitly forced.
    """
    src = os.environ if env is None else env
    return should_use_native_cann(src) and (
        (not has_triton()) or str(src.get("ASCEND_MOTION_NATIVE_CANN", "")).strip() == "1"
    )


def should_use_pypto(env: Mapping[str, str] | None = None) -> bool:
    """Return True when PyPTO-Pro kernels should be preferred."""
    return resolve_backend(env) in ("cann", "pypto")


__all__ = [
    "PYPTO_AND_AC_BRIDGE_MAP",
    "VALID_BACKENDS",
    "ascendc_source_path",
    "compile_ascendc_so",
    "compile_bundled_ascendc",
    "has_bisheng",
    "has_npu",
    "has_pypto",
    "has_triton",
    "launch_g1_cuboid_static_hoist_ac",
    "launch_g1_fk_forward_soa_ac",
    "launch_g1_h4_pack_bmask_ac",
    "launch_g1_h4_precompute_rad_ac",
    "launch_g1_link_wrench_ac",
    "launch_g1_pose_h1_fused1d_ac",
    "launch_g1_pose_soa_to_aos_t4_ac",
    "launch_g1_s23_opt40_ac",
    "launch_irls_pypto_bridge",
    "launch_k4_lbfgs_chomp_ac",
    "launch_k5a_bspline_pack_ctrl_ac",
    "launch_k5b_cat_sum_bh_ac",
    "launch_k5c_wolfe_update_best_ac",
    "launch_k7_chol_ac",
    "launch_k8_self_min_dist_soa_ac",
    "launch_k9_shortlist_build_cand_ac",
    "launch_k9_shortlist_score_ac",
    "launch_k10_exact_obb_min_dist_soa_ac",
    "launch_k11_required_dt_ac",
    "launch_k12_ik_rank_gather_ac",
    "launch_k13a_init_fit_ac",
    "launch_k13b_timeopt_status_copy_ac",
    "launch_k13c_val_masks_ac",
    "launch_k14a_octree_prune_ac",
    "launch_k14b_tool_pose_conv_err_ac",
    "launch_k14c_l2_dist_ac",
    "launch_k14d_sc_binary_ac",
    "launch_lbfgs_fused1_dyn_ac",
    "launch_lbfgs_pypto_bridge",
    "launch_rnea_pypto_bridge",
    "npu_stream_ptr",
    "read_ascendc_source",
    "ref_g1_cuboid_static_hoist",
    "ref_g1_fk_forward_soa",
    "ref_g1_h4_pack_bmask",
    "ref_g1_link_wrench",
    "ref_g1_pose_h1_fused1d",
    "ref_g1_s23_opt40",
    "ref_k4_lbfgs_chomp",
    "ref_k5c_wolfe_update_best",
    "ref_k7_chol",
    "ref_k8_self_min_dist_soa",
    "ref_lbfgs_fused1_dyn",
    "resolve_backend",
    "should_use_native_cann",
    "should_use_native_cann_fallback_only",
    "should_use_pypto",
    "try_import_pypto_module",
]
