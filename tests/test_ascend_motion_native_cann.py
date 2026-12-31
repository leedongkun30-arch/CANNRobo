# SPDX-License-Identifier: Apache-2.0
"""Unit, dispatch, and parity tests for native CANN Ascend C & PyPTO-Pro PR #4/#5 backend."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from ascend_motion import native_cann
from ascend_motion.native_cann import (
    PYPTO_AND_AC_BRIDGE_MAP,
    ascendc_source_path,
    launch_g1_cuboid_static_hoist_ac,
    launch_g1_fk_forward_soa_ac,
    launch_g1_h4_pack_bmask_ac,
    launch_g1_h4_precompute_rad_ac,
    launch_g1_link_wrench_ac,
    launch_g1_pose_h1_fused1d_ac,
    launch_g1_pose_soa_to_aos_t4_ac,
    launch_g1_s23_opt40_ac,
    launch_k4_lbfgs_chomp_ac,
    launch_k5a_bspline_pack_ctrl_ac,
    launch_k5b_cat_sum_bh_ac,
    launch_k5c_wolfe_update_best_ac,
    launch_k7_chol_ac,
    launch_k8_self_min_dist_soa_ac,
    launch_k9_shortlist_build_cand_ac,
    launch_k9_shortlist_score_ac,
    launch_k10_exact_obb_min_dist_soa_ac,
    launch_k11_required_dt_ac,
    launch_k12_ik_rank_gather_ac,
    launch_k13a_init_fit_ac,
    launch_k13b_timeopt_status_copy_ac,
    launch_k13c_val_masks_ac,
    launch_k14a_octree_prune_ac,
    launch_k14b_tool_pose_conv_err_ac,
    launch_k14c_l2_dist_ac,
    launch_k14d_sc_binary_ac,
    launch_lbfgs_fused1_dyn_ac,
    read_ascendc_source,
    ref_g1_cuboid_static_hoist,
    ref_g1_fk_forward_soa,
    ref_g1_h4_pack_bmask,
    ref_g1_link_wrench,
    ref_g1_pose_h1_fused1d,
    ref_g1_s23_opt40,
    ref_k4_lbfgs_chomp,
    ref_k5c_wolfe_update_best,
    ref_k7_chol,
    ref_k8_self_min_dist_soa,
    ref_lbfgs_fused1_dyn,
    resolve_backend,
    should_use_native_cann,
    should_use_native_cann_fallback_only,
    should_use_pypto,
)

BUNDLED_ASCENDC_FILES = (
    "kopt_lbfgs_ac.cpp",
    "kopt_chol_selfcoll_ac.cpp",
    "kopt_bspline_timeopt_ac.cpp",
    "g1_pose_h1_ac.cpp",
    "g1_s23_selfcoll_ac.cpp",
    "g1_cuboid_hoist_ac.cpp",
    "g1_wrench_fk_ac.cpp",
    "g1_h4_bmask_ac.cpp",
    "kopt_lbfgs_k4_k5b_ac.cpp",
    "kopt_hotpath_k9_k13_ac.cpp",
)


def test_backend_selector_precedence(monkeypatch):
    monkeypatch.setattr(native_cann, "has_npu", lambda: False)
    monkeypatch.setattr(native_cann, "has_bisheng", lambda: False)
    monkeypatch.setattr(native_cann, "has_pypto", lambda: False)
    monkeypatch.setattr(native_cann, "has_triton", lambda: False)

    assert resolve_backend({}) == "torch"
    assert resolve_backend({"ASCEND_MOTION_NATIVE_CANN": "1"}) == "cann"
    assert should_use_native_cann({"ASCEND_MOTION_NATIVE_CANN": "1"})
    assert should_use_pypto({"ASCEND_MOTION_BACKEND": "pypto"})
    assert resolve_backend({"ASCEND_MOTION_BACKEND": "triton"}) == "triton"
    assert not should_use_native_cann({"ASCEND_MOTION_BACKEND": "triton"})
    with pytest.raises(ValueError, match="Unsupported ASCEND_MOTION_BACKEND"):
        resolve_backend({"ASCEND_MOTION_BACKEND": "invalid"})

    monkeypatch.setattr(native_cann, "has_npu", lambda: True)
    monkeypatch.setattr(native_cann, "has_bisheng", lambda: True)
    assert resolve_backend({"ASCEND_MOTION_BACKEND": "auto"}) == "cann"
    assert should_use_native_cann_fallback_only({"ASCEND_MOTION_BACKEND": "auto"})
    monkeypatch.setattr(native_cann, "has_triton", lambda: True)
    assert not should_use_native_cann_fallback_only({"ASCEND_MOTION_BACKEND": "auto"})
    assert should_use_native_cann_fallback_only({"ASCEND_MOTION_NATIVE_CANN": "1"})
    monkeypatch.setattr(native_cann, "has_triton", lambda: False)

    monkeypatch.setattr(native_cann, "has_bisheng", lambda: False)
    monkeypatch.setattr(native_cann, "has_pypto", lambda: True)
    assert resolve_backend({"ASCEND_MOTION_BACKEND": "auto"}) == "pypto"


def test_bundled_ascendc_sources_dma_safe_and_complete():
    for fname in BUNDLED_ASCENDC_FILES:
        path = ascendc_source_path(fname)
        assert path.is_file(), f"Missing Ascend C source {fname}"
        src = read_ascendc_source(fname)
        assert "KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)" in src
        assert "DataCopyPad" in src
        assert 'extern "C" int64_t call_' in src
        assert "/workspace" not in src


def test_bridge_map_covers_pr4_and_pr5():
    prs = {entry["pr"] for entry in PYPTO_AND_AC_BRIDGE_MAP}
    assert prs == {"PR #4", "PR #5"}
    sources = {entry["source"] for entry in PYPTO_AND_AC_BRIDGE_MAP}
    for required in (
        "kernels/triton_v2_rnea.py",
        "kernels/triton_v2fast_rnea.py",
        "kernels/fast_seed_fitter/packed_irls.py",
        "lbfgs_kopt/kernels_lbfgs.py",
        "lbfgs_kopt/kernels_hotpath.py",
        "humanoid_g1/lbfgs_fused1_dyn.py",
        "humanoid_g1/pose_h1_fused1d.py",
        "humanoid_g1/s23_opt40.py",
        "humanoid_g1/cuboid_ks_hoist.py",
    ):
        assert required in sources


def test_cpu_launchers_return_false_without_npu():
    z = torch.zeros((4, 8), dtype=torch.float32)
    z1 = torch.zeros((4,), dtype=torch.float32)
    zi = torch.zeros((4,), dtype=torch.int32)
    zu = torch.zeros((4,), dtype=torch.uint8)
    assert not launch_lbfgs_fused1_dyn_ac(
        z, z, z, z, torch.zeros((2, 4, 8)), torch.zeros((2, 4, 8)), torch.zeros((2, 4)),
        zi, zi, zi, zi, z, torch.ones((4,)), z1, torch.ones((8,)), torch.zeros((4, 4, 8)), 0.1,
    )
    assert not launch_k5c_wolfe_update_best_ac(
        torch.zeros((4, 4, 8)), torch.zeros((4, 4)), torch.zeros((4, 4, 8)),
        z, z, z1, z, torch.ones((4,)), z1, z, z1, z, torch.zeros((4, 4), dtype=torch.int32),
        z, z1, z, torch.zeros((4, 4), dtype=torch.int32), zi, zi, zu, z1, z, zi, zi, zu,
        c1=1e-4, c2=0.9, delta_th=1e-5, rel_th=1e-5, conv_iter=5,
    )
    assert not launch_k7_chol_ac(torch.eye(4).unsqueeze(0), torch.ones((1, 4)), torch.empty((1, 4)))
    assert not launch_k8_self_min_dist_soa_ac(
        torch.zeros((3, 8, 4)), zi, zi, z1, zu, z1,
    )
    assert not launch_k5a_bspline_pack_ctrl_ac(
        torch.zeros((4, 4, 8)), z, z, z, z, z, z, z, z, zi, zi, z1, zu,
        torch.zeros((3, 4)), torch.zeros((12, 32)), z1, z1, z1, intervals=4,
    )
    assert not launch_k11_required_dt_ac(
        torch.zeros((4, 4, 8)), torch.zeros((4, 4, 8)), torch.zeros((4, 4, 8)),
        torch.ones((8,)), torch.ones((8,)), torch.ones((8,)), z1, z1,
    )
    assert not launch_k14b_tool_pose_conv_err_ac(
        torch.zeros((4, 4, 2)), torch.zeros((4, 4, 2)), zi,
        torch.zeros((2, 2)), torch.zeros((2, 2)), torch.zeros((4, 4, 2)), torch.zeros((4, 4, 2)),
    )
    assert not launch_k14c_l2_dist_ac(
        torch.zeros((4, 4, 8)), z, zi, torch.ones((1,)), torch.ones((8,)), torch.ones((8,)),
        torch.zeros((4, 4, 8)), torch.zeros((4, 4, 8)), torch.zeros((4, 4)),
    )
    assert not launch_k14d_sc_binary_ac(z1, z1)
    assert not launch_g1_pose_h1_fused1d_ac(
        torch.zeros((14, 4)), torch.zeros((2, 1, 2, 1, 3)), torch.zeros((2, 1, 2, 1, 4)),
        zi, zi, torch.ones((2,)), torch.zeros((4, 9)), torch.zeros((4, 9)), torch.zeros((4, 2)),
        torch.zeros((2,), dtype=torch.int32), torch.zeros((4, 2, 2)), torch.zeros((4, 2)),
        torch.zeros((4, 2)), torch.zeros((4, 2), dtype=torch.int32),
        torch.zeros((6, 4)), torch.zeros((8, 4)),
    )
    assert not launch_g1_s23_opt40_ac(
        torch.zeros((4, 3, 16)), torch.ones((16,)), torch.zeros((3, 8, 4)),
        torch.zeros((4, 8), dtype=torch.int32), zi, torch.zeros((4, 8), dtype=torch.int32),
        zi, zi, torch.ones((4, 256), dtype=torch.uint8), torch.zeros((4, 256), dtype=torch.int32),
        zi, zi, torch.ones((1,)), z1, zi, zi, torch.zeros((3, 4)),
        n_states=4, n_pairs=4, s_tot=8, n_groups=1, n_gp=4, nw_al=8, k_max=8,
    )
    assert not launch_g1_cuboid_static_hoist_ac(
        torch.zeros((3, 4, 4)), torch.ones((4,)), torch.zeros((1, 2, 24)),
        torch.tensor([2], dtype=torch.int32), zi, torch.ones((1,)), torch.ones((1,)),
        torch.full((1, 4), -1, dtype=torch.int32), torch.full((2,), -1, dtype=torch.int32),
        torch.zeros((4, 4)), torch.zeros((3, 4, 4)), b=4, mask_rows=1, h=1, s=4, o=2,
    )


def test_g1_modules_import_without_triton(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "triton.language", None)
    g1_dir = Path(__file__).resolve().parents[1] / "src" / "ascend_motion" / "humanoid_g1"
    for fname in (
        "s23_opt40.py",
        "lbfgs_fused1_dyn.py",
        "pose_h1_fused1d.py",
        "cuboid_ks_hoist.py",
        "wrench_link_red.py",
        "h4_collision.py",
        "h4_collision_soa.py",
    ):
        spec = importlib.util.spec_from_file_location(f"_notriton_{fname[:-3]}", g1_dir / fname)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.tl is None


def test_wavec_cpu_launchers_and_references():
    z = torch.zeros((4, 8), dtype=torch.float32)
    z1 = torch.zeros((4,), dtype=torch.float32)
    zi = torch.zeros((4,), dtype=torch.int32)
    zu = torch.zeros((4,), dtype=torch.uint8)
    assert not launch_g1_link_wrench_ac(
        torch.zeros((3, 4, 4)), torch.zeros((3, 4, 4)), z1, torch.zeros((3, 4, 4)), z1,
        zi, zi, torch.zeros((3, 4)), z1, torch.tensor([0], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32), zi, torch.zeros((1, 6, 4)),
    )
    assert not launch_g1_fk_forward_soa_ac(
        torch.zeros((2, 4)), torch.tensor([-1, 0], dtype=torch.int32),
        torch.tensor([-1, 5], dtype=torch.int32), torch.tensor([-1, 0], dtype=torch.int32),
        torch.eye(3, 4).reshape(1, 12).repeat(2, 1), torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        torch.tensor([1], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.zeros((1, 3)), torch.zeros((24, 4)), torch.zeros((7, 4)), torch.zeros((3, 1, 4)),
    )
    assert not launch_g1_pose_soa_to_aos_t4_ac(torch.zeros((28, 4)), torch.zeros((4, 12)), torch.zeros((4, 16)))
    assert not launch_g1_h4_precompute_rad_ac(z1, z1, zi, z1)
    assert not launch_g1_h4_pack_bmask_ac(
        torch.zeros((3, 4, 4)), torch.ones((16,)), torch.zeros((16,), dtype=torch.int32),
        zi, torch.zeros((4, 3, 16)), torch.zeros((8, 8), dtype=torch.int32),
        torch.zeros((8,), dtype=torch.int32), n_groups=1, nw=1, nw_al=8,
    )
    assert not launch_k4_lbfgs_chomp_ac(
        z, z, z, z, torch.zeros((2, 4, 8)), torch.zeros((2, 4, 8)), torch.zeros((2, 4)),
        zi, zi, zi, zi, torch.eye(2), torch.eye(2), z, torch.ones((2,)), z1,
        torch.ones((8,)), torch.zeros((4, 2, 8)), 0.1, k_knots=2, j_dof=4,
    )
    assert not launch_k5b_cat_sum_bh_ac([z, z], z1)
    assert not launch_k14a_octree_prune_ac(
        torch.zeros((3, 4, 4)), z1, zi, torch.zeros((32768,), dtype=torch.int32), zi, b=4, h=1, s=4,
    )
    assert not launch_k9_shortlist_build_cand_ac(
        torch.zeros((4,)), torch.zeros((2, 4)), zi, torch.zeros((4, 4, 4)), z1, z1,
        torch.zeros((4,)), z1, torch.zeros((4, 4)), z1, torch.zeros((4, 4)),
        torch.zeros((4,)), torch.ones((4,)), torch.zeros((4, 4, 4)), z1,
    )
    assert not launch_k9_shortlist_score_ac(torch.zeros((4, 4)), torch.zeros((4, 4)), torch.zeros((4, 4)), z1, torch.zeros((3, 4)))
    assert not launch_k10_exact_obb_min_dist_soa_ac(
        torch.zeros((3, 4, 4)), z1, torch.zeros((1, 2, 24)), torch.tensor([2], dtype=torch.int32), z1,
    )
    assert not launch_k12_ik_rank_gather_ac(
        zu, zu, z1, z1, z1, 1.0, 0.0, 0.0, z, torch.zeros((4, 3)), torch.zeros((4, 4)),
        torch.zeros((4, 4)), z1, z1, zi, torch.zeros((2,), dtype=torch.int64), torch.zeros((2, 8)),
        torch.zeros((2,), dtype=torch.uint8), torch.zeros((2,), dtype=torch.uint8),
        torch.zeros((2, 3)), torch.zeros((2, 4)), torch.zeros((2, 4)),
        torch.zeros((2,)), torch.zeros((2,)), torch.zeros((2,), dtype=torch.int32),
    )
    assert not launch_k13a_init_fit_ac(
        torch.zeros((4, 2, 4)), torch.zeros((4, 4)), torch.zeros((4, 4)), torch.zeros((4, 4)),
        torch.zeros((4, 4)), torch.zeros((4, 4)), torch.zeros((2,)), torch.zeros((2,)),
        torch.zeros((2,)), torch.zeros((2,)), torch.zeros((2,)), torch.zeros((4, 4, 4)),
        torch.zeros((4, 4, 4)), torch.zeros((4, 3, 4)), torch.zeros((4, 4, 4)),
    )
    assert not launch_k13b_timeopt_status_copy_ac(
        torch.zeros((4,), dtype=torch.int8), z1, z1, zu, zu, zu, zu, z1, z1,
        zu, torch.zeros((4,), dtype=torch.int8), zi, zu, z1, z1, hi_thr=0.5, lo_thr=1.5,
    )
    assert not launch_k13c_val_masks_ac([z], [0], zu, zu, zu, zu, zu)

    # Verify Wave C CPU references
    w_out = torch.zeros((1, 6, 2))
    sph = torch.tensor([[[1.0, 1.0]], [[0.0, 0.0]], [[0.0, 0.0]]])
    g0 = torch.tensor([[[0.0, 0.0]], [[2.0, 2.0]], [[0.0, 0.0]]])
    ref_g1_link_wrench(
        sph, g0, torch.ones((2,)), g0, torch.ones((2,)),
        torch.tensor([-1, -1], dtype=torch.int32), torch.tensor([-1, -1], dtype=torch.int32),
        torch.zeros((3, 2)), torch.ones((2,)), torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), w_out,
        has_g0=True, has_g1=False, has_sp=False,
    )
    torch.testing.assert_close(w_out[0, 1], torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(w_out[0, 5], torch.tensor([2.0, 2.0]))

    # FK ref check: 90 deg rotation around Z on link 1
    ot = torch.zeros((24, 1))
    op = torch.zeros((7, 1))
    os_ = torch.zeros((3, 1, 1))
    ref_g1_fk_forward_soa(
        torch.tensor([[3.14159265 / 2.0]]),
        torch.tensor([-1, 0], dtype=torch.int32),
        torch.tensor([-1, 5], dtype=torch.int32),
        torch.tensor([-1, 0], dtype=torch.int32),
        torch.eye(3, 4).reshape(1, 12).repeat(2, 1),
        torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([[1.0, 0.0, 0.0]]),
        ot, op, os_,
    )
    torch.testing.assert_close(os_[:, 0, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-5, rtol=1e-5)

    # H4 pack_bmask ref check
    packed = torch.zeros((1, 3, 32))
    bmask = torch.zeros((8, 8), dtype=torch.int32)
    hcnt = torch.zeros((8,), dtype=torch.int32)
    ref_g1_h4_pack_bmask(
        torch.zeros((3, 2, 1)),
        torch.cat((torch.tensor([0.2]), torch.full((15,), -1.0), torch.tensor([0.2]), torch.full((15,), -1.0))),
        torch.cat((torch.tensor([0]), torch.full((15,), 2), torch.tensor([1]), torch.full((15,), 2))).to(torch.int32),
        torch.tensor([1], dtype=torch.int32),
        packed, bmask, hcnt, n_groups=2, nw=1, nw_al=8,
    )
    assert int(hcnt[0].item()) == 1 and int(bmask[0, 0].item()) == 1

    # K4 CHOMP L-BFGS ref check
    cand4 = torch.zeros((1, 2, 4))
    ref_k4_lbfgs_chomp(
        torch.zeros((1, 4)), torch.ones((1, 4)), torch.zeros((1, 4)), torch.zeros((1, 4)),
        torch.zeros((2, 1, 4)), torch.zeros((2, 1, 4)), torch.zeros((2, 1)),
        torch.zeros((1,), dtype=torch.int32), torch.zeros((1,), dtype=torch.int32),
        torch.ones((1,), dtype=torch.int32), torch.zeros((1,), dtype=torch.int32),
        torch.eye(2), torch.eye(2), torch.zeros((1, 4)), torch.tensor([1.0, 0.5]),
        torch.ones((1,)), torch.ones((4,)), cand4, 0.1, k_knots=2, j_dof=2,
    )
    torch.testing.assert_close(cand4[0, 0], torch.full((4,), -0.1))


def test_cpu_reference_self_consistency():
    torch.manual_seed(7)
    # 1. K7 Cholesky
    m = torch.randn((8, 12, 12)) * 0.2
    normal = m @ m.transpose(-1, -2) + torch.eye(12) * 2.0
    rhs = torch.randn((8, 12))
    out = torch.empty_like(rhs)
    ref_k7_chol(normal, rhs, out)
    res = (normal @ out.unsqueeze(-1)).squeeze(-1) - rhs
    assert float(res.abs().max().item()) < 1e-5

    # 2. K8 self-collision min-dist
    sph = torch.zeros((3, 4, 2))
    sph[0, 1, :] = 0.5
    sph[0, 2, :] = 2.0
    out_d = torch.empty((2,))
    ref_k8_self_min_dist_soa(
        sph,
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([0.2, 0.2]),
        torch.tensor([1, 1], dtype=torch.uint8),
        out_d,
    )
    torch.testing.assert_close(out_d, torch.tensor([0.3, 0.3]))

    # 3. L-BFGS dynamic backtrack vs commit
    B, M, D, M_LS = 2, 4, 8, 2
    q = torch.randn((B, D))
    grad = torch.randn((B, D))
    x0 = q - 0.1 * grad
    g0 = grad * 0.5
    s_buf = torch.zeros((M, B, D))
    y_buf = torch.zeros((M, B, D))
    rho_buf = torch.zeros((M, B))
    head = torch.zeros((B,), dtype=torch.int32)
    count = torch.zeros((B,), dtype=torch.int32)
    curv = torch.tensor([1, 1], dtype=torch.int32)
    ls_stat = torch.tensor([0, 5], dtype=torch.int32)
    direction = torch.ones((B, D))
    cand = torch.zeros((B, M_LS, D))
    ref_lbfgs_fused1_dyn(
        q, grad, x0, g0, s_buf, y_buf, rho_buf, head, count, curv, ls_stat, direction,
        torch.tensor([1.0, 0.5]), torch.ones((B,)), torch.ones((D,)), cand, 0.1,
    )
    assert int(count[0].item()) == 1 and int(count[1].item()) == 0
    torch.testing.assert_close(direction[1], torch.ones((D,)))

    # 4. K5c Wolfe + update_best
    sel_x, sel_g = torch.zeros((B, D)), torch.zeros((B, D))
    exp_x, exp_g = torch.zeros((B, D)), torch.zeros((B, D))
    sel_c, exp_c = torch.zeros((B,)), torch.zeros((B,))
    sel_idx = torch.zeros((B, M_LS), dtype=torch.int32)
    exp_idx = torch.zeros((B, M_LS), dtype=torch.int32)
    out_loc, out_st = torch.zeros((B,), dtype=torch.int32), torch.zeros((B,), dtype=torch.int32)
    out_cv, conv = torch.zeros((B,), dtype=torch.uint8), torch.zeros((B,), dtype=torch.uint8)
    best_c = torch.tensor([5.0, 5.0])
    best_q = torch.zeros((B, D))
    cur_it, best_it = torch.zeros((B,), dtype=torch.int32), torch.zeros((B,), dtype=torch.int32)
    step = -torch.ones((B, D))
    base_g = torch.ones((B, D))
    ref_k5c_wolfe_update_best(
        cand, torch.tensor([[1.0, 2.0], [9.0, 9.0]]), base_g.unsqueeze(1).expand(B, M_LS, D).clone(),
        step, q, torch.tensor([4.0, 4.0]), base_g, torch.tensor([1.0, 0.5]), torch.ones((B,)),
        sel_x, sel_c, sel_g, sel_idx, exp_x, exp_c, exp_g, exp_idx, out_loc, out_st, out_cv,
        best_c, best_q, cur_it, best_it, conv,
        c1=1e-4, c2=0.9, delta_th=1e-5, rel_th=1e-5, conv_iter=5,
    )
    assert int(out_st[0].item()) in (1, 2) and int(out_st[1].item()) == 5

    # 5. G1 Pose H1 + S23 + Cuboid Hoist smoke
    pose_soa = torch.zeros((7, 2))
    pose_soa[3, :] = 1.0
    gp = torch.zeros((1, 1, 1, 1, 3))
    gp[0, 0, 0, 0, 0] = 1.0
    gq = torch.tensor([[[[[1.0, 0.0, 0.0, 0.0]]]]])
    od, opd, ord_ = torch.zeros((2, 1, 2)), torch.zeros((2, 1)), torch.zeros((2, 1))
    ogidx = torch.zeros((2, 1), dtype=torch.int32)
    opg, org = torch.zeros((3, 2)), torch.zeros((4, 2))
    ref_g1_pose_h1_fused1d(
        pose_soa, gp, gq, torch.zeros((2,), dtype=torch.int32), torch.ones((2,), dtype=torch.int32),
        torch.tensor([1.0, 1.0]), torch.eye(3).reshape(1, 9), torch.eye(3).reshape(1, 9),
        torch.zeros((1, 2)), torch.zeros((1,), dtype=torch.int32),
        od, opd, ord_, ogidx, opg, org,
    )
    torch.testing.assert_close(opd, torch.ones((2, 1)))

    # S23 smoke
    sph_n3g = torch.zeros((1, 3, 32))
    rad_g16 = torch.full((32,), -1.0)
    rad_g16[0] = 0.2
    rad_g16[16] = 0.2
    sph_xyz = torch.zeros((3, 2, 1))
    od_s23 = torch.zeros((1,))
    hia, hib = torch.zeros((1,), dtype=torch.int32), torch.zeros((1,), dtype=torch.int32)
    hg_s23 = torch.zeros((3, 1))
    ref_g1_s23_opt40(
        sph_n3g, rad_g16, sph_xyz, torch.tensor([[1]], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32), torch.zeros((1, 8), dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.ones((1, 256), dtype=torch.uint8), torch.zeros((1, 256), dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
        torch.tensor([10.0]), od_s23, hia, hib, hg_s23,
        n_states=1, n_pairs=1, s_tot=2, n_groups=2, n_gp=1, nw_al=8, k_max=1,
    )
    torch.testing.assert_close(od_s23, torch.tensor([0.5 * 10.0 * (0.4**2)]))

    # Cuboid hoist smoke
    pack = torch.zeros((1, 1, 24))
    pack[0, 0, 0] = pack[0, 0, 4] = pack[0, 0, 8] = 1.0
    pack[0, 0, 12:15] = 0.5
    pack[0, 0, 15] = 1.0
    pack[0, 0, 16:22] = torch.tensor([-0.5, 0.5, -0.5, 0.5, -0.5, 0.5])
    oc_c = torch.zeros((1, 1))
    og_c = torch.zeros((3, 1, 1))
    ref_g1_cuboid_static_hoist(
        torch.zeros((3, 1, 1)), torch.tensor([0.1]), pack, torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32), torch.tensor([1.0]), torch.tensor([0.0]),
        torch.tensor([[-1]], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
        oc_c, og_c, b=1, mask_rows=1, h=1, s=1, o=1,
    )
    torch.testing.assert_close(oc_c, torch.tensor([[0.6]]))


def test_kopt_installer_runs_without_triton(monkeypatch):
    from ascend_motion.lbfgs_kopt import KERNEL_CATALOG, LbfgsKoptConfig, install_lbfgs_kopt

    monkeypatch.setitem(sys.modules, "triton", None)
    cfg = LbfgsKoptConfig(**{f"enable_{e['id']}": False for e in KERNEL_CATALOG})
    with install_lbfgs_kopt(cfg) as hits:
        assert not any(hits.values())


def test_rnea_v2fast_routes_to_hybrid_ac_when_cann_active(monkeypatch):
    monkeypatch.setenv("ASCEND_MOTION_NATIVE_CANN", "1")
    called = MagicMock()
    monkeypatch.setitem(
        sys.modules,
        "ascend_motion.humanoid_g1.rnea",
        SimpleNamespace(install_hybrid_ac=called),
    )
    from ascend_motion.kernels import triton_v2fast_rnea

    with triton_v2fast_rnea.install_s3_rnea_v090():
        pass
    called.assert_called_once()
