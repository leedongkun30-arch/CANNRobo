# SPDX-License-Identifier: Apache-2.0
"""CPU reference, dispatch and packaging checks for the AscendMotion port."""

from __future__ import annotations

import ast
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from ascend_motion import PACKAGE_ROOT, ensure_runtime_path
from ascend_motion.boost.m2_obb_deepsets import (
    OBBDeepSetsV2,
    build_interp_matrices,
    parse_obbs_and_feats_np,
)
from ascend_motion.boost.ultra_banded_gn import (
    build_2color_fd_perturbations,
    build_2color_owner_masks,
    build_smooth_diff2,
)
from ascend_motion.kernels.fast_seed_fitter import torch_fit_steps, torch_primitives
from ascend_motion.lbfgs_kopt import (
    KERNEL_CATALOG,
    LbfgsKoptConfig,
    install_lbfgs_kopt,
    kernels_hotpath,
    kernels_lbfgs,
    kernels_timeopt,
    kernels_wave4,
)


def test_ensure_runtime_path(monkeypatch):
    paths = [
        PACKAGE_ROOT / name
        for name in ("kernels", "kernels/fast_seed_fitter", "lbfgs_kopt", "boost")
    ]
    paths.append(PACKAGE_ROOT)
    expected = [str(path) for path in paths]
    monkeypatch.setattr(sys, "path", [s for s in sys.path if s not in expected])
    added = ensure_runtime_path()
    assert added == expected
    assert sys.path[: len(added)] == added[::-1]
    assert ensure_runtime_path() == []


def test_packed_irls_matches_banded_reference(monkeypatch):
    # The pinned fitter imports its siblings by their original top-level names.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    ensure_runtime_path()
    with patch.dict(sys.modules):
        for name in ("torch_fit_steps", "torch_primitives", "portable_seed_fitter", "packed_irls"):
            sys.modules.pop(name, None)
        from packed_irls import launch_packed_irls_kernel

    basis = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    states = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 8
    knots = torch.zeros(2, 3, 2)
    goal = states[:, -1].contiguous()
    args = (
        states,
        states / 4,
        states / 2,
        -states,
        states,
        states / 2,
        knots,
        goal,
        torch.ones(2),
        torch.ones(2),
        torch.ones(2),
        basis,
        -basis,
        basis,
        basis / 2,
        basis.T @ basis,
        torch.tensor([0.5, 1.0]),
        1,
        0.01,
        0.1,
        1.0,
        0.001,
    )
    expected, actual = torch.empty_like(knots), torch.empty_like(knots)
    torch_fit_steps.launch_solve_irls_kernel(*args, expected)
    launch_packed_irls_kernel(*args, actual)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(actual[:, -1], goal)


def test_kopt_defaults_and_wave4_flags():
    cfg = LbfgsKoptConfig()
    assert cfg.is_strictly_bit_exact() and cfg.enable_k14 and not cfg.enable_k4
    assert set(cfg.active_ids()) == {entry["id"] for entry in KERNEL_CATALOG if entry["bit_exact"]}
    env = {"KOPT_DISABLE": "k9, K11C, k13, k14f", "KOPT_ENABLE_K4": "1"}
    cfg = LbfgsKoptConfig.from_env(env)
    assert not cfg.is_strictly_bit_exact() and not cfg.enable_k9 and not cfg.enable_k13
    assert cfg.enable_k11 and cfg.is_subkey_disabled("k11c") and not cfg.is_subkey_disabled("k11a")
    assert cfg.enable_k14 and cfg.is_subkey_disabled("K14F")
    cfg = LbfgsKoptConfig.from_env(env, enable_k4=False, enable_k14=False)
    assert cfg.is_strictly_bit_exact() and "k14" not in cfg.active_ids()


def test_kernel_entry_points():
    for module, names in (
        (
            kernels_lbfgs,
            "_lbfgs_chomp_1kern_kernel _bspline_pack_ctrl_vec_kernel _k5c_wolfe_update_best_kernel",
        ),
        (
            kernels_hotpath,
            (
                "_k7_triton_gather_chol_kernel _exact_self_min_dist_soa_ub_kernel "
                "_k9_shortlist_score_kernel _k10_exact_obb_min_dist_soa_2d_kernel"
            ),
        ),
        (
            kernels_timeopt,
            (
                "_k11_required_dt_kernel _k11_accept_cand_kernel _k11_deriv_scale_pack_kernel "
                "_k11_irls_assemble_sys_kernel _k12_ik_rank_gather_kernel _k13a_init_fit_kernel "
                "_k13b_timeopt_status_copy_kernel _k13c_val_masks_kernel"
            ),
        ),
        (
            kernels_wave4,
            (
                "_k14a_octree_prune_packed_kernel _k14b_tool_pose_conv_err_kernel "
                "_k14c_l2_dist_kernel _k14d_sc_binary_kernel _k14f_cuboid_static_persist56_kernel"
            ),
        ),
    ):
        for name in names.split():
            assert callable(getattr(module, name))


def _only(*enabled):
    return LbfgsKoptConfig(**{f"enable_{e['id']}": e["id"] in enabled for e in KERNEL_CATALOG})


def test_installer_disabled(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace())
    with install_lbfgs_kopt(_only()) as hits:
        assert {"k1", "k3b_en", "k5c", "k8_soa", "k11_irls", "k13c", "k14f_st"} <= hits.keys()
        assert not any(hits.values())


def test_k1_k2_dispatch_thresholds_and_restoration(monkeypatch):
    # Record launches at the two cutovers without compiling or emulating device code.
    swept, collision = Mock(), Mock()
    sweep_launch, collision_launch = Mock(), Mock()
    cuboid = SimpleNamespace(_USE_STREAM_B_CUBOID=True, _launch_swept_2d_stream_b_or_base=swept)
    sparse = SimpleNamespace(
        launch_self_coll_sparse_sbh=collision,
        get_pair_rsum2=Mock(),
        _self_coll_sparse_vec_kernel={(17,): collision_launch},
    )
    stream = SimpleNamespace(_v2_cuboid_swept_sbh_persist56_kernel={(56,): sweep_launch})
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(cdiv=lambda n, d: -(-n // d)))
    monkeypatch.setitem(sys.modules, "triton_v2_cuboid", cuboid)
    monkeypatch.setitem(sys.modules, "stream_b_cuboid_kernels", stream)
    monkeypatch.setitem(sys.modules, "stream_a_selfcoll", sparse)
    with install_lbfgs_kopt(_only("k1", "k2")) as hits:
        for n in (319, 320):
            cuboid._launch_swept_2d_stream_b_or_base(
                *([None] * 12), n, 1, 1, 61, 2, False, False, False, 128, True
            )
        for n in (512, 513, 1121):
            sparse.launch_self_coll_sparse_sbh(*([None] * 10), n, 2, 61, 64, True)
        assert swept.call_count == 1 and collision.call_count == 2
        assert hits["k1"] == hits["k2"] == 1
        assert sweep_launch.call_args.kwargs["BLOCK_N"] == 256
        assert collision_launch.call_args.kwargs["BN"] == 32
    assert cuboid._launch_swept_2d_stream_b_or_base is swept
    assert sparse.launch_self_coll_sparse_sbh is collision


def test_k3a_k8_to_k10_fallback_preserves_geometry(monkeypatch):
    # Stand-ins supply the external planner entry points. Exercise the real installer.
    class FK:
        @staticmethod
        def forward(ctx, q, owner, *args):
            return owner._chain_kernels[0][(4,)](q, BLOCK=128)

    class Certifier:
        use_exact_obb = False
        eval_clearances_batch = None

        def _graph_body(self):
            return self.clearances

    class Shortlist:
        sc_cost = None

        def _graph_body(self):
            return self.candidates

    launch = Mock(side_effect=lambda q, **kw: q.sum(-1))
    original = {(8,): launch}
    owner = SimpleNamespace(_chain_kernels=[original])
    q = torch.ones(8, 64, 7)
    kin = SimpleNamespace(
        _TritonFKFunction=FK, _pose_soa_to_aos_kernel=None, _pack_spheres_from_sbh_kernel=None
    )
    self_dist = Mock()
    cert = SimpleNamespace(
        NPUBatchedLipschitzCertifier=Certifier, _triton_exact_self_min_dist_kernel={(1,): self_dist}
    )
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(cdiv=lambda n, d: -(-n // d)))
    monkeypatch.setitem(sys.modules, "triton_v2_kinematics", kin)
    monkeypatch.setitem(sys.modules, "npu_lipschitz_certifier", cert)
    monkeypatch.setitem(
        sys.modules, "npu_cubeplan", SimpleNamespace(CubePlanHomotopyShortlist=Shortlist)
    )
    shortlist, checker = Shortlist(), Certifier()
    shortlist.candidates, checker.clearances = q, q.sum(-1)
    with install_lbfgs_kopt(_only("k3a", "k8", "k9", "k10")) as hits:
        out = FK.forward(None, q, owner, False, False, False, False, None, None)
        assert torch.equal(out, checker.clearances) and hits["k3a"] == 1
        assert launch.call_args.kwargs["BLOCK"] == 64 and owner._chain_kernels[0] is original
        cert._triton_exact_self_min_dist_kernel[(1,)](q, None, None, None, out, 16)
        self_dist.assert_called_once()
        assert shortlist._graph_body() is q and checker._graph_body() is checker.clearances
        assert hits["k8_aos"] == hits["k8_soa"] == hits["k9_sl"] == hits["k10_obb"] == 0


def test_k5a_unsupported_spline_forwards_arguments(monkeypatch):
    pack = Mock()
    spline = SimpleNamespace(_bspline_pack_ctrl_kernel={(1,): pack})
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "triton_v2fast_bspline", spline)
    with install_lbfgs_kopt(_only("k5a")) as hits:
        for knots, support in ((65, 4), (4, 3)):
            spline._bspline_pack_ctrl_kernel[(1,)](K=knots, SUP=support)
            pack.assert_called_with(K=knots, SUP=support)
        assert hits["k5a"] == 0


def test_k7_cpu_fallback_matches_dense_solve(monkeypatch):
    def solve(normal, rhs, out, **kwargs):
        torch_fit_steps._solve_banded(normal, rhs)
        out.copy_(rhs)

    original = {(1,): solve}
    fitter = SimpleNamespace(_triton_small_cholesky_solve_kernel=original)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "triton_v2fast_fitter", fitter)
    dense = torch.tensor([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    band = torch.zeros(3, 6)
    band[:, 0] = dense.diag()
    band[1:, 1] = dense.diag(-1)
    rhs = torch.tensor([2.0, 3.0, -1.0])
    expected = torch.linalg.solve(dense, rhs)
    out = torch.empty_like(rhs)
    with install_lbfgs_kopt(_only("k7")) as hits:
        fitter._triton_small_cholesky_solve_kernel[(1,)](band, rhs, out, F=3)
        assert hits["k7"] == 0
        torch.testing.assert_close(out, expected)
    assert fitter._triton_small_cholesky_solve_kernel is original


def test_k11_required_dt_and_acceptance_reference():
    # One active constraint per lane, plus a non-finite entry absorbed by fmax.
    v, a, j = torch.zeros(3, 3, 2, 2)
    v[0, 1, 0], v[0, 0, 1] = -4.0, torch.nan
    a[1, 0, 1], j[2, 1, 0] = 9.0, -8.0
    dt = torch.empty(3)
    limits = torch.tensor([2.0, 1.0])
    torch_primitives.launch_required_dt_kernel(
        v, a, j, limits, limits, torch.ones(2), torch.tensor([0.5, 1.0, 2.0]), 0.25, dt
    )
    assert torch.equal(dt, torch.tensor([1.25, 3.75, 5.0]))
    current_dt = torch.tensor([2.0, 3.75, 4.0])
    current = [torch.zeros_like(v) for _ in range(4)]
    candidate = [torch.full_like(v, i) for i in range(1, 5)]
    torch_fit_steps.launch_accept_candidate_kernel(*candidate, dt, *current, current_dt)
    assert torch.equal(current_dt, torch.tensor([1.25, 3.75, 4.0]))
    for new, old in zip(candidate, current, strict=True):
        assert torch.equal(old[0], new[0]) and not old[1:].any()


def test_k12_cpu_ranking_uses_original_solver(monkeypatch):
    class Solver:
        action_dim = 2

        def _get_result_torch(self, result, metrics, num_seeds, return_seeds):
            return result[metrics.cost.argsort()[:return_seeds]]

    ik = SimpleNamespace(
        IKSolver=Solver,
        IKSolverResult=None,
        _parse_pose_convergence=None,
        JointState=None,
        RobotState=None,
        KinematicsState=None,
        ToolPose=None,
    )
    solver = SimpleNamespace(solver_ik=ik)
    src = SimpleNamespace(solver=solver)
    for name, module in (
        ("triton", SimpleNamespace()),
        ("curobo", SimpleNamespace(_src=src)),
        ("curobo._src", src),
        ("curobo._src.solver", solver),
        ("curobo._src.solver.solver_ik", ik),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    kin = SimpleNamespace(tool_poses=SimpleNamespace(tool_frames=["tool"]))
    metrics = SimpleNamespace(
        state=SimpleNamespace(cuda_robot_model_state=kin), cost=torch.tensor([3.0, 1.0, 2.0])
    )
    seeds = torch.arange(6, dtype=torch.float32).view(3, 2)
    with install_lbfgs_kopt(_only("k12")) as hits:
        assert torch.equal(Solver()._get_result_torch(seeds, metrics, 3, 2), seeds[[1, 2]])
        assert hits["k12_ik"] == 0


def test_k13a_initial_knots_and_residual():
    target = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    start, goal = target[:, 0].contiguous(), target[:, -1].contiguous()
    zero = torch.zeros_like(goal)
    fit = torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    c = torch.tensor([0.25, 0.5])
    residual, knots = torch.empty_like(target), torch.empty_like(target)
    torch_fit_steps.launch_initialize_fit_kernel(
        target, target / 2, start, zero, zero, zero, goal, fit, c, c, c, c, -c, residual, knots
    )
    assert torch.equal(knots[:, :2], fit @ target + c[:, None] * (start - goal)[:, None])
    assert torch.equal(knots[:, -1], goal)
    assert torch.equal(residual, target / 2)


def test_k13b_c_cpu_fallback_and_restoration(monkeypatch):
    finish = Mock(return_value=torch.tensor([True, False]))
    masks = Mock(return_value={"path_valid": torch.tensor([False, True])})
    post = SimpleNamespace(triton_timeopt_finish=finish)
    solver = SimpleNamespace(trajectory_validation_masks=masks)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "triton_v2fast_post_accel", post)
    monkeypatch.setitem(sys.modules, "curobo._src.solver", SimpleNamespace(solver_timeopt=solver))
    timer = SimpleNamespace(_path=torch.zeros(2, 1, 2, 3), _times=torch.zeros(2, 4))
    metrics = SimpleNamespace(
        state=SimpleNamespace(joint_state=SimpleNamespace(position=timer._path))
    )
    timing = torch.ones(2, 4)
    with install_lbfgs_kopt(_only("k13")) as hits:
        valid = post.triton_timeopt_finish(timer, timing, True, False, False, True)
        assert valid is finish.return_value
        assert solver.trajectory_validation_masks(metrics, valid) is masks.return_value
        finish.assert_called_once_with(timer, timing, True, False, False, True)
        masks.assert_called_once_with(metrics, valid)
        assert hits["k13b"] == hits["k13c"] == 0
    assert post.triton_timeopt_finish is finish and solver.trajectory_validation_masks is masks


def test_deepsets_batched_and_permuted_obstacles():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(0)
        model = OBBDeepSetsV2(hid=256, n_seeds=8, k_ctrl=4, dof=7).eval()
        assert sum(p.numel() for p in model.parameters()) == 168800
        obs, qg = torch.randn(4, 32, 7), torch.randn(4, 14)
        single = model(obs[0], qg[:1])
        batch = model(obs, qg)
        assert single.shape == (8, 4, 7) and batch.shape == (4, 8, 4, 7)
        torch.testing.assert_close(batch[0], single, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(model(obs.flip(1), qg), batch)


def test_obb_geometry_and_padding():
    pose = [1, 2, 3, 1, 0, 0, 0]
    scene = {
        "cuboid": [{"pose": pose, "dims": [2, 4, 6]}],
        "cylinder": [{"pose": pose, "radius": 0.5, "height": 4}],
    }
    rot, trans, half, enabled, features, count = parse_obbs_and_feats_np(scene, max_m=4)
    assert count == 2 and features.shape == (4, 7)
    np.testing.assert_array_equal(rot[0], np.eye(3))
    np.testing.assert_array_equal(trans[0], [-1, -2, -3])
    np.testing.assert_array_equal(half[:2], [[1, 2, 3], [0.5, 0.5, 2]])
    np.testing.assert_array_equal(enabled, [1, 1, 0, 0])
    np.testing.assert_array_equal(features[:, -1], enabled)
    assert not features[2:].any()


@pytest.mark.parametrize("k_ctrl", [1, 4, 7])
def test_banded_gn_second_difference(k_ctrl):
    d2, boundary = build_smooth_diff2(k_ctrl=k_ctrl, device="cpu")
    assert d2.shape == (k_ctrl, k_ctrl) and boundary.shape == (k_ctrl, 2)
    points = torch.arange((k_ctrl + 2) * 7, dtype=torch.float32).view(-1, 7).square()
    actual = d2 @ points[1:-1] + boundary @ points[[0, -1]]
    assert torch.equal(actual, torch.diff(points, n=2, dim=0))


def test_banded_gn_two_color_jacobian():
    k_ctrl, dof, horizon = 6, 7, 33
    interp, endpoints = build_interp_matrices(k_ctrl, horizon)
    torch.testing.assert_close(interp.sum(1) + endpoints.sum(1), torch.ones(horizon))
    owners = torch.stack(build_2color_owner_masks(interp))
    assert owners.shape == (2, horizon, k_ctrl) and (owners.sum(-1) <= 1).all()
    eps = 1e-3
    delta = build_2color_fd_perturbations(k_ctrl, dof, eps_fd=eps)
    assert delta.shape == (2 * dof, k_ctrl, dof)
    # Recover every knot/joint column of a linear residual from only two colors.
    weights = torch.arange(1, dof + 1, dtype=torch.float32)
    response = ((interp @ delta) @ weights / eps).reshape(2, dof, horizon)
    jacobian = torch.einsum("cdh,chk->hkd", response, owners)
    torch.testing.assert_close(jacobian, interp[..., None] * weights)


@pytest.mark.parametrize("subdir", ["kernels", "lbfgs_kopt", "boost"])
def test_runtime_sources_parse(subdir):
    files = list((PACKAGE_ROOT / subdir).rglob("*.py"))
    assert files
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_public_hygiene():
    private = re.compile(
        r"blue[A-Z]?\d+|a\d+-\d{3}\b|/(?:Users|dev/shm|workspace|data/home)/"
        r"|(?:123[.]60|203[.]156)[.]|model[a]rts|ascend[c]loud",
        re.IGNORECASE,
    )
    guide = PACKAGE_ROOT.parents[1] / "docs/lbfgs_bitexact_kernel_opt.md"
    targets = [guide, PACKAGE_ROOT / "__init__.py"]
    for subdir in ("kernels", "lbfgs_kopt", "boost"):
        targets.extend((PACKAGE_ROOT / subdir).rglob("*.py"))
    for path in targets:
        assert not private.search(path.read_text(encoding="utf-8")), path
