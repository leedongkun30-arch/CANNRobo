# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the G1 host algorithms and Cert+ dispatch contracts."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

SRC = Path(__file__).absolute().parents[1] / "src" / "ascend_motion"
G1 = SRC / "humanoid_g1"


def _load(monkeypatch, path):
    """Load a local runtime module with its flat imports scoped to this test."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, module)
    spec.loader.exec_module(module)
    return module


def test_wave4_controls(monkeypatch):
    config = _load(monkeypatch, G1 / "wave4_opt.py").G1Wave4Config
    flags = {
        "WRENCH_LINK": "wrench_link",
        "VJP_BN512": "vjp_bn512",
        "LBFGS_DYN": "lbfgs_dyn",
        "POSE_FUSED1D": "pose_fused1d",
        "CUBOID_HOIST": "cuboid_hoist",
        "H4_BMASK": "h4_bmask",
        "H4_SMALLN_NOTOPK": "h4_smalln_notopk",
        "RNEA_VEC32": "rnea_vec32",
        "K8_AABB": "k8_aabb",
        "OPT34": "opt34_host_prm",
        "OPT38_PREFIX_CONN": "opt38_prefix_conn",
        "OPT39": "opt39_prm_fast",
        "OPT40_S23": "opt40_s23",
    }
    default = config.from_env({})
    assert (default.s23_grid, default.s23_grid_small) == (224, 112)
    for key, field in flags.items():
        assert getattr(default, f"enable_{field}")
        assert not getattr(config.from_env({f"G1_{key}": "0"}), f"enable_{field}")
    custom = config.from_env({"G1_S23_GRID": "112", "G1_S23_GRID_SMALL": "56"})
    assert (custom.s23_grid, custom.s23_grid_small) == (112, 56)


@pytest.mark.parametrize("fingers", [0, 5])
def test_branch_fk_store_ownership(monkeypatch, fingers):
    parents = list(range(-1, 10))
    for root, length in [(10, 7 + fingers)] * 2 + [(7, 6)] * 2:
        parents.append(root)
        parents.extend(range(len(parents) - 1, len(parents) + length - 2))
    parents.extend([7, 10, 10])
    fk = _load(monkeypatch, G1 / "fk_adapter.py")
    branches, stores = fk.partition_tree_into_fused_single_stage(
        parents, max_stage_depth=16, max_fused_links=32
    )
    seen = set()
    for branch, owned in zip(branches, stores, strict=True):
        assert owned.issubset(branch)
        assert seen.isdisjoint(owned)
        seen.update(owned)
    assert seen == set(range(len(parents)))
    counts = [len(owned) for owned in stores]
    assert max(counts) - min(counts) <= 10


@pytest.fixture
def prm(monkeypatch):
    kin = SimpleNamespace(SKIP_AOS_PRM_FEAS=False)
    monkeypatch.setitem(sys.modules, "triton_v2_kinematics", kin)

    class Planner:
        def _compute_sample_feasibility(self):
            return kin.SKIP_AOS_PRM_FEAS

        def _compute_sample_feasibility_with_env(self, check):
            return check(kin.SKIP_AOS_PRM_FEAS)

    base = "curobo._src.graph_planner"
    monkeypatch.setitem(
        sys.modules, f"{base}.graph_planner_prm", SimpleNamespace(PRMGraphPlanner=Planner)
    )
    monkeypatch.setenv("G1_OPT39_PRM_AOS", "1")
    monkeypatch.setenv("G1_OPT39_PRM_BUFSZ", "0")
    monkeypatch.setenv("G1_OPT39_LAZY_LC", "0")
    return _load(monkeypatch, G1 / "opt39_prm_fast.py"), Planner(), kin


def test_prm_skip_aos_restores_on_return_and_error(prm):
    opt, planner, kin = prm

    def fail(skip):
        assert skip
        raise RuntimeError("feasibility failed")

    with ExitStack() as stack:
        opt.install_opt39(stack)
        assert planner._compute_sample_feasibility()
        assert not kin.SKIP_AOS_PRM_FEAS
        with pytest.raises(RuntimeError, match="feasibility failed"):
            planner._compute_sample_feasibility_with_env(fail)
        assert not kin.SKIP_AOS_PRM_FEAS
        kin.SKIP_AOS_PRM_FEAS = True
        assert planner._compute_sample_feasibility()
        assert kin.SKIP_AOS_PRM_FEAS
        kin.SKIP_AOS_PRM_FEAS = False
    assert not planner._compute_sample_feasibility()


class _Connector:
    """Represent a point by row number and sample index on a unit grid."""

    action_dim = 2
    cspace_distance_weight = 1.0
    cspace_similarity_threshold = 1.0

    def __init__(self, feasible):
        self.feasible = feasible
        self.evaluated = 0
        size = feasible.shape[1]
        self.config = SimpleNamespace(steer_buffer_size=size, feasibility_buffer_size=2000)
        self._preallocated_idx_buffer = torch.arange(size)
        self._preallocated_steer_buffer = torch.arange(size, dtype=torch.float32)

    def connect(self, start, goal, **kwargs):
        return "fallback"

    def _validate_connection_inputs(self, start, goal, **kwargs):
        assert start.shape == goal.shape

    def _compute_steering_line_points(self, start, goal, **kwargs):
        return start[:, None, :] + self._preallocated_steer_buffer[:, None] * torch.tensor([0, 1])

    def _check_feasibility_fn(self, points):
        self.evaluated += len(points)
        rows, cols = points.round().long().T
        return self.feasible[rows, cols]


@pytest.mark.parametrize("lazy", [False, True], ids=["opt38", "opt39"])
@pytest.mark.parametrize(
    "batch,size,rate",
    [(200, 576, 0.03), (280, 320, 0.01), (64, 64, 0.25), (32, 16, 0), (16, 100, 1)],
)
def test_prefix_connector(monkeypatch, prm, lazy, batch, size, rate):
    feasible = np.random.default_rng(2026).random((batch, size)) >= rate
    feasible[0] = feasible[2] = True
    feasible[1, 0] = feasible[2, -1] = False
    # Force multiple slices even for the short case.
    connector = _Connector(torch.from_numpy(feasible))
    connector.config.feasibility_buffer_size = min(2000, batch * size // 2)
    api = SimpleNamespace(LinearConnector=_Connector, LinearConnectionResult=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "curobo._src.graph_planner.graph.connector_linear", api)
    start = torch.zeros((batch, 2))
    start[:, 0] = torch.arange(batch)
    goal = start + torch.tensor([0, size - 1])
    with ExitStack() as stack:
        if lazy:
            monkeypatch.setenv("G1_OPT39_LAZY_LC", "1")
            prm[0].install_opt39(stack)
        else:
            for flag in ("DYNAMO", "REC", "REJECT", "HALTON", "PRM_AOS_SKIP", "PRM_NODES"):
                monkeypatch.setenv(f"G1_OPT34_{flag}", "0")
            monkeypatch.setenv("G1_OPT34", "1")
            monkeypatch.setenv("G1_OPT37_TIMEOPT_GATE", "0")
            monkeypatch.setenv("G1_OPT38_PREFIX_CONN", "1")
            _load(monkeypatch, G1 / "opt34_host_prm.py").install_opt34(stack)
        actual = connector.connect(start, goal)
        assert connector.connect(start, goal, env_query_idx=0) == "fallback"
        if lazy:
            assert connector.connect(start, goal, cspace_resolution=0.5) == "fallback"
    reached = feasible.all(axis=1)
    last = np.maximum(0, np.where(reached, size, (~feasible).argmax(axis=1)) - 1)
    expected = start.clone()
    expected[:, 1] = (
        torch.from_numpy(last).float() / (size - 1) * (size - 1) if lazy else torch.from_numpy(last)
    )
    assert torch.equal(actual.endpoint, expected)
    np.testing.assert_array_equal(actual.reached.numpy(), reached)
    np.testing.assert_array_equal(actual.progressed.numpy(), last > 1)
    if batch == 200:
        assert connector.evaluated < 0.45 * batch * size


@pytest.fixture
def device_stubs(monkeypatch):
    # Capture kernel launches while running the real host-side dispatch on CPU.
    language = SimpleNamespace()
    triton = SimpleNamespace(
        jit=lambda fn: MagicMock(name=fn.__name__),
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
        cdiv=lambda a, b: (a + b - 1) // b,
        language=language,
    )
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())


@pytest.mark.usefixtures("device_stubs")
@pytest.mark.parametrize("spheres,grid", [(400, 112), (674, 224)])
@pytest.mark.parametrize(
    "skip,grad,early", [(True, False, True), (True, True, False), (False, False, False)]
)
def test_s23_dispatch(monkeypatch, prm, spheres, grid, skip, grad, early):
    prm[2].SKIP_AOS_PRM_FEAS = skip
    for key in (
        "S23_GRID",
        "S23_KCHUNK",
        "OPT40_S23",
        "OPT40_BIN",
        "OPT40_FDK",
        "OPT40_K4",
        "H4_KTOP",
        "H4_BMASK",
    ):
        monkeypatch.delenv(f"G1_{key}", raising=False)
    h4 = _load(monkeypatch, G1 / "h4_collision_soa.py")
    kernel = _load(monkeypatch, G1 / "s23_opt40.py")._self_s23_opt40_kernel
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    torch.npu.current_stream.return_value.npu_stream = 1
    monkeypatch.setattr(h4, "_get_bmask_compact_lib", MagicMock())
    pairs = torch.arange(544)
    plan = [pairs] * 18
    plan[9], plan[11], plan[12] = 32, 32, len(pairs)
    mod = MagicMock()
    mod._get_self_topk_meta.return_value = (None, None, None, True, 128)
    mod._get_self_sent_pad.return_value = pairs
    buf = torch.zeros(256)
    h4.run_direct_soa(mod, buf, buf, buf, buf, pairs, plan, buf, buf, buf, buf, 256, spheres, grad)
    kernel.__getitem__.assert_called_once_with((grid,))
    options = kernel.__getitem__.return_value.call_args.kwargs
    assert options["FAST_DIRECT_K"] == 2
    assert options["USE_K4_FAST"]
    assert options["BINARY_EARLY"] is early
    assert options["COMPUTE_GRAD"] is grad


@pytest.mark.usefixtures("device_stubs")
def test_certplus_planner_imports_and_chomp(monkeypatch):
    planner = SRC / "planner"
    _load(monkeypatch, planner / "npu_stage2_algorithms.py")
    stage3 = _load(monkeypatch, planner / "npu_stage3_trajopt_algorithms.py")
    cube = _load(monkeypatch, planner / "npu_cubeplan.py")
    cert = _load(monkeypatch, planner / "npu_lipschitz_certifier.py")
    assert callable(cube.install_cubeplan)
    assert callable(cert.install_lipschitz_certification)
    lean = _load(monkeypatch, SRC / "phase9" / "chomp_lean.py")
    inv, metric = lean.build_chomp_bspline_metric(29)
    ref_inv, ref_metric = stage3.build_chomp_bspline_metric(29)
    assert torch.equal(inv, ref_inv)
    assert torch.equal(metric, ref_metric)
    torch.testing.assert_close(inv @ metric, torch.eye(29), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("directory", ["planner", "phase9", "humanoid_g1"])
def test_runtime_sources(directory):
    root = SRC / directory
    sources = [p for p in root.rglob("*.py") if not p.name.startswith("._")]
    assert sources
    private = re.compile(
        r"/(?:Users|dev/shm)/|(?:123\.60|203\.156)\.|blue[a-z]\d+|a\d-\d{3}|(?:model|ascend)(?:arts|cloud)",
        re.IGNORECASE,
    )
    for path in [*sources, *root.rglob("*.cpp"), *root.rglob("*.sh")]:
        if path.name.startswith("._"):
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".py":
            ast.parse(text, filename=str(path))
        assert not private.search(text), path
    if root == G1:
        assert "call_bmask_compact_ac" in (G1 / "bmask_compact_ac.cpp").read_text(encoding="utf-8")
