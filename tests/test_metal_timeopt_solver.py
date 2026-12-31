# SPDX-License-Identifier: Apache-2.0
"""TimeOpt 整步 Metal 融合与原有 MPS 算子序列的零容差对照。"""

import pytest
import torch
from test_pypto_timeopt import _iterate, _prepare, _solver_inputs

from cannrobo.backends.torch_ref import timeopt_solver as solver
from cannrobo.metal import timeopt as metal_timeopt

pytestmark = pytest.mark.skipif(not metal_timeopt.is_enabled(), reason="需要 MPS 与 Metal timeopt")


def _exact(a, b):
    torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0, equal_nan=True)


def test_solver_intermediates(monkeypatch):
    """首轮、后续迭代都核对各步的写入，尤其是会被下一步覆盖的 partials。"""
    outputs = {
        "assemble": (6, 7, 8),
        "factor_reduce": (3,),
        "affine": (5, 6),
        "correct_reduce": (3, 4),
        "bounds": (5, 6),
        "search_bounds": (1,),
        "search": (6,),
    }
    seen = set()
    launch = solver.launch

    def compare(name, grid, *args):
        if name not in outputs:
            return launch(name, grid, *args)
        reference = list(args)
        for i in outputs[name]:
            reference[i] = args[i].clone()
        with monkeypatch.context() as patch:
            patch.setattr(solver, "USE_METAL_SOLVER", False)
            launch(name, grid, *reference)
            assert solver.LAST_PATH == "torch"
        launch(name, grid, *args)
        assert solver.LAST_PATH == "metal"
        seen.add(name)
        for i in outputs[name]:
            _exact(args[i], reference[i])

    monkeypatch.setattr(solver, "launch", compare)
    data = _solver_inputs("mps")
    _prepare(data)
    for step in range(3):
        _iterate(data, step)
    assert seen == set(outputs)


@pytest.mark.parametrize("groups", [1, 2, 4, 8])
def test_search_masks(groups):
    """零步长、严格上界、非有限值、无效迭代和填充行，拒绝位在分组后不移位。"""
    b, tiles, points, dof = 3, 2, 64, 1
    meta = torch.zeros(128, 2, dtype=torch.int32)
    meta[:64, 1] = torch.arange(64)
    meta[64:, 0] = 3
    offsets = torch.zeros(tiles, dtype=torch.int32)
    basis = torch.full((3, points, 4), 0.25)
    rows = torch.zeros(4, b, 128, 4)
    rows[0, :, 0, 0] = 0.5
    rows[1, 1, 1, 0] = float("nan")
    rows[:, :, 64:] = float("nan")
    bounds = torch.ones(2, b, 128)
    state = torch.zeros(b, 336)
    state[:, 0] = 1
    state[:, 3] = 1
    state[:2, 6] = 1
    state[:, 16:20] = 1
    state[0, 176] = 4
    state[1, 3] = 0
    args = [x.to("mps") for x in (meta, offsets, basis, rows, bounds, state)]
    masks = torch.empty((b, tiles * groups), device="mps", dtype=torch.int32)
    solver.launch("search", 0, *args, masks, points, dof, b, tiles)
    expected = torch.tensor([[7, 0], [255, 0], [255, 255]])
    width = 8 // groups
    bits = ((1 << width) - 1) << (torch.arange(groups) * width)
    _exact(masks, (expected[..., None] & bits).reshape(b, -1).int())


def test_long_reductions():
    """一个支撑区间超过 32 个 tile，且总数超过 256，覆盖按 lane 跨步的两层累加。"""
    tiles = 309
    gen = torch.Generator().manual_seed(390)
    partials = torch.randn(2, tiles, 16, generator=gen).to("mps")
    offsets = torch.zeros(tiles, dtype=torch.int32, device="mps")
    starts = torch.full((30,), tiles, dtype=torch.int32)
    starts[0] = 0
    starts = starts.to("mps")
    state = torch.zeros(2, 336, device="mps")
    terms = torch.empty(2, 2, 32, device="mps")
    solver.launch("factor_reduce", 0, partials, offsets, starts, state, tiles)
    ref = torch.zeros_like(state)
    solver._kernel_factor_reduce(0, partials, offsets, starts, ref, tiles)
    _exact(state, ref)
    solver.launch("correct_reduce", 0, partials, offsets, starts, terms, state, tiles, 8191)
    ref_terms = torch.empty_like(terms)
    solver._kernel_correct_reduce(0, partials, offsets, starts, ref_terms, ref, tiles, 8191)
    _exact(terms, ref_terms)
    _exact(state, ref)


def test_dispatch_guard_and_layout(monkeypatch):
    """开关关闭后走 torch，开启时拒绝布局错误的缓冲区。"""
    state = torch.zeros(2, 336, device="mps")
    bounds = torch.ones(2, 2, 3, device="mps").transpose(1, 2)
    with pytest.raises(ValueError, match="连续"):
        solver.launch("search_bounds", 0, bounds, state, 3)
    with pytest.raises(ValueError, match="形状"):
        solver.launch("search_bounds", 0, bounds.contiguous(), state, 4)
    with pytest.raises(ValueError, match="float32"):
        solver.launch("search_bounds", 0, bounds.contiguous().half(), state, 3)
    monkeypatch.setenv("CANNROBO_METAL_TIMEOPT", "0")
    solver.launch("search_bounds", 0, bounds, state, 3)
    assert solver.LAST_PATH == "torch"
    _exact(state[:, 3:5], torch.full((2, 2), 0.995))
