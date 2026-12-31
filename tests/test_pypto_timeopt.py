# SPDX-License-Identifier: Apache-2.0
"""timeopt 重定时的 PyPTO-Pro kernel 专项测试（求解器迭代的 10 个 kernel + 采样）。

参考值是**纯 CPU torch**：同一份输入、同一个 ``backends/torch_ref`` 实现跑在
``torch.device("cpu")`` 上（不 import torch_npu），所以"参考"和"被测"只差执行路径。
阈值硬编码在本文件里，不从环境变量或 fixture 取，也不按失败情况放宽。

**规模是真实规模**：``points = 576``、``dof = 7``、``batch = 4``、32 个时间律控制、
87 个 tile（5568 条记录），与 golden 里 franka pose 规划的那次求解同形状。
求解器是迭代的，所以 :func:`test_solver_iterations_match_cpu` **跑满 12 轮**——
PyPTO 的静默错误是 1/1000 量级的，而且 SIMT 的无符号 index 回绕只在"跨过 0 的那些项"
上出错，小样本/少轮次很容易全绿。

没有 npu 时整组 skip，原因是**硬件条件**而不是实现缺陷；
:func:`test_source_hashes_are_registered_and_fresh` 不挂硬件标记，任何机器上都跑。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

#: 前向输出的容差（golden 用的那一档），留了一个数量级余量。
ATOL = 1e-5
RTOL = 1e-4

#: 采样 kernel 的容差：``progress`` 与关节状态都在这一档内。
SAMPLE_ATOL = 1e-4
SAMPLE_RTOL = 1e-3

#: 真实规模（与 golden/franka_v8b 的 timeopt 求解一致）。
POINTS = 576
DOF = 7
BATCH = 4
CONTROLS = 32
DURATION_POINTS = 512
RECORDS_PER_TILE = 64
ITERATIONS = 12

#: 没装 torch_npu 的机器上 ``torch.device("npu:0")`` 在导入期就抛，所以设备一律用字符串。
NPU = "npu:0"


def _npu_available() -> bool:
    """npu 后端 + PyPTO-Pro 是否都可用。"""
    from cannrobo import pypto

    return pypto.is_available()


requires_npu = pytest.mark.skipif(
    not _npu_available(),
    reason="硬件条件：需要 Ascend NPU（torch_npu 可用）且能导入 pypto_pro",
)


# --------------------------------------------------------------------------------------
# 输入工厂（固定 seed，自带在本文件里）
# --------------------------------------------------------------------------------------


def _cubic_basis_table(points: int, spans_t: int) -> np.ndarray:
    """均匀三次 B 样条的局部基函数及一、二阶导，形状 ``(3, points, 4)``。

    用真实的基函数（非负、每点四项和为 1）而不是随机数：``x = scale * Σ N_k y_k`` 必须
    为正，否则 ``sqrt`` 全是 NaN，整个测试只会覆盖退化分支。
    """
    grid = np.linspace(0.0, 1.0, points, dtype=np.float64)
    coordinate = grid * spans_t
    first = np.clip(coordinate.astype(np.int64), 0, spans_t - 4)
    u = coordinate - first
    one = 1.0 - u
    position = np.stack(
        [
            one**3 / 6.0,
            (3.0 * u**3 - 6.0 * u**2 + 4.0) / 6.0,
            (-3.0 * u**3 + 3.0 * u**2 + 3.0 * u + 1.0) / 6.0,
            u**3 / 6.0,
        ],
        axis=-1,
    )
    velocity = np.stack(
        [
            -3.0 * one**2 / 6.0,
            (9.0 * u**2 - 12.0 * u) / 6.0,
            (-9.0 * u**2 + 6.0 * u + 3.0) / 6.0,
            3.0 * u**2 / 6.0,
        ],
        axis=-1,
    ) * float(spans_t)
    acceleration = (
        np.stack(
            [
                6.0 * one / 6.0,
                (18.0 * u - 12.0) / 6.0,
                (-18.0 * u + 6.0) / 6.0,
                6.0 * u / 6.0,
            ],
            axis=-1,
        )
        * float(spans_t) ** 2
    )
    return np.stack([position, velocity, acceleration]).astype(np.float32), first.astype(np.int32)


def _record_layout(point_first: np.ndarray, dof: int, duration_points: int):
    """复刻 host 侧的 tile 布局：``(meta, offsets, starts, tiles)``。

    与 ``TimeOptSolver.__init__`` 同样的规则：按"共用同一个支撑区间"把记录分到 tile 里，
    每个 tile 补齐到 64 条（补的是 PADDING 记录）。上游那段代码要导入上游模块，
    容器里 import 不动，所以这里按同样的语义重建。
    """
    count = len(point_first) * dof
    types = np.r_[
        np.zeros(count, dtype=np.int32),
        np.full(CONTROLS, 1, dtype=np.int32),
        np.full(duration_points, 2, dtype=np.int32),
    ]
    items = np.r_[np.arange(count), np.arange(CONTROLS), np.arange(duration_points)].astype(
        np.int32
    )
    support = np.r_[
        np.repeat(point_first, dof),
        np.minimum(np.arange(CONTROLS), CONTROLS - 4),
        point_first[:duration_points],
    ]
    metadata, offsets, starts = [], [], [0]
    for span in range(CONTROLS - 3):
        ids = np.flatnonzero(support == span)
        padded = ((len(ids) + RECORDS_PER_TILE - 1) // RECORDS_PER_TILE) * RECORDS_PER_TILE
        tile = np.zeros((padded, 2), dtype=np.int32)
        tile[:, 0] = 3
        tile[: len(ids), 0] = types[ids]
        tile[: len(ids), 1] = items[ids]
        metadata.append(tile)
        offsets.extend([span] * (padded // RECORDS_PER_TILE))
        starts.append(len(offsets))
    return (
        np.concatenate(metadata),
        np.asarray(offsets, dtype=np.int32),
        np.asarray(starts, dtype=np.int32),
        len(offsets),
    )


def _solver_inputs(device: str, seed: int = 20261115) -> dict:
    """造一套真实规模的求解器输入与全部中间 buffer（固定 seed）。"""
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    basis_np, point_first_np = _cubic_basis_table(POINTS, CONTROLS - 3)
    meta_np, offsets_np, starts_np, tiles = _record_layout(point_first_np, DOF, DURATION_POINTS)
    size = tiles * RECORDS_PER_TILE
    seed_tiles = (POINTS * DOF + 255) // 256

    # 空间路径对进度的导数：幅值选成"关节限大约刚好能满足"，这样 slack 有正有负地贴着边界，
    # 障碍项的权重跨好几个数量级——这正是 kernel 里最容易暴露舍入差异的工况。
    path = torch.empty(4, BATCH, POINTS, DOF)
    path[0] = randn(BATCH, POINTS, DOF)
    path[1] = 0.8 * randn(BATCH, POINTS, DOF)
    path[2] = 0.5 * randn(BATCH, POINTS, DOF)
    path[3] = 0.3 * randn(BATCH, POINTS, DOF)
    torque = 0.2 * randn(BATCH, 3, POINTS, DOF)

    inputs = {
        "meta": torch.from_numpy(meta_np),
        "offsets": torch.from_numpy(offsets_np),
        "starts": torch.from_numpy(starts_np),
        "basis": torch.from_numpy(basis_np),
        "point_first": torch.from_numpy(point_first_np),
        "path": path,
        "torque": torque,
        "vlim": torch.full((DOF,), 1.5),
        "alim": torch.full((DOF,), 3.0),
        "jlim": torch.full((DOF,), 20.0),
        "lower": torch.full((DOF,), -40.0),
        "upper": torch.full((DOF,), 40.0),
        "seed_bounds": torch.empty(BATCH, seed_tiles, 3),
        "reference_speed": torch.zeros(BATCH, 2),
        "state": torch.zeros(BATCH, 336),
        "rows": torch.zeros(4, BATCH, size, 4),
        "bounds": torch.zeros(2, BATCH, size),
        "jacobian": torch.zeros(BATCH, size, 4),
        "row_state": torch.zeros(4, 7, BATCH, size),
        "partials": torch.zeros(BATCH, tiles, 16),
        "terms": torch.zeros(BATCH, 2, CONTROLS),
        "step_bounds": torch.zeros(BATCH, tiles, 2),
        "masks": torch.zeros(BATCH, tiles * 4, dtype=torch.int32),
        "output": torch.zeros(BATCH, CONTROLS),
        "feasible": torch.zeros(BATCH, dtype=torch.bool),
        "numerical": torch.zeros(BATCH, dtype=torch.bool),
        "uniform": torch.zeros(BATCH),
    }
    # 种子区间：hi > lo > 0 且有限，让 fused_seed 给出可行种子。
    inputs["seed_bounds"][:, :, 0] = 2.0
    inputs["seed_bounds"][:, :, 1] = 0.5
    inputs["seed_bounds"][:, :, 2] = 1.0
    moved = {k: v.to(device).contiguous() for k, v in inputs.items()}
    moved["tiles"] = tiles
    moved["size"] = size
    moved["seed_tiles"] = seed_tiles
    moved["constraints"] = 7 * POINTS * DOF + CONTROLS
    return moved


def _prepare(data: dict) -> None:
    """``prepare``：初始化时间律与每条记录的线性约束行（这个 kernel 还是 torch 实现）。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    grid = 0
    solver.launch(
        "prepare",
        grid,
        data["meta"],
        data["offsets"],
        data["basis"],
        data["path"],
        data["torque"],
        data["vlim"],
        data["alim"],
        data["jlim"],
        data["lower"],
        data["upper"],
        data["seed_bounds"],
        data["reference_speed"],
        data["state"],
        data["feasible"],
        data["numerical"],
        data["uniform"],
        data["rows"],
        data["bounds"],
        POINTS,
        DOF,
        BATCH,
        data["tiles"],
        data["seed_tiles"],
    )


def _iterate(data: dict, iteration: int) -> None:
    """一轮完整的预测 / 校正 / 线搜索（10 个 kernel），全部原地写 ``data``。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    grid = 0
    solver.launch(
        "assemble",
        grid,
        data["meta"],
        data["offsets"],
        data["basis"],
        data["rows"],
        data["bounds"],
        data["state"],
        data["row_state"],
        data["jacobian"],
        data["partials"],
        POINTS,
        DURATION_POINTS,
        DOF,
        BATCH,
        data["tiles"],
        int(iteration == 0),
    )
    solver.launch(
        "factor_reduce",
        grid,
        data["partials"],
        data["offsets"],
        data["starts"],
        data["state"],
        data["tiles"],
    )
    solver.launch("factor", grid, data["state"], data["numerical"])
    solver.launch(
        "affine",
        grid,
        data["meta"],
        data["offsets"],
        data["rows"],
        data["jacobian"],
        data["state"],
        data["row_state"],
        data["partials"],
        BATCH,
        data["tiles"],
    )
    solver.launch(
        "correct_reduce",
        grid,
        data["partials"],
        data["offsets"],
        data["starts"],
        data["terms"],
        data["state"],
        data["tiles"],
        data["constraints"],
    )
    solver.launch("correct", grid, data["terms"], data["state"], data["numerical"])
    solver.launch(
        "bounds",
        grid,
        data["meta"],
        data["offsets"],
        data["rows"],
        data["jacobian"],
        data["state"],
        data["row_state"],
        data["step_bounds"],
        BATCH,
        data["tiles"],
    )
    solver.launch("search_bounds", grid, data["step_bounds"], data["state"], data["tiles"])
    solver.launch(
        "search",
        grid,
        data["meta"],
        data["offsets"],
        data["basis"],
        data["rows"],
        data["bounds"],
        data["state"],
        data["masks"],
        POINTS,
        DOF,
        BATCH,
        data["tiles"],
    )
    solver.launch(
        "accept",
        grid,
        data["masks"],
        data["basis"],
        data["point_first"],
        data["state"],
        data["output"],
        data["masks"].shape[1],
        DURATION_POINTS,
    )


def _worst(actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float) -> float:
    """最大 ``误差 / (atol + rtol*|参考|)``；NaN 位置不一致直接返回 inf。"""
    a = actual.detach().to("cpu", torch.float32)
    e = expected.detach().to("cpu", torch.float32)
    if bool((torch.isnan(a) != torch.isnan(e)).any()):
        return float("inf")
    a = torch.nan_to_num(a, nan=0.0, posinf=1e30, neginf=-1e30)
    e = torch.nan_to_num(e, nan=0.0, posinf=1e30, neginf=-1e30)
    if a.numel() == 0:
        return 0.0
    return float(((a - e).abs() / (atol + rtol * e.abs())).max())


# --------------------------------------------------------------------------------------
# 源码哈希（不挂硬件标记：陈旧登记不能漏到板上才发现）
# --------------------------------------------------------------------------------------

#: 本组算子注册的 kernel 名。
KERNEL_NAMES = (
    "timeopt_assemble",
    "timeopt_affine",
    "timeopt_bounds",
    "timeopt_factor_reduce",
    "timeopt_factor",
    "timeopt_correct",
    "timeopt_correct_reduce",
    "timeopt_search_bounds",
    "timeopt_search",
    "timeopt_accept",
    "timeopt_sample",
)


def test_source_hashes_are_registered_and_fresh() -> None:
    """每个 kernel 的源码哈希都登记过且与实际一致（构建缓存按 kernel 名做 key）。"""
    import importlib

    from cannrobo import pypto

    for name in KERNEL_NAMES:
        importlib.import_module(f"cannrobo.pypto.{name}")
        assert name in pypto.REGISTRY, f"{name} 没有注册"
        pypto.assert_fresh(name)


def test_kernel_names_cover_the_dispatch_table() -> None:
    """``timeopt.kernel_names()`` 与模块表一致，分派不会指向不存在的模块。"""
    import importlib

    from cannrobo.pypto import timeopt

    for name in timeopt.kernel_names():
        module = importlib.import_module(f"cannrobo.pypto.{timeopt._MODULES[name]}")
        assert callable(module.launch), f"{name} 的模块没有 launch"


# --------------------------------------------------------------------------------------
# 求解器：12 轮完整迭代
# --------------------------------------------------------------------------------------


@requires_npu
def test_factor_reduce_long_and_empty_spans() -> None:
    """首尾区间、空区间、跨 32 lane 的抵消和最后一个 tile 的无效标记。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    offsets = torch.tensor([0] * 67 + [1] * 3 + [25] + [28] * 238, dtype=torch.int32)
    tiles = offsets.numel()
    starts = torch.searchsorted(offsets, torch.arange(30, dtype=torch.int32), out_int32=True)
    gen = torch.Generator().manual_seed(390)
    partials = torch.randn(2, tiles, 16, generator=gen)
    partials[:, :, 15] = 0
    partials[1, -1, 15] = 1
    partials[:, 0, 0] = 1e8
    partials[:, 32, 0] = -1e8
    state = torch.randn(2, 336, generator=gen)
    actual = state.to(NPU)
    baseline = actual.clone()
    inputs = (partials.to(NPU), offsets.to(NPU), starts.to(NPU))
    solver._kernel_factor_reduce(0, partials, offsets, starts, state, tiles)
    solver._kernel_factor_reduce(0, *inputs, baseline, tiles)
    solver.launch("factor_reduce", 0, *inputs, actual, tiles)
    assert solver.LAST_PATH == "pypto"
    torch.testing.assert_close(actual.cpu(), state, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), baseline.cpu(), rtol=0, atol=0)


@requires_npu
def test_search_bounds_nonfinite_and_tail() -> None:
    """覆盖整列 NaN、无穷、零、封顶和 256 个 tile 之后才出现的最小值。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    tiles = 257
    bounds = torch.full((4, tiles, 2), torch.nan)
    bounds[0, 0] = torch.tensor([torch.inf, -torch.inf])
    bounds[1, 0] = torch.tensor([1.0, 1.1])
    bounds[1, -1, 0] = 0.125
    bounds[2, 16] = torch.tensor([0.0, 0.75])
    state = torch.full((4, 336), -7.0)
    actual = state.to(NPU)
    baseline = actual.clone()
    device_bounds = bounds.to(NPU)
    solver._kernel_search_bounds(0, bounds, state, tiles)
    solver._kernel_search_bounds(0, device_bounds, baseline, tiles)
    solver.launch("search_bounds", 0, device_bounds, actual, tiles)
    assert solver.LAST_PATH == "pypto"
    torch.testing.assert_close(actual.cpu(), state, rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), baseline.cpu(), rtol=0, atol=0)


@requires_npu
def test_bounds_partial_block_and_late_minima() -> None:
    """超过一轮 grid 且尾部未填满 block，最小值分散在不同线程，空 tile 保持无穷。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    batch, tiles = 3, 173
    size = tiles * RECORDS_PER_TILE
    meta = torch.zeros(size, 2, dtype=torch.int32)
    meta[:64, 0] = 3
    meta[64:128, 0] = 1
    offsets = torch.arange(tiles, dtype=torch.int32) % 29
    rows = torch.zeros(4, batch, size, 4)
    rows[0, :, 63::64, 0] = 8.0
    jacobian = torch.zeros(batch, size, 4)
    state = torch.zeros(batch, 336)
    state[:, 176:208] = 1.0
    row_state = torch.ones(4, 7, batch, size)
    row_state[2, 0, :, 32::64] = 15.0
    row_state[3] = -9.0
    expected = torch.empty(batch, tiles, 2)
    inputs = (meta, offsets, rows, jacobian, state, row_state)
    args = [v.to(NPU) for v in inputs]
    actual = torch.empty_like(expected, device=NPU)
    solver._kernel_bounds(0, *inputs, expected, batch, tiles)
    solver.launch("bounds", 0, *args, actual, batch, tiles)
    assert solver.LAST_PATH == "pypto"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(args[-1].cpu(), row_state, rtol=0, atol=0)


@requires_npu
@pytest.mark.parametrize("groups", [1, 2, 4, 8])
def test_search_shared_candidates(groups: int) -> None:
    """最后一条记录刚好触及严格上界。乘加若被收缩，第一个候选会错误通过。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    batch, tiles = 3, 5
    size = tiles * RECORDS_PER_TILE
    meta = torch.zeros(size, 2, dtype=torch.int32)
    meta[:, 0] = 3
    meta[63::64, 0] = 1
    offsets = torch.zeros(tiles, dtype=torch.int32)
    basis = torch.ones(3, 1, 4)
    rows = torch.zeros(4, batch, size, 4)
    rows[0, :, :, 0] = 1.0
    bounds = torch.ones(2, batch, size)
    state = torch.zeros(batch, 336)
    state[:2, 6] = 1
    state[:, 16] = -1.0
    state[:, 3] = 1.0 + 2**-13
    state[:, 176] = 1.0 - 2**-13
    state[1, 176] = 4.0
    expected = torch.empty(batch, tiles * groups, dtype=torch.int32)
    actual = torch.empty_like(expected, device=NPU)
    inputs = (meta, offsets, basis, rows, bounds, state)
    solver._kernel_search(0, *inputs, expected, 1, 1, batch, tiles)
    assert expected[0, 0] == 1
    solver.launch("search", 0, *(v.to(NPU) for v in inputs), actual, 1, 1, batch, tiles)
    assert solver.LAST_PATH == "pypto"
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@requires_npu
@pytest.mark.parametrize(("mask_count", "points"), [(3, 7), (67, 37)])
def test_accept_partial_warp_and_rejected_steps(mask_count: int, points: int) -> None:
    """跨步聚合掩码，覆盖短输入、尾部、全部拒绝、无效迭代和不改善的代价。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    batch = 67
    masks = torch.zeros(batch, mask_count, dtype=torch.int32)
    masks[1::3, 0] = 1
    masks[1::3, -1] = 126
    masks[2::3, -1] = 255
    basis = torch.full((3, points, 4), 0.25)
    first = torch.arange(points, dtype=torch.int32) % 29
    state = torch.zeros(batch, 336)
    state[:, 0] = 2
    state[:, 2] = 100
    state[3::5, 2] = 0
    state[:, 3] = 1.0 + 2**-13
    state[:, 6] = 1
    state[4::5, 6] = 0
    state[:, 16:48] = 1
    state[:, 176:208] = 0.5
    state[:, 16] = -1.0
    state[:, 176] = 1.0 - 2**-13
    output = torch.empty(batch, 32)
    inputs = (masks, basis, first, state, output)
    args = [v.to(NPU) for v in inputs]
    solver._kernel_accept(0, *inputs, mask_count, points)
    solver.launch("accept", 0, *args, mask_count, points)
    assert solver.LAST_PATH == "pypto"
    actual = args[3].cpu()
    torch.testing.assert_close(actual[:, 2], state[:, 2], atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(actual[:, 3:], state[:, 3:], rtol=0, atol=0)
    torch.testing.assert_close(args[4].cpu(), output, rtol=0, atol=0)


@requires_npu
def test_solver_iterations_match_cpu() -> None:
    """12 轮完整迭代后，npu+PyPTO 的全部 buffer 与纯 CPU torch 一致。

    每一轮都比，这样第一次出现偏差的轮次会被直接点出来（迭代求解器的静默错误往往
    要几百次调用才显形，逐轮比对是最便宜的放大镜）。
    """
    from cannrobo.backends.torch_ref import timeopt_solver as solver
    from cannrobo.pypto import timeopt as pypto_timeopt

    fields = ("state", "output", "rows", "bounds", "jacobian", "row_state", "partials", "terms")
    worst = {name: 0.0 for name in fields}
    before = dict(pypto_timeopt.STATS)
    solver.USE_PYPTO = False
    reference = _solver_inputs("cpu")
    _prepare(reference)
    solver.USE_PYPTO = True
    actual = _solver_inputs(NPU)
    _prepare(actual)
    for iteration in range(ITERATIONS):
        solver.USE_PYPTO = False
        _iterate(reference, iteration)
        solver.USE_PYPTO = True
        _iterate(actual, iteration)
        for name in fields:
            ratio = _worst(actual[name], reference[name], ATOL, RTOL)
            worst[name] = max(worst[name], ratio)
            assert ratio <= 1.0, (
                f"第 {iteration + 1} 轮 {name} 超出容差：最大 误差/容差 = {ratio:.3f}"
            )
        assert bool((actual["masks"].cpu() == reference["masks"]).all()), (
            f"第 {iteration + 1} 轮线搜索掩码（int32）不是逐元素相等"
        )
    print(f"12 轮后各 buffer 的最大 误差/容差：{ {k: round(v, 4) for k, v in worst.items()} }")

    launched = {k: v - before[k] for k, v in pypto_timeopt.STATS.items() if v != before[k]}
    expected = ITERATIONS
    assert launched == {
        "assemble": expected,
        "affine": expected,
        "bounds": expected,
        "factor_reduce": expected,
        "factor": expected,
        "correct": expected,
        "correct_reduce": expected,
        "search_bounds": expected,
        "search": expected,
        "accept": expected,
    }, f"启动次数不对（确认确实走了 PyPTO 而不是悄悄回退）：{launched}"


@requires_npu
def test_solver_torch_on_npu_reference() -> None:
    """同一个 ``torch_ref`` 跑在 npu 上的误差，用来分离"kernel 的误差"和"npu fp32 的误差"。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    solver.USE_PYPTO = False
    reference = _solver_inputs("cpu")
    fallback = _solver_inputs(NPU)
    _prepare(reference)
    _prepare(fallback)
    for iteration in range(ITERATIONS):
        _iterate(reference, iteration)
        _iterate(fallback, iteration)
    solver.USE_PYPTO = True
    ratios = {
        name: round(_worst(fallback[name], reference[name], ATOL, RTOL), 4)
        for name in ("state", "output", "partials")
    }
    print(f"torch@npu（USE_PYPTO=False）的最大 误差/容差：{ratios}")
    assert ratios["output"] <= 1.0


@requires_npu
def test_solver_dispatch_can_be_disabled() -> None:
    """``USE_PYPTO = False`` 时 npu 上一次 PyPTO 都不启动（A/B 开关有效）。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver
    from cannrobo.pypto import timeopt as pypto_timeopt

    before = dict(pypto_timeopt.STATS)
    solver.USE_PYPTO = False
    try:
        data = _solver_inputs(NPU)
        _prepare(data)
        _iterate(data, 0)
    finally:
        solver.USE_PYPTO = True
    assert dict(pypto_timeopt.STATS) == before
    assert solver.LAST_PATH == "torch"


@requires_npu
def test_solver_rejects_non_contiguous_buffer() -> None:
    """非连续 buffer 直接抛错，不静默拷贝、不静默回退。"""
    from cannrobo.pypto import timeopt_assemble

    data = _solver_inputs(NPU)
    _prepare(data)
    _iterate(data, 0)
    # 形状对、但步长不对：从更宽的 buffer 上切一刀（transpose 会连形状一起变，
    # 那样先撞上形状校验，测不到连续性这条）。
    broken = torch.zeros(BATCH, data["tiles"], 32, device=NPU)[:, :, :16]
    with pytest.raises(RuntimeError, match="连续"):
        timeopt_assemble.launch(
            data["meta"],
            data["offsets"],
            data["basis"],
            data["rows"],
            data["bounds"],
            data["state"],
            data["row_state"],
            data["jacobian"],
            broken,
            POINTS,
            DURATION_POINTS,
            DOF,
            BATCH,
            data["tiles"],
            0,
        )


# --------------------------------------------------------------------------------------
# 带状 Cholesky（factor / correct）：12 轮迭代走不到的退化路径
# --------------------------------------------------------------------------------------
#
# ``test_solver_iterations_match_cpu`` 已经在真实规模上逐轮比过这两个 kernel，但它走的
# 全是良态路径。非正定 / 主元下溢 / 带里有 NaN 这三种在真实求解里也会出现（上游专门为此
# 留了 ``ok`` 标志），而它们的 ``F_FACTOR`` 内容在"右看带状"与"LAPACK 稠密"两种消元顺序
# 下本来就不同（都是垃圾值，只是不同的垃圾），所以这里**只比契约**：标志位、迭代有效位、
# 以及失败时这一步必须**精确为 0**。
#
# 四条轨迹在同一次启动里分别触发"良态 / 主元为负 / 主元下溢 / NaN"，顺带验每条轨迹的
# 标志位互不串台（SIMT 一个线程一条轨迹，串台会在这里显形）。

F_FIXED_CONTROLS = 1
F_ITERATION_VALID = 6
F_NUMERICAL_OK = 7
F_CENTERING = 10
F_GRADIENT = 80
F_PREDICTOR = 144
F_CORRECTOR = 176
F_FACTOR = 208
F_SIZE = 336


def _banded_state(device: str, *, fixed: float = 0.0, degenerate: bool = False, seed: int = 4242):
    """造一条对角占优（于是正定）的带状 ``state`` 与配套的 ``terms``。

    ``degenerate`` 时把第 1/2/3 条轨迹分别弄成主元为负、主元下溢、带里有 NaN，
    第 0 条保持良态当同批对照。
    """
    generator = torch.Generator().manual_seed(seed)
    lane = torch.arange(CONTROLS)[:, None]
    offset = torch.arange(4)[None, :]
    band = torch.empty(BATCH, CONTROLS, 4).uniform_(-1.0, 1.0, generator=generator)
    band = band * (lane >= offset).to(band.dtype)
    diagonal = torch.empty(BATCH, CONTROLS).uniform_(0.0, 4.0, generator=generator)
    band[:, :, 0] = band[:, :, 0].abs() + 6.0 + diagonal
    if degenerate:
        band[1, 10, 0] = -5.0
        band[2, 7, 0] = 1e-30
        band[3, 5, 1] = float("nan")
    state = torch.zeros(BATCH, F_SIZE)
    state[:, F_ITERATION_VALID] = 1.0
    state[:, F_NUMERICAL_OK] = 1.0
    state[:, F_FIXED_CONTROLS] = fixed
    state[:, F_CENTERING] = 0.05
    state[:, F_GRADIENT : F_GRADIENT + CONTROLS] = torch.empty(BATCH, CONTROLS).uniform_(
        -2.0, 2.0, generator=generator
    )
    state[:, F_FACTOR : F_FACTOR + CONTROLS * 4] = band.reshape(BATCH, -1)
    terms = torch.empty(BATCH, 2, CONTROLS).uniform_(-1.0, 1.0, generator=generator)
    return state.to(device), terms.to(device)


def _run_factor_and_correct(state: torch.Tensor, terms: torch.Tensor, *, pypto: bool):
    """跑一次 ``factor`` 再跑一次 ``correct``，返回 ``(numerical_factor, numerical_correct)``。"""
    from cannrobo.backends.torch_ref import timeopt_solver as solver

    previous = solver.USE_PYPTO
    solver.USE_PYPTO = pypto
    try:
        numerical = torch.zeros(BATCH, dtype=torch.bool, device=state.device)
        solver.launch("factor", 0, state, numerical)
        after_factor = numerical.clone()
        solver.launch("correct", 0, terms, state, numerical)
        return after_factor, numerical.clone()
    finally:
        solver.USE_PYPTO = previous


@requires_npu
@pytest.mark.parametrize("fixed", [0.0, 3.0])
def test_banded_factor_and_correct_match_cpu(fixed: float) -> None:
    """良态输入下 ``state`` 的全部 336 列都在容差内，``numerical`` 逐元素相等。

    包含 ``F_FACTOR`` 那 128 列，所以这一条比的是**分解本身**而不只是解；
    ``fixed=3`` 覆盖"消去固定控制"那段的行列掩码。
    """
    reference, reference_terms = _banded_state("cpu", fixed=fixed)
    actual, actual_terms = _banded_state(NPU, fixed=fixed)
    reference_flags = _run_factor_and_correct(reference, reference_terms, pypto=False)
    actual_flags = _run_factor_and_correct(actual, actual_terms, pypto=True)

    ratio = _worst(actual, reference, ATOL, RTOL)
    assert ratio <= 1.0, f"state 超出容差：最大 误差/容差 = {ratio:.3f}"
    for stage, (got, want) in zip(("factor", "correct"), zip(actual_flags, reference_flags)):
        assert bool((got.cpu() == want).all()), f"{stage} 之后 numerical 不是逐元素相等"


@requires_npu
def test_banded_factor_flags_degenerate_lanes_like_cpu() -> None:
    """主元为负 / 下溢 / NaN 三条轨迹都被标为无效，且这一步精确为 0；良态那条不受影响。"""
    reference, reference_terms = _banded_state("cpu", degenerate=True)
    actual, actual_terms = _banded_state(NPU, degenerate=True)
    reference_flags = _run_factor_and_correct(reference, reference_terms, pypto=False)
    actual_flags = _run_factor_and_correct(actual, actual_terms, pypto=True)

    expected = torch.tensor([True, False, False, False])
    assert bool((reference_flags[0].cpu() == expected).all()), (
        f"参照实现自己就不是预期的标志位：{reference_flags[0].tolist()}，退化场景的构造需要重新设计"
    )
    for stage, (got, want) in zip(("factor", "correct"), zip(actual_flags, reference_flags)):
        assert bool((got.cpu() == want).all()), (
            f"{stage} 之后 numerical 不一致：kernel {got.cpu().tolist()} vs torch {want.tolist()}"
        )
    assert bool((actual[1:, F_ITERATION_VALID] == 0.0).all()), "失败的轨迹没把迭代标为无效"
    assert float(actual[0, F_ITERATION_VALID]) == 1.0, "良态那条被同批的失败带下水了"
    for offset, name in ((F_PREDICTOR, "predictor"), (F_CORRECTOR, "corrector")):
        step = actual[1:, offset : offset + CONTROLS]
        assert bool((step == 0.0).all()), f"失败的轨迹 {name} 不是精确 0：{step.abs().max()}"
    # 良态那条的两步要和 cpu 对得上（失败的几条不比，F_FACTOR 是两种消元顺序下的不同垃圾）。
    for offset in (F_PREDICTOR, F_CORRECTOR):
        ratio = _worst(
            actual[0, offset : offset + CONTROLS],
            reference[0, offset : offset + CONTROLS],
            ATOL,
            RTOL,
        )
        assert ratio <= 1.0, f"良态轨迹超出容差：最大 误差/容差 = {ratio:.3f}"


@requires_npu
def test_banded_kernels_reject_short_numerical() -> None:
    """``numerical`` 比 batch 短时直接抛错，不静默只写前几个。"""
    from cannrobo.pypto import timeopt_correct, timeopt_factor

    state, terms = _banded_state(NPU)
    short = torch.zeros(BATCH - 1, dtype=torch.bool, device=NPU)
    with pytest.raises(RuntimeError, match="numerical"):
        timeopt_factor.launch(state, short)
    with pytest.raises(RuntimeError, match="numerical"):
        timeopt_correct.launch(terms, state, short)


# --------------------------------------------------------------------------------------
# 采样
# --------------------------------------------------------------------------------------

#: 采样的真实规模（与 golden 一致）：16 个控制点、1000 个采样点、512 个时间区间。
SAMPLE_KNOTS = 16
SAMPLE_COUNT = 1000
SAMPLE_INTERVALS = 511


def _sample_inputs(device: str, start_offset: int, seed: int = 7) -> dict:
    """造一套采样输入：真实的时间律系数（正、单调时间表）与随机控制点。"""
    generator = torch.Generator().manual_seed(seed)
    polynomial = torch.zeros(29, 4, 32)
    # 每个区间上的 4 个局部系数：取真实三次基函数在区间端点的值，保证 x > 0。
    for span in range(29):
        polynomial[span, 0, span : span + 4] = torch.tensor([-0.5, 1.5, -1.5, 0.5])
        polynomial[span, 1, span : span + 4] = torch.tensor([1.5, -3.0, 1.5, 0.0])
        polynomial[span, 2, span : span + 4] = torch.tensor([-1.5, 0.0, 1.5, 0.0])
        polynomial[span, 3, span : span + 4] = torch.tensor([1.0, 4.0, 1.0, 0.0]) / 6.0
    nodes_np, weights_np = np.polynomial.legendre.leggauss(6)
    timing = 0.3 + 0.4 * torch.rand(1, 32, generator=generator).expand(4, 32).contiguous()
    # 时间表：严格单调递增（rsqrt(x) 的积分），端点 duration 用最后一列。
    dt = 0.002 + 0.001 * torch.rand(4, SAMPLE_INTERVALS, generator=generator)
    time = torch.zeros(4, SAMPLE_INTERVALS + 1)
    time[:, 1:] = torch.cumsum(dt, dim=1)
    duration = time[:, -1:]
    requested = torch.linspace(0.0, 1.0, SAMPLE_COUNT)[None, :] * duration * 1.05
    requested[0, -3] = float("nan")
    requested[0, -2] = -1.0
    requested[1, -1] = float("inf")
    data = {
        "controls": torch.randn(4, SAMPLE_KNOTS, DOF, generator=generator),
        "start": torch.randn(4, 4, DOF, generator=generator),
        "goal": torch.randn(4, DOF, generator=generator),
        "timing": timing,
        "polynomial": polynomial,
        "nodes": torch.from_numpy(((nodes_np + 1) / 2).astype(np.float32)),
        "weights": torch.from_numpy((weights_np / 2).astype(np.float32)),
        "time": time,
        "requested": requested.contiguous(),
        "success": torch.tensor([True, True, False, True]),
        "stationary": torch.tensor([False, True, False, False]),
        "output": torch.zeros(4, 4, SAMPLE_COUNT, DOF),
        "progress": torch.zeros(4, SAMPLE_COUNT),
    }
    moved = {k: v.to(device).contiguous() for k, v in data.items()}
    moved["start_offset"] = start_offset
    return moved


def _run_sample(data: dict) -> None:
    """调用公共入口 :func:`trajectory_timeopt.sample`。"""
    from cannrobo.backends.torch_ref import trajectory_timeopt

    trajectory_timeopt.sample(
        data["controls"],
        data["start"],
        data["goal"],
        data["timing"],
        data["polynomial"],
        data["nodes"],
        data["weights"],
        data["time"],
        data["requested"],
        data["success"],
        data["stationary"],
        data["output"],
        data["progress"],
        data["start_offset"],
    )


@requires_npu
@pytest.mark.parametrize("start_offset", [0, 1])
def test_sample_matches_cpu(start_offset: int) -> None:
    """采样 kernel 与纯 CPU torch 一致，两种 ``start_offset`` 都覆盖。

    输入里故意放了失败轨迹（整条写 NaN）、静止轨迹（导数写 0）、区间外时刻、
    NaN / inf 时刻——这几条分支的 ``fminf`` / ``fmaxf`` NaN 语义最容易写错，
    而 ``progress`` 是无条件写的，错了不会被 success 掩盖。
    """
    from cannrobo.backends.torch_ref import trajectory_timeopt
    from cannrobo.pypto import timeopt as pypto_timeopt

    trajectory_timeopt.USE_PYPTO = False
    reference = _sample_inputs("cpu", start_offset)
    _run_sample(reference)

    trajectory_timeopt.USE_PYPTO = True
    before = pypto_timeopt.STATS["sample"]
    actual = _sample_inputs(NPU, start_offset)
    _run_sample(actual)
    assert pypto_timeopt.STATS["sample"] == before + 1, "没有走 PyPTO（或启动了多次）"
    assert trajectory_timeopt.LAST_PATH == "pypto"

    progress_ratio = _worst(actual["progress"], reference["progress"], SAMPLE_ATOL, SAMPLE_RTOL)
    output_ratio = _worst(actual["output"], reference["output"], SAMPLE_ATOL, SAMPLE_RTOL)
    print(
        f"start_offset={start_offset} 最大 误差/容差：progress {progress_ratio:.4f}、"
        f"output {output_ratio:.4f}"
    )
    assert progress_ratio <= 1.0
    assert output_ratio <= 1.0


@requires_npu
def test_sample_torch_on_npu_reference() -> None:
    """同一个 ``torch_ref`` 跑在 npu 上的采样误差（对照行）。"""
    from cannrobo.backends.torch_ref import trajectory_timeopt

    trajectory_timeopt.USE_PYPTO = False
    reference = _sample_inputs("cpu", 0)
    _run_sample(reference)
    fallback = _sample_inputs(NPU, 0)
    _run_sample(fallback)
    trajectory_timeopt.USE_PYPTO = True
    print(
        "torch@npu 的最大 误差/容差：progress "
        f"{_worst(fallback['progress'], reference['progress'], SAMPLE_ATOL, SAMPLE_RTOL):.4f}、"
        f"output {_worst(fallback['output'], reference['output'], SAMPLE_ATOL, SAMPLE_RTOL):.4f}"
    )


@requires_npu
def test_sample_rejects_wrong_degree() -> None:
    """支撑宽度不是 4（非三次样条）直接抛错。"""
    from cannrobo.pypto import timeopt_sample

    data = _sample_inputs(NPU, 0)
    with pytest.raises(RuntimeError, match="三次样条"):
        timeopt_sample.launch(
            data["controls"],
            data["start"][:, :3].contiguous(),
            data["goal"],
            data["timing"],
            data["polynomial"],
            data["nodes"],
            data["weights"],
            data["time"],
            data["requested"],
            data["success"],
            data["stationary"],
            data["output"],
            data["progress"],
            0,
        )
