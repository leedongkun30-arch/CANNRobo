# SPDX-License-Identifier: Apache-2.0
"""自碰撞距离的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 参考一致。

参照 PyPTO 的测试范式（``pypto-gym`` 的 ``engram_gate``）：

- **golden 是纯 CPU torch**——就是 ``backends/torch_ref/geometry.py`` 的实现，在
  ``torch.device("cpu")`` 上跑、不 import ``torch_npu``、不碰任何 npu 代码路径。
  输入工厂 :func:`_problem` / :func:`_buffers` 自带固定 seed，参考值和被测值用同一份输入。
- **阈值硬编码在本文件里**（:data:`ATOL` / :data:`RTOL`），不从环境变量或 fixture 取，
  也不按失败情况放宽。``sparse_index`` 要求**逐元素精确相等**（它只有 0/1，没有容差一说）。
- **每个用例都跑大样本**。``num_bh = BATCH * HORIZON`` 至少 2000 行 × 65 球 × 818 对，
  对应 golden 里 franka 的真实规模。小 batch 单独跑一组，但只是额外的边界用例，
  不是主判据：PyPTO 的几类静默错误（UB scatter 跨调用无序、``auto_mutex`` 不保证 GM
  一致性）正是"小样本过、大样本挂"，所以主张"对齐"必须以大样本为据。

覆盖矩阵：

- 三种 reduction（global-max / sum / per-sphere-max）× ``compute_grad``；
  global-max 另加 ``store_pair_distance``。
- **连续两次调用**，第二次换一组球体：覆盖"上一次 ``sparse_index`` 置位的行要清零并
  复位标记、没有标记的行一个字节都不碰"。
- 负半径（禁用）球：:func:`_problem` 固定让约 10% 的球半径为 -100。
- 全无穿透 / 全部球禁用：距离写 0、不置标记。
- 平局：构造一组**半径与间距完全相同**的球体，让多个 pair 的 ``d`` 逐位相等，
  检查 global-max 取 pair 列表里靠前的一对、per-sphere-max 取 partner 下标大者。
- ``weight = 0``：sum / per-sphere-max 不写梯度行，global-max 照写（上游行为）。
- 启动计数：确认每次调用的 kernel 启动数就是设计里的 2 次（per-sphere-max + 梯度 3 次）。
- 多种 ``(batch, nspheres)`` 组合：SIMT 的形参 shape 是编译期常量，换形状会编新二进制，
  这一组同时验证"换形状结果仍然对"和"一个进程里多份特化能共存"。

没有 npu 时整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的 ``pypto_pro``），
不是实现缺陷。运行方式见 ``docs/pypto-notes.md``。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.backends.torch_ref import geometry as tg

#: 需要真实硬件的用例都挂这个标记。**不是**模块级 ``pytestmark``：源码哈希那条用例在
#: 任何机器上都要跑（它不碰设备），这样 Mac 上的日常回归也能拦住陈旧的哈希登记。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 自碰撞测试",
)

#: 前向量的绝对 / 相对容差。fp32 下 ``d`` 的量级是 10^-2，和的量级是 10^0，
#: 实测最大绝对误差 5.8e-06（sum 模式 818 对求和的顺序差异），留一个数量级余量。
ATOL = 1.0e-4
#: 相对容差。实测最大相对误差 2.5e-07（几个 ulp）。
RTOL = 1.0e-5

MODES = ("global_max", "sum_collisions", "per_sphere_max_collisions")

#: 主判据用的大样本：2000 × 1 × 65 球，818 对，和 golden 里 franka_v8b 的最大用例同量级。
BIG = (2000, 1, 65, 11)
#: 额外的小样本边界用例。
SMALL = (3, 2, 17, 5)

#: 设备用字符串而不是 ``torch.device``：没装 torch_npu 的机器上 ``torch.device("npu:0")``
#: 在**导入期**就会抛，整个模块连 collect 都过不去（本该 skip 的变成 error）。
NPU = "npu:0"
CPU = "cpu"


def _problem(seed: int, batch: int, horizon: int, nspheres: int, num_links: int):
    """随机球体（含约 10% 半径为负的禁用球）与跨 link 的全部球体对。

    与 ``tests/test_geometry_aabb.py::_random_problem`` 同构，但本文件自带一份，
    不跨测试模块 import：PyPTO 的测试范式要求输入工厂和参考实现自洽可读。
    """
    gen = torch.Generator().manual_seed(seed)
    spheres = torch.rand(batch, horizon, nspheres, 4, generator=gen) * 0.6
    spheres[..., 3] = 0.02 + torch.rand(batch, horizon, nspheres, generator=gen) * 0.08
    disabled = torch.rand(nspheres, generator=gen) < 0.1
    spheres[..., disabled, 3] = -100.0
    links = torch.randint(0, num_links, (nspheres,), generator=gen)
    links[:num_links] = torch.arange(num_links)  # 每个 link 至少一个球，与上游编号一致
    row, col = torch.triu_indices(nspheres, nspheres, offset=1)
    keep = links[row] != links[col]
    pairs = torch.stack((row[keep], col[keep]), dim=1).to(torch.int16)
    padding = torch.rand(nspheres, generator=gen) * 0.01
    return spheres, pairs, padding


def _tied_problem(batch: int, horizon: int, nspheres: int):
    """平局场景：所有球半径与间距完全相同，多个 pair 的 ``d`` 逐位相等。

    球心摆在一条直线上、间距 ``0.1``、半径全 ``0.08``，于是每对相邻球的
    ``d = (0.16)^2 - (0.1)^2`` 逐位相同；pair 列表取全部上三角对，
    所以同一个球的多个 partner 也会撞上平局。
    """
    spheres = torch.zeros(batch, horizon, nspheres, 4)
    spheres[..., 0] = torch.arange(nspheres, dtype=torch.float32) * 0.1
    spheres[..., 3] = 0.08
    row, col = torch.triu_indices(nspheres, nspheres, offset=1)
    pairs = torch.stack((row, col), dim=1).to(torch.int16)
    padding = torch.zeros(nspheres)
    return spheres, pairs, padding


def _buffers(batch: int, horizon: int, nspheres: int, num_pairs: int, seed: int = 5):
    """输出 buffer：``out_vec`` 填非零陈旧值，``sparse_index`` 预置约 30% 陈旧标记。

    这两个预置值是"清陈旧行"语义的判据：没有标记的行必须保持 3.5，标记过而本次没写的
    行必须变成 0。
    """
    gen = torch.Generator().manual_seed(seed)
    return {
        "out_distance": torch.full((batch, horizon, 1), -7.0),
        "out_vec": torch.full((batch, horizon, nspheres, 4), 3.5),
        "sparse_index": (torch.rand(batch, horizon, nspheres, generator=gen) < 0.3).to(
            torch.uint8
        ),
        "pair_distance": torch.full((batch, horizon, num_pairs), -9.0),
    }


def _run(
    device: str,
    use_pypto: bool,
    mode: str,
    compute_grad: bool,
    shape=BIG,
    store_pair: bool = False,
    weight_value: float = 37.0,
    tied: bool = False,
):
    """在 ``device`` 上连续调用两次（每组球体一次），返回 cpu 上的输出、启动数与路径。

    Args:
        use_pypto: 置 False 时强制 torch 路径（A/B 对照）。
        shape: ``(batch, horizon, nspheres, num_links)``。
        tied: 用 :func:`_tied_problem` 的平局输入（两次调用用同一组）。
    """
    from cannrobo.pypto import geometry as pg

    device = torch.device(device)
    batch, horizon, nspheres, num_links = shape
    if tied:
        spheres_a, pairs, padding = _tied_problem(batch, horizon, nspheres)
        sphere_sets = [spheres_a, spheres_a]
    else:
        spheres_a, pairs, padding = _problem(11, batch, horizon, nspheres, num_links)
        sphere_sets = [spheres_a, _problem(12, batch, horizon, nspheres, num_links)[0]]

    num_pairs = pairs.shape[0]
    out = {
        key: value.to(device)
        for key, value in _buffers(batch, horizon, nspheres, num_pairs).items()
    }
    pairs_d = pairs.to(device)
    padding_d = padding.to(device)
    weight_d = torch.tensor([weight_value]).to(device)

    old = tg.USE_PYPTO
    tg.USE_PYPTO = use_pypto
    before = dict(pg.STATS)
    paths = []
    try:
        for spheres in sphere_sets:
            tg.self_collision_distance(
                out["out_distance"],
                out["out_vec"],
                out["pair_distance"],
                out["sparse_index"],
                spheres.to(device),
                padding_d,
                weight_d,
                pairs_d,
                256,
                batch,
                horizon,
                nspheres,
                num_pairs,
                store_pair,
                compute_grad,
                mode == "sum_collisions",
                mode == "per_sphere_max_collisions",
            )
            paths.append(tg.LAST_PATH)
    finally:
        tg.USE_PYPTO = old
    if device.type == "npu":
        torch.npu.synchronize()
    launched = {key: pg.STATS[key] - before[key] for key in before}
    return {key: value.cpu() for key, value in out.items()}, launched, paths


def _assert_same(got: dict, ref: dict, name: str) -> None:
    """逐个张量比对；``sparse_index`` 要求精确相等。阈值是本文件硬编码的常量。"""
    for key in ("out_distance", "out_vec", "pair_distance"):
        torch.testing.assert_close(
            got[key], ref[key], atol=ATOL, rtol=RTOL, msg=lambda text, k=key: f"{name}.{k}: {text}"
        )
    assert torch.equal(got["sparse_index"], ref["sparse_index"]), f"{name}.sparse_index 不一致"


@pytest.mark.parametrize("compute_grad", [False, True])
@pytest.mark.parametrize("mode", MODES)
@requires_npu
def test_npu_dispatches_to_pypto_and_matches_cpu(mode: str, compute_grad: bool) -> None:
    """大样本：npu 输入走 PyPTO，两次连续调用后的全部输出与**纯 CPU** torch 参考一致。

    同时检查启动数就是设计里的 2 次（per-sphere-max + 梯度时 3 次），以及这组随机输入
    确实含有穿透（否则这个用例什么都没验证）。
    """
    got, launched, paths = _run(NPU, True, mode, compute_grad)
    assert paths == ["pypto", "pypto"]
    expected_psm_grad = 2 if (mode == "per_sphere_max_collisions" and compute_grad) else 0
    assert launched == {"sc_sphere": 2, "sc_finalize": 2, "sc_psm_grad": expected_psm_grad}

    ref, _, ref_paths = _run(CPU, True, mode, compute_grad)
    assert ref_paths == ["torch", "torch"], "cpu 输入绝不能走 PyPTO"
    assert (ref["out_distance"] > 0).any(), "随机场景应当含有穿透，否则测试无意义"
    _assert_same(got, ref, f"{mode}/grad={compute_grad}")

    if compute_grad:
        assert ref["sparse_index"].any()
        untouched = got["out_vec"][got["sparse_index"] == 0]
        # 没被标记的行要么保持陈旧值 3.5（本来就没标记过），要么被清成 0（上次标记过）。
        assert (untouched == 3.5).any() and (untouched == 0.0).any()
    else:
        assert not got["sparse_index"].any(), "不算梯度时不应留下任何标记"


@pytest.mark.parametrize("compute_grad", [False, True])
@requires_npu
def test_store_pair_distance_matches_cpu(compute_grad: bool) -> None:
    """global-max + ``store_pair_distance``：每对的原始 ``d``（含负值、禁用球为 0）一致。"""
    got, _, paths = _run(NPU, True, "global_max", compute_grad, store_pair=True)
    assert paths == ["pypto", "pypto"]
    ref, _, _ = _run(CPU, True, "global_max", compute_grad, store_pair=True)
    assert (ref["pair_distance"] < 0).any() and (ref["pair_distance"] == 0).any()
    assert not (got["pair_distance"] == -9.0).any(), "每个 pair 都应该被写到"
    _assert_same(got, ref, f"store_pair/grad={compute_grad}")


@pytest.mark.parametrize("mode", MODES)
@requires_npu
def test_stale_sparse_index_on_second_call(mode: str) -> None:
    """第二次调用面对第一次留下的标记：标记过的行清零复位，没标记的行不碰。

    判据是把两次调用拆开看：第一次之后记下标记位置，第二次之后这些位置要么被重新写、
    要么被清成 0，而**第一次之前**就没标记、两次都没写的行必须还是 3.5。
    """
    from cannrobo.pypto import geometry as pg

    batch, horizon, nspheres, num_links = BIG
    spheres_a, pairs, padding = _problem(11, batch, horizon, nspheres, num_links)
    spheres_b = _problem(12, batch, horizon, nspheres, num_links)[0]
    num_pairs = pairs.shape[0]

    outs = {}
    for device in (torch.device(NPU), torch.device(CPU)):
        buf = {
            key: value.to(device)
            for key, value in _buffers(batch, horizon, nspheres, num_pairs).items()
        }
        pairs_d, padding_d = pairs.to(device), padding.to(device)
        weight_d = torch.tensor([37.0]).to(device)
        snaps = []
        for spheres in (spheres_a, spheres_b):
            tg.self_collision_distance(
                buf["out_distance"],
                buf["out_vec"],
                buf["pair_distance"],
                buf["sparse_index"],
                spheres.to(device),
                padding_d,
                weight_d,
                pairs_d,
                256,
                batch,
                horizon,
                nspheres,
                num_pairs,
                False,
                True,
                mode == "sum_collisions",
                mode == "per_sphere_max_collisions",
            )
            if device.type == "npu":
                torch.npu.synchronize()
            snaps.append({key: value.cpu().clone() for key, value in buf.items()})
        outs[device.type] = snaps
    assert pg.CALLS["self_collision_distance"] >= 2

    for index in (0, 1):
        _assert_same(outs["npu"][index], outs["cpu"][index], f"{mode}/call{index}")

    marked_first = outs["npu"][0]["sparse_index"].bool()
    second = outs["npu"][1]
    rewritten = second["sparse_index"].bool()
    cleared = (second["out_vec"] == 0.0).all(dim=-1)
    assert torch.all(rewritten | cleared | ~marked_first), "第一次标记过的行既没重写也没清零"
    never = ~marked_first & ~rewritten & ~_buffers(batch, horizon, nspheres, num_pairs)[
        "sparse_index"
    ].bool()
    assert torch.all(second["out_vec"][never] == 3.5), "从没被标记的行被动过"


@pytest.mark.parametrize("mode", MODES)
@requires_npu
def test_no_penetration_and_all_disabled(mode: str) -> None:
    """全无穿透 / 全部球禁用（负半径）：距离写 0、不置标记，只清掉陈旧标记的行。"""
    batch, horizon, nspheres, _ = BIG
    far = torch.zeros(batch, horizon, nspheres, 4)
    far[..., 0] = torch.arange(nspheres, dtype=torch.float32)  # 相距 1，半径 0.05
    far[..., 3] = 0.05
    gen = torch.Generator().manual_seed(3)
    disabled = torch.rand(batch, horizon, nspheres, 4, generator=gen)
    disabled[..., 3] = -100.0

    row, col = torch.triu_indices(nspheres, nspheres, offset=1)
    pairs = torch.stack((row, col), dim=1).to(torch.int16)
    num_pairs = pairs.shape[0]
    padding = torch.zeros(nspheres)
    stale = _buffers(batch, horizon, nspheres, num_pairs)["sparse_index"].bool()

    for spheres in (far, disabled):
        outs = {}
        for device in (torch.device(NPU), torch.device(CPU)):
            buf = {
                key: value.to(device)
                for key, value in _buffers(batch, horizon, nspheres, num_pairs).items()
            }
            tg.self_collision_distance(
                buf["out_distance"],
                buf["out_vec"],
                buf["pair_distance"],
                buf["sparse_index"],
                spheres.to(device),
                padding.to(device),
                torch.tensor([37.0]).to(device),
                pairs.to(device),
                256,
                batch,
                horizon,
                nspheres,
                num_pairs,
                False,
                True,
                mode == "sum_collisions",
                mode == "per_sphere_max_collisions",
            )
            if device.type == "npu":
                torch.npu.synchronize()
            outs[device.type] = {key: value.cpu() for key, value in buf.items()}
        got = outs["npu"]
        assert torch.all(got["out_distance"] == 0.0)
        assert not got["sparse_index"].any()
        assert torch.all(got["out_vec"][stale] == 0.0)
        assert torch.all(got["out_vec"][~stale] == 3.5)
        _assert_same(got, outs["cpu"], f"{mode}/no-penetration")


@pytest.mark.parametrize("compute_grad", [False, True])
@pytest.mark.parametrize("mode", MODES)
@requires_npu
def test_ties_match_cpu(mode: str, compute_grad: bool) -> None:
    """平局：等距等半径的球列，多个 pair 的 ``d`` 逐位相等，选择规则必须与 torch 一致。

    global-max 取 pair 列表里靠前的一对，per-sphere-max 取 partner 下标大者。这两条
    规则只在 ``d`` **精确相等**时才看得出差别，所以必须用构造输入而不是随机输入来验。
    """
    shape = (64, 2, 24, 4)
    got, _, paths = _run(NPU, True, mode, compute_grad, shape=shape, tied=True)
    assert paths == ["pypto", "pypto"]
    ref, _, _ = _run(CPU, True, mode, compute_grad, shape=shape, tied=True)
    assert (ref["out_distance"] > 0).all(), "构造输入应当处处穿透"
    _assert_same(got, ref, f"{mode}/tied")


@requires_npu
def test_global_max_strided_ties_and_tail() -> None:
    """同一线程、不同线程上的平局均取最小 pair 编号，末球和跨步的尾状态也须写回。"""
    from cannrobo.pypto import geometry, geometry_reduce

    states, count = 2051, 17
    pairs = torch.triu_indices(count, count, offset=1).T[:18].contiguous()
    layout = geometry.build_pair_layout(pairs.to(torch.int32).to(NPU), count)
    values = torch.zeros(states, count)
    slots = torch.full((states, count), -1, dtype=torch.int32)
    # 第 0 和第 8 行由同一线程扫描，第 0 和第 1 行在组内合并时才相遇。
    values[0::3, 0] = values[0::3, 8] = 1.0
    slots[0::3, 0], slots[0::3, 8] = 17, 8
    values[1::3, 0] = values[1::3, 1] = 2.0
    slots[1::3, 0], slots[1::3, 1] = 17, 1
    values[2::3, 16] = 3.0
    slots[2::3, 16] = 16

    spheres = torch.zeros(states, count, 4)
    spheres[..., 0] = torch.arange(count)
    distance = torch.full((states,), -1.0, device=NPU)
    vec = torch.zeros(states * count, 4, device=NPU)
    sparse = torch.zeros(states * count, dtype=torch.uint8, device=NPU)
    geometry_reduce.launch(
        spheres.to(NPU),
        torch.zeros(count, device=NPU),
        torch.tensor([2.0], device=NPU),
        layout,
        distance,
        vec,
        sparse,
        values.flatten().to(NPU),
        slots.flatten().to(NPU),
        states,
        0,
        True,
    )

    rows = torch.arange(states)
    i, j = pairs[torch.tensor([8, 1, 16])[rows % 3]].T
    expected = torch.zeros_like(spheres)
    expected[rows, i, 0] = 2.0 * (j - i)
    expected[rows, j, 0] = 2.0 * (i - j)
    expected[rows, i, 3] = expected[rows, j, 3] = -2.0
    assert torch.equal(distance.cpu(), (rows % 3 + 1).float())
    assert torch.equal(vec.cpu().view_as(expected), expected)
    assert torch.equal(sparse.cpu().view(states, count), (expected[..., 3] != 0).byte())


@pytest.mark.parametrize("store_pair", [False, True])
@requires_npu
def test_global_max_tie_across_rows(store_pair: bool) -> None:
    """pair 3 和 4 并列。第 0 行先交出 pair 4，第 3 行的 pair 3 应胜出。"""
    spheres = torch.zeros(1, 1, 4, 4)
    spheres[..., 2:, 0] = 4.0
    spheres[..., 3] = 1.0
    pairs = torch.tensor([[0, 2], [0, 3], [1, 2], [2, 3], [0, 1], [1, 3]], dtype=torch.int16)
    out = {key: t.to(NPU) for key, t in _buffers(1, 1, 4, 6).items()}
    tg.self_collision_distance(
        out["out_distance"],
        out["out_vec"],
        out["pair_distance"],
        out["sparse_index"],
        spheres.to(NPU),
        torch.zeros(4, device=NPU),
        torch.ones(1, device=NPU),
        pairs.to(NPU),
        256,
        1,
        1,
        4,
        6,
        store_pair,
        True,
        False,
        False,
    )
    assert tg.LAST_PATH == "pypto"
    assert out["out_distance"].item() == 2.0
    assert out["sparse_index"].flatten().tolist() == [0, 0, 1, 1]
    assert out["out_vec"][0, 0, 2:, 3].tolist() == [-1.0, -1.0]
    expected = [-12.0, -12.0, -12.0, 4.0, 4.0, -12.0] if store_pair else [-9.0] * 6
    assert out["pair_distance"].flatten().tolist() == expected


@pytest.mark.parametrize("mode", MODES)
@requires_npu
def test_zero_weight_matches_cpu(mode: str) -> None:
    """``weight = 0``：sum / per-sphere-max 不写梯度行，global-max 照写（上游行为）。"""
    got, _, _ = _run(NPU, True, mode, True, weight_value=0.0)
    ref, _, _ = _run(CPU, True, mode, True, weight_value=0.0)
    _assert_same(got, ref, f"{mode}/w=0")


@pytest.mark.parametrize("shape", [SMALL, (1, 1, 2, 2), (128, 4, 33, 7)], ids=["small", "min", "mid"])
@pytest.mark.parametrize("mode", MODES)
@requires_npu
def test_other_shapes_match_cpu(mode: str, shape) -> None:
    """换形状：SIMT 形参 shape 是编译期常量，每种形状编一份二进制，结果必须都对。

    同一个进程里连续用多种形状，顺带验证多份特化能共存、互不串用（II-26 那类
    "只有整数字面量维度不同的 kernel 共用 build 目录"的静默错误会在这里暴露）。
    """
    got, launched, paths = _run(NPU, True, mode, True, shape=shape)
    assert paths == ["pypto", "pypto"]
    assert launched["sc_sphere"] == 2
    ref, _, _ = _run(CPU, True, mode, True, shape=shape)
    _assert_same(got, ref, f"{mode}/{shape}")


@requires_npu
def test_pypto_disabled_falls_back_to_torch() -> None:
    """``USE_PYPTO = False`` 时 npu 输入走 torch 路径，一次 kernel 都不启动（A/B 对照用）。"""
    from cannrobo.pypto import geometry as pg

    _, launched, paths = _run(NPU, False, "global_max", True, shape=SMALL)
    assert paths == ["torch", "torch"]
    assert all(value == 0 for value in launched.values()), launched
    assert pg.STATS["sc_sphere"] >= 0


def test_source_hashes_are_registered_and_fresh() -> None:
    """三个 kernel 的源码哈希登记都是新鲜的。

    PyPTO 的构建缓存按 kernel 名做 key，改了函数体不改名会静默复用旧二进制。模块导入期
    已经校验过一次，这个用例只是把它变成一条**显式的**测试，免得有人删掉导入期那行。
    """
    from cannrobo.pypto import geometry, geometry_psm_grad, geometry_reduce  # noqa: F401

    for name in ("sc_sphere", "sc_finalize", "sc_psm_grad"):
        assert name in pypto.REGISTRY, f"{name} 没有登记"
        pypto.assert_fresh(name)
