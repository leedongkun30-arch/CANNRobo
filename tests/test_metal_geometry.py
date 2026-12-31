# SPDX-License-Identifier: Apache-2.0
"""自碰撞距离的 Metal kernel：mps 上确实走了 Metal、与 torch 路径一致、派发数为个位数。

与 CUDA golden 的对齐在 ``tests/test_parity.py``（mps 一组自动走 Metal）；这里是 Metal 与
torch 两条路径在同一设备上的 A/B：三种 reduction × 是否算梯度（global-max 另加
``store_pair_distance``），精确版与 link-AABB 版都测。每个用例连续调用两次、第二次换一组
球体，覆盖"上次 ``sparse_index`` 置位的行要清零、没标记的行不碰"；输入含负半径（禁用）球。
没有 MPS / ``torch.mps.compile_shader`` 时整组 skip。
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cannrobo import metal
from cannrobo.backends.torch_ref import geometry as tg
from cannrobo.golden.compare import compare

pytestmark = pytest.mark.skipif(
    not metal.is_available(),
    reason="本机没有 MPS / torch.mps.compile_shader，跳过 Metal 自碰撞测试",
)

MPS = torch.device("mps")
MODES = ("global_max", "sum_collisions", "per_sphere_max_collisions")
BATCH, HORIZON, NSPHERES, NUM_LINKS = 5, 3, 40, 6


@pytest.fixture(autouse=True)
def _restore_flags():
    """每个用例结束后恢复 ``USE_METAL``。"""
    old = tg.USE_METAL
    yield
    tg.USE_METAL = old


def _problem(seed: int = 11):
    """两组随机球体（含禁用球）、跨 link 的全部球体对及其 link-AABB 拓扑。"""
    import test_geometry_aabb as aabb_tests

    spheres, sphere_links, pairs, padding, weight = aabb_tests._random_problem(
        seed, BATCH, HORIZON, NSPHERES, NUM_LINKS
    )
    spheres2 = aabb_tests._random_problem(seed + 1, BATCH, HORIZON, NSPHERES, NUM_LINKS)[0]
    topo = aabb_tests._build_topology(sphere_links, pairs)
    return [spheres, spheres2], padding, weight, topo


def _buffers(num_pairs: int):
    """输出 buffer：``out_vec`` 填非零陈旧值，``sparse_index`` 预置一部分陈旧标记。"""
    gen = torch.Generator().manual_seed(5)
    return {
        "out_distance": torch.full((BATCH, HORIZON, 1), -7.0),
        "out_vec": torch.full((BATCH, HORIZON, NSPHERES, 4), 3.5),
        "sparse_index": (torch.rand(BATCH, HORIZON, NSPHERES, generator=gen) < 0.3).to(torch.uint8),
        "pair_distance": torch.full((BATCH, HORIZON, num_pairs), -9.0),
    }


def _run(
    device: torch.device,
    use_metal: bool,
    mode: str,
    compute_grad: bool,
    link_aabb: bool = False,
    store_pair: bool = False,
    spheres_list: list[torch.Tensor] | None = None,
    weight_value: float | None = None,
):
    """在 ``device`` 上连续调用（每组球体一次），返回 cpu 上的输出与期间的 kernel 启动数。"""
    from cannrobo.metal import geometry as mg

    tg.USE_METAL = use_metal
    default_spheres, padding, weight, topo = _problem()
    spheres_list = default_spheres if spheres_list is None else spheres_list
    if weight_value is not None:
        weight = torch.tensor([weight_value])
    topo = {key: value.to(device) for key, value in topo.items()}
    pairs = topo["grouped_pairs"]
    out = {key: value.to(device) for key, value in _buffers(pairs.shape[0]).items()}
    padding, weight = padding.to(device), weight.to(device)
    sum_collisions = mode == "sum_collisions"
    per_sphere = mode == "per_sphere_max_collisions"
    before = dict(mg.STATS)
    paths = []
    for spheres in spheres_list:
        spheres = spheres.to(device)
        if link_aabb:
            tg.self_collision_distance_link_aabb(
                out["out_distance"],
                out["out_vec"],
                out["sparse_index"],
                spheres,
                padding,
                weight,
                pairs,
                topo["link_sphere_indices"],
                topo["link_sphere_offsets"],
                topo["link_pairs"],
                topo["link_pair_offsets"],
                256,
                BATCH,
                HORIZON,
                NSPHERES,
                NUM_LINKS,
                topo["link_pairs"].shape[0],
                compute_grad,
                sum_collisions,
                per_sphere,
            )
        else:
            tg.self_collision_distance(
                out["out_distance"],
                out["out_vec"],
                out["pair_distance"],
                out["sparse_index"],
                spheres,
                padding,
                weight,
                pairs,
                256,
                BATCH,
                HORIZON,
                NSPHERES,
                pairs.shape[0],
                store_pair,
                compute_grad,
                sum_collisions,
                per_sphere,
            )
        paths.append(tg.LAST_PATH)
    if device.type == "mps":
        torch.mps.synchronize()
    launched = {k: mg.STATS[k] - before[k] for k in before}
    return {key: value.cpu() for key, value in out.items()}, launched, paths


def _assert_same(out_metal: dict, out_torch: dict) -> None:
    compare(out_metal["out_distance"], out_torch["out_distance"], name="metal.out_distance")
    compare(out_metal["out_vec"], out_torch["out_vec"], name="metal.out_vec", gradient=True)
    compare(out_metal["pair_distance"], out_torch["pair_distance"], name="metal.pair_distance")
    assert torch.equal(out_metal["sparse_index"], out_torch["sparse_index"])


@pytest.mark.parametrize("link_aabb", [False, True])
@pytest.mark.parametrize("compute_grad", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_mps_dispatches_to_metal_and_matches_torch(
    mode: str, compute_grad: bool, link_aabb: bool
) -> None:
    """mps 输入走 Metal，两次连续调用（第二次面对陈旧标记）后的全部输出与 torch 路径一致。"""
    out_metal, launched, paths = _run(MPS, True, mode, compute_grad, link_aabb)
    assert paths == ["metal", "metal"]
    expected = {
        "global_max": {"sc_max_sphere": 2, "sc_max_finalize": 2},
        "sum_collisions": {"sc_sum_sphere": 2, "sc_sum_finalize": 2},
        "per_sphere_max_collisions": {
            "sc_psm_best": 2,
            "sc_psm_grad": 2 if compute_grad else 0,
            "sc_sum_finalize": 2,
        },
    }[mode]
    expected["sc_link_aabb"] = 2 if link_aabb else 0
    assert {k: v for k, v in launched.items() if v} == {k: v for k, v in expected.items() if v}

    out_torch, launched, paths = _run(MPS, False, mode, compute_grad, link_aabb)
    assert paths == ["torch", "torch"]
    assert all(v == 0 for v in launched.values()), launched
    assert (out_torch["out_distance"] > 0).any(), "随机场景应当含有穿透，否则测试无意义"
    _assert_same(out_metal, out_torch)
    if compute_grad:
        assert out_torch["sparse_index"].any()
        # 没被标记的行保持陈旧值 3.5 或被清成 0，两条路径一致（上面已比过），这里确认两种都出现。
        untouched = out_metal["out_vec"][out_metal["sparse_index"] == 0]
        assert (untouched == 3.5).any() and (untouched == 0.0).any()
    else:
        assert not out_metal["sparse_index"].any()


@pytest.mark.parametrize("compute_grad", [False, True])
def test_store_pair_distance_matches_torch(compute_grad: bool) -> None:
    """global-max + ``store_pair_distance``：每对的原始 ``d``（含负值、禁用球为 0）一致。"""
    out_metal, _, paths = _run(MPS, True, "global_max", compute_grad, store_pair=True)
    assert paths == ["metal", "metal"]
    out_torch, _, _ = _run(MPS, False, "global_max", compute_grad, store_pair=True)
    assert (out_torch["pair_distance"] < 0).any() and (out_torch["pair_distance"] == 0).any()
    assert not (out_metal["pair_distance"] == -9.0).any(), "每个 pair 都应被写到"
    _assert_same(out_metal, out_torch)


@pytest.mark.parametrize("link_aabb", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_matches_torch_on_cpu(mode: str, link_aabb: bool) -> None:
    """与 cpu 上的 torch 实现（parity 的基准实现）一致；cpu 输入不碰 Metal。"""
    out_metal, _, _ = _run(MPS, True, mode, True, link_aabb)
    out_cpu, launched, paths = _run(torch.device("cpu"), True, mode, True, link_aabb)
    assert paths == ["torch", "torch"]
    assert all(v == 0 for v in launched.values()), launched
    _assert_same(out_metal, out_cpu)


@pytest.mark.parametrize("link_aabb", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_no_penetration_and_all_disabled(mode: str, link_aabb: bool) -> None:
    """全无穿透 / 全部球禁用：距离写 0、不置标记，只清掉陈旧标记的行。"""
    far = torch.zeros(BATCH, HORIZON, NSPHERES, 4)
    far[..., 0] = torch.arange(NSPHERES, dtype=torch.float32)
    far[..., 3] = 0.05
    disabled = torch.rand(BATCH, HORIZON, NSPHERES, 4, generator=torch.Generator().manual_seed(3))
    disabled[..., 3] = -100.0
    stale = _buffers(1)["sparse_index"].bool()
    for spheres in (far, disabled):
        out_metal, _, paths = _run(MPS, True, mode, True, link_aabb, spheres_list=[spheres])
        assert paths == ["metal"]
        assert torch.all(out_metal["out_distance"] == 0.0)
        assert not out_metal["sparse_index"].any()
        assert torch.all(out_metal["out_vec"][stale] == 0.0)
        assert torch.all(out_metal["out_vec"][~stale] == 3.5)
        out_torch, _, _ = _run(MPS, False, mode, True, link_aabb, spheres_list=[spheres])
        _assert_same(out_metal, out_torch)


@pytest.mark.parametrize("mode", MODES)
def test_zero_weight_matches_torch(mode: str) -> None:
    """``weight = 0``：sum / per-sphere 模式不写梯度行，global-max 照写（上游行为）。"""
    out_metal, _, _ = _run(MPS, True, mode, True, weight_value=0.0)
    out_torch, _, _ = _run(MPS, False, mode, True, weight_value=0.0)
    _assert_same(out_metal, out_torch)
    assert out_metal["sparse_index"].any() == (mode == "global_max")


def _three_spheres(mode: str):
    """共线三球 x = 0, 1, 2、半径 0.6：pair (0,1) 与 (1,2) 的 ``d`` 精确相等（平局）。"""
    spheres = torch.zeros(1, 1, 3, 4, device=MPS)
    spheres[0, 0, :, 0] = torch.tensor([0.0, 1.0, 2.0])
    spheres[..., 3] = 0.6
    out_distance = torch.zeros(1, 1, 1, device=MPS)
    out_vec = torch.zeros(1, 1, 3, 4, device=MPS)
    sparse = torch.zeros(1, 1, 3, dtype=torch.uint8, device=MPS)
    tg.self_collision_distance(
        out_distance,
        out_vec,
        torch.zeros(1, device=MPS),
        sparse,
        spheres,
        torch.zeros(3, device=MPS),
        torch.tensor([2.0], device=MPS),
        torch.tensor([[0, 1], [0, 2], [1, 2]], dtype=torch.int16, device=MPS),
        256,
        1,
        1,
        3,
        3,
        False,
        True,
        mode == "sum_collisions",
        mode == "per_sphere_max_collisions",
    )
    assert tg.LAST_PATH == "metal"
    return out_distance.cpu().reshape(()), out_vec.cpu()[0, 0], sparse.cpu()[0, 0]


def test_tie_breaking_closed_form() -> None:
    """平局规则的闭式检查：global-max 取靠前的 pair；per-sphere-max 取下标大的 partner。"""
    d = 1.2 * 1.2 - 1.0  # 相邻球的 d；(0,2) 相距 2，不穿透
    weight = 2.0

    dist, vec, sparse = _three_spheres("global_max")
    torch.testing.assert_close(dist, torch.tensor(0.5 * weight * d))
    assert sparse.tolist() == [1, 1, 0]
    torch.testing.assert_close(vec[:2], torch.tensor([[2.0, 0, 0, -2.0], [-2.0, 0, 0, -2.0]]))
    assert torch.all(vec[2] == 0.0)

    dist, vec, sparse = _three_spheres("sum_collisions")
    torch.testing.assert_close(dist, torch.tensor(0.5 * weight * 2 * d))
    assert sparse.tolist() == [1, 1, 1]
    torch.testing.assert_close(
        vec, torch.tensor([[2.0, 0, 0, -2.0], [0.0, 0, 0, -2.0], [-2.0, 0, 0, -2.0]])
    )

    # 球 1 的两个 partner 平局 -> 选 2；球 0、2 的最大 partner 都是 1。
    # g0 = w(p1-p0) = 2；g1 = -g0 + w(p2-p1) - w(p1-p2) = 2；g2 = -w(p2-p1) + w(p1-p2) = -4。
    dist, vec, sparse = _three_spheres("per_sphere_max_collisions")
    torch.testing.assert_close(dist, torch.tensor(0.5 * weight * 3 * d))
    assert sparse.tolist() == [1, 1, 1]
    torch.testing.assert_close(
        vec, torch.tensor([[2.0, 0, 0, -2.0], [2.0, 0, 0, -2.0], [-4.0, 0, 0, -2.0]])
    )


def _count_dispatches(fn) -> int:
    """数一次调用里的 aten 派发。"""

    class Counter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.count += 1
            return func(*args, **(kwargs or {}))

    counter = Counter()
    with counter:
        fn()
    return counter.count


@pytest.mark.parametrize("link_aabb", [False, True])
@pytest.mark.parametrize("mode", MODES)
def test_metal_dispatch_count_is_single_digit(mode: str, link_aabb: bool) -> None:
    """稳态（拓扑已缓存、球体带 ``requires_grad``）每次调用的 aten 派发 < 10（torch 路径约 70）。"""
    _, padding, weight, topo = _problem()
    topo = {key: value.to(MPS) for key, value in topo.items()}
    pairs = topo["grouped_pairs"]
    out = {key: value.to(MPS) for key, value in _buffers(pairs.shape[0]).items()}
    padding, weight = padding.to(MPS), weight.to(MPS)
    spheres = _problem()[0][0].to(MPS).requires_grad_(True)
    flags = (True, mode == "sum_collisions", mode == "per_sphere_max_collisions")

    def call() -> None:
        if link_aabb:
            tg.self_collision_distance_link_aabb(
                out["out_distance"],
                out["out_vec"],
                out["sparse_index"],
                spheres,
                padding,
                weight,
                pairs,
                topo["link_sphere_indices"],
                topo["link_sphere_offsets"],
                topo["link_pairs"],
                topo["link_pair_offsets"],
                256,
                BATCH,
                HORIZON,
                NSPHERES,
                NUM_LINKS,
                topo["link_pairs"].shape[0],
                *flags,
            )
        else:
            tg.self_collision_distance(
                out["out_distance"],
                out["out_vec"],
                out["pair_distance"],
                out["sparse_index"],
                spheres,
                padding,
                weight,
                pairs,
                256,
                BATCH,
                HORIZON,
                NSPHERES,
                pairs.shape[0],
                False,
                *flags,
            )

    call()  # 首次：编译 kernel、建拓扑缓存
    assert tg.LAST_PATH == "metal"
    count = _count_dispatches(call)
    assert count < 10, count
    tg.USE_METAL = False
    assert _count_dispatches(call) > count


def test_metal_errors_are_not_swallowed() -> None:
    """Metal 路径的输入检查失败直接抛出，不静默回退到 torch。"""
    args = [
        torch.zeros(1, 1, 1, device=MPS),
        torch.zeros(1, 1, 2, 4, device=MPS),
        torch.zeros(1, device=MPS),
        torch.zeros(1, 1, 2, dtype=torch.uint8, device=MPS),
        torch.zeros(1, 1, 2, 4, device=MPS),
        torch.zeros(2, device=MPS),
        torch.tensor([1.0]),  # weight 不在 mps 上
        torch.tensor([[0, 1]], dtype=torch.int16, device=MPS),
        256,
        1,
        1,
        2,
        1,
        False,
        True,
        False,
        False,
    ]
    with pytest.raises(RuntimeError, match="weight"):
        tg.self_collision_distance(*args)
    assert tg.LAST_PATH == "metal"
    args[6] = torch.tensor([1.0], device=MPS)
    args[3] = torch.zeros(1, 1, 2, dtype=torch.int32, device=MPS)  # sparse_index dtype 不对
    with pytest.raises(RuntimeError, match="sparse_index"):
        tg.self_collision_distance(*args)
    args[3] = torch.zeros(1, 1, 2, dtype=torch.uint8, device=MPS)
    args[7] = torch.tensor([[0, 5]], dtype=torch.int16, device=MPS)  # 球下标越界
    with pytest.raises(RuntimeError, match="越界"):
        tg.self_collision_distance(*args)


def test_env_switch_disables_metal_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_METAL_GEOMETRY=0`` 强制 torch 路径。"""
    monkeypatch.setenv("CANNROBO_METAL_GEOMETRY", "0")
    _, launched, paths = _run(MPS, True, "sum_collisions", True)
    assert paths == ["torch", "torch"]
    assert all(v == 0 for v in launched.values())
