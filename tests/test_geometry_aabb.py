# SPDX-License-Identifier: Apache-2.0
"""``self_collision_distance_link_aabb`` 的自洽测试（不依赖 golden 数据）。

franka 的 golden 里没有 link-AABB 路径，这里只能做自检：随机构造球体与 link 分组，
按上游 :meth:`SelfCollisionKinematicsCfg.configure_link_aabb` 的方式生成 CSR 布局，
验证 link-AABB 版本与精确版本在同一组球体对上的 ``out_distance`` / ``out_vec`` /
``sparse_index`` 一致。这证明两条路径彼此一致，**不是**与 CUDA 的对齐。

另外几个小用例按 kernel 源码检查已知闭式结果（两球穿透的距离与梯度、参数校验）。

容差口径：两条路径把**同一组** pair 的贡献用 ``index_add_`` 累加到同一个输出上，只有累加
顺序可能不同。cpu 上顺序固定、结果逐位相等；GPU 类设备上重复下标的原子加法不定序
（昇腾 NPU 实测：精确路径自身 5 次逐位一致，变的是 AABB 路径），少数元素会差几个 ulp。
``out_vec`` 是 ``weight * (p_other - p_self)``，本用例里 ``weight = 37``、坐标 0~0.6，
所以张量幅值在 37 量级，实测最大绝对差 4.77e-07~1.91e-06，正是 fp32 在 4~8 量级上的
2~8 ulp。按**逐元素**相对容差判这个张量没有意义：出事的元素参考值可能只有 0.097，
``rtol=1e-6 / atol=1e-7`` 下最坏违反比例到 2.42，于是在昇腾上约 37% 概率假失败
（8 轮里 3 轮各 1 例）。这不是算法差异，所以改用仓库里 ``tests/test_metal_bspline.py``
的口径：**最大绝对误差 / 该张量最大幅值**（:func:`_assert_close`）。
``sparse_index`` 是整型、两条路径逐位相同，仍用 ``torch.equal``。
"""

from __future__ import annotations

import os

import pytest
import torch

from cannrobo.backends.torch_ref.geometry import (
    self_collision_distance,
    self_collision_distance_link_aabb,
)

DEVICE = torch.device(os.getenv("CANNROBO_DEVICE", "cpu"))


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str, rel: float) -> None:
    """最大绝对误差不超过 ``rel * max|expected|``（外加 1e-7 兜底全零张量）。

    与 ``tests/test_metal_bspline.py::_assert_close`` 同一口径，理由见模块文档。
    """
    actual, expected = actual.cpu().double(), expected.cpu().double()
    assert actual.shape == expected.shape, f"{name} 形状不一致"
    assert torch.isfinite(actual).all(), f"{name} 含非有限值"
    error = (actual - expected).abs().max().item()
    allowed = rel * expected.abs().max().item() + 1e-7
    assert error <= allowed, f"{name} 最大误差 {error:.3e} 超过允许值 {allowed:.3e}"


def _build_topology(
    sphere_links: torch.Tensor, collision_pairs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """复刻上游 ``configure_link_aabb``：link 球体 CSR、link 对 CSR、按 link 对分组的 pair。"""
    num_links = int(sphere_links.max()) + 1
    sphere_order = torch.argsort(sphere_links, stable=True)
    sphere_counts = torch.bincount(sphere_links, minlength=num_links)
    sphere_offsets = torch.zeros(num_links + 1, dtype=torch.int32)
    sphere_offsets[1:] = torch.cumsum(sphere_counts, dim=0).to(torch.int32)

    pair_links = torch.sort(sphere_links[collision_pairs], dim=1).values
    codes = pair_links[:, 0] * num_links + pair_links[:, 1]
    pair_order = torch.argsort(codes, stable=True)
    unique_codes, pair_counts = torch.unique_consecutive(codes[pair_order], return_counts=True)
    link_pairs = torch.stack((unique_codes // num_links, unique_codes % num_links), dim=1)
    pair_offsets = torch.zeros(unique_codes.shape[0] + 1, dtype=torch.int32)
    pair_offsets[1:] = torch.cumsum(pair_counts, dim=0).to(torch.int32)
    return {
        "link_sphere_indices": sphere_order.to(torch.int16),
        "link_sphere_offsets": sphere_offsets,
        "link_pairs": link_pairs.to(torch.int16),
        "link_pair_offsets": pair_offsets,
        "grouped_pairs": collision_pairs[pair_order].to(torch.int16),
    }


def _random_problem(seed: int, batch: int, horizon: int, nspheres: int, num_links: int):
    """随机球体（含一部分半径为负的禁用球体）与跨 link 的全部球体对。"""
    gen = torch.Generator().manual_seed(seed)
    spheres = torch.rand(batch, horizon, nspheres, 4, generator=gen) * 0.6
    spheres[..., 3] = 0.02 + torch.rand(batch, horizon, nspheres, generator=gen) * 0.08
    disabled = torch.rand(nspheres, generator=gen) < 0.1
    spheres[..., disabled, 3] = -100.0
    sphere_links = torch.randint(0, num_links, (nspheres,), generator=gen)
    # 保证每个 link 至少有一个球体，和上游的 compact 编号一致。
    sphere_links[:num_links] = torch.arange(num_links)
    row, col = torch.triu_indices(nspheres, nspheres, offset=1)
    keep = sphere_links[row] != sphere_links[col]
    pairs = torch.stack((row[keep], col[keep]), dim=1)
    padding = torch.rand(nspheres, generator=gen) * 0.01
    weight = torch.tensor([37.0])
    return spheres, sphere_links, pairs, padding, weight


def _buffers(batch: int, horizon: int, nspheres: int):
    """预分配输出 buffer，``out_vec`` 故意填非零值以验证陈旧数据处理一致。"""
    return (
        torch.full((batch, horizon, 1), -7.0, device=DEVICE),
        torch.full((batch, horizon, nspheres, 4), 3.5, device=DEVICE),
        torch.zeros(batch, horizon, nspheres, dtype=torch.uint8, device=DEVICE),
    )


@pytest.mark.parametrize("compute_grad", [False, True])
@pytest.mark.parametrize("mode", ["global_max", "sum_collisions", "per_sphere_max_collisions"])
def test_link_aabb_matches_exact(compute_grad: bool, mode: str) -> None:
    """link-AABB 路径与精确路径在同一组 pair 上结果一致（三种 reduction）。"""
    batch, horizon, nspheres, num_links = 5, 3, 40, 6
    spheres, sphere_links, pairs, padding, weight = _random_problem(
        11, batch, horizon, nspheres, num_links
    )
    topo = _build_topology(sphere_links, pairs)
    sum_collisions = mode == "sum_collisions"
    per_sphere = mode == "per_sphere_max_collisions"
    to_dev = {key: value.to(DEVICE) for key, value in topo.items()}
    grouped = to_dev["grouped_pairs"]

    dist_ref, vec_ref, sparse_ref = _buffers(batch, horizon, nspheres)
    for _ in range(2):  # 跑两遍，第二遍覆盖"上次 sparse_index 置 1 的行要清零"的路径
        self_collision_distance(
            dist_ref,
            vec_ref,
            torch.zeros(1, device=DEVICE),
            sparse_ref,
            spheres.to(DEVICE),
            padding.to(DEVICE),
            weight.to(DEVICE),
            grouped,
            256,
            batch,
            horizon,
            nspheres,
            grouped.shape[0],
            False,
            compute_grad,
            sum_collisions,
            per_sphere,
        )

    dist_aabb, vec_aabb, sparse_aabb = _buffers(batch, horizon, nspheres)
    for _ in range(2):
        self_collision_distance_link_aabb(
            dist_aabb,
            vec_aabb,
            sparse_aabb,
            spheres.to(DEVICE),
            padding.to(DEVICE),
            weight.to(DEVICE),
            grouped,
            to_dev["link_sphere_indices"],
            to_dev["link_sphere_offsets"],
            to_dev["link_pairs"],
            to_dev["link_pair_offsets"],
            256,
            batch,
            horizon,
            nspheres,
            num_links,
            to_dev["link_pairs"].shape[0],
            compute_grad,
            sum_collisions,
            per_sphere,
        )

    assert (dist_ref > 0).any(), "随机场景应当含有穿透，否则测试无意义"
    # 两条路径加的是同一组 pair，只有 index_add_ 的累加顺序可能不同（GPU 类设备上
    # 原子加法不定序），差别在 fp32 ulp 量级；CPU 上是逐位相等。口径见模块文档。
    _assert_close(dist_aabb, dist_ref, f"out_distance[{mode},grad={compute_grad}]", rel=1e-6)
    _assert_close(vec_aabb, vec_ref, f"out_vec[{mode},grad={compute_grad}]", rel=1e-6)
    assert torch.equal(sparse_aabb, sparse_ref)
    if compute_grad:
        assert sparse_ref.any(), "compute_grad 下应当有球体被标记"
    else:
        assert not sparse_ref.any()
        assert torch.all(vec_ref == 3.5), "不算梯度时 out_vec 不应被改写"


def test_link_aabb_culls_non_overlapping_links() -> None:
    """粗筛真的在起作用：相距很远的 link 对不参与计算，但结果仍与精确版一致。"""
    batch, horizon, nspheres = 2, 1, 6
    spheres = torch.zeros(batch, horizon, nspheres, 4)
    spheres[..., :, 0] = torch.tensor([0.0, 0.05, 10.0, 10.05, 20.0, 20.05])
    spheres[..., 3] = 0.04
    sphere_links = torch.tensor([0, 1, 2, 3, 4, 5])
    row, col = torch.triu_indices(nspheres, nspheres, offset=1)
    pairs = torch.stack((row, col), dim=1)
    topo = _build_topology(sphere_links, pairs)
    padding = torch.zeros(nspheres)
    weight = torch.tensor([1.0])

    dist, vec, sparse = _buffers(batch, horizon, nspheres)
    self_collision_distance_link_aabb(
        dist,
        vec,
        sparse,
        spheres.to(DEVICE),
        padding.to(DEVICE),
        weight.to(DEVICE),
        topo["grouped_pairs"].to(DEVICE),
        topo["link_sphere_indices"].to(DEVICE),
        topo["link_sphere_offsets"].to(DEVICE),
        topo["link_pairs"].to(DEVICE),
        topo["link_pair_offsets"].to(DEVICE),
        256,
        batch,
        horizon,
        nspheres,
        6,
        topo["link_pairs"].shape[0],
        True,
        True,
        False,
    )
    # 三对相邻球各穿透 d = 0.08^2 - 0.05^2，sum 模式 out = 0.5 * w * 3d。
    expected = 0.5 * 3 * (0.08**2 - 0.05**2)
    _assert_close(dist, torch.full((batch, horizon, 1), expected), "out_distance", rel=1e-5)
    # 梯度：w * (p_other - p_self)，第 4 分量 -w，六个球都被标记。
    assert torch.all(sparse.cpu() == 1)
    _assert_close(vec[0, 0, 0], torch.tensor([0.05, 0.0, 0.0, -1.0]), "out_vec[0]", rel=1e-5)
    _assert_close(vec[0, 0, 1], torch.tensor([-0.05, 0.0, 0.0, -1.0]), "out_vec[1]", rel=1e-5)


def test_global_max_closed_form() -> None:
    """global-max 下的距离、梯度与 ``store_pair_distance`` 按 kernel 公式闭式检查。"""
    spheres = torch.tensor(
        [
            [
                [
                    [0.0, 0.0, 0.0, 0.1],
                    [0.05, 0.0, 0.0, 0.1],
                    [1.0, 0.0, 0.0, 0.1],
                    [1.0, 0.0, 0.0, -1.0],
                ]
            ]
        ]
    ).to(DEVICE)
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2], [2, 3]], dtype=torch.int16, device=DEVICE)
    padding = torch.tensor([0.0, 0.0, 0.0, 0.5], device=DEVICE)
    weight = torch.tensor([2.0], device=DEVICE)
    dist, vec, sparse = _buffers(1, 1, 4)
    pair_distance = torch.zeros(1, 1, 4, device=DEVICE)
    self_collision_distance(
        dist,
        vec,
        pair_distance,
        sparse,
        spheres,
        padding,
        weight,
        pairs,
        256,
        1,
        1,
        4,
        4,
        True,
        True,
        False,
        False,
    )
    d01 = 0.2**2 - 0.05**2
    _assert_close(dist, torch.tensor([[[0.5 * 2.0 * d01]]]), "out_distance", rel=1e-5)
    # pair (2, 3)：球 3 加 padding 后半径仍为负 -> 距离按 0 记。
    _assert_close(
        pair_distance,
        torch.tensor([[[d01, 0.2**2 - 1.0, 0.2**2 - 0.95**2, 0.0]]]),
        "pair_distance",
        rel=1e-5,
    )
    assert sparse.cpu().tolist() == [[[1, 1, 0, 0]]]
    _assert_close(vec[0, 0, 0], torch.tensor([0.1, 0.0, 0.0, -2.0]), "out_vec[0]", rel=1e-5)
    _assert_close(vec[0, 0, 1], torch.tensor([-0.1, 0.0, 0.0, -2.0]), "out_vec[1]", rel=1e-5)
    assert torch.all(vec.cpu()[0, 0, 2:] == 3.5)


def test_mode_validation() -> None:
    """两种 reduction 同时置位、或非 global-max 下要求存 pair 距离，都要像上游一样报错。"""
    dist, vec, sparse = _buffers(1, 1, 2)
    spheres = torch.zeros(1, 1, 2, 4, device=DEVICE)
    pairs = torch.tensor([[0, 1]], dtype=torch.int16, device=DEVICE)
    common = (
        spheres,
        torch.zeros(2, device=DEVICE),
        torch.ones(1, device=DEVICE),
        pairs,
        32,
        1,
        1,
        2,
        1,
    )
    with pytest.raises(ValueError):
        self_collision_distance(
            dist, vec, torch.zeros(1), sparse, *common, False, False, True, True
        )
    with pytest.raises(ValueError):
        self_collision_distance(
            dist, vec, torch.zeros(1), sparse, *common, True, False, True, False
        )
    with pytest.raises(ValueError):
        self_collision_distance(
            dist, vec, torch.zeros(1), sparse, *common, True, False, False, True
        )
