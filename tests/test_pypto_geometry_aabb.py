# SPDX-License-Identifier: Apache-2.0
"""link-AABB 粗筛版自碰撞的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式（和 ``tests/test_pypto_geometry.py`` 同构）：

- **golden 是纯 CPU torch**——就是 ``backends/torch_ref/geometry.py`` 的
  ``self_collision_distance_link_aabb``，在 ``torch.device("cpu")`` 上跑、不 import
  ``torch_npu``。输入工厂自带固定 seed，参考值和被测值用同一份输入。
- **阈值硬编码在本文件里**（:data:`REL`），不从环境变量或 fixture 取，也不按失败情况放宽。
  判据是"最大绝对误差 ≤ ``REL × max|参考值|``"，和 ``tests/test_geometry_aabb.py`` 同一
  口径（理由见那个文件的模块 docstring：重复下标的累加不定序，少数元素会差 2–8 ulp）。
  ``sparse_index`` 是整型，要求**逐元素精确相等**。
- **每个用例都跑真实规模**：默认 65 球 / 12 link / ~1900 对 / ``num_bh = 2000``（和 golden 里
  franka 的量级同级），另有一组人形量级的形状（130 球 / 28 link / ~8000 对）。
  小样本只作为额外的边界用例。

覆盖：三种 reduction × 有无梯度、含半径为负的禁用球体、没有有效球体的 link、
CSR 只覆盖 pair 列表前缀（未覆盖的 pair 必须按不重叠处理）、启动计数
（3 次，per-sphere-max + 梯度时 4 次）、``CANNROBO_PYPTO=0`` 能关掉分派、
坏 link 表直接抛错。

没有 npu 时**除源码哈希那条之外**整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的
``pypto_pro``），不是实现缺陷。运行方式见 ``docs/pypto-notes.md``。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.backends.torch_ref import geometry as geo

#: 需要真实硬件的用例都挂这个标记。**不是**模块级 ``pytestmark``：源码哈希那条用例在任何
#: 机器上都要跑（它不碰设备），这样 Mac 上的日常回归也能拦住陈旧的哈希登记。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO link-AABB 测试",
)

#: 相对容差：最大绝对误差不得超过 ``REL × max|参考值|``（外加 1e-7 兜底全零张量）。
REL = 1.0e-6

#: 设备用**字符串**而不是 ``torch.device``（见 ``docs/pypto-notes.md`` §2.4）。
NPU = "npu:0"
CPU = "cpu"

#: ``out_vec`` 预填的非零值：验证"上次标记过的行清零、没标记的行不碰"这条语义。
STALE = 3.5


def _topology(sphere_links: torch.Tensor, pairs: torch.Tensor) -> dict:
    """复刻上游 ``configure_link_aabb``：link 球体 CSR、link 对 CSR、按 link 对分组的 pair。"""
    num_links = int(sphere_links.max()) + 1
    sphere_order = torch.argsort(sphere_links, stable=True)
    sphere_offsets = torch.zeros(num_links + 1, dtype=torch.int32)
    sphere_offsets[1:] = torch.cumsum(
        torch.bincount(sphere_links, minlength=num_links), dim=0
    ).to(torch.int32)

    pair_links = torch.sort(sphere_links[pairs], dim=1).values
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
        "pair_locations": pairs[pair_order].to(torch.int16),
        "num_collision_links": num_links,
        "num_link_pairs": int(link_pairs.shape[0]),
    }


class _Problem:
    """随机球体 + link 分组 + 全部跨 link 球体对（cpu 张量，dtype 与上游一致）。

    默认 65 球 / 12 link / ``num_bh = 2000``，约 1900 对，和 golden 里 franka 的量级同级。
    约 10% 的球体半径为负（禁用），并刻意让一个 link 的球体全部禁用，用来覆盖"没有有效
    球体的 link 与任何 link 都判不重叠"这条。
    """

    def __init__(
        self,
        seed: int,
        batch: int = 1000,
        horizon: int = 2,
        nspheres: int = 65,
        num_links: int = 12,
        trim_pairs: int = 0,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.batch, self.horizon, self.nspheres = batch, horizon, nspheres
        spheres = torch.rand(batch, horizon, nspheres, 4, generator=gen) * 0.6
        spheres[..., 3] = 0.02 + torch.rand(batch, horizon, nspheres, generator=gen) * 0.08
        sphere_links = torch.randint(0, num_links, (nspheres,), generator=gen)
        sphere_links[:num_links] = torch.arange(num_links)
        disabled = torch.rand(nspheres, generator=gen) < 0.1
        # 让 link 0 的球体全部禁用：它的包围盒必须被标成无效。
        disabled[sphere_links == 0] = True
        spheres[..., disabled, 3] = -100.0
        self.spheres = spheres.contiguous()
        self.padding = (torch.rand(nspheres, generator=gen) * 0.01).contiguous()
        self.weight = torch.tensor([37.0])

        row, col = torch.triu_indices(nspheres, nspheres, offset=1)
        keep = sphere_links[row] != sphere_links[col]
        pairs = torch.stack((row[keep], col[keep]), dim=1)
        self.tables = _topology(sphere_links, pairs)
        if trim_pairs:
            # CSR 只覆盖 pair 列表的前缀：剩下的 pair 在 kernel 里不会被访问，
            # 两条路径都必须按"不重叠"（d = 0）处理。
            keep_lp = max(self.tables["num_link_pairs"] - trim_pairs, 1)
            self.tables["link_pairs"] = self.tables["link_pairs"][:keep_lp]
            self.tables["link_pair_offsets"] = self.tables["link_pair_offsets"][: keep_lp + 1]
            self.tables["num_link_pairs"] = keep_lp
        self.num_pairs = int(self.tables["pair_locations"].shape[0])

    def buffers(self, device: str):
        """预分配输出 buffer；``out_vec`` 填非零值、``sparse_index`` 填 1（陈旧标记）。"""
        return (
            torch.full((self.batch, self.horizon, 1), -7.0, device=device),
            torch.full((self.batch, self.horizon, self.nspheres, 4), STALE, device=device),
            torch.ones(
                self.batch, self.horizon, self.nspheres, dtype=torch.uint8, device=device
            ),
        )

    def run(self, device: str, mode: str, compute_grad: bool):
        """在 ``device`` 上跑一次 ``self_collision_distance_link_aabb``。"""
        out_distance, out_vec, sparse = self.buffers(device)
        tables = {
            name: value.to(device) if isinstance(value, torch.Tensor) else value
            for name, value in self.tables.items()
        }
        geo.self_collision_distance_link_aabb(
            out_distance,
            out_vec,
            sparse,
            self.spheres.to(device),
            self.padding.to(device),
            self.weight.to(device),
            tables["pair_locations"],
            tables["link_sphere_indices"],
            tables["link_sphere_offsets"],
            tables["link_pairs"],
            tables["link_pair_offsets"],
            256,
            self.batch,
            self.horizon,
            self.nspheres,
            tables["num_collision_links"],
            tables["num_link_pairs"],
            compute_grad,
            mode == "sum",
            mode == "psm",
        )
        return out_distance, out_vec, sparse


def _assert_close(actual: torch.Tensor, expect: torch.Tensor, name: str) -> float:
    """最大绝对误差不超过 ``REL × max|参考值|``；返回最大绝对误差。"""
    got = actual.detach().to(CPU).double()
    ref = expect.detach().to(CPU).double()
    assert got.shape == ref.shape, f"{name} 形状不符：{got.shape} vs {ref.shape}"
    assert bool(torch.isfinite(got).all()), f"{name} 含非有限值"
    error = float((got - ref).abs().max())
    allowed = REL * float(ref.abs().max()) + 1.0e-7
    assert error <= allowed, f"{name} 最大误差 {error:.3e} 超过允许值 {allowed:.3e}"
    return error


def _stats() -> dict:
    from cannrobo.pypto import geometry_aabb

    return dict(geometry_aabb.STATS)


def _case(problem: _Problem, mode: str, compute_grad: bool) -> dict:
    """npu 与纯 CPU 参考各跑一次，比对三个输出；顺带检查启动次数。"""
    before = _stats()
    got = problem.run(NPU, mode, compute_grad)
    assert geo.LAST_PATH == "pypto", "应当走 PyPTO 路径"
    after = _stats()
    expect_launches = 4 if (mode == "psm" and compute_grad) else 3
    launched = sum(after[k] - before[k] for k in after)
    assert launched == expect_launches, f"启动次数应为 {expect_launches}，实际 {launched}"

    geo.USE_PYPTO = False
    try:
        ref = problem.run(CPU, mode, compute_grad)
        assert geo.LAST_PATH == "torch"
    finally:
        geo.USE_PYPTO = True

    errors = {
        "out_distance": _assert_close(got[0], ref[0], f"out_distance[{mode},g={compute_grad}]"),
        "out_vec": _assert_close(got[1], ref[1], f"out_vec[{mode},g={compute_grad}]"),
    }
    assert torch.equal(got[2].to(CPU), ref[2].to(CPU)), "sparse_index 必须逐元素相等"
    return errors


# ---------------------------------------------------------------------------
# 源码哈希：不挂硬件标记，任何机器上都跑
# ---------------------------------------------------------------------------


def test_source_hashes_are_registered_and_fresh() -> None:
    """两个 ``_build`` 的源码改了但登记的哈希没更新时必须失败（见 ``docs/pypto-notes.md`` §2.3）。"""
    from cannrobo.pypto import geometry_aabb, geometry_aabb_sphere

    pypto.assert_fresh("sc_aabb")
    pypto.assert_fresh("sc_aabb_sphere")
    assert len(geometry_aabb.AABB_SOURCE_SHA) == 16
    assert len(geometry_aabb_sphere.AABB_SPHERE_SOURCE_SHA) == 16


# ---------------------------------------------------------------------------
# 真实规模
# ---------------------------------------------------------------------------


@requires_npu
@pytest.mark.parametrize("compute_grad", [False, True])
@pytest.mark.parametrize("mode", ["max", "sum", "psm"])
def test_franka_scale_matches_cpu(mode: str, compute_grad: bool) -> None:
    """65 球 / 12 link / ~1900 对 / num_bh = 2000：三种 reduction × 有无梯度。"""
    _case(_Problem(seed=3), mode, compute_grad)


@requires_npu
@pytest.mark.parametrize("mode", ["max", "sum", "psm"])
def test_humanoid_scale_matches_cpu(mode: str) -> None:
    """人形量级：130 球 / 28 link / ~8000 对（这条路径就是给高自由度机器人用的）。"""
    _case(_Problem(seed=4, batch=128, horizon=2, nspheres=130, num_links=28), mode, True)


@requires_npu
def test_trimmed_link_pair_csr_matches_cpu() -> None:
    """link 对 CSR 只覆盖 pair 列表前缀：未覆盖的 pair 必须按不重叠处理。"""
    problem = _Problem(seed=5, trim_pairs=9)
    assert problem.tables["link_pair_offsets"][-1] < problem.num_pairs
    _case(problem, "sum", True)


@requires_npu
def test_small_batch_matches_cpu() -> None:
    """边界用例：num_bh = 1。"""
    _case(_Problem(seed=6, batch=1, horizon=1, nspheres=40, num_links=7), "max", True)


@requires_npu
def test_repeated_calls_stay_correct() -> None:
    """同一份 kernel 连续调用多次：暂存复用与陈旧标记清理不会把结果带脏。"""
    problem = _Problem(seed=7, batch=64, horizon=2, nspheres=65, num_links=12)
    for index in range(32):
        _case(problem, ("max", "sum", "psm")[index % 3], bool(index % 2))


# ---------------------------------------------------------------------------
# 分派开关与错误处理
# ---------------------------------------------------------------------------


@requires_npu
def test_env_switch_disables_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_PYPTO=0`` 时回到 torch 路径（A/B 对照用）。"""
    monkeypatch.setenv("CANNROBO_PYPTO", "0")
    problem = _Problem(seed=8, batch=4, horizon=1, nspheres=30, num_links=5)
    before = _stats()
    problem.run(NPU, "max", True)
    assert geo.LAST_PATH == "torch"
    assert _stats() == before, "关掉分派后不应有 kernel 启动"


@requires_npu
def test_bad_link_table_raises() -> None:
    """link 下标越界时直接抛错，不静默算错。"""
    problem = _Problem(seed=9, batch=4, horizon=1, nspheres=30, num_links=5)
    problem.tables["link_pairs"] = torch.full_like(problem.tables["link_pairs"], 99)
    with pytest.raises(RuntimeError, match="越界"):
        problem.run(NPU, "max", True)


@requires_npu
def test_both_reductions_raises() -> None:
    """两种 reduction 同时置位时像上游一样报错。"""
    problem = _Problem(seed=10, batch=4, horizon=1, nspheres=30, num_links=5)
    with pytest.raises(ValueError):
        out_distance, out_vec, sparse = problem.buffers(NPU)
        tables = {
            name: value.to(NPU) if isinstance(value, torch.Tensor) else value
            for name, value in problem.tables.items()
        }
        geo.self_collision_distance_link_aabb(
            out_distance,
            out_vec,
            sparse,
            problem.spheres.to(NPU),
            problem.padding.to(NPU),
            problem.weight.to(NPU),
            tables["pair_locations"],
            tables["link_sphere_indices"],
            tables["link_sphere_offsets"],
            tables["link_pairs"],
            tables["link_pair_offsets"],
            256,
            problem.batch,
            problem.horizon,
            problem.nspheres,
            tables["num_collision_links"],
            tables["num_link_pairs"],
            True,
            True,
            True,
        )
