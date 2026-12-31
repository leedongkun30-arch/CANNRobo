# SPDX-License-Identifier: Apache-2.0
"""RNEA 前向的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 参考一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式（和 ``tests/test_pypto_kinematics.py`` 同构）：

- **golden 是纯 CPU torch**——就是 ``backends/torch_ref/dynamics.py`` 的实现，在
  ``torch.device("cpu")`` 上跑、不 import ``torch_npu``、不碰任何 npu 代码路径。
  输入工厂 :class:`_Model` 自带固定 seed，参考值和被测值用同一份输入。
- **阈值硬编码在本文件里**（:data:`REL`），不从环境变量或 fixture 取，也不按失败情况放宽。
  没被 kernel 写的槽位要求**逐元素精确**保持哨兵值。
  判据是"最大绝对误差 ≤ ``REL × max|参考值|``"而**不是**逐元素 ``atol + rtol·|ref|``，
  和 ``tests/test_geometry_aabb.py`` 同一口径：RNEA 的 ``tau`` 是叶到根一路累加的大力
  （``|f|`` 量级 10^3）互相抵消后的小量，fp32 下绝对误差跟着**最大**幅值走而不是跟着
  每个元素自己的幅值走，逐元素 rtol 对这种抵消型结果没有意义。实测 ``REL`` 的真实值在
  5e-7 量级（见 ``docs/pypto-notes.md``），这里留了一个数量级余量。
- **每个用例都跑真实规模**：默认 41 link 分叉树 × ``batch = 2048``，另有 franka 形状的
  串链（13 link / 7 关节 / batch 2000）与 golden 里那组 parity 形状（7 link / batch 16）。
  PyPTO 的几类静默错误是 1/1000 量级的，小样本过了什么都不能说明。

覆盖的语义：**分叉树**（多段 maximal chain、多层级调度）、固定 link、平移 / 旋转关节、
**mimic 倍率**（多个 link 共用一列广义坐标，``tau`` 要累加）、关节偏置、
两种 ``forward_cache`` stride（20 / 32）、``save_for_backward=False``（不碰缓存）、
``all_movable`` / ``direct_joints`` 两个特化开关、外力 ``f_ext``、
**``project_external_forces``**（固定体折叠的外力投影 CSR + ``X^T·f`` 变换）、
启动计数、``CANNROBO_PYPTO=0`` 能关掉分派、坏拓扑表直接抛错。

没有 npu 时**除源码哈希那条之外**整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的
``pypto_pro``），不是实现缺陷。运行方式见 ``docs/pypto-notes.md``。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.backends.torch_ref import dynamics as dyn

#: 需要真实硬件的用例都挂这个标记。**不是**模块级 ``pytestmark``：源码哈希那条用例在任何
#: 机器上都要跑（它不碰设备），这样 Mac 上的日常回归也能拦住陈旧的哈希登记。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 逆动力学测试",
)

#: 相对容差：最大绝对误差不得超过 ``REL × max|参考值|``（外加 1e-7 兜底全零张量）。
#: 实测真实值 5e-7 量级，留一个数量级余量。口径的理由见模块 docstring。
REL = 1.0e-5

#: 设备用**字符串**而不是 ``torch.device``：没装 torch_npu 的机器上 ``torch.device("npu:0")``
#: 在**导入期**就会抛，整个模块连 collect 都过不去（本该 skip 的变成 error）。
NPU = "npu:0"
CPU = "cpu"

#: 没被 kernel 写到的槽位必须保持这个哨兵值。
SENTINEL = -7.0


def _rotation(gen: torch.Generator) -> torch.Tensor:
    """随机 3x3 旋转矩阵（轴角，Rodrigues）。"""
    axis = torch.randn(3, generator=gen)
    axis = axis / axis.norm()
    angle = float(torch.empty(1).uniform_(-3.0, 3.0, generator=gen))
    k = torch.tensor(
        [
            [0.0, -float(axis[2]), float(axis[1])],
            [float(axis[2]), 0.0, -float(axis[0])],
            [-float(axis[1]), float(axis[0]), 0.0],
        ]
    )
    import math

    return (
        torch.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)
    ).to(torch.float32)


class _Model:
    """随机运动树与配套的全部动力学静态表（cpu 张量，dtype 与上游一致）。

    Attributes:
        order_levels: ``(level_starts, level_links)`` 的 maximal-chain 层级调度；
            由 :meth:`_schedule` 按"父段在子段之前的层"构造，与上游编码一致。
    """

    def __init__(
        self,
        seed: int,
        num_links: int = 41,
        num_dof: int = 9,
        batch: int = 2048,
        chain: bool = False,
        all_movable: bool = False,
        direct_joints: bool = False,
        n_fixed_extra: int = 6,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)

        def rand_int(high: int) -> int:
            return int(torch.randint(high, (1,), generator=gen))

        self.num_links = num_links
        self.num_dof = num_dof
        self.batch = batch
        self.all_movable = all_movable
        self.direct_joints = direct_joints

        if chain or direct_joints:
            parents = [0] + list(range(num_links - 1))
        else:
            parents = [0] + [
                link - 1 if rand_int(3) else rand_int(link) for link in range(1, num_links)
            ]
        self.parents = parents

        jtype = [-1] * num_links
        jmap = [-1] * num_links
        offset = torch.zeros(num_links, 2)
        offset[:, 0] = 1.0
        if direct_joints:
            assert num_dof == num_links, "direct_joints 要求 D == L"
            for link in range(num_links):
                jtype[link] = rand_int(6)
                jmap[link] = link
        elif all_movable:
            for link in range(num_links):
                jtype[link] = rand_int(6)
                jmap[link] = link % num_dof
                offset[link, 0] = -1.0 if rand_int(3) == 0 else 1.5
                offset[link, 1] = float(torch.empty(1).uniform_(-0.5, 0.5, generator=gen))
        else:
            movable = 0
            for link in range(1, num_links):
                remaining = num_links - link
                if (movable >= num_dof and rand_int(4) == 0) or movable + remaining < num_dof:
                    continue  # 固定 link
                jtype[link] = rand_int(6) if movable >= num_dof or remaining > num_dof else 3
                if movable < num_dof:
                    jmap[link] = movable
                    offset[link, 0] = -1.0 if rand_int(3) == 0 else 1.0
                else:
                    # mimic：共用一列广义坐标，倍率与偏置都不是 (1, 0)。
                    jmap[link] = rand_int(num_dof)
                    offset[link, 0] = float(
                        torch.empty(1).uniform_(-2.0, 2.0, generator=gen)
                    )
                    offset[link, 1] = float(
                        torch.empty(1).uniform_(-0.5, 0.5, generator=gen)
                    )
                movable += 1
            assert movable >= num_dof, "每一列广义坐标都要有 link 用到"
            assert any(t < 0 for t in jtype), "用例里应当有固定 link"
            assert sum(1 for k in range(num_links) if jmap[k] >= 0) > num_dof, "应当有 mimic"

        self.jtype = jtype
        self.jmap = jmap
        self.joint_map_type = torch.tensor(jtype, dtype=torch.int8)
        self.joint_map = torch.tensor(jmap, dtype=torch.int16)
        self.link_map = torch.tensor(parents, dtype=torch.int16)
        self.joint_offset_map = offset.reshape(-1).contiguous()

        fixed = torch.zeros(num_links, 3, 4)
        for link in range(num_links):
            fixed[link, :, :3] = _rotation(gen)
            fixed[link, :, 3] = torch.empty(3).uniform_(-0.4, 0.4, generator=gen)
        self.fixed_transforms = fixed.contiguous()

        self.link_masses_com = torch.cat(
            [
                torch.empty(num_links, 3).uniform_(-0.15, 0.15, generator=gen),
                torch.empty(num_links, 1).uniform_(0.2, 4.0, generator=gen),
            ],
            dim=1,
        ).contiguous()
        inertia = torch.zeros(num_links, 8)
        inertia[:, :3] = torch.empty(num_links, 3).uniform_(0.05, 0.6, generator=gen)
        inertia[:, 3:6] = torch.empty(num_links, 3).uniform_(-0.03, 0.03, generator=gen)
        self.link_inertias = inertia.contiguous()
        self.gravity = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 9.81])

        self.chain_map, self.level_starts, self.level_links = self._schedule()

        # ---- 外力投影的表：原模型多 n_fixed_extra 个被折叠掉的固定体。
        self.num_original_links = num_links + n_fixed_extra
        self.external_force_link_map = torch.tensor(
            list(range(num_links)), dtype=torch.int16
        )
        folded = [[] for _ in range(num_links)]
        owners = [-1] * self.num_original_links
        for k in range(num_links):
            owners[k] = k
        for idx in range(n_fixed_extra):
            owner = rand_int(num_links)
            folded[owner].append(num_links + idx)
            owners[num_links + idx] = owner
        starts = [0]
        links: list[int] = []
        for k in range(num_links):
            links.extend(folded[k])
            starts.append(len(links))
        self.external_force_starts = torch.tensor(starts, dtype=torch.int16)
        self.external_force_links = torch.tensor(links or [0], dtype=torch.int16)
        self.external_force_owners = torch.tensor(owners, dtype=torch.int16)
        transforms = torch.zeros(self.num_original_links, 12)
        for idx in range(self.num_original_links):
            transforms[idx, :9] = _rotation(gen).reshape(-1)
            transforms[idx, 9:] = torch.empty(3).uniform_(-0.2, 0.2, generator=gen)
        self.external_force_transforms = transforms.contiguous()

    def _schedule(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按上游编码构造 ``chain_map`` / ``level_starts`` / ``level_links``。

        maximal chain 的定义：段从"根"或"父有多个孩子的 link"开始，沿着独生子一路延伸到
        不再是独生子为止。段的层级是它在段树里的深度，同层的段互不依赖。
        ``level_links`` 每段存 ``(segment_root, segment_tail)``。
        """
        num_links = self.num_links
        parents = self.parents
        children: list[list[int]] = [[] for _ in range(num_links)]
        for link in range(1, num_links):
            children[parents[link]].append(link)

        segment_of = [-1] * num_links
        segments: list[tuple[int, int]] = []
        chain_next = [-1] * num_links
        for link in range(num_links):
            if link != 0 and len(children[parents[link]]) == 1:
                continue  # 落在父亲那一段里
            root = link
            tail = link
            segment_of[tail] = len(segments)
            while len(children[tail]) == 1:
                chain_next[tail] = children[tail][0]
                tail = children[tail][0]
                segment_of[tail] = len(segments)
            segments.append((root, tail))

        level = [0] * len(segments)
        for index, (root, _) in enumerate(segments):
            if root != 0:
                level[index] = level[segment_of[parents[root]]] + 1
        n_levels = max(level) + 1
        starts = [0] * (n_levels + 1)
        ordered: list[tuple[int, int]] = []
        for depth in range(n_levels):
            for index, (root, tail) in enumerate(segments):
                if level[index] == depth:
                    ordered.append((root, tail))
            starts[depth + 1] = len(ordered)
        flat: list[int] = []
        for root, tail in ordered:
            flat.extend((root, tail))
        return (
            torch.tensor(chain_next, dtype=torch.int16),
            torch.tensor(starts, dtype=torch.int16),
            torch.tensor(flat, dtype=torch.int16),
        )

    @property
    def n_levels(self) -> int:
        return int(self.level_starts.numel()) - 1

    def states(self, seed: int, with_fext: bool, fext_rows: int) -> dict:
        """随机 ``q / qd / qdd``（以及可选的 ``f_ext``）。"""
        gen = torch.Generator().manual_seed(seed)
        shape = (self.batch, self.num_dof)
        states = {
            "q": torch.empty(shape).uniform_(-2.5, 2.5, generator=gen),
            "qd": torch.empty(shape).uniform_(-1.5, 1.5, generator=gen),
            "qdd": torch.empty(shape).uniform_(-3.0, 3.0, generator=gen),
        }
        if with_fext:
            states["f_ext"] = torch.empty(self.batch, fext_rows, 6).uniform_(
                -5.0, 5.0, generator=gen
            )
        return states

    def tables(self, device: str) -> dict:
        """搬到 ``device`` 的静态表字典（直接当 ``launch_rnea_forward`` 的 kwargs 用）。"""
        names = (
            "fixed_transforms",
            "link_masses_com",
            "link_inertias",
            "joint_map_type",
            "joint_map",
            "link_map",
            "chain_map",
            "joint_offset_map",
            "gravity",
            "level_starts",
            "level_links",
        )
        return {name: getattr(self, name).to(device) for name in names}


def _run(model: _Model, device: str, states: dict, *, stride: int, save: bool, project: bool):
    """在 ``device`` 上跑一次 ``launch_rnea_forward``，返回 ``(tau, forward_cache)``。"""
    batch, dof, links = model.batch, model.num_dof, model.num_links
    tau = torch.full((batch, dof), SENTINEL, device=device)
    cache = torch.full((batch, links * stride), SENTINEL, device=device)
    kwargs = model.tables(device)
    fext = states.get("f_ext")
    if project:
        kwargs.update(
            external_force_link_map=model.external_force_link_map.to(device),
            external_force_starts=model.external_force_starts.to(device),
            external_force_links=model.external_force_links.to(device),
            external_force_transforms=model.external_force_transforms.to(device),
            num_original_links=model.num_original_links,
            project_external_forces=True,
        )
    dyn.launch_rnea_forward(
        tau=tau,
        q=states["q"].to(device),
        qd=states["qd"].to(device),
        qdd=states["qdd"].to(device),
        forward_cache=cache,
        batch_size=batch,
        num_links=links,
        num_dof=dof,
        n_levels=model.n_levels,
        threads_per_batch=32 if stride == 32 else 1,
        all_movable=model.all_movable,
        direct_joints=model.direct_joints,
        f_ext=None if fext is None else fext.to(device),
        save_for_backward=save,
        **kwargs,
    )
    return tau, cache


def _assert_close(actual: torch.Tensor, expect: torch.Tensor, name: str) -> float:
    """最大绝对误差不超过 ``REL × max|参考值|``；返回最大绝对误差。"""
    got = actual.detach().to(CPU)
    ref = expect.detach().to(CPU)
    assert got.shape == ref.shape, f"{name} 形状不符：{got.shape} vs {ref.shape}"
    error = float((got - ref).abs().max())
    scale = float(ref.abs().max())
    allowed = REL * scale + 1.0e-7
    assert error <= allowed, (
        f"{name} 超容差：最大绝对误差 {error:.3e} > {allowed:.3e}"
        f"（max|ref| = {scale:.3e}，REL = {REL:g}）"
    )
    return error


def _case(model: _Model, *, stride: int, save: bool = True, project: bool = False, seed: int = 11):
    """npu 与纯 CPU 参考各跑一次，比对 ``tau`` 与 ``forward_cache``。"""
    states = model.states(
        seed, with_fext=project, fext_rows=model.num_original_links if project else model.num_links
    )
    before = _stats()
    tau_npu, cache_npu = _run(model, NPU, states, stride=stride, save=save, project=project)
    assert dyn.LAST_PATH == "pypto", "应当走 PyPTO 路径"
    assert _stats() == before + 1, "每次调用应当恰好一次 kernel 启动"
    dyn.USE_PYPTO = False
    try:
        tau_cpu, cache_cpu = _run(model, CPU, states, stride=stride, save=save, project=project)
        assert dyn.LAST_PATH == "torch"
    finally:
        dyn.USE_PYPTO = True
    errors = {"tau": _assert_close(tau_npu, tau_cpu, "tau")}
    if save:
        errors["forward_cache"] = _assert_close(cache_npu, cache_cpu, "forward_cache")
    else:
        assert bool((cache_npu.to(CPU) == SENTINEL).all()), "不保存时不该碰 forward_cache"
    return errors


def _stats() -> int:
    from cannrobo.pypto import dynamics as pdyn

    return pdyn.STATS["rnea_forward"]


# ---------------------------------------------------------------------------
# 源码哈希：不挂硬件标记，任何机器上都跑（陈旧登记不能漏到板上才发现）
# ---------------------------------------------------------------------------


def test_source_hashes_are_registered_and_fresh() -> None:
    """``_build`` 的源码改了但登记的哈希没更新时必须失败。

    PyPTO 的构建缓存按 kernel 名做 key，改体不改名会静默复用旧二进制（见
    ``docs/pypto-notes.md`` §2.3）。这条用例不碰设备，所以在 Mac 上也会跑。
    """
    from cannrobo.pypto import dynamics as pdyn

    pypto.assert_fresh("rnea_forward")
    assert len(pdyn.RNEA_FORWARD_SOURCE_SHA) == 16


# ---------------------------------------------------------------------------
# 真实规模：分叉树与 franka 形状
# ---------------------------------------------------------------------------


@requires_npu
@pytest.mark.parametrize("stride", [32, 20])
def test_branched_tree_matches_cpu(stride: int) -> None:
    """41 link 分叉树 × batch 2048：多段多层级、固定 link、mimic、两种缓存 stride。"""
    model = _Model(seed=1)
    assert model.n_levels >= 3, "分叉树应当有多层段"
    _case(model, stride=stride)


@requires_npu
def test_franka_chain_matches_cpu() -> None:
    """franka 形状的串链：13 link / 7 关节 / batch 2000。"""
    model = _Model(seed=2, num_links=13, num_dof=7, batch=2000, chain=True)
    _case(model, stride=32)


@requires_npu
def test_golden_shape_matches_cpu() -> None:
    """golden 里那组 parity 形状：7 link / 7 关节 / batch 16、all_movable + direct_joints。"""
    model = _Model(seed=3, num_links=7, num_dof=7, batch=16, direct_joints=True, all_movable=True)
    _case(model, stride=32)


@requires_npu
def test_all_movable_with_mimic_matches_cpu() -> None:
    """``all_movable`` 但不是 ``direct_joints``：每个 link 都可动且共用 9 列坐标（重 mimic）。"""
    model = _Model(seed=4, num_links=23, num_dof=9, batch=1024, all_movable=True)
    _case(model, stride=20)


@requires_npu
def test_save_for_backward_false_leaves_cache() -> None:
    """``save_for_backward=False`` 时一个字节都不碰 ``forward_cache``。"""
    model = _Model(seed=5, num_links=19, num_dof=7, batch=512)
    _case(model, stride=32, save=False)


@requires_npu
@pytest.mark.parametrize("stride", [32, 20])
def test_external_forces_matches_cpu(stride: int) -> None:
    """``f_ext`` + ``project_external_forces``：固定体折叠的投影 CSR 与 ``X^T·f`` 变换。"""
    model = _Model(seed=6, num_links=29, num_dof=8, batch=1536, n_fixed_extra=9)
    _case(model, stride=stride, project=True)


@requires_npu
def test_small_batch_matches_cpu() -> None:
    """边界用例：batch = 1（只有一个 worker、一个线程干活）。"""
    model = _Model(seed=7, num_links=41, num_dof=9, batch=1)
    _case(model, stride=32)


@requires_npu
def test_repeated_calls_stay_correct() -> None:
    """同一份 kernel 连续调用多次：拓扑表缓存与暂存复用不会把结果带脏。

    另一个 agent 的 kernel 跑到第 330 次调用才出 NaN，所以这里跑 64 次并每次都比对。
    """
    model = _Model(seed=8, num_links=13, num_dof=7, batch=256, chain=True)
    for index in range(64):
        _case(model, stride=32, seed=100 + index)


# ---------------------------------------------------------------------------
# 分派开关与错误处理
# ---------------------------------------------------------------------------


@requires_npu
def test_env_switch_disables_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_PYPTO=0`` 时回到 torch 路径（A/B 对照用）。"""
    monkeypatch.setenv("CANNROBO_PYPTO", "0")
    model = _Model(seed=9, num_links=7, num_dof=7, batch=8, direct_joints=True, all_movable=True)
    before = _stats()
    _run(model, NPU, model.states(1, False, 7), stride=32, save=True, project=False)
    assert dyn.LAST_PATH == "torch"
    assert _stats() == before, "关掉分派后不应有 kernel 启动"


@requires_npu
def test_bad_schedule_raises() -> None:
    """层级调度展开出的 link 顺序不是排列时直接抛错，不静默算错。"""
    model = _Model(seed=10, num_links=9, num_dof=5, batch=4)
    model.level_links = torch.tensor([0, 0], dtype=torch.int16)
    model.level_starts = torch.tensor([0, 1], dtype=torch.int16)
    with pytest.raises(RuntimeError, match="排列"):
        _run(model, NPU, model.states(1, False, 9), stride=32, save=True, project=False)


@requires_npu
def test_non_contiguous_output_raises() -> None:
    """输出 buffer 不连续时直接抛错（上游的输出 buffer 都是连续的）。"""
    model = _Model(seed=12, num_links=7, num_dof=7, batch=16, direct_joints=True, all_movable=True)
    states = model.states(1, False, 7)
    tau = torch.full((16, 14), SENTINEL, device=NPU)[:, ::2]
    cache = torch.full((16, 7 * 32), SENTINEL, device=NPU)
    with pytest.raises(RuntimeError, match="连续"):
        dyn.launch_rnea_forward(
            tau=tau,
            q=states["q"].to(NPU),
            qd=states["qd"].to(NPU),
            qdd=states["qdd"].to(NPU),
            forward_cache=cache,
            batch_size=16,
            num_links=7,
            num_dof=7,
            n_levels=model.n_levels,
            threads_per_batch=32,
            all_movable=True,
            direct_joints=True,
            **model.tables(NPU),
        )
