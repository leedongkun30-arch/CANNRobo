# SPDX-License-Identifier: Apache-2.0
"""运动学四个入口的 PyPTO-Pro kernel：npu 上确实走了 PyPTO、与**纯 CPU** torch 参考一致。

照 ``docs/pypto-notes.md`` §2.4 的测试范式（和 ``tests/test_pypto_geometry.py`` 同构）：

- **golden 是纯 CPU torch**——就是 ``backends/torch_ref/kinematics.py`` 的实现，在
  ``torch.device("cpu")`` 上跑、不 import ``torch_npu``、不碰任何 npu 代码路径。
  输入工厂 :class:`_Tree` 自带固定 seed，参考值和被测值用同一份输入。
- **阈值硬编码在本文件里**（:data:`ATOL` / :data:`RTOL` / :data:`GRAD_ATOL` /
  :data:`GRAD_RTOL`，取 golden 的前向 / 梯度容差），不从环境变量或 fixture 取，
  也不按失败情况放宽。没被 kernel 写的槽位要求**逐元素精确**保持哨兵值。
- **每个用例都跑真实规模**：默认 ``num_bh = 2016``（``batch=1008 × horizon=2``），
  和 golden 里 IK 的 batch 量级同级；另有一组 franka 形状的串链
  （13 link / 7 关节 / 65 球 / ``num_bh = 2000``）单独覆盖"真实机器人"的形状。
  小样本只作为额外的边界用例。PyPTO 的几类静默错误是 1/1000 量级的，小样本过了什么都不能说明。

覆盖 golden 里没有的拓扑与开关：**41 个 link 的随机分叉树**（influence bitmask 跨两个字）、
固定 / 平移 / 旋转 / mimic 关节、多 env 球体选择、``compute_com``、
``write_global_cumul=False``、``num_spheres=0``、球体输出 buffer 比 ``num_spheres`` 宽、
``SingleLinkPerJoint`` 特化（反向的关节 CSR 每行恰好一个 link）、
``grad_spheres_addend`` 有 / 无、启动计数、``CANNROBO_PYPTO=0`` 能关掉分派、坏拓扑表直接抛错。

没有 npu 时**除源码哈希那条之外**整组 skip —— 这是**硬件条件**（需要昇腾卡 + 容器内的
``pypto_pro``），不是实现缺陷。运行方式见 ``docs/pypto-notes.md``。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import pypto
from cannrobo.backends.torch_ref import kinematics as kin
from cannrobo.pypto import kinematics_wrench_links as kwl

#: 需要真实硬件的用例都挂这个标记。**不是**模块级 ``pytestmark``：源码哈希那条用例在任何
#: 机器上都要跑（它不碰设备），这样 Mac 上的日常回归也能拦住陈旧的哈希登记。
requires_npu = pytest.mark.skipif(
    not pypto.is_available(),
    reason="硬件条件：需要昇腾 npu 与容器内的 pypto_pro，跳过 PyPTO 运动学测试",
)

#: 前向输出的容差，与 ``cannrobo.golden.compare.FORWARD_TOL`` 同值。
ATOL = 1.0e-5
RTOL = 1.0e-4
#: 梯度输出的容差，比前向松一档（与 ``GRADIENT_TOL`` 同值）。
GRAD_ATOL = 1.0e-4
GRAD_RTOL = 1.0e-3

#: 设备用**字符串**而不是 ``torch.device``：没装 torch_npu 的机器上 ``torch.device("npu:0")``
#: 在**导入期**就会抛，整个模块连 collect 都过不去（本该 skip 的变成 error）。
NPU = "npu:0"
CPU = "cpu"

#: 没被 kernel 写到的槽位必须保持这个哨兵值。
SENTINEL = -7.0


class _Tree:
    """随机分叉运动树与配套的全部静态表（cpu 张量，dtype 与上游一致）。

    默认是 41 link / 9 关节 / 4 工具系 / 23 球 / 3 env 的分叉树，``num_bh = 2016``：
    link 数超过 32 所以 influence bitmask 跨两个字，关节里有固定 / 平移 / 旋转 / mimic。
    """

    def __init__(
        self,
        seed: int,
        num_links: int = 41,
        n_joints: int = 9,
        n_tool: int = 4,
        num_spheres: int = 23,
        num_envs: int = 3,
        batch: int = 1008,
        horizon: int = 2,
        chain: bool = False,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)

        def rand_int(high: int) -> int:
            return int(torch.randint(high, (1,), generator=gen))

        self.num_links, self.n_joints, self.n_tool = num_links, n_joints, n_tool
        self.num_spheres, self.num_envs = num_spheres, num_envs
        self.horizon, self.batch_size = horizon, batch * horizon

        if chain:
            # franka 那种串链：每个 link 的父就是前一个。
            parents = [0] + list(range(num_links - 1))
        else:
            parents = [0] + [
                link - 1 if rand_int(3) else rand_int(link) for link in range(1, num_links)
            ]
        # 关节：约 1/4 固定，其余平移 / 旋转；前 n_joints 个可动 link 各占一列，之后的是 mimic。
        jtype = [-1] * num_links
        jmap = [-1] * num_links
        offset = torch.zeros(num_links, 2)
        offset[:, 0] = 1.0
        movable = 0
        for link in range(1, num_links):
            remaining = num_links - link
            if movable >= n_joints and rand_int(4) == 0 or movable + remaining < n_joints:
                continue
            jtype[link] = rand_int(6) if movable >= n_joints or remaining > n_joints else 3
            if movable < n_joints:
                jmap[link] = movable
                offset[link, 0] = -1.0 if rand_int(3) == 0 else 1.0
            else:
                # mimic：一半模仿自己祖先链上的关节（同一工具系的雅可比列里出现多个 link）。
                ancestor = parents[link]
                while ancestor and jmap[ancestor] < 0:
                    ancestor = parents[ancestor]
                on_chain = jmap[ancestor] >= 0 and rand_int(2) == 0
                jmap[link] = jmap[ancestor] if on_chain else rand_int(n_joints)
                offset[link, 0] = float(torch.empty(1).uniform_(-2.0, 2.0, generator=gen))
                offset[link, 1] = float(torch.empty(1).uniform_(-0.5, 0.5, generator=gen))
            movable += 1
        assert any(t >= 3 for t in jtype), "用例里应当有旋转关节"
        if num_links > 20:
            # link 够多时随机一定铺满三种关节；13 link 的串链（franka 形状）link 太少，
            # 不强求，那一组的意义是形状和量级而不是关节种类覆盖。
            assert any(0 <= t <= 2 for t in jtype), "用例里应当有平移关节"
            assert any(t < 0 for t in jtype), "用例里应当有固定关节"
            assert movable > n_joints, "用例里应当有 mimic 关节"

        rot = torch.linalg.qr(torch.randn(num_links, 3, 3, generator=gen)).Q
        rot = rot * torch.linalg.det(rot)[:, None, None]
        trans = torch.randn(num_links, 3, 1, generator=gen) * 0.3
        self.fixed_transform = torch.cat([rot, trans], dim=-1).contiguous()
        self.joint_map_type = torch.tensor(jtype, dtype=torch.int8)
        self.joint_map = torch.tensor(jmap, dtype=torch.int16)
        self.link_map = torch.tensor(parents, dtype=torch.int16)
        self.joint_offset_map = offset.reshape(-1).contiguous()
        # 工具系：最深的那个 link 加随机几个。
        tools = torch.randperm(num_links - 2, generator=gen)[: n_tool - 1] + 1
        tools = torch.cat([torch.tensor([num_links - 1]), tools])[:n_tool]
        self.tool_frame_map = tools.to(torch.int16)
        self.link_sphere_map = torch.randint(
            num_links, (num_spheres,), generator=gen, dtype=torch.int16
        )
        spheres = torch.randn(num_envs, num_spheres, 4, generator=gen) * 0.2
        spheres[..., 3] = spheres[..., 3].abs() + 0.01
        self.robot_spheres = spheres
        masses = torch.randn(num_links, 4, generator=gen) * 0.2
        masses[:, 3] = torch.rand(num_links, generator=gen) * 3.0
        masses[::5, 3] = 0.0  # 无质量的 link 不计入质心
        self.link_masses_com = masses
        self.env_query_idx = torch.randint(num_envs, (batch,), generator=gen, dtype=torch.int32)
        self.joint_vec = torch.randn(self.batch_size, n_joints, generator=gen)

        # 祖先链（含自身）与子树 bitmask。
        chains: list[list[int]] = [[0]]
        for link in range(1, num_links):
            chains.append([*chains[parents[link]], link])
        words = (num_links + 31) // 32
        influence = [[0] * words for _ in range(num_links)]
        for link, ancestors in enumerate(chains):
            for ancestor in ancestors:
                influence[ancestor][link // 32] |= 1 << (link % 32)
        signed = [[w - (1 << 32) if w >= 1 << 31 else w for w in row] for row in influence]
        self.joint_link_influence_words = torch.tensor(signed, dtype=torch.int32)

        # CSR：工具系 t 的祖先链上属于关节 j 的 link；关节 j 的全部 link。
        tool_data: list[int] = []
        tool_offsets = [0]
        for tool in tools.tolist():
            for joint in range(n_joints):
                tool_data += [link for link in chains[tool] if jmap[link] == joint]
                tool_offsets.append(len(tool_data))
        self.tool_joint_links_data = torch.tensor(tool_data, dtype=torch.int16)
        self.tool_joint_links_offsets = torch.tensor(tool_offsets, dtype=torch.int16)
        joint_data: list[int] = []
        joint_offsets = [0]
        for joint in range(n_joints):
            joint_data += [link for link in range(num_links) if jmap[link] == joint]
            joint_offsets.append(len(joint_data))
        self.joint_links_data = torch.tensor(joint_data, dtype=torch.int16)
        self.joint_links_offsets = torch.tensor(joint_offsets, dtype=torch.int16)

    # -- 搬运与 buffer --------------------------------------------------------------

    def on(self, device) -> dict[str, torch.Tensor]:
        """全部静态表与 ``joint_vec`` 搬到 ``device``。"""
        return {k: v.to(device) for k, v in vars(self).items() if isinstance(v, torch.Tensor)}

    def buffers(self, device, sphere_slots: int | None = None) -> dict:
        """前向输出缓冲，填 :data:`SENTINEL` 以便看出哪些没被写。"""
        b, slots = self.batch_size, sphere_slots or self.num_spheres

        def full(*shape: int) -> torch.Tensor:
            return torch.full(shape, SENTINEL, device=device)

        return {
            "link_pos": full(b, self.n_tool, 3),
            "link_quat": full(b, self.n_tool, 4),
            "spheres": full(b, slots, 4),
            "com": full(b, 4),
            "jacobian": full(b, self.n_tool, 6, self.n_joints),
            "cumul": full(b, self.num_links, 3, 4),
        }

    # -- 四个入口 ------------------------------------------------------------------

    def forward(self, device, out: dict, x: dict | None = None, **kwargs) -> None:
        x = x or self.on(device)
        kin.launch_kinematics_forward(
            out["link_pos"],
            out["link_quat"],
            out["com"],
            out["cumul"],
            x["joint_vec"],
            x["fixed_transform"],
            x["link_masses_com"],
            x["joint_map_type"],
            x["joint_map"],
            x["link_map"],
            x["tool_frame_map"],
            x["joint_offset_map"],
            self.batch_size,
            self.horizon,
            self.n_joints,
            **kwargs,
        )

    def forward_spheres(self, device, out: dict, x: dict | None = None, **kwargs) -> None:
        x = x or self.on(device)
        kin.launch_kinematics_forward_spheres(
            out["link_pos"],
            out["link_quat"],
            out["spheres"],
            out["com"],
            out["cumul"],
            x["joint_vec"],
            x["fixed_transform"],
            x["robot_spheres"],
            x["link_masses_com"],
            x["joint_map_type"],
            x["joint_map"],
            x["link_map"],
            x["tool_frame_map"],
            x["link_sphere_map"],
            x["joint_offset_map"],
            x["env_query_idx"],
            kwargs.pop("num_envs", self.num_envs),
            self.batch_size,
            self.horizon,
            self.n_joints,
            kwargs.pop("num_spheres", self.num_spheres),
            **kwargs,
        )

    def forward_jacobian(self, device, out: dict, x: dict | None = None, **kwargs) -> None:
        x = x or self.on(device)
        kin.launch_kinematics_forward_spheres_jacobian(
            out["link_pos"],
            out["link_quat"],
            out["spheres"],
            out["com"],
            out["jacobian"],
            out["cumul"],
            x["joint_vec"],
            x["fixed_transform"],
            x["robot_spheres"],
            x["link_masses_com"],
            x["joint_map_type"],
            x["joint_map"],
            x["link_map"],
            x["tool_frame_map"],
            x["link_sphere_map"],
            x["tool_joint_links_data"],
            x["tool_joint_links_offsets"],
            x["joint_offset_map"],
            x["env_query_idx"],
            self.num_envs,
            self.batch_size,
            self.horizon,
            self.n_joints,
            kwargs.pop("num_spheres", self.num_spheres),
            **kwargs,
        )

    def wrench_inputs(self, seed: int) -> dict[str, torch.Tensor]:
        """反向的余切输入（cpu）；``cumul`` / ``com`` 取 cpu torch 前向的结果。"""
        gen = torch.Generator().manual_seed(seed)
        out = self.buffers(CPU)
        self.forward_spheres(CPU, out, compute_com=True)
        grad_spheres = torch.randn(self.batch_size, self.num_spheres, 4, generator=gen)
        grad_spheres[:, ::3] = 0.0  # 上游对零梯度球体走跳过分支
        grad_quat = torch.randn(self.batch_size, self.n_tool, 4, generator=gen)
        grad_pos = torch.randn(self.batch_size, self.n_tool, 3, generator=gen)
        grad_quat[:, 0] = 0.0
        grad_pos[:, 0] = 0.0
        return {
            "grad_pos": grad_pos,
            "grad_quat": grad_quat,
            "grad_spheres": grad_spheres,
            "grad_addend": torch.randn(self.batch_size, self.num_spheres, 4, generator=gen),
            "grad_com": torch.randn(self.batch_size, 4, generator=gen),
            "com": out["com"],
            "cumul": out["cumul"],
        }

    def wrench(
        self,
        device,
        grads: dict[str, torch.Tensor],
        grad_out: torch.Tensor | None = None,
        x: dict | None = None,
        compute_com: bool = True,
        addend: bool = True,
        num_spheres: int | None = None,
    ) -> torch.Tensor:
        x = x or self.on(device)
        g = {k: v.to(device) for k, v in grads.items()}
        if grad_out is None:
            grad_out = torch.full(
                (self.batch_size, self.n_joints), SENTINEL, device=device
            )
        kin.launch_kinematics_link_wrench_backward(
            grad_out,
            g["grad_pos"],
            g["grad_quat"],
            g["grad_spheres"],
            g["grad_com"],
            g["com"],
            g["cumul"],
            x["robot_spheres"],
            x["link_masses_com"],
            x["joint_map_type"],
            x["joint_link_influence_words"],
            x["joint_links_data"],
            x["joint_links_offsets"],
            x["joint_offset_map"],
            x["tool_frame_map"],
            x["link_sphere_map"],
            x["env_query_idx"],
            self.batch_size,
            self.horizon,
            self.num_envs,
            self.n_joints,
            self.num_spheres if num_spheres is None else num_spheres,
            compute_com,
            None,
            g["grad_addend"] if addend else None,
        )
        return grad_out


def _close(actual: torch.Tensor, expected: torch.Tensor, name: str, atol: float, rtol: float):
    """比对单个张量，不一致时报出最大绝对 / 相对误差。"""
    torch.npu.synchronize()
    got = actual.cpu()
    assert got.shape == expected.shape, f"{name}: 形状 {got.shape} != {expected.shape}"
    diff = (got - expected).abs()
    denom = expected.abs().clamp_min(1e-30)
    ok = diff <= atol + rtol * expected.abs()
    assert bool(ok.all()), (
        f"{name}: 最大绝对误差 {float(diff.max()):.3e}（阈值 {atol:.1e}）、"
        f"最大相对误差 {float((diff / denom).max()):.3e}（阈值 {rtol:.1e}）、"
        f"{int((~ok).sum())}/{ok.numel()} 个元素超差"
    )


def _match(actual: dict, expected: dict, names, tag: str, atol=ATOL, rtol=RTOL) -> None:
    for name in names:
        _close(actual[name], expected[name], f"pypto.{tag}.{name}", atol, rtol)


def _dispatched_pypto() -> None:
    assert kin.LAST_PATH == "pypto", f"没走 PyPTO，走的是 {kin.LAST_PATH}"


# ======================================================================================
# 源码哈希（不挂硬件标记：Mac 上的日常回归也要拦住陈旧登记）
# ======================================================================================


def test_source_hashes_are_registered_and_fresh() -> None:
    """两个 kernel 的源码哈希与登记值一致。

    PyPTO 的构建缓存按 kernel 名做 key，改了函数体不改名会**静默**复用上一次编译的二进制，
    而且结果逐位可复现——和"我的改动没生效"完全无法区分。这条用例是那道闸门。
    """
    from cannrobo.pypto import kinematics, kinematics_wrench  # noqa: F401 — 触发登记

    for name in ("kin_forward", "kin_wrench"):
        pypto.assert_fresh(name)


# ======================================================================================
# 前向：FK
# ======================================================================================


@requires_npu
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_matches_cpu(seed: int) -> None:
    """``launch_kinematics_forward``：位姿 / 质心 / 累积变换与 cpu torch 一致，一次启动。"""
    tree = _Tree(seed)
    assert tree.joint_link_influence_words.shape[1] == 2, "bitmask 应当跨两个字"
    expected = tree.buffers(CPU)
    tree.forward(CPU, expected, compute_com=True)
    assert float(expected["com"][:, 3].min()) > 0

    from cannrobo.pypto.kinematics import STATS

    actual = tree.buffers(NPU)
    before = STATS["kin_forward"]
    tree.forward(NPU, actual, compute_com=True)
    _dispatched_pypto()
    assert STATS["kin_forward"] == before + 1
    _match(actual, expected, ("link_pos", "link_quat", "com", "cumul"), "forward")


@requires_npu
def test_forward_without_com_leaves_buffer_untouched() -> None:
    """``compute_com=False`` 时质心缓冲一个字节都不碰。"""
    tree = _Tree(3)
    expected = tree.buffers(CPU)
    tree.forward(CPU, expected, compute_com=True)
    actual = tree.buffers(NPU)
    tree.forward(NPU, actual)
    _match(actual, expected, ("link_pos", "link_quat", "cumul"), "forward_nocom")
    assert bool((actual["com"] == SENTINEL).all())


# ======================================================================================
# 前向：球体
# ======================================================================================


@requires_npu
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_spheres_multi_env_matches_cpu(seed: int) -> None:
    """多 env 球体 + 质心；输出缓冲比 ``num_spheres`` 宽时多出的槽位不动。"""
    tree = _Tree(seed + 10)
    slots = tree.num_spheres + 5
    expected = tree.buffers(CPU, slots)
    tree.forward_spheres(CPU, expected, compute_com=True)
    actual = tree.buffers(NPU, slots)
    tree.forward_spheres(NPU, actual, compute_com=True)
    _dispatched_pypto()
    _match(actual, expected, ("link_pos", "link_quat", "spheres", "com", "cumul"), "sph")
    torch.npu.synchronize()
    assert bool((actual["spheres"][:, tree.num_spheres :].cpu() == SENTINEL).all())
    # 多 env 确实生效：不同 env 的 batch 用了不同的球体半径。
    assert int(tree.env_query_idx.unique().numel()) > 1
    radius = tree.robot_spheres[tree.env_query_idx.long(), :, 3].repeat_interleave(
        tree.horizon, dim=0
    )
    assert torch.equal(actual["spheres"][:, : tree.num_spheres, 3].cpu(), radius)


@requires_npu
def test_forward_spheres_single_env() -> None:
    """``num_envs=1`` 时一律用第 0 套球体配置（不读 ``env_query_idx``）。"""
    tree = _Tree(13)
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected, num_envs=1)
    actual = tree.buffers(NPU)
    tree.forward_spheres(NPU, actual, num_envs=1)
    _match(actual, expected, ("spheres", "cumul", "link_pos"), "sph_env1")


@requires_npu
@pytest.mark.parametrize("count", [3, 65])
def test_forward_spheres_strided_tail(monkeypatch, count: int) -> None:
    """用两个 block 处理 15 个状态，检查跨步、尾球、环境索引和内部累积变换。"""
    from cannrobo.pypto import kinematics as kernel

    monkeypatch.setattr(kernel, "block_budget", lambda: 2)
    tree = _Tree(61, num_links=13, n_joints=7, num_spheres=count, batch=5, horizon=3)
    tree.env_query_idx[:] = torch.tensor([1, 2, 0, 2, 1])
    expected = tree.buffers(CPU, count + 2)
    actual = tree.buffers(NPU, count + 2)
    for device, out in [(CPU, expected), (NPU, actual)]:
        tree.forward_spheres(device, out, write_global_cumul=False)
    _dispatched_pypto()
    _match(actual, expected, ("link_pos", "link_quat", "spheres"), "strided_tail")
    spheres = actual["spheres"].cpu()
    assert torch.equal(spheres[:, :count, 3], expected["spheres"][:, :count, 3])
    assert (spheres[:, count:] == SENTINEL).all()
    assert (actual["cumul"].cpu() == SENTINEL).all()


@requires_npu
def test_forward_spheres_switches() -> None:
    """``write_global_cumul=False`` 不写累积变换；``num_spheres=0`` 不写球体。"""
    tree = _Tree(21)
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected)

    actual = tree.buffers(NPU)
    tree.forward_spheres(NPU, actual, write_global_cumul=False)
    _match(actual, expected, ("link_pos", "link_quat", "spheres"), "no_cumul")
    torch.npu.synchronize()
    assert bool((actual["cumul"] == SENTINEL).all())

    actual = tree.buffers(NPU)
    tree.forward_spheres(NPU, actual, num_spheres=0)
    _match(actual, expected, ("link_pos", "link_quat", "cumul"), "no_spheres")
    torch.npu.synchronize()
    assert bool((actual["spheres"] == SENTINEL).all())


# ======================================================================================
# 前向：雅可比
# ======================================================================================


@requires_npu
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_spheres_jacobian_matches_cpu(seed: int) -> None:
    """雅可比（含 mimic 多 link 列、平移关节列、空列）与 cpu torch 一致。"""
    tree = _Tree(seed + 30)
    expected = tree.buffers(CPU)
    tree.forward_jacobian(CPU, expected, compute_com=True)
    actual = tree.buffers(NPU)
    tree.forward_jacobian(NPU, actual, compute_com=True)
    _dispatched_pypto()
    names = ("link_pos", "link_quat", "spheres", "com", "jacobian", "cumul")
    _match(actual, expected, names, "jac")
    rows = tree.tool_joint_links_offsets.diff()
    assert int(rows.max()) > 1 and int(rows.min()) == 0  # 用例里有 mimic 列和空列


# ======================================================================================
# 反向：link wrench
# ======================================================================================


@requires_npu
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("compute_com", [True, False])
@pytest.mark.parametrize("addend", [True, False])
def test_link_wrench_backward_matches_cpu(seed: int, compute_com: bool, addend: bool) -> None:
    """关节梯度与 cpu torch 一致（梯度容差），一次启动，所有关节列都被写。"""
    tree = _Tree(seed + 50)
    rows = tree.joint_links_offsets.diff()
    assert int(rows.max()) > 1, "用例里应当有 mimic（一个关节多个 link）"
    grads = tree.wrench_inputs(seed)
    expected = tree.wrench(CPU, grads, compute_com=compute_com, addend=addend)
    assert float(expected.abs().max()) > 1.0

    from cannrobo.pypto.kinematics import STATS

    before = STATS["kin_wrench"]
    actual = tree.wrench(NPU, grads, compute_com=compute_com, addend=addend)
    _dispatched_pypto()
    assert STATS["kin_wrench"] == before + 1
    _close(actual, expected, "pypto.wrench.grad_out", GRAD_ATOL, GRAD_RTOL)


@requires_npu
@pytest.mark.parametrize("num_links", [kwl.MAX_LINKS, kwl.MAX_LINKS + 1])
def test_link_wrench_backward_partial_block(num_links: int) -> None:
    """片上版本的 link 数上限两侧各验一次，batch 9 让最后一个 block 只有部分 lane 有活。

    ``MAX_LINKS`` 是**实测**的（见 :data:`~cannrobo.pypto.kinematics_wrench_links.MAX_LINKS`）：
    原作者按 64 设计、在 950DT + PyPTO 0.3 上验过，但 950PR + PyPTO 0.2.1 上 48 个 link
    就会把卡打挂（``error code 507035``）。所以这里跟着那个常量走，而不是写死 64——
    换硬件重新量之后这条测试自动跟着挪。
    """
    tree = _Tree(55, num_links=num_links, batch=9, horizon=1)
    grads = tree.wrench_inputs(56)
    expected = tree.wrench(CPU, grads)
    actual = tree.wrench(NPU, grads)
    _close(actual, expected, "pypto.wrench.partial_block", GRAD_ATOL, GRAD_RTOL)


@requires_npu
def test_link_wrench_backward_without_spheres() -> None:
    """``num_spheres=0``：只有工具位姿与质心的余切进 wrench。"""
    tree = _Tree(55)
    grads = tree.wrench_inputs(56)
    expected = tree.wrench(CPU, grads, num_spheres=0)
    actual = tree.wrench(NPU, grads, num_spheres=0)
    _close(actual, expected, "pypto.wrench.no_spheres", GRAD_ATOL, GRAD_RTOL)


@requires_npu
def test_link_wrench_backward_single_link_per_joint() -> None:
    """``SingleLinkPerJoint`` 特化：关节 CSR 的 ``data`` 长度恰为关节数时**忽略 offsets**。

    上游（和 ``torch_ref`` 的 ``_JointLinkPlan(single_link_special=True)``）在这种形状下直接
    用 ``data[j]``，不读 ``offsets``。golden 里 franka 的 offsets 恰好等于 ``arange``，所以
    parity 覆盖不到"offsets 被忽略"这件事；这里故意把 offsets 填成全 0，两条路径都应当照旧
    按 ``data[j]`` 取 link。
    """
    tree = _Tree(57)
    # 每个关节只留第一个 link（去掉 mimic），data 长度就等于关节数。
    data = [
        next(link for link in range(tree.num_links) if tree.joint_map[link] == joint)
        for joint in range(tree.n_joints)
    ]
    tree.joint_links_data = torch.tensor(data, dtype=torch.int16)
    tree.joint_links_offsets = torch.zeros(tree.n_joints + 1, dtype=torch.int16)
    grads = tree.wrench_inputs(58)
    expected = tree.wrench(CPU, grads)
    actual = tree.wrench(NPU, grads)
    _close(actual, expected, "pypto.wrench.single_link", GRAD_ATOL, GRAD_RTOL)
    assert float(expected.abs().max()) > 1.0


@requires_npu
def test_link_wrench_backward_matches_autograd_of_cpu_forward() -> None:
    """前向 + 反向自洽：反向结果等于对 cpu torch 前向做 autograd 的梯度。"""
    tree = _Tree(60, num_envs=1, batch=64, horizon=2)
    x = tree.on(CPU)
    q = x["joint_vec"].clone().requires_grad_(True)
    cumul = kin._forward_cumul(
        q,
        x["fixed_transform"],
        x["joint_map_type"],
        x["joint_map"],
        x["link_map"],
        x["joint_offset_map"],
        tree.batch_size,
        tree.n_joints,
    )
    centers = torch.cat(
        [x["robot_spheres"][0, :, :3], torch.ones(tree.num_spheres, 1)], dim=-1
    ).expand(tree.batch_size, -1, -1)
    world = (cumul[:, x["link_sphere_map"].long()] * centers[:, :, None, :]).sum(-1)
    gen = torch.Generator().manual_seed(61)
    grad_spheres = torch.zeros(tree.batch_size, tree.num_spheres, 4)
    grad_spheres[..., :3] = torch.randn(tree.batch_size, tree.num_spheres, 3, generator=gen)
    (expected,) = torch.autograd.grad((world * grad_spheres[..., :3]).sum(), q)

    out = tree.buffers(NPU)
    tree.forward_spheres(NPU, out, num_envs=1)
    zeros_pos = torch.zeros(tree.batch_size, tree.n_tool, 3)
    grads = {
        "grad_pos": zeros_pos,
        "grad_quat": torch.zeros(tree.batch_size, tree.n_tool, 4),
        "grad_spheres": grad_spheres,
        "grad_addend": grad_spheres,
        "grad_com": torch.zeros(tree.batch_size, 4),
        "com": torch.zeros(tree.batch_size, 4),
        "cumul": out["cumul"],
    }
    tree.num_envs = 1
    actual = tree.wrench(NPU, grads, compute_com=False, addend=False)
    _close(actual, expected, "pypto.wrench.autograd", GRAD_ATOL, GRAD_RTOL)


# ======================================================================================
# franka 形状的串链（和 golden 同量级）
# ======================================================================================


@requires_npu
def test_franka_shaped_chain_all_entries() -> None:
    """13 link / 7 关节 / 1 工具 / 65 球 / ``num_bh = 2000``：四个入口都与 cpu 一致。

    这是 golden 里 IK 的真实形状与量级（``golden_min/franka_v7`` 的最大用例是
    65 球 / batch 32，IK 实际跑到 2000）。串链 + 单 env 是实际最常见的路径。
    """
    tree = _Tree(
        70,
        num_links=13,
        n_joints=7,
        n_tool=1,
        num_spheres=65,
        num_envs=1,
        batch=2000,
        horizon=1,
        chain=True,
    )
    expected = tree.buffers(CPU)
    tree.forward_jacobian(CPU, expected, compute_com=True)
    actual = tree.buffers(NPU)
    tree.forward_jacobian(NPU, actual, compute_com=True)
    names = ("link_pos", "link_quat", "spheres", "com", "jacobian", "cumul")
    _match(actual, expected, names, "franka")

    grads = tree.wrench_inputs(71)
    expected_grad = tree.wrench(CPU, grads, compute_com=True, addend=False)
    actual_grad = tree.wrench(NPU, grads, compute_com=True, addend=False)
    _close(actual_grad, expected_grad, "pypto.franka.grad_out", GRAD_ATOL, GRAD_RTOL)


@requires_npu
def test_small_batch_boundary() -> None:
    """额外的边界用例：``num_bh = 1``（启动地板之下，worker 只有一个）。"""
    tree = _Tree(80, batch=1, horizon=1)
    expected = tree.buffers(CPU)
    tree.forward_jacobian(CPU, expected, compute_com=True)
    actual = tree.buffers(NPU)
    tree.forward_jacobian(NPU, actual, compute_com=True)
    _match(actual, expected, ("link_pos", "link_quat", "spheres", "jacobian", "cumul"), "small")


# ======================================================================================
# 分派开关与错误处理
# ======================================================================================


@requires_npu
def test_env_switch_disables_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_PYPTO=0`` 时 npu 输入回到 torch 实现，结果仍一致。"""
    tree = _Tree(90)
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected)
    monkeypatch.setenv("CANNROBO_PYPTO", "0")

    from cannrobo.pypto.kinematics import STATS

    before = dict(STATS)
    actual = tree.buffers(NPU)
    tree.forward_spheres(NPU, actual)
    assert kin.LAST_PATH == "torch"
    assert before == STATS
    _match(actual, expected, ("link_pos", "link_quat", "spheres", "cumul"), "torch_path")


@requires_npu
def test_bad_tables_raise_instead_of_falling_back() -> None:
    """拓扑表越界 / 非拓扑序、输出 buffer 太小：PyPTO 路径直接抛错，不回退。"""
    tree = _Tree(91)
    x = tree.on(NPU)
    out = tree.buffers(NPU)

    bad = dict(x)
    bad["link_map"] = x["link_map"].clone()
    bad["link_map"][3] = 5  # 违反 link_map[l] < l
    with pytest.raises(RuntimeError, match="link_map"):
        tree.forward(NPU, out, bad)

    bad = dict(x)
    bad["tool_frame_map"] = x["tool_frame_map"].clone()
    bad["tool_frame_map"][0] = tree.num_links  # 越界
    with pytest.raises(RuntimeError, match="tool_frame_map"):
        tree.forward(NPU, out, bad)

    narrow = tree.buffers(NPU)
    narrow["cumul"] = narrow["cumul"][:, :-1]
    with pytest.raises(RuntimeError, match="global_cumul_mat"):
        tree.forward(NPU, narrow, x)


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="需要昇腾 npu"
)
def test_influence_mask_on_npu_matches_packed_words() -> None:
    """跨 int32 字边界且每行不同。用显式的位号检查祖先关系。"""
    words = torch.zeros(33, 2, dtype=torch.int32)
    words[0, 0] = -(1 << 31)
    words[1, 1] = 1
    words[32, 0] = 5
    expected = torch.zeros(33, 33)
    expected[0, 31] = expected[1, 32] = 1
    expected[32, 0] = expected[32, 2] = 1
    got = kin._influence_mask(words.to("npu"), 33)
    assert got.device.type == "npu"
    torch.testing.assert_close(got.cpu(), expected, atol=0, rtol=0)
