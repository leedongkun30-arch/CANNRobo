# SPDX-License-Identifier: Apache-2.0
"""``metal/kinematics.py``：mps 上四个运动学入口确实走 Metal kernel，且与 torch 路径一致。

与 golden 的对齐由 ``tests/test_parity.py -k kinematics`` 在 ``CANNROBO_DEVICE=mps`` 下覆盖
（那里的 mps 路径现在就是 Metal，但只有 franka 一种串链）。这里补上 golden 没有的拓扑：
随机分叉树（link 数超过 32，influence bitmask 跨两个字）、固定 / 平移 / 旋转 / mimic 关节、
多 env 球体、``compute_com``、``write_global_cumul=False``、``num_spheres=0``、输出缓冲比
``num_spheres`` 宽、非连续输出缓冲。参照是同一输入在 cpu 上的 torch 实现，容差用 golden 的
前向 / 梯度容差。另外验证启动计数、每次调用 aten 派发 < 10、
``CANNROBO_METAL_KINEMATICS=0`` 能关掉分派、坏拓扑表直接抛错。没有 MPS 时整组 skip。
"""

from __future__ import annotations

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cannrobo.backends.torch_ref import kinematics as kin
from cannrobo.golden.compare import compare
from cannrobo.metal import kinematics as metal_kin

pytestmark = pytest.mark.skipif(
    not metal_kin.is_enabled(), reason="本机没有 MPS / Metal kernel 不可用，跳过 Metal 运动学测试"
)

MPS = torch.device("mps")
CPU = torch.device("cpu")


class _Tree:
    """随机分叉运动树与配套的全部静态表（cpu 张量，dtype 与上游一致）。"""

    def __init__(
        self,
        seed: int,
        num_links: int = 41,
        n_joints: int = 9,
        n_tool: int = 4,
        num_spheres: int = 23,
        num_envs: int = 3,
        batch: int = 6,
        horizon: int = 2,
    ) -> None:
        gen = torch.Generator().manual_seed(seed)

        def rand_int(high: int) -> int:
            return int(torch.randint(high, (1,), generator=gen))

        self.num_links, self.n_joints, self.n_tool = num_links, n_joints, n_tool
        self.num_spheres, self.num_envs = num_spheres, num_envs
        self.horizon, self.batch_size = horizon, batch * horizon

        # 拓扑：父 link 多数取前一个 link（链够深），其余随机取更小的下标（分叉）。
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
        assert movable > n_joints, "用例里应当有 mimic 关节"
        assert any(0 <= t <= 2 for t in jtype) and any(t >= 3 for t in jtype)

        rot = torch.linalg.qr(torch.randn(num_links, 3, 3, generator=gen)).Q
        rot = rot * torch.linalg.det(rot)[:, None, None]
        trans = torch.randn(num_links, 3, 1, generator=gen) * 0.3
        self.fixed_transform = torch.cat([rot, trans], dim=-1).contiguous()
        self.joint_map_type = torch.tensor(jtype, dtype=torch.int8)
        self.joint_map = torch.tensor(jmap, dtype=torch.int16)
        self.link_map = torch.tensor(parents, dtype=torch.int16)
        self.joint_offset_map = offset.reshape(-1).contiguous()
        # 工具系：最后一个 link（链最深的一支）加随机几个。
        tools = torch.randperm(num_links - 2, generator=gen)[: n_tool - 1] + 1
        tools = torch.cat([torch.tensor([num_links - 1]), tools])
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
        chains = [[0]]
        for link in range(1, num_links):
            chains.append([*chains[parents[link]], link])
        words = (num_links + 31) // 32
        influence = [[0] * words for _ in range(num_links)]
        for link, chain in enumerate(chains):
            for ancestor in chain:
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

    def on(self, device: torch.device) -> dict[str, torch.Tensor]:
        """全部静态表与 ``joint_vec`` 搬到 ``device``。"""
        return {k: v.to(device) for k, v in vars(self).items() if isinstance(v, torch.Tensor)}

    def buffers(self, device: torch.device, sphere_slots: int | None = None) -> dict:
        """前向输出缓冲，填 -7 以便看出哪些没被写。"""
        b, slots = self.batch_size, sphere_slots or self.num_spheres

        def full(*shape: int) -> torch.Tensor:
            return torch.full(shape, -7.0, device=device)

        return {
            "link_pos": full(b, self.n_tool, 3),
            "link_quat": full(b, self.n_tool, 4),
            "spheres": full(b, slots, 4),
            "com": full(b, 4),
            "jacobian": full(b, self.n_tool, 6, self.n_joints),
            "cumul": full(b, self.num_links, 3, 4),
        }

    def forward(self, device: torch.device, out: dict, **kwargs) -> None:
        x = self.on(device)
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

    def forward_spheres(self, device: torch.device, out: dict, x: dict | None = None, **kwargs):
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

    def forward_jacobian(self, device: torch.device, out: dict, x: dict | None = None, **kwargs):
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
            self.num_spheres,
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
        device: torch.device,
        grads: dict[str, torch.Tensor],
        grad_out: torch.Tensor | None = None,
        x: dict | None = None,
        compute_com: bool = True,
        addend: bool = True,
    ) -> torch.Tensor:
        x = x or self.on(device)
        g = {k: v.to(device) for k, v in grads.items()}
        if grad_out is None:
            grad_out = torch.full((self.batch_size, self.n_joints), -7.0, device=device)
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
            self.num_spheres,
            compute_com,
            None,
            g["grad_addend"] if addend else None,
        )
        return grad_out


def _assert_matches(actual: dict, expected: dict, names: tuple[str, ...], tag: str) -> None:
    torch.mps.synchronize()
    for name in names:
        compare(actual[name].cpu(), expected[name], name=f"metal.{tag}.{name}")


def _count_dispatches(fn) -> int:
    class Counter(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.count += 1
            return func(*args, **(kwargs or {}))

    counter = Counter()
    with counter:
        fn()
    return counter.count


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_dispatches_to_metal_and_matches_torch(seed: int) -> None:
    """``launch_kinematics_forward``：一次 Metal 启动，位姿 / 质心 / 累积变换与 torch 一致。"""
    tree = _Tree(seed)
    expected = tree.buffers(CPU)
    tree.forward(CPU, expected, compute_com=True)
    actual = tree.buffers(MPS)
    before = dict(metal_kin.LAUNCH_COUNTS)
    tree.forward(MPS, actual, compute_com=True)
    assert metal_kin.LAUNCH_COUNTS["forward"] == before["forward"] + 1
    _assert_matches(actual, expected, ("link_pos", "link_quat", "com", "cumul"), "forward")
    assert expected["com"][:, 3].min() > 0

    # compute_com=False 时质心缓冲原样不动。
    actual = tree.buffers(MPS)
    tree.forward(MPS, actual)
    _assert_matches(actual, expected, ("link_pos", "link_quat", "cumul"), "forward")
    assert torch.all(actual["com"] == -7.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_spheres_multi_env_matches_torch(seed: int) -> None:
    """多 env 球体 + 质心；输出缓冲比 ``num_spheres`` 宽时多出的槽位不动。"""
    tree = _Tree(seed + 10)
    slots = tree.num_spheres + 5
    expected = tree.buffers(CPU, slots)
    tree.forward_spheres(CPU, expected, compute_com=True)
    actual = tree.buffers(MPS, slots)
    before = metal_kin.LAUNCH_COUNTS["forward"]
    tree.forward_spheres(MPS, actual, compute_com=True)
    assert metal_kin.LAUNCH_COUNTS["forward"] == before + 1
    _assert_matches(actual, expected, ("link_pos", "link_quat", "spheres", "com", "cumul"), "sph")
    assert torch.all(actual["spheres"][:, tree.num_spheres :] == -7.0)
    # 多 env 确实生效：不同 env 的 batch 用了不同的球体半径。
    assert tree.env_query_idx.unique().numel() > 1
    radius = tree.robot_spheres[tree.env_query_idx.long(), :, 3].repeat_interleave(
        tree.horizon, dim=0
    )
    assert torch.equal(actual["spheres"][:, : tree.num_spheres, 3].cpu(), radius)

    # num_envs=1：一律用第 0 套配置。
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected, num_envs=1)
    actual = tree.buffers(MPS)
    tree.forward_spheres(MPS, actual, num_envs=1)
    _assert_matches(actual, expected, ("spheres", "cumul"), "sph_env1")


def test_forward_spheres_switches() -> None:
    """``write_global_cumul=False`` 不写累积变换；``num_spheres=0`` 不写球体。"""
    tree = _Tree(21)
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected)

    actual = tree.buffers(MPS)
    tree.forward_spheres(MPS, actual, write_global_cumul=False)
    _assert_matches(actual, expected, ("link_pos", "link_quat", "spheres"), "no_cumul")
    assert torch.all(actual["cumul"] == -7.0)

    actual = tree.buffers(MPS)
    tree.forward_spheres(MPS, actual, num_spheres=0)
    _assert_matches(actual, expected, ("link_pos", "link_quat", "cumul"), "no_spheres")
    assert torch.all(actual["spheres"] == -7.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_spheres_jacobian_matches_torch(seed: int) -> None:
    """雅可比（含 mimic 多 link 列、平移关节、空列）与 torch 一致。"""
    tree = _Tree(seed + 30)
    expected = tree.buffers(CPU)
    tree.forward_jacobian(CPU, expected, compute_com=True)
    actual = tree.buffers(MPS)
    before = metal_kin.LAUNCH_COUNTS["forward"]
    tree.forward_jacobian(MPS, actual, compute_com=True)
    assert metal_kin.LAUNCH_COUNTS["forward"] == before + 1
    names = ("link_pos", "link_quat", "spheres", "com", "jacobian", "cumul")
    _assert_matches(actual, expected, names, "jac")
    rows = tree.tool_joint_links_offsets.diff()
    assert rows.max() > 1 and rows.min() == 0  # 用例里有 mimic 列和空列


def test_forward_noncontiguous_output_buffers() -> None:
    """非连续输出缓冲：结果写回调用方的视图，视图之外的元素不动。"""
    tree = _Tree(40)
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected, compute_com=True)
    wide = {k: torch.full((*v.shape, 2), -7.0, device=MPS) for k, v in expected.items()}
    actual = {k: v[..., 0] for k, v in wide.items()}
    assert not actual["spheres"].is_contiguous()
    tree.forward_spheres(MPS, actual, compute_com=True)
    _assert_matches(actual, expected, ("link_pos", "link_quat", "spheres", "com", "cumul"), "nc")
    assert all(torch.all(v[..., 1] == -7.0) for v in wide.values())


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("compute_com", [True, False])
@pytest.mark.parametrize("addend", [True, False])
def test_link_wrench_backward_matches_torch(seed: int, compute_com: bool, addend: bool) -> None:
    """link-wrench 反向：一次 Metal 启动，关节梯度与 torch 一致（梯度容差）。"""
    tree = _Tree(seed + 50)
    assert tree.joint_link_influence_words.shape[1] == 2  # bitmask 跨两个字
    grads = tree.wrench_inputs(seed)
    expected = tree.wrench(CPU, grads, compute_com=compute_com, addend=addend)
    before = metal_kin.LAUNCH_COUNTS["wrench_backward"]
    actual = tree.wrench(MPS, grads, compute_com=compute_com, addend=addend)
    torch.mps.synchronize()
    assert metal_kin.LAUNCH_COUNTS["wrench_backward"] == before + 1
    compare(actual.cpu(), expected, name="metal.wrench.grad_out", gradient=True)
    assert expected.abs().max() > 1.0


def test_link_wrench_backward_matches_autograd_of_forward() -> None:
    """Metal 前向 + Metal 反向自洽：反向结果等于对 cpu torch 前向做 autograd 的梯度。"""
    tree = _Tree(60, num_envs=1)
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

    out = tree.buffers(MPS)
    tree.forward_spheres(MPS, out, num_envs=1)
    grads = {
        "grad_pos": torch.zeros(tree.batch_size, tree.n_tool, 3),
        "grad_quat": torch.zeros(tree.batch_size, tree.n_tool, 4),
        "grad_spheres": grad_spheres,
        "grad_addend": grad_spheres,
        "grad_com": torch.zeros(tree.batch_size, 4),
        "com": torch.zeros(tree.batch_size, 4),
        "cumul": out["cumul"],
    }
    tree.num_envs = 1
    actual = tree.wrench(MPS, grads, compute_com=False, addend=False)
    compare(actual.cpu(), expected, name="metal.wrench.autograd", gradient=True)


def test_metal_dispatch_count_is_single_digit() -> None:
    """四个入口每次调用的 aten 派发数 < 10（torch 路径是 100–150 次）。"""
    tree = _Tree(70)
    x = tree.on(MPS)
    out = tree.buffers(MPS)
    grads = {k: v.to(MPS) for k, v in tree.wrench_inputs(71).items()}
    grad_out = torch.zeros(tree.batch_size, tree.n_joints, device=MPS)
    calls = {
        "forward": lambda: tree.forward(MPS, out, compute_com=True),
        "forward_spheres": lambda: tree.forward_spheres(MPS, out, x, compute_com=True),
        "forward_spheres_jacobian": lambda: tree.forward_jacobian(MPS, out, x, compute_com=True),
        "link_wrench_backward": lambda: tree.wrench(MPS, grads, grad_out, x),
    }
    for name, call in calls.items():
        if name == "forward":
            continue
        call()  # 预热：编译 kernel、打包拓扑表
        count = _count_dispatches(call)
        assert count < 10, f"{name} 每次调用 {count} 次 aten 派发"
    # forward 每次用新搬上 mps 的表，只数 kernel 启动之外的派发会混进搬运；用同一份表再测。
    tree.on = lambda device: x  # type: ignore[method-assign]
    calls["forward"]()
    assert _count_dispatches(calls["forward"]) < 10


def test_env_switch_disables_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """``CANNROBO_METAL_KINEMATICS=0`` 时 mps 输入回到 torch 实现，结果仍一致。"""
    tree = _Tree(80)
    expected = tree.buffers(CPU)
    tree.forward_spheres(CPU, expected)
    monkeypatch.setenv("CANNROBO_METAL_KINEMATICS", "0")
    before = dict(metal_kin.LAUNCH_COUNTS)
    actual = tree.buffers(MPS)
    tree.forward_spheres(MPS, actual)
    assert before == metal_kin.LAUNCH_COUNTS
    _assert_matches(actual, expected, ("link_pos", "link_quat", "spheres", "cumul"), "torch")


def test_bad_tables_raise_instead_of_falling_back() -> None:
    """拓扑表越界 / 非拓扑序、非 fp32 输入：Metal 路径直接抛错，不回退。"""
    tree = _Tree(90)
    x = tree.on(MPS)
    out = tree.buffers(MPS)
    before = dict(metal_kin.LAUNCH_COUNTS)

    bad = dict(x)
    bad["link_map"] = x["link_map"].clone()
    bad["link_map"][3] = 5
    with pytest.raises(ValueError, match="link_map"):
        tree.forward_spheres(MPS, out, bad)

    bad = dict(x)
    bad["link_sphere_map"] = x["link_sphere_map"].clone()
    bad["link_sphere_map"][0] = tree.num_links
    with pytest.raises(ValueError, match="link_sphere_map"):
        tree.forward_spheres(MPS, out, bad)

    bad = dict(x)
    bad["joint_vec"] = x["joint_vec"].to(torch.float16)
    with pytest.raises(TypeError, match="fp32"):
        tree.forward_spheres(MPS, out, bad)
    assert before == metal_kin.LAUNCH_COUNTS
