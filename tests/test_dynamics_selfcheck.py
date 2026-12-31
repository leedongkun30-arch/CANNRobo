# SPDX-License-Identifier: Apache-2.0
"""逆动力学 torch_ref 后端的自洽测试（不依赖 golden）。

golden 只覆盖 franka 这种单链、全可动、direct_joints 的配置，这里用随机参数的分叉树
（含固定 link、平移关节、mimic 关节、折叠外力投影）检验：

- RNEA / CRBA 的解析反向与 ``torch.autograd`` 穿过同一前向得到的梯度一致；
- 零速零加速时 RNEA 只剩重力项，且等于势能对 q 的梯度；
- ``M(q) q̈ + bias(q, q̇) = τ``，``M`` 对称且等于 ``∂τ/∂q̈``；
- ``forward_cache`` 两种 stride 的布局。

设备：cpu 必跑；``mps`` 可用时同样跑一遍。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo.backends.torch_ref import dynamics as dyn
from cannrobo.backends.torch_ref.dynamics import _build_tree, crba_forward_core, rnea_forward_core

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])

#: 自洽比对容差（fp32；反向对照 fp64 autograd）。
RTOL, ATOL = 1e-4, 1e-5


def _chain_schedule(parents: list[int]):
    """复刻上游 ``_build_chain_schedule``：maximal chain 的层级 CSR。"""
    n = len(parents)
    children = [[] for _ in range(n)]
    for k, p in enumerate(parents):
        if p >= 0 and p != k:
            children[p].append(k)
    roots = [k for k, p in enumerate(parents) if p < 0 or p == k or len(children[p]) != 1]
    chain_map = [-1] * n
    seg_of = [-1] * n
    segments = []
    for s, root in enumerate(roots):
        cur = root
        while True:
            seg_of[cur] = s
            if len(children[cur]) != 1:
                break
            chain_map[cur] = children[cur][0]
            cur = children[cur][0]
        segments.append((root, cur))
    depth = []
    for root, _ in segments:
        p = parents[root]
        depth.append(0 if (p < 0 or p == root) else depth[seg_of[p]] + 1)
    n_levels = max(depth) + 1
    starts, links = [0], []
    for level in range(n_levels):
        idx = [s for s, d in enumerate(depth) if d == level]
        starts.append(starts[-1] + len(idx))
        for s in idx:
            links.extend(segments[s])
    return chain_map, starts, links, n_levels


def _random_rotation(gen: torch.Generator) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=torch.float64))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def make_model(
    *,
    batch: int = 5,
    seed: int = 0,
    projected: bool = False,
    all_direct: bool = False,
) -> dict:
    """随机分叉树模型。

    ``all_direct=False``：13 个 link，拓扑 ``0-1-2-3``、``3-4-5``、``3-6-7-8``、``1-9``、
    ``9-10-11``、``2-12``；link 4、8 固定，link 6 平移，link 10 为 mimic（倍率 -0.5、偏移 0.3，
    指向 link 1 的关节），其余旋转，轴随机。``all_direct=True``：7 link 单链、全旋转、
    ``direct_joints``。``projected=True`` 时附带一份"原始 15 link"的外力投影表
    （保留体为 13 个，另 2 个固定 link 折叠进 link 3 与 link 7）。
    """
    gen = torch.Generator().manual_seed(seed)
    if all_direct:
        parents = [0, 0, 1, 2, 3, 4, 5]
        types = [5, 4, 3, 5, 5, 4, 3]
        joint = list(range(7))
        offsets = [(1.0, 0.0)] * 7
    else:
        parents = [0, 0, 1, 2, 3, 4, 3, 6, 7, 1, 9, 10, 2]
        types = [5, 3, 4, 5, -1, 3, 1, 5, -1, 4, 5, 3, 2]
        joint = [0, 1, 2, 3, -1, 4, 5, 6, -1, 7, 1, 8, 9]
        offsets = [(1.0, 0.0)] * 13
        offsets[10] = (-0.5, 0.3)
        offsets[3] = (1.0, 0.1)
    n = len(parents)
    num_dof = max(joint) + 1
    f64 = torch.float64
    fixed = torch.zeros(n, 3, 4, dtype=f64)
    for k in range(n):
        fixed[k, :, :3] = _random_rotation(gen)
        fixed[k, :, 3] = torch.randn(3, generator=gen, dtype=f64) * 0.2
    mc = torch.zeros(n, 4, dtype=f64)
    mc[:, :3] = torch.randn(n, 3, generator=gen, dtype=f64) * 0.05
    mc[:, 3] = torch.rand(n, generator=gen, dtype=f64) * 2 + 0.5
    inertias = torch.zeros(n, 8, dtype=f64)
    for k in range(n):
        a = torch.randn(3, 3, generator=gen, dtype=f64)
        ic = a @ a.T * 1e-2 + torch.eye(3, dtype=f64) * 1e-2
        inertias[k, :6] = torch.tensor([ic[0, 0], ic[1, 1], ic[2, 2], ic[0, 1], ic[0, 2], ic[1, 2]])
    chain_map, starts, links, n_levels = _chain_schedule(parents)
    model = {
        "fixed_transforms": fixed,
        "link_masses_com": mc,
        "link_inertias": inertias,
        "joint_map_type": torch.tensor(types, dtype=torch.int8),
        "joint_map": torch.tensor(joint, dtype=torch.int16),
        "link_map": torch.tensor(parents, dtype=torch.int16),
        "chain_map": torch.tensor(chain_map, dtype=torch.int16),
        "joint_offset_map": torch.tensor([v for pair in offsets for v in pair], dtype=f64),
        "gravity": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], dtype=f64),
        "level_starts": torch.tensor(starts, dtype=torch.int16),
        "level_links": torch.tensor(links, dtype=torch.int16),
        "num_links": n,
        "num_dof": num_dof,
        "n_levels": n_levels,
        "all_movable": all(j >= 0 for j in joint),
        "direct_joints": all_direct,
        "q": torch.randn(batch, num_dof, generator=gen, dtype=f64),
        "qd": torch.randn(batch, num_dof, generator=gen, dtype=f64),
        "qdd": torch.randn(batch, num_dof, generator=gen, dtype=f64),
    }
    if projected:
        n_orig = n + 2
        ext_link_map = list(range(n))  # 保留体 k 对应原 link k；原 link 13、14 被折叠
        folded = {13: 3, 14: 7}  # 原 link -> 折叠进的保留体
        owners = list(range(n)) + [folded[13], folded[14]]
        starts_ext, links_ext = [0], []
        for owner in range(n):
            links_ext.extend(orig for orig, o in folded.items() if o == owner)
            starts_ext.append(len(links_ext))
        transforms = torch.zeros(n_orig, 12, dtype=f64)
        for orig in range(n_orig):
            r = _random_rotation(gen) if orig >= n else torch.eye(3, dtype=f64)
            transforms[orig, :9] = r.reshape(9)
            if orig >= n:
                transforms[orig, 9:] = torch.randn(3, generator=gen, dtype=f64) * 0.1
        model.update(
            external_force_link_map=torch.tensor(ext_link_map, dtype=torch.int16),
            external_force_starts=torch.tensor(starts_ext, dtype=torch.int16),
            external_force_links=torch.tensor(links_ext, dtype=torch.int16),
            external_force_owners=torch.tensor(owners, dtype=torch.int16),
            external_force_transforms=transforms,
            num_original_links=n_orig,
            project_external_forces=True,
            f_ext=torch.randn(batch, n_orig, 6, generator=gen, dtype=f64),
        )
    else:
        model.update(
            external_force_link_map=None,
            external_force_starts=None,
            external_force_links=None,
            external_force_owners=None,
            external_force_transforms=None,
            num_original_links=None,
            project_external_forces=False,
            f_ext=None,
        )
    return model


def _f32(model: dict, device: str) -> dict:
    """fp64 CPU 参考模型 -> 目标设备上的 fp32 副本（mps 不支持 fp64，参考值一律留在 CPU 算）。"""
    out = {}
    for k, v in model.items():
        if isinstance(v, torch.Tensor):
            v = v.to(torch.float32) if v.is_floating_point() else v
            v = v.to(device)
        out[k] = v
    return out


def _tree(m: dict, q: torch.Tensor):
    return _build_tree(
        q,
        m["fixed_transforms"].to(q.dtype),
        m["link_masses_com"].to(q.dtype),
        m["link_inertias"].to(q.dtype),
        m["joint_map_type"],
        m["joint_map"],
        m["link_map"],
        m["joint_offset_map"].to(q.dtype),
        m["level_starts"],
        m["level_links"],
        m["all_movable"],
        m["direct_joints"],
    )


def _topology_kwargs(m: dict) -> dict:
    keys = (
        "fixed_transforms",
        "link_masses_com",
        "link_inertias",
        "joint_map_type",
        "joint_map",
        "link_map",
        "chain_map",
        "joint_offset_map",
        "level_starts",
        "level_links",
        "num_links",
        "num_dof",
        "n_levels",
        "all_movable",
        "direct_joints",
    )
    return {k: m[k] for k in keys}


def _run_rnea(m: dict, tpb: int, f_ext=None):
    """跑 launch_rnea_forward + launch_rnea_backward，返回 (tau, grads, cache)。"""
    b, d, n = m["q"].shape[0], m["num_dof"], m["num_links"]
    dev = m["q"].device
    stride = 32 if tpb > 1 else 20
    tau = torch.zeros(b, d, device=dev)
    cache = torch.full((b, n * stride), float("nan"), device=dev)
    ext = {
        k: m[k]
        for k in (
            "external_force_link_map",
            "external_force_starts",
            "external_force_links",
            "external_force_transforms",
            "num_original_links",
            "project_external_forces",
        )
    }
    dyn.launch_rnea_forward(
        tau,
        m["q"],
        m["qd"],
        m["qdd"],
        gravity=m["gravity"],
        forward_cache=cache,
        batch_size=b,
        threads_per_batch=tpb,
        f_ext=f_ext,
        **_topology_kwargs(m),
        **ext,
    )
    grad_tau = torch.randn(b, d, generator=torch.Generator().manual_seed(1)).to(dev)
    gq = torch.full((b, d), 7.0, device=dev)
    gqd = torch.full((b, d), 7.0, device=dev)
    gqdd = torch.full((b, d), 7.0, device=dev)
    g_ext = None
    if f_ext is not None:
        g_ext = torch.full(f_ext.shape, 7.0, device=dev)
    dyn.launch_rnea_backward(
        gq,
        gqd,
        gqdd,
        grad_tau,
        m["q"],
        m["qd"],
        gravity=m["gravity"],
        forward_cache=cache,
        batch_size=b,
        threads_per_batch=tpb,
        external_force_link_map=ext["external_force_link_map"],
        external_force_owners=m["external_force_owners"],
        external_force_transforms=ext["external_force_transforms"],
        num_original_links=ext["num_original_links"],
        project_external_forces=ext["project_external_forces"],
        grad_f_ext=g_ext,
        **_topology_kwargs(m),
    )
    return tau, grad_tau, (gq, gqd, gqdd, g_ext), cache


def _autograd_rnea(m64: dict, grad_tau: torch.Tensor, f_ext):
    """fp64 下用 autograd 穿过 rnea_forward_core 得到参考梯度。"""
    q = m64["q"].clone().requires_grad_(True)
    qd = m64["qd"].clone().requires_grad_(True)
    qdd = m64["qdd"].clone().requires_grad_(True)
    inputs = [q, qd, qdd]
    f_links = None
    if f_ext is not None:
        f_ext = f_ext.clone().requires_grad_(True)
        inputs.append(f_ext)
    tree = _tree(m64, q)
    if f_ext is not None:
        f_links = dyn._project_external_forces(
            f_ext,
            tree,
            m64["external_force_link_map"],
            m64["external_force_starts"],
            m64["external_force_links"],
            m64["external_force_transforms"],
            m64["num_original_links"],
            m64["project_external_forces"],
        )
    tau, _, _, _ = rnea_forward_core(q, qd, qdd, m64["gravity"], tree, f_links)
    return tau, torch.autograd.grad(tau, inputs, grad_tau.cpu().to(torch.float64))


def _close(actual: torch.Tensor, expected: torch.Tensor, name: str) -> float:
    a = actual.detach().cpu().double()
    e = expected.detach().cpu().double()
    err = (a - e).abs().max().item()
    assert torch.allclose(a, e, rtol=RTOL, atol=ATOL), f"{name} 最大误差 {err:.3e}"
    return err


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", ["tree", "tree_fext", "direct_chain"])
@pytest.mark.parametrize("tpb", [1, 16])
def test_rnea_backward_matches_autograd(device, variant, tpb):
    m64 = make_model(projected=variant == "tree_fext", all_direct=variant == "direct_chain")
    m = _f32(m64, device)
    f_ext = m["f_ext"] if variant == "tree_fext" else None
    tau, grad_tau, grads, cache = _run_rnea(m, tpb, f_ext)
    tau_ref, grads_ref = _autograd_rnea(m64, grad_tau, m64["f_ext"] if f_ext is not None else None)
    _close(tau, tau_ref, "tau")
    for name, got, ref in zip(("grad_q", "grad_qd", "grad_qdd", "grad_f_ext"), grads, grads_ref):
        _close(got, ref, name)
    assert not torch.isnan(cache).any(), "forward_cache 未完整写入"


@pytest.mark.parametrize("device", DEVICES)
def test_forward_cache_layout(device):
    m = _f32(make_model(), device)
    b, n = m["q"].shape[0], m["num_links"]
    _, _, _, cache20 = _run_rnea(m, 1)
    _, _, _, cache32 = _run_rnea(m, 16)
    c20 = cache20.view(b, n, 20)
    c32 = cache32.view(b, n, 32)
    assert torch.equal(c20, c32[:, :, :20])
    assert torch.all(c20[:, :, 18:20] == 0)
    tree = _tree(m, m["q"])
    _close(c32[:, :, 20:29], tree.rot.reshape(b, n, 9), "cache R")
    _close(c32[:, :, 29:32], tree.pos, "cache p")
    # 与 _build_tree 的局部变换一致之外，v/a/f 应是前向主干的中间量
    with torch.no_grad():
        _, v, a, f = rnea_forward_core(m["q"], m["qd"], m["qdd"], m["gravity"], tree, None)
    _close(c20[:, :, 0:6], v, "cache v")
    _close(c20[:, :, 6:12], a, "cache a")
    _close(c20[:, :, 12:18], f, "cache f")


@pytest.mark.parametrize("device", DEVICES)
def test_rnea_gravity_only(device):
    """q̇ = q̈ = 0 时 τ 等于重力势能 U(q) = -Σ m g·c_world 对 q 的梯度。"""
    m64 = make_model()
    m = _f32(m64, device)
    zeros = torch.zeros_like(m["q"])
    m_static = dict(m, qd=zeros, qdd=zeros)
    tau, _, _, _ = _run_rnea(m_static, 1)

    q = m64["q"].clone().requires_grad_(True)
    tree = _tree(m64, q)
    b = q.shape[0]
    # 累积变换：世界系下质心位置
    world_rot = [None] * m64["num_links"]
    world_pos = [None] * m64["num_links"]
    for k in tree.order:
        r, p = tree.rot[:, k], tree.pos[:, k]
        if tree.is_root(k):
            world_rot[k], world_pos[k] = r, p
        else:
            pr, pp = world_rot[tree.parents[k]], world_pos[tree.parents[k]]
            world_rot[k] = pr @ r
            world_pos[k] = pp + (pr @ p.unsqueeze(-1)).squeeze(-1)
    g_world = torch.tensor([0.0, 0.0, -9.81], dtype=torch.float64, device=q.device)
    mc = m64["link_masses_com"]
    potential = torch.zeros(b, dtype=torch.float64, device=q.device)
    for k in range(m64["num_links"]):
        com = world_pos[k] + (world_rot[k] @ mc[k, :3]).squeeze(-1)
        potential = potential - mc[k, 3] * (com @ g_world)
    (tau_ref,) = torch.autograd.grad(potential.sum(), q)
    _close(tau, tau_ref, "gravity tau")


def _run_crba(m: dict):
    b, d = m["q"].shape[0], m["num_dof"]
    dev = m["q"].device
    mass = torch.full((b, d, d), float("nan"), device=dev)
    kw = _topology_kwargs(m)
    kw.pop("chain_map")
    dyn.launch_crba_forward(mass, m["q"], batch_size=b, threads_per_batch=8, **kw)
    return mass


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", ["tree", "direct_chain"])
def test_crba_consistent_with_rnea(device, variant):
    """M 对称、M = ∂τ/∂q̈、且 M q̈ + RNEA(q, q̇, 0) = RNEA(q, q̇, q̈)。"""
    m64 = make_model(all_direct=variant == "direct_chain")
    m = _f32(m64, device)
    mass = _run_crba(m)
    _close(mass, mass.transpose(-1, -2), "M 对称")
    tau, _, _, _ = _run_rnea(m, 1)
    bias, _, _, _ = _run_rnea(dict(m, qdd=torch.zeros_like(m["qdd"])), 1)
    _close((mass @ m["qdd"].unsqueeze(-1)).squeeze(-1) + bias, tau, "M qdd + bias")
    # M 的每一列 = 单位加速度、零速度、零重力下的 τ
    zero_g = dict(m, qd=torch.zeros_like(m["qd"]), gravity=torch.zeros_like(m["gravity"]))
    d = m["num_dof"]
    for j in range(d):
        qdd = torch.zeros_like(m["qdd"])
        qdd[:, j] = 1.0
        col, _, _, _ = _run_rnea(dict(zero_g, qdd=qdd), 1)
        _close(mass[:, :, j], col, f"M[:, {j}]")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("variant", ["tree", "direct_chain"])
def test_crba_backward_matches_autograd(device, variant):
    m64 = make_model(all_direct=variant == "direct_chain")
    m = _f32(m64, device)
    b, d = m["q"].shape[0], m["num_dof"]
    dev = m["q"].device
    # 非对称上游梯度，检验 crba_mass_weight 的上下三角合并
    grad_m = torch.randn(b, d, d, generator=torch.Generator().manual_seed(2)).to(dev)
    gq = torch.full((b, d), 7.0, device=dev)
    dyn.launch_crba_backward(
        gq, grad_m, m["q"], batch_size=b, threads_per_batch=8, **_topology_kwargs(m)
    )
    q = m64["q"].clone().requires_grad_(True)
    mass = crba_forward_core(q, _tree(m64, q), d)
    _close(_run_crba(m), mass, "M")
    (gq_ref,) = torch.autograd.grad(mass, q, grad_m.cpu().to(torch.float64))
    _close(gq, gq_ref, "crba grad_q")
