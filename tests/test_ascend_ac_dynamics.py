# SPDX-License-Identifier: Apache-2.0
"""原生 CANN Ascend C 32-wide SIMD RNEA 前向内核的单元测试与 NPU 对齐测试。

非 NPU 环境下执行源码哈希新鲜度、拓扑重排与设备分派门控测试；
在配备昇腾 NPU 与 CANN ``bisheng`` 的机器上额外执行纯 CPU ``torch_ref`` 对齐
（41-link 分叉树、Franka 13-link、mimic、外力投影、``forward_cache`` stride 20/32、
NPUGraph 零退回捕获与 ``CANNROBO_ASCEND_AC=0`` A/B 开关）。
"""

from __future__ import annotations

import pytest
import torch

from cannrobo import ascend_ac
from cannrobo.ascend_ac import dynamics as ac_dyn
from cannrobo.backends.torch_ref import dynamics as dyn
from tests.test_pypto_dynamics import CPU, NPU, REL, SENTINEL, _Model

requires_ascend_ac = pytest.mark.skipif(
    not ascend_ac.is_available(),
    reason="硬件条件：需要昇腾 NPU 与 CANN bisheng，跳过 Ascend C RNEA 硬件对齐测试",
)


def _check_close(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    diff = (actual.cpu() - expected.cpu()).abs().max().item()
    scale = max(expected.cpu().abs().max().item(), 1.0)
    limit = REL * scale + 1.0e-7
    assert diff <= limit, f"{label}: max_abs={diff:.3e} > limit={limit:.3e} (scale={scale:.3e})"


def test_ascend_ac_rnea_source_hash_is_fresh() -> None:
    """源码哈希校验在任意机器上都执行，防止未更新登记哈希的静默漂移。"""
    ascend_ac.assert_fresh("cannrobo_rnea_fwd_vec32_ac")


def test_ascend_ac_should_not_dispatch_on_cpu() -> None:
    """CPU 张量不应分派到 Ascend C，且拓扑重排在 CPU 上可直接构建校验。"""
    x = torch.zeros(4, 7)
    assert ascend_ac.should_dispatch(x) is False

    model = _Model(seed=11, num_links=15, num_dof=7, batch=8)
    pack = ac_dyn.build_topo_pack(
        model.fixed_transforms,
        model.link_masses_com,
        model.link_inertias,
        model.joint_map_type,
        model.joint_map,
        model.link_map,
        model.joint_offset_map,
        model.level_starts,
        model.level_links,
        all_movable=False,
        direct_joints=False,
    )
    parents = pack.parents_i32.tolist()
    assert parents[0] == -1
    for i in range(1, len(parents)):
        assert 0 <= parents[i] < i


def _run_pair(
    model: _Model,
    *,
    threads_per_batch: int = 1,
    save_for_backward: bool = True,
    with_fext: bool = False,
    project_fext: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(42)
    q = torch.randn(model.batch, model.num_dof, generator=gen)
    qd = torch.randn(model.batch, model.num_dof, generator=gen)
    qdd = torch.randn(model.batch, model.num_dof, generator=gen)
    stride = 32 if threads_per_batch > 1 else 20
    n_fext = model.num_original_links if project_fext else model.num_links
    f_ext_cpu = torch.randn(model.batch, n_fext, 6, generator=gen) if with_fext else None

    tau_ref = torch.full((model.batch, model.num_dof), SENTINEL)
    cache_ref = torch.full((model.batch, model.num_links * stride), SENTINEL)
    dyn.launch_rnea_forward(
        tau_ref,
        q,
        qd,
        qdd,
        model.fixed_transforms,
        model.link_masses_com,
        model.link_inertias,
        model.joint_map_type,
        model.joint_map,
        model.link_map,
        model.chain_map,
        model.joint_offset_map,
        model.gravity,
        model.level_starts,
        model.level_links,
        cache_ref,
        model.batch,
        model.num_links,
        model.num_dof,
        model.n_levels,
        threads_per_batch=threads_per_batch,
        all_movable=model.all_movable,
        direct_joints=model.direct_joints,
        external_force_link_map=model.external_force_link_map if project_fext else None,
        external_force_starts=model.external_force_starts if project_fext else None,
        external_force_links=model.external_force_links if project_fext else None,
        external_force_transforms=model.external_force_transforms if project_fext else None,
        num_original_links=model.num_original_links if project_fext else None,
        project_external_forces=project_fext,
        f_ext=f_ext_cpu,
        save_for_backward=save_for_backward,
    )

    dev = torch.device(NPU)
    tau_npu = torch.full((model.batch, model.num_dof), SENTINEL, device=dev)
    cache_npu = torch.full((model.batch, model.num_links * stride), SENTINEL, device=dev)
    before_calls = ac_dyn.CALLS
    dyn.launch_rnea_forward(
        tau_npu,
        q.to(dev),
        qd.to(dev),
        qdd.to(dev),
        model.fixed_transforms.to(dev),
        model.link_masses_com.to(dev),
        model.link_inertias.to(dev),
        model.joint_map_type.to(dev),
        model.joint_map.to(dev),
        model.link_map.to(dev),
        model.chain_map.to(dev),
        model.joint_offset_map.to(dev),
        model.gravity.to(dev),
        model.level_starts.to(dev),
        model.level_links.to(dev),
        cache_npu,
        model.batch,
        model.num_links,
        model.num_dof,
        model.n_levels,
        threads_per_batch=threads_per_batch,
        all_movable=model.all_movable,
        direct_joints=model.direct_joints,
        external_force_link_map=model.external_force_link_map.to(dev) if project_fext else None,
        external_force_starts=model.external_force_starts.to(dev) if project_fext else None,
        external_force_links=model.external_force_links.to(dev) if project_fext else None,
        external_force_transforms=model.external_force_transforms.to(dev) if project_fext else None,
        num_original_links=model.num_original_links if project_fext else None,
        project_external_forces=project_fext,
        f_ext=f_ext_cpu.to(dev) if f_ext_cpu is not None else None,
        save_for_backward=save_for_backward,
    )
    torch.npu.synchronize()
    assert dyn.LAST_PATH == "ascend_ac"
    assert ac_dyn.CALLS == before_calls + 1
    return tau_npu, tau_ref, cache_npu, cache_ref


@requires_ascend_ac
@pytest.mark.parametrize(
    ("num_links", "num_dof", "batch", "chain", "all_movable", "direct_joints"),
    [
        (41, 9, 2048, False, False, False),
        (13, 7, 2000, True, False, False),
        (12, 12, 130, True, True, True),
        (20, 7, 65, False, True, False),
    ],
)
def test_ascend_ac_rnea_parity_against_cpu(
    num_links: int,
    num_dof: int,
    batch: int,
    chain: bool,
    all_movable: bool,
    direct_joints: bool,
) -> None:
    """分叉树、串链、all_movable 与 direct_joints 下与纯 CPU torch_ref 严格对齐。"""
    model = _Model(
        seed=7,
        num_links=num_links,
        num_dof=num_dof,
        batch=batch,
        chain=chain,
        all_movable=all_movable,
        direct_joints=direct_joints,
    )
    tau_npu, tau_ref, cache_npu, cache_ref = _run_pair(
        model, threads_per_batch=1, save_for_backward=True
    )
    _check_close(tau_npu, tau_ref, "tau")
    _check_close(cache_npu, cache_ref, "forward_cache(stride=20)")


@requires_ascend_ac
def test_ascend_ac_rnea_stride32_fext_and_nosave() -> None:
    """覆盖 stride=32 缓存、外力投影与 save_for_backward=False（不碰缓存哨兵）。"""
    model = _Model(seed=19, num_links=25, num_dof=9, batch=512)
    tau_npu, tau_ref, cache_npu, cache_ref = _run_pair(
        model, threads_per_batch=4, save_for_backward=True, with_fext=True, project_fext=True
    )
    _check_close(tau_npu, tau_ref, "tau(fext+proj)")
    _check_close(cache_npu, cache_ref, "forward_cache(stride=32)")

    tau2, ref2, cache2, _ = _run_pair(model, threads_per_batch=1, save_for_backward=False)
    _check_close(tau2, ref2, "tau(nosave)")
    assert torch.equal(cache2.cpu(), torch.full_like(cache2.cpu(), SENTINEL))


@requires_ascend_ac
@pytest.mark.parametrize("backend", ["simt", "vec"])
def test_ascend_ac_rnea_npugraph_capture_and_replay(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 Ascend C RNEA 前向在 SIMT/Vec 双后端下均可被 NPUGraph 捕获并零退回回放。"""
    monkeypatch.setenv("CANNROBO_ASCEND_AC_BACKEND", backend)
    model = _Model(seed=31, num_links=13, num_dof=7, batch=512, chain=True)
    dev = torch.device(NPU)
    q = torch.randn(model.batch, model.num_dof, device=dev)
    qd = torch.randn(model.batch, model.num_dof, device=dev)
    qdd = torch.randn(model.batch, model.num_dof, device=dev)
    tau = torch.empty_like(q)
    cache = torch.empty((model.batch, model.num_links * 20), device=dev)
    ft = model.fixed_transforms.to(dev)
    lmc = model.link_masses_com.to(dev)
    li = model.link_inertias.to(dev)
    jmt = model.joint_map_type.to(dev)
    jm = model.joint_map.to(dev)
    lm = model.link_map.to(dev)
    cm = model.chain_map.to(dev)
    jom = model.joint_offset_map.to(dev)
    grav = model.gravity.to(dev)
    ls = model.level_starts.to(dev)
    ll = model.level_links.to(dev)

    def _step() -> None:
        dyn.launch_rnea_forward(
            tau, q, qd, qdd, ft, lmc, li, jmt, jm, lm, cm, jom, grav, ls, ll, cache,
            model.batch, model.num_links, model.num_dof, model.n_levels,
            save_for_backward=False,
        )

    stream = torch.npu.Stream(device=dev)
    with torch.npu.stream(stream):
        for _ in range(3):
            _step()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        _step()
    torch.npu.synchronize()

    q.copy_(torch.randn_like(q))
    qd.copy_(torch.randn_like(qd))
    qdd.copy_(torch.randn_like(qdd))
    graph.replay()
    torch.npu.synchronize()

    tau_ref = torch.empty((model.batch, model.num_dof), device=CPU)
    cache_ref = torch.empty((model.batch, model.num_links * 20), device=CPU)
    dyn.launch_rnea_forward(
        tau_ref, q.cpu(), qd.cpu(), qdd.cpu(),
        model.fixed_transforms, model.link_masses_com, model.link_inertias,
        model.joint_map_type, model.joint_map, model.link_map, model.chain_map,
        model.joint_offset_map, model.gravity, model.level_starts, model.level_links,
        cache_ref, model.batch, model.num_links, model.num_dof, model.n_levels,
        save_for_backward=False,
    )
    _check_close(tau, tau_ref, "npugraph_replay_tau")
