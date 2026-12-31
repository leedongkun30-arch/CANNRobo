# SPDX-License-Identifier: Apache-2.0
"""带状 Cholesky 原生 CANN Ascend C 内核测试（TimeOpt 4-带 + Seed Fitter IRLS，SIMT + Vector）。"""

from __future__ import annotations

import pytest
import torch

from cannrobo import ascend_ac
from cannrobo.ascend_ac import banded_cholesky as ac_bc
from cannrobo.backends.torch_ref import timeopt_solver as ts
from cannrobo.backends.torch_ref import trajectory_seed_fitter as tsf

requires_ascend_ac = pytest.mark.skipif(
    not ascend_ac.is_available(),
    reason="硬件条件：需要昇腾 NPU 与 CANN bisheng 工具链，跳过原生 Ascend C 带状 Cholesky 测试",
)

NPU = "npu:0"
ATOL = 1.0e-5
RTOL = 1.0e-5


def _make_spd_banded(seed: int, batch: int, size: int, bw: int) -> tuple[torch.Tensor, torch.Tensor]:
    """构造对称正定带状矩阵（严格对角占优）与随机右端向量。"""
    gen = torch.Generator().manual_seed(seed)
    low = torch.zeros(batch, size, size, dtype=torch.float32)
    for k in range(bw):
        vals = (torch.rand(batch, size - k, generator=gen) - 0.5) * (0.4 if k > 0 else 1.0)
        if k == 0:
            vals = vals.abs() + 2.5
        for i in range(k, size):
            low[:, i, i - k] = vals[:, i - k]
    mat = low @ low.transpose(-1, -2)
    rhs = torch.randn(batch, size, generator=gen)
    return mat, rhs


def test_source_hash_registered_and_fresh() -> None:
    """Ascend C 带状 Cholesky 源码已登记且哈希新鲜。"""
    assert "banded_cholesky_ac" in ascend_ac.REGISTRY
    ascend_ac.assert_fresh("banded_cholesky_ac")


def test_resolve_backend_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """后端选择规则：950PR 默认 simt，非 950PR 回退 vec，环境变量与显式参数优先级正确。"""
    monkeypatch.delenv("CANNROBO_ASCEND_AC_BACKEND", raising=False)
    monkeypatch.delenv("CANNROBO_ASCEND_AC_SOC", raising=False)
    monkeypatch.delenv("CANNROBO_ASCEND_ARCH", raising=False)
    assert ascend_ac.resolve_backend() == "simt"
    assert ascend_ac.resolve_backend("vec") == "vec"
    assert ascend_ac.resolve_backend("auto", arch="dav-c220-vec") == "vec"
    monkeypatch.setenv("CANNROBO_ASCEND_AC_BACKEND", "vec")
    assert ascend_ac.resolve_backend() == "vec"
    assert ascend_ac.resolve_backend("simt") == "simt"
    with pytest.raises(ValueError):
        ascend_ac.resolve_backend("simt", arch="dav-c220-vec")
    with pytest.raises(ValueError):
        ascend_ac.resolve_backend("invalid_backend")


def test_supports_seed_shape() -> None:
    """Seed Fitter IRLS 尺寸边界检查。"""
    assert ac_bc.supports_seed_shape(16, 6)
    assert ac_bc.supports_seed_shape(32, 8)
    assert not ac_bc.supports_seed_shape(0, 4)
    assert not ac_bc.supports_seed_shape(33, 6)
    assert not ac_bc.supports_seed_shape(16, 9)


@requires_ascend_ac
@pytest.mark.parametrize("backend", ["simt", "vec"])
@pytest.mark.parametrize("batch", [7, 128])
def test_timeopt_factor_and_correct_parity(batch: int, backend: str) -> None:
    """TimeOpt 4-带分解与校正步在 SIMT/Vec 双后端下对齐纯 CPU torch_ref（含非正定 lane 检测）。"""
    mat, rhs = _make_spd_banded(13 + batch, batch, 32, 4)
    band = torch.zeros(batch, 32, 4, dtype=torch.float32)
    for k in range(4):
        for i in range(k, 32):
            band[:, i, k] = mat[:, i, i - k]
    # 故意把最后一条 lane 破坏成非正定，验证 ok 标志精确一致。
    band[-1, 5, 0] = 0.01
    band[-1, 6, 0] = 0.01
    band[-1, 6, 1] = 10.0

    tiny = torch.tensor(1e-20, dtype=torch.float32)
    s_ref = torch.rsqrt(torch.maximum(band[:, :, 0], tiny))
    scaled = (ts._band_to_dense(band) * s_ref[:, :, None]) * s_ref[:, None, :]
    scaled = scaled + torch.eye(32) * 1e-6
    lower_ref, info_ref = torch.linalg.cholesky_ex(scaled)
    ok_ref = (info_ref == 0) & torch.isfinite(lower_ref).all(dim=(1, 2))
    sol_ref, solve_ok_ref = ts._solve_dense_cholesky(lower_ref, s_ref, rhs)
    ok_ref = ok_ref & solve_ok_ref
    lband_ref = ts._dense_to_band(lower_ref)

    lband_ac, s_ac, sol_ac, ok_ac = ac_bc.timeopt_banded_factor_solve(
        band.to(NPU), rhs.to(NPU), do_factor=True, backend=backend
    )
    assert torch.equal(ok_ac.cpu(), ok_ref)
    good = ok_ref
    torch.testing.assert_close(s_ac.cpu()[good], s_ref[good], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(lband_ac.cpu()[good], lband_ref[good], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(sol_ac.cpu()[good], sol_ref[good], rtol=RTOL, atol=ATOL)

    rhs2 = torch.randn(batch, 32, generator=torch.Generator().manual_seed(99))
    sol2_ref, ok2_ref = ts._solve_dense_cholesky(lower_ref, s_ref, rhs2)
    _, _, sol2_ac, ok2_ac = ac_bc.timeopt_banded_factor_solve(
        lband_ac, rhs2.to(NPU), diagonal_scale=s_ac, do_factor=False, backend=backend
    )
    assert torch.equal(ok2_ac.cpu()[good], ok2_ref[good])
    torch.testing.assert_close(sol2_ac.cpu()[good], sol2_ref[good], rtol=RTOL, atol=ATOL)


@requires_ascend_ac
@pytest.mark.parametrize("backend", ["simt", "vec"])
@pytest.mark.parametrize("lanes,size,bw", [(14, 12, 6), (224, 16, 6), (96, 28, 8)])
def test_seed_fitter_banded_parity(lanes: int, size: int, bw: int, backend: str) -> None:
    """Seed Fitter IRLS 带状 Cholesky 在 SIMT/Vec 双后端下对齐 CPU _banded_cholesky_solve。"""
    mat, rhs = _make_spd_banded(31 + lanes + size, lanes, size, bw)
    mat[-1, -1, -1] = -5.0
    ref = tsf._banded_cholesky_solve(mat, rhs, bw)
    ac = ac_bc.seed_fitter_banded_cholesky_solve(mat.to(NPU), rhs.to(NPU), bw, backend=backend)
    ac_cpu = ac.cpu()
    torch.testing.assert_close(ac_cpu[:-1], ref[:-1], rtol=RTOL, atol=ATOL)
    assert torch.isfinite(ac_cpu[-1]).all()
    # 非正定 lane 经 1e-20 clamp 后解量级 ~1e19，右看 SIMT 与左看 CPU 累加顺序存在 ~1e-5 级浮点舍入差异。
    torch.testing.assert_close(ac_cpu[-1], ref[-1], rtol=1.0e-4, atol=ATOL)


@requires_ascend_ac
@pytest.mark.parametrize("backend", ["simt", "vec"])
def test_npugraph_capture_both_kernels(backend: str) -> None:
    """两套带状 Cholesky 内核在 SIMT/Vec 双后端下均支持 NPUGraph 零退回捕获与精确回放。"""
    mat1, rhs1 = _make_spd_banded(51, 64, 32, 4)
    mat2, rhs2 = _make_spd_banded(52, 64, 32, 4)
    b1 = torch.zeros(64, 32, 4)
    b2 = torch.zeros(64, 32, 4)
    for k in range(4):
        for i in range(k, 32):
            b1[:, i, k] = mat1[:, i, i - k]
            b2[:, i, k] = mat2[:, i, i - k]

    b_in = b1.to(NPU)
    r_in = rhs1.to(NPU)
    ac_bc.timeopt_banded_factor_solve(b_in, r_in, do_factor=True, backend=backend)
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        _, _, sol_out, ok_out = ac_bc.timeopt_banded_factor_solve(
            b_in, r_in, do_factor=True, backend=backend
        )

    b_in.copy_(b2.to(NPU))
    r_in.copy_(rhs2.to(NPU))
    g.replay()
    torch.npu.synchronize()

    _, _, sol_ref, ok_ref = ac_bc.timeopt_banded_factor_solve(
        b2.to(NPU), rhs2.to(NPU), do_factor=True, backend=backend
    )
    assert torch.equal(ok_out.cpu(), ok_ref.cpu())
    torch.testing.assert_close(sol_out.cpu(), sol_ref.cpu(), rtol=RTOL, atol=ATOL)

    sm1, sr1 = _make_spd_banded(61, 112, 16, 6)
    sm2, sr2 = _make_spd_banded(62, 112, 16, 6)
    sm_in = sm1.to(NPU)
    sr_in = sr1.to(NPU)
    ac_bc.seed_fitter_banded_cholesky_solve(sm_in, sr_in, 6, backend=backend)
    torch.npu.synchronize()

    g2 = torch.npu.NPUGraph()
    with torch.npu.graph(g2):
        ssol = ac_bc.seed_fitter_banded_cholesky_solve(sm_in, sr_in, 6, backend=backend)

    sm_in.copy_(sm2.to(NPU))
    sr_in.copy_(sr2.to(NPU))
    g2.replay()
    torch.npu.synchronize()

    sref = tsf._banded_cholesky_solve(sm2, sr2, 6)
    torch.testing.assert_close(ssol.cpu(), sref, rtol=RTOL, atol=ATOL)
