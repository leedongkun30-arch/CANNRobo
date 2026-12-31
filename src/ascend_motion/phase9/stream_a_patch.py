"""Stream A installation context manager: patches LM step (PyPTO 0.3.0 SIMT) and UB64 SoA self-collision."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import torch

from stream_a_lm_pypto import launch_lm_step_pypto
from stream_a_selfcoll import launch_self_coll_sparse_sbh


class _GridProxy:
    """Drop-in replacement for triton JIT kernel[grid] indexing at _v2_self_coll_ub64_sbh_kernel call sites."""

    def __init__(self, orig_kernel):
        self._orig = orig_kernel

    def __getitem__(self, grid):
        def _launcher(
            sph_xyz_sbh, radii, pad_c, pmask, pid_mat, pa, pb, w_c,
            out_d, hit_ia, hit_ib, hit_g, n_states, n_pairs,
            *, S, TILE_S, BN, COMPUTE_GRAD, **kwargs,
        ):
            return launch_self_coll_sparse_sbh(
                sph_xyz_sbh, radii, pad_c, pa, pb, w_c,
                out_d, hit_ia, hit_ib, hit_g,
                int(n_states), int(n_pairs), int(S), int(TILE_S), bool(COMPUTE_GRAD),
            )
        return _launcher


@contextmanager
def install_stream_a():
    import triton_v2_cuboid as tcub
    import v2fast_npu_graph as gmod

    orig_lm = gmod.triton_v090_lm_step
    orig_sc_kern = tcub._v2_self_coll_ub64_sbh_kernel

    @torch.no_grad()
    def _stream_a_lm_step(
        jacobian, gradient, damping, position, next_position, predicted_reduction,
        _fallback=None, compact_diag_last_row=False,
    ):
        if (
            jacobian.device.type == "npu"
            and jacobian.dtype == torch.float32
            and jacobian.ndim == 3
            and jacobian.shape[-1] == 7
            and jacobian.shape[1] <= 32
        ):
            b, m, _ = jacobian.shape
            has_ed = bool(compact_diag_last_row and m >= 2)
            threads = min(8, b) if b < 8 else 8
            launch_lm_step_pypto(
                jacobian.contiguous(),
                gradient.reshape(b, 7).contiguous(),
                damping.reshape(b).contiguous(),
                position.reshape(b, 7).contiguous(),
                next_position.view(b, 7),
                predicted_reduction.view(b),
                has_ed=has_ed,
                threads=threads,
            )
            return
        return orig_lm(
            jacobian, gradient, damping, position, next_position, predicted_reduction,
            _fallback=_fallback, compact_diag_last_row=compact_diag_last_row,
        )

    with (
        patch.object(gmod, "triton_v090_lm_step", _stream_a_lm_step),
        patch.object(tcub, "_v2_self_coll_ub64_sbh_kernel", _GridProxy(orig_sc_kern)),
    ):
        yield
