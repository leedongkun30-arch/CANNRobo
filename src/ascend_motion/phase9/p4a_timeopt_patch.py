"""Phase 4A Stream A TimeOpt patch: 56-core Ascend C + W3 seed kernel replacement for sparse_timeopt_solve."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def install_p4a_timeopt():
    import triton_v2fast_timeopt_sparse as sparse_mod
    from curobo._src.trajectory.timeopt import torch_timeopt_solver
    from stream_a_timeopt_ac56 import _get_ac56_lib, ac56_persistent_timeopt_solve

    _get_ac56_lib()
    orig_sparse_solve = sparse_mod.sparse_timeopt_solve
    ac56_persistent_timeopt_solve._fallback_solve = orig_sparse_solve
    ac56_persistent_timeopt_solve._calls = 0
    ac56_persistent_timeopt_solve._fallback_calls = 0

    try:
        with patch.object(sparse_mod, "sparse_timeopt_solve", ac56_persistent_timeopt_solve):
            if getattr(torch_timeopt_solver.TorchTimeOptSolver, "solve", None) is orig_sparse_solve:
                with patch.object(torch_timeopt_solver.TorchTimeOptSolver, "solve", ac56_persistent_timeopt_solve):
                    yield
            else:
                yield
    finally:
        print(
            f"[P4A-TIMEOPT] calls={ac56_persistent_timeopt_solve._calls} "
            f"fallback_calls={ac56_persistent_timeopt_solve._fallback_calls}",
            flush=True,
        )
