"""Optional normal inverse based on registered Ascend triangular-solve primitives."""

from types import FunctionType

import torch

from portable_seed_fitter import load_portable_seed_fitter


def inverse_from_lower_factor(lower):
    """Solve L X = I and form X.T X for a lower Cholesky factor L."""
    if lower.ndim != 2 or lower.shape[0] != lower.shape[1] or lower.dtype != torch.float32:
        raise ValueError("The pinned seed fitter requires a square FP32 normal factor")
    identity = torch.eye(lower.shape[0], dtype=lower.dtype, device=lower.device)
    inverse_lower = torch.linalg.solve_triangular(lower, identity, upper=False)
    return inverse_lower.transpose(0, 1) @ inverse_lower


class _NormalBuildBindings:
    """Delegate the tagged builder's Torch operations except the inverse primitive."""

    cholesky_inverse = staticmethod(inverse_from_lower_factor)

    def __getattr__(self, name):
        return getattr(torch, name)


def load_triangular_normal_fitter(checkout):
    """Return the same eager config and a fitter with an opt-in cold setup."""
    config_type, base_type = load_portable_seed_fitter(checkout)
    build = base_type._build_normal_operator
    globals_ = {**build.__globals__, "torch": _NormalBuildBindings()}
    function = FunctionType(build.__code__, globals_, build.__name__, build.__defaults__,
                            build.__closure__)
    function.__kwdefaults__ = build.__kwdefaults__

    class TriangularNormalFitter(base_type):
        _build_normal_operator = function

    return config_type, TriangularNormalFitter
