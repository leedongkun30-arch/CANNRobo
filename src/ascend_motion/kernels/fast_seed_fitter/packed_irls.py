"""Opt-in packed weighted least squares for finite Fast graph-seed inputs."""

from types import FunctionType, SimpleNamespace

import torch

from portable_seed_fitter import load_portable_seed_fitter
from torch_fit_steps import _check_layout, _derivative_weights


def launch_packed_irls_kernel(
    position_residual, boundary_velocity, boundary_acceleration, boundary_jerk,
    current_velocity, current_acceleration, current_knots, goal_position, max_velocity,
    max_acceleration, max_jerk, basis_position, basis_velocity, basis_acceleration, basis_jerk,
    path_normal, derivative_scale, interpolation_steps, regularization,
    trust_region_regularization, path_diagonal_scale, irls_epsilon, candidate_knots,
):
    """Assemble the same weighted objective in batched matrix products."""
    seeds, horizon, dof = position_residual.shape
    free = basis_position.shape[1]
    if not 1 <= free <= 31 or not 1 <= seeds * dof <= 128 or not 1 <= horizon <= 201:
        raise ValueError("Packed IRLS requires the study's small dense systems")
    state = (seeds, horizon, dof)
    control = (seeds, free + 1, dof)
    limits = (max_velocity, max_acceleration, max_jerk)
    derivatives = (basis_velocity, basis_acceleration, basis_jerk)
    _check_layout(position_residual, [(x, state) for x in (
        boundary_velocity, boundary_acceleration, boundary_jerk, current_velocity, current_acceleration)]
        + [(x, (horizon, free)) for x in (basis_position, *derivatives)]
        + [(x, (dof,)) for x in limits] + [(current_knots, control), (candidate_knots, control),
        (goal_position, (seeds, dof)), (path_normal, (free, free)), (derivative_scale, (seeds,))])
    weights = _derivative_weights(current_velocity, current_acceleration, limits, irls_epsilon)
    packed_weights = torch.stack((weights[0], weights[1], weights[2].expand(state)), dim=2)
    packed_weights = packed_weights.permute(0, 3, 2, 1).reshape(seeds, dof, 3 * horizon, 1)
    packed_basis = torch.cat(derivatives, dim=0)
    weighted_basis_t = (packed_weights * packed_basis).transpose(-2, -1).contiguous()
    penalty = weighted_basis_t @ packed_basis
    penalty = (penalty + penalty.transpose(-2, -1)) * 0.5
    scale = derivative_scale.view(seeds, 1, 1, 1)
    diagonal = (regularization + trust_region_regularization) * path_diagonal_scale
    identity = torch.eye(free, dtype=position_residual.dtype, device=position_residual.device)
    normal = path_normal + scale * penalty + diagonal * identity

    boundary = torch.cat((boundary_velocity, boundary_acceleration, boundary_jerk), dim=1)
    boundary = boundary.transpose(1, 2).unsqueeze(-1)
    path_rhs = (basis_position.transpose(0, 1) @ position_residual).transpose(1, 2).unsqueeze(-1)
    anchor = current_knots[:, :free].transpose(1, 2).unsqueeze(-1)
    rhs = path_rhs - scale * (weighted_basis_t @ boundary) + (
        trust_region_regularization * path_diagonal_scale * anchor)

    if position_residual.device.type == "npu":
        try:
            from ascend_motion.native_cann import (
                launch_irls_pypto_bridge,
                launch_k7_chol_ac,
                should_use_native_cann,
                should_use_pypto,
            )

            if should_use_native_cann():
                sol_flat = torch.empty((seeds * dof, free), dtype=normal.dtype, device=normal.device)
                if launch_k7_chol_ac(normal.reshape(seeds * dof, free, free), rhs.reshape(seeds * dof, free), sol_flat):
                    candidate_knots[:, :free].copy_(sol_flat.reshape(seeds, dof, free).transpose(1, 2))
                    candidate_knots[:, free].copy_(goal_position)
                    return
            elif should_use_pypto():
                if launch_irls_pypto_bridge(
                    position_residual, boundary_velocity, boundary_acceleration, boundary_jerk,
                    current_velocity, current_acceleration, current_knots, goal_position, max_velocity,
                    max_acceleration, max_jerk, basis_position, basis_velocity, basis_acceleration, basis_jerk,
                    path_normal, derivative_scale, interpolation_steps, regularization,
                    trust_region_regularization, path_diagonal_scale, irls_epsilon, candidate_knots,
                ):
                    return
        except Exception:
            pass

    lower = torch.linalg.cholesky(normal)
    solution = torch.linalg.solve_triangular(lower, rhs, upper=False)
    solution = torch.linalg.solve_triangular(lower.transpose(-2, -1), solution, upper=True)
    candidate_knots[:, :free].copy_(solution.squeeze(-1).transpose(1, 2))
    candidate_knots[:, free].copy_(goal_position)


def load_packed_irls_fitter(checkout, *, triangular_normal=False):
    """Return a study-only fitter with the packed candidate solve."""
    if triangular_normal:
        from triangular_normal_setup import load_triangular_normal_fitter
        factory = load_triangular_normal_fitter
    else:
        factory = load_portable_seed_fitter
    config, fitter = factory(checkout)
    stock = fitter._solve_irls_step
    entries = vars(stock.__globals__["seed_fitter_cu"])
    kernels = SimpleNamespace(**{**entries, "launch_solve_irls_kernel": launch_packed_irls_kernel})
    scope = {**stock.__globals__, "seed_fitter_cu": kernels}
    solve = FunctionType(stock.__code__, scope, stock.__name__, stock.__defaults__, stock.__closure__)
    solve.__kwdefaults__ = stock.__kwdefaults__

    class PackedIRLSFitter(fitter):
        _solve_irls_step = solve

    return config, PackedIRLSFitter
