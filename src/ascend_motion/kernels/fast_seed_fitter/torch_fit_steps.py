"""Portable tensor equivalents of four pinned cuRobo Fast seed-fitter kernels."""

from hashlib import sha256
from pathlib import Path

import torch


PINNED_COMMIT = "42498cf4e7d0d6fbd4ef9fbcec1243c00c888a83"
KERNEL_PATH = "curobo/_src/curobolib/kernels/trajectory/seed_fitter/seed_fitter_kernel.cuh"
SOURCE_SHA256 = "2edb5983bda812a817c9a14db010d9322d5f86b3132503d3148884cbe7ff1501"
NORMAL_BANDWIDTH = 6
THREADS_PER_BLOCK = 256


def verify_pinned_source(checkout):
    source = Path(checkout) / KERNEL_PATH
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Seed-fitter kernel differs from the audited Fast v0.9.0 source")


def _check_layout(reference, pairs):
    for value, shape in pairs:
        if (value.shape != shape or value.dtype != torch.float32
                or value.device != reference.device or not value.is_contiguous()):
            raise ValueError(f"Expected contiguous FP32 {tuple(shape)} on {reference.device}")


def launch_initialize_fit_kernel(
    arc_target, boundary_position, start_position, start_velocity, start_acceleration, start_jerk,
    goal_position, fit_matrix, start_position_coefficient, start_velocity_coefficient,
    start_acceleration_coefficient, start_jerk_coefficient, goal_position_coefficient,
    position_residual, knots,
):
    """Retain the boundary residual and initialize the free and terminal actions."""
    seeds, steps, dof = arc_target.shape
    free = knots.shape[1] - 1
    if min(seeds, steps, dof, free) < 1:
        raise ValueError("Empty seed-fitter initializer dimension")
    states = (start_position, start_velocity, start_acceleration, start_jerk, goal_position)
    coefficients = (start_position_coefficient, start_velocity_coefficient,
                    start_acceleration_coefficient, start_jerk_coefficient, goal_position_coefficient)
    _check_layout(arc_target, [(x, (seeds, dof)) for x in states]
                  + [(x, (free,)) for x in coefficients] + [
                      (arc_target, (seeds, steps, dof)),
                      (boundary_position, (seeds, steps, dof)),
                      (position_residual, (seeds, steps, dof)),
                      (fit_matrix, (free, steps)), (knots, (seeds, free + 1, dof)),
                  ])
    value = coefficients[0][None, :, None] * states[0][:, None, :]
    for coefficient, state in zip(coefficients[1:], states[1:]):
        value = value + coefficient[None, :, None] * state[:, None, :]
    for step in range(steps):
        value = value + fit_matrix[None, :, step, None] * arc_target[:, step:step + 1, :]
    knots[:, :free].copy_(value)
    knots[:, free].copy_(goal_position)
    position_residual.copy_(arc_target - boundary_position)


def _derivative_weights(velocity, acceleration, limits, irls_epsilon):
    max_velocity, max_acceleration, max_jerk = limits
    floor = velocity.new_tensor(irls_epsilon)
    v = torch.fmax(velocity.abs() / max_velocity, floor)
    a = torch.fmax(acceleration.abs() / max_acceleration, floor)
    vv = v * v
    velocity_weight = ((3.0 * vv) * vv) * (1.0 / (max_velocity * max_velocity))
    acceleration_weight = (1.5 * a) * (1.0 / (max_acceleration * max_acceleration))
    return velocity_weight, acceleration_weight, 1.0 / (max_jerk * max_jerk)


def _basis_energy(basis, interpolation_steps):
    steps, free = basis.shape
    energy = basis.new_zeros(steps)
    for span in range(1, 1 + (steps - 1) // interpolation_steps):
        start = span * interpolation_steps
        end = min(steps, start + interpolation_steps)
        for knot in range(max(0, span - NORMAL_BANDWIDTH), min(free, span)):
            segment = basis[start:end, knot]
            energy[start:end] = energy[start:end] + segment * segment
    return energy


def launch_derivative_scale_kernel(
    current_velocity, current_acceleration, max_velocity, max_acceleration, max_jerk,
    basis_velocity, basis_acceleration, basis_jerk, interpolation_steps, path_normal_trace,
    timing_regularization, irls_epsilon, velocity_trace_workspace,
    acceleration_trace_workspace, jerk_trace_workspace, derivative_scale,
):
    """Set the three derivative trace workspaces and one scale per seed."""
    seeds, steps, dof = current_velocity.shape
    free = basis_velocity.shape[1]
    if min(seeds, steps, dof, free, interpolation_steps) < 1:
        raise ValueError("Empty derivative-scale dimension")
    limits = (max_velocity, max_acceleration, max_jerk)
    bases = (basis_velocity, basis_acceleration, basis_jerk)
    outputs = (velocity_trace_workspace, acceleration_trace_workspace, jerk_trace_workspace)
    _check_layout(current_velocity, [(x, (dof,)) for x in limits]
                  + [(x, (steps, free)) for x in bases]
                  + [(x, (seeds, steps, dof)) for x in (current_velocity, current_acceleration, *outputs)]
                  + [(derivative_scale, (seeds,))])
    weights = _derivative_weights(current_velocity, current_acceleration, limits, irls_epsilon)
    for output, basis, weight in zip(outputs, bases, weights):
        output.copy_(_basis_energy(basis, interpolation_steps)[None, :, None] * weight)

    # Follow the CUDA reduction schedule: one flattened strided accumulation
    # per logical thread, then sum paired halves to reproduce the tree order.
    flattened = [x.view(seeds, steps * dof) for x in outputs]
    pad = (-steps * dof) % THREADS_PER_BLOCK
    if pad:
        flattened = [torch.nn.functional.pad(x, (0, pad)) for x in flattened]
    strided = [x.view(seeds, -1, THREADS_PER_BLOCK) for x in flattened]
    local = current_velocity.new_zeros((seeds, THREADS_PER_BLOCK))
    for block in range(strided[0].shape[1]):
        for values in strided:
            local = local + values[:, block]
    reduce_width = THREADS_PER_BLOCK // 2
    while reduce_width:
        local = local[:, :reduce_width] + local[:, reduce_width:]
        reduce_width //= 2
    trace = local[:, 0] / dof
    numerator = current_velocity.new_tensor(timing_regularization) * path_normal_trace
    derivative_scale.copy_(numerator / torch.fmax(trace, trace.new_tensor(1e-12)))


def _solve_banded(normal, rhs):
    """Source lower-band Cholesky and two substitutions on independent seed/joint lanes."""
    free = rhs.shape[-1]
    for col in range(free):
        value = normal[..., col, 0]
        for inner in range(max(0, col - NORMAL_BANDWIDTH + 1), col):
            term = normal[..., col, col - inner]
            value = value - term * term
        normal[..., col, 0] = torch.fmax(value, value.new_tensor(1e-20)).sqrt()
        for row in range(col + 1, min(free, col + NORMAL_BANDWIDTH)):
            value = normal[..., row, row - col]
            for inner in range(max(0, row - NORMAL_BANDWIDTH + 1), col):
                value = value - normal[..., row, row - inner] * normal[..., col, col - inner]
            normal[..., row, row - col] = value / normal[..., col, 0]

    for row in range(free):
        value = rhs[..., row]
        for col in range(max(0, row - NORMAL_BANDWIDTH + 1), row):
            value = value - normal[..., row, row - col] * rhs[..., col]
        rhs[..., row] = value / normal[..., row, 0]

    for row in range(free - 1, -1, -1):
        value = rhs[..., row]
        for col in range(row + 1, min(free, row + NORMAL_BANDWIDTH)):
            value = value - normal[..., col, col - row] * rhs[..., col]
        rhs[..., row] = value / normal[..., row, 0]


def launch_solve_irls_kernel(
    position_residual, boundary_velocity, boundary_acceleration, boundary_jerk,
    current_velocity, current_acceleration, current_knots, goal_position, max_velocity,
    max_acceleration, max_jerk, basis_position, basis_velocity, basis_acceleration, basis_jerk,
    path_normal, derivative_scale, interpolation_steps, regularization,
    trust_region_regularization, path_diagonal_scale, irls_epsilon, candidate_knots,
):
    """Assemble and solve the source six-diagonal IRLS surrogate per seed and joint."""
    seeds, steps, dof = position_residual.shape
    free = current_knots.shape[1] - 1
    if min(seeds, steps, dof, free, interpolation_steps) < 1:
        raise ValueError("Empty IRLS dimension")
    state_shape = (seeds, steps, dof)
    knot_shape = (seeds, free + 1, dof)
    boundaries = (boundary_velocity, boundary_acceleration, boundary_jerk)
    bases = (basis_position, basis_velocity, basis_acceleration, basis_jerk)
    limits = (max_velocity, max_acceleration, max_jerk)
    _check_layout(position_residual, [(x, state_shape) for x in (
        position_residual, *boundaries, current_velocity, current_acceleration)]
        + [(x, (steps, free)) for x in bases] + [(x, (dof,)) for x in limits]
        + [(x, knot_shape) for x in (current_knots, candidate_knots)] + [
            (goal_position, (seeds, dof)), (path_normal, (free, free)), (derivative_scale, (seeds,)),
        ])

    v_weight, a_weight, j_weight = _derivative_weights(
        current_velocity, current_acceleration, limits, irls_epsilon)
    scale = derivative_scale[:, None]
    regularizer = position_residual.new_tensor(regularization)
    trust = position_residual.new_tensor(trust_region_regularization)
    diagonal = (regularizer + trust) * path_diagonal_scale
    anchored = trust * path_diagonal_scale
    normal = position_residual.new_zeros((seeds, dof, free, NORMAL_BANDWIDTH))
    rhs = position_residual.new_empty((seeds, dof, free))

    for row in range(free):
        width = min(row + 1, NORMAL_BANDWIDTH)
        start = (row + 1) * interpolation_steps
        end = min(steps, (row + NORMAL_BANDWIDTH + 1) * interpolation_steps)
        band_sum = position_residual.new_zeros((seeds, dof, width))
        path_rhs = position_residual.new_zeros((seeds, dof))
        derivative_rhs = torch.zeros_like(path_rhs)
        for step in range(start, end):
            p, v, a, j = (x[step, row] for x in bases)
            present = (p != 0.0) | (v != 0.0) | (a != 0.0) | (j != 0.0)
            weighted = (v * v_weight[:, step], a * a_weight[:, step], j * j_weight)
            velocity, acceleration, jerk = (
                x[step, row - width + 1:row + 1].flip(0) for x in bases[1:])
            band = ((weighted[0][..., None] * velocity + weighted[1][..., None] * acceleration)
                    + weighted[2][..., None] * jerk)
            delta_rhs = ((weighted[0] * boundary_velocity[:, step]
                         + weighted[1] * boundary_acceleration[:, step])
                         + weighted[2] * boundary_jerk[:, step])
            band_sum = torch.where(present, band_sum + band, band_sum)
            path_rhs = torch.where(present, path_rhs + position_residual[:, step] * p, path_rhs)
            derivative_rhs = torch.where(present, derivative_rhs - delta_rhs, derivative_rhs)
        path_band = path_normal[row, row - width + 1:row + 1].flip(0)
        normal[..., row, :width] = path_band + scale[..., None] * band_sum
        normal[..., row, 0] += diagonal
        rhs[..., row] = path_rhs + scale * derivative_rhs + anchored * current_knots[:, row]

    _solve_banded(normal, rhs)
    candidate_knots[:, :free].copy_(rhs.transpose(1, 2))
    candidate_knots[:, free].copy_(goal_position)


def launch_accept_candidate_kernel(
    candidate_knots, candidate_velocity, candidate_acceleration, candidate_jerk, candidate_dt,
    current_knots, current_velocity, current_acceleration, current_jerk, current_dt,
):
    """Publish candidate buffers and then clocks using the two source comparisons."""
    seeds, steps, dof = current_velocity.shape
    knot_count = current_knots.shape[1]
    if not (seeds > 0 and dof > 0 and 1 <= knot_count <= steps):
        raise ValueError("Acceptance requires a valid knot/rollout layout")
    state_shape = (seeds, steps, dof)
    knots_shape = (seeds, knot_count, dof)
    _check_layout(current_dt, [(x, (seeds,)) for x in (candidate_dt, current_dt)]
                  + [(x, knots_shape) for x in (candidate_knots, current_knots)]
                  + [(x, state_shape) for x in (candidate_velocity, candidate_acceleration,
                     candidate_jerk, current_velocity, current_acceleration, current_jerk)])
    states_selected = ~(candidate_dt >= current_dt)
    clock_selected = candidate_dt < current_dt
    for candidate, current in ((candidate_knots, current_knots), (candidate_velocity, current_velocity),
                               (candidate_acceleration, current_acceleration), (candidate_jerk, current_jerk)):
        current.copy_(torch.where(states_selected[:, None, None], candidate, current))
    current_dt.copy_(torch.where(clock_selected, candidate_dt, current_dt))
