"""Portable research equivalents of two pinned Fast seed-fitter entry points."""

import torch


SOURCE_SHA256 = "2edb5983bda812a817c9a14db010d9322d5f86b3132503d3148884cbe7ff1501"


def launch_resample_dense_kernel(target_path, arc_progress, arc_target):
    if (target_path.ndim != 3 or target_path.shape != arc_target.shape
            or target_path.shape[1] < 2 or arc_progress.shape != (target_path.shape[1],)):
        raise ValueError("Expected source and output seed paths with the same fixed shape")
    delta = torch.diff(target_path, dim=1)
    ordered_square = delta[..., 0].square()
    for axis in range(1, delta.shape[-1]):
        ordered_square = ordered_square + delta[..., axis].square()
    length = ordered_square.sqrt()
    cumulative = [length[:, 0]]
    # Match the pinned source's increasing-segment FP32 scan.
    for offset in range(1, length.shape[-1]):
        cumulative.append(cumulative[-1] + length[:, offset])
    cumulative = torch.stack(cumulative, dim=-1)
    query = arc_progress.unsqueeze(0) * cumulative[:, -1:]
    # Count upper arc boundaries strictly below the query. This chooses the
    # first segment when there are repeated knots or an exactly zero query.
    index = (cumulative.unsqueeze(1) < query.unsqueeze(-1)).sum(-1).clamp_max(length.shape[1] - 1)
    prefix = torch.cat((length.new_zeros(length.shape[0], 1), cumulative[:, :-1]), dim=1)
    selected_length = length.gather(1, index)
    start = prefix.gather(1, index)
    valid = (cumulative[:, -1:] > 1e-8) & (selected_length > 1e-8)
    alpha = ((query - start) / selected_length.clamp_min(1e-8)).clamp(0.0, 1.0)
    alpha = torch.where(valid, alpha, 0.0).unsqueeze(-1)
    expanded_index = index.unsqueeze(-1).expand(-1, -1, target_path.shape[-1])
    original = target_path.gather(1, expanded_index)
    movement = delta.gather(1, expanded_index)
    arc_target.copy_(original + alpha * movement)


def launch_required_dt_kernel(
    velocity, acceleration, jerk, max_velocity, max_acceleration, max_jerk,
    trajectory_dt, dt_epsilon, required_dt,
):
    if (velocity.ndim != 3 or velocity.shape != acceleration.shape or velocity.shape != jerk.shape
            or required_dt.shape != (velocity.shape[0],)):
        raise ValueError("Expected batched derivatives and one required clock per seed")

    def peak(state, limit):
        ratio = state.abs() / limit
        # CUDA fmax absorbs NaNs when paired with an initialized finite peak.
        return torch.where(torch.isnan(ratio), 0.0, ratio).amax(dim=(1, 2))

    speed = peak(velocity, max_velocity)
    accel = peak(acceleration, max_acceleration).sqrt()
    sharpness = peak(jerk, max_jerk).pow(float(1.0 / 3.0))
    scale = torch.maximum(speed, torch.maximum(accel, sharpness))
    required_dt.copy_(scale * trajectory_dt * (1.0 + dt_epsilon))
