"""Instance-creation overlay for Fast v0.9.0's existing graph-seed fitter hook."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from portable_seed_fitter import load_portable_seed_fitter
from seed_fitter_variants import load_packed_native_fitter


MOTION_PATH = "curobo/_src/motion/motion_planner.py"
MOTION_SHA256 = "540da59f8311fcf679e9eba3017561175577fc69967697639f165ad0c3c0bc89"
VARIANTS = ("reference", "packed-native", "stock-cuda")


@contextmanager
def install_fitter_factory(checkout, variant):
    """Allow explicitly created planners to use the local fitter, then restore the factory."""
    from curobo._src.motion import motion_planner

    expected = (Path(checkout).resolve(strict=True) / MOTION_PATH).resolve(strict=True)
    if (Path(motion_planner.__file__).resolve() != expected
            or sha256(expected.read_bytes()).hexdigest() != MOTION_SHA256):
        raise ValueError("Live fitter overlay requires the pinned Fast motion planner")
    if variant == "stock-cuda":
        yield
        return
    if variant == "reference":
        factory = load_portable_seed_fitter
    elif variant == "packed-native":
        import torch
        from packed_irls import load_packed_irls_fitter
        import packed_irls
        import torch_fit_steps

        def factory(checkout):
            return load_packed_native_fitter(
                checkout, load_packed_irls_fitter, torch, torch_fit_steps, packed_irls)
    else:
        raise ValueError(f"Unknown seed-fitter variant {variant}")
    original = motion_planner._create_graph_seed_fitter

    def create(config, trajopt_solver, num_lanes):
        if not config.fit_graph_seed_to_bspline:
            return original(config, trajopt_solver, num_lanes)
        transition = trajopt_solver.transition_model
        if transition.control_space not in motion_planner.ControlSpace.bspline_types():
            return original(config, trajopt_solver, num_lanes)
        if config.trajopt_solver_config.use_cuda_graph:
            raise ValueError("The portable live seed-fitter study requires eager planning")
        if variant == "packed-native" and (
                not 2 <= transition.action_horizon <= 32 or not 1 <= transition.horizon <= 201
                or not 1 <= num_lanes * transition.action_dim <= 128):
            raise ValueError("Planner seed shape exceeds the validated packed scope")
        _, fitter_type = factory(checkout)
        return fitter_type.from_transition_model(transition, num_lanes, use_cuda_graph=False)

    with patch.object(motion_planner, "_create_graph_seed_fitter", create):
        yield
