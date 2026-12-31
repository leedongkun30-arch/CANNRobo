"""Opt-in eager adaptation of the pinned Fast v0.9.0 seed-fitting class."""

from dataclasses import dataclass
from hashlib import sha256
import inspect
from pathlib import Path
from textwrap import dedent
from types import FunctionType, SimpleNamespace

import torch

import torch_fit_steps as fit_steps
import torch_primitives as primitives


FITTER_PATH = "curobo/_src/trajectory/trajectory_seed_fitter.py"
FITTER_SHA256 = "549742400831be441c699537bc1d0bfa77655f8c72eebce79628d7eb93c542ca"
FORWARD_PATH = "curobo/_src/curobolib/cuda_ops/torch_bspline.py"
FORWARD_SHA256 = "f9e36200ebe7b166746cf07305f51bdb71c9ff314947e01055a14dae1b7849c6"
PRIMITIVES_SHA256 = "266a64ea99fcf9e28bb2f408a491ad5133d7f146de25b9220e31ec8b29b76ac9"
FIT_STEPS_SHA256 = "bd83693398693e8b2cf87624cb15312bce5385452a8fdecd9fd1485c3097ee60"


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _validate_module(module, directory, name, expected):
    origin = (directory / name).resolve()
    if Path(module.__file__).resolve() != origin or _digest(origin) != expected:
        raise ValueError(f"Portable fitter requires the expected pinned {name}")


def _config_validation(native):
    original = dedent(inspect.getsource(native))
    start = '''    if torch.device(self.device_cfg.device).type != "cuda":
        raise ValueError("BSplineTimeOptimalSeedFitter requires a CUDA device")
'''
    portable = '''    if torch.device(self.device_cfg.device).type not in ("cpu", "npu", "privateuseone"):
        raise ValueError("The portable seed fitter requires CPU or NPU")
    if self.use_cuda_graph:
        raise ValueError("Portable seed fitting only exposes eager execution")
'''
    if original.count(start) != 1:
        raise ValueError("Unexpected tagged device validation")
    namespace = {}
    exec(compile(original.replace(start, portable), native.__code__.co_filename, "exec"),
         native.__globals__, namespace)
    return namespace["__post_init__"]


def _rebind(function, namespace):
    clone = FunctionType(function.__code__, namespace, function.__name__, function.__defaults__,
                         function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


def load_portable_seed_fitter(checkout):
    """Return the opt-in config and fitter types for an explicitly imported checkout."""
    from curobo._src.curobolib.cuda_ops import torch_bspline
    from curobo._src.trajectory import trajectory_seed_fitter as native

    source = Path(checkout).resolve(strict=True)
    _validate_module(native, source, FITTER_PATH, FITTER_SHA256)
    _validate_module(torch_bspline, source, FORWARD_PATH, FORWARD_SHA256)
    fit_steps.verify_pinned_source(source)
    if _digest(fit_steps.__file__) != FIT_STEPS_SHA256:
        raise ValueError("Seed-fit kernel adaptation differs from the isolated CPU evidence")
    if _digest(primitives.__file__) != PRIMITIVES_SHA256:
        raise ValueError("Seed-fit primitive adaptation differs from the isolated CPU evidence")
    if primitives.SOURCE_SHA256 != fit_steps.SOURCE_SHA256:
        raise ValueError("Seed-fit primitives were not built against the same source")

    def launch_forward(
        out_position, out_velocity, out_acceleration, out_jerk, out_dt,
        controls, start_position, start_velocity, start_acceleration, start_jerk,
        goal_position, goal_velocity, goal_acceleration, goal_jerk, start_idx, goal_idx,
        trajectory_dt, implicit, lanes, horizon, dof, knot_count, degree,
    ):
        if controls.shape != (lanes, knot_count, dof) or out_position.shape != (lanes, horizon, dof):
            raise ValueError("The stock forward shape metadata differs")
        torch_bspline.interpolate(
            controls, (start_position, start_velocity, start_acceleration, start_jerk),
            (goal_position, goal_velocity, goal_acceleration, goal_jerk), start_idx, goal_idx,
            trajectory_dt, implicit, (out_position, out_velocity, out_acceleration, out_jerk),
            out_dt, degree, relative_boundary=True,
        )

    @dataclass(frozen=True)
    class EagerSeedFitterCfg(native.BSplineTimeOptimalSeedFitterCfg):
        use_cuda_graph: bool = False
        __post_init__ = _config_validation(native.BSplineTimeOptimalSeedFitterCfg.__post_init__)

    stock_type = native.BSplineTimeOptimalSeedFitter
    globals_ = {
        **vars(native),
        "BSplineTimeOptimalSeedFitterCfg": EagerSeedFitterCfg,
        "trajectory_cu": SimpleNamespace(launch_bspline_interpolation_forward_kernel=launch_forward),
        "seed_fitter_cu": SimpleNamespace(
            launch_resample_dense_kernel=primitives.launch_resample_dense_kernel,
            launch_required_dt_kernel=primitives.launch_required_dt_kernel,
            launch_initialize_fit_kernel=fit_steps.launch_initialize_fit_kernel,
            launch_derivative_scale_kernel=fit_steps.launch_derivative_scale_kernel,
            launch_solve_irls_kernel=fit_steps.launch_solve_irls_kernel,
            launch_accept_candidate_kernel=fit_steps.launch_accept_candidate_kernel,
        ),
    }
    replacement = {name: _rebind(getattr(stock_type, name), globals_) for name in (
        "_launch_forward", "_resample_by_arc_length", "_build_normal_operator", "_required_dt",
        "_solve_irls_step", "_fit_fixed_shape",
    )}
    stock_from_transition = _rebind(stock_type.from_transition_model.__func__, globals_)

    class EagerSeedFitter(stock_type):
        """Retain the tagged batch layout and borrowed result storage in eager mode."""

        def __init__(self, config, max_velocity, max_acceleration, max_jerk):
            if not isinstance(config, EagerSeedFitterCfg):
                raise TypeError("Use the opt-in EagerSeedFitterCfg")
            super().__init__(config, max_velocity, max_acceleration, max_jerk)

        _launch_forward = replacement["_launch_forward"]
        _resample_by_arc_length = replacement["_resample_by_arc_length"]
        _build_normal_operator = replacement["_build_normal_operator"]
        _required_dt = replacement["_required_dt"]
        _solve_irls_step = replacement["_solve_irls_step"]
        _fit_fixed_shape = replacement["_fit_fixed_shape"]

        @classmethod
        def from_transition_model(cls, transition_model, num_lanes, *, use_cuda_graph=False, **kwargs):
            return stock_from_transition(cls, transition_model, num_lanes,
                                         use_cuda_graph=use_cuda_graph, **kwargs)

        @torch.no_grad()
        def _initialize_normal_operator(self):
            if self._normal_inverse is None:
                self._build_normal_operator()

        def _start(self, state):
            return (state.position,) + tuple(
                self._zero_state if value is None else value
                for value in (state.velocity, state.acceleration, state.jerk)
            )

        @torch.no_grad()
        def fit(self, target_position, start_state, goal_position):
            self._validate_fit_inputs(target_position, start_state, goal_position)
            self._initialize_normal_operator()
            return self._fit_fixed_shape(target_position, *self._start(start_state), goal_position)

        @torch.no_grad()
        def warmup(self):
            self._initialize_normal_operator()
            self._fit_fixed_shape(torch.zeros_like(self._boundary_position), *([self._zero_state] * 5))
            return self

        @torch.no_grad()
        def evaluate_rollout(self, knots, start_state, goal_position):
            """Return separately owned FP32 rollout states and the evaluation clock."""
            self._validate_fit_inputs(self._boundary_position, start_state, goal_position)
            if (knots.shape != self._zero_controls.shape or knots.device != self._device
                    or knots.dtype != torch.float32 or not knots.is_contiguous()):
                raise ValueError("Knots must have the configured contiguous FP32 action layout")
            outputs = tuple(torch.empty_like(self._boundary_position) for _ in range(4))
            dt = torch.empty_like(self._boundary_dt)
            self._rollout(knots, *self._start(start_state), goal_position, *outputs, dt)
            return outputs, dt

    return EagerSeedFitterCfg, EagerSeedFitter
