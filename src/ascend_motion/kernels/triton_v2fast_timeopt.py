"""S5 (v2-Fast v0.9.0): Triton-Ascend Banded-3 Cholesky + Triangular Solve,
TritonRnea Inverse Dynamics, and Native Ascend NPUGraph Capture for TorchTrajectoryTimeOpt.

Eliminates:
- 32-step Python banded Cholesky loop (~192 tiny kernel launches/iter) + H2D identity_tail copy in _scan_substitute.
- Eager TorchRneaForward (~30 ms) replaced with Wave-3b SoA TritonRnea (0.186 ms).
- Full TimeOpt Newton solve captured into a single Ascend NPUGraph (zero CPU dispatch overhead).
"""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import gc
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _timeopt_banded_chol_kernel(
    sys_ptr,    # [B, 32, 32] read-only
    band_ptr,   # [B, 4, 32] write-only (d0..d3)
    valid_ptr,  # [B] int8/bool write-only
):
    """Sliding 4x4 register-window Cholesky for bandwidth-3 SPD 32x32 matrices (ZERO GM RAW)."""
    b = tl.program_id(0)
    sbase = b * 1024
    bbase = b * 128

    a00 = tl.load(sys_ptr + sbase + 0 * 32 + 0)
    a10 = tl.load(sys_ptr + sbase + 1 * 32 + 0)
    a11 = tl.load(sys_ptr + sbase + 1 * 32 + 1)
    a20 = tl.load(sys_ptr + sbase + 2 * 32 + 0)
    a21 = tl.load(sys_ptr + sbase + 2 * 32 + 1)
    a22 = tl.load(sys_ptr + sbase + 2 * 32 + 2)
    a30 = tl.load(sys_ptr + sbase + 3 * 32 + 0)
    a31 = tl.load(sys_ptr + sbase + 3 * 32 + 1)
    a32 = tl.load(sys_ptr + sbase + 3 * 32 + 2)
    a33 = tl.load(sys_ptr + sbase + 3 * 32 + 3)

    ok = 1
    for p in range(0, 32):
        is_fin = (a00 == a00) & (tl.abs(a00) < 1.0e38)
        ok = tl.where(is_fin & (a00 > 0.0), ok, 0)
        safe_d = tl.maximum(tl.where(is_fin, a00, 1.0), 1.0e-20)
        root = tl.sqrt(safe_d)
        inv_r = 1.0 / root

        c1 = tl.where(p + 1 < 32, a10 * inv_r, 0.0)
        c2 = tl.where(p + 2 < 32, a20 * inv_r, 0.0)
        c3 = tl.where(p + 3 < 32, a30 * inv_r, 0.0)

        tl.store(band_ptr + bbase + 0 * 32 + p, root)
        tl.store(band_ptr + bbase + 1 * 32 + p, c1)
        tl.store(band_ptr + bbase + 2 * 32 + p, c2)
        tl.store(band_ptr + bbase + 3 * 32 + p, c3)

        n00 = a11 - c1 * c1
        n10 = a21 - c2 * c1
        n11 = a22 - c2 * c2
        n20 = a31 - c3 * c1
        n21 = a32 - c3 * c2
        n22 = a33 - c3 * c3

        r = tl.minimum(p + 4, 31)
        a00 = n00
        a10 = n10
        a11 = n11
        a20 = n20
        a21 = n21
        a22 = n22
        a30 = tl.load(sys_ptr + sbase + r * 32 + tl.minimum(p + 1, 31))
        a31 = tl.load(sys_ptr + sbase + r * 32 + tl.minimum(p + 2, 31))
        a32 = tl.load(sys_ptr + sbase + r * 32 + tl.minimum(p + 3, 31))
        a33 = tl.load(sys_ptr + sbase + r * 32 + r)

    tl.store(valid_ptr + b, tl.where(ok != 0, 1, 0).to(tl.int8))


@triton.jit
def _timeopt_fwd_sub_kernel(
    band_ptr,   # [B, 4, 32] read-only
    scale_ptr,  # [B, 32] read-only
    rhs_ptr,    # [B, 32] read-only
    z_ptr,      # [B, 32] write-only
):
    """Forward substitution L @ z = rhs * scale with 3-scalar sliding window (ZERO GM RAW)."""
    b = tl.program_id(0)
    bbase = b * 128
    vbase = b * 32

    z1 = 0.0
    z2 = 0.0
    z3 = 0.0
    for i in range(0, 32):
        bi = tl.load(rhs_ptr + vbase + i) * tl.load(scale_ptr + vbase + i)
        d0 = tl.load(band_ptr + bbase + 0 * 32 + i)
        l1 = tl.where(i >= 1, tl.load(band_ptr + bbase + 1 * 32 + tl.maximum(i - 1, 0)), 0.0)
        l2 = tl.where(i >= 2, tl.load(band_ptr + bbase + 2 * 32 + tl.maximum(i - 2, 0)), 0.0)
        l3 = tl.where(i >= 3, tl.load(band_ptr + bbase + 3 * 32 + tl.maximum(i - 3, 0)), 0.0)
        zi = (bi - l1 * z1 - l2 * z2 - l3 * z3) / d0
        tl.store(z_ptr + vbase + i, zi)
        z3 = z2
        z2 = z1
        z1 = zi


@triton.jit
def _timeopt_bwd_sub_kernel(
    band_ptr,   # [B, 4, 32] read-only
    scale_ptr,  # [B, 32] read-only
    z_ptr,      # [B, 32] read-only
    out_ptr,    # [B, 32] write-only
):
    """Backward substitution L^T @ y = z, out = y * scale with 3-scalar sliding window (ZERO GM RAW)."""
    b = tl.program_id(0)
    bbase = b * 128
    vbase = b * 32

    y1 = 0.0
    y2 = 0.0
    y3 = 0.0
    for rev in range(0, 32):
        i = 31 - rev
        zi = tl.load(z_ptr + vbase + i)
        d0 = tl.load(band_ptr + bbase + 0 * 32 + i)
        u1 = tl.where(i + 1 < 32, tl.load(band_ptr + bbase + 1 * 32 + i), 0.0)
        u2 = tl.where(i + 2 < 32, tl.load(band_ptr + bbase + 2 * 32 + i), 0.0)
        u3 = tl.where(i + 3 < 32, tl.load(band_ptr + bbase + 3 * 32 + i), 0.0)
        yi = (zi - u1 * y1 - u2 * y2 - u3 * y3) / d0
        tl.store(out_ptr + vbase + i, yi * tl.load(scale_ptr + vbase + i))
        y3 = y2
        y2 = y1
        y1 = yi


_TIMEOPT_SCRATCH = {}
_BAND_EYE = {}


def _get_band_eye(device):
    eye = _BAND_EYE.get(device)
    if eye is None:
        eye = torch.zeros((1, 4, 32), device=device, dtype=torch.float32)
        eye[0, 0, :] = 1.0
        _BAND_EYE[device] = eye
    return eye


def _get_band_scratch(device, b):
    key = (device, b)
    entry = _TIMEOPT_SCRATCH.get(key)
    if entry is None:
        band = torch.empty((b, 4, 32), device=device, dtype=torch.float32)
        valid = torch.empty((b,), device=device, dtype=torch.int8)
        z_buf = torch.empty((b, 32), device=device, dtype=torch.float32)
        entry = (band, valid, z_buf)
        _TIMEOPT_SCRATCH[key] = entry
    return entry


def triton_banded_cholesky(system: torch.Tensor):
    if system.device.type != "npu" or system.dtype != torch.float32 or system.shape[-1] != 32:
        from curobo._src.trajectory.timeopt import torch_timeopt_solver
        return torch_timeopt_solver._orig_banded_cholesky(system)
    b = system.shape[0]
    band, valid_i8, _ = _get_band_scratch(system.device, b)
    _timeopt_banded_chol_kernel[(b,)](system.contiguous(), band, valid_i8, enable_fp_fusion=True)
    return band, (valid_i8 != 0)


def triton_banded_step(factor: torch.Tensor, scale: torch.Tensor, rhs: torch.Tensor):
    if factor.device.type != "npu" or factor.shape[-2:] != (4, 32):
        from curobo._src.trajectory.timeopt import torch_timeopt_solver
        return torch_timeopt_solver._orig_banded_step(factor, scale, rhs)
    b = factor.shape[0]
    _, _, z_buf = _get_band_scratch(factor.device, b)
    out = torch.empty((b, 32), device=factor.device, dtype=torch.float32)
    sc = scale.contiguous()
    _timeopt_fwd_sub_kernel[(b,)](factor, sc, rhs.contiguous(), z_buf, enable_fp_fusion=True)
    _timeopt_bwd_sub_kernel[(b,)](factor, sc, z_buf, out, enable_fp_fusion=True)
    return out


def _fast_banded_iteration(self, controls, dual, seed, rows):
    from curobo._src.trajectory.timeopt import torch_timeopt_solver as tts

    slacks, jacobian, gradient, hessian = self._assemble(controls, dual, rows)
    diagonal = hessian.diagonal(dim1=-2, dim2=-1)
    hessian = torch.where(seed.fixed[..., None] | seed.fixed[:, None], 0.0, hessian)
    hessian = hessian + torch.diag_embed(seed.fixed.to(hessian.dtype))
    scale = torch.where(seed.fixed, 1.0, diagonal.clamp_min(1e-20).rsqrt())
    scaled = hessian * scale[..., None] * scale[:, None] + 1e-6 * self.eye
    valid = (torch.isfinite(slacks) & (slacks > 0)).all(1)
    valid = valid & torch.isfinite(scaled).all(dim=(-2, -1))
    safe_system = torch.where(valid[:, None, None], scaled, self.eye)
    if (
        self.use_banded_factor
        and safe_system.device.type == "npu"
        and safe_system.dtype == torch.float32
        and safe_system.shape[-1] == 32
    ):
        factor, factored = triton_banded_cholesky(safe_system)
        valid = valid & factored
        factor = torch.where(valid[:, None, None], factor, _get_band_eye(factor.device))
        step = triton_banded_step
    elif self.use_banded_factor:
        factor, factored = tts._orig_banded_cholesky(safe_system)
        valid = valid & factored
        factor = torch.where(valid[:, None, None], factor, self.eye)
        step = tts._orig_banded_step
    else:
        factor, info = torch.linalg.cholesky_ex(safe_system)
        valid = valid & (info == 0)
        factor = torch.where(valid[:, None, None], factor, self.eye)
        step = tts._step

    gradient = torch.where(seed.fixed, 0.0, gradient)
    predictor = step(factor, scale, -gradient)
    valid = valid & torch.isfinite(predictor).all(1)
    predictor = torch.where(valid[:, None], predictor, 0.0)

    safe_slack = slacks.clamp_min(1e-12)
    ds = -(jacobian @ predictor[..., None]).squeeze(-1)
    dl = -dual - dual / safe_slack * ds
    ap = tts._boundary(slacks, ds, 1.0)
    ad = tts._boundary(dual, dl, 1.0)
    gap = (slacks * dual).mean(1)
    gap_affine = ((slacks + ap[:, None] * ds) * (dual + ad[:, None] * dl)).mean(1)
    center = (gap_affine / gap.clamp_min(1e-30)).clamp(0, 1).pow(3) * gap
    correction = ds * dl - center[:, None]

    residual = (jacobian.transpose(1, 2) @ (correction / safe_slack)[..., None]).squeeze(-1)
    rhs = torch.where(seed.fixed, 0.0, residual - gradient)
    corrector = step(factor, scale, rhs)
    valid = valid & torch.isfinite(corrector).all(1)
    corrector = torch.where(valid[:, None], corrector, 0.0)
    ds = -(jacobian @ corrector[..., None]).squeeze(-1)
    dl = -dual - (correction + dual * ds) / safe_slack
    primal_step = tts._boundary(slacks, ds, 0.995)
    dual_step = tts._boundary(dual, dl, 0.995)

    step_lengths = (primal_step[:, None] * self.search)[..., None]
    candidates = controls[:, None] + step_lengths * corrector[:, None]
    eligible = self._candidate_is_feasible(candidates, rows) & valid[:, None]
    accepted = eligible.any(1)
    first = eligible.to(torch.int32).argmax(1, keepdim=True)
    index = first[..., None].expand(-1, -1, controls.shape[1])
    proposal = candidates.gather(1, index).squeeze(1)
    controls = torch.where(accepted[:, None], proposal, controls)
    updated_dual = (dual + dual_step[:, None] * dl).clamp_min(1e-12)
    dual = torch.where(accepted[:, None], updated_dual, dual)
    return controls, dual, valid


_BOUNDARY_COEFF_CACHE = {}


def _cached_boundary_controls(state, row_indices, dt, degree, relative_boundary):
    from curobo._src.curobolib.cuda_ops.torch_bspline import _BOUNDARY

    position = state[0].reshape(-1, state[0].shape[-1]).index_select(0, row_indices)
    key = (position.device, position.dtype, int(degree), bool(relative_boundary))
    coefficients = _BOUNDARY_COEFF_CACHE.get(key)
    if coefficients is None:
        raw = _BOUNDARY[degree]
        if degree == 3 and relative_boundary:
            raw = (*raw[:2], (0.0, 0.0, 0.0, 1.0))
        coefficients = position.new_tensor(raw)
        _BOUNDARY_COEFF_CACHE[key] = coefficients
    fixed = position.new_zeros((position.shape[0], degree + 1, position.shape[-1]))
    if not relative_boundary:
        fixed = fixed + position.unsqueeze(1)
    for order, (derivative, coeff) in enumerate(zip(state[1:], coefficients), 1):
        derivative = derivative.reshape(-1, derivative.shape[-1]).index_select(0, row_indices)
        fixed = fixed + (derivative * dt[:, None].pow(order)).unsqueeze(1) * coeff.view(1, -1, 1)
    return position, fixed


@contextmanager
def patch_v2fast_banded_solver(enable_triton_sparse=False):
    from curobo._src.curobolib.cuda_ops import torch_bspline
    from curobo._src.trajectory.timeopt import torch_timeopt_path, torch_timeopt_solver

    if not hasattr(torch_timeopt_solver, "_orig_banded_cholesky"):
        torch_timeopt_solver._orig_banded_cholesky = torch_timeopt_solver._banded_cholesky
        torch_timeopt_solver._orig_banded_step = torch_timeopt_solver._banded_step
    if not hasattr(torch_timeopt_solver.TorchTimeOptSolver, "_orig_solve"):
        torch_timeopt_solver.TorchTimeOptSolver._orig_solve = torch_timeopt_solver.TorchTimeOptSolver.solve
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch_timeopt_solver, "_banded_cholesky", triton_banded_cholesky))
        stack.enter_context(patch.object(torch_timeopt_solver, "_banded_step", triton_banded_step))
        stack.enter_context(patch.object(torch_timeopt_solver.TorchTimeOptSolver, "_iteration", _fast_banded_iteration))
        if enable_triton_sparse:
            from triton_v2fast_timeopt_sparse import sparse_timeopt_solve
            stack.enter_context(patch.object(torch_timeopt_solver.TorchTimeOptSolver, "solve", sparse_timeopt_solve))
        stack.enter_context(patch.object(torch_bspline, "_boundary_controls", _cached_boundary_controls))
        stack.enter_context(patch.object(torch_timeopt_path, "_boundary_controls", _cached_boundary_controls))
        yield


def build_fast_torch_timer(config, enable_triton_rnea=True, enable_graph=True, enable_triton_sparse=False):
    from curobo._src.motion.motion_torch_trajectory_timeopt import TorchTrajectoryTimeOpt
    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward
    from curobo._src.state.state_joint import JointState

    model = config.robot.kinematics_config
    device = model.fixed_transforms.device
    cfg_eager = replace(config, use_cuda_graph=False)

    if enable_triton_rnea and device.type == "npu":
        from triton_v2_rnea import TritonRnea
        grav_spatial = torch.tensor(
            (0.0, 0.0, 0.0, *(-float(v) for v in config.gravity)),
            device=device, dtype=torch.float32,
        )
        rnea_backend = TritonRnea(model, grav_spatial)
    else:
        rnea_backend = TorchRneaForward(model, device, config.gravity)

    class FastTimeOptInterface(TorchTrajectoryTimeOpt):
        def __init__(self, cfg, inv_dyn):
            super().__init__(cfg, inv_dyn, use_banded_factor=True)
            self._use_npu_graph = bool(enable_graph and device.type == "npu")
            self._graphs = {}
            self._sample_graphs = {}

        def _compute_torque(self, state):
            return self.compute_torque(state.position, state.velocity, state.acceleration)

        def reset_cuda_graph(self):
            self._graphs.clear()
            self._sample_graphs.clear()
            return None

        @torch.no_grad()
        def timeopt(self, controls, start, goal, knot_dt=None):
            if not self._use_npu_graph:
                return super().timeopt(controls, start, goal, knot_dt)

            derivatives = (self._zeros,) * 3
            if isinstance(start, JointState):
                if knot_dt is None:
                    raise ValueError("A JointState start requires its original knot_dt")
                derivatives = tuple(
                    getattr(start, name) if getattr(start, name) is not None else self._zeros
                    for name in ("velocity", "acceleration", "jerk")
                )
                start_pos = start.position
            else:
                start_pos = start

            use_ref = knot_dt is not None
            key = (use_ref,)
            entry = self._graphs.get(key)
            if entry is None:
                if self._reference != use_ref:
                    self._setup_path(use_ref)
                in_ctrl = controls.clone()
                in_start = start_pos.clone()
                in_goal = goal.clone()
                in_vel = derivatives[0].clone()
                in_acc = derivatives[1].clone()
                in_jrk = derivatives[2].clone()
                in_dt = knot_dt.clone() if use_ref else None

                dev = torch.device(self.device)
                gc.collect()
                torch.npu.synchronize(dev)
                cur_s = torch.npu.current_stream(dev)
                cap_s = torch.npu.Stream(device=dev)

                def _body():
                    valid, ref, fixed = self._prepare(in_ctrl, in_start, in_goal, (in_vel, in_acc, in_jrk), in_dt)
                    solved = self._solver.solve(self.config.max_iterations, ref, fixed)
                    self._finish(*solved, valid)

                cap_s.wait_stream(cur_s)
                with torch.npu.stream(cap_s):
                    for _ in range(2):
                        _body()
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)

                in_ctrl.copy_(controls)
                in_start.copy_(start_pos)
                in_goal.copy_(goal)
                in_vel.copy_(derivatives[0])
                in_acc.copy_(derivatives[1])
                in_jrk.copy_(derivatives[2])
                if use_ref:
                    in_dt.copy_(knot_dt)

                g = torch.npu.NPUGraph()
                cap_s.wait_stream(cur_s)
                with torch.npu.graph(g, stream=cap_s):
                    _body()
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)

                entry = (g, cap_s, in_ctrl, in_start, in_goal, in_vel, in_acc, in_jrk, in_dt)
                self._graphs[key] = entry
                g.replay()
                self._has_result = True
                self._sample_progress = None
                return self._result

            g, _, in_ctrl, in_start, in_goal, in_vel, in_acc, in_jrk, in_dt = entry
            in_ctrl.copy_(controls)
            in_start.copy_(start_pos)
            in_goal.copy_(goal)
            in_vel.copy_(derivatives[0])
            in_acc.copy_(derivatives[1])
            in_jrk.copy_(derivatives[2])
            if use_ref:
                in_dt.copy_(knot_dt)
            g.replay()
            self._has_result = True
            self._sample_progress = None
            return self._result

        @torch.no_grad()
        def sample(self, times: torch.Tensor):
            if not self._use_npu_graph:
                return super().sample(times)
            if not self._has_result:
                raise ValueError("Run timeopt before sampling")
            if times.ndim != 2 or times.shape[0] != self.batch or times.shape[1] == 0:
                raise ValueError("Sampling times must be [batch, samples] with at least one sample")
            if enable_triton_sparse:
                from triton_v2fast_timeopt_sparse import triton_sample_at_times as _sample_fn
            else:
                from curobo._src.trajectory.timeopt.torch_timeopt_path import sample_at_times as _sample_fn

            key = (tuple(times.shape), bool(self._reference))
            entry = self._sample_graphs.get(key)
            if entry is None:
                in_times = times.contiguous().clone()
                dev = torch.device(self.device)
                gc.collect()
                torch.npu.synchronize(dev)
                cur_s = torch.npu.current_stream(dev)
                cap_s = torch.npu.Stream(device=dev)
                ref_flag = int(not self._reference)

                def _sbody():
                    return _sample_fn(
                        self._controls, self._start_boundary, self._goal, self._timing,
                        self._basis.polynomial, self._nodes, self._weights, self._times,
                        in_times, self._success, self._stationary, ref_flag,
                    )

                cap_s.wait_stream(cur_s)
                with torch.npu.stream(cap_s):
                    for _ in range(2):
                        _sbody()
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)

                in_times.copy_(times)
                sg = torch.npu.NPUGraph()
                cap_s.wait_stream(cur_s)
                with torch.npu.graph(sg, stream=cap_s):
                    out_states, out_prog = _sbody()
                cur_s.wait_stream(cap_s)
                torch.npu.synchronize(dev)
                entry = (sg, cap_s, in_times, out_states, out_prog)
                self._sample_graphs[key] = entry
                sg.replay()
            else:
                sg, _, in_times, out_states, out_prog = entry
                in_times.copy_(times)
                sg.replay()

            self._sample_progress = out_prog
            return JointState(
                position=out_states[0],
                velocity=out_states[1],
                acceleration=out_states[2],
                jerk=out_states[3],
                joint_names=self._result.joint_state.joint_names.copy(),
            )

    return FastTimeOptInterface(cfg_eager, rnea_backend)


@contextmanager
def install_v2fast_timeopt(
    solver, scale=0.95, enable_triton_band=False, enable_triton_rnea=False, enable_graph=False, enable_triton_sparse=False
):
    """Replace TimeOptSolver's CUDA TrajectoryTimeOpt with Torch/Triton/NPUGraph backend (supports graph=True solvers!)."""
    from curobo._src.solver import solver_timeopt
    from curobo._src.trajectory.timeopt import torch_timeopt_solver

    stock_ensure = solver._ensure_timeopt
    stock_ctor = solver_timeopt.TrajectoryTimeOpt
    robot = solver.kinematics.config

    if not hasattr(torch_timeopt_solver, "_orig_banded_cholesky"):
        torch_timeopt_solver._orig_banded_cholesky = torch_timeopt_solver._banded_cholesky
        torch_timeopt_solver._orig_banded_step = torch_timeopt_solver._banded_step

    def ctor(config):
        if config.robot is not robot:
            return stock_ctor(config)
        cfg_scaled = replace(config, limit_scale=scale, jerk_limit_scale=scale)
        return build_fast_torch_timer(
            cfg_scaled,
            enable_triton_rnea=enable_triton_rnea,
            enable_graph=enable_graph,
            enable_triton_sparse=enable_triton_sparse,
        )

    def ensure(lanes):
        existing = solver._timeopt
        if existing is not None and existing.lanes == lanes:
            return stock_ensure(lanes)
        with patch.object(solver_timeopt, "TrajectoryTimeOpt", ctor):
            return stock_ensure(lanes)

    def _fast_solver_timeopt(self, native, current_state, num_seeds):
        from curobo._src.state.state_joint_ops import repeat_joint_state_seeds
        from curobo._src.solver.solver_timeopt import trajectory_validation_masks
        from curobo._src.transition import robot_state_transition as rst_mod
        from triton_v2fast_timeopt_sparse import triton_check_state_bounds
        import triton_v2_kinematics as tkin
        from v2_host_accel import is_in_npu_graph_capture, npu_graph_capture_guard

        start = repeat_joint_state_seeds(current_state, num_seeds)
        timeopt = self.optimizer.timeopt(
            native.knot.contiguous(),
            start,
            native.position[:, -1].contiguous(),
            knot_dt=native.knot_dt.contiguous(),
        )
        duration = timeopt.duration
        capacity = self._sample_index.shape[1]
        intervals = torch.ceil(duration / self.config.interpolation_dt).clamp(min=1)
        fits = torch.isfinite(duration) & (intervals < capacity)
        intervals = torch.nan_to_num(intervals, nan=1, posinf=capacity - 1).clamp(max=capacity - 1)
        self._sample_dt.copy_(duration / intervals)
        times = self._sample_dt[:, None] * self._sample_index
        sampled = self.optimizer.sample(times.contiguous())
        sampled.dt = self._sample_dt
        prog = self.optimizer._sample_progress

        if (
            enable_graph
            and not is_in_npu_graph_capture()
            and sampled.position.device.type == "npu"
            and hasattr(self.rollout, "_compute_metrics_from_state_impl")
        ):
            cache = getattr(self, "_w4c_post_graphs", None)
            if cache is None:
                cache = {}
                self._w4c_post_graphs = cache
            key = (
                tuple(sampled.position.shape),
                sampled.position.data_ptr(),
                sampled.velocity.data_ptr(),
                sampled.acceleration.data_ptr(),
                sampled.jerk.data_ptr(),
                self._sample_dt.data_ptr(),
                prog.data_ptr(),
                timeopt.success.data_ptr(),
                id(self.rollout),
            )
            entry = cache.get(key)
            if entry is not None:
                g, _, in_iv, in_fits, out_iv64, out_succ, out_vm = entry
                in_iv.copy_(intervals)
                in_fits.copy_(fits)
                g.replay()
                self.validation_masks = out_vm
                return sampled, out_iv64, out_succ, duration

            dev = sampled.position.device
            in_iv = intervals.clone()
            in_fits = fits.clone()
            orig_cas = rst_mod.RobotStateTransition.compute_augmented_state

            def _post_body():
                prev_skip = getattr(tkin, "SKIP_AOS_SPHERES_ON_NOGRAD", False)
                tkin.SKIP_AOS_SPHERES_ON_NOGRAD = True
                try:
                    self._set_reference_samples(prog, in_iv.to(dtype=torch.int32) + 1)
                    state = orig_cas(self.rollout.transition_model, sampled, idxs_env=None)
                    torque = state.joint_torque
                    if torque is None:
                        torque = self.optimizer._compute_torque(sampled)
                    finite = triton_check_state_bounds(sampled, torque, self.limits)
                    metrics = self.rollout._compute_metrics_from_state_impl(state)
                finally:
                    tkin.SKIP_AOS_SPHERES_ON_NOGRAD = prev_skip
                feasible = metrics.feasible
                if isinstance(feasible, torch.Tensor):
                    feasible = feasible.reshape(self.lanes, -1).all(dim=-1)
                valid_base = timeopt.success & in_fits & finite
                succ = valid_base & feasible
                vm = trajectory_validation_masks(metrics, valid_base)
                return in_iv.to(torch.int64) + 1, succ, vm

            gc.collect()
            torch.npu.synchronize(dev)
            cur_s = torch.npu.current_stream(dev)
            cap_s = torch.npu.Stream(device=dev)
            cap_s.wait_stream(cur_s)
            with torch.npu.stream(cap_s):
                with npu_graph_capture_guard():
                    with torch.no_grad():
                        for _ in range(2):
                            _post_body()
            cur_s.wait_stream(cap_s)
            torch.npu.synchronize(dev)

            in_iv.copy_(intervals)
            in_fits.copy_(fits)
            g = torch.npu.NPUGraph()
            cap_s.wait_stream(cur_s)
            with npu_graph_capture_guard():
                with torch.npu.graph(g, stream=cap_s):
                    with torch.no_grad():
                        out_iv64, out_succ, out_vm = _post_body()
            cur_s.wait_stream(cap_s)
            torch.npu.synchronize(dev)
            g.replay()
            cache[key] = (g, cap_s, in_iv, in_fits, out_iv64, out_succ, out_vm)
            self.validation_masks = out_vm
            return sampled, out_iv64, out_succ, duration

        self._set_reference_samples(prog, intervals.to(dtype=torch.int32) + 1)
        state = self.rollout.transition_model.compute_augmented_state(sampled)
        torque = state.joint_torque
        if torque is None:
            torque = self.optimizer._compute_torque(sampled)
        finite = triton_check_state_bounds(sampled, torque, self.limits)
        metrics = self.rollout.compute_metrics_from_state(state)
        feasible = metrics.feasible
        if isinstance(feasible, torch.Tensor):
            feasible = feasible.reshape(self.lanes, -1).all(dim=-1)
        success = timeopt.success & fits & finite & feasible
        self.validation_masks = trajectory_validation_masks(
            metrics,
            timeopt.success & fits & finite,
        )
        return sampled, intervals.to(torch.int64) + 1, success, duration

    with ExitStack() as stack:
        if enable_triton_band:
            stack.enter_context(patch_v2fast_banded_solver(enable_triton_sparse=enable_triton_sparse))
        if enable_triton_sparse:
            stack.enter_context(patch.object(solver_timeopt.TimeOptSolver, "timeopt", _fast_solver_timeopt))
        stack.enter_context(patch.object(solver, "_ensure_timeopt", ensure))
        try:
            yield
        finally:
            solver._reset_timeopt()
