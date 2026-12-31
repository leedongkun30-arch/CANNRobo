"""S4: Ascend NPUGraph port of cuRobo v2 GraphExecutor + Unlimited-M Triton L-BFGS
+ Fused 1-Kernel Triton Wolfe Line Search for cuRobo v2 (v0.8.0) on Ascend 910B3.

Key features:
- Patches GraphExecutor._initialize_cuda_graph cleanly for torch.npu.NPUGraph,
  torch.npu.Stream, torch.npu.graph, torch.npu.synchronize.
- Disables CUDA multi-stream fork/join on NPU so the entire rollout captures on 1 stream.
- Unlimited-M (handles TrajOpt history=27, IK history=7/15, up to M<=64, D<=512) 3-kernel
  Triton L-BFGS with ZERO GM RAW hazard and canonical scf.for loops:
    1. _lbfgs_shift_update_kernel: writes shifted (s, y, rho) into staging, updates x0/g0.
    2. _lbfgs_bwd_loop_kernel: commits (s, y, rho), computes backward loop -> alpha & r0.
    3. _lbfgs_fwd_loop_kernel: reads alpha & r0 (read-only!), computes forward loop -> out_dq.
- Fused 1-kernel Triton Wolfe Line Search (_wolfe_select_kernel): replaces ~30 PyTorch ops
  (g_x @ step^T, Armijo, Wolfe curvature, fallback argmax, 6 gathers) with 1 Triton launch!
"""
from contextlib import ExitStack, contextmanager
import gc
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _lbfgs_shift_update_kernel(
    q_ptr, g_ptr,       # [B, D]
    x0_ptr, g0_ptr,     # [B, D]
    s_in_ptr, y_in_ptr, rho_in_ptr,      # [M, B, D] / [M, B] read-only
    s_out_ptr, y_out_ptr, rho_out_ptr,   # [M, B, D] / [M, B] write-only
    B: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d

    q = tl.load(q_ptr + bd, mask=mask, other=0.0)
    g = tl.load(g_ptr + bd, mask=mask, other=0.0)
    x0 = tl.load(x0_ptr + bd, mask=mask, other=0.0)
    g0 = tl.load(g0_ptr + bd, mask=mask, other=0.0)

    for i in range(0, M - 1):
        src_off = ((i + 1) * B + b) * D + d
        dst_off = (i * B + b) * D + d
        tl.store(s_out_ptr + dst_off, tl.load(s_in_ptr + src_off, mask=mask, other=0.0), mask=mask)
        tl.store(y_out_ptr + dst_off, tl.load(y_in_ptr + src_off, mask=mask, other=0.0), mask=mask)
        tl.store(rho_out_ptr + i * B + b, tl.load(rho_in_ptr + (i + 1) * B + b))

    s_new = q - x0
    y_new = g - g0
    ys = tl.sum(tl.where(mask, y_new * s_new, 0.0), axis=0)
    inv_ys = 1.0 / ys
    rho_new = tl.where((ys == 0.0) | (inv_ys != inv_ys) | (tl.abs(inv_ys) > 1.0e30), 0.0, inv_ys)

    last_off = ((M - 1) * B + b) * D + d
    tl.store(s_out_ptr + last_off, s_new, mask=mask)
    tl.store(y_out_ptr + last_off, y_new, mask=mask)
    tl.store(rho_out_ptr + (M - 1) * B + b, rho_new)
    tl.store(x0_ptr + bd, q, mask=mask)
    tl.store(g0_ptr + bd, g, mask=mask)


@triton.jit
def _lbfgs_bwd_loop_kernel(
    g_ptr,                            # [B, D]
    s_ptr, y_ptr, rho_ptr,            # [M, B, D] / [M, B] read-only (staging)
    s_dst_ptr, y_dst_ptr, rho_dst_ptr,# [M, B, D] / [M, B] write-only (commit to qn)
    alpha_out_ptr,                    # [M, B] write-only
    r0_out_ptr,                       # [B, D] write-only
    eps,
    B: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d

    gq = tl.load(g_ptr + bd, mask=mask, other=0.0)
    for _rev in range(0, M):
        i = (M - 1) - _rev
        off = (i * B + b) * D + d
        si = tl.load(s_ptr + off, mask=mask, other=0.0)
        yi = tl.load(y_ptr + off, mask=mask, other=0.0)
        ri = tl.load(rho_ptr + i * B + b)
        tl.store(s_dst_ptr + off, si, mask=mask)
        tl.store(y_dst_ptr + off, yi, mask=mask)
        tl.store(rho_dst_ptr + i * B + b, ri)

        ai = ri * tl.sum(tl.where(mask, si * gq, 0.0), axis=0)
        gq = gq - ai * yi
        tl.store(alpha_out_ptr + i * B + b, ai)

    last_off = ((M - 1) * B + b) * D + d
    sl = tl.load(s_ptr + last_off, mask=mask, other=0.0)
    yl = tl.load(y_ptr + last_off, mask=mask, other=0.0)
    num = tl.sum(tl.where(mask, sl * yl, 0.0), axis=0)
    den = tl.sum(tl.where(mask, yl * yl, 0.0), axis=0)
    v1 = num / den
    v1 = tl.where((den == 0.0) | (v1 != v1) | (tl.abs(v1) > 1.0e30), eps, v1)
    rv = tl.maximum(v1, 0.0) * gq
    tl.store(r0_out_ptr + bd, rv, mask=mask)


@triton.jit
def _lbfgs_fwd_loop_kernel(
    r0_in_ptr,                        # [B, D] read-only
    s_ptr, y_ptr, rho_ptr, alpha_ptr, # read-only!
    out_dq_ptr,                       # [B, D] write-only
    B: tl.constexpr, M: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    bd = b * D + d

    rv = tl.load(r0_in_ptr + bd, mask=mask, other=0.0)
    for i in range(0, M):
        off = (i * B + b) * D + d
        si = tl.load(s_ptr + off, mask=mask, other=0.0)
        yi = tl.load(y_ptr + off, mask=mask, other=0.0)
        ri = tl.load(rho_ptr + i * B + b)
        ai = tl.load(alpha_ptr + i * B + b)
        beta = ri * tl.sum(tl.where(mask, yi * rv, 0.0), axis=0)
        rv = rv + (ai - beta) * si

    tl.store(out_dq_ptr + bd, -rv, mask=mask)


@triton.jit
def _wolfe_select_kernel(
    x_set_ptr,   # [B, M_LS, D]
    c_ptr,       # [B, M_LS]
    g_x_ptr,     # [B, M_LS, D]
    step_ptr,    # [B, D]
    scale_ptr,   # [M_LS]
    sel_x_ptr,   # [B, D]
    sel_c_ptr,   # [B]
    sel_g_ptr,   # [B, D]
    sel_idx_ptr, # [B, M_LS] int32
    exp_x_ptr,   # [B, D]
    exp_c_ptr,   # [B]
    exp_g_ptr,   # [B, D]
    exp_idx_ptr, # [B, M_LS] int32
    c1, c2,
    M_LS: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    MODE: tl.constexpr,  # 0=wolfe, 1=strong, 2=approx_wolfe, 3=approx_strong
):
    b = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    step = tl.load(step_ptr + b * D + d, mask=mask, other=0.0)

    c0 = tl.load(c_ptr + b * M_LS + 0)
    g0_vec = tl.load(g_x_ptr + (b * M_LS + 0) * D + d, mask=mask, other=0.0)
    g_step = tl.sum(tl.where(mask, g0_vec * step, 0.0), axis=0)

    best_sw = -1.0
    sel_j = 0
    best_sa = -1.0
    arm_j = 0
    for j in range(0, M_LS):
        cj = tl.load(c_ptr + b * M_LS + j)
        scj = tl.load(scale_ptr + j)
        gj_vec = tl.load(g_x_ptr + (b * M_LS + j) * D + d, mask=mask, other=0.0)
        g_full = tl.sum(tl.where(mask, gj_vec * step, 0.0), axis=0)

        arm = cj <= (c0 + c1 * scj * g_step)
        if (MODE == 0) or (MODE == 2):
            w2 = g_full >= (c2 * g_step)
        else:
            w2 = tl.abs(g_full) <= (c2 * tl.abs(g_step))
        sw = tl.where(arm & w2, scj + 0.1, 0.0)
        sa = tl.where(arm, scj + 0.1, 0.0)
        upd_w = sw > best_sw
        best_sw = tl.where(upd_w, sw, best_sw)
        sel_j = tl.where(upd_w, j, sel_j)
        upd_a = sa > best_sa
        best_sa = tl.where(upd_a, sa, best_sa)
        arm_j = tl.where(upd_a, j, arm_j)

    if MODE == 1:
        exp_j = sel_j
    elif MODE == 0:
        exp_j = tl.where(sel_j == 0, arm_j, sel_j)
    else:
        exp_j = tl.where(sel_j == 0, arm_j, sel_j)
        exp_j = tl.where(exp_j == 0, 1, exp_j)

    sel_flat = b * M_LS + sel_j
    exp_flat = b * M_LS + exp_j
    tl.store(sel_c_ptr + b, tl.load(c_ptr + sel_flat))
    tl.store(exp_c_ptr + b, tl.load(c_ptr + exp_flat))
    tl.store(sel_x_ptr + b * D + d, tl.load(x_set_ptr + sel_flat * D + d, mask=mask, other=0.0), mask=mask)
    tl.store(sel_g_ptr + b * D + d, tl.load(g_x_ptr + sel_flat * D + d, mask=mask, other=0.0), mask=mask)
    tl.store(exp_x_ptr + b * D + d, tl.load(x_set_ptr + exp_flat * D + d, mask=mask, other=0.0), mask=mask)
    tl.store(exp_g_ptr + b * D + d, tl.load(g_x_ptr + exp_flat * D + d, mask=mask, other=0.0), mask=mask)
    for j in range(0, M_LS):
        tl.store(sel_idx_ptr + b * M_LS + j, sel_flat)
        tl.store(exp_idx_ptr + b * M_LS + j, exp_flat)


def _npu_initialize_cuda_graph(self, inputs):
    """Drop-in Ascend NPUGraph capture for cuRobo v2 GraphExecutor."""
    dev = torch.device(self._device)
    if dev.type != "npu":
        return self._orig_initialize_cuda_graph(inputs)

    gc.collect()
    torch.npu.synchronize(dev)

    self._graph_input = tuple(t.clone() if hasattr(t, "clone") else t for t in inputs)
    current = torch.npu.current_stream(dev)
    stream = torch.npu.Stream(device=dev)
    self._npu_stream = stream

    stream.wait_stream(current)
    with torch.npu.stream(stream):
        for _ in range(2):
            self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)
    current.wait_stream(stream)
    torch.npu.synchronize(dev)

    for dst, src in zip(self._graph_input, inputs):
        if hasattr(dst, "copy_"):
            dst.copy_(src)

    self._graph = torch.npu.NPUGraph()
    stream.wait_stream(current)
    with torch.npu.graph(self._graph, stream=stream):
        self._graph_output = self._capture_fn(*self._graph_input, **self._capture_fn_kwargs)
    current.wait_stream(stream)
    torch.npu.synchronize(dev)

    if not isinstance(self._graph_output, tuple):
        self._graph_output = (self._graph_output,)


@contextmanager
def install_s4_npu_graph_and_lbfgs(enable_graph=True, enable_triton_lbfgs=True):
    from curobo._src.optim.gradient import lbfgs as lbfgs_mod
    from curobo._src.optim.gradient import line_search_strategy as ls_mod
    from curobo._src.optim.gradient.line_search_result import LineSearchResult
    from curobo._src.optim.gradient.line_search_state import LineSearchState
    from curobo._src.util import cuda_graph_util, cuda_stream_util
    from curobo import runtime

    orig_init_graph = cuda_graph_util.GraphExecutor._initialize_cuda_graph
    orig_step_dir = lbfgs_mod.LBFGSOpt._get_step_direction_impl
    orig_torch_wolfe = ls_mod.BaseWolfeLineSearchStrategy._torch_wolfe_search
    orig_cuda_event_timers = runtime.cuda_event_timers

    def patched_init_graph(self, inputs):
        self._orig_initialize_cuda_graph = lambda inp: orig_init_graph(self, inp)
        return _npu_initialize_cuda_graph(self, inputs)

    @contextmanager
    def noop_stream_ctx(*args, **kwargs):
        yield

    def noop_sync_streams(*args, **kwargs):
        return None

    def noop_create_streams(device, enabled=None):
        return None, None

    @torch.no_grad()
    def triton_lbfgs_step_dir(self, iteration_state):
        m = int(self._core.config.history)
        d = int(self._core.opt_dim)
        q = iteration_state.exploration_action.view(-1, d).contiguous()
        grad_q = iteration_state.exploration_gradient.view(-1, d).contiguous()
        b = q.shape[0]
        if (
            q.device.type != "npu"
            or q.dtype != torch.float32
            or m < 1
            or m > 64
            or d > 512
            or not self._core.config.stable_mode
        ):
            return orig_step_dir(self, iteration_state)

        qn = self._qn
        stg = getattr(qn, "_triton_stg_v2", None)
        if stg is None or stg[0].shape != (m, b, d):
            stg = (
                torch.empty((m, b, d), device=q.device, dtype=torch.float32),
                torch.empty((m, b, d), device=q.device, dtype=torch.float32),
                torch.empty((m, b), device=q.device, dtype=torch.float32),
                torch.empty((b, d), device=q.device, dtype=torch.float32),
            )
            qn._triton_stg_v2 = stg
        s_stg, y_stg, rho_stg, r0_stg = stg

        block_d = triton.next_power_of_2(max(d, 16))
        out_dq = qn.step_q_buffer.view(b, d)
        alpha_buf = qn.alpha.view(m, b)
        _lbfgs_shift_update_kernel[(b,)](
            q, grad_q,
            qn.x_0.view(b, d), qn.grad_0.view(b, d),
            qn.s.view(m, b, d), qn.y.view(m, b, d), qn.rho.view(m, b),
            s_stg, y_stg, rho_stg,
            B=b, M=m, D=d, BLOCK_D=block_d,
        )
        _lbfgs_bwd_loop_kernel[(b,)](
            grad_q,
            s_stg, y_stg, rho_stg,
            qn.s.view(m, b, d), qn.y.view(m, b, d), qn.rho.view(m, b),
            alpha_buf, r0_stg,
            float(self._core.config.epsilon),
            B=b, M=m, D=d, BLOCK_D=block_d,
        )
        _lbfgs_fwd_loop_kernel[(b,)](
            r0_stg,
            s_stg, y_stg, rho_stg, alpha_buf,
            out_dq,
            B=b, M=m, D=d, BLOCK_D=block_d,
        )
        return out_dq.view(-1, self._core.action_horizon, self._core.action_dim)

    def triton_wolfe_search(
        self, x_set, step_vec, c, g_x, context,
        compute_curvature_condition, handle_no_valid_step,
    ):
        b, m_ls, d = x_set.shape
        if x_set.device.type != "npu" or x_set.dtype != torch.float32 or d > 512 or m_ls < 2 or m_ls > 16:
            return orig_torch_wolfe(
                self, x_set, step_vec, c, g_x, context,
                compute_curvature_condition, handle_no_valid_step,
            )
        if isinstance(self, ls_mod.ApproxStrongWolfeLineSearchStrategy):
            mode = 3
        elif isinstance(self, ls_mod.ApproxWolfeLineSearchStrategy):
            mode = 2
        elif isinstance(self, ls_mod.StrongWolfeLineSearchStrategy):
            mode = 1
        elif isinstance(self, ls_mod.WolfeLineSearchStrategy):
            mode = 0
        else:
            return orig_torch_wolfe(
                self, x_set, step_vec, c, g_x, context,
                compute_curvature_condition, handle_no_valid_step,
            )

        wbufs = getattr(self, "_triton_wolfe_bufs", None)
        key = (b, m_ls, d, x_set.device)
        if wbufs is None or wbufs[0] != key:
            dev = x_set.device
            wbufs = (
                key,
                torch.empty((b, d), device=dev, dtype=torch.float32),
                torch.empty((b,), device=dev, dtype=torch.float32),
                torch.empty((b, d), device=dev, dtype=torch.float32),
                torch.empty((b, m_ls), device=dev, dtype=torch.int32),
                torch.empty((b, d), device=dev, dtype=torch.float32),
                torch.empty((b,), device=dev, dtype=torch.float32),
                torch.empty((b, d), device=dev, dtype=torch.float32),
                torch.empty((b, m_ls), device=dev, dtype=torch.int32),
            )
            self._triton_wolfe_bufs = wbufs
        _, sel_x, sel_c, sel_g, sel_idx, exp_x, exp_c, exp_g, exp_idx = wbufs

        block_d = triton.next_power_of_2(max(d, 16))
        _wolfe_select_kernel[(b,)](
            x_set.contiguous(),
            c.reshape(b, m_ls).contiguous(),
            g_x.contiguous(),
            step_vec.reshape(b, d).contiguous(),
            context.line_search_scale.reshape(m_ls).contiguous(),
            sel_x, sel_c, sel_g, sel_idx,
            exp_x, exp_c, exp_g, exp_idx,
            float(context.line_search_c_1),
            float(context.line_search_c_2),
            M_LS=m_ls, D=d, BLOCK_D=block_d, MODE=mode,
        )
        return LineSearchResult(
            selected_state=LineSearchState(
                action=sel_x.view(b, context.action_horizon, context.action_dim),
                cost=sel_c,
                gradient=sel_g.view(b, context.action_horizon, context.action_dim),
                idxs=sel_idx,
            ),
            exploration_state=LineSearchState(
                action=exp_x.view(b, context.action_horizon, context.action_dim),
                cost=exp_c,
                gradient=exp_g.view(b, context.action_horizon, context.action_dim),
                idxs=exp_idx,
            ),
        )

    with ExitStack() as stack:
        if enable_graph:
            stack.enter_context(patch.object(cuda_graph_util.GraphExecutor, "_initialize_cuda_graph", patched_init_graph))
            stack.enter_context(patch.object(cuda_stream_util, "cuda_stream_context", noop_stream_ctx))
            stack.enter_context(patch.object(cuda_stream_util, "synchronize_cuda_streams", noop_sync_streams))
            stack.enter_context(patch.object(cuda_stream_util, "create_cuda_stream_pair", noop_create_streams))
            from curobo._src.transition import robot_state_transition
            stack.enter_context(patch.object(robot_state_transition, "cuda_stream_context", noop_stream_ctx))
            stack.enter_context(patch.object(robot_state_transition, "synchronize_cuda_streams", noop_sync_streams))
            stack.enter_context(patch.object(robot_state_transition, "create_cuda_stream_pair", noop_create_streams))
            runtime.cuda_event_timers = False
        if enable_triton_lbfgs:
            stack.enter_context(patch.object(lbfgs_mod.LBFGSOpt, "_get_step_direction_impl", triton_lbfgs_step_dir))
            stack.enter_context(patch.object(ls_mod.BaseWolfeLineSearchStrategy, "_torch_wolfe_search", triton_wolfe_search))
        try:
            yield
        finally:
            runtime.cuda_event_timers = orig_cuda_event_timers
