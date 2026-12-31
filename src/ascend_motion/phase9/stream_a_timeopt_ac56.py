import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch

from stream_a_timeopt_w3 import (
    _PYPTO_OK,
    _SEED_THREADS,
    W3SparseTimeOptState,
    _build_seed_build_w3_kernel,
)

_ASCENDC_AC56_SRC = (Path(__file__).parent / "ascendc/stream_a_timeopt_ac56.cpp").read_text()

_LIB_CACHE = None


def _get_ac56_lib():
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    import ref_ac56
    ref_ac56._get_ac56_lib()
    import pypto_pro.runtime.compile_config as cc

    cfg = cc.get_jit_compile_config()
    arch = [k for k in cfg.kernel_targets if "3510" in str(k)][0]
    tgt = cfg.kernel_targets[arch]["vec"]
    home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.0")
    flags = cfg.build_bisheng_flags(toolkit_home=home, arch=arch, target=tgt, enable_print_debug=False)
    llvm = cfg.build_llvm_args(arch)
    inc = cfg.runtime_include_flags(home)

    h = hashlib.sha256(_ASCENDC_AC56_SRC.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path("/workspace/phase9/ascendc_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = cache_dir / f"timeopt_ac56_{h}.cpp"
    so_path = cache_dir / f"timeopt_ac56_{h}.so"

    if not so_path.exists():
        cpp_path.write_text(_ASCENDC_AC56_SRC)
        cmd = [
            "bisheng", *flags, *llvm, *inc,
            f"-I{home}/compiler/tikcpp/tikcfw/interface",
            f"-I{home}/compiler/tikcpp/tikcfw/impl",
            f"-I{home}/compiler/tikcpp/tikcfw/inner_interface",
            f"-I{home}/include/ascendc",
            f"-L{home}/lib64", "-lruntime", "-lascendcl",
            str(cpp_path), "-o", str(so_path),
        ]
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(so_path))
    lib.call_timeopt_ac56_solve.argtypes = (
        [ctypes.c_uint32, ctypes.c_void_p]
        + [ctypes.c_uint64] * 30
        + [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float]
    )
    lib.call_timeopt_ac56_solve.restype = ctypes.c_int64
    _LIB_CACHE = lib
    return lib


def ac56_persistent_timeopt_solve(self, iterations: int, reference_speed=None, fixed_start=None):
    ac56_persistent_timeopt_solve._calls = getattr(ac56_persistent_timeopt_solve, "_calls", 0) + 1
    ev = self.evaluation
    dev = self.samples.device
    b = int(ev.batch_size)
    fallback = getattr(ac56_persistent_timeopt_solve, "_fallback_solve", None) or getattr(self, "_orig_solve", None)
    if (
        not _PYPTO_OK
        or dev.type != "npu"
        or self.samples.dtype != torch.float32
        or ev.path.shape[-1] > 8
        or ev.basis.count != 32
        or b > 4
    ):
        ac56_persistent_timeopt_solve._fallback_calls = getattr(ac56_persistent_timeopt_solve, "_fallback_calls", 0) + 1
        return fallback(self, iterations, reference_speed=reference_speed, fixed_start=fixed_start) if fallback is not getattr(self, "_orig_solve", None) else self._orig_solve(iterations, reference_speed=reference_speed, fixed_start=fixed_start)

    st = getattr(self, "_ac56_sparse_state", None)
    if st is None:
        st = W3SparseTimeOptState(self)
        nt = st.n_tiles
        if st.cell != 128 or st.max_per_span != 1 or nt > 128 or (b * 32) > 128:
            ac56_persistent_timeopt_solve._fallback_calls = getattr(ac56_persistent_timeopt_solve, "_fallback_calls", 0) + 1
            return fallback(self, iterations, reference_speed=reference_speed, fixed_start=fixed_start) if fallback is not getattr(self, "_orig_solve", None) else self._orig_solve(iterations, reference_speed=reference_speed, fixed_start=fixed_start)
        if st.base_c.numel() < 64:
            st.base_c = torch.empty((64,), device=dev, dtype=torch.float32)
        if st.best_cost.numel() < 64:
            st.best_cost = torch.empty((64,), device=dev, dtype=torch.float32)
        if st.numerical.numel() < 64:
            st.numerical = torch.empty((64,), device=dev, dtype=torch.int8)
        gv128 = torch.zeros((nt, 128), device=dev, dtype=torch.float32)
        gd128 = torch.zeros((nt, 128), device=dev, dtype=torch.float32)
        b0128 = torch.zeros((nt, 4, 128), device=dev, dtype=torch.float32)
        gv128[:, :st.tg] = st.tile_g_val
        gd128[:, :st.tg] = st.tile_g_dur
        b0128[:, :, :st.tg] = st.tile_b0
        st.ac_g_val = gv128.contiguous()
        st.ac_g_dur = gd128.contiguous()
        st.ac_b0 = b0128.contiguous()
        st.ac_m2_f32 = st.m2_flat.to(torch.float32).contiguous()

        st.ws_sh = torch.empty((b * nt * 16,), device=dev, dtype=torch.float32)
        st.ws_sa = torch.empty((b * nt * 16,), device=dev, dtype=torch.float32)
        st.ws_steps = torch.empty((b * nt * 8,), device=dev, dtype=torch.float32)
        st.ws_feas = torch.empty((b * nt * 16,), device=dev, dtype=torch.float32)
        st.ws_pred = torch.empty((b * 32,), device=dev, dtype=torch.float32)
        st.ws_corr = torch.empty((b * 32,), device=dev, dtype=torch.float32)
        st.ws_meta = torch.empty((b * 8,), device=dev, dtype=torch.float32)
        self._ac56_sparse_state = st

    nt = st.n_tiles
    if st.cell != 128 or st.max_per_span != 1 or nt > 128 or (b * 32) > 128:
        ac56_persistent_timeopt_solve._fallback_calls = getattr(ac56_persistent_timeopt_solve, "_fallback_calls", 0) + 1
        return fallback(self, iterations, reference_speed=reference_speed, fixed_start=fixed_start) if fallback is not getattr(self, "_orig_solve", None) else self._orig_solve(iterations, reference_speed=reference_speed, fixed_start=fixed_start)

    if b==4 and nt==29:
        lib = _get_ac56_lib()
    else:
        import ref_ac56
        lib = ref_ac56._get_ac56_lib()
    g, d = st.g_cnt, st.dof
    ref = st.zeros_ref if reference_speed is None else reference_speed.reshape(-1).to(torch.float32).contiguous()
    fix_f = st.zeros_fix if fixed_start is None else fixed_start.reshape(-1).to(torch.float32).contiguous()
    vlim, alim, jlim, lower, upper = ev.limits

    k_seed = _build_seed_build_w3_kernel(b, g, d, nt, st.cell, _SEED_THREADS)
    k_seed[None, b](
        ev.path[1].reshape(-1).contiguous(),
        ev.path[2].reshape(-1).contiguous(),
        ev.path[3].reshape(-1).contiguous(),
        ev.torque_coefficients[:, 0].reshape(-1).contiguous(),
        ev.torque_coefficients[:, 1].reshape(-1).contiguous(),
        ev.torque_coefficients[:, 2].reshape(-1).contiguous(),
        vlim.reshape(-1).contiguous(), alim.reshape(-1).contiguous(), jlim.reshape(-1).contiguous(),
        lower.reshape(-1).contiguous(), upper.reshape(-1).contiguous(),
        ref, fix_f,
        st.g_dst_tile, st.g_dst_row, st.g_f0_orig, st.g_b0_orig, st.g_b1_orig, st.g_b2_orig,
        st.vel_sc.view(-1), st.b_tp.view(-1), st.b_tm.view(-1),
        st.acc_row.view(-1), st.trq_row.view(-1), st.jrk_row.view(-1), st.dual_g.view(-1),
        st.ctrl.view(-1), st.best.view(-1), st.dual_c.view(-1), st.fixed_i8.view(-1),
        st.best_cost[:b], st.numerical[:b], st.accepted,
        st.base_c[:b], st.feas_f, st.unif_dur, st.t_red,
    )

    bd = min(56, b * nt)
    stream_ptr = ctypes.c_void_p(torch.npu.current_stream(dev).npu_stream)
    lib.call_timeopt_ac56_solve(
        bd, stream_ptr,
        st.base_c.data_ptr(), st.ctrl.data_ptr(), st.dual_c.data_ptr(), st.best.data_ptr(),
        st.fixed_i8.data_ptr(), st.best_cost.data_ptr(), st.numerical.data_ptr(),
        st.ac_g_val.data_ptr(), st.ac_g_dur.data_ptr(), st.ac_b0.data_ptr(),
        st.ac_m2_f32.data_ptr(), st.b0_flat.data_ptr(),
        st.vel_sc.data_ptr(), st.b_tp.data_ptr(), st.b_tm.data_ptr(),
        st.acc_row.data_ptr(), st.trq_row.data_ptr(), st.jrk_row.data_ptr(), st.jac_jrk.data_ptr(),
        st.slacks.data_ptr(), st.dual_g.data_ptr(), st.dsdl.data_ptr(), st.dl_c.data_ptr(),
        st.ws_sh.data_ptr(), st.ws_sa.data_ptr(), st.ws_steps.data_ptr(), st.ws_feas.data_ptr(),
        st.ws_pred.data_ptr(), st.ws_corr.data_ptr(), st.ws_meta.data_ptr(),
        b, int(iterations), nt, float(st.inv_n_dur), float(st.inv_m_tot),
    )

    return st.best.clone(), (st.feas_f > 0.5), st.unif_dur, (st.numerical[:b] != 0)
