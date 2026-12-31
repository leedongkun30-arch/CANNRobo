"""Modular 100% bit-exact Wave 4 runtime optimizations for Unitree G1-29 / G1-49 on Ascend 950PR."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import os
import textwrap
from unittest.mock import patch


@dataclass(frozen=True)
class G1Wave4Config:
    """Feature flags for the strictly bit-exact Unitree G1 Wave 4 optimization pack."""

    enable_lm_kb2: bool = True
    enable_wrench_p56: bool = True
    enable_wrench_link: bool = True
    enable_vjp_1wave: bool = True
    enable_vjp_bn512: bool = True
    enable_pose_t4: bool = True
    enable_pose_fused1d: bool = True
    enable_cuboid_ks8: bool = True
    enable_cuboid_hoist: bool = True
    enable_eager_cuboid: bool = True
    enable_lbfgs_dyn: bool = True
    enable_h4_bmask: bool = True
    enable_h4_smalln_notopk: bool = True
    enable_rnea_vec32: bool = True
    enable_k8_aabb: bool = True
    enable_opt34_host_prm: bool = True
    enable_opt38_prefix_conn: bool = True
    enable_opt39_prm_fast: bool = True
    enable_opt40_s23: bool = True
    timeopt_cell: int = 256
    s23_grid: int = 224
    s23_grid_small: int = 112

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "G1Wave4Config":
        src = os.environ if env is None else env
        return cls(
            enable_lm_kb2=src.get("G1_LM_KB2", "1") == "1",
            enable_wrench_p56=src.get("G1_WRENCH_P56", "1") == "1",
            enable_wrench_link=src.get("G1_WRENCH_LINK", "1") == "1",
            enable_vjp_1wave=src.get("G1_VJP_1WAVE", "1") == "1",
            enable_vjp_bn512=src.get("G1_VJP_BN512", "1") == "1",
            enable_pose_t4=src.get("G1_POSE_T4", "1") == "1",
            enable_pose_fused1d=src.get("G1_POSE_FUSED1D", "1") == "1",
            enable_cuboid_ks8=src.get("G1_CUBOID_KS8", "1") == "1",
            enable_cuboid_hoist=src.get("G1_CUBOID_HOIST", "1") == "1",
            enable_eager_cuboid=src.get("G1_EAGER_CUBOID", "1") == "1",
            enable_lbfgs_dyn=src.get("G1_LBFGS_DYN", "1") == "1",
            enable_h4_bmask=src.get("G1_H4_BMASK", "1") == "1",
            enable_h4_smalln_notopk=src.get("G1_H4_SMALLN_NOTOPK", "1") == "1",
            enable_rnea_vec32=src.get("G1_RNEA_VEC32", "1") == "1",
            enable_k8_aabb=src.get("G1_K8_AABB", "1") == "1",
            enable_opt34_host_prm=src.get("G1_OPT34", "1") == "1",
            enable_opt38_prefix_conn=src.get("G1_OPT38_PREFIX_CONN", "1") == "1",
            enable_opt39_prm_fast=src.get("G1_OPT39", "1") == "1",
            enable_opt40_s23=src.get("G1_OPT40_S23", "1") == "1",
            timeopt_cell=int(src.get("G1_TO_CELL", "256")),
            s23_grid=224 if src.get("G1_S23_GRID", "auto") == "auto" else int(src["G1_S23_GRID"]),
            s23_grid_small=int(src.get("G1_S23_GRID_SMALL", "112")),
        )


def _make_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _soa_sphere_wrench_p56_kernel(
        SPH_sbh, G0_sbh, S0_ptr, G1_sbh, S1_ptr,
        SP_ia_ptr, SP_ib_ptr, SP_g_ptr, SP_sc_ptr,
        W_sbh, N, S: tl.constexpr,
        HAS_G0: tl.constexpr, HAS_G1: tl.constexpr, HAS_SP: tl.constexpr,
        S0_MODE: tl.constexpr, S1_MODE: tl.constexpr, SP_MODE: tl.constexpr,
        BN: tl.constexpr, N_CORES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_blk = tl.program_id(1)
        n = n_blk * BN + tl.arange(0, BN)
        ok = n < N
        sn = S * N
        if HAS_G0 and S0_MODE == 1:
            sc0_n = tl.load(S0_ptr + n, ok, other=1.0)
        if HAS_G1 and S1_MODE == 1:
            sc1_n = tl.load(S1_ptr + n, ok, other=1.0)
        if HAS_SP:
            s_ia = tl.load(SP_ia_ptr + n, ok, other=-1)
            s_ib = tl.load(SP_ib_ptr + n, ok, other=-1)
            sgx = tl.load(SP_g_ptr + 0 * N + n, ok, other=0.0)
            sgy = tl.load(SP_g_ptr + 1 * N + n, ok, other=0.0)
            sgz = tl.load(SP_g_ptr + 2 * N + n, ok, other=0.0)
            if SP_MODE == 1:
                ssc = tl.load(SP_sc_ptr + n, ok, other=1.0)
                sgx = sgx * ssc
                sgy = sgy * ssc
                sgz = sgz * ssc
        for s in range(pid, S, N_CORES):
            off = s * N + n
            sx = tl.load(SPH_sbh + 0 * sn + off, ok, other=0.0)
            sy = tl.load(SPH_sbh + 1 * sn + off, ok, other=0.0)
            sz = tl.load(SPH_sbh + 2 * sn + off, ok, other=0.0)
            if HAS_G0:
                fx = tl.load(G0_sbh + 0 * sn + off, ok, other=0.0)
                fy = tl.load(G0_sbh + 1 * sn + off, ok, other=0.0)
                fz = tl.load(G0_sbh + 2 * sn + off, ok, other=0.0)
                if S0_MODE == 1:
                    fx = fx * sc0_n
                    fy = fy * sc0_n
                    fz = fz * sc0_n
                elif S0_MODE == 2:
                    sc0 = tl.load(S0_ptr + off, ok, other=1.0)
                    fx = fx * sc0
                    fy = fy * sc0
                    fz = fz * sc0
            else:
                fx = tl.zeros([BN], dtype=tl.float32)
                fy = tl.zeros([BN], dtype=tl.float32)
                fz = tl.zeros([BN], dtype=tl.float32)
            if HAS_G1:
                fx1 = tl.load(G1_sbh + 0 * sn + off, ok, other=0.0)
                fy1 = tl.load(G1_sbh + 1 * sn + off, ok, other=0.0)
                fz1 = tl.load(G1_sbh + 2 * sn + off, ok, other=0.0)
                if S1_MODE == 1:
                    fx1 = fx1 * sc1_n
                    fy1 = fy1 * sc1_n
                    fz1 = fz1 * sc1_n
                elif S1_MODE == 2:
                    sc1 = tl.load(S1_ptr + off, ok, other=1.0)
                    fx1 = fx1 * sc1
                    fy1 = fy1 * sc1
                    fz1 = fz1 * sc1
                fx = fx + fx1
                fy = fy + fy1
                fz = fz + fz1
            if HAS_SP:
                ma = s_ia == s
                mb = s_ib == s
                fx = tl.where(ma, fx + sgx, tl.where(mb, fx - sgx, fx))
                fy = tl.where(ma, fy + sgy, tl.where(mb, fy - sgy, fy))
                fz = tl.where(ma, fz + sgz, tl.where(mb, fz - sgz, fz))
            wbase = s * 6 * N + n
            tl.store(W_sbh + wbase + 0 * N, fx, ok)
            tl.store(W_sbh + wbase + 1 * N, fy, ok)
            tl.store(W_sbh + wbase + 2 * N, fz, ok)
            tl.store(W_sbh + wbase + 3 * N, sy * fz - sz * fy, ok)
            tl.store(W_sbh + wbase + 4 * N, sz * fx - sx * fz, ok)
            tl.store(W_sbh + wbase + 5 * N, sx * fy - sy * fx, ok)

    @triton.jit
    def _pose_soa_to_aos_t4_kernel(POSE_soa, TPOS, TQUAT, N, BN: tl.constexpr):
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        mn = n < N
        r16 = tl.arange(0, 16)
        t_p = r16 // 3
        c_p = r16 - t_p * 3
        row_p = t_p * 7 + c_p
        mp = (r16 < 12)[:, None] & mn[None, :]
        p_mat = tl.load(POSE_soa + row_p[:, None] * N + n[None, :], mask=mp, other=0.0)
        tl.store(TPOS + n[:, None] * 12 + r16[None, :], tl.trans(p_mat), mask=mn[:, None] & (r16[None, :] < 12))

        t_q = r16 >> 2
        c_q = r16 & 3
        row_q = t_q * 7 + 3 + c_q
        q_mat = tl.load(POSE_soa + row_q[:, None] * N + n[None, :], mask=mn[None, :], other=0.0)
        tl.store(TQUAT + n[:, None] * 16 + r16[None, :], tl.trans(q_mat), mask=mn[:, None])

    return _soa_sphere_wrench_p56_kernel, _pose_soa_to_aos_t4_kernel


def install_g1_wave4_opt(stack, config: G1Wave4Config | None = None):
    """Install all bit-exact Wave 4 runtime kernel overrides onto an ExitStack."""
    cfg = G1Wave4Config.from_env() if config is None else config
    import triton

    wrench_p56_kernel = None
    pose_t4_kernel = None
    if cfg.enable_wrench_p56 or cfg.enable_pose_t4:
        wrench_p56_kernel, pose_t4_kernel = _make_kernels()

    if cfg.enable_lm_kb2:
        import v2fast_npu_graph as vng

        orig_lm_kb = vng._v090_lm_chol_solve_kb_kernel

        class _LmCholKb2Proxy:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    if len(args) >= 11:
                        b_arg = int(args[10])
                        if kwargs.get("KB") == 4 and 32 <= b_arg <= 64:
                            kw2 = dict(kwargs)
                            kw2["KB"] = 2
                            return orig_lm_kb[(triton.cdiv(b_arg, 2),)](*args, **kw2)
                    return orig_lm_kb[grid](*args, **kwargs)
                return _launch

        stack.enter_context(patch.object(vng, "_v090_lm_chol_solve_kb_kernel", _LmCholKb2Proxy()))

    if cfg.enable_lbfgs_dyn:
        import v2fast_npu_graph as vng_ld
        from . import lbfgs_fused1_dyn as lfd

        stack.enter_context(patch.object(vng_ld, "_lbfgs_v090_fused1_kernel", lfd._lbfgs_v090_fused1_dyn_kernel))
        stack.enter_context(
            patch.object(vng_ld, "_lbfgs_v090_commit_tiled_kernel", lfd._lbfgs_v090_commit_tiled_dyn_kernel)
        )
        stack.enter_context(
            patch.object(vng_ld, "_lbfgs_v090_twoloop_large_kernel", lfd._lbfgs_v090_twoloop_large_dyn_kernel)
        )

    if cfg.enable_wrench_p56:
        import triton_v2_kinematics as fk_mod

        orig_wrench = fk_mod._soa_sphere_wrench_kernel

        class _WrenchP56Proxy:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    s_arg = int(kwargs.get("S", 0))
                    if s_arg >= 128 and isinstance(grid, tuple) and len(grid) == 2:
                        n_b = int(grid[1])
                        nc = max(1, 56 // max(1, n_b))
                        kw2 = dict(kwargs)
                        kw2["N_CORES"] = nc
                        return wrench_p56_kernel[(nc, n_b)](*args, **kw2)
                    return orig_wrench[grid](*args, **kwargs)
                return _launch

        stack.enter_context(patch.object(fk_mod, "_soa_sphere_wrench_kernel", _WrenchP56Proxy()))

    if cfg.enable_wrench_link:
        import torch
        import triton_v2_kinematics as fk_mod_wl
        from . import wrench_link_red as wlr

        def _g1_run_link_wrench(
            owner, n, sph_xyz_sbh, g0, sc0, m0, g1, sc1, m1,
            sp_ia, sp_ib, sp_g, sp_sc, sp_mode, has_g0, has_g1, has_sp, dummy, red_soa,
        ):
            lw_meta = wlr.get_link_wrench_meta(owner, max_chunk=32)
            w_link = wlr.get_link_wrench_buf(lw_meta, n, sph_xyz_sbh.device)
            used_ac = False
            if sph_xyz_sbh.device.type == "npu":
                try:
                    from ascend_motion.native_cann import (
                        launch_g1_link_wrench_ac,
                        should_use_native_cann_fallback_only,
                    )

                    if should_use_native_cann_fallback_only():
                        used_ac = launch_g1_link_wrench_ac(
                            sph_xyz_sbh, g0, sc0 if m0 else dummy, g1, sc1 if m1 else dummy,
                            sp_ia, sp_ib, sp_g, sp_sc if sp_mode else dummy,
                            lw_meta["starts"], lw_meta["ends"], lw_meta["sp_idx"], w_link,
                            has_g0=bool(has_g0), has_g1=bool(has_g1), has_sp=bool(has_sp),
                            s0_mode=int(m0), s1_mode=int(m1), sp_mode=int(sp_mode),
                        )
                except (ImportError, RuntimeError, OSError):
                    used_ac = False
            la = lw_meta["n_active"]
            if not used_ac:
                lw_bn = 512 if n >= 256 else (128 if n >= 64 else 64)
                wlr._soa_link_wrench_kernel[(la, triton.cdiv(n, lw_bn))](
                    sph_xyz_sbh,
                    g0, sc0 if m0 else dummy,
                    g1, sc1 if m1 else dummy,
                    sp_ia, sp_ib, sp_g, sp_sc if sp_mode else dummy,
                    lw_meta["starts"], lw_meta["ends"], lw_meta["sp_idx"],
                    w_link, n, S=owner.n_spheres, L=la,
                    HAS_G0=has_g0, HAS_G1=has_g1, HAS_SP=has_sp,
                    S0_MODE=m0, S1_MODE=m1, SP_MODE=sp_mode, BN=lw_bn,
                    enable_fp_fusion=True,
                )
            torch.mm(lw_meta["link_mask_t"], w_link.view(la, 6 * n), out=red_soa.view(owner.n_dof, 6 * n))

        src_bwd = textwrap.dedent(inspect.getsource(fk_mod_wl._TritonFKFunction.backward))
        old_w_blk = """        _soa_sphere_wrench_kernel[(owner.n_spheres, triton.cdiv(n, w_bn))](
            sph_xyz_sbh,
            g0, sc0 if m0 else dummy,
            g1, sc1 if m1 else dummy,
            sp_ia, sp_ib, sp_g, sp_sc if sp_mode else dummy,
            wrench_sbh, n, S=owner.n_spheres,
            HAS_G0=has_g0, HAS_G1=has_g1, HAS_SP=has_sp,
            S0_MODE=m0, S1_MODE=m1, SP_MODE=sp_mode, BN=w_bn,
            enable_fp_fusion=True,
        )"""
        old_mm_line = (
            "        torch.mm(owner._sphere_mask_t, wrench_sbh.view(owner.n_spheres, 6 * n), "
            "out=red_soa.view(owner.n_dof, 6 * n))"
        )
        if old_w_blk in src_bwd and old_mm_line in src_bwd:
            i0 = src_bwd.index(old_w_blk)
            i1 = src_bwd.index(old_mm_line, i0) + len(old_mm_line)
            orig_seg = src_bwd[i0:i1]
            new_seg = (
                "        if owner.n_spheres >= 128 and len(dense_g) <= 2 and len(sparse_g) <= 1:\n"
                "            _g1_run_link_wrench(owner, n, sph_xyz_sbh, g0, sc0, m0, g1, sc1, m1, "
                "sp_ia, sp_ib, sp_g, sp_sc, sp_mode, has_g0, has_g1, has_sp, dummy, red_soa)\n"
                "        else:\n"
                + "\n".join("    " + ln if ln else "" for ln in orig_seg.splitlines())
            )
            ctx_bwd = dict(vars(fk_mod_wl))
            ctx_bwd["_g1_run_link_wrench"] = _g1_run_link_wrench
            exec(compile(src_bwd[:i0] + new_seg + src_bwd[i1:], "<g1-wrench-link>", "exec"), ctx_bwd)
            stack.enter_context(
                patch.object(fk_mod_wl._TritonFKFunction, "backward", staticmethod(ctx_bwd["backward"]))
            )

    if cfg.enable_vjp_1wave or cfg.enable_vjp_bn512:
        import triton_v2_kinematics as fk_mod2

        orig_vjp = fk_mod2._finish_vjp_soa_kernel

        class _Vjp1WaveProxy:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    if (
                        len(args) >= 12
                        and isinstance(grid, tuple)
                        and len(grid) == 2
                    ):
                        n_arg = int(args[11])
                        dof_arg = int(grid[1])
                        if cfg.enable_vjp_bn512 and n_arg >= 256 and dof_arg <= 56:
                            kw2 = dict(kwargs)
                            kw2["BN"] = 512
                            return orig_vjp[(triton.cdiv(n_arg, 512), dof_arg)](*args, **kw2)
                        if cfg.enable_vjp_1wave and kwargs.get("BN") == 128 and 128 < n_arg <= 256 and dof_arg <= 56:
                            kw2 = dict(kwargs)
                            kw2["BN"] = 256
                            return orig_vjp[(1, dof_arg)](*args, **kw2)
                    return orig_vjp[grid](*args, **kwargs)
                return _launch

        stack.enter_context(patch.object(fk_mod2, "_finish_vjp_soa_kernel", _Vjp1WaveProxy()))

    if cfg.enable_pose_t4:
        import triton_v2_kinematics as fk_mod3

        orig_pose_s2a = fk_mod3._pose_soa_to_aos_kernel

        class _PoseS2AT4Proxy:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    if kwargs.get("T") == 4 and len(args) >= 4:
                        n_arg = int(args[3])
                        if n_arg >= 256:
                            if getattr(args[0], "device", None) is not None and args[0].device.type == "npu":
                                try:
                                    from ascend_motion.native_cann import (
                                        launch_g1_pose_soa_to_aos_t4_ac,
                                        should_use_native_cann,
                                    )

                                    if should_use_native_cann() and launch_g1_pose_soa_to_aos_t4_ac(
                                        args[0], args[1].reshape(-1), args[2].reshape(-1), t_tool=4
                                    ):
                                        return None
                                except (ImportError, RuntimeError, OSError):
                                    bn_t4 = 64 if n_arg >= 2048 else 256
                            bn_t4 = 64 if n_arg >= 2048 else 256
                            return pose_t4_kernel[(triton.cdiv(n_arg, bn_t4),)](
                                args[0], args[1].reshape(-1), args[2].reshape(-1), n_arg, BN=bn_t4,
                            )
                    return orig_pose_s2a[grid](*args, **kwargs)
                return _launch

        stack.enter_context(patch.object(fk_mod3, "_pose_soa_to_aos_kernel", _PoseS2AT4Proxy()))

    if cfg.timeopt_cell > 0:
        import triton_v2fast_timeopt_sparse as tvts

        cls_ts = getattr(tvts, "SparseTimeOptState", None) or getattr(tvts, "_SparseTimeOptState", None)
        if cls_ts is not None:
            src_ts = textwrap.dedent(inspect.getsource(cls_ts.__init__))
            old_cell = "self.cell = 256 if self.dof <= 8 else 512"
            if old_cell in src_ts:
                new_cell = f"self.cell = {int(cfg.timeopt_cell)} if self.dof <= 32 else 512"
                ctx_ts = dict(vars(tvts))
                exec(compile(src_ts.replace(old_cell, new_cell), "<g1-to-cell>", "exec"), ctx_ts)
                stack.enter_context(patch.object(cls_ts, "__init__", ctx_ts["__init__"]))

    if cfg.enable_cuboid_ks8:
        import triton_v2_cuboid as tvc_ks

        ks_rule = (
            "ks = 8 if (256 <= s <= 448 and bh <= 1536) "
            "else (13 if s >= 560 else (10 if s >= 160 else (4 if s >= 65 else 1)))"
        )
        old_ks = "ks = 10 if s >= 160 else (4 if s >= 65 else 1)"
        old_st_bn = "block_n = 512 if bh >= 512 else (256 if bh >= 256 else (128 if bh >= 128 else 64))"
        new_st_bn = (
            "block_n = 1024 if (not swept and bh >= 768) "
            "else (512 if bh >= 512 else (256 if bh >= 256 else (128 if bh >= 128 else 64)))"
        )
        src_fwd = textwrap.dedent(inspect.getsource(tvc_ks._TritonCuboidSoAFn.forward))
        if old_ks in src_fwd:
            ctx_ks = dict(vars(tvc_ks))
            src_fwd2 = src_fwd.replace(old_ks, ks_rule).replace(
                old_st_bn + "\n        swept = (trajectory_dt is not None) and (h > 1)",
                "swept = (trajectory_dt is not None) and (h > 1)\n        " + new_st_bn,
            )
            exec(compile(src_fwd2, "<g1-cuboid-ks8-fwd>", "exec"), ctx_ks)
            stack.enter_context(
                patch.object(tvc_ks._TritonCuboidSoAFn, "forward", staticmethod(ctx_ks["forward"]))
            )
        src_s1 = textwrap.dedent(inspect.getsource(tvc_ks.install_s1_collision.__wrapped__))
        if old_ks in src_s1:
            ctx_s1 = dict(vars(tvc_ks))
            src_s1_2 = src_s1.replace(old_ks, ks_rule).replace(old_st_bn, new_st_bn)
            exec(compile(src_s1_2, "<g1-cuboid-ks8-s1>", "exec"), ctx_s1)
            fn_s1 = ctx_s1["install_s1_collision"]
            stack.enter_context(patch.object(tvc_ks, "install_s1_collision", fn_s1))

    if cfg.enable_cuboid_hoist:
        import triton_v2_cuboid as tvc_ch
        from . import cuboid_ks_hoist as ckh

        orig_st_ks = tvc_ch._v2_cuboid_static_ks_kernel

        class _CuboidHoistProxy:
            def __init__(self, orig_k, hoist_k):
                self._orig = orig_k
                self._hoist = hoist_k

            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    if isinstance(grid, tuple) and len(grid) == 2:
                        o_arg = int(kwargs.get("O", 0))
                        if 0 < o_arg <= 256 and len(args) >= 13 and getattr(args[0], "device", None) is not None and args[0].device.type == "npu":
                            try:
                                from ascend_motion.native_cann import (
                                    launch_g1_cuboid_static_hoist_ac,
                                    should_use_native_cann,
                                )

                                if should_use_native_cann() and launch_g1_cuboid_static_hoist_ac(
                                    args[0], args[1], args[2], args[3], args[4],
                                    args[5], args[6], args[7], args[8], args[9], args[10],
                                    b=int(args[11]),
                                    mask_rows=int(args[12]),
                                    h=int(kwargs.get("H", 1)),
                                    s=int(kwargs.get("S", 1)),
                                    o=o_arg,
                                    ks=int(kwargs.get("KS", 1)),
                                    sum_in_blk=bool(kwargs.get("SUM_IN_BLK", False)),
                                    use_mask=bool(kwargs.get("USE_MASK", False)),
                                    mask_scalar=bool(kwargs.get("MASK_SCALAR", True)),
                                    compute_grad=bool(kwargs.get("COMPUTE_GRAD", True)),
                                ):
                                    return None
                            except (ImportError, RuntimeError, OSError):
                                pass
                        if 0 < o_arg <= 128:
                            kw2 = dict(kwargs)
                            kw2["O_TILE"] = triton.next_power_of_2(max(o_arg, 16))
                            return self._hoist[grid](*args, **kw2)
                    return self._orig[grid](*args, **kwargs)

                return _launch

        stack.enter_context(
            patch.object(
                tvc_ch,
                "_v2_cuboid_static_ks_kernel",
                _CuboidHoistProxy(orig_st_ks, ckh._v2_cuboid_static_ks_hoist_kernel),
            )
        )

    if cfg.enable_opt34_host_prm or cfg.enable_opt38_prefix_conn:
        from . import opt34_host_prm as opt34

        opt34.install_opt34(stack, allow_noop_record_fn=(os.environ.get("G1_PROFILE", "0") != "1"))

    if cfg.enable_opt39_prm_fast:
        from . import opt39_prm_fast as opt39

        opt39.install_opt39(stack)

    return cfg
