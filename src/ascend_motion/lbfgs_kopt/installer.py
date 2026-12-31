"""Runtime context manager installing the AscendMotion bit-exact L-BFGS & hot-path kernels."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import sys
from typing import Dict, Iterator, Optional
from unittest.mock import patch

from .config import LbfgsKoptConfig
from .kernels_hotpath import (
    _exact_self_min_dist_soa_ub_kernel,
    _exact_self_min_dist_soa_ub_2d_kernel,
    _exact_self_min_dist_ub_gather_kernel,
    _k8_aabb_seed_bmask_kernel,
    _k8_aabb_narrow_kernel,
    _k7_triton_gather_chol_kernel,
    _k9_cuboid_static_dual_eta_sbh_kernel,
    _k9_shortlist_build_cand_kernel,
    _k9_shortlist_score_kernel,
    _k9_sum2_sbh_dim0_kernel,
    _k10_exact_obb_min_dist_soa_2d_kernel,
    _k10_min_sb_dim0_kernel,
)
from .kernels_lbfgs import (
    _bspline_pack_ctrl_vec_kernel,
    _k5c_wolfe_update_best_kernel,
    _lbfgs_chomp_1kern_kernel,
)
from .kernels_timeopt import (
    _k11_accept_cand_kernel,
    _k11_deriv_scale_pack_kernel,
    _k11_irls_assemble_sys_kernel,
    _k11_irls_prep_wb_bnd_kernel,
    _k11_irls_unpack_knots_kernel,
    _k11_required_dt_kernel,
    _k12_ik_rank_gather_kernel,
    _k13a_init_fit_kernel,
    _k13b_timeopt_status_copy_kernel,
    _k13c_val_masks_kernel,
)
from .kernels_wave4 import (
    _k14a_octree_prune_packed_kernel,
    _k14b_tool_pose_conv_err_kernel,
    _k14c_l2_dist_kernel,
    _k14d_sc_binary_kernel,
    _k14f_cuboid_static_persist56_kernel,
)


@contextmanager
def install_lbfgs_kopt(
    config: Optional[LbfgsKoptConfig] = None,
    *,
    enable_k1: Optional[bool] = None,
    enable_k2: Optional[bool] = None,
    enable_k3a: Optional[bool] = None,
    enable_k3b: Optional[bool] = None,
    enable_k4: Optional[bool] = None,
    enable_k5a: Optional[bool] = None,
    enable_k5b: Optional[bool] = None,
    enable_k5c: Optional[bool] = None,
    enable_k7: Optional[bool] = None,
    enable_k8: Optional[bool] = None,
    enable_k9: Optional[bool] = None,
    enable_k10: Optional[bool] = None,
    enable_k11: Optional[bool] = None,
    enable_k12: Optional[bool] = None,
    enable_k13: Optional[bool] = None,
    enable_k14: Optional[bool] = None,
) -> Iterator[Dict[str, int]]:
    """Install Ascend 950PR bit-exact L-BFGS and shared hot-path kernels (K1-K13c).

    By default installs all 0.00e+00 bit-exact kernels (K4 vector-loop CHOMP is
    disabled unless `config.enable_k4=True`, `enable_k4=True`, or `KOPT_ENABLE_K4=1`).
    Returns a live dictionary tracking per-kernel activation counts during graph capture.
    """
    import torch
    from types import SimpleNamespace

    try:
        import triton
    except ImportError:  # pragma: no cover - CANN-only containers without triton
        triton = SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length() if int(n) > 1 else 1,
        )

    from ..native_cann import (
        launch_g1_cuboid_static_hoist_ac,
        launch_k4_lbfgs_chomp_ac,
        launch_k5a_bspline_pack_ctrl_ac,
        launch_k5b_cat_sum_bh_ac,
        launch_k5c_wolfe_update_best_ac,
        launch_k7_chol_ac,
        launch_k8_self_min_dist_soa_ac,
        launch_k9_shortlist_build_cand_ac,
        launch_k9_shortlist_score_ac,
        launch_k10_exact_obb_min_dist_soa_ac,
        launch_k11_required_dt_ac,
        launch_k12_ik_rank_gather_ac,
        launch_k13a_init_fit_ac,
        launch_k13b_timeopt_status_copy_ac,
        launch_k13c_val_masks_ac,
        launch_k14a_octree_prune_ac,
        launch_k14b_tool_pose_conv_err_ac,
        launch_k14c_l2_dist_ac,
        launch_k14d_sc_binary_ac,
        should_use_native_cann,
        should_use_native_cann_fallback_only,
    )

    overrides = {
        k: v
        for k, v in {
            "enable_k1": enable_k1,
            "enable_k2": enable_k2,
            "enable_k3a": enable_k3a,
            "enable_k3b": enable_k3b,
            "enable_k4": enable_k4,
            "enable_k5a": enable_k5a,
            "enable_k5b": enable_k5b,
            "enable_k5c": enable_k5c,
            "enable_k7": enable_k7,
            "enable_k8": enable_k8,
            "enable_k9": enable_k9,
            "enable_k10": enable_k10,
            "enable_k11": enable_k11,
            "enable_k12": enable_k12,
            "enable_k13": enable_k13,
            "enable_k14": enable_k14,
        }.items()
        if v is not None
    }
    cfg = LbfgsKoptConfig.from_env(**overrides) if config is None else config
    disabled = set(cfg.disabled_subkeys)
    enable_k1 = cfg.enable_k1
    enable_k2 = cfg.enable_k2
    enable_k3a = cfg.enable_k3a
    enable_k3b = cfg.enable_k3b
    enable_k4 = cfg.enable_k4
    enable_k5a = cfg.enable_k5a
    enable_k5b = cfg.enable_k5b
    enable_k5c = cfg.enable_k5c
    enable_k7 = cfg.enable_k7
    enable_k8 = cfg.enable_k8
    enable_k9 = cfg.enable_k9
    enable_k10 = cfg.enable_k10
    enable_k11 = cfg.enable_k11
    enable_k12 = cfg.enable_k12
    enable_k13 = cfg.enable_k13
    enable_k14 = cfg.enable_k14

    for _cand in (
        Path(__file__).resolve().parents[1] / "phase9",
    ):
        if _cand.is_dir():
            _s = str(_cand)
            if _s not in sys.path:
                sys.path.append(_s)

    _use_ac_micro = should_use_native_cann_fallback_only

    hits = {k: 0 for k in (
        "k1", "k2", "k3a", "k3b_en", "k4", "k5a", "k5b", "k5c", "k7",
        "k8_soa", "k8_aos", "k8_pin",
        "k9_sl", "k9_skip", "k10_obb", "k11_rdt", "k11_acc", "k11_dsc", "k11_irls", "k12_ik",
        "k13a", "k13b", "k13c",
        "k14a_oct", "k14b_tpc", "k14c_l2", "k14d_scb", "k14f_st",
    )}
    sph_soa_registry = {}
    k8_rsum_cache = {}
    skip_aos_flag = [False]

    with ExitStack() as stk:
        # -----------------------------------------------------------------
        # K1: Swept Cuboid persist56 (BN=256) for bh >= 320
        # -----------------------------------------------------------------
        if enable_k1:
            import triton_v2_cuboid as tvc
            orig_launch_swept = getattr(tvc, "_launch_swept_2d_stream_b_or_base", None)
            if orig_launch_swept is not None:
                from stream_b_cuboid_kernels import _v2_cuboid_swept_sbh_persist56_kernel

                def k1_launch_swept(
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32, dt_flat,
                    smask_i32, olayer_i32, out_c_flat, out_g_flat,
                    b, mask_rows, h, s, o, legacy_sweep, need_speed, use_mask, block_n, compute_grad,
                ):
                    bh = b * h
                    if getattr(tvc, "_USE_STREAM_B_CUBOID", False) and (not legacy_sweep) and (bh >= 320) and (s <= 64):
                        bn = 256
                        _v2_cuboid_swept_sbh_persist56_kernel[(56,)](
                            sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32, dt_flat,
                            smask_i32, olayer_i32, out_c_flat, out_g_flat,
                            b, mask_rows, H=h, S=s, O=o,
                            N_BH_BLKS=triton.cdiv(bh, bn), N_CORES=56,
                            ENABLE_SPEED=need_speed, USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1),
                            BLOCK_N=bn, COMPUTE_GRAD=compute_grad, enable_fp_fusion=True,
                        )
                        hits["k1"] += 1
                        return
                    return orig_launch_swept(
                        sph_xyz_sbh, radii, pack_buf, cnt_i32, env_i32, w_f32, eta_f32, dt_flat,
                        smask_i32, olayer_i32, out_c_flat, out_g_flat,
                        b, mask_rows, h, s, o, legacy_sweep, need_speed, use_mask, block_n, compute_grad,
                    )

                stk.enter_context(patch.object(tvc, "_launch_swept_2d_stream_b_or_base", k1_launch_swept))

        # -----------------------------------------------------------------
        # K2: Self-Collision bn=32, bp=128 for compute_grad=True & 512 < N <= 1120
        # -----------------------------------------------------------------
        if enable_k2:
            import stream_a_selfcoll as sas
            orig_launch_sc = sas.launch_self_coll_sparse_sbh

            def k2_launch_sc(
                sph_xyz_sbh, radii, padding, pa, pb, weight_1d, out_dist_1d,
                hit_ia, hit_ib, hit_g_1d, n_states, n_pairs, n_spheres, tile_s, compute_grad,
            ):
                if compute_grad and (512 < n_states <= 1120) and tile_s <= 64:
                    rsum2 = sas.get_pair_rsum2(radii, padding, pa, pb)
                    bn, bp = 32, 128
                    sas._self_coll_sparse_vec_kernel[(triton.cdiv(n_states, bn),)](
                        sph_xyz_sbh, pa, pb, rsum2, weight_1d,
                        out_dist_1d, hit_ia, hit_ib, hit_g_1d,
                        n_states, n_pairs,
                        S=n_spheres, TILE_S=tile_s, BN=bn, BP=bp,
                        COMPUTE_GRAD=True, enable_fp_fusion=True,
                    )
                    hits["k2"] += 1
                    return
                return orig_launch_sc(
                    sph_xyz_sbh, radii, padding, pa, pb, weight_1d, out_dist_1d,
                    hit_ia, hit_ib, hit_g_1d, n_states, n_pairs, n_spheres, tile_s, compute_grad,
                )

            stk.enter_context(patch.object(sas, "launch_self_coll_sparse_sbh", k2_launch_sc))

        # -----------------------------------------------------------------
        # K3a: FK chain_bn=64 for 512 <= N <= 1280 + register SoA spheres for K8
        # -----------------------------------------------------------------
        if enable_k3a or enable_k8 or enable_k9 or enable_k10:
            import triton_v2_kinematics as tkin
            orig_fk_fwd = tkin._TritonFKFunction.forward
            orig_pose_soa_to_aos = tkin._pose_soa_to_aos_kernel
            orig_pack_sph_sbh = tkin._pack_spheres_from_sbh_kernel

            class _SkipAOSProxy:
                def __init__(self, orig_k):
                    self._orig_k = orig_k
                def __getitem__(self, grid):
                    if skip_aos_flag[0]:
                        def _noop(*a, **kw):
                            hits["k9_skip"] += 1
                            return None
                        return _noop
                    return self._orig_k[grid]

            if enable_k9 or enable_k10:
                stk.enter_context(patch.object(tkin, "_pose_soa_to_aos_kernel", _SkipAOSProxy(orig_pose_soa_to_aos)))
                stk.enter_context(patch.object(tkin, "_pack_spheres_from_sbh_kernel", _SkipAOSProxy(orig_pack_sph_sbh)))

            def k3a_fk_fwd(
                ctx, q, owner, compute_jacobian, compute_spheres, compute_com,
                save_bwd, pack_box, bspline_pack,
            ):
                b, h, dof = q.shape
                n = b * h
                if enable_k3a and len(owner._chain_kernels) == 1 and (512 <= n <= 1280):
                    orig_ck = owner._chain_kernels[0]

                    class _BN64Proxy:
                        def __getitem__(self, grid):
                            def _launch(*a, **kw):
                                if kw.get("BLOCK") == 128:
                                    kw["BLOCK"] = 64
                                    hits["k3a"] += 1
                                    return orig_ck[(triton.cdiv(n, 64),)](*a, **kw)
                                return orig_ck[grid](*a, **kw)
                            return _launch

                    owner._chain_kernels = [_BN64Proxy()]
                    try:
                        out = orig_fk_fwd(
                            ctx, q, owner, compute_jacobian, compute_spheres, compute_com,
                            save_bwd, pack_box, bspline_pack,
                        )
                    finally:
                        owner._chain_kernels = [orig_ck]
                else:
                    out = orig_fk_fwd(
                        ctx, q, owner, compute_jacobian, compute_spheres, compute_com,
                        save_bwd, pack_box, bspline_pack,
                    )
                if (enable_k8 or enable_k9 or enable_k10) and compute_spheres and pack_box:
                    sph = out[2]
                    sph_xyz_sbh, radii = pack_box[-1][0], pack_box[-1][1]
                    sph_soa_registry[sph.data_ptr()] = (sph_xyz_sbh, radii, n, owner.n_spheres)
                return out

            stk.enter_context(patch.object(tkin._TritonFKFunction, "forward", staticmethod(k3a_fk_fwd)))

        # -----------------------------------------------------------------
        # K3b: Drop-in rnea_bwd_fused_kernel INSIDE native _TritonRneaFunction.backward
        # Keeps 100% of triton_v2_rnea's zero-transpose SoA chain (ZERO extra transposes/adds!)
        # Replaces rnea_bwd_p1 (7.1 us) + rnea_bwd_p2 (16.7 us) -> rnea_bwd_fused (9.1 us, 0.00e+00)!
        # -----------------------------------------------------------------
        if enable_k3b:
            import triton_v2_rnea as trn
            from triton_v2_rnea_fused import make_fused_bwd_kernel
            orig_rnea_bwd = trn._TritonRneaFunction.backward

            def k3b_rnea_bwd(ctx, grad_tau):
                owner = ctx.owner
                if getattr(owner, "_static_bwd_p1", None) is None:
                    return orig_rnea_bwd(ctx, grad_tau)
                from triton_v2_kinematics import (
                    _transpose2d_kernel,
                    _transpose_soa_to_aos_3x_kernel,
                    _transpose_soa_to_aos_kernel,
                )
                (
                    qd_in, rp, cache_va, cache_f, fbar, gtau_soa, gq_p1,
                    gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
                ) = ctx.saved_tensors
                n = ctx.n
                n_dof = owner.n_dof
                dof_k = triton.next_power_of_2(n_dof)
                br = 32 if n <= 2560 else 64
                g_tr = (triton.cdiv(n, br),)
                rp_info = ctx.rnea_pack
                if (
                    rp_info is not None
                    and grad_tau is not None
                    and rp_info["gtau_ptr"] is not None
                    and grad_tau.data_ptr() == rp_info["gtau_ptr"]
                ):
                    gtau_in = rp_info["gtau_soa"]
                else:
                    _transpose2d_kernel[g_tr](grad_tau.reshape(n, n_dof).contiguous(), gtau_soa, n, C=n_dof, BR=br, BC=dof_k)
                    gtau_in = gtau_soa

                bwd_fused = getattr(owner, "_kopt_bwd_fused", None)
                if bwd_fused is None:
                    fixed_np = owner.model.fixed_transforms.detach().cpu().numpy().reshape(owner.n_links, -1, 4)
                    offset_np = owner.joint_offset_map.detach().cpu().numpy().reshape(owner.n_links, 2)
                    bwd_fused = make_fused_bwd_kernel(
                        owner.parents, owner.kinds, owner.joints, fixed_np, offset_np, n_dof,
                    )
                    owner._kopt_bwd_fused = bwd_fused

                s_bn = 32
                s_grid = (triton.cdiv(n, s_bn),)
                bwd_fused[s_grid](
                    gtau_in, qd_in, trig_cache,
                    owner._ft_flat, owner.joint_offset_map,
                    owner.model.link_masses_com.contiguous(),
                    owner.model.link_inertias.contiguous(),
                    owner.gravity,
                    gq_soa, gqd_soa, gqdd_soa,
                    n, BLOCK_N=s_bn,
                    enable_fp_fusion=True,
                )
                hits["k3b_en"] += 1

                bp = ctx.bspline_pack
                if bp is not None and bp["cspace_ptrs"] is not None:
                    if ctx.needs_input_grad[0]:
                        bp["extra_p"].append(gq_soa)
                    if ctx.needs_input_grad[1]:
                        bp["extra_v"].append(gqd_soa)
                    if ctx.needs_input_grad[2]:
                        bp["extra_a"].append(gqdd_soa)
                    return None, None, None, None, None, None, None

                if ctx.needs_input_grad[0] and ctx.needs_input_grad[1] and ctx.needs_input_grad[2]:
                    _transpose_soa_to_aos_3x_kernel[g_tr](
                        gq_soa, gqd_soa, gqdd_soa,
                        gq.view(n, n_dof), gqd.view(n, n_dof), gqdd.view(n, n_dof),
                        n, C=n_dof, BR=br, BC=dof_k,
                    )
                else:
                    if ctx.needs_input_grad[0]:
                        _transpose_soa_to_aos_kernel[g_tr](gq_soa, gq.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                    if ctx.needs_input_grad[1]:
                        _transpose_soa_to_aos_kernel[g_tr](gqd_soa, gqd.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                    if ctx.needs_input_grad[2]:
                        _transpose_soa_to_aos_kernel[g_tr](gqdd_soa, gqdd.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
                return (
                    gq if ctx.needs_input_grad[0] else None,
                    gqd if ctx.needs_input_grad[1] else None,
                    gqdd if ctx.needs_input_grad[2] else None,
                    None, None, None, None,
                )

            stk.enter_context(patch.object(trn._TritonRneaFunction, "backward", staticmethod(k3b_rnea_bwd)))

        # -----------------------------------------------------------------
        # K4: 1-Kernel Triton CHOMP L-BFGS (replaces 5-kernel bwd+3xMatmul+fwd)
        # -----------------------------------------------------------------
        if enable_k4:
            import npu_stage3_trajopt_algorithms as s3a
            orig_install_chomp = s3a.install_chomp_metric_lbfgs

            @contextmanager
            def k4_install_chomp(
                action_horizon: int,
                dof: int,
                alpha: float = 0.65,
                w1: float = 0.3,
                w2: float = 1.0,
            ):
                import v2fast_npu_graph as gmod
                orig_fn = gmod.triton_v090_lbfgs_step
                target_d = int(action_horizon) * int(dof)
                K = int(action_horizon)
                D_j = int(dof)
                mat_cache = {}
                scratch_cache = {}
                stats = {"chomp_lbfgs_calls": 0, "fallback_calls": 0}

                @torch.no_grad()
                def _patched_lbfgs_step(
                    qn, q, grad, direction, candidates, scales, beta, step_max, epsilon,
                    scale_step, geometric, curvature_allowed, line_search_status,
                    _fallback=None,
                ):
                    grad_2d = grad.reshape_as(q)
                    history, batch = qn.s.shape[:2]
                    d = int(q.shape[1])
                    m_ls = int(scales.numel())
                    if (
                        alpha <= 0.0
                        or d != target_d
                        or d > 512
                        or K < 4 or K > 16
                        or q.device.type != "npu"
                        or q.dtype != torch.float32
                        or history < 2 or history > 64
                        or m_ls < 1 or m_ls > 16
                        or not qn.s.is_contiguous()
                        or not qn.y.is_contiguous()
                        or not qn.rho.is_contiguous()
                        or not direction.is_contiguous()
                        or not candidates.is_contiguous()
                    ):
                        stats["fallback_calls"] += 1
                        return orig_fn(
                            qn, q, grad, direction, candidates, scales, beta, step_max, epsilon,
                            scale_step, geometric, curvature_allowed, line_search_status, _fallback=_fallback,
                        )

                    stats["chomp_lbfgs_calls"] += 1
                    dev = q.device
                    mk = str(dev)
                    if mk not in mat_cache:
                        k_inv, k_sm = s3a.build_chomp_bspline_metric(K, alpha=alpha, w1=w1, w2=w2, device=dev)
                        mat_cache[mk] = (k_inv.contiguous(), k_sm.contiguous())
                    K_inv, K_smooth = mat_cache[mk]

                    sk = (mk, batch, d)
                    if sk not in scratch_cache:
                        scratch_cache[sk] = (
                            torch.empty((batch,), device=dev, dtype=torch.int8),
                            torch.empty((batch,), device=dev, dtype=torch.int32),
                            torch.empty((d,), device=dev, dtype=torch.float32),
                        )
                    curv_buf, curv_i32_buf, smax_buf = scratch_cache[sk]
                    smax_src = step_max.reshape(-1)
                    scalar_lim = (smax_src.numel() == 1)
                    if not scalar_lim:
                        smax_buf.copy_(smax_src)

                    _used_ac_k4 = False
                    if (
                        _use_ac_micro()
                        and qn.history_head.dtype == torch.int32
                        and qn.history_count.dtype == torch.int32
                        and line_search_status.dtype == torch.int32
                    ):
                        curv_i32_buf.copy_(curvature_allowed.reshape(batch).to(torch.int32))
                        _used_ac_k4 = launch_k4_lbfgs_chomp_ac(
                            q.contiguous(), grad_2d.contiguous(),
                            qn.x_0.view(batch, d), qn.grad_0.view(batch, d),
                            qn.s.view(history, batch, d), qn.y.view(history, batch, d), qn.rho.view(history, batch),
                            qn.history_head, qn.history_count,
                            curv_i32_buf, line_search_status.reshape(batch).contiguous(),
                            K_inv, K_smooth,
                            direction.view(batch, d),
                            scales.reshape(m_ls).contiguous(), beta.reshape(batch).contiguous(),
                            smax_src.contiguous() if scalar_lim else smax_buf,
                            candidates.view(batch, m_ls, d),
                            float(epsilon),
                            k_knots=K, j_dof=D_j,
                            scale_step=bool(scale_step), geometric=bool(geometric),
                            scalar_limit=scalar_lim,
                        )
                    if not _used_ac_k4:
                        curv_buf.copy_(curvature_allowed.reshape(batch).to(torch.int8))
                        block_d = triton.next_power_of_2(max(d, 16))
                        tile_m = triton.next_power_of_2(max(history, 16))
                        _lbfgs_chomp_1kern_kernel[(batch,)](
                            q.contiguous(), grad_2d.contiguous(),
                            qn.x_0.view(batch, d), qn.grad_0.view(batch, d),
                            qn.s.view(history, batch, d), qn.y.view(history, batch, d), qn.rho.view(history, batch),
                            qn.history_head, qn.history_count,
                            curv_buf, line_search_status.reshape(batch).contiguous(),
                            K_inv, K_smooth,
                            direction.view(batch, d),
                            scales.reshape(m_ls).contiguous(), beta.reshape(batch).contiguous(),
                            smax_src.contiguous() if scalar_lim else smax_buf,
                            candidates.view(batch, m_ls, d),
                            float(epsilon),
                            batch, M=history, TILE_M=tile_m, K=K, J=D_j, D=d, BLOCK_D=block_d,
                            M_LS=m_ls, SCALE_STEP=bool(scale_step), GEOMETRIC=bool(geometric),
                            SCALAR_LIMIT=scalar_lim, enable_fp_fusion=True,
                        )
                    hits["k4"] += 1
                    return direction

                gmod.triton_v090_lbfgs_step = _patched_lbfgs_step
                try:
                    yield stats
                finally:
                    gmod.triton_v090_lbfgs_step = orig_fn

            stk.enter_context(patch.object(s3a, "install_chomp_metric_lbfgs", k4_install_chomp))
            for _m in list(sys.modules.values()):
                if _m is not None and getattr(_m, "install_chomp_metric_lbfgs", None) is orig_install_chomp:
                    stk.enter_context(patch.object(_m, "install_chomp_metric_lbfgs", k4_install_chomp))

        # -----------------------------------------------------------------
        # K5a: Vectorized 2D B-spline pack_ctrl
        # -----------------------------------------------------------------
        if enable_k5a:
            import triton_v2fast_bspline as tbs
            orig_pack_kern = tbs._bspline_pack_ctrl_kernel

            class _PackCtrlVecProxy:
                def __getitem__(self, grid):
                    def _launch(*args, **kwargs):
                        k = kwargs.get("K", 0)
                        sup = kwargs.get("SUP", 0)
                        intervals = kwargs.get("INTERVALS", 0)
                        if (
                            len(args) >= 18
                            and 1 <= sup <= 8
                            and 1 <= k <= 64
                            and intervals >= 1
                            and getattr(args[0], "device", None) is not None
                            and args[0].device.type == "npu"
                            and args[0].ndim == 3
                            and should_use_native_cann()
                            and launch_k5a_bspline_pack_ctrl_ac(*args[:18], intervals=int(intervals))
                        ):
                            hits["k5a"] += 1
                            hits["k5a_ac"] = hits.get("k5a_ac", 0) + 1
                            return None
                        if sup in (2, 4, 8) and 1 <= k <= 64:
                            tile_k = triton.next_power_of_2(max(k, 4))
                            hits["k5a"] += 1
                            return _bspline_pack_ctrl_vec_kernel[grid](
                                *args, TILE_K=tile_k, enable_fp_fusion=True, **kwargs
                            )
                        return orig_pack_kern[grid](*args, **kwargs)
                    return _launch

            stk.enter_context(patch.object(tbs, "_bspline_pack_ctrl_kernel", _PackCtrlVecProxy()))

        # -----------------------------------------------------------------
        # K5b: Autograd-safe fused cat_sum (fires in L-BFGS even when grad=True!)
        # -----------------------------------------------------------------
        if enable_k5b:
            from curobo._src.rollout import metrics as metrics_mod
            from curobo._src.util import tensor_util as tu_mod
            import v2_host_accel as v2ha

            class _FusedCatSumBHAutograd(torch.autograd.Function):
                @staticmethod
                def forward(ctx, *tensors):
                    nt = len(tensors)
                    b = int(tensors[0].shape[0])
                    ns = [int(t.shape[1]) * int(t.shape[2]) for t in tensors]
                    max_ni = max(ns)
                    ptrs = [tensors[i] if i < nt else tensors[0] for i in range(6)]
                    n_pad = [ns[i] if i < nt else 1 for i in range(6)]
                    out = torch.empty((b,), device=tensors[0].device, dtype=torch.float32)
                    if not (_use_ac_micro() and launch_k5b_cat_sum_bh_ac(list(tensors), out)):
                        tn = triton.next_power_of_2(max(max_ni, 16))
                        v2ha._fused_cat_sum_bh_kernel[(b,)](
                            ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5],
                            out,
                            n0=n_pad[0], n1=n_pad[1], n2=n_pad[2],
                            n3=n_pad[3], n4=n_pad[4], n5=n_pad[5],
                            TN=tn, NT=nt,
                            enable_fp_fusion=True,
                        )
                    ctx.shapes = tuple(t.shape for t in tensors)
                    ctx.b = b
                    return out

                @staticmethod
                def backward(ctx, grad_out):
                    # Zero NPU kernels: expand is a pure metadata view!
                    g = grad_out.reshape(ctx.b, 1, 1)
                    return tuple(g.expand(sh) for sh in ctx.shapes)

            orig_install_w3a = v2ha.install_wave3a_host_accel

            @contextmanager
            def k5b_install_w3a(*args, **kwargs):
                with orig_install_w3a(*args, **kwargs) as res:
                    cur_cs = tu_mod.cat_sum

                    def k5b_cat_sum(tensor_list, sum_dim=(0,)):
                        nt = len(tensor_list)
                        if (
                            sum_dim == (1, 2)
                            and 2 <= nt <= 6
                            and tensor_list[0].device.type == "npu"
                            and tensor_list[0].dtype == torch.float32
                            and tensor_list[0].ndim == 3
                            and 1 <= int(tensor_list[0].shape[0]) <= 256
                        ):
                            b = int(tensor_list[0].shape[0])
                            ok = True
                            for t in tensor_list:
                                if t.ndim != 3 or t.shape[0] != b or t.dtype != torch.float32 or not t.is_contiguous():
                                    ok = False; break
                                if int(t.shape[1]) * int(t.shape[2]) > 1024:
                                    ok = False; break
                            if ok:
                                hits["k5b"] += 1
                                if torch.is_grad_enabled() and any(t.requires_grad for t in tensor_list):
                                    return _FusedCatSumBHAutograd.apply(*tensor_list)
                                return cur_cs(tensor_list, sum_dim=sum_dim)
                        return cur_cs(tensor_list, sum_dim=sum_dim)

                    with ExitStack() as es3:
                        es3.enter_context(patch.object(tu_mod, "cat_sum", k5b_cat_sum))
                        if hasattr(metrics_mod, "cat_sum"):
                            es3.enter_context(patch.object(metrics_mod, "cat_sum", k5b_cat_sum))
                        yield res

            stk.enter_context(patch.object(v2ha, "install_wave3a_host_accel", k5b_install_w3a))
            for _m in list(sys.modules.values()):
                if _m is not None and getattr(_m, "install_wave3a_host_accel", None) is orig_install_w3a:
                    stk.enter_context(patch.object(_m, "install_wave3a_host_accel", k5b_install_w3a))

        # -----------------------------------------------------------------
        # K7: 0.00e+00 Bit-Exact Triton Gather Small Cholesky (default) or Ascend C vec
        # -----------------------------------------------------------------
        if enable_k7:
            import triton_v2fast_fitter as tvf
            orig_chol_kern = tvf._triton_small_cholesky_solve_kernel

            class _K7CholProxy:
                def __getitem__(self, grid):
                    def _launch(normal, rhs, out, F=16, TILE_F=16, **kwargs):
                        if normal.device.type == "npu" and normal.dtype == torch.float32:
                            if F <= 64 and should_use_native_cann() and launch_k7_chol_ac(normal, rhs, out):
                                hits["k7"] += 1
                                return
                            if F <= 32:
                                _k7_triton_gather_chol_kernel[grid](
                                    normal, rhs, out, F=F, TILE_F=TILE_F, enable_fp_fusion=True,
                                )
                                hits["k7"] += 1
                                return
                        return orig_chol_kern[grid](normal, rhs, out, F=F, TILE_F=TILE_F, **kwargs)
                    return _launch

            stk.enter_context(patch.object(tvf, "_triton_small_cholesky_solve_kernel", _K7CholProxy()))

        # -----------------------------------------------------------------
        # K8: UB-Gather Exact Self-Collision Min Dist (SoA direct 5.06x / AoS 2.69x)
        # -----------------------------------------------------------------
        if enable_k8:
            import npu_lipschitz_certifier as nlc
            orig_self_kern = nlc._triton_exact_self_min_dist_kernel

            class _K8ExactSelfProxy:
                def __getitem__(self, grid):
                    def _launch(sph, pa, pb, pad, out, B_TOT, S_TOT=61, P_TOT=694, BLOCK_P=256, **kwargs):
                        if S_TOT <= 1024 and B_TOT >= 16 and sph.device.type == "npu":
                            tile_s = triton.next_power_of_2(max(S_TOT, 16))
                            bn = 8 if S_TOT <= 64 else 2
                            bp = 256
                            reg = sph_soa_registry.get(sph.data_ptr())
                            if reg is not None and reg[2] == B_TOT and reg[3] == S_TOT:
                                sph_xyz_sbh, radii = reg[0], reg[1]
                                ck = (pa.data_ptr(), pb.data_ptr(), pad.data_ptr(), radii.data_ptr(), P_TOT)
                                cached = k8_rsum_cache.get(ck)
                                if cached is None:
                                    ra = radii[pa.long()]
                                    rb = radii[pb.long()]
                                    rsum = (ra + rb + pad).contiguous()
                                    vp = ((ra > 0.0) & (rb > 0.0)).to(torch.uint8).contiguous()
                                    cached = (rsum, vp)
                                    k8_rsum_cache[ck] = cached
                                rsum, vp = cached
                                if _use_ac_micro() and launch_k8_self_min_dist_soa_ac(
                                    sph_xyz_sbh, pa, pb, rsum, vp, out
                                ):
                                    hits["k8_soa"] += 1
                                    return
                                nb_k8 = triton.cdiv(B_TOT, bn)
                                if P_TOT >= 8192 and nb_k8 <= 32:
                                    p_splits = min(8, max(2, 56 // max(1, nb_k8)))
                                    p_chunk = ((triton.cdiv(P_TOT, p_splits) + bp - 1) // bp) * bp
                                    p_iters = p_chunk // bp
                                    part_buf = torch.empty((p_splits, B_TOT), device=sph_xyz_sbh.device, dtype=torch.float32)
                                    _exact_self_min_dist_soa_ub_2d_kernel[(nb_k8, p_splits)](
                                        sph_xyz_sbh, pa, pb, rsum, vp, part_buf,
                                        B_TOT, S_TOT=S_TOT, TILE_S=tile_s, P_TOT=P_TOT,
                                        P_CHUNK=p_chunk, P_ITERS=p_iters, BN=bn, BP=bp, enable_fp_fusion=True,
                                    )
                                    torch.amin(part_buf, dim=0, out=out)
                                else:
                                    _exact_self_min_dist_soa_ub_kernel[(nb_k8,)](
                                        sph_xyz_sbh, pa, pb, rsum, vp, out,
                                        B_TOT, S_TOT=S_TOT, TILE_S=tile_s, P_TOT=P_TOT,
                                        BN=bn, BP=bp, enable_fp_fusion=True,
                                    )
                                hits["k8_soa"] += 1
                                return
                            _exact_self_min_dist_ub_gather_kernel[(triton.cdiv(B_TOT, bn),)](
                                sph, pa, pb, pad, out,
                                B_TOT, S_TOT=S_TOT, TILE_S=tile_s, P_TOT=P_TOT,
                                BN=bn, BP=bp, enable_fp_fusion=True,
                            )
                            hits["k8_aos"] += 1
                            return
                        return orig_self_kern[grid](
                            sph, pa, pb, pad, out, B_TOT,
                            S_TOT=S_TOT, P_TOT=P_TOT, BLOCK_P=BLOCK_P, **kwargs,
                        )
                    return _launch

            stk.enter_context(patch.object(nlc, "_triton_exact_self_min_dist_kernel", _K8ExactSelfProxy()))
            try:
                import wave as _wave_mod
            except ImportError:
                _wave_mod = None
            if _wave_mod is not None and hasattr(_wave_mod, "_triton_exact_self_min_dist_kernel"):
                _orig_wave_self = _wave_mod._triton_exact_self_min_dist_kernel

                class _K8WaveSelfProxy(_K8ExactSelfProxy):
                    def __getitem__(self, grid):
                        inner_launch = super().__getitem__(grid)
                        def _wlaunch(sph, pa, pb, pad, out, B_TOT, S_TOT=61, P_TOT=694, BLOCK_P=256, **kwargs):
                            if S_TOT <= 1024 and B_TOT >= 16 and sph.device.type == "npu":
                                return inner_launch(sph, pa, pb, pad, out, B_TOT, S_TOT=S_TOT, P_TOT=P_TOT, BLOCK_P=BLOCK_P, **kwargs)
                            return _orig_wave_self[grid](sph, pa, pb, pad, out, B_TOT, S_TOT=S_TOT, P_TOT=P_TOT, BLOCK_P=BLOCK_P, **kwargs)
                        return _wlaunch

                stk.enter_context(patch.object(_wave_mod, "_triton_exact_self_min_dist_kernel", _K8WaveSelfProxy()))

            # Also eliminate eager BroadcastTo + unpinned staging in Lipschitz eval_clearances_batch
            import numpy as _np

            def fast_eval_clearances_batch(self, q_np):
                M = int(q_np.shape[0])
                out = _np.empty((M, 2), dtype=_np.float32)
                pin = getattr(self, "_k8_q_pin", None)
                if pin is None or pin.shape[0] != self.B or pin.shape[2] != self.dof:
                    pin = torch.empty((self.B, 1, self.dof), dtype=torch.float32, pin_memory=True)
                    self._k8_q_pin = pin
                    self._k8_q_pin_np = pin.numpy()
                pin_np = self._k8_q_pin_np
                waves = 0
                with torch.no_grad():
                    for off in range(0, M, self.B):
                        chunk = q_np[off : off + self.B]
                        n_c = int(chunk.shape[0])
                        pin_np[:n_c, 0, :] = chunk
                        if n_c < self.B:
                            pin_np[n_c:, 0, :] = chunk[n_c - 1]
                        self._q_in.copy_(pin, non_blocking=True)
                        self._graph.replay()
                        out[off : off + n_c] = self._out_ws[:n_c].cpu().numpy()
                        waves += 1
                hits["k8_pin"] += waves
                return out, waves

            stk.enter_context(patch.object(nlc.NPUBatchedLipschitzCertifier, "eval_clearances_batch", fast_eval_clearances_batch))
            if _wave_mod is not None and hasattr(_wave_mod, "NPUBatchedLipschitzCertifier"):
                stk.enter_context(patch.object(_wave_mod.NPUBatchedLipschitzCertifier, "eval_clearances_batch", fast_eval_clearances_batch))

        # -----------------------------------------------------------------
        # K9: Homotopy Shortlist Fusion (Build+PathLen, Dual-Eta Cuboid, Score, SkipPack)
        # -----------------------------------------------------------------
        if enable_k9:
            import npu_cubeplan as ncp
            orig_sl_gb = ncp.CubePlanHomotopyShortlist._graph_body

            def k9_sl_graph_body(self):
                # Fast path: single-env cuboid-only non-mesh shortlist with dual sc_cost + sc_gate
                can_dual = (
                    self.sc_cost is not None
                    and self.sc_gate is not None
                    and (not self._use_per_sphere_gate)
                    and (not self.sc_cost.config.use_sweep)
                    and (not self.sc_cost.config.convert_to_binary)
                    and bool(self.sc_cost.config.sum_distance)
                    and bool(self.sc_gate.config.sum_distance)
                    and self.H <= 64 and self.dof <= 16 and self.B <= 128
                )
                cuboids = None
                if can_dual:
                    scc = getattr(self.sc_cost.config, "scene_collision_checker", None)
                    scene = getattr(scc, "data", scc)
                    cuboids = getattr(scene, "cuboids", None)
                    if (
                        cuboids is None or cuboids.max_n == 0 or cuboids.num_envs != 1
                        or any(d is not cuboids for d in scene.get_valid_data())
                        or not getattr(cuboids, "_triton_pack_eager", False)
                        or getattr(cuboids, "_triton_pack_buf", None) is None
                    ):
                        can_dual = False
                if not can_dual:
                    return orig_sl_gb(self)

                dev = self.device
                B, H, D = self.B, self.H, self.dof
                bh = B * H
                # Allocate cached scratch buffers on self (NPUGraph-safe static addresses)
                plen = getattr(self, "_k9_plen", None)
                if plen is None:
                    self._k9_plen = torch.empty((B,), device=dev, dtype=torch.float32)
                    self._k9_env = torch.zeros((B,), device=dev, dtype=torch.int32)
                    self._k9_smg = torch.empty((3, B), device=dev, dtype=torch.float32)
                    self._k9_qmin_1d = self.q_min.reshape(D).contiguous()
                    self._k9_qmax_1d = self.q_max.reshape(D).contiguous()
                    self._k9_qret_1d = self.q_retract.reshape(D).contiguous()
                    self._k9_sin1_1d = self.sin1.reshape(H).contiguous()
                    self._k9_sin2_1d = self.sin2.reshape(H).contiguous()
                    self._k9_rbell_1d = self.retract_bell.reshape(H).contiguous()
                    self._k9_w1_2d = self.w1.reshape(B, D).contiguous()
                    self._k9_w2_2d = self.w2.reshape(B, D).contiguous()
                    self._k9_ra_1d = self.r_alpha.reshape(B).contiguous()
                    self._k9_gidx_i32 = self._goal_idx.to(torch.int32).contiguous()
                    plen = self._k9_plen

                tile_h = triton.next_power_of_2(max(H, 16))
                tile_d = triton.next_power_of_2(max(D, 8))
                if should_use_native_cann() and launch_k9_shortlist_build_cand_ac(
                    self._in_q_start.reshape(D),
                    self._in_ik_goals.reshape(-1, D),
                    self._k9_gidx_i32,
                    self.T_sched,
                    self._k9_ra_1d,
                    self._k9_rbell_1d,
                    self._k9_qret_1d,
                    self._k9_sin1_1d,
                    self._k9_w1_2d,
                    self._k9_sin2_1d,
                    self._k9_w2_2d,
                    self._k9_qmin_1d,
                    self._k9_qmax_1d,
                    self._q_cand,
                    plen,
                ):
                    hits["k9_build_ac"] = hits.get("k9_build_ac", 0) + 1
                else:
                    _k9_shortlist_build_cand_kernel[(B,)](
                        self._in_q_start.reshape(D),
                        self._in_ik_goals.reshape(-1, D),
                        self._goal_idx,
                        self.T_sched,
                        self._k9_ra_1d,
                        self._k9_rbell_1d,
                        self._k9_qret_1d,
                        self._k9_sin1_1d,
                        self._k9_w1_2d,
                        self._k9_sin2_1d,
                        self._k9_w2_2d,
                        self._k9_qmin_1d,
                        self._k9_qmax_1d,
                        self._q_cand,
                        plen,
                        H=H, D=D, TILE_H=tile_h, TILE_D=tile_d,
                        enable_fp_fusion=True,
                    )

                skip_aos_flag[0] = True
                try:
                    ks = self.rm.compute_kinematics(self._js_cand)
                finally:
                    skip_aos_flag[0] = False

                reg = sph_soa_registry.get(ks.robot_spheres.data_ptr())
                if reg is None:
                    return orig_sl_gb(self)
                sph_xyz_sbh, radii, _, n_sph = reg

                c1_sbh = getattr(self, "_k9_c1_sbh", None)
                if c1_sbh is None or c1_sbh.shape != (n_sph, bh):
                    self._k9_c1_sbh = torch.empty((n_sph, bh), device=dev, dtype=torch.float32)
                    self._k9_c2_sbh = torch.empty((n_sph, bh), device=dev, dtype=torch.float32)
                    self._k9_sc = torch.empty((B, H), device=dev, dtype=torch.float32)
                    self._k9_scg = torch.empty((B, H), device=dev, dtype=torch.float32)
                    c1_sbh = self._k9_c1_sbh
                c2_sbh = self._k9_c2_sbh

                pack_buf = cuboids._triton_pack_buf
                cnt_i32 = cuboids.count.view(-1)[:1]
                w1_t = self.sc_cost._weight.reshape(-1)[:1]
                eta1_t = self.sc_cost.config.activation_distance.reshape(-1)[:1]
                w2_t = self.sc_gate._weight.reshape(-1)[:1]
                eta2_t = self.sc_gate.config.activation_distance.reshape(-1)[:1]

                mask = getattr(ks, "robot_spheres_collision_mask", getattr(ks, "sphere_mask", None))
                has_layers = hasattr(cuboids, "obstacle_layers") and (cuboids.obstacle_layers is not None)
                use_mask = (mask is not None) and has_layers
                if use_mask:
                    smask_i32 = mask.view(torch.int32).contiguous()
                    if smask_i32.ndim == 1:
                        smask_i32 = smask_i32.unsqueeze(0)
                    olayer_i32 = cuboids.obstacle_layers.view(torch.int32)[0].contiguous()
                    mask_rows = int(smask_i32.shape[0])
                else:
                    smask_i32 = cnt_i32
                    olayer_i32 = cnt_i32
                    mask_rows = 1

                bn_c = 512 if bh >= 512 else (256 if bh >= 256 else 128)
                _k9_cuboid_static_dual_eta_sbh_kernel[(n_sph, triton.cdiv(bh, bn_c))](
                    sph_xyz_sbh, radii, pack_buf, cnt_i32, self._k9_env,
                    w1_t, eta1_t, w2_t, eta2_t,
                    smask_i32, olayer_i32,
                    c1_sbh.view(-1), c2_sbh.view(-1),
                    B, mask_rows,
                    H=H, S=n_sph, O=int(cuboids.max_n),
                    USE_MASK=use_mask, MASK_SCALAR=(mask_rows == 1),
                    BLOCK_N=bn_c, enable_fp_fusion=True,
                )
                sum_bn = 128 if bh >= 256 else 64
                _k9_sum2_sbh_dim0_kernel[(triton.cdiv(bh, sum_bn),)](
                    c1_sbh, c2_sbh, self._k9_sc.view(bh), self._k9_scg.view(bh),
                    bh, S=n_sph, TILE_S=triton.next_power_of_2(max(n_sph, 16)), BN=sum_bn,
                )

                has_sf = self.sf_cost is not None
                if has_sf:
                    sf = self.sf_cost.forward(ks.robot_spheres).reshape(B, H).contiguous()
                else:
                    sf = self._k9_sc

                if _use_ac_micro() and launch_k9_shortlist_score_ac(
                    self._k9_sc, self._k9_scg, sf, plen, self._k9_smg, has_sf=has_sf
                ):
                    hits["k9_score_ac"] = hits.get("k9_score_ac", 0) + 1
                else:
                    _k9_shortlist_score_kernel[(1,)](
                        self._k9_sc, self._k9_scg, sf, plen, self._k9_smg,
                        B=B, H=H,
                        TILE_B=triton.next_power_of_2(max(B, 16)),
                        TILE_H=tile_h,
                        HAS_SF=has_sf,
                        enable_fp_fusion=True,
                    )
                hits["k9_sl"] += 1
                return self._k9_smg

            stk.enter_context(patch.object(ncp.CubePlanHomotopyShortlist, "_graph_body", k9_sl_graph_body))

        # -----------------------------------------------------------------
        # K10: Lipschitz Certifier SoA Exact OBB + Skip Sphere/Pose Pack
        # -----------------------------------------------------------------
        if enable_k10:
            import npu_lipschitz_certifier as nlc
            orig_lc_gb = nlc.NPUBatchedLipschitzCertifier._graph_body

            def k10_lc_graph_body(self):
                if (
                    self.use_exact_obb
                    and self.require_exact_evaluators
                    and self.pair_a is not None
                    and self.n_spheres <= 1024
                    and self.B >= 16
                    and getattr(self.cuboids, "_triton_pack_eager", False)
                    and getattr(self.cuboids, "_triton_pack_buf", None) is not None
                ):
                    skip_aos_flag[0] = True
                    try:
                        ks = self.rm.compute_kinematics(self._js_in)
                    finally:
                        skip_aos_flag[0] = False
                    reg = sph_soa_registry.get(ks.robot_spheres.data_ptr())
                    if reg is not None and reg[2] == self.B and reg[3] == self.n_spheres:
                        sph_xyz_sbh, radii = reg[0], reg[1]
                        obb_sb = getattr(self, "_k10_obb_sb", None)
                        if obb_sb is None or obb_sb.shape != (self.n_spheres, self.B):
                            self._k10_obb_sb = torch.empty((self.n_spheres, self.B), device=self.device, dtype=torch.float32)
                            self._k10_w_clr = torch.empty((self.B,), device=self.device, dtype=torch.float32)
                            obb_sb = self._k10_obb_sb
                        if (
                            int(getattr(self.cuboids, "num_envs", 1)) == 1
                            and should_use_native_cann()
                            and launch_k10_exact_obb_min_dist_soa_ac(
                                sph_xyz_sbh, radii, self.cuboids._triton_pack_buf, self.cuboids.count, self._k10_w_clr,
                                obb_sb=obb_sb,
                            )
                        ):
                            hits["k10_obb_ac"] = hits.get("k10_obb_ac", 0) + 1
                        else:
                            bn_o = 256 if self.B >= 256 else (128 if self.B >= 128 else 64)
                            _k10_exact_obb_min_dist_soa_2d_kernel[(self.n_spheres, triton.cdiv(self.B, bn_o))](
                                sph_xyz_sbh, radii, self.cuboids._triton_pack_buf, self.cuboids.count,
                                obb_sb, self.B,
                                S_TOT=self.n_spheres, O_MAX=int(self.cuboids.max_n), BN=bn_o,
                                enable_fp_fusion=True,
                            )
                            sum_bn = 128 if self.n_spheres <= 64 else (32 if self.n_spheres <= 512 else 16)
                            _k10_min_sb_dim0_kernel[(triton.cdiv(self.B, sum_bn),)](
                                obb_sb, self._k10_w_clr, self.B,
                                S=self.n_spheres, TILE_S=triton.next_power_of_2(max(self.n_spheres, 16)), BN=sum_bn,
                            )
                        # Exact self-collision directly from SoA sph_xyz_sbh
                        ck = (self.pair_a.data_ptr(), self.pair_b.data_ptr(), self.pair_pad_sum.data_ptr(), radii.data_ptr(), self.n_pairs)
                        cached = k8_rsum_cache.get(ck)
                        if cached is None:
                            ra = radii[self.pair_a.long()]
                            rb = radii[self.pair_b.long()]
                            rsum = (ra + rb + self.pair_pad_sum).contiguous()
                            vp = ((ra > 0.0) & (rb > 0.0)).to(torch.uint8).contiguous()
                            cached = (rsum, vp)
                            k8_rsum_cache[ck] = cached
                        rsum, vp = cached
                        import ctypes as _ct, os as _os_k8
                        _use_k8_aabb = (_os_k8.environ.get("G1_K8_AABB", "1") == "1") and (self.n_pairs >= 8192) and (self.B >= 16) and (self.n_spheres < 1024)
                        _k8_ac_lib = None
                        if _use_k8_aabb:
                            try:
                                from h4_collision_soa import _get_bmask_compact_lib as _get_bm_lib
                                _k8_ac_lib = _get_bm_lib()
                            except Exception:
                                _k8_ac_lib = None
                        if _k8_ac_lib is not None:
                            _ap_key = ("aabb", ck)
                            _ap = k8_rsum_cache.get(_ap_key)
                            if _ap is None:
                                import numpy as _np_k8, triton_v2_cuboid as _tvc_k8
                                _pairs2 = torch.stack([self.pair_a, self.pair_b], dim=1).contiguous()
                                _pl = _tvc_k8._get_self_aabb_plan(_pairs2, self.n_spheres)
                                _G, _GT = int(_pl[9]), int(_pl[11])
                                _ids_np = _tvc_k8._get_self_sent_pad(_pairs2, self.n_spheres, _pl).cpu().numpy().reshape(-1).astype(_np_k8.int32)
                                _pa_np = self.pair_a.cpu().numpy().astype(_np_k8.int64)
                                _pb_np = self.pair_b.cpu().numpy().astype(_np_k8.int64)
                                _rs_np = rsum.cpu().numpy().astype(_np_k8.float32)
                                _vp_np = vp.cpu().numpy().astype(_np_k8.bool_)
                                _s2gs = {}
                                _vs = _np_k8.zeros(_GT * 16, dtype=_np_k8.uint8)
                                for _idx in range(_G * 16):
                                    _sv = int(_ids_np[_idx])
                                    if 0 <= _sv < self.n_spheres and _sv not in _s2gs:
                                        _s2gs[_sv] = (_idx // 16, _idx % 16)
                                        _vs[_idx] = 1
                                _gpm = {}
                                _used = set()
                                for _k in range(len(_pa_np)):
                                    if not _vp_np[_k]:
                                        continue
                                    _sa, _sb = int(_pa_np[_k]), int(_pb_np[_k])
                                    _used.add(_sa); _used.add(_sb)
                                    _ga, _la = _s2gs[_sa]; _gb, _lb = _s2gs[_sb]
                                    if _ga > _gb:
                                        _ga, _gb, _la, _lb = _gb, _ga, _lb, _la
                                    _mat = _gpm.get((_ga, _gb))
                                    if _mat is None:
                                        _mat = _np_k8.full((16, 16), -1.0e9, dtype=_np_k8.float32)
                                        _gpm[(_ga, _gb)] = _mat
                                    if _rs_np[_k] > _mat[_la, _lb]:
                                        _mat[_la, _lb] = _rs_np[_k]
                                for _idx in range(_G * 16):
                                    if _vs[_idx] and int(_ids_np[_idx]) not in _used:
                                        _vs[_idx] = 0
                                _keys = sorted(_gpm.keys())
                                _P = len(_keys)
                                if _G <= 64 and 128 <= _P <= 2048:
                                    _gga = _np_k8.array([x[0] for x in _keys], dtype=_np_k8.int32)
                                    _ggb = _np_k8.array([x[1] for x in _keys], dtype=_np_k8.int32)
                                    _gmeta = _np_k8.array([gi * 4096 + x[0] * 64 + x[1] for gi, x in enumerate(_keys)], dtype=_np_k8.int32)
                                    _grs = _np_k8.stack([_gpm[x].reshape(256) for x in _keys], axis=0)
                                    _gmrs = _grs.max(axis=1).astype(_np_k8.float32)
                                    _nw = (_P + 31) // 32
                                    _nw_al = ((_nw + 7) // 8) * 8
                                    _pm = (_P // 512) * 512
                                    _rem = _P - _pm
                                    _tb = triton.next_power_of_2(max(_rem, 32)) if _rem > 0 else 0
                                    _ap = dict(
                                        G=_G, GT=_GT, G16=_G * 16, G16_T=_GT * 16, P=_P,
                                        NW=_nw, NW_AL=_nw_al, P_MAIN=_pm, TAIL_BLK=_tb,
                                        K_MAX=(256 if _P <= 600 else 512),
                                        ids=torch.tensor(_ids_np, device=self.device, dtype=torch.int32),
                                        valid_s=torch.tensor(_vs, device=self.device, dtype=torch.uint8),
                                        gp_ga=torch.tensor(_gga, device=self.device, dtype=torch.int32),
                                        gp_gb=torch.tensor(_ggb, device=self.device, dtype=torch.int32),
                                        gp_meta=torch.tensor(_gmeta, device=self.device, dtype=torch.int32),
                                        gp_max_rsum=torch.tensor(_gmrs, device=self.device, dtype=torch.float32),
                                        gp_rsum=torch.tensor(_grs, device=self.device, dtype=torch.float32).contiguous(),
                                    )
                                else:
                                    _ap = False
                                k8_rsum_cache[_ap_key] = _ap
                            if _ap:
                                _b_al = ((self.B + 7) // 8) * 8
                                _bufs = getattr(self, "_k8_aabb_bufs", None)
                                if _bufs is None or _bufs[0].shape != (self.B, 3, _ap["G16"]) or _bufs[3].shape != (_b_al, _ap["K_MAX"]):
                                    _bufs = (
                                        torch.empty((self.B, 3, _ap["G16"]), device=self.device, dtype=torch.float32),
                                        torch.empty((_b_al, _ap["NW_AL"]), device=self.device, dtype=torch.int32),
                                        torch.empty((_b_al,), device=self.device, dtype=torch.int32),
                                        torch.empty((_b_al, _ap["K_MAX"]), device=self.device, dtype=torch.int32),
                                        torch.empty((self.B,), device=self.device, dtype=torch.float32),
                                    )
                                    self._k8_aabb_bufs = _bufs
                                _pk, _bm, _hc, _am, _ub = _bufs
                                _s_tile = triton.next_power_of_2(max(self.n_spheres, 16))
                                _k8_aabb_seed_bmask_kernel[(triton.cdiv(self.B, 4),)](
                                    sph_xyz_sbh, _ap["ids"], _ap["valid_s"],
                                    _ap["gp_meta"], _ap["gp_max_rsum"], _ap["gp_rsum"],
                                    _pk, _bm, _hc, _ub, self.B,
                                    S_TOT=self.n_spheres, TILE_S=_s_tile, G_TILE=_ap["GT"],
                                    G16=_ap["G16"], G16_T=_ap["G16_T"],
                                    P=_ap["P"], P_MAIN=_ap["P_MAIN"], TAIL_BLK=_ap["TAIL_BLK"],
                                    NW=_ap["NW"], NW_AL=_ap["NW_AL"],
                                    BN=4, BLOCK=512, SEQ_AXIS=(_s_tile >= 1024),
                                    enable_fp_fusion=True,
                                )
                                _cs = torch.npu.current_stream(self.device)
                                _k8_ac_lib.call_bmask_compact_ac(
                                    min((self.B + 7) // 8, 56), _ct.c_void_p(_cs.npu_stream),
                                    _bm.data_ptr(), _hc.data_ptr(), _ap["gp_meta"].data_ptr(), _am.data_ptr(),
                                    self.B, _ap["NW"], _ap["NW_AL"], _ap["P"], _ap["K_MAX"],
                                )
                                _k8_aabb_narrow_kernel[(min(self.B, 224),)](
                                    _pk, _am, _hc, _bm, _ub,
                                    _ap["gp_ga"], _ap["gp_gb"], _ap["gp_rsum"], self._self_dist_buf, self.B,
                                    G16=_ap["G16"], G16_T=_ap["G16_T"], N_GP=_ap["P"], NW_AL=_ap["NW_AL"],
                                    K_MAX=_ap["K_MAX"], K_CHUNK=16, enable_fp_fusion=True,
                                )
                                hits["k10_obb"] += 1
                                hits["k8_soa"] += 1
                                return torch.stack((self._k10_w_clr, self._self_dist_buf), dim=-1)
                        k8_bn = 8 if self.n_spheres <= 64 else 2
                        nb_k8 = triton.cdiv(self.B, k8_bn)
                        if self.n_pairs >= 8192 and nb_k8 <= 32:
                            p_splits = min(8, max(2, 56 // max(1, nb_k8)))
                            p_chunk = ((triton.cdiv(self.n_pairs, p_splits) + 255) // 256) * 256
                            p_iters = p_chunk // 256
                            pbuf = getattr(self, "_k8_part_buf", None)
                            if pbuf is None or pbuf.shape != (p_splits, self.B):
                                self._k8_part_buf = torch.empty((p_splits, self.B), device=self.device, dtype=torch.float32)
                                pbuf = self._k8_part_buf
                            _exact_self_min_dist_soa_ub_2d_kernel[(nb_k8, p_splits)](
                                sph_xyz_sbh, self.pair_a, self.pair_b, rsum, vp, pbuf,
                                self.B, S_TOT=self.n_spheres, TILE_S=triton.next_power_of_2(max(self.n_spheres, 16)),
                                P_TOT=self.n_pairs, P_CHUNK=p_chunk, P_ITERS=p_iters,
                                BN=k8_bn, BP=256, enable_fp_fusion=True,
                            )
                            torch.amin(pbuf, dim=0, out=self._self_dist_buf)
                        else:
                            _exact_self_min_dist_soa_ub_kernel[(nb_k8,)](
                                sph_xyz_sbh, self.pair_a, self.pair_b, rsum, vp, self._self_dist_buf,
                                self.B, S_TOT=self.n_spheres, TILE_S=triton.next_power_of_2(max(self.n_spheres, 16)),
                                P_TOT=self.n_pairs, BN=k8_bn, BP=256, enable_fp_fusion=True,
                            )
                        hits["k10_obb"] += 1
                        hits["k8_soa"] += 1
                        return torch.stack((self._k10_w_clr, self._self_dist_buf), dim=-1)
                return orig_lc_gb(self)

            stk.enter_context(patch.object(nlc.NPUBatchedLipschitzCertifier, "_graph_body", k10_lc_graph_body))
            try:
                import wave as _wave_k10
            except ImportError:
                _wave_k10 = None
            if _wave_k10 is not None and hasattr(_wave_k10, "NPUBatchedLipschitzCertifier"):
                _orig_wave_gb = _wave_k10.NPUBatchedLipschitzCertifier._graph_body

                def k10_wave_graph_body(self):
                    if (
                        self.use_exact_obb
                        and self.require_exact_evaluators
                        and self.pair_a is not None
                        and self.n_spheres <= 1024
                        and self.B >= 16
                        and getattr(self.cuboids, "_triton_pack_eager", False)
                        and getattr(self.cuboids, "_triton_pack_buf", None) is not None
                    ):
                        return k10_lc_graph_body(self)
                    return _orig_wave_gb(self)

                stk.enter_context(patch.object(_wave_k10.NPUBatchedLipschitzCertifier, "_graph_body", k10_wave_graph_body))

        # -----------------------------------------------------------------
        # K11: B-Spline IRLS Fit4 Complete 4-Kernel Fusion (299 -> 72 us, 0.00e+00!)
        # -----------------------------------------------------------------
        if enable_k11:
            import triton_v2fast_fitter as tvf
            import curobo._src.trajectory.trajectory_seed_fitter as tsf_mod
            import curobo._src.curobolib.backends.cuda_core_backend.trajectory_seed_fitter as sf_cu

            orig_req_dt = sf_cu.launch_required_dt_kernel
            orig_acc_cand = sf_cu.launch_accept_candidate_kernel
            fb_req_dt = [orig_req_dt]
            fb_acc_cand = [orig_acc_cand]
            orig_deriv_scale = tvf.fast_derivative_scale_kernel
            orig_packed_irls = tvf.fast_packed_irls_kernel
            k11_active_w = [None]
            k11_irls_bufs = {}

            def k11_required_dt(
                velocity, acceleration, jerk, max_velocity, max_acceleration, max_jerk,
                trajectory_dt, dt_epsilon, required_dt,
            ):
                if (
                    "k11a" not in disabled
                    and velocity.device.type == "npu" and velocity.dtype == torch.float32
                    and velocity.ndim == 3 and velocity.is_contiguous()
                    and acceleration.is_contiguous() and jerk.is_contiguous()
                ):
                    b, h, d = velocity.shape
                    n_hd = h * d
                    if n_hd <= 2048 and max_velocity.numel() == d:
                        tile_n = triton.next_power_of_2(max(n_hd, 16))
                        dt_is_scalar = not torch.is_tensor(trajectory_dt)
                        if dt_is_scalar:
                            dt_arg = required_dt
                            dt_scale = float(trajectory_dt) * float(1.0 + dt_epsilon)
                        elif trajectory_dt.numel() == b:
                            dt_arg = trajectory_dt.reshape(b).contiguous()
                            dt_scale = float(1.0 + dt_epsilon)
                        else:
                            dt_arg = None
                        if dt_arg is not None:
                            mv_1d = max_velocity.reshape(d).contiguous()
                            ma_1d = max_acceleration.reshape(d).contiguous()
                            mj_1d = max_jerk.reshape(d).contiguous()
                            if should_use_native_cann() and launch_k11_required_dt_ac(
                                velocity, acceleration, jerk,
                                mv_1d, ma_1d, mj_1d,
                                dt_arg, required_dt.reshape(b),
                                dt_scale=dt_scale, dt_is_scalar=dt_is_scalar,
                            ):
                                hits["k11_rdt"] += 1
                                hits["k11_rdt_ac"] = hits.get("k11_rdt_ac", 0) + 1
                                return
                            _k11_required_dt_kernel[(b,)](
                                velocity, acceleration, jerk,
                                mv_1d, ma_1d, mj_1d,
                                dt_arg,
                                required_dt.reshape(b),
                                dt_scale,
                                DT_IS_SCALAR=dt_is_scalar,
                                D=d, N_HD=n_hd, TILE_N=tile_n,
                                enable_fp_fusion=False,
                            )
                            hits["k11_rdt"] += 1
                            return
                return fb_req_dt[0](
                    velocity, acceleration, jerk, max_velocity, max_acceleration, max_jerk,
                    trajectory_dt, dt_epsilon, required_dt,
                )

            def k11_accept_cand(
                candidate_knots, candidate_velocity, candidate_acceleration, candidate_jerk, candidate_dt,
                current_knots, current_velocity, current_acceleration, current_jerk, current_dt,
            ):
                if (
                    current_velocity.device.type == "npu" and current_velocity.dtype == torch.float32
                    and current_velocity.is_contiguous() and candidate_velocity.is_contiguous()
                    and current_knots.is_contiguous() and candidate_knots.is_contiguous()
                ):
                    b, h, d = current_velocity.shape
                    nk = int(current_knots.shape[1]) * d
                    n_hd = h * d
                    if n_hd <= 2048 and nk <= 1024:
                        _k11_accept_cand_kernel[(b,)](
                            candidate_knots, candidate_velocity, candidate_acceleration, candidate_jerk, candidate_dt,
                            current_knots, current_velocity, current_acceleration, current_jerk, current_dt,
                            NK=nk, N_HD=n_hd,
                            TK=triton.next_power_of_2(max(nk, 16)),
                            TN=triton.next_power_of_2(max(n_hd, 16)),
                            enable_fp_fusion=False,
                        )
                        hits["k11_acc"] += 1
                        return
                return fb_acc_cand[0](
                    candidate_knots, candidate_velocity, candidate_acceleration, candidate_jerk, candidate_dt,
                    current_knots, current_velocity, current_acceleration, current_jerk, current_dt,
                )

            def k11_deriv_scale(
                current_velocity, current_acceleration, max_velocity, max_acceleration, max_jerk,
                basis_velocity, basis_acceleration, basis_jerk, interpolation_steps, path_normal_trace,
                timing_regularization, irls_epsilon, velocity_trace_workspace,
                acceleration_trace_workspace, jerk_trace_workspace, derivative_scale,
            ):
                if (
                    "k11c" not in disabled
                    and current_velocity.device.type == "npu" and current_velocity.dtype == torch.float32
                    and current_velocity.is_contiguous() and current_acceleration.is_contiguous()
                ):
                    b, h, d = current_velocity.shape
                    n_hd = h * d
                    if n_hd <= 2048 and max_velocity.numel() == d:
                        ev = tvf._cached_basis_energy(basis_velocity, interpolation_steps)
                        ea = tvf._cached_basis_energy(basis_acceleration, interpolation_steps)
                        ej = tvf._cached_basis_energy(basis_jerk, interpolation_steps)
                        pk_key = (b, h, d, current_velocity.device)
                        pk_buf = k11_irls_bufs.get(("pk", pk_key))
                        if pk_buf is None:
                            pk_buf = torch.empty((b, d, 3 * h, 1), device=current_velocity.device, dtype=torch.float32)
                            k11_irls_bufs[("pk", pk_key)] = pk_buf
                        lim_key = ("lim2", max_velocity.data_ptr(), max_acceleration.data_ptr(), max_jerk.data_ptr(), d)
                        inv_lims = k11_irls_bufs.get(lim_key)
                        if inv_lims is None:
                            mv1 = max_velocity.reshape(d).contiguous()
                            ma1 = max_acceleration.reshape(d).contiguous()
                            mj1 = max_jerk.reshape(d).contiguous()
                            inv_lims = (
                                (1.0 / (mv1 * mv1)).contiguous(),
                                (1.0 / (ma1 * ma1)).contiguous(),
                                (1.0 / (mj1 * mj1)).contiguous(),
                            )
                            k11_irls_bufs[lim_key] = inv_lims
                        imv2, ima2, imj2 = inv_lims
                        vr_t = current_velocity.abs() / max_velocity
                        ar_t = current_acceleration.abs() / max_acceleration
                        _k11_deriv_scale_pack_kernel[(b,)](
                            vr_t, ar_t,
                            imv2, ima2, imj2,
                            ev, ea, ej,
                            velocity_trace_workspace,
                            acceleration_trace_workspace,
                            jerk_trace_workspace,
                            pk_buf,
                            float(irls_epsilon),
                            H=h, D=d, N_HD=n_hd,
                            TILE_N=triton.next_power_of_2(max(n_hd, 16)),
                            enable_fp_fusion=False,
                        )
                        trace = (
                            velocity_trace_workspace.sum(dim=(1, 2))
                            + acceleration_trace_workspace.sum(dim=(1, 2))
                            + jerk_trace_workspace.sum(dim=(1, 2))
                        ) / float(d)
                        num = tvf._cached_scalar(current_velocity, timing_regularization) * path_normal_trace
                        eps12 = tvf._cached_scalar(trace, 1.0e-12)
                        denom = torch.where(torch.isnan(trace), eps12, torch.maximum(trace, eps12))
                        derivative_scale.copy_(num / denom)
                        k11_active_w[0] = (current_velocity, current_acceleration, float(irls_epsilon), pk_buf)
                        hits["k11_dsc"] += 1
                        return
                return orig_deriv_scale(
                    current_velocity, current_acceleration, max_velocity, max_acceleration, max_jerk,
                    basis_velocity, basis_acceleration, basis_jerk, interpolation_steps, path_normal_trace,
                    timing_regularization, irls_epsilon, velocity_trace_workspace,
                    acceleration_trace_workspace, jerk_trace_workspace, derivative_scale,
                )

            def k11_packed_irls(
                position_residual, boundary_velocity, boundary_acceleration, boundary_jerk,
                current_velocity, current_acceleration, current_knots, goal_position, max_velocity,
                max_acceleration, max_jerk, basis_position, basis_velocity, basis_acceleration, basis_jerk,
                path_normal, derivative_scale, interpolation_steps, regularization,
                trust_region_regularization, path_diagonal_scale, irls_epsilon, candidate_knots,
            ):
                seeds, h, d = position_residual.shape
                free = int(basis_position.shape[1])
                k_tot = int(current_knots.shape[1])
                h3 = 3 * h
                cached = k11_active_w[0]
                k11_active_w[0] = None
                if cached is None:
                    tvf_aw = getattr(tvf, "_active_weights", None)
                    if tvf_aw is not None and isinstance(tvf_aw[3], torch.Tensor):
                        cached = (tvf_aw[0], tvf_aw[1], float(tvf_aw[2]), tvf_aw[3])
                        tvf._active_weights = None
                if (
                    "k11d" not in disabled
                    and position_residual.device.type == "npu" and position_residual.dtype == torch.float32
                    and cached is not None and cached[0] is current_velocity and cached[1] is current_acceleration
                    and cached[2] == float(irls_epsilon)
                    and (not torch.is_tensor(path_diagonal_scale))
                    and free <= 16 and h3 <= 256 and d <= 16
                    and candidate_knots.is_contiguous() and current_knots.is_contiguous()
                    and boundary_velocity.is_contiguous() and boundary_acceleration.is_contiguous()
                    and boundary_jerk.is_contiguous()
                ):
                    dev = position_residual.device
                    m_sys = seeds * d
                    ckey = (basis_position.data_ptr(), basis_velocity.data_ptr(), free, dev)
                    consts = tvf._IRLS_CONST_CACHE.get(ckey)
                    if consts is None:
                        packed_basis = torch.cat((basis_velocity, basis_acceleration, basis_jerk), dim=0).contiguous()
                        bp_t = basis_position.transpose(0, 1).contiguous()
                        eye_f = torch.eye(free, dtype=position_residual.dtype, device=dev).contiguous()
                        consts = (packed_basis, bp_t, eye_f)
                        tvf._IRLS_CONST_CACHE[ckey] = consts
                    else:
                        packed_basis, bp_t, _ = consts

                    bkey = ("sys", seeds, h, d, free, dev)
                    bufs = k11_irls_bufs.get(bkey)
                    if bufs is None:
                        bufs = (
                            torch.empty((m_sys, free, h3), device=dev, dtype=torch.float32),
                            torch.empty((m_sys, h3, 1), device=dev, dtype=torch.float32),
                            torch.empty((m_sys, free, free), device=dev, dtype=torch.float32),
                            torch.empty((m_sys, free), device=dev, dtype=torch.float32),
                            torch.empty((m_sys, free), device=dev, dtype=torch.float32),
                        )
                        k11_irls_bufs[bkey] = bufs
                    wbt_buf, bnd_buf, norm_buf, rhs_buf, sol_buf = bufs
                    tile_h3 = triton.next_power_of_2(max(h3, 16))
                    tile_f = triton.next_power_of_2(max(free, 16))
                    tile_d = triton.next_power_of_2(max(d, 8))

                    _k11_irls_prep_wb_bnd_kernel[(m_sys,)](
                        cached[3], packed_basis, boundary_velocity, boundary_acceleration, boundary_jerk,
                        wbt_buf, bnd_buf,
                        D=d, H=h, H3=h3, F=free, TILE_H3=tile_h3, TILE_F=tile_f,
                        enable_fp_fusion=False,
                    )
                    pen = torch.matmul(wbt_buf, packed_basis)
                    wbb = torch.bmm(wbt_buf, bnd_buf)
                    pr = torch.matmul(bp_t, position_residual)
                    diag_val = float((regularization + trust_region_regularization) * path_diagonal_scale)
                    tr_scale = float(trust_region_regularization * path_diagonal_scale)
                    _k11_irls_assemble_sys_kernel[(m_sys,)](
                        path_normal.contiguous(), pen, derivative_scale.reshape(seeds).contiguous(),
                        pr.contiguous(), wbb, current_knots,
                        norm_buf, rhs_buf,
                        diag_val, tr_scale,
                        D=d, F=free, K_TOT=k_tot, TILE_F=tile_f,
                        enable_fp_fusion=False,
                    )
                    tvf._triton_small_cholesky_solve_kernel[(m_sys,)](
                        norm_buf, rhs_buf, sol_buf,
                        F=free, TILE_F=tile_f, enable_fp_fusion=True,
                    )
                    _k11_irls_unpack_knots_kernel[(seeds,)](
                        sol_buf, goal_position.reshape(seeds, d).contiguous(), candidate_knots,
                        D=d, F=free, K_TOT=k_tot, TILE_F=tile_f, TILE_D=tile_d,
                        enable_fp_fusion=False,
                    )
                    hits["k11_irls"] += 1
                    return
                return orig_packed_irls(
                    position_residual, boundary_velocity, boundary_acceleration, boundary_jerk,
                    current_velocity, current_acceleration, current_knots, goal_position, max_velocity,
                    max_acceleration, max_jerk, basis_position, basis_velocity, basis_acceleration, basis_jerk,
                    path_normal, derivative_scale, interpolation_steps, regularization,
                    trust_region_regularization, path_diagonal_scale, irls_epsilon, candidate_knots,
                )

            orig_init_fit = tvf.fast_initialize_fit_kernel

            def k13a_init_fit(
                arc_target, boundary_position, start_position, start_velocity, start_acceleration, start_jerk,
                goal_position, fit_matrix, start_position_coefficient, start_velocity_coefficient,
                start_acceleration_coefficient, start_jerk_coefficient, goal_position_coefficient,
                position_residual, knots,
            ):
                if (
                    enable_k13 and "k13a" not in disabled
                    and arc_target.device.type == "npu" and arc_target.dtype == torch.float32
                    and arc_target.ndim == 3 and arc_target.is_contiguous()
                    and boundary_position.is_contiguous() and position_residual.is_contiguous()
                    and knots.is_contiguous()
                ):
                    b, h, d = arc_target.shape
                    k_tot = int(knots.shape[1])
                    free = k_tot - 1
                    if 1 <= free <= 32 and 1 <= d <= 64:
                        mm_out = torch.matmul(fit_matrix.unsqueeze(0), arc_target).contiguous()
                        sp_c = start_position.reshape(b, d).contiguous()
                        sv_c = start_velocity.reshape(b, d).contiguous()
                        sa_c = start_acceleration.reshape(b, d).contiguous()
                        sj_c = start_jerk.reshape(b, d).contiguous()
                        gp_c = goal_position.reshape(b, d).contiguous()
                        c0_c = start_position_coefficient.reshape(free).contiguous()
                        c1_c = start_velocity_coefficient.reshape(free).contiguous()
                        c2_c = start_acceleration_coefficient.reshape(free).contiguous()
                        c3_c = start_jerk_coefficient.reshape(free).contiguous()
                        c4_c = goal_position_coefficient.reshape(free).contiguous()
                        if should_use_native_cann() and launch_k13a_init_fit_ac(
                            mm_out, sp_c, sv_c, sa_c, sj_c, gp_c,
                            c0_c, c1_c, c2_c, c3_c, c4_c,
                            arc_target, boundary_position, knots, position_residual,
                        ):
                            hits["k13a"] += 1
                            hits["k13a_ac"] = hits.get("k13a_ac", 0) + 1
                            return
                        tile_f = triton.next_power_of_2(max(free, 16))
                        tile_d = triton.next_power_of_2(max(d, 8))
                        tile_hd = min(512, triton.next_power_of_2(max(h * d, 16)))
                        _k13a_init_fit_kernel[(b,)](
                            mm_out, sp_c, sv_c, sa_c, sj_c, gp_c,
                            c0_c, c1_c, c2_c, c3_c, c4_c,
                            arc_target, boundary_position,
                            knots, position_residual,
                            F=free, K_TOT=k_tot, H=h, D=d,
                            TILE_F=tile_f, TILE_D=tile_d, TILE_HD=tile_hd,
                            enable_fp_fusion=False,
                        )
                        hits["k13a"] += 1
                        return
                return orig_init_fit(
                    arc_target, boundary_position, start_position, start_velocity, start_acceleration, start_jerk,
                    goal_position, fit_matrix, start_position_coefficient, start_velocity_coefficient,
                    start_acceleration_coefficient, start_jerk_coefficient, goal_position_coefficient,
                    position_residual, knots,
                )

            stk.enter_context(patch.object(tvf, "fast_initialize_fit_kernel", k13a_init_fit))
            stk.enter_context(patch.object(tvf, "fast_derivative_scale_kernel", k11_deriv_scale))
            stk.enter_context(patch.object(tvf, "fast_packed_irls_kernel", k11_packed_irls))
            stk.enter_context(patch.object(sf_cu, "launch_initialize_fit_kernel", k13a_init_fit))
            stk.enter_context(patch.object(sf_cu, "launch_required_dt_kernel", k11_required_dt))
            stk.enter_context(patch.object(sf_cu, "launch_accept_candidate_kernel", k11_accept_cand))
            if getattr(tsf_mod, "seed_fitter_cu", None) is not None:
                stk.enter_context(patch.object(tsf_mod.seed_fitter_cu, "launch_initialize_fit_kernel", k13a_init_fit))
                stk.enter_context(patch.object(tsf_mod.seed_fitter_cu, "launch_required_dt_kernel", k11_required_dt))
                stk.enter_context(patch.object(tsf_mod.seed_fitter_cu, "launch_accept_candidate_kernel", k11_accept_cand))

            # Also wrap install_v2fast_fitter so newly created GraphPackedNativeFitter gets K11a/b & K13a too!
            import run_v2fast_stepwise as rvs
            orig_ivf = rvs.install_v2fast_fitter

            @contextmanager
            def k11_install_v2fast_fitter(checkout, kit, enable_graph=False):
                from curobo._src.motion import motion_planner as _mp
                with orig_ivf(checkout, kit, enable_graph=enable_graph):
                    inner_create = _mp._create_graph_seed_fitter

                    def k11_create(config, trajopt_solver, num_lanes):
                        fitter = inner_create(config, trajopt_solver, num_lanes)
                        if fitter is not None:
                            for mname in ("_fit_fixed_shape", "_required_dt", "_solve_irls_step"):
                                fn = getattr(fitter, mname, None)
                                glb = getattr(fn, "__globals__", None)
                                if isinstance(glb, dict) and "seed_fitter_cu" in glb:
                                    cu_ns = glb["seed_fitter_cu"]
                                    try:
                                        cur_rdt = getattr(cu_ns, "launch_required_dt_kernel", None)
                                        if cur_rdt is not None and cur_rdt is not k11_required_dt and cur_rdt is not orig_req_dt:
                                            fb_req_dt[0] = cur_rdt
                                        cur_acc = getattr(cu_ns, "launch_accept_candidate_kernel", None)
                                        if cur_acc is not None and cur_acc is not k11_accept_cand and cur_acc is not orig_acc_cand:
                                            fb_acc_cand[0] = cur_acc
                                        if enable_k13 and "k13a" not in disabled:
                                            cu_ns.launch_initialize_fit_kernel = k13a_init_fit
                                        if "k11a" not in disabled:
                                            cu_ns.launch_required_dt_kernel = k11_required_dt
                                        if "k11b" not in disabled:
                                            cu_ns.launch_accept_candidate_kernel = k11_accept_cand
                                        if "k11c" not in disabled:
                                            cu_ns.launch_derivative_scale_kernel = k11_deriv_scale
                                        if "k11d" not in disabled:
                                            cu_ns.launch_solve_irls_kernel = k11_packed_irls
                                    except Exception:
                                        pass
                        return fitter

                    with patch.object(_mp, "_create_graph_seed_fitter", k11_create):
                        yield

            stk.enter_context(patch.object(rvs, "install_v2fast_fitter", k11_install_v2fast_fitter))
            for _m in list(sys.modules.values()):
                if _m is not None:
                    if getattr(_m, "install_v2fast_fitter", None) is orig_ivf:
                        stk.enter_context(patch.object(_m, "install_v2fast_fitter", k11_install_v2fast_fitter))
                    if getattr(_m, "fast_initialize_fit_kernel", None) is orig_init_fit:
                        stk.enter_context(patch.object(_m, "fast_initialize_fit_kernel", k13a_init_fit))
                    if getattr(_m, "fast_derivative_scale_kernel", None) is orig_deriv_scale:
                        stk.enter_context(patch.object(_m, "fast_derivative_scale_kernel", k11_deriv_scale))
                    if getattr(_m, "fast_packed_irls_kernel", None) is orig_packed_irls:
                        stk.enter_context(patch.object(_m, "fast_packed_irls_kernel", k11_packed_irls))
                    if getattr(_m, "launch_required_dt_kernel", None) is orig_req_dt:
                        stk.enter_context(patch.object(_m, "launch_required_dt_kernel", k11_required_dt))
                    if getattr(_m, "launch_accept_candidate_kernel", None) is orig_acc_cand:
                        stk.enter_context(patch.object(_m, "launch_accept_candidate_kernel", k11_accept_cand))

        # -----------------------------------------------------------------
        # K5c: 1-Kernel Fused Wolfe Line Search + Update Best Solution
        # -----------------------------------------------------------------
        if enable_k5c:
            import v2fast_npu_graph as v2g
            import curobo._src.optim.gradient.line_search_strategy as ls_mod
            LineSearchState = ls_mod.LineSearchState

            orig_s4 = v2g.install_s4_npu_graph_and_lbfgs_v090

            @contextmanager
            def k5c_install_s4(enable_graph=True, enable_triton_lbfgs=True):
                with orig_s4(enable_graph=enable_graph, enable_triton_lbfgs=enable_triton_lbfgs):
                    if not enable_triton_lbfgs:
                        yield
                        return
                    inner_tw = ls_mod.BaseWolfeLineSearchStrategy._torch_wolfe_search
                    inner_post = ls_mod.LineSearchStrategy._post_search_processing
                    inner_ub = ls_mod.LineSearchStrategy._update_best_solution

                    @torch.no_grad()
                    def k5c_wolfe_search(
                        self, x_set, step_vec, c, g_x, iteration_state, line_search_scale, context,
                        compute_curvature_condition, handle_no_valid_step,
                    ):
                        b, m_ls, d = x_set.shape
                        bc_t = iteration_state.best_cost
                        bq_t = iteration_state.best_action
                        cit_t = iteration_state.current_iteration
                        bit_t = iteration_state.best_iteration
                        conv_t = iteration_state.converged
                        can_fuse = (
                            x_set.device.type == "npu" and x_set.dtype == torch.float32
                            and 2 <= m_ls <= 16 and d <= 1024
                            and getattr(context, "_allow_fuse_post", False)
                            and bc_t is not None and bq_t is not None
                            and cit_t is not None and bit_t is not None and conv_t is not None
                            and bc_t.numel() == b and cit_t.numel() == b and bit_t.numel() == b and conv_t.numel() == b
                        )
                        if can_fuse:
                            if isinstance(self, ls_mod.ApproxStrongWolfeLineSearchStrategy):
                                mode = 3
                            elif isinstance(self, ls_mod.ApproxWolfeLineSearchStrategy):
                                mode = 2
                            elif isinstance(self, ls_mod.StrongWolfeLineSearchStrategy):
                                mode = 1
                            elif isinstance(self, ls_mod.WolfeLineSearchStrategy):
                                mode = 0
                            else:
                                can_fuse = False
                        if not can_fuse:
                            return inner_tw(
                                self, x_set, step_vec, c, g_x, iteration_state, line_search_scale, context,
                                compute_curvature_condition, handle_no_valid_step,
                            )

                        dev = x_set.device
                        sel_x = torch.empty((b, d), device=dev, dtype=torch.float32)
                        sel_c = torch.empty((b,), device=dev, dtype=torch.float32)
                        sel_g = torch.empty((b, d), device=dev, dtype=torch.float32)
                        sel_idx = torch.empty((b, m_ls), device=dev, dtype=torch.int32)
                        exp_x = torch.empty((b, d), device=dev, dtype=torch.float32)
                        exp_c = torch.empty((b,), device=dev, dtype=torch.float32)
                        exp_g = torch.empty((b, d), device=dev, dtype=torch.float32)
                        exp_idx = torch.empty((b, m_ls), device=dev, dtype=torch.int32)
                        out_loc = torch.empty((b,), device=dev, dtype=torch.int32)
                        out_st = torch.empty((b,), device=dev, dtype=torch.int32)
                        out_cv = torch.empty((b,), device=dev, dtype=torch.bool)
                        fuse_post = bool(
                            context.line_search_backtracking
                            and context.beta.is_contiguous()
                            and context.beta.numel() == b
                        )
                        beta_arg = context.beta.view(b) if fuse_post else context.beta.reshape(b).contiguous()
                        block_d = triton.next_power_of_2(max(d, 16))
                        conv_arg = conv_t.view(b).view(torch.uint8) if conv_t.dtype == torch.bool else conv_t.view(b)
                        _used_ac_k5c = False
                        if should_use_native_cann():
                            _used_ac_k5c = launch_k5c_wolfe_update_best_ac(
                                x_set.contiguous(), c.reshape(b, m_ls).contiguous(), g_x.contiguous(),
                                step_vec.reshape(b, d).contiguous(),
                                iteration_state.exploration_action.reshape(b, d).contiguous(),
                                iteration_state.exploration_cost.reshape(b).contiguous(),
                                iteration_state.exploration_gradient.reshape(b, d).contiguous(),
                                line_search_scale.reshape(m_ls).contiguous(),
                                beta_arg,
                                sel_x, sel_c, sel_g, sel_idx,
                                exp_x, exp_c, exp_g, exp_idx,
                                out_loc, out_st, out_cv.view(torch.uint8),
                                bc_t.view(b), bq_t.view(b, d), cit_t.view(b), bit_t.view(b), conv_arg,
                                c1=float(context.line_search_c_1), c2=float(context.line_search_c_2),
                                delta_th=float(context.cost_delta_threshold),
                                rel_th=float(context.cost_relative_threshold),
                                conv_iter=int(context.convergence_iteration),
                                mode=mode, backtrack=bool(context.line_search_backtracking), fuse_post=fuse_post,
                            )
                        if not _used_ac_k5c:
                            _k5c_wolfe_update_best_kernel[(b,)](
                                x_set.contiguous(), c.reshape(b, m_ls).contiguous(), g_x.contiguous(),
                                step_vec.reshape(b, d).contiguous(),
                                iteration_state.exploration_action.reshape(b, d).contiguous(),
                                iteration_state.exploration_cost.reshape(b).contiguous(),
                                iteration_state.exploration_gradient.reshape(b, d).contiguous(),
                                line_search_scale.reshape(m_ls).contiguous(),
                                beta_arg,
                                sel_x, sel_c, sel_g, sel_idx,
                                exp_x, exp_c, exp_g, exp_idx,
                                out_loc, out_st, out_cv.view(torch.uint8),
                                bc_t.view(b), bq_t.view(b, d), cit_t.view(b), bit_t.view(b), conv_arg,
                                float(context.line_search_c_1), float(context.line_search_c_2),
                                float(context.cost_delta_threshold), float(context.cost_relative_threshold),
                                int(context.convergence_iteration),
                                M_LS=m_ls, D=d, BLOCK_D=block_d,
                                MODE=mode, BACKTRACK=bool(context.line_search_backtracking), FUSE_POST=fuse_post,
                                enable_fp_fusion=True,
                            )
                        selected_state = LineSearchState(
                            action=sel_x.view(b, context.action_horizon, context.action_dim),
                            cost=sel_c,
                            gradient=sel_g.view(b, context.action_horizon, context.action_dim),
                            idxs=sel_idx,
                        )
                        exploration_state = LineSearchState(
                            action=exp_x.view(b, context.action_horizon, context.action_dim),
                            cost=exp_c,
                            gradient=exp_g.view(b, context.action_horizon, context.action_dim),
                            idxs=exp_idx,
                        )
                        res = self._make_result(
                            selected_state=selected_state,
                            exploration_state=exploration_state,
                            exploration_index=out_loc,
                            status=out_st,
                            curvature_update_valid=out_cv,
                        )
                        if fuse_post:
                            res._beta_fused = True
                        res._k5c_best_fused = True
                        hits["k5c"] += 1
                        return res

                    def k5c_post_search(self, line_search_result, context, iteration_state):
                        out_st = inner_post(self, line_search_result, context, iteration_state)
                        if getattr(line_search_result, "_k5c_best_fused", False):
                            out_st._k5c_best_fused = True
                        return out_st

                    def k5c_update_best(self, iteration_state, context):
                        if getattr(iteration_state, "_k5c_best_fused", False):
                            iteration_state._k5c_best_fused = False
                            return iteration_state
                        return inner_ub(self, iteration_state, context)

                    with (
                        patch.object(ls_mod.BaseWolfeLineSearchStrategy, "_torch_wolfe_search", k5c_wolfe_search),
                        patch.object(ls_mod.LineSearchStrategy, "_post_search_processing", k5c_post_search),
                        patch.object(ls_mod.LineSearchStrategy, "_update_best_solution", k5c_update_best),
                    ):
                        yield

            stk.enter_context(patch.object(v2g, "install_s4_npu_graph_and_lbfgs_v090", k5c_install_s4))
            for _m in list(sys.modules.values()):
                if _m is not None and getattr(_m, "install_s4_npu_graph_and_lbfgs_v090", None) is orig_s4:
                    stk.enter_context(patch.object(_m, "install_s4_npu_graph_and_lbfgs_v090", k5c_install_s4))

        # -----------------------------------------------------------------
        # K12: 1-Kernel Fused Seed IK Rank + Top-K Gather
        # -----------------------------------------------------------------
        if enable_k12:
            import curobo._src.solver.solver_ik as sik_mod
            IKSolverResult = sik_mod.IKSolverResult
            _parse_pose_convergence = sik_mod._parse_pose_convergence
            JointState = sik_mod.JointState
            RobotState = sik_mod.RobotState
            KinematicsState = sik_mod.KinematicsState
            ToolPose = sik_mod.ToolPose

            orig_ik_get_res = sik_mod.IKSolver._get_result_torch

            def k12_get_result_torch(self, opt_result, metrics_result, num_seeds, return_seeds):
                problem_count = int(opt_result.shape[0])
                batch_size = problem_count // int(num_seeds)
                all_kin = metrics_result.state.cuda_robot_model_state
                num_links = len(all_kin.tool_poses.tool_frames)
                if (
                    batch_size == 1 and 1 <= num_seeds <= 128 and 1 <= return_seeds <= 32
                    and num_links == 1 and self.action_dim <= 64
                    and opt_result.device.type == "npu" and opt_result.dtype == torch.float32
                ):
                    pose_summary = _parse_pose_convergence(
                        metrics_result.convergence,
                        self.config.position_tolerance,
                        self.config.orientation_tolerance,
                    )
                    dev = opt_result.device
                    converged = (
                        pose_summary.converged
                        if pose_summary.converged is not None
                        else torch.ones(num_seeds, dtype=torch.bool, device=dev)
                    )
                    feasible_tensor = self._get_result_feasibility(metrics_result, problem_count)
                    # Collect up to 3 rank metric 1D tensors [N_SEEDS]
                    m_list = []
                    w_list = []
                    ok_m = True
                    for m_name, m_val in zip(metrics_result.convergence.names, metrics_result.convergence.values):
                        if m_val.ndim >= 3:
                            fv = m_val[:, -1]
                        elif m_val.ndim == 2:
                            fv = m_val[:, -1:]
                        else:
                            fv = m_val
                        if fv.numel() != num_seeds:
                            ok_m = False
                            break
                        wt = 0.0
                        if m_name.endswith("_position_tolerance"):
                            wt += float(getattr(self.config, "position_rank_weight", 1.0))
                        elif m_name.endswith("_orientation_tolerance"):
                            wt += float(getattr(self.config, "orientation_rank_weight", 1.0))
                        if m_name == "start_cspace_dist_tolerance":
                            wt += float(getattr(self.config, "cspace_rank_weight", 1.0))
                        if wt != 0.0:
                            m_list.append(fv.reshape(num_seeds).contiguous())
                            w_list.append(wt)
                    if ok_m and 1 <= len(m_list) <= 3:
                        has_perr = pose_summary.absolute_position_error is not None and pose_summary.absolute_position_error.numel() == num_seeds
                        has_rerr = pose_summary.absolute_rotation_error is not None and pose_summary.absolute_rotation_error.numel() == num_seeds
                        has_gidx = pose_summary.absolute_goalset_index is not None and pose_summary.absolute_goalset_index.numel() == num_seeds
                        if (
                            (pose_summary.absolute_position_error is None or has_perr)
                            and (pose_summary.absolute_rotation_error is None or has_rerr)
                            and (pose_summary.absolute_goalset_index is None or has_gidx)
                            and all_kin.robot_com.numel() == num_seeds * 4
                        ):
                            out_idx = torch.empty((1, return_seeds), device=dev, dtype=torch.int64)
                            out_q = torch.empty((1, return_seeds, self.action_dim), device=dev, dtype=torch.float32)
                            out_succ = torch.empty((1, return_seeds), device=dev, dtype=torch.uint8)
                            out_feas = torch.empty((1, return_seeds), device=dev, dtype=torch.uint8)
                            out_tpos = torch.empty((1, return_seeds, 1, 3), device=dev, dtype=torch.float32)
                            out_tquat = torch.empty((1, return_seeds, 1, 4), device=dev, dtype=torch.float32)
                            out_com = torch.empty((1, return_seeds, 1, 4), device=dev, dtype=torch.float32)
                            out_perr = torch.zeros((1, return_seeds), device=dev, dtype=torch.float32)
                            out_rerr = torch.zeros((1, return_seeds), device=dev, dtype=torch.float32)
                            gidx_dtype = pose_summary.absolute_goalset_index.dtype if has_gidx else torch.int32
                            out_gidx = torch.empty((1, return_seeds, 1), device=dev, dtype=gidx_dtype) if has_gidx else out_idx

                            m0 = m_list[0]; w0 = w_list[0]
                            m1 = m_list[1] if len(m_list) >= 2 else m0; w1 = w_list[1] if len(w_list) >= 2 else 0.0
                            m2 = m_list[2] if len(m_list) >= 3 else m0; w2 = w_list[2] if len(w_list) >= 3 else 0.0
                            perr_in = pose_summary.absolute_position_error.reshape(num_seeds).contiguous() if has_perr else m0
                            rerr_in = pose_summary.absolute_rotation_error.reshape(num_seeds).contiguous() if has_rerr else m0
                            gidx_in = pose_summary.absolute_goalset_index.reshape(num_seeds).contiguous() if has_gidx else out_idx

                            conv_u8 = converged.view(torch.uint8).reshape(num_seeds).contiguous()
                            feas_u8 = feasible_tensor.view(torch.uint8).reshape(num_seeds).contiguous()
                            q_2d = opt_result.reshape(num_seeds, self.action_dim).contiguous()
                            tp_2d = all_kin.tool_poses.position.reshape(num_seeds, 3).contiguous()
                            tq_2d = all_kin.tool_poses.quaternion.reshape(num_seeds, 4).contiguous()
                            cm_2d = all_kin.robot_com.reshape(num_seeds, 4).contiguous()
                            if (
                                ((not has_gidx) or out_gidx.dtype == torch.int32)
                                and should_use_native_cann()
                                and launch_k12_ik_rank_gather_ac(
                                    conv_u8, feas_u8, m0, m1, m2, w0, w1, w2,
                                    q_2d, tp_2d, tq_2d, cm_2d, perr_in, rerr_in, gidx_in,
                                    out_idx, out_q, out_succ, out_feas,
                                    out_tpos, out_tquat, out_com,
                                    out_perr, out_rerr, out_gidx,
                                    req_conv=bool(self.config.success_requires_convergence),
                                    has_m1=(len(m_list) >= 2), has_m2=(len(m_list) >= 3),
                                    has_perr=has_perr, has_rerr=has_rerr, has_gidx=has_gidx,
                                )
                            ):
                                hits["k12_ik_ac"] = hits.get("k12_ik_ac", 0) + 1
                            else:
                                _k12_ik_rank_gather_kernel[(1,)](
                                    conv_u8, feas_u8,
                                    m0, m1, m2, w0, w1, w2,
                                    q_2d, tp_2d, tq_2d, cm_2d,
                                    perr_in, rerr_in, gidx_in,
                                    out_idx, out_q, out_succ, out_feas,
                                    out_tpos, out_tquat, out_com,
                                    out_perr, out_rerr, out_gidx,
                                    N_SEEDS=num_seeds,
                                    TILE_N=triton.next_power_of_2(max(num_seeds, 16)),
                                    R_RET=return_seeds,
                                    D=self.action_dim,
                                    TILE_D=triton.next_power_of_2(max(self.action_dim, 8)),
                                    REQ_CONV=bool(self.config.success_requires_convergence),
                                    HAS_M1=(len(m_list) >= 2), HAS_M2=(len(m_list) >= 3),
                                    HAS_PERR=has_perr, HAS_RERR=has_rerr, HAS_GIDX=has_gidx,
                                    enable_fp_fusion=True,
                                )
                            flat_indices = out_idx.view(-1)
                            num_spheres = all_kin.robot_spheres.shape[-2]
                            sph_sel = all_kin.robot_spheres.view(-1, num_spheres, 4).index_select(0, flat_indices).view(1, return_seeds, num_spheres, 4)
                            solution_state = RobotState(
                                cuda_robot_model_state=KinematicsState(
                                    tool_poses=ToolPose(
                                        tool_frames=all_kin.tool_poses.tool_frames,
                                        position=out_tpos,
                                        quaternion=out_tquat,
                                    ),
                                    robot_spheres=sph_sel,
                                    robot_com=out_com,
                                ),
                                joint_state=JointState.from_position(out_q, joint_names=self.joint_names),
                            )
                            tm = self.auxiliary_rollout.transition_model
                            if hasattr(tm, "get_full_dof_from_position"):
                                js_solution = tm.get_full_dof_from_position(out_q)
                            else:
                                js_solution = tm.get_full_dof_from_solution(solution_state.joint_state)
                            hits["k12_ik"] += 1
                            return IKSolverResult(
                                success=out_succ.view(torch.bool),
                                feasible=out_feas.view(torch.bool),
                                solution=out_q,
                                js_solution=js_solution,
                                position_error=out_perr,
                                rotation_error=out_rerr,
                                goalset_index=(
                                    out_gidx
                                    if has_gidx
                                    else torch.full_like(out_perr, -1, dtype=torch.long)
                                ),
                                solve_time=0.0,
                                debug_info={"seed_idx": out_idx},
                                optimized_seeds=opt_result.view(1, num_seeds, self.action_dim),
                                solution_state=solution_state,
                            )
                return orig_ik_get_res(self, opt_result, metrics_result, num_seeds, return_seeds)

            stk.enter_context(patch.object(sik_mod.IKSolver, "_get_result_torch", k12_get_result_torch))

        # -----------------------------------------------------------------
        # K13b: 100% Bit-Exact Fused TimeOpt Finish Status + Copy (17 ops -> 1)
        # -----------------------------------------------------------------
        if enable_k13 and "k13b" not in disabled:
            import triton_v2fast_post_accel as tvpa
            orig_tvpa_finish = tvpa.triton_timeopt_finish

            def k13b_timeopt_finish(self_to, timing, initialized, uniform, numerical, input_valid):
                b = int(timing.shape[0])
                g = int(self_to._path.shape[2])
                d = int(self_to._path.shape[3])
                nodes = int(self_to._times.shape[1])
                n_int = nodes - 1
                if (
                    timing.device.type != "npu" or timing.dtype != torch.float32
                    or b > 64 or not timing.is_contiguous()
                    or not self_to._timing.is_contiguous()
                    or not self_to._success.is_contiguous()
                    or not self_to._status.is_contiguous()
                    or not self_to._numerical.is_contiguous()
                    or not self_to._uniform.is_contiguous()
                ):
                    return orig_tvpa_finish(self_to, timing, initialized, uniform, numerical, input_valid)

                dev = timing.device
                bd = tvpa._next_pow2_ge(d, 8)
                bg = 16 if bd >= 64 else 32
                ng = (g + bg - 1) // bg
                bng = tvpa._next_pow2_ge(ng, 8)

                buf_key = ("k13b", b, g, nodes, d, ng)
                cache = getattr(self_to, "_k13b_fin_cache", None)
                if cache is None or cache[0] != buf_key:
                    raw_st = torch.empty((4, b, g, d), device=dev, dtype=torch.float32)
                    raw_tau = torch.empty((b, g, d), device=dev, dtype=torch.float32)
                    blk_hi = torch.empty((b, ng), device=dev, dtype=torch.float32)
                    blk_lo = torch.empty((b, ng), device=dev, dtype=torch.float32)
                    blk_bad = torch.empty((b, ng), device=dev, dtype=torch.int32)
                    hi_buf = torch.empty((b,), device=dev, dtype=torch.float32)
                    lo_buf = torch.empty((b,), device=dev, dtype=torch.float32)
                    val_i8 = torch.empty((b,), device=dev, dtype=torch.int8)
                    succ_i8 = torch.empty((b,), device=dev, dtype=torch.int8)
                    cache = (buf_key, raw_st, raw_tau, blk_hi, blk_lo, blk_bad, hi_buf, lo_buf, val_i8, succ_i8)
                    self_to._k13b_fin_cache = cache
                _, raw_st, raw_tau, blk_hi, blk_lo, blk_bad, hi_buf, lo_buf, val_i8, succ_i8 = cache

                samples = torch.matmul(self_to._solver.samples, timing.T).contiguous()
                vlim, alim, jlim, tlow, thigh = self_to._limits
                tvpa._triton_timeopt_finish_bounds_2d_kernel[(b, ng)](
                    self_to._path, samples, self_to._coefficients,
                    vlim.contiguous(), alim.contiguous(), jlim.contiguous(),
                    tlow.contiguous(), thigh.contiguous(),
                    raw_st, raw_tau, blk_hi, blk_lo, blk_bad,
                    b, g, ng, D=d, BG=bg, BD=bd,
                )
                tvpa._triton_timeopt_finish_reduce_kernel[(b,)](
                    blk_hi, blk_lo, blk_bad, hi_buf, lo_buf, val_i8, ng, BNG=bng,
                )

                nt_elem = int(timing.numel())
                tile_b = triton.next_power_of_2(max(b, 16))
                tile_t = min(512, triton.next_power_of_2(max(nt_elem, 16)))
                init_u8 = initialized.view(torch.uint8).reshape(b).contiguous()
                ival_u8 = input_valid.view(torch.uint8).reshape(b).contiguous()
                num_u8 = numerical.view(torch.uint8).reshape(b).contiguous()
                stat_u8 = self_to._stationary.view(torch.uint8).reshape(b).contiguous()
                unif_c = uniform.reshape(b).contiguous()
                if (
                    self_to._status.dtype == torch.int32
                    and _use_ac_micro()
                    and launch_k13b_timeopt_status_copy_ac(
                        val_i8, hi_buf, lo_buf,
                        init_u8, ival_u8, num_u8, stat_u8, unif_c, timing,
                        self_to._success.view(torch.uint8).reshape(b),
                        succ_i8,
                        self_to._status.reshape(b),
                        self_to._numerical.view(torch.uint8).reshape(b),
                        self_to._uniform.reshape(b),
                        self_to._timing,
                        hi_thr=float(1.0 - 2e-5), lo_thr=float(1.0 + 2e-5), inf_val=float("inf"),
                    )
                ):
                    hits["k13b_ac"] = hits.get("k13b_ac", 0) + 1
                else:
                    _k13b_timeopt_status_copy_kernel[(1,)](
                        val_i8, hi_buf, lo_buf,
                        init_u8, ival_u8, num_u8, stat_u8, unif_c, timing,
                        self_to._success.view(torch.uint8).reshape(b),
                        succ_i8,
                        self_to._status.reshape(b),
                        self_to._numerical.view(torch.uint8).reshape(b),
                        self_to._uniform.reshape(b),
                        self_to._timing,
                        float(1.0 - 2e-5), float(1.0 + 2e-5), float("inf"),
                        B=b, TILE_B=tile_b, NT_ELEM=nt_elem, TILE_T=tile_t,
                        enable_fp_fusion=False,
                    )

                block_fin = 512
                total_fin = b * nodes * d
                tvpa._triton_timeopt_finish_finalize_kernel[((total_fin + block_fin - 1) // block_fin,)](
                    raw_st, raw_tau, succ_i8,
                    self_to._state, self_to._torque,
                    b, g, nodes, D=d, BLOCK=block_fin,
                )

                n_quad = int(self_to._weights.numel())
                if n_quad == 6 and n_int <= 512:
                    tb_6n_t = getattr(self_to, "_triton_time_basis_6n_t", None)
                    if tb_6n_t is None or tb_6n_t.device != dev:
                        tb = self_to._time_basis.reshape(n_int, 6, -1).transpose(0, 1).reshape(6 * n_int, -1)
                        tb_6n_t = tb.T.contiguous()
                        self_to._triton_time_basis_6n_t = tb_6n_t
                    speed_sq_6n = torch.matmul(timing, tb_6n_t).contiguous()
                    bn_clk = tvpa._next_pow2_ge(n_int, 64)
                    tvpa._triton_timeopt_integrate_clock_vec_kernel[(b,)](
                        speed_sq_6n, self_to._weights.contiguous(),
                        self_to._stationary.view(torch.int8), succ_i8,
                        self_to._times, N_INT=n_int, BN=bn_clk,
                    )
                else:
                    from curobo._src.trajectory.timeopt.torch_timeopt_path import integrate_clock
                    clock = integrate_clock(timing, self_to._time_basis, self_to._weights, self_to._stationary)
                    self_to._times.copy_(torch.where(self_to._success[:, None], clock, torch.nan))
                self_to._has_result = True
                hits["k13b"] += 1

            stk.enter_context(patch.object(tvpa, "triton_timeopt_finish", k13b_timeopt_finish))
            for _m in list(sys.modules.values()):
                if _m is not None and getattr(_m, "triton_timeopt_finish", None) is orig_tvpa_finish:
                    stk.enter_context(patch.object(_m, "triton_timeopt_finish", k13b_timeopt_finish))

        # -----------------------------------------------------------------
        # K13c: 100% Bit-Exact Fused trajectory_validation_masks (24 ops -> 1)
        # -----------------------------------------------------------------
        if enable_k13 and "k13c" not in disabled:
            from curobo._src.solver import solver_timeopt as st_mod
            orig_val_masks = st_mod.trajectory_validation_masks

            def k13c_validation_masks(metrics, dynamics_valid=None):
                pos = metrics.state.joint_state.position
                if pos.device.type == "npu":
                    lanes = int(pos.shape[0])
                    dev = pos.device
                    constraints = metrics.costs_and_constraints
                    t_list = []
                    n_list = []
                    b_list = []
                    ok = True
                    for coll in (constraints.constraints, constraints.hybrid_costs_constraints):
                        for name, values in zip(coll.names, coll.values):
                            if values.device != dev or values.dtype != torch.float32 or values.shape[0] != lanes:
                                ok = False
                                break
                            if len(t_list) >= 8:
                                ok = False
                                break
                            t_list.append(values if values.is_contiguous() else values.contiguous())
                            n_list.append(int(values.numel() // lanes))
                            if "collision" in name:
                                b_list.append(0)
                            elif "pose" in name or "relative_transform" in name:
                                b_list.append(1)
                            else:
                                b_list.append(2)
                        if not ok:
                            break
                    tppv_t = None
                    if ok:
                        for name, values in zip(metrics.convergence.names, metrics.convergence.values):
                            if name == "tool_pose_path_valid":
                                if tppv_t is not None or values.device != dev or values.dtype != torch.bool or values.shape[0] != lanes:
                                    ok = False
                                    break
                                tppv_t = values.view(torch.uint8).contiguous()
                    if ok and (dynamics_valid is None or (dynamics_valid.device == dev and dynamics_valid.dtype == torch.bool and dynamics_valid.numel() == lanes)):
                        out_p = torch.empty((lanes,), device=dev, dtype=torch.uint8)
                        out_c = torch.empty((lanes,), device=dev, dtype=torch.uint8)
                        out_d = torch.empty((lanes,), device=dev, dtype=torch.uint8)
                        dummy_f = pos
                        ptrs = [t_list[i] if i < len(t_list) else dummy_f for i in range(8)]
                        ns = [n_list[i] if i < len(n_list) else 1 for i in range(8)]
                        bkts = [b_list[i] if i < len(b_list) else -1 for i in range(8)]
                        has_dyn = dynamics_valid is not None
                        dyn_arg = dynamics_valid.view(torch.uint8).reshape(lanes).contiguous() if has_dyn else out_p
                        has_tppv = tppv_t is not None
                        tppv_arg = tppv_t if has_tppv else out_p
                        n_tppv = int(tppv_t.numel() // lanes) if has_tppv else 1
                        max_n = max(ns + ([n_tppv] if has_tppv else [1]))
                        tile = min(1024, triton.next_power_of_2(max(max_n, 16)))
                        if (
                            len(t_list) >= 1
                            and should_use_native_cann()
                            and launch_k13c_val_masks_ac(
                                t_list, b_list, dyn_arg, tppv_arg, out_p, out_c, out_d,
                                has_dyn=has_dyn, has_tppv=has_tppv,
                            )
                        ):
                            hits["k13c_ac"] = hits.get("k13c_ac", 0) + 1
                        else:
                            _k13c_val_masks_kernel[(lanes,)](
                                ptrs[0], ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[5], ptrs[6], ptrs[7],
                                dyn_arg, tppv_arg,
                                out_p, out_c, out_d,
                                N0=ns[0], N1=ns[1], N2=ns[2], N3=ns[3],
                                N4=ns[4], N5=ns[5], N6=ns[6], N7=ns[7],
                                B0=bkts[0], B1=bkts[1], B2=bkts[2], B3=bkts[3],
                                B4=bkts[4], B5=bkts[5], B6=bkts[6], B7=bkts[7],
                                HAS_DYN=has_dyn, HAS_TPPV=has_tppv, N_TPPV=n_tppv,
                                TILE=tile,
                                enable_fp_fusion=False,
                            )
                        hits["k13c"] += 1
                        return {
                            "path_valid": out_p.view(torch.bool),
                            "collision_valid": out_c.view(torch.bool),
                            "limits_and_dynamics_valid": out_d.view(torch.bool),
                        }
                return orig_val_masks(metrics, dynamics_valid)

            stk.enter_context(patch.object(st_mod, "trajectory_validation_masks", k13c_validation_masks))
            for _m in list(sys.modules.values()):
                if _m is not None and getattr(_m, "trajectory_validation_masks", None) is orig_val_masks:
                    stk.enter_context(patch.object(_m, "trajectory_validation_masks", k13c_validation_masks))

        # -----------------------------------------------------------------
        # K14a: Adaptive-BC Packed Zero-Inner-Sync Octree Pre-Pruner
        # -----------------------------------------------------------------
        if enable_k14 and "k14a" not in disabled:
            try:
                import npu_octree_probe as nop
            except ImportError:
                nop = None
            if nop is not None and hasattr(nop, "NPUOctree3State"):
                orig_oct_prune = nop.NPUOctree3State.prune_candidates

                def k14a_prune_candidates(
                    self_oct, sph_xyz_sbh, radii, smask_i32, B, H, S, out_prune_i32=None,
                ):
                    if sph_xyz_sbh.device.type == "npu" and B >= 32 and H <= 64:
                        if out_prune_i32 is None:
                            out_prune_i32 = torch.empty((B,), device=self_oct.device, dtype=torch.int32)
                        use_mask = smask_i32 is not None
                        sm = smask_i32 if use_mask else radii.view(torch.int32)
                        bh_blk = triton.next_power_of_2(max(H, 16))
                        bc = 8 if B >= 192 else (4 if B >= 96 else 2)
                        while bc > 1 and (bc * bh_blk) > 512:
                            bc //= 2
                        if should_use_native_cann() and launch_k14a_octree_prune_ac(
                            sph_xyz_sbh, radii, sm, self_oct.full_layer32, out_prune_i32,
                            b=B, h=H, s=S, use_mask=use_mask,
                        ):
                            hits["k14a_oct_ac"] = hits.get("k14a_oct_ac", 0) + 1
                        else:
                            _k14a_octree_prune_packed_kernel[(triton.cdiv(B, bc),)](
                                sph_xyz_sbh, radii, sm, self_oct.full_layer32, out_prune_i32,
                                B, H=H, S=S, USE_MASK=use_mask, BC=bc, BH=bh_blk,
                            )
                        hits["k14a_oct"] += 1
                        return out_prune_i32
                    return orig_oct_prune(self_oct, sph_xyz_sbh, radii, smask_i32, B, H, S, out_prune_i32)

                stk.enter_context(patch.object(nop.NPUOctree3State, "prune_candidates", k14a_prune_candidates))

        # -----------------------------------------------------------------
        # K14b: Fused ToolPoseCost.get_convergence_errors (12 ops -> 1)
        # -----------------------------------------------------------------
        if enable_k14 and "k14b" not in disabled:
            import curobo._src.cost.cost_tool_pose as ctp_mod
            orig_tp_conv = ctp_mod.ToolPoseCost.get_convergence_errors

            def k14b_get_convergence_errors(self_tp, position_error, rotation_error):
                if (
                    position_error.device.type == "npu"
                    and position_error.dtype == torch.float32
                    and rotation_error.dtype == torch.float32
                    and position_error.ndim == 3
                    and rotation_error.shape == position_error.shape
                ):
                    b, h, n_l = position_error.shape
                    if 1 <= n_l <= 8 and h <= 512:
                        counts = (
                            self_tp._reference_counts
                            if self_tp._reference_progress is not None
                            else self_tp._evaluation_counts
                        )
                        criteria = self_tp._stacked_tool_pose_criteria
                        if counts is not None and counts.numel() == b and criteria is not None:
                            out_p = torch.empty_like(position_error)
                            out_r = torch.empty_like(rotation_error)
                            tile_h = min(64, triton.next_power_of_2(max(h, 16)))
                            pe_c = position_error.contiguous()
                            re_c = rotation_error.contiguous()
                            cnt_c = counts.reshape(b).contiguous()
                            tt_c = criteria.terminal_tolerance.contiguous()
                            pt_c = criteria.path_tolerance.contiguous()
                            if should_use_native_cann() and launch_k14b_tool_pose_conv_err_ac(
                                pe_c, re_c, cnt_c, tt_c, pt_c, out_p, out_r
                            ):
                                hits["k14b_tpc_ac"] = hits.get("k14b_tpc_ac", 0) + 1
                            else:
                                _k14b_tool_pose_conv_err_kernel[(b, triton.cdiv(h, tile_h))](
                                    pe_c, re_c, cnt_c, tt_c, pt_c,
                                    out_p, out_r,
                                    b, H=h, L=n_l, TILE_H=tile_h,
                                    enable_fp_fusion=False,
                                )
                            hits["k14b_tpc"] += 1
                            return out_p, out_r
                return orig_tp_conv(self_tp, position_error, rotation_error)

            stk.enter_context(patch.object(ctp_mod.ToolPoseCost, "get_convergence_errors", k14b_get_convergence_errors))

        # -----------------------------------------------------------------
        # K14c: Fused L2DistFunction.forward (14 ops -> 1, enable_fp_fusion=False)
        # -----------------------------------------------------------------
        if enable_k14 and "k14c" not in disabled:
            import curobo._src.cost.wp_torch_cspace_dist as wcd_mod
            orig_l2_fwd = wcd_mod.L2DistFunction.forward

            def k14c_l2_forward(
                ctx, pos, target, target_idx, weight,
                terminal_dof_weight, non_terminal_dof_weight,
                out_cost_dof, out_gp, use_grad_input=False,
            ):
                if pos.device.type == "npu" and pos.dtype == torch.float32 and pos.ndim == 3:
                    b, h, dof = pos.shape
                    if 1 <= h <= 32 and 1 <= dof <= 64:
                        tile_d = triton.next_power_of_2(max(dof, 8))
                        tile_b = 32 if (b >= 32 and tile_d <= 16) else (16 if tile_d <= 32 else 8)
                        out_sum = torch.empty((b, h), device=pos.device, dtype=torch.float32)
                        old_c = out_cost_dof.reshape(b, h, dof)
                        grad_buf = out_gp.reshape(b, h, dof)
                        write_g = bool(pos.requires_grad)
                        if old_c.is_contiguous() and grad_buf.is_contiguous():
                            pos_c = pos.detach().contiguous()
                            tgt_c = target.reshape(-1, dof).contiguous()
                            tidx_c = target_idx.reshape(b).contiguous()
                            w_c = weight.reshape(-1).contiguous()
                            tw_c = terminal_dof_weight.reshape(-1)[:dof].contiguous()
                            rw_c = non_terminal_dof_weight.reshape(-1)[:dof].contiguous()
                            if should_use_native_cann() and launch_k14c_l2_dist_ac(
                                pos_c, tgt_c, tidx_c, w_c, tw_c, rw_c,
                                old_c, grad_buf, out_sum, write_grad=write_g,
                            ):
                                hits["k14c_l2_ac"] = hits.get("k14c_l2_ac", 0) + 1
                            else:
                                _k14c_l2_dist_kernel[(triton.cdiv(b, tile_b),)](
                                    pos_c, tgt_c, tidx_c, w_c, tw_c, rw_c,
                                    old_c, grad_buf, out_sum,
                                    b, H=h, D=dof, TILE_B=tile_b, TILE_D=tile_d,
                                    WRITE_GRAD=write_g, enable_fp_fusion=False,
                                )
                            ctx.save_for_backward(grad_buf)
                            ctx.use_grad_input = use_grad_input
                            hits["k14c_l2"] += 1
                            return out_sum
                return orig_l2_fwd(
                    ctx, pos, target, target_idx, weight,
                    terminal_dof_weight, non_terminal_dof_weight,
                    out_cost_dof, out_gp, use_grad_input,
                )

            stk.enter_context(patch.object(wcd_mod.L2DistFunction, "forward", staticmethod(k14c_l2_forward)))

        # -----------------------------------------------------------------
        # K14d-sc: Fused SelfCollisionCost convert_to_binary (4 ops -> 1)
        # -----------------------------------------------------------------
        if enable_k14 and "k14d" not in disabled:
            import curobo._src.cost.cost_self_collision as csc_mod
            orig_sc_fwd = csc_mod.SelfCollisionCost.forward

            def k14d_sc_forward(self_sc, robot_spheres):
                if getattr(self_sc.config, "convert_to_binary", False) and robot_spheres.device.type == "npu":
                    self_sc.config.convert_to_binary = False
                    try:
                        dist = orig_sc_fwd(self_sc, robot_spheres)
                    finally:
                        self_sc.config.convert_to_binary = True
                    if dist.dtype == torch.float32 and dist.is_contiguous():
                        n_el = int(dist.numel())
                        out_b = torch.empty_like(dist)
                        blk = 256 if n_el >= 256 else 64
                        if _use_ac_micro() and launch_k14d_sc_binary_ac(dist, out_b):
                            hits["k14d_scb_ac"] = hits.get("k14d_scb_ac", 0) + 1
                        else:
                            _k14d_sc_binary_kernel[(triton.cdiv(n_el, blk),)](dist, out_b, n_el, BLOCK=blk)
                        hits["k14d_scb"] += 1
                        return out_b
                    dist = torch.clamp(dist, max=1.0)
                    return torch.where(dist > 0, dist + 1.0, dist)
                return orig_sc_fwd(self_sc, robot_spheres)

            stk.enter_context(patch.object(csc_mod.SelfCollisionCost, "forward", k14d_sc_forward))

        # -----------------------------------------------------------------
        # K14f: Persistent 56-Core Static Cuboid Collision (BN=512, exact=True)
        # -----------------------------------------------------------------
        if enable_k14 and "k14f" not in disabled:
            import triton_v2_cuboid as tvc_st
            orig_static_2d = getattr(tvc_st, "_v2_cuboid_static_sbh_soa_2d_kernel", None)
            if orig_static_2d is not None:
                class _K14fStaticPersist56Proxy:
                    def __getitem__(self, grid):
                        def _launch(*args, **kwargs):
                            if (
                                (not kwargs.get("COMPUTE_GRAD", True))
                                and len(args) >= 13
                            ):
                                b_arg = int(args[11])
                                h_arg = int(kwargs.get("H", 1))
                                s_arg = int(kwargs.get("S", 1))
                                o_arg = int(kwargs.get("O", 1))
                                bh_arg = b_arg * h_arg
                                if bh_arg >= 320 and s_arg <= 1024:
                                    if (
                                        0 < o_arg <= 256
                                        and should_use_native_cann_fallback_only()
                                        and launch_g1_cuboid_static_hoist_ac(
                                            args[0], args[1], args[2], args[3], args[4],
                                            args[5], args[6], args[7], args[8], args[9], args[10],
                                            b=b_arg, mask_rows=int(args[12]),
                                            h=h_arg, s=s_arg, o=o_arg,
                                            ks=1, sum_in_blk=False,
                                            use_mask=bool(kwargs.get("USE_MASK", False)),
                                            mask_scalar=bool(kwargs.get("MASK_SCALAR", True)),
                                            compute_grad=False,
                                        )
                                    ):
                                        hits["k14f_st"] += 1
                                        hits["k14f_st_ac"] = hits.get("k14f_st_ac", 0) + 1
                                        return None
                                    bn = 512 if bh_arg >= 512 else 256
                                    _k14f_cuboid_static_persist56_kernel[(56,)](
                                        args[0], args[1], args[2], args[3], args[4],
                                        args[5], args[6], args[7], args[8], args[9],
                                        b_arg, int(args[12]),
                                        H=h_arg, S=s_arg, O=o_arg,
                                        N_BH_BLKS=triton.cdiv(bh_arg, bn), N_CORES=56,
                                        USE_MASK=bool(kwargs.get("USE_MASK", False)),
                                        MASK_SCALAR=bool(kwargs.get("MASK_SCALAR", True)),
                                        BLOCK_N=bn,
                                        enable_fp_fusion=True,
                                    )
                                    hits["k14f_st"] += 1
                                    return None
                            return orig_static_2d[grid](*args, **kwargs)
                        return _launch

                stk.enter_context(patch.object(tvc_st, "_v2_cuboid_static_sbh_soa_2d_kernel", _K14fStaticPersist56Proxy()))

        yield hits
