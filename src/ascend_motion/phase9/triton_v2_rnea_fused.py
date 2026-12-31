"""Stream B Target 2: Single-Kernel Fused SoA Reverse-Mode RNEA Backward (eliminates bwd_p1->fbar->bwd_p2 GM round-trip & duplicate trig loads)."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

from triton_v2_rnea import (
    _ft_code,
    _is_zero_sym,
    _sym_mul,
    _sym_add,
    _sym_sub,
    _sym_to_vec,
    _link_R_p_syms,
    _emit_xv_sym,
    _emit_xtf_sym,
)

_FUSED_BWD_CACHE = {}

def make_fused_bwd_kernel(parents, kinds, joints, fixed_np, offset_np, n_dof):
    n_links = len(parents)
    ft_pat = tuple(_ft_code(fixed_np[k, r, c]) for k in range(n_links) for r in range(3) for c in range(4))
    off_pat = tuple((_ft_code(offset_np[k, 0]), 0 if abs(float(offset_np[k, 1])) < 1e-12 else 2) for k in range(n_links))
    key_bytes = repr((tuple(parents), tuple(kinds), tuple(joints), n_dof, ft_pat, off_pat)).encode() + b"sb_fused_bwd_v1"
    sig = hashlib.sha256(key_bytes).hexdigest()[:16]
    if sig in _FUSED_BWD_CACHE:
        return _FUSED_BWD_CACHE[sig]

    children = [[] for _ in range(n_links)]
    for k in range(n_links):
        p = int(parents[k])
        if k > 0 and 0 <= p < k:
            children[p].append(k)
    has_j = [(int(kinds[k]) >= 0 and int(joints[k]) >= 0) for k in range(n_links)]
    s_idx_of = [((int(kinds[k]) - 3) if int(kinds[k]) >= 3 else (int(kinds[k]) + 3)) if has_j[k] else -1 for k in range(n_links)]
    has_j_anc = [False] * n_links
    for k in range(n_links):
        p = int(parents[k])
        has_j_anc[k] = (p >= 0) and (has_j[p] or has_j_anc[p])

    need_v_cache = [not (k == 0 and not has_j[0]) for k in range(n_links)]
    need_a_cache = [any(has_j[c] for c in children[k]) and not (k == 0 and not has_j[0]) for k in range(n_links)]
    need_f_cache = [has_j[k] and has_j_anc[k] for k in range(n_links)]

    def _pad8(lst):
        while len(lst) % 8 != 0:
            lst.append(None)

    trig_items = []
    trig_bwd_vars = {}
    for k in range(n_links):
        if has_j[k]:
            if int(kinds[k]) >= 3:
                trig_bwd_vars[k] = (f"ca_{k}", f"sa_{k}")
                trig_items.append(("trig_c", k, 0, f"ca_{k}"))
                trig_items.append(("trig_s", k, 1, f"sa_{k}"))
            else:
                trig_bwd_vars[k] = (f"qe_{k}",)
                trig_items.append(("trig_q", k, 0, f"qe_{k}"))
    _pad8(trig_items)

    f_items = []
    for k in range(n_links):
        if need_f_cache[k]:
            for ci in range(6):
                f_items.append(("f", k, ci, f"cf{k}_{ci}"))
    _pad8(f_items)

    va_items = []
    for k in range(n_links):
        if need_v_cache[k]:
            for ci in range(6):
                va_items.append(("v", k, ci, f"cv{k}_{ci}"))
    for k in range(n_links):
        if need_a_cache[k]:
            for ci in range(6):
                va_items.append(("a", k, ci, f"ca{k}_{ci}"))
    _pad8(va_items)

    trig_off = 0
    va_off = len(trig_items) + len(f_items)
    cache_items = trig_items + f_items + va_items
    cache_pad = max(len(cache_items), 8)
    ch_of = {(it[0], it[1], it[2]): ci_idx for ci_idx, it in enumerate(cache_items) if it is not None}

    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        "def _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, w0, w1, w2, v0, v1, v2):",
        "    h0 = v0 + (w1 * cz - w2 * cy)",
        "    h1 = v1 + (w2 * cx - w0 * cz)",
        "    h2 = v2 + (w0 * cy - w1 * cx)",
        "    fl0 = m * h0; fl1 = m * h1; fl2 = m * h2",
        "    fa0 = (ixx * w0 + ixy * w1 + ixz * w2) + m * (cy * h2 - cz * h1)",
        "    fa1 = (ixy * w0 + iyy * w1 + iyz * w2) + m * (cz * h0 - cx * h2)",
        "    fa2 = (ixz * w0 + iyz * w1 + izz * w2) + m * (cx * h1 - cy * h0)",
        "    return fa0, fa1, fa2, fl0, fl1, fl2",
        "",
        "@triton.jit",
        "def _crf(w0, w1, w2, v0, v1, v2, n0, n1, n2, f0, f1, f2):",
        "    o0 = (w1 * n2 - w2 * n1) + (v1 * f2 - v2 * f1)",
        "    o1 = (w2 * n0 - w0 * n2) + (v2 * f0 - v0 * f2)",
        "    o2 = (w0 * n1 - w1 * n0) + (v0 * f1 - v1 * f0)",
        "    o3 = w1 * f2 - w2 * f1",
        "    o4 = w2 * f0 - w0 * f2",
        "    o5 = w0 * f1 - w1 * f0",
        "    return o0, o1, o2, o3, o4, o5",
        "",
        "@triton.jit",
        "def _crm(aw0, aw1, aw2, av0, av1, av2, bw0, bw1, bw2, bv0, bv1, bv2):",
        "    o0 = aw1 * bw2 - aw2 * bw1",
        "    o1 = aw2 * bw0 - aw0 * bw2",
        "    o2 = aw0 * bw1 - aw1 * bw0",
        "    o3 = (av1 * bw2 - av2 * bw1) + (aw1 * bv2 - aw2 * bv1)",
        "    o4 = (av2 * bw0 - av0 * bw2) + (aw2 * bv0 - aw0 * bv2)",
        "    o5 = (av0 * bw1 - av1 * bw0) + (aw0 * bv1 - aw1 * bv0)",
        "    return o0, o1, o2, o3, o4, o5",
        "",
        "@triton.jit",
        "def rnea_bwd_fused_kernel(",
        "    gtau_ptr, qd_ptr, cache_bt_ptr,",
        "    ft_ptr, off_ptr, mcom_ptr, iner_ptr, grav_ptr,",
        "    gq_ptr, gqd_ptr, gqdd_ptr,",
        "    N, BLOCK_N: tl.constexpr,",
        "):",
        "    pid = tl.program_id(0)",
        "    lane = tl.arange(0, BLOCK_N)",
        "    idx = pid * BLOCK_N + lane",
        "    mask = idx < N",
        "    r8 = tl.arange(0, 8)[:, None]",
        "    c_ln = lane[None, :]",
        "    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)",
        f"    cbase = pid * ({cache_pad} * BLOCK_N)",
        "    g0 = z0 + tl.load(grav_ptr + 0); g1 = z0 + tl.load(grav_ptr + 1); g2 = z0 + tl.load(grav_ptr + 2)",
        "    g3 = z0 + tl.load(grav_ptr + 3); g4 = z0 + tl.load(grav_ptr + 4); g5 = z0 + tl.load(grav_ptr + 5)",
    ]

    def emit(s):
        lines.append("    " + s)

    # Phase 1: unpack trig + f (1D if small BLOCK_N else 2D)
    for g0 in range(trig_off, va_off, 8):
        grp = cache_items[g0 : g0 + 8]
        emit(f"ct_{g0} = tl.reshape(tl.load(cache_bt_ptr + cbase + ({g0} + r8) * BLOCK_N + c_ln), (8 * BLOCK_N,))")
        for j_sub, item in enumerate(grp):
            if item is not None:
                emit(f"{item[3]} = tl.gather(ct_{g0}, {j_sub} * BLOCK_N + lane, 0)")

    for j in range(n_dof):
        emit(f"gt_j{j} = tl.load(gtau_ptr + {j} * N + idx, mask=mask, other=0.0)")

    fb_syms = [None] * n_links
    rp_saved = [None] * n_links
    gq1_acc = {j: [] for j in range(n_dof)}
    loaded_ft = {}

    for k in range(n_links):
        p = int(parents[k])
        knd = int(kinds[k])
        jnt = int(joints[k])
        mlt_code = _ft_code(offset_np[k, 0])
        ms = 1.0
        if has_j[k]:
            if mlt_code == -1:
                ms = -1.0
            elif mlt_code != 1:
                emit(f"mlt_p1_{k} = tl.load(off_ptr + {k * 2 + 0})")
                ms = f"mlt_p1_{k}"

        ca_v = sa_v = qe_v = None
        if has_j[k] and p >= 0:
            if knd >= 3:
                ca_v, sa_v = trig_bwd_vars[k]
            else:
                (qe_v,) = trig_bwd_vars[k]
        Rk, pk = _link_R_p_syms(k, knd, has_j[k] and p >= 0, fixed_np[k], ca_v, sa_v, qe_v, emit, loaded_ft)
        for r in range(3):
            for cc in range(3):
                if not isinstance(Rk[r][cc], (int, float)):
                    nm = f"Rp_{k}_{r}{cc}"; emit(f"{nm} = {Rk[r][cc]}"); Rk[r][cc] = nm
            if not isinstance(pk[r], (int, float)):
                nm = f"Pp_{k}_{r}"; emit(f"{nm} = {pk[r]}"); pk[r] = nm
        rp_saved[k] = (Rk, pk)

        xk = [0.0] * 6 if (p < 0 or not has_j_anc[k]) else _emit_xv_sym(emit, f"xb{k}", Rk, pk, fb_syms[p])
        if has_j[k]:
            si = s_idx_of[k]
            if need_f_cache[k]:
                x0, x1, x2, x3, x4, x5 = xk
                f0, f1, f2, f3, f4, f5 = [f"cf{k}_{ci}" for ci in range(6)]
                if si == 0:
                    dv = _sym_add([_sym_sub(_sym_mul(x2, f1), _sym_mul(x1, f2)), _sym_sub(_sym_mul(x5, f4), _sym_mul(x4, f5))])
                elif si == 1:
                    dv = _sym_add([_sym_sub(_sym_mul(x0, f2), _sym_mul(x2, f0)), _sym_sub(_sym_mul(x3, f5), _sym_mul(x5, f3))])
                elif si == 2:
                    dv = _sym_add([_sym_sub(_sym_mul(x1, f0), _sym_mul(x0, f1)), _sym_sub(_sym_mul(x4, f3), _sym_mul(x3, f4))])
                elif si == 3:
                    dv = _sym_sub(_sym_mul(x2, f4), _sym_mul(x1, f5))
                elif si == 4:
                    dv = _sym_sub(_sym_mul(x0, f5), _sym_mul(x2, f3))
                else:
                    dv = _sym_sub(_sym_mul(x1, f3), _sym_mul(x0, f4))
                if not _is_zero_sym(dv):
                    nm = f"gqp1_{k}"; emit(f"{nm} = {_sym_mul(ms, dv)}")
                    gq1_acc[jnt].append(nm)
            gt_j_sym = f"gt_j{jnt}"; nm = f"fb{k}_{si}"; emit(f"{nm} = {_sym_add([xk[si], _sym_mul(ms, gt_j_sym)])}")
            xk[si] = nm
        fb_syms[k] = xk

    # Phase 2: directly in registers! Unpack va_items in 2D [8, BLOCK_N] bursts!
    for g0 in range(va_off, len(cache_items), 8):
        grp = cache_items[g0 : g0 + 8]
        emit(f"va_{g0} = tl.reshape(tl.load(cache_bt_ptr + cbase + ({g0} + r8) * BLOCK_N + c_ln), (8 * BLOCK_N,))")
        for j_sub, item in enumerate(grp):
            if item is not None:
                emit(f"{item[3]} = tl.gather(va_{g0}, {j_sub} * BLOCK_N + lane, 0)")

    gq_acc = {j: [] for j in range(n_dof)}
    gqd_acc = {j: [] for j in range(n_dof)}
    gqdd_acc = {j: [] for j in range(n_dof)}
    ab_syms = [None] * n_links
    vb_syms = [None] * n_links
    j_count = {j: sum(1 for kk in range(n_links) if has_j[kk] and int(joints[kk]) == j) for j in range(n_dof)}

    for k in range(n_links - 1, -1, -1):
        if k == 0 and not has_j[0]:
            continue
        p = int(parents[k])
        abk = [0.0] * 6
        vbk = [0.0] * 6
        for c in children[k]:
            Rc, pc = rp_saved[c]
            pab = _emit_xtf_sym(emit, f"pab{c}", Rc, pc, ab_syms[c])
            pvb = _emit_xtf_sym(emit, f"pvb{c}", Rc, pc, vb_syms[c])
            for ci in range(6):
                e_a = _sym_add([abk[ci], pab[ci]])
                e_v = _sym_add([vbk[ci], pvb[ci]])
                if not isinstance(e_a, (int, float)):
                    nm = f"ab{k}_c{c}_{ci}"; emit(f"{nm} = {e_a}"); abk[ci] = nm
                else:
                    abk[ci] = e_a
                if not isinstance(e_v, (int, float)):
                    nm = f"vb{k}_c{c}_{ci}"; emit(f"{nm} = {e_v}"); vbk[ci] = nm
                else:
                    vbk[ci] = e_v

        fb_args = ", ".join(_sym_to_vec(fb_syms[k][ci]) for ci in range(6))
        vk_list = [f"cv{k}_{ci}" for ci in range(6)]
        vk_args = ", ".join(vk_list)
        emit(f"cx = tl.load(mcom_ptr + {k * 4 + 0}); cy = tl.load(mcom_ptr + {k * 4 + 1}); cz = tl.load(mcom_ptr + {k * 4 + 2}); m = tl.load(mcom_ptr + {k * 4 + 3})")
        emit(f"ixx = tl.load(iner_ptr + {k * 8 + 0}); iyy = tl.load(iner_ptr + {k * 8 + 1}); izz = tl.load(iner_ptr + {k * 8 + 2})")
        emit(f"ixy = tl.load(iner_ptr + {k * 8 + 3}); ixz = tl.load(iner_ptr + {k * 8 + 4}); iyz = tl.load(iner_ptr + {k * 8 + 5})")
        emit(f"ti0, ti1, ti2, ti3, ti4, ti5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, {fb_args})")
        emit(f"iv0, iv1, iv2, iv3, iv4, iv5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, {vk_args})")
        emit(f"qi0, qi1, qi2, qi3, qi4, qi5 = _crf({fb_args}, iv0, iv1, iv2, iv3, iv4, iv5)")
        emit(f"cm0, cm1, cm2, cm3, cm4, cm5 = _crm({vk_args}, {fb_args})")
        emit(f"ri0, ri1, ri2, ri3, ri4, ri5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, cm0, cm1, cm2, cm3, cm4, cm5)")

        for ci in range(6):
            nma = f"ab{k}_{ci}"; nmv = f"vb{k}_{ci}"
            ti_s = f"ti{ci}"; emit(f"{nma} = {_sym_add([abk[ci], ti_s])}")
            qi_s = f"qi{ci}"; ri_s = f"ri{ci}"; emit(f"{nmv} = {_sym_sub(_sym_sub(vbk[ci], qi_s), ri_s)}")
            abk[ci] = nma; vbk[ci] = nmv

        if has_j[k]:
            jnt = int(joints[k])
            mlt_code = _ft_code(offset_np[k, 0])
            if mlt_code == -1:
                ms = -1.0
            elif mlt_code == 1:
                ms = 1.0
            else:
                ms = f"mlt_p1_{k}"
            si = s_idx_of[k]
            emit(f"c_gqdd_{k} = {_sym_mul(ms, abk[si])}")
            a0, a1, a2, a3, a4, a5 = abk
            v0, v1, v2, v3, v4, v5 = vk_list
            if si == 0:
                fc_s = _sym_add([_sym_sub(_sym_mul(v1, a2), _sym_mul(v2, a1)), _sym_sub(_sym_mul(v4, a5), _sym_mul(v5, a4))])
            elif si == 1:
                fc_s = _sym_add([_sym_sub(_sym_mul(v2, a0), _sym_mul(v0, a2)), _sym_sub(_sym_mul(v5, a3), _sym_mul(v3, a5))])
            elif si == 2:
                fc_s = _sym_add([_sym_sub(_sym_mul(v0, a1), _sym_mul(v1, a0)), _sym_sub(_sym_mul(v3, a4), _sym_mul(v4, a3))])
            elif si == 3:
                fc_s = _sym_sub(_sym_mul(v1, a5), _sym_mul(v2, a4))
            elif si == 4:
                fc_s = _sym_sub(_sym_mul(v2, a3), _sym_mul(v0, a5))
            else:
                fc_s = _sym_sub(_sym_mul(v0, a4), _sym_mul(v1, a3))

            emit(f"qd_k = tl.load(qd_ptr + {jnt} * N + idx, mask=mask, other=0.0)")
            emit(f"qde_b = {_sym_mul(ms, chr(113)+chr(100)+chr(95)+chr(107))}")
            if si == 0:
                dv_l = [0.0, f"(-qde_b*{a2})", f"(qde_b*{a1})", 0.0, f"(-qde_b*{a5})", f"(qde_b*{a4})"]
            elif si == 1:
                dv_l = [f"(qde_b*{a2})", 0.0, f"(-qde_b*{a0})", f"(qde_b*{a5})", 0.0, f"(-qde_b*{a3})"]
            elif si == 2:
                dv_l = [f"(-qde_b*{a1})", f"(qde_b*{a0})", 0.0, f"(-qde_b*{a4})", f"(qde_b*{a3})", 0.0]
            elif si == 3:
                dv_l = [0.0, f"(-qde_b*{a5})", f"(qde_b*{a4})", 0.0, 0.0, 0.0]
            elif si == 4:
                dv_l = [f"(qde_b*{a5})", 0.0, f"(-qde_b*{a3})", 0.0, 0.0, 0.0]
            else:
                dv_l = [f"(-qde_b*{a4})", f"(qde_b*{a3})", 0.0, 0.0, 0.0, 0.0]
            for ci in range(6):
                if not _is_zero_sym(dv_l[ci]):
                    nm = f"vb{k}_d{ci}"; emit(f"{nm} = {vbk[ci]} + {dv_l[ci]}"); vbk[ci] = nm
            emit(f"c_gqd_{k} = {_sym_mul(ms, _sym_sub(vbk[si], fc_s))}")

            if p < 0:
                pa_l = ["g0", "g1", "g2", "g3", "g4", "g5"]
                pv_l = [0.0] * 6
            elif p == 0 and not has_j[0]:
                R0, p0 = rp_saved[0]
                pa_l = _emit_xv_sym(emit, f"ar0_{k}", R0, p0, ["g0", "g1", "g2", "g3", "g4", "g5"])
                pv_l = [0.0] * 6
            else:
                pa_l = [f"ca{p}_{ci}" for ci in range(6)]
                pv_l = [f"cv{p}_{ci}" for ci in range(6)]
            Rk, pk = rp_saved[k]
            xa = _emit_xv_sym(emit, f"xa{k}", Rk, pk, pa_l)
            xv = _emit_xv_sym(emit, f"xv{k}", Rk, pk, pv_l)

            def dot_s(bvec, xvec):
                b0, b1, b2, b3, b4, b5 = bvec
                x0, x1, x2, x3, x4, x5 = xvec
                if si == 0:
                    return _sym_add([_sym_sub(_sym_mul(b2, x1), _sym_mul(b1, x2)), _sym_sub(_sym_mul(b5, x4), _sym_mul(b4, x5))])
                elif si == 1:
                    return _sym_add([_sym_sub(_sym_mul(b0, x2), _sym_mul(b2, x0)), _sym_sub(_sym_mul(b3, x5), _sym_mul(b5, x3))])
                elif si == 2:
                    return _sym_add([_sym_sub(_sym_mul(b1, x0), _sym_mul(b0, x1)), _sym_sub(_sym_mul(b4, x3), _sym_mul(b3, x4))])
                elif si == 3:
                    return _sym_sub(_sym_mul(b5, x1), _sym_mul(b4, x2))
                elif si == 4:
                    return _sym_sub(_sym_mul(b3, x2), _sym_mul(b5, x0))
                else:
                    return _sym_sub(_sym_mul(b4, x0), _sym_mul(b3, x1))

            da = dot_s(abk, xa)
            dv = dot_s(vbk, xv) if p >= 0 else 0.0
            dsum = _sym_add([da, dv])
            gq_term = _sym_mul(_sym_mul(-1.0, ms), dsum) if not _is_zero_sym(dsum) else 0.0
            gqp1_sym = _sym_add(gq1_acc[jnt])

            if j_count[jnt] == 1:
                emit(f"tl.store(gq_ptr + {jnt} * N + idx, {_sym_to_vec(_sym_add([gqp1_sym, gq_term]))}, mask=mask)")
                emit(f"tl.store(gqd_ptr + {jnt} * N + idx, c_gqd_{k}, mask=mask)")
                emit(f"tl.store(gqdd_ptr + {jnt} * N + idx, c_gqdd_{k}, mask=mask)")
            else:
                if not _is_zero_sym(gq_term):
                    emit(f"c_gq_{k} = {gq_term}")
                    gq_acc[jnt].append(f"c_gq_{k}")
                gqd_acc[jnt].append(f"c_gqd_{k}")
                gqdd_acc[jnt].append(f"c_gqdd_{k}")

        ab_syms[k] = abk
        vb_syms[k] = vbk

    for j in range(n_dof):
        if j_count[j] != 1:
            emit(f"tl.store(gq_ptr + {j} * N + idx, {_sym_to_vec(_sym_add(gq1_acc[j] + gq_acc[j]))}, mask=mask)")
            emit(f"tl.store(gqd_ptr + {j} * N + idx, {_sym_to_vec(_sym_add(gqd_acc[j]))}, mask=mask)")
            emit(f"tl.store(gqdd_ptr + {j} * N + idx, {_sym_to_vec(_sym_add(gqdd_acc[j]))}, mask=mask)")

    cache_dir = Path(os.environ.get("TRITON_CACHE_DIR", "/workspace/scratch/triton_cache")) / "codegen"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"sb_rnea_fbwd_{sig}"
    mod_path = cache_dir / f"{mod_name}.py"
    src = "\n".join(lines) + "\n"
    if not mod_path.exists() or mod_path.read_text() != src:
        mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _FUSED_BWD_CACHE[sig] = mod.rnea_bwd_fused_kernel
    return mod.rnea_bwd_fused_kernel
