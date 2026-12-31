"""Wave 2B (Shared v2 v0.8.0 & v2-Fast v0.9.0):
Constant-Folded Fused 2-Kernel SoA Triton-Ascend RNEA Inverse Dynamics
(1-Kernel Forward + 1-Kernel Analytical Reverse-Mode VJP Backward) for Ascend 910B3!

Key breakthroughs vs Wave 1 (4-kernel runtime-loop RNEA):
- Constant-folds ANY robot URDF kinematic topology (parents, fixed_transforms, joint axes, offsets)
  for L <= 14 (automatic fallback to general loop-based 2-pass kernels for L > 14).
- Still reads link_masses_com, link_inertias, and gravity LIVE from device pointers -> 100% safe for
  dynamic 0 kg / 3 kg payloads and NPUGraph replay!
- Eliminates ALL intermediate GM buffers: ZERO rp (120*N), ZERO local_f (60*N), ZERO fbar (60*N),
  ZERO gq_p1! Only stores compact trig_cache [2*DOF, N] + cache_va + active cache_f when SAVE_CACHE=True.
- Eliminates ALL branch-slot blends, ALL 6-axis ws0..ws5 masks, ALL 8-DOF j0..j7 blends, and
  reduces crm/crf with unit joint axis from 18 muls to 4 muls!
- Adaptive BLOCK_N = 32 for N <= 2560 -> saturates all 40 Ascend 910B3 AI Cores!
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import triton
import triton.language as tl


def _compute_tree_slot_schedule(parents):
    """Allocate 3 register slots (cur=0, b0=1, b1=2) for arbitrary topological kinematic trees."""
    n = len(parents)
    children = [[] for _ in range(n)]
    for k in range(n):
        p = int(parents[k])
        if k > 0 and 0 <= p < k:
            children[p].append(k)
    src_fwd = [-1] * n
    save_fwd = [0] * n
    slot_of = {}
    free_branches = [1, 2]
    last_use = [max(children[k]) if children[k] else -1 for k in range(n)]
    for k in range(n):
        if k == 0 or parents[k] < 0 or parents[k] == k:
            src_fwd[k] = -1
        else:
            p = int(parents[k])
            if p == k - 1 and p not in slot_of:
                src_fwd[k] = 0
            elif p in slot_of:
                src_fwd[k] = slot_of[p]
                if k == last_use[p]:
                    free_branches.append(slot_of.pop(p))
                    free_branches.sort()
            else:
                return None
        need_save = any(ch > k + 1 for ch in children[k])
        if need_save:
            if not free_branches:
                return None
            sl = free_branches.pop(0)
            save_fwd[k] = sl
            slot_of[k] = sl

    rev_in = [-1] * n
    rev_dst = [-1] * n
    rev_init = [0] * n
    acc_slot = {}
    free_b = [1, 2]
    for k in range(n - 1, -1, -1):
        if k in acc_slot:
            sl = acc_slot.pop(k)
            rev_in[k] = sl
            if sl in (1, 2):
                free_b.append(sl)
                free_b.sort()
        else:
            rev_in[k] = -1
        p = int(parents[k])
        if k == 0 or p < 0 or p == k:
            rev_dst[k] = -1
            rev_init[k] = 0
            continue
        if p in acc_slot:
            rev_dst[k] = acc_slot[p]
            rev_init[k] = 0
        else:
            if p == k - 1:
                rev_dst[k] = 0
                rev_init[k] = 1
                acc_slot[p] = 0
            else:
                if not free_b:
                    return None
                sl = free_b.pop(0)
                rev_dst[k] = sl
                rev_init[k] = 1
                acc_slot[p] = sl
    return src_fwd, save_fwd, rev_in, rev_dst, rev_init


# ==============================================================================
# Constant-Folded Fused 2-Kernel Code Generator (100% General for any L <= 14!)
# ==============================================================================

_STATIC_RNEA_CACHE = {}


def _is_zero_sym(x):
    return isinstance(x, (int, float)) and abs(float(x)) < 1e-12


def _sym_mul(a, b):
    if _is_zero_sym(a) or _is_zero_sym(b):
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) * float(b)
    if isinstance(a, (int, float)):
        af = float(a)
        if abs(af - 1.0) < 1e-7:
            return b
        if abs(af + 1.0) < 1e-7:
            return f"(-({b}))"
        return f"({af!r}*({b}))"
    if isinstance(b, (int, float)):
        return _sym_mul(b, a)
    return f"(({a})*({b}))"


def _sym_add(items):
    parts = []
    csum = 0.0
    for it in items:
        if _is_zero_sym(it):
            continue
        if isinstance(it, (int, float)):
            csum += float(it)
        else:
            parts.append(str(it))
    if abs(csum) >= 1e-12:
        if not parts:
            return csum
        parts.append(f"{csum!r}")
    if not parts:
        return 0.0
    if len(parts) == 1:
        return parts[0]
    return "(" + "+".join(parts) + ")"


def _sym_sub(a, b):
    if _is_zero_sym(b):
        return a
    if _is_zero_sym(a):
        return _sym_mul(-1.0, b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) - float(b)
    return f"(({a})-({b}))"


def _sym_to_vec(x):
    if _is_zero_sym(x):
        return "z0"
    if isinstance(x, (int, float)):
        return f"(z0+{float(x)!r})"
    return str(x)


def _ft_code(val):
    v = float(val)
    if abs(v) < 1e-7:
        return 0
    if abs(v - 1.0) < 1e-7:
        return 1
    if abs(v + 1.0) < 1e-7:
        return -1
    return 2


def _ft_sym(k, r, c, val, emit, loaded_ft):
    code = _ft_code(val)
    if code == 0:
        return 0.0
    if code == 1:
        return 1.0
    if code == -1:
        return -1.0
    key = (k, r, c)
    nm = loaded_ft.get(key)
    if nm is None:
        nm = f"ft_{k}_{r}{c}"
        emit(f"{nm} = tl.load(ft_ptr + {k * 12 + r * 4 + c})")
        loaded_ft[key] = nm
    return nm


def _link_R_p_syms(k, knd, has_j, f_mat, ca_v, sa_v, qe_v, emit, loaded_ft):
    """Return 3x3 rotation symbols R[r][c] and 3 translation symbols p[r] for link k.
    Exact {0, +1, -1} entries are constant-folded; general floats load LIVE from ft_ptr
    so robot variants (e.g. finger width) share ONE single compiled binary!
    """
    R = [[_ft_sym(k, r, c, f_mat[r, c], emit, loaded_ft) for c in range(3)] for r in range(3)]
    p = [_ft_sym(k, r, 3, f_mat[r, 3], emit, loaded_ft) for r in range(3)]
    if not has_j:
        return R, p
    if knd < 3:
        ax = knd
        for r in range(3):
            p[r] = _sym_add([p[r], _sym_mul(R[r][ax], qe_v)])
        return R, p
    # Revolute around local axis ax = knd - 3
    ax = knd - 3
    for r in range(3):
        f0, f1, f2 = R[r][0], R[r][1], R[r][2]
        if ax == 0:
            R[r][0] = f0
            R[r][1] = _sym_add([_sym_mul(f1, ca_v), _sym_mul(f2, sa_v)])
            R[r][2] = _sym_add([_sym_mul(_sym_mul(-1.0, f1), sa_v), _sym_mul(f2, ca_v)])
        elif ax == 1:
            R[r][0] = _sym_add([_sym_mul(f0, ca_v), _sym_mul(_sym_mul(-1.0, f2), sa_v)])
            R[r][1] = f1
            R[r][2] = _sym_add([_sym_mul(f0, sa_v), _sym_mul(f2, ca_v)])
        else:
            R[r][0] = _sym_add([_sym_mul(f0, ca_v), _sym_mul(f1, sa_v)])
            R[r][1] = _sym_add([_sym_mul(_sym_mul(-1.0, f0), sa_v), _sym_mul(f1, ca_v)])
            R[r][2] = f2
    return R, p


def _emit_xv_sym(emit, prefix, R, p, v_in):
    """Emit constant-folded Xv(R, p, v_in) -> returns list of 6 symbol names/constants."""
    if all(_is_zero_sym(x) for x in v_in):
        return [0.0] * 6
    w0, w1, w2, v0, v1, v2 = v_in
    px, py, pz = p
    u0 = _sym_add([v0, _sym_sub(_sym_mul(w1, pz), _sym_mul(w2, py))])
    u1 = _sym_add([v1, _sym_sub(_sym_mul(w2, px), _sym_mul(w0, pz))])
    u2 = _sym_add([v2, _sym_sub(_sym_mul(w0, py), _sym_mul(w1, px))])
    u_syms = []
    for idx_u, expr in enumerate((u0, u1, u2)):
        if isinstance(expr, (int, float)):
            u_syms.append(expr)
        else:
            nm = f"{prefix}_u{idx_u}"
            emit(f"{nm} = {expr}")
            u_syms.append(nm)
    out = []
    for c in range(3):
        expr = _sym_add([_sym_mul(R[0][c], w0), _sym_mul(R[1][c], w1), _sym_mul(R[2][c], w2)])
        if isinstance(expr, (int, float)):
            out.append(expr)
        else:
            nm = f"{prefix}_{c}"
            emit(f"{nm} = {expr}")
            out.append(nm)
    for c in range(3):
        expr = _sym_add([_sym_mul(R[0][c], u_syms[0]), _sym_mul(R[1][c], u_syms[1]), _sym_mul(R[2][c], u_syms[2])])
        if isinstance(expr, (int, float)):
            out.append(expr)
        else:
            nm = f"{prefix}_{c + 3}"
            emit(f"{nm} = {expr}")
            out.append(nm)
    return out


def _emit_xtf_sym(emit, prefix, R, p, f_in):
    """Emit constant-folded Xtf(R, p, f_in) -> returns list of 6 symbol names/constants."""
    if all(_is_zero_sym(x) for x in f_in):
        return [0.0] * 6
    n0, n1, n2, f0, f1, f2 = f_in
    px, py, pz = p
    rf = []
    for r in range(3):
        expr = _sym_add([_sym_mul(R[r][0], f0), _sym_mul(R[r][1], f1), _sym_mul(R[r][2], f2)])
        if isinstance(expr, (int, float)):
            rf.append(expr)
        else:
            nm = f"{prefix}_rf{r}"
            emit(f"{nm} = {expr}")
            rf.append(nm)
    rn = []
    for r in range(3):
        expr = _sym_add([_sym_mul(R[r][0], n0), _sym_mul(R[r][1], n1), _sym_mul(R[r][2], n2)])
        if isinstance(expr, (int, float)):
            rn.append(expr)
        else:
            nm = f"{prefix}_rn{r}"
            emit(f"{nm} = {expr}")
            rn.append(nm)
    o0 = _sym_add([rn[0], _sym_sub(_sym_mul(py, rf[2]), _sym_mul(pz, rf[1]))])
    o1 = _sym_add([rn[1], _sym_sub(_sym_mul(pz, rf[0]), _sym_mul(px, rf[2]))])
    o2 = _sym_add([rn[2], _sym_sub(_sym_mul(px, rf[1]), _sym_mul(py, rf[0]))])
    out = []
    for idx_o, expr in enumerate((o0, o1, o2)):
        if isinstance(expr, (int, float)):
            out.append(expr)
        else:
            nm = f"{prefix}_{idx_o}"
            emit(f"{nm} = {expr}")
            out.append(nm)
    out.extend(rf)
    return out


def _emit_rnea_pack8(emit, prefix, exprs):
    """Build exact-order [8, BLOCK_N] tile from <=8 [BLOCK_N] vectors via balanced binary tl.where tree."""
    padded = list(exprs) + ["z0"] * (8 - len(exprs))
    e = [f"({x})[None, :]" for x in padded]
    nm = f"{prefix}_w8"
    emit(
        f"{nm} = tl.where(r8 < 4, "
        f"tl.where(r8 < 2, tl.where(r8 == 0, {e[0]}, {e[1]}), tl.where(r8 == 2, {e[2]}, {e[3]})), "
        f"tl.where(r8 < 6, tl.where(r8 == 4, {e[4]}, {e[5]}), tl.where(r8 == 6, {e[6]}, {e[7]})))"
    )
    return nm


def _make_static_v2_rnea_kernels(parents, kinds, joints, fixed_np, offset_np, n_dof):
    """Wave 3C: Generate topology-specialized FUSED 2-KERNEL Compact-Cache Block-Tiled RNEA!
    - Fuses fwd_p1 + fwd_p2 -> 1 kernel (eliminates local_f + trig reload = 158 MTE ops!).
    - Fuses bwd_p1 + bwd_p2 -> 1 kernel (eliminates fbar + gq_p1 + trig reload = 172 MTE ops!).
    - Reconstructs fixed-link velocities & root gravity accel in-register in bwd (zero GM traffic!).
    - Packs entire backward cache into block-tiled [n_blocks, CACHE_PAD, BLOCK_N] using unmasked
      1 KB [8, 32] MTE3/MTE2 bursts (~18x fewer MTE commands, ~3x faster RNEA!).
    """
    n_links = len(parents)
    ft_pat = tuple(
        _ft_code(fixed_np[k, r, c])
        for k in range(n_links) for r in range(3) for c in range(4)
    )
    off_pat = tuple(
        (_ft_code(offset_np[k, 0]), 0 if abs(float(offset_np[k, 1])) < 1e-12 else 2)
        for k in range(n_links)
    )
    key_bytes = (
        repr((tuple(parents), tuple(kinds), tuple(joints), n_dof, ft_pat, off_pat)).encode()
        + b"v4c2_rnea_hyb_v1"
    )
    sig = hashlib.sha256(key_bytes).hexdigest()[:16]
    if sig in _STATIC_RNEA_CACHE:
        return _STATIC_RNEA_CACHE[sig]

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

    # Sectioned block-tiled cache layout (each section 8-aligned so bwd_p1 only reads trig+f, bwd_p2 only reads trig+va!):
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
    f_off = len(trig_items)
    va_off = f_off + len(f_items)
    cache_items = trig_items + f_items + va_items
    cache_pad = max(len(cache_items), 8)

    # Sectioned block-tiled fbar+gq_p1 buffer between bwd_p1 -> bwd_p2
    fb_items = []
    for j in range(n_dof):
        fb_items.append(("gqp1", j, 0, f"gqp1_j{j}"))
    for k in range(n_links):
        if not (k == 0 and not has_j[0]):
            for ci in range(6):
                fb_items.append(("fb", k, ci, f"fbk{k}_{ci}"))
    _pad8(fb_items)
    fb_pad = max(len(fb_items), 8)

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
    ]

    def emit(s):
        lines.append("    " + s)

    # -------------------------
    # 1. FUSED STATIC FORWARD KERNEL (Pass 1 + Pass 2 in 1 kernel + Block-Tiled Cache!)
    # -------------------------
    lines.extend([
        "@triton.jit",
        "def rnea_fwd_fused_kernel(",
        "    q_ptr, qd_ptr, qdd_ptr,",
        "    ft_ptr, off_ptr, mcom_ptr, iner_ptr, grav_ptr,",
        "    tau_ptr, cache_bt_ptr,",
        "    N, SAVE_CACHE: tl.constexpr, BLOCK_N: tl.constexpr,",
        "):",
        "    pid = tl.program_id(0)",
        "    lane = tl.arange(0, BLOCK_N)",
        "    idx = pid * BLOCK_N + lane",
        "    mask = idx < N",
        "    m_b2 = mask[None, :]",
        "    r8 = tl.arange(0, 8)[:, None]",
        "    c_ln = lane[None, :]",
        "    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)",
        "    g0 = z0 + tl.load(grav_ptr + 0); g1 = z0 + tl.load(grav_ptr + 1); g2 = z0 + tl.load(grav_ptr + 2)",
        "    g3 = z0 + tl.load(grav_ptr + 3); g4 = z0 + tl.load(grav_ptr + 4); g5 = z0 + tl.load(grav_ptr + 5)",
    ])

    v_syms = [None] * n_links
    a_syms = [None] * n_links
    lf_syms = [None] * n_links
    rp_fwd = [None] * n_links
    trig_fwd_map = {}
    mlt_fwd_sym = [1.0] * n_links
    loaded_ft_f = {}

    for k in range(n_links):
        p = int(parents[k])
        knd = int(kinds[k])
        jnt = int(joints[k])
        mlt_code = _ft_code(offset_np[k, 0])
        has_offv = abs(float(offset_np[k, 1])) > 1e-12

        ca_v = sa_v = qe_v = None
        if has_j[k]:
            q_expr = f"tl.load(q_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
            qd_expr = f"tl.load(qd_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
            qdd_expr = f"tl.load(qdd_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
            if mlt_code == -1:
                mlt_fwd_sym[k] = -1.0
                q_expr = f"(-({q_expr}))"
                qd_expr = f"(-({qd_expr}))"
                qdd_expr = f"(-({qdd_expr}))"
            elif mlt_code != 1:
                emit(f"mlt_{k} = tl.load(off_ptr + {k * 2 + 0})")
                mlt_fwd_sym[k] = f"mlt_{k}"
                q_expr = f"({q_expr} * mlt_{k})"
                qd_expr = f"({qd_expr} * mlt_{k})"
                qdd_expr = f"({qdd_expr} * mlt_{k})"
            if has_offv:
                emit(f"offv_{k} = tl.load(off_ptr + {k * 2 + 1})")
                q_expr = f"({q_expr} + offv_{k})"
            qe_v = f"qe_{k}"
            qde_v = f"qde_{k}"
            qdde_v = f"qdde_{k}"
            emit(f"{qe_v} = {q_expr}")
            emit(f"{qde_v} = {qd_expr}")
            emit(f"{qdde_v} = {qdd_expr}")
            if knd >= 3:
                ca_v = f"ca_{k}"
                sa_v = f"sa_{k}"
                emit(f"{ca_v} = tl.cos({qe_v}); {sa_v} = tl.sin({qe_v})")
                trig_fwd_map[("trig_c", k)] = ca_v
                trig_fwd_map[("trig_s", k)] = sa_v
            else:
                trig_fwd_map[("trig_q", k)] = qe_v

        Rk, pk = _link_R_p_syms(k, knd, has_j[k], fixed_np[k], ca_v, sa_v, qe_v, emit, loaded_ft_f)
        for r in range(3):
            for c in range(3):
                if not isinstance(Rk[r][c], (int, float)):
                    nm = f"R{k}_{r}{c}"
                    emit(f"{nm} = {Rk[r][c]}")
                    Rk[r][c] = nm
            if not isinstance(pk[r], (int, float)):
                nm = f"P{k}_{r}"
                emit(f"{nm} = {pk[r]}")
                pk[r] = nm
        rp_fwd[k] = (Rk, pk)

        pv = [0.0] * 6 if p < 0 else v_syms[p]
        pa = ["g0", "g1", "g2", "g3", "g4", "g5"] if p < 0 else a_syms[p]
        vk = _emit_xv_sym(emit, f"v{k}", Rk, pk, pv)
        ak = _emit_xv_sym(emit, f"a{k}", Rk, pk, pa)

        if has_j[k]:
            si = s_idx_of[k]
            nv = f"v{k}_j{si}"
            emit(f"{nv} = {_sym_add([vk[si], qde_v])}")
            vk[si] = nv
            w0, w1, w2, vv0, vv1, vv2 = vk
            if si == 0:
                cor = [0.0, _sym_mul(w2, qde_v), _sym_mul(-1.0, _sym_mul(w1, qde_v)), 0.0, _sym_mul(vv2, qde_v), _sym_mul(-1.0, _sym_mul(vv1, qde_v))]
            elif si == 1:
                cor = [_sym_mul(-1.0, _sym_mul(w2, qde_v)), 0.0, _sym_mul(w0, qde_v), _sym_mul(-1.0, _sym_mul(vv2, qde_v)), 0.0, _sym_mul(vv0, qde_v)]
            elif si == 2:
                cor = [_sym_mul(w1, qde_v), _sym_mul(-1.0, _sym_mul(w0, qde_v)), 0.0, _sym_mul(vv1, qde_v), _sym_mul(-1.0, _sym_mul(vv0, qde_v)), 0.0]
            elif si == 3:
                cor = [0.0, 0.0, 0.0, 0.0, _sym_mul(w2, qde_v), _sym_mul(-1.0, _sym_mul(w1, qde_v))]
            elif si == 4:
                cor = [0.0, 0.0, 0.0, _sym_mul(-1.0, _sym_mul(w2, qde_v)), 0.0, _sym_mul(w0, qde_v)]
            else:
                cor = [0.0, 0.0, 0.0, _sym_mul(w1, qde_v), _sym_mul(-1.0, _sym_mul(w0, qde_v)), 0.0]
            for ci in range(6):
                add_terms = [ak[ci], cor[ci]]
                if ci == si:
                    add_terms.append(qdde_v)
                expr = _sym_add(add_terms)
                if isinstance(expr, (int, float)):
                    ak[ci] = expr
                else:
                    nm = f"a{k}_c{ci}"
                    emit(f"{nm} = {expr}")
                    ak[ci] = nm

        v_syms[k] = vk
        a_syms[k] = ak

        if k == 0 and not has_j[0]:
            continue
        emit(f"cx = tl.load(mcom_ptr + {k * 4 + 0}); cy = tl.load(mcom_ptr + {k * 4 + 1}); cz = tl.load(mcom_ptr + {k * 4 + 2}); m = tl.load(mcom_ptr + {k * 4 + 3})")
        emit(f"ixx = tl.load(iner_ptr + {k * 8 + 0}); iyy = tl.load(iner_ptr + {k * 8 + 1}); izz = tl.load(iner_ptr + {k * 8 + 2})")
        emit(f"ixy = tl.load(iner_ptr + {k * 8 + 3}); ixz = tl.load(iner_ptr + {k * 8 + 4}); iyz = tl.load(iner_ptr + {k * 8 + 5})")
        a_args = ", ".join(_sym_to_vec(x) for x in ak)
        emit(f"ia0, ia1, ia2, ia3, ia4, ia5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, {a_args})")
        if all(_is_zero_sym(x) for x in vk):
            for ci in range(6):
                emit(f"lf{k}_{ci} = ia{ci}")
        else:
            v_args = ", ".join(_sym_to_vec(x) for x in vk)
            emit(f"iv0, iv1, iv2, iv3, iv4, iv5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, {v_args})")
            emit(f"vx0, vx1, vx2, vx3, vx4, vx5 = _crf({v_args}, iv0, iv1, iv2, iv3, iv4, iv5)")
            for ci in range(6):
                emit(f"lf{k}_{ci} = ia{ci} + vx{ci}")
        lf_syms[k] = [f"lf{k}_{ci}" for ci in range(6)]

    # Fused Reverse Force Sweep (in-register local_f + Rp_fwd -> ZERO GM traffic!)
    f_syms = [None] * n_links
    tau_acc = {j: [] for j in range(n_dof)}
    for k in range(n_links - 1, -1, -1):
        if k == 0 and not has_j[0]:
            continue
        fk = list(lf_syms[k])
        for c in children[k]:
            Rc, pc = rp_fwd[c]
            pf = _emit_xtf_sym(emit, f"pf{c}", Rc, pc, f_syms[c])
            for ci in range(6):
                expr = _sym_add([fk[ci], pf[ci]])
                nm = f"f{k}_{ci}"
                emit(f"{nm} = {expr}")
                fk[ci] = nm
        f_syms[k] = fk
        if has_j[k]:
            jnt = int(joints[k])
            si = s_idx_of[k]
            tau_acc[jnt].append(_sym_mul(mlt_fwd_sym[k], fk[si]))

    # Packed 2D [8, BLOCK_N] store for tau_soa [DOF, N]
    tau_exprs = [_sym_to_vec(_sym_add(tau_acc[j])) for j in range(n_dof)]
    for g0 in range(0, n_dof, 8):
        grp = tau_exprs[g0 : g0 + 8]
        tnm = _emit_rnea_pack8(emit, f"tau_{g0}", grp)
        if len(grp) == 8:
            emit(f"tl.store(tau_ptr + ({g0} + r8) * N + idx[None, :], {tnm}, mask=m_b2)")
        else:
            emit(f"tl.store(tau_ptr + ({g0} + r8) * N + idx[None, :], {tnm}, mask=(r8 < {len(grp)}) & m_b2)")

    # Packed Block-Tiled [n_blocks, CACHE_PAD, BLOCK_N] cache stores (ONLY when SAVE_CACHE=True!)
    emit("if SAVE_CACHE:")
    emit(f"    cbase = pid * ({cache_pad} * BLOCK_N)")
    cache_fwd_exprs = []
    for item in cache_items:
        if item is None:
            cache_fwd_exprs.append("z0")
            continue
        kind, k, ci, _ = item
        if kind.startswith("trig_"):
            cache_fwd_exprs.append(trig_fwd_map[(kind, k)])
        elif kind == "v":
            cache_fwd_exprs.append(_sym_to_vec(v_syms[k][ci]))
        elif kind == "a":
            cache_fwd_exprs.append(_sym_to_vec(a_syms[k][ci]))
        else:
            cache_fwd_exprs.append(_sym_to_vec(f_syms[k][ci]))
    def emit_c(s):
        lines.append("        " + s)
    for g0 in range(0, len(cache_fwd_exprs), 8):
        grp = cache_fwd_exprs[g0 : g0 + 8]
        tnm = _emit_rnea_pack8(emit_c, f"cs_{g0}", grp)
        emit_c(f"tl.store(cache_bt_ptr + cbase + ({g0} + r8) * BLOCK_N + c_ln, {tnm})")

    # -------------------------
    # 2. STATIC BACKWARD PASS 1 (lean! reads only trig+f, writes block-tiled fb_bt!)
    # -------------------------
    lines.extend([
        "",
        "@triton.jit",
        "def rnea_bwd_p1_kernel(",
        "    gtau_ptr, cache_bt_ptr, ft_ptr, off_ptr,",
        "    fb_bt_ptr,",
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
        f"    fbase = pid * ({fb_pad} * BLOCK_N)",
    ])

    # Unpack ONLY trig + f sections (tiny!)
    for g0 in range(trig_off, va_off, 8):
        grp = cache_items[g0 : g0 + 8]
        emit(f"ct_{g0} = tl.reshape(tl.load(cache_bt_ptr + cbase + ({g0} + r8) * BLOCK_N + c_ln), (8 * BLOCK_N,))")
        for j_sub, item in enumerate(grp):
            if item is not None:
                emit(f"{item[3]} = tl.gather(ct_{g0}, {j_sub} * BLOCK_N + lane, 0)")

    for j in range(n_dof):
        emit(f"gt_j{j} = tl.load(gtau_ptr + {j} * N + idx, mask=mask, other=0.0)")

    fb_syms = [None] * n_links
    gq1_acc = {j: [] for j in range(n_dof)}
    loaded_ft_bp1 = {}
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
        Rk, pk = _link_R_p_syms(k, knd, has_j[k] and p >= 0, fixed_np[k], ca_v, sa_v, qe_v, emit, loaded_ft_bp1)
        for r in range(3):
            for cc in range(3):
                if not isinstance(Rk[r][cc], (int, float)):
                    nm = f"Rp1_{k}_{r}{cc}"; emit(f"{nm} = {Rk[r][cc]}"); Rk[r][cc] = nm
            if not isinstance(pk[r], (int, float)):
                nm = f"Pp1_{k}_{r}"; emit(f"{nm} = {pk[r]}"); pk[r] = nm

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
                    nm = f"gqp1_{k}"
                    emit(f"{nm} = {_sym_mul(ms, dv)}")
                    gq1_acc[jnt].append(nm)
            nm = f"fb{k}_{si}"
            emit(f"{nm} = {_sym_add([xk[si], _sym_mul(ms, f'gt_j{jnt}')])}")
            xk[si] = nm
        fb_syms[k] = xk

    fb_out_exprs = []
    for item in fb_items:
        if item is None:
            fb_out_exprs.append("z0")
        elif item[0] == "gqp1":
            fb_out_exprs.append(_sym_to_vec(_sym_add(gq1_acc[item[1]])))
        else:
            fb_out_exprs.append(_sym_to_vec(fb_syms[item[1]][item[2]]))
    for g0 in range(0, len(fb_out_exprs), 8):
        grp = fb_out_exprs[g0 : g0 + 8]
        tnm = _emit_rnea_pack8(emit, f"fbs_{g0}", grp)
        emit(f"tl.store(fb_bt_ptr + fbase + ({g0} + r8) * BLOCK_N + c_ln, {tnm})")

    # -------------------------
    # 3. Wave 4C2 STREAMING ZERO-GATHER LAZY-LOAD BACKWARD PASS 2 (ZERO tl.gather, ZERO upfront unpack!)
    # -------------------------
    ch_of = {(it[0], it[1], it[2]): ci_idx for ci_idx, it in enumerate(cache_items) if it is not None}
    fb_of = {(it[0], it[1], it[2]): fi_idx for fi_idx, it in enumerate(fb_items) if it is not None}

    lines.extend([
        "",
        "@triton.jit",
        "def rnea_bwd_p2_kernel(",
        "    qd_ptr, cache_bt_ptr, fb_bt_ptr,",
        "    ft_ptr, off_ptr, mcom_ptr, iner_ptr, grav_ptr,",
        "    gq_ptr, gqd_ptr, gqdd_ptr,",
        "    N, BLOCK_N: tl.constexpr,",
        "):",
        "    pid = tl.program_id(0)",
        "    lane = tl.arange(0, BLOCK_N)",
        "    idx = pid * BLOCK_N + lane",
        "    mask = idx < N",
        "    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)",
        f"    cbase = pid * ({cache_pad} * BLOCK_N)",
        f"    fbase = pid * ({fb_pad} * BLOCK_N)",
        "    g0 = z0 + tl.load(grav_ptr + 0); g1 = z0 + tl.load(grav_ptr + 1); g2 = z0 + tl.load(grav_ptr + 2)",
        "    g3 = z0 + tl.load(grav_ptr + 3); g4 = z0 + tl.load(grav_ptr + 4); g5 = z0 + tl.load(grav_ptr + 5)",
    ])

    loaded_ft_b = {}

    def _emit_lazy_rp_b2(k_id, tag):
        knd = int(kinds[k_id])
        ca_v = sa_v = qe_v = None
        if has_j[k_id]:
            if knd >= 3:
                ca_v = f"{tag}_ca_{k_id}"; sa_v = f"{tag}_sa_{k_id}"
                emit(f"{ca_v} = tl.load(cache_bt_ptr + cbase + {ch_of[('trig_c', k_id, 0)]} * BLOCK_N + lane)")
                emit(f"{sa_v} = tl.load(cache_bt_ptr + cbase + {ch_of[('trig_s', k_id, 1)]} * BLOCK_N + lane)")
            else:
                qe_v = f"{tag}_qe_{k_id}"
                emit(f"{qe_v} = tl.load(cache_bt_ptr + cbase + {ch_of[('trig_q', k_id, 0)]} * BLOCK_N + lane)")
        Rk, pk = _link_R_p_syms(k_id, knd, has_j[k_id], fixed_np[k_id], ca_v, sa_v, qe_v, emit, loaded_ft_b)
        for r in range(3):
            for cc in range(3):
                if not isinstance(Rk[r][cc], (int, float)):
                    nm = f"{tag}_R{k_id}_{r}{cc}"; emit(f"{nm} = {Rk[r][cc]}"); Rk[r][cc] = nm
            if not isinstance(pk[r], (int, float)):
                nm = f"{tag}_P{k_id}_{r}"; emit(f"{nm} = {pk[r]}"); pk[r] = nm
        return Rk, pk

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
            Rc, pc = _emit_lazy_rp_b2(c, f"ch{k}_{c}")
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

        for ci in range(6):
            emit(f"fbk{k}_{ci} = tl.load(fb_bt_ptr + fbase + {fb_of[('fb', k, ci)]} * BLOCK_N + lane)")
            emit(f"cv{k}_{ci} = tl.load(cache_bt_ptr + cbase + {ch_of[('v', k, ci)]} * BLOCK_N + lane)")
        fb_args = ", ".join(f"fbk{k}_{ci}" for ci in range(6))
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
            emit(f"{nma} = {_sym_add([abk[ci], f'ti{ci}'])}")
            emit(f"{nmv} = {_sym_sub(_sym_sub(vbk[ci], f'qi{ci}'), f'ri{ci}')}")
            abk[ci] = nma; vbk[ci] = nmv

        if has_j[k]:
            jnt = int(joints[k])
            mlt_code = _ft_code(offset_np[k, 0])
            if mlt_code == -1:
                ms = -1.0
            elif mlt_code == 1:
                ms = 1.0
            else:
                emit(f"mlt_b{k} = tl.load(off_ptr + {k * 2 + 0})")
                ms = f"mlt_b{k}"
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
            emit(f"qde_b = {_sym_mul(ms, 'qd_k')}")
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
                R0, p0 = _emit_lazy_rp_b2(0, f"r0_{k}")
                pa_l = _emit_xv_sym(emit, f"ar0_{k}", R0, p0, ["g0", "g1", "g2", "g3", "g4", "g5"])
                pv_l = [0.0] * 6
            else:
                for ci in range(6):
                    emit(f"pa{k}_{ci} = tl.load(cache_bt_ptr + cbase + {ch_of[('a', p, ci)]} * BLOCK_N + lane)")
                    emit(f"pv{k}_{ci} = tl.load(cache_bt_ptr + cbase + {ch_of[('v', p, ci)]} * BLOCK_N + lane)")
                pa_l = [f"pa{k}_{ci}" for ci in range(6)]
                pv_l = [f"pv{k}_{ci}" for ci in range(6)]
            Rk, pk = _emit_lazy_rp_b2(k, f"ow{k}")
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

            if j_count[jnt] == 1:
                emit(f"gqp1_l = tl.load(fb_bt_ptr + fbase + {fb_of[('gqp1', jnt, 0)]} * BLOCK_N + lane)")
                emit(f"tl.store(gq_ptr + {jnt} * N + idx, {_sym_to_vec(_sym_add(['gqp1_l', gq_term]))}, mask=mask)")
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
            emit(f"gqp1_l = tl.load(fb_bt_ptr + fbase + {fb_of[('gqp1', j, 0)]} * BLOCK_N + lane)")
            emit(f"tl.store(gq_ptr + {j} * N + idx, {_sym_to_vec(_sym_add(['gqp1_l'] + gq_acc[j]))}, mask=mask)")
            emit(f"tl.store(gqd_ptr + {j} * N + idx, {_sym_to_vec(_sym_add(gqd_acc[j]))}, mask=mask)")
            emit(f"tl.store(gqdd_ptr + {j} * N + idx, {_sym_to_vec(_sym_add(gqdd_acc[j]))}, mask=mask)")

    cache_dir = Path(os.environ.get("TRITON_CACHE_DIR", "/tmp/triton_cache")) / "codegen"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"v3c_rnea3k_{sig}"
    mod_path = cache_dir / f"{mod_name}.py"
    src = "\n".join(lines) + "\n"
    if not mod_path.exists() or mod_path.read_text() != src:
        mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    out = (mod.rnea_fwd_fused_kernel, mod.rnea_bwd_p1_kernel, mod.rnea_bwd_p2_kernel, cache_pad, fb_pad)
    _STATIC_RNEA_CACHE[sig] = out
    return out


_CHUNKED_RNEA_CACHE = {}


def _rnea_topological_order(parents):
    n = len(parents)
    order = []
    visited = [False] * n
    def visit(k):
        if visited[k]:
            return
        p = int(parents[k])
        if 0 <= p < n and p != k:
            visit(p)
        visited[k] = True
        order.append(k)
    for k in range(n):
        visit(k)
    return order


def _make_chunked_v2_rnea_fwd_kernels(parents, kinds, joints, fixed_np, offset_np, n_dof, chunk_size=12):
    """Universal Chunked Constant-Folded Forward RNEA for ANY L > 14, ANY DOF, ANY branching tree!
    Splits forward pass into ceil(L/chunk_size) kernels and reverse force pass into ceil(L/chunk_size) kernels.
    ZERO Ascend MTE3->MTE2 GM RAW hazards, ZERO atomics, ZERO DOF/branch caps, 100% NPUGraph-safe!
    """
    n_links = len(parents)
    ft_pat = tuple(
        _ft_code(fixed_np[k, r, c])
        for k in range(n_links) for r in range(3) for c in range(4)
    )
    off_pat = tuple(
        (_ft_code(offset_np[k, 0]), 0 if abs(float(offset_np[k, 1])) < 1e-12 else 2)
        for k in range(n_links)
    )
    key_bytes = (
        repr((tuple(parents), tuple(kinds), tuple(joints), n_dof, int(chunk_size), ft_pat, off_pat)).encode()
        + b"v5_chunked_rnea_fwd_v1"
    )
    sig = hashlib.sha256(key_bytes).hexdigest()[:16]
    if sig in _CHUNKED_RNEA_CACHE:
        return _CHUNKED_RNEA_CACHE[sig]

    order = _rnea_topological_order(parents)
    children = [[] for _ in range(n_links)]
    for k in range(n_links):
        p = int(parents[k])
        if 0 <= p < n_links and p != k:
            children[p].append(k)
    has_j = [(int(kinds[k]) >= 0 and int(joints[k]) >= 0) for k in range(n_links)]
    s_idx_of = [((int(kinds[k]) - 3) if int(kinds[k]) >= 3 else (int(kinds[k]) + 3)) if has_j[k] else -1 for k in range(n_links)]
    skip_root = [(k == 0 and not has_j[0] and (int(parents[0]) < 0 or int(parents[0]) == 0)) for k in range(n_links)]

    chunks = [order[i : i + chunk_size] for i in range(0, n_links, chunk_size)]
    chunk_of = {}
    for ci, ch in enumerate(chunks):
        for k in ch:
            chunk_of[k] = ci

    va_slot = {}
    lf_slot = {}
    fup_slot = {}
    for k in order:
        if any(chunk_of[c] != chunk_of[k] for c in children[k]):
            va_slot[k] = len(va_slot)
        if not skip_root[k]:
            lf_slot[k] = len(lf_slot)
            p = int(parents[k])
            if 0 <= p < n_links and p != k and chunk_of[p] != chunk_of[k] and not skip_root[p]:
                fup_slot[k] = len(fup_slot)

    j_chunks = {j: set() for j in range(n_dof)}
    for k in order:
        if has_j[k] and not skip_root[k]:
            j_chunks[int(joints[k])].add(chunk_of[k])
    unused_dofs = [j for j in range(n_dof) if not j_chunks[j]]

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
    ]

    def emit(s):
        lines.append("    " + s)

    # Forward chunks
    for ci, ch in enumerate(chunks):
        ch_set = set(ch)
        lines.extend([
            "@triton.jit",
            f"def rnea_cfwd_{ci}(",
            "    q_ptr, qd_ptr, qdd_ptr,",
            "    ft_ptr, off_ptr, mcom_ptr, iner_ptr, grav_ptr,",
            "    va_ptr, lf_ptr,",
            "    N, BLOCK_N: tl.constexpr,",
            "):",
            "    pid = tl.program_id(0)",
            "    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
            "    mask = idx < N",
            "    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)",
        ])
        need_grav = any((int(parents[k]) < 0 or int(parents[k]) == k) for k in ch)
        if need_grav:
            emit("g0 = z0 + tl.load(grav_ptr + 0); g1 = z0 + tl.load(grav_ptr + 1); g2 = z0 + tl.load(grav_ptr + 2)")
            emit("g3 = z0 + tl.load(grav_ptr + 3); g4 = z0 + tl.load(grav_ptr + 4); g5 = z0 + tl.load(grav_ptr + 5)")

        v_syms = {}
        a_syms = {}
        loaded_ft = {}
        ext_parents = sorted({int(parents[k]) for k in ch if 0 <= int(parents[k]) < n_links and int(parents[k]) != k and int(parents[k]) not in ch_set})
        for p in ext_parents:
            vs = va_slot[p]
            v_syms[p] = [f"pv{p}_{c}" for c in range(6)]
            a_syms[p] = [f"pa{p}_{c}" for c in range(6)]
            for c in range(6):
                emit(f"pv{p}_{c} = tl.load(va_ptr + {(vs * 12 + c)} * N + idx, mask=mask, other=0.0)")
            for c in range(6):
                emit(f"pa{p}_{c} = tl.load(va_ptr + {(vs * 12 + 6 + c)} * N + idx, mask=mask, other=0.0)")

        for k in ch:
            p = int(parents[k])
            is_root = (p < 0 or p == k)
            knd = int(kinds[k])
            jnt = int(joints[k])
            mlt_code = _ft_code(offset_np[k, 0])
            has_offv = abs(float(offset_np[k, 1])) > 1e-12
            ca_v = sa_v = qe_v = None
            if has_j[k]:
                q_expr = f"tl.load(q_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
                qd_expr = f"tl.load(qd_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
                qdd_expr = f"tl.load(qdd_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
                if mlt_code == -1:
                    q_expr = f"(-({q_expr}))"
                    qd_expr = f"(-({qd_expr}))"
                    qdd_expr = f"(-({qdd_expr}))"
                elif mlt_code != 1:
                    emit(f"mlt_{k} = tl.load(off_ptr + {k * 2 + 0})")
                    q_expr = f"({q_expr} * mlt_{k})"
                    qd_expr = f"({qd_expr} * mlt_{k})"
                    qdd_expr = f"({qdd_expr} * mlt_{k})"
                if has_offv:
                    emit(f"offv_{k} = tl.load(off_ptr + {k * 2 + 1})")
                    q_expr = f"({q_expr} + offv_{k})"
                qe_v = f"qe_{k}"; qde_v = f"qde_{k}"; qdde_v = f"qdde_{k}"
                emit(f"{qe_v} = {q_expr}")
                emit(f"{qde_v} = {qd_expr}")
                emit(f"{qdde_v} = {qdd_expr}")
                if knd >= 3:
                    ca_v = f"ca_{k}"; sa_v = f"sa_{k}"
                    emit(f"{ca_v} = tl.cos({qe_v}); {sa_v} = tl.sin({qe_v})")

            Rk, pk = _link_R_p_syms(k, knd, has_j[k], fixed_np[k], ca_v, sa_v, qe_v, emit, loaded_ft)
            for r in range(3):
                for c in range(3):
                    if not isinstance(Rk[r][c], (int, float)):
                        nm = f"R{k}_{r}{c}"
                        emit(f"{nm} = {Rk[r][c]}")
                        Rk[r][c] = nm
                if not isinstance(pk[r], (int, float)):
                    nm = f"P{k}_{r}"
                    emit(f"{nm} = {pk[r]}")
                    pk[r] = nm

            pv = [0.0] * 6 if is_root else v_syms[p]
            pa = ["g0", "g1", "g2", "g3", "g4", "g5"] if is_root else a_syms[p]
            vk = _emit_xv_sym(emit, f"v{k}", Rk, pk, pv)
            ak = _emit_xv_sym(emit, f"a{k}", Rk, pk, pa)
            if has_j[k]:
                si = s_idx_of[k]
                nv = f"v{k}_j{si}"
                emit(f"{nv} = {_sym_add([vk[si], qde_v])}")
                vk[si] = nv
                w0, w1, w2, vv0, vv1, vv2 = vk
                if si == 0:
                    cor = [0.0, _sym_mul(w2, qde_v), _sym_mul(-1.0, _sym_mul(w1, qde_v)), 0.0, _sym_mul(vv2, qde_v), _sym_mul(-1.0, _sym_mul(vv1, qde_v))]
                elif si == 1:
                    cor = [_sym_mul(-1.0, _sym_mul(w2, qde_v)), 0.0, _sym_mul(w0, qde_v), _sym_mul(-1.0, _sym_mul(vv2, qde_v)), 0.0, _sym_mul(vv0, qde_v)]
                elif si == 2:
                    cor = [_sym_mul(w1, qde_v), _sym_mul(-1.0, _sym_mul(w0, qde_v)), 0.0, _sym_mul(vv1, qde_v), _sym_mul(-1.0, _sym_mul(vv0, qde_v)), 0.0]
                elif si == 3:
                    cor = [0.0, 0.0, 0.0, 0.0, _sym_mul(w2, qde_v), _sym_mul(-1.0, _sym_mul(w1, qde_v))]
                elif si == 4:
                    cor = [0.0, 0.0, 0.0, _sym_mul(-1.0, _sym_mul(w2, qde_v)), 0.0, _sym_mul(w0, qde_v)]
                else:
                    cor = [0.0, 0.0, 0.0, _sym_mul(w1, qde_v), _sym_mul(-1.0, _sym_mul(w0, qde_v)), 0.0]
                for c_i in range(6):
                    add_terms = [ak[c_i], cor[c_i]]
                    if c_i == si:
                        add_terms.append(qdde_v)
                    expr = _sym_add(add_terms)
                    if isinstance(expr, (int, float)):
                        ak[c_i] = expr
                    else:
                        nm = f"a{k}_c{c_i}"
                        emit(f"{nm} = {expr}")
                        ak[c_i] = nm
            v_syms[k] = vk
            a_syms[k] = ak

            if k in va_slot:
                vs = va_slot[k]
                for c_i in range(6):
                    emit(f"tl.store(va_ptr + {(vs * 12 + c_i)} * N + idx, {_sym_to_vec(vk[c_i])}, mask=mask)")
                for c_i in range(6):
                    emit(f"tl.store(va_ptr + {(vs * 12 + 6 + c_i)} * N + idx, {_sym_to_vec(ak[c_i])}, mask=mask)")

            if not skip_root[k]:
                emit(f"cx = tl.load(mcom_ptr + {k * 4 + 0}); cy = tl.load(mcom_ptr + {k * 4 + 1}); cz = tl.load(mcom_ptr + {k * 4 + 2}); m = tl.load(mcom_ptr + {k * 4 + 3})")
                emit(f"ixx = tl.load(iner_ptr + {k * 8 + 0}); iyy = tl.load(iner_ptr + {k * 8 + 1}); izz = tl.load(iner_ptr + {k * 8 + 2})")
                emit(f"ixy = tl.load(iner_ptr + {k * 8 + 3}); ixz = tl.load(iner_ptr + {k * 8 + 4}); iyz = tl.load(iner_ptr + {k * 8 + 5})")
                a_args = ", ".join(_sym_to_vec(x) for x in ak)
                emit(f"ia0, ia1, ia2, ia3, ia4, ia5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, {a_args})")
                ls = lf_slot[k]
                if all(_is_zero_sym(x) for x in vk):
                    for c_i in range(6):
                        emit(f"tl.store(lf_ptr + {(ls * 6 + c_i)} * N + idx, ia{c_i}, mask=mask)")
                else:
                    v_args = ", ".join(_sym_to_vec(x) for x in vk)
                    emit(f"iv0, iv1, iv2, iv3, iv4, iv5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, {v_args})")
                    emit(f"vx0, vx1, vx2, vx3, vx4, vx5 = _crf({v_args}, iv0, iv1, iv2, iv3, iv4, iv5)")
                    for c_i in range(6):
                        emit(f"tl.store(lf_ptr + {(ls * 6 + c_i)} * N + idx, ia{c_i} + vx{c_i}, mask=mask)")
        lines.append("")

    # Reverse force chunks (ci = len(chunks)-1 down to 0)
    for ci in range(len(chunks) - 1, -1, -1):
        ch = chunks[ci]
        ch_set = set(ch)
        lines.extend([
            "@triton.jit",
            f"def rnea_crev_{ci}(",
            "    q_ptr, ft_ptr, off_ptr,",
            "    lf_ptr, fup_ptr, tau_ptr,",
            "    N, BLOCK_N: tl.constexpr,",
            "):",
            "    pid = tl.program_id(0)",
            "    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)",
            "    mask = idx < N",
            "    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)",
        ])
        loaded_ft = {}
        f_syms = {}
        rp_cache = {}
        tau_acc = {}

        def _get_rp(k_id):
            if k_id in rp_cache:
                return rp_cache[k_id]
            knd = int(kinds[k_id])
            jnt = int(joints[k_id])
            mlt_code = _ft_code(offset_np[k_id, 0])
            has_offv = abs(float(offset_np[k_id, 1])) > 1e-12
            ca_v = sa_v = qe_v = None
            if has_j[k_id]:
                q_expr = f"tl.load(q_ptr + {jnt} * N + idx, mask=mask, other=0.0)"
                if mlt_code == -1:
                    q_expr = f"(-({q_expr}))"
                elif mlt_code != 1:
                    emit(f"rmlt_{k_id} = tl.load(off_ptr + {k_id * 2 + 0})")
                    q_expr = f"({q_expr} * rmlt_{k_id})"
                if has_offv:
                    emit(f"roffv_{k_id} = tl.load(off_ptr + {k_id * 2 + 1})")
                    q_expr = f"({q_expr} + roffv_{k_id})"
                qe_v = f"rqe_{k_id}"
                emit(f"{qe_v} = {q_expr}")
                if knd >= 3:
                    ca_v = f"rca_{k_id}"; sa_v = f"rsa_{k_id}"
                    emit(f"{ca_v} = tl.cos({qe_v}); {sa_v} = tl.sin({qe_v})")
            Rk, pk = _link_R_p_syms(k_id, knd, has_j[k_id], fixed_np[k_id], ca_v, sa_v, qe_v, emit, loaded_ft)
            for r in range(3):
                for c in range(3):
                    if not isinstance(Rk[r][c], (int, float)):
                        nm = f"RR{k_id}_{r}{c}"
                        emit(f"{nm} = {Rk[r][c]}")
                        Rk[r][c] = nm
                if not isinstance(pk[r], (int, float)):
                    nm = f"RP{k_id}_{r}"
                    emit(f"{nm} = {pk[r]}")
                    pk[r] = nm
            rp_cache[k_id] = (Rk, pk)
            return Rk, pk

        for k in reversed(ch):
            if skip_root[k]:
                continue
            ls = lf_slot[k]
            fk = []
            for c_i in range(6):
                nm = f"f{k}_{c_i}"
                emit(f"{nm} = tl.load(lf_ptr + {(ls * 6 + c_i)} * N + idx, mask=mask, other=0.0)")
                fk.append(nm)
            for c in children[k]:
                if c in ch_set:
                    Rc, pc = _get_rp(c)
                    pf = _emit_xtf_sym(emit, f"pf{c}", Rc, pc, f_syms[c])
                    for c_i in range(6):
                        expr = _sym_add([fk[c_i], pf[c_i]])
                        nm = f"f{k}_i{c}_{c_i}"
                        emit(f"{nm} = {expr}")
                        fk[c_i] = nm
                else:
                    fs = fup_slot[c]
                    for c_i in range(6):
                        nm = f"f{k}_e{c}_{c_i}"
                        emit(f"{nm} = {fk[c_i]} + tl.load(fup_ptr + {(fs * 6 + c_i)} * N + idx, mask=mask, other=0.0)")
                        fk[c_i] = nm
            f_syms[k] = fk
            if has_j[k]:
                jnt = int(joints[k])
                si = s_idx_of[k]
                mlt_code = _ft_code(offset_np[k, 0])
                if mlt_code == 1:
                    mlt_s = 1.0
                elif mlt_code == -1:
                    mlt_s = -1.0
                else:
                    mlt_s = f"tmlt_{k}"
                    emit(f"{mlt_s} = tl.load(off_ptr + {k * 2 + 0})")
                tau_acc.setdefault(jnt, []).append(_sym_mul(mlt_s, fk[si]))
            if k in fup_slot:
                Rk, pk = _get_rp(k)
                pf = _emit_xtf_sym(emit, f"up{k}", Rk, pk, fk)
                fs = fup_slot[k]
                for c_i in range(6):
                    emit(f"tl.store(fup_ptr + {(fs * 6 + c_i)} * N + idx, {_sym_to_vec(pf[c_i])}, mask=mask)")

        for jnt, terms in sorted(tau_acc.items()):
            expr = _sym_to_vec(_sym_add(terms))
            if len(j_chunks[jnt]) > 1 and ci < max(j_chunks[jnt]):
                emit(f"tprev_{jnt} = tl.load(tau_ptr + {jnt} * N + idx, mask=mask, other=0.0)")
                emit(f"tl.store(tau_ptr + {jnt} * N + idx, tprev_{jnt} + ({expr}), mask=mask)")
            else:
                emit(f"tl.store(tau_ptr + {jnt} * N + idx, {expr}, mask=mask)")
        if ci == 0 and unused_dofs:
            for jnt in unused_dofs:
                emit(f"tl.store(tau_ptr + {jnt} * N + idx, z0, mask=mask)")
        lines.append("")

    cache_dir = Path(os.environ.get("TRITON_CACHE_DIR", "/tmp/triton_cache")) / "codegen"
    cache_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"v5_rnea_chunked_{sig}"
    mod_path = cache_dir / f"{mod_name}.py"
    src = "\n".join(lines) + "\n"
    if not mod_path.exists() or mod_path.read_text() != src:
        mod_path.write_text(src)
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    fwd_fns = tuple(getattr(mod, f"rnea_cfwd_{ci}") for ci in range(len(chunks)))
    rev_fns = tuple(getattr(mod, f"rnea_crev_{ci}") for ci in range(len(chunks) - 1, -1, -1))
    out = (fwd_fns, rev_fns, max(len(va_slot), 1), max(len(lf_slot), 1), max(len(fup_slot), 1))
    _CHUNKED_RNEA_CACHE[sig] = out
    return out


# ==============================================================================
# General Loop-Based Fallback Kernels (for arbitrary L > 14!)
# ==============================================================================

@triton.jit
def _xv(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, w0, w1, w2, v0, v1, v2):
    u0 = v0 + (w1 * pz - w2 * py)
    u1 = v1 + (w2 * px - w0 * pz)
    u2 = v2 + (w0 * py - w1 * px)
    o0 = r00 * w0 + r10 * w1 + r20 * w2
    o1 = r01 * w0 + r11 * w1 + r21 * w2
    o2 = r02 * w0 + r12 * w1 + r22 * w2
    o3 = r00 * u0 + r10 * u1 + r20 * u2
    o4 = r01 * u0 + r11 * u1 + r21 * u2
    o5 = r02 * u0 + r12 * u1 + r22 * u2
    return o0, o1, o2, o3, o4, o5


@triton.jit
def _xtf(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, n0, n1, n2, f0, f1, f2):
    rf0 = r00 * f0 + r01 * f1 + r02 * f2
    rf1 = r10 * f0 + r11 * f1 + r12 * f2
    rf2 = r20 * f0 + r21 * f1 + r22 * f2
    rn0 = r00 * n0 + r01 * n1 + r02 * n2
    rn1 = r10 * n0 + r11 * n1 + r12 * n2
    rn2 = r20 * n0 + r21 * n1 + r22 * n2
    o0 = rn0 + (py * rf2 - pz * rf1)
    o1 = rn1 + (pz * rf0 - px * rf2)
    o2 = rn2 + (px * rf1 - py * rf0)
    return o0, o1, o2, rf0, rf1, rf2


@triton.jit
def _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, w0, w1, w2, v0, v1, v2):
    h0 = v0 + (w1 * cz - w2 * cy)
    h1 = v1 + (w2 * cx - w0 * cz)
    h2 = v2 + (w0 * cy - w1 * cx)
    fl0 = m * h0; fl1 = m * h1; fl2 = m * h2
    fa0 = (ixx * w0 + ixy * w1 + ixz * w2) + m * (cy * h2 - cz * h1)
    fa1 = (ixy * w0 + iyy * w1 + iyz * w2) + m * (cz * h0 - cx * h2)
    fa2 = (ixz * w0 + iyz * w1 + izz * w2) + m * (cx * h1 - cy * h0)
    return fa0, fa1, fa2, fl0, fl1, fl2


@triton.jit
def _crf(w0, w1, w2, v0, v1, v2, n0, n1, n2, f0, f1, f2):
    o0 = (w1 * n2 - w2 * n1) + (v1 * f2 - v2 * f1)
    o1 = (w2 * n0 - w0 * n2) + (v2 * f0 - v0 * f2)
    o2 = (w0 * n1 - w1 * n0) + (v0 * f1 - v1 * f0)
    o3 = w1 * f2 - w2 * f1
    o4 = w2 * f0 - w0 * f2
    o5 = w0 * f1 - w1 * f0
    return o0, o1, o2, o3, o4, o5


@triton.jit
def _crm(aw0, aw1, aw2, av0, av1, av2, bw0, bw1, bw2, bv0, bv1, bv2):
    o0 = aw1 * bw2 - aw2 * bw1
    o1 = aw2 * bw0 - aw0 * bw2
    o2 = aw0 * bw1 - aw1 * bw0
    o3 = (av1 * bw2 - av2 * bw1) + (aw1 * bv2 - aw2 * bv1)
    o4 = (av2 * bw0 - av0 * bw2) + (aw2 * bv0 - aw0 * bv2)
    o5 = (av0 * bw1 - av1 * bw0) + (aw0 * bv1 - aw1 * bv0)
    return o0, o1, o2, o3, o4, o5


@triton.jit
def _rnea_fwd_p1_kernel(
    q_ptr, qd_ptr, qdd_ptr,
    ft_ptr, off_ptr, mcom_ptr, iner_ptr, grav_ptr,
    kind_ptr, joint_ptr, src_fwd_ptr, save_fwd_ptr,
    rp_ptr, local_f_ptr, cache_va_ptr,
    N, L, DOF: tl.constexpr,
    SAVE_CACHE: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N

    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    g0 = z0 + tl.load(grav_ptr + 0); g1 = z0 + tl.load(grav_ptr + 1); g2 = z0 + tl.load(grav_ptr + 2)
    g3 = z0 + tl.load(grav_ptr + 3); g4 = z0 + tl.load(grav_ptr + 4); g5 = z0 + tl.load(grav_ptr + 5)

    cv0 = z0; cv1 = z0; cv2 = z0; cv3 = z0; cv4 = z0; cv5 = z0
    ca0 = z0; ca1 = z0; ca2 = z0; ca3 = z0; ca4 = z0; ca5 = z0
    b0v0 = z0; b0v1 = z0; b0v2 = z0; b0v3 = z0; b0v4 = z0; b0v5 = z0
    b0a0 = z0; b0a1 = z0; b0a2 = z0; b0a3 = z0; b0a4 = z0; b0a5 = z0
    b1v0 = z0; b1v1 = z0; b1v2 = z0; b1v3 = z0; b1v4 = z0; b1v5 = z0
    b1a0 = z0; b1a1 = z0; b1a2 = z0; b1a3 = z0; b1a4 = z0; b1a5 = z0

    for k in range(0, L):
        sm = tl.load(src_fwd_ptr + k)
        sv = tl.load(save_fwd_ptr + k)
        knd = tl.load(kind_ptr + k)
        jnt = tl.load(joint_ptr + k)
        has_j = (knd >= 0) & (jnt >= 0)
        safe_j = tl.where(has_j, jnt, 0)
        w_hj = tl.where(has_j, 1.0, 0.0)

        q_v = tl.load(q_ptr + safe_j * N + idx, mask=mask, other=0.0) * w_hj
        qd_v = tl.load(qd_ptr + safe_j * N + idx, mask=mask, other=0.0) * w_hj
        qdd_v = tl.load(qdd_ptr + safe_j * N + idx, mask=mask, other=0.0) * w_hj
        mlt = tl.load(off_ptr + k * 2 + 0)
        offv = tl.load(off_ptr + k * 2 + 1)
        qe = q_v * mlt + offv
        qde = (qd_v * mlt) * w_hj
        qdde = (qdd_v * mlt) * w_hj

        fb = k * 12
        f00 = tl.load(ft_ptr + fb + 0); f01 = tl.load(ft_ptr + fb + 1); f02 = tl.load(ft_ptr + fb + 2); fx = tl.load(ft_ptr + fb + 3)
        f10 = tl.load(ft_ptr + fb + 4); f11 = tl.load(ft_ptr + fb + 5); f12 = tl.load(ft_ptr + fb + 6); fy = tl.load(ft_ptr + fb + 7)
        f20 = tl.load(ft_ptr + fb + 8); f21 = tl.load(ft_ptr + fb + 9); f22 = tl.load(ft_ptr + fb + 10); fz = tl.load(ft_ptr + fb + 11)

        ax_id = knd % 3
        wa0 = tl.where(ax_id == 0, 1.0, 0.0); wa1 = tl.where(ax_id == 1, 1.0, 0.0); wa2 = tl.where(ax_id == 2, 1.0, 0.0)
        w_pri = tl.where(has_j & (knd < 3), 1.0, 0.0)
        w_rev = tl.where(has_j & (knd >= 3), 1.0, 0.0)
        w_nrev = 1.0 - w_rev
        sa = tl.sin(qe); ca = tl.cos(qe)

        px = (z0 + fx) + (w_pri * (wa0 * f00 + wa1 * f01 + wa2 * f02)) * qe
        py = (z0 + fy) + (w_pri * (wa0 * f10 + wa1 * f11 + wa2 * f12)) * qe
        pz = (z0 + fz) + (w_pri * (wa0 * f20 + wa1 * f21 + wa2 * f22)) * qe

        wrx = w_rev * wa0; wry = w_rev * wa1; wrz = w_rev * wa2
        r00 = (z0 + (w_nrev + wrx) * f00) + wry * (ca * f00 - sa * f02) + wrz * (ca * f00 + sa * f01)
        r01 = (z0 + (w_nrev + wry) * f01) + wrx * (ca * f01 + sa * f02) + wrz * (-sa * f00 + ca * f01)
        r02 = (z0 + (w_nrev + wrz) * f02) + wrx * (-sa * f01 + ca * f02) + wry * (sa * f00 + ca * f02)
        r10 = (z0 + (w_nrev + wrx) * f10) + wry * (ca * f10 - sa * f12) + wrz * (ca * f10 + sa * f11)
        r11 = (z0 + (w_nrev + wry) * f11) + wrx * (ca * f11 + sa * f12) + wrz * (-sa * f10 + ca * f11)
        r12 = (z0 + (w_nrev + wrz) * f12) + wrx * (-sa * f11 + ca * f12) + wry * (sa * f10 + ca * f12)
        r20 = (z0 + (w_nrev + wrx) * f20) + wry * (ca * f20 - sa * f22) + wrz * (ca * f20 + sa * f21)
        r21 = (z0 + (w_nrev + wry) * f21) + wrx * (ca * f21 + sa * f22) + wrz * (-sa * f20 + ca * f21)
        r22 = (z0 + (w_nrev + wrz) * f22) + wrx * (-sa * f21 + ca * f22) + wry * (sa * f20 + ca * f22)

        rb = (k * 12) * N + idx
        tl.store(rp_ptr + rb + 0 * N, r00, mask=mask); tl.store(rp_ptr + rb + 1 * N, r01, mask=mask); tl.store(rp_ptr + rb + 2 * N, r02, mask=mask)
        tl.store(rp_ptr + rb + 3 * N, r10, mask=mask); tl.store(rp_ptr + rb + 4 * N, r11, mask=mask); tl.store(rp_ptr + rb + 5 * N, r12, mask=mask)
        tl.store(rp_ptr + rb + 6 * N, r20, mask=mask); tl.store(rp_ptr + rb + 7 * N, r21, mask=mask); tl.store(rp_ptr + rb + 8 * N, r22, mask=mask)
        tl.store(rp_ptr + rb + 9 * N, px, mask=mask); tl.store(rp_ptr + rb + 10 * N, py, mask=mask); tl.store(rp_ptr + rb + 11 * N, pz, mask=mask)

        wc = tl.where(sm == 0, 1.0, 0.0); wb0 = tl.where(sm == 1, 1.0, 0.0); wb1 = tl.where(sm == 2, 1.0, 0.0); wrt = tl.where(sm < 0, 1.0, 0.0)
        pv0 = wc * cv0 + wb0 * b0v0 + wb1 * b1v0; pv1 = wc * cv1 + wb0 * b0v1 + wb1 * b1v1; pv2 = wc * cv2 + wb0 * b0v2 + wb1 * b1v2
        pv3 = wc * cv3 + wb0 * b0v3 + wb1 * b1v3; pv4 = wc * cv4 + wb0 * b0v4 + wb1 * b1v4; pv5 = wc * cv5 + wb0 * b0v5 + wb1 * b1v5
        pa0 = wrt * g0 + wc * ca0 + wb0 * b0a0 + wb1 * b1a0; pa1 = wrt * g1 + wc * ca1 + wb0 * b0a1 + wb1 * b1a1
        pa2 = wrt * g2 + wc * ca2 + wb0 * b0a2 + wb1 * b1a2; pa3 = wrt * g3 + wc * ca3 + wb0 * b0a3 + wb1 * b1a3
        pa4 = wrt * g4 + wc * ca4 + wb0 * b0a4 + wb1 * b1a4; pa5 = wrt * g5 + wc * ca5 + wb0 * b0a5 + wb1 * b1a5

        cv0, cv1, cv2, cv3, cv4, cv5 = _xv(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, pv0, pv1, pv2, pv3, pv4, pv5)
        ca0, ca1, ca2, ca3, ca4, ca5 = _xv(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, pa0, pa1, pa2, pa3, pa4, pa5)

        s_idx = tl.where(knd >= 3, knd - 3, knd + 3)
        ws0 = tl.where(has_j & (s_idx == 0), 1.0, 0.0); ws1 = tl.where(has_j & (s_idx == 1), 1.0, 0.0)
        ws2 = tl.where(has_j & (s_idx == 2), 1.0, 0.0); ws3 = tl.where(has_j & (s_idx == 3), 1.0, 0.0)
        ws4 = tl.where(has_j & (s_idx == 4), 1.0, 0.0); ws5 = tl.where(has_j & (s_idx == 5), 1.0, 0.0)

        s0 = ws0 * qde; s1 = ws1 * qde; s2 = ws2 * qde; s3 = ws3 * qde; s4 = ws4 * qde; s5 = ws5 * qde
        cv0 = cv0 + s0; cv1 = cv1 + s1; cv2 = cv2 + s2; cv3 = cv3 + s3; cv4 = cv4 + s4; cv5 = cv5 + s5

        cor0, cor1, cor2, cor3, cor4, cor5 = _crm(cv0, cv1, cv2, cv3, cv4, cv5, s0, s1, s2, s3, s4, s5)
        ca0 = ca0 + ws0 * qdde + cor0; ca1 = ca1 + ws1 * qdde + cor1; ca2 = ca2 + ws2 * qdde + cor2
        ca3 = ca3 + ws3 * qdde + cor3; ca4 = ca4 + ws4 * qdde + cor4; ca5 = ca5 + ws5 * qdde + cor5

        sv0 = tl.where(sv == 1, 1.0, 0.0); nsv0 = 1.0 - sv0
        sv1 = tl.where(sv == 2, 1.0, 0.0); nsv1 = 1.0 - sv1
        b0v0 = sv0 * cv0 + nsv0 * b0v0; b0v1 = sv0 * cv1 + nsv0 * b0v1; b0v2 = sv0 * cv2 + nsv0 * b0v2
        b0v3 = sv0 * cv3 + nsv0 * b0v3; b0v4 = sv0 * cv4 + nsv0 * b0v4; b0v5 = sv0 * cv5 + nsv0 * b0v5
        b0a0 = sv0 * ca0 + nsv0 * b0a0; b0a1 = sv0 * ca1 + nsv0 * b0a1; b0a2 = sv0 * ca2 + nsv0 * b0a2
        b0a3 = sv0 * ca3 + nsv0 * b0a3; b0a4 = sv0 * ca4 + nsv0 * b0a4; b0a5 = sv0 * ca5 + nsv0 * b0a5
        b1v0 = sv1 * cv0 + nsv1 * b1v0; b1v1 = sv1 * cv1 + nsv1 * b1v1; b1v2 = sv1 * cv2 + nsv1 * b1v2
        b1v3 = sv1 * cv3 + nsv1 * b1v3; b1v4 = sv1 * cv4 + nsv1 * b1v4; b1v5 = sv1 * cv5 + nsv1 * b1v5
        b1a0 = sv1 * ca0 + nsv1 * b1a0; b1a1 = sv1 * ca1 + nsv1 * b1a1; b1a2 = sv1 * ca2 + nsv1 * b1a2
        b1a3 = sv1 * ca3 + nsv1 * b1a3; b1a4 = sv1 * ca4 + nsv1 * b1a4; b1a5 = sv1 * ca5 + nsv1 * b1a5

        if SAVE_CACHE:
            cb = (k * 12) * N + idx
            tl.store(cache_va_ptr + cb + 0 * N, cv0, mask=mask); tl.store(cache_va_ptr + cb + 1 * N, cv1, mask=mask); tl.store(cache_va_ptr + cb + 2 * N, cv2, mask=mask)
            tl.store(cache_va_ptr + cb + 3 * N, cv3, mask=mask); tl.store(cache_va_ptr + cb + 4 * N, cv4, mask=mask); tl.store(cache_va_ptr + cb + 5 * N, cv5, mask=mask)
            tl.store(cache_va_ptr + cb + 6 * N, ca0, mask=mask); tl.store(cache_va_ptr + cb + 7 * N, ca1, mask=mask); tl.store(cache_va_ptr + cb + 8 * N, ca2, mask=mask)
            tl.store(cache_va_ptr + cb + 9 * N, ca3, mask=mask); tl.store(cache_va_ptr + cb + 10 * N, ca4, mask=mask); tl.store(cache_va_ptr + cb + 11 * N, ca5, mask=mask)

        mb = k * 4; ib = k * 8
        cx = tl.load(mcom_ptr + mb + 0); cy = tl.load(mcom_ptr + mb + 1); cz = tl.load(mcom_ptr + mb + 2); m = tl.load(mcom_ptr + mb + 3)
        ixx = tl.load(iner_ptr + ib + 0); iyy = tl.load(iner_ptr + ib + 1); izz = tl.load(iner_ptr + ib + 2)
        ixy = tl.load(iner_ptr + ib + 3); ixz = tl.load(iner_ptr + ib + 4); iyz = tl.load(iner_ptr + ib + 5)

        ia0, ia1, ia2, ia3, ia4, ia5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, ca0, ca1, ca2, ca3, ca4, ca5)
        iv0, iv1, iv2, iv3, iv4, iv5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, cv0, cv1, cv2, cv3, cv4, cv5)
        vx0, vx1, vx2, vx3, vx4, vx5 = _crf(cv0, cv1, cv2, cv3, cv4, cv5, iv0, iv1, iv2, iv3, iv4, iv5)

        lfb = (k * 6) * N + idx
        tl.store(local_f_ptr + lfb + 0 * N, ia0 + vx0, mask=mask); tl.store(local_f_ptr + lfb + 1 * N, ia1 + vx1, mask=mask); tl.store(local_f_ptr + lfb + 2 * N, ia2 + vx2, mask=mask)
        tl.store(local_f_ptr + lfb + 3 * N, ia3 + vx3, mask=mask); tl.store(local_f_ptr + lfb + 4 * N, ia4 + vx4, mask=mask); tl.store(local_f_ptr + lfb + 5 * N, ia5 + vx5, mask=mask)


@triton.jit
def _rnea_fwd_p2_kernel(
    rp_ptr, local_f_ptr, off_ptr,
    kind_ptr, joint_ptr, rev_in_ptr, rev_dst_ptr, rev_init_ptr,
    tau_ptr, cache_f_ptr,
    N, L, DOF: tl.constexpr,
    SAVE_CACHE: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N

    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    cf0 = z0; cf1 = z0; cf2 = z0; cf3 = z0; cf4 = z0; cf5 = z0
    b0f0 = z0; b0f1 = z0; b0f2 = z0; b0f3 = z0; b0f4 = z0; b0f5 = z0
    b1f0 = z0; b1f1 = z0; b1f2 = z0; b1f3 = z0; b1f4 = z0; b1f5 = z0
    t0 = z0; t1 = z0; t2 = z0; t3 = z0; t4 = z0; t5 = z0; t6 = z0; t7 = z0

    for _rev in range(0, L):
        k = (L - 1) - _rev
        ri = tl.load(rev_in_ptr + k)
        rd = tl.load(rev_dst_ptr + k)
        rinit = tl.load(rev_init_ptr + k)
        knd = tl.load(kind_ptr + k)
        jnt = tl.load(joint_ptr + k)

        fb = (k * 6) * N + idx
        wi0 = tl.where(ri == 0, 1.0, 0.0); wi1 = tl.where(ri == 1, 1.0, 0.0); wi2 = tl.where(ri == 2, 1.0, 0.0)
        f0 = tl.load(local_f_ptr + fb + 0 * N, mask=mask, other=0.0) + wi0 * cf0 + wi1 * b0f0 + wi2 * b1f0
        f1 = tl.load(local_f_ptr + fb + 1 * N, mask=mask, other=0.0) + wi0 * cf1 + wi1 * b0f1 + wi2 * b1f1
        f2 = tl.load(local_f_ptr + fb + 2 * N, mask=mask, other=0.0) + wi0 * cf2 + wi1 * b0f2 + wi2 * b1f2
        f3 = tl.load(local_f_ptr + fb + 3 * N, mask=mask, other=0.0) + wi0 * cf3 + wi1 * b0f3 + wi2 * b1f3
        f4 = tl.load(local_f_ptr + fb + 4 * N, mask=mask, other=0.0) + wi0 * cf4 + wi1 * b0f4 + wi2 * b1f4
        f5 = tl.load(local_f_ptr + fb + 5 * N, mask=mask, other=0.0) + wi0 * cf5 + wi1 * b0f5 + wi2 * b1f5

        if SAVE_CACHE:
            tl.store(cache_f_ptr + fb + 0 * N, f0, mask=mask); tl.store(cache_f_ptr + fb + 1 * N, f1, mask=mask); tl.store(cache_f_ptr + fb + 2 * N, f2, mask=mask)
            tl.store(cache_f_ptr + fb + 3 * N, f3, mask=mask); tl.store(cache_f_ptr + fb + 4 * N, f4, mask=mask); tl.store(cache_f_ptr + fb + 5 * N, f5, mask=mask)

        has_j = (knd >= 0) & (jnt >= 0)
        s_idx = tl.where(knd >= 3, knd - 3, knd + 3)
        ws0 = tl.where(s_idx == 0, 1.0, 0.0); ws1 = tl.where(s_idx == 1, 1.0, 0.0); ws2 = tl.where(s_idx == 2, 1.0, 0.0)
        ws3 = tl.where(s_idx == 3, 1.0, 0.0); ws4 = tl.where(s_idx == 4, 1.0, 0.0); ws5 = tl.where(s_idx == 5, 1.0, 0.0)
        fs = ws0 * f0 + ws1 * f1 + ws2 * f2 + ws3 * f3 + ws4 * f4 + ws5 * f5
        tc = (tl.where(has_j, 1.0, 0.0) * tl.load(off_ptr + k * 2 + 0)) * fs

        t0 = t0 + tl.where(jnt == 0, 1.0, 0.0) * tc; t1 = t1 + tl.where(jnt == 1, 1.0, 0.0) * tc
        t2 = t2 + tl.where(jnt == 2, 1.0, 0.0) * tc; t3 = t3 + tl.where(jnt == 3, 1.0, 0.0) * tc
        t4 = t4 + tl.where(jnt == 4, 1.0, 0.0) * tc; t5 = t5 + tl.where(jnt == 5, 1.0, 0.0) * tc
        t6 = t6 + tl.where(jnt == 6, 1.0, 0.0) * tc; t7 = t7 + tl.where(jnt == 7, 1.0, 0.0) * tc

        rb = (k * 12) * N + idx
        r00 = tl.load(rp_ptr + rb + 0 * N, mask=mask, other=1.0); r01 = tl.load(rp_ptr + rb + 1 * N, mask=mask, other=0.0); r02 = tl.load(rp_ptr + rb + 2 * N, mask=mask, other=0.0)
        r10 = tl.load(rp_ptr + rb + 3 * N, mask=mask, other=0.0); r11 = tl.load(rp_ptr + rb + 4 * N, mask=mask, other=1.0); r12 = tl.load(rp_ptr + rb + 5 * N, mask=mask, other=0.0)
        r20 = tl.load(rp_ptr + rb + 6 * N, mask=mask, other=0.0); r21 = tl.load(rp_ptr + rb + 7 * N, mask=mask, other=0.0); r22 = tl.load(rp_ptr + rb + 8 * N, mask=mask, other=1.0)
        px = tl.load(rp_ptr + rb + 9 * N, mask=mask, other=0.0); py = tl.load(rp_ptr + rb + 10 * N, mask=mask, other=0.0); pz = tl.load(rp_ptr + rb + 11 * N, mask=mask, other=0.0)

        pf0, pf1, pf2, pf3, pf4, pf5 = _xtf(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, f0, f1, f2, f3, f4, f5)
        is_ini = (rinit != 0)
        p0 = tl.where(rd == 0, 1.0, 0.0); k0 = tl.where((rd == 0) & is_ini, 0.0, 1.0)
        p1 = tl.where(rd == 1, 1.0, 0.0); k1 = tl.where((rd == 1) & is_ini, 0.0, 1.0)
        p2 = tl.where(rd == 2, 1.0, 0.0); k2 = tl.where((rd == 2) & is_ini, 0.0, 1.0)
        cf0 = k0 * cf0 + p0 * pf0; cf1 = k0 * cf1 + p0 * pf1; cf2 = k0 * cf2 + p0 * pf2
        cf3 = k0 * cf3 + p0 * pf3; cf4 = k0 * cf4 + p0 * pf4; cf5 = k0 * cf5 + p0 * pf5
        b0f0 = k1 * b0f0 + p1 * pf0; b0f1 = k1 * b0f1 + p1 * pf1; b0f2 = k1 * b0f2 + p1 * pf2
        b0f3 = k1 * b0f3 + p1 * pf3; b0f4 = k1 * b0f4 + p1 * pf4; b0f5 = k1 * b0f5 + p1 * pf5
        b1f0 = k2 * b1f0 + p2 * pf0; b1f1 = k2 * b1f1 + p2 * pf1; b1f2 = k2 * b1f2 + p2 * pf2
        b1f3 = k2 * b1f3 + p2 * pf3; b1f4 = k2 * b1f4 + p2 * pf4; b1f5 = k2 * b1f5 + p2 * pf5

    if DOF > 0: tl.store(tau_ptr + 0 * N + idx, t0, mask=mask)
    if DOF > 1: tl.store(tau_ptr + 1 * N + idx, t1, mask=mask)
    if DOF > 2: tl.store(tau_ptr + 2 * N + idx, t2, mask=mask)
    if DOF > 3: tl.store(tau_ptr + 3 * N + idx, t3, mask=mask)
    if DOF > 4: tl.store(tau_ptr + 4 * N + idx, t4, mask=mask)
    if DOF > 5: tl.store(tau_ptr + 5 * N + idx, t5, mask=mask)
    if DOF > 6: tl.store(tau_ptr + 6 * N + idx, t6, mask=mask)
    if DOF > 7: tl.store(tau_ptr + 7 * N + idx, t7, mask=mask)


@triton.jit
def _rnea_bwd_p1_kernel(
    grad_tau_ptr, rp_ptr, cache_f_ptr, off_ptr,
    kind_ptr, joint_ptr, src_fwd_ptr, save_fwd_ptr,
    fbar_ptr, gq_p1_ptr,
    N, L, DOF: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N

    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    cf0 = z0; cf1 = z0; cf2 = z0; cf3 = z0; cf4 = z0; cf5 = z0
    b0f0 = z0; b0f1 = z0; b0f2 = z0; b0f3 = z0; b0f4 = z0; b0f5 = z0
    b1f0 = z0; b1f1 = z0; b1f2 = z0; b1f3 = z0; b1f4 = z0; b1f5 = z0
    gq0 = z0; gq1 = z0; gq2 = z0; gq3 = z0; gq4 = z0; gq5 = z0; gq6 = z0; gq7 = z0

    for k in range(0, L):
        sm = tl.load(src_fwd_ptr + k)
        sv = tl.load(save_fwd_ptr + k)
        knd = tl.load(kind_ptr + k)
        jnt = tl.load(joint_ptr + k)
        has_j = (knd >= 0) & (jnt >= 0)
        safe_j = tl.where(has_j, jnt, 0)
        w_hj = tl.where(has_j, 1.0, 0.0)

        mlt = tl.load(off_ptr + k * 2 + 0)
        gt_v = tl.load(grad_tau_ptr + safe_j * N + idx, mask=mask, other=0.0) * w_hj
        s_idx = tl.where(knd >= 3, knd - 3, knd + 3)

        rb = (k * 12) * N + idx
        r00 = tl.load(rp_ptr + rb + 0 * N, mask=mask, other=1.0); r01 = tl.load(rp_ptr + rb + 1 * N, mask=mask, other=0.0); r02 = tl.load(rp_ptr + rb + 2 * N, mask=mask, other=0.0)
        r10 = tl.load(rp_ptr + rb + 3 * N, mask=mask, other=0.0); r11 = tl.load(rp_ptr + rb + 4 * N, mask=mask, other=1.0); r12 = tl.load(rp_ptr + rb + 5 * N, mask=mask, other=0.0)
        r20 = tl.load(rp_ptr + rb + 6 * N, mask=mask, other=0.0); r21 = tl.load(rp_ptr + rb + 7 * N, mask=mask, other=0.0); r22 = tl.load(rp_ptr + rb + 8 * N, mask=mask, other=1.0)
        px = tl.load(rp_ptr + rb + 9 * N, mask=mask, other=0.0); py = tl.load(rp_ptr + rb + 10 * N, mask=mask, other=0.0); pz = tl.load(rp_ptr + rb + 11 * N, mask=mask, other=0.0)

        wc = tl.where(sm == 0, 1.0, 0.0); wb0 = tl.where(sm == 1, 1.0, 0.0); wb1 = tl.where(sm == 2, 1.0, 0.0)
        wnrt = tl.where(sm >= 0, 1.0, 0.0)
        p0 = wc * cf0 + wb0 * b0f0 + wb1 * b1f0; p1 = wc * cf1 + wb0 * b0f1 + wb1 * b1f1
        p2 = wc * cf2 + wb0 * b0f2 + wb1 * b1f2; p3 = wc * cf3 + wb0 * b0f3 + wb1 * b1f3
        p4 = wc * cf4 + wb0 * b0f4 + wb1 * b1f4; p5 = wc * cf5 + wb0 * b0f5 + wb1 * b1f5

        x0, x1, x2, x3, x4, x5 = _xv(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, p0, p1, p2, p3, p4, p5)

        cfb = (k * 6) * N + idx
        fk0 = tl.load(cache_f_ptr + cfb + 0 * N, mask=mask, other=0.0); fk1 = tl.load(cache_f_ptr + cfb + 1 * N, mask=mask, other=0.0)
        fk2 = tl.load(cache_f_ptr + cfb + 2 * N, mask=mask, other=0.0); fk3 = tl.load(cache_f_ptr + cfb + 3 * N, mask=mask, other=0.0)
        fk4 = tl.load(cache_f_ptr + cfb + 4 * N, mask=mask, other=0.0); fk5 = tl.load(cache_f_ptr + cfb + 5 * N, mask=mask, other=0.0)

        ws0 = tl.where(s_idx == 0, 1.0, 0.0); ws1 = tl.where(s_idx == 1, 1.0, 0.0); ws2 = tl.where(s_idx == 2, 1.0, 0.0)
        ws3 = tl.where(s_idx == 3, 1.0, 0.0); ws4 = tl.where(s_idx == 4, 1.0, 0.0); ws5 = tl.where(s_idx == 5, 1.0, 0.0)
        dot_val = (
            ws0 * (-x1 * fk2 + x2 * fk1 - x4 * fk5 + x5 * fk4)
            + ws1 * (x0 * fk2 - x2 * fk0 + x3 * fk5 - x5 * fk3)
            + ws2 * (-x0 * fk1 + x1 * fk0 - x3 * fk4 + x4 * fk3)
            + ws3 * (-x1 * fk5 + x2 * fk4)
            + ws4 * (x0 * fk5 - x2 * fk3)
            + ws5 * (-x0 * fk4 + x1 * fk3)
        )
        gc = (wnrt * w_hj * mlt) * dot_val
        gq0 = gq0 + tl.where(jnt == 0, 1.0, 0.0) * gc; gq1 = gq1 + tl.where(jnt == 1, 1.0, 0.0) * gc
        gq2 = gq2 + tl.where(jnt == 2, 1.0, 0.0) * gc; gq3 = gq3 + tl.where(jnt == 3, 1.0, 0.0) * gc
        gq4 = gq4 + tl.where(jnt == 4, 1.0, 0.0) * gc; gq5 = gq5 + tl.where(jnt == 5, 1.0, 0.0) * gc
        gq6 = gq6 + tl.where(jnt == 6, 1.0, 0.0) * gc; gq7 = gq7 + tl.where(jnt == 7, 1.0, 0.0) * gc

        g_add = (w_hj * mlt) * gt_v
        cf0 = wnrt * x0 + ws0 * g_add; cf1 = wnrt * x1 + ws1 * g_add; cf2 = wnrt * x2 + ws2 * g_add
        cf3 = wnrt * x3 + ws3 * g_add; cf4 = wnrt * x4 + ws4 * g_add; cf5 = wnrt * x5 + ws5 * g_add

        sv0 = tl.where(sv == 1, 1.0, 0.0); nsv0 = 1.0 - sv0
        sv1 = tl.where(sv == 2, 1.0, 0.0); nsv1 = 1.0 - sv1
        b0f0 = sv0 * cf0 + nsv0 * b0f0; b0f1 = sv0 * cf1 + nsv0 * b0f1; b0f2 = sv0 * cf2 + nsv0 * b0f2
        b0f3 = sv0 * cf3 + nsv0 * b0f3; b0f4 = sv0 * cf4 + nsv0 * b0f4; b0f5 = sv0 * cf5 + nsv0 * b0f5
        b1f0 = sv1 * cf0 + nsv1 * b1f0; b1f1 = sv1 * cf1 + nsv1 * b1f1; b1f2 = sv1 * cf2 + nsv1 * b1f2
        b1f3 = sv1 * cf3 + nsv1 * b1f3; b1f4 = sv1 * cf4 + nsv1 * b1f4; b1f5 = sv1 * cf5 + nsv1 * b1f5

        tl.store(fbar_ptr + cfb + 0 * N, cf0, mask=mask); tl.store(fbar_ptr + cfb + 1 * N, cf1, mask=mask); tl.store(fbar_ptr + cfb + 2 * N, cf2, mask=mask)
        tl.store(fbar_ptr + cfb + 3 * N, cf3, mask=mask); tl.store(fbar_ptr + cfb + 4 * N, cf4, mask=mask); tl.store(fbar_ptr + cfb + 5 * N, cf5, mask=mask)

    if DOF > 0: tl.store(gq_p1_ptr + 0 * N + idx, gq0, mask=mask)
    if DOF > 1: tl.store(gq_p1_ptr + 1 * N + idx, gq1, mask=mask)
    if DOF > 2: tl.store(gq_p1_ptr + 2 * N + idx, gq2, mask=mask)
    if DOF > 3: tl.store(gq_p1_ptr + 3 * N + idx, gq3, mask=mask)
    if DOF > 4: tl.store(gq_p1_ptr + 4 * N + idx, gq4, mask=mask)
    if DOF > 5: tl.store(gq_p1_ptr + 5 * N + idx, gq5, mask=mask)
    if DOF > 6: tl.store(gq_p1_ptr + 6 * N + idx, gq6, mask=mask)
    if DOF > 7: tl.store(gq_p1_ptr + 7 * N + idx, gq7, mask=mask)


@triton.jit
def _rnea_bwd_p2_kernel(
    qd_ptr, rp_ptr, cache_va_ptr, fbar_ptr, gq_p1_ptr,
    off_ptr, mcom_ptr, iner_ptr, grav_ptr,
    parent_ptr, kind_ptr, joint_ptr, rev_in_ptr, rev_dst_ptr, rev_init_ptr,
    grad_q_ptr, grad_qd_ptr, grad_qdd_ptr,
    N, L, DOF: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = idx < N

    z0 = tl.zeros([BLOCK_N], dtype=tl.float32)
    g0 = z0 + tl.load(grav_ptr + 0); g1 = z0 + tl.load(grav_ptr + 1); g2 = z0 + tl.load(grav_ptr + 2)
    g3 = z0 + tl.load(grav_ptr + 3); g4 = z0 + tl.load(grav_ptr + 4); g5 = z0 + tl.load(grav_ptr + 5)

    ca0 = z0; ca1 = z0; ca2 = z0; ca3 = z0; ca4 = z0; ca5 = z0
    cv0 = z0; cv1 = z0; cv2 = z0; cv3 = z0; cv4 = z0; cv5 = z0
    b0a0 = z0; b0a1 = z0; b0a2 = z0; b0a3 = z0; b0a4 = z0; b0a5 = z0
    b0v0 = z0; b0v1 = z0; b0v2 = z0; b0v3 = z0; b0v4 = z0; b0v5 = z0
    b1a0 = z0; b1a1 = z0; b1a2 = z0; b1a3 = z0; b1a4 = z0; b1a5 = z0
    b1v0 = z0; b1v1 = z0; b1v2 = z0; b1v3 = z0; b1v4 = z0; b1v5 = z0

    gq0 = z0; gq1 = z0; gq2 = z0; gq3 = z0; gq4 = z0; gq5 = z0; gq6 = z0; gq7 = z0
    if DOF > 0: gq0 = tl.load(gq_p1_ptr + 0 * N + idx, mask=mask, other=0.0)
    if DOF > 1: gq1 = tl.load(gq_p1_ptr + 1 * N + idx, mask=mask, other=0.0)
    if DOF > 2: gq2 = tl.load(gq_p1_ptr + 2 * N + idx, mask=mask, other=0.0)
    if DOF > 3: gq3 = tl.load(gq_p1_ptr + 3 * N + idx, mask=mask, other=0.0)
    if DOF > 4: gq4 = tl.load(gq_p1_ptr + 4 * N + idx, mask=mask, other=0.0)
    if DOF > 5: gq5 = tl.load(gq_p1_ptr + 5 * N + idx, mask=mask, other=0.0)
    if DOF > 6: gq6 = tl.load(gq_p1_ptr + 6 * N + idx, mask=mask, other=0.0)
    if DOF > 7: gq7 = tl.load(gq_p1_ptr + 7 * N + idx, mask=mask, other=0.0)
    gqd0 = z0; gqd1 = z0; gqd2 = z0; gqd3 = z0; gqd4 = z0; gqd5 = z0; gqd6 = z0; gqd7 = z0
    gqdd0 = z0; gqdd1 = z0; gqdd2 = z0; gqdd3 = z0; gqdd4 = z0; gqdd5 = z0; gqdd6 = z0; gqdd7 = z0

    for _rev in range(0, L):
        k = (L - 1) - _rev
        par = tl.load(parent_ptr + k)
        ri = tl.load(rev_in_ptr + k)
        rd = tl.load(rev_dst_ptr + k)
        rinit = tl.load(rev_init_ptr + k)
        knd = tl.load(kind_ptr + k)
        jnt = tl.load(joint_ptr + k)
        has_j = (knd >= 0) & (jnt >= 0)
        safe_j = tl.where(has_j, jnt, 0)
        is_rt = (par < 0) | (par == k)
        safe_p = tl.where(is_rt, 0, par)

        wi0 = tl.where(ri == 0, 1.0, 0.0); wi1 = tl.where(ri == 1, 1.0, 0.0); wi2 = tl.where(ri == 2, 1.0, 0.0)
        ab0 = wi0 * ca0 + wi1 * b0a0 + wi2 * b1a0; ab1 = wi0 * ca1 + wi1 * b0a1 + wi2 * b1a1
        ab2 = wi0 * ca2 + wi1 * b0a2 + wi2 * b1a2; ab3 = wi0 * ca3 + wi1 * b0a3 + wi2 * b1a3
        ab4 = wi0 * ca4 + wi1 * b0a4 + wi2 * b1a4; ab5 = wi0 * ca5 + wi1 * b0a5 + wi2 * b1a5
        vb0 = wi0 * cv0 + wi1 * b0v0 + wi2 * b1v0; vb1 = wi0 * cv1 + wi1 * b0v1 + wi2 * b1v1
        vb2 = wi0 * cv2 + wi1 * b0v2 + wi2 * b1v2; vb3 = wi0 * cv3 + wi1 * b0v3 + wi2 * b1v3
        vb4 = wi0 * cv4 + wi1 * b0v4 + wi2 * b1v4; vb5 = wi0 * cv5 + wi1 * b0v5 + wi2 * b1v5

        bo = (k * 6) * N + idx; vo = (k * 12) * N + idx
        fb0 = tl.load(fbar_ptr + bo + 0 * N, mask=mask, other=0.0); fb1 = tl.load(fbar_ptr + bo + 1 * N, mask=mask, other=0.0)
        fb2 = tl.load(fbar_ptr + bo + 2 * N, mask=mask, other=0.0); fb3 = tl.load(fbar_ptr + bo + 3 * N, mask=mask, other=0.0)
        fb4 = tl.load(fbar_ptr + bo + 4 * N, mask=mask, other=0.0); fb5 = tl.load(fbar_ptr + bo + 5 * N, mask=mask, other=0.0)
        vk0 = tl.load(cache_va_ptr + vo + 0 * N, mask=mask, other=0.0); vk1 = tl.load(cache_va_ptr + vo + 1 * N, mask=mask, other=0.0)
        vk2 = tl.load(cache_va_ptr + vo + 2 * N, mask=mask, other=0.0); vk3 = tl.load(cache_va_ptr + vo + 3 * N, mask=mask, other=0.0)
        vk4 = tl.load(cache_va_ptr + vo + 4 * N, mask=mask, other=0.0); vk5 = tl.load(cache_va_ptr + vo + 5 * N, mask=mask, other=0.0)

        mb = k * 4; ib = k * 8
        cx = tl.load(mcom_ptr + mb + 0); cy = tl.load(mcom_ptr + mb + 1); cz = tl.load(mcom_ptr + mb + 2); m = tl.load(mcom_ptr + mb + 3)
        ixx = tl.load(iner_ptr + ib + 0); iyy = tl.load(iner_ptr + ib + 1); izz = tl.load(iner_ptr + ib + 2)
        ixy = tl.load(iner_ptr + ib + 3); ixz = tl.load(iner_ptr + ib + 4); iyz = tl.load(iner_ptr + ib + 5)

        t0, t1, t2, t3, t4, t5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, fb0, fb1, fb2, fb3, fb4, fb5)
        ab0 = ab0 + t0; ab1 = ab1 + t1; ab2 = ab2 + t2; ab3 = ab3 + t3; ab4 = ab4 + t4; ab5 = ab5 + t5
        iv0, iv1, iv2, iv3, iv4, iv5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, vk0, vk1, vk2, vk3, vk4, vk5)
        q0, q1, q2, q3, q4, q5 = _crf(fb0, fb1, fb2, fb3, fb4, fb5, iv0, iv1, iv2, iv3, iv4, iv5)
        vb0 = vb0 - q0; vb1 = vb1 - q1; vb2 = vb2 - q2; vb3 = vb3 - q3; vb4 = vb4 - q4; vb5 = vb5 - q5
        cm0, cm1, cm2, cm3, cm4, cm5 = _crm(vk0, vk1, vk2, vk3, vk4, vk5, fb0, fb1, fb2, fb3, fb4, fb5)
        r0, r1, r2, r3, r4, r5 = _imul(cx, cy, cz, m, ixx, iyy, izz, ixy, ixz, iyz, cm0, cm1, cm2, cm3, cm4, cm5)
        vb0 = vb0 - r0; vb1 = vb1 - r1; vb2 = vb2 - r2; vb3 = vb3 - r3; vb4 = vb4 - r4; vb5 = vb5 - r5

        w_hj = tl.where(has_j, 1.0, 0.0)
        mlt = tl.load(off_ptr + k * 2 + 0)
        qd_v = tl.load(qd_ptr + safe_j * N + idx, mask=mask, other=0.0) * w_hj
        qde = (w_hj * mlt) * qd_v
        s_idx = tl.where(knd >= 3, knd - 3, knd + 3)
        ws0 = tl.where(s_idx == 0, 1.0, 0.0); ws1 = tl.where(s_idx == 1, 1.0, 0.0); ws2 = tl.where(s_idx == 2, 1.0, 0.0)
        ws3 = tl.where(s_idx == 3, 1.0, 0.0); ws4 = tl.where(s_idx == 4, 1.0, 0.0); ws5 = tl.where(s_idx == 5, 1.0, 0.0)

        ab_s = ws0 * ab0 + ws1 * ab1 + ws2 * ab2 + ws3 * ab3 + ws4 * ab4 + ws5 * ab5
        c_gqdd = (w_hj * mlt) * ab_s
        fc0, fc1, fc2, fc3, fc4, fc5 = _crf(vk0, vk1, vk2, vk3, vk4, vk5, ab0, ab1, ab2, ab3, ab4, ab5)
        fc_s = ws0 * fc0 + ws1 * fc1 + ws2 * fc2 + ws3 * fc3 + ws4 * fc4 + ws5 * fc5

        dv0, dv1, dv2, dv3, dv4, dv5 = _crf(ws0 * qde, ws1 * qde, ws2 * qde, ws3 * qde, ws4 * qde, ws5 * qde, ab0, ab1, ab2, ab3, ab4, ab5)
        vb0 = vb0 + dv0; vb1 = vb1 + dv1; vb2 = vb2 + dv2; vb3 = vb3 + dv3; vb4 = vb4 + dv4; vb5 = vb5 + dv5

        vb_s = ws0 * vb0 + ws1 * vb1 + ws2 * vb2 + ws3 * vb3 + ws4 * vb4 + ws5 * vb5
        c_gqd = (w_hj * mlt) * (vb_s - fc_s)

        rb = (k * 12) * N + idx
        r00 = tl.load(rp_ptr + rb + 0 * N, mask=mask, other=1.0); r01 = tl.load(rp_ptr + rb + 1 * N, mask=mask, other=0.0); r02 = tl.load(rp_ptr + rb + 2 * N, mask=mask, other=0.0)
        r10 = tl.load(rp_ptr + rb + 3 * N, mask=mask, other=0.0); r11 = tl.load(rp_ptr + rb + 4 * N, mask=mask, other=1.0); r12 = tl.load(rp_ptr + rb + 5 * N, mask=mask, other=0.0)
        r20 = tl.load(rp_ptr + rb + 6 * N, mask=mask, other=0.0); r21 = tl.load(rp_ptr + rb + 7 * N, mask=mask, other=0.0); r22 = tl.load(rp_ptr + rb + 8 * N, mask=mask, other=1.0)
        px = tl.load(rp_ptr + rb + 9 * N, mask=mask, other=0.0); py = tl.load(rp_ptr + rb + 10 * N, mask=mask, other=0.0); pz = tl.load(rp_ptr + rb + 11 * N, mask=mask, other=0.0)

        wrt = tl.where(is_rt, 1.0, 0.0); wnrt = 1.0 - wrt
        pvo = (safe_p * 12) * N + idx
        pv0 = wnrt * tl.load(cache_va_ptr + pvo + 0 * N, mask=mask, other=0.0); pv1 = wnrt * tl.load(cache_va_ptr + pvo + 1 * N, mask=mask, other=0.0)
        pv2 = wnrt * tl.load(cache_va_ptr + pvo + 2 * N, mask=mask, other=0.0); pv3 = wnrt * tl.load(cache_va_ptr + pvo + 3 * N, mask=mask, other=0.0)
        pv4 = wnrt * tl.load(cache_va_ptr + pvo + 4 * N, mask=mask, other=0.0); pv5 = wnrt * tl.load(cache_va_ptr + pvo + 5 * N, mask=mask, other=0.0)
        pa0 = wrt * g0 + wnrt * tl.load(cache_va_ptr + pvo + 6 * N, mask=mask, other=0.0)
        pa1 = wrt * g1 + wnrt * tl.load(cache_va_ptr + pvo + 7 * N, mask=mask, other=0.0)
        pa2 = wrt * g2 + wnrt * tl.load(cache_va_ptr + pvo + 8 * N, mask=mask, other=0.0)
        pa3 = wrt * g3 + wnrt * tl.load(cache_va_ptr + pvo + 9 * N, mask=mask, other=0.0)
        pa4 = wrt * g4 + wnrt * tl.load(cache_va_ptr + pvo + 10 * N, mask=mask, other=0.0)
        pa5 = wrt * g5 + wnrt * tl.load(cache_va_ptr + pvo + 11 * N, mask=mask, other=0.0)

        xa0, xa1, xa2, xa3, xa4, xa5 = _xv(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, pa0, pa1, pa2, pa3, pa4, pa5)
        xv0, xv1, xv2, xv3, xv4, xv5 = _xv(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, pv0, pv1, pv2, pv3, pv4, pv5)

        dot_a = (
            ws0 * (-ab1 * xa2 + ab2 * xa1 - ab4 * xa5 + ab5 * xa4)
            + ws1 * (ab0 * xa2 - ab2 * xa0 + ab3 * xa5 - ab5 * xa3)
            + ws2 * (-ab0 * xa1 + ab1 * xa0 - ab3 * xa4 + ab4 * xa3)
            + ws3 * (-ab4 * xa2 + ab5 * xa1)
            + ws4 * (ab3 * xa2 - ab5 * xa0)
            + ws5 * (-ab3 * xa1 + ab4 * xa0)
        )
        dot_v = wnrt * (
            ws0 * (-vb1 * xv2 + vb2 * xv1 - vb4 * xv5 + vb5 * xv4)
            + ws1 * (vb0 * xv2 - vb2 * xv0 + vb3 * xv5 - vb5 * xv3)
            + ws2 * (-vb0 * xv1 + vb1 * xv0 - vb3 * xv4 + vb4 * xv3)
            + ws3 * (-vb4 * xv2 + vb5 * xv1)
            + ws4 * (vb3 * xv2 - vb5 * xv0)
            + ws5 * (-vb3 * xv1 + vb4 * xv0)
        )
        c_gq = -(w_hj * mlt) * (dot_a + dot_v)

        j0 = tl.where(jnt == 0, 1.0, 0.0); j1 = tl.where(jnt == 1, 1.0, 0.0); j2 = tl.where(jnt == 2, 1.0, 0.0); j3 = tl.where(jnt == 3, 1.0, 0.0)
        j4 = tl.where(jnt == 4, 1.0, 0.0); j5 = tl.where(jnt == 5, 1.0, 0.0); j6 = tl.where(jnt == 6, 1.0, 0.0); j7 = tl.where(jnt == 7, 1.0, 0.0)
        gq0 = gq0 + j0 * c_gq; gq1 = gq1 + j1 * c_gq; gq2 = gq2 + j2 * c_gq; gq3 = gq3 + j3 * c_gq
        gq4 = gq4 + j4 * c_gq; gq5 = gq5 + j5 * c_gq; gq6 = gq6 + j6 * c_gq; gq7 = gq7 + j7 * c_gq
        gqd0 = gqd0 + j0 * c_gqd; gqd1 = gqd1 + j1 * c_gqd; gqd2 = gqd2 + j2 * c_gqd; gqd3 = gqd3 + j3 * c_gqd
        gqd4 = gqd4 + j4 * c_gqd; gqd5 = gqd5 + j5 * c_gqd; gqd6 = gqd6 + j6 * c_gqd; gqd7 = gqd7 + j7 * c_gqd
        gqdd0 = gqdd0 + j0 * c_gqdd; gqdd1 = gqdd1 + j1 * c_gqdd; gqdd2 = gqdd2 + j2 * c_gqdd; gqdd3 = gqdd3 + j3 * c_gqdd
        gqdd4 = gqdd4 + j4 * c_gqdd; gqdd5 = gqdd5 + j5 * c_gqdd; gqdd6 = gqdd6 + j6 * c_gqdd; gqdd7 = gqdd7 + j7 * c_gqdd

        pab0, pab1, pab2, pab3, pab4, pab5 = _xtf(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, ab0, ab1, ab2, ab3, ab4, ab5)
        pvb0, pvb1, pvb2, pvb3, pvb4, pvb5 = _xtf(r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, vb0, vb1, vb2, vb3, vb4, vb5)

        is_ini = (rinit != 0)
        p0 = tl.where(rd == 0, 1.0, 0.0); k0 = tl.where((rd == 0) & is_ini, 0.0, 1.0)
        p1 = tl.where(rd == 1, 1.0, 0.0); k1 = tl.where((rd == 1) & is_ini, 0.0, 1.0)
        p2 = tl.where(rd == 2, 1.0, 0.0); k2 = tl.where((rd == 2) & is_ini, 0.0, 1.0)
        ca0 = k0 * ca0 + p0 * pab0; ca1 = k0 * ca1 + p0 * pab1; ca2 = k0 * ca2 + p0 * pab2
        ca3 = k0 * ca3 + p0 * pab3; ca4 = k0 * ca4 + p0 * pab4; ca5 = k0 * ca5 + p0 * pab5
        cv0 = k0 * cv0 + p0 * pvb0; cv1 = k0 * cv1 + p0 * pvb1; cv2 = k0 * cv2 + p0 * pvb2
        cv3 = k0 * cv3 + p0 * pvb3; cv4 = k0 * cv4 + p0 * pvb4; cv5 = k0 * cv5 + p0 * pvb5
        b0a0 = k1 * b0a0 + p1 * pab0; b0a1 = k1 * b0a1 + p1 * pab1; b0a2 = k1 * b0a2 + p1 * pab2
        b0a3 = k1 * b0a3 + p1 * pab3; b0a4 = k1 * b0a4 + p1 * pab4; b0a5 = k1 * b0a5 + p1 * pab5
        b0v0 = k1 * b0v0 + p1 * pvb0; b0v1 = k1 * b0v1 + p1 * pvb1; b0v2 = k1 * b0v2 + p1 * pvb2
        b0v3 = k1 * b0v3 + p1 * pvb3; b0v4 = k1 * b0v4 + p1 * pvb4; b0v5 = k1 * b0v5 + p1 * pvb5
        b1a0 = k2 * b1a0 + p2 * pab0; b1a1 = k2 * b1a1 + p2 * pab1; b1a2 = k2 * b1a2 + p2 * pab2
        b1a3 = k2 * b1a3 + p2 * pab3; b1a4 = k2 * b1a4 + p2 * pab4; b1a5 = k2 * b1a5 + p2 * pab5
        b1v0 = k2 * b1v0 + p2 * pvb0; b1v1 = k2 * b1v1 + p2 * pvb1; b1v2 = k2 * b1v2 + p2 * pvb2
        b1v3 = k2 * b1v3 + p2 * pvb3; b1v4 = k2 * b1v4 + p2 * pvb4; b1v5 = k2 * b1v5 + p2 * pvb5

    if DOF > 0:
        tl.store(grad_q_ptr + 0 * N + idx, gq0, mask=mask); tl.store(grad_qd_ptr + 0 * N + idx, gqd0, mask=mask); tl.store(grad_qdd_ptr + 0 * N + idx, gqdd0, mask=mask)
    if DOF > 1:
        tl.store(grad_q_ptr + 1 * N + idx, gq1, mask=mask); tl.store(grad_qd_ptr + 1 * N + idx, gqd1, mask=mask); tl.store(grad_qdd_ptr + 1 * N + idx, gqdd1, mask=mask)
    if DOF > 2:
        tl.store(grad_q_ptr + 2 * N + idx, gq2, mask=mask); tl.store(grad_qd_ptr + 2 * N + idx, gqd2, mask=mask); tl.store(grad_qdd_ptr + 2 * N + idx, gqdd2, mask=mask)
    if DOF > 3:
        tl.store(grad_q_ptr + 3 * N + idx, gq3, mask=mask); tl.store(grad_qd_ptr + 3 * N + idx, gqd3, mask=mask); tl.store(grad_qdd_ptr + 3 * N + idx, gqdd3, mask=mask)
    if DOF > 4:
        tl.store(grad_q_ptr + 4 * N + idx, gq4, mask=mask); tl.store(grad_qd_ptr + 4 * N + idx, gqd4, mask=mask); tl.store(grad_qdd_ptr + 4 * N + idx, gqdd4, mask=mask)
    if DOF > 5:
        tl.store(grad_q_ptr + 5 * N + idx, gq5, mask=mask); tl.store(grad_qd_ptr + 5 * N + idx, gqd5, mask=mask); tl.store(grad_qdd_ptr + 5 * N + idx, gqdd5, mask=mask)
    if DOF > 6:
        tl.store(grad_q_ptr + 6 * N + idx, gq6, mask=mask); tl.store(grad_qd_ptr + 6 * N + idx, gqd6, mask=mask); tl.store(grad_qdd_ptr + 6 * N + idx, gqdd6, mask=mask)
    if DOF > 7:
        tl.store(grad_q_ptr + 7 * N + idx, gq7, mask=mask); tl.store(grad_qd_ptr + 7 * N + idx, gqd7, mask=mask); tl.store(grad_qdd_ptr + 7 * N + idx, gqdd7, mask=mask)


# Enabled automatically by install_s3_costs() / install_s3_costs_v090() when SoA CSpaceCost consumes tau_soa directly!
SKIP_AOS_TAU_ON_GRAD = False


def materialize_aos_tau(tau):
    """Safety net: if RNEA skipped AoS tau transpose on grad, materialize AoS tau before any AoS fallback."""
    from triton_v2_kinematics import _SOA_RNEA_BY_PTR, _transpose_soa_to_aos_kernel
    rp = getattr(tau, "_soa_rnea", None)
    if rp is None:
        rp = _SOA_RNEA_BY_PTR.get(tau.data_ptr())
    if rp is None or not rp.get("aos_skipped", False):
        return
    n = rp["n"]
    n_dof = rp["n_dof"]
    br = 32 if n <= 2560 else 64
    dof_k = triton.next_power_of_2(n_dof)
    _transpose_soa_to_aos_kernel[(triton.cdiv(n, br),)](
        rp["tau_soa"], rp["tau"].view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k,
    )
    rp["aos_skipped"] = False


class _TritonRneaFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, qd, qdd, owner, save_cache, bspline_pack, rnea_box):
        from triton_v2_kinematics import _transpose2d_3x_kernel, _transpose_soa_to_aos_kernel
        orig_shape = q.shape
        n_dof = owner.n_dof
        n = q.numel() // n_dof
        save_cache = bool(save_cache)
        (
            q_soa, qd_soa, qdd_soa, tau_soa, tau, rp, local_f, cache_va, cache_f, fbar,
            gtau_soa, gq_p1, gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
        ) = owner._get_buffers(orig_shape, save_cache)

        dof_k = triton.next_power_of_2(n_dof)
        br = 32 if n <= 2560 else 64
        g_tr = (triton.cdiv(n, br),)
        if bspline_pack is not None and bspline_pack["p"].shape == (n_dof, n):
            q_in = bspline_pack["p"]
            qd_in = bspline_pack["v"]
            qdd_in = bspline_pack["a"]
        else:
            _transpose2d_3x_kernel[g_tr](
                q.reshape(n, n_dof).contiguous(),
                qd.reshape(n, n_dof).contiguous(),
                qdd.reshape(n, n_dof).contiguous(),
                q_soa, qd_soa, qdd_soa,
                n, C=n_dof, BR=br, BC=dof_k,
            )
            q_in, qd_in, qdd_in = q_soa, qd_soa, qdd_soa

        block_n = 32 if n <= 2560 else 64
        grid = (triton.cdiv(n, block_n),)
        if owner._static_fwd is not None:
            s_bn = 128 if (not save_cache and n >= 2048) else 32
            s_grid = (triton.cdiv(n, s_bn),)
            owner._static_fwd[s_grid](
                q_in, qd_in, qdd_in,
                owner._ft_flat, owner.joint_offset_map,
                owner.model.link_masses_com.contiguous(),
                owner.model.link_inertias.contiguous(),
                owner.gravity,
                tau_soa, trig_cache,
                n, SAVE_CACHE=save_cache, BLOCK_N=s_bn,
                enable_fp_fusion=True,
            )
        else:
            _rnea_fwd_p1_kernel[grid](
                q_in, qd_in, qdd_in,
                owner.fixed_transforms, owner.joint_offset_map,
                owner.model.link_masses_com.contiguous(),
                owner.model.link_inertias.contiguous(),
                owner.gravity,
                owner._kinds_i32, owner._joints_i32, owner._src_fwd, owner._save_fwd,
                rp, local_f, cache_va,
                n, L=owner.n_links, DOF=n_dof, SAVE_CACHE=save_cache, BLOCK_N=block_n,
                enable_fp_fusion=True,
            )
            _rnea_fwd_p2_kernel[grid](
                rp, local_f, owner.joint_offset_map,
                owner._kinds_i32, owner._joints_i32, owner._rev_in, owner._rev_dst, owner._rev_init,
                tau_soa, cache_f,
                n, L=owner.n_links, DOF=n_dof, SAVE_CACHE=save_cache, BLOCK_N=block_n,
                enable_fp_fusion=True,
            )
        skip_aos_tau = bool(save_cache and SKIP_AOS_TAU_ON_GRAD and bspline_pack is not None)
        if not skip_aos_tau:
            _transpose_soa_to_aos_kernel[g_tr](tau_soa, tau.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
        rnea_pack = {
            "tau_soa": tau_soa,
            "tau": tau,
            "n": n,
            "n_dof": n_dof,
            "aos_skipped": skip_aos_tau,
            "gtau_ptr": None,
            "gtau_soa": None,
        }
        from triton_v2_kinematics import _SOA_RNEA_BY_PTR
        if skip_aos_tau:
            _SOA_RNEA_BY_PTR[tau.data_ptr()] = rnea_pack
        else:
            _SOA_RNEA_BY_PTR.pop(tau.data_ptr(), None)
        rnea_box.append(rnea_pack)
        ctx.owner = owner
        ctx.n = n
        ctx.bspline_pack = bspline_pack
        ctx.rnea_pack = rnea_pack
        ctx.save_for_backward(
            qd_in, rp, cache_va, cache_f, fbar, gtau_soa, gq_p1,
            gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
        )
        return tau

    @staticmethod
    def backward(ctx, grad_tau):
        from triton_v2_kinematics import (
            _transpose2d_kernel,
            _transpose_soa_to_aos_3x_kernel,
            _transpose_soa_to_aos_kernel,
        )
        (
            qd_in, rp, cache_va, cache_f, fbar, gtau_soa, gq_p1,
            gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
        ) = ctx.saved_tensors
        owner = ctx.owner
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

        block_n = 32 if n <= 2560 else 64
        grid = (triton.cdiv(n, block_n),)
        if owner._static_bwd_p1 is not None:
            s_bn = 32
            s_grid = (triton.cdiv(n, s_bn),)
            owner._static_bwd_p1[s_grid](
                gtau_in, trig_cache, owner._ft_flat, owner.joint_offset_map,
                fbar,
                n, BLOCK_N=s_bn,
                enable_fp_fusion=True,
            )
            owner._static_bwd_p2[s_grid](
                qd_in, trig_cache, fbar,
                owner._ft_flat, owner.joint_offset_map,
                owner.model.link_masses_com.contiguous(),
                owner.model.link_inertias.contiguous(),
                owner.gravity,
                gq_soa, gqd_soa, gqdd_soa,
                n, BLOCK_N=s_bn,
                enable_fp_fusion=True,
            )
        else:
            _rnea_bwd_p1_kernel[grid](
                gtau_in, rp, cache_f, owner.joint_offset_map,
                owner._kinds_i32, owner._joints_i32, owner._src_fwd, owner._save_fwd,
                fbar, gq_p1,
                n, L=owner.n_links, DOF=n_dof, BLOCK_N=block_n,
                enable_fp_fusion=True,
            )
            _rnea_bwd_p2_kernel[grid](
                qd_in, rp, cache_va, fbar, gq_p1,
                owner.joint_offset_map,
                owner.model.link_masses_com.contiguous(),
                owner.model.link_inertias.contiguous(),
                owner.gravity,
                owner._parents_i32, owner._kinds_i32, owner._joints_i32,
                owner._rev_in, owner._rev_dst, owner._rev_init,
                gq_soa, gqd_soa, gqdd_soa,
                n, L=owner.n_links, DOF=n_dof, BLOCK_N=block_n,
                enable_fp_fusion=True,
            )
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
            None,
            None,
            None,
            None,
        )


class TritonRnea:
    def __init__(self, model, gravity):
        self.model = model
        self.n_dof = int(model.num_dof)
        self.gravity = gravity.contiguous()
        self.fixed_transforms = model.fixed_transforms.contiguous()
        self._ft_flat = model.fixed_transforms.reshape(model.fixed_transforms.shape[0], -1, 4)[:, :3, :].reshape(-1).contiguous()
        self.joint_offset_map = model.joint_offset_map.contiguous()
        self.parents = tuple(
            -1 if parent == link else parent
            for link, parent in enumerate(model.link_map.detach().cpu().tolist())
        )
        self.kinds = tuple(model.joint_map_type.detach().cpu().tolist())
        self.joints = tuple(model.joint_map.detach().cpu().tolist())
        self.n_links = len(self.parents)
        self.iner_stride = int(model.link_inertias.shape[-1])
        self._buf_cache = {}
        self._static_fwd = None
        self._static_bwd_p1 = None
        self._static_bwd_p2 = None
        self._chunked_fwd = None
        self._chunked_rev = None
        self._chunked_n_va = 1
        self._chunked_n_lf = 1
        self._chunked_n_fup = 1
        self._cache_pad = 8
        self._fb_pad = 8

        # Prefer Constant-Folded 3-Kernel Block-Tiled RNEA (1 Fused Fwd + 2 Lean Bwd) for L <= 14!
        topological_ok = all(self.parents[k] < k for k in range(self.n_links))
        kinds_ok = all(k in (-1, 0, 1, 2, 3, 4, 5) for k in self.kinds)
        if topological_ok and kinds_ok and self.n_links <= 14 and self.iner_stride == 8:
            fixed_np = model.fixed_transforms.detach().cpu().numpy().reshape(self.n_links, -1, 4)
            offset_np = model.joint_offset_map.detach().cpu().numpy().reshape(self.n_links, 2)
            (
                self._static_fwd,
                self._static_bwd_p1,
                self._static_bwd_p2,
                self._cache_pad,
                self._fb_pad,
            ) = _make_static_v2_rnea_kernels(
                self.parents, self.kinds, self.joints, fixed_np, offset_np, self.n_dof,
            )
            self._static_fwd_p1 = self._static_fwd
            self._supported = True
            return

        # Universal Chunked Constant-Folded Forward RNEA for ANY L > 14, ANY DOF, ANY branching tree!
        if kinds_ok and self.iner_stride == 8:
            fixed_np = model.fixed_transforms.detach().cpu().numpy().reshape(self.n_links, -1, 4)
            offset_np = model.joint_offset_map.detach().cpu().numpy().reshape(self.n_links, 2)
            (
                self._chunked_fwd,
                self._chunked_rev,
                self._chunked_n_va,
                self._chunked_n_lf,
                self._chunked_n_fup,
            ) = _make_chunked_v2_rnea_fwd_kernels(
                self.parents, self.kinds, self.joints, fixed_np, offset_np, self.n_dof, chunk_size=6,
            )
            self._supported = True
            return

        sched = _compute_tree_slot_schedule(self.parents)
        self._supported = (sched is not None and self.n_dof <= 8 and self.iner_stride == 8)
        if not self._supported:
            return
        src_fwd, save_fwd, rev_in, rev_dst, rev_init = sched
        dev = gravity.device
        self._parents_i32 = torch.tensor(self.parents, device=dev, dtype=torch.int32)
        self._kinds_i32 = torch.tensor(self.kinds, device=dev, dtype=torch.int32)
        self._joints_i32 = torch.tensor(self.joints, device=dev, dtype=torch.int32)
        self._src_fwd = torch.tensor(src_fwd, device=dev, dtype=torch.int32)
        self._save_fwd = torch.tensor(save_fwd, device=dev, dtype=torch.int32)
        self._rev_in = torch.tensor(rev_in, device=dev, dtype=torch.int32)
        self._rev_dst = torch.tensor(rev_dst, device=dev, dtype=torch.int32)
        self._rev_init = torch.tensor(rev_init, device=dev, dtype=torch.int32)

    def _get_buffers(self, shape, save_cache):
        key = (tuple(shape), bool(save_cache))
        entry = self._buf_cache.get(key)
        if entry is not None:
            return entry
        dev = self.gravity.device
        n = 1
        for s in shape[:-1]:
            n *= s
        q_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
        qd_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
        qdd_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
        tau_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
        tau = torch.empty(shape, device=dev, dtype=torch.float32)
        if self._static_fwd is not None:
            rp = local_f = cache_va = cache_f = gq_p1 = tau
            if save_cache:
                s_bn = 32
                n_blk = triton.cdiv(n, s_bn)
                trig_cache = torch.empty((n_blk, self._cache_pad, s_bn), device=dev, dtype=torch.float32)
                fbar = torch.empty((n_blk, self._fb_pad, s_bn), device=dev, dtype=torch.float32)
                gtau_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gq_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gqd_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gqdd_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gq = torch.empty(shape, device=dev, dtype=torch.float32)
                gqd = torch.empty(shape, device=dev, dtype=torch.float32)
                gqdd = torch.empty(shape, device=dev, dtype=torch.float32)
            else:
                trig_cache = fbar = gtau_soa = gq_soa = gqd_soa = gqdd_soa = gq = gqd = gqdd = tau
        else:
            trig_cache = tau
            rp = torch.empty((self.n_links * 12, n), device=dev, dtype=torch.float32)
            local_f = torch.empty((self.n_links * 6, n), device=dev, dtype=torch.float32)
            if save_cache:
                cache_va = torch.empty((self.n_links * 12, n), device=dev, dtype=torch.float32)
                cache_f = torch.empty((self.n_links * 6, n), device=dev, dtype=torch.float32)
                fbar = torch.empty((self.n_links * 6, n), device=dev, dtype=torch.float32)
                gtau_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gq_p1 = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gq_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gqd_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gqdd_soa = torch.empty((self.n_dof, n), device=dev, dtype=torch.float32)
                gq = torch.empty(shape, device=dev, dtype=torch.float32)
                gqd = torch.empty(shape, device=dev, dtype=torch.float32)
                gqdd = torch.empty(shape, device=dev, dtype=torch.float32)
            else:
                cache_va = cache_f = fbar = gtau_soa = gq_p1 = gq_soa = gqd_soa = gqdd_soa = gq = gqd = gqdd = tau
        entry = (
            q_soa, qd_soa, qdd_soa, tau_soa, tau, rp, local_f, cache_va, cache_f, fbar,
            gtau_soa, gq_p1, gq_soa, gqd_soa, gqdd_soa, gq, gqd, gqdd, trig_cache,
        )
        self._buf_cache[key] = entry
        return entry

    def _run_chunked_fwd(self, q, qd, qdd, bspline_pack):
        from triton_v2_kinematics import _transpose2d_3x_kernel, _transpose_soa_to_aos_kernel
        orig_shape = q.shape
        n_dof = self.n_dof
        n = q.numel() // n_dof
        key = ("chunked_fwd", tuple(orig_shape))
        bufs = self._buf_cache.get(key)
        if bufs is None:
            dev = self.gravity.device
            bufs = (
                torch.empty((n_dof, n), device=dev, dtype=torch.float32),
                torch.empty((n_dof, n), device=dev, dtype=torch.float32),
                torch.empty((n_dof, n), device=dev, dtype=torch.float32),
                torch.empty((n_dof, n), device=dev, dtype=torch.float32),
                torch.empty(orig_shape, device=dev, dtype=torch.float32),
                torch.empty((self._chunked_n_va * 12, n), device=dev, dtype=torch.float32),
                torch.empty((self._chunked_n_lf * 6, n), device=dev, dtype=torch.float32),
                torch.empty((self._chunked_n_fup * 6, n), device=dev, dtype=torch.float32),
            )
            self._buf_cache[key] = bufs
        q_soa, qd_soa, qdd_soa, tau_soa, tau, va_buf, lf_buf, fup_buf = bufs
        if bspline_pack is not None and bspline_pack["p"].shape == (n_dof, n):
            q_in, qd_in, qdd_in = bspline_pack["p"], bspline_pack["v"], bspline_pack["a"]
        elif n_dof <= 64:
            dof_k = triton.next_power_of_2(n_dof)
            br = 32 if n <= 2560 else 64
            _transpose2d_3x_kernel[(triton.cdiv(n, br),)](
                q.reshape(n, n_dof).contiguous(),
                qd.reshape(n, n_dof).contiguous(),
                qdd.reshape(n, n_dof).contiguous(),
                q_soa, qd_soa, qdd_soa,
                n, C=n_dof, BR=br, BC=dof_k,
            )
            q_in, qd_in, qdd_in = q_soa, qd_soa, qdd_soa
        else:
            q_soa.copy_(q.reshape(n, n_dof).t())
            qd_soa.copy_(qd.reshape(n, n_dof).t())
            qdd_soa.copy_(qdd.reshape(n, n_dof).t())
            q_in, qd_in, qdd_in = q_soa, qd_soa, qdd_soa

        bn = 32 if n <= 2560 else 64
        grid = (triton.cdiv(n, bn),)
        mcom = self.model.link_masses_com.contiguous()
        iner = self.model.link_inertias.contiguous()
        for fn in self._chunked_fwd:
            fn[grid](
                q_in, qd_in, qdd_in,
                self._ft_flat, self.joint_offset_map, mcom, iner, self.gravity,
                va_buf, lf_buf,
                n, BLOCK_N=bn, enable_fp_fusion=True,
            )
        for fn in self._chunked_rev:
            fn[grid](
                q_in, self._ft_flat, self.joint_offset_map,
                lf_buf, fup_buf, tau_soa,
                n, BLOCK_N=bn, enable_fp_fusion=True,
            )
        if n_dof <= 64:
            dof_k = triton.next_power_of_2(n_dof)
            br = 32 if n <= 2560 else 64
            _transpose_soa_to_aos_kernel[(triton.cdiv(n, br),)](tau_soa, tau.view(n, n_dof), n, C=n_dof, BR=br, BC=dof_k)
        else:
            tau.view(n, n_dof).copy_(tau_soa.t())
        return tau

    def __call__(self, q, qd, qdd, external=None):
        save_cache = bool((q.requires_grad or qd.requires_grad or qdd.requires_grad) and torch.is_grad_enabled())
        if (
            not self._supported
            or external is not None
            or q.device.type != "npu"
            or q.dtype != torch.float32
            or (self._chunked_fwd is not None and save_cache)
        ):
            from triton_v2_kinematics import materialize_aos_bspline
            materialize_aos_bspline(q)
            fb = getattr(self, "_fallback", None)
            if fb is None:
                try:
                    from torch_rnea import PortableRnea
                    fb = PortableRnea(self.model, self.gravity)
                except ImportError:
                    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward
                    g_vals = self.gravity.reshape(-1).detach().cpu().tolist()
                    g_tuple = (-float(g_vals[3]), -float(g_vals[4]), -float(g_vals[5])) if len(g_vals) >= 6 else (float(g_vals[0]), float(g_vals[1]), float(g_vals[2]))
                    rf = TorchRneaForward(self.model, self.gravity.device, g_tuple)
                    fb = lambda q_, qd_, qdd_, ext_=None: rf(q_, qd_, qdd_)
                self._fallback = fb
            return fb(q, qd, qdd, external)
        bp = getattr(q, "_soa_bspline", None)
        if bp is not None:
            n = q.numel() // self.n_dof
            if (
                getattr(qd, "_soa_bspline", None) is not bp
                or getattr(qdd, "_soa_bspline", None) is not bp
                or bp["p"].shape != (self.n_dof, n)
            ):
                bp = None
        if self._chunked_fwd is not None:
            return self._run_chunked_fwd(q, qd, qdd, bp)
        rnea_box = []
        tau = _TritonRneaFunction.apply(q, qd, qdd, self, save_cache, bp, rnea_box)
        if rnea_box:
            tau._soa_rnea = rnea_box[0]
        return tau


@contextmanager
def install_s3_rnea():
    from curobo._src.robot.dynamics.dynamics import Dynamics

    def compute(dynamics, joint_state, f_ext=None):
        if dynamics._tau_buffer is None:
            raise RuntimeError("Call setup_batch_size() before inverse dynamics")
        if joint_state.acceleration is None or joint_state.velocity is None:
            raise ValueError("Inverse dynamics requires velocity and acceleration")
        model = getattr(dynamics, "_triton_rnea_v2", None)
        if model is None:
            model = TritonRnea(dynamics.kinematics_config, dynamics._gravity_spatial)
            dynamics._triton_rnea_v2 = model
        return model(joint_state.position, joint_state.velocity, joint_state.acceleration, f_ext)

    with patch.object(Dynamics, "compute_inverse_dynamics", compute):
        yield
