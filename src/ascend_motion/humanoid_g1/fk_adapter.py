"""Generate separate scalar-field stores instead of a two-axis masked tool tail."""
import inspect

def chain_generator(module):
    fn=module._make_chunked_v2_fk_chains
    src=inspect.getsource(fn)
    start=src.index('                p_tile = _emit_where_pack8')
    end=src.index('        source = ',start)
    src=src[:start]+'''                fields = [f"r{lk}_03", f"r{lk}_13", f"r{lk}_23",
                          "qw * sc", "qx * sc", "qy * sc", "qz * sc"]
                for j, field in enumerate(fields):
                    emit(f"tl.store(POSE_soa + {slot * len(fields) + j} * N + b, {field}, mask=valid)")

'''+src[end:]
    src=src[:src.index('            is_contig = ')] + '''            for link in link_list:
                for row in range(3):
                    for col in range(4):
                        index=(row*n_links+link)*4+col
                        lines.append(indent+f"tl.store(T_soa + {index} * N + b, r{link}_{row}{col}, mask=valid)")

'''+src[src.index('        emit("if NEED_T:")'):]
    src=src.replace('"@triton.jit"', '''"@triton.jit(do_not_specialize=['N'])"''')
    scope=vars(module).copy()
    exec(compile(src,'<h2-fk-generator>','exec'),scope)
    return scope[fn.__name__]


def partition_tree_into_branch_stages(parents, max_stage_depth=16):
    """Partition a kinematic tree into sequential stages of mutually independent limb branches.

    Supports both negative root sentinels (``parents[i] < 0``) and self-parent roots
    (``parents[i] == i``). Each stage contains disjoint node lists in topological order,
    and every node in a subtree deeper than ``max_stage_depth`` is split at its internal
    fork into a subsequent stage so all limbs within a stage execute in parallel.
    """
    from collections import defaultdict

    children = defaultdict(list)
    for i, p in enumerate(parents):
        p_int = int(p)
        if p_int >= 0 and p_int != i:
            children[p_int].append(i)

    def subtree_nodes(root):
        out = []
        stk = [root]
        while stk:
            u = stk.pop()
            out.append(u)
            for c in children[u]:
                stk.append(c)
        return sorted(out)

    roots = [i for i, p in enumerate(parents) if int(p) < 0 or int(p) == i]
    if not roots:
        raise ValueError(f"No roots found in kinematic tree parents={list(parents)[:10]}")

    trunk = list(roots[1:])
    curr = roots[0]
    while True:
        trunk.append(curr)
        ch = children[curr]
        if len(ch) == 1:
            curr = ch[0]
        else:
            break
    trunk = sorted(set(trunk))

    frontier = list(children[curr])
    stages = [[trunk]]
    while frontier:
        cur_stage = []
        next_frontier = []
        for rt in frontier:
            sub = subtree_nodes(rt)
            if len(sub) <= max_stage_depth:
                cur_stage.append(sub)
            else:
                br = []
                u = rt
                while len(br) < max_stage_depth:
                    br.append(u)
                    ch = children[u]
                    if len(ch) == 1:
                        u = ch[0]
                    elif len(ch) > 1:
                        next_frontier.extend(ch)
                        break
                    else:
                        break
                else:
                    next_frontier.extend(children[u])
                cur_stage.append(br)
        stages.append(cur_stage)
        frontier = next_frontier

    return stages


def compute_fixed_root_transforms(parents, kinds, joints, fixed_np):
    """Return {link_idx: np.ndarray(3, 4)} for all fixed links reachable from root via fixed links."""
    import numpy as np

    n_links = len(parents)
    depth = {}

    def get_depth(u):
        if u in depth:
            return depth[u]
        p = int(parents[u])
        depth[u] = 0 if (p < 0 or p == u) else get_depth(p) + 1
        return depth[u]

    const_mat = {}
    for i in sorted(range(n_links), key=lambda u: (get_depth(u), u)):
        p = int(parents[i])
        knd = int(kinds[i])
        jnt = int(joints[i])
        is_fixed = not (knd >= 0 and jnt >= 0)
        if not is_fixed:
            continue
        f = np.asarray(fixed_np[i], dtype=np.float32)
        if i == 0 or p < 0 or p == i:
            const_mat[i] = f[:3, :4].copy()
        elif p in const_mat:
            pm = const_mat[p]
            a = np.zeros((3, 4), dtype=np.float32)
            a[:, :3] = pm[:, :3] @ f[:3, :3]
            a[:, 3] = pm[:, :3] @ f[:3, 3] + pm[:, 3]
            const_mat[i] = a
    return const_mat


def partition_tree_into_fused_single_stage(
    parents, max_stage_depth=16, max_fused_links=28, max_branches=4, skip_store_links=None
):
    """Collapse multi-stage humanoid tree into 1 single-stage branch-parallel kernel.

    Each limb branch recomputes its short shared trunk prefix in registers (zero GM
    inter-stage barriers), while each link is owned and stored to ``T_soa``/``POSE_soa``
    by exactly one branch (zero write races, 100% bit-exact). Heavy limbs with internal
    forks (e.g. dexterous hands with multiple fingers) are split into balanced parallel
    sub-branches up to ``max_branches`` to shorten the critical path.
    """
    from collections import defaultdict

    n_links = len(parents)
    stages = partition_tree_into_branch_stages(parents, max_stage_depth=max_stage_depth)
    if len(stages) <= 1:
        return None

    children = defaultdict(list)
    for i, p in enumerate(parents):
        p_int = int(p)
        if p_int >= 0 and p_int != i:
            children[p_int].append(i)

    def subtree_in(u, allowed):
        out = []
        stk = [u]
        while stk:
            v = stk.pop()
            if v in allowed:
                out.append(v)
                for c in children[v]:
                    stk.append(c)
        return sorted(out)

    # Find which nodes have children in later stages (non-terminal internal trunk segments)
    node_stage = {}
    for si, st in enumerate(stages):
        for br in st:
            for u in br:
                node_stage[u] = si
    has_later_child = set()
    for i, p in enumerate(parents):
        p_int = int(p)
        if p_int >= 0 and p_int != i and node_stage[i] > node_stage[p_int]:
            has_later_child.add(p_int)

    # Terminal branches are branches whose nodes do not feed any later stage
    major = []
    tiny = []
    for st in stages[1:]:
        for br in st:
            if any(u in has_later_child for u in br):
                continue
            if len(br) >= 3:
                major.append(list(br))
            else:
                tiny.append(list(br))
    if len(major) < 2:
        return None

    def ancestors_of(nodes):
        anc = set()
        for u in nodes:
            cur = int(parents[u])
            while cur >= 0 and cur not in anc:
                anc.add(cur)
                nxt = int(parents[cur])
                if nxt == cur:
                    break
                cur = nxt
        return anc

    major_ancs = [ancestors_of(br) | set(br) for br in major]

    # Fold tiny sensor/leaf branches into the shortest major limb that already contains their parent
    for tb in tiny:
        p0 = int(parents[tb[0]])
        cands = [bi for bi, aset in enumerate(major_ancs) if p0 in aset]
        if not cands:
            return None
        pick = min(cands, key=lambda bi: len(major[bi]))
        major[pick] = sorted(set(major[pick]) | set(tb))
        major_ancs[pick] |= set(tb)

    # Split heavy limbs (e.g., arm + multi-finger dexterous hand >= 20 total links) at their internal fork
    # into 2 balanced sub-branches up to max_branches (keeps 1-wave 8*6=48 <= 56 cores at N=3888!).
    while len(major) < max_branches:
        best_split = None
        for bi, br in enumerate(major):
            br_set = set(br)
            full_len = len(ancestors_of(br) | br_set)
            if full_len < 20:
                continue
            for u in br:
                ch_in = [c for c in children[u] if c in br_set]
                if len(ch_in) < 2:
                    continue
                subs = [subtree_in(c, br_set) for c in ch_in]
                if sum(len(s) for s in subs) < 4:
                    continue
                # Greedy 2-way balance of child subtrees
                grp_a, grp_b = [], []
                for s in sorted(subs, key=len, reverse=True):
                    if len(grp_a) <= len(grp_b):
                        grp_a.extend(s)
                    else:
                        grp_b.extend(s)
                if len(grp_a) < 2 or len(grp_b) < 2:
                    continue
                prefix = sorted(br_set - set(grp_a) - set(grp_b))
                new_max = max(
                    len(ancestors_of(prefix + grp_a) | set(prefix + grp_a)),
                    len(ancestors_of(prefix + grp_b) | set(prefix + grp_b)),
                )
                gain = full_len - new_max
                key = (full_len, gain)
                if gain >= 2 and (best_split is None or key > best_split[0]):
                    best_split = (key, bi, sorted(prefix + grp_a), sorted(prefix + grp_b))
        if best_split is None:
            break
        _, bi, br_a, br_b = best_split
        major[bi] = br_a
        major.insert(bi + 1, br_b)

    # Build full topological node list (ancestors + limb) per branch and assign balanced disjoint store ownership
    branches = []
    for bi, br in enumerate(major):
        full_set = ancestors_of(br) | set(br)
        # Topological order (parent before child) via iterative Kahn/depth sort
        depth = {}
        def get_depth(u):
            if u in depth:
                return depth[u]
            p = int(parents[u])
            if p < 0 or p == u:
                depth[u] = 0
            else:
                depth[u] = get_depth(p) + 1
            return depth[u]
        ordered = sorted(full_set, key=lambda u: (get_depth(u), u))
        if len(ordered) > max_fused_links:
            return None
        branches.append(ordered)

    # Assign each active link's store ownership to the lightest branch containing it (balances MTE3 store load!)
    skip_set = set(skip_store_links) if skip_store_links else set()
    active_links = [u for u in range(n_links) if u not in skip_set]
    store_sets = [set() for _ in branches]
    holders = {u: [] for u in active_links}
    for bi, ordered in enumerate(branches):
        for u in ordered:
            if u in holders:
                holders[u].append(bi)
    # Assign unique-owner links first, then shared trunk/waist links to the lightest eligible branch
    for u in sorted(active_links, key=lambda x: (len(holders[x]), x)):
        hs = holders[u]
        if not hs:
            return None
        pick = min(hs, key=lambda bi: (len(branches[bi]) + 2 * len(store_sets[bi]), bi))
        store_sets[pick].add(u)

    if sum(len(s) for s in store_sets) != len(active_links):
        return None
    return branches, store_sets


def _emit_branch_link_block(
    lines, indent, parents, kinds, joints, fixed_np, offset_np, tool_of, n_links, ch, ext_parents, store_set=None
):
    import numpy as np

    def emit(s):
        lines.append(indent + s)

    def term(coef, var):
        if abs(coef) < 1e-12:
            return None
        if abs(coef - 1.0) < 1e-7:
            return var
        if abs(coef + 1.0) < 1e-7:
            return "(-" + var + ")"
        return f"({float(coef)!r}*{var})"

    def const_expr(v):
        fv = float(v)
        return "zero" if abs(fv) < 1e-12 else f"(zero+{fv!r})"

    def mul_trig(val, trig, negate=False):
        if isinstance(val, float):
            c = -val if negate else val
            if abs(c) < 1e-12:
                return None
            if abs(c - 1.0) < 1e-7:
                return trig
            if abs(c + 1.0) < 1e-7:
                return f"(-{trig})"
            return f"({float(c)!r}*{trig})"
        return f"(-({val}*{trig}))" if negate else f"{val}*{trig}"

    def rot_expr(va, vb, sub_b=False):
        # Computes va*cv + vb*sv (or va*cv - vb*sv when sub_b=True), folding exact 0.0 / +-1.0 constants!
        ta = mul_trig(va, "cv", negate=False)
        tb = mul_trig(vb, "sv", negate=sub_b)
        if ta is None and tb is None:
            return 0.0
        if ta is None:
            return tb
        if tb is None:
            return ta
        if not isinstance(va, float) and not isinstance(vb, float):
            op = "-" if sub_b else "+"
            return f"{va}*cv{op}{vb}*sv"
        if sub_b and not isinstance(vb, float):
            return f"{ta}-{vb}*sv"
        if isinstance(vb, float) and ((vb > 0 and sub_b) or (vb < 0 and not sub_b)):
            c_abs = abs(vb)
            tb_pos = "sv" if abs(c_abs - 1.0) < 1e-7 else f"({float(c_abs)!r}*sv)"
            return f"{ta}-{tb_pos}"
        return f"{ta}+{tb}"

    # Track per-cell value: either float constant or variable name string!
    cell = {}
    for p in ext_parents:
        for row in range(3):
            for col in range(4):
                idx_t = (row * n_links + p) * 4 + col
                vname = f"r{p}_{row}{col}"
                emit(f"{vname} = tl.load(T_soa + {idx_t} * N + b, valid, other=0.0)")
                cell[(p, row, col)] = vname

    const_mat = {}

    for i in ch:
        p = int(parents[i])
        knd = int(kinds[i])
        jnt = int(joints[i])
        f = np.asarray(fixed_np[i], dtype=np.float32)

        a_const = None
        if i == 0 or p < 0 or p == i:
            a_const = f[:3, :4].copy()
        elif p in const_mat:
            pm = const_mat[p]
            a_const = np.zeros((3, 4), dtype=np.float32)
            a_const[:, :3] = pm[:, :3] @ f[:3, :3]
            a_const[:, 3] = pm[:, :3] @ f[:3, 3] + pm[:, 3]

        is_fixed = not (knd >= 0 and jnt >= 0)
        if a_const is not None and is_fixed:
            const_mat[i] = a_const
            for row in range(3):
                for col in range(4):
                    cell[(i, row, col)] = float(a_const[row, col])
            if store_set is None or i in store_set:
                for row in range(3):
                    for col in range(4):
                        idx_t = (row * n_links + i) * 4 + col
                        emit(f"tl.store(T_soa + {idx_t} * N + b, {const_expr(a_const[row, col])}, valid)")
            if i in tool_of and (store_set is None or i in store_set):
                m00, m01, m02 = float(a_const[0, 0]), float(a_const[0, 1]), float(a_const[0, 2])
                m10, m11, m12 = float(a_const[1, 0]), float(a_const[1, 1]), float(a_const[1, 2])
                m20, m21, m22 = float(a_const[2, 0]), float(a_const[2, 1]), float(a_const[2, 2])
                if m22 < 0.0 and m00 > m11:
                    nv = 1.0 + m00 - m11 - m22
                    qw, qx, qy, qz = m21 - m12, nv, m01 + m10, m02 + m20
                elif m22 < 0.0:
                    nv = 1.0 - m00 + m11 - m22
                    qw, qx, qy, qz = m02 - m20, m01 + m10, nv, m12 + m21
                elif m00 < -m11:
                    nv = 1.0 - m00 - m11 + m22
                    qw, qx, qy, qz = m10 - m01, m02 + m20, m12 + m21, nv
                else:
                    nv = 1.0 + m00 + m11 + m22
                    qw, qx, qy, qz = nv, m21 - m12, m02 - m20, m10 - m01
                sc = (1.0 / (max(qw * qw + qx * qx + qy * qy + qz * qz, 1e-24) ** 0.5)) * (-1.0 if qw < 0.0 else 1.0)
                for slot in tool_of[i]:
                    pb = slot * 7
                    for j_off, val in enumerate((a_const[0, 3], a_const[1, 3], a_const[2, 3], qw * sc, qx * sc, qy * sc, qz * sc)):
                        emit(f"tl.store(POSE_soa + {pb + j_off}*N + b, {const_expr(val)}, valid)")
            continue

        a_val = {}
        for row in range(3):
            for col in range(4):
                if a_const is not None:
                    a_val[(row, col)] = float(a_const[row, col])
                else:
                    c_sum = np.float32(0.0)
                    v_terms = []
                    for k in range(3):
                        fc = float(f[k, col])
                        if abs(fc) < 1e-12:
                            continue
                        pv = cell[(p, row, k)]
                        if isinstance(pv, float):
                            c_sum = np.float32(c_sum + np.float32(fc) * np.float32(pv))
                        else:
                            t = term(fc, pv)
                            if t is not None:
                                v_terms.append(t)
                    if col == 3:
                        pv3 = cell[(p, row, 3)]
                        if isinstance(pv3, float):
                            c_sum = np.float32(c_sum + np.float32(pv3))
                        else:
                            v_terms.append(pv3)
                    if not v_terms:
                        a_val[(row, col)] = float(c_sum)
                    else:
                        if abs(float(c_sum)) >= 1e-12:
                            v_terms.append(f"{float(c_sum)!r}")
                        if len(v_terms) == 1 and v_terms[0].startswith("r"):
                            a_val[(row, col)] = v_terms[0]
                        else:
                            aname = f"a{i}_{row}{col}"
                            emit(f"{aname} = {'+'.join(v_terms)}")
                            a_val[(row, col)] = aname

        if knd >= 0 and jnt >= 0:
            emit(f"qv = tl.load(Q_soa + {jnt} * N + b, valid, other=0.0)")
            mul_v, add_v = float(offset_np[i, 0]), float(offset_np[i, 1])
            ang = "qv" if abs(mul_v - 1.0) < 1e-7 else f"(qv*{mul_v!r})"
            if abs(add_v) > 1e-7:
                ang = f"({ang}+{add_v!r})"
            emit(f"ang = {ang}")
            if knd < 3:
                for row in range(3):
                    for col in range(3):
                        cell[(i, row, col)] = a_val[(row, col)]
                    ak = a_val[(row, knd)]
                    a3 = a_val[(row, 3)]
                    if isinstance(ak, float) and abs(ak) < 1e-12:
                        cell[(i, row, 3)] = a3
                    else:
                        rname = f"r{i}_{row}3"
                        ak_t = "ang" if (isinstance(ak, float) and abs(ak - 1.0) < 1e-7) else (
                            "(-ang)" if (isinstance(ak, float) and abs(ak + 1.0) < 1e-7) else (
                                f"({ak!r}*ang)" if isinstance(ak, float) else f"{ak}*ang"
                            )
                        )
                        if isinstance(a3, float) and abs(a3) < 1e-12:
                            emit(f"{rname} = {ak_t}")
                        elif isinstance(a3, float):
                            emit(f"{rname} = {a3!r} + {ak_t}")
                        else:
                            emit(f"{rname} = {a3} + {ak_t}")
                        cell[(i, row, 3)] = rname
            else:
                emit("sv = tl.sin(ang); cv = tl.cos(ang)")
                for row in range(3):
                    a0, a1, a2, a3 = a_val[(row, 0)], a_val[(row, 1)], a_val[(row, 2)], a_val[(row, 3)]
                    cell[(i, row, 3)] = a3
                    if knd == 3:
                        cell[(i, row, 0)] = a0
                        e1 = rot_expr(a1, a2, sub_b=False)
                        e2 = rot_expr(a2, a1, sub_b=True)
                        for col_k, ek in ((1, e1), (2, e2)):
                            if isinstance(ek, float):
                                cell[(i, row, col_k)] = ek
                            else:
                                rname = f"r{i}_{row}{col_k}"
                                emit(f"{rname} = {ek}")
                                cell[(i, row, col_k)] = rname
                    elif knd == 4:
                        cell[(i, row, 1)] = a1
                        e0 = rot_expr(a0, a2, sub_b=True)
                        e2 = rot_expr(a2, a0, sub_b=False)
                        for col_k, ek in ((0, e0), (2, e2)):
                            if isinstance(ek, float):
                                cell[(i, row, col_k)] = ek
                            else:
                                rname = f"r{i}_{row}{col_k}"
                                emit(f"{rname} = {ek}")
                                cell[(i, row, col_k)] = rname
                    else:
                        cell[(i, row, 2)] = a2
                        e0 = rot_expr(a0, a1, sub_b=False)
                        e1 = rot_expr(a1, a0, sub_b=True)
                        for col_k, ek in ((0, e0), (1, e1)):
                            if isinstance(ek, float):
                                cell[(i, row, col_k)] = ek
                            else:
                                rname = f"r{i}_{row}{col_k}"
                                emit(f"{rname} = {ek}")
                                cell[(i, row, col_k)] = rname
        else:
            for row in range(3):
                for col in range(4):
                    cell[(i, row, col)] = a_val[(row, col)]

        if store_set is None or i in store_set:
            for row in range(3):
                for col in range(4):
                    idx_t = (row * n_links + i) * 4 + col
                    cv_e = cell[(i, row, col)]
                    expr_s = const_expr(cv_e) if isinstance(cv_e, float) else cv_e
                    emit(f"tl.store(T_soa + {idx_t} * N + b, {expr_s}, valid)")

            if i in tool_of:
                def cell_v(r_, c_):
                    v_ = cell[(i, r_, c_)]
                    return const_expr(v_) if isinstance(v_, float) else v_
                for slot in tool_of[i]:
                    pb = slot * 7
                    m00, m01, m02 = cell_v(0, 0), cell_v(0, 1), cell_v(0, 2)
                    m10, m11, m12 = cell_v(1, 0), cell_v(1, 1), cell_v(1, 2)
                    m20, m21, m22 = cell_v(2, 0), cell_v(2, 1), cell_v(2, 2)
                    emit(f"bx = ({m22} < 0.0) & ({m00} > {m11})")
                    emit(f"by = ({m22} < 0.0) & (~bx)")
                    emit(f"bz = ({m22} >= 0.0) & ({m00} < (-{m11}))")
                    emit(
                        f"nv = tl.where(bx, 1+{m00}-{m11}-{m22}, "
                        f"tl.where(by, 1-{m00}+{m11}-{m22}, "
                        f"tl.where(bz, 1-{m00}-{m11}+{m22}, 1+{m00}+{m11}+{m22})))"
                    )
                    emit(
                        f"qw = tl.where(bx, {m21}-{m12}, "
                        f"tl.where(by, {m02}-{m20}, tl.where(bz, {m10}-{m01}, nv)))"
                    )
                    emit(
                        f"qx = tl.where(bx, nv, "
                        f"tl.where(by, {m01}+{m10}, tl.where(bz, {m02}+{m20}, {m21}-{m12})))"
                    )
                    emit(
                        f"qy = tl.where(bx, {m01}+{m10}, "
                        f"tl.where(by, nv, tl.where(bz, {m12}+{m21}, {m02}-{m20})))"
                    )
                    emit(
                        f"qz = tl.where(bx, {m02}+{m20}, "
                        f"tl.where(by, {m12}+{m21}, tl.where(bz, nv, {m10}-{m01})))"
                    )
                    emit("sc = tl.rsqrt(tl.maximum(qw*qw+qx*qx+qy*qy+qz*qz, 1e-24)) * tl.where(qw < 0.0, -1.0, 1.0)")
                    emit(f"tl.store(POSE_soa + {pb + 0}*N + b, {cell_v(0, 3)}, valid)")
                    emit(f"tl.store(POSE_soa + {pb + 1}*N + b, {cell_v(1, 3)}, valid)")
                    emit(f"tl.store(POSE_soa + {pb + 2}*N + b, {cell_v(2, 3)}, valid)")
                    emit(f"tl.store(POSE_soa + {pb + 3}*N + b, qw*sc, valid)")
                    emit(f"tl.store(POSE_soa + {pb + 4}*N + b, qx*sc, valid)")
                    emit(f"tl.store(POSE_soa + {pb + 5}*N + b, qy*sc, valid)")
                    emit(f"tl.store(POSE_soa + {pb + 6}*N + b, qz*sc, valid)")


def compile_branch_stage_kernel(
    name, parents, kinds, joints, fixed_np, offset_np, tool_links, branches, cache_dir=None, store_sets=None
):
    """Compile one Triton kernel dispatching ``len(branches)`` limbs via ``tl.program_id(1)``."""
    import hashlib
    import importlib.util
    import os
    import tempfile
    from collections import defaultdict
    from pathlib import Path

    n_links = len(parents)
    tool_of = defaultdict(list)
    for slot, lk in enumerate(tool_links):
        tool_of[int(lk)].append(slot)

    lines = [
        "import triton",
        "import triton.language as tl",
        "@triton.jit(do_not_specialize=['N'])",
        "def kernel(Q_soa, T_soa, POSE_soa, N, BLOCK: tl.constexpr):",
        "    b = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)",
        "    bid = tl.program_id(1)",
        "    valid = b < N",
        "    zero = tl.full((BLOCK,), 0.0, tl.float32)",
    ]
    for bi, ch in enumerate(branches):
        ch_set = set(ch)
        ext_p = sorted({int(parents[i]) for i in ch if int(parents[i]) >= 0 and int(parents[i]) not in ch_set})
        kw = "if" if bi == 0 else "elif"
        ss = store_sets[bi] if store_sets is not None else None
        if len(branches) == 1:
            _emit_branch_link_block(
                lines, "    ", parents, kinds, joints, fixed_np, offset_np, tool_of, n_links, ch, ext_p, store_set=ss
            )
        else:
            lines.append(f"    {kw} bid == {bi}:")
            _emit_branch_link_block(
                lines, "        ", parents, kinds, joints, fixed_np, offset_np, tool_of, n_links, ch, ext_p, store_set=ss
            )

    src = "\n".join(lines) + "\n"
    hsh = hashlib.sha256(src.encode()).hexdigest()[:16]
    if cache_dir is None:
        cache_dir = Path(os.environ.get("ASCENDMOTION_FK_CACHE", tempfile.gettempdir())) / "ascendmotion_branch_fk"
    else:
        cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fpath = cache_dir / f"{name}_{hsh}.py"
    if not fpath.exists():
        fpath.write_text(src)
    spec = importlib.util.spec_from_file_location(f"fk_br_{name}_{hsh}", fpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kernel


class _BranchGridLauncher:
    """Drop-in launcher matching ``ck[(gx,)](Q_soa, T_soa, POSE_soa, N, NEED_T, BLOCK)``."""

    def __init__(self, kernel, n_branches, max_block=64, allow_b128=False):
        self._kernel = kernel
        self._n_branches = int(n_branches)
        self._max_block = int(max_block)
        self._allow_b128 = bool(allow_b128)

    def __getitem__(self, grid):
        def launch(Q_soa, T_soa, POSE_soa, N, NEED_T=True, BLOCK=64, **_kw):
            n_int = int(N)
            nbr = self._n_branches
            if self._max_block >= 512 and n_int >= 2048:
                blk = 512
            elif self._max_block >= 256 and n_int >= 768:
                blk = 256
            else:
                blk = min(int(BLOCK), self._max_block)
            if n_int <= 512:
                if nbr == 1:
                    blk = 16
                elif ((n_int + 15) // 16) * nbr <= 56:
                    blk = 16
                elif ((n_int + 31) // 32) * nbr <= 56:
                    blk = 32
                else:
                    blk = min(blk, 64)
            gx_use = (n_int + blk - 1) // blk
            return self._kernel[(gx_use, nbr)](Q_soa, T_soa, POSE_soa, N, blk)

        return launch


def branch_parallel_chain_generator(
    module, min_links_for_branch=17, max_stage_depth=16, cache_dir=None, fuse_single_stage=True, max_fused_links=28
):
    """Wrap ``chain_generator`` to emit branch-parallel 2D-grid kernels for multi-limb trees."""
    inner = chain_generator(module)

    def wrapped(parents, kinds, joints, fixed_np, offset_np, tool_links, chunk_size=14):
        n_links = len(parents)
        if n_links < min_links_for_branch:
            return inner(parents, kinds, joints, fixed_np, offset_np, tool_links, chunk_size=chunk_size)
        tag = f"L{n_links}_T{len(tool_links)}"
        if fuse_single_stage:
            import os as _os
            max_br_fk = int(_os.environ.get("G1_FK_MAX_BRANCHES", "4"))
            skip_fixed = _os.environ.get("G1_FK_SKIP_FIXED", "0") == "1"
            fixed_mats = compute_fixed_root_transforms(list(parents), list(kinds), list(joints), fixed_np) if skip_fixed else {}
            skip_lks = set(fixed_mats.keys()) - set(int(t) for t in tool_links)
            fused = partition_tree_into_fused_single_stage(
                list(parents),
                max_stage_depth=max_stage_depth,
                max_fused_links=max_fused_links,
                max_branches=max_br_fk,
                skip_store_links=skip_lks,
            )
            if fused is not None:
                f_branches, f_stores = fused
                if (
                    _os.environ.get("G1_FK5_OPT24", "1") == "1"
                    and len(f_branches) == 4
                    and n_links <= 48
                ):
                    from collections import Counter as _Counter
                    _cnt = _Counter(u for _b in f_branches for u in _b)
                    _shared = sorted(u for u, c in _cnt.items() if c >= 2 and u not in skip_lks)
                    if len(_shared) >= 4:
                        def _d_of(u):
                            d = 0
                            cur = int(parents[u])
                            while cur >= 0 and cur != u:
                                d += 1
                                nxt = int(parents[cur])
                                if nxt == cur:
                                    break
                                cur = nxt
                            return d
                        _sh_set = set(_shared)
                        # Include ancestors of shared nodes so branch 5 is self-contained
                        _anc5 = set(_shared)
                        for u in _shared:
                            cur = int(parents[u])
                            while cur >= 0 and cur not in _anc5:
                                _anc5.add(cur)
                                nxt = int(parents[cur])
                                if nxt == cur:
                                    break
                                cur = nxt
                        _br5 = sorted(_anc5, key=lambda u: (_d_of(u), u))
                        _ss5 = [set(s) - _sh_set for s in f_stores] + [_sh_set]
                        if sum(len(s) for s in _ss5) + len(skip_lks) == n_links:
                            f_branches = list(f_branches) + [_br5]
                            f_stores = _ss5
                k = compile_branch_stage_kernel(
                    f"{tag}_f0",
                    list(parents),
                    list(kinds),
                    list(joints),
                    fixed_np,
                    offset_np,
                    list(tool_links),
                    f_branches,
                    cache_dir=cache_dir,
                    store_sets=f_stores,
                )
                mb_fk = int(_os.environ.get("G1_FK_MAX_BLOCK", "512"))
                launcher = _BranchGridLauncher(k, len(f_branches), max_block=mb_fk, allow_b128=(mb_fk >= 128))
                launcher._fixed_root_mats = {lk: fixed_mats[lk] for lk in skip_lks}
                return [launcher]
        stages = partition_tree_into_branch_stages(list(parents), max_stage_depth=max_stage_depth)
        if all(len(st) == 1 for st in stages):
            return inner(parents, kinds, joints, fixed_np, offset_np, tool_links, chunk_size=chunk_size)
        wrappers = []
        for si, st in enumerate(stages):
            k = compile_branch_stage_kernel(
                f"{tag}_s{si}",
                list(parents),
                list(kinds),
                list(joints),
                fixed_np,
                offset_np,
                list(tool_links),
                st,
                cache_dir=cache_dir,
            )
            wrappers.append(_BranchGridLauncher(k, len(st)))
        return wrappers

    return wrapped
