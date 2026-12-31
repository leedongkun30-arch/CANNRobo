"""Stream A Target 1 (PyPTO 0.3.0 SIMT candidate): fused J^T J + damp + Cholesky + Fwd/Bwd solve."""
from functools import lru_cache
import linecache


def _get_pl():
    try:
        import pypto_pro.language as pl
        return pl
    except ImportError:
        import pypto.language as pl
        return pl


@lru_cache(None)
def compile_lm_step_pypto(b: int, m: int, d: int, has_ed: bool, threads: int = 32):
    pl = _get_pl()
    fp32 = pl.DT_FP32
    m_jac = (m - 1) if has_ed else m

    def _body_source() -> str:
        out = []
        out.append("damp = damp_in[row]")
        # Initialize lower-triangular A = diag(damp + ed)
        for i in range(d):
            if has_ed:
                out.append(f"a{i}_{i} = damp + jac[row, {m - 1}, {i}]")
            else:
                out.append(f"a{i}_{i} = damp")
            for j in range(i):
                out.append(f"a{i}_{j} = 0.0")

        # Accumulate A += J^T J over m_jac rows
        out.append(f"for mi in pl.range(0, {m_jac}):")
        for i in range(d):
            out.append(f"    x{i} = jac[row, mi, {i}]")
        for i in range(d):
            for j in range(i + 1):
                out.append(f"    a{i}_{j} = a{i}_{j} + x{i} * x{j}")

        # Cholesky A = L L^T
        for j in range(d):
            acc = f"a{j}_{j}"
            for k in range(j):
                acc += f" - l{j}_{k} * l{j}_{k}"
            out.append(f"s{j} = {acc}")
            out.append(f"if s{j} < 1.0e-20:")
            out.append(f"    s{j} = 1.0e-20")
            out.append(f"d{j} = pl.simt.sqrt(s{j})")
            out.append(f"inv{j} = 1.0 / d{j}")
            for i in range(j + 1, d):
                s = f"a{i}_{j}"
                for k in range(j):
                    s += f" - l{i}_{k} * l{j}_{k}"
                out.append(f"l{i}_{j} = ({s}) * inv{j}")

        # Forward solve L @ y = -g
        for i in range(d):
            out.append(f"g{i} = grad[row, {i}]")
            rhs = f"-g{i}"
            for k in range(i):
                rhs += f" - l{i}_{k} * y{k}"
            out.append(f"y{i} = ({rhs}) * inv{i}")

        # Backward solve L^T @ dx = y
        for i in range(d - 1, -1, -1):
            rhs = f"y{i}"
            for k in range(i + 1, d):
                rhs += f" - l{k}_{i} * dx{k}"
            out.append(f"dx{i} = ({rhs}) * inv{i}")

        out.append("pred = 0.0")
        for i in range(d):
            out.append(f"out_pos[row, {i}] = pos_in[row, {i}] + dx{i}")
            out.append(f"pred = pred + dx{i} * (damp * dx{i} - g{i})")
        out.append("out_pred[row] = 0.5 * pred")

        inner = "\n".join("        " + ln for ln in out)
        return (
            "def body(jac, grad, damp_in, pos_in, out_pos, out_pred):\n"
            f"    start = pl.simt.block_idx().x * {threads} + pl.simt.linear_thread_idx()\n"
            "    step = pl.simt.grid_dim().x * pl.simt.block_dim().x\n"
            f"    for row in pl.range(start, {b}, step):\n{inner}\n"
        )

    source = _body_source()
    filename = f"<stream_a_lm_pypto b{b} m{m} d{d} ed{int(has_ed)} t{threads}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    ns = {"pl": pl}
    exec(compile(source, filename, "exec"), ns)
    body = pl.vector_function(mode="simt", max_threads=threads)(ns["body"])

    @pl.jit(name=f"am_p3_lm_step_b{b}_m{m}_d{d}_ed{int(has_ed)}_t{threads}")
    def kernel(
        jac: pl.Tensor[[b, m, d], fp32],
        grad: pl.Tensor[[b, d], fp32],
        damp_in: pl.Tensor[[b], fp32],
        pos_in: pl.Tensor[[b, d], fp32],
        out_pos: pl.Tensor[[b, d], fp32],
        out_pred: pl.Tensor[[b], fp32],
    ):
        with pl.section_vector():
            body[threads](jac, grad, damp_in, pos_in, out_pos, out_pred)

    return kernel


def launch_lm_step_pypto(jac_c, grad, damp, pos, next_pos, pred_red, has_ed: bool, threads: int = 32):
    b, m, d = jac_c.shape
    workers = max(1, min(56, (b + threads - 1) // threads))
    kern = compile_lm_step_pypto(b, m, d, has_ed, threads=threads)
    kern[None, workers](jac_c, grad, damp, pos, next_pos, pred_red)
