"""Compare frozen Unitree G1 NPU summary against a 1:1 CUDA GPU report.

Fails closed if either ``g1_29dof_tasks_32.json`` or ``g1_49dof_tasks_24.json``
SHA-256 digest differs between the NPU summary and the CUDA report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

TASK_FILES = ("g1_29dof_tasks_32.json", "g1_49dof_tasks_24.json")


def verify_matching_digests(npu_summary: Dict[str, Any], cuda_report: Dict[str, Any]) -> None:
    npu_digests = npu_summary.get("source_sha256") or {}
    cuda_digests = cuda_report.get("task_sha256") or {}
    for name in TASK_FILES:
        if name not in npu_digests:
            raise ValueError(f"NPU summary missing SHA-256 for {name}")
        if name not in cuda_digests:
            raise ValueError(f"CUDA report missing SHA-256 for {name}")
        if npu_digests[name].lower() != cuda_digests[name].lower():
            raise ValueError(
                f"Task SHA-256 mismatch for {name}: "
                f"NPU={npu_digests[name]} vs CUDA={cuda_digests[name]}"
            )


def _fmt(val: Optional[float], digits: int = 3) -> str:
    return "---" if val is None else f"{val:.{digits}f}"


def build_comparison_rows(npu_summary: Dict[str, Any], cuda_report: Dict[str, Any]) -> List[Dict[str, Any]]:
    verify_matching_digests(npu_summary, cuda_report)
    rows: List[Dict[str, Any]] = []
    cuda_suites = cuda_report.get("suites") or {}
    npu_suites = npu_summary.get("suites") or {}
    for suite in ("plan29", "plan49"):
        if suite not in npu_suites or suite not in cuda_suites:
            continue
        ns = npu_suites[suite]
        cs = cuda_suites[suite]["summary"]
        opt_mean = ns["optimized"]["plan_ms"]["mean"]
        cuda_mean = cs["plan_ms"]["mean"]
        ratio = (opt_mean / cuda_mean) if (opt_mean is not None and cuda_mean) else None
        rows.append({
            "suite": suite,
            "dof": ns["dof"],
            "npu_base_verified": f"{ns['baseline']['verified_success']}/{ns['baseline']['total']}",
            "npu_base_mean_ms": ns["baseline"]["plan_ms"]["mean"],
            "npu_ctrl_mean_ms": (ns.get("same_stack_control") or {}).get("mean_ms"),
            "npu_opt_verified": f"{ns['optimized']['verified_success']}/{ns['optimized']['total']}",
            "npu_opt_mean_ms": opt_mean,
            "npu_opt_p50_ms": ns["optimized"]["plan_ms"]["p50"],
            "npu_opt_p95_ms": ns["optimized"]["plan_ms"]["p95"],
            "npu_opt_dur_s": ns["optimized"]["planned_duration_s"]["mean"],
            "cuda_device": cuda_suites[suite].get("device") or cuda_report.get("device") or "CUDA GPU",
            "cuda_verified": f"{cs['verified_success']}/{cs['total']}",
            "cuda_mean_ms": cuda_mean,
            "cuda_p50_ms": cs["plan_ms"]["p50"],
            "cuda_p95_ms": cs["plan_ms"]["p95"],
            "cuda_dur_s": cs["planned_duration_s"]["mean"],
            "npu_over_cuda_mean": ratio,
        })
    return rows


def render_markdown(rows: Sequence[Dict[str, Any]], npu_hw: str, cuda_hw: str) -> str:
    lines = [
        f"# Unitree G1 1:1 Comparison: {npu_hw} vs. {cuda_hw}",
        "",
        "| Suite | Arm | Verified | Mean (ms) | p50 (ms) | p95 (ms) | Dur (s) | Cert+ / CUDA |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        label = f"G1-{r['dof']}"
        lines.append(
            f"| {label} | NPU Baseline | {r['npu_base_verified']} | {_fmt(r['npu_base_mean_ms'])} | --- | --- | --- | --- |"
        )
        if r["npu_ctrl_mean_ms"] is not None:
            lines.append(
                f"| {label} | NPU Control (Triton 3.6) | --- | {_fmt(r['npu_ctrl_mean_ms'])} | --- | --- | --- | --- |"
            )
        ratio_str = "---" if r["npu_over_cuda_mean"] is None else f"{r['npu_over_cuda_mean']:.2f}×"
        lines.append(
            f"| {label} | **NPU AscendMotion-Cert+** | {r['npu_opt_verified']} | "
            f"**{_fmt(r['npu_opt_mean_ms'])}** | {_fmt(r['npu_opt_p50_ms'])} | "
            f"{_fmt(r['npu_opt_p95_ms'])} | {_fmt(r['npu_opt_dur_s'], 4)} | "
            f"{ratio_str} |"
        )
        lines.append(
            f"| {label} | CUDA ({r['cuda_device']}) | {r['cuda_verified']} | "
            f"{_fmt(r['cuda_mean_ms'])} | {_fmt(r['cuda_p50_ms'])} | "
            f"{_fmt(r['cuda_p95_ms'])} | {_fmt(r['cuda_dur_s'], 4)} | 1.00× |"
        )
    return "\n".join(lines) + "\n"


def render_latex(rows: Sequence[Dict[str, Any]], npu_hw: str, cuda_hw: str) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{Controlled 1:1 Unitree~G1 Comparison: {npu_hw} vs.\ {cuda_hw} (Identical SHA-256 Frozen Tasks; ms, Dur in s)}}",
        r"\label{tab:g1_npu_vs_cuda}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\footnotesize",
        r"\begin{tabular}{@{}ll|c|ccc|cc@{}}",
        r"\toprule",
        r"\textbf{Suite} & \textbf{Arm} & \textbf{Verified} & \textbf{Mean} & \textbf{$p_{50}$} & \textbf{$p_{95}$} & \textbf{Dur (s)} & \textbf{Ratio (Mean)} \\",
        r"\midrule",
    ]
    for i, r in enumerate(rows):
        if i > 0:
            lines.append(r"\midrule")
        label = f"G1-{r['dof']}"
        ratio = "---" if r["npu_over_cuda_mean"] is None else f"{r['npu_over_cuda_mean']:.2f}$\\times$"
        lines.append(
            f"{label} & NPU Baseline & ${r['npu_base_verified']}$ & ${_fmt(r['npu_base_mean_ms'])}$ & --- & --- & --- & --- \\\\"
        )
        lines.append(
            f"{label} & \\textbf{{NPU \\AscendMotion{{}}\\textsc{{-Cert+}}}} & ${r['npu_opt_verified']}$ & "
            f"$\\mathbf{{{_fmt(r['npu_opt_mean_ms'])}}}$ & ${_fmt(r['npu_opt_p50_ms'])}$ & "
            f"${_fmt(r['npu_opt_p95_ms'])}$ & ${_fmt(r['npu_opt_dur_s'], 4)}$ & {ratio} \\\\"
        )
        lines.append(
            f"{label} & CUDA ({r['cuda_device']}) & ${r['cuda_verified']}$ & "
            f"${_fmt(r['cuda_mean_ms'])}$ & ${_fmt(r['cuda_p50_ms'])}$ & "
            f"${_fmt(r['cuda_p95_ms'])}$ & ${_fmt(r['cuda_dur_s'], 4)}$ & $1.00\\times$ \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Compare Unitree G1 NPU summary vs CUDA report")
    ap.add_argument("--npu-summary", type=Path, required=True)
    ap.add_argument("--cuda-report", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--out-tex", type=Path, default=None)
    args = ap.parse_args(argv)

    npu_summary = json.loads(args.npu_summary.read_text(encoding="utf-8"))
    cuda_report = json.loads(args.cuda_report.read_text(encoding="utf-8"))
    rows = build_comparison_rows(npu_summary, cuda_report)
    npu_hw = npu_summary.get("hardware", "Ascend 950PR")
    cuda_hw = cuda_report.get("device", "CUDA GPU")

    md = render_markdown(rows, npu_hw, cuda_hw)
    tex = render_latex(rows, npu_hw, cuda_hw)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_tex is not None:
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(tex, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
