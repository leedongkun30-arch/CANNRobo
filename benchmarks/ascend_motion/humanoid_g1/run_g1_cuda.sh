#!/usr/bin/env bash
set -euo pipefail

# One-command 1:1 Unitree G1 (29-DoF & 49-DoF) CUDA GPU reference runner.
# Runs one solver shape per process to match the Ascend 950PR isolation protocol.
#
# Usage:
#   CUROBO_ROOT=/path/to/curobo bash benchmarks/ascend_motion/humanoid_g1/run_g1_cuda.sh [out_dir]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/out_g1_cuda}"
NPU_SUMMARY="${NPU_SUMMARY:-$REPO_ROOT/docs/assets/humanoid_g1/humanoid_g1_summary.json}"
TASKS_DIR="${TASKS_DIR:-$SCRIPT_DIR/tasks}"
CUROBO_ROOT="${CUROBO_ROOT:-}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-5}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$OUT_DIR"

EXTRA_ARGS=()
if [[ -n "$CUROBO_ROOT" ]]; then
  EXTRA_ARGS+=(--curobo-root "$CUROBO_ROOT")
fi
if [[ -n "${EXPORT_TRAJ_DIR:-}" ]]; then
  EXTRA_ARGS+=(--export-traj-dir "$EXPORT_TRAJ_DIR")
fi

for suite in ik_single ik_batch plan29 plan49; do
  echo "[run_g1_cuda] Running suite=$suite on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  python3 "$SCRIPT_DIR/bench_g1_cuda_ref.py" \
    --suite "$suite" \
    --tasks-dir "$TASKS_DIR" \
    --max-attempts "$MAX_ATTEMPTS" \
    --out "$OUT_DIR/${suite}.json" \
    "${EXTRA_ARGS[@]}"
done

python3 - "$OUT_DIR" <<'PY'
import json, pathlib, sys
out_dir = pathlib.Path(sys.argv[1])
merged = {"backend": "cuda", "task_sha256": {}, "suites": {}}
for suite in ("ik_single", "ik_batch", "plan29", "plan49"):
    part = json.loads((out_dir / f"{suite}.json").read_text(encoding="utf-8"))
    merged["device"] = part.get("device", merged.get("device"))
    merged["task_sha256"].update(part.get("task_sha256", {}))
    merged["suites"].update(part.get("suites", {}))
(out_dir / "g1_cuda_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
print(f"[run_g1_cuda] Merged -> {out_dir / 'g1_cuda_report.json'}")
PY

python3 "$SCRIPT_DIR/compare_npu_vs_cuda.py" \
  --npu-summary "$NPU_SUMMARY" \
  --cuda-report "$OUT_DIR/g1_cuda_report.json" \
  --out-md "$OUT_DIR/g1_npu_vs_cuda.md" \
  --out-tex "$OUT_DIR/g1_npu_vs_cuda.tex"
