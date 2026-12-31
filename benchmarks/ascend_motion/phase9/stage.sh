#!/usr/bin/env bash
# Assemble an isolated module tree. Keep the default planner and cuRobo checkout intact.
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${CUROBO:?Set CUROBO to an NVlabs/curobo Git checkout}" "${RUN_DIR:?Set RUN_DIR to a new absolute directory}"
[[ "$RUN_DIR" = /* && ! -e "$RUN_DIR" ]]
PATCH_DIR="${PATCH_DIR:-$PWD/src/patches}"
[[ "$PATCH_DIR" = /* ]] || PATCH_DIR="$PWD/$PATCH_DIR"
for patch in curobo_42498cf4_npu.patch curobo_8991ec14_phase9.patch phase9_runtime.patch; do
    if [[ ! -f "$PATCH_DIR/$patch" ]]; then
        echo "Missing $PATCH_DIR/$patch. Set PATCH_DIR to the directory containing the three legacy patches." >&2
        exit 1
    fi
done
rev=8991ec140f1f03cca2725118575c857aa3aef70e
git -C "$CUROBO" cat-file -e "$rev^{commit}"
mkdir "$RUN_DIR"
dep="$RUN_DIR/shared/curobo_patched"
modules="$RUN_DIR/phase9/src/runtime"
mkdir -p "$dep" "$RUN_DIR/shared/dataset" "$modules/src/compat" "$RUN_DIR/phase9/out"
git -C "$CUROBO" archive "$rev" curobo pyproject.toml | tar -x -C "$dep"
# Two upstream files changed since the original port. Apply their rebased hunks below.
export GIT_CEILING_DIRECTORIES="$RUN_DIR"
git -C "$dep" apply --exclude='*/planner_bi_rrt.py' --exclude='*/motion_trajectory_timeopt.py' \
    "$PATCH_DIR/curobo_42498cf4_npu.patch"
git -C "$dep" apply "$PATCH_DIR/curobo_8991ec14_phase9.patch"
cp src/ascend_motion/verification/franka_geometry.{cpp,h} "$RUN_DIR/phase9/src/"
cp src/ascend_motion/planner/*.py src/ascend_motion/kernels/*.py \
    src/ascend_motion/verification/proof_kit/*.py benchmarks/ascend_motion/evaluations/*.py "$modules/"
git -C "$modules" apply "$PATCH_DIR/phase9_runtime.patch"
cp -R src/ascend_motion/kernels/fast_seed_fitter "$modules/src/compat/fast-seed-fitter"
cp -R src/ascend_motion/phase9/{ascendc,cpp} "$modules/"
cp src/ascend_motion/phase9/*.py benchmarks/ascend_motion/phase9/*.py "$modules/"
cp benchmarks/ascend_motion/phase9/{build,run}.sh "$RUN_DIR/phase9/"
