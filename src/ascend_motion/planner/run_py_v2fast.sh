#!/usr/bin/env bash
set -eo pipefail
card=$1
script=$2
shift 2
root="${CANNROBO_WORK_ROOT:-$(pwd)}"
src="${CUROBO_SRC_ROOT:-$root/curobo}"
deps="${CANNROBO_EXTRA_DEPS:-}"
source "${ASCEND_TOOLKIT_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export CUDA_VISIBLE_DEVICES="-1"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCH_COMPILE_DISABLE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES="$card"
export ASCEND_VISIBLE_DEVICES="$card"
export NPU_VISIBLE_DEVICES="$card"
export TRITON_CACHE_DIR="$root/triton-cache"
export WARP_CACHE_PATH="$root/warp-cache"
export PYTHONPATH="$root:$src:$old:$old/evaluations:$deps"
exec /usr/local/bin/python -B -u "$root/$script" "$@"
