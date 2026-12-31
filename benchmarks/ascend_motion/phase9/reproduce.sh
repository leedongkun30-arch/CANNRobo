#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${IMAGE:?Set IMAGE}" "${DATASET:?Set DATASET}" "${PYDEPS:?Set PYDEPS}" "${TRITON_VENDOR:?Set TRITON_VENDOR}" "${RUN_DIR:?Set RUN_DIR to a new absolute directory}"
for d in "$DATASET" "$PYDEPS" "$TRITON_VENDOR"; do [[ "$d" = /* && -d "$d" ]]; done
[[ "$RUN_DIR" = /* && "$RUN_DIR" != "$PWD"/* && ! -e "$RUN_DIR" ]]
(cd "$DATASET" && sha256sum -c - <<'HASH'
5165ad4fb55f93c63dbbdda6f25a14f3ceb24ee3305e27ad317f38f1e0d6ed0d  mb_set.yaml
9189186d83e51600a2c768aa7657933aa052150501852771994757052b797bbf  mpinets_set.yaml
HASH
)
bash stage.sh
NPU_ID="${NPU_ID:-0}"
exec 9>"${DEVICE_LOCK:-/var/lock/ascendmotion-npu${NPU_ID}.lock}"
flock -n 9
npu-smi info -t proc-mem -i "$NPU_ID" | grep 'No process in device.'
docker run --rm --network none --device="/dev/davinci${NPU_ID}" --device=/dev/davinci_manager --device=/dev/hisi_hdc \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
 -v "$RUN_DIR:/workspace" -v "$DATASET:/workspace/shared/dataset:ro" \
 -v "$PYDEPS:/opt/pydeps:ro" -v "$TRITON_VENDOR:/opt/triton_vendor:ro" \
 -e "ASCEND_RT_VISIBLE_DEVICES=$NPU_ID" -e "ASCEND_VISIBLE_DEVICES=$NPU_ID" -e "NPU_VISIBLE_DEVICES=$NPU_ID" \
 -e CUDA_VISIBLE_DEVICES=-1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
 -e TRITON_CACHE_DIR=/workspace/phase9/triton-cache -e WARP_CACHE_PATH=/workspace/phase9/warp-cache \
 "$IMAGE" bash -ec '
 export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
 export PYTHONPATH=/workspace/shared/curobo_patched:/opt/pydeps:/opt/triton_vendor:${PYTHONPATH:-}
 cd /workspace/phase9
 bash build.sh
 bash run.sh
 '
