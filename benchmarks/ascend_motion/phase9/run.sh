#!/usr/bin/env bash
set -euo pipefail
cd /workspace/phase9
[[ "${ASCEND_RT_VISIBLE_DEVICES:?}" == 7 && "${ASCEND_VISIBLE_DEVICES:?}" == 7 && "${NPU_VISIBLE_DEVICES:?}" == 7 ]]
mkdir -p ascendc_cache triton-cache warp-cache
base=out/full5180_phase9
test ! -e "$base.json"
python3 -B -u src/runtime/run.py --out "$base.json" --limit 0 --masses 0 3 \
    --stream-a --stream-b --p4a --p4b --p5a --p6a --p6b --p8a \
    --check-interval 15 --prefer-fit4 --retry-octree 2>&1 | tee "$base.log"
python3 src/runtime/check_result.py "$base.json" "$base.log"
