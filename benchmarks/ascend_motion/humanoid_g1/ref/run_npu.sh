#!/usr/bin/env bash
set -euo pipefail
NPU_ID="${1:-${NPU_ID:-0}}"
[[ "$NPU_ID" =~ ^[0-7]$ ]] || { echo "Specify physical NPU index 0-7" >&2; exit 2; }
[[ $# -gt 0 ]] && shift
# Use this entry point on both sides of Docker. Keep the original package wrapper intact.
if [[ ${H1_IN_CONTAINER:-} == 1 ]]; then
    [[ $ASCEND_RT_VISIBLE_DEVICES == "$NPU_ID" && $ASCEND_VISIBLE_DEVICES == "$NPU_ID" && $NPU_VISIBLE_DEVICES == "$NPU_ID" ]] || exit 6
    if [[ ${1:-} == --step3 ]]; then
        cd /workspace
        for phase in ik_single ik_batch plan29 plan49 report xray_plan29 xray_plan49 xray; do
            echo "H1_START $phase $(date -u +%FT%TZ)"
            timeout -k 15s 30m python -B -u /workspace/h1/baseline.py "$phase" 2>&1 | tee -a "out/h1_${phase}.log"
        done
    else
        [[ ${1:-} == /workspace/out/* && $# -ge 2 ]]
        log=$1
        shift
        python -B -u "$@" 2>&1 | tee "$log"
    fi
    exit 0
fi
G1_ROOT="${ASCENDMOTION_G1_ROOT:-.}"
cd "$G1_ROOT"
[[ $PWD == "$(pwd -P)" && ! -L "npu${NPU_ID}.lock" ]]
exec flock -x "$G1_ROOT/npu${NPU_ID}.lock" env NPU_ID="$NPU_ID" bash -euo pipefail -s -- "$@" <<'LOCKED'
check_idle() {
    local report
    report=$(timeout 3 npu-smi info -t proc-mem -i "$NPU_ID") || return 1
    printf '%s\n' "$report"
    grep -Fq 'No process in device.' <<<"$report"
}
check_idle || { echo "Cannot confirm NPU ${NPU_ID} idle"; exit 4; }
deadline=30m
step3=0
if [[ ${1:-} == --build ]]; then
    set -- bash /workspace/h1/build_check.sh
elif [[ ${1:-} == --tasks ]]; then
    set -- python -B -u /workspace/h1/freeze.py --root /workspace --verify /workspace/h1/frozen --publish /workspace/tasks
elif [[ ${1:-} == --step3 ]]; then
    [[ $# == 1 ]]
    if [[ -s out/g1_baseline_report.json || -s out/g1_baseline_xray.json ]]; then
        echo 'H1_EXISTING_REPORT preserved. Inspect before resuming.'
        exit 12
    fi
    (cd tasks && sha256sum -c <(sed 's|  frozen/|  |' ../h1/inputs.sha256))
    echo H1_TASK_HASHES_OK
    for f in p9_b/work/libfranka_geometry.so shared/am_src/flat/libfranka_geometry.so p9_b/deep.so p6_a/p6a_cpp_trajopt.so p8_a/p7a_cpp_prm.so p9_b/p6b_cpp_direct.so p9_b/p8b_wave.so; do
        [[ -s $f ]] || { echo "H1_MISSING_BUILD_OUTPUT $f"; exit 11; }
    done
    echo H1_BUILD_REUSED
    deadline=4h
    step3=1
    set -- bash /workspace/h1/run_npu.sh "$NPU_ID" --step3
else
    [[ ${1:-} == /workspace/out/* && $# -ge 2 ]]
    set -- bash /workspace/h1/run_npu.sh "$NPU_ID" "$@"
fi
image="${CANN_IMAGE:?Set CANN_IMAGE to your Ascend CANN Docker image}"
docker image inspect -f 'image={{.Id}}' "$image"
deps="${ASCENDMOTION_DEPS_DIR:-./deps}"
[[ -d $deps/pydeps && $(realpath "$deps/pydeps") == "$deps/"* ]] || { echo "Missing or external pydeps"; exit 5; }
# Never mask /opt/triton_vendor or create a directory in the read-only dependency tree.
dep_mounts=(--mount "type=bind,src=$deps/pydeps,dst=/opt/c1218/pydeps,readonly")
for d in "$deps/triton_vendor" "$deps/kit/vendor" "$deps/kit/vendor/triton_vendor"; do
    if [[ -f $d/triton/__init__.py && $(realpath "$d") == "$deps/"* ]]; then
        dep_mounts+=(--mount "type=bind,src=$d,dst=/opt/h1_vendor,readonly")
        echo "read-only Triton candidate: $d"
        break
    fi
done
if (( ${#dep_mounts[@]} == 2 )); then
    # Same read-only vendor source as the archived native static-graph host launcher.
    # --mount fails on a missing source and never creates a directory there.
    legacy="${ASCENDMOTION_TRITON_VENDOR:-}"
    if [[ -n "$legacy" && -f "$legacy/triton/__init__.py" ]]; then
        dep_mounts+=(--mount "type=bind,src=$legacy,dst=/opt/triton_vendor,readonly")
        echo "H1_TRITON_SOURCE read-only $legacy"
    else
        echo "H1_TRITON_SOURCE checking image and pydeps"
        find "$deps" -maxdepth 6 \( -path "*/triton/__init__.py" -o -iname "*triton*.whl" \) -print | head -20 || :
    fi
fi
mkdir -p out tasks h_kernels
# Privileged Docker also populates /dev with other host devices. Cover the
# non-target compute paths in the container only, before the entry point.
mask=()
for i in 0 1 2 3 4 5 6 7; do
    [[ "$i" == "$NPU_ID" ]] && continue
    mask+=(--mount "type=bind,src=/dev/null,dst=/dev/davinci$i,readonly")
done
device_id=$(stat -Lc '%t:%T' "/dev/davinci${NPU_ID}")
rc=0
docker run --rm --privileged --network none --name "am-g1-h1-$$" \
    --device="/dev/davinci${NPU_ID}" \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    "${mask[@]}" -e "H1_DEVICE_ID=$device_id" -e "NPU_ID=$NPU_ID" \
    --mount type=bind,src="$G1_ROOT",dst=/workspace -w /workspace \
    "${dep_mounts[@]}" \
    -e "H1_DEADLINE=$deadline" -e H1_IN_CONTAINER=1 -e "ASCEND_RT_VISIBLE_DEVICES=$NPU_ID" -e "ASCEND_VISIBLE_DEVICES=$NPU_ID" -e "NPU_VISIBLE_DEVICES=$NPU_ID" \
    -e CUDA_VISIBLE_DEVICES=-1 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONNOUSERSITE=1 \
    -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e TRITON_CACHE_DIR=/workspace/shared/triton-cache -e WARP_CACHE_PATH=/workspace/shared/warp-cache \
    "$image" bash -ec '
        [[ $ASCEND_RT_VISIBLE_DEVICES == "$NPU_ID" && $ASCEND_VISIBLE_DEVICES == "$NPU_ID" && $NPU_VISIBLE_DEVICES == "$NPU_ID" ]] || exit 6
        null_id=$(stat -Lc "%t:%T" /dev/null)
        target="/dev/davinci${NPU_ID}"
        [[ -c "$target" && $H1_DEVICE_ID != "$null_id" && $(stat -Lc "%t:%T" "$target") == "$H1_DEVICE_ID" ]] || {
            echo "Physical NPU ${NPU_ID} device mismatch"; exit 6;
        }
        for node in /dev/davinci[0-9]*; do
            [[ $node == "$target" || $(stat -Lc "%t:%T" "$node") == "$null_id" ]] || {
                echo "Unmasked compute path: $node"; exit 6;
            }
        done
        echo "H1_DEVICE_OK physical=${NPU_ID} rdev=$H1_DEVICE_ID"
        export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}
        export PYTHONPATH=/workspace/shared/am_src/flat:/workspace/shared/curobo_patched:/opt/c1218/pydeps:/opt/triton_vendor:/opt/h1_vendor:${PYTHONPATH:-}
        exec timeout -k 15s "$H1_DEADLINE" "$@"
    ' _ "$@" || rc=$?
check_idle || { echo "Could not verify post-run idle"; exit 7; }
if (( rc != 0 )); then exit "$rc"; fi
echo H1_CONTAINER_OK
if (( step3 )); then
    cd out || exit 13
    [[ -s g1_baseline_report.json && -s g1_baseline_xray.json ]] || exit 13
    sha256sum g1_baseline_report.json g1_baseline_xray.json > h1_results.sha256
    cat h1_results.sha256
    echo H1_STEP3_OK
fi
LOCKED
