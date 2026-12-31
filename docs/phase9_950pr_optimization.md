# Phase 9 Franka motion planning

Phase 9 uses a specialized Ascend C TimeOpt solver for four lanes and 29 knots. Other supported shapes use the reference solver. Fused Triton kernels pack derivative weights and select direct plans. The launcher installs lean CHOMP before graph capture and checks that both L-BFGS kernels ran. PyPTO handles seed generation and inverse kinematics. C++ handles graph dispatch, roadmap search and trajectory finalization.

## Recorded results

On **Ascend 950PR x1 (1650 MHz)**, the reference sweep ran one Franka Panda query at a time with NPUGraph replay. Each payload covered the same 799 MotionBenchMaker and 1,791 MPINets cases. Baseline is the archived certified planner before the optimization series. The 3 kg rows are a subset of the combined rows.

| Payload (queries) | Planner | Certified | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|
| 3 kg (2,590) | Baseline | 2,572 | 17.136 | 8.386 | 19.086 |
| 3 kg (2,590) | Phase 9 | 2,576 | 8.618 | 3.198 | 14.180 |
| 0+3 kg (5,180) | Baseline | 5,145 | 16.840 | 8.490 | 19.049 |
| 0+3 kg (5,180) | Phase 9 | 5,153 | 8.114 | 3.189 | 11.998 |

Latency includes retries and unsuccessful queries. The timer brackets synchronized `plan_pose` calls after warmup. It excludes setup, graph capture, scene loading and the subsequent independent C++ float64 check. Phase 9 recorded 7,704 timed graph replays, 0 timed captures, 0 timed NPUGraph fallbacks and 0 C++ float64 rejections. Of 27 uncertified pairs, 24 had no native plan and three failed native checks.

FP32 maximum absolute error against the reference was 0 for TimeOpt over 60 inputs and 0 for CHOMP over 176 steps, within the 0.0001 tolerance.

## Build and run Phase 9

Use an AArch64 Linux Docker host with an allocated physical device 7, a compatible driver, `npu-smi`, Git, `flock` and Python 3. The launcher locks that device, checks for other processes and maps it to logical device 0. Set `DEVICE_LOCK` to the shared lock path if needed.

Provide a local image with CANN 9.2, Bisheng, toolkit headers and libraries under `/usr/local/Ascend/ascend-toolkit/latest`, g++, Python 3.12.14, PyTorch 2.10 and matching torch_npu. The image and dependency directories must supply NumPy, SciPy, PyYAML, Warp, cuRobo dependencies, Triton-Ascend and PyPTO with `pypto_pro.runtime.compile_config`. Point `DATASET` at the original robometrics `mb_set.yaml` and `mpinets_set.yaml` directory.

Set `PATCH_DIR` to the directory containing `curobo_42498cf4_npu.patch`, `curobo_8991ec14_phase9.patch`, and `phase9_runtime.patch`. From the repository root, adjust the image and absolute paths below. Use a new run directory for each sweep.

```bash
git clone https://github.com/NVlabs/curobo.git "$HOME/curobo-phase9"
export CUROBO="$HOME/curobo-phase9" IMAGE=ascend-motion:9.2-torch2.10
export PATCH_DIR=/opt/motion/patches
export DATASET=/opt/robometrics/dataset PYDEPS=/opt/motion/deps
export TRITON_VENDOR=/opt/motion/triton RUN_DIR="$HOME/phase9-run"
bash benchmarks/ascend_motion/phase9/reproduce.sh
base="$RUN_DIR/phase9/out/full5180_phase9"
python3 benchmarks/ascend_motion/phase9/check_result.py "$base.json" "$base.log"
```

The launcher verifies the dataset hashes, exports cuRobo revision `8991ec140f1f03cca2725118575c857aa3aef70e`, and applies the NPU and Phase 9 patches inside the run directory. It builds the host libraries, compiles device kernels during setup and runs both payloads. The checker verifies the query pairs, solver settings, CHOMP calls, graph counters and at least 2,576 certified 3 kg cases and 5,153 combined. Timing varies across runs.
