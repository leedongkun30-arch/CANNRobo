# Ascend 950PR Bit-Exact L-BFGS, Hot-Path & Humanoid Kernel Optimization

## Overview

`src/ascend_motion/lbfgs_kopt/` implements a modular, **100% bit-exact (`0.00e+00`)** Triton-Ascend kernel pack targeting the **First L-BFGS** inner optimization loop, shared hot-path kernels (Homotopy Shortlist, Lipschitz Certifier, B-spline IRLS Fit4, Seed IK Rank+Gather, TimeOpt finish/validation), and **Wave 4 (`K14a–K14f`)** persistent/fused kernels on **Ascend 950PR (`1,650 MHz`, NPUGraph replay, FP32 with HF32 disabled)**.

The original AscendMotion benchmark also used a separate humanoid package (outside this port). It extends Wave 4 to **Unitree G1-29 (`29 DoF`)** and **Unitree G1-49 (`49 DoF`)** with 1-stage fused-trunk BranchFK (compile-time fixed-link constant folding), hybrid SIMD-16 Ascend C RNEA (`small_backend="vec"`), Direct-SoA H4 self-collision (`h4_collision_soa.py`), and modular runtime kernel overrides (`wave4_opt.py`).

## Package Structure

- `src/ascend_motion/lbfgs_kopt/config.py`: `LbfgsKoptConfig` dataclass (`from_env()`, `is_strictly_bit_exact()`, `active_ids()`) and `KERNEL_CATALOG`.
- `src/ascend_motion/lbfgs_kopt/kernels_lbfgs.py`: L-BFGS inner-step kernels (`K4` opt-in vector CHOMP, `K5a` vectorized B-spline pack, `K5c` 1-kernel Wolfe + update-best).
- `src/ascend_motion/lbfgs_kopt/kernels_hotpath.py`: Shared geometry, shortlist, and certifier kernels (`K7` Triton `tl.gather` small Cholesky, `K8` UB-gather SoA exact self-collision, `K9` dual-eta shortlist + skip AOS, `K10` SoA exact OBB certifier).
- `src/ascend_motion/lbfgs_kopt/kernels_timeopt.py`: Fitter, IK, and TimeOpt micro-op fusions (`K11a-d` 4-stage IRLS Fit4, `K12` Seed IK rank+gather, `K13a` `init_fit`, `K13b` TimeOpt finish status+copy, `K13c` `trajectory_validation_masks`).
- `src/ascend_motion/lbfgs_kopt/kernels_wave4.py`: Wave 4 strictly bit-exact kernels (`K14a` packed octree prune, `K14b` fused tool-pose convergence error, `K14c` L2 distance fusion, `K14d` binary self-collision check, `K14f` persistent 56-core static cuboid).
- `src/ascend_motion/lbfgs_kopt/installer.py`: `install_lbfgs_kopt(config=...)` context manager returning per-kernel activation counters.
- `src/ascend_motion/boost/`: Phase 10 OBB DeepSets and banded Gauss–Newton primitives. The benchmarks below measure the integrated planner and do not isolate Boost.

## Usage

Install the matching Triton-Ascend runtime and make the upstream cuRobo checkout and AscendMotion planner and Phase 9 modules importable before enabling the full pack. CANNRobo packages the kernels and installer separately from those planner dependencies.

```python
from ascend_motion import ensure_runtime_path
from ascend_motion.lbfgs_kopt import install_lbfgs_kopt

ensure_runtime_path()
# Default strictly bit-exact pack (K1-K3b, K5a-c, K7-K14f; K4 disabled by default)
with install_lbfgs_kopt() as kopt_hits:
    ...
```

Environment variables:
- `KOPT_DISABLE`: comma-separated kernel IDs or subkeys to disable (e.g., `KOPT_DISABLE=k11c,k14f`).
- `KOPT_ENABLE_K4=1`: opt-in to vector-loop 1-kernel CHOMP (`K4`, non-exact 1-ULP ablation).
- In the separate humanoid package, `G1_LM_KB2`, `G1_WRENCH_P56`, `G1_VJP_1WAVE`, `G1_POSE_T4`, `G1_CUBOID_KS8`, `G1_TO_CELL`, `G1_S23_GRID`: Unitree G1 Wave 4 runtime overrides (`G1Wave4Config.from_env()`).

## AscendMotion reference benchmark results (`Ascend 950PR ×1 @ 1,650 MHz`, NPUGraph Replay, HF32 Off)

### 1. Franka Panda Full `5,180`-Query Corpus (`0 kg + 3 kg`, `799` MotionBenchMaker + `1,791` MPINets each)

| Suite | Configuration | Certified | Ext. Rej. | Direct Hits | Mean (ms) | Delta / Speedup | p50 / p95 (ms) | Mean Dur (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `0 kg` (`n=2,590`) | Matched Control (`a3d5qbfct`) | `2,550/2,590` (`98.46%`) | `0` | `1,713` | `4.843` | — | `3.034` / `15.546` | `1.4585` |
| `0 kg` (`n=2,590`) | **Wave 4 (`K1–K14f`, Default)** | **`2,550/2,590` (`98.46%`)** | **`0`** | **`1,713`** | **`4.144`** | **`-0.700 ms` (`-14.45%`, `1.169×`)** | **`2.426` / `13.589`** | **`1.4585`** |
| `3 kg` (`n=2,590`) | Matched Control (`a3d5qbfct`) | `2,534/2,590` (`97.84%`) | `0` | `1,700` | `4.947` | — | `3.008` / `17.065` | `1.5190` |
| `3 kg` (`n=2,590`) | **Wave 4 (`K1–K14f`, Default)** | **`2,534/2,590` (`97.84%`)** | **`0`** | **`1,700`** | **`4.337`** | **`-0.610 ms` (`-12.33%`, `1.141×`)** | **`2.420` / `15.609`** | **`1.5190`** |
| **Combined `5,180`** | **Control → Wave 4 (`K1–K14f`)** | **`5,084/5,180` (`98.15%`)** | **`0`** | **`3,413`** | **`4.895 → 4.240`** | **`-0.655 ms` (`-13.38%`, `1.154×`)** | **`3.021 → 2.423`** | **Exact** |

- **Franka Exactness**: `0/5,180` acceptance flips, `0/5,180` route flips, `max_dur_diff = 0.00e+00 s`, `max_pos_err_diff = 0.00e+00 mm`, `max_rot_err_diff = 0.00e+00 deg`, `0` timed graph captures, `0` fallbacks.
- **3× Alternating Held-Out Repeats (`n=519`, `3 kg`, A/B–B/A–A/B)**: Control `4.777 ± 0.014 ms` → Wave 4 **`4.118 ± 0.018 ms`** (`-0.659 ms`, **`-13.80%`**, **`1.160×`**; `0/519` flips and `0.00e+00` diff on all 3 repeats; Direct bucket `1.992 ms` sub-2 ms).

### 2. Unitree G1-29 (`n=32`) & G1-49 (`n=24`, Unmodified `max_attempts=5`, FP64 Verified, `0` Violations)

| Suite | Configuration | Verified | Mean (ms) | p50 (ms) | p95 (ms) | Mean Dur (s) | Replays | vs NPU Control | vs GB10 CUDA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G1-29 (`n=32`) | NVIDIA GB10 CUDA (ref) | `17/32` | `202.309` | `138.555` | `532.375` | `1.2389` | — | — | `1.000×` |
| G1-29 (`n=32`) | NPU Matched Control | `18/32` | `250.160` | `140.735` | `651.586` | `1.2333` | `2,332` | `1.000×` | `0.809×` |
| **G1-29 (`n=32`)** | **Ascend 950PR Wave 4 (`n=3` repeats)** | **`18/32`** | **`200.886 ± 0.774`** | **`106.715`** | **`536.708`** | **`1.2333`** | **`2,332`** | **`1.245×` (`-19.70%`)** | **`1.007×` (`1.298×` p50)** |
| G1-49 (`n=24`) | NVIDIA GB10 CUDA (ref) | `20/24` | `716.591` | `145.813` | — | `15.6796` | — | — | `1.000×` |
| G1-49 (`n=24`) | NPU Matched Control | `21/24` | `527.356` | `108.687` | `2,257.294` | `3.0896` | `5,317` | `1.000×` | `1.359×` |
| **G1-49 (`n=24`)** | **Ascend 950PR Wave 4 (`n=3` repeats)** | **`21/24`** | **`375.077 ± 1.204`** | **`67.493`** | **`1,679.071`** | **`3.0896`** | **`5,317`** | **`1.406×` (`-28.88%`)** | **`1.911×` (`2.160×` p50)** |

- **Unitree G1 Parity & Safety**: `0/32` (G1-29) and `0/24` (G1-49) acceptance/attempt flips, identical NPUGraph replay counts (`2,332` and `5,317`), `pos_diff = 0.00e+00`, `rot_diff = 0.00e+00`, `max_dur_diff = 1.72e-04 s` (G1-29) / `2.79e-04 s` (G1-49), `0` FP64 planner-audit violations (`nonfinite=0, joint_limit=0, collision=0, self_collision=0`), strict torque gate PASS on G1-49, `0` timed captures/fallbacks, `100%` `1,650 MHz` locked across all 3/3 repeats per suite.

## Unit Tests

```bash
PYTHONPATH=src:. pytest -q tests/test_ascend_motion_kopt.py
```
