# CANNRobo

<p align="center">
  <strong>Zero-Fork Robotic Motion Planning for cuRobo V2 on Huawei Ascend NPUs</strong>
</p>

<p align="center">
  <a href="https://leedongkun30-arch.github.io/CANNRobo/"><img src="https://img.shields.io/badge/Project_Page-GitHub_Pages-f59e0b?style=flat-square" alt="Project Page"></a>
  <a href="https://github.com/leedongkun30-arch/CANNRobo"><img src="https://img.shields.io/badge/GitHub-CANNRobo-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <a href="https://gitcode.com/leedongkun30-arch/CANNRobo"><img src="https://img.shields.io/badge/GitCode-Mirror-c71d23?style=flat-square" alt="GitCode"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563eb?style=flat-square" alt="License"></a>
  <a href="README_zh.md"><img src="https://img.shields.io/badge/Docs-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-059669?style=flat-square" alt="中文文档"></a>
</p>

**CANNRobo** brings [NVlabs/cuRobo V2](https://github.com/NVlabs/curobo) motion planning to **Huawei Ascend NPUs** (plus **CPU** and **Apple Silicon / Metal**) without forking or modifying a single line of upstream cuRobo. Calling `cannrobo.install("ascend")` intercepts cuRobo's CUDA kernel entrypoints at runtime and dispatches them across native **CANN Ascend C (`bisheng`)** kernels (with selectable **Ascend 950PR Hardware SIMT** default and portable **Vector SIMD** backends), **PyPTO-Pro** fused operators, and **NPUGraph** zero-fallback execution.

> **Project Page**: [https://leedongkun30-arch.github.io/CANNRobo/](https://leedongkun30-arch.github.io/CANNRobo/) · **中文文档**: [README_zh.md](README_zh.md) · **CANN SIG Recipe**: [cann/cann-recipes-embodied-ai#293](https://gitcode.com/cann/cann-recipes-embodied-ai/merge_requests/293)

---

## Highlights & Verified Results (Ascend 950PR, FP32, HF32 Off, NPUGraph)

All comparisons below use **matched-algorithm, same-device Ascend 950PR baselines** with explicit attribution between operator speed, NPUGraph capture restoration, and algorithmic policy trade-offs.

| Benchmark / Track | Fair Same-Device Baseline | CANNRobo Optimized | Verified Gain & Attribution | Validation |
|---|---|---|---|---|
| **Core Pure-CANN & Cross-Robot Zero-Triton** (`CANNROBO_PYPTO=0`, `triton` blocked; UR10e 6-DoF, Franka 7-DoF, Dual-UR10e 12-DoF) | `665.1–1,395.9 ms` (`torch_ref`, 8 NPUGraph fallbacks, TimeOpt `157–183 ms`) | **`529.2–1,275.4 ms`** (**`42/42` & `38/38` graph, 0 fallbacks**) | **35×–42× TimeOpt+InvDyn** (`157–183 → 4.29–5.05 ms`, **1.18×–1.26×** E2E; isolated: 18–28% op replacement + 72–82% capture recovery) | `0.0` pos err across 3 unseen/upstream robots; 24/24 pytest |
| **950PR Hardware SIMT vs. Fair-Tiled Vector SIMD** (TimeOpt `factor`, IRLS, 13L Franka RNEA) | Fair-tiled Vector SIMD (`vec8` @ `B≤512`; 1-wave 13L `vec128` @ `N=4096`) | **Hardware SIMT (`simt`, default)** | **2.91×–4.05×** TimeOpt (`3.29×` @ `B=128`), **1.84×–2.02×** IRLS, **1.41×–1.63×** RNEA (`1.43×` @ `N=4096`) | FP32 error `6.0e-8–1.5e-5` vs. FP64/CPU |
| **Franka Panda Lossless (`Stock-LBFGS+`, 5,180 q × 3)** | `20.471 ± 0.169 ms` (NPUGraph NPU Control) / `11.110 ms` (Arm B Triton) | **`10.788 ± 0.057 ms`** (**`C_v2` Hybrid**, 14 AC live, `p50=2.321 ms`) / `11.341 ms` (`PureCANN27`) | **1.90×** vs. Control (**beats Triton B by `−0.322 ms`**; `PureCANN27` `1.80×`; Stage 5 dominates `+83.6%` when ablated) | `5,152/5,180` pass, **0** FP64 rejections |
| **Franka Panda Early-Exit (`C_v2_wave15`, 5,180 q × 3)** | `20.471 ± 0.169 ms` (NPU Control) | **`6.397 ± 0.068 ms`** (`p95=9.290 ms`) / `6.788 ms` (`PureCANN27_w15`) | **3.20×** vs. Control (`PureCANN27` **3.02×**; `ci=15` early-exit trades trajectory duration) | **`5,153/5,180`** pass, **0** FP64 rejections |
| **Franka Panda Bitwise-Exact L-BFGS** (5,180 q) | `4.895 ms` (`f1-ctrl`, NPUGraph) | **`4.240 ms`** (`K1–K14f`, `K4` OFF) | **1.154×** bitwise-identical trajectory & route selection | `5,084/5,180` pass (`0` flips, `0.0` diff) |
| **Unitree G1-29 Whole-Body** (32 tasks, 3× same-die) | `247.44 ± 0.69 ms` (same-die NPU Control, 3×) | **`175.29 ± 0.47 ms`** (Arm B) / `186.16 ms` (`C_v2`) / `208.36 ms` (`PureCANN27`) | **1.41×** (Arm B) / **1.33×** (`C_v2`, `30/32` matched-attempt within `0.17%` of Triton) / **1.19×** (`PureCANN27`) | `18/32` pass, **0** FP64 violations |
| **Unitree G1-49 Whole-Body** (24 tasks, 3× same-die) | `528.39 ± 0.42 ms` (NPU Control, `21/24`) / `236.11 ms` (Arm B Triton, `21/24`) | **`224.36 ± 1.52 ms`** (**`C_v2` Hybrid**, 12 AC live incl. SIMT `s23_opt40`, **`22/24`**) / `263.51 ms` (`PureCANN27`, `22/24`) | **2.36×** vs. Control (**beats Triton B by `−11.76 ms` AND +1 solved task**; Stage 3 PRM `+39.9%–45.5%` & Stage 5 `+34.6%`) | **`22/24`** pass (`C_v2` & `PureCANN27`), **0** FP64 violations |

### Stage 1–5 Leave-One-Out Ablation, 18/27 Hybrid Gate & Cross-Robot Zero-Triton (103 Audited Runs)

Full matrix & machine-readable receipts: [`docs/stage_ablation_950pr.md`](docs/stage_ablation_950pr.md) · [`stage_ablation_summary.json`](docs/assets/ablation_950pr/stage_ablation_summary.json) · [`overnight_v2_summary.json`](docs/assets/ablation_950pr/overnight_v2_summary.json).

| Ablated Stage (Disabled from Hybrid Arm C) | Franka Panda (5,180 q × 3) | Δ vs. C | Unitree G1-49 (24 tasks × 3) | Δ vs. C |
|---|---:|---:|---:|---:|
| **Arm C (Full Hybrid Baseline)** | **`11.440 ± 0.033 ms`** | `0.0%` | **`238.322 ± 1.777 ms`** (`22/24`) | `0.0%` |
| **D (−Stage 1)** C++ Direct-Path / Host Accel | `12.815 ± 0.033 ms` | **`+1.375 ms (+12.0%)`** | `237.772 ± 1.342 ms` | `−0.550 ms (−0.2%)` |
| **E (−Stage 2)** Fused SeedIK / K12 / Pose T4 | `13.110 ± 0.055 ms` | **`+1.670 ms (+14.6%)`** | `239.516 ± 0.323 ms` | `+1.194 ms (+0.5%)` |
| **F (−Stage 3)** Prefix-Slice PRM / Octree / K9·K14a | `11.642 ± 0.046 ms` | `+0.202 ms (+1.8%)` | **`333.343 ± 0.816 ms`** (`346.71` w/o H4/S23) | **`+95.02 ms (+39.9% / +45.5%)`** |
| **G (−Stage 4)** CHOMP / Dyn L-BFGS / Wrench / Hoist | `11.691 ± 0.028 ms` | `+0.251 ms (+2.2%)` | `248.060 ± 0.598 ms` | **`+9.738 ms (+4.1%)`** |
| **H (−Stage 5)** TimeOpt ac56 / 4-Lane / RNEA / K7–K13 | **`21.009 ± 0.021 ms`** | **`+9.569 ms (+83.6%)`** | **`320.797 ± 1.116 ms`** | **`+82.48 ms (+34.6%)`** |

- **Stage 4 3-Way (Old Scalar AC `9dd3d85` → Vectorized AC `c43e0c2` vs. Triton 3.6.0)**: Franka CHOMP (`K4=1`) recovers **`−2.550 ms (−17.9%)`** (`14.273 → 11.723 ms`, within `0.9%` of Triton `11.620 ms`); Unitree G1-49 Dynamic L-BFGS recovers **`−5.205 ms`** (`243.527 → 238.322 ms`) and raises verified solves from `21/24` to **`22/24`** (`225.05 vs. 225.67 ms` on the 23 identical-attempt tasks).
- **Hybrid 18/27 Ascend C Gate**: 18 default-active native Ascend C hot-path kernels (21 measured cases, now including 4-warp Hardware SIMT `g1_s23_opt40_ac` `1.13–1.19×` over Triton) beat Triton 3.6.0 by **`1.05×–7.33×`** under NPUGraph (`k14a_octree_prune` `7.33×`, `k7_chol_F16` `3.24×`, `g1_pose_h1_fused1d` `2.65×`, `lbfgs_fused1_dyn` `1.81–2.05×`, `k11_required_dt` `1.82×`); the remaining 9 kernels stay gated via `should_use_native_cann_fallback_only()` for zero-Triton containers (`PureCANN27`).

<p align="center">
  <img src="docs/assets/humanoid_g1/demo_g1_comparison.gif" alt="Unitree G1 Whole-Body Motion Planning on Ascend 950PR" width="760">
</p>

> **Note on cross-hardware reference:** Earlier drafts compared `G1-Full` (`231.6 ms`, `3,399` replays, `3.09 s` motion) against an unmodified upstream cuRobo run on NVIDIA GB10 (`716.6 ms`, `16,519` replays, `15.68 s` motion, 1 timed capture leak). Because that GB10 run lacked floating-base periodic Euler wrapping and 4→16 retry (doing 3.11× more graph replays), we report **same-policy Ascend 950PR speedups** (`1.419×` / `2.292×` vs. NPU Control) rather than cross-hardware ratios.

---

## Execution Unit Study: Hardware SIMT (Default) vs. Fair-Tiled Vector SIMD vs. Cube Core

On Ascend 950PR (`dav-3510`), we benchmarked native execution paths under identical FP32 NPUGraph replay (`CANN 9.2.0`, HF32 off, 0 fallbacks). To avoid strawman Vector baselines, we compare SIMT against **fair-tiled Vector SIMD** (`TILE=8` for `B≤512` banded Cholesky, fixing core under-utilization in the naive `TILE=32` switch; and 1-wave 13-link `TILE=128` for Franka RNEA at `N=4096`).

| Workload | Shape | Hardware SIMT (`default`) | Fair Vector SIMD (`B3`) | Original Vector (`B2`) | Cube Core (FP32) | SIMT vs. Fair Vec |
|---|---|---:|---:|---:|---:|---:|
| TimeOpt `factor` | `B=7 / 32 / 64` | **`16.8 / 17.7 / 19.0 µs`** | `67.0 / 71.6 / 71.9 µs` (`T8`) | `67.4 / 71.5 / 71.8 µs` | `2,153 µs` | **3.79×–4.05×** |
| TimeOpt `factor` | `B=128 / 512` | **`22.1 / 48.9 µs`** | **`72.7 / 142.4 µs`** (`T8`, 16/56 blks) | `176.2 / 176.3 µs` (`T32`, 4/16 blks) | `2,499 µs` | **3.29× / 2.91×** |
| IRLS B-spline fitter | `14×12 / 96×28 / 224×16` | **`15.1 / 43.4 / 20.0 µs`** | **`27.9 / 87.7 / 37.8 µs`** (`T8`) | `28.0 / 198.0 / 91.8 µs` (`T32`) | — | **1.84×–2.02×** |
| Franka 13L/7D RNEA (k-only) | `N=32 / 256 / 1024` | **`27.9 / 28.6 / 32.5 µs`** | **`45.4 / 45.4 / 45.9 µs`** (`vec64`) | `49.3 / 49.4 / 50.3 µs` (`vec32`) | `1,713–3,089 µs` | **1.41×–1.63×** |
| Franka 13L/7D RNEA (k-only) | `N=4096` | **`33.7 µs`** (1 wave, 32 blks) | **`48.4 µs`** (`vec128`, 1 wave, 32 blks) | `143.3 µs` (`vec32`, 3 waves) | `3,089 µs` | **1.43×** |
| Native 6×6 inertia microbench | `N=32..4096`, `(N,6)@(6,6)` | `13.2–13.6 µs` | `13.5–14.0 µs` | `13.5–14.0 µs` | `13.4–13.9 µs` (`Mmad`) | Launch-floor bound |

- **Why SIMT still beats fair-tiled Vector SIMD**: Banded Cholesky maps one 32-thread warp per 32-order system so each lane holds a row in registers and exchanges pivots via single-cycle `WarpShflSync` (eliminating AoS↔SoA UB transposes and `PipeBarrier<PIPE_ALL>`), yielding **1.84×–4.05×** even with optimal `TILE=8` core utilization. On RNEA, hardware `AscendC::Simt::Sincos` beats a ~38-op SIMD trig polynomial by a clean **1.41×–1.63×** even when Vector SIMD matches SIMT's 1-wave `TILE=128` launch at `N=4096`.
- **Why Cube Core is avoided**: `6×6` inertia products (`0.295 MFLOPs` at `N=4096`) and 4-band `32×32` solves sit far below FP32 Cube `M16×K8×N16` saturation; offloading sub-blocks adds Cube↔Vector sync and GM traffic (`13.8×–36.7×` slower). FP16 Cube degrades Franka RNEA torque accuracy to `0.060–0.098 N·m`.
- **Selectable backend**: Set `CANNROBO_ASCEND_AC_BACKEND=auto|simt|vec` (or pass `backend=`). `auto` uses `simt` on `dav-3510` and falls back to portable, UB-self-contained `vec` on other architectures or when RNEA uses `f_ext` / `save_for_backward=True`.

---

## Quickstart

### 1. Pure-CANN Ascend 950PR (No PyPTO, No Triton Required)

Verified with **Ascend 950PR**, **CANN 9.2.0** (`bisheng`), **Python 3.12**, **PyTorch 2.10.0**, **`torch_npu` 2.10.0**, and pinned upstream [`NVlabs/curobo` `8991ec14`](https://github.com/NVlabs/curobo/tree/8991ec140f1f03cca2725118575c857aa3aef70e).

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export CANNROBO_PYPTO=0
export CANNROBO_ASCEND_AC=1
export CANNROBO_ASCEND_AC_BACKEND=auto   # auto -> simt on 950PR; set 'vec' for portable Vector SIMD

git clone https://github.com/leedongkun30-arch/CANNRobo.git
# Or GitCode mirror: git clone https://gitcode.com/leedongkun30-arch/CANNRobo.git
git clone https://github.com/NVlabs/curobo.git curobo-upstream
git -C curobo-upstream checkout --detach 8991ec140f1f03cca2725118575c857aa3aef70e

python3 -m pip install -e ./curobo-upstream -e ./CANNRobo pytest
```

Run the Ascend C dual-backend (`simt` + `vec`) test suite (**24/24 passed, 0 skipped**) and the Franka E2E NPUGraph benchmark:

```bash
cd CANNRobo
PYTHONPATH=src:. pytest -q -rs tests/test_ascend_ac_dynamics.py tests/test_ascend_ac_banded_cholesky.py

PYTHONPATH=src:../curobo-upstream python3 tools/bench.py \
  --device npu --cuda-graph 1 --repeat 7 \
  --workloads plan_pose_timeopt plan_pose_timeopt_invdyn
```

### 2. Minimal Python Usage

```python
import cannrobo

cannrobo.install("ascend")  # also supports "cpu" and "mps" (Apple Silicon)
from cannrobo.kinematics import Kinematics
from cannrobo.ik import InverseKinematics
from cannrobo.motion_planner import MotionPlanner
```

---

## Repository Map

| Path | Description |
|---|---|
| [`src/cannrobo/ascend_ac/`](src/cannrobo/ascend_ac/) | Pure-CANN `bisheng` Ascend C RNEA & TimeOpt/IRLS banded Cholesky kernels with `auto\|simt\|vec` selector and SHA-256 disk cache |
| [`src/cannrobo/pypto/`](src/cannrobo/pypto/) | PyPTO-Pro fused operators covering kinematics, LM-IK, collision, costs, L-BFGS, B-spline, TimeOpt, and dynamics |
| [`src/cannrobo/backends/`](src/cannrobo/backends/) | Reference PyTorch (`torch_ref`) and Apple Silicon (`metal`) backends with NPUGraph-safe dispatch hooks |
| [`src/cannrobo/npugraph.py`](src/cannrobo/npugraph.py) | `torch.npu.NPUGraph` executor wrapper with capture/fallback telemetry |
| [`src/ascend_motion/native_cann/`](src/ascend_motion/native_cann/) | 27 pure-CANN Ascend C hot-path kernels (17 Franka + 10 Unitree G1, 100% Triton-free self-collision pipeline) + PyPTO bridge |
| [`src/ascend_motion/lbfgs_kopt/`](src/ascend_motion/lbfgs_kopt/) | Bitwise-exact L-BFGS, Wolfe line-search fusion, and collision/pose-error kernels |
| [`src/ascend_motion/phase9/`](src/ascend_motion/phase9/) | Lean CHOMP L-BFGS and specialized 4-lane TimeOpt runtime |
| [`src/ascend_motion/humanoid_g1/`](src/ascend_motion/humanoid_g1/) | Unitree G1-29 / G1-49 prefix-sliced PRM interpolation and bitmask self-collision runtime |
| [`src/ascend_motion/verification/`](src/ascend_motion/verification/) | Independent C++ FP64 geometry/trajectory validators and MuJoCo rollout checks |
| [`docs/`](docs/) | [Project Page](docs/index.html), [Stage 1–5 Ablation](docs/stage_ablation_950pr.md), [Architecture](docs/architecture.md), [Kernel Inventory](docs/kernel-inventory.md), [Execution Unit Ablation](docs/execution_unit_ablation.md), [Wave 4](docs/lbfgs_bitexact_kernel_opt.md), [Phase 9](docs/phase9_950pr_optimization.md), [Unitree G1](docs/humanoid_g1_950pr_optimization.md) |

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CANNROBO_ASCEND_AC` | `1` | Enable/disable native `bisheng` Ascend C RNEA and banded Cholesky dispatch (`0` disables for A/B control) |
| `CANNROBO_ASCEND_AC_BACKEND` | `auto` | Select Ascend C execution backend: `auto` (`simt` on `dav-3510`, `vec` elsewhere), `simt`, or `vec` |
| `CANNROBO_ASCEND_AC_SOC` | `dav-3510` | Override `bisheng --npu-arch` target |
| `CANNROBO_ASCEND_AC_CACHE_DIR` | system temp / `~/.cache` | Directory for SHA-256-keyed compiled `.so` artifacts |
| `CANNROBO_PYPTO` | `1` | Enable/disable PyPTO-Pro operator dispatch (`0` forces Pure-CANN Ascend C + Torch path) |

---

## License & Attribution

CANNRobo is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Portions adapted from [NVlabs/cuRobo](https://github.com/NVlabs/curobo) retain the original notice: `Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.` Upstream cuRobo, robot assets, and third-party benchmark datasets remain governed by their respective licenses.
