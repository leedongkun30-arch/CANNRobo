# Ascend 950PR Execution Unit Ablation: Hardware SIMT vs. Fair-Tiled Vector SIMD vs. Cube Core

This document summarizes controlled hardware measurements comparing three execution paths on **Ascend 950PR** for cuRobo's core motion-planning bottlenecks: **TimeOpt 4-band 32-order Cholesky (`factor` / `correct`)**, **B-spline IRLS banded Cholesky**, and **Recursive Newton–Euler inverse dynamics (RNEA)**, together with an explicit **NPUGraph capture-vs-operator isolation study**.

## Test Environment & Methodology

- **Hardware**: Single Ascend 950PR (`dav-3510`)
- **Software**: CANN 9.2.0 (`bisheng` `-xasc`), Python 3.12, PyTorch 2.10.0, `torch_npu` 2.10.0
- **Execution Mode**: FP32, HF32 disabled, `CANNROBO_PYPTO=0`, `has_triton=False`, **NPUGraph replay (0 fallbacks)**
- **Fairness Audit & Vector SIMD Tuning**: Initial `vec` benchmarks switched from `TILE=8` to `TILE=32` at `batch > 64` (leaving only 4/56 Vector cores active at `B=128`, `176.2 µs`) and capped 13-link Franka RNEA at `TILE=32` (3 waves at `N=4096`, `143.3 µs`). Below we report **fair-tiled Vector SIMD (`B3`)** — using `TILE=8` (`batch <= 512`, now the default in `banded_cholesky.py`, `2.26×–2.43×` faster for `vec`) and 1-wave 13-link `TILE=64/128` (`0.0` diff vs. `vec32`, `2.96×` faster for `vec` at `N=4096`) — alongside original `B2` figures for transparency.

## 1. Three-Way Measured Results (NPUGraph, Zero Fallbacks)

| Workload | Shape | 950PR Hardware SIMT (`default`) | Fair Vector SIMD (`B3`) | Original Vector (`B2`) | Cube-Assisted (FP32) | SIMT vs. Fair Vec | Max Abs Error (SIMT FP32) |
|---|---|---:|---:|---:|---:|---:|---:|
| TimeOpt `factor` | `B=7 / 32 / 64`, `32×4` | **`16.8 / 17.7 / 19.0 µs`** | `67.0 / 71.6 / 71.9 µs` (`T8`) | `67.4 / 71.5 / 71.8 µs` | `2,153 µs` | **3.79×–4.05×** | `6.0e-8` |
| TimeOpt `factor` | `B=128`, `32×4` | **`22.1 µs`** (32 blks) | **`72.7 µs`** (`T8`, 16 blks) | `176.2 µs` (`T32`, 4 blks) | `2,499 µs` | **3.29×** | `1.2e-7` |
| TimeOpt `factor` | `B=512`, `32×4` | **`48.9 µs`** (56 blks) | **`142.4 µs`** (`T8`, 56 blks) | `176.3 µs` (`T32`, 16 blks) | — | **2.91×** | `1.2e-7` |
| IRLS B-spline fitter | `14×12×6` | **`15.1 µs`** | `27.9 µs` (`T8`) | `28.0 µs` (`T8`) | — | **1.84×** | `6.0e-8` |
| IRLS B-spline fitter | `96×28×8` / `224×16×6` | **`43.4 / 20.0 µs`** | **`87.7 / 37.8 µs`** (`T8`) | `198.0 / 91.8 µs` (`T32`) | — | **2.02× / 1.89×** | `8.9e-8` |
| Franka 13L/7D RNEA (k-only) | `N=32 / 256 / 1024` | **`27.9 / 28.6 / 32.5 µs`** | **`45.4 / 45.4 / 45.9 µs`** (`vec64`) | `49.3 / 49.4 / 50.3 µs` (`vec32`) | `1,713–3,089 µs` | **1.41×–1.63×** | `7.6e-6–1.5e-5` |
| Franka 13L/7D RNEA (k-only) | `N=4096` (1 wave) | **`33.7 µs`** (32 blks) | **`48.4 µs`** (`vec128`, 32 blks) | `143.3 µs` (`vec32`, 3 waves) | `3,089 µs` | **1.43×** | `1.5e-5` |
| Native 6×6 inertia microbench | `N=32..4096`, `(N,6)@(6,6)` | `13.2–13.6 µs` | `13.5–14.0 µs` | `13.5–14.0 µs` | `13.4–13.9 µs` (`Mmad`) | Launch-floor (`~13.5 µs`) | `1.2e-7–1.9e-6` |

> **FP16 Cube accuracy check**: Running Cube in FP16 degrades TimeOpt error to `1.65e-5 / 2.65e-5` (`B=128/512`, violating `1e-5`) and degrades Franka RNEA torque error to **`0.060–0.098 N·m`** (nearly four orders of magnitude worse than FP32 `~1e-5`) while remaining slower (`1,980–3,409 µs`) due to cast overhead.

## 2. NPUGraph Capture vs. Operator Replacement Isolation (`CANNROBO_PYPTO=0`, `repeat=3`)

To separate pure operator speed from NPUGraph capture restoration (`30/38 → 38/38`), we benchmarked an explicit eager isolation arm (`cuda_graph=0`) alongside the captured `38/38` arms on unmodified `NVlabs/curobo@8991ec1`:

| Arm | Graph State | `plan_pose_timeopt` E2E / TimeOpt (ms) | `plan_pose_timeopt_invdyn` E2E / TimeOpt (ms) | Share of TimeOpt Reduction |
|---|---|---:|---:|---|
| Control (`AC=0`, `torch_ref`) | `30/38` (8 fallbacks) | `715.69` / **`165.92`** | `730.23` / **`178.01`** | Baseline (CPU `cholesky_ex` / `.tolist()` fallbacks) |
| Vector Eager (`AC=1`, `cg=0`) | Eager isolation | `1,523.27` / **`137.05`** | `1,478.20` / **`129.59`** | **17.8% / 27.9%** (`1.21× / 1.37×` pure op replacement) |
| SIMT Eager (`AC=1`, `cg=0`) | Eager isolation | `1,456.59` / **`141.05`** | `1,352.98` / **`139.76`** | `1.18× / 1.27×` pure op replacement |
| **Vector Graph (`vec`)** | **`38/38` (0 fallbacks)** | **`600.97`** / **`3.41`** | **`600.56`** / **`4.47`** | **+82.2% / +72.1%** (`40.2× / 29.0×` capture recovery) |
| **SIMT Graph (`default`)** | **`38/38` (0 fallbacks)** | **`601.43`** / **`3.71`** | **`600.24`** / **`4.28`** | `<0.1%` E2E diff vs. `vec` (non-TimeOpt Torch ops dominate) |

## 3. Structural Root Causes

1. **Why 950PR Hardware SIMT beats fair-tiled Vector SIMD**:
   - **Banded Cholesky (`1.84×–4.05×`)**: Even with optimal `TILE=8` core utilization (`16/56` cores at `B=128`), Vector SIMD still performs scalar `GetValue`/`SetValue` AoS↔SoA UB transposes and `PipeBarrier<PIPE_ALL>` staging. 950PR SIMT keeps one row per warp lane in registers and exchanges pivots via single-cycle `AscendC::Simt::WarpShflSync` — zero transpose, zero UB staging.
   - **Franka 13L RNEA (`1.41×–1.63×`)**: Even when Vector SIMD matches SIMT's 1-wave launch (`vec128`, 32 blocks at `N=4096`), single-op hardware `AscendC::Simt::Sincos` cleanly outperforms the ~38-op SIMD trig polynomial.
2. **Why Cube Core is avoided (`13.8×–36.7×` slower)**:
   - `6×6` inertia products (`0.295 MFLOPs` at `N=4096`) and 4-band `32×32` solves sit far below FP32 Cube `M16×K8×N16` saturation; offloading sub-blocks adds Cube↔Vector sync and GM traffic, while FP16 Cube breaks RNEA torque accuracy (`0.060–0.098 N·m`).

## 4. Selectable Backend Policy (`CANNROBO_ASCEND_AC_BACKEND`)

- **`auto` (default)**: Selects hardware **`simt`** on Ascend 950PR (`dav-3510`) and automatically falls back to portable **`vec`** on non-`dav-3510` targets or when RNEA uses `f_ext` / `save_for_backward=True`.
- **`vec` (optional)**: Cross-generation portable and UB-self-contained (up to 58 links in 248 KiB UB with zero external workspace; `TILE=8` for `batch <= 512`).
