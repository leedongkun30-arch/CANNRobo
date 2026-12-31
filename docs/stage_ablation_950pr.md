# Stage 1–5 Leave-One-Out Ablation, 18/27 Hybrid SIMT Gate & Cross-Robot Zero-Triton (Ascend 950PR)

Controlled end-to-end, stage-by-stage ablation, pure-CANN (`PureCANN27`), and cross-robot zero-Triton measurements on a single **Huawei Ascend 950PR** (`28 AI Cores / 56 AIV`, `1,650 MHz`, `CANN 9.2.0`, `PyTorch 2.10.0`, `torch_npu 2.10.0`, `Triton-Ascend 3.6.0`, **FP32**, **`HF32=False`**, **`torch.npu.NPUGraph`**). Across all 103 audited E2E runs (`66` LOO/3-way + `37` Hybrid v2 / PureCANN27 / G1-29 / cross-robot zero-Triton): **0 eager fallbacks**, **0 timed NPUGraph captures**, and **0 independent FP64 validation violations**.

Machine-readable receipts:
- Stage 1–5 LOO & Stage 4 3-way: [`assets/ablation_950pr/stage_ablation_summary.json`](assets/ablation_950pr/stage_ablation_summary.json)
- Hybrid v2 (`C_v2`), `PureCANN27`, G1-29 & cross-robot zero-Triton: [`assets/ablation_950pr/overnight_v2_summary.json`](assets/ablation_950pr/overnight_v2_summary.json)

---

## 1. End-to-End Matrix: Franka Panda (5,180 Queries × 3 Repeats)

Workloads: `799` MotionBenchMaker + `1,791` MpiNets problems × `{0 kg, 3 kg}` payloads (`5,180` queries per repeat).

| Arm | Configuration | Mean ± SD (ms) | p50 (ms) | p95 (ms) | Speedup vs. A | Certified | Ext. Rej |
|---|---|---:|---:|---:|---:|---:|---:|
| **A** | NPU Control (matched stock policy) | `20.471 ± 0.169` | `6.716` | `42.102` | `1.00×` | `5,146 / 5,180` | `0` |
| **B** | Triton-Centered (`Stock-LBFGS+`, `ci=25`) | `11.110 ± 0.113` | `2.396` | `29.043` | `1.84×` | `5,153 / 5,180` | `0` |
| **C_v2** | **Hybrid Ascend C (`14 AC live`, `Stock-LBFGS+`)** | **`10.788 ± 0.057`** | **`2.321`** | **`28.725`** | **`1.90×`** | `5,152 / 5,180` | **`0`** |
| **C_v2_wave15** | **Hybrid Ascend C + Wave-15 (`ci=15`)** | **`6.397 ± 0.068`** | `2.357` | **`9.290`** | **`3.20×`** | **`5,153 / 5,180`** | **`0`** |
| **PureCANN27** | All 27 Ascend C forced ON (`21 AC live`, `Stock-LBFGS+`) | `11.341 ± 0.026` | `2.343` | `30.185` | `1.80×` | `5,152 / 5,180` | `1` |
| **PureCANN27_w15** | All 27 Ascend C forced ON + Wave-15 (`ci=15`) | `6.788 ± 0.055` | `2.330` | `9.626` | `3.02×` | **`5,153 / 5,180`** | **`0`** |
| **D** | Arm C (v1) − Stage 1 (C++ Direct-Path / Host Accel) | `12.815 ± 0.033` | `3.692` | `31.528` | `1.60×` (`+12.0%` vs. C) | `5,153 / 5,180` | `0` |
| **E** | Arm C (v1) − Stage 2 (Fused SeedIK / K12) | `13.110 ± 0.055` | `3.418` | `31.256` | `1.56×` (`+14.6%` vs. C) | `5,152 / 5,180` | `0` |
| **F** | Arm C (v1) − Stage 3 (Cube-PRM / Retry-Octree / K9·K14a) | `11.642 ± 0.046` | `2.579` | `30.964` | `1.76×` (`+1.8%` vs. C) | `5,153 / 5,180` | `0` |
| **G** | Arm C (v1) − Stage 4 (CHOMP / Stage 4 KOPT·AC) | `11.691 ± 0.028` | `2.406` | `29.396` | `1.75×` (`+2.2%` vs. C) | `5,153 / 5,180` | `0` |
| **H** | Arm C (v1) − Stage 5 (TimeOpt ac56 / 4-Lane / 255/8 / K7–K13) | **`21.009 ± 0.021`** | **`9.493`** | **`46.989`** | `0.97×` (**`+83.6%`** vs. C) | `5,155 / 5,180` | `0` |

- **Why `C_v2` now beats Triton B (`10.788` vs. `11.110 ms`, `−2.9%`, `0` external rejections):** Gating small-sphere cuboid check `k14f` (`compute_grad=False, ks=1, S=61`) to fallback-only recovered `−0.46 ms` on 3 kg Franka queries while keeping G1 `KS=8` active, and scoping `g1_fk_forward_soa_ac` to `n_links >= 17` by default removed the 1-case offline verifier rejection on 11-link Franka while preserving the `1.33×` FK win on 42-link G1.
- **Isolated Stage 1 world loading (`2,590` worlds × 3, outside E2E timer):** stock `planner.update_world(scene)` takes `1.132 ms/world` (`2.93 s`) vs. `1.219 ms/world` (`3.16 s`) with host-accel alone. The E2E Stage 1 gain (`−1.375 ms`, `−36.0%` p50) comes from C++ direct-path dispatch.

---

## 2. End-to-End Matrix: Unitree G1-49 (24 Tasks × 3) & Unitree G1-29 (32 Tasks × 3)

| Suite | Arm | Mean ± SD (ms) | p50 (ms) | p95 (ms) | Speedup vs. A | Verified | Replays |
|---|---|---:|---:|---:|---:|---:|---:|
| **G1-49 (24)** | **A** NPU Control (same-die) | `528.390 ± 0.421` | `109.52` | `2,256.05` | `1.00×` | `21 / 24` | `5,317` |
| **G1-49 (24)** | **B** Triton-Centered | `236.112 ± 0.658` | `55.55` | `923.95` | `2.24×` | `21 / 24` | `3,399` |
| **G1-49 (24)** | **C_v2** **Hybrid Ascend C (`12 AC live`, SIMT `s23_opt40`)** | **`224.357 ± 1.516`** | **`56.00`** | **`868.91`** | **`2.36×`** | **`22 / 24 (+1)`** | `3,487` |
| **G1-49 (24)** | **PureCANN27** (All 27 AC forced ON, `18 AC live`) | `263.513 ± 0.764` | `65.90` | `1,140.58` | `2.01×` | **`22 / 24 (+1)`** | `3,272` |
| **G1-49 (24)** | **D** Arm C (v1) − Stage 1 (Direct / Eager Cuboid) | `237.772 ± 1.342` | `57.63` | `956.94` | `2.22×` (`−0.2%`) | `22 / 24` | `3,487` |
| **G1-49 (24)** | **E** Arm C (v1) − Stage 2 (LM-KB2 / Pose T4 / IK C++) | `239.516 ± 0.323` | `58.56` | `965.02` | `2.21×` (`+0.5%`) | `22 / 24` | `3,487` |
| **G1-49 (24)** | **F** Arm C (v1) − Stage 3 (Prefix-Slice PRM / OPT34·38·39) | **`333.343 ± 0.816`** | `61.01` | `1,523.15` | `1.59×` (**`+39.9%`**) | `22 / 24` | `5,442` |
| **G1-49 (24)** | **F_noh4** Arm C (v1) − Stage 3 + shared H4/S23 | **`346.711 ± 1.704`** | `61.62` | `1,602.07` | `1.52×` (**`+45.5%`**) | `22 / 24` | `5,442` |
| **G1-49 (24)** | **G** Arm C (v1) − Stage 4 (Dyn L-BFGS / Wrench / Hoist) | `248.060 ± 0.598` | `60.72` | `997.10` | `2.13×` (`+4.1%`) | `22 / 24` | `3,474` |
| **G1-49 (24)** | **H** Arm C (v1) − Stage 5 (RNEA AC / TimeOpt / K7–K13) | **`320.797 ± 1.116`** | **`91.51`** | `1,133.09` | `1.65×` (**`+34.6%`**) | `22 / 24` | `3,487` |
| **G1-29 (32)** | **A** NPU Control (same-die) | `247.437 ± 0.685` | `138.96` | `641.70` | `1.00×` | `18 / 32` | `2,332` |
| **G1-29 (32)** | **B** Triton-Centered | **`175.286 ± 0.473`** | `98.54` | `444.83` | **`1.41×`** | `18 / 32` | `2,148` |
| **G1-29 (32)** | **C_v2** Hybrid Ascend C (`12 AC live`) | `186.155 ± 1.465` | `120.65` | `443.68` | `1.33×` | `18 / 32` | `2,211` |
| **G1-29 (32)** | **PureCANN27** (All 27 AC forced ON, `18 AC live`) | `208.363 ± 0.155` | `124.44` | `507.57` | `1.19×` | `18 / 32` | `2,195` |

- **G1-49 SIMT breakthrough:** Rewriting `g1_s23_opt40_ac` as a 4-warp (`128`-thread) templated 950PR Hardware SIMT kernel (`WarpShflSync` 16×16 evaluation + `WarpShflXorSync` tie-break) accelerated it **`8.56×`** (`91.53 → 10.69 µs`, `1.13×` over Triton `12.08 µs`, 21/21 wins; `cb0` `94.41 → 13.25 µs`, `1.19×` over Triton). Promoting it to default-active dropped G1-49 Hybrid latency from `238.32 ms` to **`224.36 ms`** — beating Triton B (`236.11 ms`) by **`−11.76 ms` (`−5.0%`)** while solving **+1 additional verified task (`22/24`)**.
- **G1-29 matched-attempt parity:** Across the `30/32` identical-attempt tasks, Hybrid `C_v2` matches Triton B within `0.17%` (`181.692` vs. `181.375 ms`) and leads by `6–11 ms` on the heaviest 5-attempt tasks (`#9, #12, #13, #20, #28`); the `+10.87 ms` raw mean gap comes from 2 boundary tasks (`#4: 1→2` attempts, `#24: 3→5` attempts) shifted by `1e-7` FP32 rounding in `g1_fk_forward_soa_ac`.

---

## 3. Cross-Robot True Zero-Triton Generalization (`triton` Blocked, `CANNROBO_PYPTO=0`)

Executed via unmodified upstream `NVlabs/cuRobo V2` + `cannrobo.install("ascend")` with `sys.modules["triton"] = None`, `CANNROBO_PYPTO=0`, FP32, `HF32=False`, and `repeat=5` (zero robot-specific tuning):

| Robot (DoF) | Mode | NPUGraph Captured | Fallbacks | `plan_pose_timeopt` E2E (ms) | `+invdyn` E2E (ms) | TimeOpt+InvDyn (ms) | TimeOpt Gain | Pos Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **UR10e** (6-DoF) | `ac0_torch` | `34 / 42` | `8` | `655.83` | `665.11` | `178.20` | `1.0×` | `0.0` |
| **UR10e** (6-DoF) | `ac1_vec` | **`42 / 42`** | **`0`** | `531.13` | `533.70` | `5.08` | `35.1×` | `0.0` |
| **UR10e** (6-DoF) | **`ac1_simt`** | **`42 / 42`** | **`0`** | **`528.31`** | **`529.24`** | **`4.66`** | **`38.2×`** | `0.0` |
| **Franka** (7-DoF) | `ac0_torch` | `34 / 42` | `8` | `665.46` | `676.45` | `157.18` | `1.0×` | `0.0` |
| **Franka** (7-DoF) | `ac1_vec` | **`42 / 42`** | **`0`** | `574.65` | `575.18` | `4.56` | `34.5×` | `0.0` |
| **Franka** (7-DoF) | **`ac1_simt`** | **`42 / 42`** | **`0`** | `577.65` | **`575.15`** | **`4.47`** | **`35.2×`** | `0.0` |
| **Dual-UR10e** (12-DoF) | `ac0_torch` | `30 / 38` | `8` | `1,396.01` (`min 748.2`) | `1,395.92` (`min 757.4`) | `182.77` | `1.0×` | `0.0` |
| **Dual-UR10e** (12-DoF) | `ac1_vec` | **`38 / 38`** | **`0`** | `1,332.90` (`min 630.2`) | `1,301.74` (`min 628.6`) | **`4.68`** | **`39.0×`** | `0.0` |
| **Dual-UR10e** (12-DoF) | **`ac1_simt`** | **`38 / 38`** | **`0`** | **`1,285.03`** (`min 623.8`) | **`1,275.39`** (`min 624.0`) | `5.05` (`4.29` no-invdyn) | **`36.2×` (`41.7×`)** | `0.0` |

---

## 4. Stage 4 3-Way Comparison & 18/27 Hybrid Gate

| Workload | Old Scalar AC (`9dd3d85`) | Vector AC (`c43e0c2`) | Triton 3.6.0 | Recovery |
|---|---:|---:|---:|---:|
| **Franka CHOMP** (`KOPT_ENABLE_K4=1`, 5,180 q × 3) | `14.273 ± 0.077 ms` | **`11.723 ± 0.037 ms`** | `11.620 ± 0.017 ms` | **`−2.550 ms (−17.9%)`** |
| **Unitree G1-49 Dyn L-BFGS** (24 tasks × 3) | `243.527 ± 2.165 ms` (`21/24`) | **`238.322 ± 1.777 ms`** (`22/24`) | `237.340 ± 1.044 ms` (`22/24`) | **`−5.205 ms`** (+1 solved) |

Of the 27 native Ascend C hot-path kernels in `src/ascend_motion/native_cann/`, **18 kernels** (21 measured cases, now including 4-warp SIMT `g1_s23_opt40_ac` `1.13–1.19×`) beat Triton 3.6.0 under identical FP32 NPUGraph replay (`1.05×–7.33×`, `0` regressions) and are enabled by default. The remaining **9 kernels** (where SIMT upgrades still improved standalone speed by `1.96×–14.9×`: `g1_h4_precompute_rad` `18.62 → 1.25 µs`, `g1_link_wrench` `28.93 → 10.74 µs`, `k8_self_min_dist_soa` `31.34 → 15.34 µs`, `g1_h4_pack_bmask` `74.75 → 38.13 µs`) stay fallback-gated behind `should_use_native_cann_fallback_only()` so Triton-equipped systems remain on the faster path while pure-CANN deployments retain full zero-Triton coverage.
