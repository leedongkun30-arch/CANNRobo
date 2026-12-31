# AscendMotion on Unitree G1

**Optimized reduced mean planning latency by 55.3% on 29-DoF and 57.0% on 49-DoF.** Both arms verified 39 of 56 plans. Every verified plan passed the recorded checks for scene collision, self-collision, joint limits and nonfinite values. The separate Baseline batch inverse kinematics (IK) suite recorded one self-collision, so the full Baseline failed validation.

## Planning latency

The benchmark ran one query at a time on **Ascend 950PR x1 (1650 MHz)** using NPUGraph replay and FP32 arithmetic with HF32 disabled. Each latency distribution covers all calls, including unsuccessful attempts. Timing spans the synchronized planner call and excludes target forward kinematics, validation and profiling. Speedup divides the Baseline mean by the Optimized mean.

| G1 | Arm | Verified | Mean (ms) | Median (ms) | p95 (ms) | Mean speedup |
|---|---|---:|---:|---:|---:|---:|
| 29-DoF | Baseline | 18/32 | 555.054 | 327.080 | 1582.230 | 1.00× |
| 29-DoF | Optimized | 18/32 | 247.912 | 138.335 | 642.801 | **2.24×** |
| 49-DoF | Baseline | 21/24 | 1236.446 | 322.466 | 3536.464 | 1.00× |
| 49-DoF | Optimized | 21/24 | 531.849 | 109.155 | 2288.386 | **2.32×** |

![Planning latency by configuration and percentile](assets/humanoid_g1/01_g1_speedup_summary.png)

### What changed

The 29-DoF configuration locks six base coordinates and targets both wrists and ankles with 400 collision spheres. The 49-DoF configuration includes six moving base coordinates and targets both index fingers and ankles with 674 spheres. The arms used identical frozen inputs within each configuration. The task files matched the recorded SHA-256 digests in both timing and profiling runs. All 32 and 24 ordered planning pairs were unique within their suites.

Optimized uses native trajectory optimization, a four-seed primary search and a wider 16-seed retry. The specialized self-collision kernel ran only on 29-DoF. For the floating base, the planner can choose a closer equivalent rotation within joint limits. On 49-DoF, first-attempt successes rose from 7 to 14. On 29-DoF, both arms reached the five-attempt limit on 14 queries. These measurements cover the combined changes.

The frozen Baseline used Triton 3.2.0 and Optimized used 3.6.0. Some calls ran on different physical devices of the same model. A stock control on the same device and Triton version as Optimized measured 477.829 ms on 29-DoF (18/32 verified) and 1413.645 ms on 49-DoF (19/24). Against that control, Optimized achieved **1.93×** and **2.66×** respectively.

## Motion quality and validation

The same 18 tasks succeeded in both 29-DoF runs. On 49-DoF, Optimized gained task 22 and lost task 2 using zero-based indices. The table compares the intersection of verified plans so that both arms measure the same motions by task. No common plan took longer under Optimized. Durations come from the trajectories and do not measure physical robot execution.

| G1 | Common plans | Baseline mean duration (s) | Optimized mean duration (s) | Longer plans |
|---|---:|---:|---:|---:|
| 29-DoF | 18 | 1.2470 | 1.2333 | 0 |
| 49-DoF | 20 | 15.4245 | 3.1049 | 0 |

Across each arm’s own 21 verified 49-DoF plans, mean duration changed from 15.6477 to 3.0896 seconds. The recorded validator checked 14,099 interpolated states for Baseline and 3,545 for Optimized across the two planning suites. The largest reported Optimized FP32 parity error was 0.000091553 in the 49-DoF torque check, below the 0.0001 threshold.

| 29-DoF IK | Calls | Baseline verified | Optimized verified | Baseline mean (ms/call) | Optimized mean (ms/call) |
|---|---:|---:|---:|---:|---:|
| Single | 16 | 13/16 | 13/16 | 26.767 | 21.210 |
| Batch of 16 | 5 | 73/80 | 74/80 | 168.225 | 121.270 |

Baseline selected 74 batch IK solutions. The validator found a self-collision in the first call at lane 5 (zero-based), reducing verified successes to 73. The stock control recorded the same violation count. Optimized passed all recorded validation checks. Timed graph counters showed zero captures and zero fallbacks across planning, IK and the paired profiles. Warmup included graph capture. Source inspection found no task-ID decisions in the G1 solver. Separate legacy Franka diagnostics select specific cases.

## X-Ray profiles

B and O denote Baseline and Optimized. Each row compares one matched query per arm. Device time is the union of kernel intervals. The residual gap includes host work, idle time and profiler overhead. Direct runs are separate diagnostics. The two routes cannot be added to reconstruct the planning mean.

| G1 | Route | Task | Device (ms), B → O | Gap (ms), B → O | Wall (ms), B → O | Wall speedup |
|---|---|---:|---:|---:|---:|---:|
| 29-DoF | L-BFGS | 0 | 100.89 → 74.90 | 10.63 → 9.68 | 111.52 → 84.58 | 1.32× |
| 29-DoF | Direct | 0 | 40.84 → 44.49 | 4.68 → 2.85 | 45.51 → 47.34 | 0.96× |
| 49-DoF | L-BFGS | 13 | 322.26 → 104.54 | 18.17 → 15.05 | 340.44 → 119.59 | 2.85× |
| 49-DoF | Direct | 10 | 60.67 → 63.00 | 13.67 → 7.00 | 74.34 → 70.00 | 1.06× |

![Paired wall time split into device activity and residual gap](assets/humanoid_g1/02_g1_xray_breakdown.png)

Device time accounted for 217.73 ms of the 220.85 ms saved on the 49-DoF L-BFGS call. Direct device time rose on both configurations. A smaller gap offset that increase only on 49-DoF.

## Comparison with Franka Panda

The earlier Franka Panda benchmark covered 5,180 case–payload pairs at 0 and 3 kg on the same hardware model. Baseline verified 5,145 and Phase 9 verified 5,153. Mean latency fell from 16.840 to 8.114 ms (2.08×). All three workload comparisons exceed 2× against their respective frozen baselines. The task distributions, success rates and software changes differ, so these ratios cannot isolate the effect of joint count.

![Within-workload planning speedups on Franka and both G1 configurations](assets/humanoid_g1/03_franka_vs_g1_generalization.png)

The comparison uses the archived Phase 9 all-query results and the two G1 timing reports. The accompanying [summary](assets/humanoid_g1/humanoid_g1_summary.json) includes the inputs’ digests, per-arm metrics and paired profile values. Verification recomputed statistics from the saved calls and checked the recorded validation results. No physical robot tests were performed for this analysis.

## Matched-Policy Progression (NPU Control → Full Optimization)

Building on the Optimized baseline above (`250.160 ms` G1-29 / `527.356 ms` G1-49 single-run NPU Control; `249.33 ± 0.93 ms` / `530.76 ± 2.93 ms` across 3× locked repeats), bit-exact kernel fusion and prefix-sliced PRM optimizations further reduced locked `1,650 MHz` planning latency across 3× matched repeats with `0` timed captures, `0` fallbacks, `0` FP64 violations, `0/56` trajectory/attempt/duration flips (`max_dur_diff = 0.00e+00`), and strict 49-DoF torque parity PASS. Unmodified upstream NVIDIA GB10 CUDA (`202.309 ms` G1-29 / `716.591 ms` G1-49, `16,519` replays, `15.6796 s` motion without periodic Euler wrapping) is listed as an external reference only and excluded from speedup ratios:

| G1 | Configuration | Verified | Mean (ms) | p50 (ms) | p95 (ms) | Mean Dur (s) | Replays | vs. NPU Ctrl |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 29-DoF (`n=32`) | NPU Control (3× locked) | `18/32` | `249.33 ± 0.93` | — | — | `1.2333` | `2,332` | `1.000×` |
| 29-DoF (`n=32`) | Upstream GB10 CUDA (ref, unwrapped) | `17/32` | `202.309` | `138.555` | `532.375` | `1.2389` | — | — |
| 29-DoF (`n=32`) | Bitwise-Exact L-BFGS Pack (3×) | `18/32` | `200.886 ± 0.774` | `106.715` | — | `1.2333` | `2,332` | `1.241×` |
| 29-DoF (`n=32`) | + Kernel Pack (3×) | `18/32` | `177.078 ± 0.594` | `97.411` | `457.482` | `1.2333` | `2,150` | `1.408×` |
| 29-DoF (`n=32`) | **CANNRobo Full (3×)** | **`18/32`** | **`175.681 ± 0.810`** | **`97.292`** | **`445.017`** | **`1.2333`** | **`2,148`** | **`1.419×`** |
| 49-DoF (`n=24`) | NPU Control (3× locked) | `21/24` | `530.76 ± 2.93` | — | — | `3.0896` | `5,317` | `1.000×` |
| 49-DoF (`n=24`) | Upstream GB10 CUDA (ref, unwrapped) | `20/24` | `716.591` | `145.813` | `2,028.520` | `15.6796` | `16,519` | — |
| 49-DoF (`n=24`) | Bitwise-Exact L-BFGS Pack (3×) | `21/24` | `375.077 ± 1.204` | `67.493` | — | `3.0896` | `5,317` | `1.415×` |
| 49-DoF (`n=24`) | + Kernel Pack (3×) | `21/24` | `246.402 ± 2.538` | `54.999` | `1,007.398` | `3.0896` | `3,398` | `2.154×` |
| 49-DoF (`n=24`) | **CANNRobo Full (3×)** | **`21/24`** | **`231.582 ± 0.728`** | **`54.870`** | **`901.905`** | **`3.0896`** | **`3,399`** | **`2.292×`** |

![Unitree G1 latency progression waterfall](assets/humanoid_g1/perf_waterfall_g1.png)

![MuJoCo 4.2.0 3D real-time planning-to-execution race](assets/humanoid_g1/demo_g1_comparison.gif)
