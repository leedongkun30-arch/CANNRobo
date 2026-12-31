# Unitree G1 Reference Table: Ascend 950PR x1 (1650 MHz) vs. Unmodified NVIDIA GB10

> Note: The GB10 CUDA column runs unmodified upstream cuRobo without periodic floating-base Euler wrapping (producing `15.6796 s` vs. `3.0896 s` mean motion on G1-49) and is included as an external reference only.

| Suite | Arm | Verified | Mean (ms) | p50 (ms) | p95 (ms) | Dur (s) | Ratio vs. CUDA (ref) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G1-29 | NPU Baseline | 18/32 | 555.054 | --- | --- | --- | --- |
| G1-29 | NPU Control (Triton 3.6) | 18/32 | 477.829 | --- | --- | --- | --- |
| G1-29 | **NPU AscendMotion-Cert+** | 18/32 | **247.912** | 138.335 | 642.801 | 1.2333 | 1.23× |
| G1-29 | CUDA (NVIDIA GB10) | 17/32 | 202.309 | 138.555 | 532.375 | 1.2389 | 1.00× |
| G1-49 | NPU Baseline | 21/24 | 1236.446 | --- | --- | --- | --- |
| G1-49 | NPU Control (Triton 3.6) | 19/24 | 1413.645 | --- | --- | --- | --- |
| G1-49 | **NPU AscendMotion-Cert+** | 21/24 | **531.849** | 109.155 | 2288.386 | 3.0896 | 0.74× |
| G1-49 | CUDA (NVIDIA GB10) | 20/24 | 716.591 | 145.813 | 2028.520 | 15.6796 | 1.00× |
