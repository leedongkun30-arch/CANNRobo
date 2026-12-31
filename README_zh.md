# CANNRobo

<p align="center">
  <strong>面向华为昇腾 NPU 的 cuRobo V2 零侵入式运动规划算子与全栈优化</strong>
</p>

<p align="center">
  <a href="https://leedongkun30-arch.github.io/CANNRobo/"><img src="https://img.shields.io/badge/Project_Page-GitHub_Pages-f59e0b?style=flat-square" alt="Project Page"></a>
  <a href="https://github.com/leedongkun30-arch/CANNRobo"><img src="https://img.shields.io/badge/GitHub-CANNRobo-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <a href="https://gitcode.com/leedongkun30-arch/CANNRobo"><img src="https://img.shields.io/badge/GitCode-Mirror-c71d23?style=flat-square" alt="GitCode"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2563eb?style=flat-square" alt="License"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/Docs-English_README-059669?style=flat-square" alt="English README"></a>
</p>

**CANNRobo** 将 [NVlabs/cuRobo V2](https://github.com/NVlabs/curobo) 运动规划能力原生引入**华为昇腾 NPU**（同时支持 **CPU** 与 **Apple Silicon / Metal**），**不 fork、不修改上游 cuRobo 一行源码**。调用 `cannrobo.install("ascend")` 后，运行时自动替换 CUDA 算子入口，统一调度原生 **CANN Ascend C（`bisheng`）** 内核（默认 **Ascend 950PR 硬件 SIMT**，可选跨代可移植 **Vector SIMD**）、**PyPTO-Pro** 融合算子与 **NPUGraph** 零退回回放。

> **项目主页**：[https://leedongkun30-arch.github.io/CANNRobo/](https://leedongkun30-arch.github.io/CANNRobo/) · **English README**：[README.md](README.md) · **CANN 社区样例**：[cann/cann-recipes-embodied-ai#293](https://gitcode.com/cann/cann-recipes-embodied-ai/merge_requests/293)

---

## 核心实测结果（Ascend 950PR，FP32，关闭 HF32，同设备同策略对照）

所有加速比均基于**同设备、同策略 Ascend 950PR 公平基线**，明确区分算子替换、NPUGraph 捕获恢复与算法质量权衡：

| 基准任务 / 维度 | 同设备公平基线 | CANNRobo 优化版 | 实测增益与归因 | 验证状态 |
|---|---|---|---|---|
| **纯 CANN 跨机器人零 Triton 泛化**（`CANNROBO_PYPTO=0`，物理屏蔽 `triton`；UR10e 6-DoF / Franka 7-DoF / Dual-UR10e 12-DoF） | `665.1–1,395.9 ms`（`torch_ref`，8 处 NPUGraph 退回，TimeOpt `157–183 ms`） | **`529.2–1,275.4 ms`**（**`42/42` 与 `38/38` 图，0 退回**） | **TimeOpt+InvDyn 35×–42×**（`157–183 → 4.29–5.05 ms`，端到端 **1.18×–1.26×**；隔离实测：算子替换 18–28% + 图捕获恢复 72–82%） | 3 机型位置误差 `0.0`，pytest 24/24 |
| **950PR 硬件 SIMT 对比公平分块 Vector SIMD**（TimeOpt、IRLS、13L Franka RNEA） | 公平分块 Vector SIMD（`vec8` @ `B≤512`；单波次 13L `vec128` @ `N=4096`） | **硬件 SIMT（`simt` 默认）** | TimeOpt **2.91×–4.05×**（`B=128` `3.29×`）、IRLS **1.84×–2.02×**、RNEA **1.41×–1.63×**（`N=4096` `1.43×`） | FP32 误差 `6.0e-8–1.5e-5` |
| **Franka Panda 无损规划（`Stock-LBFGS+`，5,180 查询 × 3）** | `20.471 ± 0.169 ms`（NPU Control）/ `11.110 ms`（Arm B Triton） | **`10.788 ± 0.057 ms`**（**`C_v2` Hybrid**，14 核 AC 实调，`p50=2.321 ms`）/ `11.341 ms`（`PureCANN27`） | **1.90×** 相对 Control（**反超 Triton B `−0.322 ms`**；`PureCANN27` `1.80×`；关闭 Stage 5 退化 `+83.6%`） | `5,152/5,180` 通过，**0** FP64 拒绝 |
| **Franka Panda Wave-15（`C_v2_wave15`，5,180 查询 × 3）** | `20.471 ± 0.169 ms`（NPU Control） | **`6.397 ± 0.068 ms`**（`p95=9.290 ms`）/ `6.788 ms`（`PureCANN27_w15`） | **3.20×** 规划加速（`PureCANN27` **3.02×**；`ci=15` 早停权衡轨迹时长） | **`5,153/5,180`** 通过，**0** FP64 拒绝 |
| **Franka Panda Wave 4 逐位一致包**（5,180 查询） | `4.895 ms`（`f1-ctrl`，NPUGraph） | **`4.240 ms`**（`K1–K14f`，`K4` 关闭） | **1.154×**（轨迹与路线逐位一致） | `5,084/5,180` 通过（`0` 翻转，`0.0` 差值） |
| **Unitree G1-29 全身规划**（32 任务，同芯片 3 轮） | `247.44 ± 0.69 ms`（同策略 NPU Control，3×） | **`175.29 ± 0.47 ms`**（Arm B）/ `186.16 ms`（`C_v2`）/ `208.36 ms`（`PureCANN27`） | **1.41×**（Arm B）/ **1.33×**（`C_v2`，30/32 同尝试任务距 Triton 仅 `0.17%`）/ **1.19×**（`PureCANN27`） | `18/32` 通过，**0** FP64 违规 |
| **Unitree G1-49 全身规划**（24 任务，同芯片 3 轮） | `528.39 ± 0.42 ms`（NPU Control，`21/24`）/ `236.11 ms`（Arm B Triton，`21/24`） | **`224.36 ± 1.52 ms`**（**`C_v2` Hybrid**，12 核 AC 实调含 SIMT `s23_opt40`，**`22/24`**）/ `263.51 ms`（`PureCANN27`，`22/24`） | **2.36×** 相对 Control（**反超 Triton B `−11.76 ms` 且多解通 1 任务**；关闭 Stage 3 `+39.9%–45.5%`、Stage 5 `+34.6%`） | **`22/24`** 通过（`C_v2` / `PureCANN27`），**0** FP64 违规 |

### Stage 1–5 留一消融、18/27 混合门控与跨机器人零 Triton（103 轮 NPUGraph 实测）

完整报告与脱敏 JSON 原始数据：[`docs/stage_ablation_950pr.md`](docs/stage_ablation_950pr.md) · [`stage_ablation_summary.json`](docs/assets/ablation_950pr/stage_ablation_summary.json) · [`overnight_v2_summary.json`](docs/assets/ablation_950pr/overnight_v2_summary.json)。

| 关闭阶段（基于 Hybrid Arm C 留一关闭） | Franka Panda（5,180 查询 × 3） | 相对 C 变化 | Unitree G1-49（24 任务 × 3） | 相对 C 变化 |
|---|---:|---:|---:|---:|
| **Arm C（Hybrid 全开基线）** | **`11.440 ± 0.033 ms`** | `0.0%` | **`238.322 ± 1.777 ms`**（`22/24`） | `0.0%` |
| **D（关 Stage 1）** C++ Direct-Path / Host Accel | `12.815 ± 0.033 ms` | **`+1.375 ms (+12.0%)`** | `237.772 ± 1.342 ms` | `−0.550 ms (−0.2%)` |
| **E（关 Stage 2）** Fused SeedIK / K12 / Pose T4 | `13.110 ± 0.055 ms` | **`+1.670 ms (+14.6%)`** | `239.516 ± 0.323 ms` | `+1.194 ms (+0.5%)` |
| **F（关 Stage 3）** Prefix-Slice PRM / Octree / K9·K14a | `11.642 ± 0.046 ms` | `+0.202 ms (+1.8%)` | **`333.343 ± 0.816 ms`**（含 H4/S23 `346.71`） | **`+95.02 ms (+39.9% / +45.5%)`** |
| **G（关 Stage 4）** CHOMP / Dyn L-BFGS / Wrench / Hoist | `11.691 ± 0.028 ms` | `+0.251 ms (+2.2%)` | `248.060 ± 0.598 ms` | **`+9.738 ms (+4.1%)`** |
| **H（关 Stage 5）** TimeOpt ac56 / 4-Lane / RNEA / K7–K13 | **`21.009 ± 0.021 ms`** | **`+9.569 ms (+83.6%)`** | **`320.797 ± 1.116 ms`** | **`+82.48 ms (+34.6%)`** |

- **Stage 4 三向对比（旧标量 AC `9dd3d85` → 新向量化 AC `c43e0c2` vs. Triton 3.6.0）**：Franka CHOMP（`K4=1`）恢复 **`−2.550 ms (−17.9%)`**（`14.273 → 11.723 ms`，与 Triton `11.620 ms` 差距仅 `0.9%`）；Unitree G1-49 Dynamic L-BFGS 恢复 **`−5.205 ms`**（`243.527 → 238.322 ms`）且通过率由 `21/24` 提升至 **`22/24`**（同尝试 23 任务均耗 `225.05 vs. 225.67 ms`）。
- **18/27 混合 Ascend C 门控**：27 个纯 CANN 热路径算子在 NPUGraph 下单核对标 Triton 3.6.0，**18 个胜出算子（21 组实测，含新升级的 4-warp SIMT `g1_s23_opt40_ac` `1.13–1.19×`，整体 `1.05×–7.33×`，0 退化）**默认开启（`k14a_octree_prune` `7.33×`、`k7_chol_F16` `3.24×`、`g1_pose_h1_fused1d` `2.65×`、`lbfgs_fused1_dyn` `1.81–2.05×`、`k11_required_dt` `1.82×`），其余 9 个通过 `should_use_native_cann_fallback_only()` 在无 Triton 容器中自动接管（`PureCANN27`）。

<p align="center">
  <img src="docs/assets/humanoid_g1/demo_g1_comparison.gif" alt="Unitree G1 全身运动规划昇腾 950PR 实测演示" width="760">
</p>

> **跨硬件参考说明**：早期草稿曾将 `G1-Full`（`231.6 ms`，`3,399` 次图回放，`3.09 s` 轨迹）与未修改上游 cuRobo 在 NVIDIA GB10 上的单次运行（`716.6 ms`，`16,519` 次图回放，`15.68 s` 轨迹，且计时窗口内存在 1 次图捕获泄露）直接求比。由于该 GB10 运行未包含浮动基座周期欧拉角折叠与 4→16 重试（实际图回放工作量多出 3.11×），本文档已撤回跨硬件倍速宣称，仅报告**同策略 Ascend 950PR 加速比**（`1.419×` / `2.292×`）。

---

## 执行单元架构对比（硬件 SIMT 默认 vs. 公平分块 Vector SIMD vs. Cube Core）

在单张 Ascend 950PR（CANN 9.2.0、PyTorch/`torch_npu` 2.10.0、FP32、关闭 HF32、NPUGraph 零退回）上进行同题实测，并将带状 Cholesky 的 `vec` 修正为 `TILE=8`（`batch <= 512`，避免 `B=128` 仅用 4/56 核）、13 连杆 Franka RNEA 对比单波次 `vec128`（`0.0` 误差），详见 [`docs/execution_unit_ablation.md`](docs/execution_unit_ablation.md)：

| 工作负载 | 形状 | 硬件 SIMT（默认） | 公平分块 Vector（`B3`） | 原初 Vector（`B2`） | Cube Core（FP32） | SIMT 相对公平 Vector |
|---|---|---:|---:|---:|---:|---:|
| TimeOpt `factor` | `B=7 / 32 / 64`, `32×4` | **`16.8 / 17.7 / 19.0 µs`** | `67.0 / 71.6 / 71.9 µs`（`T8`） | `67.4 / 71.5 / 71.8 µs` | `2,153 µs` | **3.79×–4.05×** |
| TimeOpt `factor` | `B=128 / 512`, `32×4` | **`22.1 / 48.9 µs`** | **`72.7 / 142.4 µs`**（`T8`） | `176.2 / 176.3 µs`（`T32`） | `2,499 µs` | **3.29× / 2.91×** |
| IRLS B 样条初值拟合 | `14×12 / 96×28 / 224×16` | **`15.1 / 43.4 / 20.0 µs`** | **`27.9 / 87.7 / 37.8 µs`**（`T8`） | `28.0 / 198.0 / 91.8 µs`（`T32`） | — | **1.84×–2.02×** |
| Franka 13L/7D RNEA（纯内核） | `N=32 / 256 / 1024` | **`27.9 / 28.6 / 32.5 µs`** | **`45.4 / 45.4 / 45.9 µs`**（`vec64`） | `49.3 / 49.4 / 50.3 µs`（`vec32`） | `1,713–3,089 µs` | **1.41×–1.63×** |
| Franka 13L/7D RNEA（纯内核） | `N=4096`（单波次） | **`33.7 µs`**（32 块） | **`48.4 µs`**（`vec128`，32 块） | `143.3 µs`（`vec32`，3 波次） | `3,089 µs` | **1.43×** |
| 原生 6×6 空间惯量微基准 | `N=32..4096`, `(N,6)@(6,6)` | `13.2–13.6 µs` | `13.5–14.0 µs` | `13.5–14.0 µs` | `13.4–13.9 µs`（`Mmad`） | 受 `~13.5 µs` 发射底噪主导 |

- 通过 `CANNROBO_ASCEND_AC_BACKEND=auto|simt|vec` 切换执行后端：`auto` 在 Ascend 950PR（`dav-3510`）上默认走最快的硬件 `simt`，在其他架构或 RNEA 启用外力/反向缓存时自动回退到片上 UB 自包含的 `vec`。

---

## 快速开始（纯 CANN Ascend 950PR，无需 PyPTO / Triton）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
export CANNROBO_PYPTO=0
export CANNROBO_ASCEND_AC=1
export CANNROBO_ASCEND_AC_BACKEND=auto

git clone https://gitcode.com/leedongkun30-arch/CANNRobo.git
# 或 GitHub: git clone https://github.com/leedongkun30-arch/CANNRobo.git
git clone https://github.com/NVlabs/curobo.git curobo-upstream
git -C curobo-upstream checkout --detach 8991ec140f1f03cca2725118575c857aa3aef70e

python3 -m pip install -e ./curobo-upstream -e ./CANNRobo pytest

cd CANNRobo
PYTHONPATH=src:. pytest -q -rs tests/test_ascend_ac_dynamics.py tests/test_ascend_ac_banded_cholesky.py
PYTHONPATH=src:../curobo-upstream python3 tools/bench.py \
  --device npu --cuda-graph 1 --repeat 7 \
  --workloads plan_pose_timeopt plan_pose_timeopt_invdyn
```

---

## 代码目录与文档索引

- **核心 Ascend C 内核（SIMT 默认 + Vector SIMD）**：[`src/cannrobo/ascend_ac/`](src/cannrobo/ascend_ac/)
- **Franka 17 核 + Unitree G1 10 核纯 CANN 热路径**：[`src/ascend_motion/native_cann/`](src/ascend_motion/native_cann/)
- **Wave 4 L-BFGS / Phase 9 Cert+ / G1 OPT 39·40 运行时**：[`src/ascend_motion/`](src/ascend_motion/)
- **PyPTO-Pro 算子、PyTorch/Metal 后端与 NPUGraph**：[`src/cannrobo/`](src/cannrobo/)
- **技术文档**：[Stage 1–5 消融报告](docs/stage_ablation_950pr.md) · [架构说明](docs/architecture.md) · [算子清单](docs/kernel-inventory.md) · [执行单元实测对比](docs/execution_unit_ablation.md) · [Wave 4 逐位一致优化](docs/lbfgs_bitexact_kernel_opt.md) · [Phase 9 Cert+](docs/phase9_950pr_optimization.md) · [Unitree G1 优化](docs/humanoid_g1_950pr_optimization.md)

## 许可证与声明

本仓库遵循 **Apache License 2.0**（见 [`LICENSE`](LICENSE)）。源自 [NVlabs/cuRobo](https://github.com/NVlabs/curobo) 的适配部分保留原始版权声明：`Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.`。上游 cuRobo、机器人资产及第三方测试集按各自许可证使用。
