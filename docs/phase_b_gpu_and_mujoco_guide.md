# Phase B: 1:1 Unitree G1 GPU Control & MuJoCo Rollout Validation

This guide documents the two Phase B evaluation tracks prepared for **AscendMotion-Cert+** toward IROS 2027.

## Track B1: 1:1 Unitree G1 CUDA Reference (`RTX 4090 / RTX 5090`)

Runs the exact frozen collision-table suites (`benchmarks/ascend_motion/humanoid_g1/tasks/g1_29dof_tasks_32.json` and `g1_49dof_tasks_24.json`, SHA-256 verified against `docs/assets/humanoid_g1/humanoid_g1_summary.json`) using upstream `cuRoboV2-Fast` on CUDA with `CUDAGraph` replay, FP32 precision, and one solver shape per process.

```bash
# On an NVIDIA RTX 4090 / 5090 host with cuRobo installed:
export CUROBO_ROOT=/path/to/curobo
export CUDA_VISIBLE_DEVICES=0
bash benchmarks/ascend_motion/humanoid_g1/run_g1_cuda.sh out_g1_cuda
```

Outputs:
- `out_g1_cuda/g1_cuda_report.json`: merged per-suite timings, verified counts, durations, and graph guard counters.
- `out_g1_cuda/g1_npu_vs_cuda.md` and `g1_npu_vs_cuda.tex`: verified NPU-vs-CUDA comparison tables (fails closed if any task SHA-256 digest differs).

To also export CUDA trajectories for Track B2 physics validation, set `EXPORT_TRAJ_DIR=out_g1_cuda/trajs`.

## Track B2: MuJoCo / MuJoCo-Warp Physics Rollout Validation & Video

Validates planned trajectories (`<case_id>.npz` + `<case_id>.meta.json`) under closed-loop PD + `mj_inverse` feedforward dynamics with injected static OBB obstacles (`obs_` prefix) and optional attached rigid payloads (e.g., `3 kg` on `panda_hand`).

```bash
# Install CPU MuJoCo and video encoder if rendering:
pip install mujoco imageio imageio-ffmpeg

# Audit one trajectory bundle and render 1280x720 frames + MP4 for IROS 2027:
python3 benchmarks/ascend_motion/rollout/mujoco_rollout_validator.py \
  --mjcf /path/to/robot.xml \
  --bundle out_trajs/plan49_task00.meta.json \
  --backend mujoco \
  --render-dir out_video/frames \
  --video-out out_video/g1_49dof_demo.mp4 \
  --out out_video/audit.json
```

Audit pass criteria (fail-closed):
- All simulated states, reference states, and torques are finite.
- `unintended_contacts == 0` (obstacle `obs_` or non-payload collisions).
- `max_torque_ratio <= 1.0` and `max_joint_err_rad <= 0.05`.

For large-scale parallel physics replay on Ascend 950PR, see the companion `robotics_simulation_ascend/mujoco_warp` stack (complementary simulation engine; `--backend mjwarp` hook checks for `mujoco`, `warp`, and `mujoco_warp`).
