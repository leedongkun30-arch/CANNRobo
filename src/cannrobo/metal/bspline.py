# SPDX-License-Identifier: Apache-2.0
"""B 样条插值的 Metal 自定义 kernel（仅 mps 分派）。

四个 kernel 都是上游 ``kernels/trajectory/bspline/*.cuh`` 的直译，阶数（3/4/5）与形状经常量
buffer 传入，不为每个阶数单独编译：

- ``bspline_forward``（``interpolate_bspline_kernel``）：每线程一个 ``(batch, 时间步, dof)``，
  写位置/速度/加速度/加加速度，``h == 0 && d == 0`` 的线程顺带写 ``out_dt[b]``。
- ``bspline_single_dt``（``interpolate_bspline_single_dt_kernel``）：同一个求值函数，
  ``padded_horizon = min(interpolation_horizon[b], max_out_tsteps - 1) + 1`` 逐条轨迹不同，
  dt 取 ``interpolation_dt[0]``，全部 ``max_out_tsteps`` 个时间步都写（多出的停在终点）。
- ``bspline_time_scaled_dt``（``bspline_time_scaled_dt_kernel``）：每线程一个 ``(batch, 时间步)``，
  dof 维在线程内串行取最大缩放（上游是 warp 内 shuffle 取 max，max 与顺序无关）。
- ``bspline_backward``（``bspline_backward_kernel``）：每线程一个 ``(batch, 控制点, dof)``，段内
  ``interpolation_steps`` 个插值点在线程内串行相加（上游是 warp 内 shuffle 树求和，
  与 torch 版的 ``sum`` 一样只在梯度容差内等价）。

数值约定：fp32，``#pragma METAL fp math_mode(safe)`` 关掉 fast-math 的重结合与隐式收缩，nvcc 会
收缩成 fma 的累加链（基函数矩阵乘、节点 × 基函数点积、固定节点的多项式、反向的倒序点积）在
MSL 里显式写 ``fma``。torch 版要用 Dekker 两积模拟的那条链，在这里就是一条硬件指令。

Python 包装把结果直接写进调用方的输出缓冲；输入不满足 fp32 / int32 / uint8 连续时才做转换
（正常调用路径上零 aten 派发）。启动次数记在 :data:`LAUNCH_COUNTS`；环境变量
``CANNROBO_METAL_BSPLINE=0`` 可关闭分派（回到 torch 实现做 A/B）。编译或启动失败直接抛异常，
不静默回退。
"""

from __future__ import annotations

import os

import torch

from cannrobo.metal import is_available, load_library

#: 每个 kernel 的启动次数，只用于观测（测试与基准确认确实走了 Metal）。
LAUNCH_COUNTS: dict[str, int] = {"forward": 0, "backward": 0, "single_dt": 0, "time_scaled_dt": 0}

#: kernel 支持的阶数（与上游模板实例化一致）。
SUPPORTED_DEGREES = (3, 4, 5)


def is_enabled() -> bool:
    """Metal B 样条 kernel 是否可用且未被 ``CANNROBO_METAL_BSPLINE=0`` 关闭。"""
    return os.getenv("CANNROBO_METAL_BSPLINE", "1") != "0" and is_available()


def should_dispatch(tensor: torch.Tensor) -> bool:
    """``tensor`` 在 mps 上且 Metal B 样条 kernel 可用时返回 True。"""
    return tensor.device.type == "mps" and is_enabled()


MSL_SOURCE = r"""
#pragma METAL fp math_mode(safe)
#include <metal_stdlib>
using namespace metal;

constant constexpr float FP32_PRECISION = 1e-6f;
constant constexpr int MAX_SUPPORT = 6;

// bspline_basis_matrix.cuh：DEGREE_{3,4,5}_COEFFS，按 degree - 3 索引，多出的行列补 0。
constant float BASIS_COEFFS[3][6][6] = {
  {
    {-1.0f/6.0f,  3.0f/6.0f, -3.0f/6.0f,  1.0f/6.0f, 0.0f, 0.0f},
    { 3.0f/6.0f, -6.0f/6.0f,  0.0f,       4.0f/6.0f, 0.0f, 0.0f},
    {-3.0f/6.0f,  3.0f/6.0f,  3.0f/6.0f,  1.0f/6.0f, 0.0f, 0.0f},
    { 1.0f/6.0f,  0.0f,       0.0f,       0.0f,      0.0f, 0.0f},
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
  },
  {
    { 1.0f/24.0f, -4.0f/24.0f,  6.0f/24.0f, -4.0f/24.0f,  1.0f/24.0f, 0.0f},
    {-4.0f/24.0f, 12.0f/24.0f, -6.0f/24.0f, -12.0f/24.0f, 11.0f/24.0f, 0.0f},
    { 6.0f/24.0f, -12.0f/24.0f, -6.0f/24.0f, 12.0f/24.0f, 11.0f/24.0f, 0.0f},
    {-4.0f/24.0f,  4.0f/24.0f,  6.0f/24.0f,  4.0f/24.0f,  1.0f/24.0f, 0.0f},
    { 1.0f/24.0f,  0.0f,        0.0f,        0.0f,        0.0f,       0.0f},
    { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}
  },
  {
    {-1.0f/120.0f,  5.0f/120.0f, -10.0f/120.0f,  10.0f/120.0f,  -5.0f/120.0f,   1.0f/120.0f},
    { 5.0f/120.0f, -20.0f/120.0f,  20.0f/120.0f,  20.0f/120.0f, -50.0f/120.0f,  26.0f/120.0f},
    {-10.0f/120.0f, 30.0f/120.0f,  -0.0f/120.0f, -60.0f/120.0f,   0.0f/120.0f,  66.0f/120.0f},
    { 10.0f/120.0f, -20.0f/120.0f, -20.0f/120.0f,  20.0f/120.0f,  50.0f/120.0f,  26.0f/120.0f},
    { -5.0f/120.0f,   5.0f/120.0f,  10.0f/120.0f,  10.0f/120.0f,   5.0f/120.0f,   1.0f/120.0f},
    {  1.0f/120.0f,   0.0f,         0.0f,          0.0f,          0.0f,          0.0f}
  }
};

// bspline_boundary_constraint.cuh：FixedKnotCoeffsData 的速度/加速度/加加速度三行
// （位置行恒为 1，而位置约束在求值前已减成 0，见 bspline_eval）。
constant float FIXED_COEFFS[3][3][6] = {
  {
    {-1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f},
    {1.0f/3.0f, -1.0f/6.0f, 1.0f/3.0f, 11.0f/6.0f, 0.0f, 0.0f},
    {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}
  },
  {
    {-3.0f/2.0f, -1.0f/2.0f, 1.0f/2.0f, 3.0f/2.0f, 5.0f/2.0f, 0.0f},
    {11.0f/12.0f, -1.0f/12.0f, -1.0f/12.0f, 11.0f/12.0f, 35.0f/12.0f, 0.0f},
    {-3.0f/12.0f, 1.0f/12.0f, -1.0f/12.0f, 3.0f/12.0f, 25.0f/12.0f, 0.0f}
  },
  {
    {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f},
    {1.75f, 0.25f, -0.25f, 0.25f, 1.75f, 4.25f},
    {-0.833333f, 0.083333f, 0.0f, -0.083333f, 0.833333f, 3.75f}
  }
};

// BSplineBasisMatrix<D>::compute_{position,velocity,acceleration,jerk}_basis 的通用形式：
// k 阶导数只用前 S - k 列，t_powers[j] = factor * t * t * ...（从左到右乘），
// factor = (D-j)(D-j-1)...(D-j-k+1)；矩阵乘是从 0 起的 fma 累加链（nvcc 收缩）。
static inline void compute_basis(int degree, int order, float t, thread float* basis) {
  const int support = degree + 1;
  const int columns = support - order;
  float t_powers[MAX_SUPPORT];
  for (int j = 0; j < columns; ++j) {
    float value = 1.0f;
    for (int m = 0; m < order; ++m) {
      value *= float(degree - j - m);
    }
    const int exponent = degree - j - order;
    for (int m = 0; m < exponent; ++m) {
      value = value * t;
    }
    t_powers[j] = value;
  }
  for (int i = 0; i < support; ++i) {
    float acc = 0.0f;
    for (int j = 0; j < columns; ++j) {
      acc = fma(BASIS_COEFFS[degree - 3][i][j], t_powers[j], acc);
    }
    basis[i] = acc;
  }
}

// curobo::common::dot_product：从 0 起的 fma 累加链。
static inline float dot_forward(int support, thread const float* knots, thread const float* basis) {
  float result = 0.0f;
  for (int i = 0; i < support; ++i) {
    result = fma(knots[i], basis[i], result);
  }
  return result;
}

// curobo::common::dot_product_reverse。
static inline float dot_reverse(int support, thread const float* grads, thread const float* basis) {
  float result = 0.0f;
  for (int i = 0; i < support; ++i) {
    result = fma(grads[i], basis[support - 1 - i], result);
  }
  return result;
}

// interpolate_bspline_trajectory：返回 (pos, vel, acc, jerk)。
static inline float4 bspline_eval(
    device const float* u_position,
    device const float* start_position,
    device const float* start_velocity,
    device const float* start_acceleration,
    device const float* start_jerk,
    device const float* goal_position,
    device const float* goal_velocity,
    device const float* goal_acceleration,
    device const float* goal_jerk,
    float interpolated_dt,
    bool use_implicit_goal,
    int padded_horizon,
    int dof,
    int b_idx,
    int h_idx,
    int d_idx,
    int b_offset,
    int goal_offset,
    int n_knots,
    int degree)
{
  const int support = degree + 1;
  const int horizon = padded_horizon - 1;
  const int padded_n_knots = n_knots + support;
  const int interpolation_steps = horizon / padded_n_knots;
  const float knot_dt = max(interpolated_dt, FP32_PRECISION) * float(interpolation_steps);
  const float knot_dt_2 = knot_dt * knot_dt;
  const float knot_dt_3 = knot_dt * knot_dt * knot_dt;
  const int b_addrs_action = b_idx * n_knots * dof;

  int knot_idx = (interpolation_steps > 0) ? (h_idx / interpolation_steps) : 0;
  int h_idx_local = h_idx;
  if (knot_idx >= padded_n_knots) {
    knot_idx = padded_n_knots - 1;
    h_idx_local = -1;
  }

  float knots[MAX_SUPPORT];
  const int start_knot_idx = knot_idx - support;
  for (int i = 0; i < support; ++i) {
    const int source_knot_idx = start_knot_idx + i;
    knots[i] = 0.0f;
    if (source_knot_idx < n_knots && source_knot_idx >= 0) {
      knots[i] = u_position[b_addrs_action + source_knot_idx * dof + d_idx];
    }
  }

  const bool require_start_boundary = knot_idx < support;
  const bool require_goal_boundary = use_implicit_goal ? (knot_idx > n_knots - 1) : (knot_idx > n_knots);
  float c_position = 0.0f, c_velocity = 0.0f, c_acceleration = 0.0f, c_jerk = 0.0f;
  if (require_start_boundary || require_goal_boundary) {
    const int constraint_offset = require_start_boundary ? b_offset : goal_offset;
    const int constraint_idx = constraint_offset * dof + d_idx;
    c_position = require_start_boundary ? start_position[constraint_idx] : goal_position[constraint_idx];
    c_velocity = require_start_boundary ? start_velocity[constraint_idx] : -goal_velocity[constraint_idx];
    c_acceleration =
        require_start_boundary ? start_acceleration[constraint_idx] : goal_acceleration[constraint_idx];
    c_jerk = require_start_boundary ? start_jerk[constraint_idx] : -goal_jerk[constraint_idx];
  }

  float t_mod = (interpolation_steps > 0)
      ? (float(h_idx) / float(interpolation_steps)) - float(h_idx / interpolation_steps)
      : 0.0f;
  t_mod = h_idx_local < 0 ? 1.0f : t_mod;

  // 边界段先整体减去边界位置，固定节点的位置项随之为 0。
  float position_offset = 0.0f;
  if (require_start_boundary || (require_goal_boundary && use_implicit_goal)) {
    position_offset = c_position;
    for (int i = 0; i < support; ++i) {
      knots[i] -= position_offset;
    }
  }

  // apply_boundary_constraints
  if (require_start_boundary || require_goal_boundary) {
    float fixed_knots[MAX_SUPPORT];
    for (int i = 0; i < support; ++i) {
      // 0 + cv*v*dt + ca*a*dt^2 + cj*j*dt^3，nvcc 收缩成三次 fma（第一次加 0，等于普通乘法）。
      float value = (FIXED_COEFFS[degree - 3][0][i] * c_velocity) * knot_dt;
      value = fma(FIXED_COEFFS[degree - 3][1][i] * c_acceleration, knot_dt_2, value);
      value = fma(FIXED_COEFFS[degree - 3][2][i] * c_jerk, knot_dt_3, value);
      fixed_knots[i] = value;
    }
    if (require_start_boundary) {
      const int loop_size = support - knot_idx;
      for (int i = 0; i < loop_size; ++i) {
        knots[i] = fixed_knots[knot_idx + i];
      }
    } else if (use_implicit_goal) {
      const int loop_size = knot_idx - n_knots + 1;
      const int start_target_index = support - loop_size;
      for (int i = 0; i < loop_size; ++i) {
        knots[start_target_index + i] = fixed_knots[support - i - 1];
      }
    } else {
      const int loop_size = knot_idx - n_knots;
      const float source_value = knots[support - loop_size - 1];
      for (int i = 0; i < loop_size; ++i) {
        knots[support - i - 1] = source_value;
      }
    }
  }

  float basis[MAX_SUPPORT];
  float4 out;
  compute_basis(degree, 0, t_mod, basis);
  out.x = position_offset + dot_forward(support, knots, basis);
  compute_basis(degree, 1, t_mod, basis);
  out.y = dot_forward(support, knots, basis) / knot_dt;
  compute_basis(degree, 2, t_mod, basis);
  out.z = dot_forward(support, knots, basis) / knot_dt_2;
  compute_basis(degree, 3, t_mod, basis);
  out.w = dot_forward(support, knots, basis) / knot_dt_3;
  return out;
}

kernel void bspline_forward(
    device float* out_position [[buffer(0)]],
    device float* out_velocity [[buffer(1)]],
    device float* out_acceleration [[buffer(2)]],
    device float* out_jerk [[buffer(3)]],
    device float* out_dt [[buffer(4)]],
    device const float* u_position [[buffer(5)]],
    device const float* start_position [[buffer(6)]],
    device const float* start_velocity [[buffer(7)]],
    device const float* start_acceleration [[buffer(8)]],
    device const float* start_jerk [[buffer(9)]],
    device const float* goal_position [[buffer(10)]],
    device const float* goal_velocity [[buffer(11)]],
    device const float* goal_acceleration [[buffer(12)]],
    device const float* goal_jerk [[buffer(13)]],
    device const int* start_idx [[buffer(14)]],
    device const int* goal_idx [[buffer(15)]],
    device const float* traj_dt [[buffer(16)]],
    device const uchar* use_implicit_goal_state [[buffer(17)]],
    constant int& batch_size [[buffer(18)]],
    constant int& padded_horizon [[buffer(19)]],
    constant int& dof [[buffer(20)]],
    constant int& n_knots [[buffer(21)]],
    constant int& degree [[buffer(22)]],
    uint thread_id [[thread_position_in_grid]])
{
  const int tid = int(thread_id);
  const int b_idx = tid / (dof * padded_horizon);
  const int d_idx = tid % dof;
  const int h_idx = (tid / dof) % padded_horizon;
  if (b_idx >= batch_size) {
    return;
  }
  const int b_offset = start_idx[b_idx];
  const int goal_offset = goal_idx[b_idx];
  const float interpolated_dt = traj_dt[goal_offset];
  const float4 value = bspline_eval(
      u_position, start_position, start_velocity, start_acceleration, start_jerk,
      goal_position, goal_velocity, goal_acceleration, goal_jerk,
      interpolated_dt, use_implicit_goal_state[goal_offset] != 0, padded_horizon, dof,
      b_idx, h_idx, d_idx, b_offset, goal_offset, n_knots, degree);
  out_position[tid] = value.x;
  out_velocity[tid] = value.y;
  out_acceleration[tid] = value.z;
  out_jerk[tid] = value.w;
  if (h_idx == 0 && d_idx == 0) {
    out_dt[b_idx] = interpolated_dt;
  }
}

kernel void bspline_single_dt(
    device float* out_position [[buffer(0)]],
    device float* out_velocity [[buffer(1)]],
    device float* out_acceleration [[buffer(2)]],
    device float* out_jerk [[buffer(3)]],
    device float* out_dt [[buffer(4)]],
    device const float* u_position [[buffer(5)]],
    device const float* start_position [[buffer(6)]],
    device const float* start_velocity [[buffer(7)]],
    device const float* start_acceleration [[buffer(8)]],
    device const float* start_jerk [[buffer(9)]],
    device const float* goal_position [[buffer(10)]],
    device const float* goal_velocity [[buffer(11)]],
    device const float* goal_acceleration [[buffer(12)]],
    device const float* goal_jerk [[buffer(13)]],
    device const int* start_idx [[buffer(14)]],
    device const int* goal_idx [[buffer(15)]],
    device const float* interpolation_dt [[buffer(16)]],
    device const uchar* use_implicit_goal_state [[buffer(17)]],
    device const int* interpolation_horizon [[buffer(18)]],
    constant int& batch_size [[buffer(19)]],
    constant int& max_out_tsteps [[buffer(20)]],
    constant int& dof [[buffer(21)]],
    constant int& n_knots [[buffer(22)]],
    constant int& degree [[buffer(23)]],
    uint thread_id [[thread_position_in_grid]])
{
  const int tid = int(thread_id);
  const int b_idx = tid / (dof * max_out_tsteps);
  const int d_idx = tid % dof;
  const int h_idx = (tid / dof) % max_out_tsteps;
  if (b_idx >= batch_size) {
    return;
  }
  const int b_offset = start_idx[b_idx];
  const int goal_offset = goal_idx[b_idx];
  const int new_horizon = min(interpolation_horizon[b_idx], max_out_tsteps - 1);
  const int padded_horizon = new_horizon + 1;
  const float interpolated_dt = interpolation_dt[0];
  const float4 value = bspline_eval(
      u_position, start_position, start_velocity, start_acceleration, start_jerk,
      goal_position, goal_velocity, goal_acceleration, goal_jerk,
      interpolated_dt, use_implicit_goal_state[goal_offset] != 0, padded_horizon, dof,
      b_idx, h_idx, d_idx, b_offset, goal_offset, n_knots, degree);
  out_position[tid] = value.x;
  out_velocity[tid] = value.y;
  out_acceleration[tid] = value.z;
  out_jerk[tid] = value.w;
  if (h_idx == 0 && d_idx == 0) {
    out_dt[b_idx] = interpolated_dt;
  }
}

kernel void bspline_time_scaled_dt(
    device float* out_dt_per_timestep [[buffer(0)]],
    device const float* u_position [[buffer(1)]],
    device const float* start_position [[buffer(2)]],
    device const float* start_velocity [[buffer(3)]],
    device const float* start_acceleration [[buffer(4)]],
    device const float* start_jerk [[buffer(5)]],
    device const float* goal_position [[buffer(6)]],
    device const float* goal_velocity [[buffer(7)]],
    device const float* goal_acceleration [[buffer(8)]],
    device const float* goal_jerk [[buffer(9)]],
    device const int* start_idx [[buffer(10)]],
    device const int* goal_idx [[buffer(11)]],
    device const float* traj_dt [[buffer(12)]],
    device const uchar* use_implicit_goal_state [[buffer(13)]],
    device const float* max_velocity [[buffer(14)]],
    device const float* max_acceleration [[buffer(15)]],
    device const float* max_jerk [[buffer(16)]],
    constant float& epsilon [[buffer(17)]],
    constant float& minimum_dt [[buffer(18)]],
    constant float& maximum_dt [[buffer(19)]],
    constant int& batch_size [[buffer(20)]],
    constant int& padded_horizon [[buffer(21)]],
    constant int& dof [[buffer(22)]],
    constant int& n_knots [[buffer(23)]],
    constant int& degree [[buffer(24)]],
    uint thread_id [[thread_position_in_grid]])
{
  const int tid = int(thread_id);
  const int b_idx = tid / padded_horizon;
  const int h_idx = tid % padded_horizon;
  if (b_idx >= batch_size) {
    return;
  }
  const int b_offset = start_idx[b_idx];
  const int goal_offset = goal_idx[b_idx];
  const float interpolated_dt = traj_dt[goal_offset];
  const bool use_implicit_goal = use_implicit_goal_state[goal_offset] != 0;
  float local_dt_scale = 0.0f;
  for (int d_idx = 0; d_idx < dof; ++d_idx) {
    const float4 value = bspline_eval(
        u_position, start_position, start_velocity, start_acceleration, start_jerk,
        goal_position, goal_velocity, goal_acceleration, goal_jerk,
        interpolated_dt, use_implicit_goal, padded_horizon, dof,
        b_idx, h_idx, d_idx, b_offset, goal_offset, n_knots, degree);
    const float velocity_scale = fabs(value.y) / max_velocity[d_idx];
    const float acceleration_scale = sqrt(fabs(value.z) / max_acceleration[d_idx]);
    const float jerk_scale = pow(fabs(value.w) / max_jerk[d_idx], 1.0f / 3.0f);
    local_dt_scale = max(local_dt_scale, max(velocity_scale, max(acceleration_scale, jerk_scale)));
  }
  float required_dt = interpolated_dt * local_dt_scale * (1.0f + epsilon);
  if (minimum_dt >= 0.0f) {
    required_dt = max(required_dt, minimum_dt);
  }
  if (maximum_dt >= 0.0f) {
    required_dt = min(required_dt, maximum_dt);
  }
  out_dt_per_timestep[tid] = required_dt;
}

// bspline_backward_impl + compute_bspline_backward_thread_info + load_gradients +
// compute_backward_grad_from_basis。这里 horizon = padded_horizon - 1。
kernel void bspline_backward(
    device float* out_grad_knots [[buffer(0)]],
    device const float* grad_position [[buffer(1)]],
    device const float* grad_velocity [[buffer(2)]],
    device const float* grad_acceleration [[buffer(3)]],
    device const float* grad_jerk [[buffer(4)]],
    device const float* traj_dt [[buffer(5)]],
    device const int* dt_idx [[buffer(6)]],
    device const uchar* use_implicit_goal_state [[buffer(7)]],
    constant int& batch_size [[buffer(8)]],
    constant int& horizon [[buffer(9)]],
    constant int& dof [[buffer(10)]],
    constant int& n_knots [[buffer(11)]],
    constant int& degree [[buffer(12)]],
    uint thread_id [[thread_position_in_grid]])
{
  const int tid = int(thread_id);
  const int b_idx = tid / (n_knots * dof);
  const int knot_idx = (tid / dof) % n_knots;
  const int d_idx = tid % dof;
  if (b_idx >= batch_size) {
    return;
  }
  const int support = degree + 1;
  const int padded_horizon = horizon + 1;
  const int interpolation_steps = horizon / (n_knots + support);
  const int dt_offset = dt_idx[b_idx];
  const bool use_goal = use_implicit_goal_state[dt_offset] != 0;
  const float knot_dt = traj_dt[dt_offset] * float(interpolation_steps);
  const float knot_dt_2 = knot_dt * knot_dt;
  const float knot_dt_3 = knot_dt * knot_dt * knot_dt;

  const int extended_horizon = (n_knots + support) * interpolation_steps;
  const bool implicit_goal_boundary = use_goal && knot_idx >= n_knots - 1;
  const bool replicate_at_last_knot = !use_goal && knot_idx == n_knots - 1;
  const int addr_offset = b_idx * padded_horizon * dof + d_idx;

  float total = 0.0f;
  for (int interpolation_idx = 0; interpolation_idx < interpolation_steps; ++interpolation_idx) {
    const int h_idx = (knot_idx + degree) * interpolation_steps + interpolation_idx;
    const float t_mod =
        (float(h_idx) / float(interpolation_steps)) - float(h_idx / interpolation_steps);

    float g_pos[MAX_SUPPORT], g_vel[MAX_SUPPORT], g_acc[MAX_SUPPORT], g_jerk[MAX_SUPPORT];
    const int h_offset = (knot_idx + 1) * interpolation_steps + interpolation_idx;
    for (int i = 0; i < support; ++i) {
      g_pos[i] = 0.0f;
      g_vel[i] = 0.0f;
      g_acc[i] = 0.0f;
      g_jerk[i] = 0.0f;
      const int offset_h_idx = h_offset + i * interpolation_steps;
      const int addr = addr_offset + offset_h_idx * dof;
      if (offset_h_idx < extended_horizon && !implicit_goal_boundary) {
        g_pos[i] = grad_position[addr];
        g_vel[i] = grad_velocity[addr];
        g_acc[i] = grad_acceleration[addr];
        g_jerk[i] = grad_jerk[addr];
      }
    }
    if (replicate_at_last_knot) {
      for (int i = 1; i < support; ++i) {
        for (int x = 0; x < i; ++x) {
          g_pos[x] += g_pos[i];
          g_vel[x] += g_vel[i];
          g_acc[x] += g_acc[i];
          g_jerk[x] += g_jerk[i];
        }
      }
      if (interpolation_idx == 0) {
        const float temp_grad_pos = grad_position[addr_offset + horizon * dof];
        for (int x = 0; x < support; ++x) {
          g_pos[x] += temp_grad_pos;
        }
      }
    }

    float basis[MAX_SUPPORT];
    compute_basis(degree, 0, t_mod, basis);
    const float sum_pos = dot_reverse(support, g_pos, basis);
    compute_basis(degree, 1, t_mod, basis);
    const float sum_vel = dot_reverse(support, g_vel, basis);
    compute_basis(degree, 2, t_mod, basis);
    const float sum_acc = dot_reverse(support, g_acc, basis);
    compute_basis(degree, 3, t_mod, basis);
    const float sum_jerk = dot_reverse(support, g_jerk, basis);
    total += sum_pos + (sum_vel / knot_dt) + (sum_acc / knot_dt_2) + (sum_jerk / knot_dt_3);
  }
  out_grad_knots[tid] = total;
}
"""


def _library():
    """编译（或取缓存的）B 样条 kernel 库。"""
    return load_library("bspline", MSL_SOURCE)


def _check_degree(degree: int) -> None:
    if degree not in SUPPORTED_DEGREES:
        raise ValueError(f"B 样条阶数只支持 {list(SUPPORTED_DEGREES)}，收到 {degree}")


def _buf(t: torch.Tensor, name: str, dtype: torch.dtype) -> torch.Tensor:
    """把输入整理成 kernel 可读的 mps 连续 buffer。

    ``compile_shader`` 不检查 dtype，必须在这里保证。已满足要求的张量原样返回（零派发）；
    ``dtype`` 为 ``uint8`` 时 bool 张量同为单字节，也原样返回。整数下标允许 int64 → int32。
    """
    if t.device.type != "mps":
        raise RuntimeError(f"Metal B 样条 kernel 需要 mps 张量，{name} 在 {t.device}")
    if t.dtype != dtype and not (dtype == torch.uint8 and t.dtype == torch.bool):
        if dtype == torch.float32:
            raise TypeError(f"Metal B 样条 kernel 只支持 fp32，{name} 是 {t.dtype}")
        t = t.to(dtype)
    return t if t.is_contiguous() else t.contiguous()


def _need(t: torch.Tensor, name: str, count: int) -> None:
    """kernel 按平铺下标读写 ``count`` 个元素，buffer 太短直接抛错（Metal 越界不会报错）。"""
    if t.numel() < count:
        raise RuntimeError(f"Metal B 样条 kernel：{name} 需要至少 {count} 个元素，实际 {t.numel()}")


class _Outputs:
    """把调用方的输出缓冲整理成 kernel 可直接写的连续张量，非连续的在退出时拷回。"""

    def __init__(self, **buffers: torch.Tensor):
        self.buffers = list(buffers.values())
        self.targets = [_buf(b, name, torch.float32) for name, b in buffers.items()]

    def finish(self) -> None:
        for buf, target in zip(self.buffers, self.targets):
            if target is not buf:
                buf.copy_(target)


def _state_buffers(
    start: tuple[torch.Tensor, ...], goal: tuple[torch.Tensor, ...]
) -> list[torch.Tensor]:
    names = ("position", "velocity", "acceleration", "jerk")
    return [_buf(t, f"start_{n}", torch.float32) for t, n in zip(start, names)] + [
        _buf(t, f"goal_{n}", torch.float32) for t, n in zip(goal, names)
    ]


def launch_forward(
    out_position: torch.Tensor,
    out_velocity: torch.Tensor,
    out_acceleration: torch.Tensor,
    out_jerk: torch.Tensor,
    out_dt: torch.Tensor,
    u_position: torch.Tensor,
    start_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    goal_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    batch_size: int,
    padded_horizon: int,
    dof: int,
    n_knots: int,
    degree: int,
) -> None:
    """启动 ``bspline_forward``：四个输出各 ``batch * padded_horizon * dof``，``out_dt[:batch]``。

    ``start_state`` / ``goal_state`` 是未按下标取过的 ``(p, v, a, j)`` 原始张量，kernel 内按
    ``start_idx[b]`` / ``goal_idx[b]`` 的平铺行号寻址；dt 与隐式终点标志取 ``goal_idx[b]`` 处。
    """
    _check_degree(degree)
    count = batch_size * padded_horizon * dof
    outputs = _Outputs(
        out_position=out_position,
        out_velocity=out_velocity,
        out_acceleration=out_acceleration,
        out_jerk=out_jerk,
        out_dt=out_dt,
    )
    for name, target in zip(
        ("out_position", "out_velocity", "out_acceleration", "out_jerk"), outputs.targets
    ):
        _need(target, name, count)
    _need(outputs.targets[4], "out_dt", batch_size)
    _need(u_position, "u_position", batch_size * n_knots * dof)
    _need(start_idx, "start_idx", batch_size)
    _need(goal_idx, "goal_idx", batch_size)
    _library().bspline_forward(
        *outputs.targets,
        _buf(u_position, "u_position", torch.float32),
        *_state_buffers(start_state, goal_state),
        _buf(start_idx, "start_idx", torch.int32),
        _buf(goal_idx, "goal_idx", torch.int32),
        _buf(traj_dt, "traj_dt", torch.float32),
        _buf(use_implicit_goal_state, "use_implicit_goal_state", torch.uint8),
        int(batch_size),
        int(padded_horizon),
        int(dof),
        int(n_knots),
        int(degree),
        threads=count,
    )
    outputs.finish()
    LAUNCH_COUNTS["forward"] += 1


def launch_single_dt(
    out_position: torch.Tensor,
    out_velocity: torch.Tensor,
    out_acceleration: torch.Tensor,
    out_jerk: torch.Tensor,
    out_dt: torch.Tensor,
    knots: torch.Tensor,
    start_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    goal_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    interpolation_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    interpolation_horizon: torch.Tensor,
    batch_size: int,
    max_out_tsteps: int,
    dof: int,
    n_knots: int,
    degree: int,
) -> None:
    """启动 ``bspline_single_dt``：每条轨迹的 horizon 取 ``interpolation_horizon[b]``（钳到
    ``max_out_tsteps - 1``），dt 统一取 ``interpolation_dt[0]``。"""
    _check_degree(degree)
    count = batch_size * max_out_tsteps * dof
    outputs = _Outputs(
        out_position=out_position,
        out_velocity=out_velocity,
        out_acceleration=out_acceleration,
        out_jerk=out_jerk,
        out_dt=out_dt,
    )
    for name, target in zip(
        ("out_position", "out_velocity", "out_acceleration", "out_jerk"), outputs.targets
    ):
        _need(target, name, count)
    _need(outputs.targets[4], "out_dt", batch_size)
    _need(knots, "knots", batch_size * n_knots * dof)
    _need(start_idx, "start_idx", batch_size)
    _need(goal_idx, "goal_idx", batch_size)
    _need(interpolation_horizon, "interpolation_horizon", batch_size)
    _need(interpolation_dt, "interpolation_dt", 1)
    _library().bspline_single_dt(
        *outputs.targets,
        _buf(knots, "knots", torch.float32),
        *_state_buffers(start_state, goal_state),
        _buf(start_idx, "start_idx", torch.int32),
        _buf(goal_idx, "goal_idx", torch.int32),
        _buf(interpolation_dt, "interpolation_dt", torch.float32),
        _buf(use_implicit_goal_state, "use_implicit_goal_state", torch.uint8),
        _buf(interpolation_horizon, "interpolation_horizon", torch.int32),
        int(batch_size),
        int(max_out_tsteps),
        int(dof),
        int(n_knots),
        int(degree),
        threads=count,
    )
    outputs.finish()
    LAUNCH_COUNTS["single_dt"] += 1


def launch_time_scaled_dt(
    out_dt_per_timestep: torch.Tensor,
    u_position: torch.Tensor,
    start_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    goal_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    start_idx: torch.Tensor,
    goal_idx: torch.Tensor,
    traj_dt: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    max_velocity: torch.Tensor,
    max_acceleration: torch.Tensor,
    max_jerk: torch.Tensor,
    epsilon: float,
    minimum_dt: float,
    maximum_dt: float,
    batch_size: int,
    padded_horizon: int,
    dof: int,
    n_knots: int,
    degree: int,
) -> None:
    """启动 ``bspline_time_scaled_dt``：``out_dt_per_timestep`` 为 ``batch * padded_horizon``。"""
    _check_degree(degree)
    count = batch_size * padded_horizon
    outputs = _Outputs(out_dt_per_timestep=out_dt_per_timestep)
    _need(outputs.targets[0], "out_dt_per_timestep", count)
    _need(u_position, "u_position", batch_size * n_knots * dof)
    _need(start_idx, "start_idx", batch_size)
    _need(goal_idx, "goal_idx", batch_size)
    for name, limit in (
        ("max_velocity", max_velocity),
        ("max_acceleration", max_acceleration),
        ("max_jerk", max_jerk),
    ):
        _need(limit, name, dof)
    _library().bspline_time_scaled_dt(
        *outputs.targets,
        _buf(u_position, "u_position", torch.float32),
        *_state_buffers(start_state, goal_state),
        _buf(start_idx, "start_idx", torch.int32),
        _buf(goal_idx, "goal_idx", torch.int32),
        _buf(traj_dt, "traj_dt", torch.float32),
        _buf(use_implicit_goal_state, "use_implicit_goal_state", torch.uint8),
        _buf(max_velocity, "max_velocity", torch.float32),
        _buf(max_acceleration, "max_acceleration", torch.float32),
        _buf(max_jerk, "max_jerk", torch.float32),
        float(epsilon),
        float(minimum_dt),
        float(maximum_dt),
        int(batch_size),
        int(padded_horizon),
        int(dof),
        int(n_knots),
        int(degree),
        threads=count,
    )
    outputs.finish()
    LAUNCH_COUNTS["time_scaled_dt"] += 1


def launch_backward(
    out_grad_position: torch.Tensor,
    grad_position: torch.Tensor,
    grad_velocity: torch.Tensor,
    grad_acceleration: torch.Tensor,
    grad_jerk: torch.Tensor,
    traj_dt: torch.Tensor,
    dt_idx: torch.Tensor,
    use_implicit_goal_state: torch.Tensor,
    batch_size: int,
    padded_horizon: int,
    dof: int,
    n_knots: int,
    degree: int,
) -> None:
    """启动 ``bspline_backward``：``out_grad_position`` 为 ``batch * n_knots * dof``，四个输入梯度
    各 ``batch * padded_horizon * dof``。调用方负责先校验 ``horizon`` 与每段步数。"""
    _check_degree(degree)
    count = batch_size * n_knots * dof
    grad_count = batch_size * padded_horizon * dof
    outputs = _Outputs(out_grad_position=out_grad_position)
    _need(outputs.targets[0], "out_grad_position", count)
    grads = (grad_position, grad_velocity, grad_acceleration, grad_jerk)
    names = ("grad_position", "grad_velocity", "grad_acceleration", "grad_jerk")
    for name, grad in zip(names, grads):
        _need(grad, name, grad_count)
    _need(dt_idx, "dt_idx", batch_size)
    _library().bspline_backward(
        *outputs.targets,
        *[_buf(grad, name, torch.float32) for name, grad in zip(names, grads)],
        _buf(traj_dt, "traj_dt", torch.float32),
        _buf(dt_idx, "dt_idx", torch.int32),
        _buf(use_implicit_goal_state, "use_implicit_goal_state", torch.uint8),
        int(batch_size),
        int(padded_horizon - 1),
        int(dof),
        int(n_knots),
        int(degree),
        threads=count,
    )
    outputs.finish()
    LAUNCH_COUNTS["backward"] += 1


__all__ = [
    "LAUNCH_COUNTS",
    "MSL_SOURCE",
    "SUPPORTED_DEGREES",
    "is_enabled",
    "launch_backward",
    "launch_forward",
    "launch_single_dt",
    "launch_time_scaled_dt",
    "should_dispatch",
]
