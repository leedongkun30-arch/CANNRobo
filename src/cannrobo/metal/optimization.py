# SPDX-License-Identifier: Apache-2.0
"""L-BFGS step 与 Wolfe 线搜索的 Metal 自定义 kernel（仅 mps 设备）。

把上游 ``kernel_lbfgs_step_circular``（``lbfgs/lbfgs_step_kernel.cuh``）与
``kernel_line_search``（``line_search/line_search_kernel.cuh``）直译成 MSL：一个 threadgroup
负责一个 batch，线程沿变量维展开；warp shuffle 归约 → ``simd_shuffle_xor`` 树形归约 +
threadgroup 分段求和，shared memory → ``threadgroup`` 数组，``__syncthreads`` →
``threadgroup_barrier``。每次调用只有一次 kernel 派发，取代 torch 路径的上千次小算子。

对齐要点：

- 累加链全部用显式 ``fma``，与 nvcc 的收缩结果一致；归约顺序复刻 CUDA 的
  ``shfl_down/shfl_xor`` 树（每个 simdgroup 内 16/8/4/2/1 偏移，跨 simdgroup 再做一次
  零填充的 32 路树）。线程分配复刻上游 ``LBFGSLaunchCfg`` / ``LineSearchLaunchCfg``：
  v_dim ≤ 512 时每线程一个变量、threadgroup 宽度向上取整到 32 的倍数。
- 形状与开关经 ``constant`` 标量 buffer 传入，不硬编码 dof / history_m。
- 只支持 fp32、连续张量；history_m ≤ 128（上游 ``CUROBO_LBFGS_SCRATCH_HISTORY``）、
  n_linesearch ≤ 32（上游 ``warpSize``）。不满足直接抛错，不静默回退。

对外接口 :func:`lbfgs_step_metal` / :func:`line_search_metal` 与 torch_ref 的
``launch_lbfgs_step`` / ``launch_line_search`` 签名相同、原地改写同样的 buffer、返回同样的
列表。``call_counts`` 记录两个 kernel 各被派发了多少次，供测试确认分派确实走了 Metal。
"""

from __future__ import annotations

import torch

from cannrobo import metal

#: 两个 kernel 的派发次数，测试用来确认 mps 下没有走 torch 路径。
call_counts: dict[str, int] = {"lbfgs_step": 0, "line_search": 0}

#: 上游 ``CUROBO_LBFGS_SCRATCH_HISTORY``：threadgroup 里 alpha / rho 暂存的槽位数。
MAX_HISTORY = 128
#: 每线程最多持有的变量数（寄存器数组长度），对应上游 ``ITEMS_PER_THREAD`` 最大 8。
MAX_ITEMS_PER_THREAD = 8
#: 上游 ``LineSearchLaunchCfg.MAX_THREADS_PER_BLOCK``。
MAX_THREADS = 1024
#: 线搜索候选数上限（上游用 32 位 ballot）。
MAX_LINESEARCH = 32
_SIMD_WIDTH = 32

MSL_SOURCE = r"""
#pragma METAL fp math_mode(safe)
#include <metal_stdlib>
using namespace metal;

constant constexpr int STATUS_BASELINE = 0;
constant constexpr int STATUS_WOLFE = 1;
constant constexpr int STATUS_ARMIJO = 2;
constant constexpr int STATUS_FALLBACK = 4;
constant constexpr int STATUS_BACKTRACK = 5;
constant constexpr float BACKTRACK_FACTOR = 0.1f;
constant constexpr float FP32_PRECISION = 1e-6f;
constant constexpr int MAX_HISTORY = 128;
constant constexpr int MAX_ITEMS = 8;
constant constexpr uint MAX_WARPS = 32;

// 复刻 CUDA 的 __shfl_xor_sync 树：每一步 lane i 与 lane i^offset 交换并相加。
// 加法可交换，所以所有 lane 得到逐位相同的结果，也等于 shfl_down 树在 lane 0 的结果。
static inline float simd_tree_sum(float value) {
  for (ushort offset = 16; offset > 0; offset >>= 1) {
    value += simd_shuffle_xor(value, offset);
  }
  return value;
}

static inline float simd_tree_max(float value) {
  for (ushort offset = 16; offset > 0; offset >>= 1) {
    const float other = simd_shuffle_xor(value, offset);
    value = value > other ? value : other;
  }
  return value;
}

// 对应 lbfgs_reduce_sum_slot / block_reduce_sum：simdgroup 内树形归约，
// 再把各 simdgroup 的部分和零填充到 32 路做一次树形归约；所有线程都拿到结果。
static inline float group_sum(
    float value, uint lane, uint warp, uint warp_count, threadgroup float* partial) {
  float sum = simd_tree_sum(value);
  if (warp_count == 1) {
    return sum;
  }
  if (lane == 0) {
    partial[warp] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  sum = lane < warp_count ? partial[lane] : 0.0f;
  sum = simd_tree_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}

static inline float group_max(
    float value, uint lane, uint warp, uint warp_count, threadgroup float* partial) {
  float maximum = simd_tree_max(value);
  if (warp_count == 1) {
    return maximum;
  }
  if (lane == 0) {
    partial[warp] = maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maximum = lane < warp_count ? partial[lane] : 0.0f;
  maximum = simd_tree_max(maximum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return maximum;
}

// 对应 write_lbfgs_candidates：candidates[b, c, i] = q[b, i] + beta[b] * scales[c] * step[b, i]。
static inline void write_candidates(
    device const float* position, device const float* direction, device const float* scales,
    device const float* beta, device float* candidates, uint batch, uint tid, uint block_dim,
    int dimension, int count) {
  const float multiplier = beta[batch];
  for (uint variable = tid; variable < uint(dimension); variable += block_dim) {
    const float origin = position[batch * dimension + variable];
    const float step = direction[batch * dimension + variable];
    for (int candidate = 0; candidate < count; ++candidate) {
      const float scale = multiplier * scales[candidate];
      candidates[(batch * count + candidate) * dimension + variable] = fma(scale, step, origin);
    }
  }
}

// 对应 kernel_lbfgs_step_circular<float, false, -1, *, ITEMS, *>。
kernel void lbfgs_step(
    device float* step_vec [[buffer(0)]],
    device float* candidates [[buffer(1)]],
    device const float* candidate_scales [[buffer(2)]],
    device const float* candidate_beta [[buffer(3)]],
    device float* rho_buffer [[buffer(4)]],
    device float* y_buffer [[buffer(5)]],
    device float* s_buffer [[buffer(6)]],
    device const float* q [[buffer(7)]],
    device const float* grad_q [[buffer(8)]],
    device float* x_0 [[buffer(9)]],
    device float* grad_0 [[buffer(10)]],
    device int* history_head [[buffer(11)]],
    device int* history_count [[buffer(12)]],
    device const float* optimization_step_max [[buffer(13)]],
    device const uchar* curvature_update_allowed [[buffer(14)]],
    device const int* line_search_status [[buffer(15)]],
    constant float& epsilon [[buffer(16)]],
    constant int& batchsize [[buffer(17)]],
    constant int& history_m [[buffer(18)]],
    constant int& v_dim [[buffer(19)]],
    constant int& candidate_count [[buffer(20)]],
    constant int& items_per_thread [[buffer(21)]],
    constant int& flags [[buffer(22)]],  // bit0 stable_mode, bit1 geometric_scaling, bit2 scale_step
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint block_dim [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {
  if (int(batch) >= batchsize) {
    return;
  }
  // threadgroup 一致的提前返回：保留上一次的方向与全部 history / 参考点，只重写候选。
  if (line_search_status[batch] == STATUS_BACKTRACK) {
    write_candidates(q, step_vec, candidate_scales, candidate_beta, candidates, batch, tid,
                     block_dim, v_dim, candidate_count);
    return;
  }
  const bool stable_mode = (flags & 1) != 0;
  const bool use_geometric_scaling = (flags & 2) != 0;
  const bool scale_step = (flags & 4) != 0;
  const uint warp_count = block_dim / 32;

  threadgroup float partial[MAX_WARPS];
  threadgroup float alpha_buffer[MAX_HISTORY];
  threadgroup bool curvature_pair_valid;

  const int head = history_head[batch];
  const int previous_count = history_count[batch];
  const int batch_offset = int(batch) * v_dim;
  const int history_batch_offset = head * batchsize * v_dim + batch_offset;
  float work[MAX_ITEMS];

  float local_ys = 0.0f;
  for (int item = 0; item < items_per_thread; ++item) {
    const int variable = int(tid) + item * int(block_dim);
    if (variable < v_dim) {
      const int state_index = batch_offset + variable;
      const float y = grad_q[state_index] - grad_0[state_index];
      const float s = q[state_index] - x_0[state_index];
      local_ys = fma(y, s, local_ys);
    }
  }
  const float numerator = group_sum(local_ys, lane, warp, warp_count, partial);

  if (tid == 0) {
    const float rho = 1.0f / numerator;
    curvature_pair_valid = curvature_update_allowed[batch] != 0 && numerator > 0.0f &&
        !isnan(numerator) && !isinf(numerator) && rho > 0.0f && !isnan(rho) && !isinf(rho);
    if (curvature_pair_valid) {
      rho_buffer[head * batchsize + batch] = rho;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  const bool pair_valid = curvature_pair_valid;

  // 第二遍：曲率有效才提交候选对；参考点无条件前进。
  for (int item = 0; item < items_per_thread; ++item) {
    const int variable = int(tid) + item * int(block_dim);
    if (variable < v_dim) {
      const int state_index = batch_offset + variable;
      const float gradient = grad_q[state_index];
      const float position = q[state_index];
      const float y = gradient - grad_0[state_index];
      const float s = position - x_0[state_index];
      if (pair_valid) {
        y_buffer[history_batch_offset + variable] = y;
        s_buffer[history_batch_offset + variable] = s;
      }
      grad_0[state_index] = gradient;
      x_0[state_index] = position;
      work[item] = gradient;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  const int active_count = pair_valid ? min(previous_count + 1, history_m) : previous_count;
  int newest_history = pair_valid ? head : head - 1;
  if (newest_history < 0) {
    newest_history += history_m;
  }
  const int first_active_logical = history_m - active_count;
  int oldest_history = newest_history - active_count + 1;
  if (oldest_history < 0) {
    oldest_history += history_m;
  }

  // 第一轮：最新 -> 最旧。
  for (int history_offset = 0; history_offset < active_count; ++history_offset) {
    const int logical_history = history_m - 1 - history_offset;
    int physical_history = newest_history - history_offset;
    if (physical_history < 0) {
      physical_history += history_m;
    }
    const int history_offset_base = physical_history * batchsize * v_dim + batch_offset;
    float local_dot = 0.0f;
    for (int item = 0; item < items_per_thread; ++item) {
      const int variable = int(tid) + item * int(block_dim);
      if (variable < v_dim) {
        local_dot = fma(work[item], s_buffer[history_offset_base + variable], local_dot);
      }
    }
    const float history_dot = group_sum(local_dot, lane, warp, warp_count, partial);
    const float rho = rho_buffer[physical_history * batchsize + batch];
    const float alpha = history_dot * rho;
    if (tid == 0) {
      alpha_buffer[logical_history] = alpha;
    }
    for (int item = 0; item < items_per_thread; ++item) {
      const int variable = int(tid) + item * int(block_dim);
      if (variable < v_dim) {
        work[item] = fma(-alpha, y_buffer[history_offset_base + variable], work[item]);
      }
    }
  }

  float ss = 0.0f;
  float yy = 0.0f;
  if (active_count > 0) {
    float local_ss = 0.0f;
    float local_yy = 0.0f;
    const int newest_offset = newest_history * batchsize * v_dim + batch_offset;
    for (int item = 0; item < items_per_thread; ++item) {
      const int variable = int(tid) + item * int(block_dim);
      if (variable < v_dim) {
        const float s = s_buffer[newest_offset + variable];
        const float y = y_buffer[newest_offset + variable];
        if (use_geometric_scaling) {
          local_ss = fma(s, s, local_ss);
        }
        local_yy = fma(y, y, local_yy);
      }
    }
    if (use_geometric_scaling) {
      ss = group_sum(local_ss, lane, warp, warp_count, partial);
    }
    yy = group_sum(local_yy, lane, warp, warp_count, partial);
  }

  float gamma = epsilon;
  if (active_count > 0) {
    if (use_geometric_scaling) {
      gamma = sqrt(ss / yy);
    } else {
      const float newest_rho = rho_buffer[newest_history * batchsize + batch];
      gamma = 1.0f / (newest_rho * yy);
    }
  }
  if (stable_mode && (gamma <= 0.0f || isinf(gamma) || isnan(gamma))) {
    gamma = epsilon;
  }
  gamma = gamma < 0.0f ? 0.0f : gamma;  // relu：负数归零，NaN 保留
  for (int item = 0; item < items_per_thread; ++item) {
    const int variable = int(tid) + item * int(block_dim);
    if (variable < v_dim) {
      work[item] *= gamma;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);  // alpha_buffer 写完再读

  // 第二轮：最旧 -> 最新。
  int physical_history = oldest_history;
  for (int history_offset = 0; history_offset < active_count; ++history_offset) {
    const int logical_history = first_active_logical + history_offset;
    const int history_offset_base = physical_history * batchsize * v_dim + batch_offset;
    float local_dot = 0.0f;
    for (int item = 0; item < items_per_thread; ++item) {
      const int variable = int(tid) + item * int(block_dim);
      if (variable < v_dim) {
        local_dot = fma(work[item], y_buffer[history_offset_base + variable], local_dot);
      }
    }
    const float history_dot = group_sum(local_dot, lane, warp, warp_count, partial);
    const float rho = rho_buffer[physical_history * batchsize + batch];
    const float beta = history_dot * rho;
    const float coefficient = alpha_buffer[logical_history] - beta;
    for (int item = 0; item < items_per_thread; ++item) {
      const int variable = int(tid) + item * int(block_dim);
      if (variable < v_dim) {
        work[item] = fma(coefficient, s_buffer[history_offset_base + variable], work[item]);
      }
    }
    ++physical_history;
    if (physical_history == history_m) {
      physical_history = 0;
    }
  }

  float direction_scale = 1.0f;
  if (scale_step) {
    float local_scale = 0.0f;
    for (int item = 0; item < items_per_thread; ++item) {
      const int variable = int(tid) + item * int(block_dim);
      if (variable < v_dim) {
        const float ratio = fabs(work[item]) / optimization_step_max[variable];
        local_scale = local_scale > ratio ? local_scale : ratio;
      }
    }
    direction_scale = group_max(local_scale, lane, warp, warp_count, partial);
    direction_scale = direction_scale > 1.0f ? direction_scale : 1.0f;
  }

  for (int item = 0; item < items_per_thread; ++item) {
    const int variable = int(tid) + item * int(block_dim);
    if (variable < v_dim) {
      step_vec[batch_offset + variable] = -work[item] / direction_scale;
    }
  }

  if (tid == 0 && pair_valid) {
    int next_head = head + 1;
    if (next_head == history_m) {
      next_head = 0;
    }
    history_head[batch] = next_head;
    history_count[batch] = active_count;
  }
  // write_candidates 按 grid-stride 读 step_vec：每个线程读自己刚写的变量
  // （items_per_thread == 1 时），多 item 时跨线程，需要先同步。
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  write_candidates(q, step_vec, candidate_scales, candidate_beta, candidates, batch, tid,
                   block_dim, v_dim, candidate_count);
}

// 对应 kernel_line_search<float, N, MODE, SingleVariablePerThread, Backtracking>。
kernel void line_search(
    device float* best_cost [[buffer(0)]],
    device float* best_action [[buffer(1)]],
    device int* best_iteration [[buffer(2)]],
    device int* current_iteration [[buffer(3)]],
    device uchar* converged_global [[buffer(4)]],
    device float* exploration_cost [[buffer(5)]],
    device float* exploration_action [[buffer(6)]],
    device float* exploration_gradient [[buffer(7)]],
    device int* exploration_idx [[buffer(8)]],
    device float* selected_cost [[buffer(9)]],
    device float* selected_action [[buffer(10)]],
    device float* selected_gradient [[buffer(11)]],
    device int* selected_idx [[buffer(12)]],
    device const float* search_cost [[buffer(13)]],
    device const float* search_action [[buffer(14)]],
    device const float* search_gradient [[buffer(15)]],
    device const float* step_direction [[buffer(16)]],
    device const float* search_magnitudes [[buffer(17)]],
    device int* line_search_index [[buffer(18)]],
    device int* line_search_status [[buffer(19)]],
    device uchar* curvature_update_valid [[buffer(20)]],
    device float* beta [[buffer(21)]],
    constant int& convergence_iteration [[buffer(22)]],
    constant float& cost_delta_threshold [[buffer(23)]],
    constant float& cost_relative_threshold [[buffer(24)]],
    constant float& armijo_threshold_c_1 [[buffer(25)]],
    constant float& curvature_threshold_c_2 [[buffer(26)]],
    constant int& packed [[buffer(27)]],  // bit0 strong_wolfe, bit1 approx_wolfe, bit2 backtracking, bits 3.. n_linesearch
    constant int& opt_dim [[buffer(28)]],
    constant int& batchsize [[buffer(29)]],
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint block_dim [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {
  if (int(batch) >= batchsize) {
    return;
  }
  const bool strong_wolfe = (packed & 1) != 0;
  const bool approx_wolfe = (packed & 2) != 0;
  const bool backtracking = (packed & 4) != 0;
  const int n_linesearch = packed >> 3;
  const uint warp_count = block_dim / 32;

  threadgroup float partial[MAX_WARPS];
  threadgroup float directional_derivative[32];
  threadgroup bool candidate_armijo[32];
  threadgroup bool candidate_wolfe[32];
  threadgroup int idx_shared_selected;
  threadgroup int idx_shared_exploration;
  threadgroup bool update_best_shared;

  const int batch_step_offset = int(batch) * opt_dim;
  const int batch_search_offset = int(batch) * n_linesearch * opt_dim;

  float local_baseline_dot = 0.0f;
  for (int variable = int(tid); variable < opt_dim; variable += int(block_dim)) {
    local_baseline_dot = fma(exploration_gradient[batch_step_offset + variable],
                             step_direction[batch_step_offset + variable], local_baseline_dot);
  }
  const float baseline_directional_derivative =
      group_sum(local_baseline_dot, lane, warp, warp_count, partial);
  for (int candidate = 0; candidate < n_linesearch; ++candidate) {
    const int candidate_offset = batch_search_offset + candidate * opt_dim;
    float local_dot = 0.0f;
    for (int variable = int(tid); variable < opt_dim; variable += int(block_dim)) {
      local_dot = fma(search_gradient[candidate_offset + variable],
                      step_direction[batch_step_offset + variable], local_dot);
    }
    const float dot = group_sum(local_dot, lane, warp, warp_count, partial);
    if (tid == 0) {
      directional_derivative[candidate] = dot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float baseline_cost_value = exploration_cost[batch];
  if (int(tid) < n_linesearch) {
    float alpha = search_magnitudes[tid];
    if (backtracking) {
      alpha *= beta[batch];
    }
    const float candidate_cost = search_cost[int(batch) * n_linesearch + int(tid)];
    const float dd = directional_derivative[tid];
    bool armijo = candidate_cost <=
        baseline_cost_value + armijo_threshold_c_1 * alpha * baseline_directional_derivative;
    if (backtracking) {
      armijo = armijo && isfinite(candidate_cost) && isfinite(dd) &&
          isfinite(baseline_directional_derivative) &&
          baseline_directional_derivative < 0.0f && candidate_cost < baseline_cost_value;
    }
    bool wolfe;
    if (strong_wolfe) {
      wolfe = armijo && fabs(dd) <= curvature_threshold_c_2 * fabs(baseline_directional_derivative);
    } else {
      wolfe = armijo && dd >= curvature_threshold_c_2 * baseline_directional_derivative;
    }
    candidate_armijo[tid] = armijo;
    candidate_wolfe[tid] = wolfe;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    // 对应 31 - __clz(ballot)：取满足条件的最大下标。
    int wolfe_id = -1;
    int armijo_id = -1;
    for (int candidate = n_linesearch - 1; candidate >= 0; --candidate) {
      if (wolfe_id < 0 && candidate_wolfe[candidate]) {
        wolfe_id = candidate;
      }
      if (armijo_id < 0 && candidate_armijo[candidate]) {
        armijo_id = candidate;
      }
    }
    const bool has_wolfe = wolfe_id >= 0;
    const bool has_armijo = armijo_id >= 0;
    int selected_id = has_wolfe ? wolfe_id : -1;
    int exploration_id = -1;
    if (strong_wolfe) {
      exploration_id = selected_id;
    } else if (has_wolfe) {
      exploration_id = wolfe_id;
    } else if (has_armijo) {
      exploration_id = armijo_id;
    } else if (approx_wolfe && !backtracking) {
      exploration_id = n_linesearch > 1 ? 1 : 0;
    }
    if (backtracking) {
      selected_id = exploration_id;
    }
    const int status = (backtracking && exploration_id < 0) ? STATUS_BACKTRACK :
        has_wolfe ? STATUS_WOLFE :
        (has_armijo ? STATUS_ARMIJO : (exploration_id >= 0 ? STATUS_FALLBACK : STATUS_BASELINE));
    curvature_update_valid[batch] = exploration_id >= 0 ? 1 : 0;
    if (backtracking) {
      beta[batch] = exploration_id < 0 ? beta[batch] * BACKTRACK_FACTOR : 1.0f;
    }
    idx_shared_selected = selected_id;
    idx_shared_exploration = exploration_id;
    line_search_index[batch] = exploration_id;
    line_search_status[batch] = status;

    const int scale_offset = int(batch) * n_linesearch;
    const float exploration_cost_value =
        exploration_id >= 0 ? search_cost[scale_offset + exploration_id] : baseline_cost_value;
    const float selected_cost_value =
        selected_id >= 0 ? search_cost[scale_offset + selected_id] : baseline_cost_value;
    exploration_cost[batch] = exploration_cost_value;
    selected_cost[batch] = selected_cost_value;

    const int local_current_iteration = current_iteration[batch] + 1;
    int local_best_iteration = best_iteration[batch];
    const float best = best_cost[batch];
    const float cost_delta = best - selected_cost_value;
    const float cost_relative = cost_delta / (best + FP32_PRECISION);
    const bool update_best =
        cost_delta > cost_delta_threshold && cost_relative > cost_relative_threshold;
    local_best_iteration = update_best ? local_current_iteration : local_best_iteration;
    const bool converged = local_best_iteration + convergence_iteration < local_current_iteration;
    update_best_shared = update_best;
    current_iteration[batch] = local_current_iteration;
    best_iteration[batch] = local_best_iteration;
    converged_global[batch] = converged ? 1 : 0;
    if (update_best) {
      best_cost[batch] = selected_cost_value;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int local_exploration_id = idx_shared_exploration;
  const int local_selected_id = idx_shared_selected;
  const bool update_best = update_best_shared;
  for (int variable = int(tid); variable < opt_dim; variable += int(block_dim)) {
    const int output_offset = batch_step_offset + variable;
    if (local_selected_id >= 0) {
      const int candidate_offset = batch_search_offset + local_selected_id * opt_dim + variable;
      const float action_value = search_action[candidate_offset];
      const float gradient_value = search_gradient[candidate_offset];
      exploration_action[output_offset] = action_value;
      exploration_gradient[output_offset] = gradient_value;
      selected_action[output_offset] = action_value;
      selected_gradient[output_offset] = gradient_value;
      if (update_best) {
        best_action[output_offset] = action_value;
      }
    } else {
      const float baseline_action_value = exploration_action[output_offset];
      const float baseline_gradient_value = exploration_gradient[output_offset];
      selected_action[output_offset] = baseline_action_value;
      selected_gradient[output_offset] = baseline_gradient_value;
      if (update_best) {
        best_action[output_offset] = baseline_action_value;
      }
      if (local_exploration_id >= 0) {
        const int exploration_offset =
            batch_search_offset + local_exploration_id * opt_dim + variable;
        exploration_action[output_offset] = search_action[exploration_offset];
        exploration_gradient[output_offset] = search_gradient[exploration_offset];
      }
    }
  }
  if (int(tid) < n_linesearch) {
    exploration_idx[int(batch) * n_linesearch + int(tid)] = local_exploration_id;
    selected_idx[int(batch) * n_linesearch + int(tid)] = local_selected_id;
  }
}
"""


def _library():
    """编译（或取缓存的）优化器 kernel 库，并确认 simdgroup 宽度为 32。"""
    library = metal.load_library("optimization", MSL_SOURCE)
    width = library.lbfgs_step.thread_execution_width
    if width != _SIMD_WIDTH:
        raise RuntimeError(f"Metal simdgroup 宽度为 {width}，归约树按 32 写，无法对齐")
    return library


def _check(tensor: torch.Tensor, name: str, dtype: torch.dtype | tuple[torch.dtype, ...]) -> None:
    """mps 设备、指定 dtype、连续内存；不满足直接抛错。"""
    dtypes = dtype if isinstance(dtype, tuple) else (dtype,)
    if tensor.device.type != "mps":
        raise RuntimeError(f"Metal kernel 需要 mps 张量，{name} 在 {tensor.device}")
    if tensor.dtype not in dtypes:
        raise RuntimeError(f"Metal kernel 需要 {name} 为 {dtypes}，实际 {tensor.dtype}")
    if not tensor.is_contiguous():
        raise RuntimeError(
            f"Metal kernel 需要 {name} 连续（原地写回），实际 stride {tensor.stride()}"
        )


def _lbfgs_launch_shape(v_dim: int) -> tuple[int, int]:
    """复刻上游 ``LBFGSLaunchCfg.calculate_items_and_threads``：返回 ``(每线程变量数, 线程数)``。"""
    if v_dim <= 512:
        items = 1
    elif v_dim <= 1024:
        items = 2
    elif v_dim <= 2048:
        items = 4
    elif v_dim <= 4096:
        items = 8
    else:
        raise RuntimeError(f"Metal L-BFGS kernel 支持 v_dim ≤ 4096，实际 {v_dim}")
    threads = ((v_dim + 32 * items - 1) // (32 * items)) * 32
    return items, threads


def lbfgs_step_metal(
    step_vec: torch.Tensor,
    candidates: torch.Tensor,
    candidate_scales: torch.Tensor,
    candidate_beta: torch.Tensor,
    rho_buffer: torch.Tensor,
    y_buffer: torch.Tensor,
    s_buffer: torch.Tensor,
    q: torch.Tensor,
    grad_q: torch.Tensor,
    x_0: torch.Tensor,
    grad_0: torch.Tensor,
    history_head: torch.Tensor,
    history_count: torch.Tensor,
    epsilon: float,
    batch_size: int,
    history_m: int,
    v_dim: int,
    stable_mode: bool,
    use_shared_buffers: bool,
    use_geometric_scaling: bool,
    optimization_step_max: torch.Tensor,
    scale_step: bool,
    curvature_update_valid: torch.Tensor,
    line_search_status: torch.Tensor,
) -> list[torch.Tensor]:
    """Metal 版 ``launch_lbfgs_step``：一次派发完成候选对提交、two-loop、限幅与候选写入。

    语义见 ``torch_ref.optimization.launch_lbfgs_step`` 的 docstring；``use_shared_buffers``
    是 CUDA 的 shared memory 开关，这里忽略。所有张量须在 mps 上、fp32（整型游标 int32、
    ``curvature_update_valid`` bool/uint8、``line_search_status`` int32）且连续。

    Returns:
        ``[step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]``。
    """
    del use_shared_buffers
    if history_m > MAX_HISTORY:
        raise RuntimeError(f"Metal L-BFGS kernel 支持 history_m ≤ {MAX_HISTORY}，实际 {history_m}")
    for name, tensor in (
        ("step_vec", step_vec),
        ("candidates", candidates),
        ("candidate_scales", candidate_scales),
        ("candidate_beta", candidate_beta),
        ("rho_buffer", rho_buffer),
        ("y_buffer", y_buffer),
        ("s_buffer", s_buffer),
        ("q", q),
        ("grad_q", grad_q),
        ("x_0", x_0),
        ("grad_0", grad_0),
        ("optimization_step_max", optimization_step_max),
    ):
        _check(tensor, name, torch.float32)
    _check(history_head, "history_head", torch.int32)
    _check(history_count, "history_count", torch.int32)
    _check(curvature_update_valid, "curvature_update_valid", (torch.bool, torch.uint8))
    _check(line_search_status, "line_search_status", torch.int32)
    candidate_count = candidate_scales.numel()
    if candidates.numel() != batch_size * candidate_count * v_dim:
        raise RuntimeError(
            f"candidates 元素数 {candidates.numel()} 与 B×P×D = "
            f"{batch_size}×{candidate_count}×{v_dim} 不符"
        )
    items, threads = _lbfgs_launch_shape(v_dim)
    flags = int(stable_mode) | (int(use_geometric_scaling) << 1) | (int(scale_step) << 2)
    _library().lbfgs_step(
        step_vec,
        candidates,
        candidate_scales,
        candidate_beta,
        rho_buffer,
        y_buffer,
        s_buffer,
        q,
        grad_q,
        x_0,
        grad_0,
        history_head,
        history_count,
        optimization_step_max,
        curvature_update_valid,
        line_search_status,
        float(epsilon),
        int(batch_size),
        int(history_m),
        int(v_dim),
        int(candidate_count),
        int(items),
        flags,
        threads=batch_size * threads,
        group_size=threads,
    )
    call_counts["lbfgs_step"] += 1
    return [step_vec, rho_buffer, y_buffer, s_buffer, x_0, grad_0]


def line_search_metal(
    best_cost: torch.Tensor,
    best_action: torch.Tensor,
    best_iteration: torch.Tensor,
    current_iteration: torch.Tensor,
    converged_global: torch.Tensor,
    convergence_iteration: int,
    cost_delta_threshold: float,
    cost_relative_threshold: float,
    exploration_cost: torch.Tensor,
    exploration_action: torch.Tensor,
    exploration_gradient: torch.Tensor,
    exploration_idx: torch.Tensor,
    selected_cost: torch.Tensor,
    selected_action: torch.Tensor,
    selected_gradient: torch.Tensor,
    selected_idx: torch.Tensor,
    search_cost: torch.Tensor,
    search_action: torch.Tensor,
    search_gradient: torch.Tensor,
    step_direction: torch.Tensor,
    search_magnitudes: torch.Tensor,
    line_search_index: torch.Tensor,
    line_search_status: torch.Tensor,
    curvature_update_valid: torch.Tensor,
    armijo_threshold_c_1: float,
    curvature_threshold_c_2: float,
    strong_wolfe: bool,
    approx_wolfe: bool,
    n_linesearch: int,
    opt_dim: int,
    batchsize: int,
    backtracking: bool,
    beta: torch.Tensor,
) -> None:
    """Metal 版 ``launch_line_search``：一次派发完成方向导数、Wolfe 选择与状态更新。

    语义见 ``torch_ref.optimization.launch_line_search`` 的 docstring。``n_linesearch`` ≤ 32。
    所有张量须在 mps 上、fp32 / int32 / bool(uint8) 且连续。
    """
    if n_linesearch < 1 or n_linesearch > MAX_LINESEARCH:
        raise RuntimeError(f"Metal 线搜索 kernel 支持 1 ≤ n_linesearch ≤ 32，实际 {n_linesearch}")
    for name, tensor in (
        ("best_cost", best_cost),
        ("best_action", best_action),
        ("exploration_cost", exploration_cost),
        ("exploration_action", exploration_action),
        ("exploration_gradient", exploration_gradient),
        ("selected_cost", selected_cost),
        ("selected_action", selected_action),
        ("selected_gradient", selected_gradient),
        ("search_cost", search_cost),
        ("search_action", search_action),
        ("search_gradient", search_gradient),
        ("step_direction", step_direction),
        ("search_magnitudes", search_magnitudes),
        ("beta", beta),
    ):
        _check(tensor, name, torch.float32)
    for name, tensor in (
        ("best_iteration", best_iteration),
        ("current_iteration", current_iteration),
        ("exploration_idx", exploration_idx),
        ("selected_idx", selected_idx),
        ("line_search_index", line_search_index),
        ("line_search_status", line_search_status),
    ):
        _check(tensor, name, torch.int32)
    _check(converged_global, "converged_global", (torch.uint8, torch.bool))
    _check(curvature_update_valid, "curvature_update_valid", (torch.bool, torch.uint8))
    threads = min(((opt_dim + 31) // 32) * 32, MAX_THREADS)
    packed = int(strong_wolfe) | (int(approx_wolfe) << 1) | (int(backtracking) << 2)
    packed |= int(n_linesearch) << 3
    _library().line_search(
        best_cost,
        best_action,
        best_iteration,
        current_iteration,
        converged_global,
        exploration_cost,
        exploration_action,
        exploration_gradient,
        exploration_idx,
        selected_cost,
        selected_action,
        selected_gradient,
        selected_idx,
        search_cost,
        search_action,
        search_gradient,
        step_direction,
        search_magnitudes,
        line_search_index,
        line_search_status,
        curvature_update_valid,
        beta,
        int(convergence_iteration),
        float(cost_delta_threshold),
        float(cost_relative_threshold),
        float(armijo_threshold_c_1),
        float(curvature_threshold_c_2),
        packed,
        int(opt_dim),
        int(batchsize),
        threads=batchsize * threads,
        group_size=threads,
    )
    call_counts["line_search"] += 1
