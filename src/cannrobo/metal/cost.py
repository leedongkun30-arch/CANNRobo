# SPDX-License-Identifier: Apache-2.0
"""位姿代价与 c-space 状态代价的 Metal 自定义 kernel（仅 mps 分派）。

两个 kernel 都是上游 Warp kernel 的直译，每线程一个 ``(batch, horizon, link | dof)`` 元素：

- ``goalset_pose_distance``（``cost/wp_tool_pose.py`` + ``wp_pose_metric.py``）：goalset 维在
  线程内串行取总代价最小的目标（并列取第一个）；``GOAL`` 误差系先把当前位姿变到目标系；
  ``h >= valid_steps[b]`` 或度量迹为 0 的条目写全零；误差四元数 ``w == 0`` 时按 x、y、z 字典序
  定号。四元数存储为 wxyz，公式与 ``warp/native/quat.h`` 逐式对应。
- ``forward_cspace_state``（``cost/wp_cspace_state.py`` + ``warp_bound_util.py``）：五组限的
  收缩与二次罚、``retime`` 乘 ``dt`` 幂、目标项（非末步衰减 × 每关节权重）、L2 正则与能量正则；
  梯度缓冲只在调用方要求时写（与 Warp 的 ``write_state_grad`` / ``write_effort_grad`` 一致）。

Python 包装把前向结果直接写进调用方传入的输出/梯度缓冲，``autograd.Function`` 的反向逻辑
（torch 乘 cotangent）保持不变。所有 buffer 为 fp32 / int32 连续张量；非连续的输出缓冲先写临时
张量再 ``copy_`` 回去。启动次数记在 :data:`LAUNCH_COUNTS`，便于测试与基准确认确实走了 Metal；
环境变量 ``CANNROBO_METAL_COST=0`` 可关闭分派（回到 torch 实现做 A/B）。编译或启动失败直接
抛异常，不静默回退。
"""

from __future__ import annotations

import os

import torch

from cannrobo.metal import is_available, load_library

#: 每个 kernel 的启动次数（``pose`` / ``cspace``），只用于观测。
LAUNCH_COUNTS: dict[str, int] = {"pose": 0, "cspace": 0}


def is_enabled() -> bool:
    """Metal 代价 kernel 是否可用且未被 ``CANNROBO_METAL_COST=0`` 关闭。"""
    return os.getenv("CANNROBO_METAL_COST", "1") != "0" and is_available()


def should_dispatch(tensor: torch.Tensor) -> bool:
    """``tensor`` 在 mps 上且 Metal 代价 kernel 可用时返回 True。"""
    return tensor.device.type == "mps" and is_enabled()


_QUAT_MSL = r"""
#include <metal_stdlib>
using namespace metal;

// 四元数为 wxyz：q.x=w, q.y=x, q.z=y, q.w=z。公式与 warp/native/quat.h 逐式对应。
inline float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + b.x * a.y + a.z * b.w - b.z * a.w,
        a.x * b.z + b.x * a.z + a.w * b.y - b.w * a.y,
        a.x * b.w + b.x * a.w + a.y * b.z - b.y * a.z);
}

inline float4 quat_conj(float4 q) { return float4(q.x, -q.y, -q.z, -q.w); }

inline float3 quat_rotate(float4 q, float3 v) {
    float qw = q.x, qx = q.y, qy = q.z, qz = q.w;
    float c = 2.0f * qw * qw - 1.0f;
    float d = 2.0f * (qx * v.x + qy * v.y + qz * v.z);
    return float3(
        v.x * c + qx * d + (qy * v.z - qz * v.y) * qw * 2.0f,
        v.y * c + qy * d + (qz * v.x - qx * v.z) * qw * 2.0f,
        v.z * c + qz * d + (qx * v.y - qy * v.x) * qw * 2.0f);
}

inline float4 quat_normalize(float4 q) {
    float l = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (l > 0.0f) {
        return q * (1.0f / l);
    }
    return float4(1.0f, 0.0f, 0.0f, 0.0f);
}

inline float3 mat_vec(const device float* m, float3 v) {
    return float3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z);
}

inline float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
"""

_POSE_MSL = (
    _QUAT_MSL
    + r"""
// _canonicalize_error_quaternion：归一化并取最短弧半球；w == 0 时按 x、y、z 字典序定号。
inline float4 canonicalize_error_quaternion(float4 q) {
    q = quat_normalize(q);
    bool flip = q.x < 0.0f;
    if (q.x == 0.0f) {
        if (q.y != 0.0f) {
            flip = q.y < 0.0f;
        } else if (q.z != 0.0f) {
            flip = q.z < 0.0f;
        } else if (q.w != 0.0f) {
            flip = q.w < 0.0f;
        }
    }
    return flip ? -q : q;
}

struct PoseMetric {
    float position_cost;
    float rotation_cost;
    float position_distance;
    float rotation_distance;
    float3 position_gradient;
    float3 rotation_gradient;
};

// compute_quadratic_pose_metric（wp_pose_metric.py）。
inline PoseMetric quadratic_pose_metric(
    float3 current_position, float3 target_position, float4 current_quat, float4 target_quat,
    const device float* position_metric, const device float* rotation_metric,
    float position_tolerance, float rotation_tolerance, float position_weight,
    float rotation_weight)
{
    PoseMetric r;
    float3 delta = current_position - target_position;
    float3 metric_delta = mat_vec(position_metric, delta);
    float pos_d2 = max(dot3(delta, metric_delta), 0.0f);
    r.position_distance = sqrt(pos_d2);
    r.position_cost = 0.5f * position_weight * pos_d2;
    r.position_gradient = position_weight * metric_delta;
    if (r.position_distance <= position_tolerance) {
        r.position_cost = 0.0f;
        r.position_distance = 0.0f;
        r.position_gradient = float3(0.0f);
    }

    r.rotation_cost = 0.0f;
    r.rotation_distance = 0.0f;
    r.rotation_gradient = float3(0.0f);
    float rot_trace = rotation_metric[0] + rotation_metric[4] + rotation_metric[8];
    if (rot_trace > 0.0f && rotation_weight != 0.0f) {
        float4 err = canonicalize_error_quaternion(quat_mul(current_quat, quat_conj(target_quat)));
        float s = err.x;
        float3 v = float3(err.y, err.z, err.w);
        float3 rot_err = 2.0f * v;
        float3 metric_err = mat_vec(rotation_metric, rot_err);
        float rot_d2 = max(dot3(rot_err, metric_err), 0.0f);
        r.rotation_distance = sqrt(rot_d2);
        r.rotation_cost = rotation_weight * rot_d2;
        float3 g = 2.0f * rotation_weight * metric_err;
        // transpose(L) * g，L = [[s, v2, -v1], [-v2, s, v0], [v1, -v0, s]]
        r.rotation_gradient = float3(
            s * g.x + (-v.z) * g.y + v.y * g.z,
            v.z * g.x + s * g.y + (-v.x) * g.z,
            (-v.y) * g.x + v.x * g.y + s * g.z);
        if (r.rotation_distance <= rotation_tolerance) {
            r.rotation_cost = 0.0f;
            r.rotation_distance = 0.0f;
            r.rotation_gradient = float3(0.0f);
        }
    }
    return r;
}

kernel void goalset_pose_distance(
    device const float* current_position [[buffer(0)]],
    device const float* current_quat [[buffer(1)]],
    device const float* goal_position [[buffer(2)]],
    device const float* goal_quat [[buffer(3)]],
    device const int* idxs_goal [[buffer(4)]],
    device const int* valid_steps [[buffer(5)]],
    device const float* position_orientation_weight [[buffer(6)]],
    device const float* position_metric [[buffer(7)]],
    device const float* rotation_metric [[buffer(8)]],
    device const float* pose_tolerance [[buffer(9)]],
    device const int* error_frame [[buffer(10)]],
    device float* out_distance [[buffer(11)]],
    device float* out_position_distance [[buffer(12)]],
    device float* out_rotation_distance [[buffer(13)]],
    device float* out_position_gradient [[buffer(14)]],
    device float* out_rotation_gradient [[buffer(15)]],
    device int* out_goalset_idx [[buffer(16)]],
    constant uint& batch_size [[buffer(17)]],
    constant uint& horizon [[buffer(18)]],
    constant uint& goal_horizon [[buffer(19)]],
    constant uint& num_links [[buffer(20)]],
    constant uint& num_goalset [[buffer(21)]],
    constant int& goal_frame_value [[buffer(22)]],
    uint tid [[thread_position_in_grid]])
{
    uint total = batch_size * horizon * num_links;
    if (tid >= total) {
        return;
    }
    uint batch_index = tid / (horizon * num_links);
    uint horizon_index = (tid - batch_index * horizon * num_links) / num_links;
    uint link_index = tid - batch_index * horizon * num_links - horizon_index * num_links;

    int steps = valid_steps[batch_index];
    uint criteria_index = link_index;
    if (int(horizon_index) < steps - 1) {
        criteria_index = num_links + link_index;
    }
    const device float* pm = position_metric + criteria_index * 9;
    const device float* rm = rotation_metric + criteria_index * 9;
    float metric_trace = pm[0] + pm[4] + pm[8] + rm[0] + rm[4] + rm[8];
    if (metric_trace <= 0.0f || int(horizon_index) >= steps) {
        out_distance[2 * tid] = 0.0f;
        out_distance[2 * tid + 1] = 0.0f;
        out_position_distance[tid] = 0.0f;
        out_rotation_distance[tid] = 0.0f;
        out_position_gradient[3 * tid] = 0.0f;
        out_position_gradient[3 * tid + 1] = 0.0f;
        out_position_gradient[3 * tid + 2] = 0.0f;
        out_rotation_gradient[4 * tid] = 0.0f;
        out_rotation_gradient[4 * tid + 1] = 0.0f;
        out_rotation_gradient[4 * tid + 2] = 0.0f;
        out_rotation_gradient[4 * tid + 3] = 0.0f;
        out_goalset_idx[tid] = 0;
        return;
    }
    float position_tolerance = pose_tolerance[2 * criteria_index];
    float rotation_tolerance = pose_tolerance[2 * criteria_index + 1];
    float position_weight = position_orientation_weight[0];
    float rotation_weight = position_orientation_weight[1];
    int selected_goal_batch = idxs_goal[batch_index];
    bool use_goal_frame = error_frame[link_index] == goal_frame_value;

    float3 cur_p = float3(
        current_position[3 * tid], current_position[3 * tid + 1], current_position[3 * tid + 2]);
    float4 cur_q = float4(
        current_quat[4 * tid], current_quat[4 * tid + 1], current_quat[4 * tid + 2],
        current_quat[4 * tid + 3]);

    float best_cost = -1.0f;
    int best_goal_index = 0;
    PoseMetric best;
    best.position_cost = 0.0f;
    best.rotation_cost = 0.0f;
    best.position_distance = 0.0f;
    best.rotation_distance = 0.0f;
    best.position_gradient = float3(0.0f);
    best.rotation_gradient = float3(0.0f);
    float4 best_goal_q = float4(1.0f, 0.0f, 0.0f, 0.0f);

    uint target_step = goal_horizon > 1 ? horizon_index : 0u;
    uint goal_base = ((uint(selected_goal_batch) * goal_horizon + target_step) * num_links + link_index)
        * num_goalset;
    for (uint goalset_index = 0; goalset_index < num_goalset; ++goalset_index) {
        uint gi = goal_base + goalset_index;
        float3 goal_p = float3(goal_position[3 * gi], goal_position[3 * gi + 1], goal_position[3 * gi + 2]);
        float4 goal_q = float4(
            goal_quat[4 * gi], goal_quat[4 * gi + 1], goal_quat[4 * gi + 2], goal_quat[4 * gi + 3]);

        float3 metric_cur_p = cur_p;
        float4 metric_cur_q = cur_q;
        float3 metric_goal_p = goal_p;
        float4 metric_goal_q = goal_q;
        float4 goal_transform_q = float4(1.0f, 0.0f, 0.0f, 0.0f);
        if (use_goal_frame) {
            // transform_multiply(transform_inverse(goal), current)
            float4 inv_q = quat_conj(goal_q);
            float3 inv_p = -quat_rotate(inv_q, goal_p);
            metric_cur_p = quat_rotate(inv_q, cur_p) + inv_p;
            metric_cur_q = quat_mul(inv_q, cur_q);
            metric_goal_p = float3(0.0f);
            metric_goal_q = float4(1.0f, 0.0f, 0.0f, 0.0f);
            goal_transform_q = goal_q;
        }
        PoseMetric m = quadratic_pose_metric(
            metric_cur_p, metric_goal_p, metric_cur_q, metric_goal_q, pm, rm,
            position_tolerance, rotation_tolerance, position_weight, rotation_weight);
        float total_cost = m.position_cost + m.rotation_cost;
        if (best_cost < 0.0f || total_cost < best_cost) {
            best_cost = total_cost;
            best_goal_index = int(goalset_index);
            best = m;
            best_goal_q = goal_transform_q;
        }
    }

    float3 pos_grad = best.position_gradient;
    float3 rot_grad = best.rotation_gradient;
    if (use_goal_frame) {
        pos_grad = quat_rotate(best_goal_q, pos_grad);
        rot_grad = quat_rotate(best_goal_q, rot_grad);
    }
    // angular_cotangent_to_wxyz_quaternion_cotangent：2 (0, ω) q / (q·q)
    float4 angular = float4(0.0f, rot_grad.x, rot_grad.y, rot_grad.z);
    float qq = cur_q.y * cur_q.y + cur_q.z * cur_q.z + cur_q.w * cur_q.w + cur_q.x * cur_q.x;
    float4 quat_grad = (2.0f * quat_mul(angular, cur_q)) / qq;

    out_distance[2 * tid] = best.position_cost;
    out_distance[2 * tid + 1] = best.rotation_cost;
    out_position_distance[tid] = best.position_distance;
    out_rotation_distance[tid] = best.rotation_distance;
    out_position_gradient[3 * tid] = pos_grad.x;
    out_position_gradient[3 * tid + 1] = pos_grad.y;
    out_position_gradient[3 * tid + 2] = pos_grad.z;
    out_rotation_gradient[4 * tid] = quat_grad.x;
    out_rotation_gradient[4 * tid + 1] = quat_grad.y;
    out_rotation_gradient[4 * tid + 2] = quat_grad.z;
    out_rotation_gradient[4 * tid + 3] = quat_grad.w;
    out_goalset_idx[tid] = best_goal_index;
}
"""
)

_CSPACE_MSL = r"""
#include <metal_stdlib>
using namespace metal;

// shrink_bounds_with_activation_distance
inline void shrink_bounds(thread float& lower, thread float& upper, float eta) {
    float full_range = upper - lower;
    float new_lower = lower + (eta * full_range);
    float new_upper = upper - (eta * full_range);
    lower = new_lower;
    upper = new_upper;
}

// aggregate_squared_l2_regularization
inline void l2_regularization(float value, float weight, thread float& cost, thread float& gradient) {
    float w_v = weight * value;
    cost += 0.5f * w_v * value;
    gradient += w_v;
}

// aggregate_bound_cost
inline void bound_cost(
    float value, float lower, float upper, float weight, thread float& cost, thread float& gradient)
{
    float delta = 0.0f;
    if (value < lower) {
        delta = value - lower;
    } else if (value > upper) {
        delta = value - upper;
    } else {
        return;
    }
    l2_regularization(delta, weight, cost, gradient);
}

kernel void forward_cspace_state(
    device const float* pos [[buffer(0)]],
    device const float* vel [[buffer(1)]],
    device const float* acc [[buffer(2)]],
    device const float* jerk [[buffer(3)]],
    device const float* effort [[buffer(4)]],
    device const float* state_dt [[buffer(5)]],
    device const float* target_joint_position [[buffer(6)]],
    device const int* idxs_target_joint_position [[buffer(7)]],
    device const float* p_b [[buffer(8)]],
    device const float* v_b [[buffer(9)]],
    device const float* a_b [[buffer(10)]],
    device const float* j_b [[buffer(11)]],
    device const float* effort_b [[buffer(12)]],
    device const float* weight [[buffer(13)]],
    device const float* activation_distance [[buffer(14)]],
    device const float* squared_l2_regularization_weights [[buffer(15)]],
    device const float* cspace_target_weight [[buffer(16)]],
    device const float* cspace_non_terminal_weight_factor [[buffer(17)]],
    device const float* cspace_target_dof_weight [[buffer(18)]],
    device float* out_cost [[buffer(19)]],
    device float* out_grad_p [[buffer(20)]],
    device float* out_grad_v [[buffer(21)]],
    device float* out_grad_a [[buffer(22)]],
    device float* out_grad_j [[buffer(23)]],
    device float* out_grad_tau [[buffer(24)]],
    constant uint& batch_size [[buffer(25)]],
    constant uint& horizon [[buffer(26)]],
    constant uint& dof [[buffer(27)]],
    constant uint& num_targets [[buffer(28)]],
    constant uint& flags [[buffer(29)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= batch_size * horizon * dof) {
        return;
    }
    const bool compute_effort = (flags & 1u) != 0u;
    const bool write_state_grad = (flags & 2u) != 0u;
    const bool write_effort_grad = (flags & 4u) != 0u;
    const bool retime_weights = (flags & 8u) != 0u;
    const bool retime_regularization_weights = (flags & 16u) != 0u;

    uint b_id = tid / (horizon * dof);
    uint h_id = (tid - b_id * horizon * dof) / dof;
    uint d_id = tid - (b_id * horizon * dof + h_id * dof);

    float dt = state_dt[b_id];
    float dt_sq = 0.0f;
    float dt_cu = 0.0f;
    if (retime_weights || retime_regularization_weights) {
        dt_sq = dt * dt;
        dt_cu = dt_sq * dt;
    }
    float cspace_target_w = cspace_target_weight[0];
    if (cspace_target_w > 0.0f && h_id < horizon - 1) {
        cspace_target_w *= cspace_non_terminal_weight_factor[0];
    }
    float w_bounds[5];
    float w_reg[5];
    for (uint i = 0; i < 5; ++i) {
        w_bounds[i] = weight[i];
        w_reg[i] = squared_l2_regularization_weights[i];
    }
    if (retime_weights) {
        w_bounds[1] = dt * w_bounds[1];
        w_bounds[2] = dt_sq * w_bounds[2];
        w_bounds[3] = dt_cu * w_bounds[3];
    }
    if (retime_regularization_weights) {
        w_reg[0] = dt * w_reg[0];
        w_reg[1] = dt_sq * w_reg[1];
        w_reg[2] = dt_cu * w_reg[2];
        w_reg[4] = dt * w_reg[4];
    }

    float current_position = pos[tid];
    float current_velocity = vel[tid];
    float current_acceleration = acc[tid];
    float current_jerk = jerk[tid];
    float current_effort = 0.0f;

    float cost_total = 0.0f;
    float gradient_position = 0.0f;
    float gradient_velocity = 0.0f;
    float gradient_acceleration = 0.0f;
    float gradient_jerk = 0.0f;
    float gradient_effort = 0.0f;

    float p_lo = p_b[d_id], p_hi = p_b[dof + d_id];
    float v_lo = v_b[d_id], v_hi = v_b[dof + d_id];
    float a_lo = a_b[d_id], a_hi = a_b[dof + d_id];
    float j_lo = j_b[d_id], j_hi = j_b[dof + d_id];
    shrink_bounds(p_lo, p_hi, activation_distance[0]);
    shrink_bounds(v_lo, v_hi, activation_distance[1]);
    shrink_bounds(a_lo, a_hi, activation_distance[2]);
    shrink_bounds(j_lo, j_hi, activation_distance[3]);

    bound_cost(current_position, p_lo, p_hi, w_bounds[0], cost_total, gradient_position);
    bound_cost(current_velocity, v_lo, v_hi, w_bounds[1], cost_total, gradient_velocity);
    bound_cost(current_acceleration, a_lo, a_hi, w_bounds[2], cost_total, gradient_acceleration);
    bound_cost(current_jerk, j_lo, j_hi, w_bounds[3], cost_total, gradient_jerk);

    if (compute_effort) {
        current_effort = effort[tid];
        if (w_bounds[4] > 0.0f) {
            float e_lo = effort_b[d_id], e_hi = effort_b[dof + d_id];
            shrink_bounds(e_lo, e_hi, activation_distance[4]);
            bound_cost(current_effort, e_lo, e_hi, w_bounds[4], cost_total, gradient_effort);
        }
    }

    if (cspace_target_w > 0.0f) {
        cspace_target_w *= cspace_target_dof_weight[d_id];
        if (cspace_target_w > 0.0f) {
            // 上游只在权重 > 0 时读目标；越界下标在上游是未定义行为，这里钳到合法范围。
            int target_id = idxs_target_joint_position[b_id];
            target_id = clamp(target_id, 0, int(num_targets) - 1);
            float target_position = target_joint_position[uint(target_id) * dof + d_id];
            float error = current_position - target_position;
            cost_total += cspace_target_w * error * error;
            gradient_position += 2.0f * cspace_target_w * error;
        }
    }

    if (w_reg[0] > 0.0f) {
        l2_regularization(current_velocity, w_reg[0], cost_total, gradient_velocity);
    }
    if (w_reg[1] > 0.0f) {
        l2_regularization(current_acceleration, w_reg[1], cost_total, gradient_acceleration);
    }
    if (w_reg[2] > 0.0f) {
        l2_regularization(current_jerk, w_reg[2], cost_total, gradient_jerk);
    }
    if (compute_effort && w_reg[3] > 0.0f) {
        l2_regularization(current_effort, w_reg[3], cost_total, gradient_effort);
    }
    if (compute_effort && w_reg[4] > 0.0f) {
        // aggregate_energy_regularization
        float cost_energy = current_effort * current_velocity * dt;
        cost_total += w_reg[4] * cost_energy * cost_energy;
        gradient_effort += 2.0f * w_reg[4] * cost_energy * current_velocity * dt;
        gradient_velocity += 2.0f * w_reg[4] * cost_energy * current_effort * dt;
    }

    out_cost[tid] = cost_total;
    if (write_state_grad) {
        out_grad_p[tid] = gradient_position;
        out_grad_v[tid] = gradient_velocity;
        out_grad_a[tid] = gradient_acceleration;
        out_grad_j[tid] = gradient_jerk;
    }
    if (write_effort_grad) {
        out_grad_tau[tid] = gradient_effort;
    }
}
"""


def _f32(t: torch.Tensor) -> torch.Tensor:
    """fp32 连续输入；``compile_shader`` 不检查 dtype，必须在这里保证。

    不做 ``detach``：kernel 不进 autograd 图，而 ``detach`` 在 mps 上每个张量多一次派发。
    """
    if t.dtype != torch.float32:
        raise TypeError(f"Metal 代价 kernel 只支持 fp32，收到 {t.dtype}")
    return t.contiguous()


def _i32(t: torch.Tensor) -> torch.Tensor:
    """int32 连续输入（调用方可能传 int64 下标）。"""
    return t.to(torch.int32).contiguous()


class _Outputs:
    """把调用方的输出缓冲整理成 kernel 可直接写的连续张量，非连续的在退出时拷回。"""

    def __init__(self, *buffers: torch.Tensor):
        self.buffers = buffers
        self.targets = [b if b.is_contiguous() else b.contiguous() for b in buffers]

    def finish(self) -> None:
        for buf, target in zip(self.buffers, self.targets):
            if target is not buf:
                buf.copy_(target)


def launch_goalset_pose_distance(
    current_position: torch.Tensor,
    current_quat: torch.Tensor,
    goal_position: torch.Tensor,
    goal_quat: torch.Tensor,
    idxs_goal: torch.Tensor,
    valid_steps: torch.Tensor,
    position_orientation_weight: torch.Tensor,
    position_metric: torch.Tensor,
    rotation_metric: torch.Tensor,
    pose_tolerance: torch.Tensor,
    error_frame: torch.Tensor,
    goal_frame_value: int,
    out_distance: torch.Tensor,
    out_position_distance: torch.Tensor,
    out_rotation_distance: torch.Tensor,
    out_position_gradient: torch.Tensor,
    out_rotation_gradient: torch.Tensor,
    out_goalset_idx: torch.Tensor,
) -> None:
    """启动 ``goalset_pose_distance`` kernel，结果写入六个输出缓冲。

    参数形状与 :func:`cannrobo.warp_ref.pose_metric.goalset_pose_distance` 相同
    （``goal_position`` 为 5 维 ``(g, gh, l, n, 3)``）。``out_goalset_idx`` 必须是 int32。
    """
    b, h, num_links, _ = current_position.shape
    goal_horizon, num_goalset = goal_position.shape[1], goal_position.shape[3]
    if out_goalset_idx.dtype != torch.int32:
        raise TypeError("out_goalset_idx 必须是 int32")
    outputs = _Outputs(
        out_distance,
        out_position_distance,
        out_rotation_distance,
        out_position_gradient,
        out_rotation_gradient,
        out_goalset_idx,
    )
    library = load_library("cost_pose", _POSE_MSL)
    threads = b * h * num_links
    library.goalset_pose_distance(
        _f32(current_position),
        _f32(current_quat),
        _f32(goal_position),
        _f32(goal_quat),
        _i32(idxs_goal),
        _i32(valid_steps),
        _f32(position_orientation_weight),
        _f32(position_metric),
        _f32(rotation_metric),
        _f32(pose_tolerance),
        _i32(error_frame),
        *outputs.targets,
        b,
        h,
        goal_horizon,
        num_links,
        num_goalset,
        int(goal_frame_value),
        threads=threads,
    )
    outputs.finish()
    LAUNCH_COUNTS["pose"] += 1


def launch_cspace_state(
    pos: torch.Tensor,
    vel: torch.Tensor,
    acc: torch.Tensor,
    jerk: torch.Tensor,
    effort: torch.Tensor,
    state_dt: torch.Tensor,
    target_joint_position: torch.Tensor,
    idxs_target_joint_position: torch.Tensor,
    p_b: torch.Tensor,
    v_b: torch.Tensor,
    a_b: torch.Tensor,
    j_b: torch.Tensor,
    effort_b: torch.Tensor,
    weight: torch.Tensor,
    activation_distance: torch.Tensor,
    squared_l2_regularization_weights: torch.Tensor,
    cspace_target_weight: torch.Tensor,
    cspace_non_terminal_weight_factor: torch.Tensor,
    cspace_target_dof_weight: torch.Tensor,
    out_cost: torch.Tensor,
    out_gp: torch.Tensor,
    out_gv: torch.Tensor,
    out_ga: torch.Tensor,
    out_gj: torch.Tensor,
    out_gtau: torch.Tensor,
    *,
    compute_effort: bool,
    write_state_grad: bool,
    write_effort_grad: bool,
    retime_weights: bool,
    retime_regularization_weights: bool,
) -> None:
    """启动 ``forward_cspace_state`` kernel。

    ``pos``/``vel``/``acc``/``jerk``/``effort`` 与六个输出缓冲都是 ``(b, h, dof)``；
    ``write_state_grad`` 为 False 时不写 ``out_gp``..``out_gj``，``write_effort_grad`` 为
    False 时不写 ``out_gtau``（保留调用方缓冲里的旧值，与 Warp 一致）。
    """
    b, h, dof = pos.shape
    num_targets = target_joint_position.numel() // dof
    flags = (
        (1 if compute_effort else 0)
        | (2 if write_state_grad else 0)
        | (4 if write_effort_grad else 0)
        | (8 if retime_weights else 0)
        | (16 if retime_regularization_weights else 0)
    )
    outputs = _Outputs(out_cost, out_gp, out_gv, out_ga, out_gj, out_gtau)
    library = load_library("cost_cspace", _CSPACE_MSL)
    library.forward_cspace_state(
        _f32(pos),
        _f32(vel),
        _f32(acc),
        _f32(jerk),
        _f32(effort),
        _f32(state_dt),
        _f32(target_joint_position),
        _i32(idxs_target_joint_position),
        _f32(p_b),
        _f32(v_b),
        _f32(a_b),
        _f32(j_b),
        _f32(effort_b),
        _f32(weight),
        _f32(activation_distance),
        _f32(squared_l2_regularization_weights),
        _f32(cspace_target_weight),
        _f32(cspace_non_terminal_weight_factor),
        _f32(cspace_target_dof_weight),
        *outputs.targets,
        b,
        h,
        dof,
        num_targets,
        flags,
        threads=b * h * dof,
    )
    outputs.finish()
    LAUNCH_COUNTS["cspace"] += 1


__all__ = [
    "LAUNCH_COUNTS",
    "is_enabled",
    "launch_cspace_state",
    "launch_goalset_pose_distance",
    "should_dispatch",
]
