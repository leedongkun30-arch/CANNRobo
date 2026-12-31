# SPDX-License-Identifier: Apache-2.0
"""正运动学 / 球体 / 雅可比 / link-wrench 反向的 Metal 自定义 kernel（仅 mps 分派）。

两个 kernel 是上游 ``kernels/kinematics/*.cuh`` 的直译，**每线程一个 batch 项，沿链串行**：

- ``kinematics_forward``（``kinematics_forward_kernel.cuh`` + ``kinematics_forward_helper.cuh``）：
  逐 link 算局部变换 ``F_l @ J_l(q)``（固定 / 平移 / 旋转，mimic 经 ``joint_offset_map`` 的
  ``scale * q + offset``），左乘父 link 的累积变换写进 ``global_cumul_mat``；随后按开关写碰撞球体
  （多 env 时按 ``env_query_idx[b // horizon]`` 选配置）、工具位姿（四元数四分支 + 归一化、
  ``w >= 0``）、质心、几何雅可比（CSR 行 ``t * n_joints + j`` 的各 link 贡献依次累加）。
  ``launch_kinematics_forward`` / ``_forward_spheres`` / ``_forward_spheres_jacobian`` 共用它。
- ``kinematics_link_wrench_backward``（``kinematics_backward_kernel.cuh``）：球体 / 工具位姿 /
  质心的余切折算成各 link 的世界系 wrench（上游放 shared memory，这里放每线程一段 scratch），
  再对每个关节按 ``joint_link_influence_words`` 的 bitmask 从低位到高位累加子树 wrench 并投影到
  关节轴。上游用 ``atomicAdd``（顺序不定），这里按球体 / 工具下标顺序累加，结果确定。

拓扑表（``joint_map_type`` / ``joint_map`` / ``link_map`` / ``tool_frame_map`` /
``link_sphere_map`` / CSR / influence bitmask）打包成一块 int32 buffer，``fixed_transform`` /
``joint_offset_map`` / ``link_masses_com`` 打包成一块 fp32 buffer；int 表的前 16 项是表头
（link / 关节 / 工具 / 球体个数与各段偏移），MSL 里不硬编码任何机器人常数。打包结果经
:func:`cannrobo.backends.torch_ref._math.static_cache` 按源张量身份缓存，稳态下没有主机同步；
打包时顺带检查下标范围（kernel 里越界读写不会报错）。

数值：fp32；``#pragma METAL fp math_mode(safe)`` 关掉快速数学；累加链**不**写 ``fma``
（算式与 torch 实现逐项相同）：把乘加链全部换成显式 ``fma`` 的版本实测对 golden 并不更近
——franka v7/v8b/v10 上最大 误差/容差 两者都是 forward 0.04、jacobian 0.03、wrench 0.42，
wrench 的平均 RMS 误差不带 ``fma`` 1.9e-6、带 ``fma`` 2.2e-6（torch 实现 4.0e-6）。启动次数记在 :data:`LAUNCH_COUNTS`；环境变量
``CANNROBO_METAL_KINEMATICS=0`` 关闭分派（回到 torch 实现做 A/B）。编译、打包校验或启动失败
直接抛异常，不静默回退。
"""

from __future__ import annotations

import os

import torch

from cannrobo.backends.torch_ref._math import static_cache
from cannrobo.metal import is_available, load_library

#: 每个 kernel 的启动次数（``forward`` / ``wrench_backward``），只用于观测。
LAUNCH_COUNTS: dict[str, int] = {"forward": 0, "wrench_backward": 0}

#: int 表表头长度；各项含义见 :func:`_pack_tables`。
_HEADER = 16

_FLAG_SPHERES = 1
_FLAG_COM = 2
_FLAG_JACOBIAN = 4
_FLAG_ADDEND = 2  # 反向 kernel：有 ``grad_spheres_addend``


def is_enabled() -> bool:
    """Metal 运动学 kernel 是否可用且未被 ``CANNROBO_METAL_KINEMATICS=0`` 关闭。"""
    return os.getenv("CANNROBO_METAL_KINEMATICS", "1") != "0" and is_available()


def should_dispatch(tensor: torch.Tensor) -> bool:
    """``tensor`` 在 mps 上且 Metal 运动学 kernel 可用时返回 True。"""
    return tensor.device.type == "mps" and is_enabled()


MSL_SOURCE = r"""
#pragma METAL fp math_mode(safe)
#include <metal_stdlib>
using namespace metal;

// int 表表头（与 Python 侧 _pack_tables 一致）。
constant constexpr int H_LINKS = 0;
constant constexpr int H_JOINTS = 1;
constant constexpr int H_TOOLS = 2;
constant constexpr int H_SPHERES = 3;
constant constexpr int H_JTYPE = 4;
constant constexpr int H_JMAP = 5;
constant constexpr int H_PARENT = 6;
constant constexpr int H_TOOL_MAP = 7;
constant constexpr int H_SPHERE_LINK = 8;
constant constexpr int H_CSR_OFFSETS = 9;
constant constexpr int H_CSR_DATA = 10;
constant constexpr int H_INFLUENCE = 11;
constant constexpr int H_WORDS = 12;
constant constexpr int H_F_FIXED = 13;
constant constexpr int H_F_JOFFSET = 14;
constant constexpr int H_F_MASS = 15;

constant constexpr int X_PRISM = 0;
constant constexpr int Y_PRISM = 1;
constant constexpr int Z_PRISM = 2;
constant constexpr int X_ROT = 3;
constant constexpr int Z_ROT = 5;

inline float3 cross3(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

inline float dot3(float3 a, float3 b) {
    return (a.x * b.x + a.y * b.y) + a.z * b.z;
}

// R @ p + t，求和顺序 ((r0 p0 + r1 p1) + r2 p2) + t。
inline float3 transform_point(const device float* m, float3 p) {
    return float3(
        ((m[0] * p.x + m[1] * p.y) + m[2] * p.z) + m[3],
        ((m[4] * p.x + m[5] * p.y) + m[6] * p.z) + m[7],
        ((m[8] * p.x + m[9] * p.y) + m[10] * p.z) + m[11]);
}

inline float3 mat_column(const device float* m, int col) {
    return float3(m[col], m[4 + col], m[8 + col]);
}

// 旋转矩阵 -> 四元数 wxyz（q.x=w, q.y=x, q.z=y, q.w=z），上游 quaternion_from_rotation_matrix
// 的四分支 + quaternion_normalize（w 翻成非负）。
inline float4 quat_from_matrix(const device float* m) {
    const float t00 = m[0], t01 = m[1], t02 = m[2];
    const float t10 = m[4], t11 = m[5], t12 = m[6];
    const float t20 = m[8], t21 = m[9], t22 = m[10];
    float n;
    float4 q;
    if (t22 < 0.0f) {
        if (t00 > t11) {
            n = ((1.0f + t00) - t11) - t22;
            q = float4(t21 - t12, n, t01 + t10, t20 + t02);
        } else {
            n = ((1.0f - t00) + t11) - t22;
            q = float4(t02 - t20, t01 + t10, n, t12 + t21);
        }
    } else {
        if (t00 < -t11) {
            n = ((1.0f - t00) - t11) + t22;
            q = float4(t10 - t01, t20 + t02, t12 + t21, n);
        } else {
            n = ((1.0f + t00) + t11) + t22;
            q = float4(-n, t12 - t21, t20 - t02, t01 - t10);
        }
    }
    q = q * (0.5f * rsqrt(max(n, FLT_MIN)));
    float inv_len = rsqrt(((q.x * q.x + q.y * q.y) + q.z * q.z) + q.w * q.w);
    if (q.x < 0.0f) {
        inv_len = -inv_len;
    }
    return q * inv_len;
}

kernel void kinematics_forward(
    device float* link_pos [[buffer(0)]],
    device float* link_quat [[buffer(1)]],
    device float* out_spheres [[buffer(2)]],
    device float* out_com [[buffer(3)]],
    device float* out_jacobian [[buffer(4)]],
    device float* cumul_mat [[buffer(5)]],
    device const float* joint_vec [[buffer(6)]],
    device const float* robot_spheres [[buffer(7)]],
    device const int* env_query_idx [[buffer(8)]],
    device const int* itab [[buffer(9)]],
    device const float* ftab [[buffer(10)]],
    constant uint& batch_size [[buffer(11)]],
    constant uint& horizon [[buffer(12)]],
    constant uint& num_envs [[buffer(13)]],
    constant uint& sphere_out_stride [[buffer(14)]],
    constant uint& sphere_cfg_stride [[buffer(15)]],
    constant uint& flags [[buffer(16)]],
    uint b [[thread_position_in_grid]])
{
    if (b >= batch_size) {
        return;
    }
    const int L = itab[H_LINKS];
    const int J = itab[H_JOINTS];
    const int T = itab[H_TOOLS];
    const int S = itab[H_SPHERES];
    const device int* jtype = itab + itab[H_JTYPE];
    const device int* jmap = itab + itab[H_JMAP];
    const device int* parent = itab + itab[H_PARENT];
    const device int* tool_map = itab + itab[H_TOOL_MAP];
    const device float* fixed = ftab + itab[H_F_FIXED];
    const device float* joffset = ftab + itab[H_F_JOFFSET];

    device float* C = cumul_mat + b * uint(L) * 12u;
    const device float* q = joint_vec + b * uint(J);

    // 根 link 直接取 fixed_transform[0]（上游 load_base_transform_halfwarp）。
    for (int i = 0; i < 12; i++) {
        C[i] = fixed[i];
    }
    for (int l = 1; l < L; l++) {
        const device float* F = fixed + l * 12;
        float3 c0 = float3(F[0], F[4], F[8]);
        float3 c1 = float3(F[1], F[5], F[9]);
        float3 c2 = float3(F[2], F[6], F[10]);
        float3 c3 = float3(F[3], F[7], F[11]);
        const int jt = jtype[l];
        if (jt >= X_PRISM) {
            const float angle = joffset[2 * l] * q[jmap[l]] + joffset[2 * l + 1];
            if (jt <= Z_PRISM) {
                const float3 axis = jt == X_PRISM ? c0 : (jt == Y_PRISM ? c1 : c2);
                c3 = c3 + angle * axis;
            } else {
                const float s = sin(angle);
                const float c = cos(angle);
                const float3 f0 = c0, f1 = c1, f2 = c2;
                if (jt == X_ROT) {
                    c1 = f1 * c + s * f2;
                    c2 = f2 * c - s * f1;
                } else if (jt == Z_ROT) {
                    c0 = f0 * c + s * f1;
                    c1 = f1 * c - s * f0;
                } else {
                    c0 = f0 * c - s * f2;
                    c2 = f2 * c + s * f0;
                }
            }
        }
        const device float* P = C + parent[l] * 12;
        device float* O = C + l * 12;
        for (int r = 0; r < 3; r++) {
            const float p0 = P[r * 4], p1 = P[r * 4 + 1], p2 = P[r * 4 + 2], p3 = P[r * 4 + 3];
            O[r * 4] = (p0 * c0.x + p1 * c0.y) + p2 * c0.z;
            O[r * 4 + 1] = (p0 * c1.x + p1 * c1.y) + p2 * c1.z;
            O[r * 4 + 2] = (p0 * c2.x + p1 * c2.y) + p2 * c2.z;
            O[r * 4 + 3] = ((p0 * c3.x + p1 * c3.y) + p2 * c3.z) + p3;
        }
    }

    if ((flags & 1u) != 0u && S > 0) {
        const device int* sphere_link = itab + itab[H_SPHERE_LINK];
        const uint env = num_envs > 1u ? uint(env_query_idx[b / horizon]) : 0u;
        const device float* cfg = robot_spheres + env * sphere_cfg_stride * 4u;
        device float* out = out_spheres + b * sphere_out_stride * 4u;
        for (int s = 0; s < S; s++) {
            const float3 p = transform_point(
                C + sphere_link[s] * 12, float3(cfg[s * 4], cfg[s * 4 + 1], cfg[s * 4 + 2]));
            out[s * 4] = p.x;
            out[s * 4 + 1] = p.y;
            out[s * 4 + 2] = p.z;
            out[s * 4 + 3] = cfg[s * 4 + 3];
        }
    }

    for (int t = 0; t < T; t++) {
        const device float* M = C + tool_map[t] * 12;
        const float4 quat = quat_from_matrix(M);
        device float* qo = link_quat + (b * uint(T) + uint(t)) * 4u;
        device float* po = link_pos + (b * uint(T) + uint(t)) * 3u;
        qo[0] = quat.x;
        qo[1] = quat.y;
        qo[2] = quat.z;
        qo[3] = quat.w;
        po[0] = M[3];
        po[1] = M[7];
        po[2] = M[11];
    }

    if ((flags & 2u) != 0u) {
        const device float* masses = ftab + itab[H_F_MASS];
        float3 weighted = float3(0.0f);
        float total = 0.0f;
        for (int l = 0; l < L; l++) {
            const float mass = masses[l * 4 + 3];
            if (mass > 0.0f) {
                const float3 p = transform_point(
                    C + l * 12, float3(masses[l * 4], masses[l * 4 + 1], masses[l * 4 + 2]));
                weighted += mass * p;
                total += mass;
            }
        }
        device float* co = out_com + b * 4u;
        if (total > 0.0f) {
            co[0] = weighted.x / total;
            co[1] = weighted.y / total;
            co[2] = weighted.z / total;
        } else {
            co[0] = 0.0f;
            co[1] = 0.0f;
            co[2] = 0.0f;
        }
        co[3] = total;
    }

    if ((flags & 4u) != 0u) {
        const device int* csr_offsets = itab + itab[H_CSR_OFFSETS];
        const device int* csr_data = itab + itab[H_CSR_DATA];
        for (int t = 0; t < T; t++) {
            const device float* E = C + tool_map[t] * 12;
            const float3 ee_pos = float3(E[3], E[7], E[11]);
            device float* jac = out_jacobian + (b * uint(T) + uint(t)) * 6u * uint(J);
            for (int j = 0; j < J; j++) {
                float3 lin = float3(0.0f);
                float3 ang = float3(0.0f);
                const int row = t * J + j;
                for (int k = csr_offsets[row]; k < csr_offsets[row + 1]; k++) {
                    const int link = csr_data[k];
                    const int jt = jtype[link];
                    if (jt < X_PRISM) {
                        continue;
                    }
                    const device float* M = C + link * 12;
                    const float scale = joffset[2 * link];
                    if (jt >= X_ROT) {
                        const float3 axis = scale * mat_column(M, jt - X_ROT);
                        lin += cross3(axis, ee_pos - float3(M[3], M[7], M[11]));
                        ang += axis;
                    } else {
                        lin += scale * mat_column(M, jt);
                    }
                }
                jac[j] = lin.x;
                jac[J + j] = lin.y;
                jac[2 * J + j] = lin.z;
                jac[3 * J + j] = ang.x;
                jac[4 * J + j] = ang.y;
                jac[5 * J + j] = ang.z;
            }
        }
    }
}

kernel void kinematics_link_wrench_backward(
    device float* grad_out [[buffer(0)]],
    device float* wrench [[buffer(1)]],
    device const float* grad_pos [[buffer(2)]],
    device const float* grad_quat [[buffer(3)]],
    device const float* grad_spheres [[buffer(4)]],
    device const float* grad_spheres_addend [[buffer(5)]],
    device const float* grad_com [[buffer(6)]],
    device const float* batch_com [[buffer(7)]],
    device const float* cumul_mat [[buffer(8)]],
    device const float* robot_spheres [[buffer(9)]],
    device const int* env_query_idx [[buffer(10)]],
    device const int* itab [[buffer(11)]],
    device const float* ftab [[buffer(12)]],
    constant uint& batch_size [[buffer(13)]],
    constant uint& horizon [[buffer(14)]],
    constant uint& num_envs [[buffer(15)]],
    constant uint& sphere_grad_stride [[buffer(16)]],
    constant uint& sphere_cfg_stride [[buffer(17)]],
    constant uint& flags [[buffer(18)]],
    uint b [[thread_position_in_grid]])
{
    if (b >= batch_size) {
        return;
    }
    const int L = itab[H_LINKS];
    const int J = itab[H_JOINTS];
    const int T = itab[H_TOOLS];
    const int S = itab[H_SPHERES];
    const int words = itab[H_WORDS];
    const device int* jtype = itab + itab[H_JTYPE];
    const device int* tool_map = itab + itab[H_TOOL_MAP];
    const device int* csr_offsets = itab + itab[H_CSR_OFFSETS];
    const device int* csr_data = itab + itab[H_CSR_DATA];
    const device int* influence = itab + itab[H_INFLUENCE];
    const device float* joffset = ftab + itab[H_F_JOFFSET];

    const device float* C = cumul_mat + b * uint(L) * 12u;
    // 每个 link 6 个 float：moment(0..2)、force(3..5)。
    device float* W = wrench + b * uint(L) * 6u;
    for (int i = 0; i < L * 6; i++) {
        W[i] = 0.0f;
    }

    if (S > 0) {
        const device int* sphere_link = itab + itab[H_SPHERE_LINK];
        const uint env = num_envs > 1u ? uint(env_query_idx[b / horizon]) : 0u;
        const device float* cfg = robot_spheres + env * sphere_cfg_stride * 4u;
        const device float* g = grad_spheres + b * sphere_grad_stride * 4u;
        const device float* ga = grad_spheres_addend + b * sphere_grad_stride * 4u;
        const bool has_addend = (flags & 2u) != 0u;
        for (int s = 0; s < S; s++) {
            float3 force = float3(g[s * 4], g[s * 4 + 1], g[s * 4 + 2]);
            if (has_addend) {
                force += float3(ga[s * 4], ga[s * 4 + 1], ga[s * 4 + 2]);
            }
            if (force.x == 0.0f && force.y == 0.0f && force.z == 0.0f) {
                continue;
            }
            const int link = sphere_link[s];
            const float3 p = transform_point(
                C + link * 12, float3(cfg[s * 4], cfg[s * 4 + 1], cfg[s * 4 + 2]));
            const float3 moment = cross3(p, force);
            device float* w = W + link * 6;
            w[0] += moment.x;
            w[1] += moment.y;
            w[2] += moment.z;
            w[3] += force.x;
            w[4] += force.y;
            w[5] += force.z;
        }
    }

    for (int t = 0; t < T; t++) {
        const device float* gp = grad_pos + (b * uint(T) + uint(t)) * 3u;
        const device float* gq = grad_quat + (b * uint(T) + uint(t)) * 4u;
        const float3 force = float3(gp[0], gp[1], gp[2]);
        const float dw = gq[0], dx = gq[1], dy = gq[2], dz = gq[3];
        if (force.x == 0.0f && force.y == 0.0f && force.z == 0.0f &&
            dw == 0.0f && dx == 0.0f && dy == 0.0f && dz == 0.0f) {
            continue;
        }
        const int link = tool_map[t];
        const device float* M = C + link * 12;
        const float4 quat = quat_from_matrix(M);
        const float qw = quat.x, qx = quat.y, qy = quat.z, qz = quat.w;
        // 左扰动：四元数余切 -> 世界系角余切（上游 quaternion_cotangent_to_angular_cotangent）。
        const float3 angular = 0.5f * float3(
            ((-qx * dw + qw * dx) - qz * dy) + qy * dz,
            ((-qy * dw + qz * dx) + qw * dy) - qx * dz,
            ((-qz * dw - qy * dx) + qx * dy) + qw * dz);
        const float3 moment = cross3(float3(M[3], M[7], M[11]), force) + angular;
        device float* w = W + link * 6;
        w[0] += moment.x;
        w[1] += moment.y;
        w[2] += moment.z;
        w[3] += force.x;
        w[4] += force.y;
        w[5] += force.z;
    }

    if ((flags & 1u) != 0u) {
        const device float* masses = ftab + itab[H_F_MASS];
        const float total = batch_com[b * 4u + 3u];
        const float3 gc = float3(grad_com[b * 4u], grad_com[b * 4u + 1u], grad_com[b * 4u + 2u]);
        if (total > 0.0f) {
            for (int l = 0; l < L; l++) {
                const float mass = masses[l * 4 + 3];
                if (mass <= 0.0f) {
                    continue;
                }
                const float3 force = (mass / total) * gc;
                const float3 p = transform_point(
                    C + l * 12, float3(masses[l * 4], masses[l * 4 + 1], masses[l * 4 + 2]));
                const float3 moment = cross3(p, force);
                device float* w = W + l * 6;
                w[0] += moment.x;
                w[1] += moment.y;
                w[2] += moment.z;
                w[3] += force.x;
                w[4] += force.y;
                w[5] += force.z;
            }
        }
    }

    for (int j = 0; j < J; j++) {
        float joint_gradient = 0.0f;
        for (int k = csr_offsets[j]; k < csr_offsets[j + 1]; k++) {
            const int link = csr_data[k];
            const int jt = jtype[link];
            if (jt < X_PRISM) {
                continue;
            }
            float3 sub_moment = float3(0.0f);
            float3 sub_force = float3(0.0f);
            for (int word_index = 0; word_index < words; word_index++) {
                uint word = uint(influence[link * words + word_index]);
                while (word != 0u) {
                    const int out_link = word_index * 32 + int(ctz(word));
                    word &= word - 1u;
                    if (out_link >= L) {
                        break;
                    }
                    const device float* w = W + out_link * 6;
                    sub_moment += float3(w[0], w[1], w[2]);
                    sub_force += float3(w[3], w[4], w[5]);
                }
            }
            const device float* M = C + link * 12;
            const float scale = joffset[2 * link];
            if (jt >= X_ROT) {
                const float3 axis = mat_column(M, jt - X_ROT);
                const float3 origin = float3(M[3], M[7], M[11]);
                joint_gradient += scale * dot3(axis, sub_moment - cross3(origin, sub_force));
            } else {
                joint_gradient += scale * dot3(mat_column(M, jt), sub_force);
            }
        }
        grad_out[b * uint(J) + uint(j)] = joint_gradient;
    }
}
"""

#: 按名字缓存的 scratch / 占位 buffer（只增不减）。kernel 在同一命令队列里顺序执行，复用安全。
_SCRATCH: dict[str, torch.Tensor] = {}


def _scratch(name: str, numel: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """至少 ``numel`` 个元素的缓存 buffer（内容未初始化，kernel 自己清零 / 不读）。"""
    buf = _SCRATCH.get(name)
    if buf is None or buf.numel() < numel:
        buf = torch.empty(max(numel, 1), device=device, dtype=dtype)
        _SCRATCH[name] = buf
    return buf


def _f32(tensor: torch.Tensor, name: str, numel: int | None = None) -> torch.Tensor:
    """fp32、mps、连续的只读输入；``numel`` 给定时元素数不足直接抛错（kernel 不查越界）。"""
    if tensor.dtype != torch.float32:
        raise TypeError(f"Metal 运动学 kernel 只支持 fp32，{name} 是 {tensor.dtype}")
    if tensor.device.type != "mps":
        raise RuntimeError(f"Metal 运动学 kernel 需要 mps 张量，{name} 在 {tensor.device}")
    if numel is not None and tensor.numel() < numel:
        raise ValueError(f"{name} 元素数 {tensor.numel()} 小于 kernel 需要的 {numel}")
    if tensor.numel() == 0:
        return _scratch("empty_f32", 1, tensor.device, torch.float32)
    return tensor if tensor.is_contiguous() else tensor.contiguous()


class _Outputs:
    """把调用方的输出缓冲整理成 kernel 可直接写的连续张量，非连续的在 ``finish`` 时拷回。"""

    def __init__(self) -> None:
        self._copy_back: list[tuple[torch.Tensor, torch.Tensor]] = []

    def add(self, buffer: torch.Tensor, name: str, numel: int) -> torch.Tensor:
        """登记一个会被写的输出缓冲，返回交给 kernel 的张量。"""
        if buffer.dtype != torch.float32:
            raise TypeError(f"Metal 运动学 kernel 只支持 fp32，{name} 是 {buffer.dtype}")
        if buffer.device.type != "mps":
            raise RuntimeError(f"Metal 运动学 kernel 需要 mps 张量，{name} 在 {buffer.device}")
        if buffer.numel() < numel:
            raise ValueError(f"{name} 元素数 {buffer.numel()} 小于 kernel 要写的 {numel}")
        if buffer.is_contiguous():
            return buffer
        target = buffer.contiguous()  # 带着旧内容拷出来：kernel 只写其中一部分时其余保持
        self._copy_back.append((buffer, target))
        return target

    def finish(self) -> None:
        for buffer, target in self._copy_back:
            buffer.copy_(target)


def _env_index(env_query_idx: torch.Tensor, num_envs: int, batch_size: int, horizon: int):
    """``num_envs > 1`` 时返回 int32 连续的 ``env_query_idx``，否则返回占位 buffer。"""
    if num_envs <= 1:
        return _scratch("empty_i32", 1, torch.device("mps"), torch.int32)
    needed = (batch_size - 1) // horizon + 1
    if env_query_idx.numel() < needed:
        raise ValueError(f"env_query_idx 长 {env_query_idx.numel()}，需要至少 {needed}")
    if env_query_idx.dtype != torch.int32:
        env_query_idx = env_query_idx.to(torch.int32)
    return env_query_idx if env_query_idx.is_contiguous() else env_query_idx.contiguous()


def _cpu_ints(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu", torch.int32).reshape(-1)


def _check_range(values: torch.Tensor, low: int, high: int, name: str) -> None:
    """下标表的取值必须落在 ``[low, high)``；kernel 里越界不会报错，所以在打包时查。"""
    if values.numel() and (int(values.min()) < low or int(values.max()) >= high):
        raise ValueError(
            f"{name} 取值范围 [{int(values.min())}, {int(values.max())}] 超出 [{low}, {high})"
        )


def _pack_tables(
    device: torch.device,
    *,
    num_links: int,
    n_joints: int,
    joint_map_type: torch.Tensor,
    joint_offset_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    joint_map: torch.Tensor | None = None,
    link_map: torch.Tensor | None = None,
    fixed_transform: torch.Tensor | None = None,
    link_sphere_map: torch.Tensor | None = None,
    link_masses_com: torch.Tensor | None = None,
    csr: tuple[torch.Tensor, torch.Tensor, int, bool] | None = None,
    influence_words: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把拓扑表打包成 ``(int32 表, fp32 表)``，两个 kernel 共用同一种布局。

    int 表：表头 16 项 ``[L, J, T, S, 各 int 段偏移 ×8, influence 每行字数, fp32 段偏移 ×3]``，
    其后依次是 ``joint_map_type``、``joint_map``、``link_map``、``tool_frame_map``、
    ``link_sphere_map``、CSR ``offsets``、CSR ``data``、influence bitmask（缺省的段长度为 0）。
    fp32 表：``fixed_transform (12L)``、``joint_offset_map (2L)``、``link_masses_com (4L)``。

    Args:
        csr: ``(data, offsets, 行数, single_link_special)``；``single_link_special`` 且
            ``data`` 长度恰为行数时按上游 ``SingleLinkPerJoint`` 直接用 ``data[j]``。
    """
    jtype = _cpu_ints(joint_map_type)
    if jtype.numel() != num_links:
        raise ValueError(f"joint_map_type 长 {jtype.numel()}，与 link 数 {num_links} 不符")
    _check_range(jtype, -1, 6, "joint_map_type")
    movable = jtype >= 0
    tool_map = _cpu_ints(tool_frame_map)
    _check_range(tool_map, 0, num_links, "tool_frame_map")

    empty = torch.zeros(0, dtype=torch.int32)
    jmap = parent = sphere_link = csr_offsets = csr_data = influence = empty
    words = 0
    if joint_map is not None:
        jmap = _cpu_ints(joint_map)
        if jmap.numel() != num_links:
            raise ValueError(f"joint_map 长 {jmap.numel()}，与 link 数 {num_links} 不符")
        _check_range(jmap[movable], 0, n_joints, "joint_map（非固定 link）")
    if link_map is not None:
        parent = _cpu_ints(link_map)
        if parent.numel() != num_links:
            raise ValueError(f"link_map 长 {parent.numel()}，与 link 数 {num_links} 不符")
        if num_links > 1 and bool((parent[1:] >= torch.arange(1, num_links)).any()):
            raise ValueError("link_map 必须满足 link_map[l] < l（拓扑序）")
        _check_range(parent, 0, num_links, "link_map")
    if link_sphere_map is not None:
        sphere_link = _cpu_ints(link_sphere_map)
        _check_range(sphere_link, 0, num_links, "link_sphere_map")
    if csr is not None:
        data, offsets, num_rows, single_link_special = csr
        csr_data = _cpu_ints(data)
        if single_link_special and csr_data.numel() == num_rows:
            csr_offsets = torch.arange(num_rows + 1, dtype=torch.int32)
        else:
            csr_offsets = _cpu_ints(offsets)[: num_rows + 1]
        if csr_offsets.numel() != num_rows + 1:
            raise ValueError(f"CSR offsets 长 {csr_offsets.numel()}，需要 {num_rows + 1}")
        if bool((csr_offsets[1:] < csr_offsets[:-1]).any()):
            raise ValueError("CSR offsets 必须单调不减")
        _check_range(csr_offsets, 0, csr_data.numel() + 1, "CSR offsets")
        _check_range(csr_data, 0, num_links, "CSR data")
    if influence_words is not None:
        influence = _cpu_ints(influence_words)
        words = influence.numel() // num_links
        if words * num_links != influence.numel() or words * 32 < num_links:
            raise ValueError(
                f"joint_link_influence_words 元素数 {influence.numel()} 与 link 数 {num_links} 不符"
            )

    sections = [jtype, jmap, parent, tool_map, sphere_link, csr_offsets, csr_data, influence]
    offsets_out = []
    cursor = _HEADER
    for section in sections:
        offsets_out.append(cursor)
        cursor += section.numel()

    def _floats(tensor: torch.Tensor | None, numel: int, name: str) -> torch.Tensor:
        if tensor is None:
            return torch.zeros(numel, dtype=torch.float32)
        if tensor.dtype != torch.float32:
            raise TypeError(f"Metal 运动学 kernel 只支持 fp32，{name} 是 {tensor.dtype}")
        flat = tensor.detach().to("cpu").reshape(-1)
        if flat.numel() != numel:
            raise ValueError(f"{name} 元素数 {flat.numel()}，需要 {numel}")
        return flat

    fixed = _floats(fixed_transform, num_links * 12, "fixed_transform")
    joffset = _floats(joint_offset_map, num_links * 2, "joint_offset_map")
    masses = _floats(link_masses_com, num_links * 4, "link_masses_com")
    header = torch.tensor(
        [
            num_links,
            n_joints,
            tool_map.numel(),
            sphere_link.numel(),
            *offsets_out,
            words,
            0,
            fixed.numel(),
            fixed.numel() + joffset.numel(),
        ],
        dtype=torch.int32,
    )
    itab = torch.cat([header, *sections]).to(device)
    ftab = torch.cat([fixed, joffset, masses]).to(device)
    return itab, ftab


def kinematics_forward_metal(
    link_pos: torch.Tensor,
    link_quat: torch.Tensor,
    batch_robot_spheres: torch.Tensor | None,
    batch_center_of_mass: torch.Tensor,
    batch_jacobian: torch.Tensor | None,
    global_cumul_mat: torch.Tensor,
    joint_vec: torch.Tensor,
    fixed_transform: torch.Tensor,
    robot_spheres: torch.Tensor | None,
    link_masses_com: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_map: torch.Tensor,
    link_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    link_sphere_map: torch.Tensor | None,
    tool_joint_links_data: torch.Tensor | None,
    tool_joint_links_offsets: torch.Tensor | None,
    joint_offset_map: torch.Tensor,
    env_query_idx: torch.Tensor | None,
    num_envs: int,
    batch_size: int,
    horizon: int,
    n_joints: int,
    num_spheres: int,
    write_global_cumul: bool = True,
    compute_com: bool = False,
) -> None:
    """启动 ``kinematics_forward`` kernel：FK，按需写球体 / 质心 / 雅可比。

    参数语义与 torch_ref 的 ``launch_kinematics_forward_spheres_jacobian`` 相同；
    ``batch_robot_spheres`` / ``robot_spheres`` / ``link_sphere_map`` 为 ``None`` 或
    ``num_spheres == 0`` 时不写球体，``batch_jacobian`` 为 ``None`` 时不写雅可比，
    ``compute_com`` 为 False 时不动 ``batch_center_of_mass``，``write_global_cumul`` 为 False 时
    累积变换写进内部 scratch、不动 ``global_cumul_mat``。
    """
    if batch_size <= 0:
        return
    device = joint_vec.device
    num_links = fixed_transform.shape[0]
    n_tool = tool_frame_map.shape[0]
    with_spheres = num_spheres > 0 and batch_robot_spheres is not None
    with_jacobian = batch_jacobian is not None
    num_spheres = num_spheres if with_spheres else 0

    sources = [fixed_transform, joint_map_type, joint_map, link_map, tool_frame_map]
    sources.append(joint_offset_map)
    if with_spheres:
        sources.append(link_sphere_map)
    if compute_com:
        sources.append(link_masses_com)
    if with_jacobian:
        sources += [tool_joint_links_data, tool_joint_links_offsets]
    itab, ftab = static_cache(
        f"metal_fk:{n_joints}:{num_spheres}:{compute_com}:{with_jacobian}",
        sources,
        lambda: _pack_tables(
            device,
            num_links=num_links,
            n_joints=n_joints,
            joint_map_type=joint_map_type,
            joint_offset_map=joint_offset_map,
            tool_frame_map=tool_frame_map,
            joint_map=joint_map,
            link_map=link_map,
            fixed_transform=fixed_transform,
            link_sphere_map=link_sphere_map[:num_spheres] if with_spheres else None,
            link_masses_com=link_masses_com if compute_com else None,
            csr=(tool_joint_links_data, tool_joint_links_offsets, n_tool * n_joints, False)
            if with_jacobian
            else None,
        ),
    )

    dummy = _scratch("empty_f32", 1, device, torch.float32)
    outputs = _Outputs()
    pos_out = outputs.add(link_pos, "link_pos", batch_size * n_tool * 3) if n_tool else dummy
    quat_out = outputs.add(link_quat, "link_quat", batch_size * n_tool * 4) if n_tool else dummy
    cumul_numel = batch_size * num_links * 12
    if write_global_cumul:
        cumul_out = outputs.add(global_cumul_mat, "global_cumul_mat", cumul_numel)
    else:
        cumul_out = _scratch("cumul", cumul_numel, device, torch.float32)
    flags = 0
    spheres_out = com_out = jac_out = spheres_cfg = dummy
    sphere_out_stride = sphere_cfg_stride = 0
    if with_spheres:
        flags |= _FLAG_SPHERES
        sphere_out_stride = batch_robot_spheres.numel() // (batch_size * 4)
        sphere_cfg_stride = robot_spheres.shape[-2]
        if sphere_out_stride < num_spheres or sphere_cfg_stride < num_spheres:
            raise ValueError(
                f"num_spheres={num_spheres} 超过球体 buffer（输出 {sphere_out_stride}、"
                f"配置 {sphere_cfg_stride}）"
            )
        spheres_out = outputs.add(
            batch_robot_spheres, "batch_robot_spheres", batch_size * sphere_out_stride * 4
        )
        spheres_cfg = _f32(robot_spheres, "robot_spheres", max(num_envs, 1) * sphere_cfg_stride * 4)
    if compute_com:
        flags |= _FLAG_COM
        com_out = outputs.add(batch_center_of_mass, "batch_center_of_mass", batch_size * 4)
    if with_jacobian:
        flags |= _FLAG_JACOBIAN
        jac_numel = batch_size * n_tool * 6 * n_joints
        jac_out = outputs.add(batch_jacobian, "batch_jacobian", jac_numel) if jac_numel else dummy
    env_idx = _env_index(env_query_idx, num_envs if with_spheres else 1, batch_size, horizon)

    library = load_library("kinematics", MSL_SOURCE)
    library.kinematics_forward(
        pos_out,
        quat_out,
        spheres_out,
        com_out,
        jac_out,
        cumul_out,
        _f32(joint_vec, "joint_vec", batch_size * n_joints),
        spheres_cfg,
        env_idx,
        itab,
        ftab,
        batch_size,
        max(horizon, 1),
        num_envs,
        sphere_out_stride,
        sphere_cfg_stride,
        flags,
        threads=batch_size,
    )
    outputs.finish()
    LAUNCH_COUNTS["forward"] += 1


def link_wrench_backward_metal(
    grad_out: torch.Tensor,
    grad_nlinks_pos: torch.Tensor,
    grad_nlinks_quat: torch.Tensor,
    grad_spheres: torch.Tensor,
    grad_center_of_mass: torch.Tensor,
    batch_center_of_mass: torch.Tensor,
    global_cumul_mat: torch.Tensor,
    robot_spheres: torch.Tensor,
    link_masses_com: torch.Tensor,
    joint_map_type: torch.Tensor,
    joint_link_influence_words: torch.Tensor,
    joint_links_data: torch.Tensor,
    joint_links_offsets: torch.Tensor,
    joint_offset_map: torch.Tensor,
    tool_frame_map: torch.Tensor,
    link_sphere_map: torch.Tensor,
    env_query_idx: torch.Tensor,
    batch_size: int,
    horizon: int,
    num_envs: int,
    n_joints: int,
    num_spheres: int,
    compute_com: bool,
    grad_spheres_addend: torch.Tensor | None = None,
) -> None:
    """启动 ``kinematics_link_wrench_backward`` kernel，``grad_out`` 全量覆盖写入。

    参数语义与 torch_ref 的 ``launch_kinematics_link_wrench_backward`` 相同（``backward_threads``
    是 CUDA 启动参数，这里没有）。
    """
    if batch_size <= 0 or n_joints <= 0:
        return
    device = global_cumul_mat.device
    num_links = global_cumul_mat.shape[-3]
    n_tool = tool_frame_map.shape[0]
    num_spheres = max(num_spheres, 0)

    sources = [joint_map_type, joint_offset_map, tool_frame_map, joint_links_data]
    sources += [joint_links_offsets, joint_link_influence_words]
    if num_spheres:
        sources.append(link_sphere_map)
    if compute_com:
        sources.append(link_masses_com)
    itab, ftab = static_cache(
        f"metal_wrench:{num_links}:{n_joints}:{num_spheres}:{compute_com}",
        sources,
        lambda: _pack_tables(
            device,
            num_links=num_links,
            n_joints=n_joints,
            joint_map_type=joint_map_type,
            joint_offset_map=joint_offset_map,
            tool_frame_map=tool_frame_map,
            link_sphere_map=link_sphere_map[:num_spheres] if num_spheres else None,
            link_masses_com=link_masses_com if compute_com else None,
            csr=(joint_links_data, joint_links_offsets, n_joints, True),
            influence_words=joint_link_influence_words,
        ),
    )

    dummy = _scratch("empty_f32", 1, device, torch.float32)
    outputs = _Outputs()
    out = outputs.add(grad_out, "grad_out", batch_size * n_joints)
    flags = 0
    sphere_grad = sphere_addend = spheres_cfg = dummy
    sphere_grad_stride = sphere_cfg_stride = 0
    if num_spheres:
        sphere_grad_stride = grad_spheres.numel() // (batch_size * 4)
        sphere_cfg_stride = robot_spheres.shape[-2]
        if sphere_grad_stride < num_spheres or sphere_cfg_stride < num_spheres:
            raise ValueError(
                f"num_spheres={num_spheres} 超过球体 buffer（梯度 {sphere_grad_stride}、"
                f"配置 {sphere_cfg_stride}）"
            )
        sphere_numel = batch_size * sphere_grad_stride * 4
        sphere_grad = _f32(grad_spheres, "grad_spheres", sphere_numel)
        if grad_spheres_addend is not None:
            flags |= _FLAG_ADDEND
            sphere_addend = _f32(grad_spheres_addend, "grad_spheres_addend", sphere_numel)
        spheres_cfg = _f32(robot_spheres, "robot_spheres", max(num_envs, 1) * sphere_cfg_stride * 4)
    grad_com = batch_com = dummy
    if compute_com:
        flags |= 1
        grad_com = _f32(grad_center_of_mass, "grad_center_of_mass", batch_size * 4)
        batch_com = _f32(batch_center_of_mass, "batch_center_of_mass", batch_size * 4)
    env_idx = _env_index(env_query_idx, num_envs if num_spheres else 1, batch_size, horizon)

    library = load_library("kinematics", MSL_SOURCE)
    library.kinematics_link_wrench_backward(
        out,
        _scratch("wrench", batch_size * num_links * 6, device, torch.float32),
        _f32(grad_nlinks_pos, "grad_nlinks_pos", batch_size * n_tool * 3),
        _f32(grad_nlinks_quat, "grad_nlinks_quat", batch_size * n_tool * 4),
        sphere_grad,
        sphere_addend,
        grad_com,
        batch_com,
        _f32(global_cumul_mat, "global_cumul_mat", batch_size * num_links * 12),
        spheres_cfg,
        env_idx,
        itab,
        ftab,
        batch_size,
        max(horizon, 1),
        num_envs,
        sphere_grad_stride,
        sphere_cfg_stride,
        flags,
        threads=batch_size,
    )
    outputs.finish()
    LAUNCH_COUNTS["wrench_backward"] += 1


__all__ = [
    "LAUNCH_COUNTS",
    "is_enabled",
    "kinematics_forward_metal",
    "link_wrench_backward_metal",
    "should_dispatch",
]
