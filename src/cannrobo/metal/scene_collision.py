# SPDX-License-Identifier: Apache-2.0
"""场景障碍碰撞（离散 / 扫掠）的 Metal 自定义 kernel。

上游 ``wp_collision_kernel.py`` / ``wp_sweep_collision_kernel.py`` 的直译：每个线程负责一个
``(状态, 球)``（扫掠版即一个扫掠段），障碍循环在 kernel 内；每种障碍存储各启动一次，第一种
覆盖写缓冲、之后的存储在代价 > 0 时累加，与上游 ``overwrite_output`` 规则一致。覆盖解析
SDF（长方体、胶囊、圆柱）与三角网格；体素存储只接受**没有启用槽位**的空存储（贡献为零，
``kind = 0``）。

网格分支（``KIND_MESH``）：球心（及扫掠采样点）变到网格局部系后，用
:data:`cannrobo.metal.mesh.MESH_QUERY_MSL` 的 ``mesh_closest`` / ``mesh_sign``（与
``mesh_query_point`` kernel 是同一份 MSL）求最近点与符号，再按 ``mesh_sdf_with_grad`` 的约定得到
SDF 与局部梯度：``max_distance = max(包围盒半对角线, radius + eta)``，无结果返回
``(max_distance, 0, 0, 0)``，有结果 ``sdf = dist · sign``、梯度 ``-(cl - pt) / dist``
（``dist <= 1e-6`` 时为 0）；之后的激活 / 扫掠 / 速度度量 / 写缓冲与解析几何体完全共用。
扫掠的下界剔除走世界 AABB 分离（与胶囊 / 圆柱同一分支，同上游）。

网格缓冲（见 :func:`mesh_buffers`）：一种网格存储里所有网格的扁平缓冲拼成一条 fp32
（占用 kernel 的 ``params`` 槽位）和一条 int32，另有每槽位 16 个 int32 的偏移表
（半对角线按位存进同一张表）。kernel 的缓冲槽位上限是 31（``constant uint&`` 也各占一个）：
扫掠 kernel 现在用 28 个，离散 25 个。拼装本身是纯 torch、和设备无关，所以提到
:mod:`cannrobo.mesh_pack` 给**昇腾的网格碰撞 kernel 共用同一份**
（:mod:`cannrobo.pypto.scene_collision_mesh`）；那边的偏移表逐列相同，只是不读第 12 列
（半对角线另走一条 fp32 形参，因为 SIMT 里没验过位重解释）。

与 :mod:`cannrobo.warp_ref.scene_collision` 的分工：这里只做前向，把加权代价与世界系梯度写进
``CollisionBuffer`` 的 ``distance`` / ``gradient``（布局与上游 kernel 相同：``distance`` 平铺按球，
``sum_distance`` 时前 ``batch * horizon`` 个元素是逐状态求和；``gradient`` 每球 4 个 float，第 4 个
为 0）；反向仍由 autograd.Function 的 ``backward`` 乘 cotangent。

``sum_distance`` 的逐状态求和分两步：碰撞 kernel 把每球代价暂存在 ``gradient[..., 3]``，
``state_sum`` kernel 每线程一个状态按球序累加（确定性，不用原子加），再把暂存位清零。

数值约定：fp32，``#pragma METAL fp math_mode(safe)``（关闭 fast-math 的重结合，
四元数旋转、SDF 与激活函数按 Warp 的展开式逐项计算；网格库另外整库 ``fp contract(off)``，
见 :data:`MESH_SOURCE`），``inf`` 用于 ``env_idx`` 越界的状态。
所有张量参数必须是 mps 上的连续张量（kernel 按 ``storage`` 偏移绑定，不看 stride，所以包装层
不做 ``view``/``reshape``，每次调用只剩 ``detach`` 一次 aten 派发加 kernel 启动）。

输入障碍存储以鸭子类型传入（:class:`cannrobo.warp_ref.scene_collision._ObstacleSet` 的字段）：
``kind``、``max_n``、``num_envs``、``enable`` (uint8)、``count`` (int32)、``layers`` (int32 视图的 uint32
位图)、``inv_pose`` ``(*, 8)``、``world_bounds`` ``(*, 8)``、``params`` ``(*, stride)``（可为 ``None``）；
网格存储另需 ``meshes``（启用槽位 -> TorchMesh）、``mesh_slots``（``count`` 内全部可解析槽位 ->
TorchMesh，含未启用的）与 ``half_diag`` ``(num_envs * max_n,)``。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from cannrobo import mesh_pack
from cannrobo.metal import is_available, load_library
from cannrobo.metal import mesh as metal_mesh

#: kernel 里的存储类型码。
KIND_EMPTY = 0
KIND_CUBOID = 1
KIND_CAPSULE = 2
KIND_CYLINDER = 3
KIND_MESH = 4
#: 网格槽位表每行的 int32 个数：[fp, vabc, abc, lo, hi 在浮点缓冲里的偏移 | coff, cdata, roff,
#: rdata 在 int32 缓冲里的偏移 | g_cell, g_ray, n_valid | half_diag 的 fp32 位模式 | 3 个补齐]。
#: 布局与拼装在 :mod:`cannrobo.mesh_pack`（纯 torch、设备无关，和昇腾侧共用一份）。
MESH_TABLE_STRIDE = mesh_pack.MESH_TABLE_STRIDE
_KIND_OF = {"CuboidData": KIND_CUBOID, "CapsuleData": KIND_CAPSULE, "CylinderData": KIND_CYLINDER}

#: 每线程组线程数。
GROUP_SIZE = 256

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 Metal。
#: ``mesh_geometry_builds`` / ``mesh_table_builds`` 是网格几何缓冲拼接与槽位表的（重）建次数。
STATS: dict[str, int] = {
    "sphere_collision": 0,
    "swept_sphere_collision": 0,
    "state_sum": 0,
    "mesh_geometry_builds": 0,
    "mesh_table_builds": 0,
}

_SOURCE_PREAMBLE = r"""
#include <metal_stdlib>
#pragma METAL fp math_mode(safe)
using namespace metal;
"""

#: 网格库在前言之后追加的两行：整库关掉乘加收缩并打开网格分支。
_SOURCE_MESH_SWITCH = r"""
#pragma METAL fp contract(off)
#define CANNROBO_MESH 1
"""

_SOURCE_BODY = r"""
constant float SDF_EPS = 1.0e-6f;
constant int SWEEP_STEPS = 3;
constant uint KIND_CUBOID = 1;
constant uint KIND_CAPSULE = 2;
constant uint KIND_CYLINDER = 3;
constant uint KIND_MESH = 4;
constant uint MESH_TABLE_STRIDE = 16;

// 一种障碍存储的几何参数。解析几何体：params 每槽位 stride 个 float；网格：params 是拼接后的
// 浮点缓冲，mesh_i 是拼接后的 int32 缓冲，mesh_tab 是每槽位 MESH_TABLE_STRIDE 个 int32 的偏移表。
struct Geom {
    uint kind;
    device const float* params;
    uint stride;
    device const int* mesh_i;
    device const int* mesh_tab;
};

#ifdef CANNROBO_MESH
// 网格 SDF（定义在文件末尾、共用的网格查询片段之后）。
static float4 sdf_mesh(Geom g, uint flat, float3 p, float query_distance);
#endif

// ---------------------------------------------------------------- 四元数 / 位姿（Warp 展开式）
struct InvPose {
    float3 p;
    float qw, qx, qy, qz;
};

inline float3 quat_rotate(float qw, float qx, float qy, float qz, float3 x) {
    float c = 2.0f * qw * qw - 1.0f;
    float d = 2.0f * (qx * x.x + qy * x.y + qz * x.z);
    return float3(
        x.x * c + qx * d + (qy * x.z - qz * x.y) * qw * 2.0f,
        x.y * c + qy * d + (qz * x.x - qx * x.z) * qw * 2.0f,
        x.z * c + qz * d + (qx * x.y - qy * x.x) * qw * 2.0f);
}

inline InvPose load_inv_pose(device const float* inv_pose, uint flat) {
    InvPose t;
    uint o = flat * 8u;
    t.p = float3(inv_pose[o + 0], inv_pose[o + 1], inv_pose[o + 2]);
    t.qw = inv_pose[o + 3];
    t.qx = inv_pose[o + 4];
    t.qy = inv_pose[o + 5];
    t.qz = inv_pose[o + 6];
    return t;
}

// wp.transform_point(inv_t, world)
inline float3 to_local(InvPose t, float3 w) {
    return quat_rotate(t.qw, t.qx, t.qy, t.qz, w) + t.p;
}

// wp.transform_vector(wp.transform_inverse(inv_t), g) == quat_rotate(quat_inverse(q), g)
inline float3 grad_to_world(InvPose t, float3 g) {
    return quat_rotate(t.qw, -t.qx, -t.qy, -t.qz, g);
}

inline float vlength(float3 v) {
    return precise::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

// ---------------------------------------------------------------- 解析 SDF（data_*.py）
inline float4 sdf_cuboid(device const float* params, uint base, float3 p) {
    float hx = params[base + 0] * 0.5f;
    float hy = params[base + 1] * 0.5f;
    float hz = params[base + 2] * 0.5f;
    float qx = fabs(p.x) - hx;
    float qy = fabs(p.y) - hy;
    float qz = fabs(p.z) - hz;
    float cx = max(qx, 0.0f);
    float cy = max(qy, 0.0f);
    float cz = max(qz, 0.0f);
    float outside = precise::sqrt(cx * cx + cy * cy + cz * cz);
    float sdf = outside + min(max(qx, max(qy, qz)), 0.0f);
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (outside > SDF_EPS) {
        float inv = -1.0f / outside;
        gx = cx * inv;
        gy = cy * inv;
        gz = cz * inv;
        if (p.x < 0.0f) gx = -gx;
        if (p.y < 0.0f) gy = -gy;
        if (p.z < 0.0f) gz = -gz;
    } else {
        float mq = max(qx, max(qy, qz));
        if (fabs(qx - mq) < SDF_EPS) {
            gx = -1.0f;
            if (p.x < 0.0f) gx = 1.0f;
        } else if (fabs(qy - mq) < SDF_EPS) {
            gy = -1.0f;
            if (p.y < 0.0f) gy = 1.0f;
        } else {
            gz = -1.0f;
            if (p.z < 0.0f) gz = 1.0f;
        }
    }
    return float4(sdf, gx, gy, gz);
}

inline float4 sdf_capsule(device const float* params, uint base, float3 p) {
    float3 a = float3(params[base + 0], params[base + 1], params[base + 2]);
    float3 axis = float3(params[base + 3], params[base + 4], params[base + 5]);
    float seg_len = params[base + 6];
    float radius = params[base + 7];
    float3 pa = p - a;
    float t = 0.0f;
    if (seg_len > SDF_EPS) {
        t = clamp(pa.x * axis.x + pa.y * axis.y + pa.z * axis.z, 0.0f, seg_len);
    }
    float3 d = float3(pa.x - t * axis.x, pa.y - t * axis.y, pa.z - t * axis.z);
    float dl = vlength(d);
    float sdf = dl - radius;
    if (dl > SDF_EPS) {
        float inv = -1.0f / dl;
        return float4(sdf, d.x * inv, d.y * inv, d.z * inv);
    }
    if (seg_len <= SDF_EPS) return float4(sdf, -1.0f, 0.0f, 0.0f);
    float3 ref = float3(1.0f, 0.0f, 0.0f);
    if (fabs(axis.x) > fabs(axis.y)) ref = float3(0.0f, 1.0f, 0.0f);
    float3 nrm = cross(axis, ref);
    float nl = vlength(nrm);
    if (nl <= SDF_EPS) return float4(sdf, -1.0f, 0.0f, 0.0f);
    nrm = -nrm / nl;
    return float4(sdf, nrm.x, nrm.y, nrm.z);
}

inline float4 sdf_cylinder(device const float* params, uint base, float3 p) {
    float radial = precise::sqrt(p.x * p.x + p.y * p.y);
    float radial_delta = radial - params[base + 0];
    float axial_delta = fabs(p.z) - 0.5f * params[base + 1];
    float out_r = max(radial_delta, 0.0f);
    float out_a = max(axial_delta, 0.0f);
    float outside = precise::sqrt(out_r * out_r + out_a * out_a);
    float sdf = outside + min(max(radial_delta, axial_delta), 0.0f);
    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    if (outside > SDF_EPS) {
        if (out_r > 0.0f && radial > SDF_EPS) {
            float scale = -out_r / (outside * radial);
            gx = scale * p.x;
            gy = scale * p.y;
        }
        if (out_a > 0.0f) {
            gz = -out_a / outside;
            if (p.z < 0.0f) gz = -gz;
        }
    } else if (radial_delta >= axial_delta) {
        if (radial > SDF_EPS) {
            gx = -p.x / radial;
            gy = -p.y / radial;
        } else {
            gx = -1.0f;
        }
    } else {
        gz = -1.0f;
        if (p.z < 0.0f) gz = 1.0f;
    }
    return float4(sdf, gx, gy, gz);
}

// ra = radius + eta：网格查询的 query_distance，解析几何体不用。
inline float4 sdf_with_grad(Geom g, uint flat, float3 p, float ra) {
    uint base = flat * g.stride;
    if (g.kind == KIND_CUBOID) return sdf_cuboid(g.params, base, p);
    if (g.kind == KIND_CAPSULE) return sdf_capsule(g.params, base, p);
    if (g.kind == KIND_CYLINDER) return sdf_cylinder(g.params, base, p);
#ifdef CANNROBO_MESH
    if (g.kind == KIND_MESH) return sdf_mesh(g, flat, p, ra);
#endif
    return float4(INFINITY, 0.0f, 0.0f, 0.0f);
}

// compute_swept_sphere_clearance_lower_bound：长方体按当前点扩张，胶囊 / 圆柱 / 网格按扫掠盒分离。
inline float clearance_lower_bound(uint kind, device const float* world_bounds, uint flat,
                                   float3 cur, float3 smin, float3 smax, float ra, float reach) {
    uint o = flat * 8u;
    float3 c = float3(world_bounds[o + 0], world_bounds[o + 1], world_bounds[o + 2]);
    float3 e = float3(world_bounds[o + 4], world_bounds[o + 5], world_bounds[o + 6]);
    if (kind == KIND_CUBOID) {
        float qr = ra + reach;
        float dx = fabs(cur.x - c.x) - e.x - qr;
        float dy = fabs(cur.y - c.y) - e.y - qr;
        float dz = fabs(cur.z - c.z) - e.z - qr;
        return max(max(dx, dy), max(dz, 0.0f));
    }
    if (smax.x < c.x - e.x) return c.x - e.x - smax.x;
    if (smin.x > c.x + e.x) return smin.x - c.x - e.x;
    if (smax.y < c.y - e.y) return c.y - e.y - smax.y;
    if (smin.y > c.y + e.y) return smin.y - c.y - e.y;
    if (smax.z < c.z - e.z) return c.z - e.z - smax.z;
    if (smin.z > c.z + e.z) return smin.z - c.z - e.z;
    return 0.0f;
}

// ---------------------------------------------------------------- 激活与扫掠（wp_collision_common / sweep kernel）
// compute_activated_sdf_contribution：(cost, 局部梯度)，穿透 <= 0 时为 0。
inline float4 activated(float4 sdf, float ra, float eta) {
    float pen = -sdf.x + ra;
    if (pen <= 0.0f) return float4(0.0f);
    float cost, scale;
    if (pen > eta) {
        cost = pen - 0.5f * eta;
        scale = 1.0f;
    } else {
        cost = 0.5f * pen * pen / eta;
        scale = pen / eta;
    }
    return float4(cost, scale * sdf.y, scale * sdf.z, scale * sdf.w);
}

inline float sweep_jump(float pen, float ra) {
    if (pen > 0.0f) return pen;
    float clearance = -pen;
    if (clearance >= 1000.0f) return ra;
    return max(clearance, ra);
}

inline float4 segment_contribution(Geom g, uint flat, float3 lc, float3 ln, float ra, float eta,
                                   float cur_pen, float4 cur_contrib) {
    float4 c = float4(0.0f);
    float3 seg = ln - lc;
    float half_dist = vlength(seg) * 0.5f;
    if (half_dist > 0.0f) {
        c += cur_contrib;
        float jump = sweep_jump(cur_pen, ra);
        float3 dir = 0.5f / max(half_dist, 0.001f) * seg;
        for (int s = 0; s < SWEEP_STEPS - 1; ++s) {
            if (jump >= half_dist) break;
            float3 pt = lc + jump * dir;
            float4 sd = sdf_with_grad(g, flat, pt, ra);
            float pen = -sd.x + ra;
            c += activated(sd, ra, eta);
            jump += sweep_jump(pen, ra);
        }
    }
    return c;
}

inline float4 swept_contribution(Geom g, uint flat, InvPose t, float3 lc, float3 lp, float3 ln,
                                 bool has_prev, bool has_next, float ra, float eta) {
    float4 cur_sdf = sdf_with_grad(g, flat, lc, ra);
    float cur_pen = -cur_sdf.x + ra;
    float4 contribution = activated(cur_sdf, ra, eta);
    if (has_prev) {
        contribution += segment_contribution(g, flat, lc, lp, ra, eta, cur_pen, contribution);
    }
    if (has_next) {
        float4 cc = activated(cur_sdf, ra, eta);
        contribution += segment_contribution(g, flat, lc, ln, ra, eta, cur_pen, cc);
    }
    if (contribution.x > 0.0f) {
        float3 gw = grad_to_world(t, contribution.yzw);
        return float4(contribution.x, gw.x, gw.y, gw.z);
    }
    return float4(0.0f);
}

// apply_speed_metric_to_contribution
inline float4 speed_metric(float4 c, device const float* spheres, device const float* speed_dt,
                           uint sph, int h_idx, int horizon, uint n) {
    if (h_idx == 0 || h_idx >= horizon - 1 || c.x <= 0.0f) return c;
    uint pi = (sph - n) * 4u;
    uint ci = sph * 4u;
    uint ni = (sph + n) * 4u;
    float3 prev = float3(spheres[pi], spheres[pi + 1], spheres[pi + 2]);
    float3 cur = float3(spheres[ci], spheres[ci + 1], spheres[ci + 2]);
    float3 next = float3(spheres[ni], spheres[ni + 1], spheres[ni + 2]);
    float dt = max(speed_dt[0], 1e-6f);
    float3 vel = 0.5f / dt * (next - prev);
    float speed = vlength(vel);
    if (speed < 1e-3f) return c;
    float3 acc = (1.0f / (dt * dt)) * (prev + next - 2.0f * cur);
    float3 nv = vel / speed;
    float3 curv = acc / (speed * speed);
    float3 g = c.yzw;
    float3 og = g - dot(nv, g) * nv;
    float3 oc = curv - dot(nv, curv) * nv;
    g = speed * (og - c.x * oc);
    return float4(speed * c.x, g.x, g.y, g.z);
}

// 按上游规则写缓冲；sum_distance 时每球代价暂存到 gradient[.., 3]，由 state_sum 收集。
inline void write_output(device float* distance, device float* gradient, uint sph, float4 wc,
                         bool overwrite, bool sum_distance) {
    uint gi = sph * 4u;
    if (sum_distance) {
        gradient[gi + 3] = wc.x;
    } else if (overwrite) {
        distance[sph] = wc.x;
    } else if (wc.x > 0.0f) {
        distance[sph] += wc.x;
    }
    if (overwrite) {
        gradient[gi + 0] = wc.y;
        gradient[gi + 1] = wc.z;
        gradient[gi + 2] = wc.w;
        if (!sum_distance) gradient[gi + 3] = 0.0f;
    } else if (wc.x > 0.0f) {
        gradient[gi + 0] += wc.y;
        gradient[gi + 1] += wc.z;
        gradient[gi + 2] += wc.w;
    }
}

// ---------------------------------------------------------------- kernels
kernel void sphere_collision(
    device const float* spheres,
    device const float* weight,
    device const float* activation,
    device const int* env_query_idx,
    device const uint* mask,
    device const uchar* enable,
    device const int* count,
    device const uint* layers,
    device const float* inv_pose,
    device const float* params,
    device const int* mesh_i,
    device const int* mesh_tab,
    device float* distance,
    device float* gradient,
    constant uint& num_states,
    constant uint& horizon,
    constant uint& num_spheres,
    constant uint& max_n,
    constant uint& num_envs,
    constant uint& kind,
    constant uint& stride,
    constant uint& mask_rows,
    constant uint& use_multi_env,
    constant uint& overwrite,
    constant uint& sum_distance,
    uint tid [[thread_position_in_grid]])
{
    if (tid >= num_states * num_spheres) return;
    uint state = tid / num_spheres;
    uint lane = tid - state * num_spheres;
    int b_idx = int(state / horizon);
    int env = 0;
    if (use_multi_env == 1u) env = env_query_idx[b_idx];
    int mask_env = (mask_rows > 1u) ? env : 0;
    bool valid = env >= 0 && env < int(num_envs) && mask_env >= 0 && mask_env < int(mask_rows);

    float eta = activation[0];
    float w = weight[0];
    uint si = tid * 4u;
    float3 center = float3(spheres[si], spheres[si + 1], spheres[si + 2]);
    float radius = spheres[si + 3];
    float ra = radius + eta;
    float4 contribution = float4(0.0f);
    Geom g = {kind, params, stride, mesh_i, mesh_tab};
    if (radius >= 0.0f && valid) {
        uint sph_mask = mask[uint(mask_env) * num_spheres + lane];
        int n_env = count[env];
        for (uint j = 0; j < max_n; ++j) {
            if (int(j) >= n_env) continue;
            uint flat = uint(env) * max_n + j;
            if (enable[flat] != 1) continue;
            if ((layers[flat] & sph_mask) == 0u) continue;
            InvPose t = load_inv_pose(inv_pose, flat);
            float3 local = to_local(t, center);
            float4 sd = sdf_with_grad(g, flat, local, ra);
            float pen = -sd.x + ra;
            if (pen > 0.0f) {
                float4 a = activated(sd, ra, eta);
                float3 gw = grad_to_world(t, a.yzw);
                contribution += float4(a.x, gw.x, gw.y, gw.z);
            }
        }
    }
    float4 wc = w * contribution;
    if (!valid) wc = float4(INFINITY, 0.0f, 0.0f, 0.0f);
    write_output(distance, gradient, tid, wc, overwrite == 1u, sum_distance == 1u);
}

kernel void swept_sphere_collision(
    device const float* spheres,
    device const float* weight,
    device const float* activation,
    device const float* speed_dt,
    device const int* env_query_idx,
    device const uint* mask,
    device const uchar* enable,
    device const int* count,
    device const uint* layers,
    device const float* inv_pose,
    device const float* world_bounds,
    device const float* params,
    device const int* mesh_i,
    device const int* mesh_tab,
    device float* distance,
    device float* gradient,
    constant uint& num_states,
    constant uint& horizon,
    constant uint& num_spheres,
    constant uint& max_n,
    constant uint& num_envs,
    constant uint& kind,
    constant uint& stride,
    constant uint& mask_rows,
    constant uint& use_multi_env,
    constant uint& overwrite,
    constant uint& sum_distance,
    constant uint& use_speed_metric,
    uint tid [[thread_position_in_grid]])
{
    if (tid >= num_states * num_spheres) return;
    uint state = tid / num_spheres;
    uint lane = tid - state * num_spheres;
    int b_idx = int(state / horizon);
    int h_idx = int(state) - b_idx * int(horizon);
    int env = 0;
    if (use_multi_env == 1u) env = env_query_idx[b_idx];
    int mask_env = (mask_rows > 1u) ? env : 0;
    bool valid = env >= 0 && env < int(num_envs) && mask_env >= 0 && mask_env < int(mask_rows);

    float eta = activation[0];
    uint si = tid * 4u;
    float3 cur = float3(spheres[si], spheres[si + 1], spheres[si + 2]);
    float radius = spheres[si + 3];
    float ra = radius + eta;
    float3 prev = cur;
    float3 next = cur;
    bool has_prev = h_idx > 0;
    bool has_next = h_idx < int(horizon) - 1;
    float reach = 0.0f;
    float3 smin = cur;
    float3 smax = cur;
    if (has_prev) {
        uint pi = (tid - num_spheres) * 4u;
        prev = float3(spheres[pi], spheres[pi + 1], spheres[pi + 2]);
        float3 d = prev - cur;
        reach = 0.5f * max(fabs(d.x), max(fabs(d.y), fabs(d.z)));
        float3 mid = 0.5f * (cur + prev);
        smin = min(smin, mid);
        smax = max(smax, mid);
    }
    if (has_next) {
        uint ni = (tid + num_spheres) * 4u;
        next = float3(spheres[ni], spheres[ni + 1], spheres[ni + 2]);
        float3 d = next - cur;
        float r2 = 0.5f * max(fabs(d.x), max(fabs(d.y), fabs(d.z)));
        reach = max(reach, r2);
        float3 mid = 0.5f * (cur + next);
        smin = min(smin, mid);
        smax = max(smax, mid);
    }
    smin -= float3(ra);
    smax += float3(ra);

    float4 total = float4(0.0f);
    Geom g = {kind, params, stride, mesh_i, mesh_tab};
    if (valid) {
        uint sph_mask = mask[uint(mask_env) * num_spheres + lane];
        int n_env = count[env];
        for (uint j = 0; j < max_n; ++j) {
            if (int(j) >= n_env) continue;
            uint flat = uint(env) * max_n + j;
            if (enable[flat] != 1) continue;
            if ((layers[flat] & sph_mask) == 0u) continue;
            float clearance = clearance_lower_bound(kind, world_bounds, flat, cur, smin, smax, ra, reach);
            if (clearance > 0.0f) continue;
            InvPose t = load_inv_pose(inv_pose, flat);
            float3 lc = to_local(t, cur);
            float3 lp = lc;
            float3 ln = lc;
            if (has_prev) lp = to_local(t, prev);
            if (has_next) ln = to_local(t, next);
            total += swept_contribution(g, flat, t, lc, lp, ln, has_prev, has_next, ra, eta);
        }
    }
    float4 wc = weight[0] * total;
    if (total.x > 0.0f && use_speed_metric == 1u) {
        wc = speed_metric(wc, spheres, speed_dt, tid, h_idx, int(horizon), num_spheres);
    }
    if (radius < 0.0f) wc = float4(0.0f);
    if (!valid) wc = float4(INFINITY, 0.0f, 0.0f, 0.0f);
    write_output(distance, gradient, tid, wc, overwrite == 1u, sum_distance == 1u);
}

// sum_distance：每线程一个状态，按球序累加 gradient[.., 3] 里的暂存代价并清零。
kernel void state_sum(
    device float* distance,
    device float* gradient,
    constant uint& num_states,
    constant uint& num_spheres,
    constant uint& overwrite,
    uint tid [[thread_position_in_grid]])
{
    if (tid >= num_states) return;
    float acc = 0.0f;
    uint base = tid * num_spheres;
    for (uint k = 0; k < num_spheres; ++k) {
        uint gi = (base + k) * 4u + 3u;
        acc += gradient[gi];
        gradient[gi] = 0.0f;
    }
    if (overwrite == 1u) {
        distance[tid] = acc;
    } else {
        distance[tid] += acc;
    }
}
"""

# 网格 SDF：放在共用查询片段之后。
_SOURCE_MESH = r"""
// data_mesh.compute_local_sdf_with_grad / mesh_sdf_with_grad：p 在网格局部系。
static float4 sdf_mesh(Geom g, uint flat, float3 p, float query_distance) {
    device const int* t = g.mesh_tab + MESH_TABLE_STRIDE * flat;
    float max_d = max(as_type<float>(t[12]), query_distance);
    MeshRef m;
    m.fp = g.params + t[0];
    m.vabc = g.params + t[1];
    m.abc = g.params + t[2];
    m.lo = g.params + t[3];
    m.hi = g.params + t[4];
    m.coff = g.mesh_i + t[5];
    m.cdata = g.mesh_i + t[6];
    m.roff = g.mesh_i + t[7];
    m.rdata = g.mesh_i + t[8];
    m.g_cell = uint(t[9]);
    m.g_ray = uint(t[10]);
    m.n_valid = uint(t[11]);
    Best best = {INFINITY, 0u, 0.0f, 0.0f, 0.0f};
    float max_sq = max_d * max_d;
    if (!mesh_closest(m, p.x, p.y, p.z, max_sq, best) || !(best.sq < max_sq)) {
        return float4(max_d, 0.0f, 0.0f, 0.0f);
    }
    device const float* q = m.vabc + 9 * best.idx;
    float dx = (best.u * q[0] + best.v * q[3] + best.w * q[6]) - p.x;
    float dy = (best.u * q[1] + best.v * q[4] + best.w * q[7]) - p.y;
    float dz = (best.u * q[2] + best.v * q[5] + best.w * q[8]) - p.z;
    float dist = precise::sqrt(dx * dx + dy * dy + dz * dz);
    float sdf = dist * mesh_sign(m, p.x, p.y, p.z);
    if (dist > SDF_EPS) {
        return float4(sdf, -dx / dist, -dy / dist, -dz / dist);
    }
    return float4(sdf, 0.0f, 0.0f, 0.0f);
}
"""

#: 解析几何体库的源码（不含网格分支，与加入网格之前的 kernel 数值逐位相同）。
SOURCE = _SOURCE_PREAMBLE + _SOURCE_BODY
#: 网格库的源码：同一份 kernel 代码 + 共用网格查询片段 + 网格 SDF，**整库** ``fp contract(off)``。
#: 实测 ``math_mode(safe)`` 并不关 fma 收缩：只靠片段自带、位于文件后半的 pragma 时，上游 Warp
#: 对照场景里有一个球的最近点落到共边相邻三角形的边上（代价不变、梯度方向差 1e-3，超出容差）；
#: 整库在开头关掉收缩后与 torch 路径一致。所以网格存储单独用这个库，解析几何体仍用
#: :data:`SOURCE`（kernel 代码与加入网格前相同）。
MESH_SOURCE = (
    _SOURCE_PREAMBLE
    + _SOURCE_MESH_SWITCH
    + _SOURCE_BODY
    + metal_mesh.MESH_QUERY_MSL
    + _SOURCE_MESH
)


def _library(kind: int = KIND_EMPTY) -> Any:
    """编译（或取缓存的）场景碰撞 kernel 库：网格存储用网格库，其余用解析几何体库。"""
    if kind == KIND_MESH:
        return load_library("scene_collision_mesh", MESH_SOURCE)
    return load_library("scene_collision", SOURCE)


def storage_supported(obs: Any) -> bool:
    """这种障碍存储能否交给 Metal kernel：解析几何体、网格，或没有任何启用槽位的体素存储。"""
    if obs.kind in _KIND_OF or obs.kind == "MeshData":
        return True
    # 体素：_ObstacleSet 构造时已确认没有启用的障碍。
    return obs.kind == "VoxelData"


#: 几何缓冲拼接器（纯 torch），和昇腾侧共用：见 :mod:`cannrobo.mesh_pack`。
MeshGeometry = mesh_pack.MeshGeometry


def mesh_buffers(obs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """网格存储的 kernel 缓冲 ``(浮点几何, int32 几何, 槽位表)``，缓存在 ``obs`` 上。

    拼装与缓存失效规则见 :func:`cannrobo.mesh_pack.mesh_buffers`；这里只固定 Metal 侧的
    两个参数：每个网格的分段取自 :func:`cannrobo.metal.mesh.buffers`
    （``mesh._metal_buffers``），缓存属性是 ``obs._metal_mesh`` / ``obs._metal_geometry``
    （后者由 ``_obstacle_set`` 在 ``_ObstacleSet`` 重建时交接）。
    """
    return mesh_pack.mesh_buffers(
        obs, metal_mesh.buffers, "_metal_mesh", "_metal_geometry", STATS
    )


def _check(tensor: torch.Tensor, name: str, dtype: torch.dtype) -> torch.Tensor:
    """参数必须是 mps 上该 dtype 的连续张量，否则直接报错（不静默回退）。"""
    if tensor.device.type != "mps":
        raise RuntimeError(
            f"cannrobo.metal.scene_collision: {name} 必须在 mps 上，现在是 {tensor.device}"
        )
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"cannrobo.metal.scene_collision: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.metal.scene_collision: {name} 必须是连续张量")
    return tensor


def _storage_args(obs: Any) -> tuple[Any, ...]:
    """把一种障碍存储整理成 kernel 的缓冲与常量参数。

    网格存储（有启用槽位）：``params`` 槽位放拼接后的浮点几何缓冲，另加 int32 几何缓冲与槽位表；
    其它存储这两个槽位用 ``count`` 占位（kernel 不读）。
    """
    count = _check(obs.count, "count", torch.int32)
    if obs.kind == "MeshData" and obs.meshes:
        kind = KIND_MESH
        params, mesh_i, mesh_tab = mesh_buffers(obs)
        _check(mesh_i, "mesh_i", torch.int32)
        _check(mesh_tab, "mesh_tab", torch.int32)
        stride = 0
    else:
        kind = _KIND_OF.get(obs.kind, KIND_EMPTY)
        params = obs.params if obs.params is not None else obs.inv_pose
        stride = int(params.shape[-1])
        mesh_i = mesh_tab = count
    max_n = int(obs.max_n) if kind != KIND_EMPTY else 0
    return (
        _check(obs.enable, "enable", torch.uint8),
        count,
        _check(obs.layers, "obstacle_layers", torch.int32),
        _check(obs.inv_pose, "inv_pose", torch.float32),
        _check(obs.world_bounds, "world_bounds", torch.float32),
        _check(params, "params", torch.float32),
        mesh_i,
        mesh_tab,
        max_n,
        int(obs.num_envs),
        kind,
        stride,
    )


def _flat(tensor: torch.Tensor, numel: int) -> torch.Tensor:
    """已连续且元素数够时原样返回（不发 ``view`` 派发），否则 ``reshape(-1)``。"""
    if tensor.is_contiguous() and tensor.numel() >= numel:
        return tensor
    return tensor.reshape(-1)


def _common_args(
    query_spheres: torch.Tensor,
    buffer: Any,
    weight: torch.Tensor,
    activation_distance: torch.Tensor,
    env_query_idx: torch.Tensor | None,
    use_multi_env: bool,
    sphere_collision_mask: torch.Tensor,
) -> tuple[Any, ...]:
    """两种 kernel 共用的输入：球、权重、激活距离、env 下标、层位掩码、输出缓冲。

    kernel 只按存储偏移读平铺数据，所以连续张量不做任何 ``view``/``reshape``（每次派发都算
    启动开销）；``uint32`` 的掩码直接按位传入（kernel 参数是 ``uint*``）。
    """
    b, h, n, _ = query_spheres.shape
    spheres = _check(query_spheres.detach(), "query_spheres", torch.float32)
    distance = _check(buffer.distance, "buffer.distance", torch.float32)
    gradient = _check(buffer.gradient, "buffer.gradient", torch.float32)
    if distance.numel() < b * h * n or gradient.numel() < b * h * n * 4:
        raise RuntimeError("cannrobo.metal.scene_collision: CollisionBuffer 比查询球小")
    w = _check(_flat(weight, 1), "weight", torch.float32)
    eta = _check(_flat(activation_distance, 1), "activation_distance", torch.float32)
    mask = sphere_collision_mask
    if mask.dtype not in (torch.uint32, torch.int32):
        raise RuntimeError(
            f"cannrobo.metal.scene_collision: sphere_collision_mask 应为 uint32，现在是 {mask.dtype}"
        )
    mask = _check(mask, "sphere_collision_mask", mask.dtype)
    if mask.numel() % n != 0:
        raise RuntimeError("cannrobo.metal.scene_collision: sphere_collision_mask 与球数不匹配")
    mask_rows = mask.numel() // n
    if use_multi_env:
        env = env_query_idx
        env = env.to(torch.int32) if env.dtype != torch.int32 else env
        env = _check(env, "env_query_idx", torch.int32)
        if env.numel() < b:
            raise RuntimeError("cannrobo.metal.scene_collision: env_query_idx 比 batch 短")
    else:
        env = distance  # 占位：use_multi_env=0 时 kernel 不读
    return spheres, distance, gradient, w, eta, env, mask, mask_rows


def _state_sum(lib: Any, distance, gradient, num_states: int, num_spheres: int, overwrite: bool):
    lib.state_sum(
        distance,
        gradient,
        num_states,
        num_spheres,
        1 if overwrite else 0,
        threads=num_states,
        group_size=min(GROUP_SIZE, num_states),
    )
    STATS["state_sum"] += 1


def sphere_collision_forward(
    query_spheres: torch.Tensor,
    buffer: Any,
    storages: Sequence[Any],
    weight: torch.Tensor,
    activation_distance: torch.Tensor,
    env_query_idx: torch.Tensor | None,
    use_multi_env: bool,
    sum_distance: bool,
    sphere_collision_mask: torch.Tensor,
) -> None:
    """离散碰撞：对每种障碍存储启动一次 ``sphere_collision`` kernel，就地写 ``buffer``。

    Args:
        query_spheres: ``(b, h, n, 4)`` 球心与半径（mps，fp32）。
        buffer: 上游 ``CollisionBuffer``。
        storages: 每种存储的 :class:`_ObstacleSet`（按 ``scene.get_valid_data()`` 顺序，
            第一种覆盖写），每项都须满足 :func:`storage_supported`。
        其余参数与上游 ``SphereObstacleCollision.forward`` 相同。

    Raises:
        RuntimeError: Metal 不可用、输入不在 mps 上或不连续。
    """
    if not is_available():
        raise RuntimeError("cannrobo.metal.scene_collision: Metal 不可用")
    b, h, n, _ = query_spheres.shape
    num_states = b * h
    if num_states * n == 0 or not storages:
        return
    lib = _library()
    spheres, distance, gradient, w, eta, env, mask, mask_rows = _common_args(
        query_spheres,
        buffer,
        weight,
        activation_distance,
        env_query_idx,
        use_multi_env,
        sphere_collision_mask,
    )
    threads = num_states * n
    for idx, obs in enumerate(storages):
        (
            enable,
            count,
            layers,
            inv_pose,
            _bounds,
            params,
            mesh_i,
            mesh_tab,
            max_n,
            num_envs,
            kind,
            stride,
        ) = _storage_args(obs)
        _library(kind).sphere_collision(
            spheres,
            w,
            eta,
            env,
            mask,
            enable,
            count,
            layers,
            inv_pose,
            params,
            mesh_i,
            mesh_tab,
            distance,
            gradient,
            num_states,
            h,
            n,
            max_n,
            num_envs,
            kind,
            stride,
            mask_rows,
            1 if use_multi_env else 0,
            1 if idx == 0 else 0,
            1 if sum_distance else 0,
            threads=threads,
            group_size=min(GROUP_SIZE, threads),
        )
        STATS["sphere_collision"] += 1
        if sum_distance:
            _state_sum(lib, distance, gradient, num_states, n, idx == 0)


def swept_sphere_collision_forward(
    query_spheres: torch.Tensor,
    buffer: Any,
    storages: Sequence[Any],
    weight: torch.Tensor,
    activation_distance: torch.Tensor,
    speed_dt: torch.Tensor,
    enable_speed_metric: bool,
    env_query_idx: torch.Tensor | None,
    use_multi_env: bool,
    sum_distance: bool,
    sphere_collision_mask: torch.Tensor,
) -> None:
    """扫掠碰撞（含速度度量）：对每种障碍存储启动一次 ``swept_sphere_collision`` kernel。

    参数同 :func:`sphere_collision_forward`，另加 ``speed_dt`` ``(1,)`` 与 ``enable_speed_metric``。
    """
    if not is_available():
        raise RuntimeError("cannrobo.metal.scene_collision: Metal 不可用")
    b, h, n, _ = query_spheres.shape
    num_states = b * h
    if num_states * n == 0 or not storages:
        return
    lib = _library()
    spheres, distance, gradient, w, eta, env, mask, mask_rows = _common_args(
        query_spheres,
        buffer,
        weight,
        activation_distance,
        env_query_idx,
        use_multi_env,
        sphere_collision_mask,
    )
    dt = _check(_flat(speed_dt, 1), "speed_dt", torch.float32) if enable_speed_metric else eta
    threads = num_states * n
    for idx, obs in enumerate(storages):
        (
            enable,
            count,
            layers,
            inv_pose,
            bounds,
            params,
            mesh_i,
            mesh_tab,
            max_n,
            num_envs,
            kind,
            stride,
        ) = _storage_args(obs)
        _library(kind).swept_sphere_collision(
            spheres,
            w,
            eta,
            dt,
            env,
            mask,
            enable,
            count,
            layers,
            inv_pose,
            bounds,
            params,
            mesh_i,
            mesh_tab,
            distance,
            gradient,
            num_states,
            h,
            n,
            max_n,
            num_envs,
            kind,
            stride,
            mask_rows,
            1 if use_multi_env else 0,
            1 if idx == 0 else 0,
            1 if sum_distance else 0,
            1 if enable_speed_metric else 0,
            threads=threads,
            group_size=min(GROUP_SIZE, threads),
        )
        STATS["swept_sphere_collision"] += 1
        if sum_distance:
            _state_sum(lib, distance, gradient, num_states, n, idx == 0)


__all__ = [
    "MESH_SOURCE",
    "SOURCE",
    "STATS",
    "MeshGeometry",
    "mesh_buffers",
    "sphere_collision_forward",
    "storage_supported",
    "swept_sphere_collision_forward",
]
