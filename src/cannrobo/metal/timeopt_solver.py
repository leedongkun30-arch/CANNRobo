# SPDX-License-Identifier: Apache-2.0
"""TimeOpt 求解器的 Metal 路径。张量布局和舍入顺序见 torch_ref.timeopt_solver。

分块计算时，每个线程组处理一条轨迹的一个 tile（64 条同支撑区间的记录）。装配、仿射和
步长上界按「记录 × 4 个约束族」分 256 线程。装配和仿射在寄存器里计算每个
线程的贡献，按 32 个 lane 再 8 个 warp 折半相加，只写 16 个部分和。线搜索
用 64 线程各检查一条记录的 8 个候选，直接归约拒绝位，避免广播出候选矩阵。
跨 tile 归约时，每个 warp 负责带状矩阵或右端的一项。每条轨迹最后一组单独
计算有效性或中心化参数。Apple GPU 的 SIMD 组宽为 32，与这里的归约树匹配。

仅处理求解器原有的连续 fp32 / int32 缓冲区。沿用 CANNROBO_METAL_TIMEOPT
总开关，关闭 USE_METAL_SOLVER 可单独对照仍使用 Metal dot4 和 fma 的 torch 路径。
"""

from __future__ import annotations

import torch

from cannrobo.metal import load_library

MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// 与 torch_ref.timeopt_solver._StateOffset 对齐。
enum State {
    SCALE = 0, PRIMAL_STEP = 3, DUAL_STEP = 4, ACCEPTED = 5, VALID = 6, GAP = 9, CENTERING = 10,
    CONTROLS = 16, GRADIENT = 80, PREDICTOR = 144, CORRECTOR = 176, FACTOR = 208, STATE_SIZE = 336
};
enum Kind { JOINT = 0, POSITIVE = 1, DURATION = 2 };

inline float dot4(float4 a, float4 b) {
    float acc = fma(a.x, b.x, a.y * b.y);
    return fma(a.w, b.w, fma(a.z, b.z, acc));
}

inline float4 local4(device const float* s, uint k) {
    return float4(s[k], s[k+1], s[k+2], s[k+3]);
}

// 先 32 → 1，再 8 → 1；两层都按半宽相加，不能换成 simd_sum。
inline void reduce_tile(thread float* v, uint tid, threadgroup float* scratch,
                        bool with_bounds, bool only_bounds) {
    const uint lane = tid % 32, warp = tid / 32;
    for (uint i = 0; i < 16; ++i) {
        bool bound = with_bounds && (i == 8 || i == 9);
        if (only_bounds && !bound) continue;
        float x = v[i];
        for (ushort d = 16; d > 0; d /= 2) {
            float other = simd_shuffle_down(x, d);
            x = bound ? min(x, other) : x + other;
        }
        if (lane == 0) scratch[warp * 16 + i] = x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) {
        bool bound = with_bounds && (tid == 8 || tid == 9);
        if (only_bounds && !bound) return;
        float x[4];
        for (uint i = 0; i < 4; ++i) {
            float a = scratch[i * 16 + tid], b = scratch[(i + 4) * 16 + tid];
            x[i] = bound ? min(a, b) : a + b;
        }
        float u = bound ? min(x[0], x[2]) : x[0] + x[2];
        float v1 = bound ? min(x[1], x[3]) : x[1] + x[3];
        scratch[tid] = bound ? min(u, v1) : u + v1;
    }
}

// 装配局部梯度、Hessian 下三角、无效标志。仅在对应约束面活跃时写 row_state。
kernel void assemble(
    device const int2* meta [[buffer(0)]], device const int* offsets [[buffer(1)]],
    device const float4* basis [[buffer(2)]], device const float4* rows [[buffer(3)]],
    device const float* bounds [[buffer(4)]], device const float* state [[buffer(5)]],
    device float* rs [[buffer(6)]], device float4* jacobian [[buffer(7)]],
    device float* partials [[buffer(8)]], constant uint& duration_points [[buffer(9)]],
    constant uint& dof [[buffer(10)]], constant uint& batch [[buffer(11)]],
    constant uint& tiles [[buffer(12)]], constant uint& initialize [[buffer(13)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = tiles * 64, stride = batch * n, b = tile / tiles, f = tid % 4;
    uint idx = tile * 64 + tid / 4;
    int2 rec = meta[idx % n];
    device const float* s = state + b * STATE_SIZE;
    float4 y = local4(s, CONTROLS + offsets[tile % tiles]);
    float sums[16] = {};
    float4 a = 0, basis4 = 0;
    float weight = 0, diff = 0, cross_term = 0, second = 0;
    bool jerk = rec.x == JOINT && f == 3;
    if (rec.x == DURATION && f == 0) {
        a = basis[rec.y];
        float z = fmax(dot4(a, y), 1e-20f);
        // torch.rsqrt 在 MPS 上按两步舍入，直接 rsqrt(z) 会改变梯度末位。
        float g = ((-0.5f * (1.0f / float(duration_points))) * (1.0f / precise::sqrt(z))) / z;
        weight = (-1.5f * g) / z;
        for (uint j = 0; j < 4; ++j) sums[j] = g * a[j];
    } else if (rec.x == JOINT || (rec.x == POSITIVE && f == 0)) {
        a = rows[f * stride + idx];
        float value = dot4(a, y);
        if (jerk) {
            basis4 = basis[rec.y / dof];
            float x = s[SCALE] * dot4(basis4, y);
            float root = precise::sqrt(x);
            cross_term = (0.5f * s[SCALE]) / root;
            second = (((-0.25f * s[SCALE]) * s[SCALE]) * value) / (x * root);
            a = fma(float4(root), a, (cross_term * value) * basis4);
            jacobian[idx] = a;
            value *= root;
        }
        float upper = f == 2 ? bounds[idx] : (rec.x == POSITIVE ? 0.0f : 1.0f);
        float lower = f == 2 ? bounds[stride + idx] : 1.0f;
        for (uint side = 0; side < (f == 0 ? 1u : 2u); ++side) {
            uint plane = f == 0 ? 0 : 2 * f - 1 + side;
            uint p = plane * stride + idx;
            float slack = side == 0 ? upper - value : lower + value;
            float dual = 1e-4f;
            if (!initialize) {
                dual = rs[7 * stride + p];
                if (s[ACCEPTED] != 0)
                    dual = fmax(fma(s[DUAL_STEP], rs[21 * stride + p], dual), 1e-12f);
            }
            rs[p] = slack;
            rs[7 * stride + p] = dual;
            weight += dual / fmax(slack, 1e-12f);
            diff += side == 0 ? dual : -dual;
            if (!(slack > 0 && isfinite(slack))) sums[15] = 1;
        }
    }
    uint col = 4;
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j <= i; ++j) {
            float h = (weight * a[i]) * a[j];
            if (jerk) {
                float4 r = rows[3 * stride + idx];
                float u = fma(r[i], basis4[j], basis4[i] * r[j]);
                float t = fma(cross_term, u, (second * basis4[i]) * basis4[j]);
                h = fma(diff, t, h);
            }
            sums[col++] = h;
        }
    }
    threadgroup float scratch[8 * 16];
    reduce_tile(sums, tid, scratch, false, false);
    if (tid < 16) partials[tile * 16 + tid] = scratch[tid];
}


// 仿射预测和最终步长共用约束方向、对偶更新和边界计算。
inline float boundary(float x, float delta) {
    float h = delta < 0 ? -x / min(delta, -1e-30f) : INFINITY;
    return isnan(h) ? INFINITY : h;
}

kernel void directions(
    device const int2* meta [[buffer(0)]], device const int* offsets [[buffer(1)]],
    device const float4* rows [[buffer(2)]], device const float4* jacobian [[buffer(3)]],
    device const float* state [[buffer(4)]], device float* rs [[buffer(5)]],
    device float* out [[buffer(6)]], constant uint& batch [[buffer(7)]],
    constant uint& tiles [[buffer(8)]], constant uint& affine [[buffer(9)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint n = tiles * 64, stride = batch * n, b = tile / tiles, f = tid % 4;
    uint idx = tile * 64 + tid / 4;
    int kind = meta[idx % n].x;
    device const float* s = state + b * STATE_SIZE;
    float v[16] = {};
    v[8] = v[9] = INFINITY;
    if (kind == JOINT || (kind == POSITIVE && f == 0)) {
        float4 a = f == 3 ? jacobian[idx] : rows[f * stride + idx];
        float4 step = local4(s, (affine ? PREDICTOR : CORRECTOR) + offsets[tile % tiles]);
        float ds_pos = -dot4(a, step);
        float left = 0, right = 0;
        for (uint side = 0; side < (f == 0 ? 1u : 2u); ++side) {
            uint plane = f == 0 ? 0 : 2 * f - 1 + side;
            uint p = plane * stride + idx;
            float slack = rs[p], dual = rs[7 * stride + p];
            float safe = fmax(slack, 1e-12f);
            float sign = side == 0 ? 1.0f : -1.0f;
            float ds = ds_pos * sign;
            float dl;
            if (affine) {
                dl = fma(-(dual / safe), ds, -dual);
                float product = ds * dl;
                rs[14 * stride + p] = product;
                left += (product * sign) / safe;
                right += sign / safe;
                v[10] = fma(slack, dual, v[10]);
                v[11] = fma(ds, dual, v[11]);
                v[12] = fma(slack, dl, v[12]);
                v[13] += product;
            } else {
                float correction = rs[14 * stride + p] - s[CENTERING];
                dl = -dual - fma(dual, ds, correction) / safe;
                rs[21 * stride + p] = dl;
            }
            v[8] = min(v[8], boundary(slack, ds));
            v[9] = min(v[9], boundary(dual, dl));
        }
        if (affine) {
            for (uint j = 0; j < 4; ++j) {
                v[j] = a[j] * left;
                v[j+4] = a[j] * right;
            }
        }
    }
    threadgroup float scratch[8 * 16];
    reduce_tile(v, tid, scratch, true, !affine);
    if (affine && tid < 16) out[tile * 16 + tid] = scratch[tid];
    if (!affine && (tid == 8 || tid == 9)) out[tile * 2 + tid - 8] = scratch[tid];
}

// 一个线程检查一条记录，先合并约束族，再按 tile 合并拒绝位。
kernel void search(
    device const int2* meta [[buffer(0)]], device const int* offsets [[buffer(1)]],
    device const float4* basis [[buffer(2)]], device const float4* rows [[buffer(3)]],
    device const float* bounds [[buffer(4)]], device const float* state [[buffer(5)]],
    device int* masks [[buffer(6)]], constant uint& dof [[buffer(7)]],
    constant uint& batch [[buffer(8)]], constant uint& tiles [[buffer(9)]],
    constant uint& groups [[buffer(10)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint idx = tile * 64 + tid, n = tiles * 64, stride = batch * n;
    int2 rec = meta[idx % n];
    device const float* s = state + (tile / tiles) * STATE_SIZE;
    uint bits = 0;
    if (s[VALID] == 0) {
        bits = 255;
    } else if (rec.x == JOINT || rec.x == POSITIVE) {
        uint offset = offsets[tile % tiles];
        float4 y = local4(s, CONTROLS + offset), dy = local4(s, CORRECTOR + offset);
        for (uint c = 0; c < 8; ++c) {
            // 上游显式禁止这两步合并为 fma。
            float4 candidate = y + (s[PRIMAL_STEP] / float(1u << c)) * dy;
            float velocity = dot4(rows[idx], candidate);
            bool valid = isfinite(velocity) && velocity < (rec.x == POSITIVE ? 0.0f : 1.0f);
            if (rec.x == JOINT) {
                float acc = dot4(rows[stride + idx], candidate);
                float tau = dot4(rows[2 * stride + idx], candidate);
                float x = s[SCALE] * dot4(basis[rec.y / dof], candidate);
                float jerk = dot4(rows[3 * stride + idx], candidate) * precise::sqrt(x);
                valid = valid && abs(acc) < 1 && isfinite(tau) && tau < bounds[idx]
                        && -tau < bounds[stride + idx] && abs(jerk) < 1;
            }
            if (!valid) bits |= 1u << c;
        }
    }
    threadgroup uint rejected[64];
    rejected[tid] = bits;
    for (uint d = 32; d > 0; d /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) rejected[tid] |= rejected[tid + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < groups) {
        uint width = 8 / groups;
        uint mask = ((1u << width) - 1u) << (width * tid);
        masks[tile * groups + tid] = int(rejected[0] & mask);
    }
}

// 归约跨 tile 的 Hessian / 梯度或校正右端。每个 warp 独立负责一项；
// 按支撑区间读取所需列，不构造 (slot, tile) 的索引和掩码矩阵。
kernel void reduce_system(
    device const float* partials [[buffer(0)]], device const int* offsets [[buffer(1)]],
    device const int* starts [[buffer(2)]], device float* state [[buffer(3)]],
    device float* terms [[buffer(4)]], constant uint& tiles [[buffer(5)]],
    constant uint& constraints [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    bool correct = constraints != 0;
    // 系统有 128 + 32 项，校正右端有 32 + 32 项。最后一组负责整条轨迹的统计量。
    uint groups = correct ? 9 : 21;
    uint b = group / groups, block = group % groups, lane = tid % 32;
    device float* s = state + b * STATE_SIZE;
    device const float* p = partials + b * tiles * 16;
    threadgroup float scratch[8 * 16];
    if (block < groups - 1) {
        uint slot = block * 8 + tid / 32;
        bool band = !correct && slot < 128;
        int row = band ? int(slot / 4) : int(slot % 32);
        int col = band ? row - int(slot % 4) : row;
        int begin = starts[max(row - 3, 0)];
        int end = col < 0 ? begin : starts[min(col, 28) + 1];
        float value = 0;
        for (int tile = begin + int(lane); tile < end; tile += 32) {
            int i = row - offsets[tile], j = col - offsets[tile];
            int entry = band ? 4 + i*(i+1)/2 + j : (correct && slot >= 32 ? 4 : 0) + i;
            value += p[tile * 16 + entry];
        }
        for (ushort d = 16; d > 0; d /= 2) value += simd_shuffle_down(value, d);
        if (lane == 0) {
            if (correct) terms[b * 64 + slot] = value;
            else if (band) s[FACTOR + slot] = value;
            else s[GRADIENT + slot - 128] = value;
        }
        return;
    }

    float v[16] = {};
    v[8] = v[9] = INFINITY;
    for (uint tile = tid; tile < tiles; tile += 256) {
        if (correct) {
            v[8] = fmin(v[8], p[tile * 16 + 8]);
            v[9] = fmin(v[9], p[tile * 16 + 9]);
            for (uint j = 10; j < 14; ++j) v[j] += p[tile * 16 + j];
        } else {
            v[15] += p[tile * 16 + 15];
        }
    }
    reduce_tile(v, tid, scratch, true, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        if (correct) {
            float ap = min(scratch[8], 1.0f), ad = min(scratch[9], 1.0f);
            float gap = scratch[10] / float(constraints);
            float m = fma(ap, scratch[11], scratch[10]);
            m = fma(ad, scratch[12], m);
            float gap_aff = fma(ap * ad, scratch[13], m) / float(constraints);
            float ratio = fmin(fmax(gap_aff / fmax(gap, 1e-30f), 0.0f), 1.0f);
            s[GAP] = gap;
            s[CENTERING] = ((ratio * ratio) * ratio) * gap;
        } else {
            s[VALID] = scratch[15] == 0 ? 1.0f : 0.0f;
        }
    }
}

kernel void search_bounds(
    device const float2* bounds [[buffer(0)]], device float* state [[buffer(1)]],
    constant uint& tiles [[buffer(2)]], uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    float2 h = INFINITY;
    for (uint t = tid; t < tiles; t += 32) h = fmin(h, bounds[b * tiles + t]);
    for (ushort d = 16; d > 0; d /= 2) h = fmin(h, simd_shuffle_down(h, d));
    if (tid == 0) {
        state[b * STATE_SIZE + PRIMAL_STEP] = fmin(0.995f * h.x, 1.0f);
        state[b * STATE_SIZE + DUAL_STEP] = fmin(0.995f * h.y, 1.0f);
    }
}
"""


KERNELS = frozenset(
    {"assemble", "affine", "bounds", "search", "factor_reduce", "correct_reduce", "search_bounds"}
)


def _check(tensor: torch.Tensor, shape: tuple[int, ...], dtype=torch.float32) -> None:
    if tensor.device.type != "mps" or tensor.dtype != dtype or not tensor.is_contiguous():
        raise ValueError(
            f"TimeOpt 要求连续的 MPS {dtype} 张量，收到 {tensor.device} {tensor.dtype}，"
            f"stride={tensor.stride()}"
        )
    if tensor.shape != shape or tensor.numel() == 0:
        raise ValueError(f"TimeOpt 预期形状 {shape}，收到 {tuple(tensor.shape)}")


def _reduce_system(name, partials, offsets, starts, *args):
    if name == "correct_reduce":
        terms, state, tiles, constraints = args
        if constraints <= 0:
            raise ValueError("TimeOpt 约束数必须为正")
        _check(terms, (state.shape[0], 2, 32))
        groups = 9
    else:
        state, tiles = args
        terms = state  # factor_reduce 不写校正右端，用已有缓冲区占位。
        constraints = 0
        groups = 21
    batch = state.shape[0]
    _check(state, (batch, 336))
    _check(partials, (batch, tiles, 16))
    _check(offsets, (tiles,), torch.int32)
    _check(starts, (30,), torch.int32)
    load_library("timeopt_solver", MSL_SOURCE).reduce_system(
        partials,
        offsets,
        starts,
        state,
        terms,
        tiles,
        constraints,
        threads=batch * groups * 256,
        group_size=256,
    )


def launch(name: str, *arguments) -> None:
    """检查布局后直接写入现有缓冲区。所有形状和开关都作为主机标量传入。"""
    if name in ("factor_reduce", "correct_reduce"):
        _reduce_system(name, *arguments)
        return
    if name == "search_bounds":
        limits, state, tiles = arguments
        batch = state.shape[0]
        _check(state, (batch, 336))
        _check(limits, (batch, tiles, 2))
        load_library("timeopt_solver", MSL_SOURCE).search_bounds(
            limits, state, tiles, threads=batch * 32, group_size=32
        )
        return
    meta, offsets, *args = arguments
    if name == "assemble":
        basis, rows, bounds, state, rs, jacobian, out, points, duration, dof, batch, tiles, init = (
            args
        )
    elif name == "search":
        basis, rows, bounds, state, out, points, dof, batch, tiles = args
    elif name in ("affine", "bounds"):
        rows, jacobian, state, rs, out, batch, tiles = args
    else:
        raise KeyError(name)

    n = 64 * tiles
    if batch <= 0 or tiles <= 0 or 28 * batch * n > 2**32:
        raise ValueError(f"TimeOpt 的 batch={batch}, tiles={tiles} 超出 Metal 索引范围")
    _check(meta, (n, 2), torch.int32)
    _check(offsets, (tiles,), torch.int32)
    _check(state, (batch, 336))
    _check(rows, (4, batch, n, 4))
    if name in ("assemble", "search"):
        if points <= 0 or dof <= 0:
            raise ValueError("TimeOpt 需要正的采样点数和自由度")
        _check(basis, (3, points, 4))
        _check(bounds, (2, batch, n))
    if name != "search":
        _check(jacobian, (batch, n, 4))
        _check(rs, (4, 7, batch, n))
        _check(out, (batch, tiles, 2 if name == "bounds" else 16))

    lib = load_library("timeopt_solver", MSL_SOURCE)
    threads = batch * tiles * 256
    if name == "assemble":
        if not 0 < duration <= points:
            raise ValueError("TimeOpt 的时长采样点数不在有效范围内")
        lib.assemble(
            meta,
            offsets,
            basis,
            rows,
            bounds,
            state,
            rs,
            jacobian,
            out,
            duration,
            dof,
            batch,
            tiles,
            int(init),
            threads=threads,
            group_size=256,
        )
    elif name == "search":
        groups = out.shape[-1] // tiles if out.ndim == 2 else 0
        if groups not in (1, 2, 4, 8):
            raise ValueError(f"TimeOpt 的 8 个候选无法均分到 {groups} 组")
        _check(out, (batch, tiles * groups), torch.int32)
        lib.search(
            meta,
            offsets,
            basis,
            rows,
            bounds,
            state,
            out,
            dof,
            batch,
            tiles,
            groups,
            threads=batch * tiles * 64,
            group_size=64,
        )
    else:
        lib.directions(
            meta,
            offsets,
            rows,
            jacobian,
            state,
            rs,
            out,
            batch,
            tiles,
            int(name == "affine"),
            threads=threads,
            group_size=256,
        )
