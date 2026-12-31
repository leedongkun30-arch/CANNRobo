# SPDX-License-Identifier: Apache-2.0
"""自碰撞距离的 Metal 自定义 kernel（仅 mps 设备）。

上游 ``self_collision_exact_distance_kernel`` / ``self_collision_link_aabb_distance_kernel``
（``kernels/geometry/self_collision/``）的无原子改写。CUDA 版一个 block 负责一个
``(batch, horizon)``、线程沿 pair 展开，梯度用 ``atomicAdd``、逐球最大用 64 位 ``atomicMax``；
这里换成**每线程一个 (batch·horizon, 球)**，在线程内按 CSR 遍历与该球相关的 pair，每个线程
只写自己那一行 ``out_vec`` / ``sparse_index``，没有原子操作，累加顺序固定为 pair 列表顺序
（确定性）。跨球的归约（求和、全局最大）由第二个 kernel 每线程一个 ``(batch·horizon)`` 完成，
中间量放在模块级暂存 buffer 里。

每次调用的 kernel 启动（编码语义见 :mod:`cannrobo.backends.torch_ref.geometry`）：

- global-max：``sc_max_sphere``（清陈旧行、每球在"自己是 i 端"的 pair 里取最大、可选写
  ``pair_distance``）→ ``sc_max_finalize``（跨球取最大、写距离与两行梯度）。平局取 pair 列表里
  靠前的一对，与 torch 路径一致。
- sum：``sc_sum_sphere``（清陈旧行、累加本球梯度、"自己是 i 端"的 ``d`` 之和）→
  ``sc_sum_finalize``。
- per-sphere-max：``sc_psm_best``（每球最大 ``d`` 与 partner；``d`` 相等时 partner 下标大者胜，
  等价于上游 ``(float_bits(d) << 32) | partner`` 的 ``atomicMax``）→ ``sc_psm_grad``（清陈旧行、
  本球与"把本球当最大 partner"的邻球的梯度；不算梯度时不启动，清行并入上一步）→
  ``sc_sum_finalize``。
- link-AABB 版多一个 ``sc_link_aabb``（每线程一个 (batch·horizon, link)），其余 kernel 相同：
  先算球对的 ``d``，只有 ``d > 0`` 时才查所属 link 对的包围盒是否重叠，不重叠按 ``d = 0``。
  这与"先粗筛再精检"结果相同（三种 reduction 都只关心 ``d > 0``），而且绝大多数 pair 不必读盒子。

数值约定：fp32，``#pragma METAL fp math_mode(safe)``（不做 fma 收缩与重结合）。``d`` 按
``sphere_squared_distance_fused`` 的字面式逐项计算、**不写 fma**：对 golden 实测，不收缩时
``pair_distance`` 逐位相等，写成 fma 反而有 4% 的元素差 1 ulp 量级。所有张量必须在 mps 上、
连续、dtype 正确，不满足直接抛错，不静默回退。静态拓扑（pair→球的 CSR、link 的 CSR、pair 所属
link 对）由调用方经 ``static_cache`` 缓存，见 :func:`build_pair_layout` / :func:`build_link_layout`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from cannrobo.metal import is_available, load_library

#: 每线程组线程数。
GROUP_SIZE = 256

#: 启动统计（可观测性）：按 kernel 名计数，测试与基准据此确认走了 Metal。
STATS: dict[str, int] = {
    "sc_link_aabb": 0,
    "sc_max_sphere": 0,
    "sc_max_finalize": 0,
    "sc_sum_sphere": 0,
    "sc_psm_best": 0,
    "sc_psm_grad": 0,
    "sc_sum_finalize": 0,
}

#: 入口调用次数（每次 ``self_collision_distance[_link_aabb]`` 走 Metal 记一次）。
CALLS: dict[str, int] = {"self_collision_distance": 0, "self_collision_distance_link_aabb": 0}

SOURCE = r"""
#include <metal_stdlib>
#pragma METAL fp math_mode(safe)
using namespace metal;

constant float LINK_AABB_EPSILON = 1.0e-5f;
constant uint NO_PAIR = 0xFFFFFFFFu;

// 读一个球并加 padding（load_spheres_and_zero_gradients 的读取部分）。
inline float4 load_sphere(device const float* spheres, device const float* padding,
                          uint bh, uint ns, uint s) {
    uint o = (bh * ns + s) * 4u;
    return float4(spheres[o], spheres[o + 1u], spheres[o + 2u], spheres[o + 3u] + padding[s]);
}

// sphere_squared_distance_fused * valid_mask：任一半径为负按 0 计。
inline float pair_d(float4 a, float4 b) {
    if (!(a.w >= 0.0f && b.w >= 0.0f)) {
        return 0.0f;
    }
    float rs = a.w + b.w;
    float dx = a.x - b.x;
    float dy = a.y - b.y;
    float dz = a.z - b.z;
    float dsq = dx * dx + dy * dy + dz * dz;
    return rs * rs - dsq;
}

// link_aabbs_overlap：pair 所属 link 对的包围盒是否重叠；CSR 未覆盖的 pair 视为不重叠。
inline bool pair_links_overlap(device const int* pair_links, device const float* aabb,
                               uint bh, uint nl, uint pair) {
    int la = pair_links[2u * pair];
    int lb = pair_links[2u * pair + 1u];
    if (la < 0 || lb < 0) {
        return false;
    }
    uint oa = (bh * nl + uint(la)) * 8u;
    uint ob = (bh * nl + uint(lb)) * 8u;
    if (aabb[oa + 3u] < 0.0f || aabb[ob + 3u] < 0.0f) {
        return false;
    }
    return aabb[oa] <= aabb[ob + 4u] && aabb[ob] <= aabb[oa + 4u] &&
           aabb[oa + 1u] <= aabb[ob + 5u] && aabb[ob + 1u] <= aabb[oa + 5u] &&
           aabb[oa + 2u] <= aabb[ob + 6u] && aabb[ob + 2u] <= aabb[oa + 6u];
}

// 参与 reduction 的 d：带有效性掩码，link-AABB 模式下不重叠的 link 对按 0。
inline float active_d(float4 a, float4 b, device const int* pair_links, device const float* aabb,
                      uint use_aabb, uint bh, uint nl, uint pair) {
    float d = pair_d(a, b);
    if (d > 0.0f && use_aabb != 0u && !pair_links_overlap(pair_links, aabb, bh, nl, pair)) {
        d = 0.0f;
    }
    return d;
}

// 上一次标记过的行清零并复位标记；没有标记的行不碰。
inline void clear_stale(device float* out_vec, device uchar* sparse, uint row) {
    if (sparse[row] != 0) {
        out_vec[4u * row] = 0.0f;
        out_vec[4u * row + 1u] = 0.0f;
        out_vec[4u * row + 2u] = 0.0f;
        out_vec[4u * row + 3u] = 0.0f;
        sparse[row] = 0;
    }
}

inline void write_row(device float* out_vec, device uchar* sparse, uint row, float3 g, float w) {
    out_vec[4u * row] = g.x;
    out_vec[4u * row + 1u] = g.y;
    out_vec[4u * row + 2u] = g.z;
    out_vec[4u * row + 3u] = -w;
    sparse[row] = 1;
}

// ---------------------------------------------------------------- link 包围盒（compute_link_aabbs）
// 每线程一个 (bh, link)。aabb 每 link 8 个 float：lower xyz、有效标记（1 / -1）、upper xyz、空位。
kernel void sc_link_aabb(
    device const float* spheres,
    device const float* padding,
    device const int* link_offsets,
    device const int* link_spheres,
    device float* aabb,
    constant uint& ns,
    constant uint& nl,
    uint tid [[thread_position_in_grid]])
{
    uint bh = tid / nl;
    uint link = tid % nl;
    float3 lo = float3(INFINITY);
    float3 hi = float3(-INFINITY);
    bool any_active = false;
    int e1 = link_offsets[link + 1u];
    for (int e = link_offsets[link]; e < e1; ++e) {
        float4 sph = load_sphere(spheres, padding, bh, ns, uint(link_spheres[e]));
        if (sph.w >= 0.0f) {
            lo = min(lo, sph.xyz - sph.w);
            hi = max(hi, sph.xyz + sph.w);
            any_active = true;
        }
    }
    uint o = tid * 8u;
    if (any_active) {
        aabb[o] = lo.x - LINK_AABB_EPSILON;
        aabb[o + 1u] = lo.y - LINK_AABB_EPSILON;
        aabb[o + 2u] = lo.z - LINK_AABB_EPSILON;
        aabb[o + 3u] = 1.0f;
        aabb[o + 4u] = hi.x + LINK_AABB_EPSILON;
        aabb[o + 5u] = hi.y + LINK_AABB_EPSILON;
        aabb[o + 6u] = hi.z + LINK_AABB_EPSILON;
        aabb[o + 7u] = 1.0f;
    } else {
        for (uint k = 0u; k < 8u; ++k) {
            aabb[o + k] = (k == 3u || k == 7u) ? -1.0f : 0.0f;
        }
    }
}

// ---------------------------------------------------------------- global-max
// 每线程一个 (bh, 球)：清陈旧行；在"本球是 i 端"的 pair 里取最大（平局取靠前的 pair）。
// scratch[2*tid] = d 的位模式，scratch[2*tid+1] = pair 下标。
kernel void sc_max_sphere(
    device const float* spheres,
    device const float* padding,
    device const int* csr_offsets,
    device const int* csr_entries,
    device const int* pair_links,
    device const float* aabb,
    device float* out_vec,
    device uchar* sparse,
    device float* pair_distance,
    device uint* scratch,
    constant uint& ns,
    constant uint& nl,
    constant uint& num_pairs,
    constant uint& use_aabb,
    constant uint& store_pair,
    uint tid [[thread_position_in_grid]])
{
    uint bh = tid / ns;
    uint s = tid % ns;
    clear_stale(out_vec, sparse, tid);
    float4 a = load_sphere(spheres, padding, bh, ns, s);
    float best_d = 0.0f;
    uint best_pair = NO_PAIR;
    int e1 = csr_offsets[s + 1u];
    for (int e = csr_offsets[s]; e < e1; ++e) {
        uint code = uint(csr_entries[2 * e + 1]);
        if ((code & 1u) != 0u) {
            continue;
        }
        uint pair = code >> 1u;
        float4 b = load_sphere(spheres, padding, bh, ns, uint(csr_entries[2 * e]));
        float d = pair_d(a, b);
        if (store_pair != 0u) {
            pair_distance[bh * num_pairs + pair] = d;
        }
        if (d > 0.0f && use_aabb != 0u && !pair_links_overlap(pair_links, aabb, bh, nl, pair)) {
            d = 0.0f;
        }
        if (d > best_d) {
            best_d = d;
            best_pair = pair;
        }
    }
    scratch[2u * tid] = as_type<uint>(best_d);
    scratch[2u * tid + 1u] = best_pair;
}

// 每线程一个 bh：跨球取最大，写距离与最大 pair 两端的梯度（finalize_collision_results）。
kernel void sc_max_finalize(
    device const float* spheres,
    device const float* padding,
    device const float* weight,
    device const int* pairs,
    device const uint* scratch,
    device float* out_distance,
    device float* out_vec,
    device uchar* sparse,
    constant uint& ns,
    constant uint& compute_grad,
    uint bh [[thread_position_in_grid]])
{
    float best_d = 0.0f;
    uint best_pair = NO_PAIR;
    for (uint s = 0u; s < ns; ++s) {
        float d = as_type<float>(scratch[2u * (bh * ns + s)]);
        uint pair = scratch[2u * (bh * ns + s) + 1u];
        if (d > best_d || (d == best_d && d > 0.0f && pair < best_pair)) {
            best_d = d;
            best_pair = pair;
        }
    }
    if (!(best_d > 0.0f)) {
        out_distance[bh] = 0.0f;
        return;
    }
    float w = weight[0];
    out_distance[bh] = (0.5f * w) * best_d;
    if (compute_grad != 0u) {
        uint i = uint(pairs[2u * best_pair]);
        uint j = uint(pairs[2u * best_pair + 1u]);
        float4 a = load_sphere(spheres, padding, bh, ns, i);
        float4 b = load_sphere(spheres, padding, bh, ns, j);
        float3 g = w * (a.xyz - b.xyz);
        write_row(out_vec, sparse, bh * ns + i, -g, w);
        write_row(out_vec, sparse, bh * ns + j, g, w);
    }
}

// ---------------------------------------------------------------- sum
// 每线程一个 (bh, 球)：清陈旧行；按 pair 顺序累加本球梯度；"本球是 i 端"的 d 之和进 scratch。
kernel void sc_sum_sphere(
    device const float* spheres,
    device const float* padding,
    device const float* weight,
    device const int* csr_offsets,
    device const int* csr_entries,
    device const int* pair_links,
    device const float* aabb,
    device float* out_vec,
    device uchar* sparse,
    device uint* scratch,
    constant uint& ns,
    constant uint& nl,
    constant uint& use_aabb,
    constant uint& compute_grad,
    uint tid [[thread_position_in_grid]])
{
    uint bh = tid / ns;
    uint s = tid % ns;
    clear_stale(out_vec, sparse, tid);
    float4 a = load_sphere(spheres, padding, bh, ns, s);
    float w = weight[0];
    float3 g = float3(0.0f);
    float sum = 0.0f;
    bool touched = false;
    int e1 = csr_offsets[s + 1u];
    for (int e = csr_offsets[s]; e < e1; ++e) {
        uint code = uint(csr_entries[2 * e + 1]);
        float4 b = load_sphere(spheres, padding, bh, ns, uint(csr_entries[2 * e]));
        float d = active_d(a, b, pair_links, aabb, use_aabb, bh, nl, code >> 1u);
        if (d > 0.0f) {
            touched = true;
            g += w * (b.xyz - a.xyz);
            if ((code & 1u) == 0u) {
                sum += d;
            }
        }
    }
    scratch[2u * tid] = as_type<uint>(sum);
    if (compute_grad != 0u && touched && w != 0.0f) {
        write_row(out_vec, sparse, tid, g, w);
    }
}

// 每线程一个 bh：按球序求和，out = 0.5 * w * sum（sum 与 per-sphere-max 共用）。
kernel void sc_sum_finalize(
    device const float* weight,
    device const uint* scratch,
    device float* out_distance,
    constant uint& ns,
    uint bh [[thread_position_in_grid]])
{
    float sum = 0.0f;
    for (uint s = 0u; s < ns; ++s) {
        sum += as_type<float>(scratch[2u * (bh * ns + s)]);
    }
    out_distance[bh] = (0.5f * weight[0]) * sum;
}

// ---------------------------------------------------------------- per-sphere-max
// 每线程一个 (bh, 球)：本球最大 d 与 partner（d 相等时 partner 大者胜）。
// scratch[2*tid] = d 的位模式（0 表示无记录），scratch[2*tid+1] = partner。
kernel void sc_psm_best(
    device const float* spheres,
    device const float* padding,
    device const int* csr_offsets,
    device const int* csr_entries,
    device const int* pair_links,
    device const float* aabb,
    device float* out_vec,
    device uchar* sparse,
    device uint* scratch,
    constant uint& ns,
    constant uint& nl,
    constant uint& use_aabb,
    constant uint& do_clear,
    uint tid [[thread_position_in_grid]])
{
    uint bh = tid / ns;
    uint s = tid % ns;
    if (do_clear != 0u) {
        clear_stale(out_vec, sparse, tid);
    }
    float4 a = load_sphere(spheres, padding, bh, ns, s);
    float best_d = 0.0f;
    uint best_q = 0u;
    int e1 = csr_offsets[s + 1u];
    for (int e = csr_offsets[s]; e < e1; ++e) {
        uint q = uint(csr_entries[2 * e]);
        uint code = uint(csr_entries[2 * e + 1]);
        float4 b = load_sphere(spheres, padding, bh, ns, q);
        float d = active_d(a, b, pair_links, aabb, use_aabb, bh, nl, code >> 1u);
        if (d > 0.0f && (d > best_d || (d == best_d && q > best_q))) {
            best_d = d;
            best_q = q;
        }
    }
    scratch[2u * tid] = as_type<uint>(best_d);
    scratch[2u * tid + 1u] = best_q;
}

// 每线程一个 (bh, 球)：清陈旧行；本球对自己最大 partner 的梯度，加上每个"把本球当最大
// partner"的邻球给本球的反向梯度（finalize_per_sphere_max_collision_distance 的无原子版）。
kernel void sc_psm_grad(
    device const float* spheres,
    device const float* padding,
    device const float* weight,
    device const int* csr_offsets,
    device const int* csr_entries,
    device const uint* scratch,
    device float* out_vec,
    device uchar* sparse,
    constant uint& ns,
    uint tid [[thread_position_in_grid]])
{
    uint bh = tid / ns;
    uint s = tid % ns;
    clear_stale(out_vec, sparse, tid);
    float4 a = load_sphere(spheres, padding, bh, ns, s);
    float w = weight[0];
    float3 g = float3(0.0f);
    bool touched = false;
    if (as_type<float>(scratch[2u * tid]) > 0.0f) {
        float4 b = load_sphere(spheres, padding, bh, ns, scratch[2u * tid + 1u]);
        g += w * (b.xyz - a.xyz);
        touched = true;
    }
    int e1 = csr_offsets[s + 1u];
    for (int e = csr_offsets[s]; e < e1; ++e) {
        uint q = uint(csr_entries[2 * e]);
        uint oq = 2u * (bh * ns + q);
        if (as_type<float>(scratch[oq]) > 0.0f && scratch[oq + 1u] == s) {
            float4 b = load_sphere(spheres, padding, bh, ns, q);
            g += -(w * (a.xyz - b.xyz));
            touched = true;
        }
    }
    if (touched && w != 0.0f) {
        write_row(out_vec, sparse, tid, g, w);
    }
}
"""


@dataclass(frozen=True)
class PairLayout:
    """球体对列表的静态布局（mps 上的 int32 张量）。

    Attributes:
        num_spheres: 球数。
        num_pairs: pair 数。
        pairs: ``(P * 2,)``，pair 列表的 int32 平铺副本。
        csr_offsets: ``(nspheres + 1,)``，球 s 的条目是 ``csr_entries[csr_offsets[s]:csr_offsets[s+1]]``。
        csr_entries: ``(2P * 2,)``，每条 ``(partner, pair * 2 + side)``；``side = 0`` 表示该球是
            pair 的 i 端。同一个球的条目按 pair 下标升序。
    """

    num_spheres: int
    num_pairs: int
    pairs: torch.Tensor
    csr_offsets: torch.Tensor
    csr_entries: torch.Tensor


@dataclass(frozen=True)
class LinkLayout:
    """link-AABB 粗筛的静态布局（mps 上的 int32 张量）。

    Attributes:
        num_links: 碰撞 link 数。
        link_offsets: ``(num_links + 1,)``，link 的球体 CSR 偏移。
        link_spheres: ``(E,)``，按 link 分组的球体下标。
        pair_links: ``(P * 2,)``，每个球体对所属 link 对的两个 link；CSR 未覆盖的 pair 为 -1。
    """

    num_links: int
    link_offsets: torch.Tensor
    link_spheres: torch.Tensor
    pair_links: torch.Tensor


def _csr(group: torch.Tensor, num_groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    """按组号稳定排序，返回 ``(order, offsets)``（cpu int64）。"""
    order = torch.argsort(group, stable=True)
    offsets = torch.zeros(num_groups + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(torch.bincount(group, minlength=num_groups), dim=0)
    return order, offsets


def build_pair_layout(pair_locations: torch.Tensor, nspheres: int) -> PairLayout:
    """从 ``pair_locations`` 构建 pair→球的 CSR。只在拓扑首次出现时调用（含一次主机同步）。

    Raises:
        RuntimeError: pair 里的球下标越界。
    """
    device = pair_locations.device
    pairs = pair_locations.detach().to("cpu", torch.int64).reshape(-1, 2)
    num_pairs = pairs.shape[0]
    if num_pairs and (int(pairs.min()) < 0 or int(pairs.max()) >= nspheres):
        raise RuntimeError("cannrobo.metal.geometry: pair_locations 里的球下标越界")
    endpoint = pairs.reshape(-1)  # 第 2k 项是 pair k 的 i 端，2k+1 是 j 端
    partner = pairs.flip(1).reshape(-1)
    order, offsets = _csr(endpoint, nspheres)
    entries = torch.stack([partner[order], order], dim=1)  # order 即 pair * 2 + side

    def to_dev(t: torch.Tensor) -> torch.Tensor:
        return t.to(torch.int32).reshape(-1).contiguous().to(device)

    return PairLayout(nspheres, num_pairs, to_dev(pairs), to_dev(offsets), to_dev(entries))


def build_link_layout(
    link_sphere_indices: torch.Tensor,
    link_sphere_offsets: torch.Tensor,
    link_pairs: torch.Tensor,
    link_pair_offsets: torch.Tensor,
    num_collision_links: int,
    num_link_pairs: int,
    num_pairs: int,
    nspheres: int,
) -> LinkLayout:
    """从上游的两套 CSR 构建 kernel 用的 link 布局，分组规则与 torch 路径的 ``searchsorted`` 相同。

    Raises:
        RuntimeError: 球 / link 下标越界。
    """
    device = link_sphere_indices.device
    entry_sphere = link_sphere_indices.detach().to("cpu", torch.int64).reshape(-1)
    sphere_offsets = link_sphere_offsets.detach().to("cpu", torch.int64).reshape(-1)
    if entry_sphere.numel() and (
        int(entry_sphere.min()) < 0 or int(entry_sphere.max()) >= nspheres
    ):
        raise RuntimeError("cannrobo.metal.geometry: link_sphere_indices 里的球下标越界")
    link_of_entry = torch.searchsorted(
        sphere_offsets[1:].contiguous(), torch.arange(entry_sphere.shape[0]), right=True
    ).clamp_(max=num_collision_links - 1)
    order, offsets = _csr(link_of_entry, num_collision_links)

    lp = link_pairs.detach().to("cpu", torch.int64).reshape(num_link_pairs, 2)
    if lp.numel() and (int(lp.min()) < 0 or int(lp.max()) >= num_collision_links):
        raise RuntimeError("cannrobo.metal.geometry: link_pairs 里的 link 下标越界")
    pair_offsets = link_pair_offsets.detach().to("cpu", torch.int64).reshape(-1)
    pair_ids = torch.arange(num_pairs)
    pair_links = torch.full((num_pairs, 2), -1, dtype=torch.int64)
    if num_link_pairs > 0:
        link_pair_of_pair = torch.searchsorted(
            pair_offsets[1:].contiguous(), pair_ids, right=True
        ).clamp_(max=num_link_pairs - 1)
        covered = pair_ids < pair_offsets[-1]
        pair_links = torch.where(covered.unsqueeze(-1), lp[link_pair_of_pair], pair_links)

    def to_dev(t: torch.Tensor) -> torch.Tensor:
        return t.to(torch.int32).reshape(-1).contiguous().to(device)

    return LinkLayout(
        num_collision_links, to_dev(offsets), to_dev(entry_sphere[order]), to_dev(pair_links)
    )


#: 暂存 buffer（只增不减）：``scratch`` 每 (bh, 球) 两个 32 位槽，``aabb`` 每 (bh, link) 8 个 float。
_SCRATCH: dict[str, torch.Tensor] = {}


def _scratch(name: str, numel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """取一块至少 ``numel`` 个元素的暂存 buffer；kernel 每次先写后读，不需要清零。"""
    buf = _SCRATCH.get(name)
    if buf is None or buf.numel() < numel or buf.device != device:
        buf = torch.empty(max(numel, 1), dtype=dtype, device=device)
        _SCRATCH[name] = buf
    return buf


def _library() -> Any:
    """编译（或取缓存的）自碰撞 kernel 库。"""
    return load_library("geometry", SOURCE)


def _check(tensor: torch.Tensor, name: str, dtype: torch.dtype, numel: int) -> torch.Tensor:
    """输出 / 静态参数必须是 mps 上该 dtype 的连续张量且元素数足够，否则直接报错。"""
    if tensor.device.type != "mps":
        raise RuntimeError(
            f"cannrobo.metal.geometry: {name} 必须在 mps 上，现在是 {tensor.device}"
        )
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"cannrobo.metal.geometry: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.metal.geometry: {name} 必须是连续张量")
    if tensor.numel() < numel:
        raise RuntimeError(
            f"cannrobo.metal.geometry: {name} 只有 {tensor.numel()} 个元素，至少需要 {numel}"
        )
    return tensor


def _input(tensor: torch.Tensor, name: str, numel: int) -> torch.Tensor:
    """只读的 fp32 输入：必要时 ``detach`` / 转 fp32 / ``contiguous``（稳态下零派发）。"""
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return _check(tensor, name, torch.float32, numel)


def _launch(lib: Any, name: str, threads: int, *args: Any) -> None:
    getattr(lib, name)(*args, threads=threads, group_size=min(GROUP_SIZE, threads))
    STATS[name] += 1


def self_collision_distance_metal(
    out_distance: torch.Tensor,
    out_vec: torch.Tensor,
    pair_distance: torch.Tensor | None,
    sparse_index: torch.Tensor,
    robot_spheres: torch.Tensor,
    sphere_padding: torch.Tensor,
    weight: torch.Tensor,
    layout: PairLayout,
    link_layout: LinkLayout | None,
    batch_size: int,
    horizon: int,
    store_pair_distance: bool,
    compute_grad: bool,
    sum_collisions: bool,
    per_sphere_max_collisions: bool,
) -> None:
    """自碰撞距离，原地写 ``out_distance`` / ``out_vec`` / ``sparse_index`` / ``pair_distance``。

    语义与 :func:`cannrobo.backends.torch_ref.geometry.self_collision_distance` 相同；
    ``link_layout`` 不为 ``None`` 时即 ``self_collision_distance_link_aabb``。

    Args:
        layout: :func:`build_pair_layout` 的结果（调用方缓存）。
        link_layout: :func:`build_link_layout` 的结果，或 ``None``（精确版）。
        pair_distance: 只在 ``store_pair_distance`` 时读取与检查。

    Raises:
        ValueError: reduction 模式组合非法。
        RuntimeError: Metal 不可用，或张量不在 mps 上 / dtype 不对 / 不连续 / 太小。
    """
    if sum_collisions and per_sphere_max_collisions:
        raise ValueError("Select only one self-collision reduction mode")
    if store_pair_distance and (sum_collisions or per_sphere_max_collisions):
        raise ValueError("Pair-distance storage is supported only for global-max self collision")
    if store_pair_distance and link_layout is not None:
        raise ValueError("Pair-distance storage is not supported with link AABBs")
    if not is_available():
        raise RuntimeError("cannrobo.metal.geometry: Metal 不可用")

    ns = layout.num_spheres
    num_bh = batch_size * horizon
    threads = num_bh * ns
    if threads == 0:
        return
    lib = _library()
    spheres = _input(robot_spheres, "robot_spheres", threads * 4)
    padding = _input(sphere_padding, "sphere_padding", ns)
    w = _input(weight, "weight", 1)
    out_d = _check(out_distance, "out_distance", torch.float32, num_bh)
    vec = _check(out_vec, "out_vec", torch.float32, threads * 4)
    sparse = _check(sparse_index, "sparse_index", torch.uint8, threads)
    scratch = _scratch("scratch", threads * 2, torch.int32, spheres.device)

    use_aabb = 0
    nl = 1
    pair_links: torch.Tensor = layout.csr_offsets  # 占位：use_aabb=0 时 kernel 不读
    aabb: torch.Tensor = spheres
    if link_layout is not None and link_layout.num_links > 0:
        use_aabb = 1
        nl = link_layout.num_links
        pair_links = link_layout.pair_links
        aabb = _scratch("aabb", num_bh * nl * 8, torch.float32, spheres.device)
        _launch(
            lib,
            "sc_link_aabb",
            num_bh * nl,
            spheres,
            padding,
            link_layout.link_offsets,
            link_layout.link_spheres,
            aabb,
            ns,
            nl,
        )
    elif link_layout is not None:
        # 没有 link：所有 pair 都被粗筛掉。
        use_aabb = 1
        pair_links = link_layout.pair_links

    grad = 1 if compute_grad else 0
    offsets, entries = layout.csr_offsets, layout.csr_entries
    if per_sphere_max_collisions:
        _launch(
            lib,
            "sc_psm_best",
            threads,
            spheres,
            padding,
            offsets,
            entries,
            pair_links,
            aabb,
            vec,
            sparse,
            scratch,
            ns,
            nl,
            use_aabb,
            1 - grad,
        )
        if compute_grad:
            _launch(
                lib, "sc_psm_grad", threads, spheres, padding, w, offsets, entries, scratch, vec,
                sparse, ns,
            )  # fmt: skip
        _launch(lib, "sc_sum_finalize", num_bh, w, scratch, out_d, ns)
    elif sum_collisions:
        _launch(
            lib,
            "sc_sum_sphere",
            threads,
            spheres,
            padding,
            w,
            offsets,
            entries,
            pair_links,
            aabb,
            vec,
            sparse,
            scratch,
            ns,
            nl,
            use_aabb,
            grad,
        )
        _launch(lib, "sc_sum_finalize", num_bh, w, scratch, out_d, ns)
    else:
        store = 1 if store_pair_distance else 0
        pd = (
            _check(pair_distance, "pair_distance", torch.float32, num_bh * layout.num_pairs)
            if store_pair_distance
            else spheres  # 占位：store_pair=0 时 kernel 不写
        )
        _launch(
            lib,
            "sc_max_sphere",
            threads,
            spheres,
            padding,
            offsets,
            entries,
            pair_links,
            aabb,
            vec,
            sparse,
            pd,
            scratch,
            ns,
            nl,
            layout.num_pairs,
            use_aabb,
            store,
        )
        _launch(
            lib, "sc_max_finalize", num_bh, spheres, padding, w, layout.pairs, scratch, out_d, vec,
            sparse, ns, grad,
        )  # fmt: skip
    CALLS[
        "self_collision_distance" if link_layout is None else "self_collision_distance_link_aabb"
    ] += 1


__all__ = [
    "CALLS",
    "STATS",
    "LinkLayout",
    "PairLayout",
    "build_link_layout",
    "build_pair_layout",
    "self_collision_distance_metal",
]
