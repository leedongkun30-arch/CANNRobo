# SPDX-License-Identifier: Apache-2.0
"""``TorchMesh.query_point`` 的 Metal 自定义 kernel（仅 mps 分派）。

:mod:`cannrobo.warp_ref.mesh` 的 torch 版每次查询要 1000 多次小算子派发与 1–2 次主机同步，
网格场景规划里每轮调几百次，派发开销占了总时间九成。这里把整条查询写成"每线程一个查询点"
的 MSL kernel，一次派发、零同步，算法与 torch 版逐分支一致：

1. **落格**：点到有效三角形包围盒的距离不小于 ``max_distance`` 直接判无结果、符号 ``+1``；
   否则落到建网格时的 3D 均匀网格（``TorchMesh._build_cell_grid``），格内点遍历该格的
   候选 CSR，格外点遍历全部有效三角形。
2. **最近点**：对每个候选做 Ericson ``closest_point_to_triangle``（分支顺序、加减乘的次序与
   Warp / torch 版相同；细长三角形已在建网格时剔除），``dist² < best`` 严格比较、候选按序号
   升序遍历，所以并列时取面序号最小的；最后 ``dist² < max_dist²`` 才算找到。
3. **符号**：三轴射线各取投影 2D 均匀网格（``TorchMesh._build_ray_grids``）所在格的候选，
   做 Woop 射线-三角形测试（``Sx = Sy = 0``、``Sz = 1``，``U/V/W`` 直接乘减、与 torch 版一致），
   最近命中（``t`` 严格更小）朝向背面记一票，三票里 ≥ 2 票为内部 ``-1``，否则 ``+1``。
   与 torch 版一样对所有"可能有结果"的点投票，不受 ``max_distance`` 限制。

MSL 里用 ``#pragma METAL fp contract(off)`` 关掉乘加收缩，使算术与 torch 版（逐算子、不融合）
逐位一致，贴面点的 SDF 梯度方向才对得上。

kernel 需要的扁平缓冲（全部 fp32 / int32 / int64、contiguous）由 :func:`buffers` 从
``TorchMesh`` 建网格时已有的张量派生，第一次查询时建好并缓存在 ``mesh._metal_buffers`` 上。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from cannrobo.metal import is_available, load_library

if TYPE_CHECKING:
    from cannrobo.warp_ref.mesh import MeshQueryPoint, TorchMesh

#: 每个线程组的线程数。
GROUP_SIZE = 256

#: 已经由本模块执行的 ``query_point`` 次数（测试与基准用来确认走了 Metal）。
calls = 0

#: :func:`buffers` 里的浮点 / int32 分段名，按拼接顺序（场景碰撞的网格缓冲按此布局）。
FLOAT_SEGMENTS = ("fp", "vabc", "abc", "lo", "hi")
INT_SEGMENTS = ("coff", "cdata", "roff", "rdata")

#: 最近点 + 符号的共用 MSL 片段（不含 ``#include``）：本模块的 ``mesh_query_point`` 与
#: :mod:`cannrobo.metal.scene_collision` 的网格分支都把它拼进各自的库，算法只有这一份。
#: 片段以 ``#pragma METAL fp contract(off)`` 开头，拼接方要把它放在自己"不想被关掉收缩"的代码之后。
#: 入口：``MeshRef``（一个网格的各缓冲指针与格数）、``mesh_closest``、``mesh_sign``。
MESH_QUERY_MSL = r"""
#pragma METAL fp contract(off)

// fp[0..2] lo, fp[3..5] inv_cell, fp[6..8] mesh_lo, fp[9..11] mesh_hi,
// fp[12 + 2*kz + {0,1}] 轴 kz 的 2D 网格原点, fp[18 + 2*kz + {0,1}] 轴 kz 的 1/格长

// Ericson 最近点：返回 (u, v, w)，分支顺序与 Warp closest_point_to_triangle 一致。
static inline float3 closest_uvw(float ax, float ay, float az, float bx, float by, float bz,
                                 float cx, float cy, float cz, float px, float py, float pz) {
    float abx = bx - ax, aby = by - ay, abz = bz - az;
    float acx = cx - ax, acy = cy - ay, acz = cz - az;
    float apx = px - ax, apy = py - ay, apz = pz - az;
    float d1 = abx * apx + aby * apy + abz * apz;
    float d2 = acx * apx + acy * apy + acz * apz;
    float v, w;
    if (d1 <= 0.0f && d2 <= 0.0f) {
        v = 0.0f; w = 0.0f;
        return float3(1.0f - v - w, v, w);
    }
    float bpx = px - bx, bpy = py - by, bpz = pz - bz;
    float d3 = abx * bpx + aby * bpy + abz * bpz;
    float d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0f && d4 <= d3) {
        v = 1.0f; w = 0.0f;
        return float3(1.0f - v - w, v, w);
    }
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        v = d1 / (d1 - d3); w = 0.0f;
        return float3(1.0f - v - w, v, w);
    }
    float cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    float d5 = abx * cpx + aby * cpy + abz * cpz;
    float d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0f && d5 <= d6) {
        v = 0.0f; w = 1.0f;
        return float3(1.0f - v - w, v, w);
    }
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        v = 0.0f; w = d2 / (d2 - d6);
        return float3(1.0f - v - w, v, w);
    }
    float va = d3 * d6 - d5 * d4;
    float e43 = d4 - d3, e56 = d5 - d6;
    if (va <= 0.0f && e43 >= 0.0f && e56 >= 0.0f) {
        w = e43 / (e43 + e56); v = 1.0f - w;
        return float3(1.0f - v - w, v, w);
    }
    float denom = 1.0f / (va + vb + vc);
    v = vb * denom; w = vc * denom;
    return float3(1.0f - v - w, v, w);
}

struct Best { float sq; uint idx; float u; float v; float w; };

// 对一个候选三角形（有效三角形局部序号 t）做最近点并更新严格更小者。
static inline void visit(device const float* vabc, uint t, float px, float py, float pz,
                         thread Best& best) {
    device const float* q = vabc + 9 * t;
    float3 uvw = closest_uvw(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], px, py, pz);
    float u = uvw.x, v = uvw.y, w = uvw.z;
    float dx = (u * q[0] + v * q[3] + w * q[6]) - px;
    float dy = (u * q[1] + v * q[4] + w * q[7]) - py;
    float dz = (u * q[2] + v * q[5] + w * q[8]) - pz;
    float sq = dx * dx + dy * dy + dz * dz;
    if (sq < best.sq) {
        best.sq = sq; best.idx = t; best.u = u; best.v = v; best.w = w;
    }
}

// 轴 kz 的射线 +e_kz：遍历该轴 2D 格的候选做 Woop 测试，返回最近命中是否背面。
static inline bool ray_backface(device const float* abc, device const float* lo,
                                device const float* hi, device const int* roff,
                                device const int* rdata, uint cell, uint kx, uint ky, uint kz,
                                thread const float* p) {
    float px = p[kx], py = p[ky], pz = p[kz];
    float best_t = INFINITY;
    bool back = false;
    int s = roff[cell], e = roff[cell + 1];
    for (int k = s; k < e; ++k) {
        uint t = (uint)rdata[k];
        device const float* l = lo + 3 * t;
        device const float* h = hi + 3 * t;
        if (!(px >= l[kx] && px <= h[kx] && py >= l[ky] && py <= h[ky] && pz <= h[kz])) {
            continue;
        }
        device const float* q = abc + 9 * t;
        float a_x = q[kx] - px, a_y = q[ky] - py;
        float b_x = q[3 + kx] - px, b_y = q[3 + ky] - py;
        float c_x = q[6 + kx] - px, c_y = q[6 + ky] - py;
        float U = c_x * b_y - c_y * b_x;
        float V = a_x * c_y - a_y * c_x;
        float W = b_x * a_y - b_y * a_x;
        float det = U + V + W;
        bool neg = (U < 0.0f) || (V < 0.0f) || (W < 0.0f);
        bool pos = (U > 0.0f) || (V > 0.0f) || (W > 0.0f);
        if ((neg && pos) || det == 0.0f) {
            continue;
        }
        float a_z = q[kz] - pz, b_z = q[3 + kz] - pz, c_z = q[6 + kz] - pz;
        float tt = (U * a_z + V * b_z + W * c_z) / det;
        if (tt < 0.0f) {
            continue;
        }
        if (tt < best_t) {
            best_t = tt;
            back = det < 0.0f;
        }
    }
    return isfinite(best_t) && back;
}

// 一个网格的扁平缓冲（布局见 cannrobo.metal.mesh.buffers）。
struct MeshRef {
    device const float* vabc;   // (Tv, 3, 3) 有效三角形顶点
    device const int* coff;     // (G³+1,) 3D 格候选 CSR
    device const int* cdata;    // (total,)
    device const float* abc;    // (T, 3, 3) 全部三角形顶点（射线测试）
    device const float* lo;     // (T, 3) 外扩后的三角形 AABB
    device const float* hi;     // (T, 3)
    device const int* roff;     // (3·G²+1,) 三轴 2D 格 CSR
    device const int* rdata;    // (total,)
    device const float* fp;     // 24 个浮点参数
    uint g_cell;
    uint g_ray;
    uint n_valid;
};

// 最近点：到有效三角形包围盒的距离 >= max_distance（或没有有效三角形）时返回 false（不可能有
// 结果）；否则遍历候选更新 best 并返回 true，best.sq < max_sq 才算找到。
static inline bool mesh_closest(MeshRef m, float px, float py, float pz, float max_sq,
                                thread Best& best) {
    device const float* fp = m.fp;
    float bx = max(fp[6] - px, 0.0f) + max(px - fp[9], 0.0f);
    float by = max(fp[7] - py, 0.0f) + max(py - fp[10], 0.0f);
    float bz = max(fp[8] - pz, 0.0f) + max(pz - fp[11], 0.0f);
    if (bx * bx + by * by + bz * bz >= max_sq || m.n_valid == 0) {
        return false;
    }
    // 落格
    float rx = floor((px - fp[0]) * fp[3]);
    float ry = floor((py - fp[1]) * fp[4]);
    float rz = floor((pz - fp[2]) * fp[5]);
    float gf = (float)m.g_cell;
    bool inside = rx >= 0.0f && rx < gf && ry >= 0.0f && ry < gf && rz >= 0.0f && rz < gf;
    if (inside) {
        uint cell = ((uint)rx * m.g_cell + (uint)ry) * m.g_cell + (uint)rz;
        int s = m.coff[cell], e = m.coff[cell + 1];
        for (int k = s; k < e; ++k) {
            visit(m.vabc, (uint)m.cdata[k], px, py, pz, best);
        }
    } else {
        for (uint t = 0; t < m.n_valid; ++t) {
            visit(m.vabc, t, px, py, pz, best);
        }
    }
    return true;
}

// 三轴射线投票：>= 2 票背面为内部 -1，否则 +1。
static inline float mesh_sign(MeshRef m, float px, float py, float pz) {
    device const float* fp = m.fp;
    float p[3] = {px, py, pz};
    int vote = 0;
    for (uint kz = 0; kz < 3; ++kz) {
        uint kx = (kz + 1) % 3, ky = (kz + 2) % 3;
        float gr = (float)m.g_ray;
        float cx = clamp(floor((p[kx] - fp[12 + 2 * kz]) * fp[18 + 2 * kz]), 0.0f, gr - 1.0f);
        float cy = clamp(floor((p[ky] - fp[13 + 2 * kz]) * fp[19 + 2 * kz]), 0.0f, gr - 1.0f);
        uint cell = kz * m.g_ray * m.g_ray + (uint)cy * m.g_ray + (uint)cx;
        if (ray_backface(m.abc, m.lo, m.hi, m.roff, m.rdata, cell, kx, ky, kz, p)) {
            ++vote;
        }
    }
    return vote >= 2 ? -1.0f : 1.0f;
}
"""

_SOURCE = (
    r"""
#include <metal_stdlib>
using namespace metal;
"""
    + MESH_QUERY_MSL
    + r"""
// ip[0] g_cell, ip[1] g_ray, ip[2] n_valid, ip[3] n_faces；n 作为标量常量传入
kernel void mesh_query_point(
    device const float* points,      // (N, 3)
    device const float* max_d,       // (N,)
    device const float* vabc,        // (Tv, 3, 3) 有效三角形顶点
    device const long* valid_faces,  // (Tv,) 局部序号 -> 面序号
    device const int* coff,          // (G³+1,) 3D 格候选 CSR
    device const int* cdata,         // (total,)
    device const float* abc,         // (T, 3, 3) 全部三角形顶点（射线测试）
    device const float* lo,          // (T, 3) 外扩后的三角形 AABB
    device const float* hi,          // (T, 3)
    device const int* roff,          // (3·G²+1,) 三轴 2D 格 CSR
    device const int* rdata,         // (total,)
    device const float* fp,          // 24 个浮点参数
    device const uint* ip,           // 4 个整型参数
    constant uint& n,
    device bool* out_result,
    device long* out_face,
    device float* out_closest,       // (N, 3)
    device float* out_f,             // (4, N)：sign、u、v、distance
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n) {
        return;
    }
    MeshRef m = {vabc, coff, cdata, abc, lo, hi, roff, rdata, fp, ip[0], ip[1], ip[2]};
    float px = points[3 * tid], py = points[3 * tid + 1], pz = points[3 * tid + 2];
    float md = max_d[tid];
    float max_sq = md * md;
    device float* out_sign = out_f;
    device float* out_u = out_f + n;
    device float* out_v = out_f + 2 * n;
    device float* out_dist = out_f + 3 * n;
    out_result[tid] = false;
    out_sign[tid] = 1.0f;
    out_face[tid] = -1;
    out_u[tid] = 0.0f;
    out_v[tid] = 0.0f;
    out_closest[3 * tid] = px;
    out_closest[3 * tid + 1] = py;
    out_closest[3 * tid + 2] = pz;
    out_dist[tid] = INFINITY;
    Best best = {INFINITY, 0u, 0.0f, 0.0f, 0.0f};
    if (!mesh_closest(m, px, py, pz, max_sq, best)) {
        return;
    }
    if (best.sq < max_sq) {
        device const float* q = vabc + 9 * best.idx;
        out_result[tid] = true;
        out_face[tid] = valid_faces[best.idx];
        out_u[tid] = best.u;
        out_v[tid] = best.v;
        out_closest[3 * tid] = best.u * q[0] + best.v * q[3] + best.w * q[6];
        out_closest[3 * tid + 1] = best.u * q[1] + best.v * q[4] + best.w * q[7];
        out_closest[3 * tid + 2] = best.u * q[2] + best.v * q[5] + best.w * q[8];
        out_dist[tid] = sqrt(best.sq);
    }
    // 与 torch 版一样对所有"可能有结果"的点投票
    out_sign[tid] = mesh_sign(m, px, py, pz);
}
"""
)



def buffers(mesh: TorchMesh) -> dict[str, Any]:
    """从 ``TorchMesh`` 建网格时的张量派生 kernel 用的扁平缓冲，缓存在 ``mesh._metal_buffers``。

    3D 格候选 CSR（``offsets``、``data`` 都转 int32）与有效三角形顶点 ``(Tv, 3, 3)`` 直接复用；
    三轴 2D 格的定长哨兵表压成 int32 CSR，三角形 AABB 取未重排（``kz = 2``）的那份转成 ``(T, 3)``。
    浮点缓冲（``fp``/``vabc``/``abc``/``lo``/``hi``）与 int32 缓冲（``coff``/``cdata``/``roff``/``rdata``）
    也是 :mod:`cannrobo.metal.scene_collision` 把多个网格拼成两条大缓冲时的分段（见
    ``FLOAT_SEGMENTS`` / ``INT_SEGMENTS``）。``TorchMesh`` 建好后不可变，所以缓存永不失效。

    Raises:
        RuntimeError: 候选 CSR 的总长超出 int32。
    """
    cached = getattr(mesh, "_metal_buffers", None)
    if cached is not None:
        return cached
    dev = mesh.device
    lo, inv_cell, g_cell, coff, cdata, _counts, mesh_lo, mesh_hi = mesh._cells
    origin, rinv, g_ray, table, _comp, lo_t, hi_t, _perm = mesh._ray
    n_t = int(mesh._a.shape[0])
    on = table != n_t
    roff = torch.zeros(table.shape[0] + 1, dtype=torch.int32, device=dev)
    roff[1:] = torch.cumsum(on.sum(1), 0).to(torch.int32)
    rdata = table[on].to(torch.int32)  # 建缓冲时一次同步
    fp = torch.cat(
        (
            lo.reshape(3),
            inv_cell.reshape(3),
            mesh_lo.reshape(3),
            mesh_hi.reshape(3),
            origin.reshape(6),
            rinv.reshape(6),
        )
    ).to(torch.float32)
    ip = torch.tensor(
        [int(g_cell), int(g_ray), int(mesh._num_valid), n_t], dtype=torch.int32, device=dev
    )
    if int(cdata.shape[0]) >= 2**31:
        raise RuntimeError("cannrobo.metal.mesh: 3D 格候选表超过 int32 能表示的长度")
    out = {
        "vabc": mesh._vabc.contiguous(),
        "valid_faces": mesh._valid_faces.to(torch.int64).contiguous(),
        "coff": coff.to(torch.int32).contiguous(),
        "cdata": cdata.to(torch.int32).contiguous(),
        "abc": torch.stack((mesh._a, mesh._b, mesh._c), 1).contiguous(),
        "lo": lo_t[2, :, :n_t].T.contiguous(),
        "hi": hi_t[2, :, :n_t].T.contiguous(),
        "roff": roff.contiguous(),
        "rdata": rdata.contiguous(),
        "fp": fp.contiguous(),
        "ip": ip,
    }
    mesh._metal_buffers = out
    return out


def query_point(mesh: TorchMesh, points: torch.Tensor, max_d: torch.Tensor) -> MeshQueryPoint:
    """用 Metal kernel 做 ``TorchMesh.query_point``；输入须在 mps 上且已整理成 ``(N, 3)`` / ``(N,)``。

    网格没有有效三角形（``mesh._num_valid == 0``）时 ``_cells`` 没有候选表，调用方应走 torch 版。

    Raises:
        RuntimeError: Metal 不可用、点不在 mps 上或网格没有有效三角形（调用方应先判断再分派）。
    """
    from cannrobo.warp_ref.mesh import MeshQueryPoint

    global calls
    if not is_available() or points.device.type != "mps" or mesh._num_valid == 0:
        raise RuntimeError(
            "cannrobo.metal.mesh: 只在 mps 设备、Metal 可用且网格有有效三角形时能用"
        )
    n = int(points.shape[0])
    dev = points.device
    # kernel 对每个线程写满全部输出，所以用 empty；sign/u/v/distance 合成一个 (4, N) 缓冲再
    # unbind，少几次分配派发（整次查询 8 次 aten 派发：detach、view、full、3 次 empty、unbind）
    result = torch.empty(n, dtype=torch.bool, device=dev)
    face = torch.empty(n, dtype=torch.int64, device=dev)
    closest = torch.empty(n, 3, dtype=torch.float32, device=dev)
    flt = torch.empty(4, n, dtype=torch.float32, device=dev)
    if n:
        buf = buffers(mesh)
        lib = load_library("mesh_query_point", _SOURCE)
        lib.mesh_query_point(
            points.contiguous(),
            max_d.contiguous(),
            buf["vabc"],
            buf["valid_faces"],
            buf["coff"],
            buf["cdata"],
            buf["abc"],
            buf["lo"],
            buf["hi"],
            buf["roff"],
            buf["rdata"],
            buf["fp"],
            buf["ip"],
            n,
            result,
            face,
            closest,
            flt,
            threads=n,
            group_size=min(GROUP_SIZE, n),
        )
    calls += 1
    sign, u, v, dist = flt.unbind(0)
    return MeshQueryPoint(result, sign, face, u, v, closest, dist)


__all__ = [
    "FLOAT_SEGMENTS",
    "GROUP_SIZE",
    "INT_SEGMENTS",
    "MESH_QUERY_MSL",
    "buffers",
    "calls",
    "query_point",
]
