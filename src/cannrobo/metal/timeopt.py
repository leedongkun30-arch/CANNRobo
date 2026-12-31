# SPDX-License-Identifier: Apache-2.0
"""时间最优重定时路径采样与完整样条插值的 Metal 自定义 kernel（仅 mps 分派）。

两个 kernel 是上游 ``kernels/trajectory/timeopt/`` 的直译，每线程一个 ``(batch, 采样点)``，
关节维在线程内串行：

- ``sample_with_progress``（``timeopt_path_kernel.cuh``）：物理时刻反解进度、三次 B 样条求值、
  链式法则、参考进度；失败轨迹与非有限时刻写 NaN，区间外或静止轨迹的导数写 0。
- ``interpolate_spline``（``trajectory_spline_kernel.cuh``）：完整控制点按 ``dt`` 等间隔插值，
  均匀时间律与时间最优时间律共用一个 kernel（``retimed`` 标志）。

共用的 ``timing_state`` / ``progress_at_time``（``timeopt_path_helpers.cuh``）：二分找 cell、
线性初值、5 步安全 Newton，每步 6 点 Gauss-Legendre 求积，全部在线程内完成。

求解器的四项点积使用 Metal 的显式 fma 链，每个线程写一个点积。
另有一个逐元素 ``fma3`` kernel（:func:`fma`）：timeopt 求解器的 torch 实现
（``backends/torch_ref/timeopt_solver.py``）在 mps 上用它代替 Dekker 两积模拟的 fma，
一次启动替掉二十多个算子，且是硬件 fma（与 nvcc 的收缩逐位相同，没有模拟的平局误差）。

数值约定：fp32，``#pragma METAL fp math_mode(safe)`` 关掉 fast-math 的重结合与隐式乘加收缩；
需要与 nvcc 收缩一致的累加链显式写 ``fma``，位置与 torch 参考实现
（``backends/torch_ref/trajectory_timeopt.py``，其 docstring 列出了哪些链对齐必须）一一对应，
其余表达式逐算子舍入。``fmaxf`` / ``fminf`` 的 NaN 语义（一侧 NaN 取另一侧）显式写出，
不依赖 MSL ``max`` / ``min`` 对 NaN 的行为。``rsqrtf`` 写成 ``1 / precise::sqrt``，与 torch cpu
的 ``rsqrt`` 相同。

启动次数记在 :data:`LAUNCH_COUNTS`；环境变量 ``CANNROBO_METAL_TIMEOPT=0`` 可关闭分派
（回到 torch 实现做 A/B）。编译或启动失败直接抛异常，不静默回退。
"""

from __future__ import annotations

import os

import torch

from cannrobo.metal import is_available, load_library

#: 每个 kernel 的启动次数（``sample`` / ``interpolate`` / ``fma``），只用于观测。
LAUNCH_COUNTS: dict[str, int] = {"sample": 0, "interpolate": 0, "fma": 0, "dot4": 0}


def is_enabled() -> bool:
    """Metal timeopt kernel 是否可用且未被 ``CANNROBO_METAL_TIMEOPT=0`` 关闭。"""
    return os.getenv("CANNROBO_METAL_TIMEOPT", "1") != "0" and is_available()


def should_dispatch(tensor: torch.Tensor) -> bool:
    """``tensor`` 在 mps 上且 Metal timeopt kernel 可用时返回 True。"""
    return tensor.device.type == "mps" and is_enabled()


MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)

// C 的 fmaxf / fminf：一侧为 NaN 时取另一侧。
inline float fmaxf_c(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : (a < b ? b : a)); }
inline float fminf_c(float a, float b) { return isnan(a) ? b : (isnan(b) ? a : (b < a ? b : a)); }

struct TimingState { float x; float x_s; float x_ss; };

// timing_state：静态多项式表 (spans_t, 4, count) 上求平方速度及其一、二阶导。
inline TimingState timing_state(
    device const float* polynomial, device const float* timing, int spans_t, int count, float s)
{
    const int span = min(spans_t - 1, max(0, int(s * float(spans_t))));
    const float local = s - float(span) / float(spans_t);
    float a[4];
    for (int power = 0; power < 4; ++power) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) {
            acc = fma(polynomial[(span * 4 + power) * count + span + k], timing[span + k], acc);
        }
        a[power] = acc;
    }
    TimingState r;
    r.x = fma(fma(fma(a[0], local, a[1]), local, a[2]), local, a[3]);
    r.x_s = fma(fma(3.0f * a[0], local, 2.0f * a[1]), local, a[2]);
    r.x_ss = fma(6.0f * a[0], local, 2.0f * a[1]);
    return r;
}

// progress_at_time：物理时刻反解进度；返回 s，并把 s 处的 timing_state 写进 state。
inline float progress_at_time(
    device const float* polynomial, device const float* timing, device const float* nodes,
    device const float* weights, device const float* time, int spans_t, int count,
    int quadrature, int intervals, float requested, thread TimingState& state)
{
    const float eps = 1e-20f;
    const float duration = time[intervals];
    const float target = fminf_c(duration, fmaxf_c(0.0f, requested));
    int lo = 0, hi = intervals;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (time[mid] <= target) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int cell = min(lo, intervals - 1);
    const float left = float(cell) / float(intervals);
    const float right = float(cell + 1) / float(intervals);
    const float t_cell = time[cell];
    float s = left + (right - left) * (target - t_cell) / fmaxf_c(time[cell + 1] - t_cell, eps);
    for (int iteration = 0; iteration < 5; ++iteration) {
        float elapsed = 0.0f;
        for (int k = 0; k < quadrature; ++k) {
            const TimingState q =
                timing_state(polynomial, timing, spans_t, count, fma(s - left, nodes[k], left));
            elapsed = fma(1.0f / precise::sqrt(fmaxf_c(q.x, eps)), weights[k], elapsed);
        }
        const TimingState c = timing_state(polynomial, timing, spans_t, count, s);
        const float residual = fma(s - left, elapsed, t_cell) - target;
        s = fmaxf_c(left, fminf_c(right, s - residual * precise::sqrt(fmaxf_c(c.x, eps))));
    }
    s = target <= 0.0f ? 0.0f : (target >= duration ? 1.0f : s);
    state = timing_state(polynomial, timing, spans_t, count, s);
    return s;
}

struct CubicContext {
    float position[4];
    float velocity[4];
    float acceleration[4];
    float knot_dt;
    float knot_dt_2;
    float knot_dt_3;
};

// BSplineBasisPolynomial<3> 的三组基函数（jerk 基为常数 -1, 3, -3, 1）。
inline CubicContext cubic_context(float t, int spans) {
    CubicContext c;
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float one_t = 1.0f - t;
    c.position[0] = one_t * one_t * one_t / 6.0f;
    c.position[1] = (3.0f * t3 - 6.0f * t2 + 4.0f) / 6.0f;
    c.position[2] = (-3.0f * t3 + 3.0f * t2 + 3.0f * t + 1.0f) / 6.0f;
    c.position[3] = t3 / 6.0f;
    c.velocity[0] = -3.0f * one_t * one_t / 6.0f;
    c.velocity[1] = (9.0f * t2 - 12.0f * t) / 6.0f;
    c.velocity[2] = (-9.0f * t2 + 6.0f * t + 3.0f) / 6.0f;
    c.velocity[3] = 3.0f * t2 / 6.0f;
    c.acceleration[0] = 6.0f * one_t / 6.0f;
    c.acceleration[1] = (18.0f * t - 12.0f) / 6.0f;
    c.acceleration[2] = (-18.0f * t + 6.0f) / 6.0f;
    c.acceleration[3] = 6.0f * t / 6.0f;
    c.knot_dt = 1.0f / float(spans);
    c.knot_dt_2 = c.knot_dt * c.knot_dt;
    c.knot_dt_3 = c.knot_dt * c.knot_dt * c.knot_dt;
    return c;
}

struct JointValues { float v[4]; };

// 支撑窗口求位置与对进度的导数，再按链式法则换成对物理时间的导数。
inline JointValues joint_values(
    thread const float* support, thread const CubicContext& c, float speed,
    thread const TimingState& state)
{
    float p = 0.0f, v = 0.0f, a = 0.0f, j = 0.0f;
    const float jerk_basis[4] = {-1.0f, 3.0f, -3.0f, 1.0f};
    for (int k = 0; k < 4; ++k) {
        const float centered = support[k] - support[0];
        p = fma(support[k], c.position[k], p);
        v = fma(centered, c.velocity[k], v);
        a = fma(centered, c.acceleration[k], a);
        j = fma(centered, jerk_basis[k], j);
    }
    v = v / c.knot_dt;
    a = a / c.knot_dt_2;
    j = j / c.knot_dt_3;
    JointValues r;
    r.v[0] = p;
    r.v[1] = v * speed;
    r.v[2] = a * state.x + 0.5f * v * state.x_s;
    r.v[3] = speed * (j * state.x + 1.5f * a * state.x_s + 0.5f * v * state.x_ss);
    return r;
}

kernel void sample_with_progress(
    device const float* controls [[buffer(0)]],
    device const float* start [[buffer(1)]],
    device const float* goal [[buffer(2)]],
    device const float* timing [[buffer(3)]],
    device const float* polynomial [[buffer(4)]],
    device const float* nodes [[buffer(5)]],
    device const float* weights [[buffer(6)]],
    device const float* time [[buffer(7)]],
    device const float* requested_times [[buffer(8)]],
    device const uchar* success [[buffer(9)]],
    device const uchar* stationary [[buffer(10)]],
    device float* output [[buffer(11)]],
    device float* progress [[buffer(12)]],
    constant int& batch [[buffer(13)]],
    constant int& samples [[buffer(14)]],
    constant int& dof [[buffer(15)]],
    constant int& knots [[buffer(16)]],
    constant int& intervals [[buffer(17)]],
    constant int& start_offset [[buffer(18)]],
    constant int& spans_t [[buffer(19)]],
    constant int& count [[buffer(20)]],
    constant int& quadrature [[buffer(21)]],
    uint tid [[thread_position_in_grid]])
{
    const int idx = int(tid);
    if (idx >= batch * samples) {
        return;
    }
    const int b = idx / samples;
    const int plane = batch * samples * dof;
    const float requested = requested_times[idx];
    device const float* lane_time = time + b * (intervals + 1);
    const float duration = lane_time[intervals];
    TimingState state;
    const float s = progress_at_time(
        polynomial, timing + b * count, nodes, weights, lane_time, spans_t, count, quadrature,
        intervals, requested, state);
    const float speed = precise::sqrt(fmaxf_c(0.0f, state.x));
    const int spans = knots + 3 - start_offset;
    const float coordinate = s * float(spans);
    progress[idx] = fminf_c(
        1.0f, fmaxf_c(0.0f, (coordinate + float(start_offset) - 1.0f) / float(knots + 2)));
    const int segment = min(int(coordinate), spans - 1);
    const CubicContext context = cubic_context(coordinate - float(segment), spans);
    const bool tail = requested < 0.0f || requested > duration || stationary[b] != 0;
    const bool invalid = success[b] == 0 || !isfinite(requested);
    const float nan_value = float(NAN);
    for (int j = 0; j < dof; ++j) {
        float support[4];
        for (int k = 0; k < 4; ++k) {
            const int ci = segment + start_offset + k;
            support[k] = ci < 4 ? start[(b * 4 + ci) * dof + j]
                                : (ci >= knots + 3 ? goal[b * dof + j]
                                                   : controls[(b * knots + ci - 4) * dof + j]);
        }
        const JointValues values = joint_values(support, context, speed, state);
        for (int k = 0; k < 4; ++k) {
            output[k * plane + idx * dof + j] =
                invalid ? nan_value : (tail && k > 0 ? 0.0f : values.v[k]);
        }
    }
}

kernel void interpolate_spline(
    device const float* controls [[buffer(0)]],
    device const float* knot_dt [[buffer(1)]],
    device const float* timing [[buffer(2)]],
    device const float* time [[buffer(3)]],
    device const float* polynomial [[buffer(4)]],
    device const float* nodes [[buffer(5)]],
    device const float* weights [[buffer(6)]],
    device float* output [[buffer(7)]],
    constant int& control_count [[buffer(8)]],
    constant int& dof [[buffer(9)]],
    constant int& samples [[buffer(10)]],
    constant int& time_points [[buffer(11)]],
    constant int& retimed [[buffer(12)]],
    constant float& output_dt [[buffer(13)]],
    constant int& spans_t [[buffer(14)]],
    constant int& count [[buffer(15)]],
    constant int& quadrature [[buffer(16)]],
    uint tid [[thread_position_in_grid]])
{
    const int i = int(tid);
    if (i >= samples) {
        return;
    }
    const int spans = control_count - 3;
    const int plane = samples * dof;
    const float duration = retimed != 0 ? time[time_points - 1] : knot_dt[0] * float(spans);
    const float requested = i == samples - 1 ? duration : fminf_c(duration, float(i) * output_dt);
    TimingState state;
    state.x = duration > 0.0f ? 1.0f / (duration * duration) : 0.0f;
    state.x_s = 0.0f;
    state.x_ss = 0.0f;
    float s = 0.0f;
    if (retimed != 0) {
        if (duration != 0.0f) {
            s = progress_at_time(
                polynomial, timing, nodes, weights, time, spans_t, count, quadrature,
                time_points - 1, requested, state);
        }
    } else if (duration > 0.0f) {
        s = requested / duration;
    }
    const float coordinate = fminf_c(1.0f, fmaxf_c(0.0f, s)) * float(spans);
    const int segment = min(int(coordinate), spans - 1);
    const CubicContext context = cubic_context(coordinate - float(segment), spans);
    const float speed = precise::sqrt(fmaxf_c(0.0f, state.x));
    for (int j = 0; j < dof; ++j) {
        float support[4];
        for (int k = 0; k < 4; ++k) {
            support[k] = controls[(segment + k) * dof + j];
        }
        const JointValues values = joint_values(support, context, speed, state);
        for (int k = 0; k < 4; ++k) {
            output[k * plane + i * dof + j] = values.v[k];
        }
    }
}

kernel void dot4(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], uint tid [[thread_position_in_grid]])
{
    const uint i = tid * 4;
    float acc = fma(a[i], b[i], a[i+1] * b[i+1]);
    acc = fma(a[i+2], b[i+2], acc);
    out[tid] = fma(a[i+3], b[i+3], acc);
}

// 逐元素 fma(a, b, c)，带广播。flags 的 bit0/1/2 表示 a/b/c 是标量常量（取 sa/sb/sc，不读对应
// buffer）；bit3 表示需要广播：meta = [ndim, 输出形状[ndim], a 步长[ndim], b 步长[ndim],
// c 步长[ndim]]（步长以元素计，被广播的维为 0），否则三个 buffer 与输出逐元素对应。
kernel void fma3(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const int* meta [[buffer(4)]],
    constant float& sa [[buffer(5)]],
    constant float& sb [[buffer(6)]],
    constant float& sc [[buffer(7)]],
    constant int& flags [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    uint ia = tid, ib = tid, ic = tid;
    if ((flags & 8) != 0) {
        const int ndim = meta[0];
        uint rem = tid;
        ia = 0; ib = 0; ic = 0;
        for (int d = ndim - 1; d >= 0; --d) {
            const uint size = uint(meta[1 + d]);
            const uint i = rem % size;
            rem /= size;
            ia += i * uint(meta[1 + ndim + d]);
            ib += i * uint(meta[1 + 2 * ndim + d]);
            ic += i * uint(meta[1 + 3 * ndim + d]);
        }
    }
    const float x = (flags & 1) != 0 ? sa : a[ia];
    const float y = (flags & 2) != 0 ? sb : b[ib];
    const float z = (flags & 4) != 0 ? sc : c[ic];
    out[tid] = fma(x, y, z);
}
"""


def _f32(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """fp32 连续输入；``compile_shader`` 不检查 dtype，必须在这里保证。"""
    if tensor.dtype != torch.float32:
        raise TypeError(f"Metal timeopt kernel 只支持 fp32，{name} 为 {tensor.dtype}")
    return tensor.contiguous()


def _flag(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """bool / uint8 连续输入（MSL 侧按 ``uchar`` 读）。"""
    if tensor.dtype not in (torch.bool, torch.uint8):
        raise TypeError(f"Metal timeopt kernel 需要 {name} 为 bool/uint8，实际 {tensor.dtype}")
    return tensor.contiguous()


def launch_sample(
    controls: torch.Tensor,
    start: torch.Tensor,
    goal: torch.Tensor,
    timing: torch.Tensor,
    polynomial: torch.Tensor,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    time: torch.Tensor,
    requested: torch.Tensor,
    success: torch.Tensor,
    stationary: torch.Tensor,
    output: torch.Tensor,
    progress: torch.Tensor,
    start_offset: int,
) -> None:
    """启动 ``sample_with_progress`` kernel，结果原地写入 ``output (4,B,N,D)`` 与 ``progress (B,N)``。

    参数含义与 :func:`cannrobo.backends.torch_ref.trajectory_timeopt.sample` 相同。
    非连续的输出缓冲先写临时张量再 ``copy_`` 回去。
    """
    batch, knots, dof = controls.shape
    samples = requested.shape[1]
    if start.shape[1] != 4 or polynomial.shape[1] != 4:
        raise RuntimeError("Metal timeopt kernel 只支持三次样条（支撑宽度 4）")
    if output.dtype != torch.float32 or progress.dtype != torch.float32:
        raise TypeError("Metal timeopt kernel 的输出缓冲必须是 fp32")
    out = output if output.is_contiguous() else output.contiguous()
    prog = progress if progress.is_contiguous() else progress.contiguous()
    load_library("timeopt", MSL_SOURCE).sample_with_progress(
        _f32(controls, "controls"),
        _f32(start, "start"),
        _f32(goal, "goal"),
        _f32(timing, "timing"),
        _f32(polynomial, "polynomial"),
        _f32(nodes, "nodes"),
        _f32(weights, "weights"),
        _f32(time, "time"),
        _f32(requested, "requested"),
        _flag(success, "success"),
        _flag(stationary, "stationary"),
        out,
        prog,
        int(batch),
        int(samples),
        int(dof),
        int(knots),
        int(time.shape[1] - 1),
        int(start_offset),
        int(polynomial.shape[0]),
        int(polynomial.shape[2]),
        int(nodes.shape[0]),
        threads=batch * samples,
    )
    if out is not output:
        output.copy_(out)
    if prog is not progress:
        progress.copy_(prog)
    LAUNCH_COUNTS["sample"] += 1


def launch_interpolate_spline(
    points: torch.Tensor,
    knot_dt: torch.Tensor | None,
    timing: torch.Tensor | None,
    time: torch.Tensor | None,
    polynomial: torch.Tensor,
    nodes: torch.Tensor,
    weights: torch.Tensor,
    samples: int,
    dt: float,
) -> torch.Tensor:
    """启动 ``interpolate_spline`` kernel，返回新分配的 ``(4, 1, N, D)``。

    Args:
        points: 完整控制点 ``(1, C, D)``。
        knot_dt: 均匀时间律的节点间隔（只读第 0 个元素）；时间最优时间律下传 None。
        timing: 时间律系数 ``(1, 32)``；均匀时间律下传 None。
        time: 累计秒数 ``(1, G)``；均匀时间律下传 None。
        polynomial: 静态多项式表。
        nodes: 求积点。
        weights: 求积权重。
        samples: 采样点数。
        dt: 采样间隔（秒），按 fp32 传入 kernel。
    """
    if points.shape[0] != 1:
        raise RuntimeError(f"interpolate_spline 只支持单条轨迹，实际 batch {points.shape[0]}")
    retimed = knot_dt is None
    if retimed and (timing is None or time is None):
        raise RuntimeError("时间最优时间律需要 timing 与 time")
    output = points.new_empty((4, 1, samples, points.shape[2]))
    controls = _f32(points, "control_points")
    # 未用到的缓冲用 controls 占位（kernel 按 retimed 标志不会读它们）。
    load_library("timeopt", MSL_SOURCE).interpolate_spline(
        controls,
        controls if retimed else _f32(knot_dt, "knot_dt"),
        _f32(timing, "timing") if retimed else controls,
        _f32(time, "time") if retimed else controls,
        _f32(polynomial, "polynomial"),
        _f32(nodes, "nodes"),
        _f32(weights, "weights"),
        output,
        int(points.shape[1]),
        int(points.shape[2]),
        int(samples),
        int(time.shape[1]) if retimed else 0,
        int(retimed),
        float(dt),
        int(polynomial.shape[0]),
        int(polynomial.shape[2]),
        int(nodes.shape[0]),
        threads=samples,
    )
    LAUNCH_COUNTS["interpolate"] += 1
    return output


#: 广播元数据缓存：``(输出形状, a 形状, b 形状, c 形状) -> int32 设备张量``（调用点有限，不会增长）。
_BROADCAST_META: dict[tuple, torch.Tensor] = {}


def _broadcast_meta(
    shape: tuple[int, ...], shapes: tuple[tuple[int, ...] | None, ...], device: torch.device
) -> torch.Tensor:
    """``fma3`` 的广播元数据 ``[ndim, 输出形状, 三个操作数的元素步长]``，按形状缓存在设备上。"""
    key = (shape, shapes, str(device))
    meta = _BROADCAST_META.get(key)
    if meta is None:
        ndim = len(shape)
        values = [ndim, *shape]
        for operand_shape in shapes:
            strides = [0] * ndim
            if operand_shape is not None:
                step = 1
                lead = ndim - len(operand_shape)
                for d in range(len(operand_shape) - 1, -1, -1):
                    strides[lead + d] = step if operand_shape[d] != 1 else 0
                    step *= operand_shape[d]
            values.extend(strides)
        meta = torch.tensor(values, dtype=torch.int32, device=device)
        _BROADCAST_META[key] = meta
    return meta


def dot4(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """按 CUDA 的乘加顺序求四项点积，支持前导维广播与切片输入。"""
    if a.device.type != "mps" or b.device != a.device:
        raise ValueError("dot4 需要同一 MPS 设备上的输入")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise TypeError("dot4 需要两个 fp32 张量")
    if a.shape[-1:] != (4,) or b.shape[-1:] != (4,):
        raise ValueError("dot4 的末维必须为 4")
    a, b = torch.broadcast_tensors(a, b)
    out = a.new_empty(a.shape[:-1])
    if out.numel():
        load_library("timeopt", MSL_SOURCE).dot4(
            a.contiguous(), b.contiguous(), out, threads=out.numel()
        )
        LAUNCH_COUNTS["dot4"] += 1
    return out


def fma(
    a: torch.Tensor | float, b: torch.Tensor | float, c: torch.Tensor | float
) -> torch.Tensor:
    """逐元素硬件 ``fma(a, b, c)``，带广播；一次 kernel 启动代替 Dekker 模拟的二十多个算子。

    Args:
        a: fp32 mps 张量或 python 标量。
        b: 同上。
        c: 同上；三者至少有一个是张量。

    Returns:
        广播形状的新 fp32 张量。python 标量作为常量传入 kernel；形状与输出不同的张量操作数
        在 kernel 里按步长广播（不先 ``expand`` 再拷贝），非连续的操作数先 ``contiguous``。
    """
    operands = (a, b, c)
    tensors = [x for x in operands if isinstance(x, torch.Tensor)]
    if not tensors:
        raise TypeError("fma 至少需要一个张量操作数")
    shape = tuple(torch.broadcast_shapes(*[x.shape for x in tensors]))
    output = tensors[0].new_empty(shape)
    if output.numel() == 0:
        return output
    flags = 0
    scalars = [0.0, 0.0, 0.0]
    buffers = [output, output, output]
    shapes: list[tuple[int, ...] | None] = [None, None, None]
    broadcast = False
    for index, operand in enumerate(operands):
        if not isinstance(operand, torch.Tensor):
            flags |= 1 << index
            scalars[index] = float(operand)
            continue
        if operand.dtype != torch.float32:
            raise TypeError(f"Metal fma 只支持 fp32，第 {index} 个操作数为 {operand.dtype}")
        buffers[index] = operand.contiguous()
        shapes[index] = tuple(operand.shape)
        broadcast = broadcast or shapes[index] != shape
    meta = output
    if broadcast:
        flags |= 8
        meta = _broadcast_meta(shape, tuple(shapes), output.device)
    load_library("timeopt", MSL_SOURCE).fma3(
        buffers[0],
        buffers[1],
        buffers[2],
        output,
        meta,
        scalars[0],
        scalars[1],
        scalars[2],
        flags,
        threads=output.numel(),
    )
    LAUNCH_COUNTS["fma"] += 1
    return output


__all__ = [
    "LAUNCH_COUNTS",
    "MSL_SOURCE",
    "fma",
    "is_enabled",
    "launch_interpolate_spline",
    "launch_sample",
    "should_dispatch",
]
