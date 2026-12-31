# SPDX-License-Identifier: Apache-2.0
"""B 样条 PyPTO-Pro kernel 的公共主机侧层（仅 npu 设备）。

这个模块里**没有** ``@pl.jit``（框架约定一个入口文件只允许一个），只有三个 kernel 模块
:mod:`cannrobo.pypto.bspline`、:mod:`cannrobo.pypto.bspline_time_scaled_dt`、
:mod:`cannrobo.pypto.bspline_backward` 共用的东西：

- **常量表**（基矩阵 ``C_D``、固定节点系数、导数阶因子）做成 npu 上的 fp32 张量，
  按 ``(degree, device)`` 缓存。为什么不写成 kernel 里的字面量：PyPTO 的解析器只看 AST、
  不执行函数体，三个阶数（3/4/5）× 四阶导数的系数矩阵写成字面量就得给每个阶数各写一份
  函数体；做成张量之后**一份 kernel 源码覆盖全部阶数**，支撑宽度 S 与阶数只作为形状常量
  进编译签名。表很小（最大 6×6 = 144 B），L2 常驻，实测不是瓶颈。
- **``float(i)`` 查表**。SIMT 里 ``pl.simt.cast`` 从 ``index`` 类型出发一概被拒
  （``docs/pypto-notes.md`` §3.3），而 B 样条要算 ``t = float(h)/float(steps) - float(h/steps)``，
  三个量都是循环下标或整数除法的结果。对策是传一张 ``idx_f32[i] = float(i)`` 的表，
  用**张量读**代替 cast；张量读出发的 cast 是允许的，但这里连 cast 都不需要。
- **张量检查与扁平化**。所有"按 ``offset * dof + d`` 寻址"的输入（起止状态、``traj_dt``）
  都按一维看待，元素数进编译签名。cuRobo 里这些 buffer 是求解器预分配的，形状稳定，
  首调编译、之后复用。
- **启动配置**。``block_budget()`` 从平台描述符读 Vector 核数（**不硬编码** 56：950PR 有
  28/56 和 32/64 两个只差核数的硅版），worker 数夹在"块预算"和"数据块数"之间。

## fp32 与 fma

:data:`USE_FMA` 决定点积链与固定节点的多项式写成 ``pl.simt.fma`` 还是字面的 ``a * b + c``。
它进 kernel 名，所以两种写法是两份二进制，可以在同一进程里 A/B。实测结论（见
``docs/pypto-notes.md``）：**B 样条这条链必须用 fma**，和 CUDA / Metal 同结论，与自碰撞
那条链（950PR 上两种写法都拿不到逐位一致）相反。所以默认 ``True``。

## 验证边界

pypto / pypto_pro 0.2.1、CANN 9.1.0-beta.1、Ascend950PR（``get_soc_version() == 260``）、
Python 3.12.13、torch 2.12.0 + torch_npu 2.12.0。换任何一项都要重新验证。
"""

import math
from functools import lru_cache

import torch

#: 上游 ``fp32Precision``，``knot_dt`` 的下限。
FP32_PRECISION = 1e-6

#: kernel 支持的阶数（与上游模板实例化、Metal 版一致）。
SUPPORTED_DEGREES = (3, 4, 5)

#: 点积链与固定节点多项式是否写成 ``pl.simt.fma``。见模块 docstring。
USE_FMA = True

#: 均匀 B 样条基矩阵 ``C_D``：``basis = C_D @ [t^D, ..., t, 1]``（``bspline_basis_matrix.cuh``）。
#: 与 :mod:`cannrobo.backends.torch_ref._bspline` 的 ``_BASIS_MATRIX`` 逐字相同。
_BASIS_MATRIX = {
    3: [
        [-1.0 / 6.0, 3.0 / 6.0, -3.0 / 6.0, 1.0 / 6.0],
        [3.0 / 6.0, -6.0 / 6.0, 0.0, 4.0 / 6.0],
        [-3.0 / 6.0, 3.0 / 6.0, 3.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 0.0, 0.0, 0.0],
    ],
    4: [
        [1.0 / 24.0, -4.0 / 24.0, 6.0 / 24.0, -4.0 / 24.0, 1.0 / 24.0],
        [-4.0 / 24.0, 12.0 / 24.0, -6.0 / 24.0, -12.0 / 24.0, 11.0 / 24.0],
        [6.0 / 24.0, -12.0 / 24.0, -6.0 / 24.0, 12.0 / 24.0, 11.0 / 24.0],
        [-4.0 / 24.0, 4.0 / 24.0, 6.0 / 24.0, 4.0 / 24.0, 1.0 / 24.0],
        [1.0 / 24.0, 0.0, 0.0, 0.0, 0.0],
    ],
    5: [
        [-1.0 / 120.0, 5.0 / 120.0, -10.0 / 120.0, 10.0 / 120.0, -5.0 / 120.0, 1.0 / 120.0],
        [5.0 / 120.0, -20.0 / 120.0, 20.0 / 120.0, 20.0 / 120.0, -50.0 / 120.0, 26.0 / 120.0],
        [-10.0 / 120.0, 30.0 / 120.0, 0.0, -60.0 / 120.0, 0.0, 66.0 / 120.0],
        [10.0 / 120.0, -20.0 / 120.0, -20.0 / 120.0, 20.0 / 120.0, 50.0 / 120.0, 26.0 / 120.0],
        [-5.0 / 120.0, 5.0 / 120.0, 10.0 / 120.0, 10.0 / 120.0, 5.0 / 120.0, 1.0 / 120.0],
        [1.0 / 120.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
}

#: 固定节点系数的速度 / 加速度 / 加加速度三行（``bspline_boundary_constraint.cuh``）。
#: 位置行恒为 1 且位置约束在求值前已被减成 0，所以不需要。
_FIXED_KNOT_COEFFS = {
    3: [
        [-1.0, 0.0, 1.0, 2.0],
        [1.0 / 3.0, -1.0 / 6.0, 1.0 / 3.0, 11.0 / 6.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    4: [
        [-3.0 / 2.0, -1.0 / 2.0, 1.0 / 2.0, 3.0 / 2.0, 5.0 / 2.0],
        [11.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0, 11.0 / 12.0, 35.0 / 12.0],
        [-3.0 / 12.0, 1.0 / 12.0, -1.0 / 12.0, 3.0 / 12.0, 25.0 / 12.0],
    ],
    5: [
        [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        [1.75, 0.25, -0.25, 0.25, 1.75, 4.25],
        [-0.833333, 0.083333, 0.0, -0.083333, 0.833333, 3.75],
    ],
}


def support_size(degree):
    """支撑宽度 S = D + 1，顺带校验阶数。

    Raises:
        ValueError: 阶数不在 :data:`SUPPORTED_DEGREES` 里。
    """
    if degree not in SUPPORTED_DEGREES:
        raise ValueError(f"B 样条阶数只支持 {list(SUPPORTED_DEGREES)}，收到 {degree}")
    return degree + 1


def _order_factor(degree):
    """``factor[k][j] = (D-j)(D-j-1)...(D-j-k+1)``，k 阶导数第 j 列的降阶因子。

    j >= S - k 的列在 k 阶导数里不存在，因子置 0——kernel 里仍然会乘进去，
    但 ``fma(0, x, acc) == acc``，所以不需要额外分支（与 ``_bspline.basis_all`` 同构）。
    """
    support = degree + 1
    factor = [[1.0] * support for _ in range(4)]
    for k in range(4):
        for j in range(support):
            if j < support - k:
                for m in range(k):
                    factor[k][j] *= degree - j - m
            else:
                factor[k][j] = 0.0
    return factor


@lru_cache(maxsize=16)
def tables(degree, device):
    """``(basis_coeff, fixed_coeff, order_factor)`` 三张常量表，npu 上的 fp32 张量。

    按 ``(degree, device)`` 缓存：表只由阶数决定，没有别的失效条件。

    Args:
        degree: 样条阶数。
        device: 目标设备（``torch.device``，必须是 npu）。

    Returns:
        ``basis_coeff`` ``(S, S)``、``fixed_coeff`` ``(3, S)``、``order_factor`` ``(4, S)``。
    """
    support_size(degree)

    def put(data):
        return torch.tensor(data, dtype=torch.float32).contiguous().to(device)

    return put(_BASIS_MATRIX[degree]), put(_FIXED_KNOT_COEFFS[degree]), put(_order_factor(degree))


@lru_cache(maxsize=64)
def index_f32(count, device):
    """``idx_f32[i] = float(i)``，长度 ``count``。

    SIMT 里没有 ``index -> fp32`` 的 cast（``pl.simt.cast`` 一概拒绝 ``index`` 源，
    见 ``docs/pypto-notes.md`` §3.3），所以整数转浮点全部走这张表的**张量读**。
    按 ``(count, device)`` 缓存；``count`` 取 ``max`` 之后的一个上界，所以实际上只有
    几个不同的长度。
    """
    return torch.arange(max(count, 1), dtype=torch.float32, device=device).contiguous()


@lru_cache(maxsize=1)
def block_budget():
    """当前 Stream 能用的 Vector block 数，从平台描述符读。

    **不硬编码** 28 / 56：950PR 有 28/56 和 32/64 两个只差核数的硅版，超预算的 worker
    请求会在设备执行前被拒。结果缓存——每次调用都要，而 ``get_platform_info()`` 不便宜。
    """
    from pypto_pro.runtime.platform import get_platform_info

    return int(get_platform_info().vector_core_num)


def blocks(work_items):
    """Host 侧 block 数：**一个 block 一个工作项**，上限是 block 预算。

    给"block 内的线程协作做一个工作项"的 kernel 用（例如
    :mod:`cannrobo.pypto.optimization_lbfgs`——线程沿 ``v_dim`` 展开）。
    和 :func:`workers` 的区别：``workers`` 是"一个**线程**一个工作项"，会把
    ``threads`` 个工作项塞进同一个 block、因此也塞进同一个核。

    超预算时少于 ``work_items`` 个 block，靠 kernel 里沿工作项维的 grid-stride 兜住。
    """
    return max(1, min(block_budget(), int(work_items)))


def workers(work_items, threads):
    """Host 侧 worker 数：不超过 block 预算，也不超过数据块数。

    grid-stride 循环保证 worker 少于数据块时也覆盖全部工作。
    """
    return max(1, min(block_budget(), math.ceil(work_items / threads)))


def check_npu(tensor, name, dtype, numel):
    """输出 / 索引张量必须是 npu 上该 dtype 的连续张量且元素数够，否则直接抛错。

    失败不静默回退——回退会把一个 bug 变成一次"性能没达标"。

    Raises:
        RuntimeError: 设备 / dtype / 连续性 / 元素数任一不满足。
    """
    if tensor.device.type != "npu":
        raise RuntimeError(
            f"cannrobo.pypto.bspline: {name} 必须在 npu 上，现在是 {tensor.device}"
        )
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"cannrobo.pypto.bspline: {name} 的 dtype 应为 {dtype}，现在是 {tensor.dtype}"
        )
    if not tensor.is_contiguous():
        raise RuntimeError(f"cannrobo.pypto.bspline: {name} 必须是连续张量")
    if tensor.numel() < numel:
        raise RuntimeError(
            f"cannrobo.pypto.bspline: {name} 只有 {tensor.numel()} 个元素，至少需要 {numel}"
        )
    return tensor


def flat_f32(tensor, name, numel):
    """只读 fp32 输入 → 一维连续视图（稳态下零拷贝）。"""
    if tensor.requires_grad:
        tensor = tensor.detach()
    if tensor.dtype != torch.float32:
        tensor = tensor.to(torch.float32)
    tensor = tensor.reshape(-1)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return check_npu(tensor, name, torch.float32, numel)


def flat_i32(tensor, name, numel):
    """下标输入 → 一维连续 int32 视图（上游本来就是 int32，稳态下零拷贝）。"""
    tensor = tensor.detach().reshape(-1)
    if tensor.dtype != torch.int32:
        tensor = tensor.to(torch.int32)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return check_npu(tensor, name, torch.int32, numel)


def flat_u8(tensor, name, numel):
    """标志位输入 → 一维连续 uint8 视图（bool 同为单字节，原样复用）。"""
    tensor = tensor.detach().reshape(-1)
    if tensor.dtype == torch.bool:
        tensor = tensor.view(torch.uint8)
    elif tensor.dtype != torch.uint8:
        tensor = tensor.to(torch.uint8)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return check_npu(tensor, name, torch.uint8, numel)


def out_f32(tensor, name, numel):
    """输出 buffer → 一维连续 fp32 视图。

    不连续 / dtype 不对的输出 buffer 直接报错而不是另开一块再拷回：调用方（上游的
    ``launch_*``）给的都是预分配的连续 fp32，真出现别的东西说明调用约定变了。
    """
    view = tensor.view(-1) if tensor.is_contiguous() else tensor
    return check_npu(view, name, torch.float32, numel)


#: 每个 kernel 的启动次数（可观测性）：测试与基准据此确认走了 PyPTO、启动数符合设计。
STATS = {
    "bspline_eval": 0,
    "bspline_time_scaled_dt": 0,
    "bspline_backward": 0,
}

#: 四个入口各自的调用次数。
CALLS = {
    "forward": 0,
    "single_dt": 0,
    "time_scaled_dt": 0,
    "backward": 0,
}

#: 常量缓存（整个 batch 共用的常量张量），按 ``(值, 长度, 设备)`` 缓存，只增不减。
_CONSTS = {}


def const_i32(value, count, device):
    """一张长度 ``count``、全是 ``value`` 的 int32 常量张量（缓存）。

    前向路径用它把"整个 batch 共用的 ``padded_horizon - 1``"喂成和 single_dt 路径
    同形状的逐条轨迹张量，于是两个入口共用**同一份** kernel 源码与同一份二进制
    （见 :mod:`cannrobo.pypto.bspline` 的模块 docstring）。
    """
    key = (int(value), int(count), str(device))
    tensor = _CONSTS.get(key)
    if tensor is None:
        tensor = torch.full((max(count, 1),), int(value), dtype=torch.int32, device=device)
        _CONSTS[key] = tensor
    return tensor


def const_f32(values, device):
    """一张内容为 ``values`` 的 fp32 常量张量（按值缓存）。

    用来把"每次调用都一样的几个浮点标量"（``epsilon`` / dt 上下限 / Wolfe 阈值）喂进
    kernel，而不是做成编译期常量：做成常量会让每一组阈值各编一份二进制；做成张量则
    按值缓存，稳态下零拷贝、零 aten 派发。
    """
    key = (tuple(float(v) for v in values), str(device))
    tensor = _CONSTS.get(key)
    if tensor is None:
        tensor = torch.tensor(list(key[0]), dtype=torch.float32, device=device).contiguous()
        _CONSTS[key] = tensor
    return tensor


def const_flags(values, device):
    """一张内容为 ``values`` 的 int32 常量张量（按值缓存）。

    开关（``strong_wolfe`` / ``stable_mode`` / 是否钳位 …）走张量而不是闭包常量：
    SIMT 里 ``if <闭包 Python bool>:`` 的行为没有保证（解析器不执行函数体），而张量读
    出来的 int32 做条件是实测可行的，还顺带把开关从编译签名里拿掉——**少一个维度的
    特化**，不用为每种开关组合各编一份二进制。
    """
    key = ("flags", tuple(int(v) for v in values), str(device))
    tensor = _CONSTS.get(key)
    if tensor is None:
        tensor = torch.tensor(list(key[1]), dtype=torch.int32, device=device).contiguous()
        _CONSTS[key] = tensor
    return tensor


__all__ = [
    "CALLS",
    "FP32_PRECISION",
    "STATS",
    "SUPPORTED_DEGREES",
    "USE_FMA",
    "block_budget",
    "blocks",
    "check_npu",
    "const_f32",
    "const_flags",
    "const_i32",
    "flat_f32",
    "flat_i32",
    "flat_u8",
    "index_f32",
    "out_f32",
    "support_size",
    "tables",
    "workers",
]
