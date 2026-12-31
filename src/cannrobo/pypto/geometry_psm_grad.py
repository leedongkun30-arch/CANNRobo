# SPDX-License-Identifier: Apache-2.0
"""per-sphere-max 模式的梯度 kernel（仅 npu 设备）。

复刻 ``finalize_per_sphere_max_collision_distance`` 的无原子版本。每个线程负责一个
``(batch·horizon, 球)``，梯度由两部分组成：

1. 本球自己的最大 partner（由 :mod:`cannrobo.pypto.geometry` 的逐球 kernel 选出）
   贡献 ``w * (p_partner - p_self)``；
2. 每个把**本球**当作最大 partner 的邻球 q 贡献 ``-w * (p_self - p_q)``。

两者都成立时（互为最大）各累加一次，与上游 ``atomicAdd`` 两次的结果相同。累加顺序是
"自己的 partner，然后按 CSR 条目序（即 pair 下标升序）的邻球"，与
:mod:`cannrobo.metal.geometry` 的 ``sc_psm_grad`` 完全一致，所以结果逐位确定。

需要邻球的归约结果，所以必须是逐球 kernel 之后的**另一次** kernel 启动：SIMT 只有
block 内 ``syncthreads``，没有跨 block 屏障。清陈旧行已经在逐球 kernel 里做完，这里
只写被触碰的行。

验证边界同 :mod:`cannrobo.pypto.geometry`。
"""

from functools import lru_cache

import torch

from cannrobo import pypto
from cannrobo.pypto.geometry import block_budget

#: 一个 block 的线程数，与逐球 kernel 保持一致（选 512 的实测依据见那边）。
THREADS = 512


def _build(num_bh, nspheres, num_pairs):
    """造 per-sphere-max 的梯度 kernel。所有参数都是编译期常量。

    Args:
        num_bh: ``batch * horizon``。
        nspheres: 球数。
        num_pairs: 球体对数。

    Returns:
        ``@pl.jit`` 装饰的 kernel 对象。
    """
    import pypto_pro.language as pl

    fp32 = pl.DT_FP32
    int32 = pl.DT_INT32
    uint8 = pl.DT_UINT8
    num_rows = num_bh * nspheres
    num_entries = max(2 * num_pairs, 1)

    @pl.simt.function(max_threads=THREADS)
    def body(
        spheres,
        padding,
        weight,
        csr_offsets,
        csr_entries,
        out_vec,
        sparse,
        best_value,
        best_index,
    ):
        wgt = weight[0]
        start = pl.simt.block_idx().x * THREADS + pl.simt.linear_thread_idx()
        step = pl.simt.grid_dim().x * pl.simt.block_dim().x
        for row in pl.range(start, num_rows, step):
            bh = row // nspheres
            s = row - bh * nspheres
            base = bh * nspheres
            ax = spheres[bh, s, 0]
            ay = spheres[bh, s, 1]
            az = spheres[bh, s, 2]
            grad_x = 0.0
            grad_y = 0.0
            grad_z = 0.0
            touched = 0

            own = best_value[row]
            if own > 0.0:
                q = best_index[row]
                grad_x = grad_x + wgt * (spheres[bh, q, 0] - ax)
                grad_y = grad_y + wgt * (spheres[bh, q, 1] - ay)
                grad_z = grad_z + wgt * (spheres[bh, q, 2] - az)
                touched = 1

            for e in pl.range(csr_offsets[s], csr_offsets[s + 1]):
                q = csr_entries[e, 0]
                if best_value[base + q] > 0.0 and best_index[base + q] == s:
                    grad_x = grad_x - wgt * (ax - spheres[bh, q, 0])
                    grad_y = grad_y - wgt * (ay - spheres[bh, q, 1])
                    grad_z = grad_z - wgt * (az - spheres[bh, q, 2])
                    touched = 1

            if touched != 0 and wgt != 0.0:
                out_vec[row, 0] = grad_x
                out_vec[row, 1] = grad_y
                out_vec[row, 2] = grad_z
                out_vec[row, 3] = -wgt
                sparse[row] = 1

    @pl.jit(name=f"curobo_sc_psm_grad_{_SHA}_t{THREADS}")
    def kernel(
        spheres: pl.Tensor[[num_bh, nspheres, 4], fp32],
        padding: pl.Tensor[[nspheres], fp32],
        weight: pl.Tensor[[1], fp32],
        csr_offsets: pl.Tensor[[nspheres + 1], int32],
        csr_entries: pl.Tensor[[num_entries, 3], int32],
        out_vec: pl.Tensor[[num_rows, 4], fp32],
        sparse: pl.Tensor[[num_rows], uint8],
        best_value: pl.Tensor[[num_rows], fp32],
        best_index: pl.Tensor[[num_rows], int32],
    ):
        with pl.section_vector():
            pl.simt.launch(
                body,
                threads=THREADS,
                args=(
                    spheres,
                    padding,
                    weight,
                    csr_offsets,
                    csr_entries,
                    out_vec,
                    sparse,
                    best_value,
                    best_index,
                ),
            )

    return kernel


#: ``_build`` 的实际源码哈希，戳进 kernel 名里治 II-12 的缓存复用。
_SHA = pypto.source_sha(_build)

#: 作者登记的哈希，改了 :func:`_build` 必须同步更新。
PSM_GRAD_SOURCE_SHA = "a3ed2a1e43480475"

pypto.register("sc_psm_grad", _build, PSM_GRAD_SOURCE_SHA)
# 导入期校验一次；放进调用路径会很贵，见 :mod:`cannrobo.pypto.geometry`。
pypto.assert_fresh("sc_psm_grad")

_make_kernel = lru_cache(maxsize=32)(_build)


def _workers(work_items: int) -> int:
    """Host 侧 worker 数，规则与 :func:`cannrobo.pypto.geometry._workers` 相同。"""
    return max(1, min(block_budget(), -(-work_items // THREADS)))


def launch(
    spheres: torch.Tensor,
    padding: torch.Tensor,
    weight: torch.Tensor,
    layout,
    out_vec: torch.Tensor,
    sparse: torch.Tensor,
    best_value: torch.Tensor,
    best_index: torch.Tensor,
    num_bh: int,
) -> None:
    """启动 per-sphere-max 的梯度 kernel。张量已由调用方检查。

    Args:
        layout: :class:`cannrobo.pypto.geometry.PairLayout`。
    """
    kernel = _make_kernel(num_bh, layout.num_spheres, layout.num_pairs)
    workers = _workers(num_bh * layout.num_spheres)
    kernel[None, workers](
        spheres,
        padding,
        weight,
        layout.csr_offsets,
        layout.csr_entries,
        out_vec,
        sparse,
        best_value,
        best_index,
    )


__all__ = ["PSM_GRAD_SOURCE_SHA", "THREADS", "launch"]
