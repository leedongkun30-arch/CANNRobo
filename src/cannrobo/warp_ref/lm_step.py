# SPDX-License-Identifier: Apache-2.0
"""``_lm_solve_tiled`` Warp tile kernel（``optim/util/levenberg_marquardt_step.py``）的纯 torch 替代。

上游 ``LevenbergMarquardtStep.__call__`` 用 ``wp.launch_tiled`` 对每个问题做一次
Levenberg-Marquardt 更新（``enable_backward=False``，无反向）：

.. math::

    A = J^T J + \\lambda I,\\quad \\delta = -A^{-1} J^T r,\\quad
    q' = q + \\delta,\\quad
    \\text{pred} = \\tfrac{1}{2}\\, \\delta^T (\\lambda \\delta - J^T r)

Warp 版用 tile Cholesky 分解求解；这里用 ``torch.linalg.cholesky`` 加两次
``torch.linalg.solve_triangular`` 批量求解（见 :func:`_cholesky_solve`——与
``torch.cholesky_solve`` 逐位相同，但昇腾上可被 NPUGraph 捕获），fp32，设备无关。
结果就地写进 ``state.joint_position_out`` 和 ``state.pred_reduction``，与上游一致。

昇腾上 ``d <= 8`` 时整条链改走 :mod:`cannrobo.pypto.lm_solve` 的**单个** kernel
（分解 + 两次回代 + 收尾），因为这条链在 ``ik_batch_64x32`` 上占了设备侧 11.1 / 14.9 ms，
而钱花在 ~140 个小 kernel 的**启动费**上，不是算力——详见那个模块的注记与
``docs/pypto-notes.md`` §25。``USE_PYPTO = False`` 或 ``CANNROBO_PYPTO=0`` 可关掉。

mps 上 ``d <= 8`` 时同样整条链改走 :mod:`cannrobo.metal.lm_solve` 的**单个** kernel，
病因不同但结论相同：``torch.linalg.cholesky`` 为了能在非正定时抛异常**必须把 ``info``
读回主机**，于是它那两次派发在 ``ik_batch_64x32`` 上花掉 567 µs、占这一步 CPU 时间的
59%，而 ``LevenbergMarquardtStep`` 整体占该负载墙钟的 71%。``CANNROBO_METAL_LM=0``
可关掉。
"""

from __future__ import annotations

import importlib

import torch

from cannrobo import pypto
from cannrobo.metal import lm_solve as metal_lm_solve

#: 置 ``False`` 可以强制走 torch 路径（环境变量 ``CANNROBO_PYPTO=0`` 同效）。
USE_PYPTO = True


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且没被关掉时走 :mod:`cannrobo.pypto.lm_solve`。"""
    return USE_PYPTO and pypto.should_dispatch(tensor)


#: ``_cholesky_solve`` 展开成显式回代的维数上限。展开后的算子数是 ``d²+d``（``d=7`` 约 56 个
#: 逐元素小算子），超过这个维数就不划算，退回 ``solve_triangular``。
#: 取 8 是因为 LM 的 ``d`` 就是 ``action_dim``（franka 是 7），而真正的大矩阵在
#: :mod:`cannrobo.backends.torch_ref.timeopt_solver`（32 阶）那边，不走这里。
_UNROLL_MAX_DIM = 8

#: 展开还需要**足够多的方程组**才划算：展开版是 56 个小算子、代价几乎不随 ``n`` 变
#: （启动受限，~600 µs），而内置版落在 AiCPU 上、代价随 ``n`` 线性涨。两条线约在
#: ``n = 820`` 处相交（实测表见 :func:`_solve_triangular_unrolled`），取 1024 留一档余量。
#: **这个阈值是必须的**：没有它 ``ik_seeds_8`` / ``ik_seeds_32``（``n`` 只有几十）会
#: 从 3.9 / 4.3 ms 退到 4.5 / 5.0 ms。
_UNROLL_MIN_SYSTEMS = 1024


def _solve_triangular_unrolled(chol: torch.Tensor, rhs: torch.Tensor, dim: int) -> torch.Tensor:
    """前代 + 回代，按 ``dim`` **完全展开**成逐元素算子。

    动机是**昇腾**：``torch.linalg.solve_triangular`` 在 npu 上落到 **AiCPU**
    （profiler 里是 ``aclnnTriangularSolve_TriangularSolveAiCPU_MatrixTria``，
    748 µs/次），而展开之后全是 AiCore 上的逐元素小算子。实测 ``(2048, 7, 7)``：

    | | npu | cpu |
    |---|---:|---:|
    | 2 × ``solve_triangular`` | 1516.5 µs | 227.9 µs |
    | 本函数（展开） | **522.0 µs（2.91×）** | 241.5 µs（0.94×） |
    | ``torch.cholesky_solve``（参考） | 3679.2 µs | 258.5 µs |

    **不按设备分叉**：cpu 上只慢 6%，而 npu 快 2.91×，所以三个设备走同一条路
    （和当初 ``cholesky_solve`` → ``solve_triangular`` 同一个理由）。
    与内置写法**不是逐位相同**但只差 ulp 量级（上面那组输入最大绝对差 4.8e-07、
    相对 6.6e-08）：消元顺序一样，只是内置版做了分块。

    **但它只在方程组足够多时才赢**，所以 :data:`_UNROLL_MIN_SYSTEMS` 是必须的。
    ``d=7``、交替三轮、npu 上扫 ``n``：

    | ``n`` | 内置 µs | 展开 µs | 倍数 |
    |---:|---:|---:|---:|
    | 8 | 179.9 | 557.3 | 0.32× |
    | 32 | 157.7 | 549.9 | 0.29× |
    | 64 | 156.4 | 636.9 | 0.25× |
    | 128 | 152.8 | 667.8 | 0.23× |
    | 256 | 237.6 | 663.7 | 0.36× |
    | 512 | 410.7 | 643.3 | 0.64× |
    | 1024 | 764.3 | 567.7 | **1.35×** |
    | 2048 | 1502.7 | 869.8 | **1.73×** |

    读法：展开版 ~600 µs **几乎不随 n 变**（56 个小 kernel，启动受限），内置版
    ``n ≥ 256`` 之后约 0.73·n µs（AiCPU 上线性）。交点在 ``n ≈ 820``。
    开 graph 之后 host 派发消失，但这 56 个 kernel 的**设备时间**还在，所以阈值照样成立。
    """
    b = rhs[..., 0]
    diag = [chol[..., i, i] for i in range(dim)]
    forward: list[torch.Tensor] = []
    for i in range(dim):
        acc = b[..., i]
        for k in range(i):
            acc = acc - chol[..., i, k] * forward[k]
        forward.append(acc / diag[i])
    back: list[torch.Tensor | None] = [None] * dim
    for i in range(dim - 1, -1, -1):
        acc = forward[i]
        for k in range(i + 1, dim):
            acc = acc - chol[..., k, i] * back[k]
        back[i] = acc / diag[i]
    return torch.stack(back, dim=-1).unsqueeze(-1)


def _cholesky_solve(chol: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """解 ``L Lᵀ x = rhs``（``chol`` 是下三角的 Cholesky 因子），两次三角回代。

    不用 ``torch.cholesky_solve`` 的原因是**昇腾**：``aten::_cholesky_solve_helper``
    在 NPU 上没有实现，torch_npu 用主机往返顶上，于是 NPUGraph 捕获区不接受它，
    seed-IK 的 LM 更新（5 个 GraphExecutor）整条捕获不了。
    ``torch.linalg.solve_triangular`` 则可以捕获。

    这**不是设备分支**：``cholesky_solve`` 本身就是这两次三角求解，cpu 与 mps 上
    实测两种写法**逐位相同**（随机 64×7 问题，最大差 0.0），所以三个设备走同一条路。

    ⚠️ 但"可捕获"不等于"快"：``solve_triangular`` 在 npu 上落在 **AiCPU** 上，
    占 ``ik_batch_64x32`` 整个负载的 **71%**。所以**只在 npu 上**、维数小且方程组多的
    时候改走 :func:`_solve_triangular_unrolled`（两个阈值各有一张实测表）；
    **mps 与 cpu 一律走内置版**，理由见下面的注释。

    稳态下 mps 根本到不了这里（``d <= 8`` 时走 :mod:`cannrobo.metal.lm_solve`），
    这条分支是 ``d > MAX_DIM`` 或 Metal 被关掉时的退路。
    """
    dim = int(chol.shape[-1])
    # ⚠️ 展开版**只在 npu 上划算**，它就是为了绕开 AiCPU 才写的。mps 上是反方向：
    # 真实形状（n=2048、d=7）下展开版 209 次派发 / CPU 320.6 µs，内置版 6 次 / 12.3 µs，
    # **CPU 时间差 26 倍**（含同步 741 µs 对 87 µs）。mps 本来就是派发受限的那一侧，
    # 56 个小算子正好踩在它的痛处。cpu 上两条路都不是热点，跟着走内置版。
    if (
        chol.device.type == "npu"
        and dim <= _UNROLL_MAX_DIM
        and chol.numel() >= _UNROLL_MIN_SYSTEMS * dim * dim
    ):
        return _solve_triangular_unrolled(chol, rhs, dim)
    tmp = torch.linalg.solve_triangular(chol, rhs, upper=False)
    return torch.linalg.solve_triangular(chol.transpose(-1, -2), tmp, upper=True)


def _upstream_step_class() -> type:
    """上游 ``LevenbergMarquardtStep``（若模块符号已被替换，取记录的原类）。"""
    module = importlib.import_module("curobo._src.optim.util.levenberg_marquardt_step")
    cls = module.LevenbergMarquardtStep
    return getattr(cls, "_cannrobo_original", cls)


def lm_step(
    jacobian: torch.Tensor,
    jt_error: torch.Tensor,
    lambda_damping: torch.Tensor,
    joint_position_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """一步 LM 更新。

    Args:
        jacobian: ``(n, r, d)``。
        jt_error: ``(n, d)``，即 ``J^T r``。
        lambda_damping: ``(n,)``。
        joint_position_in: ``(n, d)``。

    Returns:
        ``(新关节位置 (n, d), 预测下降量 (n,))``。
    """
    n, _, d = jacobian.shape
    jtj = jacobian.transpose(-1, -2) @ jacobian
    eye = torch.eye(d, dtype=jacobian.dtype, device=jacobian.device)
    a = jtj + lambda_damping.view(n, 1, 1) * eye
    if _use_pypto(a):
        from cannrobo.pypto import lm_solve as pypto_lm_solve

        if d <= pypto_lm_solve.MAX_DIM:
            # 分解 + 两次回代 + 收尾全在一个 kernel 里（~140 个小 kernel 收成 1 个）。
            out_pos = torch.empty_like(joint_position_in)
            out_pred = torch.empty(n, dtype=jacobian.dtype, device=jacobian.device)
            pypto_lm_solve.launch(a, jt_error, lambda_damping, joint_position_in, out_pos, out_pred)
            return out_pos, out_pred
    if metal_lm_solve.should_dispatch(a) and d <= metal_lm_solve.MAX_DIM:
        # mps 上同一个分解。这里的账不是派发条数，而是 ``torch.linalg.cholesky``
        # **要把 info 读回主机**才能在非正定时抛异常，于是两次派发花掉 567 µs
        # （占这一步 CPU 时间的 59%）；详见 :mod:`cannrobo.metal.lm_solve`。
        out_pos = torch.empty_like(joint_position_in)
        out_pred = torch.empty(n, dtype=jacobian.dtype, device=jacobian.device)
        metal_lm_solve.lm_solve_metal(
            a, jt_error, lambda_damping, joint_position_in, out_pos, out_pred
        )
        return out_pos, out_pred
    chol = torch.linalg.cholesky(a)
    delta = _cholesky_solve(chol, -jt_error.unsqueeze(-1)).squeeze(-1)
    new_position = joint_position_in + delta
    pred = 0.5 * (delta * (lambda_damping.view(n, 1) * delta - jt_error)).sum(-1)
    return new_position, pred


class LevenbergMarquardtStep(_upstream_step_class()):  # type: ignore[misc]
    """上游 ``LevenbergMarquardtStep`` 的 torch 版，构造参数与 ``__call__`` 协议一致。

    继承上游类只是为了保留 ``create_lm_warp_kernel`` 这个静态方法：上游 ``__init__`` 通过
    模块全局名 ``LevenbergMarquardtStep.create_lm_warp_kernel`` 引用它，替换符号之后
    上游原类仍要能构造（对齐测试拿它当 Warp 参考）。本类不调用上游 ``__init__``，
    不创建 Warp kernel；``tile_threads`` 只是 Warp 的 launch 参数，保留但不使用。
    """

    def __init__(self, action_dim: int, n_residuals: int, tile_threads: int = 64):
        self._action_dim = action_dim
        self._n_residuals = n_residuals
        self._tile_threads = tile_threads

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def n_residuals(self) -> int:
        return self._n_residuals

    @property
    def tile_threads(self) -> int:
        return self._tile_threads

    def __call__(self, state) -> tuple[torch.Tensor, torch.Tensor]:
        if state.n_residuals != self.n_residuals or state.action_dim != self.action_dim:
            raise ValueError(
                f"LevenbergMarquardtState 维度 ({state.n_residuals}, {state.action_dim}) 与 "
                f"求解器 ({self.n_residuals}, {self.action_dim}) 不一致"
            )
        batch = state.batch_size
        new_position, pred = lm_step(
            state.jacobian.detach().view(batch, self.n_residuals, self.action_dim),
            state.jTerror.detach().view(batch, self.action_dim),
            state.lambda_damping.detach().view(batch),
            state.joint_position_in.detach().view(batch, self.action_dim),
        )
        state.joint_position_out.detach().view(batch, self.action_dim).copy_(new_position)
        state.pred_reduction.detach().view(batch).copy_(pred)
        return state.joint_position_out, state.pred_reduction


__all__ = ["LevenbergMarquardtStep", "lm_step"]
