# SPDX-License-Identifier: Apache-2.0
"""``curobo._src.geom.transform`` 里 Warp 位姿算子的纯 torch 替代。

上游每个算子是一个 ``torch.autograd.Function``：前向 ``wp.launch`` 一个 Warp kernel，
反向用同一个 kernel 的 ``adjoint=True`` 启动（Warp 自动生成的伴随）。这里的替代实现：

- 前向用 :mod:`cannrobo.warp_ref.quat` 里逐式对应 Warp 的 torch 公式，结果写进调用方
  传入的 ``out_*`` 缓冲（上游也是就地写，``Pose`` 会复用这些缓冲）。
- 反向在 ``enable_grad`` 下重算同一个前向公式，用 ``torch.autograd.grad`` 取梯度。
  因为公式与 Warp 的一致，autograd 给出的就是 Warp 伴随的数学等价物。

四个类的 ``forward`` 签名与上游完全一致（含 ``adj_*`` 参数，这里只用来保持调用兼容），
可以直接替换上游模块里的同名符号。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from cannrobo.warp_ref.quat import quat_to_matrix, transform_inverse, transform_multiply


def _grad_through(
    fn: Callable[..., Sequence[torch.Tensor]],
    inputs: Sequence[torch.Tensor],
    grad_outputs: Sequence[torch.Tensor | None],
    needs: Sequence[bool],
) -> list[torch.Tensor | None]:
    """在 ``enable_grad`` 下重算 ``fn`` 并返回对每个输入的梯度（不需要的为 ``None``）。"""
    with torch.enable_grad():
        leaves = [x.detach().requires_grad_(True) for x in inputs]
        outputs = fn(*leaves)
        pairs = [(o, g) for o, g in zip(outputs, grad_outputs) if g is not None]
        if not pairs:
            return [None] * len(inputs)
        wanted = [leaf for leaf, need in zip(leaves, needs) if need]
        if not wanted:
            return [None] * len(inputs)
        grads = torch.autograd.grad(
            [o for o, _ in pairs], wanted, [g for _, g in pairs], allow_unused=True
        )
    result: list[torch.Tensor | None] = []
    it = iter(grads)
    for leaf, need in zip(leaves, needs):
        if not need:
            result.append(None)
            continue
        g = next(it)
        result.append(torch.zeros_like(leaf) if g is None else g)
    return result


def _prepare(out: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(like) if out is None else out


class BatchTransformPose(torch.autograd.Function):
    """``compute_batch_pose_multipy`` 的 torch 版：逐元素复合两批位姿。"""

    @staticmethod
    def forward(
        ctx,
        position,
        quaternion,
        position2,
        quaternion2,
        out_position,
        out_quaternion,
        adj_position,
        adj_quaternion,
        adj_position2,
        adj_quaternion2,
    ):
        out_position = _prepare(out_position, position2)
        out_quaternion = _prepare(out_quaternion, quaternion2)
        p, q = transform_multiply(
            position.view(-1, 3),
            quaternion.view(-1, 4),
            position2.view(-1, 3),
            quaternion2.view(-1, 4),
        )
        out_position.view(-1, 3).copy_(p)
        out_quaternion.view(-1, 4).copy_(q)
        ctx.save_for_backward(position, quaternion, position2, quaternion2)
        return out_position, out_quaternion

    @staticmethod
    def backward(ctx, grad_out_position, grad_out_quaternion):
        position, quaternion, position2, quaternion2 = ctx.saved_tensors

        def fn(p1, q1, p2, q2):
            return transform_multiply(
                p1.view(-1, 3), q1.view(-1, 4), p2.view(-1, 3), q2.view(-1, 4)
            )

        grads = _grad_through(
            fn,
            (position, quaternion, position2, quaternion2),
            (
                None if grad_out_position is None else grad_out_position.reshape(-1, 3),
                None if grad_out_quaternion is None else grad_out_quaternion.reshape(-1, 4),
            ),
            ctx.needs_input_grad[:4],
        )
        return (*grads, None, None, None, None, None, None)


class TransformPose(torch.autograd.Function):
    """``compute_pose_multipy`` 的 torch 版：用单个位姿左乘一批位姿（``position`` 形状 ``(1, 3)``）。

    注意：上游该类的反向误用了逐元素 kernel，对单个位姿的梯度并不正确；这里的反向是
    该前向公式的真实导数（对 batch 维求和），因此只能与 Warp 对齐前向。
    """

    @staticmethod
    def forward(
        ctx,
        position,
        quaternion,
        position2,
        quaternion2,
        out_position,
        out_quaternion,
        adj_position,
        adj_quaternion,
        adj_position2,
        adj_quaternion2,
    ):
        out_position = _prepare(out_position, position2)
        out_quaternion = _prepare(out_quaternion, quaternion2)
        p, q = transform_multiply(
            position.view(-1, 3)[:1],
            quaternion.view(-1, 4)[:1],
            position2.view(-1, 3),
            quaternion2.view(-1, 4),
        )
        out_position.view(-1, 3).copy_(p)
        out_quaternion.view(-1, 4).copy_(q)
        ctx.save_for_backward(position, quaternion, position2, quaternion2)
        return out_position, out_quaternion

    @staticmethod
    def backward(ctx, grad_out_position, grad_out_quaternion):
        position, quaternion, position2, quaternion2 = ctx.saved_tensors

        def fn(p1, q1, p2, q2):
            return transform_multiply(
                p1.view(-1, 3)[:1], q1.view(-1, 4)[:1], p2.view(-1, 3), q2.view(-1, 4)
            )

        grads = _grad_through(
            fn,
            (position, quaternion, position2, quaternion2),
            (
                None if grad_out_position is None else grad_out_position.reshape(-1, 3),
                None if grad_out_quaternion is None else grad_out_quaternion.reshape(-1, 4),
            ),
            ctx.needs_input_grad[:4],
        )
        return (*grads, None, None, None, None, None, None)


class PoseInverse(torch.autograd.Function):
    """``compute_pose_inverse`` 的 torch 版：批量位姿求逆。"""

    @staticmethod
    def forward(
        ctx, position, quaternion, out_position, out_quaternion, adj_position, adj_quaternion
    ):
        out_position = _prepare(out_position, position)
        out_quaternion = _prepare(out_quaternion, quaternion)
        p, q = transform_inverse(position.view(-1, 3), quaternion.view(-1, 4))
        out_position.view(-1, 3).copy_(p)
        out_quaternion.view(-1, 4).copy_(q)
        ctx.save_for_backward(position, quaternion)
        return out_position, out_quaternion

    @staticmethod
    def backward(ctx, grad_out_position, grad_out_quaternion):
        position, quaternion = ctx.saved_tensors

        def fn(p, q):
            return transform_inverse(p.view(-1, 3), q.view(-1, 4))

        grads = _grad_through(
            fn,
            (position, quaternion),
            (
                None if grad_out_position is None else grad_out_position.reshape(-1, 3),
                None if grad_out_quaternion is None else grad_out_quaternion.reshape(-1, 4),
            ),
            ctx.needs_input_grad[:2],
        )
        return (*grads, None, None, None, None)


class QuatToMatrix(torch.autograd.Function):
    """``compute_quat_to_matrix`` 的 torch 版：wxyz 四元数 -> 旋转矩阵。"""

    @staticmethod
    def forward(ctx, quaternion, out_mat, adj_quaternion):
        if out_mat is None:
            out_mat = torch.zeros(
                (quaternion.shape[0], 3, 3), device=quaternion.device, dtype=quaternion.dtype
            )
        out_mat.view(-1, 3, 3).copy_(quat_to_matrix(quaternion.view(-1, 4)))
        ctx.save_for_backward(quaternion)
        return out_mat

    @staticmethod
    def backward(ctx, grad_out_mat):
        (quaternion,) = ctx.saved_tensors

        def fn(q):
            return (quat_to_matrix(q.view(-1, 4)),)

        grads = _grad_through(
            fn,
            (quaternion,),
            (None if grad_out_mat is None else grad_out_mat.reshape(-1, 3, 3),),
            ctx.needs_input_grad[:1],
        )
        return grads[0], None, None


__all__ = ["BatchTransformPose", "PoseInverse", "QuatToMatrix", "TransformPose"]
