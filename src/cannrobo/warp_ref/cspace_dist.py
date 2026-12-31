# SPDX-License-Identifier: Apache-2.0
"""``forward_l2_warp`` kernel（``cost/wp_torch_cspace_dist.py``）的纯 torch 替代。

上游 ``L2DistFunction`` 前向启动一个逐 ``(batch, horizon, dof)`` 元素的 Warp kernel，
写出代价 ``w (q - q*)²`` 和解析梯度 ``2 w (q - q*)``，权重是全局权重乘每关节权重
（末步用 ``terminal_dof_weight``，其余步用 ``non_terminal_dof_weight``）。**权重为 0 的元素
kernel 直接返回，不写缓冲**（缓冲里保留旧值），这里用 ``torch.where`` 保持同样的行为。
反向逻辑与上游相同：把保存的梯度缓冲乘 cotangent。

张量在 npu 上且 PyPTO 可用时，``L2DistFunction.forward`` 的 kernel 部分改走
:mod:`cannrobo.pypto.cost_l2`（``USE_PYPTO = False`` 或环境变量 ``CANNROBO_PYPTO=0``
可强制回 torch 路径）；逐 dof 代价的求和仍在 torch 里。失败直接抛出，不静默回退。
"""

from __future__ import annotations

import torch

from cannrobo import pypto

#: 是否允许在 npu 上走 PyPTO-Pro kernel；置 ``False`` 强制 torch 路径（测试 / 基准 A-B 对照）。
USE_PYPTO = True


def _use_pypto(tensor: torch.Tensor) -> bool:
    """输入在 npu、PyPTO 可用且没被关掉时走 :mod:`cannrobo.pypto.cost_l2`。"""
    return USE_PYPTO and pypto.should_dispatch(tensor)


def forward_l2(
    pos: torch.Tensor,
    target: torch.Tensor,
    target_idx: torch.Tensor,
    weight: torch.Tensor,
    terminal_dof_weight: torch.Tensor,
    non_terminal_dof_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """kernel 前向。返回 ``(代价, 位置梯度, 是否写入掩码)``，形状都是 ``(b, h, dof)``。

    Args:
        pos: ``(b, h, dof)``。
        target: ``(-1, dof)``，按 ``target_idx`` 取行。
        target_idx: ``(b,)`` int32。
        weight: ``(1,)``。
        terminal_dof_weight: ``(dof,)``。
        non_terminal_dof_weight: 平铺后前 ``dof`` 个元素生效（与上游 kernel 的寻址一致）。
    """
    b, h, dof = pos.shape
    step = torch.arange(h, device=pos.device).view(1, h, 1)
    terminal = terminal_dof_weight.reshape(-1)[:dof].view(1, 1, dof)
    non_terminal = non_terminal_dof_weight.reshape(-1)[:dof].view(1, 1, dof)
    w = weight.reshape(-1)[0] * torch.where(step < h - 1, non_terminal, terminal)
    active = w != 0.0
    # 上游 kernel 在权重为 0 时直接返回、不读 target[idx]；权重为 0 时调用方可能传过期/越界的
    # 下标，无条件 gather 要先钳到合法范围，结果仍由 active 屏蔽。
    target_rows = target.reshape(-1, dof)
    idx = target_idx.reshape(b).to(torch.int64).clamp(0, target_rows.shape[0] - 1)
    target_p = target_rows[idx].view(b, 1, dof)
    error = pos - target_p
    cost = w * error * error
    grad = 2.0 * w * error
    return cost, grad, active.expand(b, h, dof)


class L2DistFunction(torch.autograd.Function):
    """上游 ``cost.wp_torch_cspace_dist.L2DistFunction`` 的 torch 版，签名一致。"""

    @staticmethod
    def forward(
        ctx,
        pos,
        target,
        target_idx,
        weight,
        terminal_dof_weight,
        non_terminal_dof_weight,
        out_cost_dof,
        out_gp,
        use_grad_input: bool,
    ):
        if _use_pypto(pos):
            # npu：单个 PyPTO-Pro kernel 就地写逐 dof 代价与梯度；权重为 0 的元素不碰缓冲
            # （与上游 kernel 的早退一致）。失败直接抛出，不回退。
            from cannrobo.pypto import cost_l2 as pypto_cost_l2

            pypto_cost_l2.launch(
                pos,
                target,
                target_idx,
                weight,
                terminal_dof_weight,
                non_terminal_dof_weight,
                out_cost_dof,
                out_gp,
                pos.requires_grad,
            )
        else:
            cost, grad, active = forward_l2(
                pos.detach(),
                target,
                target_idx,
                weight,
                terminal_dof_weight,
                non_terminal_dof_weight,
            )
            out_cost_dof.copy_(torch.where(active, cost, out_cost_dof))
            if pos.requires_grad:
                out_gp.copy_(torch.where(active, grad, out_gp))
        cost = torch.sum(out_cost_dof, dim=-1)
        ctx.save_for_backward(out_gp)
        ctx.use_grad_input = use_grad_input
        return cost

    @staticmethod
    def backward(ctx, grad_out_cost):
        (p_grad,) = ctx.saved_tensors
        p_g = None
        if ctx.needs_input_grad[0]:
            if ctx.use_grad_input:
                p_grad = p_grad * grad_out_cost.unsqueeze(-1)
            p_g = p_grad
        return p_g, None, None, None, None, None, None, None, None


__all__ = ["L2DistFunction", "forward_l2"]
