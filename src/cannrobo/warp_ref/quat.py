# SPDX-License-Identifier: Apache-2.0
"""与 Warp 内建函数逐式对应的四元数/位姿原语（纯 torch，wxyz 顺序）。

公式直接抄自 ``warp/native/quat.h`` 与 ``spatial.h``，目的是让 fp32 下的舍入行为尽量
贴近 Warp CPU 参考实现：

- :func:`quat_mul`：Hamilton 积（Warp ``mul(quat, quat)``）。
- :func:`quat_inverse`：共轭（Warp ``quat_inverse`` 不做归一化）。
- :func:`quat_rotate`：Warp ``quat_rotate`` 的 ``c/d`` 展开式，不是 ``q v q*``。
- :func:`quat_to_matrix`：三个单位轴各 rotate 一次后按列拼接（Warp ``quat_to_matrix``）。
- :func:`quat_normalize`：长度 > 0 时除以长度，否则返回单位四元数（Warp ``kEps == 0``）。
- :func:`transform_multiply` / :func:`transform_inverse`：Warp ``transform_*``。

所有函数接受任意前导 batch 维，末维为 3/4，全部可被 autograd 求导。
"""

from __future__ import annotations

import torch


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton 积 ``a * b``，输入输出都是 wxyz。"""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + bw * ax + ay * bz - by * az,
            aw * by + bw * ay + az * bx - bz * ax,
            aw * bz + bw * az + ax * by - bx * ay,
        ),
        dim=-1,
    )


#: 共轭用的符号向量，按 ``(dtype, device)`` 缓存。见 :func:`quat_inverse`。
_CONJUGATE_SIGN: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}


def quat_inverse(q: torch.Tensor) -> torch.Tensor:
    """共轭 ``(w, -x, -y, -z)``；与 Warp 一样不归一化。

    符号向量**按设备缓存**，不是每次 ``q.new_tensor([...])``：那样每次调用都是一次
    主机→设备拷贝，而昇腾的 NPUGraph 捕获区不允许主机往返——``RobotRollout``
    的 ``_compute_metrics_from_state`` 就因为这一行捕获不了（见 ``docs/pypto-notes.md``）。
    结果逐位不变（乘 ±1 是精确的）。返回的是共享张量，调用方不得就地修改。
    """
    key = (q.dtype, q.device)
    sign = _CONJUGATE_SIGN.get(key)
    if sign is None:
        sign = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)
        _CONJUGATE_SIGN[key] = sign
    return q * sign


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """用 ``q`` 旋转向量 ``v``，采用 Warp ``quat_rotate`` 的展开式。"""
    qw, qx, qy, qz = q.unbind(-1)
    x0, x1, x2 = v.unbind(-1)
    c = 2.0 * qw * qw - 1.0
    d = 2.0 * (qx * x0 + qy * x1 + qz * x2)
    return torch.stack(
        (
            x0 * c + qx * d + (qy * x2 - qz * x1) * qw * 2.0,
            x1 * c + qy * d + (qz * x0 - qx * x2) * qw * 2.0,
            x2 * c + qz * d + (qx * x1 - qy * x0) * qw * 2.0,
        ),
        dim=-1,
    )


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """四元数 -> 3x3 旋转矩阵，形状 ``(..., 3, 3)``。

    与 Warp 一致：矩阵的三列分别是 ``quat_rotate(q, e_i)``，不对 ``q`` 做归一化。
    """
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    cols = [quat_rotate(q, eye[i].expand(q.shape[:-1] + (3,))) for i in range(3)]
    return torch.stack(cols, dim=-1)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    """Warp ``normalize(quat)``：长度为 0 时返回单位四元数 ``(1, 0, 0, 0)``。"""
    length = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    positive = length > 0.0
    safe = torch.where(positive, length, torch.ones_like(length))
    identity = torch.zeros_like(q)
    identity[..., 0] = 1.0
    return torch.where(positive, q / safe, identity)


def transform_multiply(
    p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """位姿复合 ``T1 * T2``：平移 ``R1 p2 + p1``，旋转 ``q1 * q2``。"""
    return quat_rotate(q1, p2) + p1, quat_mul(q1, q2)


def transform_inverse(p: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """位姿求逆：``q_inv = conj(q)``，平移 ``-R_inv p``。"""
    q_inv = quat_inverse(q)
    return -quat_rotate(q_inv, p), q_inv


__all__ = [
    "quat_inverse",
    "quat_mul",
    "quat_normalize",
    "quat_rotate",
    "quat_to_matrix",
    "transform_inverse",
    "transform_multiply",
]
