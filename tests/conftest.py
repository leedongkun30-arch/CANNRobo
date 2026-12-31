# SPDX-License-Identifier: Apache-2.0
"""测试集的公共前置：昇腾设备需要先导入 torch_npu。

``CANNROBO_DEVICE=npu`` 时，各测试模块在导入期就会 ``torch.device("npu")``、
把张量搬到 npu 上。``npu`` 是 torch 的 privateuse1 后端名，只有 ``import torch_npu``
之后才注册；部分镜像用 ``.pth`` 自动导入，不能依赖。conftest 比测试模块先执行，
在这里统一导入一次。cpu/mps 不走这条分支。
"""

from __future__ import annotations

import os

if os.getenv("CANNROBO_DEVICE", "cpu").split(":")[0] == "npu":
    import torch_npu  # noqa: F401
