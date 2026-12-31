# SPDX-License-Identifier: Apache-2.0
"""golden 数据的录制与比对。

在 H200 上用 :func:`record` 拦截上游 CUDA 后端的调用，把输入输出存盘；
在 Mac / 昇腾上用 :func:`cases` 和 :func:`compare` 做数值对齐。
"""

from cannrobo.golden.compare import cases, compare
from cannrobo.golden.record import record

__all__ = ["cases", "compare", "record"]
