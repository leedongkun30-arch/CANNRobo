# SPDX-License-Identifier: Apache-2.0
"""ascend 后端的 timeopt_solver（时间最优重定时 IRLS 求解器的 kernel 与 host 编排）。

当前全部委托给 torch_ref。在下面重新定义同名函数即可覆盖单个 kernel，
不需要一次性替换整个模块。
"""

from cannrobo.backends.torch_ref.timeopt_solver import *
