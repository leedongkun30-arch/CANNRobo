# SPDX-License-Identifier: Apache-2.0
"""ascend 后端的 trajectory_seed_fitter 算子。

当前全部委托给 torch_ref。在下面重新定义同名函数即可覆盖单个算子，
不需要一次性替换整个模块。
"""

from cannrobo.backends.torch_ref.trajectory_seed_fitter import *
