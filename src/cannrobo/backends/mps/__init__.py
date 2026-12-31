# SPDX-License-Identifier: Apache-2.0
"""Metal/MPS 后端。Phase 2。

默认全部委托给 torch_ref（device 设成 mps 即可跑）。做完性能分析后，
把热点算子在对应模块里重新定义成 Metal 实现，覆盖掉 torch_ref 的同名函数。
kernel 加载走 torch.mps.compile_shader 或 metal-cpp 扩展。
"""
