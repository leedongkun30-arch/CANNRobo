# SPDX-License-Identifier: Apache-2.0
"""昇腾 NPU 后端。Phase 3。

默认全部委托给 torch_ref（device 设成 npu 即可跑）。热点算子改写成
AscendC 自定义算子后在对应模块里覆盖。注意必须用 fp32，fp16 会导致优化不收敛。
"""
