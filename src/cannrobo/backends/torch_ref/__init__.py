# SPDX-License-Identifier: Apache-2.0
"""纯 PyTorch 参考后端。

这是正确性基准，不追求性能。device 设成 ``cpu`` / ``mps`` / ``npu`` 都能跑，
所以同时也是 Mac 和昇腾两条路线的共同起点。
"""
