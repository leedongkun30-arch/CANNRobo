# 上游结构与切入点

基于 cuRobo main 分支 commit `8991ec1`(2026-11-10)分析。

## 上游分层

```
curobo/                          公开 API：motion_planner, inverse_kinematics,
                                 kinematics, scene, perception ...
  _src/
    robot/ optim/ rollout/       纯 Python 算法逻辑
    cost/ geom/                  代价函数、碰撞几何（部分用 Warp）
    curobolib/
      cuda_ops/*.py              torch.autograd.Function 包装层  ← 复用
      backends/__init__.py       lazy proxy 派发            ← 替换这里
      backends/cuda_core_backend/   31 个 launch_* 函数（CUDA 专属）
      kernels/**.cuh             约 1.56 万行手写 CUDA
cpp_runtime/                     预编译 cubin 的 C++ 部署路径（CUDA 专属）
```

236 个文件依赖 torch。CUDA kernel 按模块的行数分布：

| 模块 | 行数 |
|---|---|
| trajectory(B 样条、时间优化、种子拟合) | 4594 |
| dynamics(RNEA/CRBA) | 2599 |
| optimization(L-BFGS、线搜索) | 2122 |
| kinematics | 1668 |
| geometry(自碰撞) | 1174 |
| common | 874 |
| parallel_banding(PBA 距离变换) | 451 |

## 唯一的切入点

`curobo/_src/curobolib/backends/__init__.py` 用模块级 `__getattr__` 返回 lazy proxy：

```python
__all__ = ["dynamics", "geometry", "kinematics", "optimization",
           "pba", "trajectory", "trajectory_seed_fitter"]

class _CudaCoreModuleProxy:
    def __getattr__(self, attribute):
        if self._module is None:
            self._module = import_module(
                "curobo._src.curobolib.backends.cuda_core_backend." + self._name)
        return getattr(self._module, attribute)
```

上游 `cuda_ops/kinematics.py` 从该包导入运动学后端。通过 CANNRobo 访问同一模块的写法如下。

```python
from cannrobo._src.curobolib.backends import kinematics as kinematics_cu
```

所以只要在 cuRobo 的任何功能模块被导入**之前**，把
`sys.modules["curobo._src.curobolib.backends"]` 里的 proxy 字典换成我们自己的模块，
上游调用就会使用新后端。这一步由 `cannrobo.install()` 完成。

`src/cannrobo/_aliases.py` 按需将 `cannrobo.kinematics` 等功能模块指向已经安装的上游模块。
两种路径加载的是同一对象，`DeviceCfg` 等类型、运行时开关和后端注入状态都能共享。
适配层修改 `sys.modules` 时仍使用上游的原始模块名。读取机器人文件和记录 golden 的上游版本时，
通过 `cannrobo.upstream` 定位上游包。

这个设计对我们非常有利：

- 不需要 fork，不需要打 patch，上游升级时冲突面极小。
- `cuda_ops/` 那层 `torch.autograd.Function`（自动微分、张量校验、形状逻辑）
  全部免费复用，我们只需要提供 31 个 `launch_*` 的等价实现。
- `import cannrobo` 只注册模块别名，加载功能模块时才解析上游实现。

## 需要实现的接口

31 个 `launch_*` 函数，分布在 7 个模块。完整清单和签名见
[kernel-inventory.md](kernel-inventory.md)。

另有 34 个 Warp kernel 分散在 `cost/`、`geom/`、`perception/` 下，
不走 `backends` 这一层，需要单独处理（优先尝试 Warp 的 CPU 设备）。

## 注意事项

- 上游所有数值数组是 **fp32**，四元数用 **wxyz** 顺序，单位是米/弧度/秒。
- `launch_*` 内部会调 `torch.cuda.current_stream()` 和
  `runtime.get_cuda_core_cache()`，我们的实现里都不需要。
- `tensor_checks.py` 的 dtype 校验是上游的，会在我们的后端之前执行，
  所以 dtype 不对会在上游就报错，不用我们重复检查。
- 自碰撞有三种 reduction 模式（global-max / sum / per-sphere-max），
  且 `store_pair_distance` 只在 global-max 下有效。三种都要实现。
