# SPDX-License-Identifier: Apache-2.0
"""按需转发上游 cuRobo 功能模块，复用上游的类和运行时状态。"""

import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader

# 上游公开模块和本仓库用到的内部包。其他名称留给 CANNRobo 自己。
MODULES = frozenset(
    {
        "_src",
        "batch_motion_planner",
        "collision_checking",
        "config_io",
        "inverse_kinematics",
        "kinematics",
        "logging",
        "model_predictive_control",
        "motion_planner",
        "motion_retargeter",
        "optim",
        "perception",
        "profiling",
        "robot_builder",
        "robot_parser",
        "rollout",
        "runtime",
        "scene",
        "servo",
        "sphere_fit",
        "trajectory_optimizer",
        "trajectory_timeopt",
        "types",
        "viewer",
    }
)


class _ModuleAliases(MetaPathFinder, Loader):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("cannrobo."):
            return None
        suffix = fullname.removeprefix("cannrobo.")
        if suffix.partition(".")[0] not in MODULES:
            return None
        original = f"curobo.{suffix}"

        if original in sys.modules:
            # install() 注入的桩模块可能没有 __spec__。
            package = hasattr(sys.modules[original], "__path__")
        else:
            spec = find_spec(original)
            if spec is None:
                return None
            package = spec.submodule_search_locations is not None
        alias = spec_from_loader(fullname, self, is_package=package)
        alias.loader_state = original
        return alias

    def exec_module(self, module):
        # 在 exec_module 阶段替换临时模块，保留原模块的 __spec__ 和 __name__。
        sys.modules[module.__name__] = import_module(module.__spec__.loader_state)


# 先于文件系统查找，防止沿别名包的 __path__ 将同一文件按第二个名字重新加载。
sys.meta_path.insert(0, _ModuleAliases())
