# SPDX-License-Identifier: Apache-2.0
"""AscendMotion high-performance Ascend 950PR Triton/Ascend C motion-planning stack.

Integrated into CANNRobo without modifying upstream cuRobo sources. Subpackages:

- ``ascend_motion.kernels``: Triton-Ascend v2 / v2fast kinematics, cuboid/scene
  collision, costs, B-spline, RNEA, PRM, and sparse TimeOpt kernels.
- ``ascend_motion.lbfgs_kopt``: Bit-exact L-BFGS and hot-path kernel pack
  (``K1-K13c`` and Wave 4 runtime installer).
- ``ascend_motion.boost``: Phase 10 OBB DeepSets and Ultra Banded Gauss-Newton
  acceleration modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent

SUBMODULE_DIRS = (
    "kernels",
    "kernels/fast_seed_fitter",
    "lbfgs_kopt",
    "boost",
)


def ensure_runtime_path() -> list[str]:
    """Ensure available ``ascend_motion`` runtime subpackage directories are importable."""
    added: list[str] = []
    for rel in SUBMODULE_DIRS:
        candidate = PACKAGE_ROOT / rel
        if candidate.is_dir():
            s = str(candidate)
            if s not in sys.path:
                sys.path.insert(0, s)
                added.append(s)
    root_s = str(PACKAGE_ROOT)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
        added.append(root_s)
    return added


__all__ = ["PACKAGE_ROOT", "SUBMODULE_DIRS", "ensure_runtime_path"]
