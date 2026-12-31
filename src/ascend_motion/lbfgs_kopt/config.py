"""Configuration and kernel catalog for AscendMotion bit-exact L-BFGS & hot-path optimization."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict, Mapping, Optional, Tuple


KERNEL_CATALOG: Tuple[Dict[str, object], ...] = (
    {"id": "k1", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "Swept cuboid persist56 tiling (BN=256, bh>=320)"},
    {"id": "k2", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "Self-collision retiling (bn=32, bp=128, cg=True)"},
    {"id": "k3a", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "FK chain_bn=64 + SoA sphere registry + SkipAOSProxy"},
    {"id": "k3b", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "Direct rnea_bwd_fused_kernel preserving zero-transpose SoA"},
    {"id": "k4", "subsystem": "lbfgs_inner", "bit_exact": False, "desc": "Opt-in 1-kernel vector CHOMP L-BFGS (off by default for 0-ULP parity)"},
    {"id": "k5a", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "Vectorized 2D B-spline pack_ctrl"},
    {"id": "k5b", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "Autograd-safe fused cat_sum (0 backward kernels)"},
    {"id": "k5c", "subsystem": "lbfgs_inner", "bit_exact": True, "desc": "1-kernel fused Wolfe line search + update_best_solution"},
    {"id": "k7", "subsystem": "hotpath_cert", "bit_exact": True, "desc": "Bit-exact Triton tl.gather small Cholesky solver"},
    {"id": "k8", "subsystem": "hotpath_cert", "bit_exact": True, "desc": "UB-gather SoA exact self-collision min-dist + pinned staging"},
    {"id": "k9", "subsystem": "hotpath_cert", "bit_exact": True, "desc": "Homotopy shortlist fusion (cand, dual-eta cuboid, score, skip AOS)"},
    {"id": "k10", "subsystem": "hotpath_cert", "bit_exact": True, "desc": "Lipschitz certifier SoA exact OBB + skip sphere/pose pack"},
    {"id": "k11", "subsystem": "fitter_timeopt", "bit_exact": True, "desc": "B-spline IRLS Fit4 4-stage fusion (required_dt, accept, exact scale, solve)"},
    {"id": "k12", "subsystem": "fitter_timeopt", "bit_exact": True, "desc": "1-kernel Seed IK rank + top-K gather"},
    {"id": "k13", "subsystem": "fitter_timeopt", "bit_exact": True, "desc": "Fused init_fit (K13a), TimeOpt finish status/copy (K13b), validation masks (K13c)"},
    {"id": "k14", "subsystem": "wave4_hotpath", "bit_exact": True, "desc": "Packed OctreePrune (K14a), ToolPoseConv (K14b), L2Dist (K14c), K12-128 & SC-binary (K14d), StaticCuboid persist56 (K14f)"},
)


@dataclass
class LbfgsKoptConfig:
    """Feature flags for the Ascend 950PR L-BFGS & hot-path kernel pack.

    All default-enabled kernels (K1-K3b, K5a-c, K7-K13) are 0.00e+00 bit-exact
    under FP32 NPUGraph replay with HF32 disabled. K4 (vector-loop CHOMP) is
    opt-in (`enable_k4=False` by default, or `KOPT_ENABLE_K4=1`) because Cube
    `aclnnMm` vs. vector-loop accumulation introduces 1-ULP drift on tight
    clearance boundaries.
    """

    enable_k1: bool = True
    enable_k2: bool = True
    enable_k3a: bool = True
    enable_k3b: bool = True
    enable_k4: bool = False
    enable_k5a: bool = True
    enable_k5b: bool = True
    enable_k5c: bool = True
    enable_k7: bool = True
    enable_k8: bool = True
    enable_k9: bool = True
    enable_k10: bool = True
    enable_k11: bool = True
    enable_k12: bool = True
    enable_k13: bool = True
    enable_k14: bool = True
    disabled_subkeys: Tuple[str, ...] = ()

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        **overrides: bool,
    ) -> "LbfgsKoptConfig":
        """Build config applying `KOPT_DISABLE` (comma-separated) and `KOPT_ENABLE_K4`."""
        src = os.environ if env is None else env
        cfg = cls(**overrides)
        if str(src.get("KOPT_ENABLE_K4", "0")).strip() == "1" and "enable_k4" not in overrides:
            cfg.enable_k4 = True
        raw_dis = str(src.get("KOPT_DISABLE", ""))
        disabled = tuple(sorted({x.strip().lower() for x in raw_dis.split(",") if x.strip()}))
        cfg.disabled_subkeys = disabled
        for key in disabled:
            attr = f"enable_{key}"
            if hasattr(cfg, attr):
                setattr(cfg, attr, False)
        return cfg

    def is_subkey_disabled(self, subkey: str) -> bool:
        return subkey.lower() in self.disabled_subkeys

    def is_strictly_bit_exact(self) -> bool:
        return not self.enable_k4

    def active_ids(self) -> Tuple[str, ...]:
        out = []
        for entry in KERNEL_CATALOG:
            kid = str(entry["id"])
            if bool(getattr(self, f"enable_{kid}", False)):
                out.append(kid)
        return tuple(out)
