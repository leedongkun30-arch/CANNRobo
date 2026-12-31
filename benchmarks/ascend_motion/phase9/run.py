"""Install lean CHOMP before building the planner or capturing any graph."""

import hashlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import sweep  # Registers the NPU backend and optional CUDA import stubs.
import torch
import chomp_lean
import npu_cubeplan
import npu_stage3_trajopt_algorithms as stage3


KERNELS = ("_lbfgs_chomp_fwd_kernel", "_lbfgs_chomp_bwd_kernel")


class CountedKernel:
    def __init__(self, kernel):
        self.kernel = kernel
        self.hits = 0

    def __getitem__(self, grid):
        self.hits += 1
        return self.kernel[grid]

    def __getattr__(self, key):
        return getattr(self.kernel, key)


def main():
    # Check the unmodified CHOMP implementation used for the reference run.
    digest = hashlib.sha256(Path(stage3.__file__).read_bytes()).hexdigest()
    if digest != "9ee6a7703a4471e32f69a600ab7189757fcfd24313a29e40fd447ac31c40cda2":
        raise RuntimeError("Incompatible CHOMP implementation")
    kernels = {key: CountedKernel(getattr(chomp_lean, key)) for key in KERNELS}
    with ExitStack() as stack:
        for key, counted in kernels.items():
            stack.enter_context(patch.object(chomp_lean, key, counted))
        for module in (stage3, npu_cubeplan):
            stack.enter_context(patch.object(module, "install_chomp_metric_lbfgs",
                                             chomp_lean.install_chomp_metric_lbfgs))
        sweep.main()
        torch.npu.synchronize()
    hits = {key: counted.hits for key, counted in kernels.items()}
    print("CHOMP_HITS", hits, flush=True)
    if not all(hits.values()):
        raise RuntimeError("CHOMP patch bypassed")
    print("PHASE9_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
