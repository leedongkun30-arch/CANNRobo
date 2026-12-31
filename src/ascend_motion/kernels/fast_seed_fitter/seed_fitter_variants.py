"""Matched reference and packed seed-fitter variants with separate backend receipts."""

import argparse
import faulthandler
from hashlib import sha256
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from device_parity_eager import ORIGINAL_SHA256, OLD_GUARD, NEW_GUARD


R2_SHA256 = "479f1dfee3f123c329fe0674084a8bbe14cd78017abd2139355c97e1b8c18fc2"
DEPENDENCY_SHA256 = {
    "packed_irls.py": "4de4de0a6b24c8fede87a3279ff361ab5c6b9606426dc0fe77bfcc07891add22",
    "triangular_normal_setup.py": "570575eda1e53a9f828a6a092e042b307656999d59711beda035915668b14a04",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rebind(function, **overrides):
    custom = FunctionType(function.__code__, {**function.__globals__, **overrides},
                          function.__name__, function.__defaults__, function.__closure__)
    custom.__kwdefaults__ = function.__kwdefaults__
    return custom


def load_packed_native_fitter(checkout, packed_factory, torch, steps, packed):
    """Decompose the two observed CPU-fallback operators on the packed path."""
    # The tagged calls on this path always use a finite positive scalar floor.
    # NaN inputs therefore receive that floor, matching fmax(a, scalar).
    class MaximumFloor:
        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def fmax(value, floor):
            return torch.where(torch.isnan(value), floor, torch.maximum(value, floor))

    native_floor = MaximumFloor()
    weights = rebind(steps._derivative_weights, torch=native_floor)
    derivative_scale = rebind(steps.launch_derivative_scale_kernel, torch=native_floor,
                              _derivative_weights=weights)
    solve = rebind(packed.launch_packed_irls_kernel, _derivative_weights=weights)
    config, fitter = packed_factory(checkout, triangular_normal=True)
    original = fitter._solve_irls_step
    kernels = SimpleNamespace(**{
        **vars(original.__globals__["seed_fitter_cu"]),
        "launch_derivative_scale_kernel": derivative_scale,
        "launch_solve_irls_kernel": solve,
    })

    class PackedNativeFitter(fitter):
        _solve_irls_step = rebind(original, seed_fitter_cu=kernels)

    return config, PackedNativeFitter


def prepare_driver(source):
    old = source / "device_parity.py"
    actual = source / "device_parity_eager.py"
    if digest(old) != ORIGINAL_SHA256 or digest(actual) != R2_SHA256:
        raise ValueError("Pinned audit driver source differs")
    code = old.read_text(encoding="utf-8")
    if code.count(OLD_GUARD) != 1:
        raise ValueError("Pinned graph-capture guard has changed")
    scope = {"__name__": "seed_fit_pinned_protocol", "__file__": str(actual)}
    exec(compile(code.replace(OLD_GUARD, NEW_GUARD), str(old), "exec"), scope)
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("portable-cpu", "portable-npu"), required=True)
    parser.add_argument("--variant", choices=("reference", "packed", "packed-native"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warm-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.warm_repeats < 1 or not args.output.is_dir():
        parser.error("Use an empty run directory and at least one repeat")
    if any((args.output / name).exists() for name in ("run.json", "raw.npz")):
        parser.error("Raw results and receipt must be absent")
    source = Path(__file__).resolve().parent
    print(f"[seed fitter variant] {args.backend} {args.variant}; importing pinned runner", flush=True)
    faulthandler.enable()
    faulthandler.dump_traceback_later(45, repeat=True)
    try:
        scope = prepare_driver(source)
        sys.path.insert(0, str(args.checkout.resolve(strict=True)))
        original_writer = scope["write_json"]

        def record(path, receipt):
            receipt["driver_sha256"] = R2_SHA256
            receipt["variant_source_sha256"] = digest(Path(__file__))
            receipt["variant"] = args.variant
            if args.variant != "reference":
                receipt["backend"] = f"{args.backend}-{args.variant}"
                receipt["variant_dependencies_sha256"] = DEPENDENCY_SHA256
            original_writer(path, receipt)

        scope["write_json"] = record
        if args.variant == "reference":
            scope["run"](args)
        else:
            for name, expected in DEPENDENCY_SHA256.items():
                if digest(source / name) != expected:
                    raise ValueError(f"Variant requires its qualified implementation {name}")
            import torch
            import packed_irls
            import portable_seed_fitter
            import torch_fit_steps
            import triangular_normal_setup

            if triangular_normal_setup.load_portable_seed_fitter is not portable_seed_fitter.load_portable_seed_fitter:
                raise RuntimeError("The cold-setup variant did not import the original fitter")

            def choose(checkout):
                factory = packed_irls.load_packed_irls_fitter
                if args.variant == "packed":
                    return factory(checkout)
                return load_packed_native_fitter(checkout, factory, torch, torch_fit_steps, packed_irls)

            # Only this process observes the opt-in factory. The packed module
            # already holds the original fixture-pinned reference factory.
            with patch.object(portable_seed_fitter, "load_portable_seed_fitter", choose):
                scope["run"](args)
    finally:
        faulthandler.cancel_dump_traceback_later()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
