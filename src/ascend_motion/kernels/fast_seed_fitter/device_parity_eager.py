"""Run the original parity protocol with the tagged executor's capture-state check."""

from hashlib import sha256
from pathlib import Path


ORIGINAL_SHA256 = "8638ce34d637ff823bd0b764de035efc630e27e5eeb20c7067d5b71faff11165"
OLD_GUARD = "    if fitter.is_cuda_graph_initialized:\n"
NEW_GUARD = "    if fitter._executor._use_cuda_graph or fitter._executor._graph is not None:\n"


def main():
    entry = Path(__file__).resolve()
    original = entry.with_name("device_parity.py")
    original_bytes = original.read_bytes()
    if sha256(original_bytes).hexdigest() != ORIGINAL_SHA256:
        raise ValueError("This correction requires the frozen parity driver")
    source = original_bytes.decode("utf-8")
    if source.count(OLD_GUARD) != 1:
        raise ValueError("Unexpected eager receipt guard")
    compiled = compile(source.replace(OLD_GUARD, NEW_GUARD), str(original), "exec")
    exec(compiled, {"__name__": "__main__", "__file__": str(entry)})


if __name__ == "__main__":
    main()
