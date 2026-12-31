"""Validate the complete two-payload sweep and its matching execution log."""

import ast
import hashlib
import json
from pathlib import Path
import statistics
import sys


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(path, log):
    data = json.loads(path.read_text())
    rows = data["records"]
    keys = sorted((int(r["payload_kg"]), r["case_id"]) for r in rows)
    digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    require(len(rows) == len(set(keys)) == 5180 and
            digest == "6704493d3e6f7495909f72e2b9c858b1e5e7ea1e4ddb4e2676d2e4d3f73a8339",
            "Wrong query or payload set")
    require(all(data[k] for k in ("stream_a", "stream_b", "p6a", "p6b", "p8a",
                                   "prefer_fit4", "enable_lin", "retry_only_octree")),
            "Unexpected solver configuration")
    require(not data["overall"]["cpp_external_rejections"], "External rejection")
    require(not any(data["npugraph_fallbacks"].values()), "NPUGraph fallback")
    for row in rows:
        require(row["payload_kg"] == row["attached_kg"] and
                row["accepted"] == row["native_success"] and
                not row["status"].startswith("err"), row["case_id"])
        for key in ("d_graph_capture", "d_graph_capture_err", "d_trajopt_cpp_fallbacks",
                    "d_fin_graph_captures", "d_fin_b1_captures", "d_fin_fallbacks",
                    "d_wide_fin_graph_captures", "d_wide_fin_fallbacks"):
            require(row[key] == 0, f"{row['case_id']} {key}")
    require(sum(r["d_graph_replay"] for r in rows) > 0, "No graph replay")
    text = log.read_text()
    require("PHASE9_VERIFIED" in text and "SAVED " in text, "Incomplete sweep")
    require(not any(s in text for s in ("Skipping CUDA graph capture", "falling back to eager",
                                        "enforce_eager=True", "[EXT_REJ]")), "Invalid graph run")
    hits = ast.literal_eval(next(line[11:] for line in text.splitlines()
                                 if line.startswith("CHOMP_HITS ")))
    require(all(hits[f"_lbfgs_chomp_{d}_kernel"] > 0 for d in ("fwd", "bwd")),
            "Missing CHOMP calls")
    for label, subset, minimum in (("3 kg", [r for r in rows if r["payload_kg"] == 3], 2576),
                                   ("0+3 kg", rows, 5153)):
        certified = sum(r["accepted"] for r in subset)
        require(certified >= minimum, f"{label} certified only {certified}")
        times = [r["plan_ms"] for r in subset]
        p95 = statistics.quantiles(times, n=100, method="inclusive")[94]
        print(f"{label} certified {certified}/{len(times)}, mean/p50/p95 (ms) "
              f"{statistics.mean(times):.3f}/{statistics.median(times):.3f}/{p95:.3f}")


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]))
