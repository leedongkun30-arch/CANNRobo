"""Guarded single-card launcher for cuRobo v2-Fast (v0.9.0) stepwise optimization on Ascend 910B3."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
from time import monotonic, sleep

CONTAINER = os.environ.get("ASCEND_MOTION_CONTAINER", "ascend-robotics")
EXCLUDED_DEVICES = {
    int(x) for x in os.environ.get("ASCEND_MOTION_EXCLUDE_DEVICES", "").split(",") if x.strip().isdigit()
}
ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT.parent / "910b-benchmark.lock"


def run_cmd(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=8)


def census(device):
    info = run_cmd("npu-smi", "info")
    health = re.search(rf"^\|\s*{device}\s+910B3\s+\|\s*OK\s+\|[^\n]*\n([^\n]*)", info, re.M)
    if not health or "Process id" not in info:
        raise RuntimeError(f"Card {device} is not healthy OK or incomplete report")
    usage = re.search(r"\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|", health[1])
    if not usage:
        raise RuntimeError("Unrecognized Ascend 910B utilization and HBM report")
    pids = {int(pid) for pid in re.findall(rf"^\|\s*{device}\s+\d+\s+\|\s*(\d+)\s+\|", info, re.M)}
    idle = bool(re.search(rf"No running processes found in NPU {device}\s*\|", info))
    if bool(pids) == idle:
        raise RuntimeError("Inconsistent Ascend 910B process table")
    return info, pids, int(usage[1]), int(usage[2])


def verify_idle(device):
    if device in EXCLUDED_DEVICES:
        raise RuntimeError(f"Card {device} is excluded via ASCEND_MOTION_EXCLUDE_DEVICES")
    info, pids, core, hbm = census(device)
    if pids or core or hbm > 4600:
        raise RuntimeError(f"Card {device} is active or unclear (pids={sorted(pids)}, core={core}, hbm={hbm})")
    return info


def find_idle_card(preferred=None):
    candidates = [preferred] if preferred is not None else [0, 1, 2, 3, 4, 5, 6, 7]
    for dev in candidates:
        if dev is None or dev in EXCLUDED_DEVICES:
            continue
        try:
            verify_idle(dev)
            if re.search(rf"^\s*{dev}\s+0\s+{dev}\s+Ascend 910B3", run_cmd("npu-smi", "info", "-m"), re.M):
                return dev
        except RuntimeError:
            continue
    raise RuntimeError("No healthy idle Ascend 910B3 card found")


def owned_pids(run_dir):
    lines = run_cmd("docker", "top", CONTAINER, "-eo", "pid,args").splitlines()
    marker = str(run_dir)
    return {int(line.split()[0]) for line in lines[1:] if marker in line}


def stop_owned(run_dir, child):
    pidfile = run_dir / "worker.pid"
    if pidfile.is_file():
        pid = int(pidfile.read_text().strip())
        body = (
            'if grep -azqF "$2" /proc/$1/cmdline 2>/dev/null; then '
            'pkill -KILL -P "$1" 2>/dev/null || true; '
            'kill -TERM "$1" 2>/dev/null || true; '
            'fi; '
            'for p in $(pgrep -f bishengir-compile 2>/dev/null || true); do '
            'tr "\\0" " " < /proc/$p/cmdline 2>/dev/null | grep -qF "$2" && kill -KILL "$p" 2>/dev/null || true; '
            'done'
        )
        subprocess.run(
            ["docker", "exec", "-u", "root", CONTAINER, "bash", "-c", body, "stop-v2fast-worker", str(pid), str(run_dir)],
            timeout=8, check=False,
        )
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--script", required=True)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--wall-limit", type=int, default=600)
    parser.add_argument("extra", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    extra = args.extra
    if extra and extra[0] == "--":
        extra = extra[1:]

    with LOCK_PATH.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = find_idle_card(args.device)
        for _ in range(2):
            verify_idle(device)
            sleep(0.5)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_tag = f"card{device}-{args.tag}-{stamp}"
        run_dir = ROOT / "results" / run_tag
        run_dir.mkdir(parents=True, exist_ok=False)
        for sub in ("home", "tmp", "cache", "logs"):
            (run_dir / sub).mkdir()

        (run_dir / "before.txt").write_text(verify_idle(device))
        out_json = run_dir / "result.json"
        receipt = {
            "device": device,
            "tag": args.tag,
            "run_dir": str(run_dir),
            "script": args.script,
            "owned_pids": [],
            "foreign_observed": False,
        }
        print(f"Admitting {run_tag} on idle healthy Ascend 910B3 card {device}", flush=True)
        start = monotonic()
        cmd = [
            "docker", "exec", "-u", "root", "-w", str(ROOT), CONTAINER,
            "bash", "worker_v2fast.sh", str(device), str(run_dir), str(out_json), args.script, *extra,
        ]
        with (run_dir / "worker.log").open("x") as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                while child.poll() is None:
                    _, seen, _, _ = census(device)
                    if seen:
                        ours = owned_pids(run_dir) | set(receipt["owned_pids"])
                        if seen - ours and child.poll() is None:
                            receipt["foreign_observed"] = True
                            raise RuntimeError(f"Foreign process appeared on card {device}: {sorted(seen - ours)}")
                        receipt["owned_pids"] = sorted(set(receipt["owned_pids"]) | (seen & ours))
                    if monotonic() - start >= args.wall_limit:
                        raise TimeoutError(f"Wall limit {args.wall_limit}s exceeded")
                    sleep(0.5)
            except (RuntimeError, TimeoutError, subprocess.SubprocessError) as err:
                receipt["error"] = str(err)
                print(f"GUARD ABORT: {err}", flush=True)
            finally:
                if child.poll() is None:
                    stop_owned(run_dir, child)
                receipt["returncode"] = child.poll()
                receipt["wall_seconds"] = round(monotonic() - start, 3)

        receipt["guarded"] = (
            receipt["returncode"] == 0
            and bool(receipt["owned_pids"])
            and not receipt["foreign_observed"]
            and out_json.is_file()
        )
        try:
            (run_dir / "after.txt").write_text(verify_idle(device))
            receipt["released_idle"] = True
        except RuntimeError as err:
            receipt["released_idle"] = False
            receipt["release_message"] = str(err)

        (run_dir / "device.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt), flush=True)
        return 0 if (receipt["guarded"] and receipt["released_idle"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
