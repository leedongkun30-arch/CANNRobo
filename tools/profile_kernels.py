# SPDX-License-Identifier: Apache-2.0
"""把昇腾 profiler 的 ``kernel_details.csv`` 按**模块名**汇总。

为什么需要它：`tools/bench.py --breakdown` 量的是 host 侧 exclusive 时间，而开 graph 之后
启动地板消失、排序会变（`docs/pypto-notes.md` §20）。设备侧的账单要靠
``torch_npu.profiler``，但它导出的 CSV 里**所有 PyPTO kernel 都叫 ``_Z6kernel...``**
——每个模块的 ``@pl.jit`` 函数都叫 ``kernel``，符号只在参数类型序列上有区别。

本工具从 ``src/cannrobo/pypto/*.py`` 抽每个 ``kernel(...)`` 的形参 dtype 顺序，按
Itanium 规则生成 mangled 后缀，再和 CSV 里的符号**精确**匹配。
（前缀匹配会把短签名错配到长签名上，别那么写。）

采集（在板上，profile 完**记得删**：一次 3 轮就有 ~187 MB）::

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ) as prof:
        for _ in range(3):
            run_one_round(); torch.npu.synchronize(); prof.step()

然后::

    python tools/profile_kernels.py <out_dir>/*/ASCEND_PROFILER_OUTPUT/kernel_details.csv

``prof.key_averages()`` 在 torch_npu 2.12 上不存在，所以只能走 CSV。
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import pathlib
import re
import sys

#: pl 的 dtype 名 -> Itanium 里指针参数的写法。
_LETTER = {"fp32": "Pf", "int32": "Pi", "uint8": "Ph", "int64": "Pl"}
_PREFIX = "_Z6kernel"


def mangle(dtypes: list[str]) -> str | None:
    """按 Itanium 的替换规则把 dtype 序列写成 mangled 后缀。

    首次出现的类型写全称并进替换表，再出现就写 ``S_`` / ``S0_`` / ``S1_``…
    """
    out: list[str] = []
    subs: list[str] = []
    for dtype in dtypes:
        letter = _LETTER.get(dtype)
        if letter is None:
            return None
        if letter in subs:
            index = subs.index(letter)
            out.append("S_" if index == 0 else f"S{index - 1}_")
        else:
            out.append(letter)
            subs.append(letter)
    return "".join(out)


def kernel_signatures(src: pathlib.Path) -> dict[str, set[tuple[str, int]]]:
    """``{mangled 后缀: {(模块名, 形参个数)}}``，扫 ``src`` 下所有 ``kernel(...)``。"""
    sigs: dict[str, set[tuple[str, int]]] = {}
    for path in sorted(src.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name != "kernel":
                continue
            dtypes: list[str] | None = []
            for arg in node.args.args:
                if arg.annotation is None:
                    dtypes = None
                    break
                found = re.search(
                    r",\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]$", ast.unparse(arg.annotation)
                )
                if not found:
                    dtypes = None
                    break
                dtypes.append(found.group(1))
            if not dtypes:
                continue
            suffix = mangle(dtypes)
            if suffix:
                sigs.setdefault(suffix, set()).add((path.stem, len(dtypes)))
    return sigs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_path", help="ASCEND_PROFILER_OUTPUT/kernel_details.csv")
    parser.add_argument("--rounds", type=float, default=1.0, help="profile 了几轮（用来摊平）")
    parser.add_argument(
        "--top-aten",
        type=int,
        default=0,
        help="再列出最贵的 N 个非 PyPTO kernel（aten 侧的账单；0 表示只给合计）",
    )
    parser.add_argument(
        "--src",
        default=str(pathlib.Path(__file__).resolve().parent.parent / "src/cannrobo/pypto"),
        help="pypto 源码目录",
    )
    args = parser.parse_args(argv)

    sigs = kernel_signatures(pathlib.Path(args.src))
    agg: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    aten: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    other = [0.0, 0.0]
    with open(args.csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                duration = float(row["Duration(us)"])
            except (TypeError, ValueError, KeyError):
                continue
            name = row.get("Name", "")
            if name.startswith(_PREFIX):
                bucket = agg[name[len(_PREFIX) :]]
            else:
                bucket = other
                aten_bucket = aten[name]
                aten_bucket[0] += 1
                aten_bucket[1] += duration
            bucket[0] += 1
            bucket[1] += duration

    kernel_total = sum(v[1] for v in agg.values())
    total = kernel_total + other[1]
    if not total:
        print("CSV 里没有可用的 Duration(us) 列", file=sys.stderr)
        return 1
    rounds = max(args.rounds, 1e-9)
    print(
        f"设备侧合计 {total / 1000 / rounds:.1f} ms/轮"
        f"（PyPTO kernel {kernel_total / 1000 / rounds:.1f}、其余 aten {other[1] / 1000 / rounds:.1f}）\n"
    )
    print(f"{'模块':32s} {'形参':>4s} {'次/轮':>6s} {'ms/轮':>7s} {'占比':>6s} {'µs/次':>7s}")
    print("-" * 70)
    for suffix, (count, duration) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        hit = sigs.get(suffix)
        if hit:
            label = "/".join(sorted(name for name, _ in hit))
            nargs = next(iter(hit))[1]
        else:
            label, nargs = f"?? {suffix[:22]}", 0
        print(
            f"{label[:32]:32s} {nargs:4d} {count / rounds:6.0f} {duration / 1000 / rounds:7.2f} "
            f"{100 * duration / total:5.1f}% {duration / count:7.1f}"
        )
    if other[0]:
        print(
            f"{'（非 PyPTO 的 aten kernel 合计）':32s} {'':>4s} {other[0] / rounds:6.0f} "
            f"{other[1] / 1000 / rounds:7.2f} {100 * other[1] / total:5.1f}%"
        )
    if args.top_aten and aten:
        print(f"\n最贵的 {args.top_aten} 个 aten kernel：")
        print(f"{'kernel':52s} {'次/轮':>6s} {'ms/轮':>7s} {'占比':>6s} {'µs/次':>7s}")
        print("-" * 82)
        ranked = sorted(aten.items(), key=lambda kv: -kv[1][1])[: args.top_aten]
        for name, (count, duration) in ranked:
            print(
                f"{name[:52]:52s} {count / rounds:6.0f} {duration / 1000 / rounds:7.2f} "
                f"{100 * duration / total:5.1f}% {duration / count:7.1f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
