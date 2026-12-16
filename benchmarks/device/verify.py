"""Check raw device decisions against Rust and an independent integer lift."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def lifted_sign(points):
    """Sign of the 5 by 5 determinant in original coordinates."""
    ratios = [[float(v).as_integer_ratio() for v in row] for row in points]
    # Binary64 denominators are powers of two, so the largest is a multiple of all.
    scale = max(d for row in ratios for _, d in row)
    rows = []
    for row in ratios:
        x, y, z, w = [a * (scale // d) for a, d in row]
        rows.append([1, x, y, z, x * x + y * y + z * z - w * scale])
    det = 0
    for perm in itertools.permutations(range(5)):
        inversions = sum(a > b for a, b in itertools.combinations(perm, 2))
        term = math.prod(row[col] for row, col in zip(rows, perm, strict=True))
        det += -term if inversions % 2 else term
    return 1 if det < 0 else 2 if det > 0 else 3


def trace(work, cpu):
    data = (work / (cpu["name"] + ".trace")).read_bytes()
    if digest(data) != cpu["trace"]:
        raise ValueError("trace digest mismatch")
    sites, n, weighted = map(int, np.frombuffer(data, "<u4", 3))
    if (sites, n, weighted) != (cpu["sites"], cpu["queries"], cpu["weighted"]):
        raise ValueError("trace header mismatch")
    p = np.frombuffer(data, "<f8", sites * 4, 12).reshape(-1, 4)
    q = np.frombuffer(data, "<u4", n * 5, 12 + sites * 32).reshape(-1, 5)
    oracle = np.frombuffer(data, "u1", offset=12 + sites * 32 + n * 20)
    if not weighted and p[:, 3].any():
        raise ValueError("unexpected weights")
    if len(oracle) != n or np.count_nonzero(oracle == 3) != cpu["zeros"]:
        raise ValueError("oracle mismatch")
    return p, q, oracle


def decisions(raw, oracle):
    if raw.shape != oracle.shape or np.any(raw > 2):
        raise ValueError("invalid device output")
    if np.any((raw != 0) & (raw != oracle)):
        raise ValueError("incorrect accepted sign")
    return np.flatnonzero(raw == 0)


def verify(work, cpu, engines, runs):
    name = cpu["name"]
    p, q, oracle = trace(work, cpu)
    stress = name.startswith("stress-")
    if not stress:
        # A run of queries on one inserted site is an optimistic ceiling.
        # The next cell to visit may itself depend on the preceding sign.
        column = cpu.get("query_column", 4)
        edges = np.flatnonzero(q[1:, column] != q[:-1, column]) + 1
        sizes = np.diff(np.r_[0, edges, len(q)])
        by_site = {
            "runs": len(sizes),
            "median": float(np.median(sizes)),
            "p95": int(np.quantile(sizes, 0.95, method="higher")),
            "largest": int(sizes.max()),
        }
    checked = {}
    sample = range(len(q)) if stress else np.linspace(0, len(q) - 1, 64, dtype=int)
    for run, cores in runs:
        if run == "sites":
            binary_dir = work / "sites"
            phases, count = ("site1", "site8", "site32", "site128"), 8
        else:
            binary_dir = work
            phases, count = ("full", "resident", "dispatch", "chunks"), 12
        for engine in engines:
            path = work / f"{run}-{engine}-{name}"
            row = json.loads(path.with_suffix(".json").read_text())
            raw = np.fromfile(path.with_suffix(".raw"), dtype="u1")
            misses = decisions(raw, oracle)
            if (row["backend"], row["queries"], row["unresolved"]) != (
                engine,
                len(q),
                len(misses),
            ):
                raise ValueError("device record mismatch")
            if any(len(row[phase + "_ns"]) != count for phase in phases):
                raise ValueError("incomplete samples")
            indices = set(sample).union(misses)
            for i in indices:
                if i not in checked:
                    checked[i] = lifted_sign(p[q[i]])
                if checked[i] != oracle[i]:
                    raise ValueError(f"integer disagreement for {name} query {i}")
            row["output"] = digest(raw)
            raw[misses] = [checked[i] for i in misses]
            if not np.array_equal(raw, oracle):
                raise ValueError("exact repair failed")
            row.update(
                name=name,
                run=run,
                host_cores=cores,
                trace=cpu["trace"],
                binary=digest((binary_dir / engine).read_bytes()),
                independent=len(indices),
                repaired=digest(raw),
            )
            # The optional process monitor samples RSS in KiB and thread count.
            stats = path.with_suffix(".monitor.json")
            if stats.exists():
                status = json.loads(stats.read_text())
                if status["status"] != 0:
                    raise ValueError("monitor recorded failure")
                row["sampled_rss_kib"], row["sampled_threads"] = status["peak"]
            if not stress:
                row["by_site"] = by_site
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=["cuda", "opencl", "sycl", "mixed", "probe"],
        default=["cuda", "opencl", "sycl"],
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--sites", action="store_true", help="check the weighted site grouping sweep"
    )
    group.add_argument(
        "--full", action="store_true", help="also check repeated molecular runs"
    )
    group.add_argument(
        "--precision",
        action="store_true",
        help="verify CUDA FP64, first pass and mixed replays",
    )
    args = parser.parse_args()
    for cpu in map(json.loads, (args.work / "cpu.jsonl").read_text().splitlines()):
        runs = [("first", 1)]
        if args.precision:
            rows = list(verify(args.work, cpu, ["cuda", "mixed", "probe"], runs))
            if not cpu["name"].startswith("stress-"):
                rows.extend(verify(args.work, cpu, ["mixed", "cuda"], [("repeat", 1)]))
            if len({r["repaired"] for r in rows}) != 1:
                raise ValueError("different results after exact repair")
            if len({r["output"] for r in rows if r["backend"] != "probe"}) != 1:
                raise ValueError("different FP64 and mixed decisions")
            for row in rows:
                print(json.dumps(row))
            continue
        if args.sites:
            if cpu["name"].startswith("stress-") or not cpu["weighted"]:
                continue
            runs = [("sites", 2)]
        elif args.full and not cpu["name"].startswith("stress-"):
            runs.extend([("repeat", 1), ("two", 2), ("twice", 2)])
        for row in verify(args.work, cpu, args.engines, runs):
            print(json.dumps(row))
