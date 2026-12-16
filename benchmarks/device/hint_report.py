"""Check recorded full-input and candidate-count trials, then print medians."""

from itertools import product
from statistics import median

from .hint_bench import BATCHES, BUILDS, WIDE, orders, routes
from .local_report import check as previous_hosts
from .local_report import check_counts
from .resident import MODES
from .resident_report import rows
from .slab_report import key

SITES = {"5cna-input.npz": 7232, "8glv-QN-input.npz": 36193}


def inspections(n):
    return n - 4 if n <= 2048 else (n + 255) // 256


def matrix(bits):
    return {
        (name, w, batch, n, precision)
        for name, total in SITES.items()
        for w, (batch, n), precision in product(
            (True, False), (*BATCHES, (1, total)), bits
        )
    }


def check_disputes(row):
    disputes = row["disputes"]
    if key(row) != ("8glv-QN-input.npz", True, 1, 36193, 32):
        if disputes:
            raise ValueError("new Qhull disagreement")
        return
    if len(disputes) != 1:
        raise ValueError("missing binary32 certificate")
    proof = disputes[0]
    accepted = {tuple(sorted(t)) for t in proof["accepted"]}
    rejected = {tuple(sorted(t[:4])) for t in proof["rejected"]}
    if (
        proof["frame"] != 0
        or len(accepted) != 4
        or len(rejected) != 6
        or proof["tests"] != 4 * (row["n"] - 4)
        or accepted & rejected
        or any(
            len(t) != 5 or len(set(t)) != 5 or min(t) < 0 or max(t) >= row["n"]
            for t in proof["rejected"]
        )
    ):
        raise ValueError("invalid binary32 certificate")


def check_route(row, mode, name, r):
    b, n = row["batch"], row["n"]
    if (
        len(r["total_ns"]) != (len(orders(n)) if row["bits"] == 64 else 0)
        or r["first_ns"] <= 0
        or any(t <= 0 for t in r["total_ns"])
    ):
        raise ValueError("missing timings")
    if not (
        0 <= r["device"] <= b
        and 0 <= r["cells"] <= row["cells"]
        and bool(r["device"]) == bool(r["cells"])
        and r["retries"] >= 0
    ):
        raise ValueError("invalid device totals")
    if mode != "mixed" and r["retries"]:
        raise ValueError("unexpected retry")
    if mode != "single" and (r["device"] != b or r["cells"] != row["cells"]):
        raise ValueError("unexpected recovery")
    if name in WIDE:
        checks = r["checks"]
        count = b * inspections(n)
        check_counts(checks, count)
        if mode != "single" and checks["searches"] != count:
            raise ValueError("missing traversal checks")


def check(series, cpu, repeat=None):
    gpu_keys, cpu_keys = matrix((32, 64)), matrix((64,))
    if len(series) != len(gpu_keys) or len(cpu) != len(cpu_keys):
        raise ValueError("incomplete shape matrix")
    earlier = rows("local")
    best = previous_hosts(earlier)
    old = {key(r): r for r in earlier}
    programs = series[0]["programs"]
    if (
        set(programs) != set(BUILDS)
        or len(set(programs.values())) != len(BUILDS)
        or set(cpu[0]["programs"]) != {"cpu"}
    ):
        raise ValueError("wrong build matrix")
    host = {key(r): r for r in cpu}
    if set(host) != cpu_keys:
        raise ValueError("invalid CPU matrix")
    if repeat is None:
        repeat = rows("hints_repeat")
    second = {key(r): r for r in repeat}
    if len(repeat) != len(cpu_keys) or set(second) != cpu_keys:
        raise ValueError("invalid repeat matrix")
    reference = {}
    fields = ("geometry", "input_digest", "native", "hidden", "cells")
    for r in series:
        k = key(r)
        if (
            k not in gpu_keys
            or r["programs"] != programs
            or r["native"] != earlier[0]["native"]
        ):
            raise ValueError("unexpected case or binary")
        gpu_keys.remove(k)
        check_disputes(r)
        if k in old and any(r[f] != old[k][f] for f in fields):
            raise ValueError("changed input or geometry")
        if k in host:
            ref = host[k]
            if (
                ref["programs"] != cpu[0]["programs"]
                or ref["disputes"]
                or any(ref[f] != r[f] for f in fields)
            ):
                raise ValueError("CPU mismatch")
            if any(ref[f] != second[k][f] for f in (*fields, "programs", "disputes")):
                raise ValueError("repeat changed workload")
            estimates = []
            for record in (ref, second[k]):
                data = record["cpu_ns"]
                if set(data) != ({"1"} if r["batch"] == 1 else {"1", "2", "4"}) or any(
                    len(t) != len(orders(r["n"])) or min(t) <= 0 for t in data.values()
                ):
                    raise ValueError("missing CPU timing")
                estimates.extend(median(t) for t in data.values())
            current = min(estimates)
            reference[k] = min(current, best.get(k, current))
        if set(r["results"]) != set(MODES if r["bits"] == 32 else MODES[1:]):
            raise ValueError("incomplete precision matrix")
        for mode, d in r["results"].items():
            if set(d) != set(routes(r["n"])):
                raise ValueError("missing candidate count")
            for name, result in d.items():
                check_route(r, mode, name, result)
            if k in old:
                base = old[k]["results"][mode]["star"]
                if any(
                    d[name][f] != base[f]
                    for f in ("device", "cells", "retries")
                    for name in ("star", "wide")
                ):
                    raise ValueError("changed prior decisions")
                if d["wide"]["checks"] != base["checks"]:
                    raise ValueError("changed prior visits")
            if mode != "single":
                for name in WIDE:
                    c = d[name]["checks"]
                    if any(
                        c[f] != d["wide"]["checks"][f]
                        for f in ("active", "hidden", "conflicts")
                    ):
                        raise ValueError("different conflict region")
                    if c != r["results"]["double"][name]["checks"]:
                        raise ValueError("changed traversal across precisions")
    return reference


def table(series, ref, mode):
    for r in series:
        if r["bits"] != 64:
            continue
        results = r["results"][mode]
        values = [
            "5CNA" if r["input"].startswith("5cna") else "QN",
            "Weighted" if r["weighted"] else "Plain",
            f"{r['batch']} × {r['n']:,}",
            f"{ref[key(r)] / 1e6:.2f}",
            *(
                f"{median(results[k]['total_ns']) / 1e6:.2f}" if k in results else "—"
                for k in ("star", *WIDE)
            ),
        ]
        print("| " + " | ".join(values) + " |")


if __name__ == "__main__":
    series = rows("hints")
    host = check(series, rows("hints_cpu"))
    for mode in ("mixed", "double"):
        print(mode)
        table(series, host, mode)
