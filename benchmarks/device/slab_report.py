"""Check recorded layouts against CPU results and the earlier compact scan."""

from itertools import product
from statistics import median

from .resident import MODES
from .resident_report import rows
from .slabs import INDICES, LAYOUTS, ORDERS, SHAPES


def key(row):
    return tuple(row[k] for k in ("input", "weighted", "batch", "n", "bits"))


def check(series, cpu, previous):
    inputs = {r["input"] for r in previous}
    expected = {
        (name, w, b, n, bits)
        for name, w, (b, n), bits in product(inputs, (False, True), SHAPES, (32, 64))
    }
    if len(expected) != 40 or len(series) != 40 or len(cpu) != 40:
        raise ValueError("incomplete shape matrix")
    host = {key(r): r for r in cpu}
    old = {key(r): r for r in previous}
    programs = series[0]["programs"]
    if (
        set(programs) != {*LAYOUTS, "audit_mask", "audit_bitmap"}
        or len(set(programs.values())) != 6
    ):
        raise ValueError("missing build")
    for test in series:
        k = key(test)
        if k not in expected or k not in host:
            raise ValueError("duplicate or unknown case")
        expected.remove(k)
        ref = host[k]
        if test["programs"] != programs or ref["programs"] != cpu[0]["programs"]:
            raise ValueError("binary changed")
        for field in ("geometry", "native", "cells", "hidden", "input_digest"):
            if test[field] != ref[field]:
                raise ValueError("CPU mismatch")
        if test["n"] <= 512 and test["geometry"] != old[k]["geometry"]:
            raise ValueError("geometry changed from compact scan")
        workers = {"1"} if test["batch"] == 1 else {"1", "2", "4"}
        if set(ref["cpu_ns"]) != workers or any(
            len(t) != len(ORDERS) or min(t) <= 0 for t in ref["cpu_ns"].values()
        ):
            raise ValueError("missing CPU times")
        modes = MODES if test["bits"] == 32 else MODES[1:]
        if set(test["results"]) != set(modes):
            raise ValueError("incomplete precision matrix")
        for mode, r in test["results"].items():
            if mode != "single" and (
                r["device"] != test["batch"] or r["cells"] != test["cells"]
            ):
                raise ValueError("unexpected host fallback")
            if k in old and any(
                r[f] != old[k]["results"][mode]["after"][f]
                for f in ("device", "cells", "retries")
            ):
                raise ValueError("previous decision mismatch")
            count = len(ORDERS) if test["bits"] == 64 else 0
            if set(r["total_ns"]) != set(LAYOUTS) or any(
                len(t) != count or any(x <= 0 for x in t)
                for t in r["total_ns"].values()
            ):
                raise ValueError("incomplete GPU series")
            checks = r["checks"]
            if (
                set(checks) != set(INDICES)
                or len({(v["kept"], v["skipped"]) for v in checks.values()}) != 1
            ):
                raise ValueError("different power decisions")
            if any(not 0 <= v["pruned"] <= v["skipped"] for v in checks.values()):
                raise ValueError("lost candidate")
        totals = {
            sum(test["results"][m]["checks"]["mask"][f] for f in ("kept", "skipped"))
            for m in ("double", "mixed")
        }
        if len(totals) != 1:
            raise ValueError("different visit counts")
    return host


def cpu_baselines(host):
    # Retain the strongest matching median. The Rust reader's limit is
    # higher in this run, so compare prepared data and geometry explicitly.
    best = {
        k: min(median(t) for t in row["cpu_ns"].values()) for k, row in host.items()
    }
    for name in ("cpu", "again", "exclusion_cpu", "slabs_repeat"):
        source = rows(name)
        expected = {k for k in host if (k[3] == 1023) == (name == "slabs_repeat")}
        for r in source:
            k = key(r)
            if k not in expected:
                raise ValueError("extra or repeated host case")
            expected.remove(k)
            ref = host[k]
            if any(
                r[f] != ref[f]
                for f in ("native", "geometry", "input_digest", "cells", "hidden")
            ):
                raise ValueError("reference changed")
            if name == "slabs_repeat" and r["programs"] != ref["programs"]:
                raise ValueError("repeat control build changed")
            count = {
                "cpu": 5,
                "again": 5,
                "exclusion_cpu": 6,
                "slabs_repeat": len(ORDERS),
            }[name]
            if set(r["cpu_ns"]) != set(ref["cpu_ns"]) or any(
                len(t) != count or min(t) <= 0 for t in r["cpu_ns"].values()
            ):
                raise ValueError("missing host timings")
            best[k] = min(best[k], *(median(t) for t in r["cpu_ns"].values()))
        if expected:
            raise ValueError("incomplete CPU matrix")
    return best


def table(mode="mixed"):
    series = rows("slabs")
    host = cpu_baselines(check(series, rows("slabs_cpu"), rows("exclusion")))
    for r in series:
        if r["bits"] != 64:
            continue
        result = r["results"][mode]
        name = "5CNA" if r["input"].startswith("5cna") else "QN"
        label = [
            name,
            "Weighted" if r["weighted"] else "Plain",
            f"{r['batch']} × {r['n']}",
        ]
        best = host[key(r)]
        times = [best, *[median(result["total_ns"][name]) for name in LAYOUTS]]
        counts = [result["checks"][name] for name in INDICES]
        yield [
            *label,
            *[f"{x / 1e6:.2f}" for x in times],
            *[f"{100 * v['pruned'] / (v['skipped'] + v['kept']):.1f}%" for v in counts],
        ]


if __name__ == "__main__":
    for mode in ("mixed", "double"):
        print(mode)
        for row in table(mode):
            print("|", " | ".join(row), "|")
