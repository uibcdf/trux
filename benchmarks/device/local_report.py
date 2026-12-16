"""Verify recorded adjacency runs against the previous scan and CPU controls."""

from statistics import median

from . import slab_report
from .local import BUILDS, COUNTERS, ORDERS, ROUTES
from .resident_report import rows
from .slab_report import key


def check_counts(c, maximum):
    if set(c) != set(COUNTERS) or not all(
        type(x) is int and x >= 0 for x in c.values()
    ):
        raise ValueError("invalid search counters")
    if not (
        c["hidden"] <= c["scans"] <= c["searches"] <= maximum
        and c["searches"] - c["hidden"] <= c["conflicts"] <= c["visited"] <= c["active"]
        and c["active"] >= 5 * c["searches"]
    ):
        raise ValueError("inconsistent search counts")


def check(series):
    scans = rows("slabs")
    host = slab_report.check(scans, rows("slabs_cpu"), rows("exclusion"))
    previous = {key(row): row for row in scans}
    if len(series) != len(previous):
        raise ValueError("incomplete matrix")
    builds = series[0]["programs"]
    if (
        set(builds) != set(BUILDS)
        or len(set(builds.values())) != len(BUILDS)
        or any(len(digest) != 64 for digest in builds.values())
    ):
        raise ValueError("wrong builds")
    for row in series:
        ref = previous.pop(key(row), None)
        if not ref or row["programs"] != builds:
            raise ValueError("duplicate case or build mismatch")
        for k in ("native", "geometry", "input_digest", "hidden", "cells"):
            if row[k] != ref[k]:
                raise ValueError("reference mismatch")
        if set(row["results"]) != set(ref["results"]):
            raise ValueError("precision mismatch")
        n = row["batch"]
        searches = n * (row["n"] - 4)
        for mode, results in row["results"].items():
            if set(results) != set(ROUTES):
                raise ValueError("missing route")
            tag = results["tag"]
            if tag["checks"] is not None or any(
                tag[k] != ref["results"][mode][k]
                for k in ("device", "cells", "retries")
            ):
                raise ValueError("tagged scan changed")
            for name, r in results.items():
                if not (
                    0 <= r["device"] <= n
                    and 0 <= r["cells"] <= row["cells"]
                    and bool(r["cells"]) == bool(r["device"])
                    and r["retries"] >= 0
                ):
                    raise ValueError("invalid frame count")
                if mode != "mixed" and r["retries"]:
                    raise ValueError("unexpected mixed retry")
                if mode != "single" and (
                    r["device"] != n or r["cells"] != row["cells"]
                ):
                    raise ValueError("unexpected CPU reconstruction")
                if (
                    len(r["total_ns"]) != (len(ORDERS) if row["bits"] == 64 else 0)
                    or r["first_ns"] <= 0
                    or any(t <= 0 for t in r["total_ns"])
                ):
                    raise ValueError("missing timings")
                if name == "tag":
                    continue
                c = r["checks"]
                check_counts(c, searches)
                if mode != "single" and c["searches"] != searches:
                    raise ValueError("incomplete traversal")
            if mode == "single":
                continue
            a, b = (results[k]["checks"] for k in ("local", "star"))
            if (
                any(a[k] != b[k] for k in ("active", "conflicts", "hidden"))
                or b["scans"] > a["scans"]
            ):
                raise ValueError("changed cavity")
        for name in ROUTES[1:]:
            if (
                row["results"]["double"][name]["checks"]
                != row["results"]["mixed"][name]["checks"]
            ):
                raise ValueError("precision affected traversal")
    return slab_report.cpu_baselines(host)


def table(series, host, mode):
    for row in series:
        if row["bits"] != 64:
            continue
        results = row["results"][mode]
        counts = results["star"]["checks"]
        values = [
            "QN" if "QN" in row["input"] else "5CNA",
            "Weighted" if row["weighted"] else "Plain",
            f"{row['batch']} × {row['n']}",
            f"{host[key(row)] / 1e6:.2f}",
            *(f"{median(results[k]['total_ns']) / 1e6:.2f}" for k in ROUTES),
            f"{counts['visited'] / counts['active']:.2%}",
            f"{counts['scans']:,}",
        ]
        print("| " + " | ".join(values) + " |")


if __name__ == "__main__":
    series = rows("local")
    host = check(series)
    for mode in ("mixed", "double"):
        print(mode)
        table(series, host, mode)
