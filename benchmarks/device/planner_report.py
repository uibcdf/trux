"""Replay the CPU, CUDA and hybrid comparisons of host planners."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

from .chunk_report import CNA, QN, references
from .collect_report import savings
from .finish_bench import PLANNERS
from .finish_report import CASES, read, replay
from .live_report import intervals, ms
from .resident_report import rows
from .scatter_controls import BUILDS
from .span_report import programs
from .sustain_report import label
from .whole import orders

CONFIRM = (True, "double", QN)
PASSES = [(key[1] == "double", key) for key in CASES]


def check_host(data, refs, known):
    result = {}
    cases = product((CNA, QN), (True, False), (32, 64))
    for r, (n, weighted, bits) in zip(data, cases, strict=True):
        ref = refs[n, weighted]
        programs(r, ("planner",), ref["native"], known)
        if (
            any(r[k] != ref[k] for k in ("n", "weighted", "input_digest"))
            or r["bits"] != bits
            or len(r["orders"]) != ref["length"]
            or len(r["ns"]) != ref["length"]
            or r["orders"][0] != r["orders"][-1]
            or any(len(bytes.fromhex(h)) != 32 for h in r["orders"])
        ):
            raise ValueError("invalid host cases or order hashes")
        for i, t in enumerate(r["ns"]):
            if (
                tuple(t) != (PLANNERS[::-1] if i % 2 else PLANNERS)
                or min(t.values()) <= 0
            ):
                raise ValueError("invalid host timing order")
        result[n, weighted, bits] = [[t[name] for t in r["ns"]] for name in PLANNERS]
    return result


def check_live(data, refs, known):
    original = {
        (r["n"], r["weighted"], r["mode"]): next(
            t["counters"][:4] for t in r["trials"] if t["variant"] == "rotate"
        )
        for r in rows("scatter_calls")
    }
    result = {}
    cases = product((CNA, QN), (True, False), ("mixed", "double"))
    expected = [name for group in orders(PLANNERS) for name in group] * 2
    for r, key in zip(data, cases, strict=True):
        n, weighted, mode = key
        ref = refs[n, weighted]
        programs(r, ("rotate", "collect", "planner"), ref["native"], known)
        if (
            any(r[k] != ref[k] for k in ("n", "weighted", "input_digest"))
            or r["mode"] != mode
            or r["frames"] != ref["frames"][:4]
        ):
            raise ValueError("incorrect live inputs or geometry")
        result[key] = {name: [] for name in PLANNERS}
        for t, name in zip(r["trials"], expected, strict=True):
            if (
                t["variant"] != "rotate"
                or t["planner"] != name
                or not 0 < t["order_ns"] < t["open_ns"]
                or t["counters"] != original[key]
            ):
                raise ValueError("incorrect live order, latency or counters")
            intervals(t, n, 4)
            result[key][name].append(t)
    return result


def checked(directory=None):
    def records(name):
        return read(directory, name, "planner")

    known = {}
    refs = references(rows("chunk_inputs"))
    for name in ("tiny", "controls"):
        for r, ref in zip(records(name), rows("scatter_" + name), strict=True):
            programs(r, (*BUILDS, "collect", "planner"), ref["native"], known)
            if any(
                r[k] != ref[k] for k in ("n", "mode", "weighted", "geometry", "results")
            ):
                raise ValueError("changed control geometry or recovery")
    host = check_host(records("host"), refs, known)
    live = check_live(records("live"), refs, known)
    sessions = replay(records(""), refs, known, planner_passes=PASSES)
    extra = replay(records("confirm"), refs, known, planner_passes=[(False, CONFIRM)])
    return host, live, sessions, extra[CONFIRM]


def compare(x, y):
    return f"{ms(x)} | {ms(y)} | {savings(y, x)}"


def metric(groups, key):
    x, y = ([t[key] for t in g] for g in groups)
    return compare(x, y)


def report(directory=None):
    host, live, sessions, extra = checked(directory)
    for (n, wt, bits), (x, y) in host.items():
        speed = median(a / b for a, b in zip(x, y, strict=True))
        print(
            f"| {label((n, wt))} | {bits} | {len(x)} | {compare(x, y)} | {speed:.2f}× |"
        )
    for (n, wt, mode), data in live.items():
        groups = [data[name] for name in PLANNERS]
        first = [[t["open_ns"] + t["seed_ns"] for t in g] for g in groups]
        print(
            f"| {label((n, wt))} | {mode} | {compare(*first)} | {metric(groups, 'total_ns')} |"
        )
    for (wt, mode, n), data in [*sessions.items(), (CONFIRM, extra)]:
        for route, title in (("gpu", "GPU"), ("fixed", "Hybrid")):
            groups = [data[route, name] for name in PLANNERS]
            same = sum(
                a["sm_mhz"][0] == b["sm_mhz"][0] for a, b in zip(*groups, strict=True)
            )
            print(
                f"| {label((n, wt))} | {mode} | {title} | {metric(groups, 'order_ns')} | {metric(groups, 'ns')} | {same}/{len(groups[0])} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    report(parser.parse_args().directory)
