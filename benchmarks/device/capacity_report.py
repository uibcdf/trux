"""Replay session capacity and deferred transfer measurements independently of CUDA."""

import argparse
from itertools import permutations, product
from pathlib import Path
from statistics import median

from .balance_bench import fingerprint
from .block_report import workspace
from .capacity_bench import CONFIGS, LAYOUTS, options
from .capacity_controls import SETTINGS
from .capacity_cpu import ROUTES as CPU_ROUTES
from .chunk_report import CNA, QN, references
from .collect_report import savings
from .finish_bench import WIDTHS, groups
from .finish_report import read
from .group_bench import schedule
from .live_report import intervals, ms, series, tail
from .resident import MODES
from .resident_report import rows
from .span_report import extra, programs
from .sustain_report import check_trial, label
from .whole import orders

LIVE_CASES = tuple(product((CNA, QN), ("mixed", "double"), (True, False)))
CHUNK_CASES = tuple(product((CNA, QN), ("mixed", "double"), (True,)))


def match(r, ref, mode):
    if r["mode"] != mode or any(
        r[k] != ref[k] for k in ("input", "n", "weighted", "input_digest")
    ):
        raise ValueError("incorrect comparison workload")


def check_live(data, refs, known):
    baseline = {}
    for r in rows("scatter_calls"):
        k = (r["n"], r["mode"], r["weighted"])
        baseline[k] = next(
            t["counters"] for t in r["trials"] if t["variant"] == "rotate"
        )
    results = {}
    for r, (n, mode, weighted) in zip(data, LIVE_CASES, strict=True):
        key = (n, mode, weighted)
        ref = refs[n, weighted]
        match(r, ref, mode)
        programs(r, ("rotate", "collect", "planner"), ref["native"], known)
        if r["frames"] != ref["frames"]:
            raise ValueError("changed geometry")
        result = results[key] = {name: [] for name in LAYOUTS}
        expected = (layout for group in permutations(LAYOUTS) for layout in group)
        for t, layout in zip(r["trials"], expected, strict=True):
            config = options(n, layout)
            if (
                t["layout"] != layout
                or t["variant"] != "rotate"
                or t["counters"] != baseline[key]
                or not 0 < t["order_ns"] < t["open_ns"]
                or len(t["sm_mhz"]) != 2
                or min(t["sm_mhz"]) <= 0
            ):
                raise ValueError("incorrect live trial")
            intervals(
                t, n, ref["length"], width=config["frames"], buffers=config["buffers"]
            )
            result[layout].append(t)
    return results


def check_chunks(data, refs, known):
    results = {}
    for r, (n, mode, weighted) in zip(data, CHUNK_CASES, strict=True):
        ref = refs[n, weighted]
        match(r, ref, mode)
        programs(r, ("batch", "collect", "planner"), ref["native"], known)
        width = WIDTHS[n]
        if (
            len(r["cpu_mask"]) != 4
            or sorted(set(r["cpu_mask"])) != r["cpu_mask"]
            or r["width"] != width
        ):
            raise ValueError("incorrect CPU allocation or capacity")
        result = results[n, mode, weighted] = {key: [] for key in CONFIGS}
        path = groups(n)
        for t, (route, layout) in zip(
            r["trials"], schedule(CONFIGS, False, mode == "double"), strict=True
        ):
            if (
                t["layout"] != layout
                or not 0 < t["order_ns"] < t["open_ns"]
                or len(t["sm_mhz"]) != 2
                or min(t["sm_mhz"]) <= 0
            ):
                raise ValueError("incorrect layout or plan timing")
            check_trial(
                t,
                route,
                ref,
                groups=path,
                extra_bytes=width * extra(n, mode) + 2 * n,
                width=width,
                mode=mode,
                compact=True,
                round_timing=True,
            )
            final = [t["device"], t["pinned"]]
            initial = (
                final if layout == "eager" else [t["device"] - 2 * 96 * n * width, 0]
            )
            expected = [initial] * 4 + [final] * 5
            if t["allocations"] != expected:
                raise ValueError("incorrect allocation boundary")
            result[route, layout].append(t)
    return results


def check_controls(data, known):
    for r, ref, key in zip(
        data, rows("grid_controls"), product((False, True), MODES), strict=True
    ):
        weighted, mode = key
        n = ref["n"]
        programs(
            r, ("batch", "collect", "planner"), rows("chunk_inputs")[0]["native"], known
        )
        if (r["weighted"], r["mode"], r["n"]) != (weighted, mode, n) or r[
            "drained"
        ] is weighted:
            raise ValueError("incorrect control cases")
        width = 3
        core = workspace(n, mode, "b5", width) + width * extra(n, mode) + 2 * n
        for t, ((depth, compact), reuse) in zip(
            r["trials"], product(SETTINGS, (False, True)), strict=True
        ):
            payload = (96 if compact else 192) * n * width
            status = t["status"]
            # Cache priming stays synchronous if each leading row recovers.
            after = (
                t["initial"]
                if reuse and all(status[::width])
                else [
                    t["initial"][0] + depth * payload,
                    depth * (payload + 20 * width + 4),
                ]
            )
            if (
                tuple(t[k] for k in ("buffers", "compact", "reuse"))
                != (depth, compact, reuse)
                or t["initial"] != [core + (16 * n if reuse else 0), 0]
                or t["allocated"] != after
                or t["geometry"] != ref["geometry"]
                or len(status) != 10
                or not status[2] & 1
                or any(
                    s not in (0, 2) if mode == "single" else s != 0
                    for i, s in enumerate(status)
                    if i != 2
                )
            ):
                raise ValueError("incorrect control lifecycle or geometry")


def check_cpu(data, refs):
    result = {}
    for r, n in zip(data, (CNA, QN), strict=True):
        ref = refs[n, True]
        mask = r["cpu_mask"]
        if (
            any(
                r[k] != ref[k]
                for k in ("n", "input", "weighted", "input_digest", "native")
            )
            or len(mask) != 4
            or sorted(set(mask)) != mask
        ):
            raise ValueError("incorrect CPU workload or affinity")
        expected = [fingerprint([ref["frames"][i] for i in g]) for g in groups(n)]
        comparison = result[n] = {route: [] for route in CPU_ROUTES}
        variants = (route for rotation in orders(CPU_ROUTES) for route in rotation)
        for t, route in zip(r["trials"], variants, strict=True):
            parts = [t[k] for k in ("open_ns", "seed_ns", "close_ns")] + t["calls"]
            if (
                t["route"] != route
                or t["workers"] != {"one": 1, "pair": 2, "cpu2": 2, "cpu4": 4}[route]
                or len(t["calls"]) != len(expected)
                or t["geometry"] != expected
                or min(parts) <= 0
                or sum(parts) > t["ns"]
            ):
                raise ValueError("invalid CPU trial")
            comparison[route].append(t)
    return result


def checked(directory=None):
    def records(name):
        return read(directory, name, "capacity")

    known = {}
    refs = references(rows("chunk_inputs"))
    check_controls(records("controls"), known)
    live = check_live(records("live"), refs, known)
    batches = check_chunks(records(""), refs, known)
    return live, batches, check_cpu(records("cpu"), refs)


def first(t):
    return t["open_ns"] + t["seed_ns"]


def report(directory=None):
    live, batches, cpu = checked(directory)
    for (n, mode, weighted), case in live.items():
        baseline = [t["total_ns"] for t in case["eager"]]
        for layout, g in case.items():
            t = g[0]
            total = [x["total_ns"] for x in g]
            print(
                f"| {label((n, weighted))} | {mode} | {layout} | {t['device'] / 2**20:.2f} | {t['pinned'] / 2**20:.2f} | "
                f"{ms([t['open_ns'] for t in g])} | {ms([first(t) for t in g])} | {ms(series(g))} | {tail(g)} | {ms(total)} | "
                f"{savings(total, baseline) if layout != 'eager' else '—'} |"
            )
    for (n, mode, weighted), case in batches.items():
        for route, label_route in (("gpu", "GPU"), ("fixed", "Hybrid")):
            before, after = (case[route, layout] for layout in ("eager", "deferred"))

            def times(fn):
                x, y = ([fn(t) for t in a] for a in (before, after))
                return f"{ms(x)} | {ms(y)} | {savings(y, x)}"

            cold = times(first)
            chunk = times(lambda t: t["calls"][3]["ns"])
            later = times(lambda t: t["calls"][4]["ns"])
            total = times(lambda t: t["ns"])
            displaced = median(
                b["calls"][3]["ns"] - a["calls"][3]["ns"]
                for a, b in zip(before, after, strict=True)
            )
            print(
                f"| {label((n, weighted))} | {mode} | {label_route} | {cold} | {chunk} | {later} | {total} | {displaced / 1e6:+.2f} |"
            )

    for n, case in cpu.items():
        for route, trials in case.items():
            x = ms([first(t) for t in trials])
            y = ms([sum(t["calls"][3:5]) for t in trials])
            z = ms([t["ns"] for t in trials])
            print(f"| {label((n, True))} | {route} | {x} | {y} | {z} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    report(parser.parse_args().directory)
