"""Replay MD session comparisons with no trajectory reader or GPU."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

from .block_report import workspace
from .collect_report import savings
from .finish_report import read
from .live_report import ms
from .real_ordering import HINTS, POLICIES
from .real_stream import COMBINED, LIVE, WIDTH, groups
from .resident import MODES
from .trajectory_inputs import SOURCES
from .waves import check_schedule
from .whole import orders

NAMES = {"villin": "Villin", "rhodopsin": "Rhodopsin"}


def reference_sets(data):
    result = {}
    for r, key in zip(data, product(SOURCES, (True, False), MODES), strict=True):
        name = key[0]
        if (
            (r["name"], r["weighted"], r["mode"]) != key
            or r["n"] != {"villin": 299, "rhodopsin": 2720}[name]
            or r["count"] != {"villin": 20, "rhodopsin": 51}[name]
            or len(r["frames"]) != r["count"]
            or len(r["time_ps"]) != r["count"]
            or r["errors"]
            or r["disputes"]
            or len(bytes.fromhex(r["input_digest"])) != 32
            or any(len(bytes.fromhex(h)) != 32 for h in r["frames"])
            or any(b <= a for a, b in zip(r["time_ps"], r["time_ps"][1:]))
            or set(r["files"]) != {f for f in SOURCES[name] if f is not None}
            or any(len(bytes.fromhex(h)) != 32 for h in r["files"].values())
        ):
            raise ValueError("invalid independent trajectory reference")
        result[key] = r
    return result


def match(r, ref, known, names):
    if any(r[k] != ref[k] for k in ("name", "n", "input_digest", "native")) or set(
        r["programs"]
    ) != set(names):
        raise ValueError("wrong reference or programs")
    for key, digest in r["programs"].items():
        if len(bytes.fromhex(digest)) != 32 or known.setdefault(key, digest) != digest:
            raise ValueError("changed binary")


def check_gpu_trial(t, ref, study, route, layout, *, reuse=True):
    width = 1 if study == "live" and layout == "direct" else WIDTH
    n, mode = ref["n"], ref["mode"]
    parts = [t[k] for k in ("open_ns", "seed_ns", "service_ns", "close_ns")]
    if (
        (t["route"], t["layout"]) != (route, layout)
        or min(parts) <= 0
        or sum(parts) != t["total_ns"]
    ):
        raise ValueError("invalid duration or rotation")
    if not 0 < t["order_ns"] < t["open_ns"]:
        raise ValueError("missing plan time")
    frame_groups = (
        [[i] for i in range(1, ref["count"])]
        if study == "live"
        else groups(ref["count"])
    )
    if len(t["seed_status"]) != 1 or t["seed_status"][0] & ~23:
        raise ValueError("invalid seed status")
    base = workspace(n, mode, "b5", width, 0, reuse) + 2 * n
    payload = (192 if study == "live" else 96) * n * width
    full = [base + 2 * payload, 2 * (payload + 20 * width + 4)]
    enabled = layout == "eager"
    prime = t["seed_status"][0] != 0
    footprint = [full if enabled else [base, 0]]
    total = 0
    for c, g in zip(t["calls"], frame_groups, strict=True):
        host = 3 if route == "fixed" and len(g) > 1 else 0
        status = c["status"]
        if (
            c["host"] != host
            or len(status) != len(g) - host
            or c["ns"] <= 0
            or any(s & ~23 for s in status)
        ):
            raise ValueError("changed frame allocation or recovery")
        for head in status[::width]:
            if prime or (not enabled and len(status) == 1):
                prime = prime and head != 0
            elif layout == "deferred":
                enabled = True
        footprint.append(full if enabled else [base, 0])
        total += c["ns"]
    if t["allocation"] != footprint or total > t["service_ns"]:
        raise ValueError("incorrect allocation lifecycle")


def check_gpu(data, refs, known, study):
    result = {}
    expected = list(
        orders(tuple(("live", n) for n in LIVE) if study == "live" else COMBINED)
    )
    turns = [*expected, *[g[::-1] for g in expected]] if study == "live" else expected
    names = ("rotate" if study == "live" else "batch", "collect", "planner")
    for r, key in zip(data, refs, strict=True):
        ref = refs[key]
        match(r, ref, known, names)
        if (
            (r["name"], r["weighted"], r["modes"]) != key
            or r["study"] != study
            or r["frames"] != ref["frames"]
            or r["count"] != ref["count"]
            or len(r["cpu_mask"]) != 4
            or sorted(set(r["cpu_mask"])) != r["cpu_mask"]
        ):
            raise ValueError("incorrect measured trajectory")
        results = result[key] = {}
        counters = {}
        for t, (route, layout) in zip(
            r["trials"], (cfg for g in turns for cfg in g), strict=True
        ):
            check_gpu_trial(t, ref, study, route, layout)
            status = [t["seed_status"], *[c["status"] for c in t["calls"]]]
            if counters.setdefault(route, status) != status:
                raise ValueError("layout changed recovery")
            results.setdefault((route, layout), []).append(t)
    return result


def check_cpu(data, refs, known):
    result = {}
    for r, (name, weighted) in zip(data, product(SOURCES, (True, False)), strict=True):
        ref = refs[name, weighted, "mixed"]
        match(r, ref, known, ())
        if (
            r["modes"] != "mixed"
            or r["study"] != "cpu"
            or r["weighted"] != weighted
            or r["frames"] != ref["frames"]
            or r["count"] != ref["count"]
            or len(r["cpu_mask"]) != 4
            or sorted(set(r["cpu_mask"])) != r["cpu_mask"]
        ):
            raise ValueError("incorrect CPU reference")
        cases = result[name, weighted] = {}
        for t, route in zip(r["trials"], ("one", "cpu4", "cpu4", "one"), strict=True):
            times = [t[k] for k in ("open_ns", "seed_ns", "close_ns")] + t["calls"]
            if (
                t["route"] != route
                or min(times) <= 0
                or sum(times) > t["ns"]
                or len(t["calls"]) != 5
            ):
                raise ValueError("invalid CPU session")
            cases.setdefault(route, []).append(t)
    return result


def check_orders(data, refs, known, policies=POLICIES):
    result = {}
    for r, name in zip(data, SOURCES, strict=True):
        ref = refs[name, True, "mixed"]
        match(r, ref, known, ("rotate", "planner", "collect"))
        out = result[name] = {}
        for t, policy in zip(
            r["trials"], (*policies, *policies[::-1]) * 2, strict=True
        ):
            if t["policy"] != policy:
                raise ValueError("incorrect shuffle order")
            check_gpu_trial(t, ref, "live", "live", "direct", reuse=policy != "fresh")
            out.setdefault(policy, []).append(t)
    return result


def check_audit(data, refs, known):
    for r, name in zip(data, SOURCES, strict=True):
        ref = refs[name, True, "mixed"]
        match(r, ref, known, ("audit_trajectory", "planner"))
        for t, (i, policy) in zip(
            r["trials"],
            product((0, ref["count"] - 1), ("file", *POLICIES)),
            strict=True,
        ):
            counts = t["schedule"]
            check_schedule("b64", counts, r["n"])
            if (
                (t["frame"], t["policy"]) != (i, policy)
                or t["status"]
                or not 0 < t["finite"] <= 12 * r["n"]
                or not 0 <= t["scans"] <= counts["proposals"] + 28
                or not 0 <= t["slots"] <= 12 * r["n"] * t["scans"]
                or t["retries"] < 0
                or counts["pairs"] != counts["excluded"]
            ):
                raise ValueError("invalid audited work")


def checked(directory=None):
    def records(name):
        return read(directory, name, "real")

    known = {}
    refs = reference_sets(records("refs"))
    live = check_gpu(records("live"), refs, known, "live")
    combined = check_gpu(records(""), refs, known, "combined")
    cpu = check_cpu(records("cpu"), refs, known)
    policies = check_orders(records("order"), refs, known)
    hints = check_orders(records("hints"), refs, known, HINTS)
    audit = records("audit")
    check_audit(audit, refs, known)
    return live, combined, cpu, policies, hints, audit


def first(t):
    return t["open_ns"] + t["seed_ns"]


def elapsed(t):
    return t["total_ns"]


def update(t):
    return median(c["ns"] for c in t["calls"])


def recoveries(t):
    statuses = [t["seed_status"], *[c["status"] for c in t["calls"]]]
    return sum(s != 0 for group in statuses for s in group)


def comparison(groups, fn):
    x, y = ([fn(t) for t in ts] for ts in groups)
    return f"{ms(x)} | {ms(y)} | {savings(y, x)}"


def label(key):
    name, weighted = key
    return NAMES[name] + (" weighted" if weighted else " ordinary")


def report(directory=None):
    live, combined, cpu, policies, hints, audit = checked(directory)
    for (name, weighted, mode), case in live.items():
        before, after = (case["live", k] for k in LIVE)
        n = len(after[0]["calls"]) + 1
        t = after[0]
        print(
            f"| {label((name, weighted))} | {mode} | {comparison((before, after), first)} | "
            f"{comparison((before, after), elapsed)} | {ms([update(t) for t in after])} | "
            f"{recoveries(t)}/{n} | {t['allocation'][0][0] / 2**20:.2f} |"
        )
    for (name, weighted, mode), case in combined.items():
        for route, title in (("gpu", "GPU"), ("fixed", "Hybrid")):
            pair = [case[route, k] for k in ("eager", "deferred")]

            def first_chunk(t):
                return t["calls"][2]["ns"]

            def late_chunk(t):
                return t["calls"][3]["ns"]

            print(
                f"| {label((name, weighted))} | {mode} | {title} | {comparison(pair, first)} | "
                f"{comparison(pair, first_chunk)} | {comparison(pair, late_chunk)} | {comparison(pair, elapsed)} | "
                f"{recoveries(pair[1][0])} | {pair[1][0]['allocation'][-1][1] / 2**20:.2f} |"
            )
    for key, g in cpu.items():
        runs = combined[*key, "mixed"]
        fixed_data = [
            runs[route, policy]
            for route in ("gpu", "fixed")
            for policy in ("eager", "deferred")
        ]
        groups_ms = [ms([t["ns"] for t in g[k]]) for k in ("one", "cpu4")]
        print(
            f"| {label(key)} | "
            + " | ".join(groups_ms + [ms([elapsed(t) for t in a]) for a in fixed_data])
            + " |"
        )
    for name, g in policies.items():
        pair = [g[k] for k in POLICIES]
        print(
            f"| {label((name, True))} | {comparison(pair, update)} | {comparison(pair, elapsed)} |"
        )
    for name, g in hints.items():
        pair = [g[k] for k in HINTS]
        print(
            f"| {label((name, True))} | {comparison(pair, update)} | {comparison(pair, elapsed)} |"
        )
    for r in audit:
        for t in r["trials"]:
            c = t["schedule"]
            print(
                f"| {label((r['name'], True))} | {t['frame']} | {t['policy']} | {c['rounds']} | "
                f"{c['proposals'] - c['accepted']} | {t['scans']} | {t['slots']} | {t['retries']} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    report(parser.parse_args().directory)
