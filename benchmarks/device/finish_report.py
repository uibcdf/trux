"""Replay CUDA completion trials, including geometry after failed rows."""

import argparse
import json
from itertools import product
from pathlib import Path

from .chunk_report import CNA, QN, references
from .collect_report import savings
from .fetch_report import checks, controls, matched
from .finish_bench import (
    BUILDS,
    PLANNERS,
    SCATTER_BUILDS,
    SPLIT_BUILDS,
    WIDTHS,
    groups,
    split_order,
)
from .finish_controls import SITES, cases
from .group_bench import schedule
from .live_report import ms, series, tail
from .resident_report import rows
from .round_report import failures
from .span_report import extra, programs
from .sustain_report import check_controls, check_trial, label

CASES = tuple(product((True, False), ("mixed", "double"), (CNA, QN)))


def read(directory, name, study="finish"):
    if directory is None:
        return rows(study + ("_" + name if name else ""))
    return [
        json.loads(s)
        for s in (directory / f"{name or 'timed'}.jsonl").read_text().splitlines()
    ]


def validate(directory, native, *, study="finish", builds=BUILDS):
    def load(name):
        return read(directory, name, study)

    known = {}
    candidate = builds[-1]
    checks(load("checks"), known, builds=builds, repeats=1)
    (control,) = load("controls")
    (smoke,) = load("smoke")
    controls(control, load("sessions"), smoke, known, builds=builds)
    (aborts,) = load("abnormal")
    (one,) = load("one")
    failures(aborts, one, native, known)
    hybrid = load("hybrid")
    check_controls(hybrid, native, builds=(candidate, "collect"))
    programs(hybrid[0], (candidate, "collect"), native, known)
    (drain,) = load("drain")
    variants = (candidate, "smoke")
    programs(drain, variants, native, known)
    if drain["sites"] != list(SITES) or drain["trials"] != list(
        cases(variants=variants)
    ):
        raise ValueError("changed survivor set")
    return known


def replay(records, refs, known, *, split=False, scatter=False, planner_passes=None):
    planner = planner_passes is not None
    if sum((split, scatter, planner)) > 1:
        raise ValueError("expected one comparison")
    builds = SPLIT_BUILDS if split else BUILDS
    if scatter:
        builds = SCATTER_BUILDS
    if planner:
        builds = ("batch", "planner")
    configs = tuple(product(("gpu", "fixed"), PLANNERS if planner else builds))
    result = {key: {k: [] for k in configs} for key in CASES}
    turns = [
        (reverse, key)
        for reverse, key in product((False, True), CASES)
        if not (split and reverse and key[1] == "double")
        and not (scatter and reverse and key[:2] != (True, "mixed"))
    ]
    if planner:
        turns = planner_passes
    mask = records[0]["cpu_mask"] if records else []
    if (
        len(mask) != 4
        or sorted(set(mask)) != mask
        or any(type(i) is not int or i < 0 for i in mask)
    ):
        raise ValueError("invalid CPU mask")
    for r, (reverse, key) in zip(records, turns, strict=True):
        weighted, mode, n = key
        ref, width = refs[n, weighted], WIDTHS[n]
        programs(r, (*builds, "collect"), ref["native"], known)
        if (
            any(r[k] != ref[k] for k in ("input", "n", "weighted", "input_digest"))
            or r["mode"] != mode
            or r["reverse"] != reverse
            or r["width"] != width
            or r["cpu_mask"] != mask
        ):
            raise ValueError("wrong workload or order")
        order = split_order(reverse) if split else schedule(configs, False, reverse)
        for t, config in zip(r["trials"], order, strict=True):
            route, variant = config
            build = "batch" if planner else variant
            if (
                t["build"] != build
                or (planner and t["planner"] != variant)
                or len(t["sm_mhz"]) != 2
                or any(type(h) is not int or h <= 0 for h in t["sm_mhz"])
            ):
                raise ValueError("invalid program order or clock")
            ordered = (scatter or planner) and build == "batch"
            if ("order_ns" in t) != ordered or (
                ordered and not 0 < t["order_ns"] < t["open_ns"]
            ):
                raise ValueError("invalid permutation cost")
            check_trial(
                t,
                route,
                ref,
                groups=groups(n),
                extra_bytes=width * extra(n, mode) + (2 * n if ordered else 0),
                width=width,
                mode=mode,
                compact=True,
                round_timing=True,
            )
            result[key][config].append(t)
    return result


def samples(trials):
    session, chunk, live = [], [], []
    for trial in trials:
        session.append(trial["ns"])
        calls = trial["calls"]
        batch = calls[3:5]
        chunk.append(
            sum(c["ns"] for c in batch) / sum(c["device"] + c["host"] for c in batch)
        )
        live.append(sum(c["ns"] for c in calls[:3] + calls[5:]) / 6)
    return session, chunk, live


def report(directory=None):
    refs = references(rows("chunk_inputs"))
    if directory is not None and references(read(directory, "refs")) != refs:
        raise ValueError("different independent mesh references")
    known = validate(directory, refs[QN, True]["native"])
    results = replay(read(directory, ""), refs, known)
    calls = matched(read(directory, "calls"), refs, known, builds=BUILDS)
    for (weighted, mode, n), data in results.items():
        for route, name in (("gpu", "GPU"), ("fixed", "Hybrid")):
            before, after = (data[route, build] for build in BUILDS)
            a, b = samples(before), samples(after)
            times = " | ".join(
                f"{ms(x)} | {ms(y)} | {savings(y, x)}"
                for x, y in zip(a[:2], b[:2], strict=True)
            )
            same = sum(
                x["sm_mhz"][0] == y["sm_mhz"][0]
                for x, y in zip(before, after, strict=True)
            )
            print(
                f"| {label((n, weighted))} | {mode} | {name} | {times} | {savings(b[2], a[2])} | {same}/8 |"
            )
    for (weighted, mode, n), data in results.items():
        before, after = (data["fixed", build] for build in BUILDS)
        a, b = samples(before)[1], samples(after)[1]
        late = []
        for group in (before, after):
            lag = [c["host_lag_ns"] for t in group for c in t["calls"][3:5]]
            late.append(f"{sum(x > 0 for x in lag)}/16 | {sum(lag) / 1e6:.2f}")
        print(
            f"| {label((n, weighted))} | {mode} | {savings(b[:4], a[:4])} | {savings(b[4:], a[4:])} | {late[0]} | {late[1]} |"
        )
    for (n, weighted, mode), trials in calls.items():
        x, y = (trials[k] for k in BUILDS)
        a, b = series(x), series(y)
        print(
            f"| {label((n, weighted))} | {mode} | {ms(a)} | {ms(b)} | {savings(b, a)} | {tail(x)} | {tail(y)} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read a fresh run in scratch")
    report(parser.parse_args().directory)
