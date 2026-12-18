"""Replay complete sessions and inspect CPU service during worker startup."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .adaptive import capacity
from .adaptive_report import CASES, metrics, throughput
from .chunk_report import CNA, QN, references
from .collect_report import savings
from .group_bench import OVERLAP_POLICIES
from .live_report import ms
from .resident_report import rows
from .sustain_report import label
from .worker_report import controls, verify


def replay(data, checks):
    refs = references(rows("chunk_inputs"))
    known = {}
    if any(c["route"] != "overlap" for c in checks):
        raise ValueError("wrong scheduler control")
    controls(checks, refs[QN, True]["native"], known, adaptive=True)
    results = {}
    if len(data) != 2 * len(CASES):
        raise ValueError("missing or duplicated rotation")
    for i, (_, n, width, pattern) in enumerate(CASES):
        pair = data[2 * i : 2 * i + 2]
        if any(r["pattern"] != pattern for r in pair):
            raise ValueError("different capacity schedule")
        checked = verify(
            pair,
            refs,
            known,
            [(n, True, "mixed", width, (False, True))],
            policies=OVERLAP_POLICIES,
            pattern=pattern,
        )
        results[label((n, True)), pattern] = checked[n, True, "mixed"]
    return results


def read_run(directory):
    refs = references(rows("chunk_inputs"))
    for name, n in (("cna", CNA), ("qn", QN)):
        recorded = json.loads((directory / f"ref-{name}.jsonl").read_text())
        if recorded != refs[n, True]:
            raise ValueError("changed weighted reference")
    rotations = [
        json.loads((directory / f"{name}{suffix}.jsonl").read_text())
        for name, *_ in CASES
        for suffix in ("", "-r")
    ]
    checks = (directory / "controls.jsonl").read_text().splitlines()
    return replay(rotations, list(map(json.loads, checks)))


def phases(trial):
    calls = trial["calls"]
    return trial["ns"], calls[0]["ns"], calls[-2]["ns"]


def matches(calls):
    return (
        f"{sum(c['capacity'] == c['budget'] for c in calls)}/{len(calls)}"
        if calls
        else "—"
    )


def diagnostics(group):
    calls = [c for t in group for c in t["calls"]]
    for i in (0, -2, -1):
        yield matches([t["calls"][i] for t in group])
    for level in (3, 1, 2):
        yield matches([c for c in calls if c["budget"] == level])


def changes(group):
    """Replay the original rounding rule on the same synchronized scans."""
    calls = [c for t in group for c in t["calls"]]
    raised = [
        c
        for c in calls
        if c["capacity"]
        > capacity(len(c["scan_windows"]), c["scan_cpu_ns"], c["scan_span_ns"])
    ]
    return (
        len(raised),
        sum(c["capacity"] > c["budget"] for c in raised),
        sum(c["scan_timeout"] for c in calls),
    )


def components(trial):
    """Partition wall time without counting overlapping CPU work twice."""
    calls = trial["calls"]
    scan = sum(c["scan_ns"] for c in calls)
    device = sum(c["device_ns"] for c in calls)
    chunks = sum(c["ns"] for c in calls)
    return scan, device, chunks - scan - device, trial["ns"] - chunks, trial["ns"]


def savings_ms(batch):
    """Use arithmetic means here so the four time differences add up."""

    def averages(group):
        return [mean(times) for times in zip(*map(components, group), strict=True)]

    old = averages(batch["adaptive"])
    new = averages(batch["overlap"])
    return [(x - y) / 1e6 for x, y in zip(old, new, strict=True)]


def report(directory=None):
    if directory is None:
        results = replay(rows("overlap"), rows("overlap_controls"))
    else:
        results = read_run(directory)
    for (name, pattern), batch in results.items():
        costs = [
            list(zip(*(phases(t) for t in batch[route]), strict=True))
            for route in OVERLAP_POLICIES
        ]
        for stage, (old, steady, new) in zip(
            ("Session", "Startup", "Restored"), zip(*costs, strict=True), strict=True
        ):
            print(
                f"| {name} | {pattern} | {stage} | {ms(old)} | {ms(steady)} | {ms(new)} | {savings(new, old)} | {savings(new, steady)} |"
            )
    for (name, pattern), batch in results.items():
        for route in ("adaptive", "overlap"):
            counts = " | ".join(diagnostics(batch[route]))
            print(f"| {name} | {pattern} | {route} | {counts} |")
    for (name, pattern), batch in results.items():
        for route in ("adaptive", "overlap"):
            group = batch[route]
            exact, under, over, latency, share = metrics(group)
            raised, errors, timeouts = (
                changes(group) if route == "overlap" else ("—",) * 3
            )
            print(
                f"| {name} | {pattern} | {route} | {exact} | {under} | {over} | {latency:.2f} | {share:.2f}% | {raised} | {errors} | {timeouts} |"
            )
    for (name, pattern), batch in results.items():
        for route, group in batch.items():
            fps, p95 = throughput(group)
            print(f"| {name} | {pattern} | {route} | {fps:.1f} | {p95:.2f} |")

    for (name, pattern), batch in results.items():
        delta = " | ".join(f"{x:+.2f}" for x in savings_ms(batch))
        counts = [
            sum(c["host"] for t in batch[route] for c in t["calls"])
            for route in ("adaptive", "overlap")
        ]
        print(f"| {name} | {pattern} | {counts[0]} | {counts[1]} | {delta} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read new runs from scratch")
    report(parser.parse_args().directory)
