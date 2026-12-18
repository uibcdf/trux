"""Replay automatic CPU capacity measurements against independent limits."""

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from .chunk_report import CNA, QN, references
from .collect_report import savings
from .group_bench import ADAPTIVE_POLICIES
from .live_report import ms
from .resident_report import rows
from .sustain_report import label
from .worker_report import controls, verify

CASES = (
    ("cp", CNA, 9, "pool"),
    ("qp", QN, 4, "pool"),
    ("cs", CNA, 9, "share"),
    ("qs", QN, 4, "share"),
)


def replay(data, checks):
    refs = references(rows("chunk_inputs"))
    known = {}
    if any(c["route"] != "adaptive" for c in checks):
        raise ValueError("wrong scheduler control")
    controls(checks, refs[QN, True]["native"], known, adaptive=True)
    if len(data) != 2 * len(CASES):
        raise ValueError("missing or duplicated rotation")
    results = {}
    for i, (_, n, width, pattern) in enumerate(CASES):
        pair = data[2 * i : 2 * i + 2]
        if any(r["pattern"] != pattern for r in pair):
            raise ValueError("different capacity schedule")
        checked = verify(
            pair,
            refs,
            known,
            [(n, True, "mixed", width, (False, True))],
            policies=ADAPTIVE_POLICIES,
            pattern=pattern,
        )
        results[label((n, True)), pattern] = checked[n, True, "mixed"]
    return results


def read_run(directory):
    data = []
    for name, *_ in CASES:
        for suffix in ("", "-r"):
            path = directory / f"{name}{suffix}.jsonl"
            data.append(json.loads(path.read_text()))
    checks = (directory / "controls.jsonl").read_text().splitlines()
    return replay(data, list(map(json.loads, checks)))


def metrics(group):
    calls = [c for t in group for c in t["calls"]]
    estimates = Counter((c["budget"], c["capacity"]) for c in calls)
    exact = sum(v for (budget, k), v in estimates.items() if k == budget)
    over = sum(v for (budget, k), v in estimates.items() if k > budget)
    timing = [c["scan_ns"] for c in calls]
    share = 100 * sum(timing) / sum(t["ns"] for t in group)
    return exact, len(calls) - exact - over, over, median(timing) / 1e6, share


def phases(trial):
    calls = trial["calls"]
    first = next(i for i, c in enumerate(calls) if c["budget"] == 1)
    return trial["ns"], calls[first]["ns"], sum(c["ns"] for c in calls[-2:])


def diagnostic(results):
    """Compare rounding rules on reverse runs only, keeping timings fixed."""
    groups = {"One": [], "Two": [], "Three, first": [], "Three, later": []}
    for batch in results.values():
        runs = batch["adaptive"]
        # Replay requires four forward trials followed by four reversed.
        for trial in runs[4:]:
            for i, c in enumerate(trial["calls"]):
                kind = {1: "One", 2: "Two", 3: "Three, later" if i else "Three, first"}
                groups[kind[c["budget"]]].append(c)
    for kind, calls in groups.items():
        exact = sum(c["capacity"] == c["budget"] for c in calls)
        rounded = [
            max(
                1,
                min(3, (c["scan_cpu_ns"] + c["scan_span_ns"] - 1) // c["scan_span_ns"]),
            )
            for c in calls
        ]
        direct = sum(k == c["budget"] for k, c in zip(rounded, calls, strict=True))
        over = sum(k > c["budget"] for k, c in zip(rounded, calls, strict=True))
        yield kind, len(calls), exact, direct, over


def throughput(group):
    frames = sum(c["host"] + c["device"] for c in group[0]["calls"])
    fps = median(1e9 * frames / t["ns"] for t in group)
    values = sorted(c["ns"] for t in group for c in t["calls"])
    return fps, values[ceil(0.95 * len(values)) - 1] / 1e6


def report(directory=None):
    if directory is None:
        results = replay(rows("adaptive"), rows("adaptive_controls"))
    else:
        results = read_run(directory)
    for (name, pattern), batch in results.items():
        costs = [
            list(zip(*(phases(t) for t in group), strict=True))
            for group in batch.values()
        ]
        headings = ("Session", "First restricted", "Last two")
        for stage, (gpu, rate, steady, auto) in zip(
            headings, zip(*costs, strict=True), strict=True
        ):
            print(
                f"| {name} | {pattern} | {stage} | {ms(gpu)} | {ms(rate)} | {ms(steady)} | {ms(auto)} | {savings(auto, gpu)} | {savings(auto, rate)} | {savings(auto, steady)} |"
            )
    for (name, pattern), batch in results.items():
        exact, under, over, latency, share = metrics(batch["adaptive"])
        print(
            f"| {name} | {pattern} | {exact} | {under} | {over} | {latency:.2f} | {share:.2f}% |"
        )
    for (name, pattern), batch in results.items():
        for route, group in batch.items():
            fps, p95 = throughput(group)
            print(f"| {name} | {pattern} | {route} | {fps:.1f} | {p95:.2f} |")

    for kind, count, exact, direct, over in diagnostic(results):
        print(f"| {kind} | {count} | {exact} | {direct} | {over} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read new runs from scratch")
    report(parser.parse_args().directory)
