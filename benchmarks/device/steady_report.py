"""Check fixed-size streams and reproduce comparisons by CPU budget."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median

from .chunk_report import CNA, QN, references
from .collect_report import savings
from .group_bench import STEADY_POLICIES
from .live_report import ms
from .resident_report import rows
from .sustain_report import label
from .worker_report import controls, verify

CASES = ((CNA, 9, "repeat"), (QN, 4, "repeat"), (CNA, 9, "budget"), (QN, 4, "budget"))
RUNS = ("cna", "qn", "cb", "qb")
PHASES = ("Session", "1–4", "5–8", "9–12")


def replay(data, checks):
    refs = references(rows("chunk_inputs"))
    known = {}
    if any(c["route"] != "steady" for c in checks):
        raise ValueError("wrong scheduler control")
    controls(checks, refs[QN, True]["native"], known)
    if len(data) != 2 * len(CASES):
        raise ValueError("missing or duplicated rotation")
    results = {}
    for i, (n, width, pattern) in enumerate(CASES):
        pair = data[2 * i : 2 * i + 2]
        if any(r["pattern"] != pattern for r in pair):
            raise ValueError("different chunk pattern")
        cases = [(n, True, "mixed", width, (False, True))]
        checked = verify(
            pair, refs, known, cases, policies=STEADY_POLICIES, pattern=pattern
        )
        results[label((n, True)), pattern] = checked[n, True, "mixed"]
    return results


def intervals(trial):
    calls = trial["calls"]
    if len(calls) != 12:
        raise ValueError("expected twelve chunks")
    return [trial["ns"]] + [
        sum(c["ns"] for c in calls[i : i + 4]) for i in range(0, 12, 4)
    ]


def metrics(trials):
    first = trials[0]["calls"]
    frames = sum(c["device"] + c["host"] for c in first)
    fps = median(1e9 * frames / t["ns"] for t in trials)
    calls = [c for t in trials for c in t["calls"]]
    latencies = sorted(c["ns"] for c in calls)
    tail = latencies[ceil(0.95 * len(calls)) - 1] / 1e6
    cpu = [
        sum(c["host"] for t in trials for c in t["calls"][i : i + 4])
        for i in range(0, 12, 4)
    ]
    idle = sum(not any(c["host"] for c in t["calls"][8:]) for t in trials)
    return fps, tail, cpu, idle


def transition(trials, index):
    calls = [t["calls"][index] for t in trials]
    counts = "/".join(map(str, sorted({c["host"] for c in calls})))
    cost = median(c["change_ns"] for c in calls) / 1000
    latency = ms([c["ns"] for c in calls])
    return f"{counts} | {cost:.1f} | {latency}"


def read_run(directory):
    """Validate new rotations in scratch without changing archived evidence."""
    data = []
    for name in RUNS:
        for suffix in ("", "-r"):
            path = directory / f"{name}{suffix}.jsonl"
            data.append(json.loads(path.read_text()))
    checks = (directory / "controls.jsonl").read_text().splitlines()
    return replay(data, list(map(json.loads, checks)))


def report(directory=None):
    if directory is None:
        results = replay(rows("steady"), rows("steady_controls"))
    else:
        results = read_run(directory)
    for (name, pattern), batch in results.items():
        times = [
            list(zip(*(intervals(t) for t in group), strict=True))
            for group in batch.values()
        ]
        for phase, (gpu, rate, steady) in zip(
            PHASES, zip(*times, strict=True), strict=True
        ):
            print(
                f"| {name} | {pattern} | {phase} | {ms(gpu)} | {ms(rate)} | {ms(steady)} | {savings(steady, gpu)} | {savings(steady, rate)} |"
            )
    for (name, pattern), batch in results.items():
        for route, group in batch.items():
            fps, tail, cpu, idle = metrics(group)
            totals = " / ".join(map(str, cpu))
            print(
                f"| {name} | {pattern} | {route} | {fps:.1f} | {tail:.2f} | {totals} | {idle} |"
            )

    for (name, pattern), batch in results.items():
        if pattern == "budget":
            for route in ("rate", "steady"):
                group = batch[route]
                print(
                    f"| {name} | {route} | {transition(group, 4)} | {transition(group, 8)} |"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read new runs from scratch")
    report(parser.parse_args().directory)
