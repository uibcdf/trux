"""Replay CPU round choices and compare collection after CUDA service."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .adaptive_report import throughput
from .chunk_report import CNA, QN
from .collect_report import savings
from .live_report import ms
from .resident_report import rows
from .rounds import ROUND_SESSIONS
from .steady import SteadyBalance
from .worker_report import read_rotations, replay_rotations

CASES = (
    ("ck", CNA, 9, "constant"),
    ("qk", QN, 4, "constant"),
    ("cl", CNA, 9, "limits"),
    ("ql", QN, 4, "limits"),
)


def replay(data, checks):
    return replay_rotations(data, checks, CASES, tuple(ROUND_SESSIONS), "margin")


def cuts(trial):
    """Reapply the old decision to the new policy's measured history."""
    models = {}
    trimmed = 0
    for c in trial["calls"]:
        budget = c["budget"]
        if budget not in models:
            models[budget] = SteadyBalance(trial["width"], budget)
        model = models[budget]
        trimmed += model.choose(c["host"] + c["device"]) > c["host"]
        model.observe(c)
    return trimmed


def fixed_pairs(batch):
    """Group matched calls by CPU budget and which split fills the last group."""
    groups = defaultdict(list)
    for a, b in zip(batch["one"], batch["two"], strict=True):
        width = a["width"]
        for one, two in zip(a["calls"], b["calls"], strict=True):
            budget = one["budget"]
            if (
                two["budget"] != budget
                or one["host"] != budget
                or two["host"] != 2 * budget
                or one["device"] - two["device"] != budget
                or b["width"] != width
            ):
                raise ValueError("unmatched round controls")
            full = "Neither"
            if one["device"] % width == 0:
                full = "One"
            elif two["device"] % width == 0:
                full = "Two"
            groups[budget, full].append((one, two))
    for key, pairs in sorted(groups.items()):
        yield key, zip(*pairs, strict=True)


def report(directory=None):
    if directory is None:
        data = rows("rounds"), rows("rounds_controls")
    else:
        data = read_rotations(directory, CASES)
    results = replay(*data)
    for (name, pattern), batch in results.items():
        old, one, two, new = (
            [t["ns"] for t in batch[route]]
            for route in ("steady", "one", "two", "margin")
        )
        trimmed = sum(cuts(t) for t in batch["margin"])
        print(
            f"| {name} | {pattern} | {ms(old)} | {ms(one)} | {ms(two)} | {ms(new)} | {trimmed} | {savings(new, old)} | {savings(new, one)} | {savings(new, two)} |"
        )
    for (name, pattern), batch in results.items():
        for route, group in batch.items():
            fps, p95 = throughput(group)
            calls = [c for t in group for c in t["calls"]]
            late = sum(c["host_lag_ns"] > 0 for c in calls)
            lag = mean(c["host_lag_ns"] for c in calls) / 1e6
            join = mean(c["join_ns"] for c in calls) / 1e6
            frames = sum(c["host"] for c in calls)
            print(
                f"| {name} | {pattern} | {route} | {frames} | {late}/{len(calls)} | {lag:.3f} | {join:.3f} | {fps:.1f} | {p95:.2f} |"
            )
    for (name, pattern), batch in results.items():
        for (workers, full), (one, two) in fixed_pairs(batch):
            values = []
            for group in (one, two):
                device = ms([c["device_ns"] for c in group])
                join = mean(c["join_ns"] for c in group) / 1e6
                values.append(f"{device} | {join:.2f}")
            a, b = ([c["ns"] for c in group] for group in (one, two))
            print(
                f"| {name} | {pattern} | {workers} | {full} | {values[0]} | {values[1]} | {ms(a)} | {ms(b)} | {savings(b, a)} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read new runs from scratch")
    report(parser.parse_args().directory)
