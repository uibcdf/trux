"""Compare common and disjoint CPU masks at the same worker budget."""

import argparse
from pathlib import Path
from statistics import mean

from .adaptive_report import throughput
from .chunk_report import CNA, QN, references
from .collect_report import savings
from .live_report import ms
from .resident_report import rows
from .sustain_report import label
from .worker_report import controls, read_rotations, verify

CASES = (
    ("ct", CNA, 9, "two"),
    ("qo", QN, 4, "one"),
    ("ca", CNA, 9, "steady"),
    ("qa", QN, 4, "steady"),
)


def replay(records, checks):
    refs = references(rows("chunk_inputs"))
    known = {}
    if any(c["route"] != "placement" for c in checks):
        raise ValueError("wrong placement control")
    controls(checks, refs[QN, True]["native"], known)
    results = {}
    mask = records[0]["cpu_mask"] if records else []
    if len(records) != 2 * len(CASES):
        raise ValueError("missing or duplicated placement rotation")
    if (
        len(mask) != 4
        or sorted(set(mask)) != mask
        or any(type(v) is not int or v < 0 for v in mask)
    ):
        raise ValueError("invalid CPU set")
    for i, (_, n, width, policy) in enumerate(CASES):
        pair = records[2 * i : 2 * i + 2]
        split = "separate_" + policy
        if any(r["pattern"] != "constant" or r["cpu_mask"] != mask for r in pair):
            raise ValueError("inconsistent schedule or CPU set")
        batch = verify(
            pair,
            refs,
            known,
            [(n, True, "mixed", width, (False, True))],
            policies=(policy, split),
            pattern="constant",
        )[n, True, "mixed"]
        for route, trials in batch.items():
            for t in trials:
                for c in t["calls"]:
                    placement = (c.get("service_cpu"), c.get("worker_cpus"))
                    expected = (mask[0], mask[1:]) if route == split else (None, None)
                    if placement != expected:
                        raise ValueError("invalid service or worker placement")
        results[label((n, True)), policy] = batch[policy], batch[split]
    return results


def report(directory=None):
    if directory is None:
        data = rows("placement"), rows("placement_controls")
    else:
        data = read_rotations(directory, CASES, control_file="pc.jsonl")
    results = replay(*data)
    for (name, policy), (base, placed) in results.items():
        a, b = ([t["ns"] for t in trials] for trials in (base, placed))
        print(f"| {name} | {policy} | {ms(a)} | {ms(b)} | {savings(b, a)} |")
    for (name, policy), groups in results.items():
        for mask, trials in zip(("Common", "Separate"), groups, strict=True):
            fps, p95 = throughput(trials)
            calls = [c for t in trials for c in t["calls"]]
            count = sum(c["host"] for c in calls)
            late = sum(c["host_lag_ns"] > 0 for c in calls)
            lag = mean(c["host_lag_ns"] for c in calls) / 1e6
            join = mean(c["join_ns"] for c in calls) / 1e6
            print(
                f"| {name} | {policy} | {mask} | {count} | {late}/{len(calls)} | {lag:.3f} | {join:.3f} | {fps:.1f} | {p95:.2f} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read a fresh run in scratch")
    report(parser.parse_args().directory)
