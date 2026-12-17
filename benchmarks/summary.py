"""Print the benchmark README tables from tracked records using only Python."""

import argparse
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def records(name):
    path = ROOT / "devguide" / "evidence" / (name + ".jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(row, other, rounds):
    samples = row["elapsed_ns"]
    left, right = samples["trux"], samples[other]
    if len(left) != rounds or len(right) != rounds or min(left + right) <= 0:
        raise ValueError("invalid paired samples")
    a, b = median(left), median(right)
    if row["median_ms"] != {"trux": a / 1e6, other: b / 1e6}:
        raise ValueError("stored median disagrees with samples")
    return b / a, sum(x < y for x, y in zip(left, right, strict=True))


def competitors():
    header = [
        "| Comparison | Requested output | Median ratio | Range | Faster T-Rux calls |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    fields = (
        "case",
        "sites",
        "profile",
        "inputs",
        "canonical",
        "cells",
        "hidden",
        "native",
    )
    reference = records("cgal")
    for name, label in (("cgal", "CGAL"), ("geogram", "Geogram")):
        rows = records(name)
        if len({r["inputs"] for r in rows}) != 28:
            raise ValueError("incomplete input set")
        for row, control in zip(rows, reference, strict=True):
            if any(row[k] != control[k] for k in fields):
                raise ValueError("different paired inputs, geometry or T-Rux build")
        for profile in ("minimal", "regular"):
            subset = [paired(r, name, 6) for r in rows if r["profile"] == profile]
            if len(subset) != 14:
                raise ValueError("incomplete profile")
            ratios, wins = zip(*subset, strict=True)
            header.append(
                f"| {label} {rows[0][name]} | `{profile}` | **{median(ratios):.2f}×** "
                f"| {min(ratios):.2f}–{max(ratios):.2f}× | {sum(wins)}/84 |"
            )
    return "\n".join(header)


def qhull():
    lines = [
        "| Input | Output | SciPy/Qhull (ms) | T-Rux (ms) | Ratio |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in records("topology_0_1_0"):
        name = {7232: "5CNA", 36193: "8GLV QN"}[r["sites"]]
        kind = "Cells and neighbors" if r["raw"] else "Full topology"
        ratio, _ = paired(r, "qhull", 4)
        times = r["median_ms"]
        lines.append(
            f"| {name} | {kind} | {times['qhull']:,.2f} | {times['trux']:,.2f} | {ratio:.2f}× |"
        )
    return "\n".join(lines)


def trajectories():
    lines = [
        "| Sites | GPU group | CPU (4) | GPU | GPU + 1 | GPU + 2 | GPU + 3 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records("resident_hybrid"):
        if not r["weighted"]:
            continue
        values = []
        for route in ("cpu4", "gpu", "hybrid1", "hybrid2", "hybrid3"):
            runs = [t for t in r["trials"] if t["route"] == route]
            if len(runs) != 3 or any(t["geometry"] != r["geometry"] for t in runs):
                raise ValueError("incomplete or mismatched trajectory")
            values.append(
                f"{median(t['ns'] for t in runs) / 1e6 / (r['length'] - 1):.3f}"
            )
        lines.append(f"| {r['n']:,} | {r['batch']} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on a stale table")
    args = parser.parse_args()
    tables = (competitors(), qhull(), trajectories())
    if args.check:
        readme = Path(__file__).with_name("README.md").read_text()
        for table in tables:
            if readme.count(table) != 1:
                raise SystemExit("Stale or missing table\n" + table)
    else:
        print("\n\n".join(tables))


if __name__ == "__main__":
    main()
