"""Verify and summarize paired CPU construction and CUDA power measurements."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

CONTROLS = Path(__file__).resolve().parents[1] / "devguide/evidence/controls.jsonl"


def samples(row):
    if row["output"]["prior"] != row["output"]["current"]:
        raise ValueError("different mesh output")
    if row["native"]["prior"] == row["native"]["current"]:
        raise ValueError("same native binary")
    keys = ("elapsed_ns", "release_ns", "cpu_ns")
    values = [row[key][version] for version in ("prior", "current") for key in keys]
    if len(set(map(len, values))) != 1 or not values[0]:
        raise ValueError("missing samples")
    for a, b, c, x, y, z in zip(*values, strict=True):
        yield (a + b, x + y, c, z)


def summary(pairs):
    a, b, c, d = zip(*pairs, strict=True)
    result = [f"{median(s) / 1e6:.2f}" for s in (a, b, c, d)]
    for prior, current in ((a, b), (c, d)):
        result.append(
            f"{median(100 * (1 - y / x) for x, y in zip(prior, current, strict=True)):.2f}%"
        )
    result.append(f"{sum(y < x for x, y in zip(a, b, strict=True))}/{len(a)}")
    return " | ".join(result)


def report(paths):
    cases = {
        (row["sites"], row["mode"], row["canonical"]): row["case"]
        for source in (CONTROLS, CONTROLS.with_name("walk_controls.jsonl"))
        for row in map(json.loads, source.read_text().splitlines())
        if "case" in row
    }
    by_config = defaultdict(list)
    by_mode = defaultdict(list)
    runs = set()
    engines = set()
    stable = {}
    for path in paths:
        for row in map(json.loads, path.read_text().splitlines()):
            request = (
                row["input_angstrom"],
                row["profile"],
                row["execution"],
                row["threads"],
            )
            config = (*request, tuple(row["cpus"]))
            if config in runs:
                raise ValueError("duplicate series")
            runs.add(config)
            engines.add((row["native"]["prior"], row["native"]["current"]))
            if (
                stable.setdefault(request, row["output"]["current"])
                != row["output"]["current"]
            ):
                raise ValueError("unstable result between series")
            mode = "weighted" if row["profile"] == "regular" else "plain"
            name = cases[row["sites"], mode, row["canonical"]]
            key = (name, *request[1:])
            pairs = list(samples(row))
            by_config[key].extend(pairs)
            by_mode[key[1:]].extend(pairs)
    if len(engines) != 1:
        raise ValueError("expected a single native comparison")
    print(
        "Prior and current wall ms | prior and current CPU ms | wall saving | CPU saving | wins"
    )
    for grouping in (by_config, by_mode):
        for key, pairs in grouping.items():
            print(" | ".join(map(str, key)), "|", summary(pairs))
    print("all |", summary([pair for pairs in by_mode.values() for pair in pairs]))


def report_device(path):
    """Check both orders and summarize per-pair reductions on the device."""
    groups = defaultdict(list)
    runs = set()
    binaries = {}
    outputs = {}
    for row in map(json.loads, path.read_text().splitlines()):
        backend, name, run = row["backend"], row["name"], row["run"]
        key = (backend, name, run)
        if key in runs or binaries.setdefault(backend, row["binary"]) != row["binary"]:
            raise ValueError("duplicate series or unstable executable")
        runs.add(key)
        if outputs.setdefault(name, (row["output"], row["trace"])) != (
            row["output"],
            row["trace"],
        ):
            raise ValueError("device decisions or trace changed")
        for phase in ("dispatch", "full"):
            before, after = (row[f"{phase}_{k}_ns"] for k in ("three", "two"))
            if len(before) != 24 or len(after) != 24:
                raise ValueError("missing paired measurements")
            if not name.startswith("stress-"):
                for label in (name, "all"):
                    groups[backend, phase, label].extend(
                        zip(before, after, strict=True)
                    )
    expected = {
        (backend, f"{case}-{mode}", run)
        for backend in ("cuda", "mixed")
        for case in ("stress", "5CNA", "QN")
        for mode in ("plain", "weighted")
        for run in (("first",) if case == "stress" else ("first", "repeat"))
    }
    if runs != expected:
        raise ValueError("incomplete CUDA runs")
    print("Engine | phase | case | prior μs | current μs | paired saving | wins")
    for key, pairs in sorted(groups.items()):
        before, after = zip(*pairs, strict=True)
        gains = [100 * (1 - y / x) for x, y in pairs]
        print(
            *key,
            f"{median(before) / 1000:.2f}",
            f"{median(after) / 1000:.2f}",
            f"{median(gains):.2f}%",
            f"{sum(g > 0 for g in gains)}/{len(pairs)}",
            sep=" | ",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="*", type=Path, help="CPU series from regions.py"
    )
    parser.add_argument("--device", type=Path, help="paired CUDA series")
    args = parser.parse_args()
    if not args.paths and args.device is None:
        parser.error("specify CPU series or --device")
    if args.paths:
        report(args.paths)
    if args.device is not None:
        report_device(args.device)
