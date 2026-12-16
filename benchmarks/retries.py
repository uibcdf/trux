"""Check per-round work discarded and revisited during spatial insertion."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

FIELDS = "immediate after_seed later walk_local walk_retry power_local power_retry same_seed prefix ordered unordered first".split()


def measure(path, baseline, cpus):
    import trux as trx
    from jobs import capture
    from profiles import buffers
    from spatial import check, identify
    from two_cpu import digest, read

    points, radii = read(path)
    builds = [identify(baseline), identify(trx)]
    if len(set(builds)) != 2:
        raise ValueError("expected a control and a counter build")
    for profile in ("regular", "minimal"):
        p, w = (
            (points, (radii + 1.4) ** 2)
            if profile == "regular"
            else (points * 0.1, None)
        )
        for n in (2, 4):
            os.sched_setaffinity(0, cpus[:n])
            ref = baseline.triangulate(
                p, weights=w, profile=profile, execution="cpu_spatial", threads=n
            )
            levels, output = capture(trx, p, w, n, profile=profile)
            if output != digest(*buffers(ref)):
                raise ValueError("counter changed the output")
            yield dict(
                sites=len(points),
                profile=profile,
                threads=n,
                cpus=cpus[:n],
                input_angstrom=digest(points, radii),
                output=output,
                native=builds,
                canonical=check(ref, profile, p),
                levels=levels,
            )


def totals(record):
    levels = record["levels"]
    if not levels or levels[-1][0] != 1:
        raise ValueError("missing rounds")
    n = record["sites"] - 4
    stride = 64
    while stride > 2 and (n + stride - 1) // stride < 768:
        stride //= 2
    for step, scheduled, c in levels:
        if (
            step * 2 != stride
            or step < 1
            or scheduled != (n + step - 1) // step - (n + stride - 1) // stride
        ):
            raise ValueError("incorrect round")
        stride = step
        if len(c) != len(FIELDS) or any(type(i) is not int or i < 0 for i in c):
            raise ValueError("invalid counter")
        attempts = sum(c[:3])
        if not (
            c[7] <= attempts <= min(scheduled, c[3], c[4])
            and c[8] <= min(c[5], c[9])
            and c[9] <= c[10] <= c[6]
            and c[11] <= min(attempts, c[9])
        ):
            raise ValueError("inconsistent retry work")
    return [sum(v) for v in zip(*(c for _, _, c in levels), strict=True)]


def report(paths):
    unique = {}
    builds = set()
    expected = None
    for path in paths:
        seen = set()
        for r in map(json.loads, path.read_text().splitlines()):
            key = (r["input_angstrom"], r["profile"], r["threads"])
            if (
                r["profile"] not in ("minimal", "regular")
                or r["threads"] not in (2, 4)
                or len(r["cpus"]) != r["threads"]
                or len(set(r["cpus"])) != r["threads"]
                or len(r["native"]) != 2
            ):
                raise ValueError("invalid configuration")
            if key in seen:
                raise ValueError("duplicate configuration")
            seen.add(key)
            builds.add(tuple(r["native"]))
            entry = (r["sites"], r["output"], r["canonical"], r["levels"])
            if unique.setdefault(key, entry) != entry:
                raise ValueError("work or output changed")
        if expected is None:
            expected = seen
        if not seen or seen != expected:
            raise ValueError("incomplete series")
    if len(builds) != 1 or len(set(builds.pop())) != 2:
        raise ValueError("expected a single build pair")
    groups = defaultdict(list)
    print("sites profile threads", *FIELDS)
    for (_, profile, n), (count, _, _, levels) in unique.items():
        row = totals(dict(levels=levels, sites=count))
        print(count, profile, n, *row)
        groups[profile, n].append(row)
    for key, rows in groups.items():
        print("all", *key, *map(sum, zip(*rows, strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.paths)
    else:
        from compare_outputs import load_baseline

        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) != 4 or not args.baseline:
            parser.error("provide a release baseline and four cores")
        control = load_baseline(args.baseline)
        try:
            for path in args.paths:
                for row in measure(path, control, cpus):
                    print(json.dumps(row), flush=True)
        finally:
            os.sched_setaffinity(0, cpus)
