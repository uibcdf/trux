"""Alternate two implementations of the same schedule on matching CPU sets."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import tetrarex as trx
from compare_outputs import load_baseline
from profiles import buffers
from spatial import PROFILES, check, identify
from two_cpu import digest, read


def compare(
    packet, builds, cpus, threads, profile, rounds, *, execution=None, identical=False
):
    points, radii = packet
    weights = (radii + 1.4) ** 2 if profile == "regular" else None
    p = points if weights is not None else points * 0.1
    mode = execution or ("cpu" if threads == 1 else "cpu_spatial")
    used = {name: [] for name in builds}
    elapsed = {name: [] for name in builds}
    release = {name: [] for name in builds}
    output = {}
    geometry = {}
    for i in range(-1, rounds):
        # Both builds get exactly the same CPUs. Rotate the first CPU
        # separately from which build goes first in the pair.
        first = max(i, 0) // 2 % len(cpus)
        os.sched_setaffinity(0, (cpus[first:] + cpus[:first])[:threads])
        for name in builds if i % 2 == 0 else reversed(builds):
            api = builds[name]
            before = process_time_ns()
            start = perf_counter_ns()
            result = api.triangulate(
                p, weights=weights, profile=profile, threads=threads, execution=mode
            )
            wall = perf_counter_ns() - start
            cpu = process_time_ns() - before
            sha = digest(*buffers(result))
            if output.setdefault(name, sha) != sha:
                raise AssertionError(f"unstable output on {name}")
            if i < 0:
                geometry[name] = check(result, profile, p)
            start = perf_counter_ns()
            del result
            close = perf_counter_ns() - start
            if i >= 0:
                used[name].append(cpu)
                elapsed[name].append(wall)
                release[name].append(close)
        if len(set(geometry.values())) != 1:
            raise AssertionError("geometry changed")
        if (identical or mode != "cpu_spatial" or profile == "regular") and len(
            set(output.values())
        ) != 1:
            raise AssertionError("expected byte-identical output across builds")
    return dict(
        sites=len(points),
        profile=profile,
        threads=threads,
        cpus=cpus,
        execution=mode,
        native={k: identify(v) for k, v in builds.items()},
        input_angstrom=digest(points, radii),
        output=output,
        canonical=geometry["current"],
        elapsed_ns=elapsed,
        cpu_ns=used,
        release_ns=release,
        median_ms={k: median(v) / 1e6 for k, v in elapsed.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["regular"])
    parser.add_argument(
        "--threads", nargs="+", type=int, choices=[1, 2, 4], default=[2, 4]
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument(
        "--execution",
        choices=("cpu", "cpu_dual", "cpu_spatial"),
        help="default is cpu on one thread, cpu_spatial on two or four",
    )
    parser.add_argument(
        "--identical",
        action="store_true",
        help="also require identical oriented outputs from both spatial builds",
    )
    args = parser.parse_args()
    if args.execution == "cpu_dual" and args.threads != [2]:
        parser.error("cpu_dual requires --threads 2")
    if args.execution == "cpu_spatial" and 1 in args.threads:
        parser.error("cpu_spatial requires two or four threads")
    cores = tuple(sorted(os.sched_getaffinity(0)))
    if len(cores) != 4 or args.rounds < 8 or args.rounds % 8:
        parser.error(
            "select four physical cores and a positive multiple of eight rounds"
        )
    versions = {"prior": load_baseline(args.baseline), "current": trx}
    if len({identify(m) for m in versions.values()}) != 2:
        parser.error("expected distinct builds")
    inputs = read(args.packet)
    try:
        for request in args.profiles:
            for n in args.threads:
                print(
                    json.dumps(
                        compare(
                            inputs,
                            versions,
                            cores,
                            n,
                            request,
                            args.rounds,
                            execution=args.execution,
                            identical=args.identical,
                        )
                    ),
                    flush=True,
                )
    finally:
        os.sched_setaffinity(0, cores)
