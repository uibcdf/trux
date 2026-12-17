"""Compare two CPU builds on the generated, independently checked mesh requests."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import trux as trx
from compare_outputs import load_baseline

from benchmarks.compare_cgal import binary, check
from benchmarks.compare_geogram import REQUESTS, inputs, oracle
from benchmarks.topology import digest


def requests():
    for row in map(json.loads, REQUESTS.read_text().splitlines()):
        if row["seed"] is not None:
            yield row


def measure(row, builds, rounds):
    points, weights, arrays = inputs(row, {})
    expected = oracle(row, points, weights)
    times = {name: [] for name in builds}
    cpu = {name: [] for name in builds}
    output = None
    for turn in range(-1, rounds):
        for name in reversed(builds) if turn % 2 else builds:
            api = builds[name]
            t0 = process_time_ns()
            start = perf_counter_ns()
            mesh = api.triangulate(
                points, weights=weights, profile=row["profile"], threads=1
            )
            elapsed = perf_counter_ns() - start
            used = process_time_ns() - t0
            result = (
                mesh.simplices if weights is None else (mesh.simplices, mesh.hidden)
            )
            check(result, points, weights is not None, expected)
            sha = digest(mesh.simplices) if weights is None else digest(*result)
            if output is None:
                output = sha
            if sha != output or digest(*arrays) != row["inputs"]:
                raise ValueError("changed input or ordered output")
            del result, mesh
            if turn >= 0:
                times[name].append(elapsed)
                cpu[name].append(used)
    return dict(
        case=row["case"],
        sites=len(points),
        profile=row["profile"],
        inputs=row["inputs"],
        canonical=row["canonical"],
        output=output,
        elapsed_ns=times,
        cpu_ns=cpu,
    )


def summarize(records):
    batches = {"minimal": [], "regular": []}
    builds = set()
    for row, record in zip(requests(), records, strict=True):
        if any(
            row[k] != record[k]
            for k in ("case", "sites", "profile", "inputs", "canonical")
        ):
            raise ValueError("mismatched suite")
        prior, current = record["native"]["prior"], record["native"]["current"]
        if prior == current:
            raise ValueError("same native binary")
        builds.add((prior, current))
        series = [
            record[key][name]
            for key in ("elapsed_ns", "cpu_ns")
            for name in ("prior", "current")
        ]
        if not series[0] or len(series[0]) % 2 or any(min(s) <= 0 for s in series):
            raise ValueError("invalid paired samples")
        batches[row["profile"]].extend(zip(*series, strict=True))
    if len(builds) != 1:
        raise ValueError("inconsistent builds")
    for profile, pairs in batches.items():
        wall = median(100 * (1 - b / a) for a, b, _, _ in pairs)
        cpu = median(100 * (1 - d / c) for _, _, c, d in pairs)
        wins = sum(b < a for a, b, _, _ in pairs)
        print(f"{profile} | {wall:.2f}% | {cpu:.2f}% | {wins}/{len(pairs)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--baseline", type=Path)
    action.add_argument("--report", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if args.report:
        summarize(map(json.loads, args.report.read_text().splitlines()))
        return
    cores = os.sched_getaffinity(0)
    if len(cores) != 1 or args.rounds < 2 or args.rounds % 2:
        parser.error("pin to one CPU and request an even number of pairs")
    builds = {"prior": load_baseline(args.baseline), "current": trx}
    hashes = {name: binary(api._native) for name, api in builds.items()}
    if len(set(hashes.values())) != len(builds):
        parser.error("need distinct native builds")
    for row in requests():
        print(
            json.dumps(
                dict(
                    cpu=next(iter(cores)),
                    native=hashes,
                    **measure(row, builds, args.rounds),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
