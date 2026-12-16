"""Measure per-worker tail time and deferred work in a patched spatial constructor."""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median


def capture(api, points, weights, threads, *, profile="regular"):
    from profiles import buffers
    from two_cpu import digest

    # Only use this in a dedicated benchmark process. The probe writes
    # one JSON array per level to the native standard error descriptor.
    with tempfile.TemporaryFile() as trace:
        backup = os.dup(2)
        try:
            os.dup2(trace.fileno(), 2)
            result = api.triangulate(
                points,
                weights=weights,
                profile=profile,
                execution="cpu_spatial",
                threads=threads,
            )
        finally:
            os.dup2(backup, 2)
            os.close(backup)
        trace.seek(0)
        levels = list(map(json.loads, trace))
    if not levels:
        raise ValueError("expected a spatial probe build")
    return levels, digest(*buffers(result))


def record(path, baseline, n, rounds, cpus):
    import numpy as np
    import trux as trx
    from spatial import identify
    from two_cpu import digest, read

    points, radii = read(path)
    weights = (radii + 1.4) ** 2
    builds = [identify(baseline), identify(trx)]
    if len(set(builds)) != 2:
        raise ValueError("expected distinct extensions")
    result = baseline.triangulate(
        points, weights=weights, profile="regular", execution="cpu_spatial", threads=n
    )
    expected = digest(result.simplices, result.hidden)
    del result
    times = []
    for r in range(rounds + 1):
        levels, output = capture(trx, points, weights, n)
        if output != expected:
            raise ValueError("instrumentation changed the result")
        work = [
            [lead, [job[0] for job in jobs], pending]
            for lead, _, jobs, _, pending in levels
        ]
        if r == 0:
            reference = work
            continue
        if work != reference:
            raise ValueError("dispatch or retry order changed")
        times.append(
            [
                [clocks, [job[1:] for job in jobs], replay]
                for _, clocks, jobs, replay, _ in levels
            ]
        )
    deferred = [q for _, _, pending in reference for region in pending for q in region]
    if len(set(deferred)) != len(deferred) or any(
        q < 0 or q >= len(points) for q in deferred
    ):
        raise ValueError("invalid deferred sites")
    return dict(
        sites=len(points),
        threads=n,
        cpus=cpus,
        native=builds,
        input_angstrom=digest(points, radii),
        output=expected,
        retry_digest=digest(np.asarray(deferred, dtype="<u4")),
        work=[
            [lead, planned, list(map(len, pending))]
            for lead, planned, pending in reference
        ],
        samples_ns=times,
    )


def measure(n, work, levels):
    prep = local = merge = tail = unused = replay = 0
    expected_lead = 0
    for (lead, plans, counts), (clocks, jobs, retries) in zip(
        work, levels, strict=True
    ):
        if (
            any(len(x) != n for x in (plans, counts, jobs, retries))
            or lead != expected_lead
        ):
            raise ValueError("invalid dispatch")
        if (
            min(*clocks, *retries, *counts) < 0
            or clocks[1] <= 0
            or any(d > p for p, d in zip(plans, counts, strict=True))
        ):
            raise ValueError("invalid clock or site count")
        expected_lead = max(range(n), key=lambda k: plans[k] - counts[k])
        prepare, window, combine = clocks
        stops = {}
        for worker, start, stop in sorted(jobs, key=lambda j: j[1]):
            if (
                not 0 <= worker < n
                or not stops.get(worker, 0) <= start <= stop <= window
            ):
                raise ValueError("invalid worker trace")
            stops[worker] = stop
        last = max(stops.values())
        # One thread can run multiple jobs. It contributes only from
        # its final completion until the last job ends. Count threads
        # without a job separately, with no inferred completion time.
        tail += sum(last - stop for stop in stops.values()) / n
        unused += n - len(stops)
        prep += prepare
        local += window
        merge += combine
        replay += sum(retries)
    return prep, local, merge, tail, replay, unused


def report(paths):
    groups = defaultdict(list)
    stable = {}
    seen = set()
    builds = set()
    for path in paths:
        for row in map(json.loads, path.read_text().splitlines()):
            n = row["threads"]
            cpus = tuple(sorted(row["cpus"]))
            key = (row["sites"], n, row["input_angstrom"])
            if (
                n not in (2, 4)
                or len(set(cpus)) != n
                or len(cpus) != n
                or (key, cpus) in seen
            ):
                raise ValueError("invalid or duplicate CPU series")
            seen.add((key, cpus))
            if len(row["native"]) != 2 or len(set(row["native"])) != 2:
                raise ValueError("invalid build pair")
            builds.add(tuple(row["native"]))
            work = row["work"]
            check = (work, row["output"], row["retry_digest"])
            if (
                stable.setdefault(key, check) != check
                or not work
                or not row["samples_ns"]
            ):
                raise ValueError("unstable or empty series")
            for sample in row["samples_ns"]:
                groups[key].append(measure(n, work, sample))
    if len(builds) != 1:
        raise ValueError("expected one pair of builds")
    print(
        "sites threads samples scheduled deferred prep_ms local_ms merge_ms tail_ms replay_ms unused_slots"
    )
    totals = defaultdict(list)
    for key, samples in sorted(groups.items()):
        work = stable[key][0]
        planned = sum(sum(p) for _, p, _ in work)
        deferred = sum(sum(c) for _, _, c in work)
        totals[key[1]].append((planned, deferred, len(work), samples))
        *clocks, unused = zip(*samples, strict=True)
        print(
            *key[:2],
            len(samples),
            planned,
            deferred,
            *(f"{median(v) / 1e6:.3f}" for v in clocks),
            sum(unused),
        )

    print("threads deferred/scheduled unused/slots tail_pct replay_pct")
    for n, cases in sorted(totals.items()):
        planned, deferred, levels, rows = zip(*cases, strict=True)
        slots = n * sum(k * len(r) for k, r in zip(levels, rows, strict=True))
        samples = [sample for group in rows for sample in group]
        ratios = [
            (100 * tail / (a + b + c + replay), 100 * replay / (a + b + c + replay))
            for a, b, c, tail, replay, _ in samples
        ]
        unused = sum(sample[-1] for sample in samples)
        print(
            n,
            f"{sum(deferred)}/{sum(planned)}",
            f"{unused}/{slots}",
            *(f"{median(values):.2f}" for values in zip(*ratios, strict=True)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.paths)
    else:
        from compare_outputs import load_baseline

        cores = sorted(os.sched_getaffinity(0))
        if len(cores) != 4 or not args.baseline or args.rounds < 1:
            parser.error("select four cores, a baseline and positive rounds")
        baseline = load_baseline(args.baseline)
        try:
            for packet in args.paths:
                for threads in (2, 4):
                    cpus = cores[:threads]
                    os.sched_setaffinity(0, cpus)
                    print(
                        json.dumps(
                            record(packet, baseline, threads, args.rounds, cpus)
                        ),
                        flush=True,
                    )
        finally:
            os.sched_setaffinity(0, cores)
