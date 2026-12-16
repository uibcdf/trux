"""Check work and time spatial phases in two instrumented Linux source builds."""

import argparse
import json
import os
import tempfile
from pathlib import Path
from statistics import median

PHASES = ("prefix", "prepare", "local", "merge", "replay", "emit")


def capture(api, points, weights):
    from two_cpu import digest

    # The disposable patch logs clocks and ordered deferred IDs to fd 2.
    # Use a file so that a long retry list cannot fill a pipe.
    with tempfile.TemporaryFile() as trace:
        backup = os.dup(2)
        try:
            os.dup2(trace.fileno(), 2)
            result = api.triangulate(
                points,
                weights=weights,
                profile="regular",
                threads=4,
                execution="cpu_spatial",
            )
        finally:
            os.dup2(backup, 2)
            os.close(backup)
        trace.seek(0)
        rows = trace.readlines()
    if len(rows) != 2:
        raise ValueError("expected a patched spatial build")
    clocks, ids = json.loads(rows[0])
    clocks.append(json.loads(rows[1]))
    if len(clocks) != len(PHASES) or min(clocks) < 0:
        raise ValueError("invalid phase timings")
    return clocks, ids, digest(result.simplices, result.hidden)


def record(apis, path, rounds, reference):
    import numpy as np
    from spatial import identify
    from two_cpu import digest, read

    points, radii = read(path)
    packet = digest(points, radii)
    weights = (radii + 1.4) ** 2
    native = list(map(identify, apis))
    if len(set(native)) != 2:
        raise ValueError("the two extensions must differ")
    retries = None
    samples = []
    for i in range(-1, rounds):
        pair = [None, None]
        for k in (1, 0) if i % 2 else (0, 1):
            clocks, ids, output = capture(apis[k], points, weights)
            if output != reference[packet]:
                raise ValueError("output differs from the measured release builds")
            if retries is None:
                if any(i < 0 or i >= len(points) for i in ids) or len(set(ids)) != len(
                    ids
                ):
                    raise ValueError("invalid deferred site list")
                retries = ids
            if retries != ids:
                raise ValueError("retry order changed")
            pair[k] = clocks
        if i >= 0:
            samples.append(pair)
    return dict(
        sites=len(points),
        input_angstrom=packet,
        output=reference[packet],
        native=native,
        cpus=sorted(os.sched_getaffinity(0)),
        deferred=len(retries),
        retry_digest=digest(np.asarray(retries, dtype="<u4")),
        phases_ns=samples,
    )


def report(paths):
    seen = set()
    groups = {}
    work = {}
    builds = None
    for path in paths:
        for row in map(json.loads, path.read_text().splitlines()):
            packet = row["input_angstrom"]
            cpus = tuple(sorted(row["cpus"]))
            if len(cpus) != 4 or len(set(cpus)) != 4 or (packet, cpus) in seen:
                raise ValueError("expected a distinct four-core series per input")
            seen.add((packet, cpus))
            samples = row["phases_ns"]
            if (
                not samples
                or len(samples) % 2
                or any(
                    len(pair) != 2
                    or any(len(v) != len(PHASES) or min(v) < 0 for v in pair)
                    for pair in samples
                )
            ):
                raise ValueError("invalid phase samples")
            check = tuple(
                row[k] for k in ("sites", "output", "deferred", "retry_digest")
            )
            if work.setdefault(packet, check) != check:
                raise ValueError("different work across sessions")
            if builds is None:
                builds = row["native"]
            if builds != row["native"] or len(builds) != 2 or len(set(builds)) != 2:
                raise ValueError("invalid build identities")
            groups.setdefault((row["sites"], packet), []).extend(row["phases_ns"])
    if not groups:
        raise ValueError("no phase samples")
    print("Sites, pairs, phase, median ms for parent and current, paired change in ms")
    for (n, _), pairs in groups.items():
        for i, name in enumerate(PHASES):
            a, b = zip(*[(p[i], q[i]) for p, q in pairs], strict=True)
            delta = median(y - x for x, y in zip(a, b, strict=True))
            print(
                n,
                len(pairs),
                name,
                *(f"{v / 1e6:.3f}" for v in (median(a), median(b), delta)),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        report(args.paths)
    else:
        if not args.baseline or not args.reference or len(os.sched_getaffinity(0)) != 4:
            parser.error(
                "provide both builds, the release reference and four physical cores"
            )
        if args.rounds < 2 or args.rounds % 2:
            parser.error("use a positive even number of rounds")
        import trux as trx
        from compare_outputs import load_baseline

        apis = (load_baseline(args.baseline), trx)
        reference = {}
        for r in map(json.loads, args.reference.read_text().splitlines()):
            if (
                r["execution"] != "cpu_spatial"
                or r["threads"] != 4
                or r["profile"] != "regular"
            ):
                continue
            if r["output"]["prior"] != r["output"]["current"]:
                raise ValueError("inconsistent release reference")
            expected = r["output"]["current"]
            if reference.setdefault(r["input_angstrom"], expected) != expected:
                raise ValueError("unstable release reference")
        for path in args.paths:
            print(json.dumps(record(apis, path, args.rounds, reference)), flush=True)
