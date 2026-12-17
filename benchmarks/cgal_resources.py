"""One first call in a fresh Linux interpreter, before validation raises RSS."""

import argparse
import json
import os
import resource
from pathlib import Path
from time import process_time_ns

import trux as trx

from benchmarks.compare_cgal import (
    binary,
    check,
    clouds,
    prepared,
    reference,
    trux_mesh,
)
from benchmarks.topology import digest


def main():
    import _trux_cgal as cgal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("engine", choices=("trux", "cgal"))
    parser.add_argument("profile", choices=("minimal", "regular"))
    parser.add_argument("case")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--packet", type=Path)
    source.add_argument("--sites", type=int)
    args = parser.parse_args()
    rows = map(json.loads, args.measurements.read_text().splitlines())
    (record,) = (
        r
        for r in rows
        if r["case"] == args.case
        and r["profile"] == args.profile
        and (args.sites is None or r["sites"] == args.sites)
    )
    if (
        os.sched_getaffinity(0) != {record["cpu"]}
        or binary(cgal) != record["adapter"]
        or binary(trx._native) != record["native"]
    ):
        raise ValueError("the comparison needs matching binaries and CPU affinity")
    if args.packet:
        pts, weights = prepared(args.packet)
    else:
        pts, weights = next(
            (p, w)
            for label, p, w in clouds(args.sites, record["seed"])
            if label == args.case
        )
    regular = args.profile == "regular"
    if not regular:
        weights = None
    inputs = (pts, weights) if regular else (pts,)
    if digest(*inputs) != record["inputs"]:
        raise ValueError("input changed")
    build = trux_mesh if args.engine == "trux" else cgal.triangulate
    baseline = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = process_time_ns()
    result = build(pts, weights)
    cpu_ns = process_time_ns() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    expected, _ = reference(pts, weights)
    if (
        digest(*inputs) != record["inputs"]
        or digest(expected.astype("<u8")) != record["canonical"]
    ):
        raise ValueError("input or reference changed")
    check(result, pts, regular, expected)
    print(
        json.dumps(
            dict(
                case=args.case,
                sites=len(pts),
                profile=args.profile,
                engine=args.engine,
                inputs=record["inputs"],
                before_kib=baseline,
                peak_kib=peak,
                cpu_ns=cpu_ns,
            )
        )
    )


if __name__ == "__main__":
    main()
