"""Replay the recorded CGAL requests with Geogram in an isolated interpreter."""

import argparse
import hashlib
import json
import os
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np
import scipy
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

REQUESTS = Path(__file__).resolve().parents[1] / "devguide/evidence/cgal.jsonl"


def library_hash():
    # Identify the actual mapped library. An adapter hash alone cannot do this.
    paths = {
        Path(line.split(maxsplit=5)[5])
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "/libgeogram.so" in line
    }
    if len(paths) != 1:
        raise RuntimeError("expected exactly one loaded Geogram library")
    with paths.pop().open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def inputs(row, packets):
    if row["seed"] is None:
        xyz, w = prepared(packets[row["case"]])
    else:
        xyz, w = next(
            (p, w)
            for name, p, w in clouds(row["sites"], row["seed"])
            if name == row["case"]
        )
    regular = row["profile"] == "regular"
    arrays = (xyz, w) if regular else (xyz,)
    if digest(*arrays) != row["inputs"]:
        raise ValueError("input digest disagrees with the recorded request")
    return xyz, w if regular else None, arrays


def oracle(row, xyz, weights):
    expected, audit = reference(xyz, weights)
    if (
        digest(expected.astype("<u8")) != row["canonical"]
        or json.loads(json.dumps(audit)) != row["flip"]
    ):
        raise ValueError("independent Qhull or exact flip control changed")
    return expected


def measure(row, packets, geogram, first=None):
    xyz, w, arrays = inputs(row, packets)
    engines = {"trux": trux_mesh, "geogram": geogram}
    record = {
        k: row[k]
        for k in ("case", "sites", "profile", "inputs", "canonical", "cells", "hidden")
    }
    expected = None

    def validate(result):
        nonlocal expected
        if digest(*arrays) != row["inputs"]:
            raise ValueError("builder changed the inputs")
        if expected is None:
            expected = oracle(row, xyz, w)
        count = check(result, xyz, w is not None, expected)
        if count != row["hidden"] or len(expected) != row["cells"]:
            raise ValueError("cell or hidden count changed")

    if first is not None:
        # Only one request per fresh interpreter. Defer Qhull and all checks
        # until after recording the high-water mark.
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        start = process_time_ns()
        result = engines[first](xyz, w)
        cpu = process_time_ns() - start
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        validate(result)
        return dict(
            **record, engine=first, before_kib=before, peak_kib=peak, cpu_ns=cpu
        )

    expected = oracle(row, xyz, w)
    wall = {engine: [] for engine in engines}
    for turn in range(-1, 6):
        order = reversed(engines) if turn % 2 else engines
        for name in order:
            build = engines[name]
            start = perf_counter_ns()
            result = build(xyz, w)
            elapsed = perf_counter_ns() - start
            validate(result)
            del result
            if turn >= 0:
                wall[name].append(elapsed)
    return dict(
        **record,
        elapsed_ns=wall,
        median_ms={k: median(v) / 1e6 for k, v in wall.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="new JSONL path, separate from Geogram logs"
    )
    parser.add_argument(
        "--case", action="append", nargs=2, default=[], metavar=("NAME", "NPZ")
    )
    parser.add_argument("--sites", type=int)
    parser.add_argument("--name")
    parser.add_argument("--profile", choices=["minimal", "regular"])
    parser.add_argument(
        "--first", choices=["trux", "geogram"], help="one resource sample"
    )
    args = parser.parse_args()
    affinity = os.sched_getaffinity(0)
    if len(affinity) != 1:
        parser.error("pin to one logical CPU")
    packets = dict(args.case)
    rows = [json.loads(line) for line in REQUESTS.read_text().splitlines()]
    known = {r["case"] for r in rows if r["seed"] is None}
    if len(packets) != len(args.case) or not packets.keys() <= known:
        parser.error("supply distinct molecular cases from the recorded suite")
    selected = [
        r
        for r in rows
        if (r["seed"] is not None or r["case"] in packets)
        and (args.sites is None or args.sites == r["sites"])
        and (args.name is None or args.name == r["case"])
        and (args.profile is None or args.profile == r["profile"])
    ]
    if not selected or (args.first and len(selected) != 1):
        parser.error("choose at least one request, exactly one for --first")

    import _trux_geogram as geo

    identity = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        scipy=scipy.__version__,
        trux=trx.__version__,
        native=binary(trx._native),
        cpu=next(iter(affinity)),
        geogram=geo.version,
        adapter=binary(geo),
        library=library_hash(),
    )
    with args.output.open("x") as output:
        for row in selected:
            result = measure(row, packets, geo.triangulate, args.first)
            print(json.dumps(dict(**identity, **result)), file=output, flush=True)


if __name__ == "__main__":
    main()
