"""Compare completion barriers on fixed, ordered streams of live and batch calls."""

import argparse
import json
import os
from itertools import cycle, islice, product
from pathlib import Path

import numpy as np
import trux as trx

from .balance_bench import WIDTH
from .chunk_inputs import generate
from .chunk_report import CNA, QN
from .collect import Collector
from .group_bench import clock_reader, schedule
from .resident_report import rows
from .scatter import plan
from .stream import Session
from .sustain_bench import check_mesh, timed, verify
from .whole import load

BUILDS = ("round", "defer")
CONFIGS = tuple(product(("gpu", "fixed"), BUILDS))
WIDTHS = {QN: 4, CNA: 9}


SCATTER_BUILDS = ("defer", "batch")
SPLIT_BUILDS = (*BUILDS, "split")


def split_order(reverse):
    # Rotate the builds within each route. Swap the route order on the
    # return pass, and reverse each triple to cover all six permutations.
    routes = ("fixed", "gpu") if reverse else ("gpu", "fixed")
    for i in range(len(SPLIT_BUILDS)):
        order = SPLIT_BUILDS[i:] + SPLIT_BUILDS[:i]
        yield from product(routes, order[::-1] if reverse else order)


def groups(n):
    # The reference sequence has a fixed length independent of device capacity.
    end = 4 * WIDTH[n]
    path = cycle([*range(1, end + 1), *range(end - 1, -1, -1)])
    length = 6 * WIDTHS[n]
    return [
        list(islice(path, size)) for size in (1, 1, 1, length + 1, length - 1, 1, 1, 1)
    ]


def run(args):
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("expected four available cores")
    (ref,) = (
        r
        for r in rows("chunk_inputs")
        if r["input"] == args.input.name and r["weighted"] == args.weighted
    )
    n = ref["n"]
    xyz, weights, digest = generate(args.input, n, args.weighted)
    native = trx.provider_info().native_sha256
    if digest != ref["input_digest"] or native != ref["native"]:
        raise ValueError("changed input or provider")
    path = groups(n)
    chunks = [np.ascontiguousarray(xyz[g]) for g in path]
    builds = SPLIT_BUILDS if args.split else BUILDS
    if args.scatter:
        builds = SCATTER_BUILDS
    order = (
        split_order(args.reverse)
        if args.split
        else schedule(tuple(product(("gpu", "fixed"), builds)), False, args.reverse)
    )
    devices, programs = load(args.directory, builds)
    copy = Collector(args.directory / "collect.so")
    programs["collect"] = copy.digest
    trials = []
    read, close = clock_reader()
    try:
        for build in builds:
            with Session(
                devices[build].path,
                n,
                weights=weights,
                mode=args.mode,
                collect=copy,
                site_order=plan(xyz[0]) if build == "batch" else None,
            ) as warm:
                for _ in range(12):
                    seed = warm.update(xyz[0])
                    if warm.last_stats[0, 0]:
                        raise ValueError("warmup recovery")
                if check_mesh(xyz[0], seed) != ref["frames"][0]:
                    raise ValueError("warmup mismatch")
        for route, build in order:
            try:
                os.sched_setaffinity(0, {min(mask)} if route == "gpu" else mask)
                start = read()
                t, first, out = timed(
                    devices[build].path,
                    chunks,
                    xyz[0],
                    weights,
                    route,
                    collect=copy,
                    width=WIDTHS[n],
                    compact=True,
                    reorder=build == "batch",
                    mode=args.mode,
                )
                t.update(build=build, sm_mhz=[start, read()])
            finally:
                os.sched_setaffinity(0, mask)
            verify(t, first, out, xyz, chunks, ref["frames"], path)
            trials.append(t)
            del first, out
    finally:
        close()
    print(
        json.dumps(
            dict(
                n=n,
                weighted=args.weighted,
                mode=args.mode,
                input=args.input.name,
                input_digest=digest,
                native=native,
                programs=programs,
                reverse=args.reverse,
                cpu_mask=sorted(mask),
                width=WIDTHS[n],
                trials=trials,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--mode", choices=("mixed", "double"), required=True)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--scatter", action="store_true")
    choice.add_argument(
        "--split", action="store_true", help="compare dispatch and both parent kernels"
    )
    run(parser.parse_args())
