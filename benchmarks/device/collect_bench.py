"""Rotate GPU and hybrid routes on single frames and changing chunk lengths."""

import argparse
import json
import os
from itertools import cycle
from pathlib import Path

import numpy as np
import trux as trx

from .balance_bench import WIDTH
from .chunk_inputs import generate
from .collect import Collector
from .resident_report import rows
from .stream import Session
from .sustain_bench import check_mesh, timed, verify
from .sustain_controls import run as controls
from .whole import load, orders

# Route name -> CUDA build, host copy, session policy.
ROUTES = {
    "previous": ("w128", False, "sustained"),
    "wide": ("s256", False, "sustained"),
    "fused": ("s256", True, "sustained"),
    "gpu": ("s256", True, "gpu"),
}


def groups(width, *, compact=False):
    """One uninterrupted walk with live calls before and after CPU assignments."""
    sizes = [
        *([1] * 6),
        2,
        width,
        2 * width - 1,
        8 * width,
        8 * width - 2,
        8 * width - 1,
        8 * width,
        *([1] * 6),
    ]
    if compact:
        # The first chunk forces a two-round CPU probe. The next uses
        # the observed host and device times. Both have partial tails.
        sizes = [1, 1, 1, 6 * width + 1, 6 * width - 1, 1, 1, 1]
    stop = 4 * width
    path = cycle([*range(1, stop + 1), *range(stop - 1, -1, -1)])
    return [[next(path) for _ in range(size)] for size in sizes]


def schedule(reverse, routes=ROUTES):
    for order in orders(tuple(routes)):
        yield from (order[::-1] if reverse else order)


def comparison(builds):
    if len(set(builds)) != 2:
        raise ValueError("need two distinct CUDA builds")
    return {
        f"{route}_{build}": (build, True, route)
        for route in ("gpu", "sustained")
        for build in builds
    }


def run(directory, path, weighted, reverse, collect, builds=None):
    routes = comparison(builds) if builds else ROUTES
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("run with four admitted cores")
    (ref,) = (
        r
        for r in rows("chunk_inputs")
        if r["input"] == path.name and r["weighted"] == weighted
    )
    n = ref["n"]
    xyz, w, digest = generate(path, n, weighted)
    if (
        digest != ref["input_digest"]
        or trx.provider_info().native_sha256 != ref["native"]
    ):
        raise ValueError("changed input or provider")
    path_ids = groups(WIDTH[n], compact=bool(builds))
    chunks = [np.ascontiguousarray(xyz[g]) for g in path_ids]
    devices, programs = load(directory, builds or ["w128", "s256"])
    programs["collect"] = collect.digest
    for gpu in devices.values():
        with Session(gpu.path, n, weights=w, collect=collect) as warm:
            if check_mesh(xyz[0], warm.update(xyz[0])) != ref["frames"][0]:
                raise ValueError("warmup mismatch")
    trials = []
    for name in schedule(reverse, routes):
        build, fused, policy = routes[name]
        try:
            os.sched_setaffinity(0, {min(mask)} if policy == "gpu" else mask)
            t, first, out = timed(
                devices[build].path,
                chunks,
                xyz[0],
                w,
                policy,
                collect=collect if fused else None,
            )
        finally:
            os.sched_setaffinity(0, mask)
        verify(t, first, out, xyz, chunks, ref["frames"], path_ids)
        t["variant"] = name
        trials.append(t)
        del first, out
    print(
        json.dumps(
            dict(
                input=path.name,
                n=n,
                weighted=weighted,
                reverse=reverse,
                input_digest=digest,
                native=ref["native"],
                programs=programs,
                mode="mixed",
                width=WIDTH[n],
                trials=trials,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--builds", nargs=2, help="paired builds on a shorter session")
    args = parser.parse_args()
    copy = Collector(args.directory / "collect.so")
    if args.input is None:
        if args.builds:
            parser.error("--builds requires an input")
        controls(args.directory, build="s256", collect=copy)
    else:
        run(args.directory, args.input, args.weighted, args.reverse, copy, args.builds)
