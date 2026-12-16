"""Compare two incremental face walks with the tagged CUDA scan."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from . import slabs
from .exclusion import execute, readback

ROUTES = ("tag", "local", "star")
BUILDS = (*ROUTES, "audit_local", "audit_star")
ORDERS = tuple(permutations(ROUTES))
COUNTERS = ("searches", "scans", "hidden", "active", "visited", "conflicts")


def load(directory):
    return slabs.load(directory, BUILDS)


def audit_counts(gpu):
    counts = readback(gpu, "drain_local", len(COUNTERS), "u8")
    return dict(zip(COUNTERS, map(int, counts), strict=True))


def compare(devices, p, w, mode, expected, timed, cut=16):
    n = p.shape[1]
    decisions = {}
    checks = {}
    first = {}
    times = {name: [] for name in ROUTES}
    for step in (n, cut):
        for name, gpu in devices.items():
            elapsed, stats = execute(gpu, p, w, mode, step, expected)
            key = name.removeprefix("audit_")
            # Different predicates may be visited across routes. Compare
            # all recovery flags, finite sizes and retry counts within one.
            if not np.array_equal(decisions.setdefault(key, stats), stats):
                raise ValueError(f"unstable decisions for {name}/{mode}/{step}")
            if mode != "single" and stats[:, 0].any():
                raise ValueError(f"unexpected recovery for {name}/{mode}/{step}")
            if name != key:
                counts = audit_counts(gpu)
                if checks.setdefault(key, counts) != counts:
                    raise ValueError(f"unstable visit counts for {key}")
            elif step == n:
                first[name] = elapsed
    if timed:
        for order in ORDERS:
            for name in order:
                elapsed, stats = execute(devices[name], p, w, mode, cut, expected)
                if not np.array_equal(stats, decisions[name]):
                    raise ValueError("timing run changed decisions")
                times[name].append(elapsed)
    return {
        name: dict(
            device=int((s[:, 0] == 0).sum()),
            cells=int(s[:, 1].sum()),
            retries=int(s[:, 2].sum()),
            first_ns=first[name],
            total_ns=times[name],
            checks=checks.get(name),
        )
        for name, s in decisions.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument(
        "--sites", type=int, choices=sorted({n for _, n in slabs.SHAPES})
    )
    parser.add_argument("input", type=Path)
    slabs.run(parser.parse_args(), loader=load, comparison=compare)
