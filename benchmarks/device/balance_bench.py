"""Rotate four policies on identical changes of chunk length and fixed weights."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import trux as trx

from .balance import BalancedSession
from .chunk_inputs import generate, geometry
from .hybrid import HybridSession, host_frame
from .resident_report import rows
from .stream import Session
from .whole import load, orders

ROUTES = ("gpu", "fixed", "balanced", "cpu4")
WIDTH = {7232: 9, 36193: 3}


def lengths(width, extended=False):
    if extended:
        return 4 * width, 8 * width
    return 4 * width, 2 * width + 2, width + 2, 4 * width


def fingerprint(ids):
    return hashlib.sha256("".join(ids).encode("ascii")).hexdigest()


def service(session, route, p, w, width):
    start = now()
    if route == "cpu4":
        pairs = list(session.map(host_frame, p, repeat(w)))
        result = [mesh for mesh, _ in pairs]
        elapsed = now() - start
        stats = dict(
            host=len(p), device=0, workers=len({t[2] for _, t in pairs}), status=[]
        )
    elif route == "gpu":
        result = session.sequence(p)
        elapsed = now() - start
        stats = dict(
            host=0, device=len(p), workers=0, status=session.last_stats[:, 0].tolist()
        )
    else:
        if route == "fixed":
            result = session.sequence(p, host_frames=width)
        else:
            result = session.sequence(p)
        elapsed = now() - start
        stats = session.last_stats
    if any(stats["status"]):
        raise ValueError("unexpected recovery")
    return result, dict(ns=elapsed, **stats)


def trial(lib, route, p, w, ids, extended):
    n = p.shape[1]
    width = WIDTH[n]
    options = dict(frames=width, weights=w, buffers=2, reuse_candidates=True)
    start = now()
    if route == "cpu4":
        session = ThreadPoolExecutor(max_workers=4)
    elif route == "gpu":
        session = Session(lib, n, **options)
    else:
        cls = BalancedSession if route == "balanced" else HybridSession
        session = cls(lib, n, workers=3, **options)
    with session:
        opened = now() - start
        start = now()
        if route == "cpu4":
            first = session.submit(host_frame, p[0], w).result()[0]
            status = []
        elif route == "gpu":
            first = session.update(p[0])
            status = session.last_stats[:, 0].tolist()
        else:
            first = session.prime(p[0])
            status = session.last_stats["status"]
        seed = now() - start
        if any(status) or geometry(p[0], first) != ids[0]:
            raise ValueError("incorrect seed or unexpected recovery")
        calls = []
        for size in lengths(width, extended):
            x = p[1 : size + 1]
            result, stats = service(session, route, x, w, width)
            found = [geometry(q, m) for q, m in zip(x, result, strict=True)]
            if found != ids[1 : size + 1]:
                raise ValueError("incorrect geometry or order")
            calls.append(dict(geometry=fingerprint(found), **stats))
            del result
        start = now()
    closed = now() - start
    return dict(
        route=route,
        open_ns=opened,
        seed_ns=seed,
        close_ns=closed,
        seed_status=status,
        calls=calls,
        device=getattr(session, "device_bytes", 0),
        pinned=getattr(session, "pinned_bytes", 0),
    )


def run(directory, path, weighted, extended):
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("run with four admitted CPU cores")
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
    ids = ref["frames"]
    if extended:
        # Return along the same path. Reuse the independent per-frame
        # references, including the original starting point at the end.
        xyz = np.concatenate((xyz, xyz[-2::-1]))
        ids = ids + ids[-2::-1]
    devices, programs = load(directory, ["b5"])
    lib = devices["b5"].path
    with Session(lib, n, weights=w) as warm:
        if geometry(xyz[0], warm.update(xyz[0])) != ref["frames"][0]:
            raise ValueError("warmup mismatch")
    trials = []
    try:
        for order in orders(ROUTES):
            for route in order:
                os.sched_setaffinity(0, {min(mask)} if route == "gpu" else mask)
                trials.append(trial(lib, route, xyz, w, ids, extended))
    finally:
        os.sched_setaffinity(0, mask)
    print(
        json.dumps(
            dict(
                input=ref["input"],
                n=n,
                weighted=weighted,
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
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.input, args.weighted, args.extended)
