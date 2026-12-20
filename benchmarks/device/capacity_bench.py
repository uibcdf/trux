"""Measure live calls with the same workspace and different transfer reservations."""

import argparse
import json
import os
from itertools import permutations, product
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .balance_bench import WIDTH
from .collect import Collector
from .finish_bench import WIDTHS, groups
from .group_bench import clock_reader, schedule
from .live_bench import sequence
from .scatter import NativePlan
from .stream import Session
from .sustain_bench import check_mesh, timed, verify
from .whole import load

LAYOUTS = ("eager", "sync", "single")
CONFIGS = tuple(product(("gpu", "fixed"), ("eager", "deferred")))


def options(n, layout):
    return dict(
        frames=1 if layout == "single" else WIDTH[n],
        buffers=2 if layout == "eager" else 0,
    )


def trial(library, layout, p, w, mode, copy, plan):
    n = p.shape[1]
    working = p[0].copy()
    outputs, times, counters = [], [], []
    start = now()
    ids = plan(working)
    planned = now()
    with Session(
        library,
        n,
        weights=w,
        mode=mode,
        reuse_candidates=True,
        collect=copy,
        site_order=ids,
        **options(n, layout),
    ) as session:
        opened = now()
        outputs.append(session.update(working))
        seeded = now()
        counters.append(session.last_stats[0].tolist())
        for frame in p[1:]:
            np.copyto(working, frame)
            begin = now()
            outputs.append(session.update(working))
            times.append(now() - begin)
            counters.append(session.last_stats[0].tolist())
        served = now()
    closed = now()
    return dict(
        layout=layout,
        variant="rotate",
        order_ns=planned - start,
        open_ns=opened - start,
        seed_ns=seeded - opened,
        service_ns=served - seeded,
        close_ns=closed - served,
        total_ns=closed - start,
        ns=times,
        counters=counters,
        device=session.device_bytes,
        pinned=session.pinned_bytes,
    ), outputs


def run(directory, source, mode, weighted):
    ref, p, w = sequence(source, weighted)
    devices, programs = load(directory, ["rotate"])
    copy = Collector(directory / "collect.so")
    plan = NativePlan(directory / "planner.so")
    programs.update(collect=copy.digest, planner=plan.digest)
    library = devices["rotate"].path
    mask = os.sched_getaffinity(0)
    os.sched_setaffinity(0, {min(mask)})
    read, close = clock_reader()
    trials = []
    try:
        with Session(
            library,
            len(p[0]),
            mode=mode,
            weights=w,
            site_order=plan(p[0]),
            reuse_candidates=True,
        ) as warm:
            for _ in range(12):
                seed = warm.update(p[0])
            if check_mesh(p[0], seed) != ref["frames"][0]:
                raise ValueError("warmup mesh mismatch")
        for order in permutations(LAYOUTS):
            for layout in order:
                clock = read()
                t, outputs = trial(library, layout, p, w, mode, copy, plan)
                t["sm_mhz"] = [clock, read()]
                if [check_mesh(x, m) for x, m in zip(p, outputs, strict=True)] != ref[
                    "frames"
                ]:
                    raise ValueError("changed live geometry")
                trials.append(t)
                del outputs
    finally:
        close()
        os.sched_setaffinity(0, mask)
    print(
        json.dumps(
            dict(
                input=ref["input"],
                n=ref["n"],
                weighted=weighted,
                mode=mode,
                input_digest=ref["input_digest"],
                native=ref["native"],
                programs=programs,
                frames=ref["frames"],
                trials=trials,
            )
        ),
        flush=True,
    )


def interleaved(directory, source, mode, weighted):
    ref, p, w = sequence(source, weighted)
    n = ref["n"]
    devices, programs = load(directory, ["batch"])
    library = devices["batch"].path
    copy = Collector(directory / "collect.so")
    plan = NativePlan(directory / "planner.so")
    programs.update(collect=copy.digest, planner=plan.digest)
    path = groups(n)
    chunks = [np.ascontiguousarray(p[g]) for g in path]
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("need four available cores for the fixed hybrid split")
    read, close = clock_reader()
    trials = []
    try:
        with Session(library, n, mode=mode, weights=w, site_order=plan(p[0])) as warm:
            for _ in range(12):
                seed = warm.update(p[0])
            if check_mesh(p[0], seed) != ref["frames"][0]:
                raise ValueError("warmup mesh mismatch")
        for route, layout in schedule(CONFIGS, False, mode == "double"):
            try:
                os.sched_setaffinity(0, {min(mask)} if route == "gpu" else mask)
                clock = read()
                t, first, out = timed(
                    library,
                    chunks,
                    p[0],
                    w,
                    route,
                    width=WIDTHS[n],
                    mode=mode,
                    compact=True,
                    collect=copy,
                    planner=plan,
                    defer_buffers=layout == "deferred",
                )
                t.update(layout=layout, sm_mhz=[clock, read()])
            finally:
                os.sched_setaffinity(0, mask)
            verify(t, first, out, p, chunks, ref["frames"], path)
            trials.append(t)
            del first, out
    finally:
        close()
    print(
        json.dumps(
            dict(
                input=ref["input"],
                n=n,
                weighted=weighted,
                mode=mode,
                input_digest=ref["input_digest"],
                native=ref["native"],
                programs=programs,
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
    parser.add_argument("--interleaved", action="store_true")
    args = parser.parse_args()
    bench = interleaved if args.interleaved else run
    bench(args.directory, args.input, args.mode, args.weighted)
