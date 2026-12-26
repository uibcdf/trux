"""Run ten uninterrupted calls and verify all retained meshes after close."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import trux as trx

from .adaptive import AdaptiveSession
from .balance import BalancedSession
from .balance_bench import WIDTH, fingerprint, service
from .chunk_inputs import generate, geometry
from .hybrid import HybridSession
from .overlap import OverlapSession
from .resident_report import rows
from .rounds import ROUND_SESSIONS
from .steady import resize_pool
from .stream import Session
from .sustain import RateSession, SustainedSession, WorkerSession
from .whole import load, orders

ROUTES = ("gpu", "balanced", "sustained")


def schedule(reverse):
    for group in orders(ROUTES):
        yield from (group[::-1] if reverse else group)


def lengths(width):
    return [4 * width, *([8 * width] * 8), 4 * width]


def indices(width):
    """Walk forward then backward repeatedly, turning at each end."""
    stop = 4 * width
    forward = list(range(1, stop + 1))
    backward = list(range(stop - 1, -1, -1))
    return [forward, *([backward + forward] * 8), backward]


def live(session, frame, route):
    start = now()
    mesh = session.update(frame)
    elapsed = now() - start
    status = (
        session.last_stats[:, 0].tolist()
        if route == "gpu"
        else session.last_stats["status"]
    )
    if status != [0]:
        raise ValueError("unexpected live recovery")
    return [mesh], dict(ns=elapsed, host=0, device=1, workers=0, status=status)


class SharedPool:
    """Limit only benchmark workers to a subset of the available cores."""

    def __init__(self, pool, cores):
        self.pool = pool
        self.cores = cores

    def _run(self, fn, args):
        previous = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, self.cores)
            if os.sched_getaffinity(0) != self.cores:
                raise RuntimeError("worker affinity mismatch")
            return fn(*args)
        finally:
            os.sched_setaffinity(0, previous)

    def submit(self, fn, *args):
        return self.pool.submit(self._run, fn, args)


@contextmanager
def separate_cores(session):
    """Restrict only this caller and its geometry tasks during one chunk."""
    original = os.sched_getaffinity(0)
    if len(original) != 4:
        raise ValueError("expected four available cores")
    service_cpu, *workers = sorted(original)
    pool = session._pool
    try:
        session._pool = SharedPool(pool, set(workers))
        os.sched_setaffinity(0, {service_cpu})
        if os.sched_getaffinity(0) != {service_cpu}:
            raise RuntimeError("service affinity mismatch")
        yield service_cpu, workers
    finally:
        session._pool = pool
        os.sched_setaffinity(0, original)
    if os.sched_getaffinity(0) != original:
        raise RuntimeError("failed to restore caller affinity")


def separate_service(session, route, x, weights, width):
    start = now()
    with separate_cores(session) as (service_cpu, workers):
        result, stats = service(session, route, x, weights, width)
    stats.update(service_cpu=service_cpu, worker_cpus=workers, ns=now() - start)
    return result, stats


def timed(
    lib,
    chunks,
    seed,
    w,
    route,
    *,
    collect=None,
    width=None,
    mode="mixed",
    compact=False,
    budgets=None,
    shared=False,
    planner=None,
    defer_buffers=False,
):
    recorded = route
    route = route.removeprefix("separate_")
    separate = recorded != route
    if separate and (shared or route not in ROUND_SESSIONS or budgets is None):
        raise ValueError("separate service needs an explicit CPU budget")
    n = len(seed)
    width = WIDTH[n] if width is None else width
    options = dict(
        frames=width,
        weights=w,
        mode=mode,
        buffers=2,
        reuse_candidates=True,
        collect=collect,
        compact=compact,
    )
    if defer_buffers:
        options["defer_buffers"] = True
    calls, outputs, allocations = [], [], []
    start = now()
    if planner is not None:
        options["site_order"] = planner(seed)
        order_ns = now() - start
    if route == "gpu":
        session = Session(lib, n, **options)
    else:
        cls = {
            "sustained": SustainedSession,
            "balanced": BalancedSession,
            "fixed": HybridSession,
            "workers": WorkerSession,
            "rate": RateSession,
            **ROUND_SESSIONS,
            "adaptive": AdaptiveSession,
            "overlap": OverlapSession,
        }[route]
        session = cls(lib, n, workers=3, **options)
    with session:
        opened = now()
        initial_allocation = [session.device_bytes, session.pinned_bytes]
        if route == "gpu":
            first = session.update(seed)
            status = session.last_stats[:, 0].tolist()
        else:
            first = session.prime(seed)
            status = session.last_stats["status"]
        primed = now()
        cores = sorted(os.sched_getaffinity(0))[1:] if shared and route != "gpu" else []
        current = 3
        for i, x in enumerate(chunks):
            if budgets is not None:
                requested = budgets[i]
                change = now()
                if route in ROUND_SESSIONS:
                    session.set_workers(requested)
                elif (
                    route in ("rate", "adaptive", "overlap")
                    and not shared
                    and requested != current
                ):
                    # Only the harness knows the real executor limit.
                    with session._lock:
                        resize_pool(session, requested)
                if cores:
                    pool = session._pool
                    session._pool = SharedPool(pool, set(cores[:requested]))
                change_ns = now() - change
                current = requested
            try:
                if len(x) == 1:
                    result, stats = live(session, x[0], route)
                elif separate:
                    result, stats = separate_service(session, route, x, w, width)
                else:
                    result, stats = service(
                        session, route, x, w, 3 if route == "fixed" else width
                    )
            finally:
                if cores:
                    session._pool = pool
            if budgets is not None:
                stats.update(budget=requested, change_ns=change_ns)
                stats["ns"] += change_ns
            outputs.append(result)
            calls.append(stats)
            allocations.append([session.device_bytes, session.pinned_bytes])
        served = now()
    closed = now()
    if any(status):
        raise ValueError("unexpected seed recovery")
    return (
        dict(
            route=recorded,
            **({"order_ns": order_ns} if planner is not None else {}),
            open_ns=opened - start,
            seed_ns=primed - opened,
            service_ns=served - primed,
            close_ns=closed - served,
            ns=closed - start,
            seed_status=status,
            calls=calls,
            allocations=[initial_allocation, *allocations],
            device=session.device_bytes,
            pinned=session.pinned_bytes,
        ),
        first,
        outputs,
    )


def check_mesh(points, mesh):
    cells, hidden = mesh
    if (
        cells.ndim != 2
        or cells.shape[1] != 4
        or cells.min() < 0
        or cells.max() >= len(points)
    ):
        raise ValueError("invalid cell indices")
    return geometry(points, (cells, hidden))


def verify(trial, first, outputs, xyz, chunks, ids, groups):
    if check_mesh(xyz[0], first) != ids[0]:
        raise ValueError("incorrect seed")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for x, out, sample, order in zip(
            chunks, outputs, trial["calls"], groups, strict=True
        ):
            if len(x) != len(out):
                raise ValueError("incomplete chunk")
            found = list(pool.map(check_mesh, x, out))
            if found != [ids[i] for i in order]:
                raise ValueError("incorrect mesh or order after close")
            sample["geometry"] = fingerprint(found)


def run(directory, path, weighted, reverse):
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
    groups = indices(WIDTH[n])
    # Only three distinct buffers are needed. The repeated chunks are
    # identical and all inputs stay fixed through verification.
    middle = np.ascontiguousarray(xyz[groups[1]])
    chunks = [xyz[1:], *([middle] * 8), np.ascontiguousarray(xyz[-2::-1])]
    for order, x in zip(groups, chunks, strict=True):
        if not np.array_equal(x, xyz[order]):
            raise ValueError("incorrect path")
    devices, programs = load(directory, ["b5"])
    lib = devices["b5"].path
    with Session(lib, n, weights=w) as warm:
        if check_mesh(xyz[0], warm.update(xyz[0])) != ref["frames"][0]:
            raise ValueError("warmup mismatch")
    trials = []
    for route in schedule(reverse):
        try:
            os.sched_setaffinity(0, {min(mask)} if route == "gpu" else mask)
            t, first, out = timed(lib, chunks, xyz[0], w, route)
        finally:
            os.sched_setaffinity(0, mask)
        verify(t, first, out, xyz, chunks, ref["frames"], groups)
        trials.append(t)
        del first, out
    print(
        json.dumps(
            dict(
                input=ref["input"],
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
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.input, args.weighted, args.reverse)
