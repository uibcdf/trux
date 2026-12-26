"""Measure matching CPU requests under one, two or four admitted cores."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter_ns as now

import trux as trx

from .balance_bench import fingerprint
from .finish_bench import groups
from .live_bench import sequence
from .resident import OUTPUTS, cpu
from .sustain_bench import check_mesh
from .whole import orders

ROUTES = ("one", "pair", "cpu2", "cpu4")


def process(p, w, route, pool):
    if pool is not None and len(p) > 1:
        return list(pool.map(partial(trx._native._host_frame, weights=w), p))
    if route == "pair" and len(p) > 1:
        result = []
        for i in range(0, len(p) - 1, 2):
            pair = trx.triangulate_pair(p[i], p[i + 1], weights=w, outputs=OUTPUTS)
            result.extend((m.simplices, m.hidden) for m in pair)
        if len(p) % 2:
            result.append(cpu(p[-1], w))
        return result
    return [cpu(x, w) for x in p]


def trial(p, w, chunks, route):
    start = now()
    workers = {"cpu2": 2, "cpu4": 4}.get(route)
    workload = ThreadPoolExecutor(max_workers=workers) if workers else nullcontext()
    calls, results = [], []
    with workload as pool:
        opened = now()
        seed = cpu(p[0], w)
        seeded = now()
        for chunk in chunks:
            begin = now()
            results.append(process(chunk, w, route, pool))
            calls.append(now() - begin)
        served = now()
    closed = now()
    return (
        dict(
            route=route,
            open_ns=opened - start,
            seed_ns=seeded - opened,
            ns=closed - start,
            close_ns=closed - served,
            calls=calls,
        ),
        seed,
        results,
    )


def run(source):
    ref, p, w = sequence(source, True)
    n = ref["n"]
    path = groups(n)
    chunks = [p[g] for g in path]
    mask = sorted(os.sched_getaffinity(0))
    if len(mask) != 4:
        raise ValueError("need four available physical cores")
    trials = []
    for order in orders(ROUTES):
        for route in order:
            workers = {"one": 1, "pair": 2, "cpu2": 2, "cpu4": 4}[route]
            os.sched_setaffinity(0, mask[:workers])
            try:
                t, seed, results = trial(p, w, chunks, route)
            finally:
                os.sched_setaffinity(0, mask)
            t["workers"] = workers
            if check_mesh(p[0], seed) != ref["frames"][0]:
                raise ValueError("incorrect CPU seed")
            geometry = []
            for chunk, g, out in zip(chunks, path, results, strict=True):
                found = [check_mesh(x, m) for x, m in zip(chunk, out, strict=True)]
                if found != [ref["frames"][i] for i in g]:
                    raise ValueError("changed CPU geometry")
                geometry.append(fingerprint(found))
            t["geometry"] = geometry
            trials.append(t)
            del seed, results
    print(
        json.dumps(
            dict(
                input=ref["input"],
                n=n,
                weighted=True,
                input_digest=ref["input_digest"],
                native=ref["native"],
                cpu_mask=mask,
                trials=trials,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    run(parser.parse_args().input)
