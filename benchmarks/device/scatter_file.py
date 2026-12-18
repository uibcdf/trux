"""Check a stream in the site's original file order, including the first four."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .collect import Collector
from .exclusion import readback
from .live_bench import sequence
from .scatter import plan
from .scatter_audit import AUDIT, measure
from .stream import Session
from .sustain_bench import check_mesh
from .whole import load, orders

LIVE = ("round", "rotate")
FILE = ("random", "rotate")


def shuffled(n):
    ids = np.arange(n, dtype="u2")
    np.random.default_rng(71832).shuffle(ids[4:])
    return ids


def work(devices, x, weights, p, ids, ref):
    if len(x) != 7232:
        raise ValueError("file-order work control requires 5CNA")
    result = {}
    for name, order in (
        ("input", None),
        ("random", shuffled(len(x))),
        ("rotate", plan(x)),
    ):
        device = devices["audit_round" if order is None else "audit_rotate"]
        readback(device, "drain_scans", 3, "u8")
        (cells, hidden), t = measure(device, x, weights, "mixed", order)
        count, size, _ = map(int, readback(device, "drain_scans", 3, "u8"))
        if check_mesh(p, (ids[cells], np.sort(ids[hidden]))) != ref["frames"][0]:
            raise ValueError("incorrect seed in file order")
        result[name] = dict(scans=count, slots=size, **t)
    return result


def run(directory, path, audit):
    devices, programs = load(directory, AUDIT if audit else LIVE[1:])
    copy = Collector(directory / "collect.so")
    if not audit:
        programs["collect"] = copy.digest
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for weighted in (True, False):
        ref, p, w = sequence(path, weighted)
        n = ref["n"]
        # Invert molecular() and check the reconstruction directly against the file.
        ids = np.argsort(
            np.random.default_rng(71832).choice(n, size=n, replace=False)
        ).astype("i4")
        x = np.ascontiguousarray(p[:9, ids])
        weights = None if w is None else w[ids]
        with np.load(path, allow_pickle=False) as f:
            raw = f["points"].astype("f8")
            np.testing.assert_array_equal(x[0], raw if weighted else raw * 0.1)
            if weighted:
                np.testing.assert_array_equal(
                    weights, (f["radii"].astype("f8") + 1.4) ** 2
                )
        if audit:
            result = work(devices, x[0], weights, p[0], ids, ref)
            print(
                json.dumps(
                    dict(
                        programs=programs,
                        native=ref["native"],
                        n=n,
                        weighted=True,
                        input_digest=ref["input_digest"],
                        geometry=ref["frames"][0],
                        results=result,
                    )
                )
            )
            return
        # Exclude device initialization and bring clocks up before either schedule.
        with Session(
            devices["rotate"].path,
            n,
            weights=weights,
            collect=copy,
            reuse_candidates=True,
            site_order=shuffled(n),
        ) as warm:
            for _ in range(12):
                cells, hidden = warm.update(x[0])
                if warm.last_stats[0, 0]:
                    raise ValueError("warmup recovery")
            if check_mesh(p[0], (ids[cells], np.sort(ids[hidden]))) != ref["frames"][0]:
                raise ValueError("wrong warmup geometry")
        runs = []
        for group in orders(FILE):
            for name in group:
                elapsed, stats, meshes = [], [], []
                start = now()
                with Session(
                    devices["rotate"].path,
                    n,
                    weights=weights,
                    reuse_candidates=True,
                    collect=copy,
                    site_order=plan(x[0]) if name == "rotate" else shuffled(n),
                ) as session:
                    opened = now()
                    for frame in x:
                        begin = now()
                        meshes.append(session.update(frame))
                        elapsed.append(now() - begin)
                        stats.append(session.last_stats[0].tolist())
                total = now() - start
                for i, (cells, hidden) in enumerate(meshes):
                    if (
                        check_mesh(p[i], (ids[cells], np.sort(ids[hidden])))
                        != ref["frames"][i]
                    ):
                        raise ValueError("incorrect file-order output")
                runs.append(
                    dict(
                        variant=name,
                        open_ns=opened - start,
                        ns=elapsed,
                        status=stats,
                        total_ns=total,
                    )
                )
        print(
            json.dumps(
                dict(
                    programs=programs,
                    native=ref["native"],
                    n=n,
                    weighted=weighted,
                    input_digest=ref["input_digest"],
                    geometry=ref["frames"][:9],
                    runs=runs,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.input, args.audit)
