"""Compare host planning in isolation and on short streams of CUDA calls."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .balance_bench import WIDTH
from .collect import Collector
from .finish_bench import PLANNERS
from .live_bench import sequence, timed
from .scatter import NativePlan, plan
from .stream import Session
from .sustain_bench import check_mesh
from .whole import load, orders


def paired(seed, rust, reverse):
    times, ids = {}, {}
    for name in PLANNERS[::-1] if reverse else PLANNERS:
        fn = rust if name == "rust" else plan
        start = now()
        ids[name] = fn(seed)
        times[name] = now() - start
    np.testing.assert_array_equal(ids["rust"], ids["numpy"], strict=True)
    return times, ids["rust"]


def host(path, rust):
    for weighted in (True, False):
        ref, p, _ = sequence(path, weighted)
        for bits in (32, 64):
            data = p.astype(f"f{bits // 8}", copy=False)
            records, hashes = [], []
            for i, seed in enumerate(data):
                times, ids = paired(seed, rust, bool(i % 2))
                records.append(times)
                hashes.append(
                    hashlib.sha256(ids.astype("<u2", copy=False).tobytes()).hexdigest()
                )
            print(
                json.dumps(
                    dict(
                        n=ref["n"],
                        native=ref["native"],
                        input_digest=ref["input_digest"],
                        programs={"planner": rust.digest},
                        weighted=weighted,
                        bits=bits,
                        orders=hashes,
                        ns=records,
                    )
                ),
                flush=True,
            )


def live(directory, path, rust):
    devices, programs = load(directory, ["rotate"])
    library = devices["rotate"].path
    copy = Collector(directory / "collect.so")
    programs.update(collect=copy.digest, planner=rust.digest)
    for weighted in (True, False):
        ref, p, w = sequence(path, weighted)
        n = ref["n"]
        p = p[:4]
        for mode in ("mixed", "double"):
            _, ids = paired(p[0], rust, False)
            with Session(
                library,
                n,
                weights=w,
                mode=mode,
                collect=copy,
                reuse_candidates=True,
                site_order=ids,
            ) as warm:
                for _ in range(12):
                    mesh = warm.update(p[0])
                    if warm.last_stats[0, 0]:
                        raise ValueError("warmup recovery")
                if check_mesh(p[0], mesh) != ref["frames"][0]:
                    raise ValueError("warmup mismatch")
            trials = []
            for group in list(orders(PLANNERS)) * 2:
                for name in group:
                    t, outputs = timed(
                        library,
                        "rotate",
                        p,
                        w,
                        mode,
                        WIDTH[n],
                        copy,
                        planner=rust if name == "rust" else plan,
                    )
                    if [
                        check_mesh(x, m) for x, m in zip(p, outputs, strict=True)
                    ] != ref["frames"][:4]:
                        raise ValueError("changed live mesh")
                    t["planner"] = name
                    trials.append(t)
                    del outputs
            print(
                json.dumps(
                    dict(
                        n=n,
                        weighted=weighted,
                        mode=mode,
                        programs=programs,
                        native=ref["native"],
                        input_digest=ref["input_digest"],
                        frames=ref["frames"][:4],
                        trials=trials,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    planner = NativePlan(args.directory / "planner.so")
    if args.live:
        live(args.directory, args.input, planner)
    else:
        host(args.input, planner)
