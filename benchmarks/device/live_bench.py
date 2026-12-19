"""Time one ready frame at a time, then validate every retained result."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import trux as trx

from .balance_bench import WIDTH
from .chunk_inputs import generate
from .collect import Collector
from .resident_report import rows
from .scatter import plan
from .stream import Session
from .sustain_bench import check_mesh
from .whole import load, orders

SCREEN = ("s256", "pack", "e2048", "e1024", "w4096", "w6144", "pinned")


def timed(lib, variant, p, w, mode, width, collector, *, planner=plan):
    """Hold the same input address through all updates in a session."""
    frame = p[0].copy()
    chunk = frame[None]
    pinned = variant == "pinned"
    outputs, times, counters = [], [], []
    start = now()
    ids = planner(frame) if variant == "rotate" else None
    planned = now() if ids is not None else start
    with Session(
        lib,
        len(frame),
        frames=width,
        weights=w,
        mode=mode,
        buffers=2,
        reuse_candidates=True,
        collect=collector,
        site_order=ids,
    ) as session:
        opened = now()
        outputs.append(session.update(frame))
        seeded = now()
        counters.append(session.last_stats[0].tolist())
        for x in p[1:]:
            np.copyto(frame, x)
            begin = now()
            mesh = session.sequence(chunk)[0] if pinned else session.update(frame)
            times.append(now() - begin)
            outputs.append(mesh)
            counters.append(session.last_stats[0].tolist())
        served = now()
    closed = now()
    frame.fill(np.nan)
    if any(s[0] for s in counters):
        raise ValueError("unexpected recovery")
    return dict(
        variant=variant,
        **({"order_ns": planned - start} if ids is not None else {}),
        open_ns=opened - start,
        seed_ns=seeded - opened,
        service_ns=served - seeded,
        close_ns=closed - served,
        total_ns=closed - start,
        device=session.device_bytes,
        pinned=session.pinned_bytes,
        counters=counters,
        ns=times,
    ), outputs


def sequence(path, weighted):
    (ref,) = (
        r
        for r in rows("chunk_inputs")
        if r["input"] == path.name and r["weighted"] == weighted
    )
    p, w, digest = generate(path, ref["n"], weighted)
    if (
        digest != ref["input_digest"]
        or trx.provider_info().native_sha256 != ref["native"]
    ):
        raise ValueError("wrong input or CPU build")
    return ref, p, w


def run(args):
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("need four cores for post-run checks")
    ref, p, w = sequence(args.input, args.weighted)
    n = ref["n"]
    if args.screen:
        p = p[:7]
    variants = SCREEN if args.screen else tuple(args.builds)
    names = [k for k in variants if k != "pinned"]
    devices, programs = load(args.directory, names)
    collect = Collector(args.directory / "collect.so")
    programs["collect"] = collect.digest
    for name, device in devices.items():
        with Session(
            device.path,
            n,
            weights=w,
            mode=args.mode,
            collect=collect,
            site_order=plan(p[0]) if name == "rotate" else None,
        ) as warm:
            if check_mesh(p[0], warm.update(p[0])) != ref["frames"][0]:
                raise ValueError("warmup mismatch")
    ids = ref["frames"][: len(p)]
    trials = []
    for order in orders(variants):
        for name in order[::-1] if args.reverse else order:
            lib = devices["pack" if name == "pinned" else name].path
            try:
                os.sched_setaffinity(0, {min(mask)})
                trial, outputs = timed(lib, name, p, w, args.mode, WIDTH[n], collect)
            finally:
                os.sched_setaffinity(0, mask)
            with ThreadPoolExecutor(max_workers=4) as pool:
                checks = list(pool.map(check_mesh, p, outputs))
            if checks != ids or len(outputs) != len(p):
                raise ValueError("wrong output or frame order")
            trials.append(trial)
            del outputs
    print(
        json.dumps(
            dict(
                input=args.input.name,
                n=n,
                weighted=args.weighted,
                mode=args.mode,
                native=ref["native"],
                input_digest=ref["input_digest"],
                programs=programs,
                frames=ids,
                reverse=args.reverse,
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
    parser.add_argument("--mode", choices=("mixed", "double"), default="mixed")
    parser.add_argument("--reverse", action="store_true")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--builds", nargs="+")
    choice.add_argument("--screen", action="store_true")
    run(parser.parse_args())
