"""Measure resident CUDA sessions on unchanged molecular dynamics frames."""

import argparse
import json
import os
from itertools import product
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import trux as trx

from .capacity_cpu import trial as cpu_trial
from .chunk_inputs import geometry
from .collect import Collector
from .hybrid import HybridSession
from .scatter import NativePlan
from .stream import Session
from .trajectory_inputs import SOURCES, inputs
from .whole import load, orders

WIDTH = 4
LIVE = ("eager", "direct")
COMBINED = tuple(product(("gpu", "fixed"), ("eager", "deferred")))
REPEATS = 2


def groups(length):
    cut = 3 + (length - 4) // 2
    return [
        [1],
        [2],
        list(range(3, cut)),
        list(range(cut, length - 1)),
        [length - 1],
    ]


def measure(library, p, w, chunks, mode, route, layout, plan, copy, *, reuse=True):
    live = route == "live"
    frames = 1 if live and layout != "eager" else WIDTH
    depth = 0 if live and layout != "eager" else 2
    options = dict(
        frames=frames,
        mode=mode,
        weights=w,
        buffers=depth,
        compact=not live,
        collect=copy,
        reuse_candidates=reuse,
        defer_buffers=layout == "deferred",
    )
    calls, outputs, footprint = [], [], []
    start = now()
    options["site_order"] = plan(p[0])
    planned = now()
    s = (
        HybridSession(library, len(p[0]), workers=3, **options)
        if route == "fixed"
        else Session(library, len(p[0]), **options)
    )
    with s:
        opened = now()
        seed = s.update(p[0])
        seeded = now()

        def stats():
            return (
                s.last_stats["status"]
                if route == "fixed"
                else s.last_stats[:, 0].tolist()
            )

        seed_status = stats()
        footprint.append([s.device_bytes, s.pinned_bytes])
        for chunk in chunks:
            begin = now()
            host = 0
            if len(chunk) == 1:
                result = [s.update(chunk[0])]
            elif route == "fixed":
                host = 3
                result = s.sequence(chunk, host_frames=host)
            else:
                result = s.sequence(chunk)
            elapsed = now() - begin
            calls.append(dict(ns=elapsed, host=host, status=stats()))
            outputs.append(result)
            footprint.append([s.device_bytes, s.pinned_bytes])
        served = now()
    closed = now()
    return (
        dict(
            route=route,
            layout=layout,
            order_ns=planned - start,
            open_ns=opened - start,
            seed_ns=seeded - opened,
            service_ns=served - seeded,
            close_ns=closed - served,
            total_ns=closed - start,
            seed_status=seed_status,
            calls=calls,
            allocation=footprint,
        ),
        seed,
        outputs,
    )


def validate(seed, outputs, p, path, frames):
    if geometry(p[0].astype("f8", copy=False), seed) != frames[0]:
        raise ValueError("seed geometry changed")
    for mesh, indices in zip(outputs, path, strict=True):
        found = [
            geometry(p[i].astype("f8", copy=False), m)
            for i, m in zip(indices, mesh, strict=True)
        ]
        if found != [frames[i] for i in indices]:
            raise ValueError("trajectory geometry changed")


def gpu_run(directory, p, w, mode, plan, copy, route, frames, devices, mask):
    trials = []
    configs = (
        tuple(("live", layout) for layout in LIVE) if route == "live" else COMBINED
    )
    name = "rotate" if route == "live" else "batch"
    library = devices[name].path
    path = [[i] for i in range(1, len(p))] if route == "live" else groups(len(p))
    chunks = [p[g] for g in path]
    try:
        os.sched_setaffinity(0, {min(mask)})
        with Session(
            library,
            len(p[0]),
            weights=w,
            mode=mode,
            site_order=plan(p[0]),
            collect=copy,
        ) as warm:
            for _ in range(12):
                warm.update(p[0])
        turns = list(orders(configs))
        for repeat in range(REPEATS if route == "live" else 1):
            for group in turns:
                for kind, layout in group[::-1] if repeat else group:
                    os.sched_setaffinity(0, mask if kind == "fixed" else {min(mask)})
                    t, seed, out = measure(
                        library, p, w, chunks, mode, kind, layout, plan, copy
                    )
                    os.sched_setaffinity(0, mask)
                    validate(seed, out, p, path, frames)
                    trials.append(t)
                    del seed, out
    finally:
        os.sched_setaffinity(0, mask)
    return trials


def cpu_run(p, w, frames, mask):
    path = groups(len(p))
    chunks = [p[g] for g in path]
    trials = []
    for order in (("one", "cpu4"), ("cpu4", "one")):
        for name in order:
            try:
                os.sched_setaffinity(0, mask if name == "cpu4" else {min(mask)})
                t, seed, out = cpu_trial(p, w, chunks, name)
            finally:
                os.sched_setaffinity(0, mask)
            validate(seed, out, p, path, frames)
            trials.append(t)
    return trials


def run(directory, arrays, source, refs, study):
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("need four available cores")
    programs = {}
    if study != "cpu":
        devices, programs = load(directory, ["rotate" if study == "live" else "batch"])
        copy = Collector(directory / "collect.so")
        plan = NativePlan(directory / "planner.so")
        programs.update(collect=copy.digest, planner=plan.digest)
    with np.load(arrays / f"{source}.npz", allow_pickle=False) as packet:
        metadata = json.loads(str(packet["metadata"]))
        for ref in refs:
            mode, weighted = ref["mode"], ref["weighted"]
            if ref["name"] != source or (study == "cpu" and mode != "mixed"):
                continue
            p, w, digest = inputs(packet, weighted, mode)
            if (
                any(v != ref[k] for k, v in metadata.items())
                or digest != ref["input_digest"]
                or ref["native"] != trx.provider_info().native_sha256
                or ref["errors"]
            ):
                raise ValueError("trajectory or CPU reference changed")
            if study == "cpu":
                samples = cpu_run(p, w, ref["frames"], mask)
            else:
                samples = gpu_run(
                    directory,
                    p,
                    w,
                    mode,
                    plan,
                    copy,
                    study,
                    ref["frames"],
                    devices,
                    mask,
                )
            print(
                json.dumps(
                    dict(
                        name=source,
                        n=ref["n"],
                        count=len(p),
                        modes=mode,
                        weighted=weighted,
                        input_digest=digest,
                        native=ref["native"],
                        programs=programs,
                        study=study,
                        cpu_mask=sorted(mask),
                        frames=ref["frames"],
                        trials=samples,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("arrays", type=Path)
    parser.add_argument("refs", type=Path)
    parser.add_argument("source", choices=tuple(SOURCES))
    parser.add_argument("study", choices=("live", "combined", "cpu"))
    args = parser.parse_args()
    refs = list(map(json.loads, args.refs.read_text().splitlines()))
    run(args.directory, args.arrays, args.source, refs, args.study)
