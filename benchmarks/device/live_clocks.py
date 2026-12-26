"""Separate diagnostic CUDA events from uninstrumented single-frame timings."""

import argparse
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .balance_bench import WIDTH
from .collect import Collector
from .live_bench import sequence
from .stream import Session
from .sustain_bench import check_mesh
from .whole import load

BUILDS = ("clock_s256", "clock_pack")
STAGES = (
    "input",
    "candidates",
    "prefix",
    "election",
    "middle",
    "late",
    "pack",
    "return",
)


def check(code):
    if code:
        raise RuntimeError(f"CUDA timing status {code}")


def measure(device, p, w, ids, collector):
    lib = ct.CDLL(str(device.path))
    lib.live_read.argtypes = [ct.c_void_p]
    lib.live_clocks.argtypes = [ct.c_int]
    offsets = np.empty((len(p) - 1, len(STAGES)), dtype="f4")
    data, wall = [], []
    with Session(
        device.path,
        len(w),
        frames=WIDTH[len(w)],
        weights=w,
        buffers=2,
        reuse_candidates=True,
        collect=collector,
    ) as session:
        check(lib.live_clocks(1))
        try:
            data.append(session.update(p[0]))
            for frame, row in zip(p[1:], offsets, strict=True):
                start = now()
                item = session.update(frame)
                wall.append(now() - start)
                check(lib.live_read(row.ctypes.data))
                if session.last_stats[0, 0]:
                    raise ValueError("unexpected recovery")
                data.append(item)
        finally:
            check(lib.live_clocks(0))
    if [check_mesh(x, y) for x, y in zip(p, data, strict=True)] != ids:
        raise ValueError("incorrect diagnostic mesh")
    return dict(ns=wall, offsets_ms=offsets.tolist())


def run(directory, path, builds=BUILDS):
    ref, p, w = sequence(path, True)
    devices, programs = load(directory, builds)
    collect = Collector(directory / "collect.so")
    programs["collect"] = collect.digest
    ids = ref["frames"]
    trials = []
    for name in (*builds, *builds[::-1]):
        trials.append(dict(name=name, **measure(devices[name], p, w, ids, collect)))
    print(
        json.dumps(
            dict(
                input=path.name,
                n=ref["n"],
                input_digest=ref["input_digest"],
                native=ref["native"],
                programs=programs,
                frames=ids,
                stages=STAGES,
                trials=trials,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--builds", nargs=2, default=BUILDS)
    args = parser.parse_args()
    run(args.directory, args.input, args.builds)
