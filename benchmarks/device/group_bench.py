"""Compare repeated group sizes with a constant share of CPU geometry."""

import argparse
import ctypes as ct
import json
import os
from itertools import cycle, islice
from pathlib import Path

import numpy as np
import trux as trx

from .balance_bench import WIDTH
from .chunk_inputs import generate
from .collect import Collector
from .resident_report import rows
from .rounds import ROUND_SESSIONS
from .stream import Session
from .sustain_bench import check_mesh, timed, verify
from .whole import load, orders


def groups(n, screen):
    end = 4 * WIDTH[n]
    path = cycle([*range(1, end + 1), *range(end - 1, -1, -1)])
    sizes = (2 * end,) if screen else (2 * end + 1, 2 * end - 1)
    return [list(islice(path, count)) for count in sizes]


def layout(widths, screen):
    if min(widths) < 3:
        raise ValueError("a CPU suffix needs three slots")
    if screen:
        return [("gpu", False, w) for w in widths]
    if len(widths) != 2:
        raise ValueError("expected a control and a candidate group size")
    return [
        (r, compact, w)
        for r in ("gpu", "fixed")
        for compact, w in zip((False, True), widths, strict=True)
    ]


def schedule(configs, screen, reverse):
    turns = (configs, configs[::-1]) if screen else orders(configs)
    for order in turns:
        yield from (order[::-1] if reverse else order)


def clock_reader():
    """Sample the selected device's SM clock outside each timed session."""
    lib = ct.CDLL("libnvidia-ml.so.1")
    dev = ct.c_void_p()
    uuid = os.environ["CUDA_VISIBLE_DEVICES"].encode()
    if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByUUID(uuid, ct.byref(dev)):
        raise RuntimeError("expected one visible GPU selected by UUID")

    def read():
        mhz = ct.c_uint()
        if lib.nvmlDeviceGetClockInfo(dev, 1, ct.byref(mhz)):
            raise RuntimeError("could not read SM clock")
        return mhz.value

    return read, lib.nvmlShutdown


def variable_groups(n, width, pattern="variable", *, reverse=False):
    """Keep the same ordered path across cold, short and long calls."""
    end = 4 * WIDTH[n]
    path = cycle([*range(1, end + 1), *range(end - 1, -1, -1)])
    if pattern == "variable":
        sizes = (1, 6 * width + 1, 2 * width - 1, 12 * width + 2, 6 * width - 1, 1)
    elif pattern in ("repeat", "budget", "pool", "share"):
        size = 6 * width + (-1 if pattern == "repeat" else 1)
        sizes = [size] * len(worker_limits(pattern))
    elif pattern in ROUND_PATTERNS:
        # Exchange which alignment gets the first, cold observation.
        budgets = worker_limits(pattern)
        multiples = (2, 1) if reverse else (1, 2)
        sizes = [6 * width + k * multiples[i % 2] for i, k in enumerate(budgets)]
        if pattern == "constant":
            sizes[:2] = [6 * width + 1] * 2
    elif pattern == "long":
        sizes = (12 * width + 2, *((6 * width - 1, 6 * width + 1) * 2))
    else:
        raise ValueError("unknown chunk pattern")
    return [list(islice(path, count)) for count in sizes]


def worker_limits(pattern):
    if pattern == "limits":
        return [1, 1, 2, 2, 3, 3]
    if pattern == "constant":
        return [3] * 6
    if pattern == "repeat":
        return [3] * 12
    if pattern == "budget":
        return [3] * 4 + [1] * 4 + [3] * 4
    if pattern == "pool":
        return [3, 3, 3, 1, 1, 1, 3, 3]
    if pattern == "share":
        return [3, 3, 1, 1, 2, 2, 3, 3]
    raise ValueError("unknown worker schedule")


ROUND_PATTERNS = ("constant", "limits")
POLICIES = ("gpu", "fixed", "sustained", "workers")
OVERLAP_POLICIES = ("adaptive", "steady", "overlap")
ADAPTIVE_POLICIES = ("gpu", "rate", "steady", "adaptive")
STEADY_POLICIES = ("gpu", "rate", "steady")
RATE_POLICIES = ("gpu", "sustained", "workers", "rate")


def run(args):
    mask = os.sched_getaffinity(0)
    if len(mask) != 4:
        raise ValueError("expected four available cores")
    (ref,) = (
        r
        for r in rows("chunk_inputs")
        if r["input"] == args.input.name and r["weighted"] == args.weighted
    )
    n = ref["n"]
    xyz, w, digest = generate(args.input, n, args.weighted)
    native = trx.provider_info().native_sha256
    if digest != ref["input_digest"] or native != ref["native"]:
        raise ValueError("changed input or provider")
    limits = (
        "constant"
        if args.placement
        else args.rounds or args.overlap or args.adaptive or args.steady
    )
    pattern = limits or args.rate
    budgets = worker_limits(limits) if limits else None
    if args.policies or pattern:
        if args.screen or len(args.widths) != 1:
            raise ValueError("policy comparison requires one group size and no screen")
        (width,) = args.widths
        if width < 3:
            raise ValueError("the fixed route requires three slots")
        path = variable_groups(n, width, pattern or "variable", reverse=args.reverse)
        routes = RATE_POLICIES if args.rate else POLICIES
        if args.placement:
            routes = (args.placement, "separate_" + args.placement)
        elif args.rounds:
            routes = tuple(ROUND_SESSIONS)
        elif args.overlap:
            routes = OVERLAP_POLICIES
        elif args.adaptive:
            routes = ADAPTIVE_POLICIES
        elif args.steady:
            routes = STEADY_POLICIES
        configs = [(route, True, width) for route in routes]
    else:
        path = groups(n, args.screen)
        configs = layout(args.widths, args.screen)
    chunks = [np.ascontiguousarray(xyz[g]) for g in path]
    devices, programs = load(args.directory, ["round"])
    copy = Collector(args.directory / "collect.so")
    programs["collect"] = copy.digest
    trials = []
    read, close = clock_reader()
    try:
        gpu = devices["round"]
        with Session(gpu.path, n, weights=w, mode=args.mode, collect=copy) as warm:
            for _ in range(24):
                seed = warm.update(xyz[0])
                if warm.last_stats[0, 0]:
                    raise ValueError("warmup recovery")
            if check_mesh(xyz[0], seed) != ref["frames"][0]:
                raise ValueError("warmup mismatch")
        for route, compact, width in schedule(configs, args.screen, args.reverse):
            try:
                os.sched_setaffinity(0, {min(mask)} if route == "gpu" else mask)
                start = read()
                t, first, out = timed(
                    gpu.path,
                    chunks,
                    xyz[0],
                    w,
                    route,
                    collect=copy,
                    width=width,
                    compact=compact,
                    budgets=budgets,
                    shared=pattern == "share",
                    mode=args.mode,
                )
                t["sm_mhz"] = [start, read()]
            finally:
                os.sched_setaffinity(0, mask)
            verify(t, first, out, xyz, chunks, ref["frames"], path)
            t.update(compact=compact, width=width)
            trials.append(t)
            del first, out
    finally:
        close()
    print(
        json.dumps(
            dict(
                n=n,
                weighted=args.weighted,
                mode=args.mode,
                input=args.input.name,
                input_digest=digest,
                native=native,
                programs=programs,
                reverse=args.reverse,
                screen=args.screen,
                **({"pattern": pattern} if pattern else {}),
                **({"cpu_mask": sorted(mask)} if args.placement else {}),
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
    parser.add_argument("--screen", action="store_true")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--policies", action="store_true")
    compare.add_argument("--placement", choices=("steady", "one", "two"))
    compare.add_argument("--rounds", choices=ROUND_PATTERNS)
    compare.add_argument("--overlap", choices=("pool", "share"))
    compare.add_argument("--adaptive", choices=("pool", "share"))
    compare.add_argument("--steady", choices=("repeat", "budget"))
    compare.add_argument("--rate", choices=("long", "variable"))
    parser.add_argument("--mode", choices=("mixed", "double"), default="mixed")
    parser.add_argument("--widths", nargs="+", type=int, required=True)
    run(parser.parse_args())
