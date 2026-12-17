"""Exercise repeated rotations of individual CUDA updates after a warmup."""

import argparse
import os
from pathlib import Path
from time import perf_counter

from .live_bench import run, sequence
from .stream import Session
from .sustain_bench import check_mesh
from .whole import load


def compare(args):
    ref, p, w = sequence(args.input, args.weighted)
    devices, _ = load(args.directory, args.builds)
    mask = os.sched_getaffinity(0)
    if len(mask) != 4 or args.repeat < 1:
        raise ValueError("need four cores and a positive rotation count")
    # Sustained work before the first timing reduces clock ramp-up bias.
    try:
        os.sched_setaffinity(0, {min(mask)})
        with Session(
            devices[args.builds[0]].path,
            ref["n"],
            weights=w,
            mode=args.mode,
            reuse_candidates=True,
        ) as session:
            end = perf_counter() + 1
            while True:
                mesh = session.update(p[0])
                if session.last_stats[0, 0]:
                    raise ValueError("warmup recovery")
                if perf_counter() >= end:
                    break
            if check_mesh(p[0], mesh) != ref["frames"][0]:
                raise ValueError("incorrect warmup geometry")
    finally:
        os.sched_setaffinity(0, mask)
    args.screen = False
    for _ in range(args.repeat):
        run(args)
        args.reverse = not args.reverse


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--mode", choices=("mixed", "double"), default="mixed")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--builds", nargs="+", required=True)
    compare(parser.parse_args())
