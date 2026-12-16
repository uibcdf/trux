"""Count retries for alternate spatial cuts using the disposable job probe."""

import json
import os
import sys
from pathlib import Path

import trux as trx
from jobs import capture
from spatial import identify
from two_cpu import digest, read

MODES = (
    "base",
    "narrow",
    "wide",
    "broad",
    "small",
    "refine",
    "fine",
    "widefine",
    "fan",
)


def compare(reference, paths):
    control = {
        (r["input_angstrom"], r["threads"]): r
        for r in map(json.loads, reference.read_text().splitlines())
    }
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 4:
        raise ValueError("select four cores")
    try:
        for path in paths:
            p, r = read(path)
            key = digest(p, r)
            for n in (2, 4):
                os.sched_setaffinity(0, cpus[:n])
                expected = control[key, n]
                counts = {}
                for mode in MODES:
                    os.environ["TRUX_PILOT"] = mode
                    levels, output = capture(trx, p, (r + 1.4) ** 2, n)
                    if output != expected["output"]:
                        raise ValueError("different weighted output")
                    work = [
                        [lead, [job[0] for job in jobs], list(map(len, pending))]
                        for lead, _, jobs, _, pending in levels
                    ]
                    if mode == "base" and work != expected["work"]:
                        raise ValueError("changed reference work")
                    counts[mode] = [sum(c) for _, _, c in work]
                print(
                    json.dumps(
                        dict(
                            sites=len(p),
                            threads=n,
                            input_angstrom=key,
                            output=output,
                            native=identify(trx),
                            counts=counts,
                        )
                    ),
                    flush=True,
                )
    finally:
        os.sched_setaffinity(0, cpus)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), sys.argv[2:])
