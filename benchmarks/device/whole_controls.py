"""Test the packed cooperative constructor over recovery, cache and launch cuts."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .resident import MODES
from .resident_controls import check
from .slab_controls import samples
from .wave_controls import cycle
from .waves import check_schedule, drain
from .whole import load


def run(directory, smoke, build="small"):
    devices, programs = load(directory, [build, "audit_" + build])
    gpu = devices[build]
    audit = devices["audit_" + build]
    for weighted in (True,) if smoke else (False, True):
        for mode in MODES:
            n = 45 if smoke else 131
            rng = np.random.default_rng(30165 if smoke else 30157)
            dt = "f4" if mode == "single" else "f8"
            p = rng.uniform(-5, 5, (5, n, 3)).astype(dt)
            p[1] = p[0] + 0.002 * p[1]
            p[-1] = p[0]
            weights = rng.uniform(-1, 1, n).astype(dt) if weighted else None
            w = np.broadcast_to(weights, p.shape[:2]) if weighted else None
            _, expected, disputes = reference(p, w)
            if disputes:
                raise ValueError("session reference mismatch")
            checks = {} if smoke else check(gpu, weighted, mode)
            sessions = [
                cycle(gpu, build, p, weights, mode, expected, cache, step)
                for cache, step in (
                    [(True, 7)] if smoke else [(False, n), (True, n), (True, 7)]
                )
            ]
            records = {}
            for kind, x, y in samples(weighted, mode):
                if smoke and kind != "removed":
                    continue
                # Three independent rows share grid barriers. The launch
                # cut leaves a final partial group of pending sites.
                ref, sig, disputes = reference(x, y)
                if disputes or (kind == "removed" and 0 not in ref[0][1]):
                    raise ValueError("unexpected control geometry")
                trials = []
                for step in (65, 7):
                    _, s = execute(gpu, x, y, mode, step, sig)
                    _, other = execute(audit, x, y, mode, step, sig)
                    np.testing.assert_array_equal(s, other)
                    schedule, searches = drain(audit)
                    if not s[:, 0].any():
                        # check_schedule expects one serial prefix per mesh.
                        check_schedule("b64", schedule, x.shape[1], frames=len(x))
                        if searches["searches"] != schedule["proposals"] + 28 * len(x):
                            raise ValueError("missing insertion audit")
                    trials.append(
                        dict(step=step, status=s[:, 0].tolist(), schedule=schedule)
                    )
                records[kind] = dict(geometry=sig, trials=trials)
            print(
                json.dumps(
                    dict(
                        programs=programs,
                        native=trx.provider_info().native_sha256,
                        mode=mode,
                        weighted=weighted,
                        small=checks,
                        sessions=sessions,
                        geometry=expected,
                        cases=records,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--build", default="small")
    args = parser.parse_args()
    run(args.directory, args.smoke, args.build)
