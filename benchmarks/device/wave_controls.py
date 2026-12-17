"""Check cooperative rounds and persistent, fixed-weight updates on CUDA."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .resident import MODES, cpu, signature
from .resident_controls import check
from .slab_controls import samples
from .stream import Session
from .waves import ROUTES, WAVES, check_schedule, drain, load


def collision(session, p, weights):
    v = p.copy()
    v[-1] = v[7]
    v[-1, 0] = -0.0
    v[7, 0] = 0.0
    try:
        expected = cpu(v, weights)
    except trx.GeometryError as error:
        expected = str(error)
    try:
        result = session.update(v)
    except trx.GeometryError as error:
        if str(error) != expected:
            raise
    else:
        if isinstance(expected, str) or signature(v[None], [result]) != signature(
            v[None], [expected]
        ):
            raise ValueError("duplicate recovery changed geometry")
    if session.last_stats[0, 1]:
        raise ValueError("partial duplicate result")
    return int(session.last_stats[0, 0])


def cycle(device, name, p, weights, mode, digest, cache, step):
    b = 3 if name == "one" else 1
    w = None if weights is None else weights.copy()
    with Session(
        device.path,
        p.shape[1],
        weights=w,
        frames=b,
        mode=mode,
        step=step,
        reuse_candidates=cache,
    ) as session:
        if w is not None:
            w.fill(np.nan)
        values = [session.update(p[0])]
        status = session.last_stats[:, 0].tolist()
        reason = collision(session, p[0], weights)
        # The 131-site single control can exhaust the filter before
        # visiting the last site. The 45-site control must reach it.
        early = mode == "single" and len(p[0]) == 131 and status[0] == 2 and reason == 2
        if reason != 16 and not early:
            raise ValueError("missing duplicate guard")
        for i in range(1, len(p), b):
            x = p[i : i + b].copy()
            values.extend(session.update(x))
            x.fill(np.nan)
            status.extend(session.last_stats[:, 0].tolist())
    session.close()
    try:
        session.update(p[0])
    except RuntimeError as e:
        if str(e) != "session closed":
            raise
    else:
        raise ValueError("closed session accepted input")
    if signature(p, values) != digest or any(v & 8 for v in status):
        raise ValueError("stale output")
    return dict(status=status, duplicate=reason)


def run(args):
    devices, programs = load(args.directory)
    for weighted in (True,) if args.smoke else (False, True):
        for mode in MODES:
            n = 45 if args.smoke else 131
            dtype = "f4" if mode == "single" else "f8"
            rng = np.random.default_rng(30165 if args.smoke else 30157)
            p = rng.uniform(-5, 5, (5, n, 3)).astype(dtype)
            p[1] = p[0] + 0.002 * p[1]
            p[-1] = p[0]
            weights = rng.uniform(-1, 1, n).astype(dtype) if weighted else None
            w = None if weights is None else np.broadcast_to(weights, p.shape[:2])
            _, digest, disputes = reference(p, w)
            if disputes:
                raise ValueError("control disagreement")
            routes = ("one", "b32") if args.smoke else ROUTES
            sessions = {}
            for name in routes:
                sessions[name] = [
                    cycle(devices[name], name, p, weights, mode, digest, cache, step)
                    for cache, step in (
                        [(True, n)]
                        if args.smoke
                        else [(False, n), (True, n), (True, 7)]
                    )
                ]
            checks, cases = {}, {}
            if not args.smoke:
                checks = check(devices["one"], weighted, mode)
                for kind, x, y in samples(weighted, mode):
                    frames = []
                    for i in range(len(x)):
                        a = x[i : i + 1]
                        b = None if y is None else y[i : i + 1]
                        ref, expected, disputes = reference(a, b)
                        if disputes or (kind == "removed" and 0 not in ref[0][1]):
                            raise ValueError("invalid control")
                        info = {}
                        for name in WAVES:
                            audit = devices["audit_" + name]
                            trials = []
                            for step in (65, 7):
                                _, s = execute(
                                    devices[name], a, b, mode, step, expected
                                )
                                _, t = execute(audit, a, b, mode, step, expected)
                                counts, _ = drain(audit)
                                if not np.array_equal(s, t):
                                    raise ValueError("audit changed decisions")
                                if not s[0, 0]:
                                    check_schedule(name, counts, 65)
                                trials.append(int(s[0, 0]))
                            info[name] = trials
                        frames.append(dict(geometry=expected, status=info))
                    cases[kind] = frames
            print(
                json.dumps(
                    dict(
                        weighted=weighted,
                        mode=mode,
                        programs=programs,
                        native=trx.provider_info().native_sha256,
                        geometry=digest,
                        sessions=sessions,
                        small=checks,
                        cases=cases,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
