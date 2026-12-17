"""Exercise automatic assignment, error handling and ordered buffer reuse."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .balance import BalancedSession
from .grid_controls import data
from .hint_reference import reference
from .resident import MODES, signature
from .trajectory import broadcast
from .whole import load


def check_error(session, xyz):
    bad = xyz.copy()
    bad[-1, -1] = bad[-1, 0]
    try:
        session.sequence(bad)
    except trx.GeometryError as exc:
        if exc.code != "duplicate_position" or "CPU frame 9" not in exc.__notes__[0]:
            raise
    else:
        raise ValueError("missing duplicate error")
    bad.fill(np.nan)
    if session.last_stats is not None:
        raise ValueError("failed call published a partial result")


def run(directory):
    devices, programs = load(directory, ["b5"])
    for weighted, mode in product((False, True), MODES):
        xyz, w = data(mode, weighted, False)
        meshes, digest, disputes = reference(xyz, broadcast(xyz, w))
        if disputes:
            raise ValueError("reference disagreement")
        trials = []
        for workers, depth, cache in product((1, 2, 3), range(3), (False, True)):
            fixed = None if w is None else w.copy()
            with BalancedSession(
                devices["b5"].path,
                xyz.shape[1],
                weights=fixed,
                mode=mode,
                frames=3,
                workers=workers,
                buffers=depth,
                reuse_candidates=cache,
            ) as session:
                if fixed is not None:
                    fixed.fill(np.nan)
                first = session.sequence(xyz)
                stats = session.last_stats
                if stats["host"] != workers or not stats["status"][2] & 1:
                    raise ValueError("wrong assignment or missing recovery")
                if not weighted:
                    check_error(session, xyz)
                # A recovered or failed call cannot train the cost model.
                other = session.sequence(xyz)
                if session.last_stats["host"] != workers:
                    raise ValueError("invalid sample affected scheduling")
                tail = session.sequence(xyz[-2:])
                if session.last_stats["host"] or session.last_stats["device"] != 2:
                    raise ValueError("unexpected workers on a short sequence")
            if any(
                signature(xyz, out) != digest for out in (first, other)
            ) or signature(xyz[-2:], tail) != signature(xyz[-2:], meshes[-2:]):
                raise ValueError("geometry mismatch after transfer reuse")
            trials.append(
                dict(
                    workers=workers, buffers=depth, cache=cache, status=stats["status"]
                )
            )
        print(
            json.dumps(
                dict(
                    mode=mode,
                    weighted=weighted,
                    geometry=digest,
                    trials=trials,
                    native=trx.provider_info().native_sha256,
                    programs=programs,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
