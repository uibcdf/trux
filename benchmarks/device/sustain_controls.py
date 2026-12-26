"""Check the transition from device-only calls to bounded CPU probes."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .grid_controls import data
from .hint_reference import reference
from .resident import MODES, signature
from .sustain import SustainedSession
from .trajectory import broadcast
from .whole import load


def duplicate(session, points):
    bad = points.copy()
    bad[-1, -1] = bad[-1, 0]
    try:
        session.sequence(bad)
    except trx.GeometryError as exc:
        if exc.code != "duplicate_position" or "CPU frame 19" not in exc.__notes__[0]:
            raise
    else:
        raise ValueError("missing CPU error")
    bad.fill(np.nan)
    if session.last_stats is not None:
        raise ValueError("partial results after a failure")


def run(directory, *, build="b5", collect=None):
    devices, programs = load(directory, [build])
    if collect is not None:
        programs["collect"] = collect.digest
    for weighted, mode in product((False, True), MODES):
        xyz, w = data(mode, weighted, False)
        _, digest, disputes = reference(xyz, broadcast(xyz, w))
        if disputes:
            raise ValueError("reference disagreement")
        long = np.concatenate((xyz, xyz))
        trials = []
        for workers, depth, cache in product((1, 2, 3), range(3), (False, True)):
            fixed = None if w is None else w.copy()
            with SustainedSession(
                devices[build].path,
                xyz.shape[1],
                frames=3,
                weights=fixed,
                workers=workers,
                mode=mode,
                buffers=depth,
                reuse_candidates=cache,
                collect=collect,
            ) as session:
                if fixed is not None:
                    fixed.fill(np.nan)
                short = session.sequence(xyz)
                if session.last_stats["host"]:
                    raise ValueError("premature probe")
                if not weighted:
                    duplicate(session, long)
                first = session.sequence(long)
                stats = session.last_stats
                count = min(2 * workers, 3)
                if stats["host"] != count or not all(
                    stats["status"][i] & 1 for i in (2, 12)
                ):
                    raise ValueError("invalid probe or missing recovery")
                second = session.sequence(long)
                if session.last_stats["host"] != count:
                    raise ValueError("training from recovered work")
            retained = (short, first[:10], first[10:], second[:10], second[10:])
            if any(signature(xyz, meshes) != digest for meshes in retained):
                raise ValueError("incorrect result after reuse and close")
            trials.append(
                dict(
                    workers=workers,
                    buffers=depth,
                    cache=cache,
                    host=count,
                    status=stats["status"],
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
