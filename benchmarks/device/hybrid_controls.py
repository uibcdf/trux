"""Cross-check a full hybrid sequence, including recovery and host errors."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .grid_controls import data
from .hint_reference import reference
from .hybrid import HybridSession
from .resident import MODES, signature


def run(args):
    for weighted, mode in product((False, True), MODES):
        xyz, w = data(mode, weighted, False)
        _, digest, disputes = reference(
            xyz, None if w is None else np.broadcast_to(w, xyz.shape[:2])
        )
        if disputes:
            raise ValueError("reference disagreement")
        trials = []
        for name, workers, depth, cache in product(
            ("b4", "b16", "b32"), (1, 2, 3), range(3), (False, True)
        ):
            path = args.directory / (name + ".so")
            fixed = None if w is None else w.copy()
            with HybridSession(
                path,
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
                first = session.sequence(xyz, host_frames=3)
                stats = session.last_stats
                if not stats["status"][2] & 1 or any(s & 8 for s in stats["status"]):
                    raise ValueError("missing recovery or invalid topology")
                # A strict host failure must leave no job using caller data.
                if not weighted:
                    bad = xyz.copy()
                    bad[-1, -1] = bad[-1, 0]
                    try:
                        session.sequence(bad, host_frames=1)
                    except trx.GeometryError as exc:
                        if (
                            exc.code != "duplicate_position"
                            or "CPU frame 9" not in exc.__notes__[0]
                        ):
                            raise
                    else:
                        raise ValueError("missing duplicate error")
                    bad.fill(np.nan)
                other = session.sequence(xyz, host_frames=1)
                if session.last_stats["device"] != 9 or session.last_stats["host"] != 1:
                    raise ValueError("wrong split after reuse")
            if any(signature(xyz, out) != digest for out in (first, other)):
                raise ValueError("geometry mismatch after transfer reuse")
            trials.append(
                dict(
                    name=name,
                    workers=workers,
                    buffers=depth,
                    cache=cache,
                    status=stats["status"],
                )
            )
        print(
            json.dumps(
                dict(
                    weighted=weighted,
                    mode=mode,
                    geometry=digest,
                    trials=trials,
                    native=trx.provider_info().native_sha256,
                    programs={
                        name: hashlib.sha256(
                            (args.directory / (name + ".so")).read_bytes()
                        ).hexdigest()
                        for name in ("b4", "b16", "b32")
                    },
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args())
