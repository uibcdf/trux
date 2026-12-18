"""Match a device permutation against explicit caller-side gathers."""

import argparse
import json
from pathlib import Path

import numpy as np

from .live_bench import sequence
from .scatter import plan
from .stream import Session
from .sustain_bench import check_mesh
from .waves import drain
from .whole import load

AUDIT = ("audit_round", "audit_rotate")


def measure(device, x, w, mode, ids=None):
    drain(device)
    with Session(device.path, len(x), weights=w, mode=mode, site_order=ids) as session:
        mesh = session.update(x)
        status, finite, retries = session.last_stats[0].tolist()
    schedule, searches = drain(device)
    if status:
        raise ValueError("unexpected audit recovery")
    return mesh, dict(
        status=status,
        finite=finite,
        retries=retries,
        schedule=schedule,
        searches=searches,
    )


def run(directory, path):
    devices, programs = load(directory, AUDIT)
    parent, candidate = (devices[b] for b in AUDIT)
    for weighted in (True, False):
        ref, p, w = sequence(path, weighted)
        x, expected = p[0], ref["frames"][0]
        ids = plan(x)
        for mode in ("mixed", "double"):
            original, old = measure(parent, x, w, mode)
            control, same = measure(candidate, x, w, mode)
            reordered, new = measure(candidate, x, w, mode, ids)
            explicit, manual = measure(
                parent, x[ids], None if w is None else w[ids], mode
            )
            cells, hidden = explicit
            restored = (ids[cells].astype("i4"), np.sort(ids[hidden]).astype("i4"))
            if old != same or new != manual:
                raise ValueError("different device and explicit schedules")
            for mesh in (original, control, reordered, restored):
                if check_mesh(x, mesh) != expected:
                    raise ValueError("changed geometry")
            print(
                json.dumps(
                    dict(
                        programs=programs,
                        n=len(x),
                        mode=mode,
                        weighted=weighted,
                        input_digest=ref["input_digest"],
                        native=ref["native"],
                        geometry=expected,
                        original=old,
                        reordered=new,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    run(args.directory, args.input)
