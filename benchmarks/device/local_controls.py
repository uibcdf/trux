"""Check the incremental cavity search on difficult meshes and kernel cuts."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .local import ROUTES, audit_counts, load
from .resident import MODES
from .resident_controls import check
from .slab_controls import samples
from .slabs import reference


def validate(devices, p, w, mode, expected):
    decisions = {}
    checks = {}
    for step in (7, p.shape[1]):
        for name, gpu in devices.items():
            key = name.removeprefix("audit_")
            _, stats = execute(gpu, p, w, mode, step, expected)
            if not np.array_equal(decisions.setdefault(key, stats), stats):
                raise ValueError("unstable recovery after resuming")
            if name != key:
                counts = audit_counts(gpu)
                if checks.setdefault(key, counts) != counts:
                    raise ValueError("unstable traversal")
    return dict(
        geometry=expected,
        checks=checks,
        device={k: int((s[:, 0] == 0).sum()) for k, s in decisions.items()},
    )


def smoke(mode):
    # Include an initially hidden site, then additional edits across a cut.
    rng = np.random.default_rng(4398)
    dtype = "f4" if mode == "single" else "f8"
    p = rng.normal(size=(2, 21, 3)).astype(dtype)
    p[:, 4] = p[:, :4].mean(axis=1)
    w = np.zeros((2, 21), dtype=dtype)
    w[0, 4] = -100
    return p, w


def run(args):
    devices, programs = load(args.directory)
    for weighted in (True,) if args.smoke else (False, True):
        for mode in MODES:
            records = {}
            small = {}
            if args.smoke:
                cases = [("smoke", *smoke(mode))]
            else:
                small = {k: check(devices[k], weighted, mode) for k in ROUTES}
                cases = samples(weighted, mode)
            for kind, p, w in cases:
                ref, expected = reference(p, w)
                if kind == "removed" and not all(0 in h for _, h in ref):
                    raise ValueError("missing hidden site")
                if kind == "smoke" and 4 not in ref[0][1]:
                    raise ValueError("missing hidden insertion")
                records[kind] = validate(devices, p, w, mode, expected)
            print(
                json.dumps(
                    dict(
                        weighted=weighted,
                        mode=mode,
                        programs=programs,
                        native=trx.provider_info().native_sha256,
                        small=small,
                        cases=records,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
