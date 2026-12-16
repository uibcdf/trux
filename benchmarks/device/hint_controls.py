"""Guard the widened CUDA cell links and the candidate preparation pass."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .hint_bench import WIDE, compare, load
from .hint_reference import reference
from .local_controls import smoke
from .resident import MODES
from .resident_controls import check
from .slab_controls import samples


def crossing(weighted, mode):
    dtype = "f4" if mode == "single" else "f8"
    rng = np.random.default_rng(61961)
    p = rng.uniform(-8, 8, (1, 1025, 3)).astype(dtype)
    w = rng.uniform(-0.05, 0.05, (1, 1025)).astype(dtype) if weighted else None
    return p, w


def duplicate(devices, p, w, mode):
    # Last vertex coincides with the former sentinel, in another warp.
    p = np.concatenate((p, p[:, 1023:1024]), axis=1)
    if w is not None:
        w = np.concatenate((w, w[:, 1023:1024]), axis=1)
    for k in WIDE:
        for step in (127, p.shape[1]):
            meta, _ = devices[k].submit(p, w, mode, step)
            if int(meta[0]) != 16 or meta[3] or meta[-1]:
                raise ValueError("lost late duplicate or returned a partial mesh")


def run(args):
    devices, programs = load(args.directory)
    for weighted in (True,) if args.smoke else (False, True):
        for mode in MODES:
            checks, records = {}, {}
            if args.smoke:
                cases = [("smoke", *smoke(mode))]
            else:
                for name in ("star", *WIDE):
                    checks[name] = check(devices[name], weighted, mode)
                cases = [
                    *samples(weighted, mode),
                    ("crossing", *crossing(weighted, mode)),
                ]
            for name, p, w in cases:
                ref, expected, disputes = reference(p, w)
                if disputes:
                    raise ValueError("unexpected control disagreement")
                if name == "crossing":
                    if 1023 in ref[0][1] or 1024 in ref[0][1]:
                        raise ValueError("missing wide vertices")
                    if mode != "single":
                        duplicate(devices, p, w, mode)
                results = compare(
                    devices,
                    p,
                    w,
                    mode,
                    expected,
                    False,
                    cut=127 if name == "crossing" else 7,
                    old_overflow=name in ("removed", "weight_guard"),
                )
                for r in results.values():
                    del r["first_ns"], r["total_ns"]
                records[name] = dict(geometry=expected, results=results)
            print(
                json.dumps(
                    dict(
                        weighted=weighted,
                        mode=mode,
                        programs=programs,
                        native=trx.provider_info().native_sha256,
                        small=checks,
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
