"""Probe finite, exterior, hidden and tied proposals after the serial prefix."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import execute
from .hint_reference import reference
from .resident import MODES, cpu, unpack
from .ridge_exact import PREFIX, sites
from .waves import check_schedule, drain
from .whole import load

BUILDS = ("e4096", "ridge")


def check_tie(device, mode, weighted):
    dtype = "f4" if mode == "single" else "f8"
    p, w = sites(56, weighted, dtype)
    p *= 12
    p[:4] = 2 * np.eye(4, 3)
    p[PREFIX] = 2
    w[:4] = w[PREFIX] = 1
    weights = w if weighted else None
    try:
        cpu(p, weights)
    except trx.GeometryError as exc:
        if str(exc) != "exact power tie":
            raise
    else:
        raise ValueError("missing reference tie")
    y = w[None] if weighted else None
    meta, out = device.submit(p[None], y, mode, len(p))
    if not meta[0] or meta[0] & 8 or meta[3] or meta[-1]:
        raise ValueError("partial result on power tie")
    try:
        unpack(p[None], y, meta, out)
    except trx.GeometryError as exc:
        if str(exc) != "exact power tie":
            raise
    else:
        raise ValueError("accepted exact power tie")
    return int(meta[0])


def run(directory):
    devices, hashes = load(directory, [*BUILDS, "audit_ridge"])
    for weighted in (False, True):
        for mode in MODES:
            dtype = "f4" if mode == "single" else "f8"
            frames = [sites(i, weighted, dtype) for i in (308, 421, 56)]
            p = np.stack([x for x, _ in frames])
            w = np.stack([y for _, y in frames]) if weighted else None
            ref, expected, disputes = reference(p, w)
            if disputes or (
                weighted and any(PREFIX + 1 not in hidden for _, hidden in ref)
            ):
                raise ValueError("invalid control")
            result = []
            for step in (96, 31, 1):
                stats = {}
                for name, device in devices.items():
                    _, stats[name] = execute(device, p, w, mode, step, expected)
                np.testing.assert_array_equal(stats["ridge"], stats["audit_ridge"])
                np.testing.assert_array_equal(
                    stats["ridge"][:, :2], stats["e4096"][:, :2]
                )
                counts, searches = drain(devices["audit_ridge"])
                status = stats["ridge"][:, 0].tolist()
                if mode != "single":
                    if any(status) or counts["pairs"] != counts["excluded"]:
                        raise ValueError("missing audit or unexpected recovery")
                    check_schedule("b64", counts, 96, frames=len(p))
                    if searches["searches"] != counts["proposals"] + 28 * len(p):
                        raise ValueError("missing searches")
                result.append(dict(step=step, status=status, schedule=counts))
            ties = {k: check_tie(devices[k], mode, weighted) for k in BUILDS}
            print(
                json.dumps(
                    dict(
                        programs=hashes,
                        native=trx.provider_info().native_sha256,
                        mode=mode,
                        weighted=weighted,
                        geometry=expected,
                        trials=result,
                        ties=ties,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
