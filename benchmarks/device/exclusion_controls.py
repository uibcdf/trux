"""Check inspected GPU enclosures against rational power centers."""

import argparse
import hashlib
import json
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np
import trux as trx

from .exclusion import drain, readback
from .packets import adversarial
from .resident import MODES, Device
from .resident_controls import volume
from .verify import lifted_sign


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def center(sites):
    """Solve for the center by rational Gaussian elimination."""
    a, *rest = [[Fraction(float(x)) for x in p] for p in sites]
    rows = []
    for p in rest:
        v = [p[i] - a[i] for i in range(3)]
        rows.append([2 * t for t in v] + [dot(v, v) + a[3] - p[3]])
    for i in range(3):
        k = next(k for k in range(i, 3) if rows[k][i])
        rows[k], rows[i] = rows[i], rows[k]
        rows[i] = [x / rows[i][i] for x in rows[i]]
        for j in range(3):
            if i != j:
                rows[j] = [
                    x - rows[j][i] * y for x, y in zip(rows[j], rows[i], strict=True)
                ]
    v = [row[-1] for row in rows]
    return [v[i] + a[i] for i in range(3)], dot(v, v)


def root_upper(squared):
    scale = 1 << 100
    k = isqrt((squared.numerator * scale * scale) // squared.denominator)
    return Fraction(k + 1, scale)


def verify_ball(sites, ball, mode):
    c, r2 = center(sites[:4])
    eps = Fraction(1, 2 ** (52 if mode == "double" else 23))
    offsets = [x - Fraction(float(y)) for x, y in zip(c, ball[:3], strict=True)]
    gap = root_upper(dot(offsets, offsets))
    if mode == "mixed":
        gap += 4096 * eps
    r = root_upper(r2)
    # Maximize (sqrt(r^2+d) + gap)^2 - 2d over every d >= 0.
    need = (r + gap) ** 2 + max(0, gap - r) ** 2
    need += 2 * max(0, -Fraction(float(sites[0, 3])))
    if Fraction(float(ball[3])) < need * (1 + 8 * eps):
        raise ValueError("ball fails the rational enclosure check")


def problems(weighted, mode):
    rng = np.random.default_rng(5397)
    clouds = rng.normal(size=(640, 5, 4))
    if not weighted:
        clouds[:, :, 3] = 0
    clouds[:224, 4, :3] *= 16
    # Nearly flat seeds, scales near both guards and translated coordinates.
    clouds[224:320, 3, :3] = clouds[224:320, 0, :3] + clouds[224:320, 3, :3] * 2**-20
    for i, e in enumerate((-16, -11, -9, 5, 9, 15)):
        block = clouds[320 + 32 * i : 352 + 32 * i]
        block[:, :, :3] *= 2.0**e
        block[:, :, 3] *= 2.0 ** (2 * e)
    clouds[512:576, :, :3] += 1023
    clouds[576:, :, :3] += 2048
    stress = adversarial(weighted).reshape(-1, 5, 4)
    values = np.concatenate((clouds, stress)).astype("f4" if mode == "single" else "f8")
    for group in values:
        if volume(group[:4, :3]) < 0:
            group[[0, 1]] = group[[1, 0]]
    return values


def check(gpu, weighted, mode):
    data = problems(weighted, mode)
    checked = skips = 0
    for start in range(0, len(data), 256):
        batch = data[start : start + 256]
        w = batch[:, :, 3] if weighted else None
        gpu.submit(batch[:, :, :3], w, mode, 1)
        bounds = readback(gpu, "inspect_seeds", (256, 5), "f8")
        for sites, row in zip(batch, bounds[: len(batch)], strict=True):
            if row[4] == 0:
                continue
            if row[3] < 0:
                if row[4] != 1:
                    raise ValueError("invalid ball rejected a query")
                continue
            verify_ball(sites, row, mode)
            checked += 1
            if row[4] == 2:
                if lifted_sign(sites) != 2:
                    raise ValueError("exact conflict or tie rejected")
                skips += 1
    audit = drain(gpu)
    if not 0 < skips == audit["skipped"] <= checked < len(data):
        raise ValueError("missing skip, acceptance or fallback coverage")
    return dict(
        weighted=weighted, mode=mode, groups=len(data), checked=checked, **audit
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    path = parser.parse_args().audit.resolve()
    gpu = Device(path)
    gpu.path = path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for weighted in (False, True):
        for mode in MODES:
            print(
                json.dumps(
                    dict(
                        **check(gpu, weighted, mode),
                        native=trx.provider_info().native_sha256,
                        program=digest,
                    )
                ),
                flush=True,
            )
