"""Check every reciprocal slot pair on independent two-cell examples."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import tetrarex as trx

from benchmarks.device.audit_faces import checked, cpu, device, digest, gpu
from benchmarks.device.verify import lifted_sign


def move(ids, target):
    # Move the vertex opposite the shared face and preserve orientation.
    if target:
        ids[0], ids[target] = ids[target], ids[0]
        i, j, _ = [k for k in range(4) if k != target]
        ids[i], ids[j] = ids[j], ids[i]
    return ids


def cases():
    unit = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float
    )
    for z in (0.5, np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, 2.0), 1.5):
        p = unit.copy()
        p[4, 2] = z
        yield p, np.empty(0)
    for v in (-0.25, -(2.0**-100), 0.0, 2.0**-100, 0.25):
        yield unit, np.array([0.0, 0.0, 0.0, 0.0, v])


def exercise(lib):
    drv = device(lib, 5, 2)
    signs = [0] * 4
    repairs = 0
    try:
        for i, j, reverse in itertools.product(range(4), range(4), (False, True)):
            a, b = (
                ([4, 2, 1, 3], [0, 1, 2, 3])
                if reverse
                else ([0, 1, 2, 3], [4, 2, 1, 3])
            )
            c = np.array([move(a, i), move(b, j)], dtype="i4")
            n = np.full((2, 4), -1, dtype="i4")
            n[0, i], n[1, j] = 1, 0
            slots = np.full((2, 4), -1, dtype="i1")
            slots[0, i], slots[1, j] = j, i
            mesh = (c, n, slots)
            for p, w in cases():
                sites = np.column_stack((p, w if w.size else np.zeros(5)))
                expected = np.full(8, 255, dtype="u1")
                sign = lifted_sign(sites[[*c[0], c[1, j]]])
                signs[sign] += 1
                expected[i] = sign
                for exact in (False, True):
                    np.testing.assert_array_equal(cpu(p, w, mesh, 1, exact), expected)
                for use_mixed in (False, True):
                    got, count = gpu(drv, p, w, mesh, use_mixed)
                    np.testing.assert_array_equal(got, expected)
                    repairs += count
                    if sign == 3 and count != 1:
                        raise AssertionError("a tie escaped the filter")
    finally:
        checked(drv.close_faces())
    return dict(
        negative=signs[1],
        positive=signs[2],
        ties=signs[3],
        gpu_repairs=repairs,
        native=digest(Path(trx._native.__file__).read_bytes()),
        cuda=digest(lib.read_bytes()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    print(json.dumps(exercise(parser.parse_args().lib)))
