"""Check every lane of the single-frame CUDA copy, including rejected frames."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np

from .whole import load

SIZES = (0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 480000)
CASES = ("all", "odd", "edges", "none", "aborted")


def sample(size, case):
    capacity = min(480000, size + 11)
    # Give every slot a unique identity, including valid-looking spare slots.
    i = np.arange(capacity, dtype="u4")
    cells = np.stack((i % 1000, i // 1000 + 1000, i % 19 + 2000, i % 31 + 3000), axis=1)
    keep = np.ones(capacity, dtype=bool)
    if case == "odd":
        keep = i % 2 == 1
    elif case == "edges":
        keep = (i % 32 == 0) | (i % 32 == 31)
    elif case == "none":
        keep[:] = False
    for pos in range(4):
        cells[~keep & (i % 5 == pos), pos] = 65535
    cells[~keep & (i % 5 == 4), 3] = 65536
    if case == "aborted":
        keep[:] = False
    keep[size:] = False
    return cells, cells[keep]


def run(directory):
    devices, programs = load(directory, ["check_pack"])
    fn = ct.CDLL(str(devices["check_pack"].path)).live_pack
    fn.argtypes = [
        ct.c_void_p,
        ct.c_uint,
        ct.c_uint,
        ct.c_uint,
        ct.c_void_p,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    digest = hashlib.sha256()
    count = 0
    for size in SIZES:
        for case in CASES:
            cells, expected = sample(size, case)
            out = np.empty_like(cells)
            meta = np.empty(6, dtype="u4")
            failed = 16 if case == "aborted" else 0
            result = fn(
                cells.ctypes.data,
                size,
                len(cells),
                failed,
                out.ctypes.data,
                meta.ctypes.data,
            )
            if result:
                raise RuntimeError(f"pack returned {result}")
            n = len(expected)
            status = failed or (0 if n else 8)
            if (
                meta.tolist() != [status, size, 0, n, 0, n]
                or not (out[n:] == 0xFFFFFFFF).all()
            ):
                raise ValueError("incorrect metadata or out-of-range store")
            # Recover original slot order without changing any vertex order.
            ids = out[:n, 0] + 1000 * (out[:n, 1] - 1000)
            actual = out[:n][np.argsort(ids)]
            np.testing.assert_array_equal(actual, expected, strict=True)
            digest.update(meta.tobytes())
            digest.update(actual.tobytes())
            count += n
    print(
        json.dumps(
            dict(
                programs=programs,
                sizes=SIZES,
                cases=CASES,
                count=count,
                digest=digest.hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
