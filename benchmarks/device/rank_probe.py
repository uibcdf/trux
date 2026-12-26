"""Check and time candidate ranking independently of cavity construction."""

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path

import numpy as np

from .resident import Device, molecular, prepare


def expected(data, query, packed):
    """One winning key per residue class, including empty lanes."""
    keys = np.full(32, 2**64 - 1, dtype="u8")
    points = data[:, :3]
    if query < 4 or np.any(np.all(points[:query] == points[query], axis=1)):
        return keys
    if packed:
        points = points.astype("f4")
    with np.errstate(over="ignore", under="ignore"):
        x, y, z = (points[:query] - points[query]).T
        high = (x * x + y * y + z * z).astype("f4").view("u4").astype("u8")
    ids = np.arange(query, dtype="u8")
    np.minimum.at(keys, ids % 32, (high << 32) | ids)
    return keys


def bind(path):
    uid = Device(path).uid
    fn = ct.CDLL(str(path.resolve())).rank_probe
    fn.argtypes = [
        ct.c_char_p,
        ct.c_void_p,
        ct.c_uint,
        ct.c_uint,
        ct.c_bool,
        ct.c_bool,
        ct.c_void_p,
        ct.POINTER(ct.c_float),
    ]
    fn.restype = ct.c_char_p

    def run(data, packed):
        b, n, _ = data.shape
        out = np.empty((b, n, 32), dtype="u8")
        ms = ct.c_float()
        error = fn(
            uid,
            data.ctypes.data,
            b,
            n,
            data.dtype == np.float32,
            packed,
            out.ctypes.data,
            ct.byref(ms),
        )
        if error:
            raise RuntimeError(error.decode())
        return out, ms.value

    return run


def validate(run):
    count = 0
    rng = np.random.default_rng(337)
    for mode in ("single", "double"):
        for n in (5, 6, 7, 8, 19, 20, 21, 32, 33, 64, 65, 131):
            dtype = "f4" if mode == "single" else "f8"
            p = rng.normal(size=(3, n, 3)).astype(dtype)
            p[0, -1] = p[0, 1]
            p[0, -1, 2] = -0.0
            p[0, 1, 2] = 0.0
            p[1, 0] = [1, 1, 1]
            p[1, -1] = [1, 1, np.nextafter(1.0, 2.0)]
            p[2, 0] = [2.0**100, 2.0**-100, 0]
            p[2, -1] = [-(2.0**100), 0, 0]
            data = prepare(p, None, mode, max_sites=40000)
            for packed in (False, True):
                out, _ = run(data, packed)
                for frame, keys in zip(data, out, strict=True):
                    for q, row in enumerate(keys):
                        np.testing.assert_array_equal(row, expected(frame, q, packed))
                        count += 1
    return count


def main(args):
    run = bind(args.library)
    checked = validate(run)
    program = hashlib.sha256(args.library.read_bytes()).hexdigest()
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as packet:
            n = len(packet["points"])
        p, w = molecular(path, True, 1, n)
        data = prepare(p, w, "double", max_sites=40000)
        measures = [[], []]
        outputs = {}
        for turn in range(-1, 8):
            for packed in (True, False) if turn % 2 else (False, True):
                keys, ms = run(data, packed)
                if packed not in outputs:
                    for q in (4, 5, 31, 32, 64, n // 2, n - 1):
                        np.testing.assert_array_equal(
                            keys[0, q], expected(data[0], q, packed)
                        )
                    outputs[packed] = keys
                else:
                    np.testing.assert_array_equal(outputs[packed], keys)
                if turn >= 0:
                    measures[packed].append(ms)
        changes = int(
            np.count_nonzero(outputs[True].astype("u4") != outputs[False].astype("u4"))
        )
        print(
            json.dumps(
                dict(
                    program=program,
                    case=path.name,
                    n=n,
                    checks=checked,
                    inputs=hashlib.sha256(p.tobytes() + w.tobytes()).hexdigest(),
                    original_ms=measures[0],
                    packed_ms=measures[1],
                    changed=changes,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    main(parser.parse_args())
