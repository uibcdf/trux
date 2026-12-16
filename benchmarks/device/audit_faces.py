"""Time construction and a separate power check per reciprocal interior face."""

import argparse
import ctypes as ct
import hashlib
import json
import os
import uuid
from pathlib import Path
from time import perf_counter_ns as now
from time import process_time_ns

import numpy as np
import tetrarex as trx

from benchmarks.device.verify import lifted_sign


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(a)
    return h.hexdigest()


def checked(code):
    if code:
        raise RuntimeError(f"CUDA face benchmark failed with code {code}")


def device(lib, sites, count):
    key = os.environ["CUDA_VISIBLE_DEVICES"]
    if not key.startswith("GPU-") or len(key) != 40:
        raise ValueError("select one physical GPU UUID")
    drv = ct.CDLL(str(lib.resolve()))
    u = ct.c_uint
    drv.start_faces.argtypes = [ct.c_char_p, u, u]

    def array(dtype, shape):
        return np.ctypeslib.ndpointer(
            dtype, shape=shape, flags=("ALIGNED", "C_CONTIGUOUS")
        )

    drv.check_faces.argtypes = [
        array(np.float64, (sites, 4)),
        array(np.int32, (count, 4)),
        array(np.int32, (count, 4)),
        array(np.uint8, (count * 4,)),
        u,
        u,
        u,
        u,
    ]
    drv.close_faces.argtypes = []
    checked(drv.start_faces(uuid.UUID(key[4:]).bytes, sites, count))
    return drv


def cpu(p, w, mesh, workers, exact=False):
    return trx._native.face_signs(p, w, *mesh[:3], workers, exact)


def gpu(drv, p, w, mesh, mixed):
    c, n = mesh[:2]
    xyzw = np.empty((len(p), 4))
    xyzw[:, :3] = p
    xyzw[:, 3] = w if w.size else 0.0
    signs = np.empty(c.size, dtype="u1")
    checked(drv.check_faces(xyzw, c, n, signs, len(p), len(c), int(w.size > 0), mixed))
    if np.any(signs == 254):
        raise AssertionError("invalid device face")
    # Conservative recovery. A single unresolved sign reruns the whole
    # stage exactly on the host, so charge this even for rare cases.
    missing = signs == 0
    retries = int(missing.sum())
    if retries:
        signs[missing] = cpu(p, w, mesh, 4, True)[missing]
    return signs, retries


def tie_control(lib):
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    c = np.array([[0, 1, 2, 3], [4, 2, 1, 3]], dtype="i4")
    peers = np.array([[1, -1, -1, -1], [0, -1, -1, -1]], dtype="i4")
    slots = np.array([[0, -1, -1, -1]] * 2, dtype="i1")
    drv = device(lib, 5, 2)
    try:
        for w in (np.empty(0), np.zeros(5)):
            for mixed in (False, True):
                signs, count = gpu(drv, p, w, (c, peers, slots), mixed)
                np.testing.assert_equal(signs, [3] + [255] * 7)
                if count != 1:
                    raise AssertionError("tie was not deferred")
    finally:
        checked(drv.close_faces())


def validate(p, w, mesh, record):
    c, n, k = mesh[:3]
    canon = np.sort(c, axis=1)
    if digest(canon[np.lexsort(canon.T[::-1])].astype("<u8")) != record["canonical"]:
        raise AssertionError("changed canonical cells")
    np.testing.assert_array_equal(mesh.hidden, np.setdiff1d(np.arange(len(p)), c))
    if np.any(np.linalg.det(p[c[:, 1:]] - p[c[:, :1]]) <= 0):
        raise AssertionError("bad orientation")
    np.testing.assert_array_equal(n == -1, k == -1)
    row, col = np.nonzero(n >= 0)
    j = n[row, col]
    s = k[row, col]
    np.testing.assert_array_equal(n[j, s], row)
    np.testing.assert_array_equal(k[j, s], col)
    # Independent check of the XOR shortcut on both sides of every face.
    folded = np.bitwise_xor.reduce(c, axis=1)
    np.testing.assert_array_equal(folded[row] ^ folded[j] ^ c[row, col], c[j, s])
    oracle = cpu(p, w, mesh, 4, True)
    expected = np.where(n > np.arange(len(c))[:, None], 2, 255).astype("u1").ravel()
    np.testing.assert_array_equal(oracle, expected)
    a, b = np.nonzero(n > np.arange(len(c))[:, None])
    sites = np.column_stack((p, w if w.size else np.zeros(len(p))))
    for t in np.linspace(0, len(a) - 1, 64, dtype=int):
        i = a[t]
        q = c[n[i, b[t]], k[i, b[t]]]
        if lifted_sign(sites[[*c[i], q]]) != 2:
            raise AssertionError("independent sign disagreement")
    return oracle


def run(args):
    controls = Path(__file__).parents[2] / "devguide/evidence/controls.jsonl"
    (record,) = [
        r
        for r in map(json.loads, controls.read_text().splitlines())
        if r.get("case") == args.name and r["mode"] == args.mode
    ]
    with np.load(args.packet, allow_pickle=False) as packet:
        p = np.ascontiguousarray(packet["points"], dtype="<f8")
        r = np.ascontiguousarray(packet["radii"], dtype="<f8")
    weighted = args.mode == "weighted"
    w = (r + 1.4) ** 2 if weighted else np.zeros(len(p))
    header = (
        b"OCREG1|points=angstrom:f64x3|weights=angstrom^2:f64|ids=dimensionless:u64\0"
    )
    if digest(header, len(p).to_bytes(8, "little"), p, w) != record["packet"]:
        raise ValueError("wrong input packet")
    if not weighted:
        w = np.empty(0)
        p = p * 0.1

    def build():
        return trx.triangulate(
            p,
            weights=w if weighted else None,
            outputs=["simplices", "neighbors", "neighbor_slots", "hidden"],
            threads=4,
            execution="cpu_spatial",
        )

    mesh = build()
    reference = validate(p, w, mesh, record)
    mesh_digest = digest(*mesh[:3], mesh.hidden)
    count = len(mesh.simplices)
    del mesh
    log = dict(
        **record,
        mesh=mesh_digest,
        signs=digest(reference),
        interior=int(np.count_nonzero(reference == 2)),
        native=digest(Path(trx._native.__file__).read_bytes()),
        cuda=digest(args.lib.read_bytes()),
        cpus=sorted(os.sched_getaffinity(0)),
    )
    start = now()
    drv = device(args.lib, len(p), count)
    log["setup_ns"] = now() - start
    try:
        engines = ("rust1", "rust4", "double", "mixed")
        samples = []
        for i in range(-1, 8):
            order = engines[i % 4 :] + engines[: i % 4]
            if i >= 4:
                order = order[::-1]
            for engine in order:
                retries = 0
                cpu_start = process_time_ns()
                start = now()
                mesh = build()
                built = now()
                if engine.startswith("rust"):
                    signs = cpu(p, w, mesh, int(engine[-1]))
                else:
                    signs, retries = gpu(drv, p, w, mesh, engine == "mixed")
                end = now()
                used = process_time_ns() - cpu_start
                if digest(*mesh[:3], mesh.hidden) != mesh_digest:
                    raise AssertionError("unstable mesh")
                np.testing.assert_array_equal(signs, reference)
                start_release = now()
                del signs, mesh
                release = now() - start_release
                samples.append(
                    dict(
                        round=i,
                        engine=engine,
                        build_ns=built - start,
                        audit_ns=end - built,
                        total_ns=end - start,
                        cpu_ns=used,
                        release_ns=release,
                        retries=retries,
                    )
                )
    finally:
        start = now()
        checked(drv.close_faces())
        log["close_ns"] = now() - start
    log["samples"] = samples
    print(json.dumps(log), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("name")
    parser.add_argument("mode", choices=["plain", "weighted"])
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    run(args)
    tie_control(args.lib)
