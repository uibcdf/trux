"""Exercise narrow transfer slots on partial groups and after strict recovery."""

import argparse
import ctypes as ct
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .collect import Collector
from .grid_controls import data
from .hint_reference import reference
from .hybrid import HybridSession
from .resident import MODES, signature
from .stream import Session, bind, check
from .trajectory import broadcast
from .whole import load


def wrong_receiver(session, path, xyz):
    """The old receiver must leave an outstanding narrow slot intact."""
    reject = bind(
        ct.CDLL(str(path)),
        "receive",
        ct.c_void_p,
        ct.c_uint,
        ct.c_uint,
        ct.c_void_p,
        ct.POINTER(ct.c_void_p),
    )
    p = xyz[:1]
    check(session._submit(session._handle, 0, p.ctypes.data, 1, session._step))
    ptr = ct.c_void_p()
    if (
        reject(session._handle, 0, 1, session._meta.ctypes.data, ct.byref(ptr))
        != b"wrong transfer format"
        or ptr.value
    ):
        raise ValueError("wide receiver accepted narrow data")
    return session._take(0, p)


def run(directory, smoke=False):
    devices, programs = load(directory, ["round"])
    lib = devices["round"].path
    copy = Collector(directory / "collect.so")
    programs["collect"] = copy.digest
    for weighted, mode in product((False, True), MODES):
        if smoke and not (weighted and mode == "mixed"):
            continue
        xyz, w = data(mode, weighted, False)
        x = np.concatenate((xyz, xyz[:2]))
        meshes, digest, disputes = reference(x, broadcast(x, w))
        if disputes:
            raise ValueError("unresolved reference")
        records = []
        for depth, cache, workers in product((1, 2), (False, True), (-1, 0, 1, 2, 3)):
            if smoke and (depth, cache, workers) != (2, True, 0):
                continue
            options = dict(
                weights=w,
                frames=4,
                buffers=depth,
                compact=True,
                reuse_candidates=cache,
                mode=mode,
                collect=None if workers < 0 else copy,
            )
            if workers > 0:
                session = HybridSession(lib, x.shape[1], workers=workers, **options)
            else:
                session = Session(lib, x.shape[1], **options)
            with session:
                first = session.update(x[0])
                if workers > 0:
                    out = session.sequence(x, host_frames=3)
                    status = session.last_stats["status"]
                else:
                    before = wrong_receiver(session, lib, x)
                    out = session.sequence(x[:9])
                    status = session.last_stats[:, 0].tolist()
                    out.extend(session.sequence(x[9:]))
                session.sequence(x[:5], **({"host_frames": 1} if workers > 0 else {}))
            if (
                signature(x, out) != digest
                or signature(x[:1], [first]) != signature(x[:1], meshes[:1])
                or (
                    workers <= 0
                    and signature(x[:1], before) != signature(x[:1], meshes[:1])
                )
                or not status[2] & 1
            ):
                raise ValueError("wrong geometry, format or recovery")
            records.append(
                dict(
                    depth=depth,
                    cache=cache,
                    workers=max(0, workers),
                    fused=workers >= 0,
                    status=status,
                    device=session.device_bytes,
                    pinned=session.pinned_bytes,
                )
            )
        print(
            json.dumps(
                dict(
                    native=trx.provider_info().native_sha256,
                    programs=programs,
                    weighted=weighted,
                    mode=mode,
                    geometry=digest,
                    records=records,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.smoke)
