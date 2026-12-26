"""Record the CUDA kernels used on both sides of a partial batch."""

import argparse
import ctypes as ct
import hashlib
import json
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from tempfile import TemporaryFile

import trux as trx

from .elect_sessions import SITES, inputs
from .resident import signature
from .resident_report import rows
from .split_code import decode
from .stream import Session
from .whole import load


@contextmanager
def trace(lib):
    lib.start_trace.argtypes = [ct.c_int]
    lib.stop_trace.argtypes = []
    with TemporaryFile(mode="w+") as out:
        if error := lib.start_trace(out.fileno()):
            raise RuntimeError(f"CUPTI subscribe failed ({error})")
        try:
            yield out
        finally:
            if error := lib.stop_trace():
                raise RuntimeError(f"CUPTI unsubscribe failed ({error})")


def verify(trials, kernels):
    for t, ref in zip(trials, rows("elect_sessions"), strict=True):
        mode = ref["mode"]
        if any(t[k] != ref[k] for k in ("mode", "weighted", "geometry")):
            raise ValueError("wrong trace input or output")
        if t["status"] != ref["results"]["e4096"][-1]["status"]:
            raise ValueError("unexpected recovery")
        # One live update, a five-frame chunk at capacity two, then
        # another live update. The 4097th site uses the claim kernel.
        order = product((1, 2, 2, 1, 1), (1, 0))
        for (width, rows_, symbol), (frames, elect) in zip(
            t["launches"], order, strict=True
        ):
            deferred = int(mode != "single" and frames > 1)
            if (
                rows_ != frames
                or width != (64 if elect else 1)
                or symbol not in kernels
                or decode(symbol) != (mode, elect, deferred)
            ):
                raise ValueError(
                    f"unexpected CUDA dispatch for {mode} at {frames} frames"
                )


def run(directory, code):
    lib = ct.CDLL(str((directory / "trace.so").resolve()))
    devices, programs = load(directory, ["split"])
    if programs["split"] != code["programs"]["split"]:
        raise ValueError("different trace target")
    programs["trace"] = hashlib.sha256(
        (directory / "trace.so").read_bytes()
    ).hexdigest()
    trials = []
    for weighted, mode, p, w in inputs(SITES):
        with Session(
            devices["split"].path,
            SITES,
            frames=2,
            weights=w,
            mode=mode,
            reuse_candidates=True,
            buffers=2,
            compact=True,
        ) as session:
            with trace(lib) as out:
                first = session.update(p[0])
                chunk = session.sequence(p)
                status = session.last_stats[:, 0].tolist()
                last = session.update(p[-1])
                out.seek(0)
                launches = [
                    [int(x), int(y), symbol]
                    for x, y, symbol in (line.split() for line in out)
                ]
        for i, frame in ((0, first), (4, last)):
            if signature(p[[i]], [frame]) != signature(p[[i]], [chunk[i]]):
                raise ValueError("changed live result")
        trials.append(
            dict(
                mode=mode,
                weighted=weighted,
                geometry=signature(p, chunk),
                status=status,
                launches=launches,
            )
        )
    verify(trials, code["kernels"]["split"])
    print(
        json.dumps(
            dict(
                programs=programs,
                native=trx.provider_info().native_sha256,
                trials=trials,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("code", type=Path)
    args = parser.parse_args()
    run(args.directory, json.loads(args.code.read_text()))
