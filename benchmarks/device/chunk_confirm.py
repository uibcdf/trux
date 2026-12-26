"""Rotate chunk sizes and transfer policies on the same complete sequence."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns as now

import trux as trx

from .chunk_inputs import generate
from .chunks import checked
from .stream import Session
from .whole import load, orders

SETTINGS = {
    7232: ((9, 2), (12, 2), (18, 2), (32, 2), (18, 0), (36, 0)),
    36193: ((3, 2), (4, 2), (6, 2), (3, 0), (6, 0), (7, 0)),
}


def run(directory, path, reference):
    ref = json.loads(reference.read_text())
    n = ref["n"]
    xyz, w, digest = generate(path, n, True)
    if (
        path.name != ref["input"]
        or digest != ref["input_digest"]
        or ref["native"] != trx.provider_info().native_sha256
    ):
        raise ValueError("changed input or provider")
    gpu, hashes = load(directory, ["b5"])
    lib = gpu["b5"].path
    ids = ref["frames"]
    with Session(lib, n, weights=w) as warm:
        checked(warm, xyz[:1], ids[:1], False)
    records = []
    for order in orders(SETTINGS[n]):
        for width, depth in order:
            start = now()
            with Session(
                lib, n, weights=w, frames=width, reuse_candidates=True, buffers=depth
            ) as session:
                opened = now() - start
                seed = checked(session, xyz[:1], ids[:1], False)
                elapsed = checked(session, xyz[1:], ids[1:], True)
                start = now()
            closed = now() - start
            records.append(
                dict(
                    width=width,
                    buffers=depth,
                    device=session.device_bytes,
                    pinned=session.pinned_bytes,
                    open_ns=opened,
                    seed_ns=seed,
                    ns=elapsed,
                    close_ns=closed,
                )
            )
    print(
        json.dumps(
            dict(
                input=ref["input"],
                n=n,
                native=ref["native"],
                weighted=True,
                mode="mixed",
                input_digest=digest,
                frames=ids,
                programs=hashes,
                trials=records,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    run(args.directory, args.input, args.reference)
