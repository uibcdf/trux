"""Control row independence, changing group lengths and pinned buffer reuse."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .grid import ROUTES, programs
from .hint_reference import reference
from .resident import MODES, Device, cpu, signature, unpack
from .stream import Session
from .waves import drain


def data(mode, weighted, short):
    dt = "f4" if mode == "single" else "f8"
    rng = np.random.default_rng(30165)
    n = 45 if short else 131
    x = rng.uniform(-5, 5, (5, n, 3)).astype(dt)
    w = rng.uniform(-1, 1, n).astype(dt) if weighted else None
    x[1] = x[0] + 0.002 * x[1]
    if not short:
        x = np.concatenate([x, x[1:4], x[:2]])
        # Force one flat seed in the middle of a group. Other rows
        # remain valid and must complete in spite of its early exit.
        x[2, :4, 2] = 0
    x[-1] = x[0]
    return x, w


def replay(
    path, mode, x, w, digest, buffers, cache, step, *, frames=3, site_order=None
):
    with Session(
        path,
        x.shape[1],
        weights=w,
        frames=frames,
        mode=mode,
        buffers=buffers,
        reuse_candidates=cache,
        step=step,
        site_order=site_order,
    ) as session:
        if len(x) == 5:
            # Prime the cache and submit a full and a short group together.
            result = [session.update(x[0])]
            flags = session.last_stats[:, 0].tolist()
            result.extend(session.sequence(x[1:]))
            flags.extend(session.last_stats[:, 0].tolist())
        else:
            result = session.sequence(x)
            flags = session.last_stats[:, 0].tolist()
            # Reuse all slots. The original arrays must remain readable.
            session.sequence(x[:4])
    if signature(x, result) != digest or any(status & 8 for status in flags):
        raise ValueError("cross-frame contamination")
    if len(x) > 5 and not flags[2] & 1:
        raise ValueError("missing flat-seed recovery")
    if mode != "single" and any(v for i, v in enumerate(flags) if i != 2):
        raise ValueError("unexpected recovery in a sibling")
    return flags


def failed_batch(path, mode, x, *, site_order=None, defer_buffers=False):
    # Use an ordinary repeated point. The first receive must fail while
    # a second group is queued. Its storage must be drained before close.
    x = x[:5].copy()
    x[1, -1] = x[1, 0]
    try:
        cpu(x[1], None)
    except trx.GeometryError as exc:
        expected = str(exc)
    else:
        raise ValueError("missing strict duplicate error")
    with Session(
        path,
        x.shape[1],
        frames=3,
        mode=mode,
        buffers=2,
        site_order=site_order,
        defer_buffers=defer_buffers,
    ) as session:
        try:
            session.sequence(x)
        except trx.GeometryError as exc:
            if str(exc) != expected:
                raise
        else:
            raise ValueError("missing pipelined error")
        try:
            session.update(x[0])
        except RuntimeError as exc:
            if str(exc) != "session closed":
                raise
        else:
            raise ValueError("failed queue still open")
    return True


def partition(path, mode, weighted):
    # Even the narrowest 16-block row configuration must split this batch
    # on the reference device. Repeat with narrower launches.
    n = 53
    dt = "f4" if mode == "single" else "f8"
    rng = np.random.default_rng(2331)
    x = rng.normal(size=(64, n, 3)).astype(dt)
    w = rng.uniform(-0.1, 0.1, (len(x), n)).astype(dt) if weighted else None
    ref, expected, disputes = reference(x, w)
    gpu = Device(path)
    gpu.path = path.resolve()
    drain(gpu)
    records = []
    for step in (n, 7):
        meta, out = gpu.submit(x, w, mode, step)
        flags = meta[:-1:5].tolist()
        if (
            signature(x, unpack(x, w, meta, out)) != expected
            or disputes
            or any(v & 8 for v in flags)
        ):
            raise ValueError("partition mismatch")
        counts, _ = drain(gpu)
        if mode != "single" and (
            any(flags) or counts["accepted"] != (n - 32) * len(ref)
        ):
            raise ValueError("incomplete row schedule")
        records.append(dict(status=flags, counts=counts))
    return dict(geometry=expected, trials=records)


def run(args):
    hashes = programs(args.directory)
    for weighted, mode in product((True,) if args.smoke else (False, True), MODES):
        x, w = data(mode, weighted, args.smoke)
        _, digest, disputes = reference(
            x, None if w is None else np.broadcast_to(w, x.shape[:2])
        )
        if disputes:
            raise ValueError("unexpected reference disagreement")
        checks = {}
        for name in ("b16",) if args.smoke else (*ROUTES, "audit_b16"):
            trials = []
            options = (
                [(2, True, x.shape[1])]
                if args.smoke
                else product(range(3), (False, True), (7, x.shape[1]))
            )
            for depth, cache, step in options:
                flags = replay(
                    args.directory / (name + ".so"),
                    mode,
                    x,
                    w,
                    digest,
                    depth,
                    cache,
                    step,
                )
                trials.append(dict(buffers=depth, cache=cache, step=step, status=flags))
            checks[name] = trials
        record = dict(
            weighted=weighted,
            mode=mode,
            n=x.shape[1],
            geometry=digest,
            native=trx.provider_info().native_sha256,
            programs=hashes,
            checks=checks,
        )
        if not args.smoke:
            record["partition"] = partition(
                args.directory / "audit_b16.so", mode, weighted
            )
            record["drained"] = failed_batch(args.directory / "b16.so", mode, x)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
