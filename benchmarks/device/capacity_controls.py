"""Check deferred transfer allocation, strict recovery and ordered results."""

import argparse
import json
from itertools import product
from pathlib import Path
from unittest.mock import patch

import trux as trx

from .collect import Collector
from .grid_controls import data, failed_batch
from .hint_reference import reference
from .resident import MODES, signature
from .scatter import NativePlan
from .stream import Session
from .trajectory import broadcast
from .whole import load

SETTINGS = ((1, False), (1, True), (2, False), (2, True))


def exercise(library, p, w, mode, planner, copy, depth, compact, reuse):
    ids = planner(p[0])
    with Session(
        library,
        len(ids),
        frames=3,
        weights=w,
        mode=mode,
        site_order=ids,
        buffers=depth,
        compact=compact,
        collect=copy,
        reuse_candidates=reuse,
        defer_buffers=True,
    ) as s:
        initial = [s.device_bytes, s.pinned_bytes]
        first = s.update(p[0])
        repeated = s.sequence(p[:1])
        if [s.device_bytes, s.pinned_bytes] != initial:
            raise ValueError("an individual update reserved transfer slots")
        # Allocation failure before the first submission is retryable.
        # Mock only the allocator response so setup cannot exhaust shared memory.
        if not reuse:
            with patch.object(
                s, "_enable_buffers", return_value=b"forced failure"
            ) as enable:
                try:
                    s.sequence(p[:, :, ::-1])
                except ValueError:
                    enable.assert_not_called()
                else:
                    raise ValueError("accepted a noncontiguous chunk")
                try:
                    s.sequence(p)
                except RuntimeError as e:
                    if str(e) != "forced failure":
                        raise
                    enable.assert_called_once()
                else:
                    raise ValueError("lost the allocation error")
                if [
                    s.device_bytes,
                    s.pinned_bytes,
                ] != initial or s.last_stats is not None:
                    raise ValueError("failed allocation changed session state")
                again = s.update(p[0])
                if signature(p[:1], [again]) != signature(p[:1], [first]):
                    raise ValueError("could not reuse the session after failure")
        out = s.sequence(p)
        flags = s.last_stats[:, 0].tolist()
        allocated = [s.device_bytes, s.pinned_bytes]
        s.sequence(p[1:3])
        if [s.device_bytes, s.pinned_bytes] != allocated:
            raise ValueError("allocated transfer slots twice")
    if signature(p[:1], [first]) != signature(p[:1], repeated):
        raise ValueError("changed seed")
    return dict(
        initial=initial, allocated=allocated, status=flags, geometry=signature(p, out)
    )


def run(directory):
    devices, programs = load(directory, ("batch",))
    lib = devices["batch"].path
    planner = NativePlan(directory / "planner.so")
    copy = Collector(directory / "collect.so")
    programs.update(collect=copy.digest, planner=planner.digest)
    for weighted, mode in product((False, True), MODES):
        p, w = data(mode, weighted, False)
        _, expected, disputes = reference(p, broadcast(p, w))
        if disputes:
            raise ValueError("reference disagreement")
        trials = []
        for (depth, compact), reuse in product(SETTINGS, (False, True)):
            t = exercise(lib, p, w, mode, planner, copy, depth, compact, reuse)
            if t["geometry"] != expected or not t["status"][2] & 1:
                raise ValueError("changed result or failed to recover flat seed")
            trials.append(dict(buffers=depth, compact=compact, reuse=reuse, **t))
        with Session(
            lib, len(p[0]), weights=w, mode=mode, buffers=2, defer_buffers=True
        ) as idle:
            if idle.pinned_bytes:
                raise ValueError("allocated unused transfer slots")
        # A duplicate in a pipelined batch must still drain outstanding work.
        # Use the existing strict failure control with the deferred lifecycle.
        drained = False
        if not weighted:
            drained = failed_batch(
                lib, mode, p, site_order=planner(p[0]), defer_buffers=True
            )
        print(
            json.dumps(
                dict(
                    native=trx.provider_info().native_sha256,
                    programs=programs,
                    n=len(p[0]),
                    weighted=weighted,
                    mode=mode,
                    trials=trials,
                    drained=drained,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
