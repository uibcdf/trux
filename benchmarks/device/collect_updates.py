"""Reuse one writable positions array around a real two-worker CPU split."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .collect import Collector
from .elect_sessions import inputs
from .hint_reference import reference
from .resident import signature
from .resident_report import rows
from .sustain import SustainedSession
from .whole import load


def exercise(lib, collect, p, w, mode, expected):
    frame = np.empty_like(p[0])
    chunk = np.tile(p, (3, 1, 1))
    weights = None if w is None else w.copy()
    with SustainedSession(
        lib,
        len(frame),
        frames=2,
        workers=2,
        buffers=2,
        weights=weights,
        mode=mode,
        reuse_candidates=True,
        collect=collect,
    ) as session:
        if weights is not None:
            weights.fill(np.nan)
        live, status = [], []
        for i, x in enumerate(p):
            if i == 2:
                batch = session.sequence(chunk)
                probe = session.last_stats
                if probe["host"] != 2 or not probe["overlap_worker_ns"]:
                    raise ValueError("missing concurrent CPU frames")
                chunk.fill(np.nan)
            np.copyto(frame, x)
            state = vars(session._balance).copy()
            live.append(session.update(frame))
            status.extend(session.last_stats["status"])
            frame.fill(np.nan)
            if state != vars(session._balance):
                raise ValueError("live update changed scheduling")
        np.copyto(frame, p[0])
        try:
            session.update(frame[None])
        except ValueError:
            pass
        else:
            raise ValueError("accepted a chunk as a frame")
    try:
        session.update(frame)
    except RuntimeError:
        pass
    else:
        raise ValueError("accepted an update after close")
    for result in (live, batch[:5], batch[5:10], batch[10:]):
        if signature(p, result) != expected:
            raise ValueError("changed retained meshes")
    return dict(status=status, probe=probe, size=session.device_bytes)


def run(directory):
    devices, programs = load(directory, ["s256"])
    collector = Collector(directory / "collect.so")
    programs["collect"] = collector.digest
    native = trx.provider_info().native_sha256
    for (weighted, mode, p, w), ref in zip(
        inputs(8705), rows("span_sessions"), strict=True
    ):
        batch = None if w is None else np.broadcast_to(w, p.shape[:2])
        _, expected, disputes = reference(p, batch)
        if disputes or ref["geometry"] != expected or ref["native"] != native:
            raise ValueError("changed reference")
        result = exercise(devices["s256"].path, collector, p, w, mode, expected)
        print(
            json.dumps(
                dict(
                    programs=programs,
                    native=native,
                    n=p.shape[1],
                    weighted=weighted,
                    mode=mode,
                    geometry=expected,
                    **result,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
