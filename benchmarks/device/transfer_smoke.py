"""Run all kernels under racecheck with a four-frame group and a singleton."""

import json
from pathlib import Path

import trux as trx

from benchmarks.device.collect import Collector
from benchmarks.device.grid_controls import data
from benchmarks.device.hint_reference import reference
from benchmarks.device.resident import signature
from benchmarks.device.stream import Session
from benchmarks.device.trajectory import broadcast
from benchmarks.device.whole import load


def run(directory):
    devices, programs = load(directory, ["round"])
    collect = Collector(directory / "collect.so")
    programs["collect"] = collect.digest
    p, w = data("mixed", True, True)
    _, digest, disputes = reference(p, broadcast(p, w))
    with Session(
        devices["round"].path,
        p.shape[1],
        weights=w,
        frames=4,
        buffers=2,
        reuse_candidates=True,
        compact=True,
        collect=collect,
    ) as session:
        session.update(p[0])
        result = session.sequence(p)
        flags = session.last_stats[:, 0].tolist()
    if disputes or any(flags) or signature(p, result) != digest:
        raise ValueError("small sequence changed")
    print(
        json.dumps(
            dict(
                programs=programs,
                native=trx.provider_info().native_sha256,
                geometry=digest,
                status=flags,
            )
        )
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
