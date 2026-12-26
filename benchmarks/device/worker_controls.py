"""Validate real GPU and CPU work under cold and forced wide host splits."""

import argparse
import json
from contextlib import nullcontext
from itertools import product
from pathlib import Path

import numpy as np
import trux as trx

from .adaptive import AdaptiveSession
from .collect import Collector
from .grid_controls import data
from .hint_reference import reference
from .overlap import OverlapSession
from .resident import MODES, signature
from .rounds import MarginSession
from .steady import SteadySession
from .sustain import RateSession, WorkerSession
from .sustain_bench import separate_cores
from .trajectory import broadcast
from .whole import load

TRANSFERS = ((0, False), (1, False), (1, True), (2, False), (2, True))


def inputs(mode, weighted):
    points, w = data(mode, weighted, False)
    # The flat third frame belongs to the device under both splits.
    return np.concatenate((points, points, points[:5])), w


def fail_then_reuse(session, xyz):
    invalid = xyz.copy()
    invalid[-1, 0, 0] = np.nan
    try:
        session.sequence(invalid)
    except ValueError as exc:
        if "validated input range" not in str(exc):
            raise
    else:
        raise ValueError("unvalidated CPU tail")
    invalid[-1] = xyz[-1]
    invalid[-1, -1] = invalid[-1, 0]
    try:
        session.sequence(invalid)
    except trx.GeometryError as exc:
        if exc.code != "duplicate_position" or "CPU frame 24" not in exc.__notes__[0]:
            raise
    else:
        raise ValueError("missing CPU failure")
    if session.last_stats is not None:
        raise ValueError("exposed partial results")


def run(
    directory,
    *,
    rate=False,
    steady=False,
    adaptive=False,
    overlap=False,
    margin=False,
    placement=False,
):
    session_cls = RateSession if rate else WorkerSession
    placement_context = separate_cores if placement else nullcontext
    if steady or placement:
        session_cls = SteadySession
    if margin:
        session_cls = MarginSession
    if adaptive or overlap:
        session_cls = OverlapSession if overlap else AdaptiveSession
    measured = adaptive or overlap
    devices, programs = load(directory, ["round"])
    copy = Collector(directory / "collect.so")
    programs["collect"] = copy.digest
    for weighted, mode in product((False, True), MODES):
        xyz, w = inputs(mode, weighted)
        _, digest, disputes = reference(xyz, broadcast(xyz, w))
        if disputes:
            raise ValueError("reference disagreement")
        trials = []
        for workers, (depth, compact), cache in product(
            (1, 2, 3), TRANSFERS, (False, True)
        ):
            fixed = None if w is None else w.copy()
            with session_cls(
                devices["round"].path,
                xyz.shape[1],
                frames=4,
                workers=workers,
                mode=mode,
                weights=fixed,
                buffers=depth,
                compact=compact,
                reuse_candidates=cache,
                collect=copy,
            ) as session:
                if fixed is not None:
                    fixed.fill(np.nan)
                with placement_context(session):
                    first = session.sequence(xyz)
                cold = session.last_stats
                model = session._balance
                if (
                    cold["host"] != cold.get("capacity", workers)
                    or model.frame_ns is not None
                    or model.wave_ns is not None
                ):
                    raise ValueError("trained on recovery")
                # Deliberate timing injection for coverage. The computed
                # outputs still come from the real host and device workers.
                models = session._models.values() if measured else [model]
                for estimator in models:
                    estimator.observe(
                        dict(
                            host=estimator.workers,
                            device=20,
                            host_span_ns=1,
                            device_ns=2000,
                            status=[0] * 20,
                        )
                    )
                if not weighted:
                    with placement_context(session):
                        fail_then_reuse(session, xyz)
                with placement_context(session):
                    second = session.sequence(xyz)
                wide = session.last_stats
                capacity = wide.get("capacity", workers)
                if wide["host"] != 8 // capacity * capacity or any(
                    m.wave_ns != 1 for m in models
                ):
                    raise ValueError("wrong split or timing contamination")
                outputs = [first, second]
                if steady or margin or placement:
                    for budget in (1, workers):
                        session.set_workers(budget)
                        with placement_context(session):
                            outputs.append(session.sequence(xyz))
                        count = wide["host"] if budget == workers else budget
                        if (
                            session.last_stats["host"] != count
                            or session.last_stats["workers"] > budget
                        ):
                            raise ValueError("wrong worker budget")
                    if session._balance is not model or model.wave_ns != 1:
                        raise ValueError("lost saved CPU estimate")
            if any(signature(xyz, result) != digest for result in outputs):
                raise ValueError("changed geometry after reuse")
            trials.append(
                dict(
                    workers=workers,
                    **(
                        {"capacities": [cold["capacity"], wide["capacity"]]}
                        if measured
                        else {}
                    ),
                    buffers=depth,
                    compact=compact,
                    cache=cache,
                    device=session.device_bytes,
                    pinned=session.pinned_bytes,
                    cold=cold["status"],
                    wide=wide["status"],
                )
            )
        print(
            json.dumps(
                dict(
                    **({"route": "rate"} if rate else {}),
                    **({"route": "steady"} if steady else {}),
                    **({"route": "adaptive"} if adaptive else {}),
                    **({"route": "overlap"} if overlap else {}),
                    **({"route": "margin"} if margin else {}),
                    **({"route": "placement"} if placement else {}),
                    weighted=weighted,
                    mode=mode,
                    geometry=digest,
                    trials=trials,
                    native=trx.provider_info().native_sha256,
                    programs=programs,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--rate", action="store_true")
    policy.add_argument("--steady", action="store_true")
    policy.add_argument("--adaptive", action="store_true")
    policy.add_argument("--margin", action="store_true")
    policy.add_argument("--overlap", action="store_true")
    policy.add_argument("--placement", action="store_true")
    args = parser.parse_args()
    run(
        args.directory,
        rate=args.rate,
        steady=args.steady,
        adaptive=args.adaptive,
        overlap=args.overlap,
        margin=args.margin,
        placement=args.placement,
    )
