"""Exercise caller-order labels, cached weights and strict recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
import trux as trx

from .collect import Collector
from .elect_sessions import inputs
from .grid_controls import data, failed_batch, replay
from .hint_reference import reference
from .resident import signature
from .ridge_exact import PREFIX, sites
from .scatter import NativePlan, plan
from .stream import Session
from .trajectory import broadcast
from .whole import load

BUILDS = ("rotate", "batch")
SETTINGS = ((0, False, False), (1, True, False), (2, False, True), (2, True, True))


def bad_orders(lib):
    good = np.arange(8, dtype="u2")
    for a in (good[:-1], good.astype("u4"), good[None]):
        try:
            with Session(lib, len(good), site_order=a):
                raise AssertionError("invalid order accepted")
        except ValueError as exc:
            if "uint16 index" not in str(exc):
                raise
    for i, j in ((0, 4), (5, 6), (7, 8)):
        a = good.copy()
        a[i] = j
        if not i:
            a[j] = i
        try:
            with Session(lib, len(good), site_order=a):
                raise AssertionError("invalid permutation accepted")
        except RuntimeError as exc:
            if str(exc) != "invalid site order":
                raise


def adversarial(lib, weighted, mode, planner):
    dtype = "f4" if mode == "single" else "f8"
    p, w = sites(56, weighted, dtype)
    weights = w if weighted else None
    ids = planner(p)
    if PREFIX + 1 == ids[PREFIX + 1]:
        raise ValueError("hidden control did not move")
    with Session(lib, len(p), mode=mode, weights=weights, site_order=ids) as session:
        mesh = session.update(p)
        digest = signature(p[None], [mesh], True, broadcast(p[None], weights))
        if weighted and PREFIX + 1 not in mesh[1]:
            raise ValueError("lost hidden site")
        status = int(session.last_stats[0, 0])
        if mode != "single" and status:
            raise ValueError("unexpected recovery of hidden control")
    p *= 12
    p[:4] = 2 * np.eye(4, 3)
    p[PREFIX] = 2
    w[:4] = w[PREFIX] = 1
    with Session(
        lib, len(p), mode=mode, weights=weights, site_order=planner(p)
    ) as session:
        try:
            session.update(p)
        except trx.GeometryError as exc:
            if str(exc) != "exact power tie":
                raise
        else:
            raise ValueError("missed exact tie")
        tie, finite, _ = session.last_stats[0].tolist()
        if not tie or finite:
            raise ValueError("partial result on exact tie")
    return dict(geometry=digest, hidden=mesh[1].tolist(), status=status, tie=tie)


def exercise(lib, p, w, mode, expected, collector, smoke, planner):
    runs = []
    for depth, reuse, compact in SETTINGS[-1:] if smoke else SETTINGS:
        ids = planner(p[0])
        fixed = None if w is None else w.copy()
        with Session(
            lib,
            p.shape[1],
            frames=2,
            weights=fixed,
            mode=mode,
            site_order=ids,
            buffers=depth,
            reuse_candidates=reuse,
            compact=compact,
            collect=collector if compact else None,
        ) as session:
            ids.fill(0)
            if fixed is not None:
                fixed.fill(np.nan)
            first = session.update(p[0])
            status = [int(session.last_stats[0, 0])]
            out = session.sequence(p)
            status.extend(session.last_stats[:, 0].tolist())
        if signature(p, out) != expected or signature(p[:1], [first]) != signature(
            p[:1], out[:1]
        ):
            raise ValueError("changed frame or ID")
        if mode != "single" and any(status):
            raise ValueError("unexpected recovery")
        runs.append(dict(buffers=depth, reuse=reuse, compact=compact, status=status))
    return runs


def run(directory, smoke, tiny=False, native_plan=False):
    devices, programs = load(directory, BUILDS)
    planner = plan
    if native_plan:
        planner = NativePlan(directory / "planner.so")
        programs["planner"] = planner.digest
    copy = Collector(directory / "collect.so")
    programs["collect"] = copy.digest
    for device in devices.values():
        bad_orders(device.path)
    n = 8 if tiny else (259 if smoke else 4097)
    for weighted, mode, p, w in inputs(n):
        if tiny and np.array_equal(planner(p[0]), np.arange(n)):
            raise ValueError("tiny permutation did not move any ID")
        _, expected, disputes = reference(p, broadcast(p, w))
        if disputes:
            raise ValueError("reference disagreement")
        x, y = data(mode, weighted, False)
        _, digest, disputes = reference(x, broadcast(x, y))
        if disputes:
            raise ValueError("grid reference disagreement")
        order = planner(x[0])
        results = {
            name: dict(
                runs=exercise(device.path, p, w, mode, expected, copy, smoke, planner),
                control=adversarial(device.path, weighted, mode, planner),
                grid=digest,
                flat=replay(
                    device.path, mode, x, y, digest, 2, True, 7, site_order=order
                ),
                drained=failed_batch(device.path, mode, x, site_order=order)
                if not weighted
                else None,
            )
            for name, device in devices.items()
        }
        print(
            json.dumps(
                dict(
                    programs=programs,
                    native=trx.provider_info().native_sha256,
                    n=n,
                    weighted=weighted,
                    mode=mode,
                    geometry=expected,
                    results=results,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--tiny", action="store_true")
    parser.add_argument("--native-plan", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.smoke, args.tiny, args.native_plan)
