"""Compare fixed permutation costs and audit wasted work on saved frames."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .chunk_inputs import geometry
from .collect import Collector
from .exclusion import readback
from .real_stream import measure, validate
from .scatter import NativePlan
from .scatter_audit import measure as audit
from .scatter_file import shuffled
from .stream import Session
from .trajectory_inputs import SOURCES, inputs
from .waves import check_schedule
from .whole import load

POLICIES = ("shuffle", "spatial")
HINTS = ("fresh", "cached")


def random_plan(p):
    return shuffled(len(p))


def run(directory, arrays, refs, audit_order, hints):
    for source in SOURCES:
        with np.load(arrays / f"{source}.npz", allow_pickle=False) as packet:
            p, w, digest = inputs(packet, True, "mixed")
        (ref,) = (
            r
            for r in refs
            if r["name"] == source and r["weighted"] and r["mode"] == "mixed"
        )
        if digest != ref["input_digest"]:
            raise ValueError("changed input")
        plan = NativePlan(directory / "planner.so")
        name = "audit_trajectory" if audit_order else "rotate"
        devices, programs = load(directory, [name])
        device = devices[name]
        programs["planner"] = plan.digest
        n = ref["n"]
        xs = p[0]
        runs = []
        if audit_order:
            indices = (0, len(p) - 1)
            maps = (("file", None), ("shuffle", random_plan(xs)), ("spatial", plan(xs)))
            for i in indices:
                for key, sites in maps:
                    readback(device, "drain_scans", 3, "u8")
                    mesh, t = audit(device, p[i], w, "mixed", sites)
                    count, slots, _ = map(int, readback(device, "drain_scans", 3, "u8"))
                    check_schedule("b64", t["schedule"], n)
                    if geometry(p[i], mesh) != ref["frames"][i]:
                        raise ValueError("incorrect audited mesh")
                    runs.append(
                        dict(policy=key, frame=i, scans=count, slots=slots, **t)
                    )
        else:
            copy = Collector(directory / "collect.so")
            programs["collect"] = copy.digest
            chunks = [p[i : i + 1] for i in range(1, len(p))]
            indices = [[i] for i in range(1, len(p))]
            policies = HINTS if hints else POLICIES
            for policy in policies:
                fn = random_plan if policy == "shuffle" else plan
                with Session(
                    device.path, n, weights=w, mode="mixed", site_order=fn(xs)
                ) as warm:
                    until = now() + 200_000_000
                    while now() < until:
                        warm.update(xs)
            for names in (policies, policies[::-1]) * 2:
                for policy in names:
                    fn = random_plan if policy == "shuffle" else plan
                    t, seed, out = measure(
                        device.path,
                        p,
                        w,
                        chunks,
                        "mixed",
                        "live",
                        "direct",
                        fn,
                        copy,
                        reuse=policy != "fresh",
                    )
                    validate(seed, out, p, indices, ref["frames"])
                    runs.append(dict(policy=policy, **t))
        print(
            json.dumps(
                dict(
                    name=source,
                    n=n,
                    input_digest=digest,
                    native=ref["native"],
                    programs=programs,
                    trials=runs,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("arrays", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--hints", action="store_true")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    refs = list(map(json.loads, args.reference.read_text().splitlines()))
    run(args.directory, args.arrays, refs, args.audit, args.hints)
