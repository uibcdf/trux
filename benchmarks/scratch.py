"""Single-frame latency on changing coordinates, one CPU and a bounded buffer probe."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import tetrarex as trx
from compare_outputs import load_baseline
from profiles import buffers
from spatial import check, identify
from two_cpu import digest, read


def measure(packet, prior, profile, rounds=16):
    stored = trx._native.scratch_stats
    apis = dict(prior=prior, recycle=trx)
    nbytes, start_hits = stored()
    points = read(packet)[0] * 0.1
    rng = np.random.default_rng(112)
    elapsed = {k: [] for k in apis}
    release = {k: [] for k in apis}
    support = []
    # Include a cold call. Keep input generation and validation outside timing.
    for i in range(rounds + 1):
        p = points + rng.normal(scale=1e-4, size=points.shape)
        sha = []
        for name in apis if i % 2 == 0 else reversed(apis):
            api = apis[name]
            start = perf_counter_ns()
            result = api.triangulate(p, profile=profile, threads=1)
            elapsed[name].append(perf_counter_ns() - start)
            sha.append(digest(*buffers(result)))
            if name == "prior":
                support.append(check(result, profile, p))
            start = perf_counter_ns()
            del result
            release[name].append(perf_counter_ns() - start)
        if sha[0] != sha[1]:
            raise ValueError("frame output mismatch")
    after, hits = stored()
    if nbytes != 0 or hits - start_hits != rounds or not 0 < after <= 16 * 1024**2:
        raise ValueError("expected a cold start followed by bounded reuse")
    if len(set(support)) < 2:
        raise ValueError("expected at least one support change")
    return dict(
        sites=len(points),
        input_nm=digest(points),
        threads=1,
        profile=profile,
        native={k: identify(v) for k, v in apis.items()},
        retained_bytes=after,
        hits=hits,
        distinct_supports=len(set(support)),
        elapsed_ns=elapsed,
        release_ns=release,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("profile", choices=["connectivity", "topology"])
    args = parser.parse_args()
    if len(os.sched_getaffinity(0)) != 1:
        parser.error("pin to one CPU")
    print(json.dumps(measure(args.packet, load_baseline(args.baseline), args.profile)))
