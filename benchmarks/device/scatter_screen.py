"""Screen spatial schedules before charging their mapping costs."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from .collect import Collector
from .live_bench import sequence
from .scatter import POLICIES, order
from .stream import Session
from .sustain_bench import check_mesh
from .whole import load


def run(directory, path, policies):
    ref, p, w = sequence(path, True)
    devices, programs = load(directory, ["round"])
    collect = Collector(directory / "collect.so")
    programs["collect"] = collect.digest
    n = ref["n"]
    for name in policies:
        ids = order(p[0], name)
        times = []
        stats = []
        results = []
        with Session(
            devices["round"].path,
            n,
            weights=w[ids],
            mode="mixed",
            reuse_candidates=True,
            collect=collect,
        ) as session:
            for i in range(9):
                x = p[i, ids]
                start = now()
                out = session.update(x)
                times.append(now() - start)
                stats.append(session.last_stats[0].tolist())
                results.append(out)
        for i, (cells, hidden) in enumerate(results):
            if check_mesh(p[i], (ids[cells], np.sort(ids[hidden]))) != ref["frames"][i]:
                raise ValueError("changed geometry")
        print(
            json.dumps(
                dict(
                    n=n,
                    policy=name,
                    native=ref["native"],
                    programs=programs,
                    input_digest=ref["input_digest"],
                    ns=times,
                    status=stats,
                    geometry=ref["frames"][:9],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--policies", nargs="+", default=POLICIES)
    args = parser.parse_args()
    run(args.directory, args.input, args.policies)
