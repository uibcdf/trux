"""Record every exhaustive scan, even between sampled sign audits."""

import argparse
import hashlib
import json
from pathlib import Path

import trux as trx

from .exclusion import execute, readback
from .resident import molecular
from .resident_report import rows
from .waves import check_schedule, drain
from .whole import load

WIDTHS = {"w128": 128, "g224": 224, "g256": 256, "s256": 256}


def run(directory, path):
    devices, programs = load(directory, ["audit_" + k for k in WIDTHS])
    (ref,) = (
        r
        for r in rows("block")
        if r["input"] == path.name and r["weighted"] and r["bits"] == 64
    )
    n = ref["n"]
    p, w = molecular(path, True, 1, n)
    if (
        hashlib.sha256(p.tobytes() + w.tobytes()).hexdigest() != ref["input_digest"]
        or trx.provider_info().native_sha256 != ref["native"]
    ):
        raise ValueError("changed input or CPU build")
    results = {}
    for name, width in WIDTHS.items():
        gpu = devices["audit_" + name]
        _, s = execute(gpu, p, w, "mixed", n, ref["geometry"])
        schedule, _ = drain(gpu)
        check_schedule(f"b{width}", schedule, n)
        if s[0, 0] or schedule["excluded"] != schedule["pairs"]:
            raise ValueError("incomplete audit")
        count, size, largest = map(int, readback(gpu, "drain_scans", 3, "u8"))
        results[name] = dict(
            scans=count,
            slots=size,
            largest=largest >> 32,
            site=largest & 0xFFFFFFFF,
            retries=int(s[0, 2]),
            schedule=schedule,
        )
    record = {
        k: ref[k]
        for k in ("input", "input_digest", "geometry", "n", "weighted", "native")
    }
    print(
        json.dumps(dict(**record, mode="mixed", programs=programs, results=results)),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    run(args.directory, args.input)
