"""Native 1, 2 and 4 worker control on the complete post-seed sequence."""

import argparse
import hashlib
import json
from pathlib import Path

from .grid import baseline, prepared
from .resident import control, cpu, signature
from .trajectory import broadcast


def run(args):
    program = hashlib.sha256(args.control.read_bytes()).hexdigest()
    for r in baseline(args.input, args.weighted, args.baseline):
        p, w = prepared(args.input, r)
        results = [cpu(x, w) for x in p]
        if signature(p, results) != r["geometry"]:
            raise ValueError("changed CPU replay")
        record = {
            k: r[k]
            for k in (
                "input",
                "n",
                "batch",
                "length",
                "weighted",
                "input_digest",
                "native",
                "geometry",
            )
        }
        ns = control(args.control, p[1:], broadcast(p[1:], w), results[1:], 3)
        record.update(control=program, ns=ns)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument(
        "--baseline", type=Path, help="trajectory JSONL from this native build"
    )
    run(parser.parse_args())
