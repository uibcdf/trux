"""Measure one mesh in a fresh Linux process. Pass profile and angstrom NPZ."""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import process_time_ns

import numpy as np
import tetrarex as trx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["minimal", "topology", "regular"])
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    profile, packet = args.profile, args.packet
    native = hashlib.sha256(Path(trx._native.__file__).read_bytes()).hexdigest()
    with np.load(packet, allow_pickle=False) as arrays:
        p, r = (
            np.ascontiguousarray(arrays[k], dtype=float) for k in ("points", "radii")
        )
    if profile == "regular":
        w = (r + 1.4) ** 2
    else:
        p = p * 0.1
        w = None
    start = process_time_ns()
    result = trx.triangulate(p, weights=w, profile=profile)
    cpu_ns = process_time_ns() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    output = hashlib.sha256()
    for item in result:
        if item is not None:
            for array in item if isinstance(item, tuple) else (item,):
                output.update(array)
    print(
        json.dumps(
            dict(
                sites=len(p),
                profile=profile,
                native=native,
                peak_kib=peak,
                cpu_ns=cpu_ns,
                output=output.hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
