"""Measure how casting prepared inputs to binary32 changes the actual mesh."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.device.verify import digest, lifted_sign, trace


def canonical(prefix):
    cells = np.fromfile(prefix.with_suffix(".cells"), dtype="<i4").reshape(-1, 4)
    cells.sort(axis=1)
    return np.ascontiguousarray(cells[np.lexsort(cells.T[::-1])].astype("<u8"))


def witnesses(removed, added, points, rounded):
    """Find a fifth site with an exact power sign change across the two inputs."""
    found = []
    for tet in removed:
        sites = set(map(int, tet))
        adjacent = (other for other in added if len(sites.intersection(other)) == 3)
        candidates = sorted(set().union(*adjacent) - sites)
        for vertex in candidates:
            ids = [*map(int, tet), int(vertex)]
            old = lifted_sign(points[ids])
            new = lifted_sign(rounded[ids])
            if {old, new} == {1, 2}:
                found.append(dict(ids=ids, original=old, rounded=new))
                break
    return found


def compare(work, probe, cpu):
    name = cpu["name"]
    p, ids, oracle = trace(work, cpu)
    rounded = p.astype("<f4").astype("<f8")
    row = dict(
        name=name,
        trace=cpu["trace"],
        rounded=digest(rounded),
        changed_sites=int(np.count_nonzero((p != rounded).any(axis=1))),
        sites=len(p),
        binary=digest(probe.read_bytes()),
    )
    if name.startswith("stress-"):
        signs = np.array([lifted_sign(rounded[q]) for q in ids], dtype="u1")
        row.update(
            changed_signs=int(np.count_nonzero(signs != oracle)),
            new_ties=int(np.count_nonzero((signs == 3) & (oracle != 3))),
            lost_ties=int(np.count_nonzero((signs != 3) & (oracle == 3))),
        )
        return row

    # The original input is retained separately. Run the same Rust code with
    # exactly widened binary32 values and full integer recovery.
    prefix = work / ("rounded-" + name)
    rounded.tofile(prefix.with_suffix(".points"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRX_")}
    env["TRX_PREFIX"] = str(prefix)
    if cpu["weighted"]:
        env["TRX_WEIGHTED"] = "1"
    child = subprocess.run(
        [
            probe,
            "--exact",
            "predicates::probe::capture",
            "--nocapture",
            "--test-threads=1",
        ],
        env=env,
        text=True,
        capture_output=True,
    )
    if child.returncode:
        raise RuntimeError(child.stdout + child.stderr)
    if json.loads(child.stderr)["sites"] != len(p):
        raise ValueError("probe did not receive the expected sites")
    before = canonical(work / name)
    after = canonical(prefix)
    if digest(before) != cpu["canonical"]:
        raise ValueError("baseline mesh mismatch")
    # Compare each complete four-site key, without a hash collision assumption.
    a, b = [c.view("V32").ravel() for c in (before, after)]
    _, common_a, common_b = np.intersect1d(
        a, b, assume_unique=True, return_indices=True
    )
    removed = np.delete(before, common_a, axis=0)
    added = np.delete(after, common_b, axis=0)
    row.update(
        before=len(a),
        after=len(b),
        removed=len(removed),
        added=len(added),
        witnesses=witnesses(removed, added, p, rounded)
        if len(removed) <= 100
        else None,
        changed_visibility=int(np.setxor1d(before, after).size),
        original_cells=digest(before),
        rounded_cells=digest(after),
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("probe", type=Path)
    args = parser.parse_args()
    for record in map(json.loads, (args.work / "cpu.jsonl").read_text().splitlines()):
        print(
            json.dumps(compare(args.work.resolve(), args.probe.resolve(), record)),
            flush=True,
        )
