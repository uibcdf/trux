"""Prepare power queries from a private instrumented crate and verify the packets."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def adversarial(weighted):
    # Independent five-site problems. Move the last site across its sphere
    # by one ulp, or change only its weight on the exact sphere.
    cases = []
    for e in [-40, 0, 40]:
        side = 2.0**e
        for offset in (0.0, 1024 * side):
            for dz in (
                0.0,
                np.spacing(offset + side),
                -np.spacing(offset + side),
                side / 2,
            ):
                for weight in (
                    [0.0, 2.0**-100, -(2.0**-100), side**2 / 8] if weighted else [0.0]
                ):
                    xyz = (
                        np.array(
                            [
                                [0, 0, 0],
                                [side, 0, 0],
                                [0, side, 0],
                                [0, 0, side],
                                [side, side, side],
                            ]
                        )
                        + offset
                    )
                    xyz[-1, 2] += dz
                    cases.append(np.column_stack((xyz, [0.0] * 4 + [weight])))
    return np.concatenate(cases)


def run(binary, dest, case, packet, weighted, control):
    mode = "weighted" if weighted else "plain"
    prefix = dest / f"{case}-{mode}"
    env = os.environ.copy()
    env.pop("TRX_ADVERSARIAL", None)
    env.pop("TRX_WEIGHTED", None)
    env["TRX_PREFIX"] = str(prefix)
    if weighted:
        env["TRX_WEIGHTED"] = "1"
    if packet is None:
        data = adversarial(weighted)
        env["TRX_ADVERSARIAL"] = "1"
    else:
        with np.load(packet, allow_pickle=False) as incoming:
            p = np.ascontiguousarray(incoming["points"], dtype="<f8")
            w = (
                (np.asarray(incoming["radii"], dtype="<f8") + 1.4) ** 2
                if weighted
                else np.zeros(len(p))
            )
        header = b"OCREG1|points=angstrom:f64x3|weights=angstrom^2:f64|ids=dimensionless:u64\0"
        raw = header + len(p).to_bytes(8, "little") + p.tobytes() + w.tobytes()
        if digest(raw) != control["packet"]:
            raise ValueError("unexpected molecular packet")
        data = np.column_stack((p if weighted else p * 0.1, w))
    data.astype("<f8").tofile(prefix.with_suffix(".points"))
    result = subprocess.run(
        [
            binary,
            "--exact",
            "predicates::probe::capture",
            "--nocapture",
            "--test-threads=1",
        ],
        env=env,
        text=True,
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    row = json.loads(result.stderr)
    if packet is not None:
        cells = np.fromfile(prefix.with_suffix(".cells"), dtype="<i4").reshape(-1, 4)
        if not weighted:
            cells.sort(axis=1)
            cells = cells[np.lexsort(cells.T[::-1])]
        if digest(cells.astype("<u8")) != control["canonical"]:
            raise ValueError("canonical mesh changed")
        row["canonical"] = control["canonical"]
    row["name"] = prefix.name
    row["trace"] = digest(prefix.with_suffix(".trace").read_bytes())
    row["binary"] = digest(binary.read_bytes())
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--qn", type=Path)
    parser.add_argument("--cna", type=Path)
    args = parser.parse_args()
    controls = Path(__file__).resolve().parents[2] / "devguide/evidence/controls.jsonl"
    ref = {
        (d["case"], d["mode"] == "weighted"): d
        for d in map(json.loads, controls.read_text().splitlines()[1:])
    }
    for name, path in [("stress", None), ("5CNA", args.cna), ("QN", args.qn)]:
        if path is None and name != "stress":
            continue
        for use_weights in (False, True):
            run(
                args.binary.resolve(),
                args.dest.resolve(),
                name,
                path,
                use_weights,
                ref.get((name, use_weights)),
            )
