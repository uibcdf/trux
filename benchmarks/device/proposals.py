"""Generate checked weighted proposals for an isolated certificate benchmark."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import tetrarex as trx


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(name, source, dst, n, control):
    with np.load(source, allow_pickle=False) as packet:
        p = np.ascontiguousarray(packet["points"], dtype="<f8")
        weights = (np.asarray(packet["radii"], dtype="<f8") + 1.4) ** 2
    header = (
        b"OCREG1|points=angstrom:f64x3|weights=angstrom^2:f64|ids=dimensionless:u64\0"
    )
    if (
        sha(header + len(p).to_bytes(8, "little") + p.tobytes() + weights.tobytes())
        != control["packet"]
    ):
        raise ValueError("unrecognized prepared packet")
    rng = np.random.default_rng(19463)
    for i in range(n):
        # Synthetic perturbations exercise reuse with different meshes.
        # Each snapshot is a fresh triangulation of the original plus noise.
        xyz = p if i == 0 else p + rng.uniform(-0.002, 0.002, p.shape)
        result = trx.triangulate(
            xyz, weights=weights, profile="regular", execution="cpu_spatial", threads=4
        )
        cells = result.simplices
        np.testing.assert_array_equal(
            result.hidden, np.setdiff1d(np.arange(len(p)), cells)
        )
        canonical = sha(cells.astype("<u8"))
        if i == 0 and canonical != control["canonical"]:
            raise ValueError("different canonical reference")
        raw = (
            struct.pack("<II", len(p), len(cells))
            + xyz.tobytes()
            + weights.tobytes()
            + cells.astype("<u4").tobytes()
        )
        file = dst / f"{name}-{i}.bin"
        file.write_bytes(raw)
        print(
            json.dumps(
                dict(
                    case=name,
                    frame=i,
                    sites=len(p),
                    cells=len(cells),
                    hidden=len(result.hidden),
                    packet=sha(raw),
                    canonical=canonical,
                    native=sha(Path(trx._native.__file__).read_bytes()),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--case", nargs=2, action="append", required=True)
    parser.add_argument("--frames", type=int, default=4)
    args = parser.parse_args()
    controls = Path(__file__).resolve().parents[2] / "devguide/evidence/controls.jsonl"
    ref = {
        d["case"]: d
        for d in map(json.loads, controls.read_text().splitlines())
        if d.get("mode") == "weighted"
    }
    for name, path in args.case:
        prepare(name, path, args.work, args.frames, ref[name])
