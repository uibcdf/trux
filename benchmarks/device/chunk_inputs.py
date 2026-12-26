"""Build fixed-weight test sequences and independent per-frame references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trux as trx

from .hint_reference import reference
from .resident import omitted, signature
from .resident_report import rows
from .trajectory import broadcast, trajectory


def geometry(points, mesh):
    """Digest every oriented cell and hidden ID outside the timed region."""
    cells, hidden = mesh
    if cells.dtype != np.int32 or hidden.dtype != np.int32 or len(points) > 65535:
        raise ValueError("invalid index format")
    if not np.array_equal(hidden, omitted(cells, len(points))):
        raise ValueError("incorrect hidden sites")
    a, b, c, d = points[cells].transpose(1, 0, 2)
    if not (np.sum(np.cross(b - a, c - a) * (d - a), axis=1) > 0).all():
        raise ValueError("invalid orientation")
    # The bounds above make these four 16-bit IDs a lossless cell key.
    keys = np.ascontiguousarray(np.sort(cells, axis=1), dtype="<u2").view("<u8").ravel()
    keys.sort()
    h = hashlib.sha256(np.array([len(keys), len(hidden)], dtype="<u4").tobytes())
    h.update(keys.tobytes())
    h.update(hidden.astype("<i4", copy=False).tobytes())
    return h.hexdigest()


def generate(path, n, weighted):
    # Reach the 262,144-site session limit for both full structures.
    length = max(262144 // n + 1, 13)
    p, w = trajectory(path, weighted, n, length)
    raw = p.tobytes() + (w.tobytes() if w is not None else b"")
    return p, w, hashlib.sha256(raw).hexdigest()


def prepare(path, weighted):
    with np.load(path, allow_pickle=False) as packet:
        n = len(packet["points"])
    (prior,) = (
        r
        for r in rows("trajectory")
        if r["input"] == path.name and r["n"] == n and r["weighted"] == weighted
    )
    p, w, digest = generate(path, n, weighted)
    meshes, full, disputes = reference(p, broadcast(p, w))
    # The historical 5CNA sequence returned to the seed after 23 updates.
    idx = [*range(prior["length"] - 1), len(p) - 1]
    x = p[idx]
    if (
        disputes != prior["disputes"]
        or signature(x, [meshes[i] for i in idx]) != prior["geometry"]
        or hashlib.sha256(
            x.tobytes() + (w.tobytes() if w is not None else b"")
        ).hexdigest()
        != prior["input_digest"]
    ):
        raise ValueError("unmatched CPU or Qhull control")
    return dict(
        input=path.name,
        n=n,
        weighted=weighted,
        length=len(p),
        native=trx.provider_info().native_sha256,
        input_digest=digest,
        geometry=full,
        prior=prior["geometry"],
        disputes=disputes,
        frames=[geometry(x, m) for x, m in zip(p, meshes, strict=True)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.input, args.weighted)))
