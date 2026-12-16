"""Find exact witnesses for the changed meshes in the resident experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from .resident import cpu, molecular, signature
from .resident_controls import volume
from .resident_report import rows
from .verify import lifted_sign


def witness(sites, rounded, cell):
    sign = [int(np.sign(volume(p[cell, :3]))) for p in (sites, rounded)]
    if sign[0] != 1:
        raise ValueError("bad original orientation")
    if sign[1] != 1:
        return dict(ids=cell.tolist(), orientation=sign)
    for q in range(len(sites)):
        if q in cell:
            continue
        ids = [*cell.tolist(), q]
        if lifted_sign(rounded[ids]) == 1:
            if lifted_sign(sites[ids]) != 2:
                raise ValueError("missing exact reversal")
            return dict(ids=ids, lifted=[2, 1])
    raise ValueError("unexplained cell change")


def changes(path, original, rounded):
    weighted = original["weighted"]
    p, w = molecular(path, weighted, original["batch"], original["n"])
    sites = np.zeros((*p.shape[:2], 4))
    sites[:, :, :3] = p
    if weighted:
        sites[:, :, 3] = w
    meshes = []
    for data, record in zip(
        (sites, sites.astype("f4")), (original, rounded), strict=True
    ):
        batch = [cpu(x[:, :3], x[:, 3] if weighted else None) for x in data]
        if signature(data[:, :, :3], batch) != record["geometry"]:
            raise ValueError("geometry digest mismatch")
        meshes.append(batch)
    for i, ((a, _), (b, _)) in enumerate(zip(*meshes, strict=True)):
        old = {tuple(sorted(c)): c for c in a}
        new = {tuple(sorted(c)): c for c in b}
        removed = sorted(old.keys() - new.keys())
        added = sorted(new.keys() - old.keys())
        if removed or added:
            yield dict(
                input=path.name,
                weighted=weighted,
                batch=len(p),
                n=len(p[i]),
                frame=i,
                lost=len(removed),
                gained=len(added),
                forward=[
                    witness(sites[i], sites[i].astype("f4"), old[key])
                    for key in removed
                ],
                reverse=[
                    witness(sites[i].astype("f4"), sites[i], new[key]) for key in added
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs=2)
    files = {p.name: p for p in parser.parse_args().inputs}
    gpu = rows("gpu")
    for a, b in zip(gpu[::2], gpu[1::2], strict=True):
        if (
            a["bits"] != 64
            or b["bits"] != 32
            or any(a[k] != b[k] for k in ("input", "weighted", "batch", "n"))
        ):
            raise ValueError("mismatched precision controls")
        if a["geometry"] != b["geometry"]:
            for row in changes(files[a["input"]], a, b):
                print(json.dumps(row))
