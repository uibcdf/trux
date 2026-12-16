"""Verify the recorded construction matrix and reproduce its binary64 table."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "devguide/evidence"


def rows(name):
    return list(
        map(json.loads, (ROOT / f"resident_{name}.jsonl").read_text().splitlines())
    )


def summary():
    host, other, gpu = map(rows, ("cpu", "again", "gpu"))
    if not len(host) == len(other) == len(gpu) == 32:
        raise ValueError("incomplete measurements")
    seen = set()
    for a, b, g in zip(host, other, gpu, strict=True):
        key = tuple(g[k] for k in ("input", "weighted", "batch", "n", "bits"))
        if key in seen or any(
            a[k] != b[k] or a[k] != g[k] for k in g if k not in ("gpu", "program")
        ):
            raise ValueError("input or geometry mismatch")
        seen.add(key)
        name, weighted, batch, n, bits = key
        workers = ["1"] if batch == 1 else ["1", "2", "4"]
        for row in (a, b):
            if sorted(row["cpu_ns"]) != workers or any(
                len(t) != 5 for t in row["cpu_ns"].values()
            ):
                raise ValueError("incomplete worker series")
        modes = ("double", "mixed") if bits == 64 else ("single", "double", "mixed")
        if set(g["gpu"]) != {f"{m}-{s}" for m in modes for s in (n, 16)}:
            raise ValueError("missing arithmetic mode or step")
        for mode in modes:
            x, y = (g["gpu"][f"{mode}-{s}"] for s in (n, 16))
            if any(x[k] != y[k] for k in ("status", "gpu_cells", "retries")):
                raise ValueError("inconsistent step results")
            if any(len(t[k]) != 5 for t in (x, y) for k in ("submit_ns", "total_ns")):
                raise ValueError("incomplete device series")
            if sum(x["status"].values()) != batch:
                raise ValueError("bad recovery count")
            if mode != "single" and (
                x["status"] != {"0": batch} or x["gpu_cells"] != g["cells"]
            ):
                raise ValueError("unexpected recovery in wide arithmetic")
        if bits == 64:
            times = [min(median(t["cpu_ns"][k]) for t in (a, b)) for k in workers]
            label = "5CNA" if name.startswith("5cna") else "QN"
            yield [
                label,
                "Weighted" if weighted else "Plain",
                f"{batch} × {n}",
                times[0],
                min(times),
                *[median(g["gpu"][f"{m}-16"]["total_ns"]) for m in modes],
                g["gpu"]["mixed-16"]["retries"],
            ]


if __name__ == "__main__":
    for label, geometry, shape, *times, retries in summary():
        print(
            "|",
            " | ".join(
                [
                    label,
                    geometry,
                    shape,
                    *[f"{t / 1e6:.2f}" for t in times],
                    f"{retries:,}",
                ]
            ),
            "|",
        )
