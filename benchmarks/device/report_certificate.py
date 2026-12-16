"""Check complete certificate benchmark logs and print paired wall times."""

import argparse
import json
from pathlib import Path
from statistics import median

ENGINES = ("reference", "timed", "planes_gpu", "direct", "double", "mixed")
CASES = ("5CNA", "QN", "IH", "2HGR")


def read(directory, series, workers, frames, rounds, *, standalone=False):
    engines = ("reference", "direct") if standalone else ENGINES
    rows = iter(
        map(
            json.loads,
            (directory / f"certificate_{series}.jsonl").read_text().splitlines(),
        )
    )
    setup = next(rows)
    assert setup["workers"] == workers and setup["setup_ns"] > 0
    groups = []
    for round_id in range(rounds):
        seen = set()
        for _ in frames:
            group = {}
            for _ in engines:
                row = next(rows)
                engine = row["engine"]
                assert engine not in group and row["round"] == round_id
                assert row["total_ns"] >= row["faces_ns"] >= row["device_ns"] >= 0
                assert (row["device_ns"] > 0) == (
                    engine in ("planes_gpu", "double", "mixed")
                )
                group[engine] = row
            assert set(group) == set(engines)
            first = next(iter(group.values()))
            # Only the first output is retained for comparisons and released later.
            first["release_ns"] = next(rows)["first_release_ns"]
            assert len({(r["frame"], r["interior"]) for r in group.values()}) == 1
            assert first["frame"] in frames and first["frame"] not in seen
            seen.add(first["frame"])
            for row in group.values():
                row["wall_ns"] = row["total_ns"] + row["release_ns"]
            groups.append(group)
    controls = next(rows)
    assert controls["controls"] == 54
    assert (controls["calls"], controls["deferred"]) == (
        (0, 0) if standalone else (138, 72)
    )
    close = next(rows)["close_ns"]
    assert close > 0 and next(rows, None) is None
    print(
        series,
        "setup/close ms",
        setup["setup_ns"] / 1e6,
        close / 1e6,
        "requests per engine",
        len(groups),
    )
    for engine in engines:
        t = sum(g[engine]["wall_ns"] for g in groups)
        if engine in ("planes_gpu", "double", "mixed"):
            t += setup["setup_ns"] + close
        print(
            engine,
            "cumulative ms",
            round(t / 1e6, 2),
            "deferred",
            sum(g[engine]["deferred"] for g in groups),
        )
    return groups


def report(groups):
    engines = [k for k in ENGINES if k in groups[0]]
    print("ms", *engines)
    for case in (*CASES, "all"):
        rows = [
            g
            for g in groups
            if case == "all" or g["reference"]["frame"].startswith(case + "-")
        ]
        print(case, len(rows), "pairs per comparison")
        for phase in ("wall", "planes", "faces", "device", "chart", "incidence"):
            times = [median(g[k][phase + "_ns"] for g in rows) / 1e6 for k in engines]
            print(phase, *(round(v, 2) for v in times))
        for base, candidate in (
            ("reference", "timed"),
            ("reference", "planes_gpu"),
            ("reference", "direct"),
            ("direct", "double"),
            ("direct", "mixed"),
            ("double", "mixed"),
        ):
            if candidate not in engines:
                continue
            gains = [
                100 * (1 - g[candidate]["wall_ns"] / g[base]["wall_ns"]) for g in rows
            ]
            print(
                candidate,
                "vs",
                base,
                "median saving %",
                round(median(gains), 2),
                "wins",
                sum(t > 0 for t in gains),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "devguide/evidence",
    )
    parser.add_argument(
        "--cpu-only", action="store_true", help="read just the standalone CPU series"
    )
    args = parser.parse_args()
    root = args.directory
    frames = {f"{c}-{i}" for c in CASES for i in range(4)}
    inputs = list(
        map(json.loads, (root / "certificate_inputs.jsonl").read_text().splitlines())
    )
    assert len(inputs) == len(frames) == len({i["canonical"] for i in inputs})
    assert {f"{r['case']}-{r['frame']}" for r in inputs} == frames
    for workers in (1, 2, 4):
        report(read(root, f"cpu{workers}", workers, frames, 4, standalone=True))
    if not args.cpu_only:
        report(read(root, "primary", 4, frames, 3) + read(root, "second", 4, frames, 3))
        report(read(root, "serial", 1, {f"{c}-0" for c in CASES}, 2))
