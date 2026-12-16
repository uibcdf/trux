"""Run the Linux diagnostic builds or check and compact their stderr logs."""

import argparse
import json
import sys
from pathlib import Path


def probe(packets):
    import tetrarex as trx
    from spatial import identify
    from two_cpu import digest, read

    evidence = (
        Path(__file__).resolve().parents[1] / "devguide/evidence/predicates.jsonl"
    )
    reference = {
        row["input_angstrom"]: row["output"]["current"]
        for row in map(json.loads, evidence.read_text().splitlines())
        if row["profile"] == "regular"
        and row["threads"] == 4
        and row["execution"] == "cpu_spatial"
    }
    print(identify(trx), flush=True)
    for packet in packets:
        points, radii = read(packet)
        expected = reference[digest(points, radii)]
        weights = (radii + 1.4) ** 2
        for sample in range(5):
            print("sample", sample, file=sys.stderr, flush=True)
            result = trx.triangulate(
                points, weights=weights, threads=4, execution="cpu_spatial"
            )
            if digest(result.simplices, result.hidden) != expected:
                raise AssertionError("unexpected output on the diagnostic build")
            del result


def compact(path):
    # Each level completes before any task of the next level starts.
    # Restore region order inside each level, independent of log order.
    traces = {}
    sample = None
    for line in path.read_text().splitlines():
        if line.startswith("sample "):
            sample = int(line.split()[1])
            continue
        row = json.loads(line)
        if sample is None or row["threads"] != 4:
            raise ValueError("expected a four-worker trace")
        by_level = traces.setdefault((row["sites"], sample), [])
        if not by_level or len(by_level[-1]) == 4:
            by_level.append([])
        by_level[-1].append(row)
    if not traces:
        raise ValueError("missing dispatch instrumentation")
    for levels in traces.values():
        for level in levels:
            level.sort(key=lambda r: r["region"])
            if [r["region"] for r in level] != list(range(4)):
                raise ValueError("incomplete or duplicate region")
    return traces


def compare(files):
    reference = {}
    expected = set()
    for run, (build, log) in enumerate(
        zip(("prior", "current", "current", "prior"), files, strict=True)
    ):
        traces = compact(log)
        if run and traces.keys() != expected:
            raise ValueError("mismatched traces")
        expected = set(traces)
        for (sites, sample), levels in traces.items():
            records = [r for level in levels for r in level]
            work = [[r["length"], r["deferred"], *r["counts"]] for r in records]
            if reference.setdefault(sites, work) != work:
                raise AssertionError("local work changed")
            if run == sample == 0:
                print(json.dumps(dict(sites=sites, work=work)))
            print(
                json.dumps(
                    dict(
                        sites=sites,
                        run=run,
                        build=build,
                        sample=sample,
                        tasks=[
                            [r["worker"], *r["cores"], r["start_ns"], r["elapsed_ns"]]
                            for r in records
                        ],
                    )
                )
            )
    if set(expected) != {(n, i) for n in reference for i in range(5)}:
        raise ValueError("missing samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="take four logs in prior, current, current, prior order",
    )
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.compare:
        compare(args.paths)
    else:
        probe(args.paths)
