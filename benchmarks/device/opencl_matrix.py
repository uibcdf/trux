"""Compare OpenCL power passes against exact traces in both vertex orders."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.device import rounding, verify

EVIDENCE = Path(__file__).resolve().parents[2] / "devguide/evidence"
MOLECULES = ("5CNA-plain", "5CNA-weighted", "QN-plain", "QN-weighted")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare(work):
    """Keep rounded meshes independent and rotate original queries without changing signs."""
    ref = {r["name"]: r for r in records(EVIDENCE / "precision_rounding.jsonl")}
    incoming = [r for r in records(work / "cpu.jsonl") if r["name"] in MOLECULES]
    if sorted(r["name"] for r in incoming) != sorted(MOLECULES):
        raise ValueError("expected all four molecular traces")
    for row in incoming:
        name = row["name"]
        saved = ref[name]
        if (
            row["trace"] != saved["trace"]
            or row["canonical"] != saved["original_cells"]
        ):
            raise ValueError("original trace changed")
        points, queries, oracle = verify.trace(work, row)
        base = {
            k: row[k]
            for k in (
                "name",
                "weighted",
                "sites",
                "queries",
                "zeros",
                "trace",
                "canonical",
            )
        }
        yield dict(base, bits=64)
        # Four swaps preserve the exact determinant, including zero.
        rotated = "first-" + name
        header = np.array([len(points), len(queries), row["weighted"]], dtype="<u4")
        data = (
            header.tobytes()
            + points.tobytes()
            + queries[:, [4, 0, 1, 2, 3]].tobytes()
            + oracle.tobytes()
        )
        (work / (rotated + ".trace")).write_bytes(data)
        yield dict(
            base, name=rotated, bits=64, query_column=0, trace=verify.digest(data)
        )

        rounded = "rounded-" + name
        data = (work / (rounded + ".trace")).read_bytes()
        sites, n, weighted = map(int, np.frombuffer(data, "<u4", 3))
        if sites != len(points) or weighted != row["weighted"] or not n:
            raise ValueError("unexpected rounded trace header")
        record = dict(
            base,
            name=rounded,
            bits=32,
            queries=n,
            trace=verify.digest(data),
            zeros=data[-n:].count(3),
            canonical=saved["rounded_cells"],
        )
        actual, _, _ = verify.trace(work, record)
        if verify.digest(actual) != saved["rounded"] or not np.array_equal(
            actual, points.astype("f4")
        ):
            raise ValueError("unexpected rounded input")
        if verify.digest(rounding.canonical(work / rounded)) != record["canonical"]:
            raise ValueError("unexpected rounded mesh")
        # The rounded mesh has its own insertion sequence and integer oracle.
        yield record


def check_passes(double, probe, mixed, single=None):
    """Check the final device decisions before any sign is repaired on the host."""
    if not (double.shape == probe.shape == mixed.shape) or not np.array_equal(
        mixed, np.where(probe != 0, probe, double)
    ):
        raise ValueError("mixed decisions disagree with the two recorded passes")
    if single is not None and not np.array_equal(single, probe):
        raise ValueError("single and translated FP32 disagree on binary32 data")
    return int(np.count_nonzero((probe == 0) & (mixed != 0)))


def check(work, row, cores):
    engines = ["opencl", "opencl-probe", "opencl-mixed"]
    if row["bits"] == 32:
        engines.append("opencl-single")
    results = list(verify.verify(work, row, engines, [("check", cores)]))
    if len({r["repaired"] for r in results}) != 1:
        raise ValueError("different answers after exact repair")
    arrays = []
    for result in results:
        name = result["name"]
        if name.startswith("stress-") and result["independent"] != row["queries"]:
            raise ValueError("missing independent signs")
        path = work / f"check-{result['backend']}-{name}.raw"
        raw = np.fromfile(path, dtype="u1")
        if verify.digest(raw) != result["output"]:
            raise ValueError("output changed during verification")
        arrays.append(raw)
    recovered = check_passes(*arrays)
    for result in results:
        if result["backend"] == "opencl-mixed":
            result["resolved_in_double"] = recovered
        result["input_bits"] = row["bits"]
        yield result


def selected(rows, molecular, case=None):
    """Reject partial or duplicated manifests even when checking one molecule."""
    if molecular:
        expected = {
            (prefix + name, bits)
            for name in MOLECULES
            for prefix, bits in (("", 64), ("first-", 64), ("rounded-", 32))
        }
    else:
        expected = {
            (f"stress-{kind}-{bits}", bits)
            for kind in ("plain", "weighted")
            for bits in (32, 64)
        }
    if len(rows) != len(expected) or {(r["name"], r["bits"]) for r in rows} != expected:
        raise ValueError("incomplete or duplicate matrix")
    for row in rows:
        name = row["name"]
        if row["weighted"] != ("weighted" in name) or row.get("query_column", 4) != (
            0 if name.startswith("first-") else 4
        ):
            raise ValueError("wrong geometry or query slot")
    return [r for r in rows if case is None or r["name"].endswith(case)]


def formulas(work):
    """Isolate changes in deferrals from changes in backend or input order."""
    before = {
        r["name"]: r
        for r in records(EVIDENCE / "precision_gpu.jsonl")
        if r["backend"] == "probe" and r["run"] == "first"
    }
    current = {r["name"]: r for r in records(work / "cpu.jsonl")}
    for name in MOLECULES:
        cpu = current[name]
        points, queries, oracle = verify.trace(work, cpu)
        if cpu["trace"] != before[name]["trace"]:
            raise ValueError("reference queries changed")
        signs = {}
        row = dict(name=name, trace=cpu["trace"], queries=len(queries))
        for build in ("three", "two", "opencl-probe"):
            path = work / f"check-{build}-{name}"
            output = np.fromfile(path.with_suffix(".raw"), dtype="u1")
            status = json.loads(path.with_suffix(".json").read_text())
            misses = verify.decisions(output, oracle)
            expected = "opencl-probe" if build == "opencl-probe" else "probe"
            if (status["backend"], status["queries"], status["unresolved"]) != (
                expected,
                len(queries),
                len(misses),
            ):
                raise ValueError("probe record mismatch")
            signs[build] = output
            row[build] = dict(
                binary=verify.digest((work / build).read_bytes()),
                output=verify.digest(output),
                deferred=len(misses),
            )
        if row["three"]["output"] != before[name]["output"] or not np.array_equal(
            signs["two"], signs["opencl-probe"]
        ):
            raise ValueError("formula controls disagree")
        changes = []
        for i in np.flatnonzero(signs["three"] != signs["two"]):
            ids = queries[i]
            exact = verify.lifted_sign(points[ids])
            if exact != oracle[i]:
                raise ValueError("integer disagreement for changed decision")
            changes.append(
                dict(
                    index=int(i),
                    ids=ids.tolist(),
                    three=int(signs["three"][i]),
                    two=int(signs["two"][i]),
                    exact=exact,
                )
            )
        yield dict(row, changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "stress", "molecular", "formulas"]
    )
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--cores", type=int, default=1, help="host core count during replay"
    )
    parser.add_argument(
        "--case", choices=MOLECULES, help="check just this molecule and geometry"
    )
    args = parser.parse_args()
    if args.case and args.action != "molecular":
        parser.error("--case requires the molecular action")
    if args.action in ("prepare", "formulas"):
        generate = prepare if args.action == "prepare" else formulas
        for row in generate(args.work):
            print(json.dumps(row))
        return
    molecular = args.action == "molecular"
    rows = records(args.work / ("molecules.jsonl" if molecular else "cases.jsonl"))
    for row in selected(rows, molecular, args.case):
        for result in check(args.work, row, args.cores):
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
