"""Replay exact reference signs on original and binary32 input packets."""

import argparse
import json
from pathlib import Path

import numpy as np
from packets import adversarial
from verify import digest, lifted_sign, verify


def known_flips(qn, weighted):
    evidence = (
        Path(__file__).resolve().parents[2]
        / "devguide/evidence/precision_rounding.jsonl"
    )
    key = "QN-weighted" if weighted else "QN-plain"
    row = next(
        d
        for d in map(json.loads, evidence.read_text().splitlines())
        if d["name"] == key
    )
    with np.load(qn, allow_pickle=False) as f:
        xyz = np.asarray(f["points"], dtype=float)
        w = (
            (np.asarray(f["radii"], dtype=float) + 1.4) ** 2
            if weighted
            else np.zeros(len(xyz))
        )
    p = np.column_stack((xyz if weighted else xyz * 0.1, w))
    for item in row["witnesses"]:
        sites = p[item["ids"]]
        if (lifted_sign(sites), lifted_sign(sites.astype("f4"))) != (
            item["original"],
            item["rounded"],
        ):
            raise ValueError("QN reference changed")
        yield sites


def prepare(work, qn):
    for weighted in (False, True):
        rng = np.random.default_rng(3902)
        random = rng.normal(size=(1024 * 5, 4))
        if not weighted:
            random[:, 3] = 0.0
        groups = [adversarial(weighted), random]
        if qn is not None:
            groups.extend(known_flips(qn, weighted))
        points = np.concatenate(groups)
        ids = np.arange(len(points), dtype="<u4").reshape(-1, 5)
        queries = np.concatenate(
            [
                ids,
                ids[:, [4, 0, 1, 2, 3]],
                ids[:, [0, 2, 1, 3, 4]],
                ids[:, [4, 0, 2, 1, 3]],
            ]
        )
        for bits in (64, 32):
            p = points.astype("f4").astype("f8") if bits == 32 else points
            signs = np.array([lifted_sign(x) for x in p.reshape(-1, 5, 4)], dtype="u1")
            opposite = np.where(signs == 3, 3, 3 - signs).astype("u1")
            oracle = np.concatenate([signs, signs, opposite, opposite])
            header = np.array([len(p), len(queries), int(weighted)], dtype="<u4")
            raw = (
                header.tobytes()
                + p.astype("<f8").tobytes()
                + queries.tobytes()
                + oracle.tobytes()
            )
            name = f"stress-{'weighted' if weighted else 'plain'}-{bits}"
            (work / f"{name}.trace").write_bytes(raw)
            print(
                json.dumps(
                    dict(
                        name=name,
                        trace=digest(raw),
                        weighted=weighted,
                        sites=len(p),
                        queries=len(queries),
                        zeros=int((oracle == 3).sum()),
                        bits=bits,
                    )
                )
            )


def check(work, core, opencl):
    rows = list(map(json.loads, (work / "cases.jsonl").read_text().splitlines()))
    if len(rows) != 4 or {(row["weighted"], row["bits"]) for row in rows} != {
        (w, b) for w in (False, True) for b in (32, 64)
    }:
        raise ValueError("incomplete precision matrix")
    for row in rows:
        engines = ["opencl"] if opencl else ["cuda", "mixed"]
        if not opencl and row["bits"] == 32:
            engines.append("single")
        for result in verify(work, row, engines, [("check", core)]):
            if result["independent"] != row["queries"]:
                raise ValueError("missing integer comparisons")
            print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check"])
    parser.add_argument("work", type=Path)
    parser.add_argument("--qn", type=Path)
    parser.add_argument("--core", type=int, default=12)
    parser.add_argument(
        "--opencl", action="store_true", help="verify only the OpenCL FP64 replay"
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.work, args.qn)
    else:
        check(args.work, args.core, args.opencl)
