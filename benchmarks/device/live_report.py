"""Check the single-frame measurements against fixed geometry and CPU controls."""

import hashlib
from itertools import product
from math import ceil, isfinite
from statistics import median

import numpy as np

from .balance_bench import WIDTH
from .block_report import workspace
from .chunk_report import NAMES, QN, references
from .collect_report import savings
from .live_bench import SCREEN
from .live_clocks import BUILDS, STAGES
from .live_pack import CASES, SIZES, sample
from .resident_report import rows
from .span_report import programs
from .sustain_report import label
from .whole import orders
from .whole_report import MATCH

MAIN = ("s256", "pack", "pinned")
WIDE = ("pack", "t256", "t288", "t320", "t340")
MODES = ("double", "mixed")


def pack_control(row):
    digest = hashlib.sha256()
    total = 0
    for size, case in product(SIZES, CASES):
        _, expected = sample(size, case)
        n = len(expected)
        status = 16 if case == "aborted" else (0 if n else 8)
        digest.update(np.array([status, size, 0, n, 0, n], "<u4").tobytes())
        digest.update(expected.tobytes())
        total += n
    if (
        row["sizes"] != list(SIZES)
        or row["cases"] != list(CASES)
        or row["count"] != total
        or row["digest"] != digest.hexdigest()
        or set(row["programs"]) != {"check_pack"}
        or len(bytes.fromhex(row["programs"]["check_pack"])) != 32
    ):
        raise ValueError("incorrect compaction controls")


def rounded(data, known):
    refs = {(r["n"], r["weighted"]): r for r in rows("span") if r["bits"] == 32}
    for row in data:
        ref = refs.pop((row["n"], row["weighted"]), None)
        if not ref or any(row[k] != ref[k] for k in (*MATCH, "bits", "batch", "input")):
            raise ValueError("changed rounded reference")
        programs(row, MAIN[:2], ref["native"], known)
        for mode, builds in ref["results"].items():
            prior = builds["s256"]
            expected = {k: prior[k] for k in ("status", "finite", "retries", "ns")}
            if row["results"][mode] != dict.fromkeys(MAIN[:2], expected):
                raise ValueError("changed recovery")
    if refs:
        raise ValueError("incomplete rounded cases")


def intervals(trial, n, count, *, width=None, buffers=2):
    width = WIDTH[n] if width is None else width
    variant = trial["variant"]
    size = workspace(n, "mixed", "overlay", width, buffers, True)
    if variant == "rotate":
        size += 2 * n
    cut = {"w4096": 4096, "w6144": 6144}.get(variant, 8192)
    limit = int(variant[1:]) if variant in WIDE[1:] else 256
    added = 4 * max(0, min(n - cut, limit) - 128)
    parts = [trial[k] for k in ("open_ns", "seed_ns", "service_ns", "close_ns")]
    times = trial["ns"]
    if (
        trial["device"] != size + width * added
        or trial["pinned"] != buffers * (192 * n * width + 20 * width + 4)
        or len(times) != count - 1
        or min(parts + times) <= 0
        or sum(parts) != trial["total_ns"]
        or sum(times) > trial["service_ns"]
    ):
        raise ValueError("incorrect allocation or time")


def rotation(row, ref, variants, known):
    n = ref["n"]
    names = [v for v in variants if v != "pinned"]
    programs(row, [*names, "collect"], ref["native"], known)
    ids = ref["frames"][:7] if variants == SCREEN else ref["frames"]
    if (
        any(row[k] != ref[k] for k in ("n", "input", "input_digest", "weighted"))
        or row["mode"] not in MODES
        or row["frames"] != ids
    ):
        raise ValueError("unmatched motion or geometry")
    result = {k: [] for k in variants}
    counts = {}
    order = (
        name
        for group in orders(variants)
        for name in (group[::-1] if row["reverse"] else group)
    )
    for t, name in zip(row["trials"], order, strict=True):
        if t["variant"] != name:
            raise ValueError("wrong rotation order")
        intervals(t, n, len(ids))
        c = t["counters"]
        # Only a change in insertion scheduling may change the retry count.
        key = "same" if name in (*MAIN, "t256") else name
        if len(c) != len(ids) or counts.setdefault(key, c) != c:
            raise ValueError("changed frame counts or retries")
        for status, finite, retry in c:
            if (
                status
                or finite <= 0
                or retry < 0
                or (row["mode"] == "double" and retry)
            ):
                raise ValueError("unexpected recovery or retry")
        result[name].append(t)
    if len({tuple(x[1] for x in c) for c in counts.values()}) != 1:
        raise ValueError("unmatched cell counts")
    return result


def verify(data, refs, known):
    result = {(*k, m): {v: [] for v in MAIN} for k in refs for m in MODES}
    remaining = set(product(result, (False, True)))
    for row in data:
        key = row["n"], row["weighted"], row["mode"]
        pair = key, row["reverse"]
        if pair not in remaining:
            raise ValueError("unknown or duplicated run")
        remaining.remove(pair)
        runs = rotation(row, refs[key[:2]], MAIN, known)
        for name in MAIN:
            result[key][name].extend(runs[name])
    if remaining:
        raise ValueError("missing rotation")
    for group in result.values():
        if group["pack"][0]["counters"] != group["pack"][-1]["counters"]:
            raise ValueError("changed counts between runs")
    return result


def diagnostics(data, refs, known, builds=BUILDS):
    for row, n in zip(data, reversed(NAMES), strict=True):
        ref = refs[n, True]
        programs(row, (*builds, "collect"), ref["native"], known)
        if any(
            row[k] != ref[k] for k in ("n", "input", "input_digest", "frames")
        ) or row["stages"] != list(STAGES):
            raise ValueError("wrong diagnostic reference")
        by_name = {name: [] for name in builds}
        for t, name in zip(row["trials"], (*builds, *builds[::-1]), strict=True):
            if t["name"] != name or len(t["ns"]) != len(ref["frames"]) - 1:
                raise ValueError("wrong diagnostic order")
            for ns, offsets in zip(t["ns"], t["offsets_ms"], strict=True):
                if len(offsets) != len(STAGES) or ns <= 0:
                    raise ValueError("missing event")
                d = np.diff([0, *offsets])
                if any(not isfinite(x) or x < 0 for x in d) or d[6] <= 0:
                    raise ValueError("invalid event interval")
                by_name[name].append(d)
        for name, vals in by_name.items():
            print(
                "|",
                NAMES[n],
                "|",
                name,
                "|",
                " | ".join(f"{t:.3f}" for t in np.median(vals, axis=0)),
                "|",
            )


def series(trials):
    return [median(t["ns"]) for t in trials]


def ms(values):
    return f"{median(values) / 1e6:.2f}"


def tail(trials):
    v = sorted(ns for t in trials for ns in t["ns"])
    return f"{v[ceil(0.95 * len(v)) - 1] / 1e6:.2f}"


def report():
    refs = references(rows("chunk_inputs"))
    known = {}
    (pack,) = rows("live_pack")
    pack_control(pack)
    rounded(rows("live_rounded"), known)
    screens = ((QN, SCREEN), (min(NAMES), SCREEN), (QN, WIDE))
    for row, (n, variants) in zip(rows("live_screen"), screens, strict=True):
        if row["mode"] != "mixed" or row["reverse"]:
            raise ValueError("incorrect selection run")
        runs = rotation(row, refs[n, True], variants, known)
        print("|", NAMES[n], "|", " | ".join(ms(series(v)) for v in runs.values()), "|")
    diagnostics(rows("live_clocks"), refs, known)
    result = verify(rows("live"), refs, known)
    for (n, weighted, mode), trials in result.items():
        a, b, c = map(series, trials.values())
        print(
            "|",
            label((n, weighted)),
            "|",
            mode,
            "|",
            " | ".join([ms(a), ms(b), ms(c), savings(b, a), savings(c, b)]),
            "|",
        )
    for (n, weighted, mode), trials in result.items():
        x, y = trials["s256"], trials["pack"]
        a, b = ([t["total_ns"] for t in g] for g in (x, y))
        print(
            "|",
            label((n, weighted)),
            "|",
            mode,
            "|",
            " | ".join([tail(x), tail(y), ms(a), ms(b), savings(b, a)]),
            "|",
        )


if __name__ == "__main__":
    report()
