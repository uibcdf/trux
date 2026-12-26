"""Check fixed-weight chunk records and print tables of measured costs."""

from itertools import product
from statistics import median

from .block_report import workspace
from .chunk_confirm import SETTINGS
from .chunk_controls import BUILDS, STEPS
from .local_report import check_counts
from .resident import MODES
from .resident_report import rows
from .waves import check_schedule
from .whole import orders

CNA, QN = 7232, 36193
NAMES = {CNA: "5CNA", QN: "8GLV QN"}
PILOT = {CNA: (4, 8, 16, 32), QN: (3, 5, 7)}
SWEEP = {QN: range(1, 8), CNA: (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 28, 32, 36)}
SEQUENCE = {CNA: (1, 6, 9, 12, 18, 36), QN: (1, 3, 4, 6, 7)}
REFERENCE, CANDIDATE = "overlay", "b5"
PAIR = (CANDIDATE, REFERENCE)


def layouts(section):
    if section in ("pilot", "sweep"):
        sizes, names, repeats = (
            (PILOT, (REFERENCE, "b1", "b2", "b3", "b4"), 2)
            if section == "pilot"
            else (SWEEP, BUILDS, 4)
        )
        for n, widths in sizes.items():
            for width in widths:
                yield n, True, "mixed", width, True, 0, names, repeats
    elif section == "sequence":
        for n, depth in ((CNA, 0), (QN, 2), (QN, 0), (CNA, 2)):
            widths = SEQUENCE[n]
            for width in reversed(widths) if depth else widths:
                yield n, True, "mixed", width, True, depth, PAIR, 4
    elif section == "matrix":
        for n, weighted, mode, reuse in product(
            NAMES, (False, True), MODES[1:], (True, False)
        ):
            yield n, weighted, mode, 18 if n == CNA else 6, reuse, 0, PAIR, 2
    else:
        raise ValueError("unknown measurement")


def references(inputs):
    prior = {(r["n"], r["weighted"]): r for r in rows("trajectory") if r["n"] in NAMES}
    native = rows("block")[0]["native"]
    result = {}
    for r in inputs:
        key = r["n"], r["weighted"]
        ref = prior.pop(key, None)
        length = 37 if key[0] == CNA else 13
        if (
            not ref
            or r["native"] != native
            or r["input"] != ref["input"]
            or r["prior"] != ref["geometry"]
            or r["disputes"] != ref["disputes"]
            or r["length"] != length
            or len(r["frames"]) != length
            or r["frames"][0] != r["frames"][-1]
            or len(set(r["frames"])) != length - 1
            or any(
                len(h) != 64 for h in [r["input_digest"], r["geometry"], *r["frames"]]
            )
            or (
                r["n"] == QN
                and (
                    r["input_digest"] != ref["input_digest"]
                    or r["geometry"] != ref["geometry"]
                )
            )
        ):
            raise ValueError("changed reference")
        result[key] = r
    if prior:
        raise ValueError("missing reference")
    return result


def check_series(series, section, refs, programs):
    for row, layout in zip(series, layouts(section), strict=True):
        n, weighted, mode, width, reuse, depth, names, repeats = layout
        ref = refs[n, weighted]
        sequence = section == "sequence"
        count = ref["length"] - 1 if sequence else width
        if (
            any(
                row[k] != ref[k]
                for k in ("n", "input", "weighted", "native", "input_digest")
            )
            or row["frames"] != ref["frames"][: count + 1]
            or (row["mode"], row["width"], row["reuse"], row["buffers"])
            != (mode, width, reuse, depth)
            or row["sequence"] != sequence
            or row["count"] != count
            or tuple(row["programs"]) != names
            or tuple(row["results"]) != names
        ):
            raise ValueError("unmatched timing")
        for name, t in row["results"].items():
            h = row["programs"][name]
            if (
                len(h) != 64
                or programs.setdefault(name, h) != h
                or len(t["ns"]) != repeats
                or min(t["ns"]) <= 0
                or min(t["seed_ns"], t["open_ns"], t["close_ns"]) <= 0
                or t["device"] != workspace(n, mode, name, width, depth, reuse)
                or t["pinned"] != depth * (192 * n * width + 20 * width + 4)
            ):
                raise ValueError("changed build, workspace or timing")


def check_controls(controls, refs, programs):
    prior = {(r["weighted"], r["mode"]): r for r in rows("grid_controls")}
    expected = set(product((False, True), MODES))
    for r in controls:
        pair = r["weighted"], r["mode"]
        if (
            pair not in expected
            or r["geometry"] != prior[pair]["geometry"]
            or len(r["large"]["geometry"]) != 64
            or r["native"] != refs[CNA, False]["native"]
            or set(r["programs"]) != {*BUILDS, *("audit_" + b for b in BUILDS)}
            or set(r["results"]) != set(BUILDS)
            or set(r["large"]["trials"]) != set(BUILDS)
        ):
            raise ValueError("unmatched control")
        expected.remove(pair)
        for name, h in r["programs"].items():
            if programs.setdefault(name, h) != h or len(h) != 64:
                raise ValueError("unexpected audit build")
        single = r["mode"] == "single"
        for name, t in r["results"].items():
            if (
                not t["drained"]
                or t["small"]["geometry"] != prior[pair]["partition"]["geometry"]
                or len(t["small"]["trials"]) != 2
                or t["trials"] != prior[pair]["checks"]["b64"]
            ):
                raise ValueError("recovery mismatch")
            for trial in t["small"]["trials"]:
                if len(trial["status"]) != 64 or any(v & 8 for v in trial["status"]):
                    raise ValueError("invalid small batch")
                if not single:
                    if any(trial["status"]):
                        raise ValueError("unexpected small recovery")
                    check_schedule("b128", trial["counts"], 53, frames=64)
            for trial, step in zip(r["large"]["trials"][name], STEPS, strict=True):
                flags = [s[0] for s in trial["status"]]
                if (
                    trial["step"] != step
                    or len(flags) != 7
                    or (single and flags != [2] * 7)
                    or any(v & 8 for v in flags)
                ):
                    raise ValueError("invalid large batch")
                if not single:
                    schedule = trial["schedule"]
                    check_schedule("b128", schedule, 4233, frames=7)
                    check_counts(trial["searches"], schedule["proposals"] + 28 * 7)
                    if (
                        any(flags)
                        or schedule["excluded"] != schedule["pairs"]
                        or schedule["peak"] > step
                    ):
                        raise ValueError("incomplete wide audit")
    if expected or len(set(programs.values())) != len(programs):
        raise ValueError("missing controls or overlapping builds")


def check():
    refs = references(rows("chunk_inputs"))
    programs = {}
    for section in ("pilot", "sweep", "sequence", "matrix"):
        check_series(rows("chunk_" + section), section, refs, programs)
    check_controls(rows("chunk_controls"), refs, programs)
    check_confirm(rows("chunk_confirm"), refs, programs)


def check_confirm(data, refs, programs):
    for r, n in zip(data, NAMES, strict=True):
        ref = refs[n, True]
        if (
            any(
                r[k] != ref[k]
                for k in ("input", "n", "weighted", "input_digest", "native", "frames")
            )
            or r["programs"] != {CANDIDATE: programs[CANDIDATE]}
            or r["mode"] != "mixed"
        ):
            raise ValueError("changed rotation inputs")
        entries = (layout for order in orders(SETTINGS[n]) for layout in order)
        for trial, (width, depth) in zip(r["trials"], entries, strict=True):
            if (
                (trial["width"], trial["buffers"]) != (width, depth)
                or trial["device"]
                != workspace(n, "mixed", CANDIDATE, width, depth, True)
                or trial["pinned"] != depth * (192 * n * width + 20 * width + 4)
                or min(trial[k] for k in ("open_ns", "seed_ns", "ns", "close_ns")) <= 0
            ):
                raise ValueError("unmatched rotation")


def ms(r, name):
    return median(r["results"][name]["ns"]) / r["count"] / 1e6


def paired(data):
    savings = [
        100 * (1 - b / a)
        for row in data
        for a, b in zip(
            row["results"][REFERENCE]["ns"],
            row["results"][CANDIDATE]["ns"],
            strict=True,
        )
    ]
    return f"{median(savings):.2f}% {sum(v > 0 for v in savings)}/{len(savings)}"


def line(n, width, *fields):
    return (
        "| "
        + " | ".join(
            [
                NAMES[n],
                str(width),
                *(f"{f:.2f}" if isinstance(f, float) else str(f) for f in fields),
            ]
        )
        + " |"
    )


def report():
    check()
    sweep = rows("chunk_sweep")
    sequences = rows("chunk_sequence")
    for r in sweep:
        t = ms(r, CANDIDATE)
        print(
            line(
                r["n"],
                r["width"],
                ms(r, REFERENCE),
                t,
                t * r["width"],
                r["results"][CANDIDATE]["device"] / 2**20,
            )
        )
    for section, records in (("sweep", sweep), ("sequence", sequences)):
        print(section, paired(records))
        for n in NAMES:
            print(
                section,
                n,
                paired([r for r in records if r["n"] == n and r["width"] > 2]),
            )
    table = {(r["n"], r["width"], r["buffers"]): r for r in sequences}
    for n, widths in SEQUENCE.items():
        for width in widths:
            print(
                line(
                    n,
                    width,
                    *(
                        ms(table[n, width, d], k)
                        for d, k in product((0, 2), (REFERENCE, CANDIDATE))
                    ),
                )
            )
    for r in rows("chunk_confirm"):
        n = r["n"]
        count = len(r["frames"]) - 1
        for width, buffers in SETTINGS[n]:
            trials = [
                t for t in r["trials"] if (t["width"], t["buffers"]) == (width, buffers)
            ]
            per = [t["ns"] / count / 1e6 for t in trials]
            inclusive = [
                sum(t[k] for k in ("open_ns", "seed_ns", "ns", "close_ns"))
                / (count + 1)
                / 1e6
                for t in trials
            ]
            print(
                line(
                    n,
                    width,
                    buffers,
                    median(per),
                    min(per),
                    max(per),
                    median(inclusive),
                    trials[0]["device"] / 2**20,
                    trials[0]["pinned"] / 2**20,
                )
            )


if __name__ == "__main__":
    report()
