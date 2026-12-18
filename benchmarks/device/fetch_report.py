"""Replay CUDA read-order experiments against prior geometry and audit records."""

from itertools import product

from .balance_bench import WIDTH
from .chunk_report import NAMES, QN, references
from .collect_report import savings
from .live_report import MODES, diagnostics, intervals, ms, rotation, series, tail
from .resident_report import rows
from .slab_report import key
from .span_report import programs
from .sustain_report import label
from .whole import orders
from .whole_report import MATCH

BUILDS = ("pack", "fetch")
CLOCKS = ("clock_pack", "clock_fetch")
SCREENS = (
    ("pack", "v2", "ro", "align", "ra"),
    ("pack", "head", "read", "headread", "early"),
    ("pack", "gather", "join", "constp", "constread"),
)


def screens(data, ref):
    known = {}
    for i, (r, variants) in enumerate(zip(data, SCREENS, strict=True)):
        if r["reverse"] != (i == 2) or r["mode"] != "mixed":
            raise ValueError("wrong screening order")
        group = rotation(r, ref, variants, known)
        baseline = group["pack"][0]["counters"]
        for variant, trials in group.items():
            counts = trials[0]["counters"]
            if variant != "early" and counts != baseline:
                raise ValueError("changed screening counts")
            print(
                f"| {i + 1} | {variant} | {ms(series(trials))} | {sum(c[2] for c in counts):,} |"
            )


def checks(data, known, *, builds=BUILDS, repeats=2):
    reference = {key(r): r for r in rows("span")}
    names = (*builds, *("audit_" + name for name in builds))
    for r in data:
        ref = reference.pop(key(r), None)
        if not ref or any(r[k] != ref[k] for k in MATCH):
            raise ValueError("unmatched audit input")
        programs(r, names, ref["native"], known)
        if set(r["results"]) != set(ref["results"]):
            raise ValueError("incorrect precision coverage")
        for mode, group in r["results"].items():
            previous = ref["results"][mode]["s256"]
            if set(group) != set(builds):
                raise ValueError("missing build")
            for trial in group.values():
                ns = trial["ns"]
                if (
                    len(ns) != (len(builds) * repeats if r["bits"] == 64 else 0)
                    or any(t <= 0 for t in ns)
                    or trial != {**previous, "ns": ns}
                ):
                    raise ValueError("changed search, admission or recovery")
    if reference:
        raise ValueError("incomplete audit")


def controls(data, sessions, smoke, known, *, builds=BUILDS):
    (prior,) = rows("span_controls")
    programs(data, (*builds, "audit_" + builds[-1]), prior["native"], known)
    for case in prior["cases"]:
        expected = case["errors"]["s256"]
        case["errors"] = dict.fromkeys(builds, expected)
    if data != {**prior, "programs": data["programs"]}:
        raise ValueError("changed launch or failure isolation")
    for r, ref in zip(sessions, rows("span_sessions"), strict=True):
        programs(r, builds, ref["native"], known)
        expected = dict.fromkeys(builds, ref["results"]["s256"])
        if r != {**ref, "programs": r["programs"], "results": expected}:
            raise ValueError("changed session geometry, size or recovery")
    (old,) = rows("span_smoke")
    programs(smoke, ["smoke"], old["native"], known)
    if smoke != {**old, "programs": smoke["programs"]}:
        raise ValueError("smoke test changed")


def matched(data, refs, known, *, builds=BUILDS, reordered=()):
    alternate = {}
    earlier = {
        (r["n"], r["weighted"], r["mode"]): next(
            t["counters"] for t in r["trials"] if t["variant"] == "pack"
        )
        for r in rows("live")
    }
    groups = {(*k, mode): {name: [] for name in builds} for k in refs for mode in MODES}
    expected = product((QN, min(NAMES)), (True, False), ("mixed", "double"), range(3))
    for row, (n, weighted, mode, repeat) in zip(data, expected, strict=True):
        reverse = (mode == "double") != bool(repeat % 2)
        if row["reverse"] != reverse or row["mode"] != mode:
            raise ValueError("incorrect repetition")
        runs = rotation(row, refs[n, weighted], builds, known)
        k = n, weighted, mode
        for name, trials in runs.items():
            expected_counts = earlier[k]
            if name in reordered:
                # A new insertion order can visit different filtered predicates.
                # rotation already compares the number of cells in every frame.
                expected_counts = alternate.setdefault((k, name), trials[0]["counters"])
            if any(t["counters"] != expected_counts for t in trials):
                raise ValueError("changed cells, retries or status")
            groups[k][name].extend(trials)
    return groups


LAYOUTS = ("fetch", "sync", "direct")


def capacities(data, refs, known, groups):
    result = {k: {name: [] for name in LAYOUTS} for k in refs}
    settings = product((QN, min(NAMES)), (False, True), (False, True))
    for row, (n, weighted, reverse) in zip(data, settings, strict=True):
        ref = refs[n, weighted]
        programs(row, ("fetch", "collect"), ref["native"], known)
        if (
            row["mode"] != "mixed"
            or row["reverse"] != reverse
            or any(
                row[k] != ref[k]
                for k in ("n", "input", "weighted", "input_digest", "frames")
            )
        ):
            raise ValueError("changed capacity request")
        base = groups[n, weighted, "mixed"]["fetch"][0]
        order = (
            name
            for group in orders(LAYOUTS)
            for name in (group[::-1] if reverse else group)
        )
        for t, name in zip(row["trials"], order, strict=True):
            width = 1 if name == "direct" else WIDTH[n]
            buffers = 2 if name == "fetch" else 0
            if t["variant"] != name or t["counters"] != base["counters"]:
                raise ValueError("changed capacity or geometry")
            intervals(t, n, len(ref["frames"]), width=width, buffers=buffers)
            result[n, weighted][name].append(t)
    return result


def capacity_table(result):
    for case, layouts in result.items():
        full = [t["total_ns"] for t in layouts["fetch"]]
        for name, trials in layouts.items():
            total = [t["total_ns"] for t in trials]
            print(
                f"| {label(case)} | {name} | {trials[0]['device'] / 2**20:.2f} |"
                f" {trials[0]['pinned'] / 2**20:.2f} | {ms([t['open_ns'] for t in trials])} |"
                f" {ms(series(trials))} | {ms(total)} | {savings(total, full) if name != 'fetch' else '—'} |"
            )


def report():
    refs = references(rows("chunk_inputs"))
    screens(rows("fetch_screen"), refs[QN, True])
    known = {}
    checks(rows("fetch_checks"), known)
    (data,) = rows("fetch_controls")
    (smoke,) = rows("fetch_smoke")
    controls(data, rows("fetch_sessions"), smoke, known)
    diagnostics(rows("fetch_clocks"), refs, known, CLOCKS)
    groups = matched(rows("fetch"), refs, known)
    for (n, weighted, mode), r in groups.items():
        x, y = [r[k] for k in BUILDS]
        a, b = series(x), series(y)
        print(
            "|",
            label((n, weighted)),
            "|",
            mode,
            "|",
            ms(a),
            "|",
            ms(b),
            "|",
            savings(b, a),
            "|",
            tail(x),
            "|",
            tail(y),
            "|",
        )
    for (n, weighted, mode), r in groups.items():
        a, b = ([t["total_ns"] for t in r[k]] for k in BUILDS)
        print(
            "|",
            label((n, weighted)),
            "|",
            mode,
            "|",
            ms(a),
            "|",
            ms(b),
            "|",
            savings(b, a),
            "|",
        )

    capacity_table(capacities(rows("fetch_capacity"), refs, known, groups))


if __name__ == "__main__":
    report()
