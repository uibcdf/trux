"""Verify block-local marks against dense visits and replay complete-call medians."""

from statistics import median

from .block_controls import BUILDS
from .elect_report import match_repeat, summary
from .resident_report import rows
from .slab_report import key
from .whole_report import MATCH

OLD, NEW = BUILDS
SCREEN = (OLD, "block", NEW)


def workspace(n, mode, name, frames=1, buffers=0, reuse=False):
    """Device allocation for a 12*n-cell session, including optional buffers."""
    stride = 64 if mode == "single" else min(128, max(64, n - 4096))
    points = (16 if mode == "single" else 32) * n
    # Mesh and links, prefix marks/claims and upper votes, hints, seeds and slots.
    mesh = 12 * n * (16 + 16 + 4 + 4) + n * (8 + 8 * 8 + 4)
    group = 4 * (stride + 2 * 64)
    marks = 4 * 12 * n * stride if name == OLD else 0
    return (
        8
        + frames * (points + mesh + group + marks + 20 + buffers * 192 * n)
        + (16 * n if reuse else 0)
    )


def check(data, repeat, sessions):
    expected = rows("late")
    if len(expected) != 8 or not data:
        raise ValueError("incomplete reference")
    programs = data[0]["programs"]
    if (
        set(programs) != {*BUILDS, *("audit_" + name for name in BUILDS)}
        or len(set(programs.values())) != 4
        or any(len(v) != 64 for v in programs.values())
    ):
        raise ValueError("incomplete builds")
    for row, ref in zip(data, expected, strict=True):
        if (
            key(row) != key(ref)
            or row["programs"] != programs
            or any(row[k] != ref[k] for k in (*MATCH, "native"))
            or set(row["results"]) != set(ref["results"])
        ):
            raise ValueError("unmatched mesh")
        for mode, trials in row["results"].items():
            if tuple(trials) != BUILDS:
                raise ValueError("unmatched builds")
            baseline = ref["results"][mode][OLD]
            for trial in trials.values():
                ns = trial["ns"]
                if len(ns) != (10 if row["bits"] == 64 else 0) or any(
                    t <= 0 for t in ns
                ):
                    raise ValueError("incomplete timing")
                if trial != {**baseline, "ns": ns}:
                    raise ValueError("changed search, schedule or recovery")
    match_repeat(data, repeat, BUILDS)
    for row, ref in zip(sessions, rows("late_sessions"), strict=True):
        if (
            any(
                row[k] != ref[k]
                for k in ("n", "mode", "weighted", "native", "geometry")
            )
            or row["programs"] != {k: programs[k] for k in BUILDS}
            or tuple(row["results"]) != BUILDS
        ):
            raise ValueError("changed session")
        for name, records in row["results"].items():
            for record, original in zip(records, ref["results"][OLD], strict=True):
                for build, item in ((OLD, original), (name, record)):
                    size = workspace(
                        row["n"],
                        row["mode"],
                        build,
                        item["frames"],
                        item["buffers"],
                        item["reuse"],
                    )
                    if item != {**original, "size": size}:
                        raise ValueError("changed allocation, settings or recovery")


def check_grid(data, screen, repeat):
    refs = {r["input"]: r for r in data if r["weighted"] and r["bits"] == 64}
    expected = [(f, b) for f in refs for b in (1, 2)]
    for series, names, count in ((screen, SCREEN, 6), (repeat, BUILDS[::-1], 10)):
        order = (
            expected if count == 6 else [(f, b) for f in reversed(refs) for b in (1, 2)]
        )
        if not series or len(series) != len(expected):
            raise ValueError("missing session timing")
        programs = series[0]["programs"]
        if len(set(programs.values())) != len(names) or any(
            len(v) != 64 for v in programs.values()
        ):
            raise ValueError("missing programs")
        if count == 10 and programs != {k: data[0]["programs"][k] for k in BUILDS}:
            raise ValueError("unexpected repeat build")
        for row, (f, b) in zip(series, order, strict=True):
            ref = refs[f]
            if (
                any(
                    row[k] != ref[k]
                    for k in (
                        "n",
                        "input",
                        "native",
                        "geometry",
                        "input_digest",
                        "weighted",
                    )
                )
                or row["frames"] != b
                or row["mode"] != "mixed"
                or row["programs"] != programs
                or tuple(programs) != names
                or tuple(row["results"]) != names
            ):
                raise ValueError("unmatched session timing")
            for name, result in row["results"].items():
                if (
                    result["size"] != workspace(ref["n"], "mixed", name, b)
                    or len(result["ns"]) != count
                    or min(result["ns"]) <= 0
                    or min(result[k] for k in ("open_ns", "first_ns", "close_ns")) <= 0
                ):
                    raise ValueError("unmatched measurements")


def report_grid(screen, repeat):
    copies = {(r["input"], r["frames"]): r for r in repeat}
    for row in screen:
        b = row["frames"]
        other = copies[row["input"], b]
        times = [
            median(r["results"][name]["ns"]) / 1e6 / b
            for r, builds in ((row, SCREEN), (other, BUILDS))
            for name in builds
        ]
        sizes = [row["results"][name]["size"] / 2**20 for name in BUILDS]
        print(row["input"], b, *(f"{v:.2f}" for v in sizes + times))


if __name__ == "__main__":
    data, repeat = rows("block"), rows("block_repeat")
    screen, timed = rows("block_grid"), rows("block_updates")
    check(data, repeat, rows("block_sessions"))
    check_grid(data, screen, timed)
    summary(data, repeat, BUILDS)
    report_grid(screen, timed)
