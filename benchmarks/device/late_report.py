"""Check complete late-wave schedules and report paired host-to-host times."""

from itertools import product
from statistics import median

from .elect_report import match_repeat, summary
from .elect_sessions import SETTINGS
from .hint_report import inspections
from .late_controls import BUILDS
from .local_report import check_counts
from .resident import MODES
from .resident_report import rows
from .slab_report import key
from .waves import check_schedule
from .whole_report import MATCH

OLD, NEW = BUILDS


def extra_bytes(n, frames, mode):
    extra = 0 if mode == "single" else max(0, min(64, n - 4096 - 64))
    return extra * frames * (12 * n + 1) * 4


def check(data, repeat, sessions):
    previous = rows("ridge")
    if len(previous) != 8 or not data:
        raise ValueError("missing reference")
    programs = data[0]["programs"]
    if (
        set(programs) != {*BUILDS, *("audit_" + k for k in BUILDS)}
        or len(set(programs.values())) != 4
        or any(len(h) != 64 for h in programs.values())
    ):
        raise ValueError("missing builds")
    for r, ref in zip(data, previous, strict=True):
        if (
            key(r) != key(ref)
            or any(r[k] != ref[k] for k in (*MATCH, "native"))
            or r["programs"] != programs
            or set(r["results"]) != set(ref["results"])
        ):
            raise ValueError("changed mesh comparison")
        for mode, builds in r["results"].items():
            if tuple(builds) != BUILDS:
                raise ValueError("wrong variant order")
            baseline = ref["results"][mode][OLD]
            for name, trial in builds.items():
                ns = trial["ns"]
                if len(ns) != (10 if r["bits"] == 64 else 0) or any(t <= 0 for t in ns):
                    raise ValueError("invalid timing")
                if name == OLD or mode == "single":
                    if any(trial[k] != v for k, v in baseline.items() if k != "ns"):
                        raise ValueError("baseline or single path changed")
                    continue
                if any(trial[k] != baseline[k] for k in ("finite", "status", "cut")):
                    raise ValueError("recovery or cell count changed")
                if trial["retries"] < 0 or (mode != "mixed" and trial["retries"]):
                    raise ValueError("invalid retries")
                schedule, searches = trial["schedule"], trial["searches"]
                check_schedule("b128", schedule, r["n"])
                check_counts(searches, schedule["proposals"] + 28)
                if (
                    schedule["peak"] <= 64
                    or schedule["pairs"] != schedule["excluded"]
                    or not schedule["pairs"]
                    or searches["searches"] < inspections(r["n"])
                ):
                    raise ValueError("missing wide grid or checks")
                double = r["results"]["double"][NEW]
                if schedule != double["schedule"] or searches != double["searches"]:
                    raise ValueError("precision changed schedule")
    match_repeat(data, repeat, BUILDS)
    expected = set(product((False, True), MODES))
    for r in sessions:
        pair = r["weighted"], r["mode"]
        if (
            pair not in expected
            or r["n"] != 4233
            or len(r["geometry"]) != 64
            or r["native"] != data[0]["native"]
            or r["programs"] != {k: programs[k] for k in BUILDS}
            or set(r["results"]) != set(BUILDS)
        ):
            raise ValueError("wrong sessions")
        expected.remove(pair)
        for setting, a, b in zip(
            SETTINGS, r["results"][OLD], r["results"][NEW], strict=True
        ):
            if (a["frames"], a["buffers"], a["reuse"]) != setting or a["status"] != [
                2 if r["mode"] == "single" else 0
            ] * 5:
                raise ValueError("session recovery or setting changed")
            size = a["size"] + extra_bytes(r["n"], setting[0], r["mode"])
            if b != {**a, "size": size}:
                raise ValueError("unexpected workspace or stream output")
    if expected:
        raise ValueError("missing sessions")


def screens():
    for screen in ("pilot", "width", "grid"):
        savings = {}
        for r in rows("late_" + screen):
            for trials in r["results"].values():
                for name, trial in trials.items():
                    if name != OLD:
                        savings.setdefault(name, []).extend(
                            100 * (1 - b / a)
                            for a, b in zip(trials[OLD]["ns"], trial["ns"], strict=True)
                        )
        for name, values in savings.items():
            print(
                screen,
                name,
                f"{median(values):.2f}%",
                f"{sum(v > 0 for v in values)}/{len(values)}",
            )


if __name__ == "__main__":
    data, repeat = rows("late"), rows("late_repeat")
    check(data, repeat, rows("late_sessions"))
    summary(data, repeat, BUILDS)
    screens()
