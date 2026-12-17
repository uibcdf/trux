"""Check complete meshes, scheduling counters and fixed-weight calls."""

from itertools import product
from statistics import median

from .elect_sessions import BUILDS, SETTINGS, SITES
from .hint_report import check_disputes, inspections
from .local_report import check_counts
from .resident import MODES
from .resident_report import rows
from .slab_report import key
from .waves import check_schedule
from .whole_report import MATCH

OLD, NEW = BUILDS


def check(series, sessions):
    previous = {key(r): r for r in rows("whole")}
    if len(previous) != 8 or not series:
        raise ValueError("incomplete reference")
    native, programs = series[0]["native"], series[0]["programs"]
    names = {*BUILDS, *("audit_" + name for name in BUILDS)}
    if set(programs) != names or len(set(programs.values())) != len(names):
        raise ValueError("wrong builds")
    if any(len(h) != 64 for h in [native, *programs.values()]):
        raise ValueError("missing digest")
    for r in series:
        ref = previous.pop(key(r), None)
        if not ref or any(r[k] != ref[k] for k in MATCH):
            raise ValueError("changed reference or duplicate")
        if r["native"] != native or r["programs"] != programs:
            raise ValueError("inconsistent builds")
        check_disputes(r)
        if set(r["results"]) != set(ref["results"]):
            raise ValueError("missing arithmetic")
        for mode, builds in r["results"].items():
            if set(builds) != set(BUILDS):
                raise ValueError("missing variant")
            baseline = ref["results"][mode][OLD]
            if any(v != builds[OLD][k] for k, v in baseline.items() if k != "ns"):
                raise ValueError("baseline changed")
            for name, result in builds.items():
                ns = result["ns"]
                if len(ns) != (10 if r["bits"] == 64 else 0) or any(t <= 0 for t in ns):
                    raise ValueError("missing timing")
                for field in ("status", "cut", "finite"):
                    if result[field] != baseline[field]:
                        raise ValueError("recovery or cell count changed")
                if result["retries"] < 0 or (mode != "mixed" and result["retries"]):
                    raise ValueError("invalid retry count")
                if result["status"]:
                    continue
                counts, audit = result["schedule"], result["searches"]
                check_schedule("b64", counts, r["n"])
                check_counts(audit, counts["proposals"] + 28)
                if audit["searches"] < inspections(r["n"]):
                    raise ValueError("missing inspections")
                wide = r["results"]["double"][name]
                # The enclosure can certify fewer skips in mixed arithmetic.
                if (
                    any(
                        v != wide["schedule"][k]
                        for k, v in counts.items()
                        if k != "excluded"
                    )
                    or audit != wide["searches"]
                ):
                    raise ValueError("inconsistent schedule across precisions")
    if previous:
        raise ValueError("missing inputs")
    expected = set(product((False, True), MODES))
    for r in sessions:
        pair = r["weighted"], r["mode"]
        if pair not in expected or r["n"] != SITES or len(r["geometry"]) != 64:
            raise ValueError("wrong session")
        expected.remove(pair)
        if (
            r["native"] != native
            or r["programs"] != {k: programs[k] for k in BUILDS}
            or set(r["results"]) != set(BUILDS)
        ):
            raise ValueError("wrong session builds")
        for setting, a, b in zip(
            SETTINGS, r["results"][OLD], r["results"][NEW], strict=True
        ):
            for trial in (a, b):
                if (trial["frames"], trial["buffers"], trial["reuse"]) != setting:
                    raise ValueError("missing stream setting")
                status = trial["status"]
                if len(status) != 5 or any(
                    s != (2 if r["mode"] == "single" else 0) for s in status
                ):
                    raise ValueError("unexpected session recovery")
            if b["size"] - a["size"] != 4 * (12 * SITES + 128) * setting[0]:
                raise ValueError("unexpected workspace")
    if expected:
        raise ValueError("missing session")


def match_repeat(series, repeat, variants=BUILDS):
    expected = [r for r in reversed(series) if r["bits"] == 64]
    for r, ref in zip(repeat, expected, strict=True):
        if (
            key(r) != key(ref)
            or any(r[k] != ref[k] for k in (*MATCH, "native"))
            or r["programs"] != {k: ref["programs"][k] for k in variants}
            or set(r["results"]) != set(MODES[1:])
        ):
            raise ValueError("unmatched repeat")
        for mode, builds in r["results"].items():
            if tuple(builds) != variants[::-1]:
                raise ValueError("wrong starting order")
            for name, result in builds.items():
                original = ref["results"][mode][name]
                if any(
                    result[k] != original[k] for k in ("finite", "status", "retries")
                ):
                    raise ValueError("repeat changed outcome")
                if len(result["ns"]) != 10 or min(result["ns"]) <= 0:
                    raise ValueError("invalid repeat timing")


def summary(series, repeat, variants=BUILDS):
    other = {key(r): r for r in repeat}
    trials = [[], []]
    for r in series:
        if r["bits"] != 64:
            continue
        for mode in MODES[1:]:
            times = []
            paired = []
            for i, trial in enumerate((r, other[key(r)])):
                results = trial["results"][mode]
                a, b = (results[k]["ns"] for k in variants)
                values = [100 * (1 - y / x) for x, y in zip(a, b, strict=True)]
                trials[i].extend(values)
                paired.extend(values)
                times.extend((median(a), median(b)))
            print(
                r["input"],
                "weighted" if r["weighted"] else "ordinary",
                mode,
                *(r["results"][mode][k]["schedule"]["rounds"] for k in variants),
                *(f"{t / 1e6:.2f}" for t in times),
                f"{median(paired):.2f}%",
                f"{sum(p > 0 for p in paired)}/{len(paired)}",
            )
    for label, pairs in zip(
        ("first", "reverse", "all"), (*trials, trials[0] + trials[1]), strict=True
    ):
        print(
            label, f"{median(pairs):.2f}%", f"{sum(p > 0 for p in pairs)}/{len(pairs)}"
        )


if __name__ == "__main__":
    data, repeat = rows("elect"), rows("elect_repeat")
    check(data, rows("elect_sessions"))
    match_repeat(data, repeat)
    summary(data, repeat)
