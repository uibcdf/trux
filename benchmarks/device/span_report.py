"""Check wide vote segments, local probes and matched CUDA timings offline."""

from itertools import product
from statistics import median

from .block_controls import check_scans
from .block_report import workspace
from .chunk_report import NAMES, references
from .elect_report import match_repeat
from .elect_sessions import SETTINGS
from .hint_report import inspections
from .local_report import check_counts
from .resident import MODES
from .resident_report import rows
from .slab_report import key
from .span_controls import BUILDS, SITES, SIZES, STEPS
from .span_scans import WIDTHS
from .waves import check_schedule
from .whole_report import MATCH

BASE, NEW = BUILDS
WIDE = ("w128", "w160", "w192", "w224", "w256")
STAGED = ("w128", "g192", "g224", "g256", "g16")
OUTER = ("w128", "s128", "g224", "s224", "s256")


def programs(row, names, native, known):
    if row["native"] != native or set(row["programs"]) != set(names):
        raise ValueError("unexpected build")
    for name, stamp in row["programs"].items():
        if len(bytes.fromhex(stamp)) != 32 or known.setdefault(name, stamp) != stamp:
            raise ValueError("changed program")
    if len(set(known.values())) != len(known):
        raise ValueError("identical binaries")


def schedules(trial, n, width, frames=1):
    counts = trial["schedule"]
    check_schedule(f"b{width}", counts, n, frames=frames)
    check_counts(trial["searches"], counts["proposals"] + 28 * frames)
    if (
        counts["pairs"] != counts["excluded"]
        or (width > 1 and not counts["pairs"])
        or trial["searches"]["searches"] < frames * inspections(n)
    ):
        raise ValueError("incomplete audit")


def main_trials(data, repeat, known):
    prior = rows("block")
    for row, ref in zip(data, prior, strict=True):
        programs(row, (*BUILDS, *("audit_" + k for k in BUILDS)), ref["native"], known)
        if (
            key(row) != key(ref)
            or any(row[k] != ref[k] for k in MATCH)
            or set(row["results"]) != set(ref["results"])
        ):
            raise ValueError("unmatched reference")
        for mode, builds in row["results"].items():
            previous = ref["results"][mode]["overlay"]
            if tuple(builds) != BUILDS or builds[BASE] != {
                **previous,
                "ns": builds[BASE]["ns"],
            }:
                raise ValueError("changed baseline")
            for trial in builds.values():
                t = trial["ns"]
                if len(t) != (10 if row["bits"] == 64 else 0) or any(v <= 0 for v in t):
                    raise ValueError("wrong timing count")
            target = builds[NEW]
            if (
                any(target[k] != previous[k] for k in ("finite", "cut", "status"))
                or target["retries"] < 0
                or (mode != "mixed" and target["retries"])
            ):
                raise ValueError("changed recovery")
            if mode == "single":
                if target != {**previous, "ns": []}:
                    raise ValueError("changed single path")
                continue
            n = row["n"]
            schedules(target, n, 256 if n > 8192 else 128)
            if (target["schedule"]["peak"] > 128) != (n > 8192):
                raise ValueError("unexpected admission width")
            if any(
                target[k] != row["results"]["double"][NEW][k]
                for k in ("schedule", "searches")
            ):
                raise ValueError("changed decisions across arithmetic modes")
    match_repeat(data, repeat, BUILDS)


def screens(data, trials, audit, known):
    refs = {r["n"]: r for r in data if r["bits"] == 64 and r["weighted"]}
    settings = (
        (36193, WIDE),
        (7232, WIDE),
        (36193, STAGED),
        (36193, OUTER),
        (7232, OUTER),
    )
    for row, (n, order) in zip(trials, settings, strict=True):
        ref = refs[n]
        programs(row, order, ref["native"], known)
        if (
            key(row) != key(ref)
            or any(row[k] != ref[k] for k in MATCH)
            or set(row["results"]) != set(MODES[1:])
        ):
            raise ValueError("wrong screen input")
        for mode, builds in row["results"].items():
            if tuple(builds) != order:
                raise ValueError("wrong rotation")
            for name, r in builds.items():
                if (
                    r["status"]
                    or r["finite"] != row["cells"]
                    or len(r["ns"]) != len(order)
                    or min(r["ns"]) <= 0
                    or (
                        name in BUILDS
                        and r["retries"] != ref["results"][mode][name]["retries"]
                    )
                ):
                    raise ValueError("invalid screen")
    qn = refs[36193]
    programs(audit, ["audit_" + k for k in WIDTHS], qn["native"], known)
    if (
        any(
            audit[k] != qn[k]
            for k in ("n", "input", "geometry", "input_digest", "weighted")
        )
        or audit["mode"] != "mixed"
        or set(audit["results"]) != set(WIDTHS)
    ):
        raise ValueError("wrong scan reference")
    for name, width in WIDTHS.items():
        item = audit["results"][name]
        schedule = item["schedule"]
        check_schedule(f"b{width}", schedule, qn["n"])
        if (
            schedule["pairs"] != schedule["excluded"]
            or any(
                r["results"]["mixed"][name]["retries"] != item["retries"]
                for r in trials
                if r["n"] == qn["n"] and name in r["programs"]
            )
            or (name in BUILDS and schedule != qn["results"]["mixed"][name]["schedule"])
        ):
            raise ValueError("unmatched scan audit")
    old, new = (audit["results"][k] for k in ("g256", NEW))
    if (
        old["schedule"] != new["schedule"]
        or old["scans"] != 2
        or old["largest"] != 122904
        or old["site"] != 18641
        or old["slots"] != 123409
        or any(new[k] for k in ("scans", "slots", "largest", "site"))
    ):
        raise ValueError("changed exhaustive scan")


def extra(n, mode):
    return 0 if mode == "single" else 4 * max(0, min(n - 8192, 256) - 128)


def controls(data, sessions, native, known):
    programs(data, (*BUILDS, "audit_" + NEW), native, known)
    for mode, trials in data["fallback"].items():
        check_scans(trials)
        for t, n in zip(trials, (519, 520, 521), strict=True):
            schedules(t, n, 1)
            if t["status"][0][0] or len(t["geometry"]) != 64:
                raise ValueError("incorrect fallback")
    if set(data["fallback"]) != set(MODES[1:]):
        raise ValueError("missing exhaustive controls")
    for case, expected in zip(
        data["cases"], product((False, True), MODES[1:]), strict=True
    ):
        if (case["weighted"], case["mode"]) != expected:
            raise ValueError("missing precision case")
        a, b = (case["errors"][name] for name in BUILDS)
        if a != b or a["status"] != [0, 16] or a["overflow"] != 4 or a["capacity"] <= 0:
            raise ValueError("incorrect isolation")
        for t, (frames, step) in zip(
            case["trials"], product((1, 2), STEPS), strict=True
        ):
            schedules(t, SITES, min(step, 256), frames)
            if (
                (t["frames"], t["step"]) != (frames, step)
                or len(t["status"]) != frames
                or any(s[0] for s in t["status"])
                or (step == SITES and t["schedule"]["peak"] <= 128)
                or (frames == 2 and t["geometry"] != case["geometry"])
            ):
                raise ValueError("incorrect partial launch")
        for t, n in zip(
            case["tails"], SIZES if case["mode"] == "mixed" else (), strict=True
        ):
            schedules(t, n, 128 + extra(n, "mixed") // 4)
            if t["n"] != n or t["status"][0][0] or len(t["geometry"]) != 64:
                raise ValueError("incorrect tail")
    for r, (weighted, mode) in zip(
        sessions, product((False, True), MODES), strict=True
    ):
        programs(r, BUILDS, native, known)
        if (
            r["n"] != SITES
            or r["weighted"] != weighted
            or r["mode"] != mode
            or len(r["geometry"]) != 64
        ):
            raise ValueError("incorrect session")
        for setting, a, b in zip(
            SETTINGS, r["results"][BASE], r["results"][NEW], strict=True
        ):
            frames, buffers, reuse = setting
            size = workspace(SITES, mode, "overlay", frames, buffers, reuse)
            if (
                a["size"] != size
                or (a["frames"], a["buffers"], a["reuse"]) != setting
                or a["status"] != [2 if mode == "single" else 0] * 5
                or b != {**a, "size": size + frames * extra(SITES, mode)}
            ):
                raise ValueError("session allocation or recovery changed")


def sequences(trials, native, known):
    refs = references(rows("chunk_inputs"))
    cases = ((n, w) for n, end in ((7232, 9), (36193, 3)) for w in (1, 2, end))
    for row, (n, width) in zip(trials, cases, strict=True):
        programs(row, BUILDS, native, known)
        ref = refs[n, True]
        if (
            any(
                row[k] != ref[k]
                for k in ("input", "n", "frames", "weighted", "input_digest")
            )
            or row["width"] != width
            or row["mode"] != "mixed"
            or row["buffers"] != 2
            or not row["reuse"]
            or not row["sequence"]
            or row["count"] != len(ref["frames"]) - 1
            or tuple(row["results"]) != BUILDS
        ):
            raise ValueError("changed sequence settings")
        for name, t in row["results"].items():
            size = workspace(n, "mixed", "overlay", width, 2, True)
            if name == NEW:
                size += width * extra(n, "mixed")
            if (
                t["device"] != size
                or t["pinned"] != 2 * (192 * n * width + 20 * width + 4)
                or len(t["ns"]) != 4
                or min(t["ns"] + [t["open_ns"], t["seed_ns"], t["close_ns"]]) <= 0
            ):
                raise ValueError("incorrect sequence timing or allocation")


def paired(a, b):
    times = [100 * (1 - y / x) for x, y in zip(a, b, strict=True)]
    return f"{median(times):+.2f}%", f"{sum(t > 0 for t in times)}/{len(times)}"


def timings(data, repeat):
    other = {key(row): row for row in repeat}
    for row in data:
        if row["bits"] != 64:
            continue
        for mode, builds in row["results"].items():
            before, after = builds[BASE], builds[NEW]
            again = other[key(row)]["results"][mode]
            a = before["ns"] + again[BASE]["ns"]
            b = after["ns"] + again[NEW]["ns"]
            columns = [
                NAMES[row["n"]],
                "weighted" if row["weighted"] else "ordinary",
                mode,
                f"{before['schedule']['rounds']} → {after['schedule']['rounds']}",
                f"{median(a) / 1e6:.2f}",
                f"{median(b) / 1e6:.2f}",
                *paired(a, b),
            ]
            print("|", " | ".join(columns), "|")


def report():
    data, repeat, trials, seq = map(
        rows, ("span", "span_repeat", "span_screen", "span_sequence")
    )
    known = {}
    native = data[0]["native"]
    main_trials(data, repeat, known)
    screens(data, trials, rows("span_scans")[0], known)
    controls(rows("span_controls")[0], rows("span_sessions"), native, known)
    sequences(seq, native, known)
    for x, y in zip(rows("late_controls"), rows("span_small"), strict=True):
        programs(y, (NEW, "audit_" + NEW), native, known)
        if y != {**x, "programs": y["programs"]}:
            raise ValueError("changed small cases")
    (smoke,) = rows("span_smoke")
    programs(smoke, ("smoke",), native, known)
    if (
        len(smoke["geometry"]) != 64
        or len(smoke["status"]) != 2
        or any(status or cells <= 0 for status, cells, _ in smoke["status"])
    ):
        raise ValueError("invalid smoke test")
    timings(data, repeat)
    for row in seq:
        a, b = (row["results"][k]["ns"] for k in BUILDS)
        scale = 1e6 * row["count"]
        columns = [
            NAMES[row["n"]],
            str(row["width"]),
            f"{median(a) / scale:.2f}",
            f"{median(b) / scale:.2f}",
            *paired(a, b),
        ]
        print("|", " | ".join(columns), "|")


if __name__ == "__main__":
    report()
