"""Check the spatial schedule, original vertex labels and timing rotations."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

from .chunk_report import CNA, QN, references
from .collect_report import savings
from .fetch_report import matched
from .finish_bench import SCATTER_BUILDS
from .finish_report import read, replay, samples
from .live_report import ms, pack_control, series, tail
from .resident_report import rows
from .ridge_exact import PREFIX
from .scatter import POLICIES
from .scatter_audit import AUDIT
from .scatter_controls import BUILDS, SETTINGS
from .scatter_file import FILE, LIVE
from .span_report import programs, schedules
from .sustain_report import label
from .whole import orders


def controls(data, known, smoke=False, tiny=False):
    settings = SETTINGS[-1:] if smoke else SETTINGS
    for r, ref, grid in zip(
        data, rows("elect_sessions"), rows("grid_controls"), strict=True
    ):
        programs(r, (*BUILDS, "collect"), ref["native"], known)
        if (
            any(r[k] != ref[k] for k in ("mode", "weighted"))
            or r["n"] != (8 if tiny else (259 if smoke else ref["n"]))
            or (not (smoke or tiny) and r["geometry"] != ref["geometry"])
            or set(r["results"]) != set(BUILDS)
            or r["results"][BUILDS[0]] != r["results"][BUILDS[1]]
        ):
            raise ValueError("wrong precision control")
        result = r["results"][BUILDS[0]]
        flat = result["flat"]
        if (
            result["grid"] != grid["geometry"]
            or len(flat) != 10
            or not flat[2] & 1
            or any(
                s & 8 or (s and i != 2 and r["mode"] != "single")
                for i, s in enumerate(flat)
            )
            or result["drained"] is not (None if r["weighted"] else True)
        ):
            raise ValueError("invalid row recovery")
        special = result["control"]
        if (
            not special["tie"]
            or special["tie"] & 8
            or (special["status"] and r["mode"] != "single")
            or (r["weighted"] and PREFIX + 1 not in special["hidden"])
            or len(bytes.fromhex(special["geometry"])) != 32
        ):
            raise ValueError("incorrect tie or hidden site")
        for t, args in zip(result["runs"], settings, strict=True):
            if (
                tuple(t[k] for k in ("buffers", "reuse", "compact")) != args
                or t["status"] != [2 if r["mode"] == "single" and not tiny else 0] * 6
            ):
                raise ValueError("unexpected stream recovery")


def audit(records, refs, known, calls):
    baseline = {
        (r["n"], r["weighted"]): r for r in rows("split_checks") if r["bits"] == 64
    }
    cases = product((CNA, QN), (True, False), ("mixed", "double"))
    for r, (n, weighted, mode) in zip(records, cases, strict=True):
        ref = refs[n, weighted]
        programs(r, AUDIT, ref["native"], known)
        prior = baseline[n, weighted]["results"][mode]["round"]
        if (
            any(r[k] != ref[k] for k in ("n", "weighted", "input_digest"))
            or r["mode"] != mode
            or r["geometry"] != ref["frames"][0]
            or r["original"]
            != {k: v for k, v in prior.items() if k not in ("cut", "ns")}
        ):
            raise ValueError("incorrect audit reference")
        for field, name in zip(("original", "reordered"), LIVE, strict=True):
            trial = r[field]
            schedules(trial, n, 256)
            seed = calls[n, weighted, mode][name][0]["counters"][0]
            if [trial[k] for k in ("status", "finite", "retries")] != seed:
                raise ValueError("changed seed counters")


def probe(r, ref, variants, known):
    programs(r, (*variants, "collect"), ref["native"], known)
    if (
        r["input_digest"] != ref["input_digest"]
        or r["n"] != ref["n"]
        or r["geometry"] != ref["frames"][:9]
    ):
        raise ValueError("incorrect probe reference")


def diagnostics(records, refs, known, calls):
    screen = records("screen")
    for r, (n, policy) in zip(screen, product((CNA, QN), POLICIES), strict=True):
        probe(r, refs[n, True], LIVE[:1], known)
        runs = calls[n, True, "mixed"]
        if (
            r["policy"] != policy
            or len(r["ns"]) != 9
            or min(r["ns"]) <= 0
            or len(r["status"]) != 9
            or any(
                a or b != base[1] or c < 0
                for (a, b, c), base in zip(
                    r["status"], runs["round"][0]["counters"][:9], strict=True
                )
            )
        ):
            raise ValueError("invalid policy screen")
        if policy in ("input", "rotate"):
            name = "round" if policy == "input" else "rotate"
            if r["status"] != runs[name][0]["counters"][:9]:
                raise ValueError("changed screen schedule")
    files = records("file")
    for r, key in zip(files, product((CNA, QN), (True, False)), strict=True):
        probe(r, refs[key], LIVE[1:], known)
        baseline = calls[(*key, "mixed")]["round"][0]["counters"][:9]
        counters = {}
        for t, name in zip(
            r["runs"], (k for g in orders(FILE) for k in g), strict=True
        ):
            if (
                t["variant"] != name
                or r["weighted"] != key[1]
                or len(t["ns"]) != 9
                or min(t["ns"] + [t["open_ns"]]) <= 0
                or sum(t["ns"]) + t["open_ns"] >= t["total_ns"]
                or counters.setdefault(name, t["status"]) != t["status"]
                or any(
                    a or b != base[1] or c < 0
                    for (a, b, c), base in zip(t["status"], baseline, strict=True)
                )
            ):
                raise ValueError("invalid file-order probe")
    (raw,) = records("raw")
    ref = refs[CNA, True]
    programs(raw, AUDIT, ref["native"], known)
    if (
        any(raw[k] != ref[k] for k in ("n", "weighted", "input_digest"))
        or raw["geometry"] != ref["frames"][0]
        or set(raw["results"]) != {"input", *FILE}
    ):
        raise ValueError("wrong file-order audit")
    for name, t in raw["results"].items():
        schedules(t, CNA, 256)
        if (
            t["status"]
            or t["finite"] != files[0]["runs"][0]["status"][0][1]
            or not 0 <= t["scans"] <= t["schedule"]["proposals"] + 28
            or not 0 <= t["slots"] <= 12 * CNA * t["scans"]
            or t["retries"] < 0
        ):
            raise ValueError("invalid file-order scans")
        if name in FILE:
            trial = next(v for v in files[0]["runs"] if v["variant"] == name)
            if t["retries"] != trial["status"][0][2]:
                raise ValueError("changed file-order traversal")
    return screen, files, raw


def checked(directory=None):
    def records(name):
        return read(directory, name, "scatter")

    refs = references(rows("chunk_inputs"))
    if directory is not None and references(records("refs")) != refs:
        raise ValueError("changed CPU references")
    known = {}
    (pack,) = records("pack")
    pack_control(pack)
    controls(records("controls"), known)
    controls(records("smoke"), known, smoke=True)
    controls(records("tiny"), known, tiny=True)
    timings = replay(records(""), refs, known, scatter=True)
    calls = matched(records("calls"), refs, known, builds=LIVE, reordered=LIVE[1:])
    checks = records("audit")
    audit(checks, refs, known, calls)
    screen, files, raw = diagnostics(records, refs, known, calls)
    return timings, calls, checks, screen, files, raw


def report(directory=None):
    timings, calls, checks, screen, files, raw = checked(directory)
    for n in (CNA, QN):
        print(
            f"| {label((n, True))} | "
            + " | ".join(ms(r["ns"][1:]) for r in screen if r["n"] == n)
            + " |"
        )
    for r in checks:
        if r["mode"] == "mixed":
            fields = []
            for name in ("original", "reordered"):
                counts = r[name]["schedule"]
                fields.extend(
                    [
                        counts["rounds"],
                        counts["proposals"],
                        counts["overlap"] + counts["adjacent"],
                        r[name]["retries"],
                    ]
                )
            print(
                f"| {label((r['n'], r['weighted']))} | "
                + " | ".join(map(str, fields))
                + " |"
            )
    for (n, weighted, mode), group in calls.items():
        x, y = (group[k] for k in LIVE)
        a, b = series(x), series(y)
        c, d = ([t["total_ns"] for t in g] for g in (x, y))
        print(
            f"| {label((n, weighted))} | {mode} | {ms(a)} | {ms(b)} | {savings(b, a)} | {tail(x)} | {tail(y)} | {ms(c)} | {ms(d)} | {savings(d, c)} |"
        )
    for (weighted, mode, n), data in timings.items():
        for route, name in (("gpu", "GPU"), ("fixed", "Hybrid")):
            groups = [data[route, build] for build in SCATTER_BUILDS]
            a, b = (samples(group) for group in groups)
            same = sum(
                x["sm_mhz"][0] == y["sm_mhz"][0] for x, y in zip(*groups, strict=True)
            )
            setup = ms([t["order_ns"] for t in groups[1]])
            print(
                f"| {label((n, weighted))} | {mode} | {name} | {setup} | {ms(a[0])} | {ms(b[0])} | {savings(b[0], a[0])} | {ms(a[1])} | {ms(b[1])} | {savings(b[1], a[1])} | {same}/{len(a[0])} |"
            )
    for name in ("input", *FILE):
        t = raw["results"][name]
        c = t["schedule"]
        print(
            f"| {label((CNA, True))} | {name} | {c['rounds']} | {c['proposals']} | {t['scans']} | {t['slots']} | {t['retries']} |"
        )
    for r in files:
        stats = []
        for name in FILE:
            group = [t for t in r["runs"] if t["variant"] == name]
            stats.extend(
                [
                    ms([median(t["ns"][1:]) for t in group]),
                    ms([t["total_ns"] for t in group]),
                    str(sum(s[0] != 0 for t in group for s in t["status"])),
                ]
            )
        print(f"| {label((r['n'], r['weighted']))} | " + " | ".join(stats) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    report(parser.parse_args().directory)
