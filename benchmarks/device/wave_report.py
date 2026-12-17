"""Validate the private CUDA experiment and reproduce the tables without a GPU."""

from itertools import product
from statistics import median

from .chunk_width import WIDTHS
from .hint_report import SITES, check_disputes
from .resident import MODES
from .resident_report import rows
from .slab_report import key
from .waves import BUILDS, ROUTES, WAVES, check_schedule

STRATEGIES = ("fresh", "session", "reuse")


def check_waves(series):
    expected = {
        (name, weighted, 1, n, bits)
        for name, whole in SITES.items()
        for weighted, n, bits in product((False, True), (1023, whole), (32, 64))
    }
    previous = {key(r): r for r in rows("hints")}
    programs = series[0]["programs"]
    native = series[0]["native"]
    if set(programs) != set(BUILDS) or len(set(programs.values())) != len(BUILDS):
        raise ValueError("missing variants")
    for r in series:
        if key(r) not in expected or r["programs"] != programs or r["native"] != native:
            raise ValueError("wrong wave matrix")
        expected.remove(key(r))
        if key(r) in previous and any(
            r[k] != v
            for k, v in previous[key(r)].items()
            if k not in ("results", "programs")
        ):
            raise ValueError("changed complete mesh")
        check_disputes(r)
        modes = MODES if r["bits"] == 32 else MODES[1:]
        if set(r["results"]) != set(modes):
            raise ValueError("wrong precision matrix")
        for mode, trials in r["results"].items():
            if set(trials) != set(ROUTES):
                raise ValueError("missing constructor")
            for name, t in trials.items():
                ns = t["total_ns"]
                if (
                    len(ns) != (5 if r["bits"] == 64 else 0)
                    or min([t["first_ns"], *ns]) <= 0
                ):
                    raise ValueError("invalid timing history")
                status = 2 if mode == "single" else 0
                if (
                    t["status"] != status
                    or t["finite"] != (0 if status else r["cells"])
                    or t.get("cut_status", status) != status
                ):
                    raise ValueError("invalid recovery")
                if name in WAVES and not status:
                    counts = t["schedule"]
                    check_schedule(name, counts, r["n"])
                    if not min(counts[k] for k in ("overlap", "adjacent", "pairs")):
                        raise ValueError("missing cross checks")
                    if (
                        r["n"] <= 2048
                        and t["searches"]["searches"] != counts["proposals"] + 28
                    ):
                        raise ValueError("incomplete cavity audit")
    if expected:
        raise ValueError("incomplete wave matrix")
    return programs, native


def check_motion_dispute(r):
    proofs = r["disputes"]
    if not (r["weighted"] and r["n"] == 36193):
        if proofs:
            raise ValueError("new motion dispute")
        return
    if len(proofs) != 1:
        raise ValueError("missing motion certificate")
    proof = proofs[0]
    sites = {5968, 11140, 15982, 21116, 32726}
    keep = {frozenset(t) for t in proof["accepted"]}
    reject = {frozenset(t[:4]) for t in proof["rejected"]}
    if (
        proof["frame"] != 9
        or proof["tests"] != 2 * (r["n"] - 4)
        or len(keep) != len(proof["accepted"])
        or len(keep) != 2
        or len(reject) != len(proof["rejected"])
        or len(reject) != 3
        or keep | reject != {frozenset(sites - {i}) for i in sites}
        or any(len(t) != 5 or set(t) != sites for t in proof["rejected"])
    ):
        raise ValueError("invalid motion certificate")


def check_sessions(series, hosts, programs, native):
    cases = {
        (name, w, n)
        for name, total in SITES.items()
        for w in (False, True)
        for n in ((128, 1023, total) if total == 7232 else (total,))
    }
    if len({r["control"] for r in hosts}) != 1:
        raise ValueError("missing CPU control")
    for r, h in zip(series, hosts, strict=True):
        case = (r["input"], r["weighted"], r["n"])
        if case not in cases or r["native"] != native:
            raise ValueError("wrong trajectory matrix")
        cases.remove(case)
        check_motion_dispute(r)
        if any(
            h[k] != r[k]
            for k in (
                "input",
                "weighted",
                "n",
                "native",
                "batch",
                "length",
                "input_digest",
                "geometry",
            )
        ):
            raise ValueError("CPU trajectory mismatch")
        n, b, length = r["n"], r["batch"], r["length"]
        if b != {128: 32, 1023: 32, 7232: 8, 36193: 4}[n] or length != 3 * b + 1:
            raise ValueError("unexpected chunk schedule")
        if len(h["chunks"]) != 3 or any(
            set(c) != {"1", "2", "4"}
            or any(len(t) != 3 or min(t) <= 0 for t in c.values())
            for c in h["chunks"]
        ):
            raise ValueError("missing CPU timings")
        if (
            r["cpu"]["geometry"] != r["geometry"]
            or len(r["cpu"]["ns"]) != length
            or min(r["cpu"]["ns"]) <= 0
        ):
            raise ValueError("missing CPU replay")
        for layout in ("live", "chunk"):
            runs = r[layout]
            route = ("b32" if n <= 1023 else "b64") if layout == "live" else "one"
            if runs["route"] != route or runs["program"] != programs[route]:
                raise ValueError("wrong session variant")
            for strategy in STRATEGIES:
                a = runs[strategy]
                if a["geometry"] != r["geometry"] or a["status"] != [0] * length:
                    raise ValueError("incomplete device trajectory")
                if (
                    len(a["ns"]) != (length if layout == "live" else 4)
                    or min([a["open_ns"], *a["ns"], a["close_ns"]]) <= 0
                ):
                    raise ValueError("incomplete timings")
            if (
                runs["reuse"]["device_bytes"] - runs["session"]["device_bytes"]
                != 64 * n
            ):
                raise ValueError("wrong candidate allocation")
    if cases:
        raise ValueError("missing trajectory")


def table(r, h):
    b = r["batch"]
    cpu = median(r["cpu"]["ns"][1:])
    live = [median(r["live"][s]["ns"][1:]) for s in STRATEGIES]
    workers = [median(t for c in h["chunks"] for t in c[str(w)]) / b for w in (1, 2, 4)]
    chunks = [median(r["chunk"][s]["ns"][:3]) / b for s in STRATEGIES]
    end = []
    for layout in ("live", "chunk"):
        a = r[layout]["reuse"]
        end.append((a["open_ns"] + sum(a["ns"]) + a["close_ns"]) / r["length"])
    label = "weighted" if r["weighted"] else "ordinary"
    values = " | ".join(f"{v / 1e6:.3f}" for v in (cpu, *live, *workers, *chunks, *end))
    return f"| {r['n']} | {label} | {b} | {values} |"


def widths(series, sweeps):
    if len(series) != len(sweeps):
        raise ValueError("incomplete width matrix")
    lines = []
    for r, s in zip(series, sweeps, strict=True):
        n = r["n"]
        frames = r["length"] - 1
        if (
            any(
                s[k] != r[k]
                for k in (
                    "input",
                    "weighted",
                    "n",
                    "native",
                    "length",
                    "input_digest",
                    "geometry",
                )
            )
            or s["program"] != r["chunk"]["program"]
            or set(s["results"]) != {str(b) for b in WIDTHS[n]}
        ):
            raise ValueError("width baseline mismatch")
        values = []
        for b in WIDTHS[n]:
            trial = s["results"][str(b)]
            if (
                trial["geometry"] != r["geometry"]
                or trial["status"] != [0] * (frames + 1)
                or len(trial["ns"]) * b != frames
                or min(
                    [
                        trial["open_ns"],
                        trial["close_ns"],
                        trial["first_ns"],
                        *trial["ns"],
                    ]
                )
                <= 0
                or b * n > 262144
            ):
                raise ValueError("incomplete sweep")
            values.append(
                f"{b} × {frames // b} ({sum(trial['ns']) / frames / 1e6:.3f})"
            )
        label = "weighted" if r["weighted"] else "ordinary"
        lines.append(" | ".join([f"| {n}", label, ", ".join(values) + " |"]))
    return lines


def report():
    series, hosts = rows("trajectory"), rows("trajectory_cpu")
    waves = rows("waves")
    programs, native = check_waves(waves)
    check_sessions(series, hosts, programs, native)
    for r, h in zip(series, hosts, strict=True):
        print(table(r, h))
    for line in widths(series, rows("widths")):
        print(line)
    for r in waves:
        if r["bits"] != 64 or r["n"] == 1023:
            continue
        for mode, results in r["results"].items():
            values = " | ".join(
                f"{median(results[name]['total_ns']) / 1e6:.2f}" for name in ROUTES
            )
            label = "weighted" if r["weighted"] else "ordinary"
            print(f"| {r['n']} | {label} | {mode} | {values} |")


if __name__ == "__main__":
    report()
