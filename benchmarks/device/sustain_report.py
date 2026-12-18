"""Replay every automatic split and compare complete, uninterrupted sessions."""

from itertools import product
from statistics import median

from .adaptive import capacity, scan_shape
from .balance import Balance
from .balance_bench import WIDTH, fingerprint
from .block_report import workspace
from .chunk_report import NAMES, references
from .overlap import estimate
from .resident import MODES
from .resident_report import rows
from .rounds import ROUND_SESSIONS
from .steady import SteadyBalance
from .sustain import RateBalance, SustainedBalance, WorkerBalance
from .sustain_bench import ROUTES, indices, lengths, schedule


def check_sample(call, n, width, frames, elapsed, *, overlap=False):
    jobs, size = scan_shape(n, width, 3, frames)
    cpu, span = call["scan_cpu_ns"], call["scan_span_ns"]
    if (
        jobs < 1
        or call["checked"] != jobs * size
        or not 0 < span <= call["scan_ns"] < elapsed
        or not 0 <= cpu <= jobs * span
    ):
        raise ValueError("invalid CPU capacity measurement")
    if overlap:
        windows = call["scan_windows"]
        if (
            len(windows) != jobs
            or type(call["scan_timeout"]) is not bool
            or any(not (0 <= a < b <= span and 0 <= c <= b - a) for a, b, c in windows)
            or estimate(windows) != (cpu, span, call["capacity"])
        ):
            raise ValueError("invalid validation overlap")
    elif call["capacity"] != capacity(jobs, cpu, span):
        raise ValueError("invalid CPU capacity measurement")
    return call["capacity"]


def check_collection(call, elapsed):
    """Check clock offsets relative to the start of device service."""
    device = call["device_ns"]
    start, end = call["host_start_ns"], call["host_end_ns"]
    lag, join = call["host_lag_ns"], call["join_ns"]
    if (
        any(type(t) is not int for t in (start, end, lag, join))
        or end - start != call["host_span_ns"]
        or lag != max(0, end - device)
        or not 0 <= lag <= join
        or max(0, -start) + device + join > elapsed
        or (call["host"] and (end <= 0 or start >= device))
        or (not call["host"] and any((start, end, lag, join)))
    ):
        raise ValueError("invalid CPU completion or collection timing")


def check_trial(
    t,
    route,
    ref,
    *,
    groups=None,
    extra_bytes=0,
    width=None,
    mode="mixed",
    compact=False,
    budgets=None,
    shared=False,
    round_timing=False,
):
    n = ref["n"]
    b = WIDTH[n] if width is None else width
    payload = (96 if compact else 192) * n * b
    device_bytes = workspace(n, mode, "b5", b, 0, True) + 2 * payload + extra_bytes
    model = {
        "rate": RateBalance,
        "workers": WorkerBalance,
        "sustained": SustainedBalance,
    }.get(route, Balance)(b, 3)
    pieces = [t[k] for k in ("open_ns", "seed_ns", "service_ns", "close_ns")]
    if (
        t["route"] != route
        or t["seed_status"] != [0]
        or min(pieces) <= 0
        or sum(pieces) != t["ns"]
        or sum(c["ns"] for c in t["calls"]) > t["service_ns"]
        or t["device"] != device_bytes
        or t["pinned"] != 2 * (payload + 20 * b + 4)
    ):
        raise ValueError("invalid route, timing or allocation")
    route = route.removeprefix("separate_")
    if groups is None:
        groups, sizes = indices(b), lengths(b)
    else:
        sizes = list(map(len, groups))
    models = {}
    if budgets is None:
        budgets = [None] * len(groups)
    for call, size, group, limit in zip(
        t["calls"], sizes, groups, budgets, strict=True
    ):
        elapsed = call["ns"]
        if limit is not None:
            if call["budget"] != limit or not 0 <= call["change_ns"] < elapsed:
                raise ValueError("invalid CPU budget or resize timing")
            elapsed -= call["change_ns"]
            if route in ROUND_SESSIONS or route in ("adaptive", "overlap"):
                key = (
                    limit
                    if route in ROUND_SESSIONS
                    else check_sample(
                        call, n, b, size, elapsed, overlap=route == "overlap"
                    )
                )
                if route in ("adaptive", "overlap"):
                    elapsed -= call["scan_ns"]
                if key not in models:
                    cls = (
                        ROUND_SESSIONS[route].balance_type
                        if route in ROUND_SESSIONS
                        else SteadyBalance
                    )
                    models[key] = cls(b, key)
                model = models[key]
        elif route in ROUND_SESSIONS or route in ("adaptive", "overlap"):
            raise ValueError("missing CPU budget")
        if size == 1 or route == "gpu":
            count = 0
        elif route == "fixed":
            count = 3
        else:
            count = model.choose(size)
        if (
            call["ns"] <= 0
            or call["host"] != count
            or call["device"] != size - count
            or call["status"] != [0] * (size - count)
            or call["geometry"] != fingerprint([ref["frames"][i] for i in group])
        ):
            raise ValueError("changed geometry, scheduling or recovery")
        workers = call["workers"]
        bound = 3 if shared and route not in ROUND_SESSIONS else limit or 3
        if not int(count > 0) <= workers <= min(count, bound):
            raise ValueError("invalid CPU workers")
        if route == "gpu" or size == 1:
            continue
        device = call["device_ns"]
        span, overlap = call["host_span_ns"], call["overlap_worker_ns"]
        if (
            not 0 < device <= elapsed
            or not 0 <= span <= elapsed
            or not 0 <= overlap <= workers * min(device, span)
            or (count and not overlap)
            or (not count and span)
        ):
            raise ValueError("invalid host overlap")
        if round_timing:
            check_collection(call, elapsed)
        if route != "fixed":
            model.observe(call)


def check_controls(controls, native, *, builds=("b5",)):
    expected = {
        (r["weighted"], r["mode"]): r["geometry"] for r in rows("balance_controls")
    }
    if not controls:
        raise ValueError("missing controls")
    programs = controls[0]["programs"]
    if set(programs) != set(builds) or any(
        len(bytes.fromhex(digest)) != 32 for digest in programs.values()
    ):
        raise ValueError("incorrect device program")
    for row, key in zip(controls, product((False, True), MODES), strict=True):
        if (
            (row["weighted"], row["mode"]) != key
            or row["geometry"] != expected[key]
            or row["native"] != native
            or row["programs"] != programs
        ):
            raise ValueError("mismatched precision or build")
        for case, options in zip(
            row["trials"], product((1, 2, 3), range(3), (False, True)), strict=True
        ):
            host = min(2 * options[0], 3)
            flags = [2 if row["mode"] == "single" else 0] * (20 - host)
            flags[2] = flags[12] = 1
            if (
                (case["workers"], case["buffers"], case["cache"]) != options
                or case["host"] != host
                or case["status"] != flags
            ):
                raise ValueError("invalid calibration control")
    return programs


def verify(data, controls):
    refs = references(rows("chunk_inputs"))
    programs = check_controls(controls, next(iter(refs.values()))["native"])
    remaining = set(product(refs, (False, True)))
    result = {key: {route: [] for route in ROUTES} for key in refs}
    for row in data:
        key = row["n"], row["weighted"]
        pair = key, row["reverse"]
        if pair not in remaining:
            raise ValueError("unexpected or duplicated rotation")
        remaining.remove(pair)
        ref = refs[key]
        if (
            any(row[k] != ref[k] for k in ("input", "input_digest", "native"))
            or row["programs"] != programs
            or row["width"] != WIDTH[row["n"]]
            or row["mode"] != "mixed"
        ):
            raise ValueError("unmatched trial")
        for trial, route in zip(row["trials"], schedule(row["reverse"]), strict=True):
            check_trial(trial, route, ref)
            result[key][route].append(trial)
    if remaining:
        raise ValueError("missing rotations")
    return result


def comparison(candidate, baseline):
    savings = [
        100 * (1 - a["ns"] / b["ns"]) for a, b in zip(candidate, baseline, strict=True)
    ]
    return f"{median(savings):+.2f}% ({sum(x > 0 for x in savings)}/{len(savings)})"


def label(key):
    n, weighted = key
    return NAMES[n] + (" weighted" if weighted else " ordinary")


def sessions(results):
    for key, trial in results.items():
        columns = [
            f"{median(t['ns'] for t in trial[name]) / 1e6:.1f}" for name in ROUTES
        ]
        current = trial["sustained"]
        columns.extend(comparison(current, trial[name]) for name in ("gpu", "balanced"))
        print("|", label(key), "|", " | ".join(columns), "|")


def stages(results):
    for key, trials in results.items():
        for name in ROUTES:
            seq = [t["calls"] for t in trials[name]]
            columns = []
            for section in (slice(0, 1), slice(1, 2), slice(2, 9), slice(9, 10)):
                durations = [median(c["ns"] for c in sample[section]) for sample in seq]
                columns.append(f"{median(durations) / 1e6:.1f}")
            active = sum(c["host"] > 0 for sample in seq for c in sample)
            host = sum(c["host"] for sample in seq for c in sample)
            columns.extend((f"{active}/{sum(map(len, seq))}", str(host)))
            print("|", label(key), "|", name, "|", " | ".join(columns), "|")


def elapsed(trial, count):
    # Only the final measurement includes close and the bookkeeping
    # between calls. Intermediate sums estimate progress in this session.
    if count == len(trial["calls"]):
        return trial["ns"]
    return (
        trial["open_ns"]
        + trial["seed_ns"]
        + sum(c["ns"] for c in trial["calls"][:count])
    )


def cumulative(results):
    for key, trial in results.items():
        columns = []
        for count in range(1, 11):
            gains = [
                (elapsed(gpu, count) - elapsed(candidate, count)) / 1e6
                for gpu, candidate in zip(trial["gpu"], trial["sustained"], strict=True)
            ]
            columns.append(f"{median(gains):+.1f}")
        print("|", label(key), "|", " | ".join(columns), "|")


def report():
    results = verify(rows("sustain"), rows("sustain_controls"))
    sessions(results)
    stages(results)
    cumulative(results)


if __name__ == "__main__":
    report()
