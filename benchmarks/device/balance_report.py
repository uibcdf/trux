"""Replay adaptive choices and compare complete, matched service times."""

from itertools import product
from statistics import median

from .balance import Balance
from .balance_bench import ROUTES, WIDTH, fingerprint, lengths
from .block_report import workspace
from .chunk_report import NAMES, references
from .resident import MODES
from .resident_report import rows
from .whole import orders


def check_calls(trial, ref, width, extended):
    route = trial["route"]
    model = Balance(width, 3)
    ids = ref["frames"]
    if extended:
        ids = ids + ids[-2::-1]
    for call, size in zip(trial["calls"], lengths(width, extended), strict=True):
        count = dict(cpu4=size, gpu=0, fixed=width, balanced=model.choose(size))[route]
        if (
            call["host"] != count
            or call["device"] != size - count
            or call["status"] != [0] * (size - count)
            or call["ns"] <= 0
            or call["geometry"] != fingerprint(ids[1 : size + 1])
        ):
            raise ValueError("invalid split, timing or geometry")
        workers = call["workers"]
        budget = 4 if route == "cpu4" else 3
        if not int(count > 0) <= workers <= min(count, budget):
            raise ValueError("unexpected worker count")
        if route in ("balanced", "fixed"):
            device = call["device_ns"]
            span, overlap = call["host_span_ns"], call["overlap_worker_ns"]
            if (
                not 0 < device <= call["ns"]
                or not 0 <= span <= call["ns"]
                or not 0 <= overlap <= workers * min(device, span)
                or (count and not overlap)
                or (not count and span)
            ):
                raise ValueError("invalid service overlap")
            if route == "balanced":
                model.observe(call)


def verify(data, controls, extended=False):
    if not controls:
        raise ValueError("missing controls")
    refs = references(rows("chunk_inputs"))
    keys = ("input", "weighted", "n", "native", "input_digest")
    programs = controls[0]["programs"]
    if set(programs) != {"b5"} or len(bytes.fromhex(programs["b5"])) != 32:
        raise ValueError("missing CUDA build")
    for row in data:
        n = row["n"]
        b = WIDTH[n]
        ref = refs.pop((n, row["weighted"]), None)
        if (
            not ref
            or any(row[k] != ref[k] for k in keys)
            or row["mode"] != "mixed"
            or row["width"] != b
            or row["programs"] != programs
        ):
            raise ValueError("unmatched trial")
        order = (route for group in orders(ROUTES) for route in group)
        for t, route in zip(row["trials"], order, strict=True):
            cpu = route == "cpu4"
            if (
                t["route"] != route
                or t["seed_status"] != ([] if cpu else [0])
                or min(t[k] for k in ("open_ns", "seed_ns", "close_ns")) <= 0
                or t["device"]
                != (0 if cpu else workspace(n, "mixed", "b5", b, 2, True))
                or t["pinned"] != (0 if cpu else 2 * (192 * n * b + 20 * b + 4))
            ):
                raise ValueError("invalid rotation, setup or allocation")
            check_calls(t, ref, b, extended)
    if refs:
        raise ValueError("missing trajectory")
    geometry = {
        (r["weighted"], r["mode"]): r["geometry"] for r in rows("hybrid_controls")
    }
    for row, key in zip(controls, product((False, True), MODES), strict=True):
        if (
            (row["weighted"], row["mode"]) != key
            or row["native"] != data[0]["native"]
            or row["programs"] != programs
            or row["geometry"] != geometry[key]
        ):
            raise ValueError("mismatched control")
        matrix = product((1, 2, 3), range(3), (False, True))
        for trial, expected in zip(row["trials"], matrix, strict=True):
            flags = trial["status"]
            expected_flags = [2 if row["mode"] == "single" else 0] * (10 - expected[0])
            expected_flags[2] = 1
            if (
                trial["workers"],
                trial["buffers"],
                trial["cache"],
            ) != expected or flags != expected_flags:
                raise ValueError("invalid precision control")


def totals(trial):
    work = sum(c["ns"] for c in trial["calls"])
    return work, work + sum(trial[k] for k in ("open_ns", "seed_ns", "close_ns"))


def session_table(data):
    for row in data:
        trials = row["trials"]
        label = NAMES[row["n"]] + (" weighted" if row["weighted"] else " ordinary")
        columns = []
        for route in ("cpu4", "gpu", "fixed", "balanced"):
            work, full = zip(*(totals(t) for t in trials if t["route"] == route))
            columns.append(f"{median(work) / 1e6:.1f} ({median(full) / 1e6:.1f})")
        counts = [
            c["host"] for t in trials if t["route"] == "balanced" for c in t["calls"]
        ]
        columns.append(f"{sum(v > 0 for v in counts)}/{len(counts)}")
        columns.append(str(sum(counts)))
        print("|", label, "|", " | ".join(columns), "|")


def last_table(data):
    for row in data:
        by_route = {
            route: [t["calls"][-1] for t in row["trials"] if t["route"] == route]
            for route in ROUTES
        }
        label = NAMES[row["n"]] + (" weighted" if row["weighted"] else " ordinary")
        columns = []
        for route in ("cpu4", "gpu", "fixed", "balanced"):
            times = [c["ns"] for c in by_route[route]]
            columns.append(f"{median(times) / 1e6:.1f}")
        pairs = [
            100 * (1 - a["ns"] / g["ns"])
            for a, g in zip(by_route["balanced"], by_route["gpu"], strict=True)
        ]
        columns.append(f"{median(pairs):+.1f}%")
        columns.append(f"{sum(x > 0 for x in pairs)}/{len(pairs)}")
        columns.append(", ".join(str(c["host"]) for c in by_route["balanced"]))
        print("|", label, "|", " | ".join(columns), "|")


def report():
    controls = rows("balance_controls")
    short = rows("balance")
    long = rows("balance_long")
    verify(short, controls)
    verify(long, controls, extended=True)
    session_table(short)
    session_table(long)
    last_table(long)


if __name__ == "__main__":
    report()
