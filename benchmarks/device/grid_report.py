"""Offline replay checks for cooperative rows and bounded transfers."""

from itertools import product
from statistics import median

from .grid import ROUTES, winner
from .resident import MODES
from .resident_report import rows

IDENTITY = (
    "input",
    "n",
    "batch",
    "length",
    "weighted",
    "input_digest",
    "native",
    "geometry",
)


def trial(r, t, route, depth, mode="mixed"):
    if (t["mode"], t["route"], t["buffers"]) != (mode, route, depth):
        raise ValueError("changed grid route")
    if t["geometry"] != r["geometry"] or t["status"] != [0] * r["length"]:
        raise ValueError("invalid device result")
    if min(t[k] for k in ("ns", "seed_ns", "open_ns", "close_ns")) <= 0:
        raise ValueError("missing stage")
    n, b = r["n"], r["batch"]
    header = 20 * b + 4
    extra = 0 if route == "one" else 4 * (b * int(route[1:]) * (12 * n + 1) + 1)
    payload = 192 * n * b
    device = 732 * n * b + header + 64 * n + extra + payload * depth
    if t["device"] != device or t["pinned"] != depth * (payload + header):
        raise ValueError("unexpected buffer size")


def check(series, host):
    previous = rows("trajectory")
    if len(series) != len(previous) or len(host) != len(series):
        raise ValueError("missing inputs")
    programs = series[0]["programs"]
    if set(programs) != {*ROUTES, "audit_b16"} or len(set(programs.values())) != len(
        programs
    ):
        raise ValueError("missing programs")
    for r, c, ref in zip(series, host, previous, strict=True):
        if any(r[k] != ref[k] or c[k] != ref[k] for k in IDENTITY):
            raise ValueError("trajectory mismatch")
        if r["programs"] != programs or c["control"] != host[0]["control"]:
            raise ValueError("changed binary")
        if set(c["ns"]) != {"1", "2", "4"} or any(
            len(a) != 3 or min(a) <= 0 for a in c["ns"].values()
        ):
            raise ValueError("worker matrix")
        for name, t in zip((*ROUTES, *reversed(ROUTES)), r["search"], strict=True):
            trial(r, t, name, 0)
        if winner(r["search"]) != r["choice"]:
            raise ValueError("invalid choice")
        schedule = [(k + j) % 3 for k in range(3) for j in range(3)]
        for depth, t in zip(schedule, r["transfers"], strict=True):
            trial(r, t, r["choice"], depth)
        trial(r, r["double"], r["choice"], 2, "double")
    return programs, series[0]["native"]


def check_controls(controls, smoke, programs, native):
    cases = set(product((True,) if smoke else (False, True), MODES))
    for r in controls:
        cases.remove((r["weighted"], r["mode"]))
        if r["native"] != native or r["programs"] != programs:
            raise ValueError("changed control binary")
        if set(r["checks"]) != ({"b16"} if smoke else set(programs)):
            raise ValueError("missing route")
        for tests in r["checks"].values():
            expected = (
                {(2, True, 45)}
                if smoke
                else set(product(range(3), (False, True), (7, 131)))
            )
            for t in tests:
                expected.remove((t["buffers"], t["cache"], t["step"]))
                flags = t["status"]
                if len(flags) != (5 if smoke else 10) or any(v & 8 for v in flags):
                    raise ValueError("invalid control")
                if not smoke and not flags[2] & 1:
                    raise ValueError("missing flat frame")
                if r["mode"] != "single" and any(
                    v for i, v in enumerate(flags) if smoke or i != 2
                ):
                    raise ValueError("damaged sibling")
            if expected:
                raise ValueError("incomplete queue controls")
        if not smoke:
            if not r["drained"] or len(r["partition"]["trials"]) != 2:
                raise ValueError("incomplete queue failure check")
            for t in r["partition"]["trials"]:
                if len(t["status"]) != 64 or any(v & 8 for v in t["status"]):
                    raise ValueError("incomplete partition")
                if r["mode"] != "single" and (
                    any(t["status"]) or t["counts"]["accepted"] != 21 * 64
                ):
                    raise ValueError("failed partition")
    if cases:
        raise ValueError("missing controls")


def line(r, fields):
    label = "weighted" if r["weighted"] else "ordinary"
    return " | ".join([f"| {r['n']}", label, str(r["batch"]), *fields]) + " |"


def report():
    device, host = rows("grid"), rows("grid_cpu")
    programs, native = check(device, host)
    for smoke, name in ((False, "grid_controls"), (True, "grid_smoke")):
        check_controls(rows(name), smoke, programs, native)
    timing = []
    for r, h in zip(device, host, strict=True):

        def ms(ns, count=r["length"] - 1):
            return f"{median(ns) / count / 1e6:.3f}"

        print(
            line(
                r,
                [
                    ms([t["ns"] for t in r["search"] if t["route"] == name])
                    for name in ROUTES
                ],
            )
        )
        controls = [ms(h["ns"][str(k)]) for k in (1, 2, 4)]
        transfers = r["transfers"]
        gpu = [ms([t["ns"] for t in transfers if t["buffers"] == k]) for k in range(3)]
        inclusive = ms(
            [
                t["open_ns"] + t["seed_ns"] + t["ns"] + t["close_ns"]
                for t in transfers
                if t["buffers"] == 2
            ],
            r["length"],
        )
        timing.append(line(r, [r["choice"], *controls, *gpu, inclusive]))
    for row in timing:
        print(row)


if __name__ == "__main__":
    report()
