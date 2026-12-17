"""Validate recorded hybrid schedules and compare service time per frame."""

from itertools import product
from statistics import median

from .hybrid_bench import schedule
from .resident import MODES
from .resident_report import rows


def verify(trials, controls):
    reference = rows("grid")
    native = trials[0]["native"]
    programs = controls[0]["programs"]
    if set(programs) != {"b4", "b16", "b32"} or len(set(programs.values())) != 3:
        raise ValueError("wrong device builds")
    for r, base in zip(trials, reference, strict=True):
        if (
            any(
                r[k] != base[k]
                for k in (
                    "input",
                    "n",
                    "length",
                    "batch",
                    "choice",
                    "weighted",
                    "geometry",
                    "input_digest",
                )
            )
            or r["native"] != native
            or r["version"] != "0.1.0"
            or r["reference_native"] != base["native"]
            or r["program"] != programs[r["choice"]]
        ):
            raise ValueError("mismatched hybrid baseline")
        n = r["length"] - 1
        for t, route in zip(r["trials"], schedule(), strict=True):
            if (
                t["route"] != route
                or t["geometry"] != r["geometry"]
                or min(t[k] for k in ("ns", "open_ns", "seed_ns", "close_ns")) <= 0
            ):
                raise ValueError("invalid trial")
            s = t["stats"]
            count = {"cpu4": n, "gpu": 0, "hybrid1": r["batch"] // 2}.get(
                route, r["batch"]
            )
            if (
                s["host"] != count
                or s["device"] != n - count
                or s["status"] != [0] * (n - count)
                or t["seed_status"] != ([] if route == "cpu4" else [0])
            ):
                raise ValueError("missing frame or unexpected device recovery")
            if route == "gpu":
                if s["workers"]:
                    raise ValueError("unexpected host worker")
            elif not 1 <= s["workers"] <= int(route[-1]):
                raise ValueError("invalid worker budget")
            if route.startswith("hybrid") and not (
                0
                < s["overlap_worker_ns"]
                <= s["workers"] * min(s["device_ns"], s["host_span_ns"])
                and max(s["device_ns"], s["host_span_ns"]) <= t["ns"]
            ):
                raise ValueError("missing host overlap")
    expected = set(product((False, True), MODES))
    for r in controls:
        expected.remove((r["weighted"], r["mode"]))
        if r["native"] != native or r["programs"] != programs:
            raise ValueError("control from another build")
        matrix = set(product(programs, (1, 2, 3), range(3), (False, True)))
        for t in r["trials"]:
            matrix.remove((t["name"], t["workers"], t["buffers"], t["cache"]))
            flags = t["status"]
            if len(flags) != 7 or not flags[2] & 1 or any(v & 8 for v in flags):
                raise ValueError("invalid recovery")
        if matrix:
            raise ValueError("incomplete control")
    if expected:
        raise ValueError("incomplete precision matrix")


def report():
    measured = rows("hybrid")
    verify(measured, rows("hybrid_controls"))
    for r in measured:
        values = []
        for name in ("cpu4", "gpu", "hybrid1", "hybrid2", "hybrid3"):
            trials = [t for t in r["trials"] if t["route"] == name]
            warm = median(t["ns"] for t in trials) / 1e6 / (r["length"] - 1)
            total = (
                median(
                    sum(t[k] for k in ("open_ns", "seed_ns", "ns", "close_ns"))
                    for t in trials
                )
                / 1e6
                / r["length"]
            )
            values.append(f"{warm:.3f} ({total:.3f})")
        label = "weighted" if r["weighted"] else "ordinary"
        print(" | ".join([f"| {r['n']}", label, str(r["batch"]), *values]) + " |")


if __name__ == "__main__":
    report()
