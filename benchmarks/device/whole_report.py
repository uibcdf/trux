"""Validate matched whole-mesh comparisons and print the recorded timings."""

from statistics import median

from .hint_report import SITES, check_disputes
from .local_report import check_counts
from .resident import MODES
from .resident_report import rows
from .slab_report import key
from .waves import check_schedule
from .whole_cpu import SCHEDULES

NAMES = ("base", "small")
PROGRAMS = {*NAMES, *("audit_" + name for name in NAMES)}
MATCH = ("n", "cells", "hidden", "geometry", "input_digest", "disputes")


def check(series, hosts):
    previous = {key(r): r for r in rows("waves") if r["n"] == SITES[r["input"]]}
    if len(previous) != 8 or not series:
        raise ValueError("missing complete requests")
    native, programs = series[0]["native"], series[0]["programs"]
    if set(programs) != PROGRAMS or len(set(programs.values())) != 4:
        raise ValueError("wrong builds")
    matches = {}
    for row in series:
        ref = previous.pop(key(row), None)
        if not ref or any(row[k] != ref[k] for k in MATCH):
            raise ValueError("missing or changed reference")
        if row["native"] != native or row["programs"] != programs:
            raise ValueError("changed build")
        check_disputes(row)
        modes = MODES if row["bits"] == 32 else MODES[1:]
        if set(row["results"]) != set(modes):
            raise ValueError("incomplete precision matrix")
        for mode, builds in row["results"].items():
            if set(builds) != set(NAMES):
                raise ValueError("missing variant")
            for name, data in builds.items():
                if len(data["ns"]) != (8 if row["bits"] == 64 else 0) or any(
                    v <= 0 for v in data["ns"]
                ):
                    raise ValueError("missing timing")
                if data["status"] != data["cut"] or data["status"] != (
                    2 if mode == "single" else 0
                ):
                    raise ValueError("unexpected recovery")
                if data["finite"] != (0 if data["status"] else row["cells"]):
                    raise ValueError("wrong cell count")
                if data["retries"] < 0 or (mode != "mixed" and data["retries"]):
                    raise ValueError("invalid retry count")
                if data["status"]:
                    continue
                counts = data["schedule"]
                check_schedule("b64", counts, row["n"])
                if counts != ref["results"][mode]["b64"]["schedule"]:
                    raise ValueError("changed admission or cross checks")
                check_counts(data["searches"], counts["proposals"] + 28)
                if (
                    not data["searches"]["searches"]
                    or data["searches"] != row["results"]["double"][name]["searches"]
                ):
                    raise ValueError("inconsistent cavity audit")
            if not builds["base"]["status"]:
                for field in ("active", "hidden", "conflicts", "searches"):
                    if (
                        builds["base"]["searches"][field]
                        != builds["small"]["searches"][field]
                    ):
                        raise ValueError("changed inspected cavities")
        if row["bits"] == 64:
            matches[row["input"], row["weighted"]] = (row, {})
    if previous:
        raise ValueError("missing whole mesh")
    for host in hosts:
        gpu, by_set = matches[host["input"], host["weighted"]]
        cores = tuple(host["cores"])
        if (
            host["native"] != native
            or len(set(cores)) != 4
            or cores in by_set
            or any(host[k] != gpu[k] for k in MATCH)
        ):
            raise ValueError("unmatched CPU run")
        times = host["ns"]
        if set(times) != {f"{mode}{k}" for mode, k in SCHEDULES} or any(
            len(t) != 6 or min(t) <= 0 for t in times.values()
        ):
            raise ValueError("incomplete CPU schedules")
        by_set[cores] = times
    if any(len(h) != 2 for _, h in matches.values()):
        raise ValueError("missing CPU repeat")
    return matches


def summary(matches):
    savings = []
    for (name, weighted), (gpu, hosts) in matches.items():
        times = [
            (median(t), schedule)
            for group in hosts.values()
            for schedule, t in group.items()
        ]
        cpu, winner = min(times)
        for mode in MODES[1:]:
            a, b = (gpu["results"][mode][k]["ns"] for k in NAMES)
            paired = [100 * (1 - y / x) for x, y in zip(a, b, strict=True)]
            savings.extend(paired)
            print(
                name,
                "weighted" if weighted else "plain",
                mode,
                winner,
                *(f"{v / 1e6:.2f}" for v in (cpu, median(a), median(b))),
                f"{median(paired):.2f}%",
                f"{sum(x > 0 for x in paired)}/{len(paired)}",
                f"{cpu / median(b):.2f}x",
            )
    print(
        "all",
        f"{median(savings):.2f}%",
        f"{sum(x > 0 for x in savings)}/{len(savings)}",
    )


if __name__ == "__main__":
    summary(check(rows("whole"), rows("whole_cpu")))
