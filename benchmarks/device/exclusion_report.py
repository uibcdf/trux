"""Validate complete exclusion runs and report median complete batch times."""

from statistics import median

from .exclusion import ORDERS, RUNS
from .resident import MODES
from .resident_report import rows, summary


def key(row):
    return tuple(row[k] for k in ("input", "weighted", "batch", "n", "bits"))


def check(series, reference):
    expected = {key(r): r for r in reference}
    if len(expected) != 32 or len(series) != 32:
        raise ValueError("incomplete configuration matrix")
    programs = series[0]["programs"]
    if set(programs) != {*RUNS, "audit"} or len(set(programs.values())) != 4:
        raise ValueError("missing build")
    for row in series:
        old = expected.pop(key(row), None)
        if (
            old is None
            or old["geometry"] != row["geometry"]
            or old["native"] != row["native"]
            or row["programs"] != programs
        ):
            raise ValueError("unexpected configuration, build or geometry")
        modes = MODES if row["bits"] == 32 else MODES[1:]
        if set(row["results"]) != set(modes):
            raise ValueError("incomplete precision matrix")
        for mode, record in row["results"].items():
            before, after = record["before"], record["after"]
            raw = old["gpu"][mode + "-16"]
            if before != dict(
                device=raw["status"].get("0", 0),
                cells=raw["gpu_cells"],
                retries=raw["retries"],
            ):
                raise ValueError("baseline mismatch")
            if mode != "single" and (
                after["device"] != row["batch"] or after["cells"] != old["cells"]
            ):
                raise ValueError("unexpected reconstruction")
            if (
                not 0 <= after["retries"] <= before["retries"]
                or min(record["kept"], record["skipped"]) < 0
            ):
                raise ValueError("inconsistent counters")
            times = record["total_ns"]
            count = 0 if mode == "single" else len(ORDERS)
            if set(times) != set(RUNS) or any(
                len(t) != count or any(x <= 0 for x in t) for t in times.values()
            ):
                raise ValueError("missing timings")
        if (
            len(
                {
                    r["kept"] + r["skipped"]
                    for m, r in row["results"].items()
                    if m != "single"
                }
            )
            != 1
        ):
            raise ValueError("different cell counts")


def table():
    series = rows("exclusion")
    check(series, rows("gpu"))
    host = {
        (name, geometry, shape): best
        for name, geometry, shape, _, best, *rest in summary()
    }
    repeat = {}
    for ref, test in zip(rows("cpu"), rows("exclusion_cpu"), strict=True):
        if any(ref[k] != test[k] for k in ref if k != "cpu_ns"):
            raise ValueError("different host source, fixture or reference")
        if set(ref["cpu_ns"]) != set(test["cpu_ns"]) or any(
            len(t) != 6 for t in test["cpu_ns"].values()
        ):
            raise ValueError("incomplete CPU worker series")
        repeat[key(test)] = min(median(t) for t in test["cpu_ns"].values())
    for row in series:
        if row["bits"] != 64:
            continue
        name = "5CNA" if row["input"].startswith("5cna") else "QN"
        shape = f"{row['batch']} × {row['n']}"
        label = (name, "Weighted" if row["weighted"] else "Plain", shape)
        mixed = row["results"]["mixed"]
        double = row["results"]["double"]
        ns = [
            min(host[label], repeat[key(row)]),
            median(double["total_ns"]["compact"]),
            *[median(mixed["total_ns"][v]) for v in RUNS],
        ]
        skip = 100 * mixed["skipped"] / (mixed["kept"] + mixed["skipped"])
        yield [*label, *[f"{t / 1e6:.2f}" for t in ns], f"{skip:.1f}%"]


if __name__ == "__main__":
    for row in table():
        print("|", " | ".join(row), "|")
