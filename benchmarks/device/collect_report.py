"""Replay hybrid splits, single-frame latency and complete acquisition sessions."""

from itertools import product
from statistics import median

from .balance_bench import WIDTH
from .chunk_report import references
from .collect_bench import ROUTES, groups, schedule
from .resident_report import rows
from .span_report import extra, programs
from .sustain_report import check_controls, check_trial, label


def check_updates(data, known, native):
    for row, ref in zip(data, rows("span_sessions"), strict=True):
        programs(row, ("s256", "collect"), native, known)
        base = ref["results"]["s256"][-1]
        probe = row["probe"]
        worker = probe["workers"]
        device = probe["device_ns"]
        cpu = probe["host_span_ns"]
        if (
            any(row[k] != ref[k] for k in ("mode", "weighted", "geometry", "n"))
            or row["size"] != base["size"]
            or row["status"] != base["status"]
            or probe["host"] != 2
            or probe["device"] != 13
            or probe["status"] != (base["status"] * 3)[:13]
            or not 1 <= worker <= 2
            or not 0 < probe["overlap_worker_ns"] <= worker * min(device, cpu)
        ):
            raise ValueError("incorrect live or interleaved chunk control")


def verify(data, controls, updates):
    refs = references(rows("chunk_inputs"))
    native = next(iter(refs.values()))["native"]
    known = check_controls(controls, native, builds=("s256", "collect")).copy()
    check_updates(updates, known, native)
    remaining = set(product(refs, (False, True)))
    results = {key: {name: [] for name in ROUTES} for key in refs}
    for row in data:
        key = row["n"], row["weighted"]
        pair = key, row["reverse"]
        if pair not in remaining:
            raise ValueError("unexpected or duplicated rotation")
        remaining.remove(pair)
        ref = refs[key]
        width = WIDTH[row["n"]]
        if (
            any(row[k] != ref[k] for k in ("input", "input_digest"))
            or row["width"] != width
            or row["mode"] != "mixed"
        ):
            raise ValueError("unmatched trial")
        programs(row, ("w128", "s256", "collect"), native, known)
        for trial, variant in zip(row["trials"], schedule(row["reverse"]), strict=True):
            if trial["variant"] != variant:
                raise ValueError("wrong variant or order")
            build, _, route = ROUTES[variant]
            delta = 0 if build == "w128" else width * extra(row["n"], "mixed")
            check_trial(trial, route, ref, groups=groups(width), extra_bytes=delta)
            results[key][variant].append(trial)
    if remaining:
        raise ValueError("missing rotations")
    return results


def duration(t, category):
    if category == "session":
        return t["ns"]
    calls = t["calls"]
    if category == "live":
        return median(c["ns"] for c in calls if c["host"] + c["device"] == 1)
    if category == "short":
        selected = calls[6:9]
    elif category == "long":
        selected = calls[9:13]
    else:
        raise ValueError("unknown timing interval")
    return sum(c["ns"] for c in selected) / sum(
        c["host"] + c["device"] for c in selected
    )


def savings(new, old):
    values = [100 * (1 - y / x) for y, x in zip(new, old, strict=True)]
    return f"{median(values):+.2f}% ({sum(v > 0 for v in values)}/{len(values)})"


def timing_table(results, category):
    for key, routes in results.items():
        series = {
            route: [duration(t, category) for t in trials]
            for route, trials in routes.items()
        }
        columns = [f"{median(series[name]) / 1e6:.2f}" for name in ROUTES]
        columns.extend(
            savings(series["fused"], series[base])
            for base in ("previous", "wide", "gpu")
        )
        print("|", label(key), "|", " | ".join(columns), "|")


def host_table(results):
    for key, routes in results.items():
        columns = []
        for name in ("previous", "wide", "fused"):
            counts = [c["host"] for t in routes[name] for c in t["calls"][9:13]]
            columns += [str(sum(counts)), f"{sum(x > 0 for x in counts)}/{len(counts)}"]
        print("|", label(key), "|", " | ".join(columns), "|")


def report():
    results = verify(rows("collect"), rows("collect_controls"), rows("collect_updates"))
    for category in ("session", "live", "short", "long"):
        timing_table(results, category)
    host_table(results)


if __name__ == "__main__":
    report()
