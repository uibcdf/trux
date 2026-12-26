"""Replay full GPU and fixed hybrid sessions, allocations and precision controls."""

from itertools import product

import numpy as np

from .block_report import workspace
from .chunk_report import CNA, QN, references
from .collect_report import savings
from .grid_controls import data
from .group_bench import groups, layout, schedule
from .hint_reference import reference
from .live_report import ms
from .resident import MODES
from .resident_report import rows
from .span_report import extra, programs
from .sustain_report import check_trial, label
from .trajectory import broadcast

SWEEP = (3, 4, 5, 6, 7)
CASES = (
    (QN, True, "mixed", (3, 3)),
    (QN, True, "mixed", (3, 4)),
    (QN, False, "mixed", (3, 4)),
    (QN, True, "double", (3, 4)),
    (CNA, True, "mixed", (9, 9)),
)
BUILDS = ("round", "collect")


def controls(records, smoke, native, known):
    for row, key in zip(records, product((False, True), MODES), strict=True):
        weighted, mode = key
        programs(row, BUILDS, native, known)
        xyz, w = data(mode, weighted, False)
        x = np.concatenate((xyz, xyz[:2]))
        n = x.shape[1]
        _, digest, disputes = reference(x, broadcast(x, w))
        if (
            disputes
            or (row["weighted"], row["mode"]) != key
            or row["geometry"] != digest
        ):
            raise ValueError("changed control input")
        options = product((1, 2), (False, True), (-1, 0, 1, 2, 3))
        for t, (depth, cache, workers) in zip(row["records"], options, strict=True):
            flags = [2 if mode == "single" else 0] * 9
            flags[2] = 1
            device = workspace(n, mode, "b5", 4, 0, cache) + depth * 96 * n * 4
            if t != dict(
                depth=depth,
                cache=cache,
                workers=max(0, workers),
                fused=workers >= 0,
                status=flags,
                device=device,
                pinned=depth * (96 * n * 4 + 20 * 4 + 4),
            ):
                raise ValueError("incorrect slot size or recovery")
            if key == (True, "mixed") and (depth, cache, workers) == (2, True, 0):
                if smoke != {**row, "records": [t]}:
                    raise ValueError("changed sanitizer control")


def trials(record, case, refs, known, *, reverse=False, screen=False):
    n, weighted, mode, widths = case
    ref = refs[n, weighted]
    programs(record, BUILDS, ref["native"], known)
    if (
        any(record[k] != ref[k] for k in ("input", "input_digest", "n", "weighted"))
        or record["mode"] != mode
        or record["screen"] != screen
        or record["reverse"] != reverse
    ):
        raise ValueError("different input, arithmetic or run order")
    path = groups(n, screen)
    configs = layout(widths, screen)
    batch = {config: [] for config in configs}
    for t, setting in zip(
        record["trials"], schedule(configs, screen, reverse), strict=True
    ):
        route, compact, width = setting
        if (t["route"], t["compact"], t["width"]) != setting:
            raise ValueError("unexpected transfer or rotation")
        if len(t["sm_mhz"]) != 2 or any(
            type(x) is not int or x <= 0 for x in t["sm_mhz"]
        ):
            raise ValueError("missing clock readings")
        check_trial(
            t,
            route,
            ref,
            groups=path,
            width=width,
            mode=mode,
            compact=compact,
            extra_bytes=width * extra(n, mode),
        )
        batch[setting].append(t)
    return batch


def per_frame(t):
    return sum(c["ns"] for c in t["calls"]) / sum(
        c["device"] + c["host"] for c in t["calls"]
    )


def timings(records, refs, known, cases=CASES):
    for case, (forward, reverse) in zip(
        cases, zip(records[::2], records[1::2], strict=True), strict=True
    ):
        a = trials(forward, case, refs, known)
        b = trials(reverse, case, refs, known, reverse=True)
        n, weighted, mode, (old, new) = case
        for route, kind in (("gpu", "GPU"), ("fixed", "Hybrid")):
            x, y = [a[k] + b[k] for k in ((route, False, old), (route, True, new))]
            u, v = ([t["ns"] for t in ts] for ts in (x, y))
            c, d = ([per_frame(t) for t in ts] for ts in (x, y))
            print(
                f"| {label((n, weighted))} | {mode} | {kind} | {old} → {new} | {ms(c)} | {ms(d)} | {savings(d, c)} | {ms(u)} | {ms(v)} | {savings(v, u)} |"
            )
            yield n, weighted, mode, kind, x, y


def report():
    refs = references(rows("chunk_inputs"))
    known = {}
    (smoke,) = rows("transfer_smoke")
    controls(rows("transfer_controls"), smoke, refs[QN, True]["native"], known)
    (screen,) = rows("transfer_screen")
    sweep = trials(screen, (QN, True, "mixed", SWEEP), refs, known, screen=True)
    for (_, _, width), pair in sweep.items():
        first, second = pair
        print(
            f"| {width} | {ms([per_frame(first)])} | {ms([per_frame(second)])} | {first['device'] / 2**20:.2f} | {first['pinned'] / 2**20:.2f} |"
        )
    results = list(timings(rows("transfer"), refs, known))
    for n, weighted, mode, kind, x, y in results:
        a, b = ([t["open_ns"] for t in ts] for ts in (x, y))
        widths = f"{x[0]['width']} → {y[0]['width']}"

        def size(key):
            return f"{x[0][key] / 2**20:.2f} → {y[0][key] / 2**20:.2f}"

        print(
            f"| {label((n, weighted))} | {mode} | {kind} | {widths} | {ms(a)} | {ms(b)} | {savings(b, a)} | {size('device')} | {size('pinned')} |"
        )


if __name__ == "__main__":
    report()
