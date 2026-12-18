"""Replay dynamic CPU assignments, retained geometry and timed CUDA work."""

import json
from itertools import product

from .block_report import workspace
from .chunk_report import CNA, QN, references
from .collect_report import savings
from .group_bench import (
    POLICIES,
    ROUND_PATTERNS,
    schedule,
    variable_groups,
    worker_limits,
)
from .hint_reference import reference
from .live_report import ms
from .resident import MODES
from .resident_report import rows
from .span_report import extra, programs
from .sustain_report import check_trial, label
from .trajectory import broadcast
from .transfer_report import BUILDS
from .worker_controls import TRANSFERS, inputs

CASES = (
    (QN, True, "mixed", 4, (False, True)),
    (CNA, True, "mixed", 9, (False, True)),
    (QN, True, "double", 4, (False,)),
    (QN, False, "mixed", 4, (True,)),
)
NAMES = ("GPU", "Fixed", "Previous", "Worker rounds")


def controls(records, native, known, *, adaptive=False):
    for row, key in zip(records, product((False, True), MODES), strict=True):
        programs(row, BUILDS, native, known)
        weighted, mode = key
        x, w = inputs(mode, weighted)
        _, digest, disputes = reference(x, broadcast(x, w))
        if (
            disputes
            or row["geometry"] != digest
            or (row["weighted"], row["mode"]) != key
        ):
            raise ValueError("wrong recovery input")
        n = x.shape[1]
        settings = product((1, 2, 3), TRANSFERS, (False, True))
        for trial, (workers, (depth, compact), cache) in zip(
            row["trials"], settings, strict=True
        ):
            size = n * 4 * (96 if compact else 192)
            status = [2 if mode == "single" else 0] * len(x)
            status[2] = status[12] = status[22] = 1
            cold = wide = workers
            if adaptive:
                cold, wide = trial["capacities"]
                if not (1 <= cold <= workers and 1 <= wide <= workers):
                    raise ValueError("invalid CPU capacity")
            if trial != dict(
                workers=workers,
                **({"capacities": [cold, wide]} if adaptive else {}),
                buffers=depth,
                compact=compact,
                cache=cache,
                device=workspace(n, mode, "b5", 4, 0, cache) + depth * size,
                pinned=depth * (size + 84),
                cold=status[:-cold],
                wide=status[: -(8 // wide * wide)],
            ):
                raise ValueError("invalid recovery, allocation or split")


def verify(records, refs, known, cases=CASES, *, policies=POLICIES, pattern="variable"):
    results = {}
    expected = [(case, reverse) for case in cases for reverse in case[-1]]
    for r, (case, reverse) in zip(records, expected, strict=True):
        n, weighted, mode, width, _ = case
        ref = refs[n, weighted]
        programs(r, BUILDS, ref["native"], known)
        if (
            any(
                r[key] != ref[key] for key in ("input", "n", "weighted", "input_digest")
            )
            or r["screen"]
            or r["mode"] != mode
            or r["reverse"] != reverse
        ):
            raise ValueError("different input, arithmetic or rotation")
        groups = variable_groups(n, width, pattern, reverse=reverse)
        batch = results.setdefault((n, weighted, mode), {name: [] for name in policies})
        for t, route in zip(
            r["trials"], schedule(policies, False, reverse), strict=True
        ):
            if t["route"] != route or not t["compact"] or t["width"] != width:
                raise ValueError("different route or transfer")
            if len(t["sm_mhz"]) != 2 or any(
                type(v) is not int or v <= 0 for v in t["sm_mhz"]
            ):
                raise ValueError("incorrect clock sample")
            check_trial(
                t,
                route,
                ref,
                groups=groups,
                width=width,
                mode=mode,
                compact=True,
                extra_bytes=width * extra(n, mode),
                budgets=worker_limits(pattern)
                if pattern in ("repeat", "budget", "pool", "share", *ROUND_PATTERNS)
                else None,
                shared=pattern == "share",
                round_timing=pattern in ROUND_PATTERNS,
            )
            batch[route].append(t)
    return results


def replay_rotations(data, checks, cases, policies, control_route):
    """Verify both directions using one set of binary identities."""
    refs = references(rows("chunk_inputs"))
    known = {}
    if any(c["route"] != control_route for c in checks):
        raise ValueError("wrong scheduler control")
    controls(
        checks,
        refs[QN, True]["native"],
        known,
        adaptive=control_route in ("adaptive", "overlap"),
    )
    results = {}
    if len(data) != 2 * len(cases):
        raise ValueError("missing or duplicated rotation")
    for i, (_, n, width, pattern) in enumerate(cases):
        pair = data[2 * i : 2 * i + 2]
        if any(r["pattern"] != pattern for r in pair):
            raise ValueError("different capacity schedule")
        checked = verify(
            pair,
            refs,
            known,
            [(n, True, "mixed", width, (False, True))],
            policies=policies,
            pattern=pattern,
        )
        results[label((n, True)), pattern] = checked[n, True, "mixed"]
    return results


def read_rotations(directory, cases, *, check_refs=True, control_file="controls.jsonl"):
    """Read scratch outputs and check independently regenerated inputs."""
    if check_refs:
        refs = references(rows("chunk_inputs"))
        for name, n in (("cna", CNA), ("qn", QN)):
            recorded = json.loads((directory / f"ref-{name}.jsonl").read_text())
            if recorded != refs[n, True]:
                raise ValueError("changed weighted reference")
    rotations = [
        json.loads((directory / f"{name}{suffix}.jsonl").read_text())
        for name, *_ in cases
        for suffix in ("", "-r")
    ]
    checks = (directory / control_file).read_text().splitlines()
    return rotations, list(map(json.loads, checks))


def report():
    refs = references(rows("chunk_inputs"))
    known = {}
    controls(rows("worker_controls"), refs[QN, True]["native"], known)
    results = verify(rows("worker"), refs, known)
    for (n, weighted, mode), batch in results.items():
        name = label((n, weighted))
        cols = [[t["ns"] for t in values] for values in batch.values()]
        a, b, c, d = cols
        print(
            f"| {name} | {mode} | {ms(a)} | {ms(b)} | {ms(c)} | {ms(d)} | {savings(d, a)} | {savings(d, b)} | {savings(d, c)} |"
        )
    for (n, weighted, mode), batch in results.items():
        name = label((n, weighted))
        for route, heading in zip(POLICIES, NAMES, strict=True):
            group = batch[route]
            calls = [[t["calls"][i] for t in group] for i in range(1, 5)]

            def cell(samples):
                counts = sorted(set(s["host"] for s in samples))
                assigned = "/".join(map(str, counts))
                return f"{ms([s['ns'] for s in samples])} ({assigned})"

            costs = " | ".join(cell(c) for c in calls)
            print(f"| {name} | {mode} | {heading} | {costs} |")
    for (n, weighted, mode), batch in results.items():
        name = label((n, weighted))
        # Exclude the initial probe and the two single-frame calls.
        costs = [
            [sum(c["ns"] for c in t["calls"][2:5]) for t in group]
            for group in batch.values()
        ]
        a, b, c, d = costs
        print(
            f"| {name} | {mode} | {ms(a)} | {ms(b)} | {ms(c)} | {ms(d)} | {savings(d, c)} |"
        )


if __name__ == "__main__":
    report()
