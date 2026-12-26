"""Compare CUDA round synchronization and hybrid assignments offline."""

from itertools import product

from .balance_bench import WIDTH
from .chunk_report import CNA, NAMES, QN, references
from .collect_bench import comparison, groups, schedule
from .collect_report import savings
from .fetch_report import checks, controls, matched
from .hint_reference import reference
from .live_report import ms, rotation, series, tail
from .resident import signature
from .resident_report import rows
from .round_controls import LANES, OFFSETS, data
from .span_report import extra, programs
from .sustain_report import check_controls, check_trial, label

BUILDS = ("fetch", "round")
SCREEN = ("fetch", "short", "cell", "vote")


def screens(records, refs):
    known = {}
    layouts = [(QN, SCREEN[:2], i) for i in range(4)]
    layouts += [(n, SCREEN, i) for n in (QN, CNA) for i in range(2)]
    times = {}
    for r, (n, builds, i) in zip(records, layouts, strict=True):
        if r["mode"] != "mixed" or r["reverse"] != bool(i % 2):
            raise ValueError("wrong pilot order")
        trials = rotation(r, refs[n, True], builds, known)
        batch = times.setdefault((n, builds), {k: [] for k in builds})
        expected = trials["fetch"][0]["counters"]
        for name, group in trials.items():
            if any(t["counters"] != expected for t in group):
                raise ValueError("different pilot counts")
            batch[name].extend(series(group))
    for (n, builds), columns in times.items():
        for name in builds[1:]:
            a, b = columns["fetch"], columns[name]
            print(
                f"| {NAMES[n]} | {len(builds)} | {name} | {ms(a)} | {ms(b)} | {savings(b, a)} |"
            )


def failures(aborts, one, native, known):
    points, weights = data()
    for record in (aborts, one):
        programs(record, ("smoke",), native, known)
        if record["offsets"] != list(OFFSETS):
            raise ValueError("incomplete offsets")
    for r, key in zip(
        aborts["cases"], product((False, True), ("double", "mixed")), strict=True
    ):
        weighted, mode = key
        ref, digest, disputes = reference(points, weights if weighted else None)
        if disputes or digest != r["geometry"] or (r["weighted"], r["mode"]) != key:
            raise ValueError("different failure input")
        for mesh, (status, finite, retries) in zip(ref, r["status"], strict=True):
            if (
                status
                or finite != len(mesh[0])
                or retries < 0
                or (mode == "double" and retries)
            ):
                raise ValueError("failed clean input")
        expected = []
        for frames, victim in LANES:
            other = 1 - victim
            live = (
                []
                if frames == 1
                else [
                    other,
                    len(ref[other][0]),
                    signature(points[[other]], [ref[other]]),
                ]
            )
            expected.extend([live] * len(OFFSETS))
        if r["survivors"] != expected:
            raise ValueError("changed surviving frame")
    (small,) = one["cases"]
    ref, digest, disputes = reference(points[:1, :291], weights[:1, :291])
    ((status, count, retries),) = small["status"]
    if (
        disputes
        or digest != small["geometry"]
        or status
        or count != len(ref[0][0])
        or retries < 0
    ):
        raise ValueError("single row mismatch")


def interleaved(records, refs, known):
    routes = comparison(BUILDS)
    results = {key: {k: [] for k in routes} for key in refs}
    remaining = set(product(refs, (False, True)))
    for row in records:
        key = row["n"], row["weighted"]
        sample = key, row["reverse"]
        if sample not in remaining:
            raise ValueError("unexpected session")
        remaining.remove(sample)
        ref = refs[key]
        programs(row, (*BUILDS, "collect"), ref["native"], known)
        width = WIDTH[row["n"]]
        if (
            any(row[k] != ref[k] for k in ("input", "input_digest"))
            or row["mode"] != "mixed"
            or row["width"] != width
        ):
            raise ValueError("wrong workload")
        path = groups(width, compact=True)
        for trial, variant in zip(
            row["trials"], schedule(row["reverse"], routes), strict=True
        ):
            if trial["variant"] != variant:
                raise ValueError("changed route")
            route = routes[variant][2]
            check_trial(
                trial,
                route,
                ref,
                groups=path,
                extra_bytes=width * extra(row["n"], "mixed"),
            )
            results[key][variant].append(trial)
    if remaining:
        raise ValueError("missing session")
    return results


def session_table(results):
    for key, trials in results.items():
        for route, kind in (("gpu", "GPU"), ("sustained", "Hybrid")):
            ref, new = [trials[route + "_" + build] for build in BUILDS]
            x, y = ([t["ns"] for t in group] for group in (ref, new))

            def split(group):
                calls = [t["calls"][3:5] for t in group]
                cost = [
                    sum(c["ns"] for c in chunk)
                    / sum(c["host"] + c["device"] for c in chunk)
                    for chunk in calls
                ]
                return cost, sum(c["host"] for chunk in calls for c in chunk)

            a, h = split(ref)
            b, k = split(new)
            print(
                f"| {label(key)} | {kind} | {ms(x)} | {ms(y)} | {savings(y, x)} | {ms(a)} | {ms(b)} | {savings(b, a)} | {h} / {k} |"
            )


def report():
    refs = references(rows("chunk_inputs"))
    native = refs[QN, True]["native"]
    screens(rows("round_screen"), refs)
    known = {}
    checks(rows("round_checks"), known, builds=BUILDS, repeats=1)
    (control,) = rows("round_controls")
    (smoke,) = rows("round_smoke")
    controls(control, rows("round_sessions"), smoke, known, builds=BUILDS)
    (aborts,) = rows("round_aborts")
    (one,) = rows("round_one")
    failures(aborts, one, native, known)
    hybrid = rows("round_hybrid")
    check_controls(hybrid, native, builds=("round", "collect"))
    programs(hybrid[0], ("round", "collect"), native, known)
    timings = matched(rows("round_calls"), refs, known, builds=BUILDS)
    for (n, w, mode), result in timings.items():
        x, y = [result[k] for k in BUILDS]
        a, b = series(x), series(y)
        c, d = ([t["total_ns"] for t in group] for group in (x, y))
        print(
            f"| {label((n, w))} | {mode} | {ms(a)} | {ms(b)} | {savings(b, a)} | {tail(x)} | {tail(y)}"
            f" | {ms(c)} | {ms(d)} | {savings(d, c)} |"
        )
    session_table(interleaved(rows("round_interleaved"), refs, known))


if __name__ == "__main__":
    report()
