"""Match the frontier certificate to the direct cooperative CUDA reference."""

from .elect_report import match_repeat, summary
from .resident_report import rows
from .ridge_controls import BUILDS
from .slab_report import key
from .whole_report import MATCH


def check(data, repeat, sessions):
    old, new = BUILDS
    previous = rows("elect")
    if len(previous) != 8 or not data:
        raise ValueError("missing reference")
    programs = data[0]["programs"]
    if (
        set(programs) != {*BUILDS, *("audit_" + k for k in BUILDS)}
        or len(set(programs.values())) != 4
        or any(len(h) != 64 for h in programs.values())
    ):
        raise ValueError("wrong builds")
    for r, ref in zip(data, previous, strict=True):
        if (
            key(r) != key(ref)
            or any(r[k] != ref[k] for k in (*MATCH, "native"))
            or r["programs"] != programs
            or set(r["results"]) != set(ref["results"])
        ):
            raise ValueError("reference changed")
        for mode, builds in r["results"].items():
            if tuple(builds) != BUILDS:
                raise ValueError("missing variant or wrong order")
            baseline = ref["results"][mode][old]
            for name, trial in builds.items():
                ns = trial["ns"]
                if len(ns) != (10 if r["bits"] == 64 else 0) or any(t <= 0 for t in ns):
                    raise ValueError("wrong timing count")
                if any(
                    trial[k] != baseline[k]
                    for k in ("finite", "status", "cut", "searches")
                ):
                    raise ValueError("changed geometry, recovery or inspected cavities")
                # The candidate counts each actual direct audit visit.
                # Only the reference counts ball exclusions in this field.
                expected = baseline["schedule"].copy()
                if name == new and mode != "single":
                    if not expected["pairs"]:
                        raise ValueError("missing cross checks")
                    expected["excluded"] = expected["pairs"]
                if trial["schedule"] != expected:
                    raise ValueError("changed schedule or incomplete cross checks")
                if name == new and mode == "mixed":
                    if not 0 <= trial["retries"] <= baseline["retries"]:
                        raise ValueError("invalid mixed retries")
                elif trial["retries"] != baseline["retries"]:
                    raise ValueError("unexpected retries")
    match_repeat(data, repeat, BUILDS)
    controls = rows("elect_sessions")
    if len(controls) != 6:
        raise ValueError("missing session reference")
    for r, ref in zip(sessions, controls, strict=True):
        if (
            r["programs"] != {k: programs[k] for k in BUILDS}
            or any(
                r[k] != ref[k] for k in ("native", "mode", "weighted", "n", "geometry")
            )
            or set(r["results"]) != set(BUILDS)
            or any(r["results"][k] != ref["results"][old] for k in BUILDS)
        ):
            raise ValueError("changed session outcome or allocation")


if __name__ == "__main__":
    data, repeat = rows("ridge"), rows("ridge_repeat")
    check(data, repeat, rows("ridge_sessions"))
    summary(data, repeat, BUILDS)
