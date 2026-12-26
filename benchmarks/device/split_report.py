"""Replay split CUDA dispatch and compare it with each parent build."""

import argparse
from pathlib import Path

from .chunk_report import QN, references
from .collect_report import savings
from .fetch_report import matched
from .finish_bench import SPLIT_BUILDS
from .finish_report import read, replay, samples, validate
from .live_report import ms, series, tail
from .resident_report import rows
from .span_report import programs
from .split_code import verify as verify_code
from .split_trace import verify as verify_trace
from .sustain_report import label

PAIR = ("round", "split")


def checked(directory=None):
    def records(name):
        return read(directory, name, "split")

    refs = references(rows("chunk_inputs"))
    if directory is not None and references(records("refs")) != refs:
        raise ValueError("different independent mesh references")
    native = refs[QN, True]["native"]
    known = validate(directory, native, study="split", builds=PAIR)
    timings = replay(records(""), refs, known, split=True)
    calls = matched(records("calls"), refs, known, builds=PAIR)
    (code,) = records("code")
    if code["programs"] != {name: known[name] for name in SPLIT_BUILDS}:
        raise ValueError("code from another build")
    verify_code(code)
    (trace,) = records("trace")
    programs(trace, ("split", "trace"), native, known)
    verify_trace(trace["trials"], code["kernels"]["split"])
    return timings, calls


def report(directory=None):
    timings, calls = checked(directory)
    for metric in (0, 1):
        for (weighted, mode, n), data in timings.items():
            for route, name in (("gpu", "GPU"), ("fixed", "Hybrid")):
                groups = [data[route, b] for b in SPLIT_BUILDS]
                values = [samples(group) for group in groups]
                base, deferred, split = (v[metric] for v in values)
                details = ""
                if metric == 0:
                    same = sum(
                        len({t["sm_mhz"][0] for t in triple}) == 1
                        for triple in zip(*groups, strict=True)
                    )
                    live = savings(values[2][2], values[0][2])
                    details = f" {live} | {same}/{len(split)} |"
                print(
                    f"| {label((n, weighted))} | {mode} | {name} | "
                    f"{ms(base)} | {ms(deferred)} | {ms(split)} | "
                    f"{savings(split, base)} | {savings(split, deferred)} |{details}"
                )
    for (n, weighted, mode), trials in calls.items():
        x, y = (trials[k] for k in PAIR)
        a, b = series(x), series(y)
        print(
            f"| {label((n, weighted))} | {mode} | {ms(a)} | {ms(b)} | "
            f"{savings(b, a)} | {tail(x)} | {tail(y)} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="read a fresh run in scratch")
    report(parser.parse_args().directory)
