"""Replay calibration and compare subsequent batches in matched sessions."""

from .chunk_report import CNA, QN, references
from .collect_report import savings
from .group_bench import RATE_POLICIES
from .live_report import ms
from .resident_report import rows
from .sustain_report import label
from .worker_report import controls, verify

CASES = ((QN, 4, "long"), (CNA, 9, "long"), (CNA, 9, "variable"), (QN, 4, "variable"))
STAGES = ("Session", "First chunk", "Later chunks", "Final chunk")


def replay(records, checks):
    refs = references(rows("chunk_inputs"))
    known = {}
    if any(c["route"] != "rate" for c in checks):
        raise ValueError("wrong scheduler control")
    controls(checks, refs[QN, True]["native"], known)
    if len(records) != 2 * len(CASES):
        raise ValueError("missing or duplicated rotation")
    results = {}
    for i, (n, width, pattern) in enumerate(CASES):
        pair = records[2 * i : 2 * i + 2]
        if any(r["pattern"] != pattern for r in pair):
            raise ValueError("different chunk pattern")
        cases = [(n, True, "mixed", width, (False, True))]
        checked = verify(
            pair, refs, known, cases, policies=RATE_POLICIES, pattern=pattern
        )
        results[label((n, True)), pattern] = checked[n, True, "mixed"]
    return results


def chunks(trial):
    return [c for c in trial["calls"] if c["device"] + c["host"] > 1]


def intervals(trial):
    first, *later = chunks(trial)
    return trial["ns"], first["ns"], sum(c["ns"] for c in later), later[-1]["ns"]


def report():
    results = replay(rows("rate"), rows("rate_controls"))
    for (name, pattern), batch in results.items():
        times = [
            list(zip(*(intervals(t) for t in group), strict=True))
            for group in batch.values()
        ]
        for stage, (gpu, sustained, workers, rate) in zip(
            STAGES, zip(*times, strict=True), strict=True
        ):
            print(
                f"| {name} | {pattern} | {stage} | {ms(gpu)} | {ms(sustained)} | {ms(workers)} | {ms(rate)} | {savings(rate, gpu)} | {savings(rate, sustained)} | {savings(rate, workers)} |"
            )
    for (name, pattern), batch in results.items():
        for route in RATE_POLICIES[1:]:
            groups = zip(*(chunks(t) for t in batch[route]), strict=True)
            counts = [
                "/".join(map(str, sorted({c["host"] for c in group})))
                for group in groups
            ]
            print(f"| {name} | {pattern} | {route} | {', '.join(counts)} |")


if __name__ == "__main__":
    report()
