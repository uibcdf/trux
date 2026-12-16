"""Timing accounting for spatial insertion diagnostics."""

import json

import pytest
from jobs import measure, report

WORK = [[0, [3, 4], [1, 1]]]
SAMPLE = [[[4, 20, 2], [[1, 2, 9], [0, 1, 15]], [2, 3]]]


def test_tail_is_part_of_local_time_and_replay_is_serial():
    assert measure(2, WORK, SAMPLE) == (4, 20, 2, 3, 5, 0)


def test_tail_uses_last_completion_per_worker_and_skips_unassigned_workers():
    work = [[0, [4] * 4, [1] * 4]]
    levels = [
        [[7, 30, 3], [[0, 9, 20], [1, 0, 22], [0, 0, 8], [2, 1, 12]], [1, 0, 2, 3]]
    ]
    assert measure(4, work, levels) == (7, 30, 3, 3, 6, 1)


@pytest.mark.parametrize(
    "worker, start, stop", [(1, 3, 10), (2, 1, 9), (0, -1, 5), (0, 10, 9), (0, 1, 21)]
)
def test_invalid_worker_intervals(worker, start, stop):
    with pytest.raises(ValueError, match="worker trace"):
        measure(2, WORK, [[[4, 20, 2], [[1, 2, 9], [worker, start, stop]], [2, 3]]])


def test_priority_uses_completions_and_breaks_ties_by_region():
    second = [1, [6, 6], [3, 3]]
    measure(2, WORK + [second, *WORK], SAMPLE * 3)
    with pytest.raises(ValueError, match="dispatch"):
        measure(2, WORK + [second, second], SAMPLE * 3)


def test_compare_work_across_cpu_sets(tmp_path):
    row = dict(
        sites=12,
        threads=2,
        cpus=[10, 11],
        native=["a", "b"],
        input_angstrom="x",
        output="mesh",
        retry_digest="same",
        work=WORK,
        samples_ns=[SAMPLE],
    )
    path = tmp_path / "trace.jsonl"
    for change, reason in (
        (dict(cpus=[11, 10]), "duplicate"),
        (dict(retry_digest="other"), "unstable"),
        (dict(native=["a", "c"]), "pair"),
    ):
        path.write_text(
            json.dumps(row) + "\n" + json.dumps(row | dict(cpus=[16, 17]) | change)
        )
        with pytest.raises(ValueError, match=reason):
            report([path])
