"""Validate deferred insertion counters without loading a native build."""

import json

import pytest
from retries import report, totals

COUNTS = [1, 2, 3, 7, 8, 9, 10, 2, 1, 3, 4, 2]
RECORD = dict(
    sites=1932,
    threads=2,
    cpus=[10, 11],
    profile="regular",
    native=["a", "b"],
    input_angstrom="x",
    output="out",
    canonical="canon",
    levels=[[1, 964, COUNTS]],
)


def test_round_accounting():
    assert totals(RECORD) == COUNTS
    for step, scheduled, counters in [
        (2, 964, COUNTS),
        (1, 963, COUNTS),
        (1, 964, COUNTS[:-1]),
        (1, 964, [-1, *COUNTS[1:]]),
        (1, 964, [*COUNTS[:8], 5, *COUNTS[9:]]),
        (1, 964, [*COUNTS[:-1], 4]),
    ]:
        with pytest.raises(ValueError):
            totals(dict(RECORD, levels=[[step, scheduled, counters]]))


def test_compare_counter_runs(tmp_path, capsys):
    left, right = tmp_path / "a", tmp_path / "b"
    other = dict(RECORD, cpus=[16, 17])
    left.write_text(json.dumps(RECORD))
    right.write_text(json.dumps(other))
    report([left, right])
    assert capsys.readouterr().out.splitlines()[-1].split() == [
        "all",
        "regular",
        "2",
        *map(str, COUNTS),
    ]
    for change in [
        dict(cpus=[1]),
        dict(threads=1),
        dict(native=["a", "c"]),
        dict(output="changed"),
        dict(levels=[]),
    ]:
        right.write_text(json.dumps(other | change))
        with pytest.raises(ValueError):
            report([left, right])
    for profile in ("regular", "minimal"):
        right.write_text(
            json.dumps(other) + "\n" + json.dumps(other | dict(profile=profile))
        )
        for pair in ([left, right], [right, left]):
            with pytest.raises(ValueError):
                report(pair)
