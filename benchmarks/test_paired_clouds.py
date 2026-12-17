"""Regression checks for the two-build seeded comparison."""

import json
from pathlib import Path

import pytest
import trux as trx
from paired_clouds import measure, requests, summarize


def test_rejects_a_change_in_oriented_output():
    class Reversed:
        @staticmethod
        def triangulate(*args, **kwargs):
            result = trx.triangulate(*args, **kwargs)
            return result._replace(simplices=result.simplices[::-1])

    row = next(row for row in requests() if row["profile"] == "minimal")
    with pytest.raises(ValueError, match="ordered output"):
        measure(row, {"prior": trx, "current": Reversed}, 2)


def test_seeded_records_require_complete_different_builds(capsys):
    evidence = (
        Path(__file__).resolve().parents[1] / "devguide/evidence/exterior_clouds.jsonl"
    )
    rows = list(map(json.loads, evidence.read_text().splitlines()))
    summarize(iter(rows))
    assert len(capsys.readouterr().out.splitlines()) == 2
    with pytest.raises(ValueError):
        summarize(iter(rows[:-1]))
    with pytest.raises(ValueError, match="mismatched suite"):
        summarize(reversed(rows))
    rows[-1]["native"]["current"] = rows[-1]["native"]["prior"]
    with pytest.raises(ValueError, match="same native binary"):
        summarize(iter(rows))
