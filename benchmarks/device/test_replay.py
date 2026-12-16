"""CPU-only controls for the experimental power trace verifier."""

import json

import numpy as np
import pytest

from benchmarks.device import packets, verify


@pytest.mark.parametrize("weighted, count", [(False, 48), (True, 192)])
def test_lifted_sign_on_stress_cases(weighted, count):
    points = packets.adversarial(weighted).reshape(-1, 5, 4)
    assert 2 * len(points) == count
    signs = []
    for row in points:
        forward = verify.lifted_sign(row)
        reverse = verify.lifted_sign(row[[0, 2, 1, 3, 4]])
        assert reverse == {1: 2, 2: 1, 3: 3}[forward]
        signs.extend([forward, reverse])
    assert signs.count(3) == 12


def test_exact_repair_and_weight_sign(tmp_path):
    # Standard tetrahedron. The last point is co-spherical until its
    # weight changes by an amount smaller than the ULP of its squared norm.
    p = np.zeros((6, 4), dtype="<f8")
    p[1:4, :3] = np.eye(3)
    p[4:, :3] = 1
    p[5, 3] = 2.0**-100
    q = np.array([[0, 1, 2, 3, 4], [0, 1, 2, 3, 5]], dtype="<u4")
    data = (
        np.array([6, 2, 1], dtype="<u4").tobytes()
        + p.tobytes()
        + q.tobytes()
        + bytes([3, 1])
    )
    cpu = dict(
        name="stress-weighted",
        sites=6,
        queries=2,
        weighted=True,
        zeros=1,
        trace=verify.digest(data),
    )
    (tmp_path / "stress-weighted.trace").write_bytes(data)
    (tmp_path / "mock").write_bytes(b"test")
    sample = dict(backend="mock", queries=2, unresolved=2)
    for mode in ("full", "resident", "dispatch", "chunks"):
        sample[mode + "_ns"] = [1] * 12
    path = tmp_path / "first-mock-stress-weighted"
    path.with_suffix(".json").write_text(json.dumps(sample))
    path.with_suffix(".raw").write_bytes(bytes([0, 0]))
    args = tmp_path, cpu, ["mock"], [("first", 1)]
    (row,) = verify.verify(*args)
    assert row["repaired"] == verify.digest(bytes([3, 1]))
    path.with_suffix(".raw").write_bytes(bytes([0, 2]))
    with pytest.raises(ValueError, match="incorrect accepted sign"):
        list(verify.verify(*args))
    (tmp_path / "stress-weighted.trace").write_bytes(data[:-1])
    with pytest.raises(ValueError, match="trace digest mismatch"):
        list(verify.verify(*args))


@pytest.mark.parametrize("raw", [[0], [3, 0], [255, 0], [2, 0], [0, 1]])
def test_reject_corrupt_signs(raw):
    with pytest.raises(ValueError):
        verify.decisions(np.array(raw, dtype="u1"), np.array([1, 3], dtype="u1"))
