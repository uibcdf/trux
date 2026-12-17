"""Independent CPU work during device construction uses the strict public outputs."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pytest
import trux as trx


@pytest.mark.parametrize("weighted", [False, True])
def test_concurrent_host_frames(weighted):
    rng = np.random.default_rng(223961)
    x = rng.normal(size=(6, 87, 3))
    w = rng.uniform(-1, 1, 87) if weighted else None
    expected = [
        trx.triangulate(p, weights=w, outputs=("simplices", "hidden")) for p in x
    ]
    with ThreadPoolExecutor(2) as pool:
        outputs = list(pool.map(trx._native._host_frame, x, [w] * len(x)))
    x.fill(np.nan)
    if w is not None:
        w.fill(np.nan)
    for (cells, hidden), ref in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(cells, ref.simplices, strict=True)
        np.testing.assert_array_equal(hidden, ref.hidden, strict=True)


def test_host_frame_keeps_strict_diagnostics():
    cube = np.array(list(product((-1.0, 1.0), repeat=3)))
    with pytest.raises(trx.GeometryError) as error:
        trx._native._host_frame(cube)
    assert error.value.code == "exact_power_tie"
    for bad, w in ((cube[::2], None), (cube, np.ones(7)), (cube, np.ones(16)[::2])):
        with pytest.raises(trx.GeometryError):
            trx._native._host_frame(bad, w)
