"""Compare the two keys from the TopoMT replay across two TetraRex builds."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import tetrarex as trx
from compare_outputs import load_baseline
from profiles import buffers
from ties import PACKET
from topology import canonical, digest, verify

# TopoMT ed2c062, ordinary mesh controls only. Counts alone are insufficient.
COMMON = {
    "rough_surface": (141, 237),
    "parallel_passages": (20, 28),
    "twin_hexagonal_pores": (317, 452),
}


def get_mesh(api, points, keys):
    mesh, report = api.triangulate_with_report(
        points, profile="topology", threads=1, tie_policy="symbolic", site_keys=keys
    )
    expected_key = "coordinates" if keys is None else "site_keys"
    assert report.tie_key == expected_key and report.tie_policy == "symbolic"
    assert report.provider == api.provider_info() and not report.weighted
    assert (report.execution, report.threads) == ("cpu", 1)
    return mesh, report.events


def compare(prior, points, perm, keys):
    p = points[perm]
    aligned = None if keys is None else keys[perm]
    before, trace = get_mesh(prior, p, aligned)
    after, events = get_mesh(trx, p, aligned)
    for a, b in zip(buffers(before), buffers(after), strict=True):
        np.testing.assert_array_equal(a, b, strict=True)
        assert a.tobytes() == b.tobytes()
    np.testing.assert_array_equal(events, trace, strict=True)
    verify(after[:5])
    return canonical(perm[after.simplices]), digest(events)


def run(prior, packet):
    if not __debug__:
        raise RuntimeError("enable assertions for verification")
    old = prior.provider_info().native_sha256
    new = trx.provider_info().native_sha256
    if old == new:
        raise ValueError("expected distinct native builds")
    check = sha256()
    for path in packet.files:
        check.update(path.encode() + b"\0" + sha256(packet[path].tobytes()).digest())
    if check.hexdigest() != PACKET:
        raise ValueError("unexpected prepared controls")
    print(json.dumps(dict(prior=old, current=new, packet=PACKET)))
    changes = {}
    tied = 0
    for path in packet.files:
        p = packet[path]
        ids = np.arange(len(p), dtype=np.int32)
        try:
            strict = trx.triangulate(p, profile="topology")
        except trx.GeometryError as exc:
            assert exc.code == "exact_power_tie"
            tied += 1
            reference = None
        else:
            reference = canonical(strict.simplices)
        results = []
        traces = []
        for keys in (None, ids.astype(np.uint64)):
            rows, trace = compare(prior, p, ids, keys)
            results.append(rows)
            traces.append(trace)
            if reference is None:
                reverse, _ = compare(prior, p, ids[::-1], keys)
                np.testing.assert_array_equal(rows, reverse)
            else:
                np.testing.assert_array_equal(rows, reference)
        xyz, keyed = results
        assert len(xyz) == len(keyed)
        if np.array_equal(xyz, keyed):
            common = len(xyz)
        else:
            common = len(set(map(tuple, xyz)) & set(map(tuple, keyed)))
            changes[Path(path).stem] = (common, len(xyz))
        if reference is None:
            print(
                json.dumps(
                    dict(
                        path=path,
                        cells=len(xyz),
                        common=common,
                        xyz=digest(xyz),
                        site_keys=digest(keyed),
                        xyz_trace=traces[0],
                        key_trace=traces[1],
                    )
                )
            )
    assert tied == 9 and changes == COMMON
    print(json.dumps(dict(cases=len(packet.files), tied=tied, changed=changes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("prior", type=Path)
    args = parser.parse_args()
    with np.load(args.packet, allow_pickle=False) as data:
        run(load_baseline(args.prior), data)
