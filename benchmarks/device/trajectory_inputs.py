"""Prepare two MolSysMT molecular dynamics fixtures and check every saved frame."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trux as trx

from .chunk_inputs import geometry
from .hint_reference import reference
from .resident import MODES

SOURCES = {
    "villin": ("h5/traj_chicken_villin_HP35_solvated.h5", None),
    "rhodopsin": ("trr/md_1u19.trr", "pdb/md_1u19.pdb"),
}
RADII_ANGSTROM = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}


def read_demo(directory, name):
    import mdtraj as md
    import pyunitwizard as puw

    trajectory, topology = SOURCES[name]
    options = {"top": str(directory / topology)} if topology else {}
    history = md.load(str(directory / trajectory), **options)
    atoms = [
        a
        for a in history.topology.atoms
        if a.residue.is_protein and a.element.symbol != "H"
    ]
    indices = np.array([a.index for a in atoms], dtype="<i4")
    p = np.ascontiguousarray(
        history.make_molecules_whole().xyz[:, indices], dtype="<f8"
    )
    x = puw.quantity(p, "nm", form="pint")
    angstrom = np.ascontiguousarray(puw.get_value(x, to_unit="angstrom"), dtype="<f8")
    radii = np.array([RADII_ANGSTROM[a.element.symbol] for a in atoms], dtype="<f8")
    weights = (radii + 1.4) ** 2
    metadata = dict(
        name=name,
        files={
            f: hashlib.sha256((directory / f).read_bytes()).hexdigest()
            for f in (trajectory, topology)
            if f is not None
        },
        n=len(atoms),
        count=len(p),
        time_ps=history.time.tolist(),
        atoms_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
        mdtraj=md.__version__,
        pyunitwizard=puw.__version__,
        max_step_nm=float(np.linalg.norm(np.diff(p, axis=0), axis=-1).max()),
    )
    return dict(nm=p, angstrom=angstrom, weights=weights, metadata=json.dumps(metadata))


def inputs(packet, weighted, mode):
    dtype = "<f4" if mode == "single" else "<f8"
    xyz = packet["angstrom" if weighted else "nm"].astype(dtype, copy=False)
    weights = packet["weights"].astype(dtype, copy=False) if weighted else None
    sha = hashlib.sha256(xyz.tobytes())
    if weights is not None:
        sha.update(weights.tobytes())
    return xyz, weights, sha.hexdigest()


def checked_frames(p, w):
    digests, exceptions, errors = [], [], []
    for i, frame in enumerate(p):
        try:
            meshes, _, disputes = reference(frame[None], None if w is None else w[None])
            digests.append(geometry(frame.astype("f8", copy=False), meshes[0]))
        except trx.GeometryError as exc:
            digests.append(None)
            errors.append(dict(frame=i, code=exc.code))
        except ValueError as exc:
            digests.append(None)
            errors.append(dict(frame=i, reference=str(exc)))
        else:
            if disputes:
                exceptions.append(dict(disputes[0], frame=i))
    return digests, exceptions, errors


def run(directory, out):
    for name in SOURCES:
        data = read_demo(directory, name)
        np.savez(out / f"{name}.npz", **data)
        metadata = json.loads(data["metadata"])
        for weighted in (True, False):
            for mode in MODES:
                p, w, digest = inputs(data, weighted, mode)
                frames, disputes, errors = checked_frames(p, w)
                print(
                    json.dumps(
                        dict(
                            **metadata,
                            weighted=weighted,
                            mode=mode,
                            native=trx.provider_info().native_sha256,
                            input_digest=digest,
                            frames=frames,
                            disputes=disputes,
                            errors=errors,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="MolSysMT package data directory")
    parser.add_argument(
        "output", type=Path, help="scratch directory for prepared NPZ arrays"
    )
    args = parser.parse_args()
    run(args.directory, args.output)
