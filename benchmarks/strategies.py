"""Reproduce the Rust strategy comparison in disposable, isolated Cargo trees."""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import tetrarex as trx
from topology import digest, verify

ROOT = Path(__file__).resolve().parents[1]
MESH_SHA = "2e58a3ccf4ef86202603ff6922c1ecb8140a7490844dd31cbe0e0dd36bf8d00f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(directory):
    if sha(ROOT / "src/mesh.rs") != MESH_SHA:
        raise ValueError("review strategy edits for this version of the constructor")
    directory.mkdir()
    for strategy in ["hash", "dense"]:
        root = directory / strategy
        shutil.copytree(ROOT / "src", root / "src")
        for name in ("Cargo.toml", "Cargo.lock"):
            shutil.copyfile(ROOT / name, root / name)
        path = root / "src/mesh.rs"
        src = path.read_text()
        start = src.index("    let schedule = ids.iter().step_by(64)")
        end = src.index("    Ok(mesh)", start)
        src = (
            src[:start]
            + "    for q in ids { mesh.insert::<W, false>(&s, q)?; }\n"
            + src[end:]
        )
        if strategy == "hash":
            begin = src.index("        let dense = ", src.index("fn cone<"))
            end = src.index("        let mut pending", begin)
            if ".prepare(&self.boundary," not in src[begin:end]:
                raise ValueError("unexpected dense edge preparation")
            src = src[:begin] + "        let dense = false;\n" + src[end:]
        path.write_text(src)
        proc = subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--features",
                "python",
                "--message-format=json",
                "-j2",
            ],
            cwd=root,
            env={**os.environ, "CARGO_TARGET_DIR": str(root / "target")},
            text=True,
            capture_output=True,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr + proc.stdout[-1800:])
        artifacts = [
            Path(f)
            for row in map(json.loads, proc.stdout.splitlines())
            if row.get("reason") == "compiler-artifact"
            and row["target"]["name"] == "tetrarex"
            for f in row["filenames"]
            if f.endswith(".so")
        ]
        (lib,) = artifacts
        shutil.copyfile(lib, root / "_native.so")
        report = dict(mesh=sha(path), native=sha(lib))
        (root / "build.json").write_text(json.dumps(report))
        print(strategy, report, flush=True)


def load(directory, name):
    path = directory / name / "_native.so"
    report = json.loads((path.parent / "build.json").read_text())
    if (
        sha(path) != report["native"]
        or sha(path.parent / "src/mesh.rs") != report["mesh"]
    ):
        raise ValueError("build identity changed")
    spec = importlib.util.spec_from_file_location(f"{name}._native", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare(directory, inputs):
    modules = {name: load(directory, name) for name in ("hash", "dense")}
    modules["rounds"] = trx._native
    hashes = {k: sha(Path(v.__file__)) for k, v in modules.items()}
    if len(set(hashes.values())) != 3:
        raise ValueError("expected three distinct native builds")
    for path in inputs:
        with np.load(path, allow_pickle=False) as data:
            p = np.ascontiguousarray(data["points"], dtype=float) * 0.1
        names = list(modules)
        times = {k: [] for k in names}
        expected = set()
        stable = {}
        for r in range(-1, 6):
            for name in names[r % 3 :] + names[: r % 3]:
                start = perf_counter_ns()
                cells, peers, slots, _, _ = modules[name].delaunay_nm(p, False, False)
                elapsed = perf_counter_ns() - start
                if r < 0:
                    expected.add(verify(trx.Delaunay(cells, peers, slots, None, None)))
                else:
                    times[name].append(elapsed)
                sha_result = digest(cells, peers, slots)
                if len(expected) > 1 or sha_result != stable.setdefault(
                    name, sha_result
                ):
                    raise ValueError("mesh disagreement")
                del cells, peers, slots
        print(
            json.dumps(
                dict(
                    sites=len(p),
                    points_nm=digest(p),
                    canonical=expected.pop(),
                    native=hashes,
                    elapsed_ns=times,
                    median_ms={k: np.median(v) / 1e6 for k, v in times.items()},
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "directory", type=Path, help="private scratch for the isolated builds"
    )
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--angstrom-npz", type=Path, nargs="+")
    args = ap.parse_args()
    if args.build:
        build(args.directory.resolve())
    if args.angstrom_npz:
        compare(args.directory.resolve(), args.angstrom_npz)
    if not (args.build or args.angstrom_npz):
        ap.error("provide --build or --angstrom-npz")
