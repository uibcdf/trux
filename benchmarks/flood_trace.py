"""Instrument private Rust copies and compare cavity visits outside the timing runs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASES = ("initial", "local", "replay")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def insert_once(text, anchor, extra):
    if text.count(anchor) != 1:
        raise ValueError(f"check the flood instrumentation anchor {anchor!r}")
    return text.replace(anchor, anchor + "\n" + extra)


def prepare(source, destination, *, boundary=False):
    destination.mkdir()
    for file in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(source / file, destination / file)
    dst = destination / "src"
    shutil.copytree(source / "src", dst)
    shutil.copyfile(HERE / "flood.rs", dst / "flood.rs")
    with (dst / "lib.rs").open("a") as out:
        out.write("\nmod flood;\n")
    file = dst / "mesh.rs"
    text = insert_once(
        file.read_text(),
        "        let seed = self.locate(s, q)?;",
        """        let mut history = crate::flood::begin(q, LOCAL);
        let trace = history.last_mut().unwrap();""",
    )
    text = insert_once(
        text, "            let index = id as usize;", "            trace.pops += 1;"
    )
    text = insert_once(
        text,
        """            if self.marks[index] & !REMOVED == q {
                continue;
            }""",
        "            trace.visits.push(id);",
    )
    text = insert_once(
        text,
        "            self.marks[index] = q | REMOVED;",
        """            trace.expanded += 1;
            *trace.visits.last_mut().unwrap() |= REMOVED;""",
    )
    if boundary:
        # Both variants have completed the flood at this point. Measure
        # extraction only, before independently enumerating every face.
        text = insert_once(
            text,
            '                Err(Inconsistent("missing ordinary site"))\n            };\n        }',
            "        let started = std::time::Instant::now();",
        )
        end = "        if self.boundary.is_empty() {"
        if text.count(end) != 1:
            raise ValueError("missing boundary check")
        check = """        trace.boundary_ns = started.elapsed().as_nanos() as usize;
        trace.candidates = (self.free.len() - first) * 4;
        trace.faces = self.boundary.len();
        let mut actual = self.boundary.iter();
        for &cell in &self.free[first..] {
            let t = self.cells[cell as usize];
            for (k, &link) in t.links.iter().enumerate() {
                if self.marks[(link / 4) as usize] & REMOVED == 0 {
                    assert_eq!(actual.next(), Some(&(t.face(k), link)));
                }
            }
        }
        assert_eq!(actual.next(), None);

        // Replay only the immediate orientation checks. Time one complete
        // boundary at a time to avoid a clock read for every triangle.
        let check_start = std::time::Instant::now();
        let mut finite_faces = 0;
        for &([a, b, c], _) in self.boundary.iter().rev() {
            let tet = [a, b, c, q];
            if !tet.contains(&FAR) {
                s.check_cone(tet)?;
                finite_faces += 1;
            }
        }
        trace.check_ns = check_start.elapsed().as_nanos() as usize;
        trace.finite_faces = finite_faces;
"""
        text = text.replace(end, check + end)
        cone = "        self.cone::<W, BATCH>(s, q)?;"
        text = insert_once(
            text,
            cone,
            "        trace.cone_ns = cone_start.elapsed().as_nanos() as usize;",
        )
        text = text.replace(
            cone, "        let cone_start = std::time::Instant::now();\n" + cone
        )
    file.write_text(text)


def capture(binary, prefix, packet, mode, workers, control):
    cells = prefix.with_suffix(".cells")
    trace = prefix.with_suffix(".visits")
    result = subprocess.run(
        [binary, "--exact", "flood::capture", "--nocapture", "--test-threads=1"],
        env=dict(
            os.environ,
            TRX_POINTS=str(packet),
            TRX_MODE=mode,
            TRX_WORKERS=str(workers),
            TRX_CELLS=str(cells),
            TRX_VISITS=str(trace),
        ),
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    rows = np.fromfile(cells, dtype="<i4").reshape(-1, 4)
    if mode == "plain":
        rows.sort(axis=1)
        rows = rows[np.lexsort(rows.T[::-1])]
    if sha(rows.astype("<u8")) != control["canonical"]:
        raise ValueError("unexpected canonical supports")
    return json.loads(result.stderr), trace.read_bytes(), cells.read_bytes()


def compare(args):
    controls = {
        (d["case"], d["mode"]): d
        for d in map(
            json.loads,
            (HERE.parent / "devguide/evidence/controls.jsonl").read_text().splitlines(),
        )
        if "case" in d
    }
    binaries = [args.prior.resolve(), args.current.resolve()]
    builds = [sha(p.read_bytes()) for p in binaries]
    if len(set(builds)) != 2:
        raise ValueError("two distinct builds required")
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        packet = work / "input"
        for case, path in args.case:
            with np.load(path, allow_pickle=False) as data:
                xyz = np.ascontiguousarray(data["points"], dtype="<f8")
                radius = np.asarray(data["radii"], dtype="<f8")
            for mode in ("plain", "weighted"):
                control = controls[case, mode]
                weight = (
                    (radius + 1.4) ** 2 if mode == "weighted" else np.zeros(len(xyz))
                )
                header = b"OCREG1|points=angstrom:f64x3|weights=angstrom^2:f64|ids=dimensionless:u64\0"
                if (
                    sha(
                        header
                        + len(xyz).to_bytes(8, "little")
                        + xyz.tobytes()
                        + weight.tobytes()
                    )
                    != control["packet"]
                ):
                    raise ValueError("unexpected prepared packet")
                p = xyz if mode == "weighted" else xyz * 0.1
                np.column_stack((p, weight)).astype("<f8").tofile(packet)
                for workers in (1, 2, 4):
                    before, after = [
                        capture(exe, work / str(i), packet, mode, workers, control)
                        for i, exe in enumerate(binaries)
                    ]
                    if before[1:] != after[1:]:
                        raise ValueError(
                            "different first visits, expansion decisions or emitted cells"
                        )
                    phases = {}
                    for phase in PHASES:
                        a, b = before[0][phase], after[0][phase]
                        n, pops, visits, expanded = a[:4]
                        if (
                            a[:1] + a[2:4] != b[:1] + b[2:4]
                            or not n <= visits <= b[1] <= pops
                        ):
                            raise ValueError("inconsistent counters")
                        if (
                            not args.boundary
                            and phase != "local"
                            and pops != n + 4 * expanded
                        ):
                            raise ValueError("incomplete reference flood")
                        phases[phase] = dict(
                            sites=n,
                            visits=visits,
                            expanded=expanded,
                            prior=pops,
                            current=b[1],
                        )
                        if args.boundary:
                            if (
                                a[:6] != b[:6]
                                or len(a) != len(b)
                                or len(a) not in (7, 8, 10)
                            ):
                                raise ValueError("boundary or traversal counts differ")
                            if not 0 <= a[5] <= a[4] <= 4 * expanded or (
                                phase != "local" and a[4] != 4 * expanded
                            ):
                                raise ValueError("invalid candidate count")
                            phases[phase].update(
                                candidates=a[4],
                                faces=a[5],
                                prior_ns=a[6],
                                current_ns=b[6],
                            )
                            # The original boundary probe emitted seven counters.
                            if len(a) >= 8:
                                phases[phase].update(
                                    prior_cone_ns=a[7], current_cone_ns=b[7]
                                )
                            if len(a) == 10:
                                if a[8] != b[8] or not 0 <= a[8] <= a[5]:
                                    raise ValueError("inconsistent finite face count")
                                phases[phase].update(
                                    finite_faces=a[8],
                                    prior_check_ns=a[9],
                                    current_check_ns=b[9],
                                )
                    print(
                        json.dumps(
                            dict(
                                case=case,
                                mode=mode,
                                workers=workers,
                                binaries=builds,
                                visits=sha(before[1]),
                                cells=sha(before[2]),
                                phases=phases,
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("destination", type=Path)
    run = sub.add_parser("compare")
    run.add_argument("prior", type=Path)
    run.add_argument("current", type=Path)
    run.add_argument("--case", nargs=2, action="append", required=True)
    for command in (prep, run):
        command.add_argument(
            "--boundary",
            action="store_true",
            help="verify ordered faces and time extraction, orientation and assembly",
        )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.destination, boundary=args.boundary)
    else:
        compare(args)
