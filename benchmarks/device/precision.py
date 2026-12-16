"""Prepare or check a private Rust power-filter audit, never a production build."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def insert(path, marker, extra):
    text = path.read_text()
    if text.count(marker) != 1:
        raise ValueError(f"check the audit anchor in {path}")
    path.write_text(text.replace(marker, marker + "\n" + extra))


def prepare(dest):
    dest.mkdir()
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(ROOT / name, dest / name)
    for name in ("src", "python"):
        shutil.copytree(ROOT / name, dest / name)
    src = dest / "src"
    shutil.copyfile(HERE / "precision.rs", src / "precision.rs")
    insert(
        src / "predicates.rs",
        "use crate::Point;",
        '#[path = "precision.rs"]\npub(crate) mod precision;',
    )
    insert(
        src / "predicates.rs",
        "    pub(crate) fn power(&self, ids: [u32; 5]) -> Ordering {",
        """        precision::checked(self, ids)
    }

    fn double_power(&self, ids: [u32; 5]) -> Ordering {""",
    )
    insert(
        src / "python.rs",
        "fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {",
        """    use crate::predicates::precision::{audit_counts, audit_start};
    m.add_function(wrap_pyfunction!(audit_start, m)?)?;
    m.add_function(wrap_pyfunction!(audit_counts, m)?)?;""",
    )
    for path in sorted(src.glob("*.rs")):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


class Results:
    def __init__(self):
        self.passed = 0
        self.skipped = 0

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped += 1
        elif report.when == "call" and report.passed:
            self.passed += 1


def run(mode, output):
    import pytest
    import trux as trx

    trx._native.audit_start(mode)
    options = [
        "--receptor=llm",
        "-p",
        "no:cacheprovider",
        str(ROOT / "tests/test_modes.py"),
    ]
    if mode == "single":
        options += [
            "-k",
            "ordinary32 or weighted32 or shared32 or separate32 or coordinates or site_keys or cpu_contracts",
        ]
    results = Results()
    status = pytest.main(options, plugins=[results])
    if status or results.skipped or not results.passed:
        raise RuntimeError(f"matrix incomplete for {mode}")
    calls, retries, ties = trx._native.audit_counts()
    if not 0 < ties < calls or not (
        retries == 0 if mode == "double" else ties <= retries < calls
    ):
        raise ValueError("unexpected precision counters")
    record = dict(
        mode=mode,
        native=trx.provider_info().native_sha256,
        tests=results.passed,
        skipped=results.skipped,
        calls=calls,
        deferred32=retries,
        ties=ties,
    )
    output.write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "single", "double", "mixed"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.path)
    else:
        run(args.action, args.path)
