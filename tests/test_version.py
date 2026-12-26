"""Keep the candidate version aligned across the Python and Rust interfaces."""

import re
import tomllib
from importlib import import_module
from pathlib import Path

import truxy as trx
from trux import _native


def test_candidate_version():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    package = tomllib.loads((root / "Cargo.toml").read_text())["package"]
    lock = tomllib.loads((root / "Cargo.lock").read_text())
    versions = [p["version"] for p in lock["package"] if p["name"] == package["name"]]
    assert project["name"] == "truxy"
    assert trx.provider_info().provider == "trux"
    version = project["version"]
    part = r"(?:0|[1-9][0-9]*)"
    assert re.fullmatch(rf"{part}\.{part}\.{part}", version)
    assert versions == [version]
    assert package["version"] == _native.VERSION == trx.__version__ == version
    assert trx.provider_info().version == version


def test_existing_import_and_native_identity():
    legacy = import_module("trux")
    for name in trx.__all__:
        assert getattr(trx, name) is getattr(legacy, name), name
