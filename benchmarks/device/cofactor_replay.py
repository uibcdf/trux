"""Validate interleaved CUDA replays against each exact trace and both separate runs."""

import argparse
import json
from pathlib import Path

from benchmarks.device.verify import digest, verify


def collect(work):
    paired = work / "paired"
    for cpu in map(json.loads, (work / "cpu.jsonl").read_text().splitlines()):
        runs = [("first", 1)]
        if not cpu["name"].startswith("stress-"):
            runs.append(("repeat", 1))
        separate = [
            verify(work / folder, cpu, ["cuda", "mixed"], runs)
            for folder in ("three", "two")
        ]
        for prior, current in zip(*separate, strict=True):
            run, engine, case = (prior[key] for key in ("run", "backend", "name"))
            stem = paired / f"{run}-{engine}-{case}"
            data = json.loads(stem.with_suffix(".json").read_text())
            output = digest(stem.with_suffix(".raw").read_bytes())
            if output != prior["output"] or output != current["output"]:
                raise ValueError(f"different signs at {stem.name}")
            for key in ("backend", "queries", "unresolved"):
                if data[key] != prior[key]:
                    raise ValueError(f"unexpected {key} at {stem.name}")
            data.update(
                name=case, run=run, binary=digest((paired / engine).read_bytes())
            )
            monitor = stem.with_suffix(".monitor.json")
            if monitor.exists():
                stats = json.loads(monitor.read_text())
                if stats["status"] != 0:
                    raise ValueError(f"failed process at {stem.name}")
                data["sampled_rss_kib"], data["sampled_threads"] = stats["peak"]
            data.update(output=output, trace=prior["trace"])
            yield data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    for row in collect(parser.parse_args().work):
        print(json.dumps(row))
