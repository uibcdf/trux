"""Compare the CUDA wave instruction bytes in the two controls and the dispatcher."""

import argparse
import hashlib
import json
import re
import subprocess
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from .finish_bench import SPLIT_BUILDS
from .resident import MODES

# Itanium template arguments for wave<T, Mixed, Elect[, Deferred]>.
WAVE = re.compile(r"4waveI([fd])Lb([01])ELb([01])E(?:Lb([01])E)?EEv")


def decode(symbol):
    match = WAVE.search(symbol)
    if not match:
        raise ValueError(f"unexpected CUDA symbol {symbol}")
    dtype, mixed, elect, deferred = match.groups()
    mode = {("f", "0"): "single", ("d", "0"): "double", ("d", "1"): "mixed"}[
        dtype, mixed
    ]
    return mode, int(elect), None if deferred is None else int(deferred)


def extract(path, cuobjdump):
    kernels = {}
    with TemporaryDirectory() as temp:
        subprocess.run(
            [cuobjdump, "-xelf", "all", path.resolve()],
            cwd=temp,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        for obj in Path(temp).glob("*.sm_75.cubin"):
            data = obj.read_bytes()
            info = subprocess.run(
                ["readelf", "-WS", obj], capture_output=True, text=True, check=True
            )
            # GNU readelf warns about CUDA-specific section metadata.
            for line in info.stdout.splitlines():
                if ".text." not in line or "4waveI" not in line:
                    continue
                name, kind, _, offset, length, *_ = line.split("]", 1)[1].split()
                symbol = name.removeprefix(".text.")
                start, size = int(offset, 16), int(length, 16)
                if (
                    kind != "PROGBITS"
                    or size <= 0
                    or start + size > len(data)
                    or symbol in kernels
                ):
                    raise ValueError("invalid or repeated instruction section")
                kernels[symbol] = hashlib.sha256(data[start : start + size]).hexdigest()
    return kernels


def verify(record):
    if set(record["kernels"]) != set(SPLIT_BUILDS) or set(record["programs"]) != set(
        SPLIT_BUILDS
    ):
        raise ValueError("missing CUDA build")
    expected = {}
    for build in SPLIT_BUILDS:
        found = {}
        for symbol, digest in record["kernels"][build].items():
            key = decode(symbol)
            if key in found or len(bytes.fromhex(digest)) != 32:
                raise ValueError("ambiguous kernel")
            found[key] = digest
        if build == "split":
            if found != expected:
                raise ValueError("dispatch changed kernel instructions")
            continue
        keys = set(product(MODES, (0, 1), (None,)))
        if set(found) != keys:
            raise ValueError("incomplete control")
        for (mode, elect, _), digest in found.items():
            if build == "defer" and mode == "single":
                if digest != expected[mode, elect, 0]:
                    raise ValueError("single changed")
                continue
            expected[mode, elect, int(build == "defer")] = digest
    if len(set(expected.values())) != 10:
        raise ValueError("unresolved kernel identity")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cuobjdump", default="cuobjdump")
    args = parser.parse_args()
    paths = {b: args.directory / (b + ".so") for b in SPLIT_BUILDS}
    result = dict(
        programs={
            b: hashlib.sha256(p.read_bytes()).hexdigest() for b, p in paths.items()
        },
        kernels={b: extract(p, args.cuobjdump) for b, p in paths.items()},
    )
    verify(result)
    print(json.dumps(result))
