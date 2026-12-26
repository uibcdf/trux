"""Time bounded updates and multi-update sequences using fixed-weight sessions."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns as now

import trux as trx

from .chunk_inputs import generate, geometry
from .stream import Session
from .whole import load


def checked(session, xyz, digests, sequence):
    start = now()
    if sequence:
        result = session.sequence(xyz)
    elif len(xyz) == 1:
        result = [session.update(xyz[0])]
    else:
        result = session.update(xyz)
    elapsed = now() - start
    if session.last_stats[:, 0].any():
        raise ValueError(f"unexpected recovery: {session.last_stats}")
    for p, mesh, digest in zip(xyz, result, digests, strict=True):
        if geometry(p, mesh) != digest:
            raise ValueError("incorrect frame geometry")
    return elapsed


def run(args):
    ref = json.loads(args.reference.read_text())
    n = ref["n"]
    xyz, w, digest = generate(args.input, n, ref["weighted"])
    if (
        args.input.name != ref["input"]
        or digest != ref["input_digest"]
        or trx.provider_info().native_sha256 != ref["native"]
    ):
        raise ValueError("unmatched input or native reference")
    devices, programs = load(args.directory, args.builds)
    if args.buffers and not args.sequence:
        raise ValueError("pinned transfers require sequence")
    ids = ref["frames"]
    for width in args.widths:
        count = len(xyz) - 1 if args.sequence else width
        if count < width or count >= len(xyz):
            raise ValueError("invalid trajectory length")
        with ExitStack() as stack:
            sessions = {}
            results = {}
            for name in args.builds:
                start = now()
                session = stack.enter_context(
                    Session(
                        devices[name].path,
                        n,
                        weights=w,
                        frames=width,
                        reuse_candidates=not args.fresh,
                        mode=args.mode,
                        buffers=args.buffers,
                    )
                )
                opened = now() - start
                sessions[name] = session
                seed = checked(session, xyz[:1], ids[:1], False)
                results[name] = dict(
                    open_ns=opened,
                    seed_ns=seed,
                    device=session.device_bytes,
                    pinned=session.pinned_bytes,
                    ns=[],
                )
            for i in range(args.repeats):
                for name in args.builds[::-1] if i % 2 else args.builds:
                    ns = checked(
                        sessions[name],
                        xyz[1 : count + 1],
                        ids[1 : count + 1],
                        args.sequence,
                    )
                    results[name]["ns"].append(ns)
            for name, session in sessions.items():
                start = now()
                session.close()
                results[name]["close_ns"] = now() - start
        print(
            json.dumps(
                dict(
                    input=ref["input"],
                    n=n,
                    native=ref["native"],
                    weighted=ref["weighted"],
                    input_digest=digest,
                    programs=programs,
                    width=width,
                    count=count,
                    sequence=args.sequence,
                    buffers=args.buffers,
                    reuse=not args.fresh,
                    mode=args.mode,
                    frames=ids[: count + 1],
                    results=results,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--builds", nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", required=True)
    parser.add_argument("--mode", choices=("mixed", "double"), default="mixed")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--fresh", action="store_true", help="rerank candidates for each frame"
    )
    parser.add_argument("--sequence", action="store_true")
    parser.add_argument("--buffers", type=int, choices=(0, 1, 2), default=0)
    run(parser.parse_args())
