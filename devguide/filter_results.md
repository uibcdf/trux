# Mesh-wide bounds for orientation and power tests

15 December 2026 · Ixtlilton · Linux x86_64 · Intel Xeon E5-2630 v4

On weighted QN the new build saved **13.7% and 13.8%** on one core
and **12.1% and 10.2%** with four spatial workers. With four workers
the median time for the complete request was 144.04 and 140.07 ms
in the two runs. The measurements cover one TetraRex mesh on
prepared arrays.

The [previous study](insertion_results.md) identified serial replay
as a substantial part of the spatial constructor. We kept the same
deferred sites, in the same order, and reduced the work per predicate.
The same code also runs during serial construction and local insertion.
The [new filter](../src/predicates.rs) scans the validated coordinates
and optional weights once per mesh. Its two scalar error bounds are
shared by the workers. A determinant whose magnitude exceeds its
mesh bound also exceeds its local bound. The [derivation](design.md#mesh-wide-bounds)
explains why. Inconclusive cases still go through the local test and,
when necessary, the original arbitrary-precision integer predicate.

## Serial replay

[Timed copies](evidence/filter_timer.patch) measured the elapsed time
inside the deferred insertion loop, summed across levels for each
weighted call with four workers. The timer excludes merge and output.
The [retry counts](evidence/replay_counts.jsonl) matched at every call.
Both instrumented builds gave the same output as the uninstrumented
ones. The [paired observations](evidence/filter_replay.jsonl) use
cores 10–13. The new build won 58 of 64 replay comparisons. These
samples isolate a phase and are separate from the full-call timings.

| Input | Deferred | Prior ms | New ms | Saving | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| QN | 4,965 | 41.16 | 36.78 | 11.4% | 15/16 |
| 5CNA | 1,685 | 13.52 | 11.34 | 14.4% | 15/16 |
| IH | 4,849 | 39.54 | 35.34 | 13.3% | 13/16 |
| 2HGR | 3,537 | 27.82 | 24.34 | 13.0% | 15/16 |

## Complete CPU calls

The baseline is `b79315c4c80df09e25b3921123e976547e9fbcae`. The
[comparison driver](../benchmarks/regions.py) warmed up each build once
per request, alternated which ran first, and rotated the starting core
every two pairs. Each pair shared the same CPU set. Regular inputs use
Å and `(radii + 1.4) ** 2` in Å². Ordinary inputs use nm. Every requested
buffer had the same digest across all calls to both builds for the same
input, execution mode, worker count and profile. The driver separately
checked each warm-up's canonical layout or oriented topology.

Elapsed columns give medians of `elapsed_ns + release_ns` including the
bound scan, argument validation, worker setup, construction, exact
recovery, merge and replay where applicable, output buffers, teardown
and disposal. The CPU medians cover the call through return. Input
preparation, hashing and verification are outside timing. Saving is
the median of `100 × (1 − new/prior)` over matched elapsed pairs. This
can differ from comparing the two displayed medians. Wins count shorter
new calls. The host remained shared.

[First series](evidence/filter_selected.jsonl) on cores 10–13.

| Input | Profile | Execution | Threads | Prior ms | New ms | Saving | Wins | CPU prior ms | CPU new ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | regular | `cpu` | 1 | 233.57 | 189.38 | 13.7% | 16/16 | 233.54 | 189.29 |
| QN | regular | `cpu_spatial` | 2 | 179.68 | 160.25 | 11.3% | 15/16 | 291.65 | 259.02 |
| QN | regular | `cpu_spatial` | 4 | 159.48 | 144.04 | 12.1% | 15/16 | 371.56 | 331.19 |
| IH | regular | `cpu` | 1 | 229.04 | 191.12 | 13.5% | 16/16 | 229.00 | 191.08 |
| IH | regular | `cpu_spatial` | 4 | 164.18 | 149.55 | 7.4% | 12/16 | 380.03 | 331.63 |
| 5CNA | regular | `cpu` | 1 | 49.07 | 45.07 | 8.7% | 14/16 | 49.06 | 45.07 |
| 5CNA | regular | `cpu_spatial` | 2 | 37.34 | 34.63 | 6.1% | 10/16 | 55.62 | 51.67 |
| 5CNA | regular | `cpu_spatial` | 4 | 41.38 | 37.18 | 11.1% | 11/16 | 77.07 | 72.78 |
| 5CNA | topology | `cpu` | 1 | 54.74 | 49.59 | 11.1% | 13/16 | 54.20 | 49.24 |
| 5CNA | topology | `cpu_spatial` | 2 | 47.71 | 41.53 | 11.2% | 13/16 | 71.41 | 62.85 |
| 5CNA | topology | `cpu_spatial` | 4 | 59.76 | 50.81 | 15.0% | 12/16 | 95.67 | 84.65 |
| 2HGR | regular | `cpu` | 1 | 120.93 | 109.77 | 10.4% | 14/16 | 120.91 | 109.74 |
| 2HGR | regular | `cpu_spatial` | 4 | 96.33 | 89.10 | 8.8% | 14/16 | 197.88 | 184.45 |
| 5CNA | regular | `cpu_dual` | 2 | 45.77 | 42.94 | 6.1% | 16/16 | 59.20 | 51.08 |
| 5CNA | regular | `cpu` | 2 | 49.75 | 44.34 | 11.5% | 14/16 | 52.30 | 46.61 |
| QN | topology | `cpu` | 1 | 313.56 | 266.44 | 12.9% | 8/8 | 311.34 | 264.25 |
| QN | topology | `cpu_spatial` | 4 | 223.73 | 202.07 | 9.1% | 7/8 | 452.96 | 411.84 |

[Repeat](evidence/filter_repeat.jsonl) on cores 16–19.

| Input | Profile | Execution | Threads | Prior ms | New ms | Saving | Wins | CPU prior ms | CPU new ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | regular | `cpu` | 1 | 38.37 | 33.75 | 11.6% | 15/16 | 38.37 | 33.75 |
| 5CNA | regular | `cpu_spatial` | 2 | 38.09 | 37.04 | 6.6% | 10/16 | 56.77 | 50.93 |
| 5CNA | regular | `cpu_spatial` | 4 | 37.08 | 33.46 | 10.6% | 11/16 | 72.57 | 64.71 |
| QN | regular | `cpu` | 1 | 222.68 | 186.67 | 13.8% | 16/16 | 222.66 | 186.67 |
| QN | regular | `cpu_spatial` | 2 | 173.15 | 156.94 | 8.4% | 15/16 | 286.44 | 258.23 |
| QN | regular | `cpu_spatial` | 4 | 156.39 | 140.07 | 10.2% | 14/16 | 362.82 | 329.05 |
| IH | regular | `cpu_spatial` | 4 | 150.00 | 136.41 | 8.3% | 14/16 | 360.26 | 322.72 |
| 2HGR | regular | `cpu_spatial` | 4 | 92.97 | 86.09 | 5.9% | 11/16 | 199.25 | 182.85 |
| 5CNA | topology | `cpu` | 1 | 55.42 | 50.40 | 12.8% | 13/16 | 54.93 | 50.05 |
| 5CNA | topology | `cpu_spatial` | 4 | 50.75 | 41.23 | 17.2% | 13/16 | 85.62 | 75.21 |

On these prepared requests the constructor won 220 of 256 elapsed
pairs in the first series and 132 of 160 in the repeat. These trials
compare implementations within a schedule. A faster call on more
threads can use more total CPU time. Keep the one-core default.

## Peak memory

Each [memory observation](evidence/filter_resources.jsonl) used a fresh
process on the QN weighted input, with four runs per route and build.
The values are median peak RSS in MiB through the return of the arrays,
before verification. They include Python, the prepared inputs and
native code. Small differences include allocator and process variation.
The new filter has two scalar thresholds per mesh and no per-cell array.

| Schedule | Prior MiB | New MiB |
| --- | ---: | ---: |
| `serial` | 77.89 | 78.07 |
| `dual` | 78.78 | 78.93 |
| `general2` | 78.77 | 78.85 |
| `spatial2` | 83.31 | 83.42 |
| `spatial4` | 92.79 | 92.59 |

## Alternatives and an adverse input

An [independent pilot](evidence/filter_merge.patch) split prefix
classification and prefix and tail relocation into Rayon jobs with
a minimum size of 4,096 cells on the prior constructor. The
[paired savings](evidence/filter_merge.jsonl) were −0.5% on QN,
1.9% on 2HGR and 3.5% on 5CNA with four workers and 1.8% on 5CNA
with two. We kept the original merge.

A mesh bound can be very loose on mixed scales. We tested 3,071
normally distributed sites near the origin and one site over a
million Å away before the nm conversion.
An [early variant](evidence/filter_recompute.patch)
re-evaluated the orientation determinant when the mesh bound failed.
This [cost 3.9% and 4.2%](evidence/filter_recompute.jsonl) on the
weighted and ordinary requests. Retaining the determinant for the local
check gave [paired savings](evidence/filter_outlier.jsonl) of 1.8% and
7.5% on this stress case. Weighted medians were 7.65 and 7.69 ms with
14 wins out of 24, too close to claim a speedup. Ordinary medians
were 17.42 and 16.26 ms with 24 wins. Both comparisons used the
original constructor as the baseline and ran at different times.
The paired comparisons account for changing host conditions better
than the absolute times of these separate experiments.

## Checks and limits

The [Rust tests](../src/predicates.rs) compare signs against integer
determinants, including both input magnitude limits, signed zero,
values around the mesh threshold and a distant unused site.
The [Python integer oracle](../tests/test_geometry.py) enumerates the
lifted lower faces of a cluster with a point at `2^80` on one axis
and checks the hidden indices when that distant site has weight
`2^100`. All 30 Rust tests passed in debug and release. All 139
Python tests passed against the source extension.

The [728 controls](evidence/controls.jsonl) and [six larger cases](evidence/spatial_large.jsonl)
through 40,000 sites reproduced their reference rows. The [77 prepared
cases](evidence/ties.jsonl) reproduced all strict witnesses and symbolic
event hashes. For each of the [two key choices](evidence/filter_keys.jsonl)
topology buffers and events matched between builds, including reversed
inputs on the nine ties. The legacy PDB reader warned about bond inference.
The frozen coordinate digest matched. These controls use only the selected
coordinates. This study covers source CPU builds on prepared inputs.
Installed package qualification, GPU execution and end-to-end consumer
analyses remain separate. The API and default execution mode are unchanged.

## Reproduction

Use the [evaluation environment](evaluation.md) with a fresh absolute
scratch path `work` and its `inputs`, `chains`, `a` and `b` variables.
This run used MolI_dev@3.14, Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1
and Rust 1.100.0. The [manifest](evidence/filter.sha256) identifies
the sources and evidence. The logs record the actual loaded binaries.
Keep a separate target and import directory for each build.

```bash
sha256sum -c devguide/evidence/filter.sha256
prior=b79315c4c80df09e25b3921123e976547e9fbcae
for build in prior current clockold clocknew merge recompute; do
  root="$work/$build"
  mkdir "$root"
  case "$build" in
    prior|clockold|merge) git archive "$prior" | tar -x -C "$root" ;;
    current|clocknew|recompute) cp -R Cargo.toml Cargo.lock src python "$root/" ;;
  esac
  case "$build" in
    prior) (cd "$root" && sha256sum -c devguide/evidence/insertion.sha256) ;;
    clock*) git -C "$root" apply "$PWD/devguide/evidence/filter_timer.patch" ;;
    recompute) git -C "$root" apply "$PWD/devguide/evidence/filter_recompute.patch" ;;
    merge) git -C "$root" apply "$PWD/devguide/evidence/filter_merge.patch" ;;
  esac
  target="$work/$build-target"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" \
    --locked --release --features python
  pkg="$work/$build-lib/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  sha256sum "$pkg/_native.so"
done
export PYTHONPATH="$work/current-lib"
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
baseline="$work/prior-lib/tetrarex"
compare_filters() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$1" \
    --baseline "$baseline" --rounds "$2" --identical "${@:3}"
}
cpus=10-13
compare_filters "$b" 16 --threads 1 2 4
compare_filters "$ih" 16 --threads 1 4
compare_filters "$a" 16 --threads 1 2 4 --profiles regular topology
compare_filters "$hgr" 16 --threads 1 4
compare_filters "$a" 16 --threads 2 --execution cpu_dual
compare_filters "$a" 16 --threads 2 --execution cpu
compare_filters "$b" 8 --threads 1 4 --profiles topology
cpus=16-19
compare_filters "$a" 16 --threads 1 2 4
compare_filters "$b" 16 --threads 1 2 4
compare_filters "$ih" 16 --threads 4
compare_filters "$hgr" 16 --threads 4
compare_filters "$a" 16 --threads 1 4 --profiles topology
cpus=10-13
(
  export PYTHONPATH="$work/merge-lib"
  compare_filters "$b" 16 --threads 4
  compare_filters "$a" 16 --threads 2 4
  compare_filters "$hgr" 16 --threads 4
)
(
  export PYTHONPATH="$work/clocknew-lib"
  baseline="$work/clockold-lib/tetrarex"
  for packet in "$b" "$a" "$ih" "$hgr"; do
    compare_filters "$packet" 16 --threads 4 2>> "$work/timings.jsonl"
  done
)
```

Each group of 34 timer rows starts with two warm-ups. Discard them
and read consecutive pairs in alternating order, prior first in the
first measured pair. For correctness use the [oracle commands](evaluation.md#correctness-controls)
with `--spatial 2 4 --two-cpu`, then run the large cases and the
[prepared tie fixtures](ties.md#reproduction).

```bash
taskset -c 10-13 python benchmarks/oracles.py --spatial 2 4 --spatial-limits
taskset -c 10-13 python benchmarks/ties.py "$work/fixtures.npz"
taskset -c 12 python benchmarks/tie_keys.py "$work/fixtures.npz" "$baseline"
```

Measure memory independently in fresh processes.

```bash
for mode in serial dual general2 spatial2 spatial4; do
  for build in prior current current prior prior current current prior; do
    PYTHONPATH="$work/$build-lib" nice -n 10 taskset -c 10-13 \
      python benchmarks/spatial.py "$b" --peak "$mode"
  done
done
```

For the distant-site stress case use one fixed CPU and the same
alternating comparison function. The synthetic coordinates and radii use Å before profile
conversion. Run again with `PYTHONPATH="$work/recompute-lib"` to measure
the earlier variant.

```bash
export work
taskset -c 12 python - <<'PY'
import json
import os
import sys
from pathlib import Path

import numpy as np
import tetrarex as trx

sys.path.insert(0, 'benchmarks')
from regions import compare, load_baseline

rng = np.random.default_rng(81051)
p = rng.normal(size=(3072, 3))
p[-1] = [2.**20, 2.**19, -(2.**18)]
r = rng.uniform(1., 2., len(p))
old = load_baseline(Path(os.environ['work']) / 'prior-lib/tetrarex')
for profile in ('regular', 'minimal'):
    row = compare((p, r), dict(prior=old, current=trx), (12,), 1, profile, 24, identical=True)
    print(json.dumps(row), flush=True)
PY
```
