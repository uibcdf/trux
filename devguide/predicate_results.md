# Indexed orientation and power predicates on CPU

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

**The new build reduced median latency and aggregate CPU time in all
27 comparisons.** It finished first in 295 of 312 pairs. For weighted
QN and IH on four spatial workers it won all 32 pairs. The corresponding
median paired savings were 16.3% and 17.6%. The single-core savings on
the same inputs were 18.7% and 20.5%. These are TetraRex timings for
one prepared mesh on a shared host. Consumer analysis, GPU and hybrid
execution remain separate evaluations.

See the [dispatch study](dispatch_results.md) for the next spatial revision.

## What changed

The [constructor](../src/mesh.rs) passes source indices and borrowed
slices to the [predicate filters](design.md#predicate-filters). They
read the required coordinates and weights directly. The cold path
gathers the original values for exact arithmetic only if the filter
cannot decide the sign. The bound uses a tree of comparisons on finite
absolute differences. This preserves the maximum and leaves all
determinants and thresholds unchanged. No input or output layout,
insertion schedule, partition or worker budget changed.

A pilot that assembled the arrays at every call and simplified the
maxima gave mixed results. The retained implementation also moves
gathering for exact recovery out of the frequent path. The figures
below measure the combined change against the [preceding build](region_results.md).

## Paired comparisons

The [driver](../benchmarks/regions.py) used physical cores 10–13 on
socket 1. Within each pair both builds used the same set. Order
alternated and the starting core rotated every two pairs. Warm-up ran
once per build and configuration. The timer covers validation, pool
setup, construction including exact recovery, merge and retry work,
output materialization and pool teardown. File reads, unit preparation,
hashing and independent checks were outside timing. Python result
disposal was recorded separately with a maximum median of 2.12 ms.

Time columns show median elapsed and aggregate process CPU milliseconds.
Saving is the median of `1 − new/prior` within pairs. It can differ
from the reduction between the two displayed medians. Wins count
shorter new calls. The [raw measurements](evidence/predicates.jsonl)
include every elapsed, CPU and disposal time. Weighted cases use Å and
`(radii + 1.4) ** 2` in Å². Ordinary cases use nm.

| Input | Profile | Execution | Threads | Prior | New | Saving | Wins | CPU prior | CPU new |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | regular | cpu | 1 | 261.53 | 212.52 | 18.7% | 16/16 | 261.50 | 212.35 |
| QN | regular | cpu_spatial | 2 | 209.41 | 184.90 | 14.8% | 16/16 | 338.61 | 299.23 |
| QN | regular | cpu_spatial | 4 | 206.39 | 173.24 | 16.3% | 16/16 | 488.97 | 402.96 |
| IH | regular | cpu | 1 | 297.15 | 220.41 | 20.5% | 16/16 | 297.05 | 220.38 |
| IH | regular | cpu_spatial | 2 | 225.19 | 178.13 | 18.3% | 16/16 | 363.18 | 286.93 |
| IH | regular | cpu_spatial | 4 | 196.06 | 161.40 | 17.6% | 16/16 | 463.23 | 378.70 |
| 2HGR | regular | cpu | 1 | 137.79 | 113.65 | 18.2% | 16/16 | 137.79 | 113.62 |
| 2HGR | regular | cpu_spatial | 2 | 121.42 | 101.99 | 17.3% | 16/16 | 197.27 | 165.44 |
| 2HGR | regular | cpu_spatial | 4 | 117.93 | 99.99 | 16.6% | 16/16 | 257.44 | 213.34 |
| 5CNA | regular | cpu | 1 | 49.76 | 42.16 | 17.4% | 16/16 | 49.76 | 42.15 |
| 5CNA | regular | cpu_spatial | 2 | 48.13 | 42.90 | 9.8% | 12/16 | 71.27 | 64.04 |
| 5CNA | regular | cpu_spatial | 4 | 52.40 | 41.32 | 19.9% | 14/16 | 101.02 | 78.36 |
| QN | regular | cpu | 2 | 269.90 | 225.60 | 15.8% | 7/8 | 280.42 | 236.34 |
| QN | regular | cpu | 4 | 327.32 | 256.05 | 17.1% | 8/8 | 346.90 | 273.70 |
| QN | regular | cpu_dual | 2 | 254.05 | 213.87 | 16.5% | 7/8 | 364.45 | 297.39 |

For weighted QN, four spatial workers had the lowest median latency.
One core used about half the aggregate CPU time. On weighted 5CNA,
one core was within a millisecond of the four-worker median. Keep the
default at one core and select spatial execution explicitly when useful.

### Ordinary geometry

| Input | Profile | Execution | Threads | Prior | New | Saving | Wins | CPU prior | CPU new |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | minimal | cpu | 1 | 250.03 | 203.91 | 19.6% | 8/8 | 249.11 | 203.90 |
| QN | minimal | cpu_spatial | 2 | 195.19 | 158.12 | 19.6% | 7/8 | 307.30 | 253.20 |
| QN | minimal | cpu_spatial | 4 | 172.10 | 148.44 | 12.5% | 7/8 | 405.44 | 351.49 |
| QN | topology | cpu | 1 | 329.22 | 292.05 | 10.9% | 8/8 | 329.17 | 291.99 |
| QN | topology | cpu_spatial | 2 | 245.08 | 220.05 | 7.9% | 7/8 | 384.82 | 343.36 |
| QN | topology | cpu_spatial | 4 | 232.47 | 207.82 | 5.3% | 6/8 | 476.45 | 437.20 |
| 5CNA | minimal | cpu | 1 | 43.86 | 37.32 | 15.4% | 8/8 | 43.78 | 37.31 |
| 5CNA | minimal | cpu_spatial | 2 | 40.81 | 32.97 | 19.9% | 8/8 | 59.63 | 48.34 |
| 5CNA | minimal | cpu_spatial | 4 | 43.44 | 37.63 | 12.0% | 5/8 | 83.96 | 71.05 |
| 5CNA | topology | cpu | 1 | 61.43 | 53.99 | 15.3% | 8/8 | 61.41 | 53.96 |
| 5CNA | topology | cpu_spatial | 2 | 52.16 | 45.09 | 13.9% | 8/8 | 77.28 | 66.15 |
| 5CNA | topology | cpu_spatial | 4 | 56.97 | 51.80 | 9.5% | 7/8 | 103.31 | 91.73 |

### Peak memory

Each value is the median of [three fresh processes per build](evidence/predicates_resources.jsonl)
in MiB, including Python, imports and input arrays through return of the
weighted QN mesh. The peaks precede independent validation.

| QN route | Prior | New |
| --- | ---: | ---: |
| serial | 77.46 | 77.93 |
| spatial2 | 83.21 | 83.31 |
| spatial4 | 92.66 | 92.48 |

## Why examine the predicates

The [prior version with timers](evidence/predicates_profile.patch)
recorded a [diagnostic trace](evidence/predicates_profile.txt). Times
below are medians in ms of three runs after one warm-up. Sum each stage
over levels before taking the median. The preparation phase includes
cell classification and copies. Local includes the wait for all tasks.
Spread sums the longest minus shortest worker time at each level and
is contained within local time. It cannot be interpreted as recoverable
latency. Worker durations include scheduling effects.

| Input | Threads | Order | Common | Prepare | Local | Spread | Merge | Replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | 2 | 6.4 | 9.4 | 2.7 | 145.1 | 5.8 | 3.4 | 29.9 |
| QN | 4 | 4.4 | 9.5 | 5.2 | 108.5 | 43.7 | 5.5 | 54.5 |
| IH | 2 | 6.5 | 9.4 | 2.7 | 144.0 | 3.7 | 3.9 | 30.4 |
| IH | 4 | 4.1 | 9.1 | 4.7 | 95.5 | 37.9 | 4.9 | 52.6 |

Each trace begins with site count, threads and repetition, starting at
zero. Times are ns. Common and replay rows give elapsed time followed
by walk and cone durations and an unused field. Round rows give
preparation, local and merge time followed by each worker's walk, cone
and total time. Sum worker times and include common and replay to
estimate cumulative work. On QN with four workers, the median walk
total was 51.5 ms and cone construction took 128.0 ms. The remaining
243.1 ms included conflict tests, cavity traversal, boundary handling,
bookkeeping and instrumentation. The corresponding IH measurements were
47.3, 115.9 and 222.5 ms. Optimizing shared predicates reaches both local
work and serial replay. Only uninstrumented builds were used for the
paired results.

## Checks

The [source tests](../src/predicates.rs) include 256 sets of permuted
nonconsecutive indices with widely varying binary exponents. Each set
compares orientation, ordinary power and weighted power directly with
integer signs. Magnitude tests include signed zero, the input limits
and opposite extreme values. All 22 Rust tests passed in debug and
release. All 121 Python tests passed on the measured source build.
The [720 generated cases and eight saved controls](evidence/controls.jsonl)
and [six larger cases](evidence/spatial_large.jsonl) reproduced the
SciPy/Qhull and archived geometry checks through 40,000 sites.

For each schedule, every timed output matched its warm-up digest and
the corresponding prior output byte for byte, including oriented
rows, hidden sites and requested adjacency and tables. Independent
checks verified orientation, canonical cells and topology. Local IDs
can still differ across schedules. See the [output contract](profiles.md).

| Build | Native SHA-256 |
| --- | --- |
| Prior | `23c145875e52f2a87ca4b0a5b192990b7535b34384fa1ad15b3fd5cdf3049066` |
| Current | `766bcb595998c853ed2951d4ad5fb78b372a99eb04087c51c20be422e4dc6736` |
| Prior with timers | `838943cf5dbfb326dfffb102c9a856aa4b57153429700373df5b0a62426c3f19` |
| Installed CPython 3.14 | `caab1e66e2f6fe68157f1d89482cc4ac01b89363068b1a2e0ee95d6db8183eb1` |

A separate wheel was built from a clean source copy with its own Cargo
target using `python -m pip wheel --no-deps --no-build-isolation`.
Its SHA-256 was `16daf99f9bf427710b35a1280b4fdf241a50ba733b3be684de7e2bc6177b59ab`.
The isolated installation passed all 121 Python tests and repeated
the 734 geometry controls from outside the source tree. Timings above
use the source extension.

## Reproduction

Use the [evaluation setup](evaluation.md#build-and-identify-the-candidate)
and [local inputs](evaluation.md#correctness-controls), a fresh absolute
scratch path in `work`, one thread per math library and four available
physical cores on one socket. This run used Python 3.14.10, NumPy 2.5.5,
SciPy 1.18.1 and Rust 1.100.0. Check the [manifest](evidence/predicates.sha256)
and apply the [reverse patch](evidence/predicates_baseline.patch) to
disposable copies only. The [older benchmark drivers](evidence/predicates_drivers.patch)
are needed only for the preceding study.

```bash
oracle="$PWD/../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl"
mkdir "$work/predicate-study"
cp -R Cargo.toml Cargo.lock pyproject.toml README.md MANIFEST.in src python benchmarks tests devguide "$work/predicate-study/"
git -C "$work/predicate-study" apply "$PWD/devguide/evidence/links_baseline.patch" \
  "$PWD/devguide/evidence/links_drivers.patch"
git -C "$work/predicate-study" apply "$PWD/devguide/evidence/ties_baseline.patch" \
  "$PWD/devguide/evidence/ties_drivers.patch"
cd "$work/predicate-study"
grep -v '  src/spatial.rs$' devguide/evidence/predicates.sha256 | sha256sum -c -
for build in prior current profile; do
  root="$work/$build"
  mkdir "$root"
  cp -R Cargo.toml Cargo.lock src python "$root/"
  git -C "$root" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
  grep '  src/spatial.rs$' devguide/evidence/predicates.sha256 |
    (cd "$root" && sha256sum -c -)
  if [ "$build" != current ]; then
    git -C "$root" apply "$PWD/devguide/evidence/predicates_baseline.patch"
    grep -E '  (Cargo\.|src/|python/)' devguide/evidence/regions.sha256 |
      (cd "$root" && sha256sum -c -)
  fi
  if [ "$build" = profile ]; then
    git -C "$root" apply "$PWD/devguide/evidence/predicates_profile.patch"
  fi
  target="$work/target-$build"
  CARGO_TARGET_DIR="$target" cargo build --manifest-path "$root/Cargo.toml" \
    --locked --release --features python
  pkg="$work/lib-$build/tetrarex"
  mkdir -p "$pkg"
  cp "$root/python/tetrarex/__init__.py" "$pkg/"
  cp "$(find "$target" -path '*/release/libtetrarex.so')" "$pkg/_native.so"
  sha256sum "$pkg/_native.so"
done
export PYTHONPATH="$work/lib-current"
prior="$work/lib-prior/tetrarex"
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
cpus=10-13
taskset -c "$cpus" python benchmarks/oracles.py --spatial 2 4 --two-cpu --seeds 360 \
  --oracle "$oracle" \
  --case QN "$b" --case IH "$ih" --case 2HGR "$hgr" --case 5CNA "$a" \
  > "$work/controls.jsonl"
cmp "$work/controls.jsonl" devguide/evidence/controls.jsonl
taskset -c "$cpus" python benchmarks/oracles.py --spatial 2 4 --spatial-limits \
  > "$work/large.jsonl"
cmp "$work/large.jsonl" devguide/evidence/spatial_large.jsonl
compare_predicates() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py \
    --identical --baseline "$prior" "$@"
}
for packet in "$b" "$ih" "$hgr" "$a"; do
  compare_predicates "$packet" --threads 1 2 4 --rounds 16
done
compare_predicates "$b" --execution cpu --threads 2 4
compare_predicates "$b" --execution cpu_dual --threads 2
for packet in "$b" "$a"; do
  compare_predicates "$packet" --threads 1 2 4 --profiles minimal topology
done
for mode in serial spatial2 spatial4; do
  for build in prior current current prior prior current; do
    PYTHONPATH="$work/lib-$build" nice -n 10 taskset -c "$cpus" python \
      benchmarks/spatial.py "$b" --profiles regular --peak "$mode"
  done
done
```

For the diagnostic trace, use the prior build with the timing patch in
its own target. Run separately from the uninstrumented benchmarks.

```bash
PYTHONPATH="$work/lib-profile:benchmarks" nice -n 10 taskset -c "$cpus" \
  python - "$b" "$ih" "$hgr" "$a" 2>"$work/profile.txt" <<'PY'
import json
import sys
from pathlib import Path
import tetrarex as trx
from two_cpu import digest, read

records = [json.loads(line) for line in
           Path("devguide/evidence/regions.jsonl").read_text().splitlines()]
for path in sys.argv[1:]:
    p, r = read(path)
    w = (r + 1.4) ** 2
    for n in (2, 4):
        expected = next(x["output"]["current"] for x in records
                        if x["profile"] == "regular" and x["threads"] == n
                        and x["sites"] == len(p))
        for i in range(4):
            print("case", len(p), n, i, file=sys.stderr, flush=True)
            mesh = trx.triangulate(p, weights=w, threads=n, execution="cpu_spatial")
            assert digest(mesh.simplices, mesh.hidden) == expected
            del mesh
PY
```
