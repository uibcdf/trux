# Spatial construction on two and four CPU workers

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

**For the large QN and IH meshes, try four workers when elapsed time
matters.** Two can be a better fit for smaller inputs and shared hosts.
Keep one core as the default. This experiment measures one TetraRex
construction from prepared NumPy arrays. Consumer analysis, trajectory
throughput, GPU execution and hybrid execution are separate questions.

For the subsequent changes in copying and partitioning, see the
[region comparison](region_results.md).

## Seven scheduling choices

Each line reports median elapsed milliseconds over seven rounds.
The [driver](../benchmarks/spatial.py) ran the previous one-core
build, the current one-core build, general execution on two workers,
the dedicated two-worker orientation schedule, general execution on
four workers and both [spatial schedules](design.md#spatial-construction).
It rotated call order by three positions after each round so every route
occupied each position once. One warm-up per route preceded measurement.
The parent selected the first one, two or four CPUs of 16–19 on socket 1
before timing. All four are separate physical cores.

| Input | Request | Prior | Serial | General 2 | Dual | General 4 | Spatial 2 | Spatial 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | regular | 317.20 | 280.54 | 326.27 | 262.28 | 285.62 | 214.24 | 183.45 |
| QN | minimal | 254.69 | 234.13 | 300.03 | 225.42 | 279.88 | 195.20 | 180.28 |
| QN | connectivity | 260.36 | 240.72 | 267.77 | 230.60 | 274.83 | 170.86 | 171.55 |
| QN | topology | 343.57 | 323.81 | 376.90 | 332.79 | 341.78 | 259.43 | 253.66 |
| 5CNA | regular | 73.34 | 62.52 | 65.60 | 59.48 | 63.17 | 53.08 | 52.10 |
| 5CNA | minimal | 70.58 | 57.47 | 58.96 | 52.28 | 58.05 | 48.97 | 50.99 |
| 5CNA | topology | 60.54 | 57.15 | 75.22 | 67.88 | 72.34 | 54.57 | 61.31 |
| IH | regular | 342.10 | 267.18 | 288.55 | 272.23 | 269.00 | 219.84 | 170.10 |
| IH | topology | 349.80 | 323.34 | 391.58 | 332.49 | 337.02 | 250.83 | 233.58 |
| 2HGR | regular | 180.64 | 173.61 | 173.10 | 139.19 | 169.76 | 116.58 | 132.10 |
| 2HGR | topology | 188.06 | 177.05 | 228.95 | 192.45 | 219.14 | 143.36 | 167.53 |

Both spatial routes beat the current one-core call in all 28 rounds
across QN's four requests. The QN connectivity medians were less than
one millisecond apart between two and four spatial workers. On 2HGR,
two spatial workers had lower medians than four for both requests.
For 5CNA topology, four spatial workers took longer than serial in all
seven rounds. The [raw measurements](evidence/spatial.jsonl) show
substantial variation on this shared host. The single-core algorithms
are unchanged in intent. These numbers do not establish a general
serial speedup.

## Weighted affinity control

The [second comparison](../benchmarks/spatial_affinity.py) used
16 weighted rounds after warm-up. Every serial core and adjacent pair
of cores, including the wrap from 19 to 16, was used once per order.
Four workers always had all four CPUs. Each route occupied each position
four times. The best single-core column takes the lowest of eight
medians, one per core per serial build, each with only four samples.
The remaining timing columns use all 16 calls in milliseconds. Wins
count rounds faster than current serial in the [repeat](evidence/spatial_affinity.jsonl).

| Input | Prior | Serial | Best single core | Spatial 2 | Spatial 4 | Wins 2 | Wins 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | 258.79 | 243.38 | 240.36 | 211.79 | 176.45 | 16/16 | 16/16 |
| IH | 240.48 | 239.55 | 238.90 | 207.08 | 166.29 | 16/16 | 16/16 |
| 2HGR | 174.62 | 163.28 | 144.22 | 118.09 | 112.80 | 13/16 | 16/16 |
| 5CNA | 64.07 | 62.77 | 45.70 | 50.04 | 50.25 | 14/16 | 12/16 |

The QN and IH four-worker medians were 26.6% and 30.4% below the
best single-core medians. Total CPU time increased from 243.37 to
401.43 ms on QN and from 239.43 to 388.53 ms on IH. On 2HGR the
two- and four-worker ranking reversed between experiments. On 5CNA
the fastest single-core median was lower than either spatial median.
The choice is sensitive to both placement and geometry.

## Work and memory

The first experiment included validation of prepared input, pool setup,
spatial partitioning, snapshots, exact predicate recovery, merging,
deferred work and materialization. File reads, unit preparation, hashing
and independent checks were outside the clock. Each call returned all
requested arrays and released its worker pool. The driver timed Python
result disposal separately. The largest median release time across
these requests was 3.72 ms. The tables below report median aggregate
process CPU milliseconds and peak process memory, respectively.

| Input | Request | Serial | Spatial 2 | Spatial 4 |
| --- | --- | ---: | ---: | ---: |
| QN | regular | 280.50 | 331.92 | 417.99 |
| QN | minimal | 234.10 | 314.57 | 407.64 |
| QN | connectivity | 240.65 | 279.89 | 381.26 |
| QN | topology | 323.81 | 418.20 | 522.70 |
| 5CNA | regular | 62.50 | 77.11 | 89.51 |
| 5CNA | minimal | 57.45 | 69.28 | 82.32 |
| 5CNA | topology | 57.12 | 77.50 | 98.28 |
| IH | regular | 267.18 | 338.48 | 394.78 |
| IH | topology | 323.32 | 402.89 | 476.67 |
| 2HGR | regular | 173.59 | 182.30 | 269.65 |
| 2HGR | topology | 177.03 | 223.90 | 295.08 |

Peak RSS in MiB through return of QN arrays includes the Python
interpreter, SciPy imports and input arrays. Each entry is the median
of [three fresh processes](evidence/spatial_resources.jsonl).
The peak was sampled before independent validation. Compare memory
within this driver because imported libraries differ across studies.

| QN request | Serial | Spatial 2 | Spatial 4 |
| --- | ---: | ---: | ---: |
| regular | 77.75 | 89.20 | 98.05 |
| topology | 106.76 | 108.53 | 111.38 |

## Deferred insertions

Each worker needs exclusive access to all cells of a cavity and its
immediate neighbors. A [separate counting build](evidence/spatial_counts.patch)
recorded the [plans and deferrals](evidence/spatial_counts.jsonl) for
each region and level. The four seed vertices are excluded. Each row
counts sites in the common prefix, then sites scheduled across regions.
Percentages are relative to scheduled sites. A deferral repeats the
search on the merged mesh. Exact numerical errors still reject the call.

| Input | Geometry | Prefix | Scheduled | Deferred 2 | Share 2 | Deferred 4 | Share 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | ordinary | 1131 | 35058 | 3381 | 9.6% | 6315 | 18.0% |
| QN | regular | 1131 | 35058 | 3360 | 9.6% | 6281 | 17.9% |
| IH | ordinary | 1127 | 34914 | 3397 | 9.7% | 6157 | 17.6% |
| IH | regular | 1127 | 34914 | 3372 | 9.7% | 6155 | 17.6% |
| 2HGR | ordinary | 1202 | 18017 | 2277 | 12.6% | 4985 | 27.7% |
| 2HGR | regular | 1202 | 18017 | 2263 | 12.6% | 4989 | 27.7% |
| 5CNA | ordinary | 904 | 6324 | 1597 | 25.3% | 2908 | 46.0% |
| 5CNA | regular | 904 | 6324 | 1597 | 25.3% | 2901 | 45.9% |

More partitions can move a substantial share of construction back to
the common pass. In particular, about 46% of 5CNA sites scheduled
on four workers were deferred. Copying the common mesh and scanning
it for the merge also cost CPU and memory. The next experiment should
measure how much of this cost can be avoided by copying a smaller
working set while retaining the same ownership checks.

## Correctness and scope

The [oracle driver](../benchmarks/oracles.py) reran 360 generated
clouds in ordinary and weighted mode against SciPy/Qhull. Both spatial
schedules matched all 720 triangulations and all eight
[saved controls](evidence/controls.jsonl) for QN, IH, 2HGR and 5CNA.
The [six larger comparisons](evidence/spatial_large.jsonl) included
coplanar hull sites, an elongated cloud and 40,000 sites. Both spatial
routes and serial construction matched independent Delaunay and
lifted-hull results on each cloud.

Ordinary coordinates used nm and regular requests used Å and
`(radii + 1.4) ** 2` in Å² on those four inputs. Geometry and input
digests matched the prior controls. All timed outputs were stable within
each route. Weighted output was identical across routes, including
hidden indices. The orientation schedule and general CPU routes also
matched previous output numbering.

Ordinary spatial rows can have different positive orientations and
numbering. Checks compared canonical tetrahedra, verified orientation
on the benchmark inputs and reconstructed adjacency, reciprocal slots,
unique faces and edges for each distinct requested topology. The tests
also cover explicit weighted layouts, interpolation on cell interiors,
rejected ties, hidden sites, small inputs, pool limits, free-list reuse
and rollback at a partition boundary. A different insertion order may
encounter different intermediate ties. See the [output contract](profiles.md#spatial-construction-of-one-mesh).

All 18 Rust tests and 121 Python tests passed. A separate CPython 3.14
wheel built in a fresh target also passed all 121 Python tests outside
the source tree. Source and installed extensions have distinct identities.
The timed source, prior source, counting and installed extension SHA-256
values, in that order, are

```text
7fec9946e884eacbe2c9cbf354e8e7ccc85dbca5284d3e4de2d88962c421a718
6fc9ae17dcf069258b71b77c0941fdfe157338af0280276b79ae96dbaa5f0b08
24944c88b8d38b7803cb208362f35dced659c28347b053db503ae284590b8ce6
f5563dbb4c793f06b2ac6375f210fc7d575ab9a8b1b7e5cc65cfabf76fd25a06
```

## Reproduction

Use a fresh absolute scratch directory in `work` with the
[evaluation environment](evaluation.md#build-and-identify-the-candidate),
one thread for other math libraries, and `a`, `b`, `inputs` and `chains`
from the [local inputs](evaluation.md#correctness-controls).
The experiment used Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1 and
Rust 1.100.0. Select four available physical cores on one socket.
Restore this study's constructor with the [dispatch](evidence/dispatch_baseline.patch),
[predicate](evidence/predicates_baseline.patch) and [region](evidence/regions_baseline.patch) patches
and verify its [source checksums](evidence/spatial.sha256) before building.
Apply the [prior source patch](evidence/spatial_baseline.patch) and
counter instrumentation only in the respective disposable copies.

```bash
for build in prior counter current; do
  root="$work/$build"
  mkdir "$root"
  cp -R Cargo.toml Cargo.lock src python "$root/"
  git -C "$root" apply "$PWD/devguide/evidence/links_baseline.patch"
  git -C "$root" apply "$PWD/devguide/evidence/ties_baseline.patch"
  git -C "$root" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
  git -C "$root" apply "$PWD/devguide/evidence/predicates_baseline.patch"
  git -C "$root" apply "$PWD/devguide/evidence/regions_baseline.patch"
  grep -E '  (Cargo\.|src/|python/)' devguide/evidence/spatial.sha256 |
    (cd "$root" && sha256sum -c -)
  if [ "$build" = prior ]; then
    git -C "$root" apply "$PWD/devguide/evidence/spatial_baseline.patch"
    grep -E '  (Cargo\.|src/|python/)' devguide/evidence/two_cpu.sha256 |
      (cd "$root" && sha256sum -c -)
  elif [ "$build" = counter ]; then
    git -C "$root" apply "$PWD/devguide/evidence/spatial_counts.patch"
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
cpus=16-19
taskset -c "$cpus" python benchmarks/oracles.py --spatial 2 4 --spatial-limits
taskset -c "$cpus" python benchmarks/oracles.py --spatial 2 4 --two-cpu --seeds 360 \
  --oracle ../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl \
  --case QN "$b" --case IH "$ih" --case 2HGR "$hgr" --case 5CNA "$a"
taskset -c "$cpus" python benchmarks/spatial.py "$b" --baseline "$prior" \
  --profiles regular minimal connectivity topology
taskset -c "$cpus" python benchmarks/spatial.py "$a" --baseline "$prior" \
  --profiles regular minimal topology
for packet in "$ih" "$hgr"; do
  taskset -c "$cpus" python benchmarks/spatial.py "$packet" --baseline "$prior" \
    --profiles regular topology
done
taskset -c "$cpus" python benchmarks/spatial_affinity.py "$b" "$ih" "$hgr" "$a" \
  --baseline "$prior"
for profile in regular topology; do
  for route in serial spatial2 spatial4 spatial2 spatial4 serial spatial4 serial spatial2; do
    taskset -c "$cpus" python benchmarks/spatial.py "$b" --peak "$route" --profiles "$profile"
  done
done
for packet in "$b" "$ih" "$hgr" "$a"; do
  for n in 2 4; do
    for profile in minimal regular; do
      PYTHONPATH="$work/lib-counter" taskset -c "$cpus" python benchmarks/spatial.py \
        "$packet" --peak "spatial$n" --profiles "$profile" >/dev/null
    done
  done
done
```

The counter build writes one JSON record per spatial level to standard
error. Use the uninstrumented build for every timing and memory sample.
