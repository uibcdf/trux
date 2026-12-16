# Spatial partitions and mesh copies

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

**The clearest latency gain was on 5CNA.** With four workers its
weighted median fell by 10.9% and the new constructor won 15 of 16
pairs. The same request took 6.1% longer on IH and 1.5% longer on QN.
Peak memory on QN fell with both worker counts. Keep `cpu_spatial`
experimental and the one-core default unchanged. These measurements
cover TetraRex alone. No automatic selection or consumer change follows.

To compare these results with the next revision, see the
[indexed predicate measurements](predicate_results.md).

## Paired latency and CPU cost

The [driver](../benchmarks/regions.py) compares the [previous spatial
constructor](spatial_results.md) with the [new implementation](design.md#spatial-construction).
Each pair uses the same affinity. Each build goes first equally often
on each CPU set. After one warm-up per build, the process rotated its
starting core every two pairs on physical cores 10–13 of socket 1.
Four workers always had all four cores. The single-core controls use
`execution="cpu"`. All other rows use `execution="cpu_spatial"`.

Elapsed and aggregate process CPU columns give medians in milliseconds.
Saving is `1 − median(new)/median(prior)`. Paired is the median of
`1 − new/prior` within pairs. Negative percentages mean longer times.
Wins count pairs with a shorter new call. See the [individual samples](evidence/regions.jsonl).

| Case | Profile | Workers | Prior | New | Saving | Paired | Wins | CPU prior | CPU new |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | regular | 1 | 277.19 | 280.79 | -1.3% | -3.2% | 5/16 | 277.18 | 280.60 |
| QN | regular | 2 | 215.28 | 213.82 | 0.7% | -0.9% | 7/16 | 343.35 | 350.21 |
| QN | regular | 4 | 198.51 | 201.57 | -1.5% | -2.3% | 4/16 | 439.82 | 471.48 |
| IH | regular | 2 | 208.70 | 214.43 | -2.7% | -3.1% | 5/16 | 332.43 | 350.83 |
| IH | regular | 4 | 184.96 | 196.25 | -6.1% | -6.1% | 5/16 | 423.48 | 465.68 |
| 5CNA | regular | 1 | 51.06 | 55.09 | -7.9% | -3.2% | 2/16 | 51.05 | 55.08 |
| 5CNA | regular | 2 | 50.99 | 49.20 | 3.5% | 4.4% | 10/16 | 73.70 | 75.06 |
| 5CNA | regular | 4 | 54.33 | 48.43 | 10.9% | 8.6% | 15/16 | 91.18 | 94.59 |
| 2HGR | regular | 2 | 123.50 | 120.26 | 2.6% | 3.1% | 12/16 | 194.26 | 194.22 |
| 2HGR | regular | 4 | 121.42 | 118.86 | 2.1% | 0.7% | 10/16 | 240.78 | 260.40 |
| QN | minimal | 2 | 194.26 | 186.56 | 4.0% | 6.2% | 6/8 | 300.82 | 302.88 |
| QN | minimal | 4 | 182.28 | 179.47 | 1.5% | -0.2% | 4/8 | 398.37 | 426.83 |
| QN | topology | 2 | 267.03 | 257.04 | 3.7% | 0.4% | 4/8 | 430.16 | 403.80 |
| QN | topology | 4 | 242.29 | 237.47 | 2.0% | 1.9% | 7/8 | 495.50 | 509.69 |
| 5CNA | minimal | 2 | 52.56 | 47.18 | 10.2% | 7.2% | 6/8 | 75.82 | 67.49 |
| 5CNA | minimal | 4 | 48.80 | 46.64 | 4.4% | 5.1% | 6/8 | 81.17 | 89.73 |
| 5CNA | topology | 2 | 57.73 | 54.02 | 6.4% | 9.6% | 7/8 | 84.62 | 81.53 |
| 5CNA | topology | 4 | 64.61 | 59.01 | 8.7% | 9.6% | 7/8 | 101.41 | 105.89 |

Timing includes input validation, worker setup, scheduling, copies,
exact recovery, local insertions, merge, retries, array materialization
and worker teardown. Input loading, unit preparation, checks and hashes
were outside timing. Result disposal was recorded separately and reached
a maximum median of 3.56 ms. Ordinary points used nm. The weighted
packets used Å and `(radii + 1.4) ** 2` in Å².

On this shared host even the serial controls with unchanged algorithms
showed a 3.2% paired slowdown. Small differences, especially where the
two percentages disagree in sign, warrant a repeat. On QN and IH with
four workers, aggregate CPU time increased by 7.2% and 10.0% for the
weighted request. The reduced number of retries alone cannot predict
latency. Measure worker imbalance, classification, walks and time spent
waiting at barriers separately before attributing the cost.

## Copies and peak memory

Region zero now uses the destination while its peers reuse private
allocations between levels. This removes one full prefix copy at each
level, from two to one for two workers and from four to three for four
workers. The number of cells in a prefix can change with insertion
order. The [memory runs](evidence/regions_resources.jsonl) measured
the process peak through return of QN regular arrays, before validation.
Each entry is the median of four fresh processes per build in MiB and
includes the interpreter, imports and prepared input.

| Mode | Prior | New | Saved |
| --- | ---: | ---: | ---: |
| spatial2 | 89.23 | 83.24 | 5.98 |
| spatial4 | 97.72 | 92.63 | 5.09 |

## Deferred insertions

The [instrumented copy](evidence/regions_counts.patch) logged [one row
per level](evidence/regions_counts.jsonl). Sum `plans` and `deferred`
over all workers and levels for each input, geometry and worker count.
The prefix field counts cell slots before each round. Scheduled sites
exclude the seed and serial prefix. Reductions are relative to the
[previous deferral counts](evidence/spatial_counts.jsonl).

| Case | Geometry | Scheduled | Prior 2 | New 2 | Reduction | Prior 4 | New 4 | Reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | regular | 35058 | 3360 | 2651 | 21.1% | 6281 | 4965 | 21.0% |
| QN | ordinary | 35058 | 3381 | 2625 | 22.4% | 6315 | 4951 | 21.6% |
| IH | regular | 34914 | 3372 | 2705 | 19.8% | 6155 | 4849 | 21.2% |
| IH | ordinary | 34914 | 3397 | 2702 | 20.5% | 6157 | 4840 | 21.4% |
| 2HGR | regular | 18017 | 2263 | 1796 | 20.6% | 4989 | 3537 | 29.1% |
| 2HGR | ordinary | 18017 | 2277 | 1807 | 20.6% | 4985 | 3539 | 29.0% |
| 5CNA | regular | 6324 | 1597 | 957 | 40.1% | 2901 | 1685 | 41.9% |
| 5CNA | ordinary | 6324 | 1597 | 964 | 39.6% | 2908 | 1696 | 41.7% |

Across the four weighted inputs, retries fell from 10,592 to 8,109 on
two workers and from 20,326 to 15,036 on four. A retry repeats a search
on the merged mesh. Ownership checks still precede any topology write.

## Numerical controls

Both worker counts reproduced the [720 generated and eight saved
controls](evidence/controls.jsonl) and [six larger comparisons](evidence/spatial_large.jsonl)
up to 40,000 sites. These use SciPy/Qhull Delaunay, lifted lower facets
and saved OpenCASTp digests. All 20 Rust tests and 121 Python tests
passed on source builds. The timing driver checked every result against
the full output digest for its build and route. Regular arrays including
hidden sites agreed byte for byte. Ordinary meshes may differ in row
order, positive vertex permutations and local IDs. Warm-up checks cover
canonical cells, orientation and, for topology, independent adjacency,
reciprocal slots, faces and edges. Intermediate ties can depend on the
order of insertion. Exact predicates and rejection rules are unchanged.

The source builds are identified by their native SHA-256 digests below.
The instrumented build was used only to count work. Installed-package,
GPU, hybrid and full consumer measurements remain separate evaluations.

| Build | Native SHA-256 |
| --- | --- |
| Prior | `7fec9946e884eacbe2c9cbf354e8e7ccc85dbca5284d3e4de2d88962c421a718` |
| New | `23c145875e52f2a87ca4b0a5b192990b7535b34384fa1ad15b3fd5cdf3049066` |
| Instrumented | `f3aa193acbf52cafc5112b2d2aa99e392ecf2b77897690a06b9f128cb4a45545` |

## Reproduction

Use the [build environment](evaluation.md#build-and-identify-the-candidate)
and [local inputs](evaluation.md#correctness-controls). Select a new
absolute scratch directory in `work`. This run used Python 3.14.10,
NumPy 2.5.5, SciPy 1.18.1 and Rust 1.100.0. Use four available physical
cores on one socket. The [manifest](evidence/regions.sha256) identifies
the timed sources, drivers and evidence. The [reverse patch](evidence/regions_baseline.patch)
restores the previous spatial constructor. Apply it only to a copy.

```bash
oracle="$PWD/../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl"
mkdir "$work/region-study"
cp -R Cargo.toml Cargo.lock pyproject.toml README.md src python benchmarks tests devguide "$work/region-study/"
git -C "$work/region-study" apply "$PWD/devguide/evidence/links_baseline.patch" \
  "$PWD/devguide/evidence/links_drivers.patch"
git -C "$work/region-study" apply "$PWD/devguide/evidence/ties_baseline.patch" \
  "$PWD/devguide/evidence/ties_drivers.patch"
git -C "$work/region-study" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
git -C "$work/region-study" apply "$PWD/devguide/evidence/predicates_baseline.patch" \
  "$PWD/devguide/evidence/predicates_drivers.patch"
cd "$work/region-study"
sha256sum -c devguide/evidence/regions.sha256
for build in prior current counter; do
  root="$work/$build"
  mkdir "$root"
  cp -R Cargo.toml Cargo.lock src python "$root/"
  if [ "$build" = prior ]; then
    git -C "$root" apply "$PWD/devguide/evidence/regions_baseline.patch"
    grep -E '  (Cargo\.|src/|python/)' devguide/evidence/spatial.sha256 |
      (cd "$root" && sha256sum -c -)
  elif [ "$build" = counter ]; then
    git -C "$root" apply "$PWD/devguide/evidence/regions_counts.patch"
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
for packet in "$b" "$ih" "$a" "$hgr"; do
  threads=(2 4)
  if [ "$packet" = "$b" ] || [ "$packet" = "$a" ]; then
    threads=(1 2 4)
  fi
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$packet" \
    --baseline "$prior" --profiles regular --threads "${threads[@]}" --rounds 16
done
for packet in "$b" "$a"; do
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py "$packet" \
    --baseline "$prior" --profiles minimal topology
done
for route in spatial2 spatial4; do
  for build in prior current current prior prior current current prior; do
    PYTHONPATH="$work/lib-$build" nice -n 10 taskset -c "$cpus" \
      python benchmarks/spatial.py "$b" --profiles regular --peak "$route"
  done
done
for packet in "$b" "$ih" "$hgr" "$a"; do
  for n in 2 4; do
    for profile in minimal regular; do
      PYTHONPATH="$work/lib-counter" taskset -c "$cpus" python benchmarks/spatial.py \
        "$packet" --peak "spatial$n" --profiles "$profile" >/dev/null
    done
  done
done 2>"$work/counts.jsonl"
cmp "$work/counts.jsonl" devguide/evidence/regions_counts.jsonl
```
