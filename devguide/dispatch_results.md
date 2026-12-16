# Priority for independent spatial tasks

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

**IH and 2HGR benefited most consistently on four workers.** The median
paired saving for weighted IH was 3.6% on the first CPU set and 5.1%
on the second. QN was close to even. With four workers on 5CNA the
new order lost slightly in both weighted comparisons and in both
ordinary topology comparisons. Keep `cpu_spatial` experimental. These
results cover one mesh on a shared host and do not change the default.

## Work and placement

The [previous build](predicate_results.md) submitted region zero first.
After the first level the [new policy](design.md#spatial-construction)
offers the region with the most local completions first. The count uses
the lengths of existing plans and deferred lists. The implementation
restores region order before selecting errors, merging and replaying
sites. No timers, core affinity settings or extra passes over the
geometry enter production. We also tried alignment of worker records
and overlapping orientation checks during replay. The short pilots
gave mixed results and the latter increased aggregate CPU cost.

The table gives total local power tests per region, the first region
submitted at each level and the median timing spread in ms. For each
run sum the longest minus shortest region duration at each level.
This spread includes scheduling effects and does not equal recoverable
latency. For QN, region 3 performed 9.7% more tests than region 0. With
the former order, their median cumulative durations were 93.5 and
56.2 ms respectively. With priority they were 70.4 and 76.1 ms. Which
task runs first matters even for a fixed workload. The samples cannot
isolate CPU frequency, caching or other host effects.

| Case | Region 0 | Region 1 | Region 2 | Region 3 | First per level | Prior spread | New spread |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| QN | 310259 | 326118 | 314152 | 340334 | 0 3 3 3 3 | 32.23 | 28.75 |
| IH | 307194 | 320371 | 314052 | 341611 | 0 3 3 3 3 | 43.92 | 21.29 |
| 2HGR | 145258 | 160457 | 152185 | 161005 | 0 1 3 3 | 25.02 | 9.77 |
| 5CNA | 50188 | 51032 | 50657 | 50367 | 0 3 1 | 3.89 | 4.44 |

Two instrumented copies ran in prior, current, current, prior order.
Each process made five calls per weighted case on four workers. Drop
the first per case for timing. The [trace driver](../benchmarks/dispatch_trace.py)
checks every region's work against the first trace. All counts matched.
In the [compact logs](evidence/dispatch_workers.jsonl) entries are ordered
by level then region. Work columns give planned and deferred sites,
walk cells, flood visits after ownership and duplicate checks, power
tests and cone cells. Task columns give the Rayon worker, CPU at start
and end, start offset and duration in ns. Endpoint samples cannot
detect every migration.

## Uninstrumented comparisons

The [comparison driver](../benchmarks/regions.py) alternated both builds
on the same cores after a warm-up per configuration. Two-worker pairs
rotate the starting core every two rounds. Each call starts with
prepared arrays and includes validation, worker setup and teardown,
partitioning, exact recovery, merging, retries and output construction.
Input preparation, hashing and independent checks are outside timing.
Result disposal was timed separately with a maximum median of 1.40 ms.
Weighted inputs use Å and `(radii + 1.4) ** 2` in Å². Ordinary inputs
use nm.

Columns show elapsed and aggregate CPU medians in ms. Saving is the
median of `1 − new/prior` within pairs and can differ in sign from
a comparison of the two elapsed medians. Wins count shorter new calls.
The [first run](evidence/dispatch.jsonl) used cores 10–13.

| Case | Profile | Workers | Prior | New | Saving | Wins | CPU prior | CPU new |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QN | regular | 2 | 185.61 | 183.94 | 0.6% | 13/24 | 297.54 | 300.17 |
| QN | regular | 4 | 180.30 | 175.89 | 0.9% | 14/24 | 393.95 | 404.63 |
| IH | regular | 2 | 224.33 | 207.33 | 3.2% | 19/24 | 305.28 | 296.22 |
| IH | regular | 4 | 201.23 | 194.17 | 3.6% | 19/24 | 378.33 | 374.20 |
| 2HGR | regular | 2 | 108.04 | 104.32 | 0.9% | 9/16 | 168.56 | 168.64 |
| 2HGR | regular | 4 | 109.51 | 97.78 | 7.5% | 12/16 | 221.67 | 214.31 |
| 5CNA | regular | 2 | 50.71 | 43.01 | 14.2% | 12/16 | 75.57 | 64.88 |
| 5CNA | regular | 4 | 45.32 | 44.79 | -0.5% | 8/16 | 85.99 | 86.99 |
| QN | minimal | 2 | 201.32 | 160.84 | 3.2% | 7/8 | 251.69 | 248.04 |
| QN | minimal | 4 | 174.96 | 164.92 | 4.4% | 8/8 | 363.99 | 354.21 |
| QN | topology | 2 | 246.80 | 247.43 | 1.3% | 4/8 | 397.42 | 384.36 |
| QN | topology | 4 | 256.76 | 232.52 | 8.1% | 7/8 | 499.50 | 491.43 |
| 5CNA | minimal | 2 | 40.55 | 37.96 | 3.8% | 7/8 | 57.91 | 57.70 |
| 5CNA | minimal | 4 | 49.41 | 41.37 | 9.6% | 8/8 | 91.53 | 77.84 |
| 5CNA | topology | 2 | 65.33 | 52.93 | 3.5% | 8/8 | 80.88 | 75.49 |
| 5CNA | topology | 4 | 61.74 | 67.67 | -6.4% | 3/8 | 99.64 | 114.34 |

The [repeat](evidence/dispatch_repeat.jsonl) used cores 12–15 at a
different time. The CPU sets overlap and host load varied. For QN
on four workers the new weighted median was lower in both runs, but
the second run won only seven of sixteen pairs. Aggregate CPU work
also increased on QN. Treat the small differences cautiously.

| Case | Profile | Workers | Prior | New | Saving | Wins | CPU prior | CPU new |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | topology | 4 | 50.66 | 51.78 | -1.3% | 15/32 | 90.03 | 92.80 |
| 5CNA | regular | 4 | 43.07 | 42.96 | -1.2% | 12/32 | 79.07 | 79.63 |
| IH | regular | 4 | 172.28 | 166.29 | 5.1% | 10/16 | 401.53 | 389.92 |
| QN | regular | 4 | 193.29 | 183.68 | -0.3% | 7/16 | 369.57 | 373.60 |
| 2HGR | regular | 4 | 103.67 | 104.71 | 4.7% | 15/24 | 220.82 | 222.38 |
| 5CNA | regular | 2 | 47.43 | 41.93 | 3.0% | 15/24 | 67.46 | 63.66 |

Peak RSS in MiB through return of QN regular arrays includes interpreter
and inputs. Each median uses [three fresh processes](evidence/dispatch_resources.jsonl)
per build and route before independent checks.

| Route | Prior | New |
| --- | ---: | ---: |
| spatial2 | 83.25 | 83.38 |
| spatial4 | 92.72 | 92.76 |

## Validation

All 24 Rust tests passed in debug and release, including stable ties
between workloads and restored deferral order for every possible lead.
All 121 Python tests passed. Both spatial worker counts reproduced the
[720 generated and eight saved controls](evidence/controls.jsonl) and
[six larger controls](evidence/spatial_large.jsonl). Every timed output
matched the previous build byte for byte for the same schedule and
request, including oriented topology. This was a source iteration.

| Build | Native SHA-256 |
| --- | --- |
| Prior | `766bcb595998c853ed2951d4ad5fb78b372a99eb04087c51c20be422e4dc6736` |
| Current | `1ce9aa20f9c4294d7de285542178a730a500491518449cff3a8f300abc0a937e` |
| Prior trace | `13e8d58a735a8efa672c71d80f03e6982c4d7389b8a50ef392b8cbe346bdc987` |
| Current trace | `f5fc6e61ea9ffbb8d8aeab57e3807aa46a5d7dc4010d7b2c26a9376fcf79e1f6` |

## Reproduction

Use the [build environment](evaluation.md#build-and-identify-the-candidate)
and [local fixtures](evaluation.md#correctness-controls) on Linux.
Select a new absolute scratch directory in `work`. Check the
[manifest](evidence/dispatch.sha256) first. The [baseline](evidence/dispatch_baseline.patch)
and two instrumented versions belong in separate disposable copies.

```bash
oracle="$PWD/../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl"
mkdir "$work/dispatch-study"
cp -R Cargo.toml Cargo.lock pyproject.toml README.md MANIFEST.in src python benchmarks tests devguide "$work/dispatch-study/"
git -C "$work/dispatch-study" apply "$PWD/devguide/evidence/links_baseline.patch" \
  "$PWD/devguide/evidence/links_drivers.patch"
git -C "$work/dispatch-study" apply "$PWD/devguide/evidence/ties_baseline.patch" \
  "$PWD/devguide/evidence/ties_drivers.patch"
cd "$work/dispatch-study"
sha256sum -c devguide/evidence/dispatch.sha256
for build in prior current prior_trace current_trace; do
  root="$work/$build"
  mkdir "$root"
  cp -R Cargo.toml Cargo.lock src python "$root/"
  case "$build" in
    prior*) git -C "$root" apply "$PWD/devguide/evidence/dispatch_baseline.patch" ;;
  esac
  case "$build" in
    *_trace) git -C "$root" apply "$PWD/devguide/evidence/dispatch_${build}.patch" ;;
  esac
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
ih="$chains/8glv-IH-input.npz"
hgr="$inputs/2hgr-input.npz"
cpus=10-13
taskset -c "$cpus" python benchmarks/oracles.py --spatial 2 4 --two-cpu --seeds 360 \
  --oracle "$oracle" \
  --case QN "$b" --case IH "$ih" --case 2HGR "$hgr" --case 5CNA "$a"
taskset -c "$cpus" python benchmarks/oracles.py --spatial 2 4 --spatial-limits
i=0
for build in prior_trace current_trace current_trace prior_trace; do
  i=$((i+1))
  PYTHONPATH="$work/lib-$build" nice -n 10 taskset -c "$cpus" python \
    benchmarks/dispatch_trace.py "$b" "$ih" "$hgr" "$a" 2>"$work/log$i"
done
python benchmarks/dispatch_trace.py --compare "$work"/log{1,2,3,4}
compare_dispatch() {
  nice -n 10 taskset -c "$cpus" python benchmarks/regions.py \
    --baseline "$work/lib-prior/tetrarex" --identical "$@"
}
compare_dispatch "$b" --rounds 24
compare_dispatch "$ih" --rounds 24
compare_dispatch "$hgr" --rounds 16
compare_dispatch "$a" --rounds 16
compare_dispatch "$b" --profiles minimal topology
compare_dispatch "$a" --profiles minimal topology
for route in spatial2 spatial4; do
  for build in prior current current prior prior current; do
    PYTHONPATH="$work/lib-$build" nice -n 10 taskset -c "$cpus" \
      python benchmarks/spatial.py "$b" --profiles regular --peak "$route"
  done
done
cpus=12-15
compare_dispatch "$a" --threads 4 --profiles topology regular --rounds 32
compare_dispatch "$ih" --threads 4 --rounds 16
compare_dispatch "$b" --threads 4 --rounds 16
compare_dispatch "$hgr" --threads 4 --rounds 24
compare_dispatch "$a" --threads 2 --rounds 24
```
