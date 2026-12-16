# Two CPU threads in TetraRex

15 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

**Use the pair API when two independent meshes of similar size are
ready.** Keep the one-core default for a single mesh. The optional
single-mesh schedule can reduce wall time at a higher aggregate CPU cost.
The comparisons cover TetraRex construction from prepared arrays.
No consumer analysis or GPU work is included.

## Time to two results

The [pair API](profiles.md#independent-pairs-on-two-cpus) runs both
serial constructors concurrently. The references make successive
calls, first with one thread per mesh and then with the existing general
two-worker mode per mesh. Every route returns both complete results.
The general reference parallelizes work within each call. This test
does not measure an external scheduler distributing independent frames.

Medians in milliseconds over six rounds after warm-up. The final column
is serial time divided by pair time. QN and IH are two 8GLV inputs with
36,193 and 36,045 sites. The second pair has 7,232 and 19,223 sites.

| Inputs | Request | Serial | General | Pair | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| QN + IH | minimal | 526.43 | 521.50 | 271.87 | 1.94× |
| QN + IH | regular | 539.64 | 556.13 | 280.12 | 1.93× |
| QN + IH | topology | 708.62 | 724.34 | 413.99 | 1.71× |
| QN + IH | connectivity | 489.25 | 518.76 | 265.20 | 1.84× |
| QN + IH | interpolation | 525.29 | 516.89 | 273.60 | 1.92× |
| QN + IH | custom | 508.58 | 509.63 | 268.11 | 1.90× |
| 5CNA + 2HGR | minimal | 178.38 | 188.63 | 151.30 | 1.18× |
| 5CNA + 2HGR | regular | 185.47 | 193.11 | 138.49 | 1.34× |
| 5CNA + 2HGR | topology | 256.77 | 254.46 | 180.07 | 1.43× |

For QN + IH, the pair route finished before both references in all
36 timed rounds across the six requests. In regular mode, median total
CPU time rose from 539.58 to 553.76 ms (+2.6%) while elapsed time fell
by 48.1%. The advantage comes from executing the two jobs concurrently.

The two constructors share no mesh state. The smaller job can finish
early and wait for the larger one, limiting the speedup. A failed
construction rejects the entire pair. The results keep separate
original site numbers and storage. Peak memory can increase because
both working meshes coexist.

## Time to one result

The [single-mesh schedule](design.md#orientation-checks-on-two-workers)
uses a local pool of two workers. In an early
[per-cavity experiment](evidence/cone_screen.jsonl)
the insertion thread connected each cone while the other task verified
its orientations, joining before the next site. For QN regular, medians
over six rounds were 312.21 ms for that experiment and 294.49 ms for
serial construction. We discarded the per-cavity join. The integrated
route batches verification across 128 sites, with two bounded buffers
and a final barrier.

### Affinity control

The [pinned comparison](evidence/affinity.jsonl) alternates the previous
one-core build, the current one-core build, general execution and
`cpu_dual`. Each one-core build runs once on each CPU per round.
Both two-worker routes have the same two CPUs available. Values are
medians of 12 calls in milliseconds. The one-core columns show the
faster median of the two individual cores for each build. CPU ms
measures aggregate process CPU time for the dual route.

| Input | Request | Prior serial | Current serial | General | Dual | Dual CPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| QN | regular | 260.43 | 262.11 | 294.89 | 258.24 | 357.76 |
| QN | minimal | 250.28 | 246.42 | 256.61 | 234.61 | 326.74 |
| QN | topology | 354.88 | 350.66 | 345.86 | 323.89 | 444.89 |
| 5CNA | regular | 58.80 | 57.89 | 60.68 | 57.95 | 65.02 |
| 5CNA | minimal | 48.23 | 53.24 | 50.72 | 48.06 | 60.02 |
| 5CNA | topology | 72.19 | 78.04 | 69.14 | 67.03 | 80.05 |

For QN regular, the separate [run without individual pinning](evidence/two_cpu.jsonl)
let the single thread move between CPUs 16 and 17. The median was
337.72 ms for serial and 256.27 ms for dual. Pinning each serial run
to one core substantially reduced that difference. Prefer the pinned
control when judging single-mesh gains. Load and placement on this
shared host can obscure small changes.

For QN regular the dual route saved 3.87 ms against the faster current
core, at an additional 95.64 ms of aggregate CPU time (357.76 versus
262.12 ms). The gain over the faster previous core was only 2.19 ms.
For 5CNA regular, the current serial and dual medians differed by
0.06 ms. Keep dual execution opt-in.

### Direct comparison of the serial builds

The mixed test showed higher current serial medians for 5CNA minimal
and topology. A [repeat on CPU 18](evidence/serial_recheck.jsonl)
alternated only the two serial builds for 16 rounds per case.
The last column is the median of the 16 within-round percentage changes
in elapsed time. It can differ from the change between the two medians.

| Input | Request | Prior ms | Current ms | Current faster | Paired change |
| --- | --- | ---: | ---: | ---: | ---: |
| 5CNA | minimal | 52.13 | 53.13 | 11/16 | −0.61% |
| 5CNA | topology | 64.18 | 62.74 | 10/16 | −1.86% |
| 5CNA | regular | 48.68 | 50.61 | 9/16 | −0.31% |
| QN | minimal | 238.60 | 241.18 | 4/16 | +1.13% |
| QN | topology | 336.89 | 335.44 | 9/16 | −1.06% |
| QN | regular | 261.15 | 260.25 | 7/16 | +0.16% |

The larger 5CNA differences did not repeat consistently. Some serial
medians were still higher, including 5CNA regular (+4.0%) and QN minimal
(+1.1%). Retain the previous one-core build as a reference. These data
do not establish a general speedup or rule out a small serial regression.

## Peak process memory

Median peak RSS in MiB across three fresh processes per route on Linux,
up to return of all requested arrays. The [samples](evidence/two_cpu_resources.jsonl)
include NumPy, the interpreter and prepared inputs. The dedicated column
reports dual for one mesh and the pair API for two meshes.

| Inputs | Request | Serial | General | Dedicated |
| --- | --- | ---: | ---: | ---: |
| QN | regular | 49.03 | 49.21 | 49.42 |
| QN | topology | 77.98 | 78.25 | 78.55 |
| QN + IH | regular | 54.02 | 56.82 | 60.70 |
| QN + IH | topology | 106.77 | 113.85 | 113.29 |

## Scope and correctness

The two-CPU runs used logical CPUs 16 and 17 on separate physical cores
of socket 1. Other math libraries used one thread. The
[one- and two-input driver](../benchmarks/two_cpu.py) rotates and
reverses three routes. The [affinity control](../benchmarks/affinity.py)
rotates and reverses six configurations with one warm-up each.
Both drivers report elapsed and process CPU nanoseconds, including
creation of workers, construction, numerical recovery and NumPy output.
The pair timer includes joining the worker. File loading, input preparation,
output checks and Python result disposal are outside the timer. Retained
locators include ownership of any pools used for subsequent queries.

Ordinary input positions used nm. The regular path used Å and
`(radii + 1.4) ** 2` in Å². Custom requested tetrahedra, neighbors and
boundary faces. Interpolation measured preparation only. Each locator
was queried outside the clock at 256 means of four positions using seed
219. For these records the output digest covers indices and weights.
Each timed call matched its reference exactly in returned fields, shapes,
dtypes and values. The [independent checks](../benchmarks/oracles.py)
also compare the pair route with its second input reversed and its site
indices mapped back. Both new routes matched the
[reference records](evidence/controls.jsonl)
on 720 synthetic triangulations and eight local cases. All 15 Rust tests
passed, as did 82 Python tests against both the measured source build and
a separately built and installed CPython 3.14 wheel. The source extension
had SHA-256 `6fc9ae17dcf069258b71b77c0941fdfe157338af0280276b79ae96dbaa5f0b08`.
The installed extension had SHA-256
`a67a782de461f130dd024e37fd50cf146aed82ee0bc37dcbfba7201c437689f6`.
Timing records use the source build.

## Reproduction

Use the environment in [evaluation](evaluation.md#build-and-identify-the-candidate)
and a new absolute `work` directory. Choose two admitted CPUs, bounding
the process affinity to those CPUs for each two-worker command. The host used
Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1 and Rust 1.100.0. Set `a`,
`b`, `chains` and `inputs` from the [control inputs](evaluation.md#correctness-controls).
The [manifest](evidence/two_cpu.sha256) identifies the source and evidence.
Apply the [reverse patch](evidence/two_cpu_baseline.patch) only inside
a disposable copy to reproduce the previous Rust and Python packages.

```bash
mkdir "$work/pair-study" "$work/previous"
cp -R Cargo.toml Cargo.lock src python "$work/pair-study/"
git -C "$work/pair-study" apply "$PWD/devguide/evidence/links_baseline.patch"
git -C "$work/pair-study" apply "$PWD/devguide/evidence/ties_baseline.patch"
git -C "$work/pair-study" apply "$PWD/devguide/evidence/dispatch_baseline.patch"
git -C "$work/pair-study" apply "$PWD/devguide/evidence/predicates_baseline.patch"
git -C "$work/pair-study" apply "$PWD/devguide/evidence/regions_baseline.patch"
git -C "$work/pair-study" apply "$PWD/devguide/evidence/spatial_baseline.patch"
grep -E '  (Cargo\.|src/|python/)' devguide/evidence/two_cpu.sha256 |
  (cd "$work/pair-study" && sha256sum -c -)
cp -R "$work/pair-study/." "$work/previous/"
git -C "$work/previous" apply "$PWD/devguide/evidence/two_cpu_baseline.patch"
grep -E '  (Cargo\.|src/|python/)' devguide/evidence/constructor.sha256 |
  (cd "$work/previous" && sha256sum -c -)
for build in previous current; do
  root="$work/pair-study"
  if [ "$build" = previous ]; then root="$work/previous"; fi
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
for packet in "$b" "$a"; do
  python benchmarks/affinity.py "$packet" --baseline "$work/lib-previous/tetrarex" \
    --profiles regular minimal topology
  python benchmarks/two_cpu.py "$packet" --rounds 12 --profiles minimal regular topology
done
python benchmarks/two_cpu.py "$b" "$ih" \
  --profiles minimal regular topology connectivity interpolation custom
python benchmarks/two_cpu.py "$a" "$hgr" --profiles minimal regular topology
for profile in regular topology; do
  for route in serial general pair general pair serial pair serial general; do
    python benchmarks/two_cpu.py "$b" "$ih" --profiles "$profile" --peak "$route"
  done
  for route in serial general dual general dual serial dual serial general; do
    python benchmarks/two_cpu.py "$b" --profiles "$profile" --peak "$route"
  done
done
python benchmarks/oracles.py --two-cpu --seeds 360 \
  --oracle ../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl \
  --case QN "$b" --case IH "$ih" --case 2HGR "$hgr" --case 5CNA "$a"
```

For the additional one-core comparison, select an admitted CPU in
`serial_cpu` (18 in this run) and run from the same shell.

```bash
for packet in "$a" "$b"; do
  taskset -c "$serial_cpu" python benchmarks/compare_outputs.py \
    --baseline "$work/lib-previous/tetrarex" --angstrom-npz "$packet" --rounds 16
done
```
