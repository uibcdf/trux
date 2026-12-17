# One CPU core with T-Rux and CGAL

16 December 2026 · Ixtlilton · Linux x86-64 · Intel Xeon E5-2630 v4

An installed T-Rux CPU build finished first in all 168 paired comparisons
against our [CGAL adapter](../benchmarks/cgal.cpp). The median of the
14 per-input time ratios was **1.82×** for ordinary cells and **1.98×**
for canonical regular cells and hidden sites. The smallest ratio, 1.64×,
was on the largest thin slab without weights. This is a comparison
between two NumPy interfaces on one host. It includes input handling,
construction and array export. It cannot isolate algorithm speed or
predict performance on other hosts, parallel schedules, GPU or entire
applications.

## Paired wall times

[Raw measurements](evidence/cgal.jsonl) include input, canonical mesh
and binary digests, six alternating pairs after one warm-up per method
and the original nanosecond timings. Times below are medians in ms.
Ratios divide CGAL time by T-Rux time before rounding. Each row has
two independent requests on the same XYZ array.

| Cloud | Sites | Ordinary T-Rux | Ordinary CGAL | Ratio | Regular T-Rux | Regular CGAL | Ratio | Hidden |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clusters | 1,024 | 3.00 | 6.01 | 2.00× | 1.66 | 3.74 | 2.25× | 713 |
| Shell | 1,024 | 2.53 | 4.42 | 1.75× | 2.50 | 5.01 | 2.00× | 63 |
| Slab | 1,024 | 3.05 | 5.54 | 1.81× | 2.64 | 5.41 | 2.05× | 530 |
| Uniform | 1,024 | 3.50 | 6.69 | 1.91× | 3.14 | 6.08 | 1.94× | 238 |
| 5CNA | 7,232 | 24.68 | 47.20 | 1.91× | 26.96 | 55.70 | 2.07× | 0 |
| Clusters | 8,192 | 28.28 | 51.42 | 1.82× | 13.50 | 28.19 | 2.09× | 6,422 |
| Shell | 8,192 | 24.12 | 42.41 | 1.76× | 22.25 | 43.77 | 1.97× | 1,576 |
| Slab | 8,192 | 30.92 | 52.89 | 1.71× | 17.82 | 35.91 | 2.02× | 5,517 |
| Uniform | 8,192 | 28.61 | 54.61 | 1.91× | 26.29 | 51.67 | 1.96× | 2,230 |
| Clusters | 32,768 | 126.80 | 223.65 | 1.76× | 51.63 | 108.94 | 2.11× | 26,443 |
| Shell | 32,768 | 108.39 | 189.98 | 1.75× | 103.70 | 187.72 | 1.81× | 9,641 |
| Slab | 32,768 | 139.17 | 228.11 | 1.64× | 71.37 | 135.50 | 1.90× | 24,307 |
| Uniform | 32,768 | 126.90 | 232.54 | 1.83× | 119.05 | 214.09 | 1.80× | 8,982 |
| 8GLV QN | 36,193 | 131.03 | 239.54 | 1.83× | 144.09 | 271.25 | 1.88× | 0 |

The [driver](../benchmarks/compare_cgal.py) generates a uniform cube,
eight Gaussian clusters, a thin slab and a noisy spherical shell.
Each size shares a weight vector across shapes. The 32,768-site
extension uses a second seed. The two molecular runs use prepared
Cartesian positions in angstroms, with squared expanded radii only for
the regular profile. Input preparation and validation are outside timing.

- T-Rux uses `execution="cpu"` with one worker. The [CGAL 3D triangulations](https://doc.cgal.org/latest/Triangulation_3/index.html)
  use the exact predicates, inexact constructions kernel, sequential
  range insertion and vertex information carrying the original input ID.
  Both wrappers return NumPy views over owned native cell vectors.
  CGAL constructs point/index pairs and extracts finite cells within
  the timed interval. Other adapters and native C++ callers can have
  different costs.
- Every ordinary call must match SciPy Delaunay after canonicalization,
  use every site and have positive determinants in a binary64 orientation
  check. This screen alone cannot certify near-flat cells. Every regular
  call must return the exact sorted cell array and the sorted complement
  of the visible IDs. Input buffers must remain unchanged. A mismatch
  aborts the run. Degenerate inputs and symbolic ties need their own
  [controls](ties.md).
- The benchmark uses two Qhull lower hulls for regular inputs. The first
  lifts the supplied coordinates directly. The second subtracts the
  bounding box midpoint before lifting. Agreement alone cannot provide a
  proof of every cell. Disputed planes get the independent check below.

## Five disputed sites on weighted QN

The first run stopped at weighted QN. The raw lift gave 241,077 cells.
Centering gave 241,078, in agreement with both constructors and the
[earlier control](results.md#correctness-and-build-record). The rerun
retains both digests under `flip`. The input arrays for the measured
calls remained unchanged.

The [integer check](../benchmarks/resolve_flip.py) considers only a
single exchange of two and three cells on the same five vertices.
It encodes the original binary64 XYZ values and weights as integers,
scaling coordinates by a common power of two and weights by its square.
Each candidate plane uses four lifted rows. Expanding its determinant
along the fifth row lets us check every other site with integer arithmetic.

All three alternative cells supported the lower hull. For direct cell
`[33384, 33395, 33396, 33397]`, site 33398 was strictly below its plane.
For `[33384, 33396, 33397, 33398]`, site 33395 was strictly below.
The choice follows from the input alone. A zero determinant, a different
disagreement or failure to support one complete side stops the benchmark.
This audit belongs to the comparison only. The production tie policy
and the OpenCASTp verifier are unchanged.

## First call and memory

[Fresh processes](../benchmarks/cgal_resources.py) load both extensions,
prepare a single request and record process CPU time in ms and peak RSS
in MiB immediately after return. The [resource records](evidence/cgal_resources.jsonl)
also retain the pre-call high-water mark. Each engine ran once per
profile and cloud, using 32,768 sites for the synthetic inputs. RSS
includes Python, the libraries and input preparation. Small differences
can reflect allocator and loader behavior. The independent checks run
after sampling and must reproduce the matching paired record.

| Input | Profile | T-Rux CPU ms | CGAL CPU ms | T-Rux peak MiB | CGAL peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Uniform | minimal | 134.89 | 235.07 | 78.2 | 89.3 |
| Uniform | regular | 118.73 | 230.01 | 73.9 | 87.5 |
| Clusters | minimal | 131.66 | 230.56 | 80.9 | 89.5 |
| Clusters | regular | 54.53 | 118.90 | 72.1 | 75.3 |
| Slab | minimal | 138.61 | 234.99 | 80.2 | 88.0 |
| Slab | regular | 72.41 | 138.36 | 72.4 | 76.8 |
| Shell | minimal | 110.43 | 214.05 | 79.8 | 87.7 |
| Shell | regular | 100.29 | 198.27 | 75.0 | 86.3 |
| 5CNA | minimal | 26.53 | 50.11 | 68.6 | 70.4 |
| 5CNA | regular | 27.98 | 55.03 | 67.9 | 72.3 |
| 8GLV QN | minimal | 143.15 | 259.22 | 79.7 | 92.1 |
| 8GLV QN | regular | 156.50 | 295.15 | 78.0 | 97.3 |

## Reproduction

Build T-Rux from revision `8f5d59e` with Rust 1.100.0, Python 3.14.10,
NumPy 2.5.5 and SciPy 1.18.1 following the [isolated build protocol](evaluation.md#build-and-identify-the-candidate).
The installed native digest matches the [hybrid study](hybrid_results.md#validation-and-package-identity).
Use the harness at the revision containing this report. Verify the
[source and record hashes](evidence/cgal.sha256). CGAL is an optional
benchmark dependency. Keep its extension in scratch, separate from
the T-Rux package.

This run used GCC 15.2.0 and the Ubuntu development headers for CGAL
6.1.1-2, Boost 1.90.0-6ubuntu1, GMP 6.3.0 and MPFR 4.2.2. The headers
were extracted from packages verified against the local Ubuntu package
index. Set `include` to the extracted `usr/include` or the corresponding
installed include directory. Use an admitted CPU in place of 12 when
repeating elsewhere. Keep the single-thread settings and installed
receiver on `PYTHONPATH` from the build protocol.

```bash
sha256sum -c --quiet devguide/evidence/cgal.sha256
g++ -std=c++20 -O3 -DNDEBUG -fPIC -fvisibility=hidden -frounding-math \
  -ffp-contract=off -shared -I"$include" -I"$include/x86_64-linux-gnu" \
  -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -I"$(python -c 'import numpy; print(numpy.get_include())')" \
  benchmarks/cgal.cpp -l:libmpfr.so.6 -l:libgmp.so.10 -o "$work/_trux_cgal.so"
export PYTHONPATH="$work:$PYTHONPATH"
cpu=12
python -m pytest --receptor=llm -o cache_dir="$work/pytest" benchmarks/test_compare_cgal.py
taskset -c "$cpu" python -m benchmarks.compare_cgal > "$work/current.jsonl"
taskset -c "$cpu" python -m benchmarks.compare_cgal --seed 41073 --sizes 32768 >> "$work/current.jsonl"
```

The two commands above reproduce the 24 synthetic requests. To include
the two local [prepared inputs](evaluation.md), add
`--case 5CNA "$a" --case QN "$b"` to the first comparison. To collect
resources, start a fresh process per request. The probe requires the
same binaries and CPU affinity as the supplied timing records.

```bash
for cloud in uniform clusters slab shell; do
  for profile in minimal regular; do
    for engine in trux cgal; do
      taskset -c "$cpu" python -m benchmarks.cgal_resources \
        "$work/current.jsonl" "$engine" "$profile" "$cloud" --sites 32768
    done
  done
done
```

Use `5CNA --packet "$a"` or `QN --packet "$b"` in place of
`"$cloud" --sites 32768` for local cases. The full installed Python
suite including benchmark controls passed 357 tests. Ruff checks and
format validation passed. No GPU provider was involved.
