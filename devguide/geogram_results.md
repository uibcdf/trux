# One CPU core with T-Rux and Geogram

16 December 2026 · Ixtlilton · Intel Xeon E5-2630 v4 · Linux x86-64

[All comparisons](../benchmarks/README.md) · [Paired samples](evidence/geogram.jsonl) · [Memory samples](evidence/geogram_resources.jsonl)

T-Rux had lower median elapsed time in all 28 comparisons with the
[Geogram 1.10.1](https://github.com/BrunoLevy/geogram/releases/tag/v1.10.1)
adapter. The median time ratio was **1.25×** for ordinary cells and
**1.64×** for weighted cells and hidden site IDs. The narrowest
margins were on large ordinary slabs and clusters. Geogram finished
first in one of the six ordinary pairs on the 1,024-site clusters.

## Time until arrays are ready

Rows show median milliseconds over six alternating pairs after one
warm-up per method. Divide Geogram time by T-Rux time using unrounded
values for the ratios. Each method receives identical contiguous
binary64 arrays. The timer includes validation inside the builder,
input conversion, construction, array preparation and return to Python.
The independent geometry checks, imports and result disposal occur
outside timing.

| Cloud | Sites | Ordinary T-Rux | Ordinary Geogram | Ratio | Regular T-Rux | Regular Geogram | Ratio | Hidden |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clusters | 1,024 | 3.35 | 3.97 | 1.18× | 1.88 | 2.97 | 1.58× | 713 |
| shell | 1,024 | 2.68 | 3.64 | 1.36× | 2.68 | 4.47 | 1.67× | 63 |
| slab | 1,024 | 3.60 | 4.88 | 1.35× | 2.64 | 4.23 | 1.60× | 530 |
| uniform | 1,024 | 3.19 | 4.12 | 1.29× | 3.17 | 5.42 | 1.71× | 238 |
| 5CNA | 7,232 | 25.68 | 32.48 | 1.27× | 26.51 | 46.33 | 1.75× | 0 |
| clusters | 8,192 | 30.02 | 37.46 | 1.25× | 14.18 | 20.97 | 1.48× | 6,422 |
| shell | 8,192 | 23.81 | 30.64 | 1.29× | 22.51 | 37.56 | 1.67× | 1,576 |
| slab | 8,192 | 30.60 | 38.11 | 1.25× | 17.76 | 28.00 | 1.58× | 5,517 |
| uniform | 8,192 | 29.05 | 35.88 | 1.24× | 26.61 | 44.94 | 1.69× | 2,230 |
| clusters | 32,768 | 135.37 | 158.74 | 1.17× | 52.42 | 78.73 | 1.50× | 26,443 |
| shell | 32,768 | 111.33 | 140.31 | 1.26× | 101.44 | 164.43 | 1.62× | 9,641 |
| slab | 32,768 | 141.68 | 166.09 | 1.17× | 69.28 | 106.78 | 1.54× | 24,307 |
| uniform | 32,768 | 125.91 | 153.09 | 1.22× | 112.12 | 186.33 | 1.66× | 8,982 |
| QN | 36,193 | 139.08 | 168.64 | 1.21× | 143.67 | 241.81 | 1.68× | 0 |

## Geometry and adapter costs

The [driver](../benchmarks/compare_geogram.py) recreates the input
arrays from the [CGAL records](evidence/cgal.jsonl). It requires matching
input hashes, recomputes the SciPy/Qhull reference and checks its
canonical digest and any disputed lift against the earlier record.
It verifies every result and checks the input hash again. The
[weighted QN discrepancy](cgal_results.md#five-disputed-sites-on-weighted-qn)
was resolved again by testing the disputed planes on the original
binary64 values. Both engines matched the selected cells and hidden
IDs in every measured call.

- Ordinary requests return positively oriented tetrahedra. The
  [adapter](../benchmarks/geogram.cpp) uses `GEO::Delaunay3d` in three
  dimensions and exports the finite cell indices into an owned array.
  The harness checks the orientation in float64 and compares canonical
  rows, so different cell orders are allowed.
- Regular requests return canonical rows and sorted hidden IDs.
  `GEO::RegularWeightedDelaunay3d` takes a fourth coordinate
  `sqrt(max(w) - w[i])`. That conversion can round. We require agreement
  against the original weights. The adapter sorts the indices within
  each row, sorts all rows, identifies missing IDs and transfers the
  result buffer to NumPy. A preliminary implementation copied this buffer
  once more. The tables use the revised adapter only.
- The extension runs in a dedicated process because Geogram has global
  settings. It disables multithreading, requests a maximum of one
  thread and checks that limit. The caller pins one logical CPU.
  The installed T-Rux constructor uses one CPU worker. Neither engine
  receives a previously built mesh.

These measurements compare complete NumPy calls on one machine. The
regular comparison includes sorting and different ways to represent
weights. The data cannot isolate construction speed, establish
equivalence for ties or predict application performance. Comparisons
of Geogram's other algorithms, parallel builds, lower-level native
interfaces and downstream requests remain open.

## First call and memory

Each entry comes from a fresh interpreter loading both extensions.
The synthetic rows use 32,768 sites. The probe records process CPU
time in milliseconds and peak resident memory in MiB before computing
the independent reference. The process peak includes imports, input
preparation and the result. The library hash is computed in blocks to
avoid buffering a second copy of the whole file before sampling.
Inspect the pre-call peak in the raw records. Several differences are
under 1 MiB, too small for a general memory ranking from one trial.

| Cloud | Profile | T-Rux CPU ms | Geogram CPU ms | T-Rux peak MiB | Geogram peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 5CNA | minimal | 25.86 | 32.27 | 70.9 | 71.1 |
| 5CNA | regular | 28.20 | 47.31 | 70.2 | 71.5 |
| clusters | minimal | 130.71 | 155.47 | 83.2 | 83.9 |
| clusters | regular | 52.80 | 78.39 | 74.6 | 74.7 |
| shell | minimal | 123.31 | 137.63 | 82.5 | 82.8 |
| shell | regular | 100.31 | 160.88 | 77.3 | 79.6 |
| slab | minimal | 135.83 | 170.36 | 82.2 | 82.9 |
| slab | regular | 70.54 | 112.78 | 74.8 | 75.8 |
| uniform | minimal | 125.60 | 156.92 | 81.1 | 81.3 |
| uniform | regular | 114.04 | 195.18 | 76.5 | 79.1 |
| QN | minimal | 136.99 | 171.15 | 82.1 | 82.6 |
| QN | regular | 149.04 | 241.73 | 80.2 | 83.7 |

## Reproduction

Use the [one-core setup](../benchmarks/REPRODUCE.md#start-a-one-core-run)
and the harness in this revision. The measured T-Rux package was built
from `6ca8f1d` with the [same native digest](hybrid_results.md#validation-and-package-identity)
as the CGAL comparison. The test environment used GCC 15.2.0, Python
3.14.10, Rust 1.100.0, NumPy 2.5.5 and SciPy 1.18.1. Both studies used
logical CPU 12 and the same installed T-Rux extension bytes.

Set `geo` to a Geogram 1.10.1 prefix containing `include/geogram1` and
`lib/libgeogram.so`. Set `tbb` to the directory containing the matching
`libtbb.so.12`. These libraries are optional benchmark dependencies.
The run used the Geogram Linux shared library with SHA-256
`932655eddef823ca94e2a79d1ed669ccc1c63159b2d67f00192e8597cb836256`
and TBB with SHA-256
`5531ca094ecd31252d71f2af008ad6c583981916260667eb2a89ad08c312cbc1`.
The driver records the actual Geogram mapping from Linux procfs.

```bash
sha256sum -c --quiet devguide/evidence/geogram.sha256
g++ -std=c++20 -O3 -DNDEBUG -fPIC -fvisibility=hidden -frounding-math \
  -ffp-contract=off -shared -I"$geo/include/geogram1" \
  -I"$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
  -I"$(python -c 'import numpy; print(numpy.get_include())')" \
  benchmarks/geogram.cpp "$geo/lib/libgeogram.so" \
  -Wl,--no-as-needed "$tbb/libtbb.so.12" -Wl,--as-needed,-rpath,"$geo/lib:$tbb" \
  -o "$work/_trux_geogram.so"
export PYTHONPATH="$work:$PYTHONPATH"
python -m pytest --receptor=llm -o cache_dir="$work/pytest" benchmarks/test_geogram.py
taskset -c "$cpu" python -m benchmarks.compare_geogram "$work/paired.jsonl"
```

The default run covers all 24 synthetic requests. Add
`--case 5CNA "$a" --case QN "$b"` for the four local
[prepared requests](evaluation.md). Supply a new output path per run.
The separate file keeps Geogram startup messages out of the JSONL.
To collect the first-call records, run one process per combination.

```bash
for cloud in uniform clusters slab shell; do
  for profile in minimal regular; do
    for engine in trux geogram; do
      taskset -c "$cpu" python -m benchmarks.compare_geogram \
        "$work/$cloud-$profile-$engine.jsonl" --first "$engine" \
        --name "$cloud" --profile "$profile" --sites 32768
    done
  done
done
```

For a molecular probe, set `cloud` to `5CNA` or `QN`, keep the matching
`--name` and replace `--sites 32768` with the corresponding `--case` pair.
Each successful record includes the native binary and input digests.
Check the expected record count and process exit status before using a
series. An interrupted run can leave partial output.
