# Execution and precision coverage

16 December 2026 · Ixtlilton · Xeon E5-2630 v4 · GeForce RTX 2080 Ti

The public constructor accepts contiguous **binary64** arrays. The CPU
construction tests exercise every nonempty output subset within a budget
of four cores. Separate instrumented builds check the power predicate in
three precisions. The CUDA tests cover decisions on independent queries.
There is no public GPU or hybrid constructor. Their tests require an
explicit rejection. None of these measurements qualifies a new default.

## CPU requests

The [request matrix](../tests/test_modes.py) runs the following cases.

| Dimension | Cases |
| --- | --- |
| Single mesh | `cpu` with 1, 2, 3 or 4 threads, `cpu_dual` with 2, `cpu_spatial` with 2 or 4 |
| Strict policy | Ordinary and weighted, each with original values and with binary32 values widened exactly |
| Symbolic policy | Ordinary cube with exact ties, both coordinate order and reversed uint64 keys |
| Paired meshes | Ordinary, shared weights, separate weights, each on original and widened binary32 inputs |
| Explicit outputs | All 255 nonempty subsets of eight fields with both implicit and explicit `custom` selection |
| Presets | Default, minimal, connectivity, topology, interpolation and weighted regular |
| Rejections | Strict ties, unsupported float32 arrays, unweighted regular, weighted symbolic, GPU and hybrid |

This gives 42 single-mesh and six paired configurations. Each has 510
explicit requests and five unweighted or six weighted preset requests
including the default. The loops check **24,738 valid selections** in all,
counting one pair as one request. Permutations of equivalent output names,
arbitrary worker counts above four, invalid inputs and point distributions
are outside that exhaustive count. These controls complement large inputs,
failure cases and the [independent geometry suite](evaluation.md).

Each request must return exactly the requested fields. Within a route,
compare the typed arrays to the full result, including both members of
each pair, tie events and locator queries at vertices, cell centroids and
outside the hull. Canonical regular rows must be sorted. Across routes
compare canonical cells to SciPy Delaunay or the lower facets of a lifted
Qhull hull. Compare symbolic results with serial resolution backed by
[exact subdivision tests](../tests/test_geometry.py). Local row numbers
may legitimately differ across spatial routes.

## Precision within CPU construction

A [private build](../benchmarks/device/precision.py) instruments every
call to the [power predicate](../benchmarks/device/precision.rs).
Each result is checked against the integer lift of the five inputs.
Counts include repeated requests and ties. The build uses the production
partitioning, orientation checks, output generation and locator. Those
parts retain their usual precision. The release build contains no probe.

| Power arithmetic | Matrix tests | Decisions | FP32 deferrals | Exact ties | Disagreements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single | 38 | 1,438,153 | 131,847 | 130,298 | 0 |
| Double | 61 | 2,746,008 | — | 130,298 | 0 |
| Mixed | 61 | 2,746,008 | 133,396 | 130,298 | 0 |

[Raw counters](evidence/retry_precision.jsonl) include the loaded binary
digest. Single requires exactly representable inputs. It subtracts in
FP32 and defers directly to the exact sign. Its selection omits the
unrounded random inputs and unavailable device calls. Mixed subtracts
in FP64, then tries the FP32 determinant and retries uncertain signs
through the production double filter with exact recovery. The double
audit exercises the production filter directly. Exact comparison is
mandatory in all three. This is a correctness experiment. The repeated
cube deliberately produces many ties. Do not use these rates as a
prediction for molecular input or as a proof of the binary32 bound.

## Device power decisions

The [OpenCL follow-up](opencl_results.md) extends the initial FP64
comparison below to single and mixed arithmetic, with independent checks
on the same four stress packets and on ordinary and weighted molecular
traces. Use its reproduction commands for the full OpenCL matrix.

The [packets](evidence/retry_packets.jsonl) mix 1,024 random five-site
problems per geometry, the earlier [adversarial sets](../benchmarks/device/packets.py)
and all 45 QN [rounding witnesses](precision_results.md).
Each appears in four orders, placing the query first or last and
checking both parities. For each input precision the reference uses
the values actually represented. The [checker](../benchmarks/device/precision_cases.py)
recomputes every sign with the independent Python five-row determinant.
It checks every accepted byte and replaces every zero with the exact
answer offline. A zero can indicate either uncertainty or an actual tie.

| Implementation | Input bits | Ordinary deferred / 4,272 | Weighted deferred / 4,580 |
| --- | ---: | ---: | ---: |
| CUDA single | 32 | 178 | 440 |
| CUDA double | 32 | 72 | 168 |
| CUDA mixed | 32 | 72 | 168 |
| CUDA double | 64 | 72 | 168 |
| CUDA mixed | 64 | 72 | 168 |
| OpenCL double | 32 | 72 | 168 |
| OpenCL double | 64 | 72 | 168 |

Across [CUDA](evidence/retry_cuda.jsonl) and [OpenCL](evidence/retry_opencl.jsonl),
there were no incorrect accepted signs. Repaired digests agreed across
all engines sharing each input packet. Each run repeated the results in
four schedules, including a partial final chunk. CUDA single uploads
binary32 sites, does the subtraction and determinant in binary32 and
refuses any packet that cannot round-trip through binary32. We checked
this refusal with the original ordinary packet. The double and mixed
runners use binary64 buffers even for widened inputs.

Both APIs used the same NVIDIA card. SYCL was outside this run.
OpenCL and CUDA agreement gives no evidence for a different GPU vendor.
Transfers, host recovery, scheduling and construction dependencies still
need full-call measurements before offering a device route. The earlier
[cross-product study](cofactor_results.md) shows how much the benefit of
a change in arithmetic can shrink once transfers are included.

## Reproduction

Follow [the source setup](retry_results.md#reproduction) for `work`,
`build_variant`, `qn`, affinity and limits. Use the unmodified release
build for the first command. Separate processes select the three audit
modes. The audit fails on a skip. On machines with fewer than four
available cores the normal suite can still exercise a subset.

```bash
taskset -c 10-13 python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests benchmarks
d=$PWD/benchmarks/device
python "$d/precision.py" prepare "$work/precision"
build_variant precision
for mode in single double mixed; do
    PYTHONPATH="$work/precision-lib" nice -n 10 taskset -c 10-13 \
        python "$d/precision.py" "$mode" "$work/audit-$mode.jsonl"
done
```

Use the [device guide](../benchmarks/device/README.md) for compiler
locations, device selection and the `trial` function. In a new device
scratch directory use CUDA 12.9, GCC 11.4 and strict arithmetic. Keep
the packet directory separate from the Cargo targets. The optional QN
argument needs the original molecular packet. Omitting it removes the
45 known flips.

```bash
(
    work="$work/cuda-controls"
    mkdir "$work"
    python "$d/precision_cases.py" prepare "$work" --qn "$qn" > "$work/cases.jsonl"
    for engine in cuda mixed single; do
        flags=()
        if test "$engine" != cuda; then flags+=("-DTRX_${engine^^}"); fi
        nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
            -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
            -arch=sm_75 -O3 --fmad=false --ftz=false -DTRX_CUDA "${flags[@]}" \
            -x cu "$d/replay.cpp" -o "$work/$engine"
    done
    /usr/bin/g++ -std=c++17 -O3 -ffp-contract=off -DTRX_OPENCL \
        -idirafter "$CONDA_PREFIX/include" "$d/replay.cpp" \
        -l:libOpenCL.so.1 -o "$work/opencl"
    sha256sum "$work"/{cuda,mixed,single,opencl} "$d"/{power.h,replay.cpp,nvidia.hpp}
    for case in stress-plain-64 stress-weighted-64 stress-plain-32 stress-weighted-32; do
        for engine in cuda mixed opencl; do trial check "$engine" "$case" 12; done
        if test "${case##*-}" = 32; then trial check single "$case" 12; fi
    done
    python "$d/precision_cases.py" check "$work"
    python "$d/precision_cases.py" check "$work" --opencl
)
```

We checked reservations and selected one idle GPU by UUID. Before each
of 14 short device processes we checked that there were no compute jobs,
at least 4 GiB free and utilization at most 20%. The card reported
10,820 MiB free and 0% at each check. These are observations. The GPU
was shared and unreserved. Each batch used one host core with a
15-second monitored limit. Allocated site, query and sign buffers were
below 0.3 MiB per device call, excluding the driver and context.
