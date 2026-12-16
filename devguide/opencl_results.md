# Three OpenCL power filters on ordinary and weighted traces

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · OpenCL C 1.2

**Keep mixed precision available for independent batches.** With original
data already on the card, mixed reduced median time by 38.7–41.3%
relative to double in the four molecular replays. Including transfers,
the changes ranged from a 0.6% loss to a 15.4% saving. These experiments
start from recorded decisions. They exclude the cost of generating the
queries and do not establish a speedup for a triangulation or a consumer.
The public constructor and its binary64 input contract are unchanged.

## What ran

The [OpenCL driver](../benchmarks/device/opencl.hpp) uses one physical
device selected by UUID and checks round-to-nearest and denormal support
for the arithmetic used. The [shared scalar predicate](../benchmarks/device/power.h)
uses strict arithmetic without contraction. Each variant has a distinct
kernel entry so a mismatched source cannot silently select the default
FP64 kernel. The source file is loaded at run time. Keep it fixed along
with the binaries and check the [manifest](evidence/opencl.sha256).

| Build | Uploaded site | Arithmetic | On uncertainty |
| --- | --- | --- | --- |
| `opencl` | 32 bytes | FP64 | Return zero |
| `opencl-single` | 16 bytes | FP32 throughout the filter | Return zero |
| `opencl-probe` | 32 bytes | FP64 differences, FP32 determinant and bound | Return zero |
| `opencl-mixed` | 32 bytes | Same first pass as the probe | Retry from the original values in FP64 in the same kernel, then return zero if necessary |

The single runner verifies exact binary32 representation before device
selection. It rejected the unrounded ordinary stress packet. Its kernel
needs no FP64 extension. We used hardware supporting both precisions.
The mixed program compiles two copies of the same scalar code under
distinct names. The [verifier](../benchmarks/device/opencl_matrix.py)
checks each mixed byte against the first pass when nonzero, otherwise
against the double result. It checks single against the first pass on
widened binary32 packets. Every nonzero answer must agree with the
integer sign. The host recomputes unresolved signs offline.

## Exact controls

The [four stress packets](evidence/retry_packets.jsonl) are identical to
the [CUDA controls](mode_results.md). They include exact ties, near ties,
four vertex orders, random problems and all 45 known QN sign changes
after rounding. The [OpenCL results](evidence/opencl_stress.jsonl)
include 44,260 decisions in the three requested modes and 17,704 more
in the diagnostic first pass. The independent Python determinant
checked every packet entry. All ten comparable raw output hashes and
all ten repaired hashes matched [CUDA](evidence/retry_cuda.jsonl).

On the 8,852 binary32 queries single deferred 618. Mixed resolved 378 of
those in double, leaving 240 for integer recovery. On the original
binary64 packets mixed also deferred 240. Rounding changes some exact
signs. Always compare to the oracle for the actual input.

The [CPU capture](evidence/opencl_cpu.jsonl) reproduced all six earlier
[trace hashes](evidence/device_cpu.jsonl), including their integer
signs. We independently rebuilt the rounded meshes, reproducing the
[rounding records](evidence/precision_rounding.jsonl). Each rounded
packet has its own query sequence. Only the original sequence was also
replayed with the query moved to the front. This takes four swaps and
preserves the exact sign. The [packet inventory](evidence/opencl_inputs.jsonl)
identifies each variant.

| Molecular input | Original queries | FP32 retries, query last | FP32 retries, query first | Rounded queries | Single deferrals |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 290,926 | 2,561 | 2,515 | 290,927 | 2,558 |
| 5CNA weighted | 299,495 | 2,466 | 2,380 | 299,495 | 2,465 |
| QN ordinary | 1,493,353 | 32,152 | 31,349 | 1,493,369 | 32,156 |
| QN weighted | 1,532,594 | 32,520 | 31,869 | 1,532,586 | 32,515 |

Using the inserted point as origin cut retries from 69,699 to 68,113.
That saves 2.28% of retries, or 0.044% of all 3,616,368 original queries.
The fallback resolved every molecular deferral in double. On the four
rounded traces single required 69,694 host repairs. No accepted sign was
incorrect. Python checked all deferrals and a regular sample against
the Rust integer oracle on each molecular trace.

The [formula comparison](evidence/opencl_formulas.jsonl) explains why
the original order has two more retries than the earlier [CUDA study](precision_results.md).
On the same CUDA card we replayed both the three-cross and two-cross
expressions with all other code fixed. The old expression reproduced
the old CUDA hashes. The current expression reproduced the OpenCL first
pass byte for byte. Only zero-based queries 270623 on ordinary 5CNA and
50766 on ordinary QN changed from accepted negative to unresolved.
Both independent integer determinants were negative.

## Timings and limits

[Raw timings](evidence/opencl_molecular.jsonl) include 12 samples per
schedule after warm-up. The table uses the original order, binary64
inputs and separate process medians in milliseconds. Resident includes
launch and synchronization. Full adds point and index uploads and sign
download. Both exclude context creation, compilation, close, verification
and any CPU repair. One batch of independent decisions is more parallel
than the insertion walk which produced it.

| Input | Resident double | Resident mixed | Full double | Full mixed |
| --- | ---: | ---: | ---: | ---: |
| 5CNA ordinary | 0.428 | 0.262 | 1.373 | 1.162 |
| 5CNA weighted | 0.442 | 0.263 | 1.374 | 1.166 |
| QN ordinary | 1.816 | 1.096 | 10.938 | 11.005 |
| QN weighted | 1.920 | 1.126 | 11.747 | 10.940 |

Setup took a median 1.48 seconds per molecular process with the driver
cache disabled. Median close time was 87 ms. One process per configuration
on a shared machine gives exploratory timings. Some QN trials observed
other GPU activity. Query-first mixed reduced resident time for weighted
QN to 1.104 ms but took 11.138 ms with transfers. A lower retry count
alone is insufficient to choose a faster route.

We used the bounded local workflow with policy and monitor SHA-256
prefixes `185ab7b0` and `7fd64e49`. We checked Slurm jobs and
reservations, used one host core per device process, sampled host
pressure, family RSS and threads every 0.3 seconds and limited each
device process to 15 seconds. The largest molecular device buffers
totalled under 33 MiB excluding the context. Peak sampled molecular
process RSS was 220,264 KiB. Before each OpenCL process the selected
GPU had no compute jobs, at least 4 GiB free and utilization at most
20%. A stricter CUDA control check stopped before launching on that
card when free memory fell below 10,700 MiB. Both CUDA builds then ran
on another idle card of the same model. We used one GPU at a time.
There was no exclusive reservation. No performance comparison across
cards or support claim for other vendors follows from these checks.

## Reproduction

Use the [CPU trace setup](../benchmarks/device/README.md#cpu-trace) in
a new workspace. The reference used one Cargo job and two cores for the
trace and rounding programs. Keep the original `power.h` fixed during
OpenCL execution. Define the [trial function](../benchmarks/device/README.md#device-selection-and-timing)
without running the device loops. Follow the site's current admission,
monitoring and cleanup rules. The reference used GCC 15.2, CUDA 12.9
with GCC 11.4 for the optional cross-check, and Python 3.14.

```bash
d=$PWD/benchmarks/device
export CUDA_CACHE_DISABLE=1
nice -n 10 taskset -c 10,11 env RAYON_NUM_THREADS=2 \
    python -m benchmarks.device.rounding "$work" "$bin" > "$work/rounded.jsonl"
python "$d/precision_cases.py" prepare "$work" --qn "$qn" > "$work/cases.jsonl"
python -m benchmarks.device.opencl_matrix prepare "$work" > "$work/molecules.jsonl"
for mode in double single mixed probe; do
    flags=()
    engine=opencl
    if test "$mode" != double; then
        flags+=("-DTRX_${mode^^}")
        engine="opencl-$mode"
    fi
    /usr/bin/g++ -std=c++17 -O3 -Wall -Wextra -Werror -ffp-contract=off \
        -DTRX_OPENCL "${flags[@]}" -idirafter "$CONDA_PREFIX/include" \
        "$d/replay.cpp" -l:libOpenCL.so.1 -o "$work/$engine"
done
sha256sum "$d"/{power.h,opencl.hpp,replay.cpp} "$work"/opencl*
for case in stress-plain-32 stress-weighted-64 stress-weighted-32 stress-plain-64; do
    for engine in opencl opencl-probe opencl-mixed opencl-single; do
        if test "$engine" = opencl-single && test "${case##*-}" = 64; then continue; fi
        trial check "$engine" "$case" 12
    done
done
python -m benchmarks.device.opencl_matrix stress "$work" > "$work/stress.jsonl"
order=0
for input in 5CNA-plain 5CNA-weighted QN-plain QN-weighted; do
    for case in "$input" "first-$input" "rounded-$input"; do
        if test "$order" = 0; then
            engines=(opencl opencl-probe opencl-mixed opencl-single)
            order=1
        else
            engines=(opencl-single opencl-mixed opencl-probe opencl)
            order=0
        fi
        for engine in "${engines[@]}"; do
            if test "$engine" = opencl-single && test "$case" != "rounded-$input"; then continue; fi
            trial check "$engine" "$case" 12
        done
    done
done
python -m benchmarks.device.opencl_matrix molecular "$work" > "$work/molecular.jsonl"
```

The optional formula control reverses just the determinant patch in
one disposable source tree. Run both binaries on the same idle device
with the original traces. The compiled CUDA binaries use the header in
their respective trees.

```bash
for name in two three; do
    src="$work/source-$name"
    mkdir "$src"
    cp "$d"/{replay.cpp,nvidia.hpp,power.h} "$src/"
    if test "$name" = three; then
        patch -R -p1 -d "$src" <devguide/evidence/cofactor_gpu.patch
    fi
    nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
        -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
        -arch=sm_75 -O3 --fmad=false --ftz=false -DTRX_CUDA -DTRX_PROBE \
        -x cu "$src/replay.cpp" -o "$work/$name"
    sha256sum "$src/power.h" "$work/$name"
done
for case in 5CNA-plain 5CNA-weighted QN-plain QN-weighted; do
    for engine in three two; do trial check "$engine" "$case" 12; done
done
python -m benchmarks.device.opencl_matrix formulas "$work" > "$work/formulas.jsonl"
```

To inspect the stored results without loading a driver or the molecular packets, run

```bash
sha256sum --quiet -c devguide/evidence/opencl.sha256
python -S - <<'PY'
from pathlib import Path
import json
from statistics import median

def rows(name):
    path = Path(f"devguide/evidence/{name}.jsonl")
    return list(map(json.loads, path.read_text().splitlines()))

cuda = {(r["name"], r["backend"]): r for r in rows("retry_cuda")}
for r in rows("opencl_stress"):
    if r["backend"] == "opencl-probe":
        continue
    old = cuda[r["name"], r["backend"].removeprefix("opencl-").replace("opencl", "cuda")]
    for key in ("trace", "output", "repaired"):
        assert old[key] == r[key]
for r in rows("opencl_molecular"):
    full, resident = (median(r[k+"_ns"])/1e6 for k in ("full","resident"))
    print(r["name"], r["backend"], r["queries"], r["unresolved"], full, resident)
for r in rows("opencl_formulas"):
    print(r["name"], r["changes"])
PY
```
