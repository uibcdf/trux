# Resident CUDA sessions on saved molecular dynamics frames

20 December 2026 · Ixtlilton · Xeon E5-2630 v4 · RTX 2080 Ti · CUDA 12.9

## Results

Across twelve cases, a session with a one-frame workspace and no
transfer slots reduced time to the first output by a median of
**28.19%**. The median reduction for whole live sessions was **3.31%**.
Across the 24 cases alternating individual calls and chunks, deferral
reduced time to the first result by a median of **21.87%**. Median
whole-session savings were **0.23%**. The same policy advanced the
first result in all 24 cases and increased the median time of the
first chunk by **4.91%** across the cases.

All frames completed on the GPU in double and mixed precision.
In single precision every GPU-attempted frame required strict CPU
recovery. In the hybrid tests the CPU workers also constructed
their assigned frames directly. The performance of single precision
here reflects that recovery cost.

The spatial order improved weighted update latency by **14.10%**
on villin and **12.95%** on rhodopsin against a fixed random shuffle.
The cache for nearest prior-site candidates had a smaller effect.
On this device the mixed GPU route used about **39–40%** of the
four-worker CPU time on the rhodopsin sequence. It was closer to the
CPU on villin, especially in the ordinary case.

## Inputs and independent controls

| Input | Retained atoms | Saved frames | Frame interval |
| --- | ---: | ---: | ---: |
| Chicken villin | 299 | 20 | 100 ps |
| Bovine rhodopsin | 2,720 | 51 | 20 ps |

The trajectories are bundled in MolSysMT at revision
`823f6f4a14084bad129ccf8bf430a821f8f6e075`. Use the villin HDF5
file and the rhodopsin TRR plus its matching PDB. MDTraj 1.11.2
makes molecules whole before extraction. The selection contains
all protein heavy atoms in file order. Frames retain their original
indices and time. The receiver uses Euclidean geometry on the
selected coordinates. The maximum absolute displacement between
saved frames was 4.98 nm in villin and 0.62 nm in rhodopsin. Most of
the largest villin step is an overall translation across the box.
No registration or smoothing is applied.

PyUnitWizard 0.29.5+5.g4b68ca4 converts from nm to Å for the weighted
case. The preparation assigns fixed element radii of 1.70 Å for C,
1.55 Å for N, 1.52 Å for O and 1.80 Å for S. It adds a 1.4 Å probe
and squares the sum. This defines the inputs of the experiment.
The ordinary case uses nm. The single-precision route rounds the
prepared arrays to binary32. The CPU oracle then widens those
actual input values before construction. Thus each precision is
verified on the values it receives.

The strict CPU path and SciPy/Qhull agree on all 426 reference
cases. Each timed comparison checks every mesh against the matching
reference, including hidden sites, positive orientation, and original
atom and frame indices. Preparation and verification occur outside
the measured regions. Source hashes, original times and output
digests are in the [reference records](evidence/resident_real_refs.jsonl).
The implementation is in [trajectory_inputs.py](../benchmarks/device/trajectory_inputs.py).

## Individual updates

Each session opens, constructs the first frame, processes the
remaining frames in order and closes. One host core serves CUDA.
The eager layout reserves space for four frames and two noncompact
transfer slots. Direct reserves one frame and no slots. Both use the same
fixed spatial plan and cached candidates. Four paired runs rotate
the order. The CUDA context is warm. Elapsed times are in ms.
The percentage columns use median paired savings and count faster
pairs. The two time medians may refer to different pairs.
The [live records](evidence/resident_real_live.jsonl) include both
device and pinned memory.

| Input | Precision | First eager | Direct | Saving | Session eager | Direct | Saving | Direct update | CPU recoveries | Direct GPU MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Villin weighted | single | 3.65 | 2.55 | +28.07% (4/4) | 24.87 | 23.83 | +6.39% (3/4) | 1.09 | 20/20 | 0.17 |
| Villin weighted | double | 3.93 | 3.11 | +23.30% (4/4) | 33.82 | 37.85 | +3.71% (3/4) | 1.81 | 0/20 | 0.17 |
| Villin weighted | mixed | 3.29 | 2.46 | +25.01% (4/4) | 26.82 | 25.68 | +4.26% (4/4) | 1.20 | 0/20 | 0.17 |
| Villin ordinary | single | 3.03 | 2.16 | +29.02% (4/4) | 23.47 | 22.21 | +5.71% (4/4) | 0.99 | 20/20 | 0.17 |
| Villin ordinary | double | 3.66 | 2.61 | +28.30% (4/4) | 33.19 | 31.59 | +4.53% (4/4) | 1.51 | 0/20 | 0.17 |
| Villin ordinary | mixed | 3.23 | 2.33 | +27.64% (4/4) | 26.46 | 25.05 | +5.36% (4/4) | 1.19 | 0/20 | 0.17 |
| Rhodopsin weighted | single | 14.08 | 12.25 | +14.34% (4/4) | 484.55 | 482.75 | +0.54% (3/4) | 9.27 | 51/51 | 1.53 |
| Rhodopsin weighted | double | 8.44 | 5.69 | +32.30% (4/4) | 204.79 | 199.85 | +2.43% (4/4) | 3.87 | 0/51 | 1.57 |
| Rhodopsin weighted | mixed | 7.34 | 4.77 | +34.97% (4/4) | 166.06 | 161.18 | +2.90% (4/4) | 3.09 | 0/51 | 1.57 |
| Rhodopsin ordinary | single | 13.74 | 11.10 | +18.35% (4/4) | 466.26 | 460.24 | +1.99% (3/4) | 8.91 | 51/51 | 1.53 |
| Rhodopsin ordinary | double | 8.32 | 5.37 | +35.76% (4/4) | 198.99 | 193.60 | +2.89% (4/4) | 3.73 | 0/51 | 1.57 |
| Rhodopsin ordinary | mixed | 7.50 | 4.79 | +36.15% (4/4) | 164.92 | 160.13 | +2.87% (4/4) | 3.06 | 0/51 | 1.57 |

## Individual updates followed by chunks

The first frame is followed by two single calls, two chunks and
a final single call. Villin has two chunks of eight frames.
Rhodopsin has chunks of 23 and 24. Both layouts reserve work for
four active device frames and up to two compact transfer slots.
The CPU worker budget in the hybrid route is three and the host
processes three frames of each chunk. Both routes use the same
batch library. Four rotations vary trial positions. Deferred
allocation occurs in the first eligible pipelined call. Single
precision repeatedly failed to prime the cache on these inputs,
so deferred sessions remained synchronous with zero pinned bytes.
The [combined records](evidence/resident_real.jsonl) record actual
device recovery and allocation after each call.

| Input | Precision | Route | First eager | Deferred | Saving | First chunk eager | Deferred | Saving | Second chunk eager | Deferred | Saving | Session eager | Deferred | Saving | Recovered GPU frames | Deferred pinned MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Villin weighted | single | GPU | 4.04 | 3.10 | +24.04% (4/4) | 7.86 | 8.34 | -4.16% (1/4) | 7.91 | 7.94 | -1.03% (2/4) | 23.90 | 22.75 | +3.83% (3/4) | 20 | 0.00 |
| Villin weighted | single | Hybrid | 3.98 | 2.79 | +27.02% (4/4) | 7.43 | 7.22 | +5.92% (2/4) | 6.91 | 5.95 | +7.17% (3/4) | 23.59 | 20.00 | +10.54% (3/4) | 14 | 0.00 |
| Villin weighted | double | GPU | 4.40 | 3.39 | +19.59% (4/4) | 5.78 | 6.68 | -16.91% (0/4) | 5.89 | 5.92 | +0.19% (2/4) | 22.06 | 22.24 | -0.19% (2/4) | 0 | 0.22 |
| Villin weighted | double | Hybrid | 4.21 | 3.12 | +22.99% (4/4) | 5.40 | 5.96 | -20.72% (1/4) | 4.54 | 4.43 | +1.13% (3/4) | 20.56 | 19.48 | -1.02% (2/4) | 0 | 0.22 |
| Villin weighted | mixed | GPU | 3.42 | 2.46 | +26.86% (4/4) | 2.98 | 4.04 | -35.34% (0/4) | 2.98 | 2.97 | +0.69% (3/4) | 13.66 | 13.72 | -0.41% (1/4) | 0 | 0.22 |
| Villin weighted | mixed | Hybrid | 3.47 | 2.57 | +26.81% (4/4) | 3.28 | 4.48 | -37.54% (0/4) | 2.74 | 2.74 | +0.43% (2/4) | 14.01 | 14.55 | -3.47% (0/4) | 0 | 0.22 |
| Villin ordinary | single | GPU | 3.70 | 2.44 | +35.76% (4/4) | 7.92 | 8.17 | -1.62% (2/4) | 7.64 | 7.58 | +0.97% (2/4) | 22.94 | 22.05 | +7.65% (4/4) | 20 | 0.00 |
| Villin ordinary | single | Hybrid | 3.79 | 2.51 | +31.34% (4/4) | 6.41 | 6.28 | +0.01% (2/4) | 5.69 | 5.48 | +3.48% (3/4) | 20.16 | 17.97 | +8.76% (4/4) | 14 | 0.00 |
| Villin ordinary | double | GPU | 3.84 | 2.77 | +26.82% (4/4) | 4.47 | 5.59 | -24.97% (0/4) | 4.57 | 4.59 | -0.69% (1/4) | 17.98 | 18.07 | -0.42% (1/4) | 0 | 0.22 |
| Villin ordinary | double | Hybrid | 3.86 | 2.76 | +28.52% (4/4) | 4.36 | 5.59 | -26.94% (0/4) | 3.89 | 3.92 | -0.72% (1/4) | 17.75 | 17.78 | +0.49% (3/4) | 0 | 0.22 |
| Villin ordinary | mixed | GPU | 3.99 | 2.54 | +32.70% (4/4) | 2.94 | 4.19 | -43.20% (0/4) | 2.87 | 2.90 | -0.57% (1/4) | 14.05 | 13.87 | -1.13% (2/4) | 0 | 0.22 |
| Villin ordinary | mixed | Hybrid | 3.97 | 2.59 | +35.09% (4/4) | 3.36 | 4.71 | -40.46% (0/4) | 2.77 | 2.73 | +1.70% (4/4) | 14.77 | 14.61 | +0.68% (3/4) | 0 | 0.22 |
| Rhodopsin weighted | single | GPU | 12.88 | 11.40 | +11.49% (4/4) | 211.92 | 209.57 | +0.89% (4/4) | 222.67 | 220.33 | +1.38% (3/4) | 477.21 | 469.80 | +1.24% (4/4) | 51 | 0.00 |
| Rhodopsin weighted | single | Hybrid | 12.97 | 11.48 | +11.03% (4/4) | 185.18 | 186.06 | -0.39% (2/4) | 197.32 | 197.07 | -0.00% (2/4) | 424.60 | 422.70 | +0.19% (2/4) | 45 | 0.00 |
| Rhodopsin weighted | double | GPU | 7.01 | 5.80 | +18.64% (4/4) | 36.18 | 38.10 | -4.08% (1/4) | 37.52 | 38.13 | -0.07% (1/4) | 92.98 | 94.39 | -0.42% (1/4) | 0 | 1.99 |
| Rhodopsin weighted | double | Hybrid | 7.03 | 5.85 | +15.98% (4/4) | 32.20 | 33.89 | -5.42% (0/4) | 34.35 | 34.37 | -0.12% (2/4) | 86.36 | 86.68 | -0.97% (1/4) | 0 | 1.99 |
| Rhodopsin weighted | mixed | GPU | 6.84 | 5.88 | +16.99% (4/4) | 27.63 | 28.94 | -5.38% (0/4) | 28.98 | 29.08 | -0.04% (2/4) | 75.06 | 75.76 | -0.83% (1/4) | 0 | 1.99 |
| Rhodopsin weighted | mixed | Hybrid | 7.72 | 6.26 | +21.75% (4/4) | 28.42 | 29.70 | -4.58% (0/4) | 31.68 | 31.63 | +0.16% (3/4) | 82.09 | 81.67 | +0.20% (2/4) | 0 | 1.99 |
| Rhodopsin ordinary | single | GPU | 13.22 | 11.68 | +9.14% (4/4) | 205.42 | 203.50 | +0.73% (2/4) | 214.64 | 215.11 | -0.77% (1/4) | 462.06 | 457.07 | +0.56% (2/4) | 51 | 0.00 |
| Rhodopsin ordinary | single | Hybrid | 12.78 | 11.06 | +14.03% (4/4) | 180.87 | 178.08 | +1.99% (3/4) | 188.25 | 191.68 | -1.70% (0/4) | 410.34 | 408.74 | +0.39% (3/4) | 45 | 0.00 |
| Rhodopsin ordinary | double | GPU | 6.88 | 5.36 | +22.00% (4/4) | 36.24 | 37.05 | -2.05% (1/4) | 37.73 | 37.09 | +1.62% (4/4) | 93.11 | 91.62 | +1.74% (3/4) | 0 | 1.99 |
| Rhodopsin ordinary | double | Hybrid | 6.88 | 5.62 | +18.98% (4/4) | 31.50 | 33.24 | -5.65% (0/4) | 33.89 | 33.94 | -0.20% (1/4) | 84.82 | 85.45 | -0.79% (1/4) | 0 | 1.99 |
| Rhodopsin ordinary | mixed | GPU | 7.52 | 5.63 | +20.48% (4/4) | 31.97 | 28.82 | -3.81% (1/4) | 33.40 | 28.76 | -0.40% (1/4) | 86.86 | 74.95 | +0.34% (2/4) | 0 | 1.99 |
| Rhodopsin ordinary | mixed | Hybrid | 7.67 | 6.17 | +19.09% (4/4) | 28.17 | 29.57 | -5.24% (0/4) | 31.34 | 31.29 | -0.19% (1/4) | 81.25 | 81.04 | +0.26% (2/4) | 0 | 1.99 |

## Comparison with CPU

These are the complete sessions in ms with the interleaved call
pattern. Mixed precision uses the same input values as CPU double.
CPU1 constructs every mesh strictly on one core. CPU4 uses up to
four workers on independent frames inside chunks, and the serial
constructor for an individual call. Host allocation and worker
startup count toward total time. The two CPU repeats ran separately
after the GPU study on the same available cores. CPU measurements
are in the [matched records](evidence/resident_real_cpu.jsonl).

| Input | CPU1 | CPU4 | GPU eager | GPU deferred | Hybrid eager | Hybrid deferred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Villin weighted | 24.75 | 16.53 | 13.66 | 13.72 | 14.01 | 14.55 |
| Villin ordinary | 22.88 | 14.18 | 14.05 | 13.87 | 14.77 | 14.61 |
| Rhodopsin weighted | 484.52 | 193.23 | 75.06 | 75.76 | 82.09 | 81.67 |
| Rhodopsin ordinary | 468.78 | 190.46 | 86.86 | 74.95 | 81.25 | 81.04 |

## Spatial order and candidate reuse

All runs here use weighted mixed-precision frames, a one-frame
workspace, and zero transfer slots. Both spatial and random ordering
retain the first four atoms. The seeded shuffle distributes the
others without using positions. Both maps are computed once from
the first frame. The [map comparison](evidence/resident_real_order.jsonl)
retains all frame results.

| Input | Shuffle update | Spatial update | Saving | Shuffle session | Spatial session | Saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Villin weighted | 1.40 | 1.20 | +14.10% (4/4) | 29.64 | 25.80 | +12.89% (4/4) |
| Rhodopsin weighted | 3.61 | 3.13 | +12.95% (4/4) | 186.47 | 161.31 | +13.17% (4/4) |

Holding that spatial map fixed, prepare candidate seeds on every
frame or keep the identities from the first successful frame. All
subsequent coordinates and weights go through the same constructor.
The [cache comparison](evidence/resident_real_hints.jsonl) includes
planning and close in the session times.

| Input | Fresh update | Cached update | Saving | Fresh session | Cached session | Saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Villin weighted | 1.20 | 1.21 | -1.00% (1/4) | 25.56 | 25.72 | -0.60% (1/4) |
| Rhodopsin weighted | 3.18 | 3.10 | +3.16% (3/4) | 163.83 | 159.56 | +2.92% (3/4) |

An instrumented binary repeats the first and last frame for each
input in original file order, a seeded shuffle and the spatial map.
The shuffle and the spatial map use the first frame throughout.
A full scan visits every slot up to the current mesh size. Counts
include attempts that lost the election. The timed file-order study
on rhodopsin was interrupted after 82 seconds during the second
case. The bounded audits completed and expose the growth in work.
The timing comparison uses completed runs. Source and
process details accompany the [audit](evidence/resident_real_audit.jsonl)
and [resource records](evidence/resident_real_resources.jsonl).

| Input | Frame index | Order | Rounds | Rejected or deferred | Full scans | Slots scanned | Predicate retries |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Villin weighted | 0 | file | 144 | 7810 | 3555 | 2690190 | 32194 |
| Villin weighted | 0 | shuffle | 35 | 1661 | 7 | 1475 | 622 |
| Villin weighted | 0 | spatial | 29 | 1340 | 0 | 0 | 296 |
| Villin weighted | 19 | file | 117 | 6299 | 2326 | 1377667 | 19750 |
| Villin weighted | 19 | shuffle | 36 | 1703 | 18 | 3214 | 678 |
| Villin weighted | 19 | spatial | 29 | 1337 | 0 | 0 | 385 |
| Rhodopsin weighted | 0 | file | 1052 | 63563 | 23821 | 155584296 | 36342407 |
| Rhodopsin weighted | 0 | shuffle | 100 | 3605 | 2 | 470 | 2984 |
| Rhodopsin weighted | 0 | spatial | 88 | 2860 | 0 | 0 | 2093 |
| Rhodopsin weighted | 50 | file | 1144 | 69340 | 27521 | 209854282 | 47670036 |
| Rhodopsin weighted | 50 | shuffle | 99 | 3558 | 0 | 0 | 2926 |
| Rhodopsin weighted | 50 | spatial | 88 | 2882 | 2 | 324 | 2061 |

## Scope

These are two short trajectories, with one device and fixed inputs
of two sizes. The study covers private T-Rux cells and hidden IDs.
Consumer qualification also needs larger trajectories with motion
and chemistry representative of each application, plus the geometry
and measurements that each consumer requests. The recorded fallback
behavior remains relevant when selecting a precision policy.

## Reproduction

The previous manifest belongs to `2f61f75`. Offline replay checks
the measurement and geometry records using the existing Python test
environment. Verify the files with the [manifest](evidence/real_stream.sha256).

```bash
sha256sum --quiet -c devguide/evidence/real_stream.sha256
python -m benchmarks.device.real_report
python -m pytest --receptor=llm tests benchmarks
```

For fresh measurements, follow the isolated setup through the
definition of `common`. Set `demo` to the path of the MolSysMT
`molsysmt/data` directory. Use the data revisions and reader
versions above. Check scheduler reservations and device load.
Choose an available GPU by UUID and adjust the four physical
cores to the test host. Steps are based on the [isolated build](whole_results.md#reproduction).

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_PACK_ONE)
build_completion() {
    local dir=$1 name=$2 start=$3 cut=$4
    shift 4
    "${nvcc[@]}" "${common[@]}" "${base[@]}" -DTRX_ELECT_UNTIL="$start" \
        -DTRX_LATE_WAVE=256 -DTRX_BLOCK_MARKS -DTRX_BATCH_BLOCKS=5 \
        -DTRX_WIDEN_AFTER="$cut" -DTRX_STAR_SHELL -DTRX_EARLY_READ \
        -DTRX_ROUND_VOTE "$@" -Xptxas=-v \
        "$dir/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
}
build_completion "$PWD" rotate 4096 8192
build_completion "$PWD" batch 4096 8192 -DTRX_DEFER_FINISH
build_completion "$PWD" audit_trajectory 4096 8192 -DTRX_AUDIT
rustc --edition 2024 -D warnings -C opt-level=3 --crate-type=cdylib \
    benchmarks/device/planner.rs -o "$work/cuda/planner.so"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -shared -fPIC \
    benchmarks/device/collect.cpp -o "$work/cuda/collect.so"
sha256sum "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/frozen.sha256"
live_run() {
    local name=$1
    shift
    sha256sum --quiet -c "$work/frozen.sha256"
    nice -n 10 taskset -c 10-13 python "$@" > "$work/$name.jsonl"
}
mkdir -p "$work/arrays"
nice -n 10 taskset -c 3 python -m benchmarks.device.trajectory_inputs \
    "$demo" "$work/arrays" > "$work/refs.jsonl"
live_run villin-live -m benchmarks.device.real_stream "$work/cuda" "$work/arrays" "$work/refs.jsonl" villin live
sleep 2
live_run rhodopsin-live -m benchmarks.device.real_stream "$work/cuda" "$work/arrays" "$work/refs.jsonl" rhodopsin live
sleep 2
live_run rhodopsin-combined -m benchmarks.device.real_stream "$work/cuda" "$work/arrays" "$work/refs.jsonl" rhodopsin combined
sleep 2
cat "$work"/{villin,rhodopsin}-live.jsonl > "$work"/live.jsonl
cat "$work"/{villin,rhodopsin}-combined.jsonl > "$work"/timed.jsonl
live_run order -m benchmarks.device.real_ordering "$work/cuda" "$work/arrays" "$work/refs.jsonl"
live_run audit -m benchmarks.device.real_ordering "$work/cuda" "$work/arrays" "$work/refs.jsonl" --audit
live_run hints -m benchmarks.device.real_ordering "$work/cuda" "$work/arrays" "$work/refs.jsonl" --hints
for name in villin rhodopsin; do
    nice -n 10 taskset -c 10-13 python -m benchmarks.device.real_stream \
        "$work/cuda" "$work/arrays" "$work/refs.jsonl" "$name" cpu > "$work/$name-cpu.jsonl"
done
cat "$work"/{villin,rhodopsin}-cpu.jsonl > "$work/cpu.jsonl"
python -m benchmarks.device.real_report --directory "$work"
```
