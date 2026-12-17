# Sharing a cooperative CUDA grid between frames

16 December 2026 · Ixtlilton · GeForce RTX 2080 Ti · CUDA 12.9

With a fixed particle order and one weight vector, the new scheduler
saved **16.03%** in median paired time across 88 complete sequences.
It finished first in 80 of those pairs. The [previous constructor](block_results.md)
already shared device storage and cached candidate IDs. This experiment
changes the number of blocks working on each frame. It keeps the
single-frame scheduler and the public CPU API unchanged.

For a sustained stream on this GPU, start with **9 or 12 frames for
5CNA** and **3 frames for 8GLV chain QN**, with two pinned buffers
and candidate reuse. These are starting points from synthetic
displacements of two full structures. For a live calculation that
needs each result immediately, call `update(xyz)` as each frame arrives.
Avoid waiting for a batch just to reach the throughput in these tables.

## Latency and throughput

The [session](../benchmarks/device/stream.py) accepts a single XYZ
array of shape `(sites, 3)` or a chunk of shape `(frames, sites, 3)`.
It uploads weights once and owns the workspace until close. With
candidate reuse, the first successful seed stores earlier site IDs.
Later frames recompute distances, predicates, cells and hidden IDs.
Ordinary triangulation uses `weights=None`. The caller keeps particle
order fixed. One update returns the entire group at once.

[One-update measurements](evidence/resident_chunk_sweep.jsonl)
compare the previous 128-block configuration
with the new per-frame budget. Both use the same block-local marks,
no pinned buffers, binary64 input, mixed arithmetic, weights and a
primed candidate cache. Each size uses a prefix of the same sequence
after the seed. The last column counts the device allocation, including
the fixed candidate cache. The update time includes validation,
packing, transfers, synchronization and materialization in NumPy.
Initialization, seed, close and external comparisons are separate.

| Input | Frames | Previous ms/frame | New ms/frame | New ms/update | Device MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8GLV QN | 1 | 34.03 | 33.61 | 33.61 | 20.85 |
| 8GLV QN | 2 | 22.82 | 22.79 | 45.58 | 41.15 |
| 8GLV QN | 3 | 24.28 | 19.49 | 58.47 | 61.44 |
| 8GLV QN | 4 | 20.48 | 17.95 | 71.82 | 81.74 |
| 8GLV QN | 5 | 22.99 | 18.16 | 90.81 | 102.04 |
| 8GLV QN | 6 | 21.00 | 17.96 | 107.77 | 122.33 |
| 8GLV QN | 7 | 21.23 | 17.06 | 119.40 | 142.63 |
| 5CNA | 1 | 9.68 | 9.87 | 9.87 | 4.17 |
| 5CNA | 2 | 6.21 | 6.28 | 12.55 | 8.22 |
| 5CNA | 3 | 5.59 | 5.01 | 15.04 | 12.28 |
| 5CNA | 4 | 4.65 | 4.30 | 17.20 | 16.34 |
| 5CNA | 5 | 5.60 | 3.95 | 19.73 | 20.39 |
| 5CNA | 6 | 4.94 | 3.70 | 22.21 | 24.45 |
| 5CNA | 7 | 4.87 | 3.65 | 25.57 | 28.51 |
| 5CNA | 8 | 4.47 | 3.62 | 28.98 | 32.56 |
| 5CNA | 10 | 4.72 | 3.36 | 33.64 | 40.67 |
| 5CNA | 12 | 5.62 | 4.69 | 56.32 | 48.79 |
| 5CNA | 16 | 5.71 | 4.48 | 71.75 | 65.01 |
| 5CNA | 20 | 4.38 | 3.02 | 60.37 | 81.24 |
| 5CNA | 24 | 4.27 | 2.94 | 70.59 | 97.46 |
| 5CNA | 28 | 4.31 | 2.83 | 79.23 | 113.69 |
| 5CNA | 32 | 4.18 | 2.58 | 82.63 | 129.92 |
| 5CNA | 36 | 4.33 | 2.71 | 97.71 | 146.14 |

The new schedule won 84 of the 92 matched updates. Across sizes
of three or more frames the median of `100 × (1 − new / previous)`
was 26.14% for 5CNA and 18.35% for QN. At one and two frames both
schedules use the same widths on this device. Time per frame is
update latency divided by the number of frames. A seven-frame QN
update takes about 119 ms before any of those seven results is
available. Frame arrival time is outside these measurements.

## Processing the same sequence

The [sequence trials](evidence/resident_chunk_sequence.jsonl) keep
the amount of work fixed. Every row processes all 36 updates for
5CNA or all 12 for QN. A group of seven on QN ends with five
frames. The transfer policies use synchronous calls or two pinned
slots that can overlap copies with computation. The session returns
all frames in order after the last receive. Each column gives median
milliseconds per frame over four trials. The two builds alternate
which runs first. Both control and candidate use one host thread.

| Input | Frames per group | Direct, previous | Direct, new | Two slots, previous | Two slots, new |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 1 | 9.00 | 8.61 | 5.89 | 5.90 |
| 5CNA | 6 | 4.64 | 3.82 | 3.58 | 1.95 |
| 5CNA | 9 | 6.12 | 5.15 | 3.62 | 1.87 |
| 5CNA | 12 | 5.63 | 4.64 | 3.60 | 1.98 |
| 5CNA | 18 | 4.56 | 2.83 | 3.56 | 2.19 |
| 5CNA | 36 | 4.12 | 2.79 | 4.23 | 3.07 |
| 8GLV QN | 1 | 30.83 | 28.16 | 21.72 | 19.82 |
| 8GLV QN | 3 | 20.41 | 15.81 | 14.17 | 11.57 |
| 8GLV QN | 4 | 17.62 | 16.66 | 21.67 | 21.16 |
| 8GLV QN | 6 | 17.79 | 17.47 | 23.86 | 22.32 |
| 8GLV QN | 7 | 18.10 | 16.09 | 25.09 | 22.76 |

In the [rotation](evidence/resident_chunk_confirm.jsonl) we used only
the new schedule. Six settings each occupied every position once.
Each trial opened a fresh session, processed the seed, ran the whole
sequence and closed. The CUDA runtime and module were already warm.
The first three timing columns show the median, minimum and maximum
warm cost per updated frame in ms. Inclusive time adds opening, seed
and closing and divides by all 37 or 13 frames. External validation
runs outside the timers. Device and pinned host allocations are
shown separately in MiB. The CUDA context and returned NumPy arrays
are outside these figures.

| Input | Group | Slots | Median | Min | Max | Inclusive | Device | Pinned host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5CNA | 9 | 2 | 2.47 | 2.29 | 2.57 | 3.23 | 60.45 | 23.84 |
| 5CNA | 12 | 2 | 2.44 | 2.36 | 2.55 | 3.44 | 80.57 | 31.78 |
| 5CNA | 18 | 2 | 2.60 | 2.44 | 2.63 | 3.91 | 120.80 | 47.67 |
| 5CNA | 32 | 2 | 2.79 | 2.53 | 2.97 | 4.76 | 214.67 | 84.75 |
| 5CNA | 18 | 0 | 3.20 | 2.80 | 3.42 | 3.59 | 73.13 | 0.00 |
| 5CNA | 36 | 0 | 3.31 | 3.13 | 3.55 | 3.56 | 146.14 | 0.00 |
| 8GLV QN | 3 | 2 | 15.02 | 10.93 | 16.14 | 21.22 | 101.20 | 39.76 |
| 8GLV QN | 4 | 2 | 16.06 | 10.72 | 21.32 | 24.64 | 134.76 | 53.02 |
| 8GLV QN | 6 | 2 | 15.78 | 11.47 | 21.96 | 24.62 | 201.86 | 79.53 |
| 8GLV QN | 3 | 0 | 20.20 | 15.64 | 26.05 | 22.26 | 61.44 | 0.00 |
| 8GLV QN | 6 | 0 | 19.83 | 14.98 | 28.26 | 21.61 | 122.33 | 0.00 |
| 8GLV QN | 7 | 0 | 23.97 | 14.80 | 28.42 | 25.81 | 142.63 | 0.00 |

On 5CNA the groups of 9 and 12 were close. Nine used 25% less
device memory and had the lower median inclusive cost. For QN,
three with two slots had the lowest warm and inclusive medians.
The ranges overlap and host load varied. Two slots have room to
overlap work when several groups follow each other. The largest
possible group can leave little opportunity for this overlap.

## Scheduling rule

In the [cooperative launcher](../benchmarks/device/wave.cuh), define
`TRX_BATCH_BLOCKS=5` for the selected experimental policy. This is a
cap per streaming multiprocessor, applied to the device's occupancy
estimate for each kernel. The label `b5` in these records denotes that
cap. The older [grid experiment](grid_results.md) used build names
for fixed blocks per frame. Use separate build directories for the
two studies.

For multiple frames, compute a block budget equal to the SM count
times the smaller of the cap and the permitted blocks per SM. Divide
by the **active** batch size, round down and keep at least one block
per frame. Clip the result to the phase limit and remaining sites in
the launch. The existing occupancy check still splits the grid when
required. It rejects a launch that cannot fit one row. A partial
final group uses its own size. A single frame keeps the original
limit even inside a larger allocation.

The first 32 sites run serially within a frame. The election through
site 4,096 uses at most 64 blocks per frame. Later insertions use up
to 128 in double and mixed or 64 in single. Sharing can require more
rounds per frame while letting more independent frames progress
together. Changed admission order is allowed. The sign guards,
boundary certificates, mark storage and output contract are unchanged.

The [pilot](evidence/resident_chunk_pilot.jsonl) compared the previous
scheduler with caps of one through four on weighted groups of
4, 8, 16 and 32 frames for 5CNA and 3, 5 and 7 for QN.
We carried four into the broader sweep and tested five to allow
more blocks where occupancy permitted. The sweep recorded four
trials per build and alternated forward and reverse order.
The sequence study used five and the previous scheduler. We have
not enabled the experimental policy in public dispatch.

## Correctness and limits

- The [inputs](evidence/resident_chunk_inputs.jsonl) use the existing
  [trajectory generator](../benchmarks/device/trajectory.py) with
  seed 4539 and a final return to the starting coordinates.
  We regenerated all 100 frames across ordinary and weighted 5CNA
  and QN with strict CPU and Qhull references. The 5CNA test extends
  the older sequence by 12 updates. Removing those extra updates
  reproduces its earlier coordinates and geometry.
- For weighted QN at zero-based frame 9 the original uncentered Qhull
  result disagreed again. Centered Qhull matched the CPU mesh. The
  [exact check](../benchmarks/device/hint_reference.py) reproduced
  two accepted cells, three rejected alternatives and 72,378 tests
  against other sites. The reference builder requires the same recorded
  exception and rejects a new discrepancy.
- [Per-frame checks](../benchmarks/device/chunk_inputs.py) require
  positive orientation and the full list of hidden IDs. Four sorted
  16-bit IDs give a lossless key after validating the index range.
  Sorting these keys preserves multiplicity. Each returned mesh is
  checked against the CPU digest for that input position. All timed
  trials require zero recovery and finish with independent host arrays.
- The [additional matrix](evidence/resident_chunk_matrix.jsonl) tests
  both structures, ordinary and weighted geometry, double and mixed
  arithmetic and reuse on and off at widths 18 and 6. The
  [controls](evidence/resident_chunk_controls.jsonl) include single,
  double and mixed, seven-frame batches with 4,233 sites, 64 small
  frames, launch cuts, zero to two pinned slots, duplicate errors
  and an isolated flat seed. Every large single-precision control
  needed strict CPU recovery. Double and mixed completed the large
  controls on device, including the direct audits of independent
  insertions. The flat seed still required CPU recovery in its own
  frame. These checks exercise the private constructor on one NVIDIA
  GPU. Real dynamics, long-term candidate quality and hybrid scheduling
  remain separate studies.

## Reproduction

Use the repository root with NumPy, SciPy and the matching T-Rux
extension. Use `403e460` for the previous block-local marks manifest.

```bash
sha256sum --check --quiet devguide/evidence/chunk.sha256
python -m benchmarks.device.chunk_report
python -m pytest benchmarks/device/test_chunks.py
```

For fresh data use the [build setup](whole_results.md#reproduction)
through the `common` array, with a fresh Cargo target and scratch
directory. Set `cna` and `qn` as in that guide. Select one free GPU
by UUID, adjust the device architecture and use an available core
in place of 14. The following Bash commands keep new evidence in
scratch. For repeated runs avoid simultaneous use of the same device.

```bash
base=(-DTRX_PACKED_HINTS=4 -DTRX_FIXED_PEER -DTRX_NEIGHBORS
      -DTRX_RIDGE -DTRX_WAVE=64 -DTRX_HINTS=8 -DTRX_LATE_WAVE=128
      -DTRX_ELECT_UNTIL=4096 -DTRX_BLOCK_MARKS)
for name in overlay b1 b2 b3 b4 b5 audit_b4 audit_b5 audit_overlay; do
    label=${name#audit_}
    flags=()
    if [[ "$name" == audit_* ]]; then flags+=(-DTRX_AUDIT); fi
    if [[ "$label" != overlay ]]; then flags+=(-DTRX_BATCH_BLOCKS="${label#b}"); fi
    "${nvcc[@]}" "${common[@]}" "${base[@]}" "${flags[@]}" \
        "$PWD/benchmarks/device/resident.cu" -o "$work/cuda/$name.so"
done
sha256sum "$work/import/trux/"*.py "$work/import/trux/"*.so "$work/cuda/"*.so > "$work/binaries.sha256"
sha256sum --check --quiet "$work/binaries.sha256"
for f in "$cna" "$qn"; do
    python -m benchmarks.device.chunk_inputs "$f" > "$work/${f##*/}-ordinary.json"
    python -m benchmarks.device.chunk_inputs "$f" --weighted > "$work/${f##*/}-weighted.json"
done
measure_chunks() {
    local f=$1 kind=$2
    shift 2
    taskset -c 14 python -m benchmarks.device.chunks "$work/cuda" "$f" \
        "$work/${f##*/}-$kind.json" "$@"
}
{
    measure_chunks "$cna" weighted --builds overlay b1 b2 b3 b4 --widths 4 8 16 32
    measure_chunks "$qn" weighted --builds overlay b1 b2 b3 b4 --widths 3 5 7
} > "$work/pilot.jsonl"
sweep=(--builds overlay b4 b5 --repeats 4 --widths)
{
    measure_chunks "$qn" weighted "${sweep[@]}" 1 2 3 4 5 6 7
    measure_chunks "$cna" weighted "${sweep[@]}" 1 2 3 4 5 6 7 8 10 12 16 20 24 28 32 36
} > "$work/sweep.jsonl"
seq=(--builds b5 overlay --sequence --repeats 4 --buffers)
{
    measure_chunks "$cna" weighted "${seq[@]}" 0 --widths 1 6 9 12 18 36
    measure_chunks "$qn" weighted "${seq[@]}" 2 --widths 7 6 4 3 1
    measure_chunks "$qn" weighted "${seq[@]}" 0 --widths 1 3 4 6 7
    measure_chunks "$cna" weighted "${seq[@]}" 2 --widths 36 18 12 9 6 1
} > "$work/sequence.jsonl"
taskset -c 14 python -m benchmarks.device.chunk_controls "$work/cuda" > "$work/controls.jsonl"
for f in "$cna" "$qn"; do
    taskset -c 14 python -m benchmarks.device.chunk_confirm "$work/cuda" "$f" \
        "$work/${f##*/}-weighted.json"
done > "$work/confirm.jsonl"
for f in "$cna" "$qn"; do
    width=18
    if [[ "$f" == "$qn" ]]; then width=6; fi
    for kind in ordinary weighted; do
        for mode in double mixed; do
            for rank in cached fresh; do
                flags=()
                if [[ "$rank" == fresh ]]; then flags+=(--fresh); fi
                measure_chunks "$f" "$kind" --builds b5 overlay --widths "$width" \
                    --mode "$mode" --repeats 2 "${flags[@]}"
            done
        done
    done
done > "$work/matrix.jsonl"
```

The offline report checks the recorded native digest against the
[earlier build](evidence/resident_block.jsonl). When reviewing a new
build, verify the source and native library together before comparing
digests. Keep new measurements and the original records separate.
