# Reproducing the power determinant tests

See the [results](../../devguide/cofactor_results.md). Run from the
T-Rux root with Bash on Linux. Choose authorized cores and a free
device before running anything expensive on a shared host. The reference
used the OpenCASTp process monitor with physical cores on one socket.

## Stored measurements

```bash
sha256sum --quiet -c devguide/evidence/orientation.sha256
python benchmarks/cofactors.py devguide/evidence/cofactor_{first,second}.jsonl \
    --device devguide/evidence/cofactor_paired.jsonl
```

## CPU builds and paired runs

Follow the [evaluation environment](../../devguide/evaluation.md).
For the recorded comparison use [the original revision](https://git.uibcdf.org/MolI/trux/src/commit/ffc02c2092501f17d1659197ca7e8bf12384e9bf)
and its commands. The following comparison uses the current package
against the historical baseline.
Use separate source trees and Cargo targets for all variants. Start
with a new directory. These are the original core masks.

```bash
set -eu
work=$(mktemp -d)
prior=13eab060083a7fe1565170532648e0522846f745
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
for variant in original stage; do
    mkdir "$work/$variant"
done
git archive "$prior" | tar -x -C "$work/original"
cp -R Cargo.toml Cargo.lock src python "$work/stage/"
for variant in original stage; do
    (
        cd "$work/$variant"
        export CARGO_TARGET_DIR="$work/$variant-target"
        package=trux
        crate=t_rux
        if test "$variant" = original; then
            package=tetrarex
            crate=tetrarex
        fi
        lib="$work/$variant-lib/$package"
        mkdir -p "$lib"
        sha256sum src/*.rs
        taskset -c 10,11 cargo build --locked --offline --release --features python
        native=$(find "$CARGO_TARGET_DIR" -path "*/release/lib${crate}.so" -type f)
        cp "$native" "$lib/_native.so"
        cp "python/$package/"*.py "$lib/"
        sha256sum "$lib/"*
    )
done
export PYTHONPATH="$work/stage-lib"
shared=/fast_data_2/MolI/opencastp/local_data
chains="$shared/columnar-natural-recovery-2026-12-07"
inputs="$shared/whole-analysis-restored-2026-12-03/inputs"
qn="$chains/8glv-QN-input.npz"
ih="$chains/8glv-IH-input.npz"
cna="$inputs/5cna-input.npz"
hgr="$inputs/2hgr-input.npz"
bench() {
    local name=$1 cores=$2 packet=$3 rounds=$4
    shift 4
    nice -n 10 taskset -c "$cores" python benchmarks/regions.py "$packet" \
        --baseline "$work/original-lib/tetrarex" --identical --rounds "$rounds" \
        "$@" >> "$work/$name.jsonl"
}
first() { bench first 10-13 "$@"; }
first "$qn" 16 --profiles regular --threads 1 2 4
first "$ih" 16 --profiles regular --threads 1 4
first "$cna" 16 --profiles regular topology --threads 1 2 4
first "$hgr" 16 --profiles regular --threads 1 4
first "$qn" 8 --profiles connectivity topology --threads 1 4
first "$qn" 8 --profiles regular --threads 2 --execution cpu_dual
first "$qn" 8 --profiles regular --threads 2 4 --execution cpu
second() { bench second 16-19 "$@"; }
second "$qn" 16 --profiles regular --threads 4 2 1
second "$hgr" 8 --profiles regular --threads 4 1
second "$cna" 16 --profiles topology regular --threads 4 1
second "$ih" 8 --profiles regular --threads 4 1
second "$qn" 8 --profiles topology --threads 4 1
python benchmarks/cofactors.py "$work"/{first,second}.jsonl
taskset -c 10-13 python benchmarks/oracles.py --seeds 360 --two-cpu --spatial 2 4 \
    --spatial-limits --oracle ../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl \
    --case QN "$qn" --case IH "$ih" --case 2HGR "$hgr" --case 5CNA "$cna"
```

For the scheduling screen apply [the patch](../../devguide/evidence/cofactor_rounds.patch)
to a fresh prior source tree. Set `MIN` and `STEPS` from each record,
run one warm-up and five timed `regular` calls per setting and measure
release separately. The trace prints both parameters, deferred count,
prefix slots and excess region work. The latter sums the largest local
completion count times worker count minus all local completions at
each level. For the [packed pilot](../../devguide/evidence/cofactor_packed.patch),
patch a fresh current tree and compare with unmodified current using
`regions.py` with eight pairs per recorded configuration.

## Device comparison

Run the [CPU trace](README.md#cpu-trace) in a **new** scratch directory.
Keep its `work` variable for the next steps. These files contain original
integer signs. Three separate executables per precision compare the
prior method, the candidate and both together in one process.

```bash
for variant in three two paired; do
    dest="$work/$variant"
    mkdir "$dest"
    cp benchmarks/device/{replay.cpp,nvidia.hpp,power.h} "$dest/"
    if test "$variant" != two; then
        patch -R -p1 -d "$dest" <devguide/evidence/cofactor_gpu.patch
    fi
    if test "$variant" = paired; then
        cp benchmarks/device/power.h "$dest/two.h"
        patch -p1 -d "$dest" <devguide/evidence/cofactor_paired.patch
    else
        ln "$work"/*.trace "$dest/"
    fi
    for engine in cuda mixed; do
        flags=()
        if test "$engine" = mixed; then flags+=("-DTRX_MIXED"); fi
        /usr/local/cuda-12.9/bin/nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
            -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
            -arch=sm_75 -O3 --fmad=false --ftz=false -DTRX_CUDA "${flags[@]}" \
            -x cu "$dest/replay.cpp" -o "$dest/$engine"
        sha256sum "$dest/$engine"
    done
done
```

Select a single idle device by UUID. Check reservations and current
activity before each process as in the [device guide](README.md#device-selection-and-timing).
Use the following loop inside an exclusive allocation or supervise each
call with the site's admission controls. The first pass used both
standalone binaries, then a second pass ran the interleaved executable.

```bash
: "${CUDA_VISIBLE_DEVICES:?choose one authorized GPU by full UUID}"
export CUDA_VISIBLE_DEVICES
for phase in separate paired; do
    for run in first repeat; do
        cases=(stress-plain stress-weighted 5CNA-plain 5CNA-weighted QN-plain QN-weighted)
        engines=(cuda mixed)
        variants=(three two)
        if test "$run" = repeat; then
            cases=(QN-weighted QN-plain 5CNA-weighted 5CNA-plain)
            engines=(mixed cuda)
            variants=(two three)
        fi
        if test "$phase" = paired; then variants=(paired); fi
        for name in "${cases[@]}"; do
            for engine in "${engines[@]}"; do
                for variant in "${variants[@]}"; do
                    d="$work/$variant"
                    stem="$d/$run-$engine-$name"
                    nice -n 10 taskset -c 12 "$d/$engine" "$work/$name.trace" \
                        "$d/power.h" "$stem.raw" > "$stem.json"
                done
            done
        done
    done
done
python -m benchmarks.device.cofactor_replay "$work" > "$work/paired.jsonl"
python benchmarks/cofactors.py --device "$work/paired.jsonl"
```

The [OpenCL comparison](README.md#device-binaries) takes the current
header at run time. Use the six first-pass traces and the OpenCL-only
verification option. For the hybrid check follow [the face procedure](construction.md#cpu-construction-with-an-independent-face-pass)
on cores 10–13 with the current sources. Retire scratch after verifying
the results.
