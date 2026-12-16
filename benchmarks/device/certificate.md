# Reproducing the weighted certificate comparison

For the [recorded study](../../devguide/certificate_results.md), use
TetraRex commit `13eab060083a7fe1565170532648e0522846f745`.
Running the commands below here will use the current CPU filter.
Run from the
TetraRex checkout with Bash, the local development environment and
offline Cargo dependencies. Keep each source tree and target separate.
The consumer input was a development snapshot. Check its manifest
before creating any copies. A clean checkout of the base commit alone
does not contain all those files. Review differences and make a new
study for a changed receiver. No checkout is edited by these commands.

## Read the recorded results

```bash
sha256sum --quiet -c devguide/evidence/cofactor.sha256
python benchmarks/device/report_certificate.py
```

## Fresh proposals

Use permitted physical cores on the current machine. These are the
reference affinities on Ixtlilton. The shared inputs stay outside Git.
Use scratch for all new files and retire it after checking the results.

```bash
set -eu
work=$(mktemp -d)
root=$PWD
consumer=$(realpath ../opencastp)
(cd "$consumer" && sha256sum --quiet -c "$root/devguide/evidence/certificate_consumer.sha256")
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONPATH="$work/original-lib"
mkdir -p "$work/original" "$PYTHONPATH/tetrarex" "$work/proposals"
cp -R Cargo.toml Cargo.lock src python "$work/original/"
(
    cd "$work/original"
    export CARGO_TARGET_DIR="$work/original-target"
    taskset -c 10,11 cargo build --offline --locked --release --features python
    lib=$(find "$CARGO_TARGET_DIR" -path '*/release/libtetrarex.so' -type f)
    cp "$lib" "$PYTHONPATH/tetrarex/_native.so"
    cp python/tetrarex/*.py "$PYTHONPATH/tetrarex/"
    sha256sum "$PYTHONPATH/tetrarex/"*
)
shared=/fast_data_2/MolI/opencastp/local_data
chains="$shared/columnar-natural-recovery-2026-12-07"
inputs="$shared/whole-analysis-restored-2026-12-03/inputs"
taskset -c 10-13 python benchmarks/device/proposals.py "$work/proposals" \
    --case 5CNA "$inputs/5cna-input.npz" --case QN "$chains/8glv-QN-input.npz" \
    --case IH "$chains/8glv-IH-input.npz" --case 2HGR "$inputs/2hgr-input.npz" \
    > "$work/certificate_inputs.jsonl"
python - "$work" <<'PY'
import json, sys
from pathlib import Path
def identity(folder):
    records = (folder / "certificate_inputs.jsonl").read_text().splitlines()
    return [(r["case"], r["frame"], r["packet"], r["canonical"]) for r in map(json.loads, records)]
assert identity(Path(sys.argv[1])) == identity(Path("devguide/evidence"))
PY
```

## CPU comparison

Build this executable first. It requires no CUDA installation. The
producer above generated the proposals once for all routes. The CPU
receiver consumes only the files. Any call to the device aborts it.

```bash
build_receiver() {
    local variant=$1
    shift
    python benchmarks/device/prepare_certificate.py "$consumer" "$work/$variant" "$@"
    (
        cd "$work/$variant/core"
        sha256sum ../src/regular_mesh_certificate.rs examples/certificate.rs
        export CARGO_TARGET_DIR="$work/$variant-target"
        taskset -c 10,11 cargo build --offline --locked --release --example certificate
    )
    bin=$(find "$work/$variant-target" -path '*/examples/certificate' -type f)
    sha256sum "$bin"
}
build_receiver standalone --cpu-only
ldd "$bin"
run_series() {
    local name=$1 cores=$2 workers=$3 rounds=$4
    shift 4
    (cd "$work/proposals" && nice -n 10 taskset -c "$cores" prlimit --core=0 -- \
        "$bin" "$workers" "$rounds" "$@") > "$work/certificate_$name.jsonl"
}
run_series cpu1 10 1 4 {5CNA,QN,IH,2HGR}-{0,1,2,3}.bin
run_series cpu2 12,13 2 4 {5CNA,QN,IH,2HGR}-{0,1,2,3}.bin
run_series cpu4 14-17 4 4 {5CNA,QN,IH,2HGR}-{0,1,2,3}.bin
```

## Optional hybrid comparison

Use the same shell. Select one idle, authorized GPU by its full UUID.
Check reservations and activity before each series. On the reference
host, the monitor in OpenCASTp also supervised child processes, memory,
pressure and time limits. The following commands show the workload.

```bash
export CUDA_CACHE_PATH="$work/cudacache"
cuda=/usr/local/cuda-12.9
taskset -c 10,11 "$cuda/bin/nvcc" -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
    -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
    -Xcompiler -fPIC --shared -arch=sm_75 -O3 --fmad=false --ftz=false \
    benchmarks/device/faces.cu -o "$work/faces.so"
ln -s faces.so "$work/libfaces.so"
sha256sum "$work/faces.so"
export LD_LIBRARY_PATH="$work:$cuda/lib64:${LD_LIBRARY_PATH:-}"
export RUSTFLAGS="-L native=$work"
build_receiver compare
: "${CUDA_VISIBLE_DEVICES:?Select one authorized GPU by full GPU- UUID}"
export CUDA_VISIBLE_DEVICES
check_free() {
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
    local busy
    busy=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
    test -z "$busy"
}
check_free
run_series primary 10-13 4 3 {5CNA,QN,IH,2HGR}-{0,1,2,3}.bin
check_free
run_series second 14-17 4 3 {2HGR,IH,QN,5CNA}-{3,2,1,0}.bin
check_free
run_series serial 12 1 2 {5CNA,QN,IH,2HGR}-0.bin
python benchmarks/device/report_certificate.py "$work"
```

The report checks the recorded series structure and control totals.
The executable itself checks complete results and error variants before
a run is accepted. For a CPU-only rerun use
`python benchmarks/device/report_certificate.py --cpu-only "$work"`.
