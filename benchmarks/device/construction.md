# Reproducing the construction experiments

See [the results](../../devguide/construction_results.md). Run from the
repository root on Linux with the development environment, local Rust
dependencies and prepared OpenCASTp controls available. Choose authorized
physical cores and limit native thread counts as in the
[device guide](README.md). The example uses the reference CPU numbers.
Record the source and native digests before timing. Retire scratch
directories after retaining the required evidence.

## CPU insertion

```bash
set -eu
work=$(mktemp -d)
export CARGO_INCREMENTAL=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
sha256sum --quiet -c devguide/evidence/construction.sha256
shared=/fast_data_2/MolI/opencastp/local_data
chains="$shared/columnar-natural-recovery-2026-12-07"
inputs="$shared/whole-analysis-restored-2026-12-03/inputs"
qn="$chains/8glv-QN-input.npz"
cna="$inputs/5cna-input.npz"
for name in original mixed face; do
    mkdir "$work/$name"
    cp -R src python Cargo.toml Cargo.lock "$work/$name/"
done
patch -p1 -d "$work/mixed" <devguide/evidence/construction_mixed.patch

build_variant() (
    cd "$work/$1"
    export CARGO_TARGET_DIR="$work/$1-target"
    export PYTHONPATH="$work/$1-lib"
    sha256sum src/*.rs
    nice -n 10 taskset -c 10,11 cargo build --offline --locked --release --features python -j2
    native=$(find "$CARGO_TARGET_DIR" -path '*/release/libtetrarex.so')
    mkdir -p "$PYTHONPATH/tetrarex"
    cp "$native" "$PYTHONPATH/tetrarex/_native.so"
    cp python/tetrarex/*.py "$PYTHONPATH/tetrarex/"
    sha256sum "$PYTHONPATH/tetrarex/"*
    python -c 'import tetrarex as trx; print(trx._native.__file__)'
)
build_variant original
build_variant mixed
export PYTHONPATH="$work/mixed-lib"
(cd "$work/mixed" && CARGO_TARGET_DIR="$work/mixed-target" cargo test --offline --locked --release --lib -j2)
four() { nice -n 10 taskset -c 10,11,12,13 "$@"; }
four python -m pytest --receptor=llm -o cache_dir="$work/pytest" tests/test_geometry.py tests/test_profiles.py
four python benchmarks/oracles.py --seeds 360 --two-cpu --spatial 2 4 \
    --oracle ../opencastp/devguide/artifacts/powertet_oracle_2026_12_15.jsonl \
    --case QN "$qn" --case 5CNA "$cna" --case 2HGR "$inputs/2hgr-input.npz" \
    --case IH "$chains/8glv-IH-input.npz"
for packet in "$cna" "$qn"; do
    options=("$packet" --baseline "$work/original-lib/tetrarex" --rounds 8 --identical)
    four python benchmarks/regions.py "${options[@]}" --profiles connectivity regular --threads 1 2 4
    for engine in cpu_dual cpu; do
        four python benchmarks/regions.py "${options[@]}" --profiles regular --threads 2 --execution "$engine"
    done
done
```

The [records](../../devguide/evidence/construction_cpu.jsonl) add the
case name to each row. To reproduce the first-pass comparison, follow
[CPU trace](README.md#cpu-trace) with a fresh workspace. Copy `src`
from the patched mixed build in place of the original. In the copied
`src/probe.rs` insert the following just before `let f = Filters::<W>::new`.

```rust
    let first: Vec<_> = queries.iter().map(|&ids| super::first_pass::<W>(&p, &w, ids).map(code).unwrap_or(0)).collect();
    std::fs::write(format!("{prefix}.signs"), first).unwrap();
```

The capture executable checks every replay against arbitrary-precision
signs. Compare SHA-256 of each `.signs` file and its zero byte count to
`output` and `unresolved` for the same `probe` trace in
[the CUDA study](../../devguide/evidence/precision_gpu.jsonl).
These are `first_pass` and `deferred` in
[the Rust records](../../devguide/evidence/construction_signs.jsonl).

## CPU construction with an independent face pass

Use the unmodified `face` copy from the first block. This experiment
adds a private verification method to a disposable extension. It leaves
the producer's original FP64 constructor in place.

```bash
cp benchmarks/device/faces.rs "$work/face/src/"
printf '\n#[path = "faces.rs"]\npub(crate) mod faces;\n' >>"$work/face/src/predicates.rs"
sed -i '/^fn _native(m: /a\    m.add_function(wrap_pyfunction!(crate::predicates::faces::face_signs, m)?)?;' "$work/face/src/python.rs"
build_variant face
export PYTHONPATH="$work/face-lib"
nvcc -std=c++17 -ccbin /opt/apps/gcc/11.4.0/bin/g++ \
    -Xcompiler "--sysroot=$CONDA_PREFIX/x86_64-conda-linux-gnu/sysroot" \
    -Xcompiler -fPIC --shared -arch=sm_75 -O3 --fmad=false --ftz=false \
    benchmarks/device/faces.cu -o "$work/faces.so"
sha256sum "$work/faces.so"
```

Select one authorized idle GPU by full UUID as in the
[device guide](README.md#device-selection-and-timing). The following
example assumes an exclusive allocation. On the shared host, check
reservations, activity and free memory before each process and monitor
its resource use. The measured runs used at least 4 GiB free, no other
compute context and at most 20% reported activity at admission.

```bash
: "${CUDA_VISIBLE_DEVICES:?select one GPU by UUID}"
for cores in 10,11,12,13 14,15,16,17; do
    cases=(5CNA QN)
    modes=(plain weighted)
    if [[ $cores == 14,15,16,17 ]]; then cases=(QN 5CNA); modes=(weighted plain); fi
    for name in "${cases[@]}"; do
        packet="$cna"
        if [[ $name == QN ]]; then packet="$qn"; fi
        for mode in "${modes[@]}"; do
            nice -n 10 taskset -c "$cores" python -m benchmarks.device.audit_faces \
                "$work/faces.so" "$name" "$mode" "$packet"
        done
    done
done
four python -m benchmarks.device.face_controls "$work/faces.so"
```

Require successful exit after the final tie control. The
[records](../../devguide/evidence/construction_faces.jsonl) include the
local monitor's sampled maxima for RSS in KiB and process thread count.
For each case and engine, group rows with `round >= 0` by CPU set and
round to form pairs. The reported percentage is 100 times the median
of the per-pair relative change. The first call per engine has
`round = -1` and is separate from device setup and close.
