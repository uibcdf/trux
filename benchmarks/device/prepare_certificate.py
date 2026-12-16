"""Instrument a new private copy of the pinned OpenCASTp numerical core."""

import argparse
import hashlib
import shutil
from pathlib import Path

CERTIFICATE = "a06076cdfc8159addf97ddaf0a8e2652752cf92bba878e7af385bbcc8b9647ef"
HERE = Path(__file__).resolve().parent


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unexpected certificate anchor {old!r}")
    return text.replace(old, new)


def compact(src, methods):
    # The omitted-site walk consumes only positive_side. Generate another
    # copy for the compact orientation type without changing the geometry.
    walk = src[
        src.index("fn locate_hidden(") : src.index(
            "impl Chart {", src.index("fn locate_hidden(")
        )
    ]
    walk = walk.replace("fn locate_hidden(", "fn locate_compact(").replace(
        "&[Plane]", "&[Direction]"
    )
    methods = methods.replace("timed_", "compact_").replace(
        "Vec<Plane>", "Vec<Direction>"
    )
    methods = methods.replace("locate_hidden(", "locate_compact(").replace(
        "        run: &mut dyn",
        "        filter: &crate::trx_predicates::Filters<'_, true>,\n        run: &mut dyn",
    )
    methods = replace_once(
        methods,
        "allow_seam_ties, run, phases)?",
        "allow_seam_ties, filter, run, phases)?",
    )
    methods = replace_once(
        methods, "Plane::new(self, row, bounded)", "Direction::new(row, filter)"
    )
    methods = replace_once(
        methods,
        "            let bounded = bounded.filter(|_| orientation_certified::gradual_underflow());",
        "            assert!(orientation_certified::gradual_underflow());",
    )
    methods = replace_once(
        methods,
        "            if DEVICE && codes[other]",
        """            if !DEVICE {
                let [a,b,c,d] = rows[first];
                let query = [a,b,c,d,rows[cell][slot]].map(|i| i as u32);
                let expected = if planes[first].positive { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Less };
                if filter.power(query) == expected {
                    return Ok(());
                }
            }
            if DEVICE && codes[other]""",
    )
    return walk + "\nimpl Chart {\n" + methods + "\n}\n"


def instrument(src):
    # Keep the original methods callable, and derive both timed variants
    # from those exact bodies in the disposable tree.
    start = src.index("    pub(crate) fn certified_order(")
    end = src.index("\n}\n\n#[cfg(test)]", start)
    methods = src[start:end]
    methods = replace_once(
        methods, "fn certified_order(", "fn timed_order<const DEVICE: bool>("
    )
    methods = replace_once(
        methods, "fn certify(", "fn timed_proof<const DEVICE: bool>("
    )
    methods = methods.replace(
        "        allow_seam_ties: bool,",
        """        allow_seam_ties: bool,
        run: &mut dyn FnMut(&[Row], &[usize]) -> Vec<u8>,
        phases: &mut [u64; 6],""",
    )
    methods = replace_once(
        methods,
        "self.certify(cells.clone(), workers, allow_seam_ties)?",
        "self.timed_proof::<DEVICE>(cells.clone(), workers, allow_seam_ties, run, phases)?",
    )
    methods = replace_once(
        methods,
        "        let planes = ordered_batches::collect(",
        """        let plane_start = std::time::Instant::now();
        let planes = ordered_batches::collect(""",
    )
    methods = replace_once(
        methods,
        "        let mut unique = HashSet::new();",
        """        phases[0] = plane_start.elapsed().as_nanos() as u64;
        let mut unique = HashSet::new();""",
    )
    methods = replace_once(
        methods,
        "        let pairs = if",
        """        let pair_start = std::time::Instant::now();
        let pairs = if""",
    )
    methods = replace_once(
        methods,
        "        let mut boundary = Vec::new();",
        """        phases[1] = pair_start.elapsed().as_nanos() as u64;
        let mut boundary = Vec::new();""",
    )
    methods = replace_once(
        methods,
        "        let check_face = |",
        """        let face_start = std::time::Instant::now();
        let codes = if DEVICE {
            let result = run(&rows, &pairs);
            assert_eq!(result.len(), pairs.len());
            phases[2] = face_start.elapsed().as_nanos() as u64;
            result
        } else {
            Vec::new()
        };
        let check_face = |""",
    )
    # The kernel writes the earlier slot. The consumer visits the later
    # one and already checks that the two owners have opposite orientation.
    methods = replace_once(
        methods,
        "            match planes[first].at(",
        """            if DEVICE && codes[other] == (if planes[first].positive { 2 } else { 1 }) {
                return Ok(());
            }
            match planes[first].at(""",
    )
    methods = replace_once(
        methods,
        "        // Every omitted site",
        """        drop(codes);
        phases[3] = face_start.elapsed().as_nanos() as u64;
        // Every omitted site""",
    )
    return (
        src
        + "\nimpl Chart {\n"
        + methods
        + "\n}\n"
        + compact(src, methods)
        + (HERE / "certificate_host.rs").read_text()
    )


def cpu_only(source):
    """Build the reference/direct comparison without CUDA or its workspace."""
    # Keep the input reader, all controls, full equality check and timers.
    header = source[: source.index('#[link(name = "faces")]')]
    reader = source[source.index("struct Input {") : source.index("struct Device {")]
    body = source[source.index("const ROUTES:") :]
    body = replace_once(body, "for mode in 1..ROUTES.len()", "for mode in [3]")
    body = replace_once(
        body, "let mut order = [0, 1, 2, 3, 4, 5];", "let mut order = [0, 3];"
    )
    body = replace_once(
        body,
        "order.rotate_left((i + round) % ROUTES.len());",
        "order.rotate_left(i % 2);",
    )
    return (
        header
        + reader
        + """
struct Device {
    calls: usize,
    unresolved: usize,
}

impl Device {
    fn open() -> Self { Self { calls: 0, unresolved: 0 } }
    fn evaluate(&mut self, _: &Input, _: &[Row], _: &[usize], _: bool) -> Vec<u8> {
        panic!("device call in CPU-only run")
    }
    fn close(self) { assert_eq!(self.calls, 0); }
}

"""
        + body
    )


def prepare(root, dest, *, standalone=False):
    source = root / "rust/src/regular_mesh_certificate.rs"
    if hashlib.sha256(source.read_bytes()).hexdigest() != CERTIFICATE:
        raise ValueError("different OpenCASTp certificate, review the experiment first")
    dest.mkdir(parents=True, exist_ok=False)
    for sub in ("src", "core"):
        shutil.copytree(
            root / "rust" / sub, dest / sub, ignore=shutil.ignore_patterns("target")
        )
    shutil.copyfile(
        HERE.parents[1] / "src/predicates.rs", dest / "core/src/trx_predicates.rs"
    )
    with (dest / "core/src/lib.rs").open("a") as lib:
        lib.write(
            "\npub type Point = [f64;3];\n#[allow(dead_code)] mod trx_predicates;\n"
        )
    cert = dest / "src" / source.name
    cert.write_text(instrument(cert.read_text()))
    driver = (HERE / "certificate.rs").read_text()
    example = dest / "core/examples/certificate.rs"
    example.write_text(cpu_only(driver) if standalone else driver)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="local OpenCASTp checkout")
    parser.add_argument("dest", type=Path, help="fresh scratch directory")
    parser.add_argument(
        "--cpu-only", action="store_true", help="build only the paired CPU experiment"
    )
    args = parser.parse_args()
    prepare(args.root, args.dest, standalone=args.cpu_only)
