//! Private executable in a disposable OpenCASTp core, linked to faces.cu.
use opencastp_numeric_core::face_incidence::Incidence;
use opencastp_numeric_core::regular_chart::{CertificateError, Chart};
use std::{env, fs, path::Path, time::Instant};

type Row = [usize; 4];
type Full = Result<(Vec<Row>, Vec<Row>, Option<Vec<bool>>, Incidence), CertificateError>;

#[link(name = "faces")]
extern "C" {
    fn start_faces(uuid: *const u8, size: u32, count: u32) -> i32;
    fn check_faces(
        p: *const [f64; 4],
        c: *const [u32; 4],
        n: *const i32,
        dst: *mut u8,
        size: u32,
        count: u32,
        weighted: u32,
        mixed: u32,
    ) -> i32;
    fn close_faces() -> i32;
}

struct Input {
    p: Vec<[f64; 3]>,
    w: Vec<f64>,
    cells: Vec<Row>,
}

fn take<const N: usize>(src: &mut &[u8]) -> [u8; N] {
    let (head, tail) = src.split_at(N);
    *src = tail;
    head.try_into().unwrap()
}

impl Input {
    fn read(path: &Path) -> Self {
        let raw = fs::read(path).unwrap();
        let mut bytes = raw.as_slice();
        let n = u32::from_le_bytes(take(&mut bytes)) as usize;
        let m = u32::from_le_bytes(take(&mut bytes)) as usize;
        assert!((5..=40000).contains(&n) && (1..=600000).contains(&m));
        assert_eq!(bytes.len(), 32 * n + 16 * m);
        let mut scalar = || {
            let x = f64::from_le_bytes(take(&mut bytes));
            assert!(x == 0. || (2f64.powi(-100)..=2f64.powi(100)).contains(&x.abs()));
            x
        };
        let p = (0..n).map(|_| std::array::from_fn(|_| scalar())).collect();
        let w = (0..n).map(|_| scalar()).collect();
        let cells = (0..m)
            .map(|_| std::array::from_fn(|_| u32::from_le_bytes(take(&mut bytes)) as usize))
            .collect();
        Self { p, w, cells }
    }
}

struct Device {
    packed: Vec<[f64; 4]>,
    rows: Vec<[u32; 4]>,
    peers: Vec<i32>,
    unresolved: usize,
    calls: usize,
}

impl Device {
    fn open() -> Self {
        let key = env::var("CUDA_VISIBLE_DEVICES").unwrap();
        let hex = key.strip_prefix("GPU-").unwrap().replace('-', "");
        assert_eq!(hex.len(), 32);
        let id: [u8; 16] =
            std::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
        // SAFETY: called once from main. UUID storage is valid for this synchronous call.
        assert_eq!(unsafe { start_faces(id.as_ptr(), 40000, 600000) }, 0);
        Self {
            packed: Vec::with_capacity(40000),
            rows: Vec::with_capacity(600000),
            peers: Vec::with_capacity(2400000),
            unresolved: 0,
            calls: 0,
        }
    }

    fn evaluate(&mut self, f: &Input, rows: &[Row], pairs: &[usize], mixed: bool) -> Vec<u8> {
        assert_eq!(f.p.len(), f.w.len());
        assert_eq!(pairs.len(), rows.len() * 4);
        assert!((5..=40000).contains(&f.p.len()) && (1..=600000).contains(&rows.len()));
        self.packed.clear();
        self.rows.clear();
        self.peers.clear();
        self.packed
            .extend(f.p.iter().zip(&f.w).map(|(&[x, y, z], &w)| [x, y, z, w]));
        self.rows
            .extend(rows.iter().map(|row| row.map(|x| x as u32)));
        self.peers.extend(pairs.iter().map(|&slot| {
            if slot == usize::MAX {
                -1
            } else {
                (slot / 4) as i32
            }
        }));
        let mut out = vec![254u8; pairs.len()];
        // SAFETY: all buffers contain the exact active counts above. Input rows
        // passed the consumer's site bounds checks. The synchronous C routine
        // owns one process-local workspace and retains no host pointers.
        assert_eq!(
            unsafe {
                check_faces(
                    self.packed.as_ptr(),
                    self.rows.as_ptr(),
                    self.peers.as_ptr(),
                    out.as_mut_ptr(),
                    f.p.len() as u32,
                    rows.len() as u32,
                    1,
                    u32::from(mixed),
                )
            },
            0
        );
        assert!(!out.contains(&254));
        self.unresolved += out.iter().filter(|&&x| x == 0).count();
        self.calls += 1;
        out
    }

    fn close(self) {
        // SAFETY: all synchronous calls finished. Consume the sole workspace.
        assert_eq!(unsafe { close_faces() }, 0);
    }
}

const ROUTES: [&str; 6] = [
    "reference",
    "timed",
    "planes_gpu",
    "direct",
    "double",
    "mixed",
];
fn same(left: &Full, right: &Full) {
    match (left, right) {
        (Ok((a, b, c, d)), Ok((e, f, g, h))) => {
            assert!(a == e && b == f && c == g);
            assert!(
                d.faces == h.faces
                    && d.owners == h.owners
                    && d.ids == h.ids
                    && d.counts == h.counts
            );
        }
        (Err(a), Err(b)) => assert_eq!(a, b),
        _ => panic!("certificate disposition changed"),
    }
}

fn evaluate(
    frame: &Input,
    dev: &mut Device,
    workers: usize,
    allow: bool,
    mode: usize,
) -> (Full, [u64; 6]) {
    let mut phases = [0; 6];
    let output = Chart::experiment(
        &frame.p,
        &frame.w,
        &frame.cells,
        workers,
        allow,
        mode,
        &mut |rows, pairs| dev.evaluate(frame, rows, pairs, mode == 2 || mode == 5),
        &mut phases,
    );
    (output, phases)
}

fn controls(dev: &mut Device) {
    use CertificateError::*;
    let initial = dev.calls;
    let retries = dev.unresolved;
    let mut tests = 0;
    let mut test = |f: &Input, allow, err| {
        let (reference, _) = evaluate(f, dev, 1, allow, 0);
        assert_eq!(reference.as_ref().err().copied(), err);
        for mode in 1..ROUTES.len() {
            let (actual, _) = evaluate(f, dev, 1, allow, mode);
            same(&reference, &actual);
        }
        tests += 1;
    };
    for shift in [0., 2f64.powi(30)] {
        let p = [
            [0., 0., 0.],
            [4., 0., 0.],
            [0., 4., 0.],
            [0., 0., 4.],
            [0., 0., -4.],
        ];
        let mut f = Input {
            p: p.map(|r| r.map(|v| v + shift)).to_vec(),
            w: vec![0.; 5],
            cells: vec![[0, 1, 2, 3], [0, 1, 2, 4]],
        };
        for cells in [
            vec![[0, 1, 2, 3], [0, 1, 2, 4]],
            vec![[4, 2, 0, 1], [3, 0, 2, 1]],
        ] {
            f.cells = cells;
            for (weight, error) in [
                (0., None),
                (32f64.next_down(), None),
                (32., Some(CopowerTie)),
                (32f64.next_up(), Some(PowerViolation)),
                (64., Some(PowerViolation)),
            ] {
                f.w[4] = weight;
                test(&f, false, error);
                test(&f, true, error.filter(|e| *e != CopowerTie));
            }
        }
        f.w[4] = 0.;
        f.p.push([0.25 + shift; 3]);
        f.w.push(-64.);
        test(&f, false, None);
        f.w[5] = 64.;
        test(&f, false, Some(PowerViolation));
        f.w[5] = -64.;
        f.cells = vec![[0, 1, 2, 3]];
        test(&f, false, Some(BoundarySupport));
        f.cells = vec![[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 4]];
        test(&f, false, Some(FaceIncidence));
        f.cells = vec![[0, 1, 1, 3]];
        test(&f, false, Some(FlatCell));
        f.cells = vec![[0, 1, 2, 7]];
        test(&f, false, Some(InvalidCells));
        f.cells = vec![[0, 1, 2, 3], [0, 1, 2, 4]];
        test(&f, false, None);
    }
    println!(
        r#"{{"controls":{},"calls":{},"deferred":{}}}"#,
        tests,
        dev.calls - initial,
        dev.unresolved - retries
    );
}

fn main() {
    let mut args = env::args().skip(1);
    let workers: usize = args.next().unwrap().parse().unwrap();
    let rounds: usize = args.next().unwrap().parse().unwrap();
    assert!((1..=4).contains(&workers));
    assert!(workers <= std::thread::available_parallelism().unwrap().get());
    let files: Vec<_> = args.collect();
    let start = Instant::now();
    let mut dev = Device::open();
    println!(
        r#"{{"setup_ns":{},"workers":{}}}"#,
        start.elapsed().as_nanos(),
        workers
    );
    for round in 0..rounds {
        for (i, path) in files.iter().enumerate() {
            let path = Path::new(path);
            let name = path.file_stem().unwrap().to_str().unwrap();
            assert!(name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'));
            let frame = Input::read(path);
            let mut order = [0, 1, 2, 3, 4, 5];
            order.rotate_left((i + round) % ROUTES.len());
            if round % 2 == 1 {
                order.reverse();
            }
            let mut first = None;
            for mode in order {
                let calls = dev.calls;
                let unresolved = dev.unresolved;
                let start = Instant::now();
                let (output, phases) = evaluate(&frame, &mut dev, workers, false, mode);
                let elapsed = start.elapsed().as_nanos();
                let (_, canonical, _, incidence) =
                    output.as_ref().expect("valid weighted proposal");
                assert_eq!(canonical, &frame.cells);
                assert_eq!(dev.calls - calls, usize::from(mode >= 2 && mode != 3));
                let interior = incidence.counts.iter().filter(|&&n| n == 2).count();
                if let Some(ref prior) = first {
                    same(prior, &output);
                }
                let release = Instant::now();
                if first.is_none() {
                    first = Some(output);
                } else {
                    drop(output);
                }
                let drop_ns = release.elapsed().as_nanos();
                println!(
                    r#"{{"frame":"{}","round":{},"engine":"{}","total_ns":{},"planes_ns":{},"pairs_ns":{},"device_ns":{},"faces_ns":{},"chart_ns":{},"incidence_ns":{},"interior":{},"deferred":{},"release_ns":{}}}"#,
                    name,
                    round,
                    ROUTES[mode],
                    elapsed,
                    phases[0],
                    phases[1],
                    phases[2],
                    phases[3],
                    phases[4],
                    phases[5],
                    interior,
                    dev.unresolved - unresolved,
                    drop_ns
                );
            }
            let release = Instant::now();
            drop(first);
            println!(r#"{{"first_release_ns":{}}}"#, release.elapsed().as_nanos());
        }
    }
    controls(&mut dev);
    let start = Instant::now();
    dev.close();
    println!(r#"{{"close_ns":{}}}"#, start.elapsed().as_nanos());
}
