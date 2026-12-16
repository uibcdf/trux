use tetrarex::{Error, Execution, Outputs, supports_site_count, triangulate, triangulate_symbolic};

#[test]
fn category_contract() {
    assert!(supports_site_count(40_000));
    assert!(!supports_site_count(40_001));
    assert_eq!(Error::Limit("budget").category(), "capacity_limit");
    assert_eq!(
        Error::Inconsistent("link").category(),
        "internal_inconsistency"
    );
    assert_eq!(Error::FlatCavity([0, 1, 2, 3]).category(), "degeneracy");
}

#[test]
fn strict_witness_and_explicit_ordinary_lift() {
    let cube: [_; 8] =
        std::array::from_fn(|i| [(i >> 2) as f64, ((i >> 1) & 1) as f64, (i & 1) as f64]);
    let failure = triangulate(&cube, None, Outputs::TOPOLOGY, 1).unwrap_err();
    assert_eq!(failure.code(), "exact_power_tie");
    assert_eq!(failure.site_indices().len(), 5);
    assert!(matches!(failure, Error::PowerTie(_)));
    assert!(matches!(
        triangulate(&cube, Some(&[0.; 8]), Outputs::REGULAR, 1),
        Err(Error::PowerTie(_))
    ));
    let (mesh, events) =
        triangulate_symbolic(&cube, None, Outputs::CONNECTIVITY, Execution::Cpu(1)).unwrap();
    assert_eq!(mesh.simplices.unwrap().len(), 6);
    assert!(!events.is_empty() && events.is_sorted());
}

#[test]
fn exact_tie_and_neighboring_power_signs_reach_the_constructor() {
    // The origin, unit basis and (1,1,1) lie on the same sphere.
    // Outside it the basis triangle separates two tetrahedra. Inside,
    // the diagonal from the origin to site 4 belongs to three cells.
    let points = [[0.; 3], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1.; 3]];
    let Err(Error::PowerTie(witness)) = triangulate(&points, None, Outputs::CONNECTIVITY, 1) else {
        panic!("expected an ordinary tie");
    };
    let mut ids = witness;
    ids.sort_unstable();
    assert_eq!(ids, [0, 1, 2, 3, 4]);
    let (_, events) =
        triangulate_symbolic(&points, None, Outputs::TOPOLOGY, Execution::Cpu(1)).unwrap();
    assert!(events.iter().any(|e| e[..5] == witness.map(|i| i as i32)));

    let mut weights = [0.; 5];
    let mut shifted = points;
    let near = 2f64.powi(-100);
    for (x, w, count) in [(1f64.next_down(), near, 3), (1f64.next_up(), -near, 2)] {
        shifted[4][0] = x;
        let (mesh, trace) =
            triangulate_symbolic(&shifted, None, Outputs::CONNECTIVITY, Execution::Cpu(1)).unwrap();
        assert!(trace.is_empty());
        assert_eq!(mesh.simplices.unwrap().len(), count);

        // This power shift vanishes when added to 3 in binary64.
        // The exact fallback must still pick the corresponding side.
        weights[4] = w;
        let regular = triangulate(&points, Some(&weights), Outputs::REGULAR, 1).unwrap();
        assert_eq!(regular.simplices.unwrap().len(), count);
    }
}
