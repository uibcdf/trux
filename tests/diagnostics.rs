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
