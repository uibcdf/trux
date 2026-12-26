use num_bigint::BigInt;
use t_rux::{FixedPower, FixedPowerRow, fixed_shifted_power_row};

fn check<const N: usize>(corners: [[i128; 3]; N], site: [i128; 3], offset: u128, upper: BigInt) {
    let limit = FixedPower::wide_cutoff(&upper).unwrap();
    let expected = corners.map(|corner| {
        corner
            .iter()
            .zip(site)
            .fold(BigInt::from(offset), |sum, (&a, b)| {
                let d = BigInt::from(a) - BigInt::from(b);
                sum + &d * &d
            })
    });
    match fixed_shifted_power_row(&corners, site, offset, limit) {
        FixedPowerRow::Eligible(values) => {
            assert!(expected.iter().any(|x| x <= &upper));
            assert_eq!(values.map(FixedPower::to_bigint), expected);
            let sum = values.into_iter().fold(FixedPower::default(), |sum, term| {
                sum.checked_add(term).unwrap()
            });
            assert_eq!(sum.to_bigint(), expected.into_iter().sum::<BigInt>());
        }
        FixedPowerRow::Rejected => assert!(expected.iter().all(|x| x > &upper)),
        FixedPowerRow::OutOfRange => panic!("lattice deltas are within the guarded width"),
    }
}

#[test]
fn exact_admission_and_limits() {
    let a = 1_i128 << 65;
    let upper = BigInt::from(1_i64) << 130_usize;
    check([[a, 0, 0], [-2 * a, 0, 0]], [0; 3], 0, upper.clone());
    check([[a, 0, 0], [-2 * a, 0, 0]], [0; 3], 1, upper.clone());
    check([], [0; 3], 0, upper.clone());
    assert!(FixedPower::wide_cutoff(&(BigInt::from(1_i64) << 132_usize)).is_none());
    assert!(FixedPower::wide_cutoff(&BigInt::from(u128::MAX)).is_none());
    assert!(FixedPower::wide_cutoff(&(-upper.clone())).is_none());
    let last_delta = (1_i128 << 72) - 1;
    check(
        [
            [0; 3],
            [last_delta; 3],
            [-last_delta; 3],
            [last_delta, 0, last_delta],
        ],
        [0; 3],
        u128::MAX,
        upper.clone(),
    );
    let limit = FixedPower::wide_cutoff(&upper).unwrap();
    assert_eq!(
        fixed_shifted_power_row(&[[1_i128 << 72, 0, 0]], [0; 3], 0, limit),
        FixedPowerRow::OutOfRange
    );
    assert_eq!(
        fixed_shifted_power_row(&[[i128::MIN, 0, 0]], [i128::MAX, 0, 0], 0, limit),
        FixedPowerRow::OutOfRange
    );
}

#[test]
fn exact_scores_and_carries_on_sampled_rows() {
    let mut state = 817_u64;
    let mut rng = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state ^ (state >> 29)
    };
    let mut point = || {
        std::array::from_fn(|_| {
            // All coordinates lie in [-2^71, 2^71), so every delta fits.
            ((i128::from(rng()) << 7) | i128::from(rng() & 127)) - (1_i128 << 70)
        })
    };
    for i in 0..512 {
        let site = point();
        let a = point();
        let b = point();
        let c = point();
        let d = if i % 2 == 0 { site } else { point() };
        let upper = (BigInt::from(1_i64) << (128_usize + (i % 4))) + 39_u32;
        check([a, b, c, d], site, u128::MAX - 41, upper.clone());
        check([a, d], site, 5, upper);
    }
}
