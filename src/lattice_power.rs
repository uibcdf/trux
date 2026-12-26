//! Filter one site's exact power values at lattice corners.

use num_bigint::BigInt;

/// Shifted power values for one eligible site, in corner order.
#[derive(Debug, PartialEq, Eq)]
pub enum ShiftedPowerRow<const N: usize> {
    /// Every value fits in an unsigned 128-bit integer.
    Narrow([u128; N]),
    /// At least one value needed arbitrary precision. Every value is exact.
    Wide([BigInt; N]),
}

/// Evaluate squared lattice distances plus one shared nonnegative offset.
///
/// Coordinates use signed 128-bit integers on the same lattice. The offset
/// and inclusive cutoff are unsigned 128-bit integers in squared lattice
/// units. For power distance, use `max_weight - site_weight` as the
/// offset and add the same `max_weight` to the power cutoff.
///
/// Returns `None` if every corner's shifted power exceeds the cutoff,
/// including an empty list of corners. If a corner meets the cutoff, the
/// row includes exact values for all corners. Only the values that exceed
/// machine width require an arbitrary-precision distance calculation.
/// The caller chooses the candidate sites and the treatment of inputs
/// outside the lattice or cutoff widths.
#[inline]
pub fn shifted_power_row<const N: usize>(
    corners: &[[i128; 3]; N],
    site: [i128; 3],
    offset: u128,
    cutoff: u128,
) -> Option<ShiftedPowerRow<N>> {
    let scores: [Option<u128>; N] = corners.map(|corner| {
        (0..3).try_fold(offset, |sum, d| {
            let delta = corner[d].abs_diff(site[d]);
            sum.checked_add(delta.checked_mul(delta)?)
        })
    });
    if !scores.iter().flatten().any(|&score| score <= cutoff) {
        return None;
    }
    if scores.iter().all(Option::is_some) {
        return Some(ShiftedPowerRow::Narrow(scores.map(Option::unwrap)));
    }
    let wide = std::array::from_fn(|d| match scores[d] {
        Some(score) => BigInt::from(score),
        None => recover_power(corners[d], site, offset),
    });
    Some(ShiftedPowerRow::Wide(wide))
}

#[cold]
fn recover_power(corner: [i128; 3], site: [i128; 3], offset: u128) -> BigInt {
    let mut score = BigInt::from(offset);
    for d in 0..3 {
        let delta = BigInt::from(corner[d].abs_diff(site[d]));
        score += &delta * &delta;
    }
    score
}

/// Exact nonnegative power, with the most significant limb first for ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct FixedPower {
    high: u64,
    middle: u64,
    low: u64,
}

impl FixedPower {
    /// Admit cutoffs above u128 and below 2^132 for the extended row path.
    pub fn wide_cutoff(value: &BigInt) -> Option<Self> {
        let (sign, digits) = value.to_u64_digits();
        if sign != num_bigint::Sign::Plus {
            return None;
        }
        match digits.as_slice() {
            &[low, middle, high] if high < 16 => Some(Self { high, middle, low }),
            _ => None,
        }
    }

    fn from_parts(high: u64, low: u128) -> Self {
        Self {
            high,
            middle: (low >> 64) as u64,
            low: low as u64,
        }
    }

    fn low128(self) -> u128 {
        (u128::from(self.middle) << 64) | u128::from(self.low)
    }

    /// Add exact powers, returning None when the result cannot fit.
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        let (low, carry) = self.low128().overflowing_add(rhs.low128());
        let high = self
            .high
            .checked_add(rhs.high)?
            .checked_add(u64::from(carry))?;
        Some(Self::from_parts(high, low))
    }

    /// Convert a retained row or total to an arbitrary-precision integer.
    pub fn to_bigint(self) -> BigInt {
        (BigInt::from(self.high) << 128) + BigInt::from(self.low128())
    }
}

/// The exact row, a certified rejection, or a request for the wide fallback.
#[derive(Debug, PartialEq, Eq)]
pub enum FixedPowerRow<const N: usize> {
    Eligible([FixedPower; N]),
    Rejected,
    OutOfRange,
}

/// Evaluate shifted powers for a small support, using 72-bit coordinate deltas.
///
/// A delta is split at bit 64. If its high part has at most eight bits,
/// its square, three squares plus the u128 offset, and four such scores
/// fit in the three-limb representation. The compared cutoff is inclusive.
/// Powers outside the guarded delta range leave the decision to the caller.
#[inline]
pub fn fixed_shifted_power_row<const N: usize>(
    corners: &[[i128; 3]; N],
    site: [i128; 3],
    offset: u128,
    cutoff: FixedPower,
) -> FixedPowerRow<N> {
    let mut result = [FixedPower::default(); N];
    let mut eligible = false;
    for (corner, power) in corners.iter().zip(&mut result) {
        let mut lower = offset;
        let mut upper = 0_u64;
        for (&a, b) in corner.iter().zip(site) {
            let delta = a.abs_diff(b);
            let high = (delta >> 64) as u64;
            if high > u64::from(u8::MAX) {
                return FixedPowerRow::OutOfRange;
            }
            let low = u128::from(delta as u64);
            // (high * 2^64 + low)^2. The wrapped left shift selects
            // the low limb of the cross term; its high part is added below.
            let cross = 2 * u128::from(high) * low;
            let (square_low, carry) = (low * low).overflowing_add(cross << 64);
            let square_high = high * high + (cross >> 64) as u64 + u64::from(carry);
            let (sum, add_carry) = lower.overflowing_add(square_low);
            lower = sum;
            upper += square_high + u64::from(add_carry);
        }
        *power = FixedPower::from_parts(upper, lower);
        eligible |= *power <= cutoff;
    }
    if eligible {
        FixedPowerRow::Eligible(result)
    } else {
        FixedPowerRow::Rejected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_exact_cutoff_and_empty_support() {
        let corners = [[0, 0, 0], [3, 4, 0]];
        assert_eq!(
            shifted_power_row(&corners, [0; 3], 2, 2),
            Some(ShiftedPowerRow::Narrow([2, 27]))
        );
        assert_eq!(shifted_power_row(&corners, [0; 3], 2, 1), None);
        assert_eq!(shifted_power_row(&[], [0; 3], 0, u128::MAX), None);
        assert_eq!(
            shifted_power_row(&[[0; 3]], [0; 3], u128::MAX, u128::MAX),
            Some(ShiftedPowerRow::Narrow([u128::MAX]))
        );
    }

    #[test]
    fn overflows_only_recover_for_an_eligible_site() {
        let site = [i128::MIN, 0, 0];
        let wide = [
            [i128::MAX, 0, 0],
            [i128::MIN + (1_i128 << 63), 1_i128 << 64, 0],
        ];
        assert_eq!(shifted_power_row(&wide, site, 7, u128::MAX), None);
        let corners = [wide[0], site, [i128::MIN + 1, 0, 0], wide[1]];
        let expected = corners.map(|p| {
            (0..3).fold(BigInt::from(7), |sum, d| {
                let delta = BigInt::from(p[d]) - BigInt::from(site[d]);
                sum + &delta * &delta
            })
        });
        assert_eq!(
            shifted_power_row(&corners, site, 7, 7),
            Some(ShiftedPowerRow::Wide(expected))
        );
        assert_eq!(
            shifted_power_row(&[[1, 0, 0]], [0; 3], u128::MAX, u128::MAX),
            None
        );
    }
}
