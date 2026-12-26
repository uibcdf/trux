//! Private host planner for resident CUDA sessions. The original XYZ values
//! never leave the caller's array. Only insertion priorities use these keys.
use std::ops::{Mul, Sub};

const fn spread(mut x: u32) -> u32 {
    x = (x | (x << 16)) & 0x030000ff;
    x = (x | (x << 8)) & 0x0300f00f;
    x = (x | (x << 4)) & 0x030c30c3;
    (x | (x << 2)) & 0x09249249
}

const MORTON: [u32; 1024] = {
    let mut table = [0; 1024];
    let mut i = 0;
    while i < table.len() {
        table[i] = spread(i as u32);
        i += 1;
    }
    table
};

fn plan<T>(xyz: &[[T; 3]], out: &mut [u16], cast: impl Fn(f64) -> T)
where
    T: Copy + PartialOrd + Into<f64> + Sub<Output = T> + Mul<Output = T>,
{
    out[..4].copy_from_slice(&[0, 1, 2, 3]);
    let p = &xyz[4..];
    if p.len() <= 1 {
        if !p.is_empty() {
            out[4] = 4;
        }
        return;
    }
    let first = p[0];
    let (mut lo, mut hi) = (first, first);
    for point in p {
        for k in 0..3 {
            if point[k] < lo[k] {
                lo[k] = point[k];
            }
            if point[k] > hi[k] {
                hi[k] = point[k];
            }
        }
    }
    // Match NumPy, including the scale conversion *before* f32 multiplication.
    let extent = (0..3).map(|k| (hi[k] - lo[k]).into()).fold(1e-30, f64::max);
    let scale = cast(1023.0 / extent);
    let mut keys = Vec::with_capacity(p.len());
    let mut offsets = [[0u16; 1024]; 3];
    for point in p {
        let part = |i: usize| {
            let v: f64 = ((point[i] - lo[i]) * scale).into();
            MORTON[(v as u32).min(1023) as usize]
        };
        let key = part(0) | (part(1) << 1) | (part(2) << 2);
        for (digit, bins) in offsets.iter_mut().enumerate() {
            bins[((key >> (10 * digit)) & 1023) as usize] += 1;
        }
        keys.push(key);
    }
    // Stable least-significant-digit sort. Indices and prefix sums are
    // bounded by 39,996. Reuse the output for the middle pass.
    let out = &mut out[4..];
    let mut sorted = vec![0u16; p.len()];
    for (digit, bins) in offsets.iter_mut().enumerate() {
        let mut next = 0;
        for bin in bins.iter_mut() {
            let count = *bin;
            *bin = next;
            next += count;
        }
        let mut place = |id: u16, dest: &mut [u16]| {
            let bin = ((keys[id as usize] >> (10 * digit)) & 1023) as usize;
            dest[bins[bin] as usize] = id;
            bins[bin] += 1;
        };
        match digit {
            0 => (0..p.len() as u16).for_each(|id| place(id, &mut sorted)),
            1 => sorted.iter().for_each(|&id| place(id, out)),
            _ => out.iter().for_each(|&id| place(id, &mut sorted)),
        }
    }
    let padded = p.len().next_power_of_two() as u32;
    let shift = (padded - 1).leading_zeros();
    let mut pos = 0;
    if padded < 8 {
        for j in 0..padded {
            let rank = (j.reverse_bits() >> shift) as usize;
            if let Some(&id) = sorted.get(rank) {
                out[pos] = id + 4;
                pos += 1;
            }
        }
    } else {
        // The low three counter bits select the highest three rank bits.
        // Every group shares the bit-reversed suffix and the rotation.
        const REVERSED: [usize; 8] = [0, 4, 2, 6, 1, 5, 3, 7];
        let stride = (padded >> 3) as usize;
        for block in (0..padded).step_by(8) {
            let suffix = (block.reverse_bits() >> shift) as usize;
            let rotate = REVERSED[((block >> 8) & 7) as usize];
            for digit in REVERSED {
                let rank = suffix + (digit ^ rotate) * stride;
                if let Some(&id) = sorted.get(rank) {
                    out[pos] = id + 4;
                    pos += 1;
                }
            }
        }
    }
    debug_assert_eq!(pos, p.len());
}

/// # Safety
/// The wrapper holds disjoint, aligned, initialized arrays for the call.
/// Input is n validated XYZ rows in the precision selected by bits.
/// Output is n writable uint16 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn trx_plan(
    xyz: *const std::ffi::c_void,
    n: usize,
    bits: u32,
    output: *mut u16,
) -> bool {
    if !(4..=40000).contains(&n) || xyz.is_null() || output.is_null() {
        return false;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(output, n) };
    match bits {
        32 => plan(
            unsafe { std::slice::from_raw_parts(xyz.cast(), n) },
            out,
            |x| x as f32,
        ),
        64 => plan(
            unsafe { std::slice::from_raw_parts(xyz.cast(), n) },
            out,
            |x| x,
        ),
        _ => return false,
    }
    true
}
