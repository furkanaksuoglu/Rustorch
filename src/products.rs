//! Matrix products of floats for CPUs that multiply and add in one step: all 64-bit ARM chips, and
//! x86 chips with AVX2. macOS has its own library for this, so there this code is only tested.
//!
//! Every element is `output + left[0] * right[0] + left[1] * right[1] ...`, added in this order
//! and rounded once for each step. So neither the size of the tiles nor the number of threads
//! changes a result.

use crate::TensorError;
use crate::backend::{Arith, CHEAP, reserve_zeroed};
use crate::threads::{for_rows, no_output};
use std::ops::Range;

/// A tile is this many rows high and `COLUMNS` columns wide, which fills the registers of the CPU.
/// The compiler turns the plain loops over a tile into vector instructions; measure the speed of
/// both dtypes on ARM and x86 after any change.
const ROWS: usize = 6;
/// So many columns of the left matrix are used at a time: a packed tile fits into the L1 cache...
const DEPTH: usize = 256;
/// ...so many tiles of rows into the L2 cache...
const TILES: usize = 16;
/// ...and so many columns of the right matrix into the L3 cache.
const WIDTH: usize = 1024;
/// How many products are worth a thread: about 5 microseconds.
const SHARED: usize = 262_144;
/// Up to so many products, packing takes longer than it saves.
const SMALL: usize = 4_096;

/// Whether this CPU has the instructions. Without them, `mul_add` would be a slow function call.
pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(target_arch = "aarch64")
}

pub trait Float: Arith {
    /// `self * factor + sum`, rounded once.
    fn mul_add(self, factor: Self, sum: Self) -> Self;
    /// `add_product` with the width of a tile for this type.
    fn add_product(
        output: &mut [Self],
        left: &[Self],
        right: &[Self],
        sizes: (usize, usize, usize),
        flipped: [bool; 2],
    ) -> Result<(), TensorError>;
}

macro_rules! float {
    ($type:ident, $columns:literal) => {
        impl Float for $type {
            #[inline(always)]
            fn mul_add(self, factor: Self, sum: Self) -> Self {
                $type::mul_add(self, factor, sum)
            }
            fn add_product(
                output: &mut [Self],
                left: &[Self],
                right: &[Self],
                sizes: (usize, usize, usize),
                flipped: [bool; 2],
            ) -> Result<(), TensorError> {
                add_product::<Self, $columns>(output, left, right, sizes, flipped)
            }
        }
    };
}
// Two AVX2 or four ARM registers.
float!(f32, 16);
float!(f64, 8);

/// Copy a part of a matrix into tiles of `SIZE` numbers that are used together, for each step of
/// `depths`. `steps` says how far apart the next depth and the next number are in `values`.
/// What an incomplete tile has more is not used.
fn pack<T: Float, const SIZE: usize>(
    packed: &mut [T],
    values: &[T],
    steps: [usize; 2],
    depths: Range<usize>,
    places: Range<usize>,
) {
    let firsts = places.clone().step_by(SIZE);
    for (tile, first) in packed.chunks_exact_mut(depths.len() * SIZE).zip(firsts) {
        let (tile, _) = tile.as_chunks_mut::<SIZE>();
        let size = SIZE.min(places.end - first);
        let starts = depths
            .clone()
            .map(|depth| depth * steps[0] + first * steps[1]);
        if steps[1] == 1 {
            for (tile, start) in tile.iter_mut().zip(starts) {
                match values[start..start + size].first_chunk() {
                    Some(full) => *tile = *full,
                    None => tile[..size].copy_from_slice(&values[start..start + size]),
                }
            }
        } else {
            // Reading each row or column in one go is faster than jumping between them.
            for place in 0..size {
                let first = depths.start * steps[0] + (first + place) * steps[1];
                if steps[0] == 1 {
                    let values = &values[first..first + depths.len()];
                    tile.iter_mut()
                        .zip(values)
                        .for_each(|(tile, &value)| tile[place] = value);
                } else {
                    let values = values[first..].iter().step_by(steps[0]);
                    tile.iter_mut()
                        .zip(values)
                        .for_each(|(tile, &value)| tile[place] = value);
                }
            }
        }
    }
}

/// Add the product of packed tiles to the given columns of `output`, whose rows have `n` numbers.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_tiles<T: Float, const COLUMNS: usize>(
    output: &mut [T],
    n: usize,
    columns: Range<usize>,
    left: &[T],
    right: &[T],
    depth: usize,
) {
    let firsts = columns.clone().step_by(COLUMNS);
    for (right, first) in right.chunks_exact(depth * COLUMNS).zip(firsts) {
        let (right, _) = right.as_chunks::<COLUMNS>();
        let columns = first..columns.end.min(first + COLUMNS);
        let lefts = left.chunks_exact(depth * ROWS);
        for (rows, left) in output.chunks_mut(ROWS * n).zip(lefts) {
            let (left, _) = left.as_chunks::<ROWS>();
            let mut sums = [[T::ZERO; COLUMNS]; ROWS];
            for (sums, row) in sums.iter_mut().zip(rows.chunks_exact(n)) {
                let row = &row[columns.clone()];
                match row.first_chunk() {
                    Some(full) => *sums = *full,
                    None => sums[..row.len()].copy_from_slice(row),
                }
            }
            for (left, right) in left.iter().zip(right) {
                for (sums, &factor) in sums.iter_mut().zip(left) {
                    for (sum, &value) in sums.iter_mut().zip(right) {
                        *sum = factor.mul_add(value, *sum);
                    }
                }
            }
            for (sums, row) in sums.iter().zip(rows.chunks_exact_mut(n)) {
                let row = &mut row[columns.clone()];
                match row.first_chunk_mut() {
                    Some(full) => *full = *sums,
                    None => row.copy_from_slice(&sums[..row.len()]),
                }
            }
        }
    }
}

/// The same product row by row, without copies. Faster for a few rows and for small matrices.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_rows<T: Float>(output: &mut [T], n: usize, left: &[T], left_steps: [usize; 2], right: &[T]) {
    for (index, output) in output.chunks_exact_mut(n).enumerate() {
        let factors = left[index * left_steps[1]..].iter().step_by(left_steps[0]);
        for (&factor, right) in factors.zip(right.chunks_exact(n)) {
            for (sum, &value) in output.iter_mut().zip(right) {
                *sum = factor.mul_add(value, *sum);
            }
        }
    }
}

/// Add `left @ right` to `output`, for an `m x k` and a `k x n` matrix. A flipped one is stored
/// column by column. The threads share the rows, except inside of another shared operation.
/// Only for CPUs on which this is `available`.
#[allow(unused_unsafe)]
fn add_product<T: Float, const COLUMNS: usize>(
    output: &mut [T],
    left: &[T],
    right: &[T],
    (m, k, n): (usize, usize, usize),
    flipped: [bool; 2],
) -> Result<(), TensorError> {
    assert!(available() && m > 0 && k > 0 && n > 0);
    assert_eq!(
        [left.len(), right.len(), output.len()],
        [m * k, k * n, m * n]
    );
    if n == 1 && m > 1 {
        // A single column is a single row of the flipped product.
        let flipped = [!flipped[1], !flipped[0]];
        return add_product::<T, COLUMNS>(output, right, left, (1, k, m), flipped);
    }
    // How far apart the next column and the next row are on the left...
    let left_steps = if flipped[0] { [m, 1] } else { [1, k] };
    // ...and the next row and the next column on the right.
    let right_steps = if flipped[1] { [1, k] } else { [n, 1] };
    if (m < ROWS || m * k * n <= SMALL) && (!flipped[1] || n == 1) {
        // SAFETY: as for `add_tiles` below.
        unsafe { add_rows(output, n, left, left_steps, right) };
        return Ok(());
    }
    let most = k.min(DEPTH);
    let mut packed_left = reserve_zeroed::<T>(m.div_ceil(ROWS) * ROWS * most)?;
    let mut packed_right = reserve_zeroed::<T>(n.min(WIDTH).div_ceil(COLUMNS) * COLUMNS * most)?;
    for from in (0..k).step_by(DEPTH) {
        let depths = from..k.min(from + DEPTH);
        let depth = depths.len();
        for from in (0..n).step_by(WIDTH) {
            let columns = from..n.min(from + WIDTH);
            let width = COLUMNS * depth;
            let packed_right = &mut packed_right[..columns.len().div_ceil(COLUMNS) * width];
            for_rows(
                (&mut *packed_right, width),
                no_output(),
                CHEAP,
                |first, tiles, _| {
                    let first = columns.start + first * COLUMNS;
                    let columns = first..columns.end.min(first + tiles.len() / depth);
                    pack::<T, COLUMNS>(tiles, right, right_steps, depths.clone(), columns);
                },
            );
            let packed_right = &*packed_right;
            let (height, width) = (ROWS * n, ROWS * depth);
            for_rows(
                (&mut *output, height),
                (&mut packed_left[..m.div_ceil(ROWS) * width], width),
                (SHARED / depth).max(1),
                |first, output, tiles| {
                    let blocks = output.chunks_mut(TILES * height);
                    let blocks = blocks.zip(tiles.chunks_mut(TILES * width));
                    for (block, (output, tiles)) in blocks.enumerate() {
                        let first = (first + block * TILES) * ROWS;
                        // The left matrix stays packed for the other columns.
                        if columns.start == 0 {
                            let rows = first..first + output.len() / n;
                            pack::<T, ROWS>(tiles, left, left_steps, depths.clone(), rows);
                        }
                        let columns = columns.clone();
                        // SAFETY: `available` has found the instructions, as checked above. On
                        // other CPUs than x86, this is a safe function.
                        unsafe {
                            add_tiles::<T, COLUMNS>(output, n, columns, tiles, packed_right, depth);
                        }
                    }
                },
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_equal_adding_in_order() {
        fn check<T: Float + PartialEq + std::fmt::Debug>(number: fn(usize) -> T) {
            for m in [1, 2, 5, 6, 7, 13, 97] {
                for (k, n) in [
                    (1, 1),
                    (3, 7),
                    (5, 16),
                    (4, 17),
                    (257, 9),
                    (19, 1),
                    (2, 1030),
                    // Large enough for several threads.
                    (300, 100),
                ] {
                    let flip = |values: &[T], columns: usize| -> Vec<T> {
                        let column = |c| values.iter().skip(c).step_by(columns).copied();
                        (0..columns).flat_map(column).collect()
                    };
                    let left: Vec<T> = (0..m * k).map(number).collect();
                    let right: Vec<T> = (0..k * n).map(|i| number(i + 5)).collect();
                    let before: Vec<T> = (0..m * n).map(|i| number(i + 11)).collect();
                    let mut expected = before.clone();
                    for (place, sum) in expected.iter_mut().enumerate() {
                        for p in 0..k {
                            *sum = left[place / n * k + p].mul_add(right[p * n + place % n], *sum);
                        }
                    }
                    for flipped in [[false; 2], [true, false], [false, true], [true; 2]] {
                        let left = if flipped[0] {
                            flip(&left, k)
                        } else {
                            left.clone()
                        };
                        let right = if flipped[1] {
                            flip(&right, n)
                        } else {
                            right.clone()
                        };
                        let mut output = before.clone();
                        T::add_product(&mut output, &left, &right, (m, k, n), flipped).unwrap();
                        assert!(output == expected, "{m} x {k} x {n}, {flipped:?}");
                    }
                }
            }
        }
        if available() {
            // Sevenths are rounded, so another order of adding would give other results.
            check(|i| ((i * 7 + 3) % 23) as f32 / 7.0 - 1.5);
            check(|i| ((i * 7 + 3) % 23) as f64 / 7.0 - 1.5);
        }
    }
}
