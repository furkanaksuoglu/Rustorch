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
pub const ROWS: usize = 6;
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
    /// The width of a tile: two AVX2 or four ARM registers.
    const COLUMNS: usize;
    /// `self * factor + sum`, rounded once.
    fn mul_add(self, factor: Self, sum: Self) -> Self;
    /// `pack` with tiles of `COLUMNS`.
    fn pack_right(
        packed: &mut [Self],
        values: &[Self],
        steps: [usize; 2],
        depths: Range<usize>,
        columns: Range<usize>,
    );
    /// `add_packed` with tiles of `COLUMNS`.
    fn add_packed(
        output: &mut [Self],
        left: Left<'_, Self>,
        sizes: (usize, usize, usize),
        pack_right: impl Fn(&mut [Self], Range<usize>, Range<usize>) + Sync,
    ) -> Result<(), TensorError>;
}

macro_rules! float {
    ($type:ident, $columns:literal) => {
        impl Float for $type {
            const COLUMNS: usize = $columns;
            #[inline(always)]
            fn mul_add(self, factor: Self, sum: Self) -> Self {
                $type::mul_add(self, factor, sum)
            }
            fn pack_right(
                packed: &mut [Self],
                values: &[Self],
                steps: [usize; 2],
                depths: Range<usize>,
                columns: Range<usize>,
            ) {
                pack::<Self, $columns>(packed, values, steps, depths, columns);
            }
            fn add_packed(
                output: &mut [Self],
                left: Left<'_, Self>,
                sizes: (usize, usize, usize),
                pack_right: impl Fn(&mut [Self], Range<usize>, Range<usize>) + Sync,
            ) -> Result<(), TensorError> {
                add_packed::<Self, $columns>(output, left, sizes, pack_right)
            }
        }
    };
}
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
pub fn add_product<T: Float>(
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
        return add_product(output, right, left, (1, k, m), flipped);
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
    let pack = |tiles: &mut [T], depths, columns| {
        T::pack_right(tiles, right, right_steps, depths, columns);
    };
    let (values, steps) = (left, left_steps);
    T::add_packed(output, Left::Matrix { values, steps }, (m, k, n), pack)
}

/// The left matrix of a product.
#[derive(Clone, Copy)]
pub enum Left<'a, T> {
    /// `steps` says how far apart the next column and the next row are.
    Matrix { values: &'a [T], steps: [usize; 2] },
    /// From `pack_left`. Faster if it is used for many products.
    Packed(&'a [T]),
}

/// Pack all of an `m x k` matrix that is stored row by row.
pub fn pack_left<T: Float>(left: &[T], (m, k): (usize, usize)) -> Result<Vec<T>, TensorError> {
    let height = m.div_ceil(ROWS) * ROWS;
    let mut packed = reserve_zeroed::<T>(height * k)?;
    for (block, packed) in packed.chunks_mut(height * DEPTH).enumerate() {
        let depths = block * DEPTH..block * DEPTH + packed.len() / height;
        pack::<T, ROWS>(packed, left, [1, k], depths, 0..m);
    }
    Ok(packed)
}

/// The rest of `add_product`, for any right matrix of which `pack_right(tiles, rows, columns)` can
/// pack a part.
#[allow(unused_unsafe)]
fn add_packed<T: Float, const COLUMNS: usize>(
    output: &mut [T],
    left: Left<'_, T>,
    (m, k, n): (usize, usize, usize),
    pack_right: impl Fn(&mut [T], Range<usize>, Range<usize>) + Sync,
) -> Result<(), TensorError> {
    let height = m.div_ceil(ROWS) * ROWS;
    assert!(available() && m > 0 && k > 0 && n > 0);
    let (len, expected, own) = match left {
        Left::Matrix { values, .. } => (values.len(), m * k, height * k.min(DEPTH)),
        Left::Packed(values) => (values.len(), height * k, 0),
    };
    assert_eq!([len, output.len()], [expected, m * n]);
    let mut own = reserve_zeroed::<T>(own)?;
    let width = n.min(WIDTH).div_ceil(COLUMNS) * COLUMNS;
    let mut packed_right = reserve_zeroed::<T>(width * k.min(DEPTH))?;
    for from in (0..k).step_by(DEPTH) {
        let depths = from..k.min(from + DEPTH);
        let depth = depths.len();
        // The packed numbers of a row of tiles, if they have to be packed here.
        let own_tile = if own.is_empty() { 0 } else { ROWS * depth };
        for from in (0..n).step_by(WIDTH) {
            let columns = from..n.min(from + WIDTH);
            let width = COLUMNS * depth;
            let right = &mut packed_right[..columns.len().div_ceil(COLUMNS) * width];
            for_rows(
                (&mut *right, width),
                no_output(),
                CHEAP,
                |first, tiles, _| {
                    let first = columns.start + first * COLUMNS;
                    let columns = first..columns.end.min(first + tiles.len() / depth);
                    pack_right(tiles, depths.clone(), columns);
                },
            );
            let right = &*right;
            for_rows(
                (&mut *output, ROWS * n),
                (&mut own[..height / ROWS * own_tile], own_tile),
                (SHARED / depth).max(1),
                |first, output, own| {
                    for (block, output) in output.chunks_mut(TILES * ROWS * n).enumerate() {
                        let rows = output.len() / n;
                        let first = (first + block * TILES) * ROWS;
                        let len = rows.div_ceil(ROWS) * ROWS * depth;
                        let left = match left {
                            Left::Packed(values) => {
                                &values[height * depths.start + first * depth..][..len]
                            }
                            Left::Matrix { values, steps } => {
                                let own = &mut own[block * TILES * own_tile..][..len];
                                // It stays packed for the other columns.
                                if columns.start == 0 {
                                    let rows = first..first + rows;
                                    pack::<T, ROWS>(own, values, steps, depths.clone(), rows);
                                }
                                own
                            }
                        };
                        let columns = columns.clone();
                        // SAFETY: `available` has found the instructions, as checked above. On
                        // other CPUs than x86, this is a safe function.
                        unsafe { add_tiles::<T, COLUMNS>(output, n, columns, left, right, depth) };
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
                        add_product(&mut output, &left, &right, (m, k, n), flipped).unwrap();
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
