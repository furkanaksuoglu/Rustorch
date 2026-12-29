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
/// A right matrix with up to so many elements is not packed: the threads would have to wait for the
/// tiles that one of them has written. It has to fit into the L1 cache, which is small on x86.
const DIRECT: usize = if cfg!(target_arch = "aarch64") {
    16_384
} else {
    8_192
};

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
    /// `add_image_tiles` with tiles of `COLUMNS`.
    ///
    /// # Safety
    ///
    /// Only on CPUs on which `products` are `available`.
    unsafe fn add_image_tiles(
        output: &mut [Self],
        left: &[Self],
        first: (usize, usize),
        positions: &Positions<'_, Self>,
    );
    /// `add_direct` with tiles of `COLUMNS`.
    fn add_direct(output: &mut [Self], left: &[Self], right: &[Self], sizes: [usize; 3]);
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
            #[allow(unused_unsafe)]
            unsafe fn add_image_tiles(
                output: &mut [Self],
                left: &[Self],
                first: (usize, usize),
                positions: &Positions<'_, Self>,
            ) {
                // SAFETY: the caller has checked the instructions.
                unsafe { add_image_tiles::<Self, $columns>(output, left, first, positions) }
            }
            fn add_direct(output: &mut [Self], left: &[Self], right: &[Self], sizes: [usize; 3]) {
                add_direct::<Self, $columns>(output, left, right, sizes);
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

/// Add the product of two packed tiles to `sums`. A function of its own, so that the compiler has
/// enough registers for all sums.
#[inline(never)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_tile<T: Float, const COLUMNS: usize>(
    sums: &mut [[T; COLUMNS]; ROWS],
    left: &[[T; ROWS]],
    right: &[[T; COLUMNS]],
) {
    let mut local = *sums;
    for (left, right) in left.iter().zip(right) {
        add_step(&mut local, left, right);
    }
    *sums = local;
}

/// `add_tile` with the right rows at the `offsets` in an image.
#[inline(never)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_image_tile<T: Float, const COLUMNS: usize>(
    sums: &mut [[T; COLUMNS]; ROWS],
    left: &[[T; ROWS]],
    image: &[T],
    offsets: &[usize],
) {
    let mut local = *sums;
    for (left, &offset) in left.iter().zip(offsets) {
        let Some(right) = image[offset..].first_chunk() else {
            unreachable!("the image has more elements than needed");
        };
        add_step(&mut local, left, right);
    }
    *sums = local;
}

#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_step<T: Float, const COLUMNS: usize>(
    sums: &mut [[T; COLUMNS]; ROWS],
    left: &[T; ROWS],
    right: &[T; COLUMNS],
) {
    for (sums, &factor) in sums.iter_mut().zip(left) {
        for (sum, &value) in sums.iter_mut().zip(right) {
            *sum = factor.mul_add(value, *sum);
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
            load(&mut sums, rows, n, columns.clone());
            add_tile(&mut sums, left, right);
            store(&sums, rows, n, columns.clone());
        }
    }
}

/// The same product row by row, without copies, for the given columns only. Faster for a few rows
/// and for small matrices.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_rows<T: Float>(
    output: &mut [T],
    left: &[T],
    left_steps: [usize; 2],
    right: &[T],
    (n, columns): (usize, Range<usize>),
) {
    let k = right.len() / n;
    for (index, output) in output.chunks_exact_mut(columns.len()).enumerate() {
        let factor = |row: usize| left[index * left_steps[1] + row * left_steps[0]];
        add_scaled(output, k, factor, |row| &right[row * n..][columns.clone()]);
    }
}

/// Add `factor(index) * row(index)` for each index below `count` to `sums`, in order.
#[inline]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_scaled<'a, T: Float>(
    sums: &mut [T],
    count: usize,
    factor: impl Fn(usize) -> T,
    row: impl Fn(usize) -> &'a [T],
) {
    // Four rows at once, so that the sums are read and written less often.
    let blocks = count / 4 * 4;
    for first in (0..blocks).step_by(4) {
        let [a, b, c, d]: [T; 4] = std::array::from_fn(|i| factor(first + i));
        let [w, x, y, z]: [&[T]; 4] = std::array::from_fn(|i| row(first + i));
        for ((((sum, &w), &x), &y), &z) in sums.iter_mut().zip(w).zip(x).zip(y).zip(z) {
            *sum = d.mul_add(z, c.mul_add(y, b.mul_add(x, a.mul_add(w, *sum))));
        }
    }
    for index in blocks..count {
        let factor = factor(index);
        for (sum, &value) in sums.iter_mut().zip(row(index)) {
            *sum = factor.mul_add(value, *sum);
        }
    }
}

/// The right matrix of `add_from_image`: its element in the row `r` and the column of the position
/// (y, x) is `image[offsets[r] + y * step + x]`.
pub struct Positions<'a, T> {
    /// Has `COLUMNS` elements more than needed.
    pub image: &'a [T],
    pub offsets: &'a [usize],
    pub step: usize,
    pub size: [usize; 2],
}

/// Add the product of an `m x k` matrix from `pack_left` and the matrix of `positions` to `output`,
/// with the results of `add_product` but without packing the right matrix.
#[allow(unused_unsafe)]
pub fn add_from_image<T: Float>(
    output: &mut [T],
    left: &[T],
    m: usize,
    positions: &Positions<'_, T>,
) {
    let (k, height) = (positions.offsets.len(), m.div_ceil(ROWS) * ROWS);
    let n = positions.size[0] * positions.size[1];
    assert!(available() && k > 0 && n > 0);
    assert_eq!([left.len(), output.len()], [height * k, m * n]);
    let size = (output, ROWS * n);
    for_rows(
        size,
        no_output(),
        (SHARED / k).max(1),
        |first, output, _| {
            // SAFETY: as for `add_tiles` in `add_packed`.
            unsafe { T::add_image_tiles(output, left, (first, height), positions) }
        },
    );
}

/// `add_from_image` for some rows of tiles, beginning with number `first`.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_image_tiles<T: Float, const COLUMNS: usize>(
    output: &mut [T],
    left: &[T],
    (first, height): (usize, usize),
    positions: &Positions<'_, T>,
) {
    let [rows, width] = positions.size;
    for (left, offsets) in left
        .chunks(height * DEPTH)
        .zip(positions.offsets.chunks(DEPTH))
    {
        let left = &left[first * ROWS * offsets.len()..];
        for y in 0..rows {
            for x in (0..width).step_by(COLUMNS) {
                let image = &positions.image[y * positions.step + x..];
                let place = y * width + x..y * width + width.min(x + COLUMNS);
                let lefts = left.chunks_exact(offsets.len() * ROWS);
                for (output, left) in output.chunks_mut(ROWS * rows * width).zip(lefts) {
                    let mut sums = [[T::ZERO; COLUMNS]; ROWS];
                    load(&mut sums, output, rows * width, place.clone());
                    add_image_tile(&mut sums, left.as_chunks().0, image, offsets);
                    store(&sums, output, rows * width, place.clone());
                }
            }
        }
    }
}

/// `add_product` for a small right matrix, without packing any of the two.
fn add_direct<T: Float, const COLUMNS: usize>(
    output: &mut [T],
    left: &[T],
    right: &[T],
    [m, k, n]: [usize; 3],
) {
    assert!(available() && (1..=DEPTH).contains(&k) && n > 0);
    assert_eq!(
        [left.len(), right.len(), output.len()],
        [m * k, k * n, m * n]
    );
    let size = (output, ROWS * n);
    for_rows(
        size,
        no_output(),
        (SHARED / k).max(1),
        |first, output, _| {
            let left = &left[first * ROWS * k..];
            // SAFETY: as for `add_tiles` in `add_packed`.
            #[allow(unused_unsafe)]
            unsafe {
                add_direct_tiles::<T, COLUMNS>(output, left, right, [k, n]);
            }
        },
    );
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_direct_tiles<T: Float, const COLUMNS: usize>(
    output: &mut [T],
    left: &[T],
    right: &[T],
    [k, n]: [usize; 2],
) {
    // The last columns, if they do not fill a tile.
    let full = n - n % COLUMNS;
    let mut rest = [[T::ZERO; COLUMNS]; DEPTH];
    let rest = &mut rest.as_flattened_mut()[..k * COLUMNS];
    if full < n {
        pack::<T, COLUMNS>(rest, right, [n, 1], 0..k, full..n);
    }
    for (rows, left) in output.chunks_mut(ROWS * n).zip(left.chunks(ROWS * k)) {
        // Rows that are missing in the last tile are not used.
        let left: [&[T]; ROWS] = std::array::from_fn(|row| {
            let row = if row * k < left.len() { row } else { 0 };
            &left[row * k..][..k]
        });
        for column in (0..n).step_by(COLUMNS) {
            let columns = column..n.min(column + COLUMNS);
            let mut sums = [[T::ZERO; COLUMNS]; ROWS];
            load(&mut sums, rows, n, columns.clone());
            if column < full {
                add_direct_tile(&mut sums, left, &right[column..], n);
            } else {
                add_direct_tile(&mut sums, left, rest, COLUMNS);
            }
            store(&sums, rows, n, columns);
        }
    }
}

/// `add_tile` with the rows of a left matrix, and the first columns of a right one with rows of `n`.
#[inline(never)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
fn add_direct_tile<T: Float, const COLUMNS: usize>(
    sums: &mut [[T; COLUMNS]; ROWS],
    [a, b, c, d, e, f]: [&[T]; ROWS],
    right: &[T],
    n: usize,
) {
    let mut local = *sums;
    let left = a.iter().zip(b).zip(c).zip(d).zip(e).zip(f);
    for ((((((&a, &b), &c), &d), &e), &f), right) in left.zip(right.chunks(n)) {
        let Some(right) = right.first_chunk() else {
            unreachable!("every row has all columns");
        };
        add_step(&mut local, &[a, b, c, d, e, f], right);
    }
    *sums = local;
}

/// Copy some columns of up to `ROWS` rows of `n` elements into `sums`.
#[inline(always)]
fn load<T: Float, const COLUMNS: usize>(
    sums: &mut [[T; COLUMNS]; ROWS],
    rows: &[T],
    n: usize,
    columns: Range<usize>,
) {
    for (sums, row) in sums.iter_mut().zip(rows.chunks_exact(n)) {
        let row = &row[columns.clone()];
        match row.first_chunk() {
            Some(full) => *sums = *full,
            None => sums[..row.len()].copy_from_slice(row),
        }
    }
}

/// The reverse of `load`.
#[inline(always)]
fn store<T: Float, const COLUMNS: usize>(
    sums: &[[T; COLUMNS]; ROWS],
    rows: &mut [T],
    n: usize,
    columns: Range<usize>,
) {
    for (sums, row) in sums.iter().zip(rows.chunks_exact_mut(n)) {
        let row = &mut row[columns.clone()];
        match row.first_chunk_mut() {
            Some(full) => *full = *sums,
            None => row.copy_from_slice(&sums[..row.len()]),
        }
    }
}

/// Add the products of all `factors` and the parts of `image` that begin at `offsets` to `sums`,
/// in order.
#[allow(unused_unsafe)]
pub fn add_parts<T: Float>(sums: &mut [T], factors: &[T], image: &[T], offsets: &[usize]) {
    assert!(available());
    let len = sums.len();
    let part = |index: usize| &image[offsets[index]..][..len];
    // SAFETY: `available` has found the instructions. On other CPUs than x86, this is a safe
    // function.
    unsafe { add_scaled(sums, factors.len(), |index| factors[index], part) };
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
        // The threads can only share the columns of a single row.
        let (width, grain) = if m == 1 {
            (64, (SHARED / k).max(1))
        } else {
            (m * n, usize::MAX)
        };
        for_rows((output, width), no_output(), grain, |first, output, _| {
            let first = first * width;
            let columns = first..first + output.len() / m;
            // SAFETY: as for `add_tiles` below.
            unsafe { add_rows(output, left, left_steps, right, (n, columns)) };
        });
        return Ok(());
    }
    // For a few rows, packing a larger one is not worth it either.
    let most = if m < 128 && cfg!(target_arch = "aarch64") {
        4 * DIRECT
    } else {
        DIRECT
    };
    if flipped == [false; 2] && k <= DEPTH && k * n <= most {
        T::add_direct(output, left, right, [m, k, n]);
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
