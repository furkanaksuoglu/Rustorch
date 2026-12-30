//! Decompositions of matrices, and what follows from them. They have no derivative of their own:
//! Python adds it from the formulas.
//!
//! Matrices are stored row by row. LU, Cholesky and QR halve their problem or work in blocks, so
//! that matrix products do most of the work. Eigenvalues and singular values are always computed
//! in float64 and rounded once at the end.

use crate::backend::{Arith, Cast, reserve_zeroed};
use crate::complex::{Complex, Complex64, Complex128, sqrt};
use crate::eig::eig;
use crate::threads::{for_matrices, for_rows, get_num_threads, no_output};
use crate::{DType, Tensor, TensorError};
use std::ops::{AddAssign, Div, DivAssign, Mul, Neg, Range, Sub, SubAssign};

/// Up to so many columns, plain loops are faster than products.
const SMALL: usize = 16;
/// So many reflections are applied at once.
const BLOCK: usize = 32;
/// So many operations are worth a thread.
const SHARED: usize = 100_000;

/// What to compute. The results of a matrix follow each other in one row: `matrix_operation` tells
/// how long it is. Pivots and error codes are numbers there, too. An error code is 0 if all is
/// well.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixOperation {
    /// `L` and `U` of an `m x n` matrix in one, `min(m, n)` pivots from 1, and the position from 1
    /// of the first zero on the diagonal of `U`.
    Lu,
    /// The pivots of `Lu`, applied to the rows of a matrix; with `back` in the opposite order.
    Swap { back: bool },
    /// The solution of `A x = b` from both results of `Lu`, for `A` or for its adjoint.
    LuSolve { transpose: bool },
    /// The solution of `T x = b` for a triangular matrix.
    Triangular { upper: bool, unit: bool },
    /// The lower triangle, and the size of the smallest part that is not positive-definite.
    Cholesky,
    /// Reflections below the diagonal of `R`, and their `min(m, n)` factors.
    Qr,
    /// The product of `Q`, or its adjoint, and a matrix, from both results of `Qr`.
    Reflect { transpose: bool },
    /// Eigenvalues of a symmetric or Hermitian matrix from small to large, vectors as columns, an error code.
    /// Only the lower triangle is read.
    Eigh { vectors: bool },
    /// Eigenvalues of any square matrix, vectors as columns, an error code. Only for complex dtypes,
    /// but if all numbers are real, the results are exactly real or exactly pairs.
    Eig { vectors: bool },
    /// Singular values from large to small, then `U` and the adjoint of `V`, and an error code.
    /// `full` makes both matrices square.
    Svd { vectors: bool, full: bool },
    /// `L` and `D` of a symmetric or a Hermitian matrix in one, the pivots of LAPACK's `sytrf` or
    /// `hetrf`, and the position from 1 of a zero that `LdlSolve` would divide by.
    Ldl { hermitian: bool },
    /// The solution of `A x = b` from both results of `Ldl`.
    LdlSolve { hermitian: bool },
}

/// A float or a complex number.
pub(crate) trait Number:
    Arith
    + Cast
    + Neg<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + std::ops::Add<Output = Self>
    + AddAssign
    + SubAssign
    + DivAssign
{
    /// The same kind of number with 64 bits, or 64 for each part.
    type Wide: Number;
    /// A large power of 2. Numbers below `1 / LARGE` can have few exact digits, but not times `LARGE`.
    const LARGE: f64;

    fn rounded(value: f64) -> Self;
    fn wide(self) -> Self::Wide;
    fn narrow(value: Self::Wide) -> Self;
    /// Only the sign of the imaginary part changes, so a float stays as it is.
    fn conj(self) -> Self;
    /// For comparisons: the size, or for a complex number the sum of the sizes of its parts.
    fn size(self) -> f64;
    /// The square of the size of `self * factor`.
    fn square(self, factor: f64) -> f64;
    fn scale(self, factor: f64) -> Self;
    /// A square root, if there is one of the same type.
    fn root(self) -> Option<Self>;
    fn parts(self) -> Complex128;
    /// Without the imaginary part for a float.
    fn from_parts(value: Complex128) -> Self;
}

macro_rules! numbers {
    ($($float:ident $complex:ident $large:expr;)*) => {$(
        impl Number for $float {
            type Wide = f64;
            const LARGE: f64 = $large;

            fn rounded(value: f64) -> Self {
                value as $float
            }
            fn wide(self) -> f64 {
                self.into()
            }
            fn narrow(value: f64) -> Self {
                value as $float
            }
            #[inline(always)]
            fn conj(self) -> Self {
                self
            }
            #[inline(always)]
            fn size(self) -> f64 {
                f64::from(self).abs()
            }
            #[inline(always)]
            fn square(self, factor: f64) -> f64 {
                let value = f64::from(self) * factor;
                value * value
            }
            #[inline(always)]
            fn scale(self, factor: f64) -> Self {
                self * factor as $float
            }
            fn root(self) -> Option<Self> {
                (self >= 0.0).then(|| self.sqrt())
            }
            fn parts(self) -> Complex128 {
                Complex::new(self.into(), 0.0)
            }
            fn from_parts(value: Complex128) -> Self {
                value.re as $float
            }
        }

        impl Number for $complex {
            type Wide = Complex128;
            const LARGE: f64 = $large;

            fn rounded(value: f64) -> Self {
                Complex::new(value as $float, 0.0)
            }
            fn wide(self) -> Complex128 {
                Complex::new(self.re.into(), self.im.into())
            }
            fn narrow(value: Complex128) -> Self {
                Complex::new(value.re as $float, value.im as $float)
            }
            #[inline(always)]
            fn conj(self) -> Self {
                $complex::conj(self)
            }
            #[inline(always)]
            fn size(self) -> f64 {
                self.re.size() + self.im.size()
            }
            #[inline(always)]
            fn square(self, factor: f64) -> f64 {
                self.re.square(factor) + self.im.square(factor)
            }
            #[inline(always)]
            fn scale(self, factor: f64) -> Self {
                self.scaled(factor as $float)
            }
            fn root(self) -> Option<Self> {
                Some(Number::narrow(sqrt(self.parts())))
            }
            fn parts(self) -> Complex128 {
                self.wide()
            }
            fn from_parts(value: Complex128) -> Self {
                Number::narrow(value)
            }
        }
    )*};
}

numbers!(
    f32 Complex64 (1u128 << 100) as f64;
    f64 Complex128 f64::from_bits((1023 + 960) << 52);
);

/// Add `left @ right` to `output`, for an `m x k` and a `k x n` matrix. A flipped one is stored
/// column by column.
pub(crate) fn add_product<T: Number>(
    output: &mut [T],
    left: &[T],
    right: &[T],
    (m, k, n): (usize, usize, usize),
    flipped: [bool; 2],
) -> Result<(), TensorError> {
    if m * k * n == 0 || T::library_product(output, left, right, (m, k, n), flipped)? {
        return Ok(());
    }
    for (row, output) in output.chunks_exact_mut(n).enumerate() {
        for inner in 0..k {
            let factor = left[if flipped[0] {
                inner * m + row
            } else {
                row * k + inner
            }];
            for (column, sum) in output.iter_mut().enumerate() {
                let place = if flipped[1] {
                    column * k + inner
                } else {
                    inner * n + column
                };
                *sum += factor * right[place];
            }
        }
    }
    Ok(())
}

/// Add `factor * row` to `sums`.
pub(crate) fn add_scaled<T: Number>(sums: &mut [T], factor: T, row: &[T]) {
    for (sum, &value) in sums.iter_mut().zip(row) {
        *sum += factor * value;
    }
}

/// The sum of the products with `change(right)`, in eight parts that the CPU can compute at once.
pub(crate) fn dot<T: Number>(left: &[T], right: &[T], change: impl Fn(T) -> T) -> T {
    let ((left, left_rest), (right, right_rest)) = (left.as_chunks::<8>(), right.as_chunks::<8>());
    let mut sums = [T::ZERO; 8];
    for (left, right) in left.iter().zip(right) {
        for ((sum, &x), &y) in sums.iter_mut().zip(left).zip(right) {
            *sum += x * change(y);
        }
    }
    let rest = left_rest.iter().zip(right_rest);
    let rest = rest.fold(T::ZERO, |sum, (&x, &y)| sum + x * change(y));
    sums.into_iter().fold(rest, |sum, part| sum + part)
}

/// The length of a vector, also if the squares would be too large or too small.
fn length<T: Number>(values: impl Iterator<Item = T> + Clone) -> T {
    let squares: f64 = values.clone().map(|x| x.square(1.0)).sum();
    if (1e-280..1e300).contains(&squares) {
        return T::rounded(squares.sqrt());
    }
    let largest = values.clone().fold(0.0, |most: f64, x| {
        let x = x.size();
        if x > most || x.is_nan() { x } else { most }
    });
    if largest == 0.0 || !largest.is_finite() {
        return T::rounded(largest);
    }
    // Only with 64 bits. In two steps, because the inverse of a tiny number is not finite.
    let scale = 2f64.powi(if largest < 1.0 { 600 } else { -600 });
    let rest = 1.0 / (largest * scale);
    let sum: f64 = values.map(|x| x.scale(scale).square(rest)).sum();
    T::rounded(largest * sum.sqrt())
}

/// The number without its imaginary part.
fn real<T: Number>(value: T) -> T {
    T::rounded(value.wide().to_f64())
}

/// Two rows of a matrix with rows of `width` numbers; `first` is the earlier one.
fn two_rows<T>(
    matrix: &mut [T],
    width: usize,
    first: usize,
    second: usize,
) -> (&mut [T], &mut [T]) {
    let (before, after) = matrix.split_at_mut(second * width);
    (&mut before[first * width..][..width], &mut after[..width])
}

fn swap_rows<T>(matrix: &mut [T], width: usize, first: usize, second: usize) {
    if first != second && width > 0 {
        let (first, second) = two_rows(matrix, width, first.min(second), first.max(second));
        first.swap_with_slice(second);
    }
}

/// A copy of a part of a matrix, with `change` applied to each number.
fn part<T: Number>(
    matrix: &[T],
    width: usize,
    rows: Range<usize>,
    columns: Range<usize>,
    change: impl Fn(T) -> T,
) -> Result<Vec<T>, TensorError> {
    let mut result = reserve_zeroed::<T>(rows.len() * columns.len())?;
    if !columns.is_empty() {
        for (row, result) in rows.zip(result.chunks_exact_mut(columns.len())) {
            for (result, &value) in result
                .iter_mut()
                .zip(&matrix[row * width..][columns.clone()])
            {
                *result = change(value);
            }
        }
    }
    Ok(result)
}

/// Call `change(row of a part of a matrix, row of values)` for all rows of `values`.
fn each_row<T: Number>(
    matrix: &mut [T],
    width: usize,
    first_row: usize,
    columns: Range<usize>,
    values: &[T],
    change: impl Fn(&mut [T], &[T]),
) {
    if !columns.is_empty() {
        let rows = matrix[first_row * width..].chunks_mut(width);
        for (row, values) in rows.zip(values.chunks_exact(columns.len())) {
            change(&mut row[columns.clone()], values);
        }
    }
}

/// Subtract `left @ right` from the part of a matrix that begins at `first_row`.
fn subtract_product<T: Number>(
    matrix: &mut [T],
    width: usize,
    first_row: usize,
    columns: Range<usize>,
    (left, right): (&[T], &[T]),
    k: usize,
    flipped: [bool; 2],
) -> Result<(), TensorError> {
    if k == 0 || columns.is_empty() {
        return Ok(());
    }
    let (m, n) = (left.len() / k, columns.len());
    let mut product = reserve_zeroed::<T>(m * n)?;
    add_product(&mut product, left, right, (m, k, n), flipped)?;
    each_row(
        matrix,
        width,
        first_row,
        columns,
        &product,
        |row, values| {
            for (x, &value) in row.iter_mut().zip(values) {
                *x -= value;
            }
        },
    );
    Ok(())
}

/// Solve `T x = b` for the given rows and columns of a triangular `n x n` matrix. `x` starts as
/// `b` and has `k` columns.
fn solve_triangular<T: Number>(
    matrix: &[T],
    n: usize,
    range: Range<usize>,
    x: &mut [T],
    k: usize,
    (upper, unit): (bool, bool),
) -> Result<(), TensorError> {
    let (first, last) = (range.start, range.end);
    if k == 0 || range.is_empty() {
        return Ok(());
    }
    if range.len() <= 2 * SMALL {
        for step in 0..range.len() {
            let row = if upper { last - 1 - step } else { first + step };
            let known = if upper { row + 1..last } else { first..row };
            for other in known {
                let factor = -matrix[row * n + other];
                let (low, high) = two_rows(x, k, row.min(other), row.max(other));
                if upper {
                    add_scaled(low, factor, high);
                } else {
                    add_scaled(high, factor, low);
                }
            }
            if !unit {
                for x in &mut x[row * k..][..k] {
                    *x /= matrix[row * n + row];
                }
            }
        }
        return Ok(());
    }
    let middle = first + range.len() / 2;
    let (known, rest) = if upper {
        (middle..last, first..middle)
    } else {
        (first..middle, middle..last)
    };
    solve_triangular(matrix, n, known.clone(), x, k, (upper, unit))?;
    let factors = part(matrix, n, rest.clone(), known.clone(), Neg::neg)?;
    let (low, high) = x.split_at_mut(middle * k);
    let (low, high) = (&mut low[first * k..], &mut high[..(last - middle) * k]);
    let (known_x, rest_x) = if upper { (high, low) } else { (low, high) };
    let sizes = (rest.len(), known.len(), k);
    add_product(rest_x, &factors, known_x, sizes, [false; 2])?;
    solve_triangular(matrix, n, rest, x, k, (upper, unit))
}

/// Decompose the given columns of an `m x n` matrix, from the row of the first column on. Swaps
/// whole rows.
fn lu<T: Number>(
    matrix: &mut [T],
    n: usize,
    columns: Range<usize>,
    pivots: &mut [T],
    info: &mut usize,
) -> Result<(), TensorError> {
    let (first, last) = (columns.start, columns.end);
    let m = matrix.len() / n;
    if columns.len() > SMALL {
        let middle = first + columns.len() / 2;
        lu(matrix, n, first..middle, pivots, info)?;
        eliminate(matrix, n, first..middle, middle..last)?;
        return lu(matrix, n, middle..last, pivots, info);
    }
    for column in columns {
        let mut pivot = column;
        let mut largest = matrix[column * n + column].size();
        for row in column + 1..m {
            let value = matrix[row * n + column].size();
            if value > largest {
                (pivot, largest) = (row, value);
            }
        }
        if largest == 0.0 {
            // A number that is not one is not larger than 0, but must not get lost.
            let lost = |&row: &usize| matrix[row * n + column].size().is_nan();
            if let Some(row) = (column..m).find(lost) {
                (pivot, largest) = (row, f64::NAN);
            }
        }
        pivots[column] = T::rounded((pivot + 1) as f64);
        swap_rows(matrix, n, column, pivot);
        if largest == 0.0 {
            if *info == 0 {
                *info = column + 1;
            }
            continue;
        }
        let (above, below) = matrix.split_at_mut((column + 1) * n);
        let row = &above[column * n..];
        for other in below.chunks_exact_mut(n) {
            let factor = other[column] / row[column];
            other[column] = factor;
            add_scaled(
                &mut other[column + 1..last],
                -factor,
                &row[column + 1..last],
            );
        }
    }
    Ok(())
}

/// Use the finished columns `done` of `lu` for the columns `rest`.
fn eliminate<T: Number>(
    matrix: &mut [T],
    n: usize,
    done: Range<usize>,
    rest: Range<usize>,
) -> Result<(), TensorError> {
    let k = done.len();
    let mut right = part(matrix, n, done.clone(), rest.clone(), |x| x)?;
    let triangle = part(matrix, n, done.clone(), done.clone(), |x| x)?;
    solve_triangular(&triangle, k, 0..k, &mut right, rest.len(), (false, true))?;
    each_row(
        matrix,
        n,
        done.start,
        rest.clone(),
        &right,
        |row, values| {
            row.copy_from_slice(values);
        },
    );
    let left = part(matrix, n, done.end..matrix.len() / n, done.clone(), |x| x)?;
    subtract_product(matrix, n, done.end, rest, (&left, &right), k, [false; 2])
}

/// Decompose a part of a symmetric (or Hermitian) matrix, of which only the lower triangle is read. False if
/// this is impossible.
fn cholesky<T: Number>(
    matrix: &mut [T],
    n: usize,
    range: Range<usize>,
    info: &mut usize,
) -> Result<bool, TensorError> {
    let (first, last) = (range.start, range.end);
    if range.len() <= SMALL {
        for column in range {
            for row in column..last {
                let (above, below) = matrix.split_at_mut(row * n);
                let known = if row == column {
                    &below[first..column]
                } else {
                    &above[column * n..][first..column]
                };
                let rest = below[column] - dot(&below[first..column], known, T::conj);
                if row > column {
                    below[column] = rest / above[column * n + column];
                } else if rest.to_f64() > 0.0 {
                    below[column] = T::rounded(rest.to_f64().sqrt());
                } else {
                    *info = column + 1;
                    return Ok(false);
                }
            }
        }
        return Ok(true);
    }
    let middle = first + range.len() / 2;
    if !cholesky(matrix, n, first..middle, info)? {
        return Ok(false);
    }
    let (k, rows) = (middle - first, last - middle);
    let triangle = part(matrix, n, first..middle, first..middle, |x| x)?;
    // The new rows, as conjugated columns.
    let mut columns = reserve_zeroed::<T>(k * rows)?;
    for row in 0..rows {
        for column in 0..k {
            columns[column * rows + row] = matrix[(middle + row) * n + first + column].conj();
        }
    }
    solve_triangular(&triangle, k, 0..k, &mut columns, rows, (false, false))?;
    for row in 0..rows {
        for column in 0..k {
            matrix[(middle + row) * n + first + column] = columns[column * rows + row].conj();
        }
    }
    let left = part(&columns, rows, 0..k, 0..rows, T::conj)?;
    let both = (&left[..], &columns[..]);
    subtract_product(matrix, n, middle, middle..last, both, k, [true, false])?;
    cholesky(matrix, n, middle..last, info)
}

/// Turn `[first, rest...]` into `[beta, 0...]` with a reflection, as LAPACK's `larfg`. Returns
/// `beta`, the factor of the reflection, and by what to multiply and then divide `rest` to get its
/// vector.
pub(crate) fn reflection<T: Number>(
    first: T,
    rest: impl Iterator<Item = T> + Clone,
) -> (T, T, [T; 2]) {
    let mut rest_length = length(rest.clone());
    if rest_length == T::ZERO && first.conj() == first {
        return (first, T::ZERO, [T::ONE; 2]);
    }
    let (mut first, mut scale) = (first, 1.0);
    let mut whole = length([first, rest_length].into_iter());
    if whole.to_f64() < 1.0 / T::LARGE {
        // What rounding leaves of a matrix without full rank can be so small.
        scale = T::LARGE;
        first = first.scale(scale);
        rest_length = length(rest.map(|x| x.scale(scale)));
        whole = length([first, rest_length].into_iter());
    }
    let beta = if first.to_f64() < 0.0 { whole } else { -whole };
    (
        beta.scale(1.0 / scale),
        (beta - first) / beta,
        [T::rounded(scale), first - beta],
    )
}

/// Decompose an `m x n` matrix into reflections and `R`.
fn qr<T: Number>(matrix: &mut [T], n: usize, factors: &mut [T]) -> Result<(), TensorError> {
    let m = matrix.len() / n;
    let mut sums = reserve_zeroed::<T>(BLOCK)?;
    for first in (0..factors.len()).step_by(BLOCK) {
        let last = factors.len().min(first + BLOCK);
        for column in first..last {
            let rest = matrix.iter().skip((column + 1) * n + column).step_by(n);
            let (beta, factor, [scale, divisor]) =
                reflection(matrix[column * n + column], rest.copied());
            factors[column] = factor;
            if factor == T::ZERO {
                continue;
            }
            let (above, below) = matrix.split_at_mut((column + 1) * n);
            let row = &mut above[column * n..][column..last];
            row[0] = beta;
            let sums = &mut sums[..last - column - 1];
            sums.copy_from_slice(&row[1..]);
            for other in below.chunks_exact_mut(n) {
                other[column] = other[column] * scale / divisor;
                add_scaled(sums, other[column].conj(), &other[column + 1..last]);
            }
            let factor = -factor.conj();
            add_scaled(&mut row[1..], factor, sums);
            for other in below.chunks_exact_mut(n) {
                let scale = factor * other[column];
                add_scaled(&mut other[column + 1..last], scale, sums);
            }
        }
        if last < n {
            let vectors = part(matrix, n, first..m, first..last, |x| x)?;
            let mut rest = part(matrix, n, first..m, last..n, |x| x)?;
            let (k, factors) = (last - first, &factors[first..last]);
            reflect(&vectors, k, factors, &mut rest, n - last, true)?;
            each_row(matrix, n, first, last..n, &rest, |row, values| {
                row.copy_from_slice(values);
            });
        }
    }
    Ok(())
}

/// Multiply a matrix with `columns` columns by the `Q`, or its adjoint, of the first `factors.len()`
/// reflections. Their vectors are the columns of `vectors`, which is `width` wide. They are 1 on
/// the diagonal and 0 above, whatever is stored there.
fn reflect<T: Number>(
    vectors: &[T],
    width: usize,
    factors: &[T],
    matrix: &mut [T],
    columns: usize,
    transpose: bool,
) -> Result<(), TensorError> {
    if columns == 0 || factors.is_empty() {
        return Ok(());
    }
    let (count, m) = (factors.len(), matrix.len() / columns);
    let blocks = count.div_ceil(BLOCK);
    for block in 0..blocks {
        let block = if transpose { block } else { blocks - 1 - block };
        let first = block * BLOCK;
        let factors = &factors[first..count.min(first + BLOCK)];
        let k = factors.len();
        let mut vectors = part(vectors, width, first..m, first..first + k, |x| x)?;
        for row in 0..k {
            vectors[row * k + row] = T::ONE;
            vectors[row * k + row + 1..(row + 1) * k].fill(T::ZERO);
        }
        let rows = m - first;
        // The block is `1 - vectors @ triangle @ adjoint(vectors)`.
        let flipped = part(&vectors, k, 0..rows, 0..k, T::conj)?;
        let mut squares = reserve_zeroed::<T>(k * k)?;
        add_product(
            &mut squares,
            &flipped,
            &vectors,
            (k, rows, k),
            [true, false],
        )?;
        let mut triangle = reserve_zeroed::<T>(k * k)?;
        for column in 0..k {
            triangle[column * k + column] = factors[column];
            for row in 0..column {
                let sum = (row..column).fold(T::ZERO, |sum, inner| {
                    sum + triangle[row * k + inner] * squares[inner * k + column]
                });
                triangle[row * k + column] = -factors[column] * sum;
            }
        }
        if transpose {
            triangle.iter_mut().for_each(|x| *x = x.conj());
        }
        let matrix = &mut matrix[first * columns..];
        let mut shares = reserve_zeroed::<T>(k * columns)?;
        add_product(
            &mut shares,
            &flipped,
            matrix,
            (k, rows, columns),
            [true, false],
        )?;
        let mut mixed = reserve_zeroed::<T>(k * columns)?;
        add_product(
            &mut mixed,
            &triangle,
            &shares,
            (k, k, columns),
            [transpose, false],
        )?;
        mixed.iter_mut().for_each(|x| *x = -*x);
        add_product(matrix, &vectors, &mixed, (rows, k, columns), [false; 2])?;
    }
    Ok(())
}

/// Decompose a symmetric or a Hermitian matrix, of which only the lower triangle is read, with the
/// pivots of Bunch and Kaufman.
fn ldl<T: Number>(a: &mut [T], n: usize, pivots: &mut [T], hermitian: bool) {
    let mirrored = |x: T| if hermitian { x.conj() } else { x };
    let on_diagonal = |x: T| if hermitian { real(x) } else { x };
    a.iter_mut()
        .step_by(n + 1)
        .for_each(|x| *x = on_diagonal(*x));
    let at = |row: usize, column: usize| row * n + column;
    let limit = (1.0 + 17f64.sqrt()) / 8.0;
    let mut k = 0;
    while k < n {
        // The position and the size of the largest of some elements.
        let largest = |a: &[T], places: &mut dyn Iterator<Item = (usize, usize)>| {
            places.fold((k, 0.0), |best, (index, place)| {
                let value = a[place].size();
                if value > best.1 { (index, value) } else { best }
            })
        };
        let diagonal = a[at(k, k)].size();
        let (row, in_column) = largest(a, &mut (k + 1..n).map(|i| (i, at(i, k))));
        let (mut pivot, mut step) = (k, 1);
        if in_column > 0.0 && diagonal < limit * in_column {
            let before = (k..row).map(|j| (j, at(row, j)));
            let after = (row + 1..n).map(|i| (i, at(i, row)));
            let (_, in_row) = largest(a, &mut before.chain(after));
            if diagonal < limit * in_column * (in_column / in_row) {
                pivot = row;
                if a[at(row, row)].size() < limit * in_row {
                    step = 2;
                }
            }
        }
        let last = k + step - 1;
        if pivot != last {
            for i in pivot + 1..n {
                a.swap(at(i, last), at(i, pivot));
            }
            for i in last + 1..pivot {
                let (one, other) = (a[at(i, last)], a[at(pivot, i)]);
                (a[at(i, last)], a[at(pivot, i)]) = (mirrored(other), mirrored(one));
            }
            a[at(pivot, last)] = mirrored(a[at(pivot, last)]);
            a.swap(at(last, last), at(pivot, pivot));
            if step == 2 {
                a.swap(at(last, k), at(pivot, k));
            }
        }
        let number = T::rounded((pivot + 1) as f64);
        if step == 1 {
            pivots[k] = number;
            if a[at(k, k)] != T::ZERO {
                for j in k + 1..n {
                    let factor = a[at(j, k)] / a[at(k, k)];
                    for i in j..n {
                        let change = a[at(i, k)] * mirrored(factor);
                        a[at(i, j)] -= change;
                    }
                    a[at(j, j)] = on_diagonal(a[at(j, j)]);
                    a[at(j, k)] = factor;
                }
            }
        } else {
            (pivots[k], pivots[k + 1]) = (-number, -number);
            let corner = a[at(k + 1, k)];
            let (low, high) = (a[at(k + 1, k + 1)] / mirrored(corner), a[at(k, k)] / corner);
            let scale = low * high - T::ONE;
            for j in k + 2..n {
                let (one, two) = (a[at(j, k)] / corner, a[at(j, k + 1)] / mirrored(corner));
                let (first, second) = ((low * one - two) / scale, (high * two - one) / scale);
                for i in j..n {
                    let change = a[at(i, k)] * mirrored(first) + a[at(i, k + 1)] * mirrored(second);
                    a[at(i, j)] -= change;
                }
                a[at(j, j)] = on_diagonal(a[at(j, j)]);
                (a[at(j, k)], a[at(j, k + 1)]) = (first, second);
            }
        }
        k += step;
    }
}

/// Solve `A x = b` with the results of `ldl`. `x` starts as `b` and has `columns` columns.
fn ldl_solve<T: Number>(
    a: &[T],
    n: usize,
    pivots: &[T],
    x: &mut [T],
    columns: usize,
    hermitian: bool,
) {
    let mirrored = |x: T| if hermitian { x.conj() } else { x };
    if columns == 0 {
        return;
    }
    let at = |row: usize, column: usize| row * n + column;
    let row_of = |k: usize| (pivots[k].size() as usize).clamp(1, n) - 1;
    let mut blocks = Vec::new();
    let mut k = 0;
    while k < n {
        let step = if pivots[k].to_f64() < 0.0 && k + 1 < n {
            2
        } else {
            1
        };
        blocks.push((k, step));
        let last = k + step - 1;
        swap_rows(x, columns, last, row_of(k));
        for row in last + 1..n {
            for column in k..=last {
                let (known, rest) = two_rows(x, columns, column, row);
                add_scaled(rest, -a[at(row, column)], known);
            }
        }
        if step == 1 {
            for x in &mut x[k * columns..][..columns] {
                *x /= a[at(k, k)];
            }
        } else {
            let corner = a[at(k + 1, k)];
            let (high, low) = (a[at(k, k)] / corner, a[at(k + 1, k + 1)] / mirrored(corner));
            let scale = high * low - T::ONE;
            let (first, second) = two_rows(x, columns, k, k + 1);
            for (first, second) in first.iter_mut().zip(second) {
                let (one, two, other) = (*first, *second, mirrored(corner));
                *first = (low * (one / corner) - two / corner) / scale;
                *second = (high * (two / other) - one / other) / scale;
            }
        }
        k += step;
    }
    for (k, step) in blocks.into_iter().rev() {
        for column in k..k + step {
            for row in k + step..n {
                let (rest, known) = two_rows(x, columns, column, row);
                add_scaled(rest, -mirrored(a[at(row, column)]), known);
            }
        }
        swap_rows(x, columns, k + step - 1, row_of(k));
    }
}

/// How many rows `Turned` keeps together, so that they fit into the cache and into vectors.
const WIDTH: usize = 32;

/// Mixes the columns `place` and `place + 1` of a matrix.
struct Turn {
    place: usize,
    cosine: f64,
    sine: f64,
}

/// A square matrix whose columns are turned many times. The turns wait until there are enough of
/// them, and each thread then applies all of them to some of the rows.
struct Turned<T> {
    n: usize,
    /// Blocks of `WIDTH` rows, stored column by column.
    values: Vec<T>,
    waiting: Vec<Turn>,
}

impl<T: Number> Turned<T> {
    fn new(matrix: &[T], n: usize) -> Result<Self, TensorError> {
        let mut values = reserve_zeroed::<T>(n.div_ceil(WIDTH) * WIDTH * n)?;
        for row in 0..n {
            let block = &mut values[row / WIDTH * WIDTH * n..];
            for column in 0..n {
                block[column * WIDTH + row % WIDTH] = matrix[row * n + column];
            }
        }
        let waiting = Vec::new();
        Ok(Self { n, values, waiting })
    }

    fn turn(&mut self, place: usize, cosine: f64, sine: f64) {
        self.waiting.push(Turn {
            place,
            cosine,
            sine,
        });
        if self.waiting.len() >= 64 * self.n {
            self.apply();
        }
    }

    fn apply(&mut self) {
        let turns = &self.waiting;
        let grain = if turns.len() * self.n < SHARED {
            usize::MAX
        } else {
            1
        };
        let block = WIDTH * self.n;
        for_rows(
            (&mut self.values, block),
            no_output(),
            grain,
            |_, values, _| {
                for values in values.chunks_exact_mut(block) {
                    let (columns, _) = values.as_chunks_mut::<WIDTH>();
                    for &Turn {
                        place,
                        cosine,
                        sine,
                    } in turns
                    {
                        let [first, second] = &mut columns[place..place + 2] else {
                            unreachable!("the range has two columns")
                        };
                        for (x, y) in first.iter_mut().zip(second) {
                            (*x, *y) = (
                                x.scale(cosine) + y.scale(sine),
                                y.scale(cosine) - x.scale(sine),
                            );
                        }
                    }
                }
            },
        );
        self.waiting.clear();
    }

    /// The columns in the given order, times these factors.
    fn finish(mut self, order: &[usize], factors: &[f64]) -> Result<Vec<T>, TensorError> {
        self.apply();
        let n = self.n;
        let mut result = reserve_zeroed::<T>(n * n)?;
        for row in 0..n {
            let block = &self.values[row / WIDTH * WIDTH * n..];
            for (result, &column) in result[row * n..].iter_mut().zip(order) {
                *result = block[column * WIDTH + row % WIDTH].scale(factors[column]);
            }
        }
        Ok(result)
    }
}

/// Divide by a power of 2 so that the largest number is about 1, and return it. None if there is
/// a number that is not finite.
pub(crate) fn normalize<T: Number>(matrix: &mut [T]) -> Option<f64> {
    let mut largest = 0f64;
    for x in &*matrix {
        let size = x.size();
        if !size.is_finite() {
            return None;
        }
        largest = largest.max(size);
    }
    if largest == 0.0 {
        return Some(1.0);
    }
    let scale = 2f64.powi((largest.log2().floor() as i32).clamp(-1000, 1000));
    matrix.iter_mut().for_each(|x| *x = x.scale(1.0 / scale));
    Some(scale)
}

/// The square matrix with a 1 in the first place and the `Q` of these reflections after it.
pub(crate) fn shifted_q<T: Number>(
    vectors: &[T],
    factors: &[T],
    n: usize,
) -> Result<Vec<T>, TensorError> {
    let inner = n - 1;
    let mut q = reserve_zeroed::<T>(inner * inner)?;
    q.iter_mut().step_by(inner + 1).for_each(|x| *x = T::ONE);
    reflect(vectors, inner, factors, &mut q, inner, false)?;
    let mut result = reserve_zeroed::<T>(n * n)?;
    result[0] = T::ONE;
    each_row(&mut result, n, 1, 1..n, &q, |row, values| {
        row.copy_from_slice(values);
    });
    Ok(result)
}

/// How many numbers of the rows are worth a thread, for loops over a part of a matrix.
pub(crate) fn row_grain() -> usize {
    SHARED / 4
}

/// The eigenvalues of a symmetric or Hermitian matrix from small to large, and the vectors as columns. None if
/// the matrix has numbers that are not finite, or if the method does not converge.
#[allow(clippy::type_complexity)]
fn eigh<T: Number>(
    mut a: Vec<T>,
    n: usize,
    vectors: bool,
) -> Result<Option<(Vec<f64>, Option<Vec<T>>)>, TensorError> {
    let Some(scale) = normalize(&mut a) else {
        return Ok(None);
    };
    if n == 0 {
        return Ok(Some((Vec::new(), vectors.then(Vec::new))));
    }
    // First to a matrix with numbers only on the diagonal `d` and next to it, in `e`. The change
    // `a -= v w^H + w v^H` of one step waits for the next one, so that each reads `a` once.
    let inner = n - 1;
    let (mut d, mut e) = (reserve_zeroed::<f64>(n)?, reserve_zeroed::<f64>(n)?);
    let mut reflections = reserve_zeroed::<T>(inner * inner)?;
    let mut factors = reserve_zeroed::<T>(inner)?;
    let [mut v, mut w, mut next, mut products] = [(); 4].map(|()| vec![T::ZERO; n]);
    for k in 0..n {
        let row = &mut a[k * n..][..n];
        let (v_k, w_k) = (v[k], w[k]);
        for (column, x) in row.iter_mut().enumerate().skip(k) {
            *x -= v_k * w[column].conj() + w_k * v[column].conj();
        }
        d[k] = row[k].to_f64();
        if k == inner {
            break;
        }
        let rest = row[k + 2..].iter().map(|x| x.conj());
        let (beta, factor, [scale, divisor]) = reflection(row[k + 1].conj(), rest);
        (e[k], factors[k]) = (beta.to_f64(), factor);
        next[..=k].fill(T::ZERO);
        next[k + 1] = T::ONE;
        for column in k + 2..n {
            next[column] = row[column].conj() * scale / divisor;
            reflections[(column - 1) * inner + k] = next[column];
        }
        let rows = &mut a[(k + 1) * n..];
        let products = &mut products[k + 1..];
        for_rows(
            (rows, n),
            (products, 1),
            row_grain(),
            |first, rows, products| {
                for (index, (row, product)) in rows.chunks_exact_mut(n).zip(products).enumerate() {
                    let place = k + 1 + first + index;
                    let (v_i, w_i) = (v[place], w[place]);
                    let row = &mut row[k + 1..];
                    for ((x, &v), &w) in row.iter_mut().zip(&v[k + 1..]).zip(&w[k + 1..]) {
                        *x -= v_i * w.conj() + w_i * v.conj();
                    }
                    *product = dot(row, &next[k + 1..], |x| x);
                }
            },
        );
        let half = factor.conj().scale(0.5) * dot(products, &next[k + 1..], T::conj);
        for ((w, &product), &v) in w[k + 1..].iter_mut().zip(&*products).zip(&next[k + 1..]) {
            *w = factor * (product - half * v);
        }
        std::mem::swap(&mut v, &mut next);
    }
    let mut q = match vectors {
        true => Some(Turned::new(&shifted_q(&reflections, &factors, n)?, n)?),
        false => None,
    };
    // Then turns that make `e` smaller and smaller: the QL method with implicit shifts.
    let largest = d
        .iter()
        .chain(&e)
        .fold(0.0, |most: f64, x| most.max(x.abs()));
    let small = |e: f64, first: f64, second: f64| {
        let limit = f64::EPSILON / 2.0 * (first.abs() + second.abs());
        e.abs() <= limit.max(f64::EPSILON * 1e-3 * largest)
    };
    // Most values need two or three rounds, but a single one can need more than 100.
    let mut rounds = 100 * n;
    for first in 0..n {
        loop {
            let end = (first..inner)
                .find(|&i| small(e[i], d[i], d[i + 1]))
                .unwrap_or(inner);
            if end == first {
                break;
            }
            if rounds == 0 {
                return Ok(None);
            }
            rounds -= 1;
            let mut g = (d[first + 1] - d[first]) / (2.0 * e[first]);
            g = d[end] - d[first] + e[first] / (g + g.hypot(1.0).copysign(g));
            let (mut sine, mut cosine, mut moved) = (1.0, 1.0, 0.0);
            let mut split = false;
            for i in (first..end).rev() {
                let (f, b) = (sine * e[i], cosine * e[i]);
                let r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= moved;
                    split = true;
                    break;
                }
                (sine, cosine) = (f / r, g / r);
                g = d[i + 1] - moved;
                let r = (d[i] - g) * sine + 2.0 * cosine * b;
                moved = sine * r;
                d[i + 1] = g + moved;
                g = cosine * r - b;
                if let Some(q) = &mut q {
                    q.turn(i, cosine, -sine);
                }
            }
            if !split {
                d[first] -= moved;
                e[first] = g;
            }
            e[end] = 0.0;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
    let values = order.iter().map(|&place| d[place] * scale).collect();
    let vectors = q.map(|q| q.finish(&order, &vec![1.0; n])).transpose()?;
    Ok(Some((values, vectors)))
}

/// `[c, s, r]` with `c f + s g = r` and `c g - s f = 0`.
fn turn_to_zero(f: f64, g: f64) -> [f64; 3] {
    if g == 0.0 {
        return [1.0, 0.0, f];
    }
    let r = f.hypot(g);
    [f / r, g / r, r]
}

/// The smaller singular value of `[[f, g], [0, h]]`.
fn smaller_value(f: f64, g: f64, h: f64) -> f64 {
    let (f, g, h) = (f.abs(), g.abs(), h.abs());
    let (low, high) = (f.min(h), f.max(h));
    if low == 0.0 {
        return 0.0;
    }
    let (sum, difference) = (1.0 + low / high, (high - low) / high);
    if g < high {
        let square = (g / high).powi(2);
        let scale = 2.0 / ((sum * sum + square).sqrt() + (difference * difference + square).sqrt());
        return low * scale;
    }
    let ratio = high / g;
    if ratio == 0.0 {
        return low * high / g;
    }
    let part = |x: f64| (1.0 + (x * ratio).powi(2)).sqrt();
    2.0 * (low / (part(sum) + part(difference))) * ratio
}

/// Singular values, and the vectors as the columns of two matrices.
struct Singular<T> {
    values: Vec<f64>,
    vectors: Option<[Vec<T>; 2]>,
}

/// The singular values of a square matrix from large to small. None in the cases of `eigh`.
fn square_svd<T: Number>(
    mut a: Vec<T>,
    n: usize,
    vectors: bool,
) -> Result<Option<Singular<T>>, TensorError> {
    let Some(scale) = normalize(&mut a) else {
        return Ok(None);
    };
    if n == 0 {
        let vectors = vectors.then(Default::default);
        return Ok(Some(Singular {
            values: Vec::new(),
            vectors,
        }));
    }
    // First to a matrix with numbers only on the diagonal `d` and to the right of it, in `e`.
    let inner = n - 1;
    let (mut d, mut e) = (reserve_zeroed::<f64>(n)?, reserve_zeroed::<f64>(n)?);
    let mut left = reserve_zeroed::<T>(n * n)?;
    let mut right = reserve_zeroed::<T>(inner * inner)?;
    let (mut left_factors, mut right_factors) = (vec![T::ZERO; n], vec![T::ZERO; inner]);
    let [mut v, mut w, mut u, mut z] = [(); 4].map(|()| vec![T::ZERO; n]);
    for k in 0..n {
        let column = a.iter().skip((k + 1) * n + k).step_by(n);
        let (beta, factor, [scale, divisor]) = reflection(a[k * n + k], column.copied());
        (d[k], left_factors[k]) = (beta.to_f64(), factor);
        v[k] = T::ONE;
        for row in k + 1..n {
            v[row] = a[row * n + k] * scale / divisor;
            left[row * n + k] = v[row];
        }
        if k == inner {
            break;
        }
        // Each thread adds up some of the columns, so that their number changes no result.
        let grain = (4 * row_grain() / (n - k)).max(8);
        for_rows(
            (&mut w[k + 1..], 1),
            no_output(),
            grain,
            |first, sums, _| {
                sums.fill(T::ZERO);
                for row in k..n {
                    let columns = k + 1 + first..k + 1 + first + sums.len();
                    add_scaled(sums, (factor * v[row]).conj(), &a[row * n..][columns]);
                }
            },
        );
        let row = &mut a[k * n..][..n];
        add_scaled(&mut row[k + 1..], -T::ONE, &w[k + 1..]);
        let rest = row[k + 2..].iter().map(|x| x.conj());
        let (beta, factor, [scale, divisor]) = reflection(row[k + 1].conj(), rest);
        (e[k], right_factors[k]) = (beta.to_f64(), factor);
        u[k + 1] = T::ONE;
        for column in k + 2..n {
            u[column] = row[column].conj() * scale / divisor;
            right[(column - 1) * inner + k] = u[column];
        }
        let (w, u) = (&w[k + 1..], &u[k + 1..]);
        let both = dot(w, u, |x| x);
        let rows = &mut a[(k + 1) * n..];
        for_rows(
            (rows, n),
            (&mut z[k + 1..], 1),
            row_grain(),
            |first, rows, z| {
                for (index, (row, z)) in rows.chunks_exact_mut(n).zip(z).enumerate() {
                    let (row, v) = (&mut row[k + 1..], v[k + 1 + first + index]);
                    *z = factor * (dot(row, u, |x| x) - v * both);
                    for ((x, &w), &u) in row.iter_mut().zip(w).zip(u) {
                        *x -= v * w + *z * u.conj();
                    }
                }
            },
        );
    }
    let mut turned = None;
    if vectors {
        let mut q = reserve_zeroed::<T>(n * n)?;
        q.iter_mut().step_by(n + 1).for_each(|x| *x = T::ONE);
        reflect(&left, n, &left_factors, &mut q, n, false)?;
        let other = shifted_q(&right, &right_factors, n)?;
        turned = Some([Turned::new(&q, n)?, Turned::new(&other, n)?]);
    }
    if !diagonalize(&mut d, &mut e, &mut turned) {
        return Ok(None);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[b].abs().total_cmp(&d[a].abs()));
    let values = order.iter().map(|&place| d[place].abs() * scale).collect();
    let vectors = match turned {
        Some([u, v]) => {
            let signs: Vec<f64> = d
                .iter()
                .map(|&x| if x < 0.0 { -1.0 } else { 1.0 })
                .collect();
            Some([u.finish(&order, &vec![1.0; n])?, v.finish(&order, &signs)?])
        }
        None => None,
    };
    Ok(Some(Singular { values, vectors }))
}

/// Make `e` zero with turns, which also go to the vectors: the QR method with implicit shifts of
/// Golub and Kahan, and without a shift where this is more exact, as Demmel and Kahan do. False if
/// that takes too long.
fn diagonalize<T: Number>(
    d: &mut [f64],
    e: &mut [f64],
    vectors: &mut Option<[Turned<T>; 2]>,
) -> bool {
    let mut last = d.len() - 1;
    let mut steps = 100 * d.len();
    let largest = d
        .iter()
        .chain(&*e)
        .fold(0.0, |most: f64, x| most.max(x.abs()));
    let mut turn = |place: usize, [cosine, sine]: [f64; 2], [other, other_sine]: [f64; 2]| {
        if let Some([u, v]) = vectors {
            u.turn(place, cosine, sine);
            v.turn(place, other, other_sine);
        }
    };
    while last > 0 {
        let small = |i: usize| {
            let limit = f64::EPSILON / 2.0 * (d[i].abs() + d[i + 1].abs());
            e[i].abs() <= limit.max(f64::EPSILON * 1e-3 * largest)
        };
        let first = (0..last).rev().find(|&i| small(i)).map_or(0, |i| i + 1);
        if first > 0 {
            e[first - 1] = 0.0;
        }
        if first == last {
            last -= 1;
            continue;
        }
        if steps == 0 {
            return false;
        }
        steps -= 1;
        let mut shift = smaller_value(d[last - 1], e[last - 1], d[last]);
        if d[first..=last].contains(&0.0) || (shift / d[first]).powi(2) < f64::EPSILON {
            shift = 0.0;
        }
        if shift == 0.0 {
            let (mut cosine, mut old, mut old_sine) = (1.0, 1.0, 0.0);
            for i in first..last {
                let [c, s, r] = turn_to_zero(d[i] * cosine, e[i]);
                if i > first {
                    e[i - 1] = old_sine * r;
                }
                cosine = c;
                [old, old_sine, d[i]] = turn_to_zero(old * r, d[i + 1] * s);
                turn(i, [old, old_sine], [c, s]);
            }
            let rest = d[last] * cosine;
            d[last] = rest * old;
            e[last - 1] = rest * old_sine;
            continue;
        }
        let start = d[first];
        let mut f = (start.abs() - shift) * (1f64.copysign(start) + shift / start);
        let mut g = e[first];
        for i in first..last {
            let [c, s, r] = turn_to_zero(f, g);
            if i > first {
                e[i - 1] = r;
            }
            f = c * d[i] + s * e[i];
            e[i] = c * e[i] - s * d[i];
            g = s * d[i + 1];
            d[i + 1] *= c;
            let [other, other_sine, r] = turn_to_zero(f, g);
            d[i] = r;
            f = other * e[i] + other_sine * d[i + 1];
            d[i + 1] = other * d[i + 1] - other_sine * e[i];
            if i + 1 < last {
                g = other_sine * e[i + 1];
                e[i + 1] *= other;
            }
            turn(i, [other, other_sine], [c, s]);
        }
        e[last - 1] = f;
    }
    true
}

/// `square_svd` for an `m x n` matrix with `m >= n`. `U` gets `wide` columns.
fn tall_svd<T: Number>(
    a: Vec<T>,
    (m, n): (usize, usize),
    vectors: bool,
    wide: usize,
) -> Result<Option<Singular<T>>, TensorError> {
    if m == n || a.iter().any(|x| !x.size().is_finite()) || n == 0 {
        let mut result = square_svd(a, n, vectors)?;
        if let Some([u, _]) = result.as_mut().and_then(|result| result.vectors.as_mut())
            && n == 0
        {
            *u = reserve_zeroed::<T>(m * wide)?;
            u.iter_mut().step_by(wide + 1).for_each(|x| *x = T::ONE);
        }
        return Ok(result);
    }
    let (mut a, mut factors) = (a, reserve_zeroed::<T>(n)?);
    let Some(scale) = normalize(&mut a) else {
        return Ok(None);
    };
    qr(&mut a, n, &mut factors)?;
    let mut square = part(&a, n, 0..n, 0..n, |x| x)?;
    for row in 1..n {
        square[row * n..][..row].fill(T::ZERO);
    }
    let Some(mut result) = square_svd(square, n, vectors)? else {
        return Ok(None);
    };
    result.values.iter_mut().for_each(|x| *x *= scale);
    if let Some([u, _]) = &mut result.vectors {
        let mut whole = reserve_zeroed::<T>(m * wide)?;
        let diagonal = whole.iter_mut().step_by(wide + 1).take(wide);
        diagonal.for_each(|x| *x = T::ONE);
        each_row(&mut whole, wide, 0, 0..n, u, |row, values| {
            row.copy_from_slice(values);
        });
        reflect(&a, n, &factors, &mut whole, wide, false)?;
        *u = whole;
    }
    Ok(Some(result))
}

/// The transposed matrix with conjugated numbers.
fn adjoint<T: Number>(matrix: &[T], (m, n): (usize, usize)) -> Result<Vec<T>, TensorError> {
    let mut result = reserve_zeroed::<T>(m * n)?;
    for row in 0..m {
        for column in 0..n {
            result[column * m + row] = matrix[row * n + column].conj();
        }
    }
    Ok(result)
}

/// Write rounded numbers to the start of `output` and return the rest.
fn write<'a, T: Number, V: Copy>(
    output: &'a mut [T],
    values: &[V],
    round: impl Fn(V) -> T,
) -> &'a mut [T] {
    let (output, rest) = output.split_at_mut(values.len());
    for (output, &value) in output.iter_mut().zip(values) {
        *output = round(value);
    }
    rest
}

/// Run an operation for one matrix. `sizes` are the rows and columns of the inputs.
fn run<T: Number>(
    operation: MatrixOperation,
    inputs: &[&[T]],
    sizes: &[(usize, usize)],
    output: &mut [T],
) -> Result<(), TensorError> {
    let (first, (m, n)) = (inputs[0], sizes[0]);
    let least = m.min(n);
    let doubles = || {
        let mut values = reserve_zeroed::<T::Wide>(first.len())?;
        for (value, x) in values.iter_mut().zip(first) {
            *value = x.wide();
        }
        Ok::<_, TensorError>(values)
    };
    // Without results, only the error code remains.
    let failed = |output: &mut [T]| {
        output.fill(T::rounded(f64::NAN));
        output[output.len() - 1] = T::ONE;
    };
    match operation {
        MatrixOperation::Lu => {
            let (matrix, rest) = output.split_at_mut(m * n);
            let (pivots, info) = rest.split_at_mut(least);
            matrix.copy_from_slice(first);
            let mut zero = 0;
            if least > 0 {
                lu(matrix, n, 0..least, pivots, &mut zero)?;
                if n > least {
                    eliminate(matrix, n, 0..least, least..n)?;
                }
            }
            info[0] = T::rounded(zero as f64);
        }
        MatrixOperation::LuSolve { transpose } => {
            let (pivots, columns) = (inputs[1], sizes[2].1);
            output.copy_from_slice(inputs[2]);
            let row_of = |k: usize| (pivots[k].to_f64() as usize).clamp(1, n) - 1;
            if transpose {
                let matrix = adjoint(first, (n, n))?;
                solve_triangular(&matrix, n, 0..n, output, columns, (false, false))?;
                solve_triangular(&matrix, n, 0..n, output, columns, (true, true))?;
                for k in (0..n).rev() {
                    swap_rows(output, columns, k, row_of(k));
                }
            } else {
                for k in 0..n {
                    swap_rows(output, columns, k, row_of(k));
                }
                solve_triangular(first, n, 0..n, output, columns, (false, true))?;
                solve_triangular(first, n, 0..n, output, columns, (true, false))?;
            }
        }
        MatrixOperation::Swap { back } => {
            output.copy_from_slice(inputs[1]);
            let (columns, rows) = (sizes[1].1, sizes[1].0);
            let mut swap = |k: usize| {
                let row = (first[k].to_f64() as usize).clamp(1, rows) - 1;
                swap_rows(output, columns, k, row);
            };
            if back {
                (0..n).rev().for_each(&mut swap);
            } else {
                (0..n).for_each(&mut swap);
            }
        }
        MatrixOperation::Triangular { upper, unit } => {
            output.copy_from_slice(inputs[1]);
            solve_triangular(first, n, 0..n, output, sizes[1].1, (upper, unit))?;
        }
        MatrixOperation::Cholesky => {
            let (matrix, info) = output.split_at_mut(n * n);
            matrix.copy_from_slice(first);
            let mut wrong = 0;
            cholesky(matrix, n, 0..n, &mut wrong)?;
            for row in 0..n {
                matrix[row * n + row + 1..(row + 1) * n].fill(T::ZERO);
            }
            info[0] = T::rounded(wrong as f64);
        }
        MatrixOperation::Qr => {
            let (matrix, factors) = output.split_at_mut(m * n);
            matrix.copy_from_slice(first);
            if least > 0 {
                qr(matrix, n, factors)?;
            }
        }
        MatrixOperation::Reflect { transpose } => {
            output.copy_from_slice(inputs[2]);
            reflect(first, n, inputs[1], output, sizes[2].1, transpose)?;
        }
        MatrixOperation::Eigh { vectors } => {
            let mut matrix = doubles()?;
            for row in 0..n {
                matrix[row * n + row] = real(matrix[row * n + row]);
                for column in 0..row {
                    matrix[column * n + row] = matrix[row * n + column].conj();
                }
            }
            match eigh(matrix, n, vectors)? {
                Some((values, vectors)) => {
                    let rest = write(output, &values, T::rounded);
                    write(rest, &vectors.unwrap_or_default(), T::narrow)[0] = T::ZERO;
                }
                None => failed(output),
            }
        }
        MatrixOperation::Eig { vectors } => {
            let mut matrix = reserve_zeroed::<Complex128>(n * n)?;
            let numbers = matrix.iter_mut().zip(first);
            numbers.for_each(|(to, x)| *to = x.parts());
            match eig(matrix, n, vectors)? {
                Some((values, rows)) => {
                    let rest = write(output, &values, T::from_parts);
                    for (place, &x) in rows.iter().enumerate() {
                        rest[place % n * n + place / n] = T::from_parts(x);
                    }
                    rest[rows.len()] = T::ZERO;
                }
                None => failed(output),
            }
        }
        MatrixOperation::Svd { vectors, full } => {
            let wide = if full { m.max(n) } else { least };
            let mut matrix = doubles()?;
            if m < n {
                matrix = adjoint(&matrix, (m, n))?;
            }
            let Some(Singular { values, vectors }) =
                tall_svd(matrix, (m.max(n), least), vectors, wide)?
            else {
                failed(output);
                return Ok(());
            };
            let mut rest = write(output, &values, T::rounded);
            if let Some([tall, square]) = vectors {
                // `U` as columns and `V` as rows; `tall` belongs to the longer side.
                if m >= n {
                    rest = write(rest, &tall, T::narrow);
                    rest = write(rest, &adjoint(&square, (n, n))?, T::narrow);
                } else {
                    rest = write(rest, &square, T::narrow);
                    rest = write(rest, &adjoint(&tall, (n, wide))?, T::narrow);
                }
            }
            rest[0] = T::ZERO;
        }
        MatrixOperation::Ldl { hermitian } => {
            let (matrix, rest) = output.split_at_mut(n * n);
            let (pivots, info) = rest.split_at_mut(n);
            matrix.copy_from_slice(first);
            ldl(matrix, n, pivots, hermitian);
            let zero = (0..n).find(|&k| pivots[k].to_f64() > 0.0 && matrix[k * n + k] == T::ZERO);
            info[0] = T::rounded(zero.map_or(0, |k| k + 1) as f64);
            for row in 0..n {
                matrix[row * n + row + 1..(row + 1) * n].fill(T::ZERO);
            }
        }
        MatrixOperation::LdlSolve { hermitian } => {
            output.copy_from_slice(inputs[2]);
            ldl_solve(first, n, inputs[1], output, sizes[2].1, hermitian);
        }
    }
    Ok(())
}

impl MatrixOperation {
    /// How many numbers the results of one matrix have. None for wrong sizes of the inputs.
    fn output_len(self, sizes: &[(usize, usize)]) -> Option<usize> {
        let &(m, n) = sizes.first()?;
        let (least, square) = (m.min(n), m == n);
        Some(match (self, sizes) {
            (Self::Lu, [_]) => m * n + least + 1,
            (Self::Qr, [_]) => m * n + least,
            (Self::Cholesky, [_]) if square => n * n + 1,
            (Self::Ldl { .. }, [_]) if square => n * n + n + 1,
            (Self::Swap { .. }, [(1, pivots), (rows, columns)]) if pivots <= rows => rows * columns,
            (Self::Eigh { vectors } | Self::Eig { vectors }, [_]) if square => {
                n + if vectors { n * n } else { 0 } + 1
            }
            (Self::Svd { vectors, full }, [_]) => {
                let (rows, columns) = if full { (m, n) } else { (least, least) };
                least + if vectors { m * rows + columns * n } else { 0 } + 1
            }
            (Self::Triangular { .. }, [_, (rows, columns)]) if square && *rows == n => {
                rows * columns
            }
            (Self::LuSolve { .. } | Self::LdlSolve { .. }, [_, (1, pivots), (rows, columns)])
                if square && *pivots == n && *rows == n =>
            {
                rows * columns
            }
            (Self::Reflect { .. }, [_, (1, factors), (rows, columns)])
                if *factors <= least && *rows == m =>
            {
                rows * columns
            }
            _ => return None,
        })
    }
}

impl Tensor {
    /// Run `operation` for matrices in the last two dimensions of `inputs`; those before have to
    /// be the same for all. Pivots and factors are matrices with one row. The results of each
    /// matrix are one row of the last dimension. For float32, float64, complex64 and complex128 only.
    pub fn matrix_operation(
        operation: MatrixOperation,
        inputs: &[&Self],
    ) -> Result<Self, TensorError> {
        let wrong = || {
            TensorError(format!(
                "wrong inputs for the matrix operation {operation:?}"
            ))
        };
        let first = inputs.first().ok_or_else(wrong)?;
        let mut sizes = Vec::new();
        for input in inputs {
            input.validate()?;
            let [batch @ .., m, n] = &input.shape[..] else {
                return Err(wrong());
            };
            if batch != &first.shape[..first.ndim() - 2] || input.dtype() != first.dtype() {
                return Err(wrong());
            }
            sizes.push((*m, *n));
        }
        let len = operation.output_len(&sizes).ok_or_else(wrong)?;
        let mut shape = first.shape[..first.ndim() - 2].to_vec();
        shape.push(len);
        let complex = matches!(first.dtype(), DType::Complex64 | DType::Complex128);
        if matches!(operation, MatrixOperation::Eig { .. }) && !complex {
            return Err(wrong());
        }
        match first.dtype() {
            DType::Float32 => run_all::<f32>(operation, inputs, &sizes, shape),
            DType::Float64 => run_all::<f64>(operation, inputs, &sizes, shape),
            DType::Complex64 => run_all::<Complex64>(operation, inputs, &sizes, shape),
            DType::Complex128 => run_all::<Complex128>(operation, inputs, &sizes, shape),
            _ => Err(wrong()),
        }
    }
}

fn run_all<T: Number>(
    operation: MatrixOperation,
    inputs: &[&Tensor],
    sizes: &[(usize, usize)],
    shape: Vec<usize>,
) -> Result<Tensor, TensorError> {
    let (total, _) = crate::layout(&shape)?;
    let mut output = reserve_zeroed::<T>(total)?;
    let dense = inputs.iter().map(|input| input.dense());
    let dense = dense.collect::<Result<Vec<_>, _>>()?;
    if total > 0 {
        let len = shape[shape.len() - 1];
        // About the operations for one matrix.
        let work = sizes.iter().map(|&(m, n)| m * n).sum::<usize>() * sizes[0].1.max(1);
        // The threads share the matrices, or each of them if there are only a few.
        let grain = if total / len < get_num_threads() {
            usize::MAX
        } else {
            len * (SHARED / work.max(1)).max(1)
        };
        for_matrices(
            (&mut output, len),
            no_output(),
            grain,
            |index, output, _| {
                let parts = dense.iter().zip(sizes).map(|(values, &(m, n))| {
                    let values = values.cpu_values::<T>().unwrap_or_default();
                    &values[index * m * n..][..m * n]
                });
                run(operation, &parts.collect::<Vec<_>>(), sizes, output)
            },
        )?;
    }
    Tensor::from_vec(output, shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(len: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let next = |_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f64 / (1 << 23) as f64 - 1.0
        };
        (0..len).map(next).collect()
    }

    fn product(left: &[f64], right: &[f64], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
        let mut result = vec![0.0; m * n];
        add_product(&mut result, left, right, (m, k, n), [false; 2]).unwrap();
        result
    }

    fn close(result: &[f64], expected: &[f64], what: &str) {
        assert_eq!(result.len(), expected.len());
        let size = expected
            .iter()
            .fold(1e-300, |most: f64, x| most.max(x.abs()));
        for (x, y) in result.iter().zip(expected) {
            assert!((x - y).abs() <= 1e-12 * size, "{what}: {x} instead of {y}");
        }
    }

    fn identity(n: usize) -> Vec<f64> {
        (0..n * n)
            .map(|i| f64::from(u8::from(i % (n + 1) == 0)))
            .collect()
    }

    /// Checks `U S V^T = A`, and that the vectors are orthogonal.
    fn check_svd(a: &[f64], (m, n): (usize, usize), what: &str) {
        let (least, operation) = (
            m.min(n),
            MatrixOperation::Svd {
                vectors: true,
                full: true,
            },
        );
        let mut output = vec![0.0; operation.output_len(&[(m, n)]).unwrap()];
        run(operation, &[a], &[(m, n)], &mut output).unwrap();
        let (s, rest) = output.split_at(least);
        let (u, rest) = rest.split_at(m * m);
        let (v, info) = rest.split_at(n * n);
        assert_eq!(info, [0.0], "{what}");
        assert!(s.is_sorted_by(|a, b| a >= b) && s.iter().all(|&x| x >= 0.0));
        close(
            &product(&adjoint(u, (m, m)).unwrap(), u, (m, m, m)),
            &identity(m),
            what,
        );
        close(
            &product(v, &adjoint(v, (n, n)).unwrap(), (n, n, n)),
            &identity(n),
            what,
        );
        let mut middle = vec![0.0; m * n];
        for (i, &s) in s.iter().enumerate() {
            middle[i * n + i] = s;
        }
        close(
            &product(&product(u, &middle, (m, m, n)), v, (m, n, n)),
            a,
            what,
        );
        // The short form has the first of the same vectors.
        let short = MatrixOperation::Svd {
            vectors: true,
            full: false,
        };
        let mut expected = s.to_vec();
        for row in u.chunks_exact(m) {
            expected.extend(&row[..least]);
        }
        expected.extend(&v[..least * n]);
        expected.push(0.0);
        let mut output = vec![0.0; short.output_len(&[(m, n)]).unwrap()];
        run(short, &[a], &[(m, n)], &mut output).unwrap();
        close(&output, &expected, what);
    }

    #[test]
    fn singular_and_eigenvalues_give_the_matrix_back() {
        for (m, n) in [
            (1, 1),
            (2, 2),
            (3, 5),
            (40, 40),
            (90, 33),
            (33, 90),
            (130, 130),
            (4, 0),
        ] {
            check_svd(&numbers(m * n, 5), (m, n), "random numbers");
            check_svd(&vec![0.0; m * n], (m, n), "zeros");
            check_svd(&vec![1.0; m * n], (m, n), "rank 1");
        }
        // What is left after the first steps gets smaller and smaller, down to the smallest numbers.
        check_svd(&vec![0.1; 150 * 100], (150, 100), "one number everywhere");
        let n = 110;
        let single = vec![0.1f32; n * n];
        let mut output = vec![0.0; n * n + n];
        run(MatrixOperation::Qr, &[&single], &[(n, n)], &mut output).unwrap();
        let mut q: Vec<f32> = identity(n).iter().map(|&x| x as f32).collect();
        let (vectors, factors) = output.split_at(n * n);
        reflect(vectors, n, factors, &mut q, n, false).unwrap();
        let q: Vec<f64> = q.iter().map(|&x| f64::from(x)).collect();
        let square = product(&adjoint(&q, (n, n)).unwrap(), &q, (n, n, n));
        let errors = square.iter().zip(identity(n)).map(|(x, y)| (x - y).abs());
        assert!(errors.fold(0.0, f64::max) < 1e-5);
        let n = 30;
        for falling in [true, false] {
            // From 1 to 1e-29, and two zeros on the diagonal.
            let mut graded = numbers(n * n, 7);
            for (i, x) in graded.iter_mut().enumerate() {
                let row = if falling { i / n } else { n - 1 - i / n };
                *x = if i % n < i / n {
                    0.0
                } else {
                    *x * 0.1f64.powi(row as i32)
                };
            }
            check_svd(&graded, (n, n), "graded");
            graded[5 * n + 5] = 0.0;
            graded[n * n - 1] = 0.0;
            check_svd(&graded, (n, n), "graded with zeros");
        }
        for scale in [1e-300, 1e300] {
            let large: Vec<f64> = numbers(36, 3).iter().map(|x| x * scale).collect();
            check_svd(&large, (6, 6), "extreme numbers");
        }
        for n in [1, 2, 3, 40, 130, 300] {
            let half = numbers(n * n, 11);
            let other = adjoint(&half, (n, n)).unwrap();
            let random: Vec<f64> = half.iter().zip(&other).map(|(x, y)| x + y).collect();
            // Of rank 2 at most: all other values are 0, but rounding makes them something else.
            let bits: Vec<f64> = half[..2.min(n) * n]
                .iter()
                .map(|&x| f64::from(u8::from(x > 0.0)))
                .collect();
            let columns = adjoint(&bits, (2.min(n), n)).unwrap();
            let low = product(&columns, &bits, (n, 2.min(n), n));
            for a in [random, low, identity(n), vec![1.0; n * n], vec![0.0; n * n]] {
                let (values, vectors) = eigh(a.clone(), n, true).unwrap().unwrap();
                let vectors = vectors.unwrap();
                let flipped = adjoint(&vectors, (n, n)).unwrap();
                assert!(values.is_sorted());
                close(
                    &product(&flipped, &vectors, (n, n, n)),
                    &identity(n),
                    "eigenvectors",
                );
                let mut scaled = vectors;
                for row in scaled.chunks_exact_mut(n) {
                    row.iter_mut()
                        .zip(&values)
                        .for_each(|(x, value)| *x *= value);
                }
                close(&product(&scaled, &flipped, (n, n, n)), &a, "eigenvalues");
                let (alone, _) = eigh(a, n, false).unwrap().unwrap();
                assert_eq!(alone, values);
            }
        }
        assert!(eigh(vec![f64::NAN], 1, true).unwrap().is_none());
        assert!(square_svd(vec![f64::INFINITY], 1, true).unwrap().is_none());
    }

    /// The same checks for complex numbers, where the adjoint takes the place of the transpose.
    #[test]
    fn complex_decompositions_give_the_matrix_back() {
        type C = Complex128;
        let product = |left: &[C], right: &[C], (m, k, n): (usize, usize, usize)| {
            let mut result = vec![C::ZERO; m * n];
            add_product(&mut result, left, right, (m, k, n), [false; 2]).unwrap();
            result
        };
        let close = |result: &[C], expected: &[C], what: &str| {
            assert_eq!(result.len(), expected.len());
            for (&x, &y) in result.iter().zip(expected) {
                assert!((x - y).size() < 1e-10, "{what}: {x:?} instead of {y:?}");
            }
        };
        let compute = |operation: MatrixOperation, inputs: &[&[C]], sizes: &[(usize, usize)]| {
            let mut output = vec![C::ZERO; operation.output_len(sizes).unwrap()];
            run(operation, inputs, sizes, &mut output).unwrap();
            output
        };
        for (m, n) in [(1, 1), (2, 2), (3, 5), (5, 3), (40, 40), (70, 33), (33, 70)] {
            let parts = (numbers(m * n, 3), numbers(m * n, 8));
            let a = parts.0.iter().zip(&parts.1);
            let a: Vec<C> = a.map(|(&re, &im)| Complex::new(re, im)).collect();
            let least = m.min(n);
            let one = |n: usize| -> Vec<C> { identity(n).into_iter().map(C::rounded).collect() };

            let (vectors, full) = (true, true);
            let output = compute(MatrixOperation::Svd { vectors, full }, &[&a], &[(m, n)]);
            let (u, v) = (&output[least..][..m * m], &output[least + m * m..][..n * n]);
            let mut middle = vec![C::ZERO; m * n];
            (0..least).for_each(|i| middle[i * n + i] = output[i]);
            close(
                &product(&product(u, &middle, (m, m, n)), v, (m, n, n)),
                &a,
                "svd",
            );
            close(
                &product(&adjoint(u, (m, m)).unwrap(), u, (m, m, m)),
                &one(m),
                "U",
            );

            let output = compute(MatrixOperation::Qr, &[&a], &[(m, n)]);
            let (vectors, factors) = output.split_at(m * n);
            let mut r = vectors.to_vec();
            (0..m).for_each(|row| r[row * n..][..row.min(n)].fill(C::ZERO));
            for transpose in [false, true] {
                let (start, end) = if transpose { (&a, &r) } else { (&r, &a) };
                let inputs = [vectors, factors, start];
                let sizes = [(m, n), (1, least), (m, n)];
                let output = compute(MatrixOperation::Reflect { transpose }, &inputs, &sizes);
                close(&output, end, "qr");
            }
            if m != n {
                continue;
            }

            let flipped = adjoint(&a, (n, n)).unwrap();
            let lu = compute(MatrixOperation::Lu, &[&a], &[(n, n)]);
            let (matrix, pivots) = lu[..n * n + n].split_at(n * n);
            for (transpose, a) in [(false, &a), (true, &flipped)] {
                let sizes = [(n, n), (1, n), (n, n)];
                let inputs = [matrix, pivots, &one(n)];
                let x = compute(MatrixOperation::LuSolve { transpose }, &inputs, &sizes);
                close(&product(a, &x, (n, n, n)), &one(n), "lu");
            }
            let square = product(&a, &flipped, (n, n, n));
            let output = compute(MatrixOperation::Cholesky, &[&square], &[(n, n)]);
            let lower = &output[..n * n];
            let upper = adjoint(lower, (n, n)).unwrap();
            close(&product(lower, &upper, (n, n, n)), &square, "cholesky");

            let turned = (0..n * n).map(|i| a[i % n * n + i / n]);
            let symmetric: Vec<C> = a.iter().zip(turned).map(|(&x, y)| x + y).collect();
            let sums = a.iter().zip(&flipped).map(|(&x, &y)| x + y);
            let sums: Vec<C> = sums.collect();
            for (hermitian, a) in [(false, &symmetric), (true, &sums)] {
                let ldl = compute(MatrixOperation::Ldl { hermitian }, &[a], &[(n, n)]);
                let (matrix, pivots) = ldl[..n * n + n].split_at(n * n);
                let sizes = [(n, n), (1, n), (n, n)];
                let inputs = [matrix, pivots, &one(n)];
                let x = compute(MatrixOperation::LdlSolve { hermitian }, &inputs, &sizes);
                close(&product(a, &x, (n, n, n)), &one(n), "ldl");
            }
            let output = compute(MatrixOperation::Eigh { vectors: true }, &[&sums], &[(n, n)]);
            let (values, vectors) = output[..n + n * n].split_at(n);
            let mut scaled = vectors.to_vec();
            scaled
                .iter_mut()
                .zip(values.iter().cycle())
                .for_each(|(x, &y)| *x *= y);
            close(&product(&sums, vectors, (n, n, n)), &scaled, "eigh");
            let turned = adjoint(vectors, (n, n)).unwrap();
            close(&product(&turned, vectors, (n, n, n)), &one(n), "vectors");
        }
    }

    #[test]
    fn triangular_decompositions_give_the_matrix_back() {
        for (m, n) in [(1, 1), (5, 3), (3, 5), (70, 70), (100, 45), (45, 100)] {
            let (a, least) = (numbers(m * n, 1), m.min(n));
            let mut output = vec![0.0; m * n + least + 1];
            run(MatrixOperation::Lu, &[&a], &[(m, n)], &mut output).unwrap();
            let (mut lower, mut upper) = (vec![0.0; m * least], vec![0.0; least * n]);
            for (i, &x) in output[..m * n].iter().enumerate() {
                let (row, column) = (i / n, i % n);
                if row > column {
                    lower[row * least + column] = x;
                } else {
                    upper[row * n + column] = x;
                }
            }
            for i in 0..least {
                lower[i * least + i] = 1.0;
            }
            let mut back = product(&lower, &upper, (m, least, n));
            for k in (0..least).rev() {
                swap_rows(&mut back, n, k, output[m * n + k] as usize - 1);
            }
            close(&back, &a, "lu");

            let mut output = vec![0.0; m * n + least];
            run(MatrixOperation::Qr, &[&a], &[(m, n)], &mut output).unwrap();
            let (vectors, factors) = output.split_at(m * n);
            let mut back = vectors.to_vec();
            for row in 0..m {
                back[row * n..][..row.min(n)].fill(0.0);
            }
            reflect(vectors, n, factors, &mut back, n, false).unwrap();
            close(&back, &a, "qr");
        }
        for n in [1, 4, 50, 90] {
            let (a, b) = (numbers(n * n, 2), numbers(n * 3, 4));
            let flipped = adjoint(&a, (n, n)).unwrap();
            let mut lu = vec![0.0; n * n + n + 1];
            run(MatrixOperation::Lu, &[&a], &[(n, n)], &mut lu).unwrap();
            for transpose in [false, true] {
                let mut x = vec![0.0; n * 3];
                let inputs = [&lu[..n * n], &lu[n * n..][..n], &b];
                let sizes = [(n, n), (1, n), (n, 3)];
                run(
                    MatrixOperation::LuSolve { transpose },
                    &inputs,
                    &sizes,
                    &mut x,
                )
                .unwrap();
                let back = product(if transpose { &flipped } else { &a }, &x, (n, n, 3));
                let errors: Vec<f64> = back.iter().zip(&b).map(|(x, y)| (x - y).abs()).collect();
                assert!(errors.iter().all(|&error| error < 1e-9));
            }
            let lost = [0.0, 1.0, f64::NAN, 1.0];
            let mut output = [0.0; 7];
            run(MatrixOperation::Lu, &[&lost], &[(2, 2)], &mut output).unwrap();
            assert!(output[0].is_nan() && output[6] == 0.0);
            let mut square = product(&a, &flipped, (n, n, n));
            let mut output = vec![0.0; n * n + 1];
            run(
                MatrixOperation::Cholesky,
                &[&square],
                &[(n, n)],
                &mut output,
            )
            .unwrap();
            let lower = &output[..n * n];
            let upper = adjoint(lower, (n, n)).unwrap();
            close(&product(lower, &upper, (n, n, n)), &square, "cholesky");
            assert_eq!(output[n * n], 0.0);
            square[n * n - 1] = -1.0;
            run(
                MatrixOperation::Cholesky,
                &[&square],
                &[(n, n)],
                &mut output,
            )
            .unwrap();
            assert_eq!(output[n * n], n as f64);

            let symmetric: Vec<f64> = a.iter().zip(&flipped).map(|(x, y)| x + y).collect();
            let mut output = vec![0.0; n * n + n + 1];
            run(
                MatrixOperation::Ldl { hermitian: false },
                &[&symmetric],
                &[(n, n)],
                &mut output,
            )
            .unwrap();
            let (matrix, pivots) = output[..n * n + n].split_at(n * n);
            let mut x = vec![0.0; n * 3];
            let sizes = [(n, n), (1, n), (n, 3)];
            run(
                MatrixOperation::LdlSolve { hermitian: false },
                &[matrix, pivots, &b],
                &sizes,
                &mut x,
            )
            .unwrap();
            for (x, y) in product(&symmetric, &x, (n, n, 3)).iter().zip(&b) {
                assert!((x - y).abs() < 1e-9);
            }
        }
    }
}
