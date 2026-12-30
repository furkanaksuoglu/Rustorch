//! Eigenvalues and vectors of square matrices of any kind.
//!
//! Reflections make a matrix zero below its first subdiagonal, and the QR method with two shifts
//! at a time makes it triangular. A matrix of real numbers stays real for as long as possible, so
//! that its eigenvalues are exactly real or exactly pairs `x + yi`, `x - yi`.

use crate::TensorError;
use crate::backend::{Arith, reserve_zeroed};
use crate::complex::{Complex, Complex128 as C};
use crate::linalg::{
    Number, add_product, add_scaled, dot, normalize, reflection, row_grain, shifted_q,
};
use crate::threads::{for_rows, no_output};

/// Eigenvalues, and the vectors one after the other. None if the matrix has numbers that are not
/// finite, or if the method does not converge.
type Eigen = Option<(Vec<C>, Vec<C>)>;

pub(crate) fn eig(a: Vec<C>, n: usize, vectors: bool) -> Result<Eigen, TensorError> {
    if n == 0 {
        return Ok(Some(Default::default()));
    }
    if a.iter().any(|x| x.im != 0.0) {
        let Some(schur) = Schur::new(a, n, vectors)? else {
            return Ok(None);
        };
        return schur.eigen(vectors, &[]).map(Some);
    }
    let mut parts = reserve_zeroed::<f64>(a.len())?;
    parts.iter_mut().zip(&a).for_each(|(x, z)| *x = z.re);
    let Some(real) = Schur::new(parts, n, vectors)? else {
        return Ok(None);
    };
    let complex = |values: Vec<f64>| {
        let mut result = reserve_zeroed::<C>(values.len())?;
        let numbers = result.iter_mut().zip(values);
        numbers.for_each(|(z, x)| *z = Complex::new(x, 0.0));
        Ok::<_, TensorError>(result)
    };
    let mut schur = Schur {
        n,
        h: complex(real.h)?,
        z: complex(real.z)?,
        scale: real.scale,
        balance: real.balance,
    };
    // The blocks that are left belong to pairs of eigenvalues. This is where they become complex.
    let mut second = vec![false; n];
    for place in 1..n {
        let [a, b, c, d] = schur.corner(place).map(|x| x.re);
        if c != 0.0 {
            let half = (a - d) / 2.0;
            let size = (-(half * half + b * c)).max(0.0).sqrt();
            schur.split(place, Complex::new(half, size), n, vectors);
            let first = schur.h[(place - 1) * (n + 1)];
            schur.h[place * (n + 1)] = first.conj();
            second[place] = true;
        }
    }
    schur.eigen(vectors, &second).map(Some)
}

/// `a = z h adjoint(z)`, with zeros below the diagonal of `h`, or below its 2 x 2 blocks for pairs
/// of eigenvalues that are not real.
struct Schur<T> {
    n: usize,
    h: Vec<T>,
    /// Transposed, so that its columns can be changed quickly.
    z: Vec<T>,
    /// `a` was divided by these,
    scale: [f64; 2],
    /// and its rows by these numbers, and its columns multiplied by them.
    balance: Vec<f64>,
}

impl<T: Number> Schur<T> {
    fn new(mut h: Vec<T>, n: usize, vectors: bool) -> Result<Option<Self>, TensorError> {
        // Numbers of very different sizes must not become zero before `balance` can help them.
        let largest = h.iter().map(|x| x.size()).fold(0.0, f64::max);
        // The sum of a row must be finite.
        let before = if largest > 1e280 { 2f64.powi(64) } else { 1.0 };
        h.iter_mut().for_each(|x| *x = x.scale(1.0 / before));
        if h.iter().any(|x| !x.size().is_finite()) {
            return Ok(None);
        }
        let balance = balance(&mut h, n);
        let Some(scale) = normalize(&mut h) else {
            return Ok(None);
        };
        let z = hessenberg(&mut h, n, vectors)?;
        let mut schur = Self {
            n,
            h,
            z,
            scale: [scale, before],
            balance,
        };
        Ok(schur.iterate(vectors).then_some(schur))
    }

    /// The numbers `[a, b, c, d]` of the block `[[a, b], [c, d]]` that ends at `last`.
    fn corner(&self, last: usize) -> [T; 4] {
        let at = |row: usize, column: usize| self.h[row * self.n + column];
        let first = last - 1;
        [
            at(first, first),
            at(first, last),
            at(last, first),
            at(last, last),
        ]
    }

    /// Remove one eigenvalue after the other from the end. False if that takes too long.
    fn iterate(&mut self, vectors: bool) -> bool {
        let n = self.n;
        let (mut end, mut rounds, mut left) = (n, 0, 30 * n.max(10));
        while end > 0 {
            let size = |row: usize, column: usize| self.h[row * n + column].size();
            let small = |row: &usize| {
                let near = size(row - 1, row - 1) + size(*row, *row);
                // The largest number is about 1. Products of tiny ones would become zero.
                size(*row, row - 1) <= (f64::EPSILON / 2.0 * near).max(1e-100)
            };
            let first = (1..end).rev().find(small).unwrap_or(0);
            if first > 0 {
                self.h[first * n + first - 1] = T::ZERO;
            }
            if first + 1 == end {
                (end, rounds) = (first, 0);
                continue;
            }
            if first + 2 == end {
                let [a, b, c, d] = self.corner(end - 1);
                let half = (a - d).scale(0.5);
                if let Some(root) = T::root(half * half + b * c) {
                    // The sum of two numbers with about the same direction is exact.
                    let same = (half.conj() * root).to_f64() >= 0.0;
                    let root = if same { root } else { -root };
                    self.split(end - 1, half + root, end, vectors);
                }
                (end, rounds) = (first, 0);
                continue;
            }
            if left == 0 {
                return false;
            }
            (left, rounds) = (left - 1, rounds + 1);
            self.chase(first, end, rounds % 10 == 0, vectors);
        }
        true
    }

    /// Make the block that ends at `last` triangular. `d + gap` is an eigenvalue of it, which
    /// comes first. Without vectors, only the block before `end` matters.
    fn split(&mut self, last: usize, gap: T, end: usize, vectors: bool) {
        let [_, b, c, d] = self.corner(last);
        let size = gap.square(1.0).sqrt().hypot(c.square(1.0).sqrt());
        let (x, y) = (gap.scale(1.0 / size), c.scale(1.0 / size));
        let (n, first) = (self.n, last - 1);
        let end = if vectors { n } else { end };
        // The first column of the matrix `[[x, -y'], [y, x']]` is the eigenvector.
        let (upper, lower) = self.h[first * n..].split_at_mut(n);
        for (p, q) in upper[first..end].iter_mut().zip(&mut lower[first..end]) {
            (*p, *q) = (x.conj() * *p + y.conj() * *q, x * *q - y * *p);
        }
        for row in self.h.chunks_exact_mut(n).take(last + 1) {
            let (p, q) = (row[first], row[last]);
            (row[first], row[last]) = (p * x + q * y, q * x.conj() - p * y.conj());
        }
        if vectors {
            let (upper, lower) = self.z[first * n..].split_at_mut(n);
            for (p, q) in upper.iter_mut().zip(&mut lower[..n]) {
                (*p, *q) = (*p * x + *q * y, *q * x.conj() - *p * y.conj());
            }
        }
        self.h[first * n + first] = d + gap;
        // Without a gap, both eigenvalues are `d`.
        let less = if gap == T::ZERO { gap } else { b * c / gap };
        self.h[last * n + last] = d - less;
        self.h[last * n + first] = T::ZERO;
    }

    /// One step of the QR method for the rows and columns `first..end`, at least three.
    fn chase(&mut self, first: usize, end: usize, unusual: bool, vectors: bool) {
        let n = self.n;
        // The shifts are the eigenvalues of the last block. Only their sum and product matter.
        let [a, b, c, d] = self.corner(end - 1);
        let (mut sum, mut product) = (a + d, a * d - b * c);
        if unusual {
            // Another shift ends the rare cases in which the usual one repeats itself.
            let size = c.size() + self.h[(end - 2) * n + end - 3].size();
            let shift = d + T::rounded(0.75 * size);
            sum = shift + shift;
            product = shift * shift + T::rounded(0.4375 * size * size);
        }
        // The first column of `(h - shift) (h - other shift)`, from the last row where the numbers
        // before it are too small to matter.
        let at = |row: usize, column: usize| self.h[row * n + column];
        let mut start = end - 3;
        let mut column;
        loop {
            let (a, b) = (at(start, start), at(start, start + 1));
            let (c, d) = (at(start + 1, start), at(start + 1, start + 1));
            let last = at(start + 2, start + 1);
            column = [a * (a - sum) + product + b * c, c * (a + d - sum), c * last];
            if start == first {
                break;
            }
            let largest = column.iter().fold(0.0, |most: f64, x| most.max(x.size()));
            if largest > 0.0 {
                column = column.map(|x| x.scale(1.0 / largest));
            }
            let before = at(start, start - 1).size() * (column[1].size() + column[2].size());
            let near = at(start - 1, start - 1).size() + a.size() + d.size();
            if before <= f64::EPSILON / 2.0 * column[0].size() * near {
                break;
            }
            start -= 1;
        }
        for k in start..end - 1 {
            let count = 3.min(end - k);
            if k > start {
                for (row, x) in column.iter_mut().enumerate().take(count) {
                    *x = self.h[(k + row) * n + k - 1];
                }
            }
            let rest = column[1..count].iter().copied();
            let (beta, factor, [scale, divisor]) = reflection(column[0], rest);
            if factor == T::ZERO {
                continue;
            }
            let mut v = [T::ONE; 3];
            for (v, &x) in v.iter_mut().zip(&column[..count]).skip(1) {
                *v = x * scale / divisor;
            }
            if k > start {
                self.h[k * n + k - 1] = beta;
                (1..count).for_each(|row| self.h[(k + row) * n + k - 1] = T::ZERO);
            } else if k > first {
                let before = &mut self.h[k * n + k - 1];
                *before -= factor.conj() * *before;
            }
            let v = &v[..count];
            let (top, stop) = if vectors { (0, n) } else { (first, end) };
            reflect_rows(&mut self.h[k * n..], n, k..stop, v, factor.conj());
            for row in self.h[top * n..]
                .chunks_exact_mut(n)
                .take((k + 4).min(end) - top)
            {
                let row = &mut row[k..k + count];
                let sum = row.iter().zip(v).fold(T::ZERO, |sum, (&x, &v)| sum + x * v);
                let sum = sum * factor;
                row.iter_mut()
                    .zip(v)
                    .for_each(|(x, &v)| *x -= sum * v.conj());
            }
            if vectors {
                let mut turned = [T::ONE; 3];
                turned.iter_mut().zip(v).for_each(|(to, v)| *to = v.conj());
                reflect_rows(&mut self.z[k * n..], n, 0..n, &turned[..count], factor);
            }
        }
    }
}

/// Subtract `factor * v @ (adjoint(v) @ rows)` from the first two or three rows.
fn reflect_rows<T: Number>(
    rows: &mut [T],
    n: usize,
    columns: std::ops::Range<usize>,
    v: &[T],
    factor: T,
) {
    let (first, rest) = rows.split_at_mut(n);
    let (second, rest) = rest.split_at_mut(n);
    let (first, second) = (&mut first[columns.clone()], &mut second[columns.clone()]);
    let (a, b) = (v[1].conj(), factor * v[1]);
    if let [_, _, last] = *v {
        let (c, d) = (last.conj(), factor * last);
        let third = &mut rest[columns];
        for ((x, y), z) in first.iter_mut().zip(second).zip(third) {
            let sum = *x + a * *y + c * *z;
            *x -= factor * sum;
            *y -= b * sum;
            *z -= d * sum;
        }
    } else {
        for (x, y) in first.iter_mut().zip(second) {
            let sum = *x + a * *y;
            *x -= factor * sum;
            *y -= b * sum;
        }
    }
}

impl Schur<C> {
    /// The eigenvalues and vectors of a triangular `h`. `second` marks those that are the conjugate
    /// of the one before, and is empty if the original matrix was not real.
    fn eigen(self, vectors: bool, second: &[bool]) -> Result<(Vec<C>, Vec<C>), TensorError> {
        let (n, h) = (self.n, &self.h);
        let values: Vec<C> = (0..n)
            .map(|k| h[k * (n + 1)].scaled(self.scale[0]).scaled(self.scale[1]))
            .collect();
        if !vectors {
            return Ok((values, Vec::new()));
        }
        // The vectors of the triangle, one in each row.
        let mut rows = reserve_zeroed::<C>(n * n)?;
        for (k, row) in rows.chunks_exact_mut(n).enumerate() {
            if second.get(k) == Some(&true) {
                continue;
            }
            let value = h[k * (n + 1)];
            let least = (f64::EPSILON * value.size()).max(f64::MIN_POSITIVE / f64::EPSILON);
            row[k] = C::ONE;
            for i in (0..k).rev() {
                let known = i + 1..k + 1;
                let sum = dot(&h[i * n..][known.clone()], &row[known], |x| x);
                let mut gap = value - h[i * (n + 1)];
                if gap.size() < least {
                    gap = C::rounded(least);
                }
                row[i] = sum / gap;
                let size = row[i].size();
                if size > 1e100 {
                    row[i..=k]
                        .iter_mut()
                        .for_each(|x| *x = x.scaled(1.0 / size));
                }
            }
        }
        let mut result = reserve_zeroed::<C>(n * n)?;
        add_product(&mut result, &rows, &self.z, (n, n, n), [false; 2])?;
        for k in 0..n {
            let (before, row) = result.split_at_mut(k * n);
            let row = &mut row[..n];
            if second.get(k) == Some(&true) {
                let first = &before[(k - 1) * n..];
                row.iter_mut().zip(first).for_each(|(x, y)| *x = y.conj());
                continue;
            }
            // The length becomes 1, and the largest number real.
            let shrink = |row: &mut [C]| {
                let largest = row.iter().fold(0.0, |most: f64, x| most.max(x.size()));
                row.iter_mut().for_each(|x| *x = x.scaled(1.0 / largest));
            };
            shrink(row);
            for (x, &factor) in row.iter_mut().zip(&self.balance) {
                *x = x.scaled(factor);
            }
            shrink(row);
            let length = row.iter().map(|x| x.square(1.0)).sum::<f64>().sqrt();
            let place = (0..n).max_by(|&i, &j| row[i].square(1.0).total_cmp(&row[j].square(1.0)));
            let place = place.unwrap_or(0);
            let turn = row[place]
                .conj()
                .scaled(1.0 / row[place].square(1.0).sqrt() / length);
            row.iter_mut().for_each(|x| *x *= turn);
            row[place].im = 0.0;
            if !second.is_empty() && values[k].im == 0.0 {
                row.iter_mut().for_each(|x| x.im = 0.0);
            }
        }
        Ok((values, result))
    }
}

/// Multiply columns by powers of 2 and divide the same rows by them, so that both have about the
/// same size. This makes the results more exact.
fn balance<T: Number>(a: &mut [T], n: usize) -> Vec<f64> {
    let mut factors = vec![1.0; n];
    let mut done = false;
    while !done {
        done = true;
        for i in 0..n {
            let others = || (0..n).filter(|&j| j != i);
            let mut column: f64 = others().map(|j| a[j * n + i].size()).sum();
            let row: f64 = others().map(|j| a[i * n + j].size()).sum();
            if column == 0.0 || row == 0.0 {
                continue;
            }
            let (sum, mut factor) = (column + row, 1.0);
            while column < row / 2.0 {
                (factor, column) = (factor * 2.0, column * 4.0);
            }
            while column >= row * 2.0 {
                (factor, column) = (factor / 2.0, column / 4.0);
            }
            let total = factors[i] * factor;
            if (column + row) / factor < 0.95 * sum && (1e-290..1e290).contains(&total) {
                done = false;
                factors[i] = total;
                let row = a[i * n..][..n].iter_mut();
                row.for_each(|x| *x = x.scale(1.0 / factor));
                let column = a[i..].iter_mut().step_by(n);
                column.for_each(|x| *x = x.scale(factor));
            }
        }
    }
    factors
}

/// Make a matrix zero below its first subdiagonal, with reflections from both sides. Returns their
/// product, transposed.
fn hessenberg<T: Number>(a: &mut [T], n: usize, vectors: bool) -> Result<Vec<T>, TensorError> {
    let inner = n - 1;
    let mut reflections = reserve_zeroed::<T>(if vectors { inner * inner } else { 0 })?;
    let mut factors = reserve_zeroed::<T>(inner)?;
    let [mut v, mut sums] = [(); 2].map(|()| vec![T::ZERO; n]);
    for k in 0..inner.max(1) - 1 {
        let first = k + 1;
        let rest = a.iter().skip((first + 1) * n + k).step_by(n);
        let (beta, factor, [scale, divisor]) = reflection(a[first * n + k], rest.copied());
        factors[k] = factor;
        if factor == T::ZERO {
            continue;
        }
        v[first] = T::ONE;
        a[first * n + k] = beta;
        for row in first + 1..n {
            v[row] = a[row * n + k] * scale / divisor;
            a[row * n + k] = T::ZERO;
            if vectors {
                reflections[(row - 1) * inner + k] = v[row];
            }
        }
        // Each thread adds up some of the columns, so that their number changes no result.
        let grain = (4 * row_grain() / (n - k)).max(8);
        let known = &*a;
        for_rows(
            (&mut sums[first..], 1),
            no_output(),
            grain,
            |start, sums, _| {
                sums.fill(T::ZERO);
                for row in first..n {
                    let columns = first + start..first + start + sums.len();
                    add_scaled(sums, v[row].conj(), &known[row * n..][columns]);
                }
            },
        );
        let (v, sums) = (&v[first..], &sums[first..]);
        for_rows((&mut *a, n), no_output(), row_grain(), |start, rows, _| {
            for (row, x) in (start..).zip(rows.chunks_exact_mut(n)) {
                let x = &mut x[first..];
                if row >= first {
                    add_scaled(x, -(factor.conj() * v[row - first]), sums);
                }
                let sum = dot(x, v, |v| v) * factor;
                x.iter_mut().zip(v).for_each(|(x, v)| *x -= sum * v.conj());
            }
        });
    }
    if !vectors {
        return Ok(Vec::new());
    }
    let q = shifted_q(&reflections, &factors, n)?;
    let mut turned = reserve_zeroed::<T>(n * n)?;
    for (row, q) in q.chunks_exact(n).enumerate() {
        let column = turned[row..].iter_mut().step_by(n);
        column.zip(q).for_each(|(to, &x)| *to = x);
    }
    Ok(turned)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks `a v = value v` for all vectors, their length, and the pairs of real matrices.
    fn check(a: &[C], n: usize, what: &str) {
        let (values, vectors) = eig(a.to_vec(), n, true).unwrap().expect(what);
        let largest = a.iter().fold(1e-300, |most: f64, x| most.max(x.size()));
        for (value, vector) in values.iter().zip(vectors.chunks_exact(n)) {
            let length: f64 = vector.iter().map(|x| x.square(1.0)).sum();
            assert!(
                (length - 1.0).abs() < 1e-12,
                "{what}: the length is {length}"
            );
            for (row, &x) in a.chunks_exact(n).zip(vector) {
                let error = (dot(row, vector, |x| x) - *value * x).size() / largest;
                assert!(error < 1e-13 * n as f64, "{what}: an error of {error}");
            }
        }
        let trace = (0..n).fold(C::ZERO, |sum, i| sum + a[i * (n + 1)]);
        let sum = values.iter().fold(C::ZERO, |sum, &x| sum + x);
        assert!(
            (trace - sum).size() / largest < 1e-13 * n as f64,
            "{what}: the trace"
        );
        if a.iter().all(|x| x.im == 0.0) {
            let mut left = values.iter();
            while let Some(value) = left.next() {
                if value.im != 0.0 {
                    assert_eq!(left.next(), Some(&value.conj()), "{what}");
                }
            }
        }
        let (alone, _) = eig(a.to_vec(), n, false).unwrap().expect(what);
        for value in &alone {
            let near = values.iter().map(|&x| (x - *value).size() / largest);
            // Equal eigenvalues are only exact to a root of the precision.
            assert!(
                near.fold(f64::MAX, f64::min) < 1e-5,
                "{what}: {value:?} alone"
            );
        }
    }

    #[test]
    fn eigenvectors_only_change_their_length() {
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f64 / (1 << 23) as f64 - 1.0
        };
        for n in [1, 2, 3, 4, 5, 8, 17, 40, 90] {
            let real: Vec<C> = (0..n * n).map(|_| Complex::new(next(), 0.0)).collect();
            let complex: Vec<C> = real.iter().map(|x| Complex::new(x.re, next())).collect();
            let one = |i: usize| f64::from(u8::from(i.is_multiple_of(n + 1)));
            // Turning all places by one has the eigenvalues of length 1 with the same distances.
            let turn = |i: usize| f64::from(u8::from((i / n + 1) % n == i % n));
            for (a, what) in [
                (real.clone(), "real numbers"),
                (complex.clone(), "complex numbers"),
                (vec![C::ZERO; n * n], "zeros"),
                (vec![C::ONE; n * n], "ones"),
                (
                    (0..n * n).map(|i| C::rounded(one(i))).collect(),
                    "the identity",
                ),
                ((0..n * n).map(|i| C::rounded(turn(i))).collect(), "a turn"),
                (
                    real.iter().map(|x| x.scaled(1e-200)).collect(),
                    "small numbers",
                ),
                (
                    complex.iter().map(|x| x.scaled(1e200)).collect(),
                    "large numbers",
                ),
            ] {
                check(&a, n, &format!("{n} rows of {what}"));
            }
        }
        // One vector for three equal eigenvalues, and rows of very different sizes.
        let jordan = [2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 2.0].map(C::rounded);
        check(&jordan, 3, "a Jordan block");
        for (a, n) in [
            (vec![1.0, 0.0, 1.0, 1.0], 2),
            (vec![0.0, 0.0, 1.0, 0.0], 2),
            (vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 3.0], 3),
        ] {
            let a: Vec<C> = a.into_iter().map(C::rounded).collect();
            check(&a, n, "a lower Jordan block");
        }
        for (a, sizes) in [
            (vec![1.0, 1e200, 1e-200, 1.0], [0.0, 2.0].as_slice()),
            (vec![1.0, 1e-250, 1e250, 1.0], &[0.0, 2.0]),
            (
                vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1e-300, 0.0, 0.0],
                &[1e-100; 3],
            ),
        ] {
            let a = a.into_iter().map(C::rounded).collect();
            let (values, _) = eig(a, sizes.len(), true).unwrap().unwrap();
            let mut found: Vec<f64> = values.iter().map(|x| x.square(1e100).sqrt()).collect();
            found.sort_by(f64::total_cmp);
            for (found, size) in found.iter().zip(sizes) {
                let error = (found / 1e100 - size).abs();
                assert!(error <= 1e-14 * sizes[sizes.len() - 1], "{values:?}");
            }
        }
        let (values, _) = eig([1.0, 1e10, 1e-10, 2.0].map(C::rounded).to_vec(), 2, false)
            .unwrap()
            .unwrap();
        let mut values = values.iter().map(|x| x.re).collect::<Vec<_>>();
        values.sort_by(f64::total_cmp);
        assert!(
            (values[0] - 0.381_966_011_250_105_1).abs() < 1e-15,
            "{values:?}"
        );
        assert!(eig(vec![C::rounded(f64::NAN)], 1, true).unwrap().is_none());
        assert!(eig(Vec::new(), 0, true).unwrap().is_some());
    }
}
