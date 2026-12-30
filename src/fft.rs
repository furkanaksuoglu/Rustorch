//! Discrete Fourier transforms of any length along one dimension.
//!
//! Lengths whose prime factors are at most 13 take Stockham's steps, which need no reordering;
//! others become a convolution (Bluestein's algorithm). Several lines are transformed at once,
//! with their numbers next to each other, so that the processor can compute them together.

use crate::autograd::Rule;
use crate::backend::{Element, reserve, reserve_zeroed};
use crate::complex::Complex;
use crate::threads::{collect_rows, for_rows, no_output};
use crate::{DType, Tensor, TensorError, wrap_dim};
use std::array::from_fn;
use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};
use std::sync::{Arc, Mutex, PoisonError};

/// The number of elements that are worth a thread.
const GRAIN: usize = 1 << 13;
/// So many lines are transformed at once, as long as they have at most `BLOCK` numbers.
const LANES: usize = 16;
const BLOCK: usize = 1 << 16;
/// So many plans are kept, if their lengths are at most `LONGEST_PLAN`.
const PLANS: usize = 16;
const LONGEST_PLAN: usize = 1 << 20;

/// The type of the real and imaginary parts.
trait Part: Element + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    const ZERO: Self;
    fn of(value: f64) -> Self;
    fn plans() -> &'static Mutex<Vec<Arc<Plan<Self>>>>;
}

macro_rules! part {
    ($($type:ty),*) => {$(
        impl Part for $type {
            const ZERO: Self = 0.0;
            fn of(value: f64) -> Self {
                value as Self
            }
            fn plans() -> &'static Mutex<Vec<Arc<Plan<Self>>>> {
                static PLANS: Mutex<Vec<Arc<Plan<$type>>>> = Mutex::new(Vec::new());
                &PLANS
            }
        }
    )*};
}

part!(f32, f64);

/// Real and imaginary parts, each `values[position * lanes + lane]`.
type Parts<'a, T> = [&'a mut [T]; 2];

/// The cosine and sine of `2 pi k / n`, from an angle of at most an eighth turn.
fn turn(k: usize, n: usize) -> [f64; 2] {
    let (mut eighths, n) = (8 * (k as u128 % n as u128), n as u128);
    let below = eighths > 4 * n;
    if below {
        eighths = 8 * n - eighths;
    }
    let left = eighths > 2 * n;
    if left {
        eighths = 4 * n - eighths;
    }
    let steep = eighths > n;
    if steep {
        eighths = 2 * n - eighths;
    }
    let (sin, cos) = (PI * eighths as f64 / (4 * n) as f64).sin_cos();
    let (sin, cos) = if steep { (cos, sin) } else { (sin, cos) };
    [
        if left { -cos } else { cos },
        if below { -sin } else { sin },
    ]
}

/// `turn(k, n)` for many `k`, from two small tables.
struct Turns {
    n: usize,
    bits: u32,
    low: Vec<[f64; 2]>,
    high: Vec<[f64; 2]>,
}

impl Turns {
    fn new(n: usize) -> Self {
        let bits = n.ilog2().div_ceil(2);
        Self {
            n,
            bits,
            low: (0..1 << bits).map(|k| turn(k, n)).collect(),
            high: (0..=n >> bits).map(|k| turn(k << bits, n)).collect(),
        }
    }

    fn at(&self, k: usize) -> [f64; 2] {
        let k = k % self.n;
        let ([a, b], [c, d]) = (
            self.high[k >> self.bits],
            self.low[k & ((1 << self.bits) - 1)],
        );
        [a * c - b * d, a * d + b * c]
    }
}

/// One step: `radix` parts of the numbers become one, for `rest` different factors.
struct Stage<T> {
    radix: usize,
    rest: usize,
    /// The cosines and then the negative sines for each part except the first.
    factors: Vec<T>,
}

struct Plan<T> {
    len: usize,
    stages: Vec<Stage<T>>,
    chirp: Option<Box<Chirp<T>>>,
}

/// For Bluestein's algorithm: `jk = (j^2 + k^2 - (k - j)^2) / 2` makes a transform a convolution.
struct Chirp<T> {
    factors: [Vec<T>; 2],
    /// The transform of the mirrored factors.
    filter: [Vec<T>; 2],
    plan: Plan<T>,
}

fn zeros<T: Part>(len: usize) -> Result<[Vec<T>; 2], TensorError> {
    Ok([reserve_zeroed(len)?, reserve_zeroed(len)?])
}

/// The factors 4, 2, 3, 5, 7, 11 and 13 of a length, or None if it has others.
fn radices(mut len: usize) -> Option<Vec<usize>> {
    let mut found = Vec::new();
    for radix in [4, 2, 3, 5, 7, 11, 13] {
        while len.is_multiple_of(radix) {
            len /= radix;
            found.push(radix);
        }
    }
    (len == 1).then_some(found)
}

impl<T: Part> Plan<T> {
    /// The plan for this length, which must not be 0, from an earlier transform or a new one.
    fn get(len: usize) -> Result<Arc<Self>, TensorError> {
        // Another thread's panic cannot leave a plan half done.
        let plans = || T::plans().lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(plan) = plans().iter().find(|plan| plan.len == len) {
            return Ok(plan.clone());
        }
        let plan = Arc::new(Self::new(len)?);
        if len <= LONGEST_PLAN {
            let mut plans = plans();
            if plans.len() == PLANS {
                plans.remove(0);
            }
            plans.push(plan.clone());
        }
        Ok(plan)
    }

    fn new(len: usize) -> Result<Self, TensorError> {
        let Some(radices) = radices(len) else {
            return Ok(Self {
                len,
                stages: Vec::new(),
                chirp: Some(Box::new(Chirp::new(len)?)),
            });
        };
        let turns = Turns::new(len);
        let mut rest = len;
        let mut stages = Vec::with_capacity(radices.len());
        for radix in radices {
            let step = len / rest;
            rest /= radix;
            let mut factors = reserve(2 * (radix - 1) * rest)?;
            for part in 1..radix {
                let angles = || (0..rest).map(|place| turns.at(step * part * place));
                factors.extend(angles().map(|[cos, _]| T::of(cos)));
                factors.extend(angles().map(|[_, sin]| T::of(-sin)));
            }
            stages.push(Stage {
                radix,
                rest,
                factors,
            });
        }
        Ok(Self {
            len,
            stages,
            chirp: None,
        })
    }

    /// Transform the numbers in `data`. The result is in `other` if `self.moves()`, or else in
    /// `data`; the other one is overwritten.
    fn run(
        &self,
        data: Parts<'_, T>,
        other: Parts<'_, T>,
        lanes: usize,
    ) -> Result<(), TensorError> {
        if let Some(chirp) = &self.chirp {
            return chirp.run(data, lanes);
        }
        let (mut from, mut to, mut width) = (data, other, lanes);
        for stage in &self.stages {
            stage.run(&from, &mut to, width);
            std::mem::swap(&mut from, &mut to);
            width *= stage.radix;
        }
        Ok(())
    }

    fn moves(&self) -> bool {
        self.stages.len() % 2 == 1
    }
}

impl<T: Part> Chirp<T> {
    fn new(len: usize) -> Result<Self, TensorError> {
        let error = || TensorError("the transform is too long".into());
        let needed = len.checked_mul(2).ok_or_else(error)? - 1;
        let power = needed.checked_next_power_of_two().ok_or_else(error)?;
        // Three quarters of it are often enough.
        let size = if power / 4 * 3 >= needed {
            power / 4 * 3
        } else {
            power
        };
        let turns = |k: usize| {
            turn(
                (k as u128 * k as u128 % (2 * len as u128)) as usize,
                2 * len,
            )
        };
        let [mut cos, mut sin] = [reserve(len)?, reserve(len)?];
        let mut filter = zeros(size)?;
        for k in 0..len {
            let [x, y] = turns(k).map(T::of);
            cos.push(x);
            sin.push(T::ZERO - y);
            for place in [k, (size - k) % size] {
                (filter[0][place], filter[1][place]) = (x, y);
            }
        }
        let plan = Plan::new(size)?;
        let mut other = zeros(size)?;
        plan.run(slices(&mut filter), slices(&mut other), 1)?;
        // The inverse transform later needs this factor.
        let scale = T::of(1.0 / size as f64);
        let mut filter = if plan.moves() { other } else { filter };
        filter.iter_mut().flatten().for_each(|x| *x = *x * scale);
        Ok(Self {
            factors: [cos, sin],
            filter,
            plan,
        })
    }

    fn run(&self, data: Parts<'_, T>, lanes: usize) -> Result<(), TensorError> {
        let size = self.plan.len * lanes;
        let (mut numbers, mut other) = (zeros(size)?, zeros(size)?);
        for (x, y) in numbers.iter_mut().zip(&data) {
            x[..y.len()].copy_from_slice(y);
        }
        multiply(slices(&mut numbers), &self.factors, lanes);
        self.plan
            .run(slices(&mut numbers), slices(&mut other), lanes)?;
        if self.plan.moves() {
            std::mem::swap(&mut numbers, &mut other);
        }
        multiply(slices(&mut numbers), &self.filter, lanes);
        // With the parts exchanged, it is the inverse transform.
        numbers.swap(0, 1);
        other.swap(0, 1);
        self.plan
            .run(slices(&mut numbers), slices(&mut other), lanes)?;
        let [im, re] = if self.plan.moves() { other } else { numbers };
        let [to_re, to_im] = data;
        to_re.copy_from_slice(&re[..to_re.len()]);
        to_im.copy_from_slice(&im[..to_im.len()]);
        multiply([to_re, to_im], &self.factors, lanes);
        Ok(())
    }
}

fn slices<T>(parts: &mut [Vec<T>; 2]) -> Parts<'_, T> {
    parts.each_mut().map(Vec::as_mut_slice)
}

/// Multiply the numbers at each position by the factor for it.
fn multiply<T: Part>([re, im]: Parts<'_, T>, factors: &[Vec<T>; 2], lanes: usize) {
    let rows = re.chunks_exact_mut(lanes).zip(im.chunks_exact_mut(lanes));
    for ((re, im), (&c, &d)) in rows.zip(factors[0].iter().zip(&factors[1])) {
        for (a, b) in re.iter_mut().zip(im) {
            (*a, *b) = (*a * c - *b * d, *a * d + *b * c);
        }
    }
}

/// So many numbers are computed together.
const WIDE: usize = 4;

/// Numbers that the processor computes together.
#[derive(Clone, Copy)]
struct Wide<T, const W: usize>([T; W]);

impl<T: Part, const W: usize> Wide<T, W> {
    #[inline(always)]
    fn read(values: &[T], start: usize) -> Self {
        // As one block, because the compiler would not join the tests of single elements.
        match values[start..].first_chunk::<W>() {
            Some(numbers) => Self(*numbers),
            None => unreachable!("a line ends inside of a block"),
        }
    }

    /// Numbers that are `step` apart.
    #[inline(always)]
    fn read_apart(values: &[T], start: usize, step: usize) -> Self {
        if step == 1 {
            return Self::read(values, start);
        }
        let values = &values[start..][..(W - 1) * step + 1];
        Self(from_fn(|lane| values[lane * step]))
    }
}

macro_rules! wide {
    ($($name:ident $method:ident $operator:tt),*) => {$(
        impl<T: Part, const W: usize> $name for Wide<T, W> {
            type Output = Self;
            #[inline(always)]
            fn $method(mut self, other: Self) -> Self {
                for lane in 0..W {
                    self.0[lane] = self.0[lane] $operator other.0[lane];
                }
                self
            }
        }
    )*};
}

wide!(Add add +, Sub sub -, Mul mul *);

/// The transform of `R` numbers, where `circle` has the cosines and sines of the `R`th turns.
#[inline(always)]
fn small<T: Part, const R: usize, const W: usize>(
    x: [[Wide<T, W>; 2]; R],
    circle: &[[T; 2]; R],
) -> [[Wide<T, W>; 2]; R] {
    let plus = |a: [Wide<T, W>; 2], b: [Wide<T, W>; 2]| [a[0] + b[0], a[1] + b[1]];
    let minus = |a: [Wide<T, W>; 2], b: [Wide<T, W>; 2]| [a[0] - b[0], a[1] - b[1]];
    let mut y = x;
    if R == 2 {
        (y[0], y[1]) = (plus(x[0], x[1]), minus(x[0], x[1]));
        return y;
    }
    if R == 4 {
        let (a, b) = (plus(x[0], x[2]), minus(x[0], x[2]));
        let (c, d) = (plus(x[1], x[3]), minus(x[1], x[3]));
        (y[0], y[2]) = (plus(a, c), minus(a, c));
        y[1] = [b[0] + d[1], b[1] - d[0]];
        y[3] = [b[0] - d[1], b[1] + d[0]];
        return y;
    }
    // The numbers at `k` and `R - k` turn in opposite directions, so they share the products.
    for k in 1..=R / 2 {
        y[0] = plus(y[0], x[k]);
        y[0] = plus(y[0], x[R - k]);
    }
    for k in 1..=R / 2 {
        let zero = Wide([T::ZERO; W]);
        let (mut even, mut odd) = (x[0], [zero; 2]);
        for j in 1..=R / 2 {
            let [cos, sin] = circle[j * k % R].map(|part| Wide([part; W]));
            let (sum, difference) = (plus(x[j], x[R - j]), minus(x[j], x[R - j]));
            even = plus(even, sum.map(|part| part * cos));
            odd = plus(odd, difference.map(|part| part * sin));
        }
        y[k] = [even[0] + odd[1], even[1] - odd[0]];
        y[R - k] = [even[0] - odd[1], even[1] + odd[0]];
    }
    y
}

impl<T: Part> Stage<T> {
    /// `width` numbers next to each other have the same factors.
    fn run(&self, from: &Parts<'_, T>, to: &mut Parts<'_, T>, width: usize) {
        match self.radix {
            2 => self.steps::<2>(from, to, width),
            3 => self.steps::<3>(from, to, width),
            4 => self.steps::<4>(from, to, width),
            5 => self.steps::<5>(from, to, width),
            7 => self.steps::<7>(from, to, width),
            11 => self.steps::<11>(from, to, width),
            _ => self.steps::<13>(from, to, width),
        }
    }

    #[inline(never)]
    fn steps<const R: usize>(&self, from: &Parts<'_, T>, to: &mut Parts<'_, T>, width: usize) {
        let circle = from_fn(|k| turn(k, R).map(T::of));
        let [to_re, to_im] = to;
        let mut start = 0;
        if width < WIDE {
            // Numbers with different factors, whose results are not next to each other.
            while start + WIDE <= self.rest {
                for lane in 0..width {
                    let x = from_fn(|part| {
                        let start = (part * self.rest + start) * width + lane;
                        [0, 1].map(|half| Wide::read_apart(from[half], start, width))
                    });
                    let factor =
                        |at: usize| Wide::<T, WIDE>::read(&self.factors, at * self.rest + start);
                    let y = turned(small(x, &circle), factor);
                    for (half, to) in [&mut **to_re, &mut **to_im].into_iter().enumerate() {
                        let to = &mut to[start * R * width..][..WIDE * R * width];
                        for (place, row) in to.chunks_exact_mut(R * width).enumerate() {
                            let row = row[lane..].iter_mut().step_by(width);
                            for (to, y) in row.zip(&y) {
                                *to = y[half].0[place];
                            }
                        }
                    }
                }
                start += WIDE;
            }
        }
        for place in start..self.rest {
            let mut lane = 0;
            while lane + WIDE <= width {
                self.step::<R, WIDE>(from, [to_re, to_im], (place, lane, width), &circle);
                lane += WIDE;
            }
            while lane < width {
                self.step::<R, 1>(from, [to_re, to_im], (place, lane, width), &circle);
                lane += 1;
            }
        }
    }

    /// `W` numbers with the same factors.
    #[inline(always)]
    fn step<const R: usize, const W: usize>(
        &self,
        [from_re, from_im]: &Parts<'_, T>,
        [to_re, to_im]: Parts<'_, T>,
        (place, lane, width): (usize, usize, usize),
        circle: &[[T; 2]; R],
    ) {
        let mut y = small(
            from_fn(|part| {
                let start = (part * self.rest + place) * width + lane;
                [
                    Wide::<T, W>::read(from_re, start),
                    Wide::read(from_im, start),
                ]
            }),
            circle,
        );
        if self.rest > 1 {
            y = turned(y, |at| Wide([self.factors[at * self.rest + place]; W]));
        }
        for (part, [re, im]) in y.into_iter().enumerate() {
            let start = (place * R + part) * width + lane;
            to_re[start..start + W].copy_from_slice(&re.0);
            to_im[start..start + W].copy_from_slice(&im.0);
        }
    }
}

/// Each part except the first one times its factor, whose halves `factor` gives in their order.
#[inline(always)]
fn turned<T: Part, const R: usize, const W: usize>(
    mut y: [[Wide<T, W>; 2]; R],
    factor: impl Fn(usize) -> Wide<T, W>,
) -> [[Wide<T, W>; 2]; R] {
    for (part, [a, b]) in y.iter_mut().skip(1).enumerate() {
        let (cos, sin) = (factor(2 * part), factor(2 * part + 1));
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
    y
}

/// Lines of numbers in a tensor: `inner` lines are next to each other, number by number.
#[derive(Clone, Copy)]
struct Lines {
    count: usize,
    inner: usize,
    /// How many are transformed at once.
    lanes: usize,
}

/// A block of lines: the first one, and how many.
type Block = (usize, usize);

impl Lines {
    fn new(shape: &[usize], dim: usize, len: usize) -> Self {
        let inner: usize = shape[dim + 1..].iter().product();
        let outer: usize = shape[..dim].iter().product();
        // A long line whose numbers are next to each other is fast enough alone.
        let lanes = match inner == 1 && len >= 64 {
            true => 1,
            false => (BLOCK / len).clamp(1, LANES),
        };
        Self {
            count: outer * inner,
            inner,
            lanes,
        }
    }

    /// Call `write(position, lane, numbers)` for all numbers of a block of lines, each of `len`:
    /// the first of `numbers` belongs to this position and lane, and the others to the next lanes.
    #[inline(always)]
    fn gather<E>(
        &self,
        values: &[E],
        len: usize,
        (first, lanes): Block,
        mut write: impl FnMut(usize, usize, &[E]),
    ) {
        if self.inner == 1 {
            for (lane, line) in values[first * len..]
                .chunks_exact(len)
                .take(lanes)
                .enumerate()
            {
                for (position, number) in line.iter().enumerate() {
                    write(position, lane, std::slice::from_ref(number));
                }
            }
            return;
        }
        let mut lane = 0;
        while lane < lanes {
            let (outer, start) = ((first + lane) / self.inner, (first + lane) % self.inner);
            let count = (self.inner - start).min(lanes - lane);
            let rows = values[outer * len * self.inner..].chunks_exact(self.inner);
            for (position, row) in rows.take(len).enumerate() {
                write(position, lane, &row[start..start + count]);
            }
            lane += count;
        }
    }

    /// Transform blocks of lines with `transform(block, output)`, whose output has `len` numbers
    /// for each line, and put these into the order of a tensor.
    fn run<T: Part, E: Element>(
        &self,
        len: usize,
        transform: impl Fn(Block, Parts<'_, T>) -> Result<(), TensorError> + Sync,
        number: impl Fn(T, T) -> E + Copy + Sync,
    ) -> Result<Vec<E>, TensorError> {
        let (count, inner, lanes) = (self.count, self.inner, self.lanes);
        let (size, block) = (count * len, lanes * len);
        let failed = Mutex::new(None);
        let check = |result: Result<(), TensorError>| {
            if let Err(error) = result {
                *failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
            }
        };
        let result = if inner == 1 {
            // Each thread makes whole lines.
            collect_rows((size, len), no_output(), GRAIN, |first, output, _| {
                let last = first + output.len() / len;
                let mut parts = match zeros::<T>(block.min(output.len())) {
                    Ok(parts) => parts,
                    Err(error) => {
                        check(Err(error));
                        output.extend((0..output.len()).map(|_| number(T::ZERO, T::ZERO)));
                        return;
                    }
                };
                for first in (first..last).step_by(lanes) {
                    let lanes = lanes.min(last - first);
                    let [re, im] = parts.each_mut().map(|part| &mut part[..lanes * len]);
                    check(transform((first, lanes), [re, im]));
                    if lanes == 1 {
                        let numbers = re.iter().zip(&*im);
                        output.extend(numbers.map(|(&re, &im)| number(re, im)));
                        continue;
                    }
                    for lane in 0..lanes {
                        let numbers = re[lane..].iter().zip(&im[lane..]).step_by(lanes);
                        output.extend(numbers.map(|(&re, &im)| number(re, im)));
                    }
                }
            })
        } else {
            let [mut re, mut im] = zeros::<T>(size)?;
            for_rows(
                (&mut re, block),
                (&mut im, block),
                GRAIN,
                |first, re, im| {
                    let blocks = re.chunks_mut(block).zip(im.chunks_mut(block));
                    for (index, (re, im)) in (first..).zip(blocks) {
                        check(transform((index * lanes, re.len() / len), [re, im]));
                    }
                },
            );
            collect_rows((size, inner), no_output(), GRAIN, |first, output, _| {
                for row in first..first + output.len() / inner {
                    let (outer, position) = (row / len, row % len);
                    let mut done = 0;
                    while done < inner {
                        // The place in the block of this line, which can have fewer lines.
                        let line = outer * inner + done;
                        let lane = line % lanes;
                        let step = lanes.min(count - (line - lane));
                        let start = (line - lane) * len + position * step + lane;
                        let run = (step - lane).min(inner - done);
                        let numbers = re[start..start + run].iter().zip(&im[start..]);
                        output.extend(numbers.map(|(&re, &im)| number(re, im)));
                        done += run;
                    }
                }
            })
        };
        match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(error) => Err(error),
            None => result,
        }
    }
}

/// Write the parts of complex numbers next to each other.
#[inline(always)]
fn split<T: Part>(numbers: &[Complex<T>], re: &mut [T], im: &mut [T]) {
    for ((a, b), number) in re.iter_mut().zip(im).zip(numbers) {
        (*a, *b) = (number.re, number.im);
    }
}

/// The transform of complex numbers, or the inverse one, times `scale`.
fn complex<T: Part>(
    values: &[Complex<T>],
    (lines, len): (Lines, usize),
    inverse: bool,
    scale: f64,
) -> Result<Vec<Complex<T>>, TensorError>
where
    Complex<T>: Element,
{
    let (plan, scale) = (Plan::<T>::get(len)?, T::of(scale));
    lines.run(
        len,
        |(first, lanes), output| {
            let mut other = zeros::<T>(len * lanes)?;
            let other = slices(&mut other);
            let (mut data, mut rest) = match plan.moves() {
                true => (other, output),
                false => (output, other),
            };
            let [re, im] = &mut data;
            if lines.inner == 1 && lanes == 1 {
                split(&values[first * len..][..len], re, im);
            } else {
                lines.gather(values, len, (first, lanes), |position, lane, numbers| {
                    let start = position * lanes + lane;
                    split(numbers, &mut re[start..], &mut im[start..]);
                });
            }
            if inverse {
                // With the parts exchanged, it is the inverse transform.
                data.swap(0, 1);
                rest.swap(0, 1);
            }
            plan.run(data, rest, lanes)
        },
        |re, im| Complex::new(re * scale, im * scale),
    )
}

/// The first half of the transform of real numbers; the rest mirrors it.
fn real_to_complex<T: Part>(
    values: &[T],
    (lines, len): (Lines, usize),
    scale: f64,
) -> Result<Vec<Complex<T>>, TensorError>
where
    Complex<T>: Element,
{
    // Two neighbours become one complex number if that is possible.
    let packed = len.is_multiple_of(2);
    let size = if packed { len / 2 } else { len };
    let (plan, turns) = (Plan::<T>::get(size)?, turns_of(len, size)?);
    let scale = T::of(if packed { scale / 2.0 } else { scale });
    lines.run(
        len / 2 + 1,
        |(first, lanes), [to_re, to_im]| {
            let (mut numbers, mut other) = (zeros::<T>(size * lanes)?, zeros::<T>(size * lanes)?);
            let [re, im] = &mut numbers;
            if packed && lines.inner == 1 && lanes == 1 {
                let (pairs, _) = values[first * len..][..len].as_chunks::<2>();
                for ((a, b), pair) in re.iter_mut().zip(im).zip(pairs) {
                    [*a, *b] = *pair;
                }
            } else {
                lines.gather(values, len, (first, lanes), |position, lane, row| {
                    let (part, position) = match packed {
                        true if position % 2 == 1 => (&mut *im, position / 2),
                        true => (&mut *re, position / 2),
                        false => (&mut *re, position),
                    };
                    let part = part[position * lanes + lane..].iter_mut();
                    part.zip(row).for_each(|(to, &x)| *to = x);
                });
            }
            plan.run(slices(&mut numbers), slices(&mut other), lanes)?;
            let [re, im] = if plan.moves() { other } else { numbers };
            if !packed {
                to_re.copy_from_slice(&re[..to_re.len()]);
                to_im.copy_from_slice(&im[..to_im.len()]);
                return Ok(());
            }
            // Twice the transforms of the even and of the odd numbers are the sum and the
            // difference of the result and its mirror image.
            let rows = to_re
                .chunks_exact_mut(lanes)
                .zip(to_im.chunks_exact_mut(lanes));
            for (k, ((to_re, to_im), &[cos, sin])) in rows.zip(&turns).enumerate() {
                let row = |k: usize| k % size * lanes..(k % size + 1) * lanes;
                let (ahead, back) = (row(k), row(size - k));
                let ahead = re[ahead.clone()].iter().zip(&im[ahead]);
                let back = re[back.clone()].iter().zip(&im[back]);
                let numbers = ahead.zip(back);
                for ((to_re, to_im), ((&a, &b), (&c, &d))) in
                    to_re.iter_mut().zip(to_im).zip(numbers)
                {
                    // The odd part times -i, and then times the turn.
                    let (odd_re, odd_im) = (b + d, c - a);
                    *to_re = a + c + (odd_re * cos + odd_im * sin);
                    *to_im = b - d + (odd_im * cos - odd_re * sin);
                }
            }
            Ok(())
        },
        |re, im| Complex::new(re * scale, im * scale),
    )
}

/// The first `size` turns of `len`, and one more.
fn turns_of<T: Part>(len: usize, size: usize) -> Result<Vec<[T; 2]>, TensorError> {
    let (turns, mut found) = (Turns::new(len), reserve(size + 1)?);
    found.extend((0..=size).map(|k| turns.at(k).map(T::of)));
    Ok(found)
}

/// The inverse of `real_to_complex` for `len` real numbers.
fn complex_to_real<T: Part>(
    values: &[Complex<T>],
    (lines, len): (Lines, usize),
    scale: f64,
) -> Result<Vec<T>, TensorError>
where
    Complex<T>: Element,
{
    let packed = len.is_multiple_of(2);
    let size = if packed { len / 2 } else { len };
    let (plan, turns, scale) = (Plan::<T>::get(size)?, turns_of(len, size)?, T::of(scale));
    let half = len / 2 + 1;
    lines.run(
        len,
        |(first, lanes), [output, _]| {
            let mut spectrum = zeros::<T>(half * lanes)?;
            let [re, im] = &mut spectrum;
            if lines.inner == 1 && lanes == 1 {
                split(&values[first * half..][..half], re, im);
            } else {
                lines.gather(values, half, (first, lanes), |position, lane, numbers| {
                    let start = position * lanes + lane;
                    split(numbers, &mut re[start..], &mut im[start..]);
                });
            }
            // These numbers belong to real ones only without an imaginary part.
            im[..lanes].fill(T::ZERO);
            if packed {
                im[size * lanes..].fill(T::ZERO);
            }
            let (mut numbers, mut other) = (zeros::<T>(size * lanes)?, zeros::<T>(size * lanes)?);
            // With the parts exchanged, it is the inverse transform.
            let [to_im, to_re] = &mut numbers;
            let rows = to_re
                .chunks_exact_mut(lanes)
                .zip(to_im.chunks_exact_mut(lanes));
            for (k, ((to_re, to_im), &[cos, sin])) in rows.zip(&turns).enumerate() {
                let row = |k: usize| k * lanes..(k + 1) * lanes;
                if !packed {
                    let mirrored = k >= half;
                    let from = row(if mirrored { size - k } else { k });
                    to_re.copy_from_slice(&re[from.clone()]);
                    let sign = T::of(if mirrored { -1.0 } else { 1.0 });
                    to_im
                        .iter_mut()
                        .zip(&im[from])
                        .for_each(|(to, &x)| *to = x * sign);
                    continue;
                }
                let ahead = re[row(k)].iter().zip(&im[row(k)]);
                let back = re[row(size - k)].iter().zip(&im[row(size - k)]);
                let numbers = ahead.zip(back);
                for ((to_re, to_im), ((&a, &b), (&c, &d))) in
                    to_re.iter_mut().zip(to_im).zip(numbers)
                {
                    // The difference from the mirror image times i, and then the turn.
                    let (odd_re, odd_im) = (T::ZERO - (b + d), a - c);
                    *to_re = a + c + (odd_re * cos - odd_im * sin);
                    *to_im = b - d + (odd_re * sin + odd_im * cos);
                }
            }
            plan.run(slices(&mut numbers), slices(&mut other), lanes)?;
            let [im, re] = if plan.moves() { other } else { numbers };
            if !packed {
                output.copy_from_slice(&re);
                return Ok(());
            }
            let pairs = re.chunks_exact(lanes).zip(im.chunks_exact(lanes));
            for (output, (even, odd)) in output.chunks_exact_mut(2 * lanes).zip(pairs) {
                let (to_even, to_odd) = output.split_at_mut(lanes);
                to_even.iter_mut().zip(even).for_each(|(to, &x)| *to = x);
                to_odd.iter_mut().zip(odd).for_each(|(to, &x)| *to = x);
            }
            Ok(())
        },
        |value, _| value * scale,
    )
}

impl Tensor {
    /// The dimension and the lines along it, for a tensor with this dtype.
    fn lines(&self, dim: isize, len: usize) -> Result<(usize, Lines), TensorError> {
        self.validate()?;
        let dim = wrap_dim(dim, self.ndim())?;
        if len == 0 || self.shape[dim] == 0 {
            return Err(TensorError(format!(
                "Invalid number of data points ({}) specified",
                len.min(self.shape[dim])
            )));
        }
        Ok((dim, Lines::new(&self.shape, dim, len)))
    }

    /// The discrete Fourier transform along `dim`, or the inverse one, times `scale`. The
    /// numbers must be complex, with parts of 32 or 64 bits.
    pub fn fft(&self, dim: isize, inverse: bool, scale: f64) -> Result<Self, TensorError> {
        let len = self.shape.get(wrap_dim(dim, self.ndim())?).copied();
        let (dim, lines) = self.lines(dim, len.unwrap_or(0))?;
        let lines = (lines, self.shape[dim]);
        let values = self.dense()?;
        let shape = self.shape.clone();
        let result = if let Some(values) = values.cpu_values::<Complex<f32>>() {
            Self::from_vec(complex(values, lines, inverse, scale)?, shape)
        } else if let Some(values) = values.cpu_values::<Complex<f64>>() {
            Self::from_vec(complex(values, lines, inverse, scale)?, shape)
        } else {
            Err(unsupported(self.dtype()))
        }?;
        result.recorded(&[self], |_| {
            Ok(Rule::Fourier {
                dim,
                inverse,
                scale,
            })
        })
    }

    /// The first half of `fft` for float32 or float64 numbers, of which the other half would be
    /// the mirror image.
    pub fn rfft(&self, dim: isize, scale: f64) -> Result<Self, TensorError> {
        let len = self.shape.get(wrap_dim(dim, self.ndim())?).copied();
        let (dim, lines) = self.lines(dim, len.unwrap_or(0))?;
        let len = self.shape[dim];
        let values = self.dense()?;
        let mut shape = self.shape.clone();
        shape[dim] = len / 2 + 1;
        let result = if let Some(values) = values.cpu_values::<f32>() {
            Self::from_vec(real_to_complex(values, (lines, len), scale)?, shape)
        } else if let Some(values) = values.cpu_values::<f64>() {
            Self::from_vec(real_to_complex(values, (lines, len), scale)?, shape)
        } else {
            Err(unsupported(self.dtype()))
        }?;
        result.recorded(&[self], |_| Ok(Rule::RealFourier { dim, len, scale }))
    }

    /// The `len` real numbers whose `rfft` this is, apart from the scale.
    pub fn irfft(&self, dim: isize, len: usize, scale: f64) -> Result<Self, TensorError> {
        let (dim, lines) = self.lines(dim, len)?;
        if self.shape[dim] != len / 2 + 1 {
            return Err(TensorError(format!(
                "irfft for {len} numbers needs {} complex ones, but got {}",
                len / 2 + 1,
                self.shape[dim]
            )));
        }
        let values = self.dense()?;
        let mut shape = self.shape.clone();
        shape[dim] = len;
        let result = if let Some(values) = values.cpu_values::<Complex<f32>>() {
            Self::from_vec(complex_to_real(values, (lines, len), scale)?, shape)
        } else if let Some(values) = values.cpu_values::<Complex<f64>>() {
            Self::from_vec(complex_to_real(values, (lines, len), scale)?, shape)
        } else {
            Err(unsupported(self.dtype()))
        }?;
        result.recorded(&[self], |_| Ok(Rule::HalfFourier { dim, len, scale }))
    }

    /// The gradient of `rfft` for its input.
    pub(crate) fn rfft_gradient(
        &self,
        dim: usize,
        len: usize,
        scale: f64,
    ) -> Result<Self, TensorError> {
        let mut rest = self.shape.clone();
        rest[dim] = len - self.shape[dim];
        let full = Self::cat(
            &[self, &Self::zeros_dtype(rest, self.dtype())?],
            dim as isize,
        )?;
        full.fft(dim as isize, true, scale)?.real()
    }

    /// The gradient of `irfft` for its input, where all numbers but the first, and the last for an
    /// even `len`, count twice.
    pub(crate) fn irfft_gradient(
        &self,
        dim: usize,
        len: usize,
        scale: f64,
    ) -> Result<Self, TensorError> {
        let half = self.rfft(dim as isize, scale)?;
        let count = half.shape[dim];
        let weights = (0..count).map(|k| if k == 0 || 2 * k == len { 1.0 } else { 2.0 });
        let mut shape = vec![1; self.ndim()];
        shape[dim] = count;
        half.mul(&Self::from_vec(weights.collect::<Vec<f64>>(), shape)?.to(self.dtype())?)
    }
}

fn unsupported(dtype: DType) -> TensorError {
    TensorError(format!(
        "Unsupported dtype {}",
        crate::torch_type_name(dtype)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every kind of length: all radices, products of them, and primes for the convolution.
    const LENGTHS: [usize; 24] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15, 16, 17, 30, 32, 37, 60, 64, 77, 101, 169, 360,
    ];

    fn numbers(len: usize) -> Vec<Complex<f64>> {
        let part = |k: usize| ((k * k * 7 + 3 * k + 1) % 101) as f64 / 50.0 - 1.0;
        (0..len)
            .map(|k| Complex::new(part(k), part(k + 57)))
            .collect()
    }

    fn by_definition(x: &[Complex<f64>], inverse: bool) -> Vec<Complex<f64>> {
        let n = x.len();
        let term = |j: usize, k: usize| {
            let [cos, sin] = turn(j * k % n, n);
            let sin = if inverse { sin } else { -sin };
            Complex::new(x[j].re * cos - x[j].im * sin, x[j].re * sin + x[j].im * cos)
        };
        let sum = |k| (0..n).fold([0.0; 2], |[a, b], j| [a + term(j, k).re, b + term(j, k).im]);
        (0..n).map(sum).map(|[a, b]| Complex::new(a, b)).collect()
    }

    fn values<T: Element>(tensor: &Tensor) -> Vec<T> {
        tensor.dense().unwrap().cpu_values::<T>().unwrap().to_vec()
    }

    #[test]
    fn transforms_are_the_sums_of_their_definition() {
        for n in LENGTHS {
            for (outer, inner) in [(1, 1), (3, 1), (1, 5), (2, 19), (18, 1)] {
                let x = numbers(outer * n * inner);
                let tensor = Tensor::from_vec(x.clone(), vec![outer, n, inner]).unwrap();
                for inverse in [false, true] {
                    let y: Vec<Complex<f64>> = values(&tensor.fft(1, inverse, 1.0).unwrap());
                    for (o, i) in (0..outer).flat_map(|o| (0..inner).map(move |i| (o, i))) {
                        let places = (0..n).map(|j| (o * n + j) * inner + i);
                        let line: Vec<_> = places.clone().map(|at| x[at]).collect();
                        for (at, exact) in places.zip(by_definition(&line, inverse)) {
                            let error = (y[at].re - exact.re).hypot(y[at].im - exact.im);
                            assert!(error < 1e-12 * n as f64, "{n} {outer} {inner} {inverse}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn real_transforms_are_the_complex_ones() {
        for n in LENGTHS {
            let x: Vec<f64> = numbers(3 * n).iter().map(|x| x.re).collect();
            let tensor = Tensor::from_vec(x.clone(), vec![3, n]).unwrap();
            let half = tensor.rfft(1, 1.0).unwrap();
            let whole = tensor
                .to(DType::Complex128)
                .unwrap()
                .fft(1, false, 1.0)
                .unwrap();
            let (y, z): (Vec<Complex<f64>>, Vec<Complex<f64>>) = (values(&half), values(&whole));
            for (at, y) in y.iter().enumerate() {
                let z = z[at / (n / 2 + 1) * n + at % (n / 2 + 1)];
                assert!((y.re - z.re).hypot(y.im - z.im) < 1e-12 * n as f64, "{n}");
            }
            let back: Vec<f64> = values(&half.irfft(1, n, 1.0 / n as f64).unwrap());
            assert!(
                back.iter()
                    .zip(&x)
                    .all(|(a, b)| (a - b).abs() < 1e-13 * n as f64),
                "{n}"
            );
        }
    }

    #[test]
    fn impossible_transforms_are_errors() {
        let complex = Tensor::zeros_dtype(vec![2, 0], DType::Complex64).unwrap();
        assert!(complex.fft(1, false, 1.0).is_err());
        assert!(complex.fft(2, false, 1.0).is_err());
        let complex = Tensor::zeros_dtype(vec![4], DType::Complex64).unwrap();
        assert!(complex.rfft(0, 1.0).is_err());
        assert!(complex.irfft(0, 4, 1.0).is_err());
        assert!(complex.irfft(0, 6, 1.0).is_ok());
        assert!(complex.real().unwrap().fft(0, false, 1.0).is_err());
        let half = Tensor::zeros_dtype(vec![4], DType::Complex32).unwrap();
        assert!(half.fft(0, false, 1.0).is_err());
    }
}
