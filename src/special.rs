//! Special functions, and the pieces that Python combines into more operations. They have no
//! derivative of their own: Python adds it from their formulas.

use crate::backend::{
    Arith, BroadcastLayout, CHEAP, COSTLY, Element, Storage, broadcast_map, convert, erf,
    for_dtype, zip_map,
};
use crate::half::{Bf16, F16, next_up};
use crate::threads::{Slots, collect_rows, no_output};
use crate::{DType, Device, Tensor, TensorError, autograd, layout, torch_type_name, wrap_dim};
use std::cmp::Ordering;
use std::f64::consts::{LN_2, PI};

// The C math library, which `std` links too; its own versions are not stable yet.
unsafe extern "C" {
    /// Takes and returns plain numbers, so nothing can go wrong.
    safe fn erfc(x: f64) -> f64;
    /// Only writes the sign of the gamma function to `sign`. Unlike this one, `lgamma` writes to a
    /// variable that all threads share.
    #[cfg(unix)]
    safe fn lgamma_r(x: f64, sign: &mut std::ffi::c_int) -> f64;
    /// Takes and returns plain numbers. On Windows, it has no shared variable.
    #[cfg(not(unix))]
    safe fn lgamma(x: f64) -> f64;
}

#[cfg(unix)]
fn ln_gamma(x: f64) -> f64 {
    lgamma_r(x, &mut 0)
}

#[cfg(not(unix))]
fn ln_gamma(x: f64) -> f64 {
    lgamma(x)
}

/// A function of one number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Special {
    Asin,
    Acos,
    Asinh,
    Acosh,
    Atanh,
    Sinh,
    Cosh,
    /// `1 - erf(x)`, also exact where that is tiny.
    Erfc,
    /// The number whose `erf` is `x`.
    Erfinv,
    /// The logarithm of the absolute value of the gamma function.
    Lgamma,
    /// The derivative of `Lgamma`.
    Digamma,
    /// The derivative of `Digamma`.
    Trigamma,
    /// `sin(pi x) / (pi x)`, and 1 at 0.
    Sinc,
    /// The modified Bessel functions of the first kind, of order 0 and 1.
    I0,
    I1,
}

impl Special {
    fn function(self) -> fn(f64) -> f64 {
        match self {
            Self::Asin => f64::asin,
            Self::Acos => f64::acos,
            Self::Asinh => asinh,
            Self::Acosh => f64::acosh,
            Self::Atanh => f64::atanh,
            Self::Sinh => f64::sinh,
            Self::Cosh => f64::cosh,
            Self::Erfc => |x| erfc(x),
            Self::Erfinv => erfinv,
            Self::Lgamma => ln_gamma,
            Self::Digamma => digamma,
            Self::Trigamma => trigamma,
            Self::Sinc => |x| {
                let x = PI * x;
                if x == 0.0 { 1.0 } else { x.sin() / x }
            },
            Self::I0 => |x| bessel(x.abs(), 0.0),
            Self::I1 => |x| bessel(x.abs(), 1.0).copysign(x),
        }
    }
}

/// `f64::asinh`, but also exact for small and huge numbers.
fn asinh(x: f64) -> f64 {
    let size = x.abs();
    let result = if size > 1e150 {
        size.ln() + LN_2
    } else {
        (size + size * size / (1.0 + size.hypot(1.0))).ln_1p()
    };
    result.copysign(x)
}

/// A rational approximation, made exact by two steps of Newton's method, as in PyTorch.
fn erfinv(y: f64) -> f64 {
    const NEAR: [f64; 4] = [-0.140543331, 0.914624893, -1.645349621, 0.886226899];
    const NEAR_BELOW: [f64; 5] = [0.012229801, -0.329097515, 1.442710462, -2.118377725, 1.0];
    const FAR: [f64; 4] = [1.641345311, 3.429567803, -1.624906493, -1.970840454];
    const FAR_BELOW: [f64; 3] = [1.637067800, 3.543889200, 1.0];
    let size = y.abs();
    if size >= 1.0 || y.is_nan() {
        return if size == 1.0 {
            f64::INFINITY.copysign(y)
        } else {
            f64::NAN
        };
    }
    let mut x = if size <= 0.7 {
        y * polynomial(y * y, &NEAR) / polynomial(y * y, &NEAR_BELOW)
    } else {
        let z = (-((1.0 - size) / 2.0).ln()).sqrt();
        (polynomial(z, &FAR) / polynomial(z, &FAR_BELOW)).copysign(y)
    };
    for _ in 0..2 {
        x -= (erf(x) - y) / (std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp());
    }
    x
}

/// The factor of the highest power comes first.
fn polynomial(x: f64, factors: &[f64]) -> f64 {
    factors.iter().fold(0.0, |sum, factor| sum * x + factor)
}

fn digamma(mut x: f64) -> f64 {
    const SERIES: [f64; 7] = [
        1.0 / 12.0,
        -691.0 / 32760.0,
        1.0 / 132.0,
        -1.0 / 240.0,
        1.0 / 252.0,
        -1.0 / 120.0,
        1.0 / 12.0,
    ];
    if x == 0.0 {
        return f64::INFINITY.copysign(-x);
    }
    let mut result = 0.0;
    if x < 0.0 {
        if x == x.trunc() {
            return f64::NAN;
        }
        result = -PI / (PI * x.fract()).tan();
        x = 1.0 - x;
    }
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let square = 1.0 / (x * x);
    result + x.ln() - 0.5 / x - square * polynomial(square, &SERIES)
}

fn trigamma(mut x: f64) -> f64 {
    let (mut sign, mut result) = (1.0, 0.0);
    if x < 0.5 {
        sign = -1.0;
        result = -(PI / (PI * x).sin()).powi(2);
        x = 1.0 - x;
    }
    // Far enough for an exact series, further than in PyTorch.
    while x < 16.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    const SERIES: [f64; 7] = [
        7.0 / 6.0,
        -691.0 / 2730.0,
        5.0 / 66.0,
        -1.0 / 30.0,
        1.0 / 42.0,
        -1.0 / 30.0,
        1.0 / 6.0,
    ];
    let square = 1.0 / (x * x);
    sign * (result + (1.0 + 0.5 / x + square * polynomial(square, &SERIES)) / x)
}

/// The modified Bessel function of the first kind for `x >= 0` and the order 0 or 1.
fn bessel(x: f64, order: f64) -> f64 {
    if x < 30.0 {
        // All terms are positive, so nothing cancels.
        let square = x * x / 4.0;
        let (mut term, mut sum, mut n) = (1.0, 1.0, 1.0);
        while term > sum * f64::EPSILON / 4.0 {
            term *= square / (n * (n + order));
            sum += term;
            n += 1.0;
        }
        return if order == 0.0 { sum } else { sum * x / 2.0 };
    }
    let (mut term, mut sum) = (1.0, 1.0);
    for n in 1..30 {
        let odd = f64::from(2 * n - 1);
        term *= (odd * odd - 4.0 * order) / (f64::from(n) * 8.0 * x);
        sum += term;
    }
    // In two steps, because `exp(x)` overflows before the result does.
    let half = (x / 2.0).exp();
    half / (2.0 * PI * x).sqrt() * sum * half
}

/// A function of two numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecialPair {
    /// The angle of the point `(right, left)`.
    Atan2,
    Hypot,
    /// The size of the left number with the sign of the right one.
    Copysign,
    /// The next number that the dtype can store, in the direction of the right one.
    Nextafter,
    /// `ln(exp(left) + exp(right))`, also for huge numbers.
    Logaddexp,
    /// The same for powers of 2.
    Logaddexp2,
    /// `left * ln(right)`, and 0 where `left` is 0.
    Xlogy,
    /// The sum of `(right + n) ** -left` over all n from 0 on.
    Zeta,
    Igamma,
    Igammac,
    /// The greatest common divisor.
    Gcd,
    /// The least common multiple.
    Lcm,
    ShiftLeft,
    ShiftRight,
}

fn logaddexp(x: f64, y: f64) -> f64 {
    if x == y && x.is_infinite() {
        return x;
    }
    let larger = if x >= y { x } else { y };
    larger + (-(x - y).abs()).exp().ln_1p()
}

/// Above this, the sums of `incomplete_gamma` take too many steps.
const LARGE_GAMMA: f64 = 1e6;

/// The share of the gamma function of `a` that lies below `x`, or above it with `upper`.
fn incomplete_gamma(a: f64, x: f64, upper: bool) -> f64 {
    // The larger part of 1 is not known more exactly than the smaller one.
    let part = |value: f64, is_upper: bool| match upper == is_upper {
        true => value,
        false => 1.0 - value,
    };
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if a == 0.0 && x == 0.0 || a.is_infinite() && x.is_infinite() {
        return f64::NAN;
    }
    if a == 0.0 || x.is_infinite() {
        return part(1.0, false);
    }
    if x == 0.0 || a.is_infinite() {
        return part(0.0, false);
    }
    if a > LARGE_GAMMA {
        // shortcut: only the first term of Temme's formula, with an error of about 1e-9.
        let ratio = (x - a) / a;
        let size = (2.0 * (ratio - ratio.ln_1p())).max(0.0).sqrt();
        let eta = size.copysign(ratio);
        let rest = match ratio.abs() < 1e-4 {
            true => -1.0 / 3.0 + ratio / 12.0,
            false => 1.0 / ratio - 1.0 / eta,
        };
        let first = (-0.5 * a * eta * eta).exp() / (2.0 * PI * a).sqrt() * rest;
        // From the side where the share is small, because 1 minus it would lose digits.
        return match ratio > 0.0 {
            true => part(0.5 * erfc(eta * (a / 2.0).sqrt()) + first, true),
            false => part(0.5 * erfc(-eta * (a / 2.0).sqrt()) - first, false),
        };
    }
    let height = a * x.ln() - x;
    let small = match x <= 0.5 {
        true => a <= -0.4 / x.ln(),
        false => x <= 1.1 && a <= 1.1 * x,
    };
    if small {
        let (mut factor, mut sum, mut n) = (1.0, 0.0, 1.0);
        loop {
            factor *= -x / n;
            let term = factor / (a + n);
            sum += term;
            if term.abs() <= f64::EPSILON / 2.0 * f64::abs(sum) {
                break;
            }
            n += 1.0;
        }
        let power = a * x.ln();
        let first = -(power - ln_gamma(1.0 + a)).exp_m1();
        return part(first - (power - ln_gamma(a)).exp() * sum, true);
    }
    if x <= a + 1.0 {
        let (mut term, mut sum, mut n) = (1.0, 1.0, a);
        while term > f64::EPSILON / 2.0 * sum {
            n += 1.0;
            term *= x / n;
            sum += term;
        }
        return part((height - ln_gamma(a + 1.0)).exp() * sum, false);
    }
    // Lentz's method for the continued fraction.
    let mut b = x + 1.0 - a;
    let mut c = f64::MAX;
    let mut d = 1.0 / b;
    let mut fraction = d;
    for n in 1..10_000 {
        let n = f64::from(n);
        let factor = n * (a - n);
        b += 2.0;
        d = 1.0 / (factor * d + b);
        c = b + factor / c;
        fraction *= c * d;
        if (c * d - 1.0).abs() < f64::EPSILON {
            break;
        }
    }
    part((height - ln_gamma(a)).exp() * fraction, true)
}

/// The sum of 1 / (k + q)^x over all k from 0, except where that is 1 / 0.
fn zeta(x: f64, q: f64) -> f64 {
    const SERIES: [f64; 12] = [
        12.0,
        -720.0,
        30240.0,
        -1209600.0,
        47900160.0,
        -1.8924375803183792e9,
        7.47242496e10,
        -2.950130727918164e12,
        1.1646782814350067e14,
        -4.597978722407473e15,
        1.8152105401943546e17,
        -7.166165256175667e18,
    ];
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x < 1.0 || x.is_nan() || q.is_nan() {
        return f64::NAN;
    }
    if q <= 0.0 {
        if q == q.floor() {
            return f64::INFINITY;
        }
        if x != x.floor() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return f64::INFINITY;
        }
        if q > -1000.0 {
            // Exact also next to a whole number, where one term is much larger than all others.
            let (mut sum, mut a) = (0.0, q);
            while a < 0.0 {
                sum += a.powf(-x);
                a += 1.0;
            }
            return sum + zeta(x, a);
        }
        // The terms with negative numbers are the difference of two sums of positive ones.
        let above = q - q.floor();
        let sign = if x % 2.0 == 0.0 { 1.0 } else { -1.0 };
        return zeta(x, above) + sign * (zeta(x, 1.0 - above) - zeta(x, 1.0 - q));
    }
    let (mut sum, mut a) = (q.powf(-x), q);
    let (mut term, mut count) = (0.0, 0);
    while count < 9 || a <= 9.0 {
        count += 1;
        a += 1.0;
        term = a.powf(-x);
        sum += term;
        if term < f64::EPSILON / 2.0 * sum {
            return sum;
        }
    }
    sum += term * a / (x - 1.0) - 0.5 * term;
    let (mut factor, mut k) = (1.0, 0.0);
    for divisor in SERIES {
        factor *= x + k;
        term /= a;
        let next = factor * term / divisor;
        sum += next;
        if next.abs() < f64::EPSILON / 2.0 * sum.abs() {
            break;
        }
        factor *= x + k + 1.0;
        term /= a;
        k += 2.0;
    }
    sum
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        (a, b) = (b, a.wrapping_rem(b));
    }
    a.wrapping_abs()
}

fn lcm(a: i64, b: i64) -> i64 {
    match gcd(a, b) {
        0 => 0,
        divisor => a.wrapping_div(divisor).wrapping_mul(b).wrapping_abs(),
    }
}

/// How `accumulate` joins a value with the one that is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accumulation {
    Sum,
    Prod,
    Amax,
    Amin,
}

fn new(values: Vec<impl Element>) -> Storage {
    Storage::from_host(values, Device::Cpu)
}

fn values_of<T: Element>(storage: &Storage) -> Result<&[T], TensorError> {
    storage
        .cpu_values()
        .ok_or_else(|| TensorError("internal error: the dtypes do not match".into()))
}

/// For each row of `values`, the number of elements of the same row of `sorted` that are below the
/// value, or with `right` not above it.
fn search<T: Element + PartialOrd>(
    sorted: &[T],
    values: &[T],
    (length, width): (usize, usize),
    right: bool,
) -> Result<Vec<i64>, TensorError> {
    let rows = |first: usize, output: &mut Slots<'_, i64>, _: &mut [()]| {
        let start = first * width;
        let count = output.len();
        output.extend((start..start + count).map(|place| {
            let (value, row) = (values[place], place / width * length % sorted.len().max(1));
            let row = &sorted[row..row + length];
            // A comparison with NaN is false, so NaN belongs to the end.
            let after = |x: &T| if right { *x > value } else { *x >= value };
            row.partition_point(|x| !after(x)) as i64
        }));
    };
    collect_rows((values.len(), width), no_output(), COSTLY, rows)
}

impl Tensor {
    fn like(&self, storage: Storage) -> Result<Self, TensorError> {
        Ok(Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        })
    }

    /// `function` of each element; integers count as the default dtype. Without a derivative.
    pub fn special(&self, function: Special) -> Result<Self, TensorError> {
        self.validate()?;
        autograd::reject("a special function", &[self])?;
        let function = function.function();
        let dtype = match self.dtype() {
            dtype if dtype.is_float() => dtype,
            _ => crate::default_dtype(),
        };
        let result = match dtype.wide() {
            DType::Float64 => {
                let input = self.storage_as(dtype)?;
                new(convert(values_of::<f64>(&input)?, COSTLY, function)?)
            }
            _ => {
                let input = self.storage_as(DType::Float32)?;
                let single = |x: f32| function(f64::from(x)) as f32;
                new(convert(values_of(&input)?, COSTLY, single)?)
            }
        };
        self.like(match dtype.wide() == dtype {
            true => result,
            false => result.cast(dtype)?,
        })
    }

    /// `function` of each pair of elements, with broadcasting. Without a derivative.
    pub fn special_with(&self, other: &Self, function: SpecialPair) -> Result<Self, TensorError> {
        use SpecialPair::*;
        self.validate()?;
        other.validate()?;
        autograd::reject("a special function", &[self, other])?;
        let mut dtype = crate::result_type(self, other)?;
        let whole = matches!(function, Gcd | Lcm | ShiftLeft | ShiftRight);
        let only_floats = matches!(
            function,
            Hypot | Nextafter | Logaddexp | Logaddexp2 | Igamma | Igammac
        );
        let is_float = dtype.is_float();
        let is_whole = crate::category(dtype) == 1 && !dtype.is_barebones();
        if whole && !is_whole || only_floats && !is_float {
            let name = format!("{function:?}").to_lowercase();
            return Err(TensorError(format!(
                "\"{name}_cpu\" not implemented for '{}'",
                torch_type_name(dtype)
            )));
        }
        if !whole && !is_float {
            dtype = crate::default_dtype();
        }
        fn run<T: Element>(
            left: &Storage,
            right: &Storage,
            layout: Option<&BroadcastLayout<'_>>,
            function: impl Fn(T, T) -> T + Copy + Sync,
        ) -> Result<Storage, TensorError> {
            let (left, right) = (values_of(left)?, values_of(right)?);
            Ok(new(match layout {
                None => zip_map(left, right, COSTLY, function)?,
                Some(layout) => broadcast_map(left, right, layout, function)?,
            }))
        }
        let bits = 8 * dtype.size() as i64;
        self.elementwise(other, dtype, |left, right, layout| {
            let layout = layout.as_ref();
            let floats = |function: fn(f64, f64) -> f64| match dtype.wide() {
                DType::Float64 => run(left, right, layout, function),
                _ => run(left, right, layout, |x: f32, y: f32| {
                    function(x.into(), y.into()) as f32
                }),
            };
            match function {
                Atan2 => floats(f64::atan2),
                Hypot => floats(f64::hypot),
                Copysign => floats(f64::copysign),
                Logaddexp => floats(logaddexp),
                Logaddexp2 => floats(|x, y| logaddexp(x * LN_2, y * LN_2) / LN_2),
                Xlogy => floats(|x, y| match x == 0.0 && !y.is_nan() {
                    true => 0.0,
                    false => x * y.ln(),
                }),
                Zeta => floats(zeta),
                Igamma => floats(|a, x| incomplete_gamma(a, x, false)),
                Igammac => floats(|a, x| incomplete_gamma(a, x, true)),
                Nextafter => {
                    // The steps depend on the dtype.
                    macro_rules! next {
                        ($type:ty) => {
                            run(left, right, layout, |x: $type, y: $type| {
                                if x.is_nan() || y.is_nan() {
                                    x + y
                                } else if x == y {
                                    y
                                } else if x < y {
                                    x.next_up()
                                } else {
                                    x.next_down()
                                }
                            })
                        };
                    }
                    // The numbers are halves in f32, so the steps are those of their bits.
                    macro_rules! next_half {
                        ($type:ty) => {
                            run(left, right, layout, |x: f32, y: f32| {
                                let bits = <$type>::from_f32(x).to_bits();
                                let next = match x.partial_cmp(&y) {
                                    None => return x + y,
                                    Some(Ordering::Equal) => return y,
                                    Some(Ordering::Less) => next_up(bits),
                                    Some(Ordering::Greater) => next_up(bits ^ 0x8000) ^ 0x8000,
                                };
                                <$type>::from_bits(next).to_f32()
                            })
                        };
                    }
                    match dtype {
                        DType::Float64 => next!(f64),
                        DType::Float16 => next_half!(F16),
                        DType::BFloat16 => next_half!(Bf16),
                        _ => next!(f32),
                    }
                }
                Gcd => run(left, right, layout, gcd),
                Lcm => run(left, right, layout, lcm),
                ShiftLeft => run(left, right, layout, |x: i64, by: i64| match by {
                    _ if (0..bits).contains(&by) => x << by,
                    _ => 0,
                }),
                ShiftRight => run(left, right, layout, |x: i64, by: i64| match by {
                    _ if (0..bits).contains(&by) => x >> by,
                    _ => x >> 63,
                }),
            }
        })
    }

    /// Joins each of `values` with the element at its position, which may repeat, in a new tensor.
    /// `positions` is int64 and counts the elements as if the tensor had one dimension. Only a sum
    /// has a derivative.
    pub fn accumulate(
        &self,
        positions: &Self,
        values: &Self,
        join: Accumulation,
    ) -> Result<Self, TensorError> {
        for tensor in [self, positions, values] {
            tensor.validate()?;
        }
        if values.dtype() != self.dtype() || positions.dtype() != DType::Int64 {
            return Err(TensorError(
                "the source and the result must share a dtype, and the index must be int64".into(),
            ));
        }
        if positions.shape != values.shape {
            return Err(TensorError(format!(
                "the index has shape {:?}, but the source has {:?}",
                positions.shape, values.shape
            )));
        }
        if join != Accumulation::Sum {
            autograd::reject("this kind of accumulation", &[self, values])?;
        }
        let dtype = self.dtype();
        if dtype.wide() != dtype {
            let wide = self.to(dtype.wide())?;
            let result = wide.accumulate(positions, &values.to(dtype.wide())?, join)?;
            return result.to(dtype);
        }
        let size = self.numel();
        let offsets = positions.dense()?;
        let offsets = values_of::<i64>(&offsets)?;
        // Negative ones are too large as well.
        if let Some(wrong) = offsets.iter().find(|&&offset| offset as u64 >= size as u64) {
            return Err(TensorError(format!(
                "index {wrong} is out of bounds for {size} elements"
            )));
        }
        let (output, source) = (self.dense()?, values.dense()?);
        fn run<T: Arith>(
            output: &[T],
            offsets: &[i64],
            source: &[T],
            join: Accumulation,
        ) -> Result<Storage, TensorError> {
            let mut output = convert(output, CHEAP, |x| x)?;
            let join = match join {
                Accumulation::Sum => T::add,
                Accumulation::Prod => T::mul,
                Accumulation::Amax => T::maximum,
                Accumulation::Amin => T::minimum,
            };
            for (&offset, &value) in offsets.iter().zip(source) {
                let place = &mut output[offset as usize];
                *place = join(*place, value);
            }
            Ok(new(output))
        }
        macro_rules! result {
            ($type:ty) => {
                run::<$type>(values_of(&output)?, offsets, values_of(&source)?, join)?
            };
        }
        let result = match dtype {
            DType::Bool => result!(bool),
            DType::Float32 => result!(f32),
            DType::Float64 => result!(f64),
            _ => result!(i64),
        };
        self.like(result)?.recorded(&[self, values], |_| {
            let offsets = offsets.iter().map(|&offset| offset as usize).collect();
            Ok(autograd::Rule::accumulate(offsets))
        })
    }

    /// Where each of `values` belongs in the sorted last dimension of this tensor: before equal
    /// elements, or with `right` after them. The other dimensions must be equal, or missing here.
    pub fn searchsorted(&self, values: &Self, right: bool) -> Result<Self, TensorError> {
        self.validate()?;
        values.validate()?;
        let split = |tensor: &Self| match tensor.shape.split_last() {
            Some((&last, others)) => (last, others.to_vec()),
            None => (1, Vec::new()),
        };
        let ((length, others), (width, rows)) = (split(self), split(values));
        if self.ndim() == 0 || !others.is_empty() && others != rows {
            return Err(TensorError(format!(
                "searchsorted(): the sorted sequence needs one dimension, or the same first \
                 dimensions as the values, but the shapes are {:?} and {:?}",
                self.shape, values.shape
            )));
        }
        if self.dtype() != values.dtype() {
            return Err(TensorError(
                "searchsorted(): the sorted sequence and the values must share a dtype".into(),
            ));
        }
        if values.numel() == 0 {
            return Self::zeros_dtype(values.shape.clone(), DType::Int64);
        }
        let (sorted, wanted) = (self.dense()?, values.dense()?);
        let places = for_dtype!(self.dtype(), T => {
            search::<T>(values_of(&sorted)?, values_of(&wanted)?, (length, width), right)?
        });
        Self::from_vec(places, values.shape.clone())
    }

    /// For each element, the position of the largest or smallest one up to there along `dim`. The
    /// last of equal ones counts, and NaN counts as the most extreme.
    pub fn cumulative_extremum(&self, dim: isize, largest: bool) -> Result<Self, TensorError> {
        self.validate()?;
        wrap_dim(dim, self.ndim().max(1))?;
        if self.numel() == 0 || self.ndim() == 0 {
            return Self::zeros_dtype(self.shape.clone(), DType::Int64);
        }
        fn run<T: Element + PartialOrd>(
            values: &[T],
            len: usize,
            largest: bool,
        ) -> Result<Vec<i64>, TensorError> {
            let is_nan = |x: &T| x.partial_cmp(x).is_none();
            collect_rows(
                (values.len(), len),
                no_output(),
                COSTLY,
                |first, output, _| {
                    for row in values[first * len..].chunks_exact(len) {
                        if output.len() == 0 {
                            break;
                        }
                        let (mut best, mut place) = (row[0], 0);
                        output.extend(row.iter().enumerate().map(|(index, &x)| {
                            let wins = if largest { x >= best } else { x <= best };
                            if is_nan(&x) || wins && !is_nan(&best) {
                                (best, place) = (x, index as i64);
                            }
                            place
                        }));
                    }
                },
            )
        }
        let rows = self.detach().transpose(dim, -1)?;
        let (values, len) = (rows.dense()?, rows.shape[self.ndim() - 1]);
        let places = for_dtype!(self.dtype(), T => run::<T>(values_of(&values)?, len, largest)?);
        Self::from_vec(places, rows.shape.clone())?
            .transpose(dim, -1)?
            .contiguous()
    }

    /// A view whose dimensions are combinations of those here, such as a diagonal: one step in the
    /// new dimension `i` takes `steps[i][d]` steps in each dimension `d`. It begins at the element
    /// at `start`.
    pub fn combined_view(
        &self,
        start: &[usize],
        shape: &[usize],
        steps: &[Vec<usize>],
    ) -> Result<Self, TensorError> {
        self.validate()?;
        let fits = steps.iter().all(|step| step.len() == self.ndim());
        if start.len() != self.ndim() || steps.len() != shape.len() || !fits {
            return Err(TensorError("the steps do not fit the dimensions".into()));
        }
        let place = |strides: &[usize]| -> Option<(usize, Vec<usize>)> {
            let total = |counts: &[usize]| {
                let mut pairs = counts.iter().zip(strides);
                pairs.try_fold(0_usize, |sum, (&count, &stride)| {
                    sum.checked_add(count.checked_mul(stride)?)
                })
            };
            let strides = steps
                .iter()
                .map(|step| total(step))
                .collect::<Option<_>>()?;
            Some((total(start)?, strides))
        };
        let far = || TensorError("the view is outside of the tensor".into());
        let (offset, strides) = place(&self.strides).ok_or_else(far)?;
        let offset = self.offset.checked_add(offset).ok_or_else(far)?;
        let view = self.view_of(offset, shape.to_vec(), strides);
        view.validate()?;
        // Unlike an expanded tensor, this one can be written to.
        if view.numel() > 1 && view.strides.iter().all(|&stride| stride == 0) {
            return Err(TensorError("the elements of the view overlap".into()));
        }
        view.recorded(&[self], |_| {
            let (offset, strides) = place(&layout(&self.shape)?.1).ok_or_else(far)?;
            Ok(autograd::Rule::Slice(offset, strides))
        })
    }

    /// The position of the largest element of each window, counted over the last dimensions, of
    /// which there are as many as `windows`. For each of these, `windows` has the first position,
    /// the step and the number of elements of every window. NaN counts as the largest.
    pub fn largest_positions(
        &self,
        windows: &[Vec<(usize, usize, usize)>],
    ) -> Result<Self, TensorError> {
        self.validate()?;
        let error = || TensorError("the windows do not fit the tensor".into());
        let outer = self.ndim().checked_sub(windows.len()).ok_or_else(error)?;
        let (sizes, outer_sizes) = (&self.shape[outer..], &self.shape[..outer]);
        let fits = |(windows, &size): (&Vec<(usize, usize, usize)>, &usize)| {
            windows.iter().all(|&(first, step, count)| {
                let last = step.checked_mul(count.wrapping_sub(1));
                let moves = count == 1 || count > 1 && step > 0;
                moves
                    && last
                        .and_then(|last| last.checked_add(first))
                        .is_some_and(|last| last < size)
            })
        };
        if !(1..=3).contains(&windows.len()) || !windows.iter().zip(sizes).all(fits) {
            return Err(error());
        }
        let shape = [
            outer_sizes,
            &windows.iter().map(Vec::len).collect::<Vec<_>>(),
        ]
        .concat();
        let (count, _) = layout(&shape)?;
        // One or two dimensions are images with a depth or a height of 1.
        let one = vec![(0, 1, 1)];
        let mut all = [&one, &one, &one];
        let mut full = [1; 3];
        let missing = 3 - windows.len();
        for (place, windows) in windows.iter().enumerate() {
            all[missing + place] = windows;
            full[missing + place] = sizes[place];
        }
        let [depths, rows, columns] = all;
        let [_, height, width] = full;
        fn run<T: Element + PartialOrd>(
            image: &[T],
            [depth, row, column]: [(usize, usize, usize); 3],
            (height, width): (usize, usize),
        ) -> i64 {
            let positions = |(first, step, count): (usize, usize, usize)| {
                (0..count).map(move |index| first + index * step)
            };
            let mut best = (depth.0 * height + row.0) * width + column.0;
            for z in positions(depth) {
                for y in positions(row) {
                    for x in positions(column) {
                        let place = (z * height + y) * width + x;
                        let value = image[place];
                        if value > image[best] || value.partial_cmp(&value).is_none() {
                            best = place;
                        }
                    }
                }
            }
            best as i64
        }
        let input = self.dense()?;
        let size: usize = sizes.iter().product();
        let cells = depths.len() * rows.len() * columns.len();
        let work = |windows: &[(usize, usize, usize)]| windows.iter().map(|w| w.2).max();
        let work = [depths, rows, columns].map(|windows| work(windows).unwrap_or(1));
        let grain = (COSTLY / work.iter().product::<usize>().max(1)).max(1);
        let places = for_dtype!(self.dtype(), T => {
            let input = values_of::<T>(&input)?;
            crate::threads::collect(count, grain, |range| {
                range.map(|cell| {
                    let (image, cell) = (cell / cells, cell % cells);
                    let (cell, column) = (cell / columns.len(), columns[cell % columns.len()]);
                    let window = [depths[cell / rows.len()], rows[cell % rows.len()], column];
                    run::<T>(&input[image * size..][..size], window, (height, width))
                })
            })?
        });
        Self::from_vec(places, shape)
    }

    /// These values, with the gradient that `other` would pass on.
    pub fn with_gradient_of(&self, other: &Self) -> Result<Self, TensorError> {
        if (self.dtype(), &self.shape) != (other.dtype(), &other.shape) {
            return Err(TensorError(
                "the values and the source of their gradient must share a shape and a dtype".into(),
            ));
        }
        self.detach()
            .recorded(&[other], |_| Ok(autograd::Rule::Copy))
    }

    /// These values, computed from `inputs`. `backward` turns their gradient into those of `inputs`.
    #[cfg(feature = "python")]
    pub(crate) fn with_backward(
        &self,
        inputs: &[&Self],
        backward: autograd::Function,
    ) -> Result<Self, TensorError> {
        self.detach().recorded(inputs, |_| {
            Ok(autograd::Rule::Function(Some(backward).into()))
        })
    }

    /// These values, computed from `input` by the function `name`, for which `backward` fails.
    pub fn without_derivative(&self, input: &Self, name: &str) -> Result<Self, TensorError> {
        self.detach()
            .recorded(&[input], |_| Ok(autograd::Rule::Missing(name.into())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(result: f64, expected: f64) {
        let error = (result - expected).abs() / expected.abs().max(1e-300);
        assert!(error < 1e-13, "{result} instead of {expected}");
    }

    #[test]
    fn functions_equal_known_values() {
        close(digamma(1.0), -0.577_215_664_901_532_9);
        close(digamma(-0.5), 0.036_489_973_978_576_52);
        close(trigamma(1.0), PI * PI / 6.0);
        close(trigamma(0.25), 17.197_329_154_507_11);
        close(zeta(2.0, 1.0), PI * PI / 6.0);
        // 1 / 2.5^2 + 1 / 1.5^2 + 1 / 0.5^2 + pi^2 / 2
        close(zeta(2.0, -2.5), 0.16 + 4.0 / 9.0 + 4.0 + PI * PI / 2.0);
        close(bessel(1.0, 0.0), 1.266_065_877_752_008_4);
        close(bessel(1.0, 1.0), 0.565_159_103_992_485);
        for order in [0.0, 1.0] {
            // Both formulas meet here.
            let below = bessel(30.0 - 1e-12, order);
            assert!((bessel(30.0, order) / below - 1.0).abs() < 1e-11);
        }
        for x in [-0.999, -0.3, 0.0, 1e-9, 0.7, 0.999_999] {
            assert!((erf(erfinv(x)) - x).abs() < 1e-15);
        }
        close(asinh(1e-20), 1e-20);
        close(asinh(-1e300), -(1e300_f64.ln() + LN_2));
        close(logaddexp(1000.0, 1000.0), 1000.0 + LN_2);
        close(ln_gamma(0.5), PI.sqrt().ln());
        for x in [0.01, 0.4, 1.0, 1.7, 30.0] {
            // The functions for a = 1 and a = 1/2 are simpler ones.
            close(incomplete_gamma(1.0, x, false), -(-x).exp_m1());
            close(incomplete_gamma(1.0, x, true), (-x).exp());
            close(incomplete_gamma(0.5, x, true), erfc(x.sqrt()));
        }
        // Both formulas meet here.
        for x in [0.997e6, 1e6, 1.002e6] {
            let below = incomplete_gamma(LARGE_GAMMA, x, false);
            assert!((incomplete_gamma(LARGE_GAMMA + 1e-6, x, false) - below).abs() < 1e-8);
        }
        assert_eq!(gcd(i64::MIN, -6), 2);
        assert_eq!((lcm(-4, 6), lcm(0, 0)), (12, 0));
    }

    #[test]
    fn accumulate_joins_repeated_positions() -> Result<(), TensorError> {
        let start = Tensor::new(vec![1.0, 2.0, 3.0], vec![3])?;
        let values = Tensor::new(vec![5.0, 7.0], vec![2])?;
        let places = Tensor::from_vec(vec![1_i64, 1], vec![2])?;
        for (join, expected) in [
            (Accumulation::Sum, 14.0),
            (Accumulation::Prod, 70.0),
            (Accumulation::Amax, 7.0),
            (Accumulation::Amin, 2.0),
        ] {
            let result = start.accumulate(&places, &values, join)?;
            assert_eq!(result.cpu_data().unwrap(), [1.0, expected, 3.0]);
        }
        for wrong in [-1_i64, 3] {
            let places = Tensor::from_vec(vec![0, wrong], vec![2])?;
            assert!(
                start
                    .accumulate(&places, &values, Accumulation::Sum)
                    .is_err()
            );
        }
        Ok(())
    }
}
