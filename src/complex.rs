//! Complex numbers. The functions compute with parts of 64 bits, and the results for smaller parts
//! are rounded once. Signed zeros choose the side of a branch cut, as in C and PyTorch.

use crate::backend::UnaryOp;
use crate::half::F16;
use crate::special::Special;
use std::f64::consts::{LN_2, LOG2_E, LOG10_E, PI};

/// A complex number, stored as its real part and its imaginary part.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

/// PyTorch's `complex32`. It only stores numbers, like `F16`.
pub type Complex32 = Complex<F16>;
/// PyTorch's `complex64`.
pub type Complex64 = Complex<f32>;
/// PyTorch's `complex128`.
pub type Complex128 = Complex<f64>;

impl<T> Complex<T> {
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

/// Like Python: `1.0-2.0j`.
impl<T: std::fmt::Debug> std::fmt::Debug for Complex<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{:?}{:+?}j", self.re, self.im)
    }
}

/// Only equal numbers compare. The kernels use this to find NaN.
impl<T: PartialEq> PartialOrd for Complex<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        (self == other).then_some(std::cmp::Ordering::Equal)
    }
}

macro_rules! arithmetic {
    ($($float:ty),*) => {$(
        impl Complex<$float> {
            #[inline(always)]
            pub(crate) fn plus(self, other: Self) -> Self {
                Self::new(self.re + other.re, self.im + other.im)
            }

            #[inline(always)]
            pub(crate) fn minus(self, other: Self) -> Self {
                Self::new(self.re - other.re, self.im - other.im)
            }

            #[inline(always)]
            pub(crate) fn times(self, other: Self) -> Self {
                Self::new(
                    self.re * other.re - self.im * other.im,
                    self.re * other.im + self.im * other.re,
                )
            }

            #[inline(always)]
            pub(crate) fn scaled(self, factor: $float) -> Self {
                Self::new(self.re * factor, self.im * factor)
            }

            #[inline(always)]
            pub(crate) fn conj(self) -> Self {
                Self::new(self.re, -self.im)
            }

            /// Divides by the larger part of `other` first, so that its square cannot overflow.
            #[inline]
            pub(crate) fn over(self, other: Self) -> Self {
                let Self { re: a, im: b } = self;
                let Self { re: c, im: d } = other;
                if c.abs() >= d.abs() {
                    if c == 0.0 && d == 0.0 {
                        return Self::new(a / c.abs(), b / d.abs());
                    }
                    let ratio = d / c;
                    let scale = 1.0 / (c + d * ratio);
                    Self::new((a + b * ratio) * scale, (b - a * ratio) * scale)
                } else {
                    let ratio = c / d;
                    let scale = 1.0 / (c * ratio + d);
                    Self::new((a * ratio + b) * scale, (b * ratio - a) * scale)
                }
            }

            pub(crate) fn angle(self) -> $float {
                if self.re.is_nan() || self.im.is_nan() {
                    return <$float>::NAN;
                }
                self.im.atan2(self.re)
            }
        }
    )*};
}

arithmetic!(f32, f64);

macro_rules! operators {
    ($($float:ty: $($name:ident $function:ident $changes:ident $change:ident $method:ident),*;)*) => {$($(
        impl std::ops::$name for Complex<$float> {
            type Output = Self;
            #[inline(always)]
            fn $function(self, other: Self) -> Self {
                self.$method(other)
            }
        }

        impl std::ops::$changes for Complex<$float> {
            #[inline(always)]
            fn $change(&mut self, other: Self) {
                *self = self.$method(other);
            }
        }
    )*
        impl std::ops::Neg for Complex<$float> {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self::new(-self.re, -self.im)
            }
        }
    )*};
}

operators!(
    f32: Add add AddAssign add_assign plus, Sub sub SubAssign sub_assign minus,
        Mul mul MulAssign mul_assign times, Div div DivAssign div_assign over;
    f64: Add add AddAssign add_assign plus, Sub sub SubAssign sub_assign minus,
        Mul mul MulAssign mul_assign times, Div div DivAssign div_assign over;
);

impl Complex64 {
    pub(crate) fn wide(self) -> Complex128 {
        Complex::new(self.re.into(), self.im.into())
    }
}

impl Complex128 {
    #[inline]
    pub(crate) fn size(self) -> f64 {
        self.re.hypot(self.im)
    }

    pub(crate) fn narrow(self) -> Complex64 {
        Complex::new(self.re as f32, self.im as f32)
    }
}

type C = Complex128;

const ONE: C = Complex::new(1.0, 0.0);

/// `i * z`
fn turned(z: C) -> C {
    Complex::new(-z.im, z.re)
}

/// `-i * z`
fn turned_back(z: C) -> C {
    Complex::new(z.im, -z.re)
}

/// `cos(angle) + i * sin(angle)` times `size`, exact for real numbers.
fn polar(size: f64, angle: f64) -> C {
    if angle == 0.0 {
        return Complex::new(size, angle);
    }
    let (sin, cos) = angle.sin_cos();
    Complex::new(size * cos, size * sin)
}

pub(crate) fn exp(z: C) -> C {
    if z.re > 709.0 && z.re < 1500.0 {
        // The size alone may be infinite where a part of the result is not.
        let half = polar((z.re / 2.0).exp(), z.im);
        return half.scaled((z.re / 2.0).exp());
    }
    polar(z.re.exp(), z.im)
}

/// The logarithm of the size, also exact near 1.
fn ln_size(z: C) -> f64 {
    let (x, y) = (z.re.abs().max(z.im.abs()), z.re.abs().min(z.im.abs()));
    if (0.5..=2.0).contains(&x) {
        return 0.5 * ((x - 1.0) * (x + 1.0) + y * y).ln_1p();
    }
    if x > 1e300 {
        return (z.scaled(0.25)).size().ln() + 2.0 * LN_2;
    }
    z.size().ln()
}

pub(crate) fn ln(z: C) -> C {
    Complex::new(ln_size(z), z.im.atan2(z.re))
}

pub(crate) fn sqrt(z: C) -> C {
    if z.re == 0.0 && z.im == 0.0 {
        return Complex::new(0.0, z.im);
    }
    if z.im.is_infinite() {
        return Complex::new(f64::INFINITY, z.im);
    }
    let largest = z.re.abs().max(z.im.abs());
    // Keeps the sum below in range.
    let (scale, back) = match largest {
        _ if largest > 1e300 && largest.is_finite() => (0.0625, 4.0),
        _ if largest < 1e-290 => (2f64.powi(120), 2f64.powi(-60)),
        _ => (1.0, 1.0),
    };
    let z = z.scaled(scale);
    let root = ((z.re.abs() + z.size()) * 0.5).sqrt();
    let other = z.im.abs() / (2.0 * root);
    let result = if z.re >= 0.0 {
        Complex::new(root, other.copysign(z.im))
    } else {
        Complex::new(other, root.copysign(z.im))
    };
    result.scaled(back)
}

fn sinh(z: C) -> C {
    if z.im == 0.0 {
        return Complex::new(z.re.sinh(), z.im);
    }
    let (sin, cos) = z.im.sin_cos();
    Complex::new(z.re.sinh() * cos, z.re.cosh() * sin)
}

fn cosh(z: C) -> C {
    if z.im == 0.0 {
        return Complex::new(z.re.cosh(), z.re * z.im);
    }
    let (sin, cos) = z.im.sin_cos();
    Complex::new(z.re.cosh() * cos, z.re.sinh() * sin)
}

fn tanh(z: C) -> C {
    if z.re.abs() > 20.0 {
        // 1, and what is left of the imaginary part.
        let (sin, cos) = z.im.sin_cos();
        let rest = 4.0 * sin * cos * (-2.0 * z.re.abs()).exp();
        return Complex::new(1f64.copysign(z.re), rest);
    }
    let tan = z.im.tan();
    let beta = 1.0 + tan * tan;
    let sinh = z.re.sinh();
    let rho = (1.0 + sinh * sinh).sqrt();
    if tan.is_infinite() {
        return Complex::new(rho / sinh, 1.0 / tan);
    }
    let size = 1.0 + beta * sinh * sinh;
    Complex::new(beta * rho * sinh / size, tan / size)
}

fn tan(z: C) -> C {
    turned_back(tanh(turned(z)))
}

/// `sqrt(1 - z)` and `sqrt(1 + z)`, from which Kahan's formulas get the inverse functions.
fn roots(z: C) -> (C, C) {
    let minus = Complex::new(1.0 - z.re, -z.im);
    let plus = Complex::new(1.0 + z.re, z.im);
    (sqrt(minus), sqrt(plus))
}

/// Whether `z` is so large that the formulas with `1 - z` and `1 + z` could overflow.
fn is_huge(z: C) -> bool {
    z.re.abs().max(z.im.abs()) > 1e150
}

fn asin(z: C) -> C {
    if is_huge(z) {
        let size = ln_size(z) + LN_2;
        return Complex::new(z.re.atan2(z.im.abs()), size.copysign(z.im));
    }
    let (minus, plus) = roots(z);
    Complex::new(
        z.re.atan2(minus.times(plus).re),
        minus.conj().times(plus).im.asinh(),
    )
}

fn acos(z: C) -> C {
    if is_huge(z) {
        let size = ln_size(z) + LN_2;
        return Complex::new(z.im.abs().atan2(z.re), (-size).copysign(-z.im));
    }
    let (minus, plus) = roots(z);
    Complex::new(
        2.0 * minus.re.atan2(plus.re),
        plus.conj().times(minus).im.asinh(),
    )
}

fn acosh(z: C) -> C {
    if is_huge(z) {
        return Complex::new(ln_size(z) + LN_2, z.im.atan2(z.re));
    }
    let minus = sqrt(Complex::new(z.re - 1.0, z.im));
    let plus = sqrt(Complex::new(z.re + 1.0, z.im));
    Complex::new(
        minus.conj().times(plus).re.asinh(),
        2.0 * minus.im.atan2(plus.re),
    )
}

fn asinh(z: C) -> C {
    turned_back(asin(turned(z)))
}

fn atanh(z: C) -> C {
    let Complex { re: x, im: y } = z;
    if is_huge(z) {
        // The size of 1 / z is almost 0.
        return Complex::new(ONE.over(z).re, (PI / 2.0).copysign(y));
    }
    let (size, gap) = (x.abs(), 1.0 - x.abs());
    let below = gap * gap + y * y;
    let re = if below > 1e-20 {
        0.25 * (4.0 * size / below).ln_1p()
    } else {
        // So close to 1 or -1, the squares could become zero.
        0.5 * ((1.0 + size).ln() - gap.hypot(y).ln())
    };
    Complex::new(
        re.copysign(x),
        0.5 * (2.0 * y).atan2((1.0 - x) * (1.0 + x) - y * y),
    )
}

fn atan(z: C) -> C {
    turned_back(atanh(turned(z)))
}

fn ln_1p(z: C) -> C {
    let Complex { re: x, im: y } = z;
    if x.abs().max(y.abs()) > 0.5 {
        return ln(Complex::new(1.0 + x, y));
    }
    Complex::new(0.5 * (x * (2.0 + x) + y * y).ln_1p(), y.atan2(1.0 + x))
}

fn exp_m1(z: C) -> C {
    let (sin, cos) = z.im.sin_cos();
    let half = (z.im / 2.0).sin();
    Complex::new(
        z.re.exp_m1() * cos - 2.0 * half * half,
        if z.im == 0.0 { z.im } else { z.re.exp() * sin },
    )
}

pub(crate) fn pow(base: C, exponent: C) -> C {
    if exponent.re == 0.0 && exponent.im == 0.0 {
        return ONE;
    }
    if base.re == 0.0 && base.im == 0.0 {
        return match exponent.re > 0.0 {
            true => C::default(),
            false => Complex::new(f64::NAN, f64::NAN),
        };
    }
    // Whole exponents are much more exact this way.
    if exponent.im == 0.0 && exponent.re.fract() == 0.0 && exponent.re.abs() <= 1024.0 {
        let (mut rest, mut square, mut result) = (exponent.re.abs() as u32, base, ONE);
        while rest > 0 {
            if rest & 1 == 1 {
                result = result.times(square);
            }
            square = square.times(square);
            rest >>= 1;
        }
        return match exponent.re < 0.0 {
            true => ONE.over(result),
            false => result,
        };
    }
    exp(exponent.times(ln(base)))
}

/// The number with size 1 in the same direction, or 0.
fn sgn(z: C) -> C {
    match z.size() {
        0.0 => C::default(),
        size => Complex::new(z.re / size, z.im / size),
    }
}

fn sinc(z: C) -> C {
    if z.re == 0.0 && z.im == 0.0 {
        return ONE;
    }
    let angle = z.scaled(PI);
    sin(angle).over(angle)
}

fn sin(z: C) -> C {
    turned_back(sinh(turned(z)))
}

/// The function for complex numbers, if there is one. `Abs` has a real result, so it is not here.
pub(crate) fn unary(operation: UnaryOp) -> Option<fn(C) -> C> {
    Some(match operation {
        UnaryOp::Neg => |z| Complex::new(-z.re, -z.im),
        UnaryOp::Square => |z| z.times(z),
        UnaryOp::Conj => |z| z.conj(),
        UnaryOp::Sgn => sgn,
        UnaryOp::Exp => exp,
        UnaryOp::Log => ln,
        UnaryOp::Sqrt => sqrt,
        UnaryOp::Sigmoid => |z| ONE.over(ONE.plus(exp(Complex::new(-z.re, -z.im)))),
        UnaryOp::Tanh => tanh,
        UnaryOp::Sin => sin,
        UnaryOp::Cos => |z| cosh(turned(z)),
        UnaryOp::Tan => tan,
        UnaryOp::Atan => atan,
        UnaryOp::Log1p => ln_1p,
        UnaryOp::Expm1 => exp_m1,
        UnaryOp::Log2 => |z| ln(z).scaled(LOG2_E),
        UnaryOp::Log10 => |z| ln(z).scaled(LOG10_E),
        UnaryOp::Abs
        | UnaryOp::BitNot
        | UnaryOp::Relu
        | UnaryOp::Erf
        | UnaryOp::Floor
        | UnaryOp::Ceil
        | UnaryOp::Round => return None,
    })
}

/// The same for the functions that Python combines.
pub(crate) fn special(function: Special) -> Option<fn(C) -> C> {
    Some(match function {
        Special::Asin => asin,
        Special::Acos => acos,
        Special::Asinh => asinh,
        Special::Acosh => acosh,
        Special::Atanh => atanh,
        Special::Sinh => sinh,
        Special::Cosh => cosh,
        Special::Sinc => sinc,
        _ => return None,
    })
}

/// The logarithm of `exp(x) + exp(y)`, also where these are too large for a float.
pub(crate) fn logaddexp(x: Complex128, y: Complex128) -> Complex128 {
    if [x.re, x.im, y.re, y.im].iter().any(|part| part.is_nan()) {
        return Complex::new(f64::NAN, f64::NAN);
    }
    let (small, large) = if x.re >= y.re { (y, x) } else { (x, y) };
    if small.re.is_infinite() && small.re == large.re {
        return match small.re < 0.0 {
            true => large,
            false => ln(exp(small).plus(exp(large))),
        };
    }
    large.plus(ln_1p(exp(small.minus(large))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: C, b: C, what: &str) {
        let size = b.size().max(1e-300);
        assert!(
            a.minus(b).size() <= 4e-14 * size.max(1.0),
            "{what}: {a:?} is not {b:?}"
        );
    }

    fn numbers() -> Vec<C> {
        let parts = [-3.5, -1.0, -0.4, -1e-9, 0.0, 1e-9, 0.7, 1.0, 2.25];
        let all = parts
            .iter()
            .flat_map(|&re| parts.map(|im| Complex::new(re, im)));
        all.collect()
    }

    /// The inverse functions undo the others, on every side of their branch cuts.
    #[test]
    fn inverse_functions_undo_the_others() {
        type Function = fn(C) -> C;
        let pairs: [(&str, Function, Function); 8] = [
            ("sqrt", sqrt, |z| z.times(z)),
            ("log", ln, exp),
            ("log1p", ln_1p, exp_m1),
            ("asin", asin, sin),
            ("acos", acos, |z| cosh(turned(z))),
            ("asinh", asinh, sinh),
            ("acosh", acosh, cosh),
            ("atanh", atanh, tanh),
        ];
        for z in numbers() {
            for (name, inverse, function) in pairs {
                let there = inverse(z);
                if there.re.is_finite() && there.im.is_finite() {
                    close(function(there), z, name);
                }
            }
        }
    }

    #[test]
    fn whole_powers_agree_with_the_general_formula() {
        for z in numbers().into_iter().filter(|z| z.size() > 0.1) {
            for exponent in [-3.0, -1.0, 2.0, 5.0] {
                let exponent = Complex::new(exponent, 0.0);
                let (exact, general) = (pow(z, exponent), exp(exponent.times(ln(z))));
                assert!(exact.minus(general).size() <= 1e-13 * exact.size().max(1.0));
            }
        }
    }

    #[test]
    fn large_numbers_do_not_overflow() {
        let z = Complex::new(3e307, -4e307);
        let root = sqrt(z);
        close(
            root.over(root.conj())
                .times(root.conj())
                .times(root.scaled(1e-307)),
            z.scaled(1e-307),
            "sqrt",
        );
        assert!((ln(z).re - 5e307f64.ln()).abs() < 1e-12);
        assert!((asin(z).im + (1e308f64.ln())).abs() < 1e-12);
        let one = z.over(z);
        close(one, ONE, "quotient");
    }

    #[test]
    fn logarithms_to_other_bases() {
        let z = Complex::new(0.3, -2.0);
        let log2 = unary(UnaryOp::Log2).map(|log| log(z).scaled(LN_2));
        let log10 = unary(UnaryOp::Log10).map(|log| log(z).scaled(std::f64::consts::LN_10));
        close(log2.unwrap_or_default(), ln(z), "log2");
        close(log10.unwrap_or_default(), ln(z), "log10");
    }
}
