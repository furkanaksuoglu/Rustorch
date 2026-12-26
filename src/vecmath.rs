//! `exp`, `tanh` and `erf` without branches or calls, so that the compiler turns loops over them
//! into vector instructions, which the functions of the standard library prevent.

/// a * b + c. Rounds once where the CPU surely has an instruction for that; elsewhere, `mul_add`
/// would be a slow function call.
macro_rules! mul_add {
    ($a:expr, $b:expr, $c:expr) => {
        if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
            $a.mul_add($b, $c)
        } else {
            $a * $b + $c
        }
    };
}

/// `exp` and `exp_m1` by the usual method: x = n ln 2 + r with a whole n and |r| <= ln 2 / 2, then
/// e^x = 2^n e^r, with a Taylor polynomial for e^r - 1.
macro_rules! exponential {
    ($module:ident, $float:ident, $int:ident, bias $bias:literal, mantissa $mantissa:literal,
     round $round:literal, ln2 $ln2_high:literal $ln2_low:literal,
     range $lowest:literal $highest:literal, factors [$($factor:literal),*]) => {
        pub mod $module {
            /// e^x - 1 = (2^n - 1) + 2^n p; returns n, still in the low bits of a float, and p.
            #[inline(always)]
            fn reduce(x: $float) -> ($int, $float) {
                // Adding this large number rounds to a whole one, which ends up in the low bits.
                let shifted = mul_add!(x, std::$float::consts::LOG2_E, $round);
                let n = shifted - $round;
                let r = mul_add!(-n, $ln2_low, mul_add!(-n, $ln2_high, x));
                let mut p: $float = 0.0;
                $(p = mul_add!(p, r, 1.0 / $factor);)*
                let n = shifted.to_bits() as $int - ($round as $float).to_bits() as $int;
                (n, mul_add!(r * r, p, r))
            }

            #[inline(always)]
            fn power_of_two(n: $int) -> $float {
                $float::from_bits(((n + $bias) << $mantissa) as _)
            }

            /// Within about 1 unit in the last place.
            #[inline(always)]
            pub fn exp(x: $float) -> $float {
                // Comparisons that keep NaN. Outside, the result is 0 or infinity anyway.
                let x = if x < $lowest { $lowest } else { x };
                let x = if x > $highest { $highest } else { x };
                let (n, p) = reduce(x);
                // Two steps, because 2^n itself can be too large or too small.
                let half = n >> 1;
                (1.0 + p) * power_of_two(half) * power_of_two(n - half)
            }

            /// e^x - 1 without losing digits near 0, for x between -1 and the logarithm of the
            /// largest float.
            #[inline(always)]
            pub fn exp_m1(x: $float) -> $float {
                let (n, p) = reduce(x);
                let scale = power_of_two(n);
                mul_add!(scale, p, scale - 1.0)
            }

            #[inline(always)]
            pub fn tanh(x: $float) -> $float {
                // From here on the result rounds to 1.
                let size = x.abs();
                let size = if size > 20.0 { 20.0 } else { size };
                let e = exp_m1(2.0 * size);
                (e / (e + 2.0)).copysign(x)
            }
        }
    };
}

exponential!(single, f32, i32, bias 127, mantissa 23, round 12582912.0,
    ln2 0.693_145_75 1.428_606_8e-6, range -104.0 89.0,
    factors [5040.0, 720.0, 120.0, 24.0, 6.0, 2.0]);
exponential!(double, f64, i64, bias 1023, mantissa 52, round 6755399441055744.0,
    ln2 0.693_147_180_369_123_8 1.908_214_929_270_587_7e-10, range -746.0 710.0,
    factors [6227020800.0, 479001600.0, 39916800.0, 3628800.0, 362880.0, 40320.0, 5040.0, 720.0,
        120.0, 24.0, 6.0, 2.0]);

/// `erf` = 1 - e^(-x P(x)), with a polynomial P fitted to -ln(erfc(x)) / x between 0 and 4.
#[inline(always)]
pub fn erf(x: f32) -> f32 {
    const FACTORS: [f32; 11] = [
        -1.013_977_24e-7,
        2.558_765_1e-6,
        -2.874_358_1e-5,
        0.000_188_092_18,
        -0.000_771_879_74,
        0.001_823_030_8,
        -0.000_258_150_4,
        -0.019_121_386,
        0.102_773_36,
        0.636_619_57,
        std::f32::consts::FRAC_2_SQRT_PI,
    ];
    // From here on the result rounds to 1.
    let size = x.abs();
    let size = if size > 4.0 { 4.0 } else { size };
    let mut p = 0.0f32;
    for factor in FACTORS {
        p = mul_add!(p, size, factor);
    }
    (-single::exp_m1(-size * p)).copysign(x)
}

/// The largest or smallest number; NaN if there is one. None on CPUs without one instruction for
/// this, and for fewer than 4 numbers.
#[cfg(target_arch = "aarch64")]
pub fn extremum(values: &[f32], largest: bool) -> Option<f32> {
    use std::arch::aarch64::{
        float32x4_t, vld1q_f32, vmaxq_f32, vmaxvq_f32, vminq_f32, vminvq_f32,
    };
    #[inline(always)]
    fn reduce(
        values: &[f32],
        better: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
    ) -> Option<float32x4_t> {
        // SAFETY: the reference is valid for reading these 4 numbers.
        let load = |four: &[f32; 4]| unsafe { vld1q_f32(four.as_ptr()) };
        // The last four may overlap the ones before, which does no harm here.
        let (first, last) = (load(values.first_chunk()?), load(values.last_chunk()?));
        let mut best = [first; 4];
        let (blocks, rest) = values.as_chunks::<4>().0.as_chunks::<4>();
        for block in blocks {
            for (best, four) in best.iter_mut().zip(block) {
                *best = better(*best, load(four));
            }
        }
        let rest = rest
            .iter()
            .fold(last, |best, four| better(best, load(four)));
        Some(best.into_iter().fold(rest, better))
    }
    // SAFETY: the standard library for aarch64 needs a CPU with these instructions (NEON) anyway.
    Some(unsafe {
        if largest {
            vmaxvq_f32(reduce(values, |a, b| vmaxq_f32(a, b))?)
        } else {
            vminvq_f32(reduce(values, |a, b| vminq_f32(a, b))?)
        }
    })
}

#[cfg(not(target_arch = "aarch64"))]
pub fn extremum(_: &[f32], _largest: bool) -> Option<f32> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of both signs, from tiny ones up to `limit`.
    fn inputs(limit: f64) -> impl Iterator<Item = f64> {
        (0..40_000).map(move |index| {
            let size = limit * f64::powi(0.999, index / 2);
            if index % 2 == 0 { size } else { -size }
        })
    }

    #[test]
    fn close_to_the_standard_library() {
        for x in inputs(87.0) {
            let (got, expected) = (single::exp(x as f32) as f64, f64::exp(x as f32 as f64));
            assert!((got / expected - 1.0).abs() < 2e-7, "exp({x}) = {got}");
            let (got, expected) = (single::tanh(x as f32) as f64, f64::tanh(x as f32 as f64));
            assert!((got / expected - 1.0).abs() < 4e-7, "tanh({x}) = {got}");
        }
        for x in inputs(700.0) {
            let (got, expected) = (double::exp(x), x.exp());
            assert!((got / expected - 1.0).abs() < 5e-16, "exp({x}) = {got}");
            let (got, expected) = (double::tanh(x), x.tanh());
            assert!((got / expected - 1.0).abs() < 1e-15, "tanh({x}) = {got}");
        }
        // From tables of the error function.
        for (x, expected) in [
            (1e-3, 0.001_128_378_8),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (2.0, 0.995_322_3),
            (3.5, 0.999_999_3),
        ] {
            assert!((erf(x) / expected - 1.0).abs() < 4e-7, "erf({x})");
            assert_eq!(erf(-x), -erf(x));
        }
    }

    #[test]
    fn limits_and_special_values() {
        let inf = f32::INFINITY;
        assert_eq!(
            [-inf, -200.0, 0.0, 200.0, inf].map(single::exp),
            [0.0, 0.0, 1.0, inf, inf]
        );
        assert_eq!([-1e4, 0.0, 1e4].map(double::exp), [0.0, 1.0, f64::INFINITY]);
        // The largest finite result and a result smaller than the normal floats.
        assert!(single::exp(88.72).is_finite() && single::exp(-100.0) > 0.0);
        assert!(double::exp(709.78).is_finite() && double::exp(-740.0) > 0.0);
        for function in [single::tanh, erf] {
            assert_eq!(
                [-inf, -50.0, 50.0, inf].map(function),
                [-1.0, -1.0, 1.0, 1.0]
            );
            assert!(function(-0.0).is_sign_negative() && function(0.0).is_sign_positive());
            assert!(function(f32::NAN).is_nan());
        }
        assert!(single::exp(f32::NAN).is_nan() && double::exp(f64::NAN).is_nan());
        assert!(double::tanh(f64::NAN).is_nan());
    }
}
