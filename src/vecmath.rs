//! `exp`, `tanh` and `erf` without branches or calls, so that the compiler turns loops over them
//! into vector instructions, which the functions of the standard library prevent.

use crate::TensorError;
use crate::backend::COSTLY;
use crate::threads::{collect_rows, no_output};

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

            /// `exp` for x up to 0, with 0 instead of numbers below the normal range.
            #[inline(always)]
            pub fn exp_below_one(x: $float) -> $float {
                let lowest = (2 - $bias) as $float * std::$float::consts::LN_2;
                let (n, p) = reduce(if x < lowest { lowest } else { x });
                let result = (1.0 + p) * power_of_two(n);
                if x < lowest { 0.0 } else { result }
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

/// The natural logarithm, by the method of the Cephes library: x = 2^n (1 + m) with 1 + m between
/// the square roots of 1/2 and 2, and a polynomial for ln(1 + m).
#[inline(always)]
pub fn ln(x: f32) -> f32 {
    // Numbers below the normal range have fewer bits; multiplying makes them normal.
    let small = x < f32::MIN_POSITIVE;
    let normal = if small { x * 8_388_608.0 } else { x };
    let bits = normal.to_bits();
    let n = (bits >> 23) as i32 - if small { 126 + 23 } else { 126 };
    // The same digits between 1/2 and 1.
    let half = f32::from_bits(bits & 0x007f_ffff | 0x3f00_0000);
    let low = half < std::f32::consts::FRAC_1_SQRT_2;
    let n = (n - i32::from(low)) as f32;
    let m = if low { half + half - 1.0 } else { half - 1.0 };
    let factors: [f32; 9] = [
        7.037_683_6e-2,
        -1.151_461e-1,
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_8e-1,
        2.000_071_5e-1,
        -2.499_999_4e-1,
        3.333_333e-1,
    ];
    let mut p = 0.0f32;
    for factor in factors {
        p = mul_add!(p, m, factor);
    }
    // ln 2 in two parts, so that adding n ln 2 loses no digits.
    let square = m * m;
    let p = mul_add!(p * m, square, n * -2.121_944_4e-4);
    let result = mul_add!(n, 0.693_359_4, m + mul_add!(square, -0.5, p));
    let result = if x == 0.0 { f32::NEG_INFINITY } else { result };
    // Keeps infinity, and NaN fails both comparisons.
    let result = if x < f32::INFINITY { result } else { x };
    if x < 0.0 { f32::NAN } else { result }
}

/// The sine of x + `quarters` quarter turns: x = n pi / 2 + r with a whole n and |r| <= pi / 4, and
/// the polynomials of the Cephes library for the sine and the cosine of r.
#[inline(always)]
fn sine(x: f32, quarters: i32) -> f32 {
    let shifted = mul_add!(x, std::f32::consts::FRAC_2_PI, 12_582_912.0f32);
    let n = shifted - 12_582_912.0;
    // pi / 2 in four parts. The first three have so few digits that n times them is exact.
    let r = x - n * 1.570_312_5;
    let r = r - n * 4.837_513e-4;
    let r = r - n * 7.549_533_6e-8;
    let r = mul_add!(n, -2.563_344e-12_f32, r);
    let square = r * r;
    let mut sine = -1.951_529_6e-4f32;
    sine = mul_add!(sine, square, 8.332_161e-3);
    sine = mul_add!(sine, square, -0.166_666_55);
    let sine = mul_add!(sine * square, r, r);
    let mut cosine = 2.443_315_7e-5f32;
    cosine = mul_add!(cosine, square, -1.388_731_6e-3);
    cosine = mul_add!(cosine, square, 4.166_664_6e-2);
    let cosine = mul_add!(cosine, square * square, mul_add!(square, -0.5f32, 1.0f32));
    // The whole number is in the low bits.
    let turns = (shifted.to_bits() as i32).wrapping_add(quarters);
    let result = if turns & 1 == 0 { sine } else { cosine };
    f32::from_bits(result.to_bits() ^ ((turns as u32 & 2) << 30))
}

/// Up to here, `sine` is within about 1 unit in the last place. NaN is not below it.
const LARGEST_ANGLE: f32 = 8192.0;

pub fn sin(x: f32) -> f32 {
    if x.abs() < LARGEST_ANGLE {
        small_sin(x)
    } else {
        x.sin()
    }
}

#[inline(always)]
fn small_sin(x: f32) -> f32 {
    // Keeps the sign of -0.0.
    if x == 0.0 { x } else { sine(x, 0) }
}

pub fn cos(x: f32) -> f32 {
    if x.abs() < LARGEST_ANGLE {
        sine(x, 1)
    } else {
        x.cos()
    }
}

/// `sin` or `cos` of each element. Large ones need a function call, which would prevent vector
/// instructions for all, so blocks without them are handled apart.
pub fn sines(input: &[f32], cosine: bool) -> Result<Vec<f32>, TensorError> {
    const BLOCK: usize = 64;
    collect_rows(
        (input.len(), BLOCK),
        no_output(),
        COSTLY,
        |first, output, _| {
            for block in input[first * BLOCK..][..output.len()].chunks(BLOCK) {
                let small = block
                    .iter()
                    .fold(true, |all, x| all & (x.abs() < LARGEST_ANGLE));
                match (small, cosine) {
                    (true, false) => output.extend(block.iter().map(|&x| small_sin(x))),
                    (true, true) => output.extend(block.iter().map(|&x| sine(x, 1))),
                    (false, false) => output.extend(block.iter().map(|&x| sin(x))),
                    (false, true) => output.extend(block.iter().map(|&x| cos(x))),
                };
            }
        },
    )
}

/// The share of the normal distribution below x: 2^Q(|x|) for negative x, with a polynomial Q
/// fitted to the logarithm of the share between -5.7 and 0. Within about 3e-7 of the share.
#[inline(always)]
pub fn normal(x: f32) -> f32 {
    const FACTORS: [f32; 9] = [
        -2.772_108_2e-6,
        3.862_146_2e-5,
        -0.000_182_551_06,
        -0.000_145_861_54,
        0.007_075_46,
        -0.052_505_02,
        -0.459_204_9,
        -1.151_105_7,
        -1.0,
    ];
    /// 2^r for r between -1/2 and 1/2.
    const POWERS: [f32; 6] = [
        0.001_327_648_4,
        0.009_675_545,
        0.055_507_13,
        0.240_221_2,
        std::f32::consts::LN_2,
        1.000_000_1,
    ];
    const ROUND: f32 = 12_582_912.0;
    // From here on the result rounds to 0 or 1.
    let size = x.abs();
    let size = if size > 5.7 { 5.7 } else { size };
    let mut q = 0.0f32;
    for factor in FACTORS {
        q = mul_add!(q, size, factor);
    }
    // The whole number is in the low bits.
    let shifted = q + ROUND;
    let r = q - (shifted - ROUND);
    let mut p = 0.0f32;
    for factor in POWERS {
        p = mul_add!(p, r, factor);
    }
    let n = shifted.to_bits() as i32 - ROUND.to_bits() as i32;
    let below = p * f32::from_bits(((n + 127) << 23) as u32);
    0.5 + (0.5 - below).copysign(x)
}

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

/// Replace each number in `best` by the largest or smallest of it and the ones below it in
/// `rows`; NaN if there is one, and -0.0 is smaller than +0.0. Returns how many numbers it has
/// done from the start: only whole groups of 4, and none on CPUs without one instruction for this.
#[cfg(target_arch = "aarch64")]
pub fn extremes(best: &mut [f32], rows: [&[f32]; 4], largest: bool) -> usize {
    use std::arch::aarch64::{float32x4_t, vld1q_f32, vmaxq_f32, vminq_f32, vst1q_f32};
    #[inline(always)]
    fn join(
        best: &mut [[f32; 4]],
        rows: [&[[f32; 4]]; 4],
        better: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
    ) {
        // SAFETY: the reference is valid for reading these 4 numbers.
        let load = |four: &[f32; 4]| unsafe { vld1q_f32(four.as_ptr()) };
        let [a, b, c, d] = rows;
        let rows = a.iter().zip(b).zip(c.iter().zip(d));
        for (best, ((a, b), (c, d))) in best.iter_mut().zip(rows) {
            let pairs = (better(load(a), load(b)), better(load(c), load(d)));
            let result = better(load(best), better(pairs.0, pairs.1));
            // SAFETY: the reference is valid for writing these 4 numbers.
            unsafe { vst1q_f32(best.as_mut_ptr(), result) };
        }
    }
    let (best, rows) = (best.as_chunks_mut().0, rows.map(|row| row.as_chunks().0));
    // SAFETY: the standard library for aarch64 needs a CPU with these instructions (NEON) anyway.
    unsafe {
        if largest {
            join(best, rows, |a, b| vmaxq_f32(a, b));
        } else {
            join(best, rows, |a, b| vminq_f32(a, b));
        }
    }
    rows.iter().fold(best.len(), |len, row| len.min(row.len())) * 4
}

#[cfg(not(target_arch = "aarch64"))]
pub fn extremes(_: &mut [f32], _: [&[f32]; 4], _largest: bool) -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sines_are_accurate() {
        // Every 101st float below the limit, and what needs the slow way.
        let numbers = (0..LARGEST_ANGLE.to_bits() + 2_000)
            .step_by(101)
            .map(f32::from_bits);
        let special = [f32::NAN, f32::INFINITY, f32::MAX, 355.0, -355.0, -0.0, 1e6];
        let input: Vec<f32> = numbers.flat_map(|x| [x, -x]).chain(special).collect();
        for (cosine, exact) in [(false, f64::sin as fn(f64) -> f64), (true, f64::cos)] {
            let result = sines(&input, cosine).unwrap();
            for (&x, &y) in input.iter().zip(&result) {
                let exact = exact(x.into());
                // One unit in the last place is at most this share of a number.
                let error = (f64::from(y) - exact).abs() / exact.abs().max(1e-30);
                assert!(
                    error < 1.5 * f64::from(f32::EPSILON) || exact.is_nan() && y.is_nan(),
                    "{x}"
                );
            }
            assert_eq!(
                result[1].to_bits(),
                if cosine { 1f32 } else { -0f32 }.to_bits()
            );
        }
    }

    #[test]
    fn extremes_of_columns() {
        let special = [
            0.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.5,
            -2.5,
        ];
        let number = |index: usize| special[index * index % 11 % 7];
        for (len, largest) in (0..23).flat_map(|len| [(len, true), (len, false)]) {
            let column = |index: usize| [0, 1, 2, 3, 4].map(|row| number(index * 5 + row));
            let rows = [1, 2, 3, 4].map(|row| (0..len).map(|i| column(i)[row]).collect::<Vec<_>>());
            let mut best: Vec<_> = (0..len).map(|index| column(index)[0]).collect();
            let done = extremes(&mut best, rows.each_ref().map(|row| &row[..]), largest);
            assert!(done == len / 4 * 4 || done == 0);
            for (index, result) in best[..done].iter().enumerate() {
                let mut sorted = column(index);
                sorted.sort_by(f32::total_cmp);
                let expected = match sorted.iter().any(|x| x.is_nan()) {
                    true => f32::NAN,
                    false => sorted[if largest { 4 } else { 0 }],
                };
                assert_eq!(result.is_nan(), expected.is_nan());
                assert!(result.is_nan() || result.to_bits() == expected.to_bits());
            }
        }
    }

    /// Numbers of both signs, from tiny ones up to `limit`.
    fn inputs(limit: f64) -> impl Iterator<Item = f64> {
        (0..40_000).map(move |index| {
            let size = limit * f64::powi(0.999, index / 2);
            if index % 2 == 0 { size } else { -size }
        })
    }

    #[test]
    fn logarithms_of_all_kinds_of_numbers() {
        // A prime step reaches every exponent, also below the normal range, with many digits.
        let all = (1..f32::INFINITY.to_bits()).step_by(1_009);
        for x in all.chain(0x3f7f_0000..0x3f81_0000).map(f32::from_bits) {
            let (got, exact) = (ln(x), f64::from(x).ln());
            let digit = f64::from((exact as f32).abs().next_up() - (exact as f32).abs());
            let wrong = (f64::from(got) - exact).abs() / digit;
            assert!(wrong < 1.0, "ln({x:e}) = {got}, {wrong} digits off");
        }
        assert_eq!(ln(1.0).to_bits(), 0);
        assert_eq!(
            [0.0, -0.0, f32::INFINITY].map(ln),
            [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::INFINITY]
        );
        assert!(
            [-1.0, -1e-45, f32::NEG_INFINITY, f32::NAN]
                .iter()
                .all(|&x| ln(x).is_nan())
        );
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
