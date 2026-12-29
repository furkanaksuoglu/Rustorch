//! The two floats of 16 bits. They only store numbers: all operations compute with f32 and round
//! the result, as PyTorch does on the CPU.

/// IEEE half precision, PyTorch's `float16`: about 3 digits, up to 65504.
#[derive(Clone, Copy, Default)]
pub struct F16(u16);

/// The first 16 bits of an f32, PyTorch's `bfloat16`: about 2 digits, and the range of f32.
#[derive(Clone, Copy, Default)]
pub struct Bf16(u16);

impl F16 {
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The nearest number, ties to even. Too large ones become infinite.
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let twice = bits << 1;
        // The first factor makes too large numbers infinite, the second takes most of it back.
        let scaled = value.abs() * f32::from_bits(0x7780_0000) * f32::from_bits(0x0880_0000);
        // Adding a power of two leaves exactly the bits that fit, rounded by the addition itself.
        let bias = (twice & 0xff00_0000).max(0x7100_0000);
        let rounded = (f32::from_bits((bias >> 1) + 0x0780_0000) + scaled).to_bits();
        let number = ((rounded >> 13) & 0x7c00) + (rounded & 0x0fff);
        let number = if twice > 0xff00_0000 { 0x7e00 } else { number };
        Self((((bits >> 16) & 0x8000) | number) as u16)
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        let bits = u32::from(self.0);
        let shifted = (bits & 0x7fff) << 13;
        // Exact, also for subnormal numbers. The exponents of the two types begin 112 apart.
        let value = (f32::from_bits(shifted) * f32::from_bits(0x7780_0000)).to_bits();
        let value = if shifted >= 0x0f80_0000 {
            value | 0x7f80_0000
        } else {
            value
        };
        f32::from_bits(value | (bits & 0x8000) << 16)
    }
}

impl Bf16 {
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The nearest number, ties to even.
    #[inline]
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
        Self(if value.is_nan() {
            0x7fc0
        } else {
            rounded as u16
        })
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

/// The bits of the next larger number of either type; `bits` is neither NaN nor infinite upwards.
pub(crate) fn next_up(bits: u16) -> u16 {
    match bits {
        0 | 0x8000 => 1,
        1..0x8000 => bits + 1,
        _ => bits - 1,
    }
}

macro_rules! like_f32 {
    ($($type:ty),*) => {$(
        impl std::fmt::Debug for $type {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.to_f32().fmt(formatter)
            }
        }

        impl PartialEq for $type {
            fn eq(&self, other: &Self) -> bool {
                self.to_f32() == other.to_f32()
            }
        }

        impl PartialOrd for $type {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                self.to_f32().partial_cmp(&other.to_f32())
            }
        }
    )*};
}

like_f32!(F16, Bf16);

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition: the value from the exponent and the fraction, in f64.
    fn value(bits: u16, fraction: u32, bias: i32) -> f64 {
        let exponent = i32::from((bits & 0x7fff) >> fraction);
        let part = f64::from(bits & ((1 << fraction) - 1)) / f64::from(1 << fraction);
        let size = match exponent {
            0 => part * 2f64.powi(1 - bias),
            _ => (1.0 + part) * 2f64.powi(exponent - bias),
        };
        if bits >> 15 == 1 { -size } else { size }
    }

    fn check(fraction: u32, bias: i32, read: fn(u16) -> f32, write: fn(f32) -> u16) {
        let infinite = 0x7fff >> fraction << fraction;
        for bits in 0..=u16::MAX {
            let number = read(bits);
            if bits & 0x7fff > infinite {
                assert!(number.is_nan() && read(write(number)).is_nan());
                continue;
            }
            assert_eq!(write(number), bits, "{number} comes back");
            if bits & 0x7fff == infinite {
                assert!(number.is_infinite());
                continue;
            }
            assert_eq!(f64::from(number), value(bits, fraction, bias));
            if (bits + 1) & 0x7fff == infinite {
                continue;
            }
            // Between two neighbours, the nearer one wins, and in the middle the even one.
            let middle = (f64::from(number) + value(bits + 1, fraction, bias)) / 2.0;
            let middle = middle as f32;
            assert_eq!(write(middle), if bits % 2 == 0 { bits } else { bits + 1 });
            let (toward, away) = (middle.abs().next_down(), middle.abs().next_up());
            assert_eq!(write(toward.copysign(number)), bits);
            assert_eq!(write(away.copysign(number)), bits + 1);
        }
    }

    #[test]
    fn all_numbers_convert_exactly_and_round_to_the_nearest() {
        check(10, 15, |bits| F16(bits).to_f32(), |x| F16::from_f32(x).0);
        check(7, 127, |bits| Bf16(bits).to_f32(), |x| Bf16::from_f32(x).0);
        // Half a step above the largest number, the infinite one is the even one.
        assert_eq!(F16::from_f32(65519.996).to_f32(), 65504.0);
        assert_eq!(F16::from_f32(65520.0).to_f32(), f32::INFINITY);
        assert_eq!(F16::from_f32(f32::MAX).to_f32(), f32::INFINITY);
        assert_eq!(Bf16::from_f32(f32::MAX).to_f32(), f32::INFINITY);
        assert_eq!(F16::from_f32(-1e-30).0, 0x8000);
    }
}
