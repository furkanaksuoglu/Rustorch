//! Sorting rows, and finding only their first elements.

use crate::backend::{COSTLY, Element, reserve};
use crate::half::{Bf16, F16};
use crate::threads::{collect_rows, no_output};
use crate::{DType, TensorError};

/// With more elements than this wanted, cutting the row in two is faster than keeping a list.
const SHORT_LIST: usize = 64;
/// How many elements are compared with the last one of the list at once.
const BLOCK: usize = 32;

/// Elements whose order can be read from whole numbers, which are much faster to compare.
trait Rank: Element {
    type Key: Ord + Copy;
    /// A key, and below it a position, so that equal elements keep their order.
    type Packed: Ord + Copy;
    /// NaN counts as the largest, and both zeros are equal.
    fn key(self, descending: bool) -> Self::Key;
    fn pack(key: Self::Key, position: usize) -> Self::Packed;
    fn position(packed: Self::Packed) -> i64;
}

macro_rules! rank {
    ($type:ty, $key:ty, $packed:ty, |$x:ident| $rank:expr) => {
        impl Rank for $type {
            type Key = $key;
            type Packed = $packed;
            #[inline(always)]
            fn key(self, descending: bool) -> $key {
                let $x = self;
                let key: $key = $rank;
                if descending { !key } else { key }
            }
            #[inline(always)]
            fn pack(key: $key, position: usize) -> $packed {
                (key as $packed) << (size_of::<$packed>() * 4) | position as $packed
            }
            fn position(packed: $packed) -> i64 {
                (packed as $key) as i64
            }
        }
    };
}

/// The bits of a float are in order if the sign is flipped, and all bits of a negative one.
macro_rules! rank_float {
    ($type:ty, $signed:ty, $key:ty, $packed:ty) => {
        rank!($type, $key, $packed, |x| {
            // Adding turns -0.0 into 0.0.
            let bits = (x + 0.0).to_bits();
            let mask = ((bits as $signed) >> (<$key>::BITS - 1)) as $key | 1 << (<$key>::BITS - 1);
            if x.is_nan() { <$key>::MAX } else { bits ^ mask }
        });
    };
}

/// Whole numbers of at most 32 bits.
macro_rules! rank_small {
    ($($type:ty),*) => {$(
        // Moves the negative numbers below the others.
        rank!($type, u32, u64, |x| (i64::from(x) + if <$type>::MIN == 0 { 0 } else { 1 << 31 }) as u32);
    )*};
}

rank!(bool, u32, u64, |x| u32::from(x));
rank_small!(u8, i8, i16, i32, u16, u32);
rank!(u64, u64, u128, |x| x);
rank!(F16, u32, u64, |x| x.to_f32().key(false));
rank!(Bf16, u32, u64, |x| x.to_f32().key(false));
rank!(i64, u64, u128, |x| x as u64 ^ 1 << 63);
rank_float!(f32, i32, u32, u64);
rank_float!(f64, i64, u64, u128);

/// The positions of the first `count` elements of each row of `len` elements, in order. Equal
/// elements keep their order, and NaN counts as the largest. `count` is at most `len`.
pub(crate) fn first_positions(
    storage: &crate::backend::Storage,
    len: usize,
    count: usize,
    descending: bool,
) -> Result<Vec<i64>, TensorError> {
    fn run<T: Rank>(
        values: Option<&[T]>,
        len: usize,
        count: usize,
        descending: bool,
    ) -> Result<Vec<i64>, TensorError> {
        let values = values.unwrap_or_default();
        // Fails here instead of in a thread if there is no memory for a list.
        drop(reserve::<T::Packed>(len)?);
        let total = values.len() / len * count;
        let grain = (COSTLY * count / len).max(1);
        collect_rows((total, count), no_output(), grain, |first, output, _| {
            let mut list = Vec::with_capacity(len);
            for row in values[first * len..].chunks_exact(len) {
                if output.len() == 0 {
                    break;
                }
                list.clear();
                if count <= SHORT_LIST && count < len {
                    short_list(row, count, descending, &mut list);
                } else {
                    let packed = |(position, &x): (usize, &T)| T::pack(x.key(descending), position);
                    list.extend(row.iter().enumerate().map(packed));
                    if count < len {
                        list.select_nth_unstable(count);
                        list.truncate(count);
                    }
                    list.sort_unstable();
                }
                output.extend(list.iter().map(|&packed| T::position(packed)));
            }
        })
    }
    if storage.dtype().is_complex() {
        return Err(TensorError(
            "Sort currently does not support complex dtypes on CPU".into(),
        ));
    }
    // Four bytes for a position are enough for the short dtypes, except in rows of 16 GB.
    if u32::try_from(len).is_err() && storage.dtype().size() < 8 {
        return first_positions(&storage.cast(DType::Float64)?, len, count, descending);
    }
    macro_rules! run_as {
        ($($dtype:ident $type:ty),*) => {
            match storage.dtype() {
                $(DType::$dtype => run::<$type>(storage.cpu_values(), len, count, descending),)*
                dtype => Err(TensorError(format!("{} has no order", dtype.torch_name()))),
            }
        };
    }
    run_as!(
        Bool bool, UInt8 u8, Int8 i8, Int16 i16, Int32 i32, Int64 i64, UInt16 u16, UInt32 u32,
        UInt64 u64, Float16 F16, BFloat16 Bf16, Float32 f32, Float64 f64
    )
}

/// Fill `list` with the first `count` elements of `row`, in order. Most elements of a long row are
/// only compared with the last one of the list.
fn short_list<T: Rank>(row: &[T], count: usize, descending: bool, list: &mut Vec<T::Packed>) {
    let (start, rest) = row.split_at(count);
    let packed = |(position, &x): (usize, &T)| T::pack(x.key(descending), position);
    list.extend(start.iter().enumerate().map(packed));
    list.sort_unstable();
    let last_key = |list: &[T::Packed]| row[T::position(list[count - 1]) as usize].key(descending);
    let mut last = last_key(list);
    for (block, values) in rest.chunks(BLOCK).enumerate() {
        // Without stopping early, so that the compiler uses vector instructions. An equal element
        // comes later in the row, and so in the order.
        if !values
            .iter()
            .fold(false, |any, &x| any | (x.key(descending) < last))
        {
            continue;
        }
        for (index, &x) in values.iter().enumerate() {
            let key = x.key(descending);
            if key < last {
                let packed = T::pack(key, count + block * BLOCK + index);
                let place = list.partition_point(|&other| other < packed);
                list.copy_within(place..count - 1, place + 1);
                list[place] = packed;
                last = last_key(list);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;
    use crate::backend::Storage;

    /// Compare with a stable sort by the definition of the order.
    fn check<T: Element + PartialOrd>(values: Vec<T>, len: usize) {
        let is_nan = |x: &T| x.partial_cmp(x).is_none();
        let compare = |a: &T, b: &T| {
            let nan = || is_nan(a).cmp(&is_nan(b));
            a.partial_cmp(b).unwrap_or_else(nan)
        };
        let storage = Storage::from_host(values.clone(), Device::Cpu);
        for descending in [false, true] {
            for count in [1, 2, 10, SHORT_LIST, SHORT_LIST + 1, len - 1, len] {
                let count = count.min(len);
                let mut expected: Vec<i64> = Vec::new();
                for row in values.chunks(len) {
                    let mut positions: Vec<i64> = (0..len as i64).collect();
                    positions.sort_by(|&a, &b| {
                        let (a, b) = if descending { (b, a) } else { (a, b) };
                        compare(&row[a as usize], &row[b as usize])
                    });
                    expected.extend(&positions[..count]);
                }
                let result = first_positions(&storage, len, count, descending).unwrap();
                assert_eq!(
                    result, expected,
                    "{count} of {len}, descending: {descending}"
                );
            }
        }
    }

    #[test]
    fn first_positions_equal_a_stable_sort() {
        for len in [2, 33, 300] {
            let mixed = |i: usize| (i * 7919 + 13) % 211;
            let float = |i: usize| match mixed(i) {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3..20 => 0.0,
                20..=40 => -0.0,
                41 => -f64::NAN,
                n => (n as f64 - 120.0) / 7.0,
            };
            check((0..3 * len).map(float).collect::<Vec<f64>>(), len);
            check(
                (0..3 * len).map(|i| float(i) as f32).collect::<Vec<f32>>(),
                len,
            );
            check(
                (0..3 * len).map(|i| mixed(i) as i64 % 50 - 25).collect(),
                len,
            );
            check(
                (0..3 * len)
                    .map(|i| [i64::MAX, 0, i64::MIN][mixed(i) % 3])
                    .collect(),
                len,
            );
            check((0..3 * len).map(|i| mixed(i) % 3 == 0).collect(), len);
            // Every element belongs to the list for a while.
            check((0..3 * len).map(|i| i as f32).collect(), len);
            check((0..3 * len).map(|i| -(i as f32)).collect(), len);
        }
    }
}
