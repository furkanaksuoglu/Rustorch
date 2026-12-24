//! Backend-owned storage and kernel dispatch.

use crate::TensorError;
use std::alloc::{alloc_zeroed, Layout};

/// A device on which Rustorch can allocate and execute tensors.
///
/// CPU is the first implemented device. New variants will be introduced with
/// their native storage and kernels, after hardware-specific verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Cpu,
}

impl std::fmt::Display for Device {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => formatter.write_str("cpu"),
        }
    }
}

/// Element type of a tensor, named after the PyTorch dtype it mirrors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    Bool,
    Int64,
    Float32,
    Float64,
}

impl DType {
    pub const ALL: [Self; 4] = [Self::Bool, Self::Int64, Self::Float32, Self::Float64];

    pub fn name(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int64 => "int64",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
        }
    }
}

impl std::fmt::Display for DType {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl std::str::FromStr for DType {
    type Err = TensorError;

    fn from_str(name: &str) -> Result<Self, TensorError> {
        Self::ALL
            .into_iter()
            .find(|dtype| dtype.name() == name)
            .ok_or_else(|| {
                TensorError(format!(
                    "Unsupported dtype '{name}'; expected one of bool, int64, float32, float64"
                ))
            })
    }
}

/// Host values of one dtype. Public only inside this private module, so the
/// `Element` trait below cannot be implemented outside the crate.
#[derive(Clone, Debug)]
pub enum CpuData {
    Bool(Vec<bool>),
    Int64(Vec<i64>),
    Float32(Vec<f32>),
    Float64(Vec<f64>),
}

/// Apply the same expression to the vector of every `CpuData` variant.
macro_rules! each {
    ($data:expr, $values:ident => $body:expr) => {
        match $data {
            CpuData::Bool($values) => $body,
            CpuData::Int64($values) => $body,
            CpuData::Float32($values) => $body,
            CpuData::Float64($values) => $body,
        }
    };
}

/// A Rust scalar type that can be stored in a tensor: `bool`, `i64`, `f32` or `f64`.
pub trait Element: Copy + 'static {
    const DTYPE: DType;
    #[doc(hidden)]
    fn wrap(data: Vec<Self>) -> CpuData;
    #[doc(hidden)]
    fn view(data: &CpuData) -> Option<&[Self]>;
}

/// PyTorch CPU conversion rules for each source element type.
trait Cast: Copy {
    fn to_bool(self) -> bool;
    fn to_i64(self) -> i64;
    fn to_f32(self) -> f32;
    fn to_f64(self) -> f64;
}

impl Cast for bool {
    fn to_bool(self) -> bool {
        self
    }
    fn to_i64(self) -> i64 {
        i64::from(self)
    }
    fn to_f32(self) -> f32 {
        f32::from(u8::from(self))
    }
    fn to_f64(self) -> f64 {
        f64::from(u8::from(self))
    }
}

macro_rules! element {
    ($($type:ty => $variant:ident),*) => {$(
        impl Element for $type {
            const DTYPE: DType = DType::$variant;
            fn wrap(data: Vec<Self>) -> CpuData {
                CpuData::$variant(data)
            }
            fn view(data: &CpuData) -> Option<&[Self]> {
                match data {
                    CpuData::$variant(values) => Some(values),
                    _ => None,
                }
            }
        }
    )*};
}

element!(bool => Bool, i64 => Int64, f32 => Float32, f64 => Float64);

macro_rules! numeric_cast {
    ($($type:ty),*) => {$(
        impl Cast for $type {
            // NaN and -0.0 follow IEEE comparison: NaN is true, -0.0 is false.
            fn to_bool(self) -> bool {
                self != 0 as $type
            }
            // Integer results truncate toward zero. PyTorch leaves NaN, infinite
            // and out-of-range float-to-int64 conversion undefined; Rust saturates
            // (NaN becomes 0).
            fn to_i64(self) -> i64 {
                self as i64
            }
            // Round to nearest, ties to even; out-of-range float64 becomes infinite.
            fn to_f32(self) -> f32 {
                self as f32
            }
            fn to_f64(self) -> f64 {
                self as f64
            }
        }
    )*};
}

numeric_cast!(i64, f32, f64);

fn convert<S: Copy, T>(input: &[S], convert: fn(S) -> T) -> Result<Vec<T>, TensorError> {
    let mut data = reserve(input.len())?;
    data.extend(input.iter().map(|&value| convert(value)));
    Ok(data)
}

fn cast_values<S: Cast>(input: &[S], dtype: DType) -> Result<CpuData, TensorError> {
    Ok(match dtype {
        DType::Bool => CpuData::Bool(convert(input, S::to_bool)?),
        DType::Int64 => CpuData::Int64(convert(input, S::to_i64)?),
        DType::Float32 => CpuData::Float32(convert(input, S::to_f32)?),
        DType::Float64 => CpuData::Float64(convert(input, S::to_f64)?),
    })
}

fn preview<T>(data: &[T], format: fn(&T) -> String) -> String {
    let shown = if data.len() > 8 { 4 } else { data.len() };
    let items: Vec<String> = data.iter().take(shown).map(format).collect();
    if data.len() > 8 {
        format!("[{}, ... ({} elem)]", items.join(", "), data.len())
    } else {
        format!("[{}]", items.join(", "))
    }
}

impl CpuData {
    fn dtype(&self) -> DType {
        match self {
            Self::Bool(_) => DType::Bool,
            Self::Int64(_) => DType::Int64,
            Self::Float32(_) => DType::Float32,
            Self::Float64(_) => DType::Float64,
        }
    }

    fn zeros(dtype: DType, len: usize) -> Result<Self, TensorError> {
        Ok(match dtype {
            DType::Bool => Self::Bool(reserve_zeroed(len)?),
            DType::Int64 => Self::Int64(reserve_zeroed(len)?),
            DType::Float32 => Self::Float32(reserve_zeroed(len)?),
            DType::Float64 => Self::Float64(reserve_zeroed(len)?),
        })
    }
}

#[derive(Clone, Debug)]
pub(super) enum Storage {
    Cpu(CpuData),
}

fn unsupported(dtype: DType) -> TensorError {
    TensorError(format!(
        "This operation currently supports only float32 tensors, got {dtype}"
    ))
}

#[derive(Clone, Copy)]
pub(super) enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
}

impl BinaryOp {
    fn apply(self, left: f32, right: f32) -> f32 {
        match self {
            Self::Add => left + right,
            Self::Sub => left - right,
            Self::Mul => left * right,
            Self::Div => left / right,
            Self::Maximum => maximum(left, right),
            Self::Minimum => minimum(left, right),
        }
    }
}

/// IEEE 754-2019 maximum: NaN-propagating and ordering -0.0 below +0.0.
fn maximum(left: f32, right: f32) -> f32 {
    if left.is_nan() || right.is_nan() {
        f32::NAN
    } else if left == right {
        // Only signed zeros compare equal with different bits.
        if left.is_sign_negative() {
            right
        } else {
            left
        }
    } else {
        left.max(right)
    }
}

/// IEEE 754-2019 minimum: NaN-propagating and ordering -0.0 below +0.0.
fn minimum(left: f32, right: f32) -> f32 {
    if left.is_nan() || right.is_nan() {
        f32::NAN
    } else if left == right {
        if left.is_sign_negative() {
            left
        } else {
            right
        }
    } else {
        left.min(right)
    }
}

/// Whole-tensor reductions producing one float32 value.
#[derive(Clone, Copy)]
pub(super) enum ReduceOp {
    Sum,
    Mean,
    Prod,
    Amax,
    Amin,
}

impl ReduceOp {
    fn apply(self, values: &[f32]) -> Result<f32, TensorError> {
        Ok(match self {
            Self::Sum => pairwise_sum(values),
            // 0 / 0 yields NaN for an empty tensor, as in PyTorch.
            Self::Mean => pairwise_sum(values) / values.len() as f32,
            Self::Prod => values.iter().product(),
            Self::Amax | Self::Amin => {
                let (name, fold): (_, fn(f32, f32) -> f32) = match self {
                    Self::Amax => ("amax", maximum),
                    _ => ("amin", minimum),
                };
                let (&first, rest) = values.split_first().ok_or_else(|| {
                    TensorError(format!(
                        "{name}(): Expected reduction dim to be specified for input.numel() == 0."
                    ))
                })?;
                rest.iter().fold(first, |acc, &value| fold(acc, value))
            }
        })
    }
}

/// Float32 pairwise summation: error grows with log2(n) rather than n.
fn pairwise_sum(values: &[f32]) -> f32 {
    if values.len() <= 8 {
        // Starting from +0.0 makes an all-negative-zero sum +0.0, as in PyTorch.
        values.iter().fold(0.0, |acc, &value| acc + value)
    } else {
        let (left, right) = values.split_at(values.len() / 2);
        pairwise_sum(left) + pairwise_sum(right)
    }
}

pub(super) struct BroadcastLayout<'a> {
    pub shape: &'a [usize],
    pub strides: &'a [usize],
    pub left_strides: &'a [usize],
    pub right_strides: &'a [usize],
    pub len: usize,
}

fn reserve<T>(len: usize) -> Result<Vec<T>, TensorError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|error| TensorError(format!("Cannot allocate tensor storage: {error}")))?;
    Ok(data)
}

/// Allocate initialized positive-zero storage while preserving fallible allocation.
fn reserve_zeroed<T: Element>(len: usize) -> Result<Vec<T>, TensorError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout =
        Layout::array::<T>(len).map_err(|_| TensorError("Tensor storage size overflows".into()))?;
    // SAFETY: Layout::array checks size and alignment, and len is nonzero
    // (every Element type has nonzero size). The global allocator returns
    // zero-initialized memory or null.
    let pointer = unsafe { alloc_zeroed(layout) }.cast::<T>();
    if pointer.is_null() {
        return Err(TensorError("Cannot allocate zeroed tensor storage".into()));
    }
    // SAFETY: the exact allocation layout matches len T elements. Element is
    // implemented only for bool, i64, f32 and f64, whose all-zero bits are the
    // valid values false, 0 and +0.0. Vec takes exclusive ownership using the
    // global allocator. No uninitialized element is exposed and no pointer is reused.
    Ok(unsafe { Vec::from_raw_parts(pointer, len, len) })
}

pub(super) fn ew_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

pub(super) fn ew_sub(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

pub(super) fn ew_mul(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

pub(super) fn ew_div(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x / y).collect()
}

impl Storage {
    pub fn from_host<T: Element>(data: Vec<T>, device: Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(T::wrap(data)),
        }
    }

    pub fn zeros(device: Device, len: usize, dtype: DType) -> Result<Self, TensorError> {
        match device {
            Device::Cpu => Ok(Self::Cpu(CpuData::zeros(dtype, len)?)),
        }
    }

    pub fn filled<T: Element>(device: Device, len: usize, value: T) -> Result<Self, TensorError> {
        let mut data = reserve(len)?;
        data.resize(len, value);
        Ok(Self::from_host(data, device))
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::Cpu(data) => data.dtype(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(data) => each!(data, values => values.len()),
        }
    }

    pub fn cpu_values<T: Element>(&self) -> Option<&[T]> {
        match self {
            Self::Cpu(data) => T::view(data),
        }
    }

    /// Short value listing for `repr`; floats are shortened only when truncated.
    pub fn preview(&self) -> String {
        match self {
            Self::Cpu(CpuData::Float32(values)) if values.len() <= 8 => format!("{values:?}"),
            Self::Cpu(CpuData::Float32(values)) => preview(values, |value| format!("{value:.4}")),
            Self::Cpu(CpuData::Float64(values)) => preview(values, |value| format!("{value:?}")),
            Self::Cpu(CpuData::Int64(values)) => preview(values, |value| format!("{value}")),
            Self::Cpu(CpuData::Bool(values)) => preview(values, |value| format!("{value}")),
        }
    }

    /// Convert every element to `dtype`, always returning new storage.
    pub fn cast(&self, dtype: DType) -> Result<Self, TensorError> {
        match self {
            Self::Cpu(data) => Ok(Self::Cpu(
                each!(data, values => cast_values(values, dtype)?),
            )),
        }
    }

    // shortcut: kernels below are float32-only; extend them per dtype with promotion.
    fn f32(&self) -> Result<&[f32], TensorError> {
        match self {
            Self::Cpu(CpuData::Float32(values)) => Ok(values),
            Self::Cpu(data) => Err(unsupported(data.dtype())),
        }
    }

    fn cpu_f32(data: Vec<f32>) -> Self {
        Self::Cpu(CpuData::Float32(data))
    }

    pub fn neg_contiguous(&self) -> Result<Self, TensorError> {
        Ok(Self::cpu_f32(convert(self.f32()?, |value| -value)?))
    }

    pub fn abs_contiguous(&self) -> Result<Self, TensorError> {
        Ok(Self::cpu_f32(convert(self.f32()?, f32::abs)?))
    }

    pub fn square_contiguous(&self) -> Result<Self, TensorError> {
        Ok(Self::cpu_f32(convert(self.f32()?, |value| value * value)?))
    }

    pub fn reduce(&self, operation: ReduceOp) -> Result<Self, TensorError> {
        Ok(Self::cpu_f32(vec![operation.apply(self.f32()?)?]))
    }

    /// Multiply row-major `m x k` and `k x n` matrices into a new `m x n` matrix.
    pub fn matmul(&self, other: &Self, m: usize, k: usize, n: usize) -> Result<Self, TensorError> {
        let (left, right) = (self.f32()?, other.f32()?);
        // Accumulating from +0.0 matches PyTorch's sign for zero results.
        let mut output = reserve_zeroed::<f32>(m * n)?;
        if n > 0 {
            // i-p-j order streams contiguous rows of both `right` and `output`.
            for (row, left_row) in output.chunks_exact_mut(n).zip(left.chunks_exact(k.max(1))) {
                for (&scale, right_row) in left_row.iter().take(k).zip(right.chunks_exact(n)) {
                    for (out, &value) in row.iter_mut().zip(right_row) {
                        *out += scale * value;
                    }
                }
            }
        }
        Ok(Self::cpu_f32(output))
    }

    pub fn binary_contiguous(
        &self,
        other: &Self,
        operation: BinaryOp,
    ) -> Result<Self, TensorError> {
        let (left, right) = (self.f32()?, other.f32()?);
        Ok(Self::cpu_f32(match operation {
            BinaryOp::Add => ew_add(left, right),
            BinaryOp::Sub => ew_sub(left, right),
            BinaryOp::Mul => ew_mul(left, right),
            BinaryOp::Div => ew_div(left, right),
            BinaryOp::Maximum | BinaryOp::Minimum => left
                .iter()
                .zip(right)
                .map(|(&x, &y)| operation.apply(x, y))
                .collect(),
        }))
    }

    pub fn binary_broadcast(
        &self,
        other: &Self,
        operation: BinaryOp,
        layout: BroadcastLayout<'_>,
    ) -> Result<Self, TensorError> {
        let (left, right) = (self.f32()?, other.f32()?);
        let mut data = reserve(layout.len)?;
        for flat_index in 0..layout.len {
            let mut left_offset = 0;
            let mut right_offset = 0;
            for (axis, &stride) in layout.strides.iter().enumerate() {
                let coordinate = flat_index / stride % layout.shape[axis];
                left_offset += coordinate * layout.left_strides[axis];
                right_offset += coordinate * layout.right_strides[axis];
            }
            data.push(operation.apply(left[left_offset], right[right_offset]));
        }
        Ok(Self::cpu_f32(data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_storage_is_initialized_and_checked() {
        assert!(reserve_zeroed::<f32>(0).unwrap().is_empty());
        for len in [1, 64, 4096, 65536] {
            let mut values = reserve_zeroed::<f32>(len).unwrap();
            assert_eq!(values.len(), len);
            assert_eq!(values.capacity(), len);
            assert!(values.iter().all(|value| value.to_bits() == 0));
            values[len - 1] = 1.0;
            assert_eq!(values[len - 1], 1.0);
        }
        assert!(reserve_zeroed::<f32>(usize::MAX).is_err());
        assert!(reserve_zeroed::<bool>(4)
            .unwrap()
            .iter()
            .all(|value| !value));
        assert!(reserve_zeroed::<i64>(4)
            .unwrap()
            .iter()
            .all(|&value| value == 0));
        assert!(reserve_zeroed::<f64>(4)
            .unwrap()
            .iter()
            .all(|value| value.to_bits() == 0));
    }

    #[test]
    fn filling_negative_zero_preserves_its_sign() {
        let storage = Storage::filled(Device::Cpu, 4, -0.0f32).unwrap();
        assert!(storage
            .cpu_values::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.to_bits() == (-0.0f32).to_bits()));
    }
}
