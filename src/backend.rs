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

#[derive(Clone, Debug)]
pub(super) enum Storage {
    Cpu(Vec<f32>),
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

pub(super) struct BroadcastLayout<'a> {
    pub shape: &'a [usize],
    pub strides: &'a [usize],
    pub left_strides: &'a [usize],
    pub right_strides: &'a [usize],
    pub len: usize,
}

fn reserve(len: usize) -> Result<Vec<f32>, TensorError> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|error| TensorError(format!("Cannot allocate tensor storage: {error}")))?;
    Ok(data)
}

/// Allocate initialized positive-zero storage while preserving fallible allocation.
fn reserve_zeroed(len: usize) -> Result<Vec<f32>, TensorError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = Layout::array::<f32>(len)
        .map_err(|_| TensorError("Tensor storage size overflows".into()))?;
    // SAFETY: Layout::array checks size and alignment, and len is nonzero.
    // The global allocator returns zero-initialized memory or null.
    let pointer = unsafe { alloc_zeroed(layout) }.cast::<f32>();
    if pointer.is_null() {
        return Err(TensorError("Cannot allocate zeroed tensor storage".into()));
    }
    // SAFETY: the exact allocation layout matches len f32 elements. All-zero
    // bits are a valid f32, and Vec takes exclusive ownership using the global
    // allocator. No uninitialized element is exposed and no pointer is reused.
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
    pub fn from_host(data: Vec<f32>, device: Device) -> Self {
        match device {
            Device::Cpu => Self::Cpu(data),
        }
    }

    pub fn filled(device: Device, len: usize, value: f32) -> Result<Self, TensorError> {
        match device {
            Device::Cpu => {
                if value.to_bits() == 0 {
                    return Ok(Self::Cpu(reserve_zeroed(len)?));
                }
                let mut data = reserve(len)?;
                data.resize(len, value);
                Ok(Self::Cpu(data))
            }
        }
    }

    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Cpu(data) => data.len(),
        }
    }

    pub fn cpu_slice(&self) -> Option<&[f32]> {
        match self {
            Self::Cpu(data) => Some(data),
        }
    }

    pub fn neg_contiguous(&self) -> Result<Self, TensorError> {
        match self {
            Self::Cpu(input) => {
                let mut data = reserve(input.len())?;
                data.extend(input.iter().map(|&value| -value));
                Ok(Self::Cpu(data))
            }
        }
    }

    pub fn abs_contiguous(&self) -> Result<Self, TensorError> {
        match self {
            Self::Cpu(input) => {
                let mut data = reserve(input.len())?;
                data.extend(input.iter().map(|value| value.abs()));
                Ok(Self::Cpu(data))
            }
        }
    }

    pub fn square_contiguous(&self) -> Result<Self, TensorError> {
        match self {
            Self::Cpu(input) => {
                let mut data = reserve(input.len())?;
                data.extend(input.iter().map(|&value| value * value));
                Ok(Self::Cpu(data))
            }
        }
    }

    pub fn binary_contiguous(&self, other: &Self, operation: BinaryOp) -> Self {
        match (self, other) {
            (Self::Cpu(left), Self::Cpu(right)) => Self::Cpu(match operation {
                BinaryOp::Add => ew_add(left, right),
                BinaryOp::Sub => ew_sub(left, right),
                BinaryOp::Mul => ew_mul(left, right),
                BinaryOp::Div => ew_div(left, right),
                BinaryOp::Maximum | BinaryOp::Minimum => left
                    .iter()
                    .zip(right)
                    .map(|(&x, &y)| operation.apply(x, y))
                    .collect(),
            }),
        }
    }

    pub fn binary_broadcast(
        &self,
        other: &Self,
        operation: BinaryOp,
        layout: BroadcastLayout<'_>,
    ) -> Result<Self, TensorError> {
        match (self, other) {
            (Self::Cpu(left), Self::Cpu(right)) => {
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
                Ok(Self::Cpu(data))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_storage_is_initialized_and_checked() {
        assert!(reserve_zeroed(0).unwrap().is_empty());
        for len in [1, 64, 4096, 65536] {
            let mut values = reserve_zeroed(len).unwrap();
            assert_eq!(values.len(), len);
            assert_eq!(values.capacity(), len);
            assert!(values.iter().all(|value| value.to_bits() == 0));
            values[len - 1] = 1.0;
            assert_eq!(values[len - 1], 1.0);
        }
        assert!(reserve_zeroed(usize::MAX).is_err());
    }

    #[test]
    fn filling_negative_zero_preserves_its_sign() {
        let storage = Storage::filled(Device::Cpu, 4, -0.0).unwrap();
        assert!(storage
            .cpu_slice()
            .unwrap()
            .iter()
            .all(|v| v.to_bits() == (-0.0f32).to_bits()));
    }
}
