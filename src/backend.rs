//! Backend-owned storage and kernel dispatch.

use crate::TensorError;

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
}

impl BinaryOp {
    fn apply(self, left: f32, right: f32) -> f32 {
        match self {
            Self::Add => left + right,
            Self::Sub => left - right,
            Self::Mul => left * right,
        }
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

pub(super) fn ew_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

pub(super) fn ew_sub(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

pub(super) fn ew_mul(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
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

    pub fn binary_contiguous(&self, other: &Self, operation: BinaryOp) -> Self {
        match (self, other) {
            (Self::Cpu(left), Self::Cpu(right)) => Self::Cpu(match operation {
                BinaryOp::Add => ew_add(left, right),
                BinaryOp::Sub => ew_sub(left, right),
                BinaryOp::Mul => ew_mul(left, right),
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
