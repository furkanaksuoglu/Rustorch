//! A native tensor foundation with backend-owned storage and dispatch.
//!
//! ```
//! use rustorch::{Tensor, TensorError};
//!
//! fn main() -> Result<(), TensorError> {
//!     let a = Tensor::new(vec![1.0, 2.0], vec![2, 1])?;
//!     let b = Tensor::ones(vec![3])?;
//!     let sum = a.add(&b)?;
//!     assert_eq!(sum.shape, vec![2, 3]);
//!     assert_eq!(sum.cpu_data().unwrap(), &[2.0, 2.0, 2.0, 3.0, 3.0, 3.0]);
//!     Ok(())
//! }
//! ```

use std::borrow::Cow;
use std::fmt;

mod backend;
use backend::{BinaryOp, BroadcastLayout, ReduceOp, Storage, UnaryOp};
pub use backend::{DType, Device, Element};

#[cfg(feature = "python")]
mod python;

/// An invalid shape, incompatible tensor, or failed storage allocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorError(String);

impl fmt::Display for TensorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for TensorError {}

fn compute_strides(shape: &[usize]) -> Result<Vec<usize>, TensorError> {
    let mut strides = vec![1; shape.len()];
    let mut stride = 1usize;
    for (index, &dimension) in shape.iter().enumerate().rev() {
        strides[index] = stride;
        // A zero-sized dimension contributes a factor of one to contiguous
        // strides, consistent with PyTorch's metadata for empty tensors.
        stride = stride
            .checked_mul(dimension.max(1))
            .filter(|&value| value <= isize::MAX as usize)
            .ok_or_else(|| TensorError("Tensor shape or strides overflow".into()))?;
    }
    Ok(strides)
}

fn layout(shape: &[usize]) -> Result<(usize, Vec<usize>), TensorError> {
    let strides = compute_strides(shape)?;
    let numel = if shape.contains(&0) {
        0
    } else {
        // compute_strides already checked the nonzero shape product.
        shape.iter().product::<usize>()
    };
    if numel > isize::MAX as usize / std::mem::size_of::<f32>() {
        return Err(TensorError("Tensor storage size overflows".into()));
    }
    Ok((numel, strides))
}

fn matmul_rank_error(left: &Tensor, right: &Tensor) -> TensorError {
    TensorError(format!(
        "both arguments to matmul need to be at least 1D, but they are {}D and {}D",
        left.ndim(),
        right.ndim()
    ))
}

fn matmul_batched_error() -> TensorError {
    TensorError("matmul currently supports only 1-D and 2-D operands".to_string())
}

/// Kind used by PyTorch type promotion: bool < integer < floating point.
fn category(dtype: DType) -> u8 {
    match dtype {
        DType::Bool => 0,
        DType::Int64 => 1,
        DType::Float32 | DType::Float64 => 2,
    }
}

/// `torch.result_type` for two tensors. A zero-dimensional operand decides
/// the dtype only when its category is higher than the dimensioned operand's.
fn result_type(left: &Tensor, right: &Tensor) -> DType {
    let (a, b) = (left.dtype(), right.dtype());
    let wider = if a as u8 >= b as u8 { a } else { b };
    match (left.ndim() == 0, right.ndim() == 0) {
        (false, true) if category(b) <= category(a) => a,
        (true, false) if category(a) <= category(b) => b,
        _ => wider,
    }
}

/// A plain number operand, like a Python `bool`, `int` or `float` in PyTorch.
///
/// As a PyTorch "wrapped number" it never widens a tensor of the same or a
/// higher category (bool < integer < floating point); when it outranks the
/// tensor, the result takes that category's default dtype (int64 or float32).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl From<bool> for Scalar {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for Scalar {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<f64> for Scalar {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

const BOOL_MASK_HINT: &str =
    "If you are trying to invert a mask, use the `~` or `logical_not()` operator instead.";

fn check_same_shape(a: &[usize], b: &[usize]) -> Result<(), String> {
    if a != b {
        return Err(format!("Shape mismatch: {a:?} and {b:?}"));
    }
    Ok(())
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, TensorError> {
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    for (index, dimension) in shape.iter_mut().rev().enumerate() {
        let left = a.iter().rev().nth(index).copied().unwrap_or(1);
        let right = b.iter().rev().nth(index).copied().unwrap_or(1);
        *dimension = if left == right || right == 1 {
            left
        } else if left == 1 {
            right
        } else {
            return Err(TensorError(format!(
                "Shapes {a:?} and {b:?} cannot broadcast"
            )));
        };
    }
    Ok(shape)
}

/// Dense tensor metadata and backend-owned storage.
///
/// Storage is contiguous CPU memory of one `DType`. Every operation supports
/// every dtype, following PyTorch's type promotion and per-dtype rules.
#[cfg_attr(feature = "python", pyo3::pyclass(module = "rustorch"))]
#[derive(Clone, Debug)]
pub struct Tensor {
    storage: Storage,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

impl Tensor {
    /// Create a float32 tensor from row-major values.
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::from_vec(data, shape)
    }

    /// Create a tensor whose dtype follows the element type (`bool`, `i64`, `f32`, `f64`).
    pub fn from_vec<T: Element>(data: Vec<T>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let (expected_len, strides) = layout(&shape)?;
        if data.len() != expected_len {
            return Err(TensorError(format!(
                "Data length ({}) does not match shape element count ({expected_len})",
                data.len()
            )));
        }
        Ok(Self {
            storage: Storage::from_host(data, Device::Cpu),
            shape,
            strides,
        })
    }

    pub fn zeros(shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::zeros_dtype(shape, DType::Float32)
    }

    pub fn ones(shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::ones_dtype(shape, DType::Float32)
    }

    pub fn zeros_dtype(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        let (len, strides) = layout(&shape)?;
        Ok(Self {
            storage: Storage::zeros(Device::Cpu, len, dtype)?,
            shape,
            strides,
        })
    }

    pub fn ones_dtype(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        let (len, strides) = layout(&shape)?;
        let storage = match dtype {
            DType::Bool => Storage::filled(Device::Cpu, len, true),
            DType::Int64 => Storage::filled(Device::Cpu, len, 1i64),
            DType::Float32 => Storage::filled(Device::Cpu, len, 1f32),
            DType::Float64 => Storage::filled(Device::Cpu, len, 1f64),
        }?;
        Ok(Self {
            storage,
            shape,
            strides,
        })
    }

    /// The backend device that owns the tensor storage.
    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    /// Borrow float32 data only when it resides in host CPU storage.
    pub fn cpu_data(&self) -> Option<&[f32]> {
        self.cpu_values()
    }

    /// Borrow host CPU data when the tensor's dtype matches `T`.
    pub fn cpu_values<T: Element>(&self) -> Option<&[T]> {
        self.storage.cpu_values()
    }

    /// Return a new tensor converted to `dtype` with PyTorch CPU casting rules.
    ///
    /// Unlike `torch.Tensor.to`, converting to the same dtype returns a copy
    /// rather than `self`. Float-to-int64 conversion of NaN, infinities and
    /// out-of-range values is undefined in PyTorch; here it saturates and NaN becomes 0.
    pub fn to(&self, dtype: DType) -> Result<Self, TensorError> {
        self.validate()?;
        Ok(Self {
            storage: self.storage.cast(dtype)?,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        })
    }

    pub fn numel(&self) -> usize {
        self.storage.len()
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn __repr__(&self) -> String {
        let dtype = match self.dtype() {
            DType::Float32 => String::new(),
            other => format!(", dtype={other}"),
        };
        format!(
            "rustorch.Tensor(data={}, shape={:?}, strides={:?}{dtype})",
            self.storage.preview(),
            self.shape,
            self.strides
        )
    }

    // The original Rust API exposes shape and strides publicly. Validate them before
    // indexing storage so a caller's mutation cannot silently corrupt results.
    fn validate(&self) -> Result<(), TensorError> {
        let (len, strides) = layout(&self.shape)?;
        if len != self.storage.len() || strides != self.strides {
            return Err(TensorError("Inconsistent tensor storage or strides".into()));
        }
        Ok(())
    }

    /// Borrow the storage when it already has `dtype`, otherwise convert a copy.
    fn storage_as(&self, dtype: DType) -> Result<Cow<'_, Storage>, TensorError> {
        if self.dtype() == dtype {
            Ok(Cow::Borrowed(&self.storage))
        } else {
            Ok(Cow::Owned(self.storage.cast(dtype)?))
        }
    }

    fn unary(&self, operation: UnaryOp) -> Result<Self, TensorError> {
        self.validate()?;
        let input = match (operation, self.dtype()) {
            (UnaryOp::Neg, DType::Bool) => {
                return Err(TensorError(format!(
                "Negation, the `-` operator, on a bool tensor is not supported. {BOOL_MASK_HINT}"
            )))
            }
            (UnaryOp::Abs, DType::Bool) => {
                return Err(TensorError("\"abs_cpu\" not implemented for 'Bool'".into()))
            }
            // torch.square computes pow(x, 2), which promotes bool to int64.
            (UnaryOp::Square, DType::Bool) => self.storage_as(DType::Int64)?,
            _ => Cow::Borrowed(&self.storage),
        };
        Ok(Self {
            storage: input.unary(operation)?,
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        })
    }

    /// Return a new tensor with each element negated; int64 wraps and bool is rejected.
    pub fn neg(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Neg)
    }

    /// Return a new tensor with each absolute value; int64 wraps and bool is rejected.
    pub fn abs(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Abs)
    }

    /// Return a new tensor with each element squared; bool promotes to int64.
    pub fn square(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Square)
    }

    fn reduce(&self, operation: ReduceOp) -> Result<Self, TensorError> {
        self.validate()?;
        let input = match (operation, self.dtype()) {
            (ReduceOp::Mean, dtype @ (DType::Bool | DType::Int64)) => {
                return Err(TensorError(format!(
                    "mean(): could not infer output dtype. Input dtype must be either a \
                     floating point or complex dtype. Got: {}",
                    if dtype == DType::Bool { "Bool" } else { "Long" }
                )))
            }
            // PyTorch accumulates bool sums and products in int64.
            (ReduceOp::Sum | ReduceOp::Prod, DType::Bool) => self.storage_as(DType::Int64)?,
            _ => Cow::Borrowed(&self.storage),
        };
        Ok(Self {
            storage: input.reduce(operation)?,
            shape: Vec::new(),
            strides: Vec::new(),
        })
    }

    /// Return a zero-dimensional tensor holding the sum of all elements: pairwise for
    /// floats, wrapping for int64, and int64 for bool.
    pub fn sum(&self) -> Result<Self, TensorError> {
        self.reduce(ReduceOp::Sum)
    }

    /// Return a zero-dimensional tensor holding the mean of all elements (NaN when empty).
    pub fn mean(&self) -> Result<Self, TensorError> {
        self.reduce(ReduceOp::Mean)
    }

    /// Return a zero-dimensional tensor holding the product of all elements (1 when empty).
    pub fn prod(&self) -> Result<Self, TensorError> {
        self.reduce(ReduceOp::Prod)
    }

    /// Return a zero-dimensional tensor holding the NaN-propagating maximum; empty input errors.
    pub fn amax(&self) -> Result<Self, TensorError> {
        self.reduce(ReduceOp::Amax)
    }

    /// Return a zero-dimensional tensor holding the NaN-propagating minimum; empty input errors.
    pub fn amin(&self) -> Result<Self, TensorError> {
        self.reduce(ReduceOp::Amin)
    }

    /// Matrix product of 1-D and 2-D CPU tensors of one dtype, following `torch.matmul`:
    /// 1-D x 1-D is a dot product, and a 1-D operand is treated as a row (left)
    /// or column (right) vector whose dimension is removed from the result.
    /// Int64 wraps; bool is rejected unless the product is empty, like PyTorch.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        self.validate()?;
        other.validate()?;
        let (m, k) = match self.shape[..] {
            [k] => (1, k),
            [m, k] => (m, k),
            [] => return Err(matmul_rank_error(self, other)),
            _ => return Err(matmul_batched_error()),
        };
        let (other_k, n) = match other.shape[..] {
            [k] => (k, 1),
            [k, n] => (k, n),
            [] => return Err(matmul_rank_error(self, other)),
            _ => return Err(matmul_batched_error()),
        };
        if k != other_k {
            return Err(TensorError(format!(
                "matmul shapes cannot be multiplied ({:?} and {:?})",
                self.shape, other.shape
            )));
        }
        if self.dtype() != other.dtype() {
            return Err(TensorError(format!(
                "expected m1 and m2 to have the same dtype, but got: {} != {}",
                self.dtype(),
                other.dtype()
            )));
        }
        if self.dtype() == DType::Bool {
            if self.ndim() == 1 && other.ndim() == 1 {
                return Err(TensorError("\"dot\" not implemented for 'Bool'".into()));
            }
            if k > 0 && m * n > 0 {
                return Err(TensorError(
                    "\"addmm_impl_cpu_\" not implemented for 'Bool'".into(),
                ));
            }
        }
        let mut shape = Vec::with_capacity(2);
        if self.ndim() == 2 {
            shape.push(m);
        }
        if other.ndim() == 2 {
            shape.push(n);
        }
        let (_, strides) = layout(&shape)?;
        Ok(Self {
            storage: self.storage.matmul(&other.storage, m, k, n)?,
            shape,
            strides,
        })
    }

    pub fn __matmul__(&self, other: &Self) -> Result<Self, TensorError> {
        self.matmul(other)
    }

    fn binary(&self, other: &Self, operation: BinaryOp) -> Result<Self, TensorError> {
        self.validate()?;
        other.validate()?;
        let bools = (self.dtype() == DType::Bool, other.dtype() == DType::Bool);
        if operation == BinaryOp::Sub && bools != (false, false) {
            return Err(TensorError(if bools == (true, true) {
                "Subtraction, the `-` operator, with two bool tensors is not supported. \
                 Use the `^` or `logical_xor()` operator instead."
                    .into()
            } else {
                format!(
                    "Subtraction, the `-` operator, with a bool tensor is not supported. {BOOL_MASK_HINT}"
                )
            }));
        }
        let mut dtype = result_type(self, other);
        if operation == BinaryOp::Div && category(dtype) < 2 {
            // True division promotes integer and bool inputs to the default float32.
            dtype = DType::Float32;
        }
        // shortcut: operands are converted to a full copy first; fuse the cast into
        // the kernel if mixed-dtype performance matters.
        let (left, right) = (self.storage_as(dtype)?, other.storage_as(dtype)?);

        if check_same_shape(&self.shape, &other.shape).is_ok() {
            return Ok(Self {
                storage: left.binary_contiguous(&right, operation)?,
                shape: self.shape.clone(),
                strides: self.strides.clone(),
            });
        }

        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let (len, strides) = layout(&shape)?;
        let left_strides = self.broadcast_strides(shape.len());
        let right_strides = other.broadcast_strides(shape.len());
        let storage = left.binary_broadcast(
            &right,
            operation,
            BroadcastLayout {
                shape: &shape,
                strides: &strides,
                left_strides: &left_strides,
                right_strides: &right_strides,
                len,
            },
        )?;
        Ok(Self {
            storage,
            shape,
            strides,
        })
    }

    fn broadcast_strides(&self, rank: usize) -> Vec<usize> {
        let mut strides = vec![0; rank - self.ndim()];
        strides.extend(
            self.shape
                .iter()
                .zip(&self.strides)
                .map(|(&dimension, &stride)| if dimension == 1 { 0 } else { stride }),
        );
        strides
    }

    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Add)
    }

    pub fn sub(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Sub)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Mul)
    }

    /// Return the true quotient; integer and bool inputs are divided in float32.
    pub fn div(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Div)
    }

    /// Return the NaN-propagating elementwise maximum of two broadcast-compatible tensors.
    pub fn maximum(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Maximum)
    }

    /// Return the NaN-propagating elementwise minimum of two broadcast-compatible tensors.
    pub fn minimum(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Minimum)
    }

    /// The zero-dimensional operand that gives `scalar` its PyTorch promotion behavior.
    fn scalar_operand(&self, scalar: Scalar) -> Result<Self, TensorError> {
        let (operand, scalar_category) = match scalar {
            // A bool never outranks a tensor; keeping it bool preserves the
            // bool-subtraction errors, and zero-dimensional bool never widens.
            Scalar::Bool(value) => return Self::from_vec(vec![value], Vec::new()),
            Scalar::Int(value) => (Self::from_vec(vec![value], Vec::new())?, 1),
            Scalar::Float(value) => (Self::from_vec(vec![value], Vec::new())?, 2),
        };
        let dtype = if scalar_category <= category(self.dtype()) {
            self.dtype()
        } else if scalar_category == 1 {
            DType::Int64
        } else {
            DType::Float32
        };
        operand.to(dtype)
    }

    fn binary_scalar(
        &self,
        scalar: Scalar,
        operation: BinaryOp,
        reversed: bool,
    ) -> Result<Self, TensorError> {
        let operand = self.scalar_operand(scalar)?;
        if reversed {
            operand.binary(self, operation)
        } else {
            self.binary(&operand, operation)
        }
    }

    /// `self + scalar` with PyTorch's wrapped-number type promotion.
    pub fn add_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::Add, false)
    }

    /// `self - scalar`.
    pub fn sub_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::Sub, false)
    }

    /// `scalar - self`.
    pub fn rsub_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::Sub, true)
    }

    /// `self * scalar`.
    pub fn mul_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::Mul, false)
    }

    /// `self / scalar` (true division).
    pub fn div_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::Div, false)
    }

    /// `scalar / self`, computed like PyTorch's `Tensor.__rtruediv__` as
    /// `self.reciprocal() * scalar`. That rounds twice, so it can differ by one
    /// ulp from the correctly rounded quotient that `torch.div(scalar, self)` gives.
    pub fn rdiv_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(Scalar::Int(1), BinaryOp::Div, true)?
            .mul_scalar(scalar)
    }

    pub fn __add__(&self, other: &Self) -> Result<Self, TensorError> {
        self.add(other)
    }

    pub fn __sub__(&self, other: &Self) -> Result<Self, TensorError> {
        self.sub(other)
    }

    pub fn __mul__(&self, other: &Self) -> Result<Self, TensorError> {
        self.mul(other)
    }

    pub fn __truediv__(&self, other: &Self) -> Result<Self, TensorError> {
        self.div(other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ew_add, ew_mul, ew_sub};

    #[test]
    fn test_compute_strides() {
        assert_eq!(compute_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
        assert_eq!(compute_strides(&[5]).unwrap(), vec![1]);
        assert_eq!(compute_strides(&[]).unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn test_elementwise_ops() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert_eq!(ew_add(&a, &b), vec![5.0, 7.0, 9.0]);
        assert_eq!(ew_sub(&b, &a), vec![3.0, 3.0, 3.0]);
        assert_eq!(ew_mul(&a, &b), vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_shape_mismatch() {
        assert!(check_same_shape(&[2, 2], &[2, 3]).is_err());
        assert!(check_same_shape(&[2, 2], &[2, 2]).is_ok());
    }

    #[test]
    fn test_empty_and_scalar() {
        let empty = Tensor::zeros(vec![2, 0, 3]).unwrap();
        assert_eq!(empty.strides, vec![3, 3, 1]);
        assert_eq!(empty.numel(), 0);
        assert_eq!(empty.ndim(), 3);
        let scalar = Tensor::ones(vec![]).unwrap();
        assert_eq!(scalar.strides, vec![]);
        assert_eq!(scalar.numel(), 1);
        assert_eq!(scalar.ndim(), 0);
        assert_eq!(scalar.device(), Device::Cpu);
        assert_eq!(scalar.cpu_data().unwrap(), &[1.0]);
        assert_eq!(empty.add(&scalar).unwrap().shape, vec![2, 0, 3]);
    }

    #[test]
    fn test_shape_validation() {
        assert!(Tensor::new(vec![1.0], vec![2]).is_err());
        assert!(Tensor::new(vec![], vec![usize::MAX, 2]).is_err());
        assert!(Tensor::zeros(vec![usize::MAX, 2]).is_err());
        assert!(Tensor::ones(vec![usize::MAX, 2]).is_err());
        assert!(Tensor::zeros(vec![isize::MAX as usize]).is_err());
        let mut corrupt = Tensor::ones(vec![2]).unwrap();
        corrupt.shape = vec![3];
        let valid = Tensor::ones(vec![2]).unwrap();
        assert!(valid.add(&corrupt).is_err());
        assert!(corrupt.sub(&valid).is_err());
        assert!(corrupt.mul(&valid).is_err());
    }

    #[test]
    fn test_broadcast_and_operand_order() {
        let a = Tensor::new(vec![1.0, 2.0], vec![2, 1]).unwrap();
        let b = Tensor::new(vec![3.0, 4.0, 5.0], vec![3]).unwrap();
        let sum = a.add(&b).unwrap();
        assert_eq!(sum.shape, vec![2, 3]);
        assert_eq!(sum.strides, vec![3, 1]);
        assert_eq!(sum.cpu_data().unwrap(), &[4.0, 5.0, 6.0, 5.0, 6.0, 7.0]);
        assert_eq!(
            a.sub(&b).unwrap().cpu_data().unwrap(),
            &[-2.0, -3.0, -4.0, -1.0, -2.0, -3.0]
        );
        assert_eq!(
            a.mul(&b).unwrap().cpu_data().unwrap(),
            &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
        );
        assert!(Tensor::ones(vec![2, 2]).unwrap().add(&b).is_err());
    }
}
