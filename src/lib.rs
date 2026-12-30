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

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

mod attention;
mod autograd;
mod backend;
mod complex;
mod conv;
mod eig;
mod fft;
mod half;
mod higher;
mod linalg;
mod losses;
#[cfg(feature = "python")]
mod memory;
mod nn;
mod optim;
mod order;
#[cfg_attr(target_os = "macos", allow(dead_code))]
mod products;
mod random;
mod safetensors;
mod sparse;
mod special;
mod threads;
mod vecmath;
pub use attention::scaled_dot_product_attention;
use autograd::Rule;
pub use autograd::no_grad;
use backend::{
    Activation, BinaryOp, BroadcastLayout, Change, ReduceOp, SharedStorage, Storage, UnaryOp,
    reserve,
};
pub use backend::{Comparison, DType, Device, Element, default_dtype, set_default_dtype};
pub use complex::{Complex, Complex32, Complex64, Complex128};
pub use conv::{
    Conv2d, ConvOptions, ConvTransposeOptions, Interpolation, Padding, adaptive_avg_pool2d,
    avg_pool2d, conv_transpose2d, conv2d, conv2d_with, interpolate2d, max_pool2d,
};
pub use half::{Bf16, F16};
pub use linalg::MatrixOperation;
pub use losses::Reduction;
pub use nn::{
    Embedding, LayerNorm, Linear, RunningStatistics, batch_norm, embedding, group_norm, layer_norm,
    linear,
};
pub use optim::{Adam, AdamOptions, Optimizer, Sgd, SgdOptions};
pub use random::{Draw, manual_seed};
pub use safetensors::{load_safetensors, save_safetensors};
pub use sparse::Layout;
pub use special::{Accumulation, Special, SpecialPair};
use threads::{collect_rows, for_matrices, for_rows, no_output};
pub use threads::{get_num_threads, set_num_threads};

#[cfg(feature = "python")]
#[global_allocator]
static MEMORY: memory::Recycler = memory::Recycler::new();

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

/// Wrap a possibly negative dim into `0..bound`, with PyTorch's out-of-range message.
/// Zero-dimensional tensors use a bound of 1, accepting dim 0 and -1.
fn wrap_dim(dim: isize, bound: usize) -> Result<usize, TensorError> {
    let bound = bound as isize;
    if dim < -bound || dim >= bound {
        return Err(TensorError(format!(
            "Dimension out of range (expected to be in range of [{}, {}], but got {dim})",
            -bound,
            bound - 1
        )));
    }
    Ok(if dim < 0 { dim + bound } else { dim } as usize)
}

/// Flat storage offsets of every coordinate over `axes` (size, stride), in row-major order.
fn axis_offsets(axes: &[(usize, usize)]) -> Result<Vec<usize>, TensorError> {
    // Checked first: the dimensions before an empty one may be huge.
    if axes.iter().any(|&(size, _)| size == 0) {
        return Ok(Vec::new());
    }
    let mut offsets = vec![0];
    for &(size, stride) in axes {
        let mut next = reserve(offsets.len().saturating_mul(size))?;
        for base in offsets {
            next.extend((0..size).map(|index| base + index * stride));
        }
        offsets = next;
    }
    Ok(offsets)
}

/// The positions of `true`.
fn positions_of(flags: &[bool]) -> Result<Vec<i64>, TensorError> {
    /// How many flags are worth a thread.
    const PART: usize = 32_768;
    /// Without branches, which are slow if they follow no pattern.
    fn positions_in(flags: &[bool], first: i64) -> Result<Vec<i64>, TensorError> {
        // One more, because each position is written before it is known whether it counts.
        let count = flags.iter().filter(|&&keep| keep).count();
        let mut positions = reserve(count + 1)?;
        positions.resize(count + 1, 0);
        let mut found = 0;
        for (position, &keep) in (first..).zip(flags) {
            positions[found] = position;
            found += usize::from(keep);
        }
        positions.truncate(count);
        Ok(positions)
    }
    if flags.len() <= PART {
        return positions_in(flags, 0);
    }
    let mut parts = vec![Vec::new(); flags.len().div_ceil(PART)];
    for_matrices((&mut parts, 1), no_output(), 1, |index, part, _| {
        let first = index * PART;
        let flags = &flags[first..flags.len().min(first + PART)];
        part[0] = positions_in(flags, first as i64)?;
        Ok(())
    })?;
    let mut positions = reserve(parts.iter().map(Vec::len).sum())?;
    parts
        .iter()
        .for_each(|part| positions.extend_from_slice(part));
    Ok(positions)
}

/// Strides that broadcast a tensor of `shape` and `strides` to `rank` dimensions.
fn broadcast_strides(shape: &[usize], strides: &[usize], rank: usize) -> Vec<usize> {
    let mut aligned = vec![0; rank - shape.len()];
    aligned.extend(
        shape
            .iter()
            .zip(strides)
            .map(|(&dimension, &stride)| if dimension == 1 { 0 } else { stride }),
    );
    aligned
}

/// The C++ scalar type name PyTorch uses in kernel error messages.
fn torch_type_name(dtype: DType) -> &'static str {
    dtype.torch_name()
}

/// Kind used by PyTorch type promotion: bool < integer < floating point < complex.
fn category(dtype: DType) -> u8 {
    match dtype {
        DType::Bool => 0,
        dtype if dtype.is_float() => 2,
        dtype if dtype.is_complex() => 3,
        _ => 1,
    }
}

/// `torch.promote_types`: the smallest dtype that both fit in.
pub fn promote_types(a: DType, b: DType) -> Result<DType, TensorError> {
    use DType::*;
    if a == b {
        return Ok(a);
    }
    // The dtypes are listed from the smallest to the largest one.
    let (low, high) = if (a as u8) < b as u8 { (a, b) } else { (b, a) };
    match (low, high) {
        _ if category(high) == 1 && (low.is_barebones() || high.is_barebones()) => {
            Err(TensorError(format!(
                "Promotion for uint16, uint32, uint64 types is not supported, attempted to \
                 promote {} and {}",
                a.torch_name(),
                b.torch_name()
            )))
        }
        // The parts must hold the numbers of both.
        _ if high.is_complex() && category(low) >= 2 => Ok(promote_types(low.real(), high.real())?
            .complex()
            .unwrap_or(high)),
        (UInt8, Int8) => Ok(Int16),
        (Float16, BFloat16) => Ok(Float32),
        _ => Ok(high),
    }
}

/// The dtype of a calculation with `dtype` and an operand of a `higher` category that has no
/// dimensions, so that it does not decide the size of floats.
fn widened_by(dtype: DType, higher: DType) -> Result<DType, TensorError> {
    match dtype.complex() {
        Some(complex) if higher.is_complex() => Ok(complex),
        _ => promote_types(dtype, higher),
    }
}

/// `torch.result_type` for two tensors. A zero-dimensional operand decides
/// the dtype only when its category is higher than the dimensioned operand's.
fn result_type(left: &Tensor, right: &Tensor) -> Result<DType, TensorError> {
    let (a, b) = (left.dtype(), right.dtype());
    match (left.ndim() == 0, right.ndim() == 0) {
        (false, true) if category(b) <= category(a) => Ok(a),
        (true, false) if category(a) <= category(b) => Ok(b),
        (false, true) => widened_by(a, b),
        (true, false) => widened_by(b, a),
        _ => promote_types(a, b),
    }
}

/// `torch.result_type` for any number of tensors: the widest dimensioned dtype,
/// unless a zero-dimensional operand has a higher category.
fn result_type_many(tensors: &[&Tensor]) -> Result<DType, TensorError> {
    let widest = |zero_dim: bool| {
        let mut dtypes = tensors
            .iter()
            .filter(|tensor| (tensor.ndim() == 0) == zero_dim)
            .map(|tensor| tensor.dtype());
        let first = dtypes.next();
        first
            .map(|first| dtypes.try_fold(first, promote_types))
            .transpose()
    };
    Ok(match (widest(false)?, widest(true)?) {
        (Some(dimensioned), Some(zero)) if category(zero) > category(dimensioned) => {
            match dimensioned.complex() {
                Some(complex) if zero.is_complex() => complex,
                _ => zero,
            }
        }
        (Some(dimensioned), _) => dimensioned,
        (None, Some(zero)) => zero,
        (None, None) => default_dtype(),
    })
}

/// The dtype after combining `dtype` with a wrapped number of `scalar`'s kind.
fn scalar_promoted(dtype: DType, scalar: Scalar) -> DType {
    let scalar_category = match scalar {
        Scalar::Bool(_) => 0,
        Scalar::Int(_) => 1,
        Scalar::Float(_) => 2,
        Scalar::Complex(_) => 3,
    };
    match scalar_category {
        c if c <= category(dtype) => dtype,
        1 => DType::Int64,
        2 => default_dtype(),
        _ => dtype
            .complex()
            .or(default_dtype().complex())
            .unwrap_or(dtype),
    }
}

/// For operations that compare complex numbers.
fn no_order(operation: &str, dtype: DType) -> TensorError {
    barebones(&format!("{operation}_cpu"), dtype)
}

fn barebones(operation: &str, dtype: DType) -> TensorError {
    TensorError(format!(
        "\"{}\" not implemented for '{}'",
        operation.to_lowercase(),
        dtype.torch_name()
    ))
}

/// A plain number as a zero-dimensional tensor of `dtype`.
fn scalar_tensor(scalar: Scalar, dtype: DType) -> Result<Tensor, TensorError> {
    match scalar {
        Scalar::Bool(value) => Tensor::from_vec(vec![value], Vec::new()),
        Scalar::Int(value) => Tensor::from_vec(vec![value], Vec::new()),
        Scalar::Float(value) => Tensor::from_vec(vec![value], Vec::new()),
        Scalar::Complex(value) => Tensor::from_vec(vec![value], Vec::new()),
    }?
    .to(dtype)
}

/// `scalar_tensor` for `where`, `clamp` and assignment, which reject numbers beyond the
/// dtype's range (arithmetic rounds them to infinity, or wraps them, instead).
fn checked_scalar_tensor(scalar: Scalar, dtype: DType) -> Result<Tensor, TensorError> {
    use DType::*;
    let too_large = |name: &str| {
        Err(TensorError(format!(
            "value cannot be converted to type {name} without overflow"
        )))
    };
    let value = match scalar {
        Scalar::Bool(_) => return scalar_tensor(scalar, dtype),
        Scalar::Int(value) => value as f64,
        Scalar::Float(value) => value,
        Scalar::Complex(value) if dtype.is_complex() => {
            for part in [value.re, value.im] {
                checked_scalar_tensor(Scalar::Float(part), dtype.real())?;
            }
            return scalar_tensor(scalar, dtype);
        }
        Scalar::Complex(value) if value.im == 0.0 => {
            return checked_scalar_tensor(Scalar::Float(value.re), dtype);
        }
        Scalar::Complex(_) => return too_large(&dtype.name().replace("32", "")),
    };
    // The name in C++, the largest number and the smallest one.
    let (name, max, min): (_, i128, i128) = match dtype {
        Complex32 | Complex64 | Complex128 => {
            checked_scalar_tensor(scalar, dtype.real())?;
            return scalar_tensor(scalar, dtype);
        }
        Bool | Float64 => return scalar_tensor(scalar, dtype),
        Float16 | BFloat16 | Float32 => {
            let (name, max) = match dtype {
                Float16 => ("at::Half", 65504.0),
                BFloat16 => ("c10::BFloat16", f32::from_bits(0x7f7f_0000)),
                _ => ("float", f32::MAX),
            };
            if value.is_finite() && value.abs() > f64::from(max) {
                return too_large(name);
            }
            return scalar_tensor(scalar, dtype);
        }
        UInt8 => ("uint8_t", u8::MAX.into(), 0),
        Int8 => ("int8_t", i8::MAX.into(), i8::MIN.into()),
        Int16 => ("int16_t", i16::MAX.into(), i16::MIN.into()),
        Int32 => ("int", i32::MAX.into(), i32::MIN.into()),
        Int64 => ("int64_t", i64::MAX.into(), i64::MIN.into()),
        UInt16 => ("uint16_t", u16::MAX.into(), 0),
        UInt32 => ("uint32_t", u32::MAX.into(), 0),
        UInt64 => ("uint64_t", u64::MAX.into(), 0),
    };
    let overflows = match scalar {
        // Like PyTorch, the unsigned dtypes also wrap a number that is just negative.
        Scalar::Int(value) => {
            let min = if min == 0 { -max } else { min };
            !(min..=max).contains(&value.into())
        }
        _ => !(min as f64..=max as f64).contains(&value),
    };
    if overflows {
        return too_large(name);
    }
    scalar_tensor(scalar, dtype)
}

/// A plain number operand, like a Python `bool`, `int` or `float` in PyTorch.
///
/// As a PyTorch "wrapped number" it never widens a tensor of the same or a
/// higher category (bool < integer < floating point < complex); when it outranks the
/// tensor, the result takes that category's default dtype (int64 or `default_dtype`). A complex
/// number keeps the size of the floats in a tensor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scalar {
    Bool(bool),
    Int(i64),
    Float(f64),
    Complex(Complex128),
}

impl Scalar {
    /// The real number, or an error for a complex one.
    fn real(self) -> Result<f64, TensorError> {
        match self {
            Self::Bool(value) => Ok(f64::from(u8::from(value))),
            Self::Int(value) => Ok(value as f64),
            Self::Float(value) => Ok(value),
            Self::Complex(_) => Err(TensorError(
                "value cannot be converted to type double without overflow".into(),
            )),
        }
    }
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

impl From<Complex128> for Scalar {
    fn from(value: Complex128) -> Self {
        Self::Complex(value)
    }
}

impl From<f64> for Scalar {
    fn from(value: f64) -> Self {
        Self::Float(value)
    }
}

/// One item of an index, like the items of Python's `t[...]`.
#[derive(Clone, Copy, Debug)]
pub enum TensorIndex<'a> {
    /// An integer: selects one position and removes the dimension; negative counts from the end.
    Select(isize),
    /// `start:stop:step` with Python's clamping; `step` must be positive.
    Slice {
        start: Option<isize>,
        stop: Option<isize>,
        step: isize,
    },
    /// `None`: inserts a size-1 dimension.
    NewAxis,
    /// A Python bool: `true` inserts a size-1 dimension, `false` a size-0 one.
    Bool(bool),
    /// `...`: as many full slices as the other items leave.
    Ellipsis,
    /// An int64 tensor of positions in one dimension, or a bool mask over as many
    /// dimensions as it has. Several of these broadcast together.
    Tensor(&'a Tensor),
}

/// How an assignment treats a value whose dtype differs from the destination's.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ValueRule {
    /// Basic indexing converts the value.
    Convert,
    /// A single mask converts a one-element value, if it is in range.
    Mask,
    /// Other index tensors reject it.
    Match,
}

/// The elements an index selects.
enum IndexTarget {
    /// Basic indexing: a view that shares the tensor's storage.
    View(Tensor),
    /// Index tensors: storage offsets in row-major order of `shape`.
    Elements {
        offsets: Vec<usize>,
        shape: Vec<usize>,
        rule: ValueRule,
    },
}

#[cfg(feature = "python")]
impl IndexTarget {
    /// Whether these are elements of `other` too, a tensor with the same storage.
    fn touches(&self, other: &Tensor) -> Result<bool, TensorError> {
        let positions = |view: &Tensor| -> Result<Vec<usize>, TensorError> {
            let axes: Vec<_> = view
                .shape
                .iter()
                .copied()
                .zip(view.strides.iter().copied())
                .collect();
            let offsets = axis_offsets(&axes)?;
            Ok(offsets
                .into_iter()
                .map(|offset| offset + view.offset)
                .collect())
        };
        let mut written = match self {
            Self::View(view) => positions(view)?,
            Self::Elements { offsets, .. } => offsets.clone(),
        };
        written.sort_unstable();
        Ok(positions(other)?
            .iter()
            .any(|offset| written.binary_search(offset).is_ok()))
    }
}

/// One index tensor while an index is resolved: positions along the view dimension `dim`.
struct IndexPositions {
    dim: usize,
    positions: Vec<i64>,
    shape: Vec<usize>,
}

/// Python's slice clamping for a positive step: the first position and the length.
fn slice_range(
    start: Option<isize>,
    stop: Option<isize>,
    step: isize,
    size: usize,
) -> (usize, usize) {
    let size = size as i128;
    let clamp = |value: Option<isize>, default: i128| match value {
        None => default,
        Some(value) => {
            let value = value as i128;
            (if value < 0 { value + size } else { value }).clamp(0, size)
        }
    };
    let (first, end, step) = (clamp(start, 0), clamp(stop, size), step as i128);
    let len = if end > first {
        (end - first + step - 1) / step
    } else {
        0
    };
    (first as usize, len as usize)
}

const OVERLAP: &str = "unsupported operation: some elements of the input tensor and the \
     written-to tensor refer to a single memory location. Please clone() the tensor before \
     performing the operation.";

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

/// Tensor metadata and backend storage, which views share with the tensor they come from.
///
/// Storage is CPU memory of one `DType`; `strides` say how to step through it. Every operation supports
/// every dtype, following PyTorch's type promotion and per-dtype rules.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "rustorch", subclass, dict, weakref)
)]
#[derive(Debug)]
pub struct Tensor {
    storage: SharedStorage,
    /// The storage position of the first element.
    offset: usize,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    /// How to pass gradients on; None if the tensor never required them.
    node: Option<Arc<autograd::Node>>,
}

/// Copies the data: changing the clone never changes the original.
impl Clone for Tensor {
    fn clone(&self) -> Self {
        if let Some(Ok(copy)) = self.with_values(|values| Ok(values.clone())) {
            return copy;
        }
        let copy = || -> Result<Self, TensorError> {
            Self {
                storage: Storage::take(self.dense()?)?.into(),
                offset: 0,
                node: None,
                shape: self.shape.clone(),
                strides: layout(&self.shape)?.1,
            }
            .recorded(&[self], |_| Ok(Rule::Copy))
        };
        // Metadata that a caller made invalid stays invalid in the clone.
        copy().unwrap_or_else(|_| Self {
            storage: Storage::clone(&self.storage.read()).into(),
            ..self.detach()
        })
    }
}

impl Tensor {
    /// Create a float32 tensor from row-major values.
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::from_vec(data, shape)
    }

    /// Create a tensor whose dtype follows the element type, such as `bool`, `i64` or `f32`.
    pub fn from_vec<T: Element>(data: Vec<T>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let (expected_len, strides) = layout(&shape)?;
        if data.len() != expected_len {
            return Err(TensorError(format!(
                "Data length ({}) does not match shape element count ({expected_len})",
                data.len()
            )));
        }
        Ok(Self {
            storage: Storage::from_host(data, Device::Cpu).into(),
            offset: 0,
            node: None,
            shape,
            strides,
        })
    }

    pub fn zeros(shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::zeros_dtype(shape, default_dtype())
    }

    pub fn ones(shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::ones_dtype(shape, default_dtype())
    }

    pub fn zeros_dtype(shape: Vec<usize>, dtype: DType) -> Result<Self, TensorError> {
        let (len, strides) = layout(&shape)?;
        Ok(Self {
            storage: Storage::zeros(Device::Cpu, len, dtype)?.into(),
            offset: 0,
            node: None,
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
            _ => Storage::filled(Device::Cpu, len, true)?.cast(dtype),
        }?;
        Ok(Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        })
    }

    /// The numbers from `start` up to but not including `end`, `step` apart, like
    /// `torch.arange`. Without a `dtype` they have the default one if any argument is a float, else int64.
    pub fn arange(
        start: impl Into<Scalar>,
        end: impl Into<Scalar>,
        step: impl Into<Scalar>,
        dtype: Option<DType>,
    ) -> Result<Self, TensorError> {
        let arguments = [start.into(), end.into(), step.into()];
        let float = |scalar: &Scalar| matches!(scalar, Scalar::Float(_));
        let dtype = dtype.unwrap_or(if arguments.iter().any(float) {
            default_dtype()
        } else {
            DType::Int64
        });
        // PyTorch checks the range before it converts the numbers to the dtype.
        let [start, end, step] = arguments;
        let [start, end, step] = [start.real()?, end.real()?, step.real()?];
        if step == 0.0 || step.is_nan() {
            return Err(TensorError("step must be nonzero".into()));
        }
        if !start.is_finite() || !end.is_finite() {
            return Err(TensorError(format!("unsupported range: {start} -> {end}")));
        }
        let wrong_way =
            || TensorError("upper bound and lower bound inconsistent with step sign".to_string());
        if (step > 0.0 && end < start) || (step < 0.0 && end > start) {
            return Err(wrong_way());
        }
        // Checks the size before allocating.
        fn collect<T: Element>(
            count: usize,
            value: impl Fn(usize) -> T,
        ) -> Result<Tensor, TensorError> {
            layout(&[count])?;
            let mut data = reserve(count)?;
            data.extend((0..count).map(value));
            Tensor::from_vec(data, vec![count])
        }
        let count = ((end - start) / step).ceil() as usize; // Saturates.
        match dtype {
            DType::Bool | DType::Complex32 | DType::Complex64 | DType::Complex128 => {
                Err(TensorError(format!(
                    "\"arange_cpu\" not implemented for '{}'",
                    dtype.torch_name()
                )))
            }
            DType::Float32 => collect(count, |index| (start + step * index as f64) as f32),
            DType::Float64 => collect(count, |index| start + step * index as f64),
            DType::Float16 | DType::BFloat16 => {
                collect(count, |index| (start + step * index as f64) as f32)?.to(dtype)
            }
            // The smaller dtypes wrap.
            _ if dtype != DType::Int64 => {
                let integer = |value: f64| value.trunc() as i64;
                let (start, step) = (integer(start), integer(step));
                let value = |index: usize| start.wrapping_add(step.wrapping_mul(index as i64));
                collect(count, value)?.to(dtype)
            }
            _ => {
                let mut values = [0; 3];
                for (value, argument) in values.iter_mut().zip(arguments) {
                    let tensor = checked_scalar_tensor(argument, DType::Int64)?;
                    if let Scalar::Int(integer) = tensor.item()? {
                        *value = i128::from(integer);
                    }
                }
                let [start, end, step] = values;
                if step == 0 {
                    return Err(TensorError("step must be nonzero".into()));
                }
                // The floats above may have rounded a difference away.
                if (step > 0 && end < start) || (step < 0 && end > start) {
                    return Err(wrong_way());
                }
                let count = (end - start).unsigned_abs().div_ceil(step.unsigned_abs());
                let count = usize::try_from(count).unwrap_or(usize::MAX);
                // Every value lies between start and end, so it fits.
                collect(count, |index| (start + index as i128 * step) as i64)
            }
        }
    }

    /// The backend device that owns the tensor storage.
    pub fn device(&self) -> Device {
        self.storage.read().device()
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    /// Copy out float32 data in row-major order, only when it resides in host CPU storage.
    pub fn cpu_data(&self) -> Option<Vec<f32>> {
        self.cpu_values()
    }

    /// Copy out host CPU data in row-major order when the tensor's dtype matches `T`.
    pub fn cpu_values<T: Element>(&self) -> Option<Vec<T>> {
        self.dense().ok()?.cpu_values().map(<[T]>::to_vec)
    }

    /// Convert to `dtype` with PyTorch CPU casting rules.
    ///
    /// Like `torch.Tensor.to`, converting to the same dtype shares the data instead of
    /// copying it. Float-to-int64 conversion of NaN, infinities and out-of-range values is
    /// undefined in PyTorch; here it saturates and NaN becomes 0. Complex numbers do not become
    /// real ones, except for bool: take their `real` part instead.
    pub fn to(&self, dtype: DType) -> Result<Self, TensorError> {
        if self.dtype() != dtype
            && let Some(result) = self.with_values(|values| values.to(dtype))
        {
            return result;
        }
        if self.is_sparse() {
            return Ok(self.alias());
        }
        self.validate()?;
        if self.dtype() == dtype {
            return Ok(self.alias());
        }
        let result = Self {
            storage: self.dense()?.cast(dtype)?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        };
        if category(dtype) < 2 {
            return Ok(result); // Integers and bools have no gradients.
        }
        result.recorded(&[self], |_| Ok(Rule::Copy))
    }

    /// Whether the tensors use the same memory, so that writing to one can change the other.
    pub fn shares_storage(&self, other: &Self) -> bool {
        self.storage.is_same(&other.storage)
    }

    pub fn numel(&self) -> usize {
        self.shape
            .iter()
            .fold(1, |len: usize, &size| len.saturating_mul(size))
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
            self.dense()
                .map_or_else(|error| error.to_string(), |storage| storage.preview()),
            self.shape,
            self.strides
        )
    }

    /// Another tensor over the same storage; writes to one are visible in the other.
    fn view_of(&self, offset: usize, shape: Vec<usize>, strides: Vec<usize>) -> Self {
        Self {
            storage: self.storage.clone(),
            offset,
            node: None,
            shape,
            strides,
        }
    }

    /// The same tensor again, including its gradient.
    fn alias(&self) -> Self {
        Self {
            node: self.node.clone(),
            ..self.view_of(self.offset, self.shape.clone(), self.strides.clone())
        }
    }

    /// The current values as a contiguous tensor that later writes do not change. The data
    /// is copied only when it has to be, or when either tensor is written to.
    fn snapshot(&self) -> Result<Self, TensorError> {
        if let Some(copy) = self.with_values(Self::snapshot) {
            return copy;
        }
        Ok(Self {
            storage: self.dense()?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        })
    }

    /// Whether the elements lie next to each other in row-major order.
    pub fn is_contiguous(&self) -> bool {
        let mut expected = 1usize;
        self.numel() == 0
            || self
                .shape
                .iter()
                .zip(&self.strides)
                .rev()
                .all(|(&size, &stride)| {
                    let matches = size == 1 || stride == expected;
                    expected = expected.saturating_mul(size);
                    matches
                })
    }

    /// The tensor itself (sharing its data) if it is contiguous, otherwise a contiguous copy.
    pub fn contiguous(&self) -> Result<Self, TensorError> {
        self.validate()?;
        if self.is_contiguous() {
            return Ok(self.alias());
        }
        Ok(self.clone())
    }

    // The original Rust API exposes shape and strides publicly. Validate them before
    // indexing storage: every element must be inside it, and no two may share a position.
    fn validate(&self) -> Result<(), TensorError> {
        if self.is_sparse() {
            return Err(TensorError(
                "this function does not support sparse tensors. Use to_dense() first".into(),
            ));
        }
        let (len, dense) = layout(&self.shape)?;
        let fits = |extent: usize| {
            self.offset
                .checked_add(extent)
                .is_some_and(|end| end <= self.storage.len())
        };
        if self.strides == dense && fits(len) {
            return Ok(());
        }
        // One number for all elements, which only `backward` uses, and only for reading.
        let mut steps = self.strides.iter().zip(&self.shape);
        let still = steps.all(|(&stride, &size)| stride == 0 || size == 1);
        if self.strides.len() == self.ndim() && still && fits(1) {
            return Ok(());
        }
        let mut axes: Vec<(usize, usize)> = self
            .strides
            .iter()
            .copied()
            .zip(self.shape.iter().copied())
            .filter(|&(_, size)| size != 1)
            .collect();
        axes.sort_unstable();
        let mut extent = Some(1usize);
        for &(stride, size) in &axes {
            extent = extent
                .filter(|&extent| stride >= extent.max(1))
                .and_then(|extent| {
                    stride
                        .checked_mul(size.saturating_sub(1))?
                        .checked_add(extent)
                });
        }
        let valid = if len == 0 {
            axes.iter().all(|&(stride, _)| stride > 0)
        } else {
            extent.is_some_and(fits)
        };
        if self.strides.len() != self.ndim() || !valid {
            return Err(TensorError("Inconsistent tensor storage or strides".into()));
        }
        Ok(())
    }

    /// The elements in row-major order, shared if the storage already holds exactly those.
    fn dense(&self) -> Result<Arc<Storage>, TensorError> {
        self.validate()?;
        let (storage, len) = (self.storage.read(), self.numel());
        if self.is_contiguous() {
            if len == storage.len() {
                return Ok(storage);
            }
            // An empty view may start past the end of the storage.
            let start = if len == 0 { 0 } else { self.offset };
            return Ok(Arc::new(storage.slice(start, len)?));
        }
        // shortcut: strided tensors are copied before any math; add strided kernels if math on
        // transposed or stepped tensors must be fast.
        let copy = storage.gather_view(self.offset, &self.shape, &self.strides)?;
        Ok(Arc::new(copy))
    }

    /// `dense()` converted to `dtype`.
    fn storage_as(&self, dtype: DType) -> Result<Arc<Storage>, TensorError> {
        let storage = self.dense()?;
        if self.dtype() == dtype {
            Ok(storage)
        } else {
            Ok(Arc::new(storage.cast(dtype)?))
        }
    }

    /// Whether PyTorch refuses to write to `self` while reading `other`: they share some
    /// elements but are not the same view. Like PyTorch, only tensors without gaps are checked.
    fn partially_overlaps(&self, other: &Self) -> bool {
        // The storage range of a tensor that fills it completely, in any dimension order.
        let range = |tensor: &Self| {
            let mut axes: Vec<_> = tensor.strides.iter().zip(&tensor.shape).collect();
            axes.retain(|&(_, &size)| size != 1);
            axes.sort_unstable();
            let mut expected = 1;
            axes.iter()
                .all(|&(&stride, &size)| {
                    let matches = stride == expected;
                    expected *= size;
                    matches
                })
                .then(|| {
                    // In bytes, because one may be the real parts of the other.
                    let size = tensor.dtype().size();
                    size * tensor.offset..size * (tensor.offset + tensor.numel())
                })
        };
        if !self.shares_storage(other) || self.numel() == 0 || other.numel() == 0 {
            return false;
        }
        match (range(self), range(other)) {
            (Some(a), Some(b)) if a == b => self.strides != other.strides,
            (Some(a), Some(b)) => a.start < b.end && b.start < a.end,
            _ => false,
        }
    }

    /// Change every element for a step of an optimizer, in place if possible.
    fn change(&self, first: &Self, second: &Self, change: Change) -> Result<(), TensorError> {
        if self.dtype().is_complex() {
            // The parts of complex numbers are parameters of their own.
            let [this, first, second] = [self, first, second].map(|x| x.alias().view_as_real());
            return this?.change(&first?, &second?, change);
        }
        self.validate()?;
        let (first, second) = (first.dense()?, second.dense()?);
        if self.owns_all(self.dtype()) {
            return self
                .storage
                .write(|storage| storage.change(&first, &second, change));
        }
        let result = self.snapshot()?;
        result
            .storage
            .write(|storage| storage.change(&first, &second, change))?;
        self.assign(&IndexTarget::View(self.alias()), &result)
    }

    /// Overwrite every element, visibly to all tensors that share the storage.
    /// `result` must be a new tensor of the same shape and dtype.
    fn overwrite(&self, result: Self) -> Result<(), TensorError> {
        self.validate()?;
        if self.owns_all(self.dtype()) {
            let data = result.dense()?;
            drop(result);
            self.storage.replace(Storage::take(data)?);
            return Ok(());
        }
        self.assign(&IndexTarget::View(self.alias()), &result)
    }

    fn unary(&self, operation: UnaryOp) -> Result<Self, TensorError> {
        self.validate()?;
        let input = match (operation, self.dtype()) {
            (UnaryOp::Neg, DType::Bool) => {
                return Err(TensorError(format!(
                    "Negation, the `-` operator, on a bool tensor is not supported. {BOOL_MASK_HINT}"
                )));
            }
            (UnaryOp::Abs, DType::Bool) => {
                return Err(TensorError("\"abs_cpu\" not implemented for 'Bool'".into()));
            }
            (UnaryOp::BitNot, dtype) if category(dtype) >= 2 => {
                return Err(TensorError(format!(
                    "\"bitwise_not_cpu\" not implemented for '{}'",
                    torch_type_name(dtype)
                )));
            }
            (UnaryOp::Relu, DType::Bool) => {
                return Err(TensorError("Boolean inputs not supported for relu".into()));
            }
            // torch.square computes pow(x, 2), which promotes bool to int64.
            (UnaryOp::Square, DType::Bool) => self.storage_as(DType::Int64)?,
            // Floating-point functions compute integer and bool input in the default dtype.
            (
                UnaryOp::Exp
                | UnaryOp::Log
                | UnaryOp::Sqrt
                | UnaryOp::Sigmoid
                | UnaryOp::Tanh
                | UnaryOp::Erf
                | UnaryOp::Sin
                | UnaryOp::Cos
                | UnaryOp::Tan
                | UnaryOp::Atan
                | UnaryOp::Log1p
                | UnaryOp::Expm1
                | UnaryOp::Log2
                | UnaryOp::Log10,
                dtype,
            ) if category(dtype) < 2 => self.storage_as(default_dtype())?,
            _ => self.storage_as(self.dtype())?,
        };
        Self {
            storage: input.unary(operation)?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        }
        .recorded(&[self], |result| {
            Ok(match operation {
                UnaryOp::Neg => Rule::Neg,
                UnaryOp::Conj => Rule::Conj,
                UnaryOp::Sgn => Rule::Sgn(autograd::save(self)?),
                UnaryOp::Abs if self.dtype().is_complex() => Rule::Size(autograd::save(self)?),
                UnaryOp::Exp | UnaryOp::Sqrt | UnaryOp::Relu | UnaryOp::Sigmoid | UnaryOp::Tanh => {
                    Rule::Unary(operation, autograd::save(result)?)
                }
                _ => Rule::Unary(operation, autograd::save(self)?),
            })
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

    /// The complex numbers mirrored at the real axis, as a copy; real ones stay.
    pub fn conj(&self) -> Result<Self, TensorError> {
        match self.dtype().is_complex() {
            true => self.unary(UnaryOp::Conj),
            false => Ok(self.alias()),
        }
    }

    /// `z / |z|`, and 0 for 0. Only for complex numbers.
    pub fn sgn(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Sgn)
    }

    /// The angles of complex numbers, from -pi to pi.
    pub fn angle(&self) -> Result<Self, TensorError> {
        self.validate()?;
        Self {
            storage: self.dense()?.angles()?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        }
        .recorded(&[self], |_| Ok(Rule::Angle(autograd::save(self)?)))
    }

    /// The real parts, in the same memory. Real tensors stay as they are.
    pub fn real(&self) -> Result<Self, TensorError> {
        match self.dtype().is_complex() {
            true => self.part(0),
            false => Ok(self.alias()),
        }
    }

    /// The imaginary parts, in the same memory. Only for complex numbers.
    pub fn imag(&self) -> Result<Self, TensorError> {
        if !self.dtype().is_complex() {
            return Err(TensorError(
                "imag is not implemented for tensors with non-complex dtypes.".into(),
            ));
        }
        self.part(1)
    }

    fn part(&self, index: usize) -> Result<Self, TensorError> {
        self.validate()?;
        let shape = self.shape.clone();
        self.parts_view(index, shape, |stride| 2 * stride)?
            .recorded(&[self], |_| Ok(Rule::RealPart(index)))
    }

    /// A view of the parts, whose strides count parts.
    fn parts_view(
        &self,
        index: usize,
        shape: Vec<usize>,
        stride: impl Fn(usize) -> usize,
    ) -> Result<Self, TensorError> {
        let parts = self.storage.read_as(self.dtype().real());
        Ok(Self {
            storage: parts.ok_or_else(|| TensorError("the parts do not fit".into()))?,
            offset: 2 * self.offset + index,
            node: None,
            shape,
            strides: self.strides.iter().map(|&step| stride(step)).collect(),
        })
    }

    /// Complex numbers as pairs of real ones in a new last dimension, in the same memory.
    pub fn view_as_real(&self) -> Result<Self, TensorError> {
        self.validate()?;
        if !self.dtype().is_complex() {
            return Err(TensorError(
                "view_as_real is only supported for complex tensors".into(),
            ));
        }
        let shape = [&self.shape[..], &[2]].concat();
        let mut result = self.parts_view(0, shape, |stride| 2 * stride)?;
        result.strides.push(1);
        result.recorded(&[self], |_| Ok(Rule::AsReal))
    }

    /// The reverse of `view_as_real`.
    pub fn view_as_complex(&self) -> Result<Self, TensorError> {
        self.validate()?;
        let dtype = self.dtype();
        let complex = dtype.complex().filter(|complex| complex.real() == dtype);
        let Some(complex) = complex else {
            return Err(TensorError(format!(
                "view_as_complex is only supported for half, float and double tensors, but got a \
                 tensor of scalar type: {}",
                dtype.torch_name()
            )));
        };
        let [ref shape @ .., 2] = self.shape[..] else {
            return Err(TensorError(
                "Tensor must have a last dimension of size 2".into(),
            ));
        };
        let [ref strides @ .., last] = self.strides[..] else {
            return Err(TensorError("Inconsistent tensor storage or strides".into()));
        };
        if last != 1 {
            return Err(TensorError(
                "Tensor must have a last dimension with stride 1".into(),
            ));
        }
        // A dimension with a single position may have any stride.
        let odd = |(&stride, &size): (&usize, &usize)| size > 1 && !stride.is_multiple_of(2);
        if self.numel() > 0 && strides.iter().zip(shape).any(odd) {
            return Err(TensorError(
                "Tensor must have a stride divisible by 2 for all but last dimension".into(),
            ));
        }
        let storage = self.storage.read_as(complex);
        let Some(storage) = storage.filter(|_| self.offset.is_multiple_of(2)) else {
            return Err(TensorError(
                "Tensor must have a storage_offset divisible by 2".into(),
            ));
        };
        Self {
            storage,
            offset: self.offset / 2,
            node: None,
            shape: shape.to_vec(),
            strides: match self.numel() {
                0 => layout(shape)?.1,
                _ => strides.iter().map(|&stride| stride.div_ceil(2)).collect(),
            },
        }
        .recorded(&[self], |_| Ok(Rule::AsComplex))
    }

    /// Complex numbers from their parts, which must have the same dtype and broadcast.
    pub fn complex(re: &Self, im: &Self) -> Result<Self, TensorError> {
        re.validate()?;
        im.validate()?;
        let dtype = re.dtype();
        let complex = dtype.complex().filter(|complex| complex.real() == dtype);
        let Some(complex) = complex.filter(|_| im.dtype() == dtype) else {
            return Err(TensorError(format!(
                "Expected both inputs to be Half, Float or Double tensors of the same dtype but \
                 got {} and {}",
                dtype.torch_name(),
                im.dtype().torch_name()
            )));
        };
        let result = Self::zeros_dtype(broadcast_shape(&re.shape, &im.shape)?, complex)?;
        if result.numel() > 0 {
            for (part, values) in [(result.real()?, re), (result.imag()?, im)] {
                part.assign(&IndexTarget::View(part.alias()), &values.detach())?;
            }
        }
        result.recorded(&[re, im], |_| Ok(Rule::Parts))
    }

    /// `e^x`; integer and bool input gives float32.
    pub fn exp(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Exp)
    }

    /// Natural logarithm (NaN below zero, -inf at ±0); integer and bool input gives float32.
    pub fn log(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Log)
    }

    /// Square root (NaN below zero, -0.0 for -0.0); integer and bool input gives float32.
    pub fn sqrt(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Sqrt)
    }

    /// `max(x, 0)`, keeping NaN and -0.0; bool is rejected.
    pub fn relu(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Relu)
    }

    /// `1 / (1 + e^-x)`; integer and bool input gives float32.
    pub fn sigmoid(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Sigmoid)
    }

    /// Hyperbolic tangent; integer and bool input gives float32.
    pub fn tanh(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Tanh)
    }

    /// The largest integer that is not larger.
    pub fn floor(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Floor)
    }

    /// The smallest integer that is not smaller.
    pub fn ceil(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Ceil)
    }

    /// The nearest integer; halves go to the even one.
    pub fn round(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Round)
    }

    /// The sine.
    pub fn sin(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Sin)
    }

    /// The cosine.
    pub fn cos(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Cos)
    }

    /// The tangent of each element.
    pub fn tan(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Tan)
    }

    /// The inverse tangent of each element.
    pub fn atan(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Atan)
    }

    /// `log(1 + x)`, precise for a small `x`.
    pub fn log1p(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Log1p)
    }

    /// `exp(x) - 1`, precise for a small `x`.
    pub fn expm1(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Expm1)
    }

    /// The logarithm to base 2.
    pub fn log2(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Log2)
    }

    /// The logarithm to base 10.
    pub fn log10(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Log10)
    }

    /// The error function; integer and bool input gives float32.
    pub fn erf(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Erf)
    }

    /// `x` times the probability that a standard normal number is below `x`, like
    /// `torch.nn.functional.gelu`; float dtypes only. `approximate` uses a faster formula with
    /// `tanh`, as GPT-2 does.
    pub fn gelu(&self, approximate: bool) -> Result<Self, TensorError> {
        self.activation("GeluKernelImpl", Activation::Gelu { approximate })
    }

    /// The elements above 0, and the others times `slope`; float dtypes only.
    pub fn leaky_relu(&self, slope: f64) -> Result<Self, TensorError> {
        no_grad(|| self.activation("leaky_relu_cpu", Activation::LeakyRelu(slope)))?
            .recorded(&[self], |_| {
                Ok(Rule::LeakyRelu(slope, autograd::save(self)?))
            })
    }

    /// `x * (x + 3) / 6` between -3 and 3, 0 below and `x` above; float dtypes only.
    pub fn hardswish(&self) -> Result<Self, TensorError> {
        self.activation("hardswish_cpu", Activation::HardSwish)
    }

    fn activation(&self, name: &str, activation: Activation) -> Result<Self, TensorError> {
        self.require_float(name)?;
        let tracked = autograd::tracks(&[self]);
        let (output, slopes) = self.dense()?.activation(activation, tracked)?;
        let new = |storage: Storage| -> Result<Self, TensorError> {
            Ok(Self {
                storage: storage.into(),
                offset: 0,
                node: None,
                shape: self.shape.clone(),
                strides: layout(&self.shape)?.1,
            })
        };
        new(output)?.recorded(&[self], |_| {
            let slopes = slopes.map(new).transpose()?;
            Ok(Rule::Slope(activation, autograd::save_slope(slopes, self)?))
        })
    }

    fn require_float(&self, name: &str) -> Result<(), TensorError> {
        self.validate()?;
        if self.dtype().is_float() {
            return Ok(());
        }
        Err(TensorError(format!(
            "\"{name}\" not implemented for '{}'",
            torch_type_name(self.dtype())
        )))
    }

    /// `e^x` divided by its sum over `dim`; float dtypes only.
    pub fn softmax(&self, dim: isize) -> Result<Self, TensorError> {
        self.softmax_or_log(dim, false)
    }

    /// The logarithm of `softmax`, which stays accurate where `softmax` rounds to 0.
    pub fn log_softmax(&self, dim: isize) -> Result<Self, TensorError> {
        self.softmax_or_log(dim, true)
    }

    fn softmax_or_log(&self, dim: isize, log: bool) -> Result<Self, TensorError> {
        self.validate()?;
        let dim = wrap_dim(dim, self.ndim().max(1))?;
        self.require_float(if log { "log_softmax" } else { "softmax" })?;
        let (len, inner) = match self.shape.get(dim) {
            _ if self.numel() == 0 => (0, 0),
            Some(&len) => (len, self.shape[dim + 1..].iter().product()),
            None => (1, 1),
        };
        Self {
            storage: self.dense()?.softmax(len, inner, log)?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        }
        .recorded(&[self], |result| {
            Ok(Rule::Softmax {
                dim: dim as isize,
                log,
                result: autograd::save(result)?,
            })
        })
    }

    /// `torch.where(condition, input, other)`: `input` where the bool condition holds,
    /// `other` elsewhere, broadcasting all three. `input` and `other` promote together.
    pub fn where_cond(condition: &Self, input: &Self, other: &Self) -> Result<Self, TensorError> {
        condition.validate()?;
        input.validate()?;
        other.validate()?;
        if !matches!(condition.dtype(), DType::Bool | DType::UInt8) {
            return Err(TensorError(format!(
                "where expected condition to be a boolean tensor, but got a tensor with dtype {}",
                torch_type_name(condition.dtype())
            )));
        }
        let dtype = result_type(input, other)?;
        let shape = broadcast_shape(
            &condition.shape,
            &broadcast_shape(&input.shape, &other.shape)?,
        )?;
        let (_, strides) = layout(&shape)?;
        let other_storage = other.storage_as(dtype)?;
        let storage = input.storage_as(dtype)?.where_select(
            &other_storage,
            &*condition.storage_as(DType::Bool)?,
            &shape,
            [
                condition.broadcast_strides(shape.len())?,
                input.broadcast_strides(shape.len())?,
                other.broadcast_strides(shape.len())?,
            ],
        )?;
        Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        }
        .recorded(&[input, other], |_| {
            Ok(Rule::select(
                vec![Some(condition.snapshot()?), Some(condition.bitwise_not()?)],
                None,
            ))
        })
    }

    /// A copy with `value` where the bool `mask` holds, like `torch.Tensor.masked_fill`. The
    /// two shapes broadcast. The number is converted to the tensor's dtype.
    pub fn masked_fill(&self, mask: &Self, value: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.masked_fill_tensor(mask, &checked_scalar_tensor(value.into(), self.dtype())?)
    }

    /// `masked_fill` with a zero-dimensional tensor, which may get a gradient.
    pub fn masked_fill_tensor(&self, mask: &Self, value: &Self) -> Result<Self, TensorError> {
        if value.ndim() != 0 {
            return Err(TensorError(format!(
                "masked_fill only supports a 0-dimensional value tensor, but got tensor with {} \
                 dimension(s).",
                value.ndim()
            )));
        }
        if mask.dtype() != DType::Bool {
            return Err(TensorError(format!(
                "masked_fill only supports boolean masks, but got mask with dtype {}",
                mask.dtype()
            )));
        }
        checked_scalar_tensor(value.item()?, self.dtype())?; // `to` does not check the range.
        Self::where_cond(mask, &value.to(self.dtype())?, self)
    }

    /// The lower triangle of each matrix in the last two dimensions, and zeros above the
    /// `diagonal` (0 is the main one, 1 the one above it), like `torch.tril`.
    pub fn tril(&self, diagonal: isize) -> Result<Self, TensorError> {
        self.triangle("tril", |row, columns| {
            0..row
                .saturating_add(diagonal)
                .saturating_add(1)
                .clamp(0, columns)
        })
    }

    /// The upper triangle, and zeros below the `diagonal`, like `torch.triu`.
    pub fn triu(&self, diagonal: isize) -> Result<Self, TensorError> {
        self.triangle("triu", |row, columns| {
            row.saturating_add(diagonal).clamp(0, columns)..columns
        })
    }

    /// Keep the elements in the columns `keep(row, number of columns)` of each row.
    fn triangle(
        &self,
        name: &str,
        keep: impl Fn(isize, isize) -> Range<isize> + Sync,
    ) -> Result<Self, TensorError> {
        self.validate()?;
        let [.., rows, columns] = self.shape[..] else {
            return Err(TensorError(format!(
                "{name}: input tensor must have at least 2 dimensions"
            )));
        };
        // Without elements, the sizes of a matrix may be huge.
        let (rows, columns) = match self.numel() {
            0 => (1, 1),
            _ => (rows, columns),
        };
        let range = |row: usize| {
            let Range { start, end } = keep((row % rows) as isize, columns as isize);
            start as usize..end as usize
        };
        let mask = || {
            let size = (rows * columns, columns);
            let kept = collect_rows(size, no_output(), 32_768, |first, kept, _| {
                for row in first..first + kept.len() / columns {
                    let range = range(row);
                    kept.extend((0..columns).map(|column| range.contains(&column)));
                }
            })?;
            Self::from_vec(kept, vec![rows, columns])
        };
        // Copying such short rows one by one takes longer than selecting every element.
        if columns < 64 {
            return Self::where_cond(&mask()?, self, &Self::zeros_dtype(vec![], self.dtype())?);
        }
        Self {
            storage: self.dense()?.keep_columns(columns, range)?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        }
        .recorded(&[self], |_| Ok(Rule::select(vec![Some(mask()?)], None)))
    }

    /// Join tensors along the existing dimension `dim`, promoting them to one dtype.
    /// Like PyTorch, tensors of shape `[0]` are skipped but still count for the dtype.
    pub fn cat(tensors: &[&Self], dim: isize) -> Result<Self, TensorError> {
        if tensors.is_empty() {
            return Err(TensorError(
                "torch.cat(): expected a non-empty list of Tensors".into(),
            ));
        }
        for (position, tensor) in tensors.iter().enumerate() {
            tensor.validate()?;
            if tensor.ndim() == 0 {
                return Err(TensorError(format!(
                    "zero-dimensional tensor (at position {position}) cannot be concatenated"
                )));
            }
        }
        let mut kept = tensors
            .iter()
            .enumerate()
            .filter(|(_, tensor)| tensor.shape != [0]);
        let Some((_, first)) = kept.next() else {
            // PyTorch ignores `dim`, even out of range, when every tensor is skipped.
            return Self::concat(tensors, vec![0], 0, false);
        };
        let dim = wrap_dim(dim, first.ndim())?;
        let mut shape = first.shape.clone();
        for (position, tensor) in kept {
            if tensor.ndim() != first.ndim() {
                return Err(TensorError(format!(
                    "Tensors must have same number of dimensions: got {} and {}",
                    first.ndim(),
                    tensor.ndim()
                )));
            }
            for (axis, (&expected, &size)) in first.shape.iter().zip(&tensor.shape).enumerate() {
                if axis != dim && expected != size {
                    return Err(TensorError(format!(
                        "Sizes of tensors must match except in dimension {dim}. Expected size \
                         {expected} but got size {size} for tensor number {position} in the list."
                    )));
                }
            }
            shape[dim] = shape[dim]
                .checked_add(tensor.shape[dim])
                .ok_or_else(|| TensorError("Tensor storage size overflows".into()))?;
        }
        Self::concat(tensors, shape, dim, false)
    }

    /// Join equally sized tensors along a new dimension `dim`, promoting them to one dtype.
    pub fn stack(tensors: &[&Self], dim: isize) -> Result<Self, TensorError> {
        let Some(first) = tensors.first() else {
            return Err(TensorError("stack expects a non-empty TensorList".into()));
        };
        let dim = wrap_dim(dim, first.ndim() + 1)?;
        for (position, tensor) in tensors.iter().enumerate() {
            tensor.validate()?;
            if tensor.shape != first.shape {
                return Err(TensorError(format!(
                    "stack expects each tensor to be equal size, but got {:?} at entry 0 and \
                     {:?} at entry {position}",
                    first.shape, tensor.shape
                )));
            }
        }
        let mut shape = first.shape.clone();
        shape.insert(dim, tensors.len());
        Self::concat(tensors, shape, dim, true)
    }

    /// Fill `shape`, already checked by `cat` or `stack`, by joining `tensors` along `dim`,
    /// which is a `new_dim` for `stack`.
    fn concat(
        tensors: &[&Self],
        shape: Vec<usize>,
        dim: usize,
        new_dim: bool,
    ) -> Result<Self, TensorError> {
        let dtype = result_type_many(tensors)?;
        let (len, strides) = layout(&shape)?;
        // An empty result copies nothing, however large its other dimensions are.
        let outer = if len == 0 {
            0
        } else {
            shape[..dim].iter().product()
        };
        let parts = tensors
            .iter()
            .map(|tensor| {
                let block = tensor.numel().checked_div(outer).unwrap_or(0);
                Ok((tensor.storage_as(dtype)?, block))
            })
            .collect::<Result<Vec<_>, TensorError>>()?;
        Self {
            storage: Storage::concat(&parts, dtype, outer, len)?.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        }
        .recorded(tensors, |_| Ok(Rule::Join { dim, new_dim }))
    }

    /// `clamp(min, max)` with tensor bounds: NaN bounds propagate, ties keep the input,
    /// and when `min > max` every element becomes `max`, as in PyTorch.
    pub fn clamp(&self, min: Option<&Self>, max: Option<&Self>) -> Result<Self, TensorError> {
        self.validate()?;
        let mut operands = vec![self];
        operands.extend(min);
        operands.extend(max);
        if operands.len() == 1 {
            return Err(TensorError(
                "torch.clamp: At least one of 'min' or 'max' must not be None".into(),
            ));
        }
        let dtype = result_type_many(&operands)?;
        if dtype == DType::Bool && min.is_some() && max.is_some() {
            return Err(TensorError(
                "\"clamp_cpu\" not implemented for 'Bool'".into(),
            ));
        }
        let result = no_grad(|| {
            let mut result = self.to(dtype)?;
            if let Some(min) = min {
                result = result.binary(&min.to(dtype)?, BinaryOp::ClampMin)?;
            }
            if let Some(max) = max {
                result = result.binary(&max.to(dtype)?, BinaryOp::ClampMax)?;
            }
            Ok(result)
        })?;
        result.recorded(&operands, |_| autograd::clamp_rule(self, min, max))
    }

    /// `clamp(min, max)` with number bounds: a single NaN bound is ignored, ties keep the
    /// input, and the numbers promote like wrapped numbers (int64 clamped by 0.5 is float32).
    ///
    /// Known difference: on ARM only, PyTorch's float32 vector loop (full blocks of 8
    /// elements) propagates a NaN bound and picks -0.0 or +0.0 by sign. Its own scalar
    /// loop, float64 kernels and x86 kernels do not; Rustorch follows those everywhere.
    pub fn clamp_scalar(
        &self,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> Result<Self, TensorError> {
        self.validate()?;
        let name = match (min, max) {
            (None, None) => {
                return Err(TensorError(
                    "torch.clamp: At least one of 'min' or 'max' must not be None".into(),
                ));
            }
            (Some(_), None) => "clamp_min_scalar_cpu",
            (None, Some(_)) => "clamp_max_scalar_cpu",
            _ => "clamp_scalar_cpu",
        };
        let dtype = [min, max]
            .into_iter()
            .flatten()
            .fold(self.dtype(), scalar_promoted);
        if dtype.is_complex() {
            return Err(TensorError(
                "clamp is not supported for complex types".into(),
            ));
        }
        if dtype == DType::Bool {
            return Err(TensorError(format!(
                "\"{name}\" not implemented for 'Bool'"
            )));
        }
        let bound = |scalar: Scalar| checked_scalar_tensor(scalar, dtype);
        let is_nan =
            |bound: Option<Scalar>| matches!(bound, Some(Scalar::Float(value)) if value.is_nan());
        let result = no_grad(|| {
            let mut result = self.to(dtype)?;
            if min.is_some() && max.is_some() && (is_nan(min) || is_nan(max)) {
                // With both bounds given, PyTorch fills the result with NaN if either is NaN
                // (a single NaN bound is ignored). A NaN tensor bound propagates everywhere.
                return result.binary(&bound(Scalar::Float(f64::NAN))?, BinaryOp::ClampMin);
            }
            if let (Some(min), Some(max)) = (min, max) {
                let (min, max) = (bound(min)?.dense()?, bound(max)?.dense()?);
                return Ok(Self {
                    storage: result.dense()?.clamp(&min, &max)?.into(),
                    offset: 0,
                    node: None,
                    shape: self.shape.clone(),
                    strides: layout(&self.shape)?.1,
                });
            }
            if let Some(min) = min {
                result = result.binary(&bound(min)?, BinaryOp::ClampMinScalar)?;
            }
            if let Some(max) = max {
                result = result.binary(&bound(max)?, BinaryOp::ClampMaxScalar)?;
            }
            Ok(result)
        })?;
        result.recorded(&[self], |_| {
            let inside = autograd::both(
                min.map(|min| self.compare_scalar(min, Comparison::Ge)),
                max.map(|max| self.compare_scalar(max, Comparison::Le)),
            )?;
            Ok(Rule::select(vec![inside], None))
        })
    }

    /// Logical NOT for bool, bitwise NOT for int64; floats are rejected, like PyTorch.
    pub fn bitwise_not(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::BitNot)
    }

    /// Return a new tensor with each element squared; bool promotes to int64.
    pub fn square(&self) -> Result<Self, TensorError> {
        self.unary(UnaryOp::Square)
    }

    /// Normalize reduction dims like PyTorch: wrap negative dims and reject
    /// out-of-range or repeated ones. An empty list selects every dimension, and a
    /// zero-dimensional tensor accepts dim 0 or -1 but has nothing to reduce.
    fn reduction_dims(&self, dims: &[isize]) -> Result<Vec<usize>, TensorError> {
        let rank = self.ndim();
        let mut selected = Vec::with_capacity(dims.len());
        for &dim in dims {
            let dim = wrap_dim(dim, rank.max(1))?;
            if selected.contains(&dim) {
                return Err(TensorError(format!(
                    "dim {dim} appears multiple times in the list of dims"
                )));
            }
            selected.push(dim);
        }
        if rank == 0 {
            selected.clear();
        } else if dims.is_empty() {
            selected = (0..rank).collect();
        }
        Ok(selected)
    }

    fn reduce(&self, operation: ReduceOp) -> Result<Self, TensorError> {
        self.reduce_dims(operation, &[], false)
    }

    fn reduce_dims(
        &self,
        operation: ReduceOp,
        dims: &[isize],
        keepdim: bool,
    ) -> Result<Self, TensorError> {
        self.validate()?;
        let reduced = self.reduction_dims(dims)?;
        if let (ReduceOp::Amax | ReduceOp::Amin, false) = (operation, dims.is_empty())
            && let Some(dim) = reduced.iter().find(|&&dim| self.shape[dim] == 0)
        {
            let name = if matches!(operation, ReduceOp::Amax) {
                "amax"
            } else {
                "amin"
            };
            return Err(TensorError(format!(
                "{name}(): Expected reduction dim {dim} to have non-zero size."
            )));
        }
        let input = match (operation, self.dtype()) {
            (ReduceOp::Mean, dtype) if category(dtype) < 2 => {
                return Err(TensorError(format!(
                    "mean(): could not infer output dtype. Input dtype must be either a \
                     floating point or complex dtype. Got: {}",
                    torch_type_name(dtype)
                )));
            }
            // PyTorch accumulates sums and products of bools and integers in int64.
            (ReduceOp::Amax | ReduceOp::Amin, dtype) if dtype.is_complex() => {
                return Err(no_order(&format!("{operation:?}"), dtype));
            }
            (ReduceOp::Sum | ReduceOp::Prod, dtype) if category(dtype) < 2 => {
                self.storage_as(DType::Int64)?
            }
            _ => self.storage_as(self.dtype())?,
        };
        let shape: Vec<usize> = (0..self.ndim())
            .filter_map(|dim| match (reduced.contains(&dim), keepdim) {
                (false, _) => Some(self.shape[dim]),
                (true, true) => Some(1),
                (true, false) => None,
            })
            .collect();
        let (_, strides) = layout(&shape)?;
        let storage = if reduced.len() == self.ndim() {
            // Every dimension is reduced: one output over the whole contiguous storage.
            input.reduce(operation)?
        } else {
            let (_, input_strides) = layout(&self.shape)?;
            let axes = |keep: bool| -> Vec<(usize, usize)> {
                (0..self.ndim())
                    .filter(|dim| reduced.contains(dim) != keep)
                    .map(|dim| (self.shape[dim], input_strides[dim]))
                    .collect()
            };
            // shortcut: gathers each output's elements through an offset table (one
            // usize per element); add a strided fast path if large reductions matter.
            input.reduce_gathered(
                operation,
                &axis_offsets(&axes(true))?,
                &axis_offsets(&axes(false))?,
            )?
        };
        Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        }
        .recorded(&[self], |result| {
            let mut kept = self.shape.clone();
            reduced.iter().for_each(|&dim| kept[dim] = 1);
            Ok(match operation {
                ReduceOp::Sum => Rule::Sum(kept),
                ReduceOp::Mean => Rule::Mean(kept),
                ReduceOp::Prod => {
                    let dim = reduced.first().copied().filter(|_| !dims.is_empty());
                    Rule::Product(kept, dim, autograd::save_with_result(self, result)?)
                }
                ReduceOp::Amax | ReduceOp::Amin => {
                    Rule::Extremum(kept, autograd::save_with_result(self, result)?)
                }
            })
        })
    }

    /// Sum over `dims` (all dimensions when empty), optionally keeping them as size 1.
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_dims(ReduceOp::Sum, dims, keepdim)
    }

    /// Mean over `dims` (all dimensions when empty); NaN for an empty slice.
    pub fn mean_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_dims(ReduceOp::Mean, dims, keepdim)
    }

    /// Product over one dimension, like `torch.prod(dim=...)`.
    pub fn prod_dim(&self, dim: isize, keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_dims(ReduceOp::Prod, &[dim], keepdim)
    }

    /// NaN-propagating maximum over `dims` (all dimensions when empty).
    pub fn amax_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_dims(ReduceOp::Amax, dims, keepdim)
    }

    /// NaN-propagating minimum over `dims` (all dimensions when empty).
    pub fn amin_dims(&self, dims: &[isize], keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_dims(ReduceOp::Amin, dims, keepdim)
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

    /// The int64 position of the largest element along `dim`, or in the flattened tensor without
    /// a `dim`. The first of equal elements wins, and NaN counts as the largest.
    pub fn argmax(&self, dim: Option<isize>, keepdim: bool) -> Result<Self, TensorError> {
        self.arg_extremum("argmax", dim, keepdim)
    }

    /// The position of the smallest element, like `argmax`; NaN counts as the smallest.
    pub fn argmin(&self, dim: Option<isize>, keepdim: bool) -> Result<Self, TensorError> {
        self.arg_extremum("argmin", dim, keepdim)
    }

    fn arg_extremum(
        &self,
        name: &str,
        dim: Option<isize>,
        keepdim: bool,
    ) -> Result<Self, TensorError> {
        self.validate()?;
        if self.dtype() == DType::Bool {
            return Err(TensorError(format!(
                "{name}(): does not support bool input"
            )));
        }
        let dim = dim
            .map(|dim| wrap_dim(dim, self.ndim().max(1)))
            .transpose()?;
        // The size of a group, how far apart its elements are, and the result's shape.
        let (len, inner, shape) = match dim.filter(|_| self.ndim() > 0) {
            Some(dim) => {
                let mut shape = self.shape.clone();
                if keepdim {
                    shape[dim] = 1;
                } else {
                    shape.remove(dim);
                }
                if self.shape[dim] == 0 {
                    return Err(TensorError(format!(
                        "{name}(): Expected reduction dim {dim} to have non-zero size."
                    )));
                }
                let inner = if self.numel() == 0 {
                    0
                } else {
                    self.shape[dim + 1..].iter().product()
                };
                (self.shape[dim], inner, shape)
            }
            None if self.numel() == 0 => {
                return Err(TensorError(format!(
                    "{name}(): Expected reduction dim to be specified for input.numel() == 0."
                )));
            }
            None => (
                self.numel(),
                1,
                vec![1; if keepdim { self.ndim() } else { 0 }],
            ),
        };
        let positions = if inner == 0 {
            Vec::new()
        } else {
            self.dense()?.arg_extremum(len, inner, name == "argmax")?
        };
        Self::from_vec(positions, shape)
    }

    /// The strides that show the same elements as `shape` without copying, if there are any.
    /// Follows PyTorch's `computeStride`: a dimension of `shape` may only span dimensions
    /// of `self` that are next to each other in storage.
    fn view_strides(&self, shape: &[usize]) -> Result<Option<Vec<usize>>, TensorError> {
        if shape == self.shape && self.numel() == 0 {
            return Ok(Some(self.strides.clone()));
        }
        let (len, mut strides) = layout(shape)?;
        if len == 0 || self.ndim() == 0 {
            return Ok(Some(strides));
        }
        let mut remaining = shape.len();
        let (mut block, mut viewed) = (1, 1);
        let mut base = self.strides[self.ndim() - 1];
        for dim in (0..self.ndim()).rev() {
            block *= self.shape[dim];
            let ends = dim == 0
                || (self.shape[dim - 1] != 1
                    && self.strides[dim - 1] != base.saturating_mul(block));
            if !ends {
                continue;
            }
            while remaining > 0 && (viewed < block || shape[remaining - 1] == 1) {
                remaining -= 1;
                strides[remaining] = base.saturating_mul(viewed);
                viewed *= shape[remaining];
            }
            if viewed != block {
                return Ok(None);
            }
            if dim > 0 {
                base = self.strides[dim - 1];
                (block, viewed) = (1, 1);
            }
        }
        Ok(Some(strides))
    }

    /// Check a requested shape and fill in its `-1`.
    fn resolve_shape(&self, shape: &[isize]) -> Result<Vec<usize>, TensorError> {
        self.validate()?;
        let numel = self.numel();
        let invalid = || {
            TensorError(format!(
                "shape '{shape:?}' is invalid for input of size {numel}"
            ))
        };
        let mut inferred = None;
        let mut known = 1usize;
        let mut resolved = Vec::with_capacity(shape.len());
        for (index, &dim) in shape.iter().enumerate() {
            if dim == -1 {
                if inferred.replace(index).is_some() {
                    return Err(TensorError("only one dimension can be inferred".into()));
                }
                resolved.push(0);
            } else if dim < 0 {
                return Err(TensorError(format!(
                    "invalid shape dimension {dim} at index {index} of shape {shape:?}"
                )));
            } else {
                known = known.checked_mul(dim as usize).ok_or_else(invalid)?;
                resolved.push(dim as usize);
            }
        }
        match inferred {
            None if known != numel => return Err(invalid()),
            None => {}
            Some(_) if known == 0 && numel == 0 => {
                return Err(TensorError(format!(
                    "cannot reshape tensor of 0 elements into shape {shape:?} because the \
                     unspecified dimension size -1 can be any value and is ambiguous"
                )));
            }
            Some(index) => {
                if known == 0 || !numel.is_multiple_of(known) {
                    return Err(invalid());
                }
                resolved[index] = numel / known;
            }
        }
        Ok(resolved)
    }

    /// The same elements in row-major order with another shape; one dimension may be `-1`.
    /// Shares the data if the strides allow it, otherwise copies, like PyTorch.
    pub fn reshape(&self, shape: &[isize]) -> Result<Self, TensorError> {
        let shape = self.resolve_shape(shape)?;
        if let Some(strides) = self.view_strides(&shape)? {
            return self
                .view_of(self.offset, shape, strides)
                .recorded(&[self], |_| Ok(Rule::Reshape));
        }
        Self {
            storage: Storage::take(self.dense()?)?.into(),
            offset: 0,
            node: None,
            strides: layout(&shape)?.1,
            shape,
        }
        .recorded(&[self], |_| Ok(Rule::Reshape))
    }

    /// Like `reshape`, but an error if the data cannot be shared.
    pub fn view(&self, shape: &[isize]) -> Result<Self, TensorError> {
        let shape = self.resolve_shape(shape)?;
        let Some(strides) = self.view_strides(&shape)? else {
            return Err(TensorError(
                "view size is not compatible with input tensor's size and stride (at least one \
                 dimension spans across two contiguous subspaces). Use .reshape(...) instead."
                    .into(),
            ));
        };
        self.view_of(self.offset, shape, strides)
            .recorded(&[self], |_| Ok(Rule::Reshape))
    }

    /// Merge dims `start..=end` into one; a zero-dimensional tensor becomes shape `[1]`.
    pub fn flatten(&self, start: isize, end: isize) -> Result<Self, TensorError> {
        self.validate()?;
        let rank = self.ndim();
        let (start, end) = (wrap_dim(start, rank.max(1))?, wrap_dim(end, rank.max(1))?);
        if start > end {
            return Err(TensorError(
                "flatten() has invalid args: start_dim cannot come after end_dim".into(),
            ));
        }
        if rank == 0 {
            return self.reshape(&[1]);
        }
        if start == end {
            return Ok(self.alias());
        }
        // Tensor sizes fit isize, which `layout` checks.
        let mut shape: Vec<isize> = self.shape[..start].iter().map(|&s| s as isize).collect();
        shape.push(self.shape[start..=end].iter().product::<usize>() as isize);
        shape.extend(self.shape[end + 1..].iter().map(|&size| size as isize));
        self.reshape(&shape)
    }

    /// Remove every size-1 dimension.
    pub fn squeeze(&self) -> Result<Self, TensorError> {
        self.validate()?;
        self.without_dims(|dim| self.shape[dim] == 1)
            .recorded(&[self], |_| Ok(Rule::Reshape))
    }

    /// Remove the listed dimensions that have size 1; others are left unchanged.
    pub fn squeeze_dims(&self, dims: &[isize]) -> Result<Self, TensorError> {
        self.validate()?;
        let mut selected = Vec::with_capacity(dims.len());
        for &dim in dims {
            let dim = wrap_dim(dim, self.ndim().max(1))?;
            if selected.contains(&dim) {
                return Err(TensorError(format!(
                    "dim {dim} appears multiple times in the list of dims"
                )));
            }
            selected.push(dim);
        }
        self.without_dims(|dim| selected.contains(&dim) && self.shape[dim] == 1)
            .recorded(&[self], |_| Ok(Rule::Reshape))
    }

    /// A view without the size-1 dimensions that `removed` picks.
    fn without_dims(&self, removed: impl Fn(usize) -> bool) -> Self {
        let (shape, strides) = (0..self.ndim())
            .filter(|&dim| !removed(dim))
            .map(|dim| (self.shape[dim], self.strides[dim]))
            .unzip();
        self.view_of(self.offset, shape, strides)
    }

    /// The stride PyTorch reports for a new size-1 dimension placed before `dim`.
    fn new_axis_stride(&self, dim: usize) -> usize {
        if dim < self.ndim() {
            self.shape[dim].saturating_mul(self.strides[dim])
        } else {
            1
        }
    }

    /// Insert a size-1 dimension at `dim`, which may be `-(ndim + 1)..=ndim`.
    pub fn unsqueeze(&self, dim: isize) -> Result<Self, TensorError> {
        self.validate()?;
        let dim = wrap_dim(dim, self.ndim() + 1)?;
        let (mut shape, mut strides) = (self.shape.clone(), self.strides.clone());
        shape.insert(dim, 1);
        strides.insert(dim, self.new_axis_stride(dim));
        self.view_of(self.offset, shape, strides)
            .recorded(&[self], |_| Ok(Rule::Reshape))
    }

    /// Indexing, like Python's `t[1, :, None, ...]`, `t[mask]` or `t[:, [0, 2]]`.
    /// Integers, slices, `None` and `...` return a view that shares the data; index tensors,
    /// masks and bools return a copy.
    pub fn index(&self, indices: &[TensorIndex<'_>]) -> Result<Self, TensorError> {
        if let [TensorIndex::Tensor(positions)] = indices
            && let Some(rows) = self.whole_rows(positions)?
        {
            return self.take_rows(rows, &positions.shape);
        }
        let result = match self.resolve_index(indices)? {
            IndexTarget::View(view) => view,
            IndexTarget::Elements { offsets, shape, .. } => Self {
                storage: self.storage.read().gather(&offsets)?.into(),
                offset: 0,
                node: None,
                strides: layout(&shape)?.1,
                shape,
            },
        };
        result.recorded(&[self], |_| {
            // The gradient is contiguous, so find the same elements in a contiguous tensor.
            Ok(match self.snapshot()?.resolve_index(indices)? {
                IndexTarget::View(view) => Rule::Slice(view.offset, view.strides),
                IndexTarget::Elements { offsets, .. } => Rule::elements(offsets),
            })
        })
    }

    /// Boolean-mask indexing, like `t[mask]`: `mask` covers the leading dimensions and
    /// the result stacks the selected sub-tensors along a new first dimension.
    pub fn index_mask(&self, mask: &Self) -> Result<Self, TensorError> {
        if mask.dtype() != DType::Bool {
            return Err(TensorError(format!(
                "index_mask expects a bool mask, got {}",
                mask.dtype()
            )));
        }
        self.index(&[TensorIndex::Tensor(mask)])
    }

    /// Indexed assignment, like Python's `t[indices] = value`, broadcasting `value`.
    /// If an index tensor repeats a position, the last value wins.
    pub fn set_index(
        &mut self,
        indices: &[TensorIndex<'_>],
        value: &Self,
    ) -> Result<(), TensorError> {
        let target = self.resolve_index(indices)?;
        self.assign(&target, value)
    }

    /// Indexed assignment of a plain number, like Python's `t[indices] = 5`.
    pub fn set_index_scalar(
        &mut self,
        indices: &[TensorIndex<'_>],
        value: impl Into<Scalar>,
    ) -> Result<(), TensorError> {
        let value = checked_scalar_tensor(value.into(), self.dtype())?;
        self.set_index(indices, &value)
    }

    /// Indexed assignment that `backward` can follow: the returned tensor has the changed
    /// memory of this one, and must take its place.
    #[cfg(feature = "python")]
    fn recorded_index(
        &self,
        indices: &[TensorIndex<'_>],
        target: &IndexTarget,
        value: &Self,
    ) -> Result<Self, TensorError> {
        let shared = value.storage.is_same(&self.storage) && !std::ptr::eq(self, value);
        if shared && target.touches(value)? {
            return Err(TensorError(autograd::SHARED.into()));
        }
        // The gradient is contiguous, so find the same elements in a contiguous tensor.
        let region = match self.snapshot()?.resolve_index(indices)? {
            IndexTarget::View(view) => autograd::Region::View {
                offset: view.offset,
                shape: view.shape,
                strides: view.strides,
            },
            IndexTarget::Elements { offsets, shape, .. } => {
                autograd::Region::Elements { offsets, shape }
            }
        };
        no_grad(|| self.assign(target, value))?;
        let result = Self {
            node: None,
            ..self.alias()
        };
        result.recorded(&[self, value], |_| Ok(Rule::Assign(region)))
    }

    /// Write `value` to the elements of `target`; nothing is written if this fails.
    fn assign(&self, target: &IndexTarget, value: &Self) -> Result<(), TensorError> {
        value.validate()?;
        autograd::reject_write(self, value)?;
        let (target_shape, rule) = match target {
            IndexTarget::View(view) => (&view.shape, ValueRule::Convert),
            IndexTarget::Elements { shape, rule, .. } => (shape, *rule),
        };
        // PyTorch ignores the leading size-1 dimensions of a value.
        let extra = value.shape.iter().take_while(|&&size| size == 1).count();
        let shape = &value.shape[extra..];
        let covered = target_shape.len().checked_sub(shape.len());
        let Some(covered) = covered.filter(|&covered| {
            shape
                .iter()
                .zip(&target_shape[covered..])
                .all(|(&size, &wanted)| size == 1 || size == wanted)
        }) else {
            return Err(TensorError(format!(
                "shape mismatch: value tensor of shape {:?} cannot be broadcast to indexing \
                 result of shape {:?}",
                value.shape, target_shape
            )));
        };
        if let IndexTarget::View(view) = target {
            // A value that repeats or is a single number is never refused.
            if value.ndim() > 0 && value.numel() == view.numel() {
                let mut source = value.alias();
                if value.shape != view.shape {
                    // PyTorch calls `view` here, which also resets the strides of size-1
                    // dimensions; the overlap check compares them.
                    if let Some(strides) = value.view_strides(shape)? {
                        source = value.view_of(value.offset, shape.to_vec(), strides);
                    }
                    for _ in 0..covered {
                        // PyTorch expands a zero-dimensional value with stride 0.
                        let stride = match source.ndim() {
                            0 => 0,
                            _ => source.new_axis_stride(0),
                        };
                        source.strides.insert(0, stride);
                        source.shape.insert(0, 1);
                    }
                }
                if view.partially_overlaps(&source) {
                    return Err(TensorError(OVERLAP.into()));
                }
            }
        }
        let dtype = self.dtype();
        let storage = match value.one_scalar() {
            Some(scalar) if rule == ValueRule::Mask => {
                checked_scalar_tensor(scalar, dtype)?.dense()?
            }
            _ if rule != ValueRule::Convert && value.dtype() != dtype => {
                return Err(TensorError(format!(
                    "Index put requires the source and destination dtypes match, got {} for \
                     the destination and {} for the source.",
                    torch_type_name(dtype),
                    torch_type_name(value.dtype())
                )));
            }
            _ => value.storage_as(dtype)?,
        };
        let strides = broadcast_strides(shape, &layout(shape)?.1, target_shape.len());
        let positions = match target {
            IndexTarget::View(view) => {
                return self.storage.write(|output| {
                    output.scatter_view(view.offset, &view.shape, &view.strides, &storage, &strides)
                });
            }
            IndexTarget::Elements { offsets, .. } => offsets,
        };
        if !positions.is_empty() {
            // Offsets for the dimensions the value has; they repeat over the ones before.
            let axes: Vec<_> = target_shape
                .iter()
                .copied()
                .zip(strides)
                .skip(covered)
                .collect();
            let offsets = axis_offsets(&axes)?;
            self.storage
                .write(|output| output.scatter(positions, &storage, &offsets))?;
        }
        Ok(())
    }

    /// The value of a one-element tensor.
    fn one_scalar(&self) -> Option<Scalar> {
        if self.numel() != 1 {
            return None;
        }
        let storage = self.dense().ok()?;
        if let Some(&[value]) = storage.cpu_values::<bool>() {
            Some(Scalar::Bool(value))
        } else if let Some(&[value]) = storage.cpu_values::<i64>() {
            Some(Scalar::Int(value))
        } else if let Some(&[value]) = storage.cpu_values::<f32>() {
            Some(Scalar::Float(value.into()))
        } else if let Some(&[value]) = storage.cpu_values::<f64>() {
            Some(Scalar::Float(value))
        } else if let Some(&[value]) = storage.cpu_values::<Complex64>() {
            Some(Scalar::Complex(value.wide()))
        } else if let Some(&[value]) = storage.cpu_values::<Complex128>() {
            Some(Scalar::Complex(value))
        } else {
            None
        }
    }

    /// Find the elements an index selects, following PyTorch: basic items first build a
    /// view, then the index tensors broadcast together and select from that view.
    fn resolve_index(&self, indices: &[TensorIndex<'_>]) -> Result<IndexTarget, TensorError> {
        self.validate()?;
        // Positions may be int32 and masks uint8, and one position any whole number.
        let mut converted = Vec::with_capacity(indices.len());
        for index in indices {
            let dtype = match index {
                TensorIndex::Tensor(tensor) => {
                    tensor.validate()?;
                    match tensor.dtype() {
                        DType::UInt8 => Some(DType::Bool),
                        DType::Int32 => Some(DType::Int64),
                        dtype if tensor.ndim() == 0 && category(dtype) == 1 => Some(DType::Int64),
                        _ => None,
                    }
                    .map(|dtype| tensor.to(dtype))
                }
                _ => None,
            };
            converted.push(dtype.transpose()?);
        }
        // A zero-dimensional int64 tensor is a plain integer.
        let mut items = Vec::with_capacity(indices.len());
        for (index, converted) in indices.iter().zip(&converted) {
            items.push(
                match converted.as_ref().map_or(*index, TensorIndex::Tensor) {
                    TensorIndex::Tensor(tensor) => match (tensor.dtype(), tensor.one_scalar()) {
                        (DType::Int64, Some(Scalar::Int(position))) if tensor.ndim() == 0 => {
                            TensorIndex::Select(position as isize)
                        }
                        (DType::Bool | DType::Int64, _) => TensorIndex::Tensor(tensor),
                        _ => {
                            return Err(TensorError(
                                "tensors used as indices must be long, int, byte or bool tensors"
                                    .into(),
                            ));
                        }
                    },
                    other => other,
                },
            );
        }
        let rank = self.ndim();
        let consuming: usize = items
            .iter()
            .map(|index| match index {
                TensorIndex::Select(_) | TensorIndex::Slice { .. } => 1,
                TensorIndex::Tensor(tensor) if tensor.dtype() == DType::Bool => tensor.ndim(),
                TensorIndex::Tensor(_) => 1,
                TensorIndex::NewAxis | TensorIndex::Bool(_) | TensorIndex::Ellipsis => 0,
            })
            .sum();
        if items
            .iter()
            .filter(|index| matches!(index, TensorIndex::Ellipsis))
            .count()
            > 1
        {
            // PyTorch 2.9.1 accepts several ellipses with inconsistent results.
            return Err(TensorError(
                "an index can only have a single ellipsis ('...')".into(),
            ));
        }
        if rank == 0 {
            match items
                .iter()
                .find(|index| matches!(index, TensorIndex::Select(_) | TensorIndex::Slice { .. }))
            {
                Some(TensorIndex::Select(_)) => {
                    return Err(TensorError(
                        "invalid index of a 0-dim tensor. Use `tensor.item()` in Python or \
                         `tensor.item<T>()` in C++ to convert a 0-dim tensor to a number"
                            .into(),
                    ));
                }
                Some(_) => {
                    return Err(TensorError(
                        "slice() cannot be applied to a 0-dim tensor.".into(),
                    ));
                }
                None => {}
            }
        }
        if consuming > rank {
            return Err(TensorError(format!(
                "too many indices for tensor of dimension {rank}"
            )));
        }
        let (mut dim, mut base, mut axes) =
            (0, self.offset, Vec::with_capacity(rank + items.len()));
        let mut selectors: Vec<IndexPositions> = Vec::new();
        for index in &items {
            match *index {
                TensorIndex::Select(position) => {
                    let size = self.shape[dim];
                    let wrapped = if position < 0 {
                        position + size as isize
                    } else {
                        position
                    };
                    if wrapped < 0 || wrapped >= size as isize {
                        return Err(TensorError(format!(
                            "index {position} is out of bounds for dimension {dim} with size {size}"
                        )));
                    }
                    // Only an empty tensor, which reads nothing, can have strides that wrap.
                    base = base.wrapping_add((wrapped as usize).wrapping_mul(self.strides[dim]));
                    dim += 1;
                }
                TensorIndex::Slice { start, stop, step } => {
                    if step <= 0 {
                        return Err(TensorError("step must be greater than zero".into()));
                    }
                    let (first, len) = slice_range(start, stop, step, self.shape[dim]);
                    if len > 0 {
                        base = base.wrapping_add(first.wrapping_mul(self.strides[dim]));
                    }
                    // A step past the end keeps one element; like PyTorch, its stride may wrap.
                    let mut stride = self.strides[dim].wrapping_mul(step as usize);
                    if len == 0 {
                        // Only size-1 dimensions may have stride 0.
                        stride = stride.max(1);
                    }
                    axes.push((len, stride));
                    dim += 1;
                }
                TensorIndex::NewAxis => axes.push((1, self.new_axis_stride(dim))),
                TensorIndex::Bool(keep) => {
                    // A bool selects from a new size-1 dimension.
                    let positions = if keep { vec![0] } else { Vec::new() };
                    selectors.push(IndexPositions {
                        dim: axes.len(),
                        shape: vec![positions.len()],
                        positions,
                    });
                    axes.push((1, 0));
                }
                TensorIndex::Tensor(tensor) => {
                    let storage = tensor.dense()?;
                    if let Some(flags) = storage.cpu_values::<bool>() {
                        let covered = &self.shape[dim..dim + tensor.ndim()];
                        if let Some(axis) =
                            (0..tensor.ndim()).find(|&axis| tensor.shape[axis] != covered[axis])
                        {
                            return Err(TensorError(format!(
                                "The shape of the mask {:?} at index {axis} does not match the \
                                 shape of the indexed tensor {:?} at index {}",
                                tensor.shape,
                                self.shape,
                                dim + axis
                            )));
                        }
                        let mut positions = positions_of(flags)?;
                        let axis = if tensor.ndim() == 0 {
                            (1, 0)
                        } else if (dim + 1..dim + tensor.ndim()).all(|d| {
                            self.strides[d - 1] == self.shape[d].wrapping_mul(self.strides[d])
                        }) {
                            // The covered dimensions are contiguous, so they act as one.
                            (flags.len(), self.strides[dim + tensor.ndim() - 1])
                        } else {
                            // Turn positions into storage offsets: an axis with stride 1.
                            let sub_axes: Vec<_> = (dim..dim + tensor.ndim())
                                .map(|d| (self.shape[d], self.strides[d]))
                                .collect();
                            let offsets = axis_offsets(&sub_axes)?;
                            for position in &mut positions {
                                *position = offsets[*position as usize] as i64;
                            }
                            (offsets.last().map_or(0, |last| last + 1), 1)
                        };
                        selectors.push(IndexPositions {
                            dim: axes.len(),
                            shape: vec![positions.len()],
                            positions,
                        });
                        axes.push(axis);
                        dim += tensor.ndim();
                    } else if let Some(positions) = storage.cpu_values::<i64>() {
                        selectors.push(IndexPositions {
                            dim: axes.len(),
                            shape: tensor.shape.clone(),
                            positions: positions.to_vec(),
                        });
                        axes.push((self.shape[dim], self.strides[dim]));
                        dim += 1;
                    }
                }
                TensorIndex::Ellipsis => {
                    let skipped = rank - consuming;
                    axes.extend((dim..dim + skipped).map(|d| (self.shape[d], self.strides[d])));
                    dim += skipped;
                }
            }
        }
        axes.extend((dim..rank).map(|d| (self.shape[d], self.strides[d])));
        if selectors.is_empty() {
            let (shape, strides) = axes.into_iter().unzip();
            return Ok(IndexTarget::View(self.view_of(base, shape, strides)));
        }
        let rule = match &selectors[..] {
            [_] if items.iter().any(|index| {
                matches!(index, TensorIndex::Tensor(mask)
                    if mask.dtype() == DType::Bool && mask.ndim() > 0)
            }) =>
            {
                ValueRule::Mask
            }
            _ => ValueRule::Match,
        };

        // The broadcast shape of the index tensors replaces their dimensions if those are
        // adjacent; otherwise it comes first.
        let mut selected = Vec::new();
        for selector in &selectors {
            selected = broadcast_shape(&selected, &selector.shape).map_err(|_| {
                let shapes: Vec<_> = selectors
                    .iter()
                    .map(|selector| format!("{:?}", selector.shape))
                    .collect();
                TensorError(format!(
                    "shape mismatch: indexing tensors could not be broadcast together with \
                     shapes {}",
                    shapes.join(", ")
                ))
            })?;
        }
        let split = match &selectors[..] {
            [first, ..]
                if selectors
                    .iter()
                    .zip(first.dim..)
                    .all(|(selector, dim)| selector.dim == dim) =>
            {
                first.dim
            }
            _ => 0,
        };
        let (mut before, mut after) = (Vec::new(), Vec::new());
        for (dim, &axis) in axes.iter().enumerate() {
            if selectors.iter().all(|selector| selector.dim != dim) {
                if dim < split {
                    before.push(axis);
                } else {
                    after.push(axis);
                }
            }
        }
        let mut shape: Vec<usize> = before.iter().map(|&(size, _)| size).collect();
        shape.extend(&selected);
        shape.extend(after.iter().map(|&(size, _)| size));
        layout(&shape)?; // Reject an overflowing result before building any offsets.
        if !selected.contains(&0) && selectors.iter().any(|selector| axes[selector.dim].0 == 0) {
            return Err(TensorError(
                "index is out of bounds for dimension with size 0".into(),
            ));
        }
        if shape.contains(&0) {
            // Like PyTorch, positions are not checked when nothing is selected.
            return Ok(IndexTarget::Elements {
                offsets: Vec::new(),
                shape,
                rule,
            });
        }

        // shortcut: one usize per selected element.
        let count = selected.iter().product();
        let mut selected_offsets = reserve(count)?;
        selected_offsets.resize(count, base);
        for selector in &selectors {
            let (size, stride) = axes[selector.dim];
            if selector.positions.len() == count {
                // Every element has its own position, so several threads can share the work.
                let fits = |&position: &i64| (0..size as i64).contains(&position);
                if backend::all(&selector.positions, fits)? {
                    let part = |first: usize, offsets: &mut [usize], _: &mut [()]| {
                        for (offset, &position) in
                            offsets.iter_mut().zip(&selector.positions[first..])
                        {
                            *offset += position as usize * stride;
                        }
                    };
                    for_rows(
                        (&mut selected_offsets, 1),
                        no_output(),
                        backend::COSTLY,
                        part,
                    );
                    continue;
                }
            }
            let strides = compute_strides(&selector.shape)?;
            let strides = broadcast_strides(&selector.shape, &strides, selected.len());
            let lookup: Vec<_> = selected.iter().copied().zip(strides).collect();
            for (offset, at) in selected_offsets.iter_mut().zip(axis_offsets(&lookup)?) {
                let position = selector.positions[at];
                let wrapped = if position < 0 {
                    position + size as i64
                } else {
                    position
                };
                if wrapped < 0 || wrapped >= size as i64 {
                    return Err(TensorError(format!(
                        "index {position} is out of bounds for dimension {} with size {size}",
                        selector.dim
                    )));
                }
                *offset += wrapped as usize * stride;
            }
        }
        let (before, after) = (axis_offsets(&before)?, axis_offsets(&after)?);
        if (&before[..], &after[..]) == (&[0], &[0]) {
            return Ok(IndexTarget::Elements {
                offsets: selected_offsets,
                shape,
                rule,
            });
        }
        let mut offsets = reserve(before.len() * selected_offsets.len() * after.len())?;
        for outer in &before {
            for middle in &selected_offsets {
                offsets.extend(after.iter().map(|inner| outer + middle + inner));
            }
        }
        Ok(IndexTarget::Elements {
            offsets,
            shape,
            rule,
        })
    }

    /// Reorder dimensions, like `torch.permute`: a view that shares the data.
    pub fn permute(&self, dims: &[isize]) -> Result<Self, TensorError> {
        self.validate()?;
        let rank = self.ndim();
        if dims.len() != rank {
            return Err(TensorError(format!(
                "permute(sparse_coo): number of dimensions in the tensor input does not match \
                 the length of the desired ordering of dimensions i.e. input.dim() = {rank} is \
                 not equal to len(dims) = {}",
                dims.len()
            )));
        }
        let mut order = Vec::with_capacity(rank);
        for &dim in dims {
            let dim = wrap_dim(dim, rank.max(1))?;
            if order.contains(&dim) {
                return Err(TensorError(
                    "permute(): duplicate dims are not allowed.".into(),
                ));
            }
            order.push(dim);
        }
        let shape: Vec<usize> = order.iter().map(|&dim| self.shape[dim]).collect();
        let strides = order.iter().map(|&dim| self.strides[dim]).collect();
        self.view_of(self.offset, shape, strides)
            .recorded(&[self], |_| Ok(Rule::Permute(order)))
    }

    /// Swap two dimensions: a view that shares the data.
    pub fn transpose(&self, dim0: isize, dim1: isize) -> Result<Self, TensorError> {
        let rank = self.ndim();
        let (dim0, dim1) = (wrap_dim(dim0, rank.max(1))?, wrap_dim(dim1, rank.max(1))?);
        let mut order: Vec<isize> = (0..rank as isize).collect();
        if rank > 0 {
            order.swap(dim0, dim1);
        }
        self.permute(&order)
    }

    /// Transpose a 2-D tensor; tensors with fewer dimensions are returned unchanged.
    pub fn t(&self) -> Result<Self, TensorError> {
        if self.ndim() > 2 {
            return Err(TensorError(format!(
                "t() expects a tensor with <= 2 dimensions, but self is {}D",
                self.ndim()
            )));
        }
        self.transpose(0, -1)
    }

    /// Reverse the order of all dimensions, like `torch.Tensor.T`.
    pub fn reversed_dims(&self) -> Result<Self, TensorError> {
        let order: Vec<isize> = (0..self.ndim() as isize).rev().collect();
        self.permute(&order)
    }

    /// Matrix product of CPU tensors of one dtype, following `torch.matmul`: the last two
    /// dimensions are matrices, and the ones before them broadcast. A 1-D operand is treated as
    /// a row (left) or column (right) whose dimension is removed from the result, so
    /// 1-D x 1-D is a dot product.
    /// Int64 wraps; bool is rejected unless the product is empty, like PyTorch.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        self.validate()?;
        other.validate()?;
        let (left_batch, m, k) = match self.shape[..] {
            [ref batch @ .., m, k] => (batch, m, k),
            [k] => (&[][..], 1, k),
            [] => return Err(self.matmul_rank_error(other)),
        };
        let (right_batch, other_k, n) = match other.shape[..] {
            [ref batch @ .., k, n] => (batch, k, n),
            [k] => (&[][..], k, 1),
            [] => return Err(self.matmul_rank_error(other)),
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
        let batch = broadcast_shape(left_batch, right_batch)?;
        let mut shape = batch.clone();
        if self.ndim() > 1 {
            shape.push(m);
        }
        if other.ndim() > 1 {
            shape.push(n);
        }
        let (len, strides) = layout(&shape)?;
        if self.dtype() == DType::Bool {
            if self.ndim() == 1 && other.ndim() == 1 {
                return Err(TensorError("\"dot\" not implemented for 'Bool'".into()));
            }
            if k > 0 && len > 0 {
                return Err(TensorError(
                    "\"addmm_impl_cpu_\" not implemented for 'Bool'".into(),
                ));
            }
        }
        let storage = if len == 0 || k == 0 {
            Storage::zeros(Device::Cpu, len, self.dtype())?
        } else {
            // Where the matrices of each operand start in its dense values.
            let starts = |tensor: &Self, own: &[usize]| {
                let (_, strides) = layout(&tensor.shape)?;
                let strides = broadcast_strides(own, &strides, batch.len());
                axis_offsets(&batch.iter().copied().zip(strides).collect::<Vec<_>>())
            };
            // Counts the rows of all matrices, which may act as one below.
            let sizes = (len / n, k, n);
            let read = |tensor: &Self| match tensor.flipped()? {
                Some(flipped) if backend::reads_flipped(tensor.dtype(), sizes) => {
                    Ok((flipped.dense()?, true))
                }
                _ => Ok((tensor.dense()?, false)),
            };
            let ((left, left_flipped), (right, right_flipped)) = (read(self)?, read(other)?);
            let (mut starts_of_both, mut rows) = (reserve(1)?, m);
            if right_batch.is_empty() && !left_flipped {
                // All matrices on the left act as a single tall one.
                rows = len / n;
                starts_of_both.push((0, 0));
            } else {
                let (left, right) = (starts(self, left_batch)?, starts(other, right_batch)?);
                starts_of_both = reserve(left.len())?;
                starts_of_both.extend(left.into_iter().zip(right));
            }
            let flipped = [left_flipped, right_flipped];
            left.matmul(&right, (rows, k, n), &starts_of_both, flipped)?
        };
        Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        }
        .recorded(&[self, other], |_| {
            Ok(Rule::Matmul(autograd::saved_matrices(self, other)?))
        })
    }

    /// Whether this tensor is all of its storage, in order, and has the given dtype.
    fn owns_all(&self, dtype: DType) -> bool {
        self.dtype() == dtype && self.is_contiguous() && self.storage.is_whole(self.numel())
    }

    /// The rows that an int64 tensor selects from the first dimension, if `take_rows` can copy
    /// them. None in unusual cases and for positions out of range: `resolve_index` handles those.
    fn whole_rows(&self, positions: &Self) -> Result<Option<Vec<usize>>, TensorError> {
        self.validate()?;
        positions.validate()?;
        if positions.dtype() != DType::Int64
            || positions.ndim() == 0
            || self.ndim() == 0
            || self.numel() == 0
            || !self.is_contiguous()
        {
            return Ok(None);
        }
        let positions = positions.dense()?;
        let positions = positions.cpu_values::<i64>().unwrap_or_default();
        let size = self.shape[0] as i64;
        let mut rows = reserve(positions.len())?;
        rows.extend(
            positions
                .iter()
                .map(|&row| if row < 0 { row + size } else { row } as usize),
        );
        let in_range = rows.iter().all(|&row| row < self.shape[0]);
        Ok(in_range.then_some(rows))
    }

    /// The given `rows`, which must be in range: positions in the first dimension. They replace
    /// it by dimensions of the shape `selected`. For matrices and contiguous tensors.
    fn take_rows(&self, rows: Vec<usize>, selected: &[usize]) -> Result<Self, TensorError> {
        self.validate()?;
        let shape = [selected, &self.shape[1..]].concat();
        let (_, strides) = layout(&shape)?;
        let width = self.shape[1..].iter().product();
        let steps = match self.strides[..] {
            [row, column] => [row, column],
            _ => [width, 1],
        };
        let storage = self.storage.read();
        Self {
            storage: storage.take_rows(self.offset, steps, &rows, width)?.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        }
        .recorded(&[self], |_| Ok(Rule::rows(rows)))
    }

    /// The values with the last two dimensions swapped, if only that makes them contiguous.
    fn flipped(&self) -> Result<Option<Self>, TensorError> {
        if self.ndim() < 2 || self.is_contiguous() {
            return Ok(None);
        }
        let flipped = self.detach().transpose(-1, -2)?;
        Ok(flipped.is_contiguous().then_some(flipped))
    }

    /// `self + other`, reusing the memory of `self`: a new result that nothing else refers to and
    /// whose operation did not save it.
    fn plus(self, other: &Self) -> Result<Self, TensorError> {
        let fits =
            broadcast_shape(&self.shape, &other.shape).is_ok_and(|shape| shape == self.shape);
        if !fits || !self.owns_all(other.dtype()) {
            return self.add(other);
        }
        self.add_in_place(&other.easy_to_add()?)?;
        Self {
            node: None,
            ..self.alias()
        }
        .recorded(&[&self, other], |_| Ok(Rule::Add))
    }

    /// The current values, which later writes do not change. Copied only if adding them would
    /// jump through memory, as for flipped tensors.
    fn easy_to_add(&self) -> Result<Self, TensorError> {
        self.validate()?;
        match self.strides.last() {
            Some(&step) if step > 1 => self.snapshot(),
            _ => Ok(Self {
                storage: self.storage.read().into(),
                ..self.detach()
            }),
        }
    }

    /// Add `other`, which must broadcast to the shape of `self` and have its dtype, to `self`,
    /// which must be contiguous and all of its storage.
    fn add_in_place(&self, other: &Self) -> Result<(), TensorError> {
        other.validate()?;
        let strides = broadcast_strides(&other.shape, &other.strides, self.ndim());
        let values = other.storage.read();
        self.storage
            .write(|storage| storage.add_in_place((&values, other.offset), &self.shape, &strides))
    }

    fn matmul_rank_error(&self, other: &Self) -> TensorError {
        TensorError(format!(
            "both arguments to matmul need to be at least 1D, but they are {}D and {}D",
            self.ndim(),
            other.ndim()
        ))
    }

    pub fn __matmul__(&self, other: &Self) -> Result<Self, TensorError> {
        self.matmul(other)
    }

    fn binary(&self, other: &Self, operation: BinaryOp) -> Result<Self, TensorError> {
        self.binary_as(other, operation, result_type(self, other)?)
    }

    /// `binary` with a result of the category of `dtype`.
    fn binary_as(
        &self,
        other: &Self,
        operation: BinaryOp,
        mut dtype: DType,
    ) -> Result<Self, TensorError> {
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
        if matches!(
            operation,
            BinaryOp::FloorDivide | BinaryOp::Remainder | BinaryOp::Fmod
        ) {
            // Only differences and products of the result have a derivative, not the result.
            autograd::reject("a rounded division", &[self, other])?;
            if category(dtype) < 2 {
                if dtype == DType::Bool {
                    dtype = DType::Int64;
                }
                // 256 is a zero in uint8.
                let zeros = other.to(dtype)?.compare_scalar(0, Comparison::Eq)?;
                let zeros = zeros.to(DType::Int64)?;
                if zeros.sum()?.is_truthy()? {
                    return Err(TensorError("ZeroDivisionError".into()));
                }
            }
        }
        if operation == BinaryOp::Div && category(dtype) < 2 {
            // True division promotes integer and bool inputs to the default dtype.
            dtype = default_dtype();
        }
        if dtype.is_complex() {
            use BinaryOp::*;
            if !matches!(
                operation,
                Add | Sub | Mul | Div | Pow | BitAnd | BitOr | BitXor
            ) {
                return Err(no_order(&format!("{operation:?}"), dtype));
            }
        }
        if category(dtype) >= 2 {
            let name = match operation {
                BinaryOp::BitAnd => Some("bitwise_and"),
                BinaryOp::BitOr => Some("bitwise_or"),
                BinaryOp::BitXor => Some("bitwise_xor"),
                _ => None,
            };
            if let Some(name) = name {
                return Err(TensorError(format!(
                    "\"{name}_cpu\" not implemented for '{}'",
                    torch_type_name(dtype)
                )));
            }
        }
        let keeps_bits = matches!(
            operation,
            BinaryOp::Mul | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor
        );
        if dtype.is_barebones() && !keeps_bits {
            return Err(barebones(&format!("{operation:?}"), dtype));
        }
        let result = self.elementwise(other, dtype, |left, right, layout| match layout {
            None => left.binary_contiguous(right, operation),
            Some(layout) => left.binary_broadcast(right, operation, layout),
        })?;
        result.recorded(&[self, other], |_| {
            Ok(match operation {
                BinaryOp::Add => Rule::Add,
                BinaryOp::Sub => Rule::Sub,
                BinaryOp::Div => Rule::Div(autograd::saved_quotient(self, other)?),
                BinaryOp::Mul => Rule::Mul(autograd::saved(self, other)?),
                BinaryOp::Pow => Rule::Pow(autograd::save_with_result(self, other)?),
                BinaryOp::Maximum => autograd::extremum_rule(self, other, Comparison::Lt)?,
                BinaryOp::Minimum => autograd::extremum_rule(self, other, Comparison::Gt)?,
                // `clamp` records itself, and bitwise operations reject floats.
                _ => {
                    return Err(TensorError(
                        "internal error: this operation has no derivative rule".into(),
                    ));
                }
            })
        })
    }

    /// The values of an operand converted to `dtype`, in `DType::wide` of it.
    fn operand_as(&self, dtype: DType) -> Result<Arc<Storage>, TensorError> {
        // Floats are not rounded twice, and other whole numbers wrap before the calculation.
        if dtype.wide() == dtype || category(dtype) >= 2 || self.dtype() == dtype {
            return self.storage_as(dtype.wide());
        }
        Ok(Arc::new(self.storage_as(dtype)?.cast(dtype.wide())?))
    }

    /// Convert both operands to `dtype`, then run `kernel` on them in `DType::wide`, either
    /// without a layout (equal shapes) or with the broadcast layout of the result.
    fn elementwise(
        &self,
        other: &Self,
        dtype: DType,
        kernel: impl Fn(&Storage, &Storage, Option<BroadcastLayout<'_>>) -> Result<Storage, TensorError>,
    ) -> Result<Self, TensorError> {
        // shortcut: operands are converted to a full copy first; fuse the cast into
        // the kernel if mixed-dtype performance matters.
        let (left, right) = (self.operand_as(dtype)?, other.operand_as(dtype)?);
        // The result of a comparison is bool already.
        let kernel = |left: &Storage, right: &Storage, layout: Option<BroadcastLayout<'_>>| {
            let result = kernel(left, right, layout)?;
            if dtype.wide() != dtype && result.dtype() == dtype.wide() {
                return result.cast(dtype);
            }
            Ok(result)
        };
        if check_same_shape(&self.shape, &other.shape).is_ok() {
            return Ok(Self {
                storage: kernel(&left, &right, None)?.into(),
                offset: 0,
                node: None,
                shape: self.shape.clone(),
                strides: layout(&self.shape)?.1,
            });
        }
        let shape = broadcast_shape(&self.shape, &other.shape)?;
        let (_, strides) = layout(&shape)?;
        let left_strides = self.broadcast_strides(shape.len())?;
        let right_strides = other.broadcast_strides(shape.len())?;
        let storage = kernel(
            &left,
            &right,
            Some(BroadcastLayout {
                shape: &shape,
                left_strides: &left_strides,
                right_strides: &right_strides,
            }),
        )?;
        Ok(Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        })
    }

    /// Elementwise comparison with type promotion and broadcasting, giving a bool tensor.
    pub fn compare(&self, other: &Self, comparison: Comparison) -> Result<Self, TensorError> {
        self.compare_as(other, comparison, result_type(self, other)?)
    }

    fn compare_as(
        &self,
        other: &Self,
        comparison: Comparison,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        self.validate()?;
        other.validate()?;
        if dtype.is_barebones() && !matches!(comparison, Comparison::Eq | Comparison::Ne) {
            return Err(barebones(&format!("{comparison:?}"), dtype));
        }
        if dtype.is_complex() && !matches!(comparison, Comparison::Eq | Comparison::Ne) {
            return Err(no_order(&format!("{comparison:?}"), dtype));
        }
        self.elementwise(other, dtype, |left, right, layout| {
            left.compare(right, comparison, layout)
        })
    }

    /// Compare with a plain number, using PyTorch's wrapped-number promotion.
    pub fn compare_scalar(
        &self,
        scalar: impl Into<Scalar>,
        comparison: Comparison,
    ) -> Result<Self, TensorError> {
        let scalar = scalar.into();
        let mut dtype = scalar_promoted(self.dtype(), scalar);
        if matches!(scalar, Scalar::Int(_)) && category(dtype) == 1 && !dtype.is_barebones() {
            dtype = DType::Int64; // The number may be too large for the dtype of the tensor.
        }
        let mut operand = self.scalar_operand(scalar)?;
        if dtype.is_half() {
            operand = operand.to(dtype)?;
        }
        self.compare_as(&operand, comparison, dtype)
    }

    /// Logical AND for bool, bitwise AND for int64; floats are rejected.
    pub fn bitwise_and(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::BitAnd)
    }

    /// Logical OR for bool, bitwise OR for int64; floats are rejected.
    pub fn bitwise_or(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::BitOr)
    }

    /// Logical XOR for bool, bitwise XOR for int64; floats are rejected.
    pub fn bitwise_xor(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::BitXor)
    }

    pub fn bitwise_and_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::BitAnd, false)
    }

    pub fn bitwise_or_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::BitOr, false)
    }

    pub fn bitwise_xor_scalar(&self, scalar: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(scalar.into(), BinaryOp::BitXor, false)
    }

    /// The value of a tensor with exactly one element. float32 values are widened to f64.
    pub fn item(&self) -> Result<Scalar, TensorError> {
        if self.numel() != 1 {
            return Err(TensorError(format!(
                "a Tensor with {} elements cannot be converted to Scalar",
                self.numel()
            )));
        }
        let dtype = self.dtype();
        let dense = self.storage_as(dtype.wide())?;
        let value = match dtype.wide() {
            DType::Bool => dense.cpu_values::<bool>().map(|v| Scalar::Bool(v[0])),
            DType::Int64 => dense.cpu_values::<i64>().map(|v| Scalar::Int(v[0])),
            DType::Float32 => dense
                .cpu_values::<f32>()
                .map(|v| Scalar::Float(v[0].into())),
            DType::Float64 => dense.cpu_values::<f64>().map(|v| Scalar::Float(v[0])),
            DType::Complex64 => dense
                .cpu_values::<Complex64>()
                .map(|v| Scalar::Complex(v[0].wide())),
            DType::Complex128 => dense
                .cpu_values::<Complex128>()
                .map(|v| Scalar::Complex(v[0])),
            _ => None,
        };
        if dtype == DType::UInt64 && matches!(value, Some(Scalar::Int(..0))) {
            return Err(TensorError(
                "the uint64 number does not fit in an int64".into(),
            ));
        }
        value.ok_or_else(|| TensorError("Tensor data is not on the CPU".into()))
    }

    /// The truth value of a one-element tensor, like Python's `bool(tensor)`.
    pub fn is_truthy(&self) -> Result<bool, TensorError> {
        match self.numel() {
            0 => Err(TensorError(
                "Boolean value of Tensor with no values is ambiguous".into(),
            )),
            1 => Ok(self
                .to(DType::Bool)?
                .cpu_values::<bool>()
                .is_some_and(|v| v[0])),
            _ => Err(TensorError(
                "Boolean value of Tensor with more than one value is ambiguous".into(),
            )),
        }
    }

    /// Strides that broadcast the data of `dense()` to `rank` dimensions.
    fn broadcast_strides(&self, rank: usize) -> Result<Vec<usize>, TensorError> {
        Ok(broadcast_strides(
            &self.shape,
            &layout(&self.shape)?.1,
            rank,
        ))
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

    /// `self // other`, rounded down. It has no derivative, and neither have the two below.
    pub fn floor_divide(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::FloorDivide)
    }

    /// The rest of `floor_divide`, with the sign of `other`.
    pub fn remainder(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Remainder)
    }

    /// The rest of the division rounded towards zero, with the sign of `self`.
    pub fn fmod(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary(other, BinaryOp::Fmod)
    }

    /// `self ** exponent`. Powers of integers wrap on overflow.
    pub fn pow(&self, exponent: &Self) -> Result<Self, TensorError> {
        self.binary(exponent, BinaryOp::Pow)
    }

    /// `self ** exponent`, faster for the usual exponents.
    pub fn pow_scalar(&self, exponent: impl Into<Scalar>) -> Result<Self, TensorError> {
        let exponent = exponent.into();
        let Ok(value) = exponent.real() else {
            return self.binary_scalar(exponent, BinaryOp::Pow, false);
        };
        if value < 0.0 && category(self.dtype()) < 2 && !matches!(exponent, Scalar::Float(_)) {
            return Err(TensorError(
                "Integers to negative integer powers are not allowed.".into(),
            ));
        }
        if category(self.dtype()) == 2 {
            if value == 2.0 {
                return self.square();
            } else if value == 3.0 {
                return self.activation("pow", Activation::Cube);
            } else if value == 0.5 {
                return self.sqrt();
            }
        } else if self.dtype().is_complex() && value == 2.0 {
            return self.square();
        } else if self.dtype().is_complex() && value == 0.5 {
            return self.sqrt();
        }
        self.binary_scalar(exponent, BinaryOp::Pow, false)
    }

    /// `base ** self`.
    pub fn rpow_scalar(&self, base: impl Into<Scalar>) -> Result<Self, TensorError> {
        self.binary_scalar(base.into(), BinaryOp::Pow, true)
    }

    /// The same numbers in a larger shape: dimensions of size 1 are repeated, -1 keeps a size.
    /// PyTorch returns a view, this a copy, so writing to one does not change the other.
    pub fn expand(&self, shape: &[isize]) -> Result<Self, TensorError> {
        self.validate()?;
        let Some(new) = shape.len().checked_sub(self.ndim()) else {
            return Err(TensorError(format!(
                "expand: the number of sizes provided ({}) must be greater or equal to the \
                 number of dimensions in the tensor ({})",
                shape.len(),
                self.ndim()
            )));
        };
        let mut sizes = Vec::with_capacity(shape.len());
        for (index, &size) in shape.iter().enumerate() {
            let old = index.checked_sub(new).map(|dim| self.shape[dim]);
            sizes.push(match (usize::try_from(size), old) {
                (Err(_), Some(old)) if size == -1 => old,
                (Ok(size), Some(old)) if size == old || old == 1 => size,
                (Ok(size), None) => size,
                _ => {
                    return Err(TensorError(format!(
                        "The expanded size of the tensor ({size}) must match the existing size \
                         ({old:?}) at dimension {index}. Target sizes: {shape:?}. Tensor sizes: {:?}",
                        self.shape
                    )));
                }
            });
        }
        let result = Self::zeros_dtype(sizes, self.dtype())?;
        if result.numel() > 0 {
            result.assign(&IndexTarget::View(result.alias()), &self.detach())?;
        }
        if category(self.dtype()) < 2 {
            return Ok(result);
        }
        result.recorded(&[self], |_| Ok(Rule::Copy))
    }

    /// Copies next to each other, `repeats` times in each dimension. More repeats than
    /// dimensions add new ones in front.
    pub fn repeat(&self, repeats: &[usize]) -> Result<Self, TensorError> {
        let Some(new) = repeats.len().checked_sub(self.ndim()) else {
            return Err(TensorError(
                "Number of dimensions of repeat dims can not be smaller than number of \
                 dimensions of tensor"
                    .into(),
            ));
        };
        let shape = [&vec![1; new], &self.shape[..]].concat();
        let (mut apart, mut together, mut joined) = (Vec::new(), Vec::new(), Vec::new());
        for (&size, &repeats) in shape.iter().zip(repeats) {
            let product = size
                .checked_mul(repeats)
                .ok_or_else(|| TensorError("repeat: the result is too large".into()))?;
            apart.extend([1, size as isize]);
            together.extend([repeats as isize, size as isize]);
            joined.push(product as isize);
        }
        self.reshape(&apart)?.expand(&together)?.reshape(&joined)
    }

    /// The elements at the positions `index` along `dim`: `result[i][j] = self[index[i][j]][j]`
    /// for `dim` 0. `index` is int64 or int32 and no larger than `self` in the other dimensions.
    pub fn gather(&self, dim: isize, index: &Self) -> Result<Self, TensorError> {
        self.validate()?;
        index.validate()?;
        if !matches!(index.dtype(), DType::Int32 | DType::Int64) && index.numel() > 0 {
            return Err(TensorError(
                "gather(): Expected dtype int32/int64 for index".into(),
            ));
        }
        let dim = wrap_dim(dim, self.ndim().max(1))?;
        if index.ndim().max(1) != self.ndim().max(1) && index.numel() > 0 {
            return Err(TensorError(
                "Index tensor must have the same number of dimensions as input tensor".into(),
            ));
        }
        let fits =
            |(axis, (&wanted, &size)): (usize, (&usize, &usize))| axis == dim || wanted <= size;
        if index.numel() > 0 && !index.shape.iter().zip(&self.shape).enumerate().all(fits) {
            return Err(TensorError(format!(
                "Size does not match at dimension {dim} expected index {:?} to be no larger than \
                 self {:?} apart from dimension {dim}",
                index.shape, self.shape
            )));
        }
        // The place in a contiguous tensor: first of each row of the index, with position 0 along
        // `dim`, then of its elements. A tensor without dimensions has the stride 0.
        let mut strides = layout(&self.shape)?.1;
        let (size, stride) = match self.ndim() {
            0 => (1, 0),
            _ => (self.shape[dim], std::mem::take(&mut strides[dim])),
        };
        let axes: Vec<_> = index.shape.iter().copied().zip(strides).collect();
        let (starts, (width, step)) = match axes.split_last() {
            // There may be a huge number of empty rows.
            _ if index.numel() == 0 => (Vec::new(), (0, 0)),
            Some((&last, axes)) => (axis_offsets(axes)?, last),
            None => (vec![0], (index.numel(), 0)),
        };
        let positions = index.storage_as(DType::Int64)?;
        let positions = positions.cpu_values::<i64>().unwrap_or_default();
        // Negative ones are too large as well.
        let fits = |&position: &i64| (position as u64) < size as u64;
        if !backend::all(positions, fits)? {
            let position = positions.iter().find(|&position| !fits(position));
            return Err(TensorError(format!(
                "index {} is out of bounds for dimension {dim} with size {size}",
                position.unwrap_or(&0)
            )));
        }
        let row = |row: usize| {
            let positions = positions[row * width..][..width].iter().enumerate();
            let start = starts[row];
            positions
                .map(move |(column, &position)| start + column * step + position as usize * stride)
        };
        let input = self.dense()?;
        let tracked = autograd::tracks(&[self]);
        let mut offsets = Vec::new();
        let storage = if tracked {
            offsets = collect_rows(
                (positions.len(), width),
                no_output(),
                backend::COSTLY,
                |first, output, _| {
                    for index in first..first + output.len() / width {
                        output.extend(row(index));
                    }
                },
            )?;
            input.gather(&offsets)?
        } else {
            input.gather_rows((positions.len(), width), row)?
        };
        Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape: index.shape.clone(),
            strides: layout(&index.shape)?.1,
        }
        .recorded(&[self], |_| Ok(Rule::elements(offsets)))
    }

    /// The largest elements along `dim`, and their positions. Unlike `amax`, only the first of
    /// equal elements receives the gradient.
    pub fn max_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self), TensorError> {
        self.extremum_dim(dim, keepdim, true)
    }

    /// The smallest elements along `dim`, and their positions.
    pub fn min_dim(&self, dim: isize, keepdim: bool) -> Result<(Self, Self), TensorError> {
        self.extremum_dim(dim, keepdim, false)
    }

    fn extremum_dim(
        &self,
        dim: isize,
        keepdim: bool,
        largest: bool,
    ) -> Result<(Self, Self), TensorError> {
        let numbers = match self.dtype() {
            DType::Bool => self.to(DType::Int64)?,
            _ => self.alias(),
        };
        let name = if largest { "argmax" } else { "argmin" };
        let positions = numbers.arg_extremum(name, Some(dim), true)?;
        let values = self.gather(dim, &positions)?;
        if keepdim || self.ndim() == 0 {
            return Ok((values, positions));
        }
        Ok((
            values.squeeze_dims(&[dim])?,
            positions.squeeze_dims(&[dim])?,
        ))
    }

    /// The elements in order along `dim`, and their positions. Equal elements keep their order, and
    /// NaN counts as the largest.
    pub fn sort(&self, dim: isize, descending: bool) -> Result<(Self, Self), TensorError> {
        self.first_sorted(dim, descending, usize::MAX)
    }

    /// The first `count` elements of `sort`, or all if there are fewer, without sorting the rest.
    pub(crate) fn first_sorted(
        &self,
        dim: isize,
        descending: bool,
        count: usize,
    ) -> Result<(Self, Self), TensorError> {
        self.validate()?;
        let axis = wrap_dim(dim, self.ndim().max(1))?;
        if self.ndim() == 0 {
            return Ok((self.alias(), Self::zeros_dtype(vec![], DType::Int64)?));
        }
        let rows = self.detach().transpose(dim, -1)?;
        let mut shape = rows.shape.clone();
        let len = std::mem::take(&mut shape[self.ndim() - 1]);
        let count = count.min(len);
        shape[self.ndim() - 1] = count;
        let positions = if self.numel() == 0 || count == 0 {
            Vec::new()
        } else {
            order::first_positions(&*rows.dense()?, len, count, descending)?
        };
        let positions = Self::from_vec(positions, shape)?
            .transpose(axis as isize, -1)?
            .contiguous()?;
        Ok((self.gather(dim, &positions)?, positions))
    }

    /// The sums of all elements up to each one along `dim`; no bool tensors. Smaller integers
    /// give int64.
    pub fn cumsum(&self, dim: isize) -> Result<Self, TensorError> {
        self.validate()?;
        if category(self.dtype()) == 1 && self.dtype() != DType::Int64 {
            return self.to(DType::Int64)?.cumsum(dim);
        }
        let axis = wrap_dim(dim, self.ndim().max(1))?;
        self.cumsum_along(axis, false)?
            .recorded(&[self], |_| Ok(Rule::Cumsum(axis, false)))
    }

    fn cumsum_along(&self, dim: usize, reverse: bool) -> Result<Self, TensorError> {
        let sizes = self.shape.get(dim..).unwrap_or_default();
        let (len, inner) = match sizes {
            [len, inner @ ..] if self.numel() > 0 => (*len, inner.iter().product()),
            _ => (1, 1),
        };
        Ok(Self {
            storage: self.dense()?.cumsum(len, inner, reverse)?.into(),
            offset: 0,
            node: None,
            shape: self.shape.clone(),
            strides: layout(&self.shape)?.1,
        })
    }

    /// The variance over `dims` (all dimensions when empty): the squared distances from the mean,
    /// divided by their number minus `correction`.
    pub fn var_dims(
        &self,
        dims: &[isize],
        correction: f64,
        keepdim: bool,
    ) -> Result<Self, TensorError> {
        if category(self.dtype()) < 2 {
            return Err(TensorError(
                "std and var only support floating point and complex dtypes".into(),
            ));
        }
        if self.dtype().is_complex() {
            // The squared distance from the mean, in both directions.
            let [re, im] = [self.real()?, self.imag()?];
            let re = re.var_dims(dims, correction, keepdim)?;
            return re.add(&im.var_dims(dims, correction, keepdim)?);
        }
        if self.dtype().is_half() {
            let single = self.to(DType::Float32)?;
            return single.var_dims(dims, correction, keepdim)?.to(self.dtype());
        }
        let mean = self.mean_dims(dims, true)?;
        let count = self.numel() as f64 / mean.numel().max(1) as f64;
        self.sub(&mean)?
            .square()?
            .sum_dims(dims, keepdim)?
            .div_scalar((count - correction).max(0.0))
    }

    /// The standard deviation, the square root of `var_dims`.
    pub fn std_dims(
        &self,
        dims: &[isize],
        correction: f64,
        keepdim: bool,
    ) -> Result<Self, TensorError> {
        if self.dtype().is_half() && !self.dtype().is_complex() {
            let single = self.to(DType::Float32)?;
            return single.std_dims(dims, correction, keepdim)?.to(self.dtype());
        }
        let variance = self.var_dims(dims, correction, keepdim)?;
        if !variance.requires_grad() {
            return variance.sqrt();
        }
        // The derivative at 0 counts as 0, like in PyTorch, instead of infinity.
        let zeros = variance.compare_scalar(0i64, Comparison::Eq)?;
        let constant = Self::zeros_dtype(Vec::new(), variance.dtype())?;
        let inner = Self::where_cond(
            &zeros,
            &Self::ones_dtype(Vec::new(), variance.dtype())?,
            &variance,
        )?;
        Self::where_cond(&zeros, &constant, &inner.sqrt()?)
    }

    /// The zero-dimensional operand that gives `scalar` its PyTorch promotion behavior.
    fn scalar_operand(&self, scalar: Scalar) -> Result<Self, TensorError> {
        match scalar {
            // A bool never outranks a tensor; keeping it bool preserves the
            // bool-subtraction errors, and zero-dimensional bool never widens.
            Scalar::Bool(_) => scalar_tensor(scalar, DType::Bool),
            // `elementwise` rounds or wraps the number if necessary.
            _ => scalar_tensor(scalar, scalar_promoted(self.dtype(), scalar).wide()),
        }
    }

    fn binary_scalar(
        &self,
        scalar: Scalar,
        operation: BinaryOp,
        reversed: bool,
    ) -> Result<Self, TensorError> {
        let mut operand = self.scalar_operand(scalar)?;
        let dtype = scalar_promoted(self.dtype(), scalar);
        let exact = matches!(
            operation,
            BinaryOp::Mul | BinaryOp::Div | BinaryOp::FloorDivide
        );
        if dtype.is_half() && !exact {
            // As in PyTorch, the other operations round the number first.
            operand = operand.to(dtype)?;
        }
        if reversed {
            operand.binary_as(self, operation, dtype)
        } else {
            self.binary_as(&operand, operation, dtype)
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
        let result = no_grad(|| self.binary_scalar(Scalar::Int(1), BinaryOp::Div, true))?
            .recorded(&[self], |result| {
                Ok(Rule::Reciprocal(autograd::save(result)?))
            })?;
        match scalar.into() {
            Scalar::Int(1) | Scalar::Float(1.0) => Ok(result),
            scalar => result.mul_scalar(scalar),
        }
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
        assert_eq!(ew_add(&a, &b).unwrap(), vec![5.0, 7.0, 9.0]);
        assert_eq!(ew_sub(&b, &a).unwrap(), vec![3.0, 3.0, 3.0]);
        assert_eq!(ew_mul(&a, &b).unwrap(), vec![4.0, 10.0, 18.0]);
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
        assert_eq!(scalar.strides, Vec::<usize>::new());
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
