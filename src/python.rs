//! Optional Python adapter; tensor computation stays in the native core.

use crate::backend::{BinaryOp, Bytes, for_dtype};
use crate::optim::NamedTensors;
use crate::{
    Accumulation, Adam, AdamOptions, Comparison, Complex, Complex128, DType, Draw, MatrixOperation,
    Optimizer, Reduction, Scalar, Sgd, SgdOptions, Special, SpecialPair, Tensor, TensorError,
    TensorIndex,
};
use pyo3::IntoPyObjectExt;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyOverflowError, PyRuntimeError, PyTypeError,
    PyUserWarning, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyBytes, PyComplex, PyDict, PyEllipsis, PyFloat, PyInt, PyIterator, PyList, PyMapping,
    PySlice, PyTuple,
};
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) mod autograd;
mod nn;
mod sparse;

/// How the errors for missing derivatives start.
const MISSING: &str = "the derivative for ";

impl From<TensorError> for PyErr {
    fn from(error: TensorError) -> Self {
        let message = error.to_string();
        if let Some(error) = autograd::original(&message) {
            return error;
        }
        if message.starts_with(MISSING) {
            return PyNotImplementedError::new_err(message);
        }
        PyValueError::new_err(message)
    }
}

/// The result of a kernel that has no rule for its derivative: only `backward` fails.
fn underived(
    name: &str,
    inputs: &[&Tensor],
    compute: impl FnOnce() -> Result<Tensor, TensorError>,
) -> PyResult<Tensor> {
    let result = crate::no_grad(compute)?;
    Ok(match inputs.iter().any(|input| input.requires_grad()) {
        // All inputs, so that a gradient for any of them is an error.
        true => result.without_derivative(inputs, name)?,
        false => result,
    })
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map_or_else(|_| "?".into(), |name| name.to_string())
}

/// A number of NumPy, such as `numpy.int64(3)`, as one of Python. None for anything else, also arrays.
fn numpy_number<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let module = value.get_type().getattr("__module__")?;
    if !module.eq("numpy")? || !value.hasattr("dtype")? || value.hasattr("__len__")? {
        return Ok(None);
    }
    match value.getattr("dtype")?.getattr("kind")?.extract()? {
        'b' | 'i' | 'u' => value.call_method0("item").map(Some),
        // `numpy.longdouble` has an `item` of its own type.
        'f' => value.call_method0("__float__").map(Some),
        'c' => value.call_method0("__complex__").map(Some),
        // Dates and times are not numbers.
        _ => Ok(None),
    }
}

fn is_int(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let exact = |value: &Bound<'_, PyAny>| {
        value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>()
    };
    Ok(exact(value) || numpy_number(value)?.is_some_and(|value| exact(&value)))
}

/// One reduction dim: an int, but not a bool (as in PyTorch).
fn int_dim(value: &Bound<'_, PyAny>) -> PyResult<isize> {
    if !is_int(value)? {
        return Err(PyTypeError::new_err(format!(
            "dim must be an int or a sequence of ints, not {}",
            type_name(value)
        )));
    }
    value.extract()
}

/// An optimizer setting. Tensors are rejected, although they convert to a float: PyTorch
/// follows later changes to such a tensor, and a copied value would not.
fn setting(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if value.is_instance_of::<Tensor>() {
        return Err(PyTypeError::new_err("must be real number, not Tensor"));
    }
    value.extract()
}

fn two_settings(values: &Bound<'_, PyAny>) -> PyResult<[f64; 2]> {
    let [first, second]: [Bound<'_, PyAny>; 2] = values.extract()?;
    Ok([setting(&first)?, setting(&second)?])
}

/// The argument `name` as an int, but not a bool.
fn only_int(value: &Bound<'_, PyAny>, name: &str) -> PyResult<isize> {
    if !is_int(value)? {
        return Err(PyTypeError::new_err(format!(
            "argument '{name}': must be int, not {}",
            type_name(value)
        )));
    }
    value.extract()
}

fn diagonal(value: &Bound<'_, PyAny>) -> PyResult<isize> {
    only_int(value, "diagonal")
}

/// Negative numbers become 0, which `multinomial` rejects.
fn num_samples(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    Ok(only_int(value, "num_samples")?.max(0) as usize)
}

/// The `dim` of `cat`, `stack` and `argmax`: one int, so None and sequences are rejected.
struct JoinDim(isize);

impl<'py> FromPyObject<'_, 'py> for JoinDim {
    type Error = PyErr;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        only_int(&value, "dim").map(Self)
    }
}

/// Reduction dims from None (every dim), an int, or a list or tuple of ints.
fn dims(dim: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<isize>> {
    let Some(dim) = dim else {
        return Ok(Vec::new());
    };
    if let Ok(list) = dim.cast::<PyList>() {
        return list.iter().map(|item| int_dim(&item)).collect();
    }
    if let Ok(tuple) = dim.cast::<PyTuple>() {
        return tuple.iter().map(|item| int_dim(&item)).collect();
    }
    Ok(vec![int_dim(dim)?])
}

/// Sizes or dims given either as separate ints (`t.reshape(2, 3)`) or as one
/// list or tuple (`t.reshape((2, 3))`), like PyTorch.
fn int_args(args: &Bound<'_, PyTuple>) -> PyResult<Vec<isize>> {
    if args.is_empty() {
        return Err(PyTypeError::new_err(
            "missing required shape or dims arguments",
        ));
    }
    if args.len() == 1 {
        let first = args.get_item(0)?;
        if first.is_instance_of::<PyList>() || first.is_instance_of::<PyTuple>() {
            return first.try_iter()?.map(|item| int_dim(&item?)).collect();
        }
    }
    args.iter().map(|item| int_dim(&item)).collect()
}

/// A slice bound: None, or an int clamped into `isize`, as Python clamps any size.
fn slice_bound(value: Bound<'_, PyAny>) -> PyResult<Option<isize>> {
    if value.is_none() {
        return Ok(None);
    }
    match value.extract::<i128>() {
        Ok(bound) => Ok(Some(
            bound.clamp(isize::MIN as i128, isize::MAX as i128) as isize
        )),
        Err(error) if error.is_instance_of::<PyOverflowError>(value.py()) => {
            Ok(Some(if value.lt(0)? { isize::MIN } else { isize::MAX }))
        }
        Err(error) => Err(error),
    }
}

/// An integer index, from a Python int or any object with `__index__` (such as NumPy ints).
fn int_index(item: &Bound<'_, PyAny>) -> PyResult<isize> {
    item.extract::<isize>().map_err(|error| {
        if error.is_instance_of::<PyOverflowError>(item.py()) {
            // PyTorch reports integer indices outside int64 as a ValueError.
            PyValueError::new_err("Overflow when unpacking long long")
        } else {
            error
        }
    })
}

/// The value of a Python or NumPy bool. NumPy's converts to an integer, but only means one.
fn bool_value(item: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
    if let Ok(flag) = item.cast::<PyBool>() {
        return Ok(Some(flag.is_true()));
    }
    let numpy = matches!(type_name(item).as_str(), "bool" | "bool_")
        && item.get_type().module()? == "numpy";
    numpy.then(|| item.is_truthy()).transpose()
}

/// One parsed item of a Python index. Index tensors are copied, so that they stay valid
/// when the indexed tensor itself is assigned to.
enum IndexItem {
    Basic(TensorIndex<'static>),
    Tensor(Tensor),
}

impl IndexItem {
    fn as_index(&self) -> TensorIndex<'_> {
        match self {
            Self::Basic(index) => *index,
            Self::Tensor(tensor) => TensorIndex::Tensor(tensor),
        }
    }
}

/// The items of a Python index: those of a tuple, or the single key.
fn index_items(key: &Bound<'_, PyAny>) -> PyResult<Vec<IndexItem>> {
    if let Ok(tuple) = key.cast::<PyTuple>() {
        return tuple.iter().map(|item| index_item(&item)).collect();
    }
    if let Ok(list) = key.cast::<PyList>()
        && list.iter().any(|item| is_sequence(&item))
    {
        // PyTorch 2.9.1 reads this as a tuple, but warns that it will change.
        return Err(PyTypeError::new_err(
            "a nested list is ambiguous as an index: use a tuple of lists to index several \
                 dimensions, or an int64 or bool tensor to index one",
        ));
    }
    Ok(vec![index_item(key)?])
}

fn is_sequence(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>()
}

/// Collect the leaves of a nested list and its shape, rejecting ragged lists.
fn list_leaves<'py>(
    value: &Bound<'py, PyAny>,
    depth: usize,
    shape: &mut Vec<usize>,
    leaves: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<()> {
    let ragged = || PyValueError::new_err("an index list must not be ragged");
    if !is_sequence(value) {
        if depth != shape.len() {
            return Err(ragged());
        }
        leaves.push(value.clone());
        return Ok(());
    }
    if depth == 64 {
        return Err(PyValueError::new_err(
            "too many dimensions in an index list",
        ));
    }
    let len = value.len()?;
    if depth == shape.len() && leaves.is_empty() {
        shape.push(len);
    } else if shape.get(depth) != Some(&len) {
        return Err(ragged());
    }
    value
        .try_iter()?
        .try_for_each(|item| list_leaves(&item?, depth + 1, shape, leaves))
}

/// A (nested) list as an index tensor: bool if every item is a bool, otherwise int64.
fn list_index(list: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let (mut shape, mut leaves) = (Vec::new(), Vec::new());
    list_leaves(list, 0, &mut shape, &mut leaves)?;
    let flags = leaves
        .iter()
        .map(bool_value)
        .collect::<PyResult<Option<Vec<bool>>>>()?;
    if let Some(flags) = flags.filter(|flags| !flags.is_empty()) {
        return Ok(Tensor::from_vec(flags, shape)?);
    }
    let positions = leaves
        .iter()
        .map(|item| match bool_value(item)? {
            Some(flag) => Ok(i64::from(flag)),
            None => Ok(int_index(item)? as i64),
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Tensor::from_vec(positions, shape)?)
}

/// One item of a Python index, as PyTorch accepts it.
fn index_item(item: &Bound<'_, PyAny>) -> PyResult<IndexItem> {
    if let Ok(tensor) = item.cast::<Tensor>() {
        return Ok(IndexItem::Tensor(tensor.borrow().alias()));
    }
    if is_sequence(item) {
        return list_index(item).map(IndexItem::Tensor);
    }
    basic_index(item).map(IndexItem::Basic)
}

/// An integer, slice, None, ellipsis or bool index.
fn basic_index(item: &Bound<'_, PyAny>) -> PyResult<TensorIndex<'static>> {
    // PyTorch reads a NumPy bool as a bool in a list, but as an integer on its own.
    if let Ok(flag) = item.cast::<PyBool>() {
        return Ok(TensorIndex::Bool(flag.is_true()));
    }
    if item.is_instance_of::<PyInt>() || item.hasattr("__index__")? {
        return Ok(TensorIndex::Select(int_index(item)?));
    }
    if item.is_none() {
        return Ok(TensorIndex::NewAxis);
    }
    if item.is_instance_of::<PyEllipsis>() {
        return Ok(TensorIndex::Ellipsis);
    }
    if let Ok(slice) = item.cast::<PySlice>() {
        let step = match slice_bound(slice.getattr("step")?)? {
            None => 1,
            Some(0) => return Err(PyValueError::new_err("slice step cannot be zero")),
            Some(step) if step < 0 => {
                return Err(PyValueError::new_err("step must be greater than zero"));
            }
            Some(step) => step,
        };
        return Ok(TensorIndex::Slice {
            start: slice_bound(slice.getattr("start")?)?,
            stop: slice_bound(slice.getattr("stop")?)?,
            step,
        });
    }
    if item.is_instance_of::<PyFloat>() {
        return Err(PyIndexError::new_err(
            "only integers, slices (`:`), ellipsis (`...`), None and long or byte Variables are \
             valid indices (got float)",
        ));
    }
    Err(PyTypeError::new_err(format!(
        "unsupported index type {}; use integers, slices, None, `...`, bools, lists, or int64 \
         or bool tensors",
        type_name(item)
    )))
}

/// The tensor-tensor and tensor-number forms of one binary operation.
trait TensorOp: Fn(&Tensor, &Tensor) -> Result<Tensor, TensorError> {}
impl<F: Fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>> TensorOp for F {}
trait ScalarOp: Fn(&Tensor, Scalar) -> Result<Tensor, TensorError> {}
impl<F: Fn(&Tensor, Scalar) -> Result<Tensor, TensorError>> ScalarOp for F {}

/// A Tensor or a Python bool, int, float or complex operand.
enum Operand<'py> {
    Tensor(PyRef<'py, Tensor>),
    Scalar(Scalar),
}

/// Parse an operand, which can be a number of NumPy; `None` for any other type.
fn operand<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Operand<'py>>> {
    Ok(match python_operand(value)? {
        None => match numpy_number(value)? {
            Some(number) => python_operand(&number)?,
            None => None,
        },
        found => found,
    })
}

/// Parse a Tensor or a number of Python; `None` for any other type.
fn python_operand<'py>(value: &Bound<'py, PyAny>) -> PyResult<Option<Operand<'py>>> {
    if let Ok(tensor) = value.extract::<PyRef<'py, Tensor>>() {
        return Ok(Some(Operand::Tensor(tensor)));
    }
    // bool is a subclass of int in Python, so it is checked first.
    let scalar = if let Ok(flag) = value.cast::<PyBool>() {
        Scalar::Bool(flag.is_true())
    } else if value.is_instance_of::<PyInt>() {
        // shortcut: ints outside int64 raise OverflowError, where PyTorch wraps them.
        Scalar::Int(value.extract()?)
    } else if value.is_instance_of::<PyFloat>() {
        Scalar::Float(value.extract()?)
    } else if let Ok(value) = value.cast::<PyComplex>() {
        Scalar::Complex(Complex::new(value.real(), value.imag()))
    } else {
        return Ok(None);
    };
    Ok(Some(Operand::Scalar(scalar)))
}

/// A clamp bound: absent or None, otherwise a Tensor or a number.
fn optional_operand<'py>(bound: Option<&Bound<'py, PyAny>>) -> PyResult<Option<Operand<'py>>> {
    bound
        .filter(|value| !value.is_none())
        .map(|value| required_operand(value, "clamp bound"))
        .transpose()
}

fn required_operand<'py>(value: &Bound<'py, PyAny>, role: &str) -> PyResult<Operand<'py>> {
    operand(value)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{role} must be a Tensor or a Python bool, int, float or complex"
        ))
    })
}

/// Apply `tensor_op` to a Tensor operand or `scalar_op` to a Python bool, int
/// or float; `None` for any other operand type.
fn dispatch(
    this: &Tensor,
    other: &Bound<'_, PyAny>,
    tensor_op: impl TensorOp,
    scalar_op: impl ScalarOp,
) -> PyResult<Option<Tensor>> {
    Ok(match operand(other)? {
        Some(Operand::Tensor(tensor)) => Some(tensor_op(this, &tensor)?),
        Some(Operand::Scalar(scalar)) => Some(scalar_op(this, scalar)?),
        None => None,
    })
}

/// `torch.where(condition, input, other)` where `input` and `other` may be numbers.
fn where_any(condition: &Tensor, input: Operand<'_>, other: Operand<'_>) -> PyResult<Tensor> {
    let number =
        |scalar, dtype| crate::checked_scalar_tensor(scalar, crate::scalar_promoted(dtype, scalar));
    Ok(match (input, other) {
        (Operand::Tensor(input), Operand::Tensor(other)) => {
            Tensor::where_cond(condition, &input, &other)?
        }
        (Operand::Tensor(input), Operand::Scalar(other)) => {
            Tensor::where_cond(condition, &input, &number(other, input.dtype())?)?
        }
        (Operand::Scalar(input), Operand::Tensor(other)) => {
            Tensor::where_cond(condition, &number(input, other.dtype())?, &other)?
        }
        // Two numbers take the default dtype of the higher category.
        (Operand::Scalar(input), Operand::Scalar(other)) => Tensor::where_cond(
            condition,
            &number(input, DType::Bool)?,
            &number(other, DType::Bool)?,
        )?,
    })
}

/// `torch.where(condition, input, other)`.
#[pyfunction]
#[pyo3(name = "where")]
fn py_where(
    condition: PyRef<'_, Tensor>,
    input: &Bound<'_, PyAny>,
    other: &Bound<'_, PyAny>,
) -> PyResult<Tensor> {
    where_any(
        &condition,
        required_operand(input, "input")?,
        required_operand(other, "other")?,
    )
}

/// The tensors of a list or tuple, with PyTorch's errors for anything else.
fn tensor_list<'py>(
    tensors: &Bound<'py, PyAny>,
    function: &str,
) -> PyResult<Vec<PyRef<'py, Tensor>>> {
    if !tensors.is_instance_of::<PyList>() && !tensors.is_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err(format!(
            "{function}(): argument 'tensors' (position 1) must be tuple of Tensors, not {}",
            type_name(tensors)
        )));
    }
    tensors
        .try_iter()?
        .enumerate()
        .map(|(position, item)| {
            let item = item?;
            item.extract().map_err(|_| {
                PyTypeError::new_err(format!(
                    "expected Tensor as element {position} in argument 0, but got {}",
                    type_name(&item)
                ))
            })
        })
        .collect()
}

/// `torch.cat(tensors, dim=0)`.
#[pyfunction]
#[pyo3(name = "cat", signature = (tensors, dim = JoinDim(0)))]
fn py_cat(tensors: &Bound<'_, PyAny>, dim: JoinDim) -> PyResult<Tensor> {
    let tensors = tensor_list(tensors, "cat")?;
    let tensors: Vec<&Tensor> = tensors.iter().map(|tensor| &**tensor).collect();
    Ok(Tensor::cat(&tensors, dim.0)?)
}

/// `torch.stack(tensors, dim=0)`.
#[pyfunction]
#[pyo3(name = "stack", signature = (tensors, dim = JoinDim(0)))]
fn py_stack(tensors: &Bound<'_, PyAny>, dim: JoinDim) -> PyResult<Tensor> {
    let tensors = tensor_list(tensors, "stack")?;
    let tensors: Vec<&Tensor> = tensors.iter().map(|tensor| &**tensor).collect();
    Ok(Tensor::stack(&tensors, dim.0)?)
}

/// Method form (`t.add(x)`): unsupported operand types raise TypeError.
fn method(
    this: &Tensor,
    other: &Bound<'_, PyAny>,
    tensor_op: impl TensorOp,
    scalar_op: impl ScalarOp,
) -> PyResult<Tensor> {
    dispatch(this, other, tensor_op, scalar_op)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "unsupported operand type: {}",
            other
                .get_type()
                .name()
                .map_or_else(|_| "?".into(), |name| name.to_string())
        ))
    })
}

fn compare_method(
    this: &Tensor,
    other: &Bound<'_, PyAny>,
    comparison: Comparison,
) -> PyResult<Tensor> {
    method(
        this,
        other,
        |a, b| a.compare(b, comparison),
        |a, s| a.compare_scalar(s, comparison),
    )
}

/// Operator form (`t + x`): unsupported operand types return NotImplemented,
/// so Python raises its usual TypeError.
fn operator(
    this: &Tensor,
    other: &Bound<'_, PyAny>,
    tensor_op: impl TensorOp,
    scalar_op: impl ScalarOp,
) -> PyResult<Py<PyAny>> {
    let py = other.py();
    Ok(match dispatch(this, other, tensor_op, scalar_op)? {
        Some(result) => Py::new(py, result)?.into_any(),
        None => py.NotImplemented(),
    })
}

/// In-place form (`t += x`): the result must fit the shape and dtype kind of `t`.
fn in_place(
    slf: &Bound<'_, Tensor>,
    other: &Bound<'_, PyAny>,
    symbol: &str,
    tensor_op: impl TensorOp,
    scalar_op: impl ScalarOp,
) -> PyResult<()> {
    let this = slf.borrow();
    let recorded = match other.cast::<Tensor>() {
        Ok(other) => crate::autograd::tracks(&[&this, &other.borrow()]),
        Err(_) => crate::autograd::tracks(&[&this]),
    };
    let result = if recorded {
        dispatch(&this, other, tensor_op, scalar_op)?
    } else {
        crate::no_grad(|| dispatch(&this, other, tensor_op, scalar_op))?
    };
    let Some(result) = result else {
        return Err(PyTypeError::new_err(format!(
            "unsupported operand type(s) for {symbol}: 'Tensor' and '{}'",
            type_name(other)
        )));
    };
    if recorded {
        crate::autograd::check_replaceable(&this, None)?;
    }
    if crate::category(result.dtype()) > crate::category(this.dtype()) {
        return Err(PyValueError::new_err(format!(
            "result type {} can't be cast to the desired output type {}",
            crate::torch_type_name(result.dtype()),
            crate::torch_type_name(this.dtype())
        )));
    }
    if result.shape != this.shape {
        return Err(PyValueError::new_err(format!(
            "output with shape {:?} doesn't match the broadcast shape {:?}",
            this.shape, result.shape
        )));
    }
    if let Ok(other) = other.cast::<Tensor>()
        && this.partially_overlaps(&other.borrow())
    {
        return Err(PyValueError::new_err(crate::OVERLAP));
    }
    let result = if result.dtype() == this.dtype() {
        result
    } else {
        result.to(this.dtype())?
    };
    if recorded {
        // The object takes over the recorded result, because the graph needs the old values.
        drop(this);
        return autograd::take_over(slf, result);
    }
    Ok(this.overwrite(result)?)
}

impl Tensor {
    /// A copy of the real parts, with PyTorch's warning.
    fn without_imaginary(&self, py: Python<'_>) -> PyResult<Self> {
        let warning = c"Casting complex values to real discards the imaginary part";
        PyErr::warn(py, &py.get_type::<PyUserWarning>(), warning, 1)?;
        Ok(self.real()?.clone())
    }

    /// `item`, with the error of Python's `float(tensor)` and `int(tensor)`.
    fn python_scalar(&self) -> PyResult<Scalar> {
        self.item().map_err(|_| {
            PyValueError::new_err("only one element tensors can be converted to Python scalars")
        })
    }
}

/// The attributes that a program added to a tensor, for pickle, or None.
fn added_attributes<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    let attributes = tensor.getattr("__dict__")?;
    Ok((!attributes.is_empty()?).then_some(attributes))
}

#[pymethods]
impl Tensor {
    /// Values must already match `dtype`; element conversion raises TypeError.
    #[new]
    #[pyo3(signature = (*args, data = None, shape = None, dtype = None))]
    fn py_new(
        args: &Bound<'_, PyTuple>,
        data: Option<Bound<'_, PyAny>>,
        shape: Option<Vec<usize>>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        if data.is_some() && !args.is_empty() {
            return Err(PyTypeError::new_err("Tensor() got its data twice"));
        }
        let named = data
            .map(|data| PyTuple::new(args.py(), [data]))
            .transpose()?;
        let args = named.as_ref().unwrap_or(args);
        // `Tensor(2, 3)` is a tensor of this shape, which PyTorch leaves unfilled.
        let sizes = match args.iter().next() {
            Some(first) if args.len() == 1 && type_name(&first) == "Size" => {
                Some(first.extract::<Vec<usize>>()?)
            }
            Some(first)
                if first.is_instance_of::<PyBool>()
                    || first.hasattr("__len__")?
                    || !first.hasattr("__index__")? =>
            {
                None
            }
            _ => Some(args.extract::<Vec<usize>>()?),
        };
        if let Some(mut sizes) = sizes
            && shape.is_none()
        {
            if args.is_empty() {
                sizes.push(0);
            }
            return Ok(Self::zeros_dtype(sizes, dtype_or_default(dtype)?)?);
        }
        if args.is_empty() || args.len() > 3 {
            return Err(PyTypeError::new_err(
                "Tensor() takes a shape, or data and optionally its shape and dtype",
            ));
        }
        let (data, given) = (args.get_item(0)?, args.get_item(1).ok());
        let shape = match given {
            Some(shape) => shape.extract()?,
            None => shape,
        };
        let given = args.get_item(2).ok();
        let given: Option<String> = given.map(|dtype| dtype.extract()).transpose()?;
        let default = crate::default_dtype().name();
        let dtype = given.as_deref().or(dtype).unwrap_or(default);
        let Some(shape) = shape else {
            // `Tensor([[1.0], [2.0]])` finds the shape itself.
            let tensor = data.py().import("rustorch._tensors")?.getattr("tensor")?;
            let options = PyDict::new(data.py());
            options.set_item("dtype", dtype)?;
            let tensor = tensor.call((data,), Some(&options))?;
            return Ok(tensor.extract::<PyRef<'_, Self>>()?.detach());
        };
        let dtype = dtype.parse()?;
        Ok(match dtype {
            DType::Bool => Self::from_vec(data.extract::<Vec<bool>>()?, shape),
            DType::Int64 => Self::from_vec(data.extract::<Vec<i64>>()?, shape),
            DType::Float32 => Self::from_vec(data.extract::<Vec<f32>>()?, shape),
            DType::Float64 => Self::from_vec(data.extract::<Vec<f64>>()?, shape),
            DType::Float16 | DType::BFloat16 => {
                Self::from_vec(data.extract::<Vec<f32>>()?, shape)?.to(dtype)
            }
            DType::Complex32 | DType::Complex64 | DType::Complex128 => {
                let number = |item: PyResult<Bound<'_, PyAny>>| -> PyResult<Complex128> {
                    let item = item?;
                    Ok(match item.cast::<PyComplex>() {
                        Ok(number) => Complex::new(number.real(), number.imag()),
                        Err(_) => Complex::new(item.extract()?, 0.0),
                    })
                };
                let data = data.try_iter()?.map(number).collect::<PyResult<Vec<_>>>()?;
                Self::from_vec(data, shape)?.to(dtype)
            }
            DType::UInt64 => match data.extract::<Vec<u64>>() {
                Ok(data) => Self::from_vec(data, shape),
                // Negative numbers wrap.
                Err(_) => Self::from_vec(data.extract::<Vec<i64>>()?, shape)?.to(dtype),
            },
            _ => {
                let data = data.extract::<Vec<i64>>()?;
                let (Some(&min), Some(&max)) = (data.iter().min(), data.iter().max()) else {
                    return Ok(Self::zeros_dtype(shape, dtype)?);
                };
                for value in [min, max] {
                    crate::checked_scalar_tensor(crate::Scalar::Int(value), dtype)
                        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
                }
                Self::from_vec(data, shape)?.to(dtype)
            }
        }?)
    }

    #[staticmethod]
    #[pyo3(name = "zeros", signature = (shape, dtype = None))]
    fn py_zeros(shape: Vec<usize>, dtype: Option<&str>) -> Result<Self, TensorError> {
        Self::zeros_dtype(shape, dtype_or_default(dtype)?)
    }

    #[staticmethod]
    #[pyo3(name = "ones", signature = (shape, dtype = None))]
    fn py_ones(shape: Vec<usize>, dtype: Option<&str>) -> Result<Self, TensorError> {
        Self::ones_dtype(shape, dtype_or_default(dtype)?)
    }

    #[pyo3(name = "to")]
    fn py_to(&self, py: Python<'_>, dtype: &str) -> PyResult<Self> {
        let dtype: DType = dtype.parse()?;
        if self.dtype().is_complex() && !dtype.is_complex() && dtype != DType::Bool {
            return Ok(self.without_imaginary(py)?.to(dtype)?);
        }
        Ok(self.to(dtype)?)
    }

    fn _real(&self) -> Result<Self, TensorError> {
        self.real()
    }

    fn _imag(&self) -> Result<Self, TensorError> {
        self.imag()
    }

    fn _conj(&self) -> Result<Self, TensorError> {
        self.conj()
    }

    fn _sgn(&self) -> Result<Self, TensorError> {
        self.sgn()
    }

    fn _angle(&self) -> Result<Self, TensorError> {
        self.angle()
    }

    #[pyo3(name = "view_as_real")]
    fn py_view_as_real(&self) -> Result<Self, TensorError> {
        self.view_as_real()
    }

    #[pyo3(name = "view_as_complex")]
    fn py_view_as_complex(&self) -> Result<Self, TensorError> {
        self.view_as_complex()
    }

    fn _fft(&self, dim: isize, inverse: bool, scale: f64) -> Result<Self, TensorError> {
        self.fft(dim, inverse, scale)
    }

    fn _rfft(&self, dim: isize, scale: f64) -> Result<Self, TensorError> {
        self.rfft(dim, scale)
    }

    fn _irfft(&self, dim: isize, len: usize, scale: f64) -> Result<Self, TensorError> {
        self.irfft(dim, len, scale)
    }

    #[staticmethod]
    #[pyo3(name = "_complex")]
    fn py_complex(real: &Self, imag: &Self) -> Result<Self, TensorError> {
        Self::complex(real, imag)
    }

    #[getter(requires_grad)]
    fn py_requires_grad(&self) -> bool {
        self.requires_grad()
    }

    #[setter(requires_grad)]
    fn py_set_requires_grad(&mut self, requires_grad: bool) -> Result<(), TensorError> {
        self.set_requires_grad(requires_grad)
    }

    #[pyo3(signature = (requires_grad = true))]
    fn requires_grad_(
        mut slf: PyRefMut<'_, Self>,
        requires_grad: bool,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.set_requires_grad(requires_grad)?;
        Ok(slf)
    }

    #[getter(is_leaf)]
    fn py_is_leaf(&self) -> bool {
        self.is_leaf()
    }

    #[getter(grad)]
    fn py_grad(&self, py: Python<'_>) -> PyResult<Option<Self>> {
        if self.requires_grad() && !self.is_leaf() && !autograd::retains(self) {
            let message = c"The .grad attribute of a Tensor that is not a leaf Tensor is being \
                accessed. Its .grad attribute won't be populated during autograd.backward(). If \
                you indeed want the .grad field to be populated for a non-leaf Tensor, use \
                .retain_grad() on the non-leaf Tensor.";
            PyErr::warn(py, &py.get_type::<PyUserWarning>(), message, 1)?;
        }
        Ok(self.grad())
    }

    #[setter(grad)]
    fn py_set_grad(slf: &Bound<'_, Self>, gradient: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let tensor = slf.borrow();
        let Some(gradient) = gradient else {
            tensor.clear_grad();
            return Ok(());
        };
        if gradient.is(slf) {
            return Err(PyTypeError::new_err(
                "can't assign Variable as its own grad",
            ));
        }
        let gradient = gradient.cast::<Self>().map_err(|_| {
            PyTypeError::new_err(format!(
                "assigned grad expected to be a Tensor or None but got {}",
                type_name(gradient)
            ))
        })?;
        Ok(tensor.keep_grad(gradient.borrow().alias())?)
    }

    #[pyo3(name = "detach")]
    fn py_detach(&self) -> Result<Self, TensorError> {
        self.validate()?;
        Ok(self.detach())
    }

    #[getter(dtype)]
    fn py_dtype(&self) -> &'static str {
        self.dtype().name()
    }

    /// Values as Python bool, int or float objects, matching `torch.Tensor.tolist()`.
    #[getter(_values)]
    fn py_data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        fn list<'py, T: crate::Element + IntoPyObject<'py>>(
            tensor: &Tensor,
            py: Python<'py>,
        ) -> PyResult<Bound<'py, PyList>> {
            let storage = tensor.dense()?;
            let values = storage
                .cpu_values::<T>()
                .ok_or_else(|| TensorError("Tensor data is not on the CPU".into()))?;
            PyList::new(py, values.iter().copied())
        }
        match self.dtype() {
            DType::Bool => list::<bool>(self, py),
            DType::Int64 => list::<i64>(self, py),
            DType::UInt64 => list::<u64>(self, py),
            DType::Float32 => list::<f32>(self, py),
            DType::Float64 => list::<f64>(self, py),
            DType::Float16 | DType::BFloat16 => list::<f32>(&self.to(DType::Float32)?, py),
            DType::Complex32 | DType::Complex64 | DType::Complex128 => {
                let storage = self.dense()?.cast(DType::Complex128)?;
                let values = storage.cpu_values::<Complex128>().unwrap_or_default();
                let numbers = values
                    .iter()
                    .map(|z| PyComplex::from_doubles(py, z.re, z.im));
                PyList::new(py, numbers)
            }
            _ => list::<i64>(&self.to(DType::Int64)?, py),
        }
    }

    /// The values as nested lists, or one number for a 0-dimensional tensor.
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.shape.is_empty() {
            return self.py_item(py);
        }
        let mut list = self.py_data(py)?;
        // Group the innermost dimension first.
        for dim in (1..self.shape.len()).rev() {
            let size = self.shape[dim];
            let count = self.shape[..dim]
                .iter()
                .try_fold(1usize, |count, &size| count.checked_mul(size))
                .ok_or_else(|| PyValueError::new_err("tensor has too many dimensions to list"))?;
            let grouped = PyList::empty(py);
            for row in 0..count {
                grouped.append(list.get_slice(row * size, (row + 1) * size))?;
            }
            list = grouped;
        }
        Ok(list.into_any())
    }

    #[pyo3(name = "item")]
    fn py_item<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.dtype() == DType::UInt64 && self.numel() == 1 {
            return self.py_data(py)?.get_item(0); // It may not fit in a `Scalar`.
        }
        match self.item()? {
            Scalar::Bool(value) => value.into_bound_py_any(py),
            Scalar::Int(value) => value.into_bound_py_any(py),
            Scalar::Float(value) => value.into_bound_py_any(py),
            Scalar::Complex(z) => Ok(PyComplex::from_doubles(py, z.re, z.im).into_any()),
        }
    }

    /// For `copy.deepcopy(model.state_dict())`, which keeps the current weights.
    fn __deepcopy__<'py>(
        slf: &Bound<'py, Self>,
        memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let tensor = slf.borrow();
        if !tensor.is_leaf() {
            return Err(PyRuntimeError::new_err(
                "Only Tensors created explicitly by the user support the deepcopy protocol at the \
                 moment; use tensor.detach().clone()",
            ));
        }
        let mut copy = tensor.snapshot()?;
        copy.set_requires_grad(tensor.requires_grad())?;
        if let Some(gradient) = tensor.grad() {
            copy.keep_grad(gradient.snapshot()?)?;
        }
        // As in PyTorch, the copy of a parameter has none of the attributes that programs added.
        if slf.is_instance_of::<nn::Parameter>() {
            return Ok(nn::parameter(py, copy)?.into_any());
        }
        let copy = Bound::new(py, copy)?.into_any();
        let attributes = slf.getattr("__dict__")?;
        if !attributes.is_empty()? {
            // First, because an attribute can lead back to this tensor.
            memo.set_item(slf.as_ptr() as usize, &copy)?;
            let attributes = py
                .import("copy")?
                .call_method1("deepcopy", (attributes, memo))?;
            copy.getattr("__dict__")?
                .call_method1("update", (attributes,))?;
        }
        Ok(copy)
    }

    /// A copy for NumPy. Without this, NumPy would call `float` and lose the shape.
    #[pyo3(signature = (dtype = None, copy = None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.requires_grad() {
            return Err(PyRuntimeError::new_err(
                "Can't convert a Tensor that requires grad to NumPy. Use tensor.detach() first.",
            ));
        }
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "a Tensor cannot share its memory with NumPy; a copy is needed",
            ));
        }
        let array = py
            .import("numpy")?
            .call_method1("frombuffer", (self._bytes(py)?, self.dtype().name()))?
            .call_method1("reshape", (PyTuple::new(py, &self.shape)?,))?
            .call_method0("copy")?;
        match dtype {
            Some(dtype) => array.call_method1("astype", (dtype,)),
            None => Ok(array),
        }
    }

    fn __float__(&self) -> PyResult<f64> {
        Ok(match self.python_scalar()? {
            Scalar::Bool(value) => f64::from(u8::from(value)),
            Scalar::Int(value) => value as f64,
            Scalar::Float(value) => value,
            Scalar::Complex(z) if z.im == 0.0 => z.re,
            Scalar::Complex(_) => {
                return Err(TensorError(
                    "value cannot be converted to type double without overflow".into(),
                )
                .into());
            }
        })
    }

    fn __complex__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyComplex>> {
        Ok(match self.python_scalar()? {
            Scalar::Complex(z) => PyComplex::from_doubles(py, z.re, z.im),
            _ => PyComplex::from_doubles(py, self.__float__()?, 0.0),
        })
    }

    /// Rounds toward zero; Python itself raises for NaN and infinity.
    fn __int__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if let Scalar::Complex(_) = self.python_scalar()? {
            let number = PyFloat::new(py, self.__float__()?);
            return number.call_method0("__int__");
        }
        self.py_item(py)?.call_method0("__int__")
    }

    /// `f"{loss:.3f}"` formats the number in a 0-dimensional tensor.
    fn __format__<'py>(slf: &Bound<'py, Self>, spec: &str) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        if slf.borrow().shape.is_empty() && slf.is_exact_instance_of::<Self>() {
            let item = slf.borrow().py_item(py)?;
            return item.call_method1("__format__", (spec,));
        }
        let object = py.get_type::<PyAny>();
        object.call_method1("__format__", (slf, spec))
    }

    #[getter(device)]
    fn py_device(&self) -> String {
        self.device().to_string()
    }

    #[getter(shape)]
    fn py_shape(&self) -> Vec<usize> {
        self.shape.clone()
    }

    #[getter(strides)]
    fn py_strides(&self) -> Vec<usize> {
        self.strides.clone()
    }

    #[pyo3(name = "numel")]
    fn py_numel(&self) -> usize {
        self.numel()
    }

    #[getter(ndim)]
    fn py_ndim(&self) -> usize {
        self.ndim()
    }

    #[pyo3(name = "__repr__")]
    fn py_repr(&self) -> String {
        self.__repr__()
    }

    /// The bytes of the values in row-major order.
    fn _bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        fn bytes<'py, T: Bytes<N>, const N: usize>(
            tensor: &Tensor,
            py: Python<'py>,
        ) -> PyResult<Bound<'py, PyBytes>> {
            let storage = tensor.dense()?;
            let values = storage.cpu_values::<T>().unwrap_or_default();
            PyBytes::new_with(py, values.len() * N, |output| {
                let output = output.as_chunks_mut::<N>().0.iter_mut();
                output
                    .zip(values)
                    .for_each(|(to, &value)| *to = value.to_bytes());
                Ok(())
            })
        }
        for_dtype!(self.dtype(), T => bytes::<T, { size_of::<T>() }>(self, py))
    }

    /// The elements from `offset` on, `strides` apart, in the same memory.
    fn _part(&self, offset: usize, shape: Vec<usize>, strides: Vec<usize>) -> PyResult<Self> {
        let part = self.view_of(offset, shape, strides);
        part.validate()?;
        Ok(part)
    }

    /// The reverse of `_bytes`, for a part of the values that starts at `offset`. `strides` is
    /// None for values next to each other.
    #[staticmethod]
    #[pyo3(signature = (bytes, dtype, offset, shape, strides, requires_grad = false))]
    fn _from_bytes(
        bytes: &[u8],
        dtype: &str,
        offset: usize,
        shape: Vec<usize>,
        strides: Option<Vec<usize>>,
        requires_grad: bool,
    ) -> PyResult<Self> {
        fn values<T: Bytes<N>, const N: usize>(bytes: &[u8]) -> Result<Vec<T>, TensorError> {
            let (values, rest) = bytes.as_chunks::<N>();
            if !rest.is_empty() {
                return Err(TensorError("the data ends inside a number".into()));
            }
            let mut data = crate::backend::reserve(values.len())?;
            data.extend(values.iter().map(|&value| T::from_bytes(value)));
            Ok(data)
        }
        let dtype: DType = dtype.parse()?;
        let count = bytes.len() / dtype.size();
        let len = vec![count];
        let mut all = for_dtype!(dtype, T => {
            Self::from_vec(values::<T, { size_of::<T>() }>(bytes)?, len)
        })?;
        let strides = match strides {
            Some(strides) if strides.len() == shape.len() => strides,
            Some(_) => return Err(PyValueError::new_err("a stride is missing")),
            None => crate::layout(&shape)?.1,
        };
        all = all.view_of(offset, shape, strides);
        all.validate()?;
        // Not a view, which would keep all the bytes in memory.
        if !all.is_contiguous() || all.numel() != count {
            all = all.snapshot()?;
        }
        if requires_grad {
            all.set_requires_grad(true)?;
        }
        Ok(all)
    }

    /// Takes over the values, shape and dtype of `other`. Everything that refers to this tensor,
    /// such as an optimizer, sees the change.
    fn _become(slf: &Bound<'_, Self>, other: &Bound<'_, Self>) -> PyResult<()> {
        let mut tensor = other.borrow().detach();
        let mut target = slf.borrow_mut();
        if !target.is_leaf() {
            return Err(PyRuntimeError::new_err(
                "only the data of a leaf can be replaced, not that of a result",
            ));
        }
        let sparse = tensor.is_sparse() || target.is_sparse();
        if tensor.shape == target.shape && tensor.dtype() == target.dtype() && !sparse {
            // The same leaf, with its gradient and hooks.
            tensor.node = target.node.clone();
            if let Some(node) = &tensor.node {
                node.belongs_to(&tensor);
            }
            *target = tensor;
            return Ok(());
        }
        let gradient = target.grad();
        tensor.set_requires_grad(target.requires_grad())?;
        if let Some(gradient) = gradient
            && gradient.shape == tensor.shape
            && !sparse
        {
            tensor.keep_grad(gradient.to(tensor.dtype())?)?;
        }
        *target = tensor;
        Ok(())
    }

    /// The largest or smallest elements along `dim`, and their positions.
    /// Takes over `other` with its graph. With `write`, this is an in-place operation with new
    /// values; otherwise `other` is only another view of the same ones.
    fn _replace(slf: &Bound<'_, Self>, other: &Bound<'_, Self>, write: bool) -> PyResult<()> {
        let mut result = other.borrow().alias();
        let this = slf.borrow();
        let leaf = this.requires_grad() && this.is_leaf();
        if write || leaf {
            crate::autograd::check_replaceable(&this, None)?;
        }
        if leaf {
            // Only without recording: it stays the same leaf, with its gradient.
            result.node = this.node.clone();
        }
        drop(this);
        autograd::take_over(slf, result)
    }

    /// The order of the dimensions in memory, and the way back, if it is another one.
    fn _memory_order(&self) -> Option<(Vec<isize>, Vec<isize>)> {
        self.memory_order()
    }

    /// Fails if another tensor shares the memory of this one, which an operation has changed.
    fn _check_alone(&self) -> PyResult<()> {
        Ok(crate::autograd::check_replaceable(self, None)?)
    }

    /// This tensor as the input of a function whose slope is constant in parts.
    fn _bent(&self) -> Result<Self, TensorError> {
        self.detach()
            .recorded(&[self], |_| Ok(crate::autograd::Rule::Bent))
    }

    fn _extremum(
        &self,
        #[pyo3(from_py_with = int_dim)] dim: isize,
        keepdim: bool,
        largest: bool,
    ) -> PyResult<(Self, Self)> {
        Ok(match largest {
            true => self.max_dim(dim, keepdim)?,
            false => self.min_dim(dim, keepdim)?,
        })
    }

    #[pyo3(signature = (dim, descending, count = usize::MAX))]
    fn _sort(
        &self,
        #[pyo3(from_py_with = int_dim)] dim: isize,
        descending: bool,
        count: usize,
    ) -> PyResult<(Self, Self)> {
        Ok(self.first_sorted(dim, descending, count)?)
    }

    fn _leaky_relu(&self, slope: f64) -> PyResult<Self> {
        Ok(self.leaky_relu(slope)?)
    }

    fn _hardswish(&self) -> PyResult<Self> {
        Ok(self.hardswish()?)
    }

    fn _cumsum(&self, #[pyo3(from_py_with = int_dim)] dim: isize) -> PyResult<Self> {
        Ok(self.cumsum(dim)?)
    }

    /// The variance, or with `root` the standard deviation.
    fn _variance(
        &self,
        dim: Option<&Bound<'_, PyAny>>,
        correction: f64,
        keepdim: bool,
        root: bool,
    ) -> PyResult<Self> {
        let dims = dims(dim)?;
        Ok(match root {
            true => self.std_dims(&dims, correction, keepdim)?,
            false => self.var_dims(&dims, correction, keepdim)?,
        })
    }

    #[pyo3(name = "gather")]
    fn py_gather(
        &self,
        #[pyo3(from_py_with = int_dim)] dim: isize,
        index: PyRef<'_, Tensor>,
    ) -> PyResult<Self> {
        Ok(self.gather(dim, &index)?)
    }

    #[pyo3(name = "expand", signature = (*sizes))]
    fn py_expand(&self, sizes: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(self.expand(&int_args(sizes)?)?)
    }

    #[pyo3(name = "repeat", signature = (*repeats))]
    fn py_repeat(&self, repeats: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(self.repeat(&new_size(repeats)?)?)
    }

    #[pyo3(name = "pow")]
    fn py_pow(&self, exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, exponent, Self::pow, Self::pow_scalar)
    }

    fn __pow__(
        &self,
        exponent: &Bound<'_, PyAny>,
        _modulo: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        operator(self, exponent, Self::pow, Self::pow_scalar)
    }

    fn __rpow__(&self, base: &Bound<'_, PyAny>, _modulo: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(
            self,
            base,
            |this: &Self, base: &Self| base.pow(this),
            Self::rpow_scalar,
        )
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let (py, tensor) = (slf.py(), slf.borrow());
        let create = py.get_type::<Self>().getattr("_from_bytes")?;
        let (dtype, shape) = (tensor.dtype().name(), tensor.shape.clone());
        let grad = tensor.requires_grad();
        let arguments = (tensor._bytes(py)?, dtype, 0, shape, py.None(), grad);
        (create, arguments, added_attributes(slf.as_any())?).into_bound_py_any(py)
    }

    #[pyo3(name = "neg")]
    fn py_neg(&self) -> Result<Self, TensorError> {
        self.neg()
    }

    #[pyo3(name = "__neg__")]
    fn py_dunder_neg(&self) -> Result<Self, TensorError> {
        self.neg()
    }

    #[pyo3(name = "abs")]
    fn py_abs(&self) -> Result<Self, TensorError> {
        self.abs()
    }

    #[pyo3(name = "square")]
    fn py_square(&self) -> Result<Self, TensorError> {
        self.square()
    }

    #[pyo3(name = "reshape", signature = (*shape))]
    fn py_reshape(&self, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(self.reshape(&int_args(shape)?)?)
    }

    #[pyo3(name = "view", signature = (*shape))]
    fn py_view(&self, shape: &Bound<'_, PyTuple>) -> PyResult<Self> {
        if let Ok((name,)) = shape.extract::<(pyo3::pybacked::PyBackedStr,)>() {
            return self.view_as_dtype(name.parse()?);
        }
        Ok(self.view(&int_args(shape)?)?)
    }

    /// A copy with its own data.
    #[pyo3(name = "clone", signature = (*, memory_format = None))]
    fn py_clone(&self, memory_format: Option<&Bound<'_, PyAny>>) -> Result<Self, TensorError> {
        let _ = memory_format; // There is only one.
        self.validate()?;
        Ok(self.clone())
    }

    #[pyo3(name = "contiguous", signature = (memory_format = None))]
    fn py_contiguous(&self, memory_format: Option<&Bound<'_, PyAny>>) -> Result<Self, TensorError> {
        let _ = memory_format;
        self.contiguous()
    }

    #[pyo3(name = "is_contiguous")]
    fn py_is_contiguous(&self) -> bool {
        self.is_contiguous()
    }

    #[pyo3(name = "flatten", signature = (start_dim = 0, end_dim = -1))]
    fn py_flatten(&self, start_dim: isize, end_dim: isize) -> Result<Self, TensorError> {
        self.flatten(start_dim, end_dim)
    }

    #[pyo3(name = "squeeze", signature = (dim = None))]
    fn py_squeeze(&self, dim: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(match dim {
            None => self.squeeze()?,
            Some(_) => self.squeeze_dims(&dims(dim)?)?,
        })
    }

    #[pyo3(name = "unsqueeze")]
    fn py_unsqueeze(&self, dim: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(self.unsqueeze(int_dim(dim)?)?)
    }

    #[pyo3(name = "permute", signature = (*dims))]
    fn py_permute(&self, dims: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(self.permute(&int_args(dims)?)?)
    }

    #[pyo3(name = "transpose")]
    fn py_transpose(&self, dim0: &Bound<'_, PyAny>, dim1: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(self.transpose(int_dim(dim0)?, int_dim(dim1)?)?)
    }

    #[pyo3(name = "t")]
    fn py_t(&self) -> Result<Self, TensorError> {
        self.t()
    }

    #[getter(T)]
    fn py_reversed_dims(&self) -> Result<Self, TensorError> {
        self.reversed_dims()
    }

    /// `t.where(condition, other)`, which is `torch.where(condition, t, other)`.
    #[pyo3(name = "where")]
    fn py_where_method(
        slf: PyRef<'_, Self>,
        condition: PyRef<'_, Tensor>,
        other: &Bound<'_, PyAny>,
    ) -> PyResult<Tensor> {
        where_any(
            &condition,
            Operand::Tensor(slf),
            required_operand(other, "other")?,
        )
    }

    #[pyo3(name = "masked_fill")]
    fn py_masked_fill(&self, mask: PyRef<'_, Tensor>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(match required_operand(value, "value")? {
            Operand::Tensor(value) => self.masked_fill_tensor(&mask, &value)?,
            Operand::Scalar(value) => self.masked_fill(&mask, value)?,
        })
    }

    #[pyo3(name = "tril", signature = (diagonal = 0))]
    fn py_tril(&self, #[pyo3(from_py_with = diagonal)] diagonal: isize) -> PyResult<Self> {
        Ok(self.tril(diagonal)?)
    }

    #[pyo3(name = "triu", signature = (diagonal = 0))]
    fn py_triu(&self, #[pyo3(from_py_with = diagonal)] diagonal: isize) -> PyResult<Self> {
        Ok(self.triu(diagonal)?)
    }

    /// Bounds are both tensors (or None) or both numbers (or None), like PyTorch.
    #[pyo3(name = "clamp", signature = (min = None, max = None))]
    fn py_clamp(
        &self,
        min: Option<&Bound<'_, PyAny>>,
        max: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let (min, max) = (optional_operand(min)?, optional_operand(max)?);
        let as_scalar = |bound: &Option<Operand<'_>>| match bound {
            Some(Operand::Scalar(scalar)) => Some(*scalar),
            _ => None,
        };
        fn as_tensor<'a>(bound: &'a Option<Operand<'_>>) -> Option<&'a Tensor> {
            match bound {
                Some(Operand::Tensor(tensor)) => Some(tensor),
                _ => None,
            }
        }
        let any_tensor = as_tensor(&min).is_some() || as_tensor(&max).is_some();
        let any_scalar = as_scalar(&min).is_some() || as_scalar(&max).is_some();
        if any_tensor && any_scalar {
            return Err(PyTypeError::new_err(
                "clamp() received an invalid combination of arguments: min and max must both \
                 be Tensors or both be numbers",
            ));
        }
        Ok(if any_tensor {
            self.clamp(as_tensor(&min), as_tensor(&max))?
        } else {
            self.clamp_scalar(as_scalar(&min), as_scalar(&max))?
        })
    }

    #[pyo3(name = "exp")]
    fn py_exp(&self) -> Result<Self, TensorError> {
        self.exp()
    }

    #[pyo3(name = "log")]
    fn py_log(&self) -> Result<Self, TensorError> {
        self.log()
    }

    #[pyo3(name = "sqrt")]
    fn py_sqrt(&self) -> Result<Self, TensorError> {
        self.sqrt()
    }

    #[pyo3(name = "relu")]
    fn py_relu(&self) -> Result<Self, TensorError> {
        self.relu()
    }

    #[pyo3(name = "erf")]
    fn py_erf(&self) -> Result<Self, TensorError> {
        self.erf()
    }

    #[pyo3(name = "floor")]
    fn py_floor(&self) -> Result<Self, TensorError> {
        self.floor()
    }

    #[pyo3(name = "ceil")]
    fn py_ceil(&self) -> Result<Self, TensorError> {
        self.ceil()
    }

    #[pyo3(name = "round")]
    fn py_round(&self) -> Result<Self, TensorError> {
        self.round()
    }

    #[pyo3(name = "sin")]
    fn py_sin(&self) -> Result<Self, TensorError> {
        self.sin()
    }

    #[pyo3(name = "cos")]
    fn py_cos(&self) -> Result<Self, TensorError> {
        self.cos()
    }

    #[pyo3(name = "tan")]
    fn py_tan(&self) -> Result<Self, TensorError> {
        self.tan()
    }

    #[pyo3(name = "atan")]
    fn py_atan(&self) -> Result<Self, TensorError> {
        self.atan()
    }

    #[pyo3(name = "log1p")]
    fn py_log1p(&self) -> Result<Self, TensorError> {
        self.log1p()
    }

    #[pyo3(name = "expm1")]
    fn py_expm1(&self) -> Result<Self, TensorError> {
        self.expm1()
    }

    #[pyo3(name = "log2")]
    fn py_log2(&self) -> Result<Self, TensorError> {
        self.log2()
    }

    #[pyo3(name = "log10")]
    fn py_log10(&self) -> Result<Self, TensorError> {
        self.log10()
    }

    /// A function of `Special` by its lowercase name, without a derivative.
    fn _special(&self, name: &str) -> PyResult<Self> {
        let function = match name {
            "asin" => Special::Asin,
            "acos" => Special::Acos,
            "asinh" => Special::Asinh,
            "sinh" => Special::Sinh,
            "cosh" => Special::Cosh,
            "acosh" => Special::Acosh,
            "atanh" => Special::Atanh,
            "erfc" => Special::Erfc,
            "erfinv" => Special::Erfinv,
            "lgamma" => Special::Lgamma,
            "digamma" => Special::Digamma,
            "trigamma" => Special::Trigamma,
            "sinc" => Special::Sinc,
            "i0" => Special::I0,
            "i1" => Special::I1,
            "i0e" => Special::I0e,
            "i1e" => Special::I1e,
            "modified_bessel_k0" => Special::K0,
            "modified_bessel_k1" => Special::K1,
            "scaled_modified_bessel_k0" => Special::K0e,
            "scaled_modified_bessel_k1" => Special::K1e,
            "bessel_j0" => Special::J0,
            "bessel_j1" => Special::J1,
            "bessel_y0" => Special::Y0,
            "bessel_y1" => Special::Y1,
            "spherical_bessel_j0" => Special::SphericalJ0,
            "airy_ai" => Special::AiryAi,
            "erfcx" => Special::Erfcx,
            "ndtr" => Special::Ndtr,
            "log_ndtr" => Special::LogNdtr,
            "ndtri" => Special::Ndtri,
            _ => return Err(PyValueError::new_err(format!("no function {name}"))),
        };
        underived(name, &[self], || self.special(function))
    }

    /// The same for `SpecialPair`.
    fn _special_with(&self, other: &Self, name: &str) -> PyResult<Self> {
        let function = match name {
            "atan2" => SpecialPair::Atan2,
            "hypot" => SpecialPair::Hypot,
            "copysign" => SpecialPair::Copysign,
            "nextafter" => SpecialPair::Nextafter,
            "logaddexp" => SpecialPair::Logaddexp,
            "logaddexp2" => SpecialPair::Logaddexp2,
            "xlogy" => SpecialPair::Xlogy,
            "zeta" => SpecialPair::Zeta,
            "igamma" => SpecialPair::Igamma,
            "igammac" => SpecialPair::Igammac,
            "gcd" => SpecialPair::Gcd,
            "lcm" => SpecialPair::Lcm,
            "shift_left" => SpecialPair::ShiftLeft,
            "shift_right" => SpecialPair::ShiftRight,
            "gamma_slope" => SpecialPair::GammaSlope,
            "chebyshev_polynomial_t" => SpecialPair::ChebyshevT,
            "chebyshev_polynomial_u" => SpecialPair::ChebyshevU,
            "chebyshev_polynomial_v" => SpecialPair::ChebyshevV,
            "chebyshev_polynomial_w" => SpecialPair::ChebyshevW,
            "shifted_chebyshev_polynomial_t" => SpecialPair::ShiftedT,
            "shifted_chebyshev_polynomial_u" => SpecialPair::ShiftedU,
            "shifted_chebyshev_polynomial_v" => SpecialPair::ShiftedV,
            "shifted_chebyshev_polynomial_w" => SpecialPair::ShiftedW,
            "hermite_polynomial_h" => SpecialPair::HermiteH,
            "hermite_polynomial_he" => SpecialPair::HermiteHe,
            "laguerre_polynomial_l" => SpecialPair::LaguerreL,
            "legendre_polynomial_p" => SpecialPair::LegendreP,
            _ => return Err(PyValueError::new_err(format!("no function {name}"))),
        };
        underived(name, &[self, other], || self.special_with(other, function))
    }

    fn _dirichlet_slope(&self, shape: &Self, total: &Self) -> PyResult<Self> {
        underived("the slope of dirichlet", &[self, shape, total], || {
            self.dirichlet_slope(shape, total)
        })
    }

    /// `join` is "sum", "prod", "amax" or "amin".
    fn _accumulate(&self, positions: &Self, values: &Self, join: &str) -> PyResult<Self> {
        let join = match join {
            "sum" => Accumulation::Sum,
            "prod" => Accumulation::Prod,
            "amax" => Accumulation::Amax,
            "amin" => Accumulation::Amin,
            _ => return Err(PyValueError::new_err(format!("no accumulation {join}"))),
        };
        if join == Accumulation::Sum {
            return Ok(self.accumulate(positions, values, join)?);
        }
        underived("scatter_reduce", &[self, values], || {
            self.accumulate(positions, values, join)
        })
    }

    fn _searchsorted(&self, values: &Self, right: bool) -> PyResult<Self> {
        Ok(self.searchsorted(values, right)?)
    }

    fn _cumulative_extremum(
        &self,
        #[pyo3(from_py_with = int_dim)] dim: isize,
        largest: bool,
    ) -> PyResult<Self> {
        Ok(self.cumulative_extremum(dim, largest)?)
    }

    fn _combined_view(
        &self,
        start: Vec<usize>,
        shape: Vec<usize>,
        steps: Vec<Vec<usize>>,
    ) -> PyResult<Self> {
        Ok(self.combined_view(&start, &shape, &steps)?)
    }

    fn _largest_positions(&self, windows: Vec<Vec<(usize, usize, usize)>>) -> PyResult<Self> {
        Ok(self.largest_positions(&windows)?)
    }

    /// Where the first element is in the memory.
    fn storage_offset(&self) -> usize {
        self.offset
    }

    /// The whole memory as a row.
    fn _storage(&self) -> Self {
        self.detach().view_of(0, vec![self.storage.len()], vec![1])
    }

    fn _without_derivative(&self, inputs: Vec<PyRef<'_, Self>>, name: &str) -> PyResult<Self> {
        let inputs: Vec<&Self> = inputs.iter().map(|input| &**input).collect();
        Ok(self.without_derivative(&inputs, name)?)
    }

    fn _with_gradient_of(&self, other: &Self) -> PyResult<Self> {
        Ok(self.with_gradient_of(other)?)
    }

    /// These values, computed from `inputs`. `backward` gets their gradient and returns a gradient
    /// or None for each input. It must not keep this tensor or its results alive.
    fn _with_backward(
        &self,
        inputs: Vec<PyRef<'_, Self>>,
        backward: Py<PyAny>,
        name: String,
    ) -> PyResult<Self> {
        let inputs: Vec<&Self> = inputs.iter().map(|input| &**input).collect();
        let function = move |gradient: &Self| {
            Python::attach(|py| {
                let gradients = backward.call1(py, (gradient.alias(),))?.into_bound(py);
                let gradients = gradients.extract::<Vec<Option<PyRef<'_, Self>>>>()?;
                let alias = |gradient: Option<PyRef<'_, Self>>| gradient.map(|x| x.alias());
                Ok(gradients.into_iter().map(alias).collect())
            })
            .map_err(autograd::raised)
        };
        Ok(self.with_backward(&inputs, Arc::new(function), name)?)
    }

    /// `kind` is "floor_divide", "remainder" or "fmod". `reversed` swaps the operands.
    fn _divide(&self, other: &Bound<'_, PyAny>, kind: &str, reversed: bool) -> PyResult<Self> {
        let (function, operation): (fn(&Self, &Self) -> _, _) = match kind {
            "floor_divide" => (Self::floor_divide, BinaryOp::FloorDivide),
            "remainder" => (Self::remainder, BinaryOp::Remainder),
            _ => (Self::fmod, BinaryOp::Fmod),
        };
        let divide = |this: &Self, other: &Self| match reversed {
            true => function(other, this),
            false => function(this, other),
        };
        method(self, other, divide, |this: &Self, number: Scalar| {
            this.binary_scalar(number, operation, reversed)
        })
    }

    #[pyo3(name = "sigmoid")]
    fn py_sigmoid(&self) -> Result<Self, TensorError> {
        self.sigmoid()
    }

    #[pyo3(name = "tanh")]
    fn py_tanh(&self) -> Result<Self, TensorError> {
        self.tanh()
    }

    #[pyo3(name = "softmax")]
    fn py_softmax(&self, dim: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(self.softmax(int_dim(dim)?)?)
    }

    #[pyo3(name = "log_softmax")]
    fn py_log_softmax(&self, dim: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(self.log_softmax(int_dim(dim)?)?)
    }

    #[pyo3(name = "matmul")]
    fn py_matmul(&self, other: &Self) -> Result<Self, TensorError> {
        self.matmul(other)
    }

    #[pyo3(name = "__matmul__")]
    fn py_dunder_matmul(&self, other: &Self) -> Result<Self, TensorError> {
        self.__matmul__(other)
    }

    /// `dim=None` reduces every dimension; an int or a list/tuple of ints selects dims.
    #[pyo3(name = "sum", signature = (dim = None, keepdim = false))]
    fn py_sum(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Ok(self.sum_dims(&dims(dim)?, keepdim)?)
    }

    #[pyo3(name = "mean", signature = (dim = None, keepdim = false))]
    fn py_mean(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Ok(self.mean_dims(&dims(dim)?, keepdim)?)
    }

    /// Like `torch.prod`, `dim` is a single int.
    #[pyo3(name = "prod", signature = (dim = None, keepdim = false))]
    fn py_prod(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        match dim {
            None if keepdim => Err(PyTypeError::new_err("prod(): keepdim requires dim")),
            None => Ok(self.prod()?),
            Some(dim) => Ok(self.prod_dim(int_dim(dim)?, keepdim)?),
        }
    }

    #[pyo3(name = "amax", signature = (dim = None, keepdim = false))]
    fn py_amax(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Ok(self.amax_dims(&dims(dim)?, keepdim)?)
    }

    #[pyo3(name = "amin", signature = (dim = None, keepdim = false))]
    fn py_amin(&self, dim: Option<&Bound<'_, PyAny>>, keepdim: bool) -> PyResult<Self> {
        Ok(self.amin_dims(&dims(dim)?, keepdim)?)
    }

    #[pyo3(name = "argmax", signature = (dim = None, keepdim = false))]
    fn py_argmax(&self, dim: Option<JoinDim>, keepdim: bool) -> PyResult<Self> {
        Ok(self.argmax(dim.map(|dim| dim.0), keepdim)?)
    }

    #[pyo3(name = "argmin", signature = (dim = None, keepdim = false))]
    fn py_argmin(&self, dim: Option<JoinDim>, keepdim: bool) -> PyResult<Self> {
        Ok(self.argmin(dim.map(|dim| dim.0), keepdim)?)
    }

    #[pyo3(name = "multinomial", signature = (num_samples, replacement = false))]
    fn py_multinomial_method(
        &self,
        #[pyo3(from_py_with = num_samples)] num_samples: usize,
        replacement: bool,
    ) -> PyResult<Self> {
        Ok(self.multinomial(num_samples, replacement)?)
    }

    #[pyo3(name = "add")]
    fn py_add(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::add, Self::add_scalar)
    }

    #[pyo3(name = "sub")]
    fn py_sub(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::sub, Self::sub_scalar)
    }

    #[pyo3(name = "mul")]
    fn py_mul(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::mul, Self::mul_scalar)
    }

    #[pyo3(name = "div")]
    fn py_div(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::div, Self::div_scalar)
    }

    #[pyo3(name = "maximum")]
    fn py_maximum(&self, other: &Self) -> Result<Self, TensorError> {
        self.maximum(other)
    }

    #[pyo3(name = "minimum")]
    fn py_minimum(&self, other: &Self) -> Result<Self, TensorError> {
        self.minimum(other)
    }

    #[pyo3(name = "__add__")]
    fn py_dunder_add(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::add, Self::add_scalar)
    }

    #[pyo3(name = "__sub__")]
    fn py_dunder_sub(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::sub, Self::sub_scalar)
    }

    #[pyo3(name = "__mul__")]
    fn py_dunder_mul(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::mul, Self::mul_scalar)
    }

    #[pyo3(name = "__truediv__")]
    fn py_dunder_truediv(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::div, Self::div_scalar)
    }

    /// `==`, `!=`, `<`, `<=`, `>`, `>=` against a Tensor or a Python number.
    /// Other operand types return NotImplemented, so `t == "a"` is False as in PyTorch.
    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let comparison = match op {
            CompareOp::Eq => Comparison::Eq,
            CompareOp::Ne => Comparison::Ne,
            CompareOp::Lt => Comparison::Lt,
            CompareOp::Le => Comparison::Le,
            CompareOp::Gt => Comparison::Gt,
            CompareOp::Ge => Comparison::Ge,
        };
        operator(
            self,
            other,
            |a, b| a.compare(b, comparison),
            |a, s| a.compare_scalar(s, comparison),
        )
    }

    /// `t[...]`: integers, slices, None, `...`, bools, integer or bool lists, and int64 or
    /// bool tensors. Integers and slices return views, lists, tensors and masks return copies.
    /// Indexing errors raise IndexError, so `for row in t` stops like it does in PyTorch.
    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        let items = index_items(key)?;
        let indices: Vec<_> = items.iter().map(IndexItem::as_index).collect();
        self.index(&indices)
            .map_err(|error| PyIndexError::new_err(error.to_string()))
    }

    /// `t[...] = value` for a Tensor or a Python bool, int or float.
    fn __setitem__(
        slf: &Bound<'_, Self>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let dtype = slf.borrow().dtype();
        let number = |scalar| -> PyResult<PyRef<'_, Self>> {
            if matches!(scalar, Scalar::Complex(z) if z.im != 0.0) && !dtype.is_complex() {
                return Err(PyRuntimeError::new_err(format!(
                    "value cannot be converted to type {} without overflow",
                    crate::torch_type_name(dtype).to_lowercase()
                )));
            }
            let tensor = crate::checked_scalar_tensor(scalar, dtype)?;
            Ok(Bound::new(slf.py(), tensor)?.borrow())
        };
        // PyTorch refuses to assign most numbers of NumPy.
        let source = match python_operand(value)? {
            Some(Operand::Tensor(source)) => source,
            Some(Operand::Scalar(scalar)) => number(scalar)?,
            // A NumPy integer; arrays also have `__index__`, but are not numbers.
            None if value.hasattr("__index__")?
                && !value.hasattr("__len__")?
                && bool_value(value)?.is_none() =>
            {
                number(Scalar::Int(value.extract()?))?
            }
            None => {
                return Err(PyTypeError::new_err(format!(
                    "can't assign a {} to a torch.{}Tensor",
                    type_name(value),
                    crate::torch_type_name(dtype)
                )));
            }
        };
        let lost = source.dtype().is_complex() && !dtype.is_complex() && dtype != DType::Bool;
        let source = match lost {
            true => Bound::new(slf.py(), source.without_imaginary(slf.py())?)?.borrow(),
            false => source,
        };
        let items = match key.cast::<PyBool>() {
            // PyTorch special-cases a bare bool: `t[False] = x` does nothing, whatever the
            // shape of `x`, and `t[True] = x` converts `x` as basic indexing does.
            Ok(flag) if !flag.is_true() => return Ok(()),
            Ok(_) => vec![IndexItem::Basic(TensorIndex::NewAxis)],
            Err(_) => index_items(key)?,
        };
        let indices: Vec<_> = items.iter().map(IndexItem::as_index).collect();
        let this = slf.borrow();
        let float = crate::category(dtype) >= 2;
        if float && crate::autograd::tracks(&[&this, &source]) {
            crate::autograd::check_replaceable(&this, Some(&source))?;
            let target = this
                .resolve_index(&indices)
                .map_err(|error| PyIndexError::new_err(error.to_string()))?;
            let result = this.recorded_index(&indices, &target, &source)?;
            drop((this, source, target));
            return autograd::take_over(slf, result);
        }
        let target = this
            .resolve_index(&indices)
            .map_err(|error| PyIndexError::new_err(error.to_string()))?;
        // Whole numbers have no gradient, wherever they come from.
        let assign = || this.assign(&target, &source);
        Ok(if float {
            assign()
        } else {
            crate::no_grad(assign)
        }?)
    }

    fn __len__(&self) -> PyResult<usize> {
        self.shape
            .first()
            .copied()
            .ok_or_else(|| PyTypeError::new_err("len() of a 0-d tensor"))
    }

    /// Without this, Python would index until an IndexError, which also hides real errors.
    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let this = slf.borrow();
        let Some(&len) = this.shape.first() else {
            return Err(PyTypeError::new_err("iteration over a 0-d tensor"));
        };
        let rows = (0..len as isize)
            .map(|row| this.index(&[TensorIndex::Select(row)]))
            .collect::<Result<Vec<_>, _>>()?;
        PyList::new(slf.py(), rows)?.try_iter()
    }

    /// Hash by identity, like `torch.Tensor`; defining `==` would otherwise remove it.
    fn __hash__(slf: &Bound<'_, Self>) -> isize {
        slf.as_ptr() as isize
    }

    /// Truth value of a one-element tensor; other sizes raise, like PyTorch.
    fn __bool__(&self) -> Result<bool, TensorError> {
        self.is_truthy()
    }

    #[pyo3(name = "eq")]
    fn py_eq(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        compare_method(self, other, Comparison::Eq)
    }

    #[pyo3(name = "ne")]
    fn py_ne(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        compare_method(self, other, Comparison::Ne)
    }

    #[pyo3(name = "lt")]
    fn py_lt(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        compare_method(self, other, Comparison::Lt)
    }

    #[pyo3(name = "le")]
    fn py_le(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        compare_method(self, other, Comparison::Le)
    }

    #[pyo3(name = "gt")]
    fn py_gt(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        compare_method(self, other, Comparison::Gt)
    }

    #[pyo3(name = "ge")]
    fn py_ge(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        compare_method(self, other, Comparison::Ge)
    }

    #[pyo3(name = "bitwise_and")]
    fn py_bitwise_and(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::bitwise_and, Self::bitwise_and_scalar)
    }

    #[pyo3(name = "bitwise_or")]
    fn py_bitwise_or(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::bitwise_or, Self::bitwise_or_scalar)
    }

    #[pyo3(name = "bitwise_xor")]
    fn py_bitwise_xor(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        method(self, other, Self::bitwise_xor, Self::bitwise_xor_scalar)
    }

    #[pyo3(name = "bitwise_not")]
    fn py_bitwise_not(&self) -> Result<Self, TensorError> {
        self.bitwise_not()
    }

    /// `~t`: like PyTorch, floats raise TypeError here (the method raises ValueError).
    fn __invert__(&self) -> PyResult<Self> {
        if self.dtype().is_float() || self.dtype().is_complex() {
            return Err(PyTypeError::new_err(
                "~ (operator.invert) is only implemented on integer and Boolean-type tensors",
            ));
        }
        Ok(self.bitwise_not()?)
    }

    fn __iadd__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(slf, other, "+=", Self::add, Self::add_scalar)
    }

    fn __isub__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(slf, other, "-=", Self::sub, Self::sub_scalar)
    }

    fn __imul__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(slf, other, "*=", Self::mul, Self::mul_scalar)
    }

    fn __itruediv__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(slf, other, "/=", Self::div, Self::div_scalar)
    }

    fn __iand__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(
            slf,
            other,
            "&=",
            Self::bitwise_and,
            Self::bitwise_and_scalar,
        )
    }

    fn __ior__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(slf, other, "|=", Self::bitwise_or, Self::bitwise_or_scalar)
    }

    fn __ixor__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        in_place(
            slf,
            other,
            "^=",
            Self::bitwise_xor,
            Self::bitwise_xor_scalar,
        )
    }

    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::bitwise_and, Self::bitwise_and_scalar)
    }

    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::bitwise_or, Self::bitwise_or_scalar)
    }

    fn __xor__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, Self::bitwise_xor, Self::bitwise_xor_scalar)
    }

    // Bitwise operations are commutative, so `1 & t` equals `t & 1`.
    fn __rand__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(
            self,
            other,
            |a, b| b.bitwise_and(a),
            Self::bitwise_and_scalar,
        )
    }

    fn __ror__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, |a, b| b.bitwise_or(a), Self::bitwise_or_scalar)
    }

    fn __rxor__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(
            self,
            other,
            |a, b| b.bitwise_xor(a),
            Self::bitwise_xor_scalar,
        )
    }

    // Reflected operators (`2 - t`) have the other operand on the left.
    #[pyo3(name = "__radd__")]
    fn py_dunder_radd(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, |a, b| b.add(a), Self::add_scalar)
    }

    #[pyo3(name = "__rsub__")]
    fn py_dunder_rsub(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, |a, b| b.sub(a), Self::rsub_scalar)
    }

    #[pyo3(name = "__rmul__")]
    fn py_dunder_rmul(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, |a, b| b.mul(a), Self::mul_scalar)
    }

    #[pyo3(name = "__rtruediv__")]
    fn py_dunder_rtruediv(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        operator(self, other, |a, b| b.div(a), Self::rdiv_scalar)
    }
}

fn reduction(name: &str) -> PyResult<Reduction> {
    match name {
        "none" => Ok(Reduction::None),
        "mean" => Ok(Reduction::Mean),
        "sum" => Ok(Reduction::Sum),
        _ => Err(PyValueError::new_err(format!(
            "{name} is not a valid value for reduction"
        ))),
    }
}

#[pyfunction]
#[pyo3(name = "mse_loss", signature = (input, target, *, reduction = "mean"))]
fn py_mse_loss(
    py: Python<'_>,
    input: PyRef<'_, Tensor>,
    target: PyRef<'_, Tensor>,
    reduction: &str,
) -> PyResult<Tensor> {
    let reduction = self::reduction(reduction)?;
    if input.shape != target.shape {
        let message = format!(
            "Using a target size ({:?}) that is different to the input size ({:?}). This will \
             likely lead to incorrect results due to broadcasting. Please ensure they have the \
             same size.",
            target.shape, input.shape
        );
        let message = CString::new(message).expect("the message has no NUL");
        PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 1)?;
    }
    Ok(input.mse_loss(&target, reduction)?)
}

#[pyfunction]
#[pyo3(name = "cross_entropy", signature = (input, target, *, ignore_index = -100, reduction = "mean"))]
fn py_cross_entropy(
    input: PyRef<'_, Tensor>,
    target: PyRef<'_, Tensor>,
    ignore_index: i64,
    reduction: &str,
) -> PyResult<Tensor> {
    Ok(input.cross_entropy(&target, ignore_index, self::reduction(reduction)?)?)
}

/// Accepts -2^63 to 2^64 - 1, like PyTorch; a negative seed counts back from 2^64.
#[pyfunction]
#[pyo3(name = "manual_seed")]
fn py_manual_seed(seed: &Bound<'_, PyInt>) -> PyResult<()> {
    let seed = seed_number(seed)?;
    crate::manual_seed(seed);
    Ok(())
}

fn seed_number(seed: &Bound<'_, PyInt>) -> PyResult<u64> {
    seed.extract::<i128>()
        .ok()
        .filter(|&seed| seed >= i64::MIN.into() && seed <= u64::MAX.into())
        .map(|seed| seed as u64)
        .ok_or_else(|| PyValueError::new_err("the seed must fit in 64 bits"))
}

/// How many threads one operation may use. This never changes a result.
#[pyfunction]
#[pyo3(name = "set_num_threads")]
fn py_set_num_threads(threads: i64) -> Result<(), TensorError> {
    crate::set_num_threads(threads.try_into().unwrap_or(0))
}

#[pyfunction]
#[pyo3(name = "get_num_threads")]
fn py_get_num_threads() -> usize {
    crate::get_num_threads()
}

/// The size of a new tensor: ints or one sequence of ints.
fn new_size(size: &Bound<'_, PyTuple>) -> PyResult<Vec<usize>> {
    if size.is_empty() {
        return Err(PyTypeError::new_err(
            "a size is required; use () for zero dimensions",
        ));
    }
    int_args(size)?
        .into_iter()
        .map(|size| {
            usize::try_from(size).map_err(|_| {
                PyValueError::new_err(format!(
                    "Trying to create tensor with negative dimension {size}"
                ))
            })
        })
        .collect()
}

#[pyfunction]
#[pyo3(name = "zeros", signature = (*size, dtype = None))]
fn py_zeros(size: &Bound<'_, PyTuple>, dtype: Option<&str>) -> PyResult<Tensor> {
    Ok(Tensor::zeros_dtype(
        new_size(size)?,
        dtype_or_default(dtype)?,
    )?)
}

#[pyfunction]
#[pyo3(name = "ones", signature = (*size, dtype = None))]
fn py_ones(size: &Bound<'_, PyTuple>, dtype: Option<&str>) -> PyResult<Tensor> {
    Ok(Tensor::ones_dtype(
        new_size(size)?,
        dtype_or_default(dtype)?,
    )?)
}

/// `arange(end)`, `arange(start, end)` or `arange(start, end, step)`.
#[pyfunction]
#[pyo3(name = "arange", signature = (start = None, end = None, step = None, *, dtype = None))]
fn py_arange(
    start: Option<&Bound<'_, PyAny>>,
    end: Option<&Bound<'_, PyAny>>,
    step: Option<&Bound<'_, PyAny>>,
    dtype: Option<&str>,
) -> PyResult<Tensor> {
    let (start, end) = match (start, end, step) {
        (Some(end), None, None) => (None, end),
        (Some(start), Some(end), _) => (Some(start), end),
        (None, Some(end), None) => (None, end),
        _ => {
            return Err(PyTypeError::new_err(
                "arange() needs an end, and a start if there is a step",
            ));
        }
    };
    let number = |value: &Bound<'_, PyAny>, name: &str| match operand(value)? {
        Some(Operand::Scalar(scalar)) => Ok(scalar),
        _ => Err(PyTypeError::new_err(format!(
            "arange(): argument '{name}' must be a number, not {}",
            type_name(value)
        ))),
    };
    let start = start.map_or(Ok(Scalar::Int(0)), |start| number(start, "start"))?;
    let step = step.map_or(Ok(Scalar::Int(1)), |step| number(step, "step"))?;
    let dtype = dtype.map(str::parse).transpose()?;
    Ok(Tensor::arange(start, number(end, "end")?, step, dtype)?)
}

#[pyfunction]
#[pyo3(name = "tril", signature = (input, diagonal = 0))]
fn py_tril(
    input: PyRef<'_, Tensor>,
    #[pyo3(from_py_with = diagonal)] diagonal: isize,
) -> PyResult<Tensor> {
    Ok(input.tril(diagonal)?)
}

#[pyfunction]
#[pyo3(name = "triu", signature = (input, diagonal = 0))]
fn py_triu(
    input: PyRef<'_, Tensor>,
    #[pyo3(from_py_with = diagonal)] diagonal: isize,
) -> PyResult<Tensor> {
    Ok(input.triu(diagonal)?)
}

#[pyfunction]
#[pyo3(name = "rand", signature = (*size, dtype = None))]
fn py_rand(size: &Bound<'_, PyTuple>, dtype: Option<&str>) -> PyResult<Tensor> {
    Ok(Tensor::rand(new_size(size)?, dtype_or_default(dtype)?)?)
}

/// `randint(high, size)` or `randint(low, high, size)`.
#[pyfunction]
#[pyo3(name = "randint", signature = (*args, low = None, high = None, size = None))]
fn py_randint(
    args: &Bound<'_, PyTuple>,
    low: Option<Bound<'_, PyAny>>,
    high: Option<Bound<'_, PyAny>>,
    size: Option<Bound<'_, PyAny>>,
) -> PyResult<Tensor> {
    let mut args: Vec<_> = args.iter().collect();
    let size = size.or_else(|| args.pop());
    let (low, high) = match (&args[..], low, high) {
        ([], low, Some(high)) => (low, high),
        ([high], None, None) => (None, high.clone()),
        ([low], None, Some(high)) => (Some(low.clone()), high),
        ([low, high], None, None) => (Some(low.clone()), high.clone()),
        _ => return Err(PyTypeError::new_err("randint() needs a high and a size")),
    };
    let size = size
        .filter(|size| size.is_instance_of::<PyTuple>() || size.is_instance_of::<PyList>())
        .ok_or_else(|| PyTypeError::new_err("randint(): argument 'size' must be tuple of ints"))?;
    let low = low.map_or(Ok(0), |low| only_int(&low, "low"))?;
    let high = only_int(&high, "high")?;
    let size = new_size(&PyTuple::new(size.py(), [&size])?)?;
    Ok(Tensor::randint(low as i64, high as i64, size)?)
}

/// Random numbers of its own, separate from those of `manual_seed`.
#[pyclass(name = "Generator", module = "rustorch")]
struct PyGenerator {
    generator: crate::random::OwnGenerator,
    seed: u64,
}

#[pymethods]
impl PyGenerator {
    #[new]
    #[pyo3(signature = (device = None))]
    fn new(device: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if let Some(device) = device {
            device
                .py()
                .import("rustorch._tensors")?
                .call_method1("device", (device,))?;
        }
        let seed = 67_280_421_310_721; // PyTorch's default.
        Ok(Self {
            generator: Arc::new(Mutex::new(crate::random::Generator::new(seed))),
            seed,
        })
    }

    fn manual_seed<'py>(
        mut slf: PyRefMut<'py, Self>,
        seed: &Bound<'_, PyInt>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.seed = seed_number(seed)?;
        let fresh = crate::random::Generator::new(slf.seed);
        *slf.generator.lock().unwrap_or_else(PoisonError::into_inner) = fresh;
        Ok(slf)
    }

    fn initial_seed(&self) -> u64 {
        self.seed
    }
}

fn dtype_or_default(dtype: Option<&str>) -> Result<DType, TensorError> {
    dtype.map_or(Ok(crate::default_dtype()), str::parse)
}

#[pyfunction]
fn _default_dtype() -> &'static str {
    crate::default_dtype().name()
}

#[pyfunction]
fn _set_default_dtype(dtype: &str) -> Result<(), TensorError> {
    crate::set_default_dtype(dtype.parse()?)
}

#[pyfunction]
fn _promote_types(first: &str, second: &str) -> PyResult<&'static str> {
    crate::promote_types(first.parse()?, second.parse()?)
        .map(DType::name)
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

impl Tensor {
    /// The same memory as another dtype. Only for complex numbers and their parts.
    fn view_as_dtype(&self, dtype: DType) -> PyResult<Self> {
        if dtype == self.dtype() {
            return Ok(self.view(
                &self
                    .shape
                    .iter()
                    .map(|&size| size as isize)
                    .collect::<Vec<_>>(),
            )?);
        }
        let mut shape: Vec<isize> = self.shape.iter().map(|&size| size as isize).collect();
        let Some(last) = shape.last_mut() else {
            return Err(PyRuntimeError::new_err(format!(
                "self.dim() cannot be 0 to view {} as {} (different element sizes)",
                self.dtype().torch_name(),
                dtype.torch_name()
            )));
        };
        if dtype == self.dtype().real() {
            *last *= 2;
            return Ok(self.view_as_real()?.view(&shape)?);
        }
        if dtype.real() != self.dtype() {
            return Err(PyNotImplementedError::new_err(format!(
                "view({dtype}) of a {} tensor is not implemented, only between complex numbers and \
                 their parts",
                self.dtype()
            )));
        }
        if *last % 2 != 0 {
            return Err(PyRuntimeError::new_err(format!(
                "self.size(-1) must be divisible by 2 to view {} as {} (different element sizes), \
                 but got {last}",
                self.dtype().torch_name(),
                dtype.torch_name()
            )));
        }
        *last /= 2;
        shape.push(2);
        Ok(self.view(&shape)?.view_as_complex()?)
    }
}

/// See `MatrixOperation`; `first` and `second` are its options.
#[pyfunction]
#[pyo3(signature = (name, inputs, first = false, second = false))]
fn _matrix_operation(
    name: &str,
    inputs: Vec<PyRef<'_, Tensor>>,
    first: bool,
    second: bool,
) -> PyResult<Tensor> {
    let operation = match name {
        "lu" => MatrixOperation::Lu,
        "swap" => MatrixOperation::Swap { back: first },
        "lu_solve" => MatrixOperation::LuSolve { transpose: first },
        "triangular" => MatrixOperation::Triangular {
            upper: first,
            unit: second,
        },
        "cholesky" => MatrixOperation::Cholesky,
        "qr" => MatrixOperation::Qr,
        "reflect" => MatrixOperation::Reflect { transpose: first },
        "eigh" => MatrixOperation::Eigh { vectors: first },
        "eig" => MatrixOperation::Eig { vectors: first },
        "svd" => MatrixOperation::Svd {
            vectors: first,
            full: second,
        },
        "ldl" => MatrixOperation::Ldl { hermitian: first },
        "ldl_solve" => MatrixOperation::LdlSolve { hermitian: first },
        _ => return Err(PyValueError::new_err(format!("unknown operation {name}"))),
    };
    let inputs: Vec<&Tensor> = inputs.iter().map(|input| &**input).collect();
    underived(name, &inputs, || {
        Tensor::matrix_operation(operation, &inputs)
    })
}

/// Samples of "gamma", "poisson", "binomial" or "normal", as float64.
#[pyfunction]
#[pyo3(signature = (name, first, second=None))]
fn _draw(name: &str, first: &Tensor, second: Option<&Tensor>) -> PyResult<Tensor> {
    let kind = match name {
        "gamma" => Draw::Gamma,
        "poisson" => Draw::Poisson,
        "binomial" => Draw::Binomial,
        "normal" => Draw::Normal,
        _ => return Err(PyValueError::new_err(format!("no distribution {name}"))),
    };
    Ok(Tensor::draw(kind, first, second)?)
}

/// Random numbers up to the largest one of int64, or of int32.
#[pyfunction]
fn _random_bits(long: bool, shape: Vec<usize>) -> Result<Tensor, TensorError> {
    Tensor::random_bits(long, shape)
}

/// The numbers from 0 to `len` - 1 in random order.
#[pyfunction]
fn _randperm(len: usize) -> Result<Tensor, TensorError> {
    Tensor::randperm(len)
}

/// Draws the random numbers of this thread from `generator`; None for those of `manual_seed`.
#[pyfunction]
fn _use_generator(generator: Option<PyRef<'_, PyGenerator>>) {
    crate::random::use_generator(generator.map(|generator| Arc::clone(&generator.generator)));
}

/// Everything that decides the next random numbers of this thread.
#[pyfunction]
fn _generator_state() -> Result<Tensor, TensorError> {
    let state = crate::random::generator_state();
    let shape = vec![state.len()];
    Tensor::from_vec(state, shape)
}

#[pyfunction]
fn _set_generator_state(state: PyRef<'_, Tensor>) -> Result<(), TensorError> {
    crate::random::set_generator_state(&state.cpu_values::<i64>().unwrap_or_default())
}

/// A seed for another generator.
#[pyfunction]
fn _random_seed() -> u64 {
    crate::random::random_seed()
}

/// Switches the recording of operations on or off, and returns what it was.
#[pyfunction]
fn _set_grad_enabled(enabled: bool) -> bool {
    crate::autograd::set_grad_enabled(enabled)
}

#[pyfunction]
#[pyo3(name = "multinomial", signature = (input, num_samples, replacement = false))]
fn py_multinomial(
    input: PyRef<'_, Tensor>,
    #[pyo3(from_py_with = num_samples)] num_samples: usize,
    replacement: bool,
) -> PyResult<Tensor> {
    Ok(input.multinomial(num_samples, replacement)?)
}

#[pyfunction]
#[pyo3(name = "argmax", signature = (input, dim = None, keepdim = false))]
fn py_argmax(input: PyRef<'_, Tensor>, dim: Option<JoinDim>, keepdim: bool) -> PyResult<Tensor> {
    Ok(input.argmax(dim.map(|dim| dim.0), keepdim)?)
}

#[pyfunction]
#[pyo3(name = "argmin", signature = (input, dim = None, keepdim = false))]
fn py_argmin(input: PyRef<'_, Tensor>, dim: Option<JoinDim>, keepdim: bool) -> PyResult<Tensor> {
    Ok(input.argmin(dim.map(|dim| dim.0), keepdim)?)
}

#[pyfunction]
#[pyo3(name = "randn", signature = (*size, dtype = None))]
fn py_randn(size: &Bound<'_, PyTuple>, dtype: Option<&str>) -> PyResult<Tensor> {
    Ok(Tensor::randn(new_size(size)?, dtype_or_default(dtype)?)?)
}

/// `rustorch.optim.Optimizer`, the base of the optimizers. It keeps the Python tensors, so it
/// sees later `requires_grad_` calls.
#[pyclass(name = "Optimizer", module = "rustorch.optim", subclass)]
struct PyOptimizer {
    parameters: Vec<Py<Tensor>>,
    optimizer: Box<dyn Optimizer + Send + Sync>,
}

#[pymethods]
impl PyOptimizer {
    #[getter]
    fn lr(&self) -> f64 {
        self.optimizer.lr()
    }

    #[setter]
    fn set_lr(&mut self, lr: &Bound<'_, PyAny>) -> PyResult<()> {
        self.optimizer.set_lr(setting(lr)?);
        Ok(())
    }

    fn step(&mut self, py: Python<'_>) -> PyResult<()> {
        let parameters: Vec<_> = self.parameters.iter().map(|p| p.borrow(py)).collect();
        let parameters: Vec<&Tensor> = parameters.iter().map(|p| &**p).collect();
        Ok(self.optimizer.step(&parameters)?)
    }

    fn _state<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let state = |tensors: NamedTensors| {
            let result = PyDict::new(py);
            for (name, tensor) in tensors {
                result.set_item(name, Bound::new(py, tensor)?)?;
            }
            Ok(result)
        };
        self.optimizer.state()?.into_iter().map(state).collect()
    }

    fn _set_state(&mut self, state: Vec<Bound<'_, PyDict>>) -> PyResult<()> {
        let mut states = Vec::with_capacity(state.len());
        for (state, parameter) in state.into_iter().zip(&self.parameters) {
            let mut tensors = NamedTensors::new();
            for (name, tensor) in state {
                // The averages follow the dtype of the parameter, like in PyTorch.
                let name: String = name.extract()?;
                let tensor: PyRef<'_, Tensor> = tensor.extract()?;
                let dtype = parameter.borrow(tensor.py()).dtype();
                let same = name == "step";
                let tensor = if same {
                    tensor.detach()
                } else {
                    tensor.detach().to(dtype)?
                };
                tensors.push((name, tensor));
            }
            states.push(tensors);
        }
        Ok(self.optimizer.set_state(states)?)
    }
}

#[pyclass(name = "SGD", module = "rustorch.optim", extends = PyOptimizer)]
struct PySgd;

#[pymethods]
impl PySgd {
    #[new]
    #[pyo3(signature = (params, lr = 1e-3, momentum = 0.0, dampening = 0.0, weight_decay = 0.0, nesterov = false, *, maximize = false))]
    #[allow(clippy::too_many_arguments)] // PyTorch's arguments.
    fn new(
        params: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = setting)] lr: f64,
        #[pyo3(from_py_with = setting)] momentum: f64,
        #[pyo3(from_py_with = setting)] dampening: f64,
        #[pyo3(from_py_with = setting)] weight_decay: f64,
        nesterov: bool,
        maximize: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base = PyOptimizer {
            parameters: parameters(params)?,
            optimizer: Box::new(Sgd::new(SgdOptions {
                lr,
                momentum,
                dampening,
                weight_decay,
                nesterov,
                maximize,
            })?),
        };
        Ok(PyClassInitializer::from(base).add_subclass(Self))
    }
}

fn adam(params: &Bound<'_, PyAny>, options: AdamOptions) -> PyResult<PyOptimizer> {
    Ok(PyOptimizer {
        parameters: parameters(params)?,
        optimizer: Box::new(Adam::new(options)?),
    })
}

#[pyclass(name = "Adam", module = "rustorch.optim", extends = PyOptimizer, subclass)]
struct PyAdam;

#[pymethods]
impl PyAdam {
    #[new]
    #[pyo3(signature = (params, lr = 1e-3, betas = [0.9, 0.999], eps = 1e-8, weight_decay = 0.0, amsgrad = false, *, maximize = false))]
    fn new(
        params: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = setting)] lr: f64,
        #[pyo3(from_py_with = two_settings)] betas: [f64; 2],
        #[pyo3(from_py_with = setting)] eps: f64,
        #[pyo3(from_py_with = setting)] weight_decay: f64,
        amsgrad: bool,
        maximize: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let options = AdamOptions {
            lr,
            betas,
            eps,
            weight_decay,
            decoupled_weight_decay: false,
            amsgrad,
            maximize,
        };
        Ok(PyClassInitializer::from(adam(params, options)?).add_subclass(Self))
    }
}

/// A subclass of `Adam`, as in PyTorch.
#[pyclass(name = "AdamW", module = "rustorch.optim", extends = PyAdam)]
struct PyAdamW;

#[pymethods]
impl PyAdamW {
    #[new]
    #[pyo3(signature = (params, lr = 1e-3, betas = [0.9, 0.999], eps = 1e-8, weight_decay = 1e-2, amsgrad = false, *, maximize = false))]
    fn new(
        params: &Bound<'_, PyAny>,
        #[pyo3(from_py_with = setting)] lr: f64,
        #[pyo3(from_py_with = two_settings)] betas: [f64; 2],
        #[pyo3(from_py_with = setting)] eps: f64,
        #[pyo3(from_py_with = setting)] weight_decay: f64,
        amsgrad: bool,
        maximize: bool,
    ) -> PyResult<PyClassInitializer<Self>> {
        let options = AdamOptions {
            lr,
            betas,
            eps,
            weight_decay,
            decoupled_weight_decay: true,
            amsgrad,
            maximize,
        };
        Ok(PyClassInitializer::from(adam(params, options)?)
            .add_subclass(PyAdam)
            .add_subclass(Self))
    }
}

/// The tensors that an optimizer updates, from any iterable.
fn parameters(params: &Bound<'_, PyAny>) -> PyResult<Vec<Py<Tensor>>> {
    if params.is_instance_of::<Tensor>() {
        return Err(PyTypeError::new_err(
            "params argument given to the optimizer should be an iterable of Tensors",
        ));
    }
    let mut parameters: Vec<Py<Tensor>> = Vec::new();
    for item in params.try_iter()? {
        let item = item?;
        let parameter = item.cast::<Tensor>().map_err(|_| {
            PyTypeError::new_err(format!(
                "optimizer can only optimize Tensors, but one of the params is {}",
                type_name(&item)
            ))
        })?;
        if !parameter.borrow().is_leaf() {
            return Err(PyValueError::new_err("can't optimize a non-leaf Tensor"));
        }
        if parameters.iter().any(|other| other.is(parameter)) {
            return Err(PyValueError::new_err(
                "optimizer got the same parameter twice",
            ));
        }
        parameters.push(parameter.clone().unbind());
    }
    if parameters.is_empty() {
        return Err(PyValueError::new_err(
            "optimizer got an empty parameter list",
        ));
    }
    Ok(parameters)
}

/// Wrong files and tensors are a ValueError; other errors keep their type, such as
/// FileNotFoundError.
fn file_error(error: std::io::Error) -> PyErr {
    match error.kind() {
        // Only our own errors: Windows also reports a folder as InvalidInput.
        std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput
            if error.raw_os_error().is_none() =>
        {
            PyValueError::new_err(error.to_string())
        }
        _ => error.into(),
    }
}

#[pyfunction]
fn save_file(tensors: &Bound<'_, PyMapping>, filename: PathBuf) -> PyResult<()> {
    let mut found: Vec<(String, PyRef<'_, Tensor>)> = Vec::new();
    for item in tensors.items()? {
        found.push(item.extract()?);
    }
    let named: Vec<_> = found
        .iter()
        .map(|(name, t)| (name.as_str(), &**t))
        .collect();
    crate::save_safetensors(filename, &named).map_err(file_error)
}

#[pyfunction]
#[pyo3(signature = (filename, device = "cpu"))]
fn load_file<'py>(
    py: Python<'py>,
    filename: PathBuf,
    device: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if device != "cpu" {
        return Err(PyValueError::new_err(format!(
            "device \"{device}\" is not supported, only \"cpu\""
        )));
    }
    let tensors = PyDict::new(py);
    for (name, tensor) in crate::load_safetensors(filename).map_err(file_error)? {
        tensors.set_item(name, Bound::new(py, tensor)?)?;
    }
    Ok(tensors)
}

/// Add the submodules, importable by their names.
fn add_submodules(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let functional = PyModule::new(py, "rustorch.nn.functional")?;
    functional.add_function(wrap_pyfunction!(py_mse_loss, &functional)?)?;
    functional.add_function(wrap_pyfunction!(py_cross_entropy, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_linear, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_conv2d, &functional)?)?;
    module.add_function(wrap_pyfunction!(nn::_conv_transpose2d, module)?)?;
    module.add_function(wrap_pyfunction!(nn::_interpolate2d, module)?)?;
    module.add_function(wrap_pyfunction!(nn::_attention, module)?)?;
    module.add_function(wrap_pyfunction!(nn::_group_norm, module)?)?;
    module.add_function(wrap_pyfunction!(nn::_gru_step, module)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_batch_norm, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_max_pool2d, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_avg_pool2d, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_adaptive_avg_pool2d, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_embedding, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_gelu, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_dropout, &functional)?)?;
    functional.add_function(wrap_pyfunction!(nn::py_layer_norm, &functional)?)?;
    let nn = PyModule::new(py, "rustorch.nn")?;
    nn.add_class::<nn::Parameter>()?;
    nn.add_class::<nn::Module>()?;
    nn.add_class::<nn::Sequential>()?;
    nn.add_class::<nn::ModuleList>()?;
    nn.add("functional", &functional)?;
    module.add("nn", &nn)?;
    let optim = PyModule::new(py, "rustorch.optim")?;
    optim.add_class::<PyOptimizer>()?;
    optim.add_class::<PySgd>()?;
    optim.add_class::<PyAdam>()?;
    optim.add_class::<PyAdamW>()?;
    module.add("optim", &optim)?;
    // `import rustorch.optim` looks here before it searches for files.
    let modules = py.import("sys")?.getattr("modules")?;
    modules.set_item("rustorch.nn", nn)?;
    modules.set_item("rustorch.nn.functional", functional)?;
    let safetensors = PyModule::new(py, "rustorch.safetensors")?;
    safetensors.add_function(wrap_pyfunction!(save_file, &safetensors)?)?;
    safetensors.add_function(wrap_pyfunction!(load_file, &safetensors)?)?;
    module.add("safetensors", &safetensors)?;
    modules.set_item("rustorch.safetensors", safetensors)?;
    modules.set_item("rustorch.optim", optim)
}

// Not verified without the GIL yet, so free-threaded Python keeps it enabled.
#[pymodule(gil_used = true)]
fn rustorch(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Tensor>()?;
    module.add_function(wrap_pyfunction!(py_where, module)?)?;
    module.add_function(wrap_pyfunction!(py_cat, module)?)?;
    module.add_function(wrap_pyfunction!(py_stack, module)?)?;
    module.add_function(wrap_pyfunction!(py_manual_seed, module)?)?;
    module.add_function(wrap_pyfunction!(py_set_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(py_get_num_threads, module)?)?;
    module.add_function(wrap_pyfunction!(py_zeros, module)?)?;
    module.add_function(wrap_pyfunction!(py_ones, module)?)?;
    module.add_function(wrap_pyfunction!(py_arange, module)?)?;
    module.add_function(wrap_pyfunction!(py_tril, module)?)?;
    module.add_function(wrap_pyfunction!(py_triu, module)?)?;
    module.add_function(wrap_pyfunction!(py_rand, module)?)?;
    module.add_function(wrap_pyfunction!(py_randn, module)?)?;
    module.add_function(wrap_pyfunction!(py_randint, module)?)?;
    module.add_function(wrap_pyfunction!(py_multinomial, module)?)?;
    module.add_function(wrap_pyfunction!(py_argmax, module)?)?;
    module.add_function(wrap_pyfunction!(py_argmin, module)?)?;
    module.add_function(wrap_pyfunction!(_matrix_operation, module)?)?;
    module.add_function(wrap_pyfunction!(_random_bits, module)?)?;
    module.add_function(wrap_pyfunction!(_draw, module)?)?;
    module.add_function(wrap_pyfunction!(_randperm, module)?)?;
    module.add_function(wrap_pyfunction!(_default_dtype, module)?)?;
    module.add_function(wrap_pyfunction!(_set_default_dtype, module)?)?;
    module.add_function(wrap_pyfunction!(_promote_types, module)?)?;
    module.add_function(wrap_pyfunction!(_use_generator, module)?)?;
    module.add_function(wrap_pyfunction!(_set_grad_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(_random_seed, module)?)?;
    module.add_function(wrap_pyfunction!(_generator_state, module)?)?;
    module.add_function(wrap_pyfunction!(_set_generator_state, module)?)?;
    module.add_class::<autograd::GradNode>()?;
    module.add_function(wrap_pyfunction!(autograd::_node, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_sparse, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_layout, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_parts, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_set_parts, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_coordinates, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_sum_rows, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_sparse_matmul, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_sparse_product, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_to_sparse_coo, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_to_dense, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_inside, module)?)?;
    module.add_function(wrap_pyfunction!(sparse::_add_to_rows, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_run_backward, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_join_results, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_keep, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_keep_result, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_set_pack, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_set_anomaly, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_set_forward, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_running, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_will_run, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_leads_elsewhere, module)?)?;
    module.add_function(wrap_pyfunction!(autograd::_edge, module)?)?;
    add_submodules(module)?;
    module.add_class::<PyGenerator>()?;
    module.add_function(wrap_pyfunction!(nn::_size_pair, module)?)?;
    module.add_function(wrap_pyfunction!(nn::_use_hooks_for_all, module)?)?;
    module.add_function(wrap_pyfunction!(nn::_random_parameters, module)?)?;
    // Names that only combine the ones above. They import the module that is being made.
    let py = module.py();
    let modules = py.import("sys")?.getattr("modules")?;
    modules.set_item("rustorch._native", module)?;
    let mut install = None;
    for (name, code) in [
        ("tensors", include_str!("python/tensors.py")),
        ("operations", include_str!("python/operations.py")),
        ("gradients", include_str!("python/gradients.py")),
        ("functions", include_str!("python/functions.py")),
        ("linalg", include_str!("python/linalg.py")),
        ("special", include_str!("python/special.py")),
        ("spectral", include_str!("python/spectral.py")),
        ("transforms", include_str!("python/transforms.py")),
        ("distributions", include_str!("python/distributions.py")),
        ("layers", include_str!("python/layers.py")),
        ("blocks", include_str!("python/blocks.py")),
        ("sequences", include_str!("python/sequences.py")),
        ("functional", include_str!("python/functional.py")),
        ("modules", include_str!("python/modules.py")),
        ("helpers", include_str!("python/helpers.py")),
        ("derivatives", include_str!("python/derivatives.py")),
        ("dispatch", include_str!("python/dispatch.py")),
        ("sparse", include_str!("python/sparse.py")),
        ("testing", include_str!("python/testing.py")),
        ("checkpoint", include_str!("python/checkpoint.py")),
        ("optim", include_str!("python/optim.py")),
        ("data", include_str!("python/data.py")),
        ("files", include_str!("python/files.py")),
        ("everyday", include_str!("python/everyday.py")),
    ] {
        let (file, name) = (format!("rustorch/_{name}.py"), format!("rustorch._{name}"));
        let [code, file, name] = [code.into(), file, name].map(CString::new);
        install = Some(PyModule::from_code(py, &code?, &file?, &name?)?);
    }
    if let Some(everyday) = install {
        everyday.call_method0("install")?;
    }
    Ok(())
}
