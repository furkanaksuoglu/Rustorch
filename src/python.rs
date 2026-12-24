//! Optional Python adapter; tensor computation stays in the native core.

use crate::{DType, Tensor, TensorError};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

impl From<TensorError> for PyErr {
    fn from(error: TensorError) -> Self {
        PyValueError::new_err(error.to_string())
    }
}

#[pymethods]
impl Tensor {
    /// Values must already match `dtype`; element conversion raises TypeError.
    #[new]
    #[pyo3(signature = (data, shape, dtype = "float32"))]
    fn py_new(data: &Bound<'_, PyAny>, shape: Vec<usize>, dtype: &str) -> PyResult<Self> {
        Ok(match dtype.parse::<DType>()? {
            DType::Bool => Self::from_vec(data.extract::<Vec<bool>>()?, shape),
            DType::Int64 => Self::from_vec(data.extract::<Vec<i64>>()?, shape),
            DType::Float32 => Self::from_vec(data.extract::<Vec<f32>>()?, shape),
            DType::Float64 => Self::from_vec(data.extract::<Vec<f64>>()?, shape),
        }?)
    }

    #[staticmethod]
    #[pyo3(name = "zeros", signature = (shape, dtype = "float32"))]
    fn py_zeros(shape: Vec<usize>, dtype: &str) -> Result<Self, TensorError> {
        Self::zeros_dtype(shape, dtype.parse()?)
    }

    #[staticmethod]
    #[pyo3(name = "ones", signature = (shape, dtype = "float32"))]
    fn py_ones(shape: Vec<usize>, dtype: &str) -> Result<Self, TensorError> {
        Self::ones_dtype(shape, dtype.parse()?)
    }

    #[pyo3(name = "to")]
    fn py_to(&self, dtype: &str) -> Result<Self, TensorError> {
        self.to(dtype.parse()?)
    }

    #[getter(dtype)]
    fn py_dtype(&self) -> &'static str {
        self.dtype().name()
    }

    /// Values as Python bool, int or float objects, matching `torch.Tensor.tolist()`.
    #[getter(data)]
    fn py_data(&self, py: Python<'_>) -> PyResult<PyObject> {
        fn list<T: crate::Element + ToPyObject>(
            tensor: &Tensor,
            py: Python<'_>,
        ) -> PyResult<PyObject> {
            let values = tensor.cpu_values::<T>();
            Ok(values
                .ok_or_else(|| TensorError("Tensor data is not on the CPU".into()))?
                .to_object(py))
        }
        match self.dtype() {
            DType::Bool => list::<bool>(self, py),
            DType::Int64 => list::<i64>(self, py),
            DType::Float32 => list::<f32>(self, py),
            DType::Float64 => list::<f64>(self, py),
        }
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

    #[pyo3(name = "ndim")]
    fn py_ndim(&self) -> usize {
        self.ndim()
    }

    #[pyo3(name = "__repr__")]
    fn py_repr(&self) -> String {
        self.__repr__()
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

    #[pyo3(name = "matmul")]
    fn py_matmul(&self, other: &Self) -> Result<Self, TensorError> {
        self.matmul(other)
    }

    #[pyo3(name = "__matmul__")]
    fn py_dunder_matmul(&self, other: &Self) -> Result<Self, TensorError> {
        self.__matmul__(other)
    }

    #[pyo3(name = "sum")]
    fn py_sum(&self) -> Result<Self, TensorError> {
        self.sum()
    }

    #[pyo3(name = "mean")]
    fn py_mean(&self) -> Result<Self, TensorError> {
        self.mean()
    }

    #[pyo3(name = "prod")]
    fn py_prod(&self) -> Result<Self, TensorError> {
        self.prod()
    }

    #[pyo3(name = "amax")]
    fn py_amax(&self) -> Result<Self, TensorError> {
        self.amax()
    }

    #[pyo3(name = "amin")]
    fn py_amin(&self) -> Result<Self, TensorError> {
        self.amin()
    }

    #[pyo3(name = "add")]
    fn py_add(&self, other: &Self) -> Result<Self, TensorError> {
        self.add(other)
    }

    #[pyo3(name = "sub")]
    fn py_sub(&self, other: &Self) -> Result<Self, TensorError> {
        self.sub(other)
    }

    #[pyo3(name = "mul")]
    fn py_mul(&self, other: &Self) -> Result<Self, TensorError> {
        self.mul(other)
    }

    #[pyo3(name = "div")]
    fn py_div(&self, other: &Self) -> Result<Self, TensorError> {
        self.div(other)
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
    fn py_dunder_add(&self, other: &Self) -> Result<Self, TensorError> {
        self.__add__(other)
    }

    #[pyo3(name = "__sub__")]
    fn py_dunder_sub(&self, other: &Self) -> Result<Self, TensorError> {
        self.__sub__(other)
    }

    #[pyo3(name = "__mul__")]
    fn py_dunder_mul(&self, other: &Self) -> Result<Self, TensorError> {
        self.__mul__(other)
    }

    #[pyo3(name = "__truediv__")]
    fn py_dunder_truediv(&self, other: &Self) -> Result<Self, TensorError> {
        self.__truediv__(other)
    }
}

#[pymodule]
fn rustorch(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Tensor>()?;
    Ok(())
}
