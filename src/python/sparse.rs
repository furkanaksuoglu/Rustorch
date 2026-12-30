//! Sparse tensors for Python, which puts them together from their parts.

use crate::autograd::{Node, reject_write};
use crate::sparse::Layout;
use crate::{Tensor, TensorError};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;

const LAYOUTS: [(&str, Layout); 6] = [
    ("strided", Layout::Strided),
    ("coo", Layout::Coo),
    ("csr", Layout::Csr),
    ("csc", Layout::Csc),
    ("bsr", Layout::Bsr),
    ("bsc", Layout::Bsc),
];

fn name_of(layout: Layout) -> &'static str {
    LAYOUTS[layout as usize].0
}

/// The operation that gave a tensor. For a sparse tensor, its values have the graph.
pub(super) fn node_of(tensor: &Tensor) -> Option<Arc<Node>> {
    match tensor.parts() {
        Some(parts) => parts.values.node.clone(),
        None => tensor.node.clone(),
    }
}

/// Fails for sparse tensors with a gradient, which a function would lose.
pub(super) fn refuse(tensors: &[&Tensor]) -> PyResult<()> {
    match tensors.iter().any(|x| x.is_sparse() && x.requires_grad()) {
        true => Err(PyRuntimeError::new_err(
            "this function does not support sparse tensors that require gradients",
        )),
        false => Ok(()),
    }
}

/// A sparse tensor made of `indices` (one tensor for "coo", otherwise two) and `values`.
#[pyfunction]
pub(super) fn _sparse(
    layout: &str,
    indices: Vec<PyRef<'_, Tensor>>,
    values: PyRef<'_, Tensor>,
    shape: Vec<usize>,
    coalesced: bool,
) -> PyResult<Tensor> {
    let known = LAYOUTS[1..].iter().find(|known| known.0 == layout);
    let &(_, layout) = known.ok_or_else(|| PyValueError::new_err(format!("no layout {layout}")))?;
    let indices = indices.iter().map(|index| index.alias()).collect();
    Ok(Tensor::sparse(
        layout,
        indices,
        values.alias(),
        shape,
        coalesced,
    )?)
}

#[pyfunction]
pub(super) fn _layout(tensor: PyRef<'_, Tensor>) -> &'static str {
    name_of(tensor.layout())
}

/// The layout, the positions and the values of a sparse tensor, and whether it is coalesced.
#[pyfunction]
pub(super) fn _parts(
    tensor: PyRef<'_, Tensor>,
) -> Option<(&'static str, Vec<Tensor>, Tensor, bool)> {
    let parts = tensor.parts()?;
    let name = name_of(parts.layout);
    Some((name, parts.indices, parts.values, parts.coalesced))
}

/// Gives a sparse tensor, and all others that share its parts, the positions and the values of
/// `other`. A leaf that requires gradients stays one.
#[pyfunction]
pub(super) fn _set_parts(slf: &Bound<'_, Tensor>, other: PyRef<'_, Tensor>) -> PyResult<()> {
    let mut target = slf.try_borrow_mut()?;
    let (Some(mine), Some(parts)) = (target.parts(), other.parts()) else {
        return Err(PyValueError::new_err("both tensors must be sparse"));
    };
    let earlier = mine.values;
    if earlier.dtype() != parts.values.dtype() {
        return Err(PyValueError::new_err(
            "the dtype of a sparse tensor cannot change",
        ));
    }
    if earlier.requires_grad() && earlier.is_leaf() {
        reject_write(&earlier, &parts.values).map_err(PyErr::from)?;
    }
    if target.shape != other.shape && target.storage.tensors() > 1 {
        // The others keep the old parts, which fit to their shape.
        let earlier = target.alias();
        target.storage = target
            .detach()
            .parts()
            .ok_or_else(|| PyValueError::new_err("both tensors must be sparse"))?
            .into_tensor(other.shape.clone())?
            .storage;
        drop(earlier);
    }
    let earlier = target.set_parts(parts)?;
    (target.shape, target.strides) = (other.shape.clone(), other.strides.clone());
    drop(target);
    // It can run code of the user when it goes.
    drop(earlier);
    Ok(())
}

/// The position of each value in all sparse dimensions, one column for each value.
#[pyfunction]
pub(super) fn _coordinates(tensor: PyRef<'_, Tensor>) -> PyResult<Tensor> {
    Ok(tensor.coordinates()?)
}

/// The product of a sparse matrix and a dense matrix or vector, without a gradient.
#[pyfunction]
pub(super) fn _sparse_matmul(
    tensor: PyRef<'_, Tensor>,
    dense: PyRef<'_, Tensor>,
) -> PyResult<Tensor> {
    Ok(tensor.sparse_matmul(&dense)?)
}

/// The product of two coalesced "coo" matrices, without a gradient.
#[pyfunction]
pub(super) fn _sparse_product(
    left: PyRef<'_, Tensor>,
    right: PyRef<'_, Tensor>,
) -> PyResult<Tensor> {
    Ok(left.sparse_product(&right)?)
}

/// The parts of a dense tensor that are not 0, with positions in the first `dims` dimensions.
#[pyfunction]
pub(super) fn _to_sparse_coo(tensor: PyRef<'_, Tensor>, dims: usize) -> PyResult<Tensor> {
    if dims == 0 || dims > tensor.ndim() {
        return Err(PyValueError::new_err("wrong number of sparse dimensions"));
    }
    Ok(tensor.to_sparse_coo(dims)?)
}

/// All elements of a sparse tensor.
#[pyfunction]
pub(super) fn _to_dense(tensor: PyRef<'_, Tensor>) -> PyResult<Tensor> {
    Ok(tensor.to_dense()?)
}

/// Whether each row of `indices` only has positions below the size of its dimension.
#[pyfunction]
pub(super) fn _inside(indices: PyRef<'_, Tensor>, sizes: Vec<usize>) -> PyResult<bool> {
    Ok(crate::sparse::inside(&indices, &sizes)?)
}

fn rows_of(rows: &Tensor, count: usize, len: usize) -> Result<Vec<usize>, TensorError> {
    let storage = rows.dense()?;
    let rows = storage.cpu_values::<i64>().unwrap_or_default();
    if rows.len() != count || rows.iter().any(|&row| row < 0 || row as usize >= len) {
        return Err(TensorError(format!(
            "expected {count} int64 positions below {len} for the rows"
        )));
    }
    Ok(rows.iter().map(|&row| row as usize).collect())
}

/// `len` rows of zeros, to which each row of `values` is added in the place that `rows` says.
#[pyfunction]
pub(super) fn _sum_rows(
    values: PyRef<'_, Tensor>,
    rows: PyRef<'_, Tensor>,
    len: usize,
) -> PyResult<Tensor> {
    let count = values.shape.first().copied().unwrap_or(0);
    Ok(values.sum_rows(rows_of(&rows, count, len)?, len)?)
}

/// Adds the rows of `values` to some rows of `target` in place, without looking at the others. False
/// if that is not possible for this tensor, so that nothing has changed.
#[pyfunction]
pub(super) fn _add_to_rows(
    target: PyRef<'_, Tensor>,
    rows: PyRef<'_, Tensor>,
    values: PyRef<'_, Tensor>,
) -> PyResult<bool> {
    reject_write(&target, &values).map_err(PyErr::from)?;
    let (Some(&len), Some(&count)) = (target.shape.first(), values.shape.first()) else {
        return Ok(false);
    };
    Ok(target.add_to_rows(&rows_of(&rows, count, len)?, &values)?)
}
