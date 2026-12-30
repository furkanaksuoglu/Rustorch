//! Sparse tensors, which only keep the positions and the values of some elements.
//!
//! The values are a tensor of their own, so an operation on them is recorded for `backward` like
//! any other, and a sparse tensor needs no rules. The shared memory of a sparse tensor holds its
//! `Parts` in the place of elements. Functions that do not know sparse tensors fail in `validate`.

use crate::autograd::{self, Rule, lock};
#[cfg(feature = "python")]
use crate::backend::SparseRows;
use crate::backend::{SharedStorage, Storage, reserve};
use crate::{Change, DType, Device, Tensor, TensorError, layout};
use std::sync::Mutex;

/// How the positions of a sparse tensor are written down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Not sparse: all elements are in memory.
    Strided,
    /// One column with the position in every sparse dimension for each value.
    Coo,
    /// Where the values of each row start, and the column of each value.
    Csr,
    /// Where the values of each column start, and the row of each value.
    Csc,
    /// `Csr` with small matrices as values.
    Bsr,
    /// `Csc` with small matrices as values.
    Bsc,
}

impl Layout {
    pub(crate) fn by_rows(self) -> bool {
        matches!(self, Self::Csr | Self::Bsr)
    }

    pub(crate) fn in_blocks(self) -> bool {
        matches!(self, Self::Bsr | Self::Bsc)
    }
}

#[derive(Debug)]
pub(crate) struct Parts {
    pub(crate) layout: Layout,
    /// One int64 matrix for `Coo`; the starts and then the other positions for the rest.
    pub(crate) indices: Vec<Tensor>,
    pub(crate) values: Tensor,
    /// Whether the positions of `Coo` are sorted and none is there twice.
    pub(crate) coalesced: bool,
}

impl Parts {
    /// The same positions with other values.
    pub(crate) fn with(&self, values: Tensor) -> Self {
        Self {
            layout: self.layout,
            indices: self.indices.iter().map(Tensor::alias).collect(),
            values,
            coalesced: self.coalesced,
        }
    }
}

fn error<T>(message: String) -> Result<T, TensorError> {
    Err(TensorError(message))
}

/// The positions in a tensor in row-major order.
fn numbers(tensor: &Tensor) -> Result<Vec<i64>, TensorError> {
    let storage = tensor.storage_as(DType::Int64)?;
    Ok(storage.cpu_values::<i64>().unwrap_or_default().to_vec())
}

fn product(sizes: &[usize]) -> usize {
    sizes.iter().product()
}

impl Tensor {
    /// A sparse tensor whose element at `indices[:, i]` is `values[i]`. Values with the same position
    /// add up. The values have more dimensions if `indices` has fewer rows than the shape.
    pub fn sparse_coo(
        indices: &Self,
        values: &Self,
        shape: Vec<usize>,
    ) -> Result<Self, TensorError> {
        let (indices, values) = (indices.alias(), values.alias());
        Self::sparse(Layout::Coo, vec![indices], values, shape, false)
    }

    /// A sparse matrix in one of the compressed layouts: `starts` says where the values of each row
    /// (or column) begin, and `others` in which column (or row) each value is. All of them can
    /// have the same batch dimensions before their own.
    pub fn sparse_compressed(
        layout: Layout,
        starts: &Self,
        others: &Self,
        values: &Self,
        shape: Vec<usize>,
    ) -> Result<Self, TensorError> {
        if matches!(layout, Layout::Strided | Layout::Coo) {
            return error(format!("{layout:?} is not a compressed layout"));
        }
        let indices = vec![starts.alias(), others.alias()];
        Self::sparse(layout, indices, values.alias(), shape, true)
    }

    /// Checks everything that the other functions rely on, so that a wrong position is an error here.
    pub(crate) fn sparse(
        kind: Layout,
        indices: Vec<Self>,
        values: Self,
        shape: Vec<usize>,
        coalesced: bool,
    ) -> Result<Self, TensorError> {
        for tensor in indices.iter().chain([&values]) {
            tensor.validate()?;
        }
        let fits = |index: &Self| match index.dtype() {
            DType::Int64 => true,
            other => other == DType::Int32 && kind != Layout::Coo,
        };
        if !indices.iter().all(fits) {
            return error(
                "the positions of a sparse tensor must be int64, or int32 in a compressed one"
                    .into(),
            );
        }
        let wrong = || {
            let sizes: Vec<_> = indices.iter().map(|index| &index.shape).collect();
            let values = &values.shape;
            error(format!(
                "positions of the shapes {sizes:?} and values of the shape {values:?} do not fit \
                 a sparse tensor of the shape {shape:?}"
            ))
        };
        if kind == Layout::Coo {
            let [index] = &indices[..] else {
                return wrong();
            };
            let &[dims, count] = &index.shape[..] else {
                return wrong();
            };
            if dims > shape.len() || values.shape != [&[count], &shape[dims..]].concat() {
                return wrong();
            }
            for (dim, row) in numbers(index)?.chunks_exact(count.max(1)).enumerate() {
                if let Some(place) = row.iter().find(|&&x| x < 0 || x as usize >= shape[dim]) {
                    let size = shape[dim];
                    return error(format!(
                        "size is inconsistent with indices: for dim {dim}, size is {size} but \
                         found index {place}"
                    ));
                }
            }
        } else {
            let [starts, others] = &indices[..] else {
                return wrong();
            };
            let batch = starts.ndim().saturating_sub(1);
            let block = if kind.in_blocks() { 2 } else { 0 };
            if starts.ndim() == 0
                || shape.len() < batch + 2
                || others.ndim() != batch + 1
                || values.ndim() != shape.len() - 1 + block
                || starts.shape[..batch] != shape[..batch]
                || others.shape[..batch] != shape[..batch]
                || values.shape[..batch + 1] != others.shape[..]
                || values.shape[batch + 1 + block..] != shape[batch + 2..]
            {
                return wrong();
            }
            let mut sizes = [shape[batch], shape[batch + 1]];
            if kind.in_blocks() {
                let block = &values.shape[batch + 1..batch + 3];
                for (size, &block) in sizes.iter_mut().zip(block) {
                    if block == 0 || *size % block != 0 {
                        return wrong();
                    }
                    *size /= block;
                }
            }
            if !kind.by_rows() {
                sizes.reverse();
            }
            let ([lines, places], count) = (sizes, others.shape[batch]);
            if starts.shape[batch] != lines + 1 {
                return wrong();
            }
            for starts in numbers(starts)?.chunks_exact(lines + 1) {
                let ordered = starts.windows(2).all(|pair| pair[0] <= pair[1]);
                if starts[0] != 0 || starts[lines] != count as i64 || !ordered {
                    return error(format!(
                        "the starts of the lines of a sparse tensor must go from 0 to {count} and \
                         never down, but they are {starts:?}"
                    ));
                }
            }
            let outside = |x: &&i64| **x < 0 || **x as usize >= places;
            if let Some(place) = numbers(others)?.iter().find(outside) {
                return error(format!(
                    "the position {place} is outside of a sparse tensor with {places} places"
                ));
            }
        }
        let parts = Parts {
            layout: kind,
            indices,
            values,
            coalesced,
        };
        parts.into_tensor(shape)
    }

    /// How the elements are kept.
    pub fn layout(&self) -> Layout {
        let parts = self.storage.parts();
        parts.map_or(Layout::Strided, |parts| lock(parts).layout)
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.storage.parts().is_some()
    }

    /// The parts of a sparse tensor, which share their memory with it.
    pub(crate) fn parts(&self) -> Option<Parts> {
        let parts = lock(self.storage.parts()?);
        Some(parts.with(parts.values.alias()))
    }

    /// The same positions with the values that `change` makes. None if this tensor is not sparse.
    pub(crate) fn with_values(
        &self,
        change: impl FnOnce(&Self) -> Result<Self, TensorError>,
    ) -> Option<Result<Self, TensorError>> {
        let parts = self.parts()?;
        let result = change(&parts.values);
        Some(result.and_then(|values| parts.with(values).into_tensor(self.shape.clone())))
    }

    /// The position of each value in all sparse dimensions, one column for each, where the
    /// values of blocks count one by one. This is what `Coo` needs.
    pub(crate) fn coordinates(&self) -> Result<Self, TensorError> {
        let Some(parts) = self.parts() else {
            return error("a dense tensor has no positions".into());
        };
        let [starts, others] = &parts.indices[..] else {
            return Ok(parts.indices[0].alias());
        };
        let batch = starts.ndim() - 1;
        let block = match parts.layout.in_blocks() {
            true => [parts.values.shape[batch + 1], parts.values.shape[batch + 2]],
            false => [1, 1],
        };
        let (lines, each) = (starts.shape[batch] - 1, others.shape[batch]);
        let (starts, others) = (numbers(starts)?, numbers(others)?);
        let batches = product(&self.shape[..batch]);
        let count = batches * each * product(&block);
        let mut places = Vec::new();
        for dim in 0..batch {
            let (inner, size) = (product(&self.shape[dim + 1..batch]), self.shape[dim]);
            let mut row = reserve(count)?;
            for number in 0..batches {
                let place = (number / inner % size) as i64;
                row.extend(std::iter::repeat_n(place, count / batches));
            }
            places.push(row);
        }
        let [mut rows, mut columns] = [reserve(count)?, reserve(count)?];
        for number in 0..batches {
            let starts = &starts[number * (lines + 1)..];
            let others = &others[number * each..(number + 1) * each];
            for line in 0..lines {
                let Some(others) = others.get(starts[line] as usize..starts[line + 1] as usize)
                else {
                    // They were right at first, but programs can write to them.
                    return error("the starts of the lines of a sparse tensor are wrong".into());
                };
                for &other in others {
                    let other = other as usize;
                    let (row, column) = match parts.layout.by_rows() {
                        true => (line, other),
                        false => (other, line),
                    };
                    for inside in 0..product(&block) {
                        rows.push((row * block[0] + inside / block[1]) as i64);
                        columns.push((column * block[1] + inside % block[1]) as i64);
                    }
                }
            }
        }
        places.extend([rows, columns]);
        Self::from_vec(places.concat(), vec![batch + 2, count])
    }

    /// All elements, where those without a position are 0. A dense tensor stays as it is.
    pub fn to_dense(&self) -> Result<Self, TensorError> {
        let Some(parts) = self.parts() else {
            return Ok(self.alias());
        };
        let (rows, dims) = self.rows()?;
        let shape = [&[rows.len()], &self.shape[dims..]].concat();
        let values = autograd::with_shape(&parts.values, &shape)?;
        let sums = values.sum_rows(rows, product(&self.shape[..dims]))?;
        autograd::with_shape(&sums, &self.shape)
    }

    /// The position of each value if the sparse dimensions were a single one, and how many these are.
    fn rows(&self) -> Result<(Vec<usize>, usize), TensorError> {
        let indices = self.coordinates()?;
        let (dims, count) = (indices.shape[0], indices.shape[1]);
        let mut rows = vec![0usize; count];
        for (dim, row) in numbers(&indices)?.chunks_exact(count.max(1)).enumerate() {
            let size = self.shape[dim];
            for (sum, &place) in rows.iter_mut().zip(row) {
                // They were right at first, but programs can write to them.
                if place < 0 || place as usize >= size {
                    return error(format!("the position {place} does not fit the size {size}"));
                }
                *sum = *sum * size + place as usize;
            }
        }
        Ok((rows, dims))
    }

    /// A "coo" tensor where values with the same position have become one.
    fn merged(&self, parts: &Parts) -> Result<Self, TensorError> {
        self.distinct(parts, |rows, len| parts.values.sum_rows(rows, len))
    }

    /// The gradient of this tensor, from that of its values. Each value at the same position has the
    /// gradient of the whole element, so only one of them counts.
    pub(crate) fn gradient_from(&self, parts: &Parts, values: Self) -> Result<Self, TensorError> {
        if parts.coalesced || parts.layout != Layout::Coo {
            return parts.with(values).into_tensor(self.shape.clone());
        }
        self.distinct(parts, |rows, len| {
            let mut first = vec![0; len];
            for (index, &row) in rows.iter().enumerate() {
                first[row] = index;
            }
            values.contiguous()?.take_rows(first, &[len])
        })
    }

    /// A "coo" tensor with each position of this one once, in order. `join` makes its values: it gets
    /// the new place of each value, and how many there are.
    fn distinct(
        &self,
        parts: &Parts,
        join: impl FnOnce(Vec<usize>, usize) -> Result<Self, TensorError>,
    ) -> Result<Self, TensorError> {
        let (rows, dims) = self.rows()?;
        let mut kept = rows.clone();
        kept.sort_unstable();
        kept.dedup();
        let place = |row| kept.partition_point(|other| other < row);
        let places: Vec<usize> = rows.iter().map(place).collect();
        if places.len() != parts.values.shape[0] {
            return error("a sparse tensor needs one position for each value".into());
        }
        let values = join(places, kept.len())?;
        let position = |dim: usize| {
            let (inner, size) = (product(&self.shape[dim + 1..dims]), self.shape[dim]);
            kept.iter().map(move |row| (row / inner % size) as i64)
        };
        let indices = Self::from_vec(
            (0..dims).flat_map(position).collect(),
            vec![dims, kept.len()],
        )?;
        let parts = Parts {
            layout: Layout::Coo,
            indices: vec![indices],
            values,
            coalesced: true,
        };
        parts.into_tensor(self.shape.clone())
    }

    /// This sparse matrix by rows.
    #[cfg(feature = "python")]
    fn by_rows(&self) -> Result<SparseRows, TensorError> {
        let &[height, width] = &self.shape[..] else {
            return error("a product needs a sparse matrix".into());
        };
        if let Some(Parts {
            layout: Layout::Csr,
            indices,
            ..
        }) = self.parts()
        {
            // Already by rows. A place that a program has changed must not reach the kernel.
            let place = |x: i64, most: usize| usize::try_from(x).ok().filter(|&x| x <= most);
            let (starts, columns) = (numbers(&indices[0])?, numbers(&indices[1])?);
            let starts: Option<Vec<_>> = starts.iter().map(|&x| place(x, columns.len())).collect();
            let columns = columns.iter().enumerate();
            let places: Option<Vec<_>> = columns
                .map(|(index, &x)| Some((place(x, width.checked_sub(1)?)?, index)))
                .collect();
            return match (starts, places) {
                (Some(starts), Some(places)) if starts.is_sorted() => {
                    Ok(SparseRows { starts, places })
                }
                _ => error("a sparse tensor has positions outside of its shape".into()),
            };
        }
        let positions = self.coordinates()?;
        if positions.shape[0] != 2 {
            return error("a product needs a sparse matrix whose values are numbers".into());
        }
        let positions = numbers(&positions)?;
        let (rows, columns) = positions.split_at(positions.len() / 2);
        let mut starts = vec![0; height + 1];
        for (&row, &column) in rows.iter().zip(columns) {
            if row < 0 || column < 0 || row as usize >= height || column as usize >= width {
                return error(format!(
                    "the position {row}, {column} is outside of the shape {:?}",
                    self.shape
                ));
            }
            starts[row as usize + 1] += 1;
        }
        for row in 0..height {
            starts[row + 1] += starts[row];
        }
        let (mut next, mut places) = (starts.clone(), vec![(0, 0); rows.len()]);
        for (place, (&row, &column)) in rows.iter().zip(columns).enumerate() {
            let next = &mut next[row as usize];
            places[*next] = (column as usize, place);
            *next += 1;
        }
        Ok(SparseRows { starts, places })
    }

    /// The product of this sparse matrix and a dense matrix or vector, without a record.
    #[cfg(feature = "python")]
    pub(crate) fn sparse_matmul(&self, dense: &Self) -> Result<Self, TensorError> {
        let (rows, values) = (self.by_rows()?, self.parts().map(|parts| parts.values));
        let fits = dense.ndim() > 0 && dense.ndim() < 3 && dense.shape[0] == self.shape[1];
        let Some(values) = values.filter(|values| fits && values.dtype() == dense.dtype()) else {
            return error(format!(
                "a sparse matrix of the shape {:?} and a tensor of the shape {:?} do not fit",
                self.shape, dense.shape
            ));
        };
        let shape = [&self.shape[..1], &dense.shape[1..]].concat();
        let (_, strides) = layout(&shape)?;
        let (values, dense) = (values.dense()?, dense.dense()?);
        let storage = values.sparse_matmul(&rows, &dense, product(&shape[1..]))?;
        Ok(Self {
            storage: storage.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        })
    }

    /// `self * factor`, which can be sparse.
    pub(crate) fn scaled(&self, factor: f64) -> Result<Self, TensorError> {
        let result = self.with_values(|values| values.mul_scalar(factor));
        result.unwrap_or_else(|| self.mul_scalar(factor))
    }

    /// Gives this sparse tensor, and all others that share its parts, new ones of the same shape. A
    /// leaf that requires gradients stays one. The result is the earlier parts.
    pub(crate) fn set_parts(&self, mut parts: Parts) -> Result<Option<Parts>, TensorError> {
        let Some(place) = self.storage.parts() else {
            return error("expected a sparse tensor".into());
        };
        let earlier = lock(place).values.alias();
        if earlier.requires_grad() && earlier.is_leaf() {
            parts.values = parts.values.detach();
            match &earlier.node {
                Some(node) if parts.values.shape == earlier.shape => {
                    #[cfg(feature = "python")]
                    node.belongs_to(&parts.values);
                    parts.values.node = Some(node.clone());
                }
                _ => parts.values.set_requires_grad(true)?,
            }
        }
        Ok(Some(std::mem::replace(&mut *lock(place), parts)))
    }

    /// `self += other` for a sparse tensor of the same shape and dtype, without a record. Rows that
    /// it does not have are not even read, if that is possible.
    pub(crate) fn add_sparse(&self, other: &Self) -> Result<(), TensorError> {
        if self.is_sparse() {
            let sum = self.detach().joined(&other.detach())?;
            let merged = match sum.parts() {
                Some(parts) if !parts.coalesced => sum.merged(&parts)?,
                _ => sum,
            };
            let Some(parts) = merged.parts() else {
                return error("only sparse parameters in the coo layout can be changed".into());
            };
            // The earlier parts go here, when nothing is locked.
            return self.set_parts(parts).map(drop);
        }
        let (rows, dims) = other.rows()?;
        if let (1, Some(parts)) = (dims, other.parts())
            && self.add_to_rows(&rows, &parts.values)?
        {
            return Ok(());
        }
        let (dense, rate) = (other.to_dense()?, 1.0);
        self.change(&dense, &dense, Change::Scaled { keep: 1.0, rate })
    }

    /// Adds the rows of `values` to `rows` of this tensor in place. False if that is not possible,
    /// so that nothing has changed. The rows must be in range.
    pub(crate) fn add_to_rows(&self, rows: &[usize], values: &Self) -> Result<bool, TensorError> {
        let dtype = values.dtype();
        let fits = self.ndim() > 0 && values.ndim() > 0 && self.shape[1..] == values.shape[1..];
        if !fits || !self.owns_all(dtype) || dtype.wide() != dtype {
            return Ok(false);
        }
        let (values, width) = (values.dense()?, product(&self.shape[1..]));
        self.storage
            .write(|storage| storage.add_to_rows(&values, rows, width))?;
        Ok(true)
    }

    /// The reverse of `take_rows`: `len` rows of zeros, to which each row of `self` is added in the
    /// place that `rows` says. These must be in range.
    pub(crate) fn sum_rows(&self, rows: Vec<usize>, len: usize) -> Result<Self, TensorError> {
        let shape = [&[len], &self.shape[1..]].concat();
        let (total, strides) = layout(&shape)?;
        let width = product(&self.shape[1..]);
        Self {
            storage: self.dense()?.add_rows(&rows, width, total)?.into(),
            offset: 0,
            node: None,
            shape,
            strides,
        }
        .recorded(&[self], |_| Ok(Rule::sum_rows(rows)))
    }

    /// `self + other`, where either can be sparse. Only the sum of two sparse tensors is sparse.
    pub(crate) fn joined(&self, other: &Self) -> Result<Self, TensorError> {
        match (self.parts(), other.parts()) {
            (None, None) => self.add(other),
            (Some(left), Some(right))
                if left.layout == Layout::Coo
                    && right.layout == Layout::Coo
                    && left.indices[0].shape[0] == right.indices[0].shape[0]
                    && self.shape == other.shape =>
            {
                let parts = Parts {
                    layout: Layout::Coo,
                    indices: vec![Self::cat(&[&left.indices[0], &right.indices[0]], 1)?],
                    values: Self::cat(&[&left.values, &right.values], 0)?,
                    coalesced: false,
                };
                let many = parts.values.numel() > self.numel();
                let result = parts.into_tensor(self.shape.clone())?;
                match result.parts() {
                    // A sum of many gradients would grow forever.
                    Some(parts) if many => result.merged(&parts),
                    _ => Ok(result),
                }
            }
            _ => self.to_dense()?.add(&other.to_dense()?),
        }
    }
}

impl Parts {
    pub(crate) fn into_tensor(self, shape: Vec<usize>) -> Result<Tensor, TensorError> {
        let (_, strides) = layout(&shape)?;
        let empty = Storage::zeros(Device::Cpu, 0, self.values.dtype())?;
        Ok(Tensor {
            storage: SharedStorage::sparse(empty, Mutex::new(self)),
            offset: 0,
            node: None,
            shape,
            strides,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Result<(Tensor, Tensor), TensorError> {
        let indices = Tensor::from_vec(vec![0_i64, 1, 1, 2, 0, 0], vec![2, 3])?;
        let mut values = Tensor::new(vec![3.0, 4.0, 5.0], vec![3])?;
        values.set_requires_grad(true)?;
        Ok((Tensor::sparse_coo(&indices, &values, vec![2, 3])?, values))
    }

    #[test]
    fn values_with_one_position_add_up() -> Result<(), TensorError> {
        let (sparse, values) = example()?;
        assert_eq!(
            (sparse.layout(), values.layout()),
            (Layout::Coo, Layout::Strided)
        );
        let dense = sparse.to_dense()?;
        assert_eq!(dense.cpu_data().unwrap(), [0.0, 0.0, 3.0, 9.0, 0.0, 0.0]);
        let weights = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3])?;
        dense.mul(&weights)?.sum()?.backward()?;
        assert_eq!(values.grad().unwrap().cpu_data().unwrap(), [3.0, 4.0, 4.0]);
        // Six values would fit into the dense tensor, but nine do not, so that they are merged.
        let sum = sparse.joined(&sparse)?.joined(&sparse)?;
        assert_eq!(sum.parts().unwrap().values.cpu_data().unwrap(), [9.0, 27.0]);
        assert_eq!(sum.to_dense()?.cpu_data().unwrap()[2..4], [9.0, 27.0]);
        Ok(())
    }

    #[test]
    fn compressed_layouts_give_the_same_matrix() -> Result<(), TensorError> {
        let index = |values: &[i64]| Tensor::from_vec(values.to_vec(), vec![values.len()]);
        let values = Tensor::new(vec![1.0, 2.0, 3.0], vec![3])?;
        let (starts, others) = (index(&[0, 1, 3])?, index(&[1, 0, 1])?);
        let make =
            |layout| Tensor::sparse_compressed(layout, &starts, &others, &values, vec![2, 2]);
        #[cfg(feature = "python")]
        {
            let vector = Tensor::new(vec![1.0, 10.0], vec![2])?;
            let product = make(Layout::Csr)?.sparse_matmul(&vector)?;
            assert_eq!(product.cpu_data().unwrap(), [10.0, 32.0]);
            let product = make(Layout::Csc)?.sparse_matmul(&vector)?;
            assert_eq!(product.cpu_data().unwrap(), [20.0, 31.0]);
            assert!(vector.sparse_matmul(&vector).is_err());
        }
        let rows = make(Layout::Csr)?.to_dense()?;
        assert_eq!(rows.cpu_data().unwrap(), [0.0, 1.0, 2.0, 3.0]);
        let columns = make(Layout::Csc)?.to_dense()?;
        assert_eq!(columns.cpu_data().unwrap(), [0.0, 2.0, 1.0, 3.0]);
        let blocks = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 2, 2])?;
        let blocks = Tensor::sparse_compressed(
            Layout::Bsr,
            &index(&[0, 0, 1])?,
            &index(&[0])?,
            &blocks,
            vec![4, 2],
        )?;
        let expected = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(blocks.to_dense()?.cpu_data().unwrap(), expected);
        Ok(())
    }

    #[test]
    fn wrong_positions_and_unknown_functions_are_errors() -> Result<(), TensorError> {
        let index =
            |values: &[i64], shape: &[usize]| Tensor::from_vec(values.to_vec(), shape.into());
        let value = Tensor::new(vec![1.0], vec![1])?;
        for place in [-1, 2] {
            assert!(Tensor::sparse_coo(&index(&[place], &[1, 1])?, &value, vec![2]).is_err());
        }
        for (starts, other) in [([0, 2], 0), ([1, 1], 0), ([0, 1], 3), ([0, 1], -1)] {
            let (starts, other) = (index(&starts, &[2])?, index(&[other], &[1])?);
            let csr = Tensor::sparse_compressed(Layout::Csr, &starts, &other, &value, vec![1, 3]);
            assert!(csr.is_err());
        }
        let (sparse, _) = example()?;
        assert!(sparse.exp().is_err() && sparse.add(&sparse).is_err() && sparse.sum().is_err());
        assert!(sparse.reshape(&[6]).is_err() && sparse.transpose(0, 1).is_err());
        Ok(())
    }

    #[test]
    fn sums_of_sparse_and_dense_gradients() -> Result<(), TensorError> {
        let (sparse, _) = example()?;
        let sparse = sparse.detach();
        let twice = sparse.joined(&sparse)?;
        assert_eq!(
            (twice.layout(), twice.parts().unwrap().values.numel()),
            (Layout::Coo, 6)
        );
        let ones = Tensor::ones(vec![2, 3])?;
        for sum in [twice.joined(&ones)?, ones.joined(&twice)?] {
            assert_eq!(sum.cpu_data().unwrap(), [1.0, 1.0, 7.0, 19.0, 1.0, 1.0]);
        }
        let copy = sparse.clone();
        assert_eq!(copy.to_dense()?.cpu_data(), sparse.to_dense()?.cpu_data());
        assert!(!copy.shares_storage(&sparse));
        Ok(())
    }
}
