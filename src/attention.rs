//! Scaled dot product attention.

use crate::autograd::{self, Rule};
use crate::backend::{
    Arith, COSTLY, CpuData, PRODUCTS, Storage, extremum, multiply, pairwise_sum, pairwise_sum_by,
    reserve_zeroed, rounded,
};
use crate::threads::for_matrices;
use crate::{DType, Tensor, TensorError, layout};

/// The sizes of an attention. In each of the `matrices`, `queries` are compared with `keys` by
/// their `width` numbers, and the rows of `values` numbers that belong to the keys are mixed.
#[derive(Clone, Copy)]
pub(crate) struct Attention {
    matrices: usize,
    queries: usize,
    keys: usize,
    width: usize,
    values: usize,
    pub(crate) scale: f64,
    pub(crate) causal: bool,
}

/// The matrix number `index` of matrices of `len` elements.
fn matrix<T>(values: &[T], len: usize, index: usize) -> &[T] {
    &values[index * len..(index + 1) * len]
}

impl Attention {
    /// How many keys a query sees.
    fn visible(&self, query: usize) -> usize {
        if self.causal {
            self.keys.min(query + 1)
        } else {
            self.keys
        }
    }

    /// The mixed values, and the share that each query gives to each key. Every matrix goes
    /// through all steps before the next one, so that it stays in the cache.
    fn mix<T: Arith>(&self, [query, key, value]: [&[T]; 3]) -> Result<[Vec<T>; 2], TensorError> {
        let (queries, keys, width, values) = (self.queries, self.keys, self.width, self.values);
        let scale: T = rounded(self.scale);
        let mut shares = reserve_zeroed(self.matrices * queries * keys)?;
        let mut output = reserve_zeroed(self.matrices * queries * values)?;
        for_matrices(
            (&mut shares, queries * keys),
            (&mut output, queries * values),
            COSTLY,
            |index, shares, output| {
                let query = matrix(query, queries * width, index);
                let key = matrix(key, keys * width, index);
                multiply(shares, query, key, (queries, width, keys), [false, true])?;
                for (query, row) in shares.chunks_exact_mut(keys).enumerate() {
                    let (row, hidden) = row.split_at_mut(self.visible(query));
                    hidden.fill(T::ZERO);
                    row.iter_mut().for_each(|x| *x = x.mul(scale));
                    let max = extremum(row, true);
                    row.iter_mut().for_each(|x| *x = x.sub(max).exp());
                    let sum = pairwise_sum(row);
                    row.iter_mut().for_each(|x| *x = x.div(sum));
                }
                let value = matrix(value, keys * values, index);
                multiply(output, shares, value, (queries, keys, values), [false; 2])
            },
        )?;
        Ok([output, shares])
    }

    /// The gradients of the queries, keys and values from the gradient of the mixed values.
    fn gradients<T: Arith>(
        &self,
        gradient: &[T],
        [query, key, value, shares]: [&[T]; 4],
    ) -> Result<[Vec<T>; 3], TensorError> {
        let (queries, keys, width, values) = (self.queries, self.keys, self.width, self.values);
        let scale: T = rounded(self.scale);
        // The gradient of the products of queries and keys.
        let mut slopes = reserve_zeroed(self.matrices * queries * keys)?;
        let mut for_value = reserve_zeroed(value.len())?;
        for_matrices(
            (&mut slopes, queries * keys),
            (&mut for_value, keys * values),
            COSTLY,
            |index, slopes, for_value| {
                let gradient = matrix(gradient, queries * values, index);
                let value = matrix(value, keys * values, index);
                let shares = matrix(shares, queries * keys, index);
                let sizes = (queries, values, keys);
                multiply(slopes, gradient, value, sizes, [false, true])?;
                let rows = slopes.chunks_exact_mut(keys).zip(shares.chunks_exact(keys));
                for (query, (row, shares)) in rows.enumerate() {
                    let (row, hidden) = row.split_at_mut(self.visible(query));
                    hidden.fill(T::ZERO);
                    let shares = &shares[..row.len()];
                    let sum = pairwise_sum_by(row, shares, T::mul);
                    let pairs = row.iter_mut().zip(shares);
                    pairs.for_each(|(x, &share)| *x = x.sub(sum).mul(share).mul(scale));
                }
                let sizes = (keys, queries, values);
                multiply(for_value, shares, gradient, sizes, [true, false])
            },
        )?;
        let mut for_query = reserve_zeroed(query.len())?;
        let mut for_key = reserve_zeroed(key.len())?;
        for_matrices(
            (&mut for_query, queries * width),
            (&mut for_key, keys * width),
            (PRODUCTS / keys).max(1),
            |index, for_query, for_key| {
                let slopes = matrix(&slopes, queries * keys, index);
                let query = matrix(query, queries * width, index);
                let key = matrix(key, keys * width, index);
                multiply(for_query, slopes, key, (queries, keys, width), [false; 2])?;
                let sizes = (keys, queries, width);
                multiply(for_key, slopes, query, sizes, [true, false])
            },
        )?;
        Ok([for_query, for_key, for_value])
    }

    /// The same attention from operations that can be differentiated any number of times.
    pub(crate) fn by_parts(&self, inputs: &[Tensor]) -> Result<Tensor, TensorError> {
        let [query, key, value] = inputs else {
            return Err(TensorError("internal error: attention has 3 inputs".into()));
        };
        let scores = query.matmul(&key.transpose(-1, -2)?)?;
        let mut scores = scores.mul_scalar(self.scale)?;
        if self.causal {
            let ones = Tensor::ones_dtype(vec![self.queries, self.keys], DType::Bool)?;
            scores = scores.masked_fill(&ones.triu(1)?, f64::NEG_INFINITY)?;
        }
        scores.softmax(-1)?.matmul(value)
    }

    /// The gradients of the three inputs. `saved` holds them and the shares.
    pub(crate) fn input_gradients(
        &self,
        gradient: &Tensor,
        saved: [Tensor; 4],
    ) -> Result<[Tensor; 3], TensorError> {
        let [query, key, value, _] = &saved;
        if gradient.numel() != self.matrices * self.queries * self.values {
            // Only a caller that changed the public `shape` of a result can get this error.
            return Err(TensorError(format!(
                "a gradient of shape {:?} does not fit this attention",
                gradient.shape
            )));
        }
        let shapes = [query, key, value].map(|tensor| tensor.shape.clone());
        let gradient = gradient.dense()?;
        let [query, key, value, shares] = [0, 1, 2, 3].map(|index| saved[index].dense());
        let (query, key, value, shares) = (query?, key?, value?, shares?);
        let storages = match (&*gradient, &*query, &*key, &*value, &*shares) {
            (
                Storage::Cpu(CpuData::Float32(gradient)),
                Storage::Cpu(CpuData::Float32(query)),
                Storage::Cpu(CpuData::Float32(key)),
                Storage::Cpu(CpuData::Float32(value)),
                Storage::Cpu(CpuData::Float32(shares)),
            ) => self
                .gradients(gradient, [query, key, value, shares])?
                .map(CpuData::Float32),
            (
                Storage::Cpu(CpuData::Float64(gradient)),
                Storage::Cpu(CpuData::Float64(query)),
                Storage::Cpu(CpuData::Float64(key)),
                Storage::Cpu(CpuData::Float64(value)),
                Storage::Cpu(CpuData::Float64(shares)),
            ) => self
                .gradients(gradient, [query, key, value, shares])?
                .map(CpuData::Float64),
            _ => return Err(TensorError("attention needs one float dtype".into())),
        };
        let [query, key, value] = storages;
        let [query_shape, key_shape, value_shape] = shapes;
        Ok([
            tensor(query, query_shape)?,
            tensor(key, key_shape)?,
            tensor(value, value_shape)?,
        ])
    }
}

fn tensor(data: CpuData, shape: Vec<usize>) -> Result<Tensor, TensorError> {
    Ok(Tensor {
        storage: Storage::Cpu(data).into(),
        offset: 0,
        node: None,
        strides: layout(&shape)?.1,
        shape,
    })
}

/// `softmax(query @ key.transpose(-2, -1) * scale) @ value`. With `causal`, a query sees only the
/// keys up to its own position. `scale` is 1 / sqrt(width) if None. All dimensions before the
/// last two must be the same, and there must be elements.
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    causal: bool,
    scale: Option<f64>,
) -> Result<Tensor, TensorError> {
    let error = || {
        TensorError(format!(
            "attention needs queries, keys and values of the shapes (..., queries, width), \
             (..., keys, width) and (..., keys, values) with elements, but got {:?}, {:?} and {:?}",
            query.shape, key.shape, value.shape
        ))
    };
    let (
        [batch @ .., queries, width],
        [key_batch @ .., keys, key_width],
        [value_batch @ .., value_keys, values],
    ) = (&query.shape[..], &key.shape[..], &value.shape[..])
    else {
        return Err(error());
    };
    let (dtype, wide) = (query.dtype(), query.dtype().wide());
    if dtype.is_half() && key.dtype() == dtype && value.dtype() == dtype {
        let [query, key, value] = [query.to(wide)?, key.to(wide)?, value.to(wide)?];
        return scaled_dot_product_attention(&query, &key, &value, causal, scale)?.to(dtype);
    }
    let empty = [query, key, value].iter().any(|input| input.numel() == 0);
    if batch != key_batch
        || batch != value_batch
        || width != key_width
        || keys != value_keys
        || empty
    {
        return Err(error());
    }
    let sizes = Attention {
        matrices: batch.iter().product(),
        queries: *queries,
        keys: *keys,
        width: *width,
        values: *values,
        scale: scale.unwrap_or_else(|| 1.0 / (*width as f64).sqrt()),
        causal,
    };
    let shape = [batch, &[*queries, *values]].concat();
    let shares_shape = [batch, &[*queries, *keys]].concat();
    // Checks that the sizes do not overflow.
    layout(&shape)?;
    layout(&shares_shape)?;
    let saved = [query.snapshot()?, key.snapshot()?, value.snapshot()?];
    let [q, k, v] = saved.each_ref().map(Tensor::dense);
    let (q, k, v) = (q?, k?, v?);
    let [output, shares] = match (&*q, &*k, &*v) {
        (
            Storage::Cpu(CpuData::Float32(q)),
            Storage::Cpu(CpuData::Float32(k)),
            Storage::Cpu(CpuData::Float32(v)),
        ) => sizes.mix([q, k, v])?.map(CpuData::Float32),
        (
            Storage::Cpu(CpuData::Float64(q)),
            Storage::Cpu(CpuData::Float64(k)),
            Storage::Cpu(CpuData::Float64(v)),
        ) => sizes.mix([q, k, v])?.map(CpuData::Float64),
        _ => return Err(TensorError("attention needs one float dtype".into())),
    };
    tensor(output, shape)?.recorded(&[query, key, value], |_| {
        let [query, key, value] = saved;
        let shares = tensor(shares, shares_shape)?;
        Ok(Rule::Attention(
            sizes,
            Box::new([
                autograd::keep([query, key])?,
                autograd::keep([value, shares])?,
            ]),
        ))
    })
}
