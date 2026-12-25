//! Neural network layers.

use crate::{DType, Tensor, TensorError, TensorIndex};

/// `input @ weight.t() + bias`, for an input of shape (..., in).
pub fn linear(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor, TensorError> {
    let output = input.matmul(&weight.t()?)?;
    match bias {
        Some(bias) => output.add(bias),
        None => Ok(output),
    }
}

/// The rows of `weight` at the int64 positions in `input`, always as a copy. The result has the
/// shape of `input` followed by the length of a row.
pub fn embedding(input: &Tensor, weight: &Tensor) -> Result<Tensor, TensorError> {
    let &[rows, _] = &weight.shape[..] else {
        return Err(TensorError("'weight' must be 2-D".into()));
    };
    if input.dtype() != DType::Int64 {
        return Err(TensorError(format!(
            "embedding needs int64 positions, but got {}",
            input.dtype()
        )));
    }
    // Indexing itself would count negative positions from the end.
    let positions = input.dense()?;
    let positions = positions
        .cpu_values::<i64>()
        .ok_or_else(|| TensorError("internal error: cannot read the positions".into()))?;
    if positions
        .iter()
        .any(|&position| position < 0 || position as usize >= rows)
    {
        return Err(TensorError("index out of range in self".into()));
    }
    let found = weight.index(&[TensorIndex::Tensor(input)])?;
    // A zero-dimensional index gives a view of the weights.
    Ok(if input.ndim() == 0 {
        found.clone()
    } else {
        found
    })
}

/// A learned vector for each of the positions 0, 1, ..., like `torch.nn.Embedding`.
pub struct Embedding {
    /// Shape (positions, length of a vector).
    pub weight: Tensor,
}

impl Embedding {
    /// Random weights from the generator of `manual_seed`, equal to PyTorch's for the same seed.
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let mut weight = Tensor::randn(vec![num_embeddings, embedding_dim], dtype)?;
        weight.set_requires_grad(true)?;
        Ok(Self { weight })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        embedding(input, &self.weight)
    }

    /// The tensors to pass to an optimizer.
    pub fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.weight]
    }
}

/// A fully connected layer, like `torch.nn.Linear`.
pub struct Linear {
    /// Shape (out, in).
    pub weight: Tensor,
    /// Shape (out).
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Random weights from the generator of `manual_seed`, equal to PyTorch's for the same seed.
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let inputs = in_features as f64;
        // Both bounds are 1 / sqrt(in), but PyTorch rounds the first one differently.
        let slope = 5f64.sqrt();
        let gain = (2.0 / (1.0 + slope * slope)).sqrt();
        let weight_bound = 3f64.sqrt() * (gain / inputs.sqrt());
        let bias_bound = if in_features > 0 {
            1.0 / inputs.sqrt()
        } else {
            0.0
        };
        let parameter = |shape, bound: f64| {
            let mut tensor = Tensor::uniform(shape, -bound, bound, dtype)?;
            tensor.set_requires_grad(true)?;
            Ok(tensor)
        };
        Ok(Self {
            weight: parameter(vec![out_features, in_features], weight_bound)?,
            bias: bias
                .then(|| parameter(vec![out_features], bias_bound))
                .transpose()?,
        })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        linear(input, &self.weight, self.bias.as_ref())
    }

    /// The tensors to pass to an optimizer.
    pub fn parameters(&self) -> Vec<&Tensor> {
        [&self.weight].into_iter().chain(&self.bias).collect()
    }
}
