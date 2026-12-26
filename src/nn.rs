//! Neural network layers.

use crate::autograd::{self, Rule};
use crate::backend::{Storage, reserve};
use crate::{DType, Tensor, TensorError, layout};
use std::sync::{Arc, Mutex};

/// `input @ weight.t() + bias`, for an input of shape (..., in).
pub fn linear(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor, TensorError> {
    let output = input.matmul(&weight.t()?)?;
    match bias {
        Some(bias) => output.plus(bias),
        None => Ok(output),
    }
}

/// The rows of `weight` at the int64 positions in `input`, always as a copy. The result has the
/// shape of `input` followed by the length of a row.
pub fn embedding(input: &Tensor, weight: &Tensor) -> Result<Tensor, TensorError> {
    let &[rows, width] = &weight.shape[..] else {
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
    let mut rows = reserve(positions.len())?;
    rows.extend(positions.iter().map(|&position| position as usize));
    let mut shape = input.shape.clone();
    shape.push(width);
    let (_, strides) = layout(&shape)?;
    weight.validate()?;
    let steps = [weight.strides[0], weight.strides[1]];
    let storage = weight.storage.read();
    Tensor {
        storage: storage
            .take_rows(weight.offset, steps, &rows, width)?
            .into(),
        offset: 0,
        node: None,
        shape,
        strides,
    }
    .recorded(&[weight], |_| {
        Ok(Rule::Rows(Mutex::new(Some(Arc::new(rows)))))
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

/// Scale the last dimensions, which must be `normalized_shape`, to mean 0 and variance 1, then
/// multiply by `weight` and add `bias`. `eps` is added to the variance.
pub fn layer_norm(
    input: &Tensor,
    normalized_shape: &[usize],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor, TensorError> {
    input.require_float("LayerNormKernelImpl")?;
    if normalized_shape.is_empty() {
        return Err(TensorError(
            "Expected normalized_shape to be at least 1-dimensional, but got []".into(),
        ));
    }
    for (name, tensor) in [("weight", weight), ("bias", bias)] {
        let Some(tensor) = tensor else { continue };
        if tensor.shape != normalized_shape {
            return Err(TensorError(format!(
                "Expected {name} to be of same shape as normalized_shape, but got {name} of \
                 shape {:?} and normalized_shape = {normalized_shape:?}",
                tensor.shape
            )));
        }
        if tensor.dtype() != input.dtype() {
            return Err(TensorError(format!(
                "layer_norm: the {name} is {}, but the input is {}",
                tensor.dtype(),
                input.dtype()
            )));
        }
    }
    if !input.shape.ends_with(normalized_shape) {
        return Err(TensorError(format!(
            "Given normalized_shape={normalized_shape:?}, expected input with these last \
             dimensions, but got input of size {:?}",
            input.shape
        )));
    }
    let len = normalized_shape.iter().product();
    let (output, scales) = input.dense()?.normalize_rows(len, eps)?;
    let new = |storage: Storage, shape: Vec<usize>| -> Result<Tensor, TensorError> {
        Ok(Tensor {
            storage: storage.into(),
            offset: 0,
            node: None,
            strides: layout(&shape)?.1,
            shape,
        })
    };
    let rows = scales.len();
    let mut output = new(output, input.shape.clone())?.recorded(&[input], |output| {
        let scales = new(scales, vec![rows])?;
        Ok(Rule::Normalize(
            len,
            autograd::save_with_result(output, &scales)?,
        ))
    })?;
    if let Some(weight) = weight {
        output = output.mul(weight)?;
    }
    if let Some(bias) = bias {
        output = output.plus(bias)?;
    }
    Ok(output)
}

/// Normalizes the last dimensions of its input, like `torch.nn.LayerNorm`.
pub struct LayerNorm {
    pub normalized_shape: Vec<usize>,
    pub eps: f64,
    /// The shape `normalized_shape`, starting with ones.
    pub weight: Option<Tensor>,
    /// The shape `normalized_shape`, starting with zeros.
    pub bias: Option<Tensor>,
}

impl LayerNorm {
    pub fn new(
        normalized_shape: Vec<usize>,
        eps: f64,
        weight: bool,
        bias: bool,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let parameter = |create: fn(Vec<usize>, DType) -> Result<Tensor, TensorError>| {
            let mut tensor = create(normalized_shape.clone(), dtype)?;
            tensor.set_requires_grad(true)?;
            Ok(tensor)
        };
        Ok(Self {
            weight: weight.then(|| parameter(Tensor::ones_dtype)).transpose()?,
            bias: bias.then(|| parameter(Tensor::zeros_dtype)).transpose()?,
            normalized_shape,
            eps,
        })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        layer_norm(
            input,
            &self.normalized_shape,
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.eps,
        )
    }

    /// The tensors to pass to an optimizer.
    pub fn parameters(&self) -> Vec<&Tensor> {
        self.weight.iter().chain(&self.bias).collect()
    }
}

/// The starting weights of `Linear` and `Conv2d`, of the given `shape`, and the bias, one number
/// for each output.
pub(crate) fn random_parameters(
    shape: Vec<usize>,
    bias: bool,
    dtype: DType,
) -> Result<(Tensor, Option<Tensor>), TensorError> {
    let outputs = shape[0];
    let inputs: f64 = shape[1..].iter().map(|&size| size as f64).product();
    // Both bounds are 1 / sqrt(in), but PyTorch rounds the first one differently.
    let slope = 5f64.sqrt();
    let gain = (2.0 / (1.0 + slope * slope)).sqrt();
    let weight_bound = 3f64.sqrt() * (gain / inputs.sqrt());
    let bias_bound = if inputs > 0.0 {
        1.0 / inputs.sqrt()
    } else {
        0.0
    };
    let parameter = |shape, bound: f64| {
        let mut tensor = Tensor::uniform(shape, -bound, bound, dtype)?;
        tensor.set_requires_grad(true)?;
        Ok(tensor)
    };
    let weight = parameter(shape, weight_bound)?;
    let bias = bias.then(|| parameter(vec![outputs], bias_bound));
    Ok((weight, bias.transpose()?))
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
        let (weight, bias) = random_parameters(vec![out_features, in_features], bias, dtype)?;
        Ok(Self { weight, bias })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        linear(input, &self.weight, self.bias.as_ref())
    }

    /// The tensors to pass to an optimizer.
    pub fn parameters(&self) -> Vec<&Tensor> {
        [&self.weight].into_iter().chain(&self.bias).collect()
    }
}
