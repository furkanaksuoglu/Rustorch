//! Neural network layers.

use crate::autograd::{self, Rule};
use crate::backend::{Storage, reserve};
use crate::{DType, Tensor, TensorError, fused, layout};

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

/// The rows of `weight` at the int64 or int32 positions in `input`, always as a copy. The result has the
/// shape of `input` followed by the length of a row.
pub fn embedding(input: &Tensor, weight: &Tensor) -> Result<Tensor, TensorError> {
    let &[rows, _] = &weight.shape[..] else {
        return Err(TensorError("'weight' must be 2-D".into()));
    };
    if !matches!(input.dtype(), DType::Int32 | DType::Int64) {
        return Err(TensorError(format!(
            "embedding needs int64 or int32 positions, but got {}",
            input.dtype()
        )));
    }
    // Indexing itself would count negative positions from the end.
    let positions = input.storage_as(DType::Int64)?;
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
    weight.take_rows(rows, &input.shape)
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
    let dtype = input.dtype();
    if dtype.is_half() {
        let (weight, bias) = (to_single(weight, dtype)?, to_single(bias, dtype)?);
        let input = input.to(DType::Float32)?;
        let output = layer_norm(
            &input,
            normalized_shape,
            weight.as_ref(),
            bias.as_ref(),
            eps,
        )?;
        return output.to(dtype);
    }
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
    if let (Some(weight), Some(bias)) = (weight, bias)
        && !autograd::tracks(&[input, weight, bias])
    {
        return Ok(normalize(input, len, eps, Some(([weight, bias], 1)))?.0);
    }
    let (mut output, _) = normalize(input, len, eps, None)?;
    if let Some(weight) = weight {
        output = output.mul(weight)?;
    }
    if let Some(bias) = bias {
        output = output.plus(bias)?;
    }
    Ok(output)
}

/// A weight for an input of the dtype `half`, which may be a float32 too, in float32.
fn to_single(tensor: Option<&Tensor>, half: DType) -> Result<Option<Tensor>, TensorError> {
    let convert = |tensor: &Tensor| match tensor.dtype() == half {
        true => tensor.to(DType::Float32),
        false => Ok(tensor.alias()), // Another dtype is an error later.
    };
    tensor.map(convert).transpose()
}

/// Scale each of `groups` groups of channels of each image to mean 0 and variance 1, then multiply
/// each channel by its `weight` and add its `bias`. The input has the shape (batch, channels, ...).
pub fn group_norm(
    input: &Tensor,
    groups: usize,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor, TensorError> {
    input.require_float("GroupNormKernelImpl")?;
    let dtype = input.dtype();
    if dtype.is_half() {
        let (weight, bias) = (to_single(weight, dtype)?, to_single(bias, dtype)?);
        let input = input.to(DType::Float32)?;
        return group_norm(&input, groups, weight.as_ref(), bias.as_ref(), eps)?.to(dtype);
    }
    let channels = input.shape.get(1).copied().unwrap_or(0);
    if input.ndim() < 2 || groups == 0 || channels % groups != 0 {
        return Err(TensorError(format!(
            "Expected number of channels in input to be divisible by num_groups, but got input of \
             shape {:?} and num_groups={groups}",
            input.shape
        )));
    }
    for (name, tensor) in [("weight", weight), ("bias", bias)] {
        if let Some(tensor) = tensor.filter(|tensor| tensor.shape != [channels]) {
            return Err(TensorError(format!(
                "Expected {name} to be a vector of size equal to the number of channels in input, \
                 but got {name} of shape {:?} and input of shape {:?}",
                tensor.shape, input.shape
            )));
        }
        if let Some(tensor) = tensor.filter(|tensor| tensor.dtype() != input.dtype()) {
            return Err(TensorError(format!(
                "group_norm: the {name} is {}, but the input is {}",
                tensor.dtype(),
                input.dtype()
            )));
        }
    }
    let run: usize = input.shape[2..].iter().product();
    let len = channels / groups * run;
    if let (Some(weight), Some(bias)) = (weight, bias)
        && input.numel() > 0
        && !autograd::tracks(&[input, weight, bias])
    {
        return Ok(normalize(input, len, eps, Some(([weight, bias], run)))?.0);
    }
    if let (Some(weight), Some(bias)) = (weight, bias)
        && input.numel() > 0
    {
        return fused::scaled_channels(input, weight, bias, (len, run), eps);
    }
    let (mut output, _) = normalize(input, len, eps, None)?;
    // One number for each channel, in a shape that broadcasts with the input.
    let mut wide = vec![1; input.ndim() - 1];
    wide[0] = channels as isize;
    if let Some(weight) = weight {
        output = output.mul(&weight.reshape(&wide)?)?;
    }
    if let Some(bias) = bias {
        output = output.plus(&bias.reshape(&wide)?)?;
    }
    Ok(output)
}

/// Scale each `len` elements that follow each other to mean 0 and variance 1. Also returns their
/// means and variances. `affine` as in `normalize_rows`, only without gradients.
fn normalize(
    input: &Tensor,
    len: usize,
    eps: f64,
    affine: Option<([&Tensor; 2], usize)>,
) -> Result<(Tensor, [Tensor; 2]), TensorError> {
    let new = |storage: Storage, shape: Vec<usize>| -> Result<Tensor, TensorError> {
        Ok(Tensor {
            storage: storage.into(),
            offset: 0,
            node: None,
            strides: layout(&shape)?.1,
            shape,
        })
    };
    let storages = match affine {
        Some(([weight, bias], run)) => Some((weight.dense()?, bias.dense()?, run)),
        None => None,
    };
    let affine = storages.as_ref();
    let affine = affine.map(|(weight, bias, run)| ([&**weight, &**bias], *run));
    let (output, [scales, means, rests, variances]) =
        input.dense()?.normalize_rows(len, eps, affine)?;
    let rows = scales.len();
    let output = new(output, input.shape.clone())?.recorded(&[input], |output| {
        let scales = new(scales, vec![rows])?;
        Ok(Rule::Normalize(
            len,
            eps,
            autograd::save_with_result(output, &scales)?,
        ))
    })?;
    let means = new(means, vec![rows])?.add(&new(rests, vec![rows])?)?;
    Ok((output, [means, new(variances, vec![rows])?]))
}

/// The averages of the means and variances that `batch_norm` has seen, one for each channel.
pub struct RunningStatistics<'a> {
    pub mean: &'a Tensor,
    pub var: &'a Tensor,
}

/// Scale each channel, the second dimension, to mean 0 and variance 1, then multiply by `weight`
/// and add `bias`. With `training`, the mean and the variance are those of this input, and
/// `running` moves towards them by the factor `momentum`. Otherwise they come from `running`.
pub fn batch_norm(
    input: &Tensor,
    running: Option<RunningStatistics<'_>>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> Result<Tensor, TensorError> {
    input.require_float("batch_norm")?;
    let dtype = input.dtype();
    if dtype.is_half() {
        let (weight, bias) = (to_single(weight, dtype)?, to_single(bias, dtype)?);
        let mean = to_single(running.as_ref().map(|running| running.mean), dtype)?;
        let var = to_single(running.as_ref().map(|running| running.var), dtype)?;
        let single = match (&mean, &var) {
            (Some(mean), Some(var)) => Some(RunningStatistics { mean, var }),
            _ => None,
        };
        let input = input.to(DType::Float32)?;
        let (weight, bias) = (weight.as_ref(), bias.as_ref());
        let output = batch_norm(&input, single, weight, bias, training, momentum, eps)?;
        if let (Some(running), Some(mean), Some(var), true) = (running, mean, var, training) {
            // These are copies if the statistics are not in float32.
            for (running, new) in [(running.mean, mean), (running.var, var)] {
                if running.dtype() == dtype {
                    running.overwrite(new.to(dtype)?)?;
                }
            }
        }
        return output.to(dtype);
    }
    let &[_, channels, ..] = &input.shape[..] else {
        return Err(TensorError(format!(
            "batch_norm expects an input of at least 2 dimensions, but got {:?}",
            input.shape
        )));
    };
    if input.numel() == 0 {
        return Err(TensorError(format!(
            "batch_norm: the input is empty, its shape is {:?}",
            input.shape
        )));
    }
    let given = [
        ("running_mean", running.as_ref().map(|running| running.mean)),
        ("running_var", running.as_ref().map(|running| running.var)),
        ("weight", weight),
        ("bias", bias),
    ];
    for (name, tensor) in given {
        let Some(tensor) = tensor else { continue };
        if tensor.shape != [channels] {
            return Err(TensorError(format!(
                "{name} should contain {channels} elements not {}",
                tensor.numel()
            )));
        }
        if tensor.dtype() != input.dtype() {
            return Err(TensorError(format!(
                "batch_norm: the {name} is {}, but the input is {}",
                tensor.dtype(),
                input.dtype()
            )));
        }
    }
    // One number for each channel, in a shape that broadcasts with the input.
    let mut wide = vec![1; input.ndim()];
    wide[1] = channels as isize;
    let mut output = match running {
        Some(running) if !training => {
            let scale = running.var.add_scalar(eps)?.sqrt()?;
            input
                .sub(&running.mean.reshape(&wide)?)?
                .div(&scale.reshape(&wide)?)?
        }
        running => {
            let len = input.numel() / channels;
            if len == 1 {
                return Err(TensorError(format!(
                    "Expected more than 1 value per channel when training, got input size {:?}",
                    input.shape
                )));
            }
            let (output, [mean, var]) = normalize(&input.transpose(0, 1)?, len, eps, None)?;
            if let Some(running) = running.filter(|_| training) {
                autograd::no_grad(|| {
                    // PyTorch keeps the variance without bias.
                    let var = var.mul_scalar(len as f64 / (len - 1) as f64)?;
                    for (running, new) in [(running.mean, mean), (running.var, var)] {
                        let old = running.mul_scalar(1.0 - momentum)?;
                        running.overwrite(old.add(&new.mul_scalar(momentum)?)?)?;
                    }
                    Ok(())
                })?;
            }
            output.transpose(0, 1)?
        }
    };
    if let Some(weight) = weight {
        output = output.mul(&weight.reshape(&wide)?)?;
    }
    if let Some(bias) = bias {
        output = output.plus(&bias.reshape(&wide)?)?;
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
