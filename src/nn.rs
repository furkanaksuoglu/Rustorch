//! Neural network layers.

use crate::{DType, Tensor, TensorError};

/// `input @ weight.t() + bias`, for an input of shape (in) or (batch, in).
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
