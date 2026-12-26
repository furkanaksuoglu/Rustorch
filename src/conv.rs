//! Two-dimensional convolution.

use crate::autograd::Rule;
use crate::backend::Windows;
use crate::nn::{linear, random_parameters};
use crate::{DType, Tensor, TensorError, layout};

/// Slide the filters `weight`, of shape (out channels, in channels, height, width), over images
/// of shape (batch, channels, height, width) or (channels, height, width). `stride` and
/// `padding`, the zeros around the image, are given for the height and the width.
pub fn conv2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: [usize; 2],
    padding: [usize; 2],
) -> Result<Tensor, TensorError> {
    let error = |message: String| Err(TensorError(message));
    let &[filters, channels, kernel_height, kernel_width] = &weight.shape[..] else {
        return error(format!(
            "conv2d needs a 4-D weight, but got weight of size {:?}",
            weight.shape
        ));
    };
    let (batch, image) = match input.shape[..] {
        [batch, channels, height, width] => (Some(batch), [channels, height, width]),
        [channels, height, width] => (None, [channels, height, width]),
        _ => {
            return error(format!(
                "Expected 3D (unbatched) or 4D (batched) input to conv2d, but got input of size: \
                 {:?}",
                input.shape
            ));
        }
    };
    if stride.contains(&0) {
        return error("non-positive stride is not supported".into());
    }
    if filters == 0 {
        return error(format!(
            "expected weight to be at least 1 at dimension 0, but got weight of size {:?} instead",
            weight.shape
        ));
    }
    if kernel_height == 0 || kernel_width == 0 {
        return error(format!(
            "kernel size should be greater than zero, but got kernel_height: {kernel_height} \
             kernel_width: {kernel_width}"
        ));
    }
    if image[0] != channels {
        return error(format!(
            "Given weight of size {:?}, expected input{:?} to have {channels} channels, but got \
             {} channels instead",
            weight.shape, input.shape, image[0]
        ));
    }
    if image[1..].contains(&0) && image[0] != 0 && batch != Some(0) {
        return error(format!(
            "Only zero batch or zero channel inputs are supported, but got input shape: {:?}",
            input.shape
        ));
    }
    if let Some(bias) = bias.filter(|bias| bias.shape != [filters]) {
        return error(format!(
            "Given weight of size {:?}, expected bias to be 1-dimensional with {filters} \
             elements, but got bias of size {:?} instead",
            weight.shape, bias.shape
        ));
    }
    for (name, tensor) in [("weight", Some(weight)), ("bias", bias)] {
        if let Some(tensor) = tensor.filter(|tensor| tensor.dtype() != input.dtype()) {
            return error(format!(
                "conv2d: the {name} is {}, but the input is {}",
                tensor.dtype(),
                input.dtype()
            ));
        }
    }
    let kernel = [kernel_height, kernel_width];
    let mut output = [0; 2];
    for axis in 0..2 {
        output[axis] = padding[axis]
            .checked_mul(2)
            .and_then(|both| both.checked_add(image[axis + 1]))
            .ok_or_else(|| TensorError("conv2d: the padding is too large".into()))?
            .checked_sub(kernel[axis])
            .ok_or_else(|| {
                TensorError(format!(
                    "Kernel size can't be greater than actual input size: the kernel is \
                     {kernel:?}, the image {:?} with padding {padding:?}",
                    &image[1..]
                ))
            })?
            / stride[axis]
            + 1;
    }
    let windows = Windows {
        batch: batch.unwrap_or(1),
        image,
        kernel,
        stride,
        padding,
        output,
    };
    // A convolution is a linear layer that sees one patch of the image at a time.
    let result = linear(
        &patches(input, windows)?,
        &weight.reshape(&[filters as isize, -1])?,
        bias,
    )?
    .transpose(1, 2)?;
    let mut shape = vec![filters as isize, output[0] as isize, output[1] as isize];
    shape.splice(0..0, batch.map(|batch| batch as isize));
    let mut result = result.reshape(&shape)?.contiguous()?;
    // Dimensions of size 1 kept the strides from before the transpose.
    result.strides = layout(&result.shape)?.1;
    Ok(result)
}

/// The elements under the filter at each of its positions: a tensor of shape (batch, positions,
/// elements of a filter).
fn patches(input: &Tensor, windows: Windows) -> Result<Tensor, TensorError> {
    let ([channels, ..], kernel, output) = (windows.image, windows.kernel, windows.output);
    // Checks that none of the products below overflows, even if there are no elements.
    layout(&[
        windows.batch,
        output[0],
        output[1],
        channels,
        kernel[0],
        kernel[1],
    ])?;
    let shape = vec![
        windows.batch,
        output[0] * output[1],
        channels * kernel[0] * kernel[1],
    ];
    Tensor {
        storage: input.dense()?.take_windows(&windows)?.into(),
        offset: 0,
        node: None,
        strides: layout(&shape)?.1,
        shape,
    }
    .recorded(&[input], |_| Ok(Rule::Windows(windows)))
}

/// A layer that slides learned filters over images, like `torch.nn.Conv2d`.
pub struct Conv2d {
    /// Shape (out channels, in channels, height, width).
    pub weight: Tensor,
    /// Shape (out channels).
    pub bias: Option<Tensor>,
    pub stride: [usize; 2],
    pub padding: [usize; 2],
}

impl Conv2d {
    /// Random weights from the generator of `manual_seed`, equal to PyTorch's for the same seed.
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        bias: bool,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let shape = vec![out_channels, in_channels, kernel_size[0], kernel_size[1]];
        let (weight, bias) = random_parameters(shape, bias, dtype)?;
        Ok(Self {
            weight,
            bias,
            stride,
            padding,
        })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        conv2d(
            input,
            &self.weight,
            self.bias.as_ref(),
            self.stride,
            self.padding,
        )
    }

    /// The tensors to pass to an optimizer.
    pub fn parameters(&self) -> Vec<&Tensor> {
        [&self.weight].into_iter().chain(&self.bias).collect()
    }
}
