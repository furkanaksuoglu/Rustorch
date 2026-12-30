//! Two-dimensional convolution and pooling.

use crate::autograd::{self, Rule};
use crate::backend::{Mix, Region, Regions, Resizing, Windows, reserve};
use crate::nn::random_parameters;
use crate::{DType, Tensor, TensorError, layout};

/// The zeros around the image in a convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Padding {
    /// Above and below, and to the left and to the right.
    Zeros([usize; 2]),
    /// As many as the result needs to have the size of the image.
    Same,
}

/// How the filters of a convolution move. The pairs are for the height and the width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvOptions {
    pub stride: [usize; 2],
    pub padding: Padding,
    /// How far apart the pixels under a filter are.
    pub dilation: [usize; 2],
    /// Cuts the channels into this many parts, each with its own filters.
    pub groups: usize,
}

impl Default for ConvOptions {
    fn default() -> Self {
        Self {
            stride: [1; 2],
            padding: Padding::Zeros([0; 2]),
            dilation: [1; 2],
            groups: 1,
        }
    }
}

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
    let options = ConvOptions {
        stride,
        padding: Padding::Zeros(padding),
        ..ConvOptions::default()
    };
    conv2d_with(input, weight, bias, options)
}

/// `conv2d` with all options. The filters have only the input channels of their own group.
pub fn conv2d_with(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvOptions,
) -> Result<Tensor, TensorError> {
    let ConvOptions {
        stride,
        padding,
        dilation,
        groups,
    } = options;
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
    if dilation.contains(&0) {
        return error("dilation should be greater than zero".into());
    }
    if groups == 0 {
        return error("non-positive groups is not supported".into());
    }
    if padding == Padding::Same && stride != [1; 2] {
        return error("padding='same' is not supported for strided convolutions".into());
    }
    if filters == 0 {
        return error(format!(
            "expected weight to be at least 1 at dimension 0, but got weight of size {:?} instead",
            weight.shape
        ));
    }
    if filters % groups != 0 {
        return error(format!(
            "Given groups={groups}, expected weight to be divisible by {groups} at dimension 0, \
             but got weight of size {:?} instead",
            weight.shape
        ));
    }
    if kernel_height == 0 || kernel_width == 0 {
        return error(format!(
            "kernel size should be greater than zero, but got kernel_height: {kernel_height} \
             kernel_width: {kernel_width}"
        ));
    }
    let expected = channels.saturating_mul(groups);
    if image[0] != expected {
        return error(format!(
            "Given groups={groups}, weight of size {:?}, expected input{:?} to have {expected} \
             channels, but got {} channels instead",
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
    if input.dtype().is_half() {
        let wide = |tensor: &Tensor| tensor.to(tensor.dtype().wide());
        let (weight, bias) = (wide(weight)?, bias.map(wide).transpose()?);
        return conv2d_with(&wide(input)?, &weight, bias.as_ref(), options)?.to(input.dtype());
    }
    let kernel = [kernel_height, kernel_width];
    // From the first to the last pixel under the filter.
    let mut span = [0; 2];
    for axis in 0..2 {
        span[axis] = (kernel[axis] - 1)
            .checked_mul(dilation[axis])
            .and_then(|span| span.checked_add(1))
            .ok_or_else(|| TensorError("the dilation is too large".into()))?;
    }
    let (padding, output) = match padding {
        Padding::Zeros(zeros) => (zeros, positions([image[1], image[2]], span, stride, zeros)?),
        // An odd number of zeros has one more below and to the right.
        Padding::Same => (span.map(|span| (span - 1) / 2), [image[1], image[2]]),
    };
    let windows = Windows {
        batch: batch.unwrap_or(1),
        image,
        kernel,
        stride,
        dilation,
        padding,
        output,
    };
    let images = windows.batch;
    // Checks that no size overflows, even if there are no elements.
    let shape = [images, filters, output[0], output[1]];
    layout(&shape)?;
    layout(&[&shape[..], &[channels], &kernel].concat())?;
    let positions = output[0] * output[1];
    let result = input
        .dense()?
        .convolve(&*weight.dense()?, &windows, groups)?;
    // A convolution is a linear layer that sees one patch of the image at a time.
    let mut result = if let Some(storage) = result {
        let shape = vec![images, filters, positions];
        Tensor {
            storage: storage.into(),
            offset: 0,
            node: None,
            strides: layout(&shape)?.1,
            shape,
        }
        .recorded(&[weight, input], |_| {
            Ok(Rule::Convolution(
                windows,
                groups,
                autograd::saved(weight, input)?,
            ))
        })?
    } else {
        by_patches(weight, input, windows, groups)?
    };
    if let Some(bias) = bias {
        result = result.plus(&bias.unsqueeze(1)?)?;
    }
    let mut shape = vec![filters as isize, output[0] as isize, output[1] as isize];
    shape.splice(0..0, batch.map(|batch| batch as isize));
    result.reshape(&shape)
}

/// A convolution as a matrix product with the patches of the images, of the shape (batch, filters,
/// positions).
pub(crate) fn by_patches(
    weight: &Tensor,
    input: &Tensor,
    windows: Windows,
    groups: usize,
) -> Result<Tensor, TensorError> {
    let (filters, patch) = (weight.shape[0], weight.shape[1..].iter().product());
    let positions = windows.output.iter().product();
    let reshape = |tensor: &Tensor, sizes: &[usize]| {
        tensor.reshape(&sizes.iter().map(|&size| size as isize).collect::<Vec<_>>())
    };
    let patches = patches(input, windows)?;
    if groups == 1 {
        return reshape(weight, &[filters, patch])?.matmul(&patches);
    }
    // The patches of a group are next to each other.
    let patches = reshape(&patches, &[windows.batch, groups, patch, positions])?;
    let result = reshape(weight, &[groups, filters / groups, patch])?.matmul(&patches)?;
    reshape(&result, &[windows.batch, filters, positions])
}

/// How the filters of `conv_transpose2d` move. The pairs are for the height and the width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvTransposeOptions {
    pub stride: [usize; 2],
    /// How many rows and columns are cut off on each side of the result.
    pub padding: [usize; 2],
    /// More rows at the bottom and columns on the right of the result.
    pub output_padding: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
}

impl Default for ConvTransposeOptions {
    fn default() -> Self {
        Self {
            stride: [1; 2],
            padding: [0; 2],
            output_padding: [0; 2],
            dilation: [1; 2],
            groups: 1,
        }
    }
}

/// The reverse direction of `conv2d`: every pixel adds a copy of the filters to the result, which
/// is usually larger than the image. The filters `weight` have the shape (in channels, out
/// channels of a group, height, width).
pub fn conv_transpose2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: ConvTransposeOptions,
) -> Result<Tensor, TensorError> {
    let ConvTransposeOptions {
        stride,
        padding,
        output_padding,
        dilation,
        groups,
    } = options;
    let error = |message: String| Err(TensorError(message));
    let &[filters, channels, kernel_height, kernel_width] = &weight.shape[..] else {
        return error(format!(
            "conv_transpose2d needs a 4-D weight, but got weight of size {:?}",
            weight.shape
        ));
    };
    let (batch, image) = match input.shape[..] {
        [batch, channels, height, width] => (Some(batch), [channels, height, width]),
        [channels, height, width] => (None, [channels, height, width]),
        _ => {
            return error(format!(
                "Expected 3D (unbatched) or 4D (batched) input to conv_transpose2d, but got input \
                 of size: {:?}",
                input.shape
            ));
        }
    };
    if stride.contains(&0) {
        return error("non-positive stride is not supported".into());
    }
    if dilation.contains(&0) {
        return error("dilation should be greater than zero".into());
    }
    if groups == 0 {
        return error("non-positive groups is not supported".into());
    }
    if filters == 0 || filters % groups != 0 {
        return error(format!(
            "Given groups={groups}, expected weight to be divisible by {groups} at dimension 0, \
             but got weight of size {:?} instead",
            weight.shape
        ));
    }
    if channels == 0 || kernel_height == 0 || kernel_width == 0 {
        return error(format!(
            "conv_transpose2d needs filters with elements, but got weight of size {:?}",
            weight.shape
        ));
    }
    if image[0] != filters {
        return error(format!(
            "Given transposed=1, weight of size {:?}, expected input{:?} to have {filters} \
             channels, but got {} channels instead",
            weight.shape, input.shape, image[0]
        ));
    }
    if image[1..].contains(&0) {
        return error(format!(
            "Only zero batch inputs are supported, but got input shape: {:?}",
            input.shape
        ));
    }
    if (0..2).any(|axis| output_padding[axis] >= stride[axis].max(dilation[axis])) {
        return error("output padding must be smaller than either stride or dilation".into());
    }
    let too_large = || TensorError("the result of conv_transpose2d is too large".into());
    let outputs = channels.checked_mul(groups).ok_or_else(too_large)?;
    if let Some(bias) = bias.filter(|bias| bias.shape != [outputs]) {
        return error(format!(
            "Given transposed=1, weight of size {:?}, expected bias to be 1-dimensional with \
             {outputs} elements, but got bias of size {:?} instead",
            weight.shape, bias.shape
        ));
    }
    for (name, tensor) in [("weight", Some(weight)), ("bias", bias)] {
        if let Some(tensor) = tensor.filter(|tensor| tensor.dtype() != input.dtype()) {
            return error(format!(
                "conv_transpose2d: the {name} is {}, but the input is {}",
                tensor.dtype(),
                input.dtype()
            ));
        }
    }
    let kernel = [kernel_height, kernel_width];
    let mut size = [0; 2];
    for axis in 0..2 {
        let full = (image[axis + 1] - 1)
            .checked_mul(stride[axis])
            .zip((kernel[axis] - 1).checked_mul(dilation[axis]))
            .and_then(|(moves, span)| moves.checked_add(span))
            .and_then(|size| size.checked_add(output_padding[axis] + 1))
            .ok_or_else(too_large)?;
        size[axis] = padding[axis]
            .checked_mul(2)
            .and_then(|cut| full.checked_sub(cut))
            .filter(|&size| size > 0)
            .ok_or_else(|| {
                TensorError(format!(
                    "Given input size per channel: {:?}, the output size of conv_transpose2d is \
                     too small",
                    &image[1..]
                ))
            })?;
    }
    let (images, positions) = (batch.unwrap_or(1), image[1] * image[2]);
    // Checks that none of the products below overflows, even if there are no elements.
    layout(&[images, outputs, kernel_height, kernel_width, positions])?;
    layout(&[images, outputs, size[0], size[1]])?;
    let patch = channels * kernel_height * kernel_width;
    let reshape = |tensor: &Tensor, sizes: &[usize]| {
        tensor.reshape(&sizes.iter().map(|&size| size as isize).collect::<Vec<_>>())
    };
    let patches = if groups == 1 {
        let weight = reshape(weight, &[filters, patch])?.transpose(0, 1)?;
        weight.matmul(&reshape(input, &[images, filters, positions])?)?
    } else {
        let part = filters / groups;
        let weight = reshape(weight, &[groups, part, patch])?.transpose(1, 2)?;
        let result = weight.matmul(&reshape(input, &[images, groups, part, positions])?)?;
        reshape(&result, &[images, groups * patch, positions])?
    };
    let windows = Windows {
        batch: images,
        image: [outputs, size[0], size[1]],
        kernel,
        stride,
        dilation,
        padding,
        output: [image[1], image[2]],
    };
    let mut shape = vec![outputs, size[0], size[1]];
    shape.splice(0..0, batch);
    let result = Tensor {
        storage: patches.dense()?.add_windows(&windows)?.into(),
        offset: 0,
        node: None,
        strides: layout(&shape)?.1,
        shape,
    }
    .recorded(&[&patches], |_| Ok(Rule::Patches(windows)))?;
    match bias {
        Some(bias) => result.plus(&reshape(bias, &[outputs, 1, 1])?),
        None => Ok(result),
    }
}

/// How `interpolate2d` finds the value of a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    /// One pixel of the image, chosen like in PyTorch's `nearest`.
    Nearest,
    /// The pixel of the image whose middle is the closest.
    NearestExact,
    /// A mix of up to four pixels.
    Linear {
        /// Whether the middles of the corner pixels stay in the corners.
        align_corners: bool,
    },
}

/// Images of another size. `scale` is how many times as large they are; None finds this from the
/// sizes. The input has the shape (..., height, width).
pub fn interpolate2d(
    input: &Tensor,
    output: [usize; 2],
    scale: [Option<f64>; 2],
    mode: Interpolation,
) -> Result<Tensor, TensorError> {
    input.require_float("interpolate2d")?;
    let [ref outer @ .., height, width] = input.shape[..] else {
        return Err(TensorError("interpolate2d needs images".into()));
    };
    let image = [height, width];
    if image.contains(&0) || output.contains(&0) {
        return Err(TensorError(format!(
            "Input and output sizes should be greater than 0, but got input {image:?} and output \
             {output:?}"
        )));
    }
    let shape = [outer, &output].concat();
    let (len, strides) = layout(&shape)?;
    // Fails for sizes that no memory can hold, before anything is written.
    reserve::<f64>(len.max(output[0]).max(output[1]))?;
    // PyTorch computes small images of the shape (batch, channels, height, width) in another way.
    let small = input.ndim() == 4 && output[0].saturating_add(output[1]) <= 128;
    let mixes = |axis: usize| -> Result<Vec<Mix>, TensorError> {
        let (old, new) = (image[axis], output[axis]);
        let linear = matches!(mode, Interpolation::Linear { .. });
        // Like PyTorch, these ignore the scale of an axis that keeps its size, or doubles it.
        let ignored = match mode {
            Interpolation::Linear { .. } => old == new,
            Interpolation::Nearest => small && (new == old || Some(new) == old.checked_mul(2)),
            Interpolation::NearestExact => false,
        };
        let scale = scale[axis].filter(|_| !ignored);
        let step = scale.map_or(old as f64 / new as f64, |scale| 1.0 / scale);
        // PyTorch rounds the places for `Nearest` to float32, and mostly the step as well.
        let nearest = |index: f64| {
            let step = if small || input.dtype().wide() == DType::Float32 {
                f64::from(step as f32)
            } else {
                step
            };
            f64::from((index * step) as f32)
        };
        let last = old - 1;
        let mix = |index: usize| {
            let index = index as f64;
            let place = match mode {
                Interpolation::Nearest => nearest(index),
                Interpolation::NearestExact => nearest(index + 0.5),
                Interpolation::Linear {
                    align_corners: true,
                } if new > 1 => index * last as f64 / (new - 1) as f64,
                Interpolation::Linear {
                    align_corners: true,
                } => 0.0,
                Interpolation::Linear {
                    align_corners: false,
                } => ((index + 0.5) * step - 0.5).max(0.0),
            };
            let low = (place.floor() as usize).min(last);
            Mix {
                low,
                high: (low + 1).min(last),
                share: if linear { place - low as f64 } else { 0.0 },
            }
        };
        let mut mixes = reserve(new)?;
        mixes.extend((0..new).map(mix));
        Ok(mixes)
    };
    let (rows, columns) = (mixes(0)?, mixes(1)?);
    let mixed = [&rows, &columns].map(|mixes: &Vec<Mix>| mixes.iter().any(|mix| mix.share != 0.0));
    let resizing = Resizing {
        image,
        rows,
        columns,
        mixed,
    };
    Tensor {
        storage: input.dense()?.resize(&resizing)?.into(),
        offset: 0,
        node: None,
        shape,
        strides,
    }
    .recorded(&[input], |_| Ok(Rule::Resize(resizing.into(), false)))
}

/// How many positions a window of the size `kernel` has on an image of the given size.
fn positions(
    image: [usize; 2],
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> Result<[usize; 2], TensorError> {
    let mut output = [0; 2];
    for axis in 0..2 {
        output[axis] = padding[axis]
            .checked_mul(2)
            .and_then(|both| both.checked_add(image[axis]))
            .ok_or_else(|| TensorError("the padding is too large".into()))?
            .checked_sub(kernel[axis])
            .ok_or_else(|| {
                TensorError(format!(
                    "Kernel size can't be greater than actual input size: the kernel is \
                     {kernel:?}, the image {image:?} with padding {padding:?}"
                ))
            })?
            / stride[axis]
            + 1;
    }
    Ok(output)
}

/// The largest number under a window of the size `kernel` at each of its positions, for images of
/// shape (batch, channels, height, width) or (channels, height, width). Every channel is on its
/// own. `padding` is the empty space around the image, at most half of the window.
pub fn max_pool2d(
    input: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> Result<Tensor, TensorError> {
    let error = |message: String| Err(TensorError(message));
    if input.dtype() == DType::Bool {
        return error("\"max_pool2d\" not implemented for 'Bool'".into());
    }
    if stride.contains(&0) {
        return error("stride should not be zero".into());
    }
    if kernel.contains(&0) {
        return error(format!(
            "kernel size should be greater than zero, but got {kernel:?}"
        ));
    }
    if (0..2).any(|axis| padding[axis] > kernel[axis] / 2) {
        return error(format!(
            "pad should be at most half of effective kernel size, but got pad={padding:?} and \
             kernel_size={kernel:?}"
        ));
    }
    let (outer, height, width) = match input.shape[..] {
        [ref outer @ .., height, width] if matches!(outer.len(), 1 | 2) => (outer, height, width),
        _ => {
            return error("non-empty 3D or 4D (batch mode) tensor expected for input".into());
        }
    };
    // Only the batch may be empty.
    if input.shape[input.ndim() - 3..].contains(&0) {
        return error(format!(
            "Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for input, but \
             got:{:?}",
            input.shape
        ));
    }
    let output = positions([height, width], kernel, stride, padding)?;
    let shape = [outer, &output].concat();
    let (_, strides) = layout(&shape)?;
    let (storage, offsets) = input.dense()?.largest_in_windows(&Windows {
        batch: outer.iter().product(),
        image: [1, height, width],
        kernel,
        stride,
        dilation: [1; 2],
        padding,
        output,
    })?;
    Tensor {
        storage: storage.into(),
        offset: 0,
        node: None,
        shape,
        strides,
    }
    .recorded(&[input], |_| Ok(Rule::elements(offsets)))
}

/// The average of the numbers under a window of the size `kernel` at each of its positions, for
/// images of shape (batch, channels, height, width) or (channels, height, width). Every channel
/// is on its own. `padding` is the empty space around the image, at most half of the window. Its
/// zeros count for the average, unless `count_include_pad` is false.
pub fn avg_pool2d(
    input: &Tensor,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    count_include_pad: bool,
) -> Result<Tensor, TensorError> {
    let error = |message: String| Err(TensorError(message));
    if stride.contains(&0) {
        return error("stride should not be zero".into());
    }
    if kernel.contains(&0) {
        return error(format!(
            "kernel size should be greater than zero, but got {kernel:?}"
        ));
    }
    if (0..2).any(|axis| padding[axis] > kernel[axis] / 2) {
        return error(format!(
            "pad should be at most half of effective kernel size, but got pad={padding:?} and \
             kernel_size={kernel:?}"
        ));
    }
    let image = image_size("avg_pool2d", input)?;
    let output = positions(image, kernel, stride, padding)?;
    let regions = |axis: usize| {
        (0..output[axis]).map(move |position| {
            let start = position * stride[axis];
            let from = start.saturating_sub(padding[axis]);
            let to = (start + kernel[axis] - padding[axis]).min(image[axis]);
            let size = if count_include_pad {
                kernel[axis]
            } else {
                to - from
            };
            Region { from, to, size }
        })
    };
    average(input, image, regions(0).collect(), regions(1).collect())
}

/// Averages that cut each image into `output` rows and columns of almost equal size. None keeps
/// the size of the image.
pub fn adaptive_avg_pool2d(
    input: &Tensor,
    output: [Option<usize>; 2],
) -> Result<Tensor, TensorError> {
    if input.dtype().is_complex() {
        let parts = [input.real()?, input.imag()?].map(|part| adaptive_avg_pool2d(&part, output));
        let [re, im] = parts;
        return Tensor::complex(&re?, &im?);
    }
    let image = image_size("adaptive_avg_pool2d", input)?;
    let counts = [0, 1].map(|axis| output[axis].unwrap_or(image[axis]));
    // Fails for sizes that no memory can hold, before anything is written.
    let outer = &input.shape[..input.ndim() - 2];
    reserve::<f64>(layout(&[outer, &counts].concat())?.0)?;
    let regions = |axis: usize| {
        let (size, count) = (image[axis], counts[axis]);
        // Checks that the products below do not overflow.
        layout(&[size, count])?;
        let mut regions = reserve(count)?;
        regions.extend((0..count).map(|index| {
            let (from, to) = (index * size / count, ((index + 1) * size).div_ceil(count));
            Region {
                from,
                to,
                size: to - from,
            }
        }));
        Ok(regions)
    };
    average(input, image, regions(0)?, regions(1)?)
}

/// The height and the width of the images in `input`.
fn image_size(name: &str, input: &Tensor) -> Result<[usize; 2], TensorError> {
    input.require_float(name)?;
    match input.shape[..] {
        // Only the batch may be empty.
        [_, channels, height, width] | [channels, height, width]
            if channels > 0 && height > 0 && width > 0 =>
        {
            Ok([height, width])
        }
        _ => Err(TensorError(format!(
            "{name}: Expected 3D or 4D (batch mode) tensor with optional 0 dim batch size for \
             input, but got:{:?}",
            input.shape
        ))),
    }
}

fn average(
    input: &Tensor,
    image: [usize; 2],
    rows: Vec<Region>,
    columns: Vec<Region>,
) -> Result<Tensor, TensorError> {
    let outer = &input.shape[..input.ndim() - 2];
    let shape = [outer, &[rows.len(), columns.len()]].concat();
    let (_, strides) = layout(&shape)?;
    let regions = Regions {
        image,
        rows,
        columns,
    };
    Tensor {
        storage: input.dense()?.average_regions(&regions)?.into(),
        offset: 0,
        node: None,
        shape,
        strides,
    }
    .recorded(&[input], |_| Ok(Rule::Averages(regions.into(), false)))
}

/// The elements under the filter at each of its positions: a tensor of shape (batch, elements of
/// a filter, positions).
pub(crate) fn patches(input: &Tensor, windows: Windows) -> Result<Tensor, TensorError> {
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
        channels * kernel[0] * kernel[1],
        output[0] * output[1],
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
    pub options: ConvOptions,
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
        let options = ConvOptions {
            stride,
            padding: Padding::Zeros(padding),
            ..ConvOptions::default()
        };
        Self::with_options(in_channels, out_channels, kernel_size, options, bias, dtype)
    }

    pub fn with_options(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        options: ConvOptions,
        bias: bool,
        dtype: DType,
    ) -> Result<Self, TensorError> {
        let groups = options.groups;
        if groups == 0 {
            return Err(TensorError("groups must be a positive integer".into()));
        }
        for (name, channels) in [("in", in_channels), ("out", out_channels)] {
            if channels % groups != 0 {
                return Err(TensorError(format!(
                    "{name}_channels must be divisible by groups"
                )));
            }
        }
        if options.padding == Padding::Same && options.stride != [1; 2] {
            return Err(TensorError(
                "padding='same' is not supported for strided convolutions".into(),
            ));
        }
        let [height, width] = kernel_size;
        let shape = vec![out_channels, in_channels / groups, height, width];
        let (weight, bias) = random_parameters(shape, bias, dtype)?;
        Ok(Self {
            weight,
            bias,
            options,
        })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor, TensorError> {
        conv2d_with(input, &self.weight, self.bias.as_ref(), self.options)
    }

    /// The tensors to pass to an optimizer.
    pub fn parameters(&self) -> Vec<&Tensor> {
        [&self.weight].into_iter().chain(&self.bias).collect()
    }
}
