"""The rest of `rustorch.nn.functional`: 3-D images, pooling with positions, sampling, more normalizations and losses."""

import functools
import itertools
import math

import rustorch._native as rt
from rustorch._blocks import cosine_similarity as usual_cosine
from rustorch._blocks import group_norm, interpolate, native_avg_pool2d
from rustorch._blocks import max_pool1d as usual_max_pool1d
from rustorch._blocks import max_pool2d as usual_max_pool2d
from rustorch._blocks import prelu as usual_prelu
from rustorch._layers import embedding as plain_embedding
from rustorch._layers import hardtanh as usual_hardtanh
from rustorch._layers import pad as constant_pad
from rustorch._layers import reduced, several
from rustorch._operations import derived, tracked, update
from rustorch._tensors import Tensor, full, in_memory_order, in_single, inexact, real_only, tensor

nn = rt.nn
F = nn.functional


def batched(input, dims, name):
    """The input with a batch dimension, and whether it had none."""
    if input.ndim not in (dims + 1, dims + 2):
        raise RuntimeError(f"Expected {dims + 1}D or {dims + 2}D (batch mode) tensor for {name}, but got: {list(input.shape)}")
    return (input, False) if input.ndim == dims + 2 else (input.unsqueeze(0), True)


# Convolutions of images with a depth


def same_padding(padding, kernel, dilation, stride):
    """What "same" and "valid" mean: how much to add before and after each dimension."""
    if padding == "valid":
        return ((0, 0),) * len(kernel)
    if padding != "same":
        raise RuntimeError(f"padding must be 'same', 'valid' or numbers, but got {padding!r}")
    if any(step != 1 for step in stride):
        raise RuntimeError("padding='same' is not supported for strided convolutions")
    around = [apart * (size - 1) for apart, size in zip(dilation, kernel)]
    return tuple((total // 2, total - total // 2) for total in around)


@in_single
def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """A convolution of images, whose channels also contain the depth of the filters."""
    input, single = batched(input, 3, "conv3d")
    if weight.ndim != 5:
        raise RuntimeError(f"Expected 5D weight for conv3d, but got {weight.ndim}D")
    kernel = tuple(weight.shape[2:])
    stride, dilation = several("stride", stride, 3), several("dilation", dilation, 3)
    if min(stride) <= 0 or min(dilation) <= 0 or groups <= 0:
        raise RuntimeError("non-positive stride, dilation or groups is not supported")
    if input.shape[1] != weight.shape[1] * groups:
        raise RuntimeError(
            f"Given groups={groups}, weight of size {list(weight.shape)}, expected input{list(input.shape)} to have {weight.shape[1] * groups} channels"
        )
    if isinstance(padding, str):
        around = same_padding(padding, kernel, dilation, stride)
        input = constant_pad(input, [size for pair in reversed(around) for size in pair])
        padding = (0, 0, 0)
    padding = several("padding", padding, 3)
    if min(padding) < 0:
        raise RuntimeError("negative padding is not supported")
    input = constant_pad(input, (0, 0, 0, 0, padding[0], padding[0])) if padding[0] else input
    batch, channels, depth, height, width = input.shape
    count = (depth - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
    if count <= 0:
        raise RuntimeError("Calculated padded input size per channel is smaller than the kernel size")
    if kernel[0] > 1 or stride[0] > 1:
        places = rt.arange(count).unsqueeze(1) * stride[0] + rt.arange(kernel[0]) * dilation[0]
        input = input[:, :, places]
    layers = input.reshape(batch, channels, count, kernel[0], height, width).permute(0, 2, 1, 3, 4, 5)
    layers = layers.reshape(batch * count, channels * kernel[0], height, width)
    result = F.conv2d(layers, weight.flatten(1, 2), bias, stride[1:], padding[1:], dilation[1:], groups)
    result = result.reshape(batch, count, *result.shape[1:]).transpose(1, 2)
    return result.squeeze(0) if single else result


@in_single
def conv_transpose3d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    input, single = batched(input, 3, "conv_transpose3d")
    stride, padding, extra, dilation = (
        several(name, value, 3) for name, value in (("stride", stride), ("padding", padding), ("output_padding", output_padding), ("dilation", dilation))
    )
    if input.shape[1] != weight.shape[0]:
        raise RuntimeError(f"Given transposed=1, weight of size {list(weight.shape)}, expected input{list(input.shape)} to have {weight.shape[0]} channels")
    if any(more >= max(step, apart) for more, step, apart in zip(extra, stride, dilation)):
        raise RuntimeError("output padding must be smaller than either stride or dilation")
    batch, _, depth, _, _ = input.shape
    thick = weight.shape[2]
    layers = F.conv_transpose2d(
        input.transpose(1, 2).flatten(0, 1), weight.flatten(1, 2), None, stride[1:], padding[1:], extra[1:], groups, dilation[1:]
    )
    channels, (height, width) = weight.shape[1] * groups, layers.shape[-2:]
    layers = layers.reshape(batch, depth, channels, thick, height, width).permute(0, 2, 1, 3, 4, 5).flatten(2, 3)
    # Each layer of the input adds `thick` layers to the result.
    whole = (depth - 1) * stride[0] + dilation[0] * (thick - 1) + 1
    places = rt.arange(depth).unsqueeze(1) * stride[0] + rt.arange(thick) * dilation[0]
    result = input.new_zeros(batch, channels, whole + extra[0], height, width).index_add(2, places.reshape(-1), layers)
    result = result[:, :, padding[0] : whole + extra[0] - padding[0]]
    if not result.shape[2]:
        raise RuntimeError("the output size is too small")
    result = result if bias is None else result + bias.reshape(-1, 1, 1, 1)
    return result.squeeze(0) if single else result


@in_single
def conv_tbc(input, weight, bias, pad=0):
    """A convolution of a sequence with the order time, batch, channels."""
    return F.conv1d(input.permute(1, 2, 0), weight.permute(2, 1, 0), bias, padding=pad).permute(2, 0, 1)


def convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    dims = weight.ndim - 2
    if transposed:
        return getattr(F, f"conv_transpose{dims}d")(input, weight, bias, stride, padding, output_padding, groups, dilation)
    return getattr(F, f"conv{dims}d")(input, weight, bias, stride, padding, dilation, groups)


# Pooling


def window_counts(sizes, kernel, stride, padding, dilation, ceil_mode):
    """How many windows fit into each dimension."""
    counts = []
    for size, width, step, around, apart in zip(sizes, kernel, stride, padding, dilation):
        if width <= 0 or step <= 0 or apart <= 0:
            raise RuntimeError("kernel size, stride and dilation should be greater than zero")
        if around < 0 or 2 * around > width:
            raise RuntimeError(f"pad should be at most half of effective kernel size, but got pad={around} and kernel_size={width}")
        rest = size + 2 * around - apart * (width - 1) - 1
        count = (-(-rest // step) if ceil_mode else rest // step) + 1
        # The last window must start inside the image or the space before it.
        count -= ceil_mode and (count - 1) * step >= size + around
        if count <= 0:
            raise RuntimeError(f"Given input size {tuple(sizes)}, the output size is too small")
        counts.append(count)
    return counts


def largest_of(input, windows, return_indices):
    """The largest number of each window, and where it is in the image."""
    if input.dtype == "bool":
        raise RuntimeError('"max_pool" not implemented for \'Bool\'')
    dims = len(windows)
    places = input.detach()._largest_positions(windows)
    values = input.flatten(-dims).gather(-1, places.flatten(-dims)).reshape(tuple(places.shape))
    return (values, places) if return_indices else values


def max_pool(dims):
    usual = {1: usual_max_pool1d, 2: usual_max_pool2d}.get(dims)

    def pool(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
        stride = None if isinstance(stride, (tuple, list)) and not stride else stride
        if usual and not return_indices and several("dilation", dilation, dims) == (1,) * dims and input.is_floating_point():
            return usual(input, kernel_size, stride, padding, ceil_mode)
        batched(input, dims, f"max_pool{dims}d")
        kernel = several("kernel_size", kernel_size, dims)
        stride = kernel if stride is None else several("stride", stride, dims)
        padding, dilation, sizes = several("padding", padding, dims), several("dilation", dilation, dims), input.shape[-dims:]
        windows = []
        for count, size, width, step, around, apart in zip(
            window_counts(sizes, kernel, stride, padding, dilation, ceil_mode), sizes, kernel, stride, padding, dilation
        ):
            cells = []
            for index in range(count):
                first = index * step - around
                skipped = max(0, -(first // apart)) if first < 0 else 0
                first += skipped * apart
                cells.append((first, apart, min(width - skipped, (size - 1 - first) // apart + 1)))
            windows.append(cells)
        return largest_of(input, windows, return_indices)

    pool.__name__ = f"max_pool{dims}d"
    return pool


max_pool1d, max_pool2d, max_pool3d = map(max_pool, (1, 2, 3))


def adaptive_windows(sizes, output_size):
    """Windows that together cover the image, and overlap if its size cannot be divided."""
    wanted = [size if count is None else count for size, count in zip(sizes, output_size)]
    return [[(place * size // count, -(-(place + 1) * size // count)) for place in range(count)] for size, count in zip(sizes, wanted)]


def adaptive_max_pool(dims):
    def pool(input, output_size, return_indices=False):
        batched(input, dims, f"adaptive_max_pool{dims}d")
        if 0 in input.shape[-dims:]:
            raise RuntimeError(f"adaptive_max_pool{dims}d(): Expected input to have non-zero size for non-batch dimensions")
        windows = adaptive_windows(input.shape[-dims:], several("output_size", output_size, dims))
        return largest_of(input, [[(start, 1, end - start) for start, end in cells] for cells in windows], return_indices)

    pool.__name__ = f"adaptive_max_pool{dims}d"
    return pool


adaptive_max_pool1d, adaptive_max_pool2d, adaptive_max_pool3d = map(adaptive_max_pool, (1, 2, 3))


def adaptive_avg_pool3d(input, output_size):
    """The averages over the height and the width, and then over the depth."""
    depth, *image = (size if wanted is None else wanted for size, wanted in zip(input.shape[-3:], several("output_size", output_size, 3)))
    input, single = batched(input, 3, "adaptive_avg_pool3d")
    if not input.shape[0]:
        return input.sum((2, 3, 4), True).expand(*input.shape[:2], depth, *image)
    layers = F.adaptive_avg_pool2d(input.flatten(0, 1), tuple(image))
    result = F.adaptive_avg_pool2d(layers.flatten(2), (depth, image[0] * image[1])).reshape(*input.shape[:2], depth, *image)
    return result.squeeze(0) if single else result


def avg_pool(dims):
    def pool(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None):
        batched(input, dims, f"avg_pool{dims}d")
        stride = None if isinstance(stride, (tuple, list)) and not stride else stride
        kernel = several("kernel_size", kernel_size, dims)
        stride = kernel if stride is None else several("stride", stride, dims)
        padding, sizes = several("padding", padding, dims), tuple(input.shape[-dims:])
        if dims == 2 and not ceil_mode and divisor_override is None and input.is_floating_point():
            return native_avg_pool2d(input, kernel, stride, padding, count_include_pad=count_include_pad)
        if divisor_override == 0:
            raise RuntimeError("divisor must be not zero")
        counts = window_counts(sizes, kernel, stride, padding, (1,) * dims, ceil_mode)
        # Zeros, so that all windows are whole. How many numbers of each one count is a product over the dimensions.
        border, shares = [], 1
        for axis, (size, width, step, around, count) in enumerate(zip(sizes, kernel, stride, padding, counts)):
            border = [around, max(0, (count - 1) * step + width - size - around), *border]
            starts = [index * step - around for index in range(count)]
            ends = [min(start + width, size + around) for start in starts]
            counted = [end - start if count_include_pad else min(end, size) - max(start, 0) for start, end in zip(starts, ends)]
            shares = shares * tensor(counted, dtype="float64").reshape(-1, *(1,) * (dims - axis - 1))
        whole = not inexact(input)
        x = constant_pad(input.double() if whole else input, border)
        outer = tuple(x.shape[:-dims])
        for axis in range(dims):
            # One dimension after the other: images whose rows are everything after it.
            rest = math.prod(x.shape[len(outer) + axis + 1 :])
            lines = x.reshape(math.prod(x.shape[: len(outer) + axis]), 1, x.shape[len(outer) + axis], rest)
            shape = (*x.shape[: len(outer) + axis], counts[axis], *x.shape[len(outer) + axis + 1 :])
            x = (native_avg_pool2d(lines, (kernel[axis], 1), (stride[axis], 1)) * kernel[axis]).reshape(shape)
        result = x / (shares.to(x.dtype) if divisor_override is None else divisor_override)
        return result if not whole else (result.round() if divisor_override == 1 else result.trunc()).to(input.dtype)

    pool.__name__ = f"avg_pool{dims}d"
    return in_single(pool)


avg_pool2d, avg_pool3d = avg_pool(2), avg_pool(3)


@in_single
def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    return avg_pool(1)(input, kernel_size, stride, padding, ceil_mode, count_include_pad)


def lp_pool(dims):
    pool_average = {1: avg_pool1d, 2: avg_pool2d, 3: avg_pool3d}[dims]

    def pool(input, norm_type, kernel_size, stride=None, ceil_mode=False):
        count = math.prod(several("kernel_size", kernel_size, dims))
        return (pool_average(input**norm_type, kernel_size, stride, 0, ceil_mode) * count) ** (1.0 / norm_type)

    pool.__name__ = f"lp_pool{dims}d"
    return in_single(pool)


lp_pool1d, lp_pool2d, lp_pool3d = map(lp_pool, (1, 2, 3))


def fractional_max_pool(dims):
    def pool(input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None):
        if output_size is None and output_ratio is None:
            raise ValueError(f"fractional_max_pool{dims}d requires specifying either an output_size or an output_ratio")
        input, single = batched(input, dims, f"fractional_max_pool{dims}d")
        kernel, sizes = several("kernel_size", kernel_size, dims), input.shape[2:]
        if output_size is None:
            output_size = [int(size * ratio) for size, ratio in zip(sizes, several("output_ratio", output_ratio, dims))]
        wanted = several("output_size", output_size, dims)
        if any(count + width - 1 > size or count <= 0 for count, width, size in zip(wanted, kernel, sizes)):
            raise RuntimeError(f"fractional_max_pool{dims}d(): the pool size {kernel} and output size {wanted} are too large for the input {tuple(sizes)}")
        planes = math.prod(input.shape[:2])
        samples = rt.rand(planes, dims, dtype=input.dtype) if _random_samples is None else _random_samples.reshape(-1, dims)[:planes]
        if samples.dtype != input.dtype:
            raise RuntimeError("Expect _random_samples to have the same dtype as input")
        samples, results = samples.tolist(), []
        for plane, sample in zip(input.flatten(0, 1).unbind(0), samples):
            # For images, PyTorch takes the number for the width first.
            sample = sample[::-1] if dims == 2 else sample
            windows = []
            for size, width, count, share in zip(sizes, kernel, wanted, sample):
                step = (size - width) / (count - 1) if count > 1 else 0
                starts = [int((index + share) * step) - int(share * step) for index in range(count - 1)] + [size - width]
                windows.append([(start, 1, width) for start in starts])
            results.append(largest_of(plane, windows, True))
        shape = (*input.shape[1 if single else 0 : 2], *wanted)
        if not results:
            values = input.reshape(shape[0], math.prod(shape[1:])).reshape(shape) if not math.prod(shape) else None
            return (values, rt.zeros(shape, dtype="int64")) if return_indices else values
        values, places = (rt.stack(parts).reshape(shape) for parts in zip(*results))
        return (values, places) if return_indices else values

    pool.__name__ = f"fractional_max_pool{dims}d"
    return pool


fractional_max_pool2d, fractional_max_pool3d = map(fractional_max_pool, (2, 3))


def max_unpool(dims):
    def unpool(input, indices, kernel_size, stride=None, padding=0, output_size=None):
        kernel = several("kernel_size", kernel_size, dims)
        stride = kernel if stride is None else several("_stride", stride, dims)
        padding = several("padding", padding, dims)
        usual = [(size - 1) * step - 2 * around + width for size, step, around, width in zip(input.shape[-dims:], stride, padding, kernel)]
        sizes = usual if output_size is None else list(output_size)[-dims:]
        if any(not size - step < wanted < size + step for size, step, wanted in zip(usual, stride, sizes)):
            raise ValueError(f"invalid output_size {sizes}: it must be less than one stride away from {usual}")
        if indices.shape != input.shape:
            raise RuntimeError(f"Expected shape of indices to be same as that of the input tensor ({list(input.shape)}), but got {list(indices.shape)}")
        outer = tuple(input.shape[:-dims])
        flat = input.new_zeros(*outer, math.prod(sizes))
        return flat.scatter(-1, indices.flatten(-dims), input.flatten(-dims)).reshape(*outer, *sizes)

    unpool.__name__ = f"max_unpool{dims}d"
    return unpool


max_unpool1d, max_unpool2d, max_unpool3d = map(max_unpool, (1, 2, 3))


def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """Adds up the columns of `unfold` to images."""
    if input.ndim not in (2, 3):
        raise RuntimeError(f"Expected 2D or 3D (batch mode) tensor for input with possibly 0 batch size, but got: {list(input.shape)}")
    if input.ndim == 2:
        return fold(input.unsqueeze(0), output_size, kernel_size, dilation, padding, stride).squeeze(0)
    options = {"output_size": output_size, "kernel_size": kernel_size, "dilation": dilation, "padding": padding, "stride": stride}
    sizes, kernel, apart, around, step = (several(name, value, 2) for name, value in options.items())
    counts = [(size + 2 * add - gap * (width - 1) - 1) // move + 1 for size, add, gap, width, move in zip(sizes, around, apart, kernel, step)]
    batch, columns, blocks = input.shape
    if columns % math.prod(kernel) or min(counts) <= 0 or blocks != math.prod(counts):
        raise RuntimeError(
            f"Given output_size={sizes}, kernel_size={kernel}, dilation={apart}, padding={around}, stride={step}, expected an input of the shape "
            f"(batch, channels * {math.prod(kernel)}, {math.prod(counts)}), but got {list(input.shape)}"
        )
    whole = [size + 2 * add for size, add in zip(sizes, around)]
    rows, places = ((rt.arange(width).unsqueeze(1) * gap + rt.arange(count) * move) for width, gap, count, move in zip(kernel, apart, counts, step))
    places = rows.reshape(kernel[0], 1, counts[0], 1) * whole[1] + places.reshape(1, kernel[1], 1, counts[1])
    result = input.new_zeros(batch, columns // math.prod(kernel), whole[0] * whole[1])
    result = result.index_add(2, places.reshape(-1), input.reshape(batch, columns // math.prod(kernel), -1)).reshape(*result.shape[:2], *whole)
    return result[:, :, around[0] : whole[0] - around[0], around[1] : whole[1] - around[1]]


# Sampling of images


def cubic(distance, a):
    """How much a pixel at this distance counts."""
    x = distance.abs()
    near, far = ((a + 2) * x - (a + 3)) * x * x + 1, ((x - 5) * x + 8) * x * a - 4 * a
    return rt.where(x < 1, near, rt.where(x < 2, far, x * 0))


def resize_matrix(size, wanted, factor, kind, align_corners, antialias, dtype):
    """How much each of the old pixels of a line counts for each new one."""
    if align_corners:
        step = (size - 1) / (wanted - 1) if wanted > 1 else 0.0
    else:
        step = 1 / factor if factor else size / wanted
    places = rt.arange(wanted, dtype="float64")
    # As in PyTorch, `antialias` ignores `align_corners` here.
    centers = places * step if align_corners and not antialias else (places + 0.5) * step - 0.5
    if antialias:
        # A wider window for smaller images, over the pixels that exist.
        wide = max(step, 1.0)
        distances = (rt.arange(size, dtype="float64") - centers.unsqueeze(1)) / wide
        weights = cubic(distances, -0.5) if kind == "bicubic" else (1 - distances.abs()).clamp(min=0)
        return (weights / weights.sum(1, True)).to(dtype)
    first = centers.floor()
    near = first.unsqueeze(1) + (rt.arange(-1, 3) if kind == "bicubic" else rt.arange(2))
    distances = centers.unsqueeze(1) - near
    weights = cubic(distances, -0.75) if kind == "bicubic" else 1 - distances.abs()
    # Outside of the image, the pixels of the border repeat.
    return rt.zeros(wanted, size, dtype="float64").scatter_add(1, near.long().clamp(0, size - 1), weights).to(dtype)


def resize_bytes(image, weights):
    """One direction of a uint8 image: PyTorch computes with weights that fit in int16, and rounds after each direction."""
    bits, highest = 0, float(weights.max())
    while bits < 22 and int(0.5 + highest * 2 ** (bits + 1)) < 2**15:
        bits += 1
    whole = (weights * 2**bits + weights.sign() * 0.5).trunc() / 2**bits
    return (image @ whole.t() + 0.5).floor().clamp(0, 255)


@in_single
def resize(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None, antialias=False):
    small = input.dtype == "uint8"
    if small and mode not in ("bilinear", "bicubic"):
        if mode not in ("nearest", "nearest-exact"):
            raise NotImplementedError(f"interpolate with mode='{mode}' is not implemented for uint8")
        return resize(input.float(), size, scale_factor, mode, align_corners, recompute_scale_factor, antialias).byte()
    if mode == "area" and input.ndim == 5 and (size is None) != (scale_factor is None):
        factors = several("scale_factor", scale_factor, 3) if size is None else ()
        return adaptive_avg_pool3d(input, tuple(math.floor(old * more) for old, more in zip(input.shape[2:], factors)) if size is None else size)
    if mode != "bicubic" and not antialias and not small:
        return interpolate(input, size, scale_factor, mode, align_corners, recompute_scale_factor)
    if antialias and not (mode in ("bilinear", "bicubic") and input.ndim == 4):
        raise ValueError("Anti-alias option is restricted to bilinear and bicubic modes and requires a 4-D tensor as input")
    if input.ndim != 4:
        raise NotImplementedError(f"Got {input.ndim}D input, but {mode} mode needs 4D input")
    if (size is None) == (scale_factor is None):
        raise ValueError("only one of size or scale_factor should be defined")
    factors = (None, None) if scale_factor is None else several("scale_factor", scale_factor, 2)
    sizes = several("size", size, 2) if size is not None else [math.floor(old * factor) for old, factor in zip(input.shape[2:], factors)]
    if min(sizes) <= 0 or not input.shape[2] or not input.shape[3]:
        raise RuntimeError(f"Input and output sizes should be greater than 0, but got input {list(input.shape[2:])} output {list(sizes)}")
    factors = (None, None) if recompute_scale_factor else factors
    rows, columns = (
        resize_matrix(old, new, factor, mode, bool(align_corners), antialias, "float64" if small else input.dtype) for old, new, factor in zip(input.shape[2:], sizes, factors)
    )
    if small:
        image = input.double()
        image = image if sizes[1] == input.shape[3] else resize_bytes(image, columns)
        image = image if sizes[0] == input.shape[2] else resize_bytes(image.transpose(2, 3), rows).transpose(2, 3)
        return image.byte()
    return rows @ (input @ columns.t())


def affine_grid(theta, size, align_corners=None):
    """Where `grid_sample` has to look for an image that is moved, turned or stretched."""
    if not theta.is_floating_point():
        raise ValueError(f"Expected theta to have floating point type, but got {theta.dtype}")
    dims = len(size) - 2
    if dims not in (2, 3) or theta.ndim != 3 or tuple(theta.shape[1:]) != (dims, dims + 1):
        raise ValueError(f"Expected a batch of {dims}x{dims + 1} affine matrices of shape Nx{dims}x{dims + 1} for size {tuple(size)}. Got {theta.shape}.")
    if min(size) <= 0:
        raise ValueError(f"Expected non-zero, positive output size. Got {tuple(size)}")
    lines = []
    for count in size[2:]:
        line = rt.linspace(-1, 1, count, dtype=theta.dtype) if count > 1 else rt.zeros(1, dtype=theta.dtype)
        lines.append(line if align_corners or count == 1 else line * (count - 1) / count)
    grids = rt.meshgrid(*lines, indexing="ij")
    points = rt.stack([*reversed(grids), rt.ones_like(grids[0])], -1).reshape(1, -1, dims + 1)
    return (points @ theta.transpose(1, 2)).reshape(size[0], *size[2:], dims)


def reflected(places, low, high):
    """Places outside of the borders, mirrored until they are inside."""
    width = high - low
    if width <= 0:
        return places * 0
    distance = (places - low).abs()
    rest = distance.fmod(width)
    return rt.where((distance.detach() / width).floor() % 2 == 0, rest + low, high - rest)


@in_single
def grid_sample(input, grid, mode="bilinear", padding_mode="zeros", align_corners=None):
    """The colors of the image at the places in `grid`, where -1 and 1 are its borders."""
    real_only("grid_sample", input, grid)
    if mode not in ("bilinear", "nearest", "bicubic"):
        raise ValueError(f"nn.functional.grid_sample(): expected mode to be 'bilinear', 'nearest' or 'bicubic', but got: '{mode}'")
    if padding_mode not in ("zeros", "border", "reflection"):
        raise ValueError(f"nn.functional.grid_sample(): expected padding_mode to be 'zeros', 'border', or 'reflection', but got: '{padding_mode}'")
    dims = input.ndim - 2
    if dims not in (2, 3) or grid.ndim != input.ndim or grid.shape[-1] != dims or grid.shape[0] != input.shape[0]:
        raise RuntimeError(f"grid_sampler(): expected 4D or 5D input and a grid with as many batches and dimensions, but got {list(input.shape)} and {list(grid.shape)}")
    if mode == "bicubic" and dims == 3:
        raise RuntimeError("grid_sampler(): bicubic interpolation only supports 4D input")
    if input.dtype != grid.dtype:
        raise RuntimeError(f"grid_sampler(): expected input and grid to have same dtype, but input has {input.dtype} and grid has {grid.dtype}")
    if 0 in input.shape[1:]:
        raise RuntimeError("grid_sampler(): Expected input to have non-empty spatial dimensions")
    sizes = tuple(input.shape[2:])

    def inside(place, size):
        """The place on the image with its borders."""
        if padding_mode == "reflection":
            place = reflected(place, 0.0, size - 1.0) if align_corners else reflected(place, -0.5, size - 0.5)
        if padding_mode == "zeros":
            return place
        # Unlike with `clamp`, places exactly on the border have the gradient 0.
        return rt.where((place > 0) & (place < size - 1), place, place.detach().clamp(0, size - 1))

    # The last dimension of the grid begins with the width.
    choices = []
    for size, place in zip(sizes, reversed(grid.unbind(-1))):
        place = (place + 1) / 2 * (size - 1) if align_corners else ((place + 1) * size - 1) / 2
        place = place if mode == "bicubic" else inside(place, size)
        if mode == "nearest":
            choices.append([(place.detach().round(), 1)])
            continue
        first = place.detach().floor()
        if mode == "bilinear":
            choices.append([(first, 1 - (place - first)), (first + 1, place - first)])
        else:
            choices.append([(inside(first + step, size), cubic(place - (first + step), -0.75)) for step in range(-1, 3)])
    flat, total = input.flatten(2), 0
    for corner in itertools.product(*choices):
        index, weight, valid = 0, 1, True
        for size, (place, share) in zip(sizes, corner):
            valid = (place >= 0) & (place <= size - 1) & valid
            # NaN and infinity have no place either.
            place = rt.where((place >= 0) & (place <= size - 1), place, 0.0).long()
            index, weight = index * size + place, weight * share
        colors = flat.gather(2, index.reshape(input.shape[0], 1, -1).expand(-1, input.shape[1], -1))
        weight = rt.where(valid, weight, 0.0) if isinstance(weight, Tensor) else valid.to(input.dtype)
        total = total + colors * weight.reshape(input.shape[0], 1, -1)
    if mode == "nearest" and grid.requires_grad:
        total = total + grid.masked_fill(rt.ones_like(grid, dtype="bool"), 0).sum()  # The gradient of the grid is zero.
    return total.reshape(*input.shape[:2], *grid.shape[1:-1])


def channel_shuffle(input, groups):
    if input.ndim < 3:
        raise RuntimeError(f"channel_shuffle expects input with > 2 dims, but got input with sizes {list(input.shape)}")
    if groups <= 0 or input.shape[1] % groups:
        raise RuntimeError(f"Number of channels must be divisible by groups. Got {input.shape[1]} channels and {groups} groups.")
    shape = tuple(input.shape)
    return input.reshape(shape[0], groups, shape[1] // groups, *shape[2:]).transpose(1, 2).reshape(shape)


# Normalization


def instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5):
    """Normalizes each channel of each image."""
    if not use_input_stats:
        if running_mean is None or running_var is None:
            raise RuntimeError("Expected running_mean and running_var to be defined when use_input_stats is false")
        return F.batch_norm(input, running_mean, running_var, weight, bias, False, momentum, eps)
    if math.prod(input.shape[2:]) == 1:
        raise ValueError(f"Expected more than 1 spatial element when training, got input size {input.shape}")
    if running_mean is not None or running_var is not None:
        values = input.detach().flatten(2)
        for running, new in ((running_mean, values.mean(2)), (running_var, values.var(2))):
            if running is not None:
                running.detach().copy_(running.detach() * (1 - momentum) + new.mean(0).to(running.dtype) * momentum)
    return group_norm(input, input.shape[1], weight, bias, eps)


@in_single
def local_response_norm(input, size, alpha=1e-4, beta=0.75, k=1.0):
    """Divides each number by the size of its neighbours in the channels."""
    real_only("local_response_norm", input)
    if input.ndim < 3:
        raise ValueError(f"Expected 3D or higher dimensionality input (got {input.ndim} dimensions)")
    if not input.numel():
        return input
    around = constant_pad(input.square().flatten(2).unsqueeze(1), (0, 0, size // 2, (size - 1) // 2))
    average = avg_pool2d(around, (size, 1), 1).reshape(tuple(input.shape))
    return input / (average * alpha + k) ** beta


def rms_norm(input, normalized_shape, weight=None, eps=None):
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    if not shape or tuple(input.shape[-len(shape) :]) != shape:
        raise RuntimeError(f"Given normalized_shape={list(shape)}, expected input with shape [*, {', '.join(map(str, shape))}], but got input of size{list(input.shape)}")
    if weight is not None and tuple(weight.shape) != shape:
        raise RuntimeError(f"Expected weight to be of same shape as normalized_shape, but got weight of shape {list(weight.shape)}")
    x = input.float() if input.dtype in ("float16", "bfloat16") else input
    eps = rt.finfo(x.dtype).eps if eps is None else eps
    result = x * (x.square().mean(tuple(range(-len(shape), 0)), True) + eps).rsqrt()
    return (result if weight is None else result * weight).to(input.dtype)


# Random functions


def alpha_dropout(input, p=0.5, training=False, inplace=False, shape=None):
    """Dropout for `selu`: keeps the mean and the variance."""
    if not 0 <= p <= 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    if not training or not p:
        return input
    if p == 1:
        return input * 0
    dropped = -1.7580993408473766
    draw = lambda shape: rt.rand(shape, dtype="float64") < 1 - p  # noqa: E731
    kept = in_memory_order(input, draw) if shape is None else draw(shape)
    scale = ((1 - p) * (1 + p * dropped * dropped)) ** -0.5
    return rt.where(kept, input, tensor(dropped, dtype=input.dtype)) * scale - scale * p * dropped


def feature_alpha_dropout(input, p=0.5, training=False, inplace=False):
    """Drops whole channels."""
    return alpha_dropout(input, p, training, shape=tuple(input.shape[:2]) + (1,) * (input.ndim - 2))


def rrelu(input, lower=1.0 / 8, upper=1.0 / 3, training=False, inplace=False):
    if training:
        # As in PyTorch, only these numbers use a random one.
        low = input.detach() <= 0
        slopes = rt.ones(tuple(input.shape), dtype="float64")
        slopes[low] = rt.rand(int(low.sum()), dtype="float64") * (upper - lower) + lower
        input = input._bent()
        return rt.where(low, input * slopes.to(input.dtype if input.is_floating_point() else "float32"), input)
    return F.leaky_relu(input, (lower + upper) / 2)


def gumbel_softmax(logits, tau=1, hard=False, eps=1e-10, dim=-1):
    """Random shares, which are close to a single choice for a small `tau`."""
    noise = -rt.empty_like(logits).exponential_().log()
    soft = ((logits + noise) / tau).softmax(dim)
    if not hard:
        return soft
    choice = rt.zeros_like(soft).scatter_(dim, soft.detach().argmax(dim, True), 1.0)
    return choice - soft.detach() + soft


# Embeddings


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    """The rows of `weight`. The row `padding_idx` gets no gradient. With `sparse`, the gradient only has the rows that were used."""
    if max_norm is not None:
        embedding_renorm_(weight, input, max_norm, norm_type)
    if sparse and tracked(weight):
        return sparse_embedding(input, weight, padding_idx, scale_grad_by_freq)
    if not scale_grad_by_freq:
        return plain_embedding(input, weight, padding_idx)
    result = plain_embedding(input, weight, padding_idx)
    counts = input.reshape(-1).bincount(minlength=weight.shape[0])[input].unsqueeze(-1).to(weight.dtype)
    return result.detach()._with_gradient_of(result / counts)


def sparse_embedding(input, weight, padding_idx, scale_grad_by_freq):
    shape, kept = tuple(weight.shape), rt._keep(input)
    result = plain_embedding(input, weight.detach(), padding_idx)

    def backward(gradient):
        if scale_grad_by_freq:
            raise RuntimeError("embedding: scale_grad_by_freq is not supported with sparse gradients")
        rows = kept().reshape(-1).to("int64")
        values = gradient.reshape(rows.shape[0], *shape[1:])
        if padding_idx is not None:
            used = rows != padding_idx % shape[0]
            rows, values = rows[used], values[used]
        return [rt.sparse_coo_tensor(rows[None], values, shape)]

    return result._with_backward([weight], backward, "EmbeddingBackward0")


def embedding_renorm_(weight, indices, max_norm, norm_type):
    """Shortens the rows that are used and too long, in place."""
    rows, values = indices.reshape(-1).unique(), weight.detach()
    values[rows] = values[rows].renorm(norm_type, 0, max_norm)
    return weight


def embedding_bag(
    input, weight, offsets=None, max_norm=None, norm_type=2, scale_grad_by_freq=False, mode="mean", sparse=False, per_sample_weights=None,
    include_last_offset=False, padding_idx=None,
):
    """The sum, the average or the largest of several rows of `weight`."""
    return bags_of(input, weight, offsets, max_norm, norm_type, scale_grad_by_freq, mode, per_sample_weights, include_last_offset, padding_idx, sparse)[0]


def top_embedding_bag(
    weight, indices, offsets, scale_grad_by_freq=False, mode=0, sparse=False, per_sample_weights=None, include_last_offset=False, padding_idx=None,
):
    """`rustorch.embedding_bag`, which also returns the bag of each row, the sizes of the bags and the rows with the largest numbers."""
    padding_idx = None if padding_idx == -1 else padding_idx
    mode = ("sum", "mean", "max")[mode]
    return bags_of(indices, weight, offsets, None, 2, scale_grad_by_freq, mode, per_sample_weights, include_last_offset, padding_idx, sparse)


def bags_of(input, weight, offsets, max_norm, norm_type, scale_grad_by_freq, mode, per_sample_weights, include_last_offset, padding_idx, sparse):
    if mode not in ("sum", "mean", "max"):
        raise ValueError("mode has to be one of sum, mean or max")
    if weight.dtype == "int64" and input.is_floating_point():
        raise ValueError("the order of input and weight of embedding_bag is reversed")
    if per_sample_weights is not None and mode != "sum":
        raise NotImplementedError(f"embedding_bag: per_sample_weights was not None. per_sample_weights is only supported for mode='sum' (got mode='{mode}').")
    if per_sample_weights is not None and per_sample_weights.shape != input.shape:
        raise ValueError(f"embedding_bag: If per_sample_weights ({list(per_sample_weights.shape)}) is not None, then it must have the same shape as the input ({list(input.shape)})")
    if mode == "max" and sparse:
        raise ValueError("max mode does not support sparse weights")
    if mode == "max" and scale_grad_by_freq:
        raise RuntimeError("embedding_bag: scaling gradients by the frequency is not supported with mode='max'")
    if input.ndim == 2:
        if offsets is not None:
            raise ValueError("if input is 2D, then offsets has to be None, as input is treated is a mini-batch of fixed length sequences.")
        bags = input.shape[0]
        owners = rt.arange(bags).repeat_interleave(input.shape[1])
        input, per_sample_weights = input.reshape(-1), None if per_sample_weights is None else per_sample_weights.reshape(-1)
    elif input.ndim == 1:
        if offsets is None or offsets.ndim != 1:
            raise ValueError("offsets has to be a 1D Tensor but got None" if offsets is None else "offsets has to be a 1D Tensor")
        starts = offsets[:-1] if include_last_offset else offsets
        bags = starts.numel()
        if bags and int(starts[0]) != 0:
            raise RuntimeError("offsets[0] has to be 0, i.e., the first sequence in the mini-batch has to start from position 0.")
        if offsets.numel() and int(offsets[-1]) > input.numel():
            raise RuntimeError("offsets[-1] can not be greater than input's length")
        owners = starts._searchsorted(rt.arange(input.numel()), True) - 1
        if include_last_offset and offsets.numel():
            kept = rt.arange(input.numel()) < offsets[-1]
            input, owners = input[kept], owners[kept]
            per_sample_weights = None if per_sample_weights is None else per_sample_weights[kept]
    else:
        raise ValueError(f"input has to be 1D or 2D Tensor, but got Tensor of dimension {input.ndim}")
    all_owners = owners
    if padding_idx is not None:
        kept = input != padding_idx % weight.shape[0]
        input, owners = input[kept], owners[kept]
        per_sample_weights = None if per_sample_weights is None else per_sample_weights[kept]
    rows, dtype = embedding(input, weight, None, max_norm, norm_type, scale_grad_by_freq, sparse), weight.dtype
    if dtype in ("float16", "bfloat16"):
        # Only the results round.
        rows, weight = rows.float(), weight.float()
        per_sample_weights = None if per_sample_weights is None else per_sample_weights.float()
    rows = rows if per_sample_weights is None else rows * per_sample_weights.unsqueeze(-1)
    empty, sizes = rt.zeros(bags, weight.shape[1], dtype=weight.dtype), owners.bincount(minlength=bags)
    if mode == "max":
        # Unlike `amax`, a single one of equal numbers gets the gradient.
        found, count = empty.index_reduce(0, owners, rows.detach(), "amax", include_self=False), rows.shape[0]
        order = rt.arange(count).unsqueeze(1).expand(tuple(rows.shape)).masked_fill(rows.detach() != found[owners], count)
        first = rt.full_like(found, count, dtype="int64").index_reduce(0, owners, order, "amin")
        places = rt.cat([input, rt.zeros(1, dtype="int64")])[first]
        if tracked(rows):
            found = found._with_gradient_of(empty.index_add(0, owners, rows * (order == first[owners])))
        return found.to(dtype), all_owners, sizes, places
    total = empty.index_add(0, owners, rows)
    if mode == "sum":
        return total.to(dtype), all_owners, sizes * 0, sizes * 0
    return (total / sizes.clamp(min=1).to(weight.dtype).unsqueeze(1)).to(dtype), all_owners, sizes, sizes


@in_single
def bilinear(input1, input2, weight, bias=None):
    """One number for each pair of vectors and each matrix in `weight`."""
    if input1.shape[:-1] != input2.shape[:-1]:
        raise RuntimeError(f"bilinear(): input batch dimensions do not match: got {list(input1.shape)} and {list(input2.shape)}")
    outer, (count, first, second) = tuple(input1.shape[:-1]), weight.shape
    if input1.shape[-1] != first or input2.shape[-1] != second:
        raise RuntimeError(f"bilinear(): input sizes do not match weight size: got {input1.shape[-1]} and {input2.shape[-1]} but expected {first} and {second}")
    left = (input1.reshape(math.prod(outer), first) @ weight.transpose(0, 1).reshape(first, count * second)).reshape(math.prod(outer), count, second)
    result = (left @ input2.reshape(math.prod(outer), second, 1)).reshape(*outer, count)
    return result if bias is None else result + bias


# Losses


@in_single
def pdist(input, p=2.0):
    """The distances between all rows."""
    real_only("pdist", input)
    if input.ndim != 2:
        raise RuntimeError(f"pdist only supports 2D tensors, got: {input.ndim}D")
    if p < 0:
        raise RuntimeError("pdist only supports non-negative p values")
    first, second = rt.triu_indices(input.shape[0], input.shape[0], 1).unbind(0)
    return (input[first] - input[second]).norm(p, -1) if input.shape[1] else rt.zeros(first.numel(), dtype=input.dtype)


@in_single
def poisson_nll_loss(input, target, log_input=True, full=False, size_average=None, eps=1e-8, reduce=None, reduction="mean"):
    losses = input.exp() - target * input if log_input else input - target * (input + eps).log()
    if full:
        stirling = target * target.log() - target + 0.5 * (2 * math.pi * target).log()
        losses = losses + stirling.masked_fill(target <= 1, 0)
    return reduced(losses, reduction)


@in_single
def gaussian_nll_loss(input, target, var, full=False, eps=1e-6, reduction="mean"):
    if not isinstance(var, Tensor):
        if var < 0:
            raise ValueError("var has negative entry/entries")
        var = input.detach() * 0 + var
    elif var.shape != input.shape:
        if input.shape[:-1] == var.shape:
            var = var.unsqueeze(-1)
        elif input.shape[:-1] != var.shape[:-1] or var.shape[-1] != 1:
            raise ValueError("var is of incorrect size")
    if bool((var < 0).any()):
        raise ValueError("var has negative entry/entries")
    # The limit does not change the gradient.
    var = var.clone().detach().clamp(min=eps)._with_gradient_of(var) if tracked(var) else var.clamp(min=eps)
    losses = 0.5 * (var.log() + (input - target).square() / var)
    return reduced(losses + 0.5 * math.log(2 * math.pi) if full else losses, reduction)


@in_single
def multi_margin_loss(input, target, p=1, margin=1.0, weight=None, size_average=None, reduce=None, reduction="mean"):
    if p not in (1, 2):
        raise ValueError("only p == 1 and p == 2 supported")
    if input.ndim > 2 or target.numel() != (input.shape[0] if input.ndim == 2 else 1):
        raise RuntimeError(f"inconsistent target size, expected {input.shape[0] if input.ndim == 2 else 1} but got {list(target.shape)}")
    rows, target = input.reshape(-1, input.shape[-1] if input.ndim else 1), target.reshape(-1, 1)
    losses = (margin - rows.gather(1, target) + rows).clamp(min=0) ** p
    losses = losses if weight is None else losses * weight[target]
    losses = losses.scatter(1, target, 0.0).sum(1) / rows.shape[1]
    return reduced(losses.reshape(()) if input.ndim < 2 else losses, reduction)


@in_single
def multilabel_margin_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    """`target` has the classes of each row, up to the first -1."""
    if input.shape != target.shape:
        raise RuntimeError(f"inconsistent target size: {list(target.shape)} for input of size: {list(input.shape)}")
    rows, classes = (part.reshape(-1, input.shape[-1] if input.ndim else 1) for part in (input, target))
    valid = (classes < 0).long().cumsum(1) == 0
    index = classes.clamp(min=0)
    own = rt.zeros_like(classes)._accumulate(rt.arange(rows.shape[0]).unsqueeze(1) * rows.shape[1] + index, valid.long(), "sum") > 0
    margins = (1 - rows.gather(1, index).unsqueeze(2) + rows.unsqueeze(1)).clamp(min=0)
    losses = (margins * (valid.unsqueeze(2) & ~own.unsqueeze(1))).sum((1, 2)) / rows.shape[1]
    return reduced(losses.reshape(()) if input.ndim < 2 else losses, reduction)


@in_single
def multilabel_soft_margin_loss(input, target, weight=None, size_average=None, reduce=None, reduction="mean"):
    losses = -(target * F.logsigmoid(input) + (1 - target) * F.logsigmoid(-input))
    losses = losses if weight is None else losses * weight
    return reduced(losses.mean(-1), reduction)


def triplet_margin_with_distance_loss(anchor, positive, negative, *, distance_function=None, margin=1.0, swap=False, reduction="mean"):
    if margin <= 0:
        raise ValueError(f"margin must be greater than 0, got {margin}")
    distance = F.pairwise_distance if distance_function is None else distance_function
    if not anchor.ndim == positive.ndim == negative.ndim:
        raise RuntimeError("The anchor, positive, and negative tensors are expected to have the same number of dimensions")
    near, far = distance(anchor, positive), distance(anchor, negative)
    far = far.minimum(distance(positive, negative)) if swap else far
    return reduced((margin + near - far).clamp(min=0), reduction)


def add_logs(first, second):
    """`log(exp(first) + exp(second))`, for numbers without gradients."""
    return first._special_with(second, "logaddexp")


@in_single
def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=False):
    """The probability of a text whose letters may appear at any time, repeated or with blanks between them."""
    single = log_probs.ndim == 2
    log_probs = log_probs.unsqueeze(1) if single else log_probs
    if log_probs.ndim != 3 or not log_probs.is_floating_point():
        raise RuntimeError("log_probs must be a float tensor with the dimensions time, batch and classes")
    time, batch, classes = log_probs.shape
    if not 0 <= blank < classes:
        raise RuntimeError("blank must be in label range")
    lengths = []
    for name, given, size in (("input", input_lengths, time), ("target", target_lengths, None)):
        given = given.reshape(-1).tolist() if isinstance(given, Tensor) else [given] if isinstance(given, int) else list(given)
        if len(given) != batch:
            raise RuntimeError(f"{name}_lengths must be of size batch_size")
        if any(length < 0 or size is not None and length > size for length in given):
            raise RuntimeError(f"Expected {name}_lengths to have value at least 0 and at most {size}, but got {given}")
        lengths.append(given)
    used, letters = lengths
    longest = max(letters, default=0)
    # One row for each text, and blanks after its end.
    texts = rt.full((batch, longest), blank, dtype="int64")
    if targets.ndim == 2 or single:
        rows = targets.long().reshape(batch, -1)
        if rows.shape[1] < longest:
            raise RuntimeError(f"Expected tensor to have size at least {longest} at dimension 1, but got size {rows.shape[1]}")
        parts = [rows[row, :length] for row, length in enumerate(letters)]
    else:
        if targets.numel() != sum(letters):
            raise RuntimeError(f"Expected tensor to have {sum(letters)} targets, but got {targets.numel()}")
        parts = targets.long().split(letters) if letters else []
    for row, part in enumerate(parts):
        texts[row, : part.numel()] = part
    if texts.numel() and not 0 <= int(texts.min()) <= int(texts.max()) < classes:
        raise RuntimeError("target values must be classes")
    # The states are a blank before, between and after the letters.
    count = 2 * longest + 1
    states = rt.full((batch, count), blank, dtype="int64")
    if longest:
        states[:, 1::2] = texts
    scores = log_probs.detach().gather(2, states.unsqueeze(0).expand(time, batch, count)).unbind(0)
    never = -math.inf
    places, ends = rt.arange(count), tensor(letters, dtype="int64").reshape(-1, 1) * 2
    # From two states before, without the blank between two different letters.
    skips = rt.zeros(batch, count, dtype="bool")
    if longest > 1:
        skips[:, 3::2] = texts[:, 1:] != texts[:, :-1]
    dtype, steps = log_probs.dtype, tensor(used, dtype="int64").reshape(-1, 1)

    def moved(row, step):
        """The states, moved by some places."""
        space = full((batch, min(abs(step), count)), never, dtype=dtype)
        return rt.cat([space, row[:, :-step]], 1) if step > 0 else rt.cat([row[:, -step:], space], 1)

    forward, now = [], full((batch, count), never, dtype=dtype)
    for moment in range(time):
        if moment:
            before = add_logs(add_logs(now, moved(now, 1)), moved(now, 2).masked_fill(~skips, never))
        else:
            before = full((batch, count), 0.0, dtype=dtype).masked_fill(places > 1, never)
        now = rt.where(moment < steps, before + scores[moment], now)
        forward.append(now)
    at_end = (places == ends) | (places == ends - 1)
    if time:
        final = now.masked_fill(~at_end, never)
    else:
        final = full((batch, count), 0.0, dtype=dtype).masked_fill(places != 0, never)
    # Without any time, only the empty text is possible.
    final = rt.where(steps == 0, rt.where((places == 0) & (ends == 0), 0.0, never).to(dtype), final)
    losses = -final.logsumexp(1)
    if tracked(log_probs):
        shares, after = [], full((batch, count), never, dtype=dtype)
        for moment in reversed(range(time)):
            if moment + 1 < time:
                next_step = after + scores[moment + 1]
                skipped = moved(next_step, -2).masked_fill(~moved(skips.to(dtype), -2).eq(1), never)
                after = add_logs(add_logs(next_step, moved(next_step, -1)), skipped)
            after = rt.where(moment == steps - 1, rt.where(at_end, 0.0, never).to(dtype), after)
            share = (forward[moment] + after + losses.unsqueeze(1)).exp()
            shares.append(share.masked_fill((moment >= steps) | ~after.isfinite() | ~forward[moment].isfinite(), 0))
        shares = rt.stack(shares[::-1]) if shares else rt.zeros(0, batch, count, dtype=dtype)
        # Like PyTorch, also with the derivative of `log_softmax`, which does not change the gradient of its input.
        own = log_probs.detach().exp() * (rt.arange(time).reshape(-1, 1, 1) < steps)
        impossible, instead = losses.reshape(1, -1, 1) == math.inf, 0.0 if zero_infinity else math.nan
        shares, own = shares.masked_fill(impossible, instead), own.masked_fill(impossible, instead)
        slope = own.scatter_add(2, states.unsqueeze(0).expand(time, batch, count), -shares)
        slope = slope.masked_fill(~log_probs.detach().isfinite(), 0)

        def backward(gradient, result, log_probs):
            # PyTorch has no second derivative either.
            return [gradient.reshape(1, -1, 1) * slope._without_derivative([log_probs], "_ctc_loss_backward")]

        losses = derived("_ctc_loss", lambda _: losses, losses, [log_probs], backward)
    if zero_infinity:
        losses = losses.masked_fill(losses.detach() == math.inf, 0)
    if reduction == "mean":
        return (losses / tensor(letters, dtype=dtype).clamp(min=1)).mean()
    return reduced(losses.squeeze(0) if single else losses, reduction)


# Corrections of functions in the other files, for inputs they do not expect


native_batch_norm = F.batch_norm


def batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-5):
    if input.numel():
        return native_batch_norm(input, running_mean, running_var, weight, bias, training, momentum, eps)
    return input * 1


def hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False):
    if min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")
    if not input.is_floating_point():
        return input.clamp(int(min_val), int(max_val))
    return usual_hardtanh(input, min_val, max_val)


def relu6(input, inplace=False):
    return hardtanh(input, 0.0, 6.0)


def prelu(input, weight):
    if weight.numel() != 1 and (input.ndim < 1 or weight.numel() != (input.shape[1] if input.ndim > 1 else 1)):
        raise RuntimeError(f"Mismatch of parameter numbers and input channel size. Found parameter numbers = {weight.numel()} and channel size = {list(input.shape)}")
    return usual_prelu(input, weight if input.ndim else weight.reshape(()))


def cosine(x1, x2, dim=1, eps=1e-8):
    return usual_cosine(*(x1, x2) if x1.shape == x2.shape else rt.broadcast_tensors(x1, x2), dim, eps)


cosine.__name__ = "cosine_similarity"


def upsample_nearest(input, size=None, scale_factor=None):
    return resize(input, size, scale_factor, "nearest")


def upsample_bilinear(input, size=None, scale_factor=None):
    return resize(input, size, scale_factor, "bilinear", True)


def with_positions(function, place):
    """The function that also returns the positions."""

    @functools.wraps(function)
    def call(input, *args, return_indices=True, **options):
        return function(input, *args[:place], *args[place + 1 :], return_indices=True, **options)

    return call


def install():
    functions = [
        conv3d, conv_transpose3d, conv_tbc, max_pool1d, max_pool2d, max_pool3d, adaptive_max_pool1d, adaptive_max_pool2d, adaptive_max_pool3d,
        adaptive_avg_pool3d, avg_pool1d, avg_pool2d, avg_pool3d, lp_pool1d, lp_pool2d, lp_pool3d, fractional_max_pool2d, fractional_max_pool3d,
        max_unpool1d, max_unpool2d, max_unpool3d, fold, affine_grid, grid_sample, channel_shuffle, instance_norm, local_response_norm, rms_norm,
        alpha_dropout, feature_alpha_dropout, rrelu, gumbel_softmax, embedding, embedding_bag, bilinear, pdist, poisson_nll_loss, gaussian_nll_loss,
        multi_margin_loss, multilabel_margin_loss, multilabel_soft_margin_loss, triplet_margin_with_distance_loss, ctc_loss, batch_norm, hardtanh,
        relu6, prelu, cosine, upsample_nearest, upsample_bilinear,
    ]
    for function in functions:
        setattr(F, function.__name__, function)
    F.interpolate = F.upsample = resize
    F.native_channel_shuffle = channel_shuffle
    rt.embedding_bag, rt.convolution = top_embedding_bag, convolution
    F.rrelu_ = lambda input, *args, **options: update(input, rrelu(input, *args, **options))
    F.hardtanh_ = lambda input, *args, **options: update(input, hardtanh(input, *args, **options))
    for dims in (1, 2, 3):
        setattr(F, f"max_pool{dims}d_with_indices", with_positions(getattr(F, f"max_pool{dims}d"), 5))
        setattr(F, f"adaptive_max_pool{dims}d_with_indices", with_positions(getattr(F, f"adaptive_max_pool{dims}d"), 1))
    for dims in (2, 3):
        setattr(F, f"fractional_max_pool{dims}d_with_indices", with_positions(getattr(F, f"fractional_max_pool{dims}d"), 3))
