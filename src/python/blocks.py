"""More layers, functions and losses of `rustorch.nn`."""

import functools
import math

import rustorch._native as rt
from rustorch._layers import REQUIRED, BatchNorm, Conv2d, Linear, Loss, Module, layer, loss, not_supported, on_cpu, reduced, set_optional
from rustorch._layers import pad as constant_pad
from rustorch._operations import along, flip, update
from rustorch._tensors import Tensor, full, tensor

nn = rt.nn
F = nn.functional


# Activations


def selu(input, inplace=False):
    return 1.0507009873554804934193349852946 * F.elu(input, 1.6732632423543772848170429916717)


def celu(input, alpha=1.0, inplace=False):
    return rt.where(input > 0, input, alpha * ((input.clamp(max=0) / alpha).exp() - 1))


def logsigmoid(input):
    # The exponentials stay finite, and both sides have the derivative of 0 at 0.
    negative = input < 0
    return rt.where(negative, input, 0.0 * input.detach()) - rt.where(negative, input, -input).exp().log1p()


def mish(input, inplace=False):
    return input * F.softplus(input).tanh()


def glu(input, dim=-1):
    if input.shape[dim] % 2:
        raise RuntimeError(f"Halving dimension must be even, but dimension {dim} is size {input.shape[dim]}")
    first, second = input.chunk(2, dim)
    return first * second.sigmoid()


def softsign(input):
    return input / (1 + input.abs())


def softmin(input, dim=None, _stacklevel=3, dtype=None):
    return F.softmax(-input, dim, dtype=dtype)


def tanhshrink(input):
    return input - input.tanh()


def hardshrink(input, lambd=0.5):
    return input.masked_fill(input.abs() <= lambd, 0)


def softshrink(input, lambd=0.5):
    return rt.where(input > lambd, input - lambd, rt.where(input < -lambd, input + lambd, input * 0))


def threshold(input, threshold, value, inplace=False):
    return input.masked_fill(input <= threshold, value)


def prelu(input, weight):
    if weight.numel() != 1:
        weight = weight.reshape(-1, *(1,) * (input.ndim - 2))
    return rt.where(input > 0, input, input * weight)


class PReLU(Module):
    def __init__(self, num_parameters=1, init=0.25, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        self.num_parameters, self.init = num_parameters, init
        self.weight = nn.Parameter(full((num_parameters,), init, dtype=dtype or "float32"))

    def forward(self, input):
        return prelu(input, self.weight)

    def extra_repr(self):
        return f"num_parameters={self.num_parameters}"


# Padding


def pad(input, pad, mode="constant", value=None):
    if mode == "constant":
        return constant_pad(input, pad, mode, value)
    if mode not in ("reflect", "replicate", "circular"):
        raise NotImplementedError(f"Unrecognised padding mode {mode}")
    if len(pad) % 2 or len(pad) // 2 not in (input.ndim - 1, input.ndim - 2):
        raise NotImplementedError(f"Only the last dimensions can be padded with mode='{mode}': got {len(pad)} numbers for {input.ndim}D input")
    for index in range(len(pad) // 2):
        dim, before, after = input.ndim - 1 - index, pad[2 * index], pad[2 * index + 1]
        size = input.shape[dim]
        if mode == "reflect" and max(before, after) >= size or mode == "circular" and max(before, after) > size:
            raise RuntimeError(f"Padding size should be less than the corresponding input dimension, but got: padding ({before}, {after}) at dimension {dim} of input")
        places = rt.arange(-before, size + after)
        if mode == "replicate":
            places = places.clamp(0, size - 1)
        elif mode == "circular":
            places = places._divide(size, "remainder", False)
        else:
            places = places.abs()
            places = size - 1 - (size - 1 - places).abs()
        if before or after:
            input = input[along(dim, input.ndim, places)]
    return input


def padding_layer(name, dims, mode):
    def init(self, padding, *value):
        Module.__init__(self)
        self.padding = (padding,) * (2 * dims) if isinstance(padding, int) else tuple(padding)
        if value:
            self.value = value[0]

    def forward(self, input):
        return pad(input, self.padding, mode, getattr(self, "value", 0))

    return type(name, (Module,), {"__init__": init, "forward": forward, "extra_repr": lambda self: f"padding={self.padding}, value={self.value}" if hasattr(self, "value") else str(self.padding)})


# Convolutions


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if input.ndim not in (2, 3):
        raise RuntimeError(f"Expected 2D (unbatched) or 3D (batched) input to conv1d, but got input of size: {list(input.shape)}")
    stride, dilation = ((1, one(value)) for value in (stride, dilation))
    padding = padding if isinstance(padding, str) else (0, one(padding))
    return F.conv2d(input.unsqueeze(-2), weight.unsqueeze(-2), bias, stride, padding, dilation, groups).squeeze(-2)


def one(value):
    return value if isinstance(value, int) else value[0]


class Conv1d(Conv2d):
    """A convolution over images of height 1."""

    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode="zeros",
        device=None, dtype=None,
    ):
        size = (1, one(kernel_size))
        flat = padding if isinstance(padding, str) else (0, one(padding))
        super().__init__(in_channels, out_channels, size, (1, one(stride)), flat, (1, one(dilation)), groups, bias, padding_mode, device, dtype)
        self.weight = nn.Parameter(self.weight.detach().squeeze(-2))
        self.kernel_size, self.stride, self.dilation = (one(kernel_size),), (one(stride),), (one(dilation),)
        self.padding = padding if isinstance(padding, str) else (one(padding),)

    def forward(self, input):
        input, padding = self.padded(input)
        return conv1d(input, self.weight, self.bias, self.stride, padding, self.dilation, self.groups)


def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """The filters turned around slide over an image with zeros between the pixels."""
    names = {"stride": stride, "padding": padding, "output_padding": output_padding, "dilation": dilation}
    stride, padding, extra, dilation = (rt._size_pair(name, value) for name, value in names.items())
    if input.ndim == 3:
        return conv_transpose2d(input.unsqueeze(0), weight, bias, stride, padding, extra, groups, dilation).squeeze(0)
    if input.ndim != 4:
        raise RuntimeError(f"Expected 3D (unbatched) or 4D (batched) input to conv_transpose2d, but got input of size: {list(input.shape)}")
    if input.shape[1] != weight.shape[0]:
        raise RuntimeError(
            f"Given transposed=1, weight of size {list(weight.shape)}, expected input{list(input.shape)} to have {weight.shape[0]} channels, "
            f"but got {input.shape[1]} channels instead"
        )
    if any(more >= max(step, apart) for more, step, apart in zip(extra, stride, dilation)):
        raise RuntimeError("output padding must be smaller than either stride or dilation")
    batch, channels, height, width = input.shape
    if stride != (1, 1):
        spread = constant_pad(input.reshape(batch, channels, height, 1, width, 1), (0, stride[1] - 1, 0, 0, 0, stride[0] - 1))
        input = spread.reshape(batch, channels, height * stride[0], width * stride[1])
        input = input[:, :, : (height - 1) * stride[0] + 1, : (width - 1) * stride[1] + 1]
    around = []
    for axis in (1, 0):
        border = dilation[axis] * (weight.shape[2 + axis] - 1) - padding[axis]
        around += [border, border + extra[axis]]
    if any(around):
        input = constant_pad(input, around)
    kernel = flip(weight, 2, 3).reshape(groups, channels // groups, *weight.shape[1:]).transpose(1, 2)
    kernel = kernel.reshape(-1, channels // groups, *weight.shape[2:])
    return F.conv2d(input, kernel, bias, 1, 0, dilation, groups)


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    sizes = ((first, one(value)) for first, value in ((1, stride), (0, padding), (0, output_padding)))
    stride, padding, output_padding = sizes
    return conv_transpose2d(input.unsqueeze(-2), weight.unsqueeze(-2), bias, stride, padding, output_padding, groups, (1, one(dilation))).squeeze(-2)


class ConvTranspose2d(Module):
    dims = 2

    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1,
        padding_mode="zeros", device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        if padding_mode != "zeros":
            raise ValueError('Only "zeros" padding mode is supported for ConvTranspose2d')
        if in_channels % groups or out_channels % groups:
            raise ValueError("in_channels and out_channels must be divisible by groups")
        settings = {
            "kernel_size": kernel_size, "stride": stride, "padding": padding, "output_padding": output_padding, "dilation": dilation,
        }
        for name, value in settings.items():
            setattr(self, name, rt._size_pair(name, value) if self.dims == 2 else (one(value),))
        self.in_channels, self.out_channels, self.groups, self.padding_mode = in_channels, out_channels, groups, padding_mode
        shape = [in_channels, out_channels // groups, *self.kernel_size]
        self.weight = nn.Parameter(rt._random_parameters(shape, False, dtype or "float32")[0])
        set_optional(self, "bias", self.new_bias(dtype or "float32") if bias else None)

    def new_bias(self, dtype):
        bound = 1 / math.sqrt(math.prod(self.weight.shape[1:]))
        return rt.zeros(self.out_channels, dtype=dtype).uniform_(-bound, bound)

    def reset_parameters(self):
        fresh = rt._random_parameters(list(self.weight.shape), False, self.weight.dtype)[0]
        self.weight.data.copy_(fresh.detach())
        if self.bias is not None:
            self.bias.data.copy_(self.new_bias(self.bias.dtype))

    def forward(self, input, output_size=None):
        extra = self.output_padding
        if output_size is not None:
            smallest = [
                (size - 1) * step - 2 * around + apart * (kernel - 1) + 1
                for size, step, around, apart, kernel in zip(input.shape[-self.dims :], self.stride, self.padding, self.dilation, self.kernel_size)
            ]
            extra = tuple(wanted - size for wanted, size in zip(output_size[-self.dims :], smallest))
            if any(not 0 <= more < step for more, step in zip(extra, self.stride)):
                raise ValueError(f"requested an output size of {list(output_size)}, but valid sizes start at {smallest}")
        function = conv_transpose2d if self.dims == 2 else conv_transpose1d
        return function(input, self.weight, self.bias, self.stride, self.padding, extra, self.groups, self.dilation)

    def extra_repr(self):
        text = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
        for name, usual in (("padding", 0), ("dilation", 1), ("output_padding", 0)):
            if getattr(self, name) != (usual,) * self.dims:
                text += f", {name}={getattr(self, name)}"
        text += f", groups={self.groups}" if self.groups != 1 else ""
        return text if self.bias is not None else text + ", bias=False"


class ConvTranspose1d(ConvTranspose2d):
    dims = 1


# Pooling


def larger_sizes(input, kernel, stride, padding):
    """How much space `ceil_mode` adds at the bottom and at the right."""
    extra = []
    for size, width, step, around in zip(input.shape[-2:], kernel, stride, padding):
        count = -(-(size + 2 * around - width) // step) + 1
        # The last window must start inside the image or the space before it.
        count -= (count - 1) * step >= size + around
        extra.append(max(0, (count - 1) * step + width - size - 2 * around))
    return extra


native_max_pool2d, native_avg_pool2d = F.max_pool2d, F.avg_pool2d


def sizes_of(kernel_size, stride, padding):
    kernel = rt._size_pair("kernel_size", kernel_size)
    return kernel, kernel if stride is None else rt._size_pair("stride", stride), rt._size_pair("padding", padding)


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    not_supported("max_pool2d", dilation=(dilation, 1), return_indices=(return_indices, False))
    if ceil_mode:
        below, right = larger_sizes(input, *sizes_of(kernel_size, stride, padding))
        if below or right:
            input = constant_pad(input, (0, right, 0, below), value=-math.inf)
    return native_max_pool2d(input, kernel_size, stride, padding)


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None):
    kernel, stride, padding = sizes_of(kernel_size, stride, padding)
    if divisor_override is not None:
        if divisor_override == 0:
            raise RuntimeError("divisor must be not zero")
        scale = kernel[0] * kernel[1] / divisor_override
        parts = avg_pool2d(input, kernel, stride, padding, False, True) * scale
        if not ceil_mode or not any(larger_sizes(input, kernel, stride, padding)):
            return parts
        raise NotImplementedError("avg_pool2d with ceil_mode and divisor_override is not supported")
    below, right = larger_sizes(input, kernel, stride, padding) if ceil_mode else (0, 0)
    if not below and not right:
        return native_avg_pool2d(input, kernel, stride, padding, count_include_pad=count_include_pad)
    # The space of `ceil_mode` never counts for the average.
    border = (padding[1], padding[1], padding[0], padding[0])
    counted = rt.ones(1, *input.shape[-2:], dtype=input.dtype)
    counted = constant_pad(counted, border, value=1.0 if count_include_pad else 0.0)
    shares = native_avg_pool2d(constant_pad(counted, (0, right, 0, below)), kernel, stride)
    outside = (padding[1], padding[1] + right, padding[0], padding[0] + below)
    return native_avg_pool2d(constant_pad(input, outside), kernel, stride) / shares


def adaptive_max_pool2d(input, output_size, return_indices=False):
    not_supported("adaptive_max_pool2d", return_indices=(return_indices, False))
    sizes = [size if wanted is None else wanted for size, wanted in zip(input.shape[-2:], pair_or_none(output_size))]
    height, width = input.shape[-2:]
    if input.ndim not in (3, 4) or not height or not width:
        raise RuntimeError("adaptive_max_pool2d(): Expected 3D or 4D tensor with a non-empty image")
    rows = [input[..., row * height // sizes[0] : -(-(row + 1) * height // sizes[0]), :] for row in range(sizes[0])]
    cells = [
        part[..., column * width // sizes[1] : -(-(column + 1) * width // sizes[1])].flatten(-2).max(-1).values
        for part in rows
        for column in range(sizes[1])
    ]
    return rt.stack(cells, -1).reshape(*input.shape[:-2], *sizes)


def pair_or_none(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def flat_pool(function):
    """The pooling of a line: an image of height 1."""

    def pool(input, kernel_size, stride=None, padding=0, *args, **options):
        stride = None if stride is None else (1, one(stride))
        return function(input.unsqueeze(-2), (1, one(kernel_size)), stride, (0, one(padding)), *args, **options).squeeze(-2)

    return pool


max_pool1d, avg_pool1d = flat_pool(max_pool2d), flat_pool(avg_pool2d)


def adaptive_avg_pool1d(input, output_size):
    return F.adaptive_avg_pool2d(input.unsqueeze(-2), (1, one(output_size))).squeeze(-2)


def adaptive_max_pool1d(input, output_size, return_indices=False):
    return adaptive_max_pool2d(input.unsqueeze(-2), (1, one(output_size)), return_indices).squeeze(-2)


def pool_layer(name, function, text, **defaults):
    kind = layer(name, function, text, **defaults)
    init = kind.__init__

    def filled(self, *args, **options):
        init(self, *args, **options)
        if "stride" in defaults and self.stride is None:
            self.stride = self.kernel_size

    kind.__init__ = filled
    return kind


# Sizes of images


def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None, antialias=False):
    dims = input.ndim - 2
    if mode not in ("nearest", "nearest-exact", "linear", "bilinear", "trilinear", "area") or antialias:
        raise NotImplementedError(f"interpolate with mode='{mode}' or antialias=True is not supported")
    if (size is None) == (scale_factor is None):
        raise ValueError("only one of size or scale_factor should be defined")
    if "linear" not in mode and align_corners is not None:
        raise ValueError("align_corners option can only be set with the interpolating modes: linear | bilinear | bicubic | trilinear")
    if "linear" in mode and {"linear": 1, "bilinear": 2, "trilinear": 3}[mode] != dims:
        raise NotImplementedError(f"Got {input.ndim}D input, but mode='{mode}' needs another number of dimensions")
    if size is None:
        factors = list(scale_factor) if isinstance(scale_factor, (tuple, list)) else [scale_factor] * dims
        sizes = [math.floor(old * factor) for old, factor in zip(input.shape[2:], factors)]
    else:
        sizes, factors = list(size) if isinstance(size, (tuple, list)) else [size] * dims, [None] * dims
    if len(sizes) != dims or min(sizes, default=1) <= 0:
        raise ValueError(f"Input and output must have the same number of spatial dimensions, and sizes above 0, but got {sizes}")
    if mode == "area":
        return F.adaptive_avg_pool2d(input, tuple(sizes)) if dims == 2 else adaptive_avg_pool1d(input, sizes)
    for dim, (new, factor) in enumerate(zip(sizes, factors), 2):
        old = input.shape[dim]
        step = 1 / factor if factor and not recompute_scale_factor else old / new
        if "linear" not in mode:
            shift = 0.5 if mode == "nearest-exact" else 0.0
            places = [min(math.floor((index + shift) * step), old - 1) for index in range(new)]
            input = input[along(dim, input.ndim, tensor(places, dtype="int64"))]
            continue
        if align_corners:
            exact = [index * (old - 1) / (new - 1) if new > 1 else 0.0 for index in range(new)]
        else:
            exact = [max((index + 0.5) * step - 0.5, 0.0) for index in range(new)]
        low = [min(math.floor(place), old - 1) for place in exact]
        share = tensor([place - start for place, start in zip(exact, low)], dtype=input.dtype).reshape(-1, *(1,) * (input.ndim - 1 - dim))
        first, second = (input[along(dim, input.ndim, tensor(places, dtype="int64"))] for places in (low, [min(place + 1, old - 1) for place in low]))
        input = first * (1 - share) + second * share
    return input


class Upsample(Module):
    def __init__(self, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None):
        super().__init__()
        self.size, self.mode, self.align_corners, self.recompute_scale_factor = size, mode, align_corners, recompute_scale_factor
        self.scale_factor = tuple(map(float, scale_factor)) if isinstance(scale_factor, tuple) else scale_factor and float(scale_factor)

    def forward(self, input):
        return interpolate(input, self.size, self.scale_factor, self.mode, self.align_corners, self.recompute_scale_factor)

    def extra_repr(self):
        size = f"size={self.size}" if self.scale_factor is None else f"scale_factor={self.scale_factor}"
        return f"{size}, mode={self.mode!r}"


def pixel_shuffle(input, upscale_factor):
    channels, height, width = input.shape[-3:]
    if channels % upscale_factor**2:
        raise RuntimeError(f"pixel_shuffle expects its input's 'channel' dimension to be divisible by the square of upscale_factor, but {channels} is not")
    outer, count = tuple(input.shape[:-3]), channels // upscale_factor**2
    parts = input.reshape(-1, count, upscale_factor, upscale_factor, height, width).permute(0, 1, 4, 2, 5, 3)
    return parts.reshape(*outer, count, height * upscale_factor, width * upscale_factor)


def pixel_unshuffle(input, downscale_factor):
    channels, height, width = input.shape[-3:]
    if height % downscale_factor or width % downscale_factor:
        raise RuntimeError("pixel_unshuffle expects height and width to be divisible by downscale_factor")
    outer, small = tuple(input.shape[:-3]), (height // downscale_factor, width // downscale_factor)
    parts = input.reshape(-1, channels, small[0], downscale_factor, small[1], downscale_factor).permute(0, 1, 3, 5, 2, 4)
    return parts.reshape(*outer, channels * downscale_factor**2, *small)


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """The patches of the images as columns."""
    if input.ndim == 3:
        return unfold(input.unsqueeze(0), kernel_size, dilation, padding, stride).squeeze(0)
    names = {"kernel_size": kernel_size, "dilation": dilation, "padding": padding, "stride": stride}
    kernel, apart, around, step = (rt._size_pair(name, value) for name, value in names.items())
    input = constant_pad(input, (around[1], around[1], around[0], around[0])) if any(around) else input
    keys = []
    for axis in range(2):
        starts = rt.arange(0, input.shape[2 + axis] - apart[axis] * (kernel[axis] - 1), step[axis])
        keys.append(rt.arange(kernel[axis]).unsqueeze(1) * apart[axis] + starts)
    patches = input[:, :, keys[0]][..., keys[1]]  # batch, channels, kernel rows, rows, kernel columns, columns
    return patches.permute(0, 1, 2, 4, 3, 5).reshape(input.shape[0], input.shape[1] * kernel[0] * kernel[1], -1)


# Normalization


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    if input.ndim < 2 or input.shape[1] % num_groups:
        raise RuntimeError(f"Expected number of channels in input to be divisible by num_groups, but got input of shape {list(input.shape)} and num_groups={num_groups}")
    parts = input.reshape(input.shape[0], num_groups, -1)
    if parts.shape[-1] * input.shape[0] <= 1:
        raise ValueError(f"Expected more than 1 value per channel when training, got input size {input.shape}")
    result = F.layer_norm(parts, (parts.shape[-1],), eps=eps).reshape(*input.shape)
    shape = (-1,) + (1,) * (input.ndim - 2)
    result = result if weight is None else result * weight.reshape(*shape)
    return result if bias is None else result + bias.reshape(*shape)


class GroupNorm(Module):
    def __init__(self, num_groups, num_channels, eps=1e-5, affine=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        if num_channels % num_groups:
            raise ValueError(f"num_channels ({num_channels}) must be divisible by num_groups ({num_groups})")
        self.num_groups, self.num_channels, self.eps, self.affine = num_groups, num_channels, eps, affine
        set_optional(self, "weight", rt.ones(num_channels, dtype=dtype or "float32") if affine else None)
        set_optional(self, "bias", rt.zeros(num_channels, dtype=dtype or "float32") if affine else None)

    def reset_parameters(self):
        if self.affine:
            self.weight.data.fill_(1)
            self.bias.data.fill_(0)

    def forward(self, input):
        return group_norm(input, self.num_groups, self.weight, self.bias, self.eps)

    def extra_repr(self):
        return f"{self.num_groups}, {self.num_channels}, eps={self.eps}, affine={self.affine}"


def instance_norm(input, running_mean=None, running_var=None, weight=None, bias=None, use_input_stats=True, momentum=0.1, eps=1e-5):
    if running_mean is not None or running_var is not None or not use_input_stats:
        raise NotImplementedError("instance_norm with running statistics is not supported")
    if math.prod(input.shape[2:]) <= 1:
        raise ValueError(f"Expected more than 1 spatial element when training, got input size {input.shape}")
    return group_norm(input, input.shape[1], weight, bias, eps)


class InstanceNorm2d(BatchNorm):
    dimensions, expected = (3, 4), "3D or 4D"

    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=False, track_running_stats=False, device=None, dtype=None):
        not_supported("InstanceNorm", track_running_stats=(track_running_stats, False))
        super().__init__(num_features, eps, momentum, affine, False, device, dtype)

    def forward(self, input):
        if input.ndim not in self.dimensions:
            raise ValueError(f"expected {self.expected} input (got {input.ndim}D input)")
        single = input.ndim == self.dimensions[0]
        result = instance_norm(input.unsqueeze(0) if single else input, weight=self.weight, bias=self.bias, eps=self.eps)
        return result.squeeze(0) if single else result


class InstanceNorm1d(InstanceNorm2d):
    dimensions, expected = (2, 3), "2D or 3D"


class BatchNorm3d(BatchNorm):
    dimensions, expected = (5,), "5D"


# Losses and distances


def kl_div(input, target, size_average=None, reduce=None, reduction="mean", log_target=False):
    if log_target:
        losses = target.exp() * (target - input)
    else:
        positive = target > 0
        losses = rt.where(positive, target * (rt.where(positive, target, 1.0).log() - input), target * 0)
    return losses.sum() / input.shape[0] if reduction == "batchmean" else reduced(losses, reduction)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    lengths = [x.square().sum(dim).clamp(min=eps * eps).sqrt() for x in (x1, x2)]
    return (x1 * x2).sum(dim) / (lengths[0] * lengths[1])


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    return (x1 - x2 + eps).norm(p, -1, keepdim)


def triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2, eps=1e-6, swap=False, size_average=None, reduce=None, reduction="mean"):
    near, far = pairwise_distance(anchor, positive, p, eps), pairwise_distance(anchor, negative, p, eps)
    if swap:
        far = far.minimum(pairwise_distance(positive, negative, p, eps))
    return reduced((margin + near - far).clamp(min=0), reduction)


def margin_ranking_loss(input1, input2, target, margin=0, size_average=None, reduce=None, reduction="mean"):
    return reduced((-target * (input1 - input2) + margin).clamp(min=0), reduction)


def cosine_embedding_loss(input1, input2, target, margin=0, size_average=None, reduce=None, reduction="mean"):
    likeness = cosine_similarity(input1, input2, -1, 1e-6)
    return reduced(rt.where(target == 1, 1 - likeness, (likeness - margin).clamp(min=0)).masked_fill((target != 1) & (target != -1), 0), reduction)


def hinge_embedding_loss(input, target, margin=1.0, size_average=None, reduce=None, reduction="mean"):
    # PyTorch adds both parts where the target is neither 1 nor -1.
    far, near = (margin - input).clamp(min=0).masked_fill(target == 1, 0), input.masked_fill(target == -1, 0)
    return reduced(far + near, reduction)


def soft_margin_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    return reduced((1 + (-target * input).exp()).log(), reduction)


def drop_channels(unbatched):
    """`forward` of a dropout for whole channels, also of one sample with `unbatched` dimensions."""

    def forward(self, input):
        if input.ndim != unbatched:
            return F.dropout2d(input, self.p, self.training)
        return F.dropout2d(input.unsqueeze(0), self.p, self.training).squeeze(0)

    return forward


def binary_losses(name, function, *settings, **defaults):
    """A loss of three tensors, with settings."""
    kind = layer(name, None, "", **defaults, size_average=None, reduce=None, reduction="mean")
    kind.forward = lambda self, *tensors: function(*tensors, reduction=self.reduction, **{key: getattr(self, key) for key in defaults})
    return kind


# Small modules


class Unflatten(Module):
    def __init__(self, dim, unflattened_size):
        super().__init__()
        self.dim, self.unflattened_size = dim, unflattened_size

    def forward(self, input):
        return input.unflatten(self.dim, self.unflattened_size)

    def extra_repr(self):
        return f"dim={self.dim}, unflattened_size={self.unflattened_size}"


class ParameterList(Module):
    def __init__(self, values=None):
        super().__init__()
        self.count = 0
        self.extend(values or [])

    def append(self, value):
        value = value if isinstance(value, nn.Parameter) or not isinstance(value, Tensor) else nn.Parameter(value)
        setattr(self, str(self.count), value)
        self.count += 1
        return self

    def extend(self, values):
        for value in values:
            self.append(value)
        return self

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)([self[place] for place in range(*index.indices(len(self)))])
        if not -len(self) <= index < len(self):
            raise IndexError(f"index {index} is out of range")
        return getattr(self, str(index % len(self)))

    def __setitem__(self, index, value):
        self[index]
        value = value if isinstance(value, nn.Parameter) else nn.Parameter(value)
        setattr(self, str(index % len(self)), value)

    def __iter__(self):
        return iter([self[index] for index in range(len(self))])


class ParameterDict(Module):
    def __init__(self, parameters=None):
        super().__init__()
        self.names = []
        self.update(parameters or {})

    def update(self, parameters):
        for name, value in parameters.items() if hasattr(parameters, "items") else parameters:
            self[name] = value

    def __setitem__(self, name, value):
        value = value if isinstance(value, nn.Parameter) or not isinstance(value, Tensor) else nn.Parameter(value)
        setattr(self, name, value)
        if name not in self.names:
            self.names.append(name)

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return getattr(self, name)

    def __delitem__(self, name):
        self[name]
        self.names.remove(name)
        delattr(self, name)

    def keys(self):
        return list(self.names)

    def values(self):
        return [self[name] for name in self.names]

    def items(self):
        return [(name, self[name]) for name in self.names]

    def __iter__(self):
        return iter(self.keys())

    def __contains__(self, name):
        return name in self.names

    def __len__(self):
        return len(self.names)


class DataParallel(Module):
    """Without GPUs, PyTorch also only calls the module. Rustorch uses several CPU threads by itself."""

    def __init__(self, module, device_ids=None, output_device=None, dim=0):
        super().__init__()
        self.module = module

    def forward(self, *inputs, **options):
        return self.module(*inputs, **options)


def install():
    functions = [
        selu, celu, logsigmoid, mish, glu, softsign, softmin, tanhshrink, hardshrink, softshrink, threshold, prelu, pad, conv1d, conv_transpose1d,
        conv_transpose2d, max_pool2d, avg_pool2d, adaptive_max_pool2d, adaptive_avg_pool1d, adaptive_max_pool1d, interpolate, pixel_shuffle,
        pixel_unshuffle, unfold, group_norm, instance_norm, kl_div, cosine_similarity, pairwise_distance, triplet_margin_loss, margin_ranking_loss,
        cosine_embedding_loss, hinge_embedding_loss, soft_margin_loss,
    ]
    for function in functions:
        setattr(F, function.__name__, function)
    F.max_pool1d, F.avg_pool1d, F.upsample = max_pool1d, avg_pool1d, interpolate
    F.dropout1d = F.dropout3d = F.dropout2d
    for name in ("relu", "elu", "leaky_relu", "hardtanh", "selu", "celu", "threshold"):
        setattr(F, f"{name}_", functools.partial(lambda name, input, *args, **options: update(input, getattr(F, name)(input, *args, **options)), name))

    pools = dict(kernel_size=REQUIRED, stride=None, padding=0)
    ceil = "kernel_size={kernel_size}, stride={stride}, padding={padding}, dilation={dilation}, ceil_mode={ceil_mode}"
    average = "kernel_size={kernel_size}, stride={stride}, padding={padding}"
    classes = [
        PReLU, Conv1d, ConvTranspose1d, ConvTranspose2d, Upsample, GroupNorm, InstanceNorm1d, InstanceNorm2d, BatchNorm3d, Unflatten, ParameterList,
        ParameterDict, DataParallel, layer("SELU", selu, inplace=False), layer("CELU", celu, "alpha={alpha}", alpha=1.0, inplace=False),
        layer("Mish", mish, inplace=False), layer("GLU", glu, "dim={dim}", dim=-1), layer("LogSigmoid", logsigmoid), layer("Softsign", softsign),
        layer("Tanhshrink", tanhshrink), layer("Softmax2d", lambda input: input.softmax(-3)), layer("Softmin", softmin, "dim={dim}", dim=None),
        layer("Hardshrink", hardshrink, "{lambd}", lambd=0.5), layer("Softshrink", softshrink, "{lambd}", lambd=0.5),
        layer("Threshold", threshold, "threshold={threshold}, value={value}", threshold=REQUIRED, value=REQUIRED, inplace=False),
        pool_layer("MaxPool2d", max_pool2d, ceil, **pools, dilation=1, return_indices=False, ceil_mode=False),
        pool_layer("MaxPool1d", max_pool1d, ceil, **pools, dilation=1, return_indices=False, ceil_mode=False),
        pool_layer("AvgPool2d", avg_pool2d, average, **pools, ceil_mode=False, count_include_pad=True, divisor_override=None),
        pool_layer("AvgPool1d", avg_pool1d, "kernel_size=({kernel_size},), stride=({stride},), padding=({padding},)", **pools, ceil_mode=False, count_include_pad=True),
        layer("AdaptiveAvgPool1d", adaptive_avg_pool1d, "output_size={output_size}", output_size=REQUIRED),
        layer("AdaptiveMaxPool1d", adaptive_max_pool1d, "output_size={output_size}", output_size=REQUIRED, return_indices=False),
        layer("AdaptiveMaxPool2d", adaptive_max_pool2d, "output_size={output_size}", output_size=REQUIRED, return_indices=False),
        layer("PixelShuffle", pixel_shuffle, "upscale_factor={upscale_factor}", upscale_factor=REQUIRED),
        layer("PixelUnshuffle", pixel_unshuffle, "downscale_factor={downscale_factor}", downscale_factor=REQUIRED),
        layer("Unfold", unfold, "kernel_size={kernel_size}, dilation={dilation}, padding={padding}, stride={stride}", kernel_size=REQUIRED, dilation=1, padding=0, stride=1),
        padding_layer("ReflectionPad1d", 1, "reflect"), padding_layer("ReflectionPad2d", 2, "reflect"), padding_layer("ReplicationPad1d", 1, "replicate"),
        padding_layer("ReplicationPad2d", 2, "replicate"), padding_layer("CircularPad2d", 2, "circular"), padding_layer("ZeroPad1d", 1, "constant"),
        padding_layer("ConstantPad1d", 1, "constant"), padding_layer("ConstantPad2d", 2, "constant"),
        type("Dropout1d", (nn.Dropout2d,), {"forward": drop_channels(2)}), type("Dropout3d", (nn.Dropout2d,), {"forward": drop_channels(4)}),
        binary_losses("TripletMarginLoss", triplet_margin_loss, margin=1.0, p=2.0, eps=1e-6, swap=False),
        binary_losses("MarginRankingLoss", margin_ranking_loss, margin=0.0), binary_losses("CosineEmbeddingLoss", cosine_embedding_loss, margin=0.0),
        binary_losses("HingeEmbeddingLoss", hinge_embedding_loss, margin=1.0), binary_losses("SoftMarginLoss", soft_margin_loss),
    ]
    divergence = layer("KLDivLoss", None, "", size_average=None, reduce=None, reduction="mean", log_target=False)
    divergence.forward = lambda self, input, target: kl_div(input, target, reduction=self.reduction, log_target=self.log_target)
    likeness = layer("CosineSimilarity", None, "", dim=1, eps=1e-8)
    likeness.forward = lambda self, x1, x2: cosine_similarity(x1, x2, self.dim, self.eps)
    distance = layer("PairwiseDistance", None, "", p=2.0, eps=1e-6, keepdim=False)
    distance.forward = lambda self, x1, x2: pairwise_distance(x1, x2, self.p, self.eps, self.keepdim)
    for kind in classes + [divergence, likeness, distance]:
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
