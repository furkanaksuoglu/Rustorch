"""`rustorch.nn`: the layers, losses, functions and starting weights."""

import functools
import itertools
import math
from collections import namedtuple
from types import MappingProxyType

import rustorch._native as rt
from rustorch._operations import no_dtype
from rustorch._tensors import DTYPES, Tensor, drawn, full, no_grad, not_available, submodule, target, tensor

nn = rt.nn
F = nn.functional
Module = nn.Module


class _IncompatibleKeys(namedtuple("IncompatibleKeys", ("missing_keys", "unexpected_keys"))):
    __slots__ = ()

    def __repr__(self):
        return super().__repr__() if self.missing_keys or self.unexpected_keys else "<All keys matched successfully>"


def convert(module, dtype):
    """Changes the dtype of all floats in the module, in place."""
    if dtype is not None and not DTYPES[str(dtype)].is_floating_point:
        raise TypeError(f"nn.Module.to only accepts floating point dtypes, but got desired dtype={dtype}")
    for value in itertools.chain(module.parameters(), module.buffers()):
        if dtype is not None and value.is_floating_point() and value.dtype != dtype:
            value._become(value.detach().to(dtype))
    return module


def apply(self, function):
    for child in self.children():
        child.apply(function)
    function(self)
    return self


def requires_grad_(self, requires_grad=True):
    for parameter in self.parameters():
        parameter.requires_grad_(requires_grad)
    return self


def get_submodule(self, target):
    module = self
    for name in filter(None, target.split(".")):
        module = getattr(module, name, None)
        if not isinstance(module, Module):
            raise AttributeError(f"{type(self).__name__} has no submodule '{target}'")
    return module


native_register_parameter = Module.register_parameter


def register_parameter(self, name, parameter):
    if parameter is not None and not isinstance(parameter, nn.Parameter):
        raise TypeError(f"cannot assign '{type(parameter).__name__}' object to parameter '{name}' (nn.Parameter or None required)")
    native_register_parameter(self, name, parameter)


def named_tensors(native, kind):
    """`named_parameters` or `named_buffers` with the options of PyTorch."""

    def named(self, prefix="", recurse=True, remove_duplicate=True):
        if not remove_duplicate:
            raise NotImplementedError(f"named_{kind}(remove_duplicate=False) is not supported")
        found = native(self)
        if not recurse:
            found = iter([(name, value) for name, value in found if "." not in name])
        return ((f"{prefix}.{name}", value) for name, value in found) if prefix else found

    return named


def values_of(name):
    return lambda self, recurse=True: (value for _, value in getattr(self, name)(recurse=recurse))


def members(kind):
    """The direct members of a module. They can be read, but not changed, through this."""

    def find(self):
        if kind == "modules":
            return MappingProxyType(dict(self.named_children()))
        return MappingProxyType(dict(getattr(self, f"named_{kind}")(recurse=False)))

    return property(find)


native_state_dict, native_zero_grad = Module.state_dict, Module.zero_grad


def state_dict(self, *, destination=None, prefix="", keep_vars=False):
    if keep_vars:
        raise NotImplementedError("state_dict(keep_vars=True) is not supported")
    state = native_state_dict(self)
    if not prefix and destination is None:
        return state
    destination = type(state)() if destination is None else destination
    destination.update((prefix + name, value) for name, value in state.items())
    return destination


def zero_grad(self, set_to_none=True):
    if set_to_none:
        return native_zero_grad(self)
    for parameter in self.parameters():
        if parameter.grad is not None:
            parameter.grad.zero_()


def replace_children(self, modules):
    """Numbers the children again after one was added or removed in the middle."""
    for name in [name for name, _ in list(self.named_children())]:
        delattr(self, name)
    for index, module in enumerate(modules):
        self.add_module(str(index), module)


def insert(self, index, module):
    modules = list(self)
    if not -len(modules) <= index <= len(modules):
        raise IndexError(f"Index out of range: {index}")
    modules.insert(index, module)
    replace_children(self, modules)
    return self


def extend(self, modules):
    for module in list(modules):
        self.append(module)
    return self


def delete(self, index):
    modules = list(self)
    del modules[index]
    replace_children(self, modules)


def pop(self, index):
    module = self[index]
    delete(self, index)
    return module


def joined(self, other):
    result = type(self)()
    return result.extend(self).extend(other)


def install_module():
    for kind in ("parameters", "buffers"):
        setattr(Module, f"named_{kind}", named_tensors(getattr(Module, f"named_{kind}"), kind))
        setattr(Module, kind, values_of(f"named_{kind}"))
    for kind in ("parameters", "buffers", "modules"):
        setattr(Module, f"_{kind}", members(kind))
    for container in (nn.Sequential, nn.ModuleList):
        for name, method in {"insert": insert, "extend": extend, "pop": pop, "__delitem__": delete, "__add__": joined}.items():
            setattr(container, name, method)
    methods = {
        "to": lambda self, *args, **options: convert(self, target(args, **options)), "cpu": lambda self: self, "cuda": not_available,
        "float": lambda self: convert(self, "float32"), "double": lambda self: convert(self, "float64"), "apply": apply,
        "state_dict": state_dict, "zero_grad": zero_grad, "half": no_dtype("float16", "float()"), "share_memory": lambda self: self,
        "type": lambda self, dtype: convert(self, dtype), "compile": lambda self, *args, **options: None,
        "get_parameter": lambda self, target: dict(self.named_parameters())[target], "get_buffer": lambda self, target: dict(self.named_buffers())[target],
        "children": lambda self: (child for _, child in self.named_children()), "modules": lambda self: (module for _, module in self.named_modules()),
        "requires_grad_": requires_grad_, "get_submodule": get_submodule, "register_parameter": register_parameter,
        "register_module": Module.add_module, "register_forward_pre_hook": hook_adder(0), "register_forward_hook": hook_adder(1),
    }
    for key, method in methods.items():
        setattr(Module, key, method)


def call_with_hooks(module, args, options):
    """Calls `forward` between the functions that `register_forward_pre_hook` and `register_forward_hook` added."""
    before, after = module._hooks
    for hook in list(before.values()):
        changed = hook(module, args)
        if changed is not None:
            args = changed if isinstance(changed, tuple) else (changed,)
    result = module.forward(*args, **(options or {}))
    for hook in list(after.values()):
        changed = hook(module, args, result)
        result = result if changed is None else changed
    return result


class RemovableHandle:
    """`remove()` takes the hook away again."""

    def __init__(self, hooks):
        self.hooks = hooks

    def remove(self):
        self.hooks.pop(self, None)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.remove()


def hook_adder(place):
    def register(self, hook):
        if self._hooks is None:
            self._hooks = ({}, {})
        handle = RemovableHandle(self._hooks[place])
        handle.hooks[handle] = hook
        return handle

    return register


def number_pair(name, value):
    return rt._size_pair(name, value)


def reset_weights(self):
    """New starting weights, in the same parameters."""
    fresh = rt._random_parameters(list(self.weight.shape), self.bias is not None, self.weight.dtype)
    for parameter, values in zip((self.weight, self.bias), fresh):
        if parameter is not None:
            parameter.data.copy_(values.detach())


def reset_scale(self):
    for name, value in (("weight", 1), ("bias", 0), ("running_mean", 0), ("running_var", 1), ("num_batches_tracked", 0)):
        tensor = getattr(self, name, None)
        if tensor is not None:
            tensor.data.fill_(value)


def random_weights(layer, shape, bias, dtype):
    weight, bias = rt._random_parameters(shape, bias, dtype or "float32")
    layer.weight = nn.Parameter(weight)
    set_optional(layer, "bias", bias)


def set_optional(layer, name, value):
    """A parameter, or None in its place."""
    if value is None:
        layer.register_parameter(name, None)
    else:
        setattr(layer, name, nn.Parameter(value))


def on_cpu(device):
    if device is not None:
        rt.device(device)


def not_supported(name, **options):
    """Fails for options that would change the result."""
    for option, (value, default) in options.items():
        if value != default:
            raise NotImplementedError(f"{name} with {option}={value!r} is not supported, only {default!r}")


class Linear(Module):
    reset_parameters = reset_weights

    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        random_weights(self, [out_features, in_features], bias, dtype)
        self.in_features, self.out_features = in_features, out_features

    def forward(self, input):
        return F.linear(input, self.weight, self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Conv2d(Module):
    reset_parameters = reset_weights

    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode="zeros",
        device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        if padding_mode not in ("zeros", "reflect", "replicate", "circular"):
            raise ValueError(f"padding_mode must be one of 'zeros', 'reflect', 'replicate', 'circular', but got padding_mode='{padding_mode}'")
        if groups <= 0:
            raise ValueError("groups must be a positive integer")
        if in_channels % groups:
            raise ValueError("in_channels must be divisible by groups")
        if out_channels % groups:
            raise ValueError("out_channels must be divisible by groups")
        self.kernel_size, self.stride = number_pair("kernel_size", kernel_size), number_pair("stride", stride)
        if isinstance(padding, str):
            if padding not in ("same", "valid"):
                raise ValueError(f"Invalid padding string {padding!r}, should be one of 'valid', 'same'")
            if padding == "same" and self.stride != (1, 1):
                raise ValueError("padding='same' is not supported for strided convolutions")
            self.padding = padding
        else:
            self.padding = number_pair("padding", padding)
        self.dilation, self.groups, self.padding_mode = number_pair("dilation", dilation), groups, padding_mode
        random_weights(self, [out_channels, in_channels // groups, *self.kernel_size], bias, dtype)
        self.in_channels, self.out_channels = in_channels, out_channels

    def padded(self, input):
        """The input with the border of another `padding_mode`, and the zeros that are left to add."""
        if self.padding_mode == "zeros":
            return input, self.padding
        sizes = []
        for index in range(len(self.kernel_size) - 1, -1, -1):
            around = self.dilation[index] * (self.kernel_size[index] - 1)
            if self.padding == "same":
                sizes += [around // 2, around - around // 2]
            else:
                sizes += [0 if self.padding == "valid" else self.padding[index]] * 2
        return F.pad(input, sizes, self.padding_mode), 0

    def forward(self, input):
        input, padding = self.padded(input)
        return F.conv2d(input, self.weight, self.bias, self.stride, padding, self.dilation, self.groups)

    def extra_repr(self):
        text = f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}"
        if self.padding != (0,) * len(self.kernel_size):
            text += f", padding={self.padding}"
        if self.dilation != (1,) * len(self.dilation):
            text += f", dilation={self.dilation}"
        if self.groups != 1:
            text += f", groups={self.groups}"
        text += "" if self.bias is not None else ", bias=False"
        return text if self.padding_mode == "zeros" else text + f", padding_mode={self.padding_mode}"


native_embedding = F.embedding


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    """The rows of `weight`. The row `padding_idx` gets no gradient."""
    not_supported("embedding", max_norm=(max_norm, None), scale_grad_by_freq=(scale_grad_by_freq, False))
    result = native_embedding(input, weight)
    if padding_idx is None:
        return result
    return rt.where((input == padding_idx % weight.shape[0]).unsqueeze(-1), result.detach(), result)


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None, *, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        if padding_idx is not None:
            if not -num_embeddings <= padding_idx < num_embeddings:
                raise AssertionError("Padding_idx must be within num_embeddings")
            padding_idx %= num_embeddings
        self.padding_idx = padding_idx
        self.weight = nn.Parameter(rt.randn(num_embeddings, embedding_dim, dtype=dtype or "float32"))
        if padding_idx is not None:
            self.weight.data[padding_idx] = 0
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim

    def forward(self, input):
        return embedding(input, self.weight, self.padding_idx)

    def reset_parameters(self):
        self.weight.data.normal_()
        if self.padding_idx is not None:
            self.weight.data[self.padding_idx] = 0

    @classmethod
    def from_pretrained(cls, embeddings, freeze=True, padding_idx=None):
        result = cls(*embeddings.shape, padding_idx, dtype=embeddings.dtype)
        result.weight = nn.Parameter(embeddings.detach(), requires_grad=not freeze)
        return result

    def extra_repr(self):
        padding = "" if self.padding_idx is None else f", padding_idx={self.padding_idx}"
        return f"{self.num_embeddings}, {self.embedding_dim}{padding}"


class LayerNorm(Module):
    reset_parameters = reset_scale

    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True, bias=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps, self.elementwise_affine = eps, elementwise_affine
        shape, dtype = self.normalized_shape, dtype or "float32"
        set_optional(self, "weight", rt.ones(shape, dtype=dtype) if elementwise_affine else None)
        set_optional(self, "bias", rt.zeros(shape, dtype=dtype) if elementwise_affine and bias else None)

    def forward(self, input):
        return F.layer_norm(input, self.normalized_shape, self.weight, self.bias, self.eps)

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class BatchNorm(Module):
    """Normalizes each channel with the mean and the variance of the batch, and in `eval` mode with the
    averages of those that it has seen."""

    reset_parameters = reset_running_stats = reset_scale

    def __init__(
        self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None,
    ):
        super().__init__()
        on_cpu(device)
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.affine, self.track_running_stats = affine, track_running_stats
        ones, zeros = (create(num_features, dtype=dtype or "float32") for create in (rt.ones, rt.zeros))
        set_optional(self, "weight", ones if affine else None)
        set_optional(self, "bias", zeros if affine else None)
        self.register_buffer("running_mean", zeros.clone() if track_running_stats else None)
        self.register_buffer("running_var", ones.clone() if track_running_stats else None)
        self.register_buffer("num_batches_tracked", rt.zeros((), dtype="int64") if track_running_stats else None)

    def forward(self, input):
        if input.ndim not in self.dimensions:
            raise ValueError(f"expected {self.expected} input (got {input.ndim}D input)")
        learn = self.training and self.track_running_stats
        momentum = 0.0 if self.momentum is None else self.momentum
        if learn and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:  # The average of everything so far.
                momentum = 1.0 / self.num_batches_tracked.item()
        mean, var = (self.running_mean, self.running_var) if learn or not self.training else (None, None)
        training = self.training or mean is None and var is None
        return F.batch_norm(input, mean, var, self.weight, self.bias, training, momentum, self.eps)

    def extra_repr(self):
        return (
            f"{self.num_features}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}, "
            f"track_running_stats={self.track_running_stats}"
        )


class BatchNorm1d(BatchNorm):
    dimensions, expected = (2, 3), "2D or 3D"


class BatchNorm2d(BatchNorm):
    dimensions, expected = (4,), "4D"


native_max_pool2d, native_avg_pool2d, native_dropout, native_gelu = F.max_pool2d, F.avg_pool2d, F.dropout, F.gelu


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    not_supported("max_pool2d", dilation=(dilation, 1), ceil_mode=(ceil_mode, False), return_indices=(return_indices, False))
    return native_max_pool2d(input, kernel_size, stride, padding)


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None):
    not_supported("avg_pool2d", ceil_mode=(ceil_mode, False), divisor_override=(divisor_override, None))
    return native_avg_pool2d(input, kernel_size, stride, padding, count_include_pad=count_include_pad)


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False):
        super().__init__()
        self.kernel_size, self.stride = kernel_size, kernel_size if stride is None else stride
        self.padding, self.dilation, self.return_indices, self.ceil_mode = padding, dilation, return_indices, ceil_mode
        not_supported("MaxPool2d", dilation=(dilation, 1), return_indices=(return_indices, False), ceil_mode=(ceil_mode, False))

    def forward(self, input):
        return native_max_pool2d(input, self.kernel_size, self.stride, self.padding)

    def extra_repr(self):
        return (
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
            f"ceil_mode={self.ceil_mode}"
        )


class AvgPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None):
        super().__init__()
        self.kernel_size, self.stride, self.padding = kernel_size, kernel_size if stride is None else stride, padding
        self.ceil_mode, self.count_include_pad, self.divisor_override = ceil_mode, count_include_pad, divisor_override
        not_supported("AvgPool2d", ceil_mode=(ceil_mode, False), divisor_override=(divisor_override, None))

    def forward(self, input):
        return native_avg_pool2d(input, self.kernel_size, self.stride, self.padding, count_include_pad=self.count_include_pad)

    def extra_repr(self):
        return f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"


class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, input):
        return F.adaptive_avg_pool2d(input, self.output_size)

    def extra_repr(self):
        return f"output_size={self.output_size}"


class Dropout(Module):
    """While training, replaces random elements by 0 and scales up the others. `inplace` is accepted, but
    the input keeps its values."""

    def __init__(self, p=0.5, inplace=False):
        super().__init__()
        native_dropout(rt.zeros(0), p, False)  # Checks the probability.
        self.p, self.inplace = p, inplace

    def forward(self, input):
        return native_dropout(input, self.p, self.training)

    def extra_repr(self):
        return f"p={self.p}, inplace={self.inplace}"


class Dropout2d(Dropout):
    """Drops whole channels."""

    def forward(self, input):
        return dropout2d(input, self.p, self.training)


class Identity(Module):
    def __init__(self, *args, **options):
        super().__init__()

    def forward(self, input):
        return input


class ModuleDict(Module):
    def __init__(self, modules=None):
        super().__init__()
        self.update(modules or {})

    def update(self, modules):
        for name, module in modules.items() if hasattr(modules, "items") else modules:
            self.add_module(name, module)

    def keys(self):
        return [name for name, _ in self.items()]

    def values(self):
        return [module for _, module in self.items()]

    def items(self):
        return list(self.named_children())

    def __getitem__(self, name):
        if name not in self:
            raise KeyError(name)
        return getattr(self, name)

    def __setitem__(self, name, module):
        self.add_module(name, module)

    def __delitem__(self, name):
        delattr(self, name)

    def __contains__(self, name):
        return name in self.keys()

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())


def layer(name, function, text="", **defaults):
    """A layer without weights that calls `function` with its settings."""

    def init(self, *args, **options):
        Module.__init__(self)
        if len(args) > len(defaults) or set(options) - set(defaults):
            raise TypeError(f"{name}() got unexpected arguments; it takes {', '.join(defaults) or 'none'}")
        settings = {**defaults, **dict(zip(defaults, args)), **options}
        for key, value in settings.items():
            if value is REQUIRED:
                raise TypeError(f"{name}() missing required argument: '{key}'")
            setattr(self, key, value)

    def forward(self, input):
        return function(input, **{key: getattr(self, key) for key in defaults if key != "inplace"})

    def extra_repr(self):
        values = {key: getattr(self, key) for key in defaults}
        shown = text.format(**values)
        return shown + (", inplace=True" if shown else "inplace=True") if values.get("inplace") else shown

    return type(name, (Module,), {"__init__": init, "forward": forward, "extra_repr": extra_repr, "__module__": "rustorch.nn"})


REQUIRED = object()


# Functions of rustorch.nn.functional. `inplace` is accepted, but the input keeps its values.


def activation(method):
    return lambda input, inplace=False: getattr(input, method)()


def softmax(input, dim=None, _stacklevel=3, dtype=None):
    if dim is None:
        raise TypeError("softmax() needs a dim")
    return input.softmax(dim, dtype)


def log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    if dim is None:
        raise TypeError("log_softmax() needs a dim")
    return input.log_softmax(dim, dtype)


def leaky_relu(input, negative_slope=0.01, inplace=False):
    if isinstance(negative_slope, rt.Tensor) and negative_slope.requires_grad:
        raise TypeError("leaky_relu(): argument 'negative_slope' must be Number, not Tensor")
    return input._leaky_relu(negative_slope)


def elu(input, alpha=1.0, inplace=False):
    # The other branch must not reach the exponential, or its infinity would spoil the gradient.
    return rt.where(input > 0, input, alpha * (input.clamp(max=0).exp() - 1))


def silu(input, inplace=False):
    return input * input.sigmoid()


def relu6(input, inplace=False):
    return hardtanh(input, 0.0, 6.0)


def hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False):
    # `clamp` also passes the gradient on at the limits.
    inside = (input > min_val) & (input < max_val)
    return rt.where(inside, input, input.detach().clamp(min_val, max_val))


def hardsigmoid(input, inplace=False):
    return hardtanh(input + 3, 0.0, 6.0) / 6


def hardswish(input, inplace=False):
    return input._hardswish()


def softplus(input, beta=1.0, threshold=20.0):
    scaled = input * beta
    return rt.where(scaled > threshold, input, (1 + scaled.clamp(max=threshold).exp()).log() / beta)


def gelu(input, approximate="none"):
    return native_gelu(input, approximate=approximate)


def dropout2d(input, p=0.5, training=True, inplace=False):
    """Drops whole channels."""
    shape = tuple(input.shape[:2]) + (1,) * (input.ndim - 2)
    return input * F.dropout(rt.ones(shape, dtype=input.dtype), p, training) if training else input


def reduced(losses, reduction):
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"{reduction} is not a valid value for reduction")
    return losses if reduction == "none" else getattr(losses, reduction)()


def class_losses(input, target, weight, ignore_index, reduction, smoothing=0.0):
    """The losses of log-probabilities for the classes in `target`."""
    dim = min(input.ndim, 2) - 1
    kept = target != ignore_index
    index = rt.where(kept, target, 0).unsqueeze(dim)
    weights = kept.to(input.dtype)
    if weight is not None:
        weights = weights * weight[index.squeeze(dim)]
    losses = -input.gather(dim, index).squeeze(dim) * weights
    if smoothing:
        spread = -input if weight is None else -input * weight.reshape((-1,) + (1,) * (input.ndim - dim - 1))
        spread = spread.sum(dim) * kept.to(input.dtype)
        losses = losses * (1 - smoothing) + spread * (smoothing / input.shape[dim])
    return losses.sum() / weights.sum() if reduction == "mean" else reduced(losses, reduction)


native_cross_entropy = F.cross_entropy
native_mse_loss = F.mse_loss


def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0):
    if not 0.0 <= label_smoothing <= 1.0:
        raise ValueError(f"label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}")
    if target.is_floating_point() and target.shape == input.shape:
        dim = min(input.ndim, 2) - 1
        classes = input.shape[dim]
        target = target * (1 - label_smoothing) + label_smoothing / classes
        losses = -(input.log_softmax(dim) * target)
        if weight is not None:
            losses = losses * weight.reshape((-1,) + (1,) * (input.ndim - dim - 1))
        losses = losses.sum(dim)
        return losses.sum() / (input.numel() / classes) if reduction == "mean" else reduced(losses, reduction)
    if weight is None and label_smoothing == 0:
        return native_cross_entropy(input, target, ignore_index=ignore_index, reduction=reduction)
    native_cross_entropy(input.detach(), target, ignore_index=ignore_index, reduction="none")  # Checks the arguments.
    return class_losses(input.log_softmax(min(input.ndim, 2) - 1), target, weight, ignore_index, reduction, label_smoothing)


def nll_loss(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
    return class_losses(input, target, weight, ignore_index, reduction)


def mse_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    return native_mse_loss(input, target, reduction=reduction)


def l1_loss(input, target, size_average=None, reduce=None, reduction="mean"):
    return reduced((input - target).abs(), reduction)


def huber_loss(input, target, reduction="mean", delta=1.0):
    distance = (input - target).abs()
    return reduced(rt.where(distance < delta, 0.5 * distance.square(), delta * (distance - 0.5 * delta)), reduction)


def smooth_l1_loss(input, target, size_average=None, reduce=None, reduction="mean", beta=1.0):
    return huber_loss(input, target, reduction, beta) / beta if beta else l1_loss(input, target, reduction=reduction)


def same_size(input, target):
    if input.shape != target.shape:
        raise ValueError(f"Target size ({target.shape}) must be the same as input size ({input.shape})")


def binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None, reduction="mean"):
    same_size(input, target)
    if input.numel() and not bool(((input >= 0) & (input <= 1)).all()):
        raise RuntimeError("all elements of input should be between 0 and 1")
    losses = -(target * input.log().clamp(min=-100) + (1 - target) * (1 - input).log().clamp(min=-100))
    return reduced(losses if weight is None else losses * weight, reduction)


def binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None, reduction="mean", pos_weight=None):
    same_size(input, target)
    # log(1 + exp(-input)) without an infinity.
    smallest = (-input).clamp(min=0).detach()
    log = smallest + ((-smallest).exp() + (-input - smallest).exp()).log()
    factor = 1 if pos_weight is None else 1 + (pos_weight - 1) * target
    losses = (1 - target) * input + factor * log
    return reduced(losses if weight is None else losses * weight, reduction)


def one_hot(tensor, num_classes=-1):
    if tensor.dtype != "int64":
        raise RuntimeError("one_hot is only applicable to index tensor of type LongTensor.")
    if num_classes == -1:
        num_classes = int(tensor.max()) + 1
    if tensor.numel() and not 0 <= int(tensor.min()) <= int(tensor.max()) < num_classes:
        raise RuntimeError("Class values must be non-negative and smaller than num_classes.")
    return (tensor.unsqueeze(-1) == rt.arange(num_classes)).long()


def normalize(input, p=2.0, dim=1, eps=1e-12):
    return input / input.norm(p, dim, True).clamp(min=eps)


def pad(input, pad, mode="constant", value=None):
    if mode != "constant":
        raise NotImplementedError(f"pad with mode='{mode}' is not supported, only 'constant'")
    if len(pad) % 2 or len(pad) > 2 * input.ndim:
        raise RuntimeError("Padding length must be divisible by 2 and at most twice the number of dimensions of the input")
    for index in range(len(pad) // 2):
        dim, (before, after) = input.ndim - 1 - index, pad[2 * index : 2 * index + 2]
        size = input.shape[dim]
        kept = (slice(None),) * dim + (slice(max(0, -before), size - max(0, -after)),)
        parts = [input[kept]]
        for count, place in ((before, 0), (after, len(parts))):
            if count > 0:
                shape = list(input.shape)
                shape[dim] = count
                parts.insert(place if place == 0 else len(parts), full(tuple(shape), value or 0, dtype=input.dtype))
        input = rt.cat(parts, dim) if len(parts) > 1 else parts[0]
    return input


class Loss(Module):
    """The base of the losses: a function with settings."""

    names = ()

    def __init__(self, weight=None, reduction="mean", **settings):
        super().__init__()
        self.register_buffer("weight", weight)
        self.reduction = reduction
        for name, value in settings.items():
            setattr(self, name, value)

    def forward(self, input, target):
        options = {name: getattr(self, name) for name in self.names}
        return type(self).function(input, target, reduction=self.reduction, **options)


def loss(name, function, names=(), init=None):
    fields = {"names": names, "function": staticmethod(function), "__module__": "rustorch.nn"}
    if init is None:

        def init(self, size_average=None, reduce=None, reduction="mean"):
            Loss.__init__(self, None, reduction)

    return type(name, (Loss,), {**fields, "__init__": init})


def init_cross_entropy(self, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0):
    Loss.__init__(self, weight, reduction, ignore_index=ignore_index, label_smoothing=label_smoothing)


def init_nll(self, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
    Loss.__init__(self, weight, reduction, ignore_index=ignore_index)


def init_bce(self, weight=None, size_average=None, reduce=None, reduction="mean"):
    Loss.__init__(self, weight, reduction)


def init_bce_logits(self, weight=None, size_average=None, reduce=None, reduction="mean", pos_weight=None):
    Loss.__init__(self, weight, reduction)
    self.register_buffer("pos_weight", pos_weight)


def init_smooth(self, size_average=None, reduce=None, reduction="mean", beta=1.0):
    Loss.__init__(self, None, reduction, beta=beta)


def init_huber(self, reduction="mean", delta=1.0):
    Loss.__init__(self, None, reduction, delta=delta)


def clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    parameters = [parameters] if isinstance(parameters, Tensor) else list(parameters)
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return tensor(0.0)
    total = rt.stack([gradient.norm(norm_type) for gradient in gradients]).norm(norm_type)
    if error_if_nonfinite and not bool(total.isfinite()):
        raise RuntimeError(f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, so it cannot be clipped")
    factor = (max_norm / (total + 1e-6)).clamp(max=1.0)
    with no_grad():
        for gradient in gradients:
            gradient.mul_(factor.to(gradient.dtype))
    return total


def clip_grad_value_(parameters, clip_value, foreach=None):
    for parameter in [parameters] if isinstance(parameters, Tensor) else parameters:
        if parameter.grad is not None:
            parameter.grad.clamp_(-clip_value, clip_value)


def parameters_to_vector(parameters):
    return rt.cat([parameter.reshape(-1) for parameter in parameters])


def vector_to_parameters(vec, parameters):
    start = 0
    for parameter in parameters:
        parameter.data.copy_(vec.detach()[start : start + parameter.numel()].reshape(*parameter.shape))
        start += parameter.numel()


def install():
    install_module()
    functions = {
        "relu": activation("relu"), "sigmoid": activation("sigmoid"), "tanh": activation("tanh"), "softmax": softmax, "log_softmax": log_softmax,
        "leaky_relu": leaky_relu, "elu": elu, "silu": silu, "relu6": relu6, "hardtanh": hardtanh, "hardsigmoid": hardsigmoid, "hardswish": hardswish,
        "softplus": softplus, "dropout2d": dropout2d, "cross_entropy": cross_entropy, "nll_loss": nll_loss, "mse_loss": mse_loss, "l1_loss": l1_loss,
        "max_pool2d": max_pool2d, "avg_pool2d": avg_pool2d, "huber_loss": huber_loss, "smooth_l1_loss": smooth_l1_loss, "binary_cross_entropy": binary_cross_entropy, "one_hot": one_hot,
        "binary_cross_entropy_with_logits": binary_cross_entropy_with_logits, "normalize": normalize, "pad": pad,
    }
    for name, function in functions.items():
        function.__name__ = name
        setattr(F, name, function)

    classes = [
        Linear, Conv2d, Embedding, LayerNorm, BatchNorm1d, BatchNorm2d, MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, Dropout, Dropout2d,
        Identity, ModuleDict, layer("ReLU", lambda input: input.relu(), inplace=False), layer("Sigmoid", lambda input: input.sigmoid()),
        layer("Tanh", lambda input: input.tanh()), layer("GELU", gelu, "approximate={approximate!r}", approximate="none"),
        layer("Softmax", softmax, "dim={dim}", dim=REQUIRED), layer("LogSoftmax", log_softmax, "dim={dim}", dim=REQUIRED),
        layer("Flatten", lambda input, start_dim, end_dim: input.flatten(start_dim, end_dim), "start_dim={start_dim}, end_dim={end_dim}", start_dim=1, end_dim=-1),
        layer("LeakyReLU", leaky_relu, "negative_slope={negative_slope}", negative_slope=0.01, inplace=False),
        layer("ELU", elu, "alpha={alpha}", alpha=1.0, inplace=False), layer("SiLU", silu, inplace=False), layer("ReLU6", relu6, inplace=False),
        layer("Hardswish", hardswish, inplace=False), layer("Hardsigmoid", hardsigmoid, inplace=False),
        layer("Softplus", softplus, "beta={beta}, threshold={threshold}", beta=1.0, threshold=20.0),
        layer("Hardtanh", hardtanh, "min_val={min_val}, max_val={max_val}", min_val=-1.0, max_val=1.0, inplace=False),
        layer("ZeroPad2d", lambda input, padding: pad(input, (padding,) * 4 if isinstance(padding, int) else padding), "{padding}", padding=REQUIRED),
        loss("CrossEntropyLoss", cross_entropy, ("weight", "ignore_index", "label_smoothing"), init_cross_entropy),
        loss("NLLLoss", nll_loss, ("weight", "ignore_index"), init_nll), loss("MSELoss", mse_loss), loss("L1Loss", l1_loss),
        loss("BCELoss", binary_cross_entropy, ("weight",), init_bce),
        loss("BCEWithLogitsLoss", binary_cross_entropy_with_logits, ("weight", "pos_weight"), init_bce_logits),
        loss("SmoothL1Loss", smooth_l1_loss, ("beta",), init_smooth), loss("HuberLoss", huber_loss, ("delta",), init_huber),
    ]
    for kind in classes:
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
    F.embedding = embedding
    submodule(
        "nn.utils", clip_grad_norm_=clip_grad_norm_, clip_grad_norm=clip_grad_norm_, clip_grad_value_=clip_grad_value_,
        parameters_to_vector=parameters_to_vector, vector_to_parameters=vector_to_parameters,
    )
    init_names = """calculate_gain uniform_ normal_ constant_ zeros_ ones_ xavier_uniform_ xavier_normal_ kaiming_uniform_ kaiming_normal_
    trunc_normal_ eye_ dirac_"""
    submodule("nn.init", **{name: globals()["init_" + name] for name in init_names.split()})
    submodule("nn.parameter", Parameter=nn.Parameter)


# rustorch.nn.init


def fans(tensor):
    if tensor.ndim < 2:
        raise ValueError("Fan in and fan out can not be computed for tensor with fewer than 2 dimensions")
    area = math.prod(tensor.shape[2:])
    return tensor.shape[1] * area, tensor.shape[0] * area


def in_place(fill):
    @functools.wraps(fill)
    def run(tensor, *args, generator=None, **options):
        if args and isinstance(args[-1], rt.Generator):
            *args, generator = args
        with no_grad():
            drawn(generator, fill, tensor, *args, **options)
        return tensor

    return run


def init_calculate_gain(nonlinearity, param=None):
    if nonlinearity in ("linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d", "sigmoid"):
        return 1
    if nonlinearity == "leaky_relu":
        return math.sqrt(2.0 / (1 + (0.01 if param is None else param) ** 2))
    gains = {"tanh": 5.0 / 3, "relu": math.sqrt(2.0), "selu": 3.0 / 4}
    if nonlinearity not in gains:
        raise ValueError(f"Unsupported nonlinearity {nonlinearity}")
    return gains[nonlinearity]


def kaiming_std(tensor, a, mode, nonlinearity):
    if mode not in ("fan_in", "fan_out"):
        raise ValueError(f"Mode {mode} not supported, please use one of ['fan_in', 'fan_out']")
    return init_calculate_gain(nonlinearity, a) / math.sqrt(fans(tensor)[mode == "fan_out"])


init_uniform_ = in_place(lambda tensor, a=0.0, b=1.0: tensor.uniform_(a, b))
init_normal_ = in_place(lambda tensor, mean=0.0, std=1.0: tensor.normal_(mean, std))
init_constant_ = in_place(lambda tensor, val: tensor.fill_(val))
init_zeros_ = in_place(lambda tensor: tensor.fill_(0))
init_ones_ = in_place(lambda tensor: tensor.fill_(1))


@in_place
def init_xavier_uniform_(tensor, gain=1.0):
    bound = math.sqrt(3.0) * gain * math.sqrt(2.0 / sum(fans(tensor)))
    tensor.uniform_(-bound, bound)


@in_place
def init_xavier_normal_(tensor, gain=1.0):
    tensor.normal_(0.0, gain * math.sqrt(2.0 / sum(fans(tensor))))


@in_place
def init_kaiming_uniform_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu"):
    bound = math.sqrt(3.0) * kaiming_std(tensor, a, mode, nonlinearity)
    tensor.uniform_(-bound, bound)


@in_place
def init_kaiming_normal_(tensor, a=0, mode="fan_in", nonlinearity="leaky_relu"):
    tensor.normal_(0.0, kaiming_std(tensor, a, mode, nonlinearity))


@in_place
def init_trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None):
    """Normal numbers between `a` and `b`, but not the same ones as in PyTorch."""
    if not a < b or b < mean - 4 * std or a > mean + 4 * std:
        raise ValueError(f"trunc_normal_ needs a < b close to the mean, but got a={a}, b={b}, mean={mean}, std={std}")
    tensor.normal_(mean, std)
    while bool((outside := (tensor < a) | (tensor > b)).any()):
        tensor.copy_(rt.where(outside, rt.randn_like(tensor) * std + mean, tensor))


@in_place
def init_eye_(tensor):
    if tensor.ndim != 2:
        raise ValueError("Only tensors with 2 dimensions are supported")
    tensor.copy_(rt.eye(*tensor.shape, dtype=tensor.dtype))


@in_place
def init_dirac_(tensor, groups=1):
    """Filters that pass the channels on."""
    if tensor.ndim not in (3, 4, 5) or tensor.shape[0] % groups:
        raise ValueError("Only tensors with 3, 4, or 5 dimensions are supported, and dim 0 must be divisible by groups")
    tensor.fill_(0)
    each = tensor.shape[0] // groups
    for group in range(groups):
        for channel in range(min(each, tensor.shape[1])):
            tensor[(group * each + channel, channel, *(size // 2 for size in tensor.shape[2:]))] = 1
