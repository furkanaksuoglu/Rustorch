"""The rest of the layers and losses of `rustorch.nn`."""

import functools
import inspect
import math
from collections import namedtuple

import rustorch._native as rt
from rustorch import _functional as functional
from rustorch._blocks import BatchNorm3d, ConvTranspose1d, ConvTranspose2d, InstanceNorm1d, InstanceNorm2d, binary_losses, padding_layer, pool_layer
from rustorch._layers import (
    REQUIRED, BatchNorm, BatchNorm1d, BatchNorm2d, Conv2d, Dropout, Embedding, Linear, Loss, Module, layer, loss, on_cpu, random_weights, set_optional, several,
)
from rustorch._operations import derived
from rustorch._tensors import Tensor, full

nn = rt.nn
F = nn.functional


# Parameters without a shape


class Uninitialized:
    """A parameter or buffer whose shape is not known yet."""

    __slots__ = ()

    def materialize(self, shape, device=None, dtype=None):
        """Gives it a shape, without useful values."""
        on_cpu(device)
        self._become(rt.zeros(tuple(shape), dtype=dtype or self.dtype))
        self.__class__ = nn.Parameter if isinstance(self, nn.Parameter) else Tensor

    @property
    def shape(self):
        raise RuntimeError("Can't access the shape of an uninitialized parameter or buffer. Call `forward` to initialize the parameters before accessing their attributes.")

    def __repr__(self):
        return f"<{type(self).__name__}>"

    def __reduce__(self):
        return type(self), (self.requires_grad, None, str(self.dtype))

    def __deepcopy__(self, memo):
        return memo.setdefault(id(self), type(self)(self.requires_grad, None, self.dtype))


class UninitializedParameter(Uninitialized, nn.Parameter):
    __slots__ = ()

    def __new__(cls, requires_grad=True, device=None, dtype=None):
        on_cpu(device)
        return nn.Parameter.__new__(cls, rt.zeros(0, dtype=dtype or rt.get_default_dtype()), requires_grad)


class UninitializedBuffer(Uninitialized, Tensor):
    __slots__ = ()

    def __new__(cls, requires_grad=False, device=None, dtype=None, persistent=True):
        on_cpu(device)
        result = Tensor.__new__(cls, [])
        result._become(rt.zeros(0, dtype=dtype or rt.get_default_dtype()))
        result.persistent, result._is_buffer = persistent, True
        return result


# What works without a shape.
ALLOWED = """copy_ is_complex is_floating_point float double long bool half cpu to detach detach_ requires_grad_ get_device zero_ share_memory_ element_size
is_inference is_pinned __hash__ __repr__ __str__ __format__ __dir__ __getstate__ __eq__ __ne__""".split()


def refused(name):
    def method(self, *args, **options):
        raise ValueError(
            f"Attempted to use an uninitialized parameter in {name}(). This error happens when you are using a `LazyModule` or explicitly "
            "manipulating uninitialized parameters. Call `forward` first."
        )

    return method


def refuse_uninitialized():
    """Everything else that tensors can do is an error. Runs when they have all their methods."""
    for name in dir(Tensor):
        known = name in ALLOWED or name in vars(Uninitialized) or name in dir(object) or name.startswith("_") and not name.startswith("__")
        if not known and name not in ("__class_getitem__", "__dict__", "__weakref__") and callable(getattr(Tensor, name)):
            setattr(Uninitialized, name, refused(name))


def is_lazy(param):
    return isinstance(param, Uninitialized)


class BufferType(type):
    def __instancecheck__(cls, instance):
        return isinstance(instance, Tensor) and getattr(instance, "_is_buffer", False)


class Buffer(metaclass=BufferType):
    """A tensor that becomes a buffer when it is assigned to a module."""

    def __new__(cls, data=None, *, persistent=True):
        result = rt.zeros(0) if data is None else data.detach().requires_grad_(data.requires_grad)
        result.persistent, result._is_buffer = persistent, True
        return result


class LazyModuleMixin:
    """A layer that learns the number of its inputs from the first one."""

    cls_to_become = None

    def __init__(self, *args, **options):
        random = rt.get_rng_state()
        super().__init__(*args, **options)
        rt.set_rng_state(random)  # The real weights come later.
        self._first = self.register_forward_pre_hook(LazyModuleMixin.prepare, with_kwargs=True)

    @staticmethod
    def prepare(module, args, options):
        module.initialize_parameters(*args, **options)
        if module.has_uninitialized_params():
            raise RuntimeError(f"module {type(module).__name__} has not been fully initialized")
        module._first.remove()
        del module._first
        if module.cls_to_become is not None:
            module.__class__ = module.cls_to_become

    def initialize_parameters(self, *args, **options):
        raise NotImplementedError(f"initialize_parameters is not implemented for {type(self).__name__}")

    def has_uninitialized_params(self):
        return any(is_lazy(value) for value in (*self._parameters.values(), *self._buffers.values()))

    def forget(self, *names, dtype=None):
        """Takes the shape away from these parameters and buffers, if they exist."""
        for name in names:
            old = getattr(self, name)
            if old is not None:
                kind = UninitializedParameter if isinstance(old, nn.Parameter) else UninitializedBuffer
                setattr(self, name, kind(dtype=dtype or rt.get_default_dtype()))

    def reset_parameters(self):
        if not self.has_uninitialized_params():
            super().reset_parameters()


class LazyLinear(LazyModuleMixin, Linear):
    cls_to_become = Linear

    def __init__(self, out_features, bias=True, device=None, dtype=None):
        super().__init__(1, 1, bias, device, dtype)
        self.in_features, self.out_features = 0, out_features
        self.forget("weight", "bias", dtype=dtype)

    def initialize_parameters(self, input):
        if self.has_uninitialized_params():
            self.in_features = input.shape[-1]
            self.weight.materialize((self.out_features, self.in_features))
            if self.bias is not None:
                self.bias.materialize((self.out_features,))
            self.reset_parameters()
        elif not self.in_features:  # `load_state_dict` has brought the weights.
            if input.shape[-1] != self.weight.shape[-1]:
                raise AssertionError(f"The in_features inferred from input: {input.shape[-1]} is not equal to in_features from self.weight: {self.weight.shape[-1]}")
            self.in_features = input.shape[-1]


def lazy_convolution(name, base, dims, transposed):
    """`LazyConv1d` and its relatives."""

    def init(self, out_channels, kernel_size, *args, **options):
        groups = args[4 if transposed else 3] if len(args) > (4 if transposed else 3) else options.get("groups", 1)
        LazyModuleMixin.__init__(self, groups, out_channels, kernel_size, *args, **options)
        self.in_channels = 0
        self.forget("weight", "bias", dtype=self.weight.dtype)

    def initialize_parameters(self, input, *others, **options):
        if not self.has_uninitialized_params():
            return
        if input.ndim not in (dims + 1, dims + 2):
            raise RuntimeError(f"Expected {dims + 1}D (unbatched) or {dims + 2}D (batched) input to {type(self).__name__}, but got input of size: {list(input.shape)}")
        self.in_channels = input.shape[-dims - 1]
        if self.in_channels % self.groups:
            raise ValueError("in_channels must be divisible by groups")
        ends = (self.in_channels, self.out_channels // self.groups) if transposed else (self.out_channels, self.in_channels // self.groups)
        self.weight.materialize((*ends, *self.kernel_size))
        if self.bias is not None:
            self.bias.materialize((self.out_channels,))
        self.reset_parameters()

    return type(name, (LazyModuleMixin, base), {"__init__": init, "initialize_parameters": initialize_parameters, "cls_to_become": base})


def lazy_normalization(name, base):
    def init(self, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None):
        LazyModuleMixin.__init__(self, 0, eps, momentum, affine, track_running_stats, device, dtype)
        self.forget("weight", "bias", "running_mean", "running_var", dtype=dtype)

    def initialize_parameters(self, input):
        if self.has_uninitialized_params():
            self.num_features = input.shape[1]
            for value in (self.weight, self.bias, self.running_mean, self.running_var):
                if value is not None:
                    value.materialize((self.num_features,))
            self.reset_parameters()

    return type(name, (LazyModuleMixin, base), {"__init__": init, "initialize_parameters": initialize_parameters, "cls_to_become": base})


# Layers with weights


class Conv3d(Conv2d):
    dims = 3

    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, padding_mode="zeros",
        device=None, dtype=None,
    ):
        settings = {"stride": stride, "padding": padding, "dilation": dilation}
        settings = {name: value if isinstance(value, str) else several(name, value, 3) for name, value in settings.items()}
        # The checks of `Conv2d`, for a filter of one pixel.
        step = 2 if padding == "same" and settings["stride"] != (1, 1, 1) else 1
        random = rt.get_rng_state()
        super().__init__(in_channels, out_channels, 1, step, padding if isinstance(padding, str) else 0, 1, groups, bias, padding_mode, device, dtype)
        rt.set_rng_state(random)  # The weights of that filter do not count.
        self.kernel_size = several("kernel_size", kernel_size, 3)
        self.stride, self.padding, self.dilation = settings.values()
        random_weights(self, [out_channels, in_channels // groups, *self.kernel_size], bias, dtype)

    def forward(self, input):
        input, padding = self.padded(input)
        return functional.conv3d(input, self.weight, self.bias, self.stride, padding, self.dilation, self.groups)


class ConvTranspose3d(ConvTranspose2d):
    dims = 3


class Bilinear(Module):
    def __init__(self, in1_features, in2_features, out_features, bias=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        if in1_features <= 0:
            raise ValueError(f"in1_features must be > 0, but got {in1_features}")
        self.in1_features, self.in2_features, self.out_features = in1_features, in2_features, out_features
        self.weight = nn.Parameter(rt.zeros(out_features, in1_features, in2_features, dtype=dtype or rt.get_default_dtype()))
        set_optional(self, "bias", rt.zeros(out_features, dtype=dtype or rt.get_default_dtype()) if bias else None)
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.in1_features)
        for parameter in self.parameters():
            parameter.data.uniform_(-bound, bound)

    def forward(self, input1, input2):
        return functional.bilinear(input1, input2, self.weight, self.bias)

    def extra_repr(self):
        return f"in1_features={self.in1_features}, in2_features={self.in2_features}, out_features={self.out_features}, bias={self.bias is not None}"


class EmbeddingBag(Embedding):
    """`Embedding`, and then the sum, the average or the largest of each bag."""

    def __init__(
        self, num_embeddings, embedding_dim, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, mode="mean", sparse=False, _weight=None,
        include_last_offset=False, padding_idx=None, device=None, dtype=None,
    ):
        super().__init__(num_embeddings, embedding_dim, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse, _weight, device=device, dtype=dtype)
        self.mode, self.include_last_offset = mode, include_last_offset

    def forward(self, input, offsets=None, per_sample_weights=None):
        return functional.embedding_bag(
            input, self.weight, offsets, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.mode, self.sparse, per_sample_weights,
            self.include_last_offset, self.padding_idx,
        )

    @classmethod
    def from_pretrained(
        cls, embeddings, freeze=True, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, mode="mean", sparse=False, include_last_offset=False,
        padding_idx=None,
    ):
        result = cls(*embeddings.shape, max_norm, norm_type, scale_grad_by_freq, mode, sparse, embeddings, include_last_offset, padding_idx)
        result.weight.requires_grad = not freeze
        return result

    def extra_repr(self):
        text = f"{self.num_embeddings}, {self.embedding_dim}"
        for name, usual in (("max_norm", None), ("norm_type", 2), ("scale_grad_by_freq", False), ("mode", None), ("padding_idx", None)):
            if getattr(self, name) != usual:
                text += f", {name}={getattr(self, name)!r}"
        return text


class RMSNorm(Module):
    def __init__(self, normalized_shape, eps=None, elementwise_affine=True, device=None, dtype=None):
        super().__init__()
        on_cpu(device)
        self.normalized_shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        self.eps, self.elementwise_affine = eps, elementwise_affine
        set_optional(self, "weight", rt.ones(self.normalized_shape, dtype=dtype or rt.get_default_dtype()) if elementwise_affine else None)

    def reset_parameters(self):
        if self.elementwise_affine:
            self.weight.data.fill_(1)

    def forward(self, x):
        return functional.rms_norm(x, self.normalized_shape, self.weight, self.eps)

    def extra_repr(self):
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class InstanceNorm3d(InstanceNorm2d):
    dimensions, expected = (4, 5), "4D or 5D"


class SyncBatchNorm(BatchNorm):
    """`BatchNorm` for inputs of any size. With several computers, PyTorch also shares the statistics between them."""

    dimensions, expected = range(2, 65), "at least 2D"

    def __init__(
        self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, process_group=None, device=None, dtype=None,
    ):
        super().__init__(num_features, eps, momentum, affine, track_running_stats, device, dtype)
        self.process_group = process_group

    @classmethod
    def convert_sync_batchnorm(cls, module, process_group=None):
        """Replaces every `BatchNorm` in the module."""
        result = module
        if isinstance(module, BatchNorm) and not isinstance(module, (SyncBatchNorm, InstanceNorm2d)):
            result = cls(module.num_features, module.eps, module.momentum, module.affine, module.track_running_stats, process_group)
            for name in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                setattr(result, name, getattr(module, name))
            result.training = module.training
        for name, child in list(module.named_children()):
            result.add_module(name, cls.convert_sync_batchnorm(child, process_group))
        return result


def sum_of_channels(images, before, after):
    """For each channel, the sum of itself and its neighbours."""
    width = before + after + 1
    padded = functional.constant_pad(images.flatten(2).unsqueeze(1), (0, 0, before, after))
    return functional.native_avg_pool2d(padded, (width, 1), 1).reshape(tuple(images.shape)) * width


class CrossMapLRN2d(Module):
    """`LocalResponseNorm` as in Caffe."""

    def __init__(self, size, alpha=1e-4, beta=0.75, k=1):
        super().__init__()
        self.size, self.alpha, self.beta, self.k = size, alpha, beta, k

    def forward(self, input):
        if input.ndim != 4:
            raise ValueError(f"CrossMapLRN2d: Expected input to be 4D, got {input.ndim}D instead.")
        half, factor, x = (self.size - 1) // 2, self.alpha / self.size, input.detach()
        sums = sum_of_channels(x.square(), half, half)
        if input.shape[1] > half + 1:
            sums[:, half + 1 :] += x[:, :1].square()  # PyTorch never takes the first channel out of the sum again.
        scale = sums * factor + self.k
        result = x * scale**-self.beta
        if not input.requires_grad:
            return result

        def backward(gradient, result, x):
            # In the gradient of PyTorch, the window begins at another channel.
            after = int(self.size - (self.size - 1) / 2)
            others = sum_of_channels((gradient * result / scale).detach(), after, self.size - 1 - after)
            found = gradient.detach() * scale**-self.beta - 2 * x.detach() * factor * self.beta * others
            # PyTorch has no second derivative either.
            return [found._without_derivative([gradient, x], "CrossMapLRN2d")]

        return derived("CrossMapLRN2d", lambda _: result, result, [input], backward)

    def extra_repr(self):
        return f"{self.size}, alpha={self.alpha}, beta={self.beta}, k={self.k}"


Predictions = namedtuple("_ASMoutput", ("output", "loss"))


class AdaptiveLogSoftmaxWithLoss(Module):
    """The probabilities of very many classes. Rare ones share a few outputs and have smaller layers."""

    def __init__(self, in_features, n_classes, cutoffs, div_value=4.0, head_bias=False, device=None, dtype=None):
        super().__init__()
        cutoffs = list(cutoffs)
        if not cutoffs:
            raise ValueError("cutoffs should be a sequence of length larger than 0")
        if cutoffs != sorted(set(cutoffs)) or cutoffs[0] <= 0 or cutoffs[-1] > n_classes - 1 or any(int(cut) != cut for cut in cutoffs):
            raise ValueError(
                "cutoffs should be a sequence of unique, positive integers sorted in an increasing order, where each value is between 1 and n_classes-1"
            )
        self.in_features, self.n_classes, self.cutoffs = in_features, n_classes, [*cutoffs, n_classes]
        self.div_value, self.head_bias = div_value, head_bias
        self.shortlist_size, self.n_clusters = cutoffs[0], len(cutoffs)
        self.head_size = self.shortlist_size + self.n_clusters
        self.head, self.tail = nn.Linear(in_features, self.head_size, head_bias, device, dtype), nn.ModuleList()
        for index, (start, end) in enumerate(zip(self.cutoffs, self.cutoffs[1:])):
            hidden = int(in_features // div_value ** (index + 1))
            self.tail.append(nn.Sequential(nn.Linear(in_features, hidden, False, device, dtype), nn.Linear(hidden, end - start, False, device, dtype)))

    def reset_parameters(self):
        for part in (self.head, *(part for pair in self.tail for part in pair)):
            part.reset_parameters()

    def forward(self, input_, target_):
        if target_.ndim > 1:
            raise RuntimeError("0D or 1D target tensor expected, multi-target not supported")
        if input_.ndim != target_.ndim + 1 or target_.ndim and input_.shape[0] != target_.shape[0]:
            raise RuntimeError(f"Input and target should have the same size in the batch dimension, but got {list(input_.shape)} and {list(target_.shape)}")
        single = target_.ndim == 0
        input, target = (input_.unsqueeze(0), target_.unsqueeze(0)) if single else (input_, target_)
        if target.numel() and not 0 <= int(target.min()) <= int(target.max()) < self.n_classes:
            raise RuntimeError(f"Target values should be in [0, {self.n_classes - 1}], but values in range [{target.min().item()}, {target.max().item()}] were found. ")
        output, places = input.new_zeros(target.shape[0]), target
        for index, (start, end) in enumerate(zip(self.cutoffs, self.cutoffs[1:])):
            inside = (target >= start) & (target < end)
            rows = inside.nonzero().squeeze(1)
            if rows.numel():
                scores = self.tail[index](input[rows]).log_softmax(1)
                output = output.index_add(0, rows, scores.gather(1, (target[rows] - start).unsqueeze(1)).squeeze(1))
                places = places.masked_fill(inside, self.shortlist_size + index)
        output = output + self.head(input).log_softmax(1).gather(1, places.unsqueeze(1)).squeeze(1)
        loss = -output.mean()
        return Predictions(output.squeeze(0) if single else output, loss)

    def log_prob(self, input):
        head = self.head(input).log_softmax(1)
        parts = [head[:, : self.shortlist_size]]
        parts += [part(input).log_softmax(1) + head[:, self.shortlist_size + index].unsqueeze(1) for index, part in enumerate(self.tail)]
        return rt.cat(parts, 1)

    def predict(self, input):
        # Without gradients, because the result is only a position.
        return self.log_prob(input).detach().argmax(1)


# Layers without weights


class RReLU(Module):
    def __init__(self, lower=1.0 / 8, upper=1.0 / 3, inplace=False):
        super().__init__()
        self.lower, self.upper, self.inplace = lower, upper, inplace

    def forward(self, input):
        return functional.rrelu(input, self.lower, self.upper, self.training)

    def extra_repr(self):
        return f"lower={self.lower}, upper={self.upper}" + (", inplace=True" if self.inplace else "")


class AlphaDropout(Dropout):
    def forward(self, input):
        return functional.alpha_dropout(input, self.p, self.training)


class FeatureAlphaDropout(Dropout):
    def forward(self, input):
        return functional.feature_alpha_dropout(input, self.p, self.training)


def unpool_layer(dims):
    def init(self, kernel_size, stride=None, padding=0):
        Module.__init__(self)
        self.kernel_size, self.padding = several("kernel_size", kernel_size, dims), several("padding", padding, dims)
        self.stride = self.kernel_size if stride is None else several("stride", stride, dims)

    def forward(self, input, indices, output_size=None):
        return getattr(F, f"max_unpool{dims}d")(input, indices, self.kernel_size, self.stride, self.padding, output_size)

    text = lambda self: f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}"  # noqa: E731
    return type(f"MaxUnpool{dims}d", (Module,), {"__init__": init, "forward": forward, "extra_repr": text})


def fractional_layer(dims):
    def init(self, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None):
        Module.__init__(self)
        self.kernel_size, self.return_indices = several("kernel_size", kernel_size, dims), return_indices
        self.register_buffer("_random_samples", _random_samples)
        self.output_size = None if output_size is None else several("output_size", output_size, dims)
        self.output_ratio = None if output_ratio is None else several("output_ratio", output_ratio, dims)
        if output_size is None and output_ratio is None:
            raise ValueError(f"FractionalMaxPool{dims}d requires specifying either an output size, or a pooling ratio")
        if output_size is not None and output_ratio is not None:
            raise ValueError("only one of output_size and output_ratio may be specified")
        if output_ratio is not None and not all(0 < ratio < 1 for ratio in self.output_ratio):
            raise ValueError(f"output_ratio must be between 0 and 1 (got {output_ratio})")

    def forward(self, input):
        pool = getattr(F, f"fractional_max_pool{dims}d")
        return pool(input, self.kernel_size, self.output_size, self.output_ratio, self.return_indices, self._random_samples)

    return type(f"FractionalMaxPool{dims}d", (Module,), {"__init__": init, "forward": forward})


# Losses


def init_multi_margin(self, p=1, margin=1.0, weight=None, size_average=None, reduce=None, reduction="mean"):
    if p not in (1, 2):
        raise ValueError("only p == 1 and p == 2 supported")
    if weight is not None and weight.ndim != 1:
        raise ValueError(f"MultiMarginLoss: expected weight to be None or 1D tensor, got {weight.ndim}D instead")
    Loss.__init__(self, weight, reduction, p=p, margin=margin)


def init_weighted(self, weight=None, size_average=None, reduce=None, reduction="mean"):
    Loss.__init__(self, weight, reduction)


class TripletMarginWithDistanceLoss(Module):
    def __init__(self, *, distance_function=None, margin=1.0, swap=False, reduction="mean"):
        super().__init__()
        if margin <= 0:
            raise ValueError(f"TripletMarginWithDistanceLoss: expected margin to be greater than 0, got {margin} instead")
        self.distance_function = nn.PairwiseDistance() if distance_function is None else distance_function
        self.margin, self.swap, self.reduction = margin, swap, reduction

    def forward(self, anchor, positive, negative):
        settings = {"distance_function": self.distance_function, "margin": self.margin, "swap": self.swap, "reduction": self.reduction}
        return functional.triplet_margin_with_distance_loss(anchor, positive, negative, **settings)


class GaussianNLLLoss(Module):
    def __init__(self, *, full=False, eps=1e-6, reduction="mean"):
        super().__init__()
        self.full, self.eps, self.reduction = full, eps, reduction

    def forward(self, input, target, var):
        return functional.gaussian_nll_loss(input, target, var, self.full, self.eps, self.reduction)


def legacy(function):
    """Also understands the old options `size_average` and `reduce`."""
    signature = inspect.signature(function)
    place = list(signature.parameters).index("size_average") if "size_average" in signature.parameters else math.inf

    @functools.wraps(function)
    def call(*args, **options):
        if len(args) > place:
            args, options = (), signature.bind(*args, **options).arguments
        average, reduce = options.get("size_average"), options.get("reduce")
        if average is not None or reduce is not None:
            options["reduction"] = "none" if reduce is False else "sum" if average is False else "mean"
        return function(*args, **options)

    return call


OLD_LOSSES = """binary_cross_entropy binary_cross_entropy_with_logits cosine_embedding_loss cross_entropy hinge_embedding_loss kl_div l1_loss
margin_ranking_loss mse_loss multi_margin_loss multilabel_margin_loss multilabel_soft_margin_loss nll_loss poisson_nll_loss smooth_l1_loss
soft_margin_loss triplet_margin_loss"""


def install():
    for name in OLD_LOSSES.split():
        setattr(F, name, legacy(getattr(F, name)))
    kinds = [
        Uninitialized, UninitializedParameter, UninitializedBuffer, Buffer, Conv3d, ConvTranspose3d, Bilinear, EmbeddingBag, RMSNorm, InstanceNorm3d,
        SyncBatchNorm, CrossMapLRN2d, AdaptiveLogSoftmaxWithLoss, RReLU, AlphaDropout, FeatureAlphaDropout, TripletMarginWithDistanceLoss,
        GaussianNLLLoss, LazyLinear, fractional_layer(2), fractional_layer(3), *map(unpool_layer, (1, 2, 3)),
        layer("ChannelShuffle", functional.channel_shuffle, "groups={groups}", groups=REQUIRED),
        layer(
            "Fold", functional.fold, "output_size={output_size}, kernel_size={kernel_size}, dilation={dilation}, padding={padding}, stride={stride}",
            output_size=REQUIRED, kernel_size=REQUIRED, dilation=1, padding=0, stride=1,
        ),
        layer("LocalResponseNorm", functional.local_response_norm, "{size}, alpha={alpha}, beta={beta}, k={k}", size=REQUIRED, alpha=1e-4, beta=0.75, k=1.0),
        loss("MultiMarginLoss", functional.multi_margin_loss, ("p", "margin", "weight"), init_multi_margin),
        loss("MultiLabelMarginLoss", functional.multilabel_margin_loss),
        loss("MultiLabelSoftMarginLoss", functional.multilabel_soft_margin_loss, ("weight",), init_weighted),
        type("NLLLoss2d", (nn.NLLLoss,), {}),
    ]
    for dims in (1, 2, 3):
        pools = dict(kernel_size=REQUIRED, stride=None, padding=0)
        text = "kernel_size={kernel_size}, stride={stride}, padding={padding}"
        kinds += [
            pool_layer(
                f"MaxPool{dims}d", getattr(functional, f"max_pool{dims}d"), text + ", dilation={dilation}, ceil_mode={ceil_mode}", **pools, dilation=1,
                return_indices=False, ceil_mode=False,
            ),
            pool_layer(
                f"AvgPool{dims}d", getattr(functional, f"avg_pool{dims}d"), text, **pools, ceil_mode=False,
                count_include_pad=True, **({"divisor_override": None} if dims > 1 else {}),
            ),
            layer(f"AdaptiveMaxPool{dims}d", getattr(functional, f"adaptive_max_pool{dims}d"), "output_size={output_size}", output_size=REQUIRED, return_indices=False),
            layer(
                f"LPPool{dims}d", getattr(functional, f"lp_pool{dims}d"),
                "norm_type={norm_type}, kernel_size={kernel_size}, stride={stride}, ceil_mode={ceil_mode}", norm_type=REQUIRED, kernel_size=REQUIRED,
                stride=None, ceil_mode=False,
            ),
            lazy_convolution(f"LazyConv{dims}d", (nn.Conv1d, Conv2d, Conv3d)[dims - 1], dims, False),
            lazy_convolution(f"LazyConvTranspose{dims}d", (ConvTranspose1d, ConvTranspose2d, ConvTranspose3d)[dims - 1], dims, True),
            lazy_normalization(f"LazyBatchNorm{dims}d", (BatchNorm1d, BatchNorm2d, BatchNorm3d)[dims - 1]),
            lazy_normalization(f"LazyInstanceNorm{dims}d", (InstanceNorm1d, InstanceNorm2d, InstanceNorm3d)[dims - 1]),
            padding_layer(f"CircularPad{dims}d", dims, "circular"), padding_layer(f"ConstantPad{dims}d", dims, "constant"),
            padding_layer(f"ReflectionPad{dims}d", dims, "reflect"), padding_layer(f"ReplicationPad{dims}d", dims, "replicate"),
            padding_layer(f"ZeroPad{dims}d", dims, "zero"),
        ]
    kinds.append(layer("AdaptiveAvgPool3d", functional.adaptive_avg_pool3d, "output_size={output_size}", output_size=REQUIRED))
    for mode in ("Nearest", "Bilinear"):

        def init(self, size=None, scale_factor=None, mode=mode.lower()):
            nn.Upsample.__init__(self, size, scale_factor, mode, True if mode == "bilinear" else None)

        kinds.append(type(f"Upsampling{mode}2d", (nn.Upsample,), {"__init__": init}))
    likelihood = binary_losses("PoissonNLLLoss", functional.poisson_nll_loss, log_input=True, full=False, eps=1e-8)
    old_init = likelihood.__init__
    likelihood.__init__ = lambda self, log_input=True, full=False, size_average=None, eps=1e-8, reduce=None, reduction="mean": old_init(
        self, log_input, full, eps, size_average, reduce, reduction
    )
    alignment = binary_losses("CTCLoss", functional.ctc_loss, blank=0, zero_infinity=False)
    ctc_init = alignment.__init__
    alignment.__init__ = lambda self, blank=0, reduction="mean", zero_infinity=False: ctc_init(self, blank, zero_infinity, reduction=reduction)
    for kind in (*kinds, likelihood, alignment):
        kind.__module__ = "rustorch.nn"
        setattr(nn, kind.__name__, kind)
    for name, kind in vars(nn).items():
        if name.endswith("Loss") and isinstance(kind, type):
            kind.__init__ = legacy(kind.__init__)
    parameter = nn.parameter
    parameter.Buffer, parameter.UninitializedParameter, parameter.UninitializedBuffer = Buffer, UninitializedParameter, UninitializedBuffer
    parameter.UninitializedTensorMixin, parameter.is_lazy = Uninitialized, is_lazy
    del nn.Uninitialized
