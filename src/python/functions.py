"""Less common functions of tensors. Their derivatives follow from their parts, or from a formula next to them."""

import contextlib
import functools
import itertools
import math
import numbers
import operator
import types
from collections import namedtuple

import rustorch._native as rt
from rustorch._operations import (
    FLOATS, FUNCTIONS, METHODS, TYPES, along, at_least, both, broadcast_shapes, cumulative, again, derived, diag, flip, floor_divide, groups, iinfo, kind, listed, middle, movedim,
    nonzero, only_function, only_method, position, ranked, rows_along, tracked, written,
)
from rustorch._tensors import FUNCTIONS as PLAIN_FUNCTIONS, check_range
from rustorch._tensors import DTYPES, Tensor, as_dtype, as_tensor, drawn, finish, floating, full, in_memory_order, in_single, inexact, is_grad_enabled, real_only, submodule, tensor

# Functions with a formula for their derivative


def number(value, like):
    """A plain number as a tensor that does not change the dtype of `like`, unless it needs floats."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, complex) and not like.is_complex():
        return tensor(value, dtype=like.dtype.to_complex() if like.is_floating_point() else None)
    if isinstance(value, float) and not inexact(like):
        return tensor(value)
    return tensor(value, dtype=None if isinstance(value, bool) else like.dtype if like.dtype != "bool" else None)


def pair(name, input, other):
    """Two operands, of which at least one is a tensor."""
    if not isinstance(input, Tensor) and not isinstance(other, Tensor):
        raise TypeError(f"{name}(): at least one argument must be a Tensor")
    return (input, number(other, input)) if isinstance(input, Tensor) else (number(input, other), other)


def with_slopes(name, function, result, inputs, slopes, numbers="real"):
    """`result` of `function(*inputs)` with a gradient.

    `slopes(result, *inputs)` has a function for each input that gives the derivative there, or the name of a function
    without one, or None. As in `derived`, also for `numbers`, the derivatives may only use operations with a gradient."""
    if not tracked(*inputs):
        return result
    needed = [input.requires_grad for input in inputs]
    for input, needs, slope in zip(inputs, needed, slopes(result, *inputs)):
        if needs and isinstance(slope, str):
            return result._without_derivative(inputs, slope)

    def backward(gradient, result, *inputs):
        parts = zip(needed, slopes(result, *inputs))
        return [gradient * slope().to(gradient.dtype) if needs and slope else None for needs, slope in parts]

    return derived(name, function, result, inputs, backward, numbers)


def smooth(name, slope):
    """A function of one number that Rust computes. `slope` gets the input and the result."""

    def compute(input):
        return with_slopes(name, compute, input.detach()._special(name), [input], lambda y, x: [lambda: slope(x, y)], "holomorphic")

    compute.__name__ = name
    return both(compute)


def sinc_slope(x, y):
    angle = math.pi * x
    return ((angle.cos() - y) / x).masked_fill(angle == 0, 0)


smooth("asin", lambda x, y: (1 - x * x).rsqrt())
smooth("acos", lambda x, y: -(1 - x * x).rsqrt())
smooth("sinh", lambda x, y: x.cosh())
smooth("cosh", lambda x, y: x.sinh())
smooth("asinh", lambda x, y: (x * x + 1).rsqrt())
smooth("acosh", lambda x, y: (x + 1).rsqrt() * (x - 1).rsqrt() if x.is_complex() else (x * x - 1).rsqrt())
smooth("atanh", lambda x, y: 1 / (1 - x * x))
smooth("erfc", lambda x, y: -2 / math.sqrt(math.pi) * (-x * x).exp())
smooth("erfinv", lambda x, y: math.sqrt(math.pi) / 2 * (y * y).exp())
smooth("lgamma", lambda x, y: x.digamma())
smooth("digamma", lambda x, y: x.polygamma(1))
smooth("sinc", sinc_slope)
smooth("i0", lambda x, y: rt.special.i1(x))


def smooth_pair(name, slopes, both_tensors=True, numbers="real"):
    """A function of two numbers. `slopes` gets them and the result, and returns two functions for the derivatives."""

    def compute(input, other):
        if both_tensors and not (isinstance(input, Tensor) and isinstance(other, Tensor)):
            raise TypeError(f"{name}(): both arguments must be Tensors")
        input, other = pair(name, input, other)
        result = input.detach()._special_with(other.detach(), name)
        return with_slopes(name, compute, result, [input, other], lambda r, x, y: slopes(x, y, r), numbers)

    compute.__name__ = name
    return both(compute)


def gamma_density(a, x):
    return ((a - 1) * x.log() - x - a.lgamma()).exp()


def apart(x, y):
    """The difference, also for equal infinities."""
    return (x - y).masked_fill((x == y) & x.isinf(), 0)


smooth_pair("atan2", lambda y, x, r: (lambda: x / (x * x + y * y), lambda: -y / (x * x + y * y)))
smooth_pair("hypot", lambda x, y, r: (lambda: x / r, lambda: y / r))
def share(x, y, result):
    """The part of `exp(x)` in `exp(result)`, which is `exp(x) + exp(y)`."""
    return apart(x, result).exp() if x.is_complex() else apart(x, y).sigmoid()


smooth_pair("logaddexp", lambda x, y, r: (lambda: share(x, y, r), lambda: share(y, x, r)), numbers="holomorphic")
smooth_pair("logaddexp2", lambda x, y, r: (lambda: (apart(x, y) * math.log(2)).sigmoid(), lambda: (apart(y, x) * math.log(2)).sigmoid()))
smooth_pair("copysign", lambda x, y, r: (lambda: (r / x).detach().masked_fill(x == 0, 0), lambda: rt.zeros_like(r)), both_tensors=False)
smooth_pair("xlogy", lambda x, y, r: (lambda: y.log().masked_fill((x == 0) & (y <= 0), 0), lambda: x / y), both_tensors=False)
smooth_pair("nextafter", lambda x, y, r: ("nextafter", "nextafter"))
smooth_pair("igamma", lambda a, x, r: ("igamma: input", lambda: gamma_density(a, x)))
smooth_pair("igammac", lambda a, x, r: ("igammac: input", lambda: -gamma_density(a, x)))
smooth_pair("gcd", lambda x, y, r: (None, None))
smooth_pair("lcm", lambda x, y, r: (None, None))


def shift(name, kind):
    def compute(input, other):
        input, other = pair(name, input, other)
        return input._special_with(other, kind)

    compute.__name__ = name
    return both(compute)


shift("bitwise_left_shift", "shift_left")
shift("bitwise_right_shift", "shift_right")


def polygamma(n, input):
    if n < 0:
        raise RuntimeError("polygamma(n, x) does not support negative n.")
    x = input.detach()
    if n < 2:
        result = x._special("trigamma" if n else "digamma")
    else:
        x = x if x.is_floating_point() else x.to(rt.get_default_dtype())
        result = tensor(n + 1.0, dtype=x.dtype)._special_with(x, "zeta") * ((1 if n % 2 else -1) * math.factorial(n))
    return with_slopes("polygamma", lambda x: polygamma(n, x), result, [input], lambda y, x: [lambda: polygamma(n + 1, x)])


FUNCTIONS["polygamma"], METHODS["polygamma"] = polygamma, lambda self, n: polygamma(n, self)


@both
@in_single
def mvlgamma(input, p):
    """The logarithm of the gamma function of several dimensions."""
    if p < 1:
        raise RuntimeError("p has to be greater than or equal to 1")
    input = floating(input)
    steps = rt.arange(p, dtype=input.dtype) * -0.5
    return (input.unsqueeze(-1) + steps).lgamma().sum(-1) + p * (p - 1) / 4 * math.log(math.pi)


@both
@in_single
def logit(input, eps=None):
    real_only("logit", input)
    x = floating(input.detach())
    x = x if eps is None else x.clamp(eps, 1 - eps)

    def slope(x):
        inside = (x >= (0 if eps is None else eps)) & (x <= (1 if eps is None else 1 - eps))
        return (1 / (x * (1 - x))).masked_fill(~inside, math.nan if eps is None else 0)

    return with_slopes("logit", lambda x: logit(x, eps), (x / (1 - x)).log(), [input], lambda y, x: [lambda: slope(x)])


# Elementwise


@both
def fmax(input, other):
    """The larger one, or the other one if one is NaN."""
    first = (input >= other) | (other != other)
    return rt.where(first, input, other)


@both
def fmin(input, other):
    first = (input <= other) | (other != other)
    return rt.where(first, input, other)


@both
def float_power(input, exponent):
    """The power in float64, or in complex128."""
    input, exponent = pair("float_power", input, exponent)
    dtype = "complex128" if input.is_complex() or exponent.is_complex() else "float64"
    return input.to(dtype) ** exponent.to(dtype)


@both
def heaviside(input, values):
    if input.dtype != values.dtype:
        raise RuntimeError("heaviside is not yet implemented for tensors with different dtypes.")
    result = rt.where(input == 0, values, (input > 0).to(input.dtype)).detach()
    return with_slopes("heaviside", heaviside, result, [input, values], lambda *_: ("heaviside", "heaviside"))


@both
def ldexp(input, other):
    result = input * 2.0**other
    return result.to(input.dtype) if input.dtype in ("float16", "bfloat16") else result


Frexp = namedtuple("frexp", ("mantissa", "exponent"))


@both
def frexp(input):
    """`input` as `mantissa * 2 ** exponent`, with a mantissa from 0.5 to 1. The exponents are int32."""
    if not input.is_floating_point():
        raise RuntimeError("torch.frexp() only supports floating-point dtypes")
    x = input.detach()
    special = (x == 0) | ~x.isfinite()
    exponent = (x.masked_fill(special, 1).abs().log2().floor() + 1).long()

    def scaled(exponent):
        # In two steps, because the whole factor can be too large.
        first = floor_divide(exponent, 2)
        return input / 2.0 ** first.to(x.dtype) / 2.0 ** (exponent - first).to(x.dtype)

    # The logarithm can be rounded over a power of 2.
    size = scaled(exponent).detach().abs()
    exponent = (exponent + (size >= 1).long() - (size < 0.5).long()).masked_fill(special, 0)
    return Frexp(scaled(exponent), exponent.int())


@both
def signbit(input):
    if not input.is_floating_point():
        return input < 0 if input.dtype.is_signed else rt.zeros_like(input, dtype="bool")
    return rt.ones_like(input)._special_with(input.detach(), "copysign") < 0


@both
def isposinf(input):
    real_only("isposinf", input)
    return input == math.inf if input.is_floating_point() else rt.zeros_like(input, dtype="bool")


@both
def isneginf(input):
    real_only("isneginf", input)
    return input == -math.inf if input.is_floating_point() else rt.zeros_like(input, dtype="bool")


@both
def isreal(input):
    return input.imag == 0 if input.is_complex() else rt.ones_like(input, dtype="bool")


@only_function
def isin(elements, test_elements, *, assume_unique=False, invert=False):
    elements, test_elements = pair("isin", elements, test_elements)
    dtype = result_type(elements.reshape(-1), test_elements.reshape(-1))
    dtype = "int64" if dtype == "bool" else dtype
    known, x = test_elements.detach().reshape(-1).to(dtype).sort().values, elements.detach().to(dtype)
    if not known.numel():
        return rt.full_like(x, invert, dtype="bool")
    places = known._searchsorted(x, False).clamp(max=known.numel() - 1)
    return (known[places] == x) ^ invert


@both
def positive(input):
    if input.dtype == "bool":
        raise RuntimeError("The `+` operator, on a bool tensor is not supported.")
    return input


@both
def rad2deg(input):
    real_only("rad2deg", input)
    return input * (180 / math.pi)


@both
def deg2rad(input):
    real_only("deg2rad", input)
    return input * (math.pi / 180)


@both
def angle(input):
    """For real numbers, pi for negative ones and 0 for others."""
    if input.is_complex():
        return input._angle()
    x = floating(input.detach())
    result = rt.where(x < 0, tensor(math.pi, dtype=x.dtype), x * 0).masked_fill(x > 0, 0)
    return with_slopes("angle", angle, result, [input], lambda y, x: [lambda: rt.zeros_like(x)])


@only_function
def real(input):
    """The real parts, in the same memory."""
    return input._real() if input.is_complex() else input


@only_function
def imag(input):
    return input._imag()


def part(read):
    """`x.real` and `x.imag`, which a program can also write to."""

    def write(self, value):
        read(self)[...] = value

    return property(read, write)


@both
def conj(input):
    """A copy. In PyTorch it is a view, so that later changes of the input reach it."""
    return input._conj() if input.is_complex() else input


@both
def conj_physical(input):
    return conj(input)


@both
def resolve_conj(input):
    return input


@both
def resolve_neg(input):
    return input


@both
def sgn(input):
    return input._sgn() if input.is_complex() else input.sign()


def from_parts(real, imag):
    """Complex numbers from their parts."""
    return Tensor._complex(real, imag)


from_parts.__name__ = "complex"
only_function(from_parts)


@only_function
def polar(abs, angle):
    if abs.dtype != angle.dtype:
        raise RuntimeError(f"Expected object of scalar type {TYPES[abs.dtype][:-6]} but got scalar type {TYPES[angle.dtype][:-6]} for second argument")
    return Tensor._complex(abs * angle.cos(), abs * angle.sin())


@only_function
def view_as_real(input):
    """Pairs of real numbers in a new last dimension, in the same memory."""
    return input.view_as_real()


@only_function
def view_as_complex(input):
    return input.view_as_complex()


@both
def fill(input, value):
    return input.masked_fill(rt.ones_like(input, dtype="bool"), value)


@both
def rsub(input, other, *, alpha=1):
    return FUNCTIONS["sub"](other, input, alpha=alpha) if isinstance(other, Tensor) else -FUNCTIONS["sub"](input * alpha, other)


@both
def dist(input, other, p=2):
    return (input - other).norm(p)


# Facts


@both
def is_signed(input):
    return input.dtype.is_signed


@both
def is_same_size(input, other):
    return input.shape == other.shape


for name in ("is_conj", "is_neg", "is_inference"):
    FUNCTIONS[name] = METHODS[name] = lambda input: False
FUNCTIONS["is_complex"] = lambda input: input.is_complex()
FUNCTIONS["is_nonzero"] = lambda input: input.is_nonzero()


@only_function
def result_type(tensor1, tensor2):
    """The dtype of a calculation with these."""
    if not isinstance(tensor1, Tensor) and not isinstance(tensor2, Tensor):
        tensor1 = tensor(tensor1)
    empty = [rt.zeros((0,) if value.ndim else (), dtype=value.dtype) if isinstance(value, Tensor) else value for value in (tensor1, tensor2)]
    return (empty[0] * empty[1]).dtype


@only_function
def promote_types(type1, type2):
    return DTYPES[rt._promote_types(as_dtype(type1), as_dtype(type2))]


@only_function
def can_cast(from_, to):
    return kind(from_) <= kind(to)


# Shapes


def split_evenly(name, first, least):
    def compute(input, indices_or_sections):
        if input.ndim < least:
            raise RuntimeError(f"torch.{name} requires a tensor with at least {least} dimension, but got a tensor with {input.ndim} dimensions!")
        dim = first(input)
        if isinstance(indices_or_sections, int) and (indices_or_sections <= 0 or input.shape[dim] % indices_or_sections):
            raise RuntimeError(
                f"torch.{name} attempted to split along dimension {dim}, but the size of the dimension {input.shape[dim]} is not divisible by "
                f"the split_size {indices_or_sections}!"
            )
        return FUNCTIONS["tensor_split"](input, indices_or_sections, dim)

    def flexible(input, *sizes, indices=None, sections=None):
        sizes = sizes if sizes else (sections if indices is None else indices,)
        return compute(input, sizes[0] if len(sizes) == 1 else list(sizes))

    flexible.__name__ = name
    return both(flexible)


split_evenly("hsplit", lambda input: 0 if input.ndim == 1 else 1, 1)
split_evenly("vsplit", lambda input: 0, 2)
split_evenly("dsplit", lambda input: 2, 3)


@both
def split_with_sizes(input, split_sizes, dim=0):
    return input.split(list(split_sizes), dim)


@only_function
def dstack(tensors):
    return rt.cat([at_least(3)(item) for item in tensors], 2)


@both
def ravel(input):
    return input.reshape(-1)


@both
def adjoint(input):
    if input.ndim == 1:
        raise RuntimeError("tensor.adjoint() is only supported on matrices or batches of matrices. Got 1-D tensor.")
    return conj(input.transpose(-2, -1) if input.ndim else input)


@only_function
def cartesian_prod(*tensors):
    tensors = listed(tensors)
    if any(item.ndim != 1 for item in tensors):
        raise RuntimeError("Expect a 1D vector")
    if len(tensors) == 1:
        return tensors[0]
    return rt.stack([grid.reshape(-1) for grid in FUNCTIONS["meshgrid"](*tensors)], 1)


@only_function
def combinations(input, r=2, with_replacement=False):
    if input.ndim != 1:
        raise RuntimeError(f"Expect a 1D vector, but got shape {list(input.shape)}")
    if r < 0:
        raise RuntimeError(f"Expect a non-negative number, but got {r}")
    if r == 0:
        return rt.zeros(0, dtype=input.dtype)
    choose = itertools.combinations_with_replacement if with_replacement else itertools.combinations
    places = list(choose(range(input.shape[0]), r))
    return input[tensor(places, dtype="int64").reshape(-1, r)]


@both
def diag_embed(input, offset=0, dim1=-2, dim2=-1):
    """Matrices with the last dimension of `input` on a diagonal."""
    ndim, count = input.ndim + 1, input.shape[-1]
    dims = position(dim1, ndim), position(dim2, ndim)
    if dims[0] == dims[1]:
        raise RuntimeError(f"diagonal dimensions cannot be identical {dim1}, {dim2}")
    size = count + abs(offset)
    result = rt.zeros(*input.shape[:-1], size, size, dtype=input.dtype)
    index = rt.arange(count)
    result[(..., index - min(offset, 0), index + max(offset, 0))] = input
    return movedim(result, (-2, -1), dims)


@both
def diagflat(input, offset=0):
    return diag(input.reshape(-1), offset)


def places_of(input):
    """The position of each element, counted along the rows."""
    return rt.arange(input.numel()).reshape(tuple(input.shape))


def scattered(name, pick):
    """`input` with another part. `pick` finds the part."""

    def compute(input, src, *args, **options):
        part = pick(places_of(input), *args, **options)
        if part.shape != src.shape:
            raise RuntimeError(f"expected src to have a size equal to the slice of self. src size = {list(src.shape)}, slice size = {list(part.shape)}")
        result = input.reshape(-1).clone()
        result[part.reshape(-1)] = src.reshape(-1).to(input.dtype)
        return result.reshape(tuple(input.shape))

    compute.__name__ = name
    return both(compute)


def cut(input, dim=0, start=None, end=None, step=1):
    return input[along(dim, input.ndim, slice(start, end, step))]


scattered("select_scatter", lambda places, dim, index: places.select(dim, index))
scattered("slice_scatter", cut)
scattered("diagonal_scatter", lambda places, offset=0, dim1=0, dim2=1: places.diagonal(offset, dim1, dim2))


def strided_places(size, stride):
    result = rt.zeros((), dtype="int64")
    for count, step in zip(size, stride):
        result = result.unsqueeze(-1) + rt.arange(count) * step
    return result


@both
def as_strided(input, size, stride, storage_offset=None):
    """A view of the memory. If its elements overlap, it is a copy instead."""
    size, stride = tuple(size), tuple(stride)
    if len(size) != len(stride):
        raise RuntimeError("mismatch in length of strides and shape")
    if any(count < 0 for count in size) or any(step < 0 for step in stride):
        raise RuntimeError(f"as_strided: Negative sizes or strides are not supported, got sizes: {list(size)} and strides: {list(stride)}")
    first = input.storage_offset() if storage_offset is None else storage_offset
    if tracked(input):
        if not input.is_contiguous():
            raise NotImplementedError("as_strided with a gradient needs a contiguous tensor. Call contiguous() first")
        memory, first = input.reshape(-1), first - input.storage_offset()
    else:
        memory = input._storage()
    last = first + sum((count - 1) * step for count, step in zip(size, stride))
    if first < 0 or math.prod(size) and last >= memory.numel():
        raise RuntimeError(
            f"setStorage: sizes {list(size)}, strides {list(stride)}, storage offset {first} are out of bounds for storage of {memory.numel()} elements"
        )
    if not math.prod(size):
        return memory[:0].reshape(size)
    extent, overlaps = 1, False
    for step, count in sorted((step, count) for step, count in zip(stride, size) if count != 1):
        overlaps, extent = overlaps or step < extent, extent + step * (count - 1)
    if overlaps:
        return memory[strided_places(size, stride) + first]
    return memory._combined_view([first], list(size), [[step] for step in stride])


@both
def as_strided_scatter(input, src, size, stride, storage_offset=None):
    if storage_offset is None:
        storage_offset = input.storage_offset()
    if not input.is_contiguous():
        raise NotImplementedError("as_strided_scatter needs a contiguous tensor. Call contiguous() first")
    return FUNCTIONS["_strided_scatter"](input, src, size, stride, storage_offset - input.storage_offset())


scattered("_strided_scatter", lambda places, size, stride, first: places.reshape(-1)[strided_places(size, stride) + first])
del METHODS["_strided_scatter"]


@both
def msort(input):
    return input.sort(0, stable=True).values


@only_function
def unravel_index(indices, shape):
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if indices.is_floating_point() or indices.dtype == "bool":
        raise TypeError(f"expected 'indices' to be integer dtype, but got {indices.dtype!r}")
    if any(size < 0 for size in shape):
        raise ValueError(f"'shape' cannot have negative values, but got {shape}")
    parts, indices = [], indices.long()
    for size in reversed(shape):
        parts.insert(0, indices._divide(size, "remainder", False))
        indices = indices._divide(size, "floor_divide", False)
    return tuple(parts)


@only_function
def vander(x, N=None, increasing=False):
    if x.ndim != 1:
        raise RuntimeError("x must be a one-dimensional tensor.")
    count = x.shape[0] if N is None else N
    if count < 0:
        raise RuntimeError("N must be non-negative.")
    x = x.long() if x.dtype == "bool" else x
    if not count:
        return rt.zeros(x.shape[0], 0, dtype=x.dtype)
    ones = rt.ones(x.shape[0], 1, dtype=x.dtype)
    powers = rt.cat([ones, x.unsqueeze(1).expand(-1, count - 1)], 1).cumprod(1)
    return powers if increasing else flip(powers, 1)


@both
def sum_to_size(input, *size):
    size = tuple(listed(size))
    if not size:
        return input.sum()
    extra = input.ndim - len(size)
    fits = extra >= 0 and all(wanted in (1, here) for wanted, here in zip(size, input.shape[max(extra, 0) :]))
    if not fits:
        raise RuntimeError(f"size {{{list(input.shape)}}} is not expandable to size {{{list(size)}}}.")
    dims = [dim for dim, here in enumerate(input.shape) if dim < extra or size[dim - extra] == 1 and here != 1]
    return (input.sum(dims) if dims else input).reshape(size)


# Products


def blended(input, product, beta, alpha):
    """`beta * input + alpha * product`. With `beta` 0, even NaN in `input` does not count."""
    if not inexact(input):
        beta, alpha = int(beta), int(alpha)
    product = product if alpha == 1 else product * alpha
    shape = broadcast_shapes(input.shape, product.shape)
    if shape != product.shape:
        raise RuntimeError(f"The expanded size of the tensor {list(input.shape)} must match the existing size {list(product.shape)}")
    return (product + (input if beta == 1 else input * beta)) if beta else product


@both
@in_single
def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    return blended(input, mat1 @ mat2, beta, alpha)


@both
@in_single
def baddbmm(input, batch1, batch2, *, beta=1, alpha=1):
    return blended(input, batch1 @ batch2, beta, alpha)


@both
@in_single
def addbmm(input, batch1, batch2, *, beta=1, alpha=1):
    return blended(input, (batch1 @ batch2).sum(0, dtype=batch1.dtype), beta, alpha)


@both
@in_single
def addmv(input, mat, vec, *, beta=1, alpha=1):
    return blended(input, mat @ vec, beta, alpha)


@both
@in_single
def addr(input, vec1, vec2, *, beta=1, alpha=1):
    product = vec1.unsqueeze(1) * vec2
    if input.dtype == "bool" and product.dtype == "bool":
        return (input & bool(beta)) | (product & bool(alpha))
    return blended(input, product, beta, alpha)


@both
def vdot(input, other):
    return FUNCTIONS["dot"](conj(input), other)


@only_function
def tensordot(a, b, dims=2):
    """The product, summed over the last `dims` dimensions of `a` and the first of `b`, or over two lists of dimensions."""
    if isinstance(dims, Tensor):
        dims = dims.tolist()
    if isinstance(dims, int):
        if dims < 0:
            raise RuntimeError(f"tensordot expects dims >= 0, but got dims={dims}")
        if dims > min(a.ndim, b.ndim):
            raise RuntimeError(f"tensordot expects dims < ndim_a or ndim_b, but got dims={dims}")
        dims = list(range(a.ndim - dims, a.ndim)), list(range(dims))
    left, right = ([places] if isinstance(places, int) else list(places) for places in dims)
    if len(left) != len(right):
        raise RuntimeError("both dimension lists should have same length")
    left, right = [position(dim, a.ndim) for dim in left], [position(dim, b.ndim) for dim in right]
    # A dimension of size 1 fits any other one.
    for x, y in zip(left, right):
        if a.shape[x] != b.shape[y] and 1 not in (a.shape[x], b.shape[y]):
            raise RuntimeError(f"contracted dimensions need to match, but first has size {a.shape[x]} in dim {x} and second has size {b.shape[y]} in dim {y}")
        if a.shape[x] == 1 != b.shape[y]:
            b = b.sum(y, True, dtype=b.dtype)
        elif b.shape[y] == 1 != a.shape[x]:
            a = a.sum(x, True, dtype=a.dtype)
    rows = [dim for dim in range(a.ndim) if dim not in left]
    columns = [dim for dim in range(b.ndim) if dim not in right]
    inner = math.prod(a.shape[dim] for dim in left)
    sizes = [a.shape[dim] for dim in rows], [b.shape[dim] for dim in columns]
    a = (a.permute(*rows, *left) if a.ndim else a).reshape(math.prod(sizes[0]), inner)
    b = (b.permute(*right, *columns) if b.ndim else b).reshape(inner, math.prod(sizes[1]))
    return (a @ b).reshape((*sizes[0], *sizes[1]))


@both
def inner(input, other):
    if not input.ndim or not other.ndim:
        return input * other
    if input.shape[-1] != other.shape[-1]:
        raise RuntimeError(f"inner() the last dimension must match on both input tensors but got shapes {list(input.shape)} and {list(other.shape)}")
    return tensordot(input, other, ([-1], [-1]))


@both
def kron(input, other):
    ndim = max(input.ndim, other.ndim)
    left, right = ((1,) * (ndim - part.ndim) + tuple(part.shape) for part in (input, other))
    a = input.reshape(tuple(size for pair in zip(left, (1,) * ndim) for size in pair))
    b = other.reshape(tuple(size for pair in zip((1,) * ndim, right) for size in pair))
    return (a * b).reshape(tuple(map(operator.mul, left, right)))


@only_function
def chain_matmul(*matrices):
    """The product of several matrices, in the order with the fewest multiplications."""
    matrices = listed(matrices)
    if not matrices or any(matrix.ndim != 2 for matrix in matrices):
        raise RuntimeError("chain_matmul(): Expected one or more matrices")
    sizes = [matrix.shape[0] for matrix in matrices] + [matrices[-1].shape[1]]

    @functools.lru_cache(None)
    def best(first, last):
        """The cost, and after which matrix to divide."""
        if first == last:
            return 0, first
        costs = ((best(first, cut)[0] + best(cut + 1, last)[0] + sizes[first] * sizes[cut + 1] * sizes[last + 1], cut) for cut in range(first, last))
        return min(costs)

    def multiply(first, last):
        cut = best(first, last)[1]
        return matrices[first] if first == last else multiply(first, cut) @ multiply(cut + 1, last)

    return multiply(0, len(matrices) - 1)


@both
def matrix_power(input, n):
    n = operator.index(n)
    if input.ndim < 2 or input.shape[-1] != input.shape[-2]:
        raise RuntimeError(f"linalg.matrix_power: A must be batches of square matrices, but they are {input.shape[-2]} by {input.shape[-1]} matrices")
    if n < 0:
        return matrix_power(rt.linalg.inv(input), -n)
    if n == 0:
        one = rt.eye(input.shape[-1], dtype=input.dtype).expand(*input.shape).clone()
        return one._with_gradient_of(input * 0) if tracked(input) else one
    result = None
    while n:
        if n & 1:
            result = input if result is None else result @ input
        n >>= 1
        input = input @ input if n else input
    return result


# Norms


@both
@in_single
def renorm(input, p, dim, maxnorm):
    """Shortens the parts along `dim` whose norm is above `maxnorm`."""
    if p <= 0 or maxnorm < 0:
        raise RuntimeError("renorm: non-positive-norm not supported" if p <= 0 else f"renorm: expected maxnorm to be >= 0 but got {maxnorm}")
    if input.ndim < 2:
        raise RuntimeError(f"renorm: input needs at least 2 dimensions, got {input.ndim} dimensions")
    dim = position(dim, input.ndim)
    norms = input.norm(p, [place for place in range(input.ndim) if place != dim], True)
    return input * rt.where(norms > maxnorm, maxnorm / (norms + 1e-7), tensor(1.0, dtype=input.dtype))


@only_function
def frobenius_norm(input, dim=(), keepdim=False):
    return input.norm(2, list(dim) if isinstance(dim, (tuple, list)) and len(dim) else None if dim == () else dim, keepdim)


@only_function
def norm_except_dim(v, pow=2, dim=0):
    """The norm of each part along `dim`; -1 for the norm of everything."""
    if dim == -1:
        return v.norm(pow)
    dim = position(dim, v.ndim)
    return v.norm(pow, [place for place in range(v.ndim) if place != dim], True) if v.ndim > 1 else v.abs()


# Sums, averages and extremes


Extremes = namedtuple("aminmax", ("min", "max"))


@both
def aminmax(input, *, dim=None, keepdim=False):
    return Extremes(input.amin(dim, keepdim), input.amax(dim, keepdim))


def without_nan(input):
    return input.masked_fill(input != input, 0) if inexact(input) else input


@both
@in_single
def nansum(input, dim=None, keepdim=False, *, dtype=None):
    return without_nan(input).sum(dim, keepdim, **({"dtype": dtype} if dtype else {}))


@both
@in_single
def nanmean(input, dim=None, keepdim=False, *, dtype=None):
    if not input.is_floating_point():
        raise RuntimeError(f"nanmean(): expected input to have floating point or complex dtype but got {input.dtype}")
    return nansum(input, dim, keepdim, dtype=dtype) / (input == input).sum(dim, keepdim)


@both
def nanmedian(input, dim=None, keepdim=False):
    return middle("nanmedian", input, dim, keepdim, skip_nan=True)


@both
@in_single
def nanquantile(input, q, dim=None, keepdim=False, *, interpolation="linear"):
    return ranked("nanquantile", input, q, dim, keepdim, interpolation)


Cumulative = {name: namedtuple(name, ("values", "indices")) for name in ("cummax", "cummin")}


def cumulative_extremum(name):
    def compute(input, dim):
        places = input.detach()._cumulative_extremum(dim, name == "cummax")
        return Cumulative[name](input.gather(dim, places), places)

    compute.__name__ = name
    return both(compute)


cumulative_extremum("cummax")
cumulative_extremum("cummin")


@both
@in_single
def logcumsumexp(input, dim):
    if not inexact(input):
        raise RuntimeError("logcumsumexp only supports floating point numbers")
    return cumulative(input, dim, FUNCTIONS["logaddexp"], -math.inf, None)


@both
def diff(input, n=1, dim=-1, prepend=None, append=None):
    if not input.ndim:
        raise RuntimeError("diff expects input to be at least one-dimensional")
    if n < 0:
        raise RuntimeError(f"order must be non-negative but got {n}")
    if n == 0:
        return input.clone()
    parts = [part for part in (prepend, input, append) if part is not None]
    input = rt.cat(parts, dim) if len(parts) > 1 else input
    if n > input.shape[dim]:
        n = input.shape[dim]
    for _ in range(n):
        after, before = cut(input, dim, 1), cut(input, dim, 0, max(input.shape[dim] - 1, 0))
        input = after ^ before if input.dtype == "bool" else after - before
    return input


def areas(y, x, dx, dim):
    """Twice the area between each two neighbours."""
    heights = cut(y, dim, 1) + cut(y, dim, 0, -1)
    if x is None:
        return heights if dx is None else heights * dx
    if dx is not None:
        raise TypeError("either x or dx can be given, not both")
    if x.ndim == 1:
        if x.shape[0] != y.shape[dim]:
            raise RuntimeError("There must be one `x` value for each sample point")
        x = x.reshape((-1,) + (1,) * (y.ndim - 1 - position(dim, y.ndim)))
        return heights * diff(x, 1, 0)
    return heights * diff(x, 1, dim)


@only_function
@in_single
def trapezoid(y, x=None, *, dx=None, dim=-1):
    if not y.shape[dim]:
        return y.sum(dim)
    return areas(y, x, dx, dim).sum(dim) / 2.0


@only_function
@in_single
def cumulative_trapezoid(y, x=None, *, dx=None, dim=-1):
    return areas(y, x, dx, dim).cumsum(dim) / 2.0


@only_function
def gradient(input, *, spacing=1, dim=None, edge_order=1):
    """The slope of the samples along each dimension."""
    if edge_order not in (1, 2):
        raise RuntimeError("torch.gradient only supports edge_order=1 and edge_order=2.")
    spacing = 1 if spacing is None else spacing
    several = isinstance(spacing, (tuple, list))
    dims = list(range(input.ndim)) if dim is None and (several or not isinstance(spacing, Tensor)) else dim if dim is not None else [0]
    dims = [dims] if isinstance(dims, int) else list(dims)
    steps = list(spacing) if several else [spacing] * len(dims)
    if len(steps) != len(dims):
        raise RuntimeError(f"torch.gradient expected spacing to be unspecified, a scalar, or a list of length equal to {len(dims)}, but got {len(steps)}")
    if any(input.shape[place] < edge_order + 1 for place in dims):
        raise RuntimeError("torch.gradient expected each dimension size to be at least edge_order+1")
    input = floating(input)
    return tuple(slopes(input, place, step, edge_order) for place, step in zip(dims, steps))


def slopes(input, dim, step, edge_order):
    dim = position(dim, input.ndim)
    size = input.shape[dim]
    if isinstance(step, Tensor):
        apart = diff(step).reshape((-1,) + (1,) * (input.ndim - dim - 1))
    else:
        apart = full((size - 1,) + (1,) * (input.ndim - dim - 1), step, dtype=input.dtype)
    at = lambda start, end=None: cut(input, dim, start, end)  # noqa: E731
    before, after = apart[:-1], apart[1:]
    total = before + after
    middle = (
        at(0, -2) * (-after / (before * total)) + at(1, -1) * ((after - before) / (before * after)) + at(2) * (before / (after * total))
    )
    first, last = apart[:1], apart[-1:]
    if edge_order == 1:
        left, right = (at(1, 2) - at(0, 1)) / first, (at(size - 1) - at(size - 2, size - 1)) / last
    else:
        a, b, c, d = first, apart[1:2], apart[-2:-1], last
        left = at(0, 1) * (-(2 * a + b) / (a * (a + b))) + at(1, 2) * ((a + b) / (a * b)) + at(2, 3) * (-a / (b * (a + b)))
        right = at(size - 3, size - 2) * (d / (c * (c + d))) + at(size - 2, size - 1) * (-(c + d) / (c * d))
        right = right + at(size - 1) * ((2 * d + c) / (d * (c + d)))
    return rt.cat([left, middle, right], dim)


@both
@in_single
def cov(input, *, correction=1, fweights=None, aweights=None):
    """The covariances of the rows."""
    if input.ndim > 2:
        raise RuntimeError(f"cov(): expected input to have two or fewer dimensions but got an input with {input.ndim} dimensions")
    if input.dtype == "bool":
        raise RuntimeError("cov(): bool dtype is not supported for input")
    x = input.reshape(1, -1) if input.ndim < 2 else input
    x = floating(x)
    weights = None
    for name, given in (("fweights", fweights), ("aweights", aweights)):
        if given is None:
            continue
        if given.ndim > 1 or given.numel() != x.shape[1]:
            raise RuntimeError(f"cov(): expected {name} to have one element for each of the {x.shape[1]} observations")
        if given.numel() and bool((given < 0).any()):
            raise RuntimeError(f"cov(): {name} cannot be negative")
        weights = given if weights is None else weights * given
    count = tensor(x.shape[1]) if weights is None else weights.sum()
    if weights is not None and bool(count == 0):
        raise RuntimeError("cov(): weights sum to zero, can't be normalized")
    mean = (x.sum(1) if weights is None else (x * weights).sum(1)) / count
    if weights is None:
        divisor = count - correction
    elif correction == 0:
        divisor = count
    elif aweights is None:
        divisor = count - correction
    else:
        divisor = count - correction * (weights * aweights).sum() / count
    if bool(divisor <= 0):
        divisor = divisor * 0
    x = x - mean.unsqueeze(1)
    result = x @ conj((x if weights is None else x * weights).t()) / divisor
    return result.squeeze() if input.ndim < 2 else result.squeeze() if result.numel() == 1 else result


@both
@in_single
def corrcoef(input):
    if input.ndim > 2:
        raise RuntimeError(f"corrcoef(): expected input to have two or fewer dimensions but got an input with {input.ndim} dimensions")
    result = cov(input)
    if not result.ndim:
        return result / result
    lengths = result.diagonal().real.sqrt()
    result = result / lengths.unsqueeze(1) / lengths.unsqueeze(0)
    return from_parts(result.real.clamp(-1, 1), result.imag.clamp(-1, 1)) if result.is_complex() else result.clamp(-1, 1)


# Sorted sequences and counting


def sorted_values(sequence, input):
    input = input if isinstance(input, Tensor) else tensor(input)
    # Both without rounding the other one.
    dtype = rt.promote_types(sequence.dtype, input.dtype)
    return sequence.detach().to(dtype), input.detach().to(dtype)


@only_function
def searchsorted(sorted_sequence, input, *, out_int32=False, right=False, side=None, sorter=None):
    """Where the numbers belong in a sorted sequence."""
    if side not in (None, "left", "right"):
        raise RuntimeError(f"torch.searchsorted(): side can only be 'left' or 'right' but got {side}")
    if side == "left" and right:
        raise RuntimeError("torch.searchsorted(): side and right can't be set to opposites, got side of left while right was True")
    if sorter is not None:
        if sorter.shape != sorted_sequence.shape:
            raise RuntimeError("torch.searchsorted(): boundary and sorter must have the same size")
        sorted_sequence = sorted_sequence.gather(-1, sorter)
    sorted_sequence, input = sorted_values(sorted_sequence, input)
    places = sorted_sequence._searchsorted(input, right or side == "right")
    return places.int() if out_int32 else places


@only_function
def bucketize(input, boundaries, *, out_int32=False, right=False):
    if boundaries.ndim != 1:
        raise RuntimeError(f"boundaries tensor must be 1 dimension, but got dim({boundaries.ndim})")
    boundaries, input = sorted_values(boundaries, input)
    places = boundaries._searchsorted(input, right)
    return places.int() if out_int32 else places


def edges_of(name, input, bins, low, high):
    """Equally wide bins from `low` to `high`. If these are equal, from the smallest to the largest number."""
    if bins <= 0:
        raise RuntimeError(f"{name}(): bins must be > 0, but got {bins}")
    if low == high:
        low, high = (float(input.min()), float(input.max())) if input.numel() else (0.0, 1.0)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise RuntimeError(f"{name}(): range of [{low}, {high}] is not finite")
    if low > high:
        raise RuntimeError(f"{name}(): max must be larger than min")
    if low == high:
        low, high = (low - 1, high + 1) if name == "histc" else (low - 0.5, high + 0.5)
    return rt.linspace(low, high, bins + 1, dtype=input.dtype)


def bins_of(input, edges):
    """The bin of each number, and whether it has one. The last bin includes its end."""
    places = edges._searchsorted(input.contiguous(), True) - 1
    places = places.masked_fill(input == edges[-1], edges.numel() - 2)
    return places, (places >= 0) & (places < edges.numel() - 1)


@both
def histc(input, bins=100, min=0, max=0):
    if not input.is_floating_point():
        raise RuntimeError(f"\"histogram_cpu\" not implemented for '{input.dtype}'")
    input = input.detach().reshape(-1)
    edges = edges_of("histc", input, bins, min, max)
    input = input[(input >= edges[0]) & (input <= edges[-1])]
    places = ((input - edges[0]) * bins / (edges[-1] - edges[0])).long().clamp(max=bins - 1)
    return rt.zeros(bins, dtype=input.dtype)._accumulate(places, rt.ones_like(input), "sum")


Histogram = {name: namedtuple(name, ("hist", "bin_edges")) for name in ("histogram", "histogramdd")}


@only_function
def histogramdd(input, bins, *, range=None, weight=None, density=False):
    """How many rows of `input` are in each box."""
    if input.ndim < 2:
        raise RuntimeError("torch.histogramdd: input tensor should have at least 2 dimensions")
    rows = input.detach().reshape(-1, input.shape[-1])
    count = rows.shape[1]
    bins = [bins] * count if isinstance(bins, int) else list(bins)
    if len(bins) != count:
        raise RuntimeError(f"torch.histogramdd: expected {count} sequences of bin edges for a {count}-dimensional histogram but got {len(bins)}")
    limits = [(0.0, 0.0)] * count if range is None else list(zip(range[::2], range[1::2]))
    edges = [part.detach() if isinstance(part, Tensor) else edges_of("histogramdd", rows[:, dim], part, *limits[dim]) for dim, part in enumerate(bins)]
    sizes = [part.numel() - 1 for part in edges]
    place, kept = rt.zeros(rows.shape[0], dtype="int64"), rt.ones(rows.shape[0], dtype="bool")
    for dim, part in enumerate(edges):
        places, inside = bins_of(rows[:, dim], part)
        place, kept = place * sizes[dim] + places, kept & inside
    weights = rt.ones(rows.shape[0], dtype=input.dtype) if weight is None else weight.detach().reshape(-1)
    result = rt.zeros(math.prod(sizes), dtype=input.dtype)._accumulate(place[kept], weights[kept], "sum").reshape(tuple(sizes))
    if density:
        result = result / result.sum()
        for dim, part in enumerate(edges):
            result = result / diff(part).reshape((-1,) + (1,) * (count - dim - 1))
    return Histogram["histogramdd"](result, tuple(edges))


@both
def histogram(input, bins=100, *, range=None, weight=None, density=False):
    if not input.is_floating_point():
        raise RuntimeError(f"\"histogram_cpu\" not implemented for '{input.dtype}'")
    hist, edges = histogramdd(input.reshape(-1, 1), [bins], range=range, weight=weight, density=density)
    return Histogram["histogram"](hist, edges[0])


@both
def unique_consecutive(input, return_inverse=False, return_counts=False, dim=None):
    """Keeps only the first of equal neighbours."""
    rows = rows_along(input, dim)
    return groups(input, rows, rt.arange(rows.shape[0]), dim, return_inverse, return_counts)


# Writing to chosen elements


def reduce_at(input, positions, values, reduce, include_self=True):
    """Joins `values` with the elements of `input` at `positions`, counted along the rows."""
    if input.dtype != values.dtype:
        raise RuntimeError(f"expected the source to have the dtype {input.dtype}, but got {values.dtype}")
    if reduce == "sum" and include_self:
        return input._accumulate(positions, values, "sum")
    if reduce not in ("sum", "prod", "mean", "amax", "amin"):
        raise RuntimeError(f"reduce argument must be either sum, prod, mean, amax or amin, got {reduce}")
    x, y = input.detach(), values.detach()
    counts = rt.zeros(tuple(input.shape), dtype="int64")._accumulate(positions, rt.ones(tuple(values.shape), dtype="int64"), "sum")
    touched = counts > 0
    if reduce in ("sum", "mean"):
        total = (input if include_self else input.masked_fill(touched, 0))._accumulate(positions, values, "sum")
        if reduce == "sum":
            return total
        counts = (counts + include_self).masked_fill(~touched, 1)
        return total / counts.to(total.dtype) if inexact(total) else floor_divide(total, counts.to(total.dtype))
    if not include_self:
        # Each element that is written takes one of the values as its start.
        flat = x.reshape(-1).clone()
        flat[positions.reshape(-1)] = y.reshape(-1)
        start = x.masked_fill(touched, 1) if reduce == "prod" else flat.reshape(tuple(x.shape))
    else:
        start = x
    result = start._accumulate(positions, y, reduce)
    at = lambda whole: whole.reshape(-1)[positions]  # noqa: E731
    sums = lambda part, first: first._accumulate(positions, part.to(x.dtype), "sum")  # noqa: E731
    own = rt.ones_like(x) if include_self else (~touched).to(x.dtype)

    def backward(gradient, result, x, y):
        if reduce == "prod":
            zeros = sums(y == 0, (x == 0).to(x.dtype) * own)
            if is_grad_enabled() and bool(zeros.any()):
                return again(gradient, lambda x, y: products_at(x, positions, y, touched, include_self), x, y)
            # The derivative for each factor is the product of the others, which is 0 if one of them is.
            rest = result
            if bool(zeros.any()):
                rest = x.masked_fill((x == 0) | (own == 0), 1)._accumulate(positions, y.masked_fill(y == 0, 1), "prod")
            slope = lambda part, zeros, rest: rt.where(part == 0, rest * (zeros == 1), rest / part * (zeros == 0))  # noqa: E731
            return gradient * slope(x, zeros, rest) * own, at(gradient) * slope(y, at(zeros), at(rest))
        # Equal extremes share the gradient, in PyTorch also with an element that does not count.
        for_input, for_values = (x == result).to(x.dtype), (y == at(result)).to(x.dtype)
        shares = sums(for_values, for_input)
        return gradient * for_input / shares * own, at(gradient) * for_values / at(shares)

    function = lambda input, values: reduce_at(input, positions, values, reduce, include_self)  # noqa: E731
    return derived("scatter_reduce", function, result, [input, values], backward)


def products_at(x, positions, values, touched, include_self):
    """The products of `reduce_at` from multiplications alone, which have all derivatives also next to zeros."""
    if not positions.numel():
        return x * 1
    positions, values = positions.reshape(-1), values.reshape(-1)
    order = positions.argsort(stable=True)
    groups, counts = positions[order].unique_consecutive(return_counts=True)
    starts = counts.cumsum(0) - counts
    places = rt.arange(positions.numel()) - starts.repeat_interleave(counts)
    rows, width = rt.arange(groups.numel()).repeat_interleave(counts), int(counts.max())
    table = rt.ones(groups.numel(), width, dtype=x.dtype).index_put((rows, places), values[order])
    flat = x.reshape(-1)
    first = flat[groups] if include_self else rt.ones(groups.numel(), dtype=x.dtype)
    return flat.index_put((groups,), table.prod(1) * first).reshape(tuple(x.shape))


def gathered_places(input, dim, index, src):
    """The positions that `scatter` means, and the part of `src` that belongs to them."""
    if index.dtype not in ("int32", "int64") and index.numel():
        raise RuntimeError("scatter(): Expected dtype int32/int64 for index")
    if not index.numel():
        return index.reshape(-1), None if src is None else src.reshape(-1)[:0]
    places = places_of(input)
    if src is not None:
        if max(src.ndim, 1) != max(index.ndim, 1) or any(size > here for size, here in zip(index.shape, src.shape)):
            raise RuntimeError(f"Expected index {list(index.shape)} to be no larger than src {list(src.shape)}")
        src = src[tuple(slice(size) for size in index.shape)] if src.ndim and index.ndim else src.reshape(tuple(index.shape))
    return places.gather(dim, index), src


@both
def scatter_add(input, dim, index, src):
    return reduce_at(input, *gathered_places(input, dim, index, src), "sum")


@both
def scatter_reduce(input, dim, index, src, reduce, *, include_self=True):
    return reduce_at(input, *gathered_places(input, dim, index, src), reduce, include_self)


def row_places(name, input, dim, index, source):
    """The positions of whole parts along `dim`."""
    if index.ndim > 1 or index.dtype not in ("int32", "int64"):
        raise RuntimeError(f"{name}(): Index is supposed to be a vector of int32 or int64")
    places = places_of(input).index_select(dim, index.reshape(-1)) if input.ndim else places_of(input).reshape(1)[index.reshape(-1)]
    if source.ndim and input.ndim and source.shape != places.shape or source.numel() != places.numel():
        raise RuntimeError(f"{name}(): expected a source of the shape {list(places.shape)}, but got {list(source.shape)}")
    return places.reshape(tuple(source.shape)), source


@both
def index_add(input, dim, index, source, *, alpha=1):
    return reduce_at(input, *row_places("index_add", input, dim, index, source if alpha == 1 else source * alpha), "sum")


@both
def index_reduce(input, dim, index, source, reduce, *, include_self=True):
    return reduce_at(input, *row_places("index_reduce", input, dim, index, source), reduce, include_self)


def written_at(input, places, values):
    result = input.reshape(-1).clone()
    result[places.reshape(-1)] = values.reshape(-1)
    return result.reshape(tuple(input.shape))


@both
def index_put(input, indices, values, accumulate=False):
    if values.dtype != input.dtype:
        raise RuntimeError("Index put requires the source and destination dtypes match")
    places = places_of(input)[tuple(slice(None) if index is None else index for index in indices)]
    values = values.expand(*places.shape)
    return reduce_at(input, places, values, "sum") if accumulate else written_at(input, places, values)


@both
def put(input, index, source, accumulate=False):
    if index.dtype != "int64":
        raise RuntimeError("put_(): Expected a long tensor for index")
    if source.dtype != input.dtype:
        raise RuntimeError(f"put_(): self and source expected to have the same dtype, but got {input.dtype} and {source.dtype}")
    if source.numel() != index.numel():
        raise RuntimeError(f"put_(): Expected source and index to have the same number of elements, but got {source.numel()} and {index.numel()}")
    places = places_of(input).reshape(-1)[index.reshape(-1)]
    source = source.reshape(-1)
    result = reduce_at(input.reshape(-1), places, source, "sum") if accumulate else written_at(input, places, source)
    return result.reshape(tuple(input.shape))


@both
def masked_scatter(input, mask, source):
    if mask.dtype != "bool":
        raise RuntimeError(f"masked_scatter_ only supports boolean masks, but got mask with dtype {mask.dtype}")
    if source.dtype != input.dtype:
        raise RuntimeError(f"masked_scatter: expected self and source to have same dtypes but got {input.dtype} and {source.dtype}")
    shape = broadcast_shapes(input.shape, mask.shape)
    input, mask = input.expand(*shape), mask.expand(*shape)
    places = places_of(input)[mask]
    if places.numel() > source.numel():
        raise RuntimeError(f"Number of elements of source < number of ones in mask: {source.numel()} and {places.numel()}")
    return written_at(input, places, source.reshape(-1)[: places.numel()])


@both
def nonzero_static(input, *, size, fill_value=-1):
    """Exactly `size` rows of `nonzero`."""
    if size < 0:
        raise RuntimeError(f"nonzero_static: 'size' must be an non-negative integer, but got {size}")
    found = nonzero(input)[:size]
    return rt.cat([found, full((size - found.shape[0], input.ndim), fill_value, dtype="int64")], 0)


# New tensors


@only_function
def range_inclusive(start=0, end=None, step=1, *, dtype=None, device=None, requires_grad=False):
    """Like `arange`, but with the end."""
    if end is None:
        start, end = 0, start
    count = math.floor((end - start) / step) + 1
    return finish(rt.arange(count, dtype=dtype or rt.get_default_dtype()) * step + start, device, requires_grad)


FUNCTIONS["range"] = FUNCTIONS.pop("range_inclusive")


@only_function
def scalar_tensor(s, *, dtype=None, device=None, requires_grad=False):
    return tensor(s, dtype=dtype or rt.get_default_dtype(), device=device, requires_grad=requires_grad)


@only_function
def asarray(obj, *, dtype=None, device=None, copy=None, requires_grad=False):
    """Shares the memory only with tensors, not with arrays."""
    if isinstance(obj, Tensor):
        result = as_tensor(obj, dtype, device)
        if copy is False and result is not obj:
            raise ValueError("can't alias tensor with a different dtype.")
        result = result.clone() if copy and result is obj else result
        return result if result.requires_grad == requires_grad else result.detach().requires_grad_(requires_grad)
    if copy is False:
        raise ValueError("can't alias arbitrary sequence into a tensor.")
    return tensor(obj, dtype=dtype, device=device, requires_grad=requires_grad)


@only_function
def frombuffer(buffer, *, dtype, count=-1, offset=0, requires_grad=False):
    """A copy: unlike in PyTorch, later changes to the buffer do not reach the tensor."""
    dtype = DTYPES[as_dtype(dtype)]
    data = memoryview(buffer).cast("B")
    if not 0 <= offset < len(data):
        raise ValueError(f"offset ({offset} bytes) must be non-negative and no greater than buffer length ({len(data)} bytes) minus 1")
    if count < 0:
        if (len(data) - offset) % dtype.itemsize:
            raise ValueError(f"buffer size ({len(data)} bytes) minus offset must be a multiple of element size ({dtype.itemsize})")
        count = (len(data) - offset) // dtype.itemsize
    if count == 0 or offset + count * dtype.itemsize > len(data):
        raise ValueError(f"requested buffer length ({count} * {dtype.itemsize} bytes) after offset ({offset} bytes) must be positive and fit in the buffer")
    part = bytes(data[offset : offset + count * dtype.itemsize])
    return finish(Tensor._from_bytes(part, dtype, 0, [count], None), None, requires_grad)


@only_function
def empty_permuted(size, physical_layout, **options):
    if sorted(physical_layout) != list(builtin_range(len(size))):
        raise RuntimeError("Duplicate or missing dimensions in physical_layout")
    order = [physical_layout.index(dim) for dim in builtin_range(len(size))]
    return rt.empty(tuple(size[dim] for dim in physical_layout), **options).permute(tuple(order))


builtin_range = range


@only_function
def empty_strided(size, stride, **options):
    needed = 1 + sum((count - 1) * step for count, step in zip(size, stride)) if math.prod(size) else 0
    return finish(as_strided(rt.zeros(needed, dtype=options.pop("dtype", None) or rt.get_default_dtype()), size, stride), options.get("device"), options.get("requires_grad", False))


METHODS["new_empty_strided"] = lambda self, size, stride, **options: empty_strided(size, stride, **{"dtype": self.dtype, **options})


def window_of(formula, length, periodic, dtype):
    if length < 2:
        return rt.ones(length, dtype=dtype)
    count = length + bool(periodic)
    return formula(rt.arange(count, dtype="float64") / (count - 1))[:length].to(dtype)


def window(name, formula):
    """A window for signals. `periodic` leaves out the last number, which would repeat the first one."""

    def compute(window_length, periodic=True, *settings, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False, **named):
        dtype = as_dtype(dtype) or rt.get_default_dtype()
        if not DTYPES[dtype].is_floating_point:
            raise RuntimeError(f"{name} expects floating point dtypes, got: {dtype!r}")
        if window_length < 0:
            raise RuntimeError(f"{name} requires non-negative window_length, got window_length={window_length}")
        return finish(window_of(lambda places: formula(places, *settings, **named), window_length, periodic, dtype), device, requires_grad)

    compute.__name__ = name
    return only_function(compute)


def waves(places, *factors):
    """Cosines with these heights and signs that alternate."""
    return sum(factor * (-1) ** index * (2 * math.pi * index * places).cos() for index, factor in enumerate(factors))


window("hann_window", lambda places: waves(places, 0.5, 0.5))
window("hamming_window", lambda places, alpha=0.54, beta=0.46: waves(places, alpha, beta))
window("blackman_window", lambda places: waves(places, 0.42, 0.5, 0.08).clamp(min=0))
window("bartlett_window", lambda places: 1 - (2 * places - 1).abs())
window("kaiser_window", lambda places, beta=12.0: FUNCTIONS["i0"](beta * (1 - (2 * places - 1).square()).clamp(min=0).sqrt()) / FUNCTIONS["i0"](tensor(beta, dtype="float64")))


# Random numbers.


def in_range(accepted, message):
    """An error unless all numbers are; nan is not."""
    if not bool(accepted.all()):
        raise RuntimeError(message)


def without_slope(name, result, *inputs):
    """Random numbers, which do not follow a change of the inputs: their gradient is 0."""
    return with_slopes(name, lambda *_: result, result, inputs, lambda y, *_: [lambda: rt.zeros_like(y)] * len(inputs))


@only_function
def poisson(input, generator=None):
    if not input.is_floating_point():
        raise RuntimeError(f"\"poisson_cpu\" not implemented for '{input.dtype}'")
    rate = input.detach().double()
    in_range(rate >= 0, "invalid Poisson rate, expected rate to be non-negative")
    return without_slope("poisson", drawn(generator, rt._draw, "poisson", rate).to(input.dtype), input)


@only_function
def binomial(count, prob, generator=None):
    n, p = rt.broadcast_tensors(count.detach().double(), prob.detach().double())
    in_range((n >= 0) & (p >= 0) & (p <= 1), "binomial needs counts that are not negative and probabilities from 0 to 1")
    result = drawn(generator, rt._draw, "binomial", n, p).to(rt.promote_types(count.dtype, prob.dtype))
    return without_slope("binomial", result, count, prob)


def standard_gamma(input, generator=None):
    """Samples of the gamma distribution with the scale 1. Their gradient says how they move with the shape."""
    a = input.detach()
    result = drawn(generator, rt._draw, "gamma", a.double()).to(a.dtype).clamp(min=rt.finfo(a.dtype).tiny)
    return with_slopes("_standard_gamma", lambda _: result, result, [input], lambda y, x: [lambda: x._special_with(y, "gamma_slope")])


def sample_dirichlet(input, generator=None):
    """Positive numbers in the last dimension with the sum 1."""
    a = input.detach().double()
    # Without the smallest numbers, small shapes would give 0 / 0.
    result = drawn(generator, rt._draw, "gamma", a).clamp(min=rt.finfo(a.dtype).tiny)
    result = (result / result.sum(-1, True)).to(input.dtype).clamp(min=rt.finfo(input.dtype).tiny)

    def backward(gradient, x, a):
        # A change of one share takes from all others.
        gradient, x, a = gradient.double(), x.double(), a.double()
        slope = x._dirichlet_slope(a, a.sum(-1, True).expand(*a.shape).contiguous())
        return [slope * (gradient - (x * gradient).sum(-1, True))]

    return derived("_sample_dirichlet", lambda _: result, result, [input], backward)


def random_method(name, check, create):
    def compute(self, *settings, generator=None, **named):
        check(*settings, **named)
        if name != "geometric_" and not self.is_floating_point():
            raise RuntimeError(f"\"{name}\" not implemented for '{self.dtype}'")
        uniform = in_memory_order(self, lambda shape: drawn(generator, rt.rand, shape, dtype="float64"))
        return self.copy_(create(uniform, *settings, **named).to(self.dtype))

    METHODS[name] = compute


def check_positive(name, message):
    def check(*settings, **named):
        value = named.get(name, settings[-1] if settings else 1)
        if not value > 0:
            raise RuntimeError(message.format(value))

    return check


def check_share(p):
    if not 0 < p < 1:
        raise RuntimeError(f"geometric_ expects p to be in (0, 1), but got p={p}")


random_method("exponential_", check_positive("lambd", "exponential_ expects lambda > 0.0, but found lambda={}"), lambda uniform, lambd=1: -(-uniform).log1p() / lambd)
random_method("geometric_", check_share, lambda uniform, p: (uniform.log() / math.log1p(-p)).ceil().clamp(min=1))
random_method("cauchy_", check_positive("sigma", "cauchy_ expects sigma > 0.0, but found sigma={}"), lambda uniform, median=0, sigma=1: median + sigma * (math.pi * (uniform - 0.5)).tan())


@only_method
def log_normal_(self, mean=1, std=2, *, generator=None):
    if not std > 0:
        raise RuntimeError(f"log_normal_ expects std > 0.0, but found std={std}")

    def numbers(shape):
        zeros = rt.zeros(shape, dtype="float64")
        return drawn(generator, rt._draw, "normal", zeros + mean, zeros + std).exp()

    return self.copy_(in_memory_order(self, numbers))


@only_method
def random_(self, *limits, generator=None, **named):
    """Whole numbers from `from` to `to` - 1, or below the largest one that the dtype can count to."""
    real_only("random_", self)
    low, high = named.get("from", limits[0] if len(limits) > 1 else 0), named.get("to", limits[-1] if limits else None)
    if high is None and self.dtype in ("int32", "int64"):
        return self.copy_(in_memory_order(self, lambda shape: drawn(generator, rt._random_bits, self.dtype == "int64", list(shape))))
    if high is None:
        high = 2 if self.dtype == "bool" else 2 ** (FLOATS[self.dtype][0] + 1) + 1 if self.is_floating_point() else iinfo(self.dtype).max
        high += self.dtype != "bool" and not self.is_floating_point()
    if low >= high:
        raise RuntimeError(f"random_ expects 'from' to be less than 'to', but got from={low} >= to={high}")
    check_range(low, high, self.dtype)
    return self.copy_(in_memory_order(self, lambda shape: drawn(generator, rt.randint, low, high, shape)).to(self.dtype))


# Operations in place


@only_method
def float_power_(self, exponent):
    needed = "complex128" if self.is_complex() or (exponent.is_complex() if isinstance(exponent, Tensor) else isinstance(exponent, complex)) else "float64"
    if self.dtype != needed:
        raise RuntimeError(f"the base given to float_power_ has dtype {self.dtype} but the operation's result requires dtype {needed}")
    return written("float_power")(self, exponent)


@only_method
def fill_diagonal_(self, fill_value, wrap=False):
    if self.ndim < 2:
        raise RuntimeError("dimensions must larger than 1")
    if self.ndim > 2 and len(set(self.shape)) > 1:
        raise RuntimeError("all dimensions of input must be of equal length")
    count = min(self.shape)
    self[(rt.arange(count),) * self.ndim] = fill_value
    if wrap and self.ndim == 2:
        # The diagonal starts again one row below its end.
        rows, columns = self.shape
        for start in range(columns + 1, rows, columns + 1):
            self[start:].diagonal().fill_(fill_value)
    return self


@only_method
def resize_(self, *sizes, memory_format=None):
    """Another shape. It keeps the memory if that is large enough, or else copies the numbers and adds zeros."""
    if self.requires_grad:
        raise RuntimeError("cannot resize variables that require grad")
    sizes, first = tuple(listed(sizes)), self.storage_offset()
    if sizes == tuple(self.shape):
        return self
    if any(size < 0 for size in sizes):
        raise RuntimeError(f"requested resize to {list(sizes)}, but sizes cannot be negative")
    memory, count = self._storage()[first:], math.prod(sizes)
    if count > memory.numel():
        memory = rt.cat([memory, rt.zeros(count - memory.numel(), dtype=self.dtype)])
    self._replace(memory[:count].reshape(sizes), False)
    return self


@only_method
def resize_as_(self, the_template, memory_format=None):
    return resize_(self, tuple(the_template.shape))


@only_method
def map_(self, tensor, callable):
    return apply_(self, callable, tensor)


@only_method
def map2_(self, x, y, callable):
    return apply_(self, callable, x, y)


@only_method
def apply_(self, callable, *others):
    """Calls a Python function for each element. Only for tensors without gradients."""
    if tracked(self):
        raise RuntimeError("apply_ cannot be used on Variables that require grad.")
    rows = (item.detach().expand(tuple(self.shape)).reshape(-1).tolist() for item in (self, *others))
    return self.copy_(tensor([callable(*values) for values in zip(*rows)], dtype=self.dtype).reshape(tuple(self.shape)))


def at_once(name):
    """`x //= y` and similar ones, which change `x` itself."""

    def run(self, other):
        return getattr(self, name)(other)

    return run


@only_method
def __contains__(self, element):
    if not isinstance(element, (Tensor, int, float)):
        raise RuntimeError(f"Tensor.__contains__ only supports Tensor or scalar, but you passed in a {type(element)}.")
    return bool((element == self).any())


@only_method
def __index__(self):
    if self.is_floating_point() or self.numel() != 1:
        raise TypeError("only integer tensors of a single element can be converted to an index")
    return int(self)


@only_method
def __reversed__(self):
    return flip(self, 0) if self.ndim else self


# Control flow


@only_function
def cond(pred, true_fn, false_fn, operands=()):
    return (true_fn if bool(pred) else false_fn)(*operands)


@only_function
def while_loop(cond_fn, body_fn, carried_inputs):
    while bool(cond_fn(*carried_inputs)):
        carried_inputs = body_fn(*carried_inputs)
        carried_inputs = carried_inputs if isinstance(carried_inputs, tuple) else tuple(carried_inputs) if isinstance(carried_inputs, list) else (carried_inputs,)
    return carried_inputs


# The arguments that many functions have in common


def store(out, result):
    """Writes the result of a function into the tensors that `out` names."""
    if isinstance(result, (tuple, list)):
        parts = [store(place, part) for place, part in zip(out, result)]
        return result._make(parts) if hasattr(result, "_make") else type(result)(parts)
    if tracked(result) or tracked(out):
        raise RuntimeError("functions with out=... arguments don't support automatic differentiation, but one of the arguments requires grad.")
    if not can_cast(result.dtype, out.dtype):
        raise RuntimeError(f"result type {result.dtype} can't be cast to the desired output type {out.dtype}")
    if out.shape != result.shape:
        resize_(out, tuple(result.shape))
    return out.copy_(result)


def with_out(function):
    """Also takes `out`, and the names that NumPy uses."""

    @functools.wraps(function)
    def call(*args, out=None, **options):
        result = function(*args, **options)
        return result if out is None else store(out, result)

    return numpy_names(call)


def numpy_names(function):
    @functools.wraps(function)
    def call(*args, **options):
        if options:
            for name, other in (("axis", "dim"), ("keepdims", "keepdim")):
                if name in options:
                    options[other] = options.pop(name)
        return function(*args, **options)

    return call


# These calculate with their settings, or look at their types. `numpy.float32` would round each step.
WITH_PLAIN_NUMBERS = """cdist chunk cross dsplit hsplit vsplit logit logspace nanquantile quantile norm repeat_interleave roll tensor_split unfold unfold_copy
    unique unique_consecutive unsafe_chunk unsafe_split split pdist pairwise_distance uniform_ normal_ exponential_ cauchy_ log_normal_ geometric_ bernoulli_
    full full_like new_full fill fill_ fill_diagonal_ scatter scatter_ index_fill index_fill_
    gradient constant_pad_nd"""


def plain_number(value):
    """A number of NumPy as one of Python, also in lists."""
    if type(value) in (list, tuple):
        return type(value)(map(plain_number, value))
    return value.item() if type(value).__module__ == "numpy" and isinstance(value, numbers.Number) else value


def with_plain_numbers(function):
    @functools.wraps(function)
    def call(*args, **options):
        return function(*map(plain_number, args), **{name: plain_number(value) for name, value in options.items()})

    return call


def take_numbers_of_numpy():
    F, L = rt.nn.functional, rt.linalg
    several = "adaptive_avg_pool1d max_pool1d conv1d conv_transpose1d interpolate normalize pairwise_distance pdist unfold pad alpha_dropout feature_alpha_dropout rrelu cross_entropy"
    names = [(F, name) for name in several.split()] + [(L, name) for name in ("cross", "norm", "vector_norm")]
    names += [(place, name) for place in (rt, Tensor) for name in WITH_PLAIN_NUMBERS.split()]
    names += [(place, name) for place in (rt.fft, rt.signal.windows, rt.nn.init) for name in vars(place)]
    for place, name in names:
        function = getattr(place, name, None)
        if isinstance(function, types.FunctionType):
            function = with_plain_numbers(function)
            # Functions are pickled by name.
            if place is Tensor:
                function.__module__, function.__qualname__ = "rustorch", f"Tensor.{name}"
            elif place is L:
                function.__module__, function.__qualname__ = "rustorch.linalg", name
            setattr(place, name, function)


def grid_sampler(input, grid, interpolation_mode, padding_mode, align_corners, *, ndim=None):
    """`grid_sample` with numbers in place of names."""
    if interpolation_mode not in (0, 1, 2) or padding_mode not in (0, 1, 2):
        raise ValueError(f"grid_sampler(): the modes have to be 0, 1 or 2, but got {interpolation_mode} and {padding_mode}")
    if ndim and not input.ndim == grid.ndim == ndim:
        raise RuntimeError(f"grid_sampler(): expected {ndim}D input and grid, but got the sizes {list(input.shape)} and {list(grid.shape)}")
    modes, paddings = ("bilinear", "nearest", "bicubic"), ("zeros", "border", "reflection")
    return rt.nn.functional.grid_sample(input, grid, modes[interpolation_mode], paddings[padding_mode], align_corners)


def grid_sampler_2d(input, grid, interpolation_mode, padding_mode, align_corners):
    return grid_sampler(input, grid, interpolation_mode, padding_mode, align_corners, ndim=4)


def grid_sampler_3d(input, grid, interpolation_mode, padding_mode, align_corners):
    return grid_sampler(input, grid, interpolation_mode, padding_mode, align_corners, ndim=5)


@contextlib.contextmanager
def fork_rng(devices=None, enabled=True, device_type="cpu"):
    """Afterwards, the random numbers go on as if nothing inside had used any."""
    state = rt.get_rng_state()
    try:
        yield
    finally:
        if enabled:
            rt.set_rng_state(state)


def install():
    """The other names of functions, and the switches that change nothing here. Runs after everything else."""
    for name, others in OTHER_NAMES.items():
        for other in others.split():
            for place in (rt, Tensor):
                for ending in ("", "_") if place is Tensor else ("",):
                    if hasattr(place, name + ending):
                        setattr(place, other + ending, getattr(place, name + ending))
    for name in IN_PLACE_FUNCTIONS.split():
        setattr(rt, f"{name}_", lambda input, *args, method=f"{name}_", **options: getattr(input, method)(*args, **options))
    for name in COPIES.split():
        setattr(rt, f"{name}_copy", copied(getattr(Tensor, name)))
    for name in SCALAR_FIRST.split():
        setattr(rt, name, scalar_first(getattr(rt, name)))
    for name in {*FUNCTIONS, *PLAIN_FUNCTIONS, *WITH_OUT.split()}:
        if hasattr(rt, name):
            setattr(rt, name, with_out(getattr(rt, name)))
    F, nn = rt.nn.functional, rt.nn
    for name in FROM_FUNCTIONAL.split():
        setattr(rt, name, getattr(F, name))
    for name, order in WITH_CODES.items():
        setattr(rt, name, with_code(getattr(F, name), order.split()))
    for name in WITH_AXIS.split():
        setattr(Tensor, name, numpy_names(getattr(Tensor, name)))
    rt.instance_norm = lambda input, weight, bias, running_mean, running_var, use_input_stats, momentum, eps, cudnn_enabled=False: F.instance_norm(
        input, running_mean, running_var, weight, bias, use_input_stats, momentum, eps
    )
    rt.embedding = lambda weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False: F.embedding(
        indices, weight, None if padding_idx == -1 else padding_idx, scale_grad_by_freq=scale_grad_by_freq, sparse=sparse
    )
    rt.batch_norm = lambda input, weight, bias, running_mean, running_var, training, momentum, eps, cudnn_enabled=False: F.batch_norm(
        input, running_mean, running_var, weight, bias, training, momentum, eps
    )
    rt.dropout = lambda input, p, train: F.dropout(input, p, train)
    rt.adaptive_max_pool1d = lambda input, output_size: F.adaptive_max_pool1d(input, output_size, True)
    rt.max_pool1d_with_indices = lambda input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False: F.max_pool1d(
        input, kernel_size, stride, padding, dilation, ceil_mode, True
    )
    rt.ModuleDict, rt.ParameterDict = nn.ModuleDict, nn.ParameterDict
    rt.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {"__module__": "rustorch"})
    rt._standard_gamma, rt._sample_dirichlet = standard_gamma, sample_dirichlet
    rt.newaxis, rt.constant_pad_nd = None, lambda input, pad, value=0: F.pad(input, pad, "constant", value)
    rt.get_device = lambda input: -1
    rt.layout = rt.memory_format = str
    rt.get_default_device = lambda: rt.device("cpu")
    rt.set_default_device = lambda device: None if device is None else rt.device(device) and None
    rt.set_default_tensor_type = lambda kind: rt.set_default_dtype(getattr(kind, "dtype", {f"torch.{name}": dtype for dtype, name in TYPES.items()}.get(kind, kind)))
    rt.get_float32_matmul_precision, rt.get_num_interop_threads = lambda: "highest", lambda: 1
    rt.set_flush_denormal = lambda mode: False
    rt.is_inference_mode_enabled = lambda: False
    rt.get_rng_state, rt.set_rng_state = rt._generator_state, lambda new_state: rt._set_generator_state(new_state)
    submodule("random", fork_rng=fork_rng, **{name: getattr(rt, name) for name in ("manual_seed", "seed", "initial_seed", "get_rng_state", "set_rng_state")})
    rt.feature_dropout = lambda input, p, train: F.dropout2d(input, p, train)
    rt.grid_sampler, rt.grid_sampler_2d, rt.grid_sampler_3d = grid_sampler, grid_sampler_2d, grid_sampler_3d
    operators = {
        "__pos__": positive, "__lshift__": METHODS["bitwise_left_shift"], "__rshift__": METHODS["bitwise_right_shift"],
        "__rlshift__": lambda self, other: number(other, self) << self, "__rrshift__": lambda self, other: number(other, self) >> self,
        "__rdiv__": Tensor.__rtruediv__, "__idiv__": Tensor.div_, "__div__": Tensor.div, "__ifloordiv__": at_once("floor_divide_"), "__imod__": at_once("remainder_"),
        "__ipow__": at_once("pow_"), "__ilshift__": at_once("bitwise_left_shift_"), "__irshift__": at_once("bitwise_right_shift_"),
        "__array_priority__": 1000, "get_device": rt.get_device, "to_dense": lambda self, dtype=None: self.to(dtype) if dtype else self,
        "is_cpu": True, "is_quantized": False, "is_meta": False, "is_nested": False, "is_mkldnn": False, "is_xpu": False, "is_mps": False, "is_sparse_csr": False,
        "is_shared": lambda self: False, "share_memory_": lambda self: self, "is_distributed": lambda self: False, "volatile": False,
        "hardshrink": lambda self, lambd=0.5: F.hardshrink(self, lambd), "prelu": lambda self, weight: F.prelu(self, weight),
        "new": lambda self, *data: rt.tensor(*data, dtype=self.dtype) if data and not isinstance(data[0], int) else rt.zeros(*data or (0,), dtype=self.dtype),
        "dim_order": lambda self: tuple(range(self.ndim)), "is_set_to": lambda self, other: self is other,
        "mH": property(adjoint), "real": part(real), "imag": part(imag),
    }
    for name, value in operators.items():
        setattr(Tensor, name, value)


def copied(function):
    @functools.wraps(function)
    def call(input, *args, **options):
        result = function(input, *args, **options)
        return tuple(part.clone() for part in result) if isinstance(result, (tuple, list)) else result.clone()

    return call


def scalar_first(function):
    """Also for `rustorch.mul(2, x)`."""

    @functools.wraps(function)
    def call(input, *others, **options):
        if not isinstance(input, Tensor):
            other = others[0] if others else options.get("other", options.get("exponent"))
            input = number(input, other) if isinstance(other, Tensor) else tensor(input)
        return function(input, *others, **options)

    return call


SCALAR_FIRST = """add sub mul div true_divide floor_divide remainder fmod bitwise_and bitwise_or bitwise_xor"""
COPIES = """as_strided detach diagonal expand permute select split split_with_sizes squeeze t transpose unbind unfold unsqueeze view"""
IN_PLACE_FUNCTIONS = """abs acos acosh addmv arccos arccosh arcsin arcsinh arctan arctanh as_strided asin asinh atan atanh ceil clamp clamp_max clamp_min
clip conj_physical cos cosh deg2rad detach erf erfc exp exp2 expm1 fill fix floor frac gcd i0 index_put lcm ldexp log log10 log1p log2 logit nan_to_num
neg negative rad2deg reciprocal relu resize_as round rsqrt sigmoid sin sinc sinh sqrt square tan tanh trunc xlogy zero"""
# Those that are not in the lists of the other files.
WITH_OUT = """matmul cat stack where arange zeros ones empty full linspace eye rand randn randint randperm tril triu expm1 log1p log2 log10 tan atan argmax argmin"""
# Methods that also take `axis` and `keepdims`.
WITH_AXIS = """aminmax chunk count_nonzero cummax cummin cumprod cumprod_ cumsum cumsum_ diff kthvalue logcumsumexp logsumexp median mode nanmean
nanmedian nanquantile nansum quantile squeeze squeeze_ tensor_split topk unbind unsqueeze unsqueeze_"""
OTHER_NAMES = {
    "abs": "absolute", "acos": "arccos", "acosh": "arccosh", "asin": "arcsin", "asinh": "arcsinh", "atan": "arctan", "atan2": "arctan2",
    "atanh": "arctanh", "neg": "negative", "mul": "multiply", "div": "divide", "sub": "subtract", "gt": "greater", "ge": "greater_equal",
    "lt": "less", "le": "less_equal", "ne": "not_equal", "movedim": "moveaxis", "outer": "ger", "trunc": "fix", "vstack": "row_stack",
    "trapezoid": "trapz", "chunk": "unsafe_chunk", "split": "unsafe_split", "split_with_sizes": "unsafe_split_with_sizes", "narrow": "narrow_copy",
}
# Functions that are the same in `rustorch` and in `rustorch.nn.functional`.
FROM_FUNCTIONAL = """adaptive_avg_pool1d alpha_dropout avg_pool1d bilinear celu channel_shuffle conv1d conv2d conv3d conv_tbc conv_transpose1d
conv_transpose2d conv_transpose3d cosine_similarity feature_alpha_dropout group_norm hardshrink layer_norm max_pool1d
max_pool2d max_pool3d pairwise_distance pdist pixel_shuffle pixel_unshuffle prelu rms_norm rrelu selu threshold celu_ selu_ rrelu_ threshold_"""
# Those that take 0, 1 and 2 for the reductions "none", "mean" and "sum".
# Their arguments have another order than in `rustorch.nn.functional`.
WITH_CODES = {
    "binary_cross_entropy_with_logits": "input target weight pos_weight reduction", "cosine_embedding_loss": "input1 input2 target margin reduction",
    "ctc_loss": "log_probs targets input_lengths target_lengths blank reduction zero_infinity", "hinge_embedding_loss": "input target margin reduction",
    "kl_div": "input target reduction", "margin_ranking_loss": "input1 input2 target margin reduction",
    "poisson_nll_loss": "input target log_input full eps reduction", "triplet_margin_loss": "anchor positive negative margin p eps swap reduction",
}


def with_code(function, order):
    @functools.wraps(function)
    def call(*args, **options):
        if len(args) > len(order):
            raise TypeError(f"{function.__name__}() takes at most {len(order)} arguments")
        # Without a reduction, PyTorch 2.9.1 returns all losses here.
        options = {"reduction": 0, **options, **dict(zip(order, args))}
        return function(**{**options, "reduction": ("none", "mean", "sum")[options["reduction"]]})

    return call
