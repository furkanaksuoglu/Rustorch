"""More operations of tensors, combined from those in Rust. Gradients follow from the parts."""

import builtins
import functools
import math
import os
from collections import namedtuple

import rustorch._native as rt
from rustorch._tensors import DTYPES, PARTS, Tensor, as_dtype, drawn, floating, full, in_memory_order, in_single, inexact, is_grad_enabled, real_only, set_grad_enabled, tensor

METHODS = {}
FUNCTIONS = {}


def both(function):
    """`rustorch.name(x)` and `x.name()`."""
    METHODS[function.__name__] = FUNCTIONS[function.__name__] = function
    return function


def only_function(function):
    FUNCTIONS[function.__name__] = function
    return function


def only_method(function):
    METHODS[function.__name__] = function
    return function


def position(dim, ndim):
    """`dim` counted from the front."""
    ndim = ndim or 1
    if not -ndim <= dim < ndim:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})")
    return dim % ndim


def along(dim, ndim, index):
    """The key that applies `index` to one dimension."""
    return (slice(None),) * position(dim, ndim) + (index,)


# Division and rounding


native_round, native_multinomial = Tensor.round, Tensor.multinomial


@both
def multinomial(input, num_samples, replacement=False, *, generator=None):
    return drawn(generator, native_multinomial, input, num_samples, replacement)


def tracked(*values):
    return is_grad_enabled() and any(isinstance(value, Tensor) and value.requires_grad for value in values)


def plain(value):
    return value.detach() if isinstance(value, Tensor) else value


def again(gradient, compute, *inputs):
    """The gradients of `compute(*inputs)`, a slower way with operations that have all derivatives."""
    # Other names for the inputs, because one can come from another.
    inputs = [input._with_gradient_of(input) for input in inputs]
    needed = [input for input in inputs if input.requires_grad]
    found = iter(rt.autograd.grad(compute(*inputs), needed, gradient, create_graph=True, allow_unused=True))
    return [next(found) if input.requires_grad else None for input in inputs]


def node_name(name):
    """How PyTorch calls the node of a function."""
    return "".join(part[:1].upper() + part[1:] for part in name.split("_")) + "Backward0"


def derived(name, function, result, inputs, backward, numbers="real"):
    """`result`, which was computed from `inputs` without a graph, with a gradient.

    `backward(gradient, result, *inputs)` returns a gradient or None for each input. For gradients of gradients, these
    tensors have a graph, and `function(*inputs)` gives the result again, so both may only use operations with a gradient.

    `numbers` says for which ones the formula is right: "real", or "holomorphic" if it multiplies by a derivative in the
    sense of complex analysis, or "any" if it is the gradient for complex numbers too."""
    if not tracked(*inputs):
        return result
    if any(value.is_complex() for value in (result, *inputs)):
        if numbers == "real":
            return result._without_derivative(inputs, f"{name} of complex numbers")
        if numbers == "holomorphic":
            formula_of, mirrored = backward, lambda value: None if value is None else value.conj()  # noqa: E731
            backward = lambda gradient, *values: list(map(mirrored, formula_of(gradient.conj(), *values)))  # noqa: E731
    kept, known = [rt._keep(input) for input in inputs], rt._keep(result)

    def formula(gradient):
        values = [value() for value in kept]
        return backward(gradient, function(*values) if is_grad_enabled() else known(), *values)

    return result._with_backward(list(inputs), formula, node_name(name))


def divide(kind, a, b, reversed=False):
    if not isinstance(a, Tensor):
        a, b, reversed = b, a, True
    return a.detach()._divide(plain(b), kind, reversed)


@both
def floor_divide(input, other):
    return divide("floor_divide", input, other)


@both
def remainder(input, other):
    result = divide("remainder", input, other)
    # The values are exact, which the difference is not for large numbers.
    return result._with_gradient_of(input - other * divide("floor_divide", input, other)) if tracked(input, other) else result


@both
def fmod(input, other):
    result = divide("fmod", input, other)
    return result._with_gradient_of(input - other * trunc(plain(input) / plain(other))) if tracked(input, other) else result


@both
def true_divide(input, other):
    return input / other


def check_alpha(alpha, *values):
    highest = builtins.max(kind(value.dtype) if isinstance(value, Tensor) else 3 if isinstance(value, complex) else 2 * isinstance(value, float) for value in values)
    if isinstance(alpha, complex) and highest < 3:
        raise RuntimeError("For non-complex input tensors, argument alpha must not be a complex number.")
    if isinstance(alpha, float) and highest < 2:
        raise RuntimeError("For integral input tensors, argument alpha must not be a floating point number.")


@both
def add(input, other, *, alpha=1):
    check_alpha(alpha, input, other)
    return input + (other if alpha == 1 else other * alpha)


@both
def sub(input, other, *, alpha=1):
    check_alpha(alpha, input, other)
    return input - (other if alpha == 1 else other * alpha)


@both
def div(input, other, *, rounding_mode=None):
    if rounding_mode not in (None, "floor", "trunc"):
        raise RuntimeError(f"div expected rounding_mode to be one of None, 'trunc', or 'floor' but found '{rounding_mode}'")
    if rounding_mode is None:
        return input / other
    if rounding_mode == "floor":
        result = floor_divide(input, other)
    elif any(isinstance(value, float) or isinstance(value, Tensor) and value.is_floating_point() for value in (input, other)):
        result = trunc(plain(input) / plain(other))
    else:
        result = divide("floor_divide", plain(input) - divide("fmod", input, other), other)
    # The same values, with the gradient 0.
    return rt.where(rt.ones_like(result, dtype="bool"), result, input * 0 + other * 0) if tracked(input, other) else result


@both
def pow(input, exponent):
    return input**exponent


@only_method
@in_single
def round(self, *, decimals=0):
    if decimals == 0:
        return native_round(self)
    return native_round(self * 10**decimals) / 10**decimals if decimals > 0 else native_round(self / 10**-decimals) * 10**-decimals


@both
def trunc(input):
    real_only("trunc", input)
    if not input.is_floating_point() and input.dtype != "bool":
        return input.clone()
    return rt.where(input < 0, input.ceil(), input.floor())


@both
def frac(input):
    return input - trunc(input)


@both
def sign(input):
    if input.dtype == "bool":
        return input.clone()
    x = input.detach()
    result = (x > 0).to(x.dtype) - (x < 0).to(x.dtype)
    return result._with_gradient_of(input.masked_fill(~x.isfinite(), 0) * 0) if tracked(input) else result


@both
def logical_xor(input, other):
    return (input != 0) != (other != 0)


# Elementwise


@both
def rsqrt(input):
    return 1 / input.sqrt()


@both
def exp2(input):
    return 2.0**input


@both
@in_single
def lerp(input, end, weight):
    return input + weight * (end - input)


def in_one_dtype(*tensors):
    """In the dtype of the result, so that nothing rounds before. Tensors without dimensions follow other rules."""
    if len({value.dtype for value in tensors}) == 1 or not all(value.ndim for value in tensors):
        return tensors
    dtype = functools.reduce(rt.promote_types, (value.dtype for value in tensors))
    return [value.to(dtype) for value in tensors]


@both
@in_single
def addcmul(input, tensor1, tensor2, *, value=1):
    input, tensor1, tensor2 = in_one_dtype(input, tensor1, tensor2)
    return input + value * tensor1 * tensor2


@both
@in_single
def addcdiv(input, tensor1, tensor2, *, value=1):
    input, tensor1, tensor2 = in_one_dtype(input, tensor1, tensor2)
    return input + value * tensor1 / tensor2


@both
def clamp_min(input, min):
    return input.clamp(min=min)


@both
def clamp_max(input, max):
    return input.clamp(max=max)


@both
def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    if input.is_complex():
        return rt.complex(*(nan_to_num(part, nan, posinf, neginf) for part in (input.real, input.imag)))
    if not input.is_floating_point():
        return input.clone()
    limit = finfo(input.dtype).max
    input = input.masked_fill(input.isnan(), nan or 0.0)
    input = input.masked_fill(input == math.inf, limit if posinf is None else posinf)
    return input.masked_fill(input == -math.inf, -limit if neginf is None else neginf)


# Products


@both
def dot(input, other):
    """The sum of the products. `vdot` takes the conjugate of the first tensor, this function does not."""
    if input.ndim != 1 or other.ndim != 1:
        raise RuntimeError(f"1D tensors expected, but got {input.ndim}D and {other.ndim}D tensors")
    return input @ other


@both
def mv(input, vec):
    return input @ vec


@both
def outer(input, vec2):
    return input.unsqueeze(1) * vec2


def one_term(term, operand, dots):
    """The label of each dimension of an operand of `einsum`. Those of `...` are numbers."""
    front, found, back = term.partition("...")
    extra = operand.ndim - len(front) - len(back)
    if extra < 0 or extra and not found:
        raise RuntimeError(f"einsum(): the number of subscripts in '{term}' does not match the {operand.ndim} dimensions of its operand")
    labels = list(front) + list(range(dots - extra, dots)) + list(back)
    for label in [label for label in labels if labels.count(label) > 1]:
        while labels.count(label) > 1:
            first = labels.index(label)
            second = labels.index(label, first + 1)
            operand = diagonal(operand, 0, first, second)
            del labels[second], labels[first]
            labels.append(label)
    return labels, operand


@only_function
def einsum(equation, *operands):
    operands = list(operands[0]) if len(operands) == 1 and isinstance(operands[0], (list, tuple)) else list(operands)
    inputs, arrow, output = equation.replace(" ", "").partition("->")
    terms = inputs.split(",")
    if len(terms) != len(operands):
        raise RuntimeError(f"einsum(): {len(terms)} subscripts were given for {len(operands)} operands")
    dots = max(operand.ndim - len(term.replace("...", "")) for term, operand in zip(terms, operands))
    parts = [one_term(term, operand, dots if "..." in term else 0) for term, operand in zip(terms, operands)]
    letters = [label for term in terms for label in term.replace("...", "")]
    if arrow:
        front, found, back = output.partition("...")
        wanted = list(front) + (list(range(dots)) if found else []) + list(back)
    else:
        wanted = list(range(dots)) if "..." in inputs else []
        wanted += sorted(label for label in set(letters) if letters.count(label) == 1)
    unknown = [label for label in wanted if isinstance(label, str) and label not in letters]
    if unknown or len(set(wanted)) != len(wanted):
        raise RuntimeError(f"einsum(): the output '{output}' must have each subscript once, and only those of the operands")
    labels, result = parts[0]
    for index, (others, operand) in enumerate(parts[1:], 2):
        needed = set(wanted).union(*(rest for rest, _ in parts[index:]))
        labels, result = contract(labels, result, others, operand, needed)
    summed = [place for place, label in enumerate(labels) if label not in wanted]
    result = result.sum(tuple(summed)) if summed else result
    labels = [label for label in labels if label in wanted]
    return result.permute(*(labels.index(label) for label in wanted)) if labels != wanted else result


def contract(left, a, right, b, needed):
    """The product of two operands, summed over the labels that are not `needed` any more."""
    for labels, others in ((left, right), (right, left)):
        extra = [place for place, label in enumerate(labels) if label not in others and label not in needed]
        if extra and labels is left:
            a, left = a.sum(tuple(extra)), [label for place, label in enumerate(left) if place not in extra]
        elif extra:
            b, right = b.sum(tuple(extra)), [label for place, label in enumerate(right) if place not in extra]
    if a.dtype != b.dtype:
        dtype = rt.promote_types(a.dtype, b.dtype)  # Sums of small integers are int64.
        a, b = a.to(dtype), b.to(dtype)
    batch = [label for label in left if label in right and label in needed]
    summed = [label for label in left if label in right and label not in needed]
    rows = [label for label in left if label not in right]
    columns = [label for label in right if label not in left]
    a = a.permute(*(left.index(label) for label in batch + rows + summed)) if left else a
    b = b.permute(*(right.index(label) for label in batch + summed + columns)) if right else b
    count, before = len(batch), len(batch) + len(rows)
    middle = len(batch) + len(summed)
    row_sizes, column_sizes = tuple(a.shape[count:before]), tuple(b.shape[middle:])
    if tuple(a.shape[before:]) != tuple(b.shape[count:middle]):
        raise RuntimeError(f"einsum(): the operands do not broadcast: {tuple(a.shape)} and {tuple(b.shape)}")
    inner = math.prod(a.shape[before:])
    a, b = a.reshape(*a.shape[:count], math.prod(row_sizes), inner), b.reshape(*b.shape[:count], inner, math.prod(column_sizes))
    product = a @ b if summed else a * b  # Matrix products do not exist for bool.
    return batch + rows + columns, product.reshape((*product.shape[:count], *row_sizes, *column_sizes))


# Shapes


@both
def movedim(input, source, destination):
    sources = [source] if isinstance(source, int) else list(source)
    places = [destination] if isinstance(destination, int) else list(destination)
    sources, places = ([position(dim, input.ndim) for dim in dims] for dims in (sources, places))
    order = [dim for dim in range(input.ndim) if dim not in sources]
    for place, dim in sorted(zip(places, sources)):
        order.insert(place, dim)
    return input.permute(tuple(order))


@both
def swapaxes(input, axis0, axis1):
    return input.transpose(axis0, axis1)


@both
def swapdims(input, dim0, dim1):
    return input.transpose(dim0, dim1)


@both
def unflatten(input, dim, sizes):
    dim = position(dim, input.ndim)
    return input.reshape((*input.shape[:dim], *sizes, *input.shape[dim + 1 :]))


@both
def tile(input, *args, dims=None):
    dims = listed(args, dims)
    return input.repeat((1,) * (input.ndim - len(dims)) + tuple(dims)) if dims or input.ndim else input.clone()


@both
def broadcast_to(input, size):
    return input.expand(tuple(size))


@only_function
def broadcast_tensors(*tensors):
    tensors = listed(tensors)
    size = broadcast_shapes(*(tensor.shape for tensor in tensors))
    return tuple(tensor.expand(tuple(size)) for tensor in tensors)


@only_function
def broadcast_shapes(*shapes):
    shapes, sizes = [(shape,) if isinstance(shape, int) else shape for shape in shapes], []
    for index in range(1, max(map(len, shapes), default=0) + 1):
        found = {shape[-index] for shape in shapes if len(shape) >= index} - {1}
        if len(found) > 1:
            raise RuntimeError("Shape mismatch: objects cannot be broadcast to a single shape")
        sizes.insert(0, found.pop() if found else 1)
    return rt.Size(sizes)


@both
def unbind(input, dim=0):
    return tuple(input[along(dim, input.ndim, index)] for index in range(input.shape[dim]))


@both
def select(input, dim, index):
    return input[along(dim, input.ndim, index)]


@both
def narrow(input, dim, start, length):
    start = int(start)
    start = start + input.shape[dim] if start < 0 else start
    if length < 0 or start + length > input.shape[dim]:
        raise RuntimeError(f"start ({start}) + length ({length}) exceeds dimension size ({input.shape[dim]}).")
    return input[along(dim, input.ndim, slice(start, start + length))]


def listed(values, named=None):
    """The numbers of `f(1, 2)`, `f((1, 2))` or `f(dims=(1, 2))`."""
    values = values if named is None else (named,)
    return tuple(values[0]) if len(values) == 1 and isinstance(values[0], (tuple, list)) else values


@both
def flip(input, *args, dims=None):
    dims = listed(args, dims)
    if len({position(dim, input.ndim) for dim in dims}) < len(dims):
        raise RuntimeError("a dim appears multiple times in the list of dims")
    for dim in dims:
        if input.ndim:
            input = input[along(dim, input.ndim, rt.arange(input.shape[dim] - 1, -1, -1))]
    return input if dims and input.ndim else input.clone()


@both
def fliplr(input):
    return flip(input, 1)


@both
def flipud(input):
    return flip(input, 0)


@both
def rot90(input, k=1, dims=(0, 1)):
    first, second = dims
    if k % 4 == 2:
        return flip(input, first, second)
    return input.clone() if k % 4 == 0 else flip(input, second if k % 4 == 1 else first).transpose(first, second)


@both
def roll(input, shifts, dims=None):
    if not input.ndim:
        if dims not in (None, ()):
            raise IndexError(f"Dimension specified as {dims} but tensor has no dimensions")
        return input.clone()
    if dims is None or dims == ():
        return roll(input.flatten(), shifts, 0).reshape(tuple(input.shape))
    shifts, dims = ([value] if isinstance(value, int) else value for value in (shifts, dims))
    if len(shifts) != len(dims):
        raise RuntimeError(f"shifts and dimensions must align. shifts: {len(shifts)}, dims:{len(dims)}")
    for shift, dim in zip(shifts, dims):
        size = input.shape[position(dim, input.ndim)]
        if size:
            cut = size - shift % size
            input = rt.cat([input[along(dim, input.ndim, part)] for part in (slice(cut, None), slice(0, cut))], dim)
    return input


@both
def repeat_interleave(input, repeats=None, dim=None, *, output_size=None):
    if repeats is None:  # Then `input` has the repeats of 0, 1, 2 ...
        return repeat_interleave(rt.arange(input.shape[0]), input, 0, output_size=output_size).to(input.dtype)
    if dim is None or not input.ndim:
        position(dim or 0, 0)
        input, dim = input.reshape(-1), 0
    size = input.shape[dim]
    if isinstance(repeats, Tensor) and repeats.dtype not in ("int32", "int64"):
        raise RuntimeError(f"repeats has to be Long or Int tensor, but got {repeats.dtype}")
    counts = repeats.detach().reshape(-1) if isinstance(repeats, Tensor) else tensor([repeats] if isinstance(repeats, int) else list(repeats), dtype="int64")
    counts = counts.expand(size) if counts.numel() == 1 else counts
    if counts.numel() != size:
        raise RuntimeError("repeats must have the same size as input along dim")
    if size and int(counts.min()) < 0:
        raise RuntimeError("repeats can not be negative")
    ends = counts.contiguous().cumsum(0)
    total = int(ends[-1]) if size else 0
    if output_size not in (None, total):
        raise RuntimeError(f"allocated size does not match required size: {output_size} instead of {total}")
    return input[along(dim, input.ndim, ends._searchsorted(rt.arange(total), True))]


@both
def unfold_dimension(input, dimension, size, step):
    dim = position(dimension, input.ndim)
    if not input.ndim:
        input = input.reshape(1)
        return unfold_dimension(input, 0, size, step).reshape(size)
    if size > input.shape[dim] or step <= 0:
        raise RuntimeError(f"maximum size for tensor at dimension {dim} is {input.shape[dim]} but size is {size}")
    if not size:
        return input.new_zeros((*input.shape[:dim], input.shape[dim] // step + 1, *input.shape[dim + 1 :], 0))
    starts = rt.arange(0, input.shape[dim] - size + 1, step)
    windows = input[along(dim, input.ndim, starts.unsqueeze(1) + rt.arange(size))]
    return movedim(windows, dim + 1, -1)


METHODS["unfold"] = METHODS.pop("unfold_dimension")
del FUNCTIONS["unfold_dimension"]


@both
def tensor_split(input, indices_or_sections=None, dim=0, *, indices=None, sections=None):
    given = next((value for value in (indices_or_sections, indices, sections) if value is not None), None)
    given = given.tolist() if isinstance(given, Tensor) else given
    if not input.ndim:
        raise RuntimeError("tensor_split expected at least a 1-dimensional tensor, but got a tensor with 0 dims")
    size = input.shape[dim]
    if isinstance(given, int):
        if given <= 0:
            raise RuntimeError(f"number of sections must be larger than 0, got {given}")
        small, larger = divmod(size, given)
        ends = [small * index + builtins.min(index, larger) for index in range(1, given)]
    else:
        ends = list(given)
    return tuple(input[along(dim, input.ndim, slice(start, end))] for start, end in zip([None, *ends], [*ends, None]))


def at_least(count):
    def grow(input):
        while input.ndim < count:
            input = input.unsqueeze(0 if input.ndim != 2 else 2)
        return input

    return grow


def grown(name, count):
    def grow(*tensors):
        several = len(tensors) != 1 or isinstance(tensors[0], (tuple, list))
        results = tuple(at_least(count)(item) for item in listed(tensors))
        return results if several else results[0]

    FUNCTIONS[name] = grow


grown("atleast_1d", 1)
grown("atleast_2d", 2)
grown("atleast_3d", 3)


@only_function
def hstack(tensors):
    tensors = [at_least(1)(item) for item in tensors]
    return rt.cat(tensors, 0 if tensors[0].ndim == 1 else 1)


@only_function
def vstack(tensors):
    return rt.cat([at_least(2)(item) for item in tensors], 0)


@only_function
def column_stack(tensors):
    return rt.cat([item.reshape(-1, 1) if item.ndim < 2 else item for item in tensors], 1)


@only_function
def meshgrid(*tensors, indexing="ij"):
    tensors = list(tensors[0]) if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)) else list(tensors)
    if indexing not in ("ij", "xy"):
        raise RuntimeError(f"meshgrid: indexing must be one of \"xy\" or \"ij\", but received: {indexing}")
    swap = indexing == "xy" and len(tensors) > 1
    if swap:
        tensors[0], tensors[1] = tensors[1], tensors[0]
    sizes = [item.numel() for item in tensors]
    grids = [item.reshape(*(-1 if place == index else 1 for place in range(len(sizes)))).expand(*sizes) for index, item in enumerate(tensors)]
    if swap:
        grids[0], grids[1] = grids[1], grids[0]
    return tuple(grids)


# Diagonals


@both
def diagonal(input, offset=0, dim1=0, dim2=1):
    """A view of the diagonals, as the last dimension."""
    first, second = position(dim1, input.ndim), position(dim2, input.ndim)
    if first == second:
        raise RuntimeError(f"diagonal dimensions cannot be identical {dim1}, {dim2}")
    others = [dim for dim in range(input.ndim) if dim not in (first, second)]
    count = max(0, min(input.shape[first] + min(offset, 0), input.shape[second] - max(offset, 0)))
    start = [0] * input.ndim
    if count:
        start[first], start[second] = -min(offset, 0), max(offset, 0)
    steps = [[int(dim == other) for dim in range(input.ndim)] for other in others]
    steps.append([int(dim in (first, second)) for dim in range(input.ndim)])
    return input._combined_view(start, [*(input.shape[dim] for dim in others), count], steps)


@both
def diag(input, diagonal=0):
    if input.ndim == 2:
        return FUNCTIONS["diagonal"](input, diagonal).clone()
    if input.ndim != 1:
        raise RuntimeError("diag(): Supports 1D or 2D tensors. Got a different number of dimensions")
    size = input.shape[0] + abs(diagonal)
    index = rt.arange(input.shape[0])
    result = rt.zeros(size, size, dtype=input.dtype)
    result[index - min(diagonal, 0), index + max(diagonal, 0)] = input
    return result


@both
def trace(input):
    if input.ndim != 2:
        raise RuntimeError("trace: expected a matrix")
    return diagonal(input).sum()


def triangle(keep):
    def indices(row, col, offset=0, *, dtype="int64", device=None):
        return rt.stack(nonzero(keep(rt.ones(row, col, dtype="int64"), offset), as_tuple=True)).to(dtype)

    return indices


FUNCTIONS["tril_indices"] = triangle(lambda ones, offset: rt.tril(ones, offset))
FUNCTIONS["triu_indices"] = triangle(lambda ones, offset: rt.triu(ones, offset))


# Choosing elements


@both
def index_select(input, dim, index):
    if index.dtype not in ("int32", "int64"):
        raise RuntimeError("index_select(): Expected dtype int32 or int64 for index")
    if index.ndim > 1:
        raise IndexError("index_select(): Index is supposed to be a vector")
    if not input.ndim:
        position(dim, 0)
        return input.reshape(1)[index.reshape(-1)].reshape(())
    return input[along(dim, input.ndim, index.reshape(-1))]


@both
def masked_select(input, mask):
    if mask.dtype != "bool":
        raise RuntimeError("masked_select: expected BoolTensor for mask")
    shape = tuple(broadcast_shapes(input.shape, mask.shape))
    return input.expand(shape)[mask.expand(shape)].reshape(-1)


@both
def nonzero(input, *, as_tuple=False):
    if not input.numel():
        parts = [rt.zeros(0, dtype="int64")] * input.ndim
        return tuple(parts) if as_tuple else rt.zeros(0, input.ndim, dtype="int64")
    flat = (input != 0).reshape(-1)
    places, parts = rt.arange(flat.numel())[flat], []
    for size in reversed(input.shape):
        parts.insert(0, places._divide(size, "remainder", False))
        places = places._divide(size, "floor_divide", False)
    if as_tuple:
        return tuple(parts) if input.ndim else nonzero(input.reshape(1), as_tuple=True)
    return rt.stack(parts, 1) if parts else rt.zeros(int(flat.sum()), 0, dtype="int64")


@both
def argwhere(input):
    return nonzero(input)


@both
def count_nonzero(input, dim=None):
    return (input != 0).sum(dim)


@both
def take_along_dim(input, indices, dim=None):
    if indices.dtype != "int64":
        raise RuntimeError(f"torch.take_along_dim(): dtype of indices should be Long but got {indices.dtype}")
    if dim is None:
        return input.reshape(-1).gather(0, indices.reshape(-1))
    dim = position(dim, input.ndim)
    shape = broadcast_shapes(*(tuple(1 if place == dim else size for place, size in enumerate(item.shape)) for item in (input, indices)))
    sizes = [(*shape[:dim], item.shape[dim], *shape[dim + 1 :]) for item in (input, indices)]
    return input.expand(*sizes[0]).gather(dim, indices.expand(*sizes[1]))


@both
def take(input, index):
    if index.dtype != "int64":
        raise RuntimeError(f"take(): Expected a long tensor for index, but got {index.dtype}")
    return input.reshape(-1)[index]


def grid(index, dim):
    """The key for the elements that `gather` and `scatter` mean."""
    key = [rt.arange(size).reshape(*(-1 if place == other else 1 for other in range(index.ndim))) for place, size in enumerate(index.shape)]
    key[dim] = index
    return tuple(key)


@only_method
def scatter_(self, dim, index, src=None, *, value=None, reduce=None):
    src = value if src is None else src
    if index.dtype not in ("int32", "int64") and index.numel():
        raise RuntimeError("scatter(): Expected dtype int32/int64 for index")
    if isinstance(src, Tensor) and src.dtype != self.dtype:
        raise RuntimeError("scatter(): Expected self.dtype to be equal to src.dtype")
    dim = position(dim, self.ndim)
    if reduce is not None:
        if reduce not in ("add", "multiply"):
            raise RuntimeError("reduce argument must be either add or multiply.")
        src = src if isinstance(src, Tensor) else full(tuple(index.shape), src, dtype=self.dtype)
        return update(self, FUNCTIONS["scatter_reduce"](self, dim, index, src, {"add": "sum", "multiply": "prod"}[reduce]))
    if not index.numel():
        return self
    if isinstance(src, Tensor) and src.ndim and index.ndim:
        src = src[tuple(slice(size) for size in index.shape)]
    size = self.shape[dim] if self.ndim else 1
    if int(index.min()) < 0 or int(index.max()) >= size:
        raise RuntimeError(f"index out of bounds for dimension {dim} with size {size}")
    if not self.ndim:
        self[...] = src.reshape(-1)[-1] if isinstance(src, Tensor) else src
        return self
    index = index if index.ndim else index.reshape(1)
    self[grid(index, dim)] = src
    return self


@both
def scatter(input, dim, index, src=None, *, value=None, reduce=None):
    return scatter_(input.clone(), dim, index, src, value=value, reduce=reduce)


@only_method
def masked_fill_(self, mask, value):
    return update(self, self.masked_fill(mask, value))


@only_method
def index_fill_(self, dim, index, value):
    if isinstance(value, Tensor) and value.ndim:
        raise RuntimeError(f"index_fill_ only supports a 0-dimensional value tensor, but got tensor with {value.ndim} dimension(s).")
    if index.ndim > 1 or index.dtype != "int64":
        raise IndexError("index_fill_(): Expected dtype int64 for index.")
    key = along(dim, self.ndim, index.reshape(-1))
    if self.ndim:
        # The gradient of `value` counts each place once.
        self[along(dim, self.ndim, unique(index)) if tracked(value) else key] = value
    elif index.numel():
        self[...] = value
    return self


@both
def index_fill(input, dim, index, value):
    return index_fill_(input.clone(), dim, index, value)


@only_method
def index_copy_(self, dim, index, source):
    if source.dtype != self.dtype:
        raise RuntimeError(f"index_copy_(): self and source expected to have the same dtype, but got (self) {self.dtype} and (source) {source.dtype}")
    if index.ndim > 1 or index.dtype != "int64":
        raise IndexError("index_copy_(): Expected a long vector for index")
    dim = position(dim, self.ndim)
    if source.ndim and self.ndim:
        wanted = (*self.shape[:dim], index.numel(), *self.shape[dim + 1 :])
        if tuple(source.shape) != wanted:
            raise RuntimeError(f"index_copy_(): expected a source of the shape {list(wanted)}, but got {list(source.shape)}")
    if self.ndim:
        self[along(dim, self.ndim, index.reshape(-1))] = source
    elif index.numel():
        self[...] = source.reshape(-1)[-1]
    return self


@both
def index_copy(input, dim, index, source):
    return index_copy_(input.clone(), dim, index, source)


# Reductions


def shifted(input, dim, step, value):
    """`input` moved by `step` along `dim`, with `value` in the places that become free."""
    shape = list(input.shape)
    shape[dim] = step
    kept = input[along(dim, input.ndim, slice(0, input.shape[dim] - step))]
    return rt.cat([full(tuple(shape), value, dtype=input.dtype), kept], dim)


def cumulative(input, dim, join, start, dtype):
    input = input.to(dtype) if dtype else input if inexact(input) else input.to("int64")
    if not input.ndim or not input.numel():
        return input.clone()
    dim, step = position(dim, input.ndim), 1
    # Each round doubles how many elements are joined.
    result = input
    while step < input.shape[dim]:
        result, step = join(result, shifted(result, dim, step, start)), step * 2
    return result.clone() if result is input else result


@both
def cumsum(input, dim, *, dtype=None):
    input = input.to(dtype) if dtype else input if inexact(input) else input.to("int64")
    return input._cumsum(dim).to(input.dtype)


@both
def cumprod(input, dim, *, dtype=None):
    return cumulative(input, dim, lambda a, b: a * b, 1, dtype)


@both
@in_single
def logsumexp(input, dim, keepdim=False):
    input = floating(input)
    if not input.numel():
        return input.exp().sum(dim, keepdim).log()
    highest = input.detach().real.amax(dim, True)
    highest = highest.masked_fill(highest.isfinite().logical_not(), 0)
    result = (input - highest).exp().sum(dim, True).log() + highest
    return result if keepdim else squeezed(result, dim)


def squeezed(tensor, dim):
    if not tensor.ndim:
        return tensor
    dims = [dim] if isinstance(dim, int) else dim if dim else range(tensor.ndim)
    for place in sorted((position(place, tensor.ndim) for place in dims), reverse=True):
        tensor = tensor.squeeze(place)
    return tensor


@both
def var_mean(input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    if isinstance(dim, bool):
        dim, unbiased = None, dim
    return input.var(dim, unbiased, keepdim, correction=correction), input.mean(dim, keepdim)


@both
def std_mean(input, dim=None, unbiased=None, keepdim=False, *, correction=None):
    if isinstance(dim, bool):
        dim, unbiased = None, dim
    return input.std(dim, unbiased, keepdim, correction=correction), input.mean(dim, keepdim)


Pairs = {name: namedtuple(name, ("values", "indices")) for name in ("median", "nanmedian", "kthvalue", "mode")}


def at_rank(name, input, k, dim, keepdim):
    if not input.ndim:
        return Pairs[name](input.clone(), rt.zeros((), dtype="int64"))
    if not 0 <= k < input.shape[dim]:
        raise RuntimeError(f"{name}(): selected number k out of range for dimension {dim}")
    key = along(dim, input.ndim, slice(k, k + 1))
    parts = [part[key] for part in input.sort(dim)]
    return Pairs[name](*(part if keepdim else part.squeeze(dim) for part in parts))


@both
def kthvalue(input, k, dim=-1, keepdim=False):
    return at_rank("kthvalue", input, k - 1, dim, keepdim)


def middle(name, input, dim, keepdim, skip_nan=False):
    """The lower of the two in the middle. If there is a NaN that counts, then the first NaN."""
    if dim is None:
        flat = input.reshape(-1)
        if not flat.numel():
            return flat.sum() * math.nan if inexact(input) else tensor(0)
        value = middle(name, flat.detach(), 0, False, skip_nan).values
        if not tracked(input):
            return value
        # Equal numbers share the gradient.
        same = (flat != flat if bool(value != value) else flat == value).to(input.dtype)
        return value._with_gradient_of((flat * (same / same.sum())).sum())
    if not input.ndim:
        position(dim, 0)
        return Pairs[name](input.clone(), rt.zeros((), dtype="int64"))
    if not input.shape[dim]:
        raise IndexError(f"{name}(): Expected reduction dim {dim} to have non-zero size.")
    x = input.detach()
    order, valid = x._sort(dim, False)[1], (x == x).sum(dim, True)
    index = order.gather(dim, floor_divide((valid - 1).clamp(min=0), 2))
    if not skip_nan:
        index = rt.where(valid < x.shape[dim], (x != x).to("int64").argmax(dim, True), index)
    value = input.gather(dim, index)
    return Pairs[name](*(part if keepdim else part.squeeze(dim) for part in (value, index)))


@both
def median(input, dim=None, keepdim=False):
    return middle("median", input, dim, keepdim)


@both
def mode(input, dim=-1, keepdim=False):
    """The most frequent number, the smallest of several, and the last place where it is."""
    if not input.ndim:
        position(dim, 0)
        return Pairs["mode"](input.clone(), rt.zeros((), dtype="int64"))
    dim = position(dim, input.ndim)
    values, order = input.detach()._sort(dim, False)
    places = rt.arange(input.shape[dim]).reshape((-1,) + (1,) * (input.ndim - dim - 1)).expand(tuple(input.shape))
    # Where the run of equal numbers begins, for each place.
    before = values[along(dim, input.ndim, slice(0, input.shape[dim] - 1))]
    same = values[along(dim, input.ndim, slice(1, None))] == before
    first = rt.ones_like(places[along(dim, input.ndim, slice(0, 1))], dtype="bool")
    starts = places.masked_fill(rt.cat([~first, same], dim), 0)
    starts = starts.gather(dim, starts._cumulative_extremum(dim, True))
    index = order.gather(dim, (places - starts).argmax(dim, True))
    return Pairs["mode"](*(part if keepdim else part.squeeze(dim) for part in (input.gather(dim, index), index)))


def ranked(name, input, q, dim, keepdim, interpolation):
    """The numbers at the shares `q` of the sorted rows. `quantile` gives NaN for a row that has one, `nanquantile` skips it."""
    if interpolation not in ("linear", "lower", "higher", "midpoint", "nearest"):
        raise RuntimeError(f"{name}() interpolation must be one of linear, lower, higher, midpoint or nearest, but got {interpolation}")
    if not input.is_floating_point():
        raise RuntimeError(f"{name}() input tensor must be either float or double dtype")
    if isinstance(q, Tensor) and (q.ndim > 1 or q.dtype != input.dtype):
        raise RuntimeError(f"{name}() q must be a scalar or 1D tensor of the same dtype as the input tensor")
    if not input.numel():
        raise RuntimeError(f"{name}() input tensor must be non-empty")
    q = q if isinstance(q, Tensor) else tensor(q, dtype=input.dtype)
    if not bool(((q >= 0) & (q <= 1)).all()):
        raise RuntimeError(f"{name}() q values must be in the range [0, 1]")
    kept = (1,) * input.ndim
    if dim is None:
        x = input.reshape(-1)
    else:
        dim = position(dim, input.ndim)
        kept = tuple(1 if place == dim else size for place, size in enumerate(input.shape))
        x = movedim(input, dim, -1) if input.ndim else input.reshape(1)
    rows, last = tuple(x.shape[:-1]), x.shape[-1] - 1
    values = x._sort(-1, False)[0]
    valid = (values.detach() == values.detach()).sum(-1, True)
    ranks = q.reshape(-1) * (valid - 1).clamp(min=0).to(input.dtype)
    if name == "quantile":
        ranks = ranks.masked_fill(valid <= last, last)  # NaN is sorted to the end.
    if interpolation in ("lower", "higher", "nearest"):
        ranks = {"lower": ranks.floor, "higher": ranks.ceil, "nearest": ranks.round}[interpolation]()
    low = ranks.detach().floor()
    result = values.gather(-1, low.to("int64"))
    if interpolation in ("linear", "midpoint"):
        weight = ranks - low if interpolation == "linear" else full(tuple(ranks.shape), 0.5, dtype=input.dtype)
        result = lerp(result, values.gather(-1, ranks.detach().ceil().to("int64")), weight)
    result = movedim(result, -1, 0)
    return result.reshape((*q.shape, *(kept if keepdim else rows)))


@both
@in_single
def quantile(input, q, dim=None, keepdim=False, *, interpolation="linear"):
    return ranked("quantile", input, q, dim, keepdim, interpolation)


def groups(input, rows, order, dim, return_inverse, return_counts):
    """The first of equal neighbours among `rows`, which are the parts of `input` along `dim`, taken in this order."""
    count, ordered = rows.shape[0], rows[order]
    changed = ordered[1:] != ordered[:-1] if count else rt.zeros(0, dtype="bool")
    changed = changed.to("int64").sum(1) > 0 if changed.ndim > 1 else changed
    starts = rt.cat([rt.ones(builtins.min(count, 1), dtype="bool"), changed])
    input, firsts = input.detach(), order[starts]
    results = [input.reshape(-1)[firsts] if dim is None else index_select(input, dim, firsts)]
    if return_inverse:
        inverse = rt.zeros(count, dtype="int64")
        inverse[order] = cumsum(starts, 0) - 1
        results.append(inverse.reshape(tuple(input.shape)) if dim is None else inverse)
    if return_counts:
        places = rt.cat([nonzero(starts).reshape(-1), tensor([count])])
        results.append(places[1:] - places[:-1])
    return tuple(results) if len(results) > 1 else results[0]


def rows_along(input, dim):
    """The parts of `input` along `dim`, each as a row."""
    if dim is None:
        return input.detach().reshape(-1)
    if not input.ndim:
        raise IndexError(f"Dimension specified as {dim} but tensor has no dimensions")
    rows = movedim(input.detach(), dim, 0)
    if not input.numel() and rows.shape[0]:
        raise RuntimeError("There are 0 sized dimensions, and they aren't selected, so unique cannot be applied")
    return rows.reshape(rows.shape[0], math.prod(rows.shape[1:]))


@both
def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    rows = rows_along(input, dim)
    if rows.ndim == 1:
        order = rows._sort(0, False)[1]
    else:
        numbers = rows.tolist()
        order = tensor(builtins.sorted(range(len(numbers)), key=numbers.__getitem__), dtype="int64")
    return groups(input, rows, order, dim, return_inverse, return_counts)


@both
def bincount(input, weights=None, minlength=0):
    if input.ndim != 1 or input.dtype == "bool" or input.is_floating_point() or input.numel() and int(input.min()) < 0:
        raise RuntimeError("bincount only supports 1-d non-negative integral inputs.")
    if minlength < 0:
        raise RuntimeError("minlength should be >= 0")
    if weights is not None and weights.shape != input.shape:
        raise RuntimeError("weights should be 1-d and have the same length as input")
    size = builtins.max(minlength, int(input.max()) + 1 if input.numel() else 0)
    if weights is None:
        weights = rt.ones(input.shape[0], dtype="int64")
    elif weights.dtype != "float32":
        weights = weights.detach().to("float64")
    return rt.zeros(size, dtype=weights.dtype)._accumulate(input.long(), weights.detach(), "sum")


@only_function
@in_single
def cdist(x1, x2, p=2.0, compute_mode=None):
    real_only("cdist", x1, x2)
    if p < 0:
        raise RuntimeError("cdist only supports non-negative p values")
    if x1.shape[-1] != x2.shape[-1]:
        raise RuntimeError(f"X1 and X2 must have the same number of columns. X1: {x1.shape[-1]} X2: {x2.shape[-1]}")
    difference = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    return difference.norm(p, -1) if x1.shape[-1] else difference.sum(-1)


@both
def cross(input, other, dim=None):
    if dim is None:
        dim = next((place for place, size in enumerate(input.shape) if size == 3), None)
        if dim is None:
            raise RuntimeError("no dimension of size 3 in input")
    a, b = (movedim(part, dim, 0) for part in (input, other))
    if a.shape[0] != 3 or b.shape[0] != 3:
        raise RuntimeError("linalg.cross: inputs dimension must have length 3")
    parts = [a[(place + 1) % 3] * b[(place + 2) % 3] - a[(place + 2) % 3] * b[(place + 1) % 3] for place in range(3)]
    return rt.stack(parts, position(dim, input.ndim))


@only_function
def block_diag(*tensors):
    tensors = [at_least(2)(item) for item in tensors]
    width, before, rows = sum(item.shape[1] for item in tensors), 0, []
    for item in tensors:
        height, size = item.shape
        rows.append(rt.cat([item.new_zeros(height, before), item, item.new_zeros(height, width - before - size)], 1))
        before += size
    return rt.cat(rows)


@only_function
def seed():
    """A new random seed, which is returned."""
    number = int.from_bytes(os.urandom(8), "little")
    rt.manual_seed(number)
    return number


# New tensors


@only_function
def normal(mean=0.0, std=1.0, size=None, *, generator=None, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False):
    if size is None:
        shape = broadcast_shapes(*(item.shape for item in (mean, std) if isinstance(item, Tensor)))
        dtype = dtype or (mean if isinstance(mean, Tensor) else std).dtype
    else:
        shape = size
    if bool(std < 0) if not isinstance(std, Tensor) else std.numel() and bool((std < 0).any()):
        raise RuntimeError(f"normal expects std >= 0.0, but found std {std}")
    noise = rt.randn(tuple(shape), dtype=dtype or rt.get_default_dtype(), device=device, generator=generator)
    result = noise * plain(std) + plain(mean)
    return result.requires_grad_() if requires_grad else result


@both
def bernoulli(input, p=None, *, generator=None):
    """Random zeros and ones."""
    if p is not None and not isinstance(p, Tensor):
        if not 0 <= p <= 1:
            raise RuntimeError(f"bernoulli_ expects p to be in [0, 1], but got p={p}")
        real_only("bernoulli", input)
        return (rt.rand(tuple(input.shape), dtype="float64", generator=generator) < p).to(input.dtype)
    if isinstance(p, Tensor):
        input = p.detach().expand(tuple(input.shape)).to(input.dtype if input.is_floating_point() else p.dtype)
    dtype = input.dtype
    chance = input.detach()
    if not bool(((chance >= 0) & (chance <= 1)).all()):
        raise RuntimeError("Expected p_in >= 0 && p_in <= 1 to be true")
    # Random numbers of 16 bits are too coarse for small probabilities.
    chance = chance.float() if chance.dtype in ("float16", "bfloat16") else chance
    return (rt.rand(tuple(input.shape), dtype=chance.dtype, generator=generator) < chance).to(dtype)


@only_function
def logspace(start, end, steps, base=10.0, *, dtype=None, device=None, requires_grad=False):
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    values = rt.linspace(start, end, steps, dtype="float64" if kind(as_dtype(dtype) or "bool") == 1 else None)
    dtype = as_dtype(dtype) or values.dtype
    whole = kind(dtype) < 2
    if whole:
        start, end = int(start), int(end)
    numbers = "complex128" if DTYPES[dtype].is_complex or values.is_complex() else "float64"
    powers = [base**value for value in rt.linspace(start, end, steps, dtype=numbers).tolist()]
    return tensor([int(power) for power in powers] if whole else powers, dtype=dtype, device=device, requires_grad=requires_grad)


# In place


def update(self, result):
    """Writes `result` into the tensor. While gradients are recorded, the tensor takes over its graph."""
    if tracked(self, result):
        self._replace(result, True)
    else:
        self[...] = result
    return self


def kind(dtype):
    """Which dtypes hold the numbers of others: bool, whole numbers, floats, complex numbers."""
    dtype = DTYPES[as_dtype(dtype)]
    return 0 if dtype == "bool" else 3 if dtype.is_complex else 2 if dtype.is_floating_point else 1


def written(name):
    """`x.name_()`: the operation `name` in place."""

    def run(self, *args, **options):
        result = getattr(self, name)(*args, **options)
        if result.dtype != self.dtype:
            if self.is_complex() and result.is_floating_point():
                raise RuntimeError(f"In-place {name} is not supported for complex tensors.")
            if kind(result.dtype) > kind(self.dtype) or self.dtype == "bool":
                raise RuntimeError(f"result type {result.dtype} can't be cast to the desired output type {self.dtype}")
            result = result.to(self.dtype)
        if result.shape != self.shape:
            raise RuntimeError(f"output with shape {list(self.shape)} doesn't match the broadcast shape {list(result.shape)}")
        return update(self, result)

    return run


def reshaped(name):
    def run(self, *args, **options):
        # The graph of a result must know its new shape, also under `no_grad`.
        with set_grad_enabled(is_grad_enabled() or not self.is_leaf):
            result = getattr(self, name)(*args, **options)
        self._replace(result, False)
        return self

    return run


IN_PLACE = """relu sigmoid tanh exp log log2 log10 log1p expm1 sqrt rsqrt abs square neg reciprocal floor ceil round trunc frac sin cos tan
atan erf sign clamp clip clamp_min clamp_max pow remainder fmod floor_divide lerp addcmul addcdiv addmm tril triu cumsum nan_to_num
igamma igammac eq ne lt le gt ge logical_and logical_or logical_xor logical_not bitwise_and bitwise_or bitwise_xor bitwise_not true_divide sinh cosh exp2 cumprod
asin acos asinh acosh atanh erfc erfinv lgamma digamma sinc i0 atan2 hypot copysign nextafter xlogy gcd lcm bitwise_left_shift
bitwise_right_shift polygamma mvlgamma logit heaviside ldexp rad2deg deg2rad conj_physical sgn renorm baddbmm addbmm addmv addr
scatter_add scatter_reduce index_add index_reduce index_put put masked_scatter""".split()


@only_method
def bernoulli_(self, p=0.5, *, generator=None):
    if isinstance(p, Tensor):
        return self.copy_(bernoulli(self, p, generator=generator).to(self.dtype))
    if not 0 <= p <= 1:
        raise RuntimeError(f"bernoulli_ expects p to be in [0, 1], but got p={p}")
    real_only("bernoulli_", self)
    return self.copy_(in_memory_order(self, lambda shape: rt.rand(shape, dtype="float64", generator=generator) < p).to(self.dtype))


@only_method
def div_(self, other, *, rounding_mode=None):
    if rounding_mode is not None:
        return written("div")(self, other, rounding_mode=rounding_mode)
    self /= other
    return self


@only_method
def __copy__(self):
    """`copy.copy`: another tensor with the same memory."""
    result = rt.nn.Parameter(self, self.requires_grad) if isinstance(self, rt.nn.Parameter) else self.detach().requires_grad_(self.requires_grad)
    result.__dict__.update(self.__dict__)
    return result


@only_method
def detach_(self):
    if self.is_leaf:
        return self.requires_grad_(False)
    self._replace(self.detach(), False)
    return self


# Facts about tensors


Limits = namedtuple("finfo", ("bits", "eps", "max", "min", "tiny", "smallest_normal", "resolution", "dtype"))
Range = namedtuple("iinfo", ("bits", "max", "min", "dtype"))


# The bits of the fraction, the largest exponent and the number of digits.
FLOATS = {"float16": (10, 15, 3), "bfloat16": (7, 127, 2), "float32": (23, 127, 6), "float64": (52, 1023, 15)}


@only_function
def finfo(type=None):
    """The limits of a float dtype."""
    name = str(type or rt.get_default_dtype())
    name = PARTS.get(name, name)
    if name not in FLOATS:
        raise TypeError(f"torch.finfo() requires a floating point input type. Use torch.iinfo to handle '{name}'")
    fraction, exponent, digits = FLOATS[name]
    largest, tiny = (2 - 2.0**-fraction) * 2.0**exponent, 2.0 ** (1 - exponent)
    return Limits(DTYPES[name].itemsize * 8, 2.0**-fraction, largest, -largest, tiny, tiny, 10.0**-digits, name)


@only_function
def iinfo(type):
    """The limits of a dtype for whole numbers."""
    if type == "bool":
        raise TypeError("torch.bool is not supported by torch.iinfo")
    if type not in DTYPES or DTYPES[type].is_floating_point:
        raise TypeError(f"torch.iinfo() requires an integer input type. Use torch.finfo to handle '{type}'")
    dtype = DTYPES[type]
    bits = dtype.itemsize * 8
    values = bits - dtype.is_signed
    return Range(bits, 2**values - 1, -(2**values) if dtype.is_signed else 0, str(dtype))


@only_function
def is_tensor(obj):
    return isinstance(obj, Tensor)


TYPES = {
    "bool": "BoolTensor", "uint8": "ByteTensor", "int8": "CharTensor", "int16": "ShortTensor", "int32": "IntTensor", "int64": "LongTensor",
    "uint16": "UInt16Tensor", "uint32": "UInt32Tensor", "uint64": "UInt64Tensor", "float16": "HalfTensor", "bfloat16": "BFloat16Tensor",
    "float32": "FloatTensor", "float64": "DoubleTensor", "complex32": "ComplexHalfTensor", "complex64": "ComplexFloatTensor",
    "complex128": "ComplexDoubleTensor",
}


@only_method
def type(self, dtype=None, non_blocking=False):
    """The name of the type, or a tensor of another dtype."""
    if dtype is None:
        return f"torch.{TYPES[self.dtype]}"
    names = {f"torch.{name}": key for key, name in TYPES.items()}
    return self.to(names.get(getattr(dtype, "dtype", dtype), getattr(dtype, "dtype", dtype)))


def with_axis(name, native):
    """Also takes `axis` for `dim`, and for sums and products a `dtype`."""

    @functools.wraps(native)
    def call(self, *args, axis=None, keepdims=None, dtype=None, **options):
        if axis is not None:
            options["dim"] = axis
        if keepdims is not None:
            options["keepdim"] = keepdims
        result = native(self if dtype is None else self.to(dtype), *args, **options)
        return result if dtype is None or name in ("softmax", "log_softmax") else result.to(dtype)

    call.__name__ = name
    return call


def install():
    rt._derived = derived  # For the files before this one.
    for name in "sum mean prod amax amin argmax argmin max min var std all any sort argsort softmax log_softmax".split():
        setattr(Tensor, name, with_axis(name, getattr(Tensor, name)))
    for name, method in METHODS.items():
        setattr(Tensor, name, method)
    for name in IN_PLACE:
        setattr(Tensor, f"{name}_", written(name))
    for name in ("squeeze", "unsqueeze", "t", "transpose", "swapaxes", "swapdims", "as_strided"):
        setattr(Tensor, f"{name}_", reshaped(name))
    extra = {
        "__floordiv__": floor_divide, "__rfloordiv__": lambda self, other: divide("floor_divide", other, self), "__mod__": remainder,
        "__rmod__": lambda self, other: remainder(other, self), "__abs__": Tensor.abs, "ndimension": lambda self: self.ndim,
        "new_full": lambda self, size, value, **options: full(size, value, **{"dtype": self.dtype, **options}),
        "new_empty": lambda self, *size, **options: self.new_zeros(*size, **options), "is_nonzero": lambda self: bool(self),
        "element_size": lambda self: self.dtype.itemsize, "itemsize": property(lambda self: self.dtype.itemsize),
        "nbytes": property(lambda self: self.dtype.itemsize * self.numel()), "mT": property(lambda self: self.transpose(-2, -1)),
        "H": property(lambda self: self.t().conj()), "stride": lambda self, dim=None: tuple(self.strides) if dim is None else self.strides[dim],
        "equal": rt.equal, "allclose": rt.allclose, "isclose": rt.isclose, "pin_memory": lambda self, device=None: self,
        "is_pinned": lambda self: False,
    }
    for name, value in extra.items():
        setattr(Tensor, name, value)
