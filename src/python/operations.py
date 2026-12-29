"""More operations of tensors, combined from those in Rust. Gradients follow from the parts."""

import builtins
import functools
import math
import os
from collections import namedtuple

import rustorch._native as rt
from rustorch._tensors import Tensor, drawn, full, is_grad_enabled, set_grad_enabled, tensor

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


def divide(kind, a, b, reversed=False):
    if not isinstance(a, Tensor):
        a, b, reversed = b, a, True
    return a.detach()._divide(plain(b), kind, reversed)


@both
def floor_divide(input, other):
    return divide("floor_divide", input, other)


@both
def remainder(input, other):
    if tracked(input, other):
        return input - other * divide("floor_divide", input, other)
    return divide("remainder", input, other)


@both
def fmod(input, other):
    if tracked(input, other):
        return input - other * trunc(plain(input) / plain(other))
    return divide("fmod", input, other)


@both
def true_divide(input, other):
    return input / other


def check_alpha(alpha, *values):
    if isinstance(alpha, float) and not any(isinstance(value, float) or isinstance(value, Tensor) and value.is_floating_point() for value in values):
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
def round(self, *, decimals=0):
    if decimals == 0:
        return native_round(self)
    return native_round(self * 10**decimals) / 10**decimals if decimals > 0 else native_round(self / 10**-decimals) * 10**-decimals


@both
def trunc(input):
    return rt.where(input < 0, input.ceil(), input.floor())


@both
def frac(input):
    return input - trunc(input)


@both
def sign(input):
    if input.dtype == "bool":
        return input.clone()
    signs = (input > 0).to(input.dtype) - (input < 0).to(input.dtype)
    return signs + input * 0 if tracked(input) else signs


@both
def logical_xor(input, other):
    return (input != 0) != (other != 0)


# Elementwise


@both
def rsqrt(input):
    return 1 / input.sqrt()


@both
def sinh(input):
    return (input.exp() - (-input).exp()) / 2


@both
def cosh(input):
    return (input.exp() + (-input).exp()) / 2


@both
def exp2(input):
    return 2.0**input


@both
def lerp(input, end, weight):
    return input + weight * (end - input)


@both
def addcmul(input, tensor1, tensor2, *, value=1):
    return input + value * tensor1 * tensor2


@both
def addcdiv(input, tensor1, tensor2, *, value=1):
    return input + value * tensor1 / tensor2


@both
def clamp_min(input, min):
    return input.clamp(min=min)


@both
def clamp_max(input, max):
    return input.clamp(max=max)


@both
def nan_to_num(input, nan=0.0, posinf=None, neginf=None):
    if not input.is_floating_point():
        return input.clone()
    limit = finfo(input.dtype).max
    input = input.masked_fill(input.isnan(), nan or 0.0)
    input = input.masked_fill(input == math.inf, limit if posinf is None else posinf)
    return input.masked_fill(input == -math.inf, -limit if neginf is None else neginf)


# Products


@both
def dot(input, other):
    if input.ndim != 1 or other.ndim != 1:
        raise RuntimeError(f"1D tensors expected, but got {input.ndim}D and {other.ndim}D tensors")
    return input @ other


@both
def mv(input, vec):
    return input @ vec


@both
def outer(input, vec2):
    return input.unsqueeze(1) * vec2


@both
def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    return beta * input + alpha * (mat1 @ mat2)


@both
def baddbmm(input, batch1, batch2, *, beta=1, alpha=1):
    return beta * input + alpha * (batch1 @ batch2)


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
    product = a.reshape(*a.shape[:count], math.prod(row_sizes), inner) @ b.reshape(*b.shape[:count], inner, math.prod(column_sizes))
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
    return input.permute(*order)


@both
def swapaxes(input, axis0, axis1):
    return input.transpose(axis0, axis1)


@both
def swapdims(input, dim0, dim1):
    return input.transpose(dim0, dim1)


@both
def unflatten(input, dim, sizes):
    dim = position(dim, input.ndim)
    return input.reshape(*input.shape[:dim], *sizes, *input.shape[dim + 1 :])


@both
def tile(input, *dims):
    dims = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
    return input.repeat(*(1,) * (input.ndim - len(dims)), *dims)


@both
def broadcast_to(input, size):
    return input.expand(*size)


@only_function
def broadcast_tensors(*tensors):
    size = broadcast_shapes(*(tensor.shape for tensor in tensors))
    return tuple(tensor.expand(*size) for tensor in tensors)


@only_function
def broadcast_shapes(*shapes):
    result = rt.zeros(())
    for shape in shapes:
        result = result + rt.zeros(tuple(1 if size == 1 else 0 for size in shape)) if 0 in result.shape else result
    sizes = []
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


@both
def flip(input, *dims):
    dims = dims[0] if len(dims) == 1 and isinstance(dims[0], (tuple, list)) else dims
    for dim in dims:
        input = input[along(dim, input.ndim, rt.arange(input.shape[dim] - 1, -1, -1))]
    return input if dims else input.clone()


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
    if dims is None:
        return roll(input.flatten(), shifts, 0).reshape(*input.shape)
    for shift, dim in zip(*([value] if isinstance(value, int) else value for value in (shifts, dims))):
        size = input.shape[dim]
        if size:
            order = (rt.arange(size) - shift)._divide(size, "remainder", False)
            input = input[along(dim, input.ndim, order)]
    return input


@both
def repeat_interleave(input, repeats, dim=None):
    if dim is None:
        input, dim = input.flatten(), 0
    size = input.shape[dim]
    counts = repeats.tolist() if isinstance(repeats, Tensor) else repeats
    counts = [counts] * size if isinstance(counts, int) else counts * size if len(counts) == 1 else counts
    if len(counts) != size:
        raise RuntimeError("repeats must have the same size as input along dim")
    order = [index for index, count in enumerate(counts) for _ in range(count)]
    return input[along(dim, input.ndim, tensor(order, dtype="int64"))]


@both
def unfold_dimension(input, dimension, size, step):
    dim = position(dimension, input.ndim)
    if size > input.shape[dim] or step <= 0:
        raise RuntimeError(f"maximum size for tensor at dimension {dim} is {input.shape[dim]} but size is {size}")
    starts = rt.arange(0, input.shape[dim] - size + 1, step)
    windows = input[along(dim, input.ndim, starts.unsqueeze(1) + rt.arange(size))]
    return movedim(windows, dim + 1, -1)


METHODS["unfold"] = METHODS.pop("unfold_dimension")
del FUNCTIONS["unfold_dimension"]


@both
def tensor_split(input, indices_or_sections, dim=0):
    size = input.shape[dim]
    if isinstance(indices_or_sections, int):
        small, larger = divmod(size, indices_or_sections)
        ends = [small * index + min(index, larger) for index in range(1, indices_or_sections)]
    else:
        ends = list(indices_or_sections)
    return tuple(input[along(dim, input.ndim, slice(start, end))] for start, end in zip([None, *ends], [*ends, None]))


def at_least(count):
    def grow(input):
        while input.ndim < count:
            input = input.unsqueeze(0 if input.ndim != 2 else 2)
        return input

    return grow


@only_function
def atleast_1d(input):
    return at_least(1)(input)


@only_function
def atleast_2d(input):
    return at_least(2)(input)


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
    input = movedim(input, (dim1, dim2), (0, 1))
    rows, columns = input.shape[:2]
    count = max(0, min(rows + min(offset, 0), columns - max(offset, 0)))
    index = rt.arange(count)
    return movedim(input[index - min(offset, 0), index + max(offset, 0)], 0, -1)


@both
def diag(input, diagonal=0):
    if input.ndim == 2:
        return FUNCTIONS["diagonal"](input, diagonal)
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
    if index.ndim > 1:
        raise IndexError("index_select(): Index is supposed to be a vector")
    return input[along(dim, input.ndim, index.reshape(-1))]


@both
def masked_select(input, mask):
    shape = broadcast_shapes(input.shape, mask.shape)
    return input.expand(*shape)[mask.expand(*shape)]


@both
def nonzero(input, *, as_tuple=False):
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
    if dim is None:
        return input.reshape(-1).gather(0, indices.reshape(-1))
    dim = position(dim, input.ndim)
    shape = broadcast_shapes(*(tuple(1 if place == dim else size for place, size in enumerate(item.shape)) for item in (input, indices)))
    sizes = [(*shape[:dim], item.shape[dim], *shape[dim + 1 :]) for item in (input, indices)]
    return input.expand(*sizes[0]).gather(dim, indices.expand(*sizes[1]))


@both
def take(input, index):
    return input.reshape(-1)[index]


def grid(index, dim):
    """The key for the elements that `gather` and `scatter` mean."""
    key = [rt.arange(size).reshape(*(-1 if place == other else 1 for other in range(index.ndim))) for place, size in enumerate(index.shape)]
    key[dim] = index
    return tuple(key)


@only_method
def scatter_(self, dim, index, src=None, *, value=None, reduce=None):
    if reduce is not None:
        raise NotImplementedError("scatter with reduce is not supported")
    src = value if src is None else src
    if isinstance(src, Tensor) and src.ndim:
        src = src[tuple(slice(size) for size in index.shape)]
    if index.numel():
        size = self.shape[dim]
        if int(index.min()) < 0 or int(index.max()) >= size:
            raise RuntimeError(f"index out of bounds for dimension {dim} with size {size}")
        self[grid(index, position(dim, self.ndim))] = src
    return self


@both
def scatter(input, dim, index, src=None, *, value=None, reduce=None):
    return scatter_(input.clone(), dim, index, src, value=value, reduce=reduce)


@only_method
def masked_fill_(self, mask, value):
    return update(self, self.masked_fill(mask, value))


@only_method
def index_fill_(self, dim, index, value):
    self[along(dim, self.ndim, index)] = value
    return self


@only_method
def index_copy_(self, dim, index, source):
    self[along(dim, self.ndim, index)] = source
    return self


# Reductions


def shifted(input, dim, step, value):
    """`input` moved by `step` along `dim`, with `value` in the places that become free."""
    shape = list(input.shape)
    shape[dim] = step
    kept = input[along(dim, input.ndim, slice(0, input.shape[dim] - step))]
    return rt.cat([full(tuple(shape), value, dtype=input.dtype), kept], dim)


def cumulative(input, dim, join, start, dtype):
    input = input.to(dtype) if dtype else input if input.is_floating_point() else input.to("int64")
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
    input = input.to(dtype) if dtype else input if input.is_floating_point() else input.to("int64")
    return input._cumsum(dim)


@both
def cumprod(input, dim, *, dtype=None):
    return cumulative(input, dim, lambda a, b: a * b, 1, dtype)


@both
def logsumexp(input, dim, keepdim=False):
    highest = input.detach().amax(dim, True)
    highest = highest.masked_fill(highest.isfinite().logical_not(), 0)
    result = (input - highest).exp().sum(dim, True).log() + highest
    return result if keepdim else squeezed(result, dim)


def squeezed(tensor, dim):
    dims = [dim] if isinstance(dim, int) else dim
    for place in sorted((position(place, tensor.ndim) for place in dims), reverse=True):
        tensor = tensor.squeeze(place)
    return tensor


@both
def var_mean(input, dim=None, **options):
    return input.var(dim, **options), input.mean(dim, options.get("keepdim", False))


@both
def std_mean(input, dim=None, **options):
    return input.std(dim, **options), input.mean(dim, options.get("keepdim", False))


Pairs = {name: namedtuple(name, ("values", "indices")) for name in ("median", "kthvalue", "mode")}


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


@both
def median(input, dim=None, keepdim=False):
    """The lower of the two in the middle. NaN if there is one, which sorts to the end."""
    if dim is None:
        flat = input.reshape(-1)
        return flat.sum() if bool((flat != flat).any()) else at_rank("median", flat, (flat.numel() - 1) // 2, 0, False).values
    if bool((input != input).any()):
        raise NotImplementedError("median with dim and NaN is not supported")
    return at_rank("median", input, (input.shape[dim] - 1) // 2 if input.ndim else 0, dim, keepdim)


@both
def mode(input, dim=-1, keepdim=False):
    """The most frequent number, the smallest of several, and the last place where it is."""
    values, order = input.sort(dim, stable=True)
    counts = (input.unsqueeze(dim if dim < 0 else dim + 1) == input.unsqueeze(dim - 1 if dim < 0 else dim)).sum(dim)
    counts = counts.gather(dim, order)
    best = (counts == counts.amax(dim, True)).to("int64").argmax(dim, True)
    value = values.gather(dim, best)
    size = input.shape[dim]
    index = size - 1 - flip((input == value).to("int64"), dim).argmax(dim, True)
    return Pairs["mode"](*(part if keepdim else part.squeeze(dim) for part in (value, index)))


@both
def quantile(input, q, dim=None, keepdim=False, *, interpolation="linear"):
    if interpolation != "linear":
        raise NotImplementedError(f"quantile with interpolation='{interpolation}' is not supported, only 'linear'")
    if bool((input != input).any()):
        raise NotImplementedError("quantile of NaN is not supported")
    if dim is None:
        result = quantile(input.reshape(-1), q, 0)
        shape = tuple(result.shape) + (1,) * input.ndim
        return result.reshape(*shape) if keepdim else result
    shares = q.reshape(-1).tolist() if isinstance(q, Tensor) else [q]
    if any(not 0 <= share <= 1 for share in shares):
        raise RuntimeError("quantile() q values must be in the range [0, 1]")
    values, last, results = input.sort(dim)[0], input.shape[dim] - 1, []
    for share in shares:
        low = math.floor(share * last)
        lower, upper = (values[along(dim, input.ndim, slice(place, place + 1))] for place in (low, min(low + 1, last)))
        result = lower + (upper - lower) * (share * last - low)
        results.append(result if keepdim else result.squeeze(dim))
    return rt.stack(results) if isinstance(q, Tensor) and q.ndim else results[0]


@both
def unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    if dim is not None:
        raise NotImplementedError("unique with dim is not supported")
    values, order = input.detach().reshape(-1).sort()
    if values.numel():
        starts = rt.cat([tensor([True]), values[1:] != values[:-1]])
    else:
        starts = rt.zeros(0, dtype="bool")
    results = [values[starts]]
    if return_inverse:
        inverse = rt.zeros(values.numel(), dtype="int64")
        inverse[order] = cumsum(starts, 0) - 1
        results.append(inverse.reshape(*input.shape))
    if return_counts:
        places = rt.cat([nonzero(starts).reshape(-1), tensor([values.numel()])])
        results.append(places[1:] - places[:-1])
    return tuple(results) if len(results) > 1 else results[0]


@both
def bincount(input, weights=None, minlength=0):
    if input.ndim != 1 or input.dtype != "int64" or input.numel() and int(input.min()) < 0:
        raise RuntimeError("bincount only supports 1-d non-negative integral inputs.")
    size = builtins.max(minlength, int(input.max()) + 1 if input.numel() else 0)
    totals = [0] * size
    for place, weight in zip(input.tolist(), [1] * input.numel() if weights is None else weights.tolist()):
        totals[place] += weight
    return tensor(totals, dtype="int64" if weights is None else "float64" if weights.dtype != "float32" else "float32")


@only_function
def cdist(x1, x2, p=2.0):
    difference = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    if p == 1:
        return difference.abs().sum(-1)
    if p != 2:
        raise NotImplementedError(f"cdist with p={p} is not supported, only 1 and 2")
    squares = difference.square().sum(-1)
    same = squares == 0  # The square root has no derivative there.
    return squares.masked_fill(same, 1).sqrt().masked_fill(same, 0)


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
def normal(mean=0.0, std=1.0, size=None, *, generator=None, dtype=None, device=None, requires_grad=False):
    if generator is not None:
        raise NotImplementedError("a generator is not supported here")
    if size is None:
        shape = broadcast_shapes(*(item.shape for item in (mean, std) if isinstance(item, Tensor)))
        dtype = dtype or (mean if isinstance(mean, Tensor) else std).dtype
    else:
        shape = size
    return rt.randn(tuple(shape), dtype=dtype or "float32", device=device) * std + mean


@both
def bernoulli(input, p=None, *, generator=None):
    """Random zeros and ones, but not the same ones as in PyTorch."""
    if generator is not None:
        raise NotImplementedError("a generator is not supported here")
    chance = input.detach() if p is None else full(tuple(input.shape), p, dtype=input.dtype)
    if not bool(((chance >= 0) & (chance <= 1)).all()):
        raise RuntimeError("Expected p_in >= 0 && p_in <= 1 to be true")
    return (rt.rand(tuple(input.shape), dtype=input.dtype) < chance).to(input.dtype)


@only_function
def logspace(start, end, steps, base=10.0, *, dtype=None, device=None, requires_grad=False):
    powers = [base**value for value in rt.linspace(start, end, steps, dtype="float64").tolist()]
    return tensor(powers, dtype=dtype or "float32", device=device, requires_grad=requires_grad)


# In place


def update(self, result):
    """Writes `result` into the tensor. While gradients are recorded, the tensor takes over its graph."""
    if tracked(self, result):
        self._replace(result, True)
    else:
        self[...] = result
    return self


def written(name):
    """`x.name_()`: the operation `name` in place."""

    def run(self, *args, **options):
        result = getattr(self, name)(*args, **options)
        if result.dtype != self.dtype:
            raise RuntimeError(f"result type {result.dtype} can't be cast to the desired output type {self.dtype}")
        if result.shape != self.shape:
            raise RuntimeError(f"output with shape {list(self.shape)} doesn't match the broadcast shape {list(result.shape)}")
        return update(self, result)

    return run


def reshaped(name):
    def run(self, *args):
        # The graph of a result must know its new shape, also under `no_grad`.
        with set_grad_enabled(is_grad_enabled() or not self.is_leaf):
            result = getattr(self, name)(*args)
        self._replace(result, False)
        return self

    return run


IN_PLACE = """relu sigmoid tanh exp log log2 log10 log1p expm1 sqrt rsqrt abs square neg reciprocal floor ceil round trunc frac sin cos tan
atan erf sign clamp clip clamp_min clamp_max pow remainder fmod floor_divide lerp addcmul addcdiv addmm tril triu cumsum nan_to_num""".split()


@only_method
def bernoulli_(self, p=0.5, *, generator=None):
    return self.copy_(bernoulli(self, p, generator=generator))


@only_method
def __copy__(self):
    """`copy.copy`: another tensor with the same memory."""
    if isinstance(self, rt.nn.Parameter):
        return self.__class__(self, self.requires_grad)
    return self.detach().requires_grad_(self.requires_grad)


@only_method
def detach_(self):
    if self.is_leaf:
        return self.requires_grad_(False)
    self._replace(self.detach(), False)
    return self


# Facts about tensors


Limits = namedtuple("finfo", ("bits", "eps", "max", "min", "tiny", "smallest_normal", "resolution", "dtype"))
Range = namedtuple("iinfo", ("bits", "max", "min", "dtype"))


@only_function
def finfo(type=None):
    """The limits of a float dtype."""
    name = str(type or rt.get_default_dtype())
    if name == "float32":
        largest, tiny = (2 - 2**-23) * 2.0**127, 2.0**-126
        return Limits(32, 2.0**-23, largest, -largest, tiny, tiny, 1e-6, name)
    if name == "float64":
        largest, tiny = (2 - 2**-52) * 2.0**1023, 2.0**-1022
        return Limits(64, 2.0**-52, largest, -largest, tiny, tiny, 1e-15, name)
    raise TypeError(f"torch.finfo() requires a floating point input type. Use torch.iinfo to handle '{name}'")


@only_function
def iinfo(type):
    if type != "int64":
        raise TypeError(f"torch.iinfo() requires an integer input type. Use torch.finfo to handle '{type}'")
    return Range(64, 2**63 - 1, -(2**63), "int64")


@only_function
def is_tensor(obj):
    return isinstance(obj, Tensor)


TYPES = {"float32": "FloatTensor", "float64": "DoubleTensor", "int64": "LongTensor", "bool": "BoolTensor"}


@only_method
def type(self, dtype=None, non_blocking=False):
    """The name of the type, or a tensor of another dtype."""
    if dtype is None:
        return f"torch.{TYPES[self.dtype]}"
    names = {f"torch.{name}": key for key, name in TYPES.items()}
    return self.to(names.get(getattr(dtype, "dtype", dtype), getattr(dtype, "dtype", dtype)))


def no_support(name):
    def fail(self, *args, **options):
        raise NotImplementedError(f"Rustorch does not support Tensor.{name} yet")

    return fail


def retain_grad(self):
    """Nothing to do for a leaf, which always keeps its gradient."""
    if not self.requires_grad:
        raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")
    if not self.is_leaf:
        raise NotImplementedError("retain_grad on the result of an operation is not supported. Use rustorch.autograd.grad(loss, x) instead")


def no_dtype(name, others):
    def convert(self, *args, **options):
        raise NotImplementedError(f"Rustorch has no {name} tensors, only bool, int64, float32 and float64. Use {others}")

    return convert


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=None, is_grads_batched=False, materialize_grads=False):
    """`rustorch.autograd.grad`"""
    if create_graph or is_grads_batched:
        raise NotImplementedError("gradients of gradients (create_graph=True) are not supported")
    outputs = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    inputs = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    weights = [grad_outputs] if grad_outputs is None or isinstance(grad_outputs, Tensor) else list(grad_outputs)
    if len(weights) != len(outputs):
        weights = weights * len(outputs) if weights == [None] else weights
        if len(weights) != len(outputs):
            raise RuntimeError(f"got {len(outputs)} tensors and {len(weights)} gradients")
    totals = [None] * len(inputs)
    for index, (output, weight) in enumerate(zip(outputs, weights)):
        keep = bool(retain_graph) or index + 1 < len(outputs)
        for place, found in enumerate(output._gradients(inputs, weight, keep)):
            if found is not None:
                totals[place] = found if totals[place] is None else totals[place] + found
    if materialize_grads:
        totals = [rt.zeros_like(item) if total is None else total for item, total in zip(inputs, totals)]
    if not allow_unused and any(total is None for total in totals):
        raise RuntimeError(
            "One of the differentiated Tensors appears to not have been used in the graph. Set allow_unused=True if this is the desired behavior."
        )
    return tuple(totals)


def with_axis(name, native):
    """Also takes `axis` for `dim`, and for sums and products a `dtype`."""

    @functools.wraps(native)
    def call(self, *args, axis=None, dtype=None, **options):
        if axis is not None:
            options["dim"] = axis
        return native(self if dtype is None else self.to(dtype), *args, **options)

    call.__name__ = name
    return call


def install():
    for name in "sum mean prod amax amin argmax argmin max min var std all any sort argsort softmax log_softmax".split():
        setattr(Tensor, name, with_axis(name, getattr(Tensor, name)))
    for name, method in METHODS.items():
        setattr(Tensor, name, method)
    for name in IN_PLACE:
        setattr(Tensor, f"{name}_", written(name))
    for name in ("squeeze", "unsqueeze", "t", "transpose"):
        setattr(Tensor, f"{name}_", reshaped(name))
    extra = {
        "__floordiv__": floor_divide, "__rfloordiv__": lambda self, other: divide("floor_divide", other, self), "__mod__": remainder,
        "__rmod__": lambda self, other: remainder(other, self), "__abs__": Tensor.abs, "ndimension": lambda self: self.ndim,
        "int": lambda self, memory_format=None: self.to("int64"), "half": no_dtype("float16", "float()"),
        "bfloat16": no_dtype("bfloat16", "float()"), "byte": no_dtype("uint8", "long()"), "short": no_dtype("int16", "long()"),
        "char": no_dtype("int8", "long()"), "new_full": lambda self, size, value, **options: full(size, value, **{"dtype": self.dtype, **options}),
        "new_empty": lambda self, *size, **options: self.new_zeros(*size, **options), "is_nonzero": lambda self: bool(self),
        "element_size": lambda self: self.dtype.itemsize, "itemsize": property(lambda self: self.dtype.itemsize),
        "nbytes": property(lambda self: self.dtype.itemsize * self.numel()), "mT": property(lambda self: self.transpose(-2, -1)),
        "H": property(lambda self: self.t()), "stride": lambda self, dim=None: tuple(self.strides) if dim is None else self.strides[dim],
        "equal": rt.equal, "allclose": rt.allclose, "isclose": rt.isclose, "is_complex": lambda self: False, "pin_memory": lambda self, device=None: self,
        "resize_": no_support("resize_"), "retain_grad": retain_grad, "register_hook": no_support("register_hook"), "is_pinned": lambda self: False, "is_sparse": False, "layout": property(lambda self: "torch.strided"),
    }
    for name, value in extra.items():
        setattr(Tensor, name, value)
