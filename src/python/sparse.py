"""Sparse tensors, which only keep the positions and the values of some elements.

Rust keeps these parts. The functions here give the parts of a result: they compute new positions, and the values with
operations that are recorded for `backward`. Compressed layouts go through "coo" when only that has a function.
"""

import functools
import itertools
import math
from collections import namedtuple

import rustorch._native as rt
from rustorch._dispatch import SPARSE, watch
from rustorch._functions import store as dense_store
from rustorch._operations import derived, tracked
from rustorch._tensors import DTYPES, Tensor, as_dtype, finish, submodule, target

Parts = namedtuple("Parts", "layout indices values coalesced")


class layout(str):
    """How a tensor keeps its elements, such as `rustorch.sparse_coo`."""

    __repr__ = str.__str__

    def __reduce__(self):
        return layout, (str(self),)


NAMES = {"coo": "Sparse", "csr": "SparseCsr", "csc": "SparseCsc", "bsr": "SparseBsr", "bsc": "SparseBsc", "strided": "Strided"}
LAYOUTS = {name: layout("torch.strided" if name == "strided" else f"torch.sparse_{name}") for name in NAMES}
KINDS = {value: name for name, value in LAYOUTS.items()}
ROWS, BLOCKS = ("csr", "bsr"), ("bsr", "bsc")
TURNED = {"csr": "csc", "csc": "csr", "bsr": "bsc", "bsc": "bsr", "coo": "coo"}
ONLY_SUMS = "norm_sparse currently only supports full reductions, so 'dim' must either be empty or contain all dimensions of the input"
SCALAR = "Sparse division requires a scalar or zero-dim dense tensor divisor"
LEAF = "a leaf Variable that requires grad is being used in an in-place operation."


# Tensors and their parts


def make(kind, indices, values, shape, coalesced=True):
    result = rt._sparse(kind, list(indices), values, list(shape), coalesced)
    if not watch.sparse:
        watch.change(sparse=True)
    return result


def coo(indices, values, shape, coalesced=False):
    return make("coo", [indices], values, shape, coalesced or indices.shape[1] < 2)


def kind_of(value):
    return rt._layout(value) if isinstance(value, Tensor) else "strided"


def is_sparse(value):
    return kind_of(value) != "strided"


def parts(tensor):
    found = rt._parts(tensor)
    if found is None:
        raise RuntimeError("expected a sparse tensor")
    return Parts(*found)


def gradient_of(tensor, values):
    """The gradient of a sparse tensor, from that of its values. Equal positions are one element, so it has it once."""
    kind, (indices, *_), _, known = parts(tensor)
    if kind != "coo" or known:
        return with_values(tensor, values)
    sizes = tensor.shape[: indices.shape[0]]
    keys, groups = grouped(keys_of(indices, sizes))
    if groups is None:
        return coo(indices, values, tensor.shape, True)
    first = rt.zeros(keys.shape[0], dtype="int64")
    first[groups] = rt.arange(groups.shape[0])
    return coo(positions_of(keys, sizes), values[first], tensor.shape, True)


def with_values(tensor, values, coalesced=None):
    """The same positions with other values."""
    kind, indices, _, known = parts(tensor)
    return make(kind, indices, values, tensor.shape, known if coalesced is None else coalesced)


def only(kind, name, tensor, expected="sparse coordinate tensor"):
    if kind_of(tensor) not in kind:
        raise RuntimeError(f"{name} expected {expected} layout but got {NAMES[kind_of(tensor)]}")


def sparse_dim(tensor):
    kind = kind_of(tensor)
    return 0 if kind == "strided" else parts(tensor).indices[0].shape[0] if kind == "coo" else 2


def batch_dims(found):
    return 0 if found.layout == "coo" else found.indices[0].ndim - 1


def dense_dim(tensor):
    return tensor.ndim if not is_sparse(tensor) else tensor.ndim - sparse_dim(tensor) - batch_dims(parts(tensor))


def block_of(found):
    batch = batch_dims(found)
    return tuple(found.values.shape[batch + 1 : batch + 3]) if found.layout in BLOCKS else None


def keys_of(indices, sizes):
    """One number for each position, in the order of the elements."""
    keys = rt.zeros(indices.shape[1], dtype="int64")
    for row, size in zip(indices, sizes):
        keys = keys * size + row
    return keys


def positions_of(keys, sizes):
    rows = []
    for size in reversed(sizes):
        rows.append(keys % max(size, 1))
        keys = keys // max(size, 1)
    return rt.stack(rows[::-1]) if rows else rt.zeros(0, keys.shape[0], dtype="int64")


def grouped(keys):
    """The different keys in order, and for each key which of them it is."""
    if keys.shape[0] < 2 or bool((keys[1:] > keys[:-1]).all()):
        return keys, None
    return rt.unique(keys, return_inverse=True)


def coalesced(tensor):
    """The positions in order, each only once. Values at the same position add up."""
    (indices,), values, known = parts(tensor)[1:]
    if known:
        return tensor
    sizes = tensor.shape[: indices.shape[0]]
    keys, groups = grouped(keys_of(indices, sizes))
    if groups is None:
        return coo(indices, values, tensor.shape, True)
    return coo(positions_of(keys, sizes), rt._sum_rows(values, groups, keys.shape[0]), tensor.shape, True)


def as_coo(tensor):
    found = parts(tensor)
    if found.layout == "coo":
        return tensor
    batch = batch_dims(found)
    values = found.values.reshape(-1, *found.values.shape[batch + (3 if found.layout in BLOCKS else 1) :])
    return coo(rt._coordinates(tensor), values, tensor.shape, found.layout == "csr" and in_order(tensor))


def in_order(tensor):
    indices = rt._coordinates(tensor)
    return grouped(keys_of(indices, tensor.shape[: indices.shape[0]]))[1] is None


def in_blocks(tensor, block, batch):
    """A "coo" tensor of matrices as one of blocks: the two dimensions of a block come after them, and are dense."""
    (indices,), values = parts(coalesced(tensor))[1:3]
    (rows, columns), sizes = indices[batch:], tensor.shape[:batch]
    indices = rt.cat([indices[:batch], (rows // block[0])[None], (columns // block[1])[None]])
    sizes = (*sizes, tensor.shape[batch] // block[0], tensor.shape[batch + 1] // block[1])
    keys, groups = grouped(keys_of(indices, sizes))
    places = (rt.arange(keys.shape[0]) if groups is None else groups) * math.prod(block) + rows % block[0] * block[1] + columns % block[1]
    values = rt._sum_rows(values, places, keys.shape[0] * math.prod(block)).reshape(keys.shape[0], *block, *values.shape[1:])
    return coo(positions_of(keys, sizes), values, (*sizes, *values.shape[1:]), True)


def compress(tensor, kind, batch, shape):
    """A "coo" tensor in one of the other layouts. For blocks, it comes from `in_blocks`."""
    tensor = coalesced(tensor)
    (indices,), values = parts(tensor)[1:3]
    sizes = tensor.shape[: batch + 2]
    if kind not in ROWS:
        indices, sizes = indices[[*range(batch), batch + 1, batch]], (*sizes[:batch], sizes[batch + 1], sizes[batch])
    keys, groups = grouped(keys_of(indices, sizes))
    if groups is not None:
        values = rt._sum_rows(values, groups, keys.shape[0])
    lines, count = sizes[-2], math.prod(sizes[:batch])
    counts = (keys // max(sizes[-1], 1)).bincount(minlength=count * lines).reshape(count, lines)
    if batch and count and bool((counts.sum(1) != counts[0].sum()).any()):
        raise RuntimeError("Expect the same number of specified elements per batch.")
    starts = rt.cat([rt.zeros(count, 1, dtype="int64"), counts.cumsum(1)], 1).reshape(*sizes[:batch], lines + 1)
    each = keys.shape[0] // count if count else 0
    others = (keys % max(sizes[-1], 1)).reshape(*sizes[:batch], each)
    return make(kind, [starts, others], values.reshape(*sizes[:batch], each, *values.shape[1:]), shape)


def like(result, tensor):
    """The "coo" tensor `result` in the layout of `tensor`."""
    found = parts(tensor)
    if found.layout == "coo":
        return result
    batch = batch_dims(found)
    return compress(in_blocks(result, block_of(found), batch) if found.layout in BLOCKS else result, found.layout, batch, result.shape)


def pick(dense, indices):
    """The elements, or parts, of a dense tensor at some positions."""
    count = indices.shape[0]
    sizes = dense.shape[:count]
    return dense.reshape(math.prod(sizes), *dense.shape[count:])[keys_of(indices, sizes)]


def find(keys, wanted):
    """Where each of `wanted` is in the sorted `keys`, and whether it is there."""
    if not keys.shape[0]:
        return rt.zeros_like(wanted), rt.zeros_like(wanted, dtype="bool")
    places = rt.searchsorted(keys, wanted).clamp(max=keys.shape[0] - 1)
    return places, keys[places] == wanted


def replace(tensor, result):
    """Gives `tensor` the parts of `result`, for functions that work in place."""
    if vars(tensor).get("_is_copy"):
        raise RuntimeError("this gradient is a copy, because its tensor is not coalesced. Set x.grad = ... instead of changing it in place, or coalesce x first")
    if result.dtype != tensor.dtype:
        raise RuntimeError(f"result type {result.dtype} can't be cast to the desired output type {tensor.dtype}")
    if rt.is_grad_enabled() and tensor.requires_grad and tensor.is_leaf:
        raise RuntimeError(LEAF)
    if not (result.requires_grad or tensor.requires_grad):
        # The same positions: others that share the memory of the values see the change.
        old, new = parts(tensor), parts(result)
        if old.layout == new.layout and old.values.shape == new.values.shape and all(a is b or rt.equal(a, b) for a, b in zip(old.indices, new.indices)):
            old.values.copy_(new.values)
            result = make(new.layout, old.indices, old.values, result.shape, new.coalesced)
    rt._set_parts(tensor, result)
    return tensor


def store(out, result):
    """Writes the result of a function into `out`, which must have the same layout."""
    if kind_of(out) != kind_of(result):
        raise RuntimeError(f"out= has the layout {out.layout}, but the result has {result.layout}")
    if not is_sparse(out):
        return dense_store(out, result)
    if tracked(result) or tracked(out):
        raise RuntimeError("functions with out=... arguments don't support automatic differentiation, but one of the arguments requires grad.")
    if not rt.can_cast(result.dtype, out.dtype):
        raise RuntimeError(f"result type {result.dtype} can't be cast to the desired output type {out.dtype}")
    return replace(out, result.to(out.dtype))


# New sparse tensors


def values_from(values, dtype, requires_grad):
    values = values.detach().to(dtype or values.dtype) if isinstance(values, Tensor) and requires_grad else values
    if not isinstance(values, Tensor):
        values = rt.tensor(values, dtype=dtype)
    return values if dtype is None else values.to(dtype)


def index_from(values, compressed=False):
    values = values.detach() if isinstance(values, Tensor) else rt.tensor(values, dtype="int64")
    return values if compressed and values.dtype == "int32" else values.to("int64")


def sparse_coo_tensor(indices=None, values=None, size=None, *, dtype=None, device=None, pin_memory=False, requires_grad=False, check_invariants=None, is_coalesced=None):
    """A sparse tensor with `values[i]` at the position `indices[:, i]`. Values at the same position add up."""
    dtype = as_dtype(dtype)
    if values is None:
        size = tuple(indices if size is None else size)
        values, indices = rt.zeros(0, dtype=dtype or rt.get_default_dtype()), rt.zeros(len(size), 0, dtype="int64")
        return finish(coo(indices, values, size, True), device, requires_grad)
    values, indices = values_from(values, dtype, requires_grad), index_from(indices)
    if not values.ndim:
        values = values.reshape(1)
    if indices.ndim != 2 and not indices.numel():
        indices = indices.reshape(len(indices), 0)
    if indices.ndim != 2:
        if size is not None and indices.ndim == 1:
            raise RuntimeError(f"number of dimensions must be sparse_dim ({len(indices)}) + dense_dim ({values.ndim - 1}), but got {len(size)}")
        raise RuntimeError(f"indices must be sparse_dim x nnz, but got: {list(indices.shape)}")
    dims, count = indices.shape
    if count != values.shape[0]:
        raise RuntimeError(f"indices and values must have same nnz, but got nnz from indices: {count}, nnz from values: {values.shape[0]}")
    if count and bool((indices < 0).any()):
        smallest = indices.amin(1).tolist()
        dim = next(dim for dim, place in enumerate(smallest) if place < 0)
        raise RuntimeError(f"found negative index {smallest[dim]} for dim {dim}")
    if size is None:
        if not count and dims:
            size = [0] * dims
        else:
            size = (indices.amax(1) + 1).tolist() if dims else []
        size = [*size, *values.shape[1:]]
    size = tuple(size)
    if len(size) != dims + values.ndim - 1:
        raise RuntimeError(f"number of dimensions must be sparse_dim ({dims}) + dense_dim ({values.ndim - 1}), but got {len(size)}")
    if tuple(values.shape[1:]) != size[dims:]:
        raise RuntimeError(f"values has incorrect size, expected {[count, *size[dims:]]}, got {list(values.shape)}")
    for dim, place in enumerate(indices.amax(1).tolist() if count and dims else ()):
        if place >= size[dim]:
            raise RuntimeError(f"size is inconsistent with indices: for dim {dim}, size is {size[dim]} but found index {place}")
    if is_coalesced and grouped(keys_of(indices, size))[1] is not None:
        raise RuntimeError("cannot set is_coalesced to true if indices correspond to uncoalesced COO tensor")
    # As in PyTorch, up to one value is always in order.
    return finish(coo(indices, values, size, bool(is_coalesced) or count < 2 and is_coalesced is None), device, requires_grad)


def sparse_compressed_tensor(starts, others, values, size=None, *, dtype=None, layout=None, device=None, pin_memory=False, requires_grad=False, check_invariants=None):
    """A sparse matrix, or several, in the "csr", "csc", "bsr" or "bsc" layout."""
    kind = KINDS.get(layout)
    if kind in (None, "strided", "coo"):
        raise RuntimeError(f"sparse_compressed_tensor expected sparse compressed tensor layout but got {'none' if layout is None else NAMES[kind]}")
    values, starts, others = values_from(values, as_dtype(dtype), requires_grad), index_from(starts, True), index_from(others, True)
    (line, place), (start, other) = ("row", "column")[:: 1 if kind in ROWS else -1], names_of(kind)
    if not starts.ndim or not others.ndim or starts.ndim != others.ndim:
        raise RuntimeError(f"number of dimensions of {start} and {other} must be the same, and not 0, but got {starts.ndim} and {others.ndim}")
    batch, block = starts.ndim - 1, 2 if kind in BLOCKS else 0
    if values.ndim < batch + 1 + block:
        raise RuntimeError(f"values must have dimensionality > sum of batch and block dimensionalities (={batch} + {block}), but got {values.ndim}")
    inside = values.shape[batch + 1 : batch + 3] if block else (1, 1)
    if size is None:
        sizes = [(starts.shape[-1] - 1), int(others.max()) + 1 if others.numel() else 0]
        sizes = sizes if kind in ROWS else sizes[::-1]
        size = (*starts.shape[:-1], sizes[0] * inside[0], sizes[1] * inside[1], *values.shape[batch + 1 + block :])
    size, count = tuple(size), others.shape[-1]
    if len(size) != values.ndim + 1 - block:
        raise RuntimeError(f"tensor dimensionality must be sum of batch, base, and dense dimensionalities (={batch} + 2 + {values.ndim - batch - 1 - block}) but got {len(size)}")
    if values.shape[batch] != count:
        raise RuntimeError(f"{other}.shape[-1] must be equal to nnz (={values.shape[batch]}) as defined by values.shape[{batch}], but got {count}")
    if block and (not all(inside) or size[batch] % inside[0] or size[batch + 1] % inside[1]):
        raise RuntimeError(f"tensor shape {list(size[batch : batch + 2])} must be divisible by blocksize {list(inside)}")
    lines, places = (size[batch] // inside[0], size[batch + 1] // inside[1])[:: 1 if kind in ROWS else -1]
    if starts.shape[-1] != lines + 1:
        raise RuntimeError(f"{start}.shape[-1] must be equal to the number of {line}s + 1 (={lines + 1}), but got {starts.shape[-1]}")
    check = functools.partial(check_that, start, other)
    check(bool((starts[..., 0] == 0).all()), "`{start}[..., 0] == 0`")
    check(bool((starts[..., -1] == count).all()), "`{start}[..., -1] == nnz`")
    check(bool((starts[..., 1:] >= starts[..., :-1]).all()), "`0 <= {start}[..., 1:] - {start}[..., :-1] <= n%ss`" % place[:3])
    check(not count or bool(((others >= 0) & (others < places)).all()), "`0 <= {other} < n%ss`" % place[:3])
    result = make(kind, [starts, others], values, size)
    if watch_invariants.on if check_invariants is None else check_invariants:
        turned = make("csr", [starts, others], rt.zeros(tuple(others.shape)), (*size[:batch], lines, places))
        check(in_order(turned), "`{other}[..., {start}[..., i - 1]:{start}[..., i]] for all i = 1, ..., n%ss are sorted and distinct along the last dimension values`" % line[:3])
    return finish(result, device, requires_grad)


def check_that(start, other, holds, text):
    if not holds:
        raise RuntimeError(text.replace("{start}", start).replace("{other}", other) + " is not satisfied.")


def names_of(kind):
    return ("crow_indices", "col_indices") if kind in ROWS else ("ccol_indices", "row_indices")


def compressed_creator(kind):
    def create(starts, others, values, size=None, **options):
        return sparse_compressed_tensor(starts, others, values, size, layout=LAYOUTS[kind], **options)

    create.__name__ = f"sparse_{kind}_tensor"
    create.__doc__ = f'A sparse matrix, or several, in the "{kind}" layout.'
    return create


# Other layouts


def empty_like(tensor, dtype=None):
    """No positions at all, with the shape and the layout of `tensor`."""
    found, dtype = parts(tensor), dtype or tensor.dtype
    batch = batch_dims(found)
    values = rt.zeros(*found.values.shape[:batch], 0, *found.values.shape[batch + 1 :], dtype=dtype)
    if found.layout == "coo":
        return coo(rt.zeros(found.indices[0].shape[0], 0, dtype="int64"), values, tensor.shape, True)
    return make(found.layout, [rt.zeros_like(found.indices[0]), found.indices[1][..., :0]], values, tensor.shape)


def to_dense(self, dtype=None, *, masked_grad=None):
    if not is_sparse(self):
        return self if dtype is None else self.to(dtype)
    if dtype is not None:
        raise RuntimeError("dtype argument is not supported by sparse_to_dense")
    kind, (indices, *_), values, _ = parts(self) if kind_of(self) == "coo" else parts(as_coo(self))
    count = indices.shape[0]
    sizes = self.shape[:count]
    return rt._sum_rows(values, keys_of(indices, sizes), math.prod(sizes)).reshape(tuple(self.shape))


def from_dense(tensor, dims):
    """The parts of a dense tensor that are not 0, as "coo"."""
    if not dims:
        return coo(rt.zeros(0, 1, dtype="int64"), tensor[None], tensor.shape, True)
    sizes = tensor.shape[:dims]
    rows = tensor.reshape(math.prod(sizes), *tensor.shape[dims:])
    used = rows.detach() != 0
    keys = (used if dims == tensor.ndim else used.reshape(used.shape[0], math.prod(used.shape[1:])).any(1)).nonzero().reshape(-1)
    return coo(positions_of(keys, sizes), rows[keys], tensor.shape, True)


def to_sparse(self, sparse_dim=None, *, layout=None, blocksize=None, dense_dim=None):
    """The same numbers in a sparse layout, "coo" if none is given."""
    if isinstance(sparse_dim, str):
        layout, sparse_dim = sparse_dim, None
    kind = "coo" if layout is None else KINDS[layout]
    if kind != "coo":
        return to_compressed(self, kind, blocksize, dense_dim)
    if blocksize is not None:
        raise RuntimeError("to_sparse: only expected blocksize for the layouts sparse_bsr and sparse_bsc")
    if is_sparse(self):
        if sparse_dim is not None and sparse_dim != globals()["sparse_dim"](self):
            raise RuntimeError(f"to_sparse: conversion from {NAMES[kind_of(self)]} to Sparse with sparse_dim argument !={globals()['sparse_dim'](self)} is not supported")
        return as_coo(self)
    dims = self.ndim - (dense_dim or 0) if sparse_dim is None else sparse_dim
    if not 0 <= dims <= self.ndim or self.ndim and not dims:
        raise RuntimeError(f"dense_to_sparse: sparse_dim argument must be in [{min(1, self.ndim)},{self.ndim}] range, but {dims} is given")
    return from_dense(self, dims)


def to_compressed(self, kind, blocksize=None, dense_dim=None):
    found = parts(self) if is_sparse(self) else None
    if kind in BLOCKS:
        if blocksize is None and found is not None and found.layout in BLOCKS:
            blocksize = block_of(found)
        blocksize = (blocksize, blocksize) if isinstance(blocksize, int) else blocksize
        if blocksize is None or len(blocksize) != 2 or min(blocksize) < 1:
            raise RuntimeError(f"to_sparse_{kind}: a blocksize of two positive numbers is needed")
        blocksize = tuple(blocksize)
    elif blocksize is not None:
        raise RuntimeError(f"to_sparse_{kind}: only the layouts sparse_bsr and sparse_bsc have a blocksize")
    if found is not None and found.layout == kind and blocksize == block_of(found):
        return self
    if found is None:
        most = max(self.ndim - 2, 0)
        if not 0 <= (dense_dim or 0) <= most:
            raise RuntimeError(f"dense_to_sparse_{kind}: dense_dim argument must be in [0,{most}] range, but {dense_dim} is given")
        batch = self.ndim - 2 - (dense_dim or 0)
        if batch < 0:
            raise IndexError(f"to_sparse_{kind}: expected a matrix, but got a tensor with {self.ndim} dimension(s)")
    else:
        batch = batch_dims(found)
        if found.layout == "coo" and found.indices[0].shape[0] != 2:
            raise RuntimeError(f"to_sparse_{kind}: a coo tensor must have 2 sparse dimensions, but it has {found.indices[0].shape[0]}")
    if kind in BLOCKS and (self.shape[batch] % blocksize[0] or self.shape[batch + 1] % blocksize[1]):
        size = f"({self.shape[batch]},{self.shape[batch + 1]})"
        raise RuntimeError(f"dense_to_sparse_{kind}: tensor sparse size {size} must be divisible by given blocksize ({blocksize[0]},{blocksize[1]})")
    if kind not in BLOCKS:
        return compress(from_dense(self, batch + 2) if found is None else as_coo(self), kind, batch, self.shape)
    if found is not None:
        return compress(in_blocks(as_coo(self), blocksize, batch), kind, batch, self.shape)
    (rows, columns), (height, width) = self.shape[batch : batch + 2], blocksize
    blocks = self.reshape(*self.shape[:batch], rows // height, height, columns // width, width, *self.shape[batch + 2 :]).transpose(batch + 1, batch + 2)
    return compress(from_dense(blocks, batch + 2), kind, batch, self.shape)


def to_kind(kind):
    if kind in BLOCKS:
        return lambda self, blocksize, dense_dim=None: to_compressed(self, kind, blocksize, dense_dim)
    return lambda self, dense_dim=None: to_compressed(self, kind, None, dense_dim)


def sparse_mask(self, mask):
    """The elements at the positions of the sparse tensor `mask`."""
    if not is_sparse(mask):
        raise RuntimeError("sparse_mask: the mask must be a sparse tensor")
    if self.shape != mask.shape:
        raise RuntimeError(f"sparse_mask(): operands have incompatible sizes; self has size {list(self.shape)} but mask has size {list(mask.shape)}")
    if self is mask:
        return self
    kind, indices, values, _ = parts(mask)
    where = rt._coordinates(mask)
    count = where.shape[0]
    if is_sparse(self):
        (known,), numbers = parts(coalesced(as_coo(self)))[1:3]
        if known.shape[0] != count:
            raise RuntimeError("sparse_mask: both tensors must have the same number of sparse dimensions")
        places, there = find(keys_of(known, self.shape[:count]), keys_of(where, self.shape[:count]))
        found = rt.zeros(where.shape[1], *numbers.shape[1:], dtype=self.dtype)
        if known.shape[1]:
            found = rt.where(there.reshape(-1, *[1] * (numbers.ndim - 1)), numbers[places], found)
    else:
        found = pick(self, where)
    return with_values(mask, found.reshape(tuple(values.shape)))


# Functions of each element


def values_only(name, function, merges=True, dense_only=()):
    """A function that gives 0 for 0. Unless it is a sum of its values, equal positions join first."""

    def call(input, *args, **options):
        if not is_sparse(input):
            return function(input, *args, **options)
        if merges and kind_of(input) == "coo":
            input = coalesced(input)
        return with_values(input, function(parts(input).values, *args, **options))

    call.__name__ = name
    return call


def values_in_place(name, change, merges=True):
    def call(self, *args, **options):
        if merges and kind_of(self) == "coo" and not parts(self).coalesced:
            raise RuntimeError(f"{name}_ requires coalesced input")
        return replace(self, change(self, *args, **options))

    call.__name__ = f"{name}_"
    return call


# These give 0 for 0. The first ones also give the sum of the results for a sum.
SUMS = "neg negative positive"
ZEROS = """abs absolute arcsin asin arcsinh asinh arctan atan arctanh atanh ceil deg2rad erf erfinv expm1 fix floor frac isinf isnan isneginf
    isposinf log1p nan_to_num rad2deg relu round sgn sign signbit sin sinh sqrt square tan tanh trunc angle"""
PLAIN = "conj conj_physical resolve_conj resolve_neg real"


def is_number(value):
    return not isinstance(value, Tensor) or not value.ndim and not is_sparse(value)


def multiply(input, other):
    if not is_sparse(input):
        input, other = other, input
    if is_number(other):
        return with_values(input, parts(input).values * other)
    if is_sparse(other):
        return multiply_sparse(input, other)
    if kind_of(input) != "coo":
        if other.shape != input.shape:
            raise RuntimeError(f"mul(): operands have incompatible sizes; self has size {list(input.shape)} but other has size {list(other.shape)}")
        found = parts(input)
        return with_values(input, found.values * pick(other, rt._coordinates(input)).reshape(tuple(found.values.shape)))
    (indices,), values, known = parts(input)[1:]
    shape, count = tuple(rt.broadcast_shapes(input.shape, other.shape)), indices.shape[0]
    if shape != tuple(input.shape):
        return multiply_sparse(broadcast_to(input, shape), other)
    other = other.reshape(*[1] * (input.ndim - other.ndim), *other.shape)
    where = [row if size > 1 else rt.zeros_like(row) for row, size in zip(indices, other.shape)]
    chosen = pick(other, rt.stack(where)) if count else other[None]
    return coo(indices, values * chosen, shape, known)


def multiply_sparse(input, other):
    if not is_sparse(other):
        return multiply(input, other)
    if input.shape != other.shape:
        raise RuntimeError(f"mul operands have incompatible sizes: {list(input.shape)} and {list(other.shape)}")
    if kind_of(input) != "coo" or kind_of(other) != "coo":
        return like(multiply_sparse(as_coo(input), as_coo(other)), input if kind_of(input) != "coo" else other)
    if sparse_dim(input) != sparse_dim(other):
        raise RuntimeError(f"mul operands have different numbers of sparse dimensions: {sparse_dim(input)} and {sparse_dim(other)}")
    input, other = coalesced(input), coalesced(other)
    ((left,), a, _), ((right,), b, _) = parts(input)[1:], parts(other)[1:]
    sizes = input.shape[: left.shape[0]]
    places, there = find(keys_of(right, sizes), keys_of(left, sizes))
    return coo(left[:, there], a[there] * b[places[there]], input.shape, True)


def broadcast_to(input, shape):
    """Repeats the values along sparse dimensions that are new or have the size 1."""
    (indices,), values, _ = parts(input)[1:]
    count, new = indices.shape[0], len(shape) - input.ndim
    indices = rt.cat([rt.zeros(new, indices.shape[1], dtype="int64"), indices])
    for dim in range(new + count):
        size = shape[dim]
        if size != (1 if dim < new else input.shape[dim - new]):
            total = indices.shape[1]
            rows = indices.repeat_interleave(size, 1)
            rows[dim] = rt.arange(size).repeat(total)
            indices, values = rows, values.repeat_interleave(size, 0)
    values = values.expand(values.shape[0], *shape[new + count :])
    return coo(indices, values, shape)


def divide(input, other, *, rounding_mode=None):
    if not is_number(other) or not is_sparse(input):
        shape = f" (got shape {list(other.shape)} for divisor)" if isinstance(other, Tensor) else ""
        raise RuntimeError(SCALAR + shape)
    if rounding_mode is not None and kind_of(input) == "coo":
        input = coalesced(input)
    return with_values(input, rt.div(parts(input).values, other, rounding_mode=rounding_mode))


def floor_divide(input, other):
    return divide(input, other, rounding_mode="floor")


def power(input, exponent):
    if not is_sparse(input) or not is_number(exponent):
        raise RuntimeError("pow: a sparse tensor only has powers with one number as the exponent")
    if float(exponent) == 0:
        raise RuntimeError("pow: a sparse tensor to the power of 0 would be dense")
    input = coalesced(input) if kind_of(input) == "coo" else input
    return with_values(input, parts(input).values ** exponent)


def scaled(values, alpha):
    return values if type(alpha) in (int, float) and alpha == 1 else values * alpha


def add(input, other, *, alpha=1):
    if is_sparse(input) and not is_sparse(other):
        if kind_of(input) == "coo" or not isinstance(other, Tensor):
            raise RuntimeError("add(sparse, dense) is not supported. Use add(dense, sparse) instead.")
        return other * alpha + to_dense(input) if alpha != 1 else other + to_dense(input)
    if not isinstance(input, Tensor) or not input.ndim and other.ndim:
        raise RuntimeError("add: expected 'self' to be a tensor of the shape of the sparse tensor")
    if not is_sparse(input):
        if input.shape != other.shape:
            rt.broadcast_shapes(input.shape, other.shape)
        return input + scaled(to_dense(other), alpha)
    if input.shape != other.shape:
        raise RuntimeError(f"add: expected sizes of 'self' and 'other' to match, but {list(input.shape)} != {list(other.shape)}")
    if kind_of(input) != "coo" or kind_of(other) != "coo":
        return like(add(as_coo(input), as_coo(other), alpha=alpha), input if kind_of(input) != "coo" else other)
    if sparse_dim(input) != sparse_dim(other):
        raise RuntimeError(f"add: expected 'self' and 'other' to have the same number of sparse dimensions, but {sparse_dim(input)} != {sparse_dim(other)}")
    ((left,), a, first), ((right,), b, second) = parts(input)[1:], parts(other)[1:]
    dtype = rt.promote_types(a.dtype, b.dtype)
    a, b = a.to(dtype), scaled(b.to(dtype), alpha)
    if first == second and left.shape == right.shape and rt.equal(left, right):
        return coo(left, a + b, input.shape, first)
    result = coo(rt.cat([left, right], 1), rt.cat([a, b]), input.shape)
    return coalesced(result) if first and second else result


def subtract(input, other, *, alpha=1):
    if is_sparse(input) and not is_sparse(other):
        raise RuntimeError("sub(sparse, dense) is not supported. Use add(dense, sparse) instead.")
    return add(input, other, alpha=-alpha)


def add_(self, other, *, alpha=1):
    if is_sparse(self) or not is_sparse(other):
        return replace(self, add(self, other, alpha=alpha))
    if not (rt.is_grad_enabled() and (self.requires_grad or other.requires_grad)) and kind_of(other) == "coo" and self.shape == other.shape:
        # Only the rows that change, which matters for the gradient of a large embedding.
        (indices,), values, _ = parts(other)[1:]
        count, dtype = indices.shape[0], rt.promote_types(self.dtype, values.dtype)
        if count == 1 and dtype == self.dtype and rt._add_to_rows(self, indices[0], scaled(values.to(dtype), alpha)):
            return self
    self += scaled(to_dense(other), alpha)
    return self


def subtract_(self, other, *, alpha=1):
    return add_(self, other, alpha=-alpha)


def multiply_(self, other):
    if not is_sparse(self):
        self *= to_dense(other)
        return self
    return replace(self, multiply(self, other))


def divide_(self, other, *, rounding_mode=None):
    return replace(self, divide(self, other, rounding_mode=rounding_mode))


def zero_(self):
    return replace(self, empty_like(self))


def copy_(self, source, non_blocking=False):
    if kind_of(self) != kind_of(source):
        if is_sparse(self) and is_sparse(source):
            raise RuntimeError(f"copy of sparse compressed tensors having different layouts is not supported. self layout is {NAMES[kind_of(self)]} and src layout is {NAMES[kind_of(source)]}")
        raise RuntimeError("copy_() between dense and sparse Tensors is not implemented!")
    if self.shape != source.shape:
        raise RuntimeError(f"copy_: the sparse tensors have different shapes: {list(self.shape)} and {list(source.shape)}")
    if source is self:
        return self
    kind, indices, values, known = parts(source)
    return replace(self, make(kind, [index.clone() for index in indices], values.to(self.dtype).clone(), self.shape, known))


def convert(self, *args, **options):
    dtype = target(args, **options)
    return self if dtype is None or dtype == self.dtype else with_values(self, parts(self).values.to(dtype))


def fill(input, value):
    if kind_of(input) == "coo":
        raise RuntimeError("fill: a sparse coo tensor cannot be filled with a number")
    return with_values(input, rt.fill(parts(input).values, value))


def fill_(self, value):
    if kind_of(self) == "coo":
        raise RuntimeError("fill_: a sparse coo tensor cannot be filled with a number")
    return replace(self, with_values(self, rt.full_like(parts(self).values, value)))


def ldexp(input, other):
    return multiply(input, 2.0**other)


# Products


def times_dense(tensor, dense, reduce="sum"):
    """A sparse matrix times a dense matrix or vector."""
    if reduce == "sum":
        pattern, values = detach(tensor), parts(tensor).values

        def function(values, dense):
            return times_dense(with_values(pattern, values), dense)

        def backward(gradient, result, values, dense):
            places = rt._coordinates(pattern)
            products = gradient[places[0]] * dense[places[1]].conj() if values.requires_grad else None
            turned = coo(places.flip(0), values.conj().reshape(-1), pattern.shape[::-1]) if dense.requires_grad else None
            return (
                None if products is None else (products.sum(1) if dense.ndim > 1 else products).reshape(values.shape),
                None if turned is None else times_dense(turned, gradient),
            )

        return derived("sparse_addmm", function, rt._sparse_matmul(tensor, dense), [values, dense], backward, "any")
    rows, columns = rt._coordinates(tensor)
    values = parts(tensor).values.reshape(-1)
    products = values.reshape(-1, *[1] * (dense.ndim - 1)) * dense[columns]
    zeros = rt.zeros(tensor.shape[0], *dense.shape[1:], dtype=products.dtype)
    return zeros.index_reduce(0, rows, products, reduce, include_self=False)


def times_sparse(left, right):
    """The product of two "coo" matrices: each value of the left one meets a row of the right one."""
    left, right = coalesced(left), coalesced(right)
    ((rows, columns),), a = parts(left)[1:3]
    ((others, targets),), b = parts(right)[1:3]
    counts = others.bincount(minlength=right.shape[0])
    starts, each = (counts.cumsum(0) - counts)[columns], counts[columns]
    first = rt.arange(columns.shape[0]).repeat_interleave(each)
    second = rt.arange(first.shape[0]) - (each.cumsum(0) - each - starts)[first]
    shape = (left.shape[0], right.shape[1])
    return coalesced(coo(rt.stack([rows[first], targets[second]]), a[first] * b[second], shape))


def matmul(input, other):
    if min(input.ndim, other.ndim) == 1 and any(is_sparse(value) and value.ndim == 1 for value in (input, other)):
        return matmul(*(to_dense(value) if value.ndim == 1 else value for value in (input, other)))
    if input.dtype != other.dtype:
        names = [DTYPES[value.dtype] for value in (input, other)]
        raise RuntimeError(f"expected both matrices to have the same dtype, but got {names[0]} and {names[1]}")
    if not is_sparse(input) and not is_sparse(other):
        return rt.matmul(input, other)
    if other.ndim > 2 and not is_sparse(other):
        columns = other.movedim(-2, 0)
        result = matmul(input, columns.reshape(columns.shape[0], -1))
        return result.reshape(-1, *columns.shape[1:]).movedim(0, -2)
    if input.ndim > 2 and not is_sparse(input):
        return matmul(input.reshape(-1, input.shape[-1]), other).reshape(*input.shape[:-1], -1)
    if not input.ndim or not other.ndim or max(input.ndim, other.ndim) > 2:
        raise RuntimeError(f"a product with a sparse tensor needs matrices or a vector, but got {input.ndim} and {other.ndim} dimensions")
    size = other.shape[0]
    if input.shape[-1] != size:
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({'x'.join(map(str, input.shape))} and {'x'.join(map(str, other.shape))})")
    if any(is_sparse(value) and dense_dim(value) for value in (input, other)):
        raise RuntimeError("a product needs sparse matrices whose values are numbers")
    if is_sparse(input) and is_sparse(other):
        if input.ndim < 2 or other.ndim < 2:
            raise RuntimeError("a product of two sparse tensors needs two matrices")
        result = times_sparse(as_coo(input), as_coo(other))
        kinds = {kind_of(input), kind_of(other)}
        return result if kind_of(input) == "coo" else to_compressed(result, "csc" if kinds == {"csc"} else "csr")
    if is_sparse(input):
        return times_dense(input, other)
    result = times_dense(transpose(other, 0, 1), input if input.ndim == 1 else input.t())
    return result if input.ndim == 1 else result.t()


def linear(input, weight, bias=None):
    result = matmul(input, weight.t() if weight.ndim == 2 else weight)
    return result if bias is None else bias + result


def sparse_mm(sparse, dense, reduce=None):
    """The product of two matrices, where one or both are sparse. With `reduce`, how the products of an element join."""
    if reduce is None:
        return matmul(sparse, dense)
    if kind_of(sparse) != "csr" or is_sparse(dense):
        raise NotImplementedError("sparse.mm with reduce needs a csr matrix and a dense one")
    if reduce not in ("sum", "mean", "amax", "amin", "prod"):
        raise ValueError(f"reduce argument must be either sum, prod, mean, amax or amin, got {reduce}")
    return times_dense(sparse, dense, reduce)


def bmm(input, mat2):
    if kind_of(input) != "coo" or is_sparse(mat2) or sparse_dim(input) != 3 or mat2.ndim != 3:
        raise RuntimeError("bmm: only a product of coo matrices with dense ones is supported")
    if input.shape[0] != mat2.shape[0] or input.shape[2] != mat2.shape[1]:
        raise RuntimeError(f"bmm: the shapes {list(input.shape)} and {list(mat2.shape)} do not fit")
    ((batch, rows, columns),), values = parts(input)[1:3]
    count, height, width = input.shape
    flat = coo(rt.stack([batch * height + rows, batch * width + columns]), values, (count * height, count * width))
    return times_dense(flat, mat2.reshape(count * width, mat2.shape[2])).reshape(count, height, mat2.shape[2])


def addmm(input, mat1, mat2, *, beta=1, alpha=1):
    product = scaled(matmul(mat1, mat2), alpha)
    if is_sparse(input):
        return add(scaled(input, beta), product)
    return scaled(input, beta) + product if beta != 0 else product.expand(rt.broadcast_shapes(input.shape, product.shape))


def addmm_(self, mat1, mat2, *, beta=1, alpha=1):
    result = addmm(self, mat1, mat2, beta=beta, alpha=alpha)
    return replace(self, result) if is_sparse(self) else self.copy_(result)


def addmv(input, mat, vec, *, beta=1, alpha=1):
    return addmm(input, mat, vec, beta=beta, alpha=alpha)


def smm(input, mat):
    """The product as a sparse matrix, with a value for each column in every row that the sparse matrix uses."""
    return as_full_rows(hspmm(input, mat))


def hspmm(mat1, mat2):
    """The product as a sparse tensor whose values are rows."""
    if kind_of(mat1) != "coo" or is_sparse(mat2):
        raise RuntimeError("hspmm: a coo matrix and a dense one are needed")
    rows, groups = grouped(parts(mat1).indices[0][0])
    groups = rt.arange(rows.shape[0]) if groups is None else groups
    small = coo(rt.stack([groups, parts(mat1).indices[0][1]]), parts(mat1).values, (rows.shape[0], mat1.shape[1]))
    return coo(rows[None], times_dense(small, mat2), (mat1.shape[0], mat2.shape[1]), True)


def as_full_rows(tensor):
    ((rows,),), values = parts(tensor)[1:3]
    count, width = values.shape
    indices = rt.stack([rows.repeat_interleave(width), rt.arange(width).repeat(count)])
    return coo(indices, values.reshape(-1), tensor.shape)


def sspaddmm(input, mat1, mat2, *, beta=1, alpha=1):
    return add(scaled(input, beta), scaled(smm(mat1, mat2), alpha))


def sampled_addmm(input, mat1, mat2, *, beta=1.0, alpha=1.0):
    """`alpha * (mat1 @ mat2) + beta * input`, only at the positions of the csr matrix `input`."""
    only(("csr",), "sampled_addmm", input, "a sparse csr tensor")
    rows, columns = rt._coordinates(input)
    values = parts(input).values
    products = (mat1[rows] * mat2.t()[columns]).sum(1)
    return with_values(input, values * beta + products.reshape(tuple(values.shape)) * alpha)


# Sums


def dims_of(dim, count):
    dims = [dim] if isinstance(dim, int) else list(dim)
    for one in dims:
        if not -count <= one < count:
            raise IndexError(f"Dimension out of range (expected to be in range of [{-count}, {count - 1}], but got {one})")
    return sorted({one % count for one in dims})


def total(input, dim=None, keepdim=False, *, dtype=None, axis=None):
    dim = axis if dim is None else dim
    kind, indices, values, _ = parts(input)
    if dim is None or not isinstance(dim, int) and not len(dim):
        return values.sum(dtype=dtype)
    dims = dims_of(dim, input.ndim)
    if kind != "coo":
        if not keepdim:
            raise RuntimeError(f"reduction operations on {kind.upper()} tensors with keepdim=False is unsupported")
        result = total(as_coo(input), dims, True, dtype=dtype)
        return like(result if is_sparse(result) else from_dense(result, sparse_dim(as_coo(input))), input)
    if not values.dtype.is_floating_point and not values.dtype.is_complex and dtype is None:
        dtype = "int64"
    count = indices[0].shape[0]
    inner, kept = [one - count + 1 for one in dims if one >= count], [one for one in range(count) if one not in dims]
    if inner:
        values = values.sum(inner, keepdim)
    values = values if dtype is None else values.to(dtype)
    if not kept and count:
        values = values.sum(0)
        return values.reshape(*[1] * count, *values.shape) if keepdim else values
    indices = indices[0] if keepdim else indices[0][kept]
    if len(kept) == count:
        return coo(indices, values, [*input.shape[:count], *values.shape[1:]], parts(input).coalesced)
    if keepdim:
        indices = indices.clone()
        indices[[one for one in dims if one < count]] = 0
        sizes = [1 if one in dims else input.shape[one] for one in range(count)]
    else:
        sizes = [input.shape[one] for one in kept]
    result = coalesced(coo(indices, values, [*sizes, *values.shape[1:]]))
    return with_values(result, parts(result).values, not keepdim)


def sparse_sum(input, dim=None, dtype=None):
    """The sum of a sparse tensor. It stays sparse unless `dim` has all sparse dimensions."""
    only(("coo", "csr"), "coalesce", input)
    return total(input, dim, dtype=dtype)


def norm(input, p="fro", dim=None, keepdim=False, out=None, dtype=None):
    if dim is not None and len(dims_of(dim, input.ndim)) != input.ndim:
        raise RuntimeError(ONLY_SUMS)
    if p not in ("fro", None) and p < 0:
        raise RuntimeError("norm: the negative norms of a sparse tensor need its zeros. Use to_dense() first")
    input = coalesced(input) if kind_of(input) == "coo" else input
    result = parts(input).values.reshape(-1).norm(2 if p in ("fro", None) else p, dtype=dtype)
    result = result.reshape([1] * input.ndim) if keepdim else result
    return result if out is None else store(out, result)


def any_of(input, *args, **options):
    if args or options:
        raise RuntimeError("any: only all elements of a sparse tensor are supported")
    return parts(input).values.any()


def softmax_of(log):
    def softmax(input, dim, *, dtype=None):
        only(("coo",), "softmax", input)
        input = coalesced(input if dtype is None else input.to(dtype))
        (indices,), values, _ = parts(input)[1:]
        (dim,), count = dims_of(dim, input.ndim), indices.shape[0]
        if dim >= count:
            inner = dim - count + 1
            return with_values(input, values.log_softmax(inner) if log else values.softmax(inner))
        others = [one for one in range(count) if one != dim]
        keys, groups = grouped(keys_of(indices[others], [input.shape[one] for one in others]))
        groups = rt.arange(keys.shape[0]) if groups is None else groups
        # Without the largest value of each group, the powers cannot become infinite.
        largest = rt.zeros(keys.shape[0], *values.shape[1:], dtype=values.dtype).index_reduce(0, groups, values.detach(), "amax", include_self=False)
        shifted = values - largest[groups]
        powers = shifted.exp()
        sums = rt._sum_rows(powers, groups, keys.shape[0])[groups]
        return with_values(input, shifted - sums.log() if log else powers / sums)

    softmax.__name__ = "log_softmax" if log else "softmax"
    return softmax


# Shapes


def one_dim(dim, count):
    if not -count <= dim < count:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-count}, {count - 1}], but got {dim})")
    return dim % count


def permute(input, *dims):
    dims = dims[0] if len(dims) == 1 and not isinstance(dims[0], int) else dims
    if len(dims) != input.ndim or len({one_dim(dim, input.ndim) for dim in dims}) != input.ndim:
        raise RuntimeError(
            f"permute(sparse_coo): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions "
            f"i.e. input.dim() = {input.ndim} is not equal to len(dims) = {len(dims)}"
        )
    dims = [dim % input.ndim for dim in dims]
    kind, indices, values, known = parts(input)
    if dims == list(range(input.ndim)):
        return with_values(input, values)
    if kind != "coo":
        moved = [place for place, dim in enumerate(dims) if place != dim]
        batch = batch_dims(parts(input))
        if moved != [batch, batch + 1]:
            raise RuntimeError(f"permute: only the two sparse dimensions of a {kind} tensor can be exchanged")
        return transpose(input, *moved)
    count = indices[0].shape[0]
    if any(dim >= count for dim in dims[:count]):
        raise RuntimeError("permute(sparse_coo): the sparse dimensions must stay before the dense ones")
    values = values.permute(0, *(dim - count + 1 for dim in dims[count:]))
    return coo(indices[0][dims[:count]], values, [input.shape[dim] for dim in dims], known and dims[:count] == list(range(count)))


def flatten(input, start_dim=0, end_dim=-1):
    if one_dim(start_dim, input.ndim) != one_dim(end_dim, input.ndim):
        raise RuntimeError("reshape is not implemented for sparse tensors")
    return input


def broadcast_tensors(*tensors):
    tensors = tensors[0] if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)) else tensors
    shape = tuple(rt.broadcast_shapes(*(tensor.shape for tensor in tensors)))
    return tuple(tensor if tuple(tensor.shape) == shape else broadcast_to(tensor, shape) if is_sparse(tensor) else tensor.expand(shape) for tensor in tensors)


def transpose(input, dim0, dim1, *ignored):
    first, second = one_dim(dim0, input.ndim), one_dim(dim1, input.ndim)
    dims = list(range(input.ndim))
    dims[first], dims[second] = second, first
    kind, indices, values, _ = parts(input)
    if kind == "coo" or first == second:
        return permute(input, dims)
    batch = batch_dims(parts(input))
    if {first, second} != {batch, batch + 1}:
        raise RuntimeError(f"transpose(): can only transpose the two sparse dimensions of a {kind} tensor")
    values = values.transpose(batch + 1, batch + 2) if kind in BLOCKS else values
    return make(TURNED[kind], indices, values, [input.shape[dim] for dim in dims])


def flip(input):
    if input.ndim > 2 or is_sparse(input) and (sparse_dim(input) > 2 or dense_dim(input)):
        raise RuntimeError(f"t() expects a tensor with <= 2 sparse and 0 dense dimensions, but got {sparse_dim(input)} sparse and {dense_dim(input)} dense dimensions")
    return transpose(input, 0, 1) if input.ndim == 2 else with_values(input, parts(input).values)


def turned(input):
    return permute(input, tuple(reversed(range(input.ndim))))


def movedim(input, source, destination):
    source, destination = ([dim] if isinstance(dim, int) else list(dim) for dim in (source, destination))
    source, destination = [one_dim(dim, input.ndim) for dim in source], [one_dim(dim, input.ndim) for dim in destination]
    if len(source) != len(destination) or len(set(source)) != len(source) or len(set(destination)) != len(destination):
        raise RuntimeError("movedim: source and destination must be the same number of different dimensions")
    order, rest = [None] * input.ndim, iter([dim for dim in range(input.ndim) if dim not in source])
    for start, end in zip(source, destination):
        order[end] = start
    return permute(input, [next(rest) if dim is None else dim for dim in order])


def unsqueeze(input, dim):
    only(("coo",), "unsqueeze", input)
    dim, ((indices,), values, _) = one_dim(dim, input.ndim + 1), parts(input)[1:]
    count, shape = indices.shape[0], [*input.shape[:dim], 1, *input.shape[dim:]]
    if dim > count:
        return coo(indices, values.unsqueeze(dim - count + 1), shape)
    zeros = rt.zeros(1, indices.shape[1], dtype="int64")
    return coo(rt.cat([indices[:dim], zeros, indices[dim:]]), values, shape)


def squeeze(input, dim=None):
    only(("coo",), "squeeze", input)
    dims = range(input.ndim) if dim is None else dims_of(dim, input.ndim)
    for one in sorted(dims, reverse=True):
        input = select(input, one, 0) if input.shape[one] == 1 else input
    return input


def select(input, dim, index):
    dim = one_dim(dim, input.ndim)
    size = input.shape[dim]
    if not -size <= index < size:
        raise IndexError(f"select(): index {index} out of range for tensor of size {list(input.shape)} at dimension {dim}")
    index, input = index % size, as_coo(input)
    (indices,), values, known = parts(input)[1:]
    count, shape = indices.shape[0], [*input.shape[:dim], *input.shape[dim + 1 :]]
    if dim >= count:
        return coo(indices, values.select(dim - count + 1, index), shape, known)
    chosen = indices[dim] == index
    if count == 1:
        return values[chosen].sum(0).to(values.dtype)
    rows = [row for row in range(count) if row != dim]
    return coo(indices[rows][:, chosen], values[chosen], shape, known)


def index_select(input, dim, index):
    only(("coo",), "index_select", input)
    dim, ((indices,), values, _) = one_dim(dim, input.ndim), parts(input)[1:]
    count, index = indices.shape[0], index.reshape(-1).to("int64")
    size = input.shape[dim]
    if index.numel() and bool(((index < -size) | (index >= size)).any()):
        raise IndexError(f"index_select(): index out of range for the dimension {dim} of size {size}")
    index, shape = rt.where(index < 0, index + size, index), [*input.shape[:dim], index.shape[0], *input.shape[dim + 1 :]]
    if dim >= count:
        return coo(indices, values.index_select(dim - count + 1, index), shape, parts(input).coalesced)
    order = indices[dim].argsort(stable=True)
    counts = indices[dim].bincount(minlength=size)
    starts, each = (counts.cumsum(0) - counts)[index], counts[index]
    which = rt.arange(index.shape[0]).repeat_interleave(each)
    chosen = order[rt.arange(which.shape[0]) - (each.cumsum(0) - each - starts)[which]]
    rows = indices[:, chosen]
    rows[dim] = which
    return coo(rows, values[chosen], shape)


def narrow_copy(input, dim, start, length):
    only(("coo",), "narrow_copy", input)
    dim, ((indices,), values, known) = one_dim(dim, input.ndim), parts(input)[1:]
    size, count = input.shape[dim], indices.shape[0]
    start = start + size if start < 0 else start
    if length < 0 or not 0 <= start <= size or start + length > size:
        raise RuntimeError(f"Invalid range to narrow. range(start, start+length) = range({start}, {start + length}) must be a subset of range(0, {size}).")
    shape = [*input.shape[:dim], length, *input.shape[dim + 1 :]]
    if dim >= count:
        return coo(indices, values.narrow(dim - count + 1, start, length), shape, known)
    chosen = (indices[dim] >= start) & (indices[dim] < start + length)
    rows = indices[:, chosen]
    rows[dim] = rows[dim] - start
    return coo(rows, values[chosen], shape, known)


def unbind(input, dim=0):
    dim = one_dim(dim, input.ndim)
    return tuple(select(input, dim, index) for index in range(input.shape[dim]))


def getitem(self, key):
    keys = key if isinstance(key, tuple) else (key,)
    given = sum(one is not None and one is not Ellipsis for one in keys)
    if given > self.ndim:
        raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
    if not any(one is Ellipsis for one in keys):
        keys = (*keys, Ellipsis)
    place = next(place for place, one in enumerate(keys) if one is Ellipsis)
    keys, dim, result = (*keys[:place], *[slice(None)] * (self.ndim - given), *keys[place + 1 :]), 0, self
    for key in keys:
        if key is None:
            result, dim = unsqueeze(result, dim), dim + 1
        elif isinstance(key, slice):
            start, stop, step = key.indices(result.shape[dim])
            if step != 1:
                raise RuntimeError("a sparse tensor only has slices with the step 1")
            if (start, stop) != (0, result.shape[dim]):
                result = narrow_copy(result, dim, start, max(stop - start, 0))
            dim += 1
        elif isinstance(key, Tensor) and key.ndim == 1 and key.dtype == "int64" and is_sparse(result):
            result, dim = index_select(result, dim, key), dim + 1
        elif isinstance(key, (bool, Tensor)) and not (isinstance(key, Tensor) and not key.ndim and key.dtype != "bool") or not hasattr(key, "__index__"):
            raise IndexError("a sparse tensor can only be indexed with integers, slices, None, `...` and rows of integers")
        else:
            result = select(result, dim, int(key)) if is_sparse(result) else result.select(dim, int(key))
    return result


def cat(tensors, dim=0, *, axis=None):
    dim, tensors = dim if axis is None else axis, list(tensors)
    for place, tensor in enumerate(tensors):
        if kind_of(tensor) != "coo":
            raise RuntimeError(f"Concatenating sparse tensors, but a {'dense' if not is_sparse(tensor) else kind_of(tensor)} tensor was found at position {place}.")
    first = tensors[0]
    dim, count = one_dim(dim, first.ndim), sparse_dim(first)
    for place, tensor in enumerate(tensors[1:], 1):
        if tensor.ndim != first.ndim or sparse_dim(tensor) != count or any(a != b for at, (a, b) in enumerate(zip(tensor.shape, first.shape)) if at != dim):
            raise RuntimeError(f"All tensors must have the same shape: {list(first.shape)} (except in the concatenating dimension), but found shape: {list(tensor.shape)} at position {place}.")
    dtype = functools.reduce(rt.promote_types, [tensor.dtype for tensor in tensors])
    found, sizes = [parts(tensor) for tensor in tensors], [tensor.shape[dim] for tensor in tensors]
    shape, before = [*first.shape[:dim], sum(sizes), *first.shape[dim + 1 :]], [0, *itertools.accumulate(sizes)]
    rows, values = [], []
    for (_, (indices,), numbers, _), start, size in zip(found, before, sizes):
        numbers = numbers.to(dtype)
        if dim < count:
            indices = indices.clone()
            indices[dim] = indices[dim] + start
        else:
            place = dim - count + 1
            zeros = [rt.zeros(*numbers.shape[:place], width, *numbers.shape[place + 1 :], dtype=dtype) for width in (start, before[-1] - start - size)]
            numbers = rt.cat([zeros[0], numbers, zeros[1]], place)
        rows.append(indices)
        values.append(numbers)
    return coo(rt.cat(rows, 1), rt.cat(values), shape)


def stack(tensors, dim=0, *, axis=None):
    tensors = list(tensors)
    if any(tensor.shape != tensors[0].shape for tensor in tensors):
        raise RuntimeError("stack expects each tensor to be equal size")
    return cat([unsqueeze(tensor, dim if axis is None else axis) for tensor in tensors], dim if axis is None else axis)


# The parts, for users


def coalesce(self):
    only(("coo",), "coalesce", self)
    return coalesced(self)


def is_coalesced(self):
    only(("coo",), "is_coalesced", self)
    return parts(self).coalesced


def indices(self):
    only(("coo",), "indices", self)
    if not parts(self).coalesced:
        raise RuntimeError("Cannot get indices on an uncoalesced tensor, please call .coalesce() first")
    return parts(self).indices[0]


def own_indices(self):
    only(("coo",), "_indices", self)
    return parts(self).indices[0]


def values(self):
    if not is_sparse(self):
        raise RuntimeError("values expected sparse tensor layout but got Strided")
    if not parts(self).coalesced:
        raise RuntimeError("Cannot get values on an uncoalesced tensor, please call .coalesce() first")
    return parts(self).values


def count(self):
    if not is_sparse(self):
        raise NotImplementedError("_nnz: a dense tensor has no number of positions")
    found = parts(self)
    return found.indices[-1].shape[1] if found.layout == "coo" else found.indices[1].shape[-1]


def position(name, place, kinds, expected):
    def get(self):
        only(kinds, name, self, f"sparse {expected} compressed tensor")
        return parts(self).indices[place]

    get.__name__ = name
    return get


def copied(name):
    def copy(input):
        return getattr(input, name)().clone()

    copy.__name__ = f"{name}_copy"
    return copy


def sparse_resize_(self, size, sparse_dim, dense_dim):
    return resize(self, size, sparse_dim, dense_dim)


def resize(self, size, sparse, dense, clear=False):
    size = tuple(size)
    if len(size) != sparse + dense:
        raise RuntimeError(f"number of dimensions must be sparse_dim ({sparse}) + dense_dim ({dense}), but got {len(size)}")
    only(("coo",), "sparse_resize_", self)
    (indices,), numbers, known = parts(self)[1:]
    if clear or not indices.shape[1]:
        return replace(self, coo(rt.zeros(sparse, 0, dtype="int64"), rt.zeros(0, *size[sparse:], dtype=self.dtype), size, True))
    old, options = tuple(self.shape), "You could try the following options:\n1. If you need an empty sparse tensor of this size, call `x = torch.sparse_coo_tensor(size)`."
    if sparse != indices.shape[0]:
        raise RuntimeError(f"changing the number of sparse dimensions (from {indices.shape[0]} to {sparse}) on a non-empty sparse tensor is not supported.\n{options}")
    if dense != numbers.ndim - 1:
        raise RuntimeError(f"changing the number of dense dimensions (from {numbers.ndim - 1} to {dense}) on a non-empty sparse tensor is not supported.\n{options}")
    for name, start, end in (("sparse", 0, sparse), ("dense", sparse, len(size))):
        if any(new < before for new, before in zip(size[start:end], old[start:end])):
            raise RuntimeError(f"shrinking the size of {name} dimensions (from {list(old[start:end])} to {list(size[start:end])}) on a non-empty sparse tensor is not supported.\n{options}")
    for dim, new in enumerate(size[sparse:], 1):
        if new > numbers.shape[dim]:
            zeros = rt.zeros(*numbers.shape[:dim], new - numbers.shape[dim], *numbers.shape[dim + 1 :], dtype=self.dtype)
            numbers = rt.cat([numbers, zeros], dim)
    return replace(self, coo(indices, numbers, size, known))


def resize_as_sparse_(self, other, *, memory_format=None):
    if kind_of(self) == "coo" and kind_of(other) == "coo":
        return resize(self, other.shape, sparse_dim(other), dense_dim(other)) if self.shape != other.shape else self
    if kind_of(self) != kind_of(other):
        raise RuntimeError("resize_as_sparse_: self and other must have the same layout")
    return self if self.shape == other.shape else replace(self, empty_like(other, self.dtype))


# Single tensors as a whole


def clone(self, *, memory_format=None):
    kind, indices, numbers, known = parts(self)
    return make(kind, [index.clone() for index in indices], numbers.clone(), self.shape, known)


def detach(self):
    return with_values(self, parts(self).values.detach())


def detach_(self):
    if self.is_leaf:
        return self.requires_grad_(False)
    rt._set_parts(self, detach(self))
    return self


def shown(self, *, tensor_contents=None):
    """The parts, as PyTorch writes them."""
    found = parts(self)
    names = ("indices",) if found.layout == "coo" else names_of(found.layout)
    lines = []
    for name, value in zip((*names, "values"), (*found.indices, found.values.detach())):
        text = repr(value)
        if not value.numel():
            text = f"tensor([], size={tuple(value.shape)})"
        lines.append(f"{name}={text}".replace("\n", "\n" + " " * (8 + len(name))))
    # The numbers show their dtype, if there are any.
    kind = "" if found.values.numel() or self.dtype in (rt.get_default_dtype(), "int64", "bool") else f"dtype=torch.{self.dtype}, "
    end = f"size={tuple(self.shape)}, nnz={count(self)}, {kind}layout={self.layout}"
    if self.requires_grad:
        end += ", requires_grad=True" if self.is_leaf else f", grad_fn=<{self.grad_fn.name()}>"
    return "tensor(" + ",\n       ".join([*lines, end]) + ")"


def item(self):
    if self.numel() != 1:
        raise RuntimeError(f"a Tensor with {self.numel()} elements cannot be converted to Scalar")
    return to_dense(self).item()


def no_numpy(self, *args, **options):
    raise TypeError(f"can't convert {NAMES[kind_of(self)]} layout tensor to numpy. Use Tensor.to_dense() first.")


def type_name(self, dtype=None, *args, **options):
    if dtype is not None:
        return self.to(dtype)
    if kind_of(self) != "coo":
        raise RuntimeError(f"a {kind_of(self)} tensor has no type name")
    return "torch.sparse." + parts(self).values.type().replace("torch.", "")


def deepcopy(self, memo):
    if not self.is_leaf:
        raise RuntimeError("Only Tensors created explicitly by the user support the deepcopy protocol at the moment; use tensor.detach().clone()")
    result = clone(detach(self))
    gradient = self.grad
    if type(self) is not Tensor:
        result = type(self)(result, self.requires_grad)
    elif self.requires_grad:
        result.requires_grad_()
    if gradient is not None:
        result.grad = gradient.detach().clone()
    memo[id(self)] = result
    return result


def rebuilt(kind, indices, values, shape, known, requires_grad):
    result = make(kind, indices, values, shape, known)
    return result.requires_grad_() if requires_grad else result


def reduced(self, protocol=None):
    found = parts(self)
    return rebuilt, (found.layout, list(found.indices), found.values.detach(), tuple(self.shape), found.coalesced, self.requires_grad)


def new_like(name, compressed_only=True):
    dense = getattr(rt, name)

    def create(input, *args, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None, **options):
        dtype = as_dtype(dtype) or input.dtype
        if layout is not None and layout != input.layout:
            if layout != rt.strided:
                raise RuntimeError(f"{name}: a {input.layout} tensor cannot give a tensor with the layout {layout}")
            values = dense(rt.zeros(tuple(input.shape), dtype=dtype), *args, **options)
            return finish(values, device, requires_grad)
        if name in ("zeros_like", "empty_like"):
            return finish(empty_like(input, dtype), device, requires_grad)
        if kind_of(input) == "coo":
            raise NotImplementedError(f"{name}: a sparse coo tensor cannot be filled with other numbers than 0")
        return finish(with_values(input, dense(parts(input).values.detach(), *args, dtype=dtype, **options)), device, requires_grad)

    create.__name__ = name
    return create


# Gradients


def gradient_values(tensor, gradient):
    """The gradient for the values of a sparse tensor, from one for the whole tensor."""
    if gradient is None:
        return None
    if gradient.shape != tensor.shape:
        raise RuntimeError(f"Mismatch in shape: the gradient has a shape of {list(gradient.shape)} and the sparse tensor has a shape of {list(tensor.shape)}.")
    return parts(sparse_mask(gradient, tensor)).values


native_backward = rt._run_backward


def run_backward(outputs, gradients, inputs, *options):
    """The values of a sparse tensor have its graph, so its gradient is that of the values."""
    if not watch.sparse or not any(is_sparse(value) for value in (*outputs, *(inputs or ()))):
        return native_backward(outputs, gradients, inputs, *options)
    gradients = [gradient_values(output, gradient) if is_sparse(output) else gradient for output, gradient in zip(outputs, gradients)]
    outputs, known = [parts(output).values if is_sparse(output) else output for output in outputs], inputs
    if inputs is not None:
        inputs = [parts(value).values if is_sparse(value) else value for value in inputs]
    found = native_backward(outputs, gradients, inputs, *options)
    if found is None:
        return None
    return [gradient_of(value, gradient) if gradient is not None and is_sparse(value) else gradient for value, gradient in zip(known, found)]


def register_hook(self, hook):
    def run(gradient):
        changed = hook(gradient_of(self_parts, gradient))
        return None if changed is None else gradient_values(self_parts, changed)

    self_parts = detach(self)
    return parts(self).values.register_hook(run)


def set_grad(native):
    def set_one(self, gradient):
        if watch.sparse and isinstance(gradient, Tensor) and is_sparse(self):
            if gradient.shape != self.shape:
                raise RuntimeError(f"assigned grad has shape {list(gradient.shape)}, but the tensor has {list(self.shape)}")
            if not is_sparse(gradient):
                raise RuntimeError("the gradient of a sparse tensor must be sparse, too")
            mask = with_values(self, rt.zeros_like(parts(self).values.detach()))
            if add(coalesced(as_coo(gradient.detach())), coalesced(as_coo(mask)))._nnz() != coalesced(as_coo(mask))._nnz():
                raise RuntimeError("the gradient has positions that the sparse tensor does not have")
            parts(self).values.grad = gradient_values(self, gradient).detach()
        else:
            native.__set__(self, gradient)

    def get(self):
        gradient = native.__get__(self)
        if gradient is None or not watch.sparse or kind_of(self) != "coo" or parts(self).coalesced:
            return gradient
        # shortcut: a copy, whose functions in place raise an error. Only its `_values()` can still be changed without an effect.
        gradient._is_copy = True
        return gradient

    return property(get, set_one)


# `rustorch.sparse`


class check_sparse_tensor_invariants:
    """Rustorch always checks the positions, so that a wrong one is never used. This also asks for sorted ones."""

    on = False

    def __init__(self, enable=True):
        self.state, self.before = enable, []

    @staticmethod
    def is_enabled():
        return watch_invariants.on

    @staticmethod
    def enable():
        watch_invariants.on = True

    @staticmethod
    def disable():
        watch_invariants.on = False

    def __enter__(self):
        self.before.append(watch_invariants.on)
        watch_invariants.on = self.state

    def __exit__(self, *error):
        watch_invariants.on = self.before.pop()

    def __call__(self, function):
        @functools.wraps(function)
        def call(*args, **options):
            with type(self)(self.state):
                return function(*args, **options)

        return call


watch_invariants = check_sparse_tensor_invariants


def spdiags(diagonals, offsets, shape, layout=None):
    """A matrix with the rows of `diagonals` on its diagonals. The columns of `diagonals` are those of the matrix."""
    diagonals, offsets = diagonals[None] if diagonals.ndim == 1 else diagonals, offsets.reshape(-1)
    if diagonals.ndim != 2:
        raise ValueError("Diagonals must be vector or matrix")
    if len(shape) != 2:
        raise ValueError("Output shape must be 2d")
    if layout is not None and KINDS.get(layout) not in ("coo", "csr", "csc"):
        raise ValueError(f"Only output layouts (Sparse, SparseCsc, SparseCsr) are supported, got {layout}")
    if offsets.shape[0] != diagonals.shape[0]:
        raise ValueError(f"Number of diagonals ({diagonals.shape[0]}) does not match the number of offsets ({offsets.shape[0]})")
    if offsets.unique().shape[0] != offsets.shape[0]:
        raise ValueError("Offset tensor contains duplicate values")
    rows, values = [], []
    for line, offset in enumerate(offsets.tolist()):
        if not -shape[0] < offset < shape[1] and shape[0] and shape[1]:
            raise ValueError(f"Diagonal {offset} does not exist in output shape {tuple(shape)}. Valid offsets for this shape: [{1 - shape[0]}, {shape[1] - 1}]")
        columns = rt.arange(max(0, offset), max(max(0, offset), min(shape[1], shape[0] + offset, diagonals.shape[1])))
        rows.append(rt.stack([columns - offset, columns]))
        values.append(diagonals[line][columns])
    result = coo(rt.cat(rows, 1), rt.cat(values), shape)
    return result if layout in (None, LAYOUTS["coo"]) else to_sparse(coalesced(result), layout=layout)


def spsolve(input, other, *, left=True):
    raise RuntimeError("sparse.spsolve needs a GPU in PyTorch 2.9.1, and Rustorch runs on the CPU only")


def as_sparse_gradcheck(gradcheck):
    """`gradcheck` for functions with sparse inputs: it changes their values, but not the positions."""

    @functools.wraps(gradcheck)
    def check(func, inputs, **options):
        options.pop("masked", None)
        inputs = tuple(inputs) if isinstance(inputs, (tuple, list)) else (inputs,)

        def dense(*values):
            results = func(*(with_values(known, value) if is_sparse(known) else value for known, value in zip(inputs, values)))
            single = not isinstance(results, (tuple, list))
            results = tuple(parts(result).values if is_sparse(result) else result for result in ((results,) if single else results))
            return results[0] if single else results

        return gradcheck(dense, tuple(parts(value).values.detach().clone().requires_grad_(value.requires_grad) if is_sparse(value) else value for value in inputs), **options)

    return check


def with_sparse_gradient(gather):
    """`gather` with the option `sparse_grad`."""

    @functools.wraps(gather)
    def call(input, dim, index, *, sparse_grad=False, **options):
        if not sparse_grad or options or not tracked(input):
            return gather(input, dim, index, **options)
        kept, shape = rt._keep(index), tuple(input.shape)

        def backward(gradient):
            index = kept().to("int64")
            indices = rt.ones_like(index).nonzero().t() if shape else rt.zeros(0, 1, dtype="int64")
            if shape:
                indices[dim] = index.reshape(-1)
            return [coo(indices, gradient.reshape(-1), shape)]

        return gather(input.detach(), dim, index)._with_backward([input], backward, "GatherBackward0")

    return call


def with_layout(name):
    """`zeros` and `empty` can make sparse tensors without positions."""
    dense = getattr(rt, name)

    @functools.wraps(dense)
    def create(*args, layout=None, **options):
        if layout is None or layout == rt.strided:
            return dense(*args, **options)
        if name not in ("zeros", "empty") or layout not in KINDS:
            raise RuntimeError(f"{name}: there is no tensor with the layout {layout}")
        shape = options.pop("size", None) or (args[0] if len(args) == 1 and not isinstance(args[0], int) else args)
        options.pop("memory_format", None)
        empty = sparse_coo_tensor(tuple(shape), **options)
        return empty if layout == rt.sparse_coo else to_sparse(empty, layout=layout)

    return create


def install():
    for kind, value in LAYOUTS.items():
        setattr(rt, "strided" if kind == "strided" else f"sparse_{kind}", value)
    rt.layout = layout
    rt.sparse_coo_tensor, rt.sparse_compressed_tensor = sparse_coo_tensor, sparse_compressed_tensor
    for name in ("indices", "values", "crow_indices", "col_indices", "ccol_indices", "row_indices"):
        setattr(rt, f"{name}_copy", copied(name))
    for kind in ("csr", "csc", "bsr", "bsc"):
        setattr(rt, f"sparse_{kind}_tensor", compressed_creator(kind))
        setattr(Tensor, f"to_sparse_{kind}", to_kind(kind))
    softmax, log_softmax = softmax_of(False), softmax_of(True)
    place = submodule(
        "sparse", mm=sparse_mm, sum=sparse_sum, addmm=lambda mat, mat1, mat2, *, beta=1.0, alpha=1.0: rt.addmm(mat, mat1, mat2, beta=beta, alpha=alpha),
        sampled_addmm=sampled_addmm, softmax=softmax, log_softmax=log_softmax, spdiags=spdiags, spsolve=spsolve,
        check_sparse_tensor_invariants=check_sparse_tensor_invariants, as_sparse_gradcheck=as_sparse_gradcheck,
    )
    place.addmm.__name__ = "addmm"
    for name, function in (("smm", smm), ("hspmm", hspmm), ("hsmm", hspmm), ("sspaddmm", sspaddmm), ("saddmm", addmm), ("spmm", matmul), ("dsmm", matmul), ("resize_as_sparse_", resize_as_sparse_)):
        setattr(rt, name, function)
    methods = {
        "to_dense": to_dense, "to_sparse": to_sparse, "to_sparse_coo": lambda self: to_sparse(self), "sparse_mask": sparse_mask, "sparse_dim": sparse_dim,
        "dense_dim": dense_dim, "coalesce": coalesce, "is_coalesced": is_coalesced, "indices": indices, "values": values, "_nnz": count,
        "_indices": own_indices, "sparse_resize_": sparse_resize_,
        "sparse_resize_and_clear_": lambda self, size, sparse_dim, dense_dim: resize(self, size, sparse_dim, dense_dim, True),
        "resize_as_sparse_": resize_as_sparse_, "smm": smm, "sspaddmm": sspaddmm,
        "crow_indices": position("crow_indices", 0, ROWS, "row"), "col_indices": position("col_indices", 1, ROWS, "row"),
        "ccol_indices": position("ccol_indices", 0, ("csc", "bsc"), "column"), "row_indices": position("row_indices", 1, ("csc", "bsc"), "column"),
    }
    for name, method in methods.items():
        setattr(Tensor, name, method)
    # Existing programs read the property as a list; for a sparse tensor it is a method, as in PyTorch.
    listed = Tensor._values
    Tensor._values = property(lambda self: (lambda: parts(self).values) if is_sparse(self) else listed.__get__(self))
    Tensor.is_sparse = property(lambda self: rt._layout(self) == "coo")
    Tensor.is_sparse_csr = property(lambda self: rt._layout(self) == "csr")
    Tensor.layout = property(lambda self: LAYOUTS[rt._layout(self)])
    Tensor.grad = set_grad(Tensor.grad)
    Tensor.data = property(lambda self: self.detach(), Tensor.data.fset)
    rt._run_backward = run_backward
    rt.gather, Tensor.gather = with_sparse_gradient(rt.gather), with_sparse_gradient(Tensor.gather)
    fill_table()
    for name in ("zeros", "empty", "ones", "full", "rand", "randn"):
        setattr(rt, name, with_layout(name))


def fill_table():
    """The functions that `_dispatch` calls when an argument is sparse."""
    for names, merges in ((SUMS, False), (PLAIN, False), (ZEROS, True)):
        for name in names.split():
            dense = getattr(rt, name)
            SPARSE[name] = values_only(name, dense, merges)
            if hasattr(Tensor, f"{name}_"):
                SPARSE[f"{name}_"] = values_in_place(name, SPARSE[name], merges)
    SPARSE["out"] = store
    SPARSE["fix_"], relu = SPARSE["trunc_"], SPARSE["relu"]
    for names, function in {
        "mul multiply __mul__ __rmul__": multiply, "div divide true_divide __truediv__": divide, "floor_divide __floordiv__": floor_divide,
        "pow __pow__": lambda input, exponent, modulo=None: power(input, exponent), "add __add__ __radd__": add,
        "sub subtract __sub__": subtract, "__rsub__": lambda self, other: subtract(other, self), "mul_ multiply_ __imul__": multiply_,
        "div_ divide_ true_divide_ __itruediv__": divide_, "add_ __iadd__": add_, "sub_ subtract_ __isub__": subtract_,
        "floor_divide_ __ifloordiv__": lambda self, other: divide_(self, other, rounding_mode="floor"),
        "pow_": lambda self, exponent: replace(self, power(self, exponent)), "zero_": zero_, "copy_": copy_, "fill_": fill_, "ldexp": ldexp,
        "ldexp_": lambda self, other: replace(self, ldexp(self, other)), "__abs__": SPARSE["abs"], "__neg__": SPARSE["neg"], "__pos__": SPARSE["positive"],
        "matmul mm mv __matmul__": matmul, "__rmatmul__": lambda self, other: matmul(other, self), "bmm": bmm, "addmm": addmm, "addmm_": addmm_,
        "addmv": addmv, "sum": total, "norm": norm, "any": any_of, "permute": permute,
        "transpose swapaxes swapdims": transpose, "t": flip, "T": turned, "mT": lambda self: transpose(self, -2, -1),
        "adjoint mH": lambda self: SPARSE["conj"](transpose(self, -2, -1)), "H": lambda self: SPARSE["conj"](flip(self)),
        "movedim moveaxis": movedim, "unsqueeze": unsqueeze, "squeeze": squeeze, "select": select, "index_select": index_select, "narrow_copy narrow": narrow_copy,
        "unbind": unbind, "__getitem__": getitem, "__iter__": lambda self: iter(unbind(self)), "cat concat concatenate": cat, "stack": stack,
        "clone": clone, "detach": detach, "detach_": detach_, "__repr__": shown, "item": item, "__bool__": lambda self: bool(item(self)),
        "__float__": lambda self: float(item(self)), "__int__": lambda self: int(item(self)), "numpy __array__": no_numpy, "type": type_name,
        "__deepcopy__": deepcopy, "__reduce_ex__ __reduce__": reduced, "register_hook": register_hook,
        "contiguous": lambda self, memory_format=None: self, "stride": lambda self, dim=None: tuple(0 for _ in self.shape) if dim is None else 0,
        "relu": lambda input, inplace=False: relu(input), "linear": linear, "flatten": flatten, "broadcast_tensors": broadcast_tensors, "to": convert,
        "fill": fill, "is_contiguous": lambda self, memory_format=None: False,
        "float_power": lambda input, exponent: power(input.to("complex128" if input.is_complex() else "float64"), exponent),
    }.items():
        for one in names.split():
            SPARSE[one] = function
    # Their own steps would leave out the zeros without an error.
    for name in ("isfinite", "isreal", "nansum", "new", "softmax", "log_softmax"):
        SPARSE[name] = unsupported(name)
    for name in ("transpose", "swapaxes", "swapdims", "t", "unsqueeze"):
        SPARSE[f"{name}_"] = functools.partial(in_place, SPARSE[name])
    for name in ("zeros_like", "empty_like", "ones_like", "full_like", "rand_like", "randn_like", "randint_like"):
        SPARSE[name] = new_like(name)


def unsupported(name):
    def refuse(*args, **options):
        raise RuntimeError(f"{name} does not support sparse tensors. Use to_dense() first")

    return refuse


def in_place(function, self, *args):
    return replace(self, function(self, *args))
