"""Tensors: `Size`, `dtype` and `device`, ways to make tensors, and their everyday methods.

These files only combine what the Rust library computes. `everyday.py` adds the names to `rustorch`.
"""

import functools
import itertools
import math
import numbers
import sys
import threading
import types
from collections import namedtuple

import rustorch._native as rt

Tensor = rt.Tensor


def submodule(path, **names):
    """`rustorch.<path>`, which `import` also finds."""
    module = types.ModuleType(f"rustorch.{path}")
    vars(module).update(names)
    sys.modules[module.__name__] = module
    parent, _, name = module.__name__.rpartition(".")
    setattr(rt if parent == "rustorch" else sys.modules[parent], name, module)
    return module


class Size(tuple):
    """A shape. It also equals a list with the same numbers."""

    __slots__ = ()

    def __eq__(self, other):
        return tuple.__eq__(self, tuple(other) if isinstance(other, list) else other)

    def __ne__(self, other):
        return not self == other

    __hash__ = tuple.__hash__

    def __getitem__(self, index):
        result = tuple.__getitem__(self, index)
        return Size(result) if isinstance(index, slice) else result

    def __add__(self, other):
        return Size(tuple(self) + tuple(other))

    def __repr__(self):
        return f"rustorch.Size({list(self)})"

    def numel(self):
        return math.prod(self)


class dtype(str):
    """The name of a dtype: `rustorch.float32 == "float32"`."""

    __slots__ = ()

    def __repr__(self):
        return f"rustorch.{self}"

    def __reduce__(self):
        return dtype, (str(self),)

    @property
    def is_floating_point(self):
        return "float" in self

    @property
    def is_signed(self):
        return not self.startswith(("uint", "bool"))

    @property
    def is_complex(self):
        return self.startswith("complex")

    def to_real(self):
        """The dtype of the parts of complex numbers."""
        return DTYPES[PARTS.get(self, self)]

    def to_complex(self):
        """The dtype of complex numbers with these parts."""
        for name, part in PARTS.items():
            if self in (name, part):
                return DTYPES[name]
        return DTYPES["complex64"]

    @property
    def itemsize(self):
        return 1 if self == "bool" else int(self.lstrip("abcdefghijklmnopqrstuvwxyz")) // 8


NAMES = "bool uint8 int8 int16 int32 int64 uint16 uint32 uint64 float16 bfloat16 float32 float64 complex32 complex64 complex128"
DTYPES = {name: dtype(name) for name in NAMES.split()}
SHORT_NAMES = {"short": "int16", "int": "int32", "long": "int64", "half": "float16", "float": "float32", "double": "float64"}
SHORT_NAMES.update(chalf="complex32", cfloat="complex64", cdouble="complex128")
PARTS = {"complex32": "float16", "complex64": "float32", "complex128": "float64"}
DEVICES = ("cpu", "cuda", "mps", "xpu", "xla", "hpu", "mtia", "meta")


class device(str):
    """Always the CPU: other devices are an error."""

    __slots__ = ()

    def __new__(cls, type="cpu", index=None):
        name = f"cuda:{type}" if isinstance(type, int) else str(type)
        kind = name.split(":")[0]
        if kind not in DEVICES:
            raise RuntimeError(f"Expected one of {', '.join(DEVICES)} device type at start of device string: {name}")
        if kind != "cpu":
            raise RuntimeError(f"Rustorch runs on the CPU only, so the device '{name}' is not available")
        return str.__new__(cls, "cpu")

    type = property(lambda self: "cpu")
    index = property(lambda self: None)

    def __repr__(self):
        return "device(type='cpu')"


CPU = device("cpu")


PYTHON_DTYPES = {float: "float64", int: "int64", bool: "bool", complex: "complex128"}


def as_dtype(value):
    """The name of a dtype. As in PyTorch, `float` means float64."""
    return PYTHON_DTYPES.get(value, value) if isinstance(value, type) else value


def inexact(tensor):
    """Whether the tensor has floats or complex numbers."""
    return tensor.is_floating_point() or tensor.is_complex()


def real_only(name, *inputs):
    """An error for complex numbers, for which the operation has no meaning."""
    for value in inputs:
        if isinstance(value, Tensor) and value.is_complex():
            raise NotImplementedError(f"{name} is not implemented for complex numbers, but got {value.dtype}")


def floating(tensor):
    """The tensor itself if it has floats or complex numbers, or else its numbers in the default dtype."""
    return tensor if inexact(tensor) else tensor.to(rt.get_default_dtype())


HALVES = {"float16": "float32", "bfloat16": "float32", "complex32": "complex64"}


def in_single(function):
    """Computes float16 and bfloat16 in float32 and rounds only the result, as the functions of PyTorch do."""

    @functools.wraps(function)
    def call(*args, **options):
        input = args[0] if args else next(iter(options.values()), None)
        dtype = input.dtype if isinstance(input, Tensor) else None
        if dtype not in HALVES or options.get("dtype") is not None:
            return function(*args, **options)
        tensors = [value for value in (*args, *options.values()) if isinstance(value, Tensor) and inexact(value)]
        if any(value.dtype != dtype for value in tensors):
            return function(*args, **options)
        convert = lambda value, before, after: value.to(after) if isinstance(value, Tensor) and value.dtype == before else value  # noqa: E731
        single = HALVES[dtype]
        args = [convert(value, dtype, single) for value in args]
        # `out` gets the finished result, so it has to stay the same tensor.
        result = function(*args, **{name: value if name == "out" else convert(value, dtype, single) for name, value in options.items()})
        return convert(result, "float32", "float16") if dtype == "complex32" and not result.is_complex() else convert(result, single, dtype)

    return call


def is_device(value):
    return isinstance(value, device) or isinstance(value, str) and value.split(":")[0] in DEVICES


def target(args, dtype=None, device=None, **ignored):
    """The dtype that the arguments of `to` name, or None."""
    unknown = set(ignored) - {"non_blocking", "copy", "memory_format"}
    if unknown:
        raise TypeError(f"to() got an unexpected keyword argument '{unknown.pop()}'")
    for value in args:
        if isinstance(value, Tensor):
            dtype = value.dtype
        elif is_device(value):
            device = value
        elif isinstance(value, str) or value in PYTHON_DTYPES:
            dtype = value
        elif value is not None and not isinstance(value, bool):
            raise TypeError(f"to() expects a dtype, a device or a tensor, not {type(value).__name__}")
    if device is not None:
        rt.device(device)
    return as_dtype(dtype)


# New tensors


def finish(tensor, device=None, requires_grad=False):
    if device is not None:
        rt.device(device)
    return tensor.requires_grad_() if requires_grad else tensor


def drawn(generator, create, *args, **options):
    """The result of `create`, with random numbers from `generator`."""
    if generator is None:
        return create(*args, **options)
    rt._use_generator(generator)
    try:
        return create(*args, **options)
    finally:
        rt._use_generator(None)


def creator(native):
    @functools.wraps(native)
    def create(*args, dtype=None, device=None, requires_grad=False, generator=None, **options):
        for ignored in ("pin_memory", "layout"):
            options.pop(ignored, None)
        if dtype is not None:
            options["dtype"] = as_dtype(dtype)
        return finish(drawn(generator, native, *args, **options), device, requires_grad)

    return create


def leaves(data, shape, depth, found, dtypes, typed=False):
    """Adds the numbers in nested sequences to `found`, their sizes to `shape`, and their dtypes to `dtypes`.

    With `typed`, they come from an array or a tensor, whose dtype is there already."""
    if hasattr(data, "dtype"):
        dtypes.add(str(data.dtype).split(".")[-1])
        typed = True
    if isinstance(data, Tensor) or hasattr(data, "tolist") and not isinstance(data, numbers.Number):
        data = data.tolist()
    if isinstance(data, (str, bytes, dict, set)) or not (hasattr(data, "__len__") and hasattr(data, "__getitem__")):
        if depth != len(shape):
            raise ValueError("expected sequences of equal length: the data is ragged")
        found.append(data)
        if not typed:
            dtypes.add("bool" if isinstance(data, bool) else "int64" if isinstance(data, numbers.Integral) else "default" if isinstance(data, numbers.Real) else "complex")
        return
    if depth == 64:
        raise ValueError("too many dimensions")
    if depth == len(shape) and not found:
        shape.append(len(data))
    elif depth >= len(shape) or shape[depth] != len(data):
        raise ValueError(f"expected sequence of length {shape[depth] if depth < len(shape) else 0} at dim {depth} (got {len(data)})")
    for item in data:
        leaves(item, shape, depth + 1, found, dtypes, typed)


def from_array(array, dtype=None):
    """A copy of a NumPy array."""
    name = array.dtype.name
    if dtype is not None and name != dtype:
        if name in DTYPES:
            return from_array(array).to(dtype)
        array, name = array.astype(dtype), dtype
    if name not in DTYPES:
        raise TypeError(
            f"Rustorch has no dtype {name}, only {', '.join(DTYPES)}. Convert the array first, for example with array.astype('float32')"
        )
    native = array.astype(array.dtype.newbyteorder("="))
    return Tensor._from_bytes(native.tobytes(), name, 0, list(array.shape), None)


def tensor(data, *, dtype=None, device=None, requires_grad=False, pin_memory=False):
    """A new tensor with a copy of `data`: a number, nested sequences or a NumPy array."""
    dtype = as_dtype(dtype)
    if isinstance(data, Tensor):
        result = data.detach().clone()
        result = result if dtype is None else result.to(dtype)
    elif hasattr(data, "__array_interface__") and hasattr(data, "astype"):
        result = from_array(data, dtype)
    else:
        shape, found, dtypes = [], [], set()
        leaves(data, shape, 0, found, dtypes)
        for value in found:
            if not isinstance(value, (numbers.Number, bool)) and not hasattr(value, "__float__"):
                raise TypeError(f"new(): invalid data type '{type(value).__name__}'")
        if dtype is None:
            default = rt.get_default_dtype()
            names = {name if name in DTYPES else default.to_complex() if name == "complex" else default for name in dtypes}
            dtype = functools.reduce(rt.promote_types, sorted(names)) if found else rt.get_default_dtype()
        # PyTorch wraps negative numbers in the unsigned dtypes, but only ints, and not in uint64.
        if dtype.startswith("uint") and any(value < 0 and (dtype == "uint64" or not isinstance(value, numbers.Integral)) for value in found):
            raise RuntimeError(f"value cannot be converted to type {dtype} without overflow")
        convert = bool if dtype == "bool" else complex if "complex" in dtype else float if "float" in dtype else int
        result = Tensor([convert(value) for value in found], shape, dtype)
    return finish(result, device, requires_grad)


def as_tensor(data, dtype=None, device=None):
    if isinstance(data, Tensor):
        return data.to(dtype=dtype, device=device)
    return tensor(data, dtype=dtype, device=device)


def from_numpy(array):
    """A copy: unlike in PyTorch, later changes to the array do not reach the tensor."""
    if not hasattr(array, "__array_interface__"):
        raise TypeError(f"expected np.ndarray (got {type(array).__name__})")
    return from_array(array)


def full(size, fill_value, *, dtype=None, device=None, requires_grad=False):
    if dtype is None:
        dtype = tensor(fill_value).dtype
    result = rt.zeros(size, dtype=as_dtype(dtype))
    result[...] = fill_value
    return finish(result, device, requires_grad)


def in_memory_order(input, create):
    """`create(shape)` for the shape of `input`. As in PyTorch, random numbers follow the order in memory."""
    order = input._memory_order()
    if order is None:
        return create(tuple(input.shape))
    return create(tuple(input.shape[dim] for dim in order[0])).permute(order[1])


def like(create, fill=None):
    """`fill` is the method that writes random numbers into a tensor."""

    def create_like(input, *args, dtype=None, device=None, requires_grad=False, memory_format=None):
        if fill and input._memory_order():
            result = in_memory_order(input, lambda shape: rt.zeros(shape, dtype=dtype or input.dtype))
            return finish(getattr(result, fill)(), device, requires_grad)
        return create(tuple(input.shape), *args, dtype=dtype or input.dtype, device=device, requires_grad=requires_grad)

    return create_like


def randint_like(input, low, high=None, *, dtype=None, device=None, requires_grad=False, memory_format=None):
    low, high = (0, low) if high is None else (low, high)
    return finish(in_memory_order(input, lambda shape: rt.randint(low, high, shape)).to(dtype or input.dtype), device, requires_grad)


def eye(n, m=None, *, dtype=None, device=None, requires_grad=False):
    rows, columns = rt.arange(n), rt.arange(n if m is None else m)
    return finish((rows.unsqueeze(1) == columns).to(dtype or rt.get_default_dtype()), device, requires_grad)


def linspace(start, end, steps, *, dtype=None, device=None, requires_grad=False):
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    some_complex = any(isinstance(value, complex) or isinstance(value, Tensor) and value.is_complex() for value in (start, end))
    dtype = as_dtype(dtype) or (rt.get_default_dtype().to_complex() if some_complex else rt.get_default_dtype())
    if DTYPES[dtype].is_complex:
        start, end = complex(start), complex(end)
        parts = [linspace(*ends, steps, dtype="float64") for ends in ((start.real, end.real), (start.imag, end.imag))]
        return finish(rt.complex(*parts).to(dtype), device, requires_grad)
    whole = not DTYPES[dtype].is_floating_point
    if whole:
        start, end = int(start), int(end)
        if dtype == "uint8":
            start, end = tensor([start, end], dtype=dtype).tolist()  # Negative numbers wrap.
    start, end = float(start), float(end)
    step = (end - start) / (steps - 1) if steps > 1 else 0.0
    half = steps // 2
    if dtype in ("float16", "bfloat16") and steps > 1:
        # Here every step of PyTorch's calculation rounds.
        first, last = tensor(start, dtype=dtype), tensor(end, dtype=dtype)
        step, places = (last - first) / (steps - 1), rt.arange(steps)
        values = rt.where(places < half, first + step * places.to(dtype), last - step * (steps - 1 - places).to(dtype))
        return finish(values, device, requires_grad)
    values = [start + step * i if i < half or steps == 1 else end - step * (steps - i - 1) for i in range(steps)]
    values = [int(value) for value in values] if whole else values
    return tensor(values, dtype=dtype, device=device, requires_grad=requires_grad)


native_randint = rt.randint


def check_range(low, high, dtype):
    """Random whole numbers from `low` to `high` - 1 have to fit in the dtype."""
    if dtype == "bool":
        least, most = 0, 1
    else:
        limits = (rt.finfo if DTYPES[dtype].is_floating_point else rt.iinfo)(dtype)
        least, most = limits.min, limits.max
    for name, value in (("from", low), ("to - 1", high - 1)):
        if not least <= value <= most:
            raise RuntimeError(f"{name} is out of bounds for {dtype}")


def randint(*args, dtype=None, **options):
    dtype, limits = as_dtype(dtype) or "int64", [value for value in args if isinstance(value, int)]
    low, high = options.get("low", limits[0] if len(limits) > 1 else 0), options.get("high", limits[-1] if limits else None)
    if dtype != "int64" and high is not None:
        check_range(low or 0, high, dtype)
    return native_randint(*args, **options).to(dtype)


def randperm(
    n, *, generator=None, dtype=None, device=None, requires_grad=False
):
    dtype = as_dtype(dtype) or "int64"
    if dtype == "bool" or dtype.startswith("uint") and dtype != "uint8":
        raise NotImplementedError(f"randperm is not implemented for {dtype}")
    if dtype == "float16" and n > 2049:
        raise RuntimeError("n cannot be greater than 2049 for Half type.")
    if n > 0:
        check_range(0, n, dtype)
    order = drawn(generator, rt._randperm, n).to(dtype)
    return finish(order, device, requires_grad)


# Methods of tensors


def size(self, dim=None):
    return self.shape if dim is None else self.shape[dim]


def to_numpy(self, *, force=False):
    """A copy: unlike in PyTorch, later changes to the array do not reach the tensor."""
    if self.requires_grad and not force:
        raise RuntimeError("Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
    if self.dtype == "complex32":
        raise TypeError("NumPy has no complex32. Convert the tensor first, for example with tensor.cfloat()")
    if self.dtype == "bfloat16":
        raise TypeError("NumPy has no bfloat16. Convert the tensor first, for example with tensor.float()")
    return self.detach().__array__()


native_to = Tensor.to


def tensor_to(self, *args, **options):
    dtype = target(args, **options)
    return self if dtype is None or self.dtype == dtype else native_to(self, dtype)


def not_available(self, *args, **options):
    raise RuntimeError("Rustorch runs on the CPU only, so .cuda() is not available. Use rustorch.cuda.is_available() to check")


Extremes = {name: namedtuple(name, ("values", "indices")) for name in ("max", "min", "sort", "topk")}


def extremum(name):
    all_elements, of_two = {"max": ("amax", "maximum"), "min": ("amin", "minimum")}[name]

    def find(self, dim=None, keepdim=False, *, other=None):
        if other is not None or isinstance(dim, Tensor):
            return getattr(self, of_two)(dim if other is None else other)
        if dim is None:
            return getattr(self, all_elements)()
        return Extremes[name](*self._extremum(dim, keepdim, name == "max"))

    return find


def spread(root):
    def compute(self, dim=None, unbiased=None, keepdim=False, *, correction=None):
        if isinstance(dim, bool):
            dim, unbiased = None, dim
        if correction is None:
            correction = 1 if unbiased is None or unbiased else 0
        return self._variance(dim, correction, keepdim, root)

    return compute


def tensor_sort(self, dim=-1, descending=False, stable=False):
    return Extremes["sort"](*self._sort(dim, descending))


def topk(self, k, dim=-1, largest=True, sorted=True):
    if self.ndim and -self.ndim <= dim < self.ndim and not 0 <= k <= self.shape[dim]:
        raise RuntimeError("selected index k out of range")
    return Extremes["topk"](*self._sort(dim, largest, k if self.ndim else 1))


def flags(self, result):
    """As in PyTorch, only uint8 gives uint8 instead of bool."""
    return result.to("uint8") if self.dtype == "uint8" else result


def tensor_all(self, dim=None, keepdim=False):
    if not self.numel():
        return flags(self, (self == 0).to("int64").sum(dim, keepdim) == 0)
    return flags(self, (self != 0).to("int64").amin(dim, keepdim) != 0)


def tensor_any(self, dim=None, keepdim=False):
    if not self.numel():
        return flags(self, (self != 0).to("int64").sum(dim, keepdim) != 0)
    return flags(self, (self != 0).to("int64").amax(dim, keepdim) != 0)


def kind_of_norm(name, input, dtype):
    """`dtype`, or an error if only one of it and the input is complex."""
    dtype = as_dtype(dtype)
    if dtype.is_complex != input.is_complex():
        kinds = "complex for complex" if input.is_complex() else "real for real"
        raise RuntimeError(f"{name}: dtype should be {kinds} inputs, but got {dtype}")
    return dtype


@in_single
def norm(self, p=2, dim=None, keepdim=False, *, dtype=None):
    if not inexact(self):
        raise RuntimeError(f"linalg.vector_norm: Expected a floating point or complex tensor as input. Got {self.dtype}")
    x = self if dtype is None else self.to(kind_of_norm("linalg.vector_norm", self, dtype))
    if p == "nuc":
        return rt.linalg.matrix_norm(x, p, tuple(range(x.ndim)) if dim is None else dim, keepdim)
    x = x.abs() if x.is_complex() else x
    p = 2 if p in (None, "fro") else p
    if p in (math.inf, -math.inf):
        return x.abs().amax(dim, keepdim) if p > 0 else x.abs().amin(dim, keepdim)
    if p == 1:
        return x.abs().sum(dim, keepdim)
    if p == 0:
        return (x != 0).to(x.dtype).sum(dim, keepdim) + (x.masked_fill(~x.isfinite(), 0) * 0).sum(dim, keepdim)
    if p != 2:
        size = x.detach().abs()
        total = (size**p).sum(dim, True) ** (1 / p)
        result = total if keepdim or not x.ndim else (size**p).sum(dim) ** (1 / p)
        dims = () if keepdim or not x.ndim or dim is None else sorted(place % x.ndim for place in ([dim] if isinstance(dim, int) else dim))

        def backward(gradient, result, x):
            size = x.abs()
            if dim is None and not keepdim:
                gradient, result = (value.reshape((1,) * x.ndim) for value in (gradient, result))
            for place in dims:
                gradient, result = gradient.unsqueeze(place), result.unsqueeze(place)
            slope = size ** (p - 1) if p >= 1 else (size ** (p - 1)).masked_fill(size == 0, 0)
            return [gradient * (x.detach().sign() * slope / result.masked_fill(result == 0, 1) ** (p - 1)).masked_fill(result == 0, 0)]

        return rt._derived("linalg_vector_norm", lambda x: norm(x, p, dim, keepdim), result, [x], backward)
    squares = x.square().sum(dim, keepdim)
    zero = squares == 0
    if not (squares.requires_grad and zero.any()):
        return squares.sqrt()
    return squares.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)  # The root has no derivative at 0.


def add_(self, other, *, alpha=1):
    self += other if alpha == 1 else other * alpha
    return self


def sub_(self, other, *, alpha=1):
    self -= other if alpha == 1 else other * alpha
    return self


def mul_(self, other):
    self *= other
    return self


def div_(self, other):
    self /= other
    return self


def fill_(self, value):
    self[...] = value
    return self


def copy_(self, source, non_blocking=False):
    self[...] = source
    return self


def clamp_(self, min=None, max=None):
    return copy_(self, self.detach().clamp(min, max))


def random_fill(create, normal):
    """Fills a tensor with new random numbers."""

    def fill(self, first=0.0, second=1.0, generator=None):
        if normal and second < 0:
            raise RuntimeError(f"normal expects std >= 0.0, but found std {second}")
        if not normal and first > second:
            raise RuntimeError(f"uniform_ expects to return a [from, to) range, but found from={first} > to={second}")
        if self.is_complex():
            fill(self.view_as_real(), first, second / math.sqrt(2) if normal else second, generator)
            return self
        if not self.is_floating_point():
            raise NotImplementedError(f"random numbers of this kind need a float dtype, but got {self.dtype}")
        # PyTorch computes a few normal numbers in float64, whatever the dtype, and also those for a view.
        few = normal and (self.numel() < 16 or not self.is_contiguous())
        if few:
            numbers = in_memory_order(self, lambda shape: drawn(generator, rt._draw, "normal", rt.zeros(shape, dtype="float64"), rt.ones(shape, dtype="float64")))
        else:
            numbers = in_memory_order(self, lambda shape: create(shape, dtype=self.dtype, generator=generator))
        if self.dtype in ("float16", "bfloat16") and not few:
            # The settings and the width round before the calculation.
            first, second = tensor([first, second], dtype=self.dtype).tolist()
            if not normal:
                return copy_(self, numbers.float() * float(tensor(second - first, dtype=self.dtype)) + first)
        return copy_(self, numbers * second + first if normal else numbers * (second - first) + first)

    return fill


def split(self, size, dim=0):
    total = self.shape[dim]
    if isinstance(size, int):
        size = [min(size, total - start) for start in range(0, total, size)] or [0]
    if sum(size) != total:
        raise RuntimeError(f"split_with_sizes expects split_sizes to sum exactly to {total}, but got split_sizes={list(size)}")
    before = (slice(None),) * (dim % self.ndim)
    ends = list(itertools.accumulate(size))
    return tuple(self[before + (slice(end - part, end),)] for end, part in zip(ends, size))


def chunk(self, chunks, dim=0):
    return split(self, max(1, -(-self.shape[dim] // chunks)), dim)


def set_data(self, value):
    self._become(value)


def install():
    rt.manual_seed = manual_seed
    shape, name, native_softmax = Tensor.shape, Tensor.dtype, {}
    Tensor.shape = property(lambda self: Size(shape.__get__(self)))
    Tensor.dtype = property(lambda self: DTYPES[name.__get__(self)])
    Tensor.device = property(lambda self: CPU)
    Tensor.data = property(Tensor.detach, set_data)
    Tensor.is_cuda = property(lambda self: False)
    for key in ("softmax", "log_softmax"):
        native_softmax[key] = getattr(Tensor, key)

        def along(self, dim, dtype=None, *, native=native_softmax[key]):
            return native(self if dtype is None else self.to(dtype), dim)

        setattr(Tensor, key, along)
    methods = {
        "size": size, "dim": lambda self: self.ndim, "nelement": Tensor.numel, "numpy": to_numpy, "to": tensor_to,
        "cpu": lambda self, memory_format=None: self, "cuda": not_available, "max": extremum("max"), "min": extremum("min"), "var": spread(False),
        "std": spread(True), "sort": tensor_sort, "argsort": lambda self, dim=-1, descending=False, stable=False: self._sort(dim, descending)[1],
        "topk": topk, "all": tensor_all, "any": tensor_any, "isnan": lambda self: self != self, "norm": norm,
        "isinf": lambda self: self.abs() == math.inf if inexact(self) else rt.zeros_like(self, dtype="bool"),
        "isfinite": lambda self: self.real.isfinite() & self.imag.isfinite() if self.is_complex() else self.abs() < math.inf if self.is_floating_point() else rt.ones_like(self, dtype="bool"),
        "logical_not": lambda self: self == 0, "logical_and": lambda self, other: (self != 0) & (other != 0),
        "logical_or": lambda self, other: (self != 0) | (other != 0), "expand_as": lambda self, other: self.expand(other.shape),
        "view_as": lambda self, other: self.view(other.shape), "reshape_as": lambda self, other: self.reshape(other.shape),
        "type_as": lambda self, other: self.to(other.dtype), "mm": Tensor.matmul, "bmm": Tensor.matmul, "clip": Tensor.clamp,
        "reciprocal": lambda self: 1 / self, "add_": add_, "sub_": sub_, "mul_": mul_, "div_": div_, "fill_": fill_, "copy_": copy_,
        "zero_": lambda self: fill_(self, 0), "clamp_": clamp_, "normal_": random_fill(rt.randn, True), "uniform_": random_fill(rt.rand, False),
        "split": split, "chunk": chunk, "is_floating_point": lambda self: self.dtype.is_floating_point,
        "is_complex": lambda self: self.dtype.is_complex,
        "new_tensor": lambda self, data, **options: tensor(data, **{"dtype": self.dtype, **options}),
        "new_zeros": lambda self, *size, **options: rt.zeros(*size, **{"dtype": self.dtype, **options}),
        "new_ones": lambda self, *size, **options: rt.ones(*size, **{"dtype": self.dtype, **options}),
    }
    for key, dtype_name in {**SHORT_NAMES, "byte": "uint8", "char": "int8", "bfloat16": "bfloat16", "bool": "bool"}.items():
        methods[key] = lambda self, memory_format=None, dtype_name=dtype_name: self.to(dtype_name)
    for key, method in methods.items():
        setattr(Tensor, key, method)


FUNCTIONS = """relu sigmoid tanh exp log sqrt abs square neg erf softmax log_softmax flatten squeeze unsqueeze permute transpose t
reshape matmul mm bmm sum mean prod amax amin max min var std sort argsort topk all any isnan isinf isfinite norm add sub mul div maximum
minimum clamp clip eq ne lt le gt ge pow gather masked_fill numel clone split chunk logical_not logical_and logical_or bitwise_and bitwise_or
bitwise_xor bitwise_not is_floating_point reciprocal floor ceil round sin cos detach""".split()


def function(name):
    def call(input, *args, **options):
        if not isinstance(input, Tensor):
            raise TypeError(f"{name}(): argument 'input' (position 1) must be Tensor, not {type(input).__name__}")
        return getattr(input, name)(*args, **options)

    call.__name__ = call.__qualname__ = name
    return call


def equal(input, other):
    return input.shape == other.shape and bool((input == other).all())


def isclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
    if input.dtype != other.dtype:
        raise RuntimeError(f"{input.dtype} did not match {other.dtype}")
    if rtol < 0 or atol < 0:
        raise RuntimeError("rtol and atol must be greater than or equal to zero")
    if not inexact(input):
        input, other = input.long(), other.long()  # The difference may not fit in the dtype.
    difference = (input - other).abs()
    close = (input == other) | ((difference <= atol + (rtol * other).abs()) & difference.isfinite())
    return close | (input.isnan() & other.isnan()) if equal_nan else close


def allclose(input, other, rtol=1e-5, atol=1e-8, equal_nan=False):
    return bool(isclose(input, other, rtol, atol, equal_nan).all())


native_seed = rt.manual_seed
SEED = [67280421310721]


def manual_seed(seed):
    native_seed(int(seed))
    SEED[0] = int(seed) % 2**64


def initial_seed():
    return SEED[0]


class GradMode:
    """Switches the recording of gradients on or off, in a `with` block or around a function."""

    mode, strict = False, False

    def __init__(self, mode=None):
        if mode is not None:
            self.mode = bool(mode)
        self.before = []

    def check(self):
        """Tangents need the graph, so a program cannot turn it off for them."""
        if self.strict and not self.mode and forward.depth and is_grad_enabled():
            raise NotImplementedError(
                "gradients cannot be turned off inside of func.jvp, func.jacfwd, func.hessian, func.linearize or a dual_level, because the tangents need "
                "them here. Turn them off around it, or use detach() for a part without tangents"
            )

    def __enter__(self):
        self.check()
        self.before.append(rt._set_grad_enabled(self.mode))

    def __exit__(self, *error):
        rt._set_grad_enabled(self.before.pop())

    def __call__(self, function):
        @functools.wraps(function)
        def call(*args, **options):
            mode = GradMode(self.mode)
            mode.strict = self.strict
            with mode:
                return function(*args, **options)

        return call


class Forward(threading.local):
    """How many functions of the forward mode are running."""

    depth = 0


forward = Forward()


class set_grad_enabled(GradMode):
    """Also works without `with`."""

    strict = True

    def __init__(self, mode):
        super().__init__(mode)
        self.check()
        self.first = rt._set_grad_enabled(self.mode)

    def __enter__(self):
        self.before.append(self.first)

    def __call__(self, function):
        rt._set_grad_enabled(self.first)
        return super().__call__(function)


class enable_grad(GradMode):
    mode = True


class no_grad(GradMode):
    """`with rustorch.no_grad():` stops recording operations for `backward` in this thread."""

    def __new__(cls, function=None):
        return cls()(function) if callable(function) else super().__new__(cls)

    def __init__(self, function=None):
        super().__init__()


# The one for programs. Rustorch itself uses the first one, also while it computes tangents.
strict_no_grad = type("no_grad", (no_grad,), {"strict": True, "__doc__": no_grad.__doc__, "__module__": no_grad.__module__})


class inference_mode(GradMode):
    """Here the same as `no_grad`."""

    strict = True

    def __new__(cls, mode=True):
        return super().__new__(cls) if isinstance(mode, bool) else cls()(mode)

    def __init__(self, mode=True):
        super().__init__(not mode)


def is_grad_enabled():
    before = rt._set_grad_enabled(True)
    rt._set_grad_enabled(before)
    return before
