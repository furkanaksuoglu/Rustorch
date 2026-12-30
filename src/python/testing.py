"""`rustorch.testing`: comparisons for tests, and random tensors."""

import collections.abc
import math
import warnings

import rustorch._native as rt
from rustorch._tensors import DTYPES, Tensor, inexact, submodule

# The relative and the absolute tolerance of each type; other types must be equal.
TOLERANCES = {"float16": (1e-3, 1e-5), "bfloat16": (1.6e-2, 1e-5), "float32": (1.3e-6, 1e-5), "float64": (1e-7, 1e-7)}
TOLERANCES |= {"complex32": TOLERANCES["float16"], "complex64": TOLERANCES["float32"], "complex128": TOLERANCES["float64"]}
INDICES = {"csr": ("crow_indices", "col_indices"), "csc": ("ccol_indices", "row_indices"), "bsr": ("crow_indices", "col_indices"), "bsc": ("ccol_indices", "row_indices")}


def plain(value):
    """A number of NumPy as one of Python."""
    return value.item() if type(value).__module__ == "numpy" and not getattr(value, "shape", None) and hasattr(value, "item") and type(value).__name__ != "ndarray" else value


def limits(count):
    return "" if count is None else f" (up to {count} allowed)"


class Comparison:
    def __init__(self, allow_subclasses, rtol, atol, equal_nan, check_device, check_dtype, check_layout, check_stride, msg):
        self.allow_subclasses, self.rtol, self.atol, self.equal_nan = allow_subclasses, rtol, atol, equal_nan
        self.check_dtype, self.check_layout, self.check_stride, self.msg = check_dtype, check_layout, check_stride, msg

    def fail(self, message, place, error=AssertionError, own=True):
        """`msg` replaces the text, except for lists and mappings that cannot be compared item by item."""
        if place:
            message += f"\n\nThe failure occurred for item {''.join(f'[{item!r}]' for item in place)}"
        if not own:
            raise error(message)
        raise error(self.msg(message) if callable(self.msg) else self.msg or message)

    def tolerances(self, *dtypes):
        if self.rtol is not None:
            return self.rtol, self.atol
        return tuple(max(TOLERANCES.get(str(dtype).removeprefix("torch."), (0.0, 0.0))[part] for dtype in dtypes) for part in (0, 1))

    def run(self, actual, expected, place=()):
        """Walks through both values at the same time, and stops at the first difference."""
        pair = actual, expected
        if all(isinstance(value, collections.abc.Sequence) and not isinstance(value, str) for value in pair):
            if len(actual) != len(expected):
                self.fail(f"The length of the sequences mismatch: {len(actual)} != {len(expected)}", place, own=False)
            for index, values in enumerate(zip(actual, expected)):
                self.run(*values, (*place, index))
        elif all(isinstance(value, collections.abc.Mapping) for value in pair):
            missing, more = [key for key in expected if key not in actual], [key for key in actual if key not in expected]
            if missing or more:
                lines = [f"{what} keys in the actual mapping: {sorted(keys, key=str)}" for what, keys in (("Missing", missing), ("Additional", more)) if keys]
                self.fail("The keys of the mappings do not match:\n" + "\n".join(lines), place, own=False)
            for key in expected:
                self.run(actual[key], expected[key], (*place, key))
        elif actual is None or expected is None:
            if actual is not expected:
                self.fail(f"None mismatch: {actual} is not {expected}", place)
        elif all(isinstance(plain(value), bool) for value in pair):
            if plain(actual) is not plain(expected):
                self.fail(f"Booleans mismatch: {plain(actual)} is not {plain(expected)}", place)
        elif all(isinstance(plain(value), (int, float, complex)) for value in pair):
            self.numbers(plain(actual), plain(expected), place)
        else:
            self.tensors(actual, expected, place)

    def numbers(self, actual, expected, place):
        if self.check_dtype and type(actual) is not type(expected):
            self.fail(f"The (d)types do not match: {type(actual)} != {type(expected)}.", place)
        kinds = {int: "int64", float: "float64", complex: "complex128", bool: "bool"}
        rtol, atol = self.tolerances(*(kinds[type(value)] for value in (actual, expected)))
        # Both can be nan, and equal infinities have no difference.
        same = actual == expected or self.equal_nan and actual != actual and expected != expected
        if not same and not (abs(actual - expected) <= atol + rtol * abs(expected) and math.isfinite(abs(actual - expected))):
            self.fail(self.scalars(actual, expected, rtol, atol, "Scalars"), place)

    def scalars(self, actual, expected, rtol, atol, what):
        equal = rtol == atol == 0
        difference = abs(actual - expected)
        relative = math.inf if expected == 0 else difference / abs(expected)
        lines = [f"Absolute difference: {difference}{limits(None if equal else atol)}", f"Relative difference: {relative}{limits(None if equal else rtol)}"]
        return f"{what} are not {'equal' if equal else 'close'}!\n\nExpected {expected} but got {actual}.\n" + "\n".join(lines)

    def tensors(self, actual, expected, place):
        related = isinstance(actual, type(expected)) or isinstance(expected, type(actual))
        pair = [actual, expected]
        try:
            pair = [value if isinstance(value, Tensor) else rt.as_tensor(value) for value in pair]
        except Exception:
            related = False
        if not related or not self.allow_subclasses and type(actual) is not type(expected):
            self.fail(f"No comparison pair was able to handle inputs of type {type(actual)} and {type(expected)}.", place, TypeError)
        actual, expected = (value.detach() for value in pair)

        def differ(name, first, second):
            self.fail(f"The values for attribute '{name}' do not match: {first} != {second}.", place)

        if actual.shape != expected.shape:
            differ("shape", actual.shape, expected.shape)
        if actual.layout != expected.layout:
            if self.check_layout:
                differ("layout", actual.layout, expected.layout)
        elif actual.layout == rt.strided and self.check_stride and actual.stride() != expected.stride():
            differ("stride()", actual.stride(), expected.stride())
        if self.check_dtype and actual.dtype != expected.dtype:
            differ("dtype", repr(actual.dtype), repr(expected.dtype))
        tolerances = self.tolerances(actual.dtype, expected.dtype)
        if actual.dtype != expected.dtype:
            # There is no common type for uint64 and int64.
            kinds = [DTYPES["int64"] if value.dtype in ("uint16", "uint32", "uint64") else value.dtype for value in (actual, expected)]
            common = rt.promote_types(*kinds)
            actual, expected = actual.to(common), expected.to(common)
        if actual.layout != expected.layout:
            actual, expected = (value if value.layout == rt.strided else value.to_dense() for value in (actual, expected))
        if actual.layout == rt.strided:
            return self.values(actual, expected, *tolerances, "Tensor-likes", place)
        self.sparse(actual, expected, tolerances, place)

    def sparse(self, actual, expected, tolerances, place):
        name = str(actual.layout).rpartition("_")[2]
        if name == "coo" and actual.sparse_dim() != expected.sparse_dim():
            self.fail(f"The number of sparse dimensions in sparse COO tensors does not match: {actual.sparse_dim()} != {expected.sparse_dim()}", place)
        if actual._nnz() != expected._nnz():
            self.fail(f"The number of specified values in sparse {name.upper()} tensors does not match: {actual._nnz()} != {expected._nnz()}", place)
        for part in INDICES.get(name, ("_indices",)):
            first, second = (getattr(value, part)().to("int64") for value in (actual, expected))
            self.values(first, second, 0, 0, f"Sparse {name.upper()} {part.strip('_')}", place)
        first, second = (value._values() if name == "coo" else value.values() for value in (actual, expected))
        self.values(first, second, *tolerances, f"Sparse {name.upper()} values", place)

    def values(self, actual, expected, rtol, atol, what, place):
        matches = rt.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=self.equal_nan)
        if matches.all():
            return
        if not actual.ndim:
            self.fail(self.scalars(actual.item(), expected.item(), rtol, atol, "Scalars" if what == "Tensor-likes" else what), place)
        equal, wrong = rtol == atol == 0, int((~matches).sum())
        if not inexact(actual) and not actual.is_complex():
            actual, expected = actual.to("int64"), expected.to("int64")
        difference = (actual - expected).abs().masked_fill(matches, 0)
        relative = (difference / expected.abs()).masked_fill(matches, 0)
        lines = [f"Mismatched elements: {wrong} / {actual.numel()} ({wrong / actual.numel():.1%})"]
        for name, values, allowed in (("absolute", difference, atol), ("relative", relative, rtol)):
            position = int(values.argmax())
            index = tuple(int(part) for part in rt.unravel_index(rt.tensor(position), tuple(values.shape)))
            lines.append(f"Greatest {name} difference: {values.flatten()[position].item()} at index {str(index)}{limits(None if equal else allowed)}")
        self.fail(f"{what} are not {'equal' if equal else 'close'}!\n\n" + "\n".join(lines), place)


def assert_close(
    actual, expected, *, allow_subclasses=True, rtol=None, atol=None, equal_nan=False, check_device=True, check_dtype=True, check_layout=True,
    check_stride=False, msg=None,
):
    """An error that describes the first difference, if there is one. Lists and dictionaries are compared item by item."""
    if (rtol is None) != (atol is None):
        name = "rtol" if rtol is None else "atol"
        raise ValueError(f"Both 'rtol' and 'atol' must be either specified or omitted, but got no {name}.")
    Comparison(allow_subclasses, rtol, atol, equal_nan, check_device, check_dtype, check_layout, check_stride, msg).run(actual, expected)


def assert_allclose(actual, expected, rtol=None, atol=None, equal_nan=True, msg=""):
    warnings.warn("`torch.testing.assert_allclose()` is deprecated since 1.12. Please use `torch.testing.assert_close()` instead.", FutureWarning, stacklevel=2)
    pair = [value if isinstance(value, Tensor) else rt.tensor(value) for value in (actual, expected)]
    if rtol is None and atol is None:
        rtol, atol = (max(parts) for parts in zip(*(TOLERANCES.get(str(value.dtype).removeprefix("torch."), (0.0, 0.0)) for value in pair)))
    assert_close(*pair, rtol=rtol, atol=atol, equal_nan=equal_nan, check_dtype=False, msg=msg or None)


def make_tensor(*shape, dtype, device=None, low=None, high=None, requires_grad=False, noncontiguous=False, exclude_zero=False, memory_format=None):
    """Random numbers from `low` to `high`, the same as in PyTorch for the same seed."""
    if device is not None:
        rt.device(device)
    dtype = DTYPES[str(dtype).removeprefix("torch.")]
    whole = not (dtype.is_floating_point or dtype.is_complex)
    shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], collections.abc.Sequence) else shape
    if noncontiguous and memory_format is not None:
        raise ValueError(f"The parameters `noncontiguous` and `memory_format` are mutually exclusive, but got {noncontiguous=} and {memory_format=}")
    if requires_grad and whole:
        raise ValueError(f"`requires_grad=True` is not supported for boolean and integral dtypes, but got {dtype=}")
    if dtype == "bool":
        least, most, defaults = 0, 2, (0, 2)
    elif whole:
        least, most, defaults = rt.iinfo(dtype).min, rt.iinfo(dtype).max + (dtype not in ("int64", "uint64")), (-9, 10)
    else:
        least, most, defaults = rt.finfo(dtype).min, rt.finfo(dtype).max, (-9, 9)
    low, high = (value if value is not None else default for value, default in zip((low, high), defaults))
    if low != low or high != high:
        raise ValueError(f"`low` and `high` cannot be NaN, but got {low=} and {high=}")
    if low == high and not whole:
        warnings.warn("`low` and `high` are equal, so all numbers are the same. Use `rustorch.full(...)` instead.", FutureWarning, stacklevel=2)
    elif low >= high:
        raise ValueError(f"`low` must be less than `high`, but got {low} >= {high}")
    elif high < least or low >= most:
        raise ValueError(f"The value interval specified by `low` and `high` is [{low}, {high}), but {dtype!r} only supports [{least}, {most})")
    low, high = (min(max(value, least), most) for value in (low, high))
    apart = noncontiguous and math.prod(shape) > 1
    # Only every second number is used then.
    size = (*shape[:-1], 2 * shape[-1]) if apart else shape
    if whole:
        result = rt.randint(math.ceil(low), math.ceil(high), size, dtype=dtype)
    else:
        result = rt.zeros(size, dtype=dtype)
        parts = rt.view_as_real(result) if dtype.is_complex else result
        # The width of a range can be too large for the type itself.
        if high - low >= rt.finfo(dtype).max:
            parts.uniform_(low / 2, high / 2).mul_(2)
        else:
            parts.uniform_(low, high)
    if apart:
        result = result[..., 1::2]
    if exclude_zero:
        result[result == 0] = 1 if whole else complex(rt.finfo(dtype).tiny, rt.finfo(dtype).tiny) if dtype.is_complex else rt.finfo(dtype).tiny
    return result.requires_grad_(requires_grad) if not whole else result


def install():
    submodule("testing", assert_close=assert_close, assert_allclose=assert_allclose, make_tensor=make_tensor)
