"""Official PyTorch 2.9.1 comparisons for list and tensor indexing and for `t[...] = value`.

Not compared, because Rustorch differs on purpose:
- A nested list as the whole index, which PyTorch reads as a tuple with a deprecation warning.
- Assigning a tensor to an overlapping part of itself (`x[1:] = x[:-1]`), which PyTorch rejects;
  Rustorch indexing returns copies, so it works.
- Chained assignment (`x[0][1] = 5`), which changes `x` in PyTorch but only a copy in Rustorch.
"""

import operator
import warnings

import numpy as np
import pytest
import rustorch
import torch

from scripts.differential import Case, run_case, snapshot
from test_where_clamp_math_parity import DTYPES, NAN, tensors

ALL, E = slice(None), Ellipsis


class I:
    """An index or value tensor, built for each library."""

    def __init__(self, data, shape=None, dtype="int64"):
        self.data, self.shape, self.dtype = data, [len(data)] if shape is None else shape, dtype

    def __repr__(self):
        return f"I({self.data},{self.shape},{self.dtype})"


def build(value, library):
    if isinstance(value, tuple):
        return tuple(build(item, library) for item in value)
    if not isinstance(value, I):
        return value
    if library is torch:
        return torch.tensor(value.data, dtype=getattr(torch, value.dtype)).reshape(value.shape)
    return rustorch.Tensor(value.data, value.shape, dtype=value.dtype)


def mask(*flags, shape=None):
    return I([bool(flag) for flag in flags], shape, "bool")


def compare(request, name, inputs, reference, candidate, watch=()):
    """Compare one case; a name ending in "!" must raise in both libraries."""
    try:
        reference()
        errors = None
    except (IndexError, ValueError, TypeError) as error:
        errors = ({type(error).__name__}, {type(error).__name__})
    except RuntimeError as error:  # Including its subclass NotImplementedError.
        errors = ({type(error).__name__}, {"ValueError"})
    assert (errors is not None) == name.endswith("!"), errors
    before = repr([snapshot(t) for t in watch])

    def unchanged(record):
        assert repr([snapshot(t) for t in watch]) == before

    dtype = "float32" if errors else str(reference().dtype).removeprefix("torch.")
    run_case(Case(test_id=request.node.nodeid, api_id=name.removesuffix("!"), dtype=dtype), inputs, reference,
             candidate, errors=errors, postcheck=unchanged)


# Cases on a (2, 3, 4) tensor.
KEYS = {
    "list": [1, 0, 1], "negative": [-1, -2], "empty": [], "pair": ([0, 1], [2, 0]),
    "broadcast": ([0, 1], [[0], [2]]), "int_list": (0, [0, 2]), "list_int": ([0, 1], 0),
    "slice_list": (ALL, [0, 2]), "separated": ([0, 1], ALL, [0, 3]), "none_between": ([0, 1], None, [0, 1]),
    "int_slice_list": (0, ALL, [0, 3]), "slice_int_list": (ALL, 0, [0, 3]), "ellipsis_list": (E, [0, 3]),
    "around_ellipsis": ([0, 1], E, [0, 3]), "none_list": (None, [0, 1]), "true_list": (True, [0, 1]),
    "list_step": ([1], slice(None, None, 2)), "empty_second": (ALL, []), "empty_broadcast": ([], [0]),
    "tuple_item": (0, (0, 2)), "nested_item": (ALL, [[0, 1], [2, 0]]), "nested_empty": ([[], []],),
    "bool_list": [True, False], "bool_list_second": (ALL, [True, False, True]), "bool_and_int": [True, 0],
    "tensor": I([1, 0, 1]), "tensor_2d": I([1, 0, 0, 1], [2, 2]), "tensor_0d": I([1], []),
    "tensor_0d_slice": (I([1], []), ALL, I([0, 2])), "tensor_step": (ALL, I([2, 0]), slice(1, None, 2)),
    "mask": mask(0, 1), "mask_2d": mask(1, 0, 1, 0, 0, 1, shape=[2, 3]), "mask_int": (mask(1, 0), 0),
    "mask_list": (mask(1, 1), [0, 2]), "slice_mask": (ALL, mask(1, 0, 1)),
    "slice_mask_2d": (ALL, mask(*[1, 0, 0] * 4, shape=[3, 4])), "mask_2d_list": (mask(*[1] * 6, shape=[2, 3]), [0]),
    "mask_0d": mask(1, shape=[]), "mask_0d_false_int": (mask(0, shape=[]), 1), "two_masks": (mask(1, 0), ALL, mask(0, 1, 0, 1)),
    "true_true": (True, True), "true_slice_true": (ALL, True, ALL, True), "true_false": (True, False),
    "true_slice_list": (True, ALL, [0, 1]), "unchecked_when_empty": ([5], slice(0, 0)),
    "mismatch!": ([0, 1], [0, 1, 2]), "empty_mismatch!": ([], [0, 1]), "out_of_range!": [0, 2],
    "negative_out_of_range!": [-3], "too_many!": ([0], [0], [0], [0]), "float_tensor!": I([1.0], None, "float32"),
    "mask_shape!": (ALL, mask(1, 0)), "mask_too_many!": (0, 0, 0, mask(1)), "int_out_of_range!": (9, [0]),
    "string_item!": (["a"],),
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", KEYS)
def test_get(request, name, dtype):
    data, tt, rt = tensors(dtype, (2, 3, 4))
    tk, rk = build(KEYS[name], torch), build(KEYS[name], rustorch)
    compare(request, f"getitem.advanced.{name}", {"data": data, "key": repr(KEYS[name])},
            lambda: tt[tk].clone(memory_format=torch.contiguous_format), lambda: rt[rk], watch=(tt, rt))


F32, I64 = "float32", "int64"
# (destination dtype, key, value), assigned to a (2, 3, 4) tensor.
ASSIGNMENTS = {
    "int": (I64, 0, 5), "float_to_int": (I64, 0, 2.7), "negative_float_to_int": (I64, 0, -2.7),
    "bool_to_int": (I64, 0, True), "int_to_bool": ("bool", 0, 2), "nan_to_bool": ("bool", [0], NAN),
    "infinity": (F32, 0, float("inf")), "large_float64": ("float64", 0, 1e300), "large_int": (F32, 0, 2**62 + 1),
    "row": (I64, 0, I([1, 2, 3, 4])), "row_float32": (I64, 0, I([1.9, 2.0, -3.5, 4.0], None, F32)),
    "row_int_to_float": (F32, 0, I([1, 2, 3, 4])), "float64_overflow": (F32, (0, 0, 0), I([1e300], [], "float64")),
    "leading_ones": (I64, 0, I([1, 2, 3, 4], [1, 1, 1, 4])), "column": (I64, 0, I([1, 2, 3], [3, 1])),
    "zero_dim": (I64, ALL, I([7.9], [], F32)), "step": (I64, (ALL, slice(None, None, 2)), 0),
    "last": (I64, (E, -1), I([1, 2, 3])), "all": (F32, E, 0.5), "empty_tuple": (F32, (), 0.5),
    "none": (F32, None, 0.5), "none_int": (F32, (None, 0), 0.5), "empty_slice": (I64, slice(0, 0), 5),
    "true": (I64, True, I([1.5, 2.5, 3.5, 4.5], None, F32)), "false": (I64, False, I([1.0] * 7, None, F32)),
    "true_int": (I64, (True, 0), 9), "tensor_0d": (I64, I([1], []), I([1.5] * 4, None, F32)),
    "mask": (I64, mask(1, 0), 5), "mask_values": (I64, mask(1, 0, 0, 0, 0, 1, shape=[2, 3]), I(list(range(8)), [2, 4])),
    "mask_one_float": (I64, mask(1, 0), I([1.5], None, F32)), "mask_one_float_2d": (I64, mask(1, 0), I([1.5], [1, 1], F32)),
    "mask_second": (I64, (ALL, mask(1, 0, 1)), I([1.5], None, F32)), "mask_none": (I64, mask(0, 0), I([], [0, 1, 1])),
    "bool_list": (I64, [True, False], 9), "list": (I64, [1, 0], I(list(range(4)))), "list_float": (I64, [0], 2.7),
    "list_leading_ones": (I64, [0, 1], I([1, 2, 3, 4], [1, 1, 1, 1, 4])), "list_empty": (I64, [], I([1, 2, 3, 4])),
    "repeated": (I64, ([0, 0], [1, 1], [2, 2]), I([8, 9])), "mixed": (I64, (ALL, [0, 2], 0), I([1, 2, 3, 4], [2, 2])),
    "separated": (F32, ([0, 1], ALL, [0, 3]), I([0.5 * i for i in range(6)], [2, 3], F32)),
    "unchecked_when_empty": (I64, ([5], slice(0, 0)), 1),
    "nan_to_int!": (I64, 0, NAN), "infinity_to_int!": (I64, 0, float("inf")), "large_float_to_int!": (I64, 0, 1e300),
    "large_float_to_float32!": (F32, 0, 1e300), "list_large_float!": (F32, [0], 1e300), "wrong_size!": (I64, 0, I([1] * 5)),
    "too_many_dims!": (I64, 0, I([1] * 24, [2, 3, 4])), "size_zero!": (I64, 0, I([])), "empty_slice_size!": (I64, slice(0, 0), I([1] * 5)),
    "true_size!": (I64, True, I([1] * 7)), "list_size!": (I64, [0, 1], I([1] * 5)), "list_empty_size!": (I64, [], I([1] * 7)),
    "mask_size!": (I64, mask(1, 0, shape=None), I([1] * 5)), "list_dtype!": (I64, [0], I([1.0], None, F32)),
    "list_dtype_0d!": (I64, [0], I([1.0], [], F32)), "list_dtype_empty!": (I64, [], I([1.0] * 4, None, F32)),
    "float32_from_float64!": (F32, [0], I([1.0] * 4, None, "float64")), "mask_dtype!": (I64, mask(1, 0), I([1.0] * 4, None, F32)),
    "mask_list_dtype!": (I64, (mask(1, 0), [0]), I([1.5], None, F32)), "true_int_dtype!": (I64, (True, 0), I([1.0], [], F32)),
    "false_overflow!": (I64, False, 1e300), "true_tuple_dtype!": (I64, (True,), I([1.0], [], F32)), "false_tuple_size!": (I64, (False,), I([1] * 7)),
    "mask_nan!": (I64, mask(1, 0), I([NAN], [], F32)), "mask_overflow!": (F32, mask(1, 0), I([1e300], [], "float64")),
    "int_out_of_range!": (I64, 5, 1), "list_out_of_range!": (I64, [0, 5], 1), "assign_list!": (I64, 0, [1, 2, 3, 4]),
    "assign_none!": (I64, 0, None), "assign_string!": (I64, [0], "a"),
}


@pytest.mark.parametrize("name", ASSIGNMENTS)
def test_set(request, name):
    dtype, key, value = ASSIGNMENTS[name]
    data, tt, rt = tensors(dtype, (2, 3, 4))
    tk, tv, rk, rv = (build(item, library) for library in (torch, rustorch) for item in (key, value))

    def assign(source, index, new):
        source[index] = new
        return source

    def candidate():
        try:
            return assign(rt, rk, rv)
        except Exception:
            assert repr(rt.data) == repr(data), "a failed assignment must change nothing"
            raise

    compare(request, f"setitem.{name}", {"data": data, "key": repr(key), "value": repr(value)},
            lambda: assign(tt.clone(), tk, tv), candidate)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value_dtype", DTYPES)
def test_set_converts(request, dtype, value_dtype):
    data, tt, rt = tensors(dtype, (2, 3))
    values = [True, False, True] if value_dtype == "bool" else [2, 0, -3]
    value = I(values, None, value_dtype)

    def assign(source, new):
        source[1] = new
        return source

    compare(request, f"setitem.convert.{dtype}_{value_dtype}", {"data": data, "value": values},
            lambda: assign(tt.clone(), build(value, torch)), lambda: assign(rt, build(value, rustorch)))


IN_PLACE = {"+=": operator.iadd, "-=": operator.isub, "*=": operator.imul, "/=": operator.itruediv,
            "&=": operator.iand, "|=": operator.ior, "^=": operator.ixor}
OPERANDS = {"int": 2, "float": 1.5, "true": True, "bool": mask(1, 0, 1),
            **{dtype: I([1, 0, 1], None, dtype) for dtype in DTYPES[1:]}}


def raises(function):
    try:
        function()
        return False
    except (RuntimeError, TypeError):
        return True


@pytest.mark.parametrize("indexed", [False, True], ids=["whole", "row"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("operand", OPERANDS)
@pytest.mark.parametrize("symbol", IN_PLACE)
def test_in_place(request, symbol, operand, dtype, indexed):
    data = [True, False, True] * 2 if dtype == "bool" else [3, 0, -2, 5, 1, 4]
    other = OPERANDS[operand]
    source = I(data, [2, 3], dtype)

    def apply(library):
        tensor = alias = build(source, library)
        value = build(other, library)
        if indexed:
            tensor[1] = IN_PLACE[symbol](tensor[1], value)
        else:
            tensor = IN_PLACE[symbol](tensor, value)
        assert tensor is alias, "in-place operators must change the tensor itself"
        return alias

    name = f"in_place.{symbol}.{dtype}_{operand}" + ("!" if raises(lambda: apply(torch)) else "")
    compare(request, name, {"data": data, "operand": repr(other), "row": indexed},
            lambda: apply(torch), lambda: apply(rustorch))


def test_in_place_shapes_aliases_and_errors():
    x = rustorch.Tensor([1, 2], [2], dtype="int64")
    alias = x
    x += x
    assert alias is x and x.data == [2, 4]
    for bad, error in ((rustorch.Tensor([1] * 4, [2, 2], dtype="int64"), ValueError), (0.5, ValueError), ("a", TypeError)):
        with pytest.raises(error):
            x += bad
    with pytest.raises(ValueError, match="result type Float can't be cast to the desired output type Long"):
        x[1:] += 1.5
    assert x.data == [2, 4]


def test_numpy_scalars_match_torch():
    values = [0, 1, 2, 3]
    yes, no = np.bool_(True), np.bool_(False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key in (yes, (no, 0), [yes, no], [True, no], [yes, 0], ([[yes, yes], [yes, no]],), [np.int32(1)]):
            expected = torch.tensor(values).reshape(2, 2)[key]
            actual = rustorch.Tensor(values, [2, 2], dtype="int64")[key]
            assert (actual.shape, actual.data) == (list(expected.shape), expected.flatten().tolist()), key
    for value in (np.int64(7), np.int32(7), np.uint8(7), np.float64(1.5)):
        for key in (0, [0]):
            reference, candidate = torch.tensor(values), rustorch.Tensor(values, [4], dtype="int64")
            reference[key] = value
            candidate[key] = value
            assert candidate.data == reference.tolist()
    for value in (yes, np.float32(1.5), np.array(7), np.array([7])):
        with pytest.raises(TypeError, match="can't assign"):
            rustorch.Tensor(values, [4], dtype="int64")[0] = value


def test_zero_dim_and_augmented_assignment():
    scalar = rustorch.Tensor([3.0], [])
    scalar[...] = 1
    assert scalar.data == [1.0]
    scalar[scalar > 0] = 2
    assert scalar.data == [2.0]
    with pytest.raises(IndexError):
        scalar[0] = 1
    x = rustorch.Tensor([0, 1, 2, 3], [4], dtype="int64")
    x[1:] += 10
    x[[0, 0]] += 5
    assert x.data == [5, 11, 12, 13]


def test_differences_from_torch():
    x = rustorch.Tensor([2, 0, 1], [3], dtype="int64")
    x[:] = x
    assert x.data == [2, 0, 1]
    x[x] = x  # The index and the value are read before anything is written.
    assert x.data == [0, 1, 2]
    x[1:] = x[:-1]
    assert x.data == [0, 0, 1]
    grid = rustorch.Tensor.zeros([2, 2])
    grid[0][1] = 5  # Changes a copy.
    assert grid.data == [0.0] * 4
    for ambiguous in ([[0, 1], [1, 0]], [(0, 1)]):
        with pytest.raises(TypeError, match="nested list"):
            grid[ambiguous]
    nested = []
    nested.append(nested)
    for bad in ([[0], [0, 1]], [[0], 1], [0, [1]], nested):
        with pytest.raises(ValueError):
            grid[0, bad]
    with pytest.raises(TypeError):
        grid[[0.5]]
