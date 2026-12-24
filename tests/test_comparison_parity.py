"""Official PyTorch 2.9.1 comparisons for ==, !=, <, <=, >, >=, &, |, ^, ~ and bool().

Comparisons promote like arithmetic (so int64 compared with float32 is compared in
float32) and return bool. NaN is unequal to everything and unordered; -0.0 equals
+0.0. &, |, ^ and ~ are logical for bool, bitwise for int64, and errors for floats.
"""

import operator

import pytest
import rustorch
import torch

from scripts.differential import Case, run_case

INF, NAN = float("inf"), float("nan")
DTYPES = ["bool", "int64", "float32", "float64"]
POOLS = {
    "bool": [True, False, True, False, True, True],
    "int64": [3, -2, 0, 2**24 + 1, -(2**63), 2**63 - 1],
    "float32": [3.0, NAN, -0.0, 16777216.0, -INF, 2.5],
    "float64": [3.0, 0.0, NAN, 2.0**63, INF, -2.0],
}
COMPARISONS = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
               "gt": operator.gt, "ge": operator.ge}
BITWISE = {"and": operator.and_, "or": operator.or_, "xor": operator.xor}
SHAPES = [((6,), (6,)), ((2, 1), (3,)), ((), (6,))]


def values(dtype, shape, offset):
    count = 1
    for dimension in shape:
        count *= dimension
    pool = POOLS[dtype]
    return [pool[(i + offset) % len(pool)] for i in range(count)]


def pair(dtype, shape, offset):
    data = values(dtype, shape, offset)
    return (data, torch.tensor(data, dtype=getattr(torch, dtype)).reshape(shape),
            rustorch.Tensor(data, list(shape), dtype=dtype))


def expected_error(function):
    try:
        function()
        return None
    except NotImplementedError:  # A RuntimeError subclass, so it is checked first.
        return ({"NotImplementedError"}, {"ValueError"})
    except TypeError:
        return ({"TypeError"}, {"TypeError"})
    except RuntimeError:
        return ({"RuntimeError"}, {"ValueError"})


def check(request, api_id, inputs, reference, candidate):
    errors = expected_error(reference)
    dtype = "float32" if errors else str(reference().dtype).removeprefix("torch.")
    run_case(Case(test_id=request.node.nodeid, api_id=api_id, dtype=dtype), inputs,
             reference, candidate, errors=errors)


TENSOR_CASES = [(name, a, b, sa, sb) for name in COMPARISONS for a in DTYPES for b in DTYPES
                for sa, sb in SHAPES]


@pytest.mark.parametrize("name,left,right,shape_a,shape_b", TENSOR_CASES,
                         ids=[f"{c[0]}.{c[1]}_{c[2]}.{c[3]}{c[4]}" for c in TENSOR_CASES])
def test_compare_tensors(request, name, left, right, shape_a, shape_b):
    a, ta, ra = pair(left, shape_a, 0)
    b, tb, rb = pair(right, shape_b, 2)
    function = COMPARISONS[name]
    check(request, f"{name}.tensor.{left}_{right}", {"a": a, "b": b, "shapes": [shape_a, shape_b]},
          lambda: function(ta, tb), lambda: function(ra, rb))


SCALARS = [True, 0, 2, 2**24 + 1, 2.5, -0.0, NAN, INF]
SCALAR_CASES = [(name, dtype, scalar, reflected) for name in COMPARISONS for dtype in DTYPES
                for scalar in SCALARS for reflected in (False, True)]


@pytest.mark.parametrize("name,dtype,scalar,reflected", SCALAR_CASES,
                         ids=[f"{c[0]}.{c[1]}.{c[2]!r}{'.reflected' if c[3] else ''}"
                              for c in SCALAR_CASES])
def test_compare_scalar(request, name, dtype, scalar, reflected):
    data, reference_tensor, candidate_tensor = pair(dtype, (6,), 0)
    function = COMPARISONS[name]
    if reflected:  # Python turns `2 < t` into `t > 2`.
        reference, candidate = (lambda: function(scalar, reference_tensor),
                                lambda: function(scalar, candidate_tensor))
    else:
        reference, candidate = (lambda: function(reference_tensor, scalar),
                                lambda: function(candidate_tensor, scalar))
    check(request, f"{name}.scalar.{dtype}", {"data": data, "scalar": scalar, "reflected": reflected},
          reference, candidate)


# Each test records exactly one differential case; CI rejects duplicate test ids.
@pytest.mark.parametrize("name", list(COMPARISONS))
@pytest.mark.parametrize("other", [2, 2.5, "float32_tensor"])
def test_compare_methods(request, name, other):
    data, reference_tensor, candidate_tensor = pair("int64", (6,), 0)
    if other == "float32_tensor":
        _, reference_other, candidate_other = pair("float32", (6,), 1)
    else:
        reference_other = candidate_other = other
    check(request, f"{name}.method", {"data": data, "other": repr(other)},
          lambda: getattr(reference_tensor, name)(reference_other),
          lambda: getattr(candidate_tensor, name)(candidate_other))


BITWISE_CASES = [(name, a, b, sa, sb) for name in BITWISE for a in DTYPES for b in DTYPES
                 for sa, sb in SHAPES[:2]]


@pytest.mark.parametrize("name,left,right,shape_a,shape_b", BITWISE_CASES,
                         ids=[f"{c[0]}.{c[1]}_{c[2]}.{c[3]}{c[4]}" for c in BITWISE_CASES])
@pytest.mark.parametrize("form", ["operator", "method"])
def test_bitwise_tensors(request, form, name, left, right, shape_a, shape_b):
    a, ta, ra = pair(left, shape_a, 0)
    b, tb, rb = pair(right, shape_b, 3)
    if form == "operator":
        function = BITWISE[name]
        reference, candidate = lambda: function(ta, tb), lambda: function(ra, rb)
    else:
        reference = lambda: getattr(ta, f"bitwise_{name}")(tb)  # noqa: E731
        candidate = lambda: getattr(ra, f"bitwise_{name}")(rb)  # noqa: E731
    check(request, f"bitwise_{name}.{form}.{left}_{right}", {"a": a, "b": b}, reference, candidate)


@pytest.mark.parametrize("name", list(BITWISE))
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scalar", [True, 1, -6, 2.5])
@pytest.mark.parametrize("reflected", [False, True])
def test_bitwise_scalar(request, name, dtype, scalar, reflected):
    data, reference_tensor, candidate_tensor = pair(dtype, (6,), 0)
    function = BITWISE[name]
    if reflected:
        reference, candidate = (lambda: function(scalar, reference_tensor),
                                lambda: function(scalar, candidate_tensor))
    else:
        reference, candidate = (lambda: function(reference_tensor, scalar),
                                lambda: function(candidate_tensor, scalar))
    check(request, f"bitwise_{name}.scalar.{dtype}", {"data": data, "scalar": scalar}, reference,
          candidate)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("form", ["operator", "method"])
@pytest.mark.parametrize("shape", [(6,), (), (0,)], ids=str)
def test_invert(request, dtype, form, shape):
    data, reference_tensor, candidate_tensor = pair(dtype, shape, 0)
    if form == "operator":
        reference, candidate = lambda: ~reference_tensor, lambda: ~candidate_tensor
    else:
        reference, candidate = reference_tensor.bitwise_not, candidate_tensor.bitwise_not
    check(request, f"bitwise_not.{form}.{dtype}", {"data": data, "shape": shape}, reference, candidate)


@pytest.mark.parametrize("values,shape", [
    ([3.0], [1]), ([0.0], []), ([-0.0], [1]), ([NAN], [1]), ([0.5], [1, 1]),
    ([1.0, 2.0], [2]), ([], [0]),
], ids=str)
@pytest.mark.parametrize("dtype", ["float32", "int64", "bool"])
def test_truth_value(values, shape, dtype):
    if dtype != "float32":
        values = [bool(v) if dtype == "bool" else int(v) for v in values if v == v]
        if not values and shape != [0]:
            return
    reference_tensor = torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(values, shape, dtype=dtype)
    try:
        expected = bool(reference_tensor)
    except RuntimeError as error:
        with pytest.raises(ValueError, match=str(error).split(" ", 3)[3][:20]):
            bool(candidate_tensor)
    else:
        assert bool(candidate_tensor) is expected


def test_equality_with_other_types_and_hashing():
    tensor = rustorch.Tensor([1.0], [1])
    assert (tensor == "a") is False and (tensor != None) is True  # noqa: E711
    with pytest.raises(TypeError):
        tensor < "a"
    assert hash(tensor) == hash(tensor)
    assert len({tensor, rustorch.Tensor([1.0], [1])}) == 2  # identity hashing, like torch
