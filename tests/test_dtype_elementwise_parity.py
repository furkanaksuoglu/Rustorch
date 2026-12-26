"""Official PyTorch 2.9.1 comparisons for elementwise ops across bool/int64/float32/float64.

Every binary op runs on all 16 dtype pairs, including zero-dimensional operands,
whose dtype participates in promotion only when its category (bool < integer <
floating point) is higher. The expected result dtype is taken from PyTorch's own
result, not from Rustorch's promotion rule. Int64 overflow wraps in both.

Mixed-sign zero ties in maximum/minimum are excluded, as in the float32 suites:
PyTorch's result sign there depends on tensor length and CPU architecture.
"""

import pytest
import rustorch
import torch

from scripts.differential import Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
DTYPES = ["bool", "int64", "float32", "float64"]
BINARY = ["add", "sub", "mul", "div", "maximum", "minimum"]

POOLS = {
    "bool": [True, False, False, True, True, False],
    "int64": [3, -2, 0, 7, 2**62 + 5, -(2**63), 2**63 - 1, -9],
    "float32": [1.5, -0.0, 0.0, -2.25, INF, NAN, 1.401298464324817e-45, 3.4028234663852886e38],
    "float64": [0.1, -0.0, 2.5, -1e300, INF, NAN, 5e-324, 1e10],
}
SHAPES = [((6,), (6,)), ((2, 3), (3,)), ((), (6,)), ((6,), ()), ((), ())]


def values(dtype, shape, offset, op=None):
    pool = POOLS[dtype]
    if op in ("maximum", "minimum"):
        pool = [-1.0 if v == 0 and str(v) == "-0.0" else v for v in pool]
    count = 1
    for dimension in shape:
        count *= dimension
    return [pool[(i + offset) % len(pool)] for i in range(count)]


def pair(dtype, shape, data):
    return (torch.tensor(data, dtype=getattr(torch, dtype)).reshape(shape),
            rustorch.Tensor(data, list(shape), dtype=dtype))


def unchanged_check(*tensors):
    before = [snapshot(t) for t in tensors]

    def check(record):
        after = [snapshot(t) for t in tensors]
        record["operands_after"] = after
        assert repr(after) == repr(before)
    return check


def result_dtype(function):
    try:
        return str(function().dtype).removeprefix("torch.")
    except (RuntimeError, NotImplementedError):
        return "float32"  # Error cases carry no tensor dtype.


CASES = [(op, a, b, sa, sb) for op in BINARY for a in DTYPES for b in DTYPES for sa, sb in SHAPES]


@pytest.mark.parametrize("op,left,right,shape_a,shape_b", CASES,
                         ids=[f"{c[0]}.{c[1]}.{c[2]}.{c[3]}.{c[4]}" for c in CASES])
def test_binary(request, op, left, right, shape_a, shape_b):
    a, b = values(left, shape_a, 0, op), values(right, shape_b, 3, op)
    ta, ra = pair(left, shape_a, a)
    tb, rb = pair(right, shape_b, b)
    reference = lambda: getattr(ta, op)(tb)  # noqa: E731
    candidate = lambda: getattr(ra, op)(rb)  # noqa: E731
    bool_sub = op == "sub" and "bool" in (left, right)
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dtype.{left}_{right}",
                  dtype=result_dtype(reference)),
             {"a": a, "b": b, "shape_a": shape_a, "shape_b": shape_b, "dtypes": [left, right]},
             reference, candidate, postcheck=None if bool_sub else unchanged_check(ta, tb, ra, rb),
             errors=({"RuntimeError"}, {"ValueError"}) if bool_sub else None)


@pytest.mark.parametrize("op", ["neg", "abs", "square"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_unary(request, op, dtype):
    data = values(dtype, (len(POOLS[dtype]),), 0)
    reference_tensor, candidate_tensor = pair(dtype, (len(data),), data)
    reference = lambda: getattr(reference_tensor, op)()  # noqa: E731
    candidate = lambda: getattr(candidate_tensor, op)()  # noqa: E731
    errors = None
    if dtype == "bool" and op == "neg":
        errors = ({"RuntimeError"}, {"ValueError"})
    elif dtype == "bool" and op == "abs":
        errors = ({"NotImplementedError"}, {"ValueError"})
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dtype.{dtype}",
                  dtype=result_dtype(reference)),
             {"data": data, "dtype": dtype}, reference, candidate, errors=errors,
             postcheck=None if errors else unchanged_check(reference_tensor, candidate_tensor))


def test_operators_follow_the_same_promotion():
    ints = rustorch.Tensor([1, 2], [2], dtype="int64")
    half = rustorch.Tensor([0.5], [1], dtype="float64")
    assert (ints + half).dtype == "float64"
    assert (ints * ints).dtype == "int64"
    assert (ints / ints).dtype == "float32"
    assert (-ints)._values == [-1, -2]
    with pytest.raises(ValueError, match="with two bool tensors"):
        rustorch.Tensor([True], [1], dtype="bool") - rustorch.Tensor([True], [1], dtype="bool")
