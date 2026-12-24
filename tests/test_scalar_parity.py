"""Official PyTorch 2.9.1 comparisons for tensor-scalar arithmetic with Python numbers.

Python bool, int and float operands are PyTorch "wrapped numbers": they never
widen a tensor of the same or a higher category, and otherwise give int64 or
float32. Every combination of tensor dtype, scalar kind, operator and operand
order is compared, for one-dimensional and zero-dimensional tensors.

Python ints outside the int64 range are not compared: PyTorch wraps them, and
Rustorch raises OverflowError rather than guess.
"""

import operator

import pytest
import rustorch
import torch

from scripts.differential import Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
POOLS = {
    "bool": [True, False, True],
    "int64": [3, -2, 2**62 + 7],
    "float32": [1.5, -0.0, 3.4028234663852886e38],
    "float64": [0.1, -0.0, 1e300],
}
SCALARS = [True, False, 0, 2, -3, 2**62 + 1, 2.5, -0.0, 0.1, 1e300, INF, NAN]
OPERATORS = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "truediv": operator.truediv,
}
CASES = [(dtype, scalar, name, reflected, shape)
         for dtype in POOLS for scalar in SCALARS for name in OPERATORS
         for reflected in (False, True) for shape in ((3,), ())]


def expected_error(function):
    try:
        function()
        return None
    except RuntimeError:
        return ({"RuntimeError"}, {"ValueError"})


@pytest.mark.parametrize("dtype,scalar,name,reflected,shape", CASES,
                         ids=[f"{c[0]}.{c[2]}{'.reflected' if c[3] else ''}.{c[1]!r}.{len(c[4])}d"
                              for c in CASES])
def test_operator(request, dtype, scalar, name, reflected, shape):
    data = POOLS[dtype][:3] if shape else POOLS[dtype][:1]
    reference_tensor = torch.tensor(data, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(data, list(shape), dtype=dtype)
    function = OPERATORS[name]
    if reflected:
        reference = lambda: function(scalar, reference_tensor)  # noqa: E731
        candidate = lambda: function(scalar, candidate_tensor)  # noqa: E731
    else:
        reference = lambda: function(reference_tensor, scalar)  # noqa: E731
        candidate = lambda: function(candidate_tensor, scalar)  # noqa: E731
    errors = expected_error(reference)
    before = [snapshot(reference_tensor), snapshot(candidate_tensor)]

    def unchanged(record):
        # Inputs are already logged; only the comparison is kept to bound CI evidence size.
        after = [snapshot(reference_tensor), snapshot(candidate_tensor)]
        assert repr(after) == repr(before)

    run_case(Case(test_id=request.node.nodeid,
                  api_id=f"{name}.scalar.{'reflected.' if reflected else ''}{dtype}",
                  dtype="float32" if errors else str(reference().dtype).removeprefix("torch.")),
             {"data": data, "shape": shape, "dtype": dtype, "scalar": scalar,
              "reflected": reflected},
             reference, candidate, errors=errors, postcheck=None if errors else unchanged)


@pytest.mark.parametrize("method", ["add", "sub", "mul", "div"])
@pytest.mark.parametrize("dtype", list(POOLS))
@pytest.mark.parametrize("scalar", [True, 2, 2.5])
def test_method(request, method, dtype, scalar):
    data = POOLS[dtype]
    reference_tensor = torch.tensor(data, dtype=getattr(torch, dtype))
    candidate_tensor = rustorch.Tensor(data, [len(data)], dtype=dtype)
    reference = lambda: getattr(reference_tensor, method)(scalar)  # noqa: E731
    errors = expected_error(reference)
    run_case(Case(test_id=request.node.nodeid, api_id=f"{method}.scalar.method.{dtype}",
                  dtype="float32" if errors else str(reference().dtype).removeprefix("torch.")),
             {"data": data, "dtype": dtype, "scalar": scalar},
             reference, lambda: getattr(candidate_tensor, method)(scalar), errors=errors)


def test_unsupported_operands_raise_type_error():
    tensor = rustorch.Tensor([1.0], [1])
    for call in (lambda: tensor + "a", lambda: "a" - tensor, lambda: tensor * None,
                 lambda: tensor.add("a"), lambda: tensor.div([1.0])):
        with pytest.raises(TypeError):
            call()


def test_ints_outside_int64_are_rejected():
    # PyTorch wraps 2**63 to -2**63; Rustorch refuses rather than guess.
    with pytest.raises(OverflowError):
        rustorch.Tensor([1], [1], dtype="int64") + 2**63
