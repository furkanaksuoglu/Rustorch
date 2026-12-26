"""Official PyTorch 2.9.1 comparisons for relu, sigmoid, tanh, erf, softmax and log_softmax.

relu is compared exactly, except for -0.0: in float32, PyTorch 2.9.1 keeps or drops its sign depending on the
tensor's length and the element's position, while Rustorch always keeps it. The others use exp, log, tanh or erf, which PyTorch computes with its own
vectorized library, so they are compared with a tolerance; NaN and infinities must match.
"""

import random

import pytest
import rustorch
import torch
from test_autograd_parity import make
from test_where_clamp_math_parity import DTYPES, SPECIAL, check

from scripts.differential import SEED

INF, NAN = float("inf"), float("nan")
ELEMENTWISE = ["relu", "sigmoid", "tanh", "erf"]
FLOATS = ["float32", "float64"]
LAYOUTS = {
    "one_dim": ((5,), lambda x: x, 0), "first": ((3, 4), lambda x: x, 0), "last": ((3, 4), lambda x: x, -1),
    "middle": ((2, 3, 4), lambda x: x, 1), "transposed": ((3, 4), lambda x: x.transpose(0, 1), 0),
    "stepped": ((4, 6), lambda x: x[1:, ::2], 1), "size_one": ((3, 1), lambda x: x, 1),
    "zero_dim": ((), lambda x: x, -1), "empty": ((0, 3), lambda x: x, 1), "empty_dim": ((2, 0), lambda x: x, 1),
    "long": ((2, 100), lambda x: x, 1), "out_of_range": ((2, 3), lambda x: x, 2), "zero_dim_range": ((), lambda x: x, 1),
}
SOFTMAX_VALUES = {
    "large": [1000.0, 999.0, -1000.0], "minus_infinity": [1.0, -INF, 2.0], "infinity": [1.0, INF, 2.0],
    "all_minus_infinity": [-INF, -INF], "nan": [1.0, NAN, 2.0], "equal": [3.0, 3.0, 3.0, 3.0],
}


def limits(function, dtype):
    if function == "relu":
        return {"atol": 0.0, "rtol": 0.0}
    if function == "erf" and dtype == "float32":
        return {"atol": 1e-6, "rtol": 1e-6}  # PyTorch's own error is up to 5e-7.
    step = 2.0**-52 if dtype == "float64" else 2.0**-23
    return {"atol": 4 * step, "rtol": 8 * step}


def values(count):
    rng = random.Random(SEED + 41)
    return [rng.uniform(-6, 6) for _ in range(count)]


def compare(request, name, inputs, operation, dtype, limit):
    check(request, name, inputs, lambda: operation(torch), lambda: operation(rustorch), **limit)


@pytest.mark.parametrize("function", ELEMENTWISE)
@pytest.mark.parametrize("dtype", DTYPES)
def test_special_values(request, function, dtype):
    data = SPECIAL[dtype]
    if function == "relu":
        data = [value for value in data if str(value) != "-0.0"]
    compare(request, f"{function}.special.{dtype}", {"data": data},
            lambda lib: getattr(make(lib, data, (len(data),), dtype, False), function)(), dtype, limits(function, dtype))


@pytest.mark.parametrize("dtype", FLOATS)
def test_relu_keeps_negative_zero(dtype):
    assert str(rustorch.Tensor([-0.0] * 9, [9], dtype=dtype).relu()._values) == str([-0.0] * 9)


@pytest.mark.parametrize("function", ELEMENTWISE)
@pytest.mark.parametrize("dtype", FLOATS)
def test_random_values(request, function, dtype):
    # Relative only: small results must be accurate too.
    data = [value * 3 for value in values(1_000)]
    compare(request, f"{function}.random.{dtype}", {"data_seed": SEED + 41},
            lambda lib: getattr(make(lib, data, (len(data),), dtype, False), function)(), dtype,
            limits(function, dtype) if function == "erf" else {**limits(function, dtype), "atol": 0.0})


@pytest.mark.parametrize("function", ELEMENTWISE)
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("weight", [0.75, INF])
def test_elementwise_gradients(request, function, dtype, weight):
    data = [NAN, INF, -INF, 0.0, -0.0, 0.5, -0.5, 2.0, -3.0, 30.0, -30.0]

    def run(lib):
        x = make(lib, data, (11,), dtype)
        getattr(x, function)().backward(make(lib, [weight] * 11, (11,), dtype, False))
        return x.grad

    compare(request, f"backward.{function}", {"data": data, "weight": weight}, run, dtype, limits(function, dtype))


@pytest.mark.parametrize("function", ["softmax", "log_softmax"])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_softmax_layouts(request, function, dtype, layout, result):
    shape, view, dim = LAYOUTS[layout]
    data = values(torch.Size(shape).numel())

    def run(lib):
        x = make(lib, data, shape, dtype)
        out = getattr(view(x), function)(dim)
        if result == "value":
            return out.detach()
        out.backward(make(lib, values(torch.Size(out.shape).numel()), out.shape, dtype, False))
        return x.grad

    limit = limits(function, dtype)
    if result == "gradient":  # Subtracting nearly equal numbers loses digits.
        limit = {"atol": 16 * limit["atol"], "rtol": 16 * limit["rtol"]}
    compare(request, f"{function}.{result}.{layout}", {"data": data, "dim": dim}, run, dtype, limit)


@pytest.mark.parametrize("function", ["softmax", "log_softmax"])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("name", SOFTMAX_VALUES)
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_softmax_special_values(request, function, dtype, name, result):
    data = SOFTMAX_VALUES[name]

    def run(lib):
        x = make(lib, data, (len(data),), dtype)
        out = getattr(x, function)(0)
        if result == "value":
            return out.detach()
        out.backward(make(lib, values(len(data)), (len(data),), dtype, False))
        return x.grad

    compare(request, f"{function}.{result}.{name}", {"data": data}, run, dtype,
            {"atol": 64 * limits(function, dtype)["atol"], "rtol": 64 * limits(function, dtype)["rtol"]})


@pytest.mark.parametrize("function", ["softmax", "log_softmax"])
@pytest.mark.parametrize("dtype", ["bool", "int64"])
def test_softmax_needs_floats(request, function, dtype):
    compare(request, f"{function}.{dtype}", {}, lambda lib: getattr(make(lib, [True, False] if dtype == "bool" else [1, 0], (2,), dtype, False), function)(0),
            dtype, limits(function, dtype))


@pytest.mark.parametrize("function", ["softmax", "log_softmax"])
@pytest.mark.parametrize("dim", [(), (None,), (True,), (0.0,)])
def test_softmax_needs_an_integer_dim(function, dim):
    with pytest.raises(TypeError):
        getattr(rustorch.Tensor.ones([2]), function)(*dim)
