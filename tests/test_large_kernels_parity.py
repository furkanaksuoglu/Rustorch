"""Official PyTorch 2.9.1 comparisons at sizes that reach the loops for tiles, blocks and rows.

They compare directly, because the size of the recorded evidence in CI is limited.
"""

import platform

import pytest
import rustorch
import torch
from test_activations_parity import values
from test_autograd_parity import make
from test_norm_parity import FLOATS, limits

NAN, INF = float("nan"), float("inf")
SHAPES = [(9, 17), (40, 3), (3, 40), (8, 8), (4, 19, 21), (2, 3, 9, 10), (30, 3, 2), (300, 3), (30, 12)]
OPERATIONS = {
    "softmax": lambda x: x.softmax(-2),
    "log_softmax": lambda x: x.log_softmax(0),
    "prod": lambda x: (x * 0.3 + 1.0).prod(-1),
    "sum": lambda x: x.sum(0),
    "amax": lambda x: x.amax(-2),
    "amin": lambda x: x.amin(-1),
    "transposed": lambda x: x.transpose(-1, -2).reshape(-1) * 1.0,  # PyTorch copies only for reshape.
    "stepped": lambda x: x.transpose(-1, -2)[..., 1:, ::2].reshape(-1) * 1.0,
    "clamp": lambda x: x.clamp(-0.5, 0.5),
    "clamp_row": lambda x: x.clamp(x[..., :1], x[..., :1] + 0.5),
    "softmax_1": lambda x: x.softmax(1),
    "tril": lambda x: x.tril(1),
    "triu": lambda x: x.triu(-2),
    "mean": lambda x: x.mean(0),
    "log": lambda x: (x * x + 0.1).log(),
}


def compare(run, atol=1e-6, rtol=1e-6):
    expected, result = run(torch), run(rustorch)
    assert tuple(result.shape) == tuple(expected.shape)
    result = torch.tensor(result.reshape(-1).tolist(), dtype=expected.dtype)
    torch.testing.assert_close(result, expected.reshape(-1), atol=atol, rtol=rtol, equal_nan=True)


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("name", OPERATIONS)
@pytest.mark.parametrize("dtype", FLOATS)
def test_value_and_gradient(name, shape, dtype):
    def run(lib):
        x = make(lib, values(torch.Size(shape).numel()), shape, dtype)
        out = OPERATIONS[name](x)
        (out * out).sum().backward()
        return lib.cat([out.detach().reshape(-1), x.grad.reshape(-1)])

    compare(run, **limits(dtype))


@pytest.mark.parametrize("name", ["softmax", "amax", "amin", "clamp", "clamp_row", "transposed"])
def test_special_numbers(name):
    data = [[1.0, -0.5, INF, 2.0, NAN, -INF, 0.25][(number * number) % 7] if number % 5 == 0 else number % 11 - 5.5 for number in range(20 * 18)]
    compare(lambda lib: OPERATIONS[name](make(lib, data, (20, 18), "float32", False)))


def test_logarithms_of_special_numbers():
    data = [0.0, -0.0, 1.0, -1.0, INF, -INF, NAN, 1e-45, 1e-38, 3.4e38, 0.999, 1.001]
    compare(lambda lib: make(lib, data, (12,), "float32", False).log())


@pytest.mark.parametrize("columns", [3, 7, 8, 12, 15, 16])
@pytest.mark.parametrize("name", ["amax", "amin"])
def test_extremes_of_short_rows(name, columns):
    data = [NAN if number % 37 == 5 else [INF, -INF][number % 2] if number % 29 == 3 else number * 7 % 31 - 15.5 for number in range(20 * columns)]
    compare(lambda lib: getattr(make(lib, data, (20, columns), "float32", False), name)(1))


@pytest.mark.parametrize("dtype", FLOATS)
def test_products_overflow_where_pytorch_does(dtype):
    """The order of the products decides this. Rustorch uses PyTorch's order on ARM everywhere."""
    big = 1e20 if dtype == "float32" else 1e200
    column = [big] * 32 + [1 / big] * 32
    products = [
        lambda lib: make(lib, column, (64,), dtype, False).prod().reshape(-1),
        lambda lib: make(lib, [x for x in column for _ in range(2)], (64, 2), dtype, False).prod(0),
        lambda lib: make(lib, [x for x in column for _ in range(8)], (64, 8), dtype, False).prod(0),
        lambda lib: make(lib, [big] * 32 + [1.0] * 31 + [0.0], (64,), dtype, False).prod().reshape(-1),
    ]
    # PyTorch multiplies in another order on other CPUs.
    libraries = [rustorch, torch] if platform.machine() == "arm64" else [rustorch]
    for lib in libraries:
        *overflows, last = [product(lib).tolist() for product in products]
        assert all(x == INF for result in overflows for x in result)
        assert last[0] != last[0]  # inf * 0 is NaN.
