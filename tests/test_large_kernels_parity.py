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


F = {torch: torch.nn.functional, rustorch: rustorch.nn.functional}
# Shapes and functions with their own fast ways: x has 130 rows and 520 columns, enough for several threads.
FAST = {
    "topk": lambda lib, x: x.topk(10, 1)[0],
    "topk_smallest": lambda lib, x: x.topk(3, 0, largest=False)[0],
    "topk_long": lambda lib, x: x.topk(100, 1)[0],
    "sort": lambda lib, x: x.sort(1, descending=True)[0],
    "gather": lambda lib, x: x.gather(1, (lib.arange(130 * 520).reshape(130, 520) * 7) % 520),
    "gather_rows": lambda lib, x: x.gather(0, (lib.arange(50 * 520).reshape(50, 520) * 7) % 130),
    "gather_flipped": lambda lib, x: x.t().gather(1, (lib.arange(500 * 90).reshape(500, 90) * 7) % 130),
    "cumsum_0": lambda lib, x: x.cumsum(0),
    "cumsum_1": lambda lib, x: x.cumsum(-1),
    "cumsum_middle": lambda lib, x: x.reshape(13, 100, 52).cumsum(1),
    "mask": lambda lib, x: x[x > 0.1],
    "cat": lambda lib, x: lib.cat([x, x[:0], x[:7], x * 2], 0),
    "stack": lambda lib, x: lib.stack([x, x * 2]),
    "cube": lambda lib, x: x**3,
    "reciprocal": lambda lib, x: (x + 9).reciprocal(),
    "mean": lambda lib, x: x.mean() + x.mean(1),
    "sum_of_runs": lambda lib, x: x.reshape(5, 26, 4, 130).sum((0, 2, 3)),
    "mean_of_runs": lambda lib, x: x.reshape(5, 13, 1, 2, 520).mean((0, 2, 4), keepdim=True),
    "sum_of_short_runs": lambda lib, x: x.reshape(20, 338, 10).sum((0, 2)),
    "sin": lambda lib, x: (x * 50).sin(),
    "cos": lambda lib, x: (x * 50).cos(),
    "leaky_relu": lambda lib, x: F[lib].leaky_relu(x, 0.2),
    "hardswish": lambda lib, x: F[lib].hardswish(x * 3),
    "average": lambda lib, x: F[lib].adaptive_avg_pool2d(x.reshape(2, 5, 65, 104), 1),
    "group_norm_scaled": lambda lib, x: F[lib].group_norm(x.reshape(5, 26, 20, 26), 2, x[0, :26] + 2, x[1, :26]),
    "group_norm_channels": lambda lib, x: F[lib].group_norm(x.reshape(1300, 52), 4, x[0, :52] + 2, x[1, :52]),
    "layer_norm_scaled": lambda lib, x: F[lib].layer_norm(x, (520,), x[0] + 2, x[1]),
    "scaled_channels": lambda lib, x: x.reshape(10, 13, 520) * x[:13, :1] + x[0, :13].reshape(13, 1),
    "group_norm": lambda lib, x: F[lib].group_norm(x.reshape(10, 4, 1690), 2),
    "matrix_vector": lambda lib, x: x @ x[0],
    "matrix_column": lambda lib, x: x @ x[1:2].t(),
    "matrix_short_column": lambda lib, x: x.reshape(-1, 13) @ x[0, :13].reshape(13, 1),
    "vector_matrix": lambda lib, x: x[:, 0] @ x,
    "row_matrix": lambda lib, x: x[:, :1].t() @ x,
    "flipped_vector": lambda lib, x: x.t() @ x[:, 1],
    "dot": lambda lib, x: x.reshape(-1) @ (x.reshape(-1) * 0.5),
    "two_columns": lambda lib, x: x @ x[:, :2].t().reshape(2, 130)[:, :1].expand(2, 520).t(),
}


@pytest.mark.parametrize("name", FAST)
@pytest.mark.parametrize("dtype", FLOATS)
def test_fast_ways(name, dtype):
    # Distinct numbers, so that sorting has one answer.
    data = [((number * 7919) % 67601 - 33800) / 20000 for number in range(130 * 520)]

    def run(lib, threads=4):
        lib.set_num_threads(threads)
        x = make(lib, data, (130, 520), dtype)
        out = FAST[name](lib, x)
        (out * out).mean().backward()
        return lib.cat([out.detach().reshape(-1), x.grad.reshape(-1)])

    before = [lib.get_num_threads() for lib in (torch, rustorch)]
    try:
        limit = 3e-5 if dtype == "float32" else 1e-11
        compare(run, atol=limit, rtol=limit)
        # The number of threads never changes a result.
        assert run(rustorch, 1).tolist() == run(rustorch, 3).tolist()
    finally:
        for lib, threads in zip((torch, rustorch), before, strict=True):
            lib.set_num_threads(threads)


@pytest.mark.parametrize("lib", [torch, rustorch])
def test_fast_ways_with_unusual_numbers(lib):
    x = lib.tensor([NAN, 1.0, -0.0, INF, 0.0, NAN, -INF, 1.0])
    assert x.topk(3)[1].tolist()[2:] == [3] and str(x.topk(2)[0].tolist()) == "[nan, nan]"
    assert x.topk(2, largest=False)[0].tolist() == [-INF, 0.0]
    assert x.topk(0)[0].shape == (0,) and lib.tensor(3.0).topk(1)[0].tolist() == 3.0
    assert lib.tensor([3, 1, 2]).topk(2)[0].tolist() == [3, 2] and lib.tensor([[1, 2], [3, 4]]).cumsum(0).tolist() == [[1, 2], [4, 6]]
    assert lib.tensor([True, True]).cumsum(0).tolist() == [1, 2] and lib.zeros(0, 3).cumsum(1).shape == (0, 3) and lib.tensor(2.0).cumsum(0).tolist() == 2.0
    assert lib.tensor(5.0).gather(0, lib.tensor([0, 0])).tolist() == [5.0, 5.0] and x.gather(0, lib.zeros(0).long()).shape == (0,)
    empty = lib.zeros(1000, 0)
    assert empty.sort(1)[0].shape == empty.topk(0, 1)[1].shape == empty.gather(1, empty.long()).shape == (1000, 0)
    for position in (8, -1):
        with pytest.raises((RuntimeError, IndexError, ValueError)):
            x.gather(0, lib.tensor([0, position]))
    for k in (9, -1):
        with pytest.raises((RuntimeError, IndexError, ValueError)):
            x.topk(k)
    assert x[lib.zeros(8).bool()].shape == (0,) and lib.tensor([2, 4])[lib.tensor([True, True])].tolist() == [2, 4]
    for name in ("hardswish", "leaky_relu"):
        with pytest.raises((RuntimeError, ValueError)):
            getattr(F[lib], name)(lib.tensor([1, 2]))
    with pytest.raises(TypeError):
        F[lib].leaky_relu(x, lib.tensor(0.5, requires_grad=True))
    x = lib.tensor([NAN] * 64, requires_grad=True)
    F[lib].hardswish(x).sum().backward()
    assert x.grad.isnan().all()
    assert (lib.tensor([2, -3]) ** 3).tolist() == [8, -27] and lib.tensor([2, 4]).reciprocal().tolist() == [0.5, 0.25]


@pytest.mark.parametrize("dtype", FLOATS)
def test_norms_are_the_same_without_gradients(dtype):
    x = make(rustorch, [((number * 7919) % 9001 - 4500) / 1000 for number in range(6 * 8 * 5 * 7)], (6, 8, 5, 7), dtype, False)
    weight, bias = x[0, :, 0, 0] + 2, x[1, :, 0, 0]
    for run in (lambda w: F[rustorch].group_norm(x, 4, w, bias), lambda w: F[rustorch].layer_norm(x.transpose(1, 3), (8,), w, bias)):
        assert run(weight).tolist() == run(weight.clone().requires_grad_()).tolist()
    for lib in (torch, rustorch):
        with pytest.raises(RuntimeError, match="num groups"):
            F[lib].group_norm(lib.ones(2, 4), -1)
    # One element in each channel: the groups still have weights of their own.
    for shape in ((6, 8), (6, 8, 1, 1)):
        # A group with a single number is all zeros, but PyTorch's rounding leaves more than that.
        values = x[:, :, 0, 0].reshape(*shape)
        assert F[rustorch].group_norm(values, 8, weight, bias).flatten().tolist() == bias.tolist() * 6
        for groups in (1, 2):
            results = []
            for lib in (torch, rustorch):
                values = make(lib, x[:, :, 0, 0].flatten().tolist(), shape, dtype, False)
                scales = [make(lib, w.tolist(), (8,), dtype, False) for w in (weight, bias)]
                results.append(F[lib].group_norm(values, groups, *scales).flatten().tolist())
            assert results[1] == pytest.approx(results[0], rel=1e-4, abs=1e-5)


def test_gelu_is_accurate():
    x = torch.linspace(-9, 9, 40_001)
    exact = torch.nn.functional.gelu(x.double())
    result = torch.tensor(F[rustorch].gelu(rustorch.tensor(x.tolist())).tolist(), dtype=torch.float64)
    # Rounding a share near 1 costs this much.
    assert ((result - exact).abs() <= 6e-7).all()
    positive = x > 0
    assert ((result - exact).abs() / exact)[positive].max() < 5e-7
    # PyTorch is not asked: on some Intel and AMD processors its answer for infinity is NaN.
    assert str(F[rustorch].gelu(rustorch.tensor([NAN, INF, 0.0, 100.0])).tolist()) == "[nan, inf, 0.0, 100.0]"


@pytest.mark.parametrize("name", ["maximum", "minimum"])
def test_extremes_of_unusual_pairs(name):
    numbers = [NAN, -NAN, INF, -INF, 0.0, -0.0, 1.0, -1.0]
    # Of two zeros with different signs, PyTorch takes the second one on Intel and AMD.
    mixed = ["(0.0, -0.0)", "(-0.0, 0.0)"]
    pairs = [(a, b) for a in numbers for b in numbers if repr((a, b)) not in mixed]
    left, right = zip(*pairs, strict=True)
    results = [getattr(lib, name)(lib.tensor(left), lib.tensor(right)).tolist() for lib in (torch, rustorch)]
    assert repr(results[0]) == repr(results[1])
    zeros = getattr(rustorch, name)(rustorch.tensor([0.0, -0.0]), rustorch.tensor([-0.0, 0.0]))
    assert repr(zeros.tolist()) == ("[0.0, 0.0]" if name == "maximum" else "[-0.0, -0.0]")
