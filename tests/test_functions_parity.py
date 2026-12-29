"""The less common tensor functions, compared with official PyTorch."""

import copy
import math

import numpy as np
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)


def compare(expected, actual):
    left, right = expected.detach().numpy(), actual.detach().numpy()
    tolerance = 1e-9 if left.dtype == "float64" else 2e-5
    np.testing.assert_allclose(right, left, rtol=tolerance, atol=tolerance)


rng = np.random.default_rng(0)
MATRIX = rng.normal(size=(4, 5))
SQUARE = rng.normal(size=(4, 4))
CUBE = rng.normal(size=(3, 4, 4))
POSITIVE = rng.uniform(0.2, 0.8, size=(4, 5))
WHOLE = rng.integers(-9, 10, size=(4, 5))
WITH_NAN = np.where(rng.random((4, 5)) < 0.25, np.nan, MATRIX)
PLACES = rng.integers(0, 4, size=(4, 5))
MASK = MATRIX > 0


def same(expected, actual):
    if isinstance(expected, (tuple, list)):
        assert len(expected) == len(actual)
        for left, right in zip(expected, actual):
            same(left, right)
    elif isinstance(expected, torch.Tensor):
        assert tuple(expected.shape) == tuple(actual.shape)
        assert str(expected.dtype) == f"torch.{actual.dtype}"
        compare(expected, actual)
    else:
        assert expected == actual


def both(function, *arrays, gradient=True):
    """Runs the function in both libraries, and compares the results and the gradients."""
    results = []
    for lib in LIBRARIES:
        inputs = [lib.tensor(np.array(array)) for array in arrays]
        inputs = [x.requires_grad_() if gradient and x.is_floating_point() else x for x in inputs]
        results.append((inputs, function(lib, *inputs)))
    (inputs, expected), (own_inputs, actual) = results
    same(expected, actual)
    if not gradient:
        return
    totals = []
    for lib, result in zip(LIBRARIES, (expected, actual)):
        parts = result if isinstance(result, (tuple, list)) else [result]
        total = 0
        for part in parts:
            if isinstance(part, lib.Tensor) and part.requires_grad:
                weights = lib.tensor(np.linspace(0.5, 1.5, math.prod(part.shape)).reshape(tuple(part.shape)))
                total = total + (part * weights).sum()
        totals.append(total)
    assert isinstance(totals[0], torch.Tensor) == isinstance(totals[1], rustorch.Tensor)
    if isinstance(totals[0], torch.Tensor):
        for total in totals:
            total.backward()
        for left, right in zip(inputs, own_inputs):
            assert (left.grad is None) == (right.grad is None)
            if left.grad is not None:
                compare(left.grad, right.grad)


ONE = {
    **{name: lambda lib, x, name=name: getattr(lib, name)(x) for name in """asin acos asinh atanh erfc erfinv lgamma digamma sinc i0 logit
    deg2rad rad2deg positive signbit isposinf isneginf isreal real conj angle absolute negative arcsin fix ravel msort adjoint
    nansum nanmean nanmedian corrcoef cov diag_embed atleast_3d is_signed resolve_conj""".split()},
    "acosh": lambda lib, x: lib.acosh(x + 1),
    "polygamma": lambda lib, x: [lib.polygamma(n, x) for n in range(4)] + [x.polygamma(1)],
    "mvlgamma": lambda lib, x: lib.mvlgamma(x + 2, 3),
    "logit_eps": lambda lib, x: x.logit(0.3),
    "ldexp": lambda lib, x: lib.ldexp(x, lib.arange(5)),
    "float_power": lambda lib, x: lib.float_power(x, 1.5),
    "splits": lambda lib, x: [*lib.hsplit(x, [2, 3]), *lib.vsplit(x, 2), *x.hsplit(5), *x.split_with_sizes([1, 3])],
    "dsplit": lambda lib, x: lib.dsplit(x.reshape(2, 1, 10), 5),
    "dstack": lambda lib, x: lib.dstack([x, 2 * x]),
    "cartesian_prod": lambda lib, x: lib.cartesian_prod(x[0], x[1], x[2]),
    "combinations": lambda lib, x: [lib.combinations(x[0]), lib.combinations(x[0], 3, True)],
    "diagflat": lambda lib, x: lib.diagflat(x, -1),
    "diag_embed_dims": lambda lib, x: lib.diag_embed(x, 1, 0, 2),
    "diagonal_dims": lambda lib, x: x.reshape(2, 5, 2).diagonal(1, 2, 1),
    "as_strided": lambda lib, x: [lib.as_strided(x, (2, 3), (5, 1), 2), lib.as_strided(x, (3, 3), (1, 1))],
    "sum_to_size": lambda lib, x: [x.sum_to_size(1, 5), x.sum_to_size(5), x.sum_to_size((4, 1))],
    "matrix_power": lambda lib, x: [lib.matrix_power(x[:, :4], n) for n in (0, 1, 5)],
    "renorm": lambda lib, x: lib.renorm(x, 3, 1, 0.5),
    "norms": lambda lib, x: [x.norm(p, 1) for p in (0, 0.5, 1, 1.5, 3, math.inf, -math.inf)] + [lib.frobenius_norm(x, (0, 1)), lib.norm_except_dim(x, 2, 1)],
    "nan_dims": lambda lib, x: [lib.nansum(x, 1), lib.nanmean(x, 0, True), *lib.nanmedian(x, 1)],
    "cumulative": lambda lib, x: [*lib.cummax(x, 0), *x.cummin(1), lib.logcumsumexp(x, 1)],
    "diff": lambda lib, x: [lib.diff(x), lib.diff(x, 2, 0), lib.diff(x, prepend=x[:, :1], append=x[:, 1:3])],
    "trapezoid": lambda lib, x: [lib.trapezoid(x), lib.trapz(x, dx=0.5), lib.cumulative_trapezoid(x, dim=0), lib.trapezoid(x, lib.arange(5.0))],
    "gradient": lambda lib, x: [*lib.gradient(x), *lib.gradient(x, spacing=2.0, dim=1, edge_order=2), *lib.gradient(x, spacing=(lib.tensor([0.0, 1, 3, 4]),), dim=0)],
    "quantiles": lambda lib, x: [lib.quantile(x, 0.3, 1, interpolation=way) for way in ("linear", "lower", "higher", "midpoint", "nearest")],
    "nanquantile": lambda lib, x: lib.nanquantile(x, lib.tensor([0.1, 0.9], dtype=lib.float64), 0, True),
    "median": lambda lib, x: [lib.median(x), *lib.median(x, 1)],
    "repeat_interleave": lambda lib, x: [x.repeat_interleave(2), x.repeat_interleave(lib.tensor([1, 0, 2, 1]), 0, output_size=4)],
    "unfold": lambda lib, x: x.unfold(1, 3, 2),
    "unravel_index": lambda lib, x: lib.unravel_index(lib.tensor([3, 19]), (4, 5)),
    "nonzero_static": lambda lib, x: [lib.nonzero_static(x > 0, size=3), lib.nonzero_static(x > 0.7, size=20, fill_value=7)],
    "index_fill": lambda lib, x: [lib.index_fill(x, 0, lib.tensor([1, 3]), 2.0), x.index_fill(1, lib.tensor([0]), -1.0)],
    "copies": lambda lib, x: [lib.permute_copy(x, (1, 0)), *lib.unbind_copy(x), lib.squeeze_copy(x[:1])],
    "flips": lambda lib, x: [lib.flip(x, dims=(0, 1)), lib.roll(x, (1, 2), (0, 1)), x.tile(dims=(2, 1))],
}


@pytest.mark.parametrize("name", ONE)
def test_one_tensor(name):
    both(ONE[name], POSITIVE)


@pytest.mark.parametrize("name", ["nansum", "nanmedian", "nan_dims", "nanquantile", "quantiles", "median", "nanmean", "cumulative"])
def test_nan(name):
    # PyTorch gives the gradient of a sum with NaN another way, so only the values.
    both(ONE[name], WITH_NAN, gradient=False)


PAIRS = """atan2 hypot copysign nextafter logaddexp logaddexp2 xlogy fmax fmin arctan2 multiply subtract divide greater less_equal
not_equal remainder fmod inner kron dist rsub""".split()


@pytest.mark.parametrize("name", PAIRS)
def test_pairs(name):
    both(lambda lib, x, y: getattr(lib, name)(x, y), MATRIX, POSITIVE, gradient=name != "nextafter")


def test_whole_numbers():
    both(lambda lib, x, y: [lib.gcd(x, y), lib.lcm(x, y), x << 2, x >> 1, 3 << y, lib.bitwise_left_shift(x, y), +x], WHOLE, np.abs(WHOLE))
    both(lambda lib, x: [lib.isin(x, lib.tensor([1, 2, -3])), lib.isin(x, 4, invert=True), x.heaviside(lib.tensor(7)), lib.sinc(x), lib.sign(x)], WHOLE)
    both(lambda lib, x: [lib.mul(2, x), lib.bitwise_and(3, x), lib.floor_divide(20, x), lib.add(1.5, x), lib.rsub(x, 2, alpha=3)], np.abs(WHOLE) + 1)


def test_igamma():
    for name in ("igamma", "igammac"):
        both(lambda lib, x, name=name: getattr(lib, name)(lib.tensor([[0.5], [1.0], [7.0], [300.0]], dtype=lib.float64), x * 9), POSITIVE)


def test_special_values():
    # Written down here, because PyTorch itself gives other answers on some processors.
    inf, nan = math.inf, math.nan
    values = rustorch.tensor([0.0, inf, -inf, nan], dtype=rustorch.float64)
    expected = {
        "asinh": [0, inf, -inf, nan], "erfc": [1, 0, 2, nan], "lgamma": [inf, inf, inf, nan], "isfinite": [1, 0, 0, 0],
        "isinf": [0, 1, 1, 0], "isposinf": [0, 1, 0, 0], "isneginf": [0, 0, 1, 0], "signbit": [0, 0, 1, 0],
    }
    for name, wanted in expected.items():
        np.testing.assert_array_equal(getattr(rustorch, name)(values).numpy().astype(float), wanted, err_msg=name)
    numbers = [0.0, 1.0, -2.5, inf, -inf]
    for name, function in (("atan2", math.atan2), ("hypot", math.hypot), ("copysign", math.copysign), ("fmax", max), ("fmin", min)):
        x = rustorch.tensor(numbers, dtype=rustorch.float64)
        wanted = [[function(left, right) for right in numbers] for left in numbers]
        np.testing.assert_allclose(getattr(rustorch, name)(x.unsqueeze(1), x).numpy(), wanted, rtol=1e-15, err_msg=name)
    assert rustorch.fmax(values, values.new_ones(4)).tolist() == [1, inf, 1, 1]
    assert rustorch.xlogy(values[:1], values[:1]).item() == 0


def test_usual_values_of_special_functions():
    values = [1.0, -1.5, 2.5, -2.5, 0.3]
    for name in ("asinh", "erfc", "lgamma", "digamma", "sign", "signbit", "isposinf", "isneginf", "isfinite", "isinf", "sinc", "i0"):
        both(lambda lib, x, name=name: getattr(lib, name)(x), values, gradient=False)
    for name in ("atan2", "hypot", "copysign", "fmax", "fmin", "nextafter", "logaddexp"):
        both(lambda lib, x, name=name: getattr(lib, name)(x.unsqueeze(1), x), values, gradient=False)
    both(lambda lib, x: lib.xlogy(x.unsqueeze(1), x.abs()), values, gradient=False)


def test_large_remainder_keeps_its_value():
    x, y = [-1e20, 1e20], [501.0, 1001.2]
    results = rustorch.remainder(rustorch.tensor(x, dtype=rustorch.float64), rustorch.tensor(y, dtype=rustorch.float64))
    assert results.tolist() == [left % right for left, right in zip(x, y)]
    results = rustorch.fmod(rustorch.tensor(x, dtype=rustorch.float64), rustorch.tensor(y, dtype=rustorch.float64))
    assert results.tolist() == [math.fmod(left, right) for left, right in zip(x, y)]


PRODUCTS = {
    "tensordot": lambda lib, x, y: [lib.tensordot(x, y[0], 2), lib.tensordot(x, y, ([0, 2], [0, 1])), lib.tensordot(x[0, 0], y[0, 0], 0)],
    "chain_matmul": lambda lib, x, y: lib.chain_matmul(x[0], y[1, :, :2], x[2, :2]),
    "addbmm": lambda lib, x, y: lib.addbmm(x[0], x, y, beta=0.5, alpha=2),
    "baddbmm": lambda lib, x, y: lib.baddbmm(x, x, y, beta=0),
    "addmv": lambda lib, x, y: lib.addmv(x[0, 0], y[0], x[1, 1], alpha=3),
    "addr": lambda lib, x, y: lib.addr(x[0], y[0, 0], y[0, 1], beta=2),
    "vdot": lambda lib, x, y: lib.vdot(x[0, 0], y[0, 0]),
    "scatters": lambda lib, x, y: [lib.select_scatter(x, y[0], 0, 1), lib.slice_scatter(x, y[:, :2], 1, 0, 4, 2), lib.diagonal_scatter(x[0], y[0, 0])],
    "cdist": lambda lib, x, y: [lib.cdist(x, y, p) for p in (0.0, 1.0, 2.0, 2.5, math.inf)],
}


@pytest.mark.parametrize("name", PRODUCTS)
def test_products(name):
    both(PRODUCTS[name], CUBE, CUBE[::-1] * 0.5)


@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize("reduce", ["sum", "prod", "mean", "amax", "amin"])
def test_scatter_reduce(reduce, include_self):
    options = {"include_self": include_self}
    both(lambda lib, x, y, i: lib.scatter_reduce(x, 0, i, y, reduce, **options), MATRIX, POSITIVE, PLACES)
    # Rounded numbers have zeros and equal extremes.
    both(lambda lib, x, y, i: x.scatter_reduce(0, i, y, reduce, **options), MATRIX.round(), MATRIX.round()[::-1].copy(), PLACES)
    if reduce != "sum":
        both(lambda lib, x, y: x.index_reduce(1, lib.tensor([0, 2, 0, 1, 1]), y, reduce, **options), MATRIX, POSITIVE)


def test_writing_to_places():
    both(lambda lib, x, y, i: [lib.scatter_add(x, 1, i, y), lib.scatter(x, 1, i[:2], 2.0), x.scatter(0, i, y, reduce="add")], MATRIX, POSITIVE, PLACES, gradient=False)
    both(lambda lib, x, y, i: lib.scatter_add(x, 1, i, y), MATRIX, POSITIVE, PLACES)
    both(lambda lib, x, y: lib.index_add(x, 0, lib.tensor([1, 1, 0, 3]), y, alpha=0.5), MATRIX, POSITIVE)
    both(lambda lib, x, y: lib.index_copy(x, 0, lib.tensor([2, 0]), y[:2]), MATRIX, POSITIVE)
    both(lambda lib, x, y: lib.index_put(x, (lib.tensor([0, 0]), lib.tensor([1, 1])), y[0, :2], accumulate=True), MATRIX, POSITIVE)
    both(lambda lib, x, y: lib.masked_scatter(x, x > 0, y), MATRIX, POSITIVE)
    both(lambda lib, x, y: x.put(lib.tensor([3, -1]), y[0, :2]), MATRIX, POSITIVE)


COUNTS = {
    "sgn": lambda lib, x: [lib.sgn(x), *lib.aminmax(x), *lib.aminmax(x, dim=1, keepdim=True), lib.frexp(x).mantissa, lib.frexp(x).exponent.long()],
    "vander": lambda lib, x: [lib.vander(x[0]), lib.vander(x[0], 3, True), lib.vander(x[0], 0)],
    "searchsorted": lambda lib, x: [lib.searchsorted(x.sort().values, x, right=right) for right in (False, True)] + [lib.searchsorted(x[0], x[1], sorter=x[0].argsort())],
    "bucketize": lambda lib, x: [lib.bucketize(x, lib.tensor([-1.0, 0, 1], dtype=lib.float64), right=right) for right in (False, True)],
    "histc": lambda lib, x: [lib.histc(x, 7), x.histc(4, -1, 1)],
    "histogram": lambda lib, x: [*lib.histogram(x, 5), *lib.histogram(x, 4, range=(-1.0, 1.0), density=True), *lib.histogram(x, lib.tensor([-1.0, 0, 2], dtype=lib.float64), weight=x.abs())],
    "histogramdd": lambda lib, x: [lib.histogramdd(x[:, :2], (3, 2)).hist, *lib.histogramdd(x[:, :2], (3, 2)).bin_edges],
    "unique_consecutive": lambda lib, x: lib.unique_consecutive((x > 0).long(), return_inverse=True, return_counts=True),
    "unique_rows": lambda lib, x: lib.unique((x > 0).long(), dim=1, return_inverse=True, return_counts=True),
    "bincount": lambda lib, x: [lib.bincount((x[0] > 0).long(), x[1], 4), lib.bincount(lib.tensor([3, 0, 3]))],
    "mode": lambda lib, x: [*lib.mode(x.round(), 0), *lib.mode(x.round(), 1, True)],
    "covariance": lambda lib, x: [lib.cov(x, correction=0, fweights=lib.tensor([1, 2, 0, 1, 3])), lib.cov(x[0], aweights=x[1].abs())],
    "facts": lambda lib, x: [lib.is_same_size(x, x), str(lib.result_type(x, 1)).split(".")[-1], str(lib.promote_types(lib.int64, lib.float32)).split(".")[-1], lib.can_cast(lib.float64, lib.int64)],
}


@pytest.mark.parametrize("name", COUNTS)
def test_counting(name):
    both(COUNTS[name], MATRIX, gradient=False)


@pytest.mark.parametrize("name", ["hann", "hamming", "blackman", "bartlett", "kaiser"])
def test_windows(name):
    for lib_options in ({}, {"periodic": False}):
        for length in (0, 1, 2, 7, 8):
            compare(*(getattr(lib, f"{name}_window")(length, **lib_options) for lib in LIBRARIES))


def test_new_tensors():
    for make in (
        lambda lib: lib.range(1, 4, 0.5),
        lambda lib: lib.scalar_tensor(3),
        lambda lib: lib.asarray([1, 2]),
        lambda lib: lib.frombuffer(bytearray(np.arange(6, dtype="int64").tobytes()), dtype=lib.int64, count=3, offset=8),
        lambda lib: lib.linspace(4.3, -3, 50, dtype=lib.int64),
        lambda lib: lib.logspace(0, 2.7, 4, dtype=lib.int64),
    ):
        same(*(make(lib) for lib in LIBRARIES))
    assert tuple(rustorch.empty_permuted((2, 3, 5), (0, 2, 1)).shape) == (2, 3, 5)
    assert tuple(rustorch.empty_strided((2, 3), (4, 1)).shape) == (2, 3)


IN_PLACE = {
    **{name: lambda lib, x, y, name=name: getattr(x, name)(y) for name in "atan2_ copysign_ lt_ ge_ logical_and_ hypot_ xlogy_ floor_divide_".split()},
    **{name: lambda lib, x, y, name=name: getattr(lib, name)(x) for name in "abs_ exp_ tanh_ zero_ neg_ sinc_ relu_ square_".split()},
    "fill_diagonal_": lambda lib, x, y: x.fill_diagonal_(3.0),
    "wrap": lambda lib, x, y: x.t().reshape(10, 2).fill_diagonal_(3.0, wrap=True),
    "apply_": lambda lib, x, y: x.apply_(lambda value: value + 1),
    "map_": lambda lib, x, y: x.map_(y, lambda a, b: a * b),
    "resize_smaller": lambda lib, x, y: x.resize_(2, 3),
    "resize_as_": lambda lib, x, y: x.resize_as_(y[:2]),
    "swapaxes_": lambda lib, x, y: x.swapaxes_(0, 1),
    "as_strided_": lambda lib, x, y: x.as_strided_((2, 2), (5, 1)),
    "index_put_": lambda lib, x, y: x.index_put_((lib.tensor([1, 1]),), y[:2], accumulate=True),
    "scatter_": lambda lib, x, y: x.scatter_(0, lib.tensor([[0, 1], [2, 1]]), y, reduce="multiply"),
    "div_": lambda lib, x, y: x.div_(y, rounding_mode="floor"),
    "diagonal": lambda lib, x, y: x.diagonal(1).fill_(9.0) is None or x,
}


@pytest.mark.parametrize("name", IN_PLACE)
def test_in_place(name):
    results = []
    for lib in LIBRARIES:
        x, y = lib.tensor(MATRIX.copy()), lib.tensor(POSITIVE.copy())
        results.append((IN_PLACE[name](lib, x, y), x))
    same(*results)


def test_operators_change_the_tensor_itself():
    results = []
    for lib in LIBRARIES:
        x = lib.tensor([7, -7, 12])
        other = x
        x //= 2
        x %= 5
        x **= 2
        x <<= 3
        x >>= 1
        assert other is x
        results.append([x, 8 in x, 5 in x, [0, 1, 2, 3][x[0] // x[0]], list(reversed(x))])
    same(*results)


def test_control_flow():
    x = rustorch.ones(2)
    assert rustorch.cond(x.sum() > 1, lambda x: x + 1, lambda x: x, (x,)).tolist() == [2, 2]
    count, x = rustorch.while_loop(lambda count, x: count < 3, lambda count, x: (count + 1, x * 2), (rustorch.tensor(0), x))
    assert (count.item(), x.tolist()) == (3, [8, 8])


def test_a_diagonal_shares_memory():
    x = rustorch.zeros(3, 3)
    x.diagonal().add_(5)
    assert x.trace().item() == 15
    # Not supported yet, but it must not go unnoticed.
    y = x.requires_grad_() * 1
    with pytest.raises(ValueError, match="shares its memory"):
        y.diagonal().add_(5)


def test_an_overwritten_element_has_no_gradient():
    """PyTorch 2.9.1 gives the gradient of `as_strided_scatter` to the elements that were overwritten instead of the others."""
    both(lambda lib, x, y: lib.as_strided_scatter(x, y[:2, :2], (2, 2), (5, 3), 1), MATRIX, POSITIVE, gradient=False)
    x, y = rustorch.zeros(2, 2, requires_grad=True), rustorch.ones(2, requires_grad=True)
    rustorch.as_strided_scatter(x, y, (2,), (1,), 1).sum().backward()
    assert x.grad.tolist() == [[1, 0], [0, 1]]
    assert y.grad.tolist() == [1, 1]


def test_out():
    for name, arguments in (("add", (1,)), ("sort", ()), ("sum", (0,)), ("asin", ()), ("cumsum", (0,)), ("matmul", ("self",))):
        results = []
        for lib in LIBRARIES:
            x = lib.tensor(np.array([[0.5, 0.25], [0.125, -0.5]]))
            out = (lib.empty(0, dtype=lib.float64), lib.empty(0, dtype=lib.int64)) if name == "sort" else lib.empty(0, dtype=lib.float64)
            result = getattr(lib, name)(x, *(x if value == "self" else value for value in arguments), out=out)
            results.append([*result] if name == "sort" else result)
            assert (result[0] is out[0]) if name == "sort" else (result is out)
        same(*results)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        rustorch.exp(rustorch.ones(2, requires_grad=True), out=rustorch.empty(2))
    with pytest.raises(RuntimeError, match="can't be cast"):
        rustorch.exp(rustorch.ones(2), out=rustorch.empty(2, dtype=rustorch.int64))


def test_names_of_numpy():
    both(lambda lib, x: [lib.sum(x, axis=0, keepdims=True), x.mean(axis=1, keepdims=True), lib.logsumexp(x, axis=1), lib.cumsum(x, axis=0)], MATRIX)


def draws(create):
    rustorch.manual_seed(0)
    return create().double().numpy()


# The numbers are not the same as in PyTorch, so compare the average and the spread with the formula.
RANDOM = {
    "poisson_small": (lambda: rustorch.poisson(rustorch.full((40000,), 3.0)), 3, 3),
    "poisson_large": (lambda: rustorch.poisson(rustorch.full((40000,), 50.0)), 50, 50),
    "binomial_small": (lambda: rustorch.binomial(rustorch.full((40000,), 10.0), rustorch.full((40000,), 0.3)), 3, 2.1),
    "binomial_large": (lambda: rustorch.binomial(rustorch.full((40000,), 200.0), rustorch.full((40000,), 0.7)), 140, 42),
    "exponential": (lambda: rustorch.empty(40000).exponential_(2.0), 0.5, 0.25),
    "geometric": (lambda: rustorch.empty(40000).geometric_(0.25), 4, 12),
    "log_normal": (lambda: rustorch.empty(40000).log_normal_(0, 0.5), math.exp(0.125), (math.exp(0.25) - 1) * math.exp(0.25)),
    "random": (lambda: rustorch.empty(40000).random_(2, 8), 4.5, 35 / 12),
}


@pytest.mark.parametrize("name", RANDOM)
def test_random_numbers(name):
    create, mean, variance = RANDOM[name]
    numbers = draws(create)
    assert abs(numbers.mean() - mean) < 5 * math.sqrt(variance / len(numbers))
    assert abs(numbers.var() / variance - 1) < 0.1
    assert (draws(create) == numbers).all()


@pytest.mark.parametrize("rate", [2.0, 14.0])
def test_poisson_has_the_right_shares(rate):
    numbers = draws(lambda: rustorch.poisson(rustorch.full((100000,), rate)))
    for count in range(int(3 * rate)):
        share = math.exp(count * math.log(rate) - rate - math.lgamma(count + 1))
        assert abs((numbers == count).mean() - share) < 5 * math.sqrt(share / 100000) + 1e-5


def test_binomial_has_the_right_shares():
    numbers = draws(lambda: rustorch.binomial(rustorch.full((100000,), 40.0), rustorch.full((100000,), 0.6)))
    for count in range(12, 36):
        share = math.comb(40, count) * 0.6**count * 0.4 ** (40 - count)
        assert abs((numbers == count).mean() - share) < 5 * math.sqrt(share / 100000) + 1e-5


def test_the_state_of_the_generator():
    rustorch.manual_seed(3)
    rustorch.randn(5)  # Leaves half of a pair behind.
    state = rustorch.get_rng_state()
    first = rustorch.randn(700), rustorch.rand(3)
    rustorch.set_rng_state(state)
    same_again = rustorch.randn(700), rustorch.rand(3)
    assert all(rustorch.equal(a, b) for a, b in zip(first, same_again))
    for wrong in (rustorch.zeros(3), rustorch.zeros(627, dtype=rustorch.int64) - 1, state[:-1]):
        with pytest.raises(ValueError, match="state of a random generator"):
            rustorch.set_rng_state(wrong)


ERRORS = {
    "hsplit": lambda lib: lib.hsplit(lib.ones(2, 3), 2),
    "tensordot": lambda lib: lib.tensordot(lib.ones(2, 3), lib.ones(2, 3), 1),
    "as_strided": lambda lib: lib.as_strided(lib.ones(4), (3, 3), (2, 1)),
    "as_strided_negative": lambda lib: lib.as_strided(lib.ones(4), (2,), (-1,)),
    "scatter_reduce": lambda lib: lib.ones(3).scatter_reduce(0, lib.tensor([5]), lib.ones(1), "sum"),
    "scatter_negative": lambda lib: lib.ones(3).scatter_add(0, lib.tensor([-1]), lib.ones(1)),
    "index_add": lambda lib: lib.ones(3).index_add(0, lib.tensor([3]), lib.ones(1)),
    "index_dtype": lambda lib: lib.ones(3).scatter_add(0, lib.tensor([0.0]), lib.ones(1)),
    "masked_scatter": lambda lib: lib.ones(3).masked_scatter(lib.ones(3).bool(), lib.ones(2)),
    "bincount": lambda lib: lib.bincount(lib.tensor([-1])),
    "gcd": lambda lib: lib.gcd(lib.ones(2), lib.ones(2)),
    "searchsorted": lambda lib: lib.searchsorted(lib.ones(2, 3), lib.ones(3, 3)),
    "matrix_power": lambda lib: lib.matrix_power(lib.ones(2, 3), 2),
    "renorm": lambda lib: lib.renorm(lib.ones(2, 3), 0, 0, 1),
    "poisson": lambda lib: lib.poisson(lib.tensor([-1.0])),
    "resize_": lambda lib: lib.ones(2, requires_grad=True).resize_(3),
    "exponential_": lambda lib: lib.ones(2).exponential_(0.0),
    "histc": lambda lib: lib.histc(lib.ones(2), 0),
    "vander": lambda lib: lib.vander(lib.ones(2, 2)),
    "index": lambda lib: [1, 2][lib.tensor(1.0)],
    "repeats": lambda lib: lib.ones(2).repeat_interleave(lib.tensor([1, -1])),
}


@pytest.mark.parametrize("name", ERRORS)
def test_errors(name):
    for lib in LIBRARIES:
        with pytest.raises((RuntimeError, ValueError, IndexError, TypeError)):
            ERRORS[name](lib)


def test_copies_keep_nothing_shared():
    x = rustorch.arange(4.0)
    rustorch.view_copy(x, (2, 2)).zero_()
    copy.copy(x)
    assert x.tolist() == [0, 1, 2, 3]


def test_other_names_for_random_numbers():
    for lib in LIBRARIES:
        lib.random.manual_seed(3)
        state = lib.random.get_rng_state()
        with lib.random.fork_rng():
            inside = lib.rand(3)
        assert lib.equal(lib.rand(3), inside)
        lib.random.set_rng_state(state)
        assert lib.equal(lib.rand(3), inside)


def test_grid_sampler_with_numbers():
    image, places = np.arange(9.0).reshape(1, 1, 3, 3) ** 1.5, np.array([[[[-0.7, 0.2], [0.4, 0.9]]]])
    for mode in (0, 1, 2):
        for padding in (0, 1, 2):
            both(lambda lib, x, y, mode=mode, padding=padding: [lib.grid_sampler(x, y, mode, padding, False), lib.grid_sampler_2d(x, y, mode, padding, True)], image, places)
    x, y = rustorch.tensor(image), rustorch.tensor(places)
    for mode, padding in ((-1, 0), (3, 0), (0, 5)):
        with pytest.raises(ValueError):
            rustorch.grid_sampler(x, y, mode, padding, False)
    with pytest.raises(RuntimeError, match="5D"):
        rustorch.grid_sampler_3d(x, y, 0, 0, False)


def test_axis_and_keepdims():
    both(lambda lib, x: [x.sum(axis=1, keepdims=True), lib.amax(x, axis=0), x.softmax(axis=1), lib.argmax(x, axis=1, keepdims=True)], MATRIX)


def test_searching_with_other_dtypes():
    both(lambda lib, x: [lib.searchsorted(lib.tensor([1, 3, 5]), x), lib.bucketize(x, lib.tensor([-1, 0, 2]))], MATRIX, gradient=False)


def test_small_and_large_hyperbolic_values():
    both(lambda lib, x: [lib.sinh(x), lib.cosh(x)], [1e-9, -3e-5, 0.2, 20.0, -30.5])


def test_wrong_settings_of_random_numbers():
    for lib in LIBRARIES:
        with pytest.raises(RuntimeError, match="std"):
            lib.ones(2).normal_(0, -1)
        with pytest.raises(RuntimeError, match="uniform_"):
            lib.ones(2).uniform_(2, 1)


def test_zeta_near_zero():
    for place in (-1e-3, -1e-10, -1e-20, -0.25, -2.0000001, -7.5, -1200.5):
        expected = torch.special.zeta(torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64), torch.tensor(place, dtype=torch.float64))
        actual = rustorch.tensor([2.0, 3.0, 4.0], dtype=rustorch.float64)._special_with(rustorch.full((3,), place, dtype=rustorch.float64), "zeta")
        compare(expected, actual)
