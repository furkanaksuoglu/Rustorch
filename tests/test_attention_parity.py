"""Official PyTorch 2.9.1 comparisons for attention that is computed by a single Rust function."""

import numpy
import pytest
import rustorch
import torch

# The shapes of the queries, keys and values. The last three take the path of single operations.
SHAPES = {
    "self": ((2, 4, 9, 8), (2, 4, 9, 8), (2, 4, 9, 8)),
    "long": ((1, 6, 70, 16), (1, 6, 70, 16), (1, 6, 70, 16)),
    "more_keys": ((5, 3, 4), (5, 7, 4), (5, 7, 2)),
    "more_queries": ((5, 7, 4), (5, 3, 4), (5, 3, 6)),
    "one_query": ((8, 1, 4), (8, 5, 4), (8, 5, 4)),
    "one_key": ((8, 5, 4), (8, 1, 4), (8, 1, 4)),
    "few": ((2, 5, 4), (2, 5, 4), (2, 5, 4)),
    "matrix": ((5, 4), (5, 4), (5, 4)),
    "broadcast": ((2, 3, 5, 4), (3, 5, 4), (3, 5, 4)),
}


def run(lib, shapes, dtype, change=None, **options):
    random = numpy.random.default_rng(3)
    inputs = [lib.from_numpy(random.normal(size=shape).astype(dtype)).requires_grad_(True) for shape in shapes]
    if change:
        with lib.no_grad():
            change(inputs)
    result = lib.nn.functional.scaled_dot_product_attention(*inputs, **options)
    factors = lib.from_numpy(random.normal(size=tuple(result.shape)).astype(dtype))
    (result * factors).sum().backward()
    return [part.detach().numpy() for part in (result, *(part.grad for part in inputs))]


def same(dtype, *args, **options):
    limit = 5e-6 if dtype == "float32" else 1e-13
    for actual, expected in zip(run(rustorch, *args, **options), run(torch, *args, **options), strict=True):
        assert actual.dtype == expected.dtype
        numpy.testing.assert_allclose(actual, expected, rtol=limit, atol=limit)


@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("options", [{}, {"is_causal": True}, {"scale": 0.3}], ids=["plain", "causal", "scale"])
def test_attention(name, dtype, options):
    same(dtype, SHAPES[name], dtype, **options)


def test_flipped_inputs_and_shared_input():
    def attend(lib):
        random = numpy.random.default_rng(1)
        x = lib.from_numpy(random.normal(size=(2, 6, 4, 8))).requires_grad_(True)
        heads = x.transpose(1, 2)
        result = lib.nn.functional.scaled_dot_product_attention(heads, heads, heads * 2, is_causal=True)
        result.transpose(1, 2).square().sum().backward()
        return result.detach().numpy(), x.grad.numpy()

    for actual, expected in zip(attend(rustorch), attend(torch), strict=True):
        numpy.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_a_later_key_cannot_reach_an_earlier_query():
    """On purpose different from PyTorch, where NaN in a hidden key spoils every query."""
    def spoil(inputs):
        inputs[1][:, -1] = float("nan")

    result = run(rustorch, ((5, 6, 4),) * 3, "float32", spoil, is_causal=True)[0]
    assert numpy.isfinite(result[:, :-1]).all() and numpy.isnan(result[:, -1]).all()


def test_no_derivative_a_second_time():
    x = rustorch.randn(4, 5, 8).requires_grad_(True)
    y = x * 1
    result = rustorch.nn.functional.scaled_dot_product_attention(y, y, y)
    before = result.detach().numpy().copy()
    result.sum().backward()
    with pytest.raises(ValueError, match="second time"):
        result.sum().backward()
    numpy.testing.assert_array_equal(before, result.detach().numpy())


def test_the_number_of_threads_does_not_change_the_result():
    threads = rustorch.get_num_threads()
    try:
        results = []
        for count in (1, 4):
            rustorch.set_num_threads(count)
            results.append(run(rustorch, SHAPES["long"], "float32", is_causal=True))
    finally:
        rustorch.set_num_threads(threads)
    for one, four in zip(*results, strict=True):
        numpy.testing.assert_array_equal(one, four)
