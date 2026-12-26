"""Official PyTorch 2.9.1 comparisons for `conv_transpose2d` and `interpolate`, with gradients.

They compare directly, because the size of the recorded evidence in CI is limited.
"""

import random

import pytest
import rustorch
import torch
from test_autograd_parity import make
from test_batch_norm_parity import LIBRARIES, compare, limit
from test_norm_parity import FLOATS


def numbers(count, seed=3):
    generator = random.Random(seed)
    return [generator.gauss(0, 1) for _ in range(count)]


def leaf(lib, shape, dtype, flipped=False):
    count = 1
    for size in shape:
        count *= size
    x = make(lib, numbers(count), shape, dtype)
    return (x.transpose(-1, -2) if flipped else x).detach().requires_grad_()


def with_gradients(y, *inputs):
    (y * y).sum().backward()
    return [y.detach(), *(x.grad for x in inputs)]


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("flipped", [True, False])
@pytest.mark.parametrize(
    "image, weight, options",
    [
        ((2, 4, 5, 3), (4, 3, 2, 2), {}),
        ((2, 4, 5, 3), (4, 2, 4, 4), {"stride": 2, "padding": 1}),
        ((3, 6, 4, 3), (6, 2, 3, 2), {"stride": (3, 2), "padding": (2, 0), "output_padding": (1, 1), "groups": 3}),
        ((2, 4, 3, 3), (4, 1, 3, 3), {"stride": 2, "dilation": (3, 2), "output_padding": (2, 0), "groups": 4}),
        ((4, 5, 3), (4, 3, 1, 3), {"stride": (1, 3)}),
        ((1, 1, 40, 41), (1, 9, 4, 4), {"stride": 2, "padding": 1}),
        ((0, 4, 5, 3), (4, 3, 2, 2), {"stride": 2}),
    ],
)
def test_conv_transpose2d(image, weight, options, bias, flipped, dtype):
    results = []
    for lib in LIBRARIES:
        inputs = [leaf(lib, image, dtype, flipped), leaf(lib, weight, dtype)]
        if bias:
            inputs.append(leaf(lib, (weight[1] * options.get("groups", 1),), dtype))
        results.append(with_gradients(lib.nn.functional.conv_transpose2d(*inputs, **options), *inputs))
    compare(results, 20 * limit(dtype))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("flipped", [True, False])
@pytest.mark.parametrize(
    "shape, options",
    [
        ((2, 3, 5, 4), {"size": (8, 11), "mode": "bilinear"}),
        ((2, 3, 5, 4), {"size": (3, 9), "mode": "bilinear", "align_corners": True}),
        ((2, 3, 5, 4), {"size": (1, 1), "mode": "bilinear", "align_corners": True}),
        ((2, 3, 5, 4), {"scale_factor": (0.7, 2.6), "mode": "bilinear"}),
        ((2, 3, 5, 4), {"scale_factor": 2.6, "mode": "bilinear", "recompute_scale_factor": True}),
        # An axis that keeps its size stays the same, whatever the factor is.
        ((2, 3, 5, 4), {"scale_factor": (1.15, 2.0), "mode": "bilinear"}),
        ((2, 3, 40, 41), {"scale_factor": 2, "mode": "bilinear"}),
        ((0, 3, 5, 4), {"scale_factor": 2, "mode": "bilinear"}),
        ((2, 3, 5, 4), {"scale_factor": 3}),
        ((2, 3, 5, 4), {"size": (7, 3), "mode": "nearest"}),
        ((2, 3, 5, 4), {"scale_factor": 2.6, "mode": "nearest-exact"}),
        ((2, 3, 5), {"scale_factor": 2.6, "mode": "linear"}),
        ((2, 3, 5), {"scale_factor": 1.15, "mode": "linear"}),
        ((2, 3, 5), {"size": 8, "mode": "nearest"}),
        ((2, 3, 2, 5, 4), {"size": (5, 3, 9), "mode": "trilinear"}),
        ((2, 3, 2, 5, 4), {"scale_factor": 2, "mode": "trilinear", "align_corners": True}),
        ((2, 3, 2, 5, 4), {"scale_factor": (3, 2, 1), "mode": "nearest"}),
    ],
)
def test_interpolate(shape, options, flipped, dtype):
    if flipped and len(shape) == 3:
        shape = (shape[0], shape[2], shape[1])
    results = []
    for lib in LIBRARIES:
        x = leaf(lib, shape, dtype, flipped)
        results.append(with_gradients(lib.nn.functional.interpolate(x, **options), x))
    compare(results, 20 * limit(dtype))


@pytest.mark.parametrize(
    "call",
    {
        "channels": lambda F, make: F.conv_transpose2d(make((1, 3, 4, 4)), make((2, 1, 2, 2))),
        "dimensions": lambda F, make: F.conv_transpose2d(make((4, 4)), make((2, 1, 2, 2))),
        "bias": lambda F, make: F.conv_transpose2d(make((1, 2, 4, 4)), make((2, 1, 2, 2)), make((2,))),
        "groups": lambda F, make: F.conv_transpose2d(make((1, 3, 4, 4)), make((3, 1, 2, 2)), groups=2),
        "negative_groups": lambda F, make: F.conv_transpose2d(make((1, 2, 4, 4)), make((2, 1, 2, 2)), groups=-1),
        "stride": lambda F, make: F.conv_transpose2d(make((1, 2, 4, 4)), make((2, 1, 2, 2)), stride=0),
        "dilation": lambda F, make: F.conv_transpose2d(make((1, 2, 4, 4)), make((2, 1, 2, 2)), dilation=0),
        "output_padding": lambda F, make: F.conv_transpose2d(make((1, 2, 4, 4)), make((2, 1, 2, 2)), output_padding=1),
        "too_small": lambda F, make: F.conv_transpose2d(make((1, 2, 1, 1)), make((2, 1, 2, 2)), padding=1),
        "none": lambda F, make: F.conv_transpose2d(make((1, 2, 4, 4)), make((2, 1, 2, 2)), stride=None),
        "no_pixels": lambda F, make: F.interpolate(make((1, 1, 2, 2)), scale_factor=0.3),
        "too_many_sizes": lambda F, make: F.interpolate(make((1, 1, 2, 2)), size=(1, 2, 3)),
        "no_image": lambda F, make: F.interpolate(make((2, 2)), scale_factor=2),
        "four_axes": lambda F, make: F.interpolate(make((1, 1, 2, 2, 2, 2)), scale_factor=2),
    }.values(),
)
def test_errors(call):
    kinds = []
    for lib in LIBRARIES:
        with pytest.raises((RuntimeError, ValueError, TypeError)) as error:
            call(lib.nn.functional, lambda shape, lib=lib: lib.ones(shape))
        kinds.append(error.type)
    assert kinds[0] is kinds[1]


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("width", [None, 1, 130])
def test_nearest_chooses_the_same_pixels(width, dtype):
    for old in (3, 7, 21, 50, 58):
        for new in (5, 13, 61, 115):
            results = []
            for lib in LIBRARIES:
                x = make(lib, [float(value) for value in range(old)], (1, 1, old), dtype)
                size = new if width is None else (new, width)
                y = lib.nn.functional.interpolate(x if width is None else x.reshape(1, 1, old, 1), size=size)
                results.append(y.flatten().tolist())
            assert results[0] == results[1], (old, new)


def test_nearest_factor_of_an_axis_that_keeps_its_size():
    """PyTorch ignores it only if the new height and width are at most 128 together."""
    for width, rows in ((125, [0.0, 1.0, 2.0]), (126, [0.0, 0.0, 1.0])):
        x = rustorch.arange(3, dtype=rustorch.float32).reshape(1, 1, 3, 1).expand(1, 1, 3, width)
        y = rustorch.nn.functional.interpolate(x, scale_factor=(1.16, 1.0))
        assert y[0, 0, :, 0].tolist() == rows


def test_nearest_gradient_belongs_to_the_result():
    """PyTorch's own gradient does not fit its result here: it says 1 for all four pixels."""
    x = rustorch.arange(4, dtype=rustorch.float32).reshape(1, 1, 4).requires_grad_()
    y = rustorch.nn.functional.interpolate(x, scale_factor=1.16)
    y.sum().backward()
    assert y.tolist() == [[[0.0, 0.0, 1.0, 2.0]]]
    assert x.grad.tolist() == [[[2.0, 1.0, 1.0, 0.0]]]


def test_any_number_of_threads():
    before, results = rustorch.get_num_threads(), []
    try:
        for threads in (1, 3, 4):
            rustorch.set_num_threads(threads)
            image, weight = leaf(rustorch, (5, 6, 41, 43), "float32"), leaf(rustorch, (6, 4, 3, 3), "float32")
            y = rustorch.nn.functional.conv_transpose2d(image, weight, stride=2, groups=2)
            y = rustorch.nn.functional.interpolate(y, scale_factor=1.3, mode="bilinear")
            results.append([values.tolist() for values in with_gradients(y, image, weight)])
    finally:
        rustorch.set_num_threads(before)
    assert results[0] == results[1] == results[2]
