"""Official PyTorch 2.9.1 comparisons for max_pool2d, MaxPool2d, Flatten, and a small CNN made of them."""

import pytest
import rustorch
import rustorch.nn
import torch
from test_activations_parity import values
from test_autograd_parity import make
from test_nn_parity import dtype_of, flat
from test_norm_parity import FLOATS, limits
from test_where_clamp_math_parity import check

NAN, INF = float("nan"), float("inf")
# The shape of the input, then the arguments of max_pool2d.
CASES = {
    "plain": ((2, 2, 4, 6), (2,)), "leftover": ((1, 2, 5, 7), (2,)), "overlap": ((1, 2, 5, 5), (3, 1)), "padded": ((2, 1, 5, 4), (3, 2, 1)),
    "uneven": ((1, 2, 6, 7), ((2, 3), (1, 2), (1, 0))), "gaps": ((1, 1, 7, 7), (2, 3)), "no_batch": ((2, 4, 4), (2,)), "one_pixel": ((1, 2, 3, 3), (1,)),
    "whole_image": ((2, 2, 3, 4), ((3, 4),)), "empty_batch": ((0, 2, 4, 4), (2,)), "list": ((1, 1, 4, 4), ([2], [1], [1])),
}
SPECIAL = {
    "ties": [1.0, 1.0, 1.0, 1.0], "nan": [NAN, 5.0, 2.0, 1.0], "two_nan": [2.0, NAN, 7.0, NAN], "nan_last": [2.0, 9.0, 7.0, NAN],
    "lowest": [-INF, -INF, -INF, -INF], "infinite": [1.0, INF, INF, -INF],
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("dtype", [*FLOATS, "int64"])
def test_max_pool2d(request, name, dtype):
    shape, arguments = CASES[name]

    def run(lib):
        count = torch.Size(shape).numel()
        data = [(number * 37) % 101 - 50 for number in range(count)] if dtype == "int64" else values(count)
        return lib.nn.functional.max_pool2d(make(lib, data, shape, dtype, False), *arguments)

    check(request, f"max_pool2d.{name}.value", {"shape": shape, "arguments": arguments, "dtype": dtype}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("dtype", FLOATS)
def test_gradient(request, name, dtype):
    shape, arguments = CASES[name]

    def run(lib):
        x = make(lib, values(torch.Size(shape).numel()), shape, dtype)
        out = lib.nn.functional.max_pool2d(x, *arguments)
        (out * out).sum().backward()
        return x.grad

    check(request, f"max_pool2d.{name}.gradient", {"shape": shape, "arguments": arguments, "dtype": dtype}, lambda: run(torch), lambda: run(rustorch), **limits(dtype))


@pytest.mark.parametrize("name", SPECIAL)
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_special_numbers(request, name, result):
    def run(lib):
        x = make(lib, SPECIAL[name], (1, 2, 2), "float32")
        out = lib.nn.functional.max_pool2d(x, 2)
        out.backward(lib.ones(1, 1, 1))
        return out.detach() if result == "value" else x.grad

    check(request, f"max_pool2d.special.{name}.{result}", {"values": repr(SPECIAL[name])}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("arguments", [(2,), (3, 1, 1), (3, 2, 1)])
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_many_special_numbers(request, arguments, result):
    # Two images, so that ties, NaN and both zeros meet in many windows.
    data = [[0.0, 1.0, -0.0, 1.0, NAN, -INF, 2.0, -0.0, 0.0, -1.0, INF][(number * 7 + number // 5) % 11] for number in range(2 * 9 * 10)]

    def run(lib):
        x = make(lib, data, (2, 9, 10), "float32")
        out = lib.nn.functional.max_pool2d(x, *arguments)
        out.backward(make(lib, [float(number) for number in range(torch.Size(out.shape).numel())], tuple(out.shape), "float32", False))
        return out.detach() if result == "value" else x.grad

    check(request, f"max_pool2d.many_special.{arguments}.{result}", {"arguments": arguments}, lambda: run(torch), lambda: run(rustorch))


def test_transposed_image(request):
    def run(lib):
        x = make(lib, values(24), (2, 4, 3), "float64")
        lib.nn.functional.max_pool2d(x.transpose(1, 2), 2, 1).sum().backward()
        return x.grad

    check(request, "max_pool2d.transposed", {}, lambda: run(torch), lambda: run(rustorch))


def test_layers():
    for lib in (torch, rustorch):
        nn = lib.nn
        assert repr(nn.MaxPool2d(2)) == "MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)"
        layer = nn.MaxPool2d((3, 2), stride=1, padding=(1, 0))
        assert repr(layer) == "MaxPool2d(kernel_size=(3, 2), stride=1, padding=(1, 0), dilation=1, ceil_mode=False)"
        assert (layer.kernel_size, layer.stride, layer.padding, nn.MaxPool2d((3, 2)).stride) == ((3, 2), 1, (1, 0), (3, 2))
        assert tuple(layer(lib.ones(2, 1, 4, 4)).shape) == (2, 1, 4, 3) and not layer.state_dict()
        assert (repr(nn.Flatten()), repr(nn.Flatten(0, -2))) == ("Flatten(start_dim=1, end_dim=-1)", "Flatten(start_dim=0, end_dim=-2)")
        x = lib.ones(2, 3, 4, 5)
        shapes = [tuple(layer(x).shape) for layer in (nn.Flatten(), nn.Flatten(0), nn.Flatten(1, 2), nn.Flatten(0, -2), nn.Flatten(end_dim=2))]
        assert shapes == [(2, 60), (120,), (2, 12, 5), (24, 5), (2, 12, 5)]
        assert tuple(nn.Flatten(0)(lib.ones(1).sum()).shape) == (1,) and (nn.Flatten(1, 2).start_dim, nn.Flatten(1, 2).end_dim) == (1, 2)


def test_errors():
    for lib in (torch, rustorch):
        pool, x = lib.nn.functional.max_pool2d, lib.ones(2, 3, 4, 4)
        for wrong in (lambda: pool(x[0, 0], 2), lambda: pool(x.reshape(1, 2, 3, 4, 4), 2), lambda: pool(x == 1, 2), lambda: pool(x, 0), lambda: pool(x, -1),
                      lambda: pool(x, 2, 0), lambda: pool(x, 2, -1), lambda: pool(x, 2, padding=2), lambda: pool(x, 2, padding=-1), lambda: pool(x, 5),
                      lambda: pool(x, [2, 2, 2]), lambda: pool(x, 2, (1, 2, 3)), lambda: pool(x[:, :0], 2), lambda: pool(x[:, :, :0], 2),
                      lambda: lib.nn.MaxPool2d(5)(x), lambda: lib.nn.Flatten(2, 1)(x)):
            with pytest.raises((RuntimeError, ValueError)):
                wrong()
        with pytest.raises(TypeError):
            pool(x, 2.0)
        with pytest.raises((IndexError, ValueError)):  # Rustorch raises ValueError for every wrong dimension.
            lib.nn.Flatten()(lib.ones(3))


def test_training_a_cnn_with_pooling(request):
    def run(lib):
        lib.manual_seed(4)
        nn, options = lib.nn, {"dtype": dtype_of(lib, "float64")}
        model = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1, **options), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(4, 6, 3, padding=1, **options), nn.ReLU(),
                              nn.MaxPool2d(3, 1), nn.Flatten(), nn.Linear(6 * 2 * 2, 3, **options))
        images = lib.randn(5, 1, 8, 8, **options)
        labels = make(lib, [0, 1, 2, 1, 0], (5,), "int64", False)
        optimizer = lib.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        for _ in range(20):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
        assert loss.item() < 0.7
        return lib.cat([flat(lib, model), loss.detach().reshape(1)])

    check(request, "max_pool2d.training", {}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)
