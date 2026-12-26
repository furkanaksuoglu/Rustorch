"""Official PyTorch 2.9.1 comparisons for conv2d, Conv2d, and a small CNN made of it."""

import pytest
import rustorch
import rustorch.nn
import torch
from test_activations_parity import values
from test_autograd_parity import make
from test_nn_parity import dtype_of, flat
from test_norm_parity import FLOATS, limits
from test_where_clamp_math_parity import check

# The shapes of the input and the weight, then the stride and the padding.
CASES = {
    "plain": ((2, 2, 5, 4), (3, 2, 3, 3), 1, 0), "padded": ((2, 2, 5, 4), (3, 2, 3, 3), 1, 1), "stride": ((1, 2, 7, 6), (2, 2, 3, 2), 2, 0),
    "uneven": ((2, 1, 6, 5), (2, 1, 2, 3), (1, 2), (0, 2)), "gaps": ((1, 1, 7, 7), (1, 1, 2, 2), 3, 0), "no_batch": ((2, 4, 4), (3, 2, 3, 3), 1, 1),
    "one_pixel": ((2, 3, 3, 3), (4, 3, 1, 1), 1, 0), "whole_image": ((2, 2, 3, 4), (3, 2, 3, 4), 1, 0), "wide_padding": ((1, 1, 2, 2), (1, 1, 2, 2), 1, 3),
    "many_filters": ((1, 1, 4, 4), (13, 1, 3, 3), 1, 0), "empty_batch": ((0, 2, 4, 4), (3, 2, 3, 3), 1, 0), "empty_images": ((0, 2, 4, 0), (3, 2, 3, 2), 1, (1, 2)), "list": ((1, 1, 4, 4), (1, 1, 2, 2), [2], [1]),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("result", ["value", "input", "weight", "bias"])
def test_conv2d(request, name, dtype, result):
    shape, filters, stride, padding = CASES[name]

    def run(lib):
        x = make(lib, values(torch.Size(shape).numel()), shape, dtype)
        weight = make(lib, values(torch.Size(filters).numel() + 3)[3:], filters, dtype)
        bias = make(lib, values(filters[0] + 1)[1:], filters[:1], dtype)
        out = lib.nn.functional.conv2d(x, weight, bias, stride, padding)
        if result == "value":
            return out.detach()
        (out * out).sum().backward()
        return {"input": x, "weight": weight, "bias": bias}[result].grad

    limit = {key: (4 if result == "value" else 40) * value for key, value in limits(dtype).items()}
    if result != "value":
        # Numbers in the thousands can add up to almost 0. Both libraries then have the rounding
        # error of the large numbers, and PyTorch's depends on the CPU.
        limit["atol"] *= 5
    inputs = {"shape": shape, "weight": filters, "stride": stride, "padding": padding, "dtype": dtype}
    check(request, f"conv2d.{name}.{result}", inputs, lambda: run(torch), lambda: run(rustorch), **limit)


def test_conv2d_of_a_transposed_image_without_bias(request):
    def run(lib):
        x = make(lib, values(24), (2, 4, 3), "float64").transpose(1, 2)
        weight = make(lib, values(16), (2, 2, 2, 2), "float64").transpose(0, 1)
        return lib.nn.functional.conv2d(x, weight, padding=(1, 0)).detach()

    check(request, "conv2d.transposed", {}, lambda: run(torch), lambda: run(rustorch), **limits("float64"))


def test_conv2d_of_integers(request):
    def run(lib):
        x, weight = (make(lib, list(range(count)), shape, "int64", False) for count, shape in ((18, (2, 3, 3)), (8, (1, 2, 2, 2))))
        return lib.nn.functional.conv2d(x, weight)

    check(request, "conv2d.int64", {}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("dtype", FLOATS)
def test_layer(dtype):
    layers = []
    for lib in (torch, rustorch):
        nn = lib.nn
        assert repr(nn.Conv2d(1, 8, 3)) == "Conv2d(1, 8, kernel_size=(3, 3), stride=(1, 1))"
        wide = nn.Conv2d(1, 8, (3, 5), stride=2, padding=(1, 0), bias=False)
        assert repr(wide) == "Conv2d(1, 8, kernel_size=(3, 5), stride=(2, 2), padding=(1, 0), bias=False)"
        assert (wide.in_channels, wide.out_channels, wide.kernel_size, wide.stride, wide.padding) == (1, 8, (3, 5), (2, 2), (1, 0))
        assert wide.bias is None and list(wide.state_dict()) == ["weight"]
        lib.manual_seed(5)
        layer = nn.Conv2d(2, 3, (3, 2), padding=1, dtype=dtype_of(lib, dtype))
        assert list(layer.state_dict()) == ["weight", "bias"] and tuple(layer.weight.shape) == (3, 2, 3, 2)
        layers.append(flat(lib, layer).tolist())
        assert tuple(layer(lib.ones(2, 4, 4, dtype=dtype_of(lib, dtype))).shape) == (3, 4, 5)
    # PyTorch rounds the last digit differently on x86.
    assert layers[1] == pytest.approx(layers[0], rel=0, abs=1e-7 if dtype == "float32" else 1e-15)


def test_errors():
    for lib in (torch, rustorch):
        conv2d, x, weight = lib.nn.functional.conv2d, lib.ones(2, 3, 5, 5), lib.ones(4, 3, 3, 3)
        double = dtype_of(lib, "float64")
        for wrong in (lambda: conv2d(lib.ones(5, 5), weight), lambda: conv2d(lib.ones(1, 2, 3, 5, 5), weight), lambda: conv2d(x, weight[0]),
                      lambda: conv2d(x[:, :2], weight), lambda: conv2d(x[:, :, :, :2], weight), lambda: conv2d(x, weight, lib.ones(3)),
                      lambda: conv2d(x, weight, lib.ones(1, 4)), lambda: conv2d(x, weight, lib.ones(1)), lambda: conv2d(x, weight, stride=0),
                      lambda: conv2d(x, weight, stride=-1), lambda: conv2d(x, weight, padding=-1), lambda: conv2d(x, weight, stride=(1, 2, 3)),
                      lambda: conv2d(x, weight, padding=(1, 2, 3)), lambda: conv2d(x, weight[:0]), lambda: conv2d(x, weight[:, :, :0]),
                      lambda: conv2d(x[:, :, :0], weight, padding=2), lambda: conv2d(x.to(double), weight), lambda: conv2d(x, weight.to(double)),
                      lambda: conv2d(x, weight, lib.ones(4, dtype=double)), lambda: conv2d(x == 1, weight == 1),
                      lambda: lib.nn.Conv2d(3, 4, 3, stride=0)(x), lambda: lib.nn.Conv2d(3, 4, 0)(x), lambda: lib.nn.Conv2d(2, 4, 3)(x)):
            with pytest.raises((RuntimeError, ValueError)):
                wrong()
        for wrong in (lambda: lib.nn.Conv2d(3, 4, 3.0), lambda: lib.nn.Conv2d(3, 4), lambda: conv2d(x, weight, stride=1.5)):
            with pytest.raises(TypeError):
                wrong()


def test_training_a_cnn(request):
    def run(lib):
        lib.manual_seed(3)
        nn, options = lib.nn, {"dtype": dtype_of(lib, "float64")}
        layers = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1, **options), nn.ReLU(), nn.Conv2d(4, 6, 3, stride=2, **options), nn.ReLU())
        head = nn.Linear(6 * 3 * 3, 3, **options)
        images = lib.randn(5, 1, 8, 8, dtype=dtype_of(lib, "float64"))
        labels = make(lib, [0, 1, 2, 1, 0], (5,), "int64", False)
        optimizer = lib.optim.SGD([*layers.parameters(), *head.parameters()], lr=0.05, momentum=0.9)
        for _ in range(20):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(layers(images).flatten(1)), labels)
            loss.backward()
            optimizer.step()
        assert loss.item() < 0.7
        return lib.cat([flat(lib, layers), flat(lib, head), loss.detach().reshape(1)])

    check(request, "conv2d.training", {}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)
