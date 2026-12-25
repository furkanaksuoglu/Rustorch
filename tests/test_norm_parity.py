"""Official PyTorch 2.9.1 comparisons for LayerNorm, GELU, and a whole GPT block made of them."""

import pytest
import rustorch
import rustorch.nn
import torch
from test_activations_parity import values
from test_autograd_parity import make
from test_nn_parity import dtype_of, flat
from test_where_clamp_math_parity import check

INF, NAN = float("inf"), float("nan")
FLOATS = ["float32", "float64"]


def limits(dtype):
    limit = 5e-6 if dtype == "float32" else 1e-13
    return {"atol": limit, "rtol": limit}


@pytest.mark.parametrize("approximate", ["none", "tanh"])
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_gelu(request, approximate, dtype, result):
    data = [INF, -INF, NAN, 0.0, 0.5, -0.5, 1e3, -1e3, *values(40)]
    if dtype == "float32":  # PyTorch gives inf or NaN for INF, and 0.0 or -0.0 far below 0, depending on the system.
        data = [value for value in data if value != INF and not -INF < value < -5]

    def run(lib):
        x = make(lib, data, (len(data),), dtype)
        out = lib.nn.functional.gelu(x, approximate=approximate)
        if result == "value":
            return out.detach()
        out.sum().backward()
        return x.grad

    check(request, f"gelu.{approximate}.{result}", {"dtype": dtype}, lambda: run(torch), lambda: run(rustorch), **limits(dtype))


@pytest.mark.parametrize("approximate", ["none", "tanh"])
@pytest.mark.parametrize("dtype", FLOATS)
def test_gelu_of_large_numbers(approximate, dtype):
    x = make(rustorch, [INF, 1e3, -1e3], (3,), dtype, False)
    assert rustorch.nn.functional.gelu(x, approximate=approximate).tolist() == [INF, 1e3, 0.0]


# The input's shape, the normalized shape, and whether there is a weight and a bias.
NORMS = {
    "plain": ((4, 6), (6,), False, False), "affine": ((4, 6), (6,), True, True), "weight": ((4, 6), (6,), True, False),
    "bias": ((2, 3, 6), (6,), False, True), "two_dims": ((3, 2, 6), (2, 6), True, True), "everything": ((2, 6), (2, 6), True, True),
    "one_dim": ((6,), (6,), True, True), "one_element": ((4, 1), (1,), True, True), "long": ((2, 40), (40,), True, True),
    "no_batch": ((0, 6), (6,), True, True), "nothing": ((2, 0), (0,), True, True),
}


@pytest.mark.parametrize("name", NORMS)
@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("result", ["value", "input", "weight", "bias"])
def test_layer_norm(request, name, dtype, result):
    shape, normalized, *used = NORMS[name]
    if result in ("weight", "bias") and not used[result == "bias"]:
        return

    def run(lib):
        x = make(lib, values(torch.Size(shape).numel()), shape, dtype)
        size = torch.Size(normalized).numel()
        weight, bias = (make(lib, [v + 0.1 for v in values(size + i)[i:]], normalized, dtype) if use else None for i, use in enumerate(used))
        out = lib.nn.functional.layer_norm(x, normalized, weight, bias)
        if result == "value":
            return out.detach()
        (out * out * out).sum().backward()
        return {"input": x, "weight": weight, "bias": bias}[result].grad

    # The gradient of the input is a small difference of large numbers.
    limit = {key: (4 if result == "value" else 200) * value for key, value in limits(dtype).items()}
    check(request, f"layer_norm.{name}.{result}", {"shape": shape, "dtype": dtype}, lambda: run(torch), lambda: run(rustorch), **limit)


@pytest.mark.parametrize("data,eps", [([2.0, 2.0], 1e-5), ([2.0, 2.0], 0.0), ([1.0, INF], 1e-5), ([1.0, NAN], 1e-5), ([1.0, 3.0], 0.5)])
def test_layer_norm_special_values(request, data, eps):
    def run(lib):
        return lib.nn.functional.layer_norm(make(lib, data, (2,), "float32", False), (2,), eps=eps)

    check(request, "layer_norm.special", {"data": repr(data), "eps": eps}, lambda: run(torch), lambda: run(rustorch), **limits("float32"))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("value,count", [(1000.1, 3), (1000.1, 768), (12345.678, 7), (0.1, 7)])
@pytest.mark.parametrize("eps", [1e-5, 0.0])
def test_layer_norm_of_equal_numbers(dtype, value, count, eps):
    """Rounding errors of the mean must not be scaled up."""
    for lib in (torch, rustorch):
        x = make(lib, [value] * count, (count,), dtype)
        out = lib.nn.functional.layer_norm(x, (count,), eps=eps)
        if eps:
            assert out.tolist() == [0.0] * count
            out.sum().backward()
            assert lib is torch or max(map(abs, x.grad.tolist())) < 1e-3  # PyTorch gives up to 8.
        else:
            assert all(number != number for number in out.tolist())


def test_views(request):
    def run(lib):
        x = make(lib, values(48), (4, 12), "float64")
        view = x.transpose(0, 1)[1:, ::2]
        (lib.nn.functional.gelu(lib.nn.functional.layer_norm(view, (2,))) * view).sum().backward()
        return x.grad

    check(request, "norm.views", {}, lambda: run(torch), lambda: run(rustorch), atol=1e-10, rtol=1e-10)


def test_layers():
    for lib in (torch, rustorch):
        nn = lib.nn
        assert repr(nn.LayerNorm(3)) == "LayerNorm((3,), eps=1e-05, elementwise_affine=True)"
        assert repr(nn.LayerNorm([2, 3], 0.001, False)) == "LayerNorm((2, 3), eps=0.001, elementwise_affine=False)"
        assert repr(nn.GELU()) == "GELU(approximate='none')" and repr(nn.GELU("tanh")) == "GELU(approximate='tanh')"
        layer = nn.LayerNorm((2, 1), dtype=dtype_of(lib, "float64"))
        assert (layer.normalized_shape, layer.eps, layer.elementwise_affine) == ((2, 1), 1e-5, True)
        assert {name: tensor.tolist() for name, tensor in layer.state_dict().items()} == {"weight": [[1], [1]], "bias": [[0], [0]]}
        assert all(parameter.requires_grad for parameter in layer.parameters())
        assert list(nn.LayerNorm(3, bias=False).state_dict()) == ["weight"]
        assert list(nn.LayerNorm(3, elementwise_affine=False).parameters()) == []


def test_errors():
    for lib in (torch, rustorch):
        layer_norm, gelu = lib.nn.functional.layer_norm, lib.nn.functional.gelu
        x, ints = lib.ones(2, 3), lib.ones(2, 3, dtype=dtype_of(lib, "int64"))
        for wrong in (lambda: lib.nn.LayerNorm(2)(x), lambda: lib.nn.LayerNorm(3)(ints), lambda: layer_norm(x, []),
                      lambda: lib.nn.LayerNorm(3, dtype=dtype_of(lib, "float64"))(x), lambda: layer_norm(x, [3], lib.ones(2)),
                      lambda: layer_norm(x, [3], None, lib.ones(1)), lambda: layer_norm(lib.ones(()), [1]), lambda: layer_norm(ints, [3]),
                      lambda: lib.nn.LayerNorm(-1), lambda: gelu(ints), lambda: lib.nn.GELU("x")(x), lambda: gelu(x, approximate="x")):
            with pytest.raises((RuntimeError, ValueError)):
                wrong()
        for wrong in (lambda: layer_norm(x, 3), lambda: lib.nn.LayerNorm(3.5), lambda: gelu(x, "tanh")):
            with pytest.raises(TypeError):
                wrong()


def block(lib, dtype):
    """One GPT block: masked attention with 2 heads, then a small network, each after a LayerNorm."""
    nn, options = lib.nn, {"dtype": dtype_of(lib, dtype)}

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(8, **options), nn.LayerNorm(8, **options)
            self.qkv, self.out = nn.Linear(8, 24, **options), nn.Linear(8, 8, **options)
            self.mlp = nn.Sequential(nn.Linear(8, 32, **options), nn.GELU(), nn.Linear(32, 8, **options))

        def forward(self, x):
            batch, length, width = x.shape
            q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, 2, width // 2).permute(2, 0, 3, 1, 4)
            hidden = lib.tril(lib.ones(length, length)) == 0
            scores = (q @ k.transpose(-2, -1) * (width // 2) ** -0.5).masked_fill(hidden, -INF)
            x = x + self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, width))
            return x + self.mlp(self.norm2(x))

    return Block()


def test_gpt_block(request):
    def run(lib):
        lib.manual_seed(2)
        model = block(lib, "float64")
        x = lib.randn(3, 5, 8, dtype=dtype_of(lib, "float64"))
        optimizer = lib.optim.AdamW(model.parameters(), lr=0.01)
        for _ in range(20):
            optimizer.zero_grad()
            loss = (model(x)[:, :-1] - x[:, 1:]).square().mean()
            loss.backward()
            optimizer.step()
        return lib.cat([flat(lib, model), loss.detach().reshape(1)])

    check(request, "norm.gpt_block", {}, lambda: run(torch), lambda: run(rustorch), atol=1e-8, rtol=1e-8)


def test_later_positions_stay_hidden():
    model = block(rustorch, "float32")
    x = rustorch.randn(1, 5, 8)
    before = model(x)[:, :3].tolist()
    x[:, 3:] = 9.0
    assert model(x)[:, :3].tolist() == before
