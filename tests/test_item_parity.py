"""Official PyTorch 2.9.1 comparisons for item, tolist, float(), int() and formatting."""

import math

import numpy as np
import pytest
import rustorch
import rustorch.nn
import rustorch.optim
import torch
from test_autograd_parity import make

VALUES = [(True, "bool"), (False, "bool"), (3, "int64"), (-(2**63), "int64"), (2**63 - 1, "int64")] + [
    (value, dtype)
    for value in (0.1, -2.7, -0.0, 1e30, 1e-45, math.nan, math.inf, -math.inf)
    for dtype in ("float32", "float64")
]
READS = {
    "item": lambda t: t.item(),
    "tolist": lambda t: t.tolist(),
    "float": float,
    "int": int,
    "bool": bool,
    "format": lambda t: f"{t}",
    "format_float": lambda t: f"{t:.3f}",
    "format_wide": lambda t: format(t, ">12"),
    "format_int": lambda t: f"{t:d}",
}


def outcome(read, tensor):
    try:
        result = read(tensor)
        return type(result), repr(result)
    except (TypeError, ValueError, OverflowError) as error:
        return type(error), str(error)


def plain(lib, values, shape, dtype):
    return make(lib, values, shape, dtype, False)


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("value,dtype", VALUES)
def test_one_number(read, value, dtype):
    results = [outcome(READS[read], plain(lib, [value], (), dtype)) for lib in (rustorch, torch)]
    assert results[0] == results[1]


@pytest.mark.parametrize("read", ["item", "tolist", "float", "int", "format_float"])
@pytest.mark.parametrize("shape", [(1,), (1, 1, 1)])
def test_one_element(read, shape):
    ours, theirs = (outcome(READS[read], plain(lib, [2.5], shape, "float32")) for lib in (rustorch, torch))
    assert ours == theirs or read == "format_float" and ours[0] is theirs[0] is TypeError


@pytest.mark.parametrize("shape", [(0,), (2,), (2, 3)])
def test_other_sizes(shape):
    count = math.prod(shape)
    for lib in (torch, rustorch):
        tensor = plain(lib, [1.0] * count, shape, "float32")
        with pytest.raises((RuntimeError, ValueError), match=f"a Tensor with {count} elements cannot be converted to Scalar"):
            tensor.item()
        for convert in (float, int):
            with pytest.raises(ValueError, match="only one element tensors can be converted to Python scalars"):
                convert(tensor)


@pytest.mark.parametrize("dtype", ["bool", "int64", "float32", "float64"])
@pytest.mark.parametrize("shape", [(), (4,), (2, 3), (2, 1, 3), (0,), (2, 0), (0, 2), (2, 0, 3), (1, 1)])
def test_tolist(shape, dtype):
    values = [index % 2 == 0 if dtype == "bool" else index - 2 for index in range(math.prod(shape))]
    ours, theirs = (plain(lib, values, shape, dtype) for lib in (rustorch, torch))
    assert repr(ours.tolist()) == repr(theirs.tolist())
    if len(shape) > 1:
        assert repr(ours.transpose(0, 1).tolist()) == repr(theirs.transpose(0, 1).tolist())


def test_views_and_gradients():
    for lib in (torch, rustorch):
        x = make(lib, [1.0, 2.0, 3.0, 4.0], (2, 2))
        assert x[1, 0].item() == 3.0 and x[:, 1].tolist() == [2.0, 4.0]
        loss = x.square().sum()
        assert loss.item() == 30.0 and f"{loss:.2f}" == "30.00"
        loss.backward()
        assert x.grad.tolist() == [[2.0, 4.0], [6.0, 8.0]]


def test_format_of_a_parameter():
    for lib in (torch, rustorch):
        parameter = lib.nn.Parameter(plain(lib, [1.5], (), "float32"))
        assert parameter.item() == 1.5 and f"{parameter}" == str(parameter)
        with pytest.raises(TypeError):
            f"{parameter:.2f}"


@pytest.mark.parametrize("dtype", ["bool", "int64", "float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (1, 1), (2, 3), (0,), (2, 0)])
@pytest.mark.parametrize("target", [None, np.float32, np.int64])
@pytest.mark.filterwarnings("ignore:__array__ implementation:DeprecationWarning")  # From PyTorch.
def test_numpy_conversion(shape, dtype, target):
    values = [True if dtype == "bool" else 1] * math.prod(shape)
    arrays = [np.array(plain(lib, values, shape, dtype), dtype=target) for lib in (rustorch, torch)]
    assert arrays[0].dtype == arrays[1].dtype and arrays[0].shape == arrays[1].shape
    assert np.array_equal(*arrays)
    rows = [np.array([plain(lib, values, shape, dtype)] * 2, dtype=target) for lib in (rustorch, torch)]
    assert rows[0].dtype == rows[1].dtype and rows[0].shape == rows[1].shape


def test_numpy_conversion_copies_views():
    x = plain(rustorch, [1.0, 2.0, 3.0, 4.0], (2, 2), "float32")
    array = np.asarray(x.transpose(0, 1))
    array[0, 0] = 9
    assert array.tolist() == [[9.0, 3.0], [2.0, 4.0]] and x.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    for lib in (torch, rustorch):
        with pytest.raises(RuntimeError, match="requires grad"):
            np.array(make(lib, [1.0], (1,)))


@pytest.mark.parametrize("name,options", [
    ("SGD", ["lr", "momentum", "dampening", "weight_decay"]),
    ("Adam", ["lr", "eps", "weight_decay"]),
    ("AdamW", ["lr", "eps", "weight_decay"]),
])
def test_optimizer_settings_are_not_tensors(name, options):
    x, half = make(rustorch, [1.0], (1,)), plain(rustorch, [0.5], (), "float32")
    create = getattr(rustorch.optim, name)
    for option in options:
        with pytest.raises(TypeError, match="not Tensor"):
            create([x], **{option: half})
    if name != "SGD":
        with pytest.raises(TypeError, match="not Tensor"):
            create([x], betas=(half, 0.9))
    with pytest.raises(TypeError, match="not Tensor"):
        create([x]).lr = half
