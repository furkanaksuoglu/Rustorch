"""Official PyTorch 2.9.1 comparisons for state_dict and load_state_dict."""

import copy
from collections import OrderedDict

import pytest
import rustorch
import rustorch.nn
import rustorch.optim
import torch
from test_autograd_parity import make
from test_nn_parity import dtype_of, flat, network
from test_where_clamp_math_parity import check


def plain(lib, values, shape, dtype="float32"):
    return make(lib, values, shape, dtype, False)


def model(lib):
    result = lib.nn.Module()
    result.last = lib.nn.Linear(2, 1)
    result.weight = lib.nn.Parameter(plain(lib, [1.0, 2.0], (2,)))
    result.same = result.last
    result.layers = lib.nn.Sequential(lib.nn.Linear(1, 1, bias=False), None, lib.nn.ReLU())
    return result


def test_names():
    ours, theirs = (create(lib).state_dict() for lib in (rustorch, torch) for create in [model])
    assert type(ours) is OrderedDict and list(ours) == list(theirs)
    ours, theirs = (network(lib).state_dict() for lib in (rustorch, torch))
    assert list(ours) == list(theirs) and len(ours) > 6
    assert not any(value.requires_grad for value in ours.values())


def test_state_dict_shares_memory_and_deepcopy_does_not():
    for lib in (torch, rustorch):
        net = model(lib)
        state = net.state_dict()
        kept = copy.deepcopy(state)
        state["weight"][0] = 9
        assert net.weight.tolist() == [9, 2] and kept["weight"].tolist() == [1, 2]
        net.weight.square().sum().backward()
        lib.optim.SGD([net.weight], lr=0.5).step()
        assert state["weight"].tolist() == net.weight.tolist() == [0, 0]
        assert kept["weight"].tolist() == [1, 2]
        net.load_state_dict(kept)
        assert state["weight"].tolist() == [1, 2]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_training_continues_from_loaded_weights(request, dtype):
    def run(lib):
        lib.manual_seed(1)
        first, second = network(lib, dtype), network(lib, dtype)
        x = lib.rand(6, 2, dtype=dtype_of(lib, dtype))
        optimizer = lib.optim.SGD(first.parameters(), lr=0.1)
        for step in range(6):
            if step == 3:
                kept = copy.deepcopy(first.state_dict())
            optimizer.zero_grad()
            first(x).square().mean().backward()
            optimizer.step()
        before = list(second.parameters())
        assert tuple(second.load_state_dict(kept)) == ([], [])
        assert all(a is b and a.requires_grad for a, b in zip(before, second.parameters()))
        optimizer = lib.optim.SGD(second.parameters(), lr=0.1)
        for _ in range(3):
            optimizer.zero_grad()
            second(x).square().mean().backward()
            optimizer.step()
        assert flat(lib, first).tolist() == flat(lib, second).tolist()
        return flat(lib, second)

    limit = 1e-12 if dtype == "float64" else 1e-5
    check(request, "nn.Module.load_state_dict", {"dtype": dtype}, lambda: run(torch), lambda: run(rustorch), atol=limit, rtol=limit)


@pytest.mark.parametrize("dtype", ["bool", "int64", "float32", "float64"])
def test_loading_converts_the_dtype_and_views(dtype):
    values = [True, False, True, False] if dtype == "bool" else [1, 2, 3, 4]
    results = []
    for lib in (torch, rustorch):
        layer = lib.nn.Linear(2, 2, bias=False)
        source = plain(lib, values, (2, 2), dtype).transpose(0, 1)
        layer.load_state_dict({"weight": source})
        assert str(layer.weight.dtype).endswith("float32")
        results.append(layer.weight.tolist())
        source[0, 0] = 0
        assert layer.weight.tolist() == results[-1]
    assert results[0] == results[1]


def states(lib):
    weight, bias = plain(lib, [5.0, 6.0], (1, 2)), plain(lib, [7.0], (1,))
    wide = plain(lib, [1.0] * 4, (2, 2))
    return {
        "good": {"weight": weight, "bias": bias},
        "missing": {"weight": weight},
        "empty": {},
        "unexpected": {"weight": weight, "bias": bias, "a": 1, "b.c": 2},
        "size": {"weight": wide, "bias": bias},
        "mixed": {"weight": wide, "x": 1},
        "broadcast": {"weight": plain(lib, [1.0], (1, 1)), "bias": bias},
        "not_a_tensor": {"weight": weight, "bias": [7.0]},
    }


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("name", states(rustorch))
def test_results_and_errors(name, strict):
    outcomes = []
    for lib in (torch, rustorch):
        layer = lib.nn.Linear(2, 1)
        before = flat(lib, layer).tolist()
        try:
            result = layer.load_state_dict(states(lib)[name], strict=strict)
            outcomes.append((result.missing_keys, result.unexpected_keys, layer.weight.tolist() == [[5, 6]]))
        except RuntimeError as error:
            outcomes.append(str(error).replace("torch.Size(", "").replace("]) from", "] from").replace("]).", "].").split("expected")[0])
            assert lib is torch or flat(lib, layer).tolist() == before
    assert outcomes[0] == outcomes[1]


def test_parameters_that_are_views():
    for lib in (torch, rustorch):
        base = plain(lib, list(range(8)), (8,))
        net = lib.nn.Module()
        net.first = lib.nn.Parameter(plain(lib, [0.0], (1,)))
        net.part = lib.nn.Parameter(base[1:3])
        net.turned = lib.nn.Parameter(base[4:].reshape(2, 2).transpose(0, 1))
        net.load_state_dict({
            "first": plain(lib, [9.0], (1,)),
            "part": plain(lib, [10.0, 20.0], (2,)),
            "turned": plain(lib, [1.0, 2.0, 3.0, 4.0], (2, 2)),
        })
        assert net.first.tolist() == [9] and base.tolist() == [0, 10, 20, 3, 1, 3, 2, 4]
        assert net.part.requires_grad


def test_other_errors():
    for lib in (torch, rustorch):
        layer = lib.nn.Linear(2, 1)
        with pytest.raises(TypeError, match="Expected state_dict to be dict-like"):
            layer.load_state_dict([1])
        layer.itself = layer
        with pytest.raises(RecursionError):
            layer.state_dict()
        with pytest.raises(RecursionError):
            layer.load_state_dict({})


def test_deepcopy_of_tensors():
    for lib in (torch, rustorch):
        x = plain(lib, [1.0, 2.0, 3.0, 4.0], (2, 2))
        copied = copy.deepcopy([x, x.transpose(0, 1), x])
        assert copied[0] is copied[2] and copied[1].tolist() == [[1, 3], [2, 4]]
        x[0, 0] = 9
        assert copied[0].tolist() == [[1, 2], [3, 4]]
        for tensor in (make(lib, [1.0], (1,)), lib.nn.Parameter(plain(lib, [1.0], (1,)), False)):
            copied = copy.deepcopy(tensor)
            assert type(copied) is type(tensor) and copied.requires_grad == tensor.requires_grad and copied.is_leaf
        with pytest.raises(RuntimeError, match="created explicitly by the user"):
            copy.deepcopy(make(lib, [1.0], (1,)) * 2)
