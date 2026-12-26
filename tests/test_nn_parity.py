"""Official PyTorch 2.9.1 comparisons for Module, Parameter, Linear, Sequential and activation layers."""

import gc
import threading
from collections import OrderedDict

import pytest
import rustorch
import rustorch.nn
import torch
from test_autograd_parity import make, numbers
from test_where_clamp_math_parity import check


def dtype_of(lib, dtype):
    return getattr(torch, dtype) if lib is torch else dtype


def limits(dtype):
    limit = 1e-14 if dtype == "float64" else 1e-6
    return {"atol": limit, "rtol": limit}


def flat(lib, model):
    return lib.cat([p.detach().reshape(-1) for p in model.parameters()])


def network(lib, dtype="float32"):
    class Block(lib.nn.Module):
        def __init__(self, size, *, scale):
            super().__init__()
            self.inner = lib.nn.Linear(size, size, dtype=dtype_of(lib, dtype))
            self.scale = scale

        def forward(self, x):
            return self.inner(x).tanh() * self.scale

    class Network(lib.nn.Module):
        def __init__(self, size=4):
            super().__init__()
            self.first = lib.nn.Linear(2, size, dtype=dtype_of(lib, dtype))
            self.shift = lib.nn.Parameter(make(lib, [0.5], (1,), dtype, False))
            self.block = Block(size, scale=2)
            self.last = lib.nn.Linear(size, 2, bias=False, dtype=dtype_of(lib, dtype))
            self.shared = self.first
            self.constant = make(lib, [1.0], (1,), dtype)
            self.listed = [lib.nn.Linear(1, 1)]

        def forward(self, x, *, factor=1):
            return self.last(self.block(self.first(x) + self.shift)) * factor

    return Network()


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("size", [(3, 4), (1, 1), (7, 2), (40, 30), (3, 0), (0, 3)])
@pytest.mark.filterwarnings("ignore:Initializing zero-element")
def test_linear_starting_weights(request, size, bias, dtype):
    def run(lib):
        lib.manual_seed(11)
        layer = lib.nn.Linear(*size, bias, dtype=dtype_of(lib, dtype))
        assert layer.weight.requires_grad and (layer.bias is None) == (not bias)
        # The next number shows that both used up the same number of random numbers.
        return lib.cat([flat(lib, layer), lib.rand(1, dtype=dtype_of(lib, dtype))])

    check(request, "nn.linear.weights", {"size": size, "bias": bias}, lambda: run(torch), lambda: run(rustorch), **limits(dtype))


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("shape", [(3,), (5, 3), (0, 3), (2, 5, 3), (2, 2, 2, 3)])
@pytest.mark.parametrize("result", ["value", "input", "weight"])
def test_linear_forward(request, shape, bias, result):
    def run(lib):
        lib.manual_seed(3)
        layer = lib.nn.Linear(3, 2, bias)
        # No zeros: the sign of a zero gradient differs between PyTorch's Linux and macOS builds.
        x = make(lib, [value + 0.1 for value in numbers(shape, 1)], shape)
        out = layer(x)
        if result == "value":
            return out.detach()
        out.square().sum().backward()
        return x.grad if result == "input" else layer.weight.grad

    check(request, f"nn.linear.{result}", {"shape": shape, "bias": bias}, lambda: run(torch), lambda: run(rustorch), atol=5e-6, rtol=5e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("size", [(5, 3), (1, 1), (7, 5), (3, 0), (0, 3)])
def test_embedding_starting_weights(request, size, dtype):
    def run(lib):
        lib.manual_seed(11)
        layer = lib.nn.Embedding(*size, dtype=dtype_of(lib, dtype))
        assert layer.weight.requires_grad and (layer.num_embeddings, layer.embedding_dim) == size
        assert repr(layer) == f"Embedding{size}"
        return lib.cat([flat(lib, layer), lib.rand(1, dtype=dtype_of(lib, dtype))])

    limit = 5e-6 if dtype == "float32" else 1e-14  # As in test_random_parity.py: randn rounds differently on x86.
    check(request, "nn.embedding.weights", {"size": size}, lambda: run(torch), lambda: run(rustorch), atol=limit, rtol=limit)


@pytest.mark.parametrize("positions,shape", [([1, 4, 1, 0], (2, 2)), ([2], ()), ([], (2, 0)), ([3], (1, 1, 1))])
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_embedding_lookup(request, positions, shape, result):
    def run(lib):
        weight = make(lib, numbers((5, 3), 1), (5, 3))
        out = lib.nn.functional.embedding(make(lib, positions, shape, "int64", False), weight)
        if result == "value":
            return out.detach()
        (out * (out + 1)).sum().backward()
        return weight.grad

    check(request, f"nn.embedding.{result}", {"positions": positions, "shape": shape}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("positions,shape,dtype,weight", [
    ([5], (1,), "int64", (5, 3)), ([-1], (1,), "int64", (5, 3)), ([5], (), "int64", (5, 3)), ([-1], (), "int64", (5, 3)),
    ([0], (1,), "int64", (0, 3)), ([1.0], (1,), "float32", (5, 3)), ([True], (1,), "bool", (5, 3)),
    ([1], (1,), "int64", (5,)), ([1], (1,), "int64", (5, 3, 1))])
def test_embedding_errors(positions, shape, dtype, weight):
    for lib in (torch, rustorch):
        with pytest.raises((RuntimeError, IndexError, ValueError)):
            lib.nn.functional.embedding(make(lib, positions, shape, dtype, False), lib.ones(*weight))


def test_embedding_returns_a_copy():
    for lib in (torch, rustorch):
        layer = lib.nn.Embedding(3, 2)
        before = layer.weight.tolist()
        with lib.no_grad():
            for shape in ((), (1,)):
                row = layer(make(lib, [1], shape, "int64", False))
                row += 1
        assert layer.weight.tolist() == before


def test_embedding_state_dict():
    for lib in (torch, rustorch):
        first, second = lib.nn.Embedding(3, 2), lib.nn.Embedding(3, 2)
        assert list(first.state_dict()) == ["weight"]
        second.load_state_dict(first.state_dict())
        positions = make(lib, [2, 0], (2,), "int64", False)
        assert first(positions).tolist() == second(positions).tolist()


def test_next_letter_model(request):
    """Embeddings of letters and positions, trained like the start of a GPT."""
    def run(lib):
        lib.manual_seed(5)
        letters, places, head = lib.nn.Embedding(7, 16), lib.nn.Embedding(4, 16), lib.nn.Linear(16, 7)
        text = make(lib, [(i * i + 1) % 7 for i in range(33)], (33,), "int64", False)
        x, y = text[:32].reshape(8, 4), text[1:]
        optimizer = lib.optim.AdamW([*letters.parameters(), *places.parameters(), *head.parameters()], lr=0.05)
        for _ in range(30):
            optimizer.zero_grad()
            loss = lib.nn.functional.cross_entropy(head(letters(x) + places(lib.arange(4))).view(32, 7), y)
            loss.backward()
            optimizer.step()
        assert loss.item() < 0.7
        return loss.detach()

    check(request, "nn.next_letter", {}, lambda: run(torch), lambda: run(rustorch), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("name,lr", [("SGD", 0.5), ("Adam", 0.05)])
def test_model_training(request, name, lr):
    def run(lib):
        lib.manual_seed(0)
        model = network(lib, "float64")
        x = lib.randn(32, 2, dtype=dtype_of(lib, "float64"))
        y = (x[:, 0] * x[:, 1] > 0).to(dtype_of(lib, "int64"))
        optimizer = getattr(lib.optim, name)(model.parameters(), lr=lr)
        first = lib.nn.functional.cross_entropy(model(x), y).detach()
        for _ in range(100):
            optimizer.zero_grad()
            loss = lib.nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        assert loss < first * 0.8
        return flat(lib, model)

    check(request, f"train.module.{name}", {"steps": 100}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)


def test_module_structure():
    names, texts = [], []
    for lib in (torch, rustorch):
        model = network(lib)
        names.append([name for name, _ in model.named_parameters()])
        texts.append(repr(model))
        assert [id(p) for p in model.parameters()] == [id(p) for _, p in model.named_parameters()]
        assert next(model.parameters()) is model.shift
        assert model.first is model.shared and model.block.scale == 2
        assert model.training and model.eval() is model
        assert not model.training and not model.block.inner.training
        assert model.train().block.inner.training
        x = make(lib, [1.0, 2.0], (2,))
        model(x, factor=2).sum().backward()
        assert model.shift.grad is not None
        model.zero_grad()
        assert all(p.grad is None for p in model.parameters())
    assert names[0] == names[1] == ["shift", "first.weight", "first.bias", "block.inner.weight", "block.inner.bias", "last.weight"]
    assert texts[0] == texts[1]


def test_module_attributes():
    for lib in (torch, rustorch):
        def count(model):
            return len(list(model.parameters()))

        model = network(lib)
        assert count(model) == 6
        with pytest.raises(TypeError, match="cannot assign"):
            model.shift = make(lib, [1.0], (1,))
        with pytest.raises(TypeError, match="cannot assign"):
            model.last = 3
        model.shift = lib.nn.Parameter(make(lib, [1.0], (1,), requires_grad=False))
        model.last = lib.nn.Linear(4, 1)
        assert count(model) == 7
        model.last.bias = None
        assert count(model) == 6 and model.last.bias is None and "bias=False" in repr(model.last)
        del model.last
        assert count(model) == 5 and not hasattr(model, "last")
        model.scale = 1
        model.scale = lib.nn.Parameter(make(lib, [1.0], (1,), requires_grad=False))
        assert count(model) == 6 and model.scale.requires_grad
        del model.constant
        for name in ("constant", "missing"):
            with pytest.raises(AttributeError, match=name):
                getattr(model, name)
            with pytest.raises(AttributeError):
                delattr(model, name)
        layer = lib.nn.Linear(1, 1)
        layer.note = "plain"
        assert layer.note == "plain" and (layer.in_features, layer.out_features) == (1, 1)
        with pytest.raises(NotImplementedError, match="forward"):
            lib.nn.Module()(1)


def test_overridden_methods():
    for lib in (torch, rustorch):
        class Frozen(lib.nn.Module):
            def __init__(self, extra="k=3"):
                super().__init__()
                self.inner = lib.nn.Linear(1, 1)
                self.extra = extra

            def train(self, mode=True):
                return super().train(False)

            def extra_repr(self):
                return self.extra

        model = lib.nn.Module()
        model.frozen, model.free = Frozen(), lib.nn.Linear(1, 1)
        assert model.train() is model
        assert [m.training for m in (model, model.frozen, model.frozen.inner, model.free)] == [True, False, False, True]
        inner = "(inner): Linear(in_features=1, out_features=1, bias=True)"
        assert repr(model.frozen) == f"Frozen(\n  k=3\n  {inner}\n)"
        model.frozen.extra = "a\nb"
        assert repr(model.frozen) == f"Frozen(\n  a\n  b\n  {inner}\n)"
        del model.frozen.inner
        assert repr(model.frozen) == "Frozen(\n  a\n  b\n)"
        model.frozen.extra = "k=3"
        assert repr(model.frozen) == "Frozen(k=3)"


def test_class_attributes_do_not_hide_parameters():
    for lib in (torch, rustorch):
        class Hidden(lib.nn.Module):
            weight = None

            @property
            def scale(self):
                return 1

        for name in ("weight", "scale"):
            with pytest.raises(KeyError, match="already exists"):
                setattr(Hidden(), name, lib.nn.Parameter(make(lib, [1.0], (1,), requires_grad=False)))


def test_parameter():
    for lib in (torch, rustorch):
        data = make(lib, [1.0, 2.0], (2,), requires_grad=False)
        parameter = lib.nn.Parameter(data)
        assert isinstance(parameter, type(data)) and parameter.requires_grad and parameter.is_leaf
        assert not data.requires_grad and not lib.nn.Parameter(data, requires_grad=False).requires_grad
        assert not isinstance(parameter * 2, lib.nn.Parameter)
        assert repr(parameter).startswith("Parameter containing:\n")
        with lib.no_grad():
            same = parameter
            parameter += 1
        assert parameter is same
        assert data[0] == 2
        with pytest.raises((RuntimeError, ValueError)):
            lib.nn.Parameter(make(lib, [1], (1,), "int64", False))


@pytest.mark.parametrize("shape,dtype", [((), "float32"), ((2, 4), "float32"), ((2, 3), "int64")])
def test_linear_errors(shape, dtype):
    for lib in (torch, rustorch):
        x = make(lib, [1] * torch.Size(shape).numel(), shape, dtype, False)
        with pytest.raises((RuntimeError, ValueError)):
            lib.nn.Linear(3, 2)(x)


def test_reference_cycles_are_freed():
    class Plain(rustorch.nn.Module):
        pass

    for create, count in ((lambda: network(rustorch), 6), (Plain, 0), (rustorch.nn.Module, 0), (lambda: rustorch.nn.Linear(1, 1), 2)):
        module = create()
        module.itself = module
        module.listed = [module]
        module.function = lambda module=module: module
        assert len(list(module.parameters())) == count
        with pytest.raises(RecursionError):
            module.train()
        with pytest.raises(RecursionError):
            repr(module)
        freed = []
        module.token = Token(freed)
        del module
        gc.collect()
        assert freed == [True]


class Token:
    """Records when it is freed; modules without a `__dict__` have no weak references."""

    def __init__(self, freed):
        self.freed = freed

    def __del__(self):
        self.freed.append(True)


def test_deep_nesting_raises_instead_of_overflowing_the_stack():
    class Nested(rustorch.nn.Module):
        def forward(self, x):
            return self.child(x) if hasattr(self, "child") else x

        def train(self, mode=True):
            return super().train(mode)

        def __repr__(self):
            return super().__repr__()

    def nest(count):
        root = last = Nested()
        for _ in range(count - 1):
            last.child = Nested()
            last = last.child
        return root

    class Loop(rustorch.nn.Module):
        def train(self, mode=True):
            return self.eval()

    results = []

    def run():
        with pytest.raises(RecursionError):
            Loop().eval()
        for count in (200, 201, 200):
            model = nest(count)
            for action in (lambda: model(1), model.train, lambda: repr(model)):
                try:
                    action()
                    results.append("ok")
                except RecursionError:
                    results.append("error")

    # Windows gives the main thread of Python about 2 MB, so 1 MB has a margin.
    previous = threading.stack_size(1024 * 1024)
    try:
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous)
    assert results == ["ok"] * 3 + ["error"] * 3 + ["ok"] * 3


def test_repr_that_changes_the_parent():
    class Child(rustorch.nn.Module):
        def __repr__(self):
            self.parents[0].added = rustorch.nn.Module()
            return "Child"

    parent = rustorch.nn.Module()
    parent.child = Child()
    parent.child.parents = [parent]
    assert repr(parent) == "Module(\n  (child): Child\n)"


def test_plain_attributes_of_a_layer():
    for lib in (torch, rustorch):
        layer = lib.nn.Linear(1, 1)
        layer.note = lib.nn.Linear(1, 1)
        with pytest.raises(TypeError):
            layer.note = 1
        layer.other = 1
        layer.other = lib.nn.Linear(1, 1)
        assert len(list(layer.parameters())) == 6
        layer.last = 2
        del layer.last
        with pytest.raises(AttributeError):
            del layer.last
        layer.training = False
        assert not layer.training


ACTIVATIONS = [("ReLU", ()), ("Sigmoid", ()), ("Tanh", ()), ("Softmax", (1,)), ("Softmax", (-2,)), ("LogSoftmax", (1,)), ("LogSoftmax", (0,))]


@pytest.mark.parametrize("name,args", ACTIVATIONS)
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_activation_layers(request, name, args, result):
    def run(lib):
        x = make(lib, [value + 0.1 for value in numbers((4, 3), 1)], (4, 3), "float64")
        out = getattr(lib.nn, name)(*args)(x)
        if result == "value":
            return out.detach()
        out.square().sum().backward()
        return x.grad

    check(request, f"nn.{name}", {"args": args, "result": result}, lambda: run(torch), lambda: run(rustorch), **limits("float64"))


@pytest.mark.parametrize("name,args", ACTIVATIONS)
def test_activation_layer_repr(name, args):
    layers = [getattr(lib.nn, name)(*args) for lib in (torch, rustorch)]
    assert repr(layers[0]) == repr(layers[1])
    assert all(isinstance(layer, lib.nn.Module) and not list(layer.parameters()) for layer, lib in zip(layers, (torch, rustorch)))


def test_relu_arguments():
    for lib in (torch, rustorch):
        assert lib.nn.ReLU(False).inplace is False
        with pytest.raises(TypeError):
            lib.nn.Tanh(1)
        layer = lib.nn.ReLU(inplace=True)
        assert layer.inplace is True and repr(layer) == "ReLU(inplace=True)"
        assert layer(lib.tensor([-1.0, 2.0])).tolist() == [0.0, 2.0]


def layers(lib):
    return lib.nn.Linear(2, 16), lib.nn.Tanh(), lib.nn.Linear(16, 2)


def sequential(lib, kind):
    if kind == "plain":
        return lib.nn.Sequential(*layers(lib))
    if kind == "named":
        return lib.nn.Sequential(OrderedDict(zip(("first", "act", "last"), layers(lib))))
    if kind == "appended":
        first, act, last = layers(lib)
        model = lib.nn.Sequential(first)
        assert model.append(act).append(last) is model
        return model

    class Block(lib.nn.Sequential):
        def __init__(self, count, *, scale):
            super().__init__(*layers(lib))
            self.scale = scale
            assert len(self) == count

        def forward(self, x):
            return super().forward(x) * self.scale

    if kind == "subclass":
        return Block(3, scale=2)

    class Same(lib.nn.Sequential):
        pass

    assert kind == "nested"
    return Same(Same(*layers(lib)), lib.nn.ReLU(), lib.nn.Sequential(), Same(lib.nn.Linear(2, 2)))


KINDS = ["plain", "named", "appended", "subclass", "nested"]


@pytest.mark.parametrize("kind", KINDS)
def test_sequential_training(request, kind):
    def run(lib):
        lib.manual_seed(5)
        model = sequential(lib, kind)
        x = lib.randn(8, 2)
        optimizer = lib.optim.SGD(model.parameters(), lr=0.1)
        for _ in range(5):
            optimizer.zero_grad()
            model(x).square().mean().backward()
            optimizer.step()
        return lib.cat([flat(lib, model), model(x).detach().reshape(-1)])

    check(request, "nn.Sequential", {"kind": kind}, lambda: run(torch), lambda: run(rustorch), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_sequential_structure(kind):
    def describe(lib):
        model = sequential(lib, kind)
        assert model.eval() is model
        found = [repr(model), len(model), bool(model), [n for n, _ in model.named_parameters()], [m.training for m in model]]
        for part in (slice(1, None), slice(None, None, -1), slice(-2, -1), slice(9, 9)):
            if kind != "subclass":
                assert type(model[part]) is type(model)
                found.append(repr(model[part]))
        items = list(model)
        assert all(model[i] is item and model[i - len(items)] is item for i, item in enumerate(items))
        return found

    assert describe(rustorch) == describe(torch)


def test_sequential_shares_and_replaces_layers():
    for lib in (torch, rustorch):
        act = lib.nn.ReLU()
        model = lib.nn.Sequential(lib.nn.Linear(1, 1), act, lib.nn.Linear(1, 1), act)
        assert len(model) == 4
        assert model[:1][0] is model[0]
        model[-2] = new = lib.nn.Linear(1, 5)
        assert model[2] is new and [n for n, _ in model.named_parameters()] == ["0.weight", "0.bias", "2.weight", "2.bias"]
        model.extra = lib.nn.Tanh()
        assert len(model) == 5 and model[4] is model.extra


def test_none_keeps_its_place_in_a_sequential():
    for lib in (torch, rustorch):
        model = lib.nn.Sequential(lib.nn.ReLU(), lib.nn.Sigmoid(), None)
        model[0] = None
        assert len(model) == 3 and model[0] is None and list(model)[2] is None
        with pytest.raises(TypeError, match="not callable"):
            model(make(lib, [1.0], (1,)))
        model.append(lib.nn.Tanh())
        assert repr(model) == "Sequential(\n  (0): None\n  (1): Sigmoid()\n  (2): None\n  (3): Tanh()\n)"
        model.eval()
        assert not model[1].training
        model[0] = model[2] = lib.nn.ReLU()
        model[2] = lib.nn.Sigmoid()
        assert model(make(lib, [1.0], (1,))) is not None


def test_empty_sequential():
    for lib in (torch, rustorch):
        x = make(lib, [1.0], (1,))
        model = lib.nn.Sequential()
        assert model(x) is x and repr(model) == "Sequential()" and not model


@pytest.mark.parametrize("error,action", [
    (TypeError, lambda nn, layer: nn.Sequential(1)),
    (TypeError, lambda nn, layer: nn.Sequential({"a": layer})),
    (TypeError, lambda nn, layer: nn.Sequential([layer])),
    (TypeError, lambda nn, layer: nn.Sequential(layer, a=1)),
    (TypeError, lambda nn, layer: nn.Sequential(OrderedDict([(1, layer)]))),
    (KeyError, lambda nn, layer: nn.Sequential(OrderedDict([("a.b", layer)]))),
    (KeyError, lambda nn, layer: nn.Sequential(OrderedDict([("", layer)]))),
    (KeyError, lambda nn, layer: nn.Sequential(OrderedDict([("forward", layer)]))),
    (TypeError, lambda nn, layer: nn.Sequential().append(1)),
    (TypeError, lambda nn, layer: nn.Sequential(layer)["0"]),
    (IndexError, lambda nn, layer: nn.Sequential(layer)[1]),
    (IndexError, lambda nn, layer: nn.Sequential(layer)[-2]),
    (IndexError, lambda nn, layer: nn.Sequential().__setitem__(0, layer)),
    (TypeError, lambda nn, layer: nn.Sequential(layer).__setitem__(0, 1)),
    (TypeError, lambda nn, layer: nn.Sequential(layer)(1, 2)),
])
def test_sequential_errors(error, action):
    for lib in (torch, rustorch):
        with pytest.raises(error):
            action(lib.nn, lib.nn.Linear(1, 1))


def test_sequential_reference_cycles_are_freed():
    class Block(rustorch.nn.Sequential):
        pass

    for create in (rustorch.nn.Sequential, Block, rustorch.nn.ReLU, lambda: rustorch.nn.Softmax(0)):
        module = create()
        module.itself = module
        freed = []
        module.token = Token(freed)
        del module
        gc.collect()
        assert freed == [True]
