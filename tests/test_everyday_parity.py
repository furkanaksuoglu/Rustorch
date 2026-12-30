"""The names that PyTorch users type every day, run by Rustorch and by official PyTorch 2.9.1.

They compare directly, because the size of the recorded evidence in CI is limited.
"""

import copy
import io
import math

import numpy
import pytest
import rustorch
import torch
from test_batch_norm_parity import compare, make_resnet
from test_autograd_parity import make

LIBRARIES = (torch, rustorch)
DATA = [0.5, -1.25, 2.0, 0.0, 3.5, -0.75, 1.5, -2.5, 0.25, 4.0, -3.0, 1.0]


def flat(value, lib):
    """Tensors, numbers and sequences as a list of tensors."""
    if isinstance(value, lib.Tensor):
        return [value.detach()]
    if isinstance(value, (tuple, list)) and not isinstance(value, lib.Size):
        return [tensor for item in value for tensor in flat(item, lib)]
    return [lib.tensor(value)] if isinstance(value, (bool, int, float)) else [lib.tensor(list(value))]


def both(run, limit=1e-6, gradient=True, shape=(3, 4), data=DATA):
    results = []
    for lib in LIBRARIES:
        x = make(lib, data, shape, "float64", gradient)
        out = flat(run(lib, x), lib)
        result = list(out)
        if gradient:
            out = run(lib, x)
            out = out[0] if isinstance(out, (tuple, list)) else out
            (out * out * 0.5 + out).sum().backward()
            result.append(x.grad)
        results.append(result)
    compare(results, limit)


SMOOTH = {
    "max_dim": lambda lib, x: x.max(1), "min_dim": lambda lib, x: lib.min(x, 0, keepdim=True), "max": lambda lib, x: x.max(), "min": lambda lib, x: lib.min(x),
    "max_other": lambda lib, x: lib.max(x, x * 0 + 1), "pow2": lambda lib, x: x**2, "pow3": lambda lib, x: x.pow(3), "pow4": lambda lib, x: lib.pow(x, 4),
    "pow_half": lambda lib, x: (x * x + 1) ** 0.5, "pow_float": lambda lib, x: (x * x + 1) ** 1.7, "pow_negative": lambda lib, x: (x * x + 1) ** -2,
    "pow0": lambda lib, x: x**0, "pow1": lambda lib, x: x**1, "rpow": lambda lib, x: 2**x, "pow_tensor": lambda lib, x: (x * x + 1) ** (x / 2),
    "var": lambda lib, x: x.var(), "std": lambda lib, x: x.std(), "var_dim": lambda lib, x: x.var(1), "std_dim": lambda lib, x: lib.std(x, 0, keepdim=True),
    "var_biased": lambda lib, x: x.var(1, unbiased=False), "std_correction": lambda lib, x: x.std((0, 1), correction=2),
    "expand": lambda lib, x: x.unsqueeze(0).expand(2, -1, 4), "expand_as": lambda lib, x: x[:1].expand_as(x), "repeat": lambda lib, x: x.repeat(2, 1, 3),
    "gather": lambda lib, x: x.gather(1, lib.tensor([[0, 0], [3, 1], [2, 2]])), "sort": lambda lib, x: x.sort(1), "sort_down": lambda lib, x: lib.sort(x, 0, True),
    "topk": lambda lib, x: x.topk(2, 1), "topk_smallest": lambda lib, x: lib.topk(x, 2, largest=False), "norm": lambda lib, x: x.norm(), "norm1": lambda lib, x: x.norm(1, 1),
    "split": lambda lib, x: x.split(2, 1)[1], "split_sizes": lambda lib, x: lib.split(x, [1, 2]), "chunk": lambda lib, x: x.chunk(3, -1)[1],
    "sin": lambda lib, x: x.sin(), "cos": lambda lib, x: lib.cos(x), "floor": lambda lib, x: x.floor(), "ceil": lambda lib, x: x.ceil(), "round": lambda lib, x: lib.round(x),
    "softmax": lambda lib, x: lib.softmax(x, dim=1), "log_softmax": lambda lib, x: x.log_softmax(-1), "flatten": lambda lib, x: lib.flatten(x), "reciprocal": lambda lib, x: (x * x + 1).reciprocal(),
    "clip": lambda lib, x: x.clip(-1, 1), "bmm": lambda lib, x: lib.bmm(x.unsqueeze(0), x.t().unsqueeze(0)), "mm": lambda lib, x: x.mm(x.t()), "abs": lambda lib, x: lib.abs(x),
    "relu": lambda lib, x: lib.relu(x), "f_relu": lambda lib, x: lib.nn.functional.relu(x, inplace=False), "f_softmax": lambda lib, x: lib.nn.functional.softmax(x, dim=0),
    "leaky_relu": lambda lib, x: lib.nn.functional.leaky_relu(x, 0.2), "elu": lambda lib, x: lib.nn.functional.elu(x, 0.7), "silu": lambda lib, x: lib.nn.functional.silu(x),
    "relu6": lambda lib, x: lib.nn.functional.relu6(x * 3), "hardtanh": lambda lib, x: lib.nn.functional.hardtanh(x), "hardsigmoid": lambda lib, x: lib.nn.functional.hardsigmoid(x),
    "hardswish": lambda lib, x: lib.nn.functional.hardswish(x), "softplus": lambda lib, x: lib.nn.functional.softplus(x, 2.0, 5.0), "normalize": lambda lib, x: lib.nn.functional.normalize(x),
    "pad": lambda lib, x: lib.nn.functional.pad(x, (1, 2)), "pad_both": lambda lib, x: lib.nn.functional.pad(x, (1, 0, 2, 1), value=3.0), "pad_crop": lambda lib, x: lib.nn.functional.pad(x, (-1, 1)),
}


@pytest.mark.parametrize("name", SMOOTH)
def test_operations(name):
    both(SMOOTH[name])


def test_derivatives_at_special_points():
    both(lambda lib, x: x**2.5, data=[0.0, 1.0, 4.0], shape=(3,))
    both(lambda lib, x: x**0.5, data=[1.0, 4.0], shape=(2,))
    both(lambda lib, x: x.std(1), data=[1.0, 1.0, 2.0, 5.0], shape=(2, 2))
    both(lambda lib, x: x.max(0), data=[2.0, 2.0, 1.0], shape=(3,))
    both(lambda lib, x: lib.nn.functional.elu(x), data=[-800.0, 800.0], shape=(2,))


CONSTANT = {
    "size": lambda lib, x: [x.size(), x.size(0), x.size(-1), x.dim(), x.nelement(), x.shape.numel()], "all": lambda lib, x: [(x > -9).all(), (x > 0).all(1), lib.all(x > 0, 0)],
    "any": lambda lib, x: [(x > 9).any(), (x > 3).any(dim=1), lib.any(x > 0, 0, True)], "isnan": lambda lib, x: [(x / x).isnan(), lib.isinf(1 / x), lib.isfinite(1 / x)],
    "logical": lambda lib, x: [x.logical_not(), lib.logical_and(x, x > 0), lib.logical_or(x, x > 0)], "conversions": lambda lib, x: [x.float(), x.long(), x.bool(), x.double()],
    "to": lambda lib, x: [x.to(lib.float32), x.to("cpu"), x.to("cpu", lib.int64), x.to(lib.device("cpu")), x.to(dtype=lib.float32, device="cpu"), x.to(x), x.type_as(lib.ones(1))],
    "powers_of_ints": lambda lib, x: [x.long() ** 2, x.long() ** 5, 3 ** x.abs().long(), x.long() ** 0.5 * 0, lib.tensor([3, -3, 1, -1]) ** 62],
    "tensor": lambda lib, x: [lib.tensor([[1, 2], [3, 4]]), lib.tensor(1.5), lib.tensor([True, False]), lib.tensor([1, 2.5]), lib.tensor([1, 2], dtype=lib.float64), lib.tensor([]), lib.tensor([[]])],
    "tensor_of": lambda lib, x: [lib.tensor(numpy.arange(6.0).reshape(2, 3)), lib.from_numpy(numpy.array([[1, 2]])), lib.as_tensor([1.0]), lib.tensor(numpy.float32(2.5)), lib.Tensor([[1, 2], [3, 4]])],
    "new": lambda lib, x: [lib.eye(3), lib.eye(2, 3), lib.linspace(0, 1, 5), lib.linspace(3, -2, 7), lib.linspace(1, 2, 1), lib.full((2, 2), 1.5), lib.full((2,), 7), lib.zeros((2, 3)), lib.arange(5)],
    "like": lambda lib, x: [lib.zeros_like(x), lib.ones_like(x), lib.full_like(x, 3.0), x.new_zeros(2, 3), x.new_ones(2), x.new_tensor([1, 2]), lib.ones_like(x, dtype=lib.int64)],
    "close": lambda lib, x: [lib.allclose(x, x + 1e-9), lib.allclose(x, x + 1), lib.equal(x, x), lib.equal(x, x[0]), lib.isclose(x, x + 1e-6)],
    "one_hot": lambda lib, x: [lib.nn.functional.one_hot(lib.tensor([0, 2, 1])), lib.nn.functional.one_hot(lib.tensor([[0], [1]]), 4)],
    "argsort": lambda lib, x: [x.argsort(1), lib.argsort(x, 0, True), x.sort().indices, x.max(1).values, x.max(1).indices], "accuracy": lambda lib, x: ((x.max(1)[1] == lib.tensor([0, 1, 2])).float().mean()),
    "in_place": lambda lib, x: [x.clone().add_(1), x.clone().sub_(2, alpha=3), x.clone().mul_(2), x.clone().div_(4), x.clone().zero_(), x.clone().fill_(3), x.clone().clamp_(0, 1), x.clone().copy_(x[0])],
    "sort_nan": lambda lib, x: [lib.tensor([2.0, float("nan"), 1.0]).sort().values, lib.tensor([2.0, float("nan"), 1.0]).sort(descending=True)[0]],
}


@pytest.mark.parametrize("name", CONSTANT)
def test_values(name):
    both(CONSTANT[name], gradient=False)


LOSSES = {
    "CrossEntropyLoss": [{}, {"reduction": "sum"}, {"reduction": "none"}, {"label_smoothing": 0.1}, {"weight": [0.5, 1.0, 2.0, 0.1]}, {"weight": [0.5, 1.0, 2.0, 0.1], "label_smoothing": 0.2, "ignore_index": 1}],
    "NLLLoss": [{}, {"reduction": "none"}, {"weight": [0.5, 1.0, 2.0, 0.1]}], "MSELoss": [{}, {"reduction": "sum"}], "L1Loss": [{}, {"reduction": "none"}], "HuberLoss": [{}, {"delta": 0.5}],
    "SmoothL1Loss": [{}, {"beta": 0.5}, {"beta": 0.0}], "BCELoss": [{}, {"reduction": "sum"}], "BCEWithLogitsLoss": [{}, {"pos_weight": [2.0]}, {"reduction": "none"}],
}


@pytest.mark.parametrize("name, options", [(name, options) for name, all_options in LOSSES.items() for options in all_options])
def test_losses(name, options):
    def run(lib, x):
        settings = {key: lib.tensor(value, dtype=lib.float64) if isinstance(value, list) else value for key, value in options.items()}
        loss = getattr(lib.nn, name)(**settings)
        assert repr(loss) == f"{name}()"
        if name in ("CrossEntropyLoss", "NLLLoss"):
            return loss(x if name[0] == "C" else x.log_softmax(1), lib.tensor([0, 1, 3]))
        target = lib.tensor([[0.0, 1.0, 1.0, 0.0]] * 3, dtype=lib.float64)
        return loss(x.sigmoid() if name == "BCELoss" else x, target)

    both(run)


def test_loss_with_probabilities_and_large_numbers():
    both(lambda lib, x: lib.nn.functional.cross_entropy(x, lib.softmax(x.detach(), 1), label_smoothing=0.1))
    both(lambda lib, x: lib.nn.functional.binary_cross_entropy_with_logits(x * 1000, (x.detach() > 0).double()))


LAYERS = [
    ("Identity", ()), ("LeakyReLU", ()), ("LeakyReLU", (0.2, True)), ("ELU", ()), ("SiLU", ()), ("ReLU6", ()), ("Hardswish", ()), ("Hardsigmoid", ()), ("Softplus", ()), ("Hardtanh", ()),
    ("ReLU", (True,)), ("Dropout", (0.0, True)), ("Dropout2d", (0.0,)),
]


@pytest.mark.parametrize("name, arguments", LAYERS)
def test_layers(name, arguments):
    both(lambda lib, x: getattr(lib.nn, name)(*arguments)(x * 1.0), shape=(1, 3, 4) if name == "Dropout2d" else (3, 4))
    assert repr(getattr(rustorch.nn, name)(*arguments)) == repr(getattr(torch.nn, name)(*arguments))


CONVOLUTIONS = {
    "groups": ((4, 6, 3), {"groups": 2}), "depthwise": ((4, 4, 3, 1, 1), {"groups": 4}), "wider_depthwise": ((4, 8, (2, 3)), {"groups": 4, "stride": 2}),
    "dilation": ((4, 3, 3), {"dilation": 2}), "uneven_dilation": ((4, 3, 2, 2, 2), {"dilation": (3, 1)}), "same": ((4, 3, 3), {"padding": "same"}), "same_even": ((4, 3, (4, 2)), {"padding": "same", "dilation": (1, 2)}),
    "valid": ((4, 3, 3), {"padding": "valid"}), "everything": ((4, 6, 3, (2, 1), (2, 3), 2, 2, False), {}),
}


@pytest.mark.parametrize("name", CONVOLUTIONS)
def test_convolutions(name):
    arguments, options = CONVOLUTIONS[name]
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(5)
        layer = lib.nn.Conv2d(*arguments, **options, dtype=lib.float64)
        for shape in ((2, 4, 7, 8), (4, 9, 7)):
            x = lib.randn(*shape, dtype=lib.float64).requires_grad_()
            out = layer(x)
            (out * out).sum().backward()
            results.append([out.detach(), x.grad, *[parameter.grad for parameter in layer.parameters()]])
        results.append([parameter.detach() for parameter in layer.parameters()])
    compare([sum(results[:3], []), sum(results[3:], [])], 1e-10)
    assert repr(rustorch.nn.Conv2d(*arguments, **options)) == repr(torch.nn.Conv2d(*arguments, **options))


def test_convolution_errors():
    for lib in LIBRARIES:
        for arguments, options in [((4, 6, 3), {"groups": 3}), ((4, 6, 3), {"groups": 0}), ((3, 4, 3), {"groups": 3}), ((4, 4, 3, 2), {"padding": "same"}), ((4, 4, 3), {"padding": "other"})]:
            with pytest.raises(ValueError):
                lib.nn.Conv2d(*arguments, **options)
        with pytest.raises((RuntimeError, ValueError), match="groups=2.*4 channels.*3 channels"):
            lib.nn.Conv2d(4, 4, 3, groups=2)(lib.ones(1, 3, 5, 5))


INITS = {
    "xavier_uniform_": {}, "xavier_normal_": {"gain": 2.0}, "kaiming_uniform_": {"a": math.sqrt(5)}, "kaiming_normal_": {"mode": "fan_out", "nonlinearity": "relu"}, "uniform_": {"a": -2.0, "b": 3.0},
    "normal_": {"mean": 1.0, "std": 0.1}, "constant_": {"val": 0.3}, "zeros_": {}, "ones_": {},
}


@pytest.mark.parametrize("name", INITS)
def test_init(name):
    results = []
    for lib in LIBRARIES:
        layer = lib.nn.Conv2d(3, 8, 3)
        lib.manual_seed(1)
        weight = getattr(lib.nn.init, name)(layer.weight, **INITS[name])
        assert weight is layer.weight and weight.requires_grad and weight.is_leaf
        results.append([weight.detach(), lib.rand(3)])
    compare(results)
    assert rustorch.nn.init.calculate_gain("leaky_relu", 0.2) == torch.nn.init.calculate_gain("leaky_relu", 0.2)


SCHEDULES = {
    "StepLR": (2, 0.5), "MultiStepLR": ([2, 5], 0.1), "ExponentialLR": (0.9,), "CosineAnnealingLR": (6, 0.01), "LinearLR": (0.2, 1.0, 4), "LambdaLR": (lambda epoch: 1 / (1 + epoch),),
    "OneCycleLR": (0.3, 12),
}


@pytest.mark.parametrize("name", SCHEDULES)
def test_schedules(name):
    rates = []
    for lib in LIBRARIES:
        weight = lib.ones(1, requires_grad=True)
        optimizer = lib.optim.SGD([weight], lr=0.1, momentum=0.9)
        schedule = getattr(lib.optim.lr_scheduler, name)(optimizer, *SCHEDULES[name])
        found = []
        for _ in range(8):
            found.append((optimizer.param_groups[0]["lr"], schedule.get_last_lr()[0], optimizer.param_groups[0]["momentum"]))
            (weight * weight).sum().backward()
            optimizer.step()
            schedule.step()
        rates.append([*found, weight.tolist()])
    assert rates[1] == [pytest.approx(row, rel=1e-6) for row in rates[0]]


def test_reduce_on_plateau():
    rates = []
    for lib in LIBRARIES:
        optimizer = lib.optim.SGD([lib.ones(1, requires_grad=True)], lr=0.1)
        schedule = lib.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=1, cooldown=1, min_lr=0.02)
        rates.append([])
        for loss in [1.0, 0.9, 0.95, 0.93, 0.92, 0.91, 0.905, 0.95, 0.2, 0.3, 0.3, 0.3, 0.3]:
            schedule.step(lib.tensor(loss))
            rates[-1].append(optimizer.param_groups[0]["lr"])
    assert rates[1] == pytest.approx(rates[0])


@pytest.mark.parametrize("name, options", [("SGD", {"momentum": 0.9, "nesterov": True}), ("SGD", {}), ("Adam", {"amsgrad": True}), ("AdamW", {})])
def test_optimizer_groups_and_state(name, options):
    """Two groups, a change of the options, and then a second optimizer that continues from the state of the first."""
    results = []
    for lib in LIBRARIES:
        weights = [make(lib, DATA[:4], (4,), "float64"), make(lib, DATA[4:6], (2,), "float64")]

        def new():
            return getattr(lib.optim, name)([{"params": weights[:1]}, {"params": weights[1:], "lr": 0.05, "weight_decay": 0.1}], lr=0.01, **options)

        optimizer, found = new(), []
        for step in range(6):
            if step == 2:
                optimizer.param_groups[0]["weight_decay"] = 0.3
                optimizer.param_groups[1]["lr"] = 0.02
            if step == 4:
                file = io.BytesIO()
                lib.save(optimizer.state_dict(), file)
                file.seek(0)
                optimizer = new()
                optimizer.load_state_dict(lib.load(file))
            optimizer.zero_grad()
            loss = sum((weight**2).sum() for weight in weights)
            loss.backward()
            optimizer.step()
            found += [weight.detach().clone() for weight in weights]
        state = optimizer.state_dict()
        assert [group["params"] for group in state["param_groups"]] == [[0], [1]]
        found += [value for key in sorted(state["state"]) for _, value in sorted(state["state"][key].items()) if value is not None]
        results.append(found)
    compare(results, 1e-10)


def test_optimizer_state_from_pytorch():
    """A checkpoint of PyTorch continues in Rustorch."""
    ends, file = [], io.BytesIO()
    for lib in LIBRARIES:
        weight = make(lib, DATA, (3, 4), "float64")
        optimizer = lib.optim.Adam([weight], lr=0.1)
        for step in range(6):
            if step == 3 and lib is torch:
                torch.save({"weight": weight.detach(), "optimizer": optimizer.state_dict(), "epoch": 3}, file)
            if step == 3 and lib is rustorch:
                file.seek(0)
                saved = rustorch.load(file)
                assert saved["epoch"] == 3
                weight.data.copy_(saved["weight"])
                optimizer.load_state_dict(saved["optimizer"])
            optimizer.zero_grad()
            (weight**4).sum().backward()
            if step >= 3 or lib is torch:
                optimizer.step()
        ends.append([weight.detach()])
    compare(ends, 1e-10)


def test_clip_grad():
    results = []
    for lib in LIBRARIES:
        weights = [make(lib, DATA[:4], (4,), "float32"), make(lib, DATA[4:6], (2,), "float32")]
        sum((weight**2).sum() for weight in weights).backward()
        norms = [lib.nn.utils.clip_grad_norm_(weights, 1.5), lib.nn.utils.clip_grad_norm_(weights, 100.0)]
        found = [weight.grad.clone() for weight in weights]
        lib.nn.utils.clip_grad_value_(weights, 0.3)
        results.append([*norms, *found, *[weight.grad for weight in weights]])
    compare(results)


def test_modules():
    names = []
    for lib in LIBRARIES:
        model = lib.nn.ModuleDict({"a": lib.nn.Sequential(lib.nn.Linear(2, 2), lib.nn.BatchNorm1d(2)), "b": lib.nn.Identity()})
        assert "a" in model and len(model) == 2 and list(model) == ["a", "b"]
        found = [[name for name, _ in model.named_modules()], [name for name, _ in model.named_children()], [type(m).__name__ for m in model.modules()], repr(model)]
        found.append([type(child).__name__ for child in model["a"].children()])
        model.apply(lambda module: found.append(type(module).__name__))
        weight = model["a"][0].weight
        optimizer = lib.optim.SGD(model.parameters(), lr=1.0)
        assert model.double() is model and model["a"][0].weight is weight and weight.dtype == lib.float64 and weight.requires_grad
        assert model["a"][1].running_mean.dtype == lib.float64 and model["a"][1].num_batches_tracked.dtype == lib.int64
        before = weight.detach().clone()
        model["a"](lib.ones(3, 2, dtype=lib.float64) * lib.arange(3).unsqueeze(1)).square().sum().backward()
        weight.grad = lib.ones_like(weight)
        optimizer.step()
        assert lib.allclose(weight, before - 1), "the optimizer must follow the new dtype"
        assert model.to("cpu").float().to(lib.float64).cpu() is model
        model.requires_grad_(False)
        assert not any(parameter.requires_grad for parameter in model.parameters())
        assert model.get_submodule("a.0") is model["a"][0]
        names.append(found)
    assert names[0] == names[1]


def test_initial_weights_through_data():
    for lib in LIBRARIES:
        layer = lib.nn.Linear(2, 3)
        layer.weight.data.fill_(0.5)
        layer.bias.data.zero_()
        layer.bias.data = lib.ones(3)
        with lib.no_grad():
            layer.weight.mul_(2)
            layer.weight[0] = 7.0
        assert layer.weight.tolist() == [[7.0, 7.0], [1.0, 1.0], [1.0, 1.0]] and layer.bias.tolist() == [1.0] * 3 and layer.bias.requires_grad
        with pytest.raises((RuntimeError, ValueError), match="leaf"):
            layer.weight.fill_(0)


def test_gradient_modes():
    for lib in LIBRARIES:
        x = lib.ones(1, requires_grad=True)

        @lib.no_grad()
        def without(value):
            return value * 2

        assert not without(x).requires_grad and (x * 2).requires_grad
        with lib.no_grad():
            assert not (x * 2).requires_grad and not lib.is_grad_enabled()
            with lib.enable_grad():
                assert (x * 2).requires_grad
            with lib.set_grad_enabled(True):
                assert (x * 2).requires_grad
            assert not (x * 2).requires_grad
        with lib.inference_mode():
            assert not (x * 2).requires_grad
        lib.set_grad_enabled(False)
        assert not (x * 2).requires_grad
        lib.set_grad_enabled(True)
        with pytest.raises(KeyError):
            with lib.no_grad():
                raise KeyError
        assert lib.is_grad_enabled()


def test_numpy():
    for lib in LIBRARIES:
        for dtype in (lib.float32, lib.float64, lib.int64, lib.bool):
            tensor = lib.tensor([[1, 0, 3], [4, 5, 0]]).to(dtype)
            assert tensor.t().numpy().tolist() == tensor.t().tolist() and str(tensor.numpy().dtype) == str(dtype).replace("torch.", "")
            assert lib.from_numpy(tensor.numpy().T.copy()).tolist() == tensor.t().tolist() and numpy.asarray(tensor).shape == (2, 3)
        tensor = lib.ones(2, requires_grad=True)
        with pytest.raises(RuntimeError, match="detach"):
            tensor.numpy()
        assert tensor.detach().cpu().numpy().sum() == 2
        assert lib.from_numpy(numpy.array([1j, 2], "complex64")).tolist() == [1j, 2]
    with pytest.raises(TypeError, match="datetime64"):
        rustorch.from_numpy(numpy.zeros(2, "datetime64[s]"))


class Numbers:
    """A dataset of the usual kind."""

    def __init__(self, lib):
        self.lib = lib

    def __len__(self):
        return 10

    def __getitem__(self, index):
        return self.lib.tensor([float(index), 1.0]), index, index / 2, {"name": str(index)}


@pytest.mark.parametrize("options", [{}, {"batch_size": 4}, {"batch_size": 4, "shuffle": True}, {"batch_size": 3, "drop_last": True, "shuffle": True, "num_workers": 0}, {"batch_size": None}])
def test_data_loader(options):
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(4)
        found = []
        loader = lib.utils.data.DataLoader(Numbers(lib), **options)
        for _ in range(2):  # Every epoch has another order.
            for tensors, index, half, names in loader:
                index = lib.as_tensor(index)
                found += [(tensors.tolist(), index.tolist(), str(index.dtype)[-5:], lib.as_tensor(half).tolist(), names)]
        data = lib.utils.data.TensorDataset(lib.arange(10), lib.arange(20).reshape(10, 2))
        found += [[part.tolist() for part in batch] for batch in lib.utils.data.DataLoader(data, **options)]
        parts = lib.utils.data.random_split(data, [7, 3])
        shares = lib.utils.data.random_split(data, [0.5, 0.25, 0.25], generator=lib.Generator().manual_seed(42))
        found += [[item[0].item() for item in part] for part in [*parts, *shares]]
        both_parts = parts[0] + parts[1]
        found += [len(loader), lib.rand(2).tolist(), [both_parts[index][0].item() for index in (0, 8, -1)]]
        with_generator = lib.utils.data.DataLoader(data, batch_size=5, shuffle=True, generator=lib.Generator().manual_seed(1))
        found += [[batch[0].tolist() for batch in with_generator] for _ in range(2)]
        results.append(found)
    assert results[0] == results[1]


def test_random_order():
    for size in (0, 1, 2, 10, 5000):
        orders = []
        for lib in LIBRARIES:
            lib.manual_seed(size)
            orders.append((lib.randperm(size).tolist(), lib.randperm(size).tolist(), lib.randperm(size, generator=lib.Generator().manual_seed(3)).tolist(), lib.rand(1).tolist()))
        assert orders[0] == orders[1]


def test_files_go_both_ways(tmp_path):
    """Each library reads what the other one has written."""
    for writer, reader in [(torch, rustorch), (rustorch, torch), (rustorch, rustorch)]:
        writer.manual_seed(0)
        model = make_resnet(writer)
        large = writer.arange(24).reshape(2, 3, 4)
        saved = {"epoch": 3, "best": 0.5, "name": "é", "shape": (1, [2, None, True]), "model": model.state_dict(), "part": large[1].t(), "flags": large > 5, "double": large.double(), "empty": writer.zeros(0, 3)}
        path = tmp_path / "model.pt"
        writer.save(saved, path)
        loaded = reader.load(path, map_location="cpu", weights_only=True)
        assert {key: loaded[key] for key in ("epoch", "best", "name", "shape")} == {key: saved[key] for key in ("epoch", "best", "name", "shape")}
        for key in ("part", "flags", "double", "empty"):
            assert loaded[key].tolist() == saved[key].tolist() and str(loaded[key].dtype).split(".")[-1] == str(saved[key].dtype).split(".")[-1]
        copy_of_model = make_resnet(reader)
        assert not copy_of_model.load_state_dict(loaded["model"]).missing_keys
        for key, value in copy_of_model.state_dict().items():
            assert value.tolist() == model.state_dict()[key].tolist()
        writer.save(writer.nn.Parameter(writer.ones(2)), str(path))
        parameter = reader.load(str(path), weights_only=True)
        assert isinstance(parameter, reader.nn.Parameter) and parameter.requires_grad and parameter.tolist() == [1.0, 1.0]


def test_files_cannot_run_code(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"a": print}, path)
    with pytest.raises(Exception, match="not allowed"):
        rustorch.load(path)
    torch.save(torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8), path)
    with pytest.raises(Exception, match="not allowed|QInt8Storage"):
        rustorch.load(path)
    path.write_bytes(b"something else")
    with pytest.raises(RuntimeError, match="not a file"):
        rustorch.load(path)
    with pytest.raises(FileNotFoundError):
        rustorch.load(tmp_path / "missing.pt")
    rustorch.save({"a": 1}, path)
    with pytest.raises(TypeError, match="state_dict"):
        rustorch.save(rustorch.nn.Linear(1, 1), path)
    assert rustorch.load(path) == {"a": 1}


def test_copies_of_a_model():
    for lib in LIBRARIES:
        model = make_resnet(lib)
        best = copy.deepcopy(model.state_dict())
        other = copy.deepcopy(model)
        with lib.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        assert other.state_dict()["0.weight"].tolist() == best["0.weight"].tolist() != model.state_dict()["0.weight"].tolist()
        assert [type(module).__name__ for module in other.modules()] == [type(module).__name__ for module in model.modules()]
        assert not {id(parameter) for parameter in other.parameters()} & {id(parameter) for parameter in model.parameters()}


def test_your_own_layers():
    for lib in LIBRARIES:

        class ConvBlock(lib.nn.Sequential):
            def __init__(self, before, after):
                super().__init__(lib.nn.Conv2d(before, after, 3, padding=1), lib.nn.ReLU(inplace=True))

        class Doubled(lib.nn.Linear):
            def __init__(self, size):
                super().__init__(size, size, bias=False)

            def forward(self, input):
                return super().forward(input) * 2

        assert ConvBlock(1, 2)(lib.ones(1, 1, 4, 4)).shape == (1, 2, 4, 4)
        layer = Doubled(3)
        assert layer(lib.ones(1, 3)).shape == (1, 3) and len(list(layer.parameters())) == 1 and layer.in_features == 3


def test_devices():
    for lib in LIBRARIES:
        device = lib.device("cuda" if lib.cuda.is_available() else "cpu")
        assert device.type == "cpu" and str(device) == "cpu" and lib.ones(1).device == device
        assert lib.zeros(2, device=device).to(device, non_blocking=True).tolist() == [0.0, 0.0]
    for use in (lambda: rustorch.device("cuda"), lambda: rustorch.ones(1).cuda(), lambda: rustorch.ones(1).to("cuda:0"), lambda: rustorch.nn.Linear(1, 1).cuda(), lambda: rustorch.ones(1, device="mps")):
        with pytest.raises(RuntimeError, match="CPU only"):
            use()


def test_dtypes_and_shapes():
    assert rustorch.float32 == "float32" and rustorch.ones(1).dtype is rustorch.float32 and rustorch.long is rustorch.int64
    for lib in LIBRARIES:
        shape = lib.ones(2, 3, 4).shape
        assert shape == (2, 3, 4) and shape[1:] == (3, 4) and shape[0] == 2 and len(shape) == 3 and shape + (1,) == (2, 3, 4, 1)
        assert lib.ones(shape).view(shape[0], -1).shape == lib.Size([2, 12]) and hash(shape) == hash((2, 3, 4))
        assert repr(shape).endswith("Size([2, 3, 4])")
        batch, *rest = shape
        assert (batch, rest) == (2, [3, 4])
