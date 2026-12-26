"""Official PyTorch 2.9.1 comparisons for BatchNorm, average pooling, buffers, and CNNs made of them.

They compare directly, because the size of the recorded evidence in CI is limited.
"""

import pytest
import rustorch
import torch
from rustorch.safetensors import load_file, save_file
from test_activations_parity import values
from test_autograd_parity import make
from test_nn_parity import dtype_of
from test_norm_parity import FLOATS

LIBRARIES = (torch, rustorch)


def compare(results, limit=1e-5):
    """Each result is a list of tensors."""
    for expected, result in zip(*results, strict=True):
        assert tuple(result.shape) == tuple(expected.shape) and str(expected.dtype).endswith(str(result.dtype))
        result = torch.tensor(result.reshape(-1).tolist(), dtype=expected.dtype)
        torch.testing.assert_close(result, expected.detach().reshape(-1), atol=limit, rtol=limit, equal_nan=True)


def limit(dtype):
    return 2e-5 if dtype == "float32" else 1e-11


def buffers(layer):
    return [getattr(layer, name) for name in ("running_mean", "running_var", "num_batches_tracked")]


OPTIONS = {
    "usual": {}, "eps": {"eps": 0.1}, "momentum": {"momentum": 0.7}, "average": {"momentum": None}, "not_affine": {"affine": False},
    "no_statistics": {"track_running_stats": False}, "nothing": {"affine": False, "track_running_stats": False},
}
SHAPES = [("BatchNorm2d", (2, 3, 4, 5)), ("BatchNorm2d", (1, 3, 2, 1)), ("BatchNorm1d", (6, 3)), ("BatchNorm1d", (2, 3, 5))]


@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("layer, shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOATS)
def test_batch_norm(name, layer, shape, dtype):
    results = []
    for lib in LIBRARIES:
        model = getattr(lib.nn, layer)(3, **OPTIONS[name], dtype=dtype_of(lib, dtype))
        found = []
        for step in range(4):
            model.train(step < 3)  # The last one uses what the first three have collected.
            count = torch.Size(shape).numel()
            x = make(lib, values(count + step)[step:], shape, dtype)
            out = model(x)
            (out * out * make(lib, values(count), shape, dtype, False)).sum().backward()
            found += [out.detach(), x.grad]
        found += [parameter.grad for parameter in model.parameters()]
        found += [buffer for buffer in buffers(model) if buffer is not None]
        results.append(found)
    compare(results, 20 * limit(dtype))


def test_batch_norm_of_equal_numbers():
    x = rustorch.tensor([[5.0], [5.0], [5.0]])
    assert rustorch.nn.BatchNorm1d(1)(x).tolist() == [[0.0]] * 3


def test_batch_norm_of_special_numbers():
    results = []
    for lib in LIBRARIES:
        model = lib.nn.BatchNorm1d(4)
        # The equal numbers are 0: for others, PyTorch rounds differently on each system.
        x = make(lib, [1.0, 0.0, float("nan"), 1e10, 2.0, 0.0, 1.0, -1e10, 4.0, 0.0, 0.0, 1e10], (3, 4), "float32")
        results.append([model(x).detach(), *buffers(model)])
    compare(results)


@pytest.mark.parametrize("name", OPTIONS)
def test_batch_norm_structure(name, tmp_path):
    texts, states = [], []
    for lib in LIBRARIES:
        model = lib.nn.Sequential(lib.nn.BatchNorm2d(3, **OPTIONS[name]), lib.nn.BatchNorm1d(2))
        texts.append(repr(model))
        states.append([(key, tuple(value.shape)) for key, value in model.state_dict().items()])
        assert [key for key, _ in model.named_buffers()] == [key for key, _ in states[-1] if "running" in key or "num" in key]
        assert len(list(model.buffers())) == len(list(model.named_buffers()))
    assert texts[0] == texts[1] and states[0] == states[1]
    model[0](rustorch.randn(2, 3, 2, 2))
    path = tmp_path / "model.safetensors"
    save_file(model.state_dict(), path)
    other = rustorch.nn.Sequential(rustorch.nn.BatchNorm2d(3, **OPTIONS[name]), rustorch.nn.BatchNorm1d(2))
    other.load_state_dict(load_file(path))
    for key, value in model.state_dict().items():
        assert other.state_dict()[key].tolist() == value.tolist()


def test_batch_norm_errors():
    for lib in LIBRARIES:
        layer = lib.nn.BatchNorm2d(3)
        for shape, message in [((2, 3), "expected 4D input"), ((2, 3, 4), "expected 4D input"), ((1, 3, 1, 1), "more than 1 value per channel")]:
            with pytest.raises(ValueError, match=message):
                layer(lib.ones(shape) if lib is torch else lib.ones(*shape))
        with pytest.raises((RuntimeError, ValueError), match="should contain"):
            layer(lib.ones(2, 4, 2, 2))
        layer.eval()
        assert tuple(layer(lib.ones(1, 3, 1, 1)).shape) == (1, 3, 1, 1)


def test_buffers():
    for lib in LIBRARIES:
        module = lib.nn.Module()
        module.register_buffer("table", lib.ones(2))
        module.register_buffer("nothing", None)
        assert list(module.state_dict()) == ["table"] and module.nothing is None and not list(module.parameters())
        module.table = lib.zeros(2)
        assert module.state_dict()["table"].tolist() == [0.0, 0.0]
        with pytest.raises(TypeError):
            module.table = 5
        module.layer = lib.nn.Linear(1, 1)
        for name in ("layer", "a.b", ""):
            with pytest.raises(KeyError):
                module.register_buffer(name, lib.ones(1))
        assert list(module.state_dict()) == ["table", "layer.weight", "layer.bias"]


AVERAGES = {
    "plain": ((2, 2, 4, 6), (2,), {}), "leftover": ((1, 2, 5, 7), (2,), {}), "overlap": ((1, 2, 5, 5), (3, 1), {}), "padded": ((2, 1, 5, 4), (3, 2, 1), {}),
    "padding_left_out": ((2, 1, 5, 4), (3, 2, 1), {"count_include_pad": False}), "uneven": ((1, 2, 6, 7), ((2, 3), (1, 2), (1, 0)), {}),
    "gaps": ((1, 1, 7, 7), (2, 3), {}), "no_batch": ((2, 4, 4), (2,), {}), "whole_image": ((2, 2, 3, 40), ((3, 40),), {}), "empty_batch": ((0, 2, 4, 4), (2,), {}),
}
ADAPTIVE = {
    "one": ((2, 3, 5, 7), 1), "uneven": ((2, 3, 5, 7), (2, 3)), "same": ((1, 2, 4, 4), 4), "larger": ((1, 2, 3, 4), (7, 5)), "none": ((1, 2, 3, 4), (None, 2)),
    "no_batch": ((2, 5, 5), (1, 1)), "empty_batch": ((0, 2, 5, 5), 2),
}


def average_both(run, shape, dtype):
    results = []
    for lib in LIBRARIES:
        x = make(lib, values(torch.Size(shape).numel()), shape, dtype)
        out = run(lib, x)
        (out * out).sum().backward()
        results.append([out.detach(), x.grad])
    compare(results, limit(dtype))


@pytest.mark.parametrize("name", AVERAGES)
@pytest.mark.parametrize("dtype", FLOATS)
def test_avg_pool2d(name, dtype):
    shape, arguments, options = AVERAGES[name]
    average_both(lambda lib, x: lib.nn.functional.avg_pool2d(x, *arguments, **options), shape, dtype)
    average_both(lambda lib, x: lib.nn.AvgPool2d(*arguments, **options)(x), shape, dtype)
    assert repr(rustorch.nn.AvgPool2d(*arguments, **options)) == repr(torch.nn.AvgPool2d(*arguments, **options))


@pytest.mark.parametrize("name", ADAPTIVE)
@pytest.mark.parametrize("dtype", FLOATS)
def test_adaptive_avg_pool2d(name, dtype):
    shape, size = ADAPTIVE[name]
    average_both(lambda lib, x: lib.nn.functional.adaptive_avg_pool2d(x, size), shape, dtype)
    average_both(lambda lib, x: lib.nn.AdaptiveAvgPool2d(size)(x), shape, dtype)
    assert repr(rustorch.nn.AdaptiveAvgPool2d(size)) == repr(torch.nn.AdaptiveAvgPool2d(size))


def test_averages_of_infinite_numbers():
    data = [1.0, float("inf"), 2.0, 3.0, 4.0, 5.0, float("nan"), 6.0, 1.0, 1.0, 1.0, float("-inf"), 0.0, 1.0, 2.0, 3.0]
    compare([[lib.nn.functional.avg_pool2d(make(lib, data, (1, 4, 4), "float32", False), 2, 1)] for lib in LIBRARIES])


def test_average_errors():
    for lib in LIBRARIES:
        functional = lib.nn.functional
        x = lib.ones(1, 1, 4, 4)
        for arguments in [(0,), (2, 0), (2, 1, 2), (9,)]:
            with pytest.raises((RuntimeError, ValueError)):
                functional.avg_pool2d(x, *arguments)
        for size in [-1, (1, 2, 3)]:
            with pytest.raises((RuntimeError, ValueError, TypeError)):
                functional.adaptive_avg_pool2d(x, size)
        with pytest.raises((RuntimeError, ValueError, IndexError)):
            functional.avg_pool2d(lib.ones(4, 4), 2)


def make_resnet(lib):
    """A small ResNet, the usual kind of CNN."""
    nn = lib.nn

    class Block(nn.Module):
        def __init__(self, before, after, stride):
            super().__init__()
            self.conv1 = nn.Conv2d(before, after, 3, stride, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(after)
            self.conv2 = nn.Conv2d(after, after, 3, 1, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(after)
            self.relu = nn.ReLU()
            self.shortcut = nn.Sequential()
            if stride != 1 or before != after:
                self.shortcut = nn.Sequential(nn.Conv2d(before, after, 1, stride, bias=False), nn.BatchNorm2d(after))

        def forward(self, x):
            out = self.relu(self.bn1(self.conv1(x)))
            return self.relu(self.bn2(self.conv2(out)) + self.shortcut(x))

    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(), Block(8, 8, 1), Block(8, 16, 2), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(16, 5)
    )


def test_train_a_resnet():
    """The same starting weights, five training steps, then the same answers in eval mode."""
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(3)
        model = make_resnet(lib).to(torch.float64) if lib is torch else make_resnet(lib)
        if lib is rustorch:
            start = {name: make(lib, value.reshape(-1).tolist(), tuple(value.shape), str(value.dtype).split(".")[1], False) for name, value in initial.items()}
            model = doubled(model, start)
        else:
            initial = {name: value.clone() for name, value in model.state_dict().items()}
        optimizer = lib.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        x = make(lib, values(4 * 3 * 8 * 8), (4, 3, 8, 8), "float64", False) * 0.1
        labels = make(lib, [0, 3, 1, 4], (4,), "int64", False)
        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            loss = lib.nn.functional.cross_entropy(model(x), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        model.eval()
        results.append([*losses, model(x).detach(), *model.state_dict().values()])
    compare(results, 1e-8)


def doubled(model, state):
    """The model with float64 numbers, because Rustorch has no `Module.to` yet."""
    for _, module in walk(model):
        for name in ("weight", "bias", "running_mean", "running_var"):
            tensor = getattr(module, name, None)
            if tensor is not None:
                tensor = tensor.detach().to("float64")
                setattr(module, name, rustorch.nn.Parameter(tensor) if name in ("weight", "bias") else tensor)
    model.load_state_dict(state)
    return model


def walk(model):
    names = {name.rsplit(".", 1)[0] for name in model.state_dict()}
    for path in names:
        module = model
        for part in path.split("."):
            module = module[int(part)] if part.isdigit() else getattr(module, part)
        yield path, module
