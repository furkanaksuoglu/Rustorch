"""The same seed gives the same random numbers, weights and training as in PyTorch."""

import warnings

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
IMAGES = numpy.random.default_rng(0).normal(size=(16, 1, 8, 8))
CLASSES = numpy.random.default_rng(1).integers(0, 4, 16)
TEXT = numpy.random.default_rng(2).integers(0, 20, (8, 6))


def agree(function, tolerance=1e-12):
    """The results, and the next random numbers."""
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(1)
        found = function(lib)
        results.append([value.detach().double().numpy() for value in (*found, lib.rand(3))])
    assert len(results[0]) == len(results[1])
    for want, found in zip(*results):
        numpy.testing.assert_allclose(found, want, rtol=tolerance, atol=tolerance)


VIEWS = {
    "plain": lambda x: x, "turned": lambda x: x.transpose(0, 1), "last two": lambda x: x.mT, "permuted": lambda x: x.permute(2, 0, 1), "part": lambda x: x[:, 1:3],
    "part turned": lambda x: x[:, 1:3].transpose(0, 1), "steps": lambda x: x[:, ::2],
}
RANDOM = {
    "dropout": lambda lib, x: lib.nn.functional.dropout(x, 0.4), "alpha_dropout": lambda lib, x: lib.nn.functional.alpha_dropout(x, 0.4, True),
    "rrelu": lambda lib, x: lib.nn.functional.rrelu(x, 0.1, 0.3, True), "rand_like": lambda lib, x: lib.rand_like(x), "randn_like": lambda lib, x: lib.randn_like(x),
    "randint_like": lambda lib, x: lib.randint_like(x, 0, 9), "bernoulli": lambda lib, x: lib.bernoulli(x, 0.3), "uniform_": lambda lib, x: x.uniform_(-1, 2),
    "normal_": lambda lib, x: x.normal_(1, 2), "bernoulli_": lambda lib, x: x.bernoulli_(0.3), "random_": lambda lib, x: x.random_(9), "cauchy_": lambda lib, x: x.cauchy_(),
    "geometric_": lambda lib, x: x.geometric_(0.3), "log_normal_": lambda lib, x: x.log_normal_(), "trunc_normal_": lambda lib, x: lib.nn.init.trunc_normal_(x, std=0.5),
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", RANDOM)
def test_random_numbers_follow_the_memory(name, dtype):
    for view in VIEWS.values():
        for shape in ((4, 5, 6), (2, 3, 2)):
            size = numpy.prod(shape)
            agree(lambda lib: [RANDOM[name](lib, view(lib.arange(-size // 2, size // 2, dtype=getattr(lib, dtype)).reshape(shape)))], 1e-12 if dtype == "float64" else 1e-5)  # noqa: B023


@pytest.mark.parametrize("name", ["dropout1d", "dropout2d", "dropout3d"])
def test_dropout_of_channels(name):
    warnings.filterwarnings("ignore", message="dropout2d: Received a 3-D input")
    for shape in ((4, 3), (4, 3, 5), (2, 4, 3, 5), (2, 4, 3, 5, 2))[int(name[-2]) - 1 :][:2]:
        agree(lambda lib: [getattr(lib.nn.functional, name)(lib.ones(shape), 0.5)])  # noqa: B023
        agree(lambda lib: [getattr(lib.nn, name.capitalize())(0.5)(lib.ones(shape))])  # noqa: B023


def test_random_numbers_need_a_fitting_dtype():
    for lib in LIBRARIES:
        for call in (lambda x: x.normal_(), lambda x: x.T.normal_(), lambda x: lib.randn_like(x.T)):  # noqa: B023
            with pytest.raises(NotImplementedError):
                call(lib.ones(4, 5, dtype=lib.int64))
        with pytest.raises((NotImplementedError, RuntimeError)):
            lib.ones(4, dtype=lib.complex64).bernoulli_()


def test_settings_from_numpy_are_not_rounded():
    small = numpy.float32(0.1)
    agree(lambda lib: [lib.ones(20, dtype=lib.float64).uniform_(small, 1), lib.nn.functional.alpha_dropout(lib.ones(20, dtype=lib.float64), small, True)])


def test_repeated_dimensions():
    # Not turned afterwards: `expand` copies in Rustorch, so its order in memory is another one.
    for shape, dims in (((3, 1, 4), (2, 5, 3, 1, 4)), ((1, 4), (3, 4)), ((3, 1), (3, 2))):
        agree(lambda lib: [lib.nn.functional.dropout(lib.ones(shape, dtype=lib.float64).expand(dims), 0.5)])  # noqa: B023
        agree(lambda lib: [lib.rand_like(lib.ones(shape, dtype=lib.float64).expand(dims))])  # noqa: B023


@pytest.mark.parametrize("name", ["LazyLinear", "LazyConv1d", "LazyConv2d", "LazyConv3d", "LazyConvTranspose1d", "LazyConvTranspose2d", "LazyConvTranspose3d"])
def test_lazy_layers(name):
    warnings.filterwarnings("ignore", message="Lazy modules are a new feature")
    linear = name == "LazyLinear"

    def weights(lib):
        layer = getattr(lib.nn, name)(4) if linear else getattr(lib.nn, name)(4, 3)
        before = lib.rand(2)
        layer(lib.ones(2, 3, *[] if linear else [5] * int(name[-2])))
        return [before, layer.weight, layer.bias]

    agree(weights, 1e-6)


def models(lib):
    nn = lib.nn

    class Reader(nn.Module):
        def __init__(self, body):
            super().__init__()
            self.words, self.body, self.out = nn.Embedding(20, 16), body, nn.LazyLinear(20)

        def forward(self, x):
            x = self.body(self.words(x))
            return self.out(x[0] if isinstance(x, tuple) else x).transpose(1, 2)

    encoder = {"dim_feedforward": 32, "dropout": 0.2, "batch_first": True}
    yield lambda: nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.GELU(), nn.Dropout(), nn.Linear(32, 4)), lambda weights: lib.optim.Adam(weights, 1e-2)
    yield lambda: nn.Sequential(nn.Conv2d(1, 8, 3), nn.BatchNorm2d(8), nn.ReLU(), nn.Dropout2d(), nn.MaxPool2d(2), nn.Conv2d(8, 8, 2, groups=2), nn.SiLU(), nn.Flatten(), nn.LazyLinear(4)), lambda weights: lib.optim.SGD(weights, 0.05, momentum=0.9, nesterov=True)
    for name in ("RNN", "LSTM", "GRU"):
        yield lambda: Reader(getattr(nn, name)(16, 12, 2, batch_first=True, dropout=0.2, bidirectional=True)), lambda weights: lib.optim.RMSprop(weights, 1e-3)  # noqa: B023
    for first in (False, True):
        yield lambda: Reader(nn.TransformerEncoder(nn.TransformerEncoderLayer(16, 4, norm_first=first, **encoder), 2, enable_nested_tensor=False)), lambda weights: lib.optim.AdamW(weights, 1e-3)  # noqa: B023


@pytest.mark.parametrize("index", range(7))
def test_training(index):
    """The loss of each step in float64."""
    warnings.filterwarnings("ignore", message="Lazy modules are a new feature")

    def losses(lib):
        make, make_optimizer = next(pair for place, pair in enumerate(models(lib)) if place == index)
        model = make().double()
        x, y = (lib.tensor(IMAGES), lib.tensor(CLASSES)) if index < 2 else (lib.tensor(TEXT), lib.tensor(numpy.roll(TEXT, -1, 1)))
        model(x)
        optimizer, results = make_optimizer(model.parameters()), []
        schedule = lib.optim.lr_scheduler.CosineAnnealingLR(optimizer, 8)
        for _ in range(8):
            optimizer.zero_grad()
            loss = lib.nn.CrossEntropyLoss(label_smoothing=0.1)(model(x), y)
            loss.backward()
            lib.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            results.append(loss)
        return results

    # The first weights are rounded to float32, where the last digit can differ.
    agree(losses, 1e-6)
