"""All other layers, `rustorch.nn.utils` and the hooks of modules, compared with official PyTorch."""

import copy
import inspect
import pickle

import numpy as np
import pytest
import torch
import torch.nn.utils.parametrize
import torch.nn.utils.prune
from test_functions_parity import LIBRARIES, both, compare, same

import rustorch

rng = np.random.default_rng(1)
LINE, IMAGE, SPACE = (rng.normal(size=(2, 4, *(6,) * dims)) for dims in (1, 2, 3))
ROWS = rng.normal(size=(6, 4))
CLASSES = np.array([0, 3, 1, 2, 2, 0])


def moved(state):
    """The state of a layer of PyTorch for Rustorch."""
    return {name: rustorch.tensor(value.detach().numpy().copy()) for name, value in state.items()}


def pair(build):
    """The same layer in both libraries, with the same weights."""
    expected, actual = build(torch).double(), build(rustorch).double()
    assert list(expected.state_dict()) == list(actual.state_dict())
    actual.load_state_dict(moved(expected.state_dict()))
    return expected, actual


def same_state(expected, actual):
    left, right = expected.state_dict(), actual.state_dict()
    assert list(left) == list(right)
    for name in left:
        same(left[name], right[name])


def same_layers(build, *arrays, training=True):
    """Results, gradients, text and state."""
    torch.manual_seed(0)
    layers = pair(build)
    assert repr(layers[0]) == repr(layers[1])
    for layer in layers:
        layer.train(training)
    both(lambda lib, *inputs: layers[LIBRARIES.index(lib)](*inputs), *arrays)
    same_state(*layers)
    for left, right in zip(*(layer.parameters() for layer in layers)):
        assert (left.grad is None) == (right.grad is None)
        if left.grad is not None:
            compare(left.grad, right.grad)
    copied = pickle.loads(pickle.dumps(layers[1]))
    assert repr(copied) == repr(layers[1])


LAYERS = {
    "conv3d": (lambda nn: nn.Conv3d(4, 6, (3, 2, 1), 2, 1, groups=2), SPACE),
    "conv3d_reflect": (lambda nn: nn.Conv3d(4, 2, 3, padding="same", padding_mode="reflect", bias=False), SPACE),
    "transpose3d": (lambda nn: nn.ConvTranspose3d(4, 6, 3, 2, 1, output_padding=1, groups=2), SPACE),
    "bilinear": (lambda nn: nn.Bilinear(4, 4, 3), ROWS, ROWS[::-1].copy()),
    "bag_mean": (lambda nn: nn.EmbeddingBag(5, 3), CLASSES.reshape(2, 3)), "bag_max": (lambda nn: nn.EmbeddingBag(5, 3, mode="max", padding_idx=0), CLASSES.reshape(2, 3)),
    "rms_norm": (lambda nn: nn.RMSNorm(6), LINE), "instance3d": (lambda nn: nn.InstanceNorm3d(4, affine=True, track_running_stats=True), SPACE),
    "response": (lambda nn: nn.LocalResponseNorm(3, k=2.0), IMAGE), "cross_map": (lambda nn: nn.CrossMapLRN2d(3), IMAGE),
    "max_pool3d": (lambda nn: nn.MaxPool3d(3, 2, 1, ceil_mode=True), SPACE), "max_pool_apart": (lambda nn: nn.MaxPool2d(2, 1, dilation=2, return_indices=True), IMAGE),
    "avg_pool3d": (lambda nn: nn.AvgPool3d(2, 2, 1, count_include_pad=False), SPACE), "avg_pool_divisor": (lambda nn: nn.AvgPool2d(2, divisor_override=3), IMAGE),
    "avg_pool1d": (lambda nn: nn.AvgPool1d((2,)), LINE),
    "adaptive_max3d": (lambda nn: nn.AdaptiveMaxPool3d((2, None, 4), return_indices=True), SPACE), "adaptive_avg3d": (lambda nn: nn.AdaptiveAvgPool3d(4), SPACE),
    "lp1d": (lambda nn: nn.LPPool1d(2, 3), np.abs(LINE)), "lp2d": (lambda nn: nn.LPPool2d(3, 2), np.abs(IMAGE)), "lp3d": (lambda nn: nn.LPPool3d(2, 2), np.abs(SPACE)),
    "fold": (lambda nn: nn.Fold((4, 4), 2, stride=2), LINE[:, :, :4]), "shuffle": (lambda nn: nn.ChannelShuffle(2), IMAGE),
    "pad3d": (lambda nn: nn.ReplicationPad3d((1, 2, 0, 1, 2, 0)), SPACE), "circular1d": (lambda nn: nn.CircularPad1d((2, 1)), LINE),
    "circular3d": (lambda nn: nn.CircularPad3d(1), SPACE), "zero3d": (lambda nn: nn.ZeroPad3d(1), SPACE), "constant3d": (lambda nn: nn.ConstantPad3d(1, 2.5), SPACE),
    "upsample3d": (lambda nn: nn.Upsample(scale_factor=2, mode="trilinear"), SPACE), "bicubic": (lambda nn: nn.Upsample(size=(9, 5), mode="bicubic"), IMAGE),
    "rnn_cell": (lambda nn: nn.RNNCell(4, 3, nonlinearity="relu"), ROWS), "gru_cell": (lambda nn: nn.GRUCell(4, 3), ROWS), "lstm_cell": (lambda nn: nn.LSTMCell(4, 3), ROWS),
    "attention_other": (lambda nn: nn.MultiheadAttention(4, 2, kdim=6, vdim=6, add_bias_kv=True, add_zero_attn=True), LINE[..., :4], LINE, LINE),
}


@pytest.mark.parametrize("name", LAYERS)
def test_layers(name):
    build, *arrays = LAYERS[name]
    same_layers(lambda lib: build(lib.nn), *arrays)


def flat_recurrent(layer, input):
    output, states = layer(input)
    return [output, *(states if isinstance(states, tuple) else [states])]


@pytest.mark.parametrize("name,options", [
    ("LSTM", {"proj_size": 2, "num_layers": 2, "bidirectional": True}), ("GRU", {"bidirectional": True, "bias": False}), ("RNN", {"nonlinearity": "relu", "batch_first": True}),
])
def test_recurrent_layers(name, options):
    torch.manual_seed(0)
    layers = pair(lambda lib: getattr(lib.nn, name)(6, 3, **options))
    both(lambda lib, x: flat_recurrent(layers[LIBRARIES.index(lib)], x), LINE)

    def packed(lib, x):
        tools = lib.nn.utils.rnn
        first = options.get("batch_first", False)
        sequence = tools.pack_padded_sequence(x, [2, 4, 3] if first else [1, 2], batch_first=first, enforce_sorted=False)
        output, *states = flat_recurrent(layers[LIBRARIES.index(lib)], sequence)
        return [*tools.pad_packed_sequence(output, batch_first=first), *states]

    both(packed, np.concatenate([LINE, LINE[:1] * 2]) if options.get("batch_first") else LINE)


def test_losses():
    F = lambda lib: lib.nn.functional  # noqa: E731
    target = rng.normal(size=ROWS.shape)
    signs = np.where(target > 0, 1.0, 0.0)
    for reduction in ("none", "mean", "sum"):
        both(lambda lib, x: F(lib).multi_margin_loss(x, lib.tensor(CLASSES), reduction=reduction), ROWS)
        both(lambda lib, x: F(lib).multilabel_margin_loss(x, lib.tensor([[1, 2, -1, 0]] * 6), reduction=reduction), ROWS)
        both(lambda lib, x: F(lib).multilabel_soft_margin_loss(x, lib.tensor(signs), reduction=reduction), ROWS)
        both(lambda lib, x, y, z: F(lib).triplet_margin_with_distance_loss(x, y, z, swap=True, reduction=reduction), ROWS, target, ROWS * target)
        both(lambda lib, x, y, z: F(lib).gaussian_nll_loss(x, y, z, full=True, reduction=reduction), ROWS, target, np.abs(target) + 0.1)
        both(lambda lib, x: F(lib).poisson_nll_loss(x, lib.tensor(np.abs(target)), full=True, reduction=reduction), ROWS)
        for name in ("mse_loss", "l1_loss", "huber_loss"):
            both(lambda lib, x, y, z, name=name: getattr(F(lib), name)(x, y, reduction=reduction, weight=z), ROWS, target, np.abs(target))
        both(
            lambda lib, x: F(lib).ctc_loss(x.log_softmax(2), lib.tensor([[1, 2, 2], [3, 1, 0]]), lib.tensor([8, 6]), lib.tensor([3, 2]), reduction=reduction),
            rng.normal(size=(8, 2, 4)),
        )
    both(lambda lib, x: F(lib).kl_div(x, lib.tensor(0.3, dtype=lib.float64), reduction="batchmean"), np.array(0.7))


def test_adaptive_softmax():
    layers = pair(lambda lib: lib.nn.AdaptiveLogSoftmaxWithLoss(4, 10, [2, 5], div_value=2.0, head_bias=True))
    both(lambda lib, x: list(layers[LIBRARIES.index(lib)](x, lib.tensor([0, 9, 4, 1, 5, 2]))), ROWS)
    both(lambda lib, x: [layers[LIBRARIES.index(lib)].log_prob(x), layers[LIBRARIES.index(lib)].predict(x)], ROWS)


def test_sampling_images():
    for mode in ("bilinear", "nearest", "bicubic"):
        for padding in ("zeros", "border", "reflection"):
            both(
                lambda lib, x, y: lib.nn.functional.grid_sample(x, lib.nn.functional.affine_grid(y, (2, 4, 5, 3), align_corners=False), mode, padding, False),
                IMAGE, rng.normal(size=(2, 2, 3)) * 0.8,
            )

    def unpooled(lib, x):
        values, places = lib.nn.functional.max_pool2d(x, 2, return_indices=True)
        return lib.nn.functional.max_unpool2d(values, places, 2)

    both(unpooled, IMAGE)


def test_random_layers():
    x = rustorch.ones(200, 50)
    for name in ("AlphaDropout", "FeatureAlphaDropout", "RReLU"):
        layer = getattr(rustorch.nn, name)()
        assert layer(-x).unique().numel() > 1
        assert layer.eval()(-x).unique().numel() == 1
    for dims in (2, 3):
        layer = getattr(rustorch.nn, f"FractionalMaxPool{dims}d")(2, output_size=3, return_indices=True)
        image = rustorch.randn(2, 3, *(7,) * dims)
        values, places = layer(image)
        assert rustorch.equal(image.flatten(2).gather(2, places.flatten(2)), values.flatten(2))
    shares = rustorch.nn.functional.gumbel_softmax(rustorch.randn(5, 4), hard=True)
    assert rustorch.equal(shares.sum(1), rustorch.ones(5)) and shares.unique().tolist() == [0, 1]


# Modules


def test_lazy_layers():
    states = []
    for lib in LIBRARIES:
        model = lib.nn.Sequential(lib.nn.LazyConv2d(3, 3), lib.nn.LazyBatchNorm2d(), lib.nn.Flatten(), lib.nn.LazyLinear(5))
        other = lib.nn.Sequential(lib.nn.LazyConv2d(3, 3), lib.nn.LazyBatchNorm2d(), lib.nn.Flatten(), lib.nn.LazyLinear(5))
        assert model[3].in_features == 0 and lib.nn.parameter.is_lazy(model[3].weight)
        with pytest.raises(ValueError, match="uninitialized"):
            model[3].weight + 1
        model(lib.ones(2, 4, 6, 6))
        other.load_state_dict(model.state_dict())
        states.append((repr(model), type(model[3]).__name__, [tuple(value.shape) for value in other.state_dict().values()]))
    assert states[0] == states[1]


def test_forward_hooks():
    logs = []
    for lib in LIBRARIES:
        log, layer = [], lib.nn.Linear(2, 1, bias=False)
        lib.nn.init.ones_(layer.weight)
        layer.register_forward_pre_hook(lambda module, args: log.append("second"))
        layer.register_forward_pre_hook(lambda module, args, options: ((args[0] * 2,), options), with_kwargs=True)
        layer.register_forward_pre_hook(lambda module, args: log.append("first"), prepend=True)
        handle = layer.register_forward_hook(lambda module, args, result: result + 1)
        layer.register_forward_hook(lambda module, args, options, result: log.append((sorted(options), result is None)), with_kwargs=True, always_call=True)
        log.append(layer(lib.ones(1, 2)).tolist())
        handle.remove()
        log.append(layer(lib.ones(1, 2)).tolist())
        with pytest.raises((RuntimeError, ValueError)):
            layer(lib.ones(1, 3))
        logs.append(log)
    assert logs[0] == logs[1]


def with_extra_state(lib):
    class Counter(lib.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight, self.count = lib.nn.Parameter(lib.ones(2)), 3
            self.short = lib.nn.Buffer(lib.zeros(1), persistent=False)
            self.long = lib.nn.Buffer(lib.zeros(1))

        def get_extra_state(self):
            return {"count": self.count}

        def set_extra_state(self, state):
            self.count = state["count"]

    return lib.nn.Sequential(Counter(), lib.nn.Linear(2, 2))


def test_state_hooks_and_extra_state():
    logs = []
    for lib in LIBRARIES:
        log, model = [], with_extra_state(lib)
        log.append([list(model.state_dict()), [name for name, _ in model.named_buffers()]])
        model[0].count = 8
        state, other = model.state_dict(), with_extra_state(lib)
        other.load_state_dict(state)
        log.append(other[0].count)
        del state["0._extra_state"]
        log.append(other.load_state_dict(state, strict=False).missing_keys)
        with pytest.raises(RuntimeError, match="_extra_state"):
            other.load_state_dict(state)
        model.register_state_dict_pre_hook(lambda module, prefix, keep: log.append((prefix, keep)))
        model.register_state_dict_post_hook(lambda module, state, prefix, meta: state.move_to_end("0.weight"))
        model.register_load_state_dict_pre_hook(lambda module, state, prefix, *rest: state.update({"1.bias": lib.ones(2)}))
        model.register_load_state_dict_post_hook(lambda module, keys: log.append(keys.missing_keys))
        state = model.state_dict()
        log.append(list(state))
        model.load_state_dict(state)
        log.append(model[1].bias.tolist())
        logs.append(log)
    assert logs[0] == logs[1]


def test_loading_with_assign_and_kept_variables():
    for lib in LIBRARIES:
        model = lib.nn.Linear(2, 2)
        new = {"weight": lib.ones(2, 2, dtype=lib.float64), "bias": lib.ones(2, dtype=lib.float64)}
        model.load_state_dict(new, assign=True)
        assert model.weight.dtype == lib.float64 and isinstance(model.weight, lib.nn.Parameter)
        new["weight"][0, 0] = 5
        assert model.weight[0, 0].item() == 5
        assert model.state_dict(keep_vars=True)["weight"] is model.weight
        shared = lib.nn.ModuleList([model, model])
        assert len(list(shared.named_parameters())) == 2 and len(list(shared.named_parameters(remove_duplicate=False))) == 4
        shared.set_submodule("0", lib.nn.Identity())
        assert repr(shared[0]) == "Identity()"


def test_added_attributes_of_tensors():
    results = []
    for lib in LIBRARIES:
        found = []
        for value in (lib.ones(2), lib.nn.Parameter(lib.ones(2)), lib.nn.Buffer(lib.ones(2), persistent=False)):
            value.tag = [3]
            for copied in (copy.copy(value), copy.deepcopy(value), pickle.loads(pickle.dumps(value))):
                found.append((type(copied).__name__, copied.__dict__, getattr(copied, "tag", None) is value.tag, copied.tolist()))
        model = lib.nn.Module()
        model.buffer = copy.deepcopy(lib.nn.Buffer(lib.ones(1)))
        found.append(list(model.state_dict()))
        results.append(found)
    assert results[0] == results[1]
    value = rustorch.ones(1)
    value.itself = value
    copied = copy.deepcopy(value)
    assert copied.itself is copied


def test_a_buffer_that_becomes_a_parameter_is_saved():
    for lib in LIBRARIES:
        for change in (lambda model: delattr(model, "weight"), lambda model: model.register_parameter("weight", None)):
            model = lib.nn.Module()
            model.register_buffer("weight", lib.ones(1), persistent=False)
            if lib is torch:
                del model.weight
            else:
                change(model)
            model.weight = lib.nn.Parameter(lib.ones(1))
            assert list(model.state_dict()) == list(model.state_dict(keep_vars=True)) == ["weight"]


def test_calls_with_other_parameters():
    results = []
    for lib in LIBRARIES:
        model = lib.nn.Sequential(lib.nn.Linear(2, 2), lib.nn.BatchNorm1d(2))
        weight = lib.full((2, 2), 0.5, requires_grad=True)
        before = model[0].weight
        state = {"0.weight": weight, "0.bias": lib.ones(2), "1.weight": lib.ones(2), "1.bias": lib.ones(2)}
        output = lib.func.functional_call(model, state, (lib.tensor([[1.0, 2.0], [3.0, 5.0]]),))
        (output * output).sum().backward()
        assert model[0].weight is before and before.grad is None
        results.append([output, weight.grad])
        with pytest.raises(RuntimeError, match="nothing"):
            lib.func.functional_call(model, {"nothing": weight}, (lib.ones(2, 2),), strict=True)
    for expected, actual in zip(*results):
        np.testing.assert_allclose(actual.detach().numpy(), expected.detach().numpy(), atol=1e-4)


# rustorch.nn.utils


@pytest.mark.parametrize("build", [
    lambda lib: lib.nn.utils.weight_norm(lib.nn.Linear(4, 3)), lambda lib: lib.nn.utils.weight_norm(lib.nn.Linear(4, 3), dim=None),
    lambda lib: lib.nn.utils.spectral_norm(lib.nn.Linear(4, 3), n_power_iterations=2),
    lambda lib: lib.nn.utils.parametrizations.weight_norm(lib.nn.Linear(4, 3), dim=1), lambda lib: lib.nn.utils.parametrizations.spectral_norm(lib.nn.Linear(4, 3)),
])
@pytest.mark.filterwarnings("ignore")
def test_normalized_weights(build):
    layers = pair(build)
    assert repr(layers[0]) == repr(layers[1])
    for training in (True, True, False):
        for layer in layers:
            layer.train(training)
        both(lambda lib, x: layers[LIBRARIES.index(lib)](x), ROWS)
        same_state(*layers)
    for left, right in zip(*(layer.parameters() for layer in layers)):
        compare(left.grad, right.grad)


@pytest.mark.filterwarnings("ignore")
def test_normalization_can_be_removed():
    for lib in LIBRARIES:
        tools = lib.nn.utils
        for add, remove in ((tools.weight_norm, tools.remove_weight_norm), (tools.spectral_norm, tools.remove_spectral_norm)):
            layer = add(lib.nn.Linear(4, 3)).eval()
            before = layer(lib.ones(1, 4))
            with pytest.raises(RuntimeError, match="Cannot register two"):
                add(layer)
            remove(layer)
            assert sorted(layer.state_dict()) == ["bias", "weight"] and lib.allclose(layer(lib.ones(1, 4)), before, atol=1e-5)
            with pytest.raises(ValueError, match="not found"):
                remove(layer)


def test_parametrizations():
    logs = []
    for lib in LIBRARIES:
        tools, log = lib.nn.utils.parametrize, []

        class Symmetric(lib.nn.Module):
            def forward(self, x):
                return x.triu() + x.triu(1).t()

            def right_inverse(self, x):
                return x.triu()

        class Double(lib.nn.Module):
            def forward(self, x):
                return x * 2

        class Wrong(lib.nn.Module):
            def forward(self, x):
                return x[:1]

        layer = lib.nn.Linear(3, 3)
        lib.nn.init.ones_(layer.weight)
        tools.register_parametrization(layer, "weight", Symmetric())
        log.append(repr(layer))
        log.append([name for name, _ in layer.named_parameters()])
        layer.weight = lib.arange(9.0).reshape(3, 3)
        log.append(layer.weight.tolist())
        tools.register_parametrization(layer, "weight", Double())
        log.append(layer.weight.tolist())
        with pytest.raises(ValueError, match="may not change the shape"):
            tools.register_parametrization(layer, "weight", Wrong())
        with pytest.raises(RuntimeError, match="right_inverse"):
            layer.weight = lib.ones(3, 3)
        with tools.cached():
            assert layer.weight is layer.weight
        with pytest.raises(RuntimeError, match="state_dict"):
            pickle.dumps(layer)
        copied = copy.deepcopy(layer)
        layer.weight.sum().backward()
        log.append(layer.parametrizations.weight.original.grad.tolist())
        assert tools.is_parametrized(layer, "weight") and tools.type_before_parametrizations(layer) is lib.nn.Linear
        tools.remove_parametrizations(layer, "weight")
        assert type(layer) is lib.nn.Linear and not tools.is_parametrized(layer) and tools.is_parametrized(copied)
        log.append(layer.weight.tolist())
        if lib is rustorch:  # In PyTorch, the copy loses its weight together with the original.
            assert copied.weight.tolist() == layer.weight.tolist()
        logs.append(log)
    assert logs[0] == logs[1]


@pytest.mark.parametrize("change", [
    lambda prune, layer: prune.l1_unstructured(layer, "weight", 0.3), lambda prune, layer: prune.l1_unstructured(layer, "weight", 5),
    lambda prune, layer: prune.ln_structured(layer, "weight", 1, 2, 1), lambda prune, layer: prune.identity(layer, "bias"),
    lambda prune, layer: prune.ln_structured(prune.l1_unstructured(layer, "weight", 4), "weight", 0.4, 1, 0),
    lambda prune, layer: prune.l1_unstructured(prune.l1_unstructured(layer, "weight", 4), "weight", 0.5),
    lambda prune, layer: prune.global_unstructured([(layer, "weight"), (layer, "bias")], prune.L1Unstructured, amount=0.5),
])
def test_pruning(change):
    layers = pair(lambda lib: lib.nn.Linear(4, 3))
    for lib, layer in zip(LIBRARIES, layers):
        change(lib.nn.utils.prune, layer)
        assert lib.nn.utils.prune.is_pruned(layer)
    same_state(*layers)
    both(lambda lib, x: layers[LIBRARIES.index(lib)](x), ROWS)
    for lib, layer in zip(LIBRARIES, layers):
        for name in ("weight", "bias"):
            if hasattr(layer, f"{name}_mask"):
                lib.nn.utils.prune.remove(layer, name)
        assert not lib.nn.utils.prune.is_pruned(layer)
    assert sorted(layers[0].state_dict()) == sorted(layers[1].state_dict()) == ["bias", "weight"]
    for name in ("weight", "bias"):
        compare(getattr(layers[0], name), getattr(layers[1], name))


def test_random_pruning():
    prune = rustorch.nn.utils.prune
    layer = prune.random_unstructured(rustorch.nn.Linear(10, 10), "weight", 0.25)
    assert (layer.weight_mask == 0).sum().item() == 25
    layer = prune.random_structured(rustorch.nn.Linear(10, 10), "weight", 3, 0)
    assert sorted(layer.weight_mask.sum(1).tolist()) == [0] * 3 + [10] * 7
    with pytest.raises(ValueError, match="smaller than the number"):
        prune.l1_unstructured(rustorch.nn.Linear(2, 2), "weight", 9)


def test_layers_with_their_normalization():
    for build, norm, transpose, x in (
        (lambda lib: lib.nn.Conv2d(4, 3, 3), "BatchNorm2d", False, IMAGE), (lambda lib: lib.nn.ConvTranspose2d(4, 3, 3), "BatchNorm2d", True, IMAGE),
        (lambda lib: lib.nn.Linear(4, 3, bias=False), "BatchNorm1d", None, ROWS),
    ):
        layer, normalize = build(rustorch).double(), getattr(rustorch.nn, norm)(3).double()
        normalize(layer(rustorch.tensor(x)))
        layer.eval(), normalize.eval()
        tools = rustorch.nn.utils
        fused = tools.fuse_linear_bn_eval(layer, normalize) if transpose is None else tools.fuse_conv_bn_eval(layer, normalize, transpose)
        assert rustorch.allclose(fused(rustorch.tensor(x)), normalize(layer(rustorch.tensor(x))), atol=1e-12)


def test_starting_weights():
    init = rustorch.nn.init
    for shape in ((3, 5), (5, 3), (4, 2, 3)):
        weight = init.orthogonal_(rustorch.empty(*shape, dtype=rustorch.float64), gain=2).flatten(1)
        small = weight @ weight.t() if weight.shape[0] <= weight.shape[1] else weight.t() @ weight
        assert rustorch.allclose(small, 4 * rustorch.eye(len(small), dtype=rustorch.float64), atol=1e-12)
    assert (init.sparse_(rustorch.empty(10, 4), 0.25) == 0).sum(0).tolist() == [3] * 4


def test_total_norm():
    values = []
    for lib in LIBRARIES:
        parameters = [lib.ones(3, requires_grad=True), lib.ones(2, 2, requires_grad=True)]
        ((parameters[0] * 3).sum() + (parameters[1] * 4).sum()).backward()
        total = lib.nn.utils.get_total_norm([parameter.grad for parameter in parameters])
        lib.nn.utils.clip_grads_with_norm_(parameters, 1.0, total)
        values.append([total.item(), *(parameter.grad.flatten()[0].item() for parameter in parameters)])
    np.testing.assert_allclose(*values, rtol=1e-6)


def nothing(*args):
    """At the top of the file, so that pickle finds it."""


def test_hooks_after_saving_can_be_pickled():
    for lib in LIBRARIES:
        layer = lib.nn.Linear(2, 2)
        layer.register_state_dict_post_hook(nothing)
        assert list(pickle.loads(pickle.dumps(layer)).state_dict()) == ["weight", "bias"]


def test_hooks_after_loading():
    for lib in LIBRARIES:
        model = lib.nn.Sequential(lib.nn.Linear(1, 1), lib.nn.Sequential(lib.nn.Linear(1, 1)))
        order = []
        for name, part in model.named_modules():
            part.register_load_state_dict_post_hook(lambda module, keys, name=name: order.append(name))
        model.load_state_dict(model.state_dict())
        assert order == ["0", "1.0", "1", ""]
        state = model.state_dict()
        del state["0.bias"]
        with pytest.raises(RuntimeError, match="Missing key.*0.bias"):
            model.load_state_dict(state)
        model.register_load_state_dict_post_hook(lambda module, keys: keys.missing_keys.clear())
        assert model.load_state_dict(state).missing_keys == []
        model.register_load_state_dict_post_hook(lambda module, keys: keys)
        with pytest.raises(AssertionError):
            model.load_state_dict(state)


def test_old_loss_options_by_position():
    results = []
    for lib in LIBRARIES:
        nn, x, y = lib.nn, lib.zeros(4), lib.ones(4)
        layers = [nn.MSELoss(False), nn.L1Loss(False, True), nn.L1Loss(None, False), nn.CrossEntropyLoss(None, False), nn.TripletMarginLoss(1.0, 2.0, 1e-6, False, False), nn.KLDivLoss(False), nn.SoftMarginLoss(None, False)]
        results.append([lib.nn.functional.mse_loss(x, y, False).item(), *(layer.reduction for layer in layers)])
        with pytest.raises(TypeError):
            nn.MSELoss(False, size_average=True)
    assert results[0] == results[1] == [4.0, "sum", "sum", "none", "sum", "sum", "sum", "none"]


def test_layers_show_their_arguments():
    for name in ("KLDivLoss", "MaxPool2d", "AvgPool3d", "Softmax", "Threshold", "CTCLoss", "Fold", "GELU"):
        expected, actual = (list(inspect.signature(getattr(lib.nn, name)).parameters) for lib in LIBRARIES)
        assert actual == expected
    for lib in LIBRARIES:
        for args, options in (((1,), {"dim": 1}), ((1, 2), {}), ((), {"other": 1})):
            with pytest.raises(TypeError):
                lib.nn.Softmax(*args, **options)
        with pytest.raises(TypeError, match="kernel_size"):
            lib.nn.MaxPool2d()


def test_tied_weights_with_two_values():
    for lib in LIBRARIES:
        model = lib.nn.Sequential(lib.nn.Linear(2, 2, bias=False), lib.nn.Linear(2, 2, bias=False))
        model[1].weight = model[0].weight
        one, x = lib.eye(2), lib.ones(1, 2)
        assert lib.func.functional_call(model, {"0.weight": 3 * one}, x).tolist() == [[9, 9]]
        assert lib.func.functional_call(model, {"0.weight": one, "1.weight": one}, x).tolist() == [[1, 1]]
        with pytest.raises(ValueError, match="tied"):
            lib.func.functional_call(model, {"0.weight": one, "1.weight": 2 * one}, x)
        different = lib.func.functional_call(model, {"0.weight": one, "1.weight": 2 * one}, x, tie_weights=False)
        assert different.tolist() == [[2, 2]]


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("size", [(2, 2), (3, 5), (7, 2), (1, 3)])
def test_antialias_with_aligned_corners(mode, size):
    results = []
    for lib in LIBRARIES:
        x = (lib.arange(30, dtype=lib.float64).reshape(1, 1, 5, 6) ** 1.3).requires_grad_()
        y = lib.nn.functional.interpolate(x, size=size, mode=mode, antialias=True, align_corners=True)
        (y * y).sum().backward()
        results.append((y.detach().numpy(), x.grad.numpy()))
    np.testing.assert_allclose(results[1][0], results[0][0], rtol=1e-12)
    np.testing.assert_allclose(results[1][1], results[0][1], rtol=1e-11, atol=1e-11)


def test_lazy_linear_with_loaded_weights():
    for lib in LIBRARIES:
        layer = lib.nn.LazyLinear(2)
        layer.load_state_dict(lib.nn.Linear(4, 2).state_dict())
        layer(lib.ones(1, 4))
        assert repr(layer) == "Linear(in_features=4, out_features=2, bias=True)"


@pytest.mark.parametrize("name", ["Conv3d", "ConvTranspose3d"])
def test_random_weights_for_a_seed(name):
    """Also the numbers after them."""
    results = []
    for lib in (torch, rustorch):
        lib.manual_seed(0)
        layer = getattr(lib.nn, name)(2, 4, 2)
        results.append([value.detach().numpy() for value in (layer.weight, layer.bias, lib.rand(3))])
    for want, found in zip(*results):
        np.testing.assert_allclose(found, want, rtol=1e-5)
