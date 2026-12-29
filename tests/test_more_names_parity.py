"""More operations, layers, optimizers and schedules, compared with official PyTorch 2.9.1."""

import copy
import math

import numpy
import pytest
import rustorch
import torch
from test_batch_norm_parity import compare
from test_everyday_parity import LIBRARIES, both, flat

IMAGE = [((i * 37) % 23 - 11) / 7 for i in range(2 * 4 * 6 * 6)]
SEQUENCE = [((i * 29) % 19 - 9) / 6 for i in range(5 * 2 * 4)]


def functional(name, *args, **options):
    return lambda lib, x: getattr(lib.nn.functional, name)(x, *args, **options)


OPERATIONS = {
    "remainder": lambda lib, x: x % 0.7, "remainder_negative": lambda lib, x: x % -0.7, "fmod": lambda lib, x: x.fmod(0.7),
    "remainder_tensor": lambda lib, x: lib.remainder(x, x * x + 1), "tan": lambda lib, x: x.tan(), "atan": lambda lib, x: lib.atan(x), "log2": lambda lib, x: (x * x + 1).log2(),
    "log10": lambda lib, x: (x * x + 1).log10(), "log1p": lambda lib, x: lib.log1p(x * x), "expm1": lambda lib, x: x.expm1(), "sinh": lambda lib, x: x.sinh(), "cosh": lambda lib, x: x.cosh(),
    "rsqrt": lambda lib, x: (x * x + 1).rsqrt(), "lerp": lambda lib, x: x.lerp(x * x, 0.3), "addcmul": lambda lib, x: lib.addcmul(x, x, x, value=0.5), "sign": lambda lib, x: x.sign(),
    "outer": lambda lib, x: lib.outer(x[0], x[1]), "dot": lambda lib, x: x[0].dot(x[1]), "addmm": lambda lib, x: lib.addmm(x[:, :3], x, x.t(), beta=0.5, alpha=2),
    "einsum_matmul": lambda lib, x: lib.einsum("ij,kj->ik", x, x), "einsum_trace": lambda lib, x: lib.einsum("ii->i", x[:, :3]), "einsum_sum": lambda lib, x: lib.einsum("ij->", x),
    "einsum_batch": lambda lib, x: lib.einsum("bij,bjk->bik", x.reshape(2, 2, 3), x.reshape(2, 3, 2)), "einsum_three": lambda lib, x: lib.einsum("ij,kj,kl->il", x, x, x),
    "einsum_dots": lambda lib, x: lib.einsum("...i,...i->...", x, x), "einsum_implicit": lambda lib, x: lib.einsum("ba", x), "einsum_outer": lambda lib, x: lib.einsum("i,j->ji", x[0], x[1]),
    "movedim": lambda lib, x: x.reshape(2, 3, 2).movedim(0, -1), "unflatten": lambda lib, x: x.unflatten(1, (2, 2)), "tile": lambda lib, x: x.tile((2, 1)), "unbind": lambda lib, x: x.unbind(1),
    "narrow": lambda lib, x: x.narrow(1, 1, 2), "select": lambda lib, x: x.select(1, 2), "flip": lambda lib, x: x.flip(0, 1), "roll": lambda lib, x: x.roll(1, 0), "roll_flat": lambda lib, x: lib.roll(x, 5),
    "rot90": lambda lib, x: lib.rot90(x), "repeat_interleave": lambda lib, x: x.repeat_interleave(2, 1), "unfold": lambda lib, x: x.unfold(1, 2, 1), "hstack": lambda lib, x: lib.hstack([x, x]),
    "vstack": lambda lib, x: lib.vstack([x, x[0]]), "diagonal": lambda lib, x: x.diagonal(1), "diagonal_low": lambda lib, x: x.diagonal(-1), "diag": lambda lib, x: lib.diag(x[0], 1),
    "trace": lambda lib, x: lib.trace(x[:, :3]), "index_select": lambda lib, x: x.index_select(1, lib.tensor([3, 0, 0])), "masked_select": lambda lib, x: x.masked_select(x > 0),
    "take_along_dim": lambda lib, x: lib.take_along_dim(x, x.argsort(1), 1), "scatter": lambda lib, x: x.scatter(1, lib.tensor([[0], [2], [1]]), 1.5),
    "scatter_source": lambda lib, x: (x * 2).scatter(1, lib.tensor([[0, 1, 2, 3], [2, 3, 1, 0], [1, 0, 3, 2]]), x), "cumsum": lambda lib, x: x.cumsum(1), "cumsum_first": lambda lib, x: lib.cumsum(x, 0),
    "cumprod": lambda lib, x: x.cumprod(1), "logsumexp": lambda lib, x: x.logsumexp(1), "logsumexp_keep": lambda lib, x: lib.logsumexp(x, (0, 1), keepdim=True), "median": lambda lib, x: x.median(),
    "median_dim": lambda lib, x: x.median(1), "kthvalue": lambda lib, x: x.kthvalue(2, 1), "quantile": lambda lib, x: x.quantile(0.3), "quantile_dim": lambda lib, x: x.quantile(0.6, 1),
    "var_mean": lambda lib, x: lib.var_mean(x, 1), "cdist": lambda lib, x: lib.cdist(x, x + 1), "axis": lambda lib, x: x.sum(axis=1), "clamp_min": lambda lib, x: x.clamp_min(0.1),
    "nan_to_num": lambda lib, x: lib.nan_to_num(x), "in_place_add": lambda lib, x: (x * 2).add_(x, alpha=3), "in_place_mul": lambda lib, x: (x * 2).mul_(x), "relu_": lambda lib, x: (x * 2).relu_(),
    "clamp_": lambda lib, x: (x * 2).clamp_(-1, 1), "exp_": lambda lib, x: (x / 2).exp_(), "masked_fill_": lambda lib, x: (x * 2).masked_fill_(x > 1, 0.5), "f_relu_": lambda lib, x: lib.nn.functional.relu_(x * 2),
    "selu": functional("selu"), "celu": functional("celu", 0.7), "mish": functional("mish"), "glu": functional("glu", 1), "logsigmoid": functional("logsigmoid"), "softsign": functional("softsign"),
    "softmin": functional("softmin", dim=1), "tanhshrink": functional("tanhshrink"), "hardshrink": functional("hardshrink", 0.6), "softshrink": functional("softshrink", 0.6),
    "threshold": functional("threshold", 0.3, 9.0), "similarity": lambda lib, x: lib.nn.functional.cosine_similarity(x, x * x + 1), "distance": lambda lib, x: lib.nn.functional.pairwise_distance(x, x * 2),
    "attention": lambda lib, x: lib.nn.functional.scaled_dot_product_attention(x, x, x), "attention_causal": lambda lib, x: lib.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True),
}


@pytest.mark.parametrize("name", OPERATIONS)
def test_operations(name):
    both(OPERATIONS[name])


def identity(lib, x):
    y = x * 2
    y += x
    y -= 1
    y *= x.detach()
    y /= 3
    return y


def rows(lib, x):
    y = lib.zeros(3, 4, dtype=lib.float64)
    for index in range(3):
        y[index] = x[index] * (index + 1)
    y[1, 2:] = 7.0
    y[lib.tensor([0, 2]), 0] = x[1, :2]
    y[:, 3] = x[0, 0]
    y[x > 3] = 1.0
    return y * x


@pytest.mark.parametrize("run", [identity, rows])
def test_in_place_operations_keep_gradients(run):
    both(run)


def test_in_place_operations_never_lose_a_change_silently():
    """PyTorch changes both tensors. Rustorch cannot record that yet, so it must be an error."""
    for change in (
        lambda y: y[0].add_(1), lambda y: y.view(-1).add_(1), lambda y: y.t().__setitem__(0, 5.0), lambda y: [y[0], y.add_(1)], lambda y: [y.detach(), y.mul_(2)],
        lambda y: [y.view(-1), y.__setitem__(0, 1.0)], lambda y: y[0].relu_(),
    ):
        y = rustorch.ones(2, 3, requires_grad=True) * 2
        with pytest.raises(ValueError, match="shares its memory"):
            change(y)
        assert y.tolist() == [[2.0] * 3] * 2
    for lib in LIBRARIES:
        with pytest.raises((RuntimeError, ValueError), match="leaf Variable that requires grad"):
            lib.ones(2, requires_grad=True).add_(1)
        with lib.no_grad():
            x = lib.ones(2, 3, requires_grad=True)
            x[0].add_(1)
        assert x.tolist() == [[2.0] * 3, [1.0] * 3]


CONSTANT = {
    "floordiv": lambda lib, x: [x // 0.7, x // -2, 5 // (x * x + 1), lib.floor_divide(x, x * x + 1)], "integers": lambda lib, x: [(x * 9).long() // 4, (x * 9).long() % -4, lib.fmod((x * 9).long(), 4), 7 % ((x * 9).long().abs() + 1)],
    "trunc": lambda lib, x: [x.trunc(), x.frac()], "nonzero": lambda lib, x: [x.nonzero(), *lib.where(x > 0), x.count_nonzero(), x.count_nonzero(1)], "bincount": lambda lib, x: [lib.bincount((x * x).long().reshape(-1)), 5.3 % (x * x + 1)],
    "unique": lambda lib, x: lib.unique((x * 2).round(), return_inverse=True, return_counts=True), "mode": lambda lib, x: [x.round().mode(1).values, (x > 0).long().mode(1).values],
    "meshgrid": lambda lib, x: [*lib.meshgrid(x[0], x[:, 0], indexing="ij"), *lib.meshgrid(x[0], x[:, 0], indexing="xy")], "indices": lambda lib, x: [lib.tril_indices(3, 4), lib.triu_indices(3, 3, 1)],
    "integer_sum": lambda lib, x: [(x > 0).cumsum(1), (x > 0).sum(dtype=lib.float64)], "scatter_": lambda lib, x: lib.zeros(3, 5).scatter_(1, lib.tensor([[1], [0], [4]]), 1),
    "xor": lambda lib, x: lib.logical_xor(x, x > 1), "quantiles": lambda lib, x: x.quantile(lib.tensor([0.1, 0.5], dtype=lib.float64), 0), "split": lambda lib, x: lib.tensor_split(x, 3, 1),
    "logspace": lambda lib, x: lib.logspace(0, 2, 5), "limits": lambda lib, x: [lib.finfo(lib.float32).eps, lib.finfo(lib.float64).max, lib.iinfo(lib.int64).max],
}


@pytest.mark.parametrize("name", CONSTANT)
def test_results_without_gradients(name):
    both(CONSTANT[name], gradient=False)


def test_division_of_integers_by_zero():
    for lib in LIBRARIES:
        for run in (lambda x: x // 0, lambda x: x % 0, lambda x: x // lib.tensor([1, 0])):
            with pytest.raises((RuntimeError, ValueError), match="ZeroDivisionError"):
                run(lib.tensor([1, 2]))


IMAGES = {
    "conv_reflect": lambda nn: nn.Conv2d(4, 3, 3, padding=1, padding_mode="reflect"), "conv_circular": lambda nn: nn.Conv2d(4, 3, 3, padding="same", padding_mode="circular"),
    "transpose": lambda nn: nn.ConvTranspose2d(4, 3, 2, 2), "transpose_padding": lambda nn: nn.ConvTranspose2d(4, 6, (3, 4), (2, 1), 1, (1, 0), groups=2),
    "transpose_dilation": lambda nn: nn.ConvTranspose2d(4, 2, 3, 2, 2, dilation=2, bias=False), "transpose_crop": lambda nn: nn.ConvTranspose2d(4, 2, 2, 2, 2),
    "max_ceil": lambda nn: nn.MaxPool2d(3, 2, 1, ceil_mode=True), "max_ceil4": lambda nn: nn.MaxPool2d(4, 3, ceil_mode=True), "avg_ceil": lambda nn: nn.AvgPool2d(4, 3, 1, ceil_mode=True),
    "avg_ceil_inside": lambda nn: nn.AvgPool2d(4, 3, 1, ceil_mode=True, count_include_pad=False), "avg_divisor": lambda nn: nn.AvgPool2d(2, divisor_override=3),
    "adaptive_max": lambda nn: nn.AdaptiveMaxPool2d((4, 1)), "group_norm": lambda nn: nn.GroupNorm(2, 4), "instance_norm": lambda nn: nn.InstanceNorm2d(4), "instance_affine": lambda nn: nn.InstanceNorm2d(4, affine=True),
    "nearest": lambda nn: nn.Upsample(scale_factor=2), "nearest_size": lambda nn: nn.Upsample(size=(9, 4)), "nearest_share": lambda nn: nn.Upsample(scale_factor=1.7), "exact": lambda nn: nn.Upsample(size=9, mode="nearest-exact"),
    "bilinear": lambda nn: nn.Upsample(scale_factor=2, mode="bilinear"), "bilinear_corners": lambda nn: nn.Upsample(size=(9, 5), mode="bilinear", align_corners=True),
    "bilinear_share": lambda nn: nn.Upsample(scale_factor=0.7, mode="bilinear"), "shuffle": lambda nn: nn.PixelShuffle(2), "unshuffle": lambda nn: nn.PixelUnshuffle(3), "unfold": lambda nn: nn.Unfold(2, stride=2, padding=1),
    "reflection": lambda nn: nn.ReflectionPad2d((1, 2, 3, 0)), "replication": lambda nn: nn.ReplicationPad2d(2), "circular": lambda nn: nn.CircularPad2d(1), "constant": lambda nn: nn.ConstantPad2d(1, 2.5),
    "softmax2d": lambda nn: nn.Softmax2d(), "prelu": lambda nn: nn.PReLU(4), "prelu_one": lambda nn: nn.PReLU(), "unflatten": lambda nn: nn.Unflatten(1, (2, 2)),
}
LINES = {
    "conv1d": lambda nn: nn.Conv1d(4, 6, 3, 2, 1, groups=2), "conv1d_same": lambda nn: nn.Conv1d(4, 2, 3, padding="same", dilation=2), "transpose1d": lambda nn: nn.ConvTranspose1d(4, 3, 3, 2, 1, 1),
    "conv1d_replicate": lambda nn: nn.Conv1d(4, 2, 3, padding=1, padding_mode="replicate"), "max1d": lambda nn: nn.MaxPool1d(3, 2, 1), "max1d_ceil": lambda nn: nn.MaxPool1d(4, 3, ceil_mode=True), "avg1d": lambda nn: nn.AvgPool1d(2),
    "adaptive_avg1d": lambda nn: nn.AdaptiveAvgPool1d(5), "adaptive_max1d": lambda nn: nn.AdaptiveMaxPool1d(5), "linear": lambda nn: nn.Upsample(scale_factor=2, mode="linear"), "instance1d": lambda nn: nn.InstanceNorm1d(4),
    "group1d": lambda nn: nn.GroupNorm(4, 4), "dropout": lambda nn: nn.Dropout1d(0.0),
}


def run_layer(make, shape, data=IMAGE, pick=lambda result: result):
    """The text, starting weights, results and gradients of a layer made with the same seed."""
    results, texts = [], []
    for lib in LIBRARIES:
        lib.manual_seed(3)
        layer = make(lib.nn)
        texts.append(repr(layer))
        x = lib.tensor(data[: math.prod(shape)], dtype=lib.float32).reshape(*shape).requires_grad_()
        out = flat(result := pick(layer(x)), lib)
        first = result[0] if isinstance(result, tuple) else result
        (first * first * 0.5 + first).sum().backward()
        results.append([*out, x.grad, *(p.detach() for p in layer.parameters()), *(p.grad for p in layer.parameters() if p.grad is not None)])
    assert texts[0] == texts[1]
    compare(results, 2e-5)


@pytest.mark.parametrize("name", IMAGES)
def test_image_layers(name):
    run_layer(IMAGES[name], (2, 4, 6, 6))


@pytest.mark.parametrize("name", LINES)
def test_line_layers(name):
    run_layer(LINES[name], (2, 4, 9))


RECURRENT = {
    "rnn": lambda nn: nn.RNN(4, 3), "rnn_relu": lambda nn: nn.RNN(4, 3, nonlinearity="relu"), "lstm": lambda nn: nn.LSTM(4, 3), "lstm_deep": lambda nn: nn.LSTM(4, 3, num_layers=2, batch_first=True),
    "lstm_both": lambda nn: nn.LSTM(4, 3, 2, bidirectional=True), "gru": lambda nn: nn.GRU(4, 3), "gru_both": lambda nn: nn.GRU(4, 3, bidirectional=True, bias=False),
}


@pytest.mark.parametrize("name", RECURRENT)
def test_recurrent_layers(name):
    run_layer(RECURRENT[name], (5, 2, 4), SEQUENCE)
    run_layer(RECURRENT[name], (5, 4), SEQUENCE)


def test_recurrent_layers_continue_from_a_state():
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(0)
        layer = lib.nn.LSTM(4, 3)
        x = lib.tensor(SEQUENCE, dtype=lib.float32).reshape(5, 2, 4)
        whole, _ = layer(x)
        first, state = layer(x[:2])
        second, _ = layer(x[2:], state)
        results.append(flat([whole, first, second], lib))
    compare(results, 1e-6)


@pytest.mark.parametrize("options", [{}, {"batch_first": True}, {"bias": False}])
def test_attention(options):
    run_layer(lambda nn: Attend(nn.MultiheadAttention(4, 2, **options)), (5, 2, 4), SEQUENCE)


class Attend:
    """Attention of a sequence to itself, called with one argument."""

    def __init__(self, layer):
        self.layer, self.parameters = layer, layer.parameters

    def __repr__(self):
        return ""

    def __call__(self, x):
        return self.layer(x, x, x)


@pytest.mark.parametrize("options", [{}, {"norm_first": True, "activation": "gelu"}, {"batch_first": True}])
def test_transformer_encoder(options):
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(1)
        layer = lib.nn.TransformerEncoderLayer(4, 2, 8, dropout=0.0, **options)
        model = lib.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False) if lib is torch else lib.nn.TransformerEncoder(layer, 2)
        x = lib.tensor(SEQUENCE, dtype=lib.float32).reshape(5, 2, 4)
        length = 2 if options.get("batch_first") else 5
        mask = lib.nn.Transformer.generate_square_subsequent_mask(length)
        out = model(x, mask=mask)
        out.square().sum().backward()
        results.append([out.detach(), *(p.grad for p in model.parameters())])
    compare(results, 2e-5)


TRANSFORMERS = {
    "plain": {}, "norm_first": {"norm_first": True, "activation": "gelu"}, "batch_first": {"batch_first": True}, "no_bias": {"bias": False},
}


@pytest.mark.parametrize("masks", ["none", "numbers", "bool"])
@pytest.mark.parametrize("name", TRANSFORMERS)
def test_transformer(name, masks):
    options, results = TRANSFORMERS[name], []
    for lib in LIBRARIES:
        lib.manual_seed(1)
        model = lib.nn.Transformer(4, 2, 2, 2, 8, dropout=0.0, dtype=lib.float64, **options)
        # Five letters to read, three to write, two examples.
        src = lib.tensor(SEQUENCE, dtype=lib.float64).reshape(5, 2, 4).requires_grad_()
        tgt = lib.tensor(SEQUENCE[7:31], dtype=lib.float64).reshape(3, 2, 4).requires_grad_()
        given = {}
        if masks != "none":
            causal = model.generate_square_subsequent_mask(3, dtype=lib.float64)
            padding = lib.tensor([[False] * 5, [False, False, False, True, True]])
            tgt_padding = lib.tensor([[False, False, True], [False] * 3])
            across = lib.tensor([[False, False, False, False, True]] * 3)
            if masks == "bool":
                causal = causal < 0
            else:
                padding, tgt_padding, across = (lib.zeros(m.shape, dtype=lib.float64).masked_fill(m, -math.inf) for m in (padding, tgt_padding, across))
            given = {
                "tgt_mask": causal, "memory_mask": across, "src_key_padding_mask": padding, "tgt_key_padding_mask": tgt_padding,
                "memory_key_padding_mask": padding, "tgt_is_causal": True,
            }
        out = model(*(x.transpose(0, 1) if options.get("batch_first") else x for x in (src, tgt)), **given)
        out.square().sum().backward()
        names = [name for name, _ in model.named_parameters()]
        results.append(([out.detach(), src.grad, tgt.grad, *(p.grad for p in model.parameters())], names))
    assert results[0][1] == results[1][1]
    compare([tensors for tensors, _ in results], 1e-10)


def test_transformer_parts():
    results = []
    for lib in LIBRARIES:
        nn = lib.nn
        lib.manual_seed(1)
        layer = nn.TransformerDecoderLayer(4, 2, 8, dropout=0.0, activation=lib.tanh, dtype=lib.float64)
        decoder = nn.TransformerDecoder(layer, 2)
        model = nn.Transformer(4, 2, 1, dim_feedforward=8, dropout=0.0, custom_decoder=decoder, dtype=lib.float64)
        src = lib.tensor(SEQUENCE, dtype=lib.float64).reshape(5, 2, 4)
        assert model.decoder is decoder and not isinstance(layer, nn.TransformerEncoderLayer)
        # One example without a batch gives what it gives in a batch.
        alone, whole = model(src[:, 0], src[:3, 0]), model(src, src[:3])
        assert (alone - whole[:, 0]).abs().max().item() < 1e-12
        results.append([whole.detach(), layer(src[:3], src).detach()])
        with pytest.raises(RuntimeError, match="batch number"):
            model(src, src[:, :1])
        with pytest.raises(RuntimeError, match="feature number"):
            model(src[..., :3], src)
        with pytest.raises(RuntimeError, match="Need attn_mask"):
            model(src, src, tgt_is_causal=True)
        with pytest.raises(RuntimeError, match="Need attn_mask"):
            nn.TransformerEncoderLayer(4, 2, 8, dtype=lib.float64)(src, is_causal=True)
        with pytest.raises(RuntimeError, match="relu/gelu"):
            nn.TransformerDecoderLayer(4, 2, activation="tanh")
    compare(results, 1e-10)


WRONG_SHAPES = {
    "memory_batch": ((3, 2, 4), (5, 1, 4), {}), "memory_mixed": ((3, 2, 4), (3, 4, 4), {}), "memory_flat": ((3, 2, 4), (4, 4), {}), "tgt_flat": ((3, 4), (5, 1, 4), {}),
    "mask_row": ((3, 2, 4), (5, 2, 4), {"memory_mask": (1, 5)}), "mask_flat": ((3, 2, 4), (5, 2, 4), {"memory_mask": (5,)}), "mask_heads": ((3, 2, 4), (5, 2, 4), {"memory_mask": (2, 3, 5)}),
    "padding_swapped": ((3, 2, 4), (5, 2, 4), {"memory_key_padding_mask": (5, 2)}), "padding_short": ((3, 2, 4), (5, 2, 4), {"memory_key_padding_mask": (1, 5)}),
    "padding_single": ((3, 4), (5, 4), {"memory_key_padding_mask": (1, 5)}),
}


@pytest.mark.parametrize("name", WRONG_SHAPES)
def test_transformer_refuses_wrong_shapes(name):
    tgt, memory, masks = WRONG_SHAPES[name]
    for lib in LIBRARIES:
        layer = lib.nn.TransformerDecoderLayer(4, 2, 8)
        with pytest.raises((AssertionError, RuntimeError)):
            layer(lib.ones(tgt), lib.ones(memory), **{key: lib.zeros(shape) for key, shape in masks.items()})


def test_transformer_keeps_an_activation_layer():
    # PyTorch 2.9.1 silently changes the activation of a copied decoder layer to ReLU if it is a module.
    nn = rustorch.nn
    model = nn.Transformer(4, 2, 1, 2, 8, activation=nn.Tanh())
    assert all(isinstance(layer.activation, nn.Tanh) for part in (model.encoder, model.decoder) for layer in part.layers)


def test_transformer_loads_the_weights_of_pytorch():
    theirs = torch.nn.Transformer(4, 2, 1, 1, 8, dropout=0.0)
    ours = rustorch.nn.Transformer(4, 2, 1, 1, 8, dropout=0.0)
    ours.load_state_dict({name: rustorch.tensor(value.tolist()) for name, value in theirs.state_dict().items()})
    outs = [model(*(lib.tensor(SEQUENCE).reshape(5, 2, 4),) * 2).detach() for lib, model in ((torch, theirs), (rustorch, ours))]
    compare([[out] for out in outs], 1e-5)


LOSSES = {
    "kl": lambda F, a, b, t: F.kl_div(a.log_softmax(1), b.softmax(1), reduction="batchmean"), "kl_log": lambda F, a, b, t: F.kl_div(a.log_softmax(1), b.log_softmax(1), log_target=True, reduction="sum"),
    "triplet": lambda F, a, b, t: F.triplet_margin_loss(a, b, a * 0.5 + 1), "ranking": lambda F, a, b, t: F.margin_ranking_loss(a[:, 0], b[:, 0], t, margin=0.2),
    "cosine": lambda F, a, b, t: F.cosine_embedding_loss(a, b, t, margin=0.1), "hinge": lambda F, a, b, t: F.hinge_embedding_loss(a[:, 0], t), "soft_margin": lambda F, a, b, t: F.soft_margin_loss(a[:, 0], t),
}


@pytest.mark.parametrize("name", LOSSES)
def test_losses(name):
    def run(lib, x):
        return LOSSES[name](lib.nn.functional, x, x.detach().flip(0) + 0.3, lib.tensor([1.0, -1.0, 1.0], dtype=lib.float64))

    both(run)


OPTIMIZERS = {
    "rmsprop": lambda o, p: o.RMSprop(p, 0.01), "rmsprop_all": lambda o, p: o.RMSprop(p, 0.01, momentum=0.9, centered=True, weight_decay=0.1), "adagrad": lambda o, p: o.Adagrad(p, 0.1, lr_decay=0.1, weight_decay=0.1),
    "adadelta": lambda o, p: o.Adadelta(p, weight_decay=0.1), "adamax": lambda o, p: o.Adamax(p, 0.05, weight_decay=0.1), "nadam": lambda o, p: o.NAdam(p, 0.05, weight_decay=0.1),
    "nadam_decoupled": lambda o, p: o.NAdam(p, 0.05, weight_decay=0.1, decoupled_weight_decay=True), "radam": lambda o, p: o.RAdam(p, 0.05), "radam_decay": lambda o, p: o.RAdam(p, 0.05, weight_decay=0.1, decoupled_weight_decay=True),
}


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_optimizers(name):
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(5)
        model = lib.nn.Linear(4, 3)
        x = lib.tensor(SEQUENCE, dtype=lib.float32).reshape(10, 4)
        optimizer = OPTIMIZERS[name](lib.optim, model.parameters())
        found = []
        for step in range(9):
            if step == 5:  # A copy goes on in the same way.
                state = copy.deepcopy(optimizer.state_dict())
                model = copy.deepcopy(model)
                optimizer = OPTIMIZERS[name](lib.optim, model.parameters())
                optimizer.load_state_dict(state)
            optimizer.zero_grad()
            model(x).square().mean().backward()
            optimizer.step()
            found += [p.detach().clone() for p in model.parameters()]
        results.append(found)
    compare(results, 1e-5)


SCHEDULES = {
    "constant": lambda s, o: s.ConstantLR(o, 0.5, 3), "polynomial": lambda s, o: s.PolynomialLR(o, 6, 2.0), "multiplicative": lambda s, o: s.MultiplicativeLR(o, lambda epoch: 0.9),
    "restarts": lambda s, o: s.CosineAnnealingWarmRestarts(o, 3, 2, 0.01), "restarts_same": lambda s, o: s.CosineAnnealingWarmRestarts(o, 4),
    "sequential": lambda s, o: s.SequentialLR(o, [s.LinearLR(o, 0.1, total_iters=3), s.CosineAnnealingLR(o, 8)], [3]),
}


@pytest.mark.parametrize("name", SCHEDULES)
def test_schedules(name):
    rates = []
    for lib in LIBRARIES:
        optimizer = lib.optim.SGD([lib.nn.Parameter(lib.ones(1))], lr=0.5)
        schedule = SCHEDULES[name](lib.optim.lr_scheduler, optimizer)
        found = []
        for _ in range(12):
            found += [optimizer.param_groups[0]["lr"], schedule.get_last_lr()[0]]
            optimizer.step()
            schedule.step()
        rates.append(found)
    assert rates[1] == pytest.approx(rates[0], rel=1e-6, abs=1e-12)


def test_gradients_of_chosen_tensors():
    results = []
    for lib in LIBRARIES:
        x, y = (lib.tensor(values, dtype=lib.float64, requires_grad=True) for values in ([1.0, 2.0], [3.0, 4.0]))
        middle = x * y
        out = (middle * middle * x).sum()
        found = [*lib.autograd.grad(out, [x, middle, y], retain_graph=True), *lib.autograd.grad([out, middle], [y], [None, lib.ones(2, dtype=lib.float64)])]
        assert x.grad is None and y.grad is None and middle.tolist() == [3.0, 8.0]
        results.append(found)
        with pytest.raises(RuntimeError, match="not have been used"):
            lib.autograd.grad((x * 2).sum(), [y])
        assert lib.autograd.grad((x * 2).sum(), [y], allow_unused=True) == (None,)
        with pytest.raises(RuntimeError, match="does not require grad"):
            lib.autograd.grad((x * 2).sum(), [lib.ones(1)])
    compare(results, 1e-12)


def test_hooks():
    for lib in LIBRARIES:
        model, seen = lib.nn.Sequential(lib.nn.Linear(2, 2), lib.nn.ReLU()), []
        first = model[0].register_forward_hook(lambda module, args, out: seen.append((type(module).__name__, tuple(args[0].shape), tuple(out.shape))))
        second = model[1].register_forward_pre_hook(lambda module, args: (args[0] * 0 + 3,))
        assert model(lib.ones(4, 2)).tolist() == [[3.0, 3.0]] * 4 and seen == [("Linear", (4, 2), (4, 2))]
        copy.deepcopy(model)(lib.ones(1, 2))
        first.remove()
        second.remove()
        model(lib.ones(4, 2))
        assert len(seen) == 2


def test_methods_of_modules():
    for lib in LIBRARIES:
        nn = lib.nn
        model = nn.Sequential(nn.Linear(2, 3), nn.ReLU())
        model.insert(1, nn.BatchNorm1d(3)).extend([nn.Linear(3, 1)])
        assert [type(layer).__name__ for layer in model] == ["Linear", "BatchNorm1d", "ReLU", "Linear"]
        assert [name for name, _ in model.named_parameters(prefix="m")] == ["m.0.weight", "m.0.bias", "m.1.weight", "m.1.bias", "m.3.weight", "m.3.bias"]
        assert list(model.parameters(recurse=False)) == [] and list(model[0]._parameters) == ["weight", "bias"] and list(model._modules) == ["0", "1", "2", "3"]
        assert list(model.state_dict(prefix="a."))[0] == "a.0.weight"
        assert type(model.pop(-1)).__name__ == "Linear" and len(model + nn.Sequential(nn.ReLU())) == 4
        del model[0]
        assert [name for name, _ in model.named_children()] == ["0", "1"]
        layers = nn.ModuleList([nn.ReLU()])
        layers.insert(0, nn.Linear(1, 1))
        assert [type(layer).__name__ for layer in layers] == ["Linear", "ReLU"]


def test_buffers_that_are_not_saved():
    for lib in LIBRARIES:
        module = lib.nn.Module()
        module.register_buffer("kept", lib.ones(1))
        module.register_buffer("table", lib.ones(2), persistent=False)
        module = copy.deepcopy(module)
        assert list(module.state_dict()) == ["kept"] and [name for name, _ in module.named_buffers()] == ["kept", "table"]
        assert module.load_state_dict({"kept": lib.zeros(1)}).missing_keys == [] and module.double().table.dtype == lib.float64


def test_batch_norm_buffers_can_be_missing():
    """Findings of a review: files without the counter, and None buffers that get a tensor again."""
    results = []
    for lib in LIBRARIES:
        layer = lib.nn.BatchNorm1d(2)
        state = {name: value for name, value in layer.state_dict().items() if name != "num_batches_tracked"}
        layer.load_state_dict(state)
        layer.running_mean = None
        layer.running_mean = lib.ones(2)
        assert "running_mean" in layer.state_dict() and len(list(layer.parameters())) == 2
        results.append([layer.eval()(lib.ones(2, 2)).detach()])
        untracked = lib.nn.BatchNorm1d(2, track_running_stats=False).eval()
        with pytest.raises((ValueError, RuntimeError), match="Expected more than 1 value per channel"):
            untracked(lib.ones(1, 2))
        extra = lib.nn.Module()
        extra.register_buffer("fixed", lib.ones(1))
        assert list(extra.parameters()) == []
    compare(results, 1e-6)


def test_reset_parameters():
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(2)
        found = []
        for layer in (lib.nn.Linear(3, 2), lib.nn.Conv2d(2, 2, 3), lib.nn.Embedding(4, 2, padding_idx=1), lib.nn.LSTM(2, 2), lib.nn.ConvTranspose2d(2, 2, 2), lib.nn.LayerNorm(2)):
            layer.reset_parameters()
            found += [p.detach() for p in layer.parameters()]
        results.append(found)
    compare(results, 1e-6)


def test_embedding_padding():
    results = []
    for lib in LIBRARIES:
        lib.manual_seed(0)
        layer = lib.nn.Embedding(4, 2, padding_idx=1)
        out = layer(lib.tensor([[0, 1], [1, 3]]))
        out.square().sum().backward()
        results.append([out.detach(), layer.weight.grad])
    compare(results, 1e-6)


def test_samplers():
    for lib in LIBRARIES:
        data = lib.utils.data
        lib.manual_seed(0)
        assert list(data.BatchSampler(data.SequentialSampler(range(5)), 2, False)) == [[0, 1], [2, 3], [4]]
        assert sorted(data.SubsetRandomSampler([3, 5, 8])) == [3, 5, 8]
        assert set(data.WeightedRandomSampler([0.0, 1.0, 0.0, 2.0], 50)) == {1, 3}
    orders = [list(lib.utils.data.SubsetRandomSampler(range(20), lib.Generator().manual_seed(4))) for lib in LIBRARIES]
    assert orders[0] == orders[1]


def test_what_is_missing_says_so():
    for run in (lambda: rustorch.fft, lambda: rustorch.nn.Conv4d, lambda: rustorch.uint8, lambda: rustorch.nn.functional.conv4d):
        with pytest.raises(AttributeError, match="[Rr]ustorch"):
            run()
    assert not hasattr(rustorch, "fft")
    with pytest.raises(NotImplementedError, match="float16"):
        rustorch.ones(1).half()
    with pytest.raises(TypeError, match="uint8"):
        rustorch.from_numpy(numpy.zeros(2, dtype="uint8"))
