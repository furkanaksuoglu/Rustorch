"""Autocast on the CPU and the scaler of the loss, compared with PyTorch: dtypes, numbers, gradients and errors."""

import threading

import numpy
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
DTYPES = ("bfloat16", "float16")


def name_of(dtype):
    return str(dtype).removeprefix("torch.").removeprefix("rustorch.")


def dtypes(result):
    return [name_of(part.dtype) for part in (result if isinstance(result, (tuple, list)) else [result]) if hasattr(part, "dtype")]


def tensors(lib, dtype="float32"):
    values = numpy.random.default_rng(0)
    make = lambda *shape: lib.tensor(values.normal(size=shape), dtype=getattr(lib, dtype))  # noqa: E731
    return {"m": make(4, 4), "n": make(4, 4), "v": make(4), "b": make(2, 4, 4), "i": make(1, 4, 8, 8), "w": make(4, 4, 3, 3), "s": make(1, 4, 8), "k": make(4, 4, 3), "c": make(1, 4, 6, 6, 6), "p": make(4, 4).sigmoid()}


FUNCTIONS = {
    "products": lambda lib, t: [t["m"] @ t["n"], t["n"].__rmatmul__(t["m"]), lib.mm(t["m"], t["n"]), t["m"].matmul(t["v"]), lib.bmm(t["b"], t["b"]), lib.addmm(t["m"], t["m"], t["n"]), lib.baddbmm(t["b"], t["b"], t["b"]), lib.addbmm(t["m"], t["b"], t["b"])],
    "products that stay": lambda lib, t: [lib.mv(t["m"], t["v"]), lib.dot(t["v"], t["v"]), lib.vdot(t["v"], t["v"]), lib.outer(t["v"], t["v"]), lib.addmv(t["v"], t["m"], t["v"]), lib.addr(t["m"], t["v"], t["v"]), t["m"] * t["n"]],
    "products of many": lambda lib, t: [lib.chain_matmul(t["m"], t["n"], t["m"]), lib.linalg.multi_dot([t["m"], t["n"]]), lib.einsum("ij,jk->ik", t["m"], t["n"]), lib.inner(t["m"], t["n"]), lib.inner(t["v"], t["v"]), lib.linalg.vecdot(t["m"], t["n"]), lib.matrix_power(t["m"], 3)],
    "sums over dimensions": lambda lib, t: [lib.tensordot(t["m"], t["n"], 1), lib.tensordot(t["m"], t["n"], 2), lib.tensordot(t["m"], t["n"], ([0], [1])), lib.tensordot(t["v"], t["v"], 1), lib.tensordot(t["v"][:1], t["v"][:1], 0)],
    "layers": lambda lib, t: [lib.nn.functional.linear(t["m"], t["n"], t["v"]), lib.conv2d(t["i"], t["w"]), lib.conv1d(t["s"], t["k"]), lib.conv_transpose2d(t["i"], t["w"]), lib.nn.functional.scaled_dot_product_attention(t["b"], t["b"], t["b"]), lib.prelu(t["m"], t["v"][:1])],
    "losses": lambda lib, t: [lib.nn.functional.mse_loss(t["m"], t["n"]), lib.nn.functional.l1_loss(t["m"], t["n"]), lib.nn.functional.huber_loss(t["m"], t["n"]), lib.nn.functional.cross_entropy(t["m"], lib.tensor([1, 0, 2, 3])), lib.nn.functional.nll_loss(t["m"], lib.tensor([1, 0, 2, 3])), lib.nn.functional.kl_div(t["m"], t["p"], reduction="sum"), lib.nn.functional.binary_cross_entropy_with_logits(t["m"], t["p"])],
    "exact": lambda lib, t: [lib.prod(t["m"]), t["m"].prod(0), lib.trace(t["m"]), lib.cdist(t["m"], t["n"]), lib.quantile(t["m"], 0.5), lib.linalg.inv(t["m"]), lib.linalg.svdvals(t["m"]), lib.nn.functional.avg_pool3d(t["c"], 2), lib.nn.functional.max_pool3d(t["c"], 2)],
    "others": lambda lib, t: [t["m"] + t["n"], t["m"].exp(), t["m"].softmax(1), t["m"].sum(), t["m"].mean(), lib.cat([t["m"], t["n"]]), lib.stack([t["m"], t["n"]]), t["m"].cumsum(0), t["m"].relu(), t["m"].norm(), lib.nn.functional.layer_norm(t["m"], (4,))],
    "pads": lambda lib, t: [lib.nn.functional.pad(t["i"], (1, 1)), lib.nn.functional.pad(t["i"], (1, 1, 1, 1), mode="replicate"), lib.nn.functional.pad(t["i"], (1, 1, 1, 1), mode="reflect"), lib.nn.functional.pad(t["i"], (1, 1, 1, 1), mode="circular")],
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions(name, dtype):
    outcomes = []
    for lib in LIBRARIES:
        values = tensors(lib)
        with lib.autocast("cpu", dtype=getattr(lib, dtype)):
            outcomes.append(FUNCTIONS[name](lib, values))
        with lib.autocast("cpu", dtype=getattr(lib, dtype), enabled=False):
            assert set(dtypes(FUNCTIONS[name](lib, values))) == {"float32"}
    want, found = outcomes
    assert dtypes(want) == dtypes(found)
    for a, b in zip(want, found):
        numpy.testing.assert_allclose(b.float().numpy(), a.float().numpy(), rtol=5e-2, atol=0.12)


def test_other_types_stay():
    outcomes = []
    for lib in LIBRARIES:
        values = tensors(lib, "float64")
        whole = lib.ones(3, 3, dtype=lib.int64)
        half = lib.ones(3, 3, dtype=lib.bfloat16)
        with lib.autocast("cpu"):
            results = [values["m"] @ values["n"], lib.nn.functional.mse_loss(values["m"], values["n"]), whole @ whole, half @ half, lib.nn.functional.mse_loss(half, half), lib.linalg.inv(lib.eye(3))]
            index = lib.tensor([0])
            results += [lib.index_copy(lib.ones(2, 2), 0, index, lib.ones(1, 2))]
        outcomes.append(dtypes(results))
    assert outcomes[0] == outcomes[1]


def test_settings():
    outcomes = []
    for lib in LIBRARIES:
        seen = [lib.is_autocast_enabled("cpu"), name_of(lib.get_autocast_dtype("cpu"))]
        a = lib.ones(2, 2)

        @lib.autocast("cpu", dtype=lib.float16)
        def product():
            return a @ a

        with lib.autocast("cpu"):
            seen += [lib.is_autocast_enabled("cpu"), name_of((a @ a).dtype), name_of(product().dtype)]
            with lib.amp.autocast("cpu", enabled=False):
                seen += [lib.is_autocast_enabled("cpu"), name_of((a @ a).dtype)]
            other = []
            thread = threading.Thread(target=lambda lib=lib: other.append(name_of((a @ a).dtype)))
            thread.start()
            thread.join()
            seen += other
            with pytest.raises(ZeroDivisionError):
                with lib.autocast("cpu", enabled=False):
                    1 / 0
            seen.append(name_of((a @ a).dtype))
        seen += [name_of((a @ a).dtype), lib.is_autocast_enabled("cpu"), lib.amp.is_autocast_available("cpu")]
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            lib.autocast("nowhere")
        outcomes.append(seen)
    assert outcomes[0] == outcomes[1]


def network(lib):
    values = numpy.random.default_rng(1)
    layers = lib.nn.Sequential(lib.nn.Linear(4, 8), lib.nn.LayerNorm(8), lib.nn.GELU(), lib.nn.Linear(8, 3))
    with lib.no_grad():
        for parameter in layers.parameters():
            parameter.copy_(lib.tensor(values.normal(size=tuple(parameter.shape)), dtype=lib.float32))
    return layers, lib.tensor(values.normal(size=(5, 4)), dtype=lib.float32), lib.tensor([0, 1, 2, 1, 0])


def test_training():
    outcomes = []
    for lib in LIBRARIES:
        layers, inputs, targets = network(lib)
        optimizer, scaler = lib.optim.SGD(layers.parameters(), lr=0.05), lib.amp.GradScaler("cpu", init_scale=256.0, growth_interval=2)
        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            with lib.autocast("cpu", dtype=lib.bfloat16):
                loss = lib.nn.functional.cross_entropy(layers(inputs), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.item())
        assert {name_of(parameter.grad.dtype) for parameter in layers.parameters()} == {"float32"}
        outcomes.append((losses, scaler.state_dict()))
    numpy.testing.assert_allclose(outcomes[1][0], outcomes[0][0], rtol=2e-2)
    assert outcomes[0][1] == outcomes[1][1]


@pytest.mark.parametrize("reentrant", (True, False))
def test_checkpoints_keep_the_settings(reentrant):
    gradients = []
    for again in (False, True):
        layers, inputs, _ = network(rustorch)
        inputs.requires_grad_()
        with rustorch.autocast("cpu"):
            result = rustorch.utils.checkpoint.checkpoint(layers, inputs, use_reentrant=reentrant) if again else layers(inputs)
        assert result.dtype == rustorch.bfloat16
        result.float().sum().backward()
        gradients.append(inputs.grad.tolist())
    assert gradients[0] == gradients[1]


def test_infinite_gradients_leave_out_a_step():
    outcomes = []
    for lib in LIBRARIES:
        weight = lib.ones(2, requires_grad=True)
        optimizer, scaler = lib.optim.SGD([weight], lr=0.1), lib.amp.GradScaler("cpu", init_scale=4.0, growth_interval=1)
        seen = []
        for factor in (1.0, float("inf"), 2.0, float("nan"), 1.0):
            optimizer.zero_grad()
            scaler.scale((weight * factor).sum()).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            seen.append((weight.tolist(), scaler.get_scale()))
        other = lib.amp.GradScaler("cpu")
        other.load_state_dict(scaler.state_dict())
        outcomes.append((seen, other.state_dict()))
    assert outcomes[0][1] == outcomes[1][1]
    for (want, scale), (found, other) in zip(outcomes[0][0], outcomes[1][0]):
        assert scale == other
        numpy.testing.assert_allclose(found, want, rtol=1e-6)


def test_wrong_use_of_the_scaler():
    for lib in LIBRARIES:
        weight = lib.ones(2, requires_grad=True)
        optimizer = lib.optim.SGD([weight], lr=0.1)
        scaler = lib.amp.GradScaler("cpu")
        with pytest.raises(AssertionError):
            scaler.step(optimizer)
        scaler.scale(weight.sum()).backward()
        scaler.unscale_(optimizer)
        with pytest.raises(RuntimeError):
            scaler.unscale_(optimizer)
        scaler.step(optimizer)
        with pytest.raises(RuntimeError):
            scaler.step(optimizer)
        off = lib.amp.GradScaler("cpu", enabled=False)
        assert off.scale(weight) is weight and off.get_scale() == 1.0 and off.state_dict() == {}
        for options in ({"growth_factor": 1.0}, {"backoff_factor": 1.0}):
            with pytest.raises(AssertionError):
                lib.amp.GradScaler("cpu", **options)


LAYERS = {
    "losses": """L1Loss()(a,b); MSELoss()(a,b); CrossEntropyLoss()(a,y); NLLLoss()(a,y); BCELoss()(p,q); BCEWithLogitsLoss()(a,p); SmoothL1Loss()(a,b);
        HuberLoss()(a,b); KLDivLoss(reduction='sum')(a,p); CosineEmbeddingLoss()(a,b,o); HingeEmbeddingLoss()(a,b); MarginRankingLoss()(a[0],b[0],o);
        TripletMarginLoss()(a,b,p); MultiMarginLoss()(a,y); SoftMarginLoss()(a,b); PoissonNLLLoss()(a,b); MultiLabelMarginLoss()(a,y.expand(3,3));
        CTCLoss()(a[:,None].log_softmax(-1),y[1:2][None],y.new_tensor([3]),y.new_tensor([1])); MultiLabelSoftMarginLoss()(a,p); GaussianNLLLoss()(a,b,q);
        TripletMarginWithDistanceLoss()(a,b,p); CosineSimilarity()(a,b); PairwiseDistance()(a,b)""",
    "pooling": """MaxPool1d(2)(l); MaxPool2d(2)(i); MaxPool3d(2)(c); MaxPool3d(2,return_indices=True)(c)[0]; AvgPool1d(2)(l); AvgPool2d(2)(i); AvgPool3d(2)(c);
        AdaptiveAvgPool1d(2)(l); AdaptiveAvgPool2d(2)(i); AdaptiveAvgPool3d(2)(c); AdaptiveMaxPool1d(2)(l); AdaptiveMaxPool2d(2)(i); AdaptiveMaxPool3d(2)(c);
        LPPool1d(2,2)(l); LPPool2d(2,2)(i); MaxUnpool1d(2)(*MaxPool1d(2,return_indices=True)(l)); MaxUnpool2d(2)(*MaxPool2d(2,return_indices=True)(i));
        MaxUnpool3d(2)(*MaxPool3d(2,return_indices=True)(c)); FractionalMaxPool2d(2,output_size=2,_random_samples=r2)(i); FractionalMaxPool3d(2,output_size=2,_random_samples=r3)(c)""",
    "padding": """ReplicationPad1d(1)(l); ReplicationPad2d(1)(i); ReplicationPad3d(1)(c); ReflectionPad1d(1)(l); ReflectionPad2d(1)(i); ReflectionPad3d(1)(c); ZeroPad2d(1)(i);
        ConstantPad1d(1,2.0)(l); CircularPad2d(1)(i); Upsample(scale_factor=2)(i); Upsample(scale_factor=2,mode='area')(c); PixelShuffle(2)(i); Unfold(2)(i); Flatten()(i)""",
    "activations": """ReLU()(a); GELU()(a); SiLU()(a); ELU()(a); CELU()(a); SELU()(a); Tanh()(a); Sigmoid()(a); Softmax(1)(a); LogSoftmax(1)(a); Softplus()(a); Hardtanh()(a); GLU()(i);
        LeakyReLU()(a); Threshold(0.1,2.0)(a); Softshrink()(a); PReLU()(a); LayerNorm(3)(a); RMSNorm(3)(a); LocalResponseNorm(2)(i); BatchNorm2d(4)(i); GroupNorm(2,4)(i); InstanceNorm2d(4)(i)""",
    "weights": """Linear(3,2)(a.float()); Bilinear(3,3,2)(a.float(),b.float()); Conv1d(4,2,2)(l.float()); Conv2d(4,2,2)(i.float()); Conv3d(2,2,2)(c.float()); ConvTranspose2d(4,2,2)(i.float());
        RNNCell(3,2)(a.float()); LSTMCell(3,2)(a.float())[0]; GRUCell(3,2)(a.float()); RNN(3,2)(a.float())[0]; GRU(3,2)(a.float())[0];
        MultiheadAttention(3,1)(a.float(),a.float(),a.float())[0]; TransformerEncoderLayer(4,2,dropout=0.0)(i[0].float()); Embedding(3,2)(y); EmbeddingBag(3,2)(y[None])""",
}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", LAYERS)
def test_layer_classes(name, dtype):
    outcomes = []
    for lib in LIBRARIES:
        values = numpy.random.default_rng(3)
        make = lambda *shape: lib.tensor(values.uniform(0.1, 0.9, size=shape), dtype=getattr(lib, dtype))  # noqa: B023, E731
        names = {**vars(lib.nn), "a": make(3, 3), "b": make(3, 3), "p": make(3, 3), "q": make(3, 3), "y": lib.tensor([0, 1, 2]), "o": lib.ones(3, dtype=getattr(lib, dtype))}
        names |= {"l": make(1, 4, 4), "i": make(1, 4, 4, 4), "c": make(1, 2, 4, 4, 4), "r2": make(1, 4, 2), "r3": make(1, 2, 3)}
        lib.manual_seed(0)
        with lib.autocast("cpu", dtype=getattr(lib, dtype)):
            outcomes.append([eval(code.strip(), names) for code in LAYERS[name].split(";")])
    for code, want, found in zip(LAYERS[name].split(";"), *outcomes):
        assert dtypes(want) == dtypes(found), code
        numpy.testing.assert_allclose(found.detach().float().numpy(), want.detach().float().numpy(), rtol=5e-2, atol=5e-2, err_msg=code)


@pytest.mark.parametrize("dtype", DTYPES)
def test_lstm(dtype):
    """Only Rustorch, because PyTorch cannot run it with autocast on every computer. On others, the result is float32, too."""
    rustorch.manual_seed(0)
    layer, x = rustorch.nn.LSTM(3, 2), rustorch.rand(4, 3)
    with rustorch.autocast("cpu", dtype=getattr(rustorch, dtype)):
        found = layer(x)[0]
    assert dtypes(found) == ["float32"]
    numpy.testing.assert_allclose(found.detach().numpy(), layer(x)[0].detach().numpy(), atol=2e-2)  # Its products are rounded.


def test_a_loss_of_a_model():
    outcomes = []
    for lib in LIBRARIES:
        weight = lib.arange(9.0).reshape(3, 3).div(9).requires_grad_()
        with lib.autocast("cpu"):
            loss = lib.nn.CrossEntropyLoss(weight=lib.tensor([1.0, 2.0, 0.5]))(lib.eye(3) @ weight, lib.tensor([2, 0, 1]))
        loss.backward()
        outcomes.append((name_of(loss.dtype), loss.item(), weight.grad.numpy()))
    assert outcomes[0][0] == outcomes[1][0] == "float32"
    numpy.testing.assert_allclose(outcomes[1][1], outcomes[0][1], rtol=1e-6)
    numpy.testing.assert_allclose(outcomes[1][2], outcomes[0][2], rtol=1e-2)


def test_generators_that_end_in_the_wrong_order():
    outcomes = []
    for lib in LIBRARIES:

        def casts(lib=lib):
            with lib.autocast("cpu"):
                yield

        first, second = casts(), casts()
        next(first), next(second)
        first.close(), second.close()
        a = lib.ones(2, 2)
        outcomes.append((lib.is_autocast_enabled("cpu"), name_of((a @ a).dtype)))
        lib.set_autocast_enabled("cpu", False)
        outcomes[-1] += (name_of((a @ a).dtype),)
    assert outcomes[0] == outcomes[1] == (True, "bfloat16", "float32")
