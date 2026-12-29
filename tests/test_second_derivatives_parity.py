"""Gradients of gradients, compared with official PyTorch, and with small changes of the inputs."""

import numpy as np
import pytest
import torch

import rustorch

LIBRARIES = (torch, rustorch)
# Where the numbers of an input lie.
ANY, POSITIVE, SHARE = (-1.5, 1.5), (0.3, 2.0), (0.1, 0.9)
NAMES = {
    ANY: "sin cos tan tanh sinh cosh exp expm1 sigmoid atan asinh erf erfc square sinc",
    POSITIVE: "log log2 log10 log1p sqrt rsqrt reciprocal lgamma digamma",
    SHARE: "asin acos atanh logit erfinv",
}
ACTIVATIONS = "logsigmoid softplus silu mish gelu tanhshrink softsign selu elu celu hardswish relu leaky_relu"
CASES = {name: (lambda lib, x, name=name: getattr(lib, name)(x), ((2, 3), place)) for place, names in NAMES.items() for name in names.split()}
CASES.update({name: (lambda lib, x, name=name: getattr(lib.nn.functional, name)(x), (2, 3)) for name in ACTIVATIONS.split()})


def F(lib):
    return lib.nn.functional


def definite(lib, x):
    return x @ x.T + lib.eye(3, dtype=lib.float64)


def changed_in_place(lib, x):
    y = x * 2
    y.mul_(x)
    y[0] = x[1] * x[0]
    return y.exp_()


CASES.update({
    # Two or three numbers
    "mul": (lambda lib, a, b: a * b, (2, 3), (3,)), "div": (lambda lib, a, b: a / b, (2, 3), ((3,), POSITIVE)), "pow": (lambda lib, a, b: a**b, ((2, 3), POSITIVE), (3,)),
    "cube": (lambda lib, a: a**3, (2, 3)), "zeroth power": (lambda lib, a: a**0 * a, (2, 3)), "abs": (lambda lib, a: a.abs() + a**3, (2, 3)), "atan2": (lambda lib, a, b: a.atan2(b), ((3,), POSITIVE), ((3,), POSITIVE)),
    "hypot": (lambda lib, a, b: a.hypot(b), ((3,), POSITIVE), ((3,), POSITIVE)), "logaddexp": (lambda lib, a, b: a.logaddexp(b), (3,), (3,)), "xlogy": (lambda lib, a, b: a.xlogy(b), ((3,), POSITIVE), ((3,), POSITIVE)),
    "lerp": (lambda lib, a, b, c: a.lerp(b, c), (3,), (3,), (3,)), "addcdiv": (lambda lib, a, b, c: a.addcdiv(b, c), (3,), (3,), ((3,), POSITIVE)), "polygamma": (lambda lib, a: lib.polygamma(1, a), ((3,), POSITIVE)),
    "where": (lambda lib, a, b: lib.where(a > 0, a * b, b), (4,), (4,)), "clamp": (lambda lib, a: a.clamp(-1, 1) ** 2, (5,)), "maximum": (lambda lib, a, b: a.maximum(b) ** 2, (4,), (4,)),
    # Reductions
    "softmax": (lambda lib, a: a.softmax(1), (2, 3)), "log_softmax": (lambda lib, a: a.log_softmax(1), (2, 3)), "logsumexp": (lambda lib, a: a.logsumexp(1), (2, 3)), "logcumsumexp": (lambda lib, a: a.logcumsumexp(1), (2, 3)),
    "cumsum": (lambda lib, a: a.cumsum(1) ** 2, (2, 3)), "cumprod": (lambda lib, a: a.cumprod(1), (2, 3)), "prod": (lambda lib, a: a.prod(1), (2, 3)), "prod of all": (lambda lib, a: a.prod(), (2, 3)),
    "var": (lambda lib, a: a.var(1), (2, 3)), "std": (lambda lib, a: a.std(1), (2, 3)), "norm": (lambda lib, a: a.norm(dim=1), (2, 3)), "norm of 3": (lambda lib, a: a.norm(3, 1), (2, 3)),
    "amax": (lambda lib, a: a.amax(1) ** 2, (2, 3)), "sort": (lambda lib, a: a.sort(1)[0] ** 2, (2, 3)), "median": (lambda lib, a: a.median(1)[0] ** 2, (2, 3)), "cummax": (lambda lib, a: a.cummax(1)[0] * a, (2, 3)),
    # Shapes and places
    "index": (lambda lib, a: a[lib.tensor([0, 1, 1]), 1:] ** 2, (2, 3)), "gather": (lambda lib, a: a.gather(1, lib.tensor([[0, 0], [2, 1]])) ** 2, (2, 3)),
    "scatter_add": (lambda lib, a, b: a.scatter_add(1, lib.tensor([[0, 0], [2, 1]]), b) ** 2, (2, 3), (2, 2)), "index_add": (lambda lib, a, b: a.index_add(0, lib.tensor([1, 1]), b) ** 2, (2, 3), (2, 3)),
    "scatter_reduce": (lambda lib, a, b: a.scatter_reduce(1, lib.tensor([[0, 0], [2, 1]]), b, "mean") ** 2, (2, 3), (2, 2)), "cat": (lambda lib, a, b: lib.cat([a, b * a], 1) ** 2, (2, 3), (2, 3)),
    "expand": (lambda lib, a: (a.expand(4, 3) * a).sum(0) ** 2, (1, 3)), "flip": (lambda lib, a: a.flip(1) * a, (2, 3)), "tril": (lambda lib, a: a.tril() @ a, (3, 3)), "in place": (changed_in_place, (2, 3)),
    # Products
    "matmul": (lambda lib, a, b: a @ b, (2, 3), (3, 2)), "batches": (lambda lib, a, b: a @ b, (2, 2, 3), (3, 2)), "einsum": (lambda lib, a, b: lib.einsum("ij,kj->ik", a, b), (2, 3), (2, 3)),
    "linear": (lambda lib, a, w, b: F(lib).linear(a, w, b), (2, 3), (2, 3), (2,)), "bilinear": (lambda lib, a, b, w: F(lib).bilinear(a, b, w), (2, 2), (2, 3), (2, 2, 3)), "cdist": (lambda lib, a, b: ((a[:, None] - b) ** 2).sum(-1).sqrt(), (2, 3), (2, 3)),
    # Images and sequences
    "conv1d": (lambda lib, x, w, b: F(lib).conv1d(x, w, b, padding=1), (1, 2, 4), (2, 2, 2), (2,)), "conv2d": (lambda lib, x, w, b: F(lib).conv2d(x, w, b, stride=2, padding=1), (1, 1, 3, 3), (2, 1, 2, 2), (2,)),
    "groups": (lambda lib, x, w: F(lib).conv2d(x, w, groups=2, dilation=2), (1, 2, 3, 3), (2, 1, 2, 2)), "conv_transpose2d": (lambda lib, x, w, b: F(lib).conv_transpose2d(x, w, b, stride=2), (1, 1, 2, 2), (1, 2, 2, 2), (2,)),
    "avg_pool2d": (lambda lib, x: F(lib).avg_pool2d(x, 2) ** 2, (1, 1, 4, 4)), "max_pool2d": (lambda lib, x: F(lib).max_pool2d(x, 2) ** 2, (1, 1, 4, 4)), "adaptive": (lambda lib, x: F(lib).adaptive_avg_pool2d(x, 2) ** 2, (1, 1, 3, 3)),
    "bilinear size": (lambda lib, x: F(lib).interpolate(x, scale_factor=2, mode="bilinear") ** 2, (1, 1, 2, 2)), "bicubic": (lambda lib, x: F(lib).interpolate(x, size=3, mode="bicubic") ** 2, (1, 1, 4, 4)),
    "pad": (lambda lib, x: F(lib).pad(x, (1, 1), mode="reflect") ** 2, (1, 1, 4)), "unfold": (lambda lib, x: F(lib).unfold(x, 2) ** 2, (1, 1, 3, 3)),
    "layer_norm": (lambda lib, x, w, b: F(lib).layer_norm(x, (3,), w, b), (2, 3), (3,), (3,)), "batch_norm": (lambda lib, x, w, b: F(lib).batch_norm(x, None, None, w, b, training=True), (3, 2), (2,), (2,)),
    "group_norm": (lambda lib, x, w, b: F(lib).group_norm(x, 1, w, b), (2, 2, 2), (2,), (2,)), "normalize": (lambda lib, x: F(lib).normalize(x), (2, 3)), "embedding": (lambda lib, w: F(lib).embedding(lib.tensor([0, 1, 1]), w) ** 2, (2, 3)),
    "attention": (lambda lib, q, k, v: attention(lib, q, k, v), (1, 2, 3), (1, 2, 3), (1, 2, 3)), "prelu": (lambda lib, x, w: F(lib).prelu(x, w), (2, 3), (1,)), "glu": (lambda lib, x: F(lib).glu(x), (2, 4)),
    # Losses
    "cross_entropy": (lambda lib, x: F(lib).cross_entropy(x, lib.tensor([0, 2])), (2, 3)), "smooth labels": (lambda lib, x: F(lib).cross_entropy(x, lib.tensor([0, 2]), label_smoothing=0.1), (2, 3)),
    "mse": (lambda lib, a, b: F(lib).mse_loss(a, b), (2, 3), (2, 3)), "bce": (lambda lib, a, b: F(lib).binary_cross_entropy(a, b), ((2, 3), SHARE), ((2, 3), SHARE)),
    "bce with logits": (lambda lib, a, b: F(lib).binary_cross_entropy_with_logits(a, b), (2, 3), ((2, 3), SHARE)), "kl_div": (lambda lib, a, b: F(lib).kl_div(a, b, reduction="sum"), (2, 3), ((2, 3), POSITIVE)),
    "huber": (lambda lib, a, b: F(lib).huber_loss(a, b), (2, 3), (2, 3)), "huber at 0": (lambda lib, a: F(lib).huber_loss(a, a.detach()) + (a**3).sum(), (2, 3)), "gaussian_nll": (lambda lib, a, b, c: F(lib).gaussian_nll_loss(a, b, c), (2, 3), (2, 3), ((2, 3), POSITIVE)),
    "cosine_similarity": (lambda lib, a, b: F(lib).cosine_similarity(a, b), (2, 3), (2, 3)), "triplet": (lambda lib, a, b, c: F(lib).triplet_margin_loss(a, b, c), (2, 3), (2, 3), (2, 3)),
    # Linear algebra
    "det": (lambda lib, a: lib.linalg.det(a), (3, 3)), "inv": (lambda lib, a: lib.linalg.inv(definite(lib, a)), (3, 3)), "slogdet": (lambda lib, a: lib.linalg.slogdet(definite(lib, a))[1], (3, 3)),
    "solve": (lambda lib, a, b: lib.linalg.solve(definite(lib, a), b), (3, 3), (3, 2)), "cholesky": (lambda lib, a: lib.linalg.cholesky(definite(lib, a)), (3, 3)),
    "solve_triangular": (lambda lib, a, b: lib.linalg.solve_triangular(definite(lib, a).tril(), b, upper=False), (3, 3), (3, 2)), "qr": (lambda lib, a: lib.linalg.qr(definite(lib, a))[1] ** 2, (3, 3)),
    "svdvals": (lambda lib, a: lib.linalg.svdvals(a) ** 3, (3, 2)), "eigvalsh": (lambda lib, a: lib.linalg.eigvalsh(a + a.T) ** 3, (3, 3)), "pinv": (lambda lib, a: lib.linalg.pinv(a), (4, 2)),
    "matrix_exp": (lambda lib, a: lib.linalg.matrix_exp(a), (3, 3)), "matrix_power": (lambda lib, a: lib.linalg.matrix_power(a, 3), (2, 2)), "lu": (lambda lib, a: lib.linalg.lu(definite(lib, a))[2], (3, 3)),
    "nuclear": (lambda lib, a: lib.linalg.matrix_norm(a, "nuc") ** 2, (3, 2)), "multi_dot": (lambda lib, a, b, c: lib.linalg.multi_dot([a, b, c]), (2, 3), (3, 2), (2, 2)),
})


def attention(lib, q, k, v):
    if lib is torch:
        # The fast way of PyTorch has no second derivative.
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return F(lib).scaled_dot_product_attention(q, k, v)
    return F(lib).scaled_dot_product_attention(q, k, v)


def inputs_of(lib, name):
    rng = np.random.default_rng(list(CASES).index(name))
    found = []
    for place in CASES[name][1:]:
        shape, (low, high) = place if isinstance(place[0], tuple) else (place, ANY)
        found.append(lib.tensor(rng.uniform(low, high, size=shape), requires_grad=True))
    return found


@pytest.mark.parametrize("name", CASES)
def test_second_derivatives(name):
    results = []
    for lib in LIBRARIES:
        inputs = inputs_of(lib, name)
        result = CASES[name][0](lib, *inputs)
        weights = lib.tensor(np.linspace(0.5, 1.5, result.numel()).reshape(tuple(result.shape)))
        first = lib.autograd.grad((result * weights).sum(), inputs, create_graph=True)
        second = lib.autograd.grad(sum((part**2).sum() for part in first), inputs, allow_unused=True)
        results.append([*(part.detach().numpy() for part in first), *(np.zeros(tuple(x.shape)) if part is None else part.numpy() for x, part in zip(inputs, second))])
    for left, right in zip(*results):
        np.testing.assert_allclose(right, left, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("name", CASES)
def test_against_small_changes(name):
    """Also the forward mode, which comes from the second derivatives."""
    function = CASES[name][0]
    assert rustorch.autograd.gradcheck(lambda *inputs: function(rustorch, *inputs), inputs_of(rustorch, name), atol=1e-4, check_forward_ad=True)


def test_third_derivatives():
    for name in ("sin", "gelu", "pow", "softmax", "matmul", "log_softmax", "layer_norm", "conv2d", "det"):
        inputs = inputs_of(rustorch, name)

        def gradients(*inputs, function=CASES[name][0]):
            return rustorch.autograd.grad((function(rustorch, *inputs) ** 2).sum(), inputs, create_graph=True)

        assert rustorch.autograd.gradgradcheck(gradients, inputs, atol=2e-3, rtol=1e-3), name


def test_missing_derivatives_are_errors():
    """Never a silent 0, for each of the inputs."""
    a, b = (rustorch.tensor([0.5, 1.5], requires_grad=True) for _ in range(2))
    for chosen in (a, b):
        with pytest.raises(NotImplementedError, match="is not implemented"):
            rustorch.autograd.grad(rustorch.special.gammainc(a, b).sum(), chosen)
    x = rustorch.rand(4, 1, 3, requires_grad=True)
    loss = rustorch.nn.functional.ctc_loss(x.log_softmax(2), rustorch.tensor([[1, 2]]), (4,), (2,))
    (first,) = rustorch.autograd.grad(loss, x, create_graph=True)
    with pytest.raises(NotImplementedError, match="_ctc_loss_backward"):
        first.square().sum().backward()


def test_where_pytorch_is_wrong():
    """The second derivative of `weight_norm` in PyTorch does not equal small changes of the first one."""
    def first(v):
        layer = rustorch.nn.utils.weight_norm(rustorch.nn.Linear(4, 3, dtype=rustorch.float64))
        call = rustorch.func.functional_call(layer, {"weight_v": v, "weight_g": rustorch.ones(3, 1).double(), "bias": rustorch.zeros(3).double()}, rustorch.eye(4).double())
        return call.sin()

    v = rustorch.tensor(np.random.default_rng(0).normal(size=(3, 4)), requires_grad=True)
    assert rustorch.autograd.gradgradcheck(first, (v,), atol=1e-4)
