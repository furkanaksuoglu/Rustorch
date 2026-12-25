"""Official PyTorch 2.9.1 comparisons for the SGD, Adam and AdamW optimizers."""

import pytest
import rustorch
import rustorch.optim
import torch
from test_autograd_parity import make, numbers
from test_where_clamp_math_parity import check

NAN = float("nan")
OPTIONS = {
    "default": {}, "lr": {"lr": 0.1}, "momentum": {"lr": 0.1, "momentum": 0.9}, "weight_decay": {"lr": 0.1, "weight_decay": 0.2},
    "dampening": {"lr": 0.1, "momentum": 0.9, "dampening": 0.3}, "nesterov": {"lr": 0.1, "momentum": 0.9, "nesterov": True},
    "maximize": {"lr": 0.01, "maximize": True}, "zero_lr": {"lr": 0},
    "all": {"lr": 0.05, "momentum": 0.8, "weight_decay": 0.1, "nesterov": True, "maximize": True},
    "all_dampening": {"lr": 0.05, "momentum": 0.8, "weight_decay": 0.1, "dampening": 0.5},
}


def limits(dtype):
    limit = 1e-13 if dtype == "float64" else 5e-6
    return {"atol": limit, "rtol": limit}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", OPTIONS)
def test_steps(request, name, dtype):
    def run(lib):
        w, b = make(lib, numbers((3, 2), 1), (3, 2), dtype), make(lib, numbers((2,), 2), (2,), dtype)
        x = make(lib, numbers((4, 3), 3), (4, 3), dtype, False)
        optimizer = lib.optim.SGD([w, b], **OPTIONS[name])
        for _ in range(5):
            optimizer.zero_grad()
            (x @ w + b).square().mean().backward()
            optimizer.step()
        assert w.requires_grad and w.is_leaf
        return lib.cat([w.detach().reshape(-1), b.detach()])

    check(request, f"sgd.{name}", OPTIONS[name], lambda: run(torch), lambda: run(rustorch), **limits(dtype))


ADAM_OPTIONS = {
    "default": {}, "lr": {"lr": 0.1}, "betas": {"lr": 0.1, "betas": (0.5, 0.8)}, "small_betas": {"lr": 0.1, "betas": [0.3, 0.0]},
    "zero_betas": {"lr": 0.1, "betas": (0.0, 0.0)}, "eps": {"lr": 0.1, "eps": 0.1}, "weight_decay": {"lr": 0.1, "weight_decay": 0.2},
    "no_weight_decay": {"lr": 0.1, "weight_decay": 0}, "amsgrad": {"lr": 0.1, "amsgrad": True, "betas": (0.5, 0.5)},
    "maximize": {"lr": 0.01, "maximize": True}, "zero_lr": {"lr": 0.0},
    "all": {"lr": 0.05, "betas": (0.8, 0.9), "eps": 1e-3, "weight_decay": 0.1, "amsgrad": True, "maximize": True},
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
@pytest.mark.parametrize("name", ADAM_OPTIONS)
def test_adam_steps(request, name, optimizer, dtype):
    def run(lib):
        w, b = make(lib, numbers((3, 2), 1), (3, 2), dtype), make(lib, numbers((2,), 2), (2,), dtype)
        x = make(lib, numbers((4, 3), 3), (4, 3), dtype, False)
        adam = getattr(lib.optim, optimizer)([w, b], **ADAM_OPTIONS[name])
        for _ in range(8):
            adam.zero_grad()
            (x @ w + b).square().mean().backward()
            adam.step()
        assert w.requires_grad and w.is_leaf
        return lib.cat([w.detach().reshape(-1), b.detach()])

    check(request, f"{optimizer}.{name}", ADAM_OPTIONS[name], lambda: run(torch), lambda: run(rustorch), **limits(dtype))


def adam_skips(lib):
    # Each parameter counts its own steps; one without a gradient does not take part.
    x, y = make(lib, [1.0, 2.0], (2,)), make(lib, [3.0, 4.0], (2,))
    adam = lib.optim.AdamW([x, y], lr=0.1)
    for used in ([x, y], [x], [x], [x, y]):
        adam.zero_grad()
        sum(p.square().sum() for p in used).backward()
        adam.step()
    return lib.cat([x.detach(), y.detach()])


def adam_special(lib):
    x = make(lib, [1.0, 2.0, 3.0, 4.0, 5.0], (5,))
    adam = lib.optim.Adam([x], lr=0.1)
    for _ in range(2):
        adam.zero_grad()
        (x * make(lib, [0.0, float("nan"), float("inf"), 1e30, 1e-30], (5,), requires_grad=False)).sum().backward()
        adam.step()
    return x.detach()


def freeze(lib):
    # Frozen when the optimizer is made, trained later, then frozen again.
    x, y = make(lib, [1.0, 2.0], (2,), requires_grad=False), make(lib, [3.0, 4.0], (2,))
    optimizer = lib.optim.SGD([x, y], lr=0.1, momentum=0.5)
    for frozen in (True, False, False, True):
        x.requires_grad_(not frozen)
        optimizer.zero_grad()
        (x * y).sum().backward()
        optimizer.step()
    return lib.cat([x.detach(), y.detach()])


def accumulate(lib):
    # The momentum must not change with the gradient, which backward adds to in place.
    x = make(lib, [1.0, 2.0], (2,))
    optimizer = lib.optim.SGD([x], lr=0.1, momentum=0.5)
    for _ in range(3):
        x.square().sum().backward()
        optimizer.step()
    return x.detach()


def change_lr(lib):
    x = make(lib, [1.0, 2.0], (2,))
    optimizer = lib.optim.SGD([x], lr=0.1)
    for lr in (0.1, 0.5):
        if lib is torch:
            optimizer.param_groups[0]["lr"] = lr
        else:
            optimizer.lr = lr
            assert optimizer.lr == lr
        optimizer.zero_grad()
        x.square().sum().backward()
        optimizer.step()
    return x.detach()


def views(lib):
    # A parameter that is a transposed view: its base tensor changes too.
    base = make(lib, numbers((2, 3), 1), (2, 3), requires_grad=False)
    x = base.transpose(0, 1).detach().requires_grad_()
    optimizer = lib.optim.SGD(iter([x]), lr=0.1)
    (x * make(lib, numbers((3, 2), 2), (3, 2), requires_grad=False)).sum().backward()
    optimizer.step()
    return base


def no_gradient(lib):
    x = make(lib, [1.0], (1,))
    optimizer = lib.optim.SGD([x], lr=0.1, weight_decay=0.5)
    optimizer.step()
    x.sum().backward()
    optimizer.zero_grad()
    assert x.grad is None
    return x.detach()


@pytest.mark.parametrize("behavior", [freeze, accumulate, change_lr, views, no_gradient, adam_skips, adam_special])
def test_behavior(request, behavior):
    check(request, f"optim.{behavior.__name__}", {}, lambda: behavior(torch), lambda: behavior(rustorch), **limits("float32"))


@pytest.mark.parametrize("error,arguments", [
    (ValueError, lambda x: ([],)), (TypeError, lambda x: (x,)), (TypeError, lambda x: ([1],)), (ValueError, lambda x: ([x * 2],)),
    (ValueError, lambda x: ([x], -1)), (ValueError, lambda x: ([x], 0.1, -1)), (ValueError, lambda x: ([x], 0.1, 0, 0, -1)),
    (ValueError, lambda x: ([x], 0.1, 0, 0, 0, True)), (ValueError, lambda x: ([x], 0.1, 0.9, 0.1, 0, True)),
])
def test_errors(error, arguments):
    for lib in (torch, rustorch):
        with pytest.raises(error):
            lib.optim.SGD(*arguments(make(lib, [1.0], (1,))))


@pytest.mark.parametrize("optimizer", ["Adam", "AdamW"])
@pytest.mark.parametrize("options", [{"lr": -1.0}, {"lr": NAN}, {"eps": -1.0}, {"weight_decay": -1.0}, {"betas": (1.0, 0.9)},
                                     {"betas": (0.9, 1.0)}, {"betas": (-0.1, 0.9)}, {"betas": (NAN, 0.9)}])
def test_adam_errors(optimizer, options):
    for lib in (torch, rustorch):
        with pytest.raises(ValueError, match="Invalid"):
            getattr(lib.optim, optimizer)([make(lib, [1.0], (1,))], **options)


def test_optimizers_share_a_base():
    for lib in (torch, rustorch):
        for name in ("SGD", "Adam", "AdamW"):
            assert isinstance(getattr(lib.optim, name)([make(lib, [1.0], (1,))], lr=0.1), lib.optim.Optimizer)
        x = make(lib, [1.0], (1,))
        assert isinstance(lib.optim.AdamW([x]), lib.optim.Adam) and not isinstance(lib.optim.Adam([x]), lib.optim.AdamW)


def test_duplicate_parameters():
    # PyTorch 2.9.1 only warns, and says that a later version will raise an error.
    x = make(rustorch, [1.0], (1,))
    with pytest.raises(ValueError, match="same parameter twice"):
        rustorch.optim.SGD([x, x])


@pytest.mark.parametrize("name,options", [("SGD", {"lr": 0.1, "momentum": 0.9}), ("Adam", {"lr": 0.02}), ("AdamW", {"lr": 0.02})])
def test_training_from_a_seed(request, name, options):
    # The whole loop: seeded weights and data, a loss, backward and the optimizer.
    def run(lib):
        float64 = torch.float64 if lib is torch else "float64"
        lib.manual_seed(0)
        points = lib.randn(64, 2, dtype=float64)
        target = (points[:, 0] * points[:, 1] > 0).to(torch.int64 if lib is torch else "int64")
        parameters = [lib.randn(2, 16, dtype=float64), lib.randn(16, dtype=float64), lib.randn(16, 2, dtype=float64)]
        w1, b1, w2 = (p.requires_grad_() for p in parameters)
        optimizer = getattr(lib.optim, name)([w1, b1, w2], **options)
        for _ in range(100):
            optimizer.zero_grad()
            loss = lib.nn.functional.cross_entropy((points @ w1 + b1).tanh() @ w2, target)
            loss.backward()
            optimizer.step()
        assert loss < 0.2
        return lib.cat([p.detach().reshape(-1) for p in (w1, b1, w2)])

    check(request, f"train.{name}", {"steps": 100}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)
