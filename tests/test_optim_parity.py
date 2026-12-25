"""Official PyTorch 2.9.1 comparisons for the SGD optimizer."""

import pytest
import rustorch
import rustorch.optim
import torch
from test_autograd_parity import make, numbers
from test_where_clamp_math_parity import check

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


@pytest.mark.parametrize("behavior", [freeze, accumulate, change_lr, views, no_gradient])
def test_behavior(request, behavior):
    check(request, f"sgd.{behavior.__name__}", {}, lambda: behavior(torch), lambda: behavior(rustorch), **limits("float32"))


@pytest.mark.parametrize("error,arguments", [
    (ValueError, lambda x: ([],)), (TypeError, lambda x: (x,)), (TypeError, lambda x: ([1],)), (ValueError, lambda x: ([x * 2],)),
    (ValueError, lambda x: ([x], -1)), (ValueError, lambda x: ([x], 0.1, -1)), (ValueError, lambda x: ([x], 0.1, 0, 0, -1)),
    (ValueError, lambda x: ([x], 0.1, 0, 0, 0, True)), (ValueError, lambda x: ([x], 0.1, 0.9, 0.1, 0, True)),
])
def test_errors(error, arguments):
    for lib in (torch, rustorch):
        with pytest.raises(error):
            lib.optim.SGD(*arguments(make(lib, [1.0], (1,))))


def test_duplicate_parameters():
    # PyTorch 2.9.1 only warns, and says that a later version will raise an error.
    x = make(rustorch, [1.0], (1,))
    with pytest.raises(ValueError, match="same parameter twice"):
        rustorch.optim.SGD([x, x])


def test_training_from_a_seed(request):
    # The whole loop: seeded weights and data, a loss, backward and the optimizer.
    def run(lib):
        float64 = torch.float64 if lib is torch else "float64"
        lib.manual_seed(0)
        points = lib.randn(64, 2, dtype=float64)
        target = (points[:, 0] * points[:, 1] > 0).to(torch.int64 if lib is torch else "int64")
        parameters = [lib.randn(2, 16, dtype=float64), lib.randn(16, dtype=float64), lib.randn(16, 2, dtype=float64)]
        w1, b1, w2 = (p.requires_grad_() for p in parameters)
        optimizer = lib.optim.SGD([w1, b1, w2], lr=0.1, momentum=0.9)
        for _ in range(100):
            optimizer.zero_grad()
            loss = lib.nn.functional.cross_entropy((points @ w1 + b1).tanh() @ w2, target)
            loss.backward()
            optimizer.step()
        assert loss < 0.2
        return lib.cat([p.detach().reshape(-1) for p in (w1, b1, w2)])

    check(request, "train.sgd", {"steps": 100}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)
