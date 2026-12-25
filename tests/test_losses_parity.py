"""Official PyTorch 2.9.1 comparisons for cross_entropy and mse_loss.

Both libraries sum and compute exp and log differently, so results are compared with a
tolerance; NaN and infinities must match.
"""

import random
import warnings

import pytest
import rustorch
import rustorch.nn.functional
import torch
from test_autograd_parity import make
from test_where_clamp_math_parity import check

from scripts.differential import SEED

INF, NAN = float("inf"), float("nan")
FLOATS = ["float32", "float64"]
REDUCTIONS = ["none", "mean", "sum"]


def values(count, seed=51):
    rng = random.Random(SEED + seed)
    return [rng.uniform(-3, 3) for _ in range(count)]


def limits(dtype):
    limit = 1e-13 if dtype == "float64" else 5e-6
    return {"atol": limit, "rtol": limit}


def loss_or_gradient(lib, x, loss, result):
    if result == "value":
        return loss.detach()
    loss.backward(make(lib, values(torch.Size(loss.shape).numel(), 52), loss.shape,
                       str(loss.dtype).removeprefix("torch."), False))
    return x.grad


# Input shape, target shape, target and ignore_index.
CLASSES = {
    "batch": ((3, 4), (3,), [2, 0, 3], -100), "one_class": ((2, 1), (2,), [0, 0], -100),
    "no_batch": ((4,), (), [2], -100),
    "images": ((2, 3, 2, 2), (2, 2, 2), [0, 1, 2, 0, 2, 2, 1, 0], -100), "series": ((2, 3, 4), (2, 4), [0, 1, 2, 0, -100, 2, 1, 0], -100),
    "ignored": ((3, 4), (3,), [2, -100, 3], -100), "ignored_class": ((3, 4), (3,), [2, 0, 3], 2),
    "ignored_outside": ((3, 4), (3,), [2, 9, 3], 9), "all_ignored": ((2, 3), (2,), [-100, -100], -100),
    "no_classes": ((2, 0), (2,), [-100, -100], -100), "no_batch_no_classes": ((0,), (), [-100], -100), "no_batch_ignored": ((4,), (), [-100], -100), "empty": ((0, 3), (0,), [], -100), "empty_series": ((2, 3, 0), (2, 0), [], -100),
}


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("result", ["value", "gradient"])
@pytest.mark.parametrize("name", CLASSES)
def test_cross_entropy(request, name, result, reduction, dtype):
    shape, target_shape, target, ignore_index = CLASSES[name]
    data = values(torch.Size(shape).numel())

    def run(lib):
        x = make(lib, data, shape, dtype)
        loss = lib.nn.functional.cross_entropy(x, make(lib, target, target_shape, "int64", False),
                                               ignore_index=ignore_index, reduction=reduction)
        return loss_or_gradient(lib, x, loss, result)

    check(request, f"cross_entropy.{result}.{name}", {"data": data, "target": target, "reduction": reduction},
          lambda: run(torch), lambda: run(rustorch), **limits(dtype))


@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("target", [2, -100])
def test_cross_entropy_one_target_without_batch(request, target, reduction):
    # PyTorch 2.9.1 accepts a target of shape (1) here, but its backward raises a size mismatch.
    def run(lib, target_shape):
        x = make(lib, [1.0, 2.0, 3.0, 4.0], (4,))
        loss = lib.nn.functional.cross_entropy(x, make(lib, [target], target_shape, "int64", False), reduction=reduction)
        loss.backward()
        return lib.cat([loss.detach().reshape(1), x.grad])

    check(request, "cross_entropy.one_target", {"target": target, "reduction": reduction}, lambda: run(torch, ()), lambda: run(rustorch, (1,)), **limits("float32"))


@pytest.mark.parametrize("data", [[NAN, 1.0], [-INF, 1.0], [INF, 1.0], [1000.0, -1000.0], [-1000.0, 1000.0]])
@pytest.mark.parametrize("result", ["value", "gradient"])
def test_cross_entropy_special_values(request, data, result):
    def run(lib):
        x = make(lib, data, (1, 2))
        loss = lib.nn.functional.cross_entropy(x, make(lib, [0], (1,), "int64", False))
        return loss_or_gradient(lib, x, loss, result)

    check(request, f"cross_entropy.special.{result}", {"data": data}, lambda: run(torch), lambda: run(rustorch), **limits("float32"))


# Input shape and dtype, then target shape, dtype and values.
INVALID = {
    "too_large": ((2, 3), "float32", (2,), "int64", [0, 3]), "negative": ((2, 3), "float32", (2,), "int64", [-1, 0]),
    "batch_size": ((2, 3), "float32", (1,), "int64", [0]), "extra_size": ((1, 3, 2), "float32", (1, 3), "int64", [0, 0, 0]),
    "bool_target": ((2, 3), "float32", (2,), "bool", [True, False]), "int_input": ((2, 3), "int64", (2,), "int64", [0, 1]),
    "zero_dim": ((), "float32", (), "int64", [0]), "no_classes": ((2, 0), "float32", (2,), "int64", [0, 0]),
}


@pytest.mark.parametrize("name", INVALID)
def test_cross_entropy_errors(name):
    shape, dtype, target_shape, target_dtype, target = INVALID[name]
    for lib in (torch, rustorch):
        x = make(lib, [1] * torch.Size(shape).numel(), shape, dtype, False)
        with pytest.raises((ValueError, IndexError, RuntimeError)):
            lib.nn.functional.cross_entropy(x, make(lib, target, target_shape, target_dtype, False))


@pytest.mark.parametrize("dtype", FLOATS)
@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("result", ["value", "gradient", "target_gradient"])
@pytest.mark.parametrize("shapes", [((3, 4), (3, 4)), ((3, 4), (4,)), ((3, 1), (3,)), ((), ()), ((0, 2), (0, 2))])
def test_mse_loss(request, shapes, result, reduction, dtype):
    data = [values(torch.Size(shape).numel(), seed) for shape, seed in zip(shapes, (53, 54))]

    def run(lib):
        x, target = (make(lib, d, shape, dtype) for d, shape in zip(data, shapes))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loss = lib.nn.functional.mse_loss(x, target, reduction=reduction)
        return loss_or_gradient(lib, target if result == "target_gradient" else x, loss, result)

    check(request, f"mse_loss.{result}", {"data": data, "shapes": shapes, "reduction": reduction},
          lambda: run(torch), lambda: run(rustorch), **limits(dtype))


@pytest.mark.parametrize("dtypes", [("float32", "float64"), ("float32", "int64"), ("int64", "float32"),
                                    ("int64", "int64"), ("bool", "bool"), ("bool", "float32"), ("float64", "bool")])
def test_mse_loss_dtypes(request, dtypes):
    def run(lib):
        x, target = (make(lib, [True, False] if dtype == "bool" else [1, 3], (2,), dtype, False) for dtype in dtypes)
        return lib.nn.functional.mse_loss(x, target * 2 if dtypes[1] != "bool" else target)

    check(request, "mse_loss.dtypes", {"dtypes": dtypes}, lambda: run(torch), lambda: run(rustorch))


def test_mse_loss_warns_about_different_shapes():
    for lib in (torch, rustorch):
        with pytest.warns(UserWarning, match="different to the input size"):
            lib.nn.functional.mse_loss(make(lib, [1.0, 2.0], (2, 1)), make(lib, [1.0, 2.0], (2,)))


@pytest.mark.parametrize("name,dtype", [("mse_loss", "float32"), ("cross_entropy", "int64")])
def test_unknown_reduction(name, dtype):
    for lib in (torch, rustorch):
        x, target = make(lib, [1.0], (1, 1)), make(lib, [0], (1, 1) if name == "mse_loss" else (1,), dtype, False)
        with pytest.raises(ValueError, match="average is not a valid value for reduction"):
            getattr(lib.nn.functional, name)(x, target, reduction="average")


def test_classifier_training(request):
    # A two-layer network learns whether two numbers have the same sign.
    points = values(64, 55)
    target = [int((points[i] > 0) == (points[i + 1] > 0)) for i in range(0, 64, 2)]

    def run(lib):
        x, y = make(lib, points, (32, 2), "float64", False), make(lib, target, (32,), "int64", False)
        parameters = [make(lib, values(16, 56), (2, 8), "float64"), make(lib, [0.0] * 8, (8,), "float64"),
                      make(lib, values(16, 57), (8, 2), "float64"), make(lib, [0.0] * 2, (2,), "float64")]
        for step in range(100):
            w1, b1, w2, b2 = parameters
            loss = lib.nn.functional.cross_entropy((x @ w1 + b1).tanh() @ w2 + b2, y)
            if step == 0:
                first = loss.detach()
            loss.backward()
            with lib.no_grad():
                parameters = [(p - p.grad * 0.5).detach().requires_grad_() for p in parameters]
        assert loss < first * 0.2
        return lib.cat([p.detach().reshape(-1) for p in parameters])

    check(request, "train.classifier", {"steps": 100}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)
