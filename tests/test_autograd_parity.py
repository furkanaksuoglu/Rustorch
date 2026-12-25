"""Official PyTorch 2.9.1 comparisons for `requires_grad`, `backward`, `grad` and `no_grad`.

Not compared, because Rustorch differs on purpose:
- Operations without a derivative rule raise for tracked tensors, listed in UNSUPPORTED.
- Changing a tensor in place after it was used: PyTorch refuses `backward`, Rustorch saved the
  original values and gives the gradient of the original computation.
"""

import random
import threading

import pytest
import rustorch
import torch

from test_index_assign_parity import compare


def make(library, values, shape, dtype="float32", requires_grad=True):
    if library is torch:
        return torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape).requires_grad_(requires_grad)
    return rustorch.Tensor(values, list(shape), dtype=dtype).requires_grad_(requires_grad)


def numbers(shape, start):
    count = 1
    for size in shape:
        count *= size
    return [((i * 7 + start) % 11 - 4) / 4 for i in range(count)]


def add_twice(a, b):
    return a + b + a


# name: (function, shape of a, shape of b)
CASES = {
    "add": (lambda a, b: a + b, (2, 3), (2, 3)), "add_broadcast": (lambda a, b: a + b, (2, 3), (3,)),
    "add_both_broadcast": (lambda a, b: a + b, (2, 1, 3), (4, 1)), "add_zero_dim": (lambda a, b: a + b, (2, 3), ()),
    "sub": (lambda a, b: a - b, (2, 3), (1, 3)), "mul": (lambda a, b: a * b, (2, 3), (2, 3)),
    "mul_broadcast": (lambda a, b: a * b, (3, 1), (2, 1, 4)), "mul_zero_dim": (lambda a, b: a * b, (), (2, 3)),
    "both_zero_dim": (lambda a, b: a * b, (), ()), "empty": (lambda a, b: a * b, (0, 3), (3,)),
    "scalars": (lambda a, b: 2 * a - 1 + (3 - b) * 0.5, (2, 3), (2, 3)),
    "same_operand": (lambda a, b: a * a + b, (2, 3), (3,)), "reused": (lambda a, b: (a * b + a) * (a - b), (2, 3), (3,)),
    "add_twice": (add_twice, (2,), (2,)), "clone": (lambda a, b: a.clone() * b, (2, 3), (2, 3)),
    "detach": (lambda a, b: a * b + a.detach() * a, (2, 3), (2, 3)),
    "sum": (lambda a, b: a.sum() * b, (2, 3), (4,)), "sum_dim": (lambda a, b: a.sum(1) * b, (2, 3), (2,)),
    "sum_keepdim": (lambda a, b: a.sum(1, keepdim=True) * b, (2, 3), (2, 3)),
    "sum_dims": (lambda a, b: a.sum((0, -1)) * b, (2, 3, 4), (3,)), "sum_zero_dim": (lambda a, b: a.sum() * b, (), ()),
    "sum_empty": (lambda a, b: a.sum(0) * b, (0, 3), (3,)),
    "matmul": (lambda a, b: a @ b, (2, 3), (3, 4)), "matmul_dot": (lambda a, b: a @ b, (3,), (3,)),
    "matmul_vector": (lambda a, b: a @ b, (2, 3), (3,)), "vector_matmul": (lambda a, b: a @ b, (3,), (3, 2)),
    "matmul_column": (lambda a, b: a @ b, (3, 1), (1, 2)), "matmul_empty": (lambda a, b: a @ b, (2, 0), (0, 3)),
    "matmul_same": (lambda a, b: a @ a @ b, (3, 3), (3,)),
    "matmul_batch": (lambda a, b: a @ b, (2, 3, 4), (2, 4, 2)), "matmul_batch_matrix": (lambda a, b: a @ b, (2, 3, 4), (4, 2)),
    "matmul_batch_vector": (lambda a, b: (a @ b * (a @ b + 1)).sum(), (2, 3, 4), (4,)), "matmul_vector_batch": (lambda a, b: (a @ b * (a @ b + 1)).sum(), (4,), (2, 4, 3)),  # No -0.0.
    "matmul_matrix_batch": (lambda a, b: a @ b, (3, 4), (2, 4, 2)), "matmul_batch_broadcast": (lambda a, b: a @ b, (2, 1, 3, 4), (3, 4, 2)),
    "matmul_batch_one": (lambda a, b: a @ b, (1, 3, 4), (2, 4, 2)), "matmul_batch_empty": (lambda a, b: a @ b, (2, 3, 0), (2, 0, 2)),
    "matmul_batch_views": (lambda a, b: a.transpose(-1, -2) @ b.transpose(-1, -2), (2, 4, 3), (2, 2, 4)),
    "matmul_no_batch": (lambda a, b: a @ b, (0, 3, 4), (1, 4, 2)),
    "neg": (lambda a, b: -a * b, (2, 3), (3,)), "div": (lambda a, b: a / b, (2, 3), (2, 3)),
    "div_broadcast": (lambda a, b: a / (b.abs() + 0.5), (3, 1), (2, 1, 4)), "div_zero_dim": (lambda a, b: a / b, (2, 3), ()),
    "div_scalar": (lambda a, b: a / 3 - 3 / b, (2, 3), (2, 3)), "div_same": (lambda a, b: a / a + b / a, (3,), (3,)),
    "abs": (lambda a, b: a.abs() * b, (3, 4), (4,)), "square": (lambda a, b: (a - b).square(), (3, 4), (4,)),
    "exp": (lambda a, b: a.exp() * b, (2, 3), (3,)), "log": (lambda a, b: a.log() + b.log(), (2, 3), (3,)),
    "sqrt": (lambda a, b: (a.square() + 0.5).sqrt() * (b.square() + 0.5).sqrt(), (3, 4), (4,)),
    "mean": (lambda a, b: a.mean() * b, (2, 3), (4,)), "mean_dim": (lambda a, b: a.mean(1) * b, (2, 3), (2,)),
    "mean_keepdim": (lambda a, b: a.mean((0, -1), keepdim=True) * b, (2, 3, 4), (3, 4)),
    "mean_empty": (lambda a, b: a.mean(1) * b, (0, 3), (1,)), "mean_nothing": (lambda a, b: a.mean(0) * b, (0, 3), (3,)),
    "mean_zero_dim": (lambda a, b: a.mean() * b, (), ()),
    "mse": (lambda a, b: (a - b).square().mean(), (4, 3), (3,)),
    "layer": (lambda a, b: ((a @ b - 1) * (a @ b - 1)).sum(), (2, 3), (3, 2)),
}


MIXED = "float32_float64"
# exp, log and sqrt can differ by a few ULP between platforms (see test_where_clamp_math_parity.py),
# and sums of inexact values depend on the order of addition. Everything else is compared exactly.
ROUNDED = ("div", "exp", "log", "sqrt", "mean", "mse")


@pytest.mark.parametrize("leaf", ["a", "b"])
@pytest.mark.parametrize("name,dtypes", [
    (name, dtypes) for name in CASES for dtypes in ("float32", "float64", MIXED)
    if dtypes != MIXED or not ("matmul" in name or name == "layer")])  # matmul needs equal dtypes.
def test_gradients(request, name, dtypes, leaf):
    function, *shapes = CASES[name]
    kinds = (dtypes.split("_") * 2)[:2]
    values = [numbers(shape, start) for start, shape in enumerate(shapes)]

    def run(library):
        a, b = (make(library, v, s, k) for v, s, k in zip(values, shapes, kinds))
        out = function(a, b)
        assert out.requires_grad and not out.is_leaf
        weights = numbers(out.shape, 5)
        out.backward(make(library, weights, out.shape, str(out.dtype).removeprefix("torch."), False))
        return a.grad if leaf == "a" else b.grad

    limit = 1e-14 if dtypes == "float64" else 1e-6
    tolerance = {"atol": limit, "rtol": limit} if name.startswith(ROUNDED) else {}
    compare(request, f"backward.{name}", {"values": values, "shapes": shapes, "leaf": leaf},
            lambda: run(torch), lambda: run(rustorch), **tolerance)


@pytest.mark.parametrize("index", [0, 1, 3])
@pytest.mark.parametrize("seed", range(40))
def test_random_graphs(request, seed, index):
    """Graphs that reuse tensors in random ways. matmul may round differently, as in test_matmul_parity.py."""
    def run(library):
        choose = random.Random(seed)
        leaves = [make(library, numbers((3, 3), i), (3, 3), "float64", i != 2) for i in range(4)]
        tensors = list(leaves)
        for _ in range(12):
            a, b = choose.choice(tensors), choose.choice(tensors)
            tensors.append(choose.choice([
                lambda: a + b, lambda: a - b, lambda: a * b * 0.5, lambda: (a @ b) * 0.1, lambda: a.sum(0) - b,
                lambda: a * b.sum(1, keepdim=True) * 0.1])())
        total = leaves[0].sum() + leaves[1].sum() + leaves[3].sum()
        for tensor in tensors[-4:]:
            total = total + (tensor * 0.1).sum()
        total.backward()
        return leaves[index].grad

    compare(request, "backward.random", {"seed": seed, "leaf": index}, lambda: run(torch), lambda: run(rustorch), atol=1e-12, rtol=1e-12)


def leaf(library):
    return make(library, [1.0, -2.0, 0.5], (3,))


def accumulate(library):
    x = leaf(library)
    for _ in range(3):
        (x * x).sum().backward()
    return x.grad


def shared_grad(library):
    x = leaf(library)
    x.sum().backward()
    before = x.grad
    (x * x).sum().backward()
    return before


def separate_grads(library):
    x, y = leaf(library), leaf(library)
    (x + y).sum().backward()
    x.sum().backward()
    return y.grad


def reset(library):
    x = leaf(library)
    (x * x).sum().backward()
    x.grad = None
    x.sum().backward()
    return x.grad


def zero_in_place(library):
    x = leaf(library)
    (x * x).sum().backward()
    gradient = x.grad
    gradient *= 0
    x.sum().backward()
    return x.grad


def retain(library):
    x = leaf(library)
    y = (x * x).sum()
    y.backward(retain_graph=True)
    y.backward()
    return x.grad


def twice(library):
    x = leaf(library)
    y = (x * x).sum()
    y.backward()
    y.backward()


def twice_without_saved_values(library):
    x = leaf(library)
    y = (x + x).sum()
    y.backward()
    y.backward()
    return x.grad


def neg_twice(library):
    x = leaf(library)
    y = (-x).mean()
    y.backward()
    y.backward()
    return x.grad


def saves_input_twice(library):
    x = leaf(library)
    y = x.square().sum()
    y.backward()
    y.backward()


def saves_result_twice(library):
    x = leaf(library)
    y = x.exp().sum()
    y.backward()
    y.backward()


def special(operation, values=None):
    values = values or [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 2.0, -3.0, 0.5, 1e30, 1e-30, -1e30]

    def run(library):
        x = make(library, values, (len(values),))
        operation(x).sum().backward()
        return x.grad
    return run


def frozen(library):
    x, y = leaf(library), leaf(library)
    y.requires_grad_(False)
    (x * y).sum().backward()
    assert y.grad is None and y.is_leaf and not y.requires_grad
    return x.grad


def frozen_after_use(library):
    x, y = leaf(library), leaf(library)
    x.sum().backward()
    total = (x * y).sum()
    x.requires_grad = False
    total.backward()
    return x.grad


def train(library):
    """Fit y = x @ w with gradient descent."""
    x, y = make(library, numbers((4, 3), 1), (4, 3), requires_grad=False), make(library, numbers((4,), 3), (4,), requires_grad=False)
    w = leaf(library)
    for _ in range(20):
        error = x @ w - y
        (error * error).sum().backward()
        with library.no_grad():
            w -= w.grad * 0.05
        assert w.requires_grad and w.is_leaf
        w.grad = None
    return w.detach()


def no_grad(library):
    x = leaf(library)
    try:
        with library.no_grad():
            with library.no_grad():
                pass
            y = x * 2
            raise KeyError
    except KeyError:
        pass
    assert not y.requires_grad and y.is_leaf and (x * 2).requires_grad
    return y


def update_leaf(library):
    x = leaf(library)
    x += 1


def write_detached(library):
    x = leaf(library)
    x.detach()[0] = 9
    return x.detach()


def view_twice(library):
    x = leaf(library)
    y = x[1:].reshape(2, 1).sum()
    y.backward()
    y.backward()
    return x.grad


def list_index_twice(library):
    x = leaf(library)
    y = x[[0, 0, 2]].sum()
    y.backward()
    y.backward()


def list_index_retained(library):
    x = leaf(library)
    y = x[[0, 0, 2]].sum()
    y.backward(retain_graph=True)
    y.backward()
    return x.grad


def run_twice(function):
    def run(library):
        x = leaf(library)
        y = function(library, x).sum()
        y.backward()
        y.backward()
        return x.grad
    return run


BEHAVIOR = {
    "prod_twice!": run_twice(lambda lib, x: x.prod()), "amax_twice!": run_twice(lambda lib, x: x.amax()),
    "maximum_twice!": run_twice(lambda lib, x: x.maximum(x.detach())), "clamp_twice!": run_twice(lambda lib, x: x.clamp(min=0)),
    "where_twice!": run_twice(lambda lib, x: lib.where(x > 0, x, 0.0)), "cat_twice": run_twice(lambda lib, x: lib.cat([x, x])),
    "view_twice": view_twice, "list_index_twice!": list_index_twice, "list_index_retained": list_index_retained,
    "accumulate": accumulate, "shared_grad": shared_grad, "separate_grads": separate_grads, "reset": reset,
    "zero_in_place": zero_in_place, "retain": retain, "twice!": twice, "twice_without_saved_values": twice_without_saved_values,
    "neg_twice": neg_twice, "saves_input_twice!": saves_input_twice, "saves_result_twice!": saves_result_twice,
    "special_abs": special(lambda x: x.abs()), "special_square": special(lambda x: x.square()),
    "special_exp": special(lambda x: x.exp()), "special_log": special(lambda x: x.log()),
    "special_sqrt": special(lambda x: x.sqrt()), "special_div": special(lambda x: x / x.detach()),
    "special_divisor": special(lambda x: x.detach() / x), "special_reciprocal": special(lambda x: 3 / x),
    "prod_large": special(lambda x: x.prod(), [1e30, 1e20, 0.0, 2.0]), "prod_small": special(lambda x: x.prod(0), [1e-20, 1e-30, 1e30, 0.0]),
    "frozen": frozen, "frozen_after_use": frozen_after_use, "train": train, "no_grad": no_grad,
    "update_leaf!": update_leaf, "write_detached": write_detached,
    "not_tracked!": lambda lib: make(lib, [1.0], (1,), requires_grad=False).backward(),
    "not_scalar!": lambda lib: (leaf(lib) * 2).backward(),
    "wrong_gradient_shape!": lambda lib: (leaf(lib) * 2).backward(make(lib, [1.0, 1.0], (2,), requires_grad=False)),
    "integers!": lambda lib: make(lib, [1], (1,), "int64"),
    "untrack_result!": lambda lib: (leaf(lib) * 2).requires_grad_(False),
}


@pytest.mark.parametrize("name", BEHAVIOR)
def test_behavior(request, name):
    tolerance = {"atol": 1e-6, "rtol": 1e-6} if name in ("train", "special_exp", "special_log", "special_sqrt") else {}  # These may round differently.
    compare(request, f"autograd.{name}", {"case": name}, lambda: BEHAVIOR[name](torch), lambda: BEHAVIOR[name](rustorch), **tolerance)


# Views and indexing of a (2, 3, 4) tensor.
VIEWS = {
    "reshape": lambda x: x.reshape(4, -1), "reshape_copy": lambda x: x.transpose(0, 2).reshape(6, 4), "view": lambda x: x.view(-1),
    "same_shape": lambda x: x.view(2, 3, 4), "flatten": lambda x: x.flatten(1), "unsqueeze": lambda x: x.unsqueeze(-1),
    "squeeze": lambda x: x[:, :1].squeeze(), "squeeze_dim": lambda x: x[:1].squeeze(0), "squeeze_nothing": lambda x: x.squeeze(1),
    "transpose": lambda x: x.transpose(0, 2), "permute": lambda x: x.permute(2, 0, 1), "permute_other": lambda x: x.permute(1, 2, 0),
    "t": lambda x: x[0].t(), "T": lambda x: x[1].T, "contiguous": lambda x: x.permute(1, 2, 0).contiguous(),
    "row": lambda x: x[1], "column": lambda x: x[:, -1], "element": lambda x: x[1, 2, 3], "step": lambda x: x[:, ::2, 1::2],
    "none": lambda x: x[None, :, 1, None], "ellipsis": lambda x: x[..., 1:3], "everything": lambda x: x[...], "empty": lambda x: x[:, 3:],
    "chained": lambda x: x.permute(2, 0, 1)[1:, :, ::2][:, 1], "list": lambda x: x[[1, 0]], "repeated": lambda x: x[:, [0, 0, 2, 0]],
    "pairs": lambda x: x[[0, 1, 1], [2, 0, 0]], "separated": lambda x: x[[0, 1], :, [3, 3]], "empty_list": lambda x: x[[]],
    "mask": lambda x: x[x > 0], "row_mask": lambda x: x[[True, False]], "true": lambda x: x[True], "false": lambda x: x[False],
    "list_of_view": lambda x: x.transpose(0, 2)[[3, 0, 3], 1:], "view_of_list": lambda x: x[[1, 1]].transpose(0, 1)[2],
}

NAN = float("nan")
A = [1.0, 2.0, 3.0, NAN, 1.0, -0.0, 5.0, float("inf"), -1.0, 1.0, 3.0, 1.0]
B = [1.0, 3.0, 2.0, 1.0, NAN, 0.0, 5.0, float("inf"), 0.0, 2.0, 2.0, 1.0]
C = [2.0, 3.5, 2.5, 2.0, 2.0, 0.0, 1.0, 1.0, NAN, 1.0, 1.0, 1.0]

# Functions of the library and three (3, 4) tensors made from A, B and C, with ties, NaN and crossed bounds.
SELECTIONS = {
    "maximum": lambda lib, a, b, c: lib.where(c > 1, a.maximum(b), c), "minimum": lambda lib, a, b, c: a.minimum(b) + c,
    "maximum_same": lambda lib, a, b, c: a.maximum(a) + b + c, "maximum_broadcast": lambda lib, a, b, c: a.maximum(b[1]) + b.minimum(c[:, :1]),
    "clamp": lambda lib, a, b, c: a.clamp(b, c), "clamp_min": lambda lib, a, b, c: a.clamp(b, None) + c, "clamp_max": lambda lib, a, b, c: a.clamp(None, c) + b,
    "clamp_broadcast": lambda lib, a, b, c: a.clamp(b[0], c[:, 1:2]), "relu": lambda lib, a, b, c: a.clamp(min=0) + b.clamp(max=2) + c.clamp(1, 2.0),
    "clamp_nan": lambda lib, a, b, c: a.clamp(min=NAN) + b.clamp(NAN, 2) + c.clamp(max=NAN), "clamp_crossed": lambda lib, a, b, c: a.clamp(3, 1) + b + c,
    "where": lambda lib, a, b, c: lib.where(a > b, b, c) + a, "where_number": lambda lib, a, b, c: lib.where(a > 1, b, 0.0) + lib.where(b > 1, 1.0, c) + a,
    "where_broadcast": lambda lib, a, b, c: lib.where(a[:, :1] > 0, b[0], c) + a,
    "cat": lambda lib, a, b, c: lib.cat([a, b[:1], c, a]), "cat_dim": lambda lib, a, b, c: lib.cat([a, b[:, 1:3], c[:, :0], c], -1),
    "stack": lambda lib, a, b, c: lib.stack([a, b, c, b]), "stack_last": lambda lib, a, b, c: lib.stack([a, b, c], -1),
    "stack_zero_dim": lambda lib, a, b, c: lib.stack([a[0, 0], b[1, 1], c[2, 2]]),
    "stack_empty": lambda lib, a, b, c: lib.stack([a[0, :0], b[0, :0], c[0, :0]], 1),
    "cat_skips_empty": lambda lib, a, b, c: lib.cat([a, b[0, :0], c]),
}

# Reductions of a (2, 3, 4) tensor, whose values are listed in REDUCED_VALUES.
REDUCTIONS = {
    "prod": lambda x: x.prod(), "prod_dim": lambda x: x.prod(1), "prod_first": lambda x: x.prod(0, keepdim=True), "prod_last": lambda x: x.prod(-1),
    "prod_view": lambda x: x.transpose(0, 2).prod(1), "prod_one": lambda x: x[:, :1].prod(1), "prod_zero_dim": lambda x: x[0, 0, 1].prod(),
    "prod_empty": lambda x: x[:, :0].prod(1), "prod_all_empty": lambda x: x[:, :0].prod(),
    "amax": lambda x: x.amax(), "amax_dim": lambda x: x.amax(1), "amax_dims": lambda x: x.amax((0, 2)), "amax_keepdim": lambda x: x.amax(-1, keepdim=True),
    "amax_view": lambda x: x.permute(2, 0, 1).amax(0), "amax_zero_dim": lambda x: x[0, 0, 1].amax(),
    "amin": lambda x: x.amin(), "amin_dim": lambda x: x.amin(0), "amin_dims": lambda x: x.amin((1, 2)), "amin_keepdim": lambda x: x.amin((0, 1), keepdim=True),
}
REDUCED_VALUES = {
    "distinct": [((i * 7) % 5 - 1.5) / 2 for i in range(24)],
    "ties": [1.5 if i % 5 in (0, 1, 3) else -0.5 for i in range(24)],
    "one_zero": [0.0 if i == 6 else ((i * 7) % 5 - 1.5) / 2 for i in range(24)],
    "zeros": [(i % 7 - 3) / 2 if i % 5 in (0, 2) else 0.0 for i in range(24)],
    "nan": [float("nan") if i == 9 else (i % 6 - 2.5) / 2 for i in range(24)],
    "infinity": [float("inf") if i in (3, 9) else ((i * 7) % 5 - 1.5) / 2 for i in range(24)],
}

UNSUPPORTED = {
    "assign_value": lambda x: rustorch.Tensor.zeros([3, 2]).__setitem__(slice(None), x),
    "in_place_value": lambda x: rustorch.Tensor.zeros([3, 2]).__iadd__(x), "in_place_result": lambda x: (x * 1).__iadd__(1),
    "in_place_row": lambda x: x[0].__iadd__(1), "assign_result": lambda x: (x * 1).__setitem__(0, 1.0),
}


@pytest.mark.parametrize("name", UNSUPPORTED)
def test_unsupported_operations_raise(name):
    values = numbers((3, 2), 0)
    with pytest.raises(ValueError, match="does not support gradients yet"):
        UNSUPPORTED[name](make(rustorch, values, (3, 2)))
    with rustorch.no_grad():
        UNSUPPORTED[name](make(rustorch, values, (3, 2)))
    UNSUPPORTED[name](make(rustorch, values, (3, 2), requires_grad=False))


def test_results_without_gradients_are_allowed():
    x = make(rustorch, [1.0, -1.0], (2,))
    assert (x * x).grad is None
    assert not (x > 0).requires_grad and not x.to("int64").requires_grad
    assert x.to("float32").requires_grad and x.contiguous().requires_grad
    double = x.to("float64")
    (double * double).sum().backward()
    assert (x.grad.dtype, x.grad.data) == ("float32", [2.0, -2.0])
    with pytest.raises(TypeError):
        x.grad = x


def test_backward_uses_the_values_of_the_forward_pass():
    x, y = make(rustorch, [1.0, 2.0], (2,)), make(rustorch, [3.0, 4.0], (2,), requires_grad=False)
    total = (x * y).sum()
    y *= 100
    total.backward()
    assert x.grad.data == [3.0, 4.0]  # PyTorch raises: y was modified by an in-place operation.


def test_backward_uses_saved_results_after_in_place_changes():
    x = make(rustorch, [4.0, 9.0], (2,))
    y = x.sqrt()
    total = y.sum()
    with rustorch.no_grad():
        y *= 100
        x *= 100
    total.backward()
    assert x.grad.data == [0.25, make(rustorch, [1 / 6], (1,)).data[0]]


def test_failed_backward_changes_no_gradient():
    x, y = leaf(rustorch), leaf(rustorch)
    product = (x * x).sum()
    product.backward()
    with pytest.raises(ValueError, match="second time"):
        (product + y.sum()).backward()
    assert y.grad is None and x.grad.data == [2.0, -4.0, 1.0]


def test_clamp_with_bounds_of_different_shapes():
    # PyTorch 2.9.1 raises here: "output with shape [] doesn't match the broadcast shape [3]".
    x, low = make(rustorch, [-1.0], ()), make(rustorch, [0.0], ())
    high = make(rustorch, [2.0, 0.5, -2.0], (3,))
    out = x.clamp(low, high)
    assert out.data == [0.0, 0.0, -2.0]
    out.sum().backward()
    assert (x.grad.data, low.grad.data, high.grad.data) == ([0.0], [2.0], [0.0, 0.0, 1.0])


def test_no_grad_object_shared_by_threads():
    shared, x = rustorch.no_grad(), leaf(rustorch)
    shared.__enter__()
    results = []

    def other():
        with shared:
            pass
        results.append((x * 2).requires_grad)
        shared.__enter__()  # Never left: only this thread is affected.

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    results.append((x * 2).requires_grad)
    shared.__exit__(None, None, None)
    results.append((x * 2).requires_grad)
    assert results == [True, False, True]


def test_wrong_operand_types_are_reported_first():
    x = leaf(rustorch)
    with pytest.raises(TypeError):
        x += "a"


@pytest.mark.parametrize("leaf", range(3))
@pytest.mark.parametrize("dtypes", ["float32", "float64", "mixed"])
@pytest.mark.parametrize("name", SELECTIONS)
def test_selection_gradients(request, name, dtypes, leaf):
    kinds = ["float32", "float64", "float32"] if dtypes == "mixed" else [dtypes] * 3

    def run(library):
        leaves = [make(library, values, (3, 4), kind) for values, kind in zip((A, B, C), kinds)]
        out = SELECTIONS[name](library, *leaves)
        out.backward(make(library, numbers(out.shape, 5), out.shape, str(out.dtype).removeprefix("torch."), False))
        return leaves[leaf].grad

    compare(request, f"backward.{name}", {"leaf": leaf, "dtypes": kinds}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("index", range(4))
def test_neural_network_training(request, index):
    """A two-layer ReLU network gets the same weights as PyTorch after 100 steps."""
    def run(library):
        x = make(library, numbers((8, 3), 2), (8, 3), "float64", False)
        y = (x[:, :1] * x[:, 1:2] - x[:, 2:]).clamp(max=1)
        w1, b1 = make(library, numbers((3, 6), 4), (3, 6), "float64"), make(library, numbers((6,), 1), (6,), "float64")
        w2, b2 = make(library, numbers((6, 1), 3), (6, 1), "float64"), make(library, [0.0], (1,), "float64")
        parameters, losses = [w1, b1, w2, b2], []
        for _ in range(100):
            loss = ((x @ w1 + b1).clamp(min=0) @ w2 + b2 - y).square().mean()
            loss.backward()
            losses.append(loss.detach())
            with library.no_grad():
                for parameter in parameters:
                    parameter -= parameter.grad * 0.05
                    parameter.grad = None
        assert (losses[-1] < losses[0] * 0.1), "training must reduce the loss"
        return parameters[index].detach()

    compare(request, "autograd.network", {"parameter": index}, lambda: run(torch), lambda: run(rustorch), atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("values", REDUCED_VALUES)
@pytest.mark.parametrize("name", REDUCTIONS)
def test_reduction_gradients(request, name, values, dtype):
    def run(library):
        x = make(library, REDUCED_VALUES[values], (2, 3, 4), dtype)
        out = REDUCTIONS[name](x)
        out.backward(make(library, [weight + 0.1 for weight in numbers(out.shape, 5)], out.shape, dtype, False))
        return x.grad

    # Products round differently in a different order.
    limit = (1e-14 if dtype == "float64" else 1e-6) if name.startswith("prod") else 0.0
    compare(request, f"backward.{name}", {"values": values}, lambda: run(torch), lambda: run(rustorch), atol=limit, rtol=limit)


@pytest.mark.parametrize("name", VIEWS)
def test_view_gradients(request, name):
    def run(library):
        x = make(library, numbers((2, 3, 4), 1), (2, 3, 4))
        out = VIEWS[name](x * 2)
        assert out.requires_grad and not out.is_leaf
        out.backward(make(library, numbers(out.shape, 5), out.shape, requires_grad=False))
        return x.grad

    compare(request, f"backward.view.{name}", {"view": name}, lambda: run(torch), lambda: run(rustorch))


@pytest.mark.parametrize("name", [name for name in VIEWS if name != "view"])  # view(-1) raises in both.
def test_views_of_a_noncontiguous_leaf(request, name):
    def run(library):
        base = make(library, numbers((5, 3, 2), 1), (5, 3, 2), requires_grad=False)
        x = base[1:].transpose(0, 2).requires_grad_()  # Shape (2, 3, 4) with an offset.
        out = VIEWS[name](x)
        out.backward(make(library, numbers(out.shape, 5), out.shape, requires_grad=False))
        # PyTorch keeps the leaf's memory order in its gradient; Rustorch's is contiguous.
        return x.grad.contiguous()

    compare(request, f"backward.noncontiguous.{name}", {"view": name}, lambda: run(torch), lambda: run(rustorch))


def test_iterating_a_tracked_tensor():
    x = make(rustorch, [1.0, 2.0, 3.0, 4.0], (2, 2))
    rows = list(x)
    assert len(rows) == 2 and all(row.requires_grad for row in rows)
    (rows[1] * rows[1]).sum().backward()
    assert x.grad.data == [0.0, 0.0, 6.0, 8.0]
    with pytest.raises(TypeError, match="iteration over a 0-d tensor"):
        list(x.sum())


def test_long_graphs_do_not_overflow_the_stack():
    x = make(rustorch, [1.0], (1,))
    total = x
    for _ in range(100_000):
        total = total + x
    total.backward()
    assert x.grad.data == [100_001.0]
    del total
