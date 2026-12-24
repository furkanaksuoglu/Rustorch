"""Official PyTorch 2.9.1 comparisons for 1-D and 2-D CPU float32 matmul.

PyTorch delegates float32 matmul to a platform BLAS whose blocking, FMA use and
accumulation order differ between CPUs. Integer-valued inputs whose dot products
stay below 2**24 are exact in any order and are compared bit-exactly; random
inputs use a per-case tolerance derived from the dot-product rounding-error
bound of both implementations. Every record stores the observed max_abs_error.
"""

import math
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
MAX = 3.4028234663852886e38
U = 2.0 ** -24


def tolerance(a, b):
    """Return the absolute tolerance for matmul of float32 tensors a and b."""
    a64, b64 = a.to(torch.float64).abs(), b.to(torch.float64).abs()
    if a.numel() == 0 or b.numel() == 0 or not (a64.isfinite().all() and b64.isfinite().all()):
        return 0.0
    k = a.shape[-1]
    bound = torch.matmul(a64, b64).max().item()
    exact_inputs = torch.equal(a, a.round()) and torch.equal(b, b.round())
    if exact_inputs and bound < 2 ** 24:
        return 0.0  # Every partial integer dot product is exact in float32.
    # A length-k dot product has error <= k * u * sum|a||b| for each implementation.
    return 2 * (k + 2) * U * bound


def ints(shape, offset):
    rng = random.Random(SEED + offset)
    return [float(rng.randint(-9, 9)) for _ in range(math.prod(shape))]


def floats(shape, offset):
    rng = random.Random(SEED + offset)
    return [rng.uniform(-10, 10) for _ in range(math.prod(shape))]


# (scenario, shape_a, a, shape_b, b)
SCENARIOS = [
    ("dot.integer", (5,), ints((5,), 0), (5,), ints((5,), 1)),
    ("dot.random", (1000,), floats((1000,), 2), (1000,), floats((1000,), 3)),
    ("matrix_vector.integer", (3, 4), ints((3, 4), 4), (4,), ints((4,), 5)),
    ("vector_matrix.integer", (4,), ints((4,), 6), (4, 3), ints((4, 3), 7)),
    ("matrix.scalar_like", (1, 1), [3.0], (1, 1), [-2.0]),
    ("matrix.integer", (2, 3), ints((2, 3), 8), (3, 4), ints((3, 4), 9)),
    ("matrix.integer_large", (33, 70), ints((33, 70), 10), (70, 17), ints((70, 17), 11)),
    ("matrix.random", (64, 128), floats((64, 128), 12), (128, 32), floats((128, 32), 13)),
    ("matrix.random_tall", (200, 3), floats((200, 3), 14), (3, 5), floats((3, 5), 15)),
    ("zero_size.inner", (2, 0), [], (0, 3), []),
    ("zero_size.rows", (0, 3), [], (3, 4), ints((3, 4), 16)),
    ("zero_size.columns", (2, 3), ints((2, 3), 17), (3, 0), []),
    ("zero_size.dot", (0,), [], (0,), []),
    ("ieee.infinity_times_zero", (1, 2), [INF, 1.0], (2, 1), [0.0, 1.0]),
    ("ieee.nan", (2, 2), [1.0, NAN, 2.0, 3.0], (2, 2), [1.0, 2.0, 3.0, 4.0]),
    ("ieee.overflow", (1, 2), [MAX, MAX], (2, 1), [2.0, 1.0]),
    ("ieee.negative_zero", (1, 1), [-0.0], (1, 1), [1.0]),
]


def build(shape, values):
    return torch.tensor(values, dtype=torch.float32).reshape(shape), \
        rustorch.Tensor(values, list(shape))


@pytest.mark.parametrize("scenario,shape_a,a,shape_b,b", SCENARIOS,
                         ids=[item[0] for item in SCENARIOS])
@pytest.mark.parametrize("syntax", ["method", "operator"])
def test_matmul(request, scenario, shape_a, a, shape_b, b, syntax):
    ta, ra = build(shape_a, a)
    tb, rb = build(shape_b, b)
    before = [snapshot(ta), snapshot(tb), snapshot(ra), snapshot(rb)]

    def unchanged(record):
        after = [snapshot(ta), snapshot(tb), snapshot(ra), snapshot(rb)]
        if len(a) + len(b) <= 64:  # Large operands would exceed the CI evidence size bound.
            record["operands_after"] = after
        assert repr(after) == repr(before)

    atol = tolerance(ta, tb)
    api = f"matmul.{scenario}" if syntax == "method" else f"matmul.operator.{scenario}"
    inputs = {"shape_a": shape_a, "shape_b": shape_b, "atol": atol}
    if len(a) + len(b) <= 64:
        inputs |= {"a": a, "b": b}
    run_case(Case(test_id=request.node.nodeid, api_id=api, atol=atol), inputs,
             (lambda: ta.matmul(tb)) if syntax == "method" else (lambda: ta @ tb),
             (lambda: ra.matmul(rb)) if syntax == "method" else (lambda: ra @ rb),
             postcheck=unchanged)


@pytest.mark.parametrize("shape_a,shape_b", [
    ((2, 3), (4, 5)), ((3,), (4,)), ((2, 3), (4,)), ((4,), (3, 2)), ((), (3,)), ((3, 3), ()),
])
def test_matmul_invalid_shape(request, shape_a, shape_b):
    ta, tb = torch.ones(shape_a), torch.ones(shape_b)
    ra, rb = rustorch.Tensor.ones(list(shape_a)), rustorch.Tensor.ones(list(shape_b))
    run_case(Case(test_id=request.node.nodeid, api_id="matmul.invalid_shape"),
             {"shape_a": shape_a, "shape_b": shape_b},
             lambda: ta.matmul(tb), lambda: ra.matmul(rb),
             errors=({"RuntimeError"}, {"ValueError"}))


def test_matmul_batched_is_explicitly_unsupported():
    # PyTorch broadcasts batched matmul; Rustorch must refuse rather than guess.
    assert torch.ones(2, 2, 3).matmul(torch.ones(3, 4)).shape == (2, 2, 4)
    with pytest.raises(ValueError, match="only 1-D and 2-D"):
        rustorch.Tensor.ones([2, 2, 3]).matmul(rustorch.Tensor.ones([3, 4]))
