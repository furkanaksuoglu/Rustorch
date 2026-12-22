"""Official PyTorch 2.9.1 comparisons for contiguous CPU float32 true division."""

import math
import operator
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, snapshot

TINY = 1.401298464324817e-45
MAX = 3.4028234663852886e38
MIN_NORMAL = 1.1754943508222875e-38
INF, NAN = float("inf"), float("nan")


def seeded(shape, offset):
    rng = random.Random(SEED + offset)
    return [rng.uniform(-100, 100) for _ in range(math.prod(shape))]


# (scenario, shape_a, a, shape_b, b); a None value means seeded random data.
SCENARIOS = [
    ("scalar.basic", (), [7.5], (), [2.0]),
    ("scalar.inexact", (), [1.0], (), [3.0]),
    ("scalar.to_vector", (), [6.0], (3,), [1.0, -2.0, 4.0]),
    ("broadcast.same_shape", (2, 3), None, (2, 3), None),
    ("broadcast.row", (2, 3), None, (3,), None),
    ("broadcast.outer", (2, 1, 3), None, (1, 4, 1), None),
    ("broadcast.cross", (1, 3), None, (2, 1), None),
    ("broadcast.random", (3, 17), None, (17,), None),
    ("zero_size.same_shape", (2, 0, 3), [], (2, 0, 3), []),
    ("zero_size.broadcast", (2, 0, 3), [], (1, 3), [1.0, 2.0, 3.0]),
    ("zero_size.vector", (0,), [], (1,), [5.0]),
    ("ieee.zeros_and_infinities", (12,), [
        1.0, -1.0, 0.0, -0.0, 0.0, INF, -INF, INF, 1.0, -1.0, 5.0, -5.0,
    ], (12,), [
        0.0, 0.0, 0.0, 0.0, -2.0, INF, 2.0, -0.0, INF, INF, -INF, -INF,
    ]),
    ("ieee.nan", (4,), [NAN, 1.0, NAN, -NAN], (4,), [1.0, NAN, NAN, 2.0]),
    ("ieee.extremes", (8,), [
        MAX, -MAX, MAX, TINY, -TINY, MIN_NORMAL, 1.0, MAX,
    ], (8,), [
        0.5, 0.5, MAX, 2.0, 2.0, 4.0, MAX, TINY,
    ]),
]


def build(shape, values, offset):
    values = seeded(shape, offset) if values is None else values
    return values, torch.tensor(values, dtype=torch.float32).reshape(shape), \
        rustorch.Tensor(values, list(shape))


@pytest.mark.parametrize("scenario,shape_a,a,shape_b,b", SCENARIOS,
                         ids=[item[0] for item in SCENARIOS])
@pytest.mark.parametrize("syntax", ["method", "operator"])
def test_div(compare, scenario, shape_a, a, shape_b, b, syntax):
    a, ta, ra = build(shape_a, a, 0)
    b, tb, rb = build(shape_b, b, 1)
    before = [snapshot(ta), snapshot(tb), snapshot(ra), snapshot(rb)]

    def unchanged(record):
        after = [snapshot(ta), snapshot(tb), snapshot(ra), snapshot(rb)]
        record["operands_after"] = after
        # NaN-safe comparison: repr keeps the sign of zero and matches NaN to NaN.
        assert repr(after) == repr(before)

    if syntax == "method":
        compare(f"div.{scenario}", {"a": a, "b": b, "shape_a": shape_a, "shape_b": shape_b},
                lambda: ta.div(tb), lambda: ra.div(rb), postcheck=unchanged)
    else:
        compare(f"div.operator.{scenario}",
                {"a": a, "b": b, "shape_a": shape_a, "shape_b": shape_b},
                lambda: operator.truediv(ta, tb), lambda: operator.truediv(ra, rb),
                postcheck=unchanged)


@pytest.mark.parametrize("syntax", ["method", "operator"])
@pytest.mark.parametrize("shape_a,shape_b", [((2, 2), (2, 3)), ((3,), (4,)), ((2, 0), (3,))])
def test_div_invalid_shape(compare, syntax, shape_a, shape_b):
    ta, tb = torch.ones(shape_a), torch.ones(shape_b)
    ra, rb = rustorch.Tensor.ones(list(shape_a)), rustorch.Tensor.ones(list(shape_b))
    prefix = "div.invalid_shape" if syntax == "method" else "div.operator.invalid_shape"
    compare(prefix, {"shape_a": shape_a, "shape_b": shape_b},
            (lambda: ta.div(tb)) if syntax == "method" else (lambda: ta / tb),
            (lambda: ra.div(rb)) if syntax == "method" else (lambda: ra / rb),
            errors=({"RuntimeError"}, {"ValueError"}))
