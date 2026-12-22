"""Official PyTorch 2.9.1 comparisons for contiguous CPU float32 elementwise maximum.

PyTorch 2.9.1 returns a length- and platform-dependent sign for mixed-sign zero
ties (its SIMD body and scalar tail disagree), so those ties are not compared.
"""

import math
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, snapshot

INF, NAN = float("inf"), float("nan")
TINY = 1.401298464324817e-45
MAX = 3.4028234663852886e38


def seeded(shape, offset):
    rng = random.Random(SEED + offset)
    return [rng.uniform(-100, 100) for _ in range(math.prod(shape))]


# (scenario, shape_a, a, shape_b, b); a None value means seeded random data.
SCENARIOS = [
    ("scalar.basic", (), [7.5], (), [-2.0]),
    ("scalar.equal", (), [3.0], (), [3.0]),
    ("scalar.to_vector", (), [1.0], (4,), [-2.0, 0.5, 1.0, 9.0]),
    ("broadcast.same_shape", (2, 3), None, (2, 3), None),
    ("broadcast.row", (2, 3), None, (3,), None),
    ("broadcast.outer", (2, 1, 3), None, (1, 4, 1), None),
    ("broadcast.cross", (1, 3), None, (2, 1), None),
    ("broadcast.random", (3, 17), None, (17,), None),
    ("zero_size.same_shape", (2, 0, 3), [], (2, 0, 3), []),
    ("zero_size.broadcast", (2, 0, 3), [], (1, 3), [1.0, 2.0, 3.0]),
    ("zero_size.vector", (0,), [], (1,), [5.0]),
    ("ieee.nan", (6,), [NAN, 1.0, NAN, -NAN, INF, NAN], (6,), [1.0, NAN, NAN, 2.0, NAN, -INF]),
    ("ieee.infinities", (6,), [INF, -INF, INF, -INF, MAX, -MAX], (6,), [1.0, 1.0, -INF, -INF, INF, -INF]),
    ("ieee.signed_zero", (8,), [-0.0, 0.0, -1.0, -1.0, 1.0, 1.0, -0.0, 0.0],
     (8,), [-1.0, -1.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0]),
    ("ieee.subnormal", (4,), [TINY, -TINY, TINY, 0.5], (4,), [-TINY, TINY, 1.0, TINY]),
]


def build(shape, values, offset):
    values = seeded(shape, offset) if values is None else values
    return values, torch.tensor(values, dtype=torch.float32).reshape(shape), \
        rustorch.Tensor(values, list(shape))


@pytest.mark.parametrize("scenario,shape_a,a,shape_b,b", SCENARIOS,
                         ids=[item[0] for item in SCENARIOS])
def test_maximum(compare, scenario, shape_a, a, shape_b, b):
    a, ta, ra = build(shape_a, a, 0)
    b, tb, rb = build(shape_b, b, 1)
    before = [snapshot(ta), snapshot(tb), snapshot(ra), snapshot(rb)]

    def unchanged(record):
        after = [snapshot(ta), snapshot(tb), snapshot(ra), snapshot(rb)]
        record["operands_after"] = after
        # repr keeps the sign of zero and treats NaN consistently.
        assert repr(after) == repr(before)

    compare(f"maximum.{scenario}", {"a": a, "b": b, "shape_a": shape_a, "shape_b": shape_b},
            lambda: ta.maximum(tb), lambda: ra.maximum(rb), postcheck=unchanged)


@pytest.mark.parametrize("shape_a,shape_b", [((2, 2), (2, 3)), ((3,), (4,)), ((2, 0), (3,))])
def test_maximum_invalid_shape(compare, shape_a, shape_b):
    ta, tb = torch.ones(shape_a), torch.ones(shape_b)
    ra, rb = rustorch.Tensor.ones(list(shape_a)), rustorch.Tensor.ones(list(shape_b))
    compare("maximum.invalid_shape", {"shape_a": shape_a, "shape_b": shape_b},
            lambda: ta.maximum(tb), lambda: ra.maximum(rb),
            errors=({"RuntimeError"}, {"ValueError"}))
