"""Official PyTorch 2.9.1 comparisons for whole-tensor CPU float32 reductions.

amax and amin are order-independent and compared bit-exactly. PyTorch's float32
sum, mean and prod use a CPU-dependent vectorized accumulation order, so no
fixed order reproduces them bit-for-bit. Those three are compared against
per-case tolerances derived from the floating-point error bounds of both
implementations. Every record stores the observed max_abs_error. Inputs whose
every partial result is exactly representable (small integers for sum/mean,
powers of two for prod) are order-independent and compared bit-exactly, which
catches structural errors such as dropped or repeated elements.
"""

import math
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
MAX = 3.4028234663852886e38
TINY = 1.401298464324817e-45
U = 2.0 ** -24  # float32 unit roundoff
EXACT = ("amax", "amin")


def tolerance(op, values):
    """Return (atol, rtol) bounding the gap between two float32 accumulation orders."""
    n = len(values)
    if op in EXACT or n == 0:
        return 0.0, 0.0
    stored = torch.tensor(values, dtype=torch.float32).tolist()
    if op == "prod":
        exponents = [math.frexp(v)[1] - 1 for v in stored if v != 0]
        if len(exponents) == n and all(abs(math.frexp(v)[0]) == 0.5 for v in stored) and \
                sum(e for e in exponents if e > 0) < 127 and sum(e for e in exponents if e < 0) > -126:
            # No partial product in any order can overflow or underflow, so it is exact.
            return 0.0, 0.0
        # Any multiplication order has relative error at most about n * u.
        return 0.0, 2 * n * U
    abs_sum = math.fsum(abs(v) for v in stored)
    if all(v.is_integer() for v in stored) and abs_sum < 2 ** 24:
        return 0.0, 0.0  # Every partial integer sum is exact in float32.
    if not math.isfinite(abs_sum):
        return 0.0, 0.0
    # Pairwise/cascade summation error <= (block + log2 n) * u * sum|x|, for each side.
    sum_bound = 2 * (8 + math.ceil(math.log2(n))) * U * abs_sum
    if op == "sum":
        return sum_bound, 0.0
    return (sum_bound + U * abs_sum) / n, 0.0


def seeded(n, low, high, offset=0):
    rng = random.Random(SEED + offset)
    return [rng.uniform(low, high) for _ in range(n)]


COMMON = [
    ("scalar.positive", (), [2.5]),
    ("scalar.negative", (), [-7.25]),
    ("multidimensional.matrix", (2, 3), [1.0, -2.5, 3.0, -4.0, 0.5, -6.0]),
    ("multidimensional.rank_four", (2, 1, 3, 2), [float(v) for v in range(-6, 6)]),
    ("ieee.nan", (4,), [1.0, NAN, -2.0, 3.0]),
    ("ieee.infinity", (3,), [1.0, INF, -2.0]),
    ("ieee.opposite_infinities", (2,), [INF, -INF]),
    ("ieee.negative_zeros", (3,), [-0.0, -0.0, -0.0]),
    ("ieee.subnormal", (3,), [TINY, TINY, -TINY]),
]

SCENARIOS = {
    "sum": COMMON + [
        ("multidimensional.random_small", (3, 17), seeded(51, -1e4, 1e4)),
        ("multidimensional.random_large", (1000, 100), seeded(100_000, -1e4, 1e4, 1)),
        ("multidimensional.random_odd", (10007,), seeded(10_007, -1.0, 1.0, 2)),
        ("multidimensional.integer_large", (100_003,), [float(i % 7 - 3) for i in range(100_003)]),
        ("ieee.overflow", (2,), [MAX, MAX]),
    ],
    "mean": COMMON + [
        ("multidimensional.random_small", (3, 17), seeded(51, -1e4, 1e4)),
        ("multidimensional.random_large", (1000, 100), seeded(100_000, -1e4, 1e4, 1)),
        ("multidimensional.random_positive", (10007,), seeded(10_007, 0.0, 1.0, 2)),
        ("multidimensional.integer_large", (100_003,), [float(i % 7 - 2) for i in range(100_003)]),
    ],
    "prod": COMMON + [
        ("multidimensional.random", (25, 40), seeded(1000, 0.9, 1.1, 3)),
        ("multidimensional.powers_of_two", (1000,), [2.0, -0.5, 4.0, -0.25] * 20 + [-1.0] * 920),
        ("ieee.overflow", (2,), [MAX, 2.0]),
        ("ieee.underflow", (2,), [1e-30, 1e-30]),
        ("ieee.signed_zero", (3,), [-0.0, 2.0, 3.0]),
    ],
    "amax": COMMON + [
        ("multidimensional.random", (100, 101), seeded(10_100, -1e4, 1e4, 4)),
        ("ieee.signed_zero_vs_negative", (3,), [-1.0, -0.0, -2.0]),
        ("ieee.extremes", (3,), [-MAX, MAX, -INF]),
    ],
    "amin": COMMON + [
        ("multidimensional.random", (100, 101), seeded(10_100, -1e4, 1e4, 4)),
        ("ieee.signed_zero_vs_positive", (3,), [1.0, -0.0, 2.0]),
        ("ieee.extremes", (3,), [-MAX, MAX, INF]),
    ],
}

CASES = [(op, *scenario) for op, items in SCENARIOS.items() for scenario in items]


@pytest.mark.parametrize("op,scenario,shape,values", CASES,
                         ids=[f"{case[0]}.{case[1]}" for case in CASES])
def test_reduction(request, op, scenario, shape, values):
    reference = torch.tensor(values, dtype=torch.float32).reshape(shape)
    candidate = rustorch.Tensor(values, list(shape))
    before = [snapshot(reference), snapshot(candidate)]

    def unchanged(record):
        after = [snapshot(reference), snapshot(candidate)]
        if len(values) <= 64:  # Large operands would exceed the CI evidence size bound.
            record["operands_after"] = after
        # repr keeps the sign of zero and treats NaN consistently.
        assert repr(after) == repr(before)

    atol, rtol = tolerance(op, values)
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.{scenario}", atol=atol, rtol=rtol),
             {"shape": shape, "numel": len(values), "atol": atol, "rtol": rtol}
             | ({"data": values} if len(values) <= 64 else {"seed_derived": True}),
             lambda: getattr(reference, op)(), lambda: getattr(candidate, op)(),
             postcheck=unchanged)


@pytest.mark.parametrize("op", list(SCENARIOS))
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)])
def test_reduction_zero_size(request, op, shape):
    reference, candidate = torch.zeros(shape), rustorch.Tensor.zeros(list(shape))
    errors = ({"RuntimeError"}, {"ValueError"}) if op in EXACT else None
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.zero_size"),
             {"shape": shape}, lambda: getattr(reference, op)(),
             lambda: getattr(candidate, op)(), errors=errors)
