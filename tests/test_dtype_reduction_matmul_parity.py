"""Official PyTorch 2.9.1 comparisons for reductions and matmul on bool/int64/float64.

Float32 is covered by test_reduction_parity.py and test_matmul_parity.py. Bool and
int64 results are integers, and wrapping int64 arithmetic is associative, so they
are compared exactly in any order. Float64 sum, mean, prod and matmul use the
same rounding-error-bound tolerances as the float32 suites, with float64's unit
roundoff; inputs whose every partial result is exact are compared bit-exactly.
"""

import math
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
U = 2.0**-53  # float64 unit roundoff


def seeded(n, low, high, offset):
    rng = random.Random(SEED + offset)
    return [rng.uniform(low, high) for _ in range(n)]


def tolerance(op, values):
    """(atol, rtol) bounding two float64 accumulation orders; zero when order-independent."""
    n = len(values)
    if op in ("amax", "amin") or n == 0 or not all(math.isfinite(v) for v in values):
        return 0.0, 0.0
    if op == "prod":
        exponents = [math.frexp(v)[1] - 1 for v in values if v != 0]
        if len(exponents) == n and all(abs(math.frexp(v)[0]) == 0.5 for v in values) and \
                sum(e for e in exponents if e > 0) < 1023 and sum(e for e in exponents if e < 0) > -1022:
            return 0.0, 0.0
        return 0.0, 2 * n * U
    try:
        abs_sum = math.fsum(abs(v) for v in values)
    except OverflowError:
        return 0.0, 0.0  # The true sum overflows, so both sides must give infinity.
    if all(v.is_integer() for v in values) and abs_sum < 2**53:
        return 0.0, 0.0
    bound = 2 * (8 + math.ceil(math.log2(n))) * U * abs_sum
    return (bound, 0.0) if op == "sum" else ((bound + U * abs_sum) / n, 0.0)


REDUCTIONS = ["sum", "mean", "prod", "amax", "amin"]
INT_POOL = [3, -2, 0, 7, 2**62 + 5, -(2**63), 2**63 - 1, -9]
DATA = {
    "bool": [
        ("mixed", (2, 3), [True, False, True, True, False, True]),
        ("all_true", (300,), [True] * 300),
        ("all_false", (4,), [False] * 4),
        ("scalar", (), [True]),
    ],
    "int64": [
        ("small", (2, 3), [1, -2, 3, -4, 5, -6]),
        ("extremes_wrap", (8,), INT_POOL),
        ("large", (100_003,), [i % 7 - 3 for i in range(100_003)]),
        ("powers", (63,), [2] * 63),
        ("scalar", (), [-5]),
    ],
    "float64": [
        ("small", (2, 3), [1.0, -2.5, 3.0, -4.0, 0.5, -6.0]),
        ("random_large", (1000, 100), seeded(100_000, -1e4, 1e4, 11)),
        ("tenths", (1_000_000,), [0.1] * 1_000_000),
        ("powers_of_two", (1000,), [2.0, -0.5, 4.0, -0.25] * 20 + [-1.0] * 920),
        ("random_prod", (25, 40), seeded(1000, 0.9, 1.1, 12)),
        ("ieee_nan", (4,), [1.0, NAN, -2.0, 3.0]),
        ("ieee_infinity", (3,), [1.0, INF, -2.0]),
        ("ieee_opposite_infinities", (2,), [INF, -INF]),
        ("ieee_negative_zeros", (3,), [-0.0, -0.0, -0.0]),
        ("ieee_subnormal", (3,), [5e-324, 5e-324, -5e-324]),
        ("ieee_overflow", (2,), [1.7e308, 1.7e308]),
        ("scalar", (), [2.5]),
    ],
}
REDUCTION_CASES = [(op, dtype, *item) for dtype, items in DATA.items() for item in items
                   for op in REDUCTIONS]


def expected_error(function):
    try:
        function()
        return None
    except NotImplementedError:  # A RuntimeError subclass, so it is checked first.
        return ({"NotImplementedError"}, {"ValueError"})
    except RuntimeError:
        return ({"RuntimeError"}, {"ValueError"})


def unchanged_check(*tensors, record_values=True):
    before = [snapshot(t) for t in tensors]

    def check(record):
        after = [snapshot(t) for t in tensors]
        if record_values:
            record["operands_after"] = after
        assert repr(after) == repr(before)
    return check


@pytest.mark.parametrize("op,dtype,scenario,shape,values", REDUCTION_CASES,
                         ids=[f"{c[0]}.{c[1]}.{c[2]}" for c in REDUCTION_CASES])
def test_reduction(request, op, dtype, scenario, shape, values):
    reference_tensor = torch.tensor(values, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(values, list(shape), dtype=dtype)
    reference = lambda: getattr(reference_tensor, op)()  # noqa: E731
    errors = expected_error(reference)
    atol, rtol = tolerance(op, values) if dtype == "float64" else (0.0, 0.0)
    small = len(values) <= 64
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dtype.{dtype}.{scenario}",
                  dtype="float32" if errors else str(reference().dtype).removeprefix("torch."),
                  atol=atol, rtol=rtol),
             {"shape": shape, "numel": len(values), "atol": atol, "rtol": rtol}
             | ({"data": values} if small else {"seed_derived": True}),
             reference, lambda: getattr(candidate_tensor, op)(), errors=errors,
             postcheck=None if errors else
             unchanged_check(reference_tensor, candidate_tensor, record_values=small))


@pytest.mark.parametrize("op", REDUCTIONS)
@pytest.mark.parametrize("dtype", ["bool", "int64", "float64"])
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)], ids=str)
def test_reduction_zero_size(request, op, dtype, shape):
    reference = lambda: getattr(torch.zeros(shape, dtype=getattr(torch, dtype)), op)()  # noqa: E731
    errors = expected_error(reference)
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dtype.{dtype}.zero_size",
                  dtype="float32" if errors else str(reference().dtype).removeprefix("torch.")),
             {"shape": shape, "dtype": dtype}, reference,
             lambda: getattr(rustorch.Tensor.zeros(list(shape), dtype=dtype), op)(),
             errors=errors)


def matmul_tolerance(dtype, a, b):
    if dtype != "float64" or a.numel() == 0 or b.numel() == 0 or \
            not (a.isfinite().all() and b.isfinite().all()):
        return 0.0
    bound = (a.abs() @ b.abs()).max().item()
    if torch.equal(a, a.round()) and torch.equal(b, b.round()) and bound < 2**53:
        return 0.0
    return 2 * (a.shape[-1] + 2) * U * bound


def ints(n, offset):
    rng = random.Random(SEED + offset)
    return [rng.randint(-9, 9) for _ in range(n)]


def bools(n, offset):
    rng = random.Random(SEED + offset)
    return [rng.random() < 0.5 for _ in range(n)]


MATMUL_SHAPES = [
    ("dot", (5,), (5,)), ("matrix_vector", (3, 4), (4,)), ("vector_matrix", (4,), (4, 3)),
    ("matrix", (2, 3), (3, 4)), ("matrix_large", (33, 70), (70, 17)),
    ("zero_inner", (2, 0), (0, 3)), ("zero_rows", (0, 3), (3, 4)), ("zero_columns", (2, 3), (3, 0)),
    ("zero_dot", (0,), (0,)), ("zero_inner_vector", (2, 0), (0,)), ("one_by_one", (1, 1), (1, 1)),
]


def matmul_data(dtype, shape, offset):
    n = math.prod(shape)
    if dtype == "bool":
        return bools(n, offset)
    if dtype == "int64":
        return ints(n, offset)
    rng = random.Random(SEED + offset)
    return [rng.uniform(-10, 10) for _ in range(n)]


MATMUL_CASES = [(dtype, *item) for dtype in ["bool", "int64", "float64"] for item in MATMUL_SHAPES]
MATMUL_CASES += [
    ("int64", "wrap", (1, 2), (2, 1)),
    ("float64", "ieee", (1, 2), (2, 1)),
    ("float64", "integer_valued", (33, 70), (70, 17)),
]


@pytest.mark.parametrize("dtype,scenario,shape_a,shape_b", MATMUL_CASES,
                         ids=[f"{c[0]}.{c[1]}" for c in MATMUL_CASES])
def test_matmul(request, dtype, scenario, shape_a, shape_b):
    a, b = matmul_data(dtype, shape_a, 20), matmul_data(dtype, shape_b, 21)
    if scenario == "wrap":
        a, b = [2**62, 2**62], [4, 4]
    elif scenario == "ieee":
        a, b = [INF, 1.0], [0.0, 1.0]
    elif scenario == "integer_valued":
        a, b = [float(v) for v in ints(len(a), 22)], [float(v) for v in ints(len(b), 23)]
    torch_dtype = getattr(torch, dtype)
    ta = torch.tensor(a, dtype=torch_dtype).reshape(shape_a)
    tb = torch.tensor(b, dtype=torch_dtype).reshape(shape_b)
    ra, rb = rustorch.Tensor(a, list(shape_a), dtype=dtype), rustorch.Tensor(b, list(shape_b), dtype=dtype)
    reference = lambda: ta @ tb  # noqa: E731
    errors = expected_error(reference)
    atol = matmul_tolerance(dtype, ta, tb)
    small = len(a) + len(b) <= 64
    run_case(Case(test_id=request.node.nodeid, api_id=f"matmul.dtype.{dtype}.{scenario}",
                  dtype="float32" if errors else dtype, atol=atol),
             {"shape_a": shape_a, "shape_b": shape_b, "atol": atol}
             | ({"a": a, "b": b} if small else {"seed_derived": True}),
             reference, lambda: ra @ rb, errors=errors,
             postcheck=None if errors else unchanged_check(ta, tb, ra, rb, record_values=small))


@pytest.mark.parametrize("left,right", [(a, b) for a in ["bool", "int64", "float32", "float64"]
                                        for b in ["bool", "int64", "float32", "float64"] if a != b])
@pytest.mark.parametrize("shape_a,shape_b", [((2,), (2,)), ((2, 2), (2,)), ((2,), (2, 2)),
                                             ((2, 2), (2, 2))], ids=str)
def test_matmul_mixed_dtypes_are_rejected(request, left, right, shape_a, shape_b):
    # PyTorch reports bool matrix-vector as unimplemented before checking dtypes.
    ta, tb = torch.ones(shape_a, dtype=getattr(torch, left)), torch.ones(shape_b, dtype=getattr(torch, right))
    ra = rustorch.Tensor.ones(list(shape_a), dtype=left)
    rb = rustorch.Tensor.ones(list(shape_b), dtype=right)
    run_case(Case(test_id=request.node.nodeid, api_id=f"matmul.dtype.mixed.{left}_{right}"),
             {"shape_a": shape_a, "shape_b": shape_b, "dtypes": [left, right]},
             lambda: ta @ tb, lambda: ra @ rb, errors=expected_error(lambda: ta @ tb))
