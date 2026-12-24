"""Official PyTorch 2.9.1 comparisons for sum/mean/prod/amax/amin with dim and keepdim.

The main dataset uses powers of two (and small integers for int64), so every
slice sum, mean and product is exact in any accumulation order and is compared
bit-exactly for all four dtypes. A separate random float dataset checks real
rounding against per-output error bounds of both implementations.
"""

import math
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
OPS = ["sum", "mean", "prod", "amax", "amin"]
DTYPES = ["bool", "int64", "float32", "float64"]
U = {"float32": 2.0**-24, "float64": 2.0**-53}

# (shape, dim) pairs; prod accepts only a single int dim.
SCENARIOS = [
    ((2, 3, 4), 0), ((2, 3, 4), 1), ((2, 3, 4), 2), ((2, 3, 4), -1), ((2, 3, 4), -3),
    ((2, 3, 4), (0, 2)), ((2, 3, 4), [2, 0]), ((2, 3, 4), (0, 1, 2)), ((2, 3, 4), ()),
    ((2, 3, 4), [-1, -2]), ((5,), 0), ((5,), -1), ((), 0), ((), -1), ((), ()),
    ((3, 1, 2), 1), ((1, 4), 0), ((0, 3), 0), ((0, 3), 1), ((2, 0, 3), (0, 2)),
    ((2, 0, 3), 1), ((2, 0, 3), (1, 2)), ((3, 0), ()),
]


def values(dtype, count, offset):
    rng = random.Random(SEED + offset)
    if dtype == "bool":
        return [rng.random() < 0.6 for _ in range(count)]
    if dtype == "int64":
        return [rng.randint(-9, 9) for _ in range(count)]
    # Powers of two keep slice sums, means and products exact in any order.
    return [rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]) for _ in range(count)]


def expected_error(function):
    try:
        function()
        return None
    except TypeError:
        return ({"TypeError"}, {"TypeError"})
    except IndexError:
        return ({"IndexError"}, {"ValueError"})
    except RuntimeError:
        return ({"RuntimeError"}, {"ValueError"})


def output_dtype(function, errors):
    return "float32" if errors else str(function().dtype).removeprefix("torch.")


# keepdim only changes the output shape, computed by code shared by every op, so
# it is exercised on sum (int64 accumulation) and amax (empty-dim errors).
CASES = [(op, dtype, shape, dim, keepdim) for op in OPS for dtype in DTYPES
         for shape, dim in SCENARIOS for keepdim in (False, True)
         if (op != "prod" or isinstance(dim, int)) and (not keepdim or op in ("sum", "amax"))]


@pytest.mark.parametrize("op,dtype,shape,dim,keepdim", CASES,
                         ids=[f"{c[0]}.{c[1]}.{c[2]}.dim{c[3]}{'.keepdim' if c[4] else ''}"
                              for c in CASES])
def test_dim_reduction(request, op, dtype, shape, dim, keepdim):
    data = values(dtype, math.prod(shape), len(shape))
    reference_tensor = torch.tensor(data, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(data, list(shape), dtype=dtype)
    reference = lambda: getattr(reference_tensor, op)(dim=dim, keepdim=keepdim)  # noqa: E731
    errors = expected_error(reference)
    before = [snapshot(reference_tensor), snapshot(candidate_tensor)]

    def unchanged(record):
        # Inputs are already logged; only the comparison is kept to bound CI evidence size.
        after = [snapshot(reference_tensor), snapshot(candidate_tensor)]
        assert repr(after) == repr(before)

    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dim.{dtype}",
                  dtype=output_dtype(reference, errors)),
             {"data": data, "shape": shape, "dim": dim, "keepdim": keepdim},
             reference, lambda: getattr(candidate_tensor, op)(dim=dim, keepdim=keepdim),
             errors=errors, postcheck=None if errors else unchanged)


SPECIAL = [1.0, NAN, -2.0, INF, -0.0, -0.0, 3.0, -INF, 0.5, -0.0, NAN, 2.0]


@pytest.mark.parametrize("op", OPS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_ieee_values_per_slice(request, op, dtype, dim):
    reference_tensor = torch.tensor(SPECIAL, dtype=getattr(torch, dtype)).reshape(3, 4)
    candidate_tensor = rustorch.Tensor(SPECIAL, [3, 4], dtype=dtype)
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dim.ieee.{dtype}", dtype=dtype),
             {"data": SPECIAL, "shape": (3, 4), "dim": dim},
             lambda: getattr(reference_tensor, op)(dim=dim),
             lambda: getattr(candidate_tensor, op)(dim=dim))


def bound(op, dtype, tensor, dim):
    """Absolute tolerance from the worst output slice's rounding-error bound."""
    magnitudes = tensor.to(torch.float64).abs()
    dims = dim if isinstance(dim, tuple) else (dim,)
    n = math.prod(tensor.shape[d] for d in dims)
    u = U[dtype]
    if op == "prod":
        return 2 * n * u * magnitudes.prod(dim=dims[0]).max().item()
    worst = magnitudes.sum(dim=dims).max().item()
    total = 2 * (8 + math.ceil(math.log2(n))) * u * worst
    return total if op == "sum" else (total + u * worst) / n


# torch.prod accepts a single dim, so it gets no tuple case.
RANDOM_CASES = [(op, dim) for op in ["sum", "mean", "prod"] for dim in [0, 1, -1, (0, 2)]
                if op != "prod" or isinstance(dim, int)]


@pytest.mark.parametrize("op,dim", RANDOM_CASES, ids=[f"{op}.{dim}" for op, dim in RANDOM_CASES])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_random_float_rounding(request, op, dtype, dim):
    shape = (64, 33, 5)
    rng = random.Random(SEED + 99)
    low, high = (0.9, 1.1) if op == "prod" else (-1e3, 1e3)
    data = [rng.uniform(low, high) for _ in range(math.prod(shape))]
    reference_tensor = torch.tensor(data, dtype=getattr(torch, dtype)).reshape(shape)
    candidate_tensor = rustorch.Tensor(data, list(shape), dtype=dtype)
    atol = bound(op, dtype, reference_tensor, dim)
    run_case(Case(test_id=request.node.nodeid, api_id=f"{op}.dim.random.{dtype}", dtype=dtype,
                  atol=atol),
             {"shape": shape, "dim": dim, "atol": atol, "seed_derived": True},
             lambda: getattr(reference_tensor, op)(dim=dim),
             lambda: getattr(candidate_tensor, op)(dim=dim))


# Not compared: strings (PyTorch named dimensions) and bools inside a list, which
# PyTorch's argument parser accepts after an int (`[0, True]`) but rejects first (`(False,)`).
@pytest.mark.parametrize("dim", [True, 1.5, [1.0], (False,)], ids=str)
def test_invalid_dim_types(request, dim):
    reference_tensor, candidate_tensor = torch.ones(2, 3), rustorch.Tensor.ones([2, 3])
    run_case(Case(test_id=request.node.nodeid, api_id="sum.dim.invalid_type"),
             {"dim": repr(dim)}, lambda: reference_tensor.sum(dim=dim),
             lambda: candidate_tensor.sum(dim=dim), errors=({"TypeError"}, {"TypeError"}))
