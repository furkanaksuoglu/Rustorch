"""Official PyTorch 2.9.1 comparisons for manual_seed, rand and randn.

The same seed must give the same numbers. rand is compared exactly. randn uses log, sin and
cos, which differ slightly between math libraries, so it is compared with a tolerance.
"""

import pytest
import rustorch
import torch
from test_where_clamp_math_parity import check

SIZES = [(), (1,), (3,), (15,), (16,), (17,), (31,), (32,), (4, 5), (0, 3), (700,), (2, 3, 50)]
SEEDS = [0, 42, -1, -(2**63), 2**32 + 5, 2**64 - 1]


def draw(lib, function, size, dtype):
    return getattr(lib, function)(*size, dtype=getattr(torch, dtype) if lib is torch else dtype) if size else \
        getattr(lib, function)((), dtype=getattr(torch, dtype) if lib is torch else dtype)


def limits(function, dtype):
    if function == "rand":
        return {}
    limit = 1e-14 if dtype == "float64" else 5e-6
    return {"atol": limit, "rtol": limit}


@pytest.mark.parametrize("function", ["rand", "randn"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("size", SIZES)
def test_sizes(request, function, dtype, size):
    def run(lib):
        lib.manual_seed(7)
        return draw(lib, function, size, dtype)

    check(request, f"{function}.size", {"size": size}, lambda: run(torch), lambda: run(rustorch), **limits(function, dtype))


@pytest.mark.parametrize("function", ["rand", "randn"])
@pytest.mark.parametrize("seed", SEEDS)
def test_seeds(request, function, seed):
    def run(lib):
        lib.manual_seed(seed)
        return draw(lib, function, (5,), "float32")

    check(request, f"{function}.seed", {"seed": seed}, lambda: run(torch), lambda: run(rustorch), **limits(function, "float32"))


def test_sequence_of_calls(request):
    # Small randn calls make two numbers at a time and keep one, also across other calls.
    calls = [("randn", (3,), "float32"), ("rand", (2,), "float32"), ("randn", (1,), "float64"), ("randn", (20,), "float32"),
             ("randn", (1,), "float32"), ("rand", (0,), "float64"), ("rand", (5,), "float64"), ("randn", (15,), "float64")]

    def run(lib):
        lib.manual_seed(1)
        return lib.cat([draw(lib, *call).to(torch.float64 if lib is torch else "float64") for call in calls])

    check(request, "random.sequence", {"calls": calls}, lambda: run(torch), lambda: run(rustorch), atol=5e-6, rtol=5e-6)


def test_seed_drops_the_kept_number(request):
    def run(lib):
        lib.manual_seed(1)
        lib.randn(1)
        lib.manual_seed(1)
        return lib.randn(2)

    check(request, "random.reseed", {}, lambda: run(torch), lambda: run(rustorch), **limits("randn", "float32"))


def test_size_arguments():
    for lib in (torch, rustorch):
        for size in [(2, 3), ((2, 3),), ([2, 3],)]:
            assert tuple(lib.rand(*size).shape) == (2, 3)
        for size in [(-1,), (2.0,), (True,), ()]:
            with pytest.raises((TypeError, ValueError, RuntimeError)):
                lib.rand(*size)


@pytest.mark.parametrize("function", ["rand", "randn"])
@pytest.mark.parametrize("dtype", ["int64", "bool"])
def test_needs_a_float_dtype(function, dtype):
    for lib in (torch, rustorch):
        with pytest.raises((ValueError, RuntimeError)):
            draw(lib, function, (2,), dtype)


@pytest.mark.parametrize("seed", [2**64, -(2**63) - 1, 2**200])
def test_seed_out_of_range(seed):
    for lib in (torch, rustorch):
        with pytest.raises(ValueError):
            lib.manual_seed(seed)
