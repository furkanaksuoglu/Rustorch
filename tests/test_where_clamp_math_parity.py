"""Official PyTorch 2.9.1 comparisons for where, clamp, exp, log and sqrt on every dtype.

where and clamp are compared bit-exactly. Rust's sqrt is correctly rounded, which
test_sqrt_is_correctly_rounded checks exactly; PyTorch's x86 builds can be 1 ULP off,
so sqrt is compared with PyTorch within 1 ULP. PyTorch computes exp and log with its own vectorized library, while
Rust uses the platform libm. Measured on macOS arm64 over 200,000 random inputs,
they differ by at most 1 ULP in float32 and not at all in float64. They are compared
within 4 ULP (relative), plus 4 of the smallest subnormal steps for subnormal results.
Special values (NaN, infinities, signed zeros, log(0) = -inf) must match exactly.

Not compared: mixed-sign zero ties against tensor clamp bounds, which PyTorch 2.9.1
resolves differently by tensor length and position (Rustorch keeps the input, as
PyTorch's scalar path does). For the same reason, tensors of 8 or more float32
elements are not compared with a single NaN number bound or a mixed-sign zero tie:
PyTorch's ARM vector loop propagates that NaN, while its scalar, float64 and x86
loops ignore it, as Rustorch does everywhere.
"""

import math
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
DTYPES = ["bool", "int64", "float32", "float64"]
POOLS = {
    "bool": [True, False, True, False, True, True],
    "int64": [3, -2, 0, 2**24 + 1, -(2**62), 7],
    "float32": [1.5, -0.0, NAN, -2.25, INF, 0.0],
    "float64": [0.1, -0.0, NAN, 1e300, -INF, 2.5],
}


def tensors(dtype, shape, offset=0, signed_zero=True):
    count = 1
    for dimension in shape:
        count *= dimension
    pool = POOLS[dtype]
    if not signed_zero:
        pool = [-1.0 if isinstance(v, float) and v == 0 and str(v) == "-0.0" else v for v in pool]
    data = [pool[(i + offset) % len(pool)] for i in range(count)]
    return (data, torch.tensor(data, dtype=getattr(torch, dtype)).reshape(shape),
            rustorch.Tensor(data, list(shape), dtype=dtype))


def condition(shape, offset=0):
    count = 1
    for dimension in shape:
        count *= dimension
    flags = [(i + offset) % 3 != 1 for i in range(count)]
    return (torch.tensor(flags, dtype=torch.bool).reshape(shape),
            rustorch.Tensor(flags, list(shape), dtype="bool"))


def expected_error(function):
    try:
        function()
        return None
    except NotImplementedError:  # A RuntimeError subclass, so it is checked first.
        return ({"NotImplementedError"}, {"ValueError"})
    except TypeError:
        return ({"TypeError"}, {"TypeError"})
    except IndexError:
        return ({"IndexError"}, {"ValueError"})
    except RuntimeError:
        return ({"RuntimeError"}, {"ValueError"})


def check(request, api_id, inputs, reference, candidate, *, atol=0.0, rtol=0.0, watch=()):
    errors = expected_error(reference)
    before = [snapshot(t) for t in watch]

    def unchanged(record):
        after = [snapshot(t) for t in watch]
        assert repr(after) == repr(before)

    run_case(Case(test_id=request.node.nodeid, api_id=api_id, atol=atol, rtol=rtol,
                  dtype="float32" if errors else str(reference().dtype).removeprefix("torch.")),
             inputs, reference, candidate, errors=errors, postcheck=unchanged)


WHERE_LAYOUTS = [((6,), (6,), (6,)), ((2, 1), (3,), (2, 3)), ((2, 3), (), (3,))]
WHERE_CASES = [(a, b, layout) for a in DTYPES for b in DTYPES for layout in WHERE_LAYOUTS]


@pytest.mark.parametrize("left,right,layout", WHERE_CASES,
                         ids=[f"{c[0]}_{c[1]}.{c[2]}" for c in WHERE_CASES])
def test_where_tensors(request, left, right, layout):
    shape_c, shape_a, shape_b = layout
    tc, rc = condition(shape_c)
    a, ta, ra = tensors(left, shape_a, 0)
    b, tb, rb = tensors(right, shape_b, 3)
    check(request, f"where.tensor.{left}_{right}", {"a": a, "b": b, "layout": layout},
          lambda: torch.where(tc, ta, tb), lambda: rustorch.where(rc, ra, rb), watch=(ta, tb, ra, rb))


WHERE_SCALARS = [True, 0, -3, 2.5, NAN, -0.0]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("scalar", WHERE_SCALARS, ids=repr)
@pytest.mark.parametrize("position", ["input", "other", "method"])
def test_where_scalar(request, dtype, scalar, position):
    tc, rc = condition((6,))
    data, tt, rt = tensors(dtype, (6,))
    if position == "input":
        reference, candidate = lambda: torch.where(tc, scalar, tt), lambda: rustorch.where(rc, scalar, rt)
    elif position == "other":
        reference, candidate = lambda: torch.where(tc, tt, scalar), lambda: rustorch.where(rc, rt, scalar)
    else:
        reference, candidate = lambda: tt.where(tc, scalar), lambda: rt.where(rc, scalar)
    check(request, f"where.scalar.{position}.{dtype}", {"data": data, "scalar": scalar},
          reference, candidate, watch=(tt, rt))


@pytest.mark.parametrize("pair", [(True, False), (1, 0), (1, 0.5), (True, 2), (2.5, -0.0), (False, NAN)],
                         ids=repr)
def test_where_two_numbers(request, pair):
    tc, rc = condition((6,))
    check(request, "where.numbers", {"pair": pair},
          lambda: torch.where(tc, *pair), lambda: rustorch.where(rc, *pair))


@pytest.mark.parametrize("case", ["int_condition", "float_condition", "shape_mismatch", "string",
                                  "other_overflow", "input_overflow", "numbers_overflow", "rounds_to_max"])
def test_where_errors(request, case):
    _, tf, rf = tensors("float32", (6,))
    _, ti, ri = tensors("int64", (6,))
    tc, rc = condition((6,))
    if case == "int_condition":
        reference, candidate = lambda: torch.where(ti, tf, tf), lambda: rustorch.where(ri, rf, rf)
    elif case == "float_condition":
        reference, candidate = lambda: torch.where(tf, tf, tf), lambda: rustorch.where(rf, rf, rf)
    elif case == "shape_mismatch":
        t5, r5 = condition((5,))
        reference, candidate = lambda: torch.where(t5, tf, tf), lambda: rustorch.where(r5, rf, rf)
    elif case == "string":
        reference, candidate = lambda: torch.where(tc, "a", tf), lambda: rustorch.where(rc, "a", rf)
    elif case == "other_overflow":
        reference, candidate = lambda: torch.where(tc, tf, 1e300), lambda: rustorch.where(rc, rf, 1e300)
    elif case == "input_overflow":
        reference, candidate = lambda: torch.where(tc, -1e300, ti), lambda: rustorch.where(rc, -1e300, ri)
    elif case == "numbers_overflow":
        reference, candidate = lambda: torch.where(tc, 0.0, 1e300), lambda: rustorch.where(rc, 0.0, 1e300)
    else:  # Above the largest float32, though it would round down to it.
        reference, candidate = (lambda: torch.where(tc, tf, 3.4028235e38),
                                lambda: rustorch.where(rc, rf, 3.4028235e38))
    assert expected_error(reference) is not None
    check(request, f"where.error.{case}", {"case": case}, reference, candidate)


CLAMP_BOUNDS = [(-1, 1), (0, None), (None, 0), (0.5, None), (None, 2.5), (2, 1), (NAN, None),
                (None, NAN), (0.0, None), (None, -0.0), (True, None), (True, False), (None, None),
                (1e300, None), (-1.5, 2**40), (2**62, None), (NAN, 1), (3.4028235e38, None)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bounds", CLAMP_BOUNDS, ids=repr)
def test_clamp_numbers(request, dtype, bounds):
    data, tt, rt = tensors(dtype, (6,))
    low, high = bounds
    check(request, f"clamp.scalar.{dtype}", {"data": data, "bounds": bounds},
          lambda: tt.clamp(low, high), lambda: rt.clamp(low, high), watch=(tt, rt))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bounds", [(-1, 1), (0.5, None), (None, 2.5), (2, 1), (NAN, 1), (0, NAN)], ids=repr)
def test_clamp_numbers_long(request, dtype, bounds):
    # 17 elements cover PyTorch's vector loop and its scalar tail.
    data, tt, rt = tensors(dtype, (17,), signed_zero=False)
    low, high = bounds
    check(request, f"clamp.scalar_long.{dtype}", {"data": data, "bounds": bounds},
          lambda: tt.clamp(low, high), lambda: rt.clamp(low, high), watch=(tt, rt))


@pytest.mark.parametrize("shape", [(), (0,), (2, 0)], ids=repr)
@pytest.mark.parametrize("function", ["where", "clamp", "clamp_tensor", "exp", "log", "sqrt"])
def test_empty_and_zero_dim(request, function, shape):
    _, tt, rt = tensors("float32", shape)
    tc, rc = condition(shape)
    if function == "where":
        reference, candidate = lambda: torch.where(tc, tt, 2), lambda: rustorch.where(rc, rt, 2)
    elif function == "clamp":
        reference, candidate = lambda: tt.clamp(-1, 1), lambda: rt.clamp(-1, 1)
    elif function == "clamp_tensor":
        reference, candidate = lambda: tt.clamp(max=-tt), lambda: rt.clamp(max=-rt)
    else:
        reference, candidate = lambda: getattr(tt, function)(), lambda: getattr(rt, function)()
    atol, rtol = tolerance(function, tt)
    check(request, f"{function}.shape", {"shape": shape, "atol": atol, "rtol": rtol},
          reference, candidate, atol=atol, rtol=rtol, watch=(tt, rt))


CLAMP_TENSOR_CASES = [(dtype, bound, which) for dtype in DTYPES for bound in DTYPES
                      for which in ("min", "max", "both")]


@pytest.mark.parametrize("dtype,bound,which", CLAMP_TENSOR_CASES,
                         ids=[f"{c[0]}.{c[1]}.{c[2]}" for c in CLAMP_TENSOR_CASES])
def test_clamp_tensors(request, dtype, bound, which):
    # With tensor bounds, PyTorch 2.9.1 resolves mixed-sign zero ties differently in its
    # vectorized body and scalar tail (even within one tensor), so -0.0 is left out here.
    data, tt, rt = tensors(dtype, (6,), signed_zero=False)
    low, tl, rl = tensors(bound, (6,), 1, signed_zero=False)
    high, th, rh = tensors(bound, (6,), 4, signed_zero=False)
    low_t, low_r = (tl, rl) if which in ("min", "both") else (None, None)
    high_t, high_r = (th, rh) if which in ("max", "both") else (None, None)
    check(request, f"clamp.tensor.{dtype}_{bound}.{which}",
          {"data": data, "low": low, "high": high, "which": which},
          lambda: tt.clamp(low_t, high_t), lambda: rt.clamp(low_r, high_r),
          watch=(tt, rt, tl, rl, th, rh))


@pytest.mark.parametrize("case", ["broadcast_bound", "bigger_bound", "zero_dim_float64", "mixed_kinds"])
def test_clamp_tensor_layouts(request, case):
    _, tt, rt = tensors("float32", (2, 3))
    if case == "broadcast_bound":
        tb, rb = torch.tensor([1.0, -1.0, NAN]), rustorch.Tensor([1.0, -1.0, NAN], [3])
        reference, candidate = lambda: tt.clamp(min=tb), lambda: rt.clamp(min=rb)
    elif case == "bigger_bound":
        _, tv, rv = tensors("float32", (3,))
        tb, rb = torch.zeros(2, 3), rustorch.Tensor.zeros([2, 3])
        reference, candidate = lambda: tv.clamp(max=tb), lambda: rv.clamp(max=rb)
    elif case == "zero_dim_float64":
        tb = torch.tensor(0.5, dtype=torch.float64)
        rb = rustorch.Tensor([0.5], [], dtype="float64")
        reference, candidate = lambda: tt.clamp(min=tb), lambda: rt.clamp(min=rb)
    else:
        tb, rb = torch.zeros(2, 3), rustorch.Tensor.zeros([2, 3])
        reference, candidate = lambda: tt.clamp(min=tb, max=1), lambda: rt.clamp(min=rb, max=1)
    check(request, f"clamp.layout.{case}", {"case": case}, reference, candidate)


SPECIAL = {
    "bool": [True, False],
    "int64": [0, 1, 4, 7, -3, 2**40],
    "float32": [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 88.0, 89.0, -103.0, -104.0, 1e-45, 3.4e38, INF, -INF, NAN],
    "float64": [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 709.0, 710.0, -744.0, -746.0, 5e-324, 1.7e308, INF, -INF, NAN],
}
TOLERANCE = {"float32": (4 * 1.401298464324817e-45, 4 * 2.0**-23),
             "float64": (4 * 5e-324, 4 * 2.0**-52)}


def tolerance(function, reference):
    if function == "sqrt":  # PyTorch's x86 math library is not always correctly rounded.
        return 0.0, 2.0**-52 if reference.dtype == torch.float64 else 2.0**-23
    return TOLERANCE.get(str(reference.dtype).removeprefix("torch."), (0.0, 0.0))


@pytest.mark.parametrize("function", ["exp", "log", "sqrt"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_math_special_values(request, function, dtype):
    data = SPECIAL[dtype]
    tt = torch.tensor(data, dtype=getattr(torch, dtype))
    rt = rustorch.Tensor(data, [len(data)], dtype=dtype)
    atol, rtol = tolerance(function, getattr(tt, function)())
    check(request, f"{function}.special.{dtype}", {"data": data, "atol": atol, "rtol": rtol},
          lambda: getattr(tt, function)(), lambda: getattr(rt, function)(), atol=atol, rtol=rtol,
          watch=(tt, rt))


@pytest.mark.parametrize("function", ["exp", "log", "sqrt"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_math_random(request, function, dtype):
    rng = random.Random(SEED + 31)
    # 1,000 values: the log records every one, and CI bounds its size.
    if function == "exp":
        low, high = (-100.0, 88.0) if dtype == "float32" else (-740.0, 709.0)
        data = [rng.uniform(low, high) for _ in range(1_000)]
    else:
        exponent = (-40, 38) if dtype == "float32" else (-300, 300)
        data = [10 ** rng.uniform(*exponent) for _ in range(1_000)]
    tt = torch.tensor(data, dtype=getattr(torch, dtype))
    rt = rustorch.Tensor(data, [len(data)], dtype=dtype)
    atol, rtol = tolerance(function, tt)
    check(request, f"{function}.random.{dtype}", {"data_seed": SEED + 31, "atol": atol, "rtol": rtol},
          lambda: getattr(tt, function)(), lambda: getattr(rt, function)(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sqrt_is_correctly_rounded(dtype):
    # math.sqrt is correctly rounded in float64, and rounding that to float32 is exact too.
    rng = random.Random(SEED + 32)
    exponent = (-40, 38) if dtype == "float32" else (-300, 300)
    values = torch.tensor([10 ** rng.uniform(*exponent) for _ in range(20_000)],
                          dtype=getattr(torch, dtype)).tolist()
    expected = torch.tensor([math.sqrt(v) for v in values], dtype=getattr(torch, dtype)).tolist()
    assert rustorch.Tensor(values, [len(values)], dtype=dtype).sqrt()._values == expected
