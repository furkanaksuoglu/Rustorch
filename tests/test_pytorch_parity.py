"""Independent CPU float32 oracle for the implemented Rustorch tensor surface."""

import json
import math
import os
import operator
import platform
import random
from pathlib import Path

import pytest
import rustorch
import torch

REFERENCE_VERSION = "2.9.1"
SEED = 20261219
# The supported arithmetic is one IEEE-754 binary32 operation per element.
# Exact equality is expected (NaN positions and signed infinities are checked).
ATOL = RTOL = 0.0


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def snapshot(tensor):
    if isinstance(tensor, torch.Tensor):
        return {
            "values": tensor.flatten().tolist(),
            "shape": list(tensor.shape),
            "strides": list(tensor.stride()),
            "numel": tensor.numel(),
            "ndim": tensor.ndim,
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
        }
    return {
        "values": tensor.data,
        "shape": tensor.shape,
        "strides": tensor.strides,
        "numel": tensor.numel(),
        "ndim": tensor.ndim(),
        "dtype": "float32 (implicit)",
        "device": tensor.device,
    }


def invoke(function):
    try:
        return snapshot(function())
    except Exception as error:
        return {"exception": type(error).__name__, "message": str(error)}


@pytest.fixture
def compare(request):
    assert torch.__version__ == REFERENCE_VERSION

    def check(api, inputs, reference, candidate, *, errors=None, postcheck=None):
        expected = invoke(reference)
        actual = invoke(candidate)
        record = {
            "test_id": request.node.nodeid,
            "api_id": api,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "seed": SEED,
            "inputs": inputs,
            "reference": expected,
            "candidate": actual,
            "atol": ATOL,
            "rtol": RTOL,
            "max_abs_error": None,
            "max_rel_error": None,
            "status": "FAIL",
        }
        try:
            if errors is not None:
                reference_types, candidate_types = errors
                assert expected.get("exception") in reference_types, expected
                assert actual.get("exception") in candidate_types, actual
            else:
                assert "exception" not in expected, expected
                assert "exception" not in actual, actual
                for key in ("shape", "strides", "numel", "ndim"):
                    assert actual[key] == expected[key], key
                assert expected["dtype"] == "torch.float32"
                assert expected["device"] == "cpu"
                assert actual["device"] == expected["device"]
                a = torch.tensor(actual["values"], dtype=torch.float32)
                b = torch.tensor(expected["values"], dtype=torch.float32)
                assert a.shape == b.shape
                finite = torch.isfinite(a) & torch.isfinite(b)
                difference = (a[finite].double() - b[finite].double()).abs()
                nonzero = b[finite] != 0
                record["max_abs_error"] = difference.max().item() if difference.numel() else 0.0
                record["max_rel_error"] = (
                    (difference[nonzero] / b[finite][nonzero].double().abs()).max().item()
                    if nonzero.any()
                    else 0.0
                )
                torch.testing.assert_close(a, b, atol=ATOL, rtol=RTOL, equal_nan=True)
                # assert_close treats positive and negative zero as equal.
                zero = (a == 0) & (b == 0)
                assert torch.equal(torch.signbit(a[zero]), torch.signbit(b[zero]))
            if postcheck is not None:
                postcheck(record)
            record["status"] = "PASS"
        except AssertionError as error:
            record["failure"] = str(error)
            raise
        finally:
            filename = os.environ.get("RUSTORCH_PARITY_LOG")
            line = json.dumps(json_safe(record), allow_nan=False)
            if filename:
                with Path(filename).open("a", encoding="utf-8") as output:
                    output.write(line + "\n")
            print(line)

    return check


SHAPES = [
    (),
    (1,),
    (2, 3),
    (2, 1, 3, 2),
    (0,),
    (2, 0, 3),
    (0, 2),
    (2, 3, 0),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("factory", ["new", "zeros", "ones"])
def test_creation(compare, shape, factory):
    rng = random.Random(SEED)
    values = [rng.uniform(-8, 8) for _ in range(math.prod(shape))]
    if factory == "new":
        reference = lambda: torch.tensor(values, dtype=torch.float32).reshape(shape)
        candidate = lambda: rustorch.Tensor(values, list(shape))
    else:
        reference = lambda: getattr(torch, factory)(shape, dtype=torch.float32)
        candidate = lambda: getattr(rustorch.Tensor, factory)(list(shape))
    compare(factory, {"shape": shape, "data": values if factory == "new" else None},
            reference, candidate)


OPERATIONS = [
    ("add", operator.add),
    ("sub", operator.sub),
    ("mul", operator.mul),
]


@pytest.mark.parametrize("name,op", OPERATIONS)
@pytest.mark.parametrize("syntax", ["method", "operator"])
@pytest.mark.parametrize("shape_a,shape_b", [
    ((), ()),
    ((4,), (4,)),
    ((2, 3), (2, 3)),
    ((2, 0, 3), (2, 0, 3)),
    ((2, 3), (3,)),
    ((2, 1, 3), (1, 4, 1)),
    ((2, 0, 3), (1, 3)),
    ((), (2, 3)),
    ((1, 3), (2, 1)),
])
def test_binary(compare, name, op, syntax, shape_a, shape_b):
    rng = random.Random(SEED)
    a = [rng.uniform(-100, 100) for _ in range(math.prod(shape_a))]
    b = [rng.uniform(-100, 100) for _ in range(math.prod(shape_b))]
    ta = torch.tensor(a, dtype=torch.float32).reshape(shape_a)
    tb = torch.tensor(b, dtype=torch.float32).reshape(shape_b)
    ra = rustorch.Tensor(a, list(shape_a))
    rb = rustorch.Tensor(b, list(shape_b))
    reference = lambda: getattr(ta, name)(tb) if syntax == "method" else op(ta, tb)
    candidate = lambda: getattr(ra, name)(rb) if syntax == "method" else op(ra, rb)
    def unchanged(record):
        record["operands_after"] = {
            "reference": [snapshot(ta), snapshot(tb)],
            "candidate": [snapshot(ra), snapshot(rb)],
        }
        # Both public entry points must leave the operands unchanged.
        assert ra.data == torch.tensor(a, dtype=torch.float32).tolist() == ta.flatten().tolist()
        assert rb.data == torch.tensor(b, dtype=torch.float32).tolist() == tb.flatten().tolist()

    compare(f"{name}.{syntax}", {"a": a, "b": b, "shape_a": shape_a, "shape_b": shape_b},
            reference, candidate, postcheck=unchanged)


@pytest.mark.parametrize("name,op", OPERATIONS)
@pytest.mark.parametrize("syntax", ["method", "operator"])
def test_ieee_values(compare, name, op, syntax):
    a = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0,
         3.4028234663852886e38, 1.401298464324817e-45, -1.401298464324817e-45]
    b = [1.0, float("-inf"), float("inf"), -0.0, 0.0, 2.0, 0.5, 0.5]
    ta, tb = (torch.tensor(v, dtype=torch.float32) for v in (a, b))
    ra, rb = (rustorch.Tensor(v, [len(v)]) for v in (a, b))
    compare(f"{name}.{syntax}.ieee", {"a": a, "b": b},
            lambda: getattr(ta, name)(tb) if syntax == "method" else op(ta, tb),
            lambda: getattr(ra, name)(rb) if syntax == "method" else op(ra, rb))


@pytest.mark.parametrize("name,op", OPERATIONS)
@pytest.mark.parametrize("syntax", ["method", "operator"])
def test_incompatible_shapes(compare, name, op, syntax):
    ta, tb = torch.ones((2, 2)), torch.ones((2, 3))
    ra, rb = rustorch.Tensor.ones([2, 2]), rustorch.Tensor.ones([2, 3])
    compare(f"{name}.{syntax}.invalid", {"shape_a": [2, 2], "shape_b": [2, 3]},
            lambda: getattr(ta, name)(tb) if syntax == "method" else op(ta, tb),
            lambda: getattr(ra, name)(rb) if syntax == "method" else op(ra, rb),
            errors=({"RuntimeError"}, {"ValueError"}))


def test_constructor_length_error(compare):
    compare("new.invalid_length", {"shape": [2, 3], "data": [1.0]},
            lambda: torch.tensor([1.0], dtype=torch.float32).reshape(2, 3),
            lambda: rustorch.Tensor([1.0], [2, 3]),
            errors=({"RuntimeError"}, {"ValueError"}))


@pytest.mark.parametrize("factory", ["new", "zeros", "ones"])
def test_shape_overflow(compare, factory):
    shape = [2**32, 2**32]
    reference = (lambda: torch.tensor([], dtype=torch.float32).reshape(shape)) if factory == "new" else (
        lambda: getattr(torch, factory)(shape, dtype=torch.float32)
    )
    candidate = (lambda: rustorch.Tensor([], shape)) if factory == "new" else (
        lambda: getattr(rustorch.Tensor, factory)(shape)
    )
    compare(f"{factory}.overflow", {"shape": shape}, reference, candidate,
            errors=({"RuntimeError"}, {"ValueError", "OverflowError"}))


@pytest.mark.parametrize("factory", ["new", "zeros", "ones"])
def test_negative_dimension(compare, factory):
    shape = [-2, 3]
    reference = (lambda: torch.tensor([], dtype=torch.float32).reshape(shape)) if factory == "new" else (
        lambda: getattr(torch, factory)(shape, dtype=torch.float32)
    )
    candidate = (lambda: rustorch.Tensor([], shape)) if factory == "new" else (
        lambda: getattr(rustorch.Tensor, factory)(shape)
    )
    compare(f"{factory}.negative_dimension", {"shape": shape}, reference, candidate,
            errors=({"RuntimeError"}, {"ValueError", "OverflowError"}))


def test_repr_and_read_only_metadata(compare):
    values = list(range(12))
    reference = torch.tensor(values, dtype=torch.float32).reshape(3, 4)
    candidate = rustorch.Tensor(values, [3, 4])
    def metadata_checks(record):
        record["representation"] = {"reference": repr(reference), "candidate": repr(candidate)}
        assert "rustorch.Tensor(" in repr(candidate)
        assert "shape=[3, 4]" in repr(candidate)
        copy = candidate.data
        copy[0] = 99
        assert candidate.data[0] == reference.flatten()[0].item()
        with pytest.raises(AttributeError):
            candidate.shape = [12]
        assert candidate.shape == list(reference.shape)
        record["metadata_after"] = snapshot(candidate)

    compare("repr.metadata", {"shape": [3, 4], "data": values},
            lambda: reference, lambda: candidate, postcheck=metadata_checks)
