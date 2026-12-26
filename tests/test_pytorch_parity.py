"""Independent CPU float32 oracle for the implemented Rustorch tensor surface."""

import math
import operator
import random

import pytest
import rustorch
import torch

from scripts.differential import SEED, snapshot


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
        assert ra._values == torch.tensor(a, dtype=torch.float32).tolist() == ta.flatten().tolist()
        assert rb._values == torch.tensor(b, dtype=torch.float32).tolist() == tb.flatten().tolist()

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
        copy = candidate._values
        copy[0] = 99
        assert candidate._values[0] == reference.flatten()[0].item()
        with pytest.raises(AttributeError):
            candidate.shape = [12]
        assert candidate.shape == list(reference.shape)
        record["metadata_after"] = snapshot(candidate)

    compare("repr.metadata", {"shape": [3, 4], "data": values},
            lambda: reference, lambda: candidate, postcheck=metadata_checks)
