"""Official PyTorch 2.9.1 comparisons for bool/int64/float32/float64 CPU storage.

Covers construction, zeros/ones and `Tensor.to(dtype)` between every pair of
dtypes. Float-to-int64 conversion of NaN, infinities and out-of-range values is
undefined behavior in PyTorch (it differs between x86 and ARM), so those inputs
are excluded from the int64 target and pinned by native Rust tests instead.
"""

import pytest
import rustorch
import torch

from scripts.differential import Case, run_case, snapshot

INF, NAN = float("inf"), float("nan")
DTYPES = ["bool", "int64", "float32", "float64"]

VALUES = {
    "bool": [True, False, True, False],
    "int64": [0, 1, -1, 7, -9, 2**24 + 1, -(2**24 + 1), 2**53 + 1, 2**62 + 12345,
              -(2**63), 2**63 - 1],
    "float32": [0.0, -0.0, 0.5, -0.5, 1.5, -2.75, 2.5, 1e10, -1e-30, 1.401298464324817e-45,
                3.4028234663852886e38, INF, -INF, NAN],
    "float64": [0.0, -0.0, 0.1, -2.7, 0.5, -0.5, 1e300, -1e300, 5e-324, 1e-50, -1e-50,
                3.4028235677973366e38, 3.4028235e38, 1.0000000596046448, 2.0**53 + 2,
                -1e18, INF, -INF, NAN],
}


def build(values, dtype):
    shape = [len(values)]
    return (torch.tensor(values, dtype=getattr(torch, dtype)),
            rustorch.Tensor(values, shape, dtype=dtype))


@pytest.mark.parametrize("dtype", DTYPES)
def test_construction(request, dtype):
    values = VALUES[dtype]
    run_case(Case(test_id=request.node.nodeid, api_id=f"new.dtype.{dtype}", dtype=dtype),
             {"data": values, "dtype": dtype},
             lambda: torch.tensor(values, dtype=getattr(torch, dtype)),
             lambda: rustorch.Tensor(values, [len(values)], dtype=dtype))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("factory", ["zeros", "ones"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 3), (2, 0, 3)], ids=str)
def test_factories(request, factory, dtype, shape):
    run_case(Case(test_id=request.node.nodeid, api_id=f"{factory}.dtype.{dtype}", dtype=dtype),
             {"shape": shape, "dtype": dtype},
             lambda: getattr(torch, factory)(shape, dtype=getattr(torch, dtype)),
             lambda: getattr(rustorch.Tensor, factory)(list(shape), dtype=dtype))


def defined_for(target, values):
    if target != "int64":
        return values
    # PyTorch leaves NaN, infinite and out-of-range float-to-integer conversion undefined.
    return [v for v in values if not isinstance(v, float) or -(2.0**63) < v < 2.0**63]


@pytest.mark.parametrize("source", DTYPES)
@pytest.mark.parametrize("target", DTYPES)
def test_to(request, source, target):
    values = defined_for(target, VALUES[source])
    reference, candidate = build(values, source)
    before = [snapshot(reference), snapshot(candidate)]

    def unchanged(record):
        after = [snapshot(reference), snapshot(candidate)]
        record["operands_after"] = after
        assert repr(after) == repr(before)

    run_case(Case(test_id=request.node.nodeid, api_id=f"to.{source}_to_{target}", dtype=target),
             {"data": values, "source": source, "target": target},
             lambda: reference.to(getattr(torch, target)), lambda: candidate.to(target),
             postcheck=unchanged)


def test_default_dtype_and_metadata():
    tensor = rustorch.Tensor([1.0, 2.0], [2])
    assert tensor.dtype == "float32" == str(torch.tensor([1.0, 2.0]).dtype).removeprefix("torch.")
    assert "dtype" not in repr(tensor)
    assert "dtype=int64" in repr(tensor.to("int64"))
    assert rustorch.Tensor.zeros([1]).dtype == "float32"


def test_to_same_dtype_returns_a_copy():
    # torch returns self here; Rustorch has no in-place ops yet, so a copy is unobservable.
    tensor = rustorch.Tensor([1.0, -0.0], [2])
    assert tensor.to("float32").data == tensor.data


@pytest.mark.parametrize("dtype", ["float16", "torch.float32", "int32", ""])
def test_unknown_dtype_is_rejected(dtype):
    with pytest.raises(ValueError, match="Unsupported dtype"):
        rustorch.Tensor.zeros([1], dtype=dtype)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        rustorch.Tensor([1.0], [1]).to(dtype)


def test_construction_does_not_convert_element_types():
    # torch.tensor([1.5], dtype=torch.int64) truncates; Rustorch refuses rather than guess.
    with pytest.raises(TypeError):
        rustorch.Tensor([1.5], [1], dtype="int64")
    with pytest.raises(TypeError):
        rustorch.Tensor([1], [1], dtype="bool")


@pytest.mark.parametrize("dtype", ["bool", "int64", "float64"])
def test_other_operations_are_explicitly_float32_only(dtype):
    tensor = rustorch.Tensor.ones([2, 2], dtype=dtype)
    float32 = rustorch.Tensor.ones([2, 2])
    for call in (tensor.neg, tensor.abs, tensor.square, tensor.sum, tensor.mean, tensor.prod,
                 tensor.amax, tensor.amin, lambda: tensor.add(float32),
                 lambda: float32.mul(tensor),
                 lambda: tensor.matmul(float32), lambda: float32 @ tensor):
        with pytest.raises(ValueError, match=f"only float32 tensors, got {dtype}"):
            call()
