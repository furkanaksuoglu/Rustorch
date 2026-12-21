"""Reusable, independent official-PyTorch differential case runner.

Reference and candidate callables execute independently. Capture adapters can
be extended for future native Rust tensor layouts, backends and return types.
"""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import platform

import torch

from scripts.parity_contract import known_difference

REFERENCE_VERSION = "2.9.1"
SEED = 20261219
BACKENDS = ("cpu", "mps", "cuda", "rocm")


class BackendUnavailable(RuntimeError):
    """The requested official reference backend cannot execute locally."""


def reference_backends():
    hip = torch.version.hip
    cuda_available = torch.cuda.is_available()
    return {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": bool(cuda_available and hip is None),
        "rocm": bool(cuda_available and hip is not None),
    }


def reference_device(backend, ordinal=0):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {backend}")
    if ordinal < 0:
        raise ValueError("Device ordinal must be nonnegative")
    if not reference_backends()[backend]:
        raise BackendUnavailable(f"Official PyTorch {REFERENCE_VERSION} backend {backend} is unavailable")
    if backend in ("cuda", "rocm"):
        if ordinal >= torch.cuda.device_count():
            raise BackendUnavailable(f"Reference device {backend}:{ordinal} is unavailable")
        return torch.device("cuda", ordinal)
    if ordinal != 0:
        raise ValueError(f"Device ordinal is unsupported for {backend}")
    return torch.device(backend)


@dataclass(frozen=True)
class Case:
    test_id: str
    api_id: str
    backend: str = "cpu"
    dtype: str = "float32"
    seed: int = SEED
    atol: float = 0.0
    rtol: float = 0.0
    signed_zero: bool = True
    variant_id: str | None = None
    purpose: str = "native_differential"

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {self.backend}")
        if any(not math.isfinite(t) or t < 0 for t in (self.atol, self.rtol)):
            raise ValueError("Tolerances must be finite and nonnegative")


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, complex):
        return {"complex": [json_safe(value.real), json_safe(value.imag)]}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def snapshot(tensor):
    """Capture tensor values in logical order, with original device metadata."""
    if isinstance(tensor, torch.Tensor):
        return {
            "values": tensor.detach().cpu().flatten().tolist(),
            "shape": list(tensor.shape),
            "strides": list(tensor.stride()),
            "numel": tensor.numel(),
            "ndim": tensor.ndim,
            "dtype": str(tensor.dtype),
            "device": str(tensor.device),
        }
    import rustorch
    if not isinstance(tensor, rustorch.Tensor):
        raise TypeError(f"Unsupported tensor capture type: {type(tensor).__name__}")
    return {
        "values": tensor.data,
        "shape": tensor.shape,
        "strides": tensor.strides,
        "numel": tensor.numel(),
        "ndim": tensor.ndim(),
        "dtype": "float32 (implicit)",
        "device": tensor.device,
    }


def capture(value):
    """Capture scalar, nested/structured, or tensor results without approximation."""
    import rustorch
    if isinstance(value, (torch.Tensor, rustorch.Tensor)):
        return snapshot(value)
    if isinstance(value, (tuple, list)):
        return {"kind": type(value).__name__, "items": [capture(item) for item in value]}
    if isinstance(value, dict):
        return {"kind": "dict", "items": [[capture(k), capture(v)] for k, v in value.items()]}
    if value is None or isinstance(value, (str, int, float, bool, complex)):
        return {"kind": type(value).__name__, "value": value}
    raise TypeError(f"Unsupported result capture type: {type(value).__name__}")


def tensor_state(tensor, peers=()):
    """Capture PyTorch mutation/grad/alias state without recording memory addresses."""
    state = {
        "tensor": snapshot(tensor), "requires_grad": tensor.requires_grad,
        "is_leaf": tensor.is_leaf,
        "gradient": snapshot(tensor.grad) if (tensor.is_leaf or tensor.retains_grad)
        and tensor.grad is not None else None,
        "aliases": [bool(torch._C._is_alias_of(tensor, peer)) for peer in peers],
    }
    return state


def invoke(function, adapter):
    try:
        value = function()
    except Exception as error:
        return {"exception": type(error).__name__, "message": str(error)}
    try:
        return adapter(value)
    except Exception as error:
        return {"capture_error": type(error).__name__, "message": str(error)}


def dtype_name(name):
    return name.removeprefix("torch.").removesuffix(" (implicit)")


def backend_for_device(device):
    kind = device.split(":")[0]
    if kind == "cuda":
        return "rocm" if torch.version.hip is not None else "cuda"
    return kind


def _metric(record, key, number):
    current = record[key]
    record[key] = number if current is None else max(current, number)


def compare_numeric(actual, expected, dtype, case, record):
    if dtype == torch.bool or not (dtype.is_floating_point or dtype.is_complex):
        assert all(type(a) is type(b) for a, b in zip(actual, expected, strict=True))
        assert actual == expected
        _metric(record, "max_abs_error", 0)
        _metric(record, "max_rel_error", 0)
        return
    a = torch.tensor(actual, dtype=dtype, device="cpu")
    b = torch.tensor(expected, dtype=dtype, device="cpu")
    assert a.shape == b.shape
    finite = torch.isfinite(a) & torch.isfinite(b)
    wide = torch.complex128 if dtype.is_complex else torch.float64
    difference = (a[finite].to(wide) - b[finite].to(wide)).abs()
    nonzero = b[finite] != 0
    _metric(record, "max_abs_error", difference.max().item() if difference.numel() else 0.0)
    _metric(record, "max_rel_error",
            (difference[nonzero] / b[finite][nonzero].to(wide).abs()).max().item()
            if nonzero.any() else 0.0)
    torch.testing.assert_close(a, b, atol=case.atol, rtol=case.rtol, equal_nan=True)
    if case.signed_zero:
        if dtype.is_complex:
            a, b = torch.view_as_real(a), torch.view_as_real(b)
        zero = (a == 0) & (b == 0)
        assert torch.equal(torch.signbit(a[zero]), torch.signbit(b[zero]))


def compare_outputs(actual, expected, case, record):
    assert "exception" not in expected and "capture_error" not in expected, expected
    assert "exception" not in actual and "capture_error" not in actual, actual
    if "shape" in expected and "values" in expected:
        for key in ("shape", "strides", "numel", "ndim"):
            assert actual[key] == expected[key], key
        assert dtype_name(expected["dtype"]) == case.dtype
        assert dtype_name(actual["dtype"]) == dtype_name(expected["dtype"])
        assert backend_for_device(expected["device"]) == case.backend
        assert actual["device"] == expected["device"]
        dtype = getattr(torch, dtype_name(expected["dtype"]))
        assert len(actual["values"]) == len(expected["values"]) == expected["numel"]
        compare_numeric(actual["values"], expected["values"], dtype, case, record)
        return
    assert actual["kind"] == expected["kind"]
    if "items" in expected:
        assert len(actual["items"]) == len(expected["items"])
        if expected["kind"] == "dict":
            for (ak, av), (bk, bv) in zip(actual["items"], expected["items"], strict=True):
                compare_outputs(ak, bk, case, record)
                compare_outputs(av, bv, case, record)
        else:
            for a, b in zip(actual["items"], expected["items"], strict=True):
                compare_outputs(a, b, case, record)
    elif expected["kind"] in ("float", "complex"):
        dtype = torch.float64 if expected["kind"] == "float" else torch.complex128
        compare_numeric([actual["value"]], [expected["value"]], dtype, case, record)
    else:
        assert type(actual["value"]) is type(expected["value"])
        assert actual["value"] == expected["value"]


def write_record(record, path=None):
    filename = path if path is not None else os.environ.get("RUSTORCH_PARITY_LOG")
    line = json.dumps(json_safe(record), allow_nan=False)
    if filename:
        with Path(filename).open("a", encoding="utf-8") as output:
            output.write(line + "\n")
            output.flush()
    if record["purpose"] == "native_differential":
        print(line)


def run_case(case, inputs, reference, candidate, *, errors=None, postcheck=None,
             reference_capture=capture, candidate_capture=capture, log_path=None,
             reference_observer=None, candidate_observer=None):
    """Run an explicitly registered oracle case, persist success/failure evidence."""
    record = {
        "test_id": case.test_id, "api_id": case.api_id, "variant_id": case.variant_id,
        "torch_version": torch.__version__.split("+", 1)[0],
        "torch_build_version": torch.__version__, "torch_git_version": torch.version.git_version,
        "platform": platform.platform(), "backend": case.backend, "dtype": case.dtype,
        "seed": case.seed, "purpose": case.purpose, "inputs": inputs,
        "atol": case.atol, "rtol": case.rtol, "max_abs_error": None,
        "max_rel_error": None, "status": "FAIL",
    }
    try:
        assert torch.__version__.split("+", 1)[0] == REFERENCE_VERSION
        reference_device(case.backend)
        if reference_observer is not None:
            record["reference_state_before"] = reference_observer()
        if candidate_observer is not None:
            record["candidate_state_before"] = candidate_observer()
        expected = invoke(reference, reference_capture)
        actual = invoke(candidate, candidate_capture)
        record["reference"] = expected
        record["candidate"] = actual
        difference = None
        if errors is not None:
            reference_types, candidate_types = errors
            assert actual.get("exception") in candidate_types, actual
            if expected.get("exception") not in reference_types:
                difference = known_difference(record)
                assert difference is not None, expected
        else:
            compare_outputs(actual, expected, case, record)
        if reference_observer is not None:
            record["reference_state_after"] = reference_observer()
        if candidate_observer is not None:
            record["candidate_state_after"] = candidate_observer()
        if postcheck is not None:
            postcheck(record)
        if difference is not None:
            record["known_difference"] = difference
            record["status"] = "KNOWN_DIFFERENCE"
        else:
            record["status"] = "PASS"
        return record
    except BackendUnavailable as error:
        record["status"] = "BLOCKED"
        record["failure"] = str(error)
        raise
    except BaseException as error:
        record["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_record(record, log_path)
