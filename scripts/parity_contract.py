"""Narrow, independently verifiable reference discrepancies.

These records remain outside passing parity evidence and compatibility coverage.
"""

WINDOWS_RESHAPE_OVERFLOW = "pytorch-2.9.1-windows-reshape-overflow"


def known_difference(row):
    """Recognize only the exact observed official Windows reference discrepancy."""
    size = 2**32
    if (row.get("test_id") != "tests/test_pytorch_parity.py::test_shape_overflow[new]"
            or row.get("api_id") != "new.overflow"
            or row.get("variant_id") is not None
            or row.get("torch_version") != "2.9.1"
            or row.get("torch_build_version") != "2.9.1+cpu"
            or row.get("torch_git_version") != "5811a8d7da873dd699ff6687092c225caffcf1bb"
            or not str(row.get("platform", "")).startswith("Windows-")
            or row.get("purpose") != "native_differential"
            or row.get("backend") != "cpu" or row.get("dtype") != "float32"
            or row.get("seed") != 20261219
            or row.get("inputs") != {"shape": [size, size]}
            or row.get("atol") != 0 or row.get("rtol") != 0
            or row.get("max_abs_error") is not None or row.get("max_rel_error") is not None):
        return None
    expected = {"values": [], "shape": [size, size], "strides": [size, 1],
                "numel": 0, "ndim": 2, "dtype": "torch.float32", "device": "cpu"}
    candidate = row.get("candidate")
    if (row.get("reference") == expected and isinstance(candidate, dict)
            and set(candidate) == {"exception", "message"}
            and candidate["exception"] in ("ValueError", "OverflowError")
            and candidate["message"] == "Tensor shape or strides overflow"):
        return WINDOWS_RESHAPE_OVERFLOW
    return None


def valid_known_difference(row):
    identity = known_difference(row)
    return (identity is not None and row.get("status") == "KNOWN_DIFFERENCE"
            and row.get("known_difference") == identity and "failure" not in row)


def accepted_scenario(row):
    if row.get("status") == "PASS":
        return "known_difference" not in row and known_difference(row) is None
    return valid_known_difference(row)
