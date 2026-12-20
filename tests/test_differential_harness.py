"""Infrastructure-only checks; these do not count as native API parity."""

import json

import pytest
import rustorch
import torch

from scripts.differential import (
    BackendUnavailable, Case, capture, reference_backends, run_case, tensor_state,
)


def spec(name, **kwargs):
    return Case(test_id=f"harness:{name}", api_id=f"harness.{name}",
                purpose="infrastructure_test", **kwargs)


def test_harness_native_tensor_evidence(tmp_path):
    evidence = tmp_path / "evidence.jsonl"
    result = run_case(spec("native"), {"shape": [2]},
                      lambda: torch.ones(2), lambda: rustorch.Tensor.ones([2]),
                      log_path=evidence)
    row = json.loads(evidence.read_text())
    assert row["status"] == result["status"] == "PASS"
    assert row["reference"]["device"] == row["candidate"]["device"] == "cpu"
    assert row["max_abs_error"] == row["max_rel_error"] == 0


def test_harness_detects_failed_values_and_records(tmp_path):
    evidence = tmp_path / "failure.jsonl"
    with pytest.raises(AssertionError):
        run_case(spec("failure"), {}, lambda: torch.ones(1),
                 lambda: rustorch.Tensor.zeros([1]), log_path=evidence)
    assert json.loads(evidence.read_text())["status"] == "FAIL"


def test_harness_exact_return_and_nested_structures(tmp_path):
    evidence = tmp_path / "scalar.jsonl"
    value = lambda: ({"integer": 2**62, "bool": True}, [1.25, complex(2, -0.0)])
    run_case(spec("nested"), {}, value, value, log_path=evidence)
    with pytest.raises(AssertionError):
        run_case(spec("integer_error"), {}, lambda: 2**62, lambda: 2**62 + 1,
                 log_path=evidence)
    with pytest.raises(AssertionError):
        run_case(spec("bool_error"), {}, lambda: True, lambda: 1, log_path=evidence)
    assert [json.loads(line)["status"] for line in evidence.read_text().splitlines()] == [
        "PASS", "FAIL", "FAIL"
    ]


def test_harness_dtype_mismatch_fails(tmp_path):
    with pytest.raises(AssertionError):
        run_case(spec("dtype", dtype="float64"), {}, lambda: torch.ones(1, dtype=torch.float64),
                 lambda: rustorch.Tensor.ones([1]), log_path=tmp_path / "dtype.jsonl")


def test_harness_equivalent_error_and_capture_error(tmp_path):
    evidence = tmp_path / "errors.jsonl"
    run_case(spec("error"), {}, lambda: torch.zeros(-1),
             lambda: rustorch.Tensor.zeros([-1]),
             errors=({"RuntimeError"}, {"OverflowError"}), log_path=evidence)
    with pytest.raises(AssertionError):
        run_case(spec("capture_error"), {}, lambda: torch.zeros(-1), lambda: object(),
                 errors=({"RuntimeError"}, {"TypeError"}), log_path=evidence)
    rows = [json.loads(line) for line in evidence.read_text().splitlines()]
    assert rows[0]["status"] == "PASS"
    assert rows[1]["status"] == "FAIL" and "capture_error" in rows[1]["candidate"]


def test_harness_records_gradient_and_alias_state(tmp_path):
    x = torch.tensor([2.0], requires_grad=True)
    view = x.view(1)
    before = tensor_state(x, [view, torch.ones(1)])
    (x * x).sum().backward()
    after = tensor_state(x, [view])
    assert before["gradient"] is None
    assert before["aliases"] == [True, False]
    assert after["gradient"]["values"] == [4.0]
    assert after["aliases"] == [True]


def test_harness_unavailable_backend_is_blocked(tmp_path):
    unavailable = [name for name, present in reference_backends().items() if not present]
    # This environment always lacks at least one distinct GPU runtime.
    assert unavailable
    evidence = tmp_path / "blocked.jsonl"
    with pytest.raises(BackendUnavailable):
        run_case(spec("blocked", backend=unavailable[0]), {},
                 lambda: pytest.fail("reference ran on unavailable backend"),
                 lambda: pytest.fail("candidate ran on unavailable backend"),
                 log_path=evidence)
    assert json.loads(evidence.read_text())["status"] == "BLOCKED"
