"""Regression tests for the exact Windows reference overflow safety discrepancy."""

import gzip
import json
import platform

import pytest
import rustorch
import torch

from scripts.autonomous.github import GithubClient
from scripts.autonomous.repository import RepositoryBlocked
from scripts.autonomous.verify import read_parity, VerificationFailed
from scripts.ci.evidence import collect
from scripts.differential import Case, run_case
from scripts.parity_contract import WINDOWS_RESHAPE_OVERFLOW, valid_known_difference


@pytest.fixture
def difference(tmp_path, monkeypatch):
    # Replay the exact reference snapshot from the failed hosted Windows job.
    # The real Rustorch constructor still executes independently.
    shape = [2**32, 2**32]
    reference = {"values": [], "shape": shape, "strides": [2**32, 1],
                 "numel": 0, "ndim": 2, "dtype": "torch.float32", "device": "cpu"}
    monkeypatch.setattr(platform, "platform", lambda: "Windows-2025Server-10.0.26100-SP0")
    monkeypatch.setattr(torch, "__version__", "2.9.1+cpu")
    case = Case("tests/test_pytorch_parity.py::test_shape_overflow[new]", "new.overflow")
    return run_case(case, {"shape": shape}, lambda: reference,
                    lambda: rustorch.Tensor([], shape),
                    errors=({"RuntimeError"}, {"ValueError", "OverflowError"}),
                    reference_capture=lambda value: value, log_path=tmp_path/"simulated.jsonl")


def test_registered_safety_difference_is_independently_verified(difference, tmp_path):
    assert difference["status"] == "KNOWN_DIFFERENCE"
    assert difference["known_difference"] == WINDOWS_RESHAPE_OVERFLOW
    assert valid_known_difference(difference)
    parity = tmp_path/"simulated.jsonl"
    assert read_parity(parity)[difference["test_id"]] == difference
    junit = tmp_path/"pytest.xml"
    junit.write_text('<testsuite><testcase name="overflow"/></testsuite>', encoding="utf-8")
    output = tmp_path/"evidence"
    summary = collect(junit, parity, output, minimum=1)
    assert summary["status"] == "PASS"
    assert summary["exact_differential_count"] == 0
    assert summary["known_difference_count"] == 1
    files = {file.name: file.read_bytes() for file in output.iterdir()}
    assert set(files) == {"summary.json", "pytest.xml.gz", "parity.jsonl.gz"}
    GithubClient._verify_test_artifact(files, summary, "verification-windows-latest")
    with pytest.raises(RepositoryBlocked):
        GithubClient._verify_test_artifact(files, summary, "verification-ubuntu-latest")
    with pytest.raises(RepositoryBlocked):
        GithubClient._verify_test_artifact(files, {**summary, "known_difference_count": 0},
                                          "verification-windows-latest")


@pytest.mark.parametrize("change", [
    {"test_id": "other"}, {"api_id": "zeros.overflow"}, {"platform": "Linux-x86_64"},
    {"torch_build_version": "2.9.2+cpu"}, {"torch_git_version": "unexpected"},
    {"dtype": "float64"}, {"backend": "cuda"}, {"atol": 1},
    {"candidate": {"values": []}}, {"candidate": {"exception": "TypeError", "message": "unexpected"}},
    {"reference": {"exception": "RuntimeError", "message": "overflow"}},
    {"known_difference": "unregistered"}, {"failure": "unexpected"}, {"status": "PASS"},
])
def test_unregistered_or_tampered_difference_is_rejected(difference, change, tmp_path):
    row = {**difference, **change}
    assert not valid_known_difference(row)
    parity = tmp_path/"tampered.jsonl"
    parity.write_text(json.dumps(row)+"\n", encoding="utf-8")
    with pytest.raises(VerificationFailed):
        read_parity(parity)
    junit = tmp_path/"pytest.xml"
    junit.write_text('<testsuite><testcase name="overflow"/></testsuite>', encoding="utf-8")
    summary = collect(junit, parity, tmp_path/"bad-evidence", minimum=1)
    assert summary["status"] == "FAIL"
    files = {"pytest.xml": junit.read_bytes(), "parity.jsonl.gz": gzip.compress(parity.read_bytes())}
    with pytest.raises(RepositoryBlocked):
        GithubClient._verify_test_artifact(files, {"test_count": 1, "differential_count": 1,
            "exact_differential_count": 0, "known_difference_count": 1}, "verification-windows-latest")
