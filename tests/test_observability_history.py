"""Compatibility deduplication and benchmark policy regression tests."""

import json
from pathlib import Path

import pytest

from scripts.autonomous.history import compatibility_snapshot, record_compatibility, record_benchmark
from scripts.autonomous.ledger import IntegrityError
from scripts.autonomous.telemetry import Store
from scripts.benchmark_tensor import statistics_for
from scripts.compare_benchmarks import compare


def symbol(name, visibility="documented"):
    return {"api_id": name, "torch_version": "2.9.1", "inclusion_decision": "include_public_reference",
            "visibility_source": visibility}


def coverage(name, status):
    return {"api_id": name, "torch_version": "2.9.1", "implementation_status": status,
            "feature_domain": "torch", "axes": {"forward": status, "backward": "unverified"},
            "dtype_device_coverage": {
                backend: {"implementation": status if backend == "cpu" else "missing",
                          "verification": status if backend == "cpu" else "blocked",
                          "reference_availability": "available" if backend == "cpu" else "blocked",
                          "tested_dtypes": ["float32", "float32"] if backend == "cpu" and status == "partial" else []}
                for backend in ("cpu", "mps", "cuda", "rocm")}}


def write_rows(path, values):
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def test_compatibility_dedup_and_history_by_namespace_dtype_backend(tmp_path):
    ref, result = tmp_path / "symbols.jsonl", tmp_path / "coverage.jsonl"
    first, second = symbol("torch.a"), symbol("torch.b", "discovered_candidate")
    ca, cb = coverage("torch.a", "partial"), coverage("torch.b", "missing")
    write_rows(ref, [first, first, second])
    write_rows(result, [ca, cb, ca])
    snapshot = compatibility_snapshot(ref, result, torch_version="2.9.1", expected_symbols=2)
    overall = snapshot["scopes"]["symbols"]
    assert overall["denominator"] == 2 and overall["mapped_count"] == 1
    assert overall["tested_dtype_counts"]["cpu"]["float32"] == 1
    assert overall["backend_counts"]["mps"]["verification:blocked"] == 2
    assert snapshot["scopes"]["documented_or_exported_symbols"]["denominator"] == 1
    assert snapshot["documented_or_exported_namespaces"]["torch"]["denominator"] == 1
    assert snapshot["duplicates_ignored"]["api_id"] == 2
    store = Store(tmp_path / "logs")
    for _ in range(2):
        record_compatibility(store, "test", snapshot, evidence_date="2026-12-21", revision="test")
    assert len(store.ledger("compatibility").read()) == 1
    write_rows(ref, [first, {**first, "visibility_source": "conflict"}, second])
    with pytest.raises(IntegrityError):
        compatibility_snapshot(ref, result, torch_version="2.9.1")


def benchmark(values):
    groups = [[value] * 3 for value in values]
    measured = statistics_for([value for group in groups for value in group], groups)
    return {
        "schema_version": 2, "benchmark_kind": "test", "python": "3.12",
        "platform": "test", "machine": "test", "logical_cpus": 4,
        "machine_fingerprint": "test", "rustc": "test", "cargo": "test",
        "torch_version": "2.9.1", "torch_git_version": "test", "torch_build_sha256": "test",
        "torch_threads": 1, "torch_interop_threads": 1, "rustorch_threads": 1,
        "seed": 1, "warmups": 2, "repeats": 3, "rounds": 3, "dtype": "float32",
        "device": "cpu", "timer": "perf_counter_ns", "timer_resolution_ns": 1,
        "cases": [{"operation": "zeros", "shape": [256,256], "rustorch": measured,
                   "torch": measured}],
    }


def test_benchmark_regression_and_mismatched_environment(tmp_path):
    base, changed = benchmark([1000, 1000, 1000]), benchmark([1300, 1300, 1300])
    review = compare(base, changed)
    assert review["review_alerts"] == review["confirmed_regressions"] == 1
    assert review["cases"][0]["median_change_percent"] == 30
    with pytest.raises(ValueError, match="metadata"):
        compare(base, {**changed, "torch_threads": 2})
    with pytest.raises(ValueError, match="Duplicate"):
        compare(base, {**changed, "cases": changed["cases"] * 2})
    unstable = compare(benchmark([800,1000,1400]), changed)
    assert unstable["review_alerts"] == 1 and unstable["confirmed_regressions"] == 0
    paths = [tmp_path / name for name in ("a.json", "b.json", "comparison.json")]
    for path, value in zip(paths, (base, changed, review), strict=True):
        path.write_text(json.dumps(value))
    store = Store(tmp_path / "logs")
    for _ in range(2):
        record_benchmark(store, "test", base, changed, review, evidence_date="2026-12-21",
                         baseline_path=paths[0], candidate_path=paths[1], comparison_path=paths[2])
    assert len(store.ledger("benchmarks").read()) == len(store.ledger("regressions").read()) == 1
