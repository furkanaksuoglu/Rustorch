"""Regression checks for documented sources, overload identity and coverage gates."""

import gzip
import json
import zlib

from scripts.build_compatibility import Metrics, coverage_record, select_variant
from scripts.build_reference_inventory import Inventory, jsonl_gzip, variants_for


def test_inventory_preserves_documented_static_overloads_and_private(tmp_path):
    package = tmp_path / "torch"
    package.mkdir()
    (package / "__init__.pyi").write_text(
        "from typing import overload\n__all__ = ['public_fn']\n"
        "@overload\ndef public_fn(x: int) -> int: ...\n"
        "@overload\ndef public_fn(x: float) -> float: ...\n"
        "def _internal(x: int) -> int: ...\n"
    )
    inventory_file = tmp_path / "objects.inv"
    inventory_file.write_bytes(
        b"# Sphinx inventory version 2\n# Project: PyTorch\n# Version: 2.9\n"
        b"# The remainder of this file is compressed using zlib.\n"
        + zlib.compress(b"torch.public_fn py:function 1 generated/torch.public_fn.html#$ -\n"
                        b"torch.missing py:function 1 generated/torch.missing.html#$ -\n")
    )
    inventory = Inventory(package)
    inventory.load_docs(inventory_file)
    inventory.scan_static()
    rows = {row["api_id"]: row for row in inventory.final_rows()}
    public = rows["torch.public_fn"]
    assert public["inclusion_decision"] == "include_public_reference"
    assert public["documentation"] and public["explicit_export"]
    assert len(list(variants_for(public))) == 2
    assert all(v["explicit_overload"] for v in variants_for(public))
    assert rows["torch._internal"]["stability"] == "private"
    missing = list(variants_for(rows["torch.missing"]))
    assert len(missing) == 1 and missing[0]["torch_signature"] is None
    path = tmp_path / "symbols.jsonl.gz"
    jsonl_gzip(path, rows.values())
    with gzip.open(path, "rt") as handle:
        assert {json.loads(line)["api_id"] for line in handle} == set(rows)


def test_variant_selection_does_not_credit_unsupported_overloads():
    variants = [
        {"variant_id": "varargs", "torch_signature": "(*size: int) -> Tensor"},
        {"variant_id": "sequence", "torch_signature": "(size: Sequence[int], *, dtype=None) -> Tensor"},
        {"variant_id": "named", "torch_signature": "(size: Sequence[int], *, names: list) -> Tensor"},
    ]
    assert select_variant(variants, "shape_sequence") == "sequence"
    assert select_variant(variants, "unique") is None


def test_coverage_independent_missing_axes_and_backend_denominator(tmp_path):
    rule = {"native_member": "ones", "python_member": "ones", "known_differences": ["CPU float32 only"]}
    available = {"cpu": True, "mps": False, "cuda": False, "rocm": False}
    sample = {
        "test_id": "test:ones", "api_id": "ones", "status": "PASS",
        "reference": {"shape": [1]}, "backend": "cpu", "dtype": "float32",
        "max_abs_error": 0.0, "max_rel_error": 0.0,
    }
    args = (available, "0" * 64, tmp_path / "evidence.jsonl")
    mapped = coverage_record("torch.ones", "RESOLVED", "torch", rule, [sample], *args)
    missing = coverage_record("torch.missing", "STATIC_OR_DOCUMENTATION_ONLY", "torch", None, [], *args)
    blocked = coverage_record("torch.blocked", "BLOCKED_IMPORT", "torch", rule, [], *args)
    assert mapped["implementation_status"] == "partial"
    assert mapped["forward_status"] == "partial" and mapped["numerical_status"] == "partial"
    assert mapped["backward_status"] == "unverified" and mapped["error_status"] == "unverified"
    assert mapped["dtype_device_coverage"]["mps"]["implementation"] == "missing"
    assert mapped["dtype_device_coverage"]["mps"]["verification"] == "blocked"
    assert missing["implementation_status"] == "missing" and blocked["implementation_status"] == "blocked"
    metrics = Metrics()
    for row in (mapped, missing, blocked):
        metrics.add(row)
    result = metrics.summary()
    assert result["denominator"] == 3
    assert result["implemented_count"] == 2
    assert result["verified_count"] == 0
    assert result["backend_counts"]["mps"]["verification:blocked"] == 3
