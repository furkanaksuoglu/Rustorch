"""Capture a versioned API inventory from official Sphinx docs and local torch.

The documentation inventory enumerates symbols. Dispatcher schemas enumerate
operator overloads, including internal operators. Runtime exports provide
additional discovery evidence; none of these alone is a parity denominator.
"""

import argparse
import collections
import hashlib
import inspect
import json
import platform
import re
import sys
import types
import zlib
from pathlib import Path
from urllib.parse import urljoin

import torch

VERSION = "2.9.1"
DOCS = "https://docs.pytorch.org/docs/2.9/"
MAPPED = {
    "torch.tensor", "torch.Tensor", "torch.zeros", "torch.ones",
    "torch.add", "torch.sub", "torch.mul", "torch.numel",
    "torch.Tensor.add", "torch.Tensor.sub", "torch.Tensor.mul",
    "torch.Tensor.numel", "torch.Tensor.ndim", "torch.Tensor.dim",
    "torch.Tensor.shape", "torch.Tensor.size", "torch.Tensor.stride", "torch.Tensor.device",
    "torch.Tensor.__add__", "torch.Tensor.__sub__", "torch.Tensor.__mul__",
    "torch.Tensor.__repr__", "torch.Tensor.tolist",
}
DOCUMENTED = re.compile(r"(.+?)\s+(py:\S+)\s+(-?\d+)\s+(\S+)\s+(.*)")


def runtime_object(name):
    if not name.startswith("torch"):
        return None
    parts = name.split(".")
    # Use only already loaded modules and static attributes. Importing every
    # documented backend would require optional dependencies and hardware.
    for length in range(len(parts), 0, -1):
        obj = sys.modules.get(".".join(parts[:length]))
        if obj is None:
            continue
        try:
            for part in parts[length:]:
                obj = inspect.getattr_static(obj, part)
        except AttributeError:
            return None
        return obj
    return None


def signature(obj):
    if not callable(obj):
        return None
    try:
        return str(inspect.signature(obj, eval_str=False))
    except (TypeError, ValueError):
        return None


def classify(name, obj, documented):
    private = any(part.startswith("_") and not part.startswith("__") for part in name.split("."))
    if private:
        return "private", "track_separately"
    doc = inspect.getdoc(obj) if obj is not None else None
    first = (doc or "")[:500].lower()
    if ".. deprecated::" in first or "is deprecated" in first:
        return "deprecated_detected", "track_separately"
    if "experimental" in first or "prototype" in first:
        return "experimental_detected", "track_separately"
    return ("documented_public" if documented else "undocumented_export_candidate",
            "include" if documented else "review")


def symbol_record(name, kind, source, obj, *, uri=None, documented=False, exported=None):
    stability, inclusion = classify(name, obj, documented)
    return {
        "api_id": name,
        "record_type": source,
        "torch_version": VERSION,
        "kind": kind,
        "documentation_url": uri,
        "torch_signature": signature(obj),
        "runtime_resolved": obj is not None,
        "in_module_all": exported,
        "stability": stability,
        "inclusion_decision": inclusion,
        "implementation_status": "PARTIAL" if name in MAPPED else "NOT_STARTED",
        "forward_status": "PARTIAL" if name in MAPPED else "UNVERIFIED",
        "backward_status": "NOT_STARTED",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("objects_inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    if torch.__version__.split("+", 1)[0] != VERSION:
        parser.error(f"expected official torch {VERSION}, got {torch.__version__}")
    raw = args.objects_inventory.read_bytes()
    header = raw.split(b"\n", 4)
    if [part.decode() for part in header[:3]] != [
        "# Sphinx inventory version 2", "# Project: PyTorch", "# Version: 2.9"
    ]:
        parser.error("unexpected official documentation inventory header")

    records = []
    documented_names = set()
    docs_modules = set()
    for line in zlib.decompress(header[4]).decode().splitlines():
        match = DOCUMENTED.fullmatch(line)
        if match is None:
            continue
        name, kind, _, uri, _ = match.groups()
        if uri.endswith("$"):
            uri = uri[:-1] + name
        documented_names.add(name)
        if kind == "py:module":
            docs_modules.add(name)
        records.append(symbol_record(name, kind, "documentation",
                                     runtime_object(name), uri=urljoin(DOCS, uri),
                                     documented=True))

    # Enumerate loaded torch modules (including discovered private modules),
    # explicit __all__, and Tensor member names without evaluating properties.
    loaded = {
        name: module
        for name, module in sys.modules.copy().items()
        if isinstance(module, types.ModuleType)
        and (name == "torch" or name.startswith("torch."))
    }
    loaded["torch.Tensor"] = torch.Tensor
    for name, module in sorted(loaded.items()):
        namespace = vars(module)
        all_names = namespace.get("__all__", ())
        explicit = {entry for entry in all_names if isinstance(entry, str)} if isinstance(all_names, (list, tuple, set)) else set()
        for member in sorted(set(namespace) | explicit):
            identifier = f"{name}.{member}"
            if identifier in documented_names:
                continue
            obj = namespace.get(member)
            records.append(symbol_record(identifier, type(obj).__name__, "runtime_export",
                                         obj, exported=member in explicit))
    for schema in sorted(torch._C._jit_get_all_schemas(), key=str):
        identifier = schema.name + (f".{schema.overload_name}" if schema.overload_name else "")
        records.append({
            "api_id": identifier,
            "record_type": "dispatcher_schema",
            "torch_version": VERSION,
            "torch_signature": str(schema),
            "implementation_status": "NOT_STARTED",
            "forward_status": "UNVERIFIED",
            "backward_status": "NOT_STARTED",
            "stability": "dispatcher_schema_internal",
            "inclusion_decision": "map_to_public_api_or_track_separately",
        })

    counts = collections.Counter(row["record_type"] for row in records)
    summary = {
        "torch_version": VERSION,
        "torch_build_version": torch.__version__,
        "torch_git_version": torch.version.git_version,
        "documentation_release": "2.9",
        "documentation_inventory_url": DOCS + "objects.inv",
        "documentation_inventory_sha256": hashlib.sha256(raw).hexdigest(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "counts_by_source": dict(counts),
        "documented_unique_names": len(documented_names),
        "documented_public_records": sum(row["record_type"] == "documentation" and row["inclusion_decision"] == "include" for row in records),
        "stability_counts": dict(collections.Counter(row["stability"] for row in records)),
        "runtime_modules": len(loaded),
        "documented_modules_unresolved": sorted(docs_modules - set(loaded)),
        "resolved_documentation_records": sum(row["record_type"] == "documentation" and row["runtime_resolved"] for row in records),
        "documented_records_with_inspectable_signatures": sum(row["record_type"] == "documentation" and row["torch_signature"] is not None for row in records),
        "partial_documented_mappings": sorted(documented_names & MAPPED),
        "complete_verified_public_apis": 0,
        "inventory_completeness": "INITIAL: documented symbols, loaded exports and dispatcher schemas; overload/behavior and optional-module review pending",
        "denominator": "No exhaustive unique public API variant denominator established",
    }
    with args.output.open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    with args.summary.open("x", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)
    print(json.dumps({key: value for key, value in summary.items() if key != "documented_modules_unresolved"}, indent=2))


if __name__ == "__main__":
    main()
