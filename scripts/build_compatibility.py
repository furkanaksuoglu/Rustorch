"""Map a complete discovered reference inventory to the actual Rustorch surface.

Coverage is evidence-driven. Symbol and signature denominators are kept
separate from dispatcher schemas and test case counts.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import rustorch
import torch

if __package__:
    from .build_reference_inventory import jsonl_gzip
    from .differential import BACKENDS, REFERENCE_VERSION, reference_backends
else:
    from build_reference_inventory import jsonl_gzip
    from differential import BACKENDS, REFERENCE_VERSION, reference_backends

STATUSES = ("verified", "partial", "unverified", "missing", "blocked")
AXES = (
    "forward", "backward", "dtype", "device", "numerical", "errors", "edge_cases",
    "mutation_aliasing", "signature",
)


def read_rows(path):
    identities = set()
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            identity = row.get("variant_id") or row.get("schema_id") or row["api_id"]
            if identity in identities:
                raise ValueError(f"Duplicate inventory identity: {identity}")
            identities.add(identity)
            yield row


def read_evidence(path, junit, checkpoint):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(row["torch_version"] != REFERENCE_VERSION or row.get("purpose") != "native_differential" for row in rows):
        raise ValueError("Unapproved reference version or non-native test evidence")
    names = [row["test_id"] for row in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate differential case IDs")
    reference = {row["test_id"]: row for row in map(json.loads, checkpoint.read_text().splitlines())}
    for row in rows:
        if row["test_id"] in reference:
            before = reference[row["test_id"]]
            # Preserve Stage 1 fixtures, tolerances, actual oracle outputs and
            # test status through the reusable-runner extraction.
            for field in ("api_id", "seed", "inputs", "atol", "rtol", "reference", "candidate", "status",
                          "max_abs_error", "max_rel_error"):
                if row.get(field) != before.get(field):
                    raise ValueError(f"Checkpoint comparison mismatch: {row['test_id']} {field}")
    if set(reference) - set(names):
        raise ValueError("Missing Stage 1 differential test cases")
    xml = ElementTree.parse(junit).getroot()
    tests = {(case.attrib.get("classname", "").split(".")[-1], case.attrib["name"]): case
             for case in xml.iter("testcase")}
    for row in rows:
        parts = row["test_id"].split("::")
        owner = parts[-2] if len(parts) > 2 else Path(parts[0]).stem
        test = tests.get((owner, parts[-1]))
        if test is None:
            raise ValueError(f"No JUnit test for {row['test_id']}")
        actual = "FAIL" if test.find("failure") is not None or test.find("error") is not None else (
            "BLOCKED" if test.find("skipped") is not None else "PASS")
        if actual != row["status"]:
            raise ValueError(f"JUnit/evidence status mismatch for {row['test_id']}")
    return rows


def member_exists(member):
    if member == "Tensor":
        return inspect.isclass(rustorch.Tensor)
    try:
        inspect.getattr_static(rustorch.Tensor, member)
    except AttributeError:
        return False
    return True


def candidate_surface(source):
    text = source.read_text()
    native = sorted(set(re.findall(r"\bpub\s+fn\s+([A-Za-z_][\w]*)\s*\(", text)))
    python = sorted(name for name in rustorch.Tensor.__dict__
                    if not name.startswith("_") or name in (
                        "__add__", "__sub__", "__mul__", "__repr__", "__new__"))
    return native, python


def mapping_rules():
    """Reviewed semantic aliases; actual candidate functions are checked at runtime.

    Newly discovered Rustorch members remain unmapped until their official
    reference semantics and tests have been registered.
    """
    rules = {}

    def add(api, member, native, selectors, differences, selector="unique", *, interface=True):
        rules[api] = {
            "python_member": member, "native_member": native,
            "case_selectors": selectors, "known_differences": differences,
            "variant_selector": selector, "python_entrypoint_same_name": interface,
        }

    common = ["contiguous CPU float32 tensor scope; dtype/device combinations and backward pending"]
    add("torch.Tensor", "Tensor", "new", ["new"], common + [
        "class-level evidence uses torch.tensor and reshape; constructor signatures differ"], interface=False)
    add("torch.tensor", "Tensor", "new", ["new"], common + [
        "flat input plus explicit shape; nested inputs, inference, and keyword variants pending"], interface=False)
    for factory in ("zeros", "ones"):
        add(f"torch.{factory}", factory, factory, [factory], common + [
            "shape sequence supported; variadic dimensions, names, out, dtype, device and requires_grad options pending"],
            "shape_sequence", interface=False)
    for op in ("add", "sub", "mul"):
        differences = common + ["only tensor operands; scalar, out and in-place variants pending"]
        if op != "mul":
            differences += ["alpha argument pending"]
        add(f"torch.Tensor.{op}", op, op, [op + ".method"], differences)
        add(f"torch.Tensor.__{op}__", f"__{op}__", f"__{op}__", [op + ".operator"], differences)
        add(f"torch.{op}", op, op, [], differences + [
            "Rustorch method exists; top-level reference/API entry point not exercised"],
            "tensor_default", interface=False)
    metadata = {
        "shape": ("shape", None, "Python list versus torch.Size"),
        "stride": ("strides", None, "Python list property; dim argument absent"),
        "numel": ("numel", "numel", "other layouts/dtypes/devices pending"),
        "ndim": ("ndim", "ndim", "Rustorch exposes a method; PyTorch exposes a property"),
        "device": ("device", "device", "string metadata versus torch.device; CPU only"),
        "tolist": ("data", "cpu_data", "flat copied CPU list; nested and device transfer behavior pending"),
    }
    for name, (member, native, difference) in metadata.items():
        add(f"torch.Tensor.{name}", member, native, ["@metadata"], common + [difference],
            "stride_all" if name == "stride" else "unique", interface=name in ("shape","numel"))
    add("torch.Tensor.__repr__", "__repr__", "__repr__", ["repr.metadata"],
        ["custom Rustorch diagnostic; exact PyTorch formatting differs"])
    add("torch.Tensor.dim", "ndim", "ndim", [], common + ["dim() reference entry point not exercised"], interface=False)
    add("torch.Tensor.size", "shape", None, [], common + ["size() reference entry point not exercised"],
        "stride_all", interface=False)
    add("torch.numel", "numel", "numel", [], common + ["top-level reference entry point not exercised"], interface=False)
    add("torch.Tensor.data", "data", "cpu_data", [], [
        "Rustorch getter returns a copied list; PyTorch data is a tensor with storage semantics"], interface=False)
    return rules


def matching_cases(selectors, rows):
    cases = []
    for row in rows:
        api = row["api_id"]
        if any((selector == "@metadata" and "shape" in row.get("reference", {}))
               or api == selector or api.startswith(selector + ".")
               for selector in selectors):
            cases.append(row)
    return cases


def coverage_record(api, availability, domain, rule, cases, backends, commit,
                    evidence_path, **extra):
    passing = [case for case in cases if case["status"] == "PASS"]
    forward = [case for case in passing if "shape" in case.get("reference", {})]
    errors = [case for case in passing if "exception" in case.get("reference", {})]
    mutation = [case for case in passing if "operands_after" in case or "metadata_after" in case]
    if rule is None:
        status = "missing"
    elif availability == "BLOCKED_IMPORT" or any(case["status"] == "BLOCKED" for case in cases):
        status = "blocked"
    elif passing:
        # Every current verified scenario is a narrow variant of a larger API.
        # Full VERIFIED requires all mandatory applicable axes and no gaps.
        status = "partial"
    else:
        status = "unverified"
    axes = dict.fromkeys(AXES, "unverified")
    if rule is None:
        axes["forward"] = "missing"
    elif forward:
        for axis in ("forward", "dtype", "device", "numerical", "edge_cases"):
            axes[axis] = "partial"
    if errors:
        axes["errors"] = "partial"
        axes["edge_cases"] = "partial"
    if mutation:
        axes["mutation_aliasing"] = "partial"
    metadata_only = api in {"torch.Tensor.shape", "torch.Tensor.stride", "torch.Tensor.numel",
                            "torch.Tensor.ndim", "torch.Tensor.device", "torch.Tensor.dim",
                            "torch.Tensor.size", "torch.numel", "torch.Tensor.__repr__"}
    if metadata_only:
        axes["numerical"] = "not_applicable"
        axes["backward"] = "not_applicable"
    if status == "blocked":
        axes["forward"] = "blocked"
    devices = {}
    for backend in BACKENDS:
        relevant = [c for c in forward if c.get("backend") == backend]
        available = backends[backend]
        devices[backend] = {
            "implementation": ("partial" if rule and backend == "cpu" else "missing"),
            "reference_availability": "available" if available else "blocked",
            "verification": "partial" if relevant else ("blocked" if not available else "unverified"),
            "tested_dtypes": sorted({c["dtype"] for c in relevant}),
            "passed_cases": len(relevant),
            "backward_verification": "unverified",
        }
    rust = None if rule is None else (
        f"Tensor::{rule['native_member']}" if rule["native_member"] else f"Tensor.{rule['python_member']}")
    return {
        "api_id": api, "torch_version": REFERENCE_VERSION, "feature_domain": domain,
        **extra, "rust_api": rust, "implementation_status": status,
        "candidate_implementation_present": rule is not None,
        "reference_availability": availability,
        "forward_status": axes["forward"], "backward_status": axes["backward"],
        "dtype_status": axes["dtype"], "device_status": axes["device"],
        "numerical_status": axes["numerical"], "error_status": axes["errors"],
        "edge_case_status": axes["edge_cases"], "mutation_aliasing_status": axes["mutation_aliasing"],
        "signature_status": axes["signature"], "axes": axes,
        "dtype_device_coverage": devices,
        "reference_test_ids": [case["test_id"] for case in cases],
        "passing_test_ids": [case["test_id"] for case in passing],
        "latest_verified_commit": commit if passing else None,
        "verified_claim_scope": "only recorded passing scenarios" if passing else None,
        "evidence_paths": [str(evidence_path)] if cases else [],
        "known_differences": list(rule["known_differences"]) if rule else ["No mapped Rustorch implementation"],
        "not_applicable_reason": "Metadata/diagnostic API; no differentiable numerical kernel"
        if metadata_only else None,
        "numerical_max_abs_error": max((c["max_abs_error"] for c in forward if c["max_abs_error"] is not None), default=None),
        "numerical_max_rel_error": max((c["max_rel_error"] for c in forward if c["max_rel_error"] is not None), default=None),
        "case_counts": dict(Counter(c["status"] for c in cases)),
    }


def select_variant(variants, selector):
    if selector == "unique":
        return variants[0]["variant_id"] if len(variants) == 1 else None
    if selector == "shape_sequence":
        selected = [v for v in variants if (v["torch_signature"] or "").startswith("(size: Sequence[")
                    and "names:" not in (v["torch_signature"] or "")]
    elif selector == "stride_all":
        selected = [v for v in variants if "dim: None=None" in (v["torch_signature"] or "")]
    elif selector == "tensor_default":
        selected = [v for v in variants if (v["torch_signature"] or "").startswith("(input: Tensor")]
    else:
        raise ValueError(f"Unknown variant selector {selector}")
    return selected[0]["variant_id"] if len(selected) == 1 else None


class Metrics:
    def __init__(self):
        self.status = Counter()
        self.axis = defaultdict(Counter)
        self.backends = defaultdict(Counter)
        self.tested_dtypes = defaultdict(Counter)

    def add(self, row):
        self.status[row["implementation_status"]] += 1
        for axis, state in row["axes"].items():
            self.axis[axis][state] += 1
        for backend, device in row["dtype_device_coverage"].items():
            self.backends[backend]["implementation:" + device["implementation"]] += 1
            self.backends[backend]["reference:" + device["reference_availability"]] += 1
            self.backends[backend]["verification:" + device["verification"]] += 1
            for dtype in device["tested_dtypes"]:
                self.tested_dtypes[backend][dtype] += 1

    def summary(self):
        total = sum(self.status.values())
        counts = {status: self.status[status] for status in STATUSES}
        implemented = sum(counts[s] for s in ("verified", "partial", "unverified", "blocked"))
        return {
            "denominator": total, "status_counts": counts,
            "implemented_count": implemented, "implemented_fraction": implemented / total if total else 0,
            "verified_count": counts["verified"], "verified_fraction": counts["verified"] / total if total else 0,
            "axis_counts": {axis: dict(counts) for axis, counts in self.axis.items()},
            "backend_counts": {backend: dict(counts) for backend, counts in self.backends.items()},
            "tested_dtype_symbol_or_variant_counts": {backend: dict(counts) for backend, counts in self.tested_dtypes.items()},
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_directory", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("junit", type=Path)
    parser.add_argument("checkpoint_evidence", type=Path)
    parser.add_argument("checkpoint_commit")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workspace-sha256", help="Uncommitted candidate source fingerprint")
    args = parser.parse_args()
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", args.checkpoint_commit):
        parser.error("A verified local checkpoint commit SHA is required")
    if args.workspace_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.workspace_sha256):
        parser.error("A candidate workspace fingerprint must be SHA-256")
    verified_commit = None if args.workspace_sha256 else args.checkpoint_commit
    if torch.__version__ != REFERENCE_VERSION:
        parser.error("Incorrect reference PyTorch")
    args.output.mkdir(parents=True, exist_ok=False)
    cases = read_evidence(args.evidence, args.junit, args.checkpoint_evidence)
    native, python = candidate_surface(Path("src/lib.rs"))
    rules = mapping_rules()
    for api, rule in rules.items():
        if not member_exists(rule["python_member"]) or (rule["native_member"] and rule["native_member"] not in native):
            raise ValueError(f"Stale candidate mapping: {api}")
    backends = reference_backends()
    symbols = args.reference_directory / "symbols.jsonl.gz"
    variants = args.reference_directory / "variants.jsonl.gz"
    schemas = args.reference_directory / "dispatcher.jsonl.gz"
    summary = json.loads((args.reference_directory / "reference-summary.json").read_text())
    mapped_variants = defaultdict(list)
    for variant in read_rows(variants):
        if variant["api_id"] in rules:
            mapped_variants[variant["api_id"]].append(variant)
    selected = {api: select_variant(mapped_variants[api], rule["variant_selector"])
                for api, rule in rules.items()}
    matching = {api: matching_cases(rule["case_selectors"], cases) for api, rule in rules.items()}
    scopes = defaultdict(Metrics)
    namespaces = defaultdict(Metrics)
    mappings = []
    seen = set()

    def count(row, scope, *, public=False, confirmed=False, documented=False):
        scopes[scope].add(row)
        if public:
            scopes["public_or_candidate_" + scope].add(row)
            if scope == "symbols":
                namespaces[row["feature_domain"]].add(row)
        if confirmed:
            scopes["documented_or_explicit_" + scope].add(row)
        if documented:
            scopes["documented_public_" + scope].add(row)

    def symbol_records():
        for symbol in read_rows(symbols):
            api = symbol["api_id"]
            rule = rules.get(api)
            seen.add(api) if rule else None
            public = symbol["inclusion_decision"] == "include_public_reference"
            confirmed = public and symbol["visibility_source"] in ("documented", "explicit_export")
            documented = public and bool(symbol["documentation"])
            row = coverage_record(api, symbol["reference_availability"], symbol["feature_domain"],
                                  rule, matching.get(api, []), backends, verified_commit,
                                  args.evidence, record_type="symbol",
                                  torch_signature=[s["signature"] for s in symbol["signature_evidence"]] if rule else None,
                                  stability=symbol["stability"], inclusion_decision=symbol["inclusion_decision"],
                                  selected_variant=selected.get(api),
                                  verified_workspace_sha256=args.workspace_sha256 if rule else None)
            count(row, "symbols", public=public, confirmed=confirmed, documented=documented)
            if rule:
                mappings.append({**row, "candidate_binding": f"rustorch.Tensor.{rule['python_member']}" if rule["python_member"] != "Tensor" else "rustorch.Tensor",
                                 "python_entrypoint_same_name": rule["python_entrypoint_same_name"],
                                 "mapping_method": "reviewed semantic selector plus live candidate and native surface inspection"})
            yield row

    jsonl_gzip(args.output / "api-coverage.jsonl.gz", symbol_records())
    if set(rules) != seen:
        raise ValueError("Missing reference mapping identifiers: " + str(sorted(set(rules)-seen)))

    # Preserve identity of confirmed/public records without counting an API
    # twice because both installed docs and stubs describe it.
    confirmed_names = set()
    documented_names = set()
    for symbol in read_rows(symbols):
        if symbol["inclusion_decision"] == "include_public_reference":
            if symbol["visibility_source"] in ("documented", "explicit_export"):
                confirmed_names.add(symbol["api_id"])
            if symbol["documentation"]:
                documented_names.add(symbol["api_id"])

    def variant_records():
        for variant in read_rows(variants):
            api = variant["api_id"]
            rule = rules.get(api)
            picked = variant["variant_id"] == selected.get(api)
            # Evidence attaches only to the unique compatible signature.
            # Every other overload remains missing or unverified.
            variant_rule = rule if picked else None
            row = coverage_record(api, variant["reference_availability"], variant["feature_domain"],
                                  variant_rule, matching.get(api, []) if picked else [], backends,
                                  verified_commit, args.evidence, record_type="python_variant",
                                  variant_id=variant["variant_id"], torch_signature=variant["torch_signature"],
                                  inclusion_decision=variant["inclusion_decision"],
                                  explicit_overload=variant["explicit_overload"],
                                  verified_workspace_sha256=args.workspace_sha256 if variant_rule else None)
            if rule and not picked:
                row["known_differences"] = ["No direct differential evidence for this signature variant"]
            count(row, "python_variants", public=variant["inclusion_decision"] == "include_public_reference",
                  confirmed=api in confirmed_names, documented=api in documented_names)
            yield row

    jsonl_gzip(args.output / "variant-coverage.jsonl.gz", variant_records())

    schema_rules = {
        "aten::add.Tensor": "torch.Tensor.add", "aten::sub.Tensor": "torch.Tensor.sub",
        "aten::mul.Tensor": "torch.Tensor.mul", "aten::zeros": "torch.zeros", "aten::ones": "torch.ones",
    }

    def schema_records():
        for schema in read_rows(schemas):
            linked = schema_rules.get(schema["schema_id"])
            rule = rules.get(linked)
            row = coverage_record(schema["schema_id"], "DISCOVERED_SCHEMA", schema["operator_name"].split("::")[0],
                                  rule, [], backends, verified_commit, args.evidence,
                                  record_type="dispatcher_schema", torch_signature=schema["torch_signature"],
                                  inclusion_decision="separate_dispatcher_denominator", mapped_python_api=linked)
            if rule:
                row["known_differences"].append("Native kernel mapped; direct dispatcher overload oracle not executed")
            count(row, "dispatcher_schemas")
            yield row

    jsonl_gzip(args.output / "dispatcher-coverage.jsonl.gz", schema_records())
    map_doc = {
        "torch_version": REFERENCE_VERSION, "checkpoint_commit": args.checkpoint_commit,
        "candidate_verified_commit": verified_commit, "candidate_workspace_sha256": args.workspace_sha256,
        "candidate_python_members": python, "candidate_native_public_methods": native,
        "mappings": sorted(mappings, key=lambda m: m["api_id"]),
    }
    (args.output / "implementation-map.json").write_text(json.dumps(map_doc, indent=2, sort_keys=True)+"\n")
    # Separate per-case evidence links for each mapped API and selected versioned variant.
    scenario_links = [
        {"api_id": mapping["api_id"], "variant_id": mapping["selected_variant"],
         "scenario_id": test_id, "torch_version": REFERENCE_VERSION,
         "scope": "partial CPU float32 scenario", "latest_verified_commit": verified_commit,
         "verified_workspace_sha256": args.workspace_sha256,
         "evidence_path": str(args.evidence), "status": next(c["status"] for c in cases if c["test_id"] == test_id)}
        for mapping in mappings for test_id in mapping["reference_test_ids"]
    ]
    jsonl_gzip(args.output / "scenario-links.jsonl.gz", scenario_links)
    scopes_summary = {name: value.summary() for name, value in scopes.items()}
    assert scopes_summary["symbols"]["denominator"] == summary["symbol_count"]
    assert scopes_summary["public_or_candidate_symbols"]["denominator"] == summary["public_symbol_denominator"]
    assert scopes_summary["python_variants"]["denominator"] == summary["python_signature_variant_count"]
    assert scopes_summary["public_or_candidate_python_variants"]["denominator"] == summary["public_python_variant_denominator"]
    assert scopes_summary["dispatcher_schemas"]["denominator"] == summary["dispatcher_schema_count"]
    metrics = {
        "reference": summary["reference"], "checkpoint_commit": args.checkpoint_commit,
        "candidate_verified_commit": verified_commit, "candidate_workspace_sha256": args.workspace_sha256,
        "denominators": scopes_summary,
        "public_or_candidate_namespaces": {name: data.summary() for name, data in sorted(namespaces.items())},
        "differential_tests": {
            "total": len(cases), "counts": dict(Counter(c["status"] for c in cases)),
            "by_backend": {name: dict(Counter(c["status"] for c in cases if c.get("backend") == name))
                           for name in BACKENDS},
            "untested_cases": "unknown pending complete behavioral and hardware case inventory",
        },
        "hardware_reference_availability": backends,
        "reference_dtypes": sorted(name for name, obj in vars(torch).items() if isinstance(obj, torch.dtype)),
        "dtype_applicability": "per-API dtype applicability requires evidence; dtype names alone do not establish support",
        "scenario_links": len(scenario_links),
        "coverage_claim": "All discovered reference records classified; no full API verification claimed from partial scenarios",
    }
    (args.output / "compatibility-metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True)+"\n")
    print(json.dumps({name: {k:v for k,v in scope.items() if k in (
        "denominator", "status_counts", "implemented_fraction", "verified_fraction")}
        for name, scope in scopes_summary.items()}, indent=2))
    print("Differential cases", len(cases), "scenario links", len(scenario_links))


if __name__ == "__main__":
    main()
