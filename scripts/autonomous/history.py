"""Deduplicated reference coverage snapshots and bounded engineering history."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

from .ledger import IntegrityError, JournalConflict, canonical, sha256_file
from ..compare_benchmarks import compare as compare_measurements

BACKENDS = ("cpu", "mps", "cuda", "rocm")
STATUSES = ("verified", "partial", "unverified", "missing", "blocked")


def rows(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def unique_records(records, identity, duplicate_counter):
    """Discard byte-equivalent duplicate identities and reject conflicting rows."""
    seen = {}
    for row in records:
        key = row[identity]
        if not isinstance(key, str) or not key:
            raise IntegrityError(f"Invalid inventory identity: {identity}")
        digest = hashlib.sha256(canonical(row)).digest()
        previous = seen.get(key)
        if previous is not None:
            if previous != digest:
                raise IntegrityError(f"Conflicting duplicate reference record: {key}")
            duplicate_counter[identity] += 1
            continue
        seen[key] = digest
        yield row


class CoverageCounts:
    def __init__(self):
        self.states = Counter()
        self.axes = defaultdict(Counter)
        self.devices = defaultdict(Counter)
        self.dtypes = defaultdict(Counter)

    def add(self, coverage):
        status = coverage["implementation_status"]
        if status not in STATUSES:
            raise IntegrityError(f"Invalid compatibility status: {status}")
        self.states[status] += 1
        for axis, value in coverage["axes"].items():
            self.axes[axis][value] += 1
        devices = coverage["dtype_device_coverage"]
        if set(devices) != set(BACKENDS):
            raise IntegrityError("Compatibility record lacks a required backend")
        for backend, device in devices.items():
            self.devices[backend]["implementation:" + device["implementation"]] += 1
            self.devices[backend]["verification:" + device["verification"]] += 1
            self.devices[backend]["reference:" + device["reference_availability"]] += 1
            for dtype in set(device["tested_dtypes"]):
                self.dtypes[backend][dtype] += 1

    def summary(self):
        denominator = self.states.total()
        counts = {state: self.states[state] for state in STATUSES}
        mapped = denominator - counts["missing"]
        return {
            "denominator": denominator, "status_counts": counts,
            "mapped_count": mapped, "verified_count": counts["verified"],
            "mapped_fraction": mapped / denominator if denominator else 0,
            "verified_fraction": counts["verified"] / denominator if denominator else 0,
            "axis_counts": {axis: dict(counts) for axis, counts in sorted(self.axes.items())},
            "backend_counts": {backend: dict(counts) for backend, counts in sorted(self.devices.items())},
            "tested_dtype_counts": {backend: dict(counts) for backend, counts in sorted(self.dtypes.items())},
        }


def compatibility_snapshot(symbol_path, coverage_path, *, torch_version, expected_symbols=None,
                           variant_path=None, variant_coverage_path=None,
                           dispatcher_path=None, dispatcher_coverage_path=None):
    """Reconcile by versioned identity; keep symbol, variant and schema units separate."""
    duplicates = Counter()
    confirmed_names, candidate_names = set(), set()
    scopes = defaultdict(CoverageCounts)
    namespaces = defaultdict(CoverageCounts)
    candidate_namespaces = defaultdict(CoverageCounts)
    counts = Counter()

    def reconcile(source_path, result_path, source_key, result_key, unit):
        source = unique_records(rows(source_path), source_key, duplicates)
        result = unique_records(rows(result_path), result_key, duplicates)
        try:
            for symbol, coverage in zip(source, result, strict=True):
                if symbol[source_key] != coverage[result_key]:
                    raise IntegrityError(f"Unmatched {unit} identity")
                if symbol["torch_version"] != torch_version or coverage["torch_version"] != torch_version:
                    raise IntegrityError("Reference version mismatch")
                api = symbol.get("api_id")
                if unit == "symbols":
                    public = symbol["inclusion_decision"] == "include_public_reference"
                    if public:
                        candidate_names.add(api)
                        if symbol["visibility_source"] in ("documented", "explicit_export"):
                            confirmed_names.add(api)
                if unit == "variants" and api not in all_symbol_names:
                    raise IntegrityError(f"Variant has no reference API: {api}")
                scopes[unit].add(coverage)
                if api in candidate_names:
                    scopes["public_or_candidate_" + unit].add(coverage)
                    if unit == "symbols":
                        candidate_namespaces[coverage["feature_domain"]].add(coverage)
                if api in confirmed_names:
                    scopes["documented_or_exported_" + unit].add(coverage)
                    if unit == "symbols":
                        namespaces[coverage["feature_domain"]].add(coverage)
                counts[unit] += 1
                if unit == "symbols":
                    all_symbol_names.add(api)
        except ValueError as error:
            raise IntegrityError(f"Unmatched {unit} record counts") from error

    all_symbol_names = set()
    reconcile(symbol_path, coverage_path, "api_id", "api_id", "symbols")
    if expected_symbols is not None and counts["symbols"] != expected_symbols:
        raise IntegrityError("Unique symbol denominator does not match the declared inventory")
    if variant_path is not None or variant_coverage_path is not None:
        if variant_path is None or variant_coverage_path is None:
            raise ValueError("Both variant artifacts are required")
        reconcile(variant_path, variant_coverage_path, "variant_id", "variant_id", "variants")
    if dispatcher_path is not None or dispatcher_coverage_path is not None:
        if dispatcher_path is None or dispatcher_coverage_path is None:
            raise ValueError("Both dispatcher artifacts are required")
        reconcile(dispatcher_path, dispatcher_coverage_path, "schema_id", "api_id", "dispatcher")
    files = [path for path in (symbol_path, coverage_path, variant_path, variant_coverage_path,
                               dispatcher_path, dispatcher_coverage_path) if path is not None]
    return {
        "torch_version": torch_version,
        "identity_policy": "Unique qualified API per reference version; source duplicates collapse; "
        "conflicting duplicates reject. Explicit public paths and discovery candidates remain separate. "
        "Variants and dispatcher schemas are independent units.",
        "duplicates_ignored": dict(duplicates),
        "counts": dict(counts),
        "scopes": {name: value.summary() for name, value in sorted(scopes.items())},
        "documented_or_exported_namespaces": {name: value.summary() for name, value in sorted(namespaces.items())},
        "public_or_candidate_namespaces": {name: value.summary() for name, value in sorted(candidate_namespaces.items())},
        "artifacts": [{"path": str(path), "sha256": sha256_file(path)} for path in files],
    }


def evidence_reference(store, path):
    path = Path(path).resolve()
    try:
        name = path.relative_to(store.root.parent).as_posix()
    except ValueError:
        name = str(path)
    return {"path": name, "sha256": sha256_file(path)}


def compact_namespaces(namespaces):
    """Keep historical counts, with detailed axis evidence in the source artifacts."""
    return {name: {
        "denominator": counts["denominator"], "status_counts": counts["status_counts"],
        "backward_counts": counts["axis_counts"].get("backward", {}),
        "backend_verification": {backend: {key.removeprefix("verification:"): number
            for key, number in states.items() if key.startswith("verification:")}
            for backend, states in counts["backend_counts"].items()},
        "tested_dtype_counts": counts["tested_dtype_counts"],
    } for name, counts in namespaces.items()}


def record_compatibility(store, cycle_id, snapshot, *, evidence_date, revision, timestamp=None,
                         historical=False, snapshot_path=None):
    digests = [item["sha256"] for item in snapshot["artifacts"]]
    for record in store.ledger("compatibility").read():
        if record["cycle_id"] == cycle_id and record["data"]["reference_version"] == snapshot["torch_version"]:
            existing = [item["sha256"] for item in record["data"]["snapshot"]["artifacts"]]
            if existing != digests or record["data"]["source_revision"] != revision:
                raise JournalConflict("Conflicting compatibility measurement for the same cycle/version")
            return record
    compact = {**snapshot}
    for field in ("documented_or_exported_namespaces", "public_or_candidate_namespaces"):
        compact[field] = compact_namespaces(snapshot[field])
    compact["artifacts"] = [evidence_reference(store, item["path"]) for item in snapshot["artifacts"]]
    if [item["sha256"] for item in compact["artifacts"]] != digests:
        raise IntegrityError("Compatibility artifact changed before history append")
    data = {"reference_version": snapshot["torch_version"], "evidence_date": evidence_date,
            "source_revision": revision, "historical_import": historical, "snapshot": compact,
            "detailed_snapshot": evidence_reference(store, snapshot_path) if snapshot_path else None}
    return store.ledger("compatibility").append(
        f"{cycle_id}:compatibility:{snapshot['torch_version']}", cycle_id, "compatibility_snapshot",
        store.redactor().value(data), timestamp=timestamp)


def record_benchmark(store, cycle_id, baseline, candidate, comparison, *, evidence_date,
                     baseline_path, candidate_path, comparison_path):
    """Record bounded summaries and flag every review alert in regression history."""
    metadata_fields = ("schema_version", "benchmark_kind", "platform", "machine", "machine_fingerprint",
                       "python", "rustc", "cargo", "torch_version", "torch_git_version", "torch_build_sha256",
                       "torch_threads", "torch_interop_threads", "rustorch_threads", "seed", "warmups",
                       "repeats", "rounds", "dtype", "device", "memory", "rustorch_revision")
    paths = [Path(path) for path in (baseline_path, candidate_path, comparison_path)]
    evidence = [evidence_reference(store, path) for path in paths]
    recomputed = compare_measurements(baseline, candidate, comparison["relative_percent"], comparison["absolute_ns"])
    if recomputed["review_alerts"] != comparison["review_alerts"] or len(recomputed["cases"]) != len(comparison["cases"]):
        raise IntegrityError("Benchmark review does not match the recorded measurements")
    for actual, recorded in zip(recomputed["cases"], comparison["cases"], strict=True):
        if any(actual[key] != recorded[key] for key in ("operation", "shape", "prior_median_ns",
                "candidate_median_ns", "median_change_percent", "review_alert")):
            raise IntegrityError("Benchmark case review does not match the measurements")
    data = {
        "evidence_date": evidence_date, "baseline_metadata": {key: baseline.get(key) for key in metadata_fields},
        "candidate_metadata": {key: candidate.get(key) for key in metadata_fields},
        "review_policy": {key: comparison[key] for key in ("relative_percent", "absolute_ns")},
        "review_alerts": comparison["review_alerts"],
        "confirmed_regressions": comparison.get("confirmed_regressions"),
        "cases": comparison["cases"], "evidence": evidence,
    }
    digests = [item["sha256"] for item in evidence]
    existing = next((row for row in store.ledger("benchmarks").read() if row["cycle_id"] == cycle_id
                     and [item["sha256"] for item in row["data"]["evidence"]] == digests), None)
    if existing:
        record = existing
        digest = record["event_id"].rsplit(":", 1)[-1]
        evidence = record["data"]["evidence"]
    else:
        digest = hashlib.sha256(canonical(digests)).hexdigest()
        record = store.ledger("benchmarks").append(f"{cycle_id}:benchmark:{digest}", cycle_id,
            "benchmark_comparison", store.redactor().value(data))
    for row in comparison["cases"]:
        if row["review_alert"]:
            key = hashlib.sha256(canonical([row["operation"], row["shape"], candidate["dtype"],
                                            candidate["device"]])).hexdigest()[:16]
            store.ledger("regressions").append(f"{cycle_id}:regression:{digest}:{key}", cycle_id,
                "performance_review_alert", store.redactor().value({
                    "evidence_date": evidence_date, "case": row, "benchmark_event_id": record["event_id"],
                    "status": "open_review", "evidence": evidence}), severity="WARNING")
    return record
