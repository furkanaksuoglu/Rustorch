"""Validate comparable benchmark records and flag regressions for review."""

import argparse
import json
import math
from pathlib import Path
import statistics

BASE_FIELDS = ("python", "platform", "machine", "torch_version", "torch_threads",
               "torch_interop_threads", "rustorch_threads", "seed", "warmups",
               "repeats", "dtype", "device")
V2_FIELDS = ("benchmark_kind", "logical_cpus", "machine_fingerprint", "rustc", "cargo",
             "torch_git_version", "torch_build_sha256", "rounds", "timer", "timer_resolution_ns")


def cases_by_identity(record):
    result = {}
    expected_samples = record["repeats"] * record.get("rounds", 1)
    for case in record["cases"]:
        identity = (case["operation"], tuple(case["shape"]))
        if identity in result:
            raise ValueError(f"Duplicate benchmark case: {identity}")
        for implementation in ("torch", "rustorch"):
            measured = case[implementation]
            samples = measured["samples_ns"]
            if len(samples) != expected_samples or any(
                not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0
                for value in samples
            ):
                raise ValueError(f"Invalid samples for {identity} {implementation}")
            ordered = sorted(samples)
            if (measured["min_ns"] != ordered[0] or
                    measured["median_ns"] != statistics.median(ordered) or
                    measured["p95_ns"] != ordered[math.ceil(0.95 * len(ordered)) - 1]):
                raise ValueError(f"Invalid statistics for {identity} {implementation}")
            if record.get("schema_version", 1) == 2:
                round_medians = [statistics.median(samples[i:i + record["repeats"]])
                                 for i in range(0, len(samples), record["repeats"])]
                if measured["round_medians_ns"] != round_medians or measured["sample_count"] != len(samples):
                    raise ValueError(f"Invalid round statistics for {identity} {implementation}")
        result[identity] = case
    if not result:
        raise ValueError("Benchmark contains no cases")
    return result


def compare(baseline, candidate, relative_percent=20.0, absolute_ns=100.0):
    if any(not math.isfinite(value) or value <= 0 for value in (relative_percent, absolute_ns)):
        raise ValueError("Review thresholds must be finite and positive")
    version = baseline.get("schema_version", 1)
    if version != candidate.get("schema_version", 1) or version not in (1, 2):
        raise ValueError("Unmatched benchmark schema version")
    fields = BASE_FIELDS + (V2_FIELDS if version == 2 else ())
    for field in fields:
        if field not in baseline or field not in candidate or baseline[field] != candidate[field]:
            raise ValueError(f"Unmatched benchmark metadata: {field}")
    before = cases_by_identity(baseline)
    after = cases_by_identity(candidate)
    if before.keys() != after.keys():
        raise ValueError("Unmatched benchmark cases")
    records = []
    for identity, prior in before.items():
        current = after[identity]
        x = prior["rustorch"]["median_ns"]
        y = current["rustorch"]["median_ns"]
        if x <= 0:
            raise ValueError(f"Unusable baseline median for {identity}")
        absolute = y - x
        relative = 100 * absolute / x
        alert = absolute >= absolute_ns and relative >= relative_percent
        old_rounds = prior["rustorch"].get("round_medians_ns", [])
        new_rounds = current["rustorch"].get("round_medians_ns", [])
        stable = bool(len(old_rounds) >= 3 and len(new_rounds) >= 3
                      and min(new_rounds) > max(old_rounds))
        if alert:
            status = "regression" if stable else "review_unstable"
        elif absolute <= -absolute_ns and relative <= -relative_percent:
            separated = bool(len(old_rounds) >= 3 and len(new_rounds) >= 3
                             and max(new_rounds) < min(old_rounds))
            status = "improvement" if separated else "review_unstable"
        else:
            status = "within_review_threshold"
        records.append({
            "operation": identity[0], "shape": list(identity[1]),
            "prior_median_ns": x, "candidate_median_ns": y,
            "prior_torch_median_ns": prior["torch"]["median_ns"],
            "torch_median_ns": current["torch"]["median_ns"],
            "prior_round_medians_ns": old_rounds, "candidate_round_medians_ns": new_rounds,
            "median_change_ns": absolute, "median_change_percent": relative,
            "review_alert": alert, "status": status,
        })
    return {
        "schema_version": version, "relative_percent": relative_percent, "absolute_ns": absolute_ns,
        "review_alerts": sum(row["review_alert"] for row in records),
        "confirmed_regressions": sum(row["status"] == "regression" for row in records),
        "cases": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relative-percent", type=float, default=20.0)
    parser.add_argument("--absolute-ns", type=float, default=100.0)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()),
                         args.relative_percent, args.absolute_ns)
    except ValueError as error:
        parser.error(str(error))
    result.update({"baseline": str(args.baseline), "candidate": str(args.candidate)})
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    if args.fail_on_regression and result["review_alerts"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
