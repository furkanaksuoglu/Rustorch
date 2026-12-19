"""Flag matched CPU benchmark changes using configurable review thresholds."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--relative-percent", type=float, default=20.0)
    parser.add_argument("--absolute-ns", type=float, default=100.0)
    args = parser.parse_args()
    if args.relative_percent < 0 or args.absolute_ns < 0:
        parser.error("review thresholds must be nonnegative")
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    for field in ("python", "platform", "machine", "torch_version", "torch_threads",
                  "torch_interop_threads", "rustorch_threads", "seed", "warmups",
                  "repeats", "dtype", "device"):
        if baseline[field] != candidate[field]:
            parser.error(f"unmatched benchmark metadata: {field}")
    records = []
    for before, after in zip(baseline["cases"], candidate["cases"], strict=True):
        if (before["operation"], before["shape"]) != (after["operation"], after["shape"]):
            parser.error("unmatched benchmark cases")
        x = before["rustorch"]["median_ns"]
        y = after["rustorch"]["median_ns"]
        absolute = y - x
        relative = 100 * absolute / x
        records.append({
            "operation": before["operation"],
            "shape": before["shape"],
            "prior_median_ns": x,
            "candidate_median_ns": y,
            "torch_median_ns": after["torch"]["median_ns"],
            "median_change_ns": absolute,
            "median_change_percent": relative,
            "review_alert": absolute >= args.absolute_ns and relative >= args.relative_percent,
        })
    result = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "relative_percent": args.relative_percent,
        "absolute_ns": args.absolute_ns,
        "review_alerts": sum(row["review_alert"] for row in records),
        "cases": records,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
