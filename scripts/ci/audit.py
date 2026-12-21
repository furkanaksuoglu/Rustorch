"""Validate pinned public evidence and, when available, the complete private inventory."""

import argparse
import gzip
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from scripts.autonomous.history import BACKENDS, STATUSES, compatibility_snapshot
from scripts.autonomous.ledger import IntegrityError, Ledger, sha256_file
from scripts.autonomous.config import SHA
from scripts.autonomous.publication import report_index
from scripts.autonomous.telemetry import Redactor

REFERENCE = Path("parity/torch-2.9.1-stage2")
LEDGERS = {
    "cycles": "cycles/index.jsonl", "compatibility": "compatibility_history.jsonl",
    "benchmarks": "benchmark_history.jsonl", "regressions": "regression_history.jsonl",
    "incidents": "incidents.jsonl",
}


def require(condition, message):
    if not condition:
        raise IntegrityError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_count_summary(summary, denominator):
    states = summary["status_counts"]
    require(set(states) == set(STATUSES) and all(type(x) is int and x >= 0 for x in states.values()),
            "Invalid compatibility status counts")
    require(summary["denominator"] == denominator == sum(states.values()), "Denominator mismatch")
    mapped = denominator - states["missing"]
    require(summary["verified_count"] == states["verified"], "Inflated verified count")
    require(summary.get("implemented_count", summary.get("mapped_count")) == mapped, "Inflated implementation count")
    for field in ("verified_fraction", "implemented_fraction" if "implemented_fraction" in summary else "mapped_fraction"):
        expected = (states["verified"] if field == "verified_fraction" else mapped) / denominator if denominator else 0
        require(math.isclose(summary[field], expected, rel_tol=1e-12, abs_tol=1e-12), "Compatibility fraction mismatch")
    require(set(summary["backend_counts"]) == set(BACKENDS), "Missing physical backend")
    for counts in summary["axis_counts"].values():
        require(sum(counts.values()) == denominator, "Axis total mismatch")
    for counts in summary["backend_counts"].values():
        for prefix in ("implementation:", "verification:", "reference:"):
            require(sum(value for key,value in counts.items() if key.startswith(prefix)) == denominator,
                    "Backend total mismatch")


def publication_reports(root, coverage):
    directory=root/"logs/publications"
    if not directory.exists():
        return 0
    ids=set()
    commits=set()
    for path in sorted(directory.glob("*.json")):
        require(path.stat().st_size<=128*1024,"Public engineering report exceeds bound")
        row=load(path)
        cid=row["cycle_id"]; code=row["verified_code_commit"]; base=row["base_commit"]
        require(re.fullmatch(r"[0-9a-f]{32}",cid) and path.stem==cid and cid not in ids
                and SHA.fullmatch(code) and SHA.fullmatch(base) and code not in commits,
                "Invalid or duplicate public engineering report identity")
        require(row["reference_version"]=="2.9.1" and row["local_verification"]=="PASS"
                and row["reference_inventory"]==coverage and row["benchmark_review_alerts"]==0,
                "Public report asserts unsupported compatibility or regressions")
        cases=row["scenarios"]
        require(bool(cases) and len({case["test_identity_sha256"] for case in cases})==len(cases)
                and all(case["status"]=="PASS" and case["backend"]=="cpu" and case["dtype"]=="float32"
                        and case["atol"]==case["rtol"]==0 for case in cases),
                "Public report lacks exact new differential evidence")
        require(bool(row["benchmark_cases"]) and all(case["review_alert"] is False for case in row["benchmark_cases"]),
                "Public report lacks successful benchmark comparisons")
        relative=path.relative_to(root).as_posix()
        def git(*args):
            return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()
        report_sha=git("log","-1","--format=%H","--",relative)
        require(git("show","-s","--format=%P",report_sha)==code and git("show","-s","--format=%P",code)==base,
                "Public report ancestry differs from its code reservation")
        ids.add(cid); commits.add(code)
    require((directory/"README.md").is_file() and
            (directory/"README.md").read_text(encoding="utf-8")==report_index(directory,Redactor()).decode(),
            "Public report index differs from deduplicated evidence")
    return len(ids)


def audit(root, require_raw=False):
    root = Path(root)
    reference = root / REFERENCE
    manifest, summary, metrics = (load(reference/name) for name in
        ("inventory-manifest.json","reference-summary.json","compatibility-metrics.json"))
    require(manifest["torch_version"] == summary["reference"]["torch_version"] ==
            metrics["reference"]["torch_version"] == "2.9.1", "Pinned reference version mismatch")
    artifacts = {}
    missing = []
    for record in manifest["artifacts"]:
        relative = Path(record["path"])
        require(not relative.is_absolute() and ".." not in relative.parts and relative.parts[:2] == ("logs","runtime"),
                "Unsafe private evidence path")
        require(relative.name not in artifacts, "Ambiguous inventory artifact")
        artifacts[relative.name] = (root/relative,record)
        path = root/relative
        if path.exists():
            require(path.is_file() and path.stat().st_size == record["bytes"] and sha256_file(path) == record["sha256"],
                    f"Reference artifact hash mismatch: {relative.name}")
        else:
            missing.append(relative.name)
        bounded = reference/relative.name
        if bounded.is_file():
            require(bounded.stat().st_size == record["bytes"] and sha256_file(bounded) == record["sha256"],
                    f"Tracked inventory copy hash mismatch: {relative.name}")
    declared = {
        "symbols":summary["symbol_count"], "python_variants":summary["python_signature_variant_count"],
        "dispatcher_schemas":summary["dispatcher_schema_count"], "public_or_candidate_symbols":summary["public_symbol_denominator"],
        "public_or_candidate_python_variants":summary["public_python_variant_denominator"],
        "documented_public_symbols":summary["documented_public_symbols"],
    }
    for name, counts in metrics["denominators"].items():
        verify_count_summary(counts,declared.get(name,counts["denominator"]))
    for name, filename in (("symbols","symbols.jsonl.gz"),("python_variants","variants.jsonl.gz"),
                           ("dispatcher_schemas","dispatcher.jsonl.gz")):
        require(artifacts[filename][1]["record_count"] == declared[name], f"Inventory manifest count mismatch: {name}")
    links=set()
    with gzip.open(reference/"scenario-links.jsonl.gz","rt",encoding="utf-8") as handle:
        for line in handle:
            row=json.loads(line)
            identity=(row["api_id"],row["variant_id"],row["scenario_id"])
            require(identity not in links and row["torch_version"]=="2.9.1" and row["status"]=="PASS",
                    "Invalid or duplicate scenario link")
            links.add(identity)
    require(len(links)==artifacts["scenario-links.jsonl.gz"][1]["record_count"],"Scenario link count mismatch")
    with tempfile.TemporaryDirectory() as directory:
        histories={name:Ledger(root/"logs"/path,Path(directory)/f"{name}.lock").read()
                   for name,path in LEDGERS.items()}
    snapshots=[row["data"]["snapshot"] for row in histories["compatibility"] if row["kind"]=="compatibility_snapshot"]
    require(bool(snapshots),"Missing historical compatibility evidence")
    for snapshot in snapshots:
        require(snapshot["torch_version"]=="2.9.1","Historical reference mismatch")
        for scope in snapshot["scopes"].values():
            verify_count_summary(scope,scope["denominator"])
    latest=snapshots[-1]
    for old,new in (("symbols","symbols"),("python_variants","variants"),("dispatcher_schemas","dispatcher"),
                    ("public_or_candidate_symbols","public_or_candidate_symbols")):
        require(latest["scopes"][new]["denominator"]==metrics["denominators"][old]["denominator"],
                "Historical inventory denominator changed")
    accepted=set()
    accepted_ids=set()
    for row in histories["cycles"]:
        if row["kind"]!="cycle_result":
            continue
        value=row["data"]; result=value.get("summary",{})
        if value["kind"]=="autonomous" and value["outcome"]=="PASS" and result.get("publication_confirmed") is True:
            commit=result["accepted_commit"]; engineering=result.get("engineering_cycle_id",value["cycle_id"])
            require(commit not in accepted and engineering not in accepted_ids,"Duplicate accepted publication")
            accepted.add(commit); accepted_ids.add(engineering)
    for row in histories["benchmarks"]:
        if row["kind"]=="benchmark_comparison":
            data=row["data"]
            require(sum(case["review_alert"] for case in data["cases"])==data["review_alerts"],
                    "Benchmark review count mismatch")
    raw_reconciliation="UNAVAILABLE"
    if require_raw or not missing:
        require(not missing,"Required private inventory artifacts unavailable")
        paths={name:path for name,(path,_) in artifacts.items()}
        fresh=compatibility_snapshot(paths["symbols.jsonl.gz"],paths["api-coverage.jsonl.gz"],
            torch_version="2.9.1",expected_symbols=summary["symbol_count"],
            variant_path=paths["variants.jsonl.gz"],variant_coverage_path=paths["variant-coverage.jsonl.gz"],
            dispatcher_path=paths["dispatcher.jsonl.gz"],dispatcher_coverage_path=paths["dispatcher-coverage.jsonl.gz"])
        require(not fresh["duplicates_ignored"],"Duplicates in pinned private inventory")
        require(fresh["counts"]==latest["counts"],"Private inventory counts mismatch historical snapshot")
        for scope in fresh["scopes"]:
            require(fresh["scopes"][scope]==latest["scopes"][scope],f"Private compatibility reconciliation mismatch: {scope}")
        raw_reconciliation="PASS"
    public_coverage={key:metrics["denominators"]["public_or_candidate_symbols"][key]
                     for key in ("denominator","implemented_count","verified_count")}
    report_count=publication_reports(root,public_coverage)
    return {"reference_version":"2.9.1","bounded_inventory":"PASS","private_inventory":raw_reconciliation,
            "missing_private_artifacts":missing,"denominators":declared,"scenario_links":len(links),
            "mapped_public_symbols":metrics["denominators"]["public_or_candidate_symbols"]["implemented_count"],
            "verified_public_symbols":metrics["denominators"]["public_or_candidate_symbols"]["verified_count"],
            "historical_records":{name:len(rows) for name,rows in histories.items()},
            "confirmed_publications":len(accepted),"public_engineering_reports":report_count}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--require-raw",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    result=audit(args.root,args.require_raw)
    payload=json.dumps(result,indent=2)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(payload,encoding="utf-8")
    print(payload,end="")


if __name__=="__main__":
    main()
