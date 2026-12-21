"""Manual CLI for telemetry validation, recovery, archival and report generation."""

import argparse
import json
from pathlib import Path

from .history import compatibility_snapshot
from .ledger import atomic_json
from .reporting import generate_daily, update_readme
from .telemetry import Store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("recover")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("cycle_id")
    report = sub.add_parser("report")
    report.add_argument("date")
    report.add_argument("--readme", type=Path)
    archive = sub.add_parser("archive")
    archive.add_argument("cycle_path", type=Path)
    snapshot = sub.add_parser("snapshot")
    snapshot.add_argument("reference", type=Path)
    snapshot.add_argument("coverage", type=Path)
    snapshot.add_argument("output", type=Path)
    snapshot.add_argument("--torch-version", required=True)
    command = sub.add_parser("run")
    command.add_argument("--task", required=True)
    command.add_argument("--branch", required=True)
    command.add_argument("--base-commit", required=True)
    command.add_argument("--cwd", type=Path, default=Path.cwd())
    command.add_argument("--timeout", type=float, default=300)
    command.add_argument("--agent", action="store_true")
    command.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "snapshot":
        summary = json.loads((args.reference / "reference-summary.json").read_text(encoding="utf-8"))
        result = compatibility_snapshot(
            args.reference / "symbols.jsonl.gz", args.coverage / "api-coverage.jsonl.gz",
            torch_version=args.torch_version, expected_symbols=summary["symbol_count"],
            variant_path=args.reference / "variants.jsonl.gz",
            variant_coverage_path=args.coverage / "variant-coverage.jsonl.gz",
            dispatcher_path=args.reference / "dispatcher.jsonl.gz",
            dispatcher_coverage_path=args.coverage / "dispatcher-coverage.jsonl.gz",
        )
        if (result["counts"]["variants"] != summary["python_signature_variant_count"] or
                result["counts"]["dispatcher"] != summary["dispatcher_schema_count"]):
            parser.error("Unique variant or dispatcher denominator differs from the reference")
        atomic_json(args.output, result)
        print(json.dumps({"counts": result["counts"], "duplicates_ignored": result["duplicates_ignored"]}))
        return
    store = Store(args.logs)
    if args.action == "check":
        print(json.dumps({name: len(store.ledger(name).read()) for name in
                          ("cycles", "benchmarks", "regressions", "incidents", "compatibility")}, indent=2))
        print(json.dumps(store.check_storage(), indent=2))
    elif args.action == "recover":
        print(json.dumps(store.recover(), indent=2))
    elif args.action == "inspect":
        matches = [path for path, metadata in store.cycles() if metadata["cycle_id"] == args.cycle_id]
        if len(matches) != 1:
            parser.error("Unknown or ambiguous cycle ID")
        from .telemetry import Cycle
        from .ledger import FileLock
        path=matches[0]
        metadata=json.loads((path/"metadata.json").read_text(encoding="utf-8"))
        with FileLock(store.locks/f"cycle-{args.cycle_id}.lock"):
            result=Cycle(store,path,metadata,None).verify()
        print(json.dumps({"evidence_path":str(matches[0]),"result":result},indent=2))
    elif args.action == "report":
        path = generate_daily(store, args.date)
        if args.readme:
            update_readme(store, args.readme, path)
        print(path)
    elif args.action == "archive":
        print(store.archive(args.cycle_path))
    else:
        argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        if not argv:
            parser.error("run requires argv after --")
        with store.begin(args.task, branch=args.branch, base_commit=args.base_commit) as cycle:
            result = cycle.run(argv, cwd=args.cwd, timeout=args.timeout, agent=args.agent)
            status = result["status"]
            outcome = {"PASS": "PASS", "TIMEOUT": "TIMEOUT", "BLOCKED": "BLOCKED",
                       "CANCELLED": "INTERRUPTED"}.get(status, "AGENT_ERROR" if args.agent else "VERIFICATION_FAILED")
            cycle.finish(outcome, {"command_status": status, "exit_code": result["exit_code"]})
            print(cycle.path)
        if status != "PASS":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
