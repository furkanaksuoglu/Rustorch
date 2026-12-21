"""Generate immutable daily reports and update only the README dashboard block."""

from dataclasses import dataclass
from datetime import date, datetime
import hashlib
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from .ledger import IntegrityError, atomic_bytes

START = "<!-- RUSTORCH-DASHBOARD:START -->"
END = "<!-- RUSTORCH-DASHBOARD:END -->"


@dataclass(frozen=True)
class Calendar:
    weekday_limit: int = 2
    holidays: tuple[str, ...] = ()
    schedule_status: str = "manual local engineering; daemon inactive"
    daemon_uptime_seconds: int = 0

    def __post_init__(self):
        if self.weekday_limit < 0 or self.daemon_uptime_seconds < 0:
            raise ValueError("Negative calendar configuration")
        for holiday in self.holidays:
            date.fromisoformat(holiday)

    def policy(self, day):
        if day.isoformat() in self.holidays or day.weekday() >= 5:
            return "weekend/holiday", None
        return "weekday", self.weekday_limit


def _for_date(records, day, cycle_dates, zone):
    selected = []
    for record in records:
        data = record["data"]
        local = data.get("evidence_date") or cycle_dates.get(record["cycle_id"])
        if local is None:
            local = datetime.fromisoformat(record["timestamp_utc"]).astimezone(zone).date().isoformat()
        if local == day:
            selected.append(record)
    return selected


def _accepted(results, day=None):
    """Only verified, remotely accepted distinct commits count as upgrades."""
    commits, cycles = set(), set()
    accepted = []
    for result in results:
        summary = result.get("summary", {})
        commit = summary.get("accepted_commit")
        engineering_id = summary.get("engineering_cycle_id", result["cycle_id"])
        engineering_date = summary.get("engineering_local_start_date", result.get("local_start_date"))
        if (result["outcome"] == "PASS" and result.get("kind") == "autonomous"
                and summary.get("publication_confirmed") is True and isinstance(commit, str)
                and re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit)
                and (day is None or engineering_date == day)
                and engineering_id not in cycles and commit not in commits):
            commits.add(commit)
            cycles.add(engineering_id)
            accepted.append((engineering_id, commit))
    return accepted


def _latest(records):
    return max(records, key=lambda row: row["timestamp_utc"], default=None)


def _scope(snapshot):
    scopes = snapshot["scopes"]
    return scopes.get("public_or_candidate_symbols", scopes.get("symbols", {}))


def _compatibility_lines(record):
    if not record:
        return ["Compatibility history unavailable."]
    snapshot = record["data"]["snapshot"]
    overall = _scope(snapshot)
    confirmed = snapshot["scopes"].get("documented_or_exported_symbols", {})
    lines = [
        f"Reference PyTorch {snapshot['torch_version']}.",
        f"Discovered public/candidate symbol denominator: {overall.get('denominator', 0):,}; "
        f"mapped: {overall.get('mapped_count', 0):,}; fully verified: {overall.get('verified_count', 0):,}.",
        f"Documented/explicit public symbols: {confirmed.get('denominator', 0):,}; "
        f"fully verified: {confirmed.get('verified_count', 0):,}.",
    ]
    for backend, counts in overall.get("backend_counts", {}).items():
        lines.append(f"- {backend}: {counts.get('verification:partial', 0):,} scoped partial records; "
                     f"{counts.get('verification:verified', 0):,} verified; "
                     f"{counts.get('reference:blocked', 0):,} reference-blocked.")
    return lines


def generate_daily(store, day, calendar=None):
    day = date.fromisoformat(day) if isinstance(day, str) else day
    calendar = calendar or Calendar()
    policy, target = calendar.policy(day)
    cycle_rows = store.ledger("cycles").read()
    all_cycles = [r["data"] for r in cycle_rows if r["kind"] == "cycle_result"]
    cycle_dates = {r["cycle_id"]: r["local_start_date"] for r in all_cycles}
    results = [r for r in all_cycles if r["local_start_date"] == day.isoformat()]
    accepted = _accepted(all_cycles, day.isoformat())
    failed = [r for r in results if r["outcome"] not in ("PASS", "NO_OP")]
    benchmark = _for_date(store.ledger("benchmarks").read(), day.isoformat(), cycle_dates, store.zone)
    regressions = _for_date(store.ledger("regressions").read(), day.isoformat(), cycle_dates, store.zone)
    incidents = _for_date(store.ledger("incidents").read(), day.isoformat(), cycle_dates, store.zone)
    history = store.ledger("compatibility").read()
    compatibility = _for_date(history, day.isoformat(), cycle_dates, store.zone)
    lines = [f"# Rustorch daily development — {day.isoformat()}", "",
             f"- Calendar policy: {policy}; target: {'uncapped' if target is None else target}.",
             f"- Successful published upgrades: {len(accepted)}.",
             f"- Failed attempts: {len(failed)}; total recorded local cycles: {len(results)}.",
             f"- Weekday shortfall: {'not applicable' if target is None else max(0, target-len(accepted))}.",
             f"- Schedule: {calendar.schedule_status}; daemon uptime: {calendar.daemon_uptime_seconds}s.",
             "", "## Cycles", ""]
    if not results:
        lines.append("No recorded development cycles.")
    for result in results:
        summary = result.get("summary", {})
        lines.append(f"- {result['task_id']} ({result['cycle_id']}): {result['outcome']}; "
                     f"base {result.get('base_commit', 'unknown')}; "
                     f"baseline tests {summary.get('baseline_tests', 'unknown')}; "
                     f"candidate tests {summary.get('candidate_tests', 'unknown')}; "
                     f"[evidence](../{result['evidence_path']}/report.md).")
        if summary.get("implemented_apis"):
            lines.append(f"  Implemented APIs: {summary['implemented_apis']}.")
        if summary.get("limitations"):
            lines.append(f"  Limitations: {summary['limitations']}.")
        if summary.get("next_task"):
            lines.append(f"  Pending objective: {summary['next_task']}.")
    lines += ["", "## Accepted remote revisions", ""]
    lines += [f"- {cycle}: `{commit}`." for cycle, commit in accepted] or ["None recorded."]
    historical_snapshots = [row for row in history if "snapshot" in row["data"]
                            and (row["data"].get("evidence_date") or datetime.fromisoformat(row["timestamp_utc"]).astimezone(store.zone).date().isoformat()) <= day.isoformat()]
    lines += ["", "## Compatibility", ""] + _compatibility_lines(_latest(historical_snapshots))
    for row in compatibility:
        if row["kind"] == "feature_scenarios":
            lines.append(f"- {row['data']['task_id']}: {len(row['data']['case_records'])} scoped partial scenarios; full denominator unchanged.")
    lines += ["", "## Performance and incidents", ""]
    if not benchmark:
        lines.append("No benchmark comparison recorded for this date.")
    for record in benchmark:
        value = record["data"]
        lines.append(f"- {record['cycle_id']}: {len(value['cases'])} matched cases, "
                     f"{value['review_alerts']} review alerts; provenance in benchmark history.")
        for pair in value["cases"]:
            if pair["review_alert"] or pair.get("status") == "improvement":
                lines.append(f"  - {pair['operation']} {pair['shape']}: "
                             f"{pair['prior_median_ns']:g} ns → {pair['candidate_median_ns']:g} ns "
                             f"({pair['median_change_percent']:+.1f}%).")
    for event in regressions:
        data = event["data"]
        case = data.get("case", {})
        lines.append(f"- Regression {case.get('operation', 'unknown')} {case.get('shape', '')}: "
                     f"{data.get('status', 'review')}.")
    for incident in incidents:
        lines.append(f"- {incident['kind']} ({incident['severity']}): cycle {incident['cycle_id']}.")
    lines += ["", "## Usage and availability", ""]
    quota = [result for result in results if result["outcome"].startswith("QUOTA_")]
    lines += [f"- {result['outcome']}; reset: {result.get('summary', {}).get('reset_at', 'unknown')}."
              for result in quota] or ["No recorded usage-limit event. Reset times are unknown."]
    lines += ["", "## Next work", ""]
    pending = [r.get("summary", {}).get("next_task") for r in results if r.get("summary", {}).get("next_task")]
    lines += [f"- {task}" for task in dict.fromkeys(pending)] or ["See the project roadmap."]
    content = ("\n".join(lines) + "\n").encode("utf-8")
    identifier = hashlib.sha256(content).hexdigest()[:12]
    path = store.root / "daily_reports" / f"{day.isoformat()}_generated_{identifier}.md"
    if path.exists():
        if path.read_bytes() != content:
            raise IntegrityError("Conflicting immutable daily report")
    else:
        atomic_bytes(path, content)
    return path


def update_readme(store, readme, report_path, *, project_links=None):
    readme = Path(readme)
    content = readme.read_text(encoding="utf-8")
    if content.count(START) != 1 or content.count(END) != 1 or content.index(START) >= content.index(END):
        raise ValueError("README must contain one ordered dashboard marker pair")
    cycles = [r["data"] for r in store.ledger("cycles").read() if r["kind"] == "cycle_result"]
    latest = max(cycles, key=lambda row: row["finished_utc"], default=None)
    compatibility_rows=store.ledger("compatibility").read()
    compatibility = _latest([row for row in compatibility_rows if "snapshot" in row["data"]])
    regressions = store.ledger("regressions").read()
    open_cases = {}
    for row in regressions:
        case = row["data"].get("case", {})
        key = (case.get("operation"), tuple(case.get("shape", ())))
        open_cases[key] = row["data"]
    report_link = Path(report_path).resolve().relative_to(readme.parent.resolve()).as_posix()
    lines = ["## Local engineering dashboard", ""]
    if latest:
        summary = latest.get("summary", {})
        lines += [f"- Latest local cycle: **{latest['outcome']}** ({latest['task_id']}).",
                  f"- Tests: {summary.get('candidate_tests', 'unknown')}.",
                  f"- Local baseline: `{latest.get('base_commit', 'unknown')}`."]
        for key, case in summary.get("performance", {}).items():
            if isinstance(case, dict) and "median_change_percent" in case:
                lines.append(f"- Latest matched {case.get('operation', key)} {case.get('shape', '')}: "
                             f"{case['prior_median_ns']:g} ns → {case['candidate_median_ns']:g} ns "
                             f"({case['median_change_percent']:+.1f}%).")
    else:
        lines.append("- No sealed cycle recorded.")
    lines.append(f"- Distinct confirmed published upgrades: {len(_accepted(cycles))}.")
    lines += _compatibility_lines(compatibility)
    accepted_commits={commit for _,commit in _accepted(cycles)}
    scoped_apis={api for row in compatibility_rows if row["kind"]=="feature_scenarios"
                 and row["data"].get("candidate_commit") in accepted_commits for api in row["data"]["reference_apis"]}
    if scoped_apis:
        lines.append(f"- Additional distinct accepted scoped API scenarios since reference snapshot: {len(scoped_apis)}.")
    unresolved = [data for data in open_cases.values() if data.get("status") != "resolved"]
    lines.append(f"- Open performance review cases: {len(unresolved)}.")
    historical = [row["data"].get("case", {}) for row in regressions
                  if row["kind"] == "performance_review_alert" and row["data"].get("case", {}).get("operation") == "zeros"]
    if historical:
        last = historical[-1]
        lines.append(f"- Retained historical zeros allocation alert: {last['median_change_percent']:+.1f}% "
                     "in benchmark and regression history.")
    for item in unresolved:
        case = item.get("case", {})
        if "median_change_percent" in case:
            lines.append(f"  - {case.get('operation')} {case.get('shape')}: "
                         f"{case['median_change_percent']:+.1f}% ({item.get('status')}).")
    links = project_links or [("Roadmap","PLAN.md"),("Compatibility matrix","PARITY_MATRIX.md"),("Evidence index","logs/README.md")]
    lines += [f"- [Latest daily development report]({report_link})",
              "- " + " · ".join(f"[{title}]({target})" for title,target in links)]
    dashboard = "\n".join(lines) + "\n"
    replacement = content[:content.index(START)+len(START)] + "\n" + dashboard + content[content.index(END):]
    if replacement != content:
        atomic_bytes(readme, replacement.encode("utf-8"), replace=True)
    return dashboard
