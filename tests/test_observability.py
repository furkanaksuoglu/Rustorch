"""Controlled failure and integrity checks for the trusted local logging layer."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from scripts.autonomous.ledger import IntegrityError, JournalConflict, Ledger
from scripts.autonomous.telemetry import LoggingFailure, Redactor, StorageBlocked, StoragePolicy, Store, junit_summary
from scripts.autonomous.reporting import Calendar, generate_daily, update_readme


def begin(store, task="test", **kwargs):
    return store.begin(task, branch="main", base_commit="a" * 64, **kwargs)


def test_ledger_idempotency_chain_and_conflict(tmp_path):
    ledger = Ledger(tmp_path / "history.jsonl", tmp_path / "lock")
    first = ledger.append("one", "cycle", "event", {"value": 1})
    assert ledger.append("one", "cycle", "event", {"value": 1}) == first
    second = ledger.append("two", "cycle", "event", {"value": 2})
    assert second["previous_hash"] == first["record_hash"]
    with pytest.raises(JournalConflict):
        ledger.append("one", "cycle", "event", {"value": 3})
    text = ledger.path.read_text()
    ledger.path.write_text(text.replace('"value":1', '"value":9'))
    with pytest.raises(IntegrityError):
        ledger.read()


def test_concurrent_ledger_appends_are_unique(tmp_path):
    ledger = Ledger(tmp_path / "history.jsonl", tmp_path / "lock")
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda i: ledger.append(str(i), "cycle", "event", {"i": i}), range(24)))
    records = ledger.read()
    assert len(records) == 24
    assert [record["sequence"] for record in records] == list(range(1, 25))
    assert len({record["event_id"] for record in records}) == 24


def test_ledger_recovers_partial_tail_and_preserves_completed_records(tmp_path):
    ledger = Ledger(tmp_path / "history.jsonl", tmp_path / "lock")
    first = ledger.append("one", "cycle", "event", {"value": 1})
    with ledger.path.open("ab") as handle:
        handle.write(b'{"password":"synthetic-secret')
    redactor = Redactor({"PASSWORD": "synthetic-secret"})
    repaired = ledger.recover_tail(tmp_path / "tails", redactor.text)
    records = ledger.read()
    assert records[0] == first
    assert repaired["data"]["action"] == "archived_incomplete_suffix"
    assert "synthetic-secret" not in next((tmp_path / "tails").iterdir()).read_text()
    assert ledger.recover_tail(tmp_path / "tails", redactor.text) is None


def test_ledger_completes_valid_unterminated_record(tmp_path):
    ledger = Ledger(tmp_path / "history.jsonl", tmp_path / "lock")
    first = ledger.append("one", "cycle", "event", {"value": 1})
    ledger.path.write_bytes(ledger.path.read_bytes()[:-1])
    repaired = ledger.recover_tail(tmp_path / "tails", Redactor({}).text)
    assert repaired["data"]["action"] == "completed_valid_suffix_newline"
    assert ledger.read()[0] == first


def test_secret_redaction_for_commands_events_and_multiline_output(tmp_path):
    secret = "synthetic-pw-4081"
    env = {**os.environ, "TEST_API_KEY": secret}
    store = Store(tmp_path / "logs", environment=env)
    code = ("import sys,json,time,os; print(json.dumps({'type':'message','api_key':'" + secret + "', 'credential_in_environment': 'TEST_API_KEY' in os.environ})); "
            "print('https://name:password@example.invalid/'); "
            "print('-----BEGIN PRIVATE KEY-----'); print('private-content'); "
            "print('-----END PRIVATE KEY-----'); "
            "print('Authorization: Bearer another-token',file=sys.stderr); "
            "print('" + secret + "',end='',flush=True); time.sleep(.03); print()")
    with begin(store) as cycle:
        result = cycle.run([sys.executable, "-c", code, "--password", "argv-only-secret"],
                           cwd=tmp_path, agent=True)
        assert result["status"] == "PASS"
        assert result["redactions"] >= 5
        stdout = (cycle.path / result["stdout"]).read_text()
        stderr = (cycle.path / result["stderr"]).read_text()
        assert "private-content" not in stdout and "another-token" not in stderr
        assert "synthetic-pw-4081" not in stdout
        assert "name:password@" not in stdout
        events = [json.loads(line) for line in
                  (cycle.path / result["agent_events"]).read_text().splitlines()]
        assert events[0]["event"]["api_key"] == "[REDACTED]"
        assert events[0]["event"]["credential_in_environment"] is False
        assert events[0]["cycle_id"] == cycle.id
        command = cycle.commands.read()[0]["data"]["argv"]
        assert "argv-only-secret" not in str(command) and secret not in str(command)
        cycle.finish("PASS", {"candidate_tests": "1 passed"})
        assert cycle.verify()["outcome"] == "PASS"
    assert len(store.ledger("cycles").read()) == 1


def test_timeout_cancel_nonzero_spawn_and_artifacts(tmp_path):
    store = Store(tmp_path / "logs")
    with begin(store) as cycle:
        start = cycle.run([sys.executable, "-c", "import sys; print('diagnostic'); sys.exit(7)"],
                          cwd=tmp_path)
        assert start["status"] == "NONZERO" and start["exit_code"] == 7
        timed = cycle.run([sys.executable, "-c", "import time; print('before', flush=True); time.sleep(10)"],
                          cwd=tmp_path, timeout=0.15)
        assert timed["status"] == "TIMEOUT"
        assert "before" in (cycle.path / timed["stdout"]).read_text()
        event = threading.Event()
        event.set()
        cancelled = cycle.run([sys.executable, "-c", "import time; time.sleep(10)"],
                              cwd=tmp_path, cancel=event)
        assert cancelled["status"] == "CANCELLED"
        missing = cycle.run([str(tmp_path / "nonexistent")], cwd=tmp_path)
        assert missing["status"] == "SPAWN_ERROR" and missing["exit_code"] is None
        source = tmp_path / "artifact.jsonl"
        source.write_text('{"case":"test","password":"test-pass"}\n')
        artifact = cycle.capture(source, "candidate/parity.jsonl", format="jsonl", compress=True)
        with gzip.open(cycle.path / artifact["path"], "rt") as handle:
            assert json.loads(handle.readline())["password"] == "[REDACTED]"
        cycle.finish("VERIFICATION_FAILED", {"candidate_tests": "failure retained"})
        assert cycle.verify()["outcome"] == "VERIFICATION_FAILED"
    assert len(cycle.commands.read()) == 8


def test_oversized_line_records_loss_without_secret_leak(tmp_path):
    store = Store(tmp_path / "logs", policy=StoragePolicy(max_line_bytes=64))
    with begin(store) as cycle:
        result = cycle.run([sys.executable, "-c", "print('x'*1000+'sk-abcdefghijklmnop')"],
                           cwd=tmp_path)
        text = (cycle.path / result["stdout"]).read_text()
        assert "REDACTED_OVERSIZE_LINE" in text and "sk-abcdefghijklmnop" not in text
        assert result["streams"]["stdout"]["oversize_lines"] == 1
        assert result["status"] == "CAPTURE_LIMIT"
        with pytest.raises(IntegrityError, match="PASS requires"):
            cycle.finish("PASS", {})
        cycle.finish("BLOCKED", {"capture_limitation": "oversize record sanitized"})


def test_disk_preflight_and_command_budget_block(tmp_path, monkeypatch):
    store = Store(tmp_path / "logs", policy=StoragePolicy(min_free_bytes=100))
    monkeypatch.setattr("scripts.autonomous.telemetry.shutil.disk_usage",
                        lambda _: type("Usage", (), {"total": 1000, "free": 50})())
    with pytest.raises(StorageBlocked):
        begin(store)
    assert store.ledger("incidents").read()[0]["kind"] == "storage_blocked"
    monkeypatch.undo()
    store = Store(tmp_path / "budget", policy=StoragePolicy(max_cycle_bytes=2048))
    with begin(store) as cycle:
        result = cycle.run([sys.executable, "-c", "print('x'*10000)"], cwd=tmp_path)
        assert result["status"] == "BLOCKED"
        cycle.finish("BLOCKED", {"reason": "storage budget"})


def test_logging_failure_terminates_and_blocks(tmp_path, monkeypatch):
    store = Store(tmp_path / "logs")
    with pytest.raises(LoggingFailure):
        with begin(store) as cycle:
            def fail(*_):
                raise OSError("synthetic log write failure")
            monkeypatch.setattr(cycle, "_write", fail)
            cycle.run([sys.executable, "-c", "print('output')"], cwd=tmp_path)
    assert cycle.verify()["outcome"] == "INTERRUPTED"
    assert any(r["kind"] == "command_logging_blocked" for r in store.ledger("incidents").read())


def test_crash_recovery_replays_terminal_and_interrupts_abandoned_cycle(tmp_path, monkeypatch):
    store = Store(tmp_path / "logs")
    cycle = begin(store)
    cycle.commands.append("unfinished:start", cycle.id, "command_started",
                          {"command_id": "unfinished", "argv": ["fake"]})
    # Process loss is modeled by releasing its advisory lock without finalization.
    cycle.lock.release()
    store.recover()
    assert cycle.verify()["outcome"] == "INTERRUPTED"
    assert any(row["kind"] == "command_interrupted" for row in cycle.commands.read())
    terminal = begin(store)
    def fail(_):
        raise OSError("synthetic journal failure after terminal file")
    monkeypatch.setattr(terminal, "index_result", fail)
    with pytest.raises(OSError):
        terminal.finish("PASS", {"candidate_tests": "complete"})
    terminal.lock.release()
    store.recover()
    store.recover()
    assert len(store.ledger("cycles").read()) == 2
    assert terminal.verify()["outcome"] == "PASS"


def test_actual_process_crash_releases_cycle_lock(tmp_path):
    logs = tmp_path / "logs"
    code = ("from scripts.autonomous.telemetry import Store; import os; "
            f"s=Store({str(logs)!r}); c=s.begin('crash',branch='main',base_commit='test'); "
            "c.commands.append('abrupt:start',c.id,'command_started',{'command_id':'abrupt'}); os._exit(9)")
    assert subprocess.run([sys.executable, "-c", code], cwd=Path.cwd()).returncode == 9
    store = Store(logs)
    store.recover()
    assert len(store.ledger("cycles").read()) == 1
    assert store.ledger("cycles").read()[0]["data"]["outcome"] == "INTERRUPTED"


def test_archive_integrity_retains_originals_and_detects_tampering(tmp_path):
    store = Store(tmp_path / "logs")
    with begin(store) as cycle:
        cycle.run([sys.executable, "-c", "print('hello')"], cwd=tmp_path)
        cycle.finish("PASS", {})
    archive = store.archive(cycle.path)
    assert archive.exists() and (cycle.path / "result.json").exists()
    assert store.archive(cycle.path) == archive
    store.verify_archive(archive, cycle.path)
    test_log = next(cycle.path.rglob("stdout.log"))
    test_log.write_text("tampered")
    with pytest.raises(IntegrityError):
        cycle.verify()
    with pytest.raises(IntegrityError):
        store.archive(cycle.path)


def test_terminal_result_cannot_be_rewritten_and_failed_command_cannot_pass(tmp_path):
    store = Store(tmp_path / "logs")
    with begin(store) as cycle:
        result = cycle.run([sys.executable, "-c", "raise SystemExit(3)"], cwd=tmp_path)
        assert result["status"] == "NONZERO"
        with pytest.raises(IntegrityError):
            cycle.finish("PASS", {})
        cycle.finish("VERIFICATION_FAILED", {})
    path = cycle.path / "result.json"
    value = json.loads(path.read_text())
    value["outcome"] = "PASS"
    path.write_text(json.dumps(value))
    with pytest.raises(IntegrityError, match="history"):
        cycle.verify()


def test_junit_skipped_empty_and_error_results_do_not_pass(tmp_path):
    store = Store(tmp_path / "logs")
    source = tmp_path / "tests.xml"
    source.write_text('<testsuite><testcase name="skipped"><skipped message="password=synthetic"/></testcase></testsuite>')
    with begin(store) as cycle:
        result = cycle.capture_junit(source, "candidate/tests.xml")
        assert result["status"] == "BLOCKED" and result["skipped"] == 1
        assert junit_summary(cycle.path / result["artifact"]["path"])["total"] == 1
        assert "synthetic" not in (cycle.path / result["artifact"]["path"]).read_text()
        with pytest.raises(IntegrityError, match="executed test suites"):
            cycle.finish("PASS", {})
        cycle.finish("BLOCKED", {})
    source.write_text("<testsuite/>")
    assert junit_summary(source)["status"] == "BLOCKED"
    source.write_text('<testsuite><testcase name="error"><error/></testcase></testsuite>')
    assert junit_summary(source)["status"] == "FAIL"


def test_report_calendar_unique_successes_and_dashboard(tmp_path):
    store = Store(tmp_path / "logs")
    start = datetime(2026, 12, 21, 12, tzinfo=timezone.utc)
    for index in range(2):
        with begin(store, task=f"task-{index}", now=start, kind="autonomous") as cycle:
            cycle.finish("PASS", {"publication_confirmed": True, "accepted_commit": "b" * 64,
                                  "candidate_tests": "3 passed", "next_task": "review"})
    with begin(store, task="manual", now=start) as cycle:
        cycle.finish("PASS", {"candidate_tests": "4 passed"})
    with begin(store, task="invalid-publish-evidence", now=start, kind="autonomous") as cycle:
        cycle.finish("PASS", {"publication_confirmed": True, "accepted_commit": "not-a-sha",
                     "performance": {"zeros": {"operation": "zeros", "shape": [256,256],
                                                "prior_median_ns": 2000, "candidate_median_ns": 1500,
                                                "median_change_percent": -25}}})
    store.ledger("regressions").append("historical:zeros", "historical", "performance_review_alert",
        {"evidence_date":"2026-12-19", "case":{"operation":"zeros","shape":[256,256],
          "median_change_percent":69.0}, "status":"open_review"})
    report = generate_daily(store, "2026-12-21")
    assert "Successful published upgrades: 1" in report.read_text()
    assert "Weekday shortfall: 1" in report.read_text()
    assert generate_daily(store, "2026-12-21") == report
    empty = generate_daily(store, "2026-12-20")
    assert "No recorded development cycles" in empty.read_text()
    assert "uncapped" in empty.read_text()
    holiday = generate_daily(store, "2026-12-22", Calendar(holidays=("2026-12-22",)))
    assert "weekend/holiday" in holiday.read_text()
    readme = tmp_path / "README.md"
    readme.write_text("prefix\n<!-- RUSTORCH-DASHBOARD:START -->\nold\n<!-- RUSTORCH-DASHBOARD:END -->\nsuffix\n")
    update_readme(store, readme, report)
    output = readme.read_text()
    assert output.startswith("prefix\n") and output.endswith("suffix\n")
    assert "Local engineering dashboard" in output
    assert "Latest matched zeros" in output and "Retained historical zeros allocation alert: +69.0%" in output
