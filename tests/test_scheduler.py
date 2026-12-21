"""Independent state-machine and disposable Git/CLI integration tests."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import plistlib
import sys
import time

import pytest

from scripts.autonomous.bootstrap import render_launchd
from scripts.autonomous.codex_client import classify_error, classify_result
from scripts.autonomous.dry_run import Fixture, SimulatedClock, git
from scripts.autonomous.ledger import FileLock, IntegrityError, JournalConflict, Ledger
from scripts.autonomous.repository import Repository
from scripts.autonomous.state import Controls, State, Status
from scripts.autonomous.telemetry import Store
from scripts.autonomous.trust import seed_reference_history, verify_trusted
from scripts.autonomous.config import Config, Policy, Task


@pytest.fixture
def fixture(tmp_path):
    return Fixture(tmp_path/"fixture")


def decide(fixture, state=None):
    state = state or State(fixture.config)
    return state.decide(fixture.clock.now(),fixture.tasks,Controls(fixture.config.state_dir).read())


def results(fixture):
    return [entry["data"] for entry in Store(fixture.config.logs).ledger("cycles").read()
            if entry["kind"] == "cycle_result"]


def test_weekday_quota_and_restart(fixture):
    assert fixture.step().daily_counts() == {"2026-12-21":1}
    assert fixture.step().daily_counts() == {"2026-12-21":2}
    assert fixture.step().data["status"] == Status.WEEKDAY_TARGET_COMPLETE
    assert len(results(fixture))==2
    fixture.clock.sleep(24*3600)
    assert fixture.step().daily_counts()=={"2026-12-21":2,"2026-12-22":1}
    assert git(fixture.maintainer,"rev-parse","HEAD")==fixture.base
    assert not git(fixture.maintainer,"status","--porcelain")


@pytest.mark.parametrize("instant,holidays",[
    (datetime(2026,12,19,8,tzinfo=timezone.utc),()),
    (datetime(2026,12,20,8,tzinfo=timezone.utc),()),
    (datetime(2026,12,21,8,tzinfo=timezone.utc),("2026-12-21",)),
])
def test_uncapped_calendar(fixture,instant,holidays):
    fixture.config=replace(fixture.config,policy=replace(fixture.config.policy,holidays=holidays))
    for n in range(3):
        state=State(fixture.config)
        state.reserve(fixture.tasks[n].id,instant)
        state.accept(state.data["active"]["cycle_id"],f"{n+1:040x}",fixture.tasks[n].id,state.local_date(instant),instant)
    assert state.decide(instant,fixture.tasks,Controls(fixture.config.state_dir).read()).status==Status.READY


@pytest.mark.parametrize("mode,status,outcome",[
    ("5h",Status.WAITING_5H_RESET,"QUOTA_5H"),
    ("weekly",Status.WAITING_WEEKLY_RESET,"QUOTA_WEEKLY"),
    ("both",Status.WAITING_BOTH_RESETS,"QUOTA_BOTH"),
    ("unknown",Status.WAITING_UNKNOWN_LIMIT,"QUOTA_UNKNOWN"),
    ("transient",Status.WAITING_TRANSIENT_ERROR,"AGENT_ERROR"),
    ("auth",Status.BLOCKED_AUTH_OR_CONFIG,"BLOCKED"),
    ("agent-fail",Status.WAITING_TRANSIENT_ERROR,"AGENT_ERROR"),
    ("test-fail",Status.WAITING_TRANSIENT_ERROR,"VERIFICATION_FAILED"),
    ("baseline-fail",Status.WAITING_TRANSIENT_ERROR,"BASELINE_FAILED"),
    ("regression",Status.WAITING_TRANSIENT_ERROR,"PERFORMANCE_REGRESSION"),
    ("protected",Status.WAITING_TRANSIENT_ERROR,"INTEGRITY_VIOLATION"),
    ("remove-test",Status.WAITING_TRANSIENT_ERROR,"INTEGRITY_VIOLATION"),
    ("skip-test",Status.WAITING_TRANSIENT_ERROR,"INTEGRITY_VIOLATION"),
    ("noop",Status.WAITING_TRANSIENT_ERROR,"NO_OP"),
])
def test_mock_failures_never_count_or_publish(fixture,mode,status,outcome):
    fixture.set_mode(mode)
    state=fixture.step()
    assert not state.daily_counts()
    assert fixture.remote_tip()==fixture.base
    assert results(fixture)[-1]["outcome"]==outcome
    assert decide(fixture,state).status==status
    before=len(results(fixture))
    fixture.step()
    assert len(results(fixture))==before


def test_independent_resets_and_unknown_backoff(fixture):
    state=State(fixture.config)
    now=fixture.clock.now()
    five=now+timedelta(hours=4)
    weekly=now+timedelta(days=7)
    state.limit(("5h","weekly"),{"5h":five,"weekly":weekly},"mock limit",now)
    assert decide(fixture).wake_at==weekly
    fixture.clock.sleep(4*3600)
    assert decide(fixture).status==Status.WAITING_WEEKLY_RESET
    fixture.clock.sleep(7*86400)
    assert decide(fixture).status==Status.READY
    state=State(fixture.config)
    for attempt in range(1,7):
        now=fixture.clock.now()
        state.limit(("unknown",),{},"mock unknown",now)
        when=decide(fixture).wake_at
        assert when-now==timedelta(seconds=min(43200,3600*2**(attempt-1)))
        fixture.clock.sleep((when-now).total_seconds())
    assert decide(fixture).status==Status.READY
    state.model_completed(fixture.clock.now())
    assert not State(fixture.config).data["usage"]


def test_midnight_identity_duplicate_and_recovery(fixture):
    state=State(fixture.config)
    now=datetime(2026,12,21,20,59,tzinfo=timezone.utc)
    active=state.reserve("task-1",now)
    assert state.decide(now,fixture.tasks,Controls(fixture.config.state_dir).read()).status==Status.RUNNING
    state.advance(Status.VERIFYING)
    assert decide(fixture).status==Status.VERIFYING
    candidate="b"*40
    state.pending_publication(candidate,fixture.base,fixture.root,{"mock":True},now)
    assert decide(fixture).status==Status.PUBLISHING
    later=now+timedelta(minutes=5)
    state=State(fixture.config)
    state.interrupted(later)
    assert state.data["pending"]["candidate_commit"]==candidate
    assert state.accept(active["cycle_id"],candidate,"task-1",active["local_start_date"],later)
    assert not state.accept(active["cycle_id"],candidate,"task-1",active["local_start_date"],later)
    assert state.daily_counts()=={"2026-12-21":1}
    with pytest.raises(JournalConflict):
        state.accept("duplicate",candidate,"task-1","2026-12-22",later)


def test_pending_retry_and_remote_acceptance(fixture):
    class FailedPublication(Repository):
        def publish(self, cycle, pending):
            result=cycle.run([sys.executable,"-c","raise SystemExit(1)"],cwd=self.config.mirror,
                             phase="publication",label="mock-push-failure")
            assert result["status"]=="NONZERO"
            return "FAILED",None
    state=fixture.step(FailedPublication(fixture.config))
    assert state.data["pending"] and not state.daily_counts()
    assert fixture.remote_tip()==fixture.base
    assert results(fixture)[-1]["outcome"]=="PUBLISH_FAILED"
    fixture.clock.sleep(301)
    state=fixture.step()
    assert state.daily_counts()=={"2026-12-21":1}
    assert state.data["pending"] is None
    assert len(results(fixture))==2
    assert fixture.remote_tip()==next(iter(state.data["accepted"].values()))["commit"]


def test_merge_mode_waits_and_counts_original_day(tmp_path):
    fixture=Fixture(tmp_path/"merge",mode="merge")
    state=fixture.step()
    pending=state.data["pending"]
    assert pending["staged"] and not state.daily_counts()
    assert fixture.remote_tip()==fixture.base
    staging=f"refs/heads/{fixture.config.staging_prefix}/{pending['cycle_id']}"
    assert git(fixture.remote,"rev-parse",staging)==pending["candidate_commit"]
    # A disposable remote models a maintainer-approved ancestry-preserving merge.
    git(fixture.remote,"update-ref","refs/heads/main",pending["candidate_commit"],fixture.base)
    fixture.clock.sleep(86400)
    state=fixture.step()
    assert state.daily_counts()=={"2026-12-21":1}
    assert results(fixture)[-1]["summary"]["engineering_cycle_id"]==pending["cycle_id"]


def test_crash_after_remote_confirmation_replays_once(fixture,monkeypatch):
    original=State.accept
    def crash(*_args,**_kwargs):
        raise RuntimeError("synthetic controller loss after durable PASS")
    monkeypatch.setattr(State,"accept",crash)
    with pytest.raises(RuntimeError,match="synthetic controller loss"):
        fixture.step()
    assert fixture.remote_tip()!=fixture.base
    assert State(fixture.config).data["pending"]
    monkeypatch.setattr(State,"accept",original)
    scheduler=fixture.scheduler()
    with scheduler.lock:
        scheduler.recover()
        scheduler.recover()
    assert scheduler.state.daily_counts()=={"2026-12-21":1}


def test_dirty_maintainer_pause_stop_lock(fixture):
    controls=Controls(fixture.config.state_dir)
    controls.command("pause")
    assert fixture.step().data["status"]==Status.PAUSED and not results(fixture)
    controls.command("stop")
    assert fixture.step().data["status"]==Status.STOPPED and not results(fixture)
    controls.command("resume")
    lock=FileLock(fixture.config.state_dir/"daemon.lock")
    with lock:
        with pytest.raises(RuntimeError,match="exclusive"):
            fixture.step()
    (fixture.maintainer/"dirty.txt").write_text("maintainer work")
    assert fixture.step().data["status"]==Status.BLOCKED_REPOSITORY
    assert (fixture.maintainer/"dirty.txt").read_text()=="maintainer work"
    assert fixture.remote_tip()==fixture.base


def test_repeated_failures_and_operator_ci(fixture):
    state=State(fixture.config)
    for _ in range(fixture.config.policy.max_task_failures):
        state.reserve("task-1",fixture.clock.now())
        state.fail("task-1",fixture.clock.now())
    assert decide(fixture).status==Status.BLOCKED_REPEATED_FAILURE
    controls=Controls(fixture.config.state_dir)
    controls.command("resume",retry_blocked=True)
    state.apply_operator_messages(controls.read(),fixture.clock.now())
    fixture.clock.sleep(3600)
    assert decide(fixture,state).status==Status.READY
    state.apply_operator_messages({"ci_failure":{"commit":fixture.base}},fixture.clock.now())
    assert decide(fixture,state).status==Status.BLOCKED_REPOSITORY


def test_auth_error_classification_and_authoritative_events(tmp_path):
    assert classify_error("weekly usage limit reset at 2026-12-28T08:00:00Z").kinds==("weekly",)
    assert classify_error("5-hour usage limit; retry tomorrow").resets=={}
    assert classify_error("both 5-hour usage limit reset at 2026-12-21T12:00:00Z; weekly usage limit reset at 2026-12-28T08:00:00Z").outcome=="QUOTA_BOTH"
    assert classify_error("401 authentication required").outcome=="AUTH_OR_CONFIG"
    assert classify_error("429 rate limit").outcome=="TRANSIENT"
    (tmp_path/"stderr").write_text("")
    (tmp_path/"events").write_text(json.dumps({"event":{"type":"item.completed","text":"weekly usage limit"}})+"\n"+
                                   json.dumps({"event":{"type":"turn.completed"}})+"\n")
    assert classify_result({"status":"PASS","stderr":"stderr","agent_events":"events"},tmp_path).outcome=="PASS"


def test_trusted_install_and_launchd_render(fixture):
    manifest=verify_trusted(fixture.config)
    assert manifest["commit"]==fixture.base
    plist=fixture.root/"service.plist"
    render_launchd(fixture.config,fixture.root/"config.toml",plist)
    data=plistlib.loads(plist.read_bytes())
    assert data["ProgramArguments"][-1]=="run"
    assert data["WorkingDirectory"]==str(fixture.config.trusted)
    assert data["KeepAlive"]=={"SuccessfulExit":False}


def test_disabled_publication_holds_verified_commit(tmp_path):
    fixture=Fixture(tmp_path/"disabled",enabled=False)
    state=fixture.step()
    assert state.data["pending"] and not state.daily_counts()
    assert fixture.remote_tip()==fixture.base
    assert decide(fixture).status==Status.BLOCKED_AUTH_OR_CONFIG


def test_weekend_sequential_mock_upgrades(fixture):
    fixture.clock.current=datetime(2026,12,19,8,tzinfo=timezone.utc)
    for _ in range(3):
        state=fixture.step()
    assert state.daily_counts()=={"2026-12-19":3}
    assert decide(fixture,state).status==Status.READY


def test_remote_advance_preserves_pending_without_count(fixture):
    class FailedPublication(Repository):
        def publish(self, cycle, pending):
            return "FAILED",None
    state=fixture.step(FailedPublication(fixture.config))
    pending=state.data["pending"]
    # A separate maintainer-created remote commit makes the isolated candidate stale.
    other=fixture.root/"other"
    git(fixture.root,"clone",fixture.remote,other)
    (other/"src/value.rs").write_text("pub fn other() -> i32 { 7 }\n")
    git(other,"add","src/value.rs")
    git(other,"commit","-m","Independent remote upgrade")
    git(other,"push","origin","main")
    fixture.clock.sleep(301)
    state=fixture.step()
    assert state.data["status"]==Status.BLOCKED_REPOSITORY
    assert state.data["pending"]["candidate_commit"]==pending["candidate_commit"]
    assert not state.daily_counts()


def test_timeout_and_unresolved_process_block(fixture,monkeypatch):
    from threading import Event
    fixture.set_mode("timeout")
    scheduler=fixture.scheduler()
    with scheduler.store.begin("mock-timeout",branch="main",base_commit=fixture.base) as cycle:
        result=scheduler.agent.develop(cycle,fixture.maintainer,"mock timeout",timeout=0.2,cancel=Event())
        assert result.outcome=="TIMEOUT"
        cycle.finish("TIMEOUT",{"mock":True})
    state=State(fixture.config)
    active=state.reserve("task-1",fixture.clock.now())
    cycle=scheduler.store.begin("mock-orphan",branch="main",base_commit=fixture.base,cycle_id=active["cycle_id"])
    cycle.commands.append("mock:start",cycle.id,"command_started",{"command_id":"mock"})
    cycle.event("command_spawned",{"command_id":"mock","pid":12345})
    cycle.lock.release()
    monkeypatch.setattr("scripts.autonomous.scheduler.process_group_alive",lambda pid: pid==12345)
    scheduler.recover()
    assert scheduler.state.data["status"]==Status.BLOCKED_REPOSITORY
    scheduler.controls.command("resume",retry_blocked=True)
    assert scheduler.step().status==Status.BLOCKED_REPOSITORY


def test_subprocess_tree_timeout(tmp_path):
    marker=tmp_path/"orphan-marker"
    code=f"import time; from pathlib import Path; time.sleep(2); Path({str(marker)!r}).touch()"
    parent=f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{code!r}]); print('child started',flush=True); time.sleep(30)"
    store=Store(tmp_path/"logs")
    with store.begin("process-tree-timeout",branch="main",base_commit="a"*40) as cycle:
        result=cycle.run([sys.executable,"-c",parent],cwd=tmp_path,timeout=0.6)
        assert result["status"]=="TIMEOUT"
        assert "child started" in (cycle.path/result["stdout"]).read_text(encoding="utf-8")
        cycle.finish("TIMEOUT",{})
    time.sleep(2.1)
    assert not marker.exists()


def test_reviewed_history_seed_idempotence(fixture):
    config=replace(fixture.config,automation_root=fixture.root/"seed-controller")
    history=Ledger(config.trusted/"logs"/"compatibility_history.jsonl",fixture.root/"source.lock")
    original=history.append("reference","stage3","compatibility_snapshot",{"snapshot":{},"evidence_date":"2026-12-21"})
    store=Store(config.logs)
    seed_reference_history(config,store)
    store.ledger("compatibility").append("feature","new","feature_scenarios",{"mock":True})
    seed_reference_history(config,store)
    assert len(store.ledger("compatibility").read())==2
    assert store.ledger("compatibility").read()[0]==original
    history.append("changed","stage3","compatibility_snapshot",{"snapshot":{}})
    with pytest.raises(IntegrityError,match="reviewed prefix"):
        seed_reference_history(config,store)


def test_ambiguous_push_is_counted_only_after_reconciliation(fixture):
    class AmbiguousPublication(Repository):
        def publish(self,cycle,pending):
            outcome,commit=super().publish(cycle,pending)
            assert outcome=="ACCEPTED"
            cycle.run([sys.executable,"-c","raise SystemExit(1)"],cwd=self.config.mirror,
                      phase="publication",label="mock-ambiguous-push-result")
            return "AMBIGUOUS_ACCEPTED",commit
    state=fixture.step(AmbiguousPublication(fixture.config))
    assert fixture.remote_tip()!=fixture.base and not state.daily_counts()
    assert results(fixture)[-1]["outcome"]=="PUBLISH_FAILED"
    assert fixture.step().daily_counts()=={"2026-12-21":1}


def test_exact_registered_oracle_cases():
    from scripts.autonomous.verify import validate_task_cases, VerificationFailed
    task=Task("exact","Exact operation",("required",),("src/lib.rs",),("neg.scalar","neg.ieee"))
    rows={name:{"api_id":name,"status":"PASS","backend":"cpu","dtype":"float32","atol":0,"rtol":0}
          for name in task.differential_prefixes}
    validate_task_cases(task,rows,{})
    with pytest.raises(VerificationFailed,match="zero numerical tolerance"):
        validate_task_cases(task,{**rows,"neg.scalar":{**rows["neg.scalar"],"atol":0.1}},{})
    with pytest.raises(VerificationFailed,match="zero numerical tolerance"):
        validate_task_cases(task,{**rows,"neg.scalar":{**rows["neg.scalar"],"status":"KNOWN_DIFFERENCE"}},{})
    with pytest.raises(VerificationFailed,match="not exercised"):
        validate_task_cases(task,{"neg.scalar":rows["neg.scalar"]},{})
    with pytest.raises(VerificationFailed,match="duplicate"):
        validate_task_cases(task,rows,rows)


def test_model_start_gate_requires_durable_process_record(tmp_path,monkeypatch):
    marker=tmp_path/"model-started"
    store=Store(tmp_path/"logs")
    with store.begin("model-start-gate",branch="main",base_commit="a"*40) as cycle:
        original=cycle.event
        def failed_event(kind,*args,**kwargs):
            if kind=="command_spawned":
                raise OSError("synthetic journal unavailability")
            return original(kind,*args,**kwargs)
        monkeypatch.setattr(cycle,"event",failed_event)
        result=cycle.run([sys.executable,"-c",f"from pathlib import Path; Path({str(marker)!r}).touch()"],
                         cwd=tmp_path,agent=True,timeout=3)
        assert result["status"]=="SPAWN_ERROR"
        assert not marker.exists()
        cycle.finish("BLOCKED",{"mock":True})
