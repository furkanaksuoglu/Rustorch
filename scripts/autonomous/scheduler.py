"""Persistent sequential scheduler. No production activation occurs on import."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

from .codex_client import CodexClient
from .config import Config, load_tasks, SHA
from .ledger import FileLock, IntegrityError, Ledger, atomic_bytes
from .repository import Repository, RepositoryBlocked, CommandFailed
from .reporting import Calendar, generate_daily, update_readme, START, END
from .state import Controls, State, Status, utc
from .telemetry import Store, StoragePolicy, StorageBlocked, LoggingFailure, Redactor, process_group_alive
from .trust import verify_trusted, seed_reference_history
from .verify import Verifier, VerificationFailed, PerformanceRegression


class RealClock:
    def now(self):
        return datetime.now(timezone.utc)

    def sleep(self, seconds):
        time.sleep(seconds)


class Scheduler:
    """One controller owns the state, worktrees, verification, and publication."""

    def __init__(self, config, tasks, *, clock=None, repository=None,
                 agent=None, verifier=None, trust_check=None):
        self.config = config
        self.tasks = list(tasks)
        self.clock = clock or RealClock()
        self.store = Store(config.logs, timezone_name=config.policy.timezone,
                           policy=StoragePolicy(min_free_bytes=config.min_free_bytes,
                              max_cycle_bytes=config.max_cycle_bytes,
                              alert_runtime_bytes=config.alert_runtime_bytes))
        self.controls = Controls(config.state_dir)
        self.lock = FileLock(config.state_dir / "daemon.lock")
        self.repo = repository or Repository(config)
        self.agent = agent or CodexClient(config)
        self.verifier = verifier or Verifier(config)
        self.trust_check = trust_check or (lambda: verify_trusted(config))
        self.stop_event = threading.Event()
        self.state = None

    def recover(self):
        self.trust_check()
        repaired = self.store.recover()
        seed_reference_history(self.config,self.store)
        self.state = State(self.config)
        self.state.reconcile_accepted(self.store.ledger("cycles").read(), self.clock.now())
        self.state.interrupted(self.clock.now())
        self._check_orphans()
        self.state.save()
        return repaired

    def _check_orphans(self):
        for path, metadata in self.store.cycles():
            result_path = path/"result.json"
            if not result_path.exists() or json.loads(result_path.read_text(encoding="utf-8"))["outcome"] != "INTERRUPTED":
                continue
            cycle_id = metadata["cycle_id"]
            commands = Ledger(path/"commands.jsonl",self.store.locks/f"{cycle_id}-commands.lock").read()
            finished = {row["data"]["command_id"] for row in commands if row["kind"]=="command_finished"}
            events = Ledger(path/"scheduler.jsonl",self.store.locks/f"{cycle_id}-events.lock").read()
            for event in events:
                if event["kind"]=="command_spawned" and event["data"]["command_id"] not in finished:
                    pid = event["data"]["pid"]
                    if process_group_alive(pid):
                        self.state.block(Status.BLOCKED_REPOSITORY,f"Unresolved prior process group {pid}; verify termination before retry")
                        return

    def _operator(self):
        controls = self.controls.read()
        if controls["retry_blocked"] or controls["manual_resets"] or controls["ci_failure"]:
            if controls["ci_failure"]:
                failure = controls["ci_failure"]
                self.store.incident("operator", "ci_failure", failure,
                    event_id=f"ci-failure:{failure['commit']}:{failure['reported_utc']}", severity="ERROR")
            self.state.apply_operator_messages(controls, self.clock.now())
            self.controls.acknowledge_messages(controls)
        return self.controls.read()

    def _watch_stop(self, done):
        while not done.wait(0.25):
            try:
                if self.controls.read()["stopped"]:
                    self.stop_event.set()
                    return
            except Exception:
                # Fail closed if a control message becomes unreadable.
                self.stop_event.set()
                return

    def _finish_failure(self, cycle, task, outcome, error, *, infrastructure=False, sticky=None):
        if cycle._finished:
            raise IntegrityError("Failure after sealed evidence; restart reconciliation required")
        message = cycle.redactor().text(str(error))[:12000]
        cycle.event("failure_observed", {"outcome":outcome,"message":message}, severity="ERROR")
        if sticky:
            self.state.block(sticky, message, clear_active=not bool(self.state.data["pending"]))
        elif self.state.data["pending"]:
            self.state.publication_wait(self.clock.now(), failed=True)
        elif outcome == "INTERRUPTED":
            self.state.interrupted(self.clock.now())
        else:
            self.state.fail(task.id, self.clock.now(), infrastructure=infrastructure)
        cycle.finish(outcome, {"reason":message,"task_id":task.id,"publication_confirmed":False,
                                 "pending_publication":bool(self.state.data["pending"])})

    def _prompt(self, task, cycle, baseline, base):
        root = self.config.trusted
        template = (root / "scripts/prompts/autonomous_cycle.md").read_text(encoding="utf-8")
        criteria = "\n".join(f"- {item}" for item in task.acceptance)
        return (template + f"\n\nTask ID: {task.id}\nTitle: {task.title}\n"
                f"Base commit: {base}\nCycle ID: {cycle.id}\n"
                f"Allowed paths: {', '.join(task.allowed_paths)}\n"
                f"Registered differential prefixes: {', '.join(task.differential_prefixes)}\n"
                f"Acceptance criteria:\n{criteria}\n"
                f"Trusted baseline passed: {baseline.evidence.get('native_test_count', 'recorded')} native tests, "
                f"{baseline.evidence.get('differential_count', 'recorded')} differential cases.\n"
                "Existing tests must stay intact; add separate registered test files. "
                "The controller owns the actual independent verification and publication.\n")

    def _feature_evidence(self, cycle, task, verification, base, commit):
        cases = []
        for row in verification.cases.values():
            if any(row["api_id"] == prefix or row["api_id"].startswith(prefix + ".")
                   for prefix in task.differential_prefixes):
                cases.append({"test_id":row["test_id"],"api_id":row["api_id"],
                              "backend":row.get("backend"),"dtype":row.get("dtype"),
                              "atol":row.get("atol"),"rtol":row.get("rtol"),
                              "status":row["status"]})
        data = {"task_id":task.id,"reference_version":"2.9.1","reference_apis":list(task.reference_apis),
                "candidate_members":list(task.candidate_members),"base_commit":base,
                "candidate_commit":commit,"case_records":cases,"scope":"PARTIAL tested scenarios",
                "forward_status":"PARTIAL","backward_status":"UNVERIFIED",
                "evidence_date":cycle.metadata["local_start_date"],
                "publication_confirmed":False,"full_api_denominator_unchanged":True}
        self.store.ledger("compatibility").append(f"{cycle.id}:feature-scenarios",cycle.id,
            "feature_scenarios",cycle.redactor().value(data))

    def _publish(self, cycle, task, pending):
        outcome, commit = self.repo.publish(cycle, pending)
        summary = {**pending["verification"], "engineering_cycle_id":pending["cycle_id"],
                   "engineering_local_start_date":pending["local_start_date"],
                   "candidate_commit":pending["candidate_commit"],"publication_confirmed":False,
                   "publication_status":outcome}
        if outcome == "ACCEPTED":
            summary.update(publication_confirmed=True,accepted_commit=commit)
            if self.config.require_github_ci:
                if not self.repo.last_publication_proof:
                    raise IntegrityError("GitHub acceptance lacks exact remote CI proof")
                summary.update(self.repo.last_publication_proof)
            # Append the accepted proof before incrementing state. Recovery
            # replays the exact journal event if a crash intervenes.
            result = cycle.finish("PASS", summary)
            self.state.accept(pending["cycle_id"], commit, task.id, pending["local_start_date"],
                              self.clock.now())
            if pending["local_start_date"] != self.state.local_date(self.clock.now()):
                generate_daily(self.store,pending["local_start_date"],Calendar(holidays=self.config.policy.holidays))
            return result
        if outcome == "DISABLED":
            self.state.publication_wait(self.clock.now())
            return cycle.finish("BLOCKED", summary)
        if outcome in ("WAITING_MERGE","WAITING_CI"):
            elapsed=(utc(self.clock.now())-utc(pending["verified_utc"])).total_seconds()
            if elapsed>=self.config.policy.publication_timeout_seconds:
                self.state.block(Status.BLOCKED_REPOSITORY,"Publication wait exceeded reviewed time budget",clear_active=False)
                return cycle.finish("BLOCKED",{**summary,"reason":"Publication wait exceeded reviewed time budget"})
            self.state.data["pending"]["staged"] = True
            self.state.publication_wait(self.clock.now())
            return cycle.finish("NO_OP", summary)
        self.state.publication_wait(self.clock.now(), failed=True)
        if outcome == "AMBIGUOUS_ACCEPTED":
            # The push returned nonzero. Preserve that command and confirm in
            # a separate later journal event before counting it.
            self.state.data["pending"]["retry_at"] = utc(self.clock.now()).isoformat()
            self.state.save()
        return cycle.finish("PUBLISH_FAILED", summary)

    def _reconcile_pending(self, task):
        self.repo.cancel = self.stop_event
        self.repo.deadline = time.monotonic() + self.config.policy.command_timeout_seconds
        pending = dict(self.state.data["pending"])
        with self.store.begin(task.id, branch=self.config.branch, base_commit=pending["base_commit"],
                              kind="autonomous", now=self.clock.now(),
                              scheduler_decision="pending publication reconciliation") as cycle:
            cycle.event("publication_reservation", pending)
            try:
                self.trust_check()
                return self._publish(cycle, task, pending)
            except (RepositoryBlocked, IntegrityError) as error:
                self._finish_failure(cycle, task, "BLOCKED", error, sticky=Status.BLOCKED_REPOSITORY)
            except (CommandFailed, OSError, StorageBlocked, LoggingFailure) as error:
                self._finish_failure(cycle, task, "PUBLISH_FAILED", error, infrastructure=True)

    def _develop(self, task):
        reservation = self.state.reserve(task.id, self.clock.now())
        deadline = time.monotonic() + self.config.policy.cycle_timeout_seconds
        self.repo.deadline = deadline
        self.repo.cancel = self.stop_event
        done = threading.Event()
        watcher = threading.Thread(target=self._watch_stop, args=(done,), daemon=True)
        watcher.start()
        workspace = None
        verified_candidate = False
        try:
            with self.store.begin(task.id, branch=self.config.branch, base_commit=None,
                    cycle_id=reservation["cycle_id"], now=utc(reservation["started_utc"]),
                    kind="autonomous", scheduler_decision="reserved eligible engineering task",
                    tool_versions={"model":"gpt-6.2-sol","reasoning_effort":"high",
                                   "reference_torch":"2.9.1"}) as cycle:
                try:
                    self.trust_check()
                    base = self.repo.fetch_base(cycle)
                    for accepted in self.state.data["accepted"].values():
                        result, ancestor = self.repo.git(cycle, ["merge-base", accepted["commit"], base],
                            cwd=self.config.mirror, label="accepted-upgrade-ancestry", check=False)
                        if result["status"] != "PASS" or ancestor.strip() != accepted["commit"]:
                            raise RepositoryBlocked("Remote target lost a counted accepted upgrade")
                    cycle.bind_base(base)
                    workspace = self.repo.create_workspace(cycle, base)
                    self.state.advance(Status.RUNNING, base_commit=base, worktree=str(workspace.path))
                    cycle.event("registered_task", {"task_id":task.id,"title":task.title,
                        "acceptance":list(task.acceptance),"allowed_paths":list(task.allowed_paths),
                        "reference_apis":list(task.reference_apis),"reference_version":"2.9.1"})
                    try:
                        baseline = self.verifier.verify(cycle, workspace, task, phase="baseline",
                            deadline=deadline, cancel=self.stop_event)
                    except VerificationFailed as error:
                        self._finish_failure(cycle, task, "BASELINE_FAILED", error, infrastructure=True)
                        return
                    try:
                        versions = self.agent.inspect(cycle, workspace.path)
                    except (ValueError, CommandFailed) as error:
                        self._finish_failure(cycle, task, "BLOCKED", error,
                                             sticky=Status.BLOCKED_AUTH_OR_CONFIG)
                        return
                    cycle.event("validated_codex_configuration", versions)
                    remaining = deadline-time.monotonic()
                    if self.stop_event.is_set() or remaining <= 0:
                        self._finish_failure(cycle,task,"INTERRUPTED" if self.stop_event.is_set() else "TIMEOUT",
                                             "Cycle stopped before model invocation",infrastructure=True)
                        return
                    self.state.advance(Status.RUNNING, agent_started=True)
                    agent_result = self.agent.develop(cycle, workspace.path,
                        self._prompt(task,cycle,baseline,base), timeout=remaining, cancel=self.stop_event)
                    if agent_result.kinds:
                        self.state.limit(agent_result.kinds,agent_result.resets or {},
                                         cycle.redactor().text(agent_result.message), self.clock.now())
                        resets = {kind:stamp for kind,stamp in self.state.data["last_limit_event"]["resets"].items()}
                        cycle.finish(agent_result.outcome, {"reset_at":resets or "unknown",
                            "limit_types":list(agent_result.kinds),"message":agent_result.message,
                            "publication_confirmed":False})
                        return
                    if agent_result.outcome == "AUTH_OR_CONFIG":
                        self._finish_failure(cycle,task,"BLOCKED",agent_result.message,
                                             sticky=Status.BLOCKED_AUTH_OR_CONFIG)
                        return
                    if agent_result.outcome != "PASS":
                        outcome = agent_result.outcome if agent_result.outcome in ("TIMEOUT","INTERRUPTED") else "AGENT_ERROR"
                        self._finish_failure(cycle,task,outcome,agent_result.message,
                            infrastructure=agent_result.outcome in ("TRANSIENT","INFRASTRUCTURE","TIMEOUT"))
                        return
                    self.state.model_completed(self.clock.now())
                    self.trust_check()
                    if not self.repo.changes(cycle,workspace,task):
                        self.state.fail(task.id,self.clock.now())
                        cycle.finish("NO_OP",{"reason":"no substantive production change with new tests"})
                        return
                    fingerprint=self.repo.candidate_fingerprint(workspace)
                    self.state.advance(Status.VERIFYING,candidate_fingerprint=fingerprint)
                    candidate=self.verifier.verify(cycle,workspace,task,phase="candidate",deadline=deadline,
                        cancel=self.stop_event,baseline=baseline,fingerprint=fingerprint)
                    self.trust_check()
                    if not self.repo.changes(cycle,workspace,task) or self.repo.candidate_fingerprint(workspace)!=fingerprint:
                        raise IntegrityError("Candidate source changed during trusted verification")
                    review=self.verifier.compare(cycle,baseline,candidate)
                    if self.stop_event.is_set():
                        self._finish_failure(cycle,task,"INTERRUPTED","Operator stopped before commit")
                        return
                    if deadline <= time.monotonic():
                        self._finish_failure(cycle,task,"TIMEOUT","Cycle time budget exhausted",infrastructure=True)
                        return
                    commit=self.repo.commit(cycle,workspace,task)
                    summary={"baseline_tests":baseline.evidence,"candidate_tests":candidate.evidence,
                             "implemented_apis":list(task.reference_apis),"benchmark_review_alerts":review["review_alerts"],
                             "candidate_fingerprint":fingerprint,"next_task":"Reevaluate trusted registered queue",
                             "limitations":"Scoped partial official differential evidence; full API denominator unchanged"}
                    if self.config.require_github_ci:
                        from .publication import commit_report
                        commit,report_evidence=commit_report(self.repo,cycle,workspace,task,commit,baseline,candidate,review)
                        summary.update(report_evidence)
                    self.state.pending_publication(commit,base,workspace.path,summary,self.clock.now())
                    verified_candidate=True
                    self._feature_evidence(cycle,task,candidate,base,commit)
                    if deadline<=time.monotonic() or self.stop_event.is_set():
                        self.state.publication_wait(self.clock.now())
                        cycle.finish("BLOCKED",{"reason":"verified commit retained for later publication","candidate_commit":commit})
                        return
                    self._publish(cycle,task,dict(self.state.data["pending"]))
                except PerformanceRegression as error:
                    self._finish_failure(cycle,task,"PERFORMANCE_REGRESSION",error)
                except VerificationFailed as error:
                    self._finish_failure(cycle,task,"VERIFICATION_FAILED",error)
                except IntegrityError as error:
                    self._finish_failure(cycle,task,"INTEGRITY_VIOLATION",error)
                except RepositoryBlocked as error:
                    self._finish_failure(cycle,task,"BLOCKED",error,sticky=Status.BLOCKED_REPOSITORY)
                except CommandFailed as error:
                    self._finish_failure(cycle,task,"PUBLISH_FAILED" if verified_candidate else "BLOCKED",
                        error,infrastructure=True)
                except (OSError,StorageBlocked,LoggingFailure) as error:
                    self._finish_failure(cycle,task,"BLOCKED",error,infrastructure=True)
        finally:
            done.set()
            watcher.join(timeout=1)

    def step(self):
        controls=self._operator()
        self._check_orphans()
        decision=self.state.set_decision(self.state.decide(self.clock.now(),self.tasks,controls),self.clock.now())
        if decision.status==Status.PUBLISHING and decision.wake_at is None:
            task=next((task for task in self.tasks if task.id==decision.task_id),None)
            if task is None:
                self.state.block(Status.BLOCKED_AUTH_OR_CONFIG,"Pending task removed from trusted roadmap")
            else:
                self._reconcile_pending(task)
        elif decision.status==Status.READY:
            task=next(task for task in self.tasks if task.id==decision.task_id)
            self._develop(task)
        if decision.status in (Status.READY,Status.PUBLISHING) and decision.wake_at is None:
            self.state.set_decision(self.state.decide(self.clock.now(),self.tasks,self.controls.read()),self.clock.now())
        return decision

    def run(self, *, once=False, max_steps=None):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("An exclusive scheduler process already owns the controller")
        try:
            self.recover()
            steps=0
            last_date=None
            while not self.stop_event.is_set():
                current=self.clock.now()
                day=self.state.local_date(current)
                if last_date is not None and day!=last_date:
                    generate_daily(self.store,last_date,Calendar(holidays=self.config.policy.holidays))
                last_date=day
                decision=self.step()
                steps+=1
                report=generate_daily(self.store,day,Calendar(holidays=self.config.policy.holidays,
                    schedule_status=self.state.data["status"]))
                dashboard=self.config.automation_root/"README.md"
                if not dashboard.exists():
                    atomic_bytes(dashboard,f"# Rustorch controller\n\n{START}\n{END}\n".encode())
                update_readme(self.store,dashboard,report,project_links=[
                    ("Trusted roadmap",Path(os.path.relpath(self.config.trusted/"PLAN.md",dashboard.parent)).as_posix()),
                    ("Trusted compatibility matrix",Path(os.path.relpath(self.config.trusted/"PARITY_MATRIX.md",dashboard.parent)).as_posix()),
                    ("Cycle history","logs/cycles/index.jsonl")])
                if once or (max_steps is not None and steps>=max_steps) or decision.status==Status.STOPPED:
                    break
                if decision.status in (Status.READY,Status.PUBLISHING) and decision.wake_at is None:
                    # Successful weekend upgrades are sequential. If step
                    # produced a wait, the next decision enforces it.
                    self.clock.sleep(0.25)
                    continue
                wait=self.config.policy.idle_poll_seconds
                if decision.wake_at:
                    wait=min(wait,max(0.25,(decision.wake_at-utc(self.clock.now())).total_seconds()))
                self.clock.sleep(wait)
            if self.stop_event.is_set():
                self.state.data["status"]=Status.STOPPED.value
                self.state.save()
        finally:
            self.lock.release()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path)
    sub=parser.add_subparsers(dest="action",required=True)
    run=sub.add_parser("run")
    run.add_argument("--once",action="store_true")
    sub.add_parser("status")
    sub.add_parser("reconcile")
    sub.add_parser("pause")
    resume=sub.add_parser("resume")
    resume.add_argument("--retry-blocked",action="store_true")
    sub.add_parser("stop")
    reset=sub.add_parser("set-reset")
    reset.add_argument("kind",choices=("5h","weekly","unknown"))
    reset.add_argument("timestamp")
    ci=sub.add_parser("report-ci-failure")
    ci.add_argument("commit")
    ci.add_argument("reason")
    dry=sub.add_parser("dry-run")
    dry.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.action=="dry-run":
        from .dry_run import run_dry
        print(json.dumps(run_dry(args.output),indent=2))
        return
    if args.config is None:
        parser.error("--config is required")
    config=Config.load(args.config)
    controls=Controls(config.state_dir)
    if args.action=="status":
        state=State(config)
        rows=Store(config.logs).ledger("cycles").read()
        latest=next((row["data"] for row in reversed(rows) if row["kind"]=="cycle_result"),None)
        decision=state.decide(datetime.now(timezone.utc),load_tasks(config.trusted/"scripts/autonomous/tasks.toml"),controls.read()) if config.trusted.exists() else None
        print(json.dumps({"state":state.data,"daily_counts":state.daily_counts(),"controls":controls.read(),
                          "latest_cycle":latest,"next_wake_utc":decision.wake_at.isoformat() if decision and decision.wake_at else None},indent=2))
        return
    if args.action in ("pause","stop","resume"):
        print(json.dumps(controls.command(args.action,retry_blocked=getattr(args,"retry_blocked",False)),indent=2))
        return
    if args.action=="set-reset":
        print(json.dumps(controls.command("reset",reset=(args.kind,args.timestamp)),indent=2))
        return
    if args.action=="report-ci-failure":
        if not SHA.fullmatch(args.commit):
            parser.error("An exact affected commit SHA is required")
        print(json.dumps(controls.command("ci-failure",ci_failure={"commit":args.commit,
                    "reason":Redactor().text(args.reason),"reported_utc":datetime.now(timezone.utc).isoformat()}),indent=2))
        return
    if not Path(__file__).resolve().is_relative_to(config.trusted.resolve()):
        parser.error("Run production controller from the reviewed read-only trusted installation")
    verify_trusted(config)
    scheduler=Scheduler(config,load_tasks(config.trusted/"scripts/autonomous/tasks.toml"))
    if args.action=="reconcile":
        if not scheduler.lock.acquire(blocking=False):
            parser.error("Controller is active; reconciliation requires exclusive access")
        try:
            print(json.dumps({"repaired":scheduler.recover(),"daily_counts":scheduler.state.daily_counts()},indent=2))
        finally:
            scheduler.lock.release()
        return
    def stop_handler(*_):
        scheduler.stop_event.set()
    signal.signal(signal.SIGINT,stop_handler)
    signal.signal(signal.SIGTERM,stop_handler)
    scheduler.run(once=args.once)


if __name__=="__main__":
    main()
