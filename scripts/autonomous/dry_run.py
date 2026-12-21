"""Offline simulated-clock exercises using disposable local Git repositories."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from .codex_client import CodexClient
from .config import Config, Policy, Task
from .repository import Repository
from .scheduler import Scheduler
from .verify import Verification, VerificationFailed


class SimulatedClock:
    def __init__(self, now=None):
        self.current = now or datetime(2026, 12, 21, 8, tzinfo=timezone.utc)

    def now(self):
        return self.current

    def sleep(self, seconds):
        self.current += timedelta(seconds=seconds)


IDENTITY = {"GIT_AUTHOR_NAME":"Rustorch Mock", "GIT_AUTHOR_EMAIL":"mock@localhost",
            "GIT_COMMITTER_NAME":"Rustorch Mock", "GIT_COMMITTER_EMAIL":"mock@localhost",
            "GIT_CONFIG_COUNT":"1", "GIT_CONFIG_KEY_0":"commit.gpgsign", "GIT_CONFIG_VALUE_0":"false"}


def git(root, *args):
    result = subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", *map(str,args)],
                            check=True, capture_output=True, text=True, env={**os.environ, **IDENTITY})
    return result.stdout.strip()


class MockVerifier:
    def __init__(self, response):
        self.response = response

    def verify(self, cycle, workspace, task, *, phase, **kwargs):
        mode = json.loads(self.response.read_text(encoding="utf-8"))["mode"]
        is_candidate = phase == "candidate"
        command = [sys.executable, "-c", "import sys; print('MOCK verification only'); sys.exit(" +
                   str(int((is_candidate and mode == "test-fail") or (not is_candidate and mode == "baseline-fail"))) + ")"]
        result = cycle.run(command, cwd=workspace.path, phase=phase, label="mock-verification", timeout=10)
        if result["status"] != "PASS":
            raise VerificationFailed("Mock required gate failed")
        cases = {}
        if is_candidate:
            cases[task.id] = {"test_id":task.id,"api_id":task.id,"status":"PASS",
                              "backend":"mock","dtype":"mock","atol":0,"rtol":0}
        return Verification({"mock"},cases,{},Path(),Path(),Path(),
                            {"native_test_count":1,"differential_count":len(cases),"mock":True})

    def compare(self, cycle, baseline, candidate):
        from .verify import PerformanceRegression
        if json.loads(self.response.read_text(encoding="utf-8"))["mode"] == "regression":
            raise PerformanceRegression({"review_alerts":1})
        return {"review_alerts":0}


class Fixture:
    def __init__(self, root, *, mode="direct", enabled=True, holidays=()):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.remote = self.root/"remote.git"
        self.maintainer = self.root/"maintainer"
        self.maintainer.mkdir()
        git(self.root, "init", "--bare", "--initial-branch=main", self.remote)
        git(self.maintainer, "init", "--initial-branch=main")
        for name, content in {
            "src/value.rs":"pub fn baseline() -> i32 { 0 }\n",
            "tests/test_baseline.py":"def test_base():\n    assert True\n",
            "scripts/prompts/autonomous_cycle.md":"Mock task, offline fixture only.\n",
            ".gitignore":"__pycache__/\n",
            ".gitattributes":"* text=auto eol=lf\n",
        }.items():
            path=self.maintainer/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(content, encoding="utf-8", newline="\n")
        git(self.maintainer,"add",".")
        git(self.maintainer,"commit","-m","Fixture checkpoint")
        git(self.maintainer,"remote","add","origin",self.remote.as_posix())
        git(self.maintainer,"push","-u","origin","main")
        self.base=git(self.maintainer,"rev-parse","HEAD")
        self.config=Config(self.maintainer,self.root/"controller",self.remote.as_posix(),"main",self.base,
                           Path(sys.executable),Path(sys.executable),Path(sys.executable),enabled,mode,
                           direct_branch_approved=True,mock=True,min_free_bytes=1,
                           policy=Policy(holidays=tuple(holidays),cycle_timeout_seconds=120,command_timeout_seconds=30,
                                         publication_poll_seconds=30))
        self.tasks=[Task(f"task-{n}",f"Mock engineering upgrade {n}",("Simulated verification only",),
                         ("src/value.rs",f"tests/test_task_{n}.py"),(f"task-{n}",),
                         reference_apis=(f"mock.task{n}",)) for n in range(1,5)]
        self.response=self.root/"response.json"
        self.set_mode("success")
        self.clock=SimulatedClock()
        # Mock trust still uses the actual Git-reviewed snapshot.
        from .trust import prepare_trusted
        prepare_trusted(self.config)

    def set_mode(self, mode):
        self.response.write_text(json.dumps({"mode":mode}))

    def scheduler(self, repository=None):
        return Scheduler(self.config,self.tasks,clock=self.clock,repository=repository,
            agent=CodexClient(self.config,mock_command=[sys.executable,Path(__file__).with_name("mock_codex.py"),self.response]),
            verifier=MockVerifier(self.response))

    def step(self, repository=None):
        with patch.dict(os.environ, IDENTITY):
            scheduler=self.scheduler(repository)
            scheduler.run(once=True)
        results = [row["data"] for row in scheduler.store.ledger("cycles").read()
                   if row["kind"] == "cycle_result"]
        if results:
            last = results[-1]
            print(json.dumps({"mock_cycle_outcome": last["outcome"],
                              "reason": last["summary"].get("reason"),
                              "evidence_path": last["evidence_path"]}, ensure_ascii=False))
            journal = scheduler.store.root / last["evidence_path"] / "commands.jsonl"
            if journal.is_file():
                for line in journal.read_text(encoding="utf-8").splitlines():
                    entry = json.loads(line)
                    if entry["kind"] == "command_finished" and entry["data"]["status"] != "PASS":
                        data = entry["data"]
                        directory = journal.parent
                        for stream in ("stdout", "stderr"):
                            path = directory / data[stream]
                            if path.is_file():
                                print(data["label"], stream, path.read_text(encoding="utf-8")[-2000:])
        return scheduler.state

    def remote_tip(self):
        return git(self.remote,"rev-parse","refs/heads/main")


def run_dry(output):
    fixture=Fixture(output)
    fixture.step()
    fixture.step()
    weekday=fixture.step()
    fixture.clock.sleep(24*3600)
    after=fixture.step()
    result={"mock_only":True,"weekday_state":weekday.data["status"],
            "weekday_counts":weekday.daily_counts(),"after_restart_counts":after.daily_counts(),
            "maintainer_unchanged":git(fixture.maintainer,"rev-parse","HEAD")==fixture.base
                                   and not git(fixture.maintainer,"status","--porcelain"),
            "remote":str(fixture.remote),"evidence":str(fixture.config.logs)}
    (fixture.root/"dry-run-result.json").write_text(json.dumps(result,indent=2)+"\n")
    if weekday.data["status"]!="WEEKDAY_TARGET_COMPLETE" or len(after.data["accepted"])!=3 or not result["maintainer_unchanged"]:
        raise RuntimeError(f"Mock dry run failed: {result}")
    return result
