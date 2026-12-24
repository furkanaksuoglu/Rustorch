"""Exact CI-gated publication against disposable Git remotes and mocked REST responses."""

from dataclasses import replace
import gzip
import io
import json
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
import zipfile

import pytest

from scripts.autonomous.dry_run import Fixture, git
from scripts.autonomous.github import GithubClient, GithubUnavailable, REQUIRED_JOBS
from scripts.autonomous.repository import Repository
from scripts.autonomous.state import Status, State
from scripts.autonomous.telemetry import Store


class MockGithub:
    def __init__(self,fixture):
        self.fixture=fixture
        self.runs={}
        self.status={}
        self.requests=[]
        self.public=True
        self.approved=False
        self.pr=None
        self.bad_artifacts=False
        self.fail_merge_after=False
        self.strict=True

    def set_status(self,branch,status):
        self.status[branch]=status

    def response(self,data,status=200):
        return status,json.dumps(data).encode()

    def __call__(self,method,path,body,binary):
        self.requests.append((method,path,body))
        uri=urlsplit(path)
        endpoint=uri.path
        if endpoint=="":
            return self.response({"full_name":"mock/Rustorch","private":not self.public,"archived":False,
                                  "disabled":False,"allow_merge_commit":True})
        if endpoint=="/hash-algorithm":
            return self.response({"hash_algorithm":git(self.fixture.remote,"rev-parse","--show-object-format")})
        if endpoint=="/actions/variables/RUSTORCH_CI_APPROVED":
            return self.response({"value":"true"})
        if endpoint.endswith("/protection"):
            return self.response({"required_status_checks":{"strict":self.strict,"contexts":list(REQUIRED_JOBS)},
                 "enforce_admins":{"enabled":True},"allow_force_pushes":{"enabled":False},
                 "allow_deletions":{"enabled":False},"required_linear_history":{"enabled":False},
                 "required_pull_request_reviews":{"require_code_owner_reviews":True,"dismiss_stale_reviews":True}})
        if endpoint.startswith("/branches/"):
            return self.response({"protected":False})
        if endpoint=="/actions/workflows/verify.yml/runs":
            query=parse_qs(uri.query); sha=query["head_sha"][0]; branch=query["branch"][0]
            mode="success" if sha==self.fixture.base and branch=="main" else self.status.get(branch,"pending")
            if mode=="pending":
                return self.response({"workflow_runs":[]})
            key=(sha,branch)
            run=self.runs.setdefault(key,{"id":len(self.runs)+1,"run_attempt":1,"head_sha":sha,
                 "head_branch":branch,"event":"push","status":"completed","conclusion":mode})
            run["conclusion"]=mode
            return self.response({"workflow_runs":[run]})
        if endpoint.endswith("/jobs") and "/attempts/" in endpoint:
            rid=int(endpoint.split("/")[3])
            run=next(row for row in self.runs.values() if row["id"]==rid)
            jobs=[{"id":rid*100+i,"name":name,"head_sha":run["head_sha"],"status":"completed",
                   "conclusion":run["conclusion"]} for i,name in enumerate(REQUIRED_JOBS)]
            return self.response({"total_count":len(jobs),"jobs":jobs})
        if endpoint.startswith("/actions/jobs/") and endpoint.endswith("/logs"):
            return 200,b"mock runner output\nAuthorization: Bearer synthetic-github-secret\n"
        if endpoint.endswith("/artifacts") and endpoint.startswith("/actions/runs/"):
            rid=int(endpoint.split("/")[3])
            values=[{"id":rid*100+i,"name":name+"-attempt-1","size_in_bytes":500,"expired":False,
                     "expires_at":"2026-12-23T00:00:00Z"} for i,name in enumerate(REQUIRED_JOBS.values())]
            if self.bad_artifacts:
                values.pop()
            return self.response({"total_count":len(values),"artifacts":values})
        if endpoint.startswith("/actions/artifacts/") and endpoint.endswith("/zip"):
            aid=int(endpoint.split("/")[3]); name=list(REQUIRED_JOBS.values())[aid%100]
            data=io.BytesIO()
            with zipfile.ZipFile(data,"w") as archive:
                if name=="verification-inventory":
                    archive.writestr("audit.json",json.dumps({"bounded_inventory":"PASS","reference_version":"2.9.1",
                                                             "denominators":{"symbols":508021}}))
                else:
                    archive.writestr("summary.json",json.dumps({"status":"PASS","backend":"cpu","reference_version":"2.9.1",
                                                               "differential_count":1,"test_count":1}))
                    archive.writestr("pytest.xml.gz",gzip.compress(b'<testsuite><testcase name="mock"/></testsuite>'))
                    archive.writestr("parity.jsonl.gz",gzip.compress(json.dumps({"test_id":"mock","status":"PASS",
                        "torch_version":"2.9.1","backend":"cpu","purpose":"native_differential"}).encode()+b"\n"))
            return 200,data.getvalue()
        if endpoint=="/pulls" and method=="GET":
            return self.response([self.pr] if self.pr else [])
        if endpoint=="/pulls" and method=="POST":
            stage=body["head"]
            head=git(self.fixture.remote,"rev-parse",f"refs/heads/{stage}")
            value={"number":17,"state":"open","merged":False,"mergeable":True,"mergeable_state":"blocked",
                   "head":{"ref":stage,"sha":head,"repo":{"full_name":"mock/Rustorch"}},
                   "base":{"ref":"main","sha":self.fixture.base,"repo":{"full_name":"mock/Rustorch"}}}
            self.pr=value
            return self.response(self.pr,201)
        if endpoint=="/pulls/17" and method=="GET":
            self.pr["mergeable_state"]="clean" if self.approved else "blocked"
            return self.response(self.pr)
        if endpoint=="/pulls/17/merge" and method=="PUT":
            assert self.approved and body["sha"]==self.pr["head"]["sha"] and body["merge_method"]=="merge"
            candidate=body["sha"]; base=self.fixture.base
            tree=git(self.fixture.remote,"rev-parse",f"{candidate}^{{tree}}")
            merged=git(self.fixture.remote,"commit-tree",tree,"-p",base,"-p",candidate,"-m","Mock reviewed merge")
            git(self.fixture.remote,"update-ref","refs/heads/main",merged,base)
            self.pr.update(state="closed",merged=True,merge_commit_sha=merged)
            if self.fail_merge_after:
                self.fail_merge_after=False
                raise GithubUnavailable("Mock connection lost after remote merge")
            return self.response({"merged":True,"sha":merged})
        raise AssertionError((method,path,body))


def new_fixture(tmp_path,mode):
    fixture=Fixture(tmp_path/"fixture",mode=mode)
    fixture.config=replace(fixture.config,require_github_ci=True)
    fake=MockGithub(fixture)
    client=GithubClient(fixture.config,transport=fake,slug="mock/Rustorch")
    def step():
        state=fixture.step(Repository(fixture.config,github=client))
        fixture.clock.sleep(901)
        return state
    return fixture,fake,step


def staging(state):
    return "rustorch-candidate/"+state.data["pending"]["cycle_id"]


def cycle_results(fixture):
    return [r["data"] for r in Store(fixture.config.logs).ledger("cycles").read() if r["kind"]=="cycle_result"]


def test_direct_requires_candidate_and_target_ci(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"direct")
    state=step()
    pending=state.data["pending"]; branch=staging(state)
    assert pending and fixture.remote_tip()==fixture.base and not state.daily_counts()
    assert git(fixture.remote,"rev-parse",f"refs/heads/{branch}")==pending["candidate_commit"]
    assert step().data["pending"] and fixture.remote_tip()==fixture.base
    fake.set_status(branch,"success")
    state=step()
    assert fixture.remote_tip()==pending["candidate_commit"] and not state.daily_counts()
    assert state.data["pending"]
    fake.set_status("main","success")
    state=step()
    assert state.daily_counts()=={"2026-12-21":1} and state.data["pending"] is None
    last=cycle_results(fixture)[-1]
    assert last["summary"]["remote_target_sha"]==pending["candidate_commit"]
    assert last["summary"]["staging_ci_run"]!=last["summary"]["target_ci_run"]
    assert len(list((fixture.config.state_dir/"publication-proofs").glob("*.json")))==3
    assert "synthetic-github-secret" not in "".join(gzip.decompress(path.read_bytes()).decode() for path in
        fixture.config.logs.rglob("*.log.gz"))
    report=json.loads(git(fixture.remote,"show",f"main:{pending['verification']['report_path']}"))
    assert report["local_verification"]=="PASS" and report["verified_code_commit"]==pending["verification"]["verified_code_commit"]


def test_failed_ci_blocks_target_and_preserves_logs(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"direct")
    state=step()
    fake.set_status(staging(state),"failure")
    state=step()
    assert state.data["status"]==Status.BLOCKED_REPOSITORY
    assert state.data["pending"] and not state.daily_counts() and fixture.remote_tip()==fixture.base
    assert list(fixture.config.logs.rglob("*.log.gz"))


def test_incomplete_artifact_blocks_even_green_jobs(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"direct")
    state=step()
    fake.set_status(staging(state),"success")
    fake.bad_artifacts=True
    state=step()
    assert state.data["status"]==Status.BLOCKED_REPOSITORY and fixture.remote_tip()==fixture.base


def test_merge_requires_review_and_exact_target_ci(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"merge")
    state=step(); pending=state.data["pending"]
    fake.set_status(staging(state),"success")
    assert step().data["pending"] and fixture.remote_tip()==fixture.base
    assert fake.pr and not fake.pr["merged"]
    fake.approved=True
    assert step().data["pending"] and fixture.remote_tip()!=fixture.base
    fake.set_status("main","success")
    state=step()
    assert state.daily_counts()=={"2026-12-21":1}
    assert git(fixture.remote,"show","-s","--format=%P","main").split()==[fixture.base,pending["candidate_commit"]]


def test_crash_after_merge_before_response_recovers_once(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"merge")
    state=step()
    fake.set_status(staging(state),"success")
    step()
    fake.approved=True; fake.fail_merge_after=True
    state=step()
    assert state.data["pending"] and not state.daily_counts() and fixture.remote_tip()!=fixture.base
    fake.set_status("main","success")
    state=step()
    assert state.daily_counts()=={"2026-12-21":1}
    scheduler=fixture.scheduler()
    with scheduler.lock:
        scheduler.recover()
    assert scheduler.state.daily_counts()=={"2026-12-21":1}


@pytest.mark.parametrize("mode",["private","protection"])
def test_publication_policy_blocks_before_model(tmp_path,mode):
    fixture,fake,step=new_fixture(tmp_path,"merge")
    fake.public=mode!="private"; fake.strict=mode!="protection"
    state=step()
    assert state.data["status"]==Status.BLOCKED_REPOSITORY and not state.daily_counts()
    assert fixture.remote_tip()==fixture.base
    assert not git(fixture.remote,"for-each-ref","--format=%(refname)","refs/heads/rustorch-candidate/")


def test_target_ci_failure_never_counts(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"direct")
    state=step()
    fake.set_status(staging(state),"success")
    step()
    fake.set_status("main","failure")
    state=step()
    assert state.data["status"]==Status.BLOCKED_REPOSITORY
    assert not state.daily_counts() and state.data["pending"] and fixture.remote_tip()!=fixture.base


@pytest.mark.parametrize("remote_format",["sha256","sha1"])
def test_initial_publication_checks_git_format_and_is_idempotent(tmp_path,remote_format):
    from scripts.autonomous.config import Config
    from scripts.autonomous.initial_publish import publish_initial
    from scripts.autonomous.trust import prepare_trusted
    from scripts.autonomous.repository import RepositoryBlocked
    from scripts.autonomous.dry_run import IDENTITY
    import os,sys
    from unittest.mock import patch
    source=tmp_path/"source"
    remote=tmp_path/"empty.git"
    source.mkdir()
    git(source,"init","--object-format=sha256","--initial-branch=main")
    git(tmp_path,"init","--bare",f"--object-format={remote_format}","--initial-branch=main",remote)
    (source/"README.md").write_text("mock reviewed bootstrap\n")
    git(source,"add","README.md")
    git(source,"commit","-m","Mock SHA-256 checkpoint")
    git(source,"remote","add","origin",remote)
    base=git(source,"rev-parse","HEAD")
    config=Config(source,tmp_path/"controller",str(remote),"main",base,Path(sys.executable),
        Path(sys.executable),Path(sys.executable),True,"merge",mock=True,min_free_bytes=1,require_github_ci=True)
    prepare_trusted(config)
    def transport(method,path,body,binary):
        assert method=="GET"
        if path=="":
            data={"full_name":"mock/Rustorch","private":False,"archived":False,"disabled":False}
        elif path=="/hash-algorithm":
            data={"hash_algorithm":remote_format}
        elif path=="/actions/variables/RUSTORCH_CI_APPROVED":
            data={"value":"true"}
        else:
            raise AssertionError(path)
        return 200,json.dumps(data).encode()
    client=GithubClient(config,transport=transport,slug="mock/Rustorch")
    with patch.dict(os.environ,IDENTITY):
        if remote_format=="sha1":
            with pytest.raises(RepositoryBlocked,match="object formats"):
                publish_initial(config,base,github=client,mock_verify=lambda _:{"mock":True})
            assert not git(remote,"for-each-ref","--format=%(refname)")
        else:
            result=publish_initial(config,base,github=client,mock_verify=lambda _:{"mock":True})
            assert result["outcome"]=="PASS" and result["kind"]=="manual"
            assert git(remote,"rev-parse","refs/heads/main")==base
            # A restart re-observes exact remote identity without pushing again.
            result=publish_initial(config,base,github=client,mock_verify=lambda _:{"mock":True})
            assert result["summary"]["reconciled"] and result["summary"]["counts_as_upgrade"] is False
            assert not State(config).daily_counts()


def test_inventory_audit_real_bounded_and_tampered(tmp_path):
    from scripts.ci.audit import audit
    from scripts.autonomous.ledger import IntegrityError
    import shutil
    root=Path.cwd()
    target=tmp_path/"audit"
    target.mkdir()
    for directory in ("parity/torch-2.9.1-stage2","logs"):
        dest=target/directory
        if directory=="logs":
            dest.mkdir()
            for name in ("compatibility_history.jsonl","cycles/index.jsonl","benchmark_history.jsonl",
                         "regression_history.jsonl","incidents.jsonl"):
                path=dest/name
                path.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(root/directory/name,path)
        else:
            shutil.copytree(root/directory,dest)
    result=audit(target)
    assert result["private_inventory"]=="UNAVAILABLE" and result["denominators"]["symbols"]==508021
    path=target/"parity/torch-2.9.1-stage2/compatibility-metrics.json"
    value=json.loads(path.read_text())
    value["denominators"]["symbols"]["verified_count"]=123
    path.write_text(json.dumps(value))
    with pytest.raises(IntegrityError):
        audit(target)


def test_failed_local_verification_never_stages(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"direct")
    fixture.set_mode("test-fail")
    state=step()
    assert not state.data["pending"] and not state.daily_counts()
    assert fixture.remote_tip()==fixture.base
    assert not git(fixture.remote,"for-each-ref","--format=%(refname)","refs/heads/rustorch-candidate/")


def test_verifier_subprocess_has_no_inherited_credentials(tmp_path):
    import os,sys
    store=Store(tmp_path/"logs",environment={**os.environ,"GH_TOKEN":"synthetic-gh",
                "OPENAI_API_KEY":"synthetic-ai","CODEX_HOME":"synthetic-home","GIT_CONFIG_COUNT":"2"})
    with store.begin("credential-filter",branch="main",base_commit="a"*40) as cycle:
        result=cycle.run([sys.executable,"-c","import os; assert all(k not in os.environ for k in ('GH_TOKEN','OPENAI_API_KEY','CODEX_HOME','GIT_CONFIG_COUNT')); print('filtered')"],
                         cwd=tmp_path,isolate_credentials=True)
        assert result["status"]=="PASS" and result["verification_credential_environment_filtered"]
        cycle.finish("PASS",{})


def test_public_report_ancestry_and_index(tmp_path):
    from scripts.autonomous.publication import report_index
    from scripts.autonomous.telemetry import Redactor
    from scripts.ci.audit import publication_reports
    from scripts.autonomous.ledger import IntegrityError
    git(tmp_path,"init","--initial-branch=main")
    source=tmp_path/"source"
    source.write_text("base")
    git(tmp_path,"add","source"); git(tmp_path,"commit","-m","Base")
    base=git(tmp_path,"rev-parse","HEAD")
    source.write_text("candidate")
    git(tmp_path,"add","source"); git(tmp_path,"commit","-m","Code")
    code=git(tmp_path,"rev-parse","HEAD")
    root=tmp_path/"logs/publications"; root.mkdir(parents=True)
    coverage={"denominator":307321,"implemented_count":24,"verified_count":0}
    cid="a"*32
    record={"cycle_id":cid,"verified_code_commit":code,"base_commit":base,"local_start_date":"2026-12-21",
            "task_id":"test-task","reference_version":"2.9.1","reference_apis":["torch.Tensor.neg"],
            "local_verification":"PASS","reference_inventory":coverage,"benchmark_review_alerts":0,
            "scenarios":[{"test_identity_sha256":"b"*64,"status":"PASS","backend":"cpu","dtype":"float32","atol":0,"rtol":0}],
            "benchmark_cases":[{"review_alert":False}]}
    path=root/(cid+".json")
    path.write_text(json.dumps(record))
    (root/"README.md").write_bytes(report_index(root,Redactor()))
    git(tmp_path,"add","logs"); git(tmp_path,"commit","-m","Report")
    assert publication_reports(tmp_path,coverage)==1
    path.write_text(json.dumps({**record,"verified_code_commit":"c"*40}))
    with pytest.raises(IntegrityError):
        publication_reports(tmp_path,coverage)


def test_unjournaled_ci_proof_cannot_count_publication(tmp_path):
    fixture,fake,step=new_fixture(tmp_path,"direct")
    state=step()
    fake.set_status(staging(state),"success")
    state=step()
    assert state.data["pending"] and fixture.remote_tip()!=fixture.base
    proof=fixture.config.state_dir/"publication-proofs"/f"{state.data['pending']['cycle_id']}-stage.json"
    value=json.loads(proof.read_text())
    value["run_id"]+=100
    proof.write_text(json.dumps(value))
    fake.set_status("main","success")
    state=step()
    assert state.data["status"]==Status.BLOCKED_REPOSITORY and not state.daily_counts()
