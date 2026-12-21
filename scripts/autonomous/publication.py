"""Trusted publication reports and exact-SHA CI-gated remote reconciliation."""

import hashlib
import json
from pathlib import Path

from .config import SHA
from .github import GithubClient, REQUIRED_JOBS
from .ledger import IntegrityError, Ledger, atomic_bytes, atomic_json, canonical, sha256_file
from .repository import RepositoryBlocked


def verification_counts(verification):
    return {key:int(verification.evidence.get(key,0)) for key in
            ("native_test_count","trusted_python_count","new_python_count","differential_count")}


def report_document(config, cycle, task, code_commit, baseline, candidate, review):
    inventory=config.trusted/"parity/torch-2.9.1-stage2/compatibility-metrics.json"
    if inventory.is_file():
        counts=json.loads(inventory.read_text(encoding="utf-8"))["denominators"]["public_or_candidate_symbols"]
        coverage={key:counts[key] for key in ("denominator","implemented_count","verified_count")}
    elif config.mock:
        coverage={"denominator":0,"implemented_count":0,"verified_count":0}
    else:
        raise IntegrityError("Trusted reference inventory is unavailable")
    scenarios=[]
    for row in candidate.cases.values():
        if any(row["api_id"]==prefix or row["api_id"].startswith(prefix+".") for prefix in task.differential_prefixes):
            scenarios.append({"test_identity_sha256":hashlib.sha256(row["test_id"].encode()).hexdigest(),
                "api_id":row["api_id"],"backend":row.get("backend"),"dtype":row.get("dtype"),
                "atol":row.get("atol"),"rtol":row.get("rtol"),"status":row["status"]})
    cases=[{key:row[key] for key in ("operation","shape","prior_median_ns","candidate_median_ns",
            "prior_torch_median_ns","torch_median_ns","median_change_percent","review_alert")}
           for row in review.get("cases",[])]
    if review["review_alerts"] or (not config.mock and (not cases or not scenarios)):
        raise IntegrityError("Verified report requires passing matched benchmark and differential evidence")
    benchmark_metadata={}
    if not config.mock:
        measured=json.loads(candidate.benchmark.read_text(encoding="utf-8"))
        benchmark_metadata={key:measured[key] for key in ("platform","machine","python","torch_version",
                              "torch_git_version","torch_build_sha256","rustc","cargo","seed","rounds",
                              "warmups","repeats","dtype","device","torch_threads","rustorch_threads")}
    document={"schema_version":1,"cycle_id":cycle.id,"local_start_date":cycle.metadata["local_start_date"],
        "started_utc":cycle.metadata["started_utc"],
        "task_id":task.id,"title":task.title,"base_commit":cycle.base_commit(),"verified_code_commit":code_commit,
        "reference_version":"2.9.1","reference_apis":list(task.reference_apis),"local_verification":"PASS",
        "baseline":verification_counts(baseline),"candidate":verification_counts(candidate),
        "reference_inventory":coverage,"scope":"Partial registered CPU scenario evidence; full reference denominator unchanged",
        "scenarios":scenarios,"benchmark_review_alerts":review["review_alerts"],"benchmark_cases":cases,
        "benchmark_provenance":benchmark_metadata,
        "local_evidence":cycle.path.relative_to(cycle.store.root).as_posix()}
    return cycle.redactor().value(document)


def report_index(directory, redactor):
    reports=[json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]
    refs={api for item in reports for api in item["reference_apis"]}
    lines=["# Engineering publication reports","","Controller-verified local evidence for each engineering cycle.",
           "The accepted target branch contains the report only after the publication gates.",
           "Exact target CI acceptance and complete sanitized execution evidence are retained in the controller's local ledger.",
           "",f"- Distinct report cycles: {len(reports)}.",
           f"- Distinct API paths with newly registered scoped scenarios: {len(refs)}.",
           "- The pinned full-API inventory denominator and verified status remain unchanged.","",
           "## Most recent 50 reports",""]
    recent=sorted(reports,key=lambda value:(value["local_start_date"],value.get("started_utc",""),value["cycle_id"]))[-50:]
    for item in recent:
        lines.append(f"- {item['local_start_date']} — [{item['task_id']}]({item['cycle_id']}.json), "
                     f"{len(item['scenarios'])} scoped cases, {item['benchmark_review_alerts']} benchmark alerts.")
    return redactor.text("\n".join(lines).rstrip()+"\n").encode()


def commit_report(repo, cycle, workspace, task, code_commit, baseline, candidate, review):
    document=report_document(repo.config,cycle,task,code_commit,baseline,candidate,review)
    relative=f"logs/publications/{cycle.id}.json"
    target=workspace.path/relative
    raw=(json.dumps(document,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if len(raw)>128*1024 or target.exists():
        raise IntegrityError("Publication report exceeds bounded scope or would overwrite a prior report")
    atomic_bytes(target,raw)
    cycle.capture(target,"publication/local-report.json",format="json")
    index_relative="logs/publications/README.md"
    index=workspace.path/index_relative
    index_bytes=report_index(target.parent,cycle.redactor())
    if len(index_bytes)>128*1024:
        raise IntegrityError("Public report index exceeded bounded publication budget")
    atomic_bytes(index,index_bytes,replace=index.exists())
    repo.git(cycle,["add","--",relative,index_relative],cwd=workspace.path,label="stage-trusted-report")
    _,staged=repo.git(cycle,["diff","--cached","--name-only","-z"],cwd=workspace.path,label="report-index")
    if set(staged.split("\0"))-{""}!={relative,index_relative}:
        raise IntegrityError("Report commit includes unauthorized paths")
    repo.git(cycle,["diff","--cached","--check"],cwd=workspace.path,label="report-diff-check")
    repo.git(cycle,["commit","-m",f"docs: record verified engineering cycle {cycle.id}"],
             cwd=workspace.path,label="commit-trusted-report")
    _,tip=repo.git(cycle,["rev-parse","HEAD"],cwd=workspace.path,label="report-commit")
    _,parent=repo.git(cycle,["rev-parse","HEAD^"],cwd=workspace.path,label="report-parent")
    if not SHA.fullmatch(tip.strip()) or parent.strip()!=code_commit:
        raise IntegrityError("Publication report ancestry changed")
    return tip.strip(),{"verified_code_commit":code_commit,"report_path":relative,
                        "report_sha256":sha256_file(target),"report_index_sha256":sha256_file(index)}


def verify_proof_artifacts(store, proof):
    if set(proof["jobs"])!=set(REQUIRED_JOBS):
        raise IntegrityError("Durable CI proof lacks required jobs")
    evidence=(store.root/proof["evidence_cycle"]).resolve()
    if not evidence.is_relative_to(store.root.resolve()):
        raise IntegrityError("Durable CI evidence path escaped storage")
    if not proof["artifacts"]:
        raise IntegrityError("Durable CI proof has no archived evidence")
    metadata=json.loads((evidence/"metadata.json").read_text(encoding="utf-8"))
    cycle_id=metadata["cycle_id"]
    events=Ledger(evidence/"scheduler.jsonl",store.locks/f"{cycle_id}-events.lock").read()
    digest=hashlib.sha256(canonical(proof)).hexdigest()
    if not any(event["kind"] in ("durable_ci_proof","accepted_base_ci_archived")
               and event["data"].get("proof_sha256")==digest for event in events):
        raise IntegrityError("CI proof has no matching durable journal event")
    for artifact in proof["artifacts"]:
        path=(evidence/artifact["path"]).resolve()
        if not path.is_relative_to(evidence) or not path.is_file() or sha256_file(path)!=artifact["sha256"]:
            raise IntegrityError("Durable CI artifact failed verification")


def verify_accepted_base(config, cycle, client, sha):
    """Require current target CI; reuse archived proof after hosted artifacts expire."""
    run=client.ci_run(cycle,sha,config.branch)
    if run is None or run.get("conclusion")!="success":
        if run is not None:
            client.archive_run(cycle,run,sha)
        raise RepositoryBlocked("Accepted target has no successful independent CI run")
    directory=config.state_dir/"publication-proofs"
    attempt=int(run.get("run_attempt",1))
    name=f"base-{sha}-{int(run['id'])}-{attempt}.json"
    for path in [*directory.glob("*-target.json"),directory/name]:
        if not path.is_file():
            continue
        proof=json.loads(path.read_text(encoding="utf-8"))
        if (proof.get("head_sha")==sha and proof.get("head_branch")==config.branch
                and proof.get("run_id")==int(run["id"]) and proof.get("run_attempt")==attempt):
            verify_proof_artifacts(cycle.store,proof)
            cycle.event("accepted_base_ci_reused",{"head_sha":sha,"run_id":proof["run_id"]})
            return
    proof=client.archive_run(cycle,run,sha,minimum_differential=1 if config.mock else 99,
                             minimum_tests=1 if config.mock else 162)
    proof["evidence_cycle"]=cycle.path.relative_to(cycle.store.root).as_posix()
    cycle.event("accepted_base_ci_archived",{"head_sha":sha,"run_id":proof["run_id"],
                "proof_sha256":hashlib.sha256(canonical(proof)).hexdigest()})
    atomic_json(directory/name,proof)


class GithubPublisher:
    """Only a successful exact CI run may precede a target branch mutation."""

    def __init__(self, repo, client=None):
        self.repo=repo
        self.config=repo.config
        self.client=client or GithubClient(repo.config)

    def _proof_path(self, pending, phase):
        return self.config.state_dir/"publication-proofs"/f"{pending['cycle_id']}-{phase}.json"

    def _read_proof(self, cycle, pending, phase, sha, branch):
        path=self._proof_path(pending,phase)
        if not path.exists():
            return None
        proof=json.loads(path.read_text(encoding="utf-8"))
        if (proof["engineering_cycle_id"]!=pending["cycle_id"] or proof["head_sha"]!=sha
                or proof["head_branch"]!=branch or set(proof["jobs"])!=set(REQUIRED_JOBS)):
            raise IntegrityError("Durable CI proof identity changed")
        verify_proof_artifacts(cycle.store,proof)
        return proof

    def _ci(self, cycle, pending, phase, sha, branch):
        proof=self._read_proof(cycle,pending,phase,sha,branch)
        run=self.client.ci_run(cycle,sha,branch)
        if run is None:
            return None
        if proof and proof["run_id"]==int(run["id"]) and proof["run_attempt"]==int(run.get("run_attempt",1)):
            if run.get("conclusion")!="success":
                raise RepositoryBlocked("Previously recorded GitHub CI no longer reports success")
            return proof
        candidate=pending["verification"]["candidate_tests"]
        diff=1 if self.config.mock else candidate["differential_count"]
        tests=1 if self.config.mock else candidate["trusted_python_count"]+candidate["new_python_count"]
        proof=self.client.archive_run(cycle,run,sha,minimum_differential=diff,minimum_tests=tests)
        proof.update(engineering_cycle_id=pending["cycle_id"],evidence_cycle=cycle.path.relative_to(cycle.store.root).as_posix())
        path=self._proof_path(pending,phase)
        # Preserve prior attempt evidence before refreshing the atomic pointer.
        if path.exists():
            previous=json.loads(path.read_text(encoding="utf-8"))
            backup=path.with_name(f"{path.stem}-{previous['run_id']}-{previous['run_attempt']}.json")
            if not backup.exists():
                atomic_json(backup,previous)
        cycle.event("durable_ci_proof",{"phase":phase,"head_sha":sha,"run_id":proof["run_id"],"jobs":proof["jobs"],
                    "proof_sha256":hashlib.sha256(canonical(proof)).hexdigest()})
        atomic_json(path,proof,replace=path.exists())
        return proof

    def _git(self, cycle, args, label, *, check=True):
        return self.repo.git(cycle,args,cwd=self.config.mirror,label=label,check=check)

    def _validate_report(self, cycle, pending):
        tip=pending["candidate_commit"]
        verification=pending["verification"]
        code=verification.get("verified_code_commit")
        relative=verification.get("report_path")
        if not code or not SHA.fullmatch(code) or relative!=f"logs/publications/{pending['cycle_id']}.json":
            raise RepositoryBlocked("Pending candidate has no bounded controller report")
        _,parents=self._git(cycle,["show","-s","--format=%P",tip],"publication-report-parent")
        _,code_parent=self._git(cycle,["show","-s","--format=%P",code],"publication-code-parent")
        _,paths=self._git(cycle,["diff-tree","--no-commit-id","--name-only","-r",tip],"publication-report-path")
        _,report=self._git(cycle,["show",f"{tip}:{relative}"],"publication-report-content")
        _,index=self._git(cycle,["show",f"{tip}:logs/publications/README.md"],"publication-report-index")
        if (parents.strip()!=code or code_parent.strip()!=pending["base_commit"] or set(paths.splitlines())!={relative,"logs/publications/README.md"}
                or hashlib.sha256(report.encode()).hexdigest()!=verification["report_sha256"]
                or hashlib.sha256(index.encode()).hexdigest()!=verification["report_index_sha256"]):
            raise IntegrityError("Verified code/report reservation changed")

    def publish(self, cycle, pending):
        candidate=pending["candidate_commit"]; base=pending["base_commit"]
        staging=f"{self.config.staging_prefix}/{pending['cycle_id']}"
        self.repo.maintainer_status(cycle)
        self.repo._origin(cycle)
        self.client.preflight(cycle,self.config.publication_mode)
        self._validate_report(cycle,pending)
        target=self.repo.remote_head(cycle)
        if target is None:
            raise RepositoryBlocked("Publication target branch disappeared")
        if target!=base:
            # The target may have advanced because the prior push or merge
            # succeeded before the controller's durable state update.
            stage_proof=self._read_proof(cycle,pending,"stage",candidate,staging)
            if not stage_proof:
                raise RepositoryBlocked("Target advanced before durable candidate CI success")
            if self.config.publication_mode=="direct":
                if target!=candidate:
                    raise RepositoryBlocked("Unexpected direct target revision")
            else:
                pull=self.client.pull(cycle,staging,candidate,base,create=False)
                if not pull or pull.get("merged") is not True or pull.get("merge_commit_sha")!=target:
                    raise RepositoryBlocked("Unexpected target advance or unconfirmed exact pull request merge")
                tracking=f"refs/remotes/origin/{self.config.branch}"
                self._git(cycle,["fetch","--no-tags","origin",f"refs/heads/{self.config.branch}:{tracking}"],"fetch-confirmed-merge")
                _,observed=self._git(cycle,["rev-parse",tracking],"confirmed-merge-tip")
                _,parents=self._git(cycle,["show","-s","--format=%P",target],"confirmed-merge-parents")
                _,target_tree=self._git(cycle,["rev-parse",f"{target}^{{tree}}"],"confirmed-merge-tree")
                _,candidate_tree=self._git(cycle,["rev-parse",f"{candidate}^{{tree}}"],"verified-candidate-tree")
                if observed.strip()!=target or parents.split()!=[base,candidate] or target_tree.strip()!=candidate_tree.strip():
                    raise RepositoryBlocked("Merged target differs from the verified base/candidate tree")
            target_proof=self._ci(cycle,pending,"target",target,self.config.branch)
            if not target_proof:
                return "WAITING_CI",None
            if self.repo.remote_head(cycle)!=target:
                raise RepositoryBlocked("Target changed during final CI confirmation")
            self.repo.last_publication_proof={"remote_target_sha":target,"staging_ci_run":stage_proof["run_id"],
                "target_ci_run":target_proof["run_id"]}
            return "ACCEPTED",candidate

        staged=self.repo.remote_head(cycle,staging)
        if staged is None:
            result,_=self._git(cycle,["push","--atomic","origin",f"{candidate}:refs/heads/{staging}"],
                               "publish-candidate-staging",check=False)
            staged=self.repo.remote_head(cycle,staging)
            if staged!=candidate:
                if staged is not None:
                    raise RepositoryBlocked("Staging branch acquired unexpected identity")
                return "FAILED",None
            if result["status"]!="PASS":
                return "FAILED",None
            return "WAITING_CI",None
        if staged!=candidate:
            raise RepositoryBlocked("Staging branch changed after reservation")
        if not self._ci(cycle,pending,"stage",candidate,staging):
            return "WAITING_CI",None
        if self.repo.remote_head(cycle)!=base or self.repo.remote_head(cycle,staging)!=candidate:
            raise RepositoryBlocked("Target or staged candidate changed after CI")
        if self.config.publication_mode=="direct":
            result,_=self._git(cycle,["push","--atomic","origin",f"{candidate}:refs/heads/{self.config.branch}"],
                               "publish-ci-verified-fast-forward",check=False)
            confirmed=self.repo.remote_head(cycle)
            if confirmed==candidate:
                return ("WAITING_CI" if result["status"]=="PASS" else "AMBIGUOUS_ACCEPTED"),None
            if confirmed!=base:
                raise RepositoryBlocked("Target changed during atomic push")
            return "FAILED",None
        pull=self.client.pull(cycle,staging,candidate,base)
        if pull.get("merged") is True:
            return "WAITING_CI",None
        if self.repo.remote_head(cycle)!=base:
            raise RepositoryBlocked("Target advanced before merge")
        if not self.client.merge(cycle,pull,candidate):
            return "WAITING_MERGE",None
        return "WAITING_CI",None
