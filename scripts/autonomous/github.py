"""Bounded GitHub API adapter using the maintainer's existing Git credential helper."""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from uuid import uuid4
import zipfile

from .ledger import IntegrityError
from .repository import RepositoryBlocked
from .telemetry import junit_summary
from ..parity_contract import accepted_scenario

REQUIRED_JOBS = {
    "Inventory and audit": "verification-inventory",
    **{f"CPU verification ({os_name})": f"verification-{os_name}"
       for os_name in ("ubuntu-latest","macos-latest","windows-latest")},
}
MAX_RESPONSE = 32 * 1024 * 1024
MAX_CI_ARTIFACT = 2 * 1024 * 1024


class GithubUnavailable(OSError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def repository_slug(url):
    parsed=urlsplit(url)
    match=re.fullmatch(r"/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?",parsed.path)
    if (parsed.scheme!="https" or parsed.netloc!="github.com" or not match
            or parsed.query or parsed.fragment):
        raise RepositoryBlocked("GitHub publication requires a credential-free github.com repository URL")
    return "/".join(match.groups())


def capture_payload(cycle, name, payload, *, format="text", compress=False):
    """Sanitize memory-resident remote output before any filesystem write."""
    redactor=cycle.redactor()
    if format=="json":
        text=json.dumps(redactor.value(payload),ensure_ascii=False,allow_nan=False)
    else:
        text=redactor.text(payload)
    with tempfile.TemporaryDirectory(dir=cycle.path) as directory:
        source=Path(directory)/"sanitized"
        source.write_text(text,encoding="utf-8")
        return cycle.capture(source,name,format=format,compress=compress)


class GithubClient:
    def __init__(self, config, *, transport=None, slug=None):
        self.config=config
        if transport is not None and not config.mock:
            raise ValueError("Injected GitHub transport is restricted to local simulations")
        self.slug=slug if config.mock else repository_slug(config.remote_url)
        if not self.slug or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",self.slug):
            raise ValueError("Invalid repository identity")
        self.transport=transport
        self._token=None

    def _existing_token(self, cycle):
        if self._token is None:
            env={**os.environ,"GIT_TERMINAL_PROMPT":"0","GCM_INTERACTIVE":"never"}
            env.pop("GIT_ASKPASS",None)
            env.pop("SSH_ASKPASS",None)
            # Credential output is deliberately private and never passed through command capture.
            input_text=f"protocol=https\nhost=github.com\npath={self.slug}.git\n\n"
            try:
                result=subprocess.run(["git","credential","fill"],input=input_text,text=True,
                    cwd=self.config.repository,env=env,capture_output=True,timeout=20)
            except (OSError,subprocess.TimeoutExpired) as error:
                raise GithubUnavailable("Existing Git credential lookup failed") from error
            fields=dict(line.split("=",1) for line in result.stdout.splitlines() if "=" in line)
            token=fields.get("password")
            if result.returncode or not token:
                cycle.event("github_credential_checked",{"source":"existing Git credential helper","available":False,
                            "exit_code":result.returncode},severity="ERROR")
                raise RepositoryBlocked("No existing authorized GitHub credential is available")
            self._token=token
            cycle.event("github_credential_checked",{"source":"existing Git credential helper","available":True})
        cycle._secret_values.add(self._token)
        return self._token

    @staticmethod
    def _bounded(response):
        data=response.read(MAX_RESPONSE+1)
        if len(data)>MAX_RESPONSE:
            raise GithubUnavailable("GitHub response exceeds approved evidence bound")
        return data

    def _http(self, cycle, method, path, body, binary):
        token=self._existing_token(cycle)
        request=Request("https://api.github.com/repos/"+self.slug+path,
            data=json.dumps(body).encode() if body is not None else None,method=method,
            headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
                     "X-GitHub-Api-Version":"2026-03-10","User-Agent":"Rustorch-trusted-controller",
                     "Content-Type":"application/json"})
        opener=build_opener(NoRedirect())
        try:
            try:
                with opener.open(request,timeout=30) as response:
                    return response.status,self._bounded(response)
            except HTTPError as error:
                if binary and error.code in (301,302,303,307,308):
                    destination=error.headers.get("Location","")
                    parsed=urlsplit(destination)
                    if parsed.scheme!="https" or not parsed.hostname or parsed.username or parsed.password:
                        raise GithubUnavailable("Unsafe GitHub evidence redirect")
                    # The signed download URL stays in memory. The GitHub bearer
                    # credential is never sent to the storage service.
                    with opener.open(Request(destination),timeout=30) as response:
                        return response.status,self._bounded(response)
                return error.code,self._bounded(error)
        except (URLError,TimeoutError) as error:
            raise GithubUnavailable("GitHub request unavailable; reconcile before retrying mutations") from None

    def request(self, cycle, method, path, body=None, *, binary=False, expected=(200,)):
        if (path and not path.startswith("/")) or path.startswith("//") or "\n" in path or "\r" in path:
            raise ValueError("Unsafe GitHub API path")
        cycle.event("github_request",{"method":method,"path":path,"body":body})
        try:
            status,raw=(self.transport(method,path,body,binary) if self.transport is not None
                        else self._http(cycle,method,path,body,binary))
        except GithubUnavailable:
            cycle.event("github_request_failed",{"method":method,"path":path},severity="ERROR")
            raise
        cycle.event("github_response",{"method":method,"path":path,"http_status":status,"bytes":len(raw)})
        if binary and status in expected:
            if len(raw)>MAX_RESPONSE:
                raise GithubUnavailable("GitHub artifact exceeds approved bound")
            return raw
        try:
            data=json.loads(raw)
        except (ValueError,UnicodeError):
            data={"body":raw.decode("utf-8",errors="replace")[:10000]}
        capture_payload(cycle,f"github/api-{uuid4().hex}.json",data,format="json")
        if status not in expected:
            if status in (401,403,404,409,422):
                raise RepositoryBlocked(f"GitHub authorization, identity or conflict blocked {method} {path.split('?')[0]} (HTTP {status})")
            raise GithubUnavailable(f"GitHub HTTP {status}; publication state retained")
        return data

    def preflight_repository(self, cycle):
        repo=self.request(cycle,"GET","")
        if (repo.get("full_name","").lower()!=self.slug.lower() or repo.get("private") is not False
                or repo.get("archived") is not False or repo.get("disabled") is True):
            raise RepositoryBlocked("Publication requires the approved active public repository; private hosted CI can incur charges")
        result=cycle.run(["git","rev-parse","--show-object-format"],cwd=self.config.repository,
                         phase="publication",label="local-git-object-format",timeout=10)
        local=(cycle.path/result["stdout"]).read_text(encoding="utf-8").strip()
        remote=self.request(cycle,"GET","/hash-algorithm").get("hash_algorithm")
        if result["status"]!="PASS" or local not in ("sha1","sha256") or remote!=local:
            raise RepositoryBlocked("Local and remote Git object formats are incompatible; preserve the existing history")
        variable=self.request(cycle,"GET","/actions/variables/RUSTORCH_CI_APPROVED")
        if variable.get("value")!="true":
            raise RepositoryBlocked("Independent CI and its cost guard require explicit repository authorization")
        return repo

    def preflight(self, cycle, mode):
        repo=self.preflight_repository(cycle)
        if mode=="merge":
            if repo.get("allow_merge_commit") is not True:
                raise RepositoryBlocked("An ancestry-preserving merge must be enabled")
            protection=self.request(cycle,"GET",f"/branches/{quote(self.config.branch,safe='')}/protection")
            checks=protection.get("required_status_checks") or {}
            reviews=protection.get("required_pull_request_reviews") or {}
            contexts=set(checks.get("contexts",[])) | {row.get("context") for row in checks.get("checks",[])}
            if (checks.get("strict") is not True or not set(REQUIRED_JOBS)<=contexts
                    or protection.get("enforce_admins",{}).get("enabled") is not True
                    or protection.get("allow_force_pushes",{}).get("enabled") is not False
                    or protection.get("allow_deletions",{}).get("enabled") is not False
                    or reviews.get("require_code_owner_reviews") is not True
                    or reviews.get("dismiss_stale_reviews") is not True
                    or protection.get("required_linear_history",{}).get("enabled") is True):
                raise RepositoryBlocked("Target branch needs strict required CI, administrator enforcement and disabled force pushes/deletions")
        else:
            branch=self.request(cycle,"GET",f"/branches/{quote(self.config.branch,safe='')}")
            if branch.get("protected") is not False:
                raise RepositoryBlocked("Direct publication requires the approved dedicated unprotected target")

    def pull(self, cycle, staging, candidate, base, *, create=True):
        owner=self.slug.split("/")[0]
        query=urlencode({"state":"all","head":f"{owner}:{staging}","base":self.config.branch,"per_page":100})
        matches=self.request(cycle,"GET","/pulls?"+query)
        if not isinstance(matches,list) or len(matches)>1:
            raise RepositoryBlocked("Ambiguous candidate pull request history")
        if not matches:
            if not create:
                return None
            data=self.request(cycle,"POST","/pulls",{"head":staging,"base":self.config.branch,
                "title":f"Verified Rustorch upgrade {candidate[:12]}",
                "body":"Controller-verified implementation and sanitized report. Required independent CI must pass."},expected=(201,))
        else:
            data=self.request(cycle,"GET",f"/pulls/{int(matches[0]['number'])}")
        if (data["head"]["sha"]!=candidate or data["head"]["ref"]!=staging
                or data["head"]["repo"]["full_name"].lower()!=self.slug.lower()
                or data["base"]["ref"]!=self.config.branch or data["base"]["repo"]["full_name"].lower()!=self.slug.lower()):
            raise RepositoryBlocked("Pull request identity differs from verified reservation")
        if data.get("merged") is not True and (data["state"]!="open" or data["base"]["sha"]!=base):
            raise RepositoryBlocked("Pull request target or state changed")
        return data

    def merge(self, cycle, pull, candidate):
        if pull.get("mergeable") is not True or pull.get("mergeable_state")!="clean":
            return False
        data=self.request(cycle,"PUT",f"/pulls/{int(pull['number'])}/merge",
                          {"sha":candidate,"merge_method":"merge","commit_title":f"Merge verified Rustorch upgrade {candidate[:12]}"},
                          expected=(200,))
        if data.get("merged") is not True:
            raise RepositoryBlocked("GitHub did not confirm the merge")
        return True

    def ci_run(self, cycle, candidate, branch):
        query=urlencode({"head_sha":candidate,"branch":branch,"event":"push","per_page":100})
        data=self.request(cycle,"GET","/actions/workflows/verify.yml/runs?"+query)
        if data.get("total_count",len(data["workflow_runs"]))!=len(data["workflow_runs"]):
            raise RepositoryBlocked("CI run response exceeded the reviewed query bound")
        runs=[row for row in data["workflow_runs"] if row.get("head_sha")==candidate
              and row.get("head_branch")==branch and row.get("event")=="push"]
        if not runs:
            return None
        run=max(runs,key=lambda row:(int(row["id"]),int(row.get("run_attempt",1))))
        if run.get("status")!="completed":
            return None
        return run

    def archive_run(self, cycle, run, candidate, *, minimum_differential=99, minimum_tests=162):
        run_id=int(run["id"]); attempt=int(run.get("run_attempt",1))
        data=self.request(cycle,"GET",f"/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100")
        jobs=data["jobs"]
        if data["total_count"]!=len(jobs) or len(jobs)!=len({job["name"] for job in jobs}):
            raise RepositoryBlocked("Incomplete or duplicate required CI jobs")
        artifacts=[]
        unavailable_logs=[]
        for job in jobs:
            jid=int(job["id"])
            try:
                raw=self.request(cycle,"GET",f"/actions/jobs/{jid}/logs",binary=True)
                artifacts.append(capture_payload(cycle,f"github/run-{run_id}-attempt-{attempt}-job-{jid}.log",
                                 raw.decode("utf-8",errors="replace"),compress=True))
            except (RepositoryBlocked,GithubUnavailable):
                unavailable_logs.append(jid)
                cycle.event("github_job_log_unavailable",{"job_id":jid},severity="ERROR")
        failed=(run.get("conclusion")!="success" or set(job["name"] for job in jobs)!=set(REQUIRED_JOBS)
                or any(job.get("status")!="completed" or job.get("conclusion")!="success"
                       or job.get("head_sha")!=candidate for job in jobs))
        listed=self.request(cycle,"GET",f"/actions/runs/{run_id}/artifacts?per_page=100")
        expected_artifacts={f"{name}-attempt-{attempt}":name for name in REQUIRED_JOBS.values()}
        by_name={}
        for item in listed["artifacts"]:
            if item["name"] not in expected_artifacts:
                continue
            if item["name"] in by_name:
                raise RepositoryBlocked("Duplicate CI artifact identity")
            by_name[item["name"]]=item
        if not failed and (set(by_name)!=set(expected_artifacts) or listed["total_count"]!=len(listed["artifacts"])):
            raise RepositoryBlocked("Missing or unexpected independent CI artifacts")
        for name,item in by_name.items():
            if item.get("expired") is not False or item["size_in_bytes"]>MAX_CI_ARTIFACT:
                if failed:
                    cycle.event("github_artifact_unavailable",{"id":item["id"],"name":name},severity="WARNING")
                    continue
                raise RepositoryBlocked("Required CI artifact expired or exceeds storage bound")
            aid=int(item["id"])
            raw=self.request(cycle,"GET",f"/actions/artifacts/{aid}/zip",binary=True)
            if item.get("digest") and item["digest"]!="sha256:"+hashlib.sha256(raw).hexdigest():
                raise RepositoryBlocked("GitHub artifact digest does not match the downloaded archive")
            metadata=item.get("workflow_run")
            if metadata and (metadata.get("id")!=run_id or metadata.get("head_sha")!=candidate):
                raise RepositoryBlocked("GitHub artifact belongs to a different workflow revision")
            files=self._artifact_files(raw)
            # CI compresses JUnit as pytest.xml.gz; runs before that change uploaded pytest.xml.
            expected=([{"audit.json"}] if expected_artifacts[name]=="verification-inventory" else
                      [{"summary.json",junit,"parity.jsonl.gz"} for junit in ("pytest.xml.gz","pytest.xml")])
            if not failed and set(files) not in expected:
                raise RepositoryBlocked(f"Required CI artifact contents differ: {name}")
            if expected_artifacts[name]=="verification-inventory" and not failed:
                audit=json.loads(files["audit.json"])
                if (audit.get("bounded_inventory")!="PASS" or audit.get("reference_version")!="2.9.1"
                        or audit.get("denominators",{}).get("symbols")!=508021):
                    raise RepositoryBlocked("Independent bounded inventory audit failed")
            elif not failed:
                summary=json.loads(files["summary.json"])
                if (summary.get("status")!="PASS" or summary.get("reference_version")!="2.9.1"
                        or summary.get("backend")!="cpu" or summary.get("differential_count",0)<minimum_differential
                        or summary.get("test_count",0)<minimum_tests):
                    raise RepositoryBlocked("Independent CPU verification summary failed")
                self._verify_test_artifact(files,summary,expected_artifacts[name])
            for filename,payload in files.items():
                content=self._gunzip(payload) if filename.endswith(".gz") else payload
                destination=f"github/artifact-{aid}/{filename.removesuffix('.gz')}"
                artifacts.append(capture_payload(cycle,destination,
                    json.loads(content) if filename.endswith(".json") else content.decode("utf-8",errors="replace"),
                    format="json" if filename.endswith(".json") else "text",compress=filename.endswith(".gz")))
            cycle.event("github_artifact_archived",{"id":aid,"name":name,"expires_at":item.get("expires_at"),
                "url":f"https://github.com/{self.slug}/actions/runs/{run_id}/artifacts/{aid}"})
        if failed or unavailable_logs:
            raise RepositoryBlocked("Required independent GitHub CI jobs failed, skipped or are incomplete")
        return {"run_id":run_id,"run_attempt":attempt,"head_sha":candidate,
                "head_branch":run["head_branch"],"jobs":sorted(REQUIRED_JOBS),"artifacts":artifacts}

    @staticmethod
    def _artifact_files(raw):
        files={}; total=0
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                for item in archive.infolist():
                    if item.is_dir():
                        continue
                    path=Path(item.filename)
                    total+=item.file_size
                    if (path.is_absolute() or ".." in path.parts or path.name in files
                            or "\\" in item.filename or total>MAX_RESPONSE):
                        raise RepositoryBlocked("Unsafe CI artifact archive")
                    files[path.name]=archive.read(item)
        except zipfile.BadZipFile as error:
            raise RepositoryBlocked("Invalid CI artifact archive") from error
        return files

    @staticmethod
    def _gunzip(raw):
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            expanded=stream.read(MAX_RESPONSE+1)
        if len(expanded)>MAX_RESPONSE:
            raise RepositoryBlocked("CI compressed evidence exceeds approved bound")
        return expanded

    @classmethod
    def _verify_test_artifact(cls,files,summary,artifact_name):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"junit.xml"
            # JUnit from the CI packaging gate is already sanitized; redact again before persistence.
            from .telemetry import Redactor
            junit=cls._gunzip(files["pytest.xml.gz"]) if "pytest.xml.gz" in files else files["pytest.xml"]
            path.write_text(Redactor().text(junit.decode("utf-8")),encoding="utf-8")
            tests=junit_summary(path)
        rows=[json.loads(line) for line in cls._gunzip(files["parity.jsonl.gz"]).splitlines()]
        exact=sum(row.get("status")=="PASS" for row in rows)
        differences=len(rows)-exact
        if (tests["status"]!="PASS" or tests["total"]!=summary["test_count"]
                or len(rows)!=summary["differential_count"] or len({row["test_id"] for row in rows})!=len(rows)
                or exact!=summary.get("exact_differential_count",len(rows))
                or differences!=summary.get("known_difference_count",0)
                or (differences and artifact_name!="verification-windows-latest")
                or any(not accepted_scenario(row) or row["torch_version"]!="2.9.1" or row["backend"]!="cpu"
                       or row["purpose"]!="native_differential" for row in rows)):
            raise RepositoryBlocked("CI result records contradict their summary")
