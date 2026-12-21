"""Explicit one-time initial publication of a reviewed verified commit to an empty remote."""

import time

from .config import Task
from .github import GithubClient
from .ledger import FileLock, IntegrityError
from .repository import Repository, RepositoryBlocked, Workspace, snapshot_files
from .telemetry import Store
from .trust import verify_trusted
from .verify import Verifier


def verify_reviewed_source(config, cycle, repo):
    """Run the independent gates on a fresh clone before initial publication."""
    from scripts.ci.audit import audit
    audit(config.repository,require_raw=True)
    path=config.scratch/cycle.id/"initial-checkout"
    path.parent.mkdir(parents=True,exist_ok=False)
    repo.git(cycle,["clone","--no-hardlinks","--no-checkout",config.repository,path],
             cwd=path.parent,label="clone-reviewed-local-checkpoint")
    repo.git(cycle,["checkout","--detach",config.trusted_commit],cwd=path,label="checkout-reviewed-source")
    _,tracked=repo.git(cycle,["ls-files","-z"],cwd=path,label="reviewed-source-paths")
    files=snapshot_files(path,[name for name in tracked.split("\0") if name])
    workspace=Workspace(path,config.trusted_commit,(config.trusted_commit,""),files,{},"","",b"")
    task=Task("initial-publication","Initial reviewed bootstrap verification",("All independent gates",),
              ("src/lib.rs",),("new",))
    evidence=Verifier(config).verify(cycle,workspace,task,phase="baseline",
              deadline=time.monotonic()+config.policy.cycle_timeout_seconds)
    return {key:evidence.evidence[key] for key in ("native_test_count","trusted_python_count","differential_count","wheel_sha256")}


def publish_initial(config, confirmation, *, github=None, mock_verify=None):
    if confirmation!=config.trusted_commit or not config.publication_enabled or not config.require_github_ci:
        raise RepositoryBlocked("Explicit matching checkpoint confirmation and publication authorization are required")
    if mock_verify is not None and not config.mock:
        raise ValueError("Mock initial verification is restricted to disposable fixtures")
    verify_trusted(config)
    lock=FileLock(config.state_dir/"daemon.lock")
    if not lock.acquire(blocking=False):
        raise RepositoryBlocked("An existing controller owns the publication lock")
    try:
        return _publish_initial_locked(config,github,mock_verify)
    finally:
        lock.release()


def _publish_initial_locked(config,github,mock_verify):
    repo=Repository(config)
    client=github or GithubClient(config)
    store=Store(config.logs)
    store.recover()
    with store.begin("initial-reviewed-publication",branch=config.branch,base_commit=config.trusted_commit) as cycle:
        try:
            if repo.maintainer_status(cycle)[0]!=config.trusted_commit:
                raise RepositoryBlocked("Maintainer HEAD differs from the reviewed checkpoint")
            evidence=(mock_verify(cycle) if mock_verify else verify_reviewed_source(config,cycle,repo))
            if not evidence:
                raise IntegrityError("Initial publication verification evidence is missing")
            client.preflight_repository(cycle)
            _,refs=repo.git(cycle,["ls-remote","--refs","origin"],cwd=config.repository,label="check-empty-remote")
            expected=f"{config.trusted_commit}\trefs/heads/{config.branch}"
            if refs.strip()==expected:
                return cycle.finish("PASS",{"initial_commit":config.trusted_commit,"publication_confirmed":True,
                                             "verification":evidence,"reconciled":True,"counts_as_upgrade":False})
            if refs.strip():
                raise RepositoryBlocked("Initial publication requires an empty remote; existing history is preserved")
            result,_=repo.git(cycle,["push","--atomic","origin",f"{config.trusted_commit}:refs/heads/{config.branch}"],
                              cwd=config.repository,label="publish-reviewed-initial-commit",check=False)
            _,confirmed=repo.git(cycle,["ls-remote","--refs","origin"],cwd=config.repository,label="confirm-initial-remote-ref")
            if confirmed.strip()!=expected or result["status"]!="PASS":
                return cycle.finish("PUBLISH_FAILED",{"initial_commit":config.trusted_commit,"publication_confirmed":False,
                    "verification":evidence,"reason":"Initial push requires exact subsequent reconciliation"})
            return cycle.finish("PASS",{"initial_commit":config.trusted_commit,"publication_confirmed":True,
                                         "verification":evidence,"counts_as_upgrade":False,
                                         "next_step":"Confirm independent hosted CI and required branch protection before daemon activation"})
        except (OSError,RuntimeError,ValueError) as error:
            cycle.finish("BLOCKED",{"reason":str(error),"publication_confirmed":False})
            raise
