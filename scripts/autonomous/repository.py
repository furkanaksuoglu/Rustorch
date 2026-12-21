"""Controller-owned isolated Git mirror, worktrees and protected-path checks."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import stat
import time

from .config import SHA, valid_ref
from .ledger import IntegrityError, sha256_file


class RepositoryBlocked(RuntimeError):
    pass


class CommandFailed(RuntimeError):
    def __init__(self, label, result):
        super().__init__(f"{label}: {result['status']}")
        self.result = result


def command_output(cycle, argv, *, cwd, label, phase="repository", timeout=120,
                   check=True, environment=None, cancel=None, isolate_credentials=False):
    result = cycle.run(argv, cwd=cwd, phase=phase, label=label, timeout=timeout,
                       environment=environment, cancel=cancel,isolate_credentials=isolate_credentials)
    if check and result["status"] != "PASS":
        raise CommandFailed(label, result)
    return result, (cycle.path / result["stdout"]).read_text(encoding="utf-8")


def allowed(path, prefixes):
    return any(path.startswith(entry) if entry.endswith("/") else path == entry for entry in prefixes)


def safe_path(path):
    item = Path(path)
    return bool(path and not item.is_absolute() and ".." not in item.parts and "\0" not in path
                and not any(part == ".git" for part in item.parts))


PROTECTED_PREFIXES = (".git/", ".github/", ".codex/", ".agents/", "scripts/", "logs/", "parity/")
PROTECTED_FILES = {"AGENTS.md", "Rustorch_Codex_Master_Prompt.md", "Cargo.lock", "Cargo.toml",
                   "pyproject.toml", "requirements-dev.txt", ".gitignore", "README.md",
                   "PARITY_MATRIX.md", "PLAN.md", "PROGRESS.md"}
BUILD_PREFIXES = ("target/", ".venv/", ".pytest_cache/")


def protected(path):
    return (path in PROTECTED_FILES or path.startswith(PROTECTED_PREFIXES)
            or path.startswith(".") or path.endswith("/conftest.py") or path == "tests/conftest.py")


def test_suffix(path, content):
    if not path.endswith(".rs") or b"#[test]" not in content:
        return None
    marker = content.find(b"#[cfg(test)]")
    if marker < 0:
        marker = content.find(b"#[test]")
    return content[marker:]


def snapshot_files(worktree, names):
    records = {}
    for name in names:
        if not safe_path(name):
            raise IntegrityError("Unsafe repository path")
        path = worktree / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(worktree.resolve()):
            raise IntegrityError(f"Unsupported tracked file type: {name}")
        records[name] = {"sha256": sha256_file(path), "executable": bool(path.stat().st_mode & stat.S_IXUSR)}
    return records


def mirror_control_hash(mirror):
    controls = [mirror / "config", *sorted((mirror / "hooks").glob("*"))]
    values = {}
    for path in controls:
        if path.is_symlink() or not path.is_file():
            raise IntegrityError("Unexpected Git controller hook or configuration type")
        values[str(path.relative_to(mirror))] = sha256_file(path)
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


@dataclass
class Workspace:
    path: Path
    base: str
    maintainer: tuple
    files: dict
    suffixes: dict
    refs: str
    config_hash: str
    pointer: bytes
    changed: tuple = ()
    scope_checks: int = 0


class Repository:
    def __init__(self, config, *, github=None):
        self.config = config
        self.github = github
        self.last_publication_proof = None
        self.cancel = None
        self.deadline = None
        self.config.automation_root.mkdir(parents=True, exist_ok=True)
        self.config.worktrees.mkdir(parents=True, exist_ok=True)
        self.config.scratch.mkdir(parents=True, exist_ok=True)

    def git(self, cycle, args, *, cwd, label, phase="repository", check=True, cancel=None):
        # Trusted Git processes use existing local Git credentials only. Model
        # processes execute separately with their credential environment filtered.
        timeout = 120 if self.deadline is None else max(0.01, min(120, self.deadline-time.monotonic()))
        return command_output(cycle, ["git", "--no-optional-locks", "-c", "core.autocrlf=false", *args], cwd=cwd,
                              label=label, phase=phase, check=check, cancel=cancel or self.cancel, timeout=timeout,
                              environment={"GIT_TERMINAL_PROMPT": "0"})

    def maintainer_status(self, cycle):
        cwd = self.config.repository
        _, url = self.git(cycle, ["remote", "get-url", "origin"], cwd=cwd, label="maintainer-origin")
        _, head = self.git(cycle, ["rev-parse", "HEAD"], cwd=cwd, label="maintainer-head")
        _, status = self.git(cycle, ["status", "--porcelain=v1", "--untracked-files=all"], cwd=cwd,
                             label="maintainer-status")
        if url.strip() != self.config.remote_url:
            raise RepositoryBlocked("Maintainer origin differs from the configured remote identity")
        if status:
            raise RepositoryBlocked("Maintainer checkout is dirty; isolated development suspended")
        return head.strip(), status

    def remote_head(self, cycle, branch=None, *, source=None):
        branch = branch or self.config.branch
        if not valid_ref(branch):
            raise RepositoryBlocked("Invalid remote branch")
        source = source or self.config.remote_url
        cwd = self.config.mirror if self.config.mirror.exists() else self.config.repository
        _, text = self.git(cycle, ["ls-remote", "--heads", source, f"refs/heads/{branch}"],
                           cwd=cwd, label=f"remote-head-{branch}")
        lines = text.strip().splitlines()
        if not lines:
            return None
        if len(lines) != 1:
            raise RepositoryBlocked("Ambiguous remote ref")
        fields = lines[0].split()
        if len(fields) != 2 or not SHA.fullmatch(fields[0]) or fields[1] != f"refs/heads/{branch}":
            raise RepositoryBlocked("Unexpected remote ref output")
        return fields[0]

    def _origin(self, cycle):
        _, remote = self.git(cycle, ["remote", "get-url", "origin"], cwd=self.config.mirror,
                             label="mirror-origin")
        if remote.strip() != self.config.remote_url:
            raise RepositoryBlocked("Controller mirror origin changed")

    def fetch_base(self, cycle):
        self.maintainer_status(cycle)
        expected = self.remote_head(cycle)
        if expected is None:
            raise RepositoryBlocked("Configured remote branch does not exist; maintainer must initialize it")
        if not self.config.mirror.exists():
            self.git(cycle, ["clone", "--bare", "--no-hardlinks", "--no-tags", self.config.remote_url,
                             self.config.mirror], cwd=self.config.automation_root, label="clone-controller-mirror")
        if self.config.mirror.is_symlink() or not self.config.mirror.is_dir():
            raise RepositoryBlocked("Mirror is not a controller-owned directory")
        self._origin(cycle)
        tracking = f"refs/remotes/origin/{self.config.branch}"
        self.git(cycle, ["fetch", "--no-tags", "origin", f"refs/heads/{self.config.branch}:{tracking}"],
                 cwd=self.config.mirror, label="fetch-fast-forward-base")
        _, tip = self.git(cycle, ["rev-parse", tracking], cwd=self.config.mirror, label="fetched-base")
        if tip.strip() != expected:
            raise RepositoryBlocked("Remote changed during acquisition")
        result, ancestor = self.git(cycle, ["merge-base", self.config.trusted_commit, expected],
                                    cwd=self.config.mirror, label="approved-checkpoint-ancestry", check=False)
        if result["status"] != "PASS" or ancestor.strip() != self.config.trusted_commit:
            raise RepositoryBlocked("Remote target lacks the approved trusted checkpoint")
        if self.config.publication_enabled and self.config.require_github_ci:
            from .github import GithubClient
            from .publication import verify_accepted_base
            client=self.github or GithubClient(self.config)
            client.preflight(cycle,self.config.publication_mode)
            verify_accepted_base(self.config,cycle,client,expected)
        return expected

    def refs(self, cycle):
        _, text = self.git(cycle, ["for-each-ref", "--format=%(refname) %(objectname)"],
                           cwd=self.config.mirror, label="mirror-ref-integrity")
        return text

    def create_workspace(self, cycle, base):
        maintainer = self.maintainer_status(cycle)
        path = self.config.worktrees / cycle.id
        if path.exists() or path.is_symlink():
            raise RepositoryBlocked("Candidate worktree already exists")
        self.git(cycle, ["worktree", "add", "--detach", path, base],
                 cwd=self.config.mirror, label="create-isolated-worktree")
        _, head = self.git(cycle, ["rev-parse", "HEAD"], cwd=path, label="candidate-base")
        _, status = self.git(cycle, ["status", "--porcelain=v1", "--untracked-files=all"],
                             cwd=path, label="clean-candidate-status")
        if head.strip() != base or status:
            raise RepositoryBlocked("Candidate did not start at a clean accepted base")
        _, files = self.git(cycle, ["ls-files", "-z"], cwd=path, label="tracked-baseline")
        names = [name for name in files.split("\0") if name]
        fingerprints = snapshot_files(path, names)
        suffixes = {name: suffix for name in names if name.endswith(".rs")
                    and (suffix := test_suffix(name, (path / name).read_bytes())) is not None}
        return Workspace(path, base, maintainer, fingerprints, suffixes, self.refs(cycle),
                         mirror_control_hash(self.config.mirror), (path / ".git").read_bytes())

    def changes(self, cycle, workspace, task):
        workspace.scope_checks += 1
        path = workspace.path
        _, head = self.git(cycle, ["rev-parse", "HEAD"], cwd=path, label="candidate-head-after-agent")
        if (head.strip() != workspace.base or self.refs(cycle) != workspace.refs
                or mirror_control_hash(self.config.mirror) != workspace.config_hash
                or (path / ".git").read_bytes() != workspace.pointer):
            raise IntegrityError("Agent changed Git HEAD, mirror refs/config or worktree identity")
        _, tracked = self.git(cycle, ["diff", "--no-renames", "--name-only", "-z", "HEAD"],
                              cwd=path, label="candidate-tracked-changes")
        _, untracked = self.git(cycle, ["ls-files", "--others", "--exclude-standard", "-z"],
                                cwd=path, label="candidate-new-files")
        _, ignored = self.git(cycle, ["ls-files", "--others", "--ignored", "--exclude-standard", "-z"],
                              cwd=path, label="candidate-ignored-paths")
        changed = sorted({item for item in (tracked + untracked).split("\0") if item})
        ignored_paths = [item for item in ignored.split("\0") if item]
        self.git(cycle, ["diff", "--binary", "HEAD", "--"], cwd=path, label="attempted-patch")
        # Preserve untracked attempted source before deciding whether to reject.
        for name in sorted(set(untracked.split("\0")) - {""}):
            if safe_path(name):
                item = path / name
                if item.is_file() and not item.is_symlink() and item.resolve().is_relative_to(path.resolve()):
                    try:
                        item.stat()
                        if item.stat().st_size <= cycle.store.policy.max_line_bytes:
                            cycle.capture(item, f"candidate/scope-{workspace.scope_checks}/untracked/{name}")
                        else:
                            cycle.event("large_untracked_artifact", {"path": name, "sha256": sha256_file(item),
                                        "bytes": item.stat().st_size}, severity="WARNING")
                    except (UnicodeError, OSError):
                        cycle.event("untracked_capture_unavailable", {"path": name}, severity="WARNING")
        for name in ignored_paths:
            if protected(name) or not (name.startswith(BUILD_PREFIXES) or "__pycache__/" in name or name.endswith(".pyc")):
                raise IntegrityError(f"Prohibited ignored candidate path: {name}")
        for name in changed:
            if not safe_path(name) or protected(name) or not allowed(name, task.allowed_paths):
                raise IntegrityError(f"Candidate modified a prohibited or unrelated path: {name}")
            target = path / name
            if not target.is_file() or target.is_symlink() or not target.resolve().is_relative_to(path.resolve()):
                raise IntegrityError(f"Unsupported deletion, symlink or file type: {name}")
            if name in workspace.files and bool(target.stat().st_mode & stat.S_IXUSR) != workspace.files[name]["executable"]:
                raise IntegrityError(f"Unexpected executable-mode change: {name}")
            if target.stat().st_size > 4 * 1024 * 1024:
                raise IntegrityError(f"Unexpectedly large source change: {name}")
            data = target.read_bytes()
            if b"\0" in data:
                raise IntegrityError(f"Binary candidate source not permitted: {name}")
            text = data.decode("utf-8")
            if cycle.redactor().text(text) != text:
                raise IntegrityError(f"Credential-like material in candidate: {name}")
            if name.startswith("tests/"):
                if name in workspace.files:
                    raise IntegrityError(f"Existing test baseline changed: {name}")
                if re.search(r"pytest\.(?:skip|xfail)|pytest\.mark\.(?:skip|skipif|xfail)|#\[ignore", text):
                    raise IntegrityError(f"Skipped or expected-failure test introduced: {name}")
            if name in workspace.suffixes and workspace.suffixes[name] not in data:
                raise IntegrityError(f"Existing embedded Rust test baseline changed: {name}")
        # Existing protected files must match original bytes including metadata.
        for name, original in workspace.files.items():
            if name not in changed:
                current = snapshot_files(path, [name])[name]
                if current != original:
                    raise IntegrityError(f"Unreported tracked file change: {name}")
        workspace.changed = tuple(changed)
        production = [name for name in changed if allowed(name, task.implementation_paths)]
        new_tests = [name for name in changed if name.startswith("tests/") and name not in workspace.files]
        semantic_change = False
        for name in production:
            candidate = (path / name).read_text(encoding="utf-8")
            if name not in workspace.files:
                semantic_change |= bool(candidate.strip())
            else:
                _, original = self.git(cycle, ["show", f"{workspace.base}:{name}"], cwd=path,
                                       label="compare-production-content")
                semantic_change |= re.sub(r"\s+", "", candidate) != re.sub(r"\s+", "", original)
        substantive = bool(semantic_change and new_tests)
        cycle.event("candidate_scope", {"changed": changed, "production": production,
                     "new_tests": new_tests, "substantive": substantive})
        return substantive

    def candidate_fingerprint(self, workspace):
        files = snapshot_files(workspace.path, sorted(set(workspace.files) | set(workspace.changed)))
        return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()

    def commit(self, cycle, workspace, task):
        if self.maintainer_status(cycle) != workspace.maintainer:
            raise RepositoryBlocked("Maintainer checkout changed during candidate verification")
        if not workspace.changed:
            raise IntegrityError("Cannot commit an empty upgrade")
        self.git(cycle, ["add", "--", *workspace.changed], cwd=workspace.path, label="stage-verified-files")
        _, staged = self.git(cycle, ["diff", "--cached", "--name-only", "-z"], cwd=workspace.path,
                             label="verified-index-paths")
        if set(staged.split("\0")) - {""} != set(workspace.changed):
            raise IntegrityError("Verified staged path set changed")
        self.git(cycle, ["diff", "--cached", "--check"], cwd=workspace.path, label="verified-diff-check")
        self.git(cycle, ["diff", "--cached", "--binary"], cwd=workspace.path, label="verified-full-patch")
        self.git(cycle, ["commit", "-m",
                         f"feat: {task.title} ({task.id}, cycle {cycle.id})"],
                 cwd=workspace.path, label="commit-verified-upgrade")
        _, commit = self.git(cycle, ["rev-parse", "HEAD"], cwd=workspace.path, label="verified-commit")
        _, parent = self.git(cycle, ["rev-parse", "HEAD^"], cwd=workspace.path, label="verified-parent")
        if not SHA.fullmatch(commit.strip()) or parent.strip() != workspace.base:
            raise IntegrityError("Verified commit has unexpected ancestry")
        return commit.strip()

    def publish(self, cycle, pending):
        """One bounded publication/reconciliation attempt; never force push."""
        candidate = pending["candidate_commit"]
        base = pending["base_commit"]
        if not self.config.publication_enabled:
            return "DISABLED", None
        self.last_publication_proof = None
        if self.config.require_github_ci:
            from .publication import GithubPublisher
            try:
                return GithubPublisher(self,self.github).publish(cycle,pending)
            except (ValueError,TypeError,KeyError) as error:
                raise RepositoryBlocked("Malformed CI or publication evidence; target publication suspended") from error
        self.maintainer_status(cycle)
        self._origin(cycle)
        tip = self.remote_head(cycle)
        if tip is None:
            raise RepositoryBlocked("Target branch disappeared")
        if self.config.publication_mode == "direct":
            if tip == candidate:
                return "ACCEPTED", candidate
            if tip != base:
                raise RepositoryBlocked("Remote target advanced; verified pending commit preserved")
            result, _ = self.git(cycle, ["push", "--atomic", "origin", f"{candidate}:refs/heads/{self.config.branch}"],
                                cwd=self.config.mirror, label="publish-fast-forward", check=False)
            confirmed = self.remote_head(cycle)
            if confirmed == candidate:
                return ("ACCEPTED" if result["status"] == "PASS" else "AMBIGUOUS_ACCEPTED"), candidate
            if confirmed != base:
                raise RepositoryBlocked("Unexpected remote change during publication")
            return "FAILED", None
        # Merge mode publishes only a unique staging ref, then waits for the
        # exact candidate SHA in target ancestry through external PR/CI review.
        tracking = f"refs/remotes/origin/{self.config.branch}"
        self.git(cycle, ["fetch", "--no-tags", "origin", f"refs/heads/{self.config.branch}:{tracking}"],
                 cwd=self.config.mirror, label="fetch-target-for-merge")
        _, fetched = self.git(cycle, ["rev-parse", tracking], cwd=self.config.mirror, label="fetched-merge-target")
        if fetched.strip() != tip or self.remote_head(cycle) != tip:
            raise RepositoryBlocked("Remote target changed during merge confirmation")
        _, ancestor = self.git(cycle, ["merge-base", candidate, tracking], cwd=self.config.mirror,
                               label="confirm-candidate-in-target-history")
        if ancestor.strip() == candidate:
            return "ACCEPTED", candidate
        staging = f"{self.config.staging_prefix}/{pending['cycle_id']}"
        staged = self.remote_head(cycle, staging)
        if staged is not None:
            if staged != candidate:
                raise RepositoryBlocked("Staging branch identity changed")
            return "WAITING_MERGE", None
        if tip != base:
            raise RepositoryBlocked("Target advanced before staging; verified commit preserved")
        result, _ = self.git(cycle, ["push", "--atomic", "origin", f"{candidate}:refs/heads/{staging}"],
                            cwd=self.config.mirror, label="publish-unique-staging-ref", check=False)
        staged = self.remote_head(cycle, staging)
        if staged == candidate:
            return "WAITING_MERGE" if result["status"] == "PASS" else "FAILED", None
        if staged is not None:
            raise RepositoryBlocked("Unexpected staging ref")
        return "FAILED", None

    def cleanup(self, cycle, path, *, failed):
        if path is None or not path.exists() or (failed and self.config.retain_failed_worktrees):
            return
        if (path.parent.resolve() != self.config.worktrees.resolve() or path.is_symlink()
                or not re.fullmatch(r"[0-9a-f]{32}", path.name)):
            raise RepositoryBlocked("Refusing cleanup outside the disposable worktree root")
        args = ["worktree", "remove"]
        if failed:
            args.append("--force")
        self.git(cycle, [*args, path], cwd=self.config.mirror, label="remove-owned-worktree")
