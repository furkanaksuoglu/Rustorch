"""Validated controller configuration and a small trusted roadmap queue."""

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
import re
import os
import shutil
import tomllib
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

MODEL = "gpt-6.2-sol"
EFFORT = "high"
SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")
TASK_ID = re.compile(r"[a-z0-9][a-z0-9_-]*")


def valid_ref(value):
    return bool(REF.fullmatch(value) and ".." not in value and "//" not in value
                and not value.endswith(("/", ".", ".lock")) and not value.startswith("refs/"))


def path_value(value):
    return Path(value).expanduser().resolve()


def tool_path(value):
    # Keep the virtual-environment executable path rather than dereferencing
    # its interpreter symlink to the base Python installation.
    return Path(value).expanduser().absolute()


def configured_tool(value, name, repository):
    if value != "auto":
        return tool_path(value)
    if name in ("python", "maturin"):
        executable = name + (".exe" if os.name == "nt" else "")
        return repository / ".venv" / ("Scripts" if os.name == "nt" else "bin") / executable
    executable = shutil.which(name + ".exe") if os.name == "nt" else shutil.which(name)
    if executable is None:
        raise ValueError(f"Executable not found on PATH: {name}")
    return tool_path(executable)


@dataclass(frozen=True)
class Policy:
    timezone: str = "Europe/Istanbul"
    weekday_limit: int = 2
    holidays: tuple[str, ...] = ()
    cycle_timeout_seconds: int = 3600
    command_timeout_seconds: int = 600
    unknown_initial_seconds: int = 3600
    unknown_max_seconds: int = 43200
    failure_initial_seconds: int = 300
    failure_max_seconds: int = 3600
    max_task_failures: int = 3
    max_infrastructure_failures: int = 3
    publication_poll_seconds: int = 900
    publication_timeout_seconds: int = 172800
    idle_poll_seconds: int = 30

    def __post_init__(self):
        if self.timezone != "Europe/Istanbul":
            raise ValueError("The operating calendar must use Europe/Istanbul")
        ZoneInfo(self.timezone)
        if self.weekday_limit != 2:
            raise ValueError("The configured weekday target is two published upgrades")
        for holiday in self.holidays:
            date.fromisoformat(holiday)
        fields = (self.cycle_timeout_seconds, self.command_timeout_seconds,
                  self.unknown_initial_seconds, self.unknown_max_seconds,
                  self.failure_initial_seconds, self.failure_max_seconds,
                  self.max_task_failures, self.max_infrastructure_failures,
                  self.publication_poll_seconds, self.publication_timeout_seconds, self.idle_poll_seconds)
        if any(type(value) is not int or value <= 0 for value in fields):
            raise ValueError("Timing and failure limits must be positive integers")
        if self.unknown_initial_seconds < 3600 or self.unknown_max_seconds < self.unknown_initial_seconds:
            raise ValueError("Unknown-limit retry must start at least one hour and increase")
        if self.unknown_max_seconds > 43200 or self.failure_max_seconds < self.failure_initial_seconds:
            raise ValueError("Backoff limits are inconsistent")


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    acceptance: tuple[str, ...]
    allowed_paths: tuple[str, ...]
    differential_prefixes: tuple[str, ...]
    implementation_paths: tuple[str, ...] = ("src/",)
    depends_on: tuple[str, ...] = ()
    reference_apis: tuple[str, ...] = ()
    candidate_members: tuple[str, ...] = ()

    def __post_init__(self):
        if not TASK_ID.fullmatch(self.id) or not self.title or not self.acceptance:
            raise ValueError("A task requires a unique identifier and acceptance criteria")
        if not self.allowed_paths or not self.differential_prefixes or not self.implementation_paths:
            raise ValueError("A task needs explicit allowed paths, implementation paths and oracle case prefixes")
        for value in (*self.allowed_paths, *self.implementation_paths):
            path = Path(value)
            if path.is_absolute() or ".." in path.parts or value.startswith(".") or "*" in value:
                raise ValueError(f"Unsafe task path: {value}")


@dataclass(frozen=True)
class Config:
    repository: Path
    automation_root: Path
    remote_url: str
    branch: str
    trusted_commit: str
    python: Path
    maturin: Path
    codex: Path
    publication_enabled: bool
    publication_mode: str
    staging_prefix: str = "rustorch-candidate"
    direct_branch_approved: bool = False
    # A merge-mode target is accepted only when the exact candidate commit
    # occurs in its history. The maintainer's branch protection/PR CI owns merging.
    policy: Policy = field(default_factory=Policy)
    retain_failed_worktrees: bool = True
    min_free_bytes: int = 256 * 1024 * 1024
    max_cycle_bytes: int = 1024 * 1024 * 1024
    alert_runtime_bytes: int = 20 * 1024 * 1024 * 1024
    mock: bool = False
    require_github_ci: bool = False
    billing_guard_confirmed: bool = False

    def __post_init__(self):
        if self.repository.resolve() == self.automation_root.resolve() or self.automation_root.resolve().is_relative_to(self.repository.resolve()):
            raise ValueError("Automation storage must be outside the maintainer checkout")
        if self.repository.resolve().is_relative_to(self.automation_root.resolve()):
            raise ValueError("The maintainer checkout must be outside automation storage")
        if not valid_ref(self.branch) or not valid_ref(self.staging_prefix):
            raise ValueError("Invalid configured Git branch/prefix")
        if not SHA.fullmatch(self.trusted_commit):
            raise ValueError("Pin an exact reviewed trusted commit SHA")
        if any(type(value) is not bool for value in (self.publication_enabled,self.direct_branch_approved,
                                                       self.require_github_ci,self.billing_guard_confirmed)):
            raise ValueError("Publication authorization must be explicit boolean configuration")
        if self.publication_mode not in ("merge", "direct"):
            raise ValueError("Unknown publication mode")
        if self.publication_enabled and self.publication_mode == "direct" and not self.direct_branch_approved:
            raise ValueError("Direct publication needs an explicitly approved unprotected dedicated branch")
        if self.publication_enabled and self.publication_mode == "direct" and not self.mock and self.branch in ("main", "master"):
            raise ValueError("Direct publication must use a dedicated branch; protected targets use merge mode")
        if not self.mock and self.publication_enabled and not self.require_github_ci:
            raise ValueError("Production publication requires independent GitHub CI")
        if not self.mock and self.publication_enabled and not self.billing_guard_confirmed:
            raise ValueError("Confirm the actual GitHub zero-overage budget and CI authorization before publishing")
        if self.require_github_ci:
            if self.staging_prefix != "rustorch-candidate":
                raise ValueError("Staging prefix must match the reviewed CI trigger")
            if self.publication_enabled and not self.mock and self.publication_mode == "direct" and not self.branch.startswith("rustorch-verified/"):
                raise ValueError("Direct publication requires a rustorch-verified/ branch")
        if not self.mock:
            parsed = urlsplit(self.remote_url)
            if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query or parsed.fragment or not parsed.hostname:
                raise ValueError("Use a credential-free HTTPS repository identity")
            if os.name == "nt" and self.codex.suffix.lower() != ".exe":
                raise ValueError("Configure the native Codex .exe on Windows; command-shell wrappers are unsafe for agent prompts")
        if min(self.min_free_bytes, self.max_cycle_bytes, self.alert_runtime_bytes) <= 0:
            raise ValueError("Storage policy must be positive")

    @property
    def trusted(self):
        return self.automation_root / "trusted" / self.trusted_commit

    @property
    def logs(self):
        return self.automation_root / "logs"

    @property
    def state_dir(self):
        return self.automation_root / "state"

    @property
    def mirror(self):
        return self.automation_root / "mirror.git"

    @property
    def worktrees(self):
        return self.automation_root / "worktrees"

    @property
    def scratch(self):
        return self.automation_root / "scratch"

    @classmethod
    def load(cls, path):
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        agent = raw["codex"]
        if agent["model"] != MODEL or agent["reasoning_effort"] != EFFORT or agent["authentication"] != "chatgpt":
            raise ValueError("The operating contract requires gpt-6.2-sol, high, existing ChatGPT authentication")
        if raw["retention"]["delete_automatically"] is not False:
            raise ValueError("Automatic evidence deletion is not permitted")
        policy = dict(raw["scheduler"])
        policy["holidays"] = tuple(policy.get("holidays", ()))
        publication = raw["publication"]
        repository = path_value(raw["repository"]["path"])
        return cls(repository, path_value(raw["storage"]["automation_root"]),
                   raw["repository"]["remote_url"], raw["repository"]["branch"], raw["repository"]["trusted_commit"],
                   configured_tool(raw["tools"]["python"], "python", repository),
                   configured_tool(raw["tools"]["maturin"], "maturin", repository),
                   configured_tool(agent["executable"], "codex", repository),
                   publication["enabled"], publication["mode"],
                   publication.get("staging_prefix", "rustorch-candidate"),
                   publication.get("direct_branch_approved", False), Policy(**policy),
                   raw["retention"].get("retain_failed_worktrees", True),
                   raw["storage"]["min_free_bytes"], raw["storage"]["max_cycle_bytes"], raw["storage"]["alert_runtime_bytes"],
                   require_github_ci=publication.get("require_github_ci", True),
                   billing_guard_confirmed=publication.get("billing_guard_confirmed", False))


def load_tasks(path):
    payload = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    tasks = []
    for raw in payload["task"]:
        fields = dict(raw)
        for key in ("acceptance", "allowed_paths", "differential_prefixes", "implementation_paths", "depends_on", "reference_apis", "candidate_members"):
            if key in fields:
                fields[key] = tuple(fields[key])
        tasks.append(Task(**fields))
    ids = {task.id for task in tasks}
    if len(ids) != len(tasks) or any(set(task.depends_on) - ids or task.id in task.depends_on for task in tasks):
        raise ValueError("Invalid roadmap dependencies or duplicate tasks")
    available = set()
    pending = list(tasks)
    while pending:
        eligible = [task for task in pending if set(task.depends_on) <= available]
        if not eligible:
            raise ValueError("Roadmap dependency cycle")
        available.update(task.id for task in eligible)
        pending = [task for task in pending if task not in eligible]
    return tasks
