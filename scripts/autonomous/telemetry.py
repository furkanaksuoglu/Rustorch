"""Trusted, bounded observability for manual or future controller-owned cycles.

This module performs local logging only. Scheduling and publication are
separate controller responsibilities.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from uuid import uuid4
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

from .ledger import (FileLock, IntegrityError, Ledger, atomic_bytes, atomic_json,
                     canonical, private_directory, sha256_file, sync_directory, utc_now)

OUTCOMES = frozenset({
    "PASS", "NO_OP", "QUOTA_5H", "QUOTA_WEEKLY", "QUOTA_BOTH", "QUOTA_UNKNOWN",
    "TIMEOUT", "AGENT_ERROR", "BASELINE_FAILED", "INTEGRITY_VIOLATION",
    "VERIFICATION_FAILED", "PERFORMANCE_REGRESSION", "PUBLISH_FAILED",
    "INTERRUPTED", "BLOCKED",
})
SCHEMA_VERSION = 1
_AGENT_START_GATE = """
import os, subprocess, sys
if sys.stdin.buffer.read(1) != b"1":
    raise SystemExit(125)
sys.stdin.close()
args = sys.argv[1:]
if os.name == "nt":
    raise SystemExit(subprocess.call(args, stdin=subprocess.DEVNULL))
descriptor = os.open(os.devnull, os.O_RDONLY)
if descriptor != 0:
    os.dup2(descriptor, 0)
    os.close(descriptor)
os.set_inheritable(0, True)
os.execvpe(args[0], args, os.environ)
"""
_SECRET_KEY = re.compile(
    r"(?i)(?:[a-z0-9]+[_-])*(?:api[_-]?key|(?:secret[_-]?)?access[_-]?key(?:[_-]?id)?|"
    r"(?:access|session|refresh|auth)[_-]?token|token|password|passwd|"
    r"secret|private[_-]?key|credentials?|authorization)"
)
_TEXT_PATTERNS = (
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9_]{12,}|github_pat_[A-Za-z0-9_]{12,})\b"),
    re.compile(r"(?i)(?<=://)[^\s/@]+@"),
    re.compile(r"(?i)(?<=bearer )[^\s,;\"']+"),
    re.compile(r"(?i)(?<=basic )[^\s,;\"']+"),
)
_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:[a-z0-9]+[_-])*(?:api[_-]?key|(?:secret[_-]?)?access[_-]?key(?:[_-]?id)?|access[_-]?token|token|password|"
    r"passwd|secret|private[_-]?key|credentials?|authorization|auth[_-]?token)"
    r"[\"']?\s*[:=]\s*)(?:\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s,;}]+)"
)
_PEM_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_PEM_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY-----")


class StorageBlocked(RuntimeError):
    """The configured evidence storage budget would be violated."""


class LoggingFailure(RuntimeError):
    """A command could not be safely recorded."""


class Redactor:
    """Sanitize before persistence, including complete PEM blocks and JSON keys."""

    def __init__(self, environment=None, extra_secrets=()):
        values = (environment if environment is not None else os.environ)
        secrets = {value for value in extra_secrets if value}
        for name, value in values.items():
            if _SECRET_KEY.fullmatch(name) and value:
                secrets.add(value)
                secrets.update(part for part in value.splitlines() if part)
        self.secrets = sorted(secrets, key=len, reverse=True)
        self.count = 0
        self.in_private_key = False

    def _replace(self, pattern, text, replacement):
        text, count = pattern.subn(replacement, text)
        self.count += count
        return text

    def line(self, text):
        if self.in_private_key or _PEM_BEGIN.search(text):
            self.in_private_key = not bool(_PEM_END.search(text))
            self.count += 1
            return "[REDACTED_PRIVATE_KEY]" + ("\n" if text.endswith("\n") else "")
        for secret in self.secrets:
            count = text.count(secret)
            if count:
                self.count += count
                text = text.replace(secret, "[REDACTED]")
        for pattern in _TEXT_PATTERNS:
            text = self._replace(pattern, text, "[REDACTED]")
        return self._replace(_ASSIGNMENT, text, r"\1[REDACTED]")

    def text(self, text):
        return "".join(self.line(line) for line in text.splitlines(keepends=True))

    def value(self, value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                safe_key = self.text(str(key))
                if _SECRET_KEY.fullmatch(str(key)):
                    self.count += 1
                    result[safe_key] = "[REDACTED]"
                else:
                    result[safe_key] = self.value(item)
            return result
        if isinstance(value, (tuple, list)):
            return [self.value(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value

    def argv(self, argv):
        output = []
        redact_next = False
        for argument in map(str, argv):
            if redact_next:
                self.count += 1
                output.append("[REDACTED]")
                redact_next = False
            else:
                output.append(self.text(argument))
                redact_next = argument.startswith("--") and bool(_SECRET_KEY.fullmatch(argument[2:]))
        return output


@dataclass(frozen=True)
class StoragePolicy:
    min_free_bytes: int = 256 * 1024 * 1024
    max_cycle_bytes: int = 1024 * 1024 * 1024
    alert_runtime_bytes: int = 20 * 1024 * 1024 * 1024
    max_line_bytes: int = 4 * 1024 * 1024

    def __post_init__(self):
        if min(self.min_free_bytes, self.max_cycle_bytes, self.alert_runtime_bytes,
               self.max_line_bytes) < 1:
            raise ValueError("Storage limits must be positive")


def tree_bytes(path):
    return sum(item.stat().st_size for item in Path(path).rglob("*")
               if item.is_file() and not item.is_symlink())


def _safe_relative(name):
    path = Path(name)
    if path.is_absolute() or not path.parts or any(part in ("..", ".") for part in path.parts):
        raise ValueError(f"Invalid artifact path: {name}")
    return path


def _private_file(path):
    private_directory(path.parent)
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                             getattr(os, "O_NOFOLLOW", 0), 0o600), "wb")


def _signal_group(process, number, patience=1.0):
    """Signal a POSIX process group; return False when the group no longer exists."""
    deadline = time.monotonic() + patience
    while True:
        try:
            os.killpg(process.pid, number)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # macOS reports EPERM while only exited, unreaped members remain. Reap ours and
            # wait for the group to vanish; a member that outlasts this is a real error.
            process.poll()
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _kill_group(process, job=None):
    if os.name == "nt":
        if job is not None:
            job.close()
            if process.poll() is None:
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            if process.poll() is not None:
                return
        # A Windows process group receives a console break when available.
        # taskkill also terminates descendants of non-console child processes.
        if process.poll() is not None:
            return
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        except OSError:
            pass
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.kill()
        return
    if not _signal_group(process, signal.SIGTERM):
        return
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    _signal_group(process, signal.SIGKILL)


def process_group_alive(pid):
    """Conservative liveness check for an unresolved recorded process."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER: no such PID
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def junit_summary(path):
    """Preserve executed, failed, skipped and empty test-suite distinctions."""
    root = ElementTree.parse(path).getroot()
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for case in root.iter("testcase"):
        if case.find("error") is not None:
            counts["errors"] += 1
        elif case.find("failure") is not None:
            counts["failed"] += 1
        elif case.find("skipped") is not None:
            counts["skipped"] += 1
        else:
            counts["passed"] += 1
    counts["total"] = sum(counts.values())
    status = ("FAIL" if counts["failed"] or counts["errors"] else
              "BLOCKED" if not counts["passed"] else "PARTIAL" if counts["skipped"] else "PASS")
    return {**counts, "status": status}


class Store:
    """A caller-selected trusted log directory with durable engineering history."""

    def __init__(self, root, *, timezone_name="Europe/Istanbul", policy=None, environment=None):
        self.root = Path(root).resolve()
        self.runtime = private_directory(self.root / "runtime")
        self.state = private_directory(self.root / "state")
        self.locks = private_directory(self.state / "locks")
        self.archives = private_directory(self.runtime / "archives")
        self.policy = policy or StoragePolicy()
        self.zone = ZoneInfo(timezone_name)
        self.timezone_name = timezone_name
        self.environment = dict(os.environ if environment is None else environment)

    def redactor(self, extra_environment=None):
        return Redactor({**self.environment, **(extra_environment or {})})

    def ledger(self, name):
        paths = {"cycles": self.root / "cycles" / "index.jsonl",
                 "benchmarks": self.root / "benchmark_history.jsonl",
                 "regressions": self.root / "regression_history.jsonl",
                 "incidents": self.root / "incidents.jsonl",
                 "compatibility": self.root / "compatibility_history.jsonl"}
        if name not in paths:
            raise ValueError(f"Unknown official ledger: {name}")
        return Ledger(paths[name], self.locks / f"{name}.lock")

    def check_storage(self, *, cycle_bytes=0):
        usage = shutil.disk_usage(self.root)
        if usage.free < self.policy.min_free_bytes:
            raise StorageBlocked(f"Free log storage {usage.free} is below {self.policy.min_free_bytes}")
        if cycle_bytes > self.policy.max_cycle_bytes:
            raise StorageBlocked(f"Cycle log budget {self.policy.max_cycle_bytes} bytes exceeded")
        return {"total_bytes": usage.total, "free_bytes": usage.free, "cycle_bytes": cycle_bytes}

    def incident(self, cycle_id, category, data, *, event_id=None, severity="WARNING"):
        redactor = self.redactor()
        return self.ledger("incidents").append(event_id or f"{cycle_id}:{category}:{uuid4().hex}",
            cycle_id, category, redactor.value(data), severity=severity)

    def begin(self, task_id, *, branch, base_commit, tool_versions=None,
              scheduler_decision=None, now=None, kind="manual", cycle_id=None):
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("Cycle start must have a timezone")
        now = now.astimezone(timezone.utc)
        cycle_id = cycle_id or uuid4().hex
        if not re.fullmatch(r"[0-9a-f]{32}", cycle_id):
            raise ValueError("Cycle identity must be a UUID hex string")
        try:
            storage = self.check_storage()
        except StorageBlocked as error:
            self.incident(cycle_id, "storage_blocked", {"message": str(error)}, severity="ERROR")
            raise
        local_date = now.astimezone(self.zone).date().isoformat()
        path = self.runtime / local_date / f"{now.strftime('%Y%m%dT%H%M%SZ')}_{cycle_id}"
        path.mkdir(parents=True, exist_ok=False, mode=0o700)
        lock = FileLock(self.locks / f"cycle-{cycle_id}.lock")
        lock.acquire()
        try:
            metadata = self.redactor().value({
                "schema_version": SCHEMA_VERSION, "cycle_id": cycle_id,
                "task_id": task_id, "kind": kind, "started_utc": now.isoformat(),
                "local_start_date": local_date, "timezone": self.timezone_name,
                "branch": branch, "base_commit": base_commit,
                "tool_versions": tool_versions or {}, "scheduler_decision": scheduler_decision or "manual",
                "storage_policy": asdict(self.policy), "storage_at_start": storage,
            })
            atomic_json(path / "metadata.json", metadata)
            cycle = Cycle(self, path, metadata, lock)
            cycle.event("cycle_started", {"storage": storage})
            total = tree_bytes(self.runtime)
            if total >= self.policy.alert_runtime_bytes:
                self.incident(cycle_id, "storage_alert", {"runtime_bytes": total,
                              "alert_bytes": self.policy.alert_runtime_bytes},
                              event_id=f"{cycle_id}:storage-alert")
            return cycle
        except BaseException:
            lock.release()
            raise

    def cycles(self):
        for path in sorted(self.runtime.glob("*/*/metadata.json")):
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if metadata.get("schema_version") == SCHEMA_VERSION and metadata.get("cycle_id"):
                yield path.parent, metadata

    def recover(self):
        """Replay terminal summaries and seal interrupted inactive cycles."""
        repaired = []
        for name in ("cycles", "benchmarks", "regressions", "incidents", "compatibility"):
            if self.ledger(name).recover_tail(self.state / "recovered-tails", self.redactor().text):
                repaired.append(f"ledger:{name}")
        indexed = {record["event_id"] for record in self.ledger("cycles").read()}
        for path, metadata in self.cycles():
            cycle_id = metadata["cycle_id"]
            lock = FileLock(self.locks / f"cycle-{cycle_id}.lock")
            if not lock.acquire(blocking=False):
                continue
            cycle = Cycle(self, path, metadata, lock)
            try:
                if (path / "result.json").exists():
                    result = cycle.verify()
                    if f"{cycle_id}:result" not in indexed:
                        cycle.index_result(result)
                        repaired.append(cycle_id)
                    continue
                for ledger in (cycle.commands, cycle.events):
                    ledger.recover_tail(self.state / "recovered-tails", self.redactor().text)
                records = cycle.commands.read()
                started = {r["data"]["command_id"]: r for r in records if r["kind"] == "command_started"}
                terminal = {r["data"]["command_id"] for r in records
                            if r["kind"] in ("command_finished", "command_interrupted")}
                for command_id in sorted(started.keys() - terminal):
                    cycle.commands.append(f"{command_id}:interrupted", cycle_id, "command_interrupted",
                                          {"command_id": command_id, "exit_code": None,
                                           "status": "INTERRUPTED", "ended_utc": utc_now()},
                                          severity="WARNING")
                self.incident(cycle_id, "interrupted_cycle", {"reason": "inactive cycle lacked terminal result"},
                              event_id=f"{cycle_id}:interrupted")
                cycle.finish("INTERRUPTED", {"reason": "recovered inactive cycle; exit status unknown"})
                repaired.append(cycle_id)
            finally:
                lock.release()
        return repaired

    def archive(self, cycle_path):
        """Copy a sealed cycle into a verified gzip archive; retain originals."""
        cycle_path = Path(cycle_path).resolve()
        if not cycle_path.is_relative_to(self.runtime):
            raise ValueError("Cycle archive path must be within trusted runtime")
        metadata = json.loads((cycle_path / "metadata.json").read_text(encoding="utf-8"))
        lock = FileLock(self.locks / f"cycle-{metadata['cycle_id']}.lock")
        with lock:
            cycle = Cycle(self, cycle_path, metadata, lock)
            cycle.verify()
            storage = self.check_storage()
            destination = self.archives / f"{cycle.id}.tar.gz"
            if destination.exists():
                self.verify_archive(destination, cycle_path)
            else:
                estimate = tree_bytes(cycle_path) + 1024 * 1024
                if storage["free_bytes"] - estimate < self.policy.min_free_bytes:
                    raise StorageBlocked("Insufficient space for an archive while retaining its originals")
                descriptor, temporary = tempfile.mkstemp(prefix=".archive-", dir=self.archives)
                os.close(descriptor)
                temporary = Path(temporary)
                try:
                    with tarfile.open(temporary, "w:gz") as archive:
                        for item in sorted(cycle_path.rglob("*")):
                            if item.is_symlink():
                                raise IntegrityError("Symlinks are forbidden in cycle archives")
                            if item.is_file():
                                archive.add(item, arcname=item.relative_to(cycle_path).as_posix(), recursive=False)
                    self.verify_archive(temporary, cycle_path)
                    with temporary.open("r+b") as handle:
                        os.fsync(handle.fileno())
                    os.link(temporary, destination)
                    sync_directory(destination.parent)
                finally:
                    temporary.unlink(missing_ok=True)
            self.incident(cycle.id, "archive_created", {"archive": str(destination.relative_to(self.root)),
                          "sha256": sha256_file(destination), "originals_retained": True},
                          event_id=f"{cycle.id}:archive", severity="INFO")
            return destination

    @staticmethod
    def verify_archive(archive_path, cycle_path):
        originals = {p.relative_to(cycle_path).as_posix(): sha256_file(p)
                     for p in cycle_path.rglob("*") if p.is_file()}
        seen = set()
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive:
                if not member.isfile() or member.name in seen or member.name not in originals:
                    raise IntegrityError("Unexpected archive member")
                handle = archive.extractfile(member)
                digest = hashlib.sha256()
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
                if digest.hexdigest() != originals[member.name]:
                    raise IntegrityError("Archive content hash mismatch")
                seen.add(member.name)
        if seen != originals.keys():
            raise IntegrityError("Archive member set is incomplete")


class Cycle:
    def __init__(self, store, path, metadata, lock):
        self.store, self.path, self.metadata, self.lock = store, Path(path), metadata, lock
        self.id = metadata["cycle_id"]
        self.commands = Ledger(self.path / "commands.jsonl", store.locks / f"{self.id}-commands.lock")
        self.events = Ledger(self.path / "scheduler.jsonl", store.locks / f"{self.id}-events.lock")
        self._bytes = tree_bytes(self.path)
        self._count_lock = threading.Lock()
        self._finished = (self.path / "result.json").exists()
        self._secret_values = set(store.redactor().secrets)

    def redactor(self, environment=None):
        return Redactor({**self.store.environment, **(environment or {})}, self._secret_values)

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        try:
            if not self._finished:
                failed = any(row["kind"] == "command_finished" and row["data"]["status"] != "PASS"
                             for row in self.commands.read())
                outcome = "INTERRUPTED" if error_type else "VERIFICATION_FAILED" if failed else "NO_OP"
                self.finish(outcome, {"reason": str(error) if error else "no explicit terminal outcome"})
        finally:
            self.lock.release()

    def event(self, kind, data, *, severity="INFO", event_id=None):
        if self._finished:
            raise IntegrityError("Cannot append to a sealed cycle")
        redactor = self.redactor()
        return self.events.append(event_id or f"{self.id}:{uuid4().hex}", self.id, kind,
                                  redactor.value(data), severity=severity)

    def bind_base(self, commit):
        """Set the remotely acquired base exactly once after the start record."""
        if self._finished or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
            raise IntegrityError("Invalid or sealed acquired base")
        existing = self.path / "base.json"
        value = {"base_commit": commit}
        if existing.exists():
            if json.loads(existing.read_text(encoding="utf-8")) != value:
                raise IntegrityError("Cycle base identity cannot change")
            return
        if self.metadata["base_commit"] is not None and self.metadata["base_commit"] != commit:
            raise IntegrityError("Acquired base differs from reserved base")
        atomic_json(existing, value)
        self.event("base_acquired", value, event_id=f"{self.id}:base")

    def base_commit(self):
        path = self.path / "base.json"
        return json.loads(path.read_text(encoding="utf-8"))["base_commit"] if path.exists() else self.metadata["base_commit"]

    def _charge(self, size):
        with self._count_lock:
            self._bytes += size
            self.store.check_storage(cycle_bytes=self._bytes)

    def _write(self, output, text):
        payload = text.encode("utf-8")
        self._charge(len(payload))
        output.write(payload)
        output.flush()

    def run(self, argv, *, cwd, phase="candidate", label=None, timeout=300,
            environment=None, agent=False, cancel=None, isolate_credentials=False):
        """Capture both streams, exit/timeout/cancel, and optional JSON agent events."""
        if self._finished:
            raise IntegrityError("Cannot run commands in a sealed cycle")
        if not argv or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("A command and positive timeout are required")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", phase):
            raise ValueError("A phase must be a single safe identifier")
        phase_path = _safe_relative(phase)
        if (self.path / phase_path).is_symlink():
            raise IntegrityError("Command phase directory is a symlink")
        command_id = uuid4().hex
        directory = self.path / phase_path / command_id
        directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        stdout_path, stderr_path = directory / "stdout.log", directory / "stderr.log"
        event_path = directory / "codex.events.jsonl"
        argv = list(map(str, argv))
        for index, argument in enumerate(argv):
            flag, separator, value = argument.partition("=")
            if _SECRET_KEY.fullmatch(flag.removeprefix("--")):
                if separator:
                    self._secret_values.add(value)
                elif argument.startswith("--") and index + 1 < len(argv):
                    self._secret_values.add(argv[index + 1])
        self._secret_values.update(self.redactor(environment).secrets)
        redactor = self.redactor(environment)
        env = dict(self.store.environment)
        env.update(environment or {})
        # Agent execution must not receive repository credentials through its
        # environment. The controller still owns filesystem/sandbox isolation.
        if agent or isolate_credentials:
            env = {key: value for key, value in env.items()
                   if not _SECRET_KEY.fullmatch(key)
                   and key not in {"SSH_AUTH_SOCK", "GIT_ASKPASS", "SSH_ASKPASS", "GIT_SSH_COMMAND"}
                   and not key.upper().startswith(("GIT_CONFIG_","GH_TOKEN","GITHUB_TOKEN","OPENAI_API_KEY"))}
        if isolate_credentials:
            env={key:value for key,value in env.items() if not key.upper().startswith(("CODEX_","GITHUB_","GH_","OPENAI_","ANTHROPIC_","AWS_"))
                 and key not in {"PYTHONPATH","PYTHONHOME"}}
            env.update(GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_NOSYSTEM="1",GIT_TERMINAL_PROMPT="0")
        started = utc_now()
        common = {"command_id": command_id, "label": label or str(argv[0]),
                  "argv": redactor.argv(argv), "cwd": redactor.text(str(Path(cwd).resolve())),
                  "phase": phase, "started_utc": started,
                  "stdout": stdout_path.relative_to(self.path).as_posix(),
                  "stderr": stderr_path.relative_to(self.path).as_posix(),
                  "output_mode": "separate sanitized stdout/stderr",
                  "agent_events": event_path.relative_to(self.path).as_posix() if agent else None,
                  "agent_credential_environment_filtered": agent,
                  "verification_credential_environment_filtered": isolate_credentials}
        common = redactor.value(common)
        self.commands.append(f"{command_id}:start", self.id, "command_started", common)
        failures, counters = [], {}
        process = None
        job = None
        status, exit_code, error_message = "PASS", None, None
        start = time.monotonic()
        threads = []

        def read_stream(source, output, stream, structured_output=None):
            sanitizer = self.redactor(environment)
            invalid_events = 0
            oversize = 0
            try:
                while True:
                    line = source.readline(self.store.policy.max_line_bytes + 1)
                    if not line:
                        break
                    if len(line) > self.store.policy.max_line_bytes:
                        count = len(line)
                        sanitizer.line(line.decode("utf-8", errors="replace"))
                        while not line.endswith(b"\n"):
                            line = source.readline(self.store.policy.max_line_bytes + 1)
                            if not line:
                                break
                            count += len(line)
                            sanitizer.line(line.decode("utf-8", errors="replace"))
                        oversize += 1
                        # Discard the entire oversize record to avoid partial secret emission.
                        self._write(output, f"[REDACTED_OVERSIZE_LINE {count} bytes]\n")
                        continue
                    text = line.decode("utf-8", errors="replace")
                    if structured_output is not None:
                        try:
                            payload = json.loads(text)
                        except (ValueError, TypeError):
                            invalid_events += 1
                        else:
                            safe = sanitizer.value(payload)
                            self._write(structured_output, canonical({
                                "cycle_id": self.id, "timestamp_utc": utc_now(), "severity": "INFO",
                                "event": safe}).decode("utf-8") + "\n")
                            self._write(output, canonical(safe).decode("utf-8") + "\n")
                            continue
                    self._write(output, sanitizer.line(text))
                output.flush()
                os.fsync(output.fileno())
                if structured_output:
                    structured_output.flush()
                    os.fsync(structured_output.fileno())
            except BaseException as error:
                failures.append(type(error).__name__)
            finally:
                counters[stream] = {"redactions": sanitizer.count, "invalid_agent_event_lines": invalid_events,
                                    "oversize_lines": oversize}
                source.close()

        interrupted = False
        try:
            with _private_file(stdout_path) as stdout, _private_file(stderr_path) as stderr:
                structured = _private_file(event_path) if agent else None
                try:
                    self.store.check_storage(cycle_bytes=self._bytes)
                    if os.name == "nt":
                        from .windows_job import WindowsJob
                        job = WindowsJob()
                    group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                             if os.name == "nt" else {"start_new_session": True})
                    # A model invocation may begin only after its process
                    # identity has reached the durable journal. Controller
                    # death before release closes the gate without inference.
                    launch_argv = [sys.executable,"-I","-c",_AGENT_START_GATE,*argv] if agent else argv
                    process = subprocess.Popen(launch_argv, cwd=cwd, env=env,
                        stdin=subprocess.PIPE if agent else subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        **group)
                    if job is not None:
                        job.attach(process)
                    self.event("command_spawned", {"command_id":command_id,"pid":process.pid})
                    if agent:
                        if cancel is None or not cancel.is_set():
                            process.stdin.write(b"1")
                        else:
                            status = "CANCELLED"
                        process.stdin.close()
                    for source, target, stream, events in (
                        (process.stdout, stdout, "stdout", structured),
                        (process.stderr, stderr, "stderr", None),
                    ):
                        thread = threading.Thread(target=read_stream, args=(source, target, stream, events),
                                                  daemon=True)
                        threads.append(thread)
                        thread.start()
                    while process.poll() is None or any(thread.is_alive() for thread in threads):
                        if failures:
                            status = "LOGGING_FAILED"
                            break
                        if cancel is not None and cancel.is_set():
                            status = "CANCELLED"
                            break
                        if time.monotonic() - start >= timeout:
                            status = "TIMEOUT"
                            break
                        self.store.check_storage(cycle_bytes=self._bytes)
                        time.sleep(0.025)
                    if status != "PASS":
                        _kill_group(process,job)
                    exit_code = process.wait(timeout=2)
                except StorageBlocked as error:
                    status, error_message = "BLOCKED", str(error)
                    if process:
                        _kill_group(process,job)
                        exit_code = process.wait(timeout=2)
                except KeyboardInterrupt:
                    interrupted, status = True, "CANCELLED"
                    if process:
                        _kill_group(process,job)
                        exit_code = process.wait(timeout=2)
                except OSError as error:
                    status, error_message = "SPAWN_ERROR", str(error)
                    if process:
                        _kill_group(process,job)
                        exit_code = process.wait(timeout=2)
                except BaseException:
                    if process is not None:
                        _kill_group(process,job)
                    raise
                finally:
                    if job is not None:
                        job.close()
                    for thread in threads:
                        thread.join(timeout=2)
                        if thread.is_alive():
                            failures.append("reader_did_not_terminate")
                    if structured:
                        structured.close()
        except OSError as error:
            status, error_message = "LOGGING_FAILED", str(error)
        if failures:
            status = "BLOCKED" if all(error == "StorageBlocked" for error in failures) else "LOGGING_FAILED"
        elif status == "PASS" and exit_code != 0:
            status = "NONZERO"
        elif status == "PASS" and any(c["oversize_lines"] for c in counters.values()):
            status = "CAPTURE_LIMIT"
        result = {**common, "ended_utc": utc_now(), "wall_seconds": round(time.monotonic() - start, 6),
                  "exit_code": exit_code, "status": status,
                  "redactions": redactor.count + sum(c["redactions"] for c in counters.values()),
                  "streams": counters, "error": redactor.text(error_message) if error_message else None,
                  "logging_errors": failures,
                  "agent_capture_scope": "supported stdout JSON lines; unstructured lines in stream logs" if agent else None}
        self.commands.append(f"{command_id}:finish", self.id, "command_finished", result,
                             severity="INFO" if status == "PASS" else "ERROR")
        if result["redactions"] or any(c["oversize_lines"] for c in counters.values()):
            self.event("output_sanitized", {"command_id": command_id, "redactions": result["redactions"],
                                          "streams": counters}, severity="WARNING")
        if status in ("BLOCKED", "LOGGING_FAILED"):
            self.store.incident(self.id, "command_logging_blocked", {"command_id": command_id, "status": status,
                                  "error": result["error"], "logging_errors": failures},
                                  event_id=f"{command_id}:logging-block", severity="ERROR")
        if status == "LOGGING_FAILED":
            raise LoggingFailure("Command output capture failed; cycle must stop")
        if interrupted:
            raise KeyboardInterrupt
        return result

    def capture(self, source, relative_name, *, format="text", compress=False):
        """Copy a generated artifact into the cycle after sanitization."""
        if self._finished:
            raise IntegrityError("Cannot capture artifacts after sealing")
        destination = self.path / _safe_relative(relative_name)
        if not destination.resolve().is_relative_to(self.path.resolve()) or any(
            parent.is_symlink() for parent in destination.parents if parent != self.path
            and parent.is_relative_to(self.path)
        ):
            raise IntegrityError("Artifact path traverses a symlink")
        if destination.name in ("metadata.json", "base.json", "result.json", "integrity.json", "report.md",
                                "commands.jsonl", "scheduler.jsonl") and destination.parent == self.path:
            raise ValueError("Reserved cycle path")
        if compress:
            destination = destination.with_name(destination.name + ".gz")
        private_directory(destination.parent)
        descriptor, temporary = tempfile.mkstemp(prefix=".artifact-", dir=destination.parent)
        temporary = Path(temporary)
        redactor = self.redactor()
        try:
            with os.fdopen(descriptor, "wb") as handle:
                writer = gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0) if compress else handle
                try:
                    with Path(source).open("r", encoding="utf-8", errors="replace") as incoming:
                        if format == "json":
                            data = canonical(redactor.value(json.load(incoming))) + b"\n"
                            self._charge(len(data))
                            writer.write(data)
                        elif format == "xml":
                            root = ElementTree.parse(incoming).getroot()
                            for node in root.iter():
                                for key, value in node.attrib.items():
                                    if _SECRET_KEY.fullmatch(key):
                                        node.set(key, "[REDACTED]")
                                        redactor.count += 1
                                    else:
                                        node.set(key, redactor.text(value))
                                if node.text:
                                    node.text = redactor.text(node.text)
                                if node.tail:
                                    node.tail = redactor.text(node.tail)
                            data = ElementTree.tostring(root, encoding="utf-8", xml_declaration=True)
                            self._charge(len(data))
                            writer.write(data)
                        else:
                            for line in incoming:
                                if format == "jsonl":
                                    data = canonical(redactor.value(json.loads(line))) + b"\n"
                                elif format == "text":
                                    data = redactor.line(line).encode("utf-8")
                                else:
                                    raise ValueError("Unsupported artifact format")
                                self._charge(len(data))
                                writer.write(data)
                    if compress:
                        writer.close()
                    handle.flush()
                    os.fsync(handle.fileno())
                finally:
                    if compress:
                        writer.close()
            os.link(temporary, destination)
            sync_directory(destination.parent)
        finally:
            temporary.unlink(missing_ok=True)
        artifact = {"path": destination.relative_to(self.path).as_posix(),
                    "sha256": sha256_file(destination), "bytes": destination.stat().st_size,
                    "redactions": redactor.count}
        self.event("artifact_captured", artifact)
        return artifact

    def capture_junit(self, source, relative_name):
        summary = junit_summary(source)
        artifact = self.capture(source, relative_name, format="xml")
        self.event("test_results", {"summary": summary, "artifact": artifact},
                   severity="INFO" if summary["status"] == "PASS" else "WARNING")
        return {**summary, "artifact": artifact}

    def _manifest(self):
        if any(item.is_symlink() for item in self.path.rglob("*")):
            raise IntegrityError("Cycle evidence contains a symlink")
        return {item.relative_to(self.path).as_posix(): {"sha256": sha256_file(item), "bytes": item.stat().st_size}
                for item in sorted(self.path.rglob("*"))
                if item.is_file() and item not in (self.path / "integrity.json", self.path / "result.json")}

    def verify(self):
        result = json.loads((self.path / "result.json").read_text(encoding="utf-8"))
        manifest_path = self.path / "integrity.json"
        if result["cycle_id"] != self.id or result["integrity_sha256"] != sha256_file(manifest_path):
            raise IntegrityError("Cycle result or manifest identity mismatch")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["files"] != self._manifest():
            raise IntegrityError("Cycle artifact hash or membership mismatch")
        if (result["outcome"] not in OUTCOMES or result["task_id"] != self.metadata["task_id"]
                or result["base_commit"] != self.base_commit()):
            raise IntegrityError("Cycle result differs from its metadata")
        for record in self.store.ledger("cycles").read():
            if record["event_id"] == f"{self.id}:result" and record["data"] != result:
                raise IntegrityError("Cycle result differs from its append-only history")
        return result

    def index_result(self, result):
        self.store.ledger("cycles").append(f"{self.id}:result", self.id, "cycle_result", result,
                                            severity="INFO" if result["outcome"] == "PASS" else "WARNING",
                                            timestamp=result["finished_utc"])

    def finish(self, outcome, summary):
        if outcome not in OUTCOMES:
            raise ValueError(f"Unknown terminal outcome: {outcome}")
        if (self.path / "result.json").exists():
            result = self.verify()
            safe_summary = self.redactor().value(summary)
            if result["outcome"] != outcome or result["summary"] != safe_summary:
                raise IntegrityError("Conflicting cycle outcome")
            self.index_result(result)
            self._finished = True
            return result
        if outcome == "PASS":
            commands = self.commands.read()
            started = {r["data"]["command_id"] for r in commands if r["kind"] == "command_started"}
            finished = {r["data"]["command_id"] for r in commands
                        if r["kind"] == "command_finished" and r["data"]["status"] == "PASS"}
            if started != finished:
                raise IntegrityError("PASS requires complete successful command evidence")
            if any(row["kind"] == "test_results" and row["data"]["summary"]["status"] != "PASS"
                   for row in self.events.read()):
                raise IntegrityError("PASS requires successful executed test suites")
        safe = self.redactor().value(summary)
        if len(canonical(safe)) > 128 * 1024:
            raise ValueError("Cycle summary is too large; store detailed evidence separately")
        self.event("cycle_finished", {"outcome": outcome}, severity="INFO" if outcome == "PASS" else "WARNING")
        for name in ("report.md", "integrity.json"):
            existing = self.path / name
            if existing.exists():
                existing.rename(self.path / f"prior-{uuid4().hex}-{name}")
        report = (f"# Cycle {self.id}\n\nTask: {self.metadata['task_id']}\n\nOutcome: {outcome}\n\n"
                  f"Local start date: {self.metadata['local_start_date']}\n\n"
                  + json.dumps(safe, indent=2, ensure_ascii=False) + "\n")
        atomic_bytes(self.path / "report.md", report.encode("utf-8"))
        if any(item.is_symlink() for item in self.path.rglob("*")):
            raise IntegrityError("Cycle evidence contains a symlink")
        atomic_json(self.path / "integrity.json", {"cycle_id": self.id, "files": self._manifest()})
        result = {"cycle_id": self.id, "task_id": self.metadata["task_id"], "kind": self.metadata["kind"],
                  "started_utc": self.metadata["started_utc"], "local_start_date": self.metadata["local_start_date"],
                  "finished_utc": utc_now(), "outcome": outcome, "base_commit": self.base_commit(),
                  "evidence_path": self.path.relative_to(self.store.root).as_posix(), "summary": safe,
                  "integrity_sha256": sha256_file(self.path / "integrity.json")}
        atomic_json(self.path / "result.json", result)
        self._finished = True
        self.index_result(result)
        return result
