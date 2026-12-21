"""Persistent scheduling decisions, reservations and independent usage blockers."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from enum import StrEnum
import json
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from .config import SHA
from .ledger import FileLock, IntegrityError, JournalConflict, atomic_json


class Status(StrEnum):
    READY = "READY"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    PUBLISHING = "PUBLISHING"
    WEEKDAY_TARGET_COMPLETE = "WEEKDAY_TARGET_COMPLETE"
    WAITING_5H_RESET = "WAITING_5H_RESET"
    WAITING_WEEKLY_RESET = "WAITING_WEEKLY_RESET"
    WAITING_BOTH_RESETS = "WAITING_BOTH_RESETS"
    WAITING_UNKNOWN_LIMIT = "WAITING_UNKNOWN_LIMIT"
    WAITING_TRANSIENT_ERROR = "WAITING_TRANSIENT_ERROR"
    BLOCKED_AUTH_OR_CONFIG = "BLOCKED_AUTH_OR_CONFIG"
    BLOCKED_REPOSITORY = "BLOCKED_REPOSITORY"
    BLOCKED_REPEATED_FAILURE = "BLOCKED_REPEATED_FAILURE"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"


def utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("An explicit timezone is required")
    return value.astimezone(timezone.utc)


def stamp(value):
    return utc(value).isoformat()


def backoff(initial, maximum, attempt):
    # The exponent is capped to avoid overflowing on corrupt or long histories.
    return min(maximum, initial * (2 ** min(max(attempt - 1, 0), 30)))


@dataclass(frozen=True)
class Decision:
    status: Status
    wake_at: datetime | None = None
    task_id: str | None = None
    reason: str = ""


class Controls:
    """Operator messages are independent of the exclusive scheduler lock."""

    def __init__(self, directory):
        self.path = Path(directory) / "controls.json"
        self.lock = Path(directory) / "controls.lock"

    def _load(self):
        return (json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists()
                else {"paused": False, "stopped": False, "retry_blocked": False,
                      "manual_resets": {}, "ci_failure": None})

    def read(self):
        with FileLock(self.lock):
            return self._load()

    def command(self, action, *, retry_blocked=False, reset=None, ci_failure=None):
        with FileLock(self.lock):
            data = self._load()
            if action == "pause":
                data["paused"] = True
            elif action == "stop":
                data["stopped"] = True
            elif action == "resume":
                data.update(paused=False, stopped=False, retry_blocked=bool(retry_blocked))
            elif action == "reset":
                kind, value = reset
                if kind not in ("5h", "weekly", "unknown"):
                    raise ValueError("Invalid usage blocker")
                data["manual_resets"][kind] = stamp(value)
            elif action == "ci-failure":
                data["ci_failure"] = ci_failure
            else:
                raise ValueError("Unknown operator action")
            atomic_json(self.path, data, replace=True)
            return data

    def acknowledge_messages(self, messages):
        with FileLock(self.lock):
            data = self._load()
            if data["retry_blocked"] == messages.get("retry_blocked"):
                data["retry_blocked"] = False
            for kind, value in messages.get("manual_resets", {}).items():
                if data["manual_resets"].get(kind) == value:
                    del data["manual_resets"][kind]
            if data["ci_failure"] == messages.get("ci_failure"):
                data["ci_failure"] = None
            atomic_json(self.path, data, replace=True)


class State:
    def __init__(self, config):
        self.config = config
        self.path = config.state_dir / "scheduler.json"
        self.zone = ZoneInfo(config.policy.timezone)
        identity = {"repository": str(config.repository.resolve()), "remote_url": config.remote_url,
                    "branch": config.branch, "timezone": config.policy.timezone}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
                if self.data["schema_version"] != 1 or self.data["identity"] != identity:
                    raise IntegrityError("Scheduler identity or schema changed; use a reviewed migration")
                Status(self.data["status"])
                for key in ("active", "pending", "accepted", "usage", "sticky", "transient_until", "task_failures", "infrastructure_failures"):
                    if key not in self.data:
                        raise IntegrityError(f"Persistent state missing {key}")
                commits = [row["commit"] for row in self.data["accepted"].values()]
                if len(commits) != len(set(commits)) or any(not SHA.fullmatch(item) for item in commits):
                    raise IntegrityError("Invalid or duplicate accepted commit in scheduler state")
            except (ValueError, KeyError, TypeError) as error:
                raise IntegrityError("Invalid persistent scheduler state") from error
        else:
            self.data = {"schema_version": 1, "identity": identity, "status": Status.READY.value,
                         "active": None, "pending": None, "accepted": {}, "usage": {},
                         "sticky": None, "transient_until": None, "task_failures": {},
                         "infrastructure_failures": 0, "last_limit_event": None,
                         "last_decision": None, "publication_failures": 0}

    def save(self):
        atomic_json(self.path, self.data, replace=True)

    def local_date(self, now):
        return utc(now).astimezone(self.zone).date().isoformat()

    def daily_counts(self):
        counts = {}
        for accepted in self.data["accepted"].values():
            date = accepted["local_start_date"]
            counts[date] = counts.get(date, 0) + 1
        return counts

    def accepted_tasks(self):
        return {value["task_id"] for value in self.data["accepted"].values()}

    def next_midnight(self, now):
        local = utc(now).astimezone(self.zone)
        return datetime.combine(local.date() + timedelta(days=1), time.min, tzinfo=self.zone).astimezone(timezone.utc)

    def set_decision(self, decision, now):
        self.data["status"] = decision.status.value
        self.data["last_decision"] = {"timestamp_utc": stamp(now), "reason": decision.reason,
            "wake_at": stamp(decision.wake_at) if decision.wake_at else None, "task_id": decision.task_id}
        self.save()
        return decision

    def decide(self, now, tasks, controls):
        now = utc(now)
        if controls["stopped"]:
            return Decision(Status.STOPPED, reason="operator stop")
        if controls["paused"]:
            return Decision(Status.PAUSED, reason="operator pause")
        if self.data["sticky"]:
            blocked = self.data["sticky"]
            return Decision(Status(blocked["status"]), reason=blocked["reason"])
        if self.data["pending"]:
            if not self.config.publication_enabled:
                return Decision(Status.BLOCKED_AUTH_OR_CONFIG, reason="verified commit pending; publication disabled")
            retry = self.data["pending"].get("retry_at")
            return Decision(Status.PUBLISHING, utc(retry) if retry and utc(retry) > now else None,
                            self.data["pending"]["task_id"], "reconcile verified publication reservation")
        if self.data["active"]:
            return Decision(Status(self.data["active"]["phase"]), reason="active reservation requires recovery")
        # Known automatic reset timestamps are authoritative until they elapse.
        for kind, blocker in list(self.data["usage"].items()):
            if blocker["reset_at"] and utc(blocker["reset_at"]) <= now:
                del self.data["usage"][kind]
        waiting = {kind: blocker for kind, blocker in self.data["usage"].items()
                   if utc(blocker["reset_at"] or blocker["retry_at"]) > now}
        if waiting:
            all_kinds = set(self.data["usage"])
            if {"5h", "weekly"} <= all_kinds:
                status = Status.WAITING_BOTH_RESETS
            elif "unknown" in waiting:
                status = Status.WAITING_UNKNOWN_LIMIT
            elif "weekly" in waiting:
                status = Status.WAITING_WEEKLY_RESET
            else:
                status = Status.WAITING_5H_RESET
            wake = max(utc(item["reset_at"] or item["retry_at"]) for item in waiting.values())
            return Decision(status, wake, reason="persisted subscription blockers")
        transient = self.data["transient_until"]
        if transient and utc(transient) > now:
            return Decision(Status.WAITING_TRANSIENT_ERROR, utc(transient), reason="bounded failure backoff")
        self.data["transient_until"] = None
        local = now.astimezone(self.zone)
        day = local.date().isoformat()
        if local.weekday() < 5 and day not in self.config.policy.holidays:
            if self.daily_counts().get(day, 0) >= self.config.policy.weekday_limit:
                return Decision(Status.WEEKDAY_TARGET_COMPLETE, self.next_midnight(now), reason="published weekday target reached")
        completed = self.accepted_tasks()
        for task in tasks:
            if task.id not in completed and set(task.depends_on) <= completed:
                if self.data["task_failures"].get(task.id, 0) >= self.config.policy.max_task_failures:
                    return Decision(Status.BLOCKED_REPEATED_FAILURE, reason=f"task {task.id} requires maintainer review")
                return Decision(Status.READY, task_id=task.id, reason="eligible distinct roadmap task")
        return Decision(Status.STOPPED, reason="no eligible registered roadmap objective remains")

    def reserve(self, task_id, now):
        if self.data["active"] or self.data["pending"]:
            raise IntegrityError("A reservation already exists")
        active = {"cycle_id": uuid4().hex, "task_id": task_id, "started_utc": stamp(now),
                  "local_start_date": self.local_date(now), "phase": Status.RUNNING.value,
                  "agent_started": False}
        self.data["active"] = active
        self.data["status"] = Status.RUNNING.value
        self.save()
        return dict(active)

    def advance(self, phase, **metadata):
        if self.data["active"] is None:
            raise IntegrityError("No active reservation")
        self.data["active"].update(metadata, phase=phase.value)
        self.data["status"] = phase.value
        self.save()

    def limit(self, kinds, resets, message, now):
        now = utc(now)
        for kind in kinds:
            if kind not in ("5h", "weekly", "unknown"):
                raise ValueError("Unknown limit type")
            old = self.data["usage"].get(kind, {})
            attempt = old.get("attempt", 0) + 1
            reset = resets.get(kind)
            reset = utc(reset) if reset is not None else None
            if reset is not None and reset <= now:
                reset = None
            old_reset = utc(old["reset_at"]) if old.get("reset_at") else None
            # Never shorten a previously reported future restriction.
            if old_reset and old_reset > now and (reset is None or reset < old_reset):
                reset = old_reset
            retry = now + timedelta(seconds=backoff(self.config.policy.unknown_initial_seconds,
                                                     self.config.policy.unknown_max_seconds, attempt))
            self.data["usage"][kind] = {"reset_at": stamp(reset) if reset else None,
                "retry_at": stamp(retry) if reset is None else None, "attempt": attempt,
                "observed_utc": stamp(now), "source": "cli_error", "message": message}
        self.data["last_limit_event"] = {"kinds": list(kinds), "resets": {key: stamp(value) for key,value in resets.items() if value},
                                         "message": message, "observed_utc": stamp(now)}
        self.data["active"] = None
        self.save()

    def model_completed(self, now):
        for kind, blocker in list(self.data["usage"].items()):
            if utc(blocker["reset_at"] or blocker["retry_at"]) <= utc(now):
                del self.data["usage"][kind]
        self.data["infrastructure_failures"] = 0
        self.save()

    def block(self, status, reason, *, clear_active=True):
        if status not in (Status.BLOCKED_AUTH_OR_CONFIG, Status.BLOCKED_REPOSITORY, Status.BLOCKED_REPEATED_FAILURE):
            raise ValueError("A sticky block must use a blocked status")
        self.data["sticky"] = {"status": status.value, "reason": reason}
        self.data["status"] = status.value
        if clear_active:
            self.data["active"] = None
        self.save()

    def fail(self, task_id, now, *, infrastructure=False):
        if infrastructure:
            self.data["infrastructure_failures"] += 1
            attempt = self.data["infrastructure_failures"]
            limit = self.config.policy.max_infrastructure_failures
        else:
            attempt = self.data["task_failures"].get(task_id, 0) + 1
            self.data["task_failures"][task_id] = attempt
            limit = self.config.policy.max_task_failures
        self.data["active"] = None
        if attempt >= limit:
            self.block(Status.BLOCKED_REPEATED_FAILURE, "repeated infrastructure failures" if infrastructure else f"repeated task failures: {task_id}")
            return
        self.data["transient_until"] = stamp(utc(now) + timedelta(seconds=backoff(
            self.config.policy.failure_initial_seconds, self.config.policy.failure_max_seconds, attempt)))
        self.data["status"] = Status.WAITING_TRANSIENT_ERROR.value
        self.save()

    def pending_publication(self, candidate_commit, base_commit, worktree, summary, now):
        active = self.data["active"]
        if active is None or not SHA.fullmatch(candidate_commit) or not SHA.fullmatch(base_commit) or candidate_commit == base_commit:
            raise IntegrityError("A distinct verified commit and reservation are required")
        self.data["pending"] = {**active, "candidate_commit": candidate_commit, "base_commit": base_commit,
                                "worktree": str(worktree), "verification": summary, "retry_at": None,
                                "verified_utc": stamp(now), "staged": False}
        self.data["status"] = Status.PUBLISHING.value
        self.save()

    def publication_wait(self, now, *, failed=False):
        if not self.data["pending"]:
            raise IntegrityError("No publication reservation")
        if failed:
            self.data["publication_failures"] += 1
        delay = (backoff(self.config.policy.failure_initial_seconds, self.config.policy.failure_max_seconds,
                         self.data["publication_failures"]) if failed else self.config.policy.publication_poll_seconds)
        self.data["pending"]["retry_at"] = stamp(utc(now) + timedelta(seconds=delay))
        self.data["active"] = None
        if self.data["publication_failures"] >= self.config.policy.max_infrastructure_failures:
            self.block(Status.BLOCKED_REPEATED_FAILURE, "repeated publication failures", clear_active=False)
        else:
            self.data["status"] = Status.PUBLISHING.value
            self.save()

    def accept(self, engineering_id, commit, task_id, local_date, now):
        if not SHA.fullmatch(commit):
            raise IntegrityError("Invalid confirmed remote SHA")
        record = {"commit": commit, "task_id": task_id, "local_start_date": local_date}
        old = self.data["accepted"].get(engineering_id)
        if old:
            if any(old[key] != value for key, value in record.items()):
                raise JournalConflict("Conflicting successful cycle identity")
            return False
        if any(row["commit"] == commit for row in self.data["accepted"].values()):
            raise JournalConflict("Remote commit has already been counted")
        self.data["accepted"][engineering_id] = {**record, "confirmed_utc": stamp(now)}
        self.data["active"] = self.data["pending"] = None
        self.data["publication_failures"] = self.data["infrastructure_failures"] = 0
        self.data["task_failures"].pop(task_id, None)
        self.data["transient_until"] = None
        self.data["status"] = Status.READY.value
        self.save()
        return True

    def reconcile_accepted(self, records, now):
        proven = set()
        for entry in records:
            record = entry["data"]
            summary = record.get("summary", {})
            if (entry["kind"] == "cycle_result" and record["kind"] == "autonomous"
                    and record["outcome"] == "PASS" and summary.get("publication_confirmed") is True):
                engineering_id = summary.get("engineering_cycle_id", record["cycle_id"])
                proven.add(engineering_id)
                commit = summary["accepted_commit"]
                if engineering_id in self.data["accepted"]:
                    self.accept(engineering_id, commit, record["task_id"], summary.get("engineering_local_start_date", record["local_start_date"]), now)
                else:
                    pending = self.data["pending"]
                    if pending is None or pending["cycle_id"] != engineering_id or pending["candidate_commit"] != commit:
                        raise IntegrityError("Publication ledger event lacks its verified pending reservation")
                    self.accept(engineering_id, commit, record["task_id"], summary.get("engineering_local_start_date", record["local_start_date"]), now)
        if set(self.data["accepted"]) != proven:
            raise IntegrityError("Counted engineering upgrades lack their durable acceptance records")

    def interrupted(self, now):
        active = self.data["active"]
        if not active:
            return
        if self.data["pending"]:
            self.data["active"] = None
            self.save()
            return
        if active.get("agent_started"):
            # A lost model turn must not immediately reprobe an unknown allowance.
            for blocker in self.data["usage"].values():
                if blocker["reset_at"] is None and utc(blocker["retry_at"]) <= utc(now):
                    blocker["attempt"] += 1
                    blocker["retry_at"] = stamp(utc(now) + timedelta(seconds=backoff(
                        self.config.policy.unknown_initial_seconds, self.config.policy.unknown_max_seconds,
                        blocker["attempt"])))
        self.fail(active["task_id"], now, infrastructure=True)

    def apply_operator_messages(self, controls, now):
        if controls.get("retry_blocked"):
            self.data["sticky"] = None
            self.data["task_failures"] = {}
            self.data["infrastructure_failures"] = self.data["publication_failures"] = 0
        for kind, value in controls.get("manual_resets", {}).items():
            blocker = self.data["usage"].get(kind)
            if blocker is None:
                continue
            reset = utc(value)
            old = utc(blocker["reset_at"]) if blocker["reset_at"] else None
            if reset <= utc(now) or (old is not None and reset < old):
                continue
            blocker.update(reset_at=stamp(reset), retry_at=None, source="maintainer")
        if controls.get("ci_failure"):
            self.block(Status.BLOCKED_REPOSITORY, "recorded CI failure: " + controls["ci_failure"]["commit"])
        self.save()
