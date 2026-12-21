"""Bounded installed Codex CLI invocation and conservative error classification."""

from dataclasses import dataclass
from datetime import datetime
import json
import re

from .config import MODEL, EFFORT

# Only CLI error/failed-turn events are authoritative. Agent message and tool
# items are evidence, never subscription-limit signals.
_LIMIT = re.compile(r"usage[ _-]limit|subscription (?:limit|allowance)|usage allowance|usage exhaustion", re.I)
_FIVE = re.compile(r"(?:five|5)[ -]?hour", re.I)
_WEEK = re.compile(r"weekly|week(?:ly)?[ _-]limit", re.I)
_DATE = r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2}|\s+UTC)"
_RESET = re.compile(r"(?:reset(?:s| time)?|try again|retry|available again)(?:\s+(?:at|on))?\s*[:=]?\s*(" + _DATE + r")", re.I)
_AUTH = re.compile(r"not logged in|authentication (?:failed|required)|unauthorized|\b401\b|invalid credentials|"
                   r"unsupported model|model .{0,80} (?:not found|not available|unsupported)|unknown (?:argument|configuration)|"
                   r"unrecognized (?:argument|configuration)|invalid configuration|required MCP server", re.I)
_TRANSIENT = re.compile(r"\b429\b|rate[ _-]limit|temporar(?:y|ily)|connection (?:failed|reset)|"
                        r"service unavailable|\b50[0234]\b|request timed out|overloaded", re.I)


@dataclass(frozen=True)
class AgentOutcome:
    outcome: str
    message: str = ""
    kinds: tuple[str, ...] = ()
    resets: dict | None = None
    completed: bool = False


def _reset(text):
    match = _RESET.search(text)
    if not match:
        return None
    value = match.group(1).replace(" UTC", "+00:00").replace("Z", "+00:00")
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        return None
    return result if result.tzinfo is not None else None


def classify_error(message):
    if _LIMIT.search(message):
        kinds = []
        if _FIVE.search(message):
            kinds.append("5h")
        if _WEEK.search(message):
            kinds.append("weekly")
        kinds = tuple(kinds or ["unknown"])
        resets = {}
        if len(kinds) == 1:
            value = _reset(message)
            if value:
                resets[kinds[0]] = value
        else:
            labels = sorted([(match.start(), "5h") for match in _FIVE.finditer(message)] +
                            [(match.start(), "weekly") for match in _WEEK.finditer(message)])
            for index, (start, kind) in enumerate(labels):
                end = labels[index + 1][0] if index + 1 < len(labels) else len(message)
                value = _reset(message[start:end])
                if value:
                    # Conflicting explicit timestamps keep the later restriction.
                    resets[kind] = max(resets.get(kind, value), value)
        outcome = {"5h": "QUOTA_5H", "weekly": "QUOTA_WEEKLY", "unknown": "QUOTA_UNKNOWN"}
        return AgentOutcome("QUOTA_BOTH" if len(kinds) == 2 else outcome[kinds[0]], message, kinds, resets)
    if _AUTH.search(message):
        return AgentOutcome("AUTH_OR_CONFIG", message)
    if _TRANSIENT.search(message):
        return AgentOutcome("TRANSIENT", message)
    return AgentOutcome("AGENT_ERROR", message)


def classify_result(result, path):
    """Read the telemetry-wrapped JSONL stream. Never inspect item text for limits."""
    errors = []
    completed = False
    events = result.get("agent_events")
    if events:
        event_path = path / events
        if event_path.exists():
            for line in event_path.read_text(encoding="utf-8").splitlines():
                payload = json.loads(line)["event"]
                if not isinstance(payload, dict):
                    continue
                event = payload.get("type")
                if event == "turn.completed":
                    completed = True
                elif event in ("error", "turn.failed"):
                    error = payload.get("error")
                    if isinstance(error, dict):
                        message = " ".join(str(error.get(key, "")) for key in ("code", "message")).strip()
                    else:
                        message = str(payload.get("message", error or "Codex turn failed"))
                    errors.append(message)
    # Stderr is a documented diagnostic stream. Only recognize explicit CLI
    # failure prefixes; arbitrary command/agent prose never controls scheduling.
    stderr = path / result["stderr"]
    if stderr.exists():
        for line in stderr.read_text(encoding="utf-8").splitlines():
            if re.match(r"^\s*(?:Error:|ERROR\b|You've hit your usage limit|You have hit your usage limit|Usage limit reached)", line, re.I):
                errors.append(line.strip())
    classified = [classify_error(message) for message in errors]
    limits = [item for item in classified if item.kinds]
    if limits:
        kinds = tuple(kind for kind in ("5h", "weekly", "unknown")
                      if any(kind in item.kinds for item in limits))
        resets = {}
        for item in limits:
            for key, value in (item.resets or {}).items():
                resets[key] = max(resets.get(key, value), value)
        outcome = ("QUOTA_BOTH" if {"5h", "weekly"} <= set(kinds)
                   else "QUOTA_5H" if kinds == ("5h",) else "QUOTA_WEEKLY" if kinds == ("weekly",) else "QUOTA_UNKNOWN")
        return AgentOutcome(outcome, "\n".join(item.message for item in limits), kinds, resets)
    if result["status"] == "PASS" and completed:
        return AgentOutcome("PASS", completed=True)
    if result["status"] == "TIMEOUT":
        return AgentOutcome("TIMEOUT", "Codex command timed out")
    if result["status"] == "CANCELLED":
        return AgentOutcome("INTERRUPTED", "Codex command cancelled")
    if result["status"] in ("BLOCKED", "CAPTURE_LIMIT", "LOGGING_FAILED", "SPAWN_ERROR"):
        return AgentOutcome("INFRASTRUCTURE", f"Codex command status: {result['status']}")
    for kind in ("AUTH_OR_CONFIG", "TRANSIENT"):
        match = next((item for item in classified if item.outcome == kind), None)
        if match:
            return match
    if result["status"] == "PASS" and not completed:
        return AgentOutcome("AUTH_OR_CONFIG", "No documented turn.completed event; unknown CLI protocol")
    return AgentOutcome("AGENT_ERROR", "\n".join(errors) or "Nonzero Codex process result")


class CodexClient:
    def __init__(self, config, *, mock_command=None):
        self.config = config
        if mock_command is not None and not config.mock:
            raise ValueError("Mock executable is restricted to disposable tests")
        self.command = list(mock_command) if mock_command is not None else [config.codex]

    def argv(self, worktree, prompt):
        return [*self.command, "--no-daemon", "-a", "never", "exec",
                "--no-subagents", "--ignore-user-config", "--strict-config", "--ephemeral",
                "--json", "--color", "never", "-s", "workspace-write",
                "-m", MODEL, "-c", f'model_reasoning_effort="{EFFORT}"',
                "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
                "-C", worktree, prompt]

    def inspect(self, cycle, cwd):
        checked = {}
        for label, argv in (
            ("codex-version", [*self.command, "--version"]),
            ("codex-help", [*self.command, "--help"]),
            ("codex-exec-help", [*self.command, "exec", "--help"]),
            ("codex-flag-parse", self.argv(cwd, "--help")),
            ("codex-login-status", [*self.command, "login", "status", "-c", 'forced_login_method="chatgpt"']),
        ):
            result = cycle.run(argv, cwd=cwd, phase="preflight", label=label, timeout=30, agent=True)
            checked[label] = (cycle.path / result["stdout"]).read_text(encoding="utf-8") + (cycle.path / result["stderr"]).read_text(encoding="utf-8")
            if result["status"] != "PASS":
                raise ValueError(f"Codex preflight failed: {label}")
        root = checked["codex-help"]
        noninteractive = checked["codex-exec-help"]
        required = ("--json", "--no-subagents", "--ignore-user-config", "--strict-config", "--ephemeral", "--sandbox", "--model")
        if "--ask-for-approval" not in root or "--no-daemon" not in root or any(flag not in noninteractive for flag in required):
            raise ValueError("Installed Codex CLI lacks required supported flags")
        if "Logged in using ChatGPT" not in checked["codex-login-status"]:
            raise ValueError("Existing ChatGPT authentication was not confirmed")
        return {"version": checked["codex-version"].strip(), "authentication": "chatgpt",
                "model": MODEL, "reasoning_effort": EFFORT, "supported_flags": list(required)}

    def develop(self, cycle, worktree, prompt, *, timeout, cancel):
        # No custom provider, API key, secondary account, remote session, approval bypass, or recursive agents.
        result = cycle.run(self.argv(worktree, prompt), cwd=worktree, phase="agent",
                           label="codex-exec", timeout=timeout, agent=True, cancel=cancel)
        return classify_result(result, cycle.path)
