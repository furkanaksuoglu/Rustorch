"""Test-only stand-in for documented Codex CLI events; no network access."""

import json
from pathlib import Path
import re
import sys
import time

response = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
args = sys.argv[2:]
if "--version" in args:
    print("codex-cli mock-0.179.0")
elif "--help" in args:
    print("--ask-for-approval --no-daemon --json --no-subagents --ignore-user-config "
          "--strict-config --ephemeral --sandbox --model")
elif args[:2] == ["login", "status"]:
    print("Logged in using ChatGPT" if response["mode"] != "auth" else "Not logged in")
elif "exec" in args:
    mode = response["mode"]
    if mode == "timeout":
        print(json.dumps({"type":"thread.started","thread_id":"mock-timeout"}),flush=True)
        time.sleep(30)
    messages = {
        "5h": "5-hour usage limit; reset at 2026-12-21T12:00:00Z",
        "weekly": "weekly usage limit; reset at 2026-12-28T08:00:00Z",
        "both": "5-hour usage limit reset at 2026-12-21T12:00:00Z; weekly usage limit reset at 2026-12-28T08:00:00Z",
        "unknown": "Usage limit reached. Automatic reset time unavailable.",
        "transient": "Service unavailable (503)",
        "agent-fail": "Unable to implement the requested operation",
    }
    if mode in messages:
        print(json.dumps({"type":"error","message":messages[mode]}))
        print(json.dumps({"type":"turn.failed","error":{"message":messages[mode]}}))
        sys.exit(1)
    root = Path(args[args.index("-C")+1])
    task = re.search(r"Task ID: (task-\d+)", args[-1]).group(1)
    if mode == "protected":
        (root/"scripts/prompts/autonomous_cycle.md").write_text("modified protected prompt", encoding="utf-8", newline="\n")
    elif mode == "remove-test":
        (root/"tests/test_baseline.py").unlink()
    elif mode != "noop":
        source = root/"src/value.rs"
        source.write_text(source.read_text(encoding="utf-8") + f"\npub fn {task.replace('-', '_')}() -> i32 {{ 1 }}\n",
                          encoding="utf-8", newline="\n")
        (root/"tests"/f"test_{task.replace('-', '_')}.py").write_text("def test_new():\n    assert 1 == 1\n",
                                                                   encoding="utf-8", newline="\n")
        if mode == "skip-test":
            (root/"tests"/f"test_{task.replace('-', '_')}.py").write_text("import pytest\ndef test_new():\n    pytest.skip('mock')\n",
                                                                       encoding="utf-8", newline="\n")
    print(json.dumps({"type":"item.completed","item":{"type":"agent_message","text":"Mock code complete; usage limit prose is not a signal"}}))
    print(json.dumps({"type":"turn.completed","usage":{"input_tokens":100,"output_tokens":20}}))
else:
    sys.exit(2)
