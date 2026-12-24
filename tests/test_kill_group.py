"""Killing a process group whose members have already exited."""

import signal
import subprocess
import sys
import time

import pytest

from scripts.autonomous import telemetry


def test_kill_group_accepts_an_exited_unreaped_process():
    # Until it is reaped, macOS answers killpg with EPERM instead of ESRCH.
    process = subprocess.Popen([sys.executable, "-c", "print('done')"], stdout=subprocess.PIPE,
                               start_new_session=True)
    try:
        process.stdout.read()
        time.sleep(0.3)
        telemetry._kill_group(process)
        assert process.wait(timeout=2) == 0
    finally:
        process.stdout.close()
        process.wait(timeout=5)


def test_lasting_permission_error_is_still_reported(monkeypatch):
    class Process:
        pid = 12345

        def poll(self):
            return None

    def denied(pid, number):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(telemetry.os, "killpg", denied, raising=False)
    with pytest.raises(PermissionError):
        telemetry._signal_group(Process(), signal.SIGTERM, patience=0.05)
