"""Durable append-only JSONL ledgers and atomic local state writes."""

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class IntegrityError(RuntimeError):
    """A completed journal record or evidence artifact failed verification."""


class JournalConflict(IntegrityError):
    """An immutable event identity was reused with different content."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def private_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink() or not path.is_dir():
        raise IntegrityError(f"Expected a real directory: {path}")
    return path


def sync_directory(path):
    # Windows cannot open directory handles through os.open. The file is
    # flushed before atomic publication on both platforms.
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_bytes(path, content, *, replace=False):
    """Publish complete files atomically, preserving an existing immutable file."""
    path = Path(path)
    private_directory(path.parent)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, payload, *, replace=False):
    atomic_bytes(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False,
                                  allow_nan=False).encode("utf-8") + b"\n", replace=replace)


class FileLock:
    """An exclusive OS file lock released automatically on process death."""

    def __init__(self, path):
        self.path = Path(path)
        self.descriptor = None

    def acquire(self, *, blocking=True):
        if self.descriptor is not None:
            raise RuntimeError("Lock is already held by this object")
        private_directory(self.path.parent)
        if self.path.is_symlink():
            raise IntegrityError("Lock path must not be a symlink")
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if os.name == "nt":
                while True:
                    try:
                        os.lseek(descriptor, 0, os.SEEK_SET)
                        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as error:
                        if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        if not blocking:
                            os.close(descriptor)
                            return False
                        time.sleep(0.05)
            else:
                fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            os.close(descriptor)
            return False
        except BaseException:
            os.close(descriptor)
            raise
        self.descriptor = descriptor
        return True

    def release(self):
        if self.descriptor is not None:
            descriptor, self.descriptor = self.descriptor, None
            try:
                if os.name == "nt":
                    os.lseek(descriptor, 0, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()


class Ledger:
    """JSONL with unique event IDs, hash chaining and synchronized append."""

    def __init__(self, path, lock_path):
        self.path = Path(path)
        self.lock_path = Path(lock_path)

    def _decode(self, data, *, permit_tail=False):
        lines = data.splitlines(keepends=True)
        records, seen = [], set()
        previous = "0" * 64
        tail = b""
        for number, line in enumerate(lines, 1):
            if not line.endswith(b"\n"):
                if permit_tail and number == len(lines):
                    tail = line
                    break
                raise IntegrityError(f"Incomplete ledger record {number}: {self.path.name}")
            try:
                record = json.loads(line)
                digest = record["record_hash"]
                body = {key: value for key, value in record.items() if key != "record_hash"}
                expected = hashlib.sha256(canonical(body)).hexdigest()
                if (digest != expected or record["sequence"] != number or
                        record["previous_hash"] != previous or record["event_id"] in seen):
                    raise ValueError("chain, sequence or event identity mismatch")
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                raise IntegrityError(f"Invalid ledger record {number}: {self.path.name}") from error
            seen.add(record["event_id"])
            records.append(record)
            previous = digest
        return records, tail

    def _read_bytes(self):
        return self.path.read_bytes() if self.path.exists() else b""

    def read(self):
        with FileLock(self.lock_path):
            return self._decode(self._read_bytes())[0]

    def _append_locked(self, records, event_id, cycle_id, kind, data, severity, timestamp):
        payload = {"event_id": event_id, "cycle_id": cycle_id, "kind": kind,
                   "severity": severity, "data": data}
        for record in records:
            if record["event_id"] == event_id:
                if any(record.get(key) != value for key, value in payload.items()):
                    raise JournalConflict(f"Conflicting event identity: {event_id}")
                return record
        body = {**payload, "timestamp_utc": timestamp or utc_now(),
                "sequence": len(records) + 1,
                "previous_hash": records[-1]["record_hash"] if records else "0" * 64}
        record = {**body, "record_hash": hashlib.sha256(canonical(body)).hexdigest()}
        private_directory(self.path.parent)
        descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT |
                             getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "ab") as output:
            output.write(canonical(record) + b"\n")
            output.flush()
            os.fsync(output.fileno())
        sync_directory(self.path.parent)
        return record

    def append(self, event_id, cycle_id, kind, data, *, severity="INFO", timestamp=None):
        if not all(isinstance(value, str) and value for value in (event_id, cycle_id, kind, severity)):
            raise ValueError("Event identity, cycle, kind and severity are required")
        with FileLock(self.lock_path):
            records, _ = self._decode(self._read_bytes())
            return self._append_locked(records, event_id, cycle_id, kind, data, severity, timestamp)

    def recover_tail(self, archive_dir, sanitize):
        """Recover only an unterminated suffix; completed invalid rows block."""
        with FileLock(self.lock_path):
            raw = self._read_bytes()
            records, tail = self._decode(raw, permit_tail=True)
            if not tail:
                return None
            digest = hashlib.sha256(tail).hexdigest()
            archive = Path(archive_dir) / f"{self.path.name}.{digest}.tail"
            safe = sanitize(tail.decode("utf-8", errors="replace")).encode("utf-8")
            if not archive.exists():
                atomic_bytes(archive, safe)
            try:
                # A complete valid JSON object may have lost only its newline.
                complete, _ = self._decode(raw + b"\n")
            except IntegrityError:
                with self.path.open("r+b") as handle:
                    handle.truncate(len(raw) - len(tail))
                    handle.flush()
                    os.fsync(handle.fileno())
                action = "archived_incomplete_suffix"
            else:
                with self.path.open("ab") as handle:
                    handle.write(b"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                records = complete
                action = "completed_valid_suffix_newline"
            return self._append_locked(records, f"repair:{digest}", "recovery", "ledger_recovery",
                                       {"action": action, "tail_sha256": digest,
                                        "archived_tail": archive.name}, "WARNING", None)
