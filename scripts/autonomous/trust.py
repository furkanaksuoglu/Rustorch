"""Build and verify an immutable trusted controller snapshot outside candidates."""

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from .ledger import FileLock, IntegrityError, atomic_bytes, atomic_json, sha256_file

HISTORY_FILES = {
    "compatibility": "compatibility_history.jsonl",
    "benchmarks": "benchmark_history.jsonl",
    "regressions": "regression_history.jsonl",
}


def git_read(repository, args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repository), *args],
                                   stderr=subprocess.STDOUT, timeout=30)


def verify_trusted(config):
    root = config.trusted
    manifest_path = root / "trusted-manifest.json"
    if root.is_symlink() or not manifest_path.is_file() or manifest_path.is_symlink():
        raise IntegrityError("Trusted controller has not been prepared")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["commit"] != config.trusted_commit:
        raise IntegrityError("Trusted controller commit identity mismatch")
    actual = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise IntegrityError("Trusted snapshot contains a symlink")
        if (os.name != "nt" or path.is_file()) and path.stat().st_mode & 0o222:
            raise IntegrityError("Trusted snapshot is writable")
        if path.is_file() and path != manifest_path:
            actual[path.relative_to(root).as_posix()] = sha256_file(path)
    if actual != manifest["files"] or (os.name != "nt" and root.stat().st_mode & 0o222):
        raise IntegrityError("Trusted controller file membership/content mismatch")
    return manifest


def prepare_trusted(config):
    """Read a clean approved Git commit; never reset or modify the maintainer tree."""
    if git_read(config.repository, ["status", "--porcelain=v1", "--untracked-files=all"]).strip():
        raise IntegrityError("Trusted installation requires a clean reviewed local checkpoint")
    head = git_read(config.repository, ["rev-parse", "HEAD"]).decode().strip()
    origin = git_read(config.repository, ["remote", "get-url", "origin"]).decode().strip()
    if head != config.trusted_commit or origin != config.remote_url:
        raise IntegrityError("Reviewed checkpoint or remote identity mismatch")
    if config.trusted.exists():
        return verify_trusted(config)
    parent = config.trusted.parent
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(prefix=".trusted-", dir=parent))
    try:
        raw = git_read(config.repository, ["archive", "--format=tar", config.trusted_commit])
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            for member in archive:
                relative = Path(member.name)
                if relative.is_absolute() or ".." in relative.parts or not (member.isfile() or member.isdir()):
                    raise IntegrityError("Unsafe member in trusted Git archive")
                if (relative.parts and relative.parts[0] == "logs"
                        and relative.as_posix() not in {"logs/"+name for name in HISTORY_FILES.values()}):
                    continue
                target = staging / relative
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = archive.extractfile(member)
                    with target.open("xb") as handle:
                        shutil.copyfileobj(source, handle)
        files = {path.relative_to(staging).as_posix(): sha256_file(path)
                 for path in staging.rglob("*") if path.is_file()}
        atomic_json(staging / "trusted-manifest.json", {"commit": config.trusted_commit, "files": files})
        for path in sorted(staging.rglob("*"), key=lambda item: len(item.parts), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        staging.chmod(0o555)
        os.rename(staging, config.trusted)
    except BaseException:
        # Clean up only our newly created staging directory.
        if staging.exists():
            staging.chmod(0o700)
            for path in staging.rglob("*"):
                if path.is_dir() or os.name == "nt":
                    path.chmod(0o700)
            shutil.rmtree(staging)
        raise
    return verify_trusted(config)


def seed_reference_history(config, store):
    """Preserve reviewed bounded histories as the controller's initial prefix."""
    for name, filename in HISTORY_FILES.items():
        source = config.trusted/"logs"/filename
        if not source.is_file():
            continue
        ledger = store.ledger(name)
        original = source.read_bytes()
        source_rows, _ = ledger._decode(original)
        with FileLock(ledger.lock_path):
            existing = ledger._read_bytes()
            if existing:
                rows, _ = ledger._decode(existing)
                if rows[:len(source_rows)] != source_rows:
                    raise IntegrityError(f"Controller {name} history differs from reviewed prefix")
            elif original:
                atomic_bytes(ledger.path,original,replace=ledger.path.exists())
