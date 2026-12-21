"""Independent trusted build, native/test oracle and benchmark verification."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import time
import zipfile

from .ledger import IntegrityError, sha256_file
from .repository import CommandFailed, command_output
from ..compare_benchmarks import compare
from ..parity_contract import accepted_scenario


class VerificationFailed(RuntimeError):
    pass


class PerformanceRegression(VerificationFailed):
    def __init__(self, review):
        super().__init__(f"{review['review_alerts']} benchmark review alerts")
        self.review = review


@dataclass
class Verification:
    native_names: set
    cases: dict
    tests: dict
    benchmark: Path
    parity: Path
    junit: Path
    evidence: dict


def safe_extract_wheel(wheel, destination):
    destination.mkdir(exist_ok=False, parents=True)
    total, names = 0, set()
    with zipfile.ZipFile(wheel) as archive:
        for item in archive.infolist():
            path = Path(item.filename)
            mode = item.external_attr >> 16
            if (path.is_absolute() or ".." in path.parts or item.filename in names or
                    stat.S_ISLNK(mode) or not path.parts or
                    not (path.parts[0] == "rustorch" or re.fullmatch(r"rustorch-[^/]+\.dist-info", path.parts[0]))):
                raise IntegrityError("Unsafe or conflicting candidate wheel member")
            if not (destination / path).resolve().is_relative_to(destination.resolve()):
                raise IntegrityError("Wheel extraction would escape its directory")
            total += item.file_size
            if total > 512 * 1024 * 1024:
                raise IntegrityError("Candidate wheel exceeds trusted extraction budget")
            names.add(item.filename)
        archive.extractall(destination)


def read_parity(path):
    records = {}
    if not path.exists():
        raise VerificationFailed("No official PyTorch differential evidence produced")
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["test_id"]
        if key in records or row["torch_version"] != "2.9.1" or row.get("purpose") != "native_differential":
            raise VerificationFailed("Duplicate or invalid native differential identity")
        if not accepted_scenario(row):
            raise VerificationFailed(f"Differential scenario failed or skipped: {key}")
        records[key] = row
    if not records:
        raise VerificationFailed("Differential runner collected no cases")
    return records


def native_names(text):
    return {line.removesuffix(": test").strip() for line in text.splitlines() if line.endswith(": test")}


def validate_task_cases(task, new_cases, existing_cases):
    if set(existing_cases) & set(new_cases):
        raise VerificationFailed("New differential IDs duplicate trusted baseline cases")
    if any(row.get("status") != "PASS" or row.get("backend") != "cpu" or row.get("dtype") != "float32"
           or row.get("atol") != 0 or row.get("rtol") != 0 for row in new_cases.values()):
        raise VerificationFailed("Registered exact CPU float32 task requires zero numerical tolerance")
    for selector in task.differential_prefixes:
        if not any(row["api_id"] == selector or row["api_id"].startswith(selector+".")
                   for row in new_cases.values()):
            raise VerificationFailed(f"Registered oracle scenario not exercised: {selector}")


class Verifier:
    def __init__(self, config, *, entry=None):
        self.config = config
        self.entry = Path(entry) if entry else config.trusted / "scripts/autonomous/verify_entry.py"

    def verify(self, cycle, workspace, task, *, phase, deadline, cancel=None, baseline=None, fingerprint=None):
        candidate = phase == "candidate"
        root = self.config.scratch / cycle.id / phase
        root.mkdir(parents=True, exist_ok=False)
        target = root / "target"
        environment = {"PYO3_PYTHON": str(self.config.python), "CARGO_NET_OFFLINE": "true",
                       "CARGO_TARGET_DIR": str(target), "PIP_NO_CACHE_DIR": "1",
                       "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                       "PYTEST_ADDOPTS": "", "RUST_BACKTRACE": "1"}

        def run(label, argv, override=None):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VerificationFailed("Cycle time budget exhausted")
            timeout = min(remaining, self.config.policy.command_timeout_seconds)
            try:
                result, output = command_output(cycle, argv, cwd=workspace.path, label=label, phase=phase,
                    timeout=timeout, environment={**environment, **(override or {})}, cancel=cancel,
                    isolate_credentials=True)
            except CommandFailed as error:
                raise VerificationFailed(f"{label}: {error.result['status']}") from error
            return output

        run("format", ["cargo","fmt","--all","--","--check"])
        common = ["--locked","--offline","--workspace","--all-targets"]
        run("native-check", ["cargo","check",*common])
        run("native-clippy", ["cargo","clippy",*common,"--","-D","warnings"])
        run("native-tests", ["cargo","test",*common])
        listed = run("native-test-list", ["cargo","test",*common,"--","--list"])
        names = native_names(listed)
        if not names:
            raise VerificationFailed("Native suite collected no tests")
        run("doc-tests", ["cargo","test","--locked","--offline","--doc"])
        run("release-tests", ["cargo","test","--locked","--offline","--release"])
        run("binding-check", ["cargo","check",*common,"--features","python"])
        run("binding-clippy", ["cargo","clippy",*common,"--features","python","--","-D","warnings"])
        run("binding-tests", ["cargo","test",*common,"--features","python"])
        run("binding-release", ["cargo","test","--locked","--offline","--release","--features","python"])
        deps = run("dependency-tree", ["cargo","tree","--locked","--offline","--features","python"])
        if candidate and baseline and deps != baseline.evidence["dependency_tree"]:
            # Cargo includes the workspace's absolute path in its root line.
            raise VerificationFailed("Dependency tree changed")
        run("reference-pip-check", [self.config.python,"-m","pip","check"])
        wheels = root / "wheels"
        wheels.mkdir()
        run("isolated-release-binding", [self.config.maturin,"build","--release","--locked","--offline",
                                          "--interpreter",self.config.python,"--out",wheels])
        files = list(wheels.glob("rustorch-*.whl"))
        if len(files) != 1:
            raise VerificationFailed("Expected exactly one isolated Rustorch wheel")
        wheel_root = root / "wheel"
        safe_extract_wheel(files[0], wheel_root)
        entry = [self.config.python,"-I",self.entry,"--wheel",wheel_root,"--trusted",self.config.trusted]
        trusted_tests = self.config.trusted / "tests"
        parity = root / "trusted-parity.jsonl"
        junit = root / "trusted-pytest.xml"
        def python_suite(label, arguments, junit_path, parity_path, artifact_prefix):
            try:
                run(label, [*entry,*arguments,"--junit",junit_path,"--parity",parity_path])
            finally:
                if junit_path.is_file():
                    summary = cycle.capture_junit(junit_path, f"{phase}/{artifact_prefix}-pytest.xml")
                if parity_path.is_file():
                    cycle.capture(parity_path, f"{phase}/{artifact_prefix}-parity.jsonl", format="jsonl", compress=True)
            if not junit_path.is_file() or not parity_path.is_file():
                raise VerificationFailed("Required Python test artifacts missing")
            return summary, read_parity(parity_path)

        tests, cases = python_suite("trusted-python-tests", ["--tests",trusted_tests], junit, parity, "trusted")
        if tests["status"] != "PASS":
            raise VerificationFailed(f"Trusted Python suite status: {tests['status']}")
        # Every previous accepted Python test must continue to execute even
        # after the initial immutable controller snapshot was installed.
        accepted_tests = [workspace.path / name for name in workspace.files
                          if name.startswith("tests/") and name.endswith(".py")
                          and Path(name).name.startswith("test_") and not (self.config.trusted/name).exists()]
        if accepted_tests:
            accepted_summary, accepted_cases = python_suite("previous-accepted-python-tests", ["--tests",*accepted_tests],
                root/"accepted-pytest.xml", root/"accepted-parity.jsonl", "accepted")
            if accepted_summary["status"] != "PASS" or cases.keys() & accepted_cases.keys():
                raise VerificationFailed("Previous accepted tests failed or duplicate oracle identities")
            tests["total"] += accepted_summary["total"]
            cases.update(accepted_cases)
        if candidate:
            if baseline is None or not baseline.native_names <= names:
                raise VerificationFailed("Existing native test identities removed")
            if not baseline.cases.keys() <= cases.keys():
                raise VerificationFailed("Existing differential identities removed")
            for key, before in baseline.cases.items():
                after = cases[key]
                for field in ("api_id","torch_version","seed","inputs","atol","rtol","reference","status","known_difference"):
                    if before.get(field) != after.get(field):
                        raise VerificationFailed(f"Trusted oracle fixture/tolerance changed: {key} {field}")
            if tests["total"] != baseline.tests["total"]:
                raise VerificationFailed("Trusted Python suite collection count changed")
            new_tests = [workspace.path / name for name in workspace.changed
                         if name.startswith("tests/") and name.endswith(".py")]
            if not new_tests:
                raise VerificationFailed("No new independent Python differential tests")
            if len(names) <= len(baseline.native_names):
                raise VerificationFailed("No new native test identity introduced")
            for path in new_tests:
                text = path.read_text(encoding="utf-8")
                if re.search(r"RUSTORCH_PARITY_LOG|monkeypatch\.(?:setattr|setenv)|torch\.__dict__|"
                             r"sys\.modules|pytest\.skip|pytest\.xfail", text):
                    raise VerificationFailed("New test attempts to alter the trusted oracle/collection")
            new_parity = root / "new-parity.jsonl"
            new_junit = root / "new-pytest.xml"
            new_summary, new_cases = python_suite("new-python-differential-tests",
                ["--requires",*task.candidate_members,"--tests",*new_tests],new_junit,new_parity,"new")
            if new_summary["status"] != "PASS":
                raise VerificationFailed("New Python differential suite did not pass")
            validate_task_cases(task,new_cases,cases)
            cases.update(new_cases)
            extra_tests = new_summary["total"]
        else:
            extra_tests = 0
        benchmark = root / "benchmark.json"
        run("matched-benchmark", [*entry,"--benchmark",benchmark,"--revision",fingerprint or workspace.base])
        artifact = cycle.capture(benchmark, f"{phase}/benchmark.json", format="json", compress=True)
        evidence = {"native_test_count": len(names), "trusted_python_count": tests["total"],
                    "new_python_count": extra_tests, "differential_count": len(cases),
                    "exact_differential_count": sum(row["status"]=="PASS" for row in cases.values()),
                    "known_difference_count": sum(row["status"]=="KNOWN_DIFFERENCE" for row in cases.values()),
                    "benchmark": artifact, "wheel_sha256": sha256_file(files[0]),
                    "dependency_tree": deps, "workspace": fingerprint or workspace.base}
        cycle.event("verification_observed", {"phase": phase, **evidence})
        return Verification(names, cases, tests, benchmark, parity, junit, evidence)

    def compare(self, cycle, baseline, candidate):
        before = json.loads(baseline.benchmark.read_text(encoding="utf-8"))
        after = json.loads(candidate.benchmark.read_text(encoding="utf-8"))
        review = compare(before, after)
        path = candidate.benchmark.parent / "benchmark-review.json"
        path.write_text(json.dumps(review, indent=2) + "\n")
        cycle.capture(path, "candidate/benchmark-review.json", format="json")
        from .history import record_benchmark
        record_benchmark(cycle.store, cycle.id, before, after, review,
                         evidence_date=cycle.metadata["local_start_date"],
                         baseline_path=baseline.benchmark, candidate_path=candidate.benchmark,
                         comparison_path=path)
        if review["review_alerts"]:
            raise PerformanceRegression(review)
        return review
