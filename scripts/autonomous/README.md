# Local observability (Stage 3)

The telemetry layer is a trusted, standard-library Python component for bounded manual runs and future controller-owned cycles. The scheduler, quota state machine, isolated candidate controller and publication workflow remain later bootstrap work.

## Local operation

Use a log root controlled by the maintainer/trusted verifier and outside future candidate worktrees. The default is this repository's ignored runtime directory and bounded tracked summaries under `logs/`. A different `--logs` path can be supplied.

```sh
.venv/bin/python -m scripts.autonomous.observability check
.venv/bin/python -m scripts.autonomous.observability run \
  --task "manual verification" --branch main --base-commit "$(git rev-parse HEAD)" \
  --timeout 120 -- cargo test --locked --workspace --all-targets
.venv/bin/python -m scripts.autonomous.observability recover
.venv/bin/python -m scripts.autonomous.observability report 2026-12-21 --readme README.md
.venv/bin/python -m scripts.autonomous.observability archive path/to/sealed/cycle
```

A trusted caller may use `Store.begin()`, `Cycle.run()`, `Cycle.capture()`, `Cycle.finish()`, and the history functions for a multi-command verification. The CLI run command is one bounded local command. `--agent` captures available JSONL events from a supported executable alongside its sanitized stdout and stderr. No agent credentials are created or copied by this tool. Credential-like variables and repository authentication helper variables are filtered from agent subprocess environments. Future controllers must also restrict inherited filesystem access and supply their least-privilege process environment.

## Evidence and recovery

- Unique UTC timestamp and cycle ID, local start date and timezone are recorded before execution. A cycle is assigned to its start date even across midnight.
- Commands have immutable IDs and separate sanitized stdout/stderr, plus optional structured agent event JSONL. Start/end, sanitized argv and cwd, outcome, wall time, return code, capture limitations, and redaction counts are journaled. JUnit artifacts retain structured test outcomes; skipped or empty suites cannot establish PASS. Timeouts and cancellation terminate process groups. Oversize lines are explicitly redacted and block a PASS.
- The official cycle, compatibility, benchmark, regression and incident histories use synchronized append-only JSONL records with sequence, event ID, UTC timestamp, previous hash and record hash. Repeated event IDs are idempotent for identical content and rejected for conflicting content.
- Cycle results and file manifests are created atomically. Recovery refuses corruption of completed records; it preserves a sanitized unterminated tail and either completes a valid newline or removes only the incomplete suffix. Inactive interrupted cycles receive an INTERRUPTED result and unknown command exit statuses; active locks are skipped. Sealed results missing their index event are replayed idempotently.
- Private runtime files and archives are kept under ignored paths with restrictive permissions. Archive creation validates all member hashes and retains originals. Per-cycle write limits, free-space reserves, and total-runtime size alerts are configurable in `StoragePolicy`; inadequate storage blocks operations instead of silently continuing.
- SHA-256 chains and manifests detect corruption and inconsistent replay. Their security depends on the trusted writer and log directory permissions. They are not authentication against a malicious party able to replace the entire history. OS/storage failure can prevent writing a final incident, in which case recovery and the incomplete command record are the evidence.
- Output is redacted using active credential-like environment variables, recognized secret argv fields, structured secret keys, token patterns, URL userinfo, auth fields and multiline private keys. Unexpected encoding or arbitrary unknown secret formats require application-specific redactors; oversize records are withheld in full and counted. No raw tool transcript unavailable through supported interfaces is reconstructed.

## Benchmarks and compatibility

`scripts/benchmark_tensor.py` captures equal-seed CPU float32 cases using alternate reference/candidate order across rounds, identical warmups and repeats, build and host provenance, raw samples, min/median/p95, MAD and standard deviation. Explicit memory metrics remain unmeasured. The comparator refuses mismatched schemas/environments or duplicate cases and flags threshold crossings. Round overlap is treated as measurement uncertainty. Repeated unchanged-source comparisons distinguish temporal noise from candidate regressions.

`python -m scripts.autonomous.observability snapshot REFERENCE_DIR COVERAGE_DIR OUTPUT --torch-version 2.9.1` reconciles unique symbol, variant and dispatcher identities. Duplicate identical records collapse, conflicting duplicates block. Distinct qualified public aliases remain distinct access paths, and discovery candidates are reported in a separate broader denominator. Historical snapshots carry separate namespace, dtype and CPU/Metal-MPS/CUDA/ROCm coverage. Raw inventory and large case artifacts remain in the ignored private archive with digests; official ledgers retain bounded counts and evidence references.

Daily reports use the persisted local cycle-start date and the configured calendar. Only distinct remotely confirmed autonomous commits count as successful upgrades. Local manual engineering and mock-agent checks produce evidence but no published upgrade count. The README dashboard generator replaces only the marked block.
