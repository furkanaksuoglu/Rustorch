# Local observability and autonomous development

The telemetry layer is a trusted Python component for bounded manual runs and controller-owned cycles. Stage 4 adds a tested local scheduler, quota state machine, isolated candidate controller and guarded publication workflow.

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

## Stage 4 persistent controller

The scheduler is a Python 3.12 application running separately from the native library.
It uses platform-native file locks, atomic file replacement, a dedicated bare Git
mirror, disposable detached worktrees, and a reviewed controller snapshot. CPU
Rustorch and the Python bindings are intended for macOS, Linux and Windows. The
controller also requires a locally supported Codex CLI with the validated flags
and an existing ChatGPT login. The GitHub CI matrix independently checks those
three operating systems without model inference or publishing anything.

On Windows use the native Codex executable and a local NTFS storage directory
with the maintainer's private ACL. On POSIX use a local filesystem with atomic
rename, hard links and advisory locks. Use short absolute paths on Windows to
keep Rust build output within OS path limits. Python's `tzdata` dependency supplies
Istanbul timezone data on Windows. Official PyTorch hardware wheels may carry
a local build suffix such as `+cpu`; the required reference release is 2.9.1 and
the complete build identifier remains in numerical and benchmark provenance.

### Prepare after maintainer review

Copy `config.example.toml` outside the checkout, fill in the exact approved clean
commit and real remote branch, and use the installed executable paths or `auto`.
The production publication switch defaults to false. The separate controller root
and configuration must be owned by the logged-in maintainer and inaccessible to
untrusted accounts. Windows requires the native `.exe`, rather than a shell shim.
The default storage root is `~/.rustorch-automation` on all operating systems.

From the reviewed checkout, with the project's Python 3.12 environment active:

```text
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG check
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG prepare
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG validate
python -m scripts.autonomous.scheduler dry-run --output NEW_DISPOSABLE_DIRECTORY
```

The check inspects tools and the existing login without inference. Preparation
extracts the reviewed commit into the trusted root and validates file hashes.
Dry run uses a simulated clock, fake CLI executable and a disposable local
Git remote. Its counters are fixture evidence.

### Controller commands

Run the following from the reviewed trusted directory named
`AUTOMATION_ROOT/trusted/APPROVED_COMMIT`, using the configured absolute Python
interpreter. Production activation requires explicit maintainer approval.

```text
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG status
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG run --once
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG run
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG pause
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG resume
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG stop
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG reconcile
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG resume --retry-blocked
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG set-reset weekly 2026-12-28T08:00:00Z
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG report-ci-failure COMMIT_SHA "reason"
python -m scripts.autonomous.observability --logs CONTROLLER_LOGS check
python -m scripts.autonomous.observability --logs CONTROLLER_LOGS inspect CYCLE_ID
python -m scripts.autonomous.observability --logs CONTROLLER_LOGS report YYYY-MM-DD
```

Pause permits the active bounded cycle to finish and prevents the next model
invocation. Stop cancels active work, persists the stop request, and exits.
Resume clears the stop/pause request; start the stopped service explicitly.
Known reset times can only be extended by an operator message. Unknown reset
times use a capped conservative backoff. Reconciliation validates the local
ledger and restores counted publications without creating new model work.

The controller writes a generated dashboard to `AUTOMATION_ROOT/README.md`.
Daily reports, state, command evidence, raw benchmarks and archived logs remain
in the controller root. The maintainer's checkout stays untouched.

### Operating-system service integration

- **macOS:** render a launchd plist using
  `python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG render-launchd --output PLIST`.
  Review the plist, then, after activation approval, use
  `sh scripts/autonomous/install_launchd.sh install --activate PLIST`.
  The script provides `status`, `start`, `stop` and `uninstall` operations.
  Stop the scheduler through its own CLI before unloading the service.
- **Linux:** run the portable controller command under a user-level systemd
  service. Set `WorkingDirectory` to the trusted snapshot, `ExecStart` to the
  absolute configured Python executable plus the scheduler arguments, and
  `Restart=on-failure`. Use the user's existing authentication environment and
  explicitly provision PATH for Cargo, Rust, Git, maturin and Codex. The
  scheduler itself owns all timing and state. Service installation is optional.
- **Windows:** run the same command using the absolute
  `.venv\\Scripts\\python.exe` path and trusted snapshot as the working directory.
  For persistence, use a Task Scheduler task running under the maintainer's
  interactive account, with a logon trigger, restart on failure, and no
  parallel instances. Configure the user's existing executable paths and
  private storage permissions. Windows commands run within a Job Object when
  available so its associated process tree is terminated on controller exit.
  Ctrl+C and the scheduler's persistent stop command provide manual shutdown.

Linux and Windows service setup and CI execution need verification on their
actual hosts. Other operating systems require compatible Rust, Python, official
PyTorch, Git and Codex distributions.

### Publication and limitations

The default merge workflow stages a uniquely identified locally verified
code/report commit on a dedicated remote ref only after publication is enabled.
Stage 5 requires a completed exact-SHA push CI run with all four expected jobs
and independently checked archived artifacts. The controller creates the PR
idempotently, waits for required maintainer/CI approval, and requests a merge
using the expected head SHA. After merging it checks the remote parents,
verified tree identity and successful target CI before counting the upgrade.
Squash and rebase merges change the candidate identity and trigger a blocker.
Direct publication requires an explicitly approved `rustorch-verified/`
branch, and uses an atomic fast-forward only after staging CI succeeds.
A missing remote target,
unexpected history, dirty maintainer checkout, failed gate, or changed protected
path blocks the cycle. Repeated publication errors retain the success candidate
and its evidence for operator intervention. The registered roadmap objectives
are deliberately bounded; expand the queue in reviewed checkpoints.

The sandbox and independent verification gates protect against routine agent
mistakes. Source path and hash checks, baseline test preservation, exact oracle
fixtures, new recorded differential cases, dependency checks and matched
benchmarks reject observable integrity or behavior regressions. These measures
do not constitute a formal security boundary against arbitrary native code.
Use the OS and Codex sandbox supported on the host; an installation with an
incompatible sandbox, CLI or authentication state is blocked.

Every GPU API must pass official PyTorch comparisons with the corresponding
backend and actual hardware. The operating-system CPU CI matrix does not imply
GPU support.

## Stage 5 publication activation

The production configuration defaults to publication disabled. It will refuse
publication when the exact reviewed local commit, remote repository identity,
the Git object format, authorization and required CI cannot be confirmed.

Before enabling the configuration, the maintainer must review the Stage 5
checkpoint and the GitHub account's Actions/Packages billing controls. Use a
public repository with standard hosted runners, check the actual included
usage and enforce a zero-overage budget or an account without a payment method.
Set repository Actions variable `RUSTORCH_CI_APPROVED=true` only after these
checks. Set `require_github_ci=true`, `billing_guard_confirmed=true` and
`enabled=true` in the private local configuration only after authorizing publication.
The controller verifies public visibility and the repository variable before
publishing. It never enables a billable service or changes billing settings.
Actions run no Codex inference. Jobs are time-bounded, use pinned actions,
read-only tokens, no package/cache publication and two-day artifact retention.

Configure an existing GitHub credential helper with authorized repository
access. The controller only reads the existing credential privately in its
trusted process. Its GitHub REST calls require metadata, Contents, Actions
and Pull Requests access, repository-variable read and branch-protection
read. No token enters the agent environment or source files. Production
credentials, remote access, branch settings and hosted CI have to be verified
at activation. The protected target requires strict status checks for:

- `Inventory and audit`
- `CPU verification (ubuntu-latest)`
- `CPU verification (macos-latest)`
- `CPU verification (windows-latest)`

Enforce checks for administrators, prohibit force pushes and branch deletion,
require code-owner reviews and dismiss stale reviews. Permit merge commits,
and keep PR review requirements enabled. The controller cannot override
reviews, merge queues, branch protection or billing restrictions. For a
dedicated direct branch, select `publication.mode="direct"` and
`direct_branch_approved=true` explicitly; use a `rustorch-verified/` branch.

### Initial publication of the reviewed bootstrap

The local Git repository uses SHA-256. Check the remote object format during
the approved initialization. GitHub supports SHA-256 repositories in preview;
an existing SHA-1 repository cannot be converted in place. If formats differ,
stop and select a compatible empty remote through a separate authorized
repository setup. Preserve the reviewed local history. See
[GitHub repository object formats](https://docs.github.com/en/repositories/creating-and-managing-repositories/about-repositories).

The exact initial sequence on the existing macOS workstation, or equivalents
using the activated Python 3.12 environment on Linux/Windows, is:

```sh
git status --short
git rev-parse HEAD
git rev-parse --show-object-format
python -m scripts.ci.audit --require-raw
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG check
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG prepare
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG validate
cd AUTOMATION_ROOT/trusted/REVIEWED_STAGE5_SHA
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG publish-initial --confirm REVIEWED_STAGE5_SHA
```

The command verifies the clean reviewed checkpoint in a disposable local
clone, checks existing GitHub authorization, object format and an empty
remote, performs a non-force atomic push of the exact commit, then re-reads
the remote reference. Rerunning after an ambiguous initial push reconciles
the exact existing reference. It never counts the initial seed as an engineering
upgrade. Wait for all independent hosted jobs on the target commit and configure
the required branch protection before any autonomous execution.

### Monitor and operate after approval

Use the configured absolute Python interpreter and the trusted directory
prepared above:

```text
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG status
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG run --once
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG pause
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG resume
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG stop
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG reconcile
python -m scripts.autonomous.observability --logs CONTROLLER_LOGS check
python -m scripts.autonomous.observability --logs CONTROLLER_LOGS inspect CYCLE_ID
```

For macOS persistence, from the trusted directory:

```sh
python -m scripts.autonomous.bootstrap --config ABSOLUTE_CONFIG render-launchd --output ABSOLUTE_PLIST
plutil -lint ABSOLUTE_PLIST
sh scripts/autonomous/install_launchd.sh install --activate ABSOLUTE_PLIST
sh scripts/autonomous/install_launchd.sh status
# Only when explicitly restarting a stopped service:
sh scripts/autonomous/install_launchd.sh start
# For shutdown, first request scheduler stop, then unload:
python -m scripts.autonomous.scheduler --config ABSOLUTE_CONFIG stop
sh scripts/autonomous/install_launchd.sh stop
sh scripts/autonomous/install_launchd.sh uninstall
```

Linux systemd user services and Windows Task Scheduler integration use the
same portable CLI controls documented above. The scheduler persists every
publication reservation and exact CI proof with locally archived job output
and sanitized artifact hashes. Reports are written by the controller into
`logs/publications/` in a separate report commit atop the verified code commit.
Both are promoted together. Target CI failure preserves the pending verified
candidate and freezes counts; no force push, silent revert or automatic CI
rerun occurs.

The optional GPU workflow is manual and restricted to an approved private
hardware repository with isolated dedicated runner labels. No GPU tests are
registered yet. The matching physical PyTorch runtime, native feature build,
new release wheel and actual GPU test outputs must all be available before a
PASS. The public CPU CI definition does not schedule self-hosted GPU jobs.
