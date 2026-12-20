# Engineering evidence

Stage 1 manual verification archives are under the ignored `logs/runtime/` path, with restrictive permissions and retained prior attempts. Each unique run has metadata, a command ledger, command-specific combined stdout/stderr logs, differential JSONL records, pytest JUnit XML, build evidence, raw benchmark results and an engineering report.

The current evidence directory is `logs/runtime/2026-12-19/20261219T111428Z_stage1-d401bb53a41a/`. The previous interrupted Stage 1 attempt remains available under `logs/runtime/2026-12-19/20261219T110404Z_stage1-09fb6c88fa41/`.

The local archive is the authoritative full evidence. The daily-report directory contains bounded summaries. Manual Stage 1 verification is recorded independently of scheduler cycle counts. No publication has been performed.

## Stage 2

The local Stage 1 checkpoint was verified before Stage 2. The Stage 2 evidence directory is `logs/runtime/2026-12-19/20261219T113323Z_stage2-bbbca7859c90/`. It contains the checkpoint reruns including the allocation benchmark, all generation attempts, full compressed reference/coverage data, command logs, JUnit, differential case evidence and reconciliation. The [versioned artifact manifest](../parity/torch-2.9.1-stage2/inventory-manifest.json) lists hashes and exact paths. The bounded [Stage 2 engineering report](daily_reports/2026-12-19_stage2-bbbca7859c90.md) summarizes the run.
