# Engineering evidence

Stage 1 manual verification archives are under the ignored `logs/runtime/` path, with restrictive permissions and retained prior attempts. Each unique run has metadata, a command ledger, command-specific combined stdout/stderr logs, differential JSONL records, pytest JUnit XML, build evidence, raw benchmark results and an engineering report.

The current evidence directory is `logs/runtime/2026-12-19/20261219T111428Z_stage1-d401bb53a41a/`. The previous interrupted Stage 1 attempt remains available under `logs/runtime/2026-12-19/20261219T110404Z_stage1-09fb6c88fa41/`.

The local archive is the authoritative full evidence. The daily-report directory contains bounded summaries. Manual Stage 1 verification is recorded independently of scheduler cycle counts. No publication has been performed.

## Stage 2

The local Stage 1 checkpoint was verified before Stage 2. The Stage 2 evidence directory is `logs/runtime/2026-12-19/20261219T113323Z_stage2-bbbca7859c90/`. It contains the checkpoint reruns including the allocation benchmark, all generation attempts, full compressed reference/coverage data, command logs, JUnit, differential case evidence and reconciliation. The [versioned artifact manifest](../parity/torch-2.9.1-stage2/inventory-manifest.json) lists hashes and exact paths. The bounded [Stage 2 engineering report](daily_reports/2026-12-19_stage2-bbbca7859c90.md) summarizes the run.

## Stage 3 observability

The trusted local observability layer is documented in [scripts/autonomous/README.md](../scripts/autonomous/README.md). It creates timestamped, uniquely identified private cycle archives and bounded hash-chained JSONL history for cycles, compatibility, benchmark comparisons, regressions and incidents. Daily report files are immutable snapshots, and the README dashboard is generated from recorded evidence. Existing Stage 1 and Stage 2 archives and reports are retained.

Current evidence: [Stage 3 engineering report](daily_reports/2026-12-21_stage3-20b5543824d3.md) and [generated development report](daily_reports/2026-12-21_generated_834f5954ae0f.md). The three sealed manual cycles and their verified archives are indexed by cycles/index.jsonl; the additional checkpoint and experimental command journal is retained under logs/runtime/2026-12-21/20261220T224334Z_stage3-20b5543824d3/.

## Stage 4 autonomous controller

The preceding clean Stage 3 checkpoint is `a1ced74`. The [Stage 4 engineering report](daily_reports/2026-12-21_stage4-bb9727ab9e3e.md) records the local checkpoint verification, scheduler state acceptance, real release-wheel differential smoke, matched candidate benchmark review, Codex environment checks and the cross-platform CI definition. Raw command, test, benchmark, archive and disposable Git evidence is retained in the ignored directory `logs/runtime/2026-12-21/20261220T233832Z_stage4-bb9727ab9e3e/`. The bounded run index is `stage4_runs.jsonl`. All simulated publications use local fixture remotes. The real GitHub remote and production daemon remain inactive.

## Stage 5 publication and independent CI

Stage 4 is checkpointed locally at `e6cffc0`. The [Stage 5 report](daily_reports/2026-12-21_stage5-d0586b650b97.md) records the private inventory reconciliation, independent local gates, disposable SHA-256 initial publication and CI-gated promotion tests, costs and activation prerequisites. The detailed archive is `logs/runtime/2026-12-21/20261221T072457Z_stage5-d0586b650b97/`. Future published bounded engineering reports are indexed in [publications](publications/README.md). Full sanitized GitHub job output and artifact contents are archived locally before publication acceptance.
