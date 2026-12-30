# Progress

> This file is about the first stages, up to 21 December 2026. The [changelog](CHANGELOG.md) has everything after them, and the [README](README.md) says what works today.

## 2026-12-19 — Stage 1 local validation

- Baseline 3 Rust tests passed; strict Clippy and formatting failed. Initial independent comparison found 53 passes and 45 failures.
- Candidate and final backend-aware implementation passed 98 differential cases. Native and Python-enabled Rust suites each pass all six unit tests and one doctest in debug/release where applicable.
- Official PyTorch 2.9.1 and required development packages are installed in the Python 3.12 virtual environment. Default native Rust builds without Python or libtorch.
- Device-aware storage and kernel dispatch implemented for the CPU backend. Metal/MPS, NVIDIA CUDA and AMD ROCm are planned and unverified.
- Initial official documentation, export and dispatcher inventory, benchmark evidence and command logs are archived.

See the [Stage 1 engineering report](logs/daily_reports/2026-12-19_stage1-d401bb53a41a.md), [architecture](ARCHITECTURE.md), [parity matrix](PARITY_MATRIX.md) and [roadmap](PLAN.md).

The source and evidence remain local. No daemon or remote publication has been started.

## 2026-12-19 — Stage 2 compatibility inventory

- Clean local Stage 1 checkpoint `072c79d`; all requested local gates rerun. The 256×256 zeros median remained elevated (2,500 ns versus 1,479.5 ns baseline).
- Stage 2 generated and reconciled 508,021 discovered symbols, 513,943 signature/placeholder variants and 4,439 dispatcher schemas. All 6,687 documented Python records are present. Public candidates, documented/exported APIs and private surfaces have distinct denominators.
- 24 mapped symbol records, 17 with partial scenario coverage; zero fully verified API claims. CPU float32 evidence only. Metal/MPS, CUDA and ROCm coverage remains unverified.
- 108 Python tests passed (98 native differential and 10 infrastructure); Rust native and binding tests and strict Clippy pass. Stage 2 is local and uncommitted.

[Stage 2 report](logs/daily_reports/2026-12-19_stage2-bbbca7859c90.md) · [Versioned inventory](parity/torch-2.9.1-stage2/README.md)

## 2026-12-21 — Stage 3 observability and allocation investigation

- Clean Stage 2 local checkpoint: `d3dc39c`. Verified all 108 existing Python tests, Stage 2 inventory and artifact hashes.
- Implemented trusted local timestamped cycles, separate sanitized command streams and structured agent capture, hash-chained histories, atomic result/manifest, crash recovery, disk monitoring, archival and generated reporting.
- Stage 3 reconstructed 508,021 symbol identities, 513,943 Python variant identities and 4,439 dispatcher schemas without duplicating source records. Historical and current measurements are available by namespace, dtype and physical backend.
- The historical 256×256 zeros regression is retained. Matched restored baseline 2,125 ns; retained candidate 1,583 ns (25.5% lower). The final comparison recorded zero review alerts; unchanged-code comparisons documented arithmetic timing drift.
- Stage 3 remains local; GPU and autograd support are unverified. See [Stage 3 report](logs/daily_reports/2026-12-21_stage3-20b5543824d3.md).

## 2026-12-21 — Stage 4 autonomous scheduler

- Independently reverified Stage 3 and committed the clean local checkpoint `a1ced74`. Preserved the historical +69% allocation regression.
- Implemented a persistent Istanbul calendar, quota-aware scheduler, isolated controller Git worktrees, trusted verification and confirmed publication accounting. Operational controls, fail-closed recovery, offline simulation and optional launchd integration are available.
- Added a portable macOS/Linux/Windows CPU verification matrix, virtual-environment executable discovery, Windows file locks and process-tree containment. macOS has local verification evidence; the Linux and Windows CI jobs await execution.
- The final local suite passed 162 Python tests, including 99 official PyTorch differential cases and 36 new Stage 4 infrastructure checks. The [Stage 4 engineering report](logs/daily_reports/2026-12-21_stage4-bb9727ab9e3e.md) includes real isolated baseline/candidate verification and mock scheduler evidence. Production activation and remote publication remain disabled.

## 2026-12-21 — Stage 5 independent CI and publication

- Independently reverified Stage 4 and created local checkpoint `e6cffc0`. All 162 preceding Python tests and 99 exact official PyTorch comparisons passed.
- The complete private inventory audit passed for 508,021 symbols, 513,943 variants and 4,439 dispatcher schemas. Historical denominators and regression evidence remain intact.
- Added pinned cross-platform CI, conditional physical GPU jobs, durable exact-SHA candidate/target verification evidence, protected review, bounded publication reports and initial publication preflight. Disposable Git/REST tests cover failure, conflict, crash, merge, direct publication and SHA-256 initialization.
- The final local suite passed 177 Python tests, including 99 exact official PyTorch comparisons and 15 new Stage 5 tests. The isolated fresh-wheel verifier passed its full 176-test snapshot before the additional CI-proof tampering test. See the [Stage 5 engineering report](logs/daily_reports/2026-12-21_stage5-d0586b650b97.md).
- Hosted GitHub CI, target configuration and real GPU compatibility remain unverified. Production activation and publication stay disabled.
