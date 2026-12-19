# Stage 1 checkpoint verification

Date: 2026-12-19 (Europe/Istanbul)

Before Stage 2, independently reviewed the archived Stage 1 source hashes, JSONL comparisons, JUnit XML, command ledger and benchmark evidence. Source hash verification matched every recorded file before one checkpoint-specific configuration fix.

The normal pytest invocation initially collected an archived duplicate of the suite from logs/runtime and exited 2. Configured pytest testpaths to the actual tests directory, preserving all 98 test cases and assertions. Recollection and execution yielded 98 passes, zero failures, and zero skips.

Rust native and Python-enabled check, strict Clippy, all-target tests and release tests passed. Six unit tests and one doctest passed. The local maturin build and pip check succeeded.

## Allocation regression remains open

The Stage 1 recorded 256×256 zeros median was 2,375 ns versus a 1,479.5 ns prior baseline, a 60.5% increase. The new matched checkpoint run measured 2500 ns (+69.0%) and generated 1 review alert(s). These measurements support retaining the performance issue for subsequent optimization. The checkpoint preserves fallible allocation handling and does not claim a performance recovery.

Evidence: logs/runtime/2026-12-19/20261219T113323Z_stage2-bbbca7859c90/ (private command ledger, comparison logs, JUnit, benchmarks and review output).
