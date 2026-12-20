# Stage 2 checkpoint review

Date: 2026-12-21 (Europe/Istanbul).

Reconciled the preserved Stage 2 inventory against 508,021 unique symbol records, 513,943 Python variants, 4,439 dispatcher schemas and all 6,687 official documentation names. Artifact and generator hashes matched. All 98 differential cases reproduced exactly, and all 108 Python cases passed. Six Rust unit tests, one doctest, native and binding-enabled checks, strict Clippy, release tests, the maturin build and pip dependency check passed.

The Stage 2 historical verifier writes its integrity snapshot beside itself. Its rerun snapshot was preserved separately and the historical integrity file restored byte-for-byte from the original logged JSON output. The original report and archived command output remain available.

The Stage 1 zeros-allocation regression remains an open performance issue. The Stage 2 baseline recheck measured 2,500 ns versus 1,479.5 ns in the original baseline. Stage 3 will investigate it while retaining checked layout and allocation error handling.

Evidence: logs/runtime/2026-12-21/20261220T224334Z_stage3-20b5543824d3/.
