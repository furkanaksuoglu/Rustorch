# Rustorch

A Rust-native deep learning framework targeting PyTorch's observable behavior across native CPU, Metal/MPS, CUDA and ROCm backends.

<!-- RUSTORCH-DASHBOARD:START -->
## Local engineering dashboard

- Latest local cycle: **PASS** (stage3-generated-dashboard-validation).
- Tests: 126 Python (99 native differential, 27 infrastructure); 8 Rust unit + 1 doctest.
- Local baseline: `d3dc39c422e2cc57375334e30b377b0b09e6d02a406409acf6c5f9e6d684fb3d`.
- Latest matched zeros [256, 256]: 2125 ns → 1583 ns (-25.5%).
- Distinct confirmed published upgrades: 0.
Reference PyTorch 2.9.1.
Discovered public/candidate symbol denominator: 307,321; mapped: 24; fully verified: 0.
Documented/explicit public symbols: 9,276; fully verified: 0.
- cpu: 17 scoped partial records; 0 verified; 0 reference-blocked.
- cuda: 0 scoped partial records; 0 verified; 307,321 reference-blocked.
- mps: 0 scoped partial records; 0 verified; 307,321 reference-blocked.
- rocm: 0 scoped partial records; 0 verified; 307,321 reference-blocked.
- Open performance review cases: 0.
- Retained historical zeros allocation alert: +69.0% in benchmark and regression history.
- [Latest daily development report](logs/daily_reports/2026-12-21_generated_834f5954ae0f.md)
- [Roadmap](PLAN.md) · [Compatibility matrix](PARITY_MATRIX.md) · [Evidence index](logs/README.md)
<!-- RUSTORCH-DASHBOARD:END -->

The production implementation currently covers dense contiguous float32 creation, metadata, tensor-to-tensor addition/subtraction/multiplication and broadcasting. Full API, overload, dtype, device and autograd parity remain in development.

## Local development

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace --all-targets
cargo test --locked --doc
cargo test --locked --release
maturin develop --release --locked
python -m pytest -vv
```

For binding-enabled Rust verification, use `--features python` and set `PYO3_PYTHON` to the absolute path of the virtual environment's Python interpreter. Native Rust builds without Python or libtorch.

[Architecture](ARCHITECTURE.md) · [Roadmap](PLAN.md) · [Parity matrix](PARITY_MATRIX.md) · [Stage 2 inventory](parity/torch-2.9.1-stage2/README.md) · [Progress](PROGRESS.md) · [Changelog](CHANGELOG.md) · [Evidence index](logs/README.md)
